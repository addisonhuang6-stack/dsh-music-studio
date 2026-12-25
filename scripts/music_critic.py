"""Automatic technical critic and bounded iteration for the music engine.

The critic measures eight heuristic dimensions, reports concrete issues, tweaks
performance/mix/balance parameters, re-renders and keeps the best-scoring take.
At most four render/evaluate rounds are performed by default.

IMPORTANT: every score is a heuristic technical indicator (spectral/energy/
event statistics).  It is not a human aesthetic judgement and can disagree with
a listener.  Decisions are logged in ``critic.json`` / ``critic-report.md``.
"""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import tempfile
import wave

import numpy as np

import acoustics
import mixing
import performance as perf_mod
import tempo as tempo_mod
from ensemble import render, VOICES, DRUMS, uses_modern
from refine import (RANGES, ROLE_RELATIVE_DB, LEAD_ROLES, audit, assign_roles, base_role,
                    dynamic_roles, normalize_role_map, role_offsets, role_spans,
                    repair_repeats)

SR = 44100
WEIGHTS = dict(melody_clarity=0.20, harmony=0.15, orchestration=0.15, dynamics=0.15,
               naturalness=0.10, frequency_conflict=0.10, structure=0.10, technical=0.05)
ROLE_REL_LEGACY = dict(lead=0.0, support=-6.0, pulse=-7.0, bass=-5.0, accent=-4.0)
PERC = {'kick', 'snare', 'hat', 'timpani', 'bell', 'glock', 'drum'}
VOICE_LIKE = {'choir', 'voice'}
# GM special instruments that benefit from vibrato in the modern engine
GM_VIB_OK = {'piccolo', 'flute', 'oboe', 'clarinet', 'saxophone', 'horn', 'trumpet',
             'trombone', 'tuba', 'choir', 'strings', 'violin', 'viola', 'cello'}
VIB_OK = GM_VIB_OK | {'bassoon'}
PORT_OK = set(perf_mod.PORTAMENTO)
BREATH_OK = set(perf_mod.BREATH)
STRUM_OK = set(perf_mod.STRUM)
STRINGS_OK = set(perf_mod.STRINGS)


def _db(x):
    return 20.0 * math.log10(max(1e-12, float(x)))


def _rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def _active_db(x, sr=SR):
    x = np.asarray(x, dtype=np.float32)
    m = x.mean(axis=1) if x.ndim == 2 else x
    hop = sr // 5
    wins = [float(np.mean(m[i:i + hop] ** 2)) for i in range(0, len(m), hop) if len(m[i:i + hop])]
    if not wins or max(wins) <= 1e-12:
        return -120.0
    return round(10 * math.log10(float(np.mean([w for w in wins if w > max(wins) * .001])) + 1e-20), 2)


def _read_wav(path):
    with wave.open(str(path), 'rb') as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (2, SR, 2):
            raise ValueError('Expected stereo 44.1 kHz PCM16')
        raw = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768.0
        return raw.reshape(-1, 2), w.getnframes()


def _spec_power(x, sr=SR):
    """Welch-averaged power spectrum over the whole signal."""
    m = x.mean(axis=1) if x.ndim == 2 else np.asarray(x, dtype=np.float32)
    n = len(m)
    if n == 0:
        return np.array([1.0]), np.array([1.0])
    size = 1 << int(max(9, min(15, math.ceil(math.log2(max(2, min(n, 32768)))))))
    hop = max(1, size // 2)
    win = np.hanning(size).astype(np.float32)
    acc = None
    for i in range(0, max(1, n - size + 1), hop):
        seg = m[i:i + size]
        if len(seg) < size:
            seg = np.pad(seg, (0, size - len(seg)))
        sp = np.abs(np.fft.rfft(seg * win)) ** 2
        acc = sp if acc is None else acc + sp
    return np.fft.rfftfreq(size, 1.0 / sr), (acc if acc is not None else np.array([1.0]))


def _band_share(x, lo, hi, sr=SR):
    fr, sp = _spec_power(x, sr)
    tot = float(sp.sum()) + 1e-20
    return float(sp[(fr >= lo) & (fr < hi)].sum() / tot)


def _centroid(x, sr=SR):
    fr, sp = _spec_power(x, sr)
    tot = float(sp.sum()) + 1e-20
    return float((fr * sp).sum() / tot)


def _has_text(score):
    return any(t.get('instrument') in VOICE_LIKE for t in score.get('tracks', []))


# --------------------------------------------------------------------------- metrics
def _metric_melody(score, mix, stems, names, roles, masking):
    lead_idx = [i for i, r in enumerate(roles) if r in LEAD_ROLES]
    if not lead_idx:
        lead_idx = [int(np.argmax([_active_db(s) for s in stems]))] if stems else []
    lead = sum((stems[i] for i in lead_idx), np.zeros_like(mix)) if stems and lead_idx else np.zeros_like(mix)
    clarity = masking.get('clarity_db', 0.0)
    mask = masking.get('masking_index', 0.0)
    lead_active = _active_db(lead)
    mix_active = _active_db(mix)
    rel = lead_active - mix_active
    clarity_score = float(np.clip(50 + clarity * 6.0, 0, 100))
    # lead level relative to the full mix: healthy range roughly -12..-3 dB active
    if rel < -12:
        level_score = float(np.clip(100 - (-12 - rel) * 8, 0, 100))
    elif rel > -2:
        level_score = float(np.clip(100 - (rel + 2) * 10, 0, 100))
    else:
        level_score = 100.0
    score = 0.7 * clarity_score + 0.2 * 100 * (1 - mask) + 0.1 * level_score
    return dict(score=round(float(score), 1), clarity_db=round(float(clarity), 2),
                masking_index=round(float(mask), 4), lead_active_dbfs=lead_active,
                mix_active_dbfs=mix_active, lead_vs_mix_db=round(rel, 2),
                lead_tracks=[names[i] for i in lead_idx],
                conflicts=masking.get('conflicts', [])[:4])


def _krumhansl_weights(notes, end):
    pc = np.zeros(12, dtype=float)
    for start, length, pitches, vel in notes:
        w = max(0.01, length) * (0.4 + 0.6 * vel)
        for p in pitches:
            pc[p % 12] += w
    return pc


def _metric_harmony(score, end_beat):
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    pitches = []
    for tr in score.get('tracks', []):
        if tr['instrument'] in PERC:
            continue
        for start, length, notes, vel in tr['events']:
            ns = notes if isinstance(notes, list) else [notes]
            pitches.append((start, length, [n for n in ns if 0 <= n <= 127], vel))
    if not pitches:
        return dict(score=50.0, key=None, scale_fit=1.0, dissonance=0.0, cadence=0.0)
    pc = _krumhansl_weights(pitches, end_beat)
    if pc.sum() <= 0:
        return dict(score=50.0, key=None, scale_fit=1.0, dissonance=0.0, cadence=0.0)
    best = None
    for i in range(12):
        for prof, mode in ((major, 'major'), (minor, 'minor')):
            r = float(np.corrcoef(np.roll(prof, i), pc)[0, 1])
            if best is None or r > best[0]:
                best = (r, i, mode)
    _, tonic, mode = best
    names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    key = f'{names[tonic]} {mode}'
    scale = {0, 2, 4, 5, 7, 9, 11} if mode == 'major' else {0, 2, 3, 5, 7, 8, 10}
    in_scale = sum(v for k, v in enumerate(pc) if (k - tonic) % 12 in scale)
    scale_fit = float(in_scale / max(1e-9, pc.sum()))
    # dissonance: sample grid, count harsh interval classes between sounding notes
    step = 0.25
    n = max(1, int(math.ceil(end_beat / step)))
    grid = np.zeros((n, 128), dtype=np.float32)
    for start, length, ns, vel in pitches:
        a = int(max(0, math.floor(start / step)))
        b = int(min(n, math.ceil((start + length) / step)))
        for p in ns:
            grid[a:b, p] = np.maximum(grid[a:b, p], 0.35 + 0.65 * vel)
    harsh = total = 0.0
    for k in range(n):
        row = grid[k]
        idx = np.where(row > 0)[0]
        if len(idx) < 2:
            continue
        w = row[idx]
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                ic = abs(int(idx[x]) - int(idx[y])) % 12
                ic = min(ic, 12 - ic)
                ww = float(w[x] * w[y])
                total += ww
                if ic == 1:
                    harsh += ww
                elif ic == 6:
                    harsh += 0.8 * ww
    dissonance = float(harsh / max(1e-9, total))
    # cadence: final two beats sounding pitch classes vs tonic triad
    tail = np.zeros(12, dtype=float)
    for k in range(max(0, n - int(2.0 / step)), n):
        row = grid[k]
        for p in np.where(row > 0)[0]:
            tail[p % 12] += row[p]
    third = 4 if mode == 'major' else 3
    triad = {tonic % 12, (tonic + third) % 12, (tonic + 7) % 12}
    tail_pcs = {k for k in range(12) if tail[k] > 0}
    cadence = 1.0 if (triad <= tail_pcs or (tonic % 12 in tail_pcs and len(triad & tail_pcs) >= 2)) else (0.6 if tonic % 12 in tail_pcs else 0.2)
    scale_score = float(np.clip((scale_fit - 0.72) / 0.26 * 100, 0, 100))
    diss_score = float(np.clip(100 * (1 - dissonance / 0.20), 0, 100))
    score = 0.45 * scale_score + 0.4 * diss_score + 0.15 * (cadence * 100)
    return dict(score=round(float(score), 1), key=key, key_corr=round(float(best[0]), 2),
                scale_fit=round(scale_fit, 3), dissonance=round(dissonance, 4),
                cadence=round(float(cadence), 2))


def _metric_orchestration(score, mix, stems, names, roles, tm):
    tracks = score.get('tracks', [])
    offsets = role_offsets(score) if dynamic_roles(score) else None
    levels = [_active_db(s) for s in stems]
    # effective role for the track (most prominent role)
    eff_roles = []
    for i, tr in enumerate(tracks):
        if tr.get('role_map'):
            eff_roles.append(base_role(tr, score))
        else:
            eff_roles.append(tr.get('role') or 'support')
    leads = [i for i, r in enumerate(eff_roles) if r in LEAD_ROLES]
    lead_ref = float(np.mean([levels[i] for i in leads])) if leads else max(levels) if levels else -60.0
    rel_table = ROLE_RELATIVE_DB if dynamic_roles(score) else ROLE_REL_LEGACY
    weights = dict(main_lead=1.0, lead=1.0, counter_melody=.9, bass=1.0, harmony=.8,
                   background=.7, rhythm=.75, accent=.55, support=.75, pulse=.75)
    devs, wsum, wdev, wdev_ex = [], 0.0, 0.0, 0.0
    audible = 0
    for i, (tr, lv, role) in enumerate(zip(tracks, levels, eff_roles)):
        if lv < -70 or tr.get('gain', .7) == 0:
            continue
        audible += 1
        rel = rel_table.get(role, -6.0)
        expected = lead_ref + rel
        dev = float(np.clip(lv - expected, -16, 16))
        w = weights.get(role, .7)
        wsum += w
        wdev += w * abs(dev)
        wdev_ex += w * max(0.0, abs(dev) - 2.0)   # role targets are initial values; +/-2 dB is in tolerance
        devs.append(dict(track=i + 1, instrument=tr['instrument'], role=role,
                         actual_dbfs=round(lv, 2), expected_dbfs=round(expected, 2),
                         deviation_db=round(dev, 2),
                         excess_db=round(max(0.0, abs(dev) - 2.0), 2)))
    mad = wdev / max(1e-9, wsum)
    mad_ex = wdev_ex / max(1e-9, wsum)
    dev_score = 100 * math.exp(-mad_ex / 3.2)
    # low-end support (30-250 Hz energy share; orchestral mixes usually carry 10-40%)
    low_share = _band_share(mix, 30, 250)
    if 0.10 <= low_share <= 0.40:
        low_score = 100.0
    else:
        low_score = float(np.clip(100 - abs(low_share - 0.25) * 300, 0, 100))
    # stereo balance / width
    L, R = mix[:, 0], mix[:, 1]
    lr = _db(_rms(L)) - _db(_rms(R))
    corr = float(np.corrcoef(L, R)[0, 1]) if len(L) > 10 and np.std(L) > 0 and np.std(R) > 0 else 1.0
    stereo_score = 100.0 - abs(lr) * 9.0
    if corr > 0.95:
        stereo_score -= (corr - 0.95) * 500
    elif corr < 0.15:
        stereo_score -= (0.15 - corr) * 200
    stereo_score = float(np.clip(stereo_score, 0, 100))
    score = 0.6 * dev_score + 0.15 * low_score + 0.25 * stereo_score
    return dict(score=round(float(score), 1), lead_ref_dbfs=round(lead_ref, 2),
                mean_abs_deviation_db=round(mad, 2), mean_excess_deviation_db=round(mad_ex, 2),
                deviations=devs,
                low_end_share=round(low_share, 3), lr_balance_db=round(lr, 2),
                stereo_correlation=round(corr, 3), audible_tracks=audible,
                total_tracks=len(tracks), sub=dict(deviation=round(dev_score, 1),
                                                   low_end=round(low_score, 1),
                                                   stereo=round(stereo_score, 1)))


def _section_bounds(score, duration):
    secs = score.get('sections') or []
    if len(secs) >= 2:
        starts = sorted({round(float(s.get('start_s', 0)), 3) for s in secs})
        starts = [s for s in starts if 0 <= s < duration - 0.05]
        if len(starts) >= 2:
            return starts + [duration]
    n = 4 if duration >= 8 else 1
    return [round(duration * i / n, 3) for i in range(n + 1)]


def _metric_dynamics(score, mix, bounds, tm, duration, tracks):
    sec_db, sec_rms = [], []
    for a, b in zip(bounds, bounds[1:]):
        seg = mix[int(a * SR):int(b * SR)]
        sec_db.append(round(_db(_rms(seg)), 2))
        sec_rms.append(_active_db(seg))
    rng = max(sec_rms) - min(sec_rms) if len(sec_rms) > 1 else 0.0
    contrast = float(np.clip((rng - 1.0) / 5.0 * 100, 0, 100))
    deltas = [abs(b - a) for a, b in zip(sec_rms, sec_rms[1:])]
    jump_pen = float(np.mean([max(0.0, d - 9.0) for d in deltas])) * 8 if deltas else 0.0
    smooth = float(np.clip(100 - jump_pen - (max(deltas) - 9.0) * 4 if deltas else 100, 0, 100))
    # micro dynamics from 1-second RMS windows
    hop = SR
    wins = [_db(_rms(mix[i:i + hop])) for i in range(0, len(mix), hop) if len(mix[i:i + hop])]
    micro_std = float(np.std(wins)) if len(wins) > 2 else 0.0
    micro = float(np.clip((micro_std - 0.6) / 2.4 * 100, 0, 100))
    # expression curves
    ex_tracks, ex_var = 0, []
    pitched = [t for t in tracks if t['instrument'] not in PERC]
    for t in pitched:
        ex = t.get('expression')
        if ex and len(ex) >= 2:
            vals = [float(p[1]) for p in ex]
            if max(vals) - min(vals) > 0.02:
                ex_tracks += 1
                ex_var.append(max(vals) - min(vals))
    expr = 100.0 * (ex_tracks / max(1, len(pitched))) if pitched else 0.0
    expr_str = float(np.mean(ex_var)) if ex_var else 0.0
    # tempo map expressiveness
    if tm is not None and not tm.is_constant:
        bpm_range = float(tm.bpms.max() - tm.bpms.min())
        tempo_score = float(np.clip(45 + bpm_range * 6.0 + len([h for h in tm.holds if h > 0]) * 12, 0, 100))
    else:
        tempo_score = 35.0
    # velocity diversity
    vspread = []
    for t in tracks:
        if t['instrument'] in PERC:
            continue
        vs = [e[3] for e in t['events']]
        if len(vs) >= 4:
            vspread.append(float(np.percentile(vs, 90) - np.percentile(vs, 10)))
    vel = float(np.mean(vspread)) if vspread else 0.0
    vel_score = float(np.clip(vel / 0.12 * 100, 0, 100))
    score = (0.32 * contrast + 0.15 * smooth + 0.18 * micro + 0.12 * expr +
             0.05 * min(100, expr_str / 0.16 * 100) + 0.10 * tempo_score + 0.08 * vel_score)
    return dict(score=round(float(score), 1), section_dbfs=sec_db, section_active_dbfs=sec_rms,
                dynamic_range_db=round(rng, 2), contrast_score=round(contrast, 1),
                smoothness_score=round(smooth, 1), micro_std_db=round(micro_std, 2),
                expression_tracks=f'{ex_tracks}/{len(pitched)}',
                expression_mean_range=round(expr_str, 3),
                tempo_nonconstant=bool(tm is not None and not tm.is_constant),
                tempo_score=round(tempo_score, 1), velocity_spread=round(vel, 3),
                sub=dict(contrast=round(contrast, 1), smoothness=round(smooth, 1),
                         micro=round(micro, 1), expression=round(expr, 1),
                         tempo=round(tempo_score, 1), velocity=round(vel_score, 1)))


def _metric_naturalness(score, mix, stems, names, roles, tracks, tm):
    opts = score.get('performance')
    ac = score.get('acoustics')
    # performance model coverage
    n_tracks = 0
    perf_pts, wsum = 0.0, 0.0
    for t in tracks:
        n = t['instrument']
        if n in PERC:
            continue
        n_tracks += 1
        oo = perf_mod.realism_options(score, t)
        if not oo:
            continue
        p = 1.0  # humanisation
        caps, p = 0.0, 0.0
        if n in VIB_OK:
            p += 0.25 * min(1.0, oo.get('vibrato', 0) / 0.7)
        if n in PORT_OK:
            p += 0.2 * min(1.0, oo.get('portamento', 0) / 0.7)
        if n in BREATH_OK:
            p += 0.2 * min(1.0, oo.get('breath', 0) / 0.8)
        p += 0.2 * min(1.0, oo.get('dynamics', 0) / 0.7)
        p += 0.15 * min(1.0, oo.get('humanize', 0) / 0.8)
        if n in STRUM_OK:
            p += 0.1 * min(1.0, oo.get('strum', 0) / 0.7)
        if n in STRINGS_OK:
            p += 0.1 * min(1.0, oo.get('bowing', 0) / 0.7)
        perf_pts += p / 1.0
        wsum += 1.0
    perf_score = 100.0 * min(1.0, (perf_pts / max(1, wsum)) / 0.85) if wsum else 0.0
    # acoustic realism: stage config, distinct positions, stereo image
    L, R = mix[:, 0], mix[:, 1]
    corr = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 0 and np.std(R) > 0 else 1.0
    ac_score = 25.0
    if isinstance(ac, dict) or ac is True:
        ac_score = 40.0
        cfg = ac if isinstance(ac, dict) else {}
        wet = float(cfg.get('wet', score.get('room', 0.34)))
        hall = float(cfg.get('hall_s', 2.0))
        if 0.20 <= wet <= 0.48:
            ac_score += 18
        elif 0.12 <= wet <= 0.60:
            ac_score += 10
        if 1.2 <= hall <= 2.8:
            ac_score += 8
        try:
            st = acoustics.stage_report(score)['tracks']
            pns = {(round(r['pan'], 2), round(r['depth'], 2)) for r in st}
            groups = {r['group'] for r in st}
            if len(pns) >= max(3, min(7, len(st))):
                ac_score += 12
            if len(groups) >= 3:
                ac_score += 8
            if any(r['reverb_send'] > 0 for r in st):
                ac_score += 4
        except Exception:
            pass
    if 0.25 <= corr <= 0.88:
        ac_score += 10
    elif 0.12 <= corr < 0.95:
        ac_score += 4
    ac_score = float(np.clip(ac_score, 0, 100))
    # spectral comfort
    cent = _centroid(mix)
    low = _band_share(mix, 30, 250)
    high = _band_share(mix, 6000, 16000)
    spec_score = 100.0
    if cent < 550 or cent > 4200:
        spec_score -= min(60, abs(cent - (2400 if cent > 4200 else 550)) / 12)
    if high > 0.20:
        spec_score -= (high - 0.20) * 300
    if low > 0.55:
        spec_score -= (low - 0.55) * 200
    spec_score = float(np.clip(spec_score, 0, 100))
    # register fit and overlap hygiene
    total_notes = outside = 0
    for t in tracks:
        lo, hi = RANGES.get(t['instrument'], (0, 127))
        for e in t['events']:
            for k in (e[2] if isinstance(e[2], list) else [e[2]]):
                total_notes += 1
                if not lo <= k <= hi:
                    outside += 1
    reg = float(np.clip(100 - (outside / max(1, total_notes)) * 400, 0, 100))
    score = 0.36 * perf_score + 0.26 * ac_score + 0.20 * spec_score + 0.18 * reg
    return dict(score=round(float(score), 1), performance_coverage=round(perf_score, 1),
                acoustic_score=round(ac_score, 1), spectral_centroid_hz=round(cent, 1),
                high_share=round(high, 3), low_share=round(low, 3),
                register_outside=outside, stereo_correlation=round(corr, 3),
                sub=dict(performance=round(perf_score, 1), acoustics=round(ac_score, 1),
                         spectral=round(spec_score, 1), register=round(reg, 1)))


def _metric_frequency(score, mix, masks, stems):
    m = masks.get('masking_index', 0.0)
    clarity = masks.get('clarity_db', 0.0)
    mud = _band_share(mix, 150, 500)
    harsh = _band_share(mix, 2000, 5000)
    air = _band_share(mix, 5000, 12000)
    mask_score = float(np.clip(100 * (1 - m), 0, 100))
    mud_score = 100.0 if mud <= 0.38 else float(np.clip(100 - (mud - 0.38) * 300, 0, 100))
    harsh_score = 100.0 if harsh <= 0.22 else float(np.clip(100 - (harsh - 0.22) * 350, 0, 100))
    score = 0.6 * mask_score + 0.2 * mud_score + 0.2 * harsh_score
    return dict(score=round(float(score), 1), masking_index=round(m, 4),
                clarity_db=round(clarity, 2), mud_share=round(mud, 3),
                harsh_share=round(harsh, 3), air_share=round(air, 3),
                worst_bands=[dict(band=f"{b['lo']}-{b['hi']}Hz", masking=b['masking'],
                                  culprits=[c['track'] for c in b.get('culprits', [])[:2]])
                             for b in masks.get('bands', []) if b.get('masking', 0) > 0.3][:4],
                sub=dict(masking=round(mask_score, 1), mud=round(mud_score, 1),
                         harsh=round(harsh_score, 1)))


def _bar_signatures(tracks):
    """Per-bar event signatures for repetition analysis."""
    end = 0.0
    for t in tracks:
        for e in t['events']:
            end = max(end, e[0] + e[1])
    bars = max(1, int(math.ceil(end / 4.0)))
    sigs = []
    for b in range(bars):
        items = []
        for ti, t in enumerate(tracks):
            for e in t['events']:
                s = e[0]
                if b * 4 - 1e-9 <= s < (b + 1) * 4 - 1e-9:
                    p = e[2] if isinstance(e[2], list) else [e[2]]
                    items.append((t['instrument'], round(s - b * 4, 2), tuple(sorted(p))))
        sigs.append(tuple(sorted(items)))
    return sigs


def _metric_structure(score, mix, bounds, tracks, duration, masks, tm=None):
    # audio + arrangement contrast between sections
    feats = []
    for si, (a, b) in enumerate(zip(bounds, bounds[1:])):
        seg = mix[int(a * SR):int(b * SR)]
        if len(seg) < 64:
            continue
        cent = _centroid(seg)
        rms = _db(_rms(seg))
        low = _band_share(seg, 30, 250)
        high = _band_share(seg, 3000, 12000)
        # onset density: positive spectral flux over a coarse STFT
        m = seg.mean(axis=1)
        nfft, hop = 1024, 512
        flux = 0.0
        prev = None
        cnt = 0
        for i in range(0, max(1, len(m) - nfft), hop):
            sp = np.abs(np.fft.rfft(m[i:i + nfft] * np.hanning(nfft)))
            if prev is not None:
                flux += float(np.maximum(0, sp - prev).sum())
                cnt += 1
            prev = sp
        # arrangement features for the same time window
        n_ev = 0
        n_drum = 0
        pitches_ = []
        vels = []
        for t in tracks:
            for e in t['events']:
                es = tm.time(e[0]) if tm is not None else e[0] * 0.5
                if a - 1e-6 <= es < b - 1e-6:
                    n_ev += 1
                    if t['instrument'] in PERC:
                        n_drum += 1
                    ns = e[2] if isinstance(e[2], list) else [e[2]]
                    pitches_.extend(ns)
                    vels.append(e[3])
        dur = max(0.1, b - a)
        arr = np.array([n_ev / dur / 8.0, (np.mean(vels) if vels else 0.5),
                        ((np.mean(pitches_) - 60.0) / 24.0) if pitches_ else 0.0,
                        n_drum / dur / 2.0])
        feats.append(np.concatenate([[rms / 10.0, cent / 1000.0, low, high,
                                      (flux / max(1, cnt)) / 50.0], arr]))
    feats = np.array(feats) if feats else np.zeros((0, 9))
    if len(feats) >= 2:
        nv = [float(np.linalg.norm(feats[i + 1] - feats[i])) for i in range(len(feats) - 1)]
        novelty = float(np.mean(nv))
        contrast = float(np.clip(novelty / 0.80 * 100, 0, 100))
    else:
        novelty, contrast = 0.0, 60.0
    # structural signatures from the score
    sigs = _bar_signatures(tracks)
    total = len(sigs)
    dup = 0
    if total > 1:
        seen = {}
        for s in sigs:
            if s in seen:
                dup += 1
            else:
                seen[s] = 1
    dup_frac = dup / max(1, total) if total else 0.0
    if 0.10 <= dup_frac <= 0.62:
        rep_score = 100.0
    elif dup_frac < 0.10:
        rep_score = 100.0 - (0.10 - dup_frac) * 250
    else:
        rep_score = 100.0 - (dup_frac - 0.62) * 220
    rep_score = float(np.clip(rep_score, 0, 100))
    # form coherence: sections, lead changes, ending length
    secs = score.get('sections') or []
    lead_roles = []
    for t in tracks:
        rm = t.get('role_map')
        if rm:
            for r in rm:
                lead_roles.append((r['start_beat'], r['end_beat'], r['role'], t['instrument']))
    lead_changes = len({(round(s, 2)) for s, e, r, n in lead_roles if r == 'main_lead'})
    form = 60.0
    if len(secs) >= 2:
        form += 15
    if len(secs) >= 3:
        form += 8
    if lead_changes >= 2:
        form += 10
    if dup_frac >= 0.05:
        form += 7
    form = float(np.clip(form, 0, 100))
    score = 0.45 * contrast + 0.35 * rep_score + 0.20 * form
    return dict(score=round(float(score), 1), section_novelty=round(novelty, 3),
                adjacent_section_distances=[round(x, 2) for x in nv] if len(feats) >= 2 else [],
                duplicated_bar_fraction=round(dup_frac, 3), bars=total,
                lead_entries=lead_changes, sections=len(secs),
                sub=dict(contrast=round(contrast, 1), repetition=round(rep_score, 1),
                         form=round(form, 1)))


def _metric_technical(score, mix, stems, folder, duration, warnings):
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    rms = _rms(mix)
    active = _active_db(mix)
    crest = _db(peak) - _db(rms)
    dc = float(np.mean(mix, axis=0).max()) if len(mix) else 0.0
    clipped = int(np.sum(np.abs(mix) >= 0.999)) if len(mix) else 0
    secs = len(mix) / SR
    # stems consistency
    stem_diff = None
    if stems:
        ssum = sum(stems, np.zeros_like(mix))
        stem_diff = float(np.max(np.abs(ssum - mix))) * 32768 if len(ssum) == len(mix) else None
    mr = None
    mp = Path(folder) / 'mix-report.json'
    if mp.exists():
        try:
            mr = json.loads(mp.read_text())
            lim = mr.get('mix', {}).get('master', {}).get('limiter')
        except Exception:
            lim = None
    else:
        lim = None
    score = 100.0
    issues = []
    if clipped:
        score -= 50
        issues.append(f'{clipped} clipped samples')
    if peak > 0.97:
        score -= 20
        issues.append('peak above 0.97')
    if peak < 0.25:
        score -= 30
        issues.append('very low peak')
    if abs(dc) > 0.002:
        score -= 10
        issues.append('DC offset')
    if abs(secs - duration) > 0.02:
        score -= 30
        issues.append('duration mismatch')
    if warnings:
        score -= min(20, 5 * len(warnings))
        issues.append(f'{len(warnings)} audit warnings')
    if crest < 6 or crest > 26:
        score -= 12
        issues.append(f'crest factor {crest:.1f} dB outside 6..26')
    if not (-27 <= active <= -12):
        score -= 8
        issues.append(f'active level {active:.1f} dBFS outside -27..-12')
    tol = max(2.0, 0.6 * len(stems) + 1.0) if stems else 2.0
    if stem_diff is not None and stem_diff > tol:
        score -= 8
        issues.append(f'stems do not sum to mix ({stem_diff:.1f} LSB)')
    if lim and lim.get('max_gr_db', 0) > 9:
        score -= 8
        issues.append(f'limiter max gain reduction {lim["max_gr_db"]} dB')
    score = float(np.clip(score, 0, 100))
    return dict(score=round(score, 1), peak=round(peak, 4), peak_dbfs=round(_db(peak), 2),
                rms_dbfs=round(_db(rms), 2), active_dbfs=round(active, 2),
                crest_db=round(crest, 2), clipped_samples=clipped, dc=round(dc, 5),
                duration_s=round(secs, 3), stem_sum_max_diff_lsb=round(stem_diff, 2) if stem_diff is not None else None,
                limiter_max_gr_db=lim.get('max_gr_db') if lim else None,
                audit_warnings=warnings, issues=issues)


# --------------------------------------------------------------------------- evaluation
def evaluate(score, folder, tm=None, warnings=None):
    """Evaluate a rendered score folder; returns metrics, subscores and issues."""
    folder = Path(folder)
    tracks = score.get('tracks', [])
    names = [t['instrument'] for t in tracks]
    roles = [t.get('role') or 'support' for t in tracks]
    tm = tm or tempo_mod.TempoMap.from_score(score)
    mix, frames = _read_wav(folder / 'music.wav')
    stem_files = sorted(folder.glob('music.*.wav'),
                        key=lambda f: int(f.name.split('.')[1].split('-')[0]))
    stems = []
    for f in stem_files:
        x, n = _read_wav(f)
        if n == frames:
            stems.append(x)
    if len(stems) != len(tracks):
        stems = stems[:len(tracks)]
    masking = mixing.detect_masking(stems, SR, roles, names,
                                    [i for i, r in enumerate(roles) if r in LEAD_ROLES])
    duration = frames / SR
    bounds = _section_bounds(score, duration)
    end_beat = max((e[0] + e[1] for t in tracks for e in t['events']), default=0.0)
    if warnings is None:
        warnings = audit(score)
    metrics = dict(
        melody_clarity=_metric_melody(score, mix, stems, names, roles, masking),
        harmony=_metric_harmony(score, end_beat),
        orchestration=_metric_orchestration(score, mix, stems, names, roles, tm),
        dynamics=_metric_dynamics(score, mix, bounds, tm, duration, tracks),
        naturalness=_metric_naturalness(score, mix, stems, names, roles, tracks, tm),
        frequency_conflict=_metric_frequency(score, mix, masking, stems),
        structure=_metric_structure(score, mix, bounds, tracks, duration, masking, tm),
        technical=_metric_technical(score, mix, stems, folder, duration, warnings),
    )
    subs = {k: v['score'] for k, v in metrics.items()}
    total = sum(WEIGHTS[k] * subs[k] for k in WEIGHTS)
    issues = []
    thresholds = dict(melody_clarity=78, harmony=80, orchestration=78, dynamics=78,
                      naturalness=80, frequency_conflict=78, structure=76, technical=90)
    for k, th in thresholds.items():
        if subs[k] < th:
            sev = 3 if subs[k] < th - 15 else 2 if subs[k] < th - 6 else 1
            issues.append(dict(area=k, severity=sev, score=subs[k],
                               message=_issue_message(k, metrics[k])))
    for k, v in metrics.items():
        for extra in (v.get('issues') or []):
            issues.append(dict(area=k, severity=2, score=subs[k], message=extra))
    issues.sort(key=lambda x: (-x['severity'], x['score']))
    return dict(total=round(float(total), 2), subscores=subs, metrics=metrics,
                issues=issues, weights=dict(WEIGHTS), duration_s=round(duration, 3),
                note='heuristic technical indicators; not a human aesthetic judgement')


def _issue_message(k, m):
    if k == 'melody_clarity':
        return (f"主旋律清晰度偏低：clarity {m.get('clarity_db')} dB, masking {m.get('masking_index')}, "
                f"lead-vs-mix {m.get('lead_vs_mix_db')} dB")
    if k == 'harmony':
        return (f"和声指标偏低：key {m.get('key')}, scale fit {m.get('scale_fit')}, "
                f"dissonance {m.get('dissonance')}")
    if k == 'orchestration':
        return (f"配器平衡偏差：平均 |dev| {m.get('mean_abs_deviation_db')} dB, "
                f"低频占比 {m.get('low_end_share')}, 立体声相关 {m.get('stereo_correlation')}")
    if k == 'dynamics':
        return (f"动态表现不足：分段动态范围 {m.get('dynamic_range_db')} dB, "
                f"微动态 std {m.get('micro_std_db')} dB, expression {m.get('expression_tracks')}")
    if k == 'naturalness':
        return (f"演奏/空间自然度偏低：perf {m.get('performance_coverage')}, acoustic {m.get('acoustic_score')}, "
                f"centroid {m.get('spectral_centroid_hz')} Hz")
    if k == 'frequency_conflict':
        return (f"频率冲突偏高：masking {m.get('masking_index')}, mud {m.get('mud_share')}, "
                f"harsh {m.get('harsh_share')}")
    if k == 'structure':
        return (f"结构与重复控制：段间 novelty {m.get('section_novelty')}, "
                f"重复小节占比 {m.get('duplicated_bar_fraction')}")
    if k == 'technical':
        return f"技术质量：{'; '.join(m.get('issues') or ['见细节'])}"
    return '见细节'


# --------------------------------------------------------------------------- actions
def _default_master_eq():
    return [dict(type='highpass', freq=26, q=0.707, gain_db=0.0, why='master rumble'),
            dict(type='lowshelf', freq=90, q=0.7, gain_db=0.5, why='master low weight'),
            dict(type='highshelf', freq=8500, q=0.7, gain_db=0.6, why='master air')]


def suggest_actions(report, score, strength=1.0):
    """Translate measured issues into bounded parameter changes."""
    m = report['metrics']
    sub = report['subscores']
    actions = []
    mel = m['melody_clarity']
    freq = m['frequency_conflict']
    tracks = score.get('tracks', [])
    names = [t['instrument'] for t in tracks]
    roles = [(base_role(t, score) if t.get('role_map') else (t.get('role') or 'support'))
             for t in tracks]
    mix = score.setdefault('mix', {}) if isinstance(score.get('mix', {}), dict) else {}
    if not isinstance(score.get('mix'), dict):
        score['mix'] = {}
        mix = score['mix']
    # 1. orchestration balance: gain trims toward role targets
    orch = m['orchestration']
    mel_low = (sub['melody_clarity'] < 86 or mel['score'] < 84 or
               m['frequency_conflict']['masking_index'] > 0.30 or mel['clarity_db'] < 5.0)
    if sub['orchestration'] < 93 and orch.get('deviations'):
        corr = {}
        for d in orch['deviations']:
            idx = d['track'] - 1
            excess = float(np.sign(d['deviation_db']) * max(0.0, abs(d['deviation_db']) - 2.0))
            adj = -float(np.clip(excess * 0.9, -2.4, 2.4)) * strength
            if mel_low and d['role'] in ('harmony', 'background', 'rhythm') and adj > 0:
                adj *= 0.35
            if abs(adj) >= 0.15:
                corr[str(idx)] = round(adj, 2)
        if corr:
            actions.append(dict(kind='adjust_gains', corrections=corr,
                                note='trim track gains toward role targets (beyond +/-2 dB tolerance)'))
    # 1b. protect the main melody when it is masked: lift leads, ease beds
    if (mel_low or (mel['clarity_db'] < 4.0 and mel['masking_index'] > 0.30)) and float(mix.get('lead_presence', 1.0)) < 1.8:
        prot = {}
        for i, (n, r) in enumerate(zip(names, roles)):
            if r in LEAD_ROLES:
                prot[str(i)] = round(0.45 * strength, 2)
        if prot:
            actions.append(dict(kind='adjust_gains', corrections=prot,
                                note='protect melody (lift leads; masking cuts/sidechain ease beds)'))
        actions.append(dict(kind='mix', path=['lead_presence'],
                            value=round(min(1.8, float(mix.get('lead_presence', 1.0)) + 0.25 * strength), 2)))
    # 2. clarity / masking / frequency conflict
    if (mel_low or sub['melody_clarity'] < 86 or sub['frequency_conflict'] < 84 or
            freq['masking_index'] > 0.28 or mel['clarity_db'] < 5.0 or
            freq['mud_share'] > 0.40 or freq['harsh_share'] > 0.24):
        cut = min(3.4, float(mix.get('masking_cut_db', 2.4)) + 0.5 * strength)
        actions.append(dict(kind='mix', path=['masking_cut_db'], value=round(cut, 2)))
        actions.append(dict(kind='mix', path=['masking_min_ratio'], value=round(max(0.22, float(mix.get('masking_min_ratio', 0.34)) - 0.04 * strength), 2)))
        # explicit / stronger sidechain
        sc = mix.get('sidechain', 'auto')
        lead_names = [names[i] for i, r in enumerate(roles) if r in LEAD_ROLES]
        tgt_names = [names[i] for i, r in enumerate(roles) if r in ('harmony', 'background', 'rhythm') and names[i] not in lead_names]
        kick = [n for n in names if n == 'kick']
        if tgt_names:
            if isinstance(sc, dict):
                new = dict(sc)
                new['depth_db'] = round(min(2.6, float(sc.get('depth_db', 1.8)) + 0.3 * strength), 2)
                actions.append(dict(kind='mix', path=['sidechain'], value=new))
            elif sc is not False:
                src = kick[0] if kick else (lead_names[0] if lead_names else None)
                if src:
                    depth = 1.8 if kick else 1.2
                    actions.append(dict(kind='mix', path=['sidechain'],
                                        value=dict(source=src, targets=tgt_names,
                                                   depth_db=round(min(2.6, depth + 0.3 * strength), 2),
                                                   attack_ms=8.0, release_ms=150.0, range_db=8.0)))
        # dynamic EQ de-harsh when masking is high
        if freq['masking_index'] > 0.28 or freq['harsh_share'] > 0.24 or mel_low:
            targets = [names[i] for i, r in enumerate(roles) if r in ('harmony', 'background', 'rhythm', 'counter_melody')]
            if targets:
                actions.append(dict(kind='mix', path=['dynamic_eq'], value=dict(
                    tracks=targets,
                    bands=[dict(freq=3000.0, q=1.0, threshold_db=-34.0, ratio=2.2,
                                max_cut_db=round(min(3.5, 2.0 + 0.5 * strength), 2),
                                attack_ms=6.0, release_ms=130.0)])))
    # master EQ trims for mud / harsh
    eq_add = []
    if freq['mud_share'] > 0.40:
        eq_add.append(dict(type='peaking', freq=280, q=1.0,
                           gain_db=round(-min(2.4, 0.8 + (freq['mud_share'] - 0.38) * 12) * strength, 2),
                           why='critic mud trim'))
    if freq['harsh_share'] > 0.24:
        eq_add.append(dict(type='peaking', freq=3200, q=1.0,
                           gain_db=round(-min(2.4, 0.8 + (freq['harsh_share'] - 0.22) * 14) * strength, 2),
                           why='critic harsh trim'))
    if eq_add:
        cur = mix.get('master', {}).get('master_eq', 'auto')
        base = _default_master_eq() if cur == 'auto' else list(cur)
        have = {(b['type'], b['freq']) for b in base}
        for b in eq_add:
            if (b['type'], b['freq']) in have:
                for old in base:
                    if old['type'] == b['type'] and old['freq'] == b['freq']:
                        old['gain_db'] = round(old.get('gain_db', 0) + b['gain_db'], 2)
            else:
                base.append(b)
        actions.append(dict(kind='mix', path=['master', 'master_eq'], value=base))
    # 3. dynamics: strengthen expression and tempo shape
    dyn = m['dynamics']
    if sub['dynamics'] < 88:
        factor = 1.22 if strength >= 0.8 else 1.10
        actions.append(dict(kind='strengthen_expression', factor=factor))
        if not dyn.get('tempo_nonconstant'):
            total = max((e[0] + e[1] for t in tracks for e in t['events']), default=4.0)
            if total >= 32:
                actions.append(dict(kind='add_tempo_shape', factor=1.0))
        elif score.get('tempo_map'):
            actions.append(dict(kind='strengthen_tempo', factor=1.12))
    # 4. naturalness
    nat = m['naturalness']
    if sub['naturalness'] < 88:
        cur = score.get('performance')
        newp = dict(cur) if isinstance(cur, dict) else {}
        newp.update(dict(realism=True))
        for k, cap in (('vibrato', 1.0), ('portamento', 1.0), ('breath', 1.0),
                       ('dynamics', 1.0), ('humanize', 1.0), ('strum', 1.0), ('bowing', 1.0)):
            newp[k] = round(min(cap, float(newp.get(k, perf_mod.PERF_DEFAULTS[k])) + (0.1 if k != 'humanize' else 0.08) * strength), 2)
        actions.append(dict(kind='performance', value=newp))
        if not (isinstance(score.get('acoustics'), dict) or score.get('acoustics') is True):
            actions.append(dict(kind='acoustics', value=dict(stage='symphony', hall_s=2.0, wet=0.34, early=0.34)))
    # 5. technical / stereo
    tech = m['technical']
    if tech.get('limiter_max_gr_db') and tech['limiter_max_gr_db'] > 8:
        actions.append(dict(kind='mix', path=['pre_mix_peak'], value=0.78))
    if m['orchestration']['stereo_correlation'] > 0.93:
        cur = mix.get('master', {}).get('width', 1.06)
        actions.append(dict(kind='mix', path=['master', 'width'], value=round(min(1.22, float(cur) + 0.05), 3)))
    if m['orchestration']['stereo_correlation'] < 0.2:
        cur = mix.get('master', {}).get('width', 1.06)
        actions.append(dict(kind='mix', path=['master', 'width'], value=round(max(0.85, float(cur) - 0.06), 3)))
    return actions


def _renormalize_tempo(score):
    """Rescale a tempo map so the existing duration_s stays exact."""
    tm = score.get('tempo_map')
    if not tm or not isinstance(tm, list):
        return
    target = float(score.get('duration_s', 0) or 0)
    if target <= 0:
        return
    tmobj = tempo_mod.TempoMap(tm)
    end = max((e[0] + e[1] for t in score.get('tracks', []) for e in t['events']), default=0.0)
    cur = tmobj.duration(end)
    holds = sum(float(p.get('hold_s', 0.0)) for p in tm if isinstance(p, dict))
    nohold = cur - holds
    if nohold <= 0.05 or target - holds <= 0.05:
        return
    f = nohold / (target - holds)
    f = max(0.5, min(2.0, f))
    new = []
    for p in tm:
        q = dict(p)
        q['bpm'] = round(max(30.0, min(300.0, float(p['bpm']) * f)), 3)
        new.append(q)
    score['tempo_map'] = new


def apply_actions(score, actions, strength=1.0):
    """Apply actions in place; returns list of human-readable change notes."""
    notes = []
    tracks = score.get('tracks', [])
    for act in actions:
        kind = act.get('kind')
        if kind == 'adjust_gains':
            for idx_s, dbv in act['corrections'].items():
                idx = int(idx_s)
                if 0 <= idx < len(tracks):
                    old = float(tracks[idx].get('gain', .7))
                    new = max(0.02, min(1.0, old * 10 ** (float(dbv) / 20.0)))
                    tracks[idx]['gain'] = round(new, 4)
                    notes.append(f"gain {tracks[idx]['instrument']} {20*math.log10(new/old):+.2f} dB")
        elif kind == 'mix':
            tgt = score.setdefault('mix', {})
            path = act['path']
            for p in path[:-1]:
                tgt = tgt.setdefault(p, {}) if isinstance(tgt.get(p), dict) or p not in tgt else tgt[p]
                if not isinstance(tgt, dict):
                    tgt = {}
                    break
            # ensure dict traversal works even if intermediate was missing
            tgt = score.setdefault('mix', {})
            for p in path[:-1]:
                if not isinstance(tgt.get(p), dict):
                    tgt[p] = {}
                tgt = tgt[p]
            tgt[path[-1]] = act['value']
            notes.append(f"mix {'.'.join(map(str, path))} = {act['value'] if not isinstance(act['value'], (dict, list)) else 'updated'}")
        elif kind == 'strengthen_expression':
            f = float(act.get('factor', 1.15)) * (0.5 + 0.5 * strength)
            n = 0
            for t in tracks:
                ex = t.get('expression')
                if ex and len(ex) >= 2:
                    vals = [float(p[1]) for p in ex]
                    mean = sum(vals) / len(vals)
                    new = []
                    for b, v in ex:
                        nv = 1.0 + (float(v) - 1.0) * f
                        new.append([float(b), round(max(0.05, min(2.0, nv)), 4)])
                    # keep strictly ascending beats
                    t['expression'] = new
                    n += 1
            notes.append(f'expression arcs strengthened x{f:.2f} on {n} tracks')
        elif kind == 'strengthen_tempo':
            tm = score.get('tempo_map')
            if tm and isinstance(tm, list):
                bpms = [float(p['bpm']) for p in tm]
                mean = sum(bpms) / len(bpms)
                f = float(act.get('factor', 1.1)) * (0.5 + 0.5 * strength)
                new = []
                for p in tm:
                    q = dict(p)
                    q['bpm'] = round(max(30.0, min(300.0, mean + (float(p['bpm']) - mean) * f)), 3)
                    new.append(q)
                score['tempo_map'] = new
                _renormalize_tempo(score)
                notes.append(f'tempo map contrast x{f:.2f} (duration re-normalised)')
        elif kind == 'add_tempo_shape':
            total = max((e[0] + e[1] for t in tracks for e in t['events']), default=16.0)
            bpm = float(score.get('bpm', 96))
            if total >= 16:
                pts = [dict(beat=0.0, bpm=round(bpm * 1.0, 3), curve='step', hold_s=0.0),
                       dict(beat=round(total * 0.72, 3), bpm=round(bpm * 1.03, 3), curve='ease', hold_s=0.0),
                       dict(beat=round(total * 0.86, 3), bpm=round(bpm * 1.0, 3), curve='ease', hold_s=0.18),
                       dict(beat=round(total, 3), bpm=round(bpm * 0.9, 3), curve='ease', hold_s=0.0)]
                score['tempo_map'] = pts
                _renormalize_tempo(score)
                notes.append('added gentle tempo shape (accel. + fermata + rit.)')
        elif kind == 'performance':
            score['performance'] = act['value']
            notes.append('performance realism parameters increased')
        elif kind == 'acoustics':
            score['acoustics'] = act['value']
            score.setdefault('room', 0.34)
            notes.append('enabled orchestral stage acoustics')
    return notes


def _prepare(score, engine=None):
    s = deepcopy(score)
    s['concert'] = True
    if engine:
        s['engine'] = engine
    if 'engine' not in s:
        instrs = {t['instrument'] for t in s.get('tracks', [])}
        s['engine'] = 'auto' if any(n not in (*VOICES, *DRUMS) for n in instrs) else 'synth'
    if not dynamic_roles(s):
        legacy = {'lead': 'main_lead', 'support': 'harmony', 'pulse': 'rhythm', 'bass': 'bass', 'accent': 'accent'}
        for t in s.get('tracks', []):
            if t.get('role') in legacy:
                t['role'] = legacy[t['role']]
        s['dynamic_roles'] = True
    assign_roles(s)
    for t in s.get('tracks', []):
        if t.get('role_map'):
            t['role'] = base_role(t, s)
    if 'performance' not in s:
        s['performance'] = dict(perf_mod.PERF_DEFAULTS)
    if 'acoustics' not in s:
        s['acoustics'] = dict(stage='symphony', hall_s=2.0, wet=float(s.get('room', 0.34)),
                              early=0.34, distance_atten_db=4.2, distance_wet=0.45,
                              predelay_ms=18.0, predelay_dist_ms=22.0, hf_damping=0.85)
        s.setdefault('room', 0.34)
    if 'mix' not in s:
        s['mix'] = dict(enabled=True, auto_eq=True, auto_compress=True, masking_aware=True,
                        auto_dynamic_eq=False, sidechain='auto')
        s['mix']['master'] = dict(limiter=True, ceiling_db=-1.2, lookahead_ms=6.0,
                                  release_ms=90.0, width=1.06, bass_mono_hz=110.0,
                                  target_peak=0.92, master_eq='auto', bus_comp='auto')
    # tempo-aware sections
    tm = tempo_mod.TempoMap.from_score(s)
    if s.get('sections'):
        s['sections'] = tm.sections(s['sections'])
        for sec in s['sections']:
            sec.pop('start_beat', None) if 'start_beat' in sec and 'start_s' in sec else None
    return s, tm


# --------------------------------------------------------------------------- iteration
def critique(score, out, rounds=4, engine=None, verbose=False):
    """Render, evaluate, adjust, re-render; keep the best take (max 4 rounds)."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    rounds = int(max(1, min(4, rounds)))
    work, tm = _prepare(score, engine)
    out.mkdir(parents=True)
    (out / 'rounds').mkdir()
    history = []
    best = None
    best_score = None
    best_folder = None
    patience = 0
    pending_actions = []
    pending_notes = []
    strength = 1.0
    for r in range(1, rounds + 1):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            render(work, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            rep = evaluate(work, tmp, tm)
            entry = dict(round=r, total=rep['total'], subscores=rep['subscores'],
                         issues=rep['issues'], actions_applied=pending_notes,
                         engine=work.get('engine'), gain_changes=[])
            history.append(entry)
            kept = False
            if best is None or rep['total'] > best['total'] + 0.05:
                kept = True
                if best is not None:
                    patience = 0
                best = deepcopy(rep)
                best_score = deepcopy(work)
                if best_folder and Path(best_folder).exists():
                    shutil.rmtree(best_folder)
                best_folder = Path(tempfile.mkdtemp(prefix='critic-best-'))
                shutil.copy2(tmp / 'music.wav', best_folder / 'music.wav')
                if (tmp / 'mix-report.json').exists():
                    shutil.copy2(tmp / 'mix-report.json', best_folder / 'mix-report.json')
                for f in tmp.glob('music.*.wav'):
                    shutil.copy2(f, best_folder / f.name)
            else:
                patience += 1
            entry['kept'] = kept
            (out / 'rounds' / f'round-{r}.json').write_text(json.dumps(entry, indent=2, ensure_ascii=False))
            if verbose:
                print(f"round {r}: total {rep['total']:.2f} {rep['subscores']} kept={kept}")
        if r >= rounds or patience >= 2:
            break
        # propose next actions from the best-so-far report
        actions = suggest_actions(best, best_score, strength=1.0 if patience == 0 else 0.55)
        if not actions:
            break
        candidate = deepcopy(best_score)
        pending_notes = apply_actions(candidate, actions, strength=1.0 if patience == 0 else 0.55)
        pending_actions = actions
        work = candidate
        tm = tempo_mod.TempoMap.from_score(work)
    # finalise: best output to top level
    for f in best_folder.iterdir():
        shutil.copy2(f, out / f.name)
    score_out = deepcopy(best_score)
    (out / 'score.json').write_text(json.dumps(score_out, indent=2, ensure_ascii=False))
    # review-like summary for the chosen take
    warnings = audit(score_out)
    reviews = dict(initial_warnings=warnings, repairs=[], warnings=warnings,
                   chosen_round=best_round if (best_round := max((h['round'] for h in history if h['kept']), default=1)) else 1,
                   rounds=history, best=best)
    (out / 'critic.json').write_text(json.dumps(reviews, indent=2, ensure_ascii=False))
    (out / 'critic-report.md').write_text(_markdown(score_out, history, best, out))
    shutil.rmtree(best_folder, ignore_errors=True)
    improvement = round(best['total'] - history[0]['total'], 2)
    return dict(out=str(out), best_round=reviews['chosen_round'], best_total=best['total'],
                baseline_total=history[0]['total'], improvement=improvement,
                scores={f'round{r}': h['total'] for r, h in [(h['round'], h) for h in history]},
                subscores_baseline=history[0]['subscores'], subscores_final=best['subscores'],
                rounds=len(history), critic_json=str(out / 'critic.json'),
                report=str(out / 'critic-report.md'))


def _markdown(score, history, best, out):
    names = ['melody_clarity', 'harmony', 'orchestration', 'dynamics', 'naturalness',
             'frequency_conflict', 'structure', 'technical']
    labels = dict(melody_clarity='主旋律清晰度', harmony='和声合理性', orchestration='配器平衡',
                  dynamics='动态表现', naturalness='音色与演奏自然度',
                  frequency_conflict='频率冲突', structure='结构与重复控制', technical='技术质量')
    lines = ['# Music Critic — 自动评价与迭代报告', '']
    lines.append('> 评分为**启发式技术指标**（频谱/能量/事件统计），不是真人审美评价；请结合试听判断。')
    lines.append('')
    lines.append('## 分数总览')
    lines.append('')
    lines.append('| 轮次 | 总分 | ' + ' | '.join(f'{labels[n]} ({int(WEIGHTS[n]*100)}%)' for n in names) + ' | 保留 |')
    lines.append('|---|---:|' + '---:|' * len(names) + '---|')
    for h in history:
        lines.append(f"| {h['round']} | **{h['total']:.2f}** | " +
                     ' | '.join(f"{h['subscores'][n]:.1f}" for n in names) +
                     f" | {'✓' if h['kept'] else ''} |")
    lines.append('')
    lines.append(f"最佳轮次：**round {max((h['round'] for h in history if h['kept']), default=1)}**；"
                 f"相对首轮提升 **{best['total'] - history[0]['total']:+.2f}** 分。")
    lines.append('')
    for h in history:
        lines.append(f"## Round {h['round']} — {h['total']:.2f}")
        if h['actions_applied']:
            lines.append('')
            lines.append('本轮应用的修改：')
            for n in h['actions_applied']:
                lines.append(f'- {n}')
        if h['issues']:
            lines.append('')
            lines.append('识别的问题：')
            for it in h['issues']:
                lines.append(f"- [{it['severity']}] {labels.get(it['area'], it['area'])}: {it['message']}")
        else:
            lines.append('')
            lines.append('未发现超过阈值的问题。')
        lines.append('')
    lines.append('## 最佳版本细节（启发式）')
    lines.append('')
    m = best['metrics']
    lines.append(f"- 主旋律：clarity {m['melody_clarity']['clarity_db']} dB，masking {m['melody_clarity']['masking_index']}，"
                 f"lead vs mix {m['melody_clarity']['lead_vs_mix_db']} dB")
    lines.append(f"- 和声：{m['harmony']['key']}（corr {m['harmony']['key_corr']}），scale fit {m['harmony']['scale_fit']}，"
                 f"dissonance {m['harmony']['dissonance']}，cadence {m['harmony']['cadence']}")
    lines.append(f"- 配器：平均 |dev| {m['orchestration']['mean_abs_deviation_db']} dB，低频占比 {m['orchestration']['low_end_share']}，"
                 f"立体声相关 {m['orchestration']['stereo_correlation']}")
    lines.append(f"- 动态：分段范围 {m['dynamics']['dynamic_range_db']} dB，micro std {m['dynamics']['micro_std_db']} dB，"
                 f"expression {m['dynamics']['expression_tracks']}")
    lines.append(f"- 频率：masking {m['frequency_conflict']['masking_index']}，mud {m['frequency_conflict']['mud_share']}，"
                 f"harsh {m['frequency_conflict']['harsh_share']}")
    lines.append(f"- 结构：novelty {m['structure']['section_novelty']}，重复小节 {m['structure']['duplicated_bar_fraction']}")
    lines.append(f"- 技术：peak {m['technical']['peak']} ({m['technical']['peak_dbfs']} dBFS)，active {m['technical']['active_dbfs']} dBFS，"
                 f"crest {m['technical']['crest_db']} dB，limiter max GR {m['technical']['limiter_max_gr_db']} dB")
    lines.append('')
    lines.append('## 说明与局限')
    lines.append('')
    lines.append('- 权重按用户方案：主旋律清晰度 20%、和声合理性 15%、配器平衡 15%、动态表现 15%、音色与演奏自然度 10%、频率冲突 10%、结构与重复控制 10%、技术质量 5%。')
    lines.append('- 所有指标来自信号与事件统计（如 lead/伴奏能量比、频谱遮蔽、和声外音与不协和音程采样、role 目标偏差、分段响度、条带能量占比、小节签名重复率等），阈值与映射为启发式；不能替代真人听感。')
    lines.append('- 迭代只修改演奏/混音/平衡参数（增益、expression、tempo map 动态、EQ、限幅、sidechain、vibrato/portamento/breath 等），不改写音符；结构/和声/配器本身的根本问题只能被报告，不能被自动重写。')
    lines.append('- 最多四轮；每轮把上一轮最佳版本作为起点，只保留总分更高的版本；若连续两轮无提升则提前停止。')
    lines.append('- 复现：`python3 scripts/music_critic.py <score.json> <new-dir> --rounds 4`。')
    lines.append('')
    return '\n'.join(lines)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('score', nargs='?', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--brief', help='compose a new score from this brief first')
    p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--engine', choices=['auto', 'gm', 'vsco', 'vpo', 'synth'])
    p.add_argument('--seed', type=int, default=1966)
    p.add_argument('--seconds', type=float)
    p.add_argument('--bpm', type=int)
    p.add_argument('--moods', nargs='+')
    p.add_argument('--instruments', nargs='+')
    a = p.parse_args()
    if a.brief:
        from compose import compose
        sc = compose(a.brief, a.seed, seconds=a.seconds, bpm=a.bpm,
                     moods=a.moods or None, instruments=a.instruments or None, concert=True)
        eng = a.engine or ('auto' if any(t['instrument'] not in (*VOICES, *DRUMS) for t in sc['tracks']) else 'synth')
        rep = critique(sc, a.output, rounds=a.rounds, engine=eng, verbose=True)
    else:
        if not a.score:
            p.error('score.json or --brief is required')
        sc = json.loads(a.score.read_text())
        rep = critique(sc, a.output, rounds=a.rounds, engine=a.engine, verbose=True)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('subscores_baseline', 'subscores_final')}, indent=2, ensure_ascii=False))
