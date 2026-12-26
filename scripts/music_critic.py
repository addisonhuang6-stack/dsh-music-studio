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
import tracks as trackmod
from ensemble import render, VOICES, DRUMS, uses_modern
from refine import (RANGES, ROLE_RELATIVE_DB, LEAD_ROLES, audit, assign_roles, base_role,
                    dynamic_roles, normalize_role_map, role_offsets, role_spans,
                    repair_repeats)

SR = 44100
EVALUATOR_VERSION = '2.1'
ENGINE_VERSION = '2.2'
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
def _track_role_at(track, beat):
    rm = track.get('role_map')
    if rm:
        for r in rm:
            a = float(r.get('start_beat', r.get('start', 0.0)))
            b = float(r.get('end_beat', r.get('end', 1e9)))
            if a <= beat < b:
                return r.get('role') or 'support'
        return rm[-1].get('role') or 'support'
    return track.get('role') or 'support'


def _end_beat(score):
    end = 0.0
    for tr in score.get('tracks', []):
        for e in tr.get('events', []):
            end = max(end, float(e[0]) + float(e[1]))
        for r in tr.get('role_map') or []:
            end = max(end, float(r.get('end_beat', r.get('end', 0.0))))
    return end


def _melody_bounds(score, bounds, tm):
    """Section bounds plus any role_map boundaries, in seconds."""
    dur = bounds[-1]
    pts = set(bounds)
    for t in score.get('tracks', []):
        for r in t.get('role_map') or []:
            for key in ('start_beat', 'end_beat', 'start', 'end'):
                if r.get(key) is not None:
                    t0 = tm.time_for_start(float(r[key]))
                    if 0.05 < t0 < dur - 0.05:
                        pts.add(round(t0, 3))
    out = [0.0]
    for b in sorted(pts):
        if b - out[-1] > 0.05:
            out.append(b)
    if dur - out[-1] > 0.05:
        out.append(dur)
    else:
        out[-1] = dur
    return out


def _metric_melody(score, mix, stems, names, roles, tm, bounds, section_meta):
    """Melody clarity measured against the **actual main lead of each section**.

    ``role_map`` is honoured: a counter-melody is accompaniment in the section
    where it is not the main lead, and becomes the lead where the map says so.
    Clarity/masking reuse the masking detector inside each segment so that the
    lead's own spectral bands determine the comparison.
    """
    tracks = score.get('tracks', [])
    tids = trackmod.track_ids(score)
    seg_bounds = _melody_bounds(score, bounds, tm)
    seg_rows = []
    for a, b in zip(seg_bounds, seg_bounds[1:]):
        ia, ib = int(round(a * SR)), int(round(b * SR))
        if ib - ia < SR // 10 or len(stems) != len(tracks):
            continue
        mid_t = (a + b) / 2.0
        beat = tm.beat(mid_t)
        roles_seg = [_track_role_at(t, beat) for t in tracks]
        lead_idx = [i for i, r in enumerate(roles_seg) if r in LEAD_ROLES]
        fallback = False
        if not lead_idx:
            lead_idx = [i for i, t in enumerate(tracks) if (t.get('role') or 'support') in LEAD_ROLES]
            fallback = True
        if not lead_idx:
            act = [_active_db(stems[i][ia:ib]) for i in range(len(tracks))]
            lead_idx = [int(np.argmax(act))] if act else []
            fallback = True
        if not lead_idx:
            continue
        sliced = [s[ia:ib] for s in stems]
        mk = mixing.detect_masking(sliced, SR, roles_seg, names, lead_idx, tids=tids)
        lead_audio = sum((sliced[i] for i in lead_idx), np.zeros((ib - ia, 2), dtype=np.float32))
        lead_active = _active_db(lead_audio)
        mix_active = _active_db(mix[ia:ib])
        rel = lead_active - mix_active
        # audio check: is a declared lead actually the dominant melodic track?
        pitched = [i for i, t in enumerate(tracks)
                   if t['instrument'] not in PERC and roles_seg[i] not in ('bass',)]
        dom_idx, lead_dom, lead_rank = None, True, 0
        if pitched:
            act = {i: _active_db(sliced[i]) for i in pitched}
            order = sorted(pitched, key=lambda i: act[i], reverse=True)
            dom_idx = order[0]
            ranks = [order.index(i) + 1 for i in lead_idx if i in act]
            lead_rank = min(ranks) if ranks else 0
            lead_max = max((act[i] for i in lead_idx if i in act), default=-120.0)
            # identity by track index/dominance, never by instrument name:
            # a different violin that is louder must NOT count as the declared lead
            lead_dom = bool(dom_idx in lead_idx or lead_max >= act[dom_idx] - 1.0)
        seg_rows.append(dict(a=a, b=b, clarity=mk['clarity_db'], masking=mk['masking_index'],
                             rel=rel, lead_active=lead_active, mix_active=mix_active,
                             leads=lead_idx, roles=roles_seg, fallback=fallback,
                             dom_idx=dom_idx, lead_dom=lead_dom, lead_rank=lead_rank,
                             bands=mk.get('bands', []), conflicts=mk.get('conflicts', [])))
    if not seg_rows:
        return dict(score=40.0, clarity_db=0.0, min_section_clarity_db=0.0, masking_index=1.0,
                    lead_vs_mix_db=-12.0, lead_tracks=[], sections=[], conflicts=[],
                    worst_bands=[], bands=[], fallback_sections=[], fallback=True,
                    sub=dict(clarity=0.0, masking=0.0, level=0.0),
                    note='no stems/segments available')
    sections = []
    for k, (sa, sb) in enumerate(zip(bounds, bounds[1:])):
        rows = [r for r in seg_rows if sa - 1e-6 <= (r['a'] + r['b']) / 2 < sb + 1e-6]
        if not rows:
            continue
        dur = sum(r['b'] - r['a'] for r in rows)

        def wavg(key):
            return sum(r[key] * (r['b'] - r['a']) for r in rows) / max(1e-9, dur)

        leads = []
        for r in rows:
            for i in r['leads']:
                if i not in leads:
                    leads.append(i)
        meta = section_meta[k] if k < len(section_meta) else {}
        doms = {}
        for r in rows:
            if r['dom_idx'] is not None:
                doms[r['dom_idx']] = doms.get(r['dom_idx'], 0.0) + (r['b'] - r['a'])
        dom_idx = max(doms, key=doms.get) if doms else None
        sections.append(dict(
            index=k, name=meta.get('name', f'S{k+1}'), start_s=round(sa, 4), end_s=round(sb, 4),
            start_beat=meta.get('start_beat'),
            lead_tracks=[names[i] for i in leads],
            lead_track_ids=[tids[i] for i in leads],
            lead_indices=[i + 1 for i in leads],
            clarity_db=round(wavg('clarity'), 2), masking_index=round(wavg('masking'), 4),
            lead_vs_mix_db=round(wavg('rel'), 2),
            lead_dominant=all(r['lead_dom'] for r in rows),
            lead_rank=min((r['lead_rank'] for r in rows if r['lead_rank']), default=0),
            dominant_track=(names[dom_idx] if dom_idx is not None else None),
            dominant_track_id=(tids[dom_idx] if dom_idx is not None else None),
            dominant_index=(dom_idx + 1 if dom_idx is not None else None),
            fallback=any(r['fallback'] for r in rows)))
    dur = sum(r['b'] - r['a'] for r in seg_rows)

    def wavg_all(key):
        return sum(r[key] * (r['b'] - r['a']) for r in seg_rows) / max(1e-9, dur)

    clarity = wavg_all('clarity')
    mask = wavg_all('masking')
    rel = wavg_all('rel')
    # aggregate masking bands for frequency-conflict reporting
    bands_agg = []
    for bi in range(len(mixing.BANDS)):
        vals = [(r['bands'][bi]['masking'], r['b'] - r['a'], r['bands'][bi])
                for r in seg_rows if bi < len(r['bands']) and r['bands'][bi].get('lead_share', 0) > 0]
        if not vals:
            continue
        wsum = sum(w for _, w, _ in vals)
        best = max(vals, key=lambda x: x[0])[2]
        bands_agg.append(dict(lo=best['lo'], hi=best['hi'],
                              masking=round(sum(m * w for m, w, _ in vals) / wsum, 3),
                              culprits=best.get('culprits', []),
                              lead_share=round(sum(b.get('lead_share', 0) * w for _, w, b in vals) / wsum, 3)))
    bands_agg.sort(key=lambda x: x['masking'], reverse=True)
    conflicts = []
    for r in seg_rows:
        for c in r['conflicts']:
            cc = dict(c)
            cc['segment_s'] = round(r['a'], 2)
            conflicts.append(cc)
    confl_sorted = sorted(conflicts, key=lambda c: c.get('masking', 0), reverse=True)[:6]
    clarity_score = float(np.clip(50 + clarity * 6.0, 0, 100))
    mask_score = float(np.clip(100 * (1 - mask), 0, 100))
    if rel < -12:
        level_score = float(np.clip(100 - (-12 - rel) * 8, 0, 100))
    elif rel > -2:
        level_score = float(np.clip(100 - (rel + 2) * 10, 0, 100))
    else:
        level_score = 100.0
    score = 0.7 * clarity_score + 0.2 * mask_score + 0.1 * level_score
    lead_union = []
    for r in seg_rows:
        for i in r['leads']:
            if i not in lead_union:
                lead_union.append(i)
    return dict(score=round(float(score), 1), clarity_db=round(float(clarity), 2),
                min_section_clarity_db=round(min(s['clarity_db'] for s in sections), 2) if sections else 0.0,
                masking_index=round(float(mask), 4), lead_vs_mix_db=round(float(rel), 2),
                lead_tracks=[names[i] for i in lead_union],
                lead_track_ids=[tids[i] for i in lead_union],
                lead_indices=[i + 1 for i in lead_union], sections=sections,
                conflicts=confl_sorted,
                worst_bands=[dict(band=f"{b['lo']}-{b['hi']}Hz", masking=b['masking'],
                                  culprits=[c['track'] for c in b.get('culprits', [])[:2]])
                             for b in bands_agg[:4]],
                bands=bands_agg,
                fallback_sections=[s['name'] for s in sections if not s['lead_dominant']],
                sub=dict(clarity=round(clarity_score, 1), masking=round(mask_score, 1),
                         level=round(level_score, 1)),
                note='lead set evaluated per section/role_map segment; counter-melodies count as accompaniment')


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
    tids = trackmod.track_ids(score)
    offsets = role_offsets(score) if dynamic_roles(score) else None
    stems_available = len(stems) == len(tracks)
    levels = [_active_db(s) for s in stems] if stems_available else []
    # effective role for the track (most prominent role)
    eff_roles = []
    for i, tr in enumerate(tracks):
        if tr.get('role_map'):
            eff_roles.append(base_role(tr, score))
        else:
            eff_roles.append(tr.get('role') or 'support')
    leads = [i for i, r in enumerate(eff_roles) if r in LEAD_ROLES]
    lead_levels = [levels[i] for i in leads if i < len(levels)]
    lead_ref = (float(np.mean(lead_levels)) if lead_levels
                else (max(levels) if levels else -60.0))
    rel_table = ROLE_RELATIVE_DB if dynamic_roles(score) else ROLE_REL_LEGACY
    weights = dict(main_lead=1.0, lead=1.0, counter_melody=.9, bass=1.0, harmony=.8,
                   background=.7, rhythm=.75, accent=.55, support=.75, pulse=.75)
    devs, wsum, wdev, wdev_ex = [], 0.0, 0.0, 0.0
    audible = 0
    for i, tr in enumerate(tracks):
        if i >= len(levels):
            continue
        lv = levels[i]
        role = eff_roles[i]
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
        devs.append(dict(track=i + 1, track_index=i + 1, track_id=tids[i],
                         instrument=tr['instrument'], role=role,
                         actual_dbfs=round(lv, 2), expected_dbfs=round(expected, 2),
                         deviation_db=round(dev, 2),
                         excess_db=round(max(0.0, abs(dev) - 2.0), 2)))
    mad = wdev / max(1e-9, wsum)
    mad_ex = wdev_ex / max(1e-9, wsum)
    # if stems are absent the per-track balance cannot be measured; use a neutral 50
    dev_score = 100 * math.exp(-mad_ex / 3.2) if wsum > 0 else 50.0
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
    return dict(score=round(float(score), 1), stems_available=bool(stems_available),
                lead_ref_dbfs=(round(lead_ref, 2) if stems_available else None),
                mean_abs_deviation_db=round(mad, 2), mean_excess_deviation_db=round(mad_ex, 2),
                deviations=devs,
                low_end_share=round(low_share, 3), lr_balance_db=round(lr, 2),
                stereo_correlation=round(corr, 3), audible_tracks=audible,
                total_tracks=len(tracks), sub=dict(deviation=round(dev_score, 1),
                                                   low_end=round(low_score, 1),
                                                   stereo=round(stereo_score, 1)))


def _infer_section_beats(score):
    """Recover section start beats from role_map boundaries for older scores.

    Early critic builds wrote sections without ``start_beat``; their role_map
    boundaries still carry the real musical section starts.  Only used when the
    count matches the section count exactly.
    """
    end = _end_beat(score)
    beats = set()
    for t in score.get('tracks', []):
        for r in t.get('role_map') or []:
            for key in ('start_beat', 'end_beat', 'start', 'end'):
                if r.get(key) is not None:
                    b = float(r[key])
                    if 0.0 <= b < end - 0.01:
                        beats.add(b)
    return sorted(beats)


def _section_info(score, duration, tm=None):
    """Section bounds from tempo-computed start times, plus timeline diagnostics."""
    tm = tm or tempo_mod.TempoMap.from_score(score)
    secs = [dict(x) for x in (score.get('sections') or [])]
    if secs and any(x.get('start_beat') is None for x in secs):
        inferred = _infer_section_beats(score)
        if len(inferred) == len(secs):
            order = sorted(range(len(secs)), key=lambda i: float(secs[i].get('start_s', 0) or 0))
            for pos, idx in enumerate(order):
                secs[idx]['start_beat'] = inferred[pos]
    items, errs = [], []
    if secs:
        for i, sec in enumerate(secs):
            if sec.get('start_beat') is not None:
                comp = tm.time_for_start(float(sec['start_beat']))
            elif sec.get('start_s') is not None:
                comp = float(sec['start_s'])
            else:
                comp = 0.0
            rec = sec.get('start_s')
            rec = comp if rec is None else float(rec)
            err = (rec - comp) * 1000.0
            items.append(dict(index=i, name=sec.get('mood') or sec.get('name') or f'S{i + 1}',
                              start_s=round(float(comp), 4), recorded_start_s=round(float(rec), 4),
                              start_beat=sec.get('start_beat'), error_ms=round(err, 2)))
            errs.append(abs(err))
        items.sort(key=lambda x: x['start_s'])
        starts = sorted({0.0} | {x['start_s'] for x in items if 0 <= x['start_s'] < duration - 0.05})
        bounds = starts + [duration]
        meta = []
        for a, b in zip(bounds, bounds[1:]):
            mid = (a + b) / 2.0
            hit = [x for x in items if x['start_s'] <= mid + 1e-6]
            m = hit[-1] if hit else None
            meta.append(dict(index=len(meta), name=(m['name'] if m else f'S{len(meta) + 1}'),
                             start_beat=(m.get('start_beat') if m else None),
                             start_s=round(a, 4),
                             recorded_start_s=(m.get('recorded_start_s') if m else None),
                             error_ms=(m.get('error_ms') if m else 0.0)))
    else:
        n = 4 if duration >= 8 else 1
        bounds = [round(duration * i / n, 3) for i in range(n + 1)]
        meta = [dict(index=k, name=f'S{k + 1}', start_beat=None, start_s=bounds[k],
                     recorded_start_s=None, error_ms=0.0) for k in range(n)]
    if len(bounds) < 2:
        bounds = [0.0, duration]
        meta = [dict(index=0, name='S1', start_beat=None, start_s=0.0,
                     recorded_start_s=None, error_ms=0.0)]
    max_err = round(max(errs), 2) if errs else 0.0
    timeline = dict(recorded=items, computed=meta, max_error_ms=max_err,
                    stale=bool(max_err > 5.0),
                    note='section bounds are computed from start_beat through TempoMap; recorded start_s is compared')
    return bounds, meta, timeline


def _metric_dynamics(score, mix, bounds, duration):
    """Audio-only dynamics: section contrast, smoothness, micro/local movement, crest."""
    # a single-section piece still gets a contrast measurement from 4 equal windows
    sec_bounds = bounds
    if len(bounds) == 2 and duration >= 6:
        sec_bounds = [round(duration * i / 4.0, 3) for i in range(5)]
    sec_db, sec_rms = [], []
    for a, b in zip(sec_bounds, sec_bounds[1:]):
        seg = mix[int(a * SR):int(b * SR)]
        sec_db.append(round(_db(_rms(seg)), 2))
        sec_rms.append(_active_db(seg))
    rng = max(sec_rms) - min(sec_rms) if len(sec_rms) > 1 else 0.0
    contrast = float(np.clip((rng - 0.8) / 4.0 * 100, 0, 100))
    deltas = [abs(b - a) for a, b in zip(sec_rms, sec_rms[1:])]
    jump_pen = float(np.mean([max(0.0, d - 9.0) for d in deltas])) * 8 if deltas else 0.0
    smooth = float(np.clip(100 - jump_pen - ((max(deltas) - 9.0) * 4 if deltas else 0), 0, 100))
    wins = [_db(_rms(mix[i:i + SR])) for i in range(0, len(mix), SR) if len(mix[i:i + SR])]
    micro_std = float(np.std(wins)) if len(wins) > 2 else 0.0
    micro = float(np.clip((micro_std - 0.5) / 2.5 * 100, 0, 100))
    hop2 = SR // 2
    w2 = [_db(_rms(mix[i:i + hop2])) for i in range(0, len(mix), hop2) if len(mix[i:i + hop2])]
    local = float(np.mean([abs(b - a) for a, b in zip(w2, w2[1:])])) if len(w2) > 2 else 0.0
    local_score = float(np.clip((local - 0.3) / 1.7 * 100, 0, 100))
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    crest = _db(peak) - _db(_rms(mix))
    crest_score = 100.0 if 10.0 <= crest <= 22.0 else float(np.clip(100 - abs(crest - 16.0) * 8, 0, 100))
    score = 0.40 * contrast + 0.12 * smooth + 0.22 * micro + 0.16 * local_score + 0.10 * crest_score
    return dict(score=round(float(score), 1), section_dbfs=sec_db, section_active_dbfs=sec_rms,
                windows=len(sec_bounds) - 1,
                dynamic_range_db=round(rng, 2), contrast_score=round(contrast, 1),
                smoothness_score=round(smooth, 1), micro_std_db=round(micro_std, 2),
                local_dynamics_db=round(local, 2), crest_db=round(crest, 2),
                sub=dict(contrast=round(contrast, 1), smoothness=round(smooth, 1),
                         micro=round(micro, 1), local=round(local_score, 1),
                         crest=round(crest_score, 1)),
                note='audio-derived; expression/tempo/velocity usage is reported in diagnostics.feature_coverage')


def _metric_naturalness(score, mix, duration):
    """Audio-only naturalness: timbre balance, stereo image, envelope/edges.

    Deliberately does NOT read ``performance``/``acoustics``/``mix`` flags, so the
    same audio file always receives the same score regardless of configuration.
    Feature/configuration coverage is reported separately as a non-scored diagnostic.
    """
    cent = _centroid(mix)
    high = _band_share(mix, 6000, 16000)
    low = _band_share(mix, 30, 250)
    mud = _band_share(mix, 150, 500)
    harsh = _band_share(mix, 2000, 5000)
    spec = 100.0
    if cent < 600:
        spec -= min(40.0, (600 - cent) / 10.0)
    elif cent > 3600:
        spec -= min(40.0, (cent - 3600) / 80.0)
    if high > 0.18:
        spec -= min(35.0, (high - 0.18) * 350.0)
    if low < 0.07:
        spec -= min(25.0, (0.07 - low) * 250.0)
    elif low > 0.44:
        spec -= min(30.0, (low - 0.44) * 250.0)
    if mud > 0.40:
        spec -= min(25.0, (mud - 0.40) * 300.0)
    if harsh > 0.22:
        spec -= min(30.0, (harsh - 0.22) * 350.0)
    spec = float(np.clip(spec, 0, 100))
    L, R = mix[:, 0], mix[:, 1]
    lr = _db(_rms(L)) - _db(_rms(R))
    corr = float(np.corrcoef(L, R)[0, 1]) if len(L) > 10 and np.std(L) > 0 and np.std(R) > 0 else 1.0
    stereo = 100.0
    if corr > 0.90:
        stereo -= min(45.0, (corr - 0.90) * 300.0)
    elif corr < 0.20:
        stereo -= min(40.0, (0.20 - corr) * 200.0)
    if abs(lr) > 1.5:
        stereo -= min(20.0, (abs(lr) - 1.5) * 8.0)
    stereo = float(np.clip(stereo, 0, 100))
    wins = [_db(_rms(mix[i:i + SR])) for i in range(0, len(mix), SR) if len(mix[i:i + SR])]
    micro_std = float(np.std(wins)) if len(wins) > 2 else 0.0
    micro_score = 100.0
    if micro_std < 1.2:
        micro_score -= min(40.0, (1.2 - micro_std) * 40.0)
    elif micro_std > 6.0:
        micro_score -= min(30.0, (micro_std - 6.0) * 25.0)
    micro_score = float(np.clip(micro_score, 0, 100))
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    crest = _db(peak) - _db(_rms(mix))
    crest_score = 100.0 if 10.0 <= crest <= 22.0 else float(np.clip(100 - abs(crest - 16.0) * 8, 0, 100))

    def seg_rms(seg):
        return _rms(seg) if len(seg) else 0.0

    tail = seg_rms(mix[-int(0.02 * SR):])
    before_tail = seg_rms(mix[-int(0.22 * SR):-int(0.02 * SR)])
    head = seg_rms(mix[:int(0.01 * SR)])
    after_head = seg_rms(mix[int(0.01 * SR):int(0.07 * SR)])
    out_ratio = tail / max(1e-9, before_tail)
    in_ratio = head / max(1e-9, after_head)
    edge = 100.0
    if out_ratio > 0.35:
        edge -= min(50.0, (out_ratio - 0.35) * 120.0)
    if in_ratio > 0.90:
        edge -= min(30.0, (in_ratio - 0.90) * 100.0)
    edge = float(np.clip(edge, 0, 100))
    envelope = 0.45 * micro_score + 0.35 * crest_score + 0.20 * edge
    score = 0.35 * spec + 0.20 * stereo + 0.45 * envelope
    return dict(score=round(float(score), 1), spectral_centroid_hz=round(cent, 1),
                high_share=round(high, 3), low_share=round(low, 3), mud_share=round(mud, 3),
                harsh_share=round(harsh, 3), stereo_correlation=round(corr, 3),
                lr_balance_db=round(lr, 2), micro_std_db=round(micro_std, 2),
                crest_db=round(crest, 2), fade_out_ratio=round(out_ratio, 3),
                fade_in_ratio=round(in_ratio, 3),
                sub=dict(spectral=round(spec, 1), stereo=round(stereo, 1),
                         envelope=round(envelope, 1), micro=round(micro_score, 1),
                         crest=round(crest_score, 1), edge=round(edge, 1)),
                note='audio-only; configuration/feature coverage is reported separately and never enters this score')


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
    worst = [dict(band=f"{b['lo']}-{b['hi']}Hz", masking=b['masking'],
                  culprits=[c['track'] for c in b.get('culprits', [])[:2]])
             for b in masks.get('bands', []) if b.get('masking', 0) > 0.3][:4]
    return dict(score=round(float(score), 1), masking_index=round(m, 4),
                clarity_db=round(clarity, 2), mud_share=round(mud, 3),
                harsh_share=round(harsh, 3), air_share=round(air, 3),
                worst_bands=worst, conflicts=masks.get('conflicts', [])[:4],
                sub=dict(masking=round(mask_score, 1), mud=round(mud_score, 1),
                         harsh=round(harsh_score, 1)))


def _bar_signatures(tracks, tids=None):
    """Per-bar event signatures for repetition analysis (identity = track id)."""
    tids = tids or [f'track-{i + 1}' for i in range(len(tracks))]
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
                    items.append((tids[ti], round(s - b * 4, 2), tuple(sorted(p))))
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
    sigs = _bar_signatures(tracks, trackmod.track_ids(score))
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


def _dc_channels(mix):
    """DC offset per channel: max absolute channel mean + independent L/R means."""
    if len(mix) == 0:
        return 0.0, 0.0, 0.0
    means = np.mean(mix, axis=0) if mix.ndim == 2 else np.array([float(np.mean(mix))])
    left = float(means[0])
    right = float(means[1]) if len(means) > 1 else left
    return max(abs(left), abs(right)), left, right


def _metric_technical(score, mix, stems, folder, duration, warnings, duration_info=None):
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    rms = _rms(mix)
    active = _active_db(mix)
    crest = _db(peak) - _db(rms)
    dc, dc_left, dc_right = _dc_channels(mix)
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
    if dc > 0.002:
        score -= 10
        issues.append(f'DC offset: L {dc_left:+.5f}, R {dc_right:+.5f} (max |mean| {dc:.5f})')
    duration_ok = True
    if duration_info:
        target = duration_info.get('target_s')
        actual = duration_info.get('actual_s')
        tempo_s = duration_info.get('tempo_s')
        if target is not None and actual is not None and not duration_info['checks'].get('target_matches_actual', True):
            score -= 25
            duration_ok = False
            issues.append('duration mismatch: ' + '; '.join(duration_info.get('issues', [])))
        elif target is None and actual is not None and not duration_info.get('ok', True):
            score -= 10
            duration_ok = False
            issues.append('duration mismatch: ' + '; '.join(duration_info.get('issues', [])))
        elif target is not None and tempo_s is not None and not duration_info['checks'].get('target_matches_tempo', True):
            # target vs natural tempo-map length differs (e.g. intentional trim/pad): report, no penalty
            issues.append(f'target {target}s vs tempo-map {tempo_s}s: '
                          f'{(target - tempo_s) * 1000:+.0f} ms (reported; actual follows target)')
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
                crest_db=round(crest, 2), clipped_samples=clipped,
                dc=round(dc, 6), dc_left=round(dc_left, 6), dc_right=round(dc_right, 6),
                dc_channels=dict(left=round(dc_left, 6), right=round(dc_right, 6),
                                 max_abs_mean=round(dc, 6)),
                duration_s=round(secs, 3),
                duration=duration_info, duration_ok=bool(duration_ok),
                stem_sum_max_diff_lsb=round(stem_diff, 2) if stem_diff is not None else None,
                limiter_max_gr_db=lim.get('max_gr_db') if lim else None,
                audit_warnings=warnings, issues=issues)


# --------------------------------------------------------------------------- evaluation
def _metric_feature_coverage(score, tracks):
    """Non-scored diagnostic: how much of the expressive/production feature set is configured.

    This is intentionally NOT part of the total.  It tells a reader whether a
    piece uses tempo shaping, dynamic roles, performance realism, stage
    acoustics, the mixing chain, expression curves and register/velocity craft,
    without pretending that configuration alone makes audio sound better.
    """
    pitched = [t for t in tracks if t['instrument'] not in PERC]
    perf_pts, used, wsum = 0.0, set(), 0.0
    for t in pitched:
        oo = perf_mod.realism_options(score, t)
        if not oo:
            wsum += 1.0
            continue
        p = 0.35
        if oo.get('humanize', 0) > 0:
            used.add('humanize')
        if t['instrument'] in VIB_OK and oo.get('vibrato', 0) > 0:
            p += 0.20 * min(1.0, oo['vibrato'] / 0.7); used.add('vibrato')
        if t['instrument'] in PORT_OK and oo.get('portamento', 0) > 0:
            p += 0.15 * min(1.0, oo['portamento'] / 0.7); used.add('portamento')
        if t['instrument'] in BREATH_OK and oo.get('breath', 0) > 0:
            p += 0.15 * min(1.0, oo['breath'] / 0.8); used.add('breath')
        if oo.get('dynamics', 0) > 0:
            p += 0.15 * min(1.0, oo['dynamics'] / 0.7); used.add('dynamics')
        if t['instrument'] in STRUM_OK and oo.get('strum', 0) > 0:
            p += 0.10 * min(1.0, oo['strum'] / 0.7); used.add('strum')
        if t['instrument'] in STRINGS_OK and oo.get('bowing', 0) > 0:
            p += 0.10 * min(1.0, oo['bowing'] / 0.7); used.add('bowing')
        if oo.get('pitch_bend') and t.get('pitch_bend'):
            used.add('pitch_bend')
        perf_pts += min(1.0, p)
        wsum += 1.0
    perf = 100.0 * (perf_pts / max(1.0, wsum)) if pitched else 0.0
    ex = sum(1 for t in pitched if (t.get('expression') and len(t['expression']) >= 2 and
                                    max(float(p[1]) for p in t['expression']) - min(float(p[1]) for p in t['expression']) > 0.02))
    expr = 100.0 * ex / max(1, len(pitched))
    maps = sum(1 for t in tracks if t.get('role_map'))
    intents = sum(1 for t in tracks if t.get('lead_intent'))
    has_counter = any(t.get('role') == 'counter_melody' or
                      any(r.get('role') == 'counter_melody' for r in (t.get('role_map') or []))
                      for t in tracks)
    dyn = min(100.0, (35.0 if maps else 0.0) + (25.0 if has_counter else 0.0) +
              (20.0 if intents else 0.0) + (20.0 if maps and has_counter else 0.0))
    tempo = 0.0
    try:
        tm = tempo_mod.TempoMap.from_score(score)
        if not tm.is_constant:
            rng = float(tm.bpms.max() - tm.bpms.min())
            holds = len([h for h in tm.holds if h > 0])
            tempo = min(100.0, 45.0 + rng * 4.0 + holds * 10.0)
    except Exception:
        tm = None
    ac = score.get('acoustics')
    acoust = 0.0
    if isinstance(ac, dict) or ac is True:
        cfg = ac if isinstance(ac, dict) else {}
        acoust = 60.0
        wet = float(cfg.get('wet', score.get('room', 0.34)))
        if 0.15 <= wet <= 0.55:
            acoust += 15
        if 1.0 <= float(cfg.get('hall_s', 2.0)) <= 3.0:
            acoust += 10
        try:
            st = acoustics.stage_report(score)['tracks']
            if len({(round(r['pan'], 2), round(r['depth'], 2)) for r in st}) >= min(5, len(st)):
                acoust += 10
            if len({r['group'] for r in st}) >= 3:
                acoust += 5
        except Exception:
            pass
        acoust = min(100.0, acoust)
    mix = score.get('mix') if isinstance(score.get('mix'), dict) else {}
    mbits = []
    if mix.get('auto_eq', True):
        mbits.append('auto_eq')
    if mix.get('auto_compress', True):
        mbits.append('auto_compress')
    if mix.get('masking_aware', True):
        mbits.append('masking_aware')
    if mix.get('auto_dynamic_eq'):
        mbits.append('auto_dynamic_eq')
    if mix.get('dynamic_eq'):
        mbits.append('dynamic_eq')
    if mix.get('sidechain', 'auto') not in (False, None):
        mbits.append('sidechain')
    mm = mix.get('master') or {}
    if mm.get('limiter', True):
        mbits.append('limiter')
    if mm.get('master_eq', 'auto'):
        mbits.append('master_eq')
    mixscore = 100.0 * len(mbits) / 8.0
    total_notes = outside = 0
    for t in tracks:
        lo, hi = RANGES.get(t['instrument'], (0, 127))
        for e in t['events']:
            for k in (e[2] if isinstance(e[2], list) else [e[2]]):
                total_notes += 1
                if not lo <= k <= hi:
                    outside += 1
    reg = float(np.clip(100 - (outside / max(1, total_notes)) * 400, 0, 100))
    vspread = []
    for t in pitched:
        vs = [e[3] for e in t['events']]
        if len(vs) >= 4:
            vspread.append(float(np.percentile(vs, 90) - np.percentile(vs, 10)))
    vel = float(np.mean(vspread)) if vspread else 0.0
    vel_score = float(np.clip(vel / 0.12 * 100, 0, 100))
    arts = {t.get('articulation', 'auto') for t in pitched} | {a[2] for t in pitched for a in (t.get('articulations') or [])}
    art_score = min(100.0, 40.0 + 20.0 * max(0, len(arts) - 1))
    craft = 0.45 * reg + 0.35 * vel_score + 0.20 * art_score
    total = (0.32 * perf + 0.12 * expr + 0.13 * dyn + 0.14 * tempo + 0.10 * acoust +
             0.09 * mixscore + 0.10 * craft)
    return dict(total=round(float(total), 1), performance_model=round(perf, 1),
                expression=round(expr, 1), dynamic_roles=round(dyn, 1),
                tempo_shaping=round(tempo, 1), acoustics=round(acoust, 1),
                mix_chain=round(mixscore, 1), score_craft=round(craft, 1),
                register_fit=round(reg, 1), velocity_diversity=round(vel_score, 1),
                features=sorted(used | set(mbits) |
                                ({'tempo_map'} if tempo else set()) |
                                ({'role_map'} if maps else set()) |
                                ({'acoustics'} if acoust else set())),
                note='feature/configuration coverage only; NOT audio quality and NOT included in total')


def evaluate(score, folder, tm=None, warnings=None):
    """Evaluate a rendered score folder under Engine v2.2 / evaluator v2.1+.

    Identity is by unique track_id / 1-based index (never instrument name):
    melody clarity uses each section's actual main lead from ``role_map``;
    dynamics and naturalness are audio-only; section bounds follow the tempo map;
    three-way duration (target vs tempo-map vs WAV) and per-channel DC offset are
    reported; configuration coverage is reported separately (weight 0).
    """
    folder = Path(folder)
    tracks = score.get('tracks', [])
    tids = trackmod.track_ids(score)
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
    duration = frames / SR
    bounds, section_meta, timeline = _section_info(score, duration, tm)
    end_beat = max((e[0] + e[1] for t in tracks for e in t['events']), default=0.0)
    duration_info = tempo_mod.duration_report(score, actual_s=duration, tm=tm, end_beat=end_beat)
    if warnings is None:
        warnings = audit(score)
    melody = _metric_melody(score, mix, stems, names, roles, tm, bounds, section_meta)
    metrics = dict(
        melody_clarity=melody,
        harmony=_metric_harmony(score, end_beat),
        orchestration=_metric_orchestration(score, mix, stems, names, roles, tm),
        dynamics=_metric_dynamics(score, mix, bounds, duration),
        naturalness=_metric_naturalness(score, mix, duration),
        frequency_conflict=_metric_frequency(score, mix, melody, stems),
        structure=_metric_structure(score, mix, bounds, tracks, duration, melody, tm),
        technical=_metric_technical(score, mix, stems, folder, duration, warnings,
                                    duration_info=duration_info),
    )
    coverage = _metric_feature_coverage(score, tracks)
    subs = {k: v['score'] for k, v in metrics.items()}
    total = sum(WEIGHTS[k] * subs[k] for k in WEIGHTS)
    issues = []
    thresholds = dict(melody_clarity=75, harmony=80, orchestration=78, dynamics=75,
                      naturalness=80, frequency_conflict=78, structure=76, technical=90)
    for k, th in thresholds.items():
        if subs[k] < th:
            sev = 3 if subs[k] < th - 15 else 2 if subs[k] < th - 6 else 1
            issues.append(dict(area=k, severity=sev, score=subs[k],
                               message=_issue_message(k, metrics[k])))
    for sec in melody.get('sections', []):
        if sec['clarity_db'] < 3.0 or not sec['lead_dominant']:
            sev = 3 if (sec['clarity_db'] < -1.0 or (not sec['lead_dominant'] and sec['clarity_db'] < 1.0)) else 2
            lead_labels = [f"{n}[{tid}]" for n, tid in zip(sec['lead_tracks'], sec.get('lead_track_ids', sec['lead_tracks']))]
            msg = (f"段落 {sec['name']}（{sec['start_s']}–{sec['end_s']}s，主奏 {'+'.join(lead_labels)}）"
                   f"clarity {sec['clarity_db']} dB，masking {sec['masking_index']}")
            if not sec['lead_dominant']:
                dom_label = f"{sec['dominant_track']}[{sec.get('dominant_track_id', '?')}]"
                msg += f"；声学上最突出的旋律声部为 {dom_label}"
            issues.append(dict(area='melody_clarity', severity=sev, score=subs['melody_clarity'],
                               message=msg, section=sec['name']))
    if timeline['stale']:
        issues.append(dict(area='technical', severity=1, score=subs['technical'],
                           message=f"总谱 section.start_s 与速度图不一致（最大 {timeline['max_error_ms']} ms）；可用 tempo.sync_sections 同步"))
    for k, v in metrics.items():
        for extra in (v.get('issues') or []):
            issues.append(dict(area=k, severity=2, score=subs[k], message=extra))
    issues.sort(key=lambda x: (-x['severity'], x['score']))
    diagnostics = dict(
        engine_version=ENGINE_VERSION,
        evaluator_version=EVALUATOR_VERSION,
        feature_coverage=coverage,
        timeline=timeline,
        duration=duration_info,
        track_ids=tids,
        dc_channels=dict(left=metrics['technical'].get('dc_left'),
                         right=metrics['technical'].get('dc_right'),
                         max_abs_mean=metrics['technical'].get('dc')),
        score_basis=dict(
            melody_clarity='audio stems + per-section actual main-lead set (role_map / role)',
            harmony='score events', orchestration='audio stems + role targets',
            dynamics='audio only', naturalness='audio only',
            frequency_conflict='audio + lead-band masking',
            structure='audio section features + score event signatures',
            technical='audio + score audit',
            excluded_from_total='performance/acoustics/mix config flags, expression/tempo/velocity declarations and feature_coverage'),
        note='naturalness and dynamics are audio-only; identity is by track_id/index; duration is target/tempo/WAV; '
             'DC offset is max(|L mean|, |R mean|); configuration coverage is reported separately with weight 0 and never enters the total')
    return dict(total=round(float(total), 2), subscores=subs, metrics=metrics,
                issues=issues, weights=dict(WEIGHTS), duration_s=round(duration, 3),
                diagnostics=diagnostics,
                sections=[dict(name=s['name'], start_s=s['start_s'], end_s=s.get('end_s'),
                               start_beat=s['start_beat'], recorded_start_s=s['recorded_start_s'],
                               error_ms=s['error_ms']) for s in section_meta],
                note=('heuristic technical indicators, not a human aesthetic judgement; '
                      'engine v2.2: lead identity by track_id/1-based index; per-section role_map lead sets; '
                      'dynamics/naturalness audio-only; three-way duration report; max-abs per-channel DC; '
                      'feature/config coverage is reported separately (weight 0) and excluded from the total'))


def _issue_message(k, m):
    if k == 'melody_clarity':
        secs = m.get('sections', [])
        def _lab(s):
            ids = s.get('lead_track_ids') or s.get('lead_tracks', [])
            return '+'.join(f"{n}[{tid}]" for n, tid in zip(s.get('lead_tracks', []), ids))
        per = '; '.join(f"{s['name']}({_lab(s)}) {s['clarity_db']:+.2f} dB" for s in secs)
        return (f"主旋律清晰度偏低：整体 clarity {m.get('clarity_db')} dB, masking {m.get('masking_index')}, "
                f"lead-vs-mix {m.get('lead_vs_mix_db')} dB；分段: {per}")
    if k == 'harmony':
        return (f"和声指标偏低：key {m.get('key')}, scale fit {m.get('scale_fit')}, "
                f"dissonance {m.get('dissonance')}")
    if k == 'orchestration':
        return (f"配器平衡偏差：平均 |dev| {m.get('mean_abs_deviation_db')} dB, "
                f"低频占比 {m.get('low_end_share')}, 立体声相关 {m.get('stereo_correlation')}")
    if k == 'dynamics':
        return (f"动态表现不足：分段范围 {m.get('dynamic_range_db')} dB, 微动态 std {m.get('micro_std_db')} dB, "
                f"局部动态 {m.get('local_dynamics_db')} dB, crest {m.get('crest_db')} dB")
    if k == 'naturalness':
        return (f"音频自然度偏低：spectral {m.get('sub', {}).get('spectral')}, stereo {m.get('sub', {}).get('stereo')}, "
                f"envelope {m.get('sub', {}).get('envelope')}; centroid {m.get('spectral_centroid_hz')} Hz, "
                f"corr {m.get('stereo_correlation')}, micro std {m.get('micro_std_db')} dB")
    if k == 'frequency_conflict':
        return (f"频率冲突偏高：masking {m.get('masking_index')}, mud {m.get('mud_share')}, "
                f"harsh {m.get('harsh_share')}")
    if k == 'structure':
        return (f"结构与重复控制：段间 novelty {m.get('section_novelty')}, "
                f"重复小节占比 {m.get('duplicated_bar_fraction')}")
    if k == 'technical':
        return f"技术质量：{'; '.join(m.get('issues') or ['见细节'])}"
    return '见细节'


def _default_master_eq():
    return [dict(type='highpass', freq=26, q=0.707, gain_db=0.0, why='master rumble'),
            dict(type='lowshelf', freq=90, q=0.7, gain_db=0.5, why='master low weight'),
            dict(type='highshelf', freq=8500, q=0.7, gain_db=0.6, why='master air')]


def _apply_section_gain(track, start_beat, end_beat, gain_db, ramp=0.35, total=None):
    """Multiply a track's expression curve inside [start_beat, end_beat] (dB)."""
    old = sorted((float(p[0]), float(p[1])) for p in (track.get('expression') or []))
    if total is None:
        total = max(float(end_beat), old[-1][0] if old else 0.0)
    if not old:
        old = [(0.0, 1.0), (total, 1.0)]

    def old_at(b):
        return float(np.interp(b, [p[0] for p in old], [p[1] for p in old]))

    def env(b):
        if b <= start_beat - ramp or b >= end_beat + ramp:
            return 0.0
        if b < start_beat:
            return gain_db * (b - (start_beat - ramp)) / ramp
        if b <= end_beat:
            return gain_db
        return gain_db * ((end_beat + ramp) - b) / ramp

    pts = {0.0, total, float(start_beat), float(end_beat)}
    for b, _ in old:
        pts.add(float(b))
    for b in (start_beat - ramp, start_beat + ramp, end_beat - ramp, end_beat + ramp):
        if 0.0 <= b <= total:
            pts.add(float(b))
    merged = []
    for b in sorted(pts):
        v = max(0.05, min(2.0, old_at(b) * 10 ** (env(b) / 20.0)))
        if merged and abs(merged[-1][0] - b) < 1e-9:
            merged[-1] = [round(b, 3), round(v, 4)]
        else:
            merged.append([round(b, 3), round(v, 4)])
    track['expression'] = merged


def _strip_declared_config(score):
    """Copy of a score without declared performance/mix/acoustics/expression flags.

    Used by the critic's anti-gaming check: the same rendered audio must receive
    the same total when these declarations are removed.  Tempo map, sections,
    notes and roles are kept (they describe the rendered performance itself).
    """
    s = deepcopy(score)
    for k in ('performance', 'acoustics', 'mix', 'room', 'humanize'):
        s.pop(k, None)
    for t in s.get('tracks', []):
        t.pop('expression', None)
    return s


def suggest_actions(report, score, strength=1.0):
    """Translate measured issues into bounded parameter changes.

    Only parameters that change the rendered audio are proposed; configuration
    flags (performance/acoustics/mix availability) are never rewarded by the
    evaluator, so there is nothing to gain by toggling them.
    """
    m = report['metrics']
    sub = report['subscores']
    mel = m['melody_clarity']
    freq = m['frequency_conflict']
    dyn = m['dynamics']
    nat = m['naturalness']
    orch = m['orchestration']
    tech = m['technical']
    actions = []
    tracks = score.get('tracks', [])
    tids = trackmod.track_ids(score)
    names = [t['instrument'] for t in tracks]
    roles = [(base_role(t, score) if t.get('role_map') else (t.get('role') or 'support'))
             for t in tracks]
    mix = score.setdefault('mix', {}) if isinstance(score.get('mix', {}), dict) else {}
    if not isinstance(score.get('mix'), dict):
        score['mix'] = {}
        mix = score['mix']
    try:
        tm = tempo_mod.TempoMap.from_score(score)
    except Exception:
        tm = tempo_mod.TempoMap.constant(float(score.get('bpm', 96)))
    total_beat = _end_beat(score)
    secs = mel.get('sections', [])
    low_secs = [s for s in secs if s['clarity_db'] < 2.0 or not s['lead_dominant']]
    mel_low = (sub['melody_clarity'] < 78 or mel['clarity_db'] < 3.0 or
               mel['masking_index'] > 0.40 or bool(low_secs))

    # 0. section-local balance (dynamic orchestration): lift the actual main lead
    #    and ease a competing counter-melody inside the weak section only.
    if low_secs:
        items = []
        for s in low_secs:
            sb = s.get('start_beat')
            if sb is None:
                sb = tm.beat(max(0.0, s['start_s'] + 0.02))
            idx = s.get('index', 0)
            nxt = secs[idx + 1] if idx + 1 < len(secs) else None
            if nxt is not None and nxt.get('start_beat') is not None:
                eb = float(nxt['start_beat'])
            else:
                eb = total_beat
            if eb <= sb + 0.1:
                continue
            mid = (float(sb) + float(eb)) / 2.0
            act_roles = [_track_role_at(t, mid) for t in tracks]
            leads = [i for i, r in enumerate(act_roles) if r in LEAD_ROLES]
            counters = [i for i, r in enumerate(act_roles) if r == 'counter_melody']
            dom_idx = None
            if not s['lead_dominant'] and s.get('dominant_index'):
                dom_idx = int(s['dominant_index']) - 1
                if not 0 <= dom_idx < len(tracks):
                    dom_idx = None
            severe = bool(not s['lead_dominant'] or s['clarity_db'] < 0.0 or s['masking_index'] > 0.48)
            boost = round(min(1.25, (0.55 + max(0.0, 1.6 - s['clarity_db']) * 0.3) * strength), 2)
            for i in leads:
                items.append(dict(track=i, track_id=tids[i], instrument=names[i],
                                  start_beat=round(float(sb), 3),
                                  end_beat=round(float(eb), 3), gain_db=boost,
                                  reason=f"section {s['name']} main_lead lift"))
            for i in counters:
                items.append(dict(track=i, track_id=tids[i], instrument=names[i],
                                  start_beat=round(float(sb), 3),
                                  end_beat=round(float(eb), 3),
                                  gain_db=round(-(0.65 if severe else 0.45) * strength, 2),
                                  reason=f"section {s['name']} counter-melody ease"))
            if dom_idx is not None and dom_idx not in leads and dom_idx not in counters:
                items.append(dict(track=dom_idx, track_id=tids[dom_idx], instrument=names[dom_idx],
                                  start_beat=round(float(sb), 3), end_beat=round(float(eb), 3),
                                  gain_db=round(-0.75 * strength, 2),
                                  reason=f"section {s['name']} competing melody ease"))
            # ease the bed only in a severe section: improves clarity and keeps quiet
            # sections quieter; mild sections avoid disturbing the role balance
            if severe:
                for i, r in enumerate(act_roles):
                    if r in ('harmony', 'background', 'rhythm') and i not in leads and i not in counters:
                        items.append(dict(track=i, track_id=tids[i], instrument=names[i],
                                          start_beat=round(float(sb), 3),
                                          end_beat=round(float(eb), 3), gain_db=round(-0.4 * strength, 2),
                                          reason=f"section {s['name']} bed ease"))
        if items:
            actions.append(dict(kind='section_expression', items=items,
                                note='section-local lead/counter balance via expression automation'))

    # 1. orchestration balance: gain trims toward role targets (beyond +/-2 dB)
    if sub['orchestration'] < 93 and orch.get('deviations'):
        corr = {}
        for d in orch['deviations']:
            idx = d['track'] - 1
            excess = float(np.sign(d['deviation_db']) * max(0.0, abs(d['deviation_db']) - 2.0))
            adj = -float(np.clip(excess * 0.9, -2.4, 2.4)) * strength
            if mel_low and d['role'] in ('harmony', 'background', 'rhythm') and adj > 0:
                adj *= 0.3
            if abs(adj) >= 0.15:
                corr[str(idx)] = round(adj, 2)
        if corr:
            actions.append(dict(kind='adjust_gains', corrections=corr,
                                note='trim track gains toward role targets (beyond +/-2 dB tolerance)'))

    # 1b. protect melody globally: lift leads, raise lead presence EQ
    if (mel_low or mel['clarity_db'] < 4.0) and float(mix.get('lead_presence', 1.0)) < 1.8:
        prot = {}
        for i, r in enumerate(roles):
            if r in LEAD_ROLES:
                prot[str(i)] = round(0.35 * strength, 2)
        if prot:
            actions.append(dict(kind='adjust_gains', corrections=prot,
                                note='protect melody (lift leads; masking cuts/sidechain ease beds)'))
        actions.append(dict(kind='mix', path=['lead_presence'],
                            value=round(min(1.8, float(mix.get('lead_presence', 1.0)) + 0.2 * strength), 2)))

    # 2. masking / frequency conflict
    if (mel_low or sub['melody_clarity'] < 80 or sub['frequency_conflict'] < 82 or
            freq['masking_index'] > 0.36 or freq['mud_share'] > 0.42 or freq['harsh_share'] > 0.24):
        cut = min(3.4, float(mix.get('masking_cut_db', 2.4)) + 0.4 * strength)
        actions.append(dict(kind='mix', path=['masking_cut_db'], value=round(cut, 2)))
        actions.append(dict(kind='mix', path=['masking_min_ratio'],
                            value=round(max(0.22, float(mix.get('masking_min_ratio', 0.34)) - 0.04 * strength), 2)))
        sc = mix.get('sidechain', 'auto')
        lead_ids = [tids[i] for i, r in enumerate(roles) if r in LEAD_ROLES]
        bed_idx = [i for i, r in enumerate(roles)
                   if r in ('harmony', 'background', 'rhythm') and tids[i] not in lead_ids]
        bed_ids = [tids[i] for i in bed_idx]
        kick_idx = [i for i, n in enumerate(names) if n == 'kick']
        if bed_ids:
            if kick_idx:
                actions.append(dict(kind='mix', path=['sidechain'], value=dict(
                    source_ids=[tids[kick_idx[0]]], target_ids=bed_ids,
                    depth_db=round(min(2.6, 1.8 + 0.25 * strength), 2),
                    attack_ms=8.0, release_ms=150.0, range_db=8.0)))
            else:
                depth = (float(sc.get('depth_db', 1.8)) if isinstance(sc, dict) else 1.2) + 0.3 * strength
                actions.append(dict(kind='mix', path=['sidechain'], value=dict(
                    source='auto', follow_roles=True, target_ids=bed_ids,
                    depth_db=round(min(2.6, depth), 2), attack_ms=8.0, release_ms=150.0, range_db=8.0)))
        if freq['masking_index'] > 0.34 or freq['harsh_share'] > 0.24 or mel_low:
            eq_ids = [tids[i] for i, r in enumerate(roles)
                      if r in ('harmony', 'background', 'rhythm', 'counter_melody')]
            if eq_ids:
                actions.append(dict(kind='mix', path=['dynamic_eq'], value=dict(
                    track_ids=eq_ids,
                    bands=[dict(freq=3000.0, q=1.0, threshold_db=-34.0, ratio=2.2,
                                max_cut_db=round(min(3.5, 2.0 + 0.5 * strength), 2),
                                attack_ms=6.0, release_ms=130.0)])))

    # 2b. master EQ trims driven by audio spectrum (mud / harsh / balance)
    nsub = nat.get('sub', {})
    eq_add = []
    mud_v = max(float(freq.get('mud_share', 0.0)), float(nat.get('mud_share', 0.0)))
    harsh_v = max(float(freq.get('harsh_share', 0.0)), float(nat.get('harsh_share', 0.0)))
    if mud_v > 0.40:
        eq_add.append(dict(type='peaking', freq=280, q=1.0,
                           gain_db=round(-min(2.4, 0.6 + (mud_v - 0.40) * 12) * strength, 2),
                           why='critic mud trim'))
    if harsh_v > 0.23:
        eq_add.append(dict(type='peaking', freq=3200, q=1.0,
                           gain_db=round(-min(2.4, 0.8 + (harsh_v - 0.22) * 14) * strength, 2),
                           why='critic harsh trim'))
    if nsub.get('spectral', 100) < 86:
        cent = float(nat.get('spectral_centroid_hz', 1000.0))
        if float(nat.get('low_share', 0.2)) < 0.07:
            eq_add.append(dict(type='lowshelf', freq=90, q=0.7, gain_db=round(1.2 * strength, 2),
                               why='critic low-end weight'))
        if cent > 3600:
            eq_add.append(dict(type='highshelf', freq=5500, q=0.7, gain_db=round(-1.5 * strength, 2),
                               why='critic brightness trim'))
        elif cent < 600:
            eq_add.append(dict(type='highshelf', freq=6000, q=0.7, gain_db=round(1.0 * strength, 2),
                               why='critic brightness lift'))
    if eq_add:
        cur = mix.get('master', {}).get('master_eq', 'auto')
        base = _default_master_eq() if cur == 'auto' else [dict(b) for b in cur]
        have = {(b['type'], b['freq']) for b in base}
        for b in eq_add:
            key = (b['type'], b['freq'])
            if key in have:
                for old in base:
                    if (old['type'], old['freq']) == key:
                        old['gain_db'] = round(old.get('gain_db', 0) + b['gain_db'], 2)
            else:
                base.append(b)
                have.add(key)
        actions.append(dict(kind='mix', path=['master', 'master_eq'], value=base))

    # 3. audio dynamics / structure: expression + tempo contour (audio-affecting)
    if sub['dynamics'] < 93:
        factor = 1.22 if strength >= 0.8 else 1.10
        actions.append(dict(kind='strengthen_expression', factor=factor))
    if score.get('tempo_map') and (sub['dynamics'] < 93 or sub['structure'] < 80 or
                                   dyn.get('dynamic_range_db', 0.0) < 4.0):
        actions.append(dict(kind='strengthen_tempo', factor=1.10 if strength >= 0.8 else 1.05))
    elif not score.get('tempo_map') and total_beat >= 32 and (sub['dynamics'] < 82 or sub['structure'] < 78):
        actions.append(dict(kind='add_tempo_shape', factor=1.0))

    # 4. audio naturalness: only audio-affecting corrections (no config toggles)
    corr = float(nat.get('stereo_correlation', 0.5))
    width_act = None
    if nsub.get('stereo', 100) < 90:
        cur_w = float(mix.get('master', {}).get('width', 1.06))
        if corr > 0.90:
            width_act = round(min(1.22, cur_w + 0.05 * strength), 3)
        elif corr < 0.20:
            width_act = round(max(0.85, cur_w - 0.06 * strength), 3)
    if width_act is None and m['orchestration']['stereo_correlation'] > 0.93:
        cur_w = float(mix.get('master', {}).get('width', 1.06))
        width_act = round(min(1.22, cur_w + 0.05 * strength), 3)
    if width_act is None and m['orchestration']['stereo_correlation'] < 0.20:
        cur_w = float(mix.get('master', {}).get('width', 1.06))
        width_act = round(max(0.85, cur_w - 0.06 * strength), 3)
    if width_act is not None:
        actions.append(dict(kind='mix', path=['master', 'width'], value=width_act))
    if nsub.get('crest', 100) < 80 or nsub.get('envelope', 100) < 82:
        if tech.get('limiter_max_gr_db') and tech['limiter_max_gr_db'] > 6.5:
            actions.append(dict(kind='mix', path=['pre_mix_peak'], value=0.78))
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
    tempo_mod.sync_sections(score)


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
            f = 1.0 + (float(act.get('factor', 1.15)) - 1.0) * (0.5 + 0.5 * strength)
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
                f = 1.0 + (float(act.get('factor', 1.1)) - 1.0) * (0.5 + 0.5 * strength)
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
        elif kind == 'section_expression':
            for item in act['items']:
                idx = int(item['track'])
                if not 0 <= idx < len(tracks):
                    continue
                _apply_section_gain(tracks[idx], float(item['start_beat']), float(item['end_beat']),
                                    float(item['gain_db']))
                notes.append(f"expression {tracks[idx]['instrument']} [{item['start_beat']:.1f},{item['end_beat']:.1f}) "
                             f"{item['gain_db']:+.2f} dB ({item.get('reason', '')})")
        elif kind == 'performance':
            score['performance'] = act['value']
            notes.append('performance realism parameters increased')
        elif kind == 'acoustics':
            score['acoustics'] = act['value']
            score.setdefault('room', 0.34)
            notes.append('enabled orchestral stage acoustics')
    if score.get('sections'):
        tempo_mod.sync_sections(score)
    return notes


def _prepare(score, engine=None):
    s = deepcopy(score)
    trackmod.ensure_track_ids(s)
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
    # tempo-aware sections: keep start_beat, recover it for older scores, then sync start_s
    secs = s.get('sections') or []
    if secs:
        if any(sec.get('start_beat') is None for sec in secs):
            inferred = _infer_section_beats(s)
            if len(inferred) == len(secs):
                order = sorted(range(len(secs)), key=lambda i: float(secs[i].get('start_s', 0) or 0))
                for pos, idx in enumerate(order):
                    secs[idx]['start_beat'] = inferred[pos]
        s['sections'] = secs
        tempo_mod.sync_sections(s)
    tm = tempo_mod.TempoMap.from_score(s)
    return s, tm


# --------------------------------------------------------------------------- iteration
def critique(score, out, rounds=4, engine=None, verbose=False):
    """Render, evaluate, adjust, re-render; keep the best take (max 4 rounds).

    Engine v2.2: identity by unique track_id/index, per-section melody roles,
    audio-only dynamics/naturalness, tempo-synced section times, three-way
    duration check (target / tempo-map / WAV), per-channel DC report, feature
    coverage reported but not scored, and an anti-gaming check proving config
    flags cannot raise the total.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    rounds = int(max(1, min(4, rounds)))
    prepared, _ = _prepare(score, engine)
    work = deepcopy(prepared)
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
            if work.get('sections'):
                tempo_mod.sync_sections(work)
            tm = tempo_mod.TempoMap.from_score(work)
            render(work, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            rep = evaluate(work, tmp, tm)
            entry = dict(round=r, total=rep['total'], subscores=rep['subscores'],
                         issues=rep['issues'], actions_applied=pending_notes,
                         engine=work.get('engine'),
                         coverage=rep['diagnostics']['feature_coverage']['total'],
                         duration=rep['diagnostics']['duration'],
                         dc_channels=rep['diagnostics']['dc_channels'],
                         melody_sections=[dict(name=x['name'], lead=x['lead_tracks'],
                                               lead_track_ids=x.get('lead_track_ids', []),
                                               lead_indices=x.get('lead_indices', []),
                                               clarity_db=x['clarity_db'],
                                               masking=x['masking_index'],
                                               lead_dominant=x['lead_dominant'],
                                               dominant=x['dominant_track'],
                                               dominant_track_id=x.get('dominant_track_id'),
                                               dominant_index=x.get('dominant_index'))
                                          for x in rep['metrics']['melody_clarity']['sections']])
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
                cov = rep['diagnostics']['feature_coverage']['total']
                print(f"round {r}: total {rep['total']:.2f} coverage {cov:.1f} {rep['subscores']} kept={kept}")
        if r >= rounds or patience >= 2:
            break
        actions = suggest_actions(best, best_score, strength=1.0 if patience == 0 else 0.55)
        if not actions:
            break
        candidate = deepcopy(best_score)
        pending_notes = apply_actions(candidate, actions, strength=1.0 if patience == 0 else 0.55)
        if candidate.get('sections'):
            tempo_mod.sync_sections(candidate)
        pending_actions = actions
        work = candidate
    # finalise: best output to top level
    for f in best_folder.iterdir():
        shutil.copy2(f, out / f.name)
    score_out = deepcopy(best_score)
    if score_out.get('sections'):
        tempo_mod.sync_sections(score_out)
    (out / 'score.json').write_text(json.dumps(score_out, indent=2, ensure_ascii=False))
    warnings = audit(score_out)
    # --- anti-gaming verification -------------------------------------------------
    def _events_unchanged(a, b):
        if [t['instrument'] for t in a['tracks']] != [t['instrument'] for t in b['tracks']]:
            return False
        return all(x.get('events') == y.get('events') for x, y in zip(a['tracks'], b['tracks']))

    def _roles_unchanged(a, b):
        return all((x.get('role'), x.get('role_map'), x.get('lead_intent'), x.get('articulation')) ==
                   (y.get('role'), y.get('role_map'), y.get('lead_intent'), y.get('articulation'))
                   for x, y in zip(a['tracks'], b['tracks']))

    notes_unchanged = _events_unchanged(prepared, score_out)
    roles_unchanged = _roles_unchanged(prepared, score_out)
    shadow_score = _strip_declared_config(score_out)
    shadow_tm = tempo_mod.TempoMap.from_score(shadow_score)
    shadow_rep = evaluate(shadow_score, out, tm=shadow_tm, warnings=warnings)
    shadow_delta = round(shadow_rep['total'] - best['total'], 2)
    anti_gaming = dict(
        config_invariance=bool(abs(shadow_delta) <= 0.02),
        reported_total=best['total'], shadow_total=shadow_rep['total'], shadow_delta=shadow_delta,
        reported_coverage=best['diagnostics']['feature_coverage']['total'],
        shadow_coverage=shadow_rep['diagnostics']['feature_coverage']['total'],
        notes_unchanged=bool(notes_unchanged), roles_unchanged=bool(roles_unchanged),
        duration_ok=bool(best['diagnostics']['duration'].get('ok', True)),
        checks=['total invariant to removing performance/acoustics/mix/room/humanize/expression declarations',
                'notes and events unchanged', 'roles / role_map / lead_intent unchanged',
                'gain bounds enforced (0.02..1.0)', 'config coverage not included in weights',
                'identity by track_id / 1-based index (no instrument-name identity)',
                'three-way duration target/tempo/WAV reported; target-52/actual-48 flagged'],
        note='anti-gaming check: the same rendered audio is re-scored without declared config; total must match while coverage drops')
    reports = dict(
        engine_version=ENGINE_VERSION,
        evaluator_version=EVALUATOR_VERSION,
        score_track_ids=trackmod.track_ids(score_out),
        initial_warnings=warnings, repairs=[], warnings=warnings,
        chosen_round=max((h['round'] for h in history if h['kept']), default=1),
        evaluation_basis=dict(weights=dict(WEIGHTS),
                              excluded_from_total=['performance/acoustics/mix config flags', 'expression/tempo/velocity declarations', 'feature_coverage diagnostic'],
                              score_basis=best['diagnostics']['score_basis'],
                              evaluator_version=EVALUATOR_VERSION, engine_version=ENGINE_VERSION),
        anti_gaming=anti_gaming,
        diagnostics=best['diagnostics'],
        rounds=history, best=best)
    (out / 'critic.json').write_text(json.dumps(reports, indent=2, ensure_ascii=False))
    (out / 'critic-report.md').write_text(_markdown(score_out, history, best, out, anti_gaming=anti_gaming))
    shutil.rmtree(best_folder, ignore_errors=True)
    improvement = round(best['total'] - history[0]['total'], 2)
    return dict(out=str(out), best_round=reports['chosen_round'], best_total=best['total'],
                baseline_total=history[0]['total'], improvement=improvement,
                scores={f'round{r}': h['total'] for r, h in [(h['round'], h) for h in history]},
                subscores_baseline=history[0]['subscores'], subscores_final=best['subscores'],
                feature_coverage=best['diagnostics']['feature_coverage'], anti_gaming=anti_gaming,
                evaluator_version=EVALUATOR_VERSION, engine_version=ENGINE_VERSION,
                duration=best['diagnostics']['duration'],
                rounds=len(history), critic_json=str(out / 'critic.json'),
                report=str(out / 'critic-report.md'))


def _markdown(score, history, best, out, anti_gaming=None):
    names = ['melody_clarity', 'harmony', 'orchestration', 'dynamics', 'naturalness',
             'frequency_conflict', 'structure', 'technical']
    labels = dict(melody_clarity='主旋律清晰度', harmony='和声合理性', orchestration='配器平衡',
                  dynamics='动态表现', naturalness='实际音频自然度',
                  frequency_conflict='频率冲突', structure='结构与重复控制', technical='技术质量')
    lines = ['# Music Critic — 自动评价与迭代报告（Engine v2.2 / Evaluator v2.1+）', '']
    lines.append('> 评分为**启发式技术指标**（频谱/能量/事件统计），不是真人审美评价；请结合试听判断。')
    lines.append('> Engine v2.2：主奏/反旋律/侧链目标一律按唯一 `track_id` 或 1 基轨道索引识别（不使用乐器名称）；'
                 '主旋律按段落实际 role_map 主奏计算；动态与自然度只读音频；段落时间由速度图计算；'
                 '时长分别读取目标/速度图/WAV 并报告偏差；DC offset 为 max(|L均值|,|R均值|) 并记录左右声道；'
                 '配置覆盖率单独报告且**不计入总分**（权重 0）。')
    lines.append('')
    lines.append('## 分数总览')
    lines.append('')
    lines.append('| 轮次 | 总分 | ' + ' | '.join(f'{labels[n]} ({int(WEIGHTS[n]*100)}%)' for n in names) + ' | 覆盖(不计分) | 保留 |')
    lines.append('|---|---:|' + '---:|' * len(names) + '---:|---|')
    for h in history:
        lines.append(f"| {h['round']} | **{h['total']:.2f}** | " +
                     ' | '.join(f"{h['subscores'][n]:.1f}" for n in names) +
                     f" | {h.get('coverage', 0):.0f} | {'✓' if h['kept'] else ''} |")
    lines.append('')
    best_round = max((h['round'] for h in history if h['kept']), default=1)
    lines.append(f"最佳轮次：**round {best_round}**；相对首轮提升 **{best['total'] - history[0]['total']:+.2f}** 分。")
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
    lines.append('## 最佳版本：按段落主奏的主旋律清晰度')
    lines.append('')
    lines.append('| 段落 | 起止 (s) | 实际主奏 (instrument[track_id]) | clarity (dB) | masking | lead-vs-mix (dB) | 主奏是否最突出 | 最突出旋律声部 |')
    lines.append('|---|---:|---|---:|---:|---:|---|---|')
    for x in best['metrics']['melody_clarity'].get('sections', []):
        ids = x.get('lead_track_ids') or x['lead_tracks']
        labels_x = '+'.join(f"{n}[{tid}]" for n, tid in zip(x['lead_tracks'], ids))
        dom = f"{x['dominant_track']}[{x['dominant_track_id']}]" if x.get('dominant_track') else '—'
        lines.append(f"| {x['name']} | {x['start_s']:.2f}–{x['end_s']:.2f} | {labels_x} | "
                     f"{x['clarity_db']:+.2f} | {x['masking_index']:.3f} | {x['lead_vs_mix_db']:+.2f} | "
                     f"{'✓' if x['lead_dominant'] else '✗'} | {dom} |")
    lines.append('')
    lines.append(f"整体（按段落时长加权）：clarity {best['metrics']['melody_clarity']['clarity_db']:+.2f} dB，"
                 f"masking {best['metrics']['melody_clarity']['masking_index']}，"
                 f"lead-vs-mix {best['metrics']['melody_clarity']['lead_vs_mix_db']:+.2f} dB；"
                 f"最弱段落 clarity {best['metrics']['melody_clarity']['min_section_clarity_db']:+.2f} dB。")
    lines.append('')
    cov = best['diagnostics']['feature_coverage']
    lines.append('## 演奏功能覆盖率（诊断，不计分）')
    lines.append('')
    lines.append('| 总分 | 演奏模型 | expression | 动态角色 | 速度塑形 | 声场 | 混音链 | 谱面工艺 |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|---:|')
    lines.append(f"| **{cov['total']:.1f}** | {cov['performance_model']} | {cov['expression']} | {cov['dynamic_roles']} | "
                 f"{cov['tempo_shaping']} | {cov['acoustics']} | {cov['mix_chain']} | {cov['score_craft']} |")
    lines.append('')
    lines.append(f"已启用特性：{', '.join(cov.get('features', [])) or '—'}。覆盖率只说明配置/谱面功能使用程度，不代表音频质量，且不计入总分。")
    lines.append('')
    lines.append('## 最佳版本细节（启发式）')
    lines.append('')
    m = best['metrics']
    lines.append(f"- 主旋律：clarity {m['melody_clarity']['clarity_db']} dB（最弱段 {m['melody_clarity']['min_section_clarity_db']} dB），"
                 f"masking {m['melody_clarity']['masking_index']}，lead vs mix {m['melody_clarity']['lead_vs_mix_db']} dB")
    lines.append(f"- 和声：{m['harmony']['key']}（corr {m['harmony']['key_corr']}），scale fit {m['harmony']['scale_fit']}，"
                 f"dissonance {m['harmony']['dissonance']}，cadence {m['harmony']['cadence']}")
    lines.append(f"- 配器：平均 |dev| {m['orchestration']['mean_abs_deviation_db']} dB，低频占比 {m['orchestration']['low_end_share']}，"
                 f"立体声相关 {m['orchestration']['stereo_correlation']}")
    lines.append(f"- 动态（音频）：分段范围 {m['dynamics']['dynamic_range_db']} dB，micro std {m['dynamics']['micro_std_db']} dB，"
                 f"局部动态 {m['dynamics']['local_dynamics_db']} dB，crest {m['dynamics']['crest_db']} dB")
    lines.append(f"- 自然度（音频）：spectral {m['naturalness']['sub']['spectral']}，stereo {m['naturalness']['sub']['stereo']}，"
                 f"envelope {m['naturalness']['sub']['envelope']}；centroid {m['naturalness']['spectral_centroid_hz']} Hz，"
                 f"corr {m['naturalness']['stereo_correlation']}，mud {m['naturalness']['mud_share']}")
    lines.append(f"- 频率：masking {m['frequency_conflict']['masking_index']}，mud {m['frequency_conflict']['mud_share']}，"
                 f"harsh {m['frequency_conflict']['harsh_share']}")
    lines.append(f"- 结构：novelty {m['structure']['section_novelty']}，重复小节 {m['structure']['duplicated_bar_fraction']}")
    lines.append(f"- 技术：peak {m['technical']['peak']} ({m['technical']['peak_dbfs']} dBFS)，active {m['technical']['active_dbfs']} dBFS，"
                 f"crest {m['technical']['crest_db']} dB，limiter max GR {m['technical']['limiter_max_gr_db']} dB；"
                 f"DC L {m['technical'].get('dc_left', 0.0):+.5f} / R {m['technical'].get('dc_right', 0.0):+.5f} "
                 f"(max |mean| {m['technical'].get('dc', 0.0):.5f})")
    dline = best['diagnostics'].get('duration')
    if dline:
        lines.append('')
        lines.append('## 时长验证（目标 / 速度图 / 实际 WAV）')
        lines.append('')
        lines.append('| 目标 duration_s | 速度图时长 | 实际 WAV 时长 | 目标−实际 (ms) | 目标−速度图 (ms) | 速度图−实际 (ms) | 结论 |')
        lines.append('|---:|---:|---:|---:|---:|---:|---|')
        dv = dline.get('deviations_ms', {})
        lines.append(f"| {dline.get('target_s') if dline.get('target_s') is not None else '—'} | {dline.get('tempo_s')} | "
                     f"{dline.get('actual_s') if dline.get('actual_s') is not None else '—'} | "
                     f"{dv.get('target_minus_actual_ms', '—')} | {dv.get('target_minus_tempo_ms', '—')} | "
                     f"{dv.get('tempo_minus_actual_ms', '—')} | {'✓ 通过' if dline.get('ok') else '✗ 不一致'} |")
        for it in dline.get('issues', []):
            lines.append(f"- {it}")
    lines.append('')
    if anti_gaming:
        lines.append('## 防刷分校验')
        lines.append('')
        lines.append(f"- 配置解耦：去掉 performance/acoustics/mix/room/humanize/expression 声明、保持同一音频重算："
                     f"报告 {anti_gaming['reported_total']} → 影子 {anti_gaming['shadow_total']}（差 {anti_gaming['shadow_delta']:+.2f}）；"
                     f"覆盖率 {anti_gaming['reported_coverage']} → {anti_gaming['shadow_coverage']}；"
                     f"结论：{'通过' if anti_gaming['config_invariance'] else '未通过'}。")
        lines.append(f"- 音符/事件未改写：{'通过' if anti_gaming['notes_unchanged'] else '未通过'}；"
                     f"角色/role_map/lead_intent 未改写：{'通过' if anti_gaming['roles_unchanged'] else '未通过'}。")
        lines.append('- 评分权重只含 8 项技术指标；配置覆盖率、expression/tempo/velocity 声明不进入总分。')
        lines.append('')
    lines.append('## 说明与局限')
    lines.append('')
    lines.append('- 权重按用户方案：主旋律清晰度 20%、和声合理性 15%、配器平衡 15%、动态表现 15%、实际音频自然度 10%、频率冲突 10%、结构与重复控制 10%、技术质量 5%。')
    lines.append('- 主旋律清晰度按段落实际主奏（role_map）计算；反旋律/伴奏在其他段落计入「其他」，并检查声明主奏是否在声学上最突出；身份一律用 track_id / 1 基索引，不使用乐器名称（同类乐器多声部、齐奏、对位、主副交换均可区分）。')
    lines.append('- 时长验证分别读取用户目标时长（score.duration_s）、速度图计算时长（TempoMap.duration）与实际 WAV 时长，报告三者两两偏差；目标 52 s / 实际 48 s 会明确报错并不通过。')
    lines.append('- DC offset 使用 max(|L 均值|, |R 均值|)，同时记录 dc_left / dc_right；正偏移、负偏移、左右反向偏移都会按最大绝对均值检出。')
    lines.append('- 动态与自然度只读渲染音频；自然度不再读取 performance/acoustics/mix 配置标记；配置/特性使用程度单独列为「演奏功能覆盖率」，权重 0。')
    lines.append('- 段落边界由速度图 + start_beat 实时计算，变速后自动同步；总谱里过期的 start_s 会被报告并可在 critique 中自动修正。')
    lines.append('- 迭代只修改会改变音频的参数（增益、分段落 expression、tempo map 动态、EQ、动态 EQ、侧链、母带、宽度、限幅等），不改写音符/角色；结构/和声根本问题只能报告。')
    lines.append('- 最多四轮；每轮把上一轮最佳版本作为起点，只保留总分更高的版本；若连续两轮无提升则提前停止。')
    lines.append('- 这些分数仍是启发式技术指标，不是真人听感；反刷分校验只证明「配置标记不能抬分」，不证明音乐好听。')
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
