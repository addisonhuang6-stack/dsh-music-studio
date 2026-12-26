"""P2 Composition Critic — theory-aware, controlled note-level revision.

The audio critic (``music_critic.py``) adjusts performance and mix parameters
but never changes notes.  This module reviews an **original score** at the
note level and performs **controlled** edits to pitches, durations and a small
number of added/removed notes, focused on:

* **melody**  — leaps, repeated notes, non-chord tones, phrase cadences;
* **harmony** — chord-tone fit, dissonance, parallel fifths/octaves, cadences;
* **thematic development** — motif recall/variation and literal repetition;
* **narrative** — section energy arc, climax, ending resolution;
* **craft** — range, overlaps, coverage, lead/bass presence.

Guardrails (all enforced and reported):
* the source score/audio is never overwritten; the revised score is written to
  a new output directory together with a note-level diff;
* only note events may change — track count, instruments, track_id, roles /
  role_map / lead_intent, tempo_map, sections, duration_s, mix/acoustics/
  performance and expression are left untouched;
* a bounded edit budget (fraction of original events) and per-bar limits;
* pitch/range/overlap/duration coverage and audit warnings are validated after
  every edit; rounds are accepted only when the composition score improves
  (greedy A/B), and audio evaluation is used as a guard and report reference;
* ``--plan-only`` / ``dry_run`` reports what would be edited without changing
  the output score.

All metrics are transparent heuristics (interval/scale/chord/voice-leading/
motif/energy statistics), not a claim of aesthetic judgement.  The original
motif, key, instrumentation and arrangement are preserved; edits are logged
with before/after values and reasons.
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np

import music_critic as audio_critic
import tempo as tempo_mod
import tracks as trackmod
from ensemble import render
from refine import RANGES, audit, base_role, role_at

ENGINE_VERSION = '2.2'
COMPOSITION_VERSION = 'p2.1'
WEIGHTS = dict(melody=0.25, harmony=0.25, thematic=0.20, narrative=0.20, craft=0.10)
PERC = {'kick', 'snare', 'hat', 'timpani', 'bell', 'glock', 'drum'}
MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
LEAD_ROLES = ('main_lead', 'lead')
BASS_ROLES = ('bass',)
BASS_INSTR = ('bass', 'contrabass', 'tuba')
ACCENT_INSTR = ('timpani', 'bell', 'glock', 'kick', 'snare', 'hat')
OPS = ['strengthen_cadence', 'phrase_cadence', 'fix_parallels', 'fix_non_chord_tones',
       'fix_large_leaps', 'recall_motif', 'vary_repetition', 'add_passing_tones', 'shape_energy']
OP_LABELS = dict(strengthen_cadence='加强终止式（和声/低音）', phrase_cadence='乐句收束（主奏落音）',
                 fix_parallels='消除平行五/八度', fix_non_chord_tones='解决强拍/长时值和弦外音',
                 fix_large_leaps='平滑过大跳进', recall_motif='主题召回（变奏再现）',
                 vary_repetition='变化重复乐句', add_passing_tones='长音加入经过/辅助音',
                 shape_energy='叙事能量弧线（力度/高潮）')


# --------------------------------------------------------------------------- basic helpers
def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _fit(pitch, lo, hi):
    p = int(round(pitch))
    while p < lo:
        p += 12
    while p > hi:
        p -= 12
    return int(_clamp(p, 0, 127))


def _pitch_range(instrument):
    return RANGES.get(instrument, (0, 127))


def _note_list(score):
    """All notes flattened: track + event identity + bar."""
    out = []
    for ti, tr in enumerate(score.get('tracks', [])):
        inst = tr['instrument']
        lo, hi = _pitch_range(inst)
        for ei, e in enumerate(tr.get('events', [])):
            start, length, notes, vel = float(e[0]), float(e[1]), e[2], float(e[3])
            pitches = notes if isinstance(notes, list) else [notes]
            for p in pitches:
                out.append(dict(track_index=ti, track_id=trackmod.track_ids(score)[ti],
                                instrument=inst, event_index=ei, start=start, length=length,
                                end=start + length, pitch=int(p), vel=vel,
                                bar=int(math.floor(start / 4.0)),
                                role=role_at(tr, start + min(length, 0.5) * 0.5),
                                in_range=bool(lo <= p <= hi)))
    return out


def _total_beats(score):
    end = 0.0
    for tr in score.get('tracks', []):
        for e in tr.get('events', []):
            end = max(end, float(e[0]) + float(e[1]))
        for r in tr.get('role_map') or []:
            end = max(end, float(r.get('end_beat', r.get('end', 0.0))))
    return end


def _section_list(score, tm, total):
    secs = []
    raw = score.get('sections') or []
    for i, s in enumerate(raw):
        if s.get('start_beat') is not None:
            sb = float(s['start_beat'])
        elif s.get('start_s') is not None:
            sb = float(tm.beat(float(s['start_s'])))
        else:
            sb = 0.0
        secs.append(dict(index=i, name=s.get('mood') or s.get('name') or f'S{i + 1}',
                         start_beat=sb, start_s=float(s.get('start_s', tm.time_for_start(sb)))))
    secs.sort(key=lambda x: x['start_beat'])
    if not secs:
        secs = [dict(index=0, name='S1', start_beat=0.0, start_s=0.0)]
    out = []
    for i, s in enumerate(secs):
        sb = s['start_beat']
        eb = secs[i + 1]['start_beat'] if i + 1 < len(secs) else max(total, sb + 4.0)
        sb = _clamp(sb, 0.0, max(0.0, total - 1.0))
        eb = max(sb + 1.0, min(eb, total if total > 0 else eb))
        out.append(dict(index=i, name=s['name'], start_beat=sb, end_beat=eb,
                        start_bar=int(math.floor(sb / 4.0)), end_bar=max(int(math.ceil(eb / 4.0)) - 1, int(math.floor(sb / 4.0)))))
    return out


def _infer_key(score, notes):
    """Krumhansl-Schmuckler key estimate from note durations/velocities."""
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    pc = np.zeros(12)
    for n in notes:
        if n['instrument'] in PERC:
            continue
        pc[n['pitch'] % 12] += max(0.05, n['length']) * (0.4 + 0.6 * n['vel'])
    if pc.sum() <= 0:
        pc[0] = 1.0
    best = None
    for tonic in range(12):
        for prof, mode in ((major, 'major'), (minor, 'minor')):
            r = float(np.corrcoef(np.roll(prof, tonic), pc)[0, 1])
            if best is None or r > best[0]:
                best = (r, tonic, mode)
    corr, tonic, mode = best
    scale = MAJOR if mode == 'major' else MINOR
    pcs = {(tonic + x) % 12 for x in scale}
    return dict(tonic=tonic, mode=mode, name=f'{NOTE_NAMES[tonic]} {mode}', corr=round(corr, 2),
                pcs=pcs, scale=sorted((tonic + x) % 12 for x in scale))


def _diatonic_triads(key):
    scale = MAJOR if key['mode'] == 'major' else MINOR
    romans = ['I', 'ii', 'iii', 'IV', 'V', 'vi', 'vii°'] if key['mode'] == 'major' else ['i', 'ii°', 'III', 'iv', 'v', 'VI', 'VII']
    out = []
    t = key['tonic']
    for deg in range(7):
        root = (t + scale[deg]) % 12
        third = (t + scale[(deg + 2) % 7]) % 12
        fifth = (t + scale[(deg + 4) % 7]) % 12
        diff = (third - root) % 12
        quality = 'major' if diff == 4 else ('minor' if diff == 3 else 'dim')
        out.append(dict(degree=deg, root_pc=root, pcs={root, third, fifth}, quality=quality,
                        roman=romans[deg],
                        name=f'{NOTE_NAMES[root]}{"m" if quality == "minor" else ("dim" if quality == "dim" else "")}'))
    return out


def _dominant_pcs(key):
    t = key['tonic']
    root = (t + 7) % 12
    return {root, (root + 4) % 12, (root + 7) % 12}, root


def _tonic_pcs(key):
    t = key['tonic']
    if key['mode'] == 'major':
        return {t, (t + 4) % 12, (t + 7) % 12}, t
    return {t, (t + 3) % 12, (t + 7) % 12}, t


def _estimate_chords(score, key, sections, total_bars, notes):
    triads = _diatonic_triads(key)
    bass_idx = [i for i, t in enumerate(score.get('tracks', []))
                if base_role(t, score) in BASS_ROLES or t['instrument'] in BASS_INSTR]
    chords = []
    for b in range(total_bars):
        b0, b1 = b * 4.0, (b + 1) * 4.0
        in_bar = [n for n in notes if n['start'] < b1 - 1e-6 and n['end'] > b0 + 1e-6]
        bass_notes = [n for n in in_bar if n['track_index'] in bass_idx]
        bass_pc = None
        if bass_notes:
            bass_pc = min(bass_notes, key=lambda n: n['pitch'])['pitch'] % 12
        weights = {}
        for n in in_bar:
            if n['instrument'] in PERC:
                continue
            w = max(0.05, min(n['length'], b1 - n['start'])) * (0.4 + 0.6 * n['vel'])
            weights[n['pitch'] % 12] = weights.get(n['pitch'] % 12, 0.0) + w
        if bass_pc is not None:
            cands = [tr for tr in triads if tr['root_pc'] == bass_pc]
            if not cands:
                cands = sorted(triads, key=lambda tr: min((tr['root_pc'] - bass_pc) % 12, (bass_pc - tr['root_pc']) % 12))[:1]
            # among same-root candidates prefer the one with more weight (usually unique)
            tr = max(cands, key=lambda tr: sum(weights.get(p, 0.0) for p in tr['pcs']))
            src = 'bass'
        else:
            def score_tri(tr):
                return sum(weights.get(p, 0.0) for p in tr['pcs']) + 0.15 * sum(weights.get(p, 0.0) for p in key['pcs'])
            tr = max(triads, key=score_tri)
            src = 'histogram'
        chords.append(dict(bar=b, start_beat=b0, root_pc=tr['root_pc'], pcs=set(tr['pcs']),
                           quality=tr['quality'], roman=tr['roman'], name=tr['name'],
                           bass_pc=bass_pc, source=src))
    return chords


def _lead_notes_by_section(score, sections, total_bars, notes):
    """Lead melody notes per section, per active main-lead track (identity by track id)."""
    out = []
    for s in sections:
        mid = (s['start_beat'] + s['end_beat']) / 2.0
        lead_idx = [i for i, t in enumerate(score.get('tracks', [])) if role_at(t, mid) in LEAD_ROLES]
        by_track = {}
        for n in notes:
            if n['track_index'] in lead_idx and s['start_beat'] - 1e-6 <= n['start'] < s['end_beat'] - 1e-6:
                by_track.setdefault(n['track_index'], []).append(n)
        for ti in lead_idx:
            lst = sorted(by_track.get(ti, []), key=lambda x: (x['start'], x['event_index'], x['pitch']))
            # keep one pitch per event (melody events are monophonic; if chord, keep highest)
            # collapse duplicate event_index entries (chords) to the highest pitch
            seen_ev = {}
            mel = []
            for n in lst:
                key = (n['start'], n['event_index'])
                if key not in seen_ev or n['pitch'] > seen_ev[key]['pitch']:
                    seen_ev[key] = n
            mel = sorted(seen_ev.values(), key=lambda x: x['start'])
            out.append(dict(section=s['index'], track_index=ti, track_id=trackmod.track_ids(score)[ti],
                            instrument=score['tracks'][ti]['instrument'], notes=mel))
    return out


def _events_notes(notes, track_index):
    return [n for n in notes if n['track_index'] == track_index]


def _chord_for_bar(chords, bar):
    if not chords:
        return dict(pcs=set(), root_pc=0, roman='', name='')
    return chords[_clamp(bar, 0, len(chords) - 1)]


def _phrase_notes(lead_notes_by_section, section_idx, start_bar, n_bars=2):
    for item in lead_notes_by_section:
        if item['section'] == section_idx:
            return [n for n in item['notes'] if start_bar * 4.0 <= n['start'] < (start_bar + n_bars) * 4.0]
    return []


def _primary_lead_line(lead_notes_by_section, section_idx):
    """Prefer the first track listed in the section's lead set (usually primary lead)."""
    items = [x for x in lead_notes_by_section if x['section'] == section_idx]
    return items[0] if items else None


def _contour_similarity(a, b):
    """Similarity of two melodic phrases: interval contour + rhythm."""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ia = [a[i + 1]['pitch'] - a[i]['pitch'] for i in range(len(a) - 1)]
    ib = [b[i + 1]['pitch'] - b[i]['pitch'] for i in range(len(b) - 1)]
    m = min(len(ia), len(ib), 5)
    pitch_sim = sum(1.0 for k in range(m)
                    if (ia[k] == 0 and ib[k] == 0) or
                    (np.sign(ia[k]) == np.sign(ib[k]) and abs(ia[k] - ib[k]) <= 2)) / max(1, m)
    ra = np.array([max(0.05, n['length']) for n in a[:m + 1]], dtype=float)
    rb = np.array([max(0.05, n['length']) for n in b[:m + 1]], dtype=float)
    ra = ra / ra.sum() if ra.sum() else ra
    rb = rb / rb.sum() if rb.sum() else rb
    rhythm_sim = 1.0 - float(np.abs(ra - rb).sum()) / 2.0
    return float(0.72 * pitch_sim + 0.28 * rhythm_sim)


def _bar_signature(score, bar):
    items = []
    for ti, tr in enumerate(score.get('tracks', [])):
        tid = trackmod.track_ids(score)[ti]
        for e in tr.get('events', []):
            if bar * 4.0 - 1e-9 <= e[0] < (bar + 1) * 4.0 - 1e-9:
                p = e[2] if isinstance(e[2], list) else [e[2]]
                items.append((tid, round(e[0] - bar * 4.0, 2), tuple(sorted(p))))
    return tuple(sorted(items))


# --------------------------------------------------------------------------- analysis
def _section_energy(section, notes, tracks, tm, total_tracks):
    b0, b1 = section['start_beat'], section['end_beat']
    beats = max(1e-6, b1 - b0)
    sec = [n for n in notes if b0 - 1e-6 <= n['start'] < b1 - 1e-6]
    if not sec:
        return dict(energy=0.0, mean_vel=0.0, density=0.0, mean_pitch=60.0,
                    active_tracks=0, onset_density=0.0, tempo_bpm=float(tm.bpm_at((b0 + b1) / 2.0)) if tm else 0.0)
    mean_vel = float(np.mean([n['vel'] for n in sec]))
    events = {(n['track_index'], round(n['start'], 3)) for n in sec}
    density = len(events) / beats
    pitched = [n['pitch'] for n in sec if n['instrument'] not in PERC]
    mean_pitch = float(np.mean(pitched)) if pitched else 60.0
    active = len({n['track_index'] for n in sec})
    onsets = len({round(n['start'], 3) for n in sec})
    onset_density = onsets / beats
    try:
        bpm = float(tm.bpm_at((b0 + b1) / 2.0)) if tm is not None else 0.0
    except Exception:
        bpm = 0.0
    e = (0.25 * float(np.clip(mean_vel, 0, 1)) +
         0.25 * float(np.clip(density / 4.0, 0, 1)) +
         0.15 * float(np.clip((mean_pitch - 48.0) / 36.0, 0, 1)) +
         0.15 * float(np.clip(active / max(1, total_tracks), 0, 1)) +
         0.10 * float(np.clip(onset_density / 2.0, 0, 1)) +
         0.10 * float(np.clip((bpm - 60.0) / 60.0, 0, 1)))
    return dict(energy=round(float(e), 4), mean_vel=round(mean_vel, 3), density=round(density, 3),
                mean_pitch=round(mean_pitch, 1), active_tracks=active,
                onset_density=round(onset_density, 3), tempo_bpm=round(bpm, 2))


def _parallel_count(score, notes, tracks_idx):
    """Count parallel perfect fifths/octaves between independent single-note lines.

    Intentional doublings are excluded: both-lead pairs (unison), identical
    rhythm+pitch-class lines (octave/unison doubling), plucked/keyboard arps and
    percussion, and bass-doubling pairs.  Remaining pairs are independent voices.
    """
    tids = trackmod.track_ids(score)
    lines = {}
    for ti in tracks_idx:
        tr = score['tracks'][ti]
        inst = tr['instrument']
        if inst in PERC or inst in ('harp', 'piano', 'guitar'):
            continue
        roles = {role_at(tr, float(e[0]) + 0.1) for e in tr.get('events', [])}
        if not roles:
            roles = {base_role(tr, score)}
        if roles <= {'rhythm', 'background', 'accent'}:
            continue
        ev = sorted([e for e in tr.get('events', []) if not isinstance(e[2], list)], key=lambda e: e[0])
        if len(ev) < 2:
            continue
        lines[ti] = [(float(e[0]), float(e[0]) + float(e[1]), int(e[2])) for e in ev]
    idx = sorted(lines)
    parallels = []

    def is_lead(ti):
        tr = score['tracks'][ti]
        return any(role_at(tr, float(e[0]) + 0.1) in LEAD_ROLES for e in tr.get('events', [])) or base_role(tr, score) in LEAD_ROLES

    def is_bass(ti):
        tr = score['tracks'][ti]
        return base_role(tr, score) in BASS_ROLES or tr['instrument'] in BASS_INSTR

    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            ia, ib = idx[a], idx[b]
            if is_lead(ia) and is_lead(ib):
                continue                      # intentional unison / doubling
            if is_bass(ia) and is_bass(ib):
                continue                      # bass/contrabass doubling
            la, lb = lines[ia], lines[ib]
            # identical rhythm + pitch classes -> octave/unison doubling, not voice-leading
            sig_a = tuple((round(x[0], 2), round(x[1] - x[0], 2), x[2] % 12) for x in la)
            sig_b = tuple((round(x[0], 2), round(x[1] - x[0], 2), x[2] % 12) for x in lb)
            if sig_a == sig_b:
                continue
            pairs = []
            for (sa, ea, pa) in la:
                for (sb, eb, pb) in lb:
                    if abs(sa - sb) <= 0.2 and ea > sa and eb > sb:
                        pairs.append((round((sa + sb) / 2, 2), pa, pb))
            pairs.sort()
            for (t0, pa0, pb0), (t1, pa1, pb1) in zip(pairs, pairs[1:]):
                if t1 <= t0 + 0.4:
                    continue
                ma, mb = pa1 - pa0, pb1 - pb0
                if ma == 0 or mb == 0 or ma * mb <= 0:
                    continue
                i0 = abs(pa0 - pb0) % 12
                i1 = abs(pa1 - pb1) % 12
                gap0, gap1 = abs(pa0 - pb0), abs(pa1 - pb1)
                if i0 == 7 and i1 == 7 and gap0 >= 7 and gap1 >= 7:
                    parallels.append(dict(kind='P5', tracks=[tids[ia], tids[ib]], at_beat=round(t0, 2),
                                          next_beat=round(t1, 2), pitches=[pa0, pb0, pa1, pb1]))
                elif i0 == 0 and i1 == 0 and gap0 >= 12 and gap1 >= 12:
                    parallels.append(dict(kind='P8', tracks=[tids[ia], tids[ib]], at_beat=round(t0, 2),
                                          next_beat=round(t1, 2), pitches=[pa0, pb0, pa1, pb1]))
    return parallels


def analyze_composition(score):
    """Full note-level composition analysis (transparent heuristics)."""
    score = deepcopy(score)
    trackmod.ensure_track_ids(score)
    tm = tempo_mod.TempoMap.from_score(score)
    total = _total_beats(score)
    total_bars = max(1, int(math.ceil(total / 4.0)))
    notes = _note_list(score)
    key = _infer_key(score, notes)
    sections = _section_list(score, tm, total)
    chords = _estimate_chords(score, key, sections, total_bars, notes)
    lead_by_section = _lead_notes_by_section(score, sections, total_bars, notes)
    tonic_pcs, tonic_root = _tonic_pcs(key)
    dom_pcs, dom_root = _dominant_pcs(key)
    tracks = score.get('tracks', [])

    # ---------------- melody ----------------
    mel_sections = []
    for s in sections:
        line = _primary_lead_line(lead_by_section, s['index'])
        if not line or not line['notes']:
            mel_sections.append(dict(name=s['name'], lead=None, notes=0, score=0))
            continue
        ns = line['notes']
        intervals = [ns[i + 1]['pitch'] - ns[i]['pitch'] for i in range(len(ns) - 1)]
        absi = [abs(x) for x in intervals]
        steps = sum(1 for x in absi if 1 <= x <= 2)
        stepwise = steps / max(1, len(absi))
        large = sum(1 for x in absi if x > 7)
        very_wide = sum(1 for x in absi if x > 12)
        large_ratio = large / max(1, len(absi))
        very_wide_ratio = very_wide / max(1, len(absi))
        repeats = sum(1 for x in intervals if x == 0)
        repeat_ratio = repeats / max(1, len(intervals))
        lo, hi = _pitch_range(line['instrument'])
        rng = max(n['pitch'] for n in ns) - min(n['pitch'] for n in ns)
        out_range = sum(1 for n in ns if not lo <= n['pitch'] <= hi)
        strong = [n for n in ns if abs((n['start'] % 4.0)) < 0.25 or abs((n['start'] % 4.0) - 2.0) < 0.25]
        strong_chord = sum(1 for n in strong if n['pitch'] % 12 in _chord_for_bar(chords, n['bar'])['pcs'])
        strong_ratio = strong_chord / max(1, len(strong))
        nct_total = 0
        nct_resolved = 0
        for i, n in enumerate(ns):
            ch = _chord_for_bar(chords, n['bar'])
            if n['pitch'] % 12 in ch['pcs']:
                continue
            strong_note = abs((n['start'] % 4.0)) < 0.25 or abs((n['start'] % 4.0) - 2.0) < 0.25
            if not (strong_note or n['length'] >= 0.75):
                continue
            # passing/neighbour between chord tones is acceptable
            prev = ns[i - 1] if i > 0 else None
            nxt = ns[i + 1] if i + 1 < len(ns) else None
            if prev is not None and nxt is not None:
                p_ok = prev['pitch'] % 12 in _chord_for_bar(chords, prev['bar'])['pcs'] and abs(prev['pitch'] - n['pitch']) <= 2
                n_ok = nxt['pitch'] % 12 in _chord_for_bar(chords, nxt['bar'])['pcs'] and abs(nxt['pitch'] - n['pitch']) <= 2
                if p_ok and n_ok and n['length'] <= 1.0:
                    continue
            nct_total += 1
            if nxt is not None and 0 <= nxt['start'] - (n['start'] + n['length']) <= 0.75:
                if abs(nxt['pitch'] - n['pitch']) in (1, 2) and nxt['pitch'] % 12 in _chord_for_bar(chords, nxt['bar'])['pcs']:
                    nct_resolved += 1
        # cadence: last lead note of the section
        last = ns[-1]
        last_ch = _chord_for_bar(chords, last['bar'])
        if s['index'] == len(sections) - 1:
            cad_ok = (last['pitch'] % 12 in tonic_pcs) and (last_ch['root_pc'] == tonic_root or last['pitch'] % 12 in last_ch['pcs'])
        else:
            cad_ok = (last['pitch'] % 12 in last_ch['pcs']) and (last_ch['root_pc'] in (tonic_root, dom_root))
        step_score = float(np.clip((stepwise - 0.20) / 0.45 * 100, 0, 100))
        leap_score = float(np.clip(100 - large_ratio * 450 - very_wide_ratio * 350, 0, 100))
        repeat_score = float(np.clip(100 - max(0.0, repeat_ratio - 0.12) * 350, 0, 100))
        range_score = float(np.clip(100 - max(0, rng - 20) * 6 - out_range * 20, 0, 100))
        strong_score = float(np.clip(strong_ratio / 0.78 * 100, 0, 100))
        nct_score = 100.0 if nct_total == 0 else float(np.clip(nct_resolved / max(1, nct_total) / 0.85 * 100, 0, 100))
        cad_score = 100.0 if cad_ok else 40.0
        mel_sections.append(dict(
            name=s['name'], lead=line['instrument'], lead_track_id=line['track_id'],
            lead_index=line['track_index'] + 1, notes=len(ns),
            stepwise=round(stepwise, 3), large_leaps=large, large_leap_ratio=round(large_ratio, 3),
            very_wide=very_wide, repeats=repeats, repeat_ratio=round(repeat_ratio, 3),
            range_semitones=rng, out_of_range=out_range,
            strong_beat_chord_ratio=round(strong_ratio, 3),
            non_chord_strong= nct_total, non_chord_resolved=nct_resolved,
            nct_resolution_ratio=round(nct_resolved / max(1, nct_total), 3) if nct_total else 1.0,
            cadence_ok=bool(cad_ok), last_note=last['pitch'],
            sub=dict(stepwise=round(step_score, 1), leaps=round(leap_score, 1),
                     repeats=round(repeat_score, 1), range=round(range_score, 1),
                     strong_chord=round(strong_score, 1), nct=round(nct_score, 1),
                     cadence=round(cad_score, 1))))
    valid_mel = [m for m in mel_sections if m.get('notes')]
    if not valid_mel:
        melody_score = 0.0
        mel_raw = dict(stepwise=0, large_leap_ratio=0, repeat_ratio=0, strong_beat_chord_ratio=0,
                       nct_resolution_ratio=0, cadence_ok=False, range_semitones=0)
    else:
        def avg(key_name):
            return float(np.mean([m['sub'][key_name] for m in valid_mel]))
        melody_score = (0.22 * avg('stepwise') + 0.16 * avg('leaps') + 0.10 * avg('repeats') +
                        0.10 * avg('range') + 0.16 * avg('strong_chord') + 0.14 * avg('nct') +
                        0.12 * avg('cadence'))
        mel_raw = dict(stepwise=round(float(np.mean([m['stepwise'] for m in valid_mel])), 3),
                       large_leap_ratio=round(float(np.mean([m['large_leap_ratio'] for m in valid_mel])), 3),
                       repeat_ratio=round(float(np.mean([m['repeat_ratio'] for m in valid_mel])), 3),
                       strong_beat_chord_ratio=round(float(np.mean([m['strong_beat_chord_ratio'] for m in valid_mel])), 3),
                       nct_resolution_ratio=round(float(np.mean([m['nct_resolution_ratio'] for m in valid_mel])), 3),
                       non_chord_strong=sum(m['non_chord_strong'] for m in valid_mel),
                       non_chord_resolved=sum(m['non_chord_resolved'] for m in valid_mel),
                       cadence_ok=all(m['cadence_ok'] for m in valid_mel),
                       range_semitones=max(m['range_semitones'] for m in valid_mel))

    # ---------------- harmony ----------------
    bs = time_notes = 0
    acc_roles = ('bass', 'harmony', 'background', 'rhythm')
    acc_notes = [n for n in notes if n['instrument'] not in PERC and n['role'] in acc_roles]
    fit_dur = tot_dur = 0.0
    for n in acc_notes:
        ch = _chord_for_bar(chords, n['bar'])
        w = max(0.05, n['length'])
        tot_dur += w
        if n['pitch'] % 12 in ch['pcs'] or (n['role'] == 'bass' and n['pitch'] % 12 == ch['root_pc']):
            fit_dur += w
    chord_fit = fit_dur / tot_dur if tot_dur else 1.0
    # dissonance sampled at 0.25 beat
    step = 0.25
    nsteps = max(1, int(math.ceil(total / step)))
    grid = [list() for _ in range(nsteps)]
    for n in notes:
        if n['instrument'] in PERC:
            continue
        a = int(max(0, math.floor(n['start'] / step)))
        b = int(min(nsteps, math.ceil(n['end'] / step)))
        for k in range(a, b):
            grid[k].append((n['track_index'], n['pitch'], 0.35 + 0.65 * n['vel']))
    harsh = total_w = 0.0
    for row in grid:
        if len(row) < 2:
            continue
        for x in range(len(row)):
            for y in range(x + 1, len(row)):
                if row[x][0] == row[y][0]:
                    continue
                ic = abs(row[x][1] - row[y][1]) % 12
                ic = min(ic, 12 - ic)
                w = row[x][2] * row[y][2]
                total_w += w
                if ic == 1:
                    harsh += w
                elif ic == 6:
                    harsh += 0.8 * w
    dissonance = harsh / max(1e-9, total_w)
    diss_score = float(np.clip(100 * (1 - dissonance / 0.16), 0, 100))
    parallels = _parallel_count(score, notes, list(range(len(tracks))))
    parallel_score = float(np.clip(100 - len(parallels) * 22, 0, 100))
    roots = [c['root_pc'] for c in chords]
    distinct_roots = len(set(roots))
    changes = sum(1 for a, b in zip(roots, roots[1:]) if a != b)
    change_frac = changes / max(1, len(roots) - 1) if len(roots) > 1 else 0.0
    if len(roots) <= 1:
        progression_score = 55.0
    else:
        progression_score = 0.6 * float(np.clip(distinct_roots / min(6, len(roots)) * 100, 0, 100)) + \
                            0.4 * float(np.clip(change_frac / 0.6 * 100, 0, 100))
    cad_items = []
    for s in sections:
        last_bar = min(s['end_bar'], len(chords) - 1)
        c_last = chords[last_bar]
        if s['index'] == len(sections) - 1:
            pen = chords[max(last_bar - 1, 0)]
            ok = (c_last['root_pc'] == tonic_root) and (len(chords) == 1 or pen['root_pc'] in (dom_root, (tonic_root + 5) % 12, tonic_root))
        else:
            ok = c_last['root_pc'] in (tonic_root, dom_root)
        cad_items.append((ok, 2.0 if s['index'] == len(sections) - 1 else 1.0))
    cadence_h = sum(w for ok, w in cad_items if ok) / max(1e-9, sum(w for _, w in cad_items))
    cadence_h_score = 100.0 * cadence_h
    harmony_score = (0.26 * float(np.clip((chord_fit - 0.55) / 0.40 * 100, 0, 100)) +
                     0.24 * diss_score + 0.18 * parallel_score + 0.16 * progression_score +
                     0.16 * cadence_h_score)

    # ---------------- thematic ----------------
    motif_item = _primary_lead_line(lead_by_section, sections[0]['index'])
    motif = [n for n in (motif_item['notes'] if motif_item else []) if n['start'] < sections[0]['start_beat'] + 8.0]
    sims = []
    for s in sections:
        item = _primary_lead_line(lead_by_section, s['index'])
        phrase = [n for n in (item['notes'] if item else []) if s['start_beat'] <= n['start'] < s['start_beat'] + 8.0]
        if s['index'] == 0:
            sims.append(dict(section=s['name'], similarity=1.0 if motif else 0.0, notes=len(phrase)))
        else:
            sims.append(dict(section=s['name'], similarity=round(_contour_similarity(motif, phrase), 3), notes=len(phrase)))
    later = [x['similarity'] for x in sims[1:]]
    recall = float(np.mean(later)) if later else 1.0
    recall_score = float(np.clip(recall / 0.72 * 100, 0, 100))
    # exact phrase repetition (2-bar lead phrases) and bar repetition
    phrase_sigs = []
    for s in sections:
        item = _primary_lead_line(lead_by_section, s['index'])
        if not item:
            continue
        for b in range(s['start_bar'], s['end_bar'] + 1, 2):
            ph = [n for n in item['notes'] if b * 4.0 <= n['start'] < (b + 2) * 4.0]
            if len(ph) < 2:
                continue
            base = ph[0]['pitch']
            sig = tuple((round(n['start'] - b * 4.0, 2), round(n['length'], 2), n['pitch'] - base) for n in ph)
            phrase_sigs.append(sig)
    phrase_dup = (len(phrase_sigs) - len(set(phrase_sigs))) / max(1, len(phrase_sigs)) if phrase_sigs else 0.0
    bars = [_bar_signature(score, b) for b in range(total_bars)]
    bar_dup = (len(bars) - len(set(bars))) / max(1, len(bars)) if bars else 0.0
    rep_score = float(np.clip(100 - max(0.0, phrase_dup - 0.25) * 220 - max(0.0, bar_dup - 0.55) * 180, 0, 100))
    # section contrast (note-level)
    feats = []
    for s in sections:
        secn = [n for n in notes if s['start_beat'] - 1e-6 <= n['start'] < s['end_beat'] - 1e-6]
        if not secn:
            continue
        ev = {(n['track_index'], round(n['start'], 3)) for n in secn}
        beats = max(1e-6, s['end_beat'] - s['start_beat'])
        pitched = [n['pitch'] for n in secn if n['instrument'] not in PERC]
        roots_s = {chords[min(max(n['bar'], 0), len(chords) - 1)]['root_pc'] for n in secn}
        feats.append(np.array([
            float(np.mean([n['vel'] for n in secn])) / 1.0,
            len(ev) / beats / 4.0,
            (float(np.mean(pitched)) - 48.0) / 36.0 if pitched else 0.3,
            len({n['track_index'] for n in secn}) / max(1, len(tracks)),
            len(roots_s) / 7.0,
        ]))
    if len(feats) >= 2:
        nv = [float(np.linalg.norm(feats[i + 1] - feats[i])) for i in range(len(feats) - 1)]
        novelty = float(np.mean(nv))
        contrast_t = float(np.clip(novelty / 0.85 * 100, 0, 100))
    else:
        novelty, contrast_t = 0.0, 60.0
    thematic_score = 0.45 * recall_score + 0.25 * rep_score + 0.30 * contrast_t

    # ---------------- narrative ----------------
    energies = [_section_energy(s, notes, tracks, tm, len(tracks)) for s in sections]
    e_vals = [x['energy'] for x in energies]
    ns_sec = len(e_vals)
    if ns_sec == 1:
        # split bars into up to 4 windows for contrast/climax
        n_win = min(4, max(1, total_bars))
        wins = []
        for w in range(n_win):
            sb = total * w / n_win
            eb = total * (w + 1) / n_win
            wins.append(_section_energy(dict(start_beat=sb, end_beat=eb), notes, tracks, tm, len(tracks)))
        win_e = [x['energy'] for x in wins]
        contrast_n = max(win_e) - min(win_e)
        climax_idx = int(np.argmax(win_e))
        climax_score = 100.0 if climax_idx >= n_win - 2 else 60.0
    else:
        contrast_n = max(e_vals) - min(e_vals)
        climax_idx = int(np.argmax(e_vals))
        if ns_sec >= 3:
            climax_score = 100.0 if climax_idx >= ns_sec - 2 else (65.0 if climax_idx == 1 else 45.0)
        else:
            climax_score = 100.0 if e_vals[-1] >= e_vals[0] - 0.02 else 55.0
    contrast_n_score = float(np.clip((contrast_n - 0.03) / 0.28 * 100, 0, 100))
    max_e = max(e_vals) if e_vals else 0.0
    ratio_end = (e_vals[-1] / max_e) if max_e > 0 else 1.0
    ending_score = 100.0 if ratio_end >= 0.88 else (75.0 if ratio_end >= 0.72 else (50.0 if ratio_end >= 0.58 else 30.0))
    # ending resolution
    last_bar = total_bars - 1
    c_last = chords[last_bar] if chords else dict(root_pc=-1, pcs=set())
    final_lead = None
    for item in lead_by_section:
        if item['section'] == len(sections) - 1 and item['notes']:
            final_lead = item['notes'][-1]
    bass_notes = [n for n in notes if (n['role'] == 'bass' or n['instrument'] in BASS_INSTR) and s_final(n, sections)]
    res_parts = [
        1.0 if c_last.get('root_pc') == tonic_root else 0.0,
        1.0 if (final_lead is not None and final_lead['pitch'] % 12 in tonic_pcs) else 0.0,
        1.0 if (bass_notes and min(bass_notes, key=lambda n: -n['end'])['pitch'] % 12 == tonic_root) else 0.0,
        1.0 if (final_lead is not None and (final_lead['end'] >= total - 0.6 or final_lead['length'] >= 1.0)) else 0.0,
    ]
    resolution_score = 100.0 * float(np.mean(res_parts))
    vspread = []
    for ti, tr in enumerate(tracks):
        if tr['instrument'] in PERC:
            continue
        vs = [e[3] for e in tr.get('events', [])]
        if len(vs) >= 4:
            vspread.append(float(np.percentile(vs, 90) - np.percentile(vs, 10)))
    vel_spread = float(np.mean(vspread)) if vspread else 0.0
    vel_spread_score = float(np.clip(vel_spread / 0.15 * 100, 0, 100))
    narrative_score = (0.30 * contrast_n_score + 0.25 * climax_score + 0.20 * ending_score +
                       0.15 * resolution_score + 0.10 * vel_spread_score)

    # ---------------- craft ----------------
    total_notes = len(notes)
    outside = sum(1 for n in notes if not n['in_range'])
    range_score = float(np.clip(100 - outside / max(1, total_notes) * 400, 0, 100))
    overlaps = 0
    for tr in tracks:
        by_pitch = {}
        for e in tr.get('events', []):
            for p in (e[2] if isinstance(e[2], list) else [e[2]]):
                by_pitch.setdefault(int(p), []).append((float(e[0]), float(e[0]) + float(e[1])))
        for p, spans in by_pitch.items():
            spans.sort()
            for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
                if s1 < e0 - 1e-6:
                    overlaps += 1
    overlap_score = float(np.clip(100 - overlaps * 20, 0, 100))
    end_ok = total >= _total_beats(score) - 0.05
    lead_each = all(any(item['section'] == s['index'] and item['notes'] for item in lead_by_section) for s in sections)
    has_bass = any(base_role(t, score) in BASS_ROLES or t['instrument'] in BASS_INSTR for t in tracks)
    bass_present = bool(has_bass and any(n['role'] == 'bass' or n['instrument'] in BASS_INSTR for n in notes))
    coverage_score = 100.0 * np.mean([1.0 if end_ok else 0.0, 1.0 if lead_each else 0.0, 1.0 if bass_present else 0.0])
    warnings = audit(score)
    audit_score = float(np.clip(100 - len(warnings) * 20, 0, 100))
    craft_score = 0.40 * range_score + 0.20 * overlap_score + 0.15 * coverage_score + 0.15 * audit_score + 0.10 * (100.0 if lead_each else 0.0)

    subs = dict(melody=round(float(melody_score), 1), harmony=round(float(harmony_score), 1),
                thematic=round(float(thematic_score), 1), narrative=round(float(narrative_score), 1),
                craft=round(float(craft_score), 1))
    total_score = sum(WEIGHTS[k] * subs[k] for k in WEIGHTS)
    raw = dict(
        key=key['name'], key_tonic=key['tonic'], key_mode=key['mode'], key_corr=key['corr'],
        bars=total_bars, total_beats=round(total, 3), sections=[s['name'] for s in sections],
        melody=mel_raw, melody_sections=mel_sections,
        harmony=dict(chord_fit=round(chord_fit, 3), dissonance=round(dissonance, 4),
                     parallel_fifths=sum(1 for p in parallels if p['kind'] == 'P5'),
                     parallel_octaves=sum(1 for p in parallels if p['kind'] == 'P8'),
                     parallels=parallels, distinct_roots=distinct_roots,
                     root_change_fraction=round(change_frac, 3),
                     cadence_score=round(cadence_h_score, 1)),
        chords=[dict(bar=c['bar'], root=NOTE_NAMES[c['root_pc']], root_pc=c['root_pc'],
                     roman=c['roman'], name=c['name'], quality=c['quality'],
                     bass_pc=(NOTE_NAMES[c['bass_pc']] if c['bass_pc'] is not None else None),
                     source=c['source']) for c in chords],
        thematic=dict(motif_notes=len(motif), section_similarity=sims,
                      recall=round(recall, 3), recall_score=round(recall_score, 1),
                      phrase_dup_ratio=round(phrase_dup, 3), bar_dup_ratio=round(bar_dup, 3),
                      repetition_score=round(rep_score, 1), section_novelty=round(novelty, 3),
                      contrast_score=round(contrast_t, 1)),
        narrative=dict(section_energy=energies, contrast=round(contrast_n, 3),
                       contrast_score=round(contrast_n_score, 1), climax_index=climax_idx + 1,
                       climax_score=round(climax_score, 1), ending_ratio=round(ratio_end, 3),
                       ending_score=round(ending_score, 1), resolution_parts=res_parts,
                       resolution_score=round(resolution_score, 1), velocity_spread=round(vel_spread, 3),
                       velocity_spread_score=round(vel_spread_score, 1)),
        craft=dict(notes=total_notes, out_of_range=outside, overlaps=overlaps,
                   coverage_ok=bool(end_ok and lead_each and bass_present), bass_present=bass_present,
                   warnings=warnings, range_score=round(range_score, 1), overlap_score=round(overlap_score, 1),
                   coverage_score=round(coverage_score, 1), audit_score=round(audit_score, 1)),
        lead_tracks=[dict(section=x['name'], lead=x.get('lead'), lead_track_id=x.get('lead_track_id'),
                          lead_index=x.get('lead_index')) for x in mel_sections],
    )
    issues = _build_issues(raw, subs)
    return dict(version=COMPOSITION_VERSION, engine_version=ENGINE_VERSION,
                total=round(float(total_score), 2), subscores=subs, raw=raw, issues=issues,
                note='heuristic composition indicators (melody/harmony/theme/narrative/craft); not a human aesthetic judgement')


def s_final(note, sections):
    """True when a note belongs to the final section."""
    if not sections:
        return True
    return note['start'] >= sections[-1]['start_beat'] - 1e-6


def _build_issues(raw, subs):
    out = []

    def add(area, sev, msg, ops):
        out.append(dict(area=area, severity=sev, message=msg, suggested_ops=ops))

    m = raw['melody']
    if m.get('large_leap_ratio', 0) > 0.08:
        add('melody', 2, f"主奏大跳（>7 半音）占比 {m['large_leap_ratio']:.0%}", ['fix_large_leaps'])
    if m.get('stepwise', 1) < 0.5:
        add('melody', 2, f"级进比例偏低 {m['stepwise']:.0%}", ['fix_large_leaps', 'add_passing_tones'])
    if m.get('repeat_ratio', 0) > 0.15:
        add('melody', 1, f"同音重复比例偏高 {m['repeat_ratio']:.0%}", ['add_passing_tones'])
    if m.get('strong_beat_chord_ratio', 1) < 0.68:
        add('melody', 2, f"强拍和弦音比例偏低 {m['strong_beat_chord_ratio']:.0%}", ['fix_non_chord_tones'])
    if m.get('nct_resolution_ratio', 1) < 0.72:
        add('melody', 2, f"强拍/长时值和弦外音解决率 {m['nct_resolution_ratio']:.0%}", ['fix_non_chord_tones'])
    if not m.get('cadence_ok', True):
        add('melody', 2, '存在乐句/终止落音不在和弦或主和弦上', ['phrase_cadence'])

    h = raw['harmony']
    if h.get('chord_fit', 1) < 0.78:
        add('harmony', 2, f"伴奏和弦音吻合度 {h['chord_fit']:.0%}", ['strengthen_cadence'])
    if h.get('dissonance', 0) > 0.10:
        add('harmony', 2, f"不协和采样 {h['dissonance']:.1%}", ['fix_parallels', 'fix_non_chord_tones'])
    if h.get('parallel_fifths', 0) + h.get('parallel_octaves', 0) > 0:
        add('harmony', 2, f"平行五/八度 {h['parallel_fifths']} / {h['parallel_octaves']} 处", ['fix_parallels'])
    if h.get('cadence_score', 100) < 80:
        add('harmony', 2, f"段落终止和声偏弱（{h['cadence_score']:.0f}）", ['strengthen_cadence'])
    if h.get('distinct_roots', 9) <= 1 and raw['bars'] >= 4:
        add('harmony', 1, '和声进行缺少变化', ['strengthen_cadence'])

    t = raw['thematic']
    if t.get('recall', 1) < 0.55 and len(raw['sections']) > 1:
        add('thematic', 2, f"后续段落主题召回相似度仅 {t['recall']:.2f}", ['recall_motif'])
    if t.get('phrase_dup_ratio', 0) > 0.30:
        add('thematic', 1, f"完全重复的 2 小节乐句占比 {t['phrase_dup_ratio']:.0%}", ['vary_repetition'])
    if t.get('bar_dup_ratio', 0) > 0.65:
        add('thematic', 1, f"完全重复小节占比 {t['bar_dup_ratio']:.0%}", ['vary_repetition'])
    if t.get('contrast_score', 100) < 40 and len(raw['sections']) > 1:
        add('thematic', 1, f"段落间材料对比偏弱（{t['contrast_score']:.0f}）", ['recall_motif', 'shape_energy'])

    n = raw['narrative']
    if n.get('contrast_score', 100) < 40:
        add('narrative', 2, f"段落能量对比偏弱（{n['contrast']:.2f}）", ['shape_energy'])
    if n.get('climax_score', 100) < 100:
        add('narrative', 2, '高潮位置不在最后/倒数第二段', ['shape_energy'])
    if n.get('ending_score', 100) < 75:
        add('narrative', 1, f"结尾能量相对峰值 {n['ending_ratio']:.2f}", ['shape_energy', 'strengthen_cadence'])
    if n.get('resolution_score', 100) < 75:
        add('narrative', 2, '结尾未稳定收束到主和弦/主音', ['strengthen_cadence', 'phrase_cadence'])
    if n.get('velocity_spread_score', 100) < 60:
        add('narrative', 1, '力度层次偏平', ['shape_energy'])

    c = raw['craft']
    if c.get('out_of_range', 0):
        add('craft', 2, f"{c['out_of_range']} 个音符超出建议音域", [])
    if c.get('overlaps', 0):
        add('craft', 2, f"{c['overlaps']} 处同音重叠", [])
    if not c.get('coverage_ok', True):
        add('craft', 2, '时长/主奏/低音覆盖不完整', ['strengthen_cadence', 'phrase_cadence'])
    if c.get('warnings'):
        add('craft', 1, 'audit 警告：' + '; '.join(c['warnings'][:3]), [])
    out.sort(key=lambda x: (-x['severity'], x['area']))
    return out


# --------------------------------------------------------------------------- operator helpers
def resolve_locks(score, locks):
    """Resolve a user lock spec into concrete track indices / section indices / ranges / chords / instruments.

    ``locks`` keys (all optional):
      * ``tracks``: track ids or 1-based indices to freeze (no note edits; these are
        the user-locked melody / voice tracks);
      * ``sections``: section names or 1-based indices (or ``"all"``) to freeze;
      * ``chords``: true -> the per-bar chord progression (root + triad pitch classes)
        must not change (cadence/harmony edits are skipped);
      * ``instruments``: list of instrument names to freeze (empty list = freeze current
        instrumentation; None = not locked).
    Unknown track/section references raise ValueError (never silently ignored).
    """
    if not locks:
        return dict(_resolved=True, tracks=[], sections=[], section_ranges=[], chords=False,
                    instruments=None)
    if locks.get('_resolved'):
        return locks
    sc = deepcopy(score)
    trackmod.ensure_track_ids(sc)
    tm = tempo_mod.TempoMap.from_score(sc)
    total = _total_beats(sc)
    sections = _section_list(sc, tm, total)
    trefs = locks.get('tracks') or []
    if isinstance(trefs, (str, int)) and not isinstance(trefs, bool):
        trefs = [trefs]
    resolved = []
    for ref in trefs:
        got = trackmod.resolve_refs(sc, [ref], allow_names=False)
        if not got:
            raise ValueError(f'unknown lock track reference: {ref!r}')
        if got[0] not in resolved:
            resolved.append(got[0])
    secs = []
    srefs = locks.get('sections') or []
    if isinstance(srefs, (str, int)) and not isinstance(srefs, bool):
        srefs = [srefs]
    for ref in srefs:
        if isinstance(ref, int) and not isinstance(ref, bool):
            idxs = [ref - 1]
        else:
            txt = str(ref).strip()
            if txt.lower() == 'all':
                idxs = list(range(len(sections)))
            elif txt in [x['name'] for x in sections]:
                idxs = [[x['name'] for x in sections].index(txt)]
            elif txt.isdigit():
                idxs = [int(txt) - 1]
            else:
                raise ValueError(f'unknown lock section reference: {ref!r}')
        for idx in idxs:
            if not 0 <= idx < len(sections):
                raise ValueError(f'lock section out of range: {ref!r}')
            if idx not in secs:
                secs.append(idx)
    secs.sort()
    inst = locks.get('instruments', None)
    if inst is not None:
        inst = [inst] if isinstance(inst, str) else list(inst)
        if not inst:
            inst = [t['instrument'] for t in sc.get('tracks', [])]
    ranges = [(sections[i]['start_beat'], sections[i]['end_beat']) for i in secs]
    return dict(_resolved=True, tracks=resolved, sections=secs, section_ranges=ranges,
                chords=bool(locks.get('chords')), instruments=inst)


def _lock_ctx(ctx):
    lk = ctx.get('locks')
    return lk if lk and lk.get('_resolved') else None


def _beat_locked(ctx, beat):
    lk = _lock_ctx(ctx)
    if not lk:
        return False
    b = float(beat)
    return any(a - 1e-6 <= b < e - 1e-6 for a, e in lk.get('section_ranges', []))


def _track_locked(ctx, ti):
    lk = _lock_ctx(ctx)
    return bool(lk and ti in lk.get('tracks', []))


def _context(score, locks=None):
    sc = deepcopy(score)
    trackmod.ensure_track_ids(sc)
    tm = tempo_mod.TempoMap.from_score(sc)
    total = _total_beats(sc)
    bars = max(1, int(math.ceil(total / 4.0)))
    notes = _note_list(sc)
    key = _infer_key(sc, notes)
    sections = _section_list(sc, tm, total)
    chords = _estimate_chords(sc, key, sections, bars, notes)
    lead = _lead_notes_by_section(sc, sections, bars, notes)
    return dict(score=sc, tm=tm, total=total, bars=bars, notes=notes, key=key,
                sections=sections, chords=chords, lead=lead, locks=resolve_locks(sc, locks))


def _sort_all(score):
    for tr in score.get('tracks', []):
        tr['events'].sort(key=lambda e: (float(e[0]), 9e9 if isinstance(e[2], list) else float(e[2])))


def _edit(op, ti, tr, ei, e, before, after, reason):
    return dict(op=op, track_id=trackmod.track_ids({'tracks': [tr]})[0] if False else None,
                track_index=ti + 1, instrument=tr['instrument'], event_index=ei,
                beat=round(float(e[0]), 3), length=round(float(e[1]), 3),
                before=before, after=after, reason=reason)


def _track_tid(score, ti):
    return trackmod.track_ids(score)[ti]


def _lead_lines(ctx):
    """[(track_index, notes)] for all active main-lead tracks per section."""
    return [(item['track_index'], item['notes'], item['section'], item['track_id'], item['instrument'])
            for item in ctx['lead'] if item['notes']]


def _note_pitch(n):
    return n['pitch']


def _chord_at(ctx, beat_or_bar, is_bar=False):
    bar = int(beat_or_bar) if is_bar else int(math.floor(beat_or_bar / 4.0))
    return ctx['chords'][_clamp(bar, 0, len(ctx['chords']) - 1)] if ctx['chords'] else dict(pcs=set(), root_pc=0)


def _candidate_pitches(lo, hi, pcs, around, max_delta=6):
    out = []
    for pc in pcs:
        base = int(around) - (int(around) % 12) + int(pc)
        for octv in (-12, 0, 12, 24):
            q = base + octv
            if lo <= q <= hi and abs(q - around) <= max_delta:
                out.append(int(q))
    return sorted(set(out), key=lambda q: (abs(q - around), q))


def _replace_note_pitch(score, ctx, ti, note, new_pitch, op, edits, reason):
    tr = score['tracks'][ti]
    ev = tr['events']
    # locate the event by start/event index (notes were built from the same score order)
    ei = note['event_index']
    if not 0 <= ei < len(ev):
        return False
    e = ev[ei]
    if isinstance(e[2], list):
        return False
    if int(e[2]) == int(new_pitch):
        return False
    before = [float(e[0]), float(e[1]), int(e[2]), float(e[3])]
    e[2] = int(new_pitch)
    after = [float(e[0]), float(e[1]), int(e[2]), float(e[3])]
    edits.append(dict(op=op, track_id=_track_tid(score, ti), track_index=ti + 1,
                      instrument=tr['instrument'], event_index=ei, beat=round(float(e[0]), 3),
                      length=round(float(e[1]), 3), before=before, after=after, reason=reason))
    return True


def _set_event_velocity(score, ti, ei, new_vel, op, edits, reason):
    tr = score['tracks'][ti]
    e = tr['events'][ei]
    old = float(e[3])
    nv = round(float(_clamp(new_vel, 0.05, 1.0)), 4)
    if abs(nv - old) < 0.005:
        return False
    before = [float(e[0]), float(e[1]), e[2] if isinstance(e[2], list) else int(e[2]), old]
    e[3] = nv
    after = [float(e[0]), float(e[1]), e[2] if isinstance(e[2], list) else int(e[2]), nv]
    edits.append(dict(op=op, track_id=_track_tid(score, ti), track_index=ti + 1,
                      instrument=tr['instrument'], event_index=ei, beat=round(float(e[0]), 3),
                      length=round(float(e[1]), 3), before=before, after=after, reason=reason))
    return True


# --------------------------------------------------------------------------- operators
def op_strengthen_cadence(score, ctx, limit):
    """Set section-ending harmony/bass to tonic (final) or dominant (half cadence)."""
    edits = []
    key = ctx['key']
    tonic_pcs, tonic_root = _tonic_pcs(key)
    dom_pcs, dom_root = _dominant_pcs(key)
    sub_root = (tonic_root + 5) % 12
    sections, chords, tracks = ctx['sections'], ctx['chords'], score['tracks']
    if not chords:
        return edits
    lk = _lock_ctx(ctx)
    if lk and lk.get('chords'):
        return edits                      # chord progression is user-locked
    if lk:
        sections = [s for s in sections if s['index'] not in lk['sections']]
        if not sections:
            return edits
    locked_tracks = set(lk['tracks']) if lk else set()
    bass_idx = [i for i, t in enumerate(tracks)
                if (base_role(t, score) in BASS_ROLES or t['instrument'] in BASS_INSTR)
                and i not in locked_tracks]
    harm_idx = [i for i, t in enumerate(tracks)
                if t['instrument'] not in PERC and base_role(t, score) in ('harmony', 'background')
                and i not in locked_tracks]
    if not bass_idx and not harm_idx:
        return edits
    bar_edits = {}

    def target_bar(bar, pcs, root_pc, tag, bar_limit=4, use_harm=True):
        per = 0
        for ti in (bass_idx + (harm_idx if use_harm else [])):
            tr = tracks[ti]
            is_bass = ti in bass_idx
            lo, hi = _pitch_range(tr['instrument'])
            for ei, e in enumerate(tr['events']):
                if len(edits) >= limit or per >= bar_limit:
                    return
                st, ln = float(e[0]), float(e[1])
                if not (bar * 4.0 - 1e-6 <= st < (bar + 1) * 4.0 - 1e-6):
                    continue
                pitches = e[2] if isinstance(e[2], list) else [e[2]]
                new = []
                changed = False
                # pitches already sounding in this track while this event plays
                busy = set()
                for oi, oe in enumerate(tr['events']):
                    if oi == ei:
                        continue
                    os_, ol_ = float(oe[0]), float(oe[1])
                    if os_ < st + ln - 1e-6 and os_ + ol_ > st + 1e-6:
                        for op_ in (oe[2] if isinstance(oe[2], list) else [oe[2]]):
                            busy.add(int(op_))
                for p in pitches:
                    pc = int(p) % 12
                    # bass must land on the target ROOT (fifth/third of the triad is not enough
                    # for cadence detection); other voices may keep any triad tone
                    if pc in pcs and not (is_bass and pc != root_pc):
                        new.append(int(p))
                        continue
                    pool = [q for q in _candidate_pitches(lo, hi, pcs, int(p), 7)
                            if ((not is_bass) or q % 12 == root_pc) and q not in busy]
                    if not pool:
                        pool = [q for q in _candidate_pitches(lo, hi, pcs, int(p), 9) if q not in busy]
                    if not pool:
                        new.append(int(p))
                        continue
                    q = pool[0]
                    if q != p:
                        changed = True
                    new.append(q)
                if not changed:
                    continue
                if is_bass and not any(q % 12 == root_pc for q in new):
                    # force the bass root (keeping clear of other sounding notes)
                    roots = [q for q in _candidate_pitches(lo, hi, {root_pc}, int(pitches[0]), 12) if q not in busy]
                    if roots:
                        new = [roots[0]]
                before = [st, ln, e[2] if isinstance(e[2], list) else int(e[2]), float(e[3])]
                e[2] = sorted(set(new)) if isinstance(e[2], list) else new[0]
                after = [st, ln, e[2] if isinstance(e[2], list) else int(e[2]), float(e[3])]
                edits.append(dict(op='strengthen_cadence', track_id=_track_tid(score, ti), track_index=ti + 1,
                                  instrument=tr['instrument'], event_index=ei, beat=round(st, 3),
                                  length=round(ln, 3), before=before, after=after,
                                  reason=f'cadence {tag}: bar {bar + 1} → {NOTE_NAMES[root_pc]} '
                                         f'({"".join(NOTE_NAMES[p] + " " for p in sorted(pcs)).strip()})'))
                per += 1
                bar_edits[(ti, bar)] = bar_edits.get((ti, bar), 0) + 1

    order = ([sections[-1]] + [s for s in sections[:-1]]) if sections else []
    for s in order:
        last_bar = min(s['end_bar'], len(chords) - 1)
        is_final = s['index'] == len(sections) - 1
        if is_final:
            c_last = chords[last_bar]
            if c_last['root_pc'] != tonic_root:
                target_bar(last_bar, tonic_pcs, tonic_root, f'final {s["name"]}')
            pen = last_bar - 1
            if pen >= s['start_bar']:
                c_pen = chords[pen]
                if c_pen['root_pc'] not in (dom_root, sub_root, tonic_root):
                    # approach: fixing the bass root is enough and leaves the pad colour intact
                    target_bar(pen, dom_pcs, dom_root, f'approach {s["name"]}', bar_limit=6, use_harm=False)
        else:
            c_last = chords[last_bar]
            if c_last['root_pc'] not in (tonic_root, dom_root):
                target_bar(last_bar, dom_pcs, dom_root, f'half-cadence {s["name"]}')
    _sort_all(score)
    return edits


def op_phrase_cadence(score, ctx, limit):
    """Make each phrase/section end land on a chord/tonic tone; sustain the final lead note."""
    edits = []
    key = ctx['key']
    tonic_pcs, tonic_root = _tonic_pcs(key)
    sections = ctx['sections']
    lines = ctx['lead']
    lk = _lock_ctx(ctx)
    if lk:
        sections = [s for s in sections if s['index'] not in lk['sections']]
    for s in reversed(sections):
        if len(edits) >= limit:
            break
        items = [x for x in lines if x['section'] == s['index'] and x['notes']]
        if not items:
            continue
        is_final = s['index'] == len(sections) - 1
        for item in items:
            if len(edits) >= limit:
                break
            ti = item['track_index']
            if _track_locked(ctx, ti):
                continue
            ns = item['notes']
            last = ns[-1]
            tr = score['tracks'][ti]
            lo, hi = _pitch_range(tr['instrument'])
            bar = min(max(last['bar'], 0), len(ctx['chords']) - 1)
            local = ctx['chords'][bar]
            if is_final:
                target_pcs = tonic_pcs
                target_root = tonic_root
            else:
                target_pcs = local['pcs'] or tonic_pcs
                target_root = local['root_pc']
            p = last['pitch']
            changed = False
            newp = p
            if p % 12 not in target_pcs:
                cands = _candidate_pitches(lo, hi, target_pcs, p, 7)
                if cands:
                    if is_final:
                        pref = [q for q in cands if q % 12 == target_root]
                        newp = pref[0] if pref else cands[0]
                    else:
                        newp = cands[0]
                    changed = True
            # sustain the final lead note to the target end
            ev = tr['events'][last['event_index']]
            end_len = None
            if is_final and float(ev[0]) + float(ev[1]) < ctx['total'] - 0.25:
                end_len = max(float(ev[1]), ctx['total'] - float(ev[0]))
            if not changed and end_len is None:
                continue
            before = [float(ev[0]), float(ev[1]), ev[2] if isinstance(ev[2], list) else int(ev[2]), float(ev[3])]
            if changed:
                ev[2] = int(newp)
            if end_len is not None:
                ev[1] = round(end_len, 3)
            after = [float(ev[0]), float(ev[1]), ev[2] if isinstance(ev[2], list) else int(ev[2]), float(ev[3])]
            edits.append(dict(op='phrase_cadence', track_id=_track_tid(score, ti), track_index=ti + 1,
                              instrument=tr['instrument'], event_index=last['event_index'],
                              beat=round(float(ev[0]), 3), length=round(float(ev[1]), 3),
                              before=before, after=after,
                              reason=('final cadence: lead resolves to tonic'
                                      if is_final else f'section end: lead resolves to {local["name"]} chord')
                                     + (' + sustain to end' if end_len is not None else '')))
    _sort_all(score)
    return edits


def op_fix_parallels(score, ctx, limit):
    """Resolve parallel perfect fifths/octaves between independent voices."""
    edits = []
    paras = _parallel_count(score, ctx['notes'], list(range(len(score['tracks']))))
    tids = trackmod.track_ids(score)
    per_bar = {}
    for para in paras:
        if len(edits) >= limit:
            break
        t_a, t_b = para['tracks']
        ia, ib = tids.index(t_a), tids.index(t_b)
        ta, tb = score['tracks'][ia], score['tracks'][ib]
        # choose the voice to move: prefer non-lead, non-bass, single-note events
        cands = []
        for ti in (ib, ia):
            tr = score['tracks'][ti]
            lead = any(role_at(tr, float(e[0]) + 0.1) in LEAD_ROLES for e in tr.get('events', []))
            bass = base_role(tr, score) in BASS_ROLES or tr['instrument'] in BASS_INSTR
            cands.append(((2 if lead else 0) + (1 if bass else 0), ti))
        cands.sort()
        lk = _lock_ctx(ctx)
        t1 = para.get('next_beat', para['at_beat'] + 1.0)
        bar_guess = int(t1 // 4.0)
        mt = None
        for _, cand_ti in cands:
            if _track_locked(ctx, cand_ti):
                continue
            if _beat_locked(ctx, t1):
                continue
            ctr = score['tracks'][cand_ti]
            if lk and lk.get('chords') and (base_role(ctr, score) in BASS_ROLES or
                                            ctr['instrument'] in BASS_INSTR or
                                            base_role(ctr, score) in ('harmony', 'background')):
                continue
            mt = cand_ti
            break
        if mt is None:
            continue
        other = ia if mt == ib else ib
        tr = score['tracks'][mt]
        ev = tr['events']
        # locate the note at the *second* pair by pitches
        p_move = para['pitches'][2] if mt == ia else para['pitches'][3]
        p_other = para['pitches'][3] if mt == ia else para['pitches'][2]
        target_ei = None
        for ei, e in enumerate(ev):
            if isinstance(e[2], list):
                continue
            if abs(float(e[0]) - t1) <= 0.75 and int(e[2]) == int(p_move):
                target_ei = ei
                break
        if target_ei is None:
            # fallback: match second pair by pitch only (within a bar)
            for ei, e in enumerate(ev):
                if not isinstance(e[2], list) and int(e[2]) == int(p_move) and t1 - 1.0 <= float(e[0]) <= t1 + 1.0:
                    target_ei = ei
                    break
        if target_ei is None:
            continue
        e = ev[target_ei]
        bar = int(math.floor(float(e[0]) / 4.0))
        key = (mt, bar)
        if per_bar.get(key, 0) >= 2:
            continue
        ch = ctx['chords'][_clamp(bar, 0, len(ctx['chords']) - 1)] if ctx['chords'] else dict(pcs=set())
        lo, hi = _pitch_range(tr['instrument'])
        pcs = set(ch.get('pcs') or ctx['key']['pcs'])
        lower = p_move < p_other
        pool = _candidate_pitches(lo, hi, pcs, int(p_move), 7)
        if not pool:
            pool = _candidate_pitches(lo, hi, ctx['key']['pcs'], int(p_move), 7)
        newp = None
        for q in pool:
            if q == p_move or q == p_other:
                continue
            ic = abs(q - p_other) % 12
            if ic in (0, 7):
                continue
            if lower and not (q < p_other):
                continue
            if (not lower) and not (q > p_other):
                continue
            newp = q
            break
        if newp is None:
            continue
        before = [float(e[0]), float(e[1]), int(e[2]), float(e[3])]
        e[2] = int(newp)
        after = [float(e[0]), float(e[1]), int(e[2]), float(e[3])]
        per_bar[key] = per_bar.get(key, 0) + 1
        edits.append(dict(op='fix_parallels', track_id=tids[mt], track_index=mt + 1,
                          instrument=tr['instrument'], event_index=target_ei,
                          beat=round(float(e[0]), 3), length=round(float(e[1]), 3),
                          before=before, after=after,
                          reason=f"{para['kind']} parallel with {tids[other]} at beat {para['at_beat']}; "
                                 f"move inner/bass voice to chord tone"))
    _sort_all(score)
    return edits


def op_fix_non_chord_tones(score, ctx, limit):
    """Resolve strong-beat / long non-chord melody tones to the nearest chord tone."""
    edits = []
    key = ctx['key']
    per_bar = {}
    for ti, ns, sec, tid, inst in _lead_lines(ctx):
        if len(edits) >= limit:
            break
        tr = score['tracks'][ti]
        lo, hi = _pitch_range(inst)
        for i, n in enumerate(ns):
            if len(edits) >= limit:
                break
            if _track_locked(ctx, ti) or _beat_locked(ctx, n['start']):
                continue
            bar = min(max(n['bar'], 0), len(ctx['chords']) - 1)
            ch = ctx['chords'][bar]
            p = n['pitch']
            if p % 12 in ch['pcs']:
                continue
            strong = abs((n['start'] % 4.0)) < 0.25 or abs((n['start'] % 4.0) - 2.0) < 0.25
            if not (strong or n['length'] >= 0.75):
                continue
            prev = ns[i - 1] if i > 0 else None
            nxt = ns[i + 1] if i + 1 < len(ns) else None
            # already resolved by step to a chord tone, or a passing/neighbour tone
            if nxt is not None and 0 <= nxt['start'] - (n['start'] + n['length']) <= 0.75:
                nch = _chord_for_bar(ctx['chords'], nxt['bar'])
                if abs(nxt['pitch'] - p) in (1, 2) and nxt['pitch'] % 12 in nch['pcs']:
                    continue
            if prev is not None and nxt is not None and n['length'] <= 1.0:
                pch = _chord_for_bar(ctx['chords'], prev['bar'])
                nch = _chord_for_bar(ctx['chords'], nxt['bar'])
                if (prev['pitch'] % 12 in pch['pcs'] and abs(prev['pitch'] - p) <= 2 and
                        nxt['pitch'] % 12 in nch['pcs'] and abs(nxt['pitch'] - p) <= 2):
                    continue
            if per_bar.get((ti, bar), 0) >= 2:
                continue
            cands = _candidate_pitches(lo, hi, ch['pcs'], p, 4)
            if not cands:
                continue
            newp = cands[0]
            if _replace_note_pitch(score, ctx, ti, n, newp, 'fix_non_chord_tones', edits,
                                   f'strong/long NCT {NOTE_NAMES[p % 12]} → chord tone {NOTE_NAMES[newp % 12]} '
                                   f'({ch["name"]}, bar {bar + 1})'):
                per_bar[(ti, bar)] = per_bar.get((ti, bar), 0) + 1
    _sort_all(score)
    return edits


def op_fix_large_leaps(score, ctx, limit):
    """Reduce melodic leaps larger than a perfect fifth while preserving contour direction."""
    edits = []
    per_bar = {}
    for ti, ns, sec, tid, inst in _lead_lines(ctx):
        if len(edits) >= limit:
            break
        tr = score['tracks'][ti]
        lo, hi = _pitch_range(inst)
        for i in range(1, len(ns)):
            if len(edits) >= limit:
                break
            if _track_locked(ctx, ti) or _beat_locked(ctx, ns[i]['start']):
                continue
            a, b = ns[i - 1]['pitch'], ns[i]['pitch']
            iv = b - a
            if abs(iv) <= 7:
                continue
            bar = min(max(ns[i]['bar'], 0), len(ctx['chords']) - 1)
            if per_bar.get((ti, bar), 0) >= 2:
                continue
            ch = ctx['chords'][bar]
            direction = 1 if iv > 0 else -1
            pool = _candidate_pitches(lo, hi, set(ch['pcs']) | set(ctx['key']['pcs']), b, 12)
            best = None
            for q in pool:
                if q == a:
                    continue
                gap = q - a
                if abs(gap) > 7 or abs(gap) < 2 or (1 if gap > 0 else -1) != direction:
                    continue
                # prefer chord tones and the smallest change from the original note
                score_q = abs(q - b) - (2.5 if q % 12 in ch['pcs'] else 0.0)
                if best is None or score_q < best[0]:
                    best = (score_q, q)
            if best is None:
                continue
            newp = best[1]
            if _replace_note_pitch(score, ctx, ti, ns[i], newp, 'fix_large_leaps', edits,
                                   f'leap {a}→{b} ({iv:+d} st) smoothed to {a}→{newp} ({newp - a:+d} st); '
                                   f'chord {ch["name"]}'):
                per_bar[(ti, bar)] = per_bar.get((ti, bar), 0) + 1
    _sort_all(score)
    return edits


def op_recall_motif(score, ctx, limit):
    """Re-state the main motif (transposed to the local chord) in a section with weak recall."""
    edits = []
    key = ctx['key']
    sections = ctx['sections']
    if len(sections) < 2 or len(edits) >= limit:
        return edits
    lk = _lock_ctx(ctx)
    unlocked_sections = [s for s in sections if not (lk and s['index'] in lk['sections'])]
    if len(unlocked_sections) < 2:
        return edits
    m_first = [x for x in ctx['lead'] if x['section'] == 0 and x['notes'] and not _track_locked(ctx, x['track_index'])]
    if not m_first:
        return edits
    motif = [n for n in m_first[0]['notes'] if n['start'] < sections[0]['start_beat'] + 8.0]
    if len(motif) < 2:
        return edits
    m_int = [motif[i + 1]['pitch'] - motif[i]['pitch'] for i in range(len(motif) - 1)]
    # choose the weakest later section (lowest first-phrase similarity)
    best = None
    for s in unlocked_sections[1:]:
        items = [x for x in ctx['lead'] if x['section'] == s['index'] and x['notes'] and not _track_locked(ctx, x['track_index'])]
        if not items:
            continue
        phrase = [n for n in items[0]['notes'] if s['start_beat'] <= n['start'] < s['start_beat'] + 8.0]
        sim = _contour_similarity(motif, phrase)
        if best is None or sim < best[0]:
            best = (sim, s, phrase)
    if best is None or best[0] >= 0.62:
        return edits
    _, s, _ = best
    start_bar = s['start_bar']
    local_root = ctx['chords'][_clamp(start_bar, 0, len(ctx['chords']) - 1)]['root_pc']
    items = [x for x in ctx['lead'] if x['section'] == s['index'] and x['notes'] and not _track_locked(ctx, x['track_index'])]
    for item in items:
        if len(edits) >= limit:
            break
        ti = item['track_index']
        tr = score['tracks'][ti]
        lo, hi = _pitch_range(tr['instrument'])
        phrase = [n for n in item['notes'] if s['start_beat'] <= n['start'] < s['start_beat'] + 8.0]
        if len(phrase) < 2:
            continue
        # choose a root-position starting pitch (pc = local chord root) near the phrase's
        # original register that keeps the whole contour in range
        start_pitch = None
        ref = phrase[0]['pitch']
        roots = sorted([q for q in range(lo, hi + 1) if q % 12 == local_root], key=lambda q: abs(q - ref))
        for pc_oct in roots:
            seq = [pc_oct]
            for k in range(1, len(phrase)):
                seq.append(seq[-1] + m_int[min(k - 1, len(m_int) - 1)])
            if all(lo <= q <= hi for q in seq):
                start_pitch = pc_oct
                break
        if start_pitch is None:
            continue
        seq = [start_pitch]
        for k in range(1, len(phrase)):
            seq.append(seq[-1] + m_int[min(k - 1, len(m_int) - 1)])
        for k, n in enumerate(phrase):
            if len(edits) >= limit:
                break
            newp = seq[k]
            if newp == n['pitch']:
                continue
            if _replace_note_pitch(score, ctx, ti, n, newp, 'recall_motif', edits,
                                   f'motif recall in {s["name"]} (bar {n["bar"] + 1}); local root '
                                   f'{NOTE_NAMES[local_root]}; contour from section 1'):
                pass
    _sort_all(score)
    return edits


def op_vary_repetition(score, ctx, limit):
    """Break literal repeated 2-bar lead phrases by varying the last note (keeps motif identity)."""
    edits = []
    sections = ctx['sections']
    phrases = []
    lk = _lock_ctx(ctx)
    for s in sections:
        if lk and s['index'] in lk['sections']:
            continue
        items = [x for x in ctx['lead'] if x['section'] == s['index'] and x['notes'] and not _track_locked(ctx, x['track_index'])]
        if not items:
            continue
        item = items[0]
        for b in range(s['start_bar'], s['end_bar'] + 1, 2):
            ph = [n for n in item['notes'] if b * 4.0 <= n['start'] < (b + 2) * 4.0]
            if len(ph) < 2:
                continue
            base = ph[0]['pitch']
            sig = tuple((round(n['start'] - b * 4.0, 2), round(n['length'], 2), n['pitch'] - base) for n in ph)
            phrases.append((sig, item, ph, s))
    seen = {}
    for sig, item, ph, s in phrases:
        seen.setdefault(sig, []).append((item, ph, s))
    for sig, group in seen.items():
        if len(group) < 2 or len(edits) >= limit:
            continue
        item, ph, s = group[-1]          # vary the later occurrence
        last = ph[-1]
        tr = score['tracks'][item['track_index']]
        lo, hi = _pitch_range(tr['instrument'])
        bar = min(max(last['bar'], 0), len(ctx['chords']) - 1)
        ch = ctx['chords'][bar]
        p = last['pitch']
        cands = _candidate_pitches(lo, hi, ch['pcs'] or ctx['key']['pcs'], p, 5)
        cands = [q for q in cands if q != p]
        if not cands:
            continue
        newp = cands[0]
        if _replace_note_pitch(score, ctx, item['track_index'], last, newp, 'vary_repetition', edits,
                               f'vary repeated phrase in {s["name"]} (bar {last["bar"] + 1}): '
                               f'{NOTE_NAMES[p % 12]} → {NOTE_NAMES[newp % 12]} chord tone {ch["name"]}'):
            break
    _sort_all(score)
    return edits


def op_add_passing_tones(score, ctx, limit):
    """Split a long lead note and add a diatonic passing/neighbour tone (adds stepwise motion)."""
    edits = []
    key_pcs = ctx['key']['pcs']
    per_bar = {}
    for ti, ns, sec, tid, inst in _lead_lines(ctx):
        if len(edits) >= limit:
            break
        tr = score['tracks'][ti]
        lo, hi = _pitch_range(inst)
        for i, n in enumerate(ns):
            if len(edits) >= limit - 1:
                break
            if _track_locked(ctx, ti) or _beat_locked(ctx, n['start']):
                continue
            if n['length'] < 1.2:
                continue
            bar = min(max(n['bar'], 0), len(ctx['chords']) - 1)
            if per_bar.get((ti, bar), 0) >= 1:
                continue
            ch = ctx['chords'][bar]
            p = n['pitch']
            nxt = ns[i + 1] if i + 1 < len(ns) else None
            # candidate stepwise neighbour in scale/chord
            cands = []
            for delta in ((2, 1, -1, -2) if (nxt and nxt['pitch'] > p) else (-2, -1, 1, 2)):
                q = p + delta
                if lo <= q <= hi and (q % 12 in key_pcs or q % 12 in ch['pcs']):
                    cands.append(q)
            if not cands:
                continue
            newp = cands[0]
            ev = tr['events'][n['event_index']]
            if isinstance(ev[2], list):
                continue
            cut = min(0.95, max(0.5, round(float(ev[1]) * 0.4, 3)))
            remain = round(float(ev[1]) - cut, 3)
            if remain < 0.45:
                continue
            before = [float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])]
            ev[1] = remain
            new_ev = [round(float(ev[0]) + remain, 3), cut, int(newp), float(ev[3])]
            tr['events'].append(new_ev)
            edits.append(dict(op='add_passing_tones', track_id=_track_tid(score, ti), track_index=ti + 1,
                              instrument=tr['instrument'], event_index=n['event_index'],
                              beat=round(float(ev[0]), 3), length=round(float(ev[1]), 3),
                              before=before,
                              after=[[float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])], new_ev],
                              reason=f'split {before[1]:.2f}-beat note and add passing/neighbour '
                                     f'{NOTE_NAMES[newp % 12]} ({ch["name"]}, bar {bar + 1})'))
            per_bar[(ti, bar)] = per_bar.get((ti, bar), 0) + 1
    _sort_all(score)
    return edits


def op_shape_energy(score, ctx, limit):
    """Shape the section energy arc: climax in the final section, contrast, ending weight."""
    edits = []
    sections = ctx['sections']
    if not sections:
        return edits
    energies = [_section_energy(s, ctx['notes'], score['tracks'], ctx['tm'], len(score['tracks']))['energy']
                for s in sections]
    ns = len(energies)
    e_vals = energies if ns > 1 else energies
    max_e = max(e_vals)
    final_e = e_vals[-1]
    contrast = max(e_vals) - min(e_vals)
    needs = (final_e < max_e - 0.025) or (contrast < 0.17) or (ns >= 3 and int(np.argmax(e_vals)) < ns - 2)
    if not needs:
        return edits
    final_sec = sections[-1]
    lk = _lock_ctx(ctx)
    if lk and final_sec['index'] in lk['sections']:
        return edits                      # locked final section: leave its energy/ending alone
    # 1) boost final-section notes (lead, bass, accent first)
    f_bars = set(range(final_sec['start_bar'], final_sec['end_bar'] + 1))
    lead_idx = {i for i, t in enumerate(score['tracks'])
                if any(role_at(t, (final_sec['start_beat'] + final_sec['end_beat']) / 2.0) in LEAD_ROLES for _ in [0])}
    priority = []
    for ti, tr in enumerate(score['tracks']):
        if tr['instrument'] in PERC or base_role(tr, score) == 'accent':
            pr = 0
        elif ti in lead_idx:
            pr = 0
        elif ti in (i for i, t in enumerate(score['tracks'])
                    if base_role(t, score) in BASS_ROLES or t['instrument'] in BASS_INSTR):
            pr = 1
        elif base_role(tr, score) in ('counter_melody', 'harmony'):
            pr = 2
        else:
            pr = 3
        for ei, e in enumerate(tr['events']):
            if int(math.floor(float(e[0]) / 4.0)) in f_bars:
                priority.append((pr, float(e[0]), ti, ei))
    priority.sort()
    boost = min(1.24, 1.0 + 0.14 + max(0.0, 0.20 - contrast) * 0.8 + max(0.0, max_e - final_e) * 0.6)
    used = 0
    vel_cap = max(2, limit - 2)
    for pr, st, ti, ei in priority:
        if used >= vel_cap:
            break
        if _track_locked(ctx, ti):
            continue
        e = score['tracks'][ti]['events'][ei]
        if _set_event_velocity(score, ti, ei, float(e[3]) * boost, 'shape_energy', edits,
                               f'final section climax: velocity x{boost:.2f} (bar {int(st // 4) + 1})'):
            used += 1
    # 2) ease the quietest non-final section (only when the final section is already
    #    at/near the peak; otherwise easing the peak would flatten the arc)
    if contrast < 0.20 and ns > 1 and final_e >= max_e - 0.03:
        quiet_idx = int(np.argmin(energies[:-1])) if len(energies) > 1 else 0
        qsec = sections[quiet_idx]
        if lk and qsec['index'] in lk['sections']:
            qsec = None
        qlead = set()
        if qsec is not None:
            qlead = {i for i, t in enumerate(score['tracks'])
                     if any(role_at(t, (qsec['start_beat'] + qsec['end_beat']) / 2.0) in LEAD_ROLES for _ in [0])}
        q_used = 0
        for ti, tr in (enumerate(score['tracks']) if qsec is not None else []):
            if _track_locked(ctx, ti):
                continue
            if base_role(tr, score) not in ('bass', 'accent', 'harmony') and ti not in qlead and tr['instrument'] not in PERC:
                continue
            for ei, e in enumerate(list(tr['events'])):
                if len(edits) >= limit or q_used >= max(2, limit // 2):
                    break
                st = float(e[0])
                if qsec['start_bar'] * 4.0 <= st < (qsec['end_bar'] + 1) * 4.0:
                    if _set_event_velocity(score, ti, ei, float(e[3]) * 0.86, 'shape_energy', edits,
                                           f'quiet section {qsec["name"]}: velocity x0.86 (bar {int(st // 4) + 1})'):
                        q_used += 1
    # 3) ensure accent hits at the final-section downbeat and final bar (if an accent track exists)
    accent_idx = [i for i, t in enumerate(score['tracks'])
                  if t['instrument'] in ACCENT_INSTR or base_role(t, score) == 'accent']
    if accent_idx:
        ti = accent_idx[0]
        if _track_locked(ctx, ti):
            accent_idx = []
        tr = score['tracks'][ti] if accent_idx else None
    if accent_idx:
        lo, hi = _pitch_range(tr['instrument'])
        hits = [final_sec['start_beat'], max(final_sec['start_beat'], (final_sec['end_bar']) * 4.0)]
        for st0 in hits:
            if len(edits) >= limit or st0 >= ctx['total'] - 0.2:
                break
            if any(abs(float(e[0]) - st0) <= 0.5 for e in tr['events']):
                continue
            bar = min(int(st0 // 4), len(ctx['chords']) - 1)
            root_pc = _chord_at(ctx, bar, is_bar=True)['root_pc']
            if tr['instrument'] in ('kick', 'snare', 'hat'):
                pitch = {'kick': 36, 'snare': 38, 'hat': 42}[tr['instrument']]
            else:
                pool = _candidate_pitches(lo, hi, {root_pc}, 42, 24) or [max(lo, min(hi, 36))]
                pitch = pool[0]
            new_ev = [round(st0, 3), 0.5, int(pitch), 0.78]
            tr['events'].append(new_ev)
            edits.append(dict(op='shape_energy', track_id=_track_tid(score, ti), track_index=ti + 1,
                              instrument=tr['instrument'], event_index=len(tr['events']) - 1,
                              beat=round(st0, 3), length=0.5, before=None, after=new_ev,
                              reason=f'add accent hit at final-section {"downbeat" if abs(st0 - final_sec["start_beat"]) < 0.01 else "last bar"} for narrative climax'))
    # 4) climax thickening: when the final section is already the peak (or near it), double
    #    a few lead notes an octave above (adds weight/register without changing the tune)
    if final_e >= max_e - 0.06 and len(edits) < limit:
        f_lead = [i for i, t in enumerate(score['tracks'])
                  if any(role_at(t, (final_sec['start_beat'] + final_sec['end_beat']) / 2.0) in LEAD_ROLES for _ in [0])]
        added = 0
        for ti in f_lead:
            if _track_locked(ctx, ti):
                continue
            tr = score['tracks'][ti]
            if tr['instrument'] in PERC:
                continue
            lo, hi = _pitch_range(tr['instrument'])
            for ei, e in enumerate(list(tr['events'])):
                if len(edits) >= limit or added >= 3:
                    break
                if isinstance(e[2], list):
                    continue
                st, ln, p, vel = float(e[0]), float(e[1]), int(e[2]), float(e[3])
                if not (final_sec['start_beat'] - 1e-6 <= st < final_sec['end_beat'] - 1e-6):
                    continue
                q = p + 12
                if q > hi:
                    continue
                if any(abs(float(oe[0]) - st) < ln and int(oe[2]) == q for oe in tr['events'] if not isinstance(oe[2], list)):
                    continue
                new_ev = [round(st, 3), round(ln, 3), int(q), vel]
                tr['events'].append(new_ev)
                edits.append(dict(op='shape_energy', track_id=_track_tid(score, ti), track_index=ti + 1,
                                  instrument=tr['instrument'], event_index=len(tr['events']) - 1,
                                  beat=round(st, 3), length=round(ln, 3), before=None, after=new_ev,
                                  reason='climax thickening: double lead note an octave above in final section'))
                added += 1
    _sort_all(score)
    return edits


OP_FUNCS = dict(strengthen_cadence=op_strengthen_cadence, phrase_cadence=op_phrase_cadence,
                fix_parallels=op_fix_parallels, fix_non_chord_tones=op_fix_non_chord_tones,
                fix_large_leaps=op_fix_large_leaps, recall_motif=op_recall_motif,
                vary_repetition=op_vary_repetition, add_passing_tones=op_add_passing_tones,
                shape_energy=op_shape_energy)


# --------------------------------------------------------------------------- guardrails / diff
def _run_signature(score):
    """Everything that note-level edits must NOT change."""
    meta = {k: v for k, v in score.items() if k != 'tracks'}
    tracks = []
    for t in score.get('tracks', []):
        tracks.append({k: v for k, v in t.items() if k != 'events'})
    return meta, tracks


def _event_valid(tr, e):
    inst = tr['instrument']
    lo, hi = _pitch_range(inst)
    if not (isinstance(e, (list, tuple)) and len(e) == 4):
        return False, 'event shape'
    st, ln, notes, vel = e
    try:
        st, ln, vel = float(st), float(ln), float(vel)
    except Exception:
        return False, 'event types'
    if st < -1e-6 or ln <= 1e-6 or not 0.0 <= vel <= 1.0:
        return False, 'event bounds'
    ps = notes if isinstance(notes, list) else [notes]
    if not ps or any(not isinstance(p, (int, np.integer)) or not 0 <= int(p) <= 127 for p in ps):
        return False, 'pitch bounds'
    if any(not lo <= int(p) <= hi for p in ps):
        return False, 'outside instrument register'
    return True, ''


def _diff_events(orig, cand):
    from collections import Counter
    out = []
    for ti, (a, b) in enumerate(zip(orig.get('tracks', []), cand.get('tracks', []))):
        ea = [json.dumps(e, sort_keys=True) for e in a.get('events', [])]
        eb = [json.dumps(e, sort_keys=True) for e in b.get('events', [])]
        ca, cb = Counter(ea), Counter(eb)
        removed = [json.loads(x) for x in sorted((ca - cb).elements())]
        added = [json.loads(x) for x in sorted((cb - ca).elements())]
        out.append(dict(track_index=ti + 1, track_id=trackmod.track_ids(cand)[ti],
                        instrument=a.get('instrument'),
                        before_count=len(a.get('events', [])), after_count=len(b.get('events', [])),
                        removed=removed, added=added,
                        changed=bool(removed or added)))
    return out


def _chords_preserved(orig, cand):
    """Chord-lock check: per-bar chord root + triad pitch classes must be unchanged."""
    oc = deepcopy(orig)
    trackmod.ensure_track_ids(oc)
    cc = deepcopy(cand)
    trackmod.ensure_track_ids(cc)
    tm = tempo_mod.TempoMap.from_score(oc)
    total = _total_beats(oc)
    bars = max(1, int(math.ceil(total / 4.0)))
    key = _infer_key(oc, _note_list(oc))
    sections = _section_list(oc, tm, total)
    co = _estimate_chords(oc, key, sections, bars, _note_list(oc))
    cc_ch = _estimate_chords(cc, key, sections, bars, _note_list(cc))
    for i, (a, b) in enumerate(zip(co, cc_ch)):
        if a['root_pc'] != b['root_pc'] or a['pcs'] != b['pcs']:
            return False, f'locked chord progression changed at bar {i + 1}: {a["name"]} → {b["name"]}'
    return True, ''


def _validate_candidate(orig, cand, max_edits, edits_used, orig_event_count, locks=None):
    """Check structural guardrails, note ranges/overlaps, coverage, audit and user locks."""
    reasons = []
    ometa, otracks = _run_signature(orig)
    cmeta, ctracks = _run_signature(cand)
    if ometa != cmeta:
        reasons.append('score-level metadata changed')
    if len(otracks) != len(ctracks):
        reasons.append('track count changed')
    for i, (a, b) in enumerate(zip(otracks, ctracks)):
        if a != b:
            reasons.append(f'track {i + 1} attributes changed')
    if not reasons:
        # per-event validation
        for ti, tr in enumerate(cand.get('tracks', [])):
            evs = tr.get('events', [])
            prev_start = -1e9
            for e in evs:
                ok, why = _event_valid(tr, e)
                if not ok:
                    reasons.append(f'track {ti + 1} {tr["instrument"]}: {why}')
                    break
                if float(e[0]) < prev_start - 1e-6:
                    reasons.append(f'track {ti + 1}: events not sorted')
                    break
                prev_start = float(e[0])
            if reasons:
                break
            # overlapping same-pitch notes
            by_pitch = {}
            for e in evs:
                for p in (e[2] if isinstance(e[2], list) else [e[2]]):
                    by_pitch.setdefault(int(p), []).append((float(e[0]), float(e[0]) + float(e[1])))
            for p, spans in by_pitch.items():
                spans.sort()
                for (s0, e0), (s1, e1) in zip(spans, spans[1:]):
                    if s1 < e0 - 1e-6:
                        reasons.append(f'track {ti + 1} {tr["instrument"]}: overlapping pitch {p} at beat {s1}')
                        break
                if reasons:
                    break
            if reasons:
                break
    if not reasons:
        def events_end(sc):
            return max((float(e[0]) + float(e[1]) for t in sc.get('tracks', []) for e in t.get('events', [])),
                       default=0.0)
        orig_end = events_end(orig)
        cand_end = events_end(cand)
        if cand_end < orig_end - 0.05:
            reasons.append(f'duration coverage shortened ({orig_end:.2f} → {cand_end:.2f} beats)')
        if edits_used > max_edits:
            reasons.append(f'edit budget exceeded ({edits_used}/{max_edits})')
        diff = _diff_events(orig, cand)
        changed = sum(len(x['removed']) + len(x['added']) for x in diff)
        # a pitch change = 1 removed + 1 added; a split = 1 modified + 1 added = 3
        if changed > 3 * edits_used + 4:
            reasons.append(f'changed events {changed} inconsistent with edit log {edits_used}')
        if changed > max(6, int(math.ceil(max_edits * 3.0)) + 4):
            reasons.append(f'changed events {changed} exceed budget envelope')
        wo = audit(orig)
        wc = audit(cand)
        if len(wc) > len(wo):
            reasons.append(f'new audit warnings: {wc[len(wo):][:2]}')
    if not reasons and locks:
        try:
            lk = resolve_locks(orig, locks)
        except Exception as e:
            reasons.append(f'lock resolution failed: {e}')
            lk = None
        if lk:
            for ti in lk['tracks']:
                if orig['tracks'][ti].get('events') != cand['tracks'][ti].get('events'):
                    reasons.append(f'locked track {ti + 1} ({trackmod.track_ids(cand)[ti]}) was modified')
            if lk['section_ranges']:
                from collections import Counter

                def sec_events(sc):
                    out = []
                    for t in sc.get('tracks', []):
                        for e in t.get('events', []):
                            st = float(e[0])
                            if any(a - 1e-6 <= st < b - 1e-6 for a, b in lk['section_ranges']):
                                out.append(json.dumps(e, sort_keys=True))
                    return Counter(out)
                if sec_events(orig) != sec_events(cand):
                    reasons.append('locked section content changed')
            if lk['chords']:
                okc, msg = _chords_preserved(orig, cand)
                if not okc:
                    reasons.append(msg)
            if lk['instruments'] is not None:
                ci = [t.get('instrument') for t in cand.get('tracks', [])]
                if ci != lk['instruments']:
                    reasons.append(f'locked instrumentation changed: {ci} != {lk["instruments"]}')
    return (len(reasons) == 0), reasons


def _check_audio_guard(audio_total, baseline_total, prev_total, max_round_drop, max_total_drop):
    """Per-round and cumulative (vs original) audio-drop guard."""
    reasons = []
    drop_round = (prev_total - audio_total) if prev_total is not None else 0.0
    drop_total = baseline_total - audio_total
    if drop_round > max_round_drop + 1e-9:
        reasons.append(f'per-round audio drop {drop_round:.2f} > {max_round_drop:.2f}')
    if drop_total > max_total_drop + 1e-9:
        reasons.append(f'cumulative audio drop {drop_total:.2f} > {max_total_drop:.2f} (vs original)')
    detail = dict(audio_total=round(audio_total, 2), drop_from_prev=round(drop_round, 2),
                  drop_from_baseline=round(drop_total, 2),
                  per_round_limit=max_round_drop, total_limit=max_total_drop)
    return (len(reasons) == 0), reasons, detail


def _copy_audio_artifacts(src, dst):
    """Copy rendered audio artifacts from a verified evaluation folder into the output dir."""
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return []
    copied = []
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        if p.name == 'music.wav' or (p.name.startswith('music.') and p.suffix == '.wav') or p.name == 'mix-report.json':
            shutil.copy2(p, dst / p.name)
            copied.append(p.name)
    return copied


# --------------------------------------------------------------------------- audio guard / report
def _audio_eval(score, folder, engine=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sc = deepcopy(score)
    if engine:
        sc['engine'] = engine
    render(sc, folder / 'music.wav', True, mix_report=folder / 'mix-report.json')
    rep = audio_critic.evaluate(sc, folder)
    return rep


def _fmt_note(e):
    if e is None:
        return '—'
    if isinstance(e, list) and len(e) == 4 and not isinstance(e[0], list):
        return f"@ {float(e[0]):.2f} len {float(e[1]):.2f} p={e[2]} v={float(e[3]):.2f}"
    if isinstance(e, list):
        return ' + '.join(_fmt_note(x) for x in e)
    return str(e)


def _op_plan(analysis):
    op_to_reasons = {}
    for it in analysis['issues']:
        for op in it.get('suggested_ops', []):
            op_to_reasons.setdefault(op, []).append(it['message'])
    plan = []
    for op in OPS:
        if op in op_to_reasons:
            plan.append(dict(op=op, label=OP_LABELS[op], reasons=op_to_reasons[op]))
    return plan


def _write_markdown(out, orig, orig_a, final, final_a, rounds_log, edits, diff, guard, audio, dry_run=False, plan=None):
    names = ['melody', 'harmony', 'thematic', 'narrative', 'craft']
    labels = dict(melody='旋律（25%）', harmony='和声（25%）', thematic='主题发展（20%）',
                  narrative='音乐叙事（20%）', craft='谱面工艺（10%）')
    g = guard or {}
    delivery = g.get('delivery') or {}
    ag = g.get('audio_guard') or {}
    L = ['# P2 Composition Critic — 受控音符级修改报告', '']
    L.append('> 评分为**启发式作曲/乐理指标**（音程、和弦、声部进行、主题轮廓、段落能量等），不是真人审美判断；请结合试听。')
    L.append('> 本工具**只修改音符事件**（音高/时值/力度/少量增删音），不改乐器、轨道、角色、速度图、段落与混音设置；'
             '原谱与原音频不覆盖；每处修改均有 before/after 与理由，受编辑预算与护栏约束。')
    L.append('> 引擎：Engine v2.3（含 Engine v2.2 身份/时长/DC 修正与 P2.1 音频护栏修正）；音频参考评价器：evaluator 2.1+；P2 Composition Critic p2.1。')
    L.append('')
    if dry_run:
        L.append('> 本次为 **plan-only**：仅分析与计划，不修改总谱、不渲染音频。')
        L.append('')
        lk = g.get('locks') if g else None
        if lk:
            L.append(f"- 锁定项：轨道 {lk.get('tracks')}，段落 {lk.get('sections')}，和弦={lk.get('chords')}，乐器={lk.get('instruments')}")
            L.append('')
        L.append('## 计划使用的算子')
        L.append('')
        for p in (plan or []):
            L.append(f"- **{p['label']}** (`{p['op']}`)：{'；'.join(p['reasons'])}")
        L.append('')
    L.append('## 作曲指标对比（修改前 → 修改后）')
    L.append('')
    L.append('| 维度 | 修改前 | 修改后 | 变化 |')
    L.append('|---|---:|---:|---:|')
    for k in names:
        a = orig_a['subscores'][k] if not dry_run else orig_a['subscores'][k]
        b = final_a['subscores'][k] if not dry_run else orig_a['subscores'][k]
        L.append(f"| {labels[k]} | {a:.1f} | {b:.1f} | {b - a:+.1f} |")
    a0 = orig_a['total'] if not dry_run else orig_a['total']
    b0 = final_a['total'] if not dry_run else orig_a['total']
    L.append(f"| **总分** | **{a0:.2f}** | **{b0:.2f}** | **{b0 - a0:+.2f}** |")
    L.append('')
    L.append(f"调性估计：{orig_a['raw']['key']}（corr {orig_a['raw']['key_corr']}）；段落：{' / '.join(orig_a['raw']['sections'])}；"
             f"小节数：{orig_a['raw']['bars']}；音符事件：{orig_a['raw']['craft']['notes']}。")
    L.append('')
    if not dry_run:
        rb, ra = orig_a['raw'], final_a['raw']
        L.append('### 关键原始指标')
        L.append('')
        L.append('| 指标 | 修改前 | 修改后 |')
        L.append('|---|---:|---:|')
        rows = [
            ('主奏级进比例', f"{rb['melody']['stepwise']:.0%}", f"{ra['melody']['stepwise']:.0%}"),
            ('大跳（>7 半音）比例', f"{rb['melody']['large_leap_ratio']:.0%}", f"{ra['melody']['large_leap_ratio']:.0%}"),
            ('强拍和弦音比例', f"{rb['melody']['strong_beat_chord_ratio']:.0%}", f"{ra['melody']['strong_beat_chord_ratio']:.0%}"),
            ('和弦外音解决率', f"{rb['melody']['nct_resolution_ratio']:.0%}", f"{ra['melody']['nct_resolution_ratio']:.0%}"),
            ('乐句终止落音合规', str(rb['melody']['cadence_ok']), str(ra['melody']['cadence_ok'])),
            ('伴奏和弦音吻合度', f"{rb['harmony']['chord_fit']:.0%}", f"{ra['harmony']['chord_fit']:.0%}"),
            ('不协和采样', f"{rb['harmony']['dissonance']:.1%}", f"{ra['harmony']['dissonance']:.1%}"),
            ('平行五/八度（处）', f"{rb['harmony']['parallel_fifths']} / {rb['harmony']['parallel_octaves']}",
             f"{ra['harmony']['parallel_fifths']} / {ra['harmony']['parallel_octaves']}"),
            ('和声终止评分', f"{rb['harmony']['cadence_score']:.0f}", f"{ra['harmony']['cadence_score']:.0f}"),
            ('主题召回相似度', f"{rb['thematic']['recall']:.2f}", f"{ra['thematic']['recall']:.2f}"),
            ('完全重复乐句比例', f"{rb['thematic']['phrase_dup_ratio']:.0%}", f"{ra['thematic']['phrase_dup_ratio']:.0%}"),
            ('完全重复小节比例', f"{rb['thematic']['bar_dup_ratio']:.0%}", f"{ra['thematic']['bar_dup_ratio']:.0%}"),
            ('段落能量对比', f"{rb['narrative']['contrast']:.2f}", f"{ra['narrative']['contrast']:.2f}"),
            ('高潮位置/评分', f"段 {rb['narrative']['climax_index']} / {rb['narrative']['climax_score']:.0f}",
             f"段 {ra['narrative']['climax_index']} / {ra['narrative']['climax_score']:.0f}"),
            ('结尾收束评分', f"{rb['narrative']['resolution_score']:.0f}", f"{ra['narrative']['resolution_score']:.0f}"),
            ('力度层次（velocity spread）', f"{rb['narrative']['velocity_spread']:.2f}", f"{ra['narrative']['velocity_spread']:.2f}"),
            ('音域越界/重叠', f"{rb['craft']['out_of_range']} / {rb['craft']['overlaps']}", f"{ra['craft']['out_of_range']} / {ra['craft']['overlaps']}"),
        ]
        for a, b, c in rows:
            L.append(f'| {a} | {b} | {c} |')
        L.append('')
        if delivery:
            L.append('## 交付与音频护栏')
            L.append('')
            L.append(f"- 交付版本：**{delivery.get('status', '—')}**（交付轮次 {delivery.get('delivered_round', '—')}）")
            if delivery.get('fallback_reason'):
                L.append(f"- 回退/保留原因：{delivery['fallback_reason']}")
            if ag.get('enabled'):
                L.append(f"- 音频护栏：单轮上限 {ag.get('max_round_drop')} 分，累计上限 {ag.get('max_total_drop')} 分（相对原始版本）；"
                         f"baseline {ag.get('baseline_total')} → 交付 {ag.get('final_total')}（累计下降 {ag.get('total_drop')}）")
                for tr in ag.get('trace', []):
                    if tr.get('round', 0) > 0:
                        L.append(f"  - 轮 {tr['round']} 音频 {tr['audio_total']}（较上轮 {tr['drop_from_prev']:+.2f}，较原始 {tr['drop_from_baseline']:+.2f}）")
                for rr in ag.get('rejected_rounds', []):
                    L.append(f"  - **拒绝** 轮 {rr.get('round')}：{rr.get('reason')}")
                for ex in ag.get('exceptions', []):
                    L.append(f"  - **音频评价异常** 轮 {ex.get('round')}：`{ex.get('error')}` → 回退到最后一个通过验证的版本，未接受该轮修改")
                if ag.get('baseline_error'):
                    L.append(f"  - **基线音频评价失败**：`{ag['baseline_error']}` → 未接受任何音符修改，交付原始版本")
            else:
                L.append('- 音频护栏：未启用（`--no-render`）；本次仅做结构/音符护栏，无音频验证。')
            lk = g.get('locks')
            if lk:
                L.append(f"- 用户锁定：轨道 {lk.get('tracks')}、段落 {lk.get('sections')}、和弦={lk.get('chords')}、乐器={lk.get('instruments')}（锁定内容逐项校验未被修改）")
            L.append('')
        if audio and audio.get('before'):
            L.append('### 音频参考（music_critic Engine v2.2，仅作护栏与参考）')
            L.append('')
            L.append(f"- 修改前音频总分：{audio['before']['total']:.2f}；修改后：{audio['after']['total']:.2f}（{audio['after']['total'] - audio['before']['total']:+.2f}）")
            L.append(f"- 音频护栏：{'通过（未超过单轮/累计下降上限）' if audio.get('guard_ok') else '未通过/未运行'}；"
                     f"音频评价不参与音符级接受判定，只用于防止大幅退化；未通过护栏的候选不会成为默认交付版本。")
            L.append('')
        elif audio and audio.get('error'):
            L.append('### 音频参考')
            L.append('')
            L.append(f"- 音频评价失败：`{audio['error']}`；未接受任何音符修改，交付原始版本（未通过护栏的候选不会被交付）。")
            L.append('')
        L.append('### 识别到的作曲问题（修改前）')
        L.append('')
        for it in orig_a['issues']:
            L.append(f"- [{it['severity']}] {it['area']}: {it['message']}（建议：{', '.join(it['suggested_ops']) or '—'}）")
        if final_a['issues']:
            L.append('')
            L.append('### 修改后仍存在的问题')
            L.append('')
            for it in final_a['issues']:
                L.append(f"- [{it['severity']}] {it['area']}: {it['message']}")
        L.append('')
        L.append('## 逐轮记录')
        L.append('')
        for r in rounds_log:
            if r.get('rejected'):
                L.append(f"- Round {r['round']}：**被拒绝**（{r['rejected']}）" +
                         (f"，音频 {r['audio_total']:.2f}" if r.get('audio_total') is not None else ''))
            else:
                L.append(f"- Round {r['round']}：总分 {r['total']:.2f}，接受 {r['edits']} 处修改，算子 {', '.join(r.get('ops', [])) or '—'}"
                         + (f"，音频参考 {r['audio_total']:.2f}" if r.get('audio_total') is not None else ''))
            if r.get('audio_error'):
                L.append(f"  - 异常：`{r['audio_error']}`")
        L.append('')
        L.append('## 受控音符修改清单')
        L.append('')
        L.append('| # | 算子 | 轨道 (track_id) | 拍 | 修改前 | 修改后 | 理由 |')
        L.append('|---:|---|---|---:|---|---|---|')
        max_show = 60
        for idx, e in enumerate(edits[:max_show], 1):
            tid = e.get('track_id')
            trk = f"{e.get('instrument', '?')}[{tid}]"
            L.append(f"| {idx} | {e['op']} | {trk} | {e['beat']:.2f} | {_fmt_note(e['before'])} | {_fmt_note(e['after'])} | {e['reason']} |")
        if len(edits) > max_show:
            L.append(f"| … | | 另有 {len(edits) - max_show} 处修改，见 notes-diff.json | | | | |")
        L.append('')
        L.append('## 护栏校验')
        L.append('')
        L.append(f"- 仅音符事件改动（轨道/乐器/角色/role_map/lead_intent/tempo_map/段落/时长/混音/expression 不变）：{'通过' if g.get('structure_ok') else '未通过'}")
        L.append(f"- 编辑预算：{g.get('edits_used')} / {g.get('max_edits')}（原始事件 {g.get('orig_events')}，上限 {g.get('max_edit_fraction', 0):.0%}）")
        L.append(f"- 音域/重叠/时长覆盖/audit：{'通过' if g.get('events_ok') else '未通过'}；"
                 f"改动事件数（diff）{g.get('changed_events')}；"
                 f"音域越界 {g.get('out_of_range')}，重叠 {g.get('overlaps')}；"
                 f"audit 警告 {len(g.get('audit_warnings', []))} 条")
        lk = g.get('locks')
        if lk:
            L.append(f"- 锁定内容：轨道 {lk.get('tracks')}、段落 {lk.get('sections')}、和弦={lk.get('chords')}、乐器={lk.get('instruments')}（候选校验强制不变）")
        L.append(f"- 音频护栏结论：{'通过（交付版本已通过音频验证）' if g.get('audio_guard_ok') is True else ('未通过/未验证' if g.get('audio_guard_ok') is False else '未启用')}；"
                 f"交付状态：{delivery.get('status', '—')}")
        L.append(f"- 原始总谱/音频未覆盖：输出目录为新目录；原文件保持只读。")
        L.append('')
    L.append('## 说明与局限')
    L.append('')
    L.append('- 权重：旋律 25%、和声 25%、主题发展 20%、音乐叙事 20%、谱面工艺 10%；所有指标为启发性统计，不等于听感或艺术价值。')
    L.append('- 受控编辑预算默认不超过原始事件数的 20%（可调，0 表示零编辑）；单算子有每小节上限；每轮采用贪心 A/B，仅接受总分提高的修改。')
    L.append('- 音频由 music_critic v2.2 评估，仅作护栏（单轮与累计下降上限，防大幅退化）与参考，不参与音符级接受判定；'
             '音符级目标不代表音频分数一定提高；未通过音频护栏的候选不会成为默认交付版本，评价异常时回退到最后一个通过验证的版本。')
    L.append('- 不改变调性/编制/角色/主题身份（原动机轮廓在主题召回/变奏中保留）；不生成新声部轨道；新增音符仅限经过/辅助音、终止低音/和弦音与高潮重音。')
    L.append('- 用户锁定项（旋律轨/段落/和弦/乐器）在算子层跳过并在校验层强制检查；锁定内容不会被自动修改。')
    L.append('- 若用户仅需审阅，使用 `--plan-only`；不要用本工具覆盖历史版本；每次输出新目录并保留 diff。')
    L.append('')
    (out / 'composition-critic-report.md').write_text('\n'.join(L))


# --------------------------------------------------------------------------- main loop
def critique_composition(score, out, rounds=3, max_edit_fraction=0.2, render_audio=True,
                         dry_run=False, engine=None, verbose=False, locks=None,
                         max_round_audio_drop=3.0, max_total_audio_drop=3.0):
    """Controlled note-level composition review and revision (Engine v2.3 / P2.1).

    Guardrails: source untouched; only note events changed; edit budget = strict
    ``floor(max_edit_fraction * events)`` (0 means zero edits; values outside
    [0, 1] raise ValueError); per-round + cumulative audio-drop limits; an audio
    evaluation exception rejects the round and keeps the last verified version;
    the delivered score/audio is always the last version that passed every
    guard (original fallback when none). Locks (tracks/sections/chords/instruments)
    are enforced in operators and in validation.

    Returns a summary dict; writes revised score, diff, analyses, report and
    (optionally) rendered audio into a new ``out`` directory.
    """
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    try:
        mf = float(max_edit_fraction)
    except (TypeError, ValueError):
        raise ValueError('max_edit_fraction must be a number between 0 and 1')
    if not 0.0 <= mf <= 1.0:
        raise ValueError('Edit fraction must be between 0 and 1')
    if float(max_round_audio_drop) < 0 or float(max_total_audio_drop) < 0:
        raise ValueError('audio drop limits must be non-negative')
    rounds = int(max(1, min(6, rounds)))
    prepared = deepcopy(score)
    trackmod.ensure_track_ids(prepared)
    if engine:
        prepared['engine'] = engine
    if 'engine' not in prepared:
        instrs = {t['instrument'] for t in prepared.get('tracks', [])}
        from ensemble import VOICES, DRUMS
        prepared['engine'] = 'auto' if any(n not in (*VOICES, *DRUMS) for n in instrs) else 'synth'
    orig = deepcopy(prepared)
    orig_event_count = sum(len(t.get('events', [])) for t in orig['tracks'])
    # strict budget: floor(), never a hidden minimum of 1; 0 => zero edits allowed
    max_edits = int(math.floor(mf * orig_event_count + 1e-9))
    orig_a = analyze_composition(orig)
    lock_info = resolve_locks(orig, locks)

    if dry_run:
        out.mkdir(parents=True)
        plan = _op_plan(orig_a)
        full = dict(version=COMPOSITION_VERSION, engine_version=ENGINE_VERSION, dry_run=True,
                    original_only=True, before=orig_a, plan=plan, issues=orig_a['issues'],
                    locks=lock_info,
                    guardrails=dict(planned_budget=max_edits, max_edit_fraction=mf,
                                    orig_events=orig_event_count, notes=orig_a['raw']['craft']['notes'],
                                    locks=lock_info),
                    note='plan-only: no score files were modified or rendered')
        (out / 'composition-analysis.json').write_text(json.dumps(full, indent=2, ensure_ascii=False))
        (out / 'plan.json').write_text(json.dumps(plan, indent=2, ensure_ascii=False))
        _write_markdown(out, orig, orig_a, orig, orig_a, [], [], [], {'locks': lock_info}, None,
                        dry_run=True, plan=plan)
        return dict(out=str(out), dry_run=True, total=orig_a['total'], subscores=orig_a['subscores'],
                    plan=plan, edits=0, locks=lock_info, report=str(out / 'composition-critic-report.md'))

    out.mkdir(parents=True)
    (out / 'rounds').mkdir()
    current = deepcopy(orig)
    cur_a = orig_a
    all_edits = []
    rounds_log = []
    audio_before = audio_after = None
    audio_guard_ok = None
    audio_trace = []
    rejected_rounds = []
    exceptions = []
    baseline_error = None
    baseline_ok = False
    verified = None
    prev_audio = None
    delivery = dict(status='original', delivered_round=0, fallback_reason=None,
                    audio_guard_enabled=bool(render_audio))
    audio_guard_detail = dict(enabled=bool(render_audio), max_round_drop=float(max_round_audio_drop),
                              max_total_drop=float(max_total_audio_drop), baseline_total=None,
                              final_total=None, total_drop=None, delivered_round=None, ok=None,
                              trace=[], rejected_rounds=[], exceptions=[], fallback_reason=None,
                              baseline_error=None)
    work = Path(tempfile.mkdtemp(prefix='comp-critic-'))
    try:
        if render_audio:
            try:
                audio_before = _audio_eval(orig, work / 'audio-before', engine)
                baseline_ok = True
                prev_audio = audio_before['total']
                audio_guard_detail['baseline_total'] = audio_before['total']
                verified = dict(score=deepcopy(orig), audio=audio_before, folder=work / 'audio-before',
                                round=0, edits_len=0)
                audio_trace.append(dict(round=0, total=audio_before['total'], drop_from_prev=0.0,
                                        drop_from_baseline=0.0, accepted=True))
            except Exception as e:
                baseline_error = f'{type(e).__name__}: {e}'
                baseline_ok = False
                audio_guard_detail['baseline_error'] = baseline_error
                audio_guard_detail['ok'] = False
                delivery = dict(status='original-fallback', delivered_round=0,
                                fallback_reason=f'baseline audio evaluation failed: {baseline_error}',
                                audio_guard_enabled=True)
                audio_guard_ok = False
        if not (render_audio and not baseline_ok):
            for r in range(1, rounds + 1):
                round_start = deepcopy(current)
                round_analysis = cur_a
                round_edits = []
                round_ops = []
                round_start_len = len(all_edits)
                ctx = _context(current, lock_info)
                for opname in OPS:
                    remaining = max_edits - len(all_edits)
                    if remaining <= 0:
                        break
                    if opname == 'strengthen_cadence':
                        # cadence work needs the full final bar + approach bass + an intermediate bar
                        op_limit = min(remaining, 12)
                    else:
                        op_limit = min(remaining, max(2, min(10, int(round(0.035 * orig_event_count)) + 1)))
                    cand = deepcopy(current)
                    try:
                        edits = OP_FUNCS[opname](cand, ctx, op_limit)
                    except Exception:
                        edits = []
                    if not edits:
                        continue
                    _sort_all(cand)
                    ok, reasons = _validate_candidate(orig, cand, max_edits, len(all_edits) + len(edits),
                                                      orig_event_count, locks=lock_info)
                    if not ok:
                        if verbose:
                            print(f'  reject {opname}: {reasons[:2]}')
                        continue
                    na = analyze_composition(cand)
                    if na['total'] >= cur_a['total'] + 0.05:
                        for e in edits:
                            e['round'] = r
                        current = cand
                        cur_a = na
                        all_edits.extend(edits)
                        round_edits.extend(edits)
                        round_ops.append(opname)
                        ctx = _context(current, lock_info)
                        if verbose:
                            print(f'  round {r} accept {opname}: +{len(edits)} edits → {cur_a["total"]:.2f}')
                if not round_edits:
                    break
                audio_round = None
                audio_error = None
                detail = None
                if render_audio:
                    try:
                        audio_round = _audio_eval(current, work / f'audio-round{r}', engine)
                    except Exception as e:
                        audio_error = f'{type(e).__name__}: {e}'
                    if audio_error is not None:
                        # audio evaluation failed: reject the whole round, keep last verified version
                        current = round_start
                        cur_a = round_analysis
                        all_edits = all_edits[:round_start_len]
                        exceptions.append(dict(round=r, error=audio_error))
                        rejected_rounds.append(dict(round=r, reason=f'audio evaluation failed: {audio_error}'))
                        rounds_log.append(dict(round=r, kept=False,
                                               rejected=f'audio evaluation failed: {audio_error}',
                                               total=cur_a['total'], subscores=cur_a['subscores'],
                                               edits=0, ops=[], audio_total=None, audio_error=audio_error,
                                               audio_drop_from_prev=None, audio_drop_from_baseline=None))
                        if verbose:
                            print(f'round {r}: rejected — audio evaluation failed: {audio_error}')
                        break
                    ok_a, a_reasons, detail = _check_audio_guard(
                        audio_round['total'], audio_before['total'], prev_audio,
                        float(max_round_audio_drop), float(max_total_audio_drop))
                    if not ok_a:
                        # single-round or cumulative audio drop exceeded: reject round, keep last verified
                        current = round_start
                        cur_a = round_analysis
                        all_edits = all_edits[:round_start_len]
                        reason = 'audio guard: ' + '; '.join(a_reasons)
                        rejected_rounds.append(dict(round=r, reason=reason, **detail))
                        rounds_log.append(dict(round=r, kept=False, rejected=reason,
                                               total=cur_a['total'], subscores=cur_a['subscores'],
                                               edits=0, ops=[], audio_total=audio_round['total'],
                                               audio_drop_from_prev=detail['drop_from_prev'],
                                               audio_drop_from_baseline=detail['drop_from_baseline']))
                        if verbose:
                            print(f'round {r}: rejected — {reason}')
                        break
                    prev_audio = audio_round['total']
                    verified = dict(score=deepcopy(current), audio=audio_round,
                                    folder=work / f'audio-round{r}', round=r, edits_len=len(all_edits))
                    audio_trace.append(dict(round=r, accepted=True, **detail))
                rounds_log.append(dict(round=r, kept=True, total=cur_a['total'], subscores=cur_a['subscores'],
                                       edits=len(round_edits), ops=round_ops, issues=cur_a['issues'],
                                       audio_total=(audio_round['total'] if audio_round is not None else None),
                                       audio_drop_from_prev=(detail['drop_from_prev'] if detail else None),
                                       audio_drop_from_baseline=(detail['drop_from_baseline'] if detail else None)))
                if verbose:
                    print(f'round {r}: composition {cur_a["total"]:.2f} edits {len(round_edits)} '
                          f'ops {round_ops} audio {audio_round["total"] if audio_round is not None else "—"}')
                if cur_a['total'] >= 99.5:
                    break
        # ---------------- delivery decision: only verified/guard-passing versions may be delivered
        audio_guard_detail['trace'] = audio_trace
        audio_guard_detail['rejected_rounds'] = rejected_rounds
        audio_guard_detail['exceptions'] = exceptions
        if render_audio:
            if not baseline_ok:
                current = deepcopy(orig)
                cur_a = orig_a
                all_edits = []
                audio_after = None
                audio_guard_ok = False
                delivery = dict(status='original-fallback', delivered_round=0,
                                fallback_reason=f'baseline audio evaluation failed: {baseline_error}',
                                audio_guard_enabled=True)
                audio_guard_detail['ok'] = False
                audio_guard_detail['fallback'] = True
                if (work / 'audio-before').exists():
                    _copy_audio_artifacts(work / 'audio-before', out)
            else:
                deliver_score = verified['score']
                deliver_audio = verified['audio']
                deliver_round = verified['round']
                deliver_edits = all_edits[:verified['edits_len']]
                current = deepcopy(deliver_score)
                cur_a = analyze_composition(current)
                all_edits = deliver_edits
                audio_after = deliver_audio
                audio_guard_ok = True
                audio_guard_detail['final_total'] = deliver_audio['total']
                audio_guard_detail['total_drop'] = round(audio_before['total'] - deliver_audio['total'], 2)
                audio_guard_detail['delivered_round'] = deliver_round
                audio_guard_detail['ok'] = True
                if deliver_round == 0:
                    if rejected_rounds or exceptions:
                        rr = rejected_rounds[0] if rejected_rounds else exceptions[0]
                        frm = f'round {rr["round"]}: {rr.get("reason") or ("audio evaluation failed: " + rr.get("error", ""))}'
                        delivery = dict(status='original-fallback', delivered_round=0,
                                        fallback_reason=frm, audio_guard_enabled=True)
                    else:
                        delivery = dict(status='original', delivered_round=0, fallback_reason=None,
                                        audio_guard_enabled=True)
                else:
                    frm = None
                    if rejected_rounds or exceptions:
                        rr = rejected_rounds[0] if rejected_rounds else exceptions[0]
                        frm = f'kept last audio-verified round {deliver_round}; rejected round {rr["round"]}: ' + \
                              (rr.get('reason') or ('audio evaluation failed: ' + rr.get('error', '')))
                    delivery = dict(status='revised', delivered_round=deliver_round,
                                    fallback_reason=frm, audio_guard_enabled=True)
                if rejected_rounds or exceptions:
                    audio_guard_detail['fallback_reason'] = delivery['fallback_reason']
                audio_guard_detail['fallback'] = delivery['status'] == 'original-fallback'
                copied = _copy_audio_artifacts(verified['folder'], out)
                if not copied:
                    audio_guard_detail['artifact_warning'] = 'no audio artifacts found in the verified folder'
        else:
            accepted = [x for x in rounds_log if x.get('kept')]
            delivery = dict(status=('revised-composition-only' if all_edits else 'original'),
                            delivered_round=len(accepted), fallback_reason=None,
                            audio_guard_enabled=False)
            audio_guard_detail['ok'] = None
            audio_guard_ok = None
        # ---------------- final validation on the delivered version
        _sort_all(current)
        ok, reasons = _validate_candidate(orig, current, max_edits, len(all_edits), orig_event_count,
                                          locks=lock_info)
        diff = _diff_events(orig, current)
        warnings = audit(current)
        changed_events = sum(len(x['removed']) + len(x['added']) for x in diff)
        structure_ok = (not reasons)
        events_ok = not any('outside' in x or 'overlap' in x or 'coverage' in x or 'audit' in x or 'sorted' in x
                            for x in reasons)
        guard = dict(structure_ok=structure_ok, events_ok=events_ok, notes_only=True,
                     edits_used=len(all_edits), max_edits=max_edits,
                     max_edit_fraction=mf, orig_events=orig_event_count,
                     changed_events=changed_events, audit_warnings=warnings,
                     out_of_range=cur_a['raw']['craft']['out_of_range'],
                     overlaps=cur_a['raw']['craft']['overlaps'],
                     audio_guard_ok=audio_guard_ok,
                     audio_guard=audio_guard_detail,
                     delivery=delivery,
                     locks=lock_info,
                     reasons=reasons,
                     ok=bool(structure_ok and events_ok and audio_guard_ok is not False and not reasons))
        audio_summary = None
        if render_audio:
            if audio_before is not None and audio_after is not None:
                audio_summary = dict(
                    before=dict(total=audio_before['total'], subscores=audio_before['subscores']),
                    after=dict(total=audio_after['total'], subscores=audio_after['subscores']),
                    guard_ok=audio_guard_ok, guard=audio_guard_detail,
                    delivered_round=delivery['delivered_round'],
                    note='audio reference/guard only (music_critic Engine v2.2); per-round + cumulative limits; '
                         'only audio-verified versions may be delivered')
            else:
                audio_summary = dict(before=None, after=None, guard_ok=False, guard=audio_guard_detail,
                                     error=baseline_error,
                                     note='baseline audio evaluation failed; no edits delivered; original preserved')
        # ---------------- write outputs
        (out / 'input-score.json').write_text(json.dumps(orig, indent=2, ensure_ascii=False))
        (out / 'score.json').write_text(json.dumps(current, indent=2, ensure_ascii=False))
        summary = dict(
            version=COMPOSITION_VERSION, engine_version=ENGINE_VERSION,
            release='2.3',
            before=dict(total=orig_a['total'], subscores=orig_a['subscores'], issues=orig_a['issues']),
            after=dict(total=cur_a['total'], subscores=cur_a['subscores'], issues=cur_a['issues']),
            improvement=round(cur_a['total'] - orig_a['total'], 2),
            rounds=rounds_log, edits=all_edits, guardrails=guard, locks=lock_info,
            delivery=delivery, delivery_status=delivery['status'],
            audio_guard_ok=audio_guard_ok, audio_guard=audio_guard_detail,
            ok=guard['ok'],
            audio=audio_summary,
            note='heuristic composition indicators; controlled note-level edits only; guardrails enforced; '
                 'not a human aesthetic judgement')
        (out / 'composition-analysis.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        nd = dict(summary=dict(edits=len(all_edits), changed_events=changed_events,
                               delivery=delivery,
                               per_track=[dict(track_index=x['track_index'], track_id=x['track_id'],
                                               instrument=x['instrument'], before=x['before_count'],
                                               after=x['after_count'], removed=len(x['removed']),
                                               added=len(x['added']), changed=x['changed'])
                                          for x in diff]),
                  edits=all_edits, per_track=diff)
        (out / 'notes-diff.json').write_text(json.dumps(nd, indent=2, ensure_ascii=False))
        (out / 'rounds').mkdir(exist_ok=True)
        for rl in rounds_log:
            (out / 'rounds' / f"round-{rl['round']}.json").write_text(json.dumps(rl, indent=2, ensure_ascii=False))
        if render_audio:
            ae = dict(before=audio_before, after=audio_after, guard_ok=audio_guard_ok,
                      guard=audio_guard_detail, delivery=delivery,
                      note='music_critic Engine v2.2 heuristic audio metrics; per-round + cumulative guard; '
                           'reference only; only guard-passing versions are delivered')
            if baseline_error:
                ae['error'] = baseline_error
            (out / 'audio-evaluation.json').write_text(json.dumps(ae, indent=2, ensure_ascii=False))
        _write_markdown(out, orig, orig_a, current, cur_a, rounds_log, all_edits, diff, guard,
                        audio_summary)
        return dict(out=str(out), total=cur_a['total'], before_total=orig_a['total'],
                    improvement=round(cur_a['total'] - orig_a['total'], 2),
                    subscores_before=orig_a['subscores'], subscores_after=cur_a['subscores'],
                    edits=len(all_edits), edits_log=all_edits, rounds=rounds_log,
                    guardrails=guard, audio=audio_summary,
                    delivery=delivery, delivery_status=delivery['status'],
                    audio_guard_ok=audio_guard_ok, audio_guard=audio_guard_detail,
                    locks=lock_info, ok=guard['ok'],
                    score=str(out / 'score.json'), report=str(out / 'composition-critic-report.md'),
                    diff=str(out / 'notes-diff.json'), analysis=str(out / 'composition-analysis.json'))
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('score', nargs='?', type=Path, help='original score JSON (never overwritten)')
    ap.add_argument('output', type=Path, help='new output directory')
    ap.add_argument('--rounds', type=int, default=3, help='greedy A/B rounds (1..6)')
    ap.add_argument('--max-edit-fraction', type=float, default=0.2,
                    help='max changed events as a fraction of original events, 0..1 (default 0.2; 0 = no edits)')
    ap.add_argument('--no-render', action='store_true', help='composition-only (no audio render/guard)')
    ap.add_argument('--plan-only', action='store_true', help='analyse and propose a plan; no edits, no render')
    ap.add_argument('--engine', choices=['auto', 'gm', 'vsco', 'vpo', 'synth'])
    ap.add_argument('--max-audio-drop-per-round', type=float, default=3.0,
                    help='max audio-score drop from the previous verified round (default 3.0)')
    ap.add_argument('--max-audio-drop-total', type=float, default=3.0,
                    help='max cumulative audio-score drop vs the original (default 3.0)')
    ap.add_argument('--lock-melody', nargs='+', default=None,
                    help='lock these melody tracks (track_id or 1-based index): no note edits')
    ap.add_argument('--lock-chords', action='store_true',
                    help='lock the per-bar chord progression (root + triad)')
    ap.add_argument('--lock-sections', nargs='+', default=None,
                    help='lock these sections (name or 1-based index): no note edits inside')
    ap.add_argument('--lock-instruments', nargs='*', default=None,
                    help='lock instrumentation (no values = lock the current instruments)')
    ap.add_argument('--brief', help='compose a new original score from this brief first')
    ap.add_argument('--seed', type=int, default=1966)
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--bpm', type=int)
    ap.add_argument('--moods', nargs='+')
    ap.add_argument('--instruments', nargs='+')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    if a.brief:
        from compose import compose
        sc = compose(a.brief, a.seed, seconds=a.seconds, bpm=a.bpm, moods=a.moods or None,
                     instruments=a.instruments or None, concert=True)
        eng = a.engine or ('auto' if any(t['instrument'] not in ('piano', 'guitar', 'bass', 'flute', 'strings', 'organ', 'bell', 'kick', 'snare', 'hat') for t in sc['tracks']) else 'synth')
    else:
        if not a.score:
            ap.error('score.json or --brief is required')
        sc = json.loads(a.score.read_text())
        eng = a.engine
    locks = dict(tracks=a.lock_melody or [], sections=a.lock_sections or [],
                 chords=bool(a.lock_chords), instruments=a.lock_instruments)
    rep = critique_composition(sc, a.output, rounds=a.rounds, max_edit_fraction=a.max_edit_fraction,
                               render_audio=not a.no_render, dry_run=a.plan_only,
                               engine=eng, verbose=a.verbose, locks=locks,
                               max_round_audio_drop=a.max_audio_drop_per_round,
                               max_total_audio_drop=a.max_audio_drop_total)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('edits_log',)}, indent=2, ensure_ascii=False))
    sys.exit(0 if rep.get('ok', True) else 2)
