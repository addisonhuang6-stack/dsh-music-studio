"""Render and measure an instrumental score, rebalance by role, verify the revision.

Legacy scores (scalar bpm; roles lead/support/pulse/bass/accent; no tempo_map,
role_map, mix or acoustics) follow the original two-pass behaviour and output
format.  Scores using the new engine features additionally get:

* tempo-aware section boundaries and measurements;
* dynamic roles (main_lead / counter_melody / harmony / rhythm / background /
  bass / accent) and per-section role switching (``role_map``);
* automatic per-section role automation written into ``expression``;
* main-melody competition detection (unison / counterpoint / call-response are
  recognised as intentional);
* optional mix / acoustic summaries in the review.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import json
import math
import tempfile
import wave

import numpy as np

from ensemble import render, RATE, uses_modern
import tempo as tempo_mod
import tracks as trackmod

# Conservative sounding ranges for this arranger. Warnings, not physical limits.
RANGES = dict(violin=(55,100), viola=(48,86), cello=(36,79), contrabass=(28,67),
              horn=(34,77), trumpet=(54,86), trombone=(40,72), tuba=(28,65),
              flute=(60,96), piccolo=(74,108), oboe=(58,91), bassoon=(34,75),
              clarinet=(50,92), timpani=(36,57), harp=(24,103), piano=(21,108))

LEGACY_ROLES = ('lead', 'support', 'pulse', 'bass', 'accent')
NEW_ROLES = ('main_lead', 'counter_melody', 'harmony', 'rhythm', 'background', 'bass', 'accent')
ALL_ROLES = tuple(dict.fromkeys(LEGACY_ROLES + NEW_ROLES))
LEGACY_OFFSETS = dict(lead=2, support=-3, pulse=-2, bass=-1, accent=-4)
# Relative levels from the dynamic orchestration table, in dB below main_lead.
ROLE_RELATIVE_DB = dict(main_lead=0.0, counter_melody=-4.0, harmony=-6.0, rhythm=-7.0,
                        background=-10.0, bass=-5.0, accent=-4.0)
LEAD_ROLES = ('main_lead', 'lead')
INTENTS = ('solo', 'unison', 'counterpoint', 'call_response', 'allowed')


# --------------------------------------------------------------------------- helpers
NEW_ONLY = ('main_lead', 'counter_melody', 'harmony', 'rhythm', 'background')


def dynamic_roles(score):
    """True if the score uses the new role vocabulary or role maps.

    ``bass`` and ``accent`` are shared with the legacy vocabulary, so they do
    not by themselves switch a score to the dynamic role table.
    """
    for tr in score.get('tracks', []):
        if tr.get('role') in NEW_ONLY or tr.get('role_map'):
            return True
    return bool(score.get('dynamic_roles'))


def role_offsets(score):
    """Target offsets relative to the mix median (legacy or dynamic roles)."""
    if not dynamic_roles(score):
        raw = score.get('role_offsets_db')
        if isinstance(raw, dict):
            out = dict(LEGACY_OFFSETS)
            out.update({k: float(v) for k, v in raw.items() if k in ALL_ROLES})
            return out
        return dict(LEGACY_OFFSETS)
    rel = dict(ROLE_RELATIVE_DB)
    mix_cfg = score.get('mix') if isinstance(score.get('mix'), dict) else {}
    override = mix_cfg.get('role_relative_db') or score.get('role_relative_db')
    if isinstance(override, dict):
        for k, v in override.items():
            if k in rel:
                rel[k] = float(v)
    accent_rel = mix_cfg.get('accent_db', score.get('accent_db', rel.get('accent', -4.0)))
    rel['accent'] = float(accent_rel)
    return {role: 2.0 + rel[role] for role in NEW_ROLES}


def normalize_role_map(track):
    """Validate/normalise a track role_map.  Accepts start/end or start_beat/end_beat."""
    raw = track.get('role_map')
    if not raw:
        return None
    out = []
    for item in raw:
        start = item.get('start_beat', item.get('start'))
        end = item.get('end_beat', item.get('end'))
        role = item.get('role')
        if start is None or end is None or role is None:
            raise ValueError('role_map entries need start/end (beats) and role')
        if role not in ALL_ROLES:
            raise ValueError(f'Unknown role {role!r}')
        start, end = float(start), float(end)
        if end <= start:
            raise ValueError('role_map entries need end > start')
        out.append(dict(start_beat=start, end_beat=end, role=role))
    out.sort(key=lambda x: x['start_beat'])
    return out


def role_spans(track, end_beat=None):
    """List of (start, end, role) for a track; static role becomes one span."""
    rmap = normalize_role_map(track)
    if rmap:
        return [(r['start_beat'], r['end_beat'], r['role']) for r in rmap]
    role = track.get('role') or 'support'
    end = float(end_beat) if end_beat is not None else 1e9
    return [(0.0, end, role)]


def role_at(track, beat, end_beat=None):
    for start, end, role in role_spans(track, end_beat):
        if start <= beat < end:
            return role
    spans = role_spans(track, end_beat)
    if spans and beat >= spans[-1][1] - 1e-9:
        return spans[-1][2]
    return (track.get('role') or 'support')


def base_role(track, score):
    """Most prominent (highest-offset) role a track takes."""
    offsets = role_offsets(score)
    spans = role_spans(track, _score_end(score))
    roles = [r for _, _, r in spans] or [track.get('role') or 'support']
    return max(roles, key=lambda r: offsets.get(r, -99))


def _score_end(score):
    end = 0.0
    for tr in score.get('tracks', []):
        for e in tr.get('events', []):
            end = max(end, float(e[0]) + float(e[1]))
        if tr.get('role_map'):
            for r in tr['role_map']:
                end = max(end, float(r.get('end_beat', r.get('end', 0))))
    return end


def track_events_in(track, t0, t1):
    """Events (start, length, notes, vel) overlapping [t0, t1)."""
    out = []
    for e in track.get('events', []):
        s, l = float(e[0]), float(e[1])
        if s < t1 - 1e-9 and s + l > t0 + 1e-9:
            out.append((s, l, e[2], e[3]))
    return out


def lead_conflicts(score):
    """Detect main-melody competition, while allowing intentional overlaps.

    Overlapping main_lead/lead tracks are classified from the notes themselves
    (same pitches -> unison, interleaved onsets -> call-response, different
    pitches together -> counterpoint).  An overlap is accepted only when the
    tracks declare ``lead_intent`` (unison / counterpoint / call_response /
    allowed) or the score sets ``allow_lead_overlap``; otherwise it is reported
    as competition.
    """
    end = _score_end(score)
    tids = trackmod.track_ids(score)
    names = [t.get('instrument') for t in score.get('tracks', [])]
    lead_labels = [f"{n}[{tid}]" for n, tid in zip(names, tids)]
    leads = []
    for i, tr in enumerate(score.get('tracks', [])):
        spans = [(s, e, r) for s, e, r in role_spans(tr, end) if r in LEAD_ROLES]
        if spans:
            leads.append((i, tr, spans))
    conflicts, allowed = [], []
    for a in range(len(leads)):
        for b in range(a + 1, len(leads)):
            ia, ta, sa = leads[a]
            ib, tb, sb = leads[b]
            for (a0, a1, _ra) in sa:
                for (b0, b1, _rb) in sb:
                    ov0, ov1 = max(a0, b0), min(a1, b1)
                    if ov1 - ov0 < 0.5:
                        continue
                    ea = track_events_in(ta, ov0, ov1)
                    eb = track_events_in(tb, ov0, ov1)
                    if not ea or not eb:
                        continue
                    # pitch-class overlap and onset interleaving
                    pcs_a = {n % 12 for e in ea for n in (e[2] if isinstance(e[2], list) else [e[2]])}
                    pcs_b = {n % 12 for e in eb for n in (e[2] if isinstance(e[2], list) else [e[2]])}
                    common = pcs_a & pcs_b
                    pitch_match = len(common) / max(1, min(len(pcs_a), len(pcs_b)))
                    onsets_a = sorted(e[0] for e in ea)
                    onsets_b = sorted(e[0] for e in eb)
                    near = sum(1 for x in onsets_a if any(abs(x - y) <= 0.25 for y in onsets_b))
                    alternation = 1.0 - near / max(1, len(onsets_a))
                    intents = {str(x).lower() for x in (ta.get('lead_intent'), tb.get('lead_intent')) if x}
                    declared = None
                    for cand in ('unison', 'counterpoint', 'call_response'):
                        if cand in intents or ('allowed' in intents):
                            declared = cand if cand in intents else 'allowed'
                            break
                    if score.get('allow_lead_overlap'):
                        declared = declared or 'allowed'
                    if pitch_match >= 0.6:
                        inferred = 'unison'
                    elif alternation >= 0.7:
                        inferred = 'call_response'
                    elif pitch_match <= 0.3 and alternation < 0.7:
                        inferred = 'counterpoint'
                    else:
                        inferred = 'competition'
                    entry = dict(tracks=[ta['instrument'], tb['instrument']],
                                 track_ids=[tids[ia], tids[ib]],
                                 track_index=[ia + 1, ib + 1],
                                 labels=[lead_labels[ia], lead_labels[ib]],
                                 start_beat=round(ov0, 2), end_beat=round(ov1, 2),
                                 overlap_beats=round(ov1 - ov0, 2), pitch_match=round(pitch_match, 2),
                                 alternation=round(alternation, 2), inferred=inferred)
                    entry['inferred'] = inferred
                    if declared is not None:
                        entry['type'] = declared if declared != 'allowed' else inferred
                        entry['declared'] = True
                        allowed.append(entry)
                    else:
                        entry['declared'] = False
                        conflicts.append(entry)
    msg = [f"main melody competition: {c['labels'][0]} & {c['labels'][1]} (tracks "
           f"#{c['track_index'][0]}, #{c['track_index'][1]}) overlap "
           f"{c['overlap_beats']} beats (undeclared; inferred {c['inferred']}; "
           f"declare lead_intent or allow_lead_overlap)" for c in conflicts]
    return dict(conflicts=conflicts, allowed=allowed, messages=msg)


# --------------------------------------------------------------------------- audit / measure
def audit(score):
    warnings = []
    tids = trackmod.track_ids(score)
    for i, tr in enumerate(score.get('tracks', []), 1):
        name = tr['instrument']
        label = f"{name}[{tids[i - 1]}]"
        low, high = RANGES.get(name, (0, 127))
        outside = set()
        overlaps = 0
        last = {}
        for start, duration, chord, _ in sorted(tr['events'], key=lambda e: e[0]):
            for key in chord if isinstance(chord, list) else [chord]:
                if not low <= key <= high:
                    outside.add(key)
                if last.get(key, 0) > start + 1e-6:
                    overlaps += 1
                last[key] = start + duration
        if outside:
            warnings.append(f'{i} {label}: check register {sorted(outside)}')
        if overlaps:
            warnings.append(f'{i} {label}: {overlaps} overlapping repeated notes')
        role = tr.get('role')
        if role is not None and role not in ALL_ROLES:
            warnings.append(f"{i} {label}: unknown role {role!r}")
        if tr.get('role_map'):
            try:
                rmap = normalize_role_map(tr)
                for a, b in zip(rmap, rmap[1:]):
                    if b['start_beat'] < a['end_beat'] - 1e-9:
                        warnings.append(f'{i} {label}: role_map segments overlap')
                        break
                for r in rmap:
                    if r['role'] not in ALL_ROLES:
                        warnings.append(f"{i} {label}: unknown role_map role {r['role']!r}")
            except Exception as exc:  # noqa: BLE001 - report as warning
                warnings.append(f'{i} {label}: bad role_map ({exc})')
    try:
        if any(k in score for k in ('tempo_map', 'holds')):
            import tempo as tempo_mod
            tm = tempo_mod.TempoMap.from_score(score)
            if not tm.is_constant:
                pass
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'tempo_map: {exc}')
    try:
        from acoustics import config_from_score
        config_from_score(score)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f'acoustics: {exc}')
    # Lead-competition checks are opt-in for modern scores; legacy scores keep
    # their original audit output (and therefore byte-identical reviews).
    if (dynamic_roles(score) or score.get('detect_lead_conflicts')
            or any(t.get('lead_intent') for t in score.get('tracks', []))
            or 'allow_lead_overlap' in score):
        conflicts = lead_conflicts(score)
        warnings.extend(conflicts['messages'])
    return warnings


def db(power):
    return round(10 * math.log10(max(1e-12, power)), 2)


def measure(path, sections=()):
    with wave.open(str(path), 'rb') as w:
        if (w.getnchannels(), w.getframerate(), w.getsampwidth()) != (2, RATE, 2):
            raise ValueError('Expected stereo 44.1 kHz PCM16')
        frames = w.getnframes()
        starts = [round(s['start_s'] * RATE) for s in sections] or [0]
        bounds = starts + [frames]
        power = []
        peak = 0
        windows = []
        for start, end in zip(bounds, bounds[1:]):
            if not 0 <= start < end <= frames:
                raise ValueError('Invalid section boundaries')
            w.setpos(start)
            energy = 0
            for pos in range(start, end, RATE // 5):
                data = np.frombuffer(w.readframes(min(end - pos, RATE // 5)), '<i2').astype(float) / 32768
                peak = max(peak, float(abs(data).max()))
                windows.append(float(np.mean(data ** 2)))
                energy += windows[-1] * len(data)
            power.append(db(energy / (2 * (end - start))))
    if peak <= 1e-5 or peak >= .9999:
        raise ValueError(f'Silence or clipping: {path.name}')
    return dict(seconds=frames / RATE, peak=round(peak, 5), sections_dbfs=power,
                active_dbfs=db(np.mean([x for x in windows if x > max(windows) * .001])))


def readings(folder, score):
    mix = measure(folder / 'music.wav', score.get('sections', []))
    if 'duration_s' in score and round(mix['seconds'] * RATE) != round(score['duration_s'] * RATE):
        dr = tempo_mod.duration_report(score, actual_s=mix['seconds'])
        raise ValueError('Incorrect output duration: '
                         f"target {dr['target_s']}s, tempo-map {dr['tempo_s']}s, "
                         f"WAV {dr['actual_s']}s, deviations {dr['deviations_ms']}")
    parts = []
    for i, tr in enumerate(score['tracks'], 1):
        name = tr['instrument']
        path = folder / f'music.{i}-{name}.wav'
        if tr.get('gain', .7) == 0:
            parts.append(None)
            continue
        part = measure(path)
        if part['seconds'] != mix['seconds']:
            raise ValueError(f'Misaligned stem {i}')
        parts.append(part['active_dbfs'])
    return dict(mix=mix, tracks_dbfs=parts)


def _slice_active_db(path, t0, t1):
    """Active-window RMS (dBFS) of a stem between two times."""
    with wave.open(str(path), 'rb') as w:
        sr = w.getframerate()
        a = max(0, int(round(t0 * sr)))
        b = min(w.getnframes(), int(round(t1 * sr)))
        w.setpos(a)
        data = np.frombuffer(w.readframes(b - a), '<i2').astype(float) / 32768
    if len(data) == 0:
        return -120.0
    m = data.reshape(-1, 2).mean(axis=1)
    hop = RATE // 5
    wins = [float(np.mean(m[i:i + hop] ** 2)) for i in range(0, len(m), hop) if len(m[i:i + hop]) > 0]
    if not wins or max(wins) <= 1e-12:
        return -120.0
    return db(np.mean([x for x in wins if x > max(wins) * .001]))


def role_segment_readings(folder, score, tm=None):
    """Per-role-segment stem levels for tracks with role_map (used for balance)."""
    import tempo as tempo_mod
    tm = tm or tempo_mod.TempoMap.from_score(score)
    end = _score_end(score)
    out = {}
    for i, tr in enumerate(score.get('tracks', []), 1):
        rmap = normalize_role_map(tr)
        if not rmap:
            continue
        path = folder / f'music.{i}-{tr["instrument"]}.wav'
        segs = []
        for r in rmap:
            t0 = tm.time_for_start(r['start_beat'])
            t1 = tm.time(r['end_beat'])
            segs.append(dict(start_beat=r['start_beat'], end_beat=r['end_beat'], role=r['role'],
                             start_s=round(t0, 3), end_s=round(t1, 3),
                             dbfs=_slice_active_db(path, t0, t1) if path.exists() else None))
        out[i] = segs
    return out


# --------------------------------------------------------------------------- roles / balance
def assign_roles(score):
    """Assign default roles.  Legacy scores keep the original rule set."""
    if dynamic_roles(score):
        has_lead = any(base_role(t, score) in LEAD_ROLES if (t.get('role_map') or t.get('role'))
                       else False for t in score['tracks'])
        for t in score['tracks']:
            if t.get('gain', .7) == 0:
                t.setdefault('role', 'harmony')
                continue
            if t.get('role_map'):
                t['role'] = base_role(t, score)
                continue
            if 'role' in t:
                continue
            name = t['instrument']
            if name in ('tuba', 'bass', 'contrabass'):
                role = 'bass'
            elif name in ('kick', 'snare', 'hat', 'timpani', 'bell', 'glock'):
                role = 'accent'
            elif name in ('piano', 'guitar', 'harp', 'organ'):
                role = 'rhythm'
            elif name in ('strings', 'choir'):
                role = 'background'
            elif not has_lead:
                role = 'main_lead'
                has_lead = True
            else:
                role = 'harmony'
            t['role'] = role
        return
    has_lead = any(t.get('role') == 'lead' for t in score['tracks'])
    for t in score['tracks']:
        if 'role' in t or t.get('gain', .7) == 0:
            continue
        name = t['instrument']
        if name in ('tuba', 'bass', 'contrabass'):
            role = 'bass'
        elif name in ('kick', 'snare', 'hat', 'timpani', 'bell'):
            role = 'accent'
        elif not has_lead:
            role = 'lead'
            has_lead = True
        else:
            role = 'support'
        t['role'] = role


def balance(score, levels, offsets=None):
    """Adjust only declared roles.  Limit the change to 3 dB per track."""
    if offsets is None:
        offsets = role_offsets(score)
    center = np.median([v for v in levels if v is not None])
    gains = []
    for t, level in zip(score['tracks'], levels):
        role = t.get('role')
        if role not in offsets or level is None:
            gains.append(0)
            continue
        change = float(np.clip((center + offsets[role] - level) * .65, -3, 3))
        gain = t.get('gain', .7)
        t['gain'] = min(1, gain * 10 ** (change / 20))
        gains.append(round(20 * math.log10(t['gain'] / gain), 2))
    return gains


def repair_repeats(score):
    """Keep chord voicings intact. Merge or trim only single-note retriggers."""
    repairs = []
    for index, tr in enumerate(score['tracks'], 1):
        previous = {}
        clean = []
        for e in sorted(tr['events'], key=lambda e: e[0]):
            start, length, key, vel = e
            if isinstance(key, list):
                clean.append(e)
                continue
            old = previous.get(key)
            if old and old[0] + old[1] > start + 1e-6:
                repairs.append(dict(track=index, beat=start, note=key))
                if start == old[0]:
                    old[1] = max(length, old[1])
                    old[3] = max(vel, old[3])
                    continue
                old[1] = start - old[0]
            previous[key] = e
            clean.append(e)
        tr['events'] = clean
    return repairs


def apply_role_automation(score):
    """Write per-section role differences into each track's expression curve."""
    offsets = role_offsets(score)
    mix_cfg = score.get('mix') if isinstance(score.get('mix'), dict) else {}
    ramp = float(mix_cfg.get('role_crossfade_beats', 0.35))
    end = _score_end(score)
    report = []
    for i, tr in enumerate(score.get('tracks', []), 1):
        rmap = normalize_role_map(tr)
        if not rmap or tr.get('gain', .7) == 0:
            continue
        base = base_role(tr, score)
        tr['role'] = base
        base_off = offsets.get(base, 0.0)
        # automation breakpoints: (beat, factor)
        pts = []
        for r in rmap:
            s, e = r['start_beat'], r['end_beat']
            factor = 10 ** ((offsets.get(r['role'], base_off) - base_off) / 20.0)
            pts.append((s, factor))
            pts.append((max(s, e - 1e-6), factor if e >= end - 1e-6 else factor))
        # build a smooth step curve: hold previous factor until ramp before the next segment
        segs = [(r['start_beat'], r['end_beat'], r['role'],
                 10 ** ((offsets.get(r['role'], base_off) - base_off) / 20.0)) for r in rmap]
        curve = []
        for k, (s, e, role, factor) in enumerate(segs):
            if k == 0:
                curve.append((s, factor))
            else:
                prev_s, prev_e, prev_role, prev_factor = segs[k - 1]
                a = max(prev_s, s - ramp)
                curve.append((a, prev_factor))
                curve.append((s, factor))
            curve.append((max(s, e - 1e-3), factor))
        # existing expression
        old = tr.get('expression') or []
        old = sorted((float(p[0]), float(p[1])) for p in old)
        def old_at(beat):
            if not old:
                return 1.0
            return float(np.interp(beat, [p[0] for p in old], [p[1] for p in old]))
        def auto_at(beat):
            val = 1.0
            for b, f in curve:
                if beat >= b - 1e-9:
                    val = f
                else:
                    break
            # linear ramp between breakpoints
            for (b0, f0), (b1, f1) in zip(curve, curve[1:]):
                if b0 <= beat <= b1 and b1 > b0:
                    u = (beat - b0) / (b1 - b0)
                    return f0 + (f1 - f0) * u
            return val
        beats = {0.0, end}
        beats.update(b for b, _ in old)
        beats.update(b for b, _ in curve)
        beats.update(max(0.0, b - ramp) for b, _ in curve)
        beats.update(min(end, b + ramp) for b, _ in curve)
        merged = []
        for b in sorted(beats):
            v = max(0.0, min(2.0, old_at(b) * auto_at(b)))
            merged.append([round(b, 3), round(v, 4)])
        # drop duplicate beats (keep last)
        dedup = []
        for p in merged:
            if dedup and abs(dedup[-1][0] - p[0]) < 1e-9:
                dedup[-1] = p
            else:
                dedup.append(p)
        tr['expression'] = dedup
        report.append(dict(track=i, track_id=trackmod.track_ids(score)[i - 1],
                           track_index=i, instrument=tr['instrument'], base_role=base,
                           base_offset_db=round(base_off, 2),
                           segments=[dict(start_beat=s, end_beat=e, role=role,
                                          relative_db=round(offsets.get(role, base_off) - base_off, 2))
                                     for s, e, role, _ in segs]))
    return report


# --------------------------------------------------------------------------- refine
def refine(source, out):
    score = deepcopy(source)
    score['concert'] = True
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    modern = uses_modern(score)
    if modern:
        trackmod.ensure_track_ids(score)
    tm = tempo_mod.TempoMap.from_score(score)
    if modern:
        secs = score.get('sections')
        if secs:
            score['sections'] = tm.sections(secs)
    assign_roles(score)
    report = dict(initial_warnings=audit(score))
    report['repairs'] = repair_repeats(score)
    report['warnings'] = audit(score)
    conflict_info = lead_conflicts(score) if modern else dict(conflicts=[], allowed=[], messages=[])
    if modern:
        report['role_conflicts'] = conflict_info
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        render(score, tmpdir / 'music.wav', True)
        report['before'] = readings(tmpdir, score)
        seg_before = role_segment_readings(tmpdir, score, tm) if modern else {}
    # balance on the base-role segment level for role-switching tracks
    levels = list(report['before']['tracks_dbfs'])
    if modern and seg_before:
        offsets = role_offsets(score)
        for i, tr in enumerate(score['tracks']):
            segs = seg_before.get(i + 1)
            if not segs:
                continue
            base = base_role(tr, score)
            vals = [s['dbfs'] for s in segs if s['role'] == base and s['dbfs'] is not None]
            if vals:
                levels[i] = db(np.mean([10 ** (v / 10.0) for v in vals]))
        report['changes_db'] = balance(score, levels, offsets)
    else:
        report['changes_db'] = balance(score, levels)
    role_auto = apply_role_automation(score) if modern else []
    out.mkdir(parents=True)
    mix_rep_path = out / 'mix-report.json' if ('mix' in score and score['mix'] is not False) else None
    report['engines'] = render(score, out / 'music.wav', True, mix_report=mix_rep_path)
    report['after'] = readings(out, score)
    if modern:
        if role_auto:
            report['role_automation'] = role_auto
            report['role_sections'] = {}
            seg_after = role_segment_readings(out, score, tm)
            for i, segs in seg_after.items():
                report['role_sections'][f"{i}-{score['tracks'][i-1]['instrument']}"] = [
                    dict(role=s['role'], start_s=s['start_s'], end_s=s['end_s'], dbfs=s['dbfs'],
                         track_id=trackmod.track_ids(score)[i - 1], track_index=i) for s in segs]
        report['tempo'] = tm.summary()
        report['duration'] = tempo_mod.duration_report(score, actual_s=report['after']['mix']['seconds'], tm=tm)
        if not report['duration']['ok']:
            raise ValueError(f"Duration mismatch: target {report['duration']['target_s']}s, "
                             f"tempo-map {report['duration']['tempo_s']}s, "
                             f"WAV {report['duration']['actual_s']}s, "
                             f"deviations {report['duration']['deviations_ms']}")
        if mix_rep_path and mix_rep_path.exists():
            mr = json.loads(mix_rep_path.read_text())
            report['mix'] = dict(masking_before=mr['mix']['masking_before']['masking_index'],
                                 masking_after=mr['mix']['masking_after']['masking_index'],
                                 clarity_db=mr['mix']['masking_after']['clarity_db'],
                                 master=mr['mix']['master'])
    for name, item in [('score', score), ('review', report)]:
        (out / (name + '.json')).write_text(json.dumps(item, indent=2, ensure_ascii=False))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('score', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    print(json.dumps(refine(json.loads(args.score.read_text()), args.output), indent=2))
