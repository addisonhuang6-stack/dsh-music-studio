"""Engine v2.3 — Music Director: unified Composition Critic + Music Critic pipeline.

The director turns a user request (brief or an original score) into several
candidate original scores, reviews them at the note level with
``composition_critic`` (Engine v2.3 / P2.1), renders and optimises them with
``music_critic`` (Engine v2.2), then scores each candidate on four dimensions:

    composite = 0.40 * composition + 0.35 * audio + 0.15 * compliance + 0.10 * intent

* **composition** — P2 note-level composition heuristics from the candidate score;
* **audio** — `music_critic` v2.2 heuristic audio score of the rendered candidate;
* **compliance** — how well the candidate matches the user requirement (duration,
  instruments, section mood/energy arc, tempo, mode, brief keywords);
* **intent** — how much of the source original's creative intent (lead contour,
  chord plan, instrumentation/roles, tempo/section structure, note material)
  survives in the candidate; originals score 100 by definition.

Hard constraints (a candidate that violates any is **ineligible** and can never
be the default deliverable):

* P2 structural/note guardrails pass and user locks are untouched;
* audio evaluation passed (three-way duration, anti-gaming checks for optimised
  candidates, no audio regression beyond ``max_audio_drop_total`` vs its source);
* composition does not regress beyond ``max_composition_drop``;
* compliance does not regress beyond ``max_compliance_drop``;
* revised candidates keep ``intent >= min_intent``;
* selected candidates were rendered/evaluated successfully.

Every original score is a **permanent candidate** (never overwritten); the
canonical original is preserved in ``original/``.  Only eligible candidates
enter selection, and the default deliverable (``best/``) is always the highest
composite among eligible candidates.  If nothing is eligible, no ``best/`` is
written and the run reports ``ok=False``; the originals remain preserved.

Locks: ``--lock-melody`` (track ids/indices), ``--lock-chords`` (per-bar chord
progression), ``--lock-sections`` (names/1-based indices), ``--lock-instruments``
(optional list; no values = lock the current instrumentation).  Locks are
enforced inside the P2 operators and re-verified on every candidate (including
after the audio critic, which never edits notes but may adjust tempo/expression;
with locked sections the tempo map/sections must also stay unchanged).

All scores are heuristic indicators, not human aesthetic judgement.
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

import composition_critic as cc
import music_critic as audio_critic
import tempo as tempo_mod
import tracks as trackmod
from compose import compose
from ensemble import render

DIRECTOR_VERSION = '1.0'
RELEASE = '2.3'
WEIGHTS = dict(composition=0.40, audio=0.35, compliance=0.15, intent=0.10)
MINDS = ['dark', 'sad', 'calm', 'peaceful', 'mysterious', 'lonely', 'tense', 'storm',
         'hopeful', 'happy', 'joyful', 'epic', 'triumphant', 'dance', 'energetic', 'sunrise']
MOOD_INTENSITY = dict(dark=0.25, sad=0.28, calm=0.30, peaceful=0.32, lonely=0.26, mysterious=0.42,
                      storm=0.70, tense=0.62, hopeful=0.62, happy=0.72, joyful=0.78,
                      epic=0.88, triumphant=0.86, dance=0.80, energetic=0.80, sunrise=0.65)
MOOD_BPM = dict(dark=72, sad=72, calm=80, peaceful=80, lonely=70, mysterious=86, storm=108,
                tense=110, hopeful=100, happy=112, joyful=116, epic=120, triumphant=112,
                dance=124, energetic=118, sunrise=100)
MINOR_MOODS = {'dark', 'sad', 'lonely', 'tense', 'storm', 'mysterious'}
MAJOR_MOODS = {'hopeful', 'happy', 'joyful', 'calm', 'peaceful', 'epic', 'triumphant', 'dance', 'energetic', 'sunrise'}


# --------------------------------------------------------------------------- small helpers
def _safe_id(txt):
    return ''.join(ch if ch.isalnum() or ch in '-_' else '-' for ch in str(txt)).strip('-') or 'cand'


def _set_engine(score, engine=None):
    sc = deepcopy(score)
    trackmod.ensure_track_ids(sc)
    if engine:
        sc['engine'] = engine
    if 'engine' not in sc:
        from ensemble import VOICES, DRUMS
        ins = {t['instrument'] for t in sc.get('tracks', [])}
        sc['engine'] = 'auto' if any(n not in (*VOICES, *DRUMS) for n in ins) else 'synth'
    return sc


def _audio_summary(rep):
    tech = rep.get('metrics', {}).get('technical', {})
    dur = rep.get('diagnostics', {}).get('duration', {})
    return dict(total=rep['total'], subscores=rep['subscores'],
                duration_ok=bool(dur.get('ok', tech.get('duration_ok'))),
                duration=dur, track_ids=rep.get('diagnostics', {}).get('track_ids', []),
                dc_channels=rep.get('diagnostics', {}).get('dc_channels'),
                issues=[dict(area=i['area'], severity=i['severity'], message=i['message']) for i in rep.get('issues', [])])


def _render_eval(score, folder, engine=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sc = _set_engine(score, engine)
    render(sc, folder / 'music.wav', True, mix_report=folder / 'mix-report.json')
    rep = audio_critic.evaluate(sc, folder)
    return rep, sc


def _copy_audio(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    if not src.exists():
        return copied
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        if p.name == 'music.wav' or (p.name.startswith('music.') and p.suffix == '.wav') or \
                p.name in ('mix-report.json', 'critic.json', 'critic-report.md', 'audio-evaluation.json'):
            shutil.copy2(p, dst / p.name)
            copied.append(p.name)
    return copied


# --------------------------------------------------------------------------- requirements / compliance
def derive_requirements(brief=None, canonical=None, moods=None, instruments=None, seconds=None, bpm=None):
    """Build the user-requirement profile used by the compliance dimension."""
    canonical = canonical or {}
    req_brief = brief if brief is not None else (canonical.get('brief') or '')
    req_moods = list(moods) if moods else [s.get('mood') or s.get('name') for s in canonical.get('sections', [])]
    if not req_moods and req_brief:
        low = req_brief.lower()
        req_moods = [m for m in MINDS if m in low]
    # only recognized mood words participate in the mood/energy/tempo/mode profile
    req_moods = [m for m in req_moods if m and any(k in str(m).lower() for k in MINDS)]
    req_instruments = list(instruments) if instruments else [t['instrument'] for t in canonical.get('tracks', [])]
    req_duration = seconds if seconds is not None else canonical.get('duration_s')
    if req_duration is None:
        try:
            req_duration = tempo_mod.TempoMap.from_score(canonical).duration(cc._total_beats(canonical))
        except Exception:
            req_duration = None
    return dict(brief=req_brief, moods=req_moods, instruments=req_instruments,
                duration_s=(float(req_duration) if req_duration is not None else None),
                bpm=(float(bpm) if bpm is not None else None))


def _mood_intensity(mood):
    m = str(mood).lower()
    for k, v in MOOD_INTENSITY.items():
        if k in m:
            return v
    return 0.5


def _mood_bpm_target(mood):
    m = str(mood).lower()
    for k, v in MOOD_BPM.items():
        if k in m:
            return v
    return 100.0


def _keyword_score(score, req):
    """Check explicit words in the brief (mode/tempo/length/instrument/mood)."""
    brief = (req.get('brief') or '').lower()
    if not brief:
        return 1.0, []
    checks = []
    an = cc.analyze_composition(score)
    raw = an['raw']
    insts = [t['instrument'] for t in score.get('tracks', [])]
    moods = [str(m).lower() for m in raw.get('sections', [])]
    if 'minor' in brief:
        checks.append(('minor', raw['key_mode'] == 'minor'))
    if 'major' in brief:
        checks.append(('major', raw['key_mode'] == 'major'))
    if 'fast' in brief or 'upbeat' in brief:
        checks.append(('fast', float(np.mean([e.get('tempo_bpm') or 100 for e in raw['narrative']['section_energy']])) >= 100))
    if 'slow' in brief:
        checks.append(('slow', float(np.mean([e.get('tempo_bpm') or 100 for e in raw['narrative']['section_energy']])) <= 88))
    for m in MINDS:
        if m in brief:
            checks.append((m, any(m in x for x in moods)))
    for ins in insts:
        if ins.lower() in brief:
            checks.append((ins, True))
    if not checks:
        return 1.0, []
    hit = sum(1 for _, ok in checks if ok)
    return hit / len(checks), [dict(check=k, ok=bool(ok)) for k, ok in checks]


def brief_compliance(score, requirements):
    """Heuristic match of a candidate to the user's brief/spec (0-100)."""
    req = requirements or {}
    an = cc.analyze_composition(score)
    raw = an['raw']
    # duration
    dur = score.get('duration_s')
    target = req.get('duration_s')
    if dur is None and target is not None:
        try:
            dur = tempo_mod.TempoMap.from_score(score).duration(cc._total_beats(score))
        except Exception:
            dur = None
    if target and dur:
        diff = abs(float(dur) - float(target))
        dur_score = 1.0 if diff <= max(0.5, 0.02 * float(target)) else float(np.clip(1 - (diff / float(target)) / 0.10, 0, 1))
    else:
        dur_score = 1.0
    # instruments
    cand_ins = [t['instrument'] for t in score.get('tracks', [])]
    req_ins = req.get('instruments') or []
    if req_ins:
        ca, cb = Counter(cand_ins), Counter(req_ins)
        inter = sum((ca & cb).values())
        inst_score = float(np.clip(0.7 * (inter / max(1, sum(cb.values()))) +
                                   0.3 * (min(len(cand_ins), len(req_ins)) / max(1, len(cand_ins), len(req_ins))), 0, 1))
    else:
        inst_score = 1.0
    # moods + energy arc
    req_moods = [str(m).lower() for m in (req.get('moods') or [])]
    cand_moods = [str(m).lower() for m in raw.get('sections', [])]
    if req_moods:
        seq_match = sum(1 for i, m in enumerate(req_moods[:len(cand_moods)])
                        if i < len(cand_moods) and (m == cand_moods[i] or m in cand_moods[i] or cand_moods[i] in m))
        name_score = float(np.clip(seq_match / max(len(req_moods), len(cand_moods)), 0, 1))
    else:
        name_score = 1.0
    energies = [float(e['energy']) for e in raw['narrative']['section_energy']]
    if req_moods:
        targets = [0.45 + 0.45 * _mood_intensity(m) for m in req_moods[:len(energies)]]
        if len(energies) >= 2 and len(targets) >= 2:
            conc = tot = 0.0
            for i in range(len(energies)):
                for j in range(i + 1, len(energies)):
                    ti, tj = targets[min(i, len(targets) - 1)], targets[min(j, len(targets) - 1)]
                    if abs(ti - tj) < 1e-9 or abs(energies[i] - energies[j]) < 1e-9:
                        conc += 0.5
                    else:
                        conc += 1.0 if (energies[i] - energies[j]) * (ti - tj) > 0 else 0.0
                    tot += 1.0
            concordance = conc / tot if tot else 1.0
            closeness = float(np.mean([float(np.clip(1 - abs(e - t) / 0.40, 0, 1))
                                       for e, t in zip(energies, targets)]))
            arc_score = 0.6 * concordance + 0.4 * closeness
        else:
            arc_score = float(np.clip(1 - abs(energies[0] - targets[0]) / 0.45, 0, 1)) if energies else 0.5
    else:
        arc_score = 1.0
    # tempo per section vs mood target
    tm = tempo_mod.TempoMap.from_score(score)
    sec_bpms = []
    for s in cc._section_list(score, tm, cc._total_beats(score)):
        try:
            sec_bpms.append(float(tm.bpm_at((s['start_beat'] + s['end_beat']) / 2.0)))
        except Exception:
            pass
    if req_moods and sec_bpms:
        t_scores = []
        for i, b in enumerate(sec_bpms):
            m = req_moods[min(i, len(req_moods) - 1)]
            t_scores.append(float(np.clip(1 - abs(b - _mood_bpm_target(m)) / 48.0, 0, 1)))
        tempo_score = float(np.mean(t_scores))
    else:
        tempo_score = 1.0
    # mode expectation (minor moods vs major moods)
    low_moods = [m for m in req_moods]
    exp_minor = any(any(k in m for k in MINOR_MOODS) for m in low_moods)
    exp_major = any(any(k in m for k in MAJOR_MOODS) for m in low_moods)
    if exp_minor and not exp_major:
        mode_score = 1.0 if raw['key_mode'] == 'minor' else 0.0
    elif exp_major and not exp_minor:
        mode_score = 1.0 if raw['key_mode'] == 'major' else 0.0
    elif exp_minor and exp_major:
        mode_score = 0.75
    else:
        mode_score = 1.0
    kw_score, kw_checks = _keyword_score(score, req)
    comps = dict(duration=round(dur_score, 3), instruments=round(inst_score, 3),
                 mood_arc=round(arc_score, 3), mood_names=round(name_score, 3),
                 tempo=round(tempo_score, 3), mode=round(mode_score, 3),
                 keywords=round(kw_score, 3))
    total = (0.20 * dur_score + 0.25 * inst_score + 0.25 * (0.5 * arc_score + 0.5 * name_score) +
             0.15 * tempo_score + 0.10 * mode_score + 0.05 * kw_score)
    return dict(score=round(100.0 * float(total), 2), components=comps,
                keyword_checks=kw_checks, requirements=dict(moods=req_moods, instruments=req_ins,
                                                            duration_s=req.get('duration_s'),
                                                            brief=req.get('brief', '')))


# --------------------------------------------------------------------------- intent preservation
def intent_preservation(original, candidate):
    """How much of the source original's creative intent survives in a candidate (0-100)."""
    o = _set_engine(original)
    c = _set_engine(candidate)
    # 1) lead contour identity per section (first 2 bars of the primary lead)
    try:
        oc = cc._context(o)
        cctx = cc._context(c)
        o_lead = cc._lead_notes_by_section(oc['score'], oc['sections'], oc['bars'], oc['notes'])
        c_lead = cc._lead_notes_by_section(cctx['score'], cctx['sections'], cctx['bars'], cctx['notes'])
        sims = []
        for s in oc['sections']:
            oi = cc._primary_lead_line(o_lead, s['index'])
            ci = cc._primary_lead_line(c_lead, s['index'])
            oph = [n for n in (oi['notes'] if oi else []) if s['start_beat'] <= n['start'] < s['start_beat'] + 8.0]
            cph = [n for n in (ci['notes'] if ci else []) if s['start_beat'] <= n['start'] < s['start_beat'] + 8.0]
            sims.append(cc._contour_similarity(oph, cph))
        lead_sim = float(np.mean(sims)) if sims else 0.5
    except Exception:
        lead_sim = 0.5
    # 2) harmonic plan agreement
    try:
        oc2 = cc._context(o)
        cctx2 = cc._context(c)
        ho = oc2['chords']
        hc = cctx2['chords']
        same = sum(1 for a, b in zip(ho, hc) if a['root_pc'] == b['root_pc'] and a['pcs'] == b['pcs'])
        harmony_sim = same / max(1, max(len(ho), len(hc)))
    except Exception:
        harmony_sim = 0.5
    # 3) instrumentation / track identity / roles
    def track_struct(sc):
        return [(t.get('track_id'), t.get('instrument'), t.get('role'),
                 json.dumps(t.get('role_map'), sort_keys=True), t.get('lead_intent'))
                for t in sc.get('tracks', [])]
    struct = 1.0 if track_struct(o) == track_struct(c) else 0.0
    # 4) tempo map + section structure + duration
    time_sim = 1.0 if (o.get('tempo_map') == c.get('tempo_map') and
                       [(s.get('name'), s.get('start_beat')) for s in o.get('sections', [])] ==
                       [(s.get('name'), s.get('start_beat')) for s in c.get('sections', [])]) else 0.0
    # 5) note material retention (exact events kept)
    oe = Counter(json.dumps(e, sort_keys=True) for t in o.get('tracks', []) for e in t.get('events', []))
    ce = Counter(json.dumps(e, sort_keys=True) for t in c.get('tracks', []) for e in t.get('events', []))
    common = sum((oe & ce).values())
    total = sum(oe.values())
    retention = common / max(1, total)
    comps = dict(lead_contour=round(lead_sim, 3), harmony=round(harmony_sim, 3),
                 instrumentation_roles=struct, tempo_sections=time_sim,
                 note_retention=round(retention, 3))
    score = 100.0 * (0.35 * lead_sim + 0.20 * harmony_sim + 0.20 * struct + 0.15 * time_sim + 0.10 * retention)
    return dict(score=round(float(score), 2), components=comps)


# --------------------------------------------------------------------------- locks verification
def lock_violations(original, candidate, lock_info):
    """Return a list of user-lock violations for a candidate against its source original."""
    if not lock_info:
        return []
    out = []
    o = _set_engine(original)
    c = _set_engine(candidate)
    lk = cc.resolve_locks(o, lock_info)
    for ti in lk['tracks']:
        if o['tracks'][ti].get('events') != c['tracks'][ti].get('events'):
            out.append(f'locked melody track {ti + 1} changed')
    if lk['section_ranges']:
        def sec_events(sc):
            cnt = Counter()
            for t in sc.get('tracks', []):
                for e in t.get('events', []):
                    st = float(e[0])
                    if any(a - 1e-6 <= st < b - 1e-6 for a, b in lk['section_ranges']):
                        cnt[json.dumps(e, sort_keys=True)] += 1
            return cnt
        if sec_events(o) != sec_events(c):
            out.append('locked section content changed')
        if o.get('tempo_map') != c.get('tempo_map'):
            out.append('locked sections: tempo map changed')
        if [(s.get('name'), s.get('start_beat')) for s in o.get('sections', [])] != \
                [(s.get('name'), s.get('start_beat')) for s in c.get('sections', [])]:
            out.append('locked sections: section structure changed')
    if lk['chords']:
        ok, msg = cc._chords_preserved(o, c)
        if not ok:
            out.append(msg)
    if lk['instruments'] is not None:
        if [t.get('instrument') for t in c.get('tracks', [])] != lk['instruments']:
            out.append(f'locked instrumentation changed ({[t.get("instrument") for t in c.get("tracks", [])]})')
    return out


def _base_lock_compatible(base, canonical, raw_locks, lk_base, is_canonical=False):
    """Check an alternative seed base can honour user locks specified against the canonical original."""
    reasons = []
    if not raw_locks:
        return True, []
    if (raw_locks.get('tracks') or raw_locks.get('chords')) and not is_canonical:
        reasons.append('melody/chord locks require candidates derived from the canonical original')
    if raw_locks.get('sections'):
        cnames = [s.get('name') or s.get('mood') for s in canonical.get('sections', [])]
        bnames = [s.get('name') or s.get('mood') for s in base.get('sections', [])]
        if cnames != bnames:
            reasons.append(f'section structure differs from canonical ({bnames} vs {cnames})')
    if lk_base and lk_base.get('instruments') is not None:
        if [t['instrument'] for t in base.get('tracks', [])] != lk_base['instruments']:
            reasons.append('instrumentation differs from locked list')
    return (len(reasons) == 0), reasons


# --------------------------------------------------------------------------- scoring / selection
def composite_score(composition, audio, compliance, intent, weights=None):
    w = weights or WEIGHTS
    return round(float(w['composition'] * composition + w['audio'] * audio +
                       w['compliance'] * compliance + w['intent'] * intent), 2)


def select_best(candidates):
    """Select the highest composite among eligible candidates; originals win ties."""
    eligible = [c for c in candidates if c.get('eligible')]
    if not eligible:
        return None
    eligible.sort(key=lambda c: (c['composite'], c['composition']['total'], c['audio']['total'],
                                 c['intent']['score'], 1 if c.get('is_original') else 0,
                                 1 if c.get('permanent') else 0, c['id']))
    return eligible[-1]


# --------------------------------------------------------------------------- candidate assembly
def _p2_slim(p2_sum):
    if not p2_sum:
        return None
    return dict(ok=bool(p2_sum.get('ok')), edits=p2_sum.get('edits'), max_edits=p2_sum.get('guardrails', {}).get('max_edits'),
                rounds=[dict(round=r.get('round'), kept=r.get('kept'), total=r.get('total'),
                             edits=r.get('edits'), ops=r.get('ops'), rejected=r.get('rejected'))
                        for r in p2_sum.get('rounds', [])],
                guardrails={k: p2_sum.get('guardrails', {}).get(k) for k in
                            ('structure_ok', 'events_ok', 'edits_used', 'max_edits', 'changed_events',
                             'out_of_range', 'overlaps', 'audio_guard_ok', 'delivery', 'locks')},
                report=str(Path(p2_sum['out']) / 'composition-critic-report.md') if p2_sum.get('out') else None)


def _assess(base_score, cand_score, source_rec, audio_rep, audio_ok, audio_err, p2_sum,
            lk_base, lock_viol, ac_info, req, is_original, permanent, canonical, cid, stage,
            constraints, artifacts):
    comp_an = cc.analyze_composition(cand_score)
    audio_ok = bool(audio_ok and audio_rep is not None)
    audio = _audio_summary(audio_rep) if audio_ok else None
    compliance = brief_compliance(cand_score, req)
    if is_original:
        intent = dict(score=100.0, components=dict(original=True))
    else:
        intent = intent_preservation(base_score, cand_score)
    violations = []
    if lock_viol:
        violations.extend(lock_viol)
    if not audio_ok:
        violations.append(f'audio evaluation failed: {audio_err}')
    elif not audio.get('duration_ok'):
        violations.append('audio duration check failed (target / tempo-map / WAV)')
    if p2_sum is not None:
        gr = p2_sum.get('guardrails', {})
        if not (gr.get('structure_ok') and gr.get('events_ok') and p2_sum.get('ok')):
            violations.append('P2 guardrails failed: ' + '; '.join(gr.get('reasons', [])[:3]))
        if not gr.get('structure_ok', False):
            violations.append('P2 structure guard failed')
    if ac_info is not None:
        ag = ac_info.get('anti_gaming') or {}
        for k in ('notes_unchanged', 'roles_unchanged', 'duration_ok'):
            if ag.get(k) is False:
                violations.append(f'audio critic anti-gaming failed: {k}')
    if source_rec is not None and not is_original:
        src_comp = source_rec['composition']['total']
        comp_drop = src_comp - comp_an['total']
        if comp_drop > constraints['max_comp_drop'] + 1e-9:
            violations.append(f'composition regressed {comp_drop:.2f} > {constraints["max_comp_drop"]}')
        if source_rec.get('audio') and source_rec['audio'].get('total') is not None:
            a_drop = source_rec['audio']['total'] - (audio['total'] if audio else 0.0)
            if a_drop > constraints['max_audio_drop_total'] + 1e-9:
                violations.append(f'audio regressed {a_drop:.2f} > {constraints["max_audio_drop_total"]} vs source original')
        else:
            violations.append('source original audio unavailable; audio regression cannot be verified')
        c_drop = source_rec['compliance']['score'] - compliance['score']
        if c_drop > constraints['max_compliance_drop'] + 1e-9:
            violations.append(f'compliance regressed {c_drop:.2f} > {constraints["max_compliance_drop"]}')
        if intent['score'] < constraints['min_intent']:
            violations.append(f'intent {intent["score"]:.1f} < min_intent {constraints["min_intent"]}')
    composite = composite_score(comp_an['total'], audio['total'] if audio else 0.0,
                                compliance['score'], intent['score'])
    eligible = len(violations) == 0
    rec = dict(id=cid, stage=stage, is_original=bool(is_original), permanent=bool(permanent),
               canonical=bool(canonical), base=artifacts.get('base_tag'), budget=artifacts.get('budget'),
               source_id=(source_rec['id'] if source_rec else None),
               composition=dict(total=comp_an['total'], subscores=comp_an['subscores'], issues=comp_an['issues'],
                                key=comp_an['raw']['key'], sections=comp_an['raw']['sections']),
               audio=(dict(total=audio['total'], subscores=audio['subscores'],
                           duration_ok=audio['duration_ok'], track_ids=audio['track_ids'],
                           issues=audio['issues']) if audio else dict(total=None, error=audio_err)),
               compliance=compliance, intent=intent,
               locks=dict(enforced=bool(lk_base), violations=lock_viol),
               p2=_p2_slim(p2_sum), audio_critic=ac_info,
               weights=dict(WEIGHTS), composite=composite, eligible=eligible, violations=violations,
               artifacts=artifacts)
    return rec


def _write_candidate(cand_dir, base_score, cand_score, rep, audio_ok, audio_err, comp_an, rec,
                     p2_work=None, audio_dir='audio', audio_critic_info=None):
    cand_dir = Path(cand_dir)
    cand_dir.mkdir(parents=True, exist_ok=True)
    (cand_dir / 'score.json').write_text(json.dumps(cand_score, indent=2, ensure_ascii=False))
    (cand_dir / 'original-score.json').write_text(json.dumps(base_score, indent=2, ensure_ascii=False))
    (cand_dir / 'evaluation.json').write_text(json.dumps(rec, indent=2, ensure_ascii=False))
    base_an = cc.analyze_composition(base_score)
    (cand_dir / 'composition-analysis.json').write_text(json.dumps(
        dict(original=base_an, candidate=comp_an,
             improvement=round(comp_an['total'] - base_an['total'], 2),
             p2=p2_work and _p2_slim(json.loads((Path(p2_work) / 'composition-analysis.json').read_text()))),
        indent=2, ensure_ascii=False))
    if p2_work and Path(p2_work).exists():
        dst = cand_dir / 'composition'
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(p2_work, dst)
        if (dst / 'notes-diff.json').exists():
            shutil.copy2(dst / 'notes-diff.json', cand_dir / 'notes-diff.json')
        if (dst / 'composition-critic-report.md').exists():
            shutil.copy2(dst / 'composition-critic-report.md', cand_dir / 'composition-critic-report.md')
    else:
        diff = cc._diff_events(base_score, cand_score)
        (cand_dir / 'notes-diff.json').write_text(json.dumps(
            dict(summary=dict(edits=0, changed_events=0, per_track=[]), edits=[], per_track=diff),
            indent=2, ensure_ascii=False))
    if rep is not None:
        (cand_dir / 'audio-evaluation.json').write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        (cand_dir / 'audio-evaluation.json').write_text(json.dumps(
            dict(error=audio_err, note='audio evaluation failed'), indent=2, ensure_ascii=False))
    rec['artifacts'] = dict(rec.get('artifacts') or {},
                            score=str(Path(cand_dir) / 'score.json'),
                            original_score=str(Path(cand_dir) / 'original-score.json'),
                            audio=str(Path(cand_dir) / audio_dir),
                            composition=(str(Path(cand_dir) / 'composition') if p2_work else None),
                            notes_diff=str(Path(cand_dir) / 'notes-diff.json'),
                            evaluation=str(Path(cand_dir) / 'evaluation.json'),
                            audio_evaluation=str(Path(cand_dir) / 'audio-evaluation.json'))
    (cand_dir / 'evaluation.json').write_text(json.dumps(rec, indent=2, ensure_ascii=False))


def run_director(brief=None, score=None, out=None, engine=None, seed=1966, seconds=None, bpm=None,
                 moods=None, instruments=None, candidates=2, candidate_budgets=None,
                 max_edit_fraction=0.2, p2_rounds=3, audio_rounds=2, locks=None,
                 max_audio_drop_total=3.0, max_comp_drop=0.5, max_compliance_drop=10.0,
                 min_intent=40.0, verbose=False):
    """Run the Engine v2.3 multi-candidate director. Returns a summary dict."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    if score is None and not brief:
        raise ValueError('either a score or a brief is required')
    if float(max_audio_drop_total) < 0 or float(max_comp_drop) < 0 or float(max_compliance_drop) < 0:
        raise ValueError('drop limits must be non-negative')
    raw_locks = dict(tracks=list((locks or {}).get('tracks') or []),
                     sections=list((locks or {}).get('sections') or []),
                     chords=bool((locks or {}).get('chords')),
                     instruments=((locks or {}).get('instruments') if (locks or {}).get('instruments') is not None else None))
    constraints = dict(max_audio_drop_total=float(max_audio_drop_total),
                       max_comp_drop=float(max_comp_drop),
                       max_compliance_drop=float(max_compliance_drop),
                       min_intent=float(min_intent))
    t0 = time.time()
    # ---------------- bases (original scores)
    if score is not None:
        base0 = _set_engine(score, engine)
        canonical = base0
        bases = [dict(tag='input', score=base0, seed=None, canonical=True)]
        budgets = sorted({float(b) for b in (candidate_budgets or [0.15, 0.25])})
        if any(not 0.0 <= b <= 1.0 for b in budgets):
            raise ValueError('candidate budgets must be between 0 and 1')
    else:
        n = int(max(1, min(4, int(candidates))))
        if raw_locks['tracks'] or raw_locks['chords']:
            n = 1                      # melody/chord locks: candidates must derive from canonical original
        seeds = [int(seed) + i for i in range(n)]
        bases = []
        for i, sd in enumerate(seeds):
            sc = compose(brief, sd, seconds=seconds, bpm=bpm, moods=moods or None,
                         instruments=instruments or None, concert=True)
            sc = _set_engine(sc, engine)
            bases.append(dict(tag=f'seed{sd}', score=sc, seed=sd, canonical=(i == 0)))
        canonical = bases[0]['score']
        budgets = sorted({float(b) for b in (candidate_budgets or [max_edit_fraction])})
        if any(not 0.0 <= b <= 1.0 for b in budgets):
            raise ValueError('candidate budgets must be between 0 and 1')
    req = derive_requirements(brief, canonical, moods=moods, instruments=instruments,
                              seconds=seconds, bpm=bpm)
    lock_canon = cc.resolve_locks(canonical, raw_locks) if raw_locks else None
    out.mkdir(parents=True)
    (out / 'candidates').mkdir()
    work = Path(tempfile.mkdtemp(prefix='director-'))
    records = []
    skipped = []
    orig_recs = {}
    try:
        for base in bases:
            tag = base['tag']
            base_score = base['score']
            lk_base = cc.resolve_locks(base_score, raw_locks) if raw_locks else None
            compat, compat_reasons = _base_lock_compatible(base_score, canonical, raw_locks, lk_base,
                                                           is_canonical=base['canonical'])
            if not compat:
                skipped.append(dict(base=tag, reasons=compat_reasons))
                continue
            # ---------------- permanent original candidate
            orig_id = _safe_id(f'original-{tag}')
            orig_dir = out / 'candidates' / orig_id
            orig_dir.mkdir(parents=True)
            try:
                rep, _used = _render_eval(base_score, orig_dir / 'audio', engine)
                a_ok, a_err = True, None
            except Exception as e:
                rep, a_ok, a_err = None, False, f'{type(e).__name__}: {e}'
            orig_comp = cc.analyze_composition(base_score)
            orig_audio = None
            if rep is not None:
                orig_audio = dict(total=rep['total'], subscores=rep['subscores'])
            # source original record is used for its own constraints (intent=100) and as source for revisions
            orig_rec = _assess(base_score, base_score, None, rep, a_ok, a_err, None, lk_base, [],
                               None, req, True, True, base['canonical'], orig_id, 'original',
                               constraints, dict(base_tag=tag, budget=None))
            if not a_ok:
                orig_rec['eligible'] = False
            if not orig_rec['eligible'] and a_ok:
                # e.g. duration failure; keep original ineligible, preserved anyway
                pass
            orig_rec['artifacts'] = dict(base_tag=tag, budget=None)
            _write_candidate(orig_dir, base_score, base_score, rep, a_ok, a_err, orig_comp, orig_rec,
                             p2_work=None, audio_dir='audio')
            records.append(orig_rec)
            orig_recs[tag] = orig_rec
            if verbose:
                print(f'[{tag}] original: comp {orig_rec["composition"]["total"]:.2f} '
                      f'audio {(orig_rec["audio"].get("total") if a_ok else "ERR")} '
                      f'compliance {orig_rec["compliance"]["score"]:.2f} eligible={orig_rec["eligible"]}')
            # ---------------- note-level review candidates per budget
            for b in budgets:
                btag = f'b{int(round(b * 100)):02d}'
                p2_work = work / f'p2-{tag}-{btag}'
                p2_sum = None
                p2_score = None
                try:
                    p2_sum = cc.critique_composition(base_score, p2_work, rounds=p2_rounds,
                                                     max_edit_fraction=b, render_audio=False,
                                                     engine=engine, verbose=False, locks=lk_base)
                    p2_score = json.loads((p2_work / 'score.json').read_text())
                except Exception as e:
                    skipped.append(dict(base=tag, budget=b, reason=f'P2 failed: {type(e).__name__}: {e}'))
                    if verbose:
                        print(f'[{tag}] P2 budget {b}: failed — {e}')
                    continue
                if not p2_sum.get('ok') or p2_sum.get('edits', 0) == 0:
                    skipped.append(dict(base=tag, budget=b, reason='P2 produced no accepted edits',
                                        p2_edits=p2_sum.get('edits'), p2_ok=p2_sum.get('ok')))
                    if verbose:
                        print(f'[{tag}] budget {b}: P2 edits={p2_sum.get("edits")} ok={p2_sum.get("ok")} — skipped')
                    continue
                # ---- reviewed candidate: P2 score rendered/evaluated directly (no audio critic)
                rv_id = _safe_id(f'reviewed-{tag}-{btag}')
                rv_dir = out / 'candidates' / rv_id
                rv_dir.mkdir(parents=True)
                try:
                    rv_rep, _ = _render_eval(p2_score, rv_dir / 'audio', engine)
                    rv_ok, rv_err = True, None
                except Exception as e:
                    rv_rep, rv_ok, rv_err = None, False, f'{type(e).__name__}: {e}'
                rv_lock = lock_violations(base_score, p2_score, lk_base)
                rv_rec = _assess(base_score, p2_score, orig_rec, rv_rep, rv_ok, rv_err, p2_sum,
                                 lk_base, rv_lock, None, req, False, False, False, rv_id,
                                 'composition-reviewed', constraints,
                                 dict(base_tag=tag, budget=b))
                _write_candidate(rv_dir, base_score, p2_score, rv_rep, rv_ok, rv_err,
                                 cc.analyze_composition(p2_score), rv_rec, p2_work=p2_work,
                                 audio_dir='audio')
                records.append(rv_rec)
                if verbose:
                    print(f'[{tag}] b{b:.2f} reviewed: comp {rv_rec["composition"]["total"]:.2f} '
                          f'audio {(rv_rec["audio"].get("total") if rv_ok else "ERR")} '
                          f'intent {rv_rec["intent"]["score"]:.1f} eligible={rv_rec["eligible"]} '
                          f'{"violations=" + str(rv_rec["violations"]) if rv_rec["violations"] else ""}')
                # ---- optimized candidate: music_critic on the reviewed score (never edits notes)
                op_id = _safe_id(f'optimized-{tag}-{btag}')
                op_dir = out / 'candidates' / op_id
                op_dir.mkdir(parents=True)
                try:
                    audio_critic.critique(p2_score, op_dir / 'audio', rounds=audio_rounds, engine=engine)
                    cj = json.loads((op_dir / 'audio' / 'critic.json').read_text())
                    op_score = json.loads((op_dir / 'audio' / 'score.json').read_text())
                    op_rep = audio_critic.evaluate(op_score, op_dir / 'audio')
                    op_ok, op_err = True, None
                    crounds = cj.get('rounds') or []
                    ac_info = dict(chosen_round=cj.get('chosen_round'),
                                   baseline_total=(crounds[0].get('total') if crounds else None),
                                   best_total=(cj.get('best') or {}).get('total'),
                                   rounds=[dict(round=r.get('round'), total=r.get('total'), kept=r.get('kept'))
                                           for r in crounds],
                                   anti_gaming=cj.get('anti_gaming'),
                                   report=str(op_dir / 'audio' / 'critic-report.md'))
                except Exception as e:
                    op_score, op_rep, op_ok, op_err, ac_info = None, None, False, f'{type(e).__name__}: {e}', None
                if not op_ok:
                    skipped.append(dict(base=tag, budget=b, reason=f'audio critic failed: {op_err}'))
                    # clean up empty optimized candidate dir
                    shutil.rmtree(op_dir, ignore_errors=True)
                    if verbose:
                        print(f'[{tag}] b{b:.2f} optimized: audio critic failed — {op_err}')
                    continue
                # make the optimized score use the same track ids / engine conventions
                op_score = _set_engine(op_score, engine)
                op_lock = lock_violations(base_score, op_score, lk_base)
                op_rec = _assess(base_score, op_score, orig_rec, op_rep, True, None, p2_sum,
                                 lk_base, op_lock, ac_info, req, False, False, False, op_id,
                                 'composition+audio-optimized', constraints,
                                 dict(base_tag=tag, budget=b))
                _write_candidate(op_dir, base_score, op_score, op_rep, True, None,
                                 cc.analyze_composition(op_score), op_rec, p2_work=p2_work,
                                 audio_dir='audio', audio_critic_info=ac_info)
                records.append(op_rec)
                if verbose:
                    print(f'[{tag}] b{b:.2f} optimized: comp {op_rec["composition"]["total"]:.2f} '
                          f'audio {op_rec["audio"]["total"]:.2f} intent {op_rec["intent"]["score"]:.1f} '
                          f'eligible={op_rec["eligible"]} '
                          f'{"violations=" + str(op_rec["violations"]) if op_rec["violations"] else ""}')
        # ---------------- preservation + selection
        canonical_rec = next((r for r in records if r['is_original'] and r['canonical']), None)
        if canonical_rec is None:
            # canonical base skipped (should not happen); preserve raw original explicitly
            (out / 'original').mkdir(parents=True, exist_ok=True)
            (out / 'original' / 'score.json').write_text(json.dumps(canonical, indent=2, ensure_ascii=False))
        else:
            shutil.copytree(out / 'candidates' / canonical_rec['id'], out / 'original')
        best = select_best(records)
        delivery = None
        if best is not None:
            best_dir = out / 'best'
            shutil.copytree(out / 'candidates' / best['id'], best_dir)
            delivery = dict(candidate_id=best['id'], stage=best['stage'], composite=best['composite'],
                            score=str(best_dir / 'score.json'), audio=str(best_dir / 'audio'),
                            original=dict(score=str(best_dir / 'original-score.json')),
                            p2_report=(str(best_dir / 'composition-critic-report.md')
                                       if (best_dir / 'composition-critic-report.md').exists() else None),
                            audio_critic_report=(str(best_dir / 'audio' / 'critic-report.md')
                                                 if (best_dir / 'audio' / 'critic-report.md').exists() else None),
                            evaluation=str(best_dir / 'evaluation.json'))
            (best_dir / 'selected.json').write_text(json.dumps(
                dict(delivery=delivery, selection=dict(
                    eligible=len([r for r in records if r['eligible']]), total=len(records),
                    weights=WEIGHTS, reason='highest composite among eligible candidates')),
                indent=2, ensure_ascii=False))
        originals = [dict(id=r['id'], canonical=r['canonical'], preserved=str(out / 'candidates' / r['id']))
                     for r in records if r['is_original']]
        selection = dict(best_id=(best['id'] if best else None), eligible_count=len([r for r in records if r['eligible']]),
                         total_candidates=len(records), originals=originals,
                         original_preserved=bool(originals),
                         reason=('highest composite among eligible candidates' if best else
                                 'no eligible candidate: all guardrails/hard constraints failed; originals preserved, no default delivery'))
        summary = dict(release=RELEASE, director_version=DIRECTOR_VERSION,
                       engine_version=audio_critic.ENGINE_VERSION,
                       evaluator_version=audio_critic.EVALUATOR_VERSION,
                       composition_version=cc.COMPOSITION_VERSION,
                       brief=(brief if brief is not None else canonical.get('brief')),
                       requirements=req, weights=WEIGHTS, constraints=constraints,
                       locks=lock_canon, candidates=records, skipped=skipped,
                       selection=selection, delivery=delivery, ok=bool(best),
                       elapsed_s=round(time.time() - t0, 1),
                       note='composite = 0.40*composition + 0.35*audio + 0.15*compliance + 0.10*intent; '
                            'heuristic indicators, not human aesthetic judgement; only eligible candidates can be delivered')
        (out / 'director.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        _write_director_report(out, summary)
        return dict(out=str(out), ok=bool(best), release=RELEASE,
                    delivery=delivery, selection=selection, candidates=[
                        dict(id=r['id'], stage=r['stage'], is_original=r['is_original'],
                             permanent=r['permanent'], canonical=r['canonical'],
                             source_id=r.get('source_id'),
                             composition=dict(total=r['composition']['total']),
                             audio=dict(total=r['audio'].get('total'), error=r['audio'].get('error')),
                             compliance=dict(score=r['compliance']['score']),
                             intent=dict(score=r['intent']['score']),
                             composite=r['composite'], eligible=r['eligible'], violations=r['violations'])
                        for r in records],
                    constraints=constraints, weights=WEIGHTS, locks=lock_canon,
                    report=str(out / 'director-report.md'),
                    director_json=str(out / 'director.json'))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- report
def _write_director_report(out, summary):
    out = Path(out)
    L = ['# Engine v2.3 Music Director — 多候选生成、双评价器协同与最佳版本选择', '']
    L.append('> 评分为**启发式指标**（作曲/乐理统计、音频技术指标、需求符合度、创作意图保留度），不是真人审美判断；请结合试听。')
    L.append('> 综合分 = 40% 作曲质量 + 35% 音频质量 + 15% 用户需求符合度 + 10% 原始创作意图保留度；'
             '硬性约束独立于综合分，未通过护栏的候选不会成为默认交付版本。')
    L.append('')
    rel = summary['release']
    sel = summary['selection']
    L.append(f"## 结果")
    L.append('')
    L.append(f"- 发布版本：Engine v{rel}（Director {summary['director_version']}；P2 Composition Critic {summary['composition_version']}；"
             f"音乐评价器 Engine v{summary['engine_version']} / Evaluator {summary['evaluator_version']}）")
    if summary['delivery']:
        d = summary['delivery']
        L.append(f"- **默认交付版本**：`{d['candidate_id']}`（stage `{d['stage']}`，综合分 **{d['composite']:.2f}**）→ `best/`")
        L.append(f"- 原始总谱永久保留：{len(sel['originals'])} 个原始候选（`original/` 为规范原始版本，其余在各自 `candidates/<id>/original-score.json`；全部未被覆盖）")
    else:
        L.append('- **没有可交付候选**：所有候选均未通过护栏/硬性约束；未生成 `best/`，仅保留原始总谱与候选记录。')
    L.append(f"- 候选总数 {sel['total_candidates']}，合格 {sel['eligible_count']}；选择依据：{sel['reason']}")
    L.append(f"- 创作需求：`{summary.get('brief') or '—'}`；时长 {summary['requirements'].get('duration_s')} s；"
             f"编制 {', '.join(summary['requirements'].get('instruments') or []) or '—'}；"
             f"情绪段落 {' → '.join(summary['requirements'].get('moods') or []) or '—'}")
    lk = summary.get('locks')
    if lk:
        L.append(f"- 用户锁定：旋律轨 {lk.get('tracks')}；段落 {lk.get('sections')}；和弦={lk.get('chords')}；"
                 f"乐器 {lk.get('instruments')}（P2 算子跳过 + 候选校验强制；锁定内容在所有候选中保持不变）")
    L.append('')
    L.append('## 权重与硬性约束')
    L.append('')
    w = summary['weights']
    L.append('| 维度 | 权重 | 说明 |')
    L.append('|---|---:|---|')
    L.append(f"| 作曲质量 | {w['composition']:.0%} | P2 作曲分（旋律/和声/主题/叙事/工艺），来自候选总谱 |")
    L.append(f"| 音频质量 | {w['audio']:.0%} | music_critic v2.2 音频 8 项指标，来自实际渲染 |")
    L.append(f"| 用户需求符合度 | {w['compliance']:.0%} | 时长、编制、情绪/能量弧、速度、调式、brief 关键词 |")
    L.append(f"| 创作意图保留 | {w['intent']:.0%} | 相对候选来源原始总谱：主奏轮廓、和声计划、编制/角色、速度/段落、音符保留；原始版本=100 |")
    c = summary['constraints']
    L.append('')
    L.append(f"- 硬性约束：音频相对来源原始下降 ≤ {c['max_audio_drop_total']}；作曲相对来源原始下降 ≤ {c['max_comp_drop']}；"
             f"需求符合度下降 ≤ {c['max_compliance_drop']}；非原始候选意图保留 ≥ {c['min_intent']}；"
             f"P2 结构/音符护栏通过；音频评价通过（三方时长、防刷分 notes/roles/duration 校验）；锁定项不变；"
             f"音频评价失败或异常 → 候选不合格；全部不合格 → 不交付（仅保留原始总谱）。")
    L.append('')
    L.append('## 候选总表')
    L.append('')
    L.append('| 候选 | 阶段 | 来源 | 作曲(40%) | 音频(35%) | 符合度(15%) | 意图(10%) | 综合 | 合格 | 违规/说明 |')
    L.append('|---|---|---|---:|---:|---:|---:|---:|---|---|')
    for r in summary['candidates']:
        aud = r['audio'].get('total')
        aud_s = f'{aud:.2f}' if aud is not None else 'ERR'
        viol = '; '.join(r['violations'])[:110] if r['violations'] else ('原始候选' if r['is_original'] else '—')
        L.append(f"| `{r['id']}` | {r['stage']} | {r['source_id'] or '—'} | {r['composition']['total']:.2f} | {aud_s} | "
                 f"{r['compliance']['score']:.2f} | {r['intent']['score']:.2f} | **{r['composite']:.2f}** | "
                 f"{'✓' if r['eligible'] else '✗'} | {viol} |")
    if summary['skipped']:
        L.append('')
        L.append('跳过/未生成：')
        for sk in summary['skipped']:
            L.append(f"- base `{sk.get('base')}` budget {sk.get('budget')}：{sk.get('reason')}")
    L.append('')
    L.append('## 选择与对比说明')
    L.append('')
    elig = [r for r in summary['candidates'] if r['eligible']]
    if elig:
        best = next((r for r in elig if r['id'] == summary['delivery']['candidate_id']), None)
        if best:
            orig = next((r for r in summary['candidates'] if r['is_original'] and r['canonical']), None)
            if orig:
                L.append(f"- 规范原始版本 `{orig['id']}`：作曲 {orig['composition']['total']:.2f} / 音频 {orig['audio'].get('total', 0):.2f} / "
                         f"符合度 {orig['compliance']['score']:.2f} / 意图 100 → 综合 **{orig['composite']:.2f}**（{'合格' if orig['eligible'] else '不合格'}）")
                L.append(f"- 选定 `{best['id']}`：综合 **{best['composite']:.2f}**，较规范原始版本 {best['composite'] - orig['composite']:+.2f}；"
                         f"作曲 {best['composition']['total'] - orig['composition']['total']:+.2f}，音频 "
                         f"{(best['audio'].get('total') or 0) - (orig['audio'].get('total') or 0):+.2f}，"
                         f"符合度 {best['compliance']['score'] - orig['compliance']['score']:+.2f}，意图 {best['intent']['score']:.1f}/100")
            L.append('- 合格候选按综合分降序（同分优先原始候选/更高作曲、音频、意图）：')
            for r in sorted(elig, key=lambda x: (x['composite'], x['composition']['total'], x['audio'].get('total') or 0,
                                                 x['intent']['score'], 1 if x['is_original'] else 0), reverse=True):
                L.append(f"  - `{r['id']}`：综合 {r['composite']:.2f}（作曲 {r['composition']['total']:.2f}，音频 {r['audio'].get('total', 0):.2f}）")
    else:
        L.append('- 无合格候选；原始总谱已保留，但未通过音频评价等护栏，因此未生成默认交付版本。')
    L.append('')
    L.append('## 逐候选要点')
    L.append('')
    for r in summary['candidates']:
        L.append(f"### `{r['id']}` — {r['stage']}{'（原始候选）' if r['is_original'] else ''}")
        L.append('')
        L.append(f"- 作曲：{r['composition']['total']:.2f}（{', '.join(f'{k} {v:.1f}' for k, v in r['composition']['subscores'].items())}）")
        if r['audio'].get('total') is not None:
            subs = r['audio'].get('subscores') or {}
            L.append(f"- 音频：{r['audio']['total']:.2f}（{', '.join(f'{k} {v:.1f}' for k, v in subs.items())}）；时长校验 {'通过' if r['audio'].get('duration_ok') else '未通过'}")
        else:
            L.append(f"- 音频：评价失败 — {r['audio'].get('error')}")
        L.append(f"- 需求符合度：{r['compliance']['score']:.2f}（{', '.join(f'{k} {v}' for k, v in r['compliance']['components'].items() if k != 'moods')}）")
        if r['is_original']:
            L.append('- 创作意图：100（原始版本）')
        else:
            L.append(f"- 创作意图：{r['intent']['score']:.2f}（{', '.join(f'{k} {v}' for k, v in r['intent']['components'].items())}）")
        if r['p2']:
            p2 = r['p2']
            L.append(f"- P2 音符级审查：{p2.get('edits')} 处修改 / 预算 {p2.get('max_edits')}；结构/音符护栏 {'通过' if p2.get('guardrails', {}).get('structure_ok') and p2.get('guardrails', {}).get('events_ok') else '未通过'}")
        if r['audio_critic']:
            ac = r['audio_critic']
            ag = ac.get('anti_gaming') or {}
            L.append(f"- 音乐 Critic：{len(ac.get('rounds', []))} 轮，baseline {ac.get('baseline_total')} → best {ac.get('best_total')}；"
                     f"防刷分检查 notes/roles/duration={"通过" if (ag.get('notes_unchanged') and ag.get('roles_unchanged') and ag.get('duration_ok')) else "未通过"}")
        if r['locks'].get('enforced'):
            L.append(f"- 用户锁定校验：{'通过' if not r['locks']['violations'] else '未通过 — ' + '; '.join(r['locks']['violations'])}")
        if r['violations']:
            L.append(f"- **不合格原因**：{'; '.join(r['violations'])}")
        L.append('')
    L.append('## 说明与局限')
    L.append('')
    L.append('- 综合分权重（40/35/15/10）是工程选择；改变权重会改变选择。硬性约束（音频/作曲/符合度不得严重回退、意图下限、锁定、护栏）独立生效，防止综合分掩盖单维严重退化。')
    L.append('- 音频分与作曲分都是启发式指标；P2 播放修改可能提高作曲分但降低音频分（见 P2 报告）；Director 用音频硬下限与音频 Critic 优化来约束，但仍不保证真人听感提升。')
    L.append('- 多个原创候选：brief 模式按不同 seed 生成多个原创总谱（每个原始版本均保留）；score 模式以输入总谱为唯一原始版本，按不同 P2 编辑预算派生候选；每个 P2 候选再分为「仅音符审查」与「+音乐 Critic 混音优化」两个阶段候选。')
    L.append('- 需求符合度与创作意图保留都是可解释启发式（情绪→能量/速度/调式映射、主奏轮廓/和声/编制/速度/音符保留），不识别歌词、文化风格、配器色彩等高级语义；请结合试听。')
    L.append('- 用户锁定：`--lock-melody` 锁定指定旋律轨；`--lock-chords` 锁定每小节和弦根音+三和弦；`--lock-sections` 锁定指定段落内容（并保持速度图/段落结构不变）；`--lock-instruments` 锁定编制（可给列表或沿用当前编制）。锁定在 P2 算子层跳过并在每个候选（含音频优化后）重新校验；锁定旋律/和弦时 brief 模式仅从规范原始版本派生候选。')
    L.append('- 音频评价失败/异常：候选标记不合格；原始终保留；若全部候选不合格则不生成 `best/` 且 `ok=false`。历史版本不覆盖，每次输出新目录。')
    L.append('')
    L.append('## 复现')
    L.append('')
    L.append('```sh')
    L.append('# brief → 多候选（不同 seed）→ P2 → 音频 Critic → 综合选择')
    L.append('python3 scripts/music_director.py --brief "dark to hopeful to epic" out-dir --seconds 48 \\')
    L.append('  --instruments violin flute oboe horn viola cello contrabass harp timpani --candidates 2 --engine auto')
    L.append('# 已有原谱：按不同编辑预算派生候选（原谱永久保留）')
    L.append('python3 scripts/music_director.py input-score.json out-dir --candidate-budgets 0.15 0.25 --engine auto')
    L.append('# 锁定旋律/和弦/段落/乐器')
    L.append('python3 scripts/music_director.py input-score.json out-dir --lock-melody lead-1 --lock-chords --lock-sections epic --lock-instruments')
    L.append('```')
    L.append('')
    (out / 'director-report.md').write_text('\n'.join(L))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('score', nargs='?', type=Path, help='existing original score JSON (permanent candidate)')
    ap.add_argument('output', type=Path, help='new output directory')
    ap.add_argument('--brief', help='brief for generating original candidates (required unless score is given)')
    ap.add_argument('--engine', choices=['auto', 'gm', 'vsco', 'vpo', 'synth'])
    ap.add_argument('--seed', type=int, default=1966)
    ap.add_argument('--seconds', type=float)
    ap.add_argument('--bpm', type=int)
    ap.add_argument('--moods', nargs='+')
    ap.add_argument('--instruments', nargs='+')
    ap.add_argument('--candidates', type=int, default=2, help='number of original seeds in brief mode (1..4)')
    ap.add_argument('--candidate-budgets', nargs='+', type=float, default=None,
                    help='P2 edit-budget fractions per base; default: score mode [0.15, 0.25], brief mode [max-edit-fraction]')
    ap.add_argument('--max-edit-fraction', type=float, default=0.2,
                    help='P2 budget for brief mode when --candidate-budgets is not given (default 0.2)')
    ap.add_argument('--p2-rounds', type=int, default=3)
    ap.add_argument('--audio-rounds', type=int, default=2, help='music_critic rounds per optimized candidate (1..4)')
    ap.add_argument('--max-audio-drop-total', type=float, default=3.0,
                    help='hard constraint: candidate audio >= source original audio - this (default 3.0)')
    ap.add_argument('--max-composition-drop', type=float, default=0.5)
    ap.add_argument('--max-compliance-drop', type=float, default=10.0)
    ap.add_argument('--min-intent', type=float, default=40.0)
    ap.add_argument('--lock-melody', nargs='+', default=None)
    ap.add_argument('--lock-chords', action='store_true')
    ap.add_argument('--lock-sections', nargs='+', default=None)
    ap.add_argument('--lock-instruments', nargs='*', default=None)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    if a.score is None and not a.brief:
        ap.error('please provide a score or --brief')
    sc = json.loads(a.score.read_text()) if a.score else None
    locks = dict(tracks=a.lock_melody or [], sections=a.lock_sections or [],
                 chords=bool(a.lock_chords),
                 instruments=(a.lock_instruments if a.lock_instruments is not None else None))
    rep = run_director(brief=a.brief, score=sc, out=a.output, engine=a.engine, seed=a.seed,
                       seconds=a.seconds, bpm=a.bpm, moods=a.moods, instruments=a.instruments,
                       candidates=a.candidates, candidate_budgets=a.candidate_budgets,
                       max_edit_fraction=a.max_edit_fraction, p2_rounds=a.p2_rounds,
                       audio_rounds=a.audio_rounds, locks=locks,
                       max_audio_drop_total=a.max_audio_drop_total,
                       max_comp_drop=a.max_composition_drop,
                       max_compliance_drop=a.max_compliance_drop,
                       min_intent=a.min_intent, verbose=a.verbose)
    print(json.dumps({k: v for k, v in rep.items() if k != 'candidates'}, indent=2, ensure_ascii=False))
    for c in rep['candidates']:
        print(f"  {c['id']}: comp={c['composition']} audio={c['audio']} compliance={c['compliance']} "
              f"intent={c['intent']} composite={c['composite']} eligible={c['eligible']}")
    sys.exit(0 if rep['ok'] else 2)
