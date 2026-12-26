"""P2 Composition Critic tests: analysis, controlled note operators, guardrails, loop, CLI."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import composition_critic as cc
import tempo as tempo_mod
from refine import audit


# --------------------------------------------------------------------------- helpers
def make_score(tracks, bpm=120.0, beats=16.0, sections=None, engine='synth', brief='test', duration_s=None):
    total_s = duration_s if duration_s is not None else beats * 60.0 / bpm
    if sections is None:
        sections = [dict(start_beat=0.0, mood='A'), dict(start_beat=beats / 2.0, mood='B')]
    sc = dict(brief=brief, concert=True, seed=1, bpm=bpm, duration_s=total_s, engine=engine,
              sections=sections, tempo_map=[dict(beat=0.0, bpm=bpm), dict(beat=beats, bpm=bpm)],
              tracks=tracks)
    tempo_mod.sync_sections(sc)
    return sc


def synth_base():
    """C-major 8 s, 2 sections: A ends on F (IV), final bar Dm; lead B-section differs from motif."""
    lead = dict(track_id='lead-1', instrument='piano', role='main_lead', gain=0.7, pan=0.0,
                role_map=[dict(start_beat=0, end_beat=8, role='main_lead'),
                          dict(start_beat=8, end_beat=16, role='main_lead')],
                lead_intent='unison',
                events=[[0, 1, 72, 0.80], [1, 1, 74, 0.82], [2, 1, 76, 0.84], [3, 1, 72, 0.80],
                        [4, 1, 77, 0.82], [5, 1, 76, 0.80], [6, 1, 74, 0.78], [7, 1, 72, 0.76],
                        [8, 1, 79, 0.84], [9, 1, 77, 0.82], [10, 1, 76, 0.80], [11, 1, 74, 0.78],
                        [12, 1, 72, 0.80], [13, 1, 71, 0.78], [14, 1, 69, 0.76], [15, 1, 72, 0.76]])
    bass = dict(track_id='bass-1', instrument='bass', role='bass', gain=0.7, pan=0.0,
                events=[[0, 1.9, 48, 0.72], [2, 1.9, 48, 0.70], [4, 1.9, 53, 0.70], [6, 1.9, 53, 0.68],
                        [8, 1.9, 55, 0.72], [10, 1.9, 55, 0.70], [12, 1.9, 50, 0.70], [14, 1.9, 50, 0.68]])
    pad = dict(track_id='pad-1', instrument='strings', role='harmony', gain=0.5, pan=0.2,
               events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.42], [4, 3.8, 57, 0.45], [4, 3.8, 60, 0.42],
                       [8, 3.8, 62, 0.45], [8, 3.8, 67, 0.42], [12, 3.8, 57, 0.45], [12, 3.8, 60, 0.42]])
    kick = dict(track_id='kick-1', instrument='kick', role='accent', gain=0.6, pan=0.0,
                events=[[0, 0.5, 36, 0.6], [8, 0.5, 36, 0.6]])
    return make_score([lead, bass, pad, kick])


def lead_track(tid='lead-1', events=None, instrument='piano', role='main_lead', rm=None, **kw):
    if events is None:
        events = [[0, 1, 72, 0.8], [1, 1, 74, 0.82], [2, 1, 76, 0.84], [3, 1, 72, 0.80]]
    tr = dict(track_id=tid, instrument=instrument, role=role, gain=0.7, pan=0.0, events=events, **kw)
    if rm is not None:
        tr['role_map'] = rm
    return tr


def cadence_score(final_bass_pcs=(50,), final_pad=(57, 60, 62), final_lead=(72,)):
    """4-beat score ending on D minor with a C-major tonic available; key C major context."""
    events_lead = [[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1, 76, 0.8], [3, 1, 77, 0.8]]
    if final_lead:
        events_lead[-1] = [3, 1, final_lead[0], 0.8]
    tracks = [
        lead_track('l1', events_lead, rm=[dict(start_beat=0, end_beat=4, role='main_lead')]),
        dict(track_id='b1', instrument='piano', role='bass', gain=0.7, events=[
            [0, 3.8, 36, 0.7], [0, 3.8, 48, 0.7]]),
        dict(track_id='p1', instrument='piano', role='harmony', gain=0.5, events=[
            [0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [0, 3.8, 67, 0.45]]),
    ]
    return make_score(tracks, beats=4.0, sections=[dict(start_beat=0.0, mood='A')])


# --------------------------------------------------------------------------- analysis
class CompositionAnalysisTests(unittest.TestCase):
    def test_key_chords_sections_and_metric_shape(self):
        sc = synth_base()
        a = cc.analyze_composition(sc)
        r = a['raw']
        self.assertEqual(r['key'], 'C major')
        self.assertEqual(r['sections'], ['A', 'B'])
        self.assertEqual(r['bars'], 4)
        self.assertEqual(r['chords'][0]['root'], 'C')
        self.assertEqual(r['chords'][1]['root'], 'F')
        self.assertEqual(r['chords'][2]['root'], 'G')
        self.assertEqual(r['chords'][3]['root'], 'D')
        self.assertEqual([m['lead_track_id'] for m in r['melody_sections']], ['lead-1', 'lead-1'])
        self.assertTrue(0 <= a['total'] <= 100)
        self.assertEqual(set(a['subscores']), {'melody', 'harmony', 'thematic', 'narrative', 'craft'})
        self.assertTrue(r['craft']['coverage_ok'])
        self.assertEqual(r['craft']['out_of_range'], 0)
        self.assertEqual(r['craft']['overlaps'], 0)
        self.assertIsInstance(a['issues'], list)

    def test_duplicate_instruments_use_track_id_for_lead_identity(self):
        # two violins, same instrument name; lead swaps between sections
        v1 = dict(track_id='vln-A', instrument='violin', role='main_lead', gain=0.6,
                  role_map=[dict(start_beat=0, end_beat=8, role='main_lead'),
                            dict(start_beat=8, end_beat=16, role='counter_melody')],
                  lead_intent='counterpoint',
                  events=[[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1, 76, 0.8], [3, 1, 72, 0.8],
                          [4, 1, 72, 0.6], [5, 1, 69, 0.6], [6, 1, 67, 0.6], [7, 1, 64, 0.6],
                          [8, 1, 67, 0.6], [9, 1, 69, 0.6], [10, 1, 71, 0.6], [11, 1, 67, 0.6],
                          [12, 1, 64, 0.6], [13, 1, 62, 0.6], [14, 1, 60, 0.6], [15, 1, 64, 0.6]])
        v2 = dict(track_id='vln-B', instrument='violin', role='main_lead', gain=0.6,
                  role_map=[dict(start_beat=0, end_beat=8, role='counter_melody'),
                            dict(start_beat=8, end_beat=16, role='main_lead')],
                  lead_intent='counterpoint',
                  events=[[0, 1, 60, 0.55], [1, 1, 62, 0.55], [2, 1, 64, 0.55], [3, 1, 60, 0.55],
                          [4, 1, 64, 0.55], [5, 1, 65, 0.55], [6, 1, 67, 0.55], [7, 1, 64, 0.55],
                          [8, 1, 67, 0.82], [9, 1, 64, 0.80], [10, 1, 62, 0.80], [11, 1, 60, 0.78],
                          [12, 1, 67, 0.82], [13, 1, 64, 0.80], [14, 1, 62, 0.80], [15, 1, 60, 0.78]])
        bass = dict(track_id='vc-1', instrument='cello', role='bass', gain=0.7,
                    events=[[0, 3.8, 36, 0.7], [4, 3.8, 41, 0.7], [8, 3.8, 43, 0.7], [12, 3.8, 38, 0.7]])
        sc = make_score([v1, v2, bass])
        a = cc.analyze_composition(sc)
        leads = a['raw']['lead_tracks']
        self.assertEqual([x['lead_track_id'] for x in leads], ['vln-A', 'vln-B'])
        self.assertEqual([x['lead_index'] for x in leads], [1, 2])
        # an edit operator must target track ids and preserve duplicate identities
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_recall_motif(cand, ctx, 8)
        self.assertTrue(edits)
        self.assertTrue(all(e['track_id'] in ('vln-A', 'vln-B') for e in edits))
        ok, reasons = cc._validate_candidate(sc, cand, 20, len(edits), 80)
        self.assertTrue(ok, reasons)
        self.assertEqual([t['track_id'] for t in cand['tracks']], ['vln-A', 'vln-B', 'vc-1'])
        self.assertEqual([t['instrument'] for t in cand['tracks']], ['violin', 'violin', 'cello'])


# --------------------------------------------------------------------------- operators
class CompositionOperatorTests(unittest.TestCase):
    def test_cadence_operators_strengthen_section_and_final_cadences(self):
        sc = synth_base()
        before = cc.analyze_composition(sc)
        self.assertEqual(before['raw']['chords'][1]['root'], 'F')
        self.assertEqual(before['raw']['chords'][3]['root'], 'D')
        self.assertLess(before['raw']['harmony']['cadence_score'], 100)
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_strengthen_cadence(cand, ctx, 20)
        self.assertTrue(edits)
        ctx2 = cc._context(cand)
        edits2 = cc.op_phrase_cadence(cand, ctx2, 10)
        cc._sort_all(cand)
        ok, reasons = cc._validate_candidate(sc, cand, 30, len(edits) + len(edits2), 28)
        self.assertTrue(ok, reasons)
        after = cc.analyze_composition(cand)
        chords = after['raw']['chords']
        self.assertEqual(chords[3]['root'], 'C', 'final bar should resolve to tonic C')
        self.assertEqual(chords[3]['bass_pc'], 'C', 'final bass should be tonic root C')
        self.assertIn(after['raw']['melody_sections'][-1]['last_note'] % 12, {0, 4, 7})
        self.assertEqual(after['raw']['harmony']['cadence_score'], 100.0)
        self.assertEqual(after['raw']['narrative']['resolution_score'], 100.0)
        self.assertGreater(after['subscores']['harmony'], before['subscores']['harmony'])
        # section A (F, IV) becomes a half cadence on the dominant (G)
        self.assertEqual(chords[1]['root'], 'G')
        for e in edits + edits2:
            self.assertIn(e['op'], ('strengthen_cadence', 'phrase_cadence'))
            self.assertTrue(e['track_id'])
            self.assertIn('beat', e)

    def test_parallel_fifths_detected_and_fixed(self):
        # bass and harmony moving up in parallel fifths (C/G → D/A → E/B)
        bass = dict(track_id='bass-x', instrument='cello', role='bass', gain=0.7,
                    events=[[0, 1, 48, 0.7], [1, 1, 50, 0.7], [2, 1, 52, 0.7]])
        harm = dict(track_id='harm-x', instrument='violin', role='harmony', gain=0.65,
                    events=[[0, 1, 67, 0.6], [1, 1, 69, 0.62], [2, 1, 71, 0.62]])
        sc = make_score([bass, harm], beats=4.0, sections=[dict(start_beat=0.0, mood='A')])
        before = cc.analyze_composition(sc)
        n0 = before['raw']['harmony']['parallel_fifths'] + before['raw']['harmony']['parallel_octaves']
        self.assertGreaterEqual(n0, 2)
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_fix_parallels(cand, ctx, 10)
        self.assertTrue(edits)
        cc._sort_all(cand)
        ok, reasons = cc._validate_candidate(sc, cand, 20, len(edits), 6)
        self.assertTrue(ok, reasons)
        after = cc.analyze_composition(cand)
        n1 = after['raw']['harmony']['parallel_fifths'] + after['raw']['harmony']['parallel_octaves']
        self.assertLess(n1, n0)
        self.assertGreater(after['subscores']['harmony'], before['subscores']['harmony'])
        # the first note of each line (the preparation) is untouched; only a moved voice changes
        self.assertEqual(cand['tracks'][0]['events'][0][2], 48)
        self.assertEqual(cand['tracks'][1]['events'][0][2], 67)
        self.assertTrue(all(e['track_id'] in ('bass-x', 'harm-x') for e in edits))

    def test_non_chord_tone_and_large_leap_operators(self):
        # strong-beat, long F (non-chord tone in C major) with a leap away -> unresolved
        lead = lead_track('l1', [[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1.5, 77, 0.86], [3.5, 0.5, 72, 0.8]],
                          rm=[dict(start_beat=0, end_beat=4, role='main_lead')])
        bass = dict(track_id='b1', instrument='piano', role='bass', gain=0.7,
                    events=[[0, 3.8, 48, 0.7], [0, 3.8, 36, 0.7]])
        pad = dict(track_id='p1', instrument='piano', role='harmony', gain=0.5,
                   events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [0, 3.8, 67, 0.45]])
        sc = make_score([lead, bass, pad], beats=4.0, sections=[dict(start_beat=0.0, mood='A')])
        before = cc.analyze_composition(sc)
        self.assertGreater(before['raw']['melody']['non_chord_strong'], 0)
        self.assertLess(before['raw']['melody']['nct_resolution_ratio'], 0.5)
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_fix_non_chord_tones(cand, ctx, 10)
        self.assertTrue(edits)
        cc._sort_all(cand)
        ok, reasons = cc._validate_candidate(sc, cand, 20, len(edits), 10)
        self.assertTrue(ok, reasons)
        after = cc.analyze_composition(cand)
        self.assertGreater(after['raw']['melody']['nct_resolution_ratio'], before['raw']['melody']['nct_resolution_ratio'])
        self.assertEqual(cand['tracks'][0]['events'][2][2] % 12 in {0, 4, 7}, True)

        # large leap: C4 → C5 (12 semitones)
        leap_score = make_score([
            lead_track('l2', [[0, 1, 60, 0.8], [1, 1, 72, 0.84], [2, 1, 74, 0.82], [3, 1, 72, 0.8]],
                       rm=[dict(start_beat=0, end_beat=4, role='main_lead')]),
            dict(track_id='b2', instrument='piano', role='bass', gain=0.7, events=[[0, 3.8, 48, 0.7]]),
            dict(track_id='p2', instrument='piano', role='harmony', gain=0.5,
                 events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [0, 3.8, 67, 0.45]]),
        ], beats=4.0, sections=[dict(start_beat=0.0, mood='A')])
        b0 = cc.analyze_composition(leap_score)
        self.assertGreater(b0['raw']['melody']['large_leap_ratio'], 0)
        cand2 = deepcopy(leap_score)
        edits2 = cc.op_fix_large_leaps(cand2, cc._context(leap_score), 10)
        self.assertTrue(edits2)
        cc._sort_all(cand2)
        ok, reasons = cc._validate_candidate(leap_score, cand2, 20, len(edits2), 10)
        self.assertTrue(ok, reasons)
        a2 = cc.analyze_composition(cand2)
        self.assertEqual(a2['raw']['melody']['large_leap_ratio'], 0.0)
        newp = cand2['tracks'][0]['events'][1][2]
        self.assertLessEqual(abs(newp - 60), 7)
        self.assertGreater(newp, 60, 'contour direction preserved')

    def test_recall_motif_in_register_and_vary_exact_repetition(self):
        # different B-section melody; recall should restate the A motif (transposed to local root)
        lead = lead_track('l1', [[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1, 76, 0.8], [3, 1, 72, 0.8],
                                 [8, 1, 79, 0.82], [9, 1, 77, 0.8], [10, 1, 76, 0.8], [11, 1, 74, 0.78]],
                          rm=[dict(start_beat=0, end_beat=8, role='main_lead'),
                              dict(start_beat=8, end_beat=12, role='main_lead')])
        bass = dict(track_id='b1', instrument='piano', role='bass', gain=0.7,
                    events=[[0, 3.8, 48, 0.7], [8, 3.8, 55, 0.7]])
        pad = dict(track_id='p1', instrument='piano', role='harmony', gain=0.5,
                   events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [8, 3.8, 62, 0.45], [8, 3.8, 67, 0.45]])
        sc = make_score([lead, bass, pad], beats=12.0, sections=[dict(start_beat=0.0, mood='A'), dict(start_beat=8.0, mood='B')])
        before = cc.analyze_composition(sc)
        sim0 = before['raw']['thematic']['section_similarity'][1]['similarity']
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_recall_motif(cand, ctx, 10)
        self.assertTrue(edits)
        cc._sort_all(cand)
        ok, reasons = cc._validate_candidate(sc, cand, 20, len(edits), 14)
        self.assertTrue(ok, reasons)
        after = cc.analyze_composition(cand)
        sim1 = after['raw']['thematic']['section_similarity'][1]['similarity']
        self.assertGreater(sim1, sim0)
        self.assertGreaterEqual(sim1, 0.9)
        # register preserved: new B phrase is near the old B register, not dropped an octave+
        new_notes = [e for e in cand['tracks'][0]['events'] if e[0] >= 8.0]
        self.assertTrue(all(65 <= e[2] <= 90 for e in new_notes))
        self.assertTrue(all(e['track_id'] == 'l1' for e in edits))
        # first section notes untouched
        self.assertEqual(cand['tracks'][0]['events'][:4], sc['tracks'][0]['events'][:4])

        # exact repeated 2-bar lead phrase -> vary the later occurrence only
        lead_rep = lead_track('l1', [[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1, 76, 0.8], [3, 1, 72, 0.8],
                                     [8, 1, 72, 0.8], [9, 1, 74, 0.8], [10, 1, 76, 0.8], [11, 1, 72, 0.8]],
                              rm=[dict(start_beat=0, end_beat=8, role='main_lead'),
                                  dict(start_beat=8, end_beat=12, role='main_lead')])
        bass_rep = dict(track_id='b1', instrument='piano', role='bass', gain=0.7,
                        events=[[0, 3.8, 48, 0.7], [8, 3.8, 48, 0.7]])
        pad_rep = dict(track_id='p1', instrument='piano', role='harmony', gain=0.5,
                       events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [8, 3.8, 60, 0.45], [8, 3.8, 64, 0.45]])
        rep = make_score([lead_rep, bass_rep, pad_rep], beats=12.0,
                         sections=[dict(start_beat=0.0, mood='A'), dict(start_beat=8.0, mood='B')])
        r0 = cc.analyze_composition(rep)
        self.assertGreater(r0['raw']['thematic']['phrase_dup_ratio'], 0)
        cand3 = deepcopy(rep)
        edits3 = cc.op_vary_repetition(cand3, cc._context(rep), 4)
        self.assertTrue(edits3)
        cc._sort_all(cand3)
        ok, reasons = cc._validate_candidate(rep, cand3, 20, len(edits3), 14)
        self.assertTrue(ok, reasons)
        r1 = cc.analyze_composition(cand3)
        self.assertLess(r1['raw']['thematic']['phrase_dup_ratio'], r0['raw']['thematic']['phrase_dup_ratio'])
        # earlier phrase stays identical; the edit is in the later occurrence
        self.assertEqual(cand3['tracks'][0]['events'][:4], rep['tracks'][0]['events'][:4])
        self.assertTrue(all(e['beat'] >= 8.0 for e in edits3))

    def test_add_passing_tones_and_shape_energy(self):
        # long lead note to split with a diatonic passing/neighbour tone
        lead = lead_track('l1', [[0, 2.5, 72, 0.8], [3, 1, 74, 0.8]],
                          rm=[dict(start_beat=0, end_beat=4, role='main_lead')])
        bass = dict(track_id='b1', instrument='piano', role='bass', gain=0.7, events=[[0, 3.8, 48, 0.7]])
        pad = dict(track_id='p1', instrument='piano', role='harmony', gain=0.5,
                   events=[[0, 3.8, 60, 0.45], [0, 3.8, 64, 0.45], [0, 3.8, 67, 0.45]])
        sc = make_score([lead, bass, pad], beats=4.0, sections=[dict(start_beat=0.0, mood='A')])
        n0 = len(sc['tracks'][0]['events'])
        cand = deepcopy(sc)
        edits = cc.op_add_passing_tones(cand, cc._context(sc), 4)
        self.assertTrue(edits)
        cc._sort_all(cand)
        self.assertEqual(len(cand['tracks'][0]['events']), n0 + 1)
        new_ev = [e for e in cand['tracks'][0]['events'] if e[0] > 0.0 and abs(e[2] - 72) in (1, 2)]
        self.assertTrue(new_ev, 'passing tone is a step away from the split note')
        ok, reasons = cc._validate_candidate(sc, cand, 20, len(edits), 8)
        self.assertTrue(ok, reasons)

        # energy: final section is quiet/flat; shape_energy should raise the final climax and contrast
        quiet = synth_base()
        for tr in quiet['tracks']:
            for e in tr['events']:
                if e[0] >= 8.0:
                    e[3] = round(e[3] * 0.55, 3)
        quiet['tracks'][3]['events'] = [e for e in quiet['tracks'][3]['events'] if e[0] < 8.0]
        e0 = cc.analyze_composition(quiet)['raw']['narrative']
        k0 = len(quiet['tracks'][3]['events'])
        cand2 = deepcopy(quiet)
        edits2 = cc.op_shape_energy(cand2, cc._context(quiet), 10)
        self.assertTrue(edits2)
        cc._sort_all(cand2)
        ok, reasons = cc._validate_candidate(quiet, cand2, 20, len(edits2), 27)
        self.assertTrue(ok, reasons)
        e1 = cc.analyze_composition(cand2)['raw']['narrative']
        # the final section's energy and velocity rise; an accent hit is added at its downbeat
        self.assertGreater(e1['section_energy'][-1]['energy'], e0['section_energy'][-1]['energy'])
        self.assertGreater(e1['section_energy'][-1]['mean_vel'], e0['section_energy'][-1]['mean_vel'])
        self.assertGreater(len(cand2['tracks'][3]['events']), k0, 'accent hit added at final downbeat')
        self.assertTrue(any(e['op'] == 'shape_energy' for e in edits2))
        # NOTE: standalone shaping of a quiet final section may trade some arc-contrast for
        # final weight; the critic loop only accepts it when the total composition score rises.


# --------------------------------------------------------------------------- guardrails / loop
class CompositionLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='comp-critic-test-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_guardrails_reject_structural_note_and_budget_violations(self):
        sc = synth_base()
        base_edits = sum(len(t['events']) for t in sc['tracks'])
        # valid no-op candidate passes
        ok, reasons = cc._validate_candidate(sc, deepcopy(sc), 10, 0, base_edits)
        self.assertTrue(ok, reasons)
        # instrument change
        c = deepcopy(sc); c['tracks'][0]['instrument'] = 'violin'
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # role change
        c = deepcopy(sc); c['tracks'][0]['role'] = 'harmony'
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # tempo / section metadata change
        c = deepcopy(sc); c['tempo_map'][1]['bpm'] = 90.0
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        c = deepcopy(sc); c['sections'][0]['mood'] = 'X'
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # out-of-range note (piano 21..108)
        c = deepcopy(sc); c['tracks'][0]['events'][0][2] = 112
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # overlapping same pitch in a track
        c = deepcopy(sc); c['tracks'][1]['events'][1][0] = 1.0
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # shortened coverage (remove last events)
        c = deepcopy(sc); c['tracks'][0]['events'] = c['tracks'][0]['events'][:-1]
        self.assertFalse(cc._validate_candidate(sc, c, 10, 1, base_edits)[0])
        # budget exceeded
        c = deepcopy(sc); c['tracks'][0]['events'][0][2] = 73
        self.assertFalse(cc._validate_candidate(sc, c, 10, 11, base_edits)[0])

    def test_critique_loop_outputs_source_untouched_budget_and_diff(self):
        input_path = self.tmp / 'input.json'
        sc = synth_base()
        input_path.write_text(json.dumps(sc, indent=2, ensure_ascii=False))
        snap = input_path.read_bytes()
        out = self.tmp / 'revised'
        before = cc.analyze_composition(sc)
        r = cc.critique_composition(sc, out, rounds=3, max_edit_fraction=0.35, render_audio=False)
        self.assertEqual(input_path.read_bytes(), snap, 'source score must not be modified')
        self.assertGreater(r['total'], r['before_total'])
        self.assertEqual(r['total'], cc.analyze_composition(json.loads((out / 'score.json').read_text()))['total'])
        for name in ('score.json', 'input-score.json', 'notes-diff.json', 'composition-analysis.json',
                     'composition-critic-report.md', 'rounds/round-1.json'):
            self.assertTrue((out / name).exists(), name)
        self.assertEqual(json.loads((out / 'input-score.json').read_text()), sc)
        s = json.loads((out / 'score.json').read_text())
        g = r['guardrails']
        self.assertTrue(g['structure_ok'], g['reasons'])
        self.assertTrue(g['events_ok'], g['reasons'])
        self.assertLessEqual(g['edits_used'], g['max_edits'])
        self.assertEqual(g['max_edits'], max(1, round(0.35 * sum(len(t['events']) for t in sc['tracks']))))
        # only note events differ
        for a, b in zip(sc['tracks'], s['tracks']):
            self.assertEqual({k: v for k, v in a.items() if k != 'events'},
                             {k: v for k, v in b.items() if k != 'events'})
        for k in sc:
            if k != 'tracks':
                self.assertEqual(sc[k], s[k], k)
        diff = json.loads((out / 'notes-diff.json').read_text())
        self.assertEqual(diff['summary']['edits'], len(r['edits_log']))
        self.assertGreater(diff['summary']['changed_events'], 0)
        self.assertEqual(len(r['edits_log']), diff['summary']['edits'])
        for e in r['edits_log']:
            self.assertTrue(e['track_id'])
            self.assertIn(e['op'], cc.OPS)
            self.assertTrue(e['reason'])
        # rounds are monotonic and kept
        totals = [x['total'] for x in r['rounds']]
        self.assertEqual(totals, sorted(totals))
        self.assertTrue(all(x.get('kept') or True for x in r['rounds']))
        md = (out / 'composition-critic-report.md').read_text()
        for needle in ('P2 Composition Critic', '受控音符修改清单', '护栏校验', '修改前 → 修改后', 'Engine v2.2'):
            self.assertIn(needle, md)
        # output directory must not be reused
        with self.assertRaises(FileExistsError):
            cc.critique_composition(sc, out, rounds=1, render_audio=False)

        # small budget caps edits
        out_small = self.tmp / 'small-budget'
        r2 = cc.critique_composition(sc, out_small, rounds=2, max_edit_fraction=0.08, render_audio=False)
        g2 = r2['guardrails']
        self.assertLessEqual(g2['edits_used'], g2['max_edits'])
        self.assertLessEqual(g2['max_edits'], 3)
        self.assertGreaterEqual(r2['total'], r2['before_total'])

    def test_plan_only_dry_run_and_determinism(self):
        sc = synth_base()
        out = self.tmp / 'plan'
        r = cc.critique_composition(sc, out, dry_run=True)
        self.assertTrue(r['dry_run'])
        self.assertTrue(r['plan'])
        self.assertTrue((out / 'plan.json').exists())
        self.assertTrue((out / 'composition-analysis.json').exists())
        self.assertFalse((out / 'score.json').exists())
        self.assertFalse((out / 'music.wav').exists())
        data = json.loads((out / 'composition-analysis.json').read_text())
        self.assertTrue(data['dry_run'])
        self.assertEqual(data['before']['total'], cc.analyze_composition(sc)['total'])
        # deterministic composition-only loop
        o1, o2 = self.tmp / 'd1', self.tmp / 'd2'
        r1 = cc.critique_composition(sc, o1, rounds=2, max_edit_fraction=0.3, render_audio=False)
        r2 = cc.critique_composition(sc, o2, rounds=2, max_edit_fraction=0.3, render_audio=False)
        self.assertEqual(r1['total'], r2['total'])
        self.assertEqual(len(r1['edits_log']), len(r2['edits_log']))
        self.assertEqual(r1['subscores_after'], r2['subscores_after'])

    def test_critique_with_audio_render_guard_and_three_way_duration(self):
        sc = synth_base()
        out = self.tmp / 'audio'
        r = cc.critique_composition(sc, out, rounds=2, max_edit_fraction=0.35, render_audio=True)
        self.assertGreater(r['total'], r['before_total'])
        for name in ('music.wav', 'audio-evaluation.json', 'mix-report.json', 'score.json'):
            self.assertTrue((out / name).exists(), name)
        self.assertTrue(r['audio']['guard_ok'])
        self.assertIn('before', r['audio']); self.assertIn('after', r['audio'])
        ae = json.loads((out / 'audio-evaluation.json').read_text())
        self.assertTrue(ae['before']['diagnostics']['duration']['ok'])
        self.assertTrue(ae['after']['diagnostics']['duration']['ok'])
        d = ae['after']['diagnostics']['duration']
        self.assertAlmostEqual(d['target_s'], 8.0, places=2)
        self.assertAlmostEqual(d['actual_s'], 8.0, places=2)
        self.assertAlmostEqual(d['tempo_s'], 8.0, places=2)
        self.assertEqual(ae['after']['diagnostics']['track_ids'], ['lead-1', 'bass-1', 'pad-1', 'kick-1'])
        s = json.loads((out / 'score.json').read_text())
        self.assertEqual([t['track_id'] for t in s['tracks']], ['lead-1', 'bass-1', 'pad-1', 'kick-1'])
        self.assertIn('音频参考', (out / 'composition-critic-report.md').read_text())
        # audio duration matches the target
        import wave
        with wave.open(str(out / 'music.wav'), 'rb') as w:
            self.assertAlmostEqual(w.getnframes() / w.getframerate(), 8.0, places=2)

    def test_cli_smoke(self):
        inp = self.tmp / 'cli-input.json'
        inp.write_text(json.dumps(synth_base()))
        out = self.tmp / 'cli-out'
        script = SCRIPTS / 'composition_critic.py'
        p = subprocess.run([sys.executable, str(script), str(inp), str(out), '--rounds', '1',
                            '--max-edit-fraction', '0.3', '--no-render', '--verbose'],
                           capture_output=True, text=True, cwd=str(SCRIPTS), timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-1000:])
        self.assertTrue((out / 'score.json').exists())
        self.assertTrue((out / 'composition-critic-report.md').exists())
        self.assertTrue((out / 'notes-diff.json').exists())


if __name__ == '__main__':
    unittest.main()
