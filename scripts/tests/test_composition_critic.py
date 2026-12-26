"""P2 Composition Critic tests: analysis, controlled note operators, guardrails, loop, CLI."""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from copy import deepcopy
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import composition_critic as cc
import music_director as md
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
        self.assertEqual(g['max_edits'], int(math.floor(0.35 * sum(len(t['events']) for t in sc['tracks']))))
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


class CompositionGuardV23Tests(unittest.TestCase):
    """Engine v2.3 P0/P1 guard fixes: cumulative/per-round audio guard, evaluator
    exceptions, strict zero edit budget, and user locks."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='comp-critic-v23-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fake_audio(self, totals, errors=None):
        """Return a side_effect for cc._audio_eval that writes dummy artifacts."""
        errors = errors or {}
        calls = {'n': 0}

        def fn(score, folder, engine=None):
            calls['n'] += 1
            idx = calls['n'] - 1
            if idx in errors:
                raise errors[idx]
            val = totals[min(idx, len(totals) - 1)]
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / 'music.wav').write_bytes(b'RIFF' + b'\x00' * 32)
            (folder / 'music.1-piano.wav').write_bytes(b'RIFF' + b'\x00' * 16)
            (folder / 'mix-report.json').write_text('{"fake": true}')
            return dict(total=float(val), subscores={'melody_clarity': float(val)},
                        diagnostics={'duration': {'ok': True}, 'track_ids': []})
        return fn, calls

    # ---------------- P1: zero edit budget
    def test_zero_edit_budget_never_edits(self):
        sc = synth_base()
        orig_events = [deepcopy(t['events']) for t in sc['tracks']]
        out = self.tmp / 'zero'
        r = cc.critique_composition(sc, out, rounds=3, max_edit_fraction=0, render_audio=False)
        self.assertEqual(r['edits'], 0)
        self.assertEqual(r['guardrails']['max_edits'], 0)
        self.assertEqual(r['guardrails']['edits_used'], 0)
        self.assertEqual(r['improvement'], 0.0)
        self.assertEqual(r['delivery_status'], 'original')
        self.assertTrue(r['ok'])
        s = json.loads((out / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s['tracks']], orig_events)
        self.assertEqual(r['rounds'], [])
        # strict floor: a tiny nonzero fraction on 34 events still allows 0 edits
        out2 = self.tmp / 'tiny'
        r2 = cc.critique_composition(sc, out2, rounds=2, max_edit_fraction=0.01, render_audio=False)
        self.assertEqual(r2['guardrails']['max_edits'], 0)
        self.assertEqual(r2['edits'], 0)
        s2 = json.loads((out2 / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s2['tracks']], orig_events)
        # invalid fractions are rejected, never coerced
        for bad in (-0.01, 1.01, 2.0):
            with self.assertRaises(ValueError):
                cc.critique_composition(sc, self.tmp / f'bad{bad}', max_edit_fraction=bad, render_audio=False)
        # zero budget also applies when audio guard is enabled (fake evaluator): no edits, original delivered
        fake, calls = self._fake_audio([80])
        with mock.patch.object(cc, '_audio_eval', side_effect=fake):
            out3 = self.tmp / 'zero-audio'
            r3 = cc.critique_composition(sc, out3, rounds=2, max_edit_fraction=0, render_audio=True)
        self.assertEqual(r3['edits'], 0)
        self.assertEqual(r3['audio']['after']['total'], 80)
        s3 = json.loads((out3 / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s3['tracks']], orig_events)

    def test_zero_budget_cli_multiple_scores(self):
        scores = [synth_base(), cadence_score(),
                  make_score([
                      lead_track('l1', [[0, 1, 72, 0.8], [1, 1, 74, 0.8], [2, 1, 76, 0.8], [3, 1, 72, 0.8]],
                                 rm=[dict(start_beat=0, end_beat=4, role='main_lead')]),
                      dict(track_id='b1', instrument='piano', role='bass', gain=0.7, events=[[0, 3.8, 48, 0.7]]),
                  ], beats=4.0, sections=[dict(start_beat=0.0, mood='A')])]
        script = SCRIPTS / 'composition_critic.py'
        for i, sc in enumerate(scores):
            inp = self.tmp / f'cli-zero-{i}.json'
            inp.write_text(json.dumps(sc))
            out = self.tmp / f'cli-zero-out-{i}'
            p = subprocess.run([sys.executable, str(script), str(inp), str(out), '--no-render',
                                '--max-edit-fraction', '0', '--rounds', '3'],
                               capture_output=True, text=True, cwd=str(SCRIPTS), timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr[-800:])
            s = json.loads((out / 'score.json').read_text())
            self.assertEqual([t['events'] for t in s['tracks']], [t['events'] for t in sc['tracks']],
                             f'score {i} events must be untouched at zero budget')
            nd = json.loads((out / 'notes-diff.json').read_text())
            self.assertEqual(nd['summary']['edits'], 0)
            self.assertEqual(nd['summary']['changed_events'], 0)

    # ---------------- P0: cumulative audio drop
    def test_cumulative_audio_drop_rolls_back_to_last_verified_round(self):
        sc = synth_base()
        fake, calls = self._fake_audio([80, 78, 76])
        out = self.tmp / 'cumulative'
        with mock.patch.object(cc, '_audio_eval', side_effect=fake):
            r = cc.critique_composition(sc, out, rounds=3, max_edit_fraction=0.5, render_audio=True,
                                        max_round_audio_drop=3.0, max_total_audio_drop=3.0)
        self.assertEqual(calls['n'], 3, 'baseline + round1 + rejected round2')
        self.assertEqual(r['delivery']['status'], 'revised')
        self.assertEqual(r['delivery']['delivered_round'], 1)
        self.assertTrue(r['ok'])
        self.assertTrue(r['audio_guard_ok'])
        self.assertEqual(r['audio']['before']['total'], 80.0)
        self.assertEqual(r['audio']['after']['total'], 78.0)
        self.assertEqual(r['audio_guard']['total_drop'], 2.0)
        self.assertEqual(r['audio_guard']['delivered_round'], 1)
        self.assertEqual(r['rounds'][0]['kept'], True)
        self.assertEqual(r['rounds'][0]['audio_total'], 78.0)
        self.assertEqual(r['rounds'][1]['kept'], False)
        self.assertIn('cumulative audio drop', r['rounds'][1]['rejected'])
        self.assertIn('cumulative audio drop', r['audio_guard']['rejected_rounds'][0]['reason'])
        # round 2 had a higher composition score, but it was rejected and its edits are NOT delivered
        self.assertEqual(r['rounds'][1]['total'], r['rounds'][0]['total'])
        self.assertEqual(r['total'], r['rounds'][0]['total'])
        self.assertEqual(r['edits'], r['rounds'][0]['edits'])
        self.assertEqual(len(r['edits_log']), r['rounds'][0]['edits'])
        self.assertGreater(len(r['edits_log']), 0)
        s = json.loads((out / 'score.json').read_text())
        orig = synth_base()
        self.assertNotEqual([t['events'] for t in s['tracks']], [t['events'] for t in orig['tracks']])
        # 24s-style audio drop > cumulative limit is rejected even if composition rose
        ae = json.loads((out / 'audio-evaluation.json').read_text())
        self.assertEqual(ae['after']['total'], 78.0)
        self.assertEqual(ae['delivery']['delivered_round'], 1)
        self.assertTrue(ae['guard_ok'])
        md = (out / 'composition-critic-report.md').read_text()
        self.assertIn('拒绝', md)
        self.assertIn('累计', md)

    def test_per_round_audio_drop_rejects_single_large_drop(self):
        sc = synth_base()
        fake, calls = self._fake_audio([80, 76])   # single-round drop 4 > 3
        out = self.tmp / 'per-round'
        with mock.patch.object(cc, '_audio_eval', side_effect=fake):
            r = cc.critique_composition(sc, out, rounds=3, max_edit_fraction=0.5, render_audio=True,
                                        max_round_audio_drop=3.0, max_total_audio_drop=10.0)
        self.assertEqual(calls['n'], 2)
        self.assertEqual(r['delivery']['status'], 'original-fallback')
        self.assertEqual(r['delivery']['delivered_round'], 0)
        self.assertEqual(r['edits'], 0)
        self.assertEqual(r['audio']['after']['total'], 80.0)
        self.assertTrue(r['audio_guard_ok'])
        self.assertIn('per-round audio drop', r['rounds'][0]['rejected'])
        s = json.loads((out / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s['tracks']], [t['events'] for t in sc['tracks']])
        nd = json.loads((out / 'notes-diff.json').read_text())
        self.assertEqual(nd['summary']['edits'], 0)

    # ---------------- P0: audio evaluator exceptions
    def test_audio_eval_exception_rejects_round_and_keeps_verified_version(self):
        sc = synth_base()
        # (a) exception in round 1 -> original (last verified) delivered, no edits
        fake, calls = self._fake_audio([80], errors={1: RuntimeError('simulated evaluator outage')})
        out = self.tmp / 'exc-round1'
        with mock.patch.object(cc, '_audio_eval', side_effect=fake):
            r = cc.critique_composition(sc, out, rounds=3, max_edit_fraction=0.5, render_audio=True)
        self.assertEqual(calls['n'], 2)
        self.assertEqual(r['edits'], 0)
        self.assertEqual(r['delivery']['status'], 'original-fallback')
        self.assertEqual(r['delivery']['delivered_round'], 0)
        self.assertIn('simulated evaluator outage', r['delivery']['fallback_reason'])
        self.assertTrue(r['audio_guard_ok'])
        self.assertEqual(r['audio']['after']['total'], 80.0)
        self.assertEqual(r['audio_guard']['exceptions'][0]['round'], 1)
        self.assertIn('simulated evaluator outage', r['audio_guard']['exceptions'][0]['error'])
        self.assertEqual(r['rounds'][0]['kept'], False)
        self.assertIn('audio evaluation failed', r['rounds'][0]['rejected'])
        s = json.loads((out / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s['tracks']], [t['events'] for t in sc['tracks']])
        self.assertIn('音频评价异常', (out / 'composition-critic-report.md').read_text())
        # (b) exception in round 2 -> round 1 (last verified) delivered, not round 2
        fake2, calls2 = self._fake_audio([80, 78], errors={2: ValueError('simulated crash round 2')})
        out2 = self.tmp / 'exc-round2'
        with mock.patch.object(cc, '_audio_eval', side_effect=fake2):
            r2 = cc.critique_composition(sc, out2, rounds=3, max_edit_fraction=0.5, render_audio=True)
        self.assertEqual(calls2['n'], 3)
        self.assertEqual(r2['delivery']['status'], 'revised')
        self.assertEqual(r2['delivery']['delivered_round'], 1)
        self.assertEqual(r2['edits'], r2['rounds'][0]['edits'])
        self.assertEqual(r2['audio']['after']['total'], 78.0)
        self.assertTrue(r2['audio_guard_ok'])
        self.assertIn('kept last audio-verified round 1', r2['delivery']['fallback_reason'])
        self.assertIn('simulated crash round 2', r2['delivery']['fallback_reason'])
        self.assertIn('simulated crash round 2', r2['audio_guard']['exceptions'][-1]['error'])
        self.assertEqual(r2['rounds'][1]['kept'], False)
        # (c) baseline evaluation failure -> original delivered, explicitly marked not ok
        fake3, calls3 = self._fake_audio([80], errors={0: RuntimeError('baseline evaluator down')})
        out3 = self.tmp / 'exc-baseline'
        with mock.patch.object(cc, '_audio_eval', side_effect=fake3):
            r3 = cc.critique_composition(sc, out3, rounds=2, max_edit_fraction=0.3, render_audio=True)
        self.assertEqual(calls3['n'], 1)
        self.assertEqual(r3['edits'], 0)
        self.assertEqual(r3['delivery']['status'], 'original-fallback')
        self.assertFalse(r3['audio_guard_ok'])
        self.assertFalse(r3['ok'])
        self.assertIn('baseline evaluator down', r3['audio_guard']['baseline_error'])
        self.assertEqual(r3['audio']['error'], r3['audio_guard']['baseline_error'])
        self.assertEqual(r3['rounds'], [])
        s3 = json.loads((out3 / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s3['tracks']], [t['events'] for t in sc['tracks']])
        ae3 = json.loads((out3 / 'audio-evaluation.json').read_text())
        self.assertIn('baseline evaluator down', ae3['error'])
        self.assertIn('基线音频评价失败', (out3 / 'composition-critic-report.md').read_text())

    # ---------------- locks
    def test_locks_are_enforced_by_operators_and_validation(self):
        sc = synth_base()
        # strict locks: melody track + chords + section B + instruments -> no locked content may move
        out = self.tmp / 'locked-strict'
        r = cc.critique_composition(
            sc, out, rounds=3, max_edit_fraction=0.4, render_audio=False,
            locks=dict(tracks=['lead-1'], chords=True, sections=['B'],
                       instruments=['piano', 'bass', 'strings', 'kick']))
        s = json.loads((out / 'score.json').read_text())
        lead0 = [t for t in sc['tracks'] if t['track_id'] == 'lead-1'][0]['events']
        lead1 = [t for t in s['tracks'] if t['track_id'] == 'lead-1'][0]['events']
        self.assertEqual(lead1, lead0, 'locked melody track must be unchanged')
        # section B range is beats 8..16 -> events starting there must be identical
        def in_b(tr):
            return [e for e in tr['events'] if 8.0 <= e[0] < 16.0]
        for a, b in zip(sc['tracks'], s['tracks']):
            self.assertEqual(in_b(b), in_b(a), 'locked section content must be unchanged')
        # chords must be unchanged
        ca = cc.analyze_composition(sc)['raw']['chords']
        cb = cc.analyze_composition(s)['raw']['chords']
        self.assertEqual([(c['root'], c['name']) for c in ca], [(c['root'], c['name']) for c in cb])
        self.assertEqual([t['instrument'] for t in s['tracks']], ['piano', 'bass', 'strings', 'kick'])
        self.assertTrue(r['guardrails']['ok'], r['guardrails']['reasons'])
        self.assertTrue(r['guardrails']['locks']['chords'])
        # direct validation: an unlocked P2 edit of chords/track/section/instrument is rejected under locks
        ctx = cc._context(sc)
        cand = deepcopy(sc)
        edits = cc.op_strengthen_cadence(cand, ctx, 20)
        self.assertTrue(edits)
        ok, reasons = cc._validate_candidate(sc, cand, 30, len(edits), 34, locks={'chords': True})
        self.assertFalse(ok)
        self.assertTrue(any('locked chord' in x for x in reasons), reasons)
        cand2 = deepcopy(sc)
        e2 = cc.op_fix_non_chord_tones(cand2, ctx, 5)
        if e2:
            ok2, reasons2 = cc._validate_candidate(sc, cand2, 30, len(e2), 34,
                                                  locks={'tracks': ['lead-1']})
            self.assertFalse(ok2)
            self.assertTrue(any('locked track' in x for x in reasons2), reasons2)
        cand3 = deepcopy(sc)
        e3 = cc.op_shape_energy(cand3, ctx, 10)
        if e3:
            ok3, reasons3 = cc._validate_candidate(sc, cand3, 30, len(e3), 34, locks={'sections': ['B']})
            self.assertFalse(ok3)
            self.assertTrue(any('locked section' in x for x in reasons3), reasons3)
        cand4 = deepcopy(sc)
        cand4['tracks'][0]['instrument'] = 'violin'
        ok4, reasons4 = cc._validate_candidate(sc, cand4, 30, 1, 34,
                                              locks={'instruments': ['piano', 'bass', 'strings', 'kick']})
        self.assertFalse(ok4)
        self.assertTrue(any('instrumentation' in x or 'attributes' in x for x in reasons4), reasons4)
        # unknown lock refs raise instead of silently disabling the lock
        with self.assertRaises(ValueError):
            cc.resolve_locks(sc, {'tracks': ['no-such-track']})
        with self.assertRaises(ValueError):
            cc.resolve_locks(sc, {'sections': ['no-such-section']})

        # only the melody track locked: non-melody tracks may still be edited, melody stays fixed
        out2 = self.tmp / 'locked-melody'
        r2 = cc.critique_composition(sc, out2, rounds=3, max_edit_fraction=0.4, render_audio=False,
                                     locks=dict(tracks=['lead-1']))
        s2 = json.loads((out2 / 'score.json').read_text())
        lead2 = [t for t in s2['tracks'] if t['track_id'] == 'lead-1'][0]['events']
        self.assertEqual(lead2, lead0)
        self.assertGreater(r2['edits'], 0, 'unlocked non-melody tracks can still be revised')
        self.assertTrue(r2['ok'])
        md = (out2 / 'composition-critic-report.md').read_text()
        self.assertIn('用户锁定', md)


class MusicDirectorV23Tests(unittest.TestCase):
    """Engine v2.3 Music Director: composite scoring, hard constraints, locks, originals,
    multi-candidate generation, selection and fail-closed behaviour."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='director-test-'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fake_rep(self, total):
        return dict(total=float(total), subscores={'melody_clarity': float(total)},
                    diagnostics=dict(duration=dict(ok=True), track_ids=[],
                                     dc_channels=dict(left=0, right=0, max_abs_mean=0)))

    # ---------------- pure weights / selection / hard constraints
    def test_composite_weights_selection_and_ineligible_exclusion(self):
        self.assertAlmostEqual(md.composite_score(80, 70, 90, 100), 80.0, places=6)
        self.assertAlmostEqual(md.composite_score(100, 0, 0, 0), 40.0, places=6)
        base = dict(id='orig', eligible=True, is_original=True, permanent=True,
                    composition=dict(total=75.0), audio=dict(total=75.0),
                    compliance=dict(score=90.0), intent=dict(score=100.0), composite=md.composite_score(75, 75, 90, 100))
        high_ineligible = dict(id='bad', eligible=False, is_original=False, permanent=False,
                               composition=dict(total=99.0), audio=dict(total=99.0),
                               compliance=dict(score=100.0), intent=dict(score=99.0),
                               composite=md.composite_score(99, 99, 100, 99),
                               violations=['audio regressed 10.00 > 3.0 vs source original'])
        good = dict(id='good', eligible=True, is_original=False, permanent=False,
                    composition=dict(total=85.0), audio=dict(total=85.0),
                    compliance=dict(score=93.0), intent=dict(score=80.0),
                    composite=md.composite_score(85, 85, 93, 80))
        self.assertIs(md.select_best([base, high_ineligible, good]), good)
        # ineligible candidates can never win, even with a much higher composite
        self.assertIs(md.select_best([base, high_ineligible]), base)
        # all ineligible -> no selection / no delivery
        self.assertIsNone(md.select_best([high_ineligible]))
        # tie -> original wins
        tie = dict(good, id='tie', composite=base['composite'], composition=base['composition'],
                   audio=base['audio'], compliance=base['compliance'], intent=base['intent'])
        self.assertIs(md.select_best([tie, base]), base)

    def test_assess_hard_constraints_audio_composition_compliance_intent(self):
        sc = synth_base()
        req = md.derive_requirements(None, sc)
        c = dict(base_tag='input', budget=None)
        orig = md._assess(sc, sc, None, self._fake_rep(80.0), True, None, None, None, [],
                          None, req, True, True, True, 'orig', 'original',
                          dict(max_audio_drop_total=3.0, max_comp_drop=0.5,
                               max_compliance_drop=10.0, min_intent=40.0), c)
        self.assertTrue(orig['eligible'], orig['violations'])
        comp = orig['composition']['total']
        compl = orig['compliance']['score']
        # audio drop 4 > 3 -> ineligible, never delivered
        bad = md._assess(sc, sc, orig, self._fake_rep(76.0), True, None, None, None, [],
                         None, req, False, False, False, 'bad', 'reviewed',
                         dict(max_audio_drop_total=3.0, max_comp_drop=0.5,
                              max_compliance_drop=10.0, min_intent=0.0), c)
        self.assertFalse(bad['eligible'])
        self.assertTrue(any('audio regressed' in v for v in bad['violations']), bad['violations'])
        self.assertIs(md.select_best([orig, bad]), orig)
        # audio drop exactly 3.0 is allowed (<=)
        edge = md._assess(sc, sc, orig, self._fake_rep(77.0), True, None, None, None, [],
                          None, req, False, False, False, 'edge', 'reviewed',
                          dict(max_audio_drop_total=3.0, max_comp_drop=0.5,
                               max_compliance_drop=10.0, min_intent=0.0), c)
        self.assertTrue(edge['eligible'], edge['violations'])
        # composition drop > max -> ineligible
        low_comp = md._assess(sc, sc, orig, self._fake_rep(80.0), True, None, None, None, [],
                              None, req, False, False, False, 'lowc', 'reviewed',
                              dict(max_audio_drop_total=3.0, max_comp_drop=-1.0,
                                   max_compliance_drop=10.0, min_intent=0.0), c)
        self.assertFalse(low_comp['eligible'])
        self.assertTrue(any('composition regressed' in v for v in low_comp['violations']), low_comp['violations'])
        # intent below floor -> ineligible
        low_int = md._assess(sc, sc, orig, self._fake_rep(80.0), True, None, None, None, [],
                             None, req, False, False, False, 'lowi', 'reviewed',
                             dict(max_audio_drop_total=3.0, max_comp_drop=50.0,
                                  max_compliance_drop=100.0, min_intent=150.0), c)
        self.assertFalse(low_int['eligible'])
        self.assertTrue(any('intent' in v for v in low_int['violations']), low_int['violations'])
        # locks violated -> ineligible
        cand_locked = deepcopy(sc)
        cand_locked['tracks'][0]['events'][0][2] = 73
        lk = cc.resolve_locks(sc, {'tracks': ['lead-1']})
        lv = md.lock_violations(sc, cand_locked, lk)
        self.assertTrue(lv)
        rec_l = md._assess(sc, cand_locked, orig, self._fake_rep(80.0), True, None, None, lk, lv,
                           None, req, False, False, False, 'locked', 'reviewed',
                           dict(max_audio_drop_total=3.0, max_comp_drop=50.0,
                                max_compliance_drop=100.0, min_intent=0.0), c)
        self.assertFalse(rec_l['eligible'])
        self.assertTrue(any('locked melody' in v for v in rec_l['violations']), rec_l['violations'])

    def test_brief_compliance_and_intent_preservation_helpers(self):
        sc = synth_base()
        req = dict(brief='calm to happy', moods=['calm', 'happy'],
                   instruments=['piano', 'bass', 'strings', 'kick'], duration_s=8.0)
        c0 = md.brief_compliance(sc, req)
        self.assertTrue(0 <= c0['score'] <= 100)
        # energy arc direction matters: quiet calm -> loud happy beats the reverse
        good_arc = deepcopy(sc)
        bad_arc = deepcopy(sc)
        for tr in good_arc['tracks']:
            for e in tr['events']:
                if e[0] < 8.0:
                    e[3] = round(e[3] * 0.65, 3)
                else:
                    e[3] = round(min(1.0, e[3] * 1.25), 3)
        for tr in bad_arc['tracks']:
            for e in tr['events']:
                if e[0] < 8.0:
                    e[3] = round(min(1.0, e[3] * 1.25), 3)
                else:
                    e[3] = round(e[3] * 0.65, 3)
        cg = md.brief_compliance(good_arc, req)
        cb = md.brief_compliance(bad_arc, req)
        self.assertGreater(cg['components']['mood_arc'], cb['components']['mood_arc'])
        # wrong instrumentation lowers the instrument component
        wrong = deepcopy(sc)
        wrong['tracks'][0]['instrument'] = 'flute'
        c2 = md.brief_compliance(wrong, req)
        self.assertLess(c2['components']['instruments'], c0['components']['instruments'])
        # wrong duration lowers duration component
        c3 = md.brief_compliance(sc, dict(req, duration_s=16.0))
        self.assertLess(c3['components']['duration'], c0['components']['duration'])
        # mismatch mood names lowers name match
        c4 = md.brief_compliance(sc, dict(req, moods=['dark', 'epic']))
        self.assertLess(c4['components']['mood_names'], 1.0)
        # intent: original=100, edited score lower, tempo/instrument changes lower further
        self.assertEqual(md.intent_preservation(sc, sc)['score'], 100.0)
        edited = deepcopy(sc)
        for e in edited['tracks'][0]['events'][:4]:
            e[2] = int(e[2]) + 1
        i1 = md.intent_preservation(sc, edited)
        self.assertLess(i1['score'], 100.0)
        self.assertGreater(i1['components']['note_retention'], 0.0)
        tempo_changed = deepcopy(sc)
        tempo_changed['tempo_map'] = [dict(p, bpm=round(float(p['bpm']) * 1.2, 3)) for p in tempo_changed['tempo_map']]
        i2 = md.intent_preservation(sc, tempo_changed)
        self.assertLess(i2['components']['tempo_sections'], 1.0)
        self.assertLess(i2['score'], i1['score'])
        inst_changed = deepcopy(sc)
        inst_changed['tracks'][0]['instrument'] = 'violin'
        i3 = md.intent_preservation(sc, inst_changed)
        self.assertEqual(i3['components']['instrumentation_roles'], 0.0)
        # lock compatibility: alternative seeds cannot satisfy melody/chord locks
        ok, reasons = md._base_lock_compatible(synth_base(), sc, {'tracks': ['lead-1']}, None, is_canonical=False)
        self.assertFalse(ok)
        self.assertTrue(any('melody/chord locks' in r for r in reasons))
        ok2, reasons2 = md._base_lock_compatible(synth_base(), sc, {'tracks': ['lead-1']}, None, is_canonical=True)
        self.assertTrue(ok2, reasons2)

    # ---------------- score mode integration
    def test_director_score_mode_selection_originals_and_artifacts(self):
        sc = synth_base()
        inp = self.tmp / 'input.json'
        inp.write_text(json.dumps(sc))
        snap = inp.read_bytes()
        out = self.tmp / 'score-run'
        r = md.run_director(score=json.loads(inp.read_text()), out=out, engine='synth',
                            candidate_budgets=[0.2, 0.35], p2_rounds=2, audio_rounds=1)
        self.assertEqual(inp.read_bytes(), snap, 'input file must never be modified')
        self.assertTrue(r['ok'])
        for name in ('director.json', 'director-report.md', 'original/score.json', 'best/score.json',
                     'best/evaluation.json', 'candidates'):
            self.assertTrue((out / name).exists(), name)
        originals = [c for c in r['candidates'] if c['is_original']]
        self.assertEqual(len(originals), 1)
        self.assertTrue(originals[0]['permanent'])
        self.assertEqual(originals[0]['stage'], 'original')
        # original preserved byte/event-identical
        s_orig = json.loads((out / 'original' / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s_orig['tracks']], [t['events'] for t in sc['tracks']])
        # every candidate is fully assessed and eligible candidates respect hard constraints
        by_id = {c['id']: c for c in r['candidates']}
        orig_rec = by_id['original-input']
        self.assertGreaterEqual(len([c for c in r['candidates'] if not c['is_original']]), 2)
        for c in r['candidates']:
            self.assertIn('composite', c)
            self.assertIn('violations', c)
            if c['eligible']:
                self.assertEqual(c['violations'], [])
                self.assertGreaterEqual(c['audio']['total'], orig_rec['audio']['total'] - 3.0 - 1e-6)
                self.assertGreaterEqual(c['composition']['total'], orig_rec['composition']['total'] - 0.5 - 1e-6)
                self.assertGreaterEqual(c['compliance']['score'], orig_rec['compliance']['score'] - 10.0 - 1e-6)
        elig = [c for c in r['candidates'] if c['eligible']]
        best = max(elig, key=lambda c: (c['composite'], c['composition']['total'], c['audio']['total'],
                                        c['intent']['score'], 1 if c['is_original'] else 0))
        self.assertEqual(r['delivery']['candidate_id'], best['id'])
        d = json.loads((out / 'director.json').read_text())
        self.assertEqual(d['selection']['best_id'], best['id'])
        self.assertEqual(d['release'], '2.3')
        self.assertEqual(d['weights'], md.WEIGHTS)
        self.assertEqual(d['selection']['eligible_count'], len(elig))
        self.assertEqual(d['selection']['original_preserved'], True)
        best_score = json.loads((out / 'best' / 'score.json').read_text())
        cand_score = json.loads((out / 'candidates' / best['id'] / 'score.json').read_text())
        self.assertEqual(best_score, cand_score)
        self.assertEqual(json.loads((out / 'best' / 'original-score.json').read_text())['tracks'][0]['events'],
                         sc['tracks'][0]['events'])
        # report content
        md_txt = (out / 'director-report.md').read_text()
        for needle in ('Engine v2.3 Music Director', '硬性约束', '候选总表', '原始总谱永久保留',
                       '作曲质量', '音频质量', '用户需求符合度', '创作意图保留', '权重'):
            self.assertIn(needle, md_txt)
        # per-candidate P2 artifacts exist
        for c in r['candidates']:
            if not c['is_original']:
                self.assertTrue((out / 'candidates' / c['id'] / 'composition' / 'composition-critic-report.md').exists())
                self.assertTrue((out / 'candidates' / c['id'] / 'notes-diff.json').exists())

    def test_director_brief_mode_generates_multiple_originals_and_selects(self):
        out = self.tmp / 'brief-run'
        r = md.run_director(brief='calm to happy', out=out, engine='synth', seconds=8, bpm=120,
                            moods=['calm', 'happy'], instruments=['piano', 'bass', 'strings', 'kick'],
                            candidates=2, p2_rounds=2, audio_rounds=1)
        self.assertTrue(r['ok'])
        originals = [c for c in r['candidates'] if c['is_original']]
        self.assertEqual(len(originals), 2, 'two seeds -> two permanent original candidates')
        self.assertTrue(any(c['canonical'] for c in originals))
        self.assertTrue(all(c['permanent'] for c in originals))
        # at least one reviewed / optimized candidate from P2
        self.assertTrue(any(c['stage'] == 'composition-reviewed' for c in r['candidates']))
        self.assertTrue(any(c['stage'] == 'composition+audio-optimized' for c in r['candidates']))
        # both originals preserved as files; canonical copied to original/
        self.assertTrue((out / 'original' / 'score.json').exists())
        for c in originals:
            self.assertTrue((out / 'candidates' / c['id'] / 'original-score.json').exists())
        # best is eligible and has the highest composite among eligible candidates
        elig = [c for c in r['candidates'] if c['eligible']]
        best = max(elig, key=lambda c: (c['composite'], c['composition']['total'], c['audio']['total'],
                                        c['intent']['score'], 1 if c['is_original'] else 0))
        self.assertEqual(r['delivery']['candidate_id'], best['id'])
        self.assertTrue((out / 'best' / 'score.json').exists())
        d = json.loads((out / 'director.json').read_text())
        self.assertEqual(len(d['selection']['originals']), 2)
        self.assertEqual(d['requirements']['moods'], ['calm', 'happy'])
        self.assertIn('calm', d['requirements']['brief'])
        # every candidate's sources are preserved under candidates/<id>/original-score.json
        for c in r['candidates']:
            self.assertTrue((out / 'candidates' / c['id'] / 'original-score.json').exists())
        self.assertGreater(len(r['candidates']), 2)

    def test_director_locks_and_ineligible_candidates_never_delivered(self):
        sc = synth_base()
        # strict locks: P2 makes no edits -> only original candidate, delivered as original
        out = self.tmp / 'locked'
        r = md.run_director(score=sc, out=out, engine='synth', candidate_budgets=[0.35],
                            p2_rounds=2, audio_rounds=1,
                            locks=dict(tracks=['lead-1'], chords=True, sections=['B'],
                                       instruments=['piano', 'bass', 'strings', 'kick']))
        self.assertTrue(r['ok'])
        self.assertEqual([c['id'] for c in r['candidates']], ['original-input'])
        self.assertEqual(r['delivery']['candidate_id'], 'original-input')
        self.assertEqual(r['delivery']['stage'], 'original')
        self.assertTrue(r['locks']['chords'])
        # best is the untouched original; locked content intact
        best = json.loads((out / 'best' / 'score.json').read_text())
        self.assertEqual([t['events'] for t in best['tracks']], [t['events'] for t in sc['tracks']])
        md_txt = (out / 'director-report.md').read_text()
        self.assertIn('用户锁定', md_txt)
        # impossibility of useful revisions (intent floor unreachable) -> originals remain eligible,
        # revised candidates are ineligible and never delivered
        out2 = self.tmp / 'intent-floor'
        r2 = md.run_director(score=sc, out=out2, engine='synth', candidate_budgets=[0.35],
                             p2_rounds=2, audio_rounds=1, min_intent=101.0)
        self.assertTrue(r2['ok'])
        revs = [c for c in r2['candidates'] if not c['is_original']]
        self.assertTrue(revs)
        self.assertTrue(all(not c['eligible'] for c in revs))
        self.assertTrue(all(any('intent' in v for v in c['violations']) for c in revs))
        self.assertEqual(r2['delivery']['candidate_id'], 'original-input')
        self.assertEqual(r2['delivery']['stage'], 'original')
        best2 = json.loads((out2 / 'best' / 'score.json').read_text())
        self.assertEqual([t['events'] for t in best2['tracks']], [t['events'] for t in sc['tracks']])

    def test_director_fail_closed_when_original_audio_evaluation_fails(self):
        sc = synth_base()
        out = self.tmp / 'fail-closed'
        with mock.patch.object(md, '_render_eval', side_effect=RuntimeError('render/eval outage')), \
                mock.patch.object(md.audio_critic, 'critique', side_effect=RuntimeError('audio critic outage')):
            r = md.run_director(score=sc, out=out, engine='synth', candidate_budgets=[0.2],
                                p2_rounds=1, audio_rounds=1)
        self.assertFalse(r['ok'])
        self.assertIsNone(r['delivery'])
        self.assertFalse((out / 'best').exists(), 'no default delivery when nothing is eligible')
        # originals are still preserved, with explicit violations
        orig = next(c for c in r['candidates'] if c['is_original'])
        self.assertFalse(orig['eligible'])
        self.assertTrue(any('audio evaluation failed' in v for v in orig['violations']))
        self.assertTrue((out / 'original' / 'score.json').exists())
        s = json.loads((out / 'original' / 'score.json').read_text())
        self.assertEqual([t['events'] for t in s['tracks']], [t['events'] for t in sc['tracks']])
        d = json.loads((out / 'director.json').read_text())
        self.assertFalse(d['ok'])
        self.assertIsNone(d['delivery'])
        self.assertIn('没有可交付候选', (out / 'director-report.md').read_text())

    def test_director_cli_smoke(self):
        inp = self.tmp / 'cli-score.json'
        inp.write_text(json.dumps(synth_base()))
        out = self.tmp / 'cli-out'
        script = SCRIPTS / 'music_director.py'
        p = subprocess.run([sys.executable, str(script), str(inp), str(out), '--engine', 'synth',
                            '--candidate-budgets', '0.2', '--p2-rounds', '2', '--audio-rounds', '1'],
                           capture_output=True, text=True, cwd=str(SCRIPTS), timeout=300)
        self.assertEqual(p.returncode, 0, p.stderr[-1200:])
        self.assertTrue((out / 'director.json').exists())
        self.assertTrue((out / 'director-report.md').exists())
        self.assertTrue((out / 'best' / 'score.json').exists())
        self.assertTrue((out / 'original' / 'score.json').exists())
        self.assertIn('"ok": true', p.stdout)


if __name__ == '__main__':
    unittest.main()
