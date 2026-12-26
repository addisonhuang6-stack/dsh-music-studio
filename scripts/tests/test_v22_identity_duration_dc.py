"""Engine v2.2 regression tests (independent verification by Codex).

Covers:
1. lead identity by unique track_id / 1-based index — never instrument name:
   duplicate instruments, unison, counterpoint, lead/counter swap, dominance;
   sidechain targets and critic actions by id/index.
2. three-way duration verification (target / tempo-map / WAV) incl. the
   target-52s / actual-48s regression.
3. DC offset = max(|L mean|, |R mean|) with independent L/R means; positive,
   negative, right-only and opposite-polarity offsets.
"""
import json
import sys
import tempfile
import unittest
import wave
from copy import deepcopy
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compose as comp
import ensemble
import mixing as mx
import music_critic as mc
import refine as rf
import tempo
import tracks as trackmod
from ensemble import render, RATE


def write_stereo(path, x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setparams((2, 2, RATE, 0, 'NONE', ''))
        w.writeframes(pcm.tobytes())


def sine_audio(secs, freq=440.0, amp=0.35, dc_l=0.0, dc_r=0.0):
    n = int(round(secs * RATE))
    t = np.arange(n) / RATE
    s = (np.sin(2 * np.pi * freq * t) * amp).astype(np.float32)
    return np.stack([s + dc_l, s + dc_r], axis=1)


def two_violin_score(audio_mode='swap', intent=None, roles=('main_lead', 'counter_melody')):
    """Two tracks that share instrument='violin' but have distinct track_ids."""
    tracks = [
        {'instrument': 'violin', 'track_id': 'vln-A', 'role': 'main_lead',
         'role_map': [{'start_beat': 0, 'end_beat': 8, 'role': 'main_lead'},
                      {'start_beat': 8, 'end_beat': 16, 'role': 'counter_melody'}],
         'events': [[0, 8, 69, .8], [8, 8, 69, .8]]},
        {'instrument': 'violin', 'track_id': 'vln-B', 'role': 'main_lead',
         'role_map': [{'start_beat': 0, 'end_beat': 8, 'role': 'counter_melody'},
                      {'start_beat': 8, 'end_beat': 16, 'role': 'main_lead'}],
         'events': [[0, 8, 76, .8], [8, 8, 76, .8]]},
    ]
    if intent:
        tracks[0]['lead_intent'] = intent
        tracks[1]['lead_intent'] = intent
    return {
        'bpm': 120, 'duration_s': 8.0,
        'tempo_map': [{'beat': 0, 'bpm': 120}, {'beat': 16, 'bpm': 120}],
        'sections': [{'start_beat': 0, 'start_s': 0.0, 'mood': 'A'},
                     {'start_beat': 8, 'start_s': 4.0, 'mood': 'B'}],
        'tracks': tracks,
    }


def write_two_violins(folder, mode='swap'):
    n = RATE * 8
    t = np.arange(n) / RATE
    half = n // 2
    loud_a = (np.sin(2 * np.pi * 440 * t) * 0.35).astype(np.float32)
    loud_b = (np.sin(2 * np.pi * 660 * t) * 0.35).astype(np.float32)
    quiet_a = (np.sin(2 * np.pi * 440 * t) * 0.01).astype(np.float32)
    quiet_b = (np.sin(2 * np.pi * 660 * t) * 0.01).astype(np.float32)
    if mode == 'swap':       # track 1 lead in A (loud), track 2 lead in B (loud)
        v1 = np.concatenate([loud_a[:half], quiet_a[half:]])
        v2 = np.concatenate([quiet_b[:half], loud_b[half:]])
    else:                    # declared lead track 1 is quiet; track 2 (same instrument) is loud
        # same pitch band on purpose: the lead is buried by a same-instrument competitor
        v1 = np.concatenate([quiet_a[:half], loud_a[half:]])
        v2 = np.concatenate([loud_a[:half], quiet_a[half:]])
    write_stereo(folder / 'music.wav', v1 + v2)
    write_stereo(folder / 'music.1-violin.wav', v1)
    write_stereo(folder / 'music.2-violin.wav', v2)


class TrackIdentityTests(unittest.TestCase):
    def test_ids_and_resolution(self):
        score = {'tracks': [
            {'instrument': 'violin', 'track_id': 'v1'},
            {'instrument': 'violin', 'track_id': 'v1'},      # duplicate explicit id
            {'instrument': 'cello'},
            {'instrument': 'cello', 'track_id': 'vc'},
        ]}
        ids = trackmod.track_ids(score)
        self.assertEqual(ids, ['v1-1', 'v1-2', 'track-3', 'vc'])
        self.assertEqual(trackmod.resolve_refs(score, ['v1-2', 2, 'vc', 3]), [1, 3, 2])
        # names never resolve without allow_names; duplicate names stay ambiguous even then
        self.assertEqual(trackmod.resolve_refs(score, ['violin'], allow_names=True), [])
        self.assertEqual(trackmod.resolve_refs(score, ['cello'], allow_names=False), [])
        self.assertEqual(trackmod.resolve_refs(score, ['cello'], allow_names=True), [])
        uniq = {'tracks': [{'instrument': 'violin'}, {'instrument': 'cello'}]}
        self.assertEqual(trackmod.resolve_refs(uniq, ['cello'], allow_names=True), [1])
        self.assertEqual(trackmod.resolve_refs(uniq, ['cello'], allow_names=False), [])
        s2 = {'tracks': [{'instrument': 'violin'}, {'instrument': 'violin'}]}
        self.assertEqual(trackmod.ensure_track_ids(s2), ['track-1', 'track-2'])
        self.assertEqual([t['track_id'] for t in s2['tracks']], ['track-1', 'track-2'])

    def test_duplicate_instrument_lead_swap_uses_ids(self):
        score = two_violin_score()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_two_violins(tmp, 'swap')
            rep = mc.evaluate(score, tmp)
            secs = rep['metrics']['melody_clarity']['sections']
            self.assertEqual([s['name'] for s in secs], ['A', 'B'])
            # display names are both 'violin', identity is by track_id / index
            self.assertEqual([s['lead_tracks'] for s in secs], [['violin'], ['violin']])
            self.assertEqual([s['lead_track_ids'] for s in secs], [['vln-A'], ['vln-B']])
            self.assertEqual([s['lead_indices'] for s in secs], [[1], [2]])
            self.assertTrue(all(s['lead_dominant'] for s in secs))
            self.assertEqual([s['dominant_track_id'] for s in secs], ['vln-A', 'vln-B'])
            self.assertGreater(secs[0]['clarity_db'], 10.0)
            self.assertGreater(secs[1]['clarity_db'], 10.0)
            self.assertEqual(rep['diagnostics']['track_ids'], ['vln-A', 'vln-B'])

    def test_same_instrument_dominant_competitor_is_not_mistaken_for_lead(self):
        score = two_violin_score()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_two_violins(tmp, 'dominant_other')
            rep = mc.evaluate(score, tmp)
            sec = rep['metrics']['melody_clarity']['sections'][0]
            # both tracks are called 'violin'; the loud track is vln-B (index 2), not the lead
            self.assertEqual(sec['lead_track_ids'], ['vln-A'])
            self.assertFalse(sec['lead_dominant'])
            self.assertEqual(sec['dominant_track'], 'violin')
            self.assertEqual(sec['dominant_track_id'], 'vln-B')
            self.assertEqual(sec['dominant_index'], 2)
            self.assertLess(sec['clarity_db'], 0.0)
            # actions address the competing track by index/id, not by names.index('violin')
            acts = mc.suggest_actions(rep, score)
            items = [it for a in acts if a['kind'] == 'section_expression' for it in a['items']]
            lead_items = [it for it in items if it['reason'].endswith('main_lead lift')]
            self.assertTrue(any(it['track'] == 0 and it['track_id'] == 'vln-A' for it in lead_items))
            # when a same-instrument harmony track is dominant, the ease action targets that index/id
            s2 = two_violin_score()
            s2['tracks'][1]['role_map'] = [{'start_beat': 0, 'end_beat': 16, 'role': 'harmony'}]
            s2['tracks'][1]['role'] = 'harmony'
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                write_two_violins(td, 'dominant_other')
                rep2 = mc.evaluate(s2, td)
                sec2 = rep2['metrics']['melody_clarity']['sections'][0]
                self.assertEqual(sec2['dominant_index'], 2)
                acts2 = mc.suggest_actions(rep2, s2)
                items2 = [it for a in acts2 if a['kind'] == 'section_expression' for it in a['items']]
                self.assertTrue(any(it['track'] == 1 and it['track_id'] == 'vln-B'
                                    and 'competing melody ease' in it['reason'] for it in items2))

    def test_unison_counterpoint_and_lead_swap_conflict_identity(self):
        # unison: both same-instrument tracks are main_lead, same notes, declared unison
        sc = two_violin_score()
        for t in sc['tracks']:
            t['role_map'] = [{'start_beat': 0, 'end_beat': 16, 'role': 'main_lead'}]
            t['role'] = 'main_lead'
            t['lead_intent'] = 'unison'
        sc['tracks'][0]['events'] = [[0, 8, 69, .8], [8, 8, 69, .8]]
        sc['tracks'][1]['events'] = [[0, 8, 69, .8], [8, 8, 69, .8]]
        lc = rf.lead_conflicts(sc)
        self.assertEqual(lc['messages'], [])
        self.assertEqual(len(lc['allowed']), 1)
        self.assertEqual(lc['allowed'][0]['track_ids'], ['vln-A', 'vln-B'])
        self.assertEqual(lc['allowed'][0]['track_index'], [1, 2])
        self.assertIn('vln-A', lc['allowed'][0]['labels'][0])
        self.assertIn('vln-B', lc['allowed'][0]['labels'][1])
        self.assertEqual(rf.audit(sc), [])

        # counterpoint: different notes, both main_lead, declared counterpoint
        cp = deepcopy(sc)
        cp['tracks'][1]['events'] = [[0, 8, 72, .8], [8, 8, 74, .8]]
        for t in cp['tracks']:
            t['lead_intent'] = 'counterpoint'
        lc2 = rf.lead_conflicts(cp)
        self.assertEqual(lc2['messages'], [])
        self.assertEqual(lc2['allowed'][0]['type'], 'counterpoint')

        # undeclared overlap between two same-named tracks is flagged with distinct ids
        und = deepcopy(cp)
        for t in und['tracks']:
            t.pop('lead_intent', None)
        lc3 = rf.lead_conflicts(und)
        self.assertEqual(len(lc3['conflicts']), 1)
        self.assertEqual(lc3['conflicts'][0]['track_ids'], ['vln-A', 'vln-B'])
        self.assertIn('vln-A', lc3['messages'][0])
        self.assertIn('vln-B', lc3['messages'][0])

        # lead/counter swap (only one main lead at a time) is not a conflict
        sw = two_violin_score()
        lc4 = rf.lead_conflicts(sw)
        self.assertEqual(lc4['conflicts'], [])
        self.assertEqual(lc4['allowed'], [])

    def test_sidechain_targets_use_ids_with_duplicate_instruments(self):
        rng = np.random.default_rng(1)
        n = RATE * 4
        t = np.arange(n) / RATE
        lead = (rng.normal(size=(n, 2)) * 0.2).astype('f')
        cello_a = (np.sin(2 * np.pi * 130 * t) * 0.2).astype('f')[:, None] * np.ones((1, 2))
        cello_b = (np.sin(2 * np.pi * 196 * t) * 0.2).astype('f')[:, None] * np.ones((1, 2))
        score = {'tracks': [
            {'instrument': 'violin', 'track_id': 'v1', 'role': 'main_lead'},
            {'instrument': 'cello', 'track_id': 'c1', 'role': 'harmony'},
            {'instrument': 'cello', 'track_id': 'c2', 'role': 'harmony'},
            {'instrument': 'bass', 'track_id': 'b1', 'role': 'bass'},
        ]}
        cfg0 = {'auto_eq': False, 'auto_compress': False, 'sidechain': False}
        base = mx.process(score, [lead, cello_a, cello_b, np.zeros((n, 2), dtype='f')], RATE, cfg0)
        out = mx.process(score, [lead, cello_a, cello_b, np.zeros((n, 2), dtype='f')], RATE,
                         {'auto_eq': False, 'auto_compress': False,
                          'sidechain': {'source_ids': ['v1'], 'target_ids': ['c2'], 'depth_db': 4.0}})
        jobs = out['report']['sidechain']
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]['source_ids'], ['v1'])
        self.assertEqual(jobs[0]['target_ids'], ['c2'])
        self.assertEqual(jobs[0]['target_indices'], [3])

        def rms(x):
            return float(np.sqrt(np.mean(x ** 2)))

        d1 = rms(out['stems'][1]) - rms(base['stems'][1])
        d2 = rms(out['stems'][2]) - rms(base['stems'][2])
        self.assertGreater(d1, -1e-3)       # c1 untouched (cello name is not used for identity)
        self.assertLess(d2, -0.005)         # c2 ducked

        # role-aware auto sidechain reports ids/indexes for all targets
        sc2 = deepcopy(score)
        sc2['bpm'] = 120
        sc2['sections'] = [{'start_beat': 0, 'start_s': 0.0}, {'start_beat': 8, 'start_s': 4.0}]
        sc2['tracks'][0]['role_map'] = [{'start_beat': 0, 'end_beat': 8, 'role': 'main_lead'}]
        sc2['tracks'][1]['role_map'] = [{'start_beat': 0, 'end_beat': 8, 'role': 'harmony'}]
        sc2['tracks'][2]['role_map'] = [{'start_beat': 0, 'end_beat': 8, 'role': 'harmony'}]
        auto = mx.process(sc2, [lead, cello_a, cello_b, np.zeros((n, 2), dtype='f')], RATE,
                          {'auto_eq': False, 'auto_compress': False, 'sidechain': 'auto'})
        job = auto['report']['sidechain'][0]
        self.assertTrue(job.get('follow_roles'))
        self.assertEqual(job['target_ids'], ['c1', 'c2'])
        self.assertEqual(job['source_ids'], ['v1'])

    def test_duplicate_instrument_render_and_evaluate(self):
        score = {'bpm': 100, 'concert': True, 'duration_s': 3.0, 'seed': 1,
                 'tempo_map': [{'beat': 0, 'bpm': 100}, {'beat': 5, 'bpm': 100}],
                 'sections': [{'start_beat': 0, 'start_s': 0.0, 'mood': 'A'}],
                 'tracks': [
                     {'instrument': 'piano', 'track_id': 'p1', 'role': 'main_lead',
                      'events': [[0, 2, [60, 64, 67], .7], [2, 3, 72, .6]]},
                     {'instrument': 'piano', 'track_id': 'p2', 'role': 'counter_melody',
                      'events': [[0, 2, [64, 67, 72], .6], [2, 3, 67, .6]]},
                     {'instrument': 'bass', 'track_id': 'b1', 'role': 'bass',
                      'events': [[0, 5, 36, .8]]},
                 ],
                 'mix': {'enabled': True, 'auto_eq': True, 'auto_compress': True,
                         'sidechain': 'auto', 'master': {'limiter': True, 'ceiling_db': -1.2,
                                                         'width': 1.06, 'target_peak': 0.92,
                                                         'master_eq': 'auto', 'bus_comp': 'auto'}}}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rep_path = tmp / 'mix-report.json'
            engines = render(score, tmp / 'music.wav', True, mix_report=rep_path)
            self.assertEqual(engines, ['synth', 'synth', 'synth'])
            stems = sorted(p.name for p in tmp.glob('music.*.wav'))
            self.assertEqual(stems, ['music.1-piano.wav', 'music.2-piano.wav', 'music.3-bass.wav'])
            report = json.loads(rep_path.read_text())
            self.assertEqual(report['track_ids'], ['p1', 'p2', 'b1'])
            self.assertEqual([t['track_id'] for t in report['tracks']], ['p1', 'p2', 'b1'])
            self.assertIn('1-piano', report['mix']['eq_plans'])
            self.assertIn('2-piano', report['mix']['eq_plans'])
            ev = mc.evaluate(score, tmp)
            self.assertEqual(ev['diagnostics']['track_ids'], ['p1', 'p2', 'b1'])
            sec = ev['metrics']['melody_clarity']['sections'][0]
            self.assertEqual(sec['lead_track_ids'], ['p1'])
            self.assertEqual(sec['lead_tracks'], ['piano'])


class DurationTests(unittest.TestCase):
    def _score(self, end_beat=96, target=52.0, tempo_bpm=120.0):
        return {
            'bpm': 120, 'duration_s': target,
            'tempo_map': [{'beat': 0, 'bpm': tempo_bpm}, {'beat': float(end_beat), 'bpm': tempo_bpm}],
            'tracks': [{'instrument': 'piano', 'track_id': 'p1', 'role': 'main_lead',
                        'events': [[0, float(end_beat), 60, .8]]}],
        }

    def test_duration_report_all_three_values(self):
        # target 52, tempo-map 48 (96 beats @120), actual 48
        sc = self._score(96, 52.0, 120.0)
        rep = tempo.duration_report(sc, actual_s=48.0)
        self.assertEqual(rep['target_s'], 52.0)
        self.assertEqual(rep['tempo_s'], 48.0)
        self.assertEqual(rep['actual_s'], 48.0)
        self.assertEqual(rep['deviations_ms']['target_minus_actual_ms'], 4000.0)
        self.assertEqual(rep['deviations_ms']['target_minus_tempo_ms'], 4000.0)
        self.assertEqual(rep['deviations_ms']['tempo_minus_actual_ms'], 0.0)
        self.assertFalse(rep['checks']['target_matches_actual'])
        self.assertFalse(rep['checks']['target_matches_tempo'])
        self.assertTrue(rep['checks']['tempo_matches_actual'])
        self.assertFalse(rep['ok'])
        # target 52, tempo-map 52 (96 beats @ 110.769), actual 48
        sc2 = self._score(96, 52.0, 96 * 60 / 52)
        rep2 = tempo.duration_report(sc2, actual_s=48.0)
        self.assertEqual(rep2['tempo_s'], 52.0)
        self.assertFalse(rep2['checks']['target_matches_actual'])
        self.assertTrue(rep2['checks']['target_matches_tempo'])
        self.assertFalse(rep2['checks']['tempo_matches_actual'])
        self.assertFalse(rep2['ok'])

    def test_target_52_actual_48_is_caught_by_evaluator(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_stereo(tmp / 'music.wav', sine_audio(48.0, 220.0, 0.25))
            # case 1: target 52, tempo-map 48, actual WAV 48
            sc1 = self._score(96, 52.0, 120.0)
            e1 = mc.evaluate(sc1, tmp)
            d1 = e1['diagnostics']['duration']
            self.assertEqual((d1['target_s'], d1['tempo_s'], d1['actual_s']), (52.0, 48.0, 48.0))
            self.assertEqual(d1['deviations_ms']['target_minus_actual_ms'], 4000.0)
            self.assertFalse(d1['ok'])
            self.assertFalse(e1['metrics']['technical']['duration_ok'])
            self.assertTrue(any('duration mismatch' in i for i in e1['metrics']['technical']['issues']))
            self.assertLess(e1['metrics']['technical']['score'], 90.0)
            self.assertTrue(any('52.000s' in i and '48.000s' in i for i in e1['metrics']['technical']['issues']))
            # case 2: target 52, tempo-map 52, actual WAV 48
            sc2 = self._score(96, 52.0, 96 * 60 / 52)
            e2 = mc.evaluate(sc2, tmp)
            d2 = e2['diagnostics']['duration']
            self.assertEqual((d2['target_s'], d2['tempo_s'], d2['actual_s']), (52.0, 52.0, 48.0))
            self.assertEqual(d2['deviations_ms']['target_minus_actual_ms'], 4000.0)
            self.assertEqual(d2['deviations_ms']['tempo_minus_actual_ms'], 4000.0)
            self.assertFalse(d2['ok'])
            self.assertFalse(e2['metrics']['technical']['duration_ok'])
            self.assertTrue(any('duration mismatch' in i for i in e2['metrics']['technical']['issues']))

    def test_readings_and_renderer_refuse_duration_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_stereo(tmp / 'music.wav', sine_audio(48.0, 220.0, 0.25))
            sc = self._score(96, 52.0, 120.0)
            with self.assertRaises(ValueError) as ctx:
                rf.readings(tmp, sc)
            msg = str(ctx.exception)
            self.assertIn('target 52.0s', msg)
            self.assertIn('tempo-map 48.0s', msg)
            self.assertIn('WAV 48.0s', msg)
            # renderer: target 52 cannot be covered by a 48 s tempo map
            with self.assertRaises(ValueError) as ctx2:
                render(sc, tmp / 'out.wav')
            msg2 = str(ctx2.exception)
            self.assertIn('target 52.000s', msg2)
            self.assertIn('tempo-map 48.000s', msg2)

    def test_valid_render_and_refine_report_three_durations(self):
        sc = comp.compose('calm to hopeful', seed=7, seconds=6, bpm=84,
                          instruments=['piano', 'strings', 'flute', 'bass', 'kick'],
                          concert=True)
        sc['engine'] = 'synth'
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rp = tmp / 'rep.json'
            render(sc, tmp / 'music.wav', True, mix_report=rp)
            d = json.loads(rp.read_text())['duration']
            self.assertEqual(d['target_s'], 6.0)
            self.assertAlmostEqual(d['tempo_s'], 6.0, delta=0.05)
            self.assertEqual(d['actual_s'], 6.0)
            self.assertTrue(d['ok'])
            self.assertTrue(d['checks']['target_matches_actual'])
            rev = rf.refine(sc, tmp / 'album')
            self.assertIn('duration', rev)
            self.assertTrue(rev['duration']['ok'])
            self.assertEqual(rev['duration']['actual_s'], 6.0)
            self.assertEqual(rev['duration']['target_s'], 6.0)
            self.assertAlmostEqual(rev['duration']['tempo_s'], 6.0, delta=0.05)


class DCOffsetTests(unittest.TestCase):
    def _folder(self, tmp, dc_l, dc_r, seconds=4.0):
        tmp = Path(tmp)
        write_stereo(tmp / 'music.wav', sine_audio(seconds, 220.0, 0.25, dc_l, dc_r))
        return {'bpm': 120, 'duration_s': seconds,
                'tempo_map': [{'beat': 0, 'bpm': 120}, {'beat': 8, 'bpm': 120}],
                'tracks': [{'instrument': 'piano', 'track_id': 'p1', 'role': 'main_lead',
                            'events': [[0, 8, 60, .8]]}]}

    def test_dc_channels_calculation(self):
        x = np.zeros((1000, 2), dtype='f')
        x[:, 0] = 0.0015
        x[:, 1] = -0.004
        dc, l, r = mc._dc_channels(x)
        self.assertAlmostEqual(l, 0.0015, places=6)
        self.assertAlmostEqual(r, -0.004, places=6)
        self.assertAlmostEqual(dc, 0.004, places=6)   # max(|L|, |R|), not signed max (old bug: 0.0015)
        x2 = np.zeros((1000, 2), dtype='f')
        x2[:, 0] = -0.01
        x2[:, 1] = -0.01
        dc2, l2, r2 = mc._dc_channels(x2)
        self.assertAlmostEqual(dc2, 0.01, places=6)
        self.assertAlmostEqual(l2, -0.01, places=6)
        self.assertAlmostEqual(r2, -0.01, places=6)

    def test_positive_negative_and_opposite_dc_offsets(self):
        cases = [
            ('positive', 0.010, 0.010, 0.010, 0.010, 0.010, True),
            ('negative', -0.010, -0.010, 0.010, -0.010, -0.010, True),
            ('left_only', 0.010, 0.0, 0.010, 0.010, 0.0, True),
            ('right_only', 0.0, -0.010, 0.010, 0.0, -0.010, True),
            ('opposite', 0.0015, -0.004, 0.004, 0.0015, -0.004, True),  # old signed-max missed this
            ('under_threshold', 0.001, -0.001, 0.001, 0.001, -0.001, False),
        ]
        for name, dl, dr, exp_dc, exp_l, exp_r, flagged in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as tmp:
                sc = self._folder(tmp, dl, dr)
                rep = mc.evaluate(sc, Path(tmp))
                t = rep['metrics']['technical']
                self.assertAlmostEqual(t['dc_left'], exp_l, delta=3e-4)
                self.assertAlmostEqual(t['dc_right'], exp_r, delta=3e-4)
                self.assertAlmostEqual(t['dc'], exp_dc, delta=3e-4)
                self.assertEqual(t['dc_channels']['left'], t['dc_left'])
                self.assertEqual(t['dc_channels']['right'], t['dc_right'])
                self.assertEqual(t['dc_channels']['max_abs_mean'], t['dc'])
                self.assertEqual(t['dc'], max(abs(t['dc_left']), abs(t['dc_right'])))
                has_dc_issue = any('DC offset' in i for i in t['issues'])
                self.assertEqual(has_dc_issue, flagged, t['issues'])
                if flagged:
                    self.assertIn('L ', ' '.join(t['issues']))
                    self.assertIn('R ', ' '.join(t['issues']))


class CriticV22Tests(unittest.TestCase):
    def test_critic_reports_engine_version_duration_and_identity(self):
        sc = comp.compose('calm to hopeful', seed=5, seconds=9, bpm=84,
                          instruments=['piano', 'flute', 'strings', 'bass', 'kick', 'snare'],
                          concert=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'critic'
            rep = mc.critique(sc, out, rounds=2)
            self.assertEqual(rep['engine_version'], '2.2')
            self.assertEqual(rep['evaluator_version'], '2.1')
            cj = json.loads((out / 'critic.json').read_text())
            self.assertEqual(cj['engine_version'], '2.2')
            self.assertEqual(cj['score_track_ids'], [f'track-{i+1}' for i in range(len(sc['tracks']))])
            self.assertIn('duration', cj['diagnostics'])
            self.assertTrue(cj['diagnostics']['duration']['ok'])
            self.assertTrue(cj['anti_gaming']['duration_ok'])
            self.assertIn('duration', cj['rounds'][0])
            self.assertEqual(cj['rounds'][0]['duration']['actual_s'], 9.0)
            score_out = json.loads((out / 'score.json').read_text())
            self.assertEqual([t.get('track_id') for t in score_out['tracks']],
                             [f'track-{i+1}' for i in range(len(score_out['tracks']))])
            md = (out / 'critic-report.md').read_text()
            self.assertIn('Engine v2.2', md)
            self.assertIn('时长验证', md)
            self.assertIn('目标 duration_s', md)
            self.assertIn('速度图时长', md)
            self.assertIn('实际 WAV 时长', md)
            # section rows carry instrument[track_id] labels (piano is track-1 here)
            self.assertIn('piano[track-1]', md)
            self.assertIn('flute[track-2]', md)
            secs = cj['rounds'][0]['melody_sections']
            self.assertTrue(all('lead_track_ids' in s and 'lead_indices' in s for s in secs))


if __name__ == '__main__':
    unittest.main()
