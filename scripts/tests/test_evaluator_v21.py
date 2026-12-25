"""Regression tests for evaluator v2.1.

Covers the three issues found in independent verification plus the anti-gaming
requirements:
1. naturalness must be audio-only (configuration flags cannot move it);
2. melody clarity must use each section's actual main lead from role_map;
3. section start times must follow tempo-map edits (no stale start_s);
plus feature coverage as a non-scored diagnostic, audio-only dynamics,
anti-gaming checks in critique, and multi-style / multi-length smoke coverage.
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
import music_critic as mc
import tempo
from ensemble import render, RATE


def write_stereo(path, x):
    """Write float stereo (n,2) to a 44.1 kHz PCM16 WAV."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    data = np.clip(x, -1.0, 1.0)
    pcm = np.round(data * 32767.0).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setparams((2, 2, RATE, 0, 'NONE', ''))
        w.writeframes(pcm.tobytes())


class MelodyPerSectionTests(unittest.TestCase):
    def _stems(self, tmp):
        n = RATE * 8
        t = np.arange(n) / RATE
        silent = np.zeros(n, dtype=np.float32)
        a = (np.sin(2 * np.pi * 440.0 * t) * 0.35).astype(np.float32)
        b = (np.sin(2 * np.pi * 660.0 * t) * 0.35).astype(np.float32)
        q = (np.sin(2 * np.pi * 440.0 * t) * 0.01).astype(np.float32)
        r = (np.sin(2 * np.pi * 660.0 * t) * 0.01).astype(np.float32)
        half = n // 2
        violin = np.concatenate([a[:half], q[half:]])
        flute = np.concatenate([r[:half], b[half:]])
        mix = violin + flute
        write_stereo(tmp / 'music.wav', mix)
        write_stereo(tmp / 'music.1-violin.wav', violin)
        write_stereo(tmp / 'music.2-flute.wav', flute)
        score = {
            'bpm': 120, 'duration_s': 8.0,
            'tempo_map': [{'beat': 0, 'bpm': 120}, {'beat': 16, 'bpm': 120}],
            'sections': [{'start_beat': 0, 'start_s': 0.0, 'mood': 'A'},
                         {'start_beat': 8, 'start_s': 4.0, 'mood': 'B'}],
            'tracks': [
                {'instrument': 'violin', 'role': 'main_lead',
                 'role_map': [{'start_beat': 0, 'end_beat': 8, 'role': 'main_lead'},
                              {'start_beat': 8, 'end_beat': 16, 'role': 'counter_melody'}],
                 'events': [[0, 8, 69, .8], [8, 8, 69, .8]]},
                {'instrument': 'flute', 'role': 'main_lead',
                 'role_map': [{'start_beat': 0, 'end_beat': 8, 'role': 'counter_melody'},
                              {'start_beat': 8, 'end_beat': 16, 'role': 'main_lead'}],
                 'events': [[0, 8, 76, .8], [8, 8, 76, .8]]},
            ],
        }
        return score

    def test_lead_set_switches_with_role_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            score = self._stems(tmp)
            rep = mc.evaluate(score, tmp)
            secs = rep['metrics']['melody_clarity']['sections']
            self.assertEqual([s['lead_tracks'] for s in secs], [['violin'], ['flute']])
            self.assertEqual([s['name'] for s in secs], ['A', 'B'])
            self.assertGreater(secs[0]['clarity_db'], 10.0)
            self.assertGreater(secs[1]['clarity_db'], 10.0)
            self.assertTrue(all(s['lead_dominant'] for s in secs))
            # the counter-melody is treated as accompaniment where it is not the lead
            self.assertGreaterEqual(secs[0]['masking_index'], 0.0)
            # no false "competition" from a non-overlapping role switch
            self.assertEqual(rep['metrics']['melody_clarity']['sections'][0]['lead_tracks'], ['violin'])

    def test_stale_section_start_is_flagged_but_bounds_follow_tempo_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            score = self._stems(tmp)
            synced = mc.evaluate(score, tmp)
            stale = deepcopy(score)
            stale['sections'][1]['start_s'] = 2.0       # stale metadata
            rep = mc.evaluate(stale, tmp)
            self.assertTrue(rep['diagnostics']['timeline']['stale'])
            self.assertGreater(rep['diagnostics']['timeline']['max_error_ms'], 1000)
            # evaluation uses tempo-computed bounds, so scores do not change
            self.assertEqual(rep['metrics']['melody_clarity']['sections'][1]['start_s'], 4.0)
            self.assertAlmostEqual(rep['total'], synced['total'], places=2)
            self.assertEqual([s['lead_tracks'] for s in rep['metrics']['melody_clarity']['sections']],
                             [['violin'], ['flute']])
            # tempo.sync_sections repairs the metadata and clears the warning
            tempo.sync_sections(stale)
            self.assertAlmostEqual(stale['sections'][1]['start_s'], 4.0, places=3)
            rep2 = mc.evaluate(stale, tmp)
            self.assertFalse(rep2['diagnostics']['timeline']['stale'])
            self.assertAlmostEqual(rep2['total'], synced['total'], places=2)

    def test_old_sections_without_start_beat_are_inferred_from_role_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            score = self._stems(tmp)
            old = deepcopy(score)
            for s in old['sections']:
                s.pop('start_beat', None)
            old['sections'][1]['start_s'] = 2.0
            rep = mc.evaluate(old, tmp)
            self.assertTrue(rep['diagnostics']['timeline']['stale'])
            secs = rep['metrics']['melody_clarity']['sections']
            self.assertEqual([s['lead_tracks'] for s in secs], [['violin'], ['flute']])
            self.assertAlmostEqual(secs[1]['start_s'], 4.0, places=2)
            self.assertEqual([s['start_beat'] for s in rep['sections']], [0.0, 8.0])


class AudioDecouplingTests(unittest.TestCase):
    def _piece(self):
        s = comp.compose('calm to hopeful', seed=11, seconds=10, bpm=84,
                         instruments=['piano', 'flute', 'strings', 'bass', 'kick', 'snare', 'hat'],
                         concert=True)
        s['engine'] = 'synth'
        return s

    def test_naturalness_dynamics_and_total_do_not_depend_on_config_flags(self):
        score = self._piece()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            render(score, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            full = mc.evaluate(score, tmp)
            stripped = deepcopy(score)
            for k in ('performance', 'acoustics', 'mix', 'room', 'humanize'):
                stripped.pop(k, None)
            for t in stripped['tracks']:
                t.pop('expression', None)
            bare = mc.evaluate(stripped, tmp)
            self.assertEqual(full['metrics']['naturalness']['score'],
                             bare['metrics']['naturalness']['score'])
            self.assertEqual(full['metrics']['dynamics']['score'], bare['metrics']['dynamics']['score'])
            self.assertAlmostEqual(full['total'], bare['total'], places=2)
            self.assertEqual(full['subscores'], bare['subscores'])
            # coverage is reported separately and drops when features are not declared
            cov_full = full['diagnostics']['feature_coverage']
            cov_bare = bare['diagnostics']['feature_coverage']
            self.assertGreater(cov_full['total'], cov_bare['total'] + 20)
            self.assertNotIn('feature_coverage', full['subscores'])
            self.assertEqual(set(full['subscores']), set(mc.WEIGHTS))
            self.assertEqual(full['diagnostics']['evaluator_version'], '2.1')

    def test_expression_declaration_is_not_scored(self):
        score = self._piece()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            render(score, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            full = mc.evaluate(score, tmp)
            noexpr = deepcopy(score)
            for t in noexpr['tracks']:
                t.pop('expression', None)
            rep = mc.evaluate(noexpr, tmp)
            self.assertEqual(full['metrics']['dynamics']['score'], rep['metrics']['dynamics']['score'])
            self.assertAlmostEqual(full['total'], rep['total'], places=2)
            self.assertLess(rep['diagnostics']['feature_coverage']['expression'], 100.0)

    def test_tempo_edit_resyncs_sections_and_duration(self):
        score = self._piece()
        tempo.sync_sections(score)
        before = [s['start_s'] for s in score['sections']]
        # simulate a critic tempo-contrast action on a copy
        stim = deepcopy(score)
        tm = tempo.TempoMap.from_score(stim)
        mean = float(tm.bpms.mean())
        stim['tempo_map'] = [dict(p, bpm=round(mean + (p['bpm'] - mean) * 1.25, 3)) for p in stim['tempo_map']]
        mc._renormalize_tempo(stim)
        tm2 = tempo.TempoMap.from_score(stim)
        for s in stim['sections']:
            self.assertAlmostEqual(s['start_s'], tm2.time_for_start(s['start_beat']), places=3)
        end = max(e[0] + e[1] for t in stim['tracks'] for e in t['events'])
        if stim.get('duration_s'):
            self.assertAlmostEqual(tm2.duration(end), stim['duration_s'], delta=0.03)
        self.assertNotEqual(before, [s['start_s'] for s in stim['sections']])


class AntiGamingTests(unittest.TestCase):
    def test_critique_checks_and_note_integrity(self):
        score = comp.compose('calm to hopeful', seed=5, seconds=9, bpm=84,
                             instruments=['piano', 'flute', 'strings', 'bass', 'kick', 'snare'],
                             concert=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'critic'
            rep = mc.critique(score, out, rounds=2)
            ag = rep['anti_gaming']
            self.assertTrue(ag['config_invariance'])
            self.assertTrue(ag['notes_unchanged'])
            self.assertTrue(ag['roles_unchanged'])
            self.assertLessEqual(abs(ag['shadow_delta']), 0.02)
            self.assertGreater(ag['reported_coverage'], ag['shadow_coverage'] + 20)
            best = json.loads((out / 'score.json').read_text())
            # notes, roles and lead intents are identical to the input
            for a, b in zip(score['tracks'], best['tracks']):
                self.assertEqual(a['events'], b['events'])
                self.assertEqual(a.get('role_map'), b.get('role_map'))
                self.assertEqual(a.get('lead_intent'), b.get('lead_intent'))
            data = json.loads((out / 'critic.json').read_text())
            self.assertIn('evaluation_basis', data)
            self.assertIn('anti_gaming', data)
            self.assertEqual(data['evaluator_version'], '2.1')
            md = (out / 'critic-report.md').read_text()
            self.assertIn('防刷分', md)
            self.assertIn('计入总分', md)
            self.assertIn('实际音频自然度', md)

    def test_section_gain_helper_is_local_and_bounded(self):
        tr = {'instrument': 'violin', 'expression': [[0.0, 1.0], [16.0, 1.0], [32.0, 1.0]]}
        mc._apply_section_gain(tr, 16.0, 32.0, 2.0)
        pts = tr['expression']
        self.assertEqual(pts[0][0], 0.0)
        mid = dict(pts)[24.0] if 24.0 in dict(pts) else None
        self.assertEqual(mid, None)  # no unnecessary grid points
        out = [v for b, v in pts if 16.0 <= b <= 32.0]
        early = [v for b, v in pts if b <= 15.0]
        self.assertGreater(max(out), 1.2)
        self.assertTrue(all(abs(v - 1.0) < 1e-3 for v in early))
        self.assertTrue(all(0.05 <= v <= 2.0 for _, v in pts))


class MultiStyleLengthTests(unittest.TestCase):
    def test_several_styles_and_lengths_evaluate_consistently(self):
        cases = [
            ('calm', 8, 72, ['piano', 'strings', 'flute', 'bass', 'kick']),
            ('happy to epic', 18, 96, ['piano', 'guitar', 'flute', 'strings', 'bass', 'kick', 'snare', 'hat']),
            ('sad to hopeful', 26, 78, ['piano', 'strings', 'flute', 'bass', 'kick', 'snare']),
        ]
        for brief, seconds, bpm, instruments in cases:
            with self.subTest(brief=brief, seconds=seconds):
                sc = comp.compose(brief, seed=3, seconds=seconds, bpm=bpm,
                                  instruments=instruments, concert=True)
                sc['engine'] = 'synth'
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    render(sc, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
                    rep = mc.evaluate(sc, tmp)
                    self.assertGreaterEqual(rep['total'], 0.0)
                    self.assertLessEqual(rep['total'], 100.0)
                    self.assertEqual(set(rep['subscores']), set(mc.WEIGHTS))
                    self.assertAlmostEqual(rep['total'], sum(mc.WEIGHTS[k] * rep['subscores'][k] for k in mc.WEIGHTS), places=1)
                    self.assertFalse(rep['diagnostics']['timeline']['stale'])
                    self.assertGreater(rep['diagnostics']['feature_coverage']['total'], 50)
                    mel = rep['metrics']['melody_clarity']['sections']
                    self.assertTrue(mel)
                    self.assertTrue(all(s['lead_tracks'] for s in mel))
                    self.assertAlmostEqual(rep['duration_s'], seconds, delta=0.02)
                    self.assertLessEqual(rep['metrics']['technical']['peak'], 0.95)


if __name__ == '__main__':
    unittest.main()
