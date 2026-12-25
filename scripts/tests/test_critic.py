import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compose as comp
import music_critic as mc
import tempo


class CriticTests(unittest.TestCase):
    def _score(self, seconds=8):
        s = comp.compose('calm to hopeful', seed=11, seconds=seconds, bpm=84,
                         instruments=['piano', 'flute', 'strings', 'bass', 'kick', 'snare', 'hat'],
                         concert=True)
        s['engine'] = 'synth'
        return s

    def test_weights_and_metric_contract(self):
        self.assertEqual(set(mc.WEIGHTS), {'melody_clarity', 'harmony', 'orchestration', 'dynamics',
                                           'naturalness', 'frequency_conflict', 'structure', 'technical'})
        self.assertAlmostEqual(sum(mc.WEIGHTS.values()), 1.0, places=9)
        self.assertAlmostEqual(mc.WEIGHTS['melody_clarity'], .20)
        self.assertAlmostEqual(mc.WEIGHTS['technical'], .05)

    def test_evaluate_real_render(self):
        s = self._score()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            from ensemble import render
            render(s, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            rep = mc.evaluate(s, tmp)
            self.assertIn('total', rep)
            self.assertEqual(set(rep['subscores']), set(mc.WEIGHTS))
            for k, v in rep['subscores'].items():
                self.assertGreaterEqual(v, 0)
                self.assertLessEqual(v, 100)
            total = sum(mc.WEIGHTS[k] * rep['subscores'][k] for k in mc.WEIGHTS)
            self.assertAlmostEqual(rep['total'], total, places=1)
            self.assertIn('heuristic', rep['note'])
            m = rep['metrics']
            self.assertTrue(m['technical']['audit_warnings'] == [])
            self.assertGreater(m['technical']['peak'], 0.5)
            self.assertLessEqual(m['technical']['peak'], 0.93)
            self.assertIn('key', m['harmony'])
            self.assertTrue(m['orchestration']['deviations'])
            self.assertGreater(m['dynamics']['dynamic_range_db'], 0.0)

    def test_actions_are_bounded_and_json_safe(self):
        s = self._score()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            from ensemble import render
            render(s, tmp / 'music.wav', True, mix_report=tmp / 'mix-report.json')
            rep = mc.evaluate(s, tmp)
            acts = mc.suggest_actions(rep, s)
            self.assertTrue(acts)
            cand = json.loads(json.dumps(s))
            notes = mc.apply_actions(cand, acts)
            self.assertTrue(notes)
            json.dumps(cand)
            for t in cand['tracks']:
                self.assertGreaterEqual(t['gain'], 0.02)
                self.assertLessEqual(t['gain'], 1.0)
            # tempo edits keep duration exact
            tm = tempo.TempoMap.from_score(cand)
            end = max(e[0] + e[1] for t in cand['tracks'] for e in t['events'])
            if 'duration_s' in cand and 'tempo_map' in cand:
                self.assertAlmostEqual(tm.duration(end), cand['duration_s'], delta=0.05)

    def test_critique_rounds_and_best_kept(self):
        s = self._score(seconds=8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'take'
            rep = mc.critique(s, out, rounds=3)
            self.assertLessEqual(rep['rounds'], 3)
            self.assertGreaterEqual(rep['best_round'], 1)
            self.assertGreaterEqual(rep['best_total'], rep['baseline_total'] - 1e-9)
            hist = json.loads((out / 'critic.json').read_text())
            self.assertEqual(len(hist['rounds']), rep['rounds'])
            best_kept = [h for h in hist['rounds'] if h['kept']]
            self.assertEqual(rep['best_round'], max(h['round'] for h in best_kept))
            self.assertTrue((out / 'music.wav').exists())
            self.assertTrue((out / 'score.json').exists())
            self.assertTrue((out / 'mix-report.json').exists())
            md = (out / 'critic-report.md').read_text()
            self.assertIn('启发式', md)
            self.assertIn('Round 1', md)
            self.assertIn('最佳轮次', md)
            # top-level stems exist and align with the delivered score
            sc = json.loads((out / 'score.json').read_text())
            self.assertEqual(len(list(out.glob('music.*.wav'))), len(sc['tracks']))
            self.assertEqual(len(sc['tracks']), len(s['tracks']))
            with self.assertRaises(FileExistsError):
                mc.critique(s, out, rounds=1)

    def test_prepare_upgrades_legacy_roles_and_missing_blocks(self):
        legacy = comp.compose('piano flute strings', 3, seconds=6, bpm=80, concert=True, modern=False)
        legacy['engine'] = 'synth'
        s, tm = mc._prepare(legacy)
        self.assertTrue(all('role' in t for t in s['tracks']))
        self.assertIn('main_lead', [t['role'] for t in s['tracks']])
        for key in ('performance', 'acoustics', 'mix'):
            self.assertIn(key, s)
        self.assertTrue(mc.dynamic_roles(s))


if __name__ == '__main__':
    unittest.main()
