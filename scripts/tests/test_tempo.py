import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tempo


class TempoMapTests(unittest.TestCase):
    def test_constant_matches_legacy(self):
        tm = tempo.TempoMap.constant(120)
        self.assertTrue(tm.is_constant)
        for b in (0, 1, 3.5, 16, 64):
            self.assertAlmostEqual(tm.time(b), b * 60 / 120, places=9)
            self.assertAlmostEqual(tm.time_for_start(b), b * 60 / 120, places=9)
            self.assertAlmostEqual(tm.beat(tm.time(b)), b, places=9)
        self.assertEqual(tm.duration(32), 16.0)

    def test_step_changes_and_auto_duration(self):
        tm = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120}])
        self.assertEqual(tm.time(0), 0.0)
        self.assertAlmostEqual(tm.time(4), 4.0, places=9)
        self.assertAlmostEqual(tm.time(8), 6.0, places=9)
        self.assertAlmostEqual(tm.duration(8), 6.0, places=9)
        self.assertEqual(tm.bpm_at(3.9), 60.0)
        self.assertEqual(tm.bpm_at(4.0), 120.0)
        self.assertAlmostEqual(tm.beat(5.0), 6.0, places=9)

    def test_linear_and_ease_ramps(self):
        lin = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120, 'curve': 'linear'}])
        self.assertAlmostEqual(lin.time(4), 60 * 4 * math.log(2) / 60, places=9)
        self.assertAlmostEqual(lin.beat(lin.time(2.5)), 2.5, places=7)
        self.assertAlmostEqual(lin.bpm_at(2), 90.0, places=9)
        ease = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120, 'curve': 'ease'}])
        self.assertGreater(ease.time(4), lin.time(4))   # smoothstep holds the slow start longer
        self.assertLess(ease.time(4), 4.0)
        for b in (0.5, 2.0, 3.7):
            self.assertAlmostEqual(ease.beat(ease.time(b)), b, places=6)

    def test_holds_and_fermata(self):
        tm = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 60, 'hold_s': 1.5},
                             {'beat': 8, 'bpm': 60}])
        self.assertAlmostEqual(tm.time(4), 4.0, places=9)          # arrival before the hold
        self.assertAlmostEqual(tm.time_for_start(4), 5.5, places=9)  # note on beat 4 starts after it
        self.assertAlmostEqual(tm.time(8), 9.5, places=9)
        self.assertAlmostEqual(tm.duration(8), 9.5, places=9)
        self.assertAlmostEqual(tm.beat(4.7), 4.0, places=9)          # during the hold the beat stays
        self.assertAlmostEqual(tm.beat(6.0), 4.5, places=9)
        # top-level holds shortcut
        tm2 = tempo.TempoMap.from_score({'bpm': 60, 'tempo_map': [{'beat': 0, 'bpm': 60}, {'beat': 8, 'bpm': 60}],
                                         'holds': [{'beat': 4, 'seconds': 2.0}]})
        self.assertAlmostEqual(tm2.time_for_start(4), 6.0, places=9)
        self.assertAlmostEqual(tm2.duration(8), 10.0, places=9)

    def test_span_sections_and_negative_extrapolation(self):
        tm = tempo.TempoMap([{'beat': 0, 'bpm': 90}, {'beat': 8, 'bpm': 90, 'hold_s': 0.5},
                             {'beat': 16, 'bpm': 120, 'curve': 'linear'}])
        t0, t1, d = tm.span(8, 2)
        self.assertAlmostEqual(t1 - t0, d, places=9)
        self.assertAlmostEqual(t0, tm.time_for_start(8), places=9)
        self.assertAlmostEqual(tm.time(-2), -2 * 60 / 90, places=9)
        secs = tm.sections([{'start_beat': 0, 'name': 'A'}, {'start_beat': 8, 'name': 'B'}])
        self.assertEqual(secs[0]['start_s'], 0.0)
        self.assertAlmostEqual(secs[1]['start_s'], tm.time_for_start(8), places=3)

    def test_validation(self):
        with self.assertRaises(ValueError):
            tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 20}])
        with self.assertRaises(ValueError):
            tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 80, 'curve': 'bogus'}])
        with self.assertRaises(ValueError):
            tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 0, 'bpm': 80}])
        with self.assertRaises(ValueError):
            tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 80, 'hold_s': -1}])
        with self.assertRaises(ValueError):
            tempo.TempoMap.from_score({'tracks': []})

    def test_from_score_legacy_and_summary_json_safe(self):
        tm = tempo.TempoMap.from_score({'bpm': 100})
        self.assertTrue(tm.is_constant)
        self.assertEqual(tm.points, [{'beat': 0.0, 'bpm': 100.0, 'curve': 'step', 'hold_s': 0.0}])
        import json
        json.dumps(tm.summary())
        tm2 = tempo.TempoMap.from_score({'bpm': 100, 'tempo_map': [{'beat': 0, 'bpm': 80},
                                                                   {'beat': 4, 'bpm': 120, 'curve': 'ease'}]})
        self.assertFalse(tm2.is_constant)
        self.assertAlmostEqual(tm2.bpm_at(0), 80.0)


if __name__ == '__main__':
    unittest.main()
