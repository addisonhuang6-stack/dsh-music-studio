import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import acoustics as ac

SR = 44100


class AcousticsTests(unittest.TestCase):
    def test_stage_layout(self):
        lay = ac.layout()
        self.assertEqual(len({lay[n]['pan'] for n in ('violin', 'viola', 'cello', 'contrabass')}), 4)
        self.assertLess(lay['violin']['pan'], 0)       # first violins left
        self.assertGreater(lay['cello']['pan'], 0)      # cellos right
        self.assertGreater(lay['timpani']['depth'], lay['violin']['depth'])
        self.assertGreater(lay['horn']['depth'], lay['flute']['depth'])
        self.assertLess(lay['trumpet']['depth'], lay['timpani']['depth'])

    def test_per_instrument_parameters(self):
        cfg = dict(ac.DEFAULTS)
        v = ac.position('violin', cfg)
        t = ac.position('timpani', cfg)
        self.assertLess(v['distance_m'], t['distance_m'])
        self.assertLess(v['reverb_send'], t['reverb_send'])
        self.assertLess(v['predelay_ms'], t['predelay_ms'])
        self.assertLess(v['hf_damping'], t['hf_damping'])
        self.assertNotEqual(v['early_ms'], t['early_ms'])
        # explicit stage overrides
        cfg2 = ac.config_from_score({'acoustics': {'stage': 'chamber'}, 'room': 0.28})
        self.assertAlmostEqual(cfg2['wet'], 0.28)
        rep = ac.stage_report({'tracks': [{'instrument': 'violin'}, {'instrument': 'timpani'}]}, cfg2)
        self.assertEqual(rep['stage'], 'chamber')
        self.assertEqual(len(rep['tracks']), 2)
        self.assertIn('predelay_ms', rep['tracks'][0])

    def test_spatialize_stereo_and_determinism(self):
        rng = np.random.default_rng(1)
        x = (rng.normal(size=SR) * 0.1).astype('f')
        cfg = dict(ac.DEFAULTS)
        y1, info = ac.spatialize(x, {'instrument': 'violin'}, cfg, SR, 0)
        y2, _ = ac.spatialize(x, {'instrument': 'violin'}, cfg, SR, 0)
        self.assertEqual(y1.shape, (SR, 2))
        self.assertTrue(np.array_equal(y1, y2))
        self.assertGreater(float(np.abs(y1).max()), 0.01)
        # panning places energy on the correct side
        left = ac.spatialize(x, {'instrument': 'violin'}, cfg, SR, 0)[0]
        right = ac.spatialize(x, {'instrument': 'cello'}, cfg, SR, 0)[0]
        self.assertGreater(float(np.sqrt(np.mean(left[:, 0] ** 2))), float(np.sqrt(np.mean(left[:, 1] ** 2))))
        self.assertGreater(float(np.sqrt(np.mean(right[:, 1] ** 2))), float(np.sqrt(np.mean(right[:, 0] ** 2))))

    def test_wet_dry_and_room_override(self):
        rng = np.random.default_rng(2)
        x = (rng.normal(size=SR) * 0.05).astype('f')
        wet_cfg = ac.config_from_score({'acoustics': True, 'room': 0.34})
        dry_cfg = ac.config_from_score({'acoustics': True, 'room': 0.0})
        yw, iw = ac.spatialize(x, {'instrument': 'horn'}, wet_cfg, SR, 1)
        yd, idr = ac.spatialize(x, {'instrument': 'horn'}, dry_cfg, SR, 1)
        self.assertFalse(np.array_equal(yw, yd))
        self.assertGreater(iw['reverb_send'], idr['reverb_send'])
        self.assertGreater(float(np.sqrt(np.mean(yw ** 2))), float(np.sqrt(np.mean(yd ** 2))))
        self.assertEqual(ac.config_from_score({'bpm': 100}), None)  # legacy scores untouched

    def test_distant_source_is_darker(self):
        rng = np.random.default_rng(3)
        x = (rng.normal(size=SR * 2) * 0.05).astype('f')
        cfg = dict(ac.DEFAULTS)
        near, _ = ac.spatialize(x, {'instrument': 'flute', 'depth': 0.05, 'pan': 0}, cfg, SR, 0)
        far, _ = ac.spatialize(x, {'instrument': 'flute', 'depth': 0.95, 'pan': 0}, cfg, SR, 0)
        def hi_share(y):
            m = y.mean(axis=1)
            sp = np.abs(np.fft.rfft(m)) ** 2
            fr = np.fft.rfftfreq(len(m), 1 / SR)
            return float(sp[(fr > 5000) & (fr < 16000)].sum() / (sp.sum() + 1e-20))
        self.assertGreater(hi_share(near), hi_share(far))


if __name__ == '__main__':
    unittest.main()
