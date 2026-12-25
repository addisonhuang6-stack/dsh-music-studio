import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mixing as mx

SR = 44100


def tone(freq, seconds=1.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return np.sin(2 * np.pi * freq * t) * amp


def peak_db(x):
    return 20 * np.log10(max(1e-12, float(np.max(np.abs(x)))))


class MixingTests(unittest.TestCase):
    def test_biquad_shapes(self):
        # peaking boost raises only the neighbourhood of its centre frequency
        f = np.array([50.0, 300.0, 1000.0, 3000.0, 8000.0])
        g = 20 * np.log10(np.abs(mx.response('peaking', 1000, 6.0, 1.0, SR, f)) + 1e-12)
        self.assertGreater(g[2], 5.0)
        self.assertLess(abs(g[0]), 0.5)
        self.assertLess(abs(g[4]), 0.5)
        hp = 20 * np.log10(np.abs(mx.response('highpass', 200, q=0.707, sr=SR, freqs=f)) + 1e-12)
        self.assertLess(hp[0], -20)
        self.assertGreater(hp[3], -1.0)
        hs = 20 * np.log10(np.abs(mx.response('highshelf', 6000, 4.0, 0.7, SR, f)) + 1e-12)
        self.assertGreater(hs[4], 2.0)

    def test_eq_chain_changes_band_only(self):
        x = tone(300) + tone(1000) + tone(5000)
        y = mx.apply_chain(x, [dict(type='peaking', freq=1000, q=1.0, gain_db=6.0)], SR)
        def band(z, f):
            sp = np.abs(np.fft.rfft(z))
            fr = np.fft.rfftfreq(len(z), 1 / SR)
            return 20 * np.log10(sp[(fr > f * 0.9) & (fr < f * 1.1)].max())
        self.assertAlmostEqual(band(y, 1000) - band(x, 1000), 6.0, delta=0.8)
        self.assertAlmostEqual(band(y, 300) - band(x, 300), 0.0, delta=0.8)
        self.assertAlmostEqual(band(y, 5000) - band(x, 5000), 0.0, delta=0.8)
        # stereo and longer-than-block overlap-add
        x3 = np.tile(x, 3)
        xs = np.stack([x3, x3], axis=1)
        ys = mx.apply_chain(xs, [dict(type='highpass', freq=400, q=0.707, gain_db=0.0)], SR,
                            block=1 << 14, tail=4096)
        self.assertEqual(ys.shape, xs.shape)
        self.assertLess(band(ys[:SR, 0], 300) - band(xs[:SR, 0], 300), -0.5)

    def test_compressor_static_curve(self):
        x = np.zeros((SR * 2, 2), dtype='f')
        x[:SR] = 0.05
        x[SR:] = 0.8
        y, info = mx.compressor(x, SR, threshold_db=-12, ratio=4.0, attack_ms=5, release_ms=60)
        self.assertGreater(info['max_gr_db'], 5.0)
        rms_in = 20 * np.log10(np.sqrt(np.mean(x[SR:] ** 2)))
        rms_out = 20 * np.log10(np.sqrt(np.mean(y[SR:] ** 2)))
        self.assertLess(rms_out, rms_in - 5.0)
        # stereo-linked: both channels receive the same gain
        x2 = np.stack([x[:, 0], x[:, 0] * 0.5], axis=1)
        y2, _ = mx.compressor(x2, SR, threshold_db=-12, ratio=4.0)
        g0 = y2[:, 0] / np.maximum(1e-9, x2[:, 0])
        g1 = y2[:, 1] / np.maximum(1e-9, x2[:, 1])
        mask = np.abs(x2[:, 0]) > 1e-3
        self.assertTrue(np.allclose(g0[mask], g1[mask], atol=1e-3))
        # quiet signal untouched (below threshold)
        q = (np.ones((SR, 2), dtype='f') * 0.002)
        yq, iq = mx.compressor(q, SR, threshold_db=-20, ratio=4.0)
        self.assertLess(iq['max_gr_db'], 0.2)

    def test_compressor_return_gain(self):
        x = np.random.default_rng(0).normal(size=(SR, 2)).astype('f') * 0.3
        y, info, g = mx.compressor(x, SR, threshold_db=-18, ratio=3.0, return_gain=True)
        self.assertEqual(g.shape, (SR,))
        self.assertTrue(np.allclose(y, x * g[:, None], atol=1e-6))

    def test_sidechain_ducks_target(self):
        key = np.zeros((SR * 2, 2), dtype='f')
        key[SR:SR + 4410] = 0.8
        tgt = np.ones((SR * 2, 2), dtype='f') * 0.2
        y, info = mx.sidechain_compress(tgt, key, SR, depth_db=6.0, attack_ms=5, release_ms=120)
        active = 20 * np.log10(np.sqrt(np.mean(y[SR:SR + 4410] ** 2)))
        before = 20 * np.log10(np.sqrt(np.mean(tgt[SR:SR + 4410] ** 2)))
        self.assertGreater(before - active, 1.5)
        self.assertLess(abs(y[0, 0] - tgt[0, 0]), 0.01)
        self.assertLess(info['max_gr_db'], 6.5)
        # explicit sidechain job runs inside process()
        score = {'tracks': [{'instrument': 'kick', 'role': 'rhythm'},
                            {'instrument': 'bass', 'role': 'bass'}]}
        stems = [key * 0.5, tgt.copy()]
        out = mx.process(score, stems, SR, dict(sidechain=dict(source='kick', targets=['bass'],
                                                               depth_db=4.0)))
        self.assertEqual(len(out['report']['sidechain']), 1)
        self.assertIn('bass', out['report']['sidechain'][0]['targets'])

    def test_limiter_brickwall(self):
        x = np.zeros((SR, 2), dtype='f')
        x[1000:1100] = 1.5
        x[20000:20200] = 1.2
        y, info, g = mx.limiter(x, SR, ceiling_db=-1.0, lookahead_ms=6, return_gain=True)
        self.assertLessEqual(peak_db(y), -0.99)
        self.assertGreater(info['max_gr_db'], 3.0)
        self.assertEqual(len(g), SR)
        self.assertTrue(np.all(g <= 1.0 + 1e-6))

    def test_width_and_bass_mono(self):
        t = np.arange(SR) / SR
        hi = np.stack([np.sin(2 * np.pi * 2000 * t), np.sin(2 * np.pi * 2000 * t + 0.5)], axis=1) * .2
        lo = np.stack([np.sin(2 * np.pi * 80 * t), np.sin(2 * np.pi * 80 * t + 1.0)], axis=1) * .2
        self.assertGreater(mx._rms(mx.stereo_width(hi, 1.6, SR)[:, 0] - mx.stereo_width(hi, 1.6, SR)[:, 1]),
                           mx._rms(hi[:, 0] - hi[:, 1]))
        mono = mx.stereo_width(hi, 0.0, SR)
        self.assertLess(mx._rms(mono[:, 0] - mono[:, 1]), 1e-6)
        folded = mx.stereo_width(lo, 1.0, SR, bass_mono_hz=150)
        side = folded[:, 0] - folded[:, 1]
        self.assertLess(mx._rms(side), mx._rms(lo[:, 0] - lo[:, 1]) * 0.6)

    def test_masking_detection(self):
        t = np.arange(SR * 3) / SR
        lead = np.stack([np.sin(2 * np.pi * 880 * t) * .3] * 2, axis=1)
        pad_same = np.stack([np.sin(2 * np.pi * 880 * t) * .25] * 2, axis=1)
        rep = mx.detect_masking([lead, pad_same], SR, ['main_lead', 'harmony'], ['lead', 'pad'])
        self.assertGreater(rep['masking_index'], 0.3)
        self.assertIn('880', '880')
        self.assertEqual(rep['lead_tracks'], ['lead'])
        self.assertTrue(rep['conflicts'])
        other = np.stack([np.sin(2 * np.pi * 5000 * t) * .05] * 2, axis=1)
        rep2 = mx.detect_masking([lead, other], SR, ['main_lead', 'harmony'], ['lead', 'pad'])
        self.assertLess(rep2['masking_index'], 0.1)
        self.assertGreater(rep2['clarity_db'], rep['clarity_db'])

    def test_dynamic_eq(self):
        rng = np.random.default_rng(5)
        x = (rng.normal(size=(SR * 2, 2)) * .05).astype('f')
        x[SR:] *= 8
        y, info = mx.dynamic_eq(x, SR, [dict(freq=3000, q=1.0, threshold_db=-32, ratio=3.0, max_cut_db=3.0)])
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(info and info[0]['max_gr_db'] > 2.0)
        self.assertLess(mx._rms(y[SR:]), mx._rms(x[SR:]))
        self.assertLess(abs(mx._rms(y[:SR // 2]) - mx._rms(x[:SR // 2])), 0.02)

    def test_process_stems_sum_and_report(self):
        rng = np.random.default_rng(7)
        n = SR * 3
        stems = [rng.normal(size=(n, 2)).astype('f') * 0.03 for _ in range(4)]
        score = {'tracks': [{'instrument': 'violin', 'role': 'main_lead'},
                            {'instrument': 'flute', 'role': 'counter_melody'},
                            {'instrument': 'cello', 'role': 'bass'},
                            {'instrument': 'piano', 'role': 'rhythm'}]}
        out = mx.process(score, stems, SR, {'auto_eq': True, 'auto_compress': True,
                                            'sidechain': 'auto', 'auto_dynamic_eq': False})
        self.assertEqual(len(out['stems']), 4)
        self.assertLess(float(np.max(np.abs(sum(out['stems']) - out['mix']))), 1e-4)
        rep = out['report']
        self.assertIn('masking_before', rep)
        self.assertIn('masking_after', rep)
        self.assertLessEqual(rep['masking_after']['masking_index'], rep['masking_before']['masking_index'] + 0.02)
        self.assertLessEqual(rep['master']['peak'], 0.921)
        self.assertEqual(len(rep['eq_plans']), 4)
        self.assertTrue(all('highpass' in [b['type'] for b in v] for v in rep['eq_plans'].values()))
        # no single global EQ: piano rhythm and violin lead differ
        self.assertNotEqual(rep['eq_plans']['violin'], rep['eq_plans']['piano'])
        # explicit per-track override / disabled auto EQ
        out2 = mx.process(score, stems, SR, {'auto_eq': False, 'auto_compress': False, 'sidechain': False})
        self.assertEqual(out2['report']['eq_plans']['violin'], [])
        self.assertEqual(out2['report']['sidechain'], [])
        json.dumps(out2['report'])

    def test_role_aware_sidechain_follows_active_lead(self):
        rng = np.random.default_rng(3)
        n = SR * 8
        t = np.arange(n) / SR
        violin = np.zeros((n, 2), dtype='f')
        flute = np.zeros((n, 2), dtype='f')
        piano = np.zeros((n, 2), dtype='f')
        # first 4 s: violin is the (silent) main lead, flute is a loud counter-melody;
        # second 4 s: flute becomes the main lead.  The bed should only duck when
        # the *active* lead actually plays.
        flute[:] = (rng.normal(size=(n, 2)) * 0.2).astype('f')
        piano[:] = (np.sin(2 * np.pi * 330 * t) * 0.15).astype('f')[:, None] * np.ones((1, 2))
        score = {
            'tracks': [
                {'instrument': 'violin', 'role': 'main_lead',
                 'role_map': [{'start_beat': 0, 'end_beat': 4, 'role': 'main_lead'},
                              {'start_beat': 4, 'end_beat': 8, 'role': 'counter_melody'}]},
                {'instrument': 'flute', 'role': 'main_lead',
                 'role_map': [{'start_beat': 0, 'end_beat': 4, 'role': 'counter_melody'},
                              {'start_beat': 4, 'end_beat': 8, 'role': 'main_lead'}]},
                {'instrument': 'piano', 'role': 'rhythm'},
            ],
            'sections': [{'start_beat': 0, 'start_s': 0.0}, {'start_beat': 4, 'start_s': 4.0}],
            'tempo_map': [{'beat': 0, 'bpm': 60}, {'beat': 8, 'bpm': 60}],
        }
        base = mx.process(score, [violin, flute, piano], SR,
                          {'auto_eq': False, 'auto_compress': False, 'sidechain': False,
                           'auto_dynamic_eq': False})
        out = mx.process(score, [violin, flute, piano], SR,
                         {'auto_eq': False, 'auto_compress': False, 'sidechain': 'auto',
                          'auto_dynamic_eq': False})
        jobs = out['report']['sidechain']
        self.assertEqual(len(jobs), 1)
        self.assertTrue(jobs[0].get('follow_roles'))
        self.assertEqual(jobs[0]['source'], ['violin', 'flute'])
        self.assertEqual([s['source'] for s in jobs[0]['sections']], [['violin'], ['flute']])

        def db(x):
            return 20 * np.log10(max(1e-12, float(np.sqrt(np.mean(x ** 2)))))
        p0, p1 = base['stems'][2], out['stems'][2]
        first = db(p1[:SR * 4]) - db(p0[:SR * 4])
        second = db(p1[SR * 4:]) - db(p0[SR * 4:])
        self.assertLess(abs(first), 0.25)      # silent lead -> no ducking
        self.assertLess(second, -0.5)           # active lead -> bed is ducked
        # explicit role-aware job works too
        out2 = mx.process(score, [violin, flute, piano], SR,
                          {'auto_eq': False, 'auto_compress': False, 'auto_dynamic_eq': False,
                           'sidechain': {'source': 'auto', 'targets': ['piano'],
                                         'follow_roles': True, 'depth_db': 2.0}})
        self.assertTrue(out2['report']['sidechain'][0].get('follow_roles'))
        self.assertEqual(out2['report']['sidechain'][0]['targets'], ['piano'])



if __name__ == '__main__':
    unittest.main()
