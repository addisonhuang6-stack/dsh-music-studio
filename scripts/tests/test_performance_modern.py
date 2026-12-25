import os
import random
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import performance as perf
import sampler
import tempo

SR = 44100


def _write_sine(path, freq, seconds=2.0, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    x = (np.sin(2 * np.pi * freq * t) * 0.6 * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as w:
        w.setparams((1, 2, sr, 0, 'NONE', ''))
        w.writeframes(x.tobytes())


def _make_bank(tmp):
    root = Path(tmp)
    _write_sine(root / 'sine.wav', 220.0)
    sfz = root / 'test.sfz'
    sfz.write_text('<group> lovel=0 hivel=127\n<region> key=a3 sample=sine.wav\n')
    return list(perf.parse_patch(sfz, root))


def _inst_freq(y, sr, t0, t1):
    seg = np.asarray(y[int(t0 * sr):int(t1 * sr)], dtype=float)
    if len(seg) < 10:
        return 0.0
    seg = seg - seg.mean()
    zc = np.where(np.diff(np.signbit(seg)))[0]
    if len(zc) < 2:
        return 0.0
    a = np.abs(seg[zc])
    b = np.abs(seg[zc + 1])
    frac = a / np.maximum(1e-12, a + b)
    times = (zc + frac) / sr
    return (len(times) - 1) / 2.0 / max(1e-9, times[-1] - times[0])


def _onset(y, threshold=0.01):
    idx = np.where(np.abs(y) > threshold)[0]
    return float(idx[0]) / SR if len(idx) else None


class PerformanceModernTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bank = _make_bank(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, tr, tempo_map=None, options=None, seed=3, frames=None):
        tm = tempo_map or tempo.TempoMap.constant(60.0)  # 1 beat = 1 second
        frames = frames or int(tm.duration(max(e[0] + e[1] for e in tr['events'])) * SR + SR)
        with mock.patch.object(perf, 'patch_bank', return_value=self.bank):
            return perf.perform_modern(tr, 'vpo', tm, frames, SR, seed, 0.7, options)

    def test_legacy_dispatch_is_unchanged(self):
        tr = dict(instrument='violin', articulation='legato',
                  events=[[0, 1, 57, .8], [1, 1, 60, .8]])
        with mock.patch.object(perf, 'patch_bank', return_value=self.bank):
            a = perf.perform(tr, 'vpo', 1.0, SR * 3, SR, 5, .7)
            b = perf._perform_legacy(tr, 'vpo', 1.0, SR * 3, SR, 5, .7)
        self.assertTrue(np.array_equal(a, b))

    def test_tempo_aware_onsets(self):
        tm = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120, 'curve': 'step'}])
        tr = dict(instrument='violin', articulation='sustain', events=[[4, 1, 57, .8]])
        y = self._run(tr, tm, None)
        self.assertAlmostEqual(_onset(y), tm.time_for_start(4), delta=0.012)

    def test_vibrato_and_determinism(self):
        tr = dict(instrument='violin', articulation='sustain', events=[[0, 2.5, 57, .8]])
        opts = dict(perf.PERF_DEFAULTS, vibrato=1.0, portamento=0.0, breath=0.0, dynamics=0.0,
                    humanize=0.0, strum=0.0, bowing=0.0)
        yv = self._run(tr, None, opts, seed=11)
        yv2 = self._run(tr, None, opts, seed=11)
        y0 = self._run(tr, None, None, seed=11)
        self.assertTrue(np.array_equal(yv, yv2))
        fr_v = _inst_freq(yv, SR, 1.0, 1.25)
        fr_0 = _inst_freq(y0, SR, 1.0, 1.25)
        self.assertAlmostEqual(fr_0, 220.0, delta=2.0)
        # vibrato (9 cents -> +/-1.1 Hz) makes instantaneous frequency wander
        fv = [_inst_freq(yv, SR, 0.9 + i * 0.12, 0.9 + (i + 1) * 0.12) for i in range(8)]
        f0 = [_inst_freq(y0, SR, 0.9 + i * 0.12, 0.9 + (i + 1) * 0.12) for i in range(8)]
        self.assertGreater(float(np.std(fv)), 0.20)
        self.assertLess(float(np.std(f0)), 0.15)

    def test_portamento_glides(self):
        opts = dict(perf.PERF_DEFAULTS, vibrato=0.0, portamento=1.0, humanize=0.0,
                    dynamics=0.0, breath=0.0, bowing=0.0)
        # voice-level: connected note glides from previous pitch to the new pitch
        region = self.bank[0]
        with mock.patch.object(perf, 'patch_bank', return_value=self.bank):
            y, info = perf._modern_voice(region, 60, 1.5, SR, 'legato', 'violin', True, opts,
                                         57, None, 0.0, random.Random(2))
            y0, _ = perf._modern_voice(region, 60, 1.5, SR, 'legato', 'violin', True,
                                       dict(opts, portamento=0.0), 57, None, 0.0, random.Random(2))
        self.assertGreater(info['glide_ms'], 40)
        self.assertAlmostEqual(_inst_freq(y, SR, 0.5, 0.8), 261.63, delta=3.0)
        early_p, early_0 = _inst_freq(y, SR, 0.02, 0.06), _inst_freq(y0, SR, 0.02, 0.06)
        self.assertLess(early_p, early_0 - 8.0)       # starts nearer the previous pitch
        self.assertGreater(early_p, 225.0)
        # end-to-end: connected legato notes wire prev_pitch through perform_modern
        tr = dict(instrument='violin', articulation='legato', events=[[0, .8, 57, .8], [.8, 1.2, 60, .8]])
        yp = self._run(tr, None, opts, seed=2)
        y0m = self._run(tr, None, dict(opts, portamento=0.0), seed=2)
        self.assertFalse(np.array_equal(yp, y0m))
        self.assertGreater(float(np.abs(yp - y0m).max()), 2e-3)

    def test_pitch_bend(self):
        tr = dict(instrument='violin', articulation='sustain', events=[[0, 2.0, 57, .8]],
                  pitch_bend=[[0, 0.0], [1.0, 2.0]], pan=0)
        opts = dict(perf.PERF_DEFAULTS, vibrato=0.0, portamento=0.0, humanize=0.0,
                    dynamics=0.0, breath=0.0, bowing=0.0, pitch_bend=True)
        yb = self._run(tr, None, opts, seed=1)
        y0 = self._run(tr, None, dict(opts, pitch_bend=False), seed=1)
        f_early = _inst_freq(yb, SR, 0.04, 0.11)
        f_late = _inst_freq(yb, SR, 1.5, 1.8)
        self.assertAlmostEqual(f_early, 220.0, delta=4.0)
        self.assertGreater(f_late, 235.0)             # +2 semitones -> ~246.9 Hz
        self.assertAlmostEqual(_inst_freq(y0, SR, 1.5, 1.8), 220.0, delta=4.0)

    def test_breath_and_dynamics(self):
        tr = dict(instrument='flute', articulation='sustain', events=[[0, 2.5, 60, .8]])
        opts = dict(perf.PERF_DEFAULTS, vibrato=0.0, portamento=0.0, humanize=0.0,
                    dynamics=1.0, breath=1.0, strum=0.0, bowing=0.0)
        yb = self._run(tr, None, opts, seed=4)
        y0 = self._run(tr, None, None, seed=4)
        def rms(seg):
            return float(np.sqrt(np.mean(seg ** 2)))
        end_b, mid_b = rms(yb[int(2.0 * SR):int(2.25 * SR)]), rms(yb[int(1.0 * SR):int(1.3 * SR)])
        end_0, mid_0 = rms(y0[int(2.0 * SR):int(2.25 * SR)]), rms(y0[int(1.0 * SR):int(1.3 * SR)])
        self.assertLess(end_b / mid_b, end_0 / mid_0 * 0.93)
        # phrase-end breath trims the note slightly
        tr2 = dict(instrument='flute', articulation='legato', events=[[0, .9, 60, .8], [1.4, .6, 60, .8]])
        yb2 = self._run(tr2, None, dict(opts, dynamics=0.0), seed=4)
        y02 = self._run(tr2, None, None, seed=4)
        def last_energy(y, a, b):
            idx = np.where(np.abs(y[int(a * SR):int(b * SR)]) > 0.01)[0]
            return (a + idx[-1] / SR) if len(idx) else a
        self.assertLess(last_energy(yb2, 0.5, 1.3), last_energy(y02, 0.5, 1.3) - 0.01)

    def test_humanize_and_strum(self):
        tr = dict(instrument='flute', articulation='sustain', events=[[0.25, .8, 60, .8]])
        opts = dict(perf.PERF_DEFAULTS, humanize=1.0, vibrato=0.0, dynamics=0.0, breath=0.0)
        a = self._run(tr, None, opts, seed=5)
        b = self._run(tr, None, opts, seed=5)
        c = self._run(tr, None, opts, seed=6)
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        on0 = _onset(self._run(tr, None, dict(opts, humanize=0.0), seed=5))
        self.assertNotAlmostEqual(_onset(a), on0, places=3)
        # guitar strum spreads a chord over ~10-30 ms
        trc = dict(instrument='guitar', articulation='sustain', events=[[0, 1.0, [57, 61, 64], .8]])
        opts_s = dict(perf.PERF_DEFAULTS, strum=1.0, humanize=0.0, vibrato=0.0,
                      dynamics=0.0, portamento=0.0, breath=0.0)
        ys = self._run(trc, None, opts_s, seed=7)
        y0 = self._run(trc, None, dict(opts_s, strum=0.0), seed=7)
        e_s = float(np.sqrt(np.mean(ys[:int(0.012 * SR)] ** 2)))
        e_0 = float(np.sqrt(np.mean(y0[:int(0.012 * SR)] ** 2)))
        self.assertLess(e_s, e_0)

    @unittest.skipUnless(os.getenv('DSH_TEST_LIBRARIES'), 'requires installed samples')
    def test_gm_timed_pitch_bend_and_vibrato(self):
        tm = tempo.TempoMap([{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120, 'curve': 'linear'}])
        tr = dict(instrument='flute', engine='gm', program=78,
                  events=[[0, 2, 77, .8]], pitch_bend=[[0, 0.0], [1.0, 1.5]])
        y = sampler.gm_track_timed(tr, tm, int(3.2 * SR), SR,
                                   options=dict(perf.PERF_DEFAULTS, vibrato=.8, humanize=.5), seed=3)
        y2 = sampler.gm_track_timed(tr, tm, int(3.2 * SR), SR,
                                    options=dict(perf.PERF_DEFAULTS, vibrato=.8, humanize=.5), seed=3)
        self.assertTrue(np.array_equal(y, y2))
        self.assertGreater(float(np.abs(y).max()), 0.05)
        self.assertEqual(len(sampler._pitch_wheel(0.0)), 3)
        self.assertLess(sampler._pitch_wheel(-2.0)[1] + 128 * sampler._pitch_wheel(-2.0)[2], 8192)
        self.assertGreater(sampler._pitch_wheel(2.0)[1] + 128 * sampler._pitch_wheel(2.0)[2], 8192)


if __name__ == '__main__':
    unittest.main()
