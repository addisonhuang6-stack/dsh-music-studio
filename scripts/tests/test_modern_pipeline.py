import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compose as comp
import ensemble
import refine as rf
import tempo
from ensemble import render, _render_legacy, uses_modern, RATE


def read_mono(path):
    with wave.open(str(path), 'rb') as w:
        x = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768.0
        return x.reshape(-1, 2)


class LegacyCompatibility(unittest.TestCase):
    def test_scalar_score_uses_legacy_path(self):
        score = {'bpm': 100, 'tracks': [{'instrument': 'piano', 'gain': .7,
                                         'events': [[0, 2, [60, 64, 67], .7], [2, 2, 72, .6]]}]}
        self.assertFalse(uses_modern(score))
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a = tmp / 'a.wav'
            b = tmp / 'b.wav'
            render(score, a)
            _render_legacy(score, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())

    def test_non_concert_compose_identical_to_legacy(self):
        for brief in ['24秒 悲伤到希望 钢琴 长笛 80BPM', 'happy', '1 minute dance without drums']:
            self.assertEqual(comp.compose(brief, 42), comp._compose_legacy(brief, 42))
            self.assertNotIn('tempo_map', comp.compose(brief, 42))

    def test_legacy_refine_output_shape(self):
        s = comp.compose('piano flute', 9, seconds=4, concert=True, modern=False)
        self.assertFalse(uses_modern(s))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'album'
            rev = rf.refine(s, out)
            self.assertEqual(list(rev.keys()),
                             ['initial_warnings', 'repairs', 'warnings', 'before', 'changes_db', 'engines', 'after'])
            self.assertEqual(rev['after']['mix']['seconds'], 4)
            self.assertEqual(rev['warnings'], [])

    def test_legacy_roles_balance_contract(self):
        s = comp.compose('violin cello', 17, seconds=8, concert=True, modern=False)
        self.assertEqual(s['tracks'][0]['role'], 'lead')
        self.assertEqual(s['tracks'][1]['role'], 'support')
        self.assertEqual(rf.balance(s, [-50, -10]), [3.0, -3.0])


class TempoRendering(unittest.TestCase):
    def test_kick_onsets_follow_tempo_map_and_holds(self):
        score = {
            'bpm': 60, 'engine': 'synth', 'concert': True, 'duration_s': 5.2,
            'tempo_map': [{'beat': 0, 'bpm': 60}, {'beat': 2, 'bpm': 120, 'curve': 'step'},
                          {'beat': 4, 'bpm': 120, 'hold_s': 1.0}, {'beat': 6, 'bpm': 120}],
            'tracks': [{'instrument': 'kick', 'role': 'rhythm',
                        'events': [[0, .5, 36, .9], [2, .5, 36, .9], [4, .5, 36, .9], [6, .5, 36, .9]]}],
        }
        tm = tempo.TempoMap.from_score(score)
        self.assertAlmostEqual(tm.time(0), 0.0)
        self.assertAlmostEqual(tm.time(2), 2.0)
        self.assertAlmostEqual(tm.time(4), 3.0)
        self.assertAlmostEqual(tm.time_for_start(4), 4.0)
        self.assertAlmostEqual(tm.time(6), 5.0)
        self.assertAlmostEqual(tm.duration(6), 5.0)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'm.wav'
            render(score, out)
            x = read_mono(out)
            mono = np.abs(x.mean(axis=1))
            # find onset near each expected hit (allow 60 ms)
            for beat in (0, 2, 4, 6):
                exp = tm.time_for_start(beat)
                win = mono[int(max(0, exp - 0.05) * RATE):int((exp + 0.08) * RATE)]
                self.assertGreater(float(win.max()), 0.03, f'no onset near beat {beat}')
            self.assertEqual(len(x), round(5.2 * RATE))

    def test_auto_duration_and_sections(self):
        score = {
            'bpm': 60, 'engine': 'synth',
            'tempo_map': [{'beat': 0, 'bpm': 60}, {'beat': 4, 'bpm': 120, 'curve': 'linear'}],
            'sections': [{'name': 'A', 'start_beat': 0}, {'name': 'B', 'start_beat': 4}],
            'tracks': [{'instrument': 'piano', 'events': [[0, 4, 60, .7], [4, 2, 64, .7]]}],
        }
        tm = tempo.TempoMap.from_score(score)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'm.wav'
            render(score, out)
            with wave.open(str(out)) as w:
                self.assertAlmostEqual(w.getnframes() / RATE, tm.duration(6) + 0.2, places=2)
        secs = tm.sections(score['sections'])
        self.assertAlmostEqual(secs[1]['start_s'], tm.time_for_start(4), places=3)


class ModernComposeAndRefine(unittest.TestCase):
    def _modern(self):
        # synth voices keep the test self-contained (no sample libraries needed)
        return comp.compose('dark to hopeful to epic', seed=7, seconds=12,
                            instruments=['piano', 'flute', 'strings', 'bass', 'kick', 'snare', 'hat'],
                            concert=True)

    def test_modern_compose_contract(self):
        s = self._modern()
        self.assertTrue(uses_modern(s))
        for key in ('tempo_map', 'performance', 'acoustics', 'mix', 'room', 'humanize'):
            self.assertIn(key, s)
        roles = {t['instrument']: t['role'] for t in s['tracks']}
        self.assertEqual(roles['piano'], 'main_lead')
        self.assertEqual(roles['flute'], 'main_lead')
        self.assertEqual(roles['bass'], 'bass')
        self.assertEqual(roles['kick'], 'rhythm')
        self.assertTrue(any(t.get('role_map') for t in s['tracks']))
        # lead switching + declared intent
        fm = next(t for t in s['tracks'] if t['instrument'] == 'flute')
        self.assertIn('main_lead', [x['role'] for x in fm['role_map']])
        self.assertIn('counter_melody', [x['role'] for x in fm['role_map']])
        self.assertEqual(fm.get('lead_intent'), 'unison')
        self.assertEqual(rf.audit(s), [])
        lc = rf.lead_conflicts(s)
        self.assertEqual(lc['messages'], [])
        self.assertTrue(any(a['type'] == 'unison' for a in lc['allowed']))
        # tempo map normalises to exact duration and has section contrast
        tm = tempo.TempoMap.from_score(s)
        self.assertAlmostEqual(tm.duration(max(e[0] + e[1] for t in s['tracks'] for e in t['events'])),
                               12.0, delta=0.03)
        self.assertTrue(tm.is_constant is False)
        bpms = tm.bpms
        self.assertGreater(float(bpms.max() - bpms.min()), 8.0)
        for sec in s['sections']:
            self.assertIn('start_s', sec)
            self.assertIn('start_beat', sec)
        # every pitched note inside conservative ranges; no overlaps after audit
        self.assertEqual(rf.audit(s), [])

    def test_lead_conflict_detection(self):
        base = dict(bpm=100, tracks=[
            {'instrument': 'violin', 'role': 'main_lead', 'events': [[0, 4, 69, .8], [4, 4, 71, .8]]},
            {'instrument': 'flute', 'role': 'main_lead', 'events': [[0, 4, 72, .8], [4, 4, 74, .8]]},
        ])
        # undeclared competition is flagged, with an inferred character
        self.assertTrue(any('competition' in w for w in rf.audit(base)))
        self.assertEqual(rf.lead_conflicts(base)['conflicts'][0]['inferred'], 'counterpoint')
        ok = json.loads(json.dumps(base))
        ok['allow_lead_overlap'] = True
        self.assertFalse(any('competition' in w for w in rf.audit(ok)))
        ok2 = json.loads(json.dumps(base))
        ok2['tracks'][0]['lead_intent'] = 'counterpoint'
        ok2['tracks'][1]['lead_intent'] = 'counterpoint'
        self.assertEqual(rf.audit(ok2), [])
        # same pitches -> inferred unison; interleaved -> call_response
        same = json.loads(json.dumps(base))
        same['tracks'][1]['events'] = [[0, 4, 69, .8], [4, 4, 71, .8]]
        self.assertEqual(rf.lead_conflicts(same)['conflicts'][0]['inferred'], 'unison')
        same['tracks'][0]['lead_intent'] = 'unison'
        same['tracks'][1]['lead_intent'] = 'unison'
        self.assertEqual(rf.audit(same), [])
        call = json.loads(json.dumps(base))
        call['tracks'][0]['events'] = [[0, 2, 69, .8], [4, 2, 71, .8]]
        call['tracks'][1]['events'] = [[2, 2, 72, .8], [6, 2, 74, .8]]
        self.assertEqual(rf.lead_conflicts(call)['conflicts'][0]['inferred'], 'call_response')

    def test_modern_render_and_role_automation(self):
        s = self._modern()
        s['tracks'][0]['events'] = s['tracks'][0]['events'][:20]
        tm = tempo.TempoMap.from_score(s)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = tmp / 'render' / 'music.wav'
            out.parent.mkdir()
            rep = tmp / 'mix-report.json'
            engines = render(s, out, True, mix_report=rep)
            self.assertTrue(rep.exists())
            self.assertEqual(len(list(out.parent.glob('music.*.wav'))), len(s['tracks']))
            mix = read_mono(out)
            stems = sum(read_mono(p) for p in sorted(out.parent.glob('music.*.wav'),
                                                       key=lambda f: int(f.name.split('.')[1].split('-')[0])))
            self.assertLessEqual(float(np.abs(mix - stems).max()) * 32768, 0.7 * len(s['tracks']) + 2)
            r = json.loads(rep.read_text())
            for key in ('duration_s', 'tempo', 'engines', 'tracks', 'acoustics', 'mix'):
                self.assertIn(key, r)
            self.assertAlmostEqual(r['duration_s'], 12.0, delta=0.02)
            self.assertEqual(len(r['acoustics']['tracks']), len(s['tracks']))
            self.assertIn('masking_before', r['mix'])
            self.assertIn('masking_after', r['mix'])
            # room=0 changes the render (acoustics/room wired)
            s2 = json.loads(json.dumps(s))
            s2['room'] = 0.0
            out2 = tmp / 'render2' / 'music.wav'
            out2.parent.mkdir()
            render(s2, out2)
            self.assertFalse(np.array_equal(read_mono(out), read_mono(out2)))
            # refine: role automation + review extras
            album = tmp / 'album'
            rev = rf.refine(s, album)
            self.assertIn('role_automation', rev)
            self.assertIn('role_conflicts', rev)
            self.assertIn('tempo', rev)
            self.assertIn('mix', rev)
            self.assertEqual(rev['warnings'], [])
            self.assertTrue(all('role' in seg for seg in rev['role_sections'][
                next(k for k in rev['role_sections'] if 'flute' in k)]))
            # the recurring role switch is written into expression:
            flute = next(t for t in json.loads((album / 'score.json').read_text())['tracks']
                         if t['instrument'] == 'flute')
            vals = [p[1] for p in flute['expression']]
            self.assertGreater(max(vals) - min(vals), 0.15)

    def test_critic_short_synth_run(self):
        import music_critic as mc
        s = comp.compose('calm to hopeful', seed=5, seconds=8, bpm=80,
                         instruments=['piano', 'flute', 'bass', 'kick', 'snare'], concert=True)
        self.assertEqual(s.get('engine', 'synth'), 'synth')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'critic'
            rep = mc.critique(s, out, rounds=2)
            self.assertLessEqual(rep['rounds'], 2)
            self.assertGreaterEqual(rep['best_total'], rep['baseline_total'])
            for f in ('music.wav', 'score.json', 'critic.json', 'critic-report.md', 'mix-report.json'):
                self.assertTrue((out / f).exists(), f)
            c = json.loads((out / 'critic.json').read_text())
            self.assertIn('启发式', (out / 'critic-report.md').read_text())
            self.assertTrue(c['rounds'])
            self.assertAlmostEqual(sum(mc.WEIGHTS.values()), 1.0, places=9)


if __name__ == '__main__':
    unittest.main()
