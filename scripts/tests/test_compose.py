import sys, tempfile, unittest, wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from compose import compose,render,STYLES
import numpy as np

class Composer(unittest.TestCase):
    def test_arc(self):
        for brief in ['24秒 悲伤到希望 钢琴 长笛 80BPM','24-second sad to hopeful piano flute 80 BPM']:
            s=compose(brief,42)
            self.assertEqual(s['sections'],[dict(start_s=0,mood='sad'),dict(start_s=12,mood='hopeful')])
            self.assertEqual([t['instrument'] for t in s['tracks']],['piano','flute'])
            self.assertEqual(s['tracks'][0]['events'][-1][2],72)

    def test_seed_and_style(self):
        a=compose('happy',1)
        self.assertEqual(a,compose('happy',1))
        self.assertNotEqual(a['tracks'],compose('happy',2)['tracks'])
        self.assertNotEqual(a['tracks'],compose('sad',1)['tracks'])

    def test_exclusions(self):
        s=compose('1 minute dance without drums',1)
        self.assertEqual(s['duration_s'],60)
        self.assertFalse({'kick','hat','snare'} & {t['instrument'] for t in s['tracks']})

    def test_render(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'test.wav'
            for mood in [*STYLES,'snare']:
                s=compose(mood,7,seconds=1.31,bpm=30)
                render(s,out,True)
                with wave.open(str(out)) as f:
                    self.assertEqual(f.getnframes(),57771)
                    data=np.frombuffer(f.readframes(f.getnframes()),'<i2')
                    self.assertGreater(abs(data).max(),1000)
                    self.assertEqual(data[-1],0)

    def test_limits(self):
        for text in ['0 seconds','11 minutes','301 bpm']:
            with self.assertRaises(ValueError):
                compose(text,1)

if __name__=='__main__':
    unittest.main()
