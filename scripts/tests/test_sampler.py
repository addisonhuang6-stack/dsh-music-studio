import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ensemble
import sampler
from compose import compose

class Samples(unittest.TestCase):
    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sampler,'ROOT',Path(tmp)):
            sampler.regions.cache_clear()
            (Path(tmp)/'GeneralUser-GS.sf2').write_bytes(b'RIFF'+(2048).to_bytes(4,'little')+b'sfbk')
            with self.assertRaises(ValueError):
                sampler.select('auto','horn')
            sampler.regions.cache_clear()

    def test_notes(self):
        self.assertEqual([sampler.note(x) for x in ('a4','g#3','60','c-1')],[69,56,60,0])
        self.assertEqual(sampler.vlq(128),bytes([129,0]))

    def test_chinese(self):
        score=compose('小提琴、圆号、定音鼓',5)
        self.assertEqual([t['instrument'] for t in score['tracks']],['violin','horn','timpani'])

    def test_region(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sampler,'ROOT',Path(tmp)):
            sampler.regions.cache_clear()
            root=Path(tmp)/'VSCO'
            root.mkdir()
            (root/'FHornSus.sfz').write_text('<region> sample=horn sample.wav pitch_keycenter=a4')
            signal=np.sin(np.arange(44100)*440*2*np.pi/44100)
            ensemble.save(root/'horn sample.wav',np.column_stack((signal,signal)))
            engine,bank=sampler.select('auto','horn')
            self.assertEqual(engine,'vsco')
            audio=sampler.sample_tone(bank,81,.35,.5,44100)
            self.assertEqual(np.argmax(abs(np.fft.rfft(audio,44100))),880)
            sampler.regions.cache_clear()

    @unittest.skipUnless(os.getenv('DSH_TEST_LIBRARIES'),'requires installed samples')
    def test_real_banks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for engine,name in [('gm','piano'),('vpo','viola'),('vsco','violin')]:
                score=compose(name,1,seconds=3)
                score['engine']=engine
                out=Path(tmp)/'test.wav'
                self.assertEqual(ensemble.render(score,out,True),[engine])
                with wave.open(str(out)) as w:
                    self.assertEqual(w.getnframes(),132300)
                    self.assertGreater(abs(np.frombuffer(w.readframes(132300),'<i2')).max(),500)
                self.assertEqual(out.read_bytes(),out.with_suffix('.1-'+name+'.wav').read_bytes())

if __name__=='__main__':
    unittest.main()
