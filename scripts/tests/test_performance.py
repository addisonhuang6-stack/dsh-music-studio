import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import performance as perf
import sampler
from compose import compose, develop
from ensemble import render, save, RATE
from refine import audit, balance, refine, repair_repeats


class Performance(unittest.TestCase):
    def test_group_overrides_and_round_robin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sfz=root/'test.sfz'
            lines=[]
            for pos in (1,2):
                lines.append(f'<group> seq_length=2 seq_position={pos}')
                for lo,hi in [(0,63),(64,127)]:
                    file=f'{lo} take {pos}.wav'
                    save(root/file,np.ones((100,2))*.4)
                    lines.append(f'<region> key=c4 lovel={lo} hivel={hi} sample={file}')
            sfz.write_text('\n'.join(lines))
            bank=list(perf.parse_patch(sfz,root))
            for v,c,expected in [(.4,0,'0 take 1.wav'),(.8,1,'64 take 2.wav'),(.8,2,'64 take 1.wav')]:
                self.assertEqual(perf.layers(bank,60,v,c)[0][0].path.name,expected)

    def test_sustain(self):
        x=np.sin(np.arange(10000)*.05)
        y=perf.sustain(x,64000)
        self.assertEqual(len(y),64000)
        self.assertLess(abs(np.diff(y)).max(),.06)
        self.assertGreater(np.std(y[-5000:]),.4)

    def test_room_and_stems(self):
        score=compose('piano guitar',7,seconds=3,concert=True)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'a.wav'
            render(score,out,True)
            def read(path):
                with wave.open(str(path)) as f:
                    self.assertEqual(f.getnframes(),3*RATE)
                    return np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
            a=read(out)
            stems=sum(read(p) for p in out.parent.glob('a.*.wav'))
            self.assertLessEqual(abs(a-stems).max(),1)
            score['room']=0
            render(score,out)
            self.assertFalse(np.array_equal(read(out),a))

    def test_repeated_attacks(self):
        score={'tracks':[dict(instrument='harp',events=[[0,1,50,.5],[0,2,50,.3],[1,1,50,.4]])]}
        self.assertTrue(audit(score))
        self.assertEqual(len(repair_repeats(score)),2)
        self.assertEqual(score['tracks'][0]['events'],[[0,1,50,.5],[1,1,50,.4]])
        self.assertFalse(audit(score))

    def test_range_and_bounded_gain(self):
        score=compose('violin cello',17,seconds=16,concert=True)
        self.assertFalse(audit(score))
        score['tracks'][0]['events'][0][2]=32
        self.assertTrue(audit(score))
        self.assertEqual(balance(score,[-50,-10]),[3.,-3.])

    def test_recapitulation(self):
        motif=[0,1,4,2]
        self.assertEqual(develop(motif,4,16),[0,-1,-4,-2])
        self.assertEqual(develop(motif,8,16),[0,1,1,2])
        self.assertEqual(develop(motif,12,16),motif)

    def test_two_pass(self):
        s=compose('piano flute',9,seconds=5,concert=True)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'album'
            review=refine(s,out)
            self.assertEqual(review['after']['mix']['seconds'],5)
            self.assertEqual(review,json.loads((out/'review.json').read_text()))
            with self.assertRaises(FileExistsError):
                refine(s,out)

    @unittest.skipUnless(os.getenv('DSH_TEST_LIBRARIES'),'requires installed samples')
    def test_live_patches(self):
        for name,art in [('cello','staccato'),('timpani','roll'),('violin','tremolo'),
                         ('viola','pizzicato'),('horn','legato')]:
            bank=perf.patch_bank(sampler.ROOT,'vpo',name,art)
            self.assertTrue(bank)
            pitch=bank[0].center
            tr=dict(instrument=name,events=[[0,.5,pitch,.8],[.5,.5,pitch,.8]],articulation=art)
            def run(seed):
                return perf.perform(tr,'vpo',1,RATE,RATE,seed,.7)
            y=run(42)
            self.assertGreater(abs(y).max(),.01)
            self.assertTrue(np.array_equal(y,run(42)))
            self.assertFalse(np.array_equal(y,run(41)))
        self.assertEqual(len(perf.layers(bank,60,.8,0)),2)


if __name__=='__main__':
    unittest.main()
