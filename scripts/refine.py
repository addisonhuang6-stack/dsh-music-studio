"""Render and measure an instrumental score, rebalance by role, verify the revision."""
import argparse
from pathlib import Path
from copy import deepcopy
import json
import math
import tempfile
import wave

import numpy as np

from ensemble import render, RATE

# Conservative sounding ranges for this arranger. Warnings, not physical limits.
RANGES = dict(violin=(55,100), viola=(48,86), cello=(36,79), contrabass=(28,67),
              horn=(34,77), trumpet=(54,86), trombone=(40,72), tuba=(28,65),
              flute=(60,96), piccolo=(74,108), oboe=(58,91), bassoon=(34,75),
              clarinet=(50,92), timpani=(36,57), harp=(24,103), piano=(21,108))


def audit(score):
    warnings = []
    for i,tr in enumerate(score['tracks'],1):
        name = tr['instrument']
        low,high = RANGES.get(name,(0,127))
        outside = set()
        overlaps = 0
        last = {}
        for start,duration,chord,_ in sorted(tr['events'],key=lambda e:e[0]):
            for key in chord if isinstance(chord,list) else [chord]:
                if not low<=key<=high:
                    outside.add(key)
                if last.get(key,0)>start+1e-6:
                    overlaps+=1
                last[key]=start+duration
        if outside:
            warnings.append(f'{i} {name}: check register {sorted(outside)}')
        if overlaps:
            warnings.append(f'{i} {name}: {overlaps} overlapping repeated notes')
    return warnings


def db(power):
    return round(10*math.log10(max(1e-12,power)),2)


def measure(path,sections=()):
    with wave.open(str(path),'rb') as w:
        if (w.getnchannels(),w.getframerate(),w.getsampwidth())!=(2,RATE,2):
            raise ValueError('Expected stereo 44.1 kHz PCM16')
        frames=w.getnframes()
        starts=[round(s['start_s']*RATE) for s in sections] or [0]
        bounds=starts+[frames]
        power=[]
        peak=0
        windows=[]
        for start,end in zip(bounds,bounds[1:]):
            if not 0<=start<end<=frames:
                raise ValueError('Invalid section boundaries')
            w.setpos(start)
            energy=0
            for pos in range(start,end,RATE//5):
                data=np.frombuffer(w.readframes(min(end-pos,RATE//5)),'<i2').astype(float)/32768
                peak=max(peak,float(abs(data).max()))
                windows.append(float(np.mean(data**2)))
                energy+=windows[-1]*len(data)
            power.append(db(energy/(2*(end-start))))
    if peak<=1e-5 or peak>=.9999:
        raise ValueError(f'Silence or clipping: {path.name}')
    return dict(seconds=frames/RATE,peak=round(peak,5),sections_dbfs=power,
                active_dbfs=db(np.mean([x for x in windows if x>max(windows)*.001])))


def readings(folder,score):
    mix=measure(folder/'music.wav',score.get('sections',[]))
    if 'duration_s' in score and round(mix['seconds']*RATE)!=round(score['duration_s']*RATE):
        raise ValueError('Incorrect output duration')
    parts=[]
    for i,tr in enumerate(score['tracks'],1):
        name=tr['instrument']
        path=folder/f'music.{i}-{name}.wav'
        if tr.get('gain',.7)==0:
            parts.append(None)
            continue
        part=measure(path)
        if part['seconds']!=mix['seconds']:
            raise ValueError(f'Misaligned stem {i}')
        parts.append(part['active_dbfs'])
    return dict(mix=mix,tracks_dbfs=parts)


def assign_roles(score):
    """Use the first pitched melodic track as the lead unless one is declared."""
    has_lead=any(t.get('role')=='lead' for t in score['tracks'])
    for t in score['tracks']:
        if 'role' in t or t.get('gain',.7)==0:
            continue
        name=t['instrument']
        if name in ('tuba','bass','contrabass'):
            role='bass'
        elif name in ('kick','snare','hat','timpani','bell'):
            role='accent'
        elif not has_lead:
            role='lead'
            has_lead=True
        else:
            role='support'
        t['role']=role


def balance(score,levels):
    """Adjust only declared roles. Limit the change to 3 dB per track."""
    offsets={'lead':2,'support':-3,'pulse':-2,'bass':-1,'accent':-4}
    center=np.median([v for v in levels if v is not None])
    gains=[]
    for t,level in zip(score['tracks'],levels):
        role=t.get('role')
        if role not in offsets or level is None:
            gains.append(0)
            continue
        change=float(np.clip((center+offsets[role]-level)*.65,-3,3))
        gain=t.get('gain',.7)
        t['gain']=min(1,gain*10**(change/20))
        gains.append(round(20*math.log10(t['gain']/gain),2))
    return gains


def repair_repeats(score):
    """Keep chord voicings intact. Merge or trim only single-note retriggers."""
    repairs = []
    for index,tr in enumerate(score['tracks'],1):
        previous = {}
        clean = []
        for e in sorted(tr['events'], key=lambda e:e[0]):
            start,length,key,vel = e
            if isinstance(key,list):
                clean.append(e)
                continue
            old = previous.get(key)
            if old and old[0]+old[1]>start+1e-6:
                repairs.append(dict(track=index,beat=start,note=key))
                if start==old[0]:
                    old[1]=max(length,old[1])
                    old[3]=max(vel,old[3])
                    continue
                old[1]=start-old[0]
            previous[key]=e
            clean.append(e)
        tr['events']=clean
    return repairs


def refine(source,out):
    score=deepcopy(source)
    score['concert']=True
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    assign_roles(score)
    report=dict(initial_warnings=audit(score))
    report['repairs']=repair_repeats(score)
    report['warnings']=audit(score)
    with tempfile.TemporaryDirectory() as tmp:
        render(score,Path(tmp)/'music.wav',True)
        report['before']=readings(Path(tmp),score)
    report['changes_db']=balance(score,report['before']['tracks_dbfs'])
    out.mkdir(parents=True)
    report['engines']=render(score,out/'music.wav',True)
    report['after']=readings(out,score)
    for name,item in [('score',score),('review',report)]:
        (out/(name+'.json')).write_text(json.dumps(item,indent=2,ensure_ascii=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('score',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    print(json.dumps(refine(json.loads(args.score.read_text()),args.output),indent=2))
