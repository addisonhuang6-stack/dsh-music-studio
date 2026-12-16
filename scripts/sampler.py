"""Offline GM rendering and a deliberately limited SFZ region reader."""
import functools
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import wave

import numpy as np

ROOT = Path(os.environ.get('DSH_SAMPLES', '~/.dsh/music-library/samples')).expanduser()
GM = dict(piano=0, bell=9, organ=19, guitar=24, bass=32, violin=40, viola=41,
          cello=42, contrabass=43, harp=46, timpani=47, strings=48, choir=52,
          trumpet=56, trombone=57, tuba=58, horn=60, saxophone=65, oboe=68,
          bassoon=70, clarinet=71, piccolo=72, flute=73, kick=0, snare=0, hat=0)
DRUM_KEYS = dict(kick=36, snare=38, hat=42)
VSCO = dict(horn='FHornSus', violin='ViolinEnsSusVib', cello='CelloEnsSusVib',
            flute='FluteSusVib', timpani='Timpani')
VPO = {n:n+'-SEC-sustain' for n in ('cello','viola','flute','trumpet','trombone',
                                    'bassoon','clarinet','oboe')}
VPO.update(violin='1st-violin-SEC-sustain', contrabass='bass-SEC-sustain',
           harp='harp-sustain', horn='french-horn-SEC-sustain', timpani='timpani-hit')
ENGINES = ('auto','gm','vsco','vpo','synth')

def note(value):
    if value.isdigit():
        return int(value)
    letter, sharp, octave = re.fullmatch(r'([a-g])(#?)(-?\d+)',value.lower()).groups()
    return 12*(int(octave)+1)+'c d ef g a b'.index(letter)+bool(sharp)

def complete(path, signature):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        header = stream.read(12)
    return (header[:4]==b'RIFF' and header[8:]==signature and
            int.from_bytes(header[4:8],'little')+8<=path.stat().st_size)

@functools.lru_cache(maxsize=40)
def regions(engine,name):
    if engine=='vsco' and name in VSCO:
        root=ROOT/'VSCO'
        patch=root/(VSCO[name]+'.sfz')
    elif engine=='vpo' and name in VPO:
        root=ROOT/'Virtual-Playing-Orchestra3'
        patch=next(root.glob('*/'+VPO[name]+'.sfz'),None)
    else:
        return []
    if not patch or not patch.is_file():
        return []
    text=patch.read_text(errors='replace').replace(chr(92),'/')
    text=re.sub(r'//[^\n]*','',text)
    base=re.search(r'default_path=(.*)',text)
    folder=patch.parent/(base[1].strip() if base else '')
    result=[]
    for block in text.split('<region>')[1:]:
        sample=re.search(r'\bsample=(.+?)(?=\s+\w+=|$)',block,re.M)
        key=re.search(r'\b(?:pitch_keycenter|key)=([a-gA-G#0-9-]+)',block)
        if sample and key:
            path=(folder/sample[1].strip()).resolve()
            if path.is_relative_to(root.resolve()) and complete(path,b"WAVE"):
                result.append((note(key[1]),path))
    return result

@functools.lru_cache(maxsize=24)
def pcm(path):
    with wave.open(str(path),'rb') as w:
        data=w.readframes(w.getnframes())
        width=w.getsampwidth()
        if width==3:
            raw=np.frombuffer(data,np.uint8).reshape(-1,3).astype(np.int32)
            x=((raw[:,0]<<8)|(raw[:,1]<<16)|(raw[:,2]<<24))/2147483648.
        elif width in (2,4):
            x=np.frombuffer(data,'<i'+str(width))/2**(8*width-1)
        else:
            raise ValueError(f'Unsupported sample format: {path}')
        return x.reshape(-1,w.getnchannels()).mean(axis=1),w.getframerate()

def sample_tone(bank,pitch,length,velocity,rate):
    center=min(bank,key=lambda item:abs(item[0]-pitch))[0]
    variants=[p for k,p in bank if k==center]
    x,sr=pcm(variants[round(velocity*(len(variants)-1))])
    step=sr/rate*2**((pitch-center)/12)
    size=min(round((length+.16)*rate),int(len(x)/step))
    y=np.interp(np.arange(size)*step,np.arange(len(x)),x)
    fade=min(size,round(.16*rate))
    if fade:
        y[-fade:]*=np.linspace(1,0,fade)
    return y/max(.05,abs(y).max(initial=0))

def vlq(n):
    b=[n&127]
    while n>127:
        n>>=7
        b.insert(0,128|(n&127))
    return bytes(b)

def gm_track(tr,beat,frames,rate):
    name=tr['instrument']
    program=tr.get('program',GM[name])
    if not isinstance(program,int) or not 0<=program<=127:
        raise ValueError('GM program must be 0..127')
    channel=9 if name in DRUM_KEYS else 0
    events=[]
    for start,duration,notes,velocity in tr['events']:
        if not velocity:
            continue
        tick=round(start*beat*1000)
        for n in notes if isinstance(notes,list) else [notes]:
            key=DRUM_KEYS.get(name,n)
            events.append((tick,144+channel,key,max(1,round(velocity*127))))
            events.append((tick+max(1,round(duration*beat*1000)),128+channel,key,0))
    body=bytearray([0,192+channel,program])
    last=0
    for tick,*msg in sorted(events):
        body.extend(vlq(tick-last)+bytes(msg))
        last=tick
    body.extend(bytes([0,255,47,0]))
    # Default MIDI tempo is 500 ms per quarter. 500 PPQ gives millisecond ticks.
    midi=b'MThd'+struct.pack('>IHHH',6,0,1,500)+b'MTrk'+struct.pack('>I',len(body))+body
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(tmp)/'track.mid'
        dest=Path(tmp)/'track.wav'
        src.write_bytes(midi)
        subprocess.run([shutil.which('fluidsynth') or '/opt/homebrew/bin/fluidsynth',
                        '-ni','-q','-R','0','-C','0','-r',str(rate),'-F',dest,
                        ROOT/'GeneralUser-GS.sf2',src],check=True,stdout=subprocess.DEVNULL)
        with wave.open(str(dest),'rb') as w:
            data=np.frombuffer(w.readframes(frames),'<i2').reshape(-1,2).mean(axis=1)
        return np.pad(data,(0,frames-len(data)))/max(512,abs(data).max(initial=0))*max(e[3] for e in tr['events'])

def select(engine,name):
    if engine not in ENGINES or name not in GM:
        raise ValueError(f'Unknown engine or instrument: {engine}/{name}')
    for choice in (('vpo','vsco','gm') if engine=='auto' else (engine,)):
        if choice=='synth':
            return choice,[]
        if choice=='gm':
            sf=ROOT/'GeneralUser-GS.sf2'
            if complete(sf,b"sfbk"):
                return choice,[]
        else:
            bank=regions(choice,name)
            if bank:
                return choice,bank
    raise ValueError(f'No {engine} samples for {name} under {ROOT}')

if __name__ == '__main__':
    import json
    print(json.dumps({
        'gm': complete(ROOT/'GeneralUser-GS.sf2',b'sfbk') and bool(
            shutil.which('fluidsynth') or Path('/opt/homebrew/bin/fluidsynth').is_file()),
        'vsco': {name:len(regions('vsco',name)) for name in VSCO},
        'vpo': {name:len(regions('vpo',name)) for name in VPO},
    },indent=2))
