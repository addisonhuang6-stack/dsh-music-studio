"""Opt-in performance of selected VPO / VSCO patches and stereo room effects."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import math
import random
import re

import numpy as np

import sampler

STRINGS = {'violin','viola','cello','contrabass'}
SHORT = {'pizzicato','staccato'}
ARTS = SHORT | {'sustain','legato','tremolo','roll','auto'}


@dataclass(frozen=True)
class Region:
    center: int
    path: object
    lo: int
    hi: int
    minimum: int
    maximum: int
    position: int
    cents: float
    fade_in: tuple
    fade_out: tuple

    def weight(self, v):
        def ramp(pair):
            a, b = pair
            return min(1, max(0, (v-a)/max(1,b-a)))
        return math.sqrt(ramp(self.fade_in)*(1-ramp(self.fade_out)))


def parse_patch(patch, root):
    text = patch.read_text(errors='replace').replace(chr(92), '/')
    text = re.sub(r'//[^\n]*', '', text)
    base = re.search(r'default_path=(.*)', text)
    folder = patch.parent/(base[1].strip() if base else '')
    global_ops, group = {}, {}
    for tag, body in re.findall(r'<(global|group|region)>([^<]*)', text):
        ops = dict(re.findall(r'(\w+)\s*=\s*(.+?)(?=\s+\w+\s*=|$)',body,re.M))
        if tag == 'global':
            global_ops, group = ops, {}
            continue
        if tag == 'group':
            group = ops
            continue
        op = global_ops | group | ops
        key = op.get('pitch_keycenter',op.get('key'))
        if key is None or 'sample' not in op:
            continue
        path = (folder/op['sample'].strip()).resolve()
        if not path.is_relative_to(root.resolve()) or not sampler.complete(path,b'WAVE'):
            continue
        yield Region(sampler.note(key),path,
                     sampler.note(op.get('lokey',key)),sampler.note(op.get('hikey',key)),
                     int(op.get('lovel',0)),int(op.get('hivel',127)),
                     int(op.get('seq_position',1)),float(op.get('tune',0)),
                     (int(op.get('xfin_lovel',-1)),int(op.get('xfin_hivel',0))),
                     (int(op.get('xfout_lovel',127)),int(op.get('xfout_hivel',128))))


@lru_cache(maxsize=100)
def patch_bank(root, engine, name, art):
    if engine == 'vsco':
        base = root/'VSCO'
        patch = base/(sampler.VSCO[name]+'.sfz')
    else:
        base = root/'Virtual-Playing-Orchestra3'
        stem = sampler.VPO[name]
        if art not in ('sustain','legato'):
            stem = stem.rsplit('-',1)[0]+'-'+art
        patch = next(base.glob('*/'+stem+'.sfz'),None)
    if not patch or not patch.is_file():
        return ()
    return tuple(parse_patch(patch,base))


def layers(bank, pitch, velocity, count):
    """Honor key ranges, velocity splits, crossfades and round-robin positions."""
    v = max(1,round(127*velocity))
    def distance(r):
        return (max(0,r.lo-pitch,pitch-r.hi), max(0,r.minimum-v,v-r.maximum))
    best = min(map(distance,bank))
    rows = [r for r in bank if distance(r)==best]
    positions = sorted({r.position for r in rows})
    pos = positions[count%len(positions)]
    rows = [r for r in rows if r.position==pos]
    weighted = [(r,r.weight(v)) for r in rows if r.weight(v)>0]
    if not weighted:
        return [(rows[0],1)]
    if all(w==1 for _,w in weighted):
        return [weighted[count%len(weighted)]]
    return weighted


def sustain(x, size):
    """Repeat the body, blending both sides of each join without replaying the attack."""
    if size<=len(x) or len(x)<128:
        return x[:size]
    start, stop = len(x)//4, 3*len(x)//4
    fade = min(3600,(stop-start)//4)
    a = np.linspace(0,1,fade)
    y = np.empty(size)
    y[:stop] = x[:stop]
    while stop<size:
        y[stop-fade:stop] = y[stop-fade:stop]*(1-a)+x[start:start+fade]*a
        n = min(size-stop,len(x)//2-fade)
        y[stop:stop+n] = x[start+fade:start+fade+n]
        stop += n
    return y


def voice(region, pitch, seconds, rate, art, name, connected):
    x,sr = sampler.pcm(region.path)
    step = sr/rate*2**((pitch-region.center+region.cents/100)/12)
    short = art in SHORT
    release = .075 if short else .22 if name in ('harp','timpani') else .14
    length = round((seconds+release)*rate)
    can_loop = not short and (name not in ('harp','timpani') or art=='roll')
    if can_loop and len(x) < length*step:
        x = sustain(x,math.ceil(length*step)+1)
    n = min(length,int(len(x)/step))
    y = np.interp(np.arange(n)*step,np.arange(len(x)),x)
    y /= max(.05,abs(y).max(initial=0))
    attack = min(n,round(rate*(.065 if connected else .003)))
    tail = min(n,round(release*rate))
    if attack:
        y[:attack] *= np.sin(np.linspace(0,np.pi/2,attack))
    if tail:
        y[-tail:] *= np.cos(np.linspace(0,np.pi/2,tail))
    if short:
        y *= np.exp(-np.arange(n)/(rate*.23))
    return y


def perform(tr, engine, beat, frames, rate, seed, amount):
    name = tr['instrument']
    mono = np.zeros(frames,dtype=np.float32)
    rng = random.Random(seed)
    counts = defaultdict(int)
    previous = None
    for start,length,notes,vel in sorted(tr['events'],key=lambda e:e[0]):
        art = tr.get('articulation','auto')
        for change in tr.get('articulations',[]):
            if change[0]<=start<change[1]:
                art = change[2]
        if art not in ARTS:
            raise ValueError(f'Unknown articulation {art}')
        automatic = art=='auto'
        if automatic:
            art = ('staccato' if length*beat<=.4 and name not in ('harp','timpani')
                   and engine=='vpo' else 'sustain')
        if engine!='vpo' and art not in ('sustain','legato'):
            raise ValueError(f'{engine} has no {art} patch for {name}')
        bank = patch_bank(sampler.ROOT,engine,name,art)
        if not bank and automatic:
            art = 'sustain'
            bank = patch_bank(sampler.ROOT,engine,name,art)
        if not bank:
            raise ValueError(f'Missing patch {engine}/{name}/{art}')
        # Never advance a downbeat or move the first attack before a cue.
        delay = rng.uniform(0,.012)*amount if start%4 else 0
        i = round((start*beat+delay)*rate)
        velocity = min(1,vel*(1+rng.uniform(-.04,.04)*amount))
        connected = (previous is not None and art=='legato' and
                     abs(start-previous)*beat<.085)
        previous = start+length
        duration = length*beat
        if art=='legato':
            duration += .045
        elif art=='staccato':
            duration = min(.28,.78*duration)
        for pitch in notes if isinstance(notes,list) else [notes]:
            key = art,pitch
            for region,weight in layers(bank,pitch,velocity,counts[key]):
                data = voice(region,pitch,duration,rate,art,name,connected)
                n = min(len(data),frames-i)
                if n>0:
                    mono[i:i+n] += data[:n]*(velocity*weight)
            counts[key] += 1
    return mono


@lru_cache(maxsize=4)
def impulse(rate, channel):
    rng = np.random.default_rng(918+channel)
    t = np.arange(round(rate*1.4))/rate
    h = rng.normal(size=len(t))*np.exp(-5.7*t)
    h[t<.041] = 0
    h = np.convolve(h,[.2,.6,.2],mode='same')
    h /= np.linalg.norm(h)
    for ms,amp in [(19,.65),(34,.45),(52,.3)]:
        h[round(rate*(ms+channel*4)/1000)] += amp
    return h.astype('f')


def room(mono, rate, channel):
    """Blockwise convolution keeps memory bounded even for long scores."""
    h = impulse(rate,channel)
    block = 1<<(len(h)*2-1).bit_length()
    hop = block-len(h)+1
    kernel = np.fft.rfft(h,block)
    wet = np.zeros(len(mono),dtype='f')
    for i in range(0,len(mono),hop):
        chunk = mono[i:i+hop]
        if chunk.any():
            response = np.fft.irfft(np.fft.rfft(chunk,block)*kernel,block)
            n = min(len(mono)-i,block)
            wet[i:i+n] += response[:n]
    return wet
