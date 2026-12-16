"""Offline additive/FM ensemble. Events: [beat, beats, MIDI or chord, velocity]."""
import argparse, json, subprocess, wave
from pathlib import Path
import numpy as np
import sampler

RATE = 44100
# harmonic amplitudes, attack, exponential decay, vibrato
VOICES = {
    'piano': ([1,.52,.24,.17,.09,.06],.004,2.1,0),
    'guitar': ([1,.62,.08,.3,.14,.04,.1],.002,3.6,0),
    'bass': ([1,.38,.12,.05],.012,1.4,0),
    'flute': ([1,.09,.045],.08,.18,.002),
    'strings': ([1,.65,.42,.32,.26,.19,.14,.12,.09],.14,.12,.003),
    'organ': ([1,.5,0,.32,0,0,0,.15],.015,0,0),
    'bell': ([1],.003,1.7,0),
}
DRUMS = ('kick','snare','hat')

def tone(name, midi, seconds):
    t = np.arange(round(RATE*(seconds+.16)))/RATE
    if name in DRUMS:
        noise = np.random.default_rng(42).normal(size=len(t))
        if name == 'kick':
            x = np.sin(2*np.pi*(48*t+3*(1-np.exp(-35*t))))*np.exp(-10*t)
        elif name == 'hat':
            x = np.diff(noise,prepend=0)*.19*np.exp(-36*t)
        else:
            x = (.34*noise+.42*np.sin(2*np.pi*185*t))*np.exp(-16*t)
    else:
        if not 21 <= midi <= 108:
            raise ValueError('MIDI must be 21..108')
        amps, attack, decay, vib = VOICES[name]
        f = 440*2**((midi-69)/12)
        phase = 2*np.pi*f*t + vib*f/5*np.sin(2*np.pi*5*t)
        x = np.zeros_like(t)
        for k,a in enumerate(amps,1):
            if k*f >= RATE/2:
                break
            h = phase*k
            if name == 'strings':
                part = (np.sin(h*.997)+np.sin(h*1.003)+np.sin(h))/3
            else:
                part = np.sin(h)
            x += a*part*np.exp(-decay*t*(1+.35*(k-1)))
        if name == 'bell':
            for ratio in (2.71,4.13,6.8):
                if f*ratio < RATE/2:
                    x += .44*np.sin(phase*ratio)*np.exp(-ratio*t)
        x *= np.minimum(t/attack,1)
    return x*np.clip(1-(t-seconds)/.16,0,1)

def save(path, samples):
    with wave.open(str(path),'wb') as w:
        w.setparams((2,2,RATE,0,'NONE',''))
        w.writeframes(np.round(samples*32767).astype('<i2').tobytes())

def render(score, out, stems=False):
    bpm = score['bpm']
    if not 30 <= bpm <= 300:
        raise ValueError('BPM must be 30..300')
    beat = 60/bpm
    tracks = score['tracks']
    end = max(e[0]+e[1] for tr in tracks for e in tr['events'])
    if not 0 < end*beat <= 600+1e-9:
        raise ValueError('Render length must be within 10 minutes')
    mix = np.zeros((round((end*beat+.2)*RATE),2),dtype=np.float32)
    frames = len(mix)
    if 'duration_s' in score:
        frames = round(score['duration_s']*RATE)
        if not 1 <= frames <= 600*RATE or frames > len(mix):
            raise ValueError('Score must cover the target duration')
    sources = [sampler.select(tr.get("engine",score.get("engine","synth")),tr["instrument"]) for tr in tracks]
    def track(tr,source):
        engine,bank = source
        mono = np.zeros(len(mix),dtype=np.float32)
        pan, gain = tr.get('pan',0), tr.get('gain',.7)
        if abs(pan)>1 or not 0<=gain<=1:
            raise ValueError('Invalid pan or gain')
        for start,length,notes,vel in tr['events']:
            if start<0 or length<=0 or not 0<=vel<=1:
                raise ValueError('Invalid event')
            if engine=='gm':
                continue
            i = round(start*beat*RATE)
            for n in notes if isinstance(notes,list) else [notes]:
                y = (sampler.sample_tone(bank,n,length*beat,vel,RATE) if bank
                     else tone(tr['instrument'],n,length*beat))
                mono[i:i+len(y)] += y*vel
        if engine=='gm':
            mono = sampler.gm_track(tr,beat,len(mix),RATE).astype(np.float32)
        if 'duration_s' in score:
            fade = min(frames, round(.18*RATE))
            mono[frames-fade:frames] *= np.linspace(1,0,fade)
        return mono[:,None]*np.sqrt(np.array([1-pan,1+pan],dtype='f')/2)*gain
    peak = 0
    for tr,source in zip(tracks,sources):
        audio = track(tr,source)
        peak = max(peak,float(abs(audio).max()))
        mix += audio
    scale = .92/max(peak,float(abs(mix).max()),1e-6)
    save(out,mix[:frames]*scale)
    if stems:
        for i,tr in enumerate(tracks):
            save(out.with_suffix(f".{i+1}-{tr['instrument']}.wav"),track(tr,sources[i])[:frames]*scale)

    return [s[0] for s in sources]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('score',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--stems',action='store_true')
    p.add_argument('--play',action='store_true')
    p.add_argument('--engine',choices=sampler.ENGINES)
    args = p.parse_args()
    score=json.loads(args.score.read_text())
    if args.engine:
        score['engine']=args.engine
    print(render(score,args.out,args.stems))
    if args.play:
        subprocess.run(['afplay',args.out],check=True)
