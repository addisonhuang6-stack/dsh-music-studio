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


def _perform_legacy(tr, engine, beat, frames, rate, seed, amount):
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


# ===========================================================================
#  Modern performance layer (opt-in; the legacy ``perform_legacy`` above is
#  kept untouched so old scores keep their exact rendering).
# ===========================================================================
PERF_DEFAULTS = dict(
    realism=True,
    vibrato=0.7,        # 0..1 depth of the per-instrument vibrato model
    portamento=0.7,     # 0..1 glide between connected legato notes
    breath=0.8,         # 0..1 wind phrasing / breath envelope
    dynamics=0.6,       # 0..1 long-note swell / taper
    humanize=0.8,       # 0..1 timing + velocity humanisation
    strum=0.7,          # 0..1 chord spread for plucked/struck instruments
    pitch_bend=True,    # honour track.pitch_bend (semitones over beats)
    bowing=0.7,         # 0..1 string bow pressure / phrase release
)

# instrument -> (vibrato cents at strength 1, rate Hz)
VIBRATO = dict(violin=(9.0, 5.6), viola=(8.0, 5.4), cello=(9.0, 5.2), contrabass=(5.0, 4.8),
               strings=(8.0, 5.4), flute=(7.0, 5.0), oboe=(6.0, 5.4), clarinet=(5.0, 4.8),
               bassoon=(4.0, 4.6), saxophone=(8.0, 4.8), horn=(5.0, 4.6), trumpet=(4.0, 5.0),
               trombone=(4.0, 4.6), tuba=(3.0, 4.4), choir=(7.0, 5.2))
# instrument -> (max interval semitones at strength 1, glide ms at strength 1)
PORTAMENTO = dict(violin=(4, 70), viola=(4, 75), cello=(4, 85), contrabass=(5, 90),
                  strings=(4, 80), flute=(3, 55), oboe=(3, 60), clarinet=(3, 60),
                  bassoon=(3, 65), saxophone=(4, 60), horn=(4, 70), trumpet=(3, 55),
                  trombone=(4, 70), choir=(3, 70))
BREATH = {'flute', 'piccolo', 'oboe', 'clarinet', 'bassoon', 'saxophone', 'horn', 'trumpet',
          'trombone', 'tuba'}
STRINGS = {'violin', 'viola', 'cello', 'contrabass', 'strings'}
STRUM = dict(guitar=(14.0, 22.0), harp=(16.0, 30.0), piano=(2.0, 6.0), organ=(0.0, 0.0))
# humanisation window (ms) per instrument family at strength 1
TIMING_MS = dict(strings=10.0, winds=6.0, brass=8.0, keyboard=3.0, band=4.0, percussion=2.0,
                 choir=9.0, other=5.0)


def _family(name):
    if name in ('violin', 'viola', 'cello', 'contrabass', 'strings'):
        return 'strings'
    if name in ('flute', 'piccolo', 'oboe', 'clarinet', 'bassoon', 'saxophone'):
        return 'winds'
    if name in ('horn', 'trumpet', 'trombone', 'tuba'):
        return 'brass'
    if name in ('piano', 'harp', 'organ', 'bell', 'glock'):
        return 'keyboard'
    if name in ('guitar', 'bass'):
        return 'band'
    if name in ('kick', 'snare', 'hat', 'timpani'):
        return 'percussion'
    if name == 'choir':
        return 'choir'
    return 'other'


def realism_options(score, track=None):
    """Merge score/track ``performance`` blocks with defaults.

    Returns ``None`` when neither asks for the modern performance model, so
    callers can keep the legacy behaviour.
    """
    raw = None
    if score is not None and score.get('performance'):
        raw = score['performance']
    if track is not None and track.get('performance'):
        raw = track['performance']
    if raw is None or raw is False:
        return None
    opts = dict(PERF_DEFAULTS)
    if isinstance(raw, dict):
        opts.update(raw)
    elif raw is not True:
        raise ValueError('performance must be true/false or an object')
    if not opts.get('realism', True):
        return None
    for key in ('vibrato', 'portamento', 'breath', 'dynamics', 'humanize', 'strum', 'bowing'):
        opts[key] = max(0.0, min(2.0, float(opts[key])))
    return opts


def _tempo_of(tempo_or_beat):
    import tempo as tempo_mod
    if hasattr(tempo_or_beat, 'time_for_start'):
        return tempo_or_beat
    if isinstance(tempo_or_beat, dict):
        return tempo_mod.TempoMap.from_score(tempo_or_beat)
    if isinstance(tempo_or_beat, (int, float)):
        return tempo_mod.TempoMap.constant(60.0 / float(tempo_or_beat))
    raise TypeError('perform expects a TempoMap, score dict or legacy beat length')


def _pitch_bend_fn(tr, tm, opts):
    pts = tr.get('pitch_bend')
    if not pts or not (opts or {}).get('pitch_bend', True):
        return None
    pts = sorted((float(p[0]), float(p[1])) for p in pts)
    if len(pts) == 1:
        return lambda t: pts[0][1]
    bs = np.array([p[0] for p in pts], dtype=float)
    vs = np.array([p[1] for p in pts], dtype=float)

    def fn(t):
        arr = np.asarray(t, dtype=float)
        if arr.ndim == 0:
            return float(np.interp(tm.beat(float(arr)), bs, vs))
        beats = np.array([tm.beat(float(x)) for x in arr], dtype=float)
        return np.interp(beats, bs, vs)
    return fn


def _modern_voice(region, pitch, seconds, rate, art, name, connected, opts, prev_pitch,
                  bend_fn, bend_offset, rng):
    """Tempo-aware voice with vibrato, portamento, pitch bend, breath, dynamics, bow."""
    x, sr = sampler.pcm(region.path)
    short = art in SHORT
    release = .075 if short else .22 if name in ('harp', 'timpani') else .14
    length = max(1, round((seconds + release) * rate))
    n = length
    can_loop = not short and (name not in ('harp', 'timpani') or art == 'roll')
    vib_cents = vib_rate = 0.0
    vib_delay = 0.25
    if opts and not short and art in ('sustain', 'legato') and name in VIBRATO and seconds > 0.45:
        depth, rate_hz = VIBRATO[name]
        vib_cents = depth * float(opts.get('vibrato', 0.0)) * (1 + rng.uniform(-0.15, 0.15))
        vib_rate = rate_hz * (1 + rng.uniform(-0.07, 0.07))
        vib_delay = rng.uniform(0.16, 0.38)
    glide_s = 0.0
    if (opts and connected and art == 'legato' and prev_pitch is not None and
            name in PORTAMENTO and 0 < abs(pitch - prev_pitch) <= 24):
        max_int, ms = PORTAMENTO[name]
        strength = float(opts.get('portamento', 0.0))
        if abs(pitch - prev_pitch) <= max(1.0, max_int * (0.6 + 0.8 * strength)):
            glide_s = (ms * 0.6 + 0.4 * ms * strength) / 1000.0 * min(1.6, 0.6 + abs(pitch - prev_pitch) / 4.0)
    t = np.arange(n, dtype=np.float64) / rate
    if bend_fn is not None or vib_cents > 0 or glide_s > 0:
        dev = np.zeros(n, dtype=np.float64)
        if bend_fn is not None:
            dev += bend_fn(t + bend_offset)
        if glide_s > 0 and prev_pitch is not None:
            u = np.clip(t / glide_s, 0.0, 1.0)
            dev += (prev_pitch - pitch) * (1 - u) ** 2
        if vib_cents > 0:
            ramp = np.clip((t - vib_delay) / 0.22, 0.0, 1.0)
            dev += (vib_cents / 100.0) * ramp * np.sin(2 * math.pi * vib_rate * np.maximum(0.0, t - vib_delay))
        step = (sr / rate) * 2.0 ** ((pitch - region.center + region.cents / 100.0 + dev) / 12.0)
        idx = np.cumsum(step)
        if can_loop and len(x) < float(idx[-1]) + 8:
            x = sustain(x, int(math.ceil(float(idx[-1]))) + 12)
        y = np.interp(idx, np.arange(len(x)), x)
    else:
        base = (sr / rate) * 2.0 ** ((pitch - region.center + region.cents / 100.0) / 12.0)
        if can_loop and len(x) < base * n + 8:
            x = sustain(x, int(math.ceil(base * n)) + 12)
        y = np.interp(np.arange(n) * base, np.arange(len(x)), x)
    y = y / max(.05, float(np.abs(y).max(initial=0)))
    attack = min(n, round(rate * (.065 if connected else .003)))
    tail = min(n, round(release * rate))
    if attack:
        y[:attack] *= np.sin(np.linspace(0, np.pi / 2, attack))
    if tail:
        y[-tail:] *= np.cos(np.linspace(0, np.pi / 2, tail))
    if short:
        y *= np.exp(-np.arange(n) / (rate * .23))
    if opts and not short:
        u = np.linspace(0.0, 1.0, n)
        dyn = float(opts.get('dynamics', 0.0))
        if dyn > 0 and seconds > 0.55:
            y *= 1.0 + dyn * (0.07 * np.sin(np.pi * np.minimum(1.0, u / 0.85)) - 0.06 * u)
        if name in BREATH and float(opts.get('breath', 0.0)) > 0 and seconds > 0.8:
            br = float(opts['breath'])
            y *= 1.0 - br * 0.10 * np.clip((u - 0.72) / 0.28, 0, 1) ** 1.5
        if name in STRINGS and float(opts.get('bowing', 0.0)) > 0 and seconds > 0.6:
            bow = float(opts['bowing'])
            y *= 1.0 + bow * (0.045 * np.sin(np.pi * u) - 0.04 * np.clip((u - 0.8) / 0.2, 0, 1))
    return y.astype(np.float32), dict(vibrato_cents=round(vib_cents, 2), vibrato_hz=round(vib_rate, 2),
                                      glide_ms=round(glide_s * 1000, 1))


def perform_modern(tr, engine, tempo, frames, rate, seed, amount, options=None):
    """Tempo-aware performance.  ``options=None`` = legacy sound with new timing."""
    name = tr['instrument']
    tm = _tempo_of(tempo)
    opts = options
    mono = np.zeros(frames, dtype=np.float32)
    rng = random.Random(seed)
    counts = defaultdict(int)
    previous_pitch = None
    prev_end_s = None
    bend_fn = _pitch_bend_fn(tr, tm, opts)
    events = sorted(tr['events'], key=lambda e: e[0])
    for ei, (start, length, notes, vel) in enumerate(events):
        art = tr.get('articulation', 'auto')
        for change in tr.get('articulations', []):
            if change[0] <= start < change[1]:
                art = change[2]
        if art not in ARTS:
            raise ValueError(f'Unknown articulation {art}')
        automatic = art == 'auto'
        start_s = tm.time_for_start(start)
        end_s = tm.time(start + length)
        duration = max(0.01, end_s - start_s)
        if automatic:
            art = ('staccato' if duration <= .4 and name not in ('harp', 'timpani')
                   and engine == 'vpo' else 'sustain')
        if engine != 'vpo' and art not in ('sustain', 'legato'):
            raise ValueError(f'{engine} has no {art} patch for {name}')
        bank = patch_bank(sampler.ROOT, engine, name, art)
        if not bank and automatic:
            art = 'sustain'
            bank = patch_bank(sampler.ROOT, engine, name, art)
        if not bank:
            raise ValueError(f'Missing patch {engine}/{name}/{art}')
        connected = (art == 'legato' and prev_end_s is not None and (start_s - prev_end_s) < .085)
        # humanisation (legacy timing behaviour when options is None)
        if opts:
            fam = _family(name)
            window = TIMING_MS.get(fam, 5.0) * 0.001 * float(opts.get('humanize', 0.0)) * amount
            delay = (rng.uniform(0.0, window) if start % 4 == 0
                     else rng.uniform(-0.35 * window, 0.65 * window)) if window > 0 else 0.0
            velocity = min(1.0, max(0.01, vel * (1 + rng.uniform(-0.045, 0.045) * amount *
                                                  float(opts.get('humanize', 0.0)))))
            nxt = events[ei + 1][0] if ei + 1 < len(events) else None
            if nxt is None or (tm.time_for_start(nxt) - end_s) > 0.18:
                velocity *= 1.0 - 0.05 * float(opts.get('dynamics', 0.0))
            if prev_end_s is not None and (start_s - prev_end_s) > 0.3:
                velocity *= 1.0 + 0.04 * float(opts.get('dynamics', 0.0))
            velocity = min(1.0, velocity)
        else:
            delay = rng.uniform(0, .012) * amount if start % 4 == 0 else 0.0
            velocity = min(1.0, vel * (1 + rng.uniform(-.04, .04) * amount))
        i0 = round((start_s + delay) * rate)
        chord = list(notes) if isinstance(notes, list) else [notes]
        note_duration = duration
        if art == 'legato':
            note_duration += .045
        elif art == 'staccato':
            note_duration = min(.28, .78 * note_duration)
        if opts and name in BREATH and float(opts.get('breath', 0.0)) > 0 and not connected:
            nxt = events[ei + 1][0] if ei + 1 < len(events) else None
            if (nxt is None or (tm.time_for_start(nxt) - end_s) > 0.22) and note_duration > 0.25:
                note_duration *= 1.0 - 0.055 * float(opts.get('breath', 0.0))
        offsets = [0.0] * len(chord)
        if opts and len(chord) > 1 and name in STRUM:
            lo, hi = STRUM[name]
            strength = float(opts.get('strum', 0.0))
            step = (lo + (hi - lo) * rng.random()) * 0.001 * strength
            if step > 0:
                acc = 0.0
                for k in range(len(chord)):
                    offsets[k] = acc
                    acc += step * rng.uniform(0.75, 1.25)
        for k, pitch in enumerate(chord):
            key = art, pitch
            i = i0 + round(offsets[k] * rate)
            prev = previous_pitch if (len(chord) == 1) else None
            bend_offset = start_s + delay + offsets[k]
            for region, weight in layers(bank, pitch, velocity, counts[key]):
                data, _info = _modern_voice(region, pitch, note_duration, rate, art, name,
                                            connected, opts, prev, bend_fn, bend_offset, rng)
                n = min(len(data), frames - i)
                if n > 0:
                    mono[i:i + n] += data[:n] * (velocity * weight)
            counts[key] += 1
        previous_pitch = chord[0] if len(chord) == 1 else None
        prev_end_s = end_s
    return mono


def perform(tr, engine, tempo_or_beat, frames, rate, seed, amount, options=None):
    """Dispatch: legacy scalar + no options -> exact old code; otherwise modern."""
    if isinstance(tempo_or_beat, (int, float)) and options is None:
        return _perform_legacy(tr, engine, tempo_or_beat, frames, rate, seed, amount)
    return perform_modern(tr, engine, tempo_or_beat, frames, rate, seed, amount, options)
