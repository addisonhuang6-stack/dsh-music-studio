"""Offline ensemble renderer: legacy synth/sampler path + modern tempo-aware path.

Legacy scores (no tempo_map / performance / acoustics / mix / holds / modern
keys) go through ``_render_legacy`` unchanged.  Scores using the new fields are
rendered by ``render_modern``: a shared tempo map, per-instrument performance
models, orchestral stage spatialisation and an automatic mixing stage.
"""
import argparse, json, subprocess, wave
from pathlib import Path
import numpy as np
import sampler
import performance
import tempo
import tracks as trackmod
import acoustics
import mixing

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

def _render_legacy(score, out, stems=False, mix_report=None):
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
    concert = score.get("concert", False)
    wet = score.get('room',.105 if concert else 0)
    timing = score.get('humanize',.65)
    if not 0<=wet<=.5 or not 0<=timing<=1:
        raise ValueError('room must be 0..0.5, humanize must be 0..1')
    def track(tr,source,index):
        engine,bank = source
        mono = np.zeros(len(mix),dtype=np.float32)
        pan, gain = tr.get('pan',0), tr.get('gain',.7)
        if abs(pan)>1 or not 0<=gain<=1:
            raise ValueError('Invalid pan or gain')
        for start,length,notes,vel in tr['events']:
            if start<0 or length<=0 or not 0<=vel<=1:
                raise ValueError('Invalid event')
            if engine=='gm' or (concert and bank):
                continue
            i = round(start*beat*RATE)
            for n in notes if isinstance(notes,list) else [notes]:
                y = (sampler.sample_tone(bank,n,length*beat,vel,RATE) if bank
                     else tone(tr['instrument'],n,length*beat))
                mono[i:i+len(y)] += y*vel
        if concert and bank:
            mono = performance.perform(tr,engine,beat,len(mix),RATE,
                                       score.get('seed',42)+index,timing)
        if engine=='gm':
            mono = sampler.gm_track(tr,beat,len(mix),RATE).astype(np.float32)
        if tr.get('expression'):
            points,levels = np.array(tr['expression'],dtype=float).T
            if np.any(np.diff(points)<=0) or not np.all((levels>=0)&(levels<=2)):
                raise ValueError('Expected ascending expression beats and levels 0..2')
            mono *= np.interp(np.arange(len(mono)),points*beat*RATE,levels)
        audio = mono[:,None]*np.sqrt(np.array([1-pan,1+pan],dtype='f')/2)*gain
        if wet:
            for channel in (0,1):
                audio[:,channel] += performance.room(mono,RATE,channel)*(gain*wet)
        if 'duration_s' in score or wet:
            fade = min(frames, round(.18*RATE))
            audio[frames-fade:frames] *= np.linspace(1,0,fade)[:,None]
        return audio
    peak = 0
    for index,(tr,source) in enumerate(zip(tracks,sources)):
        audio = track(tr,source,index)
        peak = max(peak,float(abs(audio).max()))
        mix += audio
    scale = .92/max(peak,float(abs(mix).max()),1e-6)
    save(out,mix[:frames]*scale)
    if stems:
        for i,tr in enumerate(tracks):
            save(out.with_suffix(f".{i+1}-{tr['instrument']}.wav"),track(tr,sources[i],i)[:frames]*scale)

    return [s[0] for s in sources]


MODERN_KEYS = ('tempo_map', 'holds', 'performance', 'acoustics', 'mix', 'modern')


def uses_modern(score):
    """True when a score opts into any of the new engine features."""
    return any(k in score for k in MODERN_KEYS) or bool(score.get('modern'))


def render_modern(score, out, stems=False, mix_report=None):
    """Tempo-aware concert render with modern performance, acoustics and mix."""
    tracks = score['tracks']
    tm = tempo.TempoMap.from_score(score)
    end_beat = max((e[0] + e[1] for tr in tracks for e in tr['events']), default=0.0)
    if end_beat <= 0:
        raise ValueError('Score has no events')
    total_s = tm.duration(end_beat)
    if not 0 < total_s + .2 <= 600 + 1e-9:
        raise ValueError('Render length must be within 10 minutes')
    full = round((total_s + .2) * RATE)
    frames = full
    if 'duration_s' in score:
        frames = round(float(score['duration_s']) * RATE)
        if not 1 <= frames <= 600 * RATE or frames > full:
            raise ValueError(
                f'Score must cover the target duration: target {float(score["duration_s"]):.3f}s, '
                f'tempo-map {total_s:.3f}s (+0.2s tail = {full / RATE:.3f}s available)')
    concert = score.get('concert', False)
    timing = score.get('humanize', .65)
    if not 0 <= timing <= 1:
        raise ValueError('humanize must be 0..1')
    ac_cfg = acoustics.config_from_score(score)
    wet = score.get('room', .105 if concert else 0)
    if ac_cfg is None and not 0 <= wet <= .5:
        raise ValueError('room must be 0..0.5')
    sources = [sampler.select(tr.get('engine', score.get('engine', 'synth')), tr['instrument'])
               for tr in tracks]
    stems_audio = []
    infos = []
    for index, (tr, source) in enumerate(zip(tracks, sources)):
        engine, bank = source
        gain = tr.get('gain', .7)
        pan = tr.get('pan')
        if not 0 <= gain <= 1:
            raise ValueError('Invalid gain')
        if pan is not None and abs(pan) > 1:
            raise ValueError('Invalid pan')
        opts = performance.realism_options(score, tr)
        mono = np.zeros(full, dtype=np.float32)
        if engine == 'gm':
            mono = sampler.gm_track_timed(tr, tm, full, RATE, options=opts,
                                          seed=score.get('seed', 42) + index)
        elif concert and bank:
            mono = performance.perform(tr, engine, tm, full, RATE,
                                       score.get('seed', 42) + index, timing, options=opts)
        else:
            for start, length, notes, vel in tr['events']:
                if start < 0 or length <= 0 or not 0 <= vel <= 1:
                    raise ValueError('Invalid event')
                t0 = tm.time_for_start(start)
                t1 = tm.time(start + length)
                dur = max(.02, t1 - t0)
                i = round(t0 * RATE)
                for n in notes if isinstance(notes, list) else [notes]:
                    y = (sampler.sample_tone(bank, n, dur, vel, RATE) if bank
                         else tone(tr['instrument'], n, dur))
                    mono[i:i + len(y)] += y * vel
        if tr.get('expression'):
            points, levels = np.array(tr['expression'], dtype=float).T
            if np.any(np.diff(points) <= 0) or not np.all((levels >= 0) & (levels <= 2)):
                raise ValueError('Expected ascending expression beats and levels 0..2')
            xs = [tm.time_for_start(float(p)) for p in points]
            mono *= np.interp(np.arange(len(mono)), np.array(xs) * RATE, levels)
        if ac_cfg is not None:
            stereo, ainfo = acoustics.spatialize(mono, tr, ac_cfg, RATE, index)
            stereo = (stereo * gain).astype(np.float32)
            infos.append(dict(track=index + 1, acoustic=ainfo))
        else:
            p = 0.0 if pan is None else float(pan)
            stereo = mono[:, None] * np.sqrt(np.array([1 - p, 1 + p], dtype='f') / 2) * gain
            if wet:
                for ch in (0, 1):
                    stereo[:, ch] += performance.room(mono, RATE, ch) * (gain * wet)
            stereo = stereo.astype(np.float32)
            infos.append(dict(track=index + 1, pan=p))
        stems_audio.append(stereo)
    mix_enabled = ('mix' in score and score['mix'] is not False)
    mix_rep = None
    if mix_enabled:
        res = mixing.process(score, stems_audio, RATE,
                             score['mix'] if isinstance(score['mix'], dict) else {})
        stems_audio = res['stems']
        mix = res['mix']
        mix_rep = res['report']
    else:
        mix = sum(stems_audio, np.zeros((full, 2), dtype=np.float32))
        peak = max([float(np.abs(s).max()) for s in stems_audio] + [float(np.abs(mix).max())])
        scale = .92 / max(peak, 1e-6)
        mix = mix * scale
        stems_audio = [s * scale for s in stems_audio]
    do_fade = ('duration_s' in score) or (wet > 0 and ac_cfg is None) or (ac_cfg is not None)
    if do_fade:
        fade = min(frames, round(.18 * RATE))
        ramp = np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        mix[frames - fade:frames] *= ramp
        for s in stems_audio:
            s[frames - fade:frames] *= ramp
    mix = mix[:frames]
    stems_audio = [s[:frames] for s in stems_audio]
    save(out, mix)
    if stems:
        for i, (tr, audio) in enumerate(zip(tracks, stems_audio)):
            save(out.with_suffix(f'.{i+1}-{tr["instrument"]}.wav'), audio)
    if mix_report:
        tids = trackmod.track_ids(score)
        # three-way duration report: user target, tempo-map length, actual WAV length
        duration = tempo.duration_report(score, actual_s=frames / RATE, tm=tm, end_beat=end_beat)
        report = dict(
            duration_s=round(frames / RATE, 4), bpm=score.get('bpm'),
            duration=duration,
            track_ids=tids,
            tempo=tm.summary(), engines=[s[0] for s in sources],
            tracks=[dict(index=i + 1, track_index=i + 1, track_id=tids[i],
                         instrument=tr['instrument'], engine=sources[i][0],
                         role=tr.get('role'), gain=tr.get('gain', .7),
                         program=tr.get('program'), **infos[i]) for i, tr in enumerate(tracks)],
            acoustics=acoustics.stage_report(score, ac_cfg) if ac_cfg is not None else None,
            mix=mix_rep,
        )
        Path(mix_report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return [s[0] for s in sources]


def render(score, out, stems=False, mix_report=None):
    """Render a score.  Legacy scores keep the original path byte-for-byte."""
    if uses_modern(score):
        return render_modern(score, out, stems, mix_report=mix_report)
    return _render_legacy(score, out, stems)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('score', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--stems', action='store_true')
    p.add_argument('--play', action='store_true')
    p.add_argument('--engine', choices=sampler.ENGINES)
    p.add_argument('--concert', action='store_true')
    p.add_argument('--modern', action='store_true',
                   help='enable tempo map, performance realism, acoustics and auto-mix defaults')
    p.add_argument('--mix', action='store_true', help='enable the automatic mixing stage')
    p.add_argument('--acoustics', action='store_true', help='enable the orchestral stage layout')
    p.add_argument('--mix-report', type=Path, help='write tempo/acoustics/mix report JSON')
    args = p.parse_args()
    score = json.loads(args.score.read_text())
    if args.modern:
        score['modern'] = True
        score.setdefault('performance', True)
        score.setdefault('acoustics', True)
        score.setdefault('mix', {})
    if args.mix:
        score.setdefault('mix', {})
    if args.acoustics:
        score.setdefault('acoustics', True)
    if args.concert:
        score['concert'] = True
    if args.engine:
        score['engine'] = args.engine
    print(render(score, args.out, args.stems, mix_report=args.mix_report))
    if args.play:
        subprocess.run(['afplay', args.out], check=True)
