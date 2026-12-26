"""Compose an instrumental score from a brief, then render it offline."""
import argparse
import json
import math
import random
import re
import secrets
from pathlib import Path

import sampler
from ensemble import VOICES, DRUMS, render

# tempo, tonic, mode, progression, default ensemble
STYLES = {
    'calm': (72,60,False,[0,4,5,3],'piano flute strings'),
    'sad': (68,57,True,[0,5,2,6],'piano strings'),
    'hopeful': (96,60,False,[0,4,5,3],'flute piano strings bass'),
    'happy': (120,62,False,[0,3,4,0],'guitar piano bass kick snare hat'),
    'dark': (82,57,True,[0,1,5,4],'bell strings bass kick'),
    'epic': (128,57,True,[0,5,6,2],'strings piano bass kick snare'),
    'dance': (126,60,False,[5,3,0,4],'organ piano bass kick snare hat'),
}
WORDS = {
    'calm':'calm peaceful ambient gentle relaxing soft 平静 舒缓 宁静 温柔',
    'sad':'sad melancholy melancholic lonely 悲伤 忧伤 悲傷 孤独',
    'hopeful':'hope hopeful uplifting inspiring 希望 振奋',
    'happy':'happy bright joyful cheerful 快乐 欢快 開心',
    'dark':'dark tense suspense scary ominous 紧张 悬疑 黑暗 恐怖',
    'epic':'epic cinematic dramatic heroic action 史诗 宏大 战斗',
    'dance':'dance edm disco 舞曲 电音',
}
NAMES = dict(zip([*VOICES,*DRUMS], '钢琴 吉他 贝斯 长笛 弦乐 管风琴 钟琴 底鼓 军鼓 踩镲'.split()))
NAMES.update(drums='鼓',violin='小提琴',viola='中提琴',cello='大提琴',contrabass='低音提琴',
             horn='圆号',trumpet='小号',trombone='长号',tuba='大号',clarinet='单簧管',
             oboe='双簧管',bassoon='巴松',piccolo='短笛',harp='竖琴',timpani='定音鼓',
             choir='合唱',saxophone='萨克斯')

def parse(text):
    s = text.lower()
    hits = []
    for mood,words in WORDS.items():
        for word in words.split():
            for m in re.finditer(r'(?<![a-z])'+word+r'(?![a-z])',s):
                hits.append((m.start(),mood))
    moods = []
    for _,m in sorted(hits):
        if not moods or moods[-1]!=m:
            moods.append(m)
    instruments, banned = [],set()
    for name,zh in NAMES.items():
        for m in re.finditer(r'(?<![a-z])'+name+r'(?![a-z])|'+zh,s):
            if name=='drums' and s[:m.start()].endswith(('定音','底','军')):
                continue
            group = DRUMS if name=='drums' else [name]
            if re.search(r'(?:\bno |without |不要|不用|无)\s*$',s[:m.start()]):
                banned.update(group)
            else:
                instruments.append((m.start(),group))
    names = [n for _,g in sorted(instruments) for n in g]
    duration = re.search(r'(\d+(?:\.\d+)?)[ -]*(seconds?|secs?|s\b|minutes?|mins?|秒|分钟|分鐘)',s)
    tempo = re.search(r'(\d+)\s*bpm',s)
    seconds = float(duration[1])*(60 if duration[2].startswith(('m','分')) else 1) if duration else 30
    return moods or ['calm'],seconds,int(tempo[1]) if tempo else None,names,banned

def develop(motif,bar,bars):
    """State a four-bar theme, answer it, fragment it, then bring it back."""
    if bar<4 or bar>=bars-4:
        return motif
    if bar//4%2:
        return [0,-motif[1],-motif[2],-motif[3]]
    return [0,motif[1],1,1+motif[1]]


def _compose_legacy(brief,seed,seconds=None,bpm=None,moods=None,instruments=None,concert=False):
    found,duration,speed,names,banned = parse(brief)
    moods = moods or found
    seconds = duration if seconds is None else seconds
    if not 1<=seconds<=600:
        raise ValueError('Duration must be 1–600 seconds')
    if bpm is None:
        bpm = speed if speed is not None else round(sum(STYLES[m][0] for m in moods)/len(moods))
    if not 30<=bpm<=300:
        raise ValueError('Tempo must be 30–300 BPM')
    defaults = [n for m in moods for n in STYLES[m][4].split()]
    if concert:
        defaults = 'violin harp viola cello horn contrabass timpani'.split()
    chosen = instruments or [n for n in dict.fromkeys(names or defaults) if n not in banned]
    if not chosen or len(set(chosen))!=len(chosen):
        raise ValueError('Choose distinct instruments')
    rng = random.Random(seed)
    total = seconds*bpm/60
    bars = math.ceil(total/4)
    if bars<len(moods):
        raise ValueError('Use a longer duration for this many moods')
    tracks = {n:dict(instrument=n,pan=0 if n in (*DRUMS,'bass') else (-.22 if i%2 else .15),
                     gain={'strings':.36,'hat':.24,'snare':.32,'kick':.65}.get(n,.53),events=[])
              for i,n in enumerate(chosen)}
    melodic = [n for n in chosen if n not in (*DRUMS,'bass','contrabass','timpani')]
    motif = [0,rng.choice([1,2,4]),rng.choice([2,4,5]),rng.choice([1,2,3])]
    progressions = {}
    for m in moods:
        _,_,minor,base,_ = STYLES[m]
        progressions[m] = rng.choice([base, [0,3,5,4], [0,5,3,6] if minor else [0,2,3,4]])
    sections = []
    if concert:
        from refine import RANGES
        for n,tr in tracks.items():
            if melodic and n==melodic[0]:
                tr['role']='lead'
                if n in sampler.VPO and n!='harp':
                    tr['articulation']='legato'
            elif n in ('contrabass','bass','tuba'):
                tr['role']='bass'
            elif n in ('timpani',*DRUMS):
                tr['role']='accent'
            else:
                tr['role']='support'
    def add(n,t,d,p,v):
        if concert and n in RANGES:
            lo,hi=RANGES[n]
            def fit(note):
                while note<lo:
                    note+=12
                while note>hi:
                    note-=12
                return note
            p=sorted(set(map(fit,p))) if isinstance(p,list) else fit(p)
        if t<total-1e-8:
            tracks[n]['events'].append([t,min(d,total-t),p,round(v,3)])
    for i in range(bars):
        section = i*len(moods)//bars
        mood = moods[section]
        _,root,minor,progression,_ = STYLES[mood]
        if len(sections)<=section:
            sections.append(dict(start_s=round(i*240/bpm,3),mood=mood))
        scale = [0,2,3,5,7,8,10] if minor else [0,2,4,5,7,9,11]
        def pitch(k):
            return root+12*(k//7)+scale[k%7]
        last = i==bars-1
        degree = 0 if last else progressions[mood][i%4]
        if concert and bars>=4 and i==bars-2:
            degree=4
        phrase=develop(motif,i,bars) if concert else motif
        chord = [pitch(degree+k) for k in (0,2,4)]
        t = 4*i
        pulse = mood in ('dance','epic','happy')
        level = .62+.22*math.sin(math.pi*i/bars)+(.1 if pulse else 0)
        for n in chosen:
            if n in DRUMS:
                pattern = {'kick':[0,1,2,3] if mood=='dance' else [0,2.5],
                           'snare':[1,3],'hat':[j/2 for j in range(8)]}[n]
                if t==0 and pattern[0]>=total:
                    pattern=[0]
                for j in pattern:
                    add(n,t+j,.35,36,level*(.7 if j%1 else 1))
            elif n=='timpani':
                add(n,t,.9,(36+chord[0]%12) if concert else (36 if degree%2==0 else 43),level*.75)
            elif n in ('bass','contrabass'):
                for j in ([0,2] if pulse else [0]):
                    add(n,t+j,1.8 if pulse else 3.8,chord[0]-24,level)
            elif n==melodic[0]:
                if n in ('piano','guitar') and len(melodic)==1:
                    add(n,t,3.6,[p-12 for p in chord],level*.46)
                rhythm = [0,.5,1.5,2,3,3.5] if pulse else [0,1.5,2,3]
                if last and bars>1:
                    add(n,t,4,root+12,level)
                else:
                    for j,pos in enumerate(rhythm):
                        step = phrase[j%4] if i%4!=3 else [4,3,2,1][j%4]
                        if j==len(rhythm)-1 and i%2:
                            step += rng.choice([-1,1])
                        length = (rhythm+[4])[j+1]-pos
                        add(n,t+pos,length*.93,pitch(degree+step)+ (12 if degree<3 else 0),
                            level*(1 if j==0 else .82))
            elif concert and n in ('horn','oboe','clarinet','viola','violin','flute'):
                # Hold a common tone, answer the soloist at the end of a phrase.
                if i%4==2 and not last:
                    add(n,t,1.9,chord[2],level*.47)
                    add(n,t+2,1.85,chord[1],level*.54)
                else:
                    add(n,t,3.95,chord[1 if n!='horn' else 0],level*.46)
            elif n in ('strings','organ','viola','cello','horn','choir'):
                add(n,t,4,chord[0]-12 if n in ('cello','horn') else chord,level*.53)
            elif n in ('flute','bell'):
                add(n,t,2,chord[2]+12,level*.45)
                add(n,t+2,1.9,chord[1]+12,level*.4)
            else:
                for j,k in enumerate([0,2,1,2,0,1,2,1]):
                    add(n,t+j/2,.65,chord[k]-12,level*(.58 if j%2==0 else .39))
    for tr in tracks.values():
        events=tr['events']
        if events:
            events[-1][1]=total-events[-1][0]
    return dict(brief=brief,concert=concert,seed=seed,bpm=bpm,duration_s=seconds,sections=sections,
                tracks=[tr for tr in tracks.values() if tr['events']])

# ===========================================================================
#  Modern concert composition: dynamic roles, tempo shaping, stage/mix defaults
# ===========================================================================
ROLE_GAIN = dict(main_lead=.62, counter_melody=.44, harmony=.36, rhythm=.36,
                 background=.26, bass=.48, accent=.42)
LINERS = ('violin', 'viola', 'cello', 'flute', 'piccolo', 'oboe', 'clarinet', 'bassoon',
          'saxophone', 'trumpet', 'horn', 'trombone', 'piano', 'guitar', 'harp',
          'strings', 'organ', 'choir')
PAD_LIKE = ('strings', 'organ', 'choir')
MELODY_REST = ('flute', 'bell')


def _sections_from_bars(bars, nsections):
    """Contiguous bar ranges using the same bar->section rule as legacy compose."""
    ranges = [None] * nsections
    for i in range(bars):
        s = i * nsections // bars
        if ranges[s] is None:
            ranges[s] = [i, i + 1]
        else:
            ranges[s][1] = i + 1
    return [(r[0], r[1]) if r else (0, 0) for r in ranges]


def _shape_tempo(total_beats, bpm, seconds, bars):
    """Expressivo tempo map (accel./rit./fermata) normalised to exact seconds."""
    if bars < 4:
        return None
    if bars >= 8:
        pts = [(0.0, 0.94, 'step', 0.0),
               (min(4.0, total_beats * 0.15), 1.0, 'ease', 0.0),
               (total_beats * 0.55, 1.035, 'ease', 0.0),
               (total_beats * 0.82, 1.0, 'ease', 0.22),
               (total_beats, 0.88, 'ease', 0.0)]
    else:
        pts = [(0.0, 0.95, 'step', 0.0),
               (min(4.0, total_beats * 0.3), 1.0, 'ease', 0.0),
               (total_beats * 0.7, 1.0, 'ease', 0.0),
               (total_beats, 0.90, 'ease', 0.0)]
    # deduplicate / keep ascending
    clean = []
    for b, r, curve, hold in pts:
        b = round(float(b), 3)
        if clean and b <= clean[-1][0] + 1e-6:
            continue
        clean.append((b, r, curve, hold))
    if clean[-1][0] < total_beats - 2e-2:
        clean.append((round(total_beats, 3), clean[-1][1], 'ease', 0.0))
    else:
        clean[-1] = (round(total_beats, 3), clean[-1][1], clean[-1][2], clean[-1][3])
    hold_total = sum(h for _, _, _, h in clean)
    if hold_total > seconds * 0.2:
        clean = [(b, r, c, 0.0) for b, r, c, _ in clean]
        hold_total = 0.0
    raw = [dict(beat=b, bpm=round(60.0 * r, 4), curve=c, hold_s=h) for b, r, c, h in clean]
    import tempo as tempo_mod
    raw_tm = tempo_mod.TempoMap(raw)
    i_nohold = raw_tm.duration(total_beats) - hold_total
    scale = i_nohold / max(1e-6, seconds - hold_total)
    final = [dict(beat=b, bpm=round(60.0 * r * scale, 3), curve=c, hold_s=h) for b, r, c, h in clean]
    tm = tempo_mod.TempoMap(final)
    got = tm.duration(total_beats)
    if abs(got - seconds) > 0.02:
        # tiny numerical correction on the final point
        fix = seconds / max(1e-6, got)
        for pt in final:
            pt['bpm'] = round(pt['bpm'] * (1 + (fix - 1) * 1.0), 3)
        tm = tempo_mod.TempoMap(final)
    return tm


MOOD_GAIN = dict(calm=-.07, sad=-.06, dark=-.05, hopeful=.0, happy=.04, epic=.11, dance=.09)
MOOD_DYN = dict(calm=0.0, sad=0.0, dark=0.08, hopeful=0.38, happy=0.5, epic=1.0, dance=0.8)


def _shape_tempo_sections(total_beats, seconds, bases, sec_ranges, bars):
    """Section-aware tempo map: mood tempos, transitions, fermata and final rit.

    Tempos ramp from each section's base tempo toward the next section's base
    (or the final ritardando); a short fermata sits before the final section.
    The map is normalised so the total duration is exactly ``seconds``.
    """
    if bars < 4:
        return None
    ns = len(bases)
    pts = [(0.0, bases[0] * 0.94, 'step', 0.0)]
    if bars >= 6:
        b = min(4.0, total_beats * 0.12)
        if b > 0.3:
            pts.append((b, float(bases[0]), 'ease', 0.0))
    for k in range(1, ns):
        beat = float(sec_ranges[k][0]) * 4.0
        if beat <= pts[-1][0] + 0.3:
            continue
        hold = 0.18 if (k == ns - 1 and bars >= 8) else 0.0
        pts.append((beat, float(bases[k]), 'ease', hold))
    last = float(bases[-1])
    if total_beats > pts[-1][0] + 0.5:
        pts.append((total_beats, last * 0.86, 'ease', 0.0))
    else:
        pts[-1] = (pts[-1][0], last * 0.86, pts[-1][2], pts[-1][3])
    clean = []
    for b, bpm_v, curve, hold in pts:
        b = round(float(b), 3)
        if clean and b <= clean[-1][0] + 1e-6:
            continue
        clean.append((b, bpm_v, curve, hold))
    if clean[-1][0] < total_beats - 0.02:
        clean.append((round(float(total_beats), 3), clean[-1][1], 'ease', 0.0))
    else:
        clean[-1] = (round(float(total_beats), 3), clean[-1][1], clean[-1][2], clean[-1][3])
    hold_total = sum(h for _, _, _, h in clean)
    if hold_total > seconds * 0.2:
        clean = [(b, v, c, 0.0) for b, v, c, _ in clean]
        hold_total = 0.0
    raw = [dict(beat=b, bpm=round(max(30.0, min(300.0, v)), 4), curve=c, hold_s=h)
           for b, v, c, h in clean]
    import tempo as tempo_mod
    raw_tm = tempo_mod.TempoMap(raw)
    i_nohold = raw_tm.duration(total_beats) - hold_total
    scale = i_nohold / max(1e-6, seconds - hold_total)
    final = [dict(beat=b, bpm=round(max(30.0, min(300.0, v * scale)), 3), curve=c, hold_s=h)
             for b, v, c, h in clean]
    tm = tempo_mod.TempoMap(final)
    got = tm.duration(total_beats)
    if abs(got - seconds) > 0.02:
        fix = seconds / max(1e-6, got)
        for pt in final:
            pt['bpm'] = round(max(30.0, min(300.0, pt['bpm'] * fix)), 3)
        tm = tempo_mod.TempoMap(final)
    return tm


def _role_plan(lead_plan, bars, total, tracks):
    """Build per-bar role tables and compressed role maps."""
    by_bar = {t['instrument']: [role for role in t['_bar_roles']] for t in tracks}
    out = {}
    for t in tracks:
        roles = by_bar[t['instrument']]
        spans = []
        start = 0
        for b in range(1, len(roles) + 1):
            if b == len(roles) or roles[b] != roles[start]:
                spans.append(dict(start_beat=start * 4, end_beat=min(total, b * 4),
                                  role=roles[start]))
                start = b
        if len(spans) == 1:
            t['role'] = spans[0]['role']
        else:
            t['role'] = max((s['role'] for s in spans),
                            key=lambda r: {'main_lead': 6, 'counter_melody': 5, 'harmony': 4,
                                           'rhythm': 3, 'bass': 2, 'accent': 1,
                                           'background': 0}.get(r, 0))
            t['role_map'] = spans
        out[t['instrument']] = spans
    return out


def compose(brief, seed, seconds=None, bpm=None, moods=None, instruments=None, concert=False,
            modern=None):
    """Compose a score.  ``modern`` defaults to True in concert mode.

    Non-concert calls (and ``modern=False``) reproduce the legacy composer
    exactly.  Modern concert scores add dynamic roles, a tempo map (for pieces
    of 4+ bars), performance realism, a symphony stage layout and an automatic
    mix configuration.
    """
    if modern is None:
        modern = bool(concert)
    if not modern:
        return _compose_legacy(brief, seed, seconds, bpm, moods, instruments, concert)
    return _compose_modern(brief, seed, seconds, bpm, moods, instruments, concert)


def _compose_modern(brief, seed, seconds=None, bpm=None, moods=None, instruments=None,
                    concert=True):
    import acoustics as acoustics_mod
    import tempo as tempo_mod
    from refine import RANGES
    found, duration, speed, names, banned = parse(brief)
    moods = moods or found
    seconds = duration if seconds is None else seconds
    if not 1 <= seconds <= 600:
        raise ValueError('Duration must be 1–600 seconds')
    explicit_bpm = bpm is not None
    if bpm is None:
        bpm = speed if speed is not None else round(sum(STYLES[m][0] for m in moods) / len(moods))
    if not 30 <= bpm <= 300:
        raise ValueError('Tempo must be 30–300 BPM')
    defaults = [n for m in moods for n in STYLES[m][4].split()]
    if concert:
        defaults = 'violin flute viola cello horn clarinet contrabass harp timpani'.split()
    chosen = instruments or [n for n in dict.fromkeys(names or defaults) if n not in banned]
    if not chosen or len(set(chosen)) != len(chosen):
        raise ValueError('Choose distinct instruments')
    if 'bell' in chosen:  # synth bell is not a melody instrument in concert mode
        pass
    rng = random.Random(seed)
    total = seconds * bpm / 60.0
    bars = math.ceil(total / 4)
    if bars < len(moods):
        raise ValueError('Use a longer duration for this many moods')
    sec_ranges = _sections_from_bars(bars, len(moods))
    if explicit_bpm:
        bases = [float(bpm)] * len(moods)
    else:
        bases = [float(STYLES[m][0]) for m in moods]
    tm = _shape_tempo_sections(total, seconds, bases, sec_ranges, bars)
    # roles / lead plan
    melodic = [n for n in chosen if n not in (*DRUMS, 'bass', 'contrabass', 'timpani')]
    if not melodic:
        melodic = [n for n in chosen if n not in (*DRUMS, 'bass', 'contrabass', 'timpani')] or [chosen[0]]
    lead0 = melodic[0]
    counter_c = None
    for n in melodic[1:]:
        if n not in PAD_LIKE:
            counter_c = n
            break
    if counter_c is None and len(melodic) > 1:
        counter_c = melodic[1]
    plan = []
    ns = len(moods)
    for s in range(ns):
        unison = []
        if ns == 1:
            lead, counter = lead0, counter_c
            intent = 'counterpoint' if counter else 'solo'
        elif s == 0:
            lead, counter = lead0, counter_c
            intent = 'counterpoint' if counter else 'solo'
        elif s == ns - 1:
            if len(melodic) >= 2:
                lead, counter = lead0, None
                unison = [lead0, melodic[1]]
                intent = 'unison'
            else:
                lead, counter = lead0, counter_c
                intent = 'counterpoint' if counter else 'solo'
        else:
            if len(melodic) >= 2:
                lead = melodic[1] if s % 2 == 1 else lead0
                counter = lead0 if lead != lead0 else melodic[1]
            else:
                lead, counter = lead0, counter_c
            intent = 'counterpoint' if counter else 'solo'
        plan.append(dict(lead=lead, counter=counter, unison=unison, intent=intent))
    # static roles for non-melodic instruments
    static_role = {}
    for n in chosen:
        if n in melodic:
            continue
        if n in (*DRUMS, 'bass'):
            static_role[n] = 'bass' if n == 'bass' else 'rhythm'
        elif n == 'contrabass':
            static_role[n] = 'bass'
        elif n in ('timpani', 'bell', 'glock'):
            static_role[n] = 'accent'
        elif n in PAD_LIKE:
            static_role[n] = 'background'
        elif n in ('piano', 'harp', 'organ', 'guitar'):
            static_role[n] = 'rhythm'
        else:
            static_role[n] = 'harmony'
    tracks = {}
    for i, n in enumerate(chosen):
        # unique identity independent of instrument name (duplicate instruments allowed in hand-written scores)
        tracks[n] = dict(instrument=n, track_id=f'track-{i + 1}', events=[], _bar_roles=[])
    # sections, lead choices
    sec_of_bar = []
    for i in range(bars):
        s = i * ns // bars
        sec_of_bar.append(s)
    # --- event generation
    motif = [0, rng.choice([1, 2, 4]), rng.choice([2, 4, 5]), rng.choice([1, 2, 3])]
    progressions = {}
    for m in moods:
        _, _, minor, base, _ = STYLES[m]
        progressions[m] = rng.choice([base, [0, 3, 5, 4], [0, 5, 3, 6] if minor else [0, 2, 3, 4]])
    for i in range(bars):
        section = sec_of_bar[i]
        mood = moods[section]
        _, root, minor, progression, _ = STYLES[mood]
        scale = [0, 2, 3, 5, 7, 8, 10] if minor else [0, 2, 4, 5, 7, 9, 11]

        def pitch(k):
            return root + 12 * (k // 7) + scale[k % 7]

        last = i == bars - 1
        degree = 0 if last else progressions[mood][i % 4]
        if bars >= 4 and i == bars - 2:
            degree = 4
        phrase = develop(motif, i, bars)
        chord = [pitch(degree + k) for k in (0, 2, 4)]
        t = 4.0 * i
        pulse = mood in ('dance', 'epic', 'happy')
        level = .62 + MOOD_GAIN.get(mood, -.02) + .16 * math.sin(math.pi * (i + .5) / bars) + (.05 if pulse else 0)
        secplan = plan[section]
        lead = secplan['lead']
        counter = secplan['counter']
        unison = set(secplan['unison'])
        # clamp chord notes into instrument register inside add()
        def add(n, tt, d, p, v):
            if n in RANGES:
                lo, hi = RANGES[n]

                def fit(note):
                    while note < lo:
                        note += 12
                    while note > hi:
                        note -= 12
                    return note
                p = sorted(set(map(fit, p))) if isinstance(p, list) else fit(p)
            if tt < total - 1e-8:
                tracks[n]['events'].append([tt, min(d, total - tt), p, round(v, 3)])
        for n in chosen:
            tr = tracks[n]
            if n in melodic:
                if n in unison or n == lead:
                    tr['_bar_roles'].append('main_lead')
                    if last and bars > 1:
                        add(n, t, 4, root + 12, level)
                    else:
                        rhythm = [0, .5, 1.5, 2, 3, 3.5] if pulse else [0, 1.5, 2, 3]
                        for j, pos in enumerate(rhythm):
                            step = phrase[j % 4] if i % 4 != 3 else [4, 3, 2, 1][j % 4]
                            if j == len(rhythm) - 1 and i % 2:
                                step += rng.choice([-1, 1])
                            length = (rhythm + [4])[j + 1] - pos
                            add(n, t + pos, length * .93, pitch(degree + step) + (12 if degree < 3 else 0),
                                level * (1 if j == 0 else .82))
                elif n == counter:
                    tr['_bar_roles'].append('counter_melody')
                    # chord-tone counter line (half notes / quarters), complementary to the lead
                    if last:
                        seq = [(0, 1.9, chord[2]), (2, 1.9, chord[1])]
                    elif i % 4 == 3:
                        seq = [(0, 1.4, chord[2]), (1.5, 1.4, chord[0] + 12), (3, .9, chord[1])]
                    elif pulse:
                        seq = [(0, .9, chord[2]), (1, .9, chord[1]), (2, .9, chord[2]),
                               (3, .9, pitch(degree + 2))]
                    else:
                        seq = [(0, 1.9, chord[2]), (2, 1.9, chord[1] if i % 2 else pitch(degree + 2))]
                    for pos, length, pch in seq:
                        add(n, t + pos, length * .92, pch, level * .68)
                else:
                    tr['_bar_roles'].append('harmony')
                    if n in PAD_LIKE:
                        add(n, t, 4, chord[1] if n != 'cello' else chord[0] - 12, level * .48)
                    elif n in MELODY_REST:
                        add(n, t, 2, chord[2] + 12, level * .42)
                        add(n, t + 2, 1.9, chord[1] + 12, level * .38)
                    else:
                        add(n, t, 1.9, chord[2], level * .46)
                        add(n, t + 2, 1.9, chord[1], level * .46)
            elif n in DRUMS:
                tr['_bar_roles'].append(static_role.get(n, 'rhythm'))
                pattern = {'kick': [0, 1, 2, 3] if mood == 'dance' else [0, 2.5],
                           'snare': [1, 3], 'hat': [j / 2 for j in range(8)]}[n]
                if t == 0 and pattern[0] >= total:
                    pattern = [0]
                for j in pattern:
                    add(n, t + j, .35, 36, level * (.7 if j % 1 else 1))
            elif n == 'timpani':
                tr['_bar_roles'].append('accent')
                add(n, t, .9, (36 + chord[0] % 12) if concert else (36 if degree % 2 == 0 else 43), level * .75)
            elif n in ('bass', 'contrabass'):
                tr['_bar_roles'].append('bass')
                for j in ([0, 2] if pulse else [0]):
                    add(n, t + j, 1.8 if pulse else 3.8, chord[0] - 24, level)
            elif n in ('strings', 'organ', 'choir'):
                tr['_bar_roles'].append(static_role.get(n, 'background'))
                add(n, t, 4, chord, level * .5)
            elif n in ('cello', 'horn', 'viola', 'oboe', 'clarinet'):
                tr['_bar_roles'].append(static_role.get(n, 'harmony'))
                if i % 4 == 2 and not last:
                    add(n, t, 1.9, chord[2], level * .47)
                    add(n, t + 2, 1.85, chord[1], level * .54)
                else:
                    add(n, t, 3.95, chord[1 if n != 'horn' else 0], level * .46)
            elif n in ('flute', 'bell'):
                tr['_bar_roles'].append(static_role.get(n, 'harmony'))
                add(n, t, 2, chord[2] + 12, level * .45)
                add(n, t + 2, 1.9, chord[1] + 12, level * .4)
            else:
                tr['_bar_roles'].append(static_role.get(n, 'rhythm'))
                for j, k in enumerate([0, 2, 1, 2, 0, 1, 2, 1]):
                    add(n, t + j / 2, .65, chord[k] - 12, level * (.58 if j % 2 == 0 else .39))
    # --- roles, gains, pan, expression, configs
    role_maps = _role_plan(plan, bars, total, list(tracks.values()))
    # lead intents
    for n, tr in tracks.items():
        if any('main_lead' in [s['role'] for s in (role_maps.get(n) or [])] for _ in [0]):
            pass
    all_tracks = list(tracks.values())
    for tr in all_tracks:
        n = tr['instrument']
        roles_seen = [s['role'] for s in (role_maps.get(n) or [])]
        if n in melodic:
            if any(p['unison'] and n in p['unison'] for p in plan):
                tr['lead_intent'] = 'unison'
            elif 'main_lead' in roles_seen:
                tr['lead_intent'] = 'counterpoint' if len(melodic) > 1 else 'solo'
        tr['pan'] = round(acoustics_mod.position(n)['pan'], 3)
        tr['gain'] = round(min(.9, ROLE_GAIN.get(tr['role'], .36)), 3)
        # dynamic arc (expression in beats); role-map automation is added by refine
        melodic_role = tr['role'] in ('main_lead', 'counter_melody')
        if ns >= 2:
            targets = [.84 + .24 * MOOD_DYN.get(moods[s], .3) for s in range(ns)]
            arc = []
            for s in range(ns):
                a, bbar = sec_ranges[s]
                sb = a * 4.0
                eb = min(total, bbar * 4.0)
                tgt = targets[s] + (.045 if melodic_role else 0.0)
                arc.append((sb, tgt))
                if eb - 0.4 > sb:
                    arc.append((eb - 0.4, tgt))
            arc.append((max(0.0, total - .3), targets[-1] * 0.9 + (.02 if melodic_role else 0.0)))
            arc.append((total, targets[-1] * 0.86 + (.02 if melodic_role else 0.0)))
        elif tr['role'] in ('main_lead', 'counter_melody'):
            arc = [(0.0, .9), (total * .35, .98), (total * .62, 1.08), (total * .86, 1.0), (total, .9)]
        elif tr['role'] in ('accent',):
            arc = [(0.0, .94), (total * .6, 1.02), (total, .94)]
        else:
            arc = [(0.0, .88), (total * .35, .96), (total * .62, 1.05), (total * .86, .98), (total, .9)]
        # dedupe beats, keep ascending, clamp 0..2
        seen = []
        for b, v in sorted(arc, key=lambda x: x[0]):
            b = round(float(b), 3)
            v = round(max(0.05, min(2.0, float(v))), 3)
            if seen and b <= seen[-1][0] + 1e-6:
                seen[-1] = [seen[-1][0], v]
                continue
            seen.append([b, v])
        tr['expression'] = seen
        del tr['_bar_roles']
    total_events = sum(len(t['events']) for t in all_tracks)
    if total_events == 0:
        raise ValueError('Composition produced no events')
    for tr in all_tracks:
        tr['events'] = [e for e in tr['events'] if e[1] > 0]
        if tr['events']:
            tr['events'][-1][1] = max(tr['events'][-1][1], total - tr['events'][-1][0])
        tr['events'].sort(key=lambda e: e[0])
    # sections with both beat and derived seconds
    sections = []
    for s in range(ns):
        a, b = sec_ranges[s]
        start_beat = a * 4.0
        item = dict(start_beat=start_beat, mood=moods[s])
        if tm is not None:
            item['start_s'] = round(tm.time_for_start(start_beat), 4)
        else:
            item['start_s'] = round(a * 240.0 / bpm, 3)
        sections.append(item)
    score = dict(brief=brief, concert=True, seed=seed, bpm=bpm, duration_s=seconds,
                 sections=sections, tracks=all_tracks,
                 room=0.34, humanize=0.45,
                 performance=dict(realism=True, vibrato=0.7, portamento=0.7, breath=0.8,
                                  dynamics=0.7, humanize=0.8, strum=0.7, bowing=0.7, pitch_bend=True),
                 acoustics=dict(stage='symphony', hall_s=2.0, wet=0.34, early=0.34,
                                distance_atten_db=4.2, distance_wet=0.45, predelay_ms=18.0,
                                predelay_dist_ms=22.0, hf_damping=0.85),
                 mix=dict(enabled=True, auto_eq=True, auto_compress=True, masking_aware=True,
                          auto_dynamic_eq=False, sidechain='auto',
                          master=dict(limiter=True, ceiling_db=-1.2, lookahead_ms=6.0,
                                      release_ms=90.0, width=1.06, bass_mono_hz=110.0,
                                      target_peak=0.92, master_eq='auto', bus_comp='auto')))
    if tm is not None:
        score['tempo_map'] = tm.to_points()
    return score


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('brief')
    p.add_argument('output', type=Path, help='New output directory')
    p.add_argument('--seed', type=int, default=secrets.randbits(32))
    p.add_argument('--seconds', type=float)
    p.add_argument('--bpm', type=int)
    p.add_argument('--moods', nargs='+', choices=STYLES)
    p.add_argument('--instruments', nargs='+', choices=list(sampler.GM))
    p.add_argument('--stems', action='store_true')
    p.add_argument('--engine', choices=sampler.ENGINES)
    p.add_argument('--concert', action='store_true', help='Develop a theme and use the concert renderer')
    p.add_argument('--refine', action='store_true', help='Run concert mode with two-pass checks and stems')
    p.add_argument('--classic', action='store_true', help='Use the legacy concert composer (pre-upgrade behaviour)')
    p.add_argument('--critic', action='store_true', help='Run the automatic critic/iteration loop (up to 4 rounds)')
    p.add_argument('--rounds', type=int, default=4, help='Critic rounds (1..4)')
    a = vars(p.parse_args())
    review = a.pop('refine')
    critic = a.pop('critic')
    classic = a.pop('classic')
    rounds = a.pop('rounds')
    if review or critic:
        a['concert'] = True
    if classic:
        a['modern'] = False
    engine = a.pop('engine')
    out = a.pop('output')
    stems = a.pop('stems')
    score = compose(**a)
    score['engine'] = engine or ('auto' if any(t['instrument'] not in (*VOICES, *DRUMS)
                                               for t in score['tracks']) else 'synth')
    if critic:
        from music_critic import critique
        report = critique(score, out, rounds=min(4, max(1, rounds)))
        print(json.dumps({k: report[k] for k in ('best_round', 'scores', 'improvement') if k in report}, indent=2))
        raise SystemExit
    if review:
        from refine import refine
        print(json.dumps(refine(score, out), indent=2))
        raise SystemExit
    out.mkdir(parents=True, exist_ok=False)
    (out / 'score.json').write_text(json.dumps(score, ensure_ascii=False, indent=2))
    print(render(score, out / 'music.wav', stems))
    print(score['sections'], score['bpm'], [t['instrument'] for t in score['tracks']])
