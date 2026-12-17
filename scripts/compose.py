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


def compose(brief,seed,seconds=None,bpm=None,moods=None,instruments=None,concert=False):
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

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('brief')
    p.add_argument('output',type=Path,help='New output directory')
    p.add_argument('--seed',type=int,default=secrets.randbits(32))
    p.add_argument('--seconds',type=float)
    p.add_argument('--bpm',type=int)
    p.add_argument('--moods',nargs='+',choices=STYLES)
    p.add_argument('--instruments',nargs='+',choices=list(sampler.GM))
    p.add_argument('--stems',action='store_true')
    p.add_argument('--engine',choices=sampler.ENGINES)
    p.add_argument('--concert',action='store_true',help='Develop a theme and use the concert renderer')
    p.add_argument('--refine',action='store_true',help='Run concert mode with two-pass checks and stems')
    a=vars(p.parse_args())
    review=a.pop('refine')
    if review:
        a['concert']=True
    engine=a.pop('engine')
    out=a.pop('output')
    stems=a.pop('stems')
    score=compose(**a)
    score['engine']=engine or ('auto' if any(t['instrument'] not in (*VOICES,*DRUMS) for t in score['tracks']) else 'synth')
    if review:
        from refine import refine
        print(json.dumps(refine(score,out),indent=2))
        raise SystemExit
    out.mkdir(parents=True,exist_ok=False)
    (out/'score.json').write_text(json.dumps(score,ensure_ascii=False,indent=2))
    print(render(score,out/'music.wav',stems))
    print(score['sections'],score['bpm'],[t['instrument'] for t in score['tracks']])
