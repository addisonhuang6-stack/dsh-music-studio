"""Orchestral stage layout and per-instrument spatialisation.

The seating plan follows a conventional symphony layout (audience at the
bottom of the score diagram):

                 percussion & timpani
              horns  trumpets  trombones  tuba
                 woodwinds & harp
        first violins            cellos
              second violins  violas
                       conductor
                        audience

Every instrument gets its own pan, distance (depth), reverb send, pre-delay,
early-reflection pattern and high-frequency damping.  ``acoustics`` is an
opt-in score feature: when a score has an ``acoustics`` field, ensemble.py
uses this module instead of the single shared room.  Older scores keep their
original stereo room path.
"""
from functools import lru_cache
import math

import numpy as np

# pan: -1 (left) .. +1 (right); depth: 0 (front edge) .. 1 (back of stage)
SYMPHONY = {
    'violin': dict(pan=-0.42, depth=0.22, group='strings'),
    'viola': dict(pan=0.24, depth=0.30, group='strings'),
    'cello': dict(pan=0.44, depth=0.24, group='strings'),
    'contrabass': dict(pan=0.56, depth=0.34, group='strings'),
    'harp': dict(pan=0.52, depth=0.38, group='winds'),
    'flute': dict(pan=-0.30, depth=0.40, group='winds'),
    'piccolo': dict(pan=-0.38, depth=0.42, group='winds'),
    'oboe': dict(pan=-0.14, depth=0.40, group='winds'),
    'clarinet': dict(pan=0.00, depth=0.42, group='winds'),
    'bassoon': dict(pan=0.14, depth=0.44, group='winds'),
    'saxophone': dict(pan=0.44, depth=0.38, group='winds'),
    'horn': dict(pan=0.30, depth=0.55, group='brass'),
    'trumpet': dict(pan=0.42, depth=0.52, group='brass'),
    'trombone': dict(pan=0.20, depth=0.62, group='brass'),
    'tuba': dict(pan=0.02, depth=0.68, group='brass'),
    'timpani': dict(pan=-0.06, depth=0.82, group='percussion'),
    'bell': dict(pan=-0.36, depth=0.80, group='percussion'),
    'glock': dict(pan=0.36, depth=0.80, group='percussion'),
    'kick': dict(pan=0.00, depth=0.55, group='band'),
    'snare': dict(pan=0.14, depth=0.58, group='band'),
    'hat': dict(pan=-0.20, depth=0.58, group='band'),
    'piano': dict(pan=-0.46, depth=0.32, group='keyboard'),
    'guitar': dict(pan=0.34, depth=0.18, group='band'),
    'bass': dict(pan=0.10, depth=0.22, group='band'),
    'organ': dict(pan=-0.26, depth=0.50, group='keyboard'),
    'choir': dict(pan=0.16, depth=0.90, group='choir'),
    'strings': dict(pan=-0.20, depth=0.30, group='strings'),
    'synth': dict(pan=0.00, depth=0.35, group='other'),
}
CHAMBER = {k: dict(pan=round(v['pan'] * 0.85, 3), depth=round(v['depth'] * 0.72, 3),
                   group=v['group']) for k, v in SYMPHONY.items()}
STAGES = {'symphony': SYMPHONY, 'chamber': CHAMBER}

DEFAULTS = dict(
    enabled=True,
    stage='symphony',
    hall_s=2.0,          # reverb tail length
    wet=0.34,            # master reverb send (0..1); score.room overrides it
    early=0.34,          # early-reflection level (0..1)
    distance_atten_db=4.2,
    distance_wet=0.45,   # extra send for the farthest seats
    predelay_ms=18.0,
    predelay_dist_ms=22.0,
    hf_damping=0.85,     # 0 = no damping, 1 = strong distance damping
    early_ms=(11, 19, 29, 41, 58),
    width=1.0,
    seed=7,
    override_pan=True,   # use track.pan when the score sets it explicitly
)


def config_from_score(score):
    raw = score.get('acoustics')
    if raw is None or raw is False:
        return None
    cfg = dict(DEFAULTS)
    if isinstance(raw, dict):
        cfg.update({k: v for k, v in raw.items() if k != 'layout'})
        if raw.get('layout'):
            cfg['_layout_override'] = raw['layout']
    if 'room' in score:
        cfg['wet'] = float(score['room'])
        # keep early reflections proportional to the requested room amount
        base = DEFAULTS['wet']
        cfg['early'] = float(cfg.get('early', DEFAULTS['early'])) * max(0.0, min(1.6, cfg['wet'] / base))
    if 'humanize' in score:
        cfg.setdefault('_humanize', score['humanize'])
    if cfg.get('stage') not in STAGES:
        raise ValueError(f"Unknown acoustics stage {cfg.get('stage')!r}; use {sorted(STAGES)}")
    for key in ('wet', 'early'):
        if not 0 <= cfg[key] <= 1.5:
            raise ValueError(f'{key} must be 0..1.5')
    if cfg['hall_s'] <= 0 or cfg['hall_s'] > 8:
        raise ValueError('hall_s must be 0..8 seconds')
    return cfg


def layout(cfg=None):
    cfg = cfg or DEFAULTS
    base = STAGES[cfg.get('stage', 'symphony')]
    out = {k: dict(v) for k, v in base.items()}
    for k, v in (cfg.get('_layout_override') or {}).items():
        if k in out:
            out[k].update(v)
        else:
            out[k] = dict(pan=0.0, depth=0.4, group='other', **v)
    return out


def position(name, cfg=None, track=None):
    """Per-instrument stage position with optional track pan override."""
    cfg = cfg or DEFAULTS
    pos = dict(layout(cfg).get(name, dict(pan=0.0, depth=0.40, group='other')))
    if track and cfg.get('override_pan', True) and track.get('pan') is not None:
        pos['pan'] = float(max(-1.0, min(1.0, track['pan'])))
    if track and track.get('depth') is not None:
        pos['depth'] = float(max(0.0, min(1.0, track['depth'])))
    depth = pos['depth']
    cfg = dict(DEFAULTS, **cfg)
    pos['distance_m'] = round(1.2 + 10.0 * depth, 2)
    pos['direct_db'] = round(-cfg['distance_atten_db'] * depth, 2)
    if cfg['wet'] <= 0:
        pos['reverb_send'] = 0.0
    else:
        pos['reverb_send'] = round(min(1.5, cfg['wet'] * (1.0 + cfg['distance_wet'] * depth)
                                       + 0.10 * depth * min(1.0, cfg['wet'] / 0.34)), 3)
    pos['predelay_ms'] = round(cfg['predelay_ms'] + cfg['predelay_dist_ms'] * depth, 2)
    pos['hf_damping'] = round(cfg['hf_damping'] * depth, 3)
    pos['early_ms'] = [round(m * (0.8 + 0.5 * depth), 1) for m in cfg['early_ms']]
    pos['group'] = pos.get('group', 'other')
    return pos


def stage_report(score, cfg=None):
    cfg = cfg or config_from_score(score) or dict(DEFAULTS)
    rows = []
    for i, tr in enumerate(score.get('tracks', []), 1):
        p = position(tr['instrument'], cfg, tr)
        rows.append(dict(track=i, instrument=tr['instrument'], **p))
    return dict(stage=cfg.get('stage'), hall_s=cfg.get('hall_s'), wet=cfg.get('wet'),
                early=cfg.get('early'), tracks=rows)


# -- DSP -------------------------------------------------------------------
def _one_pole_lowpass(x, rate, cutoff):
    """Causal one-pole low-pass (FFT convolution with its exponential kernel)."""
    cutoff = max(200.0, min(rate * 0.45, cutoff))
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        return x.copy()
    a = math.exp(-2.0 * math.pi * cutoff / rate)
    b = 1.0 - a
    # exponential impulse response, truncated at -60 dB
    n = min(len(x), int(math.ceil(math.log(1e-3) / math.log(max(a, 1e-9)))))
    h = (b * (a ** np.arange(n))).astype(np.float64)
    size = 1 << int(math.ceil(math.log2(len(x) + n)))
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float64), size) * np.fft.rfft(h, size), size)[:len(x)]
    return y.astype(np.float32)


def _lowpass(x, rate, cutoff):
    if cutoff >= rate * 0.45:
        return x
    return _one_pole_lowpass(x, rate, cutoff)


def _convolve(x, h):
    n = len(x) + len(h) - 1
    size = 1 << int(math.ceil(math.log2(max(2, n))))
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:len(x)].astype(np.float32)


@lru_cache(maxsize=24)
def hall_ir(rate, seconds, channel, seed=7):
    """Stereo-decorrelated synthetic hall impulse response (wet path)."""
    rng = np.random.default_rng(1000 + seed * 17 + channel * 5)
    n = int(rate * seconds)
    t = np.arange(n) / rate
    decay = np.exp(-6.8 * t / seconds)            # ~-60 dB at the tail
    h = rng.normal(size=n).astype(np.float64) * decay
    # gentle diffusion: two short moving averages
    k = np.array([0.25, 0.5, 0.25])
    h = np.convolve(h, k, mode='same')
    h = np.convolve(h, k, mode='same')
    # frequency-dependent damping in the tail
    cutoff = 3200.0 + 3600.0 * (1.0 - channel * 0.2)
    h = _one_pole_lowpass(h.astype(np.float32), rate, cutoff).astype(np.float64)
    h /= max(1e-9, float(np.sqrt(np.sum(h * h))))
    return h.astype(np.float32)


def early_reflections(mono, rate, pan, depth, cfg, seed=0, rng=None):
    """Return (L, R) early-reflection signal at the configured level."""
    rng = rng or np.random.default_rng(seed + 11)
    n = len(mono)
    L = np.zeros(n, dtype=np.float32)
    R = np.zeros(n, dtype=np.float32)
    level = cfg.get('early', DEFAULTS['early'])
    if level <= 0:
        return L, R
    taps = cfg.get('early_ms', DEFAULTS['early_ms'])
    # stereo bang: alternate taps toward the opposite side of the source
    for j, ms in enumerate(taps):
        delay = int(round(rate * (ms * (0.8 + 0.5 * depth) + rng.uniform(-1.5, 1.5)) / 1000.0))
        gain = level * (0.60 ** (j + 1)) * rng.uniform(0.82, 1.12)
        if delay <= 0 or delay >= n:
            continue
        src = mono[:n - delay] * gain
        side = 0.5 + 0.32 * np.sin((j + 1) * 1.7 + pan * 2.0)
        L[delay:] += src * (1.0 - side) * 1.25
        R[delay:] += src * side * 1.25
    return L, R


def spatialize(mono, tr, cfg, rate, index=0):
    """Spatialise one MONO track to stereo (pan, distance, early, hall).

    Returns (stereo_float32, info_dict).  The function is linear in ``mono`` so
    processed stems still sum to the final mix.
    """
    cfg = dict(DEFAULTS, **(cfg or {}))
    name = tr['instrument']
    pos = position(name, cfg, tr)
    pan = float(max(-1.0, min(1.0, pos['pan'])))
    depth = float(pos['depth'])
    mono = np.asarray(mono, dtype=np.float32)
    # direct path: distance attenuation + HF damping
    direct = mono * (10.0 ** (pos['direct_db'] / 20.0))
    if cfg['hf_damping'] > 0 and depth > 0.05:
        cutoff = 18000.0 - 10500.0 * depth * cfg['hf_damping']
        direct = _lowpass(direct, rate, max(2600.0, cutoff))
    # pan (equal-power)
    theta = (pan + 1.0) * 0.25 * math.pi
    L = direct * math.cos(theta)
    R = direct * math.sin(theta)
    wet = float(pos['reverb_send'])
    early_l, early_r = early_reflections(mono, rate, pan, depth, cfg, seed=cfg.get('seed', 7) + index)
    L += early_l
    R += early_r
    if wet > 0:
        hL = hall_ir(rate, float(cfg['hall_s']), 0, int(cfg.get('seed', 7)))
        hR = hall_ir(rate, float(cfg['hall_s']), 1, int(cfg.get('seed', 7)))
        # distance-dependent tail damping + pre-delay
        send = _lowpass(mono, rate, max(1800.0, 9000.0 - 5200.0 * depth)) if depth > 0.08 else mono
        pre = int(round(rate * pos['predelay_ms'] / 1000.0))
        padded = np.zeros(len(send) + min(pre, int(rate * 0.2)), dtype=np.float32)
        padded[pre:pre + len(send)] = send
        wL = _convolve(padded, hL)[:len(mono)] * (wet * 0.9)
        wR = _convolve(padded, hR)[:len(mono)] * (wet * 0.9)
        L += wL
        R += wR
    info = dict(pan=pan, depth=depth, distance_m=pos['distance_m'], direct_db=pos['direct_db'],
                reverb_send=wet, predelay_ms=pos['predelay_ms'], hf_damping=pos['hf_damping'],
                early=cfg['early'], group=pos['group'])
    return np.stack([L, R], axis=1).astype(np.float32), info


if __name__ == '__main__':
    import argparse, json
    from pathlib import Path
    p = argparse.ArgumentParser(description='Show the stage layout for a score')
    p.add_argument('score', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    sc = json.loads(a.score.read_text())
    rep = stage_report(sc)
    text = json.dumps(rep, indent=2, ensure_ascii=False)
    if a.out:
        a.out.write_text(text)
    else:
        print(text)
