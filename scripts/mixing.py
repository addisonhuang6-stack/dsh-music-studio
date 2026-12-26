"""Frequency-aware mixing: EQ, dynamic EQ, compression, sidechain, limiter,
masking detection and stereo width.

``mixing.py`` can be used on its own (see the CLI at the bottom) or is invoked
by ``ensemble.py`` when a score contains a ``mix`` block.  The engine is
heuristic: every decision is derived from measured spectra/envelopes, reported
in a JSON report and is *not* a substitute for human listening.

Per-track processing and the master stage are arranged so that the written
stems still sum to the final mix: all bus/limiter gain curves are baked into
each stem identically, and linear master filters (EQ, width) are applied to
every stem.  This keeps stems re-mixable and makes automated sums/tests exact.
"""
from bisect import bisect_left
import json
import math
from pathlib import Path

import numpy as np

import tracks as trackmod

SR = 44100
BANDS = [(31, 63), (63, 125), (125, 250), (250, 500), (500, 1000),
         (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000)]
BAND_CENTERS = [45, 90, 180, 360, 720, 1440, 2880, 5760, 11000]
LEAD_ROLES = ('main_lead', 'lead')
BASS_ROLES = ('bass',)
ACCENT_ROLES = ('accent',)

DEFAULTS = dict(
    enabled=True,
    auto_eq=True,
    auto_compress=True,
    auto_dynamic_eq=False,      # gentle de-harsh dynamic EQ; enable via config/critic
    masking_aware=True,
    masking_cut_db=2.4,
    masking_min_ratio=0.34,
    sidechain='auto',           # False, 'auto' or dict
    master=dict(
        limiter=True,
        ceiling_db=-1.2,
        lookahead_ms=6.0,
        release_ms=90.0,
        width=1.06,
        bass_mono_hz=110.0,
        target_peak=0.92,
        master_eq='auto',
        bus_comp='auto',
    ),
)

# conservative high-pass points: keep fundamentals, remove sub rumble
HIGHPASS = dict(violin=110, viola=90, cello=45, contrabass=30, flute=170, piccolo=240,
                oboe=170, clarinet=110, bassoon=55, saxophone=85, horn=65, trumpet=110,
                trombone=50, tuba=30, timpani=30, harp=36, piano=30, guitar=60, bass=28,
                kick=26, snare=85, hat=160, bell=150, glock=450, choir=75, organ=32,
                strings=48, synth=28)


def _db(x):
    return 20.0 * math.log10(max(1e-12, float(x)))


# --------------------------------------------------------------------------- biquads
def biquad(kind, freq, sr=SR, gain_db=0.0, q=0.707):
    """RBJ cookbook biquad coefficients (b0,b1,b2,a0,a1,a2)."""
    freq = float(max(10.0, min(sr * 0.45, freq)))
    w0 = 2.0 * math.pi * freq / sr
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * max(1e-4, q))
    A = 10.0 ** (gain_db / 40.0)
    if kind == 'highpass':
        b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == 'lowpass':
        b0, b1, b2 = (1 - cw) / 2, 1 - cw, (1 - cw) / 2
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == 'peaking':
        b0 = 1 + alpha * A
        b1 = -2 * cw
        b2 = 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * cw, 1 - alpha / A
    elif kind == 'lowshelf':
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1) - (A - 1) * cw + sq)
        b1 = 2 * A * ((A - 1) - (A + 1) * cw)
        b2 = A * ((A + 1) - (A - 1) * cw - sq)
        a0 = (A + 1) + (A - 1) * cw + sq
        a1 = -2 * ((A - 1) + (A + 1) * cw)
        a2 = (A + 1) + (A - 1) * cw - sq
    elif kind == 'highshelf':
        sq = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1) + (A - 1) * cw + sq)
        b1 = -2 * A * ((A - 1) + (A + 1) * cw)
        b2 = A * ((A + 1) + (A - 1) * cw - sq)
        a0 = (A + 1) - (A - 1) * cw + sq
        a1 = 2 * ((A - 1) - (A + 1) * cw)
        a2 = (A + 1) - (A - 1) * cw - sq
    else:
        raise ValueError(f'Unknown biquad type {kind!r}')
    return b0, b1, b2, a0, a1, a2


def response(kind, freq, gain_db=0.0, q=0.707, sr=SR, freqs=None):
    """Complex frequency response of a biquad on ``freqs``."""
    b0, b1, b2, a0, a1, a2 = biquad(kind, freq, sr, gain_db, q)
    z = np.exp(-2j * np.pi * np.asarray(freqs, dtype=float) / sr)
    z2 = z * z
    return (b0 + b1 * z + b2 * z2) / (a0 + a1 * z + a2 * z2)


def chain_response(bands, freqs, sr=SR):
    h = np.ones(len(freqs), dtype=complex)
    for band in bands or []:
        kind = band.get('type', band.get('kind', 'peaking'))
        h *= response(kind, band['freq'], band.get('gain_db', 0.0), band.get('q', 0.707),
                      sr, freqs)
    return h


def apply_chain(x, bands, sr=SR, block=1 << 18, tail=16384):
    """Apply a static biquad chain via FFT overlap-add (mono or stereo)."""
    x = np.asarray(x, dtype=np.float32)
    if not bands:
        return x.copy()
    if x.ndim == 1:
        return _filter_mono(x, bands, sr, block, tail)
    return np.stack([_filter_mono(x[:, c], bands, sr, block, tail) for c in range(x.shape[1])], axis=1)


def _filter_mono(x, bands, sr, block, tail):
    n = len(x)
    if n == 0:
        return x.copy()
    size = min(block, 1 << max(8, int(math.ceil(math.log2(max(2, n))))))
    if n <= size:
        fr = np.fft.rfftfreq(n, 1.0 / sr)
        return np.fft.irfft(np.fft.rfft(x.astype(np.float64), n) * chain_response(bands, fr, sr), n).astype(np.float32)
    hop = size - tail
    fr = np.fft.rfftfreq(size, 1.0 / sr)
    H = chain_response(bands, fr, sr)
    out = np.zeros(n, dtype=np.float64)
    win = np.ones(size)
    for start in range(0, n, hop):
        seg = np.zeros(size, dtype=np.float64)
        chunk = x[start:start + size]
        seg[:len(chunk)] = chunk
        y = np.fft.irfft(np.fft.rfft(seg) * H, size)
        m = min(size, n - start)
        out[start:start + m] += y[:m]
    return out.astype(np.float32)


# --------------------------------------------------------------------------- analysis
def _rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def spectrum_profile(x, sr=SR):
    """Coarse spectral summary (mono or stereo)."""
    x = np.asarray(x, dtype=np.float32)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    n = len(mono)
    if n == 0:
        return dict(bands_db=[-120.0] * len(BANDS), centroid_hz=0.0, tilt_db=-0.0)
    size = min(1 << 17, 1 << int(math.ceil(math.log2(max(2, n)))))
    seg = mono[:size]
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1.0 / sr)
    total = float(sp.sum()) + 1e-20
    bands = []
    for lo, hi in BANDS:
        m = (fr >= lo) & (fr < hi)
        bands.append(round(10 * math.log10(max(1e-20, float(sp[m].sum()) / total)), 2))
    centroid = float((fr * sp).sum() / total)
    # spectral tilt in dB/octave approximated by least squares over bands with energy
    xs, ys = [], []
    for (lo, hi), db in zip(BANDS, bands):
        if db > -35:
            xs.append(math.log2(math.sqrt(lo * hi)))
            ys.append(db)
    tilt = float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else 0.0
    return dict(bands_db=bands, centroid_hz=round(centroid, 1), tilt_db=round(tilt, 2))


def _band_energies(x, sr=SR, nfft=4096, hop=4096):
    """Per-frame band energy (linear) of a mono signal."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x)
    if n < nfft:
        x = np.pad(x, (0, nfft - n))
        n = nfft
    frames = 1 + (n - nfft) // hop
    win = np.hanning(nfft).astype(np.float32)
    fr = np.fft.rfftfreq(nfft, 1.0 / sr)
    masks = [((fr >= lo) & (fr < hi)) for lo, hi in BANDS]
    out = np.empty((frames, len(BANDS)), dtype=np.float64)
    for fi in range(frames):
        seg = x[fi * hop:fi * hop + nfft] * win
        sp = np.abs(np.fft.rfft(seg)) ** 2
        for bi, m in enumerate(masks):
            out[fi, bi] = float(sp[m].sum())
    return out, hop


def detect_masking(stems, sr=SR, roles=None, names=None, lead_indices=None, nfft=4096, hop=4096,
                   tids=None):
    """Estimate how much accompaniment masks the main melody.

    ``stems`` is a list of mono/stereo arrays aligned with ``names``/``roles``.
    Lead/counter/culprit identity is reported by 0-based index, unique
    ``track_id`` and instrument label; instrument names alone are never used to
    decide which track is the lead (two violins are distinct tracks).
    """
    n = len(stems)
    names = names or [f'track{i+1}' for i in range(n)]
    tids = list(tids) if tids is not None else [f'track-{i+1}' for i in range(n)]
    roles = roles or ['support'] * n
    if lead_indices is None:
        lead_indices = [i for i, r in enumerate(roles) if r in LEAD_ROLES]
    if not lead_indices:
        # fall back to the loudest track
        lead_indices = [int(np.argmax([_rms(s) for s in stems]))] if n else []
    track_e = []
    hop_used = hop
    for s in stems:
        e, hop_used = _band_energies(s, sr, nfft, hop)
        track_e.append(e)
    frames = min(len(e) for e in track_e) if track_e else 0
    if frames == 0 or not lead_indices:
        return dict(masking_index=0.0, lead_tracks=[], lead_track_ids=[], lead_indices=[],
                    bands=[], conflicts=[], clarity_db=0.0)
    track_e = np.stack([e[:frames] for e in track_e])          # (N, T, B)
    lead_e = track_e[lead_indices].sum(axis=0)                  # (T, B)
    other_idx = [i for i in range(n) if i not in lead_indices]
    other_e = track_e[other_idx].sum(axis=0) if other_idx else np.zeros_like(lead_e)
    # frames where the lead carries energy in a band
    lead_band_max = lead_e.max(axis=0) + 1e-20                  # (B,)
    active = lead_e > (lead_band_max[None, :] * 10 ** (-4.0))  # within 40 dB of the band peak
    ratio = np.where(active, other_e / np.maximum(1e-20, lead_e + other_e), 0.0)
    lead_energy_share = lead_e.sum(axis=0) / (lead_e.sum() + 1e-20)  # (B,)
    band_mask = np.array([ratio[:, b][active[:, b]].mean() if active[:, b].any() else 0.0
                          for b in range(len(BANDS))])
    # only bands that actually carry a meaningful share of the lead belong to
    # the melody's masking footprint (low-band leakage would otherwise dominate)
    keep = lead_energy_share >= 0.04
    if not keep.any():
        keep = lead_energy_share >= lead_energy_share.max() * 0.5
    weights = lead_energy_share * keep
    weights = weights / max(1e-12, float(weights.sum()))
    masking_index = float((band_mask * weights).sum())
    # lead clarity in the lead's own bands (power ratio)
    keep3 = keep[None, :]
    other_in_lead = float((other_e * active * keep3).sum())
    lead_in_active = float((lead_e * active * keep3).sum())
    clarity_db = 10 * math.log10((lead_in_active + 1e-20) / (other_in_lead + 1e-20))
    bands = []
    conflicts = []
    for b, (lo, hi) in enumerate(BANDS):
        act = active[:, b]
        if not act.any() or not keep[b]:
            bands.append(dict(lo=lo, hi=hi, center=BAND_CENTERS[b], lead_db=-120.0,
                              acc_db=-120.0, masking=0.0, culprits=[], lead_share=0.0))
            continue
        le = float(lead_e[act, b].mean())
        oe = float(other_e[act, b].mean())
        culprits = []
        for i in other_idx:
            e = float(track_e[i][act, b].mean())
            culprits.append((e, names[i], roles[i], i))
        culprits.sort(reverse=True)
        top = [dict(track=c[1], role=c[2], db=round(10 * math.log10(c[0] + 1e-20), 1),
                    share=round(c[0] / (oe + 1e-20), 2), track_id=tids[c[3]],
                    track_index=c[3] + 1) for c in culprits[:3]]
        bands.append(dict(lo=lo, hi=hi, center=BAND_CENTERS[b],
                          lead_db=round(10 * math.log10(le + 1e-20), 1),
                          acc_db=round(10 * math.log10(oe + 1e-20), 1),
                          masking=round(float(band_mask[b]), 3), culprits=top,
                          lead_share=round(float(lead_energy_share[b]), 3)))
        if band_mask[b] >= 0.30 and lead_energy_share[b] >= 0.04 and bands[-1]['lead_db'] > -34:
            for c in top[:2]:
                conflicts.append(dict(band=f'{lo}-{hi}Hz', center=BAND_CENTERS[b],
                                      masking=round(float(band_mask[b]), 3),
                                      culprit=c['track'], culprit_role=c['role'],
                                      culprit_share=c['share'],
                                      culprit_id=c['track_id'], culprit_index=c['track_index']))
    conflicts.sort(key=lambda c: c['masking'] * (lead_energy_share[BAND_CENTERS.index(c['center'])] if c['center'] in BAND_CENTERS else 0.1), reverse=True)
    return dict(masking_index=round(masking_index, 4), clarity_db=round(clarity_db, 2),
                lead_tracks=[names[i] for i in lead_indices],
                lead_track_ids=[tids[i] for i in lead_indices],
                lead_indices=[i + 1 for i in lead_indices],
                bands=bands, conflicts=conflicts[:8])


# --------------------------------------------------------------------------- dynamics
def _frame_peak_db(x, sr, hop=128):
    x = np.asarray(x, dtype=np.float32)
    mono = np.max(np.abs(x), axis=1) if x.ndim == 2 else np.abs(x)
    n = len(mono)
    frames = max(1, int(math.ceil(n / hop)))
    pad = frames * hop - n
    if pad:
        mono = np.pad(mono, (0, pad))
    return 20 * np.log10(mono.reshape(frames, hop).max(axis=1) + 1e-9), hop


def _frame_rms_db(x, sr, hop=256):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x)
    frames = max(1, int(math.ceil(n / hop)))
    pad = frames * hop - n
    if pad:
        x = np.pad(x, (0, pad))
    fr = x.reshape(frames, hop)
    return 10 * np.log10((fr * fr).mean(axis=1) + 1e-12), hop


def _smooth_reduction(target_db, sr, hop, attack_ms, release_ms):
    """Attack/release smoothing over frames; target_db is reduction (>=0)."""
    a_att = math.exp(-hop / (sr * max(0.0005, attack_ms / 1000.0)))
    a_rel = math.exp(-hop / (sr * max(0.001, release_ms / 1000.0)))
    state = 0.0
    out = np.empty(len(target_db), dtype=np.float32)
    for i, t in enumerate(target_db):
        a = a_att if t > state else a_rel
        state = a * state + (1 - a) * float(t)
        out[i] = state
    return out


def _to_samples(values, hop, n):
    """Piecewise linear interpolation of frame values (length frames) to n samples."""
    frames = len(values)
    centers = (np.arange(frames) + 0.5) * hop
    xs = np.arange(n)
    return np.interp(xs, centers, values, left=values[0] if frames else 0.0,
                     right=values[-1] if frames else 0.0)


def compressor(x, sr=SR, threshold_db=-18.0, ratio=2.0, attack_ms=10.0, release_ms=120.0,
               knee_db=6.0, makeup_db=0.0, hop=256, return_gain=False):
    """Stereo-linked feed-forward compressor.  Returns (y, info[, gain])."""
    x = np.asarray(x, dtype=np.float32)
    level, hop = _frame_rms_db(x, sr, hop)
    over = level - threshold_db
    if knee_db > 0:
        soft = np.where(over <= -knee_db / 2, 0.0,
                        np.where(over >= knee_db / 2, over * (1 - 1 / ratio),
                                 (1 - 1 / ratio) * (over + knee_db / 2) ** 2 / (2 * knee_db)))
    else:
        soft = np.maximum(0.0, over) * (1 - 1 / ratio)
    red = _smooth_reduction(np.maximum(0.0, soft), sr, hop, attack_ms, release_ms)
    gain = _to_samples(10 ** (-(red - makeup_db) / 20), hop, len(x)).astype(np.float32)
    y = x * (gain[:, None] if x.ndim == 2 else gain)
    info = dict(threshold_db=threshold_db, ratio=ratio, attack_ms=attack_ms,
                release_ms=release_ms, max_gr_db=round(float(red.max()), 2),
                mean_gr_db=round(float(red.mean()), 2), makeup_db=makeup_db)
    if return_gain:
        return y.astype(np.float32), info, gain
    return y.astype(np.float32), info


def sidechain_env(key, sr=SR, depth_db=2.0, attack_ms=8.0, release_ms=140.0,
                  threshold_db=None, range_db=8.0, hop=256):
    """Return a linear ducking gain curve derived from a key signal."""
    arr = np.asarray(key, dtype=np.float32)
    if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-5:
        # silent key: never duck (important for role-aware sidechain sections
        # where the active main lead is resting)
        return np.zeros(len(arr), dtype=np.float32), dict(
            threshold_db=-120.0, depth_db=depth_db, max_gr_db=0.0)
    level, hop = _frame_rms_db(key, sr, hop)
    if threshold_db is None:
        active = level[level > (level.max() - 30)]
        threshold_db = float(np.percentile(active, 70) - 6.0) if len(active) else float(level.mean())
    target = depth_db * np.clip((level - threshold_db) / max(0.5, range_db), 0.0, 1.0)
    red = _smooth_reduction(target, sr, hop, attack_ms, release_ms)
    return _to_samples(red, hop, len(key) if hasattr(key, '__len__') else 0).astype(np.float32), dict(
        threshold_db=round(threshold_db, 2), depth_db=depth_db, max_gr_db=round(float(red.max()), 2))


def sidechain_compress(x, key, sr=SR, **kw):
    curve, info = sidechain_env(key, sr, **kw)
    n = min(len(x), len(curve))
    gain = (10 ** (-curve[:n] / 20)).astype(np.float32)
    y = np.asarray(x, dtype=np.float32)[:n] * (gain[:, None] if np.ndim(x) == 2 else gain)
    return y.astype(np.float32), info


def limiter(x, sr=SR, ceiling_db=-1.2, lookahead_ms=6.0, release_ms=90.0, hop=64,
            return_gain=False):
    """Look-ahead brickwall limiter.  Returns (y, info[, gain])."""
    x = np.asarray(x, dtype=np.float32)
    ceiling = 10 ** (ceiling_db / 20.0)
    peak_db, hop = _frame_peak_db(x, sr, hop)
    peak = 10 ** (peak_db / 20.0)
    need = np.minimum(1.0, ceiling / np.maximum(1e-9, peak))
    w = max(1, int(round(lookahead_ms / 1000.0 * sr / hop)))
    # look ahead: a peak must lower the gain of the preceding w frames too
    acc = need.copy()
    for s in range(1, w + 1):
        acc[:-s] = np.minimum(acc[:-s], need[s:])
    # release smoothing on gain reduction (attack is handled by look-ahead)
    a_rel = math.exp(-hop / (sr * max(0.001, release_ms / 1000.0)))
    state = 1.0
    g = np.empty_like(acc)
    for i, t in enumerate(acc):
        state = min(t, a_rel * state + (1 - a_rel) * t)
        g[i] = state
    gain = _to_samples(g, hop, len(x)).astype(np.float32)
    y = x * (gain[:, None] if x.ndim == 2 else gain)
    peak_out = float(np.max(np.abs(y))) if len(y) else 0.0
    over = peak_out / ceiling if peak_out > 0 else 1.0
    if over > 1.0:
        y *= 1.0 / over
    info = dict(ceiling_db=ceiling_db, lookahead_ms=lookahead_ms, release_ms=release_ms,
                max_gr_db=round(float(-20 * math.log10(max(1e-9, float(g.min())))), 2),
                peak_out_db=round(_db(max(1e-9, float(np.max(np.abs(y))) if len(y) else 0.0)), 2))
    if return_gain:
        return y.astype(np.float32), info, gain
    return y.astype(np.float32), info


def stereo_width(x, width=1.0, sr=SR, bass_mono_hz=0.0):
    """Mid/side width control with optional bass mono fold-down."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != 2:
        return x.copy()
    M = 0.5 * (x[:, 0] + x[:, 1])
    S = 0.5 * (x[:, 0] - x[:, 1])
    if bass_mono_hz and bass_mono_hz > 0:
        # low-pass the side signal to remove low-frequency stereo content
        b = 1.0 - math.exp(-2 * math.pi * bass_mono_hz / sr)
        # one-pole low-pass on the side signal using FFT convolution kernel
        n = min(len(S), int(math.ceil(math.log(1e-3) / math.log(max(1e-9, 1 - b)))))
        h = (b * ((1 - b) ** np.arange(n))).astype(np.float64)
        size = 1 << int(math.ceil(math.log2(max(2, len(S) + n))))
        low = np.fft.irfft(np.fft.rfft(S.astype(np.float64), size) * np.fft.rfft(h, size), size)[:len(S)]
        S = S - low * 0.92
    if width != 1.0:
        S = S * float(width)
    return np.stack([M + S, M - S], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- auto plans
def _role_map(score):
    return {i: (t.get('role') or 'support') for i, t in enumerate(score.get('tracks', []))}


def _lead_indices(score):
    roles = _role_map(score)
    idx = [i for i, r in roles.items() if r in LEAD_ROLES]
    return idx


def _instrument_family(name):
    if name in ('violin', 'viola', 'cello', 'contrabass', 'strings'):
        return 'strings'
    if name in ('flute', 'piccolo', 'oboe', 'clarinet', 'bassoon', 'saxophone'):
        return 'winds'
    if name in ('horn', 'trumpet', 'trombone', 'tuba'):
        return 'brass'
    if name in ('timpani', 'bell', 'glock', 'kick', 'snare', 'hat'):
        return 'percussion'
    if name in ('piano', 'harp', 'organ'):
        return 'keyboard'
    if name in ('guitar', 'bass'):
        return 'band'
    if name == 'choir':
        return 'choir'
    return 'other'


def _base_bands(instrument, role, cfg):
    """Instrument/role-specific starting EQ; never a single global curve."""
    hp = HIGHPASS.get(instrument, 55)
    lp = float(cfg.get('lead_presence', 1.0)) if cfg else 1.0
    bands = [dict(type='highpass', freq=hp, q=0.707, gain_db=0.0, why='rumble')]
    fam = _instrument_family(instrument)
    lead = role in LEAD_ROLES
    counter = role == 'counter_melody'
    harmony = role in ('harmony', 'background')
    rhythm = role == 'rhythm'
    if lead and fam in ('winds', 'strings', 'brass'):
        bands += [dict(type='peaking', freq=3000 if fam != 'brass' else 2600, q=0.9,
                       gain_db=round((1.2 if fam != 'brass' else 0.8) * lp, 2), why='lead presence'),
                  dict(type='peaking', freq=300, q=1.0, gain_db=-0.8, why='lead mud')]
    elif lead:
        bands += [dict(type='peaking', freq=3200, q=0.9, gain_db=round(1.0 * lp, 2), why='lead presence')]
    elif counter:
        bands += [dict(type='peaking', freq=2600, q=0.9, gain_db=0.7, why='counter presence'),
                  dict(type='peaking', freq=320, q=1.0, gain_db=-0.8, why='counter mud')]
    if harmony:
        if fam in ('strings', 'choir'):
            bands += [dict(type='peaking', freq=360, q=1.0, gain_db=-1.4, why='string/choir mud'),
                      dict(type='highshelf', freq=7000, q=0.7, gain_db=0.8, why='air')]
        elif fam == 'brass':
            bands += [dict(type='peaking', freq=2800, q=1.0, gain_db=-1.2, why='brass backing'),
                      dict(type='highshelf', freq=6500, q=0.7, gain_db=-0.8, why='brass backing')]
        elif fam == 'winds':
            bands += [dict(type='peaking', freq=2800, q=1.0, gain_db=-0.8, why='wind backing')]
    if rhythm and fam in ('keyboard', 'band'):
        bands += [dict(type='peaking', freq=320, q=1.0, gain_db=-1.4, why='rhythm mud'),
                  dict(type='peaking', freq=4200, q=0.9, gain_db=0.8, why='rhythm bite')]
    if instrument in ('bass', 'contrabass', 'tuba', 'kick'):
        bands += [dict(type='lowshelf', freq=95, q=0.7, gain_db=0.8, why='low weight')]
    if instrument in ('snare', 'hat'):
        bands += [dict(type='highshelf', freq=8000, q=0.7, gain_db=0.8 if instrument == 'hat' else 0.4,
                       why='percussion shimmer')]
    return bands


def auto_eq_plan(score, stems, sr, cfg, masking=None):
    """Return ({track_index: [bands]}, masking_report, notes)."""
    tracks = score.get('tracks', [])
    roles = [t.get('role') or 'support' for t in tracks]
    names = [t['instrument'] for t in tracks]
    leads = _lead_indices(score)
    if masking is None:
        masking = detect_masking(stems, sr, roles, names, leads)
    plan = {}
    if not cfg.get('auto_eq', True):
        return plan, masking, ['auto_eq disabled']
    for i, tr in enumerate(tracks):
        plan[i] = _base_bands(tr['instrument'], roles[i], cfg)
    notes = []
    cut_count = {i: 0 for i in range(len(tracks))}
    lift_count = {i: 0 for i in leads}
    # masking-aware cuts on the strongest culprits of the lead's masked bands
    if cfg.get('masking_aware', True) and masking.get('bands'):
        cut_cap = float(cfg.get('masking_cut_db', 2.4))
        min_ratio = float(cfg.get('masking_min_ratio', 0.34))
        index_by_name = {}
        for i, n in enumerate(names):
            index_by_name.setdefault(n, []).append(i)
        for band in masking['bands']:
            if band['masking'] < min_ratio:
                continue
            center = band['center']
            # only cut when the band actually matters to the lead
            if band['lead_db'] < -38:
                continue
            for c in band['culprits'][:2]:
                share = float(c.get('share', 0.0))
                if share < 0.18:
                    continue
                for idx in index_by_name.get(c['track'], []):
                    if idx in leads or roles[idx] == 'bass' and center > 500:
                        continue
                    if cut_count[idx] >= 3 or len(plan[idx]) >= 8:
                        continue
                    cut = min(2.8, cut_cap * (0.55 + 0.9 * band['masking']) * (0.6 + share))
                    used = sum(max(0.0, -b.get('gain_db', 0.0)) for b in plan[idx]
                               if b.get('why') and 'masking' in b.get('why', ''))
                    cut = min(cut, max(0.0, 4.0 - used))
                    if cut <= 0.05:
                        continue
                    bands = plan[idx]
                    # merge with a nearby peaking band if present
                    merged = False
                    for bnd in bands:
                        if bnd['type'] == 'peaking' and abs(bnd['freq'] - center) / center < 0.35:
                            bnd['gain_db'] = round(max(-4.5, bnd['gain_db'] - cut), 2)
                            bnd['why'] = (bnd.get('why', '') + '+masking').strip('+')
                            merged = True
                            break
                    if not merged:
                        bands.append(dict(type='peaking', freq=center, q=1.1, gain_db=round(-cut, 2),
                                          why='masking cut'))
                    cut_count[idx] += 1
                notes.append(f"cut {c['track']} at {center} Hz ({band['masking']:.2f})")
            # small lead presence lift in the masked band
            for li in leads:
                if lift_count.get(li, 0) >= 2:
                    continue
                for bnd in plan[li]:
                    if bnd['type'] == 'peaking' and abs(bnd['freq'] - center) / center < 0.35:
                        bnd['gain_db'] = round(min(3.0, bnd['gain_db'] + min(0.8, 0.5 * band['masking'])), 2)
                        break
                else:
                    plan[li].append(dict(type='peaking', freq=center, q=1.2,
                                         gain_db=round(min(1.2, 0.6 * band['masking']), 2),
                                         why='lead lift'))
                lift_count[li] = lift_count.get(li, 0) + 1
    # explicit override
    override = cfg.get('eq_plan')
    if isinstance(override, dict):
        for k, v in override.items():
            try:
                idx = int(k)
            except ValueError:
                idx = next((i for i, n in enumerate(names) if n == k), None)
            if idx is not None:
                plan[idx] = list(v)
                notes.append(f'eq_plan override for track {idx}')
    return plan, masking, notes


def auto_comp_plan(score, stems, sr, cfg):
    """Gentle per-track compression derived from crest factor."""
    if not cfg.get('auto_compress', True):
        return {}, ['auto_compress disabled']
    strength = float(cfg.get('compress_strength', 1.0))
    plan, notes = {}, []
    for i, tr in enumerate(score.get('tracks', [])):
        x = stems[i]
        rms_db = _db(_rms(x))
        peak_db = _db(float(np.max(np.abs(x))) if len(x) else 0.0)
        crest = peak_db - rms_db
        fam = _instrument_family(tr['instrument'])
        if crest < 9.0 or rms_db < -60:
            continue
        ratio = 1.5 + min(1.8, (crest - 9.0) * 0.12)
        ratio = 1.0 + (ratio - 1.0) * strength
        threshold = rms_db + min(8.0, 3.5 + crest * 0.25)
        attack, release = 12.0, 160.0
        if fam == 'brass':
            attack, release = 18.0, 180.0
        elif fam == 'percussion':
            attack, release = 4.0, 90.0
        elif fam == 'strings':
            attack, release = 25.0, 220.0
        plan[i] = dict(threshold_db=round(threshold, 2), ratio=round(ratio, 2),
                       attack_ms=attack, release_ms=release, knee_db=6.0, makeup_db=0.0)
        notes.append(f'track {i+1} {tr["instrument"]}: crest {crest:.1f} dB -> ratio {ratio:.2f}')
    return plan, notes


def _track_role_at(track, beat):
    """Role of a track at a beat, honouring role_map segments."""
    rm = track.get('role_map')
    if rm:
        for r in rm:
            a = float(r.get('start_beat', r.get('start', 0.0)))
            b = float(r.get('end_beat', r.get('end', 1e9)))
            if a <= beat < b:
                return r.get('role') or 'support'
        return rm[-1].get('role') or 'support'
    return track.get('role') or 'support'


def _role_segments(score, sr, frames):
    """[(start_s, end_s, active_lead_indices)] from sections and role maps."""
    dur = frames / sr
    if score.get('duration_s'):
        dur = min(dur, float(score['duration_s']))
    tracks = score.get('tracks', [])
    import tempo as tempo_mod
    tm = tempo_mod.TempoMap.from_score(score)
    starts = {0.0}
    for sec in score.get('sections') or []:
        if sec.get('start_beat') is not None:
            t0 = tm.time_for_start(float(sec['start_beat']))
        else:
            t0 = float(sec.get('start_s', 0.0))
        if 0.05 < t0 < dur - 0.05:
            starts.add(t0)
    for t in tracks:
        for r in t.get('role_map') or []:
            for key in ('start_beat', 'end_beat', 'start', 'end'):
                if r.get(key) is not None:
                    t0 = tm.time_for_start(float(r[key]))
                    if 0.05 < t0 < dur - 0.05:
                        starts.add(t0)
    merged = [0.0]
    for b in sorted(starts):
        if b - merged[-1] > 0.02:
            merged.append(b)
    if dur - merged[-1] > 0.02:
        merged.append(dur)
    else:
        merged[-1] = dur
    base_leads = _lead_indices(score)
    segs = []
    for a, b in zip(merged, merged[1:]):
        mid = (a + b) / 2.0
        beat = tm.beat(mid)
        leads = [i for i, t in enumerate(tracks) if _track_role_at(t, beat) in LEAD_ROLES]
        segs.append((a, b, leads or base_leads))
    return segs


def auto_sidechain(score, stems, sr, cfg):
    """Return list of ducking jobs {key:[indices], targets:[indices], ...}."""
    raw = cfg.get('sidechain', 'auto')
    if raw is False or raw is None:
        return [], ['sidechain disabled']
    tracks = score.get('tracks', [])
    names = [t['instrument'] for t in tracks]
    tids = trackmod.track_ids(score)
    roles = [t.get('role') or 'support' for t in tracks]

    def idx_of(pred):
        return [i for i in range(len(tracks)) if pred(i)]

    jobs = []
    if isinstance(raw, dict):
        src = raw.get('source')
        follow = bool(raw.get('follow_roles'))
        # priority: explicit ids/1-based indices, then legacy source names
        if raw.get('source_ids') is not None:
            keys = trackmod.resolve_refs(score, raw.get('source_ids'), allow_names=False)
        elif isinstance(src, str) and src not in ('auto', 'leads'):
            keys = trackmod.resolve_refs(score, [src], allow_names=True)
        elif isinstance(src, list):
            keys = trackmod.resolve_refs(score, src, allow_names=True)
            if raw.get('source_indices') is not None:
                keys = trackmod.resolve_refs(score, raw.get('source_indices'), allow_names=False)
        else:
            keys = []
        if raw.get('target_ids') is not None:
            tgt = [t for t in trackmod.resolve_refs(score, raw.get('target_ids'), allow_names=False) if t not in keys]
        elif raw.get('target_indices') is not None:
            tgt = [t for t in trackmod.resolve_refs(score, raw.get('target_indices'), allow_names=False) if t not in keys]
        else:
            targets = raw.get('targets')
            if isinstance(targets, list) and targets and all(isinstance(t, int) and not isinstance(t, bool) for t in targets):
                tgt = [(int(t) - 1) if 1 <= int(t) <= len(tracks) else -1 for t in targets]
                tgt = [t for t in tgt if 0 <= t < len(tracks) and t not in keys]
            else:
                wanted = set(targets or [])
                tgt = [i for i in range(len(tracks)) if i not in keys and
                       (not wanted or names[i] in wanted or roles[i] in wanted or
                        tids[i] in wanted or (i + 1) in wanted)]
        if follow:
            lead_pool = keys or _lead_indices(score)
            if lead_pool and tgt:
                jobs.append(dict(keys=lead_pool, targets=tgt, follow_roles=True,
                                 restrict_keys=bool(keys),
                                 source_ids=[tids[i] for i in lead_pool],
                                 target_ids=[tids[i] for i in tgt],
                                 depth_db=float(raw.get('depth_db', 1.8)),
                                 attack_ms=float(raw.get('attack_ms', 8.0)),
                                 release_ms=float(raw.get('release_ms', 140.0)),
                                 range_db=float(raw.get('range_db', 8.0)),
                                 reason='explicit role-aware sidechain'))
            return jobs, [f'explicit role-aware sidechain from {[names[i] for i in lead_pool]} to {[names[i] for i in tgt]}']
        if keys and tgt:
            jobs.append(dict(keys=keys, targets=tgt, depth_db=float(raw.get('depth_db', 1.8)),
                             attack_ms=float(raw.get('attack_ms', 8.0)),
                             release_ms=float(raw.get('release_ms', 140.0)),
                             range_db=float(raw.get('range_db', 8.0)), reason='explicit',
                             source_ids=[tids[i] for i in keys], target_ids=[tids[i] for i in tgt]))
        return jobs, [f'explicit sidechain from {[names[i] for i in keys]}']
    # auto: kick ducks bass/pads; otherwise lead ducks accompaniment beds
    kicks = idx_of(lambda i: names[i] == 'kick')
    if kicks:
        tgt = idx_of(lambda i: roles[i] == 'bass' and i not in kicks)
        tgt += idx_of(lambda i: roles[i] in ('harmony', 'background', 'rhythm') and i not in kicks)
        tgt += idx_of(lambda i: names[i] in ('piano', 'harp', 'guitar', 'strings') and i not in kicks and i not in tgt)
        tgt = sorted(dict.fromkeys(tgt))
        if tgt:
            jobs.append(dict(keys=kicks, targets=tgt, depth_db=1.8, attack_ms=8.0, release_ms=140.0,
                             range_db=8.0, reason='kick ducks bass/pads',
                             source_ids=[tids[i] for i in kicks], target_ids=[tids[i] for i in tgt]))
            return jobs, [f'kick sidechain -> {[names[i] for i in tgt]}']
    leads = _lead_indices(score)
    if leads:
        tgt = idx_of(lambda i: roles[i] in ('harmony', 'background', 'rhythm') and i not in leads)
        if tgt:
            dynamic = any(t.get('role_map') for t in tracks)
            jobs.append(dict(keys=leads, targets=tgt, depth_db=1.4, attack_ms=12.0, release_ms=180.0,
                             range_db=8.0, reason='lead ducks beds', follow_roles=dynamic,
                             source_ids=[tids[i] for i in leads], target_ids=[tids[i] for i in tgt]))
            note = (f'role-aware lead sidechain -> {[names[i] for i in tgt]}' if dynamic
                    else f'lead sidechain -> {[names[i] for i in tgt]}')
            return jobs, [note]
    return [], ['no sidechain candidate']


# --------------------------------------------------------------------------- process
def _merge_cfg(cfg):
    out = dict(DEFAULTS)
    raw = dict(cfg or {})
    master = dict(DEFAULTS['master'])
    master.update(raw.pop('master', {}) or {})
    out.update(raw)
    out['master'] = master
    return out


def process(score, tracks_audio, sr=SR, cfg=None):
    """Run the automatic mix.

    Parameters
    ----------
    score : score dict (tracks/roles)
    tracks_audio : list of stereo float32 arrays, aligned with score['tracks']
    cfg : ``score['mix']`` dict

    Returns dict(stems=[...], mix=array, report=dict).  Stems are processed
    stems and sum to the mix (up to PCM rounding when saved).
    """
    cfg = _merge_cfg(cfg)
    tracks = score.get('tracks', [])
    names = [t['instrument'] for t in tracks]
    tids = trackmod.track_ids(score)
    roles = [t.get('role') or 'support' for t in tracks]
    n = len(tracks)
    if len(tracks_audio) != n:
        raise ValueError('tracks_audio must align with score tracks')
    stems = [np.asarray(a, dtype=np.float32).copy() for a in tracks_audio]
    frames = max((len(s) for s in stems), default=0)
    for s in stems:
        if len(s) != frames:
            raise ValueError('All track audio must share the same length')
    if n == 0 or frames == 0:
        return dict(stems=stems, mix=np.zeros((frames, 2), dtype=np.float32),
                    report=dict(empty=True))

    leads = _lead_indices(score)
    # --- analysis before
    masking_before = detect_masking(stems, sr, roles, names, leads, tids=tids)
    eq_plan, _, eq_notes = auto_eq_plan(score, stems, sr, cfg, masking_before)
    comp_plan, comp_notes = auto_comp_plan(score, stems, sr, cfg)
    sc_jobs, sc_notes = auto_sidechain(score, stems, sr, cfg)
    per_track = {}
    # --- per-track static EQ + compressor
    for i in range(n):
        x = stems[i]
        info = dict(instrument=names[i], role=roles[i], track_id=tids[i], track_index=i + 1)
        bands = eq_plan.get(i, [])
        if bands:
            x = apply_chain(x, bands, sr)
        info['eq'] = bands
        if i in comp_plan:
            x, ci = compressor(x, sr, **comp_plan[i])
            info['compressor'] = ci
        other = cfg.get('track_eq_override', {}).get(str(i)) or cfg.get('track_eq_override', {}).get(names[i])
        if other:
            x = apply_chain(x, other, sr)
            info['eq_override'] = other
        stems[i] = x.astype(np.float32)
        per_track[i] = info
    # --- optional dynamic EQ (de-harsh) on requested tracks
    dyn_cfg = cfg.get('dynamic_eq')
    if not dyn_cfg and cfg.get('auto_dynamic_eq'):
        targets = [names[i] for i, r in enumerate(roles) if r in ('harmony', 'background', 'rhythm')]
        if targets:
            dyn_cfg = dict(tracks=targets, bands=[
                dict(freq=3000.0, q=1.0, threshold_db=-34.0, ratio=2.0, max_cut_db=2.5,
                     attack_ms=6.0, release_ms=120.0)])
    if dyn_cfg:
        targets = dyn_cfg.get('tracks') if isinstance(dyn_cfg, dict) else None
        target_ids = dyn_cfg.get('track_ids') if isinstance(dyn_cfg, dict) else None
        target_roles = dyn_cfg.get('roles') if isinstance(dyn_cfg, dict) else None
        if target_ids is not None:
            dyn_targets = trackmod.resolve_refs(score, target_ids, allow_names=False)
        elif targets:
            dyn_targets = trackmod.resolve_refs(score, targets, allow_names=True)
            wanted = set(targets)
            for i in range(n):
                if (names[i] in wanted or roles[i] in wanted or (i + 1) in wanted) and i not in dyn_targets:
                    dyn_targets.append(i)
        elif target_roles:
            dyn_targets = [i for i, r in enumerate(roles) if r in set(target_roles)]
        else:
            dyn_targets = list(range(n))
        band_cfg = (dyn_cfg.get('bands') if isinstance(dyn_cfg, dict) else None) or [
            dict(freq=3200.0, q=1.0, threshold_db=-16.0, ratio=2.5, max_cut_db=3.0,
                 attack_ms=6.0, release_ms=120.0)]
        for i in range(n):
            if dyn_targets and i not in dyn_targets:
                continue
            x, di = dynamic_eq(stems[i], sr, band_cfg)
            stems[i] = x
            per_track[i]['dynamic_eq'] = di
    # --- sidechain ducking
    applied_sc = []
    for job in sc_jobs:
        if job.get('follow_roles'):
            # dynamic orchestration: key each segment by the section's own main lead(s)
            segs = _role_segments(score, sr, frames)
            union, src_secs, max_gr = set(), [], 0.0
            for a, b, seg_leads in segs:
                ia, ib = max(0, int(round(a * sr))), min(frames, int(round(b * sr)))
                if ib <= ia:
                    continue
                if job.get('restrict_keys'):
                    keys = [k for k in job['keys'] if k in seg_leads]
                else:
                    keys = list(seg_leads)
                keys = [k for k in keys if k not in job['targets']]
                if not keys:
                    continue
                key = sum(stems[k][ia:ib] for k in keys)
                curve, kinfo = sidechain_env(key, sr, depth_db=job['depth_db'],
                                             attack_ms=job['attack_ms'],
                                             release_ms=job['release_ms'],
                                             range_db=job['range_db'])
                gain = (10 ** (-curve[:ib - ia] / 20.0)).astype(np.float32)
                # short edge ramps so segment joins are click-free
                ramp = min(len(gain) // 2, int(0.02 * sr))
                if ramp > 1:
                    gain[:ramp] = np.linspace(1.0, gain[ramp], ramp, dtype=np.float32)
                    gain[-ramp:] = np.linspace(gain[-ramp - 1], 1.0, ramp, dtype=np.float32)
                for t in job['targets']:
                    if t in keys:
                        continue
                    stems[t][ia:ib] = stems[t][ia:ib] * gain[:, None]
                    per_track[t].setdefault('sidechain', []).append(dict(
                        source=[names[k] for k in keys], source_ids=[tids[k] for k in keys],
                        depth_db=job['depth_db'],
                        max_gr_db=kinfo['max_gr_db'], reason=job['reason']))
                union.update(keys)
                max_gr = max(max_gr, float(kinfo['max_gr_db']))
                src_secs.append(dict(start_s=round(a, 2), end_s=round(b, 2),
                                     source=[names[k] for k in keys],
                                     source_ids=[tids[k] for k in keys],
                                     source_indices=[k + 1 for k in keys],
                                     max_gr_db=kinfo['max_gr_db']))
            if src_secs:
                applied_sc.append(dict(source=[names[k] for k in sorted(union)],
                                       source_ids=[tids[k] for k in sorted(union)],
                                       source_indices=[k + 1 for k in sorted(union)],
                                       targets=[names[t] for t in job['targets']],
                                       target_ids=[tids[t] for t in job['targets']],
                                       target_indices=[t + 1 for t in job['targets']],
                                       depth_db=job['depth_db'], max_gr_db=round(max_gr, 2),
                                       follow_roles=True, sections=src_secs,
                                       reason=job['reason']))
            continue
        key = sum(stems[k] for k in job['keys'])
        curve, kinfo = sidechain_env(key, sr, depth_db=job['depth_db'], attack_ms=job['attack_ms'],
                                     release_ms=job['release_ms'], range_db=job['range_db'])
        gain = (10 ** (-curve[:frames] / 20.0)).astype(np.float32)
        for t in job['targets']:
            stems[t] = stems[t] * gain[:, None]
            per_track[t].setdefault('sidechain', []).append(dict(
                source=[names[k] for k in job['keys']], source_ids=[tids[k] for k in job['keys']],
                depth_db=job['depth_db'], max_gr_db=kinfo['max_gr_db'], reason=job['reason']))
        applied_sc.append(dict(source=[names[k] for k in job['keys']],
                               source_ids=[tids[k] for k in job['keys']],
                               source_indices=[k + 1 for k in job['keys']],
                               targets=[names[t] for t in job['targets']],
                               target_ids=[tids[t] for t in job['targets']],
                               target_indices=[t + 1 for t in job['targets']], **kinfo))
    # --- per-track width (linear; applied per stem)
    width = cfg.get('width')
    if width is not None:
        wcfg = width if isinstance(width, dict) else dict(default=width)
        for i in range(n):
            w = float(wcfg.get(names[i], wcfg.get(roles[i], wcfg.get('default', 1.0))))
            if w != 1.0:
                stems[i] = stereo_width(stems[i], w, sr, float(wcfg.get('bass_mono_hz', 0.0)))
                per_track[i]['width'] = w
    masking_after = detect_masking(stems, sr, roles, names, leads, tids=tids)
    mix = sum(stems, np.zeros((frames, 2), dtype=np.float32))
    # --- gain staging: tame the summed bus before the master chain so the
    # bus compressor and limiter only trim transients rather than squash the mix
    pre_peak = float(np.max(np.abs(mix))) if frames else 0.0
    stage_target = float(cfg.get('pre_mix_peak', 0.84))
    stage = 1.0
    if pre_peak > stage_target and pre_peak > 1e-9:
        stage = stage_target / pre_peak
        mix = mix * stage
        stems = [s * stage for s in stems]
    # --- master linear stage: EQ + width (same transform on every stem)
    mcfg = cfg['master']
    master_info = {}
    meq = mcfg.get('master_eq', 'auto')
    if meq == 'auto':
        meq = [dict(type='highpass', freq=26, q=0.707, gain_db=0.0, why='master rumble'),
               dict(type='lowshelf', freq=90, q=0.7, gain_db=0.5, why='master low weight'),
               dict(type='highshelf', freq=8500, q=0.7, gain_db=0.6, why='master air')]
    if meq:
        stems = [apply_chain(s, meq, sr) for s in stems]
        mix = apply_chain(mix, meq, sr)
        master_info['eq'] = meq
    mw = float(mcfg.get('width', 1.0))
    if mw != 1.0:
        stems = [stereo_width(s, mw, sr, float(mcfg.get('bass_mono_hz', 110.0))) for s in stems]
        mix = stereo_width(mix, mw, sr, float(mcfg.get('bass_mono_hz', 110.0)))
        master_info['width'] = mw
    # --- bus compressor (common gain curve applied to stems and mix)
    bus = mcfg.get('bus_comp', 'auto')
    if bus == 'auto':
        rms_db = _db(_rms(mix))
        peak_db = _db(float(np.max(np.abs(mix))) if frames else 0.0)
        crest = peak_db - rms_db
        bus = dict(threshold_db=round(rms_db + max(3.0, crest * 0.5), 2),
                   ratio=1.35 if crest > 10 else 1.15, attack_ms=30.0, release_ms=250.0,
                   knee_db=8.0, makeup_db=0.0) if cfg.get('bus_comp', True) is not False else None
    if bus:
        mix_c, bi, g = compressor(mix, sr, return_gain=True, **bus)
        stems = [s * g[:, None] for s in stems]
        mix = mix * g[:, None]
        master_info['bus_comp'] = bi
    # --- limiter (common gain curve)
    if mcfg.get('limiter', True):
        mix_lim, li, g = limiter(mix, sr, ceiling_db=float(mcfg.get('ceiling_db', -1.2)),
                                 lookahead_ms=float(mcfg.get('lookahead_ms', 6.0)),
                                 release_ms=float(mcfg.get('release_ms', 90.0)), return_gain=True)
        stems = [s * g[:, None] for s in stems]
        mix = mix * g[:, None]
        master_info['limiter'] = li
    # --- final common normalisation to target peak
    target = float(mcfg.get('target_peak', 0.92))
    peak = float(np.max(np.abs(mix))) if frames else 0.0
    scale = target / peak if peak > 1e-9 else 1.0
    mix = (mix * scale).astype(np.float32)
    stems = [(s * scale).astype(np.float32) for s in stems]
    master_info.update(peak=round(float(np.max(np.abs(mix))), 5),
                       rms_db=round(_db(_rms(mix)), 2),
                       crest_db=round(_db(float(np.max(np.abs(mix)))) - _db(_rms(mix)), 2),
                       scale=round(scale, 4), pre_stage_gain=round(stage, 4),
                       pre_stage_peak=round(pre_peak, 4))
    # --- report
    report = dict(
        enabled=True,
        config={k: v for k, v in cfg.items() if k not in ('eq_plan',)},
        masking_before=masking_before,
        masking_after=masking_after,
        track_ids=tids,
        eq_plans={(names[i] if names.count(names[i]) == 1 else f'{i+1}-{names[i]}') or f'track{i+1}': eq_plan.get(i, [])
                  for i in range(n)},
        compressor_plans={f'{i+1}-{names[i]}': comp_plan.get(i) for i in range(n) if i in comp_plan},
        sidechain=applied_sc,
        per_track={f'{i+1}-{names[i]}': per_track[i] for i in range(n)},
        master=master_info,
        notes=eq_notes + comp_notes + sc_notes,
    )
    return dict(stems=stems, mix=mix, report=report)



# --------------------------------------------------------------------------- dynamic EQ
def dynamic_eq(x, sr=SR, bands=None, hop=256):
    """Level-dependent peaking cuts.

    Each band: {freq, q, threshold_db, ratio, max_cut_db, attack_ms, release_ms}.
    The band is extracted with a zero-phase-ish peaking/bandpass split; when its
    envelope exceeds the threshold, the band is attenuated (leaving the rest of
    the spectrum untouched).  Returns (y, info).
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        mono = x.mean(axis=1)
    else:
        mono = x
    y = x.copy()
    infos = []
    for band in bands or []:
        freq = float(band.get('freq', 3200.0))
        q = float(band.get('q', 1.0))
        thr = float(band.get('threshold_db', -16.0))
        ratio = float(band.get('ratio', 2.5))
        max_cut = float(band.get('max_cut_db', 3.0))
        # band-pass the reference signal (mono) to measure band energy
        bp_bands = [dict(type='highpass', freq=freq / (1 + 0.5 / q), q=0.707, gain_db=0.0),
                    dict(type='lowpass', freq=freq * (1 + 0.5 / q), q=0.707, gain_db=0.0)]
        ref = _filter_mono(mono, bp_bands, sr, 1 << 18, 16384)
        lvl, hop = _frame_rms_db(ref, sr, hop)
        over = lvl - thr
        target = np.clip(over * (1 - 1.0 / max(1.01, ratio)), 0.0, max_cut)
        red = _smooth_reduction(target, sr, hop, band.get('attack_ms', 6.0), band.get('release_ms', 120.0))
        gain = _to_samples(10 ** (-red / 20.0), hop, len(x)).astype(np.float32)
        # split the band with the same HP/LP pair and attenuate only that part
        if np.ndim(x) == 2:
            band_sig = np.stack([_filter_mono(x[:, c], bp_bands, sr, 1 << 18, 16384) for c in range(2)], axis=1)
            y = y + band_sig * (gain[:, None] - 1.0)
        else:
            band_sig = _filter_mono(x, bp_bands, sr, 1 << 18, 16384)
            y = y + band_sig * (gain - 1.0)
        infos.append(dict(freq=freq, q=q, threshold_db=thr, ratio=ratio, max_cut_db=max_cut,
                          max_gr_db=round(float(red.max()), 2), mean_gr_db=round(float(red.mean()), 2)))
    return y.astype(np.float32), infos


# --------------------------------------------------------------------------- CLI helpers
def _load_stems(folder, score=None):
    folder = Path(folder)
    files = sorted(folder.glob('music.*.wav'),
                   key=lambda f: int(f.name.split('.')[1].split('-')[0]))
    import wave
    stems = []
    for f in files:
        with wave.open(str(f), 'rb') as w:
            data = np.frombuffer(w.readframes(w.getnframes()), '<i2').astype(np.float32) / 32768.0
            stems.append(data.reshape(-1, 2))
    if score is None:
        names = [f.name.split('-', 1)[1][:-4] for f in files]
        score = dict(tracks=[dict(instrument=n) for n in names])
    return score, stems


def report_from_folder(folder, score=None, cfg=None, lead_indices=None):
    score_, stems = _load_stems(folder, score)
    roles = [t.get('role') or 'support' for t in score_.get('tracks', [])]
    names = [t['instrument'] for t in score_.get('tracks', [])]
    masking = detect_masking(stems, SR, roles, names, _lead_indices(score_),
                             tids=trackmod.track_ids(score_))
    return dict(masking=masking, profiles={f'{i+1}-{names[i]}': spectrum_profile(stems[i])
                                           for i in range(len(stems))})


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Automatic mixing utilities')
    sub = p.add_subparsers(dest='cmd')
    a = sub.add_parser('analyze', help='masking/spectral report for a folder of stems')
    a.add_argument('folder', type=Path)
    a.add_argument('--score', type=Path)
    a.add_argument('--out', type=Path)
    m = sub.add_parser('mix', help='render a score with the automatic mixing engine')
    m.add_argument('score', type=Path)
    m.add_argument('out', type=Path)
    m.add_argument('--stems', action='store_true')
    m.add_argument('--report', type=Path)
    ns = p.parse_args()
    if ns.cmd == 'analyze':
        sc = json.loads(ns.score.read_text()) if ns.score else None
        rep = report_from_folder(ns.folder, sc)
        text = json.dumps(rep, indent=2, ensure_ascii=False)
        if ns.out:
            ns.out.write_text(text)
        else:
            print(text)
    elif ns.cmd == 'mix':
        from ensemble import render
        sc = json.loads(ns.score.read_text())
        sc.setdefault('mix', dict(enabled=True))
        if 'acoustics' not in sc and 'room' in sc:
            pass
        rep = ns.report or ns.out.with_suffix('.mix-report.json')
        render(sc, ns.out, ns.stems, mix_report=rep)
        print('wrote', ns.out, 'report', rep)
    else:
        p.print_help()
