"""Tempo maps: beat <-> second conversion with steps, ramps and holds.

The score format keeps a scalar ``bpm`` for backwards compatibility.  A score
may additionally carry a ``tempo_map`` list of points::

    {"beat": 0,  "bpm": 96}
    {"beat": 8,  "bpm": 120, "curve": "linear"}   # accel. from beat 0 to 8
    {"beat": 16, "bpm": 72,  "curve": "step", "hold_s": 1.2}
    {"beat": 24, "bpm": 72,  "curve": "step"}

* ``curve`` describes how the tempo travels from the previous point to this
  point: ``step`` (keep previous tempo, then jump), ``linear`` or ``ease``
  (smoothstep).  The curve of the first point is ignored.
* ``hold_s`` inserts a pause/fermata at the point (after the beat is reached,
  before the next beat begins).  Notes ending on the point stop before the
  hold; notes starting on the point begin after it.  Top-level ``holds`` is an
  optional list of ``{"beat": b, "seconds": s}`` shortcuts.
* Beats are the single timeline shared by all tracks; seconds are derived.
  ``time(beat)`` returns the arrival time of a beat (before a hold at that
  beat); ``time_for_start(beat)`` returns the departure time (after the hold),
  which is what note-ons and section starts use.

Free tempo is expressed by adding more points / different curves; no hidden
randomness is involved, so every render is reproducible from the score.
"""
from bisect import bisect_right
import math

import numpy as np

CURVES = ("step", "linear", "ease")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)  # fixed quadrature for ease


def _ease(u):
    return u * u * (3.0 - 2.0 * u)


def _integral(a, c, curve, u):
    """Integral of db / bpm over [0, u] of a segment of relative length u.

    ``a`` is the starting BPM, ``c`` the BPM at the end of the segment and the
    segment length L is factored out (multiply the result by L).
    """
    if u <= 0:
        return 0.0
    if curve == "step" or abs(c - a) < 1e-12:
        return u / a
    if curve == "linear":
        return math.log((a + (c - a) * u) / a) / (c - a)
    # ease: fixed Gauss-Legendre quadrature of 1 / (a + (c-a)*smoothstep(v))
    xs = 0.5 * u * (_GL_X + 1.0)
    ws = 0.5 * u * _GL_W
    bpms = a + (c - a) * (xs * xs * (3.0 - 2.0 * xs))
    return float(np.sum(ws / bpms))


def _inverse(a, c, curve, value):
    """Find u in [0,1] such that _integral(a,c,curve,u) == value (value >= 0)."""
    if value <= 0:
        return 0.0
    if curve == "step" or abs(c - a) < 1e-12:
        return value * a
    if curve == "linear":
        return (math.exp(value * (c - a)) - 1.0) * a / (c - a)
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _integral(a, c, curve, mid) < value:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TempoMap:
    """Piecewise tempo curve on the shared beat timeline."""

    def __init__(self, points, base_bpm=None):
        if not points:
            raise ValueError("TempoMap needs at least one point")
        pts = []
        for p in points:
            if isinstance(p, dict):
                beat = float(p["beat"])
                bpm = float(p["bpm"])
                curve = p.get("curve", "step")
                hold = float(p.get("hold_s", 0.0))
            else:
                beat, bpm = float(p[0]), float(p[1])
                curve = p[2] if len(p) > 2 else "step"
                hold = float(p[3]) if len(p) > 3 else 0.0
            if not math.isfinite(beat) or beat < 0:
                raise ValueError("Tempo points need a finite beat >= 0")
            if curve not in CURVES:
                raise ValueError(f"Unknown tempo curve {curve!r}; use {CURVES}")
            if not 30.0 <= bpm <= 300.0:
                raise ValueError("Tempo BPM must be 30..300")
            if not math.isfinite(hold) or hold < 0 or hold > 30:
                raise ValueError("hold_s must be 0..30 seconds")
            pts.append({"beat": beat, "bpm": bpm, "curve": curve, "hold_s": hold})
        pts.sort(key=lambda p: p["beat"])
        if abs(pts[0]["beat"]) > 1e-9:
            pts.insert(0, {"beat": 0.0, "bpm": float(base_bpm or pts[0]["bpm"]),
                           "curve": "step", "hold_s": 0.0})
        for a, b in zip(pts, pts[1:]):
            if b["beat"] <= a["beat"] + 1e-9:
                raise ValueError("Tempo map beats must be strictly increasing")
        self.points = pts
        self.base_bpm = float(base_bpm if base_bpm else pts[0]["bpm"])
        self.beats = np.array([p["beat"] for p in pts], dtype=float)
        self.bpms = np.array([p["bpm"] for p in pts], dtype=float)
        self.holds = np.array([p["hold_s"] for p in pts], dtype=float)
        self.curves = [p["curve"] for p in pts]
        # arrival and departure times at each point
        self.times = np.zeros(len(pts), dtype=float)
        self.depart = np.zeros(len(pts), dtype=float)
        t = 0.0
        for i in range(len(pts)):
            self.times[i] = t
            self.depart[i] = t + self.holds[i]
            if i + 1 < len(pts):
                L = self.beats[i + 1] - self.beats[i]
                t = self.depart[i] + 60.0 * L * _integral(self.bpms[i], self.bpms[i + 1],
                                                           self.curves[i + 1], 1.0)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_score(cls, score):
        """Build from a score dict.  Legacy scores only carry a scalar bpm."""
        bpm = score.get("bpm")
        tmap = score.get("tempo_map")
        holds = score.get("holds") or []
        if tmap:
            if not isinstance(tmap, (list, tuple)) or not tmap:
                raise ValueError("tempo_map must be a non-empty list")
            tm = cls(tmap, base_bpm=bpm)
            if holds:
                extra = []
                for h in holds:
                    beat = float(h["beat"])
                    sec = float(h["seconds"] if "seconds" in h else h["hold_s"])
                    if sec < 0 or not math.isfinite(sec):
                        raise ValueError("hold seconds must be >= 0")
                    match = [p for p in tm.points if abs(p["beat"] - beat) < 1e-9]
                    if match:
                        match[0]["hold_s"] += sec
                    else:
                        extra.append({"beat": beat, "bpm": tm.bpm_at(beat),
                                      "curve": "step", "hold_s": sec})
                if extra:
                    tm = cls(tm.points + extra, base_bpm=tm.base_bpm)
            return tm
        if bpm is None:
            raise ValueError("Score needs bpm or tempo_map")
        return cls([{"beat": 0, "bpm": float(bpm)}], base_bpm=float(bpm))

    @classmethod
    def constant(cls, bpm):
        return cls([{"beat": 0, "bpm": float(bpm)}], base_bpm=float(bpm))

    # -- queries ----------------------------------------------------------
    @property
    def is_constant(self):
        return len(self.points) == 1 and self.holds[0] == 0

    def _locate(self, beat):
        return int(bisect_right(self.beats, beat + 1e-12) - 1)

    def bpm_at(self, beat):
        """Instantaneous BPM at a beat (linear/ease interpolation inside ramps)."""
        if beat <= self.beats[0]:
            return float(self.bpms[0])
        j = self._locate(beat)
        if j >= len(self.beats) - 1:
            return float(self.bpms[-1])
        a, c = self.bpms[j], self.bpms[j + 1]
        curve = self.curves[j + 1]
        u = (beat - self.beats[j]) / (self.beats[j + 1] - self.beats[j])
        if curve == "step":
            return float(a)
        if curve == "linear":
            return float(a + (c - a) * u)
        return float(a + (c - a) * _ease(u))

    def time(self, beat):
        """Arrival time (seconds) of a beat: before a hold at that point."""
        beat = float(beat)
        if beat <= self.beats[0]:
            return float(beat * 60.0 / self.bpms[0])
        j = self._locate(beat)
        if j >= len(self.beats) - 1:
            return float(self.depart[-1] + (beat - self.beats[-1]) * 60.0 / self.bpms[-1])
        if abs(beat - self.beats[j]) < 1e-12:
            return float(self.times[j])
        L = self.beats[j + 1] - self.beats[j]
        u = (beat - self.beats[j]) / L
        return float(self.depart[j] + 60.0 * L * _integral(self.bpms[j], self.bpms[j + 1],
                                                            self.curves[j + 1], u))

    def time_for_start(self, beat):
        """Departure time (seconds) for a note/section starting at ``beat``."""
        beat = float(beat)
        j = self._locate(beat)
        if 0 <= j < len(self.beats) and abs(beat - self.beats[j]) < 1e-12:
            return float(self.depart[j])
        return self.time(beat)

    def beat(self, time):
        """Inverse of ``time``; during a hold the beat stays at the hold point."""
        time = float(time)
        if time <= 0:
            return float(time * self.bpms[0] / 60.0)
        if time >= self.depart[-1]:
            return float(self.beats[-1] + (time - self.depart[-1]) * self.bpms[-1] / 60.0)
        j = int(bisect_right(self.times, time + 1e-12) - 1)
        if time < self.depart[j]:
            return float(self.beats[j])
        if j >= len(self.beats) - 1:
            return float(self.beats[-1] + (time - self.depart[-1]) * self.bpms[-1] / 60.0)
        a, c = self.bpms[j], self.bpms[j + 1]
        curve = self.curves[j + 1]
        L = self.beats[j + 1] - self.beats[j]
        want = (time - self.depart[j]) / (60.0 * L)
        u = _inverse(float(a), float(c), curve, want)
        u = min(1.0, max(0.0, u))
        return float(self.beats[j] + L * u)

    def span(self, start, length):
        """(start_seconds, end_seconds, duration_seconds) for a beat span."""
        t0 = self.time_for_start(start)
        t1 = self.time(start + length)
        return t0, t1, max(0.0, t1 - t0)

    def duration(self, end_beat):
        """Total timeline length in seconds: arrival at end + trailing hold."""
        end_beat = float(end_beat)
        total = self.time(end_beat)
        j = self._locate(end_beat)
        if 0 <= j < len(self.beats) and abs(end_beat - self.beats[j]) < 1e-12:
            total = self.depart[j]
        return float(total)

    def sections(self, sections):
        """Convert section start_beat to start_s (legacy start_s is preserved)."""
        out = []
        for s in sections or []:
            item = dict(s)
            if "start_s" not in item:
                if "start_beat" not in item:
                    raise ValueError("Section needs start_s or start_beat")
                item["start_s"] = round(self.time_for_start(item["start_beat"]), 4)
            out.append(item)
        return out

    def to_points(self):
        return [dict(p) for p in self.points]

    def summary(self):
        return {
            "points": len(self.points),
            "constant": bool(self.is_constant),
            "tempo_range_bpm": [round(float(self.bpms.min()), 2), round(float(self.bpms.max()), 2)],
            "holds_s": [round(float(h), 3) for h in self.holds if h > 0],
            "end_beat": round(float(self.beats[-1]), 3),
            "end_s": round(float(self.duration(self.beats[-1])), 3),
        }


def from_score(score):
    return TempoMap.from_score(score)



def sync_sections(score, round_to=4):
    """Recompute ``start_s`` for every section from its ``start_beat``.

    Any edit to ``tempo_map``/``holds`` changes when beats occur in seconds;
    section metadata must follow.  Sections without ``start_beat`` are left as
    they are.  Returns the updated list and writes it back into ``score``.
    """
    secs = score.get('sections') or []
    if not secs or not any('start_beat' in s for s in secs):
        return secs
    tm = TempoMap.from_score(score)
    out = []
    for s in secs:
        item = dict(s)
        if 'start_beat' in item and item['start_beat'] is not None:
            item['start_s'] = round(tm.time_for_start(float(item['start_beat'])), round_to)
        out.append(item)
    score['sections'] = out
    return out


def duration_report(score, actual_s=None, tm=None, end_beat=None, tolerance_s=0.02):
    """Three-way duration check: user target, tempo-map length, actual WAV length.

    * ``target_s``  — ``score['duration_s']`` (user's requested target; None if absent)
    * ``tempo_s``   — ``TempoMap.duration(end_beat)`` (musical length from the tempo map)
    * ``actual_s``  — measured WAV duration in seconds (None if not measured)

    All pairwise deviations are reported in milliseconds.  ``ok`` is True when
    the actual audio matches the target (target present) or the natural length
    ``tempo_s + 0.2 s`` tail (target absent).  A target-52/actual-48 mismatch is
    therefore reported explicitly instead of passing silently.
    """
    tm = tm or TempoMap.from_score(score)
    end = score_end_beat(score) if end_beat is None else float(end_beat)
    tempo_s = float(tm.duration(end))
    raw_target = score.get('duration_s')
    target_s = float(raw_target) if raw_target is not None else None
    actual = float(actual_s) if actual_s is not None else None
    expected = target_s if target_s is not None else tempo_s + 0.2
    dev = {}
    if target_s is not None:
        dev['target_minus_tempo_ms'] = round((target_s - tempo_s) * 1000.0, 2)
    if actual is not None:
        dev['tempo_minus_actual_ms'] = round((tempo_s - actual) * 1000.0, 2)
        dev['actual_minus_expected_ms'] = round((actual - expected) * 1000.0, 2)
        if target_s is not None:
            dev['target_minus_actual_ms'] = round((target_s - actual) * 1000.0, 2)
    checks = dict(
        target_present=target_s is not None,
        actual_present=actual is not None,
        target_matches_actual=(abs(actual - target_s) <= tolerance_s) if (target_s is not None and actual is not None) else None,
        target_matches_tempo=(abs(target_s - tempo_s) <= tolerance_s) if target_s is not None else None,
        tempo_matches_actual=(abs(tempo_s - actual) <= tolerance_s) if actual is not None else None,
    )
    ok = None
    if actual is not None:
        ok = bool(abs(actual - expected) <= max(tolerance_s, 0.05))
    issues = []
    if target_s is not None and actual is not None and abs(target_s - actual) > tolerance_s:
        issues.append(f'target duration {target_s:.3f}s != actual WAV {actual:.3f}s '
                      f'(target-actual {(target_s - actual) * 1000.0:+.0f} ms)')
    if target_s is not None and abs(target_s - tempo_s) > tolerance_s:
        issues.append(f'target duration {target_s:.3f}s != tempo-map duration {tempo_s:.3f}s '
                      f'(target-tempo {(target_s - tempo_s) * 1000.0:+.0f} ms)')
    if actual is not None and target_s is None and abs(actual - (tempo_s + 0.2)) > 0.05:
        issues.append(f'actual WAV {actual:.3f}s != tempo-map {tempo_s:.3f}s + 0.2s tail')
    return dict(target_s=(round(target_s, 4) if target_s is not None else None),
                tempo_s=round(tempo_s, 4), actual_s=(round(actual, 4) if actual is not None else None),
                expected_actual_s=round(float(expected), 4),
                end_beat=round(end, 3), tolerance_s=tolerance_s,
                deviations_ms=dev, checks=checks, ok=ok, issues=issues)

def score_end_beat(score):
    end = 0.0
    for tr in score.get("tracks", []):
        for e in tr.get("events", []):
            end = max(end, float(e[0]) + float(e[1]))
    return end
