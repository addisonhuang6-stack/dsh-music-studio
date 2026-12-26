"""Stable track identity for multi-voice arrangements.

A track is identified by its unique ``track_id`` (legacy alias ``id``) when
present, otherwise by its 1-based position (``track-1``, ``track-2`` ...).
Instrument names are display labels only: two violins, two cellos or a unison
section are different tracks and must never be identified by instrument name.

Use :func:`track_ids` / :func:`ensure_track_ids` for decisions and
:func:`resolve_refs` for configuration references (``track_ids`` or 1-based
track numbers).  Name fallback exists only for legacy sidechain configs and is
disabled wherever an explicit id/index is available.
"""
from copy import deepcopy


def track_id(track, index):
    """Best single-track id (does not disambiguate duplicates; use track_ids(score))."""
    raw = track.get('track_id')
    if raw is None:
        raw = track.get('id')
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    return f'track-{index + 1}'


def track_ids(score):
    """Canonical unique track ids in track order.

    Explicit ids are kept when unique.  Duplicate/blank ids fall back to
    ``track-<1-based index>`` so every track is always addressable.
    """
    tracks = score.get('tracks', [])
    raw = [track_id(t, i) for i, t in enumerate(tracks)]
    counts = {}
    for tid in raw:
        counts[tid] = counts.get(tid, 0) + 1
    out, used = [], set()
    for i, tid in enumerate(raw):
        cand = tid
        if counts[tid] > 1:
            # duplicate explicit id: disambiguate by position (stable)
            cand = f'{tid}-{i + 1}'
        while cand in used:
            cand = f'{cand}-{i + 1}'
        used.add(cand)
        out.append(cand)
    return out


def ensure_track_ids(score):
    """Write unique ``track_id`` values into a modern score in place; returns ids."""
    ids = track_ids(score)
    for t, tid in zip(score.get('tracks', []), ids):
        t['track_id'] = tid
    return ids


def labels(score):
    """Human-readable unique labels, e.g. ``violin[track-1]``."""
    ids = track_ids(score)
    return [f"{t.get('instrument', '?')}[{tid}]" for t, tid in zip(score.get('tracks', []), ids)]


def resolve_refs(score, refs, allow_names=False):
    """Resolve track references to 0-based indices.

    Accepted references (in priority order per item):
    * a matching ``track_id`` string (e.g. ``track-2`` or a custom id);
    * an integer 1-based track index (matching ``track_index`` in reports);
    * a numeric string understood as a 1-based index if it is not an id;
    * with ``allow_names=True`` only: a *unique* instrument name (legacy configs).

    Unknown or ambiguous references are ignored (returns resolved indices).
    """
    if refs is None:
        return []
    if isinstance(refs, (str, int)) and not isinstance(refs, bool):
        refs = [refs]
    ids = track_ids(score)
    names = [t.get('instrument', '?') for t in score.get('tracks', [])]
    out = []
    for ref in refs:
        if isinstance(ref, bool) or ref is None:
            continue
        idx = None
        if isinstance(ref, int):
            if 1 <= ref <= len(ids):
                idx = ref - 1
        else:
            s = str(ref).strip()
            if s in ids:
                idx = ids.index(s)
            elif s.startswith('track-') and s[6:].isdigit():
                n = int(s[6:])
                if 1 <= n <= len(ids):
                    idx = n - 1
            elif s.isdigit():
                n = int(s)
                if 1 <= n <= len(ids):
                    idx = n - 1
            elif allow_names and s in names and names.count(s) == 1:
                idx = names.index(s)
        if idx is not None and idx not in out:
            out.append(idx)
    return out


def track_report(score):
    """Compact identity table for reports."""
    ids = track_ids(score)
    return [dict(track_index=i + 1, track_id=tid, instrument=t.get('instrument'),
                 role=t.get('role'), has_role_map=bool(t.get('role_map')))
            for i, (t, tid) in enumerate(zip(score.get('tracks', []), ids))]


if __name__ == '__main__':
    import json
    import sys
    score = json.loads(open(sys.argv[1]).read()) if len(sys.argv) > 1 else {'tracks': []}
    print(json.dumps(track_report(score), indent=2, ensure_ascii=False))
