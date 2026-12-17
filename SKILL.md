---
name: dsh-music-studio
description: Compose original instrumental music from English or Chinese briefs and render editable arrangements, individual stems and recorded orchestral instruments. 自动作曲、真实乐器采样、多轨编曲。
---

Run scripts/compose.py with Python 3.12 and NumPy. Resolve the scripts relative to this skill. Use a new output directory. Map the brief to explicit --seconds, --bpm, --moods and --instruments options. Put the lead first. Pick --engine auto for installed libraries or synth for the built-in voices. Use --stems on request. Report the actual engines printed per track. Read README.md for supported patches and dependencies. Don't promise vocals or full SFZ articulation support.

For an existing score preserve the source and render to a new path with scripts/ensemble.py. Keep per-track engine overrides when requested. Check WAV duration and signal before delivery. Return the WAV and score paths. Never upload user audio or samples.

For orchestral requests prefer compose.py --engine auto --refine with installed libraries. For existing scores use refine.py source.json NEW_DIRECTORY. Assign track roles and articulation windows before rendering. Read review.json, disclose inferred roles and check unresolved range or overlap warnings. Report measured results separately from aesthetic judgment. Legato uses envelope overlap. See README.md for exact controls.
