---
name: dsh-music-studio
description: Compose original instrumental music from English or Chinese briefs and render editable arrangements, individual stems and recorded orchestral instruments. The modern engine adds tempo maps, dynamic orchestration, stage acoustics, performance realism, automatic mixing and a bounded critic/iteration loop. 自动作曲、真实乐器采样、多轨编曲、动态速度、动态声部、自动混音与自动评价。
---

Run scripts/compose.py with Python 3.12 and NumPy. Resolve the scripts relative to this skill. Use a new output directory. Map the brief to explicit --seconds, --bpm, --moods and --instruments options. Put the lead first. Pick --engine auto for installed libraries or synth for the built-in voices. Use --stems on request. Report the actual engines printed per track. Read README.md for supported patches and dependencies. Don't promise vocals or full SFZ articulation support.

For an existing score preserve the source and render to a new path with scripts/ensemble.py. Keep per-track engine overrides when requested. Check WAV duration and signal before delivery. Return the WAV and score paths. Never upload user audio or samples.

## Modern engine (default for concert mode)

Concert mode (`--concert`, `--refine`, `--critic`) is modern by default. It adds:

- **Tempo map** (`tempo_map`, `holds`): per-section BPM, accel./rit./fermata, one shared timeline for all parts, exact auto duration. Modern compose builds mood-aware section tempos normalised to `duration_s`. Use `tempo.py` helpers (`TempoMap.time`, `time_for_start`, `beat`, `duration`) to inspect or edit; `tempo.sync_sections(score)` re-syncs section `start_s`; `tempo.duration_report(score, actual_s=...)` reports target / tempo-map / WAV durations and pairwise deviations.
- **Dynamic roles** (`role` / `role_map`): `main_lead` (0 dB), `counter_melody` (−4), `harmony` (−6), `rhythm` (−7), `background` (−10), `bass` (−5), `accent` (−4, `mix.accent_db` adjustable). Compose switches the lead between sections and writes `role_map` + `lead_intent` (`unison` / `counterpoint` / `call_response`). **Identity is by unique `track_id` or 1-based track index, never instrument name** (`scripts/tracks.py`); duplicate instruments (two violins/two cellos), unison, counterpoint and lead/counter swaps are distinguished. refine.py detects overlapping lead tracks and reports undeclared **main melody competition** with `track_ids`/`track_index`/`labels`; declare `lead_intent` or `allow_lead_overlap` for intentional overlaps. refine.py writes per-section role switching into `expression` and records `role_automation` / `role_sections` / `role_conflicts`.
- **Performance realism** (`performance`): per-instrument vibrato, portamento on connected legato, `pitch_bend`, wind breath/phrase trim, string bowing, strum, dynamics and family timing/velocity humanisation; GM tracks use tempo-aware `gm_track_timed` with pitch-wheel vibrato/bend.
- **Stage acoustics** (`acoustics`): symphony seating plan with per-instrument pan, depth, distance attenuation, reverb send, pre-delay, early reflections and HF damping; `room` (0–0.5) scales wet/early, `room: 0` is dry.
- **Mixing engine** (`mix`): per-instrument/role EQ, masking-aware cuts derived from actual stems, dynamic EQ, sidechain (role-aware; `source_ids`/`target_ids` can address exact tracks by id or 1-based index; with `role_map` the key follows the active main lead per section; a silent key never ducks), bus compression, master EQ, stereo width, bass mono, limiter, gain staging, and `mix-report.json`; stems carry master curves so `sum(stems) == mix`.
- **Critic (Engine v2.2 / evaluator 2.1+)** (`music_critic.py`): eight weighted heuristic metrics (melody clarity 20 %, harmony 15 %, orchestration 15 %, dynamics 15 %, naturalness 10 %, frequency conflict 10 %, structure 10 %, technical 5 %). Melody clarity uses each section's **actual main lead from `role_map`**, identified by `track_id`/index (dominance checked by index, not name); dynamics and naturalness are **audio-only**; section bounds follow the tempo map (`tempo.sync_sections`); configuration/feature usage is reported as `diagnostics.feature_coverage` with **weight 0** and never enters the total. Three-way duration (target / tempo-map / WAV) is reported in `diagnostics.duration`, `rounds[].duration`, `critic.json` and the report; target-52/actual-48 is flagged and penalised. DC offset is `max(|L mean|, |R mean|)` with `dc_left`/`dc_right`. Issues → audio-affecting parameter changes (incl. section-local expression balance by track id, role-aware sidechain by ids/index) → re-render → keep best; **max 4 rounds**. Never rewrites notes or role declarations. Every run records an `anti_gaming` shadow check and `engine_version: "2.2"`.

Typical commands:

```sh
# modern concert + refine (two-pass, role automation, mix report)
python3 scripts/compose.py "dark to hopeful to epic" overture --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --refine

# critic loop, max 4 rounds
python3 scripts/music_critic.py "dark to hopeful to epic" overture-critic --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --rounds 4

# critique an existing score (old scores are upgraded for the critique copy; source is untouched)
python3 scripts/music_critic.py old/score.json new/critique --rounds 4
```

- `--classic` on compose.py keeps the legacy concert composer for A/B comparison; non-concert compose is unchanged.
- Legacy scores (no `tempo_map` / `performance` / `acoustics` / `mix` / `modern` keys, old roles) use the original renderer and refine behaviour; WAV output is byte-identical. Do not add modern keys to an old score unless the user wants the new engine.
- `refine.py` on modern scores balances gains against the role table (base-role segments for role-switching tracks) and checks tempo-aware sections; review extras are `role_conflicts`, `role_automation`, `role_sections`, `tempo`, `mix`.
- `acoustics.py` prints a stage report; `mixing.py analyze <stems-folder>` prints spectral/masking diagnostics; `mixing.py mix score.json out.wav --stems` mixes stems externally.
- Run `python3 -m unittest discover -s scripts/tests` (86 engine tests; sample-dependent tests skip unless `DSH_TEST_LIBRARIES=1`).
- Read `V22_REPORT.md` for Engine v2.2 (track_id/index identity, target-52/actual-48 duration regression, per-channel DC) and `EVALUATOR_FIX_REPORT.md` for v2.1 (old 86.59 re-evaluates to 81.77; new critic 83.23). `UPGRADE_REPORT.md` covers the v2 engine and legacy compatibility.

For orchestral requests prefer compose.py --engine auto --refine with installed libraries; for the highest technical polish use `--critic` (or `music_critic.py`) and report its rounds. Read review.json / critic-report.md, disclose inferred roles and check unresolved range or overlap warnings. Report measured results separately from aesthetic judgment. Legato uses envelope overlap. See README.md for exact controls, score keys and the upgrade report.

**Critic honesty:** the critic scores are heuristic technical indicators (spectral/energy/event statistics), not human aesthetic judgement. State that when reporting them. It only adjusts audio-affecting performance/mix/balance/expression/tempo parameters; structural or harmonic problems are reported, not rewritten. Do not present configuration coverage (`feature_coverage`) as quality — it is a non-scored diagnostic. Next planned step (not implemented): a composer reviewer that can edit original notes (P2); until then report note-level issues without rewriting them.
