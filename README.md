# DSH Music Studio

Generate original 4/4 instrumental scores from short English or Chinese briefs.
Render stereo WAV and aligned stems locally. A seed reproduces the score.
The generator uses rules, motifs and chord progressions. It does not synthesize lyrics.

The engine was upgraded (v2) with a **tempo map**, **dynamic orchestration**,
**symphony-stage acoustics**, **per-instrument performance realism**, a
**spectral mixing engine**, and an **automatic critic/iteration loop** (max 4
rounds). Legacy scores still render byte-identically through the original code
path.

**Evaluator v2.1 (2026-12-26)** fixes three issues found in independent
verification: naturalness/dynamics are now **audio-only** (configuration flags
cannot move the score; feature coverage is reported separately with weight 0),
melody clarity is evaluated against each section's **actual main lead from
`role_map`**, and section start times are **re-synced from the tempo map** after
every tempo edit. It also adds role-aware sidechain, anti-gaming checks and
multi-style/length validation. Old critic output reported 86.59; re-evaluated
under v2.1 it is 81.77, and the new critic v2.1 output is 83.23. See
[`EVALUATOR_FIX_REPORT.md`](EVALUATOR_FIX_REPORT.md).

**Engine v2.2 (2026-12-26)** fixes three issues reproduced independently:
1. **Lead/role identity by unique `track_id` or 1-based track index — never
   instrument name** (two violins / two cellos, unison, counterpoint,
   lead/counter swap, dominance checks, sidechain keys/targets, critic actions,
   reports, bar signatures). New `scripts/tracks.py` provides canonical ids,
   `ensure_track_ids`, `resolve_refs` and `labels`; modern compose/refine/critic
   write `track_id`. Legacy name-based sidechain configs still resolve when the
   name is unique.
2. **Three-way duration verification**: every render/review/evaluation now
   reports the **user target** (`duration_s`), the **tempo-map length** and the
   **actual WAV length**, with pairwise deviations in ms. A target-52 s /
   actual-48 s mismatch is explicitly flagged (and penalised in technical), and
   the renderer/refine refuse mismatches with all three values in the error.
   `tempo.duration_report` is the shared helper.
3. **DC offset = max(|L mean|, |R mean|)** with independent `dc_left` /
   `dc_right`; positive, negative, single-channel and opposite-polarity offsets
   are all detected (the old signed max missed cases like L=+0.0015, R=−0.004).
See [`V22_REPORT.md`](V22_REPORT.md) for tests, duplicate-voice demo (two
violins + two cellos), duration/DC regressions and re-verification of the
original demo; historical v2.0/v2.1 demos are preserved.

**P2 Composition Critic (2026-12-26)** adds `scripts/composition_critic.py`, a
**controlled note-level** reviewer for original scores. Where the audio critic
only changes performance/mix parameters, P2 analyses melody, harmony, thematic
development, narrative arc and score craft, then applies bounded **note edits**
(pitch/duration/velocity, a few passing tones, cadence roots, accents/octave
doublings) under guardrails: source untouched, only note events changed, edit
budget, range/overlap/duration/audit checks, note diff + before/after reasons,
greedy A/B by composition score, audio guard, and `--plan-only`. On the original
48 s piece composition score rises 70.22 → 86.02 (+15.80, 94 edits; audio
reference 75.36 → 77.06); the two-violin/two-cello piece rises 70.62 → 80.44
(+9.82) with track identity preserved. See
[`P2_COMPOSITION_CRITIC_REPORT.md`](P2_COMPOSITION_CRITIC_REPORT.md).

**Engine v2.3 (2026-12-26)** fixes three guardrail problems found in independent
review of P2 and adds the unified director: (a) audio guard now enforces **both
a per-round drop limit and a cumulative drop limit vs the original**, rejects
and rolls back the whole round, and only ever delivers an audio-verified version
(original fallback otherwise); (b) an audio-evaluation failure now rejects the
round and keeps the last verified version (baseline failure → no edits,
`ok=false`); (c) edit budget is strictly `floor(fraction * events)` — `0` means
zero edits, invalid fractions raise `ValueError`. It also adds **user locks**
(`--lock-melody`, `--lock-chords`, `--lock-sections`, `--lock-instruments`) and
`scripts/music_director.py`: multi-candidate originals (brief seeds or P2
budgets) → note-level review → sampled render → music-critic optimisation →
composite scoring (composition 40 %, audio 35 %, brief compliance 15 %, intent
preservation 10 %) with independent hard constraints; originals are permanent
candidates, ineligible candidates can never be delivered, and if nothing is
eligible no `best/` is produced. Validated on real samples across 48 s
orchestral, 24 s chamber, 36 s orchestral and a locked run; see
[`V23_REPORT.md`](V23_REPORT.md).

## Quick start

Use Python 3.12 with NumPy. The built-in synth needs no samples.

```sh
python3 -m pip install -r requirements.txt
python3 scripts/compose.py "24 seconds sad to hopeful piano flute strings" first-light --seed 42 --bpm 80 --stems
python3 scripts/ensemble.py first-light/score.json alternate.wav
python3 -m unittest discover -s scripts/tests
```

For DSH, put this folder under ~/.dsh/skills/dsh-music-studio.
Use a new directory for each composition. Options override keyword detection.
Duration 1–600 seconds, tempo 30–300 BPM. Moods are calm, sad, hopeful, happy,
dark, epic and dance. Mood changes occur at bar boundaries. See --help for names.

Modern engine quick tour:

```sh
# dynamic orchestration + per-section tempo + stage + auto mix (modern concert is the default)
python3 scripts/compose.py "dark to hopeful to epic" overture --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --stems

# two-pass tempo-aware refine with per-section role automation and mix report
python3 scripts/compose.py "dark to hopeful to epic" edition --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --refine

# bounded automatic critic loop (render -> analyse -> adjust -> re-render, max 4 rounds)
python3 scripts/music_critic.py "dark to hopeful to epic" critique --seconds 48 --engine auto \
  --instruments violin flute oboe horn viola cello contrabass harp timpani --rounds 4
```

`--classic` keeps the pre-upgrade concert composer for A/B comparison.
Non-concert compose calls are unchanged.

## Optional sample libraries

Set DSH_SAMPLES or use ~/.dsh/music-library/samples. Keep these assets outside Git.
Run `python3 scripts/sampler.py` to check FluidSynth and count readable sample regions per patch.

* **gm** — Install [FluidSynth](https://www.fluidsynth.org/) on PATH (macOS Homebrew formula fluid-synth). Put [GeneralUser-GS.sf2](https://github.com/mrbumpy409/GeneralUser-GS) directly inside the samples folder. See the [bank license](https://github.com/mrbumpy409/GeneralUser-GS/blob/main/documentation/LICENSE.txt). The engine uses bank 0 and a percussion channel. Set a track's program field to a zero-based GM program, 0–127.
* **vsco** — Extract the [VSCO 2 CE SFZ branch](https://github.com/sgossner/VSCO-2-CE/tree/SFZ) into VSCO/ so that FHornSus.sfz is directly inside it. Supported patches are horn, violin, cello, flute and timpani. Recordings by Sam Gossner and Simon Dalzell, sample cutting by Elan Hickler, CC0.
* **vpo** — Extract [Virtual Playing Orchestra](https://virtualplaying.com/virtual-playing-orchestra/) Wave Files 3.2 and Standard Orchestra 3.3 into the same Virtual-Playing-Orchestra3/ directory. See the publisher's licensing section and individual SFZ credits. Supports selected sustain patches, harp and timpani hits.

```sh
python3 scripts/compose.py "希望" orchestra --seconds 20 --instruments violin harp cello horn timpani --engine auto --stems
DSH_TEST_LIBRARIES=1 python3 -m unittest discover -s scripts/tests
```

**auto** tries VPO, VSCO, then GM per instrument. Explicit track engine values
override the score default. Missing requested banks raise an error. Synth scores
use piano, guitar, bass, flute, strings, organ, bell, kick, snare and hat.
Existing scores keep their original rendering path unless modern keys are present.

## Concert mode

```sh
python3 scripts/compose.py "dark to hopeful" overture --seconds 60 --bpm 80 --seed 42 --engine auto --refine
python3 scripts/refine.py first-light/score.json new-edition
python3 scripts/ensemble.py new-edition/score.json replay.wav --stems
```

Use `--concert` on compose.py for a single render with theme development, register
adjustments and orchestral defaults. Long pieces can invert a motif, fragment it
and return to it. Use `--refine` for two passes with an editable score, stems and
review.json. For an existing score, refine.py preserves the original file and
writes to a new directory. It repairs overlapping single-note retriggers and
flags range issues. Its first pass measures the repaired arrangement, then
adjusts gains (within ±3 dB per track) based on tempo-aware active-window RMS and
role. The final pass checks duration, silence and clipping. These signal
measurements cannot judge musical quality.

## Modern engine (v2)

Modern features are opt-in via score keys (`tempo_map`, `holds`, `performance`,
`acoustics`, `mix`, `modern`) or via compose.py concert mode (on by default).
Scores without these keys use the original renderer unchanged.

### 1. Dynamic tempo map — `scripts/tempo.py`

A score can carry `tempo_map`: a list of `{beat, bpm, curve, hold_s}` points
(`curve`: `step`, `linear`, `ease`; `hold_s` adds a fermata/pause in seconds at
that beat), plus an optional top-level `holds: [{beat, seconds}]`. Every part
shares one timeline; note, beat, expression and section positions are mapped
through the same map; the actual duration is computed automatically and
`sections` given as `start_beat` gain derived `start_s`.

```json
{"bpm": 102,
 "tempo_map": [{"beat": 0, "bpm": 76.3, "curve": "step"},
               {"beat": 28, "bpm": 95.0, "curve": "ease"},
               {"beat": 56, "bpm": 126.7, "curve": "ease", "hold_s": 0.18},
               {"beat": 81.6, "bpm": 109.0, "curve": "ease"}],
 "holds": [{"beat": 56, "seconds": 0.18}]}
```

`TempoMap.time(beat)` is the arrival time; `time_for_start(beat)` includes any
hold at that beat (notes on the beat start after the fermata); `beat(time)` is
the inverse; `duration(end_beat)` gives the exact end time; constant maps reduce
to legacy timing. `tempo.sync_sections(score)` recomputes every section's
`start_s` from `start_beat` after a tempo edit; `tempo.duration_report(score,
actual_s=...)` returns target/tempo-map/WAV durations and pairwise deviations
(the evaluator reports it in `diagnostics.duration`, and flags target-52 /
actual-48-style mismatches). The evaluator always derives section bounds from
the tempo map and reports stale recorded times. Modern
compose builds section-aware maps from mood tempos (accel./rit./fermata)
normalised to the requested `duration_s` (exact to a few ms). Modern
performance/GM renderers and refine use the same map.

### 2. Dynamic orchestration & roles — `compose.py`, `refine.py`

Initial role levels relative to `main_lead`:

| role | level | typical use |
|---|---|---|
| `main_lead` | 0 dB | main melody (lead instrument can change per section) |
| `counter_melody` | −4 dB | counter-melody / answering line |
| `harmony` | −6 dB | inner lines, chord pads |
| `rhythm` | −7 dB | arpeggios, comping, drums |
| `background` | −10 dB | sustained beds |
| `bass` | −5 dB | bass / contrabass / tuba |
| `accent` | −4 dB (adjustable with `mix.accent_db`) | timpani, bells, hits |

Tracks may declare `role` and/or `role_map: [{start_beat, end_beat, role}]`.
Modern compose switches leads between sections, writes `role_map` segments and
declares intentional overlaps with `lead_intent` (`unison`, `counterpoint`,
`call_response`, `allowed`); `allow_lead_overlap: true` also accepts overlaps.
**Identity is by unique `track_id` (or 1-based track index), never by instrument
name**: multiple tracks may share an instrument (`violin` ×2, `cello` ×2);
hand-written duplicate-instrument scores render/evaluate/refine correctly, and
unison/counterpoint/lead-swap are distinguished by `track_id`/`track_index`.
`refine.py` detects overlapping `main_lead`/`lead` tracks, classifies them from
the notes (same pitches → unison, interleaved onsets → call-response, different
pitches together → counterpoint) and reports undeclared overlaps as **main
melody competition** warnings; entries include `track_ids`, `track_index` and
`labels`. It balances gains against the role table (using base-role section
levels for role-switching tracks) and writes the per-section role differences
into each track's `expression` curve, so switching is audible in any renderer.
The review records `role_automation`, `role_sections`, `role_conflicts`,
`tempo`, `duration` and `mix`.

Legacy roles (`lead`, `support`, `pulse`, `bass`, `accent`) and their old
offsets are still supported; scores using only those keep original refine
behaviour and review format.

### 3. Performance realism — `scripts/performance.py`, `sampler.py`

`performance` on the score and/or track enables per-instrument realism:
vibrato (cents/Hz per instrument, delayed onset), portamento on connected
legato, track `pitch_bend` points `[[beat, semitones], ...]`, breath control and
phrase-end trimming for winds, dynamic expression arcs, bowing envelope for
strings, strum offsets for guitar/harp/piano, strum-like chord spread, and
family-specific timing/velocity humanisation (downbeats are never rushed early).
GM tracks get tempo-aware scheduling, vibrato via pitch-wheel streams and pitch
bends through `gm_track_timed`. Legacy scalar calls and scores without
`performance` use the original code and timing.

### 4. Symphony acoustics — `scripts/acoustics.py`

`acoustics: {stage, wet, early, hall_s, distance_atten_db, predelay_ms,
hf_damping, ...}` places every instrument on a stage plan: timpani/percussion
back, horns/trumpets/trombones/tuba behind woodwinds and harp, first violins
left, cellos right, second violins/violas inner, conductor and audience front.
Each instrument gets its own pan, depth, distance attenuation, reverb send,
pre-delay, early-reflection pattern and HF damping (distance darkens the sound).
`room` (0–0.5) still scales wet/early globally; `room: 0` is dry. Deterministic
procedural hall impulse response — no external IR files.

### 5. Mixing engine — `scripts/mixing.py`

`mix` config controls a real spectral/ dynamics chain, not one global EQ:
per-instrument/role high-pass and tone shaping, masking-aware cuts derived from
the **actual stems** (lead vs accompaniment bands), optional dynamic EQ,
sidechain compression (kick → bass/beds, or lead → beds; auto or explicit;
**role-aware**: with `role_map`, the sidechain key follows the active main lead
per section, and a silent key never ducks; targets/sources can be given as
`source_ids` / `target_ids` (track ids or 1-based indices), never requiring
unique instrument names), bus compression, master EQ, stereo width, bass
mono-ing, and a look-ahead limiter; plus pre-master gain staging. `mixing.py analyze` / `mix` CLI can
inspect any stem folder. `render(..., mix_report=path)` writes a full report:
EQ plans, compressor/limiter curves, masking before/after, sidechain jobs,
master settings and gain staging. Stems are processed and carry the master
curves, so `sum(stems) == mix` (within PCM rounding).

### 6. Automatic critic & iteration — `scripts/music_critic.py`

`music_critic.py` measures eight weighted heuristic dimensions: melody clarity
20 %, harmony 15 %, orchestration balance 15 %, dynamics 15 %, timbre/performance
naturalness 10 %, frequency conflict 10 %, structure & repetition 10 %,
technical quality 5 %. **Evaluator v2.1** semantics:

- **Melody clarity 20 %**: evaluated against each section's **actual main lead**
  from `role_map` (counter-melodies count as accompaniment where they are not
  the lead); clarity/masking are measured in the lead's own spectral bands; the
  evaluator also checks whether the declared lead is the dominant melodic track
  (`lead_dominant`, `dominant_track`) and reports per-section clarity.
- **Dynamics 15 %**: **audio-only** — section contrast, smoothness, 1 s micro
  dynamics, 0.5 s local movement, crest factor. Expression/tempo/velocity
  declarations are not scored.
- **Naturalness 10 %**: **audio-only** — spectral balance, stereo image and
  envelope/edge naturalness. `performance`/`acoustics`/`mix` configuration flags
  never enter this score.
- **Feature coverage** (`diagnostics.feature_coverage`): performance-model,
  expression, dynamic-role, tempo-shaping, acoustics, mix-chain and score-craft
  coverage, reported **separately with weight 0**; it is never part of the total.
- **Sections & tempo**: bounds always follow the tempo map; stale recorded
  `start_s` values are flagged (`diagnostics.timeline`) and re-synced in outputs.
- **Anti-gaming**: `critic.json` records a shadow evaluation of the same audio
  with `performance`/`acoustics`/`mix`/`room`/`humanize`/`expression`
  declarations removed — the total must match while coverage drops — plus checks
  that notes/events and roles/role_map/lead_intent are unchanged.
- **Engine v2.2 additions**: lead/dominant/section-action/sidechain identity by
  `track_id` / 1-based index (duplicate instruments, unison, counterpoint, swaps);
  three-way duration report (target / tempo-map / WAV) with target-52/actual-48
  detection; per-channel DC offset `max(|L mean|, |R mean|)` with `dc_left` /
  `dc_right`. `critic.json`/report carry `engine_version: "2.2"`,
  `rounds[].duration`, `diagnostics.dc_channels`, `anti_gaming.duration_ok`.

The critic identifies concrete issues, changes only audio-affecting parameters
(gains, section-local expression balance, tempo contour, EQ, dynamic EQ,
sidechain, master, width, limiter, section-aware lead/counter/bed balance),
re-renders and keeps the best take, for at most **4 render/evaluate rounds**
(early stop if no actions remain or two rounds fail to improve). It never
rewrites notes or role declarations. Outputs: `music.wav`, stems, `score.json`,
`mix-report.json`, `critic.json`, `critic-report.md`, `rounds/*.json`.

**These scores are heuristic technical indicators, not human aesthetic
judgement.** They are useful for finding masking, balance, dynamics, spectral
and hygiene problems and for A/B iteration; they cannot replace listening.
Deep structural/harmonic problems can only be reported, not fixed automatically.

Measured on an original 48 s test piece: v2.1 baseline 75.36 → critic 83.23
(+7.87; dark-section lead clarity −3.68 → +3.77 dB); old critic output reported
86.59 under the old evaluator but re-evaluates to 81.77 under v2.1 (stale
sections by 1258 ms, dark lead −3.34 dB). Engine v2.2 keeps those scores
unchanged while adding identity/duration/DC verification; see
[`V22_REPORT.md`](V22_REPORT.md), [`EVALUATOR_FIX_REPORT.md`](EVALUATOR_FIX_REPORT.md)
and [`UPGRADE_REPORT.md`](UPGRADE_REPORT.md).

### 7. P2 Composition Critic — controlled note-level revision — `scripts/composition_critic.py`

The audio critic never rewrites notes. **P2 Composition Critic** works directly
on an original score and performs **controlled note-level edits** focused on
melody, harmony, thematic development and musical narrative. It writes a new
score, note-level diff and report; the input score/audio is never overwritten.

**Composition score** (transparent heuristics, weights): melody 25 % (stepwise
motion, large leaps, repeated notes, range, strong-beat chord tones,
non-chord-tone resolution, phrase cadences), harmony 25 % (chord-tone fit,
dissonance, parallel fifths/octaves between independent voices, progression
variety, cadences), thematic development 20 % (motif recall contour, exact
phrase/bar repetition, section contrast), narrative 20 % (section energy arc,
climax position, ending weight, final tonic resolution, velocity spread), craft
10 % (range, overlaps, coverage, lead/bass presence, audit). Lead and track
identity use `track_id` / 1-based index only (same as v2.2).

**Controlled operators (9)**: `strengthen_cadence`, `phrase_cadence`,
`fix_parallels`, `fix_non_chord_tones`, `fix_large_leaps`, `recall_motif`,
`vary_repetition`, `add_passing_tones`, `shape_energy`. Each edit is logged
with `op`, `track_id`, 1-based track index, beat, before/after and reason.

**Guardrails**: only note events may change — track count, instruments,
`track_id`, roles / `role_map` / `lead_intent`, tempo map, sections, duration,
mix/acoustics/performance and expression are verified unchanged; every
candidate is checked for valid pitch range, no same-pitch overlap, unchanged
duration coverage and no new audit warnings; edit budget defaults to 20 % of
original events (per-operator/per-bar caps); each round is greedy A/B by
composition score (monotonic); if rendered, a `music_critic` v2.2 audio score is
used only as a guard (a round that drops >3.0 is rolled back) and as report
reference — it does not decide note-level acceptance.

Measured on the original 48 s piece: composition 70.22 → 86.02 (+15.80;
94 edits/104 budget; melody 63.3→80.4, harmony 69.9→95.9, thematic 54.4→80.3,
narrative 80.2→79.4, craft 100); audio reference 75.36 → 77.06; 0 out-of-range,
0 overlaps, 0 audit warnings. On the duplicate-voice piece (two violins/two
cellos): composition 70.62 → 80.44 (+9.82; 44 edits; track_id preserved);
audio reference 75.38 → 74.00 (guard passed, audio can drop — the two metrics
are not the same thing). Remaining issues and limitations (heuristic metrics,
4/4 bar assumption, simple key/chord estimation, parallel detection exclusions,
greedy local optimum) are listed in
[`P2_COMPOSITION_CRITIC_REPORT.md`](P2_COMPOSITION_CRITIC_REPORT.md).

```sh
# controlled note-level revision (new directory; renders + audio guard)
python3 scripts/composition_critic.py input-score.json revised --rounds 4 --max-edit-fraction 0.25

# review/plan only: no note edits, no render
python3 scripts/composition_critic.py input-score.json plan --plan-only

# composition-only (faster; no audio render/guard)
python3 scripts/composition_critic.py input-score.json revised --no-render --rounds 3
```

Outputs: `score.json`, `input-score.json`, `notes-diff.json`,
`composition-analysis.json`, `rounds/round-N.json`,
`composition-critic-report.md`, `music.wav` + stems + `mix-report.json` +
`audio-evaluation.json` (when rendered). Demos:
`music-engine-upgrade/p2-composition-critic/` (`demo-48s/`,
`duplicate-voices/`, `plan-only-48s/`).

### 8. Engine v2.3 Music Director — `scripts/music_director.py`

`music_director.py` connects the two critics into one pipeline:

```
brief / original score
      -> multiple original candidates (brief: different seeds; score: P2 budgets)
      -> Composition Critic p2.1 (controlled note edits, locks, guards)
      -> sampled render -> Music Critic Engine v2.2 (mix/performance; no note edits)
      -> composite score + hard constraints -> best eligible candidate (best/)
```

**Composite score** (user-proposed weights): composition 40 % + audio 35 % +
user-brief compliance 15 % (duration/instruments/mood-energy arc/tempo/mode/
keywords) + original-intent preservation 10 % (lead contour, harmonic plan,
instrumentation/roles, tempo/sections, note retention; originals = 100).

**Hard constraints** (independent of the composite; any failure → candidate
ineligible and never delivered): P2 structure/note guardrails; user locks
untouched; audio evaluation succeeded and three-way duration passed;
audio-critic anti-gaming checks; audio ≥ source original − `max_audio_drop_total`
(default 3.0); composition ≥ source − `max_comp_drop` (0.5); compliance ≥ source
− `max_compliance_drop` (10); intent ≥ `min_intent` (40); if no candidate is
eligible, no `best/` is written and `ok=false` (CLI exit 2). All original
scores are permanent candidates; the canonical original is copied to `original/`.

**Candidates**: `--brief` generates `--candidates N` original seeds (all
originals preserved); `--score` derives candidates per `--candidate-budgets`
(default 0.15, 0.25). Each P2 source yields a `reviewed` candidate (note-level
review, rendered/evaluated directly) and an `optimized` candidate (music-critic
run on that score, notes unchanged). Locked melody/chord material restricts
brief mode to the canonical original. Outputs per candidate: `score.json`,
`original-score.json`, `composition/` (P2 artifacts), `audio/` (WAV/stems/
mix-report; optimised candidates also `critic.json`/`critic-report.md`),
`notes-diff.json`, `audio-evaluation.json`, `evaluation.json`; plus
`director.json`, `director-report.md`, `original/`, `best/`. The director also
records every candidate's `eligible` flag and `violations`.

Real-sample validation (`music-engine-upgrade/v2.3/`, `engine=auto`):

| piece | candidates | delivered (composite) | notes |
|---|---:|---|---|
| 48 s dark→hopeful→epic (existing orchestral; budgets 0.15/0.25) | 5 | `reviewed-input-b25` (81.68) | original 78.55; optimised b25 audio 79.95 vs 77.06 but intent 47.21 vs 62.21 → not selected |
| 24 s calm→happy (chamber; 2 seeds) | 6 | `reviewed-seed1966-b20` (78.80) | originals 72.96 / 73.49 preserved |
| 36 s dark→epic (orchestral; 2 seeds) | 6 | `reviewed-seed1967-b20` (81.97) | optimised audio 81.34/81.36 but lower intent; reviewed wins |
| 24 s calm→happy locked (`track-1` melody + chords + `calm` section + instruments) | 3 | `reviewed-seed1966-b20` (74.64) | audio-critic candidate ineligible (`locked sections: tempo map changed`), not delivered |

Guard simulations on real scores: zero budget → 0 edits/events identical on
three scores; 80→78→76 → round 2 rejected on cumulative −4, round 1 (45 edits,
audio 78) delivered instead of 74 edits; 80→76 → original fallback; round-1
evaluator exception → 0 edits/original; baseline exception → `ok=false`,
`audio_guard_ok=false`. See [`V23_REPORT.md`](V23_REPORT.md) for full tables,
locks semantics, limitations and commands.

```sh
# zero budget = strictly no note edits
python3 scripts/composition_critic.py score.json out --max-edit-fraction 0 --no-render

# director: existing score -> multi-budget candidates -> best eligible
python3 scripts/music_director.py input-score.json out-dir --engine auto \
  --candidate-budgets 0.15 0.25 --p2-rounds 3 --audio-rounds 2

# director: brief -> multiple original seeds -> best eligible
python3 scripts/music_director.py --brief "dark to hopeful to epic" out-dir --seconds 48 \
  --instruments violin flute oboe horn viola cello contrabass harp timpani \
  --candidates 2 --engine auto --p2-rounds 3 --audio-rounds 2

# director with locks
python3 scripts/music_director.py input-score.json out-dir --engine auto \
  --lock-melody track-1 --lock-chords --lock-sections epic --lock-instruments
```

---

## Score format

Score-level settings: `bpm`, optional `seed`, `concert`, `duration_s`, `room`
(0–0.5), `humanize` (0–1), `engine`, `sections`, plus the modern keys above.

Each track has `instrument`, optional `engine`, `program`, `role`, `role_map`,
`lead_intent`, `gain` (0–1), `pan` (−1 to +1), `articulation`, `articulations`,
`expression` (`[beat, multiplier 0–2]` points), `pitch_bend`
(`[beat, semitones]`), and `events`. Each event is
`[start beat, length in beats, MIDI note or chord, velocity 0–1]`. Include
`duration_s` to trim and fade to an exact duration.

```json
{"bpm":90,"tracks":[{"instrument":"piano","events":[[0,2,[60,64,67],0.7]]}]}
```

Articulation intervals use inclusive start and exclusive end beats. With concert
mode, VPO supports selected staccato, string pizzicato and tremolo, and timpani
roll patches. The auto setting tries staccato for short VPO notes. Unsupported
explicit SFZ patches raise an error. On VPO and VSCO, sustain and legato use
sample-body looping and envelope overlap. These are simulated transitions.
Key and velocity ranges, velocity crossfades and alternating takes depend on the
patch. No full SFZ interpreter or key switches. GM and synth use their own
articulation behavior and share the room and expression controls.

Legacy scores (no modern keys) keep the original renderer, refine output format
and byte-identical WAV output — verified against the previous release on
`examples/dawn.json`, a legacy concert+refine baseline, and existing works.

## Tests

```sh
python3 -m unittest discover -s scripts/tests          # 112 engine tests, no samples required
DSH_TEST_LIBRARIES=1 python3 -m unittest discover -s scripts/tests
```

The suite covers the tempo map, acoustics/spatialisation, mixing DSP, modern
performance (vibrato, portamento, pitch bend, breath, humanise, strum), dynamic
roles/role_map/lead-conflict detection, legacy compatibility, the modern
pipeline, the critic loop, evaluator v2.1 regressions (config decoupling,
per-section lead sets, stale-section sync, anti-gaming, multi-style/length
validation), Engine v2.2 regressions (track_id/index identity with duplicate
instruments/unison/counterpoint/lead swaps, target-52/actual-48 duration,
per-channel DC offsets), P2 composition critic (key/chord/motif/energy analysis,
controlled operators, guardrails, loop/diff/plan-only, audio guard + three-way
duration), Engine v2.3 guard regressions (cumulative/per-round audio drop,
evaluator exceptions, strict zero budget, locks) and Music Director (composite
weights, hard constraints, multi-candidate selection, originals, fail-closed,
CLI), and the original composer/sampler/performance tests.
Sample-dependent tests skip automatically when the libraries are absent.

The MIT license covers this repository's code and documentation. No sound banks,
third-party samples or user music are distributed here.
