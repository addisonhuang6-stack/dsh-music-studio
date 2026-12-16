# DSH Music Studio

Generate original 4/4 instrumental scores from short English or Chinese briefs.
Render stereo WAV and aligned stems locally. A seed reproduces the score.
The generator uses rules, motifs and chord progressions. It does not synthesize lyrics.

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
The SFZ reader uses nearest root pitch, linear interpolation and an amplitude
envelope. It does not implement the full SFZ spec, key switches, loops, or
scripted dynamics. Long notes can end at sample boundaries.

## Score format

Each track has instrument, optional gain (0–1), pan (-1 to +1) and events.
Each event is [start beat, length in beats, MIDI note or chord, velocity 0–1].
Include duration_s to trim and fade to an exact duration.

```json
{"bpm":90,"tracks":[{"instrument":"piano","events":[[0,2,[60,64,67],0.7]]}]}
```

The MIT license covers this repository's code and documentation. No sound banks,
third-party samples or user music are distributed here.
