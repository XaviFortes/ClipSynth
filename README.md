# ClipSynth

Turn a folder of raw video clips (engines, instruments, pets, tools, voice memos, whatever makes pitched sound) into a MIDI-playable video synthesizer.

ClipSynth scans your footage for pitched audio segments, lets you quickly approve or adjust them in a local web UI, and stitches them together in sync with any `.mid` file.

## Screenshots

### Rendered output (with live note & mini piano HUD)
![Rendered output with note and piano HUD](docs/render_preview.png)

### Clip validator UI
![ClipSynth Validate Clips UI](docs/ui_validator.png)

### Render studio UI
![ClipSynth Render Studio UI](docs/ui_render_studio.png)

## How it works

1. **Extract (`extract`)**: Scans a video file or folder (read-only), high-pass filters low-end rumble, runs `librosa.pyin` pitch detection in chunks, and cuts short web previews into `workspace/previews/`.
2. **Validate (`studio` / `validate`)**: Opens a local web interface (`http://127.0.0.1:5050`) to review candidate clips with keyboard shortcuts, play a reference pitch tone, and fix octave/semitone labels.
3. **Render (`render` or Render Studio tab)**: Matches each note of a MIDI track to the closest verified clip in your library, fine-tunes cents drift, normalizes perceptual loudness, optionally synthesizes a soft in-key MIDI backing track, and renders the final MP4 with FFmpeg.

## Installation

Requires Python 3.10+. FFmpeg is bundled automatically via `imageio-ffmpeg` (if you have system `ffmpeg` on `PATH`, it will use that instead).

```bash
git clone https://github.com/XaviFortes/ClipSynth.git
cd ClipSynth
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

pip install -e .
```

## Quick start

### 1. Extract candidate clips from your videos

Source files are always read-only and never modified.

```bash
clipsynth extract --videos /path/to/videos
```

You can also point `--videos` at a single file. For large action-camera recordings (e.g. DJI `.MP4` + `.LRF` pairs), ClipSynth automatically reads the sibling `.LRF` proxy during scanning and 720p rendering while keeping full `.MP4` references.

Useful extraction flags:
- `--skip-start 30 --skip-end 30` — ignore the first/last N seconds of each video (default `30`).
- `--wobble 2.8` — max pitch standard deviation in semitones; raise if your source sound bends pitch quickly.
- `--highpass 100` — high-pass cutoff in Hz to filter wind/rumble.
- `--window 0.45` — candidate clip length in seconds.
- `--limit 5` — scan at most N new videos per run (progress is saved after each video).

### 2. Validate clips & render in the web UI

```bash
clipsynth studio
```

Open `http://127.0.0.1:5050`:
- **Validate Clips** tab:
  - `K` / `Right Arrow` — Keep
  - `R` / `Left Arrow` — Reject
  - `Up` / `Down Arrow` — Shift note by ±1 octave
  - `+` / `-` — Shift note by ±1 semitone
  - `T` — Play reference pitch tone
  - `Space` — Replay clip
  - `Z` — Undo
- **Render Studio** tab:
  - Pick or upload a `.mid` file, inspect its tracks, choose a start time and clip length (`15s`, `30s`, or full), set a seed or note range, toggle audio/HUD options, and preview/download the rendered video.

### 3. CLI rendering

Inspect tracks in a MIDI file:

```bash
clipsynth inspect-midi songs/example.mid
```

Render a 30-second slice starting at 15 seconds:

```bash
clipsynth render songs/example.mid \
  --start-seconds 15 \
  --max-seconds 30 \
  --legato-gap 0.65 \
  --output output/example.mp4
```

Every render prints the random `--seed` used for clip selection so you can reproduce an exact cut later.

Common render flags:
- `--track N` — pick a specific MIDI track index.
- `--min-note G5` / `--max-note C7` — filter out basslines or accompaniment in single-track MIDIs.
- `--transpose -12` — manually transpose in semitones (by default, auto-fits octaves to your clip library).
- `--legato-gap 0.65` — bridge audio smoothly across short pauses up to N seconds.
- `--seed 123456` — reproduce a specific clip lineup.
- `--backing path/to/instrumental.mp3` — mix an external backing track instead of the built-in MIDI synth.
- `--no-midi-backing`, `--no-hud`, `--no-beat-zoom`, `--no-tune-cents`, `--no-eq`, `--allow-black-gaps` — toggle individual features.

### Try without your own footage

```bash
clipsynth demo
clipsynth extract --videos videos --skip-start 0 --skip-end 0 --force
clipsynth approve-all
clipsynth render songs/ode_to_joy_demo.mid --output output/demo.mp4
```

## License

MIT
