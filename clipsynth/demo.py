"""Generate synthetic test videos and a sample MIDI song for end-to-end testing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import mido
import numpy as np
import soundfile as sf

from .ffmpeg_utils import run_ffmpeg
from .music_utils import midi_to_hz


def _synth_engine_burst(
    freq_hz: float,
    dur_sec: float,
    sr: int,
    wobble_hz: float = 1.8,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a gritty exhaust-like rev with harmonics, slight RPM wobble, and mild noise."""
    rng = rng or np.random.default_rng(42)
    t = np.linspace(0.0, dur_sec, int(sr * dur_sec), endpoint=False)
    # Slight RPM wobble (~±2.5% frequency drift) to mimic a real unsteady engine
    inst_freq = freq_hz * (1.0 + 0.025 * np.sin(2 * np.pi * wobble_hz * t))
    phase = 2 * np.pi * np.cumsum(inst_freq) / sr

    # Sawtooth-like exhaust harmonic series
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2 * phase)
        + 0.18 * np.sin(3 * phase)
        + 0.10 * np.sin(4 * phase)
        + 0.06 * np.sin(5 * phase)
    )
    # Mild exhaust rasp / noise
    sig += 0.04 * rng.standard_normal(len(t))

    # Smooth envelope
    env = np.ones_like(sig)
    fade = min(int(sr * 0.04), len(sig) // 4)
    if fade > 1:
        env[:fade] = np.linspace(0.0, 1.0, fade)
        env[-fade:] = np.linspace(1.0, 0.0, fade)
    sig = np.tanh(sig * 1.4) * env * 0.65
    return sig.astype(np.float32)


def _synth_wind_gap(dur_sec: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Low-level wind noise between revs (should be rejected by extractor)."""
    n = int(sr * dur_sec)
    noise = rng.standard_normal(n).astype(np.float32) * 0.03
    return noise


def generate_demo_assets(videos_dir: Path, songs_dir: Path) -> tuple[list[Path], Path]:
    """Create 3 synthetic motorcycle rev MP4s and a demo MIDI melody."""
    videos_dir.mkdir(parents=True, exist_ok=True)
    songs_dir.mkdir(parents=True, exist_ok=True)

    sr = 22050
    rng = np.random.default_rng(123)

    # 3 distinct "camera angles" (colors) with different engine note revs (C3..A3)
    specs = [
        ("demo_clip_red.mp4", "#c0392b", [48, 50, 52]),     # C3, D3, E3
        ("demo_clip_blue.mp4", "#2980b9", [53, 55]),        # F3, G3
        ("demo_clip_green.mp4", "#27ae60", [57, 52, 55]),   # A3, E3, G3
    ]

    created_videos: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="clipsynth_demo_") as tmp_str:
        tmp = Path(tmp_str)
        for filename, color, midi_notes in specs:
            chunks = [_synth_wind_gap(0.4, sr, rng)]
            for m in midi_notes:
                chunks.append(_synth_engine_burst(midi_to_hz(m), 1.1, sr, rng=rng))
                chunks.append(_synth_wind_gap(0.6, sr, rng))
            audio = np.concatenate(chunks)
            dur = len(audio) / sr
            wav_path = tmp / f"{filename}.wav"
            sf.write(str(wav_path), audio, sr, subtype="PCM_16")

            out_mp4 = videos_dir / filename
            run_ffmpeg(
                [
                    "-y",
                    "-f", "lavfi",
                    "-i", f"color=c={color}:s=640x360:r=30:d={dur:.3f}",
                    "-i", str(wav_path),
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-shortest",
                    str(out_mp4),
                ]
            )
            created_videos.append(out_mp4)

    # Create a short Ode to Joy MIDI melody
    midi_path = songs_dir / "ode_to_joy_demo.mid"
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("track_name", name="Melody", time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(125), time=0))

    # (midi_note, beats)
    melody = [
        (64, 1.0), (64, 1.0), (65, 1.0), (67, 1.0),
        (67, 1.0), (65, 1.0), (64, 1.0), (62, 1.0),
        (60, 1.0), (60, 1.0), (62, 1.0), (64, 1.0),
        (64, 1.5), (62, 0.5), (62, 2.0),
    ]
    for note, beats in melody:
        ticks = int(round(beats * mid.ticks_per_beat))
        gate = max(60, ticks - 35)
        rest = ticks - gate
        track.append(mido.Message("note_on", note=note, velocity=100, time=0))
        track.append(mido.Message("note_off", note=note, velocity=0, time=gate))
        if rest > 0:
            # Small gap carried into next note_on via delta time
            track.append(mido.Message("note_off", note=note, velocity=0, time=rest))

    mid.save(str(midi_path))
    return created_videos, midi_path
