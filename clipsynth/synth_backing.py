"""Synthesize a soft, warm, in-key backing track directly from a MIDI file (no SoundFonts required)."""

from __future__ import annotations

import math
from pathlib import Path

import mido
import numpy as np
from scipy.signal import butter, filtfilt

from .midi_matcher import _build_tempo_map, _extract_raw_track_notes
from .music_utils import midi_to_hz


def _synth_epiano_note(freq_hz: float, dur_sec: float, sr: int, is_bass: bool) -> np.ndarray:
    """Render a warm electric-piano / synth-bass note with smooth ADSR envelope."""
    n_samples = max(1, int(round(dur_sec * sr)))
    t = np.arange(n_samples, dtype=np.float32) / sr
    w = 2.0 * math.pi * freq_hz * t

    if is_bass:
        # Warm punchy synth bass
        sig = 0.65 * np.sin(w) + 0.25 * np.sin(2.0 * w) + 0.10 * np.sin(3.0 * w)
        decay = np.exp(-t * 2.2)
    else:
        # Soft electric piano / pad harmonic blend
        sig = (
            0.60 * np.sin(w)
            + 0.22 * np.sin(2.0 * w) * np.exp(-t * 3.5)
            + 0.10 * np.sin(3.0 * w) * np.exp(-t * 5.0)
        )
        decay = np.exp(-t * 1.8)

    env = decay.astype(np.float32)
    attack = min(int(sr * 0.012), n_samples // 3)
    release = min(int(sr * 0.045), n_samples // 2)
    if attack > 1:
        env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    if release > 1:
        env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)

    return (sig * env).astype(np.float32)


def synthesize_midi_backing(
    midi_path: Path,
    total_duration_sec: float,
    sr: int = 44100,
    key_shift_semitones: int = 0,
    start_sec: float = 0.0,
) -> np.ndarray:
    """Render a soft, warm backing track from all non-drum tracks in midi_path.

    key_shift_semitones is folded mod 12 ([-6..+5]) so the backing stays in a pleasant
    bass/mid-pad register while always matching the transposed motorcycle key.
    """
    mid = mido.MidiFile(str(midi_path))
    tempo_map = _build_tempo_map(mid)
    total_samples = int(math.ceil(total_duration_sec * sr))
    mix = np.zeros(total_samples, dtype=np.float32)

    # Keep pitch class identical to the motorcycle transpose without dragging bass into sub-audible Hz
    chroma_shift = ((key_shift_semitones + 6) % 12) - 6

    all_notes = []
    for idx in range(len(mid.tracks)):
        notes, channels = _extract_raw_track_notes(mid, idx, tempo_map)
        if channels == {9}:
            continue
        all_notes.extend(notes)

    if not all_notes:
        return mix

    offset = max(0.0, float(start_sec))
    end_limit = offset + total_duration_sec
    for n in all_notes:
        if n.end_sec <= offset or n.start_sec >= end_limit:
            continue
        rel_start = max(0.0, n.start_sec - offset)
        rel_end = min(total_duration_sec, n.end_sec - offset)
        if rel_end <= rel_start:
            continue

        midi_p = n.midi_note + chroma_shift
        # Fold ultra-high melody notes down into warm mid-pad register (C4..B4) so they support, not clash
        is_bass = midi_p < 55
        if not is_bass and midi_p > 76:
            while midi_p > 76:
                midi_p -= 12

        freq = midi_to_hz(midi_p)
        dur = min(max(0.08, (rel_end - rel_start) + 0.06), total_duration_sec - rel_start)
        tone = _synth_epiano_note(freq, dur, sr, is_bass=is_bass)

        start_idx = int(round(rel_start * sr))
        end_idx = min(total_samples, start_idx + len(tone))
        length = end_idx - start_idx
        if length <= 0:
            continue

        vel = 0.4 + 0.6 * (max(1, min(127, n.velocity)) / 127.0)
        gain = (0.38 if is_bass else 0.16) * vel
        mix[start_idx:end_idx] += tone[:length] * gain

    # Gentle warm low-pass so backing sits smoothly behind the motorcycle exhaust
    nyq = 0.5 * sr
    b, a = butter(2, min(2800.0 / nyq, 0.9), btype="low")
    if len(mix) > 12:
        mix = filtfilt(b, a, mix).astype(np.float32)

    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 1e-5:
        mix = (mix / peak) * 0.85
    return mix
