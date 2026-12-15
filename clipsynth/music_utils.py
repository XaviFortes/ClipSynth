"""Musical note, frequency, and MIDI conversion utilities."""

from __future__ import annotations

import math
import re

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLAT_TO_SHARP = {
    "DB": "C#",
    "EB": "D#",
    "GB": "F#",
    "AB": "G#",
    "BB": "A#",
}
_NOTE_RE = re.compile(r"^\s*([A-Ga-g])([#bB]?)(-?\d+)\s*$")


def hz_to_midi_float(hz: float) -> float:
    """Convert frequency in Hz to a fractional MIDI note number (A4=440Hz -> 69.0)."""
    if hz <= 0:
        raise ValueError(f"Frequency must be positive, got {hz}")
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def midi_to_hz(midi_note: float) -> float:
    """Convert a MIDI note number (int or float) to frequency in Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))


def midi_to_note_name(midi_note: int) -> str:
    """Convert integer MIDI note (e.g. 60) to note name (e.g. 'C4')."""
    octave = (midi_note // 12) - 1
    name = NOTE_NAMES[midi_note % 12]
    return f"{name}{octave}"


def note_name_to_midi(note_name: str) -> int:
    """Parse a note name like 'C3', 'D#4', 'Bb2' into an integer MIDI note number."""
    m = _NOTE_RE.match(note_name)
    if not m:
        raise ValueError(f"Invalid note name: {note_name!r}")
    letter = m.group(1).upper()
    accidental = m.group(2)
    octave = int(m.group(3))

    if accidental == "#":
        key = f"{letter}#"
    elif accidental in ("b", "B"):
        key = _FLAT_TO_SHARP.get(f"{letter}B", letter)
    else:
        key = letter

    if key not in NOTE_NAMES:
        raise ValueError(f"Unsupported note name: {note_name!r}")
    semitone = NOTE_NAMES.index(key)
    return (octave + 1) * 12 + semitone


def hz_to_note_info(hz: float) -> tuple[int, str, float]:
    """Return (nearest_midi_int, note_name, cents_offset) for a frequency in Hz."""
    midi_f = hz_to_midi_float(hz)
    midi_i = int(round(midi_f))
    cents = (midi_f - midi_i) * 100.0
    return midi_i, midi_to_note_name(midi_i), round(cents, 1)
