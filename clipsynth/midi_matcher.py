"""Parse MIDI files, extract melody notes, and match them to verified audio/video clips."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import mido
import numpy as np

from .config import RenderConfig
from .music_utils import midi_to_note_name


@dataclass
class MelodyNote:
    start_sec: float
    end_sec: float
    midi_note: int
    velocity: int = 100

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


@dataclass
class MatchedNote:
    start_sec: float
    end_sec: float
    target_midi: int
    velocity: int
    clip: dict[str, Any]
    semitone_shift: int

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


def _build_tempo_map(mid: mido.MidiFile) -> list[tuple[int, int]]:
    """Collect (abs_tick, tempo_us_per_beat) across all tracks."""
    events: list[tuple[int, int]] = [(0, 500000)]  # default 120 BPM
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                events.append((abs_tick, msg.tempo))
    events.sort(key=lambda x: x[0])
    # Deduplicate same-tick tempos (keep latest)
    dedup: list[tuple[int, int]] = []
    for tick, tempo in events:
        if dedup and dedup[-1][0] == tick:
            dedup[-1] = (tick, tempo)
        else:
            dedup.append((tick, tempo))
    return dedup


def _tick_to_sec(tick: int, ticks_per_beat: int, tempo_map: list[tuple[int, int]]) -> float:
    sec = 0.0
    prev_tick = 0
    prev_tempo = tempo_map[0][1]
    for ev_tick, ev_tempo in tempo_map[1:]:
        if tick <= ev_tick:
            break
        sec += mido.tick2second(ev_tick - prev_tick, ticks_per_beat, prev_tempo)
        prev_tick = ev_tick
        prev_tempo = ev_tempo
    sec += mido.tick2second(tick - prev_tick, ticks_per_beat, prev_tempo)
    return sec


def _extract_raw_track_notes(
    mid: mido.MidiFile,
    track_idx: int,
    tempo_map: list[tuple[int, int]],
) -> tuple[list[MelodyNote], set[int]]:
    track = mid.tracks[track_idx]
    abs_tick = 0
    active: dict[tuple[int, int], tuple[int, int]] = {}  # (channel, note) -> (start_tick, vel)
    notes: list[MelodyNote] = []
    channels: set[int] = set()

    for msg in track:
        abs_tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            channels.add(msg.channel)
            key = (msg.channel, msg.note)
            if key in active:
                st_tick, st_vel = active.pop(key)
                s = _tick_to_sec(st_tick, mid.ticks_per_beat, tempo_map)
                e = _tick_to_sec(abs_tick, mid.ticks_per_beat, tempo_map)
                if e > s:
                    notes.append(MelodyNote(s, e, msg.note, st_vel))
            active[key] = (abs_tick, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if key in active:
                st_tick, st_vel = active.pop(key)
                s = _tick_to_sec(st_tick, mid.ticks_per_beat, tempo_map)
                e = _tick_to_sec(abs_tick, mid.ticks_per_beat, tempo_map)
                if e > s:
                    notes.append(MelodyNote(s, e, msg.note, st_vel))

    notes.sort(key=lambda n: (n.start_sec, -n.midi_note))
    return notes, channels


def inspect_midi(midi_path: Path) -> list[dict[str, Any]]:
    """Return summary metadata for every track in a MIDI file."""
    mid = mido.MidiFile(str(midi_path))
    tempo_map = _build_tempo_map(mid)
    info: list[dict[str, Any]] = []

    for idx, track in enumerate(mid.tracks):
        notes, channels = _extract_raw_track_notes(mid, idx, tempo_map)
        is_drums = channels == {9}
        if notes:
            pitches = [n.midi_note for n in notes]
            min_n = midi_to_note_name(min(pitches))
            max_n = midi_to_note_name(max(pitches))
            avg_p = round(float(np.mean(pitches)), 1)
            dur = round(max(n.end_sec for n in notes), 2)
        else:
            min_n, max_n, avg_p, dur = "-", "-", 0.0, 0.0

        info.append(
            {
                "track_index": idx,
                "name": track.name or f"Track {idx}",
                "note_count": len(notes),
                "channels": sorted(channels),
                "is_drums": is_drums,
                "min_note": min_n,
                "max_note": max_n,
                "avg_midi": avg_p,
                "duration_sec": dur,
            }
        )
    return info


def _to_monophonic(notes: list[MelodyNote], min_note_sec: float) -> list[MelodyNote]:
    """Convert potentially polyphonic notes into a clean non-overlapping melody (highest note wins)."""
    if not notes:
        return []

    # Sort by start time, highest pitch first on ties
    ordered = sorted(notes, key=lambda n: (round(n.start_sec, 4), -n.midi_note))
    mono: list[MelodyNote] = []

    for n in ordered:
        if not mono:
            mono.append(MelodyNote(n.start_sec, n.end_sec, n.midi_note, n.velocity))
            continue

        prev = mono[-1]
        # Same onset chord -> keep the higher note (already added first)
        if abs(n.start_sec - prev.start_sec) < 0.025:
            continue

        # Overlap with previous note -> trim previous note at new note's onset
        if n.start_sec < prev.end_sec:
            prev.end_sec = n.start_sec
            if prev.duration_sec < min_note_sec:
                mono.pop()

        mono.append(MelodyNote(n.start_sec, n.end_sec, n.midi_note, n.velocity))

    # Filter out any remaining ultra-short artifacts
    cleaned = [n for n in mono if n.duration_sec >= min_note_sec]
    return cleaned


def extract_melody_notes(
    midi_path: Path,
    track_index: int | None = None,
    min_note_sec: float = 0.08,
    start_sec: float = 0.0,
    max_duration_sec: float | None = None,
    min_midi: int | None = None,
    max_midi: int | None = None,
) -> tuple[list[MelodyNote], int]:
    """Extract a monophonic melody timeline from a MIDI file. Returns (notes, chosen_track_idx)."""
    mid = mido.MidiFile(str(midi_path))
    tempo_map = _build_tempo_map(mid)

    if track_index is not None:
        if track_index < 0 or track_index >= len(mid.tracks):
            raise ValueError(f"Track index {track_index} out of range (0..{len(mid.tracks)-1})")
        raw_notes, _ = _extract_raw_track_notes(mid, track_index, tempo_map)
        chosen = track_index
    else:
        # Auto-pick best melody track: non-drum track with good note count & higher register
        best_score = -1.0
        best_notes: list[MelodyNote] = []
        chosen = 0
        for idx in range(len(mid.tracks)):
            notes, channels = _extract_raw_track_notes(mid, idx, tempo_map)
            if not notes or channels == {9}:
                continue
            avg_pitch = float(np.mean([n.midi_note for n in notes]))
            score = len(notes) * (1.0 + max(0.0, (avg_pitch - 48.0) / 48.0))
            if score > best_score:
                best_score = score
                best_notes = notes
                chosen = idx
        raw_notes = best_notes

    if min_midi is not None:
        raw_notes = [n for n in raw_notes if n.midi_note >= min_midi]
    if max_midi is not None:
        raw_notes = [n for n in raw_notes if n.midi_note <= max_midi]

    mono = _to_monophonic(raw_notes, min_note_sec=min_note_sec)
    offset = max(0.0, float(start_sec))
    end_limit = (offset + float(max_duration_sec)) if max_duration_sec is not None else None
    if offset > 0.0 or end_limit is not None:
        clipped: list[MelodyNote] = []
        for n in mono:
            if n.end_sec <= offset:
                continue
            if end_limit is not None and n.start_sec >= end_limit:
                break
            s = max(n.start_sec, offset) - offset
            e = (min(n.end_sec, end_limit) if end_limit is not None else n.end_sec) - offset
            if e - s >= min_note_sec:
                clipped.append(
                    MelodyNote(
                        start_sec=s,
                        end_sec=e,
                        midi_note=n.midi_note,
                        velocity=n.velocity,
                    )
                )
        mono = clipped
    return mono, chosen


def _interleave_by_video(clips: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Shuffle clips and interleave them across different source videos for maximum variety."""
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in clips:
        by_vid[str(c.get("source_name", c.get("source_video", "")))].append(c)

    vid_keys = list(by_vid.keys())
    rng.shuffle(vid_keys)
    for k in vid_keys:
        rng.shuffle(by_vid[k])

    interleaved: list[dict[str, Any]] = []
    max_len = max(len(v) for v in by_vid.values())
    for idx in range(max_len):
        for k in vid_keys:
            if idx < len(by_vid[k]):
                interleaved.append(by_vid[k][idx])
    return interleaved


def match_notes_to_clips(
    notes: list[MelodyNote],
    kept_clips: list[dict[str, Any]],
    cfg: RenderConfig,
    transpose_semitones: int | None = None,
    seed: int | None = None,
) -> tuple[list[MatchedNote], int, int]:
    """Match each MIDI melody note to the closest verified motorcycle clip.

    Returns (matched_notes, applied_transpose_semitones, used_seed).
    """
    if not kept_clips:
        raise ValueError("No 'kept' clips in library. Run validation first.")
    if not notes:
        raise ValueError("No melody notes found in MIDI file.")

    used_seed = int(seed) if seed is not None else random.randint(1, 999_999)
    rng = random.Random(used_seed)

    clip_pitches = [int(c["midi_note"]) for c in kept_clips]
    note_pitches = [n.midi_note for n in notes]

    if transpose_semitones is not None:
        shift = int(transpose_semitones)
    elif cfg.auto_transpose:
        # Pick octave shift (multiple of 12) that brings melody median closest to bike median
        bike_med = float(np.median(clip_pitches))
        song_med = float(np.median(note_pitches))
        octave_diff = int(round((bike_med - song_med) / 12.0))
        shift = octave_diff * 12
    else:
        shift = 0

    by_midi: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in kept_clips:
        by_midi[int(c["midi_note"])].append(c)

    if cfg.prefer_variety:
        for p in list(by_midi.keys()):
            by_midi[p] = _interleave_by_video(by_midi[p], rng)

    available_pitches = sorted(by_midi.keys())
    rr_counter: dict[int, int] = defaultdict(int)
    matched: list[MatchedNote] = []
    prev_source: str | None = None

    for n in notes:
        target = n.midi_note + shift
        # Find closest available clip pitch
        best_pitch = min(available_pitches, key=lambda p: abs(p - target))
        semitone_shift = target - best_pitch

        # Clamp extreme pitch shifts to keep audio intelligible
        max_shift = int(round(cfg.max_pitch_shift_semitones))
        if semitone_shift > max_shift:
            semitone_shift = max_shift
        elif semitone_shift < -max_shift:
            semitone_shift = -max_shift

        pool = by_midi[best_pitch]
        if cfg.prefer_variety and len(pool) > 1:
            # Prefer a clip from a different video than the immediately preceding note
            chosen_clip = None
            for offset in range(len(pool)):
                idx = (rr_counter[best_pitch] + offset) % len(pool)
                cand = pool[idx]
                if cand.get("source_name") != prev_source:
                    chosen_clip = cand
                    rr_counter[best_pitch] = idx + 1
                    break
            if chosen_clip is None:
                idx = rr_counter[best_pitch] % len(pool)
                rr_counter[best_pitch] += 1
                chosen_clip = pool[idx]
        else:
            chosen_clip = pool[0]

        prev_source = chosen_clip.get("source_name")
        matched.append(
            MatchedNote(
                start_sec=n.start_sec,
                end_sec=n.end_sec,
                target_midi=target,
                velocity=n.velocity,
                clip=chosen_clip,
                semitone_shift=semitone_shift,
            )
        )

    return matched, shift, used_seed
