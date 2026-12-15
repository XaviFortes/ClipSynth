"""Render synchronized video and pitch-shifted audio using FFmpeg and librosa."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, iirpeak, lfilter

from .config import RenderConfig
from .ffmpeg_utils import extract_audio_wav, run_ffmpeg
from .hud import render_note_hud_png
from .midi_matcher import MatchedNote
from .music_utils import midi_to_hz
from .synth_backing import synthesize_midi_backing


def _pick_media_source(clip: dict[str, Any], cfg: RenderConfig) -> Path:
    """Use 720p DJI LRF proxy when rendering <= 720p for 5-10x faster I/O, else full source_video."""
    proxy = clip.get("proxy_video")
    if cfg.height <= 720 and proxy and Path(proxy).is_file():
        return Path(proxy)
    return Path(clip["source_video"])


def _load_clip_audio(
    clip: dict[str, Any],
    cache_dir: Path,
    sr: int,
    raw_cache: dict[str, np.ndarray],
    cfg: RenderConfig,
) -> np.ndarray:
    """Extract and cache the raw mono float32 audio segment for a verified clip."""
    clip_id = clip["id"]
    if clip_id in raw_cache:
        return raw_cache[clip_id]

    src_video = _pick_media_source(clip, cfg)
    start_sec = float(clip["start_sec"])
    dur_sec = float(clip["duration_sec"])

    seg_wav = cache_dir / f"raw_{clip_id}.wav"
    run_ffmpeg(
        [
            "-y",
            "-ss", f"{start_sec:.3f}",
            "-i", str(src_video),
            "-t", f"{dur_sec:.3f}",
            "-map", "0:a:0",
            "-vn",
            "-ac", "1",
            "-ar", str(sr),
            "-af", "highpass=f=80",
            "-c:a", "pcm_s16le",
            str(seg_wav),
        ]
    )
    y, _ = sf.read(str(seg_wav), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    # Normalize each clip to consistent loudness so volume doesn't jump wildly between notes
    rms = float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    if rms > 1e-5:
        y = y * (0.22 / rms)
        y = np.clip(y, -0.95, 0.95)

    raw_cache[clip_id] = y
    return y


def _perceptual_rms(y: np.ndarray, sr: int) -> float:
    """Estimate perceived loudness using mid-band (220 Hz - 3600 Hz) RMS."""
    if len(y) < 32:
        return float(np.sqrt(np.mean(y ** 2))) if len(y) else 0.0
    nyq = 0.5 * sr
    lo = max(0.005, min(220.0 / nyq, 0.85))
    hi = max(lo + 0.05, min(3600.0 / nyq, 0.92))
    b, a = butter(2, [lo, hi], btype="band")
    mid = lfilter(b, a, y.astype(np.float64))
    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    full_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    # Blend perceptual mid-band with full-band so deep notes don't clip while staying loud & even
    return 0.70 * mid_rms + 0.30 * full_rms


def _normalize_note_loudness(y: np.ndarray, sr: int, target_loudness: float = 0.28) -> np.ndarray:
    """Level a note segment to consistent perceived loudness with gentle soft-limiting."""
    if len(y) == 0:
        return y
    loud = _perceptual_rms(y, sr)
    if loud < 1e-5:
        return y
    gain = min(6.0, target_loudness / loud)  # Cap extreme boost on near-silent clips
    out = y.astype(np.float32) * gain
    # Gentle soft-clipping limiter so louder transients stay controlled and punchy
    out = (np.tanh(out * 1.25) * 0.85).astype(np.float32)
    return out


def _apply_musical_eq(y: np.ndarray, sr: int, target_hz: float) -> np.ndarray:
    """Boost target note's fundamental & 2nd harmonic while taming high-frequency wind hiss."""
    if len(y) < 32:
        return y
    nyq = 0.5 * sr
    out = y.astype(np.float64)

    # Tame wind hiss above 3.8 kHz
    b_lp, a_lp = butter(2, min(3800.0 / nyq, 0.92), btype="low")
    out = lfilter(b_lp, a_lp, out)

    # Subtle resonant boost at fundamental (f0) and 2nd harmonic (2*f0)
    if 55.0 < target_hz < nyq * 0.85:
        b1, a1 = iirpeak(target_hz / nyq, Q=3.5)
        out = out + 0.55 * lfilter(b1, a1, out)
    if 110.0 < (2.0 * target_hz) < nyq * 0.85:
        b2, a2 = iirpeak((2.0 * target_hz) / nyq, Q=4.0)
        out = out + 0.30 * lfilter(b2, a2, out)

    return _normalize_note_loudness(out.astype(np.float32), sr)


def _get_shifted_audio(
    clip: dict[str, Any],
    semitone_shift: int,
    target_midi: int,
    cache_dir: Path,
    sr: int,
    raw_cache: dict[str, np.ndarray],
    shifted_cache: dict[tuple[str, int, int], np.ndarray],
    cfg: RenderConfig,
) -> np.ndarray:
    """Return cents-tuned, pitch-shifted, EQ-boosted audio, cached for speed."""
    key = (clip["id"], int(semitone_shift), int(target_midi))
    if key in shifted_cache:
        return shifted_cache[key]

    y = _load_clip_audio(clip, cache_dir, sr, raw_cache, cfg)
    cents_correction = -(float(clip.get("cents_offset", 0.0)) / 100.0) if cfg.tune_cents else 0.0
    exact_shift = float(semitone_shift) + cents_correction

    if abs(exact_shift) > 0.02 and len(y) > 0:
        y_shifted = librosa.effects.pitch_shift(
            y=y.astype(np.float32),
            sr=sr,
            n_steps=exact_shift,
        )
        y_shifted = np.clip(y_shifted, -0.95, 0.95).astype(np.float32)
    else:
        y_shifted = y.copy()

    if cfg.harmonic_eq and len(y_shifted) > 0:
        y_shifted = _apply_musical_eq(y_shifted, sr, midi_to_hz(target_midi))

    shifted_cache[key] = y_shifted
    return y_shifted


def _fit_and_fade_audio(y: np.ndarray, target_samples: int, sr: int, fade_ms: float) -> np.ndarray:
    """Trim or smoothly loop audio to target_samples, then apply fade-in and fade-out."""
    if target_samples <= 0 or len(y) == 0:
        return np.zeros(max(0, target_samples), dtype=np.float32)

    if len(y) >= target_samples:
        out = y[:target_samples].copy()
    else:
        # Loop with short crossfade for sustained MIDI notes longer than the bike clip
        xfade = min(int(sr * 0.025), len(y) // 4)
        out = y.copy()
        while len(out) < target_samples:
            if xfade > 4:
                fade_out_w = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
                fade_in_w = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
                overlap = out[-xfade:] * fade_out_w + y[:xfade] * fade_in_w
                out = np.concatenate([out[:-xfade], overlap, y[xfade:]])
            else:
                out = np.concatenate([out, y])
        out = out[:target_samples].copy()

    fade_samples = min(int(round(sr * (fade_ms / 1000.0))), target_samples // 2)
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        out[:fade_samples] *= ramp
        out[-fade_samples:] *= ramp[::-1]

    return out


def _render_video_segment(
    src_video: Path,
    start_sec: float,
    clip_dur_sec: float,
    target_dur_sec: float,
    out_path: Path,
    cfg: RenderConfig,
    hud_png: Path | None = None,
) -> Path:
    """Cut, scale/pad, add optional beat-zoom & glassmorphism piano HUD, and loop if needed."""
    base_filters: list[str] = [
        f"scale={cfg.width}:{cfg.height}:force_original_aspect_ratio=decrease",
        f"pad={cfg.width}:{cfg.height}:(ow-iw)/2:(oh-ih)/2:color=black",
    ]
    if cfg.beat_zoom:
        # Subtle 1.08x -> 1.00x punch over the first 0.15s of each note hit
        base_filters.append(
            f"zoompan=z='1+0.08*max(0,1-it/0.15)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={cfg.width}x{cfg.height}:fps={cfg.fps}"
        )
    base_filters.append(f"fps={cfg.fps}")
    base_vf = ",".join(base_filters)

    def _encode_with_optional_hud(input_args: list[str], dur: float, dest: Path) -> None:
        if hud_png is not None and hud_png.is_file():
            fc = f"[0:v:0]{base_vf}[bg];[bg][1:v]overlay=22:H-h-22,format=yuv420p[vout]"
            run_ffmpeg(
                [
                    "-y",
                    *input_args,
                    "-i", str(hud_png),
                    "-t", f"{dur:.4f}",
                    "-filter_complex", fc,
                    "-map", "[vout]",
                    "-an",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "22",
                    str(dest),
                ]
            )
        else:
            run_ffmpeg(
                [
                    "-y",
                    *input_args,
                    "-t", f"{dur:.4f}",
                    "-map", "0:v:0",
                    "-an",
                    "-vf", f"{base_vf},format=yuv420p",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "22",
                    str(dest),
                ]
            )

    if target_dur_sec > clip_dur_sec + 0.02:
        # Loop the short source slice cleanly if the MIDI note is longer than the clip
        tmp_slice = out_path.with_suffix(".slice.mp4")
        run_ffmpeg(
            [
                "-y",
                "-ss", f"{start_sec:.3f}",
                "-i", str(src_video),
                "-t", f"{clip_dur_sec:.3f}",
                "-map", "0:v:0",
                "-an",
                "-vf", (
                    f"scale={cfg.width}:{cfg.height}:force_original_aspect_ratio=decrease,"
                    f"pad={cfg.width}:{cfg.height}:(ow-iw)/2:(oh-ih)/2:color=black,"
                    f"fps={cfg.fps},format=yuv420p"
                ),
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "22",
                str(tmp_slice),
            ]
        )
        _encode_with_optional_hud(["-stream_loop", "-1", "-i", str(tmp_slice)], target_dur_sec, out_path)
        tmp_slice.unlink(missing_ok=True)
    else:
        _encode_with_optional_hud(["-ss", f"{start_sec:.3f}", "-i", str(src_video)], target_dur_sec, out_path)
    return out_path


def _render_black_segment(duration_sec: float, out_path: Path, cfg: RenderConfig) -> Path:
    """Generate a dark gap segment for rests between notes."""
    run_ffmpeg(
        [
            "-y",
            "-f", "lavfi",
            "-i", f"color=c=black:s={cfg.width}x{cfg.height}:r={cfg.fps}",
            "-t", f"{duration_sec:.4f}",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "28",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ]
    )
    return out_path


def render_song_video(
    matched_notes: list[MatchedNote],
    output_path: Path,
    cfg: RenderConfig | None = None,
    backing_track: Path | None = None,
    midi_path: Path | None = None,
    applied_transpose: int = 0,
    midi_start_sec: float = 0.0,
) -> Path:
    """Render the complete motorcycle melody video + audio to output_path."""
    cfg = cfg or RenderConfig()
    if not matched_notes:
        raise ValueError("Cannot render empty note list.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_duration = max(n.end_sec for n in matched_notes) + 0.15
    sr = cfg.audio_sample_rate
    total_samples = int(math.ceil(total_duration * sr))

    with tempfile.TemporaryDirectory(prefix="clipsynth_render_") as tmp_str:
        tmp_dir = Path(tmp_str)
        raw_cache: dict[str, np.ndarray] = {}
        shifted_cache: dict[tuple[str, int, int], np.ndarray] = {}

        # 1. Assemble sample-accurate melody audio
        print(f"Synthesizing audio for {len(matched_notes)} notes ({total_duration:.2f}s)...")
        mix = np.zeros(total_samples, dtype=np.float32)
        xfade_sec = max(0.0, cfg.crossfade_ms / 1000.0)

        for i, n in enumerate(matched_notes):
            y_shift = _get_shifted_audio(
                n.clip, n.semitone_shift, n.target_midi, tmp_dir, sr, raw_cache, shifted_cache, cfg
            )
            # Bridge short gaps smoothly so notes don't chop into harsh silence
            eff_end = n.end_sec
            if i + 1 < len(matched_notes):
                next_start = matched_notes[i + 1].start_sec
                gap = next_start - n.end_sec
                if 0.0 <= gap <= cfg.legato_gap_sec:
                    eff_end = next_start + xfade_sec
                elif gap > cfg.legato_gap_sec:
                    # Gentle natural tail into longer pauses
                    eff_end = min(next_start, n.end_sec + 0.12)
                else:
                    eff_end = next_start + xfade_sec

            start_idx = int(round(n.start_sec * sr))
            dur_samples = max(1, int(round((eff_end - n.start_sec) * sr)))
            end_idx = min(total_samples, start_idx + dur_samples)
            actual_len = end_idx - start_idx
            if actual_len <= 0:
                continue

            seg = _fit_and_fade_audio(y_shift, actual_len, sr, cfg.fade_ms)
            # Normalize the exact trimmed/looped slice that actually plays (then re-apply gentle fades)
            seg = _normalize_note_loudness(seg, sr, target_loudness=0.28)
            fade_samples = min(int(round(sr * (cfg.fade_ms / 1000.0))), len(seg) // 2)
            if fade_samples > 1:
                ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
                seg[:fade_samples] *= ramp
                seg[-fade_samples:] *= ramp[::-1]
            vel_gain = 0.85 + 0.15 * (max(1, min(127, n.velocity)) / 127.0)
            mix[start_idx:end_idx] += seg * vel_gain * cfg.clip_volume

        # Optional external backing track OR synthesized in-key MIDI backing track
        if backing_track is not None and backing_track.exists():
            print(f"Mixing backing track: {backing_track.name}")
            backing_wav = tmp_dir / "backing.wav"
            extract_audio_wav(backing_track, backing_wav, sample_rate=sr, highpass_hz=None)
            yb, _ = sf.read(str(backing_wav), dtype="float32")
            if yb.ndim > 1:
                yb = np.mean(yb, axis=1)
            n_copy = min(len(yb), total_samples)
            mix[:n_copy] += yb[:n_copy] * cfg.backing_volume
        elif cfg.midi_backing and midi_path is not None and midi_path.exists():
            print("Synthesizing soft in-key MIDI backing track...")
            yb = synthesize_midi_backing(
                midi_path,
                total_duration_sec=total_duration,
                sr=sr,
                key_shift_semitones=applied_transpose,
                start_sec=midi_start_sec,
            )
            n_copy = min(len(yb), total_samples)
            mix[:n_copy] += yb[:n_copy] * cfg.midi_backing_volume

        # Gentle peak normalization
        peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
        if peak > 0.95:
            mix = mix * (0.95 / peak)

        final_wav = tmp_dir / "final_audio.wav"
        sf.write(str(final_wav), mix, sr, subtype="PCM_16")

        # 2. Pre-generate glassmorphism Note + Live Piano HUD overlays (1 cached PNG per unique note)
        hud_cache: dict[int, Path] = {}
        if cfg.show_note_hud:
            song_min = min(n.target_midi for n in matched_notes)
            song_max = max(n.target_midi for n in matched_notes)
            for midi_val in sorted({n.target_midi for n in matched_notes}):
                hud_path = tmp_dir / f"hud_{midi_val}.png"
                hud_cache[midi_val] = render_note_hud_png(midi_val, song_min, song_max, hud_path)

        # 3. Build synchronized video segments (continuous bike cuts with no jarring black flashes)
        print("Cutting and stitching synchronized video clips...")
        timeline_files: list[Path] = []
        cursor = 0.0
        seg_idx = 0

        for i, n in enumerate(matched_notes):
            gap = n.start_sec - cursor
            if gap > 0.035 and not cfg.no_black_gaps:
                seg_idx += 1
                gap_file = tmp_dir / f"seg_{seg_idx:05d}_gap.mp4"
                _render_black_segment(gap, gap_file, cfg)
                timeline_files.append(gap_file)
                cursor += gap

            # When no_black_gaps is True, extend this clip cleanly right up to the next note's start
            if cfg.no_black_gaps:
                if i + 1 < len(matched_notes):
                    target_end = matched_notes[i + 1].start_sec
                else:
                    target_end = total_duration
            else:
                target_end = n.end_sec

            seg_idx += 1
            note_dur = max(0.04, target_end - cursor)
            note_file = tmp_dir / f"seg_{seg_idx:05d}_note.mp4"
            _render_video_segment(
                src_video=_pick_media_source(n.clip, cfg),
                start_sec=float(n.clip["start_sec"]),
                clip_dur_sec=float(n.clip["duration_sec"]),
                target_dur_sec=note_dur,
                out_path=note_file,
                cfg=cfg,
                hud_png=hud_cache.get(n.target_midi),
            )
            timeline_files.append(note_file)
            cursor += note_dur

        if total_duration - cursor > 0.04 and not cfg.no_black_gaps:
            seg_idx += 1
            tail_file = tmp_dir / f"seg_{seg_idx:05d}_tail.mp4"
            _render_black_segment(total_duration - cursor, tail_file, cfg)
            timeline_files.append(tail_file)

        # 3. Concatenate video segments and mux with our sample-accurate WAV audio
        concat_list = tmp_dir / "concat.txt"
        with concat_list.open("w", encoding="utf-8") as f:
            for p in timeline_files:
                # Escape single quotes for ffmpeg concat demuxer
                escaped = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        print(f"Muxing final video -> {output_path}")
        run_ffmpeg(
            [
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", str(concat_list),
                "-i", str(final_wav),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:v", "libx264",
                "-preset", "fast",
                "-crf", "20",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac",
                "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                str(output_path),
            ]
        )

    print(f"Done! Rendered video saved to: {output_path}")
    return output_path
