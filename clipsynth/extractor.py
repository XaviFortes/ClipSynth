"""Extract audio from source videos, detect pitched segments, and generate previews."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, filtfilt
import soundfile as sf

from .config import ExtractConfig
from .ffmpeg_utils import (
    cut_preview_clip,
    extract_audio_wav,
    find_lrf_proxy,
    find_videos,
    get_video_duration,
)
from .library import load_library, save_library
from .music_utils import hz_to_midi_float, hz_to_note_info


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_")
    return slug[:32] or "clip"


def _scan_audio_chunk(
    y: np.ndarray,
    sr: int,
    chunk_offset_sec: float,
    global_peak: float,
    cfg: ExtractConfig,
    fmin_override: float | None = None,
    fmax_override: float | None = None,
    ignore_floor_hz: float = 0.0,
) -> list[dict[str, Any]]:
    """Run pitch + tonality windowing on a single audio chunk."""
    hop_length = 512
    frame_length = 2048
    fmin = fmin_override if fmin_override is not None else cfg.fmin_hz
    fmax = fmax_override if fmax_override is not None else cfg.fmax_hz

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    if float(np.max(rms)) < cfg.min_rms:
        return []

    flatness = librosa.feature.spectral_flatness(
        y=y, n_fft=frame_length, hop_length=hop_length
    )[0]
    tonality = 1.0 - np.clip(flatness, 0.0, 1.0)

    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )

    n_frames = min(len(f0), len(rms), len(tonality))
    f0 = f0[:n_frames]
    voiced_flag = voiced_flag[:n_frames]
    voiced_prob = voiced_prob[:n_frames]
    rms = rms[:n_frames]
    tonality = tonality[:n_frames]

    frames_per_sec = sr / hop_length
    win_frames = max(4, int(round(cfg.window_sec * frames_per_sec)))
    hop_frames = max(1, int(round(cfg.hop_sec * frames_per_sec)))

    candidates: list[dict[str, Any]] = []
    for start_f in range(0, max(1, n_frames - win_frames + 1), hop_frames):
        end_f = start_f + win_frames
        win_rms = float(np.mean(rms[start_f:end_f]))
        if win_rms < cfg.min_rms:
            continue

        win_tonality = float(np.median(tonality[start_f:end_f]))
        if win_tonality < cfg.min_harmonic_ratio:
            continue

        win_f0 = f0[start_f:end_f]
        win_voiced = voiced_flag[start_f:end_f] & np.isfinite(win_f0) & (win_f0 > 0)
        if ignore_floor_hz > 0.0:
            win_voiced = win_voiced & (win_f0 > ignore_floor_hz)
        voiced_ratio = float(np.mean(win_voiced))
        if voiced_ratio < cfg.min_voiced_ratio:
            continue

        valid_hz = win_f0[win_voiced]
        midi_vals = np.array([hz_to_midi_float(float(h)) for h in valid_hz], dtype=np.float64)

        pitch_std = float(np.std(midi_vals))
        if pitch_std > cfg.max_pitch_std_semitones:
            continue

        median_hz = float(np.median(valid_hz))
        midi_int, note_name, cents = hz_to_note_info(median_hz)
        mean_vprob = float(np.nanmean(voiced_prob[start_f:end_f]))

        stability_score = max(0.0, 1.0 - (pitch_std / max(cfg.max_pitch_std_semitones, 0.1)))
        loudness_score = min(1.0, win_rms / max(global_peak * 0.6, 1e-4))
        score = (
            0.35 * stability_score
            + 0.30 * voiced_ratio
            + 0.20 * win_tonality
            + 0.15 * loudness_score
        )

        start_sec = chunk_offset_sec + (start_f / frames_per_sec)
        candidates.append(
            {
                "start_sec": round(start_sec, 3),
                "duration_sec": round(cfg.window_sec, 3),
                "detected_hz": round(median_hz, 2),
                "detected_midi": midi_int,
                "detected_note": note_name,
                "cents_offset": cents,
                "midi_note": midi_int,
                "note_name": note_name,
                "pitch_std_semitones": round(pitch_std, 2),
                "voiced_ratio": round(voiced_ratio, 2),
                "voiced_prob": round(mean_vprob, 2),
                "tonality": round(win_tonality, 2),
                "rms": round(win_rms, 4),
                "score": round(score, 3),
            }
        )
    return candidates


def analyze_video(
    video_path: Path,
    workspace: Path,
    cfg: ExtractConfig,
) -> list[dict[str, Any]]:
    """Extract audio from one video (read-only), find pitched candidates, and cut previews."""
    tmp_dir = workspace / "tmp"
    previews_dir = workspace / "previews"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    previews_dir.mkdir(parents=True, exist_ok=True)

    # Use sibling DJI .LRF proxy for 10x faster read-only scan/preview if present
    proxy = find_lrf_proxy(video_path) if cfg.use_lrf_proxy else None
    read_source = proxy if proxy is not None else video_path

    total_vid_dur = get_video_duration(read_source)
    skip_start = max(0.0, float(cfg.skip_start_sec))
    skip_end = max(0.0, float(cfg.skip_end_sec))

    if total_vid_dur is not None:
        usable_dur = total_vid_dur - skip_start - skip_end
        if usable_dur < cfg.window_sec:
            print(
                f"   -> Skipping (duration {total_vid_dur:.1f}s too short after "
                f"skipping first {skip_start:.0f}s & last {skip_end:.0f}s)."
            )
            return []
    else:
        usable_dur = None

    vid_hash = hashlib.md5(str(video_path.resolve()).encode("utf-8")).hexdigest()[:8]
    slug = _safe_slug(video_path.stem)
    wav_path = tmp_dir / f"{slug}_{vid_hash}.wav"

    if proxy is not None:
        print(f"   -> Using sibling LRF proxy ({proxy.name}) for fast read-only scan...")

    extract_audio_wav(
        video_path=read_source,
        wav_path=wav_path,
        sample_rate=cfg.sample_rate,
        highpass_hz=cfg.highpass_hz,
        start_sec=skip_start if skip_start > 0 else None,
        duration_sec=usable_dur,
    )

    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)

    audio_dur = len(y) / sr
    if audio_dur < cfg.window_sec:
        wav_path.unlink(missing_ok=True)
        return []

    global_peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if global_peak < cfg.min_rms:
        wav_path.unlink(missing_ok=True)
        return []

    # Process in 60-second chunks (dual-band: full band + 250 Hz high-pass anti-wind band)
    chunk_sec = 60.0
    chunk_samples = int(chunk_sec * sr)
    raw_candidates: list[dict[str, Any]] = []
    n_chunks = max(1, int(np.ceil(len(y) / chunk_samples)))

    nyq = 0.5 * sr
    b_hi, a_hi = butter(3, min(250.0 / nyq, 0.9), btype="high")

    for ci in range(n_chunks):
        s_idx = ci * chunk_samples
        e_idx = min(len(y), s_idx + chunk_samples)
        chunk = y[s_idx:e_idx]
        if len(chunk) < int(cfg.window_sec * sr):
            continue
        chunk_offset = skip_start + (s_idx / sr)
        if cfg.fmin_hz >= 250.0:
            # Focused high-pitch scan: high-pass near fmin_hz and ignore floor-clamped frames
            hp_cut = max(100.0, cfg.fmin_hz * 0.92)
            b_custom, a_custom = butter(3, min(hp_cut / nyq, 0.9), btype="high")
            hi_chunk = filtfilt(b_custom, a_custom, chunk.astype(np.float64)).astype(np.float32) if len(chunk) > 32 else chunk
            raw_candidates.extend(
                _scan_audio_chunk(
                    hi_chunk,
                    sr,
                    chunk_offset,
                    global_peak,
                    cfg,
                    fmin_override=cfg.fmin_hz,
                    fmax_override=max(2400.0, cfg.fmax_hz),
                    ignore_floor_hz=cfg.fmin_hz * 1.04,
                )
            )
        else:
            # Pass 1: standard band (catches low & mid notes)
            raw_candidates.extend(_scan_audio_chunk(chunk, sr, chunk_offset, global_peak, cfg))
            # Pass 2: high-pass band > 250 Hz (cuts wind buffeting so high-pitched / high-RPM notes register)
            if len(chunk) > 32:
                hi_chunk = filtfilt(b_hi, a_hi, chunk.astype(np.float64)).astype(np.float32)
                raw_candidates.extend(
                    _scan_audio_chunk(
                        hi_chunk,
                        sr,
                        chunk_offset,
                        global_peak,
                        cfg,
                        fmin_override=250.0,
                        fmax_override=max(1800.0, cfg.fmax_hz),
                        ignore_floor_hz=260.0,
                    )
                )

    # Pitch-diverse non-maximum suppression:
    # Spread picks across all detected notes so steady low-RPM cruising doesn't crowd out high-RPM revs!
    by_note: dict[int, list[dict[str, Any]]] = {}
    for cand in raw_candidates:
        by_note.setdefault(int(cand["detected_midi"]), []).append(cand)
    for note_list in by_note.values():
        note_list.sort(key=lambda c: c["score"], reverse=True)

    selected: list[dict[str, Any]] = []
    # Round-robin across notes (highest notes first on each round to favor exciting high-RPM revs too)
    sorted_notes = sorted(by_note.keys(), reverse=True)
    for rank in range(cfg.max_per_note_per_video):
        for midi_n in sorted_notes:
            if len(selected) >= cfg.max_candidates_per_video:
                break
            for cand in by_note[midi_n]:
                if cand.get("_used"):
                    continue
                too_close = any(
                    abs(cand["start_sec"] - kept["start_sec"]) < (cfg.window_sec * 0.6 + cfg.min_gap_sec)
                    for kept in selected
                )
                if not too_close:
                    cand["_used"] = True
                    selected.append(cand)
                    break
        if len(selected) >= cfg.max_candidates_per_video:
            break

    for cand in selected:
        cand.pop("_used", None)

    # Sort chronologically for a nicer validation experience
    selected.sort(key=lambda c: c["start_sec"])

    clips: list[dict[str, Any]] = []
    for cand in selected:
        ts_tag = int(round(cand["start_sec"] * 100))
        clip_id = f"{slug}_{vid_hash}_t{ts_tag:06d}"
        preview_filename = f"{clip_id}.mp4"
        preview_path = previews_dir / preview_filename

        cut_preview_clip(
            video_path=read_source,
            out_path=preview_path,
            start_sec=cand["start_sec"],
            duration_sec=cand["duration_sec"],
            width=cfg.preview_width,
            fps=cfg.preview_fps,
        )

        clips.append(
            {
                "id": clip_id,
                "source_video": str(video_path.resolve()),
                "proxy_video": str(proxy.resolve()) if proxy is not None else None,
                "source_name": video_path.name,
                "preview_file": preview_filename,
                "status": "pending",
                **cand,
            }
        )

    wav_path.unlink(missing_ok=True)
    return clips


def extract_folder(
    videos_dir: Path,
    workspace: Path,
    cfg: ExtractConfig | None = None,
    force: bool = False,
    rescan: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Scan videos in videos_dir (read-only), extract candidate clips, and update library.json."""
    cfg = cfg or ExtractConfig()
    videos = find_videos(videos_dir)
    if not videos:
        print(f"No videos found in {videos_dir}")
        return load_library(workspace)

    lib = load_library(workspace)
    scanned_set = set(lib.get("scanned_videos", []))

    if force:
        lib["scanned_videos"] = []
        lib["clips"] = []
        scanned_set = set()

    total_new = 0
    processed_new = 0
    for i, video in enumerate(videos, start=1):
        if limit is not None and processed_new >= limit:
            print(f"Reached --limit {limit} videos for this run (re-run without --force to continue).")
            break

        resolved = str(video.resolve())
        if resolved in scanned_set and not rescan:
            print(f"[{i}/{len(videos)}] Skipping already scanned: {video.name}")
            continue

        print(f"[{i}/{len(videos)}] Analyzing {video.name}...", flush=True)
        clips = analyze_video(video, workspace, cfg)
        if rescan:
            # Keep existing validated clips untouched; only append newly discovered timestamps
            existing_times = [
                float(c["start_sec"])
                for c in lib["clips"]
                if c.get("source_video") == resolved
            ]
            existing_ids = {c["id"] for c in lib["clips"]}
            fresh: list[dict[str, Any]] = []
            for c in clips:
                if any(abs(float(c["start_sec"]) - t) < 0.5 for t in existing_times):
                    continue
                # Ensure unique ID if rescanning
                while c["id"] in existing_ids:
                    c["id"] = c["id"] + "_r"
                existing_ids.add(c["id"])
                fresh.append(c)
            clips = fresh

        print(f"   -> Found {len(clips)} new candidate clips.", flush=True)
        lib["clips"].extend(clips)
        if resolved not in scanned_set:
            lib["scanned_videos"].append(resolved)
            scanned_set.add(resolved)
        total_new += len(clips)
        processed_new += 1
        save_library(workspace, lib)

    print(f"Done! Added {total_new} new candidate clips (total in library: {len(lib['clips'])}).")
    return lib
