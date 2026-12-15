"""FFmpeg discovery and media helper utilities (auto-falls back to imageio-ffmpeg)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".3gp"}
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")


def get_ffmpeg_exe() -> str:
    """Return path to an ffmpeg executable (system PATH or imageio-ffmpeg bundle)."""
    env_path = os.environ.get("FFMPEG_BINARY")
    if env_path and Path(env_path).is_file():
        return env_path

    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg

    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass

    raise RuntimeError(
        "FFmpeg was not found on PATH and imageio-ffmpeg is not installed. "
        "Run `pip install imageio-ffmpeg` or install FFmpeg."
    )


def run_ffmpeg(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run an ffmpeg command with quiet logging."""
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed (exit {result.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR: {result.stderr.strip()}"
        )
    return result


def get_video_duration(video_path: Path) -> float | None:
    """Fast metadata probe to get video duration in seconds without decoding."""
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-i", str(video_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    m = _DURATION_RE.search(result.stderr)
    if not m:
        return None
    hours, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hours * 3600.0 + mins * 60.0 + secs


def find_lrf_proxy(video_path: Path) -> Path | None:
    """Return sibling DJI .LRF proxy file if present (same audio/timeline, ~10x smaller)."""
    for ext in (".LRF", ".lrf"):
        cand = video_path.with_suffix(ext)
        if cand.is_file():
            return cand
    return None


def extract_audio_wav(
    video_path: Path,
    wav_path: Path,
    sample_rate: int = 16000,
    highpass_hz: float | None = 100.0,
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> Path:
    """Extract mono WAV audio from a video file, optionally trimming and high-pass filtering."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    af_filters: list[str] = []
    if highpass_hz and highpass_hz > 0:
        af_filters.append(f"highpass=f={highpass_hz:.1f}")

    args = ["-y"]
    if start_sec is not None and start_sec > 0:
        args += ["-ss", f"{start_sec:.3f}"]
    args += ["-i", str(video_path)]
    if duration_sec is not None and duration_sec > 0:
        args += ["-t", f"{duration_sec:.3f}"]
    args += ["-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate)]
    if af_filters:
        args += ["-af", ",".join(af_filters)]
    args += ["-c:a", "pcm_s16le", str(wav_path)]
    run_ffmpeg(args)
    return wav_path


def cut_preview_clip(
    video_path: Path,
    out_path: Path,
    start_sec: float,
    duration_sec: float,
    width: int = 640,
    fps: int = 30,
) -> Path:
    """Cut a lightweight web-playable MP4 preview clip for the validation UI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", str(video_path),
        "-t", f"{duration_sec:.3f}",
        "-map", "0:v:0",
        "-map", "0:a:0",
        "-vf", f"scale='min({width},iw)':-2,fps={fps}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    run_ffmpeg(args)
    return out_path


def find_videos(path: Path) -> list[Path]:
    """Return a single video file or recursively find supported video files in a folder."""
    if not path.exists():
        return []
    if path.is_file():
        return [path] if path.suffix.lower() in VIDEO_EXTENSIONS else []
    videos = [
        p for p in sorted(path.rglob("*"))
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return videos
