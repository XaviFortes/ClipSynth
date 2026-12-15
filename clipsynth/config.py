"""Default extraction and rendering configuration."""

from dataclasses import dataclass


@dataclass
class ExtractConfig:
    """Parameters for scanning videos and filtering candidate pitched clips."""

    # Audio extraction & pre-filtering
    sample_rate: int = 16000
    highpass_hz: float = 100.0    # Reduces low-end rumble and wind noise
    skip_start_sec: float = 30.0  # Skip first N seconds of each video
    skip_end_sec: float = 30.0    # Skip last N seconds of each video
    use_lrf_proxy: bool = True    # Use sibling .LRF proxy (e.g. DJI) for faster read-only scans

    # Pitch detection range (C2 ~ 65 Hz to D6 ~ 1200 Hz)
    fmin_hz: float = 65.0
    fmax_hz: float = 1200.0

    # Candidate windowing
    window_sec: float = 0.45
    hop_sec: float = 0.20
    min_gap_sec: float = 0.35
    max_candidates_per_video: int = 36
    max_per_note_per_video: int = 3

    # Thresholds for real-world noisy audio
    min_rms: float = 0.015
    min_voiced_ratio: float = 0.40
    max_pitch_std_semitones: float = 2.8
    min_harmonic_ratio: float = 0.22

    # Preview clip settings for the local web UI
    preview_width: int = 640
    preview_fps: int = 30


@dataclass
class RenderConfig:
    """Parameters for MIDI matching and final video rendering."""

    width: int = 1280
    height: int = 720
    fps: int = 30
    audio_sample_rate: int = 44100
    fade_ms: float = 18.0
    crossfade_ms: float = 20.0
    legato_gap_sec: float = 0.45
    no_black_gaps: bool = True
    tune_cents: bool = True
    harmonic_eq: bool = True
    midi_backing: bool = True
    midi_backing_volume: float = 0.25
    beat_zoom: bool = True
    show_note_hud: bool = True
    min_note_sec: float = 0.08
    max_pitch_shift_semitones: float = 12.0
    auto_transpose: bool = True
    backing_volume: float = 0.35
    clip_volume: float = 1.0
    prefer_variety: bool = True
