"""Command-line interface for ClipSynth."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import ExtractConfig, RenderConfig
from .demo import generate_demo_assets
from .extractor import extract_folder
from .library import get_kept_clips, load_library, save_library
from .midi_matcher import extract_melody_notes, inspect_midi, match_notes_to_clips
from .music_utils import midi_to_note_name, note_name_to_midi
from .renderer import render_song_video
from .validator_app import run_validator


def _cmd_extract(args: argparse.Namespace) -> None:
    cfg = ExtractConfig(
        highpass_hz=args.highpass,
        fmin_hz=args.min_hz,
        fmax_hz=args.max_hz,
        skip_start_sec=args.skip_start,
        skip_end_sec=args.skip_end,
        use_lrf_proxy=not args.no_lrf_proxy,
        window_sec=args.window,
        hop_sec=args.hop,
        max_pitch_std_semitones=args.wobble,
        min_voiced_ratio=args.min_voiced,
        min_harmonic_ratio=args.min_tonality,
        max_candidates_per_video=args.max_per_video,
    )
    extract_folder(
        videos_dir=Path(args.videos),
        workspace=Path(args.workspace),
        cfg=cfg,
        force=args.force,
        rescan=args.rescan,
        limit=args.limit,
    )


def _cmd_validate(args: argparse.Namespace) -> None:
    run_validator(workspace=Path(args.workspace), host=args.host, port=args.port)


def _cmd_approve_all(args: argparse.Namespace) -> None:
    """Convenience helper to mark all pending clips as kept (useful for quick tests)."""
    ws = Path(args.workspace)
    lib = load_library(ws)
    count = 0
    for c in lib["clips"]:
        if c.get("status") == "pending":
            c["status"] = "kept"
            count += 1
    save_library(ws, lib)
    print(f"Marked {count} pending clips as 'kept'.")


def _cmd_inspect_midi(args: argparse.Namespace) -> None:
    tracks = inspect_midi(Path(args.midi))
    print(f"\nTracks in {args.midi}:")
    print(f"{'Idx':>3}  {'Name':<24}  {'Notes':>5}  {'Range':<11}  {'Dur(s)':>6}  {'Drums'}")
    print("-" * 68)
    for t in tracks:
        rng = f"{t['min_note']}..{t['max_note']}" if t["note_count"] else "-"
        print(
            f"{t['track_index']:>3}  {t['name'][:24]:<24}  {t['note_count']:>5}  "
            f"{rng:<11}  {t['duration_sec']:>6.1f}  {'yes' if t['is_drums'] else 'no'}"
        )


def _cmd_render(args: argparse.Namespace) -> None:
    ws = Path(args.workspace)
    kept = get_kept_clips(ws)
    if not kept:
        raise SystemExit(
            "No verified ('kept') clips found in workspace/library.json.\n"
            "Run `python -m clipsynth validate` first to review and keep clips."
        )

    cfg = RenderConfig(
        width=args.width,
        height=args.height,
        fps=args.fps,
        fade_ms=args.fade_ms,
        legato_gap_sec=args.legato_gap,
        no_black_gaps=not args.allow_black_gaps,
        tune_cents=not args.no_tune_cents,
        harmonic_eq=not args.no_eq,
        midi_backing=not args.no_midi_backing,
        midi_backing_volume=args.midi_backing_volume,
        beat_zoom=not args.no_beat_zoom,
        show_note_hud=not args.no_hud,
        max_pitch_shift_semitones=args.max_shift,
        auto_transpose=not args.no_auto_transpose,
        backing_volume=args.backing_volume,
    )

    min_midi = note_name_to_midi(args.min_note) if args.min_note else None
    max_midi = note_name_to_midi(args.max_note) if args.max_note else None

    notes, chosen_track = extract_melody_notes(
        Path(args.midi),
        track_index=args.track,
        min_note_sec=cfg.min_note_sec,
        start_sec=args.start_seconds,
        max_duration_sec=args.max_seconds,
        min_midi=min_midi,
        max_midi=max_midi,
    )
    print(f"Using MIDI track #{chosen_track} ({len(notes)} melody notes).")

    matched, applied_shift, used_seed = match_notes_to_clips(
        notes,
        kept,
        cfg,
        transpose_semitones=args.transpose,
        seed=args.seed,
    )
    shifts = [abs(m.semitone_shift) for m in matched]
    avg_shift = sum(shifts) / len(shifts)
    max_used = max(shifts)
    print(
        f"Matched {len(matched)} notes using {len(kept)} verified clips "
        f"(seed: {used_seed}, transpose: {applied_shift:+d} st, avg clip shift: {avg_shift:.1f} st, max: {max_used} st)."
    )

    if args.verbose:
        for i, m in enumerate(matched[:20], start=1):
            print(
                f"  {i:02d}. {m.start_sec:5.2f}s-{m.end_sec:5.2f}s "
                f"target={midi_to_note_name(m.target_midi):<3} <- "
                f"{m.clip['id']} ({m.clip['note_name']}, shift {m.semitone_shift:+d} st)"
            )
        if len(matched) > 20:
            print(f"  ... ({len(matched) - 20} more notes)")

    backing = Path(args.backing) if args.backing else None
    render_song_video(
        matched,
        Path(args.output),
        cfg=cfg,
        backing_track=backing,
        midi_path=Path(args.midi),
        applied_transpose=applied_shift,
        midi_start_sec=args.start_seconds,
    )
    print(f"Seed used: {used_seed}  (re-run with `--seed {used_seed}` to reproduce this exact video)")


def _cmd_demo(args: argparse.Namespace) -> None:
    videos, midi_path = generate_demo_assets(Path(args.videos), Path(args.songs))
    print(f"Created {len(videos)} demo videos in {args.videos}:")
    for v in videos:
        print(f"  - {v.name}")
    print(f"Created demo MIDI song: {midi_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipsynth",
        description="ClipSynth - Turn a folder of video clips into a MIDI-playable video synthesizer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # extract
    p_ext = sub.add_parser("extract", help="Scan videos and detect pitched candidate clips")
    p_ext.add_argument("--videos", default="videos", help="Video file or folder (default: videos)")
    p_ext.add_argument("--workspace", default="workspace", help="Workspace folder (default: workspace)")
    p_ext.add_argument("--highpass", type=float, default=100.0, help="High-pass filter Hz to reduce low-end rumble")
    p_ext.add_argument("--min-hz", type=float, default=65.0, help="Min pitch Hz to detect (e.g. 450 to hunt only high notes C5+)")
    p_ext.add_argument("--max-hz", type=float, default=1200.0, help="Max pitch Hz to detect (default: 1200)")
    p_ext.add_argument("--skip-start", type=float, default=30.0, help="Skip first N seconds of each video (default: 30)")
    p_ext.add_argument("--skip-end", type=float, default=30.0, help="Skip last N seconds of each video (default: 30)")
    p_ext.add_argument("--no-lrf-proxy", action="store_true", help="Always read full MP4 instead of sibling .LRF proxy")
    p_ext.add_argument("--limit", type=int, default=None, help="Max number of new videos to scan in this run")
    p_ext.add_argument("--window", type=float, default=0.45, help="Candidate clip window length in seconds")
    p_ext.add_argument("--hop", type=float, default=0.20, help="Sliding window step in seconds")
    p_ext.add_argument(
        "--wobble",
        type=float,
        default=2.8,
        help="Max allowed pitch std-dev in semitones (higher = more forgiving for unsteady pitch)",
    )
    p_ext.add_argument("--min-voiced", type=float, default=0.40, help="Min voiced frame ratio (0..1)")
    p_ext.add_argument("--min-tonality", type=float, default=0.22, help="Min tonality (0..1, filters broadband noise)")
    p_ext.add_argument("--max-per-video", type=int, default=36, help="Max candidate clips per video")
    p_ext.add_argument("--force", action="store_true", help="Rescan all videos and reset library.json")
    p_ext.add_argument("--rescan", action="store_true", help="Rescan already-scanned videos and append new clips without erasing kept ones")
    p_ext.set_defaults(func=_cmd_extract)

    # validate / studio
    p_val = sub.add_parser("validate", aliases=["studio"], help="Launch local web UI for clip validation and rendering")
    p_val.add_argument("--workspace", default="workspace", help="Workspace folder (default: workspace)")
    p_val.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_val.add_argument("--port", type=int, default=5050, help="Port (default: 5050)")
    p_val.set_defaults(func=_cmd_validate)

    # approve-all
    p_app = sub.add_parser("approve-all", help="Mark all pending clips as kept (quick testing)")
    p_app.add_argument("--workspace", default="workspace", help="Workspace folder (default: workspace)")
    p_app.set_defaults(func=_cmd_approve_all)

    # inspect-midi
    p_mid = sub.add_parser("inspect-midi", help="List tracks and note ranges inside a .mid file")
    p_mid.add_argument("midi", help="Path to .mid file")
    p_mid.set_defaults(func=_cmd_inspect_midi)

    # render
    p_ren = sub.add_parser("render", help="Match a MIDI melody to kept clips and render final video")
    p_ren.add_argument("midi", help="Path to .mid file")
    p_ren.add_argument("--workspace", default="workspace", help="Workspace folder (default: workspace)")
    p_ren.add_argument("--output", default="output/clipsynth_out.mp4", help="Output MP4 path")
    p_ren.add_argument("--track", type=int, default=None, help="MIDI track index (auto-picks melody if omitted)")
    p_ren.add_argument("--min-note", default=None, help="Ignore MIDI notes below this note (e.g. G5 to skip bass)")
    p_ren.add_argument("--max-note", default=None, help="Ignore MIDI notes above this note")
    p_ren.add_argument("--transpose", type=int, default=None, help="Manual song transpose in semitones")
    p_ren.add_argument("--no-auto-transpose", action="store_true", help="Disable auto octave-fitting to library range")
    p_ren.add_argument("--max-shift", type=float, default=12.0, help="Max semitones to pitch-shift a clip")
    p_ren.add_argument("--seed", type=int, default=None, help="Random seed for clip selection (auto-generated if omitted)")
    p_ren.add_argument("--fade-ms", type=float, default=18.0, help="Audio fade-in/out ms to prevent pops")
    p_ren.add_argument("--legato-gap", type=float, default=0.45, help="Bridge audio smoothly across gaps up to N seconds")
    p_ren.add_argument("--allow-black-gaps", action="store_true", help="Show black frames during rests instead of holding video")
    p_ren.add_argument("--no-tune-cents", action="store_true", help="Disable fine cents auto-tuning per clip")
    p_ren.add_argument("--no-eq", action="store_true", help="Disable harmonic resonant EQ boost")
    p_ren.add_argument("--no-midi-backing", action="store_true", help="Disable soft synthesized MIDI backing track")
    p_ren.add_argument("--midi-backing-volume", type=float, default=0.25, help="Synthesized MIDI backing volume (0..1)")
    p_ren.add_argument("--no-beat-zoom", action="store_true", help="Disable subtle zoom punch on each note hit")
    p_ren.add_argument("--no-hud", action="store_true", help="Hide the note & piano HUD overlay")
    p_ren.add_argument("--backing", default=None, help="Optional external backing audio (MP3/WAV)")
    p_ren.add_argument("--backing-volume", type=float, default=0.35, help="External backing track volume (0..1)")
    p_ren.add_argument("--start-seconds", type=float, default=0.0, help="Start rendering from this timestamp in the MIDI (s)")
    p_ren.add_argument("--max-seconds", type=float, default=None, help="Limit render length in seconds (e.g. 15 or 30)")
    p_ren.add_argument("--width", type=int, default=1280, help="Output video width")
    p_ren.add_argument("--height", type=int, default=720, help="Output video height")
    p_ren.add_argument("--fps", type=int, default=30, help="Output video FPS")
    p_ren.add_argument("--verbose", action="store_true", help="Print note-to-clip match details")
    p_ren.set_defaults(func=_cmd_render)

    # demo
    p_demo = sub.add_parser("demo", help="Generate synthetic demo videos and a test MIDI song")
    p_demo.add_argument("--videos", default="videos", help="Output folder for demo videos")
    p_demo.add_argument("--songs", default="songs", help="Output folder for demo MIDI")
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
