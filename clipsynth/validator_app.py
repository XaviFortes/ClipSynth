"""Step 2 & Render Studio: Local Flask web UI for clip validation + interactive MIDI rendering."""

from __future__ import annotations

import re
import threading
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_from_directory

from .config import RenderConfig
from .library import get_kept_clips, load_library, update_clip
from .midi_matcher import extract_melody_notes, inspect_midi, match_notes_to_clips
from .music_utils import midi_to_hz, midi_to_note_name, note_name_to_midi
from .renderer import render_song_video


def _safe_filename(name: str, default_ext: str = ".mp4") -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem).strip("._") or "clipsynth_out"
    ext = Path(name).suffix.lower() or default_ext
    if ext != default_ext:
        ext = default_ext
    return f"{stem}{ext}"


def create_app(
    workspace: Path,
    songs_dir: Path | None = None,
    output_dir: Path | None = None,
) -> Flask:
    workspace = workspace.resolve()
    project_root = workspace.parent
    songs_dir = (songs_dir or (project_root / "songs")).resolve()
    output_dir = (output_dir or (project_root / "output")).resolve()
    previews_dir = workspace / "previews"
    template_dir = Path(__file__).parent / "templates"

    songs_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    app = Flask(__name__, template_folder=str(template_dir))
    render_jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()

    @app.route("/")
    def index() -> str:
        return render_template("validator.html")

    # ---------------- Clip Validator API ----------------

    @app.route("/api/clips", methods=["GET"])
    def api_list_clips() -> Any:
        lib = load_library(workspace)
        clips = lib.get("clips", [])
        counts = {"pending": 0, "kept": 0, "rejected": 0}
        kept_notes: dict[str, int] = {}
        for c in clips:
            st = c.get("status", "pending")
            if st in counts:
                counts[st] += 1
            if st == "kept":
                note = c.get("note_name", "?")
                kept_notes[note] = kept_notes.get(note, 0) + 1
        return jsonify({"clips": clips, "counts": counts, "kept_notes": kept_notes})

    @app.route("/api/clips/<clip_id>", methods=["POST"])
    def api_update_clip(clip_id: str) -> Any:
        payload = request.get_json(force=True, silent=True) or {}
        status = payload.get("status")
        midi_note = payload.get("midi_note")
        note_name = payload.get("note_name")

        if midi_note is None and note_name:
            try:
                midi_note = note_name_to_midi(str(note_name))
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400

        if midi_note is not None:
            midi_note = max(21, min(108, int(midi_note)))

        try:
            updated = update_clip(
                workspace,
                clip_id,
                status=status,
                midi_note=midi_note,
            )
        except (KeyError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        updated["note_hz"] = round(midi_to_hz(updated["midi_note"]), 2)
        updated["note_name"] = midi_to_note_name(updated["midi_note"])
        return jsonify({"clip": updated})

    @app.route("/previews/<path:filename>")
    def serve_preview(filename: str) -> Any:
        return send_from_directory(str(previews_dir), filename)

    # ---------------- Render Studio API ----------------

    @app.route("/api/songs", methods=["GET"])
    def api_list_songs() -> Any:
        songs = sorted(
            [
                p.name
                for p in songs_dir.iterdir()
                if p.is_file() and p.suffix.lower() in (".mid", ".midi")
            ]
        )
        return jsonify({"songs": songs, "songs_dir": str(songs_dir)})

    @app.route("/api/songs/upload", methods=["POST"])
    def api_upload_song() -> Any:
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error": "No file uploaded"}), 400
        ext = Path(f.filename).suffix.lower()
        if ext not in (".mid", ".midi"):
            return jsonify({"error": "Please upload a .mid or .midi file"}), 400
        safe_name = re.sub(r"[^a-zA-Z0-9 ._-]+", "_", Path(f.filename).name).strip()
        dest = songs_dir / safe_name
        f.save(str(dest))
        return jsonify({"song": dest.name})

    @app.route("/api/midi-inspect", methods=["GET"])
    def api_midi_inspect() -> Any:
        song_name = request.args.get("song", "")
        midi_path = (songs_dir / Path(song_name).name).resolve()
        if not midi_path.is_file() or midi_path.parent != songs_dir:
            return jsonify({"error": "MIDI file not found"}), 404
        try:
            tracks = inspect_midi(midi_path)
            return jsonify({"song": midi_path.name, "tracks": tracks})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/outputs", methods=["GET"])
    def api_list_outputs() -> Any:
        files = [
            p for p in output_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".mp4"
        ]
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        items = [
            {
                "name": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "url": f"/outputs/{p.name}",
            }
            for p in files
        ]
        return jsonify({"outputs": items, "output_dir": str(output_dir)})

    @app.route("/outputs/<path:filename>")
    def serve_output(filename: str) -> Any:
        return send_from_directory(str(output_dir), filename)

    @app.route("/api/render", methods=["POST"])
    def api_start_render() -> Any:
        payload = request.get_json(force=True, silent=True) or {}
        song_name = str(payload.get("song") or "").strip()
        midi_path = (songs_dir / Path(song_name).name).resolve()
        if not song_name or not midi_path.is_file() or midi_path.parent != songs_dir:
            return jsonify({"error": "Select a valid .mid song first."}), 400

        kept = get_kept_clips(workspace)
        if not kept:
            return jsonify({"error": "No kept clips in library! Validate some clips first."}), 400

        def _opt_int(val: Any) -> int | None:
            if val is None or str(val).strip() == "":
                return None
            return int(val)

        def _opt_float(val: Any) -> float | None:
            if val is None or str(val).strip() == "":
                return None
            return float(val)

        try:
            track_idx = _opt_int(payload.get("track"))
            start_sec = max(0.0, float(_opt_float(payload.get("start_seconds")) or 0.0))
            max_sec = _opt_float(payload.get("max_seconds"))
            if max_sec is not None and max_sec <= 0:
                max_sec = None
            transpose = _opt_int(payload.get("transpose"))
            seed = _opt_int(payload.get("seed"))
            min_note_str = str(payload.get("min_note") or "").strip()
            max_note_str = str(payload.get("max_note") or "").strip()
            min_midi = note_name_to_midi(min_note_str) if min_note_str else None
            max_midi = note_name_to_midi(max_note_str) if max_note_str else None
            legato_gap = float(_opt_float(payload.get("legato_gap")) or 0.65)
            backing_vol = float(_opt_float(payload.get("midi_backing_volume")) or 0.25)
        except Exception as exc:
            return jsonify({"error": f"Invalid setting: {exc}"}), 400

        raw_out = str(payload.get("output_name") or f"{midi_path.stem}_clipsynth.mp4")
        out_filename = _safe_filename(raw_out, ".mp4")
        out_path = output_dir / out_filename

        cfg = RenderConfig(
            legato_gap_sec=legato_gap,
            no_black_gaps=bool(payload.get("no_black_gaps", True)),
            tune_cents=bool(payload.get("tune_cents", True)),
            harmonic_eq=bool(payload.get("harmonic_eq", True)),
            midi_backing=bool(payload.get("midi_backing", True)),
            midi_backing_volume=max(0.0, min(1.0, backing_vol)),
            beat_zoom=bool(payload.get("beat_zoom", True)),
            show_note_hud=bool(payload.get("show_note_hud", True)),
        )

        job_id = uuid.uuid4().hex[:10]
        with jobs_lock:
            render_jobs[job_id] = {
                "job_id": job_id,
                "status": "running",
                "message": "Extracting MIDI notes and matching clips...",
                "output_file": out_filename,
                "output_url": f"/outputs/{out_filename}",
            }

        def _worker() -> None:
            try:
                notes, chosen_track = extract_melody_notes(
                    midi_path,
                    track_index=track_idx,
                    min_note_sec=cfg.min_note_sec,
                    start_sec=start_sec,
                    max_duration_sec=max_sec,
                    min_midi=min_midi,
                    max_midi=max_midi,
                )
                matched, applied_shift, used_seed = match_notes_to_clips(
                    notes,
                    kept,
                    cfg,
                    transpose_semitones=transpose,
                    seed=seed,
                )
                shifts = [abs(m.semitone_shift) for m in matched]
                avg_shift = round(sum(shifts) / len(shifts), 2) if shifts else 0.0

                with jobs_lock:
                    render_jobs[job_id].update(
                        {
                            "message": f"Rendering {len(matched)} notes with FFmpeg (Seed: {used_seed})...",
                            "seed": used_seed,
                            "note_count": len(matched),
                            "track": chosen_track,
                            "applied_transpose": applied_shift,
                            "avg_shift": avg_shift,
                        }
                    )

                render_song_video(
                    matched,
                    out_path,
                    cfg=cfg,
                    midi_path=midi_path,
                    applied_transpose=applied_shift,
                    midi_start_sec=start_sec,
                )

                with jobs_lock:
                    render_jobs[job_id].update(
                        {
                            "status": "done",
                            "message": f"Rendered {out_filename} ({len(matched)} notes, Seed: {used_seed})",
                            "output_path": str(out_path),
                        }
                    )
            except Exception as exc:
                with jobs_lock:
                    render_jobs[job_id].update(
                        {
                            "status": "error",
                            "message": str(exc),
                        }
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return jsonify({"job_id": job_id})

    @app.route("/api/render/status/<job_id>", methods=["GET"])
    def api_render_status(job_id: str) -> Any:
        with jobs_lock:
            job = render_jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(job)

    return app


def run_validator(workspace: Path, host: str = "127.0.0.1", port: int = 5050) -> None:
    app = create_app(workspace)
    print(f"\n  ClipSynth Studio running at: http://{host}:{port}")
    print("  Shortcuts (Validator): [K/Right] Keep | [R/Left] Reject | [Up/Down] Octave | [+/-] Semitone | [T] Ref Tone | [Space] Replay | [Z] Undo\n")
    app.run(host=host, port=port, debug=False)
