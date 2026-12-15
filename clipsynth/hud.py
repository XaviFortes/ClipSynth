"""Generate sleek anti-aliased RGBA glassmorphism Note + Live Piano HUD overlays."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .music_utils import midi_to_hz, midi_to_note_name

_BLACK_PCS = {1, 3, 6, 8, 10}


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _pitch_accent_rgb(midi_note: int, min_midi: int, max_midi: int) -> tuple[int, int, int]:
    """Map pitch position to a gradient: cyan -> violet -> orange."""
    span = max(1, max_midi - min_midi)
    t = max(0.0, min(1.0, (midi_note - min_midi) / span))
    if t < 0.5:
        u = t * 2.0
        # Cyan (56, 189, 248) -> Electric Violet (168, 85, 247)
        r = int(56 + (168 - 56) * u)
        g = int(189 + (85 - 189) * u)
        b = int(248 + (247 - 248) * u)
    else:
        u = (t - 0.5) * 2.0
        # Electric Violet (168, 85, 247) -> Hot Orange (249, 115, 22)
        r = int(168 + (249 - 168) * u)
        g = int(85 + (115 - 85) * u)
        b = int(247 + (22 - 247) * u)
    return (r, g, b)


def render_note_hud_png(
    midi_note: int,
    song_min_midi: int,
    song_max_midi: int,
    out_path: Path,
) -> Path:
    """Render a crisp 2x-supersampled translucent Note + Mini Piano Keyboard PNG."""
    # Draw at 2x resolution for razor-sharp anti-aliasing, then downscale
    scale = 2
    W, H = 460 * scale, 108 * scale
    pad = 12 * scale

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    accent = _pitch_accent_rgb(midi_note, song_min_midi, song_max_midi)

    # Soft outer glow layer
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    gdraw.rounded_rectangle(
        [pad, pad, W - pad, H - pad],
        radius=20 * scale,
        outline=(*accent, 150),
        width=4 * scale,
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=6 * scale))
    img = Image.alpha_composite(img, glow)

    draw = ImageDraw.Draw(img)

    # Frosted dark glass card
    draw.rounded_rectangle(
        [pad, pad, W - pad, H - pad],
        radius=20 * scale,
        fill=(12, 16, 26, 205),
        outline=(*accent, 210),
        width=2 * scale,
    )

    # Subtle accent bar on left edge inside card
    draw.rounded_rectangle(
        [pad + 10 * scale, pad + 14 * scale, pad + 16 * scale, H - pad - 14 * scale],
        radius=3 * scale,
        fill=(*accent, 255),
    )

    # Left section: Note name + Hz
    note_str = midi_to_note_name(midi_note)
    hz_str = f"{midi_to_hz(midi_note):.0f} Hz"

    font_note = _load_font(36 * scale, bold=True)
    font_sub = _load_font(14 * scale, bold=False)

    text_x = pad + 28 * scale
    draw.text((text_x, pad + 11 * scale), note_str, font=font_note, fill=(245, 248, 255, 255))
    draw.text((text_x + 2 * scale, pad + 56 * scale), hz_str, font=font_sub, fill=(*accent, 235))

    # Divider line
    div_x = pad + 124 * scale
    draw.line(
        [(div_x, pad + 16 * scale), (div_x, H - pad - 16 * scale)],
        fill=(255, 255, 255, 38),
        width=1 * scale,
    )

    # Right section: Live Mini Piano Keyboard covering the song's range (min 15 semitones, C-aligned)
    kb_low = (min(song_min_midi, midi_note) // 12) * 12
    kb_high = max(kb_low + 17, ((max(song_max_midi, midi_note) // 12) + 1) * 12 - 1)
    # Keep keyboard compact (max ~24 semitones = 2 octaves)
    if kb_high - kb_low > 24:
        kb_low = max(21, midi_note - 12)
        kb_high = kb_low + 23

    white_notes = [m for m in range(kb_low, kb_high + 1) if (m % 12) not in _BLACK_PCS]
    kb_left = div_x + 14 * scale
    kb_right = W - pad - 16 * scale
    kb_top = pad + 14 * scale
    kb_bottom = H - pad - 14 * scale
    kb_w = kb_right - kb_left
    kb_h = kb_bottom - kb_top

    n_white = max(1, len(white_notes))
    key_w = kb_w / n_white
    gap = max(1, int(1.5 * scale))

    # Draw white keys
    white_x_map: dict[int, tuple[float, float]] = {}
    for i, m in enumerate(white_notes):
        x0 = kb_left + i * key_w + gap * 0.5
        x1 = kb_left + (i + 1) * key_w - gap * 0.5
        white_x_map[m] = (x0, x1)
        is_active = m == midi_note
        fill = (*accent, 255) if is_active else (232, 238, 248, 225)
        draw.rounded_rectangle(
            [x0, kb_top, x1, kb_bottom],
            radius=4 * scale,
            fill=fill,
        )

    # Draw black keys on top
    black_h = kb_h * 0.60
    black_w = key_w * 0.62
    for m in range(kb_low, kb_high + 1):
        if (m % 12) not in _BLACK_PCS:
            continue
        # Position between previous white key and next white key
        prev_w = white_x_map.get(m - 1)
        next_w = white_x_map.get(m + 1)
        if prev_w and next_w:
            cx = 0.5 * (prev_w[1] + next_w[0])
        elif prev_w:
            cx = prev_w[1]
        elif next_w:
            cx = next_w[0]
        else:
            continue

        bx0 = cx - black_w * 0.5
        bx1 = cx + black_w * 0.5
        is_active = m == midi_note
        fill = (*accent, 255) if is_active else (18, 22, 34, 255)
        outline = (255, 255, 255, 220) if is_active else (40, 48, 68, 255)
        draw.rounded_rectangle(
            [bx0, kb_top, bx1, kb_top + black_h],
            radius=3 * scale,
            fill=fill,
            outline=outline,
            width=1 * scale,
        )

    # Downscale smoothly to final crisp 460x108 RGBA PNG
    final = img.resize((W // scale, H // scale), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(str(out_path), format="PNG")
    return out_path
