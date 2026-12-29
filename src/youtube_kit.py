from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config_loader import (
    load_cast_configs,
    load_layout_config,
    load_project_config,
    resolve_repo_path,
)
from .models import EpisodeScript, MediaIndex, ThumbnailCharacterSlot, ThumbnailSpec
from .renderer import _alpha_composite_safe, _resolve_line_audio_path, get_audio_duration, load_font


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(round(sec)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def compute_chapter_timestamps(
    script: EpisodeScript,
    audio_dir: str | Path,
    fps: int = 30,
) -> list[dict[str, str]]:
    audio_p = Path(audio_dir)
    shot_map = {s.shot_id: s for s in script.shots}
    section_titles = {s.section_id: s.title for s in script.sections}

    chapters: list[dict[str, str]] = []
    seen_sections: set[str] = set()
    cur_sec = 0.0

    for idx, line in enumerate(script.lines):
        shot_obj = shot_map.get(line.shot_id)
        sec_id = line.section or (shot_obj.section if shot_obj else "main")
        if sec_id not in seen_sections:
            seen_sections.add(sec_id)
            chapters.append(
                {
                    "timestamp": _fmt_mmss(cur_sec) if chapters else "00:00",
                    "section_id": sec_id,
                    "title": section_titles.get(sec_id, sec_id),
                }
            )
        wav = _resolve_line_audio_path(audio_p, line, idx)
        raw_dur = get_audio_duration(wav)
        n_frames = max(1, int(math.ceil((raw_dur + max(0.0, float(line.pause_after_sec))) * fps)))
        cur_sec += n_frames / float(fps)

    return chapters


def _rgb(vals: list[int] | tuple[int, ...], default: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    if not vals or len(vals) < 3:
        return default
    return (int(vals[0]), int(vals[1]), int(vals[2]))


def _rgba(vals: list[int] | tuple[int, ...], default: tuple[int, int, int, int] = (255, 255, 255, 255)) -> tuple[int, int, int, int]:
    if not vals or len(vals) < 3:
        return default
    a = int(vals[3]) if len(vals) >= 4 else 255
    return (int(vals[0]), int(vals[1]), int(vals[2]), a)


def _load_thumbnail_font(size: int, thumb_cfg: dict[str, Any]) -> ImageFont.FreeTypeFont:
    import os

    env_path = os.environ.get("STUDIO_THUMB_FONT")
    if env_path and Path(env_path).is_file():
        return ImageFont.truetype(str(env_path), size=max(1, int(size)), index=0)

    candidates = list(thumb_cfg.get("font_candidates") or []) + [
        "C:/Windows/Fonts/NotoSansJP-Black.ttf",
        "C:/Windows/Fonts/NotoSansCJKjp-Black.otf",
        "C:/Windows/Fonts/HGRPP1.TTC",
        "C:/Windows/Fonts/YuGothB.ttc",
        "C:/Windows/Fonts/meiryob.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W8.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    ]
    for path in candidates:
        if path and Path(path).is_file():
            return ImageFont.truetype(str(path), size=max(1, int(size)), index=0)
    return load_font(max(1, int(size)), bold=True)


def _make_vertical_gradient(
    width: int,
    height: int,
    stops: list[tuple[int, int, int]],
) -> np.ndarray:
    if not stops:
        return np.full((height, width, 3), 255, dtype=np.uint8)
    if len(stops) == 1:
        arr = np.empty((height, width, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = stops[0]
        return arr
    stops_arr = np.array(stops, dtype=np.float32)
    t = np.linspace(0.0, len(stops_arr) - 1, max(1, height), dtype=np.float32)
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, len(stops_arr) - 2)
    frac = (t - idx0)[:, None]
    row_rgb = stops_arr[idx0] * (1.0 - frac) + stops_arr[idx0 + 1] * frac
    row_rgb = np.clip(np.round(row_rgb), 0, 255).astype(np.uint8)
    return np.repeat(row_rgb[:, None, :], max(1, width), axis=1)


def _make_horizontal_gradient(
    width: int,
    height: int,
    stops: list[tuple[int, int, int]],
) -> np.ndarray:
    if not stops:
        return np.full((height, width, 3), 255, dtype=np.uint8)
    if len(stops) == 1:
        arr = np.empty((height, width, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = stops[0]
        return arr
    stops_arr = np.array(stops, dtype=np.float32)
    t = np.linspace(0.0, len(stops_arr) - 1, max(1, width), dtype=np.float32)
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, len(stops_arr) - 2)
    frac = (t - idx0)[:, None]
    col_rgb = stops_arr[idx0] * (1.0 - frac) + stops_arr[idx0 + 1] * frac
    col_rgb = np.clip(np.round(col_rgb), 0, 255).astype(np.uint8)
    return np.repeat(col_rgb[None, :, :], max(1, height), axis=0)


def _dilate_alpha_circular(alpha: np.ndarray, radius_px: int) -> np.ndarray:
    """Smooth circular alpha dilation using stepped radial offsets (zero miter spikes, zero holes)."""
    r = int(round(radius_px))
    if r <= 0:
        return alpha.copy()
    # Incremental small-step dilation keeps runtime low and prevents interior gaps.
    cur = alpha.copy()
    remaining = r
    while remaining > 0:
        step = min(remaining, 10)
        h, w = cur.shape
        padded = np.pad(cur, step, mode="constant", constant_values=0)
        out = padded[step : step + h, step : step + w].copy()
        rings: list[tuple[int, int]] = []
        if step <= 3:
            angles = 12
            rad_list = [step]
        elif step <= 6:
            angles = 20
            rad_list = [step]
        else:
            angles = 28
            rad_list = [step, max(1, int(round(step * 0.6)))]
        seen: set[tuple[int, int]] = {(0, 0)}
        for rad in rad_list:
            n_ang = angles if rad == step else max(12, angles // 2)
            for k in range(n_ang):
                ang = (2.0 * math.pi * k) / n_ang
                dx = int(round(math.cos(ang) * rad))
                dy = int(round(math.sin(ang) * rad))
                if (dx, dy) not in seen:
                    seen.add((dx, dy))
                    rings.append((dx, dy))
        for dx, dy in rings:
            np.maximum(out, padded[step + dy : step + dy + h, step + dx : step + dx + w], out=out)
        cur = out
        remaining -= step
    return cur


def _parse_emphasis_spans(text: str, auto_boost_digits: bool = True) -> list[tuple[str, bool]]:
    """Split text into (substring, emphasized) spans using [[...]] markers or automatic digit boost."""
    if not text:
        return []
    if "[[" in text and "]]" in text:
        spans: list[tuple[str, bool]] = []
        parts = re.split(r"(\[\[.*?\]\])", text)
        for p in parts:
            if not p:
                continue
            if p.startswith("[[") and p.endswith("]]"):
                inner = p[2:-2]
                if inner:
                    spans.append((inner, True))
            else:
                spans.append((p, False))
        return spans
    if auto_boost_digits:
        spans = []
        for p in re.split(r"(\d+(?:\.\d+)?)", text):
            if not p:
                continue
            spans.append((p, bool(re.fullmatch(r"\d+(?:\.\d+)?", p))))
        return spans
    return [(text, False)]


def _measure_spans_line(
    spans: list[tuple[str, bool]],
    base_size: int,
    emphasis_scale: float,
    thumb_cfg: dict[str, Any],
    tracking_px: int = 0,
) -> tuple[int, int, int, list[tuple[str, ImageFont.FreeTypeFont, int, int]]]:
    """Return (total_width, max_ascent, max_descent, [(text, font, width, ascent), ...])."""
    base_font = _load_thumbnail_font(base_size, thumb_cfg)
    em_font = _load_thumbnail_font(max(1, int(round(base_size * emphasis_scale))), thumb_cfg)
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    items: list[tuple[str, ImageFont.FreeTypeFont, int, int]] = []
    total_w = 0
    max_asc = 0
    max_desc = 0
    for idx, (chunk, is_em) in enumerate(spans):
        font = em_font if is_em else base_font
        asc, desc = font.getmetrics()
        max_asc = max(max_asc, asc)
        max_desc = max(max_desc, desc)
        adv = int(round(probe.textlength(chunk, font=font)))
        items.append((chunk, font, adv, asc))
        total_w += adv + (tracking_px if idx < len(spans) - 1 else 0)
    return total_w, max_asc, max_desc, items


def _render_headline_layer(
    text: str,
    style_cfg: dict[str, Any],
    thumb_cfg: dict[str, Any],
    emphasis_scale: float,
    auto_boost_digits: bool,
    supersample: int = 2,
) -> tuple[Image.Image, int]:
    """Render a crisp 2x-supersampled headline with multi-stop gradient, dual strokes, and soft shadow.

    Returns (rgba_image, pad_1x) where pad_1x is the transparent padding around the text ink origin.
    """
    ss = max(1, int(supersample))
    lines_raw = [ln for ln in text.splitlines() if ln.strip()] or [text]
    max_w = int(style_cfg.get("max_width", 740))
    base_fs = int(style_cfg.get("font_size", 104))
    min_fs = int(style_cfg.get("min_font_size", 56))
    inner_px = int(style_cfg.get("inner_stroke_px", 9))
    outer_px = max(inner_px, int(style_cfg.get("outer_stroke_px", 15)))
    sh_ox, sh_oy = (int(style_cfg.get("shadow_offset", [4, 7])[0]), int(style_cfg.get("shadow_offset", [4, 7])[1]))
    sh_blur = int(style_cfg.get("shadow_blur", 6))
    sh_alpha = int(style_cfg.get("shadow_alpha", 140))
    tracking_1x = int(style_cfg.get("tracking_px", -1))

    pad_stroke = outer_px + max(abs(sh_ox), abs(sh_oy)) + sh_blur * 2 + 8
    avail_w = max(80, max_w - outer_px * 2)

    parsed_lines = [_parse_emphasis_spans(ln, auto_boost_digits=auto_boost_digits) for ln in lines_raw]

    chosen_fs = base_fs
    for fs in range(base_fs, min_fs - 1, -2):
        widest = 0
        for spans in parsed_lines:
            lw, _, _, _ = _measure_spans_line(spans, fs, emphasis_scale, thumb_cfg, tracking_px=tracking_1x)
            widest = max(widest, lw)
        chosen_fs = fs
        if widest <= avail_w:
            break

    # Build at supersampled resolution
    line_metrics = []
    max_line_w = 0
    total_lines_h = 0
    line_gap_ss = int(round(chosen_fs * 0.14)) * ss
    for spans in parsed_lines:
        lw_ss, asc_ss, desc_ss, items_ss = _measure_spans_line(
            spans,
            chosen_fs * ss,
            emphasis_scale,
            thumb_cfg,
            tracking_px=tracking_1x * ss,
        )
        max_line_w = max(max_line_w, lw_ss)
        line_h_ss = asc_ss + desc_ss
        line_metrics.append((lw_ss, asc_ss, desc_ss, line_h_ss, items_ss))
        total_lines_h += line_h_ss
    if len(line_metrics) > 1:
        total_lines_h += line_gap_ss * (len(line_metrics) - 1)

    pad_ss = pad_stroke * ss
    canvas_w = max(16, max_line_w + pad_ss * 2)
    canvas_h = max(16, total_lines_h + pad_ss * 2)

    fill_mask = Image.new("L", (canvas_w, canvas_h), 0)
    fill_draw = ImageDraw.Draw(fill_mask)
    grad_rgb_arr = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    stops = [_rgb(s) for s in (style_cfg.get("fill_gradient") or [[255, 255, 255], [240, 240, 240]])]

    cur_y = pad_ss
    for lw_ss, asc_ss, desc_ss, line_h_ss, items_ss in line_metrics:
        cur_x = pad_ss
        baseline_y = cur_y + asc_ss
        for idx, (chunk, font, adv_ss, item_asc_ss) in enumerate(items_ss):
            # Keep enlarged spans resting cleanly on the same baseline, lifted gently by font metrics.
            fill_draw.text((cur_x, baseline_y), chunk, font=font, fill=255, anchor="ls")
            cur_x += adv_ss + (tracking_1x * ss if idx < len(items_ss) - 1 else 0)

        # Measure actual ink vertical span for this line so gradient shines top-to-bottom across glyphs
        band = np.array(fill_mask.crop((0, max(0, cur_y - 4 * ss), canvas_w, min(canvas_h, cur_y + line_h_ss + 4 * ss))))
        ys = np.where(band.max(axis=1) > 10)[0]
        if ys.size > 0:
            gy0 = max(0, cur_y - 4 * ss) + int(ys[0])
            gy1 = max(gy0 + 1, max(0, cur_y - 4 * ss) + int(ys[-1]) + 1)
        else:
            gy0, gy1 = cur_y, max(cur_y + 1, cur_y + line_h_ss)
        grad_rgb_arr[gy0:gy1, :, :] = _make_vertical_gradient(canvas_w, gy1 - gy0, stops)
        cur_y += line_h_ss + line_gap_ss

    fill_arr = np.array(fill_mask, dtype=np.uint8)
    inner_arr = _dilate_alpha_circular(fill_arr, inner_px * ss)
    outer_arr = _dilate_alpha_circular(inner_arr, max(0, outer_px - inner_px) * ss)

    out_ss = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))

    # Drop shadow from outer stroke alpha
    if sh_alpha > 0:
        sh_mask = Image.fromarray(outer_arr, mode="L")
        if sh_blur > 0:
            sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=sh_blur * ss))
        sh_scaled = (np.array(sh_mask, dtype=np.float32) * (sh_alpha / 255.0)).astype(np.uint8)
        sh_layer = Image.new("RGBA", (canvas_w, canvas_h), (12, 6, 4, 0))
        sh_layer.putalpha(Image.fromarray(sh_scaled, mode="L"))
        shifted_sh = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        shifted_sh.paste(sh_layer, (sh_ox * ss, sh_oy * ss))
        out_ss.alpha_composite(shifted_sh)

    # Outer stroke
    outer_rgb = _rgb(style_cfg.get("outer_stroke_rgb"), (190, 28, 32))
    outer_layer = Image.new("RGBA", (canvas_w, canvas_h), outer_rgb + (0,))
    outer_layer.putalpha(Image.fromarray(outer_arr, mode="L"))
    out_ss.alpha_composite(outer_layer)

    # Inner stroke
    inner_rgb = _rgb(style_cfg.get("inner_stroke_rgb"), (24, 18, 18))
    inner_layer = Image.new("RGBA", (canvas_w, canvas_h), inner_rgb + (0,))
    inner_layer.putalpha(Image.fromarray(inner_arr, mode="L"))
    out_ss.alpha_composite(inner_layer)

    # Gradient fill
    grad_rgba = np.dstack([grad_rgb_arr, fill_arr])
    fill_layer = Image.fromarray(grad_rgba, mode="RGBA")
    out_ss.alpha_composite(fill_layer)

    final_w = max(1, canvas_w // ss)
    final_h = max(1, canvas_h // ss)
    out_1x = out_ss.resize((final_w, final_h), Image.Resampling.LANCZOS)
    return out_1x, pad_stroke


def _draw_four_point_star(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r_outer: float,
    r_inner: float,
    fill: tuple[int, int, int, int],
) -> None:
    pts: list[tuple[float, float]] = []
    for i in range(8):
        ang = (math.pi / 4.0) * i - math.pi / 2.0
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + math.cos(ang) * r, cy + math.sin(ang) * r))
    draw.polygon(pts, fill=fill)


def _draw_thumbnail_watermark(
    canvas: Image.Image,
    thumb_cfg: dict[str, Any],
    w: int,
    h: int,
    custom_watermark_path: Optional[Path] = None,
) -> None:
    wm_cfg = thumb_cfg.get("watermark") or {}
    right_margin = int(wm_cfg.get("right_margin", 34))
    top_margin = int(wm_cfg.get("top_margin", 30))
    target_h = int(wm_cfg.get("height", 192))

    wm_path = custom_watermark_path
    if wm_path is None and wm_cfg.get("image_path"):
        cand = Path(str(wm_cfg["image_path"]))
        if not cand.is_absolute():
            cand = resolve_repo_path(str(wm_cfg["image_path"]))
        if cand.is_file():
            wm_path = cand

    if wm_path is not None and wm_path.is_file():
        wm = Image.open(wm_path).convert("RGBA")
        bbox = wm.getbbox()
        if bbox:
            wm = wm.crop(bbox)
        scale = target_h / max(1, wm.height)
        wm = wm.resize((max(1, int(round(wm.width * scale))), target_h), Image.Resampling.LANCZOS)
        _alpha_composite_safe(canvas, wm, w - right_margin - wm.width, top_margin)
        return

    raw_poly = wm_cfg.get("polygon") or []
    polygon: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in raw_poly if len(p) >= 2]
    if len(polygon) < 3:
        return

    fill_rgba = _rgba(wm_cfg.get("fill_rgba"), (255, 255, 255, 195))
    outline_rgba = _rgba(wm_cfg.get("outline_rgba"), (255, 255, 255, 240))
    outline_w = int(wm_cfg.get("outline_width", 2))
    sh_alpha = int(wm_cfg.get("shadow_alpha", 85))

    ss = 2
    max_x = max(p[0] for p in polygon)
    min_x = min(p[0] for p in polygon)
    aspect_w = max(0.1, max_x - min_x)
    pad_ss = 16 * ss
    draw_h_ss = target_h * ss
    draw_w_ss = int(round(aspect_w * draw_h_ss))
    cw_ss = draw_w_ss + pad_ss * 2
    ch_ss = draw_h_ss + pad_ss * 2

    pts_ss = [
        (pad_ss + (px - min_x) * draw_h_ss, pad_ss + py * draw_h_ss)
        for px, py in polygon
    ]

    sil_ss = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))

    if sh_alpha > 0:
        sh_mask = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(sh_mask).polygon(pts_ss, fill=sh_alpha)
        sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=4 * ss))
        sh_layer = Image.new("RGBA", (cw_ss, ch_ss), (15, 22, 36, 0))
        sh_layer.putalpha(sh_mask)
        sh_shift = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))
        sh_shift.paste(sh_layer, (3 * ss, 4 * ss))
        sil_ss.alpha_composite(sh_shift)

    fg_ss = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg_ss, "RGBA")
    fd.polygon(pts_ss, fill=fill_rgba)
    if outline_w > 0:
        fd.line(pts_ss + [pts_ss[0]], fill=outline_rgba, width=outline_w * ss, joint="curve")
    sil_ss.alpha_composite(fg_ss)

    sil_1x = sil_ss.resize((max(1, cw_ss // ss), max(1, ch_ss // ss)), Image.Resampling.LANCZOS)
    px = w - right_margin - (cw_ss // ss) + (pad_ss // ss)
    py = top_margin - (pad_ss // ss)
    _alpha_composite_safe(canvas, sil_1x, px, py)


def _enhance_photo(bg: Image.Image, preset_cfg: dict[str, Any]) -> Image.Image:
    out = bg.convert("RGB")
    sat = float(preset_cfg.get("photo_saturation", 1.12))
    con = float(preset_cfg.get("photo_contrast", 1.06))
    bri = float(preset_cfg.get("photo_brightness", 1.0))
    shp = float(preset_cfg.get("photo_sharpness", 1.12))
    if abs(sat - 1.0) > 1e-3:
        out = ImageEnhance.Color(out).enhance(sat)
    if abs(con - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(con)
    if abs(bri - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(bri)
    if abs(shp - 1.0) > 1e-3:
        out = ImageEnhance.Sharpness(out).enhance(shp)
    return out


def _compose_photo_background(
    photo_path: Optional[Path],
    w: int,
    h: int,
    preset_cfg: dict[str, Any],
    focal_x: float,
    focal_y: float,
) -> Image.Image:
    if photo_path is not None and photo_path.is_file():
        src = _enhance_photo(Image.open(photo_path), preset_cfg)
        scale = max(w / max(1, src.width), h / max(1, src.height))
        rw = max(w, int(round(src.width * scale)))
        rh = max(h, int(round(src.height * scale)))
        resized = src.resize((rw, rh), Image.Resampling.LANCZOS)

        zone_cx = float(preset_cfg.get("photo_zone_center_x", 0.5))
        target_cx_px = zone_cx * w
        src_fx_px = max(0.0, min(1.0, focal_x)) * rw
        src_fy_px = max(0.0, min(1.0, focal_y)) * rh

        if preset_cfg.get("layout_mode") == "diagonal_split":
            panel_min_x = min(int(preset_cfg.get("panel_top_x", 752)), int(preset_cfg.get("panel_bottom_x", 602)))
            paste_x = int(round(target_cx_px - src_fx_px))
            # Keep the right photo edge filled and avoid leaving a gap left of the diagonal divider.
            paste_x = min(paste_x, panel_min_x)
            paste_x = max(paste_x, w - rw)
            # If the photo is not wide enough to shift past panel_min_x without exposing left side, clamp cleanly.
            if rw == w:
                paste_x = 0
            crop_x0 = max(0, min(rw - w, int(round(src_fx_px - target_cx_px))))
            # Prefer placing subject at target_cx_px by pasting onto a fresh canvas when shifting right.
            canvas = Image.new("RGB", (w, h), (34, 42, 58))
            paste_y = max(h - rh, min(0, int(round(h * 0.5 - src_fy_px))))
            if int(round(target_cx_px - src_fx_px)) > 0:
                px = min(int(round(target_cx_px - src_fx_px)), panel_min_x)
                # Fill behind divider with stretched left strip if needed, though left panel hides it.
                canvas.paste(resized, (px, paste_y))
                # Ensure no gap right of photo if rw < w (impossible since rw >= w)
                if px + rw < w:
                    canvas.paste(resized, (w - rw, paste_y))
            else:
                canvas.paste(resized.crop((crop_x0, -paste_y, crop_x0 + w, -paste_y + h)), (0, 0))
            return canvas.convert("RGBA")

        crop_x0 = max(0, min(rw - w, int(round(src_fx_px - target_cx_px))))
        crop_y0 = max(0, min(rh - h, int(round(src_fy_px - h * 0.5))))
        return resized.crop((crop_x0, crop_y0, crop_x0 + w, crop_y0 + h)).convert("RGBA")

    # Clean warm/cool fallback backdrop when no photo is provided
    if preset_cfg.get("layout_mode") == "diagonal_split":
        arr = _make_vertical_gradient(w, h, [(102, 152, 206), (62, 102, 152), (42, 62, 92)])
    else:
        arr = _make_vertical_gradient(w, h, [(92, 58, 34), (58, 34, 20), (32, 18, 12)])
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def _draw_speedlines(canvas: Image.Image, center_x: float, center_y: float, alpha: int) -> None:
    if alpha <= 0:
        return
    w, h = canvas.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    max_r = math.hypot(w, h)
    n_rays = 28
    for i in range(n_rays):
        ang = (2.0 * math.pi * i) / n_rays
        half_w = math.radians(1.6 if i % 2 == 0 else 0.9)
        r_in = 140.0 if i % 2 == 0 else 190.0
        pts = [
            (center_x + math.cos(ang - half_w * 0.25) * r_in, center_y + math.sin(ang - half_w * 0.25) * r_in),
            (center_x + math.cos(ang - half_w) * max_r, center_y + math.sin(ang - half_w) * max_r),
            (center_x + math.cos(ang + half_w) * max_r, center_y + math.sin(ang + half_w) * max_r),
            (center_x + math.cos(ang + half_w * 0.25) * r_in, center_y + math.sin(ang + half_w * 0.25) * r_in),
        ]
        ray_a = alpha if i % 2 == 0 else max(12, int(alpha * 0.65))
        od.polygon(pts, fill=(255, 250, 235, ray_a))
    canvas.alpha_composite(overlay)


def _draw_basic_split_panel_and_border(canvas: Image.Image, preset_cfg: dict[str, Any]) -> None:
    w, h = canvas.size
    top_x = int(preset_cfg.get("panel_top_x", 752))
    bot_x = int(preset_cfg.get("panel_bottom_x", 602))
    top_rgb = _rgb(preset_cfg.get("panel_top_rgb"), (255, 255, 255))
    bot_rgb = _rgb(preset_cfg.get("panel_bottom_rgb"), (244, 247, 252))

    ss = 2
    # Soft drop shadow cast rightward from the diagonal white panel onto the photo
    sh_mask = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(sh_mask).polygon([(0, 0), (top_x * ss, 0), (bot_x * ss, h * ss), (0, h * ss)], fill=115)
    sh_mask = sh_mask.filter(ImageFilter.GaussianBlur(radius=9 * ss))
    sh_layer = Image.new("RGBA", (w * ss, h * ss), (18, 22, 34, 0))
    sh_layer.putalpha(sh_mask)
    sh_1x = sh_layer.resize((w, h), Image.Resampling.LANCZOS)
    canvas.alpha_composite(sh_1x, (6, 0))

    # Crisp diagonal white-to-off-white panel
    grad_rgb = _make_vertical_gradient(w, h, [top_rgb, bot_rgb])
    panel_mask_ss = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(panel_mask_ss).polygon([(0, 0), (top_x * ss, 0), (bot_x * ss, h * ss), (0, h * ss)], fill=255)
    panel_mask = panel_mask_ss.resize((w, h), Image.Resampling.LANCZOS)
    panel_rgba = Image.fromarray(grad_rgb, mode="RGB").convert("RGBA")
    panel_rgba.putalpha(panel_mask)
    canvas.alpha_composite(panel_rgba)

    # Outer 2-tone border (navy left, crimson right, crisp white inner trim on photo side)
    bw = int(preset_cfg.get("border_width", 14))
    left_rgb = _rgb(preset_cfg.get("left_border_rgb"), (24, 50, 102))
    right_rgb = _rgb(preset_cfg.get("right_border_rgb"), (198, 40, 40))
    trim_px = int(preset_cfg.get("photo_inner_trim_px", 4))
    trim_rgb = _rgb(preset_cfg.get("photo_inner_trim_rgb"), (255, 255, 255))

    bd_ss = Image.new("RGBA", (w * ss, h * ss), (0, 0, 0, 0))
    # Build split border mask via left polygon / right polygon
    frame_mask = Image.new("L", (w * ss, h * ss), 255)
    ImageDraw.Draw(frame_mask).rectangle((bw * ss, bw * ss, (w - bw) * ss, (h - bw) * ss), fill=0)

    left_col = Image.new("RGBA", (w * ss, h * ss), left_rgb + (255,))
    right_col = Image.new("RGBA", (w * ss, h * ss), right_rgb + (255,))
    split_mask = Image.new("L", (w * ss, h * ss), 0)
    ImageDraw.Draw(split_mask).polygon([(0, 0), (top_x * ss, 0), (bot_x * ss, h * ss), (0, h * ss)], fill=255)
    combined = Image.composite(left_col, right_col, split_mask)
    combined.putalpha(frame_mask)

    if trim_px > 0:
        td = ImageDraw.Draw(bd_ss, "RGBA")
        # Thin white inner trim framing the photo side (top, right, bottom)
        x_top_t = top_x * ss
        x_bot_t = bot_x * ss
        td.line([(x_top_t, bw * ss + trim_px), ((w - bw) * ss - trim_px, bw * ss + trim_px)], fill=trim_rgb + (255,), width=trim_px * ss)
        td.line([((w - bw) * ss - trim_px, bw * ss), ((w - bw) * ss - trim_px, (h - bw) * ss)], fill=trim_rgb + (255,), width=trim_px * ss)
        td.line([(x_bot_t, (h - bw) * ss - trim_px), ((w - bw) * ss - trim_px, (h - bw) * ss - trim_px)], fill=trim_rgb + (255,), width=trim_px * ss)

    canvas.alpha_composite(bd_ss.resize((w, h), Image.Resampling.LANCZOS))
    canvas.alpha_composite(combined.resize((w, h), Image.Resampling.LANCZOS))


def _draw_sizzle_scrim_and_gold_border(canvas: Image.Image, preset_cfg: dict[str, Any]) -> None:
    w, h = canvas.size
    scrim_rgb = _rgb(preset_cfg.get("scrim_rgb"), (28, 15, 7))
    left_a = float(preset_cfg.get("scrim_left_alpha", 222))
    mid_x = float(preset_cfg.get("scrim_mid_x", 0.44))
    end_x = float(preset_cfg.get("scrim_end_x", 0.72))
    vig_a = float(preset_cfg.get("vignette_alpha", 85))

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    alpha_x = np.zeros(w, dtype=np.float32)
    mask1 = xs <= mid_x
    alpha_x[mask1] = left_a * (1.0 - 0.24 * (xs[mask1] / max(1e-4, mid_x)))
    mask2 = (xs > mid_x) & (xs < end_x)
    t2 = (xs[mask2] - mid_x) / max(1e-4, end_x - mid_x)
    # Smooth cosine falloff so transition melts seamlessly into the hero food photo
    alpha_x[mask2] = (left_a * 0.76) * (0.5 * (1.0 + np.cos(np.pi * t2)))

    scrim_alpha = np.repeat(np.clip(np.round(alpha_x), 0, 255).astype(np.uint8)[None, :], h, axis=0)
    scrim_layer = np.empty((h, w, 4), dtype=np.uint8)
    scrim_layer[..., 0], scrim_layer[..., 1], scrim_layer[..., 2] = scrim_rgb
    scrim_layer[..., 3] = scrim_alpha
    canvas.alpha_composite(Image.fromarray(scrim_layer, mode="RGBA"))

    if vig_a > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx = (xx - w * 0.52) / (w * 0.58)
        ny = (yy - h * 0.50) / (h * 0.62)
        dist = np.sqrt(nx * nx + ny * ny)
        va = np.clip((dist - 0.65) / 0.75, 0.0, 1.0) ** 1.6 * vig_a
        vig = np.empty((h, w, 4), dtype=np.uint8)
        vig[..., 0], vig[..., 1], vig[..., 2] = scrim_rgb
        vig[..., 3] = np.clip(np.round(va), 0, 255).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(vig, mode="RGBA"))

    bw = int(preset_cfg.get("border_width", 14))
    stops = [_rgb(s) for s in (preset_cfg.get("gold_border_stops") or [[245, 217, 126], [184, 134, 43], [236, 196, 94]])]
    # Diagonal metallic gold gradient across the frame
    g_h = _make_horizontal_gradient(w, h, stops).astype(np.float32)
    g_v = _make_vertical_gradient(w, h, list(reversed(stops))).astype(np.float32)
    gold_rgb = np.clip(np.round(g_h * 0.62 + g_v * 0.38), 0, 255).astype(np.uint8)
    frame_mask = Image.new("L", (w, h), 255)
    ImageDraw.Draw(frame_mask).rectangle((bw, bw, w - bw, h - bw), fill=0)
    gold_layer = Image.fromarray(gold_rgb, mode="RGB").convert("RGBA")
    gold_layer.putalpha(frame_mask)
    canvas.alpha_composite(gold_layer)

    # Crisp thin inner highlight bevel
    bd = ImageDraw.Draw(canvas, "RGBA")
    bd.rectangle((bw, bw, w - bw, h - bw), outline=(255, 242, 186, 170), width=2)


def _draw_category_tag(
    canvas: Image.Image,
    tag_text: str,
    preset_cfg: dict[str, Any],
    thumb_cfg: dict[str, Any],
) -> None:
    if not tag_text or not tag_text.strip():
        return
    tcfg = preset_cfg.get("tag") or {}
    style = tcfg.get("style", "navy_pill")
    tx = int(tcfg.get("x", 0))
    ty = int(tcfg.get("y", 22))
    th = int(tcfg.get("height", 80))
    pad_l = int(tcfg.get("padding_left", 44))
    pad_r = int(tcfg.get("padding_right", 46))
    fs = int(tcfg.get("font_size", 40))
    text_rgb = _rgb(tcfg.get("text_rgb"), (255, 255, 255))
    border_w = int(tcfg.get("border_width", 4))
    border_rgb = _rgb(tcfg.get("border_rgb"), (255, 255, 255))

    ss = 2
    font_ss = _load_thumbnail_font(fs * ss, thumb_cfg)
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    tw_ss = int(round(probe.textlength(tag_text, font=font_ss)))
    # Fit tag inside safe width (~620px)
    max_tag_w_ss = 620 * ss
    while fs > 24 and (tw_ss + (pad_l + pad_r) * ss) > max_tag_w_ss:
        fs -= 2
        font_ss = _load_thumbnail_font(fs * ss, thumb_cfg)
        tw_ss = int(round(probe.textlength(tag_text, font=font_ss)))

    tag_w_ss = tw_ss + (pad_l + pad_r) * ss
    tag_h_ss = th * ss
    pad_ss = 16 * ss
    cw_ss = tag_w_ss + pad_ss * 2
    ch_ss = tag_h_ss + pad_ss * 2
    layer_ss = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))

    if style == "crimson_gold_ribbon":
        tip_dx = int(round(tag_h_ss * 0.42))
        pts = [
            (0, pad_ss),
            (pad_ss + tag_w_ss - tip_dx, pad_ss),
            (pad_ss + tag_w_ss, pad_ss + tag_h_ss // 2),
            (pad_ss + tag_w_ss - tip_dx, pad_ss + tag_h_ss),
            (0, pad_ss + tag_h_ss),
        ]
        # Drop shadow
        sh_m = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(sh_m).polygon(pts, fill=145)
        sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=6 * ss))
        sh_l = Image.new("RGBA", (cw_ss, ch_ss), (10, 4, 2, 0))
        sh_l.putalpha(sh_m)
        layer_ss.alpha_composite(sh_l, (0, 5 * ss))

        bg_l = _rgb(tcfg.get("bg_left_rgb"), (152, 18, 24))
        bg_r = _rgb(tcfg.get("bg_right_rgb"), (196, 30, 36))
        grad = _make_horizontal_gradient(cw_ss, ch_ss, [bg_l, bg_r])
        mask = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        rib = Image.fromarray(grad, mode="RGB").convert("RGBA")
        rib.putalpha(mask)
        layer_ss.alpha_composite(rib)

        bd = ImageDraw.Draw(layer_ss, "RGBA")
        bd.line(pts, fill=border_rgb + (255,), width=border_w * ss, joint="curve")
        # Subtle top specular line
        bd.line(
            [(0, pad_ss + border_w * ss + 2), (pad_ss + tag_w_ss - tip_dx - 8, pad_ss + border_w * ss + 2)],
            fill=(255, 224, 170, 90),
            width=2 * ss,
        )
        tx_text = pad_ss + (pad_l - 8) * ss
    else:
        # navy_pill extending from left edge with rounded right cap
        rad_ss = tag_h_ss // 2
        box = (-rad_ss, pad_ss, pad_ss + tag_w_ss, pad_ss + tag_h_ss)
        sh_m = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(sh_m).rounded_rectangle(box, radius=rad_ss, fill=105)
        sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=6 * ss))
        sh_l = Image.new("RGBA", (cw_ss, ch_ss), (14, 24, 48, 0))
        sh_l.putalpha(sh_m)
        layer_ss.alpha_composite(sh_l, (0, 5 * ss))

        d = ImageDraw.Draw(layer_ss, "RGBA")
        bg_rgb = _rgb(tcfg.get("bg_rgb"), (24, 50, 102))
        d.rounded_rectangle(
            box,
            radius=rad_ss,
            fill=bg_rgb + (255,),
            outline=border_rgb + (255,),
            width=border_w * ss,
        )
        tx_text = pad_ss + (pad_l - 4) * ss

    td = ImageDraw.Draw(layer_ss, "RGBA")
    asc, desc = font_ss.getmetrics()
    ty_text = pad_ss + (tag_h_ss - (asc + desc)) // 2 + asc - int(round(fs * 0.08 * ss))
    td.text((tx_text, ty_text), tag_text, font=font_ss, fill=text_rgb + (255,), anchor="ls", stroke_width=ss, stroke_fill=(12, 16, 28, 120))

    tag_1x = layer_ss.resize((max(1, cw_ss // ss), max(1, ch_ss // ss)), Image.Resampling.LANCZOS)
    _alpha_composite_safe(canvas, tag_1x, tx - (pad_ss // ss) + 6, ty - (pad_ss // ss))


def _draw_subcopy_ribbon(
    canvas: Image.Image,
    subcopy_text: str,
    preset_cfg: dict[str, Any],
    thumb_cfg: dict[str, Any],
    has_left_char: bool,
) -> None:
    if not subcopy_text or not subcopy_text.strip():
        return
    scfg = preset_cfg.get("subcopy") or {}
    style = scfg.get("style", "slanted_bar")
    y = int(scfg.get("y", 402))
    rh = int(scfg.get("height", 74))
    max_text_w = int(scfg.get("max_width", 525))
    fs = int(scfg.get("font_size", 42))
    min_fs = int(scfg.get("min_font_size", 26))
    text_rgb = _rgb(scfg.get("text_rgb"), (255, 255, 255))
    stroke_px = int(scfg.get("text_stroke_px", 3))
    stroke_rgb = _rgb(scfg.get("text_stroke_rgb"), (95, 10, 14))
    sh_alpha = int(scfg.get("shadow_alpha", 110))
    slant_dx = int(scfg.get("slant_dx", 20))

    x_start = int(scfg.get("x_start", 245)) if has_left_char else 42
    text_left = int(scfg.get("text_min_x_with_left_char", 332)) if has_left_char else 76
    # Ensure bar never collides with right character when dual characters are displayed
    right_cap_limit = 960

    ss = 2
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    avail_w = min(max_text_w, right_cap_limit - text_left - 48)
    chosen_fs = fs
    tw_ss = 0
    font_ss = _load_thumbnail_font(fs * ss, thumb_cfg)
    for cand in range(fs, min_fs - 1, -2):
        font_ss = _load_thumbnail_font(cand * ss, thumb_cfg)
        tw_ss = int(round(probe.textlength(subcopy_text, font=font_ss)))
        chosen_fs = cand
        if tw_ss <= avail_w * ss:
            break

    text_right = text_left + tw_ss // ss
    pad_right_bar = 44 if style == "gold_trim_ribbon" else 38
    x_end = min(right_cap_limit, text_right + pad_right_bar)

    pad_ss = 16 * ss
    cw_ss = canvas.width * ss
    ch_ss = (rh + 44) * ss
    top_y_ss = pad_ss
    bot_y_ss = pad_ss + rh * ss

    layer_ss = Image.new("RGBA", (cw_ss, ch_ss), (0, 0, 0, 0))
    bg_l = _rgb(scfg.get("bg_left_rgb"), (204, 34, 38))
    bg_r = _rgb(scfg.get("bg_right_rgb"), (172, 22, 28))

    if style == "gold_trim_ribbon":
        notch_ss = int(round(rh * 0.28)) * ss
        l_notch = 0 if has_left_char else notch_ss
        pts = [
            (x_start * ss, top_y_ss),
            (x_end * ss, top_y_ss),
            (x_end * ss - notch_ss, (top_y_ss + bot_y_ss) // 2),
            (x_end * ss, bot_y_ss),
            (x_start * ss, bot_y_ss),
        ]
        if l_notch > 0:
            pts.append((x_start * ss + l_notch, (top_y_ss + bot_y_ss) // 2))

        if sh_alpha > 0:
            sh_m = Image.new("L", (cw_ss, ch_ss), 0)
            ImageDraw.Draw(sh_m).polygon(pts, fill=sh_alpha)
            sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=6 * ss))
            sh_l = Image.new("RGBA", (cw_ss, ch_ss), (10, 4, 2, 0))
            sh_l.putalpha(sh_m)
            layer_ss.alpha_composite(sh_l, (0, 5 * ss))

        grad = _make_horizontal_gradient(cw_ss, ch_ss, [bg_l, bg_r])
        mask = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        rib = Image.fromarray(grad, mode="RGB").convert("RGBA")
        rib.putalpha(mask)
        layer_ss.alpha_composite(rib)

        trim_rgb = _rgb(scfg.get("trim_rgb"), (236, 196, 94))
        td = ImageDraw.Draw(layer_ss, "RGBA")
        td.line([(x_start * ss, top_y_ss + 2 * ss), (x_end * ss - 2 * ss, top_y_ss + 2 * ss)], fill=trim_rgb + (255,), width=4 * ss)
        td.line([(x_start * ss, bot_y_ss - 2 * ss), (x_end * ss - 2 * ss, bot_y_ss - 2 * ss)], fill=trim_rgb + (255,), width=4 * ss)
    else:
        sdx = slant_dx * ss
        pts = [
            (x_start * ss + sdx, top_y_ss),
            (x_end * ss + sdx, top_y_ss),
            (x_end * ss, bot_y_ss),
            (x_start * ss, bot_y_ss),
        ]
        if sh_alpha > 0:
            sh_m = Image.new("L", (cw_ss, ch_ss), 0)
            ImageDraw.Draw(sh_m).polygon(pts, fill=sh_alpha)
            sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=5 * ss))
            sh_l = Image.new("RGBA", (cw_ss, ch_ss), (18, 12, 16, 0))
            sh_l.putalpha(sh_m)
            layer_ss.alpha_composite(sh_l, (3 * ss, 5 * ss))

        grad = _make_horizontal_gradient(cw_ss, ch_ss, [bg_l, bg_r])
        mask = Image.new("L", (cw_ss, ch_ss), 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        rib = Image.fromarray(grad, mode="RGB").convert("RGBA")
        rib.putalpha(mask)
        layer_ss.alpha_composite(rib)

    asc, desc = font_ss.getmetrics()
    tx_ss = text_left * ss
    ty_ss = top_y_ss + (rh * ss - (asc + desc)) // 2 + asc - int(round(chosen_fs * 0.08 * ss))
    ImageDraw.Draw(layer_ss, "RGBA").text(
        (tx_ss, ty_ss),
        subcopy_text,
        font=font_ss,
        fill=text_rgb + (255,),
        anchor="ls",
        stroke_width=stroke_px * ss,
        stroke_fill=stroke_rgb + (255,),
    )

    rib_1x = layer_ss.resize((canvas.width, max(1, ch_ss // ss)), Image.Resampling.LANCZOS)
    _alpha_composite_safe(canvas, rib_1x, 0, y - (pad_ss // ss))


def _apply_sticker_outline_and_shadow(
    img: Image.Image,
    outline_px: int,
    outline_rgb: tuple[int, int, int],
    shadow_offset: tuple[int, int],
    shadow_blur: int,
    shadow_alpha: int,
) -> tuple[Image.Image, int]:
    """Wrap an RGBA cutout sprite with a smooth circular white sticker border and soft drop shadow."""
    src = img.convert("RGBA")
    pad = max(outline_px, 0) + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + shadow_blur * 2 + 8
    cw = src.width + pad * 2
    ch = src.height + pad * 2
    padded = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    padded.paste(src, (pad, pad))

    alpha_arr = np.array(padded.getchannel("A"), dtype=np.uint8)
    outline_arr = _dilate_alpha_circular(alpha_arr, outline_px) if outline_px > 0 else alpha_arr

    out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if shadow_alpha > 0:
        sh_m = Image.fromarray(outline_arr, mode="L")
        if shadow_blur > 0:
            sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
        sh_scaled = (np.array(sh_m, dtype=np.float32) * (shadow_alpha / 255.0)).astype(np.uint8)
        sh_layer = Image.new("RGBA", (cw, ch), (14, 16, 24, 0))
        sh_layer.putalpha(Image.fromarray(sh_scaled, mode="L"))
        shifted = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        shifted.paste(sh_layer, shadow_offset)
        out.alpha_composite(shifted)

    if outline_px > 0:
        rim = Image.new("RGBA", (cw, ch), outline_rgb + (0,))
        rim.putalpha(Image.fromarray(outline_arr, mode="L"))
        out.alpha_composite(rim)

    out.alpha_composite(padded)
    return out, pad


def _resolve_character_sprite(
    char_cfg: dict[str, Any],
    char_id: str,
    expression: str,
    mouth: str,
    prefer_thumb_pose: bool,
    asset_root_override: str | Path | None,
) -> Optional[Path]:
    adir = (
        Path(asset_root_override) / char_id
        if asset_root_override is not None
        else resolve_repo_path(char_cfg.get("asset_dir", f"assets/characters/{char_id}"))
    )
    if not adir.exists():
        return None
    if prefer_thumb_pose:
        thumb_poses = char_cfg.get("thumb_poses") or {}
        for rel in thumb_poses.values():
            if rel and (adir / rel).is_file():
                return adir / rel
    exprs = char_cfg.get("expressions") or {}
    key_mouth = "mouth_open" if mouth == "open" else "mouth_closed"
    alt_mouth = "mouth_closed" if mouth == "open" else "mouth_open"
    for cand in (expression, "happy", "surprised", "smug", "neutral"):
        pair = exprs.get(cand)
        if not pair:
            continue
        for mk in (key_mouth, alt_mouth):
            rel = pair.get(mk)
            if rel and (adir / rel).is_file():
                return adir / rel
    return None


def _draw_inset_image(
    canvas: Image.Image,
    inset_path: Optional[Path],
    thumb_cfg: dict[str, Any],
) -> None:
    if inset_path is None or not inset_path.is_file():
        return
    icfg = thumb_cfg.get("inset") or {}
    cx = int(icfg.get("center_x", 470))
    cy = int(icfg.get("center_y", 602))
    max_w = int(icfg.get("max_width", 230))
    max_h = int(icfg.get("max_height", 195))
    rot = float(icfg.get("rotate_deg", -6.0))
    outline_px = int(icfg.get("sticker_outline_px", 6))
    outline_rgb = _rgb(icfg.get("sticker_outline_rgb"), (255, 255, 255))
    sh_alpha = int(icfg.get("shadow_alpha", 125))

    im = Image.open(inset_path).convert("RGBA")
    alpha_min = int(np.array(im.getchannel("A")).min())
    is_cutout = alpha_min < 250

    if is_cutout:
        bbox = im.getbbox()
        if bbox:
            im = im.crop(bbox)
        scale = min(max_w / max(1, im.width), max_h / max(1, im.height))
        rw = max(1, int(round(im.width * scale)))
        rh = max(1, int(round(im.height * scale)))
        resized = im.resize((rw, rh), Image.Resampling.LANCZOS)
        if abs(rot) > 0.1:
            resized = resized.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)
        sticker, _ = _apply_sticker_outline_and_shadow(
            resized,
            outline_px=outline_px,
            outline_rgb=outline_rgb,
            shadow_offset=(4, 6),
            shadow_blur=8,
            shadow_alpha=sh_alpha,
        )
    else:
        scale = min(max_w / max(1, im.width), max_h / max(1, im.height))
        rw = max(1, int(round(im.width * scale)))
        rh = max(1, int(round(im.height * scale)))
        resized = im.resize((rw, rh), Image.Resampling.LANCZOS)
        framed = Image.new("RGBA", (rw + outline_px * 2, rh + outline_px * 2), outline_rgb + (255,))
        framed.paste(resized, (outline_px, outline_px))
        if abs(rot) > 0.1:
            framed = framed.rotate(rot, resample=Image.Resampling.BICUBIC, expand=True)
        sticker, _ = _apply_sticker_outline_and_shadow(
            framed,
            outline_px=0,
            outline_rgb=outline_rgb,
            shadow_offset=(5, 7),
            shadow_blur=9,
            shadow_alpha=sh_alpha,
        )

    _alpha_composite_safe(canvas, sticker, cx - sticker.width // 2, cy - sticker.height // 2)


def _merge_thumbnail_spec(
    script: EpisodeScript,
    overrides: ThumbnailSpec | dict[str, Any] | None,
) -> ThumbnailSpec:
    base = script.thumbnail.model_dump() if script.thumbnail is not None else {}
    ov_dict: dict[str, Any] = {}
    if isinstance(overrides, ThumbnailSpec):
        ov_dict = overrides.model_dump(exclude_none=True)
    elif isinstance(overrides, dict):
        ov_dict = {k: v for k, v in overrides.items() if v is not None}

    merged = dict(base)
    for k, v in ov_dict.items():
        if k in ("left_character", "right_character") and isinstance(v, dict):
            prev = merged.get(k) if isinstance(merged.get(k), dict) else {}
            merged[k] = {**prev, **{sk: sv for sk, sv in v.items() if sv is not None}}
        else:
            merged[k] = v
    return ThumbnailSpec.model_validate(merged)


def _resolve_background_photo(
    spec: ThumbnailSpec,
    media_index: Optional[MediaIndex],
) -> Optional[Path]:
    if spec.bg_image:
        p = Path(spec.bg_image)
        if not p.is_absolute():
            p = resolve_repo_path(spec.bg_image)
        if p.is_file():
            return p
    if media_index is not None:
        if spec.bg_shot_id:
            for m in media_index.matches:
                if m.shot_id == spec.bg_shot_id and m.local_path and Path(m.local_path).is_file():
                    return Path(m.local_path)
        for m in media_index.matches:
            if m.status == "matched_photo" and m.local_path and Path(m.local_path).is_file():
                return Path(m.local_path)
    return None


def _draw_headline_sparkles(
    canvas: Image.Image,
    positions: list[tuple[float, float, float]],
    is_sizzle: bool,
) -> None:
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    for cx, cy, size in positions:
        if is_sizzle:
            # Soft warm glow halo behind sparkle
            halo = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
            hd = ImageDraw.Draw(halo, "RGBA")
            r_h = size * 1.15
            hd.ellipse((cx - r_h, cy - r_h, cx + r_h, cy + r_h), fill=(255, 224, 128, 115))
            halo = halo.filter(ImageFilter.GaussianBlur(radius=max(2.0, size * 0.45)))
            canvas.alpha_composite(halo)
            _draw_four_point_star(od, cx, cy, size, size * 0.24, (255, 250, 222, 245))
        else:
            _draw_four_point_star(od, cx, cy, size, size * 0.30, (248, 212, 86, 225))
    canvas.alpha_composite(overlay)


def generate_thumbnail_template(
    script: EpisodeScript,
    out_png: str | Path,
    media_index: Optional[MediaIndex] = None,
    characters_dir: str | Path | None = None,
    asset_root_override: str | Path | None = None,
    overrides: ThumbnailSpec | dict[str, Any] | None = None,
    layout_path: str | Path | None = None,
) -> Path:
    proj = load_project_config()
    layout = load_layout_config(layout_path=layout_path)
    thumb_cfg = layout.get("thumbnail") or {}
    vspec = proj.get("video_spec", {})
    w = int(thumb_cfg.get("width", vspec.get("thumbnail_width", 1280)))
    h = int(thumb_cfg.get("height", vspec.get("thumbnail_height", 720)))

    spec = _merge_thumbnail_spec(script, overrides)
    presets = thumb_cfg.get("presets") or {}
    preset_name = spec.preset or str(thumb_cfg.get("default_preset", "basic_split"))
    if preset_name not in presets:
        preset_name = "basic_split" if "basic_split" in presets else next(iter(presets), "basic_split")
    preset_cfg = presets.get(preset_name) or {}
    is_sizzle = preset_cfg.get("layout_mode") == "full_scrim"

    # Resolve copy slots with safe backward-compatible fallbacks
    tag_text = spec.tag if spec.tag is not None else str(thumb_cfg.get("default_tag", "徹底解説"))
    headline_top = spec.headline_top if spec.headline_top is not None else (script.subtitle.split("＆")[0][:11] if script.subtitle else "知ってた!?")
    headline_main = spec.headline_main if spec.headline_main is not None else script.title[:12]
    subcopy_text = spec.subcopy if spec.subcopy is not None else (script.subtitle[:16] if script.subtitle else str(thumb_cfg.get("default_subcopy", "わかりやすく徹底解説！")))
    auto_boost = bool(thumb_cfg.get("auto_boost_digits", True) if spec.auto_boost_digits is None else spec.auto_boost_digits)
    emphasis_scale = float(thumb_cfg.get("emphasis_scale", 1.22))

    # 1. Background photo & preset backdrop
    photo_path = _resolve_background_photo(spec, media_index)
    focal_x = 0.5 if spec.bg_focal_x is None else float(spec.bg_focal_x)
    focal_y = 0.5 if spec.bg_focal_y is None else float(spec.bg_focal_y)
    canvas = _compose_photo_background(photo_path, w, h, preset_cfg, focal_x=focal_x, focal_y=focal_y)

    show_speedlines = bool(preset_cfg.get("show_speedlines", False) if spec.show_speedlines is None else spec.show_speedlines)
    show_sparkles = bool(preset_cfg.get("show_sparkles", True) if spec.show_sparkles is None else spec.show_sparkles)
    show_watermark = bool(
        preset_cfg.get("show_watermark", False)
        if spec.show_watermark is None
        else spec.show_watermark
    )

    if is_sizzle:
        _draw_sizzle_scrim_and_gold_border(canvas, preset_cfg)
    else:
        if show_speedlines:
            _draw_speedlines(canvas, center_x=w * 0.78, center_y=h * 0.42, alpha=int(preset_cfg.get("speedlines_alpha", 56)))
        _draw_basic_split_panel_and_border(canvas, preset_cfg)

    # 2. Optional custom watermark or configured polygon in top-right zone
    wm_path: Optional[Path] = None
    if spec.watermark_image:
        cand = Path(spec.watermark_image)
        if not cand.is_absolute():
            cand = resolve_repo_path(spec.watermark_image)
        if cand.is_file():
            wm_path = cand
    if wm_path is not None or show_watermark:
        _draw_thumbnail_watermark(canvas, thumb_cfg, w, h, custom_watermark_path=wm_path)

    # Determine active character slots early so subcopy ribbon clears the left character
    char_cfg_global = thumb_cfg.get("characters") or {}
    char_mode = spec.character_mode or str(char_cfg_global.get("default_mode", "dual"))
    has_left = char_mode in ("dual", "single_left")
    has_right = char_mode in ("dual", "single_right")

    # 3. Category tag + headlines + subcopy ribbon (ribbon sits behind characters)
    _draw_category_tag(canvas, tag_text, preset_cfg, thumb_cfg)
    _draw_subcopy_ribbon(canvas, subcopy_text, preset_cfg, thumb_cfg, has_left_char=has_left)

    top_style = preset_cfg.get("headline_top") or {}
    main_style = preset_cfg.get("headline_main") or {}

    if headline_top:
        top_img, top_pad = _render_headline_layer(headline_top, top_style, thumb_cfg, emphasis_scale, auto_boost)
        _alpha_composite_safe(canvas, top_img, int(top_style.get("x", 42)) - top_pad, int(top_style.get("y", 128)) - top_pad)
    if headline_main:
        main_img, main_pad = _render_headline_layer(headline_main, main_style, thumb_cfg, emphasis_scale, auto_boost)
        _alpha_composite_safe(canvas, main_img, int(main_style.get("x", 42)) - main_pad, int(main_style.get("y", 258)) - main_pad)

    if show_sparkles:
        if is_sizzle:
            _draw_headline_sparkles(
                canvas,
                [(44, 118, 15), (776, 122, 17), (794, 290, 15), (762, 502, 13)],
                is_sizzle=True,
            )
        else:
            _draw_headline_sparkles(
                canvas,
                [(795, 136, 18), (852, 82, 13), (1210, 286, 15), (904, 520, 14)],
                is_sizzle=False,
            )

    # 4. Optional inset prop (e.g. featured item cutout PNG)
    inset_path: Optional[Path] = None
    if spec.inset_image:
        cand = Path(spec.inset_image)
        if not cand.is_absolute():
            cand = resolve_repo_path(spec.inset_image)
        if cand.is_file():
            inset_path = cand
    if inset_path is not None:
        _draw_inset_image(canvas, inset_path, thumb_cfg)

    # 5. Characters (drawn last so white sticker borders pop cleanly over outer frame & ribbon edge)
    left_slot: ThumbnailCharacterSlot = spec.left_character or ThumbnailCharacterSlot()
    right_slot: ThumbnailCharacterSlot = spec.right_character or ThumbnailCharacterSlot()

    left_cid = left_slot.char_id or str(char_cfg_global.get("left_char_id", script.cast[0] if script.cast else "host_a"))
    right_cid = right_slot.char_id or str(
        char_cfg_global.get("right_char_id", script.cast[1] if len(script.cast) > 1 else "host_b")
    )
    active_cids: list[str] = []
    if has_left:
        active_cids.append(left_cid)
    if has_right and right_cid not in active_cids:
        active_cids.append(right_cid)

    cast_cfgs: dict[str, dict[str, Any]] = {}
    if active_cids:
        for cid in active_cids:
            try:
                cast_cfgs.update(
                    load_cast_configs(
                        [cid],
                        characters_dir=characters_dir,
                        asset_root_override=asset_root_override,
                    )
                )
            except FileNotFoundError:
                continue

    sprite_h_base = int(char_cfg_global.get("sprite_height", 495))
    bottom_overflow = int(char_cfg_global.get("bottom_overflow_px", 150))
    prefer_thumb = bool(char_cfg_global.get("prefer_thumb_pose", True))
    sticker_px = int(char_cfg_global.get("sticker_outline_px", 9))
    sticker_rgb = _rgb(char_cfg_global.get("sticker_outline_rgb"), (255, 255, 255))
    sh_off_raw = char_cfg_global.get("shadow_offset", [5, 7])
    sh_off = (int(sh_off_raw[0]), int(sh_off_raw[1]))
    sh_blur = int(char_cfg_global.get("shadow_blur", 10))
    sh_alpha = int(char_cfg_global.get("shadow_alpha", 135))

    placements: list[tuple[str, ThumbnailCharacterSlot, int, str, str]] = []
    if has_left and left_cid in cast_cfgs:
        placements.append(
            (
                left_cid,
                left_slot,
                int(char_cfg_global.get("left_center_x", 155)),
                left_slot.expression or str(char_cfg_global.get("left_expression", "smug")),
                left_slot.mouth or str(char_cfg_global.get("left_mouth", "open")),
            )
        )
    if has_right and right_cid in cast_cfgs:
        placements.append(
            (
                right_cid,
                right_slot,
                int(char_cfg_global.get("right_center_x", 1122)),
                right_slot.expression or str(char_cfg_global.get("right_expression", "surprised")),
                right_slot.mouth or str(char_cfg_global.get("right_mouth", "open")),
            )
        )

    for cid, slot_cfg, center_x, expr, mouth in placements:
        cfg = cast_cfgs[cid]
        sp_path = _resolve_character_sprite(cfg, cid, expr, mouth, prefer_thumb, asset_root_override)
        if sp_path is None:
            continue
        spr = Image.open(sp_path).convert("RGBA")
        do_flip = bool((cfg.get("art_spec") or {}).get("flip_x", False)) if slot_cfg.flip_x is None else bool(slot_cfg.flip_x)
        if do_flip:
            spr = spr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        bbox = spr.getbbox()
        if bbox:
            spr = spr.crop(bbox)
        target_h = max(32, int(round(sprite_h_base * float(slot_cfg.scale))))
        scale = target_h / max(1, spr.height)
        spr_res = spr.resize((max(1, int(round(spr.width * scale))), target_h), Image.Resampling.LANCZOS)
        outlined, pad = _apply_sticker_outline_and_shadow(
            spr_res,
            outline_px=sticker_px,
            outline_rgb=sticker_rgb,
            shadow_offset=sh_off,
            shadow_blur=sh_blur,
            shadow_alpha=sh_alpha,
        )
        paste_x = center_x + int(slot_cfg.offset_x) - (spr_res.width // 2) - pad
        paste_y = h + bottom_overflow + int(slot_cfg.offset_y) - target_h - pad
        _alpha_composite_safe(canvas, outlined, paste_x, paste_y)

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out, format="PNG")
    return out


def build_mobile_preview_sheet(
    items: list[tuple[str, Path, str] | tuple[str, Path, str, str]],
    out_png: str | Path,
) -> Path:
    """Render a YouTube mobile-feed simulation sheet (320x180 cards + bottom-right duration badges)."""
    proj = load_project_config()
    channel_name = str((proj.get("project") or {}).get("provisional_channel_name") or "My Commentary Studio")
    thumb_w, thumb_h = 320, 180
    card_pad_x, card_pad_y = 20, 18
    cols = 2 if len(items) > 1 else 1
    rows = max(1, math.ceil(len(items) / cols))
    header_h = 74
    cell_w = thumb_w + 260
    cell_h = thumb_h + 60
    sheet_w = card_pad_x * 2 + cols * cell_w + (cols - 1) * 20
    sheet_h = header_h + card_pad_y * 2 + rows * cell_h + (rows - 1) * 18

    sheet = Image.new("RGB", (sheet_w, sheet_h), (242, 244, 247))
    draw = ImageDraw.Draw(sheet, "RGBA")
    f_hdr = load_font(26, bold=True)
    f_lbl = load_font(17, bold=True)
    f_title = load_font(16, bold=True)
    f_meta = load_font(13, bold=False)
    f_dur = load_font(13, bold=True)

    draw.rectangle((0, 0, sheet_w, header_h), fill=(24, 34, 52))
    draw.text(
        (card_pad_x, 22),
        "YouTube スマホ一覧表示シミュレート（幅320px縮小・右下再生時間バッジ合成）",
        font=f_hdr,
        fill=(255, 255, 255),
    )

    for idx, entry in enumerate(items):
        label, thumb_path, duration_str = entry[0], entry[1], entry[2]
        mock_title = entry[3] if len(entry) >= 4 else "【徹底解説】テーマの秘密を\nわかりやすく解説！"
        r, c = divmod(idx, cols)
        x0 = card_pad_x + c * (cell_w + 20)
        y0 = header_h + card_pad_y + r * (cell_h + 18)

        draw.rounded_rectangle(
            (x0, y0, x0 + cell_w, y0 + cell_h),
            radius=12,
            fill=(255, 255, 255),
            outline=(214, 220, 230),
            width=2,
        )
        draw.text((x0 + 14, y0 + 10), label, font=f_lbl, fill=(28, 48, 86))

        tx = x0 + 14
        ty = y0 + 40
        src = Image.open(thumb_path).convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        # Round corners slightly like YouTube mobile UI
        mask = Image.new("L", (thumb_w, thumb_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, thumb_w, thumb_h), radius=10, fill=255)
        sheet.paste(src, (tx, ty), mask)

        # Draw realistic YouTube duration pill in exact bottom-right safe-area position (272..317, 158..177)
        pill_box = (tx + 266, ty + 154, tx + 314, ty + 174)
        draw.rounded_rectangle(pill_box, radius=4, fill=(12, 12, 12, 224))
        tb = draw.textbbox((0, 0), duration_str, font=f_dur)
        dw, dh = tb[2] - tb[0], tb[3] - tb[1]
        draw.text(
            (pill_box[0] + (pill_box[2] - pill_box[0] - dw) // 2 - tb[0], pill_box[1] + (pill_box[3] - pill_box[1] - dh) // 2 - tb[1]),
            duration_str,
            font=f_dur,
            fill=(255, 255, 255),
        )

        # Mock feed metadata next to thumbnail
        mx = tx + thumb_w + 16
        t_lines = mock_title.splitlines()[:2]
        for li, tln in enumerate(t_lines):
            draw.text((mx, ty + 6 + li * 22), tln, font=f_title, fill=(20, 24, 32))
        draw.text((mx, ty + 62), channel_name, font=f_meta, fill=(96, 104, 118))
        draw.text((mx, ty + 82), "1.8万回視聴 • 2日前", font=f_meta, fill=(96, 104, 118))
        draw.rounded_rectangle((mx, ty + 114, mx + 214, ty + 144), radius=6, fill=(238, 243, 252))
        draw.text((mx + 10, ty + 121), "右下バッジ・文字重なり確認OK", font=f_meta, fill=(32, 64, 118))

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG")
    return out


def _split_subtitle_hooks(subtitle: str) -> tuple[str, str]:
    s = (subtitle or "").strip()
    if not s:
        return "", ""
    parts = [p.strip() for p in re.split(r"[＆|｜]", s) if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return parts[0], ""


def _build_formulaic_titles(
    script: EpisodeScript,
    proj: Optional[dict[str, Any]] = None,
    cast_names: str = "",
) -> list[dict[str, str]]:
    """Generate 3 consistent title patterns reusable across every episode."""
    proj = proj or load_project_config()
    yt_cfg = proj.get("youtube") or {}
    genre_tag = str(yt_cfg.get("genre_tag") or "解説").strip()
    cast_label = cast_names or "・".join(script.cast) or "解説"

    hook1, hook2 = _split_subtitle_hooks(script.subtitle)
    main_hook = hook1 or "意外と知らない裏話"
    sub_hook = hook2 or main_hook

    tmpl_a = str(yt_cfg.get("title_template_a") or "【{genre_tag}】{main_hook}｜{title}")
    tmpl_b = str(yt_cfg.get("title_template_b") or "「{title}」の魅力を徹底解説！{sub_hook}【{cast_label}】")
    tmpl_c = str(yt_cfg.get("title_template_c") or "なぜ「{title}」は奥深いのか？{main_hook}【{genre_tag}】")

    fmt_ctx = {
        "genre_tag": genre_tag,
        "main_hook": main_hook,
        "sub_hook": sub_hook,
        "title": script.title,
        "cast_label": cast_label,
    }
    title_a = tmpl_a.format(**fmt_ctx)
    title_b = tmpl_b.format(**fmt_ctx)
    title_c = tmpl_c.format(**fmt_ctx)
    if len(title_c) > 58:
        title_c = f"なぜ「{script.title}」は奥深いのか？わかりやすく徹底解説【{genre_tag}】"

    return [
        {"pattern": "型A（フック先行・好奇心型）", "title": title_a},
        {"pattern": "型B（魅力訴求・見どころ型）", "title": title_b},
        {"pattern": "型C（疑問・深掘り解説型）", "title": title_c},
    ]


def _build_episode_tags(
    script: EpisodeScript,
    proj: Optional[dict[str, Any]] = None,
    cast_cfgs: Optional[dict[str, dict[str, Any]]] = None,
) -> list[str]:
    proj = proj or load_project_config()
    yt_cfg = proj.get("youtube") or {}
    base_tags: list[str] = [str(t).strip() for t in (yt_cfg.get("base_tags") or []) if str(t).strip()]
    if cast_cfgs:
        for cid in script.cast:
            cname = str((cast_cfgs.get(cid) or {}).get("name") or "").strip()
            if cname:
                base_tags.append(cname)
    base_tags.append(script.title)

    extracted: list[str] = list(script.tags)

    corpus = " ".join(
        [
            script.title,
            script.subtitle,
            *script.sources,
            *(s.title for s in script.sections),
            *(sh.title for sh in script.shots),
        ]
    )
    for m in re.findall(r"「([^「」]{2,18})」", corpus):
        tok = m.strip()
        if "ただの" in tok:
            continue
        extracted.append(tok)

    for kw in (yt_cfg.get("auto_extract_keywords") or []):
        kw_s = str(kw).strip()
        if kw_s and kw_s in corpus:
            extracted.append(kw_s)

    dedup: list[str] = []
    seen: set[str] = set()
    for t in [*base_tags, *extracted]:
        val = t.strip()
        if not val or val in seen:
            continue
        seen.add(val)
        dedup.append(val)
        if len(dedup) >= 15:
            break
    return dedup


def build_youtube_kit(
    script: EpisodeScript,
    audio_dir: str | Path,
    out_dir: str | Path,
    media_index: Optional[MediaIndex] = None,
    characters_dir: str | Path | None = None,
    asset_root_override: str | Path | None = None,
    thumbnail_overrides: ThumbnailSpec | dict[str, Any] | None = None,
) -> dict[str, Any]:
    proj = load_project_config()
    comp_cfg = proj.get("compliance") or {}
    yt_cfg = proj.get("youtube") or {}
    disclaimer = str(comp_cfg.get("disclaimer") or "").strip()
    cast_credit_suffix = str(comp_cfg.get("cast_credit_suffix") or "").strip()
    checklist = list(comp_cfg.get("youtube_checklist") or [])
    chapters = compute_chapter_timestamps(script, audio_dir=audio_dir)

    cast_cfgs = load_cast_configs(
        script.cast,
        characters_dir=characters_dir,
        asset_root_override=asset_root_override,
    )
    cast_names = (
        "・".join(cast_cfgs[c].get("name", c) for c in script.cast if c in cast_cfgs)
        or "・".join(script.cast)
        or "解説キャスター"
    )

    titled_patterns = _build_formulaic_titles(script, proj=proj, cast_names=cast_names)
    title_variants = [tp["title"] for tp in titled_patterns]

    chapter_lines = "\n".join(f"{c['timestamp']} {c['title']}" for c in chapters)
    merged_bgm_credits: list[str] = []
    for item in [*script.bgm_credits, *((proj.get("audio_policy") or {}).get("default_credits") or [])]:
        txt = str(item).strip()
        if not txt:
            continue
        if txt not in merged_bgm_credits:
            merged_bgm_credits.append(txt)

    if merged_bgm_credits:
        fmt_credits: list[str] = []
        for b in merged_bgm_credits:
            if b.startswith(("http://", "https://")):
                fmt_credits.append(f"  {b}")
            else:
                fmt_credits.append(f"・{b}")
        bgm_lines = "\n".join(fmt_credits)
    else:
        bgm_lines = "・（使用BGM・SEクレジットを記載）"

    source_lines = "\n".join(f"・{s}" for s in script.sources) if script.sources else "・一次取材・公式発表情報"
    intro_tmpl = str(yt_cfg.get("description_intro_template") or "「{title}」をわかりやすく解説する動画です！")
    cta_line = str(
        yt_cfg.get("description_cta")
        or "面白かったら高評価・チャンネル登録で応援していただけると嬉しいです！（感想コメントもお気軽にどうぞ）"
    )
    cast_line = f"・{cast_names}{cast_credit_suffix}" if cast_credit_suffix else f"・{cast_names}"

    desc_parts = [
        intro_tmpl.format(title=script.title, subtitle=script.subtitle),
        cta_line,
        "",
        "▼チャプター",
        chapter_lines,
        "",
        "▼出演キャラクター",
        cast_line,
        "",
        "▼参考・一次情報",
        source_lines,
        "",
        "▼使用BGM・SE",
        bgm_lines,
    ]
    if disclaimer:
        desc_parts.extend(["", "▼権利表記・ガイドライン準拠", disclaimer])

    description = "\n".join(desc_parts).strip() + "\n"

    tags = _build_episode_tags(script, proj=proj, cast_cfgs=cast_cfgs)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    thumb_path = generate_thumbnail_template(
        script,
        out_png=out_p / "thumbnail_1280x720.png",
        media_index=media_index,
        characters_dir=characters_dir,
        asset_root_override=asset_root_override,
        overrides=thumbnail_overrides,
    )

    payload = {
        "episode_id": script.episode_id,
        "title_variants": title_variants,
        "title_patterns": titled_patterns,
        "description": description,
        "chapters": chapters,
        "tags": tags,
        "thumbnail_path": str(thumb_path.resolve()),
        "compliance_checklist": checklist,
        "disclaimer_included": (not disclaimer) or (disclaimer in description),
    }

    (out_p / "youtube_metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    md_lines = [
        f"# YouTube 投稿キット：{script.title}",
        "",
        "## タイトル案（3パターン・全話共通フォーマット）",
        *[f"{i}. **{tp['pattern']}**：{tp['title']}" for i, tp in enumerate(titled_patterns, 1)],
        "",
        "## 概要欄（そのままコピー可能）",
        "```text",
        description.rstrip(),
        "```",
        "",
        "## 推奨タグ（そのままコピー可能）",
        ",".join(tags),
        "",
        "## YouTube公開前・コンプライアンス チェックリスト",
        *[f"- [ ] {item}" for item in checklist],
    ]
    (out_p / "youtube_metadata.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return payload
