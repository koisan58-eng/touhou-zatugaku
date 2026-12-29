from __future__ import annotations

import io
import os
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config_loader import load_project_config


def _detect_image_mime(data: bytes) -> str:
    """Detect image MIME type from magic bytes (some saved .png files contain JPEG bytes)."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def clean_alpha_array(img: Image.Image, alpha_threshold: int = 30) -> Image.Image:
    """Zero out low-alpha halo noise (<threshold) and despill semi-transparent green fringe."""
    rgba = img.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)

    alpha = arr[:, :, 3]
    arr[alpha < alpha_threshold, 3] = 0

    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    edge_mask = (arr[:, :, 3] > 0) & (arr[:, :, 3] < 245) & (g > np.maximum(r, b) + 15)
    g[edge_mask] = np.maximum(r[edge_mask], b[edge_mask])
    arr[:, :, 1] = np.clip(g, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode="RGBA")


def cleanup_cutout_rgba(
    src_path: str | Path,
    dst_path: str | Path,
    target_size: int = 2048,
    alpha_threshold: int = 30,
) -> Path:
    """Remove low-alpha halo noise (<30) and residual green spill, then fit onto square 2048x2048 RGBA."""
    cleaned = clean_alpha_array(Image.open(src_path), alpha_threshold=alpha_threshold)
    bbox = cleaned.getbbox()
    if bbox:
        cleaned = cleaned.crop(bbox)

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    max_dim = int(target_size * 0.92)
    scale = min(max_dim / max(1, cleaned.width), max_dim / max(1, cleaned.height))
    new_w = max(1, int(round(cleaned.width * scale)))
    new_h = max(1, int(round(cleaned.height * scale)))
    resized = cleaned.resize((new_w, new_h), Image.Resampling.LANCZOS)
    paste_x = (target_size - new_w) // 2
    paste_y = target_size - new_h - int(target_size * 0.02)
    canvas.alpha_composite(resized, (paste_x, max(0, paste_y)))
    canvas = clean_alpha_array(canvas, alpha_threshold=alpha_threshold)

    out = Path(dst_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return out


def normalize_character_expression_pairs(
    raw_cutout_paths: dict[str, Path],
    out_dir: Path,
    target_size: int = 2048,
    alpha_threshold: int = 30,
) -> dict[str, dict[str, Any]]:
    """Normalize closed/open sprite pairs using each pair's shared union bbox for 0-px lip-sync jitter.

    Keys in raw_cutout_paths should be '<expr>_closed' and '<expr>_open'.
    Both frames of a pair are resized to the same working size, cleaned, cropped with the exact same
    union bounding box, scaled by the same factor, and pasted at the exact same coordinates.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: dict[str, dict[str, Path]] = {}
    for key, path in raw_cutout_paths.items():
        if key.endswith("_closed"):
            expr = key[: -len("_closed")]
            pairs.setdefault(expr, {})["closed"] = Path(path)
        elif key.endswith("_open"):
            expr = key[: -len("_open")]
            pairs.setdefault(expr, {})["open"] = Path(path)
        else:
            raise ValueError(f"Expected key ending in _closed or _open, got: {key}")

    max_dim = int(target_size * 0.92)
    bottom_margin = int(target_size * 0.02)
    stats: dict[str, dict[str, Any]] = {}

    for expr, frame_map in sorted(pairs.items()):
        if not frame_map:
            continue
        cleaned_frames: dict[str, Image.Image] = {}
        for state, src_p in frame_map.items():
            im = clean_alpha_array(Image.open(src_p), alpha_threshold=alpha_threshold)
            if im.size != (target_size, target_size):
                im = im.resize((target_size, target_size), Image.Resampling.LANCZOS)
                im = clean_alpha_array(im, alpha_threshold=alpha_threshold)
            cleaned_frames[state] = im

        # Compute union bbox across closed & open so lip-sync has zero jitter
        bboxes = [im.getbbox() for im in cleaned_frames.values() if im.getbbox() is not None]
        if bboxes:
            x0 = min(b[0] for b in bboxes)
            y0 = min(b[1] for b in bboxes)
            x1 = max(b[2] for b in bboxes)
            y1 = max(b[3] for b in bboxes)
            union_bbox = (x0, y0, x1, y1)
        else:
            union_bbox = (0, 0, target_size, target_size)

        bbox_w = max(1, union_bbox[2] - union_bbox[0])
        bbox_h = max(1, union_bbox[3] - union_bbox[1])
        scale = min(max_dim / bbox_w, max_dim / bbox_h)
        new_w = max(1, int(round(bbox_w * scale)))
        new_h = max(1, int(round(bbox_h * scale)))
        paste_x = (target_size - new_w) // 2
        paste_y = max(0, target_size - new_h - bottom_margin)

        for state, im in cleaned_frames.items():
            cropped = im.crop(union_bbox)
            resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
            canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
            canvas.alpha_composite(resized, (paste_x, paste_y))

            out_name = f"{expr}_{state}.png"
            out_path = out_dir / out_name
            canvas.save(out_path, format="PNG")

            arr = np.array(canvas, dtype=np.uint8)
            alpha = arr[:, :, 3]
            corners_zero = bool(
                alpha[0, 0] == 0
                and alpha[0, -1] == 0
                and alpha[-1, 0] == 0
                and alpha[-1, -1] == 0
            )
            nonzero_ratio = float(np.count_nonzero(alpha > 0) / float(alpha.size))
            stats[f"{expr}_{state}"] = {
                "path": str(out_path),
                "size": [target_size, target_size],
                "mode": canvas.mode,
                "union_bbox": list(union_bbox),
                "resized_wh": [new_w, new_h],
                "paste_xy": [paste_x, paste_y],
                "corners_alpha_zero": corners_zero,
                "opaque_ratio": round(nonzero_ratio, 4),
            }

    return stats


def normalize_animation_frames(
    raw_cutout_paths: list[str | Path],
    out_paths: list[str | Path],
    target_width: int = 1600,
    target_height: int = 1200,
    alpha_threshold: int = 30,
) -> list[dict[str, Any]]:
    """Normalize multi-frame stop-motion cutouts using a shared union bbox for 0-px jitter."""
    if len(raw_cutout_paths) != len(out_paths):
        raise ValueError(
            f"raw_cutout_paths ({len(raw_cutout_paths)}) and out_paths ({len(out_paths)}) must match length."
        )
    if not raw_cutout_paths:
        return []

    cleaned_frames: list[Image.Image] = []
    for src_p in raw_cutout_paths:
        im = clean_alpha_array(Image.open(src_p), alpha_threshold=alpha_threshold)
        if im.size != (target_width, target_height):
            im = im.resize((target_width, target_height), Image.Resampling.LANCZOS)
            im = clean_alpha_array(im, alpha_threshold=alpha_threshold)
        cleaned_frames.append(im)

    bboxes = [im.getbbox() for im in cleaned_frames if im.getbbox() is not None]
    if bboxes:
        union_bbox = (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        )
    else:
        union_bbox = (0, 0, target_width, target_height)

    max_w = int(target_width * 0.94)
    max_h = int(target_height * 0.92)
    bottom_margin = int(target_height * 0.02)

    bbox_w = max(1, union_bbox[2] - union_bbox[0])
    bbox_h = max(1, union_bbox[3] - union_bbox[1])
    scale = min(max_w / bbox_w, max_h / bbox_h)
    new_w = max(1, int(round(bbox_w * scale)))
    new_h = max(1, int(round(bbox_h * scale)))
    paste_x = (target_width - new_w) // 2
    paste_y = max(0, target_height - new_h - bottom_margin)

    stats: list[dict[str, Any]] = []
    for im, dst_p in zip(cleaned_frames, out_paths):
        cropped = im.crop(union_bbox)
        resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (target_width, target_height), (0, 0, 0, 0))
        canvas.alpha_composite(resized, (paste_x, paste_y))

        out_path = Path(dst_p)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="PNG")

        arr = np.array(canvas, dtype=np.uint8)
        alpha = arr[:, :, 3]
        corners_zero = bool(
            alpha[0, 0] == 0
            and alpha[0, -1] == 0
            and alpha[-1, 0] == 0
            and alpha[-1, -1] == 0
        )
        nonzero_ratio = float(np.count_nonzero(alpha > 0) / float(alpha.size))
        stats.append(
            {
                "path": str(out_path),
                "size": [target_width, target_height],
                "mode": canvas.mode,
                "union_bbox": list(union_bbox),
                "resized_wh": [new_w, new_h],
                "paste_xy": [paste_x, paste_y],
                "corners_alpha_zero": corners_zero,
                "opaque_ratio": round(nonzero_ratio, 4),
            }
        )

    return stats


def align_cutout_to_reference(
    src_path: str | Path,
    ref_path: str | Path,
    dst_path: str | Path,
    target_size: int = 2048,
    alpha_threshold: int = 30,
) -> dict[str, Any]:
    """Align a cutout RGBA sprite onto a reference sprite canvas by maximizing alpha IoU."""
    src_im = clean_alpha_array(Image.open(src_path), alpha_threshold=alpha_threshold)
    ref_im = clean_alpha_array(Image.open(ref_path), alpha_threshold=alpha_threshold)

    if ref_im.size != (target_size, target_size):
        ref_im = ref_im.resize((target_size, target_size), Image.Resampling.LANCZOS)
        ref_im = clean_alpha_array(ref_im, alpha_threshold=alpha_threshold)

    ref_bbox = ref_im.getbbox()
    src_bbox = src_im.getbbox()
    if ref_bbox is None or src_bbox is None:
        raise ValueError("Source or reference cutout is completely transparent.")

    ref_x0, ref_y0, ref_x1, ref_y1 = ref_bbox
    ref_w = max(1, ref_x1 - ref_x0)
    ref_h = max(1, ref_y1 - ref_y0)

    src_crop = src_im.crop(src_bbox)
    src_w, src_h = src_crop.size

    # Initial aspect-preserving fit centered on the reference bbox (anchored by height)
    base_scale = min(ref_w / float(max(1, src_w)), ref_h / float(max(1, src_h)))
    # Blend slightly toward height-only match if aspect ratios are very close
    h_scale = ref_h / float(max(1, src_h))
    if abs((src_w * h_scale) - ref_w) / float(ref_w) < 0.08:
        base_scale = h_scale

    # Fast coarse-to-fine alpha IoU search on 256px working masks
    search_sz = 256
    f_ratio = search_sz / float(target_size)
    ref_small_alpha = np.array(
        ref_im.getchannel("A").resize((search_sz, search_sz), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    ref_mask_s = ref_small_alpha > 127
    ref_area_s = int(np.count_nonzero(ref_mask_s))
    ref_cx = (ref_x0 + ref_x1) / 2.0
    ref_cy = (ref_y0 + ref_y1) / 2.0

    src_alpha_crop = src_crop.getchannel("A")

    def _eval_candidate(scale_mul: float, dx: int, dy: int) -> tuple[float, float]:
        sc = base_scale * scale_mul
        cw_s = max(1, int(round(src_w * sc * f_ratio)))
        ch_s = max(1, int(round(src_h * sc * f_ratio)))
        px_s = int(round((ref_cx + dx - (src_w * sc) / 2.0) * f_ratio))
        py_s = int(round((ref_cy + dy - (src_h * sc) / 2.0) * f_ratio))

        resized_a = src_alpha_crop.resize((cw_s, ch_s), Image.Resampling.BILINEAR)
        canvas_a = Image.new("L", (search_sz, search_sz), 0)
        canvas_a.paste(resized_a, (px_s, py_s))
        cand_arr = np.array(canvas_a, dtype=np.uint8)
        cand_mask = cand_arr > 127
        inter = int(np.count_nonzero(ref_mask_s & cand_mask))
        union = int(np.count_nonzero(ref_mask_s | cand_mask))
        iou = inter / float(max(1, union))
        # Tie-breaker: lower silhouette L1 difference (weighted softly on lower half)
        diff = np.abs(cand_arr.astype(np.int16) - ref_small_alpha.astype(np.int16))
        l1_lower = float(diff[search_sz // 2 :, :].mean())
        return iou, -l1_lower

    best_score = (-1.0, -1e9)
    best_params = (1.0, 0, 0)

    # Coarse pass
    for sm in [0.985, 0.990, 0.995, 1.000, 1.005, 1.010, 1.015]:
        for dx in range(-12, 13, 4):
            for dy in range(-12, 13, 4):
                sc_val = _eval_candidate(sm, dx, dy)
                if sc_val > best_score:
                    best_score = sc_val
                    best_params = (sm, dx, dy)

    # Fine pass around coarse best
    c_sm, c_dx, c_dy = best_params
    for dsm in [-0.004, -0.002, 0.0, 0.002, 0.004]:
        sm = max(0.97, min(1.03, c_sm + dsm))
        for dx in range(c_dx - 3, c_dx + 4):
            for dy in range(c_dy - 3, c_dy + 4):
                if abs(dx) > 16 or abs(dy) > 16:
                    continue
                sc_val = _eval_candidate(sm, dx, dy)
                if sc_val > best_score:
                    best_score = sc_val
                    best_params = (sm, dx, dy)

    best_sm, best_dx, best_dy = best_params
    final_scale = base_scale * best_sm
    new_w = max(1, int(round(src_w * final_scale)))
    new_h = max(1, int(round(src_h * final_scale)))
    paste_x = int(round(ref_cx + best_dx - new_w / 2.0))
    paste_y = int(round(ref_cy + best_dy - new_h / 2.0))

    resized = src_crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    # Safe paste supporting slight negative offsets if any
    src_x0 = max(0, -paste_x)
    src_y0 = max(0, -paste_y)
    dst_x0 = max(0, paste_x)
    dst_y0 = max(0, paste_y)
    if dst_x0 < target_size and dst_y0 < target_size and src_x0 < new_w and src_y0 < new_h:
        crop_fit = resized.crop((src_x0, src_y0, min(new_w, src_x0 + target_size - dst_x0), min(new_h, src_y0 + target_size - dst_y0)))
        canvas.alpha_composite(crop_fit, (dst_x0, dst_y0))

    canvas = clean_alpha_array(canvas, alpha_threshold=alpha_threshold)
    out_path = Path(dst_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")

    # Compute exact full-res alpha IoU
    cand_alpha = np.array(canvas.getchannel("A"), dtype=np.uint8)
    ref_alpha = np.array(ref_im.getchannel("A"), dtype=np.uint8)
    c_mask = cand_alpha > 127
    r_mask = ref_alpha > 127
    exact_inter = int(np.count_nonzero(c_mask & r_mask))
    exact_union = int(np.count_nonzero(c_mask | r_mask))
    exact_iou = exact_inter / float(max(1, exact_union))

    corners_zero = bool(
        cand_alpha[0, 0] == 0
        and cand_alpha[0, -1] == 0
        and cand_alpha[-1, 0] == 0
        and cand_alpha[-1, -1] == 0
    )
    aligned_bbox = canvas.getbbox()
    opaque_ratio = float(np.count_nonzero(cand_alpha > 0) / float(cand_alpha.size))

    return {
        "path": str(out_path),
        "size": [target_size, target_size],
        "mode": canvas.mode,
        "ref_bbox": list(ref_bbox),
        "aligned_bbox": list(aligned_bbox) if aligned_bbox else None,
        "best_scale_mul": round(best_sm, 4),
        "best_offset_xy": [best_dx, best_dy],
        "alpha_iou": round(exact_iou, 5),
        "corners_alpha_zero": corners_zero,
        "opaque_ratio": round(opaque_ratio, 4),
    }



def generate_image_gemini(
    prompt: str,
    out_path: str | Path,
    aspect_ratio: str = "16:9",
    reference_paths: list[str | Path] | None = None,
    execute: bool = False,
) -> dict[str, Any]:
    """Generate an illustration using Gemini Pro Image (dry-run unless execute=True)."""
    proj = load_project_config()
    model_name = proj.get("models", {}).get("image_model", "gemini-3-pro-image")
    unit_usd = float(proj.get("pricing_estimates_usd", {}).get("gemini_pro_image_per_image", 0.134))
    jpy = round(unit_usd * float(proj.get("pricing_estimates_usd", {}).get("jpy_per_usd", 155.0)), 1)

    if not execute:
        return {
            "dry_run": True,
            "model": model_name,
            "aspect_ratio": aspect_ratio,
            "estimated_usd": unit_usd,
            "estimated_jpy": jpy,
            "out_path": str(out_path),
        }

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is required when execute=True.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    contents: list[Any] = [prompt]
    for ref in reference_paths or []:
        p = Path(ref)
        raw_bytes = p.read_bytes()
        mime_type = _detect_image_mime(raw_bytes)
        contents.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime_type))

    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=aspect_ratio),
        ),
    )

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    for part in resp.candidates[0].content.parts:
        if part.inline_data is not None:
            raw_out = part.inline_data.data
            if dst.suffix.lower() == ".png" and _detect_image_mime(raw_out) != "image/png":
                Image.open(io.BytesIO(raw_out)).save(dst, format="PNG")
            else:
                dst.write_bytes(raw_out)
            return {"dry_run": False, "model": model_name, "out_path": str(dst)}
    raise RuntimeError("Gemini image response contained no image bytes.")


def remove_background_birefnet(
    src_path: str | Path,
    dst_path: str | Path,
    target_size: int = 2048,
    model: str = "General Use (Heavy)",
    operating_resolution: str = "2048x2048",
    normalize: bool = True,
    execute: bool = False,
) -> dict[str, Any]:
    """Remove background with fal-ai/birefnet/v2 and optionally clean/normalize RGBA cutout."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("bg_remove_endpoint", "fal-ai/birefnet/v2")
    unit_usd = float(proj.get("pricing_estimates_usd", {}).get("birefnet_per_image", 0.01))
    jpy = round(unit_usd * float(proj.get("pricing_estimates_usd", {}).get("jpy_per_usd", 155.0)), 1)

    if not execute:
        return {
            "dry_run": True,
            "endpoint": endpoint,
            "model": model,
            "operating_resolution": operating_resolution,
            "normalize": normalize,
            "estimated_usd": unit_usd,
            "estimated_jpy": jpy,
            "src_path": str(src_path),
            "dst_path": str(dst_path),
        }

    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY is required when execute=True.")

    import fal_client

    uploaded_url = fal_client.upload_file(str(src_path))
    result = fal_client.subscribe(
        endpoint,
        arguments={
            "image_url": uploaded_url,
            "model": model,
            "operating_resolution": operating_resolution,
            "output_format": "png",
            "refine_foreground": True,
        },
        with_logs=False,
    )
    out_url = (result.get("image") or {}).get("url")
    if not out_url:
        raise RuntimeError(f"BiRefNet returned no image URL: {result}")

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not normalize:
        urllib.request.urlretrieve(out_url, str(dst))
        return {"dry_run": False, "endpoint": endpoint, "model": model, "out_path": str(dst)}

    raw_cutout = dst.with_suffix(".raw_cutout.png")
    urllib.request.urlretrieve(out_url, str(raw_cutout))
    final_path = cleanup_cutout_rgba(raw_cutout, dst, target_size=target_size)
    raw_cutout.unlink(missing_ok=True)
    return {"dry_run": False, "endpoint": endpoint, "model": model, "out_path": str(final_path)}
