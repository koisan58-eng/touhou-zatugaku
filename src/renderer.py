from __future__ import annotations

import math
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config_loader import load_cast_configs, load_layout_config, load_project_config, resolve_repo_path
from .models import DialogueLine, EpisodeScript, InfoCard, MediaIndex, MediaMatch, ShotSpec


FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    str(Path.home() / ".local/share/fonts/NotoSansCJKjp-Bold.otf"),
    str(Path.home() / ".local/share/fonts/NotoSansJP-Bold.ttf"),
    "C:/Windows/Fonts/NotoSansJP-Bold.ttf",
    "C:/Windows/Fonts/NotoSansCJKjp-Bold.otf",
    "C:/Windows/Fonts/BIZ-UDGothicB.ttc",
    "C:/Windows/Fonts/YuGothB.ttc",
    "C:/Windows/Fonts/meiryob.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/NotoSansCJKjp-Bold.otf",
]

FONT_REGULAR_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
    "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    str(Path.home() / ".local/share/fonts/NotoSansCJKjp-Regular.otf"),
    str(Path.home() / ".local/share/fonts/NotoSansJP-Regular.ttf"),
    "C:/Windows/Fonts/NotoSansJP-Regular.ttf",
    "C:/Windows/Fonts/NotoSansCJKjp-Regular.otf",
    "C:/Windows/Fonts/BIZ-UDGothicR.ttc",
    "C:/Windows/Fonts/YuGothR.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/msgothic.ttc",
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/Library/Fonts/NotoSansCJKjp-Regular.otf",
]


def find_japanese_font_path(bold: bool = True) -> str:
    import os

    env_key = "STUDIO_FONT_BOLD" if bold else "STUDIO_FONT_REGULAR"
    env_path = os.environ.get(env_key)
    if env_path and Path(env_path).is_file():
        return env_path

    candidates = FONT_CANDIDATES if bold else FONT_REGULAR_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            return path
    raise FileNotFoundError(
        "No Japanese CJK font found on system. Run env-setup.sh on Linux/WSL2, "
        "install Noto Sans JP / YuGothic on Windows, or set STUDIO_FONT_BOLD / STUDIO_FONT_REGULAR."
    )


def load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont:
    font_path = find_japanese_font_path(bold=bold)
    return ImageFont.truetype(font_path, size=size, index=0)


def get_audio_duration(audio_path: Path) -> float:
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return frames / float(rate)
        except wave.Error:
            pass
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def compute_mouth_open_envelope(wav_path: Path, n_frames: int, fps: int = 30) -> list[bool]:
    """Compute smooth 30fps lip-sync boolean envelope from WAV RMS amplitude."""
    if n_frames <= 0:
        return []
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
    except wave.Error:
        return [False] * n_frames

    if sampwidth != 2 or rate <= 0 or not raw:
        return [False] * n_frames

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if n_ch > 1:
        samples = samples.reshape(-1, n_ch).mean(axis=1)

    samples_per_frame = max(1, int(round(rate / fps)))
    rms_vals: list[float] = []
    for f_idx in range(n_frames):
        start = f_idx * samples_per_frame
        end = start + samples_per_frame
        chunk = samples[start:end]
        if len(chunk) == 0:
            rms_vals.append(0.0)
        else:
            rms_vals.append(float(np.sqrt(np.mean(chunk * chunk))))

    max_rms = max(rms_vals) if rms_vals else 0.0
    if max_rms < 50.0:
        return [False] * n_frames

    open_thresh = max(180.0, max_rms * 0.16)
    close_thresh = max(100.0, max_rms * 0.09)

    states: list[bool] = []
    is_open = False
    for val in rms_vals:
        if not is_open and val >= open_thresh:
            is_open = True
        elif is_open and val < close_thresh:
            is_open = False
        states.append(is_open)
    return states


def _resolve_line_audio_path(audio_dir: Path, line: DialogueLine, idx: int) -> Path:
    direct = audio_dir / f"{line.line_id}.wav"
    if direct.is_file():
        return direct
    numbered = audio_dir / f"{idx + 1:03d}_{line.line_id}.wav"
    if numbered.is_file():
        return numbered
    raise FileNotFoundError(f"Audio file not found for line '{line.line_id}' in {audio_dir}")


def _prepare_padded_wav(src_audio: Path, dst_wav: Path, target_duration_sec: float) -> None:
    src_dur = get_audio_duration(src_audio)
    if src_dur > 0.04:
        fade_out_st = max(0.0, src_dur - 0.015)
        af = (
            f"afade=t=in:st=0:d=0.010,"
            f"afade=t=out:st={fade_out_st:.6f}:d=0.015,"
            f"apad=whole_dur={target_duration_sec:.6f}"
        )
    else:
        af = f"apad=whole_dur={target_duration_sec:.6f}"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-af",
        af,
        "-t",
        f"{target_duration_sec:.6f}",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def _compute_shot_run_spans(line_plans: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Group consecutive lines sharing the same shot_id so Ken Burns pans continuously without snapping."""
    spans: list[tuple[int, int]] = [(0, 1)] * len(line_plans)
    i = 0
    while i < len(line_plans):
        shot_id = line_plans[i]["line"].shot_id
        run_start = int(line_plans[i]["start_frame"])
        run_frames = int(line_plans[i]["n_frames"])
        j = i + 1
        while j < len(line_plans) and line_plans[j]["line"].shot_id == shot_id:
            run_frames += int(line_plans[j]["n_frames"])
            j += 1
        for k in range(i, j):
            spans[k] = (run_start, max(1, run_frames))
        i = j
    return spans


GYOTO_KINSOKU = set("、。，．！？…ーっゃゅょッャュョぁぃぅぇぉァィゥェォ々ゝゞ）］｝」』】〉》”’・：；?!.,;:)]}")
GYOMATSU_KINSOKU = set("（［｛「『【〈《([{\"'“‘")
TRAILING_PUNCT_OVERFLOW = set("。！？、，．")


def _char_script_class(ch: str) -> str:
    if "\u30a0" <= ch <= "\u30ff" or ch == "ー":
        return "kata"
    if "\u3040" <= ch <= "\u309f":
        return "hira"
    if "\u4e00" <= ch <= "\u9fff" or ch == "々":
        return "kanji"
    if ch.isascii() and (ch.isalnum() or ch in ".,%-+℃"):
        return "ascii"
    if ch in GYOTO_KINSOKU:
        return "close"
    if ch in GYOMATSU_KINSOKU:
        return "open"
    return "other"


def _japanese_break_cost(text: str, pos: int) -> float:
    """Return cost/bonus for breaking paragraph right before index pos (0 < pos < len(text))."""
    prev_ch = text[pos - 1]
    next_ch = text[pos]
    prev_cls = _char_script_class(prev_ch)
    next_cls = _char_script_class(next_ch)

    # Hard kinsoku / non-split pairs
    if next_ch in GYOTO_KINSOKU:
        return 1000.0
    if prev_ch in GYOMATSU_KINSOKU:
        return 1000.0
    if prev_ch == "…" and next_ch == "…":
        return 1000.0
    if prev_ch in "！？?!" and next_ch in "！？?!":
        return 1000.0
    if prev_cls == "ascii" and next_cls == "ascii":
        return 900.0
    # Keep number + Japanese unit together (e.g. 10年, 15ミリ, 5種, 2階)
    if prev_ch.isdigit() and next_ch in "年月日回個枚種本粒階分秒円度%ミカ":
        return 900.0

    # Keep contiguous katakana words together (e.g. フォトスポット)
    if prev_cls == "kata" and next_cls == "kata":
        return 140.0

    # Keep short quantifier/suffix tokens intact (e.g. 一粒ずつ, 100年)
    if text[pos - 1 : pos + 1] in {"ずつ", "たち", "など", "から", "まで", "だけ", "より", "って", "ので", "のに", "ちゃ", "ゃん"}:
        return 140.0
    if prev_ch in "粒本個枚種回人年日分度%" and next_ch == "ず":
        return 140.0
    if prev_ch == "ず" and next_ch == "つ":
        return 160.0

    # Strong natural pause bonuses
    if prev_ch in "。！？!?":
        return -75.0
    if prev_ch in "、，｜＝／・：":
        return -45.0
    if prev_ch == "…" and next_ch != "…":
        return -35.0
    if next_ch in "「『（【“‘":
        return -40.0
    if prev_ch in "」』）】”’":
        return -28.0
    if prev_ch == " ":
        return -30.0
    # Bonus right after common particles (はがをにでともやの) when transitioning to kanji/katakana/open-quote
    if prev_ch in "はがをにでともや" and next_cls in ("kanji", "kata", "open"):
        return -24.0

    # Keep hiragana runs and kanji compounds together where reasonable
    if prev_cls == "kanji" and next_cls == "kanji":
        return 55.0
    if prev_cls == "hira" and next_cls == "hira":
        return 60.0
    if prev_cls == "hira" and next_cls in ("kanji", "kata", "ascii"):
        return -10.0
    if prev_cls in ("kanji", "kata", "ascii") and next_cls == "hira":
        return 28.0
    return 10.0


def _wrap_single_paragraph_kinsoku(paragraph: str, max_chars: int = 24, max_lines: int = 3) -> list[str]:
    p = paragraph.strip()
    n = len(p)
    if n == 0:
        return [""]
    if n <= max_chars:
        return [p]
    if n == max_chars + 1 and p[-1] in TRAILING_PUNCT_OVERFLOW:
        return [p]

    # Target minimum number of lines that fits max_chars (capped at max_lines for DP)
    min_lines = max(2, math.ceil(n / float(max_chars)))
    effective_max_lines = max(max_lines, min_lines)
    ideal_len = n / float(min(min_lines, effective_max_lines))

    # dp[lines_used][idx] = (cost, prev_idx)
    inf = 1e18
    dp: list[list[float]] = [[inf] * (n + 1) for _ in range(effective_max_lines + 1)]
    parent: list[list[int]] = [[-1] * (n + 1) for _ in range(effective_max_lines + 1)]
    dp[0][0] = 0.0

    for k in range(1, effective_max_lines + 1):
        for j in range(1, n + 1):
            for i in range(0, j):
                if dp[k - 1][i] >= inf:
                    continue
                seg_len = j - i
                # Allow +1 char only if final char is trailing punctuation
                if seg_len > max_chars:
                    if not (seg_len == max_chars + 1 and p[j - 1] in TRAILING_PUNCT_OVERFLOW):
                        continue
                # Boundary cost at j (if not end of string)
                brk_cost = _japanese_break_cost(p, j) if j < n else 0.0
                # Line balance penalty (discourage very short orphan lines)
                diff = seg_len - ideal_len
                bal_cost = (diff * diff) * 1.4
                if j == n and seg_len <= 4 and n >= 10:
                    bal_cost += 120.0
                elif seg_len <= 3 and n >= 10:
                    bal_cost += 90.0
                # Prefer fewer lines when both fit cleanly
                line_penalty = 18.0 if k > min_lines else 0.0
                total = dp[k - 1][i] + brk_cost + bal_cost + line_penalty
                if total < dp[k][j]:
                    dp[k][j] = total
                    parent[k][j] = i

    best_k = min(range(1, effective_max_lines + 1), key=lambda kk: dp[kk][n])
    if dp[best_k][n] >= inf:
        # Ultra-long fallback greedy split (never drops characters)
        return [p[idx : idx + max_chars] for idx in range(0, n, max_chars)][:max_lines]

    lines: list[str] = []
    cur = n
    k = best_k
    while k > 0 and cur > 0:
        prev = parent[k][cur]
        lines.append(p[prev:cur].strip())
        cur = prev
        k -= 1
    lines.reverse()
    return [ln for ln in lines if ln] or [""]


def _wrap_japanese_text(text: str, max_chars: int = 24, max_lines: int = 3) -> list[str]:
    lines: list[str] = []
    for paragraph in text.splitlines():
        if not paragraph.strip():
            continue
        lines.extend(_wrap_single_paragraph_kinsoku(paragraph, max_chars=max_chars, max_lines=max_lines))
    return lines[:max_lines] if lines else [""]


def _text_pixel_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> int:
    if not text:
        return 0
    bb = draw.textbbox((0, 0), text, font=font)
    return int(bb[2] - bb[0])


def _wrap_text_to_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width_px: int,
) -> list[str]:
    """Wrap Japanese/mixed text to fit strictly inside max_width_px while honoring kinsoku rules."""
    max_w = max(24, int(max_width_px))
    out_lines: list[str] = []
    for raw_para in text.splitlines():
        para = raw_para.strip()
        if not para:
            continue
        if _text_pixel_width(draw, para, font) <= max_w:
            out_lines.append(para)
            continue

        start = 0
        n = len(para)
        while start < n:
            if _text_pixel_width(draw, para[start:], font) <= max_w:
                out_lines.append(para[start:].strip())
                break
            # Find furthest index fitting max_w
            fit_end = start + 1
            for j in range(start + 1, n + 1):
                if _text_pixel_width(draw, para[start:j], font) <= max_w:
                    fit_end = j
                else:
                    break
            # Search backward within line window for the best kinsoku/punctuation break
            search_lo = max(start + 1, start + max(3, (fit_end - start) // 4))
            best_pos = fit_end
            best_score = 1e18
            for pos in range(fit_end, search_lo - 1, -1):
                if pos >= n:
                    best_pos = n
                    break
                cost = _japanese_break_cost(para, pos)
                # Mild preference to fill line width without overriding clean punctuation breaks
                fill_penalty = (fit_end - pos) * 1.4
                score = cost + fill_penalty
                if score < best_score:
                    best_score = score
                    best_pos = pos
            seg = para[start:best_pos].strip()
            if not seg:
                seg = para[start:fit_end]
                best_pos = fit_end
            out_lines.append(seg)
            start = best_pos
            while start < n and para[start] == " ":
                start += 1
    return out_lines if out_lines else [""]


def _resolve_character_expression(char_id: str, line: DialogueLine) -> str:
    """Resolve each character's expression independently so listeners never mirror speaker reactions."""
    if char_id == line.speaker:
        return line.expression
    if line.cast_expressions and char_id in line.cast_expressions:
        return line.cast_expressions[char_id]
    if line.listener_expression:
        return line.listener_expression
    return "neutral"


def _compute_speaker_bounce_px(
    f_local: int,
    speech_frames: int,
    fps: int,
    bounce_px: int,
    bounce_hz: float = 0.75,
) -> int:
    """Slow smooth raised-cosine vertical bounce while speaking, decoupled from mouth lip-sync."""
    if bounce_px <= 0 or speech_frames <= 0 or fps <= 0:
        return 0
    if f_local < 0 or f_local >= speech_frames:
        return 0
    t_sec = f_local / float(fps)
    wave_val = 0.5 * (1.0 - math.cos(2.0 * math.pi * float(bounce_hz) * t_sec))
    fade_frames = min(6, max(1, speech_frames // 4))
    rem = speech_frames - 1 - f_local
    ease_out = min(1.0, rem / float(fade_frames)) if rem < fade_frames else 1.0
    return int(round(bounce_px * wave_val * ease_out))


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    fill: tuple[int, int, int, int],
    outline: Optional[tuple[int, int, int, int]] = None,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _load_character_sprites(
    cast_cfgs: dict[str, dict[str, Any]],
    layout: dict[str, Any],
    asset_root_override: Path | None = None,
) -> dict[str, dict[str, Any]]:
    sprites: dict[str, dict[str, Any]] = {}
    left_h = int(layout["characters"]["left_slot"]["target_height"])
    right_h = int(layout["characters"]["right_slot"]["target_height"])

    for char_id, cfg in cast_cfgs.items():
        side = cfg.get("default_side", "left")
        target_h = left_h if side == "left" else right_h
        asset_dir = (
            (asset_root_override / char_id)
            if asset_root_override is not None
            else resolve_repo_path(cfg.get("asset_dir", f"assets/characters/{char_id}"))
        )

        flip_x = bool((cfg.get("art_spec") or {}).get("flip_x", False))
        char_sprites: dict[str, Any] = {"expressions": {}, "blink": None, "side": side}

        def _load_scaled(p: Path) -> Image.Image:
            im = Image.open(p).convert("RGBA")
            if flip_x:
                im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            scale = target_h / max(1, im.height)
            new_w = max(1, int(round(im.width * scale)))
            return im.resize((new_w, target_h), Image.Resampling.LANCZOS)

        for expr_name, pair in (cfg.get("expressions") or {}).items():
            closed_p = asset_dir / pair["mouth_closed"]
            open_p = asset_dir / pair["mouth_open"]
            if closed_p.is_file() and open_p.is_file():
                closed_im = _load_scaled(closed_p)
                open_im = _load_scaled(open_p)
                char_sprites["expressions"][expr_name] = {
                    "closed_active": closed_im,
                    "open_active": open_im,
                    "closed_dim": _dim_rgba(closed_im, float(layout["characters"][f"{side}_slot"]["inactive_brightness"])),
                    "open_dim": _dim_rgba(open_im, float(layout["characters"][f"{side}_slot"]["inactive_brightness"])),
                }

        blink_rel = cfg.get("blink")
        if blink_rel and (asset_dir / blink_rel).is_file():
            blink_im = _load_scaled(asset_dir / blink_rel)
            char_sprites["blink"] = {
                "active": blink_im,
                "dim": _dim_rgba(blink_im, float(layout["characters"][f"{side}_slot"]["inactive_brightness"])),
            }

        sprites[char_id] = char_sprites
    return sprites


def _dim_rgba(img: Image.Image, factor: float) -> Image.Image:
    rgb = img.convert("RGB")
    alpha = img.getchannel("A")
    dimmed = ImageEnhance.Brightness(rgb).enhance(factor)
    out = dimmed.convert("RGBA")
    out.putalpha(alpha)
    return out


def _alpha_composite_safe(canvas: Image.Image, sprite: Image.Image, x: int, y: int) -> None:
    src_x = max(0, -x)
    src_y = max(0, -y)
    dst_x = max(0, x)
    dst_y = max(0, y)
    if dst_x >= canvas.width or dst_y >= canvas.height:
        return
    if src_x >= sprite.width or src_y >= sprite.height:
        return
    canvas.alpha_composite(sprite, dest=(dst_x, dst_y), source=(src_x, src_y))


def _sanitize_placeholder_text(text: str) -> str:
    """Remove production/shooting memo annotations so they never leak into rendered frames."""
    if not text:
        return ""
    cleaned = str(text)
    memo_keywords = ("でも可", "でもOK", "余白", "サムネ", "撮影", "写真", "自宅", "看板", "不要", "NG", "映り込み")

    def _strip_paren(match: re.Match[str]) -> str:
        inner = match.group(1)
        if any(k in inner for k in memo_keywords):
            return ""
        return match.group(0)

    cleaned = re.sub(r"（([^）]*)）", _strip_paren, cleaned)
    cleaned = re.sub(r"\(([^)]*)\)", _strip_paren, cleaned)
    cleaned = re.sub(r"※[^。\n]*(?:撮影|不要|NG|映り込み)[^。\n]*。?", "", cleaned)
    cleaned = re.sub(r"^エンディング[・／/]\s*", "", cleaned)
    cleaned = re.sub(r"予告カット$", "予告", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" \t\r\n・／/|")
    return cleaned


def _build_infographic_canvas(w: int, h: int, blueprint: bool = False) -> Image.Image:
    """Render a sleek full-bleed studio/blueprint gradient backdrop without obstructing overlays."""
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    if blueprint:
        top_rgb = np.array([15, 24, 38], dtype=np.float32)
        bot_rgb = np.array([24, 37, 56], dtype=np.float32)
    else:
        top_rgb = np.array([18, 26, 40], dtype=np.float32)
        bot_rgb = np.array([29, 39, 57], dtype=np.float32)
    rows = top_rgb * (1.0 - t) + bot_rgb * t
    arr = np.broadcast_to(np.clip(rows, 0, 255).astype(np.uint8)[:, None, :], (h, w, 3)).copy()
    canvas = Image.fromarray(arr, mode="RGB").convert("RGBA")

    grid = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(grid)
    step = 64
    line_col = (110, 155, 195, 20) if blueprint else (140, 170, 210, 16)
    for gx in range(0, w, step):
        gdraw.line([(gx, 0), (gx, h)], fill=line_col, width=1)
    for gy in range(0, h, step):
        gdraw.line([(0, gy), (w, gy)], fill=line_col, width=1)
    # Subtle warm studio horizon band near center-bottom (keeps top-right InfoCard zone clean & dark)
    gdraw.ellipse((-120, 420, 1280, 1220), fill=(48, 86, 118, 24) if blueprint else (68, 76, 112, 22))
    canvas.alpha_composite(grid)
    return canvas


def _draw_dashed_line_2d(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int, int],
    width: int = 4,
    dash_len: float = 10.0,
    gap_len: float = 7.0,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_len)
        draw.line(
            [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash_len + gap_len


def _render_map_card(
    shot_title: str,
    shot_subject: str,
    layout: dict[str, Any],
    shot_spec: Optional[ShotSpec] = None,
) -> Image.Image:
    """Render a crisp 1920x1080 area map card avoiding UI/character zones."""
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])
    canvas = _build_infographic_canvas(w, h, blueprint=True)
    draw = ImageDraw.Draw(canvas, "RGBA")

    title_text = (shot_spec.card_title if shot_spec and shot_spec.card_title else _sanitize_placeholder_text(shot_title)) or "エリアマップ図解"
    subtitle_text = (
        shot_spec.card_subtitle
        if shot_spec and shot_spec.card_subtitle
        else _sanitize_placeholder_text(shot_subject)
    )
    map_points = list(shot_spec.map_points) if (shot_spec and shot_spec.map_points) else []
    map_note = (shot_spec.map_note if shot_spec and shot_spec.map_note else "") or ""

    # 1. Header zone strictly left of top-right InfoCard (x=388..1084, y=124..206)
    f_pill = load_font(23, bold=True)
    pill_txt = "MAP 図解"
    pb = draw.textbbox((0, 0), pill_txt, font=f_pill)
    pw_p = (pb[2] - pb[0]) + 34
    ph_p = 44
    px_p, py_p = 388, 142
    _draw_rounded_rect(draw, (px_p, py_p, px_p + pw_p, py_p + ph_p), radius=10, fill=(245, 185, 66, 255))
    draw.text(
        (px_p + (pw_p - (pb[2] - pb[0])) // 2 - pb[0], py_p + (ph_p - (pb[3] - pb[1])) // 2 - pb[1]),
        pill_txt,
        font=f_pill,
        fill=(22, 26, 36, 255),
    )

    tx_start = px_p + pw_p + 18
    t_max_w = 1084 - tx_start
    t_size = 36
    t_lines: list[str] = [title_text]
    while t_size >= 24:
        f_title = load_font(t_size, bold=True)
        if _text_pixel_width(draw, title_text, f_title) <= t_max_w:
            t_lines = [title_text]
            break
        wrapped_try = _wrap_text_to_pixel_width(draw, title_text, f_title, t_max_w)
        if len(wrapped_try) <= 2 and t_size <= 30:
            t_lines = wrapped_try
            break
        t_size -= 2
    else:
        f_title = load_font(24, bold=True)
        t_lines = _wrap_text_to_pixel_width(draw, title_text, f_title, t_max_w)[:2]

    line_step = t_size + 6
    block_h = len(t_lines) * line_step
    ty_cur = 164 - block_h // 2
    for tl in t_lines:
        tb = draw.textbbox((0, 0), tl, font=f_title)
        draw.text((tx_start - tb[0], ty_cur), tl, font=f_title, fill=(255, 244, 208, 255))
        ty_cur += line_step

    # 2. Left Map Card (x=388..820, y=222..714, 432x492)
    mc_x0, mc_y0, mc_x1, mc_y1 = 388, 222, 820, 714
    _draw_rounded_rect(
        draw,
        (mc_x0, mc_y0, mc_x1, mc_y1),
        radius=20,
        fill=(22, 34, 52, 232),
        outline=(98, 178, 198, 175),
        width=3,
    )
    map_cfg = layout.get("map_card") or {}
    f_pref = load_font(22, bold=True)
    area_lbl = str(map_cfg.get("label") or "AREA MAP")
    pfb = draw.textbbox((0, 0), area_lbl, font=f_pref)
    draw.text((mc_x0 + 22 - pfb[0], mc_y0 + 18 - pfb[1]), area_lbl, font=f_pref, fill=(182, 232, 224, 225))
    draw.text((mc_x1 - 54, mc_y0 + 18), "N↑", font=load_font(20, bold=True), fill=(182, 214, 235, 190))

    raw_poly = map_cfg.get("polygon") or []
    polygon: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in raw_poly if len(p) >= 2]
    map_h = 356
    if len(polygon) >= 3:
        max_poly_x = max(0.1, max(p[0] for p in polygon))
        map_w = int(round(map_h * max_poly_x))
        mx0 = mc_x0 + (mc_x1 - mc_x0 - map_w) // 2
        my0 = 280
        ss = 4
        sil_layer = Image.new("RGBA", ((mc_x1 - mc_x0) * ss, (mc_y1 - mc_y0) * ss), (0, 0, 0, 0))
        sdraw = ImageDraw.Draw(sil_layer, "RGBA")
        ox_local = (mx0 - mc_x0) * ss
        oy_local = (my0 - mc_y0) * ss
        pts_ss = [(ox_local + px * map_h * ss, oy_local + py * map_h * ss) for px, py in polygon]
        sdraw.polygon([(x + 4 * ss, y + 6 * ss) for x, y in pts_ss], fill=(6, 12, 22, 130))
        sdraw.polygon(pts_ss, fill=(46, 132, 122, 228), outline=(170, 236, 224, 245))
        sdraw.line(pts_ss + [pts_ss[0]], fill=(170, 236, 224, 245), width=3 * ss, joint="curve")
        sil_small = sil_layer.resize((mc_x1 - mc_x0, mc_y1 - mc_y0), Image.Resampling.LANCZOS)
        canvas.alpha_composite(sil_small, (mc_x0, mc_y0))
        draw = ImageDraw.Draw(canvas, "RGBA")
    else:
        map_w = 356
        mx0 = mc_x0 + (mc_x1 - mc_x0 - map_w) // 2
        my0 = 280
        # Generic blueprint coordinate grid & concentric rings when no region polygon is set
        for step_i in range(1, 5):
            gx = mx0 + int(map_w * step_i / 5)
            gy = my0 + int(map_h * step_i / 5)
            draw.line([(gx, my0), (gx, my0 + map_h)], fill=(98, 178, 198, 52), width=1)
            draw.line([(mx0, gy), (mx0 + map_w, gy)], fill=(98, 178, 198, 52), width=1)
        cx_m, cy_m = mx0 + map_w // 2, my0 + map_h // 2
        for rad in (68, 128, 170):
            draw.ellipse(
                (cx_m - rad, cy_m - rad, cx_m + rad, cy_m + rad),
                outline=(120, 210, 206, 85),
                width=2,
            )
        draw.rounded_rectangle(
            (mx0, my0, mx0 + map_w, my0 + map_h),
            radius=16,
            outline=(132, 212, 212, 145),
            width=2,
        )

    # Pins and non-overlapping callout pills inside map card
    if map_points:
        pin_coords: list[tuple[float, float]] = [
            (mx0 + pt.nx * map_h, my0 + pt.ny * map_h) for pt in map_points
        ]
        if len(pin_coords) >= 2:
            for a, b in zip(pin_coords, pin_coords[1:]):
                _draw_dashed_line_2d(draw, a, b, (255, 236, 175, 235), width=4, dash_len=8, gap_len=6)

        f_pin_num = load_font(19, bold=True)
        f_pin_lbl = load_font(20, bold=True)
        for idx_pt, (pt, (cx, cy)) in enumerate(zip(map_points, pin_coords)):
            acc = tuple(int(v) for v in (pt.accent_rgb[:3] if len(pt.accent_rgb) >= 3 else [245, 185, 66]))
            # Determine compact label offset away from other pin
            lbl_txt = pt.label.strip()
            lb = draw.textbbox((0, 0), lbl_txt, font=f_pin_lbl)
            lw = (lb[2] - lb[0]) + 22
            lh = 34
            if idx_pt == 0:
                lx0 = max(mc_x0 + 14, int(round(cx)) - lw - 24)
                ly0 = max(mc_y0 + 52, int(round(cy)) - lh - 22)
                anchor_pt = (lx0 + lw, ly0 + lh // 2)
            else:
                lx0 = min(mc_x1 - 14 - lw, int(round(cx)) + 24)
                ly0 = min(mc_y1 - 76 - lh, int(round(cy)) + 18)
                anchor_pt = (lx0, ly0 + lh // 2)
            draw.line([anchor_pt, (cx, cy)], fill=acc + (225,), width=3)
            _draw_rounded_rect(
                draw, (lx0, ly0, lx0 + lw, ly0 + lh), radius=10,
                fill=(14, 22, 34, 240), outline=acc + (245,), width=2,
            )
            draw.text(
                (lx0 + (lw - (lb[2] - lb[0])) // 2 - lb[0], ly0 + (lh - (lb[3] - lb[1])) // 2 - lb[1]),
                lbl_txt, font=f_pin_lbl, fill=(255, 255, 255, 255),
            )
            r = 12
            draw.ellipse((cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3), fill=(255, 255, 255, 255))
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=acc + (255,))
            ntxt = str(idx_pt + 1)
            nb = draw.textbbox((0, 0), ntxt, font=f_pin_num)
            draw.text(
                (cx - (nb[2] - nb[0]) / 2 - nb[0], cy - (nb[3] - nb[1]) / 2 - nb[1]),
                ntxt, font=f_pin_num, fill=(18, 22, 30, 255),
            )

    if map_note:
        f_note = load_font(21, bold=True)
        nbb = draw.textbbox((0, 0), map_note, font=f_note)
        nw = min(mc_x1 - mc_x0 - 32, (nbb[2] - nbb[0]) + 32)
        nh = 40
        nx0 = mc_x0 + (mc_x1 - mc_x0 - nw) // 2
        ny0 = mc_y1 - 56
        _draw_rounded_rect(
            draw, (nx0, ny0, nx0 + nw, ny0 + nh), radius=10,
            fill=(44, 34, 18, 238), outline=(245, 185, 66, 220), width=2,
        )
        draw.text(
            (nx0 + (nw - (nbb[2] - nbb[0])) // 2 - nbb[0], ny0 + (nh - (nbb[3] - nbb[1])) // 2 - nbb[1]),
            map_note, font=f_note, fill=(255, 234, 172, 255),
        )

    # 3. Upper-middle Highlight Callout (x=842..1084, y=222..370, strictly left of InfoCard x=1108!)
    if subtitle_text:
        co_x0, co_y0, co_x1, co_y1 = 842, 222, 1084, 370
        _draw_rounded_rect(
            draw, (co_x0, co_y0, co_x1, co_y1), radius=16,
            fill=(38, 30, 18, 228), outline=(245, 185, 66, 225), width=2,
        )
        draw.rectangle((co_x0 + 16, co_y0 + 16, co_x0 + 104, co_y0 + 44), fill=(245, 185, 66, 255))
        f_chk = load_font(18, bold=True)
        cb_chk = draw.textbbox((0, 0), "CHECK", font=f_chk)
        draw.text(
            (co_x0 + 60 - (cb_chk[2] - cb_chk[0]) // 2 - cb_chk[0], co_y0 + 30 - (cb_chk[3] - cb_chk[1]) // 2 - cb_chk[1]),
            "CHECK", font=f_chk, fill=(22, 22, 28, 255),
        )
        f_sub = load_font(22, bold=True)
        sub_lines = _wrap_text_to_pixel_width(draw, subtitle_text, f_sub, (co_x1 - co_x0) - 32)[:3]
        sy = co_y0 + 56
        for sl in sub_lines:
            draw.text((co_x0 + 16, sy), sl, font=f_sub, fill=(255, 240, 200, 255))
            sy += 30

    # 4. Lower-right Comparison Cards (x=842..1532, y=388..714 — cleanly BELOW InfoCard bottom 367!)
    card_x0, card_x1 = 842, 1532
    if map_points:
        y_slots = [(388, 542), (560, 714)]
        f_badge = load_font(23, bold=True)
        f_ct = load_font(31, bold=True)
        f_cd = load_font(23, bold=False)
        for pt, (cy0, cy1) in zip(map_points[:2], y_slots):
            acc = tuple(int(v) for v in (pt.accent_rgb[:3] if len(pt.accent_rgb) >= 3 else [245, 185, 66]))
            _draw_rounded_rect(
                draw, (card_x0, cy0, card_x1, cy1), radius=16,
                fill=(22, 30, 46, 236), outline=acc + (210,), width=3,
            )
            draw.rounded_rectangle((card_x0 + 10, cy0 + 14, card_x0 + 20, cy1 - 14), radius=4, fill=acc + (255,))
            # Badge pill
            bl = draw.textbbox((0, 0), pt.label, font=f_badge)
            bw_l = (bl[2] - bl[0]) + 28
            bh_l = 38
            bx_l, by_l = card_x0 + 38, cy0 + 20
            _draw_rounded_rect(draw, (bx_l, by_l, bx_l + bw_l, by_l + bh_l), radius=10, fill=acc + (255,))
            draw.text(
                (bx_l + (bw_l - (bl[2] - bl[0])) // 2 - bl[0], by_l + (bh_l - (bl[3] - bl[1])) // 2 - bl[1]),
                pt.label, font=f_badge, fill=(18, 22, 30, 255),
            )
            # Title beside badge
            tx_c = bx_l + bw_l + 16
            t_fit = _wrap_text_to_pixel_width(draw, pt.title, f_ct, card_x1 - tx_c - 22)[0]
            tbb = draw.textbbox((0, 0), t_fit, font=f_ct)
            draw.text((tx_c - tbb[0], by_l + (bh_l - (tbb[3] - tbb[1])) // 2 - tbb[1]), t_fit, font=f_ct, fill=(255, 255, 255, 255))
            # Detail lines below
            if pt.detail:
                d_lines = _wrap_text_to_pixel_width(draw, pt.detail, f_cd, card_x1 - (card_x0 + 38) - 24)[:2]
                dy = cy0 + 78
                for dl in d_lines:
                    draw.text((card_x0 + 38, dy), dl, font=f_cd, fill=(218, 230, 246, 255))
                    dy += 33
    else:
        _draw_rounded_rect(
            draw, (card_x0, 388, card_x1, 714), radius=16,
            fill=(22, 30, 46, 232), outline=(98, 178, 198, 185), width=2,
        )
        clean_subj = _sanitize_placeholder_text(shot_subject) or title_text
        f_gen = load_font(28, bold=False)
        g_lines = _wrap_text_to_pixel_width(draw, clean_subj, f_gen, (card_x1 - card_x0) - 56)[:6]
        gy = 432
        for gl in g_lines:
            draw.text((card_x0 + 28, gy), gl, font=f_gen, fill=(232, 240, 252, 255))
            gy += 44

    return canvas.convert("RGB")


def _render_clean_info_backdrop(
    shot_title: str,
    shot_subject: str,
    layout: dict[str, Any],
    shot_spec: Optional[ShotSpec] = None,
) -> Image.Image:
    """Render a clean 1920x1080 info/teaser card avoiding InfoCard, characters, and speaker badge."""
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])
    canvas = _build_infographic_canvas(w, h, blueprint=False)
    draw = ImageDraw.Draw(canvas, "RGBA")

    title_text = (shot_spec.card_title if shot_spec and shot_spec.card_title else _sanitize_placeholder_text(shot_title)) or "ポイント解説"
    subtitle_text = (
        shot_spec.card_subtitle
        if shot_spec and shot_spec.card_subtitle
        else _sanitize_placeholder_text(shot_subject)
    )
    bullets = list(shot_spec.card_bullets) if (shot_spec and shot_spec.card_bullets) else []
    is_next = ("次回" in title_text) or ("次回" in subtitle_text)

    # 1. Header zone strictly left of top-right InfoCard (x=388..1084, y=132..362)
    hx0, hx_max = 388, 1084
    badge_txt = "NEXT EPISODE" if is_next else "POINT 図解"
    f_badge = load_font(22, bold=True)
    bb_b = draw.textbbox((0, 0), badge_txt, font=f_badge)
    bw_b = (bb_b[2] - bb_b[0]) + 36
    bh_b = 42
    _draw_rounded_rect(draw, (hx0, 138, hx0 + bw_b, 138 + bh_b), radius=10, fill=(245, 185, 66, 255))
    draw.text(
        (hx0 + (bw_b - (bb_b[2] - bb_b[0])) // 2 - bb_b[0], 138 + (bh_b - (bb_b[3] - bb_b[1])) // 2 - bb_b[1]),
        badge_txt, font=f_badge, fill=(22, 24, 34, 255),
    )

    h_max_w = hx_max - hx0
    t_size = 44
    t_lines = [title_text]
    while t_size >= 28:
        f_title = load_font(t_size, bold=True)
        wlines = _wrap_text_to_pixel_width(draw, title_text, f_title, h_max_w)
        if len(wlines) <= 2:
            t_lines = wlines
            break
        t_size -= 2
    else:
        f_title = load_font(28, bold=True)
        t_lines = _wrap_text_to_pixel_width(draw, title_text, f_title, h_max_w)[:2]

    cur_y = 200
    for tl in t_lines:
        draw.text((hx0, cur_y), tl, font=f_title, fill=(255, 244, 206, 255))
        cur_y += t_size + 10

    if subtitle_text and cur_y < 332:
        f_sub = load_font(26, bold=False)
        s_lines = _wrap_text_to_pixel_width(draw, subtitle_text, f_sub, h_max_w)[:2]
        cur_y += 6
        for sl in s_lines:
            if cur_y + 30 > 364:
                break
            draw.text((hx0, cur_y), sl, font=f_sub, fill=(214, 226, 244, 255))
            cur_y += 36

    # 2. Lower Feature Panel (x=388..1532, y=388..714 — cleanly BELOW InfoCard bottom 367!)
    px0, py0, px1, py1 = 388, 388, 1532, 714
    _draw_rounded_rect(
        draw, (px0, py0, px1, py1), radius=22,
        fill=(22, 30, 46, 232), outline=(245, 185, 66, 175), width=3,
    )
    draw.rounded_rectangle((px0 + 36, py0 - 2, px1 - 36, py0 + 5), radius=3, fill=(245, 185, 66, 255))

    if 4 <= len(bullets) <= 6:
        # Clean 2-column x 3-row rounded pill grid
        cols, rows = 2, 3
        pad_x, pad_y = 42, 32
        gap_x, gap_y = 26, 20
        cell_w = ((px1 - px0) - pad_x * 2 - gap_x * (cols - 1)) // cols
        cell_h = ((py1 - py0) - pad_y * 2 - gap_y * (rows - 1)) // rows
        f_item = load_font(31, bold=True)
        for idx_b, item in enumerate(bullets[:6]):
            r_i = idx_b % rows if len(bullets) == 6 else idx_b // cols
            c_i = idx_b // rows if len(bullets) == 6 else idx_b % cols
            cx0 = px0 + pad_x + c_i * (cell_w + gap_x)
            cy0 = py0 + pad_y + r_i * (cell_h + gap_y)
            is_hi = item.startswith("★")
            bg = (52, 38, 18, 240) if is_hi else (32, 44, 66, 236)
            ol = (245, 185, 66, 245) if is_hi else (112, 146, 192, 165)
            fg = (255, 232, 152, 255) if is_hi else (246, 250, 255, 255)
            _draw_rounded_rect(draw, (cx0, cy0, cx0 + cell_w, cy0 + cell_h), radius=14, fill=bg, outline=ol, width=2)
            # Fit text inside pill
            it_sz = 31
            while it_sz >= 22:
                fi = load_font(it_sz, bold=True)
                if _text_pixel_width(draw, item, fi) <= cell_w - 40:
                    break
                it_sz -= 2
            else:
                fi = load_font(22, bold=True)
            ib = draw.textbbox((0, 0), item, font=fi)
            draw.text(
                (cx0 + 24 - ib[0], cy0 + (cell_h - (ib[3] - ib[1])) // 2 - ib[1]),
                item, font=fi, fill=fg,
            )
    else:
        rows_txt = bullets if bullets else ([_sanitize_placeholder_text(shot_subject)] if _sanitize_placeholder_text(shot_subject) else [title_text])
        f_body = load_font(32, bold=True)
        wrapped_all: list[str] = []
        for rt in rows_txt:
            prefix = "・" if len(rows_txt) > 1 else ""
            wrapped_all.extend(_wrap_text_to_pixel_width(draw, f"{prefix}{rt}", f_body, (px1 - px0) - 96))
        wrapped_all = wrapped_all[:5]
        step_y = 48
        total_h = len(wrapped_all) * step_y
        by = py0 + ((py1 - py0) - total_h) // 2
        for wl in wrapped_all:
            wb = draw.textbbox((0, 0), wl, font=f_body)
            draw.text((px0 + 48 - wb[0], by), wl, font=f_body, fill=(238, 244, 255, 255))
            by += step_y

    return canvas.convert("RGB")


def _prepare_shot_backdrop(
    match: Optional[MediaMatch],
    shot_title: str,
    shot_subject: str,
    layout: dict[str, Any],
    fallback_dir: Optional[Path] = None,
    shot_spec: Optional[ShotSpec] = None,
) -> Image.Image:
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])

    # Check if an AI fallback image already exists in fallback_dir
    src_img: Optional[Image.Image] = None
    if match and match.status == "matched_photo" and match.local_path and Path(match.local_path).is_file():
        src_img = Image.open(match.local_path).convert("RGB")
    elif match and match.status == "matched_video" and match.local_path and Path(match.local_path).is_file():
        # Extract representative frame via ffmpeg if video file is matched
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tmp_png = Path(tf.name)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", match.local_path, "-vframes", "1", str(tmp_png)],
            check=False,
        )
        if tmp_png.is_file() and tmp_png.stat().st_size > 0:
            src_img = Image.open(tmp_png).convert("RGB")
        tmp_png.unlink(missing_ok=True)
    elif fallback_dir is not None and match is not None:
        candidate = fallback_dir / f"{match.shot_id}.png"
        if candidate.is_file():
            src_img = Image.open(candidate).convert("RGB")

    if src_img is None:
        mode = (match.fallback_mode if match and match.fallback_mode else None) or (
            shot_spec.fallback_mode if shot_spec else None
        )
        if mode == "map_card":
            return _render_map_card(shot_title, shot_subject, layout, shot_spec=shot_spec)
        return _render_clean_info_backdrop(shot_title, shot_subject, layout, shot_spec=shot_spec)

    # Fit image onto 1920x1080: if portrait/square, compose blurred 16:9 backdrop + sharp center
    aspect_src = src_img.width / max(1, src_img.height)
    aspect_dst = w / float(h)
    if aspect_src < 1.2:
        blur_r = int(layout["main_visual"].get("portrait_blur_radius", 28))
        dim = float(layout["main_visual"].get("portrait_backdrop_dim", 0.45))
        bg_scale = max(w / src_img.width, h / src_img.height)
        bg = src_img.resize((int(src_img.width * bg_scale), int(src_img.height * bg_scale)), Image.Resampling.BILINEAR)
        left = (bg.width - w) // 2
        top = (bg.height - h) // 2
        bg = bg.crop((left, top, left + w, top + h)).filter(ImageFilter.GaussianBlur(radius=blur_r))
        bg = ImageEnhance.Brightness(bg).enhance(1.0 - dim)

        fg_scale = min((w * 0.72) / src_img.width, (h * 0.90) / src_img.height)
        fg_w = int(round(src_img.width * fg_scale))
        fg_h = int(round(src_img.height * fg_scale))
        fg = src_img.resize((fg_w, fg_h), Image.Resampling.LANCZOS)
        bg.paste(fg, ((w - fg_w) // 2, int((h - fg_h) * 0.35)))
        return bg

    # Landscape cover resize with slight extra resolution for smooth Ken Burns
    max_zoom = float(layout["main_visual"].get("ken_burns_zoom_max", 1.06))
    cover_w = int(round(w * max_zoom))
    cover_h = int(round(h * max_zoom))
    scale = max(cover_w / src_img.width, cover_h / src_img.height)
    resized = src_img.resize((int(round(src_img.width * scale)), int(round(src_img.height * scale))), Image.Resampling.LANCZOS)
    cx = (resized.width - cover_w) // 2
    cy = (resized.height - cover_h) // 2
    return resized.crop((cx, cy, cx + cover_w, cy + cover_h))


def _render_ui_overlay(
    script: EpisodeScript,
    line: DialogueLine,
    section_title: str,
    cast_cfgs: dict[str, dict[str, Any]],
    layout: dict[str, Any],
) -> Image.Image:
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Top-left chapter/location badge (optically vertically centered)
    if section_title:
        cb = layout["chapter_badge"]
        badge_font = load_font(int(cb["font_size"]))
        bbox = draw.textbbox((0, 0), section_title, font=badge_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        px = int(cb["padding_x"])
        py = int(cb["padding_y"])
        x0 = int(cb["x"])
        y0 = int(cb["y"])
        box_h = th + py * 2 + 4
        _draw_rounded_rect(
            draw,
            (x0, y0, x0 + tw + px * 2 + 12, y0 + box_h),
            radius=14,
            fill=tuple(cb["bg_rgba"]),
            outline=tuple(cb["accent_rgb"]) + (220,),
            width=2,
        )
        draw.rectangle((x0 + 8, y0 + 10, x0 + 14, y0 + box_h - 10), fill=tuple(cb["accent_rgb"]) + (255,))
        text_cy = y0 + (box_h - th) // 2 - bbox[1]
        draw.text((x0 + px + 10 - bbox[0], text_cy), section_title, font=badge_font, fill=tuple(cb["text_rgb"]) + (255,))

    # 2. Optional top-right Info Card
    if line.info_card is not None:
        _draw_info_card(draw, line.info_card, layout)

    # 3. Bottom subtitle panel + speaker badge
    sub = layout["subtitle"]
    px0 = int(sub["panel_x"])
    py0 = int(sub["panel_y"])
    pw = int(sub["panel_width"])
    ph = int(sub["panel_height"])
    _draw_rounded_rect(
        draw,
        (px0, py0, px0 + pw, py0 + ph),
        radius=int(sub["panel_radius"]),
        fill=tuple(sub["panel_bg_rgba"]),
        outline=tuple(sub["panel_border_rgba"]),
        width=2,
    )

    spk_cfg = cast_cfgs[line.speaker]
    spk_style = spk_cfg["subtitle_style"]
    speaker_label = spk_cfg.get("short_name") or spk_cfg.get("name", line.speaker)

    badge_font = load_font(int(sub["badge_font_size"]))
    b_bbox = draw.textbbox((0, 0), speaker_label, font=badge_font)
    b_tw = b_bbox[2] - b_bbox[0]
    b_th = b_bbox[3] - b_bbox[1]
    badge_pad_x = int(sub.get("badge_padding_x", 24))
    badge_inset_x = int(sub.get("badge_inset_x", 24))
    bw = b_tw + badge_pad_x * 2
    bh = int(sub["badge_height"])
    badge_align = str(sub.get("badge_align", "speaker_side")).lower()
    if badge_align == "speaker_side":
        spk_side = str(spk_cfg.get("default_side", "left")).lower()
        bx0 = (px0 + pw - badge_inset_x - bw) if spk_side == "right" else (px0 + badge_inset_x)
    elif badge_align == "center":
        bx0 = px0 + (pw - bw) // 2
    elif badge_align == "right":
        bx0 = px0 + pw - badge_inset_x - bw
    else:
        bx0 = int(sub.get("badge_x", px0 + badge_inset_x))
    by0 = int(sub["badge_y"])
    _draw_rounded_rect(
        draw,
        (bx0, by0, bx0 + bw, by0 + bh),
        radius=14,
        fill=tuple(spk_style["badge_bg_rgb"]) + (255,),
        outline=(255, 255, 255, 215),
        width=3,
    )
    label_x = bx0 + (bw - b_tw) // 2 - b_bbox[0]
    label_y = by0 + (bh - b_th) // 2 - b_bbox[1]
    draw.text((label_x, label_y), speaker_label, font=badge_font, fill=tuple(spk_style["badge_text_rgb"]) + (255,))

    # Subtitle text (outlined, kinsoku-wrapped, pixel-exact optical centering inside panel)
    base_font_size = int(sub["text_font_size"])
    base_line_spacing = int(sub["text_line_spacing"])
    outline_w = int(sub["outline_width"])
    wrapped = _wrap_japanese_text(line.text, max_chars=int(sub["max_chars_per_line"]), max_lines=3)
    if by0 + bh <= py0:
        content_top = py0
        content_bottom = py0 + ph
    else:
        content_top = max(py0, by0 + bh + 4)
        content_bottom = py0 + ph

    safe_pad_y = 18
    avail_h = max(60, (content_bottom - content_top) - safe_pad_y * 2)
    max_text_w = max(200, pw - 64)
    line_spacing = min(base_line_spacing, 10) if len(wrapped) >= 3 else base_line_spacing

    text_font_size = base_font_size
    while True:
        text_font = load_font(text_font_size)
        bboxes = [draw.textbbox((0, 0), ln, font=text_font, stroke_width=outline_w) for ln in wrapped]
        max_ink_w = max((b[2] - b[0]) for b in bboxes) if bboxes else 0
        max_ink_h = max((b[3] - b[1]) for b in bboxes) if bboxes else text_font_size
        line_step = max_ink_h + line_spacing
        first_top = bboxes[0][1] if bboxes else 0
        last_bottom = (len(wrapped) - 1) * line_step + (bboxes[-1][3] if bboxes else text_font_size)
        block_ink_h = last_bottom - first_top
        if (max_ink_w <= max_text_w and block_ink_h <= avail_h) or text_font_size <= 26:
            break
        text_font_size -= 2

    center_h = content_bottom - content_top
    base_y = content_top + (center_h - block_ink_h) // 2 - first_top
    fill_rgba = tuple(spk_style["text_rgb"]) + (255,)
    stroke_rgba = tuple(spk_style["outline_rgb"]) + (255,)

    for i, (tline, tb) in enumerate(zip(wrapped, bboxes)):
        tw = tb[2] - tb[0]
        tx = px0 + (pw - tw) // 2 - tb[0]
        ty = base_y + i * line_step
        draw.text(
            (tx, ty),
            tline,
            font=text_font,
            fill=fill_rgba,
            stroke_width=outline_w,
            stroke_fill=stroke_rgba,
        )

    return overlay


def _draw_info_card(draw: ImageDraw.ImageDraw, card: InfoCard, layout: dict[str, Any]) -> None:
    ic = layout["info_card"]
    x0 = int(ic["x"])
    y0 = int(ic["y"])
    card_w = int(ic["width"])
    pad = int(ic["padding"])
    t_size = int(ic["title_font_size"])
    b_size = int(ic["body_font_size"])
    t_font = load_font(t_size)
    b_font = load_font(b_size)
    max_inner_w = max(120, card_w - pad * 2)

    title_lines = _wrap_text_to_pixel_width(draw, card.title, t_font, max_inner_w)
    bullet_prefix = "・"
    bullet_w = _text_pixel_width(draw, bullet_prefix, b_font)
    body_inner_w = max(80, max_inner_w - bullet_w)

    rows = list(card.bullets)
    if card.rating:
        rows.append(f"評価：{card.rating}")
    wrapped_rows: list[list[str]] = [
        _wrap_text_to_pixel_width(draw, row, b_font, body_inner_w) for row in rows
    ]

    title_step = t_size + 8
    body_step = b_size + 10
    row_gap = 4
    title_block_h = len(title_lines) * title_step
    body_block_h = sum(len(wlines) * body_step for wlines in wrapped_rows) + max(0, len(wrapped_rows) - 1) * row_gap
    card_h = pad * 2 + title_block_h + 12 + body_block_h

    _draw_rounded_rect(
        draw,
        (x0, y0, x0 + card_w, y0 + card_h),
        radius=16,
        fill=tuple(ic["bg_rgba"]),
        outline=tuple(ic["border_rgb"]) + (235,),
        width=3,
    )
    cur_y = y0 + pad
    for t_line in title_lines:
        draw.text((x0 + pad, cur_y), t_line, font=t_font, fill=tuple(ic["border_rgb"]) + (255,))
        cur_y += title_step
    cur_y += 12
    for wlines in wrapped_rows:
        for l_idx, b_line in enumerate(wlines):
            if l_idx == 0:
                draw.text((x0 + pad, cur_y), bullet_prefix, font=b_font, fill=(245, 248, 255, 255))
            draw.text((x0 + pad + bullet_w, cur_y), b_line, font=b_font, fill=(245, 248, 255, 255))
            cur_y += body_step
        cur_y += row_gap


def _merge_credit_lines(script: EpisodeScript, proj: dict[str, Any]) -> list[str]:
    merged: list[str] = []
    default_credits = (proj.get("audio_policy") or {}).get("default_credits") or []
    for item in [*script.bgm_credits, *default_credits]:
        text = str(item).strip()
        if not text:
            continue
        if text not in merged:
            merged.append(text)
    return merged


def _compact_credit_lines(credit_lines: list[str]) -> list[str]:
    compacted: list[str] = []
    for raw in credit_lines:
        text = raw.strip()
        if not text:
            continue
        if text.startswith(("http://", "https://")) and compacted:
            compacted[-1] = f"{compacted[-1]}（{text}）"
        else:
            compacted.append(text)
    return compacted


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
        angle = math.radians(i * 45.0 - 90.0)
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(pts, fill=fill)


def _draw_dashed_rounded_rect(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    radius: int,
    color: tuple[int, int, int, int],
    width: int = 2,
    dash_len: int = 14,
    gap_len: int = 10,
) -> None:
    x0, y0, x1, y1 = xy
    step = dash_len + gap_len
    # Top and bottom horizontal dashed edges
    x = x0 + radius
    while x < x1 - radius:
        ex = min(x + dash_len, x1 - radius)
        draw.line([(x, y0), (ex, y0)], fill=color, width=width)
        draw.line([(x, y1), (ex, y1)], fill=color, width=width)
        x += step
    # Left and right vertical dashed edges
    y = y0 + radius
    while y < y1 - radius:
        ey = min(y + dash_len, y1 - radius)
        draw.line([(x0, y), (x0, ey)], fill=color, width=width)
        draw.line([(x1, y), (x1, ey)], fill=color, width=width)
        y += step
    # Solid corner arcs connecting dashes cleanly
    d = radius * 2
    draw.arc((x0, y0, x0 + d, y0 + d), start=180, end=270, fill=color, width=width)
    draw.arc((x1 - d, y0, x1, y0 + d), start=270, end=360, fill=color, width=width)
    draw.arc((x1 - d, y1 - d, x1, y1), start=0, end=90, fill=color, width=width)
    draw.arc((x0, y1 - d, x0 + d, y1), start=90, end=180, fill=color, width=width)


def _draw_dashed_circle(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[int, int, int, int],
    width: int = 3,
    segments: int = 36,
) -> None:
    bbox = (cx - radius, cy - radius, cx + radius, cy + radius)
    step = 360.0 / float(segments)
    arc_span = step * 0.56
    for i in range(segments):
        st = i * step
        draw.arc(bbox, start=st, end=st + arc_span, fill=color, width=width)


def _extract_ending_music_credit(script: EpisodeScript, proj: dict[str, Any]) -> str:
    """Return a clean, URL-free single-line music credit for the minimal End Screen."""
    end_bgm_cfg = (proj.get("audio_policy") or {}).get("ending_credit_bgm") or {}
    provider = str(end_bgm_cfg.get("provider") or "").strip()
    title = str(end_bgm_cfg.get("title") or "").strip()

    lines = _compact_credit_lines(_merge_credit_lines(script, proj))
    chosen = next((ln for ln in lines if provider and provider in ln), None) if provider else None
    if not chosen:
        chosen = next((ln for ln in reversed(lines) if ln.strip()), "")
    if not chosen and provider and title:
        chosen = f"音楽：{provider}「{title}」"
    if not chosen:
        chosen = "音楽：オリジナルBGM"
    cleaned = re.sub(r"[（(]\s*https?://[^）)]*[）)]", "", chosen)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"^エンディング／クレジットBGM[：:]\s*", "", cleaned).strip()
    if not cleaned:
        return f"音楽：{provider}「{title}」" if (provider and title) else "音楽：オリジナルBGM"
    if not cleaned.startswith(("音楽", "BGM")):
        cleaned = f"音楽：{cleaned}"
    return cleaned


def _resolve_optional_asset_path(raw_path: str | Path | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        return p if p.exists() else None
    if p.exists():
        return p
    resolved = resolve_repo_path(str(p))
    return resolved if resolved.exists() else None


def _load_ending_tea_frames(
    layout: dict[str, Any],
    tea_anim_dir: str | Path | None = None,
) -> list[Image.Image]:
    """Load stop-motion tea duo frames and resize uniformly via shared union bbox."""
    end_cfg = layout.get("ending_screen") or {}
    dir_spec = tea_anim_dir if tea_anim_dir is not None else end_cfg.get("tea_anim_dir")
    resolved_dir = _resolve_optional_asset_path(dir_spec)
    if resolved_dir is None or not resolved_dir.is_dir():
        return []

    frame_paths = sorted(resolved_dir.glob("frame_*.png"))
    if not frame_paths:
        frame_paths = sorted(resolved_dir.glob("*.png"))
    if not frame_paths:
        return []

    raw_frames = [Image.open(fp).convert("RGBA") for fp in frame_paths]
    base_size = raw_frames[0].size
    aligned_frames = [
        im if im.size == base_size else im.resize(base_size, Image.Resampling.LANCZOS)
        for im in raw_frames
    ]

    bboxes = [im.getbbox() for im in aligned_frames if im.getbbox() is not None]
    if bboxes:
        union_bbox = (
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        )
    else:
        union_bbox = (0, 0, base_size[0], base_size[1])

    uw = max(1, union_bbox[2] - union_bbox[0])
    uh = max(1, union_bbox[3] - union_bbox[1])
    target_h = int(end_cfg.get("tea_target_height", 376))
    max_w = int(end_cfg.get("tea_max_width", 530))
    scale = min(max_w / float(uw), target_h / float(uh))
    new_w = max(1, int(round(uw * scale)))
    new_h = max(1, int(round(uh * scale)))

    return [
        im.crop(union_bbox).resize((new_w, new_h), Image.Resampling.LANCZOS)
        for im in aligned_frames
    ]


def _load_ending_prop(
    script: EpisodeScript,
    layout: dict[str, Any],
    ending_prop_path: str | Path | None = None,
) -> Image.Image | None:
    """Load episode-specific chibi prop RGBA PNG trimmed tightly and scaled to prop_target_size."""
    end_cfg = layout.get("ending_screen") or {}
    prop_spec = ending_prop_path if ending_prop_path is not None else script.end_screen_prop
    resolved = _resolve_optional_asset_path(prop_spec)
    if resolved is None or not resolved.is_file():
        return None

    im = Image.open(resolved).convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    target_sz = int(end_cfg.get("prop_target_size", 176))
    scale = target_sz / float(max(1, im.width, im.height))
    nw = max(1, int(round(im.width * scale)))
    nh = max(1, int(round(im.height * scale)))
    return im.resize((nw, nh), Image.Resampling.LANCZOS)


def _draw_thumbs_up_icon(size: int, color: tuple[int, int, int, int] = (255, 255, 255, 255)) -> Image.Image:
    """Render a crisp 4x-supersampled thumbs-up RGBA icon (avoids missing emoji glyphs)."""
    scale = 4
    s = max(16, size * scale)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Wrist cuff on the left
    d.rounded_rectangle(
        (int(s * 0.10), int(s * 0.44), int(s * 0.28), int(s * 0.86)),
        radius=int(s * 0.05),
        fill=color,
    )
    # Palm / knuckle fingers silhouette (rounded plump thumb-up shape)
    d.rounded_rectangle(
        (int(s * 0.33), int(s * 0.42), int(s * 0.82), int(s * 0.86)),
        radius=int(s * 0.12),
        fill=color,
    )
    # Slightly protruding top finger curve for natural silhouette
    d.rounded_rectangle(
        (int(s * 0.56), int(s * 0.42), int(s * 0.89), int(s * 0.58)),
        radius=int(s * 0.08),
        fill=color,
    )
    # Thumb reaching smoothly upward
    thumb_pts = [
        (s * 0.34, s * 0.48),
        (s * 0.49, s * 0.20),
        (s * 0.56, s * 0.11),
        (s * 0.67, s * 0.13),
        (s * 0.67, s * 0.28),
        (s * 0.62, s * 0.46),
    ]
    d.polygon(thumb_pts, fill=color)
    # Smooth rounded thumb tip
    d.ellipse((int(s * 0.52), int(s * 0.09), int(s * 0.68), int(s * 0.25)), fill=color)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _draw_bell_icon(
    size: int,
    color: tuple[int, int, int, int] = (255, 224, 96, 255),
    accent_color: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> Image.Image:
    """Render a crisp 4x-supersampled notification bell RGBA icon."""
    scale = 4
    s = max(16, size * scale)
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Top loop ring
    d.ellipse(
        (int(s * 0.41), int(s * 0.07), int(s * 0.59), int(s * 0.24)),
        fill=color,
    )
    # Main bell dome
    d.pieslice(
        (int(s * 0.22), int(s * 0.16), int(s * 0.78), int(s * 0.74)),
        start=180,
        end=360,
        fill=color,
    )
    d.rectangle(
        (int(s * 0.22), int(s * 0.44), int(s * 0.78), int(s * 0.64)),
        fill=color,
    )
    # Flared skirt
    skirt_pts = [
        (s * 0.22, s * 0.54),
        (s * 0.78, s * 0.54),
        (s * 0.89, s * 0.74),
        (s * 0.11, s * 0.74),
    ]
    d.polygon(skirt_pts, fill=color)
    # Rounded rim bar
    d.rounded_rectangle(
        (int(s * 0.10), int(s * 0.69), int(s * 0.90), int(s * 0.79)),
        radius=int(s * 0.05),
        fill=accent_color,
    )
    # Clapper ball at bottom
    d.ellipse(
        (int(s * 0.40), int(s * 0.79), int(s * 0.60), int(s * 0.95)),
        fill=accent_color,
    )
    # Subtle inner highlight arc
    d.arc(
        (int(s * 0.29), int(s * 0.24), int(s * 0.71), int(s * 0.66)),
        start=196,
        end=248,
        fill=accent_color,
        width=max(2, int(s * 0.045)),
    )
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _draw_chevron_arrow(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    size: float,
    direction: str = "down",
    color: tuple[int, int, int, int] = (255, 255, 255, 255),
) -> None:
    """Draw a clean crisp triangle arrow pointing down or up."""
    hw = size * 0.54
    hh = size * 0.46
    if direction == "up":
        pts = [(cx - hw, cy + hh), (cx + hw, cy + hh), (cx, cy - hh)]
    else:
        pts = [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx, cy + hh)]
    draw.polygon(pts, fill=color)


def _render_ending_base_frame(
    script: EpisodeScript,
    cast_cfgs: dict[str, dict[str, Any]],
    proj: dict[str, Any],
    layout: dict[str, Any],
) -> tuple[Image.Image, dict[str, Any]]:
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])
    end_cfg = layout.get("ending_screen") or {}

    # Bright POP warm cream -> sunny soft peach vertical gradient
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)
    top_rgb = np.array([255.0, 251.0, 236.0], dtype=np.float32)
    mid_rgb = np.array([255.0, 243.0, 214.0], dtype=np.float32)
    bot_rgb = np.array([255.0, 233.0, 198.0], dtype=np.float32)
    grad = np.zeros((h, w, 4), dtype=np.uint8)
    upper = t <= 0.5
    tu = (t[upper] * 2.0)[:, None]
    tl = ((t[~upper] - 0.5) * 2.0)[:, None]
    rows = np.empty((h, 3), dtype=np.float32)
    rows[upper] = top_rgb * (1.0 - tu) + mid_rgb * tu
    rows[~upper] = mid_rgb * (1.0 - tl) + bot_rgb * tl
    grad[:, :, :3] = np.clip(rows, 0, 255).astype(np.uint8)[:, None, :]
    grad[:, :, 3] = 255
    frame = Image.fromarray(grad, mode="RGBA")

    # Subtle pastel polka-dot pattern on a separate alpha layer
    deco = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(deco)
    dot_step_x = 120
    dot_step_y = 96
    for row_idx, py in enumerate(range(40, h, dot_step_y)):
        offset = dot_step_x // 2 if row_idx % 2 == 1 else 0
        for px in range(30 + offset, w, dot_step_x):
            ddraw.ellipse((px - 10, py - 10, px + 10, py + 10), fill=(255, 214, 132, 62))
    # Cheerful pastel geometric sparkles near outer corners (away from overlay slots)
    for sx, sy, ro, ri, col in [
        (78, 86, 20, 7, (255, 196, 62, 220)),
        (114, 140, 11, 4, (246, 128, 92, 185)),
        (1842, 86, 20, 7, (255, 196, 62, 220)),
        (1804, 144, 11, 4, (72, 178, 218, 185)),
        (68, 690, 14, 5, (246, 138, 102, 195)),
        (1852, 695, 14, 5, (72, 178, 218, 195)),
    ]:
        _draw_four_point_star(ddraw, sx, sy, ro, ri, col)
    frame.alpha_composite(deco)

    draw = ImageDraw.Draw(frame, "RGBA")

    # Festive layered POP stripe bars + clean rounded outer frame
    draw.rectangle((0, 0, w, 8), fill=(246, 108, 76, 255))
    draw.rectangle((0, 8, w, 15), fill=(255, 206, 72, 255))
    draw.rectangle((0, h - 15, w, h - 8), fill=(255, 206, 72, 255))
    draw.rectangle((0, h - 8, w, h), fill=(246, 108, 76, 255))
    draw.rounded_rectangle(
        (28, 22, w - 28, h - 22),
        radius=24,
        fill=None,
        outline=(248, 184, 82, 210),
        width=3,
    )

    pinfo = proj.get("project", {})
    ch_short = pinfo.get("provisional_channel_name", script.provisional_channel)
    ch_sub = pinfo.get("channel_subtitle", "オリジナル解説チャンネル")
    ch_full = f"{ch_short}｜{ch_sub}"
    title_text = str(end_cfg.get("title_text") or "ご視聴ありがとうございました！")
    cta_text = str(end_cfg.get("cta_text") or "チャンネル登録・高評価・コメントよろしくお願いします！")
    show_top_cta_pill = bool(end_cfg.get("show_top_cta_pill", False))
    video_slots = int(end_cfg.get("video_slots", 1))
    is_v5_plan_a = (not show_top_cta_pill) and video_slots < 2

    f_title = load_font(66 if not show_top_cta_pill else 74, bold=True)
    f_cta = load_font(32, bold=True)
    f_ch = load_font(24 if not show_top_cta_pill else 22, bold=True)
    f_tab = load_font(21, bold=True)
    f_guide = load_font(23 if is_v5_plan_a else 22, bold=True)
    f_guide_sub = load_font(17, bold=True)

    # --- 1. Prominent Top Hero Header ---
    title_top_y = 40 if not show_top_cta_pill else 32
    title_bbox = draw.textbbox((0, 0), title_text, font=f_title, stroke_width=8)
    t_tw = title_bbox[2] - title_bbox[0]
    t_th = title_bbox[3] - title_bbox[1]
    t_x = (w - t_tw) // 2 - title_bbox[0]
    t_y = title_top_y - title_bbox[1]
    t_mid_y = title_top_y + t_th / 2.0
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sh_draw = ImageDraw.Draw(shadow_layer)
    sh_draw.text(
        (t_x + 4, t_y + 5),
        title_text,
        font=f_title,
        fill=(185, 100, 48, 95),
        stroke_width=8,
        stroke_fill=(185, 100, 48, 95),
    )
    frame.alpha_composite(shadow_layer)
    draw = ImageDraw.Draw(frame, "RGBA")
    draw.text(
        (t_x, t_y),
        title_text,
        font=f_title,
        fill=(232, 66, 50, 255),
        stroke_width=8,
        stroke_fill=(255, 255, 255, 255),
    )
    t_left_edge = (w - t_tw) // 2
    t_right_edge = t_left_edge + t_tw
    _draw_four_point_star(draw, t_left_edge - 44, t_mid_y, 24, 9, (255, 194, 48, 255))
    _draw_four_point_star(draw, t_left_edge - 76, t_mid_y - 18, 12, 4.5, (246, 114, 78, 255))
    _draw_four_point_star(draw, t_right_edge + 44, t_mid_y, 24, 9, (255, 194, 48, 255))
    _draw_four_point_star(draw, t_right_edge + 76, t_mid_y - 18, 12, 4.5, (44, 166, 212, 255))

    if show_top_cta_pill:
        # Legacy opt-in coral CTA pill (v2-v4 style)
        cta_bbox = draw.textbbox((0, 0), cta_text, font=f_cta)
        c_tw = cta_bbox[2] - cta_bbox[0]
        c_th = cta_bbox[3] - cta_bbox[1]
        pill_h = 60
        pill_w = c_tw + 128
        pill_x0 = (w - pill_w) // 2
        pill_y0 = 132
        pill_x1 = pill_x0 + pill_w
        pill_y1 = pill_y0 + pill_h
        pill_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        pdraw = ImageDraw.Draw(pill_layer)
        _draw_rounded_rect(pdraw, (pill_x0 + 3, pill_y0 + 4, pill_x1 + 3, pill_y1 + 4), radius=30, fill=(180, 86, 48, 70))
        frame.alpha_composite(pill_layer)
        draw = ImageDraw.Draw(frame, "RGBA")
        _draw_rounded_rect(
            draw,
            (pill_x0, pill_y0, pill_x1, pill_y1),
            radius=30,
            fill=(242, 92, 56, 255),
            outline=(255, 255, 255, 255),
            width=4,
        )
        ctx = pill_x0 + (pill_w - c_tw) // 2 - cta_bbox[0]
        cty = pill_y0 + (pill_h - c_th) // 2 - cta_bbox[1]
        draw.text((ctx, cty), cta_text, font=f_cta, fill=(255, 255, 255, 255))
        _draw_four_point_star(draw, pill_x0 + 34, pill_y0 + pill_h / 2.0, 14, 5.5, (255, 224, 96, 255))
        _draw_four_point_star(draw, pill_x1 - 34, pill_y0 + pill_h / 2.0, 14, 5.5, (255, 224, 96, 255))
        sub_line_y = 204
    else:
        sub_line_y = 128

    # Compact channel / theme line
    sub_line = f"{ch_full}　／　テーマ：{script.title}"
    sb = draw.textbbox((0, 0), sub_line, font=f_ch)
    draw.text(
        ((w - (sb[2] - sb[0])) // 2 - sb[0], sub_line_y - sb[1]),
        sub_line,
        font=f_ch,
        fill=(118, 76, 48, 255),
    )

    # --- 2. YouTube End Screen Interactive Overlay Zone ---
    def _draw_video_slot(
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        tab_label: str,
        accent: tuple[int, int, int, int],
        dash_col: tuple[int, int, int, int],
        placeholder_en: str,
        ph_col: tuple[int, int, int, int],
    ) -> None:
        nonlocal draw
        sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        _draw_rounded_rect(sd, (x0 + 4, y0 + 6, x1 + 4, y1 + 6), radius=20, fill=(180, 130, 76, 52))
        frame.alpha_composite(sh)
        draw = ImageDraw.Draw(frame, "RGBA")

        _draw_rounded_rect(draw, (x0, y0, x1, y1), radius=20, fill=(255, 255, 255, 228), outline=accent, width=4)
        _draw_dashed_rounded_rect(draw, (x0 + 11, y0 + 11, x1 - 11, y1 - 11), radius=14, color=dash_col, width=2)

        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 - 6
        circle_fill = (ph_col[0], ph_col[1], ph_col[2], 195)
        draw.ellipse((cx - 38, cy - 38, cx + 38, cy + 38), fill=circle_fill, outline=None)
        draw.polygon([(cx - 10, cy - 17), (cx - 10, cy + 17), (cx + 18, cy)], fill=(255, 255, 255, 255))
        eb = draw.textbbox((0, 0), placeholder_en, font=f_guide_sub)
        draw.text((cx - (eb[2] - eb[0]) // 2 - eb[0], cy + 48 - eb[1]), placeholder_en, font=f_guide_sub, fill=ph_col)

        tb = draw.textbbox((0, 0), tab_label, font=f_tab)
        tw_t, th_t = tb[2] - tb[0], tb[3] - tb[1]
        tab_w = tw_t + 44
        tab_h = 38
        tx0 = cx - tab_w // 2
        ty0 = y0 - 30
        _draw_rounded_rect(draw, (tx0, ty0, tx0 + tab_w, ty0 + tab_h), radius=19, fill=accent, outline=(255, 255, 255, 255), width=3)
        draw.text((tx0 + (tab_w - tw_t) // 2 - tb[0], ty0 + (tab_h - th_t) // 2 - tb[1]), tab_label, font=f_tab, fill=(255, 255, 255, 255))

    if video_slots >= 2:
        video_rect = (112, 286, 720, 628)
        _draw_video_slot(
            *video_rect,
            "おすすめ動画",
            (244, 116, 62, 255),
            (244, 152, 106, 175),
            "NEXT VIDEO",
            (210, 156, 130, 200),
        )
        _draw_video_slot(
            1200, 286, 1808, 628,
            "次の動画・再生リスト",
            (40, 150, 198, 255),
            (104, 186, 218, 175),
            "PLAYLIST / NEXT",
            (134, 180, 200, 200),
        )
        scx, scy, sr = w // 2, 460, 142
        sty0 = 256
    elif is_v5_plan_a:
        # v5 Plan A balanced 1-slot layout: 16:9 720x405 Recommended Video + Subscribe circle + C1 tagline
        video_rect = (220, 228, 940, 633)
        _draw_video_slot(
            *video_rect,
            "おすすめ動画",
            (244, 116, 62, 255),
            (244, 152, 106, 175),
            "RECOMMENDED VIDEO",
            (210, 156, 130, 200),
        )
        scx, scy, sr = 1420, 400, 144
        sty0 = 198
    else:
        # Legacy v4 2-element layout
        video_rect = (385, 288, 1057, 666)
        _draw_video_slot(
            *video_rect,
            "おすすめ動画",
            (244, 116, 62, 255),
            (244, 152, 106, 175),
            "RECOMMENDED VIDEO",
            (210, 156, 130, 200),
        )
        scx, scy, sr = 1381, 478, 144
        sty0 = 266

    c_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    csd = ImageDraw.Draw(c_sh)
    csd.ellipse((scx - sr + 4, scy - sr + 6, scx + sr + 4, scy + sr + 6), fill=(185, 120, 72, 52))
    frame.alpha_composite(c_sh)
    draw = ImageDraw.Draw(frame, "RGBA")

    draw.ellipse((scx - (sr + 10), scy - (sr + 10), scx + (sr + 10), scy + (sr + 10)), fill=(255, 212, 96, 135))
    draw.ellipse((scx - sr, scy - sr, scx + sr, scy + sr), fill=(255, 255, 255, 240), outline=(234, 66, 56, 245), width=5)
    _draw_dashed_circle(draw, scx, scy, sr - 12, (238, 126, 116, 185), width=2, segments=32)

    sub_guide_1 = "ここをクリック！"
    sg1 = draw.textbbox((0, 0), sub_guide_1, font=f_guide)
    draw.text((scx - (sg1[2] - sg1[0]) // 2 - sg1[0], scy - 24 - sg1[1]), sub_guide_1, font=f_guide, fill=(228, 86, 74, 225))
    sub_guide_2 = "SUBSCRIBE"
    sg2 = draw.textbbox((0, 0), sub_guide_2, font=f_guide_sub)
    draw.text((scx - (sg2[2] - sg2[0]) // 2 - sg2[0], scy + 12 - sg2[1]), sub_guide_2, font=f_guide_sub, fill=(210, 145, 138, 215))

    sub_tab = "チャンネル登録"
    stb = draw.textbbox((0, 0), sub_tab, font=f_tab)
    st_w, st_h = stb[2] - stb[0], stb[3] - stb[1]
    stab_w = st_w + 46
    stab_h = 38
    stx0 = scx - stab_w // 2
    _draw_rounded_rect(draw, (stx0, sty0, stx0 + stab_w, sty0 + stab_h), radius=19, fill=(232, 62, 54, 255), outline=(255, 255, 255, 255), width=3)
    draw.text((stx0 + (stab_w - st_w) // 2 - stb[0], sty0 + (stab_h - st_h) // 2 - stb[1]), sub_tab, font=f_tab, fill=(255, 255, 255, 255))
    draw.polygon([(scx - 10, sty0 + stab_h), (scx + 10, sty0 + stab_h), (scx, sty0 + stab_h + 13)], fill=(232, 62, 54, 255))

    # Local-perspective tagline ribbon below Subscribe circle (v5 C1)
    subscribe_tagline = str(end_cfg.get("subscribe_tagline") or "").strip()
    if is_v5_plan_a and subscribe_tagline:
        f_tag_sub = load_font(23, bold=True)
        tag_bb = draw.textbbox((0, 0), subscribe_tagline, font=f_tag_sub)
        tg_w, tg_h = tag_bb[2] - tag_bb[0], tag_bb[3] - tag_bb[1]
        rp_w = max(480, tg_w + 92)
        rp_h = 52
        rp_x0 = scx - rp_w // 2
        rp_y0 = 581
        rp_x1 = rp_x0 + rp_w
        rp_y1 = rp_y0 + rp_h

        rp_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rpsd = ImageDraw.Draw(rp_sh)
        _draw_rounded_rect(rpsd, (rp_x0 + 3, rp_y0 + 4, rp_x1 + 3, rp_y1 + 4), radius=26, fill=(186, 128, 72, 56))
        frame.alpha_composite(rp_sh)
        draw = ImageDraw.Draw(frame, "RGBA")

        _draw_rounded_rect(
            draw,
            (rp_x0, rp_y0, rp_x1, rp_y1),
            radius=26,
            fill=(255, 250, 232, 248),
            outline=(242, 180, 56, 255),
            width=4,
        )
        draw.text(
            (scx - tg_w // 2 - tag_bb[0], rp_y0 + (rp_h - tg_h) // 2 - tag_bb[1]),
            subscribe_tagline,
            font=f_tag_sub,
            fill=(166, 56, 36, 255),
        )
        _draw_four_point_star(draw, rp_x0 + 26, rp_y0 + rp_h / 2.0, 11, 4.2, (248, 178, 42, 255))
        _draw_four_point_star(draw, rp_x1 - 26, rp_y0 + rp_h / 2.0, 11, 4.2, (248, 178, 42, 255))

    # --- 3. Credit & v5 Bottom-Right Speech Bubble ---
    credit_mode = str(end_cfg.get("credit_mode", "music_only_minimal")).lower()
    if credit_mode == "music_only_minimal":
        bubble_meta: dict[str, int] = {}
        cta_bubble_enabled = bool(end_cfg.get("cta_bubble_enabled", False))
        bubble_lines = [str(ln).strip() for ln in (end_cfg.get("cta_bubble_lines") or []) if str(ln).strip()]
        if cta_bubble_enabled and bubble_lines:
            bx0, by0, bx1, by1 = 830, 696, 1840, 876
            tail_pts = [(bx0 + 3, 774), (788, 804), (bx0 + 3, 826)]
            tail_outline = [(bx0 + 1, 774), (788, 804), (bx0 + 1, 826)]

            # Soft drop shadow under bubble + tail
            b_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            bsd = ImageDraw.Draw(b_sh)
            _draw_rounded_rect(bsd, (bx0 + 5, by0 + 7, bx1 + 5, by1 + 7), radius=30, fill=(182, 124, 68, 56))
            bsd.polygon([(px + 4, py + 6) for px, py in tail_pts], fill=(182, 124, 68, 56))
            frame.alpha_composite(b_sh)
            draw = ImageDraw.Draw(frame, "RGBA")

            # Outer coral-orange frame + crisp white card body + seamless tail
            _draw_rounded_rect(
                draw,
                (bx0, by0, bx1, by1),
                radius=30,
                fill=(255, 255, 255, 246),
                outline=(244, 126, 68, 255),
                width=5,
            )
            draw.polygon(tail_pts, fill=(255, 255, 255, 246))
            draw.line(tail_outline, fill=(244, 126, 68, 255), width=5, joint="curve")
            # Cover inner outline seam where tail meets rounded rect
            draw.rectangle((bx0 - 1, 778, bx0 + 14, 822), fill=(255, 255, 255, 246))
            # Subtle inner cream decorative trim (fill=None so white bubble interior stays opaque)
            draw.rounded_rectangle(
                (bx0 + 11, by0 + 11, bx1 - 11, by1 - 11),
                radius=22,
                fill=None,
                outline=(255, 214, 152, 185),
                width=2,
            )
            # Dual mini accent circles representing left & right cast banter
            dot_y = by0
            draw.ellipse((868, dot_y - 11, 890, dot_y + 11), fill=(245, 185, 48, 255), outline=(255, 255, 255, 255), width=3)
            draw.ellipse((894, dot_y - 11, 916, dot_y + 11), fill=(232, 66, 54, 255), outline=(255, 255, 255, 255), width=3)

            # Auto-fit centered text lines inside bubble
            max_txt_w = (bx1 - bx0) - 96
            line_specs = [
                (32, (82, 46, 32, 255)),
                (35, (224, 58, 46, 255)),
            ]
            rendered_lines: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int, int], int, int, tuple[int, int, int, int]]] = []
            for li, txt in enumerate(bubble_lines[:2]):
                base_sz, col = line_specs[min(li, len(line_specs) - 1)]
                sz = base_sz
                f_ln = load_font(sz, bold=True)
                bb = draw.textbbox((0, 0), txt, font=f_ln)
                while (bb[2] - bb[0]) > max_txt_w and sz > 20:
                    sz -= 1
                    f_ln = load_font(sz, bold=True)
                    bb = draw.textbbox((0, 0), txt, font=f_ln)
                rendered_lines.append((txt, f_ln, col, bb[2] - bb[0], bb[3] - bb[1], bb))

            line_gap = 18 if len(rendered_lines) > 1 else 0
            total_h = sum(item[4] for item in rendered_lines) + line_gap
            cur_y = by0 + (by1 - by0 - total_h) // 2 - 2
            bcx = (bx0 + bx1) // 2
            for txt, f_ln, col, lw, lh, bb in rendered_lines:
                draw.text((bcx - lw // 2 - bb[0], cur_y - bb[1]), txt, font=f_ln, fill=col)
                cur_y += lh + line_gap

            bubble_meta = {
                "bubble_x0": bx0,
                "bubble_y0": by0,
                "bubble_x1": bx1,
                "bubble_y1": by1,
            }

        music_line = _extract_ending_music_credit(script, proj)
        f_min = load_font(19 if is_v5_plan_a else 20, bold=False)
        mb = draw.textbbox((0, 0), music_line, font=f_min)
        mw, mh = mb[2] - mb[0], mb[3] - mb[1]
        right_margin = int(end_cfg.get("credit_right_margin", 56))
        bottom_margin = int(end_cfg.get("credit_bottom_margin", 34))
        credit_x1 = w - right_margin
        credit_y1 = h - bottom_margin
        credit_x0 = credit_x1 - mw
        credit_y0 = credit_y1 - mh
        draw.text(
            (credit_x0 - mb[0], credit_y0 - mb[1]),
            music_line,
            font=f_min,
            fill=(142, 102, 74, 210),
        )
        meta: dict[str, Any] = {
            "credit_x0": credit_x0,
            "credit_y0": credit_y0,
            "credit_x1": credit_x1,
            "credit_y1": credit_y1,
            "credit_mode": "music_only_minimal",
            "sub_cx": scx,
            "sub_cy": scy,
            "sub_r": sr,
            "sub_tab_y0": sty0,
            "video_rect": video_rect,
        }
        meta.update(bubble_meta)
        return frame, meta

    # Legacy opt-in: compact auto-fit credit box (credit_mode: "box")
    max_box_w = int(end_cfg.get("credit_box_max_width", 1040))
    pad_x = int(end_cfg.get("credit_box_padding_x", 22))
    pad_y = int(end_cfg.get("credit_box_padding_y", 14))
    label_w = 144
    col_gap = 14
    line_step = 24
    row_gap = 9
    f_tag = load_font(16, bold=True)
    f_body = load_font(17, bold=False)

    cast_names = "・".join(cast_cfgs[c].get("name", c) for c in script.cast if c in cast_cfgs) or "・".join(script.cast)
    credit_lines = _compact_credit_lines(_merge_credit_lines(script, proj))
    if not credit_lines:
        credit_lines = ["音楽：オリジナルBGM"]
    src_items = [s.strip() for s in script.sources if s.strip()] if script.sources else ["一次取材・公式発表情報"]
    src_lines: list[str] = []
    max_body_w = max_box_w - pad_x * 2 - label_w - col_gap
    src_buf = ""
    for item in src_items:
        cand = item if not src_buf else f"{src_buf} ／ {item}"
        if draw.textbbox((0, 0), cand, font=f_body)[2] > max_body_w and src_buf:
            src_lines.append(src_buf)
            src_buf = item
        else:
            src_buf = cand
    if src_buf:
        src_lines.append(src_buf)

    comp_cfg = proj.get("compliance") or {}
    cast_suffix = str(comp_cfg.get("cast_credit_suffix") or "").strip()
    cast_credit_label = str(comp_cfg.get("ending_credit_label") or "出演・制作")
    cast_credit_note = str(comp_cfg.get("ending_credit_note") or "").strip()
    cast_row_lines = [f"{cast_names}{cast_suffix}" if cast_suffix else cast_names]
    if cast_credit_note:
        cast_row_lines.append(cast_credit_note)

    credit_rows = [
        (cast_credit_label, (236, 98, 72, 255), cast_row_lines),
        ("音楽・BGM/SE", (226, 146, 36, 255), credit_lines),
        ("参考・取材先", (44, 150, 192, 255), src_lines),
    ]

    wrapped_rows: list[tuple[str, tuple[int, int, int, int], list[str]]] = []
    actual_max_body_w = 0
    for tag_label, tag_col, raw_lines in credit_rows:
        wlines: list[str] = []
        for rl in raw_lines:
            buf = ""
            for ch in rl:
                cand = buf + ch
                cand_w = draw.textbbox((0, 0), cand, font=f_body)[2]
                if cand_w > max_body_w and buf:
                    wlines.append(buf)
                    actual_max_body_w = max(actual_max_body_w, draw.textbbox((0, 0), buf, font=f_body)[2])
                    buf = ch
                else:
                    buf = cand
            if buf:
                wlines.append(buf)
                actual_max_body_w = max(actual_max_body_w, draw.textbbox((0, 0), buf, font=f_body)[2])
        wrapped_rows.append((tag_label, tag_col, wlines))

    box_w = min(max_box_w, pad_x * 2 + label_w + col_gap + actual_max_body_w + 8)
    row_heights = [max(26, len(lines) * line_step) for _, _, lines in wrapped_rows]
    box_h = pad_y * 2 + sum(row_heights) + row_gap * (len(wrapped_rows) - 1)

    credit_align = str(end_cfg.get("credit_box_align", "right")).lower()
    if credit_align == "right":
        right_margin = int(end_cfg.get("credit_box_right_margin", 60))
        panel_x1 = w - right_margin
        panel_x0 = panel_x1 - box_w
        panel_y0 = 678 + max(0, (366 - box_h) // 2)
    else:
        panel_x0 = (w - box_w) // 2
        panel_y0 = 668 + max(0, (348 - box_h) // 2)
        panel_x1 = panel_x0 + box_w
    panel_y1 = panel_y0 + box_h

    cb_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    cbd = ImageDraw.Draw(cb_sh)
    _draw_rounded_rect(cbd, (panel_x0 + 3, panel_y0 + 4, panel_x1 + 3, panel_y1 + 4), radius=16, fill=(180, 128, 70, 48))
    frame.alpha_composite(cb_sh)
    draw = ImageDraw.Draw(frame, "RGBA")

    _draw_rounded_rect(
        draw,
        (panel_x0, panel_y0, panel_x1, panel_y1),
        radius=16,
        fill=(255, 255, 255, 238),
        outline=(236, 174, 86, 235),
        width=2,
    )

    cy = panel_y0 + pad_y
    tag_x = panel_x0 + pad_x
    body_x = tag_x + label_w + col_gap
    for (tag_label, tag_col, wlines), rh in zip(wrapped_rows, row_heights):
        _draw_rounded_rect(draw, (tag_x, cy, tag_x + label_w, cy + 25), radius=8, fill=tag_col)
        gb = draw.textbbox((0, 0), tag_label, font=f_tag)
        gw, gh = gb[2] - gb[0], gb[3] - gb[1]
        draw.text((tag_x + (label_w - gw) // 2 - gb[0], cy + (25 - gh) // 2 - gb[1]), tag_label, font=f_tag, fill=(255, 255, 255, 255))

        for li, wl in enumerate(wlines):
            wb = draw.textbbox((0, 0), wl, font=f_body)
            draw.text((body_x - wb[0], cy + li * line_step + 2 - wb[1]), wl, font=f_body, fill=(68, 52, 42, 255))
        cy += rh + row_gap

    meta = {
        "credit_x0": panel_x0,
        "credit_y0": panel_y0,
        "credit_x1": panel_x1,
        "credit_y1": panel_y1,
        "credit_mode": "box",
        "sub_cx": scx,
        "sub_cy": scy,
        "sub_r": sr,
        "sub_tab_y0": sty0,
        "video_rect": video_rect,
    }
    return frame, meta



def _apply_rounded_card_wipe(
    im: Image.Image,
    radius: int = 22,
    mat_width: int = 5,
    border_width: int = 4,
    border_color: tuple[int, int, int, int] = (244, 126, 68, 255),
) -> tuple[Image.Image, Image.Image]:
    """Return (framed_card_rgba, shadow_rgba) using 4x supersampling for crisp rounded edges."""
    src = im.convert("RGBA")
    w, h = src.size
    ss = 4
    sw, sh = w * ss, h * ss
    sr = max(ss, int(round(radius * ss)))
    smw = max(0, int(round(mat_width * ss)))
    sbw = max(0, int(round(border_width * ss)))
    inset_art = smw + sbw
    ir = max(ss, sr - inset_art)

    # Outer soft warm drop shadow mask matching video slot & speech bubble style
    shadow_hi = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    shd = ImageDraw.Draw(shadow_hi, "RGBA")
    shd.rounded_rectangle((0, 0, sw - 1, sh - 1), radius=sr, fill=(182, 124, 68, 58))
    shadow_rgba = shadow_hi.resize((w, h), Image.Resampling.LANCZOS)

    # Outer card base: coral-orange outer border + white inner mat
    frame_hi = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    fd = ImageDraw.Draw(frame_hi, "RGBA")
    fd.rounded_rectangle((0, 0, sw - 1, sh - 1), radius=sr, fill=border_color)
    if smw > 0:
        fd.rounded_rectangle(
            (sbw, sbw, sw - 1 - sbw, sh - 1 - sbw),
            radius=max(ss, sr - sbw),
            fill=(255, 255, 255, 255),
        )
    card_rgba = frame_hi.resize((w, h), Image.Resampling.LANCZOS)

    # Inner rounded alpha mask for the artwork
    art_w = max(1, w - 2 * (mat_width + border_width))
    art_h = max(1, h - 2 * (mat_width + border_width))
    art_resized = src.resize((art_w, art_h), Image.Resampling.LANCZOS)
    mask_hi = Image.new("L", (art_w * ss, art_h * ss), 0)
    md = ImageDraw.Draw(mask_hi)
    md.rounded_rectangle((0, 0, art_w * ss - 1, art_h * ss - 1), radius=ir, fill=255)
    mask_lo = mask_hi.resize((art_w, art_h), Image.Resampling.LANCZOS)

    art_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    off = mat_width + border_width
    art_layer.paste(art_resized, (off, off), mask_lo)
    card_rgba.alpha_composite(art_layer)
    return card_rgba, shadow_rgba


def _apply_soft_fade_wipe(
    im: Image.Image,
    fade_x_frac: float = 0.065,
    fade_y_frac: float = 0.065,
    corner_radius_frac: float = 0.14,
) -> Image.Image:
    """Apply smoothstep rounded-rectangle edge fade so background melts cleanly into cream canvas."""
    src = im.convert("RGBA")
    arr = np.array(src, dtype=np.uint8)
    h, w, _ = arr.shape

    fx = max(1.0, float(fade_x_frac) * w)
    fy = max(1.0, float(fade_y_frac) * h)
    # Feather band lies inside [0, fx] horizontally and [0, fy] vertically; inner rounded core is opaque
    r = max(2.0, float(corner_radius_frac) * min(w, h))
    half_x = max(1.0, w * 0.5 - fx)
    half_y = max(1.0, h * 0.5 - fy)
    inner_hx = max(0.0, half_x - r)
    inner_hy = max(0.0, half_y - r)

    xs = (np.arange(w, dtype=np.float32) + 0.5) - w * 0.5
    ys = (np.arange(h, dtype=np.float32) + 0.5) - h * 0.5
    dx = np.maximum(np.abs(xs)[None, :] - inner_hx, 0.0)
    dy = np.maximum(np.abs(ys)[:, None] - inner_hy, 0.0)
    # Signed distance outside the opaque rounded core (0 inside, >0 outside)
    dist_out = np.sqrt(dx * dx + dy * dy) - r
    # Normalized feather thickness: smoothly blend fx/fy along direction
    fade_len = max(fx, fy)
    u = np.clip(1.0 - np.maximum(dist_out, 0.0) / fade_len, 0.0, 1.0)
    smooth = u * u * (3.0 - 2.0 * u)

    # Also ensure absolute outer border reaches alpha=0 cleanly even on the narrower axis
    edge_x = np.clip(np.minimum(np.arange(w, dtype=np.float32) + 0.5, w - (np.arange(w, dtype=np.float32) + 0.5)) / fx, 0.0, 1.0)
    edge_y = np.clip(np.minimum(np.arange(h, dtype=np.float32) + 0.5, h - (np.arange(h, dtype=np.float32) + 0.5)) / fy, 0.0, 1.0)
    ex_s = edge_x * edge_x * (3.0 - 2.0 * edge_x)
    ey_s = edge_y * edge_y * (3.0 - 2.0 * edge_y)
    rect_fade = np.minimum(smooth, ex_s[None, :] * ey_s[:, None])

    new_alpha = np.clip(arr[:, :, 3].astype(np.float32) * rect_fade, 0.0, 255.0).astype(np.uint8)
    arr[:, :, 3] = new_alpha
    return Image.fromarray(arr, mode="RGBA")


def _compose_ending_animated_frame(
    base_frame: Image.Image,
    meta: dict[str, Any],
    tea_frames: list[Image.Image],
    prop_img: Image.Image | None,
    sprites: dict[str, dict[str, Any]],
    script: EpisodeScript,
    layout: dict[str, Any],
    frame_idx: int = 0,
    fps: int = 30,
) -> Image.Image:
    """Composite bottom-left stop-motion tea duo (or standing fallback) + synced chibi prop."""
    w, h = base_frame.size
    end_cfg = layout.get("ending_screen") or {}
    frame = base_frame.copy()

    cycle = max(0.3, float(end_cfg.get("stop_motion_cycle_sec", 3.0)))
    t = frame_idx / float(max(1, fps))
    tc = t % cycle

    n_frames = len(tea_frames)
    if n_frames == 3:
        r_end = cycle * (0.90 / 3.0)
        s_end = cycle * (1.85 / 3.0)
        if tc < r_end:
            phase = 0
            bliss_dt = 0.0
            sip_u = 0.0
        elif tc < s_end:
            phase = 1
            bliss_dt = 0.0
            sip_u = (tc - r_end) / max(1e-6, s_end - r_end)
        else:
            phase = 2
            bliss_dt = tc - s_end
            sip_u = 0.0
    elif n_frames > 0:
        seg = cycle / float(n_frames)
        phase = min(n_frames - 1, int(tc / max(1e-6, seg)))
        bliss_dt = tc - phase * seg if phase == n_frames - 1 else 0.0
        sip_u = (tc - phase * seg) / max(1e-6, seg)
    else:
        phase = 0
        bliss_dt = 0.0
        sip_u = (tc % 1.0)

    # --- A. Bottom-Left Tea Stop-Motion Duo (or graceful standing fallback) ---
    fx_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fxd = ImageDraw.Draw(fx_layer, "RGBA")

    if tea_frames:
        active_tea = tea_frames[phase]
        tea_x0 = int(end_cfg.get("tea_left_x", 56))
        tea_bottom_y = int(end_cfg.get("tea_bottom_y", 1054))
        tea_y0 = tea_bottom_y - active_tea.height
        tea_right_x = tea_x0 + active_tea.width

        tea_frame_style = str(end_cfg.get("tea_frame_style", "none")).lower()
        tea_shadow_mode = str(end_cfg.get("tea_shadow_mode", "auto")).lower()
        shadow_poly_cfg = end_cfg.get("tea_shadow_polygon")
        card_shadow_rgba: Image.Image | None = None

        if tea_frame_style == "rounded_card":
            active_tea, card_shadow_rgba = _apply_rounded_card_wipe(
                active_tea,
                radius=int(end_cfg.get("tea_frame_radius", 22)),
                mat_width=int(end_cfg.get("tea_frame_mat_width", 5)),
                border_width=int(end_cfg.get("tea_frame_border_width", 4)),
            )
            if tea_shadow_mode != "none":
                _alpha_composite_safe(frame, card_shadow_rgba, tea_x0 + 5, tea_y0 + 7)
        elif tea_frame_style == "soft_fade":
            active_tea = _apply_soft_fade_wipe(
                active_tea,
                fade_x_frac=float(end_cfg.get("tea_fade_x_frac", 0.065)),
                fade_y_frac=float(end_cfg.get("tea_fade_y_frac", 0.065)),
                corner_radius_frac=float(end_cfg.get("tea_fade_corner_radius_frac", 0.14)),
            )
            if tea_shadow_mode == "polygon" and shadow_poly_cfg and len(shadow_poly_cfg) >= 3:
                poly_pts = [
                    (tea_x0 + active_tea.width * float(pt[0]), tea_y0 + active_tea.height * float(pt[1]))
                    for pt in shadow_poly_cfg
                ]
                fxd.polygon(poly_pts, fill=(176, 122, 70, 44))
                frame.alpha_composite(fx_layer)
            elif tea_shadow_mode == "ellipse":
                sh_pad = int(active_tea.width * 0.04)
                fxd.ellipse(
                    (tea_x0 + sh_pad, tea_bottom_y - 28, tea_right_x - sh_pad, tea_bottom_y + 10),
                    fill=(192, 134, 78, 56),
                )
                frame.alpha_composite(fx_layer)
        else:
            # Legacy transparent cutout path (auto/polygon/ellipse)
            if tea_shadow_mode == "none":
                pass
            elif (tea_shadow_mode in ("auto", "polygon")) and shadow_poly_cfg and len(shadow_poly_cfg) >= 3:
                poly_pts = [
                    (tea_x0 + active_tea.width * float(pt[0]), tea_y0 + active_tea.height * float(pt[1]))
                    for pt in shadow_poly_cfg
                ]
                fxd.polygon(poly_pts, fill=(176, 122, 70, 44))
                frame.alpha_composite(fx_layer)
            else:
                sh_pad = int(active_tea.width * 0.04)
                fxd.ellipse(
                    (tea_x0 + sh_pad, tea_bottom_y - 28, tea_right_x - sh_pad, tea_bottom_y + 10),
                    fill=(192, 134, 78, 56),
                )
                frame.alpha_composite(fx_layer)

        _alpha_composite_safe(frame, active_tea, tea_x0, tea_y0)

        # Cozy procedural steam (teapot/cups) or bliss sparkles (bliss)
        fx_top = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ftd = ImageDraw.Draw(fx_top, "RGBA")
        steam_cfg = end_cfg.get("tea_steam_points")
        if steam_cfg:
            for idx_s, sp_spec in enumerate(steam_cfg):
                if isinstance(sp_spec, dict):
                    sx_frac = float(sp_spec.get("x", 0.5))
                    sy_frac = float(sp_spec.get("y", 0.6))
                    allowed = sp_spec.get("phases", [0, 1, 2])
                    s_alpha_max = float(sp_spec.get("alpha", 175.0))
                else:
                    sx_frac, sy_frac = float(sp_spec[0]), float(sp_spec[1])
                    allowed = [0, 1, 2]
                    s_alpha_max = 175.0
                if phase not in allowed:
                    continue
                steam_phase = (t * 0.85 + idx_s * 0.37) % 1.0
                base_sx = tea_x0 + int(active_tea.width * sx_frac)
                base_sy = tea_y0 + int(active_tea.height * sy_frac)
                rise = int(round(steam_phase * 26.0))
                sway = math.sin(steam_phase * 2.0 * math.pi + idx_s) * 4.5
                alpha_s = int(round(s_alpha_max * math.sin(math.pi * steam_phase)))
                if alpha_s > 8:
                    pts = [
                        (base_sx + sway * 0.35, max(668, base_sy - rise)),
                        (base_sx - sway * 0.55, max(664, base_sy - rise - 10)),
                        (base_sx + sway * 0.45, max(660, base_sy - rise - 20)),
                    ]
                    ftd.line(pts, fill=(214, 186, 152, alpha_s), width=3, joint="curve")
                    ftd.line(pts, fill=(255, 255, 255, min(255, int(alpha_s * 0.9))), width=2, joint="curve")
        elif phase in (0, 1):
            for idx_s, sx_frac in enumerate((0.36, 0.50, 0.64)):
                steam_phase = (t * 0.9 + idx_s * 0.34) % 1.0
                base_sx = tea_x0 + int(active_tea.width * sx_frac)
                base_sy = tea_y0 + int(active_tea.height * (0.48 if phase == 0 else 0.38))
                rise = int(round(steam_phase * 28.0))
                sway = math.sin(steam_phase * 2.0 * math.pi + idx_s) * 6.0
                alpha_s = int(round(165.0 * math.sin(math.pi * steam_phase)))
                if alpha_s > 8:
                    pts = [
                        (base_sx + sway * 0.4, max(668, base_sy - rise)),
                        (base_sx - sway * 0.6, max(664, base_sy - rise - 12)),
                        (base_sx + sway * 0.5, max(660, base_sy - rise - 24)),
                    ]
                    ftd.line(pts, fill=(255, 255, 255, alpha_s), width=4, joint="curve")
        if phase == 2 and bool(end_cfg.get("tea_bliss_sparkles", True)):
            pulse = 0.72 + 0.28 * math.sin(2.0 * math.pi * bliss_dt / 0.55)
            if tea_frame_style in ("rounded_card", "soft_fade"):
                # Place subtle sparkles just outside upper wipe corners so characters stay unobstructed
                spark_specs = [
                    (max(24, tea_x0 - 8), max(652, tea_y0 + 18), 14 * pulse, 5.0 * pulse, (255, 198, 56, 230)),
                    (tea_right_x + 8, max(652, tea_y0 + 20), 13 * pulse, 4.8 * pulse, (248, 122, 92, 220)),
                ]
            else:
                spark_specs = [
                    (tea_x0 + int(active_tea.width * 0.08), max(678, tea_y0 + int(active_tea.height * 0.14)), 15 * pulse, 5.5 * pulse, (255, 198, 56, 235)),
                    (tea_x0 + int(active_tea.width * 0.92), max(676, tea_y0 + int(active_tea.height * 0.12)), 14 * pulse, 5.0 * pulse, (248, 122, 92, 225)),
                    (tea_x0 + int(active_tea.width * 0.50), max(674, tea_y0 + int(active_tea.height * 0.02)), 11 * (1.15 - 0.15 * pulse), 4.0, (255, 214, 72, 225)),
                ]
            for spx, spy, ro, ri, col in spark_specs:
                _draw_four_point_star(ftd, spx, spy, ro, ri, col)
        frame.alpha_composite(fx_top)
    else:
        # Graceful fallback when tea frames are absent: side-by-side standing art on bottom-left
        fb_h = 330
        fb_bottom = int(end_cfg.get("tea_bottom_y", 1054))
        anchors = [155, 375]
        tea_right_x = 500
        for idx_c, char_id in enumerate(script.cast[:2]):
            cspr = sprites.get(char_id)
            if not cspr:
                continue
            expr_dict = cspr["expressions"].get("happy") or cspr["expressions"].get("neutral")
            if not expr_dict:
                continue
            spr = expr_dict["closed_active"]
            scale = fb_h / max(1, spr.height)
            spr_big = spr.resize((max(1, int(round(spr.width * scale))), fb_h), Image.Resampling.LANCZOS)
            ax = anchors[idx_c] if idx_c < len(anchors) else 260
            px = ax - spr_big.width // 2
            py = fb_bottom - spr_big.height
            _alpha_composite_safe(frame, spr_big, px, py)
            tea_right_x = max(tea_right_x, px + spr_big.width)

    # --- B. Episode-Themed Chibi Prop (Synced to Stop-Motion Phase) ---
    if prop_img is not None:
        prop_offset_x = int(end_cfg.get("prop_offset_x", 108))
        if meta.get("credit_mode") == "music_only_minimal":
            if meta.get("bubble_x0") is not None:
                max_cx = int(meta["bubble_x0"]) - prop_img.width // 2 - 58
                prop_cx = min(tea_right_x + prop_offset_x, max_cx)
            else:
                prop_cx = min(tea_right_x + prop_offset_x, w - prop_img.width // 2 - 80)
        else:
            credit_x0 = int(meta.get("credit_x0", 820))
            gap_mid = (tea_right_x + credit_x0) // 2
            prop_cx = min(tea_right_x + prop_offset_x, gap_mid)
            min_cx = tea_right_x + prop_img.width // 2 + 10
            max_cx = credit_x0 - prop_img.width // 2 - 16
            if min_cx <= max_cx:
                prop_cx = max(min_cx, min(max_cx, prop_cx))
            else:
                prop_cx = gap_mid
        prop_base_y = 1004

        dy = 0
        angle = 0.0
        p_scale = 1.0
        if phase == 0:
            p_scale = 1.0 + 0.015 * math.sin(2.0 * math.pi * tc / max(0.3, cycle * 0.30))
        elif phase == 1:
            s = math.sin(math.pi * max(0.0, min(1.0, sip_u)))
            angle = -7.0 * s
            p_scale = 1.0 - 0.03 * s
            dy = int(round(3.0 * s))
        else:
            if bliss_dt < 0.45:
                s = math.sin(math.pi * bliss_dt / 0.45)
                dy = -int(round(22.0 * s))
                angle = 9.0 * s
                p_scale = 1.0 + 0.08 * s
            elif bliss_dt < 0.80:
                s = math.sin(math.pi * (bliss_dt - 0.45) / 0.35)
                dy = -int(round(9.0 * s))
                angle = -4.5 * s
                p_scale = 1.0 + 0.03 * s

        # Ground shadow reacts inversely to jump height
        lift = max(0.0, float(-dy))
        sh_scale = max(0.68, 1.0 - lift / 70.0)
        sh_rx = int(round((prop_img.width * 0.38) * sh_scale))
        sh_ry = int(round(13 * sh_scale))
        sh_alpha = int(round(62 * sh_scale))
        sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        shd = ImageDraw.Draw(sh_layer, "RGBA")
        shd.ellipse(
            (prop_cx - sh_rx, prop_base_y - 6 - sh_ry, prop_cx + sh_rx, prop_base_y - 6 + sh_ry),
            fill=(186, 128, 72, sh_alpha),
        )
        frame.alpha_composite(sh_layer)

        sw = max(1, int(round(prop_img.width * p_scale)))
        sh_img = max(1, int(round(prop_img.height * p_scale)))
        scaled_prop = prop_img.resize((sw, sh_img), Image.Resampling.LANCZOS)
        rot_prop = scaled_prop.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True) if abs(angle) > 0.05 else scaled_prop
        px = prop_cx - rot_prop.width // 2
        py = (prop_base_y - sh_img // 2 + dy) - rot_prop.height // 2
        _alpha_composite_safe(frame, rot_prop, px, py)

        # Twinkling sparkles synced with bliss hop
        if phase == 2:
            sp_pulse = 0.75 + 0.25 * math.sin(2.0 * math.pi * bliss_dt / 0.45)
            p_top_y = max(672, prop_base_y - sh_img + dy)
            ps_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            psd = ImageDraw.Draw(ps_layer, "RGBA")
            prop_sparks = [
                (prop_cx - prop_img.width // 2 - 4, max(674, p_top_y + 16), 14 * sp_pulse, 5.0 * sp_pulse, (255, 198, 52, 240)),
                (prop_cx + prop_img.width // 2 + 6, max(672, p_top_y + 8), 16 * sp_pulse, 6.0 * sp_pulse, (246, 114, 78, 230)),
                (prop_cx + 12, max(670, p_top_y - 12), 11 * sp_pulse, 4.0 * sp_pulse, (255, 224, 92, 235)),
            ]
            for spx, spy, ro, ri, col in prop_sparks:
                _draw_four_point_star(psd, spx, spy, ro, ri, col)
            frame.alpha_composite(ps_layer)

    # --- C. v5 Motion Polish: Subscribe Gold Wave Pulse + Synced Sparkles ---
    show_motion = bool(end_cfg.get("action_badges_enabled", False)) or bool(end_cfg.get("cta_bubble_enabled", False))
    sub_cx = meta.get("sub_cx")
    sub_cy = meta.get("sub_cy")
    sub_r = meta.get("sub_r")
    if show_motion and sub_cx is not None and sub_cy is not None and sub_r is not None:
        ring_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        rld = ImageDraw.Draw(ring_layer, "RGBA")
        wave_period = 1.5
        for wave_offset in (0.0, 0.5):
            u = ((t / wave_period) + wave_offset) % 1.0
            rad = float(sub_r) + 10.0 + u * 24.0
            alpha_w = int(round(220.0 * ((1.0 - u) ** 1.25)))
            width_w = max(2, int(round(6.0 - 3.5 * u)))
            if alpha_w > 6:
                rld.ellipse(
                    (sub_cx - rad, sub_cy - rad, sub_cx + rad, sub_cy + rad),
                    fill=None,
                    outline=(248, 174, 38, alpha_w),
                    width=width_w,
                )
        # Synced joy sparkles around Subscribe circle & speech bubble corner on frame 3 (bliss)
        if phase == 2:
            sp_p = 0.72 + 0.28 * math.sin(2.0 * math.pi * bliss_dt / 0.50)
            sync_sparks = [
                (sub_cx + sub_r + 22, sub_cy - sub_r + 30, 18 * sp_p, 6.5 * sp_p, (255, 198, 48, 240)),
                (sub_cx + sub_r + 42, sub_cy - sub_r + 62, 11 * (1.2 - 0.2 * sp_p), 4.0, (246, 114, 78, 225)),
                (sub_cx - sub_r - 24, sub_cy + sub_r - 26, 15 * sp_p, 5.5 * sp_p, (255, 212, 68, 235)),
            ]
            if meta.get("bubble_x1") is not None and meta.get("bubble_y0") is not None:
                bx1 = int(meta["bubble_x1"])
                by0 = int(meta["bubble_y0"])
                sync_sparks.append((bx1 - 14, by0 + 6, 17 * sp_p, 6.0 * sp_p, (255, 196, 52, 245)))
                sync_sparks.append((bx1 + 12, by0 + 34, 11 * sp_p, 4.0 * sp_p, (44, 166, 212, 225)))
            for spx, spy, ro, ri, col in sync_sparks:
                _draw_four_point_star(rld, spx, spy, ro, ri, col)
        frame.alpha_composite(ring_layer)

    # --- D. v5 Bouncing Action Badges (Option X: Like DOWN + Subscribe UP) ---
    if bool(end_cfg.get("action_badges_enabled", False)) and meta.get("bubble_y1") is not None:
        left_label = str(end_cfg.get("action_badge_left_text") or "高評価で応援！")
        right_label = str(end_cfg.get("action_badge_right_text") or "チャンネル登録はこちら！")
        f_badge = load_font(27, bold=True)
        thumbs_icon = _draw_thumbs_up_icon(34, (255, 255, 255, 255))
        bell_base = _draw_bell_icon(34, (255, 224, 96, 255), (255, 255, 255, 255))
        bell_angle = 7.5 * math.sin(2.0 * math.pi * t / 1.5)
        bell_icon = bell_base.rotate(bell_angle, resample=Image.Resampling.BICUBIC, expand=True)

        y_base = 906
        bh = 66
        rad_b = bh // 2
        # Left badge (sky blue): bounces DOWN toward YouTube's actual Like button
        dy_left = int(round(7.0 * (abs(math.sin(math.pi * t / 1.5)) ** 1.4)))
        # Right badge (coral red): bounces UP toward the Subscribe circle directly above
        dy_right = -int(round(7.0 * (abs(math.sin(math.pi * (t + 0.75) / 1.5)) ** 1.4)))

        badge_specs = [
            (850, 1270, y_base + dy_left, (38, 144, 214, 255), (24, 92, 142, 68), "down", thumbs_icon, left_label),
            (1300, 1820, y_base + dy_right, (232, 62, 54, 255), (156, 38, 32, 72), "up", bell_icon, right_label),
        ]
        for bx0, bx1, by0, fill_col, sh_col, arrow_dir, icon_im, label_txt in badge_specs:
            by1 = by0 + bh
            # Grounded soft shadow
            bsh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            bsd = ImageDraw.Draw(bsh, "RGBA")
            _draw_rounded_rect(bsd, (bx0 + 3, by0 + 5, bx1 + 3, by1 + 5), radius=rad_b, fill=sh_col)
            frame.alpha_composite(bsh)

            bd = ImageDraw.Draw(frame, "RGBA")
            _draw_rounded_rect(bd, (bx0, by0, bx1, by1), radius=rad_b, fill=fill_col, outline=(255, 255, 255, 255), width=4)

            # Subtle glossy highlight strip near top of pill
            hl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            hld = ImageDraw.Draw(hl, "RGBA")
            _draw_rounded_rect(hld, (bx0 + 22, by0 + 7, bx1 - 22, by0 + 20), radius=7, fill=(255, 255, 255, 42))
            frame.alpha_composite(hl)

            bd = ImageDraw.Draw(frame, "RGBA")
            tb = bd.textbbox((0, 0), label_txt, font=f_badge)
            tw_b, th_b = tb[2] - tb[0], tb[3] - tb[1]
            arrow_sz = float(end_cfg.get("action_badge_arrow_size", 28.0))
            icon_w = 34
            gap1, gap2 = 14, 12
            content_w = int(round(arrow_sz)) + gap1 + icon_w + gap2 + tw_b
            cur_x = (bx0 + bx1 - content_w) // 2
            mid_y = by0 + bh / 2.0

            _draw_chevron_arrow(bd, cur_x + arrow_sz / 2.0, mid_y, arrow_sz, direction=arrow_dir, color=(255, 255, 255, 255))
            cur_x += int(round(arrow_sz)) + gap1

            ix_cx = cur_x + icon_w // 2
            _alpha_composite_safe(frame, icon_im, ix_cx - icon_im.width // 2, int(round(mid_y)) - icon_im.height // 2)
            cur_x += icon_w + gap2

            bd = ImageDraw.Draw(frame, "RGBA")
            bd.text((cur_x - tb[0], by0 + (bh - th_b) // 2 - tb[1]), label_txt, font=f_badge, fill=(255, 255, 255, 255))

    return frame



def _render_ending_credit_frame(
    script: EpisodeScript,
    cast_cfgs: dict[str, dict[str, Any]],
    sprites: dict[str, dict[str, Any]],
    proj: dict[str, Any],
    layout: dict[str, Any],
    *,
    tea_anim_dir: str | Path | None = None,
    ending_prop_path: str | Path | None = None,
    frame_idx: int = 0,
    fps: int = 30,
) -> Image.Image:
    base_frame, meta = _render_ending_base_frame(script, cast_cfgs, proj, layout)
    tea_frames = _load_ending_tea_frames(layout, tea_anim_dir=tea_anim_dir)
    prop_img = _load_ending_prop(script, layout, ending_prop_path=ending_prop_path)
    return _compose_ending_animated_frame(
        base_frame,
        meta,
        tea_frames,
        prop_img,
        sprites,
        script,
        layout,
        frame_idx=frame_idx,
        fps=fps,
    )



def _build_ending_audio_wav(
    dst_wav: Path,
    ending_bgm_path: str | Path,
    exact_ending_dur: float,
    *,
    ending_bgm_start_sec: float = 0.0,
    ending_voice_path: str | Path | None = None,
    bgm_volume_with_voice: float = 0.085,
    bgm_volume_no_voice: float = 0.35,
) -> bool:
    """Build ending audio WAV with constant, comfortable BGM volume (no ducking pumping)."""
    e_fi_dur = min(0.5, exact_ending_dur * 0.25)
    e_fo_dur = min(1.2, exact_ending_dur * 0.35)
    e_fo_start = max(0.0, exact_ending_dur - e_fo_dur)
    has_voice = bool(ending_voice_path and Path(ending_voice_path).is_file())

    if has_voice:
        filter_complex = (
            f"[0:a]volume={bgm_volume_with_voice:.4f},afade=t=in:st=0:d={e_fi_dur:.3f},"
            f"afade=t=out:st={e_fo_start:.3f}:d={e_fo_dur:.3f},"
            f"apad=whole_dur={exact_ending_dur:.6f},atrim=0:{exact_ending_dur:.6f}[bgm_e];"
            f"[1:a]volume=1.0,apad=whole_dur={exact_ending_dur:.6f},atrim=0:{exact_ending_dur:.6f}[vo_e];"
            "[vo_e][bgm_e]amix=inputs=2:duration=first:normalize=0[eout]"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{max(0.0, float(ending_bgm_start_sec)):.3f}",
                "-t", f"{exact_ending_dur:.6f}",
                "-i", str(ending_bgm_path),
                "-i", str(ending_voice_path),
                "-filter_complex", filter_complex,
                "-map", "[eout]",
                "-t", f"{exact_ending_dur:.6f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
            ],
            check=True,
        )
        return True

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, float(ending_bgm_start_sec)):.3f}",
            "-t", f"{exact_ending_dur:.6f}",
            "-i", str(ending_bgm_path),
            "-af", (
                f"volume={bgm_volume_no_voice:.4f},afade=t=in:st=0:d={e_fi_dur:.3f},"
                f"afade=t=out:st={e_fo_start:.3f}:d={e_fo_dur:.3f},"
                f"apad=whole_dur={exact_ending_dur:.6f}"
            ),
            "-t", f"{exact_ending_dur:.6f}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
        ],
        check=True,
    )
    return False


def _finalize_ending_audio_wav(
    raw_wav: Path,
    dst_wav: Path,
    exact_ending_dur: float,
    *,
    voice_mixed: bool,
    target_lufs: float = -14.0,
    voice_mix_gain_db: float = -1.0,
    limiter_limit: float = 0.82,
) -> None:
    """Apply consistent gain matching + true-peak limiting to ending audio without pumping constant BGM."""
    if voice_mixed:
        post_af = (
            f"volume={voice_mix_gain_db:.2f}dB,"
            f"alimiter=limit={limiter_limit:.4f}:level=0:attack=5:release=50:latency=1"
        )
    else:
        post_af = f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(raw_wav),
            "-af", post_af,
            "-t", f"{exact_ending_dur:.6f}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
        ],
        check=True,
    )


def render_ending_preview_mp4(
    script: EpisodeScript,
    out_mp4: str | Path,
    ending_bgm_path: str | Path,
    *,
    ending_duration_sec: float = 13.0,
    ending_bgm_start_sec: float = 0.0,
    ending_tea_dir: str | Path | None = None,
    ending_prop_path: str | Path | None = None,
    ending_voice_path: str | Path | None = None,
    characters_dir: str | Path | None = None,
    asset_root_override: str | Path | None = None,
) -> dict[str, Any]:
    """Render a standalone YouTube End Screen preview MP4 with constant-volume BGM."""
    proj = load_project_config()
    layout = load_layout_config()
    fps = int(layout["canvas"]["fps"])
    width = int(layout["canvas"]["width"])
    height = int(layout["canvas"]["height"])
    target_lufs = float((proj.get("video_spec") or {}).get("target_lufs", -14.0))

    cast_cfgs = load_cast_configs(
        script.cast,
        characters_dir=characters_dir,
        asset_root_override=asset_root_override,
    )
    asset_override_path = Path(asset_root_override) if asset_root_override else None
    sprites = _load_character_sprites(cast_cfgs, layout, asset_root_override=asset_override_path)

    end_cfg = layout.get("ending_screen") or {}
    resolved_voice = (
        _resolve_optional_asset_path(ending_voice_path)
        if ending_voice_path is not None
        else _resolve_optional_asset_path(end_cfg.get("voice_path"))
    )
    bgm_vol_voice = float(end_cfg.get("bgm_volume_with_voice", 0.085))
    bgm_vol_solo = float(end_cfg.get("bgm_volume_no_voice", 0.35))

    ending_frames = max(1, int(round(float(ending_duration_sec) * fps)))
    exact_ending_dur = ending_frames / float(fps)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="studio_end_preview_") as tmpdir:
        tmp_p = Path(tmpdir)
        raw_audio = tmp_p / "ending_audio_raw.wav"
        voice_mixed = _build_ending_audio_wav(
            raw_audio,
            ending_bgm_path,
            exact_ending_dur,
            ending_bgm_start_sec=ending_bgm_start_sec,
            ending_voice_path=resolved_voice,
            bgm_volume_with_voice=bgm_vol_voice,
            bgm_volume_no_voice=bgm_vol_solo,
        )
        norm_audio = tmp_p / "ending_audio_norm.wav"
        # When mixing pre-normalized (-14 LUFS) voice with constant-volume BGM, avoid
        # dynamic single-pass loudnorm (it pumps BGM volume up during pauses/outro).
        post_af = (
            "volume=-1.3dB,alimiter=limit=0.84:level=0:attack=5:release=50"
            if voice_mixed
            else f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(raw_audio),
                "-af", post_af,
                "-t", f"{exact_ending_dur:.6f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_audio),
            ],
            check=True,
        )

        vspec = proj.get("video_spec", {})
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-i", str(norm_audio),
            "-c:v", str(vspec.get("video_codec", "libx264")),
            "-pix_fmt", str(vspec.get("pixel_format", "yuv420p")),
            "-preset", "medium", "-crf", "19",
            "-c:a", str(vspec.get("audio_codec", "aac")),
            "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            base_end, end_meta = _render_ending_base_frame(script, cast_cfgs, proj, layout)
            tea_frames = _load_ending_tea_frames(layout, tea_anim_dir=ending_tea_dir)
            prop_img = _load_ending_prop(script, layout, ending_prop_path=ending_prop_path)
            black_bg = Image.new("RGB", (width, height), (10, 12, 18))
            fi_frames = max(1, min(ending_frames // 3, int(round(0.45 * fps))))
            fo_frames = max(1, min(ending_frames // 3, int(round(0.80 * fps))))
            for ef in range(ending_frames):
                frame_rgb = _compose_ending_animated_frame(
                    base_end,
                    end_meta,
                    tea_frames,
                    prop_img,
                    sprites,
                    script,
                    layout,
                    frame_idx=ef,
                    fps=fps,
                ).convert("RGB")
                if ef < fi_frames:
                    alpha = (ef + 1) / float(fi_frames)
                    proc.stdin.write(Image.blend(black_bg, frame_rgb, alpha).tobytes())
                elif ef >= ending_frames - fo_frames:
                    rem = ending_frames - 1 - ef
                    alpha = max(0.0, rem / float(fo_frames))
                    proc.stdin.write(Image.blend(black_bg, frame_rgb, alpha).tobytes())
                else:
                    proc.stdin.write(frame_rgb.tobytes())
        finally:
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    return {
        "out_mp4": str(out_path.resolve()),
        "total_frames": ending_frames,
        "duration_sec": round(exact_ending_dur, 2),
        "fps": fps,
        "width": width,
        "height": height,
        "voice_mixed": voice_mixed,
        "voice_path": str(resolved_voice) if resolved_voice else None,
    }


_OP_FONT_BLACK_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/ipafont-gothic/ipagp.ttf",
]


def _load_op_font(size: int, *, black: bool = True) -> ImageFont.FreeTypeFont:
    if black:
        for cand in _OP_FONT_BLACK_CANDIDATES:
            if Path(cand).is_file():
                return ImageFont.truetype(cand, size=max(1, int(size)), index=0)
    return load_font(max(1, int(size)), bold=True)


def _op_make_vertical_gradient(
    width: int, height: int, stops: list[tuple[int, int, int]]
) -> np.ndarray:
    arr = np.zeros((max(1, height), max(1, width), 3), dtype=np.uint8)
    if not stops:
        return arr
    if len(stops) == 1:
        arr[...] = stops[0]
        return arr
    stops_arr = np.array(stops, dtype=np.float32)
    t = np.linspace(0.0, len(stops_arr) - 1, max(1, height), dtype=np.float32)
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, len(stops_arr) - 2)
    frac = (t - idx0)[:, None]
    col_rgb = stops_arr[idx0] * (1.0 - frac) + stops_arr[idx0 + 1] * frac
    col_rgb = np.clip(np.round(col_rgb), 0, 255).astype(np.uint8)
    return np.repeat(col_rgb[:, None, :], max(1, width), axis=1)


def _op_dilate_alpha_circular(alpha: np.ndarray, radius_px: int) -> np.ndarray:
    r = int(round(radius_px))
    if r <= 0:
        return alpha.copy()
    cur = alpha.copy()
    remaining = r
    while remaining > 0:
        step = min(remaining, 10)
        h, w = cur.shape
        padded = np.pad(cur, step, mode="constant", constant_values=0)
        out = padded[step : step + h, step : step + w].copy()
        angles = 12 if step <= 3 else (20 if step <= 6 else 28)
        rad_list = [step] if step <= 6 else [step, max(1, int(round(step * 0.6)))]
        seen: set[tuple[int, int]] = {(0, 0)}
        offsets: list[tuple[int, int]] = []
        for rad in rad_list:
            n_ang = angles if rad == step else max(12, angles // 2)
            for k in range(n_ang):
                ang = (2.0 * math.pi * k) / n_ang
                dx = int(round(math.cos(ang) * rad))
                dy = int(round(math.sin(ang) * rad))
                if (dx, dy) not in seen:
                    seen.add((dx, dy))
                    offsets.append((dx, dy))
        for dx, dy in offsets:
            np.maximum(out, padded[step + dy : step + dy + h, step + dx : step + dx + w], out=out)
        cur = out
        remaining -= step
    return cur


def _derive_op_badge_texts(
    script: EpisodeScript,
    badge_subtitle_override: Optional[str] = None,
) -> tuple[str, str, str]:
    m = re.match(r"^(\d+)", str(script.episode_id or "").strip())
    ep_num = f"#{int(m.group(1)):02d}" if m else "#01"
    ep_main = str(script.op_badge_title or script.title or "").strip()
    if badge_subtitle_override is not None and str(badge_subtitle_override).strip():
        ep_sub = str(badge_subtitle_override).strip()
    elif script.op_badge_subtitle and str(script.op_badge_subtitle).strip():
        ep_sub = str(script.op_badge_subtitle).strip()
    else:
        raw_sub = str(script.subtitle or "").strip()
        raw_sub = re.split(r"[！？!？＆&/｜|]", raw_sub)[0].strip() if raw_sub else ""
        ep_sub = raw_sub[:18] if len(raw_sub) > 18 else raw_sub
    return ep_num, ep_main, ep_sub


def _render_op_super_outlined_text(
    text: str,
    font_size: int,
    fill_stops: list[tuple[int, int, int]],
    inner_stroke_px: int,
    inner_stroke_rgb: tuple[int, int, int],
    outer_stroke_px: int,
    outer_stroke_rgb: tuple[int, int, int],
    shadow_offset: tuple[int, int] = (4, 8),
    shadow_blur: int = 9,
    shadow_alpha: int = 215,
    ss: int = 2,
) -> tuple[Image.Image, int]:
    font_ss = _load_op_font(font_size * ss, black=True)
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    tb = probe.textbbox((0, 0), text, font=font_ss)
    tw_ss = tb[2] - tb[0]
    th_ss = tb[3] - tb[1]
    pad_1x = outer_stroke_px + max(abs(shadow_offset[0]), abs(shadow_offset[1])) + shadow_blur * 2 + 10
    pad_ss = pad_1x * ss

    cw, ch = tw_ss + pad_ss * 2, th_ss + pad_ss * 2
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).text((pad_ss - tb[0], pad_ss - tb[1]), text, font=font_ss, fill=255)
    fill_arr = np.array(mask, dtype=np.uint8)

    ys = np.where(fill_arr.max(axis=1) > 10)[0]
    grad_rgb = np.zeros((ch, cw, 3), dtype=np.uint8)
    if ys.size > 0:
        y0, y1 = int(ys[0]), int(ys[-1]) + 1
        grad_rgb[y0:y1, :, :] = _op_make_vertical_gradient(cw, y1 - y0, fill_stops)
    else:
        grad_rgb[:] = fill_stops[0]

    inner_arr = _op_dilate_alpha_circular(fill_arr, inner_stroke_px * ss) if inner_stroke_px > 0 else fill_arr
    outer_arr = (
        _op_dilate_alpha_circular(inner_arr, max(0, outer_stroke_px - inner_stroke_px) * ss)
        if outer_stroke_px > inner_stroke_px
        else inner_arr
    )

    out_ss = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if shadow_alpha > 0:
        sh_m = Image.fromarray(outer_arr, mode="L")
        if shadow_blur > 0:
            sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=shadow_blur * ss))
        sh_a = (np.array(sh_m, dtype=np.float32) * (shadow_alpha / 255.0)).astype(np.uint8)
        sh_l = Image.new("RGBA", (cw, ch), (8, 12, 22, 0))
        sh_l.putalpha(Image.fromarray(sh_a, mode="L"))
        shifted = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
        shifted.paste(sh_l, (shadow_offset[0] * ss, shadow_offset[1] * ss))
        out_ss.alpha_composite(shifted)

    if outer_stroke_px > inner_stroke_px:
        ol = Image.new("RGBA", (cw, ch), outer_stroke_rgb + (0,))
        ol.putalpha(Image.fromarray(outer_arr, mode="L"))
        out_ss.alpha_composite(ol)
    if inner_stroke_px > 0:
        il = Image.new("RGBA", (cw, ch), inner_stroke_rgb + (0,))
        il.putalpha(Image.fromarray(inner_arr, mode="L"))
        out_ss.alpha_composite(il)

    fl = Image.fromarray(np.dstack([grad_rgb, fill_arr]), mode="RGBA")
    out_ss.alpha_composite(fl)
    return out_ss.resize((max(1, cw // ss), max(1, ch // ss)), Image.Resampling.LANCZOS), pad_1x


def _draw_op_watermark(
    canvas: Image.Image,
    ov_cfg: dict[str, Any],
    *,
    right_margin: int = 40,
    top_margin: int = 24,
    target_h: int = 178,
) -> None:
    wm_path = _resolve_optional_asset_path(ov_cfg.get("watermark_image"))
    if wm_path is not None and wm_path.is_file():
        wm = Image.open(wm_path).convert("RGBA")
        bbox = wm.getbbox()
        if bbox:
            wm = wm.crop(bbox)
        scale = target_h / max(1, wm.height)
        wm = wm.resize((max(1, int(round(wm.width * scale))), target_h), Image.Resampling.LANCZOS)
        _alpha_composite_safe(canvas, wm, canvas.width - right_margin - wm.width, top_margin)
        return

    raw_poly = ov_cfg.get("watermark_polygon") or []
    polygon: list[tuple[float, float]] = [(float(p[0]), float(p[1])) for p in raw_poly if len(p) >= 2]
    if len(polygon) < 3:
        return

    ss = 2
    min_x = min(p[0] for p in polygon)
    max_x = max(p[0] for p in polygon)
    draw_h = target_h * ss
    draw_w = int(round(max(0.1, max_x - min_x) * draw_h))
    pad = 16 * ss
    cw, ch = draw_w + pad * 2, draw_h + pad * 2
    pts = [(pad + (px - min_x) * draw_h, pad + py * draw_h) for px, py in polygon]

    layer = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sh_m = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(sh_m).polygon(pts, fill=190)
    sh_m = sh_m.filter(ImageFilter.GaussianBlur(radius=6 * ss))
    sh_l = Image.new("RGBA", (cw, ch), (8, 14, 28, 0))
    sh_l.putalpha(sh_m)
    layer.alpha_composite(sh_l, (3 * ss, 5 * ss))

    fg = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    fd = ImageDraw.Draw(fg, "RGBA")
    fd.polygon(pts, fill=(255, 255, 255, 245))
    fd.line(pts + [pts[0]], fill=(16, 36, 76, 255), width=4 * ss, joint="curve")
    layer.alpha_composite(fg)

    small = layer.resize((cw // ss, ch // ss), Image.Resampling.LANCZOS)
    canvas.alpha_composite(small, (canvas.width - right_margin - small.width + pad // ss, top_margin - pad // ss))


def _render_opening_overlay_layers(
    script: EpisodeScript,
    proj: dict[str, Any],
    layout: dict[str, Any],
    *,
    badge_subtitle_override: Optional[str] = None,
) -> tuple[Image.Image, Image.Image]:
    """Return (top_overlay, badge_overlay) RGBA layers for independent fade-in timing."""
    w = int(layout["canvas"]["width"])
    h = int(layout["canvas"]["height"])
    op_cfg = layout.get("opening_sequence") or {}
    ov_cfg = op_cfg.get("overlay") or {}
    pinfo = proj.get("project") or {}

    top_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    badge_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    # Subtle atmospheric navy gradient scrims split across top & bottom layers
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    top_a = np.clip((0.32 - ys) / 0.32, 0.0, 1.0) ** 1.15 * 160.0
    bot_a = np.clip((ys - 0.78) / 0.22, 0.0, 1.0) ** 1.2 * 115.0

    top_scrim = np.zeros((h, w, 4), dtype=np.uint8)
    top_scrim[..., 0], top_scrim[..., 1], top_scrim[..., 2] = 10, 20, 42
    top_scrim[..., 3] = np.clip(top_a, 0, 255).astype(np.uint8).repeat(w, axis=1)
    top_canvas.alpha_composite(Image.fromarray(top_scrim, mode="RGBA"))

    bot_scrim = np.zeros((h, w, 4), dtype=np.uint8)
    bot_scrim[..., 0], bot_scrim[..., 1], bot_scrim[..., 2] = 10, 20, 42
    bot_scrim[..., 3] = np.clip(bot_a, 0, 255).astype(np.uint8).repeat(w, axis=1)
    badge_canvas.alpha_composite(Image.fromarray(bot_scrim, mode="RGBA"))

    probe = ImageDraw.Draw(Image.new("RGBA", (16, 16), (0, 0, 0, 0)))
    canvas = top_canvas

    # 1. Top subtitle pill
    if bool(ov_cfg.get("show_subtitle_pill", True)):
        kicker = str(pinfo.get("channel_subtitle") or "オリジナル解説チャンネル")
        f_kick = _load_op_font(int(ov_cfg.get("subtitle_font_size", 44)), black=True)
        kb = probe.textbbox((0, 0), kicker, font=f_kick)
        kw, kh = kb[2] - kb[0], kb[3] - kb[1]
        pill_w = kw + 72
        pill_h = 74
        px0 = int((w - pill_w) // 2)
        py0 = 18

        pill_sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(pill_sh, "RGBA").rounded_rectangle(
            (px0, py0 + 6, px0 + pill_w, py0 + pill_h + 6), radius=37, fill=(6, 12, 26, 175)
        )
        canvas.alpha_composite(pill_sh.filter(ImageFilter.GaussianBlur(radius=6)))

        d = ImageDraw.Draw(canvas, "RGBA")
        d.rounded_rectangle(
            (px0, py0, px0 + pill_w, py0 + pill_h),
            radius=37,
            fill=(14, 34, 74, 246),
            outline=(250, 212, 102, 255),
            width=4,
        )
        d.text(
            (px0 + 36 - kb[0], py0 + (pill_h - kh) // 2 - kb[1]),
            kicker,
            font=f_kick,
            fill=(255, 255, 255, 255),
        )

    # 2. Main channel title (replaceable dynamically via project.yaml / script.provisional_channel)
    title_text = str(pinfo.get("provisional_channel_name") or script.provisional_channel or "My Commentary Studio")
    title_sz = int(ov_cfg.get("title_font_size", 126))
    title_im, t_pad = _render_op_super_outlined_text(
        title_text,
        font_size=title_sz,
        fill_stops=[(255, 255, 255), (255, 250, 232), (248, 236, 198)],
        inner_stroke_px=10,
        inner_stroke_rgb=(14, 30, 68),
        outer_stroke_px=16,
        outer_stroke_rgb=(245, 196, 64),
        shadow_offset=(4, 8),
        shadow_blur=9,
        shadow_alpha=215,
    )
    max_title_w = w - 320
    if title_im.width > max_title_w:
        scale = max_title_w / float(title_im.width)
        title_im = title_im.resize(
            (max(1, int(round(title_im.width * scale))), max(1, int(round(title_im.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    tx = (w - title_im.width) // 2
    ty = 96 - t_pad
    canvas.alpha_composite(title_im, (tx, ty))

    # 3. Optional top-right watermark (image or configured polygon)
    if bool(ov_cfg.get("show_watermark", False)):
        _draw_op_watermark(top_canvas, ov_cfg, right_margin=40, top_margin=24, target_h=178)

    # 4. Bottom-left high-visibility 2-line episode badge (separate layer for delayed fade-in)
    canvas = badge_canvas
    ep_num, ep_main, ep_sub = _derive_op_badge_texts(script, badge_subtitle_override=badge_subtitle_override)
    bx0 = int(ov_cfg.get("badge_x", 32))
    by0 = int(ov_cfg.get("badge_y", 884))
    bh = int(ov_cfg.get("badge_height", 168))
    max_bw = int(ov_cfg.get("badge_max_width", 820))

    f_num = _load_op_font(int(ov_cfg.get("badge_num_font_size", 60)), black=True)
    nb = probe.textbbox((0, 0), ep_num, font=f_num)
    num_box_w = max(158, (nb[2] - nb[0]) + 44)
    max_text_w = max(240, max_bw - num_box_w - 76)

    main_sz = int(ov_cfg.get("badge_main_font_size", 66))
    while main_sz > 34:
        f_ep_main = _load_op_font(main_sz, black=True)
        mb = probe.textbbox((0, 0), ep_main, font=f_ep_main)
        if (mb[2] - mb[0]) <= max_text_w:
            break
        main_sz -= 2
    else:
        f_ep_main = _load_op_font(34, black=True)
        mb = probe.textbbox((0, 0), ep_main, font=f_ep_main)

    sub_sz = int(ov_cfg.get("badge_sub_font_size", 46))
    f_ep_sub = _load_op_font(sub_sz, black=True)
    sb = probe.textbbox((0, 0), ep_sub, font=f_ep_sub) if ep_sub else (0, 0, 0, 0)
    if ep_sub:
        while sub_sz > 28:
            f_ep_sub = _load_op_font(sub_sz, black=True)
            sb = probe.textbbox((0, 0), ep_sub, font=f_ep_sub)
            if (sb[2] - sb[0]) <= max_text_w:
                break
            sub_sz -= 2

    right_text_w = max(mb[2] - mb[0], sb[2] - sb[0])
    bw = num_box_w + 28 + right_text_w + 42
    bx1, by1 = bx0 + bw, by0 + bh

    bsh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(bsh, "RGBA").rounded_rectangle(
        (bx0 + 4, by0 + 8, bx1 + 4, by1 + 8), radius=18, fill=(4, 10, 22, 200)
    )
    canvas.alpha_composite(bsh.filter(ImageFilter.GaussianBlur(radius=9)))

    d = ImageDraw.Draw(canvas, "RGBA")
    d.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=18,
        fill=(12, 26, 56, 246),
        outline=(250, 208, 86, 255),
        width=5,
    )
    nx0, ny0, nx1, ny1 = bx0 + 13, by0 + 13, bx0 + num_box_w, by1 - 13
    d.rounded_rectangle(
        (nx0, ny0, nx1, ny1),
        radius=13,
        fill=(196, 36, 42, 255),
        outline=(255, 232, 160, 245),
        width=3,
    )
    d.text(
        (
            nx0 + (nx1 - nx0 - (nb[2] - nb[0])) // 2 - nb[0],
            ny0 + (ny1 - ny0 - (nb[3] - nb[1])) // 2 - nb[1] - 2,
        ),
        ep_num,
        font=f_num,
        fill=(255, 255, 255, 255),
        stroke_width=2,
        stroke_fill=(68, 12, 14, 210),
    )

    rx = nx1 + 26
    if ep_sub:
        d.text(
            (rx - mb[0], by0 + 18 - mb[1]),
            ep_main,
            font=f_ep_main,
            fill=(255, 228, 92, 255),
            stroke_width=4,
            stroke_fill=(8, 18, 40, 255),
        )
        div_y = by0 + int(round(bh * 0.56))
        d.line([(rx, div_y), (bx1 - 24, div_y)], fill=(250, 208, 86, 125), width=2)
        sub_h = sb[3] - sb[1]
        sub_y = div_y + ((by1 - 12 - div_y) - sub_h) // 2 - sb[1]
        d.text(
            (rx - sb[0], sub_y),
            ep_sub,
            font=f_ep_sub,
            fill=(255, 255, 255, 255),
            stroke_width=3,
            stroke_fill=(8, 18, 40, 255),
        )
    else:
        main_h = mb[3] - mb[1]
        d.text(
            (rx - mb[0], by0 + (bh - main_h) // 2 - mb[1]),
            ep_main,
            font=f_ep_main,
            fill=(255, 228, 92, 255),
            stroke_width=4,
            stroke_fill=(8, 18, 40, 255),
        )

    return top_canvas, badge_canvas


def _render_opening_overlay(
    script: EpisodeScript,
    proj: dict[str, Any],
    layout: dict[str, Any],
    *,
    badge_subtitle_override: Optional[str] = None,
) -> Image.Image:
    top_ov, badge_ov = _render_opening_overlay_layers(
        script, proj, layout, badge_subtitle_override=badge_subtitle_override
    )
    combined = top_ov.copy()
    combined.alpha_composite(badge_ov, (0, 0))
    return combined


def _iter_video_frames_rgb(
    video_path: Path, width: int, height: int, fps: int, n_frames: int
) -> Iterator[Image.Image]:
    if n_frames <= 0:
        return
    frame_bytes = width * height * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,crop={width}:{height},fps={fps}",
        "-frames:v",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    last_img: Optional[Image.Image] = None
    yielded = 0
    try:
        while yielded < n_frames:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            img = Image.frombytes("RGB", (width, height), chunk)
            last_img = img
            yield img
            yielded += 1
    finally:
        proc.stdout.close()
        proc.wait()

    if last_img is None:
        last_img = Image.new("RGB", (width, height), (14, 20, 32))
    while yielded < n_frames:
        yield last_img
        yielded += 1


def _resolve_op_asset_path(
    explicit_path: str | Path | None,
    config_rel: str | None,
    *,
    asset_root_override: Path | None = None,
) -> Optional[Path]:
    if explicit_path is not None:
        p = resolve_repo_path(explicit_path)
        return p if p.is_file() else None
    if not config_rel:
        return None
    if asset_root_override is not None:
        rel_p = Path(config_rel)
        if rel_p.parts and rel_p.parts[0] == "assets":
            rel_p = Path(*rel_p.parts[1:])
        cand = (asset_root_override / rel_p).resolve()
        return cand if cand.is_file() else None
    cand = resolve_repo_path(config_rel)
    return cand if cand.is_file() else None


def _build_opening_audio_wav(
    dst_wav: Path,
    exact_op_dur: float,
    *,
    op_bgm_path: Optional[Path] = None,
    op_bgm_start_sec: float = 0.0,
    op_bgm_volume: float = 0.34,
    op_se_path: Optional[Path] = None,
    op_se_delay_sec: float = 0.06,
    op_se_volume: float = 0.55,
    fade_in_sec: float = 0.18,
    fade_out_sec: float = 0.35,
    target_lufs: float = -14.0,
    limiter_limit: float = 0.82,
) -> None:
    has_bgm = bool(op_bgm_path and op_bgm_path.is_file())
    has_se = bool(op_se_path and op_se_path.is_file())
    fi_d = min(exact_op_dur * 0.3, max(0.05, float(fade_in_sec)))
    fo_d = min(exact_op_dur * 0.35, max(0.08, float(fade_out_sec)))
    fo_st = max(0.0, exact_op_dur - fo_d)
    limiter = f"alimiter=limit={limiter_limit:.4f}:level=0:attack=5:release=50:latency=1"

    if not has_bgm and not has_se:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                "-t", f"{exact_op_dur:.6f}",
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
            ],
            check=True,
        )
        return

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        raw_mix = Path(tf.name)
    try:
        cmd: list[str] = ["ffmpeg", "-y", "-v", "error"]
        filters: list[str] = []
        mix_labels: list[str] = []
        idx = 0
        if has_bgm:
            assert op_bgm_path is not None
            cmd.extend([
                "-stream_loop", "-1",
                "-ss", f"{max(0.0, float(op_bgm_start_sec)):.3f}",
                "-t", f"{exact_op_dur:.6f}",
                "-i", str(op_bgm_path),
            ])
            filters.append(
                f"[{idx}:a]volume={op_bgm_volume:.4f},"
                f"afade=t=in:st=0:d={fi_d:.3f},"
                f"afade=t=out:st={fo_st:.3f}:d={fo_d:.3f},"
                f"apad=whole_dur={exact_op_dur:.6f},atrim=0:{exact_op_dur:.6f}[op_bgm]"
            )
            mix_labels.append("[op_bgm]")
            idx += 1
        if has_se:
            assert op_se_path is not None
            delay_ms = max(0, int(round(float(op_se_delay_sec) * 1000.0)))
            cmd.extend(["-i", str(op_se_path)])
            filters.append(
                f"[{idx}:a]volume={op_se_volume:.4f},adelay={delay_ms}|{delay_ms},"
                f"apad=whole_dur={exact_op_dur:.6f},atrim=0:{exact_op_dur:.6f}[op_se]"
            )
            mix_labels.append("[op_se]")
            idx += 1

        if len(mix_labels) == 1:
            filters.append(f"{mix_labels[0]}anull[op_raw]")
        else:
            filters.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[op_raw]")
        cmd.extend([
            "-filter_complex", ";".join(filters),
            "-map", "[op_raw]",
            "-t", f"{exact_op_dur:.6f}",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_mix),
        ])
        subprocess.run(cmd, check=True)

        # Normalize OP loudness to match main/ending target LUFS with true-peak ceiling,
        # then pad/trim in a separate pass because loudnorm can trim ~70ms inline with apad.
        post_af = f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11,{limiter}" if has_bgm else limiter
        norm_mix = raw_mix.with_name(raw_mix.stem + "_norm.wav")
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(raw_mix),
                    "-af", post_af,
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_mix),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-i", str(norm_mix),
                    "-af", f"apad=whole_dur={exact_op_dur:.6f},atrim=0:{exact_op_dur:.6f}",
                    "-t", f"{exact_op_dur:.6f}",
                    "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
                ],
                check=True,
            )
        finally:
            norm_mix.unlink(missing_ok=True)
    finally:
        raw_mix.unlink(missing_ok=True)


def _write_opening_frames(
    proc: subprocess.Popen[bytes],
    op_video_path: Path,
    op_overlay: Image.Image | tuple[Image.Image, Image.Image],
    *,
    op_frames: int,
    width: int,
    height: int,
    fps: int,
    op_cfg: dict[str, Any],
) -> None:
    ov_cfg = op_cfg.get("overlay") or {}
    black_bg = Image.new("RGB", (width, height), (10, 12, 18))
    fi_frames = max(1, min(op_frames // 3, int(round(float(op_cfg.get("fade_in_sec", 0.20)) * fps))))
    fo_frames = max(1, min(op_frames // 3, int(round(float(op_cfg.get("fade_out_sec", 0.35)) * fps))))
    ov_start_f = int(round(float(ov_cfg.get("overlay_fade_in_start_sec", 0.12)) * fps))
    ov_dur_f = max(1, int(round(float(ov_cfg.get("overlay_fade_in_dur_sec", 0.28)) * fps)))

    if isinstance(op_overlay, tuple):
        top_ov, badge_ov = op_overlay
        badge_start_sec = float(
            ov_cfg.get("badge_fade_in_start_sec", ov_cfg.get("overlay_fade_in_start_sec", 0.12))
        )
        badge_dur_sec = float(
            ov_cfg.get("badge_fade_in_dur_sec", ov_cfg.get("overlay_fade_in_dur_sec", 0.28))
        )
        badge_start_f = int(round(badge_start_sec * fps))
        badge_dur_f = max(1, int(round(badge_dur_sec * fps)))
        layers = [
            (top_ov, np.array(top_ov.getchannel("A"), dtype=np.float32), ov_start_f, ov_dur_f),
            (badge_ov, np.array(badge_ov.getchannel("A"), dtype=np.float32), badge_start_f, badge_dur_f),
        ]
    else:
        layers = [
            (op_overlay, np.array(op_overlay.getchannel("A"), dtype=np.float32), ov_start_f, ov_dur_f),
        ]

    assert proc.stdin is not None
    for f_idx, bg_rgb in enumerate(_iter_video_frames_rgb(op_video_path, width, height, fps, op_frames)):
        frame_rgba = bg_rgb.convert("RGBA")
        for layer_im, base_alpha, start_f, dur_f in layers:
            if f_idx >= start_f:
                if f_idx < start_f + dur_f:
                    ov_ratio = (f_idx - start_f + 1) / float(dur_f)
                    cur_ov = layer_im.copy()
                    cur_ov.putalpha(
                        Image.fromarray(np.clip(base_alpha * ov_ratio, 0, 255).astype(np.uint8), mode="L")
                    )
                    frame_rgba.alpha_composite(cur_ov, (0, 0))
                else:
                    frame_rgba.alpha_composite(layer_im, (0, 0))
        out_rgb = frame_rgba.convert("RGB")
        if f_idx < fi_frames:
            alpha = (f_idx + 1) / float(fi_frames)
            out_rgb = Image.blend(black_bg, out_rgb, alpha)
        elif f_idx >= op_frames - fo_frames:
            rem = op_frames - 1 - f_idx
            alpha = max(0.0, rem / float(fo_frames))
            out_rgb = Image.blend(black_bg, out_rgb, alpha)
        proc.stdin.write(out_rgb.tobytes())


def render_opening_preview_mp4(
    script: EpisodeScript,
    out_mp4: str | Path,
    *,
    op_video_path: str | Path | None = None,
    op_bgm_path: str | Path | None = None,
    op_bgm_start_sec: float | None = None,
    op_se_path: str | Path | None = None,
    op_duration_sec: float | None = None,
    op_badge_subtitle: str | None = None,
    asset_root_override: str | Path | None = None,
) -> dict[str, Any]:
    """Render a standalone 1920x1080/30fps OP mini-anime preview MP4 with dynamic v3 overlay and swappable BGM/SE."""
    proj = load_project_config()
    layout = load_layout_config()
    fps = int(layout["canvas"]["fps"])
    width = int(layout["canvas"]["width"])
    height = int(layout["canvas"]["height"])
    target_lufs = float((proj.get("video_spec") or {}).get("target_lufs", -14.0))
    mix_cfg = layout.get("audio_mix") or {}
    limiter_limit = float(mix_cfg.get("master_limiter_limit", 0.82))
    op_cfg = layout.get("opening_sequence") or {}
    asset_root_p = Path(asset_root_override) if asset_root_override else None

    resolved_video = _resolve_op_asset_path(
        op_video_path, op_cfg.get("video_path"), asset_root_override=asset_root_p
    )
    if resolved_video is None:
        raise FileNotFoundError(
            f"OP base video not found (explicit={op_video_path}, config={op_cfg.get('video_path')})"
        )
    resolved_bgm = _resolve_op_asset_path(
        op_bgm_path, op_cfg.get("bgm_path"), asset_root_override=asset_root_p
    )
    resolved_se = _resolve_op_asset_path(
        op_se_path, op_cfg.get("se_path"), asset_root_override=asset_root_p
    )
    dur_sec = float(op_duration_sec if op_duration_sec is not None else op_cfg.get("duration_sec", 4.5))
    bgm_start = float(op_bgm_start_sec if op_bgm_start_sec is not None else op_cfg.get("bgm_start_sec", 0.0))
    op_frames = max(1, int(round(dur_sec * fps)))
    exact_op_dur = op_frames / float(fps)

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="studio_op_preview_") as tmpdir:
        tmp_p = Path(tmpdir)
        op_audio = tmp_p / "op_audio.wav"
        _build_opening_audio_wav(
            op_audio,
            exact_op_dur,
            op_bgm_path=resolved_bgm,
            op_bgm_start_sec=bgm_start,
            op_bgm_volume=float(op_cfg.get("bgm_volume", 0.34)),
            op_se_path=resolved_se,
            op_se_delay_sec=float(op_cfg.get("se_delay_sec", 0.06)),
            op_se_volume=float(op_cfg.get("se_volume", 0.55)),
            fade_in_sec=float(op_cfg.get("bgm_fade_in_sec", op_cfg.get("fade_in_sec", 0.20))),
            fade_out_sec=float(op_cfg.get("bgm_fade_out_sec", op_cfg.get("fade_out_sec", 0.35))),
            target_lufs=target_lufs,
            limiter_limit=limiter_limit,
        )
        op_overlay_layers = _render_opening_overlay_layers(
            script, proj, layout, badge_subtitle_override=op_badge_subtitle
        )

        vspec = proj.get("video_spec", {})
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-i", str(op_audio),
            "-c:v", str(vspec.get("video_codec", "libx264")),
            "-pix_fmt", str(vspec.get("pixel_format", "yuv420p")),
            "-preset", "medium", "-crf", "19",
            "-c:a", str(vspec.get("audio_codec", "aac")),
            "-b:a", "192k", "-shortest", "-movflags", "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            _write_opening_frames(
                proc,
                resolved_video,
                op_overlay_layers,
                op_frames=op_frames,
                width=width,
                height=height,
                fps=fps,
                op_cfg=op_cfg,
            )
        finally:
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    return {
        "out_mp4": str(out_path.resolve()),
        "total_frames": op_frames,
        "opening_duration_sec": round(exact_op_dur, 2),
        "fps": fps,
        "width": width,
        "height": height,
        "op_video_path": str(resolved_video),
        "op_bgm_path": str(resolved_bgm) if resolved_bgm else None,
        "op_bgm_start_sec": bgm_start,
        "op_se_path": str(resolved_se) if resolved_se else None,
    }


def _mix_dialogue_segment_audio(
    dst_wav: Path,
    seg_wavs: list[Path],
    seg_se_cues: list[tuple[int, Path]],
    *,
    bgm_path: str | Path | None,
    bgm_vol: float,
    se_vol: float,
    limiter_filter: str,
    fade_in_sec: float = 0.0,
    fade_out_sec: float = 0.0,
    seg_duration_sec: float = 0.0,
    tmp_prefix: str = "seg",
) -> Path:
    parent = dst_wav.parent
    concat_txt = parent / f"{tmp_prefix}_concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_wavs) + "\n", encoding="utf-8")
    voice_master = parent / f"{tmp_prefix}_voice.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(voice_master)],
        check=True,
    )

    has_bgm = bool(bgm_path and Path(bgm_path).is_file())
    raw_out = parent / f"{tmp_prefix}_raw.wav"
    if has_bgm or seg_se_cues:
        cmd_mix: list[str] = ["ffmpeg", "-y", "-v", "error", "-i", str(voice_master)]
        filter_parts: list[str] = []
        mix_labels: list[str] = []
        input_idx = 1

        if has_bgm:
            cmd_mix.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
            filter_parts.append(f"[{input_idx}:a]volume={bgm_vol}[bgm]")
            filter_parts.append("[0:a]asplit=2[vo_sc][vo_mix]")
            filter_parts.append("[bgm][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=40:release=350[bgm_ducked]")
            mix_labels.extend(["[vo_mix]", "[bgm_ducked]"])
            input_idx += 1
        else:
            mix_labels.append("[0:a]")

        for s_idx, (delay_ms, se_file) in enumerate(seg_se_cues):
            cmd_mix.extend(["-i", str(se_file)])
            lbl = f"[se{s_idx}]"
            filter_parts.append(f"[{input_idx}:a]volume={se_vol},adelay={delay_ms}|{delay_ms}{lbl}")
            mix_labels.append(lbl)
            input_idx += 1

        filter_parts.append(
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,{limiter_filter}[aout]"
        )
        cmd_mix.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[aout]",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_out),
        ])
        subprocess.run(cmd_mix, check=True)
    else:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(voice_master),
                "-af", limiter_filter,
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(raw_out),
            ],
            check=True,
        )

    fades: list[str] = []
    if fade_in_sec > 0.0 and seg_duration_sec > fade_in_sec:
        fades.append(f"afade=t=in:st=0:d={fade_in_sec:.3f}")
    if fade_out_sec > 0.0 and seg_duration_sec > 0.0:
        fo_d = min(seg_duration_sec, fade_out_sec)
        fo_st = max(0.0, seg_duration_sec - fo_d)
        fades.append(f"afade=t=out:st={fo_st:.3f}:d={fo_d:.3f}")
    if fades:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(raw_out),
                "-af", ",".join(fades),
                "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(dst_wav),
            ],
            check=True,
        )
    else:
        raw_out.replace(dst_wav)
    return dst_wav


def render_episode(
    script: EpisodeScript,
    media_index: MediaIndex,
    audio_dir: str | Path,
    out_mp4: str | Path,
    bgm_path: str | Path | None = None,
    se_dir: str | Path | None = None,
    fallback_dir: str | Path | None = None,
    characters_dir: str | Path | None = None,
    asset_root_override: str | Path | None = None,
    ending_bgm_path: str | Path | None = None,
    ending_duration_sec: float = 13.0,
    ending_bgm_start_sec: float = 0.0,
    ending_tea_dir: str | Path | None = None,
    ending_prop_path: str | Path | None = None,
    ending_voice_path: str | Path | None = None,
    opening_video_path: str | Path | None = None,
    opening_bgm_path: str | Path | None = None,
    opening_bgm_start_sec: float | None = None,
    opening_se_path: str | Path | None = None,
    opening_duration_sec: float | None = None,
    opening_after_line_id: str | None = None,
    opening_badge_subtitle: str | None = None,
    enable_opening: bool = True,
) -> dict[str, Any]:
    proj = load_project_config()
    layout = load_layout_config()
    fps = int(layout["canvas"]["fps"])
    width = int(layout["canvas"]["width"])
    height = int(layout["canvas"]["height"])

    cast_cfgs = load_cast_configs(
        script.cast,
        characters_dir=characters_dir,
        asset_root_override=asset_root_override,
    )
    asset_override_path = Path(asset_root_override) if asset_root_override else None
    sprites = _load_character_sprites(cast_cfgs, layout, asset_root_override=asset_override_path)

    shot_map = {s.shot_id: s for s in script.shots}
    match_map = {m.shot_id: m for m in media_index.matches}
    section_map = {s.section_id: s.title for s in script.sections}

    # Cache prepared shot backdrops
    backdrops: dict[str, Image.Image] = {}
    fb_dir = Path(fallback_dir) if fallback_dir else None
    for s in script.shots:
        backdrops[s.shot_id] = _prepare_shot_backdrop(
            match_map.get(s.shot_id),
            shot_title=s.title,
            shot_subject=s.subject,
            layout=layout,
            fallback_dir=fb_dir,
            shot_spec=s,
        )

    audio_dir_p = Path(audio_dir)
    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="studio_render_") as tmpdir:
        tmp_p = Path(tmpdir)
        padded_wavs: list[Path] = []
        line_plans: list[dict[str, Any]] = []
        total_frames = 0

        for idx, line in enumerate(script.lines):
            src_wav = _resolve_line_audio_path(audio_dir_p, line, idx)
            raw_dur = get_audio_duration(src_wav)
            slot_dur = raw_dur + max(0.0, float(line.pause_after_sec))
            n_frames = max(1, int(math.ceil(slot_dur * fps)))
            exact_dur = n_frames / float(fps)

            padded = tmp_p / f"seg_{idx:04d}.wav"
            _prepare_padded_wav(src_wav, padded, exact_dur)
            padded_wavs.append(padded)

            speech_frames = min(n_frames, max(1, int(round(raw_dur * fps))))
            mouth_env = compute_mouth_open_envelope(padded, n_frames=n_frames, fps=fps)
            line_plans.append(
                {
                    "line": line,
                    "n_frames": n_frames,
                    "speech_frames": speech_frames,
                    "start_frame": total_frames,
                    "mouth_env": mouth_env,
                }
            )
            total_frames += n_frames

        # Resolve optional post-hook Opening Mini-Anime (OP)
        op_cfg = layout.get("opening_sequence") or {}
        op_insert_mode = str(op_cfg.get("insert_mode", "after_hook")).strip()
        op_enabled = bool(op_cfg.get("enabled", True)) or (opening_video_path is not None)
        resolved_op_video = (
            _resolve_op_asset_path(
                opening_video_path, op_cfg.get("video_path"), asset_root_override=asset_override_path
            )
            if (enable_opening and op_enabled and op_insert_mode != "disabled" and line_plans)
            else None
        )
        has_opening = resolved_op_video is not None
        op_insert_after_idx: Optional[int] = None
        resolved_after_line_id: Optional[str] = None
        op_frames = 0
        exact_op_dur = 0.0
        resolved_op_bgm: Optional[Path] = None
        resolved_op_se: Optional[Path] = None
        op_bgm_start = 0.0

        if has_opening:
            target_after_id = (
                opening_after_line_id
                if opening_after_line_id is not None
                else script.op_after_line_id
            )
            if target_after_id:
                for p_i, plan in enumerate(line_plans):
                    if plan["line"].line_id == target_after_id:
                        op_insert_after_idx = p_i
                        resolved_after_line_id = target_after_id
                        break
                if op_insert_after_idx is None:
                    raise ValueError(f"opening_after_line_id '{target_after_id}' not found in script lines")
            elif op_insert_mode == "before_intro":
                op_insert_after_idx = -1
                resolved_after_line_id = None
            else:
                hook_n = max(1, int(op_cfg.get("default_hook_lines", 4)))
                op_insert_after_idx = min(hook_n, len(line_plans)) - 1
                resolved_after_line_id = line_plans[op_insert_after_idx]["line"].line_id

            op_dur_cfg = float(
                opening_duration_sec if opening_duration_sec is not None else op_cfg.get("duration_sec", 3.8)
            )
            op_frames = max(1, int(round(op_dur_cfg * fps)))
            exact_op_dur = op_frames / float(fps)
            resolved_op_bgm = _resolve_op_asset_path(
                opening_bgm_path, op_cfg.get("bgm_path"), asset_root_override=asset_override_path
            )
            resolved_op_se = _resolve_op_asset_path(
                opening_se_path, op_cfg.get("se_path"), asset_root_override=asset_override_path
            )
            op_bgm_start = float(
                opening_bgm_start_sec if opening_bgm_start_sec is not None else op_cfg.get("bgm_start_sec", 0.0)
            )

        # Collect matching SE cues per line index if se_dir provided
        se_by_line_idx: dict[int, Path] = {}
        if se_dir and Path(se_dir).is_dir():
            se_root = Path(se_dir)
            for p_i, plan in enumerate(line_plans):
                se_name = plan["line"].se
                if not se_name:
                    continue
                for ext in ("", ".wav", ".mp3", ".ogg"):
                    cand = se_root / f"{se_name}{ext}"
                    if cand.is_file():
                        se_by_line_idx[p_i] = cand
                        break

        mix_cfg = layout.get("audio_mix") or {}
        limiter_limit = float(mix_cfg.get("master_limiter_limit", 0.82))
        ending_voice_gain_db = float(mix_cfg.get("ending_voice_gain_db", -1.0))
        target_lufs = float((proj.get("video_spec") or {}).get("target_lufs", -14.0))
        limiter_filter = f"alimiter=limit={limiter_limit:.4f}:level=0:attack=5:release=50:latency=1"
        bgm_vol = float(mix_cfg.get("bgm_default_volume", 0.14))
        se_vol = float(mix_cfg.get("se_volume", 0.55))

        has_ending = bool(
            ending_bgm_path and Path(ending_bgm_path).is_file() and float(ending_duration_sec) > 0.0
        )
        ending_frames = int(round(float(ending_duration_sec) * fps)) if has_ending else 0
        exact_ending_dur = ending_frames / float(fps) if has_ending else 0.0
        main_fo_dur = 0.0
        if has_ending:
            last_tail_sec = (
                max(0.0, (line_plans[-1]["n_frames"] - line_plans[-1]["speech_frames"]) / float(fps))
                if line_plans
                else 0.6
            )
            main_fo_dur = min(0.6, max(0.20, last_tail_sec))

        if has_opening and op_insert_after_idx is not None:
            concat_parts: list[Path] = []
            pre_end = op_insert_after_idx + 1
            if pre_end > 0:
                pre_wavs = padded_wavs[:pre_end]
                pre_frames = sum(int(p["n_frames"]) for p in line_plans[:pre_end])
                pre_se = [
                    (int(round((line_plans[p_i]["start_frame"] / float(fps)) * 1000)), se_by_line_idx[p_i])
                    for p_i in range(pre_end)
                    if p_i in se_by_line_idx
                ]
                pre_audio = _mix_dialogue_segment_audio(
                    tmp_p / "pre_op_audio.wav",
                    pre_wavs,
                    pre_se,
                    bgm_path=bgm_path,
                    bgm_vol=bgm_vol,
                    se_vol=se_vol,
                    limiter_filter=limiter_filter,
                    fade_out_sec=min(0.25, pre_frames / float(fps)),
                    seg_duration_sec=pre_frames / float(fps),
                    tmp_prefix="pre_op",
                )
                concat_parts.append(pre_audio)

            op_audio = tmp_p / "op_audio.wav"
            _build_opening_audio_wav(
                op_audio,
                exact_op_dur,
                op_bgm_path=resolved_op_bgm,
                op_bgm_start_sec=op_bgm_start,
                op_bgm_volume=float(op_cfg.get("bgm_volume", 0.34)),
                op_se_path=resolved_op_se,
                op_se_delay_sec=float(op_cfg.get("se_delay_sec", 0.06)),
                op_se_volume=float(op_cfg.get("se_volume", 0.55)),
                fade_in_sec=float(op_cfg.get("bgm_fade_in_sec", op_cfg.get("fade_in_sec", 0.20))),
                fade_out_sec=float(op_cfg.get("bgm_fade_out_sec", op_cfg.get("fade_out_sec", 0.35))),
                target_lufs=target_lufs,
                limiter_limit=limiter_limit,
            )
            concat_parts.append(op_audio)

            if pre_end < len(line_plans):
                post_wavs = padded_wavs[pre_end:]
                post_start_f = int(line_plans[pre_end]["start_frame"])
                post_frames = sum(int(p["n_frames"]) for p in line_plans[pre_end:])
                post_se = [
                    (
                        int(round(((line_plans[p_i]["start_frame"] - post_start_f) / float(fps)) * 1000)),
                        se_by_line_idx[p_i],
                    )
                    for p_i in range(pre_end, len(line_plans))
                    if p_i in se_by_line_idx
                ]
                post_audio = _mix_dialogue_segment_audio(
                    tmp_p / "post_op_audio.wav",
                    post_wavs,
                    post_se,
                    bgm_path=bgm_path,
                    bgm_vol=bgm_vol,
                    se_vol=se_vol,
                    limiter_filter=limiter_filter,
                    fade_in_sec=min(0.20, post_frames / float(fps)),
                    fade_out_sec=main_fo_dur if has_ending else 0.0,
                    seg_duration_sec=post_frames / float(fps),
                    tmp_prefix="post_op",
                )
                concat_parts.append(post_audio)
        else:
            se_cues = [
                (int(round((line_plans[p_i]["start_frame"] / float(fps)) * 1000)), se_by_line_idx[p_i])
                for p_i in sorted(se_by_line_idx.keys())
            ]
            main_audio = _mix_dialogue_segment_audio(
                tmp_p / "main_audio.wav",
                padded_wavs,
                se_cues,
                bgm_path=bgm_path,
                bgm_vol=bgm_vol,
                se_vol=se_vol,
                limiter_filter=limiter_filter,
                fade_out_sec=main_fo_dur if has_ending else 0.0,
                seg_duration_sec=total_frames / float(fps),
                tmp_prefix="main",
            )
            concat_parts = [main_audio]

        if has_ending:
            ending_audio_raw = tmp_p / "ending_audio_raw.wav"
            ending_audio = tmp_p / "ending_audio.wav"
            end_cfg = layout.get("ending_screen") or {}
            resolved_ending_voice = (
                _resolve_optional_asset_path(ending_voice_path)
                if ending_voice_path is not None
                else _resolve_optional_asset_path(end_cfg.get("voice_path"))
            )
            assert ending_bgm_path is not None
            ending_voice_mixed = _build_ending_audio_wav(
                ending_audio_raw,
                ending_bgm_path,
                exact_ending_dur,
                ending_bgm_start_sec=ending_bgm_start_sec,
                ending_voice_path=resolved_ending_voice,
                bgm_volume_with_voice=float(end_cfg.get("bgm_volume_with_voice", 0.085)),
                bgm_volume_no_voice=float(end_cfg.get("bgm_volume_no_voice", 0.35)),
            )
            _finalize_ending_audio_wav(
                ending_audio_raw,
                ending_audio,
                exact_ending_dur,
                voice_mixed=ending_voice_mixed,
                target_lufs=target_lufs,
                voice_mix_gain_db=ending_voice_gain_db,
                limiter_limit=limiter_limit,
            )
            concat_parts.append(ending_audio)

        if len(concat_parts) == 1:
            final_audio = concat_parts[0]
        else:
            full_concat_txt = tmp_p / "concat_all.txt"
            full_concat_txt.write_text(
                "\n".join(f"file '{p.as_posix()}'" for p in concat_parts) + "\n",
                encoding="utf-8",
            )
            combined_audio = tmp_p / "combined_all.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "concat", "-safe", "0", "-i", str(full_concat_txt),
                    "-c", "copy", str(combined_audio),
                ],
                check=True,
            )
            final_audio = combined_audio

        # Launch ffmpeg accepting raw RGB24 video frames on stdin + final_audio
        vspec = proj.get("video_spec", {})
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-i",
            str(final_audio),
            "-c:v",
            str(vspec.get("video_codec", "libx264")),
            "-pix_fmt",
            str(vspec.get("pixel_format", "yuv420p")),
            "-preset",
            "medium",
            "-crf",
            "19",
            "-c:a",
            str(vspec.get("audio_codec", "aac")),
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        left_slot = layout["characters"]["left_slot"]
        right_slot = layout["characters"]["right_slot"]
        blink_period = int(4.0 * fps)
        blink_len = max(2, int(round(0.12 * fps)))

        shot_spans = _compute_shot_run_spans(line_plans)
        op_overlay = (
            _render_opening_overlay_layers(script, proj, layout, badge_subtitle_override=opening_badge_subtitle)
            if has_opening
            else None
        )

        try:
            if has_opening and op_insert_after_idx == -1 and resolved_op_video is not None and op_overlay is not None:
                _write_opening_frames(
                    proc,
                    resolved_op_video,
                    op_overlay,
                    op_frames=op_frames,
                    width=width,
                    height=height,
                    fps=fps,
                    op_cfg=op_cfg,
                )
                total_frames += op_frames

            for plan_idx, plan in enumerate(line_plans):
                line: DialogueLine = plan["line"]
                n_frames: int = plan["n_frames"]
                speech_frames: int = int(plan.get("speech_frames", n_frames))
                start_f: int = plan["start_frame"]
                run_start_f, run_total_f = shot_spans[plan_idx]
                mouth_env: list[bool] = plan["mouth_env"]

                shot_obj = shot_map.get(line.shot_id)
                sec_id = line.section or (shot_obj.section if shot_obj else "")
                sec_title = section_map.get(sec_id, sec_id)
                backdrop = backdrops.get(line.shot_id)
                if backdrop is None:
                    backdrop = _prepare_shot_backdrop(None, line.shot_id, line.text, layout, fallback_dir=fb_dir, shot_spec=shot_obj)

                ui_overlay = _render_ui_overlay(script, line, sec_title, cast_cfgs, layout)

                is_ken_burns = backdrop.width > width or backdrop.height > height

                for f_local in range(n_frames):
                    global_f = start_f + f_local
                    shot_progress = (global_f - run_start_f) / max(1, run_total_f - 1)
                    if is_ken_burns:
                        fx = (backdrop.width - width) * 0.5 * shot_progress
                        fy = (backdrop.height - height) * 0.5 * shot_progress
                        frame = backdrop.resize(
                            (width, height),
                            resample=Image.Resampling.BILINEAR,
                            box=(fx, fy, fx + width, fy + height),
                        ).convert("RGBA")
                    else:
                        frame = backdrop.convert("RGBA")

                    # Composite cast characters
                    for char_id in script.cast:
                        cspr = sprites.get(char_id)
                        if not cspr:
                            continue
                        char_expr = _resolve_character_expression(char_id, line)
                        expr_dict = cspr["expressions"].get(char_expr) or cspr["expressions"].get("neutral")
                        if not expr_dict:
                            continue

                        is_speaking = char_id == line.speaker
                        mouth_open = is_speaking and mouth_env[f_local]
                        is_blinking = (cspr["blink"] is not None) and ((global_f % blink_period) < blink_len)

                        if is_blinking and not mouth_open:
                            sprite_img = cspr["blink"]["active" if is_speaking else "dim"]
                        else:
                            key_name = ("open_" if mouth_open else "closed_") + ("active" if is_speaking else "dim")
                            sprite_img = expr_dict[key_name]

                        slot = left_slot if cspr["side"] == "left" else right_slot
                        paste_x = int(slot["anchor_x"]) - sprite_img.width // 2
                        paste_y = int(slot["bottom_y"]) - sprite_img.height
                        if is_speaking:
                            slot_bounce_px = int(slot.get("speaker_bounce_px", 10))
                            slot_bounce_hz = float(slot.get("speaker_bounce_hz", 0.75))
                            paste_y -= _compute_speaker_bounce_px(
                                f_local=f_local,
                                speech_frames=speech_frames,
                                fps=fps,
                                bounce_px=slot_bounce_px,
                                bounce_hz=slot_bounce_hz,
                            )

                        _alpha_composite_safe(frame, sprite_img, paste_x, paste_y)

                    frame.alpha_composite(ui_overlay, (0, 0))
                    proc.stdin.write(frame.convert("RGB").tobytes())

                if has_opening and op_insert_after_idx == plan_idx and resolved_op_video is not None and op_overlay is not None:
                    _write_opening_frames(
                        proc,
                        resolved_op_video,
                        op_overlay,
                        op_frames=op_frames,
                        width=width,
                        height=height,
                        fps=fps,
                        op_cfg=op_cfg,
                    )
                    total_frames += op_frames

            if has_ending and ending_frames > 0:
                base_end, end_meta = _render_ending_base_frame(script, cast_cfgs, proj, layout)
                tea_frames = _load_ending_tea_frames(layout, tea_anim_dir=ending_tea_dir)
                prop_img = _load_ending_prop(script, layout, ending_prop_path=ending_prop_path)
                black_bg = Image.new("RGB", (width, height), (10, 12, 18))
                fi_frames = max(1, min(ending_frames // 3, int(round(0.5 * fps))))
                fo_frames = max(1, min(ending_frames // 3, int(round(0.8 * fps))))
                for ef in range(ending_frames):
                    frame_rgb = _compose_ending_animated_frame(
                        base_end,
                        end_meta,
                        tea_frames,
                        prop_img,
                        sprites,
                        script,
                        layout,
                        frame_idx=ef,
                        fps=fps,
                    ).convert("RGB")
                    if ef < fi_frames:
                        alpha = (ef + 1) / float(fi_frames)
                        proc.stdin.write(Image.blend(black_bg, frame_rgb, alpha).tobytes())
                    elif ef >= ending_frames - fo_frames:
                        rem = ending_frames - 1 - ef
                        alpha = max(0.0, rem / float(fo_frames))
                        proc.stdin.write(Image.blend(black_bg, frame_rgb, alpha).tobytes())
                    else:
                        proc.stdin.write(frame_rgb.tobytes())
                total_frames += ending_frames
        finally:
            proc.stdin.close()
            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    return {
        "out_mp4": str(out_path.resolve()),
        "total_frames": total_frames,
        "duration_sec": round(total_frames / float(fps), 2),
        "fps": fps,
        "width": width,
        "height": height,
        "opening_included": has_opening,
        "opening_duration_sec": round(exact_op_dur, 2),
        "opening_after_line_id": resolved_after_line_id,
        "ending_credit_included": has_ending,
        "effective_tiers": {cid: cfg["effective_tier"] for cid, cfg in cast_cfgs.items()},
    }
