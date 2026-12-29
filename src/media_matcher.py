from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image

from .config_loader import load_project_config
from .models import EpisodeScript, MediaIndex, MediaMatch


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def inspect_media_dimensions(path: Path) -> tuple[Optional[int], Optional[int], str, str]:
    """Return (width, height, orientation, media_kind)."""
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        with Image.open(path) as img:
            w, h = img.size
        kind = "photo"
    elif ext in VIDEO_EXTS:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        w, h = None, None
        if res.returncode == 0 and res.stdout.strip():
            payload = json.loads(res.stdout)
            streams = payload.get("streams") or []
            if streams:
                w = streams[0].get("width")
                h = streams[0].get("height")
        kind = "video"
    else:
        return None, None, "unknown", "other"

    if not w or not h:
        return w, h, "unknown", kind
    if w > h:
        orient = "landscape"
    elif h > w:
        orient = "portrait"
    else:
        orient = "square"
    return int(w), int(h), orient, kind


def _normalize_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def match_media_files(
    script: EpisodeScript,
    media_dir: str | Path,
    use_vision: bool = False,
    execute: bool = False,
) -> MediaIndex:
    mdir = Path(media_dir)
    if not mdir.exists():
        mdir.mkdir(parents=True, exist_ok=True)

    candidates = sorted(
        [
            p
            for p in mdir.iterdir()
            if p.is_file() and p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)
        ]
    )

    used_files: set[Path] = set()
    matches: list[MediaMatch] = []
    unmatched_shots = []

    # Pass 1: Deterministic prefix/token match (e.g. SHOT_01_outside.jpg -> shot_01)
    for shot in script.shots:
        shot_norm = _normalize_token(shot.shot_id)
        matched_file: Optional[Path] = None
        for fpath in candidates:
            if fpath in used_files:
                continue
            stem_norm = _normalize_token(fpath.stem)
            if stem_norm.startswith(shot_norm) or re.search(
                rf"(^|[^a-z0-9]){re.escape(shot.shot_id.lower())}([^a-z0-9]|$)",
                fpath.stem.lower(),
            ):
                matched_file = fpath
                break

        if matched_file is not None:
            used_files.add(matched_file)
            w, h, orient, kind = inspect_media_dimensions(matched_file)
            status = "matched_video" if kind == "video" else "matched_photo"
            matches.append(
                MediaMatch(
                    shot_id=shot.shot_id,
                    status=status,
                    local_path=str(matched_file.resolve()),
                    orientation=orient,  # type: ignore[arg-type]
                    width=w,
                    height=h,
                    caption=shot.title,
                    match_confidence=1.0,
                )
            )
        else:
            unmatched_shots.append(shot)

    remaining_files = [p for p in candidates if p not in used_files]

    # Pass 2: Optional Gemini Vision matching for unnamed files (strictly gated)
    if use_vision and execute and remaining_files and unmatched_shots:
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY or GEMINI_API_KEY is required when running --use-vision --execute.")
        vision_matches = _match_with_gemini_vision(unmatched_shots, remaining_files, api_key)
        still_unmatched = []
        for shot in unmatched_shots:
            picked = vision_matches.get(shot.shot_id)
            if picked is not None and picked not in used_files:
                used_files.add(picked)
                w, h, orient, kind = inspect_media_dimensions(picked)
                status = "matched_video" if kind == "video" else "matched_photo"
                matches.append(
                    MediaMatch(
                        shot_id=shot.shot_id,
                        status=status,
                        local_path=str(picked.resolve()),
                        orientation=orient,  # type: ignore[arg-type]
                        width=w,
                        height=h,
                        caption=shot.title,
                        match_confidence=0.85,
                    )
                )
            else:
                still_unmatched.append(shot)
        unmatched_shots = still_unmatched
        remaining_files = [p for p in candidates if p not in used_files]

    # Remaining unmatched shots become AI fallback candidates
    for shot in unmatched_shots:
        matches.append(
            MediaMatch(
                shot_id=shot.shot_id,
                status="fallback_needed",
                local_path=None,
                orientation="unknown",
                caption=shot.title,
                match_confidence=0.0,
                fallback_mode=shot.fallback_mode,
                fallback_prompt=shot.fallback_prompt or f"{shot.title}: {shot.subject}",
            )
        )

    # Preserve shot order from script
    order_map = {s.shot_id: idx for idx, s in enumerate(script.shots)}
    matches.sort(key=lambda m: order_map.get(m.shot_id, 9999))

    return MediaIndex(
        episode_id=script.episode_id,
        media_dir=str(mdir.resolve()),
        matches=matches,
        unmatched_files=[str(p.resolve()) for p in remaining_files],
    )


def _match_with_gemini_vision(shots, image_files: list[Path], api_key: str) -> dict[str, Path]:
    from google import genai
    from google.genai import types

    proj = load_project_config()
    model_name = proj.get("models", {}).get("vision_model", "gemini-2.5-flash")
    client = genai.Client(api_key=api_key)

    photo_files = [p for p in image_files if p.suffix.lower() in IMAGE_EXTS]
    if not photo_files:
        return {}

    shot_desc = "\n".join(f"- {s.shot_id}: {s.title} ({s.subject})" for s in shots)
    contents: list = [
        "Match each photo index (0-based) to the best shot_id below. Return ONLY JSON object mapping shot_id -> integer index (or null).\n\nShots:\n"
        + shot_desc
    ]
    for idx, p in enumerate(photo_files):
        contents.append(f"Photo {idx} ({p.name}):")
        contents.append(types.Part.from_bytes(data=p.read_bytes(), mime_type="image/jpeg" if p.suffix.lower() in {".jpg", ".jpeg"} else "image/png"))

    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    mapping_raw = json.loads(resp.text or "{}")
    result: dict[str, Path] = {}
    for shot_id, idx in mapping_raw.items():
        if isinstance(idx, int) and 0 <= idx < len(photo_files):
            result[shot_id] = photo_files[idx]
    return result
