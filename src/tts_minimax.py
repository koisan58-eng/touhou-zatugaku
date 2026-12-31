from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Optional

from .config_loader import load_cast_configs, load_project_config
from .models import CostBreakdown, EpisodeScript, MediaIndex


def estimate_cost(
    script: EpisodeScript,
    media_index: Optional[MediaIndex] = None,
    voice_designs: int = 0,
    vision_files: int = 0,
) -> CostBreakdown:
    proj = load_project_config()
    pricing = proj.get("pricing_estimates_usd", {})

    tts_chars = sum(len(line.text) for line in script.lines)
    tts_rate = float(pricing.get("tts_per_1k_chars", 0.06))
    tts_usd = round((tts_chars / 1000.0) * tts_rate, 4)

    fallback_images = 0
    if media_index is not None:
        fallback_images = sum(
            1
            for m in media_index.matches
            if m.status == "fallback_needed" and (m.fallback_mode or "ai_illustration") == "ai_illustration"
        )
    img_rate = float(pricing.get("gemini_pro_image_per_image", 0.134))
    fallback_usd = round(fallback_images * img_rate, 4)

    vd_rate = float(pricing.get("voice_design_per_voice", 3.00))
    vd_usd = round(voice_designs * vd_rate, 4)

    # Vision classification with gemini-2.5-flash is ~0.001 USD/image
    vision_usd = round(vision_files * 0.001, 4)

    jpy_rate = float(pricing.get("jpy_per_usd", 155.0))
    total_usd = round(tts_usd + fallback_usd + vd_usd + vision_usd, 4)

    return CostBreakdown(
        tts_chars=tts_chars,
        tts_usd=tts_usd,
        tts_jpy=round(tts_usd * jpy_rate, 1),
        fallback_images=fallback_images,
        fallback_images_usd=fallback_usd,
        fallback_images_jpy=round(fallback_usd * jpy_rate, 1),
        vision_files=vision_files,
        vision_usd=vision_usd,
        vision_jpy=round(vision_usd * jpy_rate, 1),
        voice_designs=voice_designs,
        voice_design_usd=vd_usd,
        voice_design_jpy=round(vd_usd * jpy_rate, 1),
        total_usd=total_usd,
        total_jpy=round(total_usd * jpy_rate, 1),
    )


def _ensure_fal_key() -> None:
    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY environment variable is not set.")


def design_voice(
    char_id: str,
    prompt: str,
    sample_text: str,
    out_preview_wav: str | Path,
    execute: bool = False,
) -> dict[str, Any]:
    """Create a persistent custom MiniMax voice_id via fal.ai (dry-run unless execute=True)."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("voice_design_endpoint", "fal-ai/minimax/voice-design")
    price_usd = float(proj.get("pricing_estimates_usd", {}).get("voice_design_per_voice", 3.00))
    jpy = round(price_usd * float(proj.get("pricing_estimates_usd", {}).get("jpy_per_usd", 155.0)), 1)

    if not execute:
        return {
            "dry_run": True,
            "char_id": char_id,
            "endpoint": endpoint,
            "estimated_usd": price_usd,
            "estimated_jpy": jpy,
            "prompt": prompt,
            "preview_text": sample_text,
        }

    _ensure_fal_key()
    import fal_client

    result = fal_client.subscribe(
        endpoint,
        arguments={
            "prompt": prompt,
            "preview_text": sample_text,
        },
        with_logs=False,
    )
    out_path = Path(out_preview_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    audio_info = result.get("audio") or {}
    audio_url = audio_info.get("url")
    content_type = audio_info.get("content_type") or ""
    if audio_url:
        if out_path.suffix.lower() == ".wav" and "mpeg" in content_type.lower():
            out_path = out_path.with_suffix(".mp3")
        urllib.request.urlretrieve(audio_url, str(out_path))

    voice_id = result.get("custom_voice_id") or result.get("voice_id")
    return {
        "dry_run": False,
        "char_id": char_id,
        "endpoint": endpoint,
        "custom_voice_id": voice_id,
        "voice_id": voice_id,
        "audio_url": audio_url,
        "content_type": content_type,
        "preview_path": str(out_path),
        "raw": result,
    }


def _line_cache_key(voice_id: str, text: str, speed: float, pitch: int, vol: float) -> str:
    raw = json.dumps(
        {"voice_id": voice_id, "text": text, "speed": speed, "pitch": pitch, "vol": vol},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def trim_silence_pcm_wav(
    src_audio: Path,
    dst_wav: Path,
    threshold_db: float = -55.0,
    margin_sec: float = 0.02,
    min_duration_sec: float = 0.10,
    trim_leading: bool = True,
    trim_trailing: bool = True,
) -> Path:
    """Trim leading/trailing silence in NumPy to avoid FFmpeg areverse+loudnorm filtergraph deadlocks."""
    import tempfile
    import wave

    import numpy as np

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trim_pcm_") as td:
        pcm_src = Path(src_audio)
        need_convert = False
        try:
            with wave.open(str(pcm_src), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                    need_convert = True
        except Exception:
            need_convert = True

        if need_convert:
            pcm_src = Path(td) / "pcm16.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(src_audio), "-c:a", "pcm_s16le", str(pcm_src)],
                check=True,
                timeout=60,
            )

        with wave.open(str(pcm_src), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)

        if n_frames == 0 or not raw:
            dst_wav.write_bytes(pcm_src.read_bytes())
            return dst_wav

        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)
        threshold = 32768.0 * (10.0 ** (threshold_db / 20.0))
        amp = np.max(np.abs(arr), axis=1)
        idx = np.flatnonzero(amp > threshold)
        margin = int(round(margin_sec * sr))
        min_frames = max(1, int(round(min_duration_sec * sr)))

        if idx.size == 0:
            trimmed = arr[: min(len(arr), min_frames)]
        else:
            start = max(0, int(idx[0]) - margin) if trim_leading else 0
            end = min(len(arr), int(idx[-1]) + 1 + margin) if trim_trailing else len(arr)
            if end - start < min_frames:
                end = min(len(arr), start + min_frames)
                start = max(0, end - min_frames)
            trimmed = arr[start:end]

        fade_n = min(int(round(0.012 * sr)), len(trimmed) // 4)
        if fade_n > 1:
            t_arr = trimmed.astype(np.float32)
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n, dtype=np.float32) / float(fade_n - 1)))
            t_arr[:fade_n] *= ramp[:, None]
            t_arr[-fade_n:] *= ramp[::-1, None]
            trimmed = np.clip(np.round(t_arr), -32768, 32767).astype(np.int16)

        with wave.open(str(dst_wav), "wb") as wf:
            wf.setnchannels(ch)
            wf.setsampwidth(sw)
            wf.setframerate(sr)
            wf.writeframes(trimmed.tobytes())
    return dst_wav


def normalize_wav_file(src_audio: Path, dst_wav: Path, target_lufs: float = -14.0) -> None:
    """Trim leading/trailing silence safely, resample to 48kHz stereo WAV, and normalize loudness (2-pass linear)."""
    import tempfile

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="norm_wav_") as td:
        trimmed_wav = Path(td) / "trimmed.wav"
        trim_silence_pcm_wav(
            src_audio,
            trimmed_wav,
            threshold_db=-55.0,
            margin_sec=0.02,
            min_duration_sec=0.10,
            trim_leading=True,
            trim_trailing=True,
        )

        # Pass 1: measure loudness for linear 2-pass loudnorm (avoids dynamic pumping of background noise)
        pass1_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(trimmed_wav),
            "-af",
            f"highpass=f=20,loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]
        pass1_res = subprocess.run(pass1_cmd, capture_output=True, text=True, check=False, timeout=60)
        lin_filter: Optional[str] = None
        if pass1_res.returncode == 0:
            jm = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", pass1_res.stderr, re.S)
            if jm:
                try:
                    stats = json.loads(jm.group(0))
                    keys = ("input_i", "input_lra", "input_tp", "input_thresh", "target_offset")
                    vals = {k: float(stats[k]) for k in keys}
                    if all(math.isfinite(v) for v in vals.values()) and vals["input_i"] > -70.0:
                        lin_filter = (
                            f"highpass=f=20,"
                            f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:linear=true:"
                            f"measured_I={vals['input_i']}:measured_LRA={vals['input_lra']}:"
                            f"measured_TP={vals['input_tp']}:measured_thresh={vals['input_thresh']}:"
                            f"offset={vals['target_offset']},"
                            f"afade=t=in:st=0:d=0.010"
                        )
                except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                    lin_filter = None

        if lin_filter is not None:
            pass2_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(trimmed_wav),
                "-af",
                lin_filter,
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ]
            pass2_res = subprocess.run(pass2_cmd, capture_output=True, text=True, check=False, timeout=60)
            if pass2_res.returncode == 0:
                return

        # Fallback: 1-pass loudnorm
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(trimmed_wav),
            "-af",
            f"highpass=f=20,loudnorm=I={target_lufs}:TP=-1.5:LRA=11,afade=t=in:st=0:d=0.010",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
        if res.returncode != 0:
            # Fallback without loudnorm (e.g., ultra-short <0.2s clips)
            fallback_cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(trimmed_wav),
                "-af",
                "afade=t=in:st=0:d=0.010",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-c:a",
                "pcm_s16le",
                str(dst_wav),
            ]
            subprocess.run(fallback_cmd, check=True, timeout=60)


def synthesize_script(
    script: EpisodeScript,
    out_dir: str | Path,
    execute: bool = False,
    characters_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Synthesize all dialogue lines via MiniMax Speech Turbo with local SHA256 cache."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("tts_endpoint", "fal-ai/minimax/speech-2.8-turbo")
    target_lufs = float(proj.get("video_spec", {}).get("target_lufs", -14.0))
    cast_cfgs = load_cast_configs(script.cast, characters_dir=characters_dir)
    cost = estimate_cost(script)

    out_path = Path(out_dir)
    cache_dir = out_path / "_cache"

    if not execute:
        return {
            "dry_run": True,
            "endpoint": endpoint,
            "line_count": len(script.lines),
            "total_chars": cost.tts_chars,
            "estimated_usd": cost.tts_usd,
            "estimated_jpy": cost.tts_jpy,
            "out_dir": str(out_path),
        }

    _ensure_fal_key()
    import fal_client

    out_path.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    generated: list[str] = []
    cache_hits = 0

    for line in script.lines:
        char_cfg = cast_cfgs.get(line.speaker)
        if not char_cfg:
            raise ValueError(f"Speaker '{line.speaker}' is not in script.cast: {script.cast}")
        voice_cfg = char_cfg.get("voice", {})
        voice_id = voice_cfg.get("voice_id")
        if not voice_id:
            raise RuntimeError(
                f"Character '{line.speaker}' has no voice_id configured yet. Run voice-design first."
            )

        speed = float(voice_cfg.get("speed", 1.0))
        pitch = int(voice_cfg.get("pitch", 0))
        vol = float(voice_cfg.get("vol", 1.0))
        key = _line_cache_key(str(voice_id), line.text, speed, pitch, vol)
        cached_wav = cache_dir / f"{key}.wav"
        target_wav = out_path / f"{line.line_id}.wav"

        if cached_wav.is_file():
            cache_hits += 1
            target_wav.write_bytes(cached_wav.read_bytes())
        else:
            raw_tmp = cache_dir / f"{key}_raw.mp3"
            res = fal_client.subscribe(
                endpoint,
                arguments={
                    "prompt": line.text,
                    "voice_setting": {
                        "voice_id": str(voice_id),
                        "speed": speed,
                        "vol": vol,
                        "pitch": pitch,
                    },
                    "language_boost": "Japanese",
                    "output_format": "url",
                },
                with_logs=False,
            )
            audio_url = (res.get("audio") or {}).get("url")
            if not audio_url:
                raise RuntimeError(f"No audio URL returned for line {line.line_id}: {res}")
            urllib.request.urlretrieve(audio_url, str(raw_tmp))
            normalize_wav_file(raw_tmp, cached_wav, target_lufs=target_lufs)
            raw_tmp.unlink(missing_ok=True)
            target_wav.write_bytes(cached_wav.read_bytes())

        generated.append(str(target_wav))

    return {
        "dry_run": False,
        "endpoint": endpoint,
        "generated_count": len(generated),
        "cache_hits": cache_hits,
        "files": generated,
    }
