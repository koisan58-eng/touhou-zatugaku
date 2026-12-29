from __future__ import annotations

import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from .config_loader import load_project_config


def _audio_duration_sec(audio_path: Path) -> float:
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


def generate_bgm_cassetteai(
    prompt: str,
    duration_sec: int,
    out_path: str | Path,
    execute: bool = False,
) -> dict[str, Any]:
    """Generate an original instrumental BGM track using CassetteAI/music-generator."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("bgm_endpoint", "CassetteAI/music-generator")
    pricing = proj.get("pricing_estimates_usd", {})
    per_min = float(pricing.get("cassetteai_bgm_per_min", 0.02))
    jpy_rate = float(pricing.get("jpy_per_usd", 155.0))
    est_usd = round((duration_sec / 60.0) * per_min, 4)

    if not execute:
        return {
            "dry_run": True,
            "endpoint": endpoint,
            "duration_sec": int(duration_sec),
            "estimated_usd": est_usd,
            "estimated_jpy": round(est_usd * jpy_rate, 1),
            "out_path": str(out_path),
        }

    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY is required when execute=True.")

    import fal_client

    result = fal_client.subscribe(
        endpoint,
        arguments={
            "prompt": prompt,
            "duration": int(duration_sec),
        },
        with_logs=False,
    )
    out_url = (result.get("audio_file") or {}).get("url")
    if not out_url:
        raise RuntimeError(f"CassetteAI returned no audio_file URL: {result}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(out_url, str(dst))
    return {
        "dry_run": False,
        "endpoint": endpoint,
        "duration_sec": int(duration_sec),
        "estimated_usd": est_usd,
        "out_path": str(dst),
    }


def generate_bgm_stable_audio(
    prompt: str,
    seconds_total: int,
    out_path: str | Path,
    execute: bool = False,
) -> dict[str, Any]:
    """Generate an original BGM track using fal-ai/stable-audio-25/text-to-audio."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("bgm_fallback_endpoint", "fal-ai/stable-audio-25/text-to-audio")
    pricing = proj.get("pricing_estimates_usd", {})
    unit_usd = float(pricing.get("stable_audio_25_per_track", 0.20))
    jpy_rate = float(pricing.get("jpy_per_usd", 155.0))

    if not execute:
        return {
            "dry_run": True,
            "endpoint": endpoint,
            "seconds_total": int(seconds_total),
            "estimated_usd": unit_usd,
            "estimated_jpy": round(unit_usd * jpy_rate, 1),
            "out_path": str(out_path),
        }

    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY is required when execute=True.")

    import fal_client

    result = fal_client.subscribe(
        endpoint,
        arguments={
            "prompt": prompt,
            "seconds_total": int(seconds_total),
        },
        with_logs=False,
    )
    audio_field = result.get("audio")
    out_url = audio_field.get("url") if isinstance(audio_field, dict) else audio_field
    if not out_url or not isinstance(out_url, str):
        raise RuntimeError(f"Stable Audio 2.5 returned no audio URL: {result}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(out_url, str(dst))
    return {
        "dry_run": False,
        "endpoint": endpoint,
        "seconds_total": int(seconds_total),
        "estimated_usd": unit_usd,
        "out_path": str(dst),
        "seed": result.get("seed"),
    }


def generate_se_elevenlabs(
    text: str,
    duration_seconds: float,
    out_path: str | Path,
    prompt_influence: float = 0.5,
    execute: bool = False,
) -> dict[str, Any]:
    """Generate a sound effect via fal-ai/elevenlabs/sound-effects/v2 (uses 'text', not 'prompt')."""
    proj = load_project_config()
    endpoint = proj.get("models", {}).get("se_endpoint", "fal-ai/elevenlabs/sound-effects/v2")
    pricing = proj.get("pricing_estimates_usd", {})
    per_sec = float(pricing.get("elevenlabs_sfx_per_sec", 0.002))
    jpy_rate = float(pricing.get("jpy_per_usd", 155.0))
    est_usd = round(float(duration_seconds) * per_sec, 4)

    if not execute:
        return {
            "dry_run": True,
            "endpoint": endpoint,
            "duration_seconds": float(duration_seconds),
            "estimated_usd": est_usd,
            "estimated_jpy": round(est_usd * jpy_rate, 1),
            "out_path": str(out_path),
        }

    if not os.environ.get("FAL_KEY"):
        raise RuntimeError("FAL_KEY is required when execute=True.")

    import fal_client

    result = fal_client.subscribe(
        endpoint,
        arguments={
            "text": text,
            "duration_seconds": float(duration_seconds),
            "prompt_influence": float(prompt_influence),
            "output_format": "mp3_44100_192",
            "loop": False,
        },
        with_logs=False,
    )
    out_url = (result.get("audio") or {}).get("url")
    if not out_url:
        raise RuntimeError(f"ElevenLabs SFX returned no audio URL: {result}")

    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(out_url, str(dst))
    return {
        "dry_run": False,
        "endpoint": endpoint,
        "duration_seconds": float(duration_seconds),
        "estimated_usd": est_usd,
        "out_path": str(dst),
    }


def postprocess_bgm_to_mp3(
    src_audio: Path,
    dst_mp3: Path,
    target_lufs: float = -18.0,
) -> Path:
    """Normalize BGM to target LUFS, add gentle fade-in/out, and save 48kHz stereo 256kbps MP3."""
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    dur = _audio_duration_sec(src_audio)
    fade_out_start = max(0.0, dur - 0.4)
    af = (
        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=0.15,"
        f"afade=t=out:st={fade_out_start:.3f}:d=0.4"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-af",
        af,
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "256k",
        str(dst_mp3),
    ]
    subprocess.run(cmd, check=True)
    return dst_mp3


def clean_bgm_crackle_and_balance(
    src_audio: Path,
    dst_mp3: Path,
    target_lufs: float = -18.0,
    trim_end_sec: float | None = None,
    fade_in_sec: float = 0.15,
    fade_out_sec: float = 1.8,
    center_mono: bool = True,
    declick_passes: int = 2,
    declick_window: int = 40,
    declick_overlap: int = 80,
    declick_threshold: float = 1.2,
    declick_burst: int = 3,
    denoise_nr_db: float = 28.0,
    denoise_nf_db: float = -38.0,
    denoise_noise_type: str = "v",
    highshelf_hz: int = 2800,
    highshelf_db: float = -6.0,
    lowpass_hz: int | None = 5000,
) -> Path:
    """Remove vinyl crackle/hiss and lock L/R stereo balance via FFmpeg DSP (0-cost)."""
    dst_mp3.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    if trim_end_sec is not None:
        dur = float(trim_end_sec)
        filters.extend([f"atrim=end={dur:.3f}", "asetpts=PTS-STARTPTS"])
    else:
        dur = _audio_duration_sec(src_audio)

    # Centering first cancels uncorrelated stereo crackle and eliminates L/R autopan wobble.
    if center_mono:
        filters.append("pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1")

    for _ in range(max(0, int(declick_passes))):
        filters.append(
            f"adeclick=w={int(declick_window)}:o={int(declick_overlap)}"
            f":t={float(declick_threshold)}:b={int(declick_burst)}"
        )

    if denoise_nr_db > 0:
        filters.append(
            f"afftdn=nr={float(denoise_nr_db)}:nf={float(denoise_nf_db)}"
            f":nt={denoise_noise_type}:tn=1"
        )

    if highshelf_db != 0:
        filters.append(f"highshelf=f={int(highshelf_hz)}:g={float(highshelf_db)}")
    if lowpass_hz is not None:
        filters.append(f"lowpass=f={int(lowpass_hz)}:p=2")

    filters.append(f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11")
    fade_out_d = min(float(fade_out_sec), dur)
    fade_out_start = max(0.0, dur - fade_out_d)
    if fade_in_sec > 0:
        filters.append(f"afade=t=in:st=0:d={float(fade_in_sec):.3f}")
    if fade_out_d > 0:
        filters.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_out_d:.3f}")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(src_audio),
        "-af",
        ",".join(filters),
        "-ar",
        "48000",
        "-ac",
        "2",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "256k",
        str(dst_mp3),
    ]
    subprocess.run(cmd, check=True)
    return dst_mp3



def postprocess_se_to_wav(
    src_audio: Path,
    dst_wav: Path,
    trim_trailing: bool = False,
    warm_lowpass_hz: int | None = None,
    highshelf_db: float | None = None,
) -> Path:
    """Trim leading silence (and optionally trailing silence / harsh highs), normalize to -14 LUFS, save 48kHz stereo WAV."""
    import tempfile

    from .tts_minimax import trim_silence_pcm_wav

    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    if highshelf_db is not None:
        filters.append(f"highshelf=f=3500:g={highshelf_db}")
    if warm_lowpass_hz is not None:
        filters.append(f"lowpass=f={int(warm_lowpass_hz)}")
    filters.append("loudnorm=I=-14:TP=-1.5:LRA=7")
    af = ",".join(filters)

    with tempfile.TemporaryDirectory(prefix="se_post_") as td:
        trimmed_wav = Path(td) / "trimmed.wav"
        trim_silence_pcm_wav(
            src_audio,
            trimmed_wav,
            threshold_db=-45.0,
            margin_sec=0.01,
            min_duration_sec=0.08,
            trim_leading=True,
            trim_trailing=trim_trailing,
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(trimmed_wav),
            "-af",
            af,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(dst_wav),
        ]
        subprocess.run(cmd, check=True, timeout=60)
    return dst_wav
