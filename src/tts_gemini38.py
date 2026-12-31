from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .config_loader import load_cast_configs, load_project_config
from .models import EpisodeScript
from .tts_minimax import normalize_wav_file


def _pcm_or_wav_to_wav(raw_bytes: bytes, mime_type: str, dst_wav: Path) -> None:
    """Write RIFF WAV bytes directly, or wrap raw 16-bit mono PCM bytes with a WAV header."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    if raw_bytes[:4] == b"RIFF":
        dst_wav.write_bytes(raw_bytes)
        return
    m = re.search(r"rate=(\d+)", mime_type or "")
    sample_rate = int(m.group(1)) if m else 24000
    with wave.open(str(dst_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_bytes)


def _resolve_effective_tts_style(tts_style: str | None, voice_cfg: dict[str, Any]) -> str | None:
    """Resolve effective Gemini SpeechMetadata style, preventing double-acting on prompted voices."""
    if not tts_style or not str(tts_style).strip():
        return None
    if voice_cfg.get("send_tts_style", True) is False:
        return None
    style = str(tts_style).strip()
    blocked = {
        str(s).strip().lower()
        for s in (voice_cfg.get("blocked_tts_styles") or [])
        if str(s).strip()
    }
    if style.lower() in blocked:
        return None
    return style


def _build_cleanup_filters(dsp_cfg: dict[str, Any]) -> list[str]:
    """Build optional pre-tempo cleanup filters (highpass, afftdn, highshelf)."""
    filters: list[str] = []
    if dsp_cfg.get("highpass_hz"):
        filters.append(f"highpass=f={float(dsp_cfg['highpass_hz']):g}")
    if dsp_cfg.get("denoise_afftdn") and str(dsp_cfg["denoise_afftdn"]).strip():
        filters.append(f"afftdn={str(dsp_cfg['denoise_afftdn']).strip()}")
    if dsp_cfg.get("highshelf_hz") and dsp_cfg.get("highshelf_db") is not None:
        w = float(dsp_cfg.get("highshelf_width", 0.7))
        filters.append(
            f"highshelf=f={float(dsp_cfg['highshelf_hz']):g}:g={float(dsp_cfg['highshelf_db']):g}:w={w:g}"
        )
    return filters


def _line_raw_cache_key(model_name: str, voice_id: str, spoken_text: str, tts_style: str | None) -> str:
    payload = json.dumps(
        {
            "model": model_name,
            "voice_id": voice_id,
            "text": spoken_text,
            "style": tts_style or "",
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _run_ffmpeg_filters(src_wav: Path, dst_wav: Path, filters: list[str]) -> None:
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src_wav)]
    if filters:
        cmd.extend(["-af", ",".join(filters)])
    cmd.extend(["-c:a", "pcm_s16le", str(dst_wav)])
    subprocess.run(cmd, check=True)


def _build_atempo_chain(speed: float) -> list[str]:
    """Split speed factors outside [0.5, 2.0] into valid chained ffmpeg atempo filters."""
    if abs(speed - 1.0) <= 1e-4:
        return []
    filters: list[str] = []
    rem = float(speed)
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    filters.append(f"atempo={rem:.6f}")
    return filters


def apply_character_dsp(raw_wav: Path, dst_wav: Path, dsp_cfg: dict[str, Any]) -> None:
    """Apply locked per-character DSP (Praat TD-PSOLA or FFmpeg atempo) and normalize loudness."""
    method = str(dsp_cfg.get("method", "ffmpeg_atempo_only"))
    pre_gain_db = float(dsp_cfg.get("pre_gain_db", 0.0))
    speed = float(dsp_cfg.get("speed", 1.0))
    loudness_lufs = float(dsp_cfg.get("loudness_lufs", -14.0))
    cleanup_filters = _build_cleanup_filters(dsp_cfg)

    with tempfile.TemporaryDirectory(prefix="gemini38_dsp_") as tmpdir:
        tmp_p = Path(tmpdir)
        src_for_norm = raw_wav

        if method == "praat_change_gender":
            import parselmouth

            praat_input = raw_wav
            if cleanup_filters:
                cleaned_wav = tmp_p / "cleaned_in.wav"
                _run_ffmpeg_filters(raw_wav, cleaned_wav, cleanup_filters)
                praat_input = cleaned_wav

            snd = parselmouth.Sound(str(praat_input))
            if abs(pre_gain_db) > 1e-4:
                gain = 10.0 ** (pre_gain_db / 20.0)
                snd.values = snd.values * gain

            pitch_floor = float(dsp_cfg.get("pitch_floor_hz", 100.0))
            pitch_ceiling = float(dsp_cfg.get("pitch_ceiling_hz", 600.0))
            formant_shift = float(dsp_cfg.get("formant_shift", 1.0))
            pitch_range_factor = float(dsp_cfg.get("pitch_range_factor", 1.0))

            pitch_obj = snd.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
            freqs = pitch_obj.selected_array["frequency"]
            voiced = freqs[freqs > 0.0]
            med_f0 = float(np.median(voiced)) if voiced.size > 0 else 0.0

            if dsp_cfg.get("pitch_scale") is not None and med_f0 > 0.0:
                new_pitch_median = med_f0 * float(dsp_cfg["pitch_scale"])
            elif dsp_cfg.get("target_pitch_hz") is not None:
                new_pitch_median = float(dsp_cfg["target_pitch_hz"])
            else:
                new_pitch_median = 0.0

            needs_shift = (
                new_pitch_median > 0.0
                or abs(formant_shift - 1.0) > 1e-4
                or abs(pitch_range_factor - 1.0) > 1e-4
            )
            if needs_shift:
                shifted = parselmouth.praat.call(
                    snd,
                    "Change gender",
                    pitch_floor,
                    pitch_ceiling,
                    formant_shift,
                    float(new_pitch_median),
                    pitch_range_factor,
                    1.0,
                )
            else:
                shifted = snd

            praat_wav = tmp_p / "praat_out.wav"
            shifted.save(str(praat_wav), "WAV")
            src_for_norm = praat_wav

            atempo_filters = _build_atempo_chain(speed)
            if atempo_filters:
                sped_wav = tmp_p / "praat_speed.wav"
                _run_ffmpeg_filters(praat_wav, sped_wav, atempo_filters)
                src_for_norm = sped_wav
        else:
            filters: list[str] = list(cleanup_filters)
            if abs(pre_gain_db) > 1e-4:
                filters.append(f"volume={pre_gain_db:.3f}dB")
            filters.extend(_build_atempo_chain(speed))
            if filters:
                fx_wav = tmp_p / "ffmpeg_fx.wav"
                _run_ffmpeg_filters(raw_wav, fx_wav, filters)
                src_for_norm = fx_wav

        normalize_wav_file(src_for_norm, dst_wav, target_lufs=loudness_lufs)


def estimate_gemini38_cost(script: EpisodeScript) -> dict[str, Any]:
    proj = load_project_config()
    pricing = proj.get("pricing_estimates_usd", {})
    total_chars = sum(len((line.tts_text or line.text).strip()) for line in script.lines)
    rate_per_1k = float(pricing.get("gemini38_tts_per_1k_chars", 0.048))
    jpy_per_usd = float(pricing.get("jpy_per_usd", 155.0))
    est_usd = round((total_chars / 1000.0) * rate_per_1k, 4)
    return {
        "total_chars": total_chars,
        "rate_per_1k_chars_usd": rate_per_1k,
        "estimated_usd": est_usd,
        "estimated_jpy": round(est_usd * jpy_per_usd, 1),
    }


def _parse_retry_delay_sec(err_msg: str, default_sec: float = 65.0) -> float:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([\d.]+)s", err_msg) or re.search(
        r"retry in\s+([\d.]+)s", err_msg, re.IGNORECASE
    )
    if m:
        return max(1.0, float(m.group(1)) + 5.0)
    return default_sec


def synthesize_script_gemini38(
    script: EpisodeScript,
    out_dir: str | Path,
    execute: bool = False,
    characters_dir: str | Path | None = None,
    reprocess_dsp_only: bool = False,
    min_request_interval_sec: float = 6.8,
    max_429_retries: int = 2,
    max_retry_wait_sec: float = 120.0,
) -> dict[str, Any]:
    """Synthesize dialogue WAVs via Gemini 3.8 Flash TTS with raw WAV cache, rate pacing, and per-character DSP."""
    proj = load_project_config()
    model_name = proj.get("models", {}).get("gemini_tts_model", "gemini-3.8-flash-tts")
    cast_cfgs = load_cast_configs(script.cast, characters_dir=characters_dir)
    cost = estimate_gemini38_cost(script)

    voices_summary: dict[str, dict[str, Any]] = {}
    for line in script.lines:
        char_cfg = cast_cfgs.get(line.speaker)
        if not char_cfg:
            raise ValueError(f"Speaker '{line.speaker}' is not in script.cast: {script.cast}")
        vcfg = char_cfg.get("voice_gemini38") or {}
        vid = vcfg.get("voice_id")
        if not vid:
            raise RuntimeError(
                f"Character '{line.speaker}' has no voice_gemini38.voice_id configured."
            )
        if line.speaker not in voices_summary:
            dsp = vcfg.get("dsp") or {}
            voices_summary[line.speaker] = {
                "voice_id": str(vid),
                "display_name": vcfg.get("display_name"),
                "dsp_method": dsp.get("method", "ffmpeg_atempo_only"),
                "speed": float(dsp.get("speed", 1.0)),
            }

    out_path = Path(out_dir)
    raw_cache_dir = out_path / "_cache_raw"

    if not execute and not reprocess_dsp_only:
        return {
            "dry_run": True,
            "provider": "gemini_3_8_tts",
            "model": model_name,
            "line_count": len(script.lines),
            "total_chars": cost["total_chars"],
            "estimated_usd": cost["estimated_usd"],
            "estimated_jpy": cost["estimated_jpy"],
            "voices": voices_summary,
            "out_dir": str(out_path),
        }

    out_path.mkdir(parents=True, exist_ok=True)
    raw_cache_dir.mkdir(parents=True, exist_ok=True)

    client = None
    types_mod = None
    if not reprocess_dsp_only:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY environment variable is required for Gemini 3.8 Flash TTS "
                "(do not use GEMINI_API_KEY Bearer proxy key for google-genai)."
            )
        from google import genai
        from google.genai import types as types_mod  # type: ignore[no-redef]

        client = genai.Client(
            api_key=api_key,
            http_options=types_mod.HttpOptions(api_version="v1beta"),
        )

    generated: list[str] = []
    cache_hits = 0
    last_api_start = 0.0

    for line in script.lines:
        char_cfg = cast_cfgs[line.speaker]
        vcfg = char_cfg["voice_gemini38"]
        voice_id = str(vcfg["voice_id"])
        dsp_cfg = vcfg.get("dsp") or {}
        spoken_text = (line.tts_text or line.text).strip()
        effective_style = _resolve_effective_tts_style(line.tts_style, vcfg)
        key = _line_raw_cache_key(model_name, voice_id, spoken_text, effective_style)
        raw_wav = raw_cache_dir / f"{key}.wav"
        target_wav = out_path / f"{line.line_id}.wav"

        if raw_wav.is_file():
            cache_hits += 1
        elif reprocess_dsp_only:
            raise FileNotFoundError(
                f"Raw cached WAV missing for line '{line.line_id}' ({raw_wav}). "
                "Cannot run --reprocess-dsp-only without cached raw audio."
            )
        else:
            assert client is not None and types_mod is not None
            speech_meta = (
                types_mod.SpeechMetadata(style=effective_style) if effective_style else None
            )
            part = types_mod.Part(text=spoken_text, speech_metadata=speech_meta)

            resp = None
            for attempt in range(max_429_retries + 1):
                if min_request_interval_sec > 0.0 and last_api_start > 0.0:
                    elapsed = time.monotonic() - last_api_start
                    if elapsed < min_request_interval_sec:
                        time.sleep(min_request_interval_sec - elapsed)
                last_api_start = time.monotonic()
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=[types_mod.Content(role="user", parts=[part])],
                        config=types_mod.GenerateContentConfig(
                            response_modalities=["AUDIO"],
                            speech_config=types_mod.SpeechConfig(
                                voice_config=types_mod.VoiceConfig(voice=voice_id),
                                language_code="ja-JP",
                            ),
                        ),
                    )
                    break
                except Exception as exc:
                    err_msg = str(exc)
                    is_rate_limit = "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg
                    if is_rate_limit and attempt < max_429_retries:
                        wait_sec = _parse_retry_delay_sec(err_msg)
                        if wait_sec > max_retry_wait_sec:
                            raise
                        time.sleep(wait_sec)
                        continue
                    raise

            assert resp is not None
            audio_written = False
            for res_part in resp.candidates[0].content.parts:
                if res_part.inline_data is not None and res_part.inline_data.data:
                    _pcm_or_wav_to_wav(
                        res_part.inline_data.data,
                        res_part.inline_data.mime_type or "audio/L16;rate=24000",
                        raw_wav,
                    )
                    audio_written = True
                    break
            if not audio_written:
                raise RuntimeError(f"Gemini 3.8 TTS returned no audio for line '{line.line_id}'.")

        apply_character_dsp(raw_wav, target_wav, dsp_cfg)
        generated.append(str(target_wav))

    return {
        "dry_run": False,
        "provider": "gemini_3_8_tts",
        "model": model_name,
        "line_count": len(script.lines),
        "cache_hits": cache_hits,
        "api_calls": len(script.lines) - cache_hits,
        "reprocess_dsp_only": reprocess_dsp_only,
        "generated_files": generated,
        "out_dir": str(out_path),
    }
