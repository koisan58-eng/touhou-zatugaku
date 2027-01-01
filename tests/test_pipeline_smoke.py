from __future__ import annotations

import json
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.config_loader import (
    detect_effective_tier,
    load_cast_configs,
    load_layout_config,
    load_project_config,
)
from src.pipeline import main as cli_main


def _write_synthetic_wav(path: Path, duration_sec: float = 1.1, rate: int = 48000) -> None:
    """Create a 16-bit stereo PCM WAV with voiced middle and silent tail."""
    n_samples = int(round(duration_sec * rate))
    t = np.arange(n_samples, dtype=np.float32) / rate
    # Tone burst for first 70% of clip, silent for final 30%
    env = np.where(t < duration_sec * 0.7, 0.35, 0.0).astype(np.float32)
    sig = (np.sin(2.0 * math.pi * 440.0 * t) * env * 32767.0).astype(np.int16)
    stereo = np.stack([sig, sig], axis=1).reshape(-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(stereo.tobytes())


def _write_dummy_chibi_set(root: Path, char_id: str, color: tuple[int, int, int], with_blink: bool = False) -> None:
    cdir = root / char_id
    cdir.mkdir(parents=True, exist_ok=True)
    exprs = ["neutral", "happy", "surprised", "smug", "troubled", "eating"]
    for expr in exprs:
        for suffix, mouth_open in [("closed", False), ("open", True)]:
            img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            # Body + head silhouette
            draw.ellipse((156, 250, 356, 490), fill=color + (255,), outline=(20, 20, 20, 255), width=6)
            draw.ellipse((136, 60, 376, 280), fill=(255, 224, 200, 255), outline=(20, 20, 20, 255), width=6)
            # Eyes
            draw.ellipse((195, 145, 225, 185), fill=(30, 30, 40, 255))
            draw.ellipse((287, 145, 317, 185), fill=(30, 30, 40, 255))
            # Mouth
            if mouth_open:
                draw.ellipse((240, 205, 272, 235), fill=(210, 60, 70, 255))
            else:
                draw.line((238, 218, 274, 218), fill=(60, 30, 30, 255), width=5)
            img.save(cdir / f"{expr}_{suffix}.png")

    if with_blink:
        img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.ellipse((156, 250, 356, 490), fill=color + (255,), outline=(20, 20, 20, 255), width=6)
        draw.ellipse((136, 60, 376, 280), fill=(255, 224, 200, 255), outline=(20, 20, 20, 255), width=6)
        draw.line((195, 165, 225, 165), fill=(30, 30, 40, 255), width=5)
        draw.line((287, 165, 317, 165), fill=(30, 30, 40, 255), width=5)
        draw.line((238, 218, 274, 218), fill=(60, 30, 30, 255), width=5)
        img.save(cdir / "blink.png")


def _sample_script() -> dict:
    return {
        "episode_id": "01_maillard_reaction",
        "title": "こんがり焼いたものはなぜ美味しいの？",
        "subtitle": "メイラード反応の仕組み＆進化上の理由",
        "provisional_channel": "東方雑学解説",
        "cast": ["marisa", "reimu"],
        "sections": [
            {"section_id": "intro", "title": "身近な疑問・焼き目の香り"},
            {"section_id": "science", "title": "メイラード反応の仕組み"},
            {"section_id": "evolution", "title": "進化上の理由と現代"},
        ],
        "shots": [
            {
                "shot_id": "SHOT_01",
                "section": "intro",
                "title": "こんがり焼けたトースト",
                "subject": "白いパンと焼き目の付いたパンの比較",
                "recommended_orientation": "16:9",
                "shooting_tips": "横向きで焼き色の違いが分かるように撮る",
                "priority": "must",
                "fallback_mode": "ai_illustration",
                "fallback_prompt": "白いパンとこんがり焼けたトーストが並ぶアニメ調イラスト",
            },
            {
                "shot_id": "SHOT_02",
                "section": "science",
                "title": "糖とアミノ酸の反応図解",
                "subject": "加熱で香り分子が生まれる化学反応",
                "recommended_orientation": "16:9",
                "shooting_tips": "真上または正面からシンプルに",
                "priority": "must",
                "fallback_mode": "ai_illustration",
                "fallback_prompt": "糖とアミノ酸が熱で反応して香ばしい香りを生む図解イラスト",
            },
            {
                "shot_id": "SHOT_03",
                "section": "evolution",
                "title": "火の利用と進化の図解",
                "subject": "栄養シグナルと生存コストのトレードオフ",
                "recommended_orientation": "16:9",
                "shooting_tips": "余白を意識して見やすく配置",
                "priority": "nice_to_have",
                "fallback_mode": "map_card",
                "fallback_prompt": "火による調理と人類の進化を整理した図解パネル",
            },
        ],
        "lines": [
            {
                "line_id": "L001",
                "speaker": "marisa",
                "text": "あの香ばしい焼き色、実はただ焦げてるわけじゃないんだ。",
                "expression": "happy",
                "shot_id": "SHOT_01",
                "section": "intro",
                "pause_after_sec": 0.2,
            },
            {
                "line_id": "L002",
                "speaker": "reimu",
                "text": "……ん？ 糖とアミノ酸が反応して香りに変わってるの？",
                "expression": "eating",
                "shot_id": "SHOT_02",
                "section": "science",
                "info_card": {
                    "title": "メイラード反応",
                    "bullets": ["糖とアミノ酸を加熱すると反応", "香気成分と褐色の色素が生成"],
                    "rating": "栄養・安全の合図",
                },
                "se": "pop",
                "pause_after_sec": 0.2,
            },
            {
                "line_id": "L003",
                "speaker": "marisa",
                "text": "火で加熱した食事は消化効率が上がって、生存に有利だったって見方だな。",
                "expression": "smug",
                "shot_id": "SHOT_03",
                "section": "evolution",
                "pause_after_sec": 0.2,
            },
        ],
        "sources": ["日本食品科学工学会解説資料", "進化生物学レビュー"],
        "bgm_credits": ["テスト用専用BGM（権利クリア）"],
        "tags": ["メイラード反応", "食文化"],
    }


def test_offline_end_to_end_pipeline(tmp_path: Path, capsys) -> None:
    # 1. Config loading
    proj = load_project_config()
    layout = load_layout_config()
    cast = load_cast_configs(["marisa", "reimu", "yuyuko", "youmu"])
    assert proj["project"]["id"] == "touhou-zatugaku"
    assert layout["canvas"]["width"] == 1920
    assert layout["canvas"]["height"] == 1080
    assert all(cid in cast for cid in ("marisa", "reimu", "yuyuko", "youmu"))

    # 2. Take -> Matsu tier auto-detection
    assets_root = tmp_path / "assets"
    _write_dummy_chibi_set(assets_root, "marisa", (230, 175, 45), with_blink=False)
    _write_dummy_chibi_set(assets_root, "reimu", (210, 50, 60), with_blink=True)
    assert detect_effective_tier(cast["marisa"], assets_root / "marisa") == "take"
    assert detect_effective_tier(cast["reimu"], assets_root / "reimu") == "matsu"

    # 3. Export shotlist
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(_sample_script(), ensure_ascii=False, indent=2), encoding="utf-8")
    shotlist_md = tmp_path / "02_ロケハン撮影リスト.md"
    assert cli_main(["export-shotlist", "--script", str(script_path), "--out", str(shotlist_md)]) == 0
    md_text = shotlist_md.read_text(encoding="utf-8")
    assert "SHOT_01" in md_text
    assert "横向き 16:9 推奨" in md_text
    assert "fallback" in md_text or "ai_illustration" in md_text

    # 4. Media matching: landscape photo, portrait photo, and missing shot -> fallback_needed
    media_dir = tmp_path / "footage"
    media_dir.mkdir()
    Image.new("RGB", (1920, 1080), (180, 120, 60)).save(media_dir / "SHOT_01_package.png")
    Image.new("RGB", (1080, 1920), (80, 150, 110)).save(media_dir / "SHOT_02_vertical.png")

    media_index_path = tmp_path / "media_index.json"
    assert cli_main([
        "match-media",
        "--script", str(script_path),
        "--media-dir", str(media_dir),
        "--out", str(media_index_path),
    ]) == 0
    idx_data = json.loads(media_index_path.read_text(encoding="utf-8"))
    by_shot = {m["shot_id"]: m for m in idx_data["matches"]}
    assert by_shot["SHOT_01"]["status"] == "matched_photo"
    assert by_shot["SHOT_01"]["orientation"] == "landscape"
    assert by_shot["SHOT_02"]["status"] == "matched_photo"
    assert by_shot["SHOT_02"]["orientation"] == "portrait"
    assert by_shot["SHOT_03"]["status"] == "fallback_needed"

    # 5. Estimate cost in dry-run (0-cost, no network)
    capsys.readouterr()
    assert cli_main([
        "estimate-cost",
        "--script", str(script_path),
        "--media-index", str(media_index_path),
        "--voice-designs", "2",
    ]) == 0
    cost_out = json.loads(capsys.readouterr().out)
    assert cost_out["tts_chars"] > 0
    assert cost_out["voice_designs"] == 2
    assert cost_out["total_usd"] > 0

    # Dry-run build-audio returns dry_run=True without calling fal_client
    capsys.readouterr()
    assert cli_main([
        "build-audio",
        "--script", str(script_path),
        "--out-dir", str(tmp_path / "audio_dry"),
    ]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"] is True

    # 6. Synthetic WAVs + BGM + SE + Render MP4
    audio_dir = tmp_path / "audio"
    _write_synthetic_wav(audio_dir / "L001.wav", duration_sec=1.2)
    _write_synthetic_wav(audio_dir / "L002.wav", duration_sec=1.3)
    _write_synthetic_wav(audio_dir / "L003.wav", duration_sec=1.2)

    bgm_wav = tmp_path / "bgm.wav"
    _write_synthetic_wav(bgm_wav, duration_sec=3.0)
    se_dir = tmp_path / "se"
    _write_synthetic_wav(se_dir / "pop.wav", duration_sec=0.3)

    out_mp4 = tmp_path / "ep01_smoke.mp4"
    assert cli_main([
        "render",
        "--script", str(script_path),
        "--media-index", str(media_index_path),
        "--audio-dir", str(audio_dir),
        "--out", str(out_mp4),
        "--bgm", str(bgm_wav),
        "--se-dir", str(se_dir),
        "--asset-root", str(assets_root),
    ]) == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 10000

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate",
            "-show_entries", "format=duration",
            "-of", "json",
            str(out_mp4),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    v_streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in info["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert v_streams[0]["codec_name"] == "h264"
    assert v_streams[0]["width"] == 1920
    assert v_streams[0]["height"] == 1080
    assert v_streams[0]["r_frame_rate"] in ("30/1", "30")
    assert float(info["format"]["duration"]) > 2.0

    # 7. YouTube kit generation
    yt_dir = tmp_path / "youtube"
    assert cli_main([
        "build-youtube-kit",
        "--script", str(script_path),
        "--audio-dir", str(audio_dir),
        "--out-dir", str(yt_dir),
        "--media-index", str(media_index_path),
        "--asset-root", str(assets_root),
    ]) == 0
    yt_meta = json.loads((yt_dir / "youtube_metadata.json").read_text(encoding="utf-8"))
    assert "▼権利表記・ガイドライン準拠" in yt_meta["description"]
    assert "東方Project" in yt_meta["description"]
    assert "上海アリス幻樂団" in yt_meta["description"]
    assert "医師・薬剤師" in yt_meta["description"]
    assert "00:00" in yt_meta["description"]
    assert yt_meta["disclaimer_included"] is True
    thumb = Image.open(yt_dir / "thumbnail_1280x720.png")
    assert thumb.size == (1280, 720)


def test_phase2b_image_and_audio_helpers(tmp_path: Path) -> None:
    from src.audio_assets import (
        generate_bgm_cassetteai,
        generate_bgm_stable_audio,
        generate_se_elevenlabs,
    )
    from src.image_assets import (
        _detect_image_mime,
        normalize_animation_frames,
        normalize_character_expression_pairs,
    )
    from src.renderer import _load_character_sprites

    # MIME detection from magic bytes
    assert _detect_image_mime(b"\xff\xd8\xff\xe0dummy") == "image/jpeg"
    assert _detect_image_mime(b"\x89PNG\r\n\x1a\ndummy") == "image/png"
    assert _detect_image_mime(b"RIFF\x00\x00\x00\x00WEBPdummy") == "image/webp"

    # Pair-union bbox normalization ensures identical crop/paste alignment
    raw_dir = tmp_path / "raw_cutouts"
    raw_dir.mkdir()
    closed_im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    ImageDraw.Draw(closed_im).rectangle((200, 150, 700, 900), fill=(200, 50, 60, 255))
    closed_p = raw_dir / "happy_closed.png"
    closed_im.save(closed_p)

    # Open frame is wider by 40px on the right; both must share union bbox
    open_im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    ImageDraw.Draw(open_im).rectangle((200, 150, 740, 900), fill=(200, 50, 60, 255))
    open_p = raw_dir / "happy_open.png"
    open_im.save(open_p)

    norm_dir = tmp_path / "norm"
    stats = normalize_character_expression_pairs(
        {"happy_closed": closed_p, "happy_open": open_p},
        norm_dir,
        target_size=2048,
    )
    assert stats["happy_closed"]["union_bbox"] == stats["happy_open"]["union_bbox"]
    assert stats["happy_closed"]["paste_xy"] == stats["happy_open"]["paste_xy"]
    assert stats["happy_closed"]["resized_wh"] == stats["happy_open"]["resized_wh"]
    assert stats["happy_closed"]["corners_alpha_zero"] is True
    assert Image.open(norm_dir / "happy_closed.png").size == (2048, 2048)
    assert Image.open(norm_dir / "happy_open.png").size == (2048, 2048)

    # Multi-frame animation normalization shares union bbox across all 3 frames
    raw_anim_paths = []
    for idx_a, x1 in enumerate((900, 940, 920), start=1):
        im_a = Image.new("RGBA", (1200, 900), (0, 0, 0, 0))
        ImageDraw.Draw(im_a).rectangle((200, 100, x1, 820), fill=(80, 160, 220, 255))
        p_a = raw_dir / f"anim_{idx_a}.png"
        im_a.save(p_a)
        raw_anim_paths.append(p_a)
    out_anim_paths = [tmp_path / "norm_anim" / f"frame_{i:02d}.png" for i in range(1, 4)]
    anim_stats = normalize_animation_frames(
        raw_anim_paths, out_anim_paths, target_width=1600, target_height=1200
    )
    assert len(anim_stats) == 3
    assert anim_stats[0]["union_bbox"] == anim_stats[1]["union_bbox"] == anim_stats[2]["union_bbox"]
    assert anim_stats[0]["paste_xy"] == anim_stats[1]["paste_xy"] == anim_stats[2]["paste_xy"]
    assert all(s["corners_alpha_zero"] for s in anim_stats)
    assert all(Image.open(p).size == (1600, 1200) for p in out_anim_paths)

    # flip_x horizontally mirrors sprites in _load_character_sprites
    flip_root = tmp_path / "flip_assets"
    cdir = flip_root / "reimu"
    cdir.mkdir(parents=True)
    asym = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    ImageDraw.Draw(asym).rectangle((10, 40, 60, 160), fill=(255, 0, 0, 255))
    asym.save(cdir / "neutral_closed.png")
    asym.save(cdir / "neutral_open.png")
    layout = load_layout_config()
    cast_cfg = {
        "reimu": {
            "default_side": "right",
            "art_spec": {"flip_x": True},
            "expressions": {
                "neutral": {"mouth_closed": "neutral_closed.png", "mouth_open": "neutral_open.png"}
            },
        }
    }
    sprites = _load_character_sprites(cast_cfg, layout, asset_root_override=flip_root)
    loaded = np.array(sprites["reimu"]["expressions"]["neutral"]["closed_active"])
    # Original opaque block was on the left side; after flip_x it must sit on the right half
    assert int(np.count_nonzero(loaded[:, : loaded.shape[1] // 2, 3])) == 0
    assert int(np.count_nonzero(loaded[:, loaded.shape[1] // 2 :, 3])) > 0

    # Audio generation dry-run schemas
    c_res = generate_bgm_cassetteai("test instrumental", 60, tmp_path / "bgm1.wav", execute=False)
    assert c_res["dry_run"] is True and c_res["endpoint"] == "CassetteAI/music-generator"
    s_res = generate_bgm_stable_audio("test instrumental", 90, tmp_path / "bgm2.wav", execute=False)
    assert s_res["dry_run"] is True and s_res["endpoint"] == "fal-ai/stable-audio-25/text-to-audio"
    e_res = generate_se_elevenlabs("pop sound", 1.0, tmp_path / "se.mp3", execute=False)
    assert e_res["dry_run"] is True and e_res["endpoint"] == "fal-ai/elevenlabs/sound-effects/v2"


def test_ending_credit_and_music_credits(tmp_path: Path) -> None:
    assets_root = tmp_path / "assets"
    _write_dummy_chibi_set(assets_root, "marisa", (230, 175, 45), with_blink=False)
    _write_dummy_chibi_set(assets_root, "reimu", (210, 50, 60), with_blink=False)

    script_data = _sample_script()
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")

    media_dir = tmp_path / "footage"
    media_dir.mkdir()
    Image.new("RGB", (1920, 1080), (140, 110, 70)).save(media_dir / "SHOT_01.png")
    media_idx = tmp_path / "media_index.json"
    assert cli_main([
        "match-media", "--script", str(script_path), "--media-dir", str(media_dir), "--out", str(media_idx),
    ]) == 0

    audio_dir = tmp_path / "audio"
    for lid in ("L001", "L002", "L003"):
        _write_synthetic_wav(audio_dir / f"{lid}.wav", duration_sec=0.8)
    bgm_wav = tmp_path / "bgm.wav"
    _write_synthetic_wav(bgm_wav, duration_sec=2.0)
    ed_wav = tmp_path / "ending_bgm.wav"
    _write_synthetic_wav(ed_wav, duration_sec=3.0)

    out_no_ed = tmp_path / "no_ed.mp4"
    assert cli_main([
        "render",
        "--script", str(script_path),
        "--media-index", str(media_idx),
        "--audio-dir", str(audio_dir),
        "--out", str(out_no_ed),
        "--bgm", str(bgm_wav),
        "--asset-root", str(assets_root),
    ]) == 0

    out_with_ed = tmp_path / "with_ed.mp4"
    assert cli_main([
        "render",
        "--script", str(script_path),
        "--media-index", str(media_idx),
        "--audio-dir", str(audio_dir),
        "--out", str(out_with_ed),
        "--bgm", str(bgm_wav),
        "--ending-bgm", str(ed_wav),
        "--ending-duration", "2.0",
        "--asset-root", str(assets_root),
    ]) == 0

    def _dur(p: Path) -> float:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True, text=True, check=True,
        )
        return float(res.stdout.strip())

    diff = _dur(out_with_ed) - _dur(out_no_ed)
    assert 1.8 <= diff <= 2.3, f"Expected ~2.0s ending credit extension, got {diff:.2f}s"

    yt_dir = tmp_path / "yt_credits"
    assert cli_main([
        "build-youtube-kit",
        "--script", str(script_path),
        "--audio-dir", str(audio_dir),
        "--out-dir", str(yt_dir),
        "--media-index", str(media_idx),
        "--asset-root", str(assets_root),
    ]) == 0
    yt_meta = json.loads((yt_dir / "youtube_metadata.json").read_text(encoding="utf-8"))
    assert "霧雨魔理沙" in yt_meta["description"]
    assert "博麗霊夢" in yt_meta["description"]
    assert "上海アリス幻樂団" in yt_meta["description"]
    assert "日本食品科学工学会解説資料" in yt_meta["description"]
    assert "テスト用専用BGM" in yt_meta["description"]
    assert yt_meta["disclaimer_included"] is True

    from src.models import EpisodeScript
    from src.renderer import (
        _extract_ending_music_credit,
        _load_character_sprites,
        _render_ending_credit_frame,
    )

    proj = load_project_config()
    layout = load_layout_config()
    ep_script = EpisodeScript.model_validate(script_data)
    cast_cfgs = load_cast_configs(ep_script.cast, asset_root_override=assets_root)
    sprites = _load_character_sprites(cast_cfgs, layout, asset_root_override=assets_root)

    # Minimal End Screen music credit strips URLs cleanly
    ep_script_url = ep_script.model_copy(
        update={"bgm_credits": ["Sample Music Studio「Sunny Day」", "https://example.com/music/sunny"]}
    )
    min_credit = _extract_ending_music_credit(ep_script_url, proj)
    assert "https://" not in min_credit and min_credit.startswith(("音楽：", "BGM："))

    # Synthetic 3-frame tea animation + synthetic chibi prop
    tea_dir = tmp_path / "tea_anim"
    tea_dir.mkdir()
    for idx_t, col in enumerate(((60, 120, 210), (70, 150, 190), (235, 110, 95)), start=1):
        t_im = Image.new("RGBA", (800, 600), (0, 0, 0, 0))
        ImageDraw.Draw(t_im).ellipse((120, 100, 680, 560), fill=col + (255,))
        t_im.save(tea_dir / f"frame_{idx_t:02d}.png")
    prop_p = tmp_path / "prop.png"
    p_im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ImageDraw.Draw(p_im).rectangle((100, 120, 412, 420), fill=(210, 155, 70, 255))
    p_im.save(prop_p)

    # Animated frames at relax (9), sip (40), bliss+hop (62) must all differ & remain bright POP
    end_f1 = _render_ending_credit_frame(
        ep_script, cast_cfgs, sprites, proj, layout,
        tea_anim_dir=tea_dir, ending_prop_path=prop_p, frame_idx=9, fps=30,
    )
    end_f2 = _render_ending_credit_frame(
        ep_script, cast_cfgs, sprites, proj, layout,
        tea_anim_dir=tea_dir, ending_prop_path=prop_p, frame_idx=40, fps=30,
    )
    end_f3 = _render_ending_credit_frame(
        ep_script, cast_cfgs, sprites, proj, layout,
        tea_anim_dir=tea_dir, ending_prop_path=prop_p, frame_idx=62, fps=30,
    )
    assert end_f1.mode == "RGBA" and end_f1.size == (1920, 1080)
    assert not np.array_equal(np.array(end_f1), np.array(end_f2))
    assert not np.array_equal(np.array(end_f2), np.array(end_f3))
    assert not np.array_equal(np.array(end_f1), np.array(end_f3))
    mean_lum = float(np.array(end_f3.convert("L")).mean())
    assert mean_lum > 170.0, f"Expected bright POP end screen (lum > 170), got {mean_lum:.1f}"
    # v5 Plan A checks: bright POP overall, white B4 speech bubble card interior, and continuous motion
    from src.renderer import (
        _apply_rounded_card_wipe,
        _apply_soft_fade_wipe,
        _draw_bell_icon,
        _draw_thumbs_up_icon,
    )

    tu_icon = _draw_thumbs_up_icon(34)
    bl_icon = _draw_bell_icon(34)
    assert tu_icon.mode == "RGBA" and tu_icon.size == (34, 34) and tu_icon.getbbox() is not None
    assert bl_icon.mode == "RGBA" and bl_icon.size == (34, 34) and bl_icon.getbbox() is not None

    wipe_sample = Image.new("RGBA", (320, 240), (180, 140, 100, 255))
    rc_card, rc_shadow = _apply_rounded_card_wipe(wipe_sample)
    assert rc_card.mode == "RGBA" and rc_card.size == (320, 240)
    assert rc_shadow.mode == "RGBA" and rc_shadow.size == (320, 240)
    assert rc_card.getpixel((0, 0))[3] == 0 and rc_card.getpixel((160, 120))[3] == 255
    assert rc_shadow.getpixel((0, 0))[3] == 0

    sf_card = _apply_soft_fade_wipe(wipe_sample)
    assert sf_card.mode == "RGBA" and sf_card.size == (320, 240)
    assert sf_card.getpixel((0, 0))[3] == 0 and sf_card.getpixel((160, 120))[3] == 255

    # Inside upper-left clean white interior of B4 speech bubble (830, 696)-(1840, 876)
    r_px, g_px, b_px, _ = end_f3.getpixel((900, 740))
    assert r_px >= 245 and g_px >= 245 and b_px >= 245, (
        f"Expected white v5 speech bubble interior at (900, 740), got {(r_px, g_px, b_px)}"
    )
    # Gold wave pulse + bouncing badges animate even within the same tea phase
    end_f0 = _render_ending_credit_frame(
        ep_script, cast_cfgs, sprites, proj, layout,
        tea_anim_dir=tea_dir, ending_prop_path=prop_p, frame_idx=0, fps=30,
    )
    assert not np.array_equal(np.array(end_f0), np.array(end_f1))

    # CLI render succeeds with --ending-tea-dir, --ending-prop, and --ending-voice
    ed_voice_wav = tmp_path / "ending_voice.wav"
    _write_synthetic_wav(ed_voice_wav, duration_sec=1.5)
    out_with_anim = tmp_path / "with_ed_anim.mp4"
    assert cli_main([
        "render",
        "--script", str(script_path),
        "--media-index", str(media_idx),
        "--audio-dir", str(audio_dir),
        "--out", str(out_with_anim),
        "--bgm", str(bgm_wav),
        "--ending-bgm", str(ed_wav),
        "--ending-duration", "2.0",
        "--ending-tea-dir", str(tea_dir),
        "--ending-prop", str(prop_p),
        "--ending-voice", str(ed_voice_wav),
        "--asset-root", str(assets_root),
    ]) == 0
    assert out_with_anim.is_file() and out_with_anim.stat().st_size > 10000

    # Graceful fallback when tea dir does not exist
    end_fb = _render_ending_credit_frame(
        ep_script, cast_cfgs, sprites, proj, layout,
        tea_anim_dir=tmp_path / "missing_tea_dir", ending_prop_path=None, frame_idx=0, fps=30,
    )
    assert end_fb.mode == "RGBA" and end_fb.size == (1920, 1080)
    assert float(np.array(end_fb.convert("L")).mean()) > 170.0


def test_clean_bgm_crackle_and_balance(tmp_path: Path) -> None:
    from src.audio_assets import clean_bgm_crackle_and_balance

    rate = 48000
    duration_sec = 3.0
    n_samples = int(rate * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / rate
    tone = 0.25 * np.sin(2.0 * math.pi * 330.0 * t)
    # Alternate +8 dB / -8 dB panning imbalance every 0.5s
    gain_l = np.where((t % 1.0) < 0.5, 1.0, 0.398)
    gain_r = np.where((t % 1.0) < 0.5, 0.398, 1.0)
    left = tone * gain_l
    right = tone * gain_r
    # Inject sparse high-frequency impulse clicks
    left[5000::12000] += 0.5
    right[8000::12000] -= 0.5
    left = np.clip(left, -1.0, 1.0)
    right = np.clip(right, -1.0, 1.0)

    src_wav = tmp_path / "noisy_pan.wav"
    stereo = np.stack([left, right], axis=1).reshape(-1)
    pcm = (stereo * 32767.0).astype(np.int16)
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())

    dst_mp3 = tmp_path / "cleaned.mp3"
    out = clean_bgm_crackle_and_balance(src_wav, dst_mp3, fade_in_sec=0.05, fade_out_sec=0.2)
    assert out == dst_mp3 and dst_mp3.is_file() and dst_mp3.stat().st_size > 1000

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_name,sample_rate,channels",
            "-of", "json", str(dst_mp3),
        ],
        capture_output=True, text=True, check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "mp3"
    assert int(stream["sample_rate"]) == 48000
    assert int(stream["channels"]) == 2

    pcm_raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(dst_mp3),
        "-f", "f32le", "-ac", "2", "-ar", "48000", "-",
    ])
    decoded = np.frombuffer(pcm_raw, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    w25 = rate // 4
    diffs = []
    for i in range(0, len(decoded) - w25 + 1, w25):
        l_rms = float(np.sqrt(np.mean(decoded[i : i + w25, 0] ** 2) + 1e-12))
        r_rms = float(np.sqrt(np.mean(decoded[i : i + w25, 1] ** 2) + 1e-12))
        if max(l_rms, r_rms) > 1e-4:
            diffs.append(abs(20.0 * math.log10(l_rms / r_rms)))
    assert diffs and max(diffs) < 0.05, f"Expected balanced L/R (<0.05 dB), got max {max(diffs):.4f} dB"


def test_gemini38_tts_dry_run_and_offline_dsp(tmp_path: Path, capsys) -> None:
    import parselmouth

    from src.models import EpisodeScript
    from src.renderer import get_audio_duration
    from src.tts_gemini38 import (
        _line_raw_cache_key,
        _resolve_effective_tts_style,
        apply_character_dsp,
        synthesize_script_gemini38,
    )

    # 1. validate outputs all 4 migrated Gemini 3.8 voice IDs
    capsys.readouterr()
    assert cli_main(["validate"]) == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["gemini38_voices"]["marisa"]["voice_id"] == "voice_vx0s6abcorjt"
    assert val_out["gemini38_voices"]["reimu"]["voice_id"] == "voice_ix5o7z77myxj"
    assert val_out["gemini38_voices"]["yuyuko"]["voice_id"] == "voice_adwcn6nfcn6p"
    assert val_out["gemini38_voices"]["youmu"]["voice_id"] == "voice_99t8slxvb3ts"

    # 2. build-audio auto-selects gemini38 and returns dry_run=True
    script_data = _sample_script()
    script_path = tmp_path / "script.json"
    script_path.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")
    capsys.readouterr()
    assert cli_main(["build-audio", "--script", str(script_path), "--out-dir", str(tmp_path / "aud_dry")]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["provider"] == "gemini_3_8_tts"
    assert dry_out["voices"]["marisa"]["voice_id"] == "voice_vx0s6abcorjt"
    assert dry_out["voices"]["reimu"]["voice_id"] == "voice_ix5o7z77myxj"

    # 3. Create synthetic 24kHz mono harmonic voiced tone at 280 Hz (1.0s)
    rate = 24000
    t = np.arange(rate, dtype=np.float64) / rate
    sig = 0.25 * np.sin(2.0 * math.pi * 280.0 * t) + 0.12 * np.sin(2.0 * math.pi * 560.0 * t)
    pcm = (np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
    raw_wav = tmp_path / "synthetic_280hz.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())

    cast = load_cast_configs(["marisa", "reimu", "yuyuko", "youmu"])
    assert cast["reimu"]["voice_gemini38_archived"]["voice_id"] == "voice_czgk4e74js58"
    assert cast["reimu"]["voice_gemini38"]["dsp"]["method"] == "ffmpeg_atempo_only"
    assert cast["reimu"]["voice_gemini38"]["dsp"]["speed"] == 0.95
    # Anti-double-style rules for prompted voices
    assert _resolve_effective_tts_style("dry", cast["reimu"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("relaxed", cast["reimu"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("deadpan", cast["marisa"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("dry", cast["marisa"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("thoughtful", cast["marisa"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("casual", cast["marisa"]["voice_gemini38"]) == "casual"
    assert _resolve_effective_tts_style("polite", cast["youmu"]["voice_gemini38"]) is None
    assert _resolve_effective_tts_style("calm", cast["yuyuko"]["voice_gemini38"]) is None

    reimu_out = tmp_path / "reimu_dsp.wav"
    apply_character_dsp(raw_wav, reimu_out, cast["reimu"]["voice_gemini38"]["dsp"])
    with wave.open(str(reimu_out), "rb") as wf:
        assert wf.getframerate() == 48000 and wf.getnchannels() == 2
    snd_r = parselmouth.Sound(str(reimu_out)).convert_to_mono()
    freqs_r = snd_r.to_pitch(pitch_floor=100.0, pitch_ceiling=600.0).selected_array["frequency"]
    voiced_r = freqs_r[freqs_r > 0.0]
    assert voiced_r.size > 0
    med_r = float(np.median(voiced_r))
    assert 272.0 <= med_r <= 288.0, f"Expected reimu unshifted pitch (~280 Hz), got {med_r:.1f} Hz"
    dur_r = get_audio_duration(reimu_out)
    assert 0.98 <= dur_r <= 1.14, f"Expected reimu 0.95x duration (~1.053s), got {dur_r:.3f}s"

    # Keep explicit regression coverage for praat_change_gender DSP path
    praat_cfg = {
        "method": "praat_change_gender",
        "pitch_floor_hz": 100.0,
        "pitch_ceiling_hz": 600.0,
        "pitch_scale": 1.050,
        "pitch_range_factor": 1.0,
        "formant_shift": 1.0,
        "pre_gain_db": -3.0,
        "speed": 1.0,
        "loudness_lufs": -14.0,
    }
    praat_out = tmp_path / "praat_regression.wav"
    apply_character_dsp(raw_wav, praat_out, praat_cfg)
    snd_p = parselmouth.Sound(str(praat_out)).convert_to_mono()
    freqs_p = snd_p.to_pitch(pitch_floor=100.0, pitch_ceiling=600.0).selected_array["frequency"]
    voiced_p = freqs_p[freqs_p > 0.0]
    assert voiced_p.size > 0
    med_p = float(np.median(voiced_p))
    assert 288.0 <= med_p <= 302.0, f"Expected praat +5% shift (~294 Hz), got {med_p:.1f} Hz"

    marisa_out = tmp_path / "marisa_dsp.wav"
    apply_character_dsp(raw_wav, marisa_out, cast["marisa"]["voice_gemini38"]["dsp"])
    with wave.open(str(marisa_out), "rb") as wf:
        assert wf.getframerate() == 48000 and wf.getnchannels() == 2
    dur_m = get_audio_duration(marisa_out)
    assert 0.98 <= dur_m <= 1.12, f"Expected marisa 0.96x duration (~1.042s), got {dur_m:.3f}s"

    for cid in ("yuyuko", "youmu"):
        native_out = tmp_path / f"{cid}_dsp.wav"
        apply_character_dsp(raw_wav, native_out, cast[cid]["voice_gemini38"]["dsp"])
        with wave.open(str(native_out), "rb") as wf:
            assert wf.getframerate() == 48000 and wf.getnchannels() == 2
        dur_n = get_audio_duration(native_out)
        assert 0.94 <= dur_n <= 1.06, f"Expected {cid} 1.00x duration (~1.0s), got {dur_n:.3f}s"

    # 4. reprocess_dsp_only uses pre-populated _cache_raw with 0 API calls
    mini_data = dict(script_data)
    mini_data["lines"] = [script_data["lines"][0]]
    mini_script = EpisodeScript.model_validate(mini_data)
    model_name = load_project_config()["models"]["gemini_tts_model"]
    line0 = mini_script.lines[0]
    eff_style0 = _resolve_effective_tts_style(line0.tts_style, cast[line0.speaker]["voice_gemini38"])
    key0 = _line_raw_cache_key(
        model_name,
        cast[line0.speaker]["voice_gemini38"]["voice_id"],
        (line0.tts_text or line0.text).strip(),
        eff_style0,
    )
    out_reproc = tmp_path / "reproc_audio"
    cache_dir = out_reproc / "_cache_raw"
    cache_dir.mkdir(parents=True)
    (cache_dir / f"{key0}.wav").write_bytes(raw_wav.read_bytes())

    res_reproc = synthesize_script_gemini38(mini_script, out_reproc, reprocess_dsp_only=True)
    assert res_reproc["dry_run"] is False
    assert res_reproc["cache_hits"] == 1
    assert res_reproc["api_calls"] == 0
    assert (out_reproc / "L001.wav").is_file()


def test_thumbnail_template_presets_and_modes(tmp_path: Path) -> None:
    from src.models import EpisodeScript, ThumbnailSpec
    from src.youtube_kit import build_mobile_preview_sheet, generate_thumbnail_template

    assets_root = tmp_path / "assets"
    _write_dummy_chibi_set(assets_root, "marisa", (240, 190, 60))
    _write_dummy_chibi_set(assets_root, "reimu", (215, 55, 65))

    # Synthetic landscape photo & transparent inset PNG
    photo_p = tmp_path / "bg_photo.png"
    photo = Image.new("RGB", (1376, 768), (185, 130, 82))
    pd = ImageDraw.Draw(photo)
    pd.ellipse((700, 180, 1260, 680), fill=(215, 165, 95))
    photo.save(photo_p)

    inset_p = tmp_path / "inset_prop.png"
    inset = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    ImageDraw.Draw(inset).rounded_rectangle((30, 60, 270, 260), radius=24, fill=(230, 75, 55, 255))
    inset.save(inset_p)

    script_data = _sample_script()
    ep_script = EpisodeScript.model_validate(script_data)

    # 1. Default preset (basic_split) -> bright left panel
    out_basic = tmp_path / "thumb_basic.png"
    generate_thumbnail_template(
        ep_script,
        out_basic,
        asset_root_override=assets_root,
        overrides={
            "bg_image": str(photo_p),
            "tag": "コーヒー雑学",
            "headline_top": "実は全国[[1]]位!?",
            "headline_main": "焙煎の秘密とは",
            "subcopy": "プロも驚きの違い…！",
            "inset_image": str(inset_p),
        },
    )
    im_basic = Image.open(out_basic)
    assert im_basic.mode == "RGB" and im_basic.size == (1280, 720)
    left_basic_luma = float(np.array(im_basic.crop((40, 110, 240, 140)).convert("L")).mean())

    # 2. sizzle_full preset -> dark warm scrim on left
    out_sizzle = tmp_path / "thumb_sizzle.png"
    generate_thumbnail_template(
        ep_script,
        out_sizzle,
        asset_root_override=assets_root,
        overrides={
            "preset": "sizzle_full",
            "bg_image": str(photo_p),
            "tag": "飲み比べ検証",
            "headline_top": "ガチ[[5種]]飲み比べ!",
            "headline_main": "どの焙煎が最強?",
            "subcopy": "浅煎り〜深煎りまで本音判定！",
        },
    )
    im_sizzle = Image.open(out_sizzle)
    assert im_sizzle.mode == "RGB" and im_sizzle.size == (1280, 720)
    left_sizzle_luma = float(np.array(im_sizzle.crop((40, 110, 240, 140)).convert("L")).mean())
    assert left_basic_luma > left_sizzle_luma + 60.0, (
        f"Expected basic_split left panel ({left_basic_luma:.1f}) brighter than sizzle_full ({left_sizzle_luma:.1f})"
    )

    # 3. ThumbnailSpec attached to EpisodeScript + single_left / none + long headline auto-fit
    for mode in ("dual", "single_left", "none"):
        sp = ThumbnailSpec(
            preset="basic_split",
            bg_image=str(photo_p),
            headline_top="とっても長い見出しテスト1234567890",
            headline_main="文字数が多くても絶対にはみ出さない検証タイトル",
            subcopy="長めのサブコピーでも自動縮小して綺麗に収まります",
            character_mode=mode,
        )
        ep_with_spec = ep_script.model_copy(update={"thumbnail": sp})
        out_mode = tmp_path / f"thumb_mode_{mode}.png"
        generate_thumbnail_template(ep_with_spec, out_mode, asset_root_override=assets_root)
        im_mode = Image.open(out_mode)
        assert im_mode.size == (1280, 720)

    # 4. CLI build-thumbnail
    script_path = tmp_path / "script_thumb.json"
    script_path.write_text(json.dumps(script_data, ensure_ascii=False, indent=2), encoding="utf-8")
    out_cli = tmp_path / "thumb_cli.png"
    assert cli_main([
        "build-thumbnail",
        "--script", str(script_path),
        "--out", str(out_cli),
        "--asset-root", str(assets_root),
        "--preset", "sizzle_full",
        "--bg-image", str(photo_p),
        "--inset-image", str(inset_p),
        "--watermark-image", str(inset_p),
        "--tag", "徹底検証",
        "--headline-top", "実は[[1]]位!?",
        "--headline-main", "焙煎の秘密",
        "--subcopy", "わかりやすく徹底解説！",
        "--char-mode", "dual",
        "--left-expr", "happy",
        "--right-expr", "eating",
        "--show-watermark",
    ]) == 0
    assert out_cli.is_file() and Image.open(out_cli).size == (1280, 720)

    # 5. Mobile feed preview sheet
    sheet_path = tmp_path / "mobile_sheet.png"
    build_mobile_preview_sheet(
        [
            ("EP01 basic_split", out_basic, "06:15"),
            ("EP01 sizzle_full", out_sizzle, "07:32"),
        ],
        sheet_path,
    )
    assert sheet_path.is_file()
    sheet_im = Image.open(sheet_path)
    assert sheet_im.width > 640 and sheet_im.height > 200


def test_category_a_improvements(tmp_path: Path, monkeypatch) -> None:
    import sys
    import types as pytypes

    from src.audio_assets import postprocess_se_to_wav
    from src.models import DialogueLine, EpisodeScript, InfoCard, MediaIndex, MediaMatch
    from src.renderer import (
        GYOTO_KINSOKU,
        _compute_shot_run_spans,
        _compute_speaker_bounce_px,
        _draw_info_card,
        _render_ui_overlay,
        _resolve_character_expression,
        _text_pixel_width,
        _wrap_japanese_text,
        _wrap_text_to_pixel_width,
        load_font,
    )
    from src.tts_gemini38 import _parse_retry_delay_sec, synthesize_script_gemini38
    from src.tts_minimax import normalize_wav_file
    from src.youtube_kit import build_youtube_kit

    # A-1: retryDelay parser + pacing & 429 retry (mocked Gemini client, zero network)
    assert _parse_retry_delay_sec("retryDelay': '12s'") == 17.0
    assert _parse_retry_delay_sec("Please retry in 3.5s.") == 8.5

    sleep_calls: list[float] = []
    monkeypatch.setattr("src.tts_gemini38.time.sleep", lambda s: sleep_calls.append(float(s)))
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-test-key")

    call_log = {"n": 0}
    rate = 24000
    t = np.arange(int(rate * 0.35), dtype=np.float64) / rate
    pcm_bytes = (np.sin(2.0 * math.pi * 300.0 * t) * 0.25 * 32767.0).astype(np.int16).tobytes()

    class _FakeInlineData:
        data = pcm_bytes
        mime_type = "audio/L16;rate=24000"

    class _FakePart:
        def __init__(self, *args, **kwargs):
            self.inline_data = _FakeInlineData()

    class _FakeContent:
        def __init__(self, *args, **kwargs):
            self.parts = [_FakePart()]

    class _FakeCand:
        content = _FakeContent()

    class _FakeResp:
        candidates = [_FakeCand()]

    class _FakeModels:
        def generate_content(self, **kwargs):
            call_log["n"] += 1
            if call_log["n"] == 2:
                raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay': '10s'")
            return _FakeResp()

    class _FakeClient:
        def __init__(self, **kwargs):
            self.models = _FakeModels()

    fake_types = pytypes.SimpleNamespace(
        HttpOptions=lambda **kw: kw,
        SpeechMetadata=lambda **kw: kw,
        Part=lambda **kw: kw,
        Content=lambda **kw: kw,
        GenerateContentConfig=lambda **kw: kw,
        SpeechConfig=lambda **kw: kw,
        VoiceConfig=lambda **kw: kw,
    )
    fake_genai = pytypes.SimpleNamespace(Client=_FakeClient, types=fake_types)
    fake_google = pytypes.SimpleNamespace(genai=fake_genai)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    mini_s = EpisodeScript.model_validate({**_sample_script(), "lines": _sample_script()["lines"][:2]})
    res_tts = synthesize_script_gemini38(
        mini_s,
        tmp_path / "mock_tts",
        execute=True,
        min_request_interval_sec=5.0,
        max_429_retries=2,
    )
    assert res_tts["api_calls"] == 2
    assert call_log["n"] == 3
    assert any(abs(s - 15.0) < 0.01 for s in sleep_calls), f"Expected 15s 429 backoff in {sleep_calls}"

    # Verify long retryDelay (> max_retry_wait_sec) aborts immediately without sleeping
    long_sleep_calls: list[float] = []
    monkeypatch.setattr("src.tts_gemini38.time.sleep", lambda sec: long_sleep_calls.append(float(sec)))

    class _LongWaitModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED retryDelay': '59187s'")

    class _LongWaitClient:
        def __init__(self, **kwargs):
            self.models = _LongWaitModels()

    monkeypatch.setattr(fake_genai, "Client", _LongWaitClient)
    try:
        synthesize_script_gemini38(
            mini_s,
            tmp_path / "mock_tts_long",
            execute=True,
            min_request_interval_sec=5.0,
            max_429_retries=2,
            max_retry_wait_sec=120.0,
        )
        raise AssertionError("Expected RuntimeError for retryDelay exceeding max_retry_wait_sec")
    except RuntimeError as exc:
        assert "59187s" in str(exc)
    assert long_sleep_calls == [], f"Should not sleep on long retryDelay, got {long_sleep_calls}"

    # A-2: Deadlock-free silence trim + loudnorm + micro-fades on a 9s clip & SE postprocess
    long_wav = tmp_path / "long_9s.wav"
    _write_synthetic_wav(long_wav, duration_sec=9.0, rate=24000)
    norm_out = tmp_path / "long_9s_norm.wav"
    normalize_wav_file(long_wav, norm_out, target_lufs=-14.0)
    assert norm_out.is_file() and norm_out.stat().st_size > 10000
    with wave.open(str(norm_out), "rb") as wf:
        ch_n = wf.getnchannels()
        samp_n = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, ch_n)
    assert int(np.max(np.abs(samp_n[0]))) < 100
    assert int(np.max(np.abs(samp_n[-1]))) < 100
    se_out = tmp_path / "se_trim.wav"
    postprocess_se_to_wav(long_wav, se_out, trim_trailing=True, warm_lowpass_hz=6800, highshelf_db=-6.0)
    assert se_out.is_file() and se_out.stat().st_size > 10000

    # A-3: InfoCard wrapping keeps all lines inside card_w - pad * 2
    layout = load_layout_config()
    ic_cfg = layout["info_card"]
    max_inner = int(ic_cfg["width"]) - int(ic_cfg["padding"]) * 2
    im_tmp = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    dr_tmp = ImageDraw.Draw(im_tmp)
    b_font = load_font(int(ic_cfg["body_font_size"]))
    bullet_w = _text_pixel_width(dr_tmp, "・", b_font)
    long_card = InfoCard(
        title="行き先注意！焙煎所の2拠点",
        bullets=[
            "北エリア｜ロースタリー工場＝見学ラインOK",
            "南エリア｜直売カフェ＆展示室＝見学ラインなし",
            "シングルオリジン＝単一農園の豆を厳選管理",
        ],
    )
    for row in long_card.bullets:
        wlines = _wrap_text_to_pixel_width(dr_tmp, row, b_font, max_inner - bullet_w)
        assert all(_text_pixel_width(dr_tmp, wl, b_font) <= max_inner - bullet_w for wl in wlines)
    _draw_info_card(dr_tmp, long_card, layout)
    assert im_tmp.getbbox() is not None

    # A-4: Japanese kinsoku wrapping avoids mid-word breaks & gyoto violations
    sample_wrap_texts = {
        "W1": "入り口には記念撮影にぴったりなフォトスポットもあって、初めての人でも楽しめるんだよ。",
        "W2": "焙煎した豆を一粒ずつ丁寧にハンドピックして品質を守っているんだって。",
        "W3": "浅煎りはフルーティーな酸味が際立ち、深煎りは香ばしいコクが引き立つのが大きな特徴なんだよ。",
    }
    w1_lines = _wrap_japanese_text(sample_wrap_texts["W1"], max_chars=24, max_lines=3)
    assert any("フォトスポット" in ln for ln in w1_lines), f"Katakana word split: {w1_lines}"
    w2_lines = _wrap_japanese_text(sample_wrap_texts["W2"], max_chars=24, max_lines=3)
    assert any("一粒ずつ" in ln for ln in w2_lines), f"Split 一粒ずつ: {w2_lines}"
    w3_lines = _wrap_japanese_text(sample_wrap_texts["W3"], max_chars=24, max_lines=3)
    assert len(w3_lines[-1]) > 4, f"Lonely orphan tail in W3: {w3_lines}"
    for key, txt in sample_wrap_texts.items():
        wrapped = _wrap_japanese_text(txt, max_chars=24, max_lines=3)
        for seg in wrapped[1:]:
            assert seg[0] not in GYOTO_KINSOKU, f"Gyoto kinsoku violation in {key}: {wrapped}"

    # A-6 + thumbnail_overrides integration
    ep_script_a = EpisodeScript.model_validate(
        {
            **_sample_script(),
            "bgm_credits": [
                "Sample Audio Lab「Bright Morning」",
                "https://example.com/audio/bright_morning",
            ],
        }
    )
    assets_root = tmp_path / "assets_a"
    _write_dummy_chibi_set(assets_root, "marisa", (230, 175, 45))
    _write_dummy_chibi_set(assets_root, "reimu", (210, 50, 60))
    p10 = tmp_path / "SHOT_01.png"
    Image.new("RGB", (1280, 720), (200, 120, 40)).save(p10)
    midx = MediaIndex(
        episode_id="01_maillard_reaction",
        media_dir=str(tmp_path),
        matches=[MediaMatch(shot_id="SHOT_01", status="matched_photo", local_path=str(p10))],
    )
    aud_dir = tmp_path / "aud_a"
    for ln in ep_script_a.lines:
        _write_synthetic_wav(aud_dir / f"{ln.line_id}.wav", duration_sec=0.5)
    yt_out = build_youtube_kit(
        ep_script_a,
        audio_dir=aud_dir,
        out_dir=tmp_path / "yt_a",
        media_index=midx,
        asset_root_override=assets_root,
        thumbnail_overrides={"preset": "basic_split", "bg_image": str(p10)},
    )
    assert len(yt_out["title_patterns"]) == 3
    assert "・https://" not in yt_out["description"]
    assert "  https://example.com/audio/bright_morning" in yt_out["description"]
    assert "メイラード反応" in yt_out["tags"]
    assert "食文化" in yt_out["tags"]
    assert Image.open(yt_out["thumbnail_path"]).size == (1280, 720)

    # A-7: Independent listener expression + smooth slow speaking bounce + continuous shot spans + centered badge
    dl_default = DialogueLine(line_id="X1", speaker="reimu", text="hi", expression="happy", shot_id="SHOT_01")
    assert _resolve_character_expression("reimu", dl_default) == "happy"
    assert _resolve_character_expression("marisa", dl_default) == "neutral"
    dl_custom = DialogueLine(line_id="X2", speaker="reimu", text="hi", expression="surprised", listener_expression="smug", shot_id="SHOT_01")
    assert _resolve_character_expression("marisa", dl_custom) == "smug"
    dl_map = DialogueLine(line_id="X3", speaker="reimu", text="hi", expression="happy", cast_expressions={"marisa": "troubled"}, shot_id="SHOT_01")
    assert _resolve_character_expression("marisa", dl_map) == "troubled"

    b_vals = [_compute_speaker_bounce_px(f, speech_frames=60, fps=30, bounce_px=10, bounce_hz=0.75) for f in range(60)]
    assert b_vals[0] == 0 and max(b_vals) == 10 and b_vals[-1] == 0
    assert _compute_speaker_bounce_px(60, speech_frames=60, fps=30, bounce_px=10, bounce_hz=0.75) == 0
    assert max(abs(b_vals[i + 1] - b_vals[i]) for i in range(len(b_vals) - 1)) <= 2

    plans_dummy = [
        {"line": DialogueLine(line_id="S1", speaker="marisa", text="a", shot_id="SHOT_01"), "start_frame": 0, "n_frames": 100},
        {"line": DialogueLine(line_id="S2", speaker="reimu", text="b", shot_id="SHOT_01"), "start_frame": 100, "n_frames": 150},
        {"line": DialogueLine(line_id="S3", speaker="marisa", text="c", shot_id="SHOT_02"), "start_frame": 250, "n_frames": 80},
    ]
    assert _compute_shot_run_spans(plans_dummy) == [(0, 250), (0, 250), (250, 80)]

    # Plan B + enlarged speaker_side badge cleanly above subtitle panel
    sub_c = layout["subtitle"]
    assert sub_c.get("badge_align") == "speaker_side"
    assert int(sub_c["badge_height"]) == 72
    assert int(sub_c["badge_font_size"]) == 44
    assert int(sub_c["badge_y"]) + int(sub_c["badge_height"]) <= int(sub_c["panel_y"])

    cast_cfgs_a = load_cast_configs(ep_script_a.cast, asset_root_override=assets_root)
    px0, py0, pw, ph = int(sub_c["panel_x"]), int(sub_c["panel_y"]), int(sub_c["panel_width"]), int(sub_c["panel_height"])
    by_mid = int(sub_c["badge_y"]) + int(sub_c["badge_height"]) // 2

    # marisa (left speaker) -> badge on left side only
    dl_left = DialogueLine(line_id="XM", speaker="marisa", text="一行テスト", expression="happy", shot_id="SHOT_01")
    ov_m = _render_ui_overlay(ep_script_a, dl_left, "テスト章", cast_cfgs_a, layout)
    assert ov_m.getpixel((px0 + 60, by_mid))[3] == 255
    assert ov_m.getpixel((px0 + pw - 60, by_mid))[3] == 0

    # reimu (right speaker) -> badge on right side only
    ov_r = _render_ui_overlay(ep_script_a, dl_default, "テスト章", cast_cfgs_a, layout)
    assert ov_r.getpixel((px0 + pw - 60, by_mid))[3] == 255
    assert ov_r.getpixel((px0 + 60, by_mid))[3] == 0

    # Optical vertical centering check inside panel for 1-line, 2-line, and 3-line subtitles
    bg_rgb = np.array(sub_c["panel_bg_rgba"][:3], dtype=np.int16)
    test_lines = [
        ("1L", "短い1行セリフだよ！"),
        ("2L", "実は焙煎所とカフェは別エリア。見学ラインがあるのは北エリアだけだ！"),
        ("3L", sample_wrap_texts["W1"]),
    ]
    for tag, txt in test_lines:
        ov_t = _render_ui_overlay(
            ep_script_a,
            DialogueLine(line_id=tag, speaker="reimu", text=txt, expression="happy", shot_id="SHOT_01"),
            "テスト章",
            cast_cfgs_a,
            layout,
        )
        panel_arr = np.array(ov_t.crop((px0 + 12, py0 + 8, px0 + pw - 12, py0 + ph - 8)).convert("RGB"), dtype=np.int16)
        ink_mask = np.max(np.abs(panel_arr - bg_rgb), axis=2) > 25
        ys = np.where(np.any(ink_mask, axis=1))[0]
        assert ys.size > 0, f"No subtitle ink detected for {tag}"
        top_margin = int(ys[0]) + 8
        bot_margin = (ph - 8) - (int(ys[-1]) + 1)
        assert abs(top_margin - bot_margin) <= 4, (
            f"Subtitle vertical centering off for {tag}: top={top_margin}px vs bottom={bot_margin}px"
        )


def test_category_b_audio_limiter_and_ending_balance(tmp_path: Path) -> None:
    import re

    from src.models import EpisodeScript, MediaIndex, MediaMatch
    from src.renderer import (
        _build_ending_audio_wav,
        _finalize_ending_audio_wav,
        render_episode,
    )

    def _write_tone_wav(path: Path, duration_sec: float, amp: float, freq: float = 440.0, rate: int = 48000) -> None:
        n_samples = int(round(duration_sec * rate))
        t = np.arange(n_samples, dtype=np.float32) / rate
        env = np.where(t < duration_sec * 0.85, amp, 0.0).astype(np.float32)
        sig = (np.sin(2.0 * math.pi * freq * t) * env * 32767.0).astype(np.int16)
        stereo = np.stack([sig, sig], axis=1).reshape(-1)
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(stereo.tobytes())

    def _measure_lufs(path: Path, ss: float | None = None, t: float | None = None) -> dict[str, float]:
        cmd = ["ffmpeg", "-hide_banner", "-nostats"]
        if ss is not None:
            cmd += ["-ss", f"{ss:.3f}"]
        if t is not None:
            cmd += ["-t", f"{t:.3f}"]
        cmd += ["-i", str(path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m = re.search(r"\{[^{}]*input_i[^{}]*\}", res.stderr, re.S)
        assert m is not None, f"Could not parse loudnorm JSON from: {res.stderr}"
        data = json.loads(m.group(0))
        return {"i": float(data["input_i"]), "tp": float(data["input_tp"])}

    # 1. Verify _finalize_ending_audio_wav applies ~-1.0 dB gain match and clamps peaks <= -1.4 dBTP
    ed_vo = tmp_path / "ending_voice.wav"
    ed_bgm = tmp_path / "ending_bgm.wav"
    _write_tone_wav(ed_vo, duration_sec=2.6, amp=0.28, freq=330.0)
    _write_tone_wav(ed_bgm, duration_sec=3.0, amp=0.50, freq=220.0)
    raw_end = tmp_path / "end_raw.wav"
    fin_end = tmp_path / "end_fin.wav"
    voice_mixed = _build_ending_audio_wav(raw_end, ed_bgm, 3.0, ending_voice_path=ed_vo, bgm_volume_with_voice=0.085)
    assert voice_mixed is True
    _finalize_ending_audio_wav(
        raw_end, fin_end, 3.0, voice_mixed=True, voice_mix_gain_db=-1.0, limiter_limit=0.82
    )
    raw_m = _measure_lufs(raw_end)
    fin_m = _measure_lufs(fin_end)
    assert 0.7 <= (raw_m["i"] - fin_m["i"]) <= 1.3, f"Expected ~1.0 LU attenuation: raw={raw_m}, fin={fin_m}"
    assert fin_m["tp"] <= -1.4, f"Expected ending TP <= -1.4 dBTP, got {fin_m}"

    # 2. Verify render_episode limits overlapping voice + BGM + loud SE and matches ending loudness
    assets_root = tmp_path / "assets_b"
    _write_dummy_chibi_set(assets_root, "marisa", (230, 175, 45))
    _write_dummy_chibi_set(assets_root, "reimu", (210, 50, 60))

    audio_dir = tmp_path / "audio_b"
    _write_tone_wav(audio_dir / "L001.wav", duration_sec=1.5, amp=0.28, freq=440.0)
    _write_tone_wav(audio_dir / "L002.wav", duration_sec=1.5, amp=0.28, freq=523.25)
    _write_tone_wav(audio_dir / "L003.wav", duration_sec=1.5, amp=0.28, freq=392.0)

    bgm_wav = tmp_path / "bgm_b.wav"
    _write_tone_wav(bgm_wav, duration_sec=4.0, amp=0.50, freq=196.0)
    se_dir = tmp_path / "se_b"
    _write_tone_wav(se_dir / "pop.wav", duration_sec=0.4, amp=0.95, freq=880.0)

    ed_vo_match = tmp_path / "ending_voice_match.wav"
    _write_tone_wav(ed_vo_match, duration_sec=2.6, amp=0.28, freq=330.0)

    script_obj = EpisodeScript.model_validate(_sample_script())
    media_idx = MediaIndex(
        episode_id="01_maillard_reaction",
        media_dir=str(tmp_path),
        matches=[MediaMatch(shot_id="SHOT_01", status="fallback_needed")],
    )
    out_mp4 = tmp_path / "ep_b_check.mp4"
    res = render_episode(
        script_obj,
        media_idx,
        audio_dir=audio_dir,
        out_mp4=out_mp4,
        bgm_path=bgm_wav,
        se_dir=se_dir,
        asset_root_override=assets_root,
        ending_bgm_path=ed_bgm,
        ending_duration_sec=3.0,
        ending_voice_path=ed_vo_match,
    )
    assert out_mp4.is_file() and res["ending_credit_included"] is True
    main_dur = float(res["duration_sec"]) - 3.0

    full_m = _measure_lufs(out_mp4)
    main_m = _measure_lufs(out_mp4, ss=0.0, t=main_dur)
    end_m = _measure_lufs(out_mp4, ss=main_dur + 0.05, t=None)

    assert full_m["tp"] <= -1.0, f"Expected full TP <= -1.0 dBTP, got {full_m}"
    assert main_m["tp"] <= -1.0, f"Expected main TP <= -1.0 dBTP, got {main_m}"
    assert end_m["tp"] <= -1.0, f"Expected ending TP <= -1.0 dBTP, got {end_m}"
    assert abs(main_m["i"] - end_m["i"]) <= 1.5, (
        f"Expected Main/End loudness match <= 1.5 LU, got main={main_m} vs end={end_m}"
    )


def test_category_c_placeholder_and_map_cards() -> None:
    from src.models import MapPoint, MediaMatch, ShotSpec
    from src.renderer import _prepare_shot_backdrop, _sanitize_placeholder_text

    assert "でも可" not in _sanitize_placeholder_text("北エリアと南エリアの位置・違い（駐車場看板等でも可）")
    assert "余白" not in _sanitize_placeholder_text("まとめショット（左に少し余白があるとサムネにも使いやすいです）")

    layout = load_layout_config()
    map_shot = ShotSpec(
        shot_id="SHOT_MAP",
        section="intro",
        title="2拠点マップ図解",
        subject="北エリアと南エリア",
        fallback_mode="map_card",
        card_title="ロースタリー2拠点マップ",
        card_subtitle="同じ市内でも別エリア！見学ラインは北拠点だけ",
        map_note="2拠点は約15km（車で20〜25分）",
        map_points=[
            MapPoint(
                label="① 北エリア",
                title="ロースタリー工場",
                detail="焙煎見学ラインあり・個人見学自由",
                nx=0.422,
                ny=0.517,
                accent_rgb=[245, 185, 66],
            ),
            MapPoint(
                label="② 南エリア",
                title="展示＆直売カフェ",
                detail="本社併設の展示＆直売店（見学ラインなし）",
                nx=0.466,
                ny=0.600,
                accent_rgb=[72, 186, 232],
            ),
        ],
    )
    info_shot = ShotSpec(
        shot_id="SHOT_INFO",
        section="outro",
        title="次回予告",
        subject="次回予告カット",
        fallback_mode="info_card",
        card_title="次回！定番ブレンド 5種ガチ飲み比べ",
        card_subtitle="浅煎りから深煎りまで本音検証！",
        card_bullets=[
            "① ライトロースト",
            "② シナモンロースト",
            "③ ミディアムロースト",
            "④ シティロースト",
            "⑤ フレンチロースト",
            "★ おすすめ抽出レシピも紹介！",
        ],
    )
    for spec in (map_shot, info_shot):
        m = MediaMatch(shot_id=spec.shot_id, status="fallback_needed", fallback_mode=spec.fallback_mode)
        img = _prepare_shot_backdrop(m, spec.title, spec.subject, layout, fallback_dir=None, shot_spec=spec)
        assert img.mode == "RGB" and img.size == (1920, 1080)
        ic_zone = np.array(img.crop((1116, 40, 1880, 365)).convert("L"))
        assert int(ic_zone.max()) < 90, f"Bright element leaked into InfoCard zone for {spec.shot_id}: max={int(ic_zone.max())}"

    # Minimal shots without explicit card fields still keep top-right InfoCard zone unobstructed
    minimal_map = ShotSpec(shot_id="SHOT_M2", section="intro", title="位置関係", subject="2拠点の距離", fallback_mode="map_card")
    minimal_info = ShotSpec(shot_id="SHOT_I2", section="outro", title="まとめ", subject="要点整理", fallback_mode="info_card")
    for s in (minimal_map, minimal_info):
        m = MediaMatch(shot_id=s.shot_id, status="fallback_needed", fallback_mode=s.fallback_mode)
        img = _prepare_shot_backdrop(m, s.title, s.subject, layout, fallback_dir=None, shot_spec=s)
        assert img.mode == "RGB" and img.size == (1920, 1080)
        ic_zone = np.array(img.crop((1116, 40, 1880, 365)).convert("L"))
        assert int(ic_zone.max()) < 90, f"Bright element leaked into InfoCard zone for {s.shot_id}: max={int(ic_zone.max())}"

    # Legacy shot_spec=None fallback still renders cleanly
    legacy = _prepare_shot_backdrop(None, "テスト見出し", "テスト内容（撮影メモ）", layout, fallback_dir=None)
    assert legacy.mode == "RGB" and legacy.size == (1920, 1080)


def test_align_cutout_to_reference(tmp_path: Path) -> None:
    from src.image_assets import align_cutout_to_reference

    ref_im = Image.new("RGBA", (2048, 2048), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ref_im)
    rd.ellipse((620, 180, 1420, 980), fill=(255, 224, 200, 255))
    rd.polygon([(700, 950), (1340, 950), (1480, 1880), (560, 1880)], fill=(200, 45, 55, 255))
    ref_p = tmp_path / "ref_neutral_closed.png"
    ref_im.save(ref_p)

    # Create a shifted & slightly scaled version representing a raw cutout from a generator
    src_canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    resized_src = ref_im.crop(ref_im.getbbox()).resize((440, 810), Image.Resampling.LANCZOS)
    src_canvas.paste(resized_src, (260, 90))
    # Add tiny low-alpha noise in a corner to verify alpha cleaning
    src_arr = np.array(src_canvas, dtype=np.uint8)
    src_arr[0, 0, 3] = 15
    src_p = tmp_path / "raw_blink.png"
    Image.fromarray(src_arr, mode="RGBA").save(src_p)

    dst_p = tmp_path / "aligned_blink.png"
    res = align_cutout_to_reference(src_p, ref_p, dst_p, target_size=2048, alpha_threshold=30)
    assert res["size"] == [2048, 2048]
    assert res["mode"] == "RGBA"
    assert res["corners_alpha_zero"] is True
    assert res["alpha_iou"] >= 0.98, f"Expected alpha_iou >= 0.98, got {res['alpha_iou']}"
    assert dst_p.is_file() and Image.open(dst_p).size == (2048, 2048)


def test_opening_sequence_preview_and_post_hook_insertion(tmp_path: Path) -> None:
    import re

    from src.models import EpisodeScript, MediaIndex, MediaMatch
    from src.config_loader import load_layout_config, load_project_config
    from src.renderer import _render_opening_overlay_layers, render_episode, render_opening_preview_mp4

    def _measure_lufs(path: Path) -> dict[str, float]:
        cmd = [
            "ffmpeg", "-hide_banner", "-nostats",
            "-i", str(path),
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json",
            "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        m = re.search(r"\{[^{}]*input_i[^{}]*\}", res.stderr, re.S)
        assert m is not None, f"Could not parse loudnorm JSON from: {res.stderr}"
        data = json.loads(m.group(0))
        return {"i": float(data["input_i"]), "tp": float(data["input_tp"])}

    # Synthetic 1.6s 640x360@30fps silent base MP4
    op_video = tmp_path / "op_base_silent.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=skyblue:s=640x360:r=30:d=1.6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an",
            str(op_video),
        ],
        check=True,
    )
    op_bgm_a = tmp_path / "op_bgm_a.wav"
    op_bgm_b = tmp_path / "op_bgm_b.wav"
    op_se = tmp_path / "op_se.wav"
    _write_synthetic_wav(op_bgm_a, duration_sec=2.0)
    _write_synthetic_wav(op_bgm_b, duration_sec=2.5)
    _write_synthetic_wav(op_se, duration_sec=0.4)

    script_obj = EpisodeScript.model_validate(_sample_script())
    script_obj.op_badge_subtitle = "焙煎の裏側を徹底解説"

    # 0. Overlay layers keep top title and bottom-left badge cleanly separated for delayed fade-in
    top_ov, badge_ov = _render_opening_overlay_layers(script_obj, load_project_config(), load_layout_config())
    assert top_ov.size == (1920, 1080) and top_ov.mode == "RGBA"
    assert badge_ov.size == (1920, 1080) and badge_ov.mode == "RGBA"
    assert int(np.array(top_ov.getchannel("A"))[880:, :780].max()) == 0
    assert int(np.array(badge_ov.getchannel("A"))[:240, :].max()) == 0

    # 1. Standalone OP preview MP4 (BGM A)
    preview_a = tmp_path / "op_preview_a.mp4"
    res_a = render_opening_preview_mp4(
        script_obj,
        out_mp4=preview_a,
        op_video_path=op_video,
        op_bgm_path=op_bgm_a,
        op_se_path=op_se,
        op_duration_sec=1.5,
    )
    assert preview_a.is_file()
    assert res_a["width"] == 1920 and res_a["height"] == 1080 and res_a["fps"] == 30
    assert abs(float(res_a["opening_duration_sec"]) - 1.5) <= 0.05
    m_op = _measure_lufs(preview_a)
    assert m_op["tp"] <= -1.0, f"Expected OP preview TP <= -1.0 dBTP, got {m_op}"

    # 2. Swapping BGM & start offset works cleanly without touching silent base video
    preview_b = tmp_path / "op_preview_b.mp4"
    res_b = render_opening_preview_mp4(
        script_obj,
        out_mp4=preview_b,
        op_video_path=op_video,
        op_bgm_path=op_bgm_b,
        op_bgm_start_sec=0.5,
        op_se_path=op_se,
        op_duration_sec=1.5,
    )
    assert preview_b.is_file() and res_b["op_bgm_start_sec"] == 0.5

    # 3. Post-hook OP insertion inside render_episode
    assets_root = tmp_path / "assets_op_ep"
    _write_dummy_chibi_set(assets_root, "marisa", (230, 175, 45))
    _write_dummy_chibi_set(assets_root, "reimu", (210, 50, 60))
    audio_dir = tmp_path / "audio_op_ep"
    for lid in ("L001", "L002", "L003"):
        _write_synthetic_wav(audio_dir / f"{lid}.wav", duration_sec=0.8)
    main_bgm = tmp_path / "main_bgm.wav"
    _write_synthetic_wav(main_bgm, duration_sec=2.0)

    media_idx = MediaIndex(
        episode_id="01_maillard_reaction",
        media_dir=str(tmp_path),
        matches=[MediaMatch(shot_id="SHOT_01", status="fallback_needed")],
    )
    out_no_op = tmp_path / "ep_no_op.mp4"
    res_no_op = render_episode(
        script_obj,
        media_idx,
        audio_dir=audio_dir,
        out_mp4=out_no_op,
        bgm_path=main_bgm,
        asset_root_override=assets_root,
        enable_opening=False,
    )
    assert res_no_op["opening_included"] is False

    out_with_op = tmp_path / "ep_with_op.mp4"
    res_with_op = render_episode(
        script_obj,
        media_idx,
        audio_dir=audio_dir,
        out_mp4=out_with_op,
        bgm_path=main_bgm,
        asset_root_override=assets_root,
        opening_video_path=op_video,
        opening_bgm_path=op_bgm_a,
        opening_se_path=op_se,
        opening_duration_sec=1.5,
        opening_after_line_id="L002",
        enable_opening=True,
    )
    assert out_with_op.is_file()
    assert res_with_op["opening_included"] is True
    assert res_with_op["opening_after_line_id"] == "L002"
    assert abs((float(res_with_op["duration_sec"]) - float(res_no_op["duration_sec"])) - 1.5) <= 0.1
    m_ep = _measure_lufs(out_with_op)
    assert m_ep["tp"] <= -1.0, f"Expected full episode TP <= -1.0 dBTP, got {m_ep}"

