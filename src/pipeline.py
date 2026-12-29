from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config_loader import load_cast_configs, load_layout_config, load_project_config
from .image_assets import generate_image_gemini, remove_background_birefnet
from .media_matcher import match_media_files
from .models import EpisodeScript, MediaIndex
from .renderer import render_episode, render_opening_preview_mp4
from .shotlist_export import export_shotlist_from_file
from .tts_gemini38 import synthesize_script_gemini38
from .tts_minimax import design_voice, estimate_cost, synthesize_script
from .youtube_kit import build_youtube_kit, generate_thumbnail_template


def _load_script(path: str | Path) -> EpisodeScript:
    return EpisodeScript.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def _load_media_index(path: str | Path) -> MediaIndex:
    return MediaIndex.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touhou-zatugaku")
    sub = parser.add_subparsers(dest="command", required=True)

    p_shot = sub.add_parser("export-shotlist", help="Export mobile-friendly 02_ロケハン撮影リスト.md from script.json")
    p_shot.add_argument("--script", required=True)
    p_shot.add_argument("--out", required=True)
    p_shot.add_argument("--footage-folder-name", default=None)
    p_shot.add_argument("--footage-folder-id", default=None)

    p_match = sub.add_parser("match-media", help="Match user footage in media-dir against script shots")
    p_match.add_argument("--script", required=True)
    p_match.add_argument("--media-dir", required=True)
    p_match.add_argument("--out", required=True)
    p_match.add_argument("--use-vision", action="store_true")
    p_match.add_argument("--execute", action="store_true")

    p_cost = sub.add_parser("estimate-cost", help="Estimate API costs (0-cost offline dry-run)")
    p_cost.add_argument("--script", required=True)
    p_cost.add_argument("--media-index", default=None)
    p_cost.add_argument("--voice-designs", type=int, default=0)
    p_cost.add_argument("--vision-files", type=int, default=0)

    p_vd = sub.add_parser("voice-design", help="Create custom MiniMax voice_id (dry-run unless --execute)")
    p_vd.add_argument("--char-id", required=True)
    p_vd.add_argument("--out-preview", required=True)
    p_vd.add_argument("--execute", action="store_true")

    p_audio = sub.add_parser("build-audio", help="Synthesize dialogue WAVs (dry-run unless --execute)")
    p_audio.add_argument("--script", required=True)
    p_audio.add_argument("--out-dir", required=True)
    p_audio.add_argument("--provider", choices=["auto", "gemini38", "minimax"], default="auto")
    p_audio.add_argument("--reprocess-dsp-only", action="store_true")
    p_audio.add_argument("--execute", action="store_true")

    p_img = sub.add_parser("gen-image", help="Generate fallback/character image (dry-run unless --execute)")
    p_img.add_argument("--prompt", required=True)
    p_img.add_argument("--out", required=True)
    p_img.add_argument("--aspect-ratio", default="16:9")
    p_img.add_argument("--remove-bg", action="store_true")
    p_img.add_argument("--execute", action="store_true")

    p_render = sub.add_parser("render", help="Render 1920x1080 / 30fps MP4")
    p_render.add_argument("--script", required=True)
    p_render.add_argument("--media-index", required=True)
    p_render.add_argument("--audio-dir", required=True)
    p_render.add_argument("--out", required=True)
    p_render.add_argument("--bgm", default=None)
    p_render.add_argument("--se-dir", default=None)
    p_render.add_argument("--fallback-dir", default=None)
    p_render.add_argument("--asset-root", default=None)
    p_render.add_argument("--ending-bgm", default=None)
    p_render.add_argument("--ending-duration", type=float, default=13.0)
    p_render.add_argument("--ending-bgm-start", type=float, default=0.0)
    p_render.add_argument("--ending-tea-dir", default=None)
    p_render.add_argument("--ending-prop", default=None)
    p_render.add_argument("--ending-voice", default=None)
    p_render.add_argument("--op-video", default=None)
    p_render.add_argument("--op-bgm", default=None)
    p_render.add_argument("--op-bgm-start", type=float, default=None)
    p_render.add_argument("--op-se", default=None)
    p_render.add_argument("--op-duration", type=float, default=None)
    p_render.add_argument("--op-after-line", default=None)
    p_render.add_argument("--op-badge-subtitle", default=None)
    p_render.add_argument("--no-op", action="store_true")

    p_op = sub.add_parser("render-op-preview", help="Render standalone 1920x1080/30fps OP mini-anime preview MP4")
    p_op.add_argument("--script", required=True)
    p_op.add_argument("--out", required=True)
    p_op.add_argument("--op-video", default=None)
    p_op.add_argument("--op-bgm", default=None)
    p_op.add_argument("--op-bgm-start", type=float, default=None)
    p_op.add_argument("--op-se", default=None)
    p_op.add_argument("--op-duration", type=float, default=None)
    p_op.add_argument("--op-badge-subtitle", default=None)
    p_op.add_argument("--asset-root", default=None)

    p_yt = sub.add_parser("build-youtube-kit", help="Generate YouTube metadata, chapters, and thumbnail")
    p_yt.add_argument("--script", required=True)
    p_yt.add_argument("--audio-dir", required=True)
    p_yt.add_argument("--out-dir", required=True)
    p_yt.add_argument("--media-index", default=None)
    p_yt.add_argument("--asset-root", default=None)
    p_yt.add_argument("--thumb-preset", default=None)
    p_yt.add_argument("--thumb-bg-image", default=None)
    p_yt.add_argument("--thumb-inset-image", default=None)

    p_th = sub.add_parser("build-thumbnail", help="Generate 1280x720 YouTube thumbnail PNG without audio")
    p_th.add_argument("--script", required=True)
    p_th.add_argument("--out", required=True)
    p_th.add_argument("--media-index", default=None)
    p_th.add_argument("--asset-root", default=None)
    p_th.add_argument("--preset", default=None)
    p_th.add_argument("--tag", default=None)
    p_th.add_argument("--headline-top", default=None)
    p_th.add_argument("--headline-main", default=None)
    p_th.add_argument("--subcopy", default=None)
    p_th.add_argument("--bg-image", default=None)
    p_th.add_argument("--bg-shot-id", default=None)
    p_th.add_argument("--inset-image", default=None)
    p_th.add_argument("--watermark-image", default=None)
    p_th.add_argument("--char-mode", choices=["dual", "single_left", "single_right", "none"], default=None)
    p_th.add_argument("--left-expr", default=None)
    p_th.add_argument("--right-expr", default=None)
    p_th.add_argument("--no-watermark", action="store_true")
    p_th.add_argument("--show-watermark", action="store_true")

    p_val = sub.add_parser("validate", help="Validate project, layout, and character configs offline")
    p_val.add_argument("--cast", nargs="+", default=["marisa", "reimu", "yuyuko", "youmu"])

    args = parser.parse_args(argv)

    if args.command == "export-shotlist":
        out = export_shotlist_from_file(
            args.script,
            args.out,
            footage_folder_name=args.footage_folder_name,
            footage_folder_id=args.footage_folder_id,
        )
        print(json.dumps({"shotlist_path": str(out)}, ensure_ascii=False))
        return 0

    if args.command == "match-media":
        script = _load_script(args.script)
        idx = match_media_files(
            script,
            args.media_dir,
            use_vision=args.use_vision,
            execute=args.execute,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(idx.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(idx.model_dump_json(indent=2))
        return 0

    if args.command == "estimate-cost":
        script = _load_script(args.script)
        idx = _load_media_index(args.media_index) if args.media_index else None
        cost = estimate_cost(
            script,
            media_index=idx,
            voice_designs=args.voice_designs,
            vision_files=args.vision_files,
        )
        print(cost.model_dump_json(indent=2))
        return 0

    if args.command == "voice-design":
        cast_cfg = load_cast_configs([args.char_id])[args.char_id]
        v = cast_cfg["voice"]
        res = design_voice(
            char_id=args.char_id,
            prompt=v["design_prompt"],
            sample_text=v["sample_text"],
            out_preview_wav=args.out_preview,
            execute=args.execute,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "build-audio":
        script = _load_script(args.script)
        provider = args.provider
        if provider == "auto":
            cast_cfgs = load_cast_configs(script.cast)
            all_have_g38 = bool(script.cast) and all(
                bool((cast_cfgs.get(cid, {}).get("voice_gemini38") or {}).get("voice_id"))
                for cid in script.cast
            )
            provider = "gemini38" if all_have_g38 else "minimax"
        if provider == "gemini38":
            res = synthesize_script_gemini38(
                script,
                args.out_dir,
                execute=args.execute,
                reprocess_dsp_only=args.reprocess_dsp_only,
            )
        else:
            res = synthesize_script(script, args.out_dir, execute=args.execute)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "gen-image":
        if args.remove_bg:
            raw_out = Path(args.out).with_suffix(".raw.png")
            r1 = generate_image_gemini(args.prompt, raw_out, aspect_ratio=args.aspect_ratio, execute=args.execute)
            r2 = remove_background_birefnet(raw_out, args.out, execute=args.execute)
            print(json.dumps({"generate": r1, "cutout": r2}, ensure_ascii=False, indent=2))
        else:
            r1 = generate_image_gemini(args.prompt, args.out, aspect_ratio=args.aspect_ratio, execute=args.execute)
            print(json.dumps(r1, ensure_ascii=False, indent=2))
        return 0

    if args.command == "render":
        script = _load_script(args.script)
        idx = _load_media_index(args.media_index)
        res = render_episode(
            script,
            idx,
            audio_dir=args.audio_dir,
            out_mp4=args.out,
            bgm_path=args.bgm,
            se_dir=args.se_dir,
            fallback_dir=args.fallback_dir,
            asset_root_override=args.asset_root,
            ending_bgm_path=args.ending_bgm,
            ending_duration_sec=args.ending_duration,
            ending_bgm_start_sec=args.ending_bgm_start,
            ending_tea_dir=args.ending_tea_dir,
            ending_prop_path=args.ending_prop,
            ending_voice_path=args.ending_voice,
            opening_video_path=args.op_video,
            opening_bgm_path=args.op_bgm,
            opening_bgm_start_sec=args.op_bgm_start,
            opening_se_path=args.op_se,
            opening_duration_sec=args.op_duration,
            opening_after_line_id=args.op_after_line,
            opening_badge_subtitle=args.op_badge_subtitle,
            enable_opening=not args.no_op,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "render-op-preview":
        script = _load_script(args.script)
        res = render_opening_preview_mp4(
            script,
            out_mp4=args.out,
            op_video_path=args.op_video,
            op_bgm_path=args.op_bgm,
            op_bgm_start_sec=args.op_bgm_start,
            op_se_path=args.op_se,
            op_duration_sec=args.op_duration,
            op_badge_subtitle=args.op_badge_subtitle,
            asset_root_override=args.asset_root,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "build-youtube-kit":
        script = _load_script(args.script)
        idx = _load_media_index(args.media_index) if args.media_index else None
        thumb_ov = {
            k: v
            for k, v in {
                "preset": args.thumb_preset,
                "bg_image": args.thumb_bg_image,
                "inset_image": args.thumb_inset_image,
            }.items()
            if v is not None
        }
        res = build_youtube_kit(
            script,
            audio_dir=args.audio_dir,
            out_dir=args.out_dir,
            media_index=idx,
            asset_root_override=args.asset_root,
            thumbnail_overrides=thumb_ov or None,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "build-thumbnail":
        script = _load_script(args.script)
        idx = _load_media_index(args.media_index) if args.media_index else None
        show_wm = True if args.show_watermark else (False if args.no_watermark else None)
        thumb_ov: dict[str, object] = {
            k: v
            for k, v in {
                "preset": args.preset,
                "tag": args.tag,
                "headline_top": args.headline_top,
                "headline_main": args.headline_main,
                "subcopy": args.subcopy,
                "bg_image": args.bg_image,
                "bg_shot_id": args.bg_shot_id,
                "inset_image": args.inset_image,
                "watermark_image": args.watermark_image,
                "character_mode": args.char_mode,
                "show_watermark": show_wm,
            }.items()
            if v is not None
        }
        if args.left_expr is not None:
            thumb_ov["left_character"] = {"expression": args.left_expr}
        if args.right_expr is not None:
            thumb_ov["right_character"] = {"expression": args.right_expr}
        out_p = generate_thumbnail_template(
            script,
            out_png=args.out,
            media_index=idx,
            asset_root_override=args.asset_root,
            overrides=thumb_ov or None,
        )
        print(json.dumps({"thumbnail_path": str(out_p.resolve())}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "validate":
        proj = load_project_config()
        layout = load_layout_config()
        cast = load_cast_configs(args.cast)
        print(
            json.dumps(
                {
                    "project_id": proj["project"]["id"],
                    "canvas": f"{layout['canvas']['width']}x{layout['canvas']['height']}@{layout['canvas']['fps']}",
                    "cast_tiers": {k: v["effective_tier"] for k, v in cast.items()},
                    "gemini38_voices": {
                        k: {
                            "voice_id": (v.get("voice_gemini38") or {}).get("voice_id"),
                            "dsp_method": ((v.get("voice_gemini38") or {}).get("dsp") or {}).get("method"),
                            "speed": ((v.get("voice_gemini38") or {}).get("dsp") or {}).get("speed"),
                        }
                        for k, v in cast.items()
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
