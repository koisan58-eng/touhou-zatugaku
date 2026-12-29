from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .config_loader import load_project_config
from .models import EpisodeScript


def build_shotlist_markdown(
    script: EpisodeScript,
    footage_folder_name: Optional[str] = None,
    footage_folder_id: Optional[str] = None,
) -> str:
    proj = load_project_config()
    drive_cfg = proj.get("drive", {})
    root_name = str(drive_cfg.get("project_root_name") or "動画生成/新チャンネル").rstrip("/")
    folder_name = footage_folder_name or f"{root_name}/撮影素材/{script.episode_id}"
    folder_id = footage_folder_id or drive_cfg.get("folders", {}).get("footage_root_id", "")

    # Count dialogue lines referencing each shot_id so user knows weight in video
    usage_counts: dict[str, int] = {}
    for line in script.lines:
        usage_counts[line.shot_id] = usage_counts.get(line.shot_id, 0) + 1

    must_shots = [s for s in script.shots if s.priority == "must"]
    optional_shots = [s for s in script.shots if s.priority != "must"]

    lines: list[str] = [
        f"# ロケハン撮影リスト：{script.title}（`{script.episode_id}`）",
        "",
        f"- **仮チャンネル**：{script.provisional_channel}",
        f"- **出演キャラ**：{', '.join(script.cast)}",
        f"- **Drive アップロード先**：`{folder_name}`" + (f"（Folder ID: `{folder_id}`）" if folder_id else ""),
        "",
        "## スマホ撮影＆アップロードのコツ（読むだけでOK）",
        "1. **向き**：原則 **横向き（16:9）** で撮影してください（縦写真でもぼかし背景で自動合成できますが、横向きが最も綺麗です）。",
        "2. **ファイル名の付け方（どちらか楽な方でOK）**：",
        "   - **おすすめ（確実・0円）**：ファイル先頭に `SHOT_01_` のようにショットIDを付ける（例：`SHOT_01_外観.jpg`、`SHOT_02_動画.mp4`）。",
        "   - **おまかせ**：撮ったままのファイル名でアップロードしても、後からAIで内容自動照合できます。",
        "3. **撮れなかったカットがあっても大丈夫**：未撮影のショットは、パイプラインが自動的に **AIイラスト／図解パネル** へ切り替えます。",
        "4. **権利・写り込み注意**：他のお客様の顔・車のナンバー・他店のメニュー著作権物が入らない角度で撮影してください。",
        "",
        f"## 優先撮影カット（必須・計 {len(must_shots)} カット）",
        "",
    ]

    def _render_shot_block(shot_list: list) -> list[str]:
        out: list[str] = []
        for s in shot_list:
            count = usage_counts.get(s.shot_id, 0)
            orient_label = "横向き 16:9 推奨" if s.recommended_orientation == "16:9" else "縦横どちらでもOK"
            out.append(f"- [ ] **`{shot_id_prefix(s.shot_id)}`｜{s.title}**（セクション: {s.section}／登場セリフ数: {count}）")
            out.append(f"  - **被写体**：{s.subject}")
            out.append(f"  - **推奨構図**：{orient_label}" + (f" — {s.shooting_tips}" if s.shooting_tips else ""))
            out.append(f"  - **未撮影時の自動代替**：`{s.fallback_mode}`" + (f"（{s.fallback_prompt}）" if s.fallback_prompt else ""))
            out.append("")
        return out

    lines.extend(_render_shot_block(must_shots))

    if optional_shots:
        lines.append(f"## あれば尚良いカット（任意・計 {len(optional_shots)} カット）")
        lines.append("")
        lines.extend(_render_shot_block(optional_shots))

    return "\n".join(lines).rstrip() + "\n"


def shot_id_prefix(shot_id: str) -> str:
    return shot_id.upper()


def export_shotlist_from_file(
    script_path: str | Path,
    out_path: str | Path,
    footage_folder_name: Optional[str] = None,
    footage_folder_id: Optional[str] = None,
) -> Path:
    data = json.loads(Path(script_path).read_text(encoding="utf-8"))
    script = EpisodeScript.model_validate(data)
    md = build_shotlist_markdown(
        script,
        footage_folder_name=footage_folder_name,
        footage_folder_id=footage_folder_id,
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    return out
