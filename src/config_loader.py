from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent


def resolve_repo_path(path: str | Path, base_dir: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    root = base_dir or REPO_ROOT
    return (root / p).resolve()


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_project_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_repo_path(config_path or "config/project.yaml")
    return load_yaml(path)


def load_layout_config(layout_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_repo_path(layout_path or "config/layout.yaml")
    return load_yaml(path)


def detect_effective_tier(char_cfg: dict[str, Any], asset_dir_override: str | Path | None = None) -> str:
    """Return 'matsu' if optional blink/thumb_poses/op_clip files exist, else 'take'."""
    asset_dir = resolve_repo_path(asset_dir_override or char_cfg.get("asset_dir", ""))
    if not asset_dir.exists():
        return char_cfg.get("tier", "take")

    blink_rel = char_cfg.get("blink")
    if blink_rel and (asset_dir / blink_rel).is_file():
        return "matsu"

    thumb_poses = char_cfg.get("thumb_poses") or {}
    for rel in thumb_poses.values():
        if rel and (asset_dir / rel).is_file():
            return "matsu"

    op_clip = char_cfg.get("op_clip")
    if op_clip and (asset_dir / op_clip).is_file():
        return "matsu"

    return "take"


def load_character_config(
    char_id: str,
    characters_dir: str | Path | None = None,
    asset_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    cdir = resolve_repo_path(characters_dir or "config/characters")
    cfg_path = cdir / f"{char_id}.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Character config not found: {cfg_path}")
    cfg = load_yaml(cfg_path)
    cfg["effective_tier"] = detect_effective_tier(cfg, asset_dir_override=asset_dir_override)
    return cfg


def load_cast_configs(
    cast: list[str],
    characters_dir: str | Path | None = None,
    asset_root_override: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for char_id in cast:
        override = None
        if asset_root_override is not None:
            override = Path(asset_root_override) / char_id
        result[char_id] = load_character_config(
            char_id,
            characters_dir=characters_dir,
            asset_dir_override=override,
        )
    return result
