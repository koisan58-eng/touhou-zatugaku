from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml

from src.renderer import find_japanese_font_path
from src.youtube_kit import _load_thumbnail_font

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_repo_skill_frontmatter_and_structure() -> None:
    skill_path = REPO_ROOT / ".agents" / "skills" / "channel-production-workflow" / "SKILL.md"
    assert skill_path.is_file(), f"Missing repo skill file: {skill_path}"

    text = skill_path.read_text(encoding="utf-8")
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    parts = text.split("---\n", 2)
    assert len(parts) == 3, "SKILL.md YAML frontmatter must be properly closed"

    meta = yaml.safe_load(parts[1])
    assert isinstance(meta, dict)
    assert meta.get("name") == "channel-production-workflow"
    assert isinstance(meta.get("description"), str) and meta["description"].strip()

    body = parts[2]
    assert "git rev-parse --show-toplevel" in body
    assert "New Worktree" in body
    assert ".venv" in body


def test_env_setup_bash_syntax() -> None:
    bash = shutil.which("bash")
    assert bash is not None, "bash is required to validate env-setup.sh"
    res = subprocess.run([bash, "-n", str(REPO_ROOT / "env-setup.sh")], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n env-setup.sh failed: {res.stderr}"


def test_font_env_override_and_fallback(monkeypatch) -> None:
    bold_path = find_japanese_font_path(bold=True)
    regular_path = find_japanese_font_path(bold=False)
    assert Path(bold_path).is_file()
    assert Path(regular_path).is_file()

    # Override bold font with the discovered regular font and vice versa
    monkeypatch.setenv("STUDIO_FONT_BOLD", regular_path)
    monkeypatch.setenv("STUDIO_FONT_REGULAR", bold_path)
    assert find_japanese_font_path(bold=True) == regular_path
    assert find_japanese_font_path(bold=False) == bold_path

    # Thumbnail font fallback works even if configured font_candidates do not exist
    monkeypatch.delenv("STUDIO_THUMB_FONT", raising=False)
    font = _load_thumbnail_font(32, {"font_candidates": ["/nonexistent/path/font.ttc"]})
    assert font is not None

    # Thumbnail font env override works cleanly
    monkeypatch.setenv("STUDIO_THUMB_FONT", regular_path)
    font_override = _load_thumbnail_font(32, {"font_candidates": ["/nonexistent/path/font.ttc"]})
    assert font_override is not None
