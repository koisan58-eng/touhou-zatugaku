from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import yaml

from src.config_loader import load_cast_configs, load_layout_config, load_project_config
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


def test_migrated_channel_and_character_configs() -> None:
    char_dir = REPO_ROOT / "config" / "characters"
    assert not (char_dir / "host_a.yaml").exists()
    assert not (char_dir / "host_b.yaml").exists()
    for fname in ("reimu.yaml", "marisa.yaml", "yuyuko.yaml", "youmu.yaml", "planned_roster.yaml", "script_style_guide.md"):
        assert (char_dir / fname).is_file(), f"Missing migrated character file: {fname}"

    proj = load_project_config()
    layout = load_layout_config()
    cast = load_cast_configs(["marisa", "reimu", "yuyuko", "youmu"])

    assert proj["project"]["id"] == "touhou-zatugaku"
    assert proj["drive"]["project_root_id"] == "1PCyWNxPxMcRNBf_QlBWNhFYKQenNZTvE"

    folders = proj["drive"]["folders"]
    expected_voices = {
        "reimu": "voice_ix5o7z77myxj",
        "marisa": "voice_vx0s6abcorjt",
        "yuyuko": "voice_adwcn6nfcn6p",
        "youmu": "voice_99t8slxvb3ts",
    }
    expected_matsu = {
        "reimu": "1tICQ_s8l6KvQtW-4xlJUfbCXFzx8jKmB",
        "marisa": "16gyzbeNjryyxGi9wkgLcgb0_iCNtyndr",
        "yuyuko": "1csOhYqMJz8Jd9sHulA2_nvqcXaBFq2wM",
        "youmu": "1LyafqJyjX5t6DmF0_Jk-7qXo5Am9WfEE",
    }
    for cid, vid in expected_voices.items():
        cfg = cast[cid]
        assert cfg["voice_gemini38"]["voice_id"] == vid
        assert cfg["drive_folder_id"], f"{cid} drive_folder_id must be set"
        assert cfg["drive_folder_id"] == folders[f"characters_{cid}_id"]
        assert cfg["matsu_v1_drive_folder_id"] == expected_matsu[cid]
        assert cfg["matsu_v1_drive_folder_id"] == folders[f"{cid}_matsu_v1_id"]
        assert "base_drive_file_id" not in (cfg.get("art_spec") or {})
        assert "ibaraki_role" not in (cfg.get("speech_style") or {})
        assert (cfg.get("speech_style") or {}).get("role")
    assert proj["audio_policy"]["mode"] == "free_primary"

    disclaimer = proj["compliance"]["disclaimer"]
    assert "東方Project" in disclaimer and "上海アリス幻樂団" in disclaimer
    assert "医師・薬剤師" in disclaimer
    assert "医療アドバイス" in disclaimer
    assert "上海アリス幻樂団" in proj["compliance"]["cast_credit_suffix"]

    assert layout["thumbnail"]["characters"]["left_char_id"] == "marisa"
    assert layout["thumbnail"]["characters"]["right_char_id"] == "reimu"
    assert layout["ending_screen"]["left_char_id"] == "marisa"
    assert layout["ending_screen"]["right_char_id"] == "reimu"
    assert layout["opening_sequence"]["enabled"] is False

    style_guide = (char_dir / "script_style_guide.md").read_text(encoding="utf-8")
    assert "医師・薬剤師" in style_guide
    assert "この世界は、地球と生き物たちが紡いだ歴史の結果でできている" in style_guide

    forbidden = [
        "ibaraki_role",
        "茨城",
        "おかめ納豆",
        "タカノフーズ",
        "<YOUR_GITHUB_OWNER>",
        "My Commentary Studio",
        "1ZgTqcnL6EKf199i2_-AiUpMgeocVkC8E",
        "1VlbndzMb1bmt7ATB4bzlPbf8UMRn0csu",
        "1RbfOMafm_e4_4V9kh1ZzY3Mo4Botzh6e",
        "18MTMjr5denlQVsGVjjL5LjSUk5wKo0zR",
        "1xS4y282fstMGL2dNHf5x-ngvozda0BF7",
        "1azH97m0lsjH_q3jv019MivzXiXgpu4iM",
        "1YT3Zj1a0I890C0KX6DZDPvUHIgy7FxEi",
        "1-TDQMPW92qbRLagckA3B0PP7FRymQgmr",
        "1h8t0Mal1E-W7q3Dfv3pM0xuACItIyv8P",
        "1j7YzItB-OxjKbMq9TYJ_v6PrCpxTHiLE",
        "1GW3TUwaXcSborwOFXDQFQC-y7pRz1VPN",
        "1_YQ2kz_QVT5IF-UCB_TB5lJvGd2pyK1z",
        "1XmLVIt589mdxYCrEatdOzyHRZI3HG6ar",
        "1SEgI8lSuwlebR3ESldO2lnG0La_8L-AI",
    ]
    scan_paths = [
        REPO_ROOT / "config" / "project.yaml",
        REPO_ROOT / "config" / "layout.yaml",
        REPO_ROOT / "docs" / "PRODUCTION_HANDOFF.md",
        *char_dir.glob("*"),
    ]
    for path in scan_paths:
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"Forbidden legacy token {token!r} found in {path}"
