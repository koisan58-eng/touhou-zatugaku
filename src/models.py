from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class InfoCard(BaseModel):
    title: str
    bullets: list[str] = Field(default_factory=list)
    rating: Optional[str] = None


class MapPoint(BaseModel):
    label: str
    title: str
    detail: str = ""
    nx: float
    ny: float
    accent_rgb: list[int] = Field(default_factory=lambda: [245, 185, 66])


class ShotSpec(BaseModel):
    shot_id: str
    section: str
    title: str
    subject: str
    recommended_orientation: Literal["16:9", "any"] = "16:9"
    shooting_tips: str = ""
    priority: Literal["must", "nice_to_have"] = "must"
    fallback_mode: Literal["ai_illustration", "info_card", "map_card"] = "ai_illustration"
    fallback_prompt: str = ""
    card_title: Optional[str] = None
    card_subtitle: Optional[str] = None
    card_bullets: list[str] = Field(default_factory=list)
    map_points: list[MapPoint] = Field(default_factory=list)
    map_note: Optional[str] = None


class DialogueLine(BaseModel):
    line_id: str
    speaker: str
    text: str
    tts_text: Optional[str] = None
    tts_style: Optional[str] = None
    emotion: Optional[str] = None
    expression: str = "neutral"
    listener_expression: Optional[str] = None
    cast_expressions: Optional[dict[str, str]] = None
    shot_id: str
    section: Optional[str] = None
    info_card: Optional[InfoCard] = None
    se: Optional[str] = None
    bgm: Optional[str] = None
    pause_after_sec: float = 0.25


class SectionSpec(BaseModel):
    section_id: str
    title: str


class ThumbnailCharacterSlot(BaseModel):
    char_id: Optional[str] = None
    expression: Optional[str] = None
    mouth: Optional[Literal["open", "closed"]] = None
    scale: float = 1.0
    offset_x: int = 0
    offset_y: int = 0
    flip_x: Optional[bool] = None


class ThumbnailSpec(BaseModel):
    preset: Optional[str] = None
    tag: Optional[str] = None
    headline_top: Optional[str] = None
    headline_main: Optional[str] = None
    subcopy: Optional[str] = None
    bg_image: Optional[str] = None
    bg_shot_id: Optional[str] = None
    bg_focal_x: Optional[float] = None
    bg_focal_y: Optional[float] = None
    inset_image: Optional[str] = None
    character_mode: Optional[Literal["dual", "single_left", "single_right", "none"]] = None
    left_character: Optional[ThumbnailCharacterSlot] = None
    right_character: Optional[ThumbnailCharacterSlot] = None
    show_sparkles: Optional[bool] = None
    show_speedlines: Optional[bool] = None
    show_watermark: Optional[bool] = None
    auto_boost_digits: Optional[bool] = None
    watermark_image: Optional[str] = None


class EpisodeScript(BaseModel):
    episode_id: str
    title: str
    subtitle: str = ""
    provisional_channel: str = "My Commentary Studio"
    cast: list[str]
    sections: list[SectionSpec] = Field(default_factory=list)
    shots: list[ShotSpec] = Field(default_factory=list)
    lines: list[DialogueLine] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    bgm_credits: list[str] = Field(default_factory=list)
    end_screen_prop: Optional[str] = None
    op_after_line_id: Optional[str] = None
    op_badge_title: Optional[str] = None
    op_badge_subtitle: Optional[str] = None
    thumbnail: Optional[ThumbnailSpec] = None
    tags: list[str] = Field(default_factory=list)
    notes: str = ""


class MediaMatch(BaseModel):
    shot_id: str
    status: Literal["matched_photo", "matched_video", "fallback_needed"]
    local_path: Optional[str] = None
    drive_file_id: Optional[str] = None
    orientation: Literal["landscape", "portrait", "square", "unknown"] = "unknown"
    width: Optional[int] = None
    height: Optional[int] = None
    caption: str = ""
    match_confidence: float = 0.0
    fallback_mode: Optional[str] = None
    fallback_prompt: Optional[str] = None


class MediaIndex(BaseModel):
    episode_id: str
    media_dir: str
    matches: list[MediaMatch] = Field(default_factory=list)
    unmatched_files: list[str] = Field(default_factory=list)


class CostBreakdown(BaseModel):
    tts_chars: int = 0
    tts_usd: float = 0.0
    tts_jpy: float = 0.0
    fallback_images: int = 0
    fallback_images_usd: float = 0.0
    fallback_images_jpy: float = 0.0
    vision_files: int = 0
    vision_usd: float = 0.0
    vision_jpy: float = 0.0
    voice_designs: int = 0
    voice_design_usd: float = 0.0
    voice_design_jpy: float = 0.0
    total_usd: float = 0.0
    total_jpy: float = 0.0


class EpisodeManifest(BaseModel):
    episode_id: str
    version: str = "v1"
    title: str
    cast: list[str]
    models_used: dict[str, str] = Field(default_factory=dict)
    assets: dict[str, str] = Field(default_factory=dict)
    cost: CostBreakdown = Field(default_factory=CostBreakdown)
    disclaimer_included: bool = True
    duration_sec: float = 0.0
    created_at_utc: str = ""
