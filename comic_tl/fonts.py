from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from comic_tl.config import TypesetterConfig


@lru_cache(maxsize=256)
def load_font(font_path: str, size: int) -> ImageFont.FreeTypeFont:
    """Load and cache a TrueType/OpenType font at the requested pixel size."""
    return ImageFont.truetype(font_path, max(8, int(size)))


def resolve_font_path(
    ts_cfg: TypesetterConfig,
    default_bold: str,
    font_class: str = "dialogue",
) -> str:
    """Pick the configured font file for a block class, falling back to default_bold."""
    mapping = {
        "dialogue": getattr(ts_cfg, "font_dialogue", ""),
        "shout": getattr(ts_cfg, "font_dialogue", ""),
        "caption": getattr(ts_cfg, "font_caption", ""),
        "sfx": getattr(ts_cfg, "font_sfx", ""),
        "title": getattr(ts_cfg, "font_title", ""),
    }
    candidate = str(mapping.get(font_class, "") or "").strip()
    if candidate and Path(candidate).exists():
        return candidate
    return default_bold
