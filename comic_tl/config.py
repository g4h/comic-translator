from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = APP_ROOT / "config.yaml"


def resolve_app_path(p: str | Path) -> str:
    """Resolve relative paths against APP_ROOT so the package works from any directory."""
    raw = str(p or "").strip()
    if not raw:
        return ""
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    return str((APP_ROOT / path).resolve())


class PathsConfig(BaseModel):
    models_dir: str = "./models"
    glossary_path: str = "./glossary/local_glossary.json"
    marvel_glossary_dir: str = "./glossary"
    marvel_glossary_enabled: bool = True
    font_bold: str = "C:/Windows/Fonts/msyhbd.ttc"
    font_regular: str = "C:/Windows/Fonts/msyh.ttc"


class ArchiveConfig(BaseModel):
    sevenzip_exe: str = "7z"
    skip_cover: bool = True
    ignore_patterns: list[str] = Field(
        default_factory=lambda: ["zwater", "zzz", "credit", "credits", "promo"]
    )


class DetectorConfig(BaseModel):
    onnx_path: str = "./models/comictextdetector.pt.onnx"
    input_size: int = 1024
    score_threshold: float = 0.35
    iou_threshold: float = 0.30
    min_box_area: int = 350
    supplement_titles: bool = True
    # Pages always probed for recap/credits layout, and the "few confident boxes" trigger
    recap_pages: list[str] = Field(default_factory=lambda: ["p001", "p002"])
    recap_min_high_conf: int = 3


class OcrConfig(BaseModel):
    engine: Literal["qwen_vl", "hybrid", "rapidocr"] = "qwen_vl"
    qwen_model_id: str = "./models/Qwen3-VL-4B-Instruct"
    hybrid_conf_threshold: float = 0.92
    batch_size: int = 16
    max_new_tokens: int = 160
    crop_padding_px: int = 10


class TranslatorConfig(BaseModel):
    provider: Literal["local_hf", "openai_compatible", "ollama"] = "openai_compatible"
    chunk_size: int = 50
    context_window: int = 4  # Read-only preceding English lines per chunk (0=disabled)
    max_retries: int = 2
    timeout_s: float = 60.0
    update_glossary: bool = False
    glossary_min_priority: int = 3
    glossary_max_terms: int = 80
    glossary_include_ambiguous: bool = False
    openai_base_url: str = "https://api.deepseek.com/v1"
    openai_model: str = "deepseek-chat"
    openai_api_key: str = ""
    openai_reasoning_effort: str = ""
    concurrency: int = 6
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:14b"

    def resolve_api_key(self) -> str:
        if self.openai_api_key:
            return self.openai_api_key
        for env_name in (
            "COMIC_TL_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENAI_API_KEY",
            "GEMINI_API_KEY",
        ):
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return ""


class InpainterConfig(BaseModel):
    lama_model_path: str = "./models/big-lama.pt"
    use_lama_for_complex: bool = True
    flat_std_threshold: float = 24.0
    flat_ratio_threshold: float = 0.60
    ink_dist_threshold: float = 58.0
    erase_pad: int = 3
    verify_residual: bool = True
    verify_ctd_mode: Literal["auto", "always", "never"] = "auto"
    residual_ratio: float = 0.30
    min_erase_coverage: float = 0.06
    plate_fallback: bool = True
    refined_mask: bool = True
    mask_refine_mode: Literal["auto", "off"] = "auto"


class TypesetterConfig(BaseModel):
    font_size_hi_ratio: float = 0.0132
    font_size_lo: int = 14
    line_height_ratio: float = 1.16
    contour_margin_ratio: float = 0.058
    margin_preset: Literal["tight", "standard", "wide"] = "standard"
    text_free_stroke_width: int = 3
    plate_mode: bool = False
    qa_min_font_size: int = 18
    qa_save_crops: bool = True
    style_fidelity: bool = True
    use_source_alignment: bool = True
    enable_rotated_text: bool = True
    rotation_max_deg: float = 25.0
    enable_text_shadow: bool = True
    balance_lines: bool = True
    font_dialogue: str = ""
    font_caption: str = ""
    font_sfx: str = ""
    font_title: str = ""


class OutputConfig(BaseModel):
    export_pdf: bool = True
    export_cbz: bool = True
    export_epub: bool = False  # Zero-dependency fixed-layout EPUB 3 (Kindle / Apple Books / Kobo)
    jpeg_quality: int = 94
    image_format: Literal["jpg", "png", "webp"] = "jpg"
    preserve_icc: bool = True
    output_scale: Literal[100, 80, 50] = 100  # Output resolution % of source image
    pdf_dpi: int = 150
    render_workers: int = 4  # 1=single-process, 2-8=CPU+GPU parallel rendering
    cover_credit_enabled: bool = True
    cover_credit_text: str = "AI翻译 by Deepseek，排版打包 by aigame.fan"
    cover_credit_corner: Literal["bottom_right", "bottom_left", "top_right", "top_left"] = "bottom_right"


class AppConfig(BaseModel):
    device: str = "cuda"
    pipeline_overlap: bool = True  # Overlap book N cloud-translate/pack with book N+1 GPU detect/OCR
    auto_hardware_profile: bool = True  # Auto-tune hardware-related settings on new PC / GPU change
    hardware_fingerprint: str = ""  # Last applied/saved hardware fingerprint
    paths: PathsConfig = Field(default_factory=PathsConfig)
    archive: ArchiveConfig = Field(default_factory=ArchiveConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    translator: TranslatorConfig = Field(default_factory=TranslatorConfig)
    inpainter: InpainterConfig = Field(default_factory=InpainterConfig)
    typesetter: TypesetterConfig = Field(default_factory=TypesetterConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    def resolve_paths(self) -> "AppConfig":
        """Return a shallow copy with relative asset paths resolved against APP_ROOT."""
        data = self.model_dump()
        data["paths"]["models_dir"] = resolve_app_path(data["paths"]["models_dir"])
        data["paths"]["glossary_path"] = resolve_app_path(data["paths"]["glossary_path"])
        data["paths"]["marvel_glossary_dir"] = resolve_app_path(data["paths"]["marvel_glossary_dir"])
        data["detector"]["onnx_path"] = resolve_app_path(data["detector"]["onnx_path"])
        data["ocr"]["qwen_model_id"] = resolve_app_path(data["ocr"]["qwen_model_id"])
        data["inpainter"]["lama_model_path"] = resolve_app_path(data["inpainter"]["lama_model_path"])
        for fk in ("font_dialogue", "font_caption", "font_sfx", "font_title"):
            if data["typesetter"].get(fk):
                data["typesetter"][fk] = resolve_app_path(data["typesetter"][fk])
        return AppConfig.model_validate(data)


def load_config(config_path: Optional[str | Path] = None) -> AppConfig:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return AppConfig.model_validate(raw).resolve_paths()
    return AppConfig().resolve_paths()


def load_raw_config_dict(config_path: Optional[str | Path] = None) -> dict:
    """Load config as plain dict preserving relative paths (for UI display/editing)."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return AppConfig.model_validate(raw).model_dump()
    return AppConfig().model_dump()


def save_config_dict(data: dict, config_path: Optional[str | Path] = None) -> AppConfig:
    """Validate and persist config dictionary as YAML (preserving relative paths)."""
    validated = AppConfig.model_validate(data)
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(validated.model_dump(), f, allow_unicode=True, sort_keys=False)
    return validated
