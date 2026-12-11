from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = "sqlite:///./data/stem_qbank.db"

    # Object Storage
    storage_backend: Literal["minio", "s3", "local"] = "local"
    s3_endpoint_url: str | None = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "qbank"
    s3_region: str = "us-east-1"
    local_storage_dir: Path = Path("./data/object_store")

    # Pipeline Backends
    layout_backend: Literal["auto", "docling", "pymupdf"] = "auto"
    ocr_backend: Literal["auto", "paddleocr", "rapidocr", "surya", "none"] = "auto"
    math_backend: Literal["auto", "texify", "unimernet", "native"] = "auto"
    table_backend: Literal["auto", "docling", "pdfplumber", "native"] = "auto"

    # Rendering & Classification Thresholds
    render_dpi: int = 300
    min_native_chars_per_page: int = 25
    max_broken_glyph_ratio: float = 0.03
    max_scanned_image_coverage: float = 0.70

    # Sanctity Verification Gate
    min_ocr_confidence: float = 0.85
    min_math_confidence: float = 0.80
    max_uncovered_ink_ratio: float = 0.015
    katex_cli_path: str = "katex"
    header_footer_margin_ratio: float = 0.06


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
