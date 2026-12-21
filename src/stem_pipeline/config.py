from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_project_root() -> Path:
    """Resolve repository root deterministically so DB & object store stay stable across CWDs."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    fallback_root = here.parents[2] if len(here.parents) > 2 else here.parent
    if (fallback_root / "data").exists():
        return fallback_root
    return Path.cwd()


PROJECT_ROOT: Path = _default_project_root()


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database (anchored to PROJECT_ROOT so restarts from another CWD never open a blank DB)
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'stem_qbank.db').as_posix()}"

    # Object Storage & Local Model Assets
    storage_backend: Literal["minio", "s3", "local"] = "local"
    s3_endpoint_url: str | None = "http://localhost:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = Field(default="minioadmin", repr=False)
    s3_bucket: str = "qbank"
    s3_region: str = "us-east-1"
    local_storage_dir: Path = PROJECT_ROOT / "data" / "object_store"
    learned_rules_path: Path = PROJECT_ROOT / "data" / "learned_rules.json"
    ppocr_v6_medium_dir: Path = PROJECT_ROOT / "models" / "ppocr_v6_medium"
    mml2omml_xsl_path: Path | None = None

    # Quarantine Vision Remediation (Gemini API or local/remote OpenAI-compatible DeepSeek-OCR / Ollama / vLLM)
    remediator_backend: Literal["gemini", "openai_compatible"] = "gemini"
    vision_api_base_url: str = "http://127.0.0.1:11434/v1"
    vision_api_key: str = Field(default="ollama", repr=False)
    vision_model: str = "deepseek-ocr"

    gemini_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_request_delay_sec: float = Field(default=4.5, ge=0.0, le=60.0)
    gemini_max_retries: int = Field(default=4, ge=0, le=10)
    gemini_timeout_sec: int = Field(default=60, ge=5, le=300)
    gemini_auto_approve: bool = True
    gemini_learn_rules: bool = True

    # Pipeline Backends
    layout_backend: Literal["auto", "docling", "pymupdf"] = "auto"
    ocr_backend: Literal["auto", "paddleocr", "rapidocr", "surya", "none"] = "auto"
    math_backend: Literal["auto", "texify", "unimernet", "native"] = "auto"
    table_backend: Literal["auto", "docling", "pdfplumber", "native"] = "auto"

    # Rendering & Classification Thresholds
    render_dpi: int = Field(default=300, ge=150, le=600)
    min_native_chars_per_page: int = Field(default=25, ge=0)
    max_broken_glyph_ratio: float = Field(default=0.03, ge=0.0, le=1.0)
    max_scanned_image_coverage: float = Field(default=0.70, ge=0.0, le=1.0)

    # Sanctity Verification Gate
    min_ocr_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    min_math_confidence: float = Field(default=0.80, ge=0.0, le=1.0)
    max_uncovered_ink_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    katex_cli_path: str = "katex"
    header_footer_margin_ratio: float = Field(default=0.06, ge=0.0, le=0.25)
    neural_pruner_ckpt: Path | None = None
    neural_pruner_threshold: float = 0.12

    @field_validator("database_url", mode="before")
    @classmethod
    def _anchor_relative_sqlite_url(cls, value: str) -> str:
        url = str(value).strip()
        prefix = "sqlite:///"
        if not url.startswith(prefix):
            return url
        raw_path = url[len(prefix) :]
        if not raw_path or raw_path == ":memory:" or raw_path.startswith("file:"):
            return url
        # Preserve POSIX absolute URLs (sqlite:////abs/path) and Windows drive URLs (sqlite:///C:/...)
        if raw_path.startswith("/") or Path(raw_path).is_absolute():
            return url
        anchored = (PROJECT_ROOT / raw_path).resolve()
        return f"{prefix}{anchored.as_posix()}"

    @field_validator("local_storage_dir", "learned_rules_path", "ppocr_v6_medium_dir", mode="after")
    @classmethod
    def _anchor_relative_paths(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("mml2omml_xsl_path", mode="before")
    @classmethod
    def _clean_optional_path(cls, value: str | Path | None) -> Path | None:
        if value is None:
            return None
        raw = str(value).strip()
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @field_validator("gemini_api_key", mode="before")
    @classmethod
    def _clean_gemini_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @field_validator("gemini_model", mode="before")
    @classmethod
    def replace_unavailable_legacy_gemini_model(cls, value: str | None) -> str:
        cleaned = (str(value) if value is not None else "").strip()
        if not cleaned or cleaned.lower() == "gemini-2.5-flash":
            return "gemini-3.5-flash-lite"
        return cleaned


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
