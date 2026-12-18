"""Runtime configuration, read from environment variables prefixed with ``IMAGE_SEARCH_``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IMAGE_SEARCH_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    """Where indexed image files and the metadata database are stored."""

    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    embed_batch_size: int = Field(default=32, ge=1)

    labels_file: Path | None = None
    """Optional text file (one label per line) replacing the built-in recognition vocabulary."""

    max_upload_bytes: int = Field(default=15 * 1024 * 1024, ge=1)
    max_image_pixels: int = Field(default=40_000_000, ge=1)
    default_top_k: int = Field(default=24, ge=1)
    max_top_k: int = Field(default=100, ge=1)
    recognition_top_k: int = Field(default=5, ge=1)

    serpapi_api_key: SecretStr | None = None
    """Enables web search (Google Lens via SerpApi) when set."""
    web_language: str = "en"
    web_country: str = "us"
    web_timeout_seconds: float = Field(default=30.0, gt=0)

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "metadata.sqlite3"

    @property
    def model_id(self) -> str:
        return f"{self.clip_model}/{self.clip_pretrained}"
