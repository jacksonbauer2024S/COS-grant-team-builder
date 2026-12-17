"""Load application configuration from .env and config.yaml.

The real API key lives only in .env. This module accepts the VT_ARC_* names
from the spec and falls back to the OPEN_AI_* names already present in the
local environment, so the same code works with either naming convention.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Absolute paths keep the app runnable from any current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
ENV_PATH = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CHROMA_DIR = DATA_DIR / "chroma"
LOGS_DIR = PROJECT_ROOT / "logs"

DEFAULT_BASE_URL = "https://llm-api.arc.vt.edu/api/v1"
DEFAULT_MODEL = "vt-arc-llm"


class ScoringWeights(BaseModel):
    """Weights for the deterministic per-requirement score."""

    model_config = ConfigDict(extra="forbid")

    semantic: float = Field(ge=0.0)
    recency: float = Field(ge=0.0)
    citations: float = Field(ge=0.0)
    h_index: float = Field(ge=0.0)
    prestige: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _weights_must_sum_to_one(self) -> "ScoringWeights":
        # A broken weight file should fail at startup, not produce silently
        # mis-scaled scores later in the pipeline.
        total = self.semantic + self.recency + self.citations + self.h_index + self.prestige
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"scoring weights must sum to 1.0, got {total:.6f}")
        return self


class Settings(BaseModel):
    """Typed view of config.yaml plus secrets from .env."""

    model_config = ConfigDict(extra="forbid")

    # Retrieval and embedding settings.
    embedding_model: str
    top_k: int = Field(gt=0)
    rrf_k: int = Field(gt=0)

    # Team sizing.
    team_size_min: int = Field(ge=1)
    team_size_max: int = Field(ge=1)

    # Deterministic scoring settings.
    scoring: ScoringWeights
    recency_half_life_years: float = Field(gt=0.0)

    # Hard LLM call ceilings.
    max_llm_calls_per_build: int = Field(ge=1)
    max_llm_calls_per_chat_turn: int = Field(ge=1)

    # LLM request behavior.
    llm_temperature: float = Field(ge=0.0, le=2.0)
    llm_seed: int
    llm_max_validation_retries: int = Field(ge=0, le=2)
    llm_timeout_seconds: float = Field(gt=0.0)

    # Secrets and source selection.
    vt_arc_api_key: str
    vt_arc_base_url: str
    vt_arc_model: str
    elsevier_api_key: str | None = None
    faculty_source: Literal["csv", "elsevier"] = "csv"

    # Absolute paths used by the rest of the application.
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    cache_dir: Path = CACHE_DIR
    chroma_dir: Path = CHROMA_DIR
    logs_dir: Path = LOGS_DIR

    @model_validator(mode="after")
    def _team_size_bounds_are_ordered(self) -> "Settings":
        if self.team_size_min > self.team_size_max:
            raise ValueError(
                f"team_size_min ({self.team_size_min}) must be <= "
                f"team_size_max ({self.team_size_max})"
            )
        return self


def _env(name: str) -> str:
    """Return a stripped environment value, or an empty string if unset."""
    return os.getenv(name, "").strip()


def _first_env(*names: str) -> str:
    """Return the first non-empty environment variable from ``names``."""
    for name in names:
        value = _env(name)
        if value:
            return value
    return ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache settings from .env and config.yaml.

    ``override=False`` means an already-exported shell variable wins over the
    .env file, which is useful for tests and for running on a different host.
    The cache is process-local; edit .env and restart Streamlit to reload it.
    """
    load_dotenv(ENV_PATH, override=False)

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing configuration file: {CONFIG_PATH}")

    raw_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict):
        raise ValueError(f"{CONFIG_PATH} must contain a YAML mapping")

    api_key = _first_env("VT_ARC_API_KEY", "OPEN_AI_API_KEY")
    base_url = _first_env("VT_ARC_BASE_URL", "OPEN_AI_ENDPOINT") or DEFAULT_BASE_URL
    model = _first_env("VT_ARC_MODEL", "OPEN_AI_MODEL") or DEFAULT_MODEL

    faculty_source = (_env("FACULTY_SOURCE") or "csv").lower()
    if faculty_source not in {"csv", "elsevier"}:
        raise ValueError(
            f"FACULTY_SOURCE must be 'csv' or 'elsevier', got {faculty_source!r}"
        )

    # Optional operational override so the Elsevier Phase 9 check can build a
    # separate index without replacing the CSV index used by the app.
    chroma_override = _env("CHROMA_DIR")
    chroma_dir = (
        Path(chroma_override).expanduser().resolve()
        if chroma_override
        else CHROMA_DIR
    )

    return Settings(
        **raw_config,
        vt_arc_api_key=api_key,
        vt_arc_base_url=base_url,
        vt_arc_model=model,
        elsevier_api_key=_env("ELSEVIER_API_KEY") or None,
        faculty_source=faculty_source,
        chroma_dir=chroma_dir,
    )
