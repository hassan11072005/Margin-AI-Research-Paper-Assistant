"""Runtime settings read from environment variables (all optional; offline defaults)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

EMBEDDERS = ("hashing", "voyage")
CHUNKERS = ("words", "recursive")
ANSWERERS = ("auto", "extractive", "openrouter")

DEFAULT_OPENROUTER_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_OPENROUTER_FALLBACKS = (
    "z-ai/glm-5.3:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
)


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from None


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _choice(env: Mapping[str, str], name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = env.get(name, "").strip().lower() or default
    if value not in allowed:
        raise ValueError(f"{name} must be one of {', '.join(allowed)}, got {value!r}")
    return value


def _csv(raw: str | None) -> tuple[str, ...]:
    return tuple(part.strip() for part in (raw or "").split(",") if part.strip())


def _read_dotenv(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE lines from `backend/.env` without an extra dependency."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


@dataclass(frozen=True)
class Settings:
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    chunk_size: int = 120
    chunk_overlap: int = 20
    chunker: str = "words"
    top_k: int = 4
    embedder: str = "hashing"
    answerer: str = "auto"
    openrouter_api_key: str = ""
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    openrouter_fallback_models: tuple[str, ...] = DEFAULT_OPENROUTER_FALLBACKS
    openrouter_timeout: float = 45.0
    classifier_dataset: str = ""

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from `env` (defaults to `backend/.env` + os.environ), validating values."""
        if env is None:
            merged = _read_dotenv(Path(__file__).resolve().parent.parent / ".env")
            merged.update(os.environ)
            env = merged
        origins = _csv(env.get("CORS_ORIGINS"))
        default_embedder = "voyage" if env.get("VOYAGE_API_KEY", "").strip() else cls.embedder
        custom_model = env.get("OPENROUTER_MODEL", "").strip()
        model = custom_model or cls.openrouter_model
        fallback_raw = env.get("OPENROUTER_FALLBACK_MODELS", "").strip()
        fallbacks = _csv(fallback_raw) if fallback_raw else cls.openrouter_fallback_models
        # If the caller replaced the primary model, only keep explicitly requested fallbacks.
        if custom_model and not fallback_raw:
            fallbacks = ()
        settings = cls(
            cors_origins=origins or cls.cors_origins,
            chunk_size=_int(env, "CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_int(env, "CHUNK_OVERLAP", cls.chunk_overlap),
            chunker=_choice(env, "CHUNKER", cls.chunker, CHUNKERS),
            top_k=_int(env, "TOP_K", cls.top_k),
            embedder=_choice(env, "EMBEDDER", default_embedder, EMBEDDERS),
            answerer=_choice(env, "ANSWERER", cls.answerer, ANSWERERS),
            openrouter_api_key=env.get("OPENROUTER_API_KEY", "").strip(),
            openrouter_model=model,
            openrouter_fallback_models=fallbacks,
            openrouter_timeout=_float(env, "OPENROUTER_TIMEOUT", cls.openrouter_timeout),
            classifier_dataset=env.get("CLASSIFIER_DATASET", "").strip(),
        )
        if settings.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive")
        if not 0 <= settings.chunk_overlap < settings.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if not 1 <= settings.top_k <= 20:
            raise ValueError("TOP_K must be between 1 and 20")
        if settings.embedder == "voyage" and not env.get("VOYAGE_API_KEY", "").strip():
            raise ValueError("EMBEDDER=voyage requires VOYAGE_API_KEY")
        if settings.answerer == "openrouter" and not settings.openrouter_api_key:
            raise ValueError("ANSWERER=openrouter requires OPENROUTER_API_KEY")
        if settings.openrouter_timeout <= 0:
            raise ValueError("OPENROUTER_TIMEOUT must be positive")
        return settings
