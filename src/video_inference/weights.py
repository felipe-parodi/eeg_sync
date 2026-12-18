"""Resolve bare model weight names into ``<repo>/models/``."""

from __future__ import annotations

from pathlib import Path

from video_inference.paths import MODELS_DIR  # noqa: F401


def resolve_weights(path: str | Path) -> str:
    """Return ``path`` unchanged if explicit/local, else ``models/<name>``."""
    candidate = Path(path)
    if candidate.parent != Path(".") or candidate.exists():
        return str(path)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return str(MODELS_DIR / candidate.name)
