"""Standard project paths (override data root with ``EEG_SYNC_DATA_DIR``)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_env_data = os.environ.get("EEG_SYNC_DATA_DIR", "").strip()
DATA_DIR = Path(_env_data) if _env_data else REPO_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "output"
UPLOAD_DIR = DATA_DIR / "uploads"
COMPRESSED_DIR = DATA_DIR / "compressed"
VIDEOS_DIR = DATA_DIR / "videos"
TRAINING_DATA_DIR = DATA_DIR / "training"
RUNS_DIR = DATA_DIR / "runs"
MODELS_DIR = REPO_ROOT / "models"
LOGS_DIR = REPO_ROOT / "logs"
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
