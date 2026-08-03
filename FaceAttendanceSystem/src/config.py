"""Application configuration and filesystem paths."""

from __future__ import annotations

from pathlib import Path


APP_NAME = "AI Face Recognition Attendance Management System"

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"
DATABASE_DIR = BASE_DIR / "database"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
ASSETS_DIR = BASE_DIR / "assets"

DATABASE_PATH = DATABASE_DIR / "attendance.db"
MODEL_PATH = MODELS_DIR / "known_faces.pkl"
LOG_FILE = LOGS_DIR / "app.log"

CAMERA_INDEX = 0
REGISTRATION_IMAGE_COUNT = 50
FACE_MATCH_TOLERANCE = 0.5
UNKNOWN_CONFIDENCE_THRESHOLD = 45.0


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (
        DATASET_DIR,
        DATABASE_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        LOGS_DIR,
        ASSETS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
