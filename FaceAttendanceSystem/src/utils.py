"""Shared helpers for validation, logging, and user-friendly values."""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path

from config import LOG_FILE, ensure_directories


def setup_logging() -> None:
    """Configure file logging for the application."""
    ensure_directories()
    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def validate_student_id(student_id: str) -> str:
    """Validate and normalize a student ID."""
    normalized = student_id.strip().upper()
    if not normalized:
        raise ValueError("Student ID is required.")
    if not re.fullmatch(r"[A-Z0-9_-]{2,30}", normalized):
        raise ValueError(
            "Student ID must be 2-30 characters using letters, numbers, _ or -."
        )
    return normalized


def validate_name(name: str) -> str:
    """Validate and normalize a student name."""
    normalized = " ".join(name.strip().split())
    if len(normalized) < 2:
        raise ValueError("Name must contain at least 2 characters.")
    if not re.fullmatch(r"[A-Za-z .'-]+", normalized):
        raise ValueError("Name can contain only letters, spaces, . ' or -.")
    return normalized


def validate_age(age: str) -> int:
    """Validate age input and return it as an integer."""
    try:
        value = int(age)
    except ValueError as exc:
        raise ValueError("Age must be a number.") from exc
    if value < 15 or value > 80:
        raise ValueError("Age must be between 15 and 80.")
    return value


def validate_course(course: str) -> str:
    """Validate and normalize course input."""
    normalized = " ".join(course.strip().split())
    if len(normalized) < 2:
        raise ValueError("Course is required.")
    return normalized


def today_string() -> str:
    """Return today's date in ISO format."""
    return date.today().isoformat()


def current_time_string() -> str:
    """Return the current local time."""
    return datetime.now().strftime("%H:%M:%S")


def safe_unlink(path: Path) -> None:
    """Delete a file if it exists, logging failures instead of crashing."""
    try:
        if path.exists():
            path.unlink()
    except OSError:
        logging.exception("Could not delete file: %s", path)
