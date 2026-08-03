"""SQLite database access layer."""

from __future__ import annotations

import logging
import pickle
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from config import DATABASE_PATH, ensure_directories
from utils import current_time_string, today_string


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Student:
    """Student domain object."""

    student_id: str
    name: str
    age: int
    course: str


class DatabaseManager:
    """Small SQLite repository for students, face embeddings, and attendance."""

    def __init__(self, db_path: Path = DATABASE_PATH) -> None:
        ensure_directories()
        self.db_path = db_path
        self.initialize_database()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a database connection with dictionary-style rows."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            logger.exception("Database operation failed")
            raise
        finally:
            conn.close()

    def initialize_database(self) -> None:
        """Create all application tables if they do not already exist."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS Students (
                    student_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    age INTEGER NOT NULL CHECK(age > 0),
                    course TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS FaceEmbeddings (
                    student_id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY(student_id) REFERENCES Students(student_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS Attendance (
                    attendance_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL,
                    date TEXT NOT NULL,
                    time TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Present',
                    FOREIGN KEY(student_id) REFERENCES Students(student_id)
                        ON DELETE CASCADE,
                    UNIQUE(student_id, date)
                );
                """
            )

    def add_student(self, student: Student) -> None:
        """Insert a new student."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO Students (student_id, name, age, course)
                VALUES (?, ?, ?, ?)
                """,
                (student.student_id, student.name, student.age, student.course),
            )

    def student_exists(self, student_id: str) -> bool:
        """Return True when a student ID already exists."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM Students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
            return row is not None

    def get_student(self, student_id: str) -> Student | None:
        """Fetch one student by ID."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT student_id, name, age, course FROM Students WHERE student_id = ?",
                (student_id,),
            ).fetchone()
        if row is None:
            return None
        return Student(
            student_id=row["student_id"],
            name=row["name"],
            age=row["age"],
            course=row["course"],
        )

    def get_all_students(self) -> list[Student]:
        """Return all students ordered by ID."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT student_id, name, age, course FROM Students ORDER BY student_id"
            ).fetchall()
        return [
            Student(row["student_id"], row["name"], row["age"], row["course"])
            for row in rows
        ]

    def save_face_embedding(self, student_id: str, embedding: np.ndarray) -> None:
        """Store or replace a student's facial embedding."""
        blob = sqlite3.Binary(pickle.dumps(embedding))
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO FaceEmbeddings (student_id, embedding)
                VALUES (?, ?)
                ON CONFLICT(student_id) DO UPDATE SET embedding = excluded.embedding
                """,
                (student_id, blob),
            )

    def load_face_embeddings(self) -> dict[str, np.ndarray]:
        """Load all stored face embeddings."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT student_id, embedding FROM FaceEmbeddings"
            ).fetchall()
        embeddings: dict[str, np.ndarray] = {}
        for row in rows:
            try:
                embeddings[row["student_id"]] = pickle.loads(row["embedding"])
            except (pickle.PickleError, TypeError):
                logger.exception("Corrupted embedding for %s", row["student_id"])
        return embeddings

    def mark_attendance(self, student_id: str) -> tuple[bool, str]:
        """Mark today's attendance once per student."""
        today = today_string()
        now = current_time_string()
        with self.connect() as conn:
            existing = conn.execute(
                "SELECT attendance_id FROM Attendance WHERE student_id = ? AND date = ?",
                (student_id, today),
            ).fetchone()
            if existing:
                return False, "Attendance already marked today."
            conn.execute(
                """
                INSERT INTO Attendance (student_id, date, time, status)
                VALUES (?, ?, ?, 'Present')
                """,
                (student_id, today, now),
            )
        return True, "Attendance marked successfully."

    def dashboard_stats(self) -> dict[str, float | int]:
        """Return values shown on the dashboard."""
        today = today_string()
        with self.connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM Students").fetchone()[0]
            present = conn.execute(
                "SELECT COUNT(*) FROM Attendance WHERE date = ? AND status = 'Present'",
                (today,),
            ).fetchone()[0]
        absent = max(total - present, 0)
        percentage = round((present / total) * 100, 2) if total else 0.0
        return {
            "total_students": total,
            "today_attendance": present,
            "present": present,
            "absent": absent,
            "attendance_percentage": percentage,
        }

    def monthly_attendance_rows(self, year: int, month: int) -> list[sqlite3.Row]:
        """Return attendance rows joined with student details for a month."""
        month_prefix = f"{year:04d}-{month:02d}"
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT s.student_id, s.name, a.date, a.status
                FROM Students s
                LEFT JOIN Attendance a
                    ON s.student_id = a.student_id
                    AND substr(a.date, 1, 7) = ?
                ORDER BY s.student_id, a.date
                """,
                (month_prefix,),
            ).fetchall()

    def attendance_count_for_month(self, student_id: str, year: int, month: int) -> int:
        """Count present records for one student in a month."""
        month_prefix = f"{year:04d}-{month:02d}"
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT COUNT(*)
                FROM Attendance
                WHERE student_id = ?
                  AND status = 'Present'
                  AND substr(date, 1, 7) = ?
                """,
                (student_id, month_prefix),
            ).fetchone()[0]
