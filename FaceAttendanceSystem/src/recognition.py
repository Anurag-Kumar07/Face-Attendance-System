"""Face recognition services."""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass

import cv2
import numpy as np

from config import MODEL_PATH, UNKNOWN_CONFIDENCE_THRESHOLD
from database import DatabaseManager, Student
from face_backend import FaceBackend


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecognitionResult:
    """Result of matching one face."""

    student: Student | None
    confidence: float
    location: tuple[int, int, int, int]

    @property
    def is_known(self) -> bool:
        """Return True if the face belongs to a registered student."""
        return self.student is not None


class FaceRecognizer:
    """Load known encodings and recognize faces in frames."""

    def __init__(self, database: DatabaseManager | None = None) -> None:
        self.database = database or DatabaseManager()
        self.backend = FaceBackend()
        self.student_ids: list[str] = []
        self.known_encodings: list[np.ndarray] = []
        self.load_model()

    def load_model(self) -> None:
        """Load model file if present, otherwise load embeddings from SQLite."""
        if MODEL_PATH.exists():
            try:
                with MODEL_PATH.open("rb") as file:
                    data = pickle.load(file)
                self.student_ids = data.get("student_ids", [])
                self.known_encodings = data.get("encodings", [])
                return
            except (pickle.PickleError, OSError, AttributeError):
                logger.exception("Model file is corrupted; falling back to database")

        embeddings = self.database.load_face_embeddings()
        self.student_ids = list(embeddings.keys())
        self.known_encodings = list(embeddings.values())

    def recognize_frame(self, frame: np.ndarray) -> list[RecognitionResult]:
        """Recognize all detectable faces in a BGR OpenCV frame."""
        if frame is None or frame.size == 0:
            return []

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        locations = self.backend.detect_faces(small_frame)

        results: list[RecognitionResult] = []
        for location in locations:
            scaled_location = tuple(value * 4 for value in location)
            encoding = self.backend.encoding_from_frame(small_frame, location)
            if encoding is None:
                continue

            student = None
            confidence = 0.0

            if self.known_encodings:
                distances = [
                    self.backend.distance(known_encoding, encoding)
                    for known_encoding in self.known_encodings
                ]
                best_index = int(np.argmin(distances))
                best_distance = float(distances[best_index])
                confidence = self.backend.confidence(best_distance)

                if (
                    self.backend.is_match(best_distance)
                    and confidence >= UNKNOWN_CONFIDENCE_THRESHOLD
                ):
                    student = self.database.get_student(self.student_ids[best_index])

            results.append(
                RecognitionResult(
                    student=student,
                    confidence=round(confidence, 2),
                    location=scaled_location,  # type: ignore[arg-type]
                )
            )

        return results
