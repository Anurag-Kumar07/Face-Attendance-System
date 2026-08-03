"""Train and persist known face encodings from dataset images."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np

from config import DATASET_DIR, MODEL_PATH, ensure_directories
from database import DatabaseManager
from face_backend import FaceBackend


logger = logging.getLogger(__name__)


class FaceTrainer:
    """Build face embeddings from captured student images."""

    def __init__(self, database: DatabaseManager | None = None) -> None:
        self.database = database or DatabaseManager()
        self.backend = FaceBackend()

    def train_student(self, student_id: str) -> np.ndarray:
        """Train one student's average face embedding from dataset images."""
        student_dir = DATASET_DIR / student_id
        if not student_dir.exists():
            raise FileNotFoundError(f"No dataset folder found for {student_id}.")

        encodings: list[np.ndarray] = []
        for image_path in sorted(student_dir.glob("*.jpg")):
            encoding = self._encoding_from_image(image_path)
            if encoding is not None:
                encodings.append(encoding)

        if not encodings:
            raise ValueError("No valid face images found for training.")

        average_encoding = np.mean(encodings, axis=0)
        self.database.save_face_embedding(student_id, average_encoding)
        self.rebuild_model_file()
        return average_encoding

    def rebuild_model_file(self) -> None:
        """Persist all database embeddings into a model pickle file."""
        ensure_directories()
        embeddings = self.database.load_face_embeddings()
        model_data = {
            "student_ids": list(embeddings.keys()),
            "encodings": list(embeddings.values()),
        }
        with MODEL_PATH.open("wb") as file:
            pickle.dump(model_data, file)

    def _encoding_from_image(self, image_path: Path) -> np.ndarray | None:
        """Return the first face encoding from an image, or None."""
        try:
            return self.backend.encoding_from_image(image_path)
        except Exception:
            logger.exception("Could not process image: %s", image_path)
            return None
