"""Student registration workflow."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import cv2

from camera import Camera, CameraError
from config import DATASET_DIR, REGISTRATION_IMAGE_COUNT
from database import DatabaseManager, Student
from face_backend import FaceBackend
from trainer import FaceTrainer
from utils import validate_age, validate_course, validate_name, validate_student_id


logger = logging.getLogger(__name__)


class RegistrationService:
    """Capture student images, save details, and train face embeddings."""

    def __init__(
        self,
        database: DatabaseManager | None = None,
        trainer: FaceTrainer | None = None,
    ) -> None:
        self.database = database or DatabaseManager()
        self.trainer = trainer or FaceTrainer(self.database)
        self.backend = FaceBackend()

    def register_student(
        self,
        student_id: str,
        name: str,
        age: str,
        course: str,
        image_count: int = REGISTRATION_IMAGE_COUNT,
    ) -> str:
        """Validate details, capture face images, save the student, and train."""
        student = Student(
            student_id=validate_student_id(student_id),
            name=validate_name(name),
            age=validate_age(age),
            course=validate_course(course),
        )

        if self.database.student_exists(student.student_id):
            raise ValueError("Duplicate student ID. Please use a unique ID.")

        student_dir = DATASET_DIR / student.student_id
        student_dir.mkdir(parents=True, exist_ok=True)

        captured = self.capture_face_images(student_dir, image_count)
        if captured == 0:
            raise ValueError("Face not detected. Registration cancelled.")

        try:
            self.database.add_student(student)
            self.trainer.train_student(student.student_id)
        except sqlite3.IntegrityError as exc:
            raise ValueError("Duplicate student ID. Please use a unique ID.") from exc

        return f"Student {student.name} registered with {captured} face images."

    def capture_face_images(self, student_dir: Path, image_count: int) -> int:
        """Open webcam and capture cropped face images."""
        camera = Camera()
        captured = 0
        frame_number = 0

        try:
            camera.open()
            for frame in camera.frames():
                frame_number += 1
                preview = frame.copy()
                locations = self.backend.detect_faces(frame)

                for top, right, bottom, left in locations[:1]:
                    cv2.rectangle(preview, (left, top), (right, bottom), (0, 180, 0), 2)
                    if frame_number % 3 == 0:
                        face_image = frame[max(top - 20, 0) : bottom + 20, max(left - 20, 0) : right + 20]
                        if face_image.size:
                            captured += 1
                            output_path = student_dir / f"face_{captured:03d}.jpg"
                            cv2.imwrite(str(output_path), face_image)

                cv2.putText(
                    preview,
                    f"Captured: {captured}/{image_count} | Press Q to cancel",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow("Register Student", preview)

                if captured >= image_count:
                    break
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        except CameraError:
            raise
        except Exception:
            logger.exception("Registration capture failed")
            raise
        finally:
            camera.release()

        return captured
