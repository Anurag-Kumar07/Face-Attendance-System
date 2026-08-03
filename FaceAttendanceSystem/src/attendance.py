"""Live attendance marking workflow."""

from __future__ import annotations

import time

import cv2

from camera import Camera
from database import DatabaseManager
from recognition import FaceRecognizer, RecognitionResult


class AttendanceService:
    """Recognize students from webcam frames and mark attendance."""

    def __init__(
        self,
        database: DatabaseManager | None = None,
        recognizer: FaceRecognizer | None = None,
    ) -> None:
        self.database = database or DatabaseManager()
        self.recognizer = recognizer or FaceRecognizer(self.database)
        self.last_messages: dict[str, tuple[str, float]] = {}

    def mark_attendance_from_camera(self) -> None:
        """Open webcam and mark recognized students present."""
        camera = Camera()
        try:
            camera.open()
            for frame in camera.frames():
                results = self.recognizer.recognize_frame(frame)
                for result in results:
                    self._handle_result(result)
                    self._draw_result(frame, result)

                cv2.imshow("Mark Attendance", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            camera.release()

    def _handle_result(self, result: RecognitionResult) -> None:
        """Mark attendance for a known recognition result."""
        if not result.student:
            return
        student_id = result.student.student_id
        recent = self.last_messages.get(student_id)
        if recent and time.time() - recent[1] < 3:
            return
        _, message = self.database.mark_attendance(student_id)
        self.last_messages[student_id] = (message, time.time())

    def _draw_result(self, frame, result: RecognitionResult) -> None:
        """Draw label and bounding box for a face."""
        top, right, bottom, left = result.location
        if result.student:
            label = (
                f"{result.student.name} | {result.student.student_id} | "
                f"{result.confidence:.1f}%"
            )
            color = (0, 180, 0)
            message = self.last_messages.get(result.student.student_id, ("", 0))[0]
        else:
            label = "Unknown"
            color = (0, 0, 255)
            message = ""

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        cv2.putText(
            frame,
            label,
            (left + 6, bottom - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        if message:
            cv2.putText(
                frame,
                message,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
