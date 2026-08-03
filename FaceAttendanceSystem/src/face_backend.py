"""Face detection and encoding backend.

The preferred backend is the `face_recognition` package. On Windows, that
package often fails to install because it depends on compiling `dlib`, so this
module automatically falls back to an OpenCV-only template encoder.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np


logger = logging.getLogger(__name__)

try:
    import face_recognition  # type: ignore
except ImportError:
    face_recognition = None


Location = tuple[int, int, int, int]


class FaceBackend:
    """Detect faces and create comparable numeric face encodings."""

    def __init__(self) -> None:
        self.name = "face_recognition" if face_recognition else "opencv"
        self.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        if self.detector.empty():
            raise RuntimeError("OpenCV Haar cascade file could not be loaded.")

    def detect_faces(self, frame: np.ndarray) -> list[Location]:
        """Detect faces and return locations as top, right, bottom, left."""
        if frame is None or frame.size == 0:
            return []

        if face_recognition:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return [
                tuple(map(int, location))
                for location in face_recognition.face_locations(rgb_frame, model="hog")
            ]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80),
        )
        return [(int(y), int(x + w), int(y + h), int(x)) for x, y, w, h in faces]

    def encoding_from_frame(
        self,
        frame: np.ndarray,
        location: Location,
    ) -> np.ndarray | None:
        """Create a face encoding from one frame and face location."""
        if face_recognition:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_frame, [location])
            return encodings[0] if encodings else None

        top, right, bottom, left = location
        face = frame[max(top, 0) : max(bottom, 0), max(left, 0) : max(right, 0)]
        if face.size == 0:
            return None

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        resized = cv2.resize(gray, (100, 100), interpolation=cv2.INTER_AREA)
        vector = resized.astype("float32").flatten() / 255.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encoding_from_image(self, image_path: Path) -> np.ndarray | None:
        """Create an encoding from an image file."""
        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Corrupted image skipped: %s", image_path)
            return None
        locations = self.detect_faces(image)
        if not locations:
            return None
        return self.encoding_from_frame(image, locations[0])

    def distance(self, known_encoding: np.ndarray, face_encoding: np.ndarray) -> float:
        """Return a lower-is-better distance between two encodings."""
        if face_recognition:
            return float(face_recognition.face_distance([known_encoding], face_encoding)[0])
        return float(np.linalg.norm(known_encoding - face_encoding))

    def is_match(self, distance: float) -> bool:
        """Return True if distance is close enough to count as a match."""
        if face_recognition:
            return distance <= 0.5
        return distance <= 0.55

    def confidence(self, distance: float) -> float:
        """Convert a distance score into a readable 0-100 confidence value."""
        if face_recognition:
            return max(0.0, min(100.0, (1.0 - distance) * 100.0))
        return max(0.0, min(100.0, (1.0 - distance / 0.9) * 100.0))
