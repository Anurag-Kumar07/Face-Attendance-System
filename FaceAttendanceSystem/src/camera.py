"""Camera helpers used by registration and recognition workflows."""

from __future__ import annotations

import logging
from typing import Iterator

import cv2
import numpy as np

from config import CAMERA_INDEX


logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


class Camera:
    """Thin wrapper around OpenCV's VideoCapture."""

    def __init__(self, camera_index: int = CAMERA_INDEX) -> None:
        self.camera_index = camera_index
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        """Open the configured webcam."""
        self.capture = cv2.VideoCapture(self.camera_index)
        if not self.capture.isOpened():
            self.release()
            raise CameraError("Camera unavailable. Please check your webcam.")

    def frames(self) -> Iterator[np.ndarray]:
        """Yield frames until the camera stops or the caller breaks."""
        if self.capture is None:
            self.open()
        assert self.capture is not None
        while True:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                logger.warning("Invalid camera frame skipped")
                continue
            yield frame

    def release(self) -> None:
        """Release the webcam resource."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        cv2.destroyAllWindows()
