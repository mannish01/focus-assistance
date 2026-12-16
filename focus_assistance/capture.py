"""Webcam capture."""

from __future__ import annotations

from typing import Any, Optional

__all__ = ["WebcamSource", "list_cameras"]


class WebcamSource:
    """Reads frames from a local camera."""

    provides_frames = True

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - dependency check
            raise RuntimeError("opencv-python is required for the camera") from exc

        self._cv2 = cv2
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"could not open camera {index}. Try another --camera, or check OS camera permissions."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    def sync(self, now: float) -> None:
        return None

    def read(self) -> Optional[Any]:
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        self._cap.release()


def list_cameras(count: int = 5) -> list[tuple[int, int, int]]:
    """Return (index, width, height) for cameras that can open and read a frame."""
    try:
        import cv2
    except ImportError:  # pragma: no cover
        return []

    found: list[tuple[int, int, int]] = []
    for index in range(count):
        cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = cap.read()
        if ok:
            height, width = frame.shape[:2]
            found.append((index, int(width), int(height)))
        cap.release()
    return found