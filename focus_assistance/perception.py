"""Perception: MediaPipe face landmarks + YOLOv8 phone detection."""

from __future__ import annotations

import math
from typing import Optional

from .engine import Observation

__all__ = ["WebcamPerception"]

# MediaPipe FaceMesh eye contours (six points each), used for eye aspect ratio.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 269)

PHONE_CLASS = 67  # COCO class: cell phone
MAX_SIDE = 1280


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _eye_aspect_ratio(landmarks, indices: tuple[int, ...]) -> float:
    points = [(landmarks[i].x, landmarks[i].y) for i in indices]
    vertical = _distance(points[1], points[2]) + _distance(points[5], points[4])
    horizontal = _distance(points[0], points[3])
    if horizontal == 0:
        return 0.0
    return vertical / (2.0 * horizontal)


def _gaze_offset(landmarks, width: int, height: int) -> float:
    """Horizontal nose offset as a fraction of face width (about -1..1)."""

    def point(index: int) -> tuple[float, float]:
        landmark = landmarks[index]
        return landmark.x * width, landmark.y * height

    nose = point(4)
    left = point(234)
    right = point(454)
    face_width = math.hypot(right[0] - left[0], right[1] - left[1])
    if face_width == 0:
        return 0.0
    center_x = (left[0] + right[0]) / 2.0
    offset = (nose[0] - center_x) / face_width
    return max(-1.0, min(1.0, offset))


class WebcamPerception:
    """Turns a BGR frame into an :class:`Observation`.

    Face landmarks run every frame. YOLO runs every ``phone_interval`` frames
    and holds its last answer in between, which keeps CPU use reasonable while
    phone presence is detected well before the 1.5s debounce expires.
    """

    def __init__(
        self,
        camera: int = 0,
        width: int = 1280,
        height: int = 720,
        model: str = "yolov8n.pt",
        phone_confidence: float = 0.45,
        phone_min_area: float = 0.006,
        phone_interval: int = 2,
    ) -> None:
        try:
            import cv2
            import mediapipe as mp
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "missing dependencies; install with: pip install -e ."
            ) from exc

        self._cv2 = cv2
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._model = YOLO(model)
        self._phone_confidence = 0.0
        self._phone_area = 0.0
        self._phone_interval = max(1, phone_interval)
        self._phone_tick = 0
        self._min_area = phone_min_area

    def _prepare(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, MAX_SIDE / max(width, height))
        if scale < 1.0:
            frame = self._cv2.resize(
                frame,
                (int(width * scale), int(height * scale)),
                interpolation=self._cv2.INTER_AREA,
            )
        return frame

    def _detect_phone(self, frame) -> tuple[float, float]:
        results = self._model.predict(
            frame,
            classes=[PHONE_CLASS],
            conf=self._phone_confidence,
            verbose=False,
            imgsz=640,
            device="cpu",
        )
        best_confidence = 0.0
        best_area = 0.0
        height, width = frame.shape[:2]
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
                area = ((x2 - x1) * (y2 - y1)) / float(height * width)
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_area = area
        return best_confidence, best_area

    def observe(self, frame, now: float = 0.0) -> Observation:
        if frame is None:
            return Observation(face_present=False)

        image = self._prepare(frame)
        face_landmarks = None
        result = self._mesh.process(self._cv2.cvtColor(image, self._cv2.COLOR_BGR2RGB))
        if result.multi_face_landmarks:
            face_landmarks = result.multi_face_landmarks[0].landmark

        if self._phone_tick % self._phone_interval == 0:
            confidence, area = self._detect_phone(image)
            if area >= self._min_area:
                self._phone_confidence = confidence
                self._phone_area = area
            else:
                self._phone_confidence = 0.0
                self._phone_area = 0.0
        self._phone_tick += 1

        if face_landmarks is None:
            return Observation(
                face_present=False,
                phone_confidence=self._phone_confidence,
                phone_area=self._phone_area,
            )

        left_ear = _eye_aspect_ratio(face_landmarks, LEFT_EYE)
        right_ear = _eye_aspect_ratio(face_landmarks, RIGHT_EYE)
        return Observation(
            face_present=True,
            ear=min(left_ear, right_ear),
            gaze_offset=_gaze_offset(
                face_landmarks, image.shape[1], image.shape[0]
            ),
            phone_confidence=self._phone_confidence,
            phone_area=self._phone_area,
        )

    def observe_none(self, now: float = 0.0) -> Observation:
        return Observation(face_present=False)

    def release(self) -> None:
        try:
            self._mesh.close()
        except Exception:
            pass