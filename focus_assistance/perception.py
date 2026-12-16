"""Perception: MediaPipe face landmarks + YOLOv8 phone detection."""

from __future__ import annotations

import math
from contextlib import suppress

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


def _largest_face(landmarks_list: list[list[object]]) -> list[object] | None:
    """Pick the largest face when a mirror/photo/second person is in view."""

    best = None
    best_area = 0.0
    for landmarks in landmarks_list:
        xs = [landmarks[index].x for index in (10, 152, 234, 454)]
        ys = [landmarks[index].y for index in (10, 152, 234, 454)]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best = landmarks
    return best


class WebcamPerception:
    """Turns a BGR frame into an :class:`Observation`.

    Face landmarks run every frame. YOLO runs every ``phone_interval`` frames
    (default: every frame) and holds its last answer in between, which keeps
    CPU use reasonable while phone presence is detected well before the
    1.0s debounce expires.
    """

    def __init__(
        self,
        camera: int = 0,
        width: int = 1280,
        height: int = 720,
        model: str = "yolov8n.pt",
        phone_confidence: float = 0.45,
        phone_min_area: float = 0.006,
        phone_interval: int = 1,
    ) -> None:
        try:
            import cv2
            import mediapipe as mp
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("missing dependencies; install with: pip install -e .") from exc

        self._cv2 = cv2
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=3,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._model = YOLO(model)
        self._phone_confidence = 0.0
        self._phone_area = 0.0
        self._phone_box: tuple[float, float, float, float] | None = None
        self._phone_confidence_threshold = phone_confidence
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

    def _boxes(
        self, landmarks
    ) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
        """Return normalized (x1, y1, x2, y2) boxes for the face and eyes."""

        def points(indices: tuple[int, ...]) -> list[tuple[float, float]]:
            return [(landmarks[i].x, landmarks[i].y) for i in indices]

        def box(sample: list[tuple[float, float]]):
            xs = [p[0] for p in sample]
            ys = [p[1] for p in sample]
            return min(xs), min(ys), max(xs), max(ys)

        face_box = box(points((10, 152, 234, 454)))
        eye_box = box(points(LEFT_EYE + RIGHT_EYE))
        return face_box, eye_box

    def _detect_phone(self, frame) -> tuple[float, float, tuple[float, float, float, float] | None]:
        results = self._model.predict(
            frame,
            classes=[PHONE_CLASS],
            conf=self._phone_confidence_threshold,
            verbose=False,
            imgsz=640,
            device="cpu",
        )
        best_confidence = 0.0
        best_area = 0.0
        best_box: tuple[float, float, float, float] | None = None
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
                    best_box = (x1 / width, y1 / height, x2 / width, y2 / height)
        return best_confidence, best_area, best_box

    def _eye_contrast(self, image, box: tuple[float, float, float, float]) -> float:
        """Standard deviation of the eye crop; open eyes have more texture."""

        height, width = image.shape[:2]
        x1 = max(0, min(width - 1, round(box[0] * width)))
        y1 = max(0, min(height - 1, round(box[1] * height)))
        x2 = max(0, min(width - 1, round(box[2] * width)))
        y2 = max(0, min(height - 1, round(box[3] * height)))
        pad_x = max(4, int((x2 - x1) * 0.35))
        pad_y = max(4, int((y2 - y1) * 0.35))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        gray = self._cv2.cvtColor(crop, self._cv2.COLOR_BGR2GRAY)
        return float(gray.std())

    def observe(self, frame, now: float = 0.0) -> Observation:
        if frame is None:
            return Observation(face_present=False)

        image = self._prepare(frame)
        face_landmarks = None
        result = self._mesh.process(self._cv2.cvtColor(image, self._cv2.COLOR_BGR2RGB))
        if result.multi_face_landmarks:
            face_landmarks = _largest_face([face.landmark for face in result.multi_face_landmarks])

        if self._phone_tick % self._phone_interval == 0:
            confidence, area, box = self._detect_phone(image)
            if area >= self._min_area:
                self._phone_confidence = confidence
                self._phone_area = area
                self._phone_box = box
            else:
                self._phone_confidence = 0.0
                self._phone_area = 0.0
                self._phone_box = None
        self._phone_tick += 1

        phone_box = self._phone_box if self._phone_area > 0 else None

        if face_landmarks is None:
            return Observation(
                face_present=False,
                phone_confidence=self._phone_confidence,
                phone_area=self._phone_area,
                phone_box=phone_box,
            )

        left_ear = _eye_aspect_ratio(face_landmarks, LEFT_EYE)
        right_ear = _eye_aspect_ratio(face_landmarks, RIGHT_EYE)
        face_box, eye_box = self._boxes(face_landmarks)
        eye_contrast = self._eye_contrast(image, eye_box)
        return Observation(
            face_present=True,
            ear=min(left_ear, right_ear),
            gaze_offset=_gaze_offset(face_landmarks, image.shape[1], image.shape[0]),
            phone_confidence=self._phone_confidence,
            phone_area=self._phone_area,
            phone_box=phone_box,
            face_box=face_box,
            eye_box=eye_box,
            eye_contrast=eye_contrast,
        )

    def observe_none(self, now: float = 0.0) -> Observation:
        return Observation(face_present=False)

    def release(self) -> None:
        with suppress(Exception):
            self._mesh.close()
