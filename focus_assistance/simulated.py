"""Synthetic frames and scripted signals for demos, screenshots, and tests.

The simulated perception produces exactly the observations the real pipeline
produces, so the engine, HUD, logging, and alerts can be exercised without a
camera or a model. The frame source only draws a simple desk scene for the
preview window; it is not a computer-vision demo in itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from .engine import Observation

__all__ = [
    "NullSource",
    "Phase",
    "SimulatedPerception",
    "SimulatedSource",
    "default_scenario",
]


@dataclass(frozen=True)
class Phase:
    seconds: float
    ear: float = 0.33
    gaze_offset: float = 0.03
    phone_confidence: float = 0.0
    phone_area: float = 0.0
    face_present: bool = True


def default_scenario() -> tuple[Phase, ...]:
    """A 34-second loop: focus, look away, phone, drowsy, focus."""
    return (
        Phase(6.0, ear=0.34),
        Phase(6.0, ear=0.33, gaze_offset=0.55),
        Phase(7.0, ear=0.33, phone_confidence=0.86, phone_area=0.030),
        Phase(12.0, ear=0.12),
        Phase(3.0, ear=0.35),
    )


class SimulatedPerception:
    """Returns scripted observations indexed by a virtual clock."""

    def __init__(
        self,
        scenario: tuple[Phase, ...] = default_scenario(),
        fps: float = 30.0,
    ) -> None:
        self._scenario = tuple(scenario)
        self._fps = fps
        self._boundaries: list[float] = []
        elapsed = 0.0
        for phase in self._scenario:
            elapsed += phase.seconds
            self._boundaries.append(elapsed)
        if not self._boundaries:
            raise ValueError("scenario must contain at least one phase")

    def _observation_at(self, now: float) -> Observation:
        cycle = self._boundaries[-1]
        t = max(0.0, now) % cycle
        index = len(self._scenario) - 1
        for i, boundary in enumerate(self._boundaries):
            if t < boundary:
                index = i
                break
        phase = self._scenario[index]
        phone_box = (
            (0.71, 0.59, 0.80, 0.82)
            if phase.phone_confidence >= 0.45 and phase.phone_area >= 0.006
            else None
        )
        return Observation(
            face_present=phase.face_present,
            ear=phase.ear,
            gaze_offset=phase.gaze_offset,
            phone_confidence=phase.phone_confidence,
            phone_area=phase.phone_area,
            phone_box=phone_box,
            face_box=(0.34, 0.22, 0.66, 0.62),
            eye_box=(0.40, 0.41, 0.60, 0.48),
            eye_contrast=18.0 if phase.ear < 0.22 else 40.0,
        )

    def observe(self, frame=None, now: float = 0.0) -> Observation:
        return self._observation_at(now)

    def observe_none(self, now: float = 0.0) -> Observation:
        return self._observation_at(now)

    def release(self) -> None:
        return None


class NullSource:
    """Frame source that has no frames (used with simulated perception)."""

    provides_frames = False

    def sync(self, now: float) -> None:
        return None

    def read(self):
        return None

    def release(self) -> None:
        return None


class SimulatedSource:
    """Draws a minimal desk scene from the current scripted observation."""

    provides_frames = True

    def __init__(
        self,
        perception: SimulatedPerception,
        width: int = 960,
        height: int = 540,
    ) -> None:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - dependency check
            raise RuntimeError("numpy is required for the simulated preview") from exc
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - dependency check
            raise RuntimeError("opencv is required for the simulated preview") from exc

        self._np = np
        self._cv2 = cv2
        self._perception = perception
        self._width = width
        self._height = height
        self._observation = Observation(face_present=False)
        self._frame = np.zeros((height, width, 3), dtype=np.uint8)

    def sync(self, now: float) -> None:
        self._observation = self._perception.observe_none(now)

    def read(self):
        self._draw()
        return self._frame

    def release(self) -> None:
        return None

    def _draw(self) -> None:
        cv2 = self._cv2
        width, height = self._width, self._height
        frame = self._frame

        frame[:] = (26, 24, 26)
        cv2.rectangle(frame, (0, 0), (width, int(height * 0.74)), (38, 34, 33), -1)
        cv2.rectangle(frame, (0, int(height * 0.74)), (width, height), (52, 43, 38), -1)

        # Shoulders and head, a cheap stand-in for a person at a desk.
        cv2.ellipse(
            frame,
            (int(width * 0.5), int(height * 1.04)),
            (int(width * 0.31), int(height * 0.30)),
            0,
            0,
            360,
            (72, 68, 78),
            -1,
        )
        cx, cy = int(width * 0.5), int(height * 0.42)
        cv2.ellipse(
            frame,
            (cx, cy),
            (int(width * 0.115), int(height * 0.155)),
            0,
            0,
            360,
            (212, 176, 148),
            -1,
        )
        cv2.ellipse(
            frame,
            (cx, int(cy - height * 0.055)),
            (int(width * 0.120), int(height * 0.080)),
            0,
            180,
            360,
            (46, 38, 44),
            -1,
        )

        eye_y = int(cy + height * 0.018)
        left = (int(width * 0.445), eye_y)
        right = (int(width * 0.555), eye_y)
        closed = self._observation.ear is not None and self._observation.ear < 0.20
        if closed:
            cv2.line(frame, (left[0] - 13, eye_y), (left[0] + 13, eye_y), (24, 24, 24), 3)
            cv2.line(frame, (right[0] - 13, eye_y), (right[0] + 13, eye_y), (24, 24, 24), 3)
        else:
            gaze = 0.0 if self._observation.gaze_offset is None else self._observation.gaze_offset
            offset = int(gaze * 7)
            for ex, ey in (left, right):
                cv2.circle(frame, (ex, ey), 10, (245, 245, 245), -1)
                cv2.circle(frame, (ex + offset, ey), 4, (24, 24, 24), -1)

        if self._observation.phone_confidence >= 0.45 and self._observation.phone_area >= 0.006:
            px = int(width * 0.72)
            py = int(height * 0.60)
            pw = int(width * 0.075)
            ph = int(height * 0.21)
            cv2.rectangle(frame, (px, py), (px + pw, py + ph), (18, 18, 22), -1)
            cv2.rectangle(
                frame,
                (px + 7, py + 12),
                (px + pw - 7, py + ph - 12),
                (220, 190, 120),
                -1,
            )
            cv2.rectangle(
                frame,
                (px, py),
                (px + pw, py + ph),
                (90, 90, 100),
                2,
            )
