"""Decision logic for Focus Assistance.

This module intentionally has no third-party imports. The focus rules are a
small state machine driven by observations, so they can be unit-tested with a
plain clock and no camera, model, or display.
"""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "MESSAGES",
    "Alert",
    "Distraction",
    "EngineConfig",
    "EngineOutput",
    "FocusEngine",
    "FocusState",
    "Observation",
]


class FocusState(str, Enum):
    FOCUS = "focus"
    DISTRACTED = "distracted"


class Distraction(str, Enum):
    NO_FACE = "no_face"
    EYES_CLOSED = "eyes_closed"
    LOOKING_AWAY = "looking_away"
    PHONE = "phone"


MESSAGES = {
    Distraction.NO_FACE: "Step back into the camera.",
    Distraction.EYES_CLOSED: "Sleeping detected for 10 seconds. Wake him up.",
    Distraction.LOOKING_AWAY: "Looking away for 5 seconds. Return to your task.",
    Distraction.PHONE: "Phone detected for 5 seconds. Put it away.",
}

# More actionable issues get the first word when several are true at once.
_PRIORITY = (
    Distraction.PHONE,
    Distraction.EYES_CLOSED,
    Distraction.LOOKING_AWAY,
    Distraction.NO_FACE,
)

# Maps a distraction to the EngineConfig field that holds its delay, in seconds.
_REQUIRED_FIELD = {
    Distraction.NO_FACE: "no_face_seconds",
    Distraction.EYES_CLOSED: "eye_closed_seconds",
    Distraction.LOOKING_AWAY: "gaze_seconds",
    Distraction.PHONE: "phone_seconds",
}


@dataclass(frozen=True)
class EngineConfig:
    """Thresholds and debounce times for the focus rules.

    Eye aspect ratio (EAR) measures how open the eyes are. It is roughly
    0.25-0.35 when a person is awake and drops below ~0.20 when their eyes
    close, so the two thresholds here add hysteresis instead of flipping on a
    single noisy frame.
    """

    eye_open: float = 0.28
    eye_closed: float = 0.22
    eye_closed_seconds: float = 10.0

    gaze_turn: float = 0.22
    gaze_clear: float = 0.14
    gaze_seconds: float = 5.0

    phone_confidence: float = 0.45
    phone_min_area: float = 0.006  # fraction of the frame a phone box must cover
    phone_seconds: float = 5.0

    no_face_seconds: float = 3.0

    alert_cooldown: float = 10.0
    max_alerts_per_minute: int = 6

    def __post_init__(self) -> None:
        if not 0 < self.eye_closed < self.eye_open <= 1:
            raise ValueError("expected 0 < eye_closed < eye_open <= 1")
        if self.gaze_clear >= self.gaze_turn:
            raise ValueError("gaze_clear must be smaller than gaze_turn")
        if self.phone_confidence < 0 or self.phone_confidence > 1:
            raise ValueError("phone_confidence must be between 0 and 1")
        if self.phone_min_area < 0:
            raise ValueError("phone_min_area cannot be negative")
        for name in (
            "eye_closed_seconds",
            "gaze_seconds",
            "phone_seconds",
            "no_face_seconds",
            "alert_cooldown",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.max_alerts_per_minute < 1:
            raise ValueError("max_alerts_per_minute must be at least 1")


@dataclass(frozen=True)
class Observation:
    """Everything the perception layer knows about the current frame."""

    face_present: bool
    ear: float | None = None
    gaze_offset: float | None = None  # -1..1, nose offset across the face
    phone_confidence: float = 0.0
    phone_area: float = 0.0  # fraction of frame area covered by the phone box
    phone_box: tuple[float, float, float, float] | None = None
    face_box: tuple[float, float, float, float] | None = None
    eye_box: tuple[float, float, float, float] | None = None
    eye_contrast: float | None = None


@dataclass(frozen=True)
class Alert:
    distraction: Distraction
    message: str
    timestamp: float


@dataclass(frozen=True)
class EngineOutput:
    state: FocusState
    reasons: tuple[Distraction, ...]
    alert: Alert | None = None
    suppressed: bool = False


class FocusEngine:
    """Turns observations into a focus state and occasional alerts.

    Each distraction needs to be visible continuously for a few seconds before
    it counts, which keeps a blink, a passing hand, or a momentary detection
    from producing noise. Once fired, the same distraction waits for a cooldown
    before it can nag again, and the whole session is rate-limited.
    """

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._armed: dict[Distraction, float] = {}
        self._last_alert: dict[Distraction, float] = {}
        self._alerts: deque[float] = deque()
        self._eyes_closed = False
        self._looking_away = False
        self._ear_window: deque[tuple[float, float]] = deque()
        self._gaze_window: deque[tuple[float, float]] = deque()
        self._open_ears: deque[tuple[float, float]] = deque()
        self._open_contrast: deque[tuple[float, float]] = deque()
        self._contrast_window: deque[tuple[float, float]] = deque()
        self._contrast_closed = False
        self.state = FocusState.FOCUS

    def reset(self) -> None:
        """Clear all timers and latches (e.g. after a camera reconnect)."""
        self._armed.clear()
        self._last_alert.clear()
        self._alerts.clear()
        self._eyes_closed = False
        self._looking_away = False
        self._ear_window.clear()
        self._gaze_window.clear()
        self._open_ears.clear()
        self._open_contrast.clear()
        self._contrast_window.clear()
        self._contrast_closed = False
        self.state = FocusState.FOCUS

    def observe(self, observation: Observation, now: float) -> EngineOutput:
        cfg = self.config

        if not observation.face_present:
            # Leaving the frame invalidates eye/gaze history; the no-face
            # signal takes over until the face returns.
            self._ear_window.clear()
            self._gaze_window.clear()
            self._open_ears.clear()
            self._open_contrast.clear()
            self._contrast_window.clear()
            self._eyes_closed = False
            self._looking_away = False
            self._contrast_closed = False
        else:
            ear_closed = self._eyes_closed
            if observation.ear is not None:
                if observation.ear >= cfg.eye_open:
                    self._open_ears.append((observation.ear, now))
                    self._prune(self._open_ears, now, 5.0)
                baseline = cfg.eye_open
                if len(self._open_ears) >= 3:
                    baseline = statistics.median(value for value, _ in self._open_ears)
                # Personalize the closed threshold: people with naturally
                # smaller eyes should not need an unusually deep closure.
                threshold = min(cfg.eye_closed, max(0.10, baseline * 0.80))
                self._ear_window.append((1.0 if observation.ear < threshold else 0.0, now))
                self._prune(self._ear_window, now, 0.6)
                ear_closed = self._ratio(self._ear_window) >= 0.5

            # Fallback for feeds where the eyelid landmarks do not move: a
            # closed eye has less texture/contrast in the eye crop than an
            # open one. Calibrated against the user's own open-eye contrast.
            contrast_closed = self._contrast_closed
            if observation.eye_contrast is not None:
                if observation.ear is None or observation.ear >= cfg.eye_closed:
                    self._open_contrast.append((observation.eye_contrast, now))
                    self._prune(self._open_contrast, now, 5.0)
                baseline = None
                if len(self._open_contrast) >= 3:
                    baseline = statistics.median(value for value, _ in self._open_contrast)
                if baseline is not None:
                    self._contrast_window.append(
                        (1.0 if observation.eye_contrast < baseline * 0.85 else 0.0, now)
                    )
                    self._prune(self._contrast_window, now, 0.6)
                    contrast_closed = self._ratio(self._contrast_window) >= 0.5

            self._eyes_closed = ear_closed or contrast_closed
            self._contrast_closed = contrast_closed

            if observation.gaze_offset is not None:
                magnitude = abs(observation.gaze_offset)
                self._gaze_window.append((1.0 if magnitude >= cfg.gaze_turn else 0.0, now))
                self._prune(self._gaze_window, now, 0.6)
                self._looking_away = self._ratio(self._gaze_window) >= 0.5

        active = {
            Distraction.NO_FACE: not observation.face_present,
            Distraction.EYES_CLOSED: self._eyes_closed,
            Distraction.LOOKING_AWAY: self._looking_away,
            Distraction.PHONE: (
                observation.phone_confidence >= cfg.phone_confidence
                and observation.phone_area >= cfg.phone_min_area
            ),
        }

        durations: dict[Distraction, float] = {}
        for reason, is_active in active.items():
            if is_active:
                start = self._armed.get(reason)
                if start is None:
                    start = now
                    self._armed[reason] = start
                durations[reason] = now - start
            else:
                self._armed.pop(reason, None)
                durations[reason] = 0.0

        reasons = tuple(reason for reason in _PRIORITY if durations[reason] > 0)

        # Warn at half the alert delay so the HUD reacts early but the voice
        # prompt still waits for sustained evidence.
        self.state = (
            FocusState.DISTRACTED
            if any(durations[r] >= self._required(r) * 0.5 for r in reasons)
            else FocusState.FOCUS
        )

        alert: Alert | None = None
        suppressed = False
        for reason in _PRIORITY:
            if durations[reason] < self._required(reason):
                continue
            if now - self._last_alert.get(reason, float("-inf")) < cfg.alert_cooldown:
                suppressed = True
                continue
            if self._rate_limited(now):
                suppressed = True
                continue
            alert = Alert(reason, MESSAGES[reason], now)
            self._last_alert[reason] = now
            self._alerts.append(now)
            break

        return EngineOutput(self.state, reasons, alert, suppressed)

    def _required(self, reason: Distraction) -> float:
        return float(getattr(self.config, _REQUIRED_FIELD[reason]))

    @staticmethod
    def _ratio(window: deque[tuple[float, float]]) -> float:
        if not window:
            return 0.0
        return sum(value for value, _ in window) / len(window)

    @staticmethod
    def _prune(window: deque[tuple[float, float]], now: float, seconds: float) -> None:
        while window and now - window[0][1] > seconds:
            window.popleft()

    def _rate_limited(self, now: float) -> bool:
        cutoff = now - 60.0
        while self._alerts and self._alerts[0] < cutoff:
            self._alerts.popleft()
        return len(self._alerts) >= self.config.max_alerts_per_minute
