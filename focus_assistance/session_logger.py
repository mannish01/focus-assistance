"""Append-free CSV logging for each session."""

from __future__ import annotations

import csv
from pathlib import Path

from .engine import Distraction, FocusState, Observation

__all__ = ["SessionLogger"]


def _box(value: tuple[float, float, float, float] | None) -> str:
    if value is None:
        return ""
    return ";".join(f"{v:.3f}" for v in value)


class SessionLogger:
    """Writes one CSV row per processed frame."""

    FIELDS = (
        "timestamp",
        "state",
        "reasons",
        "ear",
        "gaze_offset",
        "phone_confidence",
        "phone_area",
        "eye_contrast",
        "face_box",
        "eye_box",
        "alert",
        "suppressed",
        "muted",
        "fps",
    )

    def __init__(self, path: str | Path | None = None) -> None:
        self._file = None
        self._writer: csv.DictWriter | None = None
        if path is None or str(path) == "-":
            return
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        self._file = target.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()

    def log(
        self,
        *,
        timestamp: float,
        state: FocusState,
        reasons: tuple[Distraction, ...],
        observation: Observation,
        alert: str,
        suppressed: bool,
        muted: bool,
        fps: float,
    ) -> None:
        if self._writer is None:
            return
        self._writer.writerow(
            {
                "timestamp": f"{timestamp:.3f}",
                "state": state.value,
                "reasons": "|".join(r.value for r in reasons),
                "ear": "" if observation.ear is None else f"{observation.ear:.4f}",
                "gaze_offset": (
                    "" if observation.gaze_offset is None else f"{observation.gaze_offset:.4f}"
                ),
                "phone_confidence": f"{observation.phone_confidence:.4f}",
                "phone_area": f"{observation.phone_area:.6f}",
                "eye_contrast": (
                    "" if observation.eye_contrast is None else f"{observation.eye_contrast:.2f}"
                ),
                "face_box": _box(observation.face_box),
                "eye_box": _box(observation.eye_box),
                "alert": alert,
                "suppressed": suppressed,
                "muted": muted,
                "fps": f"{fps:.1f}",
            }
        )
        if self._file:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None
