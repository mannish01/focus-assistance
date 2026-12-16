"""The per-frame session loop, independent of OpenCV and the CLI."""

from __future__ import annotations

import time
from typing import Callable, Optional

from .engine import FocusEngine, Observation
from .session_logger import SessionLogger
from .speech import Speech

__all__ = ["Session"]

KeyPoll = Optional[Callable[[], Optional[str]]]
Renderer = Callable[..., None]


class Session:
    """Runs frames through perception, the engine, alerts, and logging.

    The renderer/keyboard hooks are injected so the loop can run headless in
    tests and in CI with no display or camera.
    """

    def __init__(
        self,
        source,
        perception,
        engine: FocusEngine,
        *,
        logger: Optional[SessionLogger] = None,
        speech: Optional[Speech] = None,
        fps: float = 30.0,
        virtual_clock: bool = False,
        renderer: Optional[Renderer] = None,
        poll_keys: KeyPoll = None,
        on_key: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._source = source
        self._perception = perception
        self._engine = engine
        self._logger = logger
        self._speech = speech
        self._fps = fps
        self._virtual_clock = virtual_clock
        self._renderer = renderer
        self._poll_keys = poll_keys
        self._on_key = on_key
        self._virtual_now = 0.0
        self._last_frame_time: Optional[float] = None
        self._missing_frames = 0
        self._running = True
        self._paused = False
        self._muted = False
        self._frames = 0

    @property
    def muted(self) -> bool:
        return self._muted

    def run(self, *, max_frames: int = 0) -> int:
        while self._running:
            if self._paused:
                self._handle_key(self._poll_keys() if self._poll_keys else None)
                time.sleep(0.03)
                continue

            now = self._virtual_now if self._virtual_clock else time.monotonic()
            if not self._virtual_clock:
                if self._last_frame_time is not None:
                    delta = now - self._last_frame_time
                    if delta > 0:
                        instant = 1.0 / delta
                        self._fps = instant if self._fps == 0 else 0.9 * self._fps + 0.1 * instant
                self._last_frame_time = now

            self._source.sync(now)
            frame = self._source.read()

            if frame is None:
                if self._source.provides_frames:
                    self._missing_frames += 1
                    if self._missing_frames >= 90:
                        return 2
                obs = self._perception.observe_none(now)
            else:
                self._missing_frames = 0
                obs = self._perception.observe(frame, now)

            output = self._engine.observe(obs, now)
            alert_text = output.alert.message if output.alert else ""

            if self._logger is not None:
                self._logger.log(
                    timestamp=now,
                    state=output.state,
                    reasons=output.reasons,
                    observation=obs,
                    alert=alert_text,
                    suppressed=output.suppressed,
                    muted=self._muted,
                    fps=self._fps,
                )

            if output.alert is not None and not self._muted and self._speech is not None:
                self._speech.say(output.alert.message)

            if self._renderer is not None and frame is not None:
                self._renderer(
                    frame,
                    obs,
                    output,
                    now,
                    {"fps": self._fps, "muted": self._muted, "paused": self._paused},
                )

            if self._poll_keys is not None:
                self._handle_key(self._poll_keys())

            self._frames += 1
            if max_frames and self._frames >= max_frames:
                break

            if self._virtual_clock:
                self._virtual_now += 1.0 / max(1.0, self._fps)
            else:
                elapsed = time.monotonic() - loop_start
                target = 1.0 / max(1.0, self._fps)
                if elapsed < target:
                    time.sleep(target - elapsed)

        return 0

    def _handle_key(self, key: Optional[str]) -> None:
        if not key:
            return
        if isinstance(key, str) and key in {"q", "Q", "\x1b"}:
            self._running = False
        elif isinstance(key, str) and key in {"m", "M"}:
            self._muted = not self._muted
        elif isinstance(key, str) and key in {"p", "P"}:
            self._paused = not self._paused
        elif self._on_key is not None:
            self._on_key(key)