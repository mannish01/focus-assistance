"""Text-to-speech alerts, kept off the capture loop."""

from __future__ import annotations

import queue
import sys
import threading
from typing import Optional

__all__ = ["Speech"]


class Speech:
    """Speaks alerts on a worker thread so the video loop never blocks.

    If audio hardware or the TTS engine is unavailable, speech disables
    itself and the visual alerts keep working.
    """

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        if enabled:
            self._thread = threading.Thread(
                target=self._worker, name="focus-tts", daemon=True
            )
            self._thread.start()

    def say(self, message: str) -> None:
        if self._enabled:
            self._queue.put(message)

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _worker(self) -> None:
        try:
            import pyttsx3
        except Exception:
            print("Focus Assistance: pyttsx3 not available; audio disabled.", file=sys.stderr)
            self._enabled = False
            return

        engine = None
        while True:
            message = self._queue.get()
            if message is None:
                return
            try:
                if engine is None:
                    engine = pyttsx3.init()
                    try:
                        engine.setProperty("rate", 175)
                    except Exception:
                        pass
                engine.say(message)
                engine.runAndWait()
            except Exception:
                print("Focus Assistance: audio unavailable; visual alerts only.", file=sys.stderr)
                self._enabled = False
                return

    def close(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=1.0)