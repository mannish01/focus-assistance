"""Short audible alert for distraction events.

The beep is generated locally (no assets, no network) and played through the
first available Linux/macOS/Windows player. It never blocks the capture loop.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave

__all__ = ["Beep"]

_DEVNULL = subprocess.DEVNULL


def _write_wav(path: str, urgent: bool = False) -> None:
    """Write a beep with fade in/out; urgent is a two-tone wake pattern."""

    rate = 44100
    plan = [(880.0, 0.18)] if not urgent else [(880.0, 0.18), (0.0, 0.12), (660.0, 0.30)]
    frames = bytearray()
    for frequency, duration in plan:
        if frequency == 0.0:
            frames += b"\x00\x00" * int(rate * duration)
            continue
        for index in range(int(rate * duration)):
            t = index / rate
            envelope = min(1.0, t / 0.01, (duration - t) / 0.03)
            value = int(0.45 * 32767 * math.sin(2.0 * math.pi * frequency * t) * max(0.0, envelope))
            frames += struct.pack("<h", value)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))


def _default_player(wav_path: str) -> bool:
    if os.name == "nt":
        try:
            import winsound

            winsound.PlaySound(wav_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            return True
        except Exception:  # noqa: BLE001,S110
            pass
    if sys.platform == "darwin" and shutil.which("afplay"):
        subprocess.Popen(["afplay", wav_path], stdout=_DEVNULL, stderr=_DEVNULL)
        return True
    commands = (
        ["paplay", wav_path],
        ["aplay", "-q", wav_path],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path],
    )
    for command in commands:
        if shutil.which(command[0]):
            subprocess.Popen(command, stdout=_DEVNULL, stderr=_DEVNULL)
            return True
    # Last resort: terminal bell (may be silent in a GUI session).
    sys.stdout.write("\a")
    sys.stdout.flush()
    return False


class Beep:
    """Rate-limited beep triggered by the session loop."""

    def __init__(
        self,
        enabled: bool = True,
        player=None,
        cooldown: float = 0.6,
    ) -> None:
        self._enabled = enabled
        self._player = player or _default_player
        self._cooldown = cooldown
        self._last = 0.0
        self._wav_path: str | None = None
        self._urgent_wav_path: str | None = None

    def play(self, urgent: bool = False) -> None:
        if not self._enabled:
            return
        now = time.monotonic()
        if now - self._last < self._cooldown:
            return
        self._last = now
        try:
            self._player(self._wav(urgent))
        except Exception:  # noqa: BLE001,S110
            pass

    def _wav(self, urgent: bool = False) -> str:
        if urgent:
            if self._urgent_wav_path is None:
                fd, path = tempfile.mkstemp(prefix="focus-beep-", suffix=".wav")
                os.close(fd)
                _write_wav(path, urgent=True)
                self._urgent_wav_path = path
            return self._urgent_wav_path
        if self._wav_path is None:
            fd, path = tempfile.mkstemp(prefix="focus-beep-", suffix=".wav")
            os.close(fd)
            _write_wav(path)
            self._wav_path = path
        return self._wav_path
