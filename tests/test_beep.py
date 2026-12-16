import os
import wave

from focus_assistance.beep import Beep


def test_disabled_beep_does_not_play():
    played = []
    beep = Beep(enabled=False, player=played.append)
    beep.play()
    assert played == []


def test_enabled_beep_calls_player_with_wav(tmp_path):
    played = []
    beep = Beep(enabled=True, player=played.append, cooldown=100.0)
    beep.play()
    assert len(played) == 1
    path = played[0]
    assert path.endswith(".wav")
    assert os.path.getsize(path) > 1000
    with wave.open(path, "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 44100
        assert wav.getnframes() > 0


def test_beep_is_rate_limited():
    played = []
    beep = Beep(enabled=True, player=played.append, cooldown=100.0)
    beep.play()
    beep.play()
    assert len(played) == 1
