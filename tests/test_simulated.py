import pytest

from focus_assistance.app import Session
from focus_assistance.engine import FocusEngine
from focus_assistance.session_logger import SessionLogger
from focus_assistance.simulated import NullSource, SimulatedPerception, default_scenario


def test_scripted_phases():
    perception = SimulatedPerception()
    assert perception.observe(None, 1.0).ear == pytest.approx(0.34)
    assert perception.observe(None, 7.0).gaze_offset == pytest.approx(0.55)
    assert perception.observe(None, 15.0).phone_confidence == pytest.approx(0.86)
    assert perception.observe(None, 25.0).ear == pytest.approx(0.12)


def test_default_scenario_is_a_closed_loop():
    total = sum(phase.seconds for phase in default_scenario())
    assert total == pytest.approx(34.0)
    assert all(phase.seconds > 0 for phase in default_scenario())


def test_headless_session_logs_alerts(tmp_path):
    log_path = tmp_path / "session.csv"
    logger = SessionLogger(log_path)
    session = Session(
        NullSource(),
        SimulatedPerception(),
        FocusEngine(),
        logger=logger,
        speech=None,
        fps=30,
        virtual_clock=True,
    )
    assert session.run(max_frames=1000) == 0
    logger.close()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1001  # header + 1000 frames
    body = "\n".join(lines[1:])
    assert "Phone detected for 5 seconds. Put it away." in body
    assert "Eyes closed for 10 seconds. Wake up and focus." in body
    assert "Looking away for 5 seconds. Return to your task." in body
