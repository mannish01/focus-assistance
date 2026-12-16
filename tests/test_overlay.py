"""Smoke tests that need OpenCV; skipped in lightweight CI."""

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from focus_assistance.engine import (
    Distraction,
    EngineOutput,
    FocusState,
    Observation,
)
from focus_assistance.overlay import draw_hud


def test_draw_hud_distracted_and_focused():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    focused = EngineOutput(state=FocusState.FOCUS, reasons=(), alert=None)
    draw_hud(frame, Observation(face_present=True, ear=0.33, gaze_offset=0.02), focused, fps=29.4)
    assert frame.sum() > 0

    distracted = EngineOutput(
        state=FocusState.DISTRACTED,
        reasons=(Distraction.PHONE,),
        alert=None,
    )
    draw_hud(
        frame,
        Observation(
            face_present=True,
            ear=0.33,
            gaze_offset=0.02,
            phone_confidence=0.8,
            phone_area=0.04,
        ),
        distracted,
        fps=29.4,
        muted=True,
        paused=True,
    )
    assert frame.sum() > 0
