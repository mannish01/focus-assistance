import pytest

from focus_assistance.perception import LEFT_EYE, _eye_aspect_ratio, _gaze_offset, _largest_face


class Landmark:
    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self.x = x
        self.y = y


def landmarks_with(points: dict[int, tuple[float, float]]) -> list[Landmark]:
    landmarks = [Landmark() for _ in range(500)]
    for index, (x, y) in points.items():
        landmarks[index] = Landmark(x, y)
    return landmarks


def test_eye_aspect_ratio_known_value():
    landmarks = landmarks_with(
        {
            33: (0.0, 0.0),
            160: (0.0, 0.005),
            158: (0.0, -0.005),
            133: (0.04, 0.0),
            153: (0.0, -0.005),
            144: (0.0, 0.005),
        }
    )
    assert _eye_aspect_ratio(landmarks, LEFT_EYE) == pytest.approx(0.25)


def test_largest_face_is_selected():
    small = landmarks_with({10: (0.1, 0.1), 152: (0.2, 0.2), 234: (0.15, 0.3), 454: (0.25, 0.3)})
    large = landmarks_with({10: (0.3, 0.3), 152: (0.8, 0.8), 234: (0.35, 0.9), 454: (0.9, 0.9)})
    assert _largest_face([small, large]) is large
    assert _largest_face([large, small]) is large
    assert _largest_face([]) is None


def test_gaze_offset_is_nose_over_face_width():
    landmarks = landmarks_with({234: (0.4, 0.4), 454: (0.6, 0.4), 4: (0.544, 0.5)})
    assert _gaze_offset(landmarks, 1000, 1000) == pytest.approx(0.22)


def test_gaze_offset_is_clamped():
    landmarks = landmarks_with({234: (0.4, 0.4), 454: (0.6, 0.4), 4: (0.9, 0.5)})
    assert _gaze_offset(landmarks, 1000, 1000) == pytest.approx(1.0)


def test_gaze_offset_handles_degenerate_face_width():
    landmarks = landmarks_with({234: (0.5, 0.5), 454: (0.5, 0.5), 4: (0.6, 0.5)})
    assert _gaze_offset(landmarks, 1000, 1000) == pytest.approx(0.0)
