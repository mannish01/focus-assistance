"""On-screen HUD for the Focus Assistance preview window."""

from __future__ import annotations

import cv2

from .engine import MESSAGES, Distraction, EngineOutput, FocusState, Observation

__all__ = ["draw_debug_eyes", "draw_hud", "reason_label"]

PANEL = (16, 18, 22)
BORDER = (62, 66, 76)
TEXT = (238, 240, 242)
MUTED = (150, 156, 168)
FOCUS = (90, 210, 120)
ALERT = (90, 90, 245)
WARN = (90, 185, 255)
GREEN = (80, 255, 80)


def reason_label(reason: Distraction) -> str:
    return {
        Distraction.NO_FACE: "No face detected",
        Distraction.EYES_CLOSED: "Eyes closed",
        Distraction.LOOKING_AWAY: "Looking away",
        Distraction.PHONE: "Phone detected",
    }.get(reason, reason.value)


def _put(
    image,
    text: str,
    org: tuple[int, int],
    *,
    scale: float = 0.55,
    color=TEXT,
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _put_right(
    image,
    text: str,
    right: int,
    y: int,
    *,
    scale: float = 0.5,
    color=MUTED,
    thickness: int = 1,
) -> None:
    (width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    _put(image, text, (right - width, y), scale=scale, color=color, thickness=thickness)


def _panel(image, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.64) -> None:
    height, width = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = image[y1:y2, x1:x2]
    tint = roi.copy()
    tint[:] = PANEL
    roi[:] = cv2.addWeighted(tint, alpha, roi, 1.0 - alpha, 0)
    cv2.rectangle(image, (x1, y1), (x2, y2), BORDER, 1)


def _bar(
    image,
    x: int,
    y: int,
    width: int,
    height: int,
    fraction: float,
    color,
) -> None:
    fraction = max(0.0, min(1.0, fraction))
    cv2.rectangle(image, (x, y), (x + width, y + height), (44, 47, 55), -1)
    filled = round(width * fraction)
    if filled > 0:
        cv2.rectangle(image, (x, y), (x + filled, y + height), color, -1)


def _draw_box(
    image,
    box: tuple[float, float, float, float] | None,
    width: int,
    height: int,
    *,
    color=GREEN,
    thickness: int = 3,
    label: str | None = None,
) -> None:
    """Draw a normalized (x1, y1, x2, y2) box, optionally with a label."""

    if box is None:
        return
    x1 = max(0, min(width - 1, round(box[0] * width)))
    y1 = max(0, min(height - 1, round(box[1] * height)))
    x2 = max(0, min(width - 1, round(box[2] * width)))
    y2 = max(0, min(height - 1, round(box[3] * height)))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if not label:
        return
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    label_y = y1 - text_h - 12 if y1 > text_h + 20 else y2 + 10
    label_y = max(0, min(height - text_h - 8, label_y))
    cv2.rectangle(
        image,
        (x1, label_y),
        (x1 + text_w + 14, label_y + text_h + 8),
        color,
        -1,
    )
    cv2.putText(
        image,
        label,
        (x1 + 7, label_y + text_h + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )


def draw_debug_eyes(
    frame,
    observation: Observation,
    eye_closed_threshold: float,
) -> None:
    """Bake a magnified eye crop and EAR/limit into the main frame."""

    if observation.eye_box is None:
        return
    height, width = frame.shape[:2]
    x1 = max(0, min(width - 1, round(observation.eye_box[0] * width)))
    y1 = max(0, min(height - 1, round(observation.eye_box[1] * height)))
    x2 = max(0, min(width - 1, round(observation.eye_box[2] * width)))
    y2 = max(0, min(height - 1, round(observation.eye_box[3] * height)))
    pad_x = max(10, int((x2 - x1) * 1.5))
    pad_y = max(10, int((y2 - y1) * 1.5))
    x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    x2, y2 = min(width, x2 + pad_x), min(height, y2 + pad_y)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return

    panel_w = min(320, max(200, width // 3))
    panel_h = max(120, int(panel_w * 0.56))
    px = max(8, width - panel_w - 16)
    py = 100
    _panel(frame, px - 8, py - 26, px + panel_w + 8, py + panel_h + 36, alpha=0.80)
    frame[py : py + panel_h, px : px + panel_w] = cv2.resize(
        crop, (panel_w, panel_h), interpolation=cv2.INTER_CUBIC
    )
    cv2.rectangle(frame, (px, py), (px + panel_w, py + panel_h), GREEN, 2)
    _put(frame, "EYES (debug)", (px + 8, py + 20), scale=0.45, color=GREEN)
    if observation.ear is not None:
        label = f"EAR {observation.ear:.2f} / limit {eye_closed_threshold:.2f}"
    else:
        label = f"EAR -- / limit {eye_closed_threshold:.2f}"
    _put_right(frame, label, px + panel_w - 8, py + panel_h - 24, scale=0.42, color=TEXT)
    if observation.eye_contrast is not None:
        _put(
            frame,
            f"contrast {observation.eye_contrast:.0f}",
            (px + 8, py + panel_h - 10),
            scale=0.42,
            color=MUTED,
        )
    _draw_box(frame, observation.eye_box, width, height, thickness=2, label="EYES")


def draw_hud(
    frame,
    observation: Observation,
    output: EngineOutput,
    *,
    fps: float = 0.0,
    muted: bool = False,
    paused: bool = False,
    eye_closed_threshold: float = 0.22,
    phone_confidence_threshold: float = 0.45,
    phone_min_area: float = 0.006,
) -> None:
    """Draw the focus HUD in place. Expects a mutable BGR image."""
    height, width = frame.shape[:2]

    # Status chip, top left.
    _panel(frame, 18, 18, 268, 96)
    distracted = output.state is FocusState.DISTRACTED
    dot_color = ALERT if distracted else FOCUS
    cv2.circle(frame, (46, 48), 11, dot_color, -1)
    cv2.circle(frame, (46, 48), 11, (250, 250, 250), 1)
    _put(
        frame,
        "FOCUS LOST" if distracted else "FOCUS",
        (70, 52),
        scale=0.68,
        color=dot_color,
        thickness=2,
    )
    if distracted:
        subtitle = reason_label(output.reasons[0]) if output.reasons else "Attention lapsed"
        if len(output.reasons) > 1:
            subtitle += f" +{len(output.reasons) - 1}"
        _put(frame, subtitle, (70, 80), scale=0.45, color=MUTED)
    else:
        _put(frame, "signals look good", (70, 80), scale=0.45, color=MUTED)

    # Identity and FPS, top right.
    _put_right(frame, "Focus Assistance", width - 22, 40, scale=0.52)
    _put_right(
        frame,
        f"{fps:4.1f} fps" if fps > 0 else "fps --",
        width - 22,
        68,
        scale=0.45,
    )

    # Signal bars, bottom left.
    panel_y2 = height - 20
    _panel(frame, 18, panel_y2 - 140, 372, panel_y2)
    _put(frame, "SIGNALS", (36, panel_y2 - 116), scale=0.44, color=MUTED)

    ear = observation.ear if observation.ear is not None else 0.0
    eye_fraction = max(0.0, min(1.0, (ear - 0.05) / 0.35))
    eye_color = FOCUS if observation.ear is not None and observation.ear >= 0.22 else ALERT
    _put(frame, "Eyes", (36, panel_y2 - 88), scale=0.46)
    _bar(frame, 112, panel_y2 - 96, 186, 10, eye_fraction, eye_color)
    if observation.ear is not None:
        _put_right(
            frame,
            f"{observation.ear:.2f} / {eye_closed_threshold:.2f}",
            356,
            panel_y2 - 84,
            scale=0.42,
            color=MUTED,
        )

    gaze = abs(observation.gaze_offset) if observation.gaze_offset is not None else 0.0
    gaze_fraction = 1.0 - min(1.0, gaze / 0.6)
    _put(frame, "Gaze", (36, panel_y2 - 54), scale=0.46)
    _bar(frame, 112, panel_y2 - 62, 186, 10, gaze_fraction, WARN if gaze > 0.22 else FOCUS)
    _put_right(frame, f"{gaze:.2f}", 356, panel_y2 - 50, scale=0.42, color=MUTED)

    phone_fraction = (
        observation.phone_confidence
        if observation.phone_confidence >= 0.45 and observation.phone_area >= 0.006
        else 0.0
    )
    _put(frame, "Phone", (36, panel_y2 - 20), scale=0.46)
    _bar(frame, 112, panel_y2 - 28, 186, 10, phone_fraction, ALERT if phone_fraction else MUTED)

    # Alert banner, upper centre.
    if distracted:
        message = (
            MESSAGES.get(output.reasons[0], "Return to your task.")
            if output.reasons
            else "Return to your task."
        )
        banner_w = min(640, max(380, width - 120))
        x1 = (width - banner_w) // 2
        x2 = x1 + banner_w
        _panel(frame, x1, 104, x2, 196, alpha=0.78)
        _put(frame, "FOCUS LOST", (x1 + 22, 138), scale=0.48, color=ALERT, thickness=2)
        _put(frame, message, (x1 + 22, 174), scale=0.72)
        if len(output.reasons) > 1:
            others = " + ".join(reason_label(r) for r in output.reasons[1:3])
            _put(frame, f"Also: {others}", (x1 + 22, 192), scale=0.42, color=MUTED)

    if paused:
        _put_right(frame, "PAUSED", width - 22, 110, scale=0.5, color=WARN, thickness=2)
    if muted:
        _put_right(frame, "MUTED", width - 22, 136, scale=0.45, color=WARN)

    # Keyboard hints, bottom right.
    hint = "M mute   P pause   Q quit"
    if width > 520:
        _put_right(frame, hint, width - 22, height - 26, scale=0.42, color=MUTED)

    # Detection highlights: green box around the phone, and around the eyes
    # (with a thin face outline) when they are closed.
    if (
        observation.phone_box is not None
        and observation.phone_confidence >= phone_confidence_threshold
        and observation.phone_area >= phone_min_area
    ):
        _draw_box(
            frame,
            observation.phone_box,
            width,
            height,
            label=f"PHONE {observation.phone_confidence:.2f}",
        )
    if observation.ear is not None and observation.ear < eye_closed_threshold:
        _draw_box(frame, observation.face_box, width, height, thickness=1)
        _draw_box(
            frame,
            observation.eye_box,
            width,
            height,
            thickness=3,
            label="EYES CLOSED",
        )
