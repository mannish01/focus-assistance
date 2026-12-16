"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from . import __version__
from .app import Session
from .beep import Beep
from .config import load_config
from .engine import FocusEngine
from .session_logger import SessionLogger
from .speech import Speech

WINDOW_TITLE = "Focus Assistance"

_KEYS = {
    27: "q",
    ord("q"): "q",
    ord("Q"): "q",
    ord("m"): "m",
    ord("M"): "m",
    ord("p"): "p",
    ord("P"): "p",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="focus-assistance",
        description=(
            "Real-time desk focus monitor. Detects a closed face, eyes, looking away, "
            "or phone use and adds a visual + spoken alert."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="run on a scripted synthetic scene instead of a camera",
    )
    parser.add_argument("--headless", action="store_true", help="no preview window")
    parser.add_argument(
        "--max-frames", type=int, default=0, help="stop after N frames (0 = until quit)"
    )
    parser.add_argument("--fps", type=int, default=30, help="capture / demo frame rate")
    parser.add_argument("--width", type=int, default=1280, help="capture width")
    parser.add_argument("--height", type=int, default=720, help="capture height")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model name or path")
    parser.add_argument(
        "--phone-interval", type=int, default=1, help="run YOLO every N frames (1 = every frame)"
    )
    parser.add_argument("--config", type=Path, default=None, help="path to a JSON config")
    parser.add_argument(
        "--log", type=Path, default=Path("session.csv"), help="CSV session log ('-' disables)"
    )
    parser.add_argument("--no-audio", action="store_true", help="disable spoken alerts")
    parser.add_argument("--no-beep", action="store_true", help="disable the alert beep")
    parser.add_argument(
        "--debug-eyes",
        action="store_true",
        help="open a magnified eye view showing the EAR and its limit",
    )
    parser.add_argument(
        "--eye-closed-threshold",
        type=float,
        default=None,
        help="override the eye-closed EAR limit (default: auto, capped at 0.22)",
    )
    parser.add_argument("--screenshot", type=Path, default=None, help="save a HUD screenshot")
    parser.add_argument(
        "--screenshot-at",
        type=float,
        default=11.0,
        help="time at which to save --screenshot",
    )
    parser.add_argument(
        "--list-cameras", action="store_true", help="list openable cameras and exit"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _build_renderer(
    args: argparse.Namespace,
    headless: bool,
    config=None,
    debug_eyes: bool = False,
):
    import cv2

    from .overlay import draw_debug_eyes, draw_hud

    eye_threshold = config.eye_closed if config is not None else 0.22
    phone_confidence = config.phone_confidence if config is not None else 0.45
    phone_min_area = config.phone_min_area if config is not None else 0.006

    if not headless:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    state = {"saved": False}

    def render(frame, observation, output, now, ui):
        draw_hud(
            frame,
            observation,
            output,
            fps=ui["fps"],
            muted=ui["muted"],
            paused=ui["paused"],
            eye_closed_threshold=eye_threshold,
            phone_confidence_threshold=phone_confidence,
            phone_min_area=phone_min_area,
        )
        if not headless and debug_eyes:
            draw_debug_eyes(frame, observation, eye_threshold)
        if not headless:
            cv2.imshow(WINDOW_TITLE, frame)
        if args.screenshot and not state["saved"] and now >= args.screenshot_at:
            cv2.imwrite(str(args.screenshot), frame)
            state["saved"] = True

    def poll_keys() -> str | None:
        if headless:
            return None
        if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return "q"
        return _KEYS.get(cv2.waitKey(1) & 0xFF)

    return render, poll_keys, state


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_cameras:
        from .capture import list_cameras

        cameras = list_cameras()
        if not cameras:
            print("No cameras opened. Check permissions or try another --camera.")
            return 1
        for index, width, height in cameras:
            print(f"camera {index}: {width}x{height}")
        return 0

    try:
        config = load_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        print(f"focus-assistance: {exc}", file=sys.stderr)
        return 2

    if args.eye_closed_threshold is not None:
        config = replace(
            config,
            eye_closed=args.eye_closed_threshold,
            eye_open=max(config.eye_open, args.eye_closed_threshold + 0.05),
        )

    engine = FocusEngine(config)
    logger = SessionLogger(None if str(args.log) == "-" else args.log)
    speech = Speech(enabled=not args.no_audio)

    if args.simulate:
        from .simulated import NullSource, SimulatedPerception, SimulatedSource

        perception = SimulatedPerception(fps=args.fps)
        if args.headless and not args.screenshot:
            source = NullSource()
        else:
            # Keep frames when a screenshot is requested so the HUD can be baked in.
            source = SimulatedSource(perception, width=args.width, height=args.height)
        virtual_clock = True
    else:
        from .capture import WebcamSource
        from .perception import WebcamPerception

        try:
            source = WebcamSource(args.camera, args.width, args.height, args.fps)
            perception = WebcamPerception(
                camera=args.camera,
                width=args.width,
                height=args.height,
                model=args.model,
                phone_confidence=config.phone_confidence,
                phone_min_area=config.phone_min_area,
                phone_interval=args.phone_interval,
            )
        except RuntimeError as exc:
            print(f"focus-assistance: {exc}", file=sys.stderr)
            logger.close()
            speech.close()
            return 2
        virtual_clock = False

    renderer = None
    poll_keys = None
    screenshot_state = {"saved": False}
    if not args.headless or args.screenshot:
        try:
            renderer, poll_keys, screenshot_state = _build_renderer(
                args, args.headless, engine.config, args.debug_eyes
            )
        except ImportError as exc:
            print(f"focus-assistance: {exc}", file=sys.stderr)
            logger.close()
            speech.close()
            source.release()
            perception.release()
            return 2

    mode = "simulated" if args.simulate else f"camera {args.camera}"
    hint = "headless" if args.headless else "press Q in the window to quit"
    print(f"Focus Assistance {__version__} — {mode} — {hint}.", file=sys.stderr)
    beep = Beep(enabled=not args.no_beep)
    try:
        return Session(
            source,
            perception,
            engine,
            logger=logger,
            speech=speech,
            beep=beep,
            fps=args.fps,
            virtual_clock=virtual_clock,
            renderer=renderer,
            poll_keys=poll_keys,
        ).run(max_frames=args.max_frames)
    finally:
        logger.close()
        speech.close()
        source.release()
        perception.release()
        if args.screenshot and not screenshot_state["saved"]:
            print(
                "focus-assistance: screenshot not captured (session ended too early).",
                file=sys.stderr,
            )
