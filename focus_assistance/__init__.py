"""Focus Assistance: a real-time desk focus coach."""

from .engine import Distraction, EngineConfig, FocusEngine, FocusState, Observation

__version__ = "1.0.0"

__all__ = [
    "Distraction",
    "EngineConfig",
    "FocusEngine",
    "FocusState",
    "Observation",
    "__version__",
]
