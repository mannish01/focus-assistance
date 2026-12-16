import pytest

from focus_assistance.engine import (
    Distraction,
    EngineConfig,
    FocusEngine,
    FocusState,
    Observation,
)


def make_obs(
    *,
    face: bool = True,
    ear: float = 0.33,
    gaze: float = 0.0,
    phone_conf: float = 0.0,
    phone_area: float = 0.0,
    contrast: float | None = None,
) -> Observation:
    return Observation(
        face_present=face,
        ear=ear if face else None,
        gaze_offset=gaze if face else None,
        phone_confidence=phone_conf,
        phone_area=phone_area,
        eye_contrast=contrast,
    )


def make_engine(**overrides) -> FocusEngine:
    """Fast timings for rule tests; the production defaults are 5/5/10s."""

    return FocusEngine(
        EngineConfig(
            eye_closed_seconds=1.2,
            gaze_seconds=2.0,
            phone_seconds=1.0,
            **overrides,
        )
    )


def run(engine: FocusEngine, observation: Observation, seconds: float, step: float = 0.1):
    """Feed an observation for ``seconds``; return the first alert if any."""
    last = None
    first_alert = None
    frames = max(1, round(seconds / step))
    for index in range(frames):
        last = engine.observe(observation, index * step)
        if first_alert is None and last.alert is not None:
            first_alert = last
    return first_alert or last


def test_focused_person_produces_no_alerts():
    engine = make_engine()
    output = run(engine, make_obs(), 10)
    assert output.state is FocusState.FOCUS
    assert output.alert is None
    assert output.reasons == ()


def test_eyes_closed_alerts_after_debounce():
    engine = make_engine()
    output = run(engine, make_obs(ear=0.12), 1.6)
    assert output.alert is not None
    assert output.alert.distraction is Distraction.EYES_CLOSED
    assert output.alert.message == "Sleeping detected for 10 seconds. Wake him up."


def test_eye_open_before_debounce_does_not_alert():
    engine = make_engine()
    for index in range(10):  # 1.0s closed
        engine.observe(make_obs(ear=0.12), index * 0.1)
    output = engine.observe(make_obs(ear=0.40), 1.0)
    assert output.alert is None
    for index in range(1, 30):
        output = engine.observe(make_obs(ear=0.40), index * 0.1)
    assert output.state is FocusState.FOCUS
    assert output.alert is None


def test_phone_detection_alerts_after_debounce():
    engine = make_engine()
    output = run(engine, make_obs(phone_conf=0.9, phone_area=0.05), 1.6)
    assert output.alert is not None
    assert output.alert.distraction is Distraction.PHONE
    assert output.alert.message == "Phone detected for 5 seconds. Put it away."


def test_small_phone_like_box_is_ignored():
    engine = make_engine()
    output = run(engine, make_obs(phone_conf=0.99, phone_area=0.001), 3.0)
    assert output.alert is None
    assert output.state is FocusState.FOCUS


def test_low_phone_confidence_is_ignored():
    engine = make_engine()
    output = run(engine, make_obs(phone_conf=0.2, phone_area=0.2), 3.0)
    assert output.alert is None


def test_looking_away_alerts_after_debounce():
    engine = make_engine()
    output = run(engine, make_obs(gaze=0.5), 2.2)
    assert output.alert is not None
    assert output.alert.distraction is Distraction.LOOKING_AWAY
    assert output.alert.message == "Looking away for 5 seconds. Return to your task."


def test_no_face_alerts_after_debounce():
    engine = make_engine()
    output = run(engine, make_obs(face=False), 3.2)
    assert output.alert is not None
    assert output.alert.distraction is Distraction.NO_FACE
    assert output.alert.message == "Step back into the camera."


def test_phone_wins_when_several_signals_are_active():
    engine = make_engine()
    output = run(engine, make_obs(ear=0.10, gaze=0.6, phone_conf=0.9, phone_area=0.05), 3.0)
    assert output.alert is not None
    assert output.alert.distraction is Distraction.PHONE
    assert Distraction.EYES_CLOSED in output.reasons
    assert Distraction.LOOKING_AWAY in output.reasons


def test_cooldown_suppresses_repeat_alerts():
    engine = make_engine(alert_cooldown=10.0)
    first = run(engine, make_obs(ear=0.12), 2.0)
    assert first.alert is not None

    # Eyes reopen, then close again well inside the cooldown.
    engine.observe(make_obs(ear=0.40), 2.0)
    second = run(engine, make_obs(ear=0.12), 5.0)
    assert second.state is FocusState.DISTRACTED
    assert second.alert is None
    assert second.suppressed is True


def test_rate_limit_caps_alerts_per_minute():
    engine = make_engine(alert_cooldown=0.0, max_alerts_per_minute=2)
    alerts = 0
    for index in range(600):
        now = index * 0.1
        if (index // 20) % 2 == 0:
            observation = make_obs(phone_conf=0.9, phone_area=0.05)
        else:
            observation = make_obs(ear=0.12)
        output = engine.observe(observation, now)
        if output.alert is not None:
            alerts += 1
    assert alerts == 2


def test_reset_clears_state():
    engine = make_engine()
    run(engine, make_obs(ear=0.12), 2.0)
    engine.reset()
    output = engine.observe(make_obs(ear=0.40, gaze=0.0), 2.5)
    assert output.state is FocusState.FOCUS
    assert output.alert is None


def test_intermittent_eye_closure_does_not_alert():
    engine = make_engine()
    output = None
    for index in range(40):
        ear = 0.12 if index % 4 == 0 else 0.33
        output = engine.observe(make_obs(ear=ear), index * 0.1)
    assert output is not None and output.alert is None


def test_intermittent_gaze_spikes_do_not_alert():
    engine = make_engine()
    output = None
    for index in range(40):
        gaze = 0.55 if index % 4 == 0 else 0.0
        output = engine.observe(make_obs(gaze=gaze), index * 0.1)
    assert output is not None and output.alert is None


def test_low_baseline_closed_eyes_alert():
    engine = make_engine()
    for index in range(30):  # calibrate on a person with a smaller eye aperture
        engine.observe(make_obs(ear=0.24), index * 0.1)
    output = None
    alert = None
    for index in range(20):
        output = engine.observe(make_obs(ear=0.18), 3.0 + index * 0.1)
        if alert is None and output.alert is not None:
            alert = output.alert
    assert alert is not None


def test_eye_contrast_fallback_detects_closed_lids():
    engine = make_engine()
    for index in range(20):  # calibrate open-eye contrast
        engine.observe(make_obs(ear=0.33, contrast=40.0), index * 0.1)
    alert = None
    for index in range(20):
        # EAR stays high (landmark/feed issue) but the eye crop goes flat.
        output = engine.observe(make_obs(ear=0.33, contrast=15.0), 2.0 + index * 0.1)
        if alert is None and output.alert is not None:
            alert = output.alert
    assert alert is not None
    assert alert.distraction is Distraction.EYES_CLOSED


def test_eye_contrast_fallback_catches_mild_closure():
    engine = make_engine()
    for index in range(20):  # calibrate open-eye contrast
        engine.observe(make_obs(ear=0.33, contrast=40.0), index * 0.1)
    alert = None
    for index in range(20):
        # A 22% contrast drop: above the old 25% cutoff, below the new 15%.
        output = engine.observe(make_obs(ear=0.33, contrast=31.0), 2.0 + index * 0.1)
        if alert is None and output.alert is not None:
            alert = output.alert
    assert alert is not None
    assert alert.distraction is Distraction.EYES_CLOSED


def test_default_alarm_delays_are_five_and_ten_seconds():
    config = EngineConfig()
    assert config.phone_seconds == 5.0
    assert config.gaze_seconds == 5.0
    assert config.eye_closed_seconds == 10.0


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        EngineConfig(eye_closed=0.40, eye_open=0.30)
    with pytest.raises(ValueError):
        EngineConfig(gaze_clear=0.30, gaze_turn=0.20)
    with pytest.raises(ValueError):
        EngineConfig(max_alerts_per_minute=0)
