import pytest

from focus_assistance.cli import main


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "focus-assistance" in capsys.readouterr().out.lower()


def test_simulated_headless_writes_log(tmp_path):
    log_path = tmp_path / "session.csv"
    code = main(
        [
            "--simulate",
            "--headless",
            "--max-frames",
            "900",
            "--log",
            str(log_path),
            "--no-audio",
        ]
    )
    assert code == 0
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 901  # header + 900 frames
    assert "Phone detected for 5 seconds. Put it away." in log_path.read_text(encoding="utf-8")


def test_bad_config_returns_two(tmp_path):
    bad = tmp_path / "config.json"
    bad.write_text('{"not_a_real_setting": 1}', encoding="utf-8")
    assert main(["--simulate", "--headless", "--max-frames", "1", "--config", str(bad)]) == 2
