from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from lepika import log, paths


def _lines(directory: Path | None = None) -> list[dict[str, object]]:
    logs = directory if directory is not None else paths.logs_dir()
    text = (logs / log.LOG_FILE).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_get_logger_writes_json_lines_to_the_log_file(isolated_home: Path) -> None:
    log.get_logger().info("stack.start", mode="server", port=3000)
    entries = _lines()
    assert entries[-1]["event"] == "stack.start"
    assert entries[-1]["mode"] == "server"
    assert entries[-1]["port"] == 3000
    assert "timestamp" in entries[-1]


def test_secret_looking_keys_are_redacted(isolated_home: Path) -> None:
    """A key or token must never land in a log file a user is told to paste into an issue."""
    log.get_logger().info("connect", url="http://gpu-box:11435", key="s3cret", hf_token="hf_x")
    entry = _lines()[-1]
    assert entry["url"] == "http://gpu-box:11435"
    assert entry["key"] == "***"
    assert entry["hf_token"] == "***"
    assert "s3cret" not in (paths.logs_dir() / log.LOG_FILE).read_text()


def test_logger_follows_lepika_home_changes(
    isolated_home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tests (and LEPIKA_HOME users) must not share one cached file handle across homes."""
    log.get_logger().info("first")
    first_home = paths.logs_dir()
    assert _lines(first_home)[-1]["event"] == "first"

    monkeypatch.setenv("LEPIKA_HOME", str(tmp_path / "other-home"))
    log.get_logger().info("second")
    second_home = paths.logs_dir()
    assert second_home != first_home

    assert [e["event"] for e in _lines(second_home)] == ["second"]
    assert [e["event"] for e in _lines(first_home)] == ["first"]


def _text() -> str:
    return (paths.logs_dir() / log.LOG_FILE).read_text(encoding="utf-8")


def test_a_token_inside_free_text_is_scrubbed(isolated_home: Path) -> None:
    """Output written by other programs is logged as-is, so a token is found by its shape."""
    token = "hf_" + "A" * 34
    log.get_logger().warning(
        "proc.stream", cmd=["uv"], output="Error: bad token " + token + " rejected"
    )
    text = _text()
    assert token not in text
    assert _lines()[-1]["output"] == "Error: bad token hf_*** rejected"


def test_a_token_in_a_traceback_is_scrubbed(isolated_home: Path) -> None:
    token = "hf_" + "Z" * 37
    log.get_logger().error(
        "cli.crash",
        error=f"FriendlyError('{token}')",
        traceback=f'Traceback (most recent call last):\n  raise X("{token}")\n',
    )
    text = _text()
    assert token not in text
    assert "hf_***" in text


def test_a_bearer_header_is_scrubbed(isolated_home: Path) -> None:
    log.get_logger().warning("proc.stream", output="Authorization: Bearer abc.def-123")
    assert "abc.def-123" not in _text()
    assert _lines()[-1]["output"] == "Authorization: Bearer ***"


def test_nested_values_are_scrubbed(isolated_home: Path) -> None:
    first, second = "hf_" + "B" * 30, "hf_" + "C" * 30
    log.get_logger().info("proc.run", cmd=["x", "--token=" + first], details={"a": [second]})
    text = _text()
    assert first not in text
    assert second not in text
    entry = _lines()[-1]
    assert entry["cmd"] == ["x", "--token=hf_***"]
    assert entry["details"] == {"a": ["hf_***"]}


def test_a_token_in_a_dict_key_is_scrubbed(isolated_home: Path) -> None:
    token = "hf_" + "D" * 34
    log.get_logger().info("proc.run", details={token: "seen", 3: "kept"})
    assert token not in _text()
    assert _lines()[-1]["details"] == {"hf_***": "seen", "3": "kept"}


def test_scrub_masks_tokens_and_bearers_in_text() -> None:
    token = "hf_" + "E" * 34
    assert log.scrub(f"{token} Authorization: Bearer abcdefgh123") == (
        "hf_*** Authorization: Bearer ***"
    )


def test_short_hf_words_are_left_alone(isolated_home: Path) -> None:
    log.get_logger().info("proc.stream", output="hf_transfer installed")
    assert _lines()[-1]["output"] == "hf_transfer installed"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX mode bits")
def test_the_log_file_is_private(isolated_home: Path) -> None:
    log.get_logger().info("first")
    path = paths.logs_dir() / log.LOG_FILE
    assert stat.S_IMODE(path.stat().st_mode) == 0o600

    path.chmod(0o644)
    log.get_logger().info("second")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "header",
    [
        "Authorization: Bearer  abcdefgh12345",
        "authorization: bearer\tabcdefgh12345",
        "Authorization: Bearer:abcdefgh12345",
    ],
)
def test_every_bearer_spelling_is_scrubbed(isolated_home: Path, header: str) -> None:
    log.get_logger().warning("proc.stream", output=header)
    assert "abcdefgh12345" not in _text()
    assert "***" in _lines()[-1]["output"]  # type: ignore[operator]


def test_prose_about_a_bearer_is_left_alone(isolated_home: Path) -> None:
    log.get_logger().info("note", output="the bearer of news")
    assert _lines()[-1]["output"] == "the bearer of news"


def test_a_failed_chmod_does_not_leak_the_file_handle(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(*args: Any, **kwargs: Any) -> int:
        fd = real_open(*args, **kwargs)
        opened.append(fd)
        return fd

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    def refuse(fd: int, mode: int) -> None:
        raise OSError("chmod refused")

    paths.logs_dir()  # create the directory before the spies go in
    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fchmod", refuse, raising=False)
    with pytest.raises(OSError, match="chmod refused"):
        log._write_line("x")
    assert opened
    assert opened == closed


def test_the_log_has_no_carriage_returns(isolated_home: Path) -> None:
    """One line ending on every OS, so a pasted log reads the same everywhere."""
    log.get_logger().info("first", output="a\nb")
    log.get_logger().info("second")
    assert b"\r" not in (paths.logs_dir() / log.LOG_FILE).read_bytes()
