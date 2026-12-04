from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from lepika import fsio


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_private_creates_the_file_owner_only(tmp_path: Path) -> None:
    path = tmp_path / "secret"
    fsio.write_private(path, "s3cret\n")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600


def test_write_private_replaces_atomically_and_leaves_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("old\n", encoding="utf-8")
    # A temp file an interrupted run left behind is overwritten, not appended to.
    (tmp_path / "config.toml.tmp").write_text("leftover from an older run", encoding="utf-8")
    fsio.write_private(path, "new\n")
    assert path.read_text(encoding="utf-8") == "new\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.toml"]


def test_write_private_keeps_the_old_file_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / ".env"
    fsio.write_private(path, "KEEP=1\n")
    real_fdopen = os.fdopen

    def exploding_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        # Half-write the temp file, then die before it can be renamed into place.
        monkeypatch.setattr(os, "fdopen", real_fdopen)
        with real_fdopen(fd, *args, **kwargs) as handle:
            handle.write("half-written garbage")
        raise OSError("disk full")

    monkeypatch.setattr(os, "fdopen", exploding_fdopen)
    with pytest.raises(OSError, match="disk full"):
        fsio.write_private(path, "NEVER=1\n")
    assert path.read_text(encoding="utf-8") == "KEEP=1\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_private_tightens_a_stale_world_readable_temp_file(tmp_path: Path) -> None:
    """O_TRUNC keeps an existing file's bits: a temp file an interrupted run left
    world-readable would otherwise hand its secret to every user on the box."""
    path = tmp_path / "secret_key"
    tmp = tmp_path / "secret_key.tmp"
    tmp.write_text("leftover", encoding="utf-8")
    os.chmod(tmp, 0o644)
    fsio.write_private(path, "s3cret\n")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert path.read_text(encoding="utf-8") == "s3cret\n"


def test_write_private_does_not_leak_the_file_handle_when_chmod_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fchmod", refuse, raising=False)
    with pytest.raises(OSError, match="chmod refused"):
        fsio.write_private(tmp_path / "config.toml", "s3cret\n")
    assert opened
    assert opened == closed


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_open_private_append_creates_0600(tmp_path: Path) -> None:
    path = tmp_path / "ollama.log"
    with fsio.open_private_append(path) as handle:
        handle.write(b"line\n")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_bytes() == b"line\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_open_private_append_tightens_existing_0664(tmp_path: Path) -> None:
    """An older LePika created its logs under the umask; they are tightened, not kept."""
    path = tmp_path / "openwebui.log"
    path.write_bytes(b"earlier run\n")
    os.chmod(path, 0o664)
    with fsio.open_private_append(path) as handle:
        handle.write(b"this run\n")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # Appended to, never truncated.
    assert path.read_bytes() == b"earlier run\nthis run\n"


def test_open_private_append_keeps_line_endings_as_written(tmp_path: Path) -> None:
    path = tmp_path / "ollama.log"
    with fsio.open_private_append(path) as handle:
        handle.write(b"a\nb\n")
    assert path.read_bytes() == b"a\nb\n"


def test_open_private_append_does_not_leak_the_file_handle_when_chmod_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fchmod", refuse, raising=False)
    with pytest.raises(OSError, match="chmod refused"):
        fsio.open_private_append(tmp_path / "ollama.log")
    assert opened
    assert opened == closed
