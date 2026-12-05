"""Writing files that hold secrets: privately, atomically, from the first byte."""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO


def write_private(path: Path, text: str) -> None:
    """Atomically replace `path` with `text`, mode 0600 from the first byte.

    The mode is set when the temp file is created, not chmod'ed once the secret is
    already on disk under the process umask, and `fchmod` also tightens a stale
    temp file an interrupted run left world-readable, which `O_TRUNC` alone would
    keep. The rename means a write that dies halfway leaves the old file intact.
    """
    tmp = path.with_name(path.name + ".tmp")
    # O_BINARY: the text layer already writes the platform's line endings, and the
    # CRT's own translation on top would turn them into "\r\r\n".
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(tmp, flags, 0o600)
    # Windows has fchmod from 3.13, where it only toggles the read-only flag: harmless.
    if hasattr(os, "fchmod"):
        try:
            os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
    # Not guarded above: a failing fdopen closes the fd itself, so closing it again
    # could close a descriptor another thread was just handed.
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)


def open_private_append(path: Path) -> BinaryIO:
    """Open `path` to append bytes, mode 0600 from the first byte.

    For logs that hold what other programs printed: a failed command's output, model
    names, a prompt in an error. An existing log an older LePika created under the
    umask is tightened too. Bytes mode: what is written lands on disk as given, with
    no line-ending translation on Windows.
    """
    # Opened through `open` rather than `os.fdopen`, so the handle keeps the path as
    # its name.
    return open(path, "ab", opener=_private_opener)


def _private_opener(name: str, flags: int) -> int:
    fd = os.open(name, flags | getattr(os, "O_BINARY", 0), 0o600)
    # Windows has fchmod from 3.13, where it only toggles the read-only flag: harmless.
    if hasattr(os, "fchmod"):
        try:
            os.fchmod(fd, 0o600)
        except BaseException:
            os.close(fd)
            raise
    return fd
