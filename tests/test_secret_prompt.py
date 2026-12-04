"""`ui.read_secret` in real processes: a real terminal, a piped stdin, no terminal at all.

Each child is the test interpreter. The canary reaches it through argv and is never
printed back: a child reports only booleans and lengths.
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import time
from typing import Any

import pytest

CANARY = "hf_CANARYsecretPROMPTtokenX0123456789"
PROMPT = "Hugging Face token"

pytestmark = pytest.mark.real_subprocess

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminals only")

_NO_TTY_CHILD = """
import sys
from lepika import ui
canary = sys.argv[1]
r = ui.read_secret("Hugging Face token")
rest = sys.stdin.read()
print(f"none={r is None} unread={rest == canary + chr(10)}")
"""


@pytest.mark.parametrize(
    "warnings_env",
    [{}, {"PYTHONWARNINGS": "ignore"}],
    ids=["default-warnings", "warnings-ignored"],
)
def test_a_piped_token_with_no_terminal_is_neither_read_nor_shown(
    warnings_env: dict[str, str],
) -> None:
    """Also with every warning ignored: the refusal must not rest on the warning filter."""
    extra: dict[str, Any] = {} if sys.platform == "win32" else {"start_new_session": True}
    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"} | warnings_env
    done = subprocess.run(
        [sys.executable, "-c", _NO_TTY_CHILD, CANARY],
        input=CANARY + "\n",
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env=env,
        **extra,
    )
    both = done.stdout + done.stderr
    # Booleans only, so a failure never prints the canary.
    shown = CANARY in both
    assert not shown, "the piped token was printed"
    assert done.returncode == 0, done.stderr
    assert done.stdout == "none=True unread=True\n"
    for leak in ("GetPassWarning", "may be echoed", PROMPT):
        assert leak not in both


# The child takes the pty slave as its controlling terminal, then answers the prompt.
# argv: slave path, report fd, mode ("typed" | "piped" | "interrupt").
_PTY_CHILD = """
import fcntl, os, sys, termios
slave_path, report_fd, mode = sys.argv[1], int(sys.argv[2]), sys.argv[3]
fd = os.open(slave_path, os.O_RDWR)
try:
    fcntl.ioctl(fd, termios.TIOCSCTTY, 0)
except OSError:
    pass  # Linux: opening the slave in a new session already made it ours.
from lepika import ui
with os.fdopen(report_fd, "w") as report:
    try:
        answer = ui.read_secret("Hugging Face token")
    except KeyboardInterrupt:
        echo = bool(termios.tcgetattr(fd)[3] & termios.ECHO)
        report.write(f"interrupted echo={echo}")
    else:
        length = None if answer is None else len(answer)
        line = f"ok len={length}"
        if mode == "piped":
            line += f" unread={sys.stdin.read() == 'piped' + chr(10)}"
        report.write(line)
"""


def _read_until(master: int, needle: bytes, seen: bytearray, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while needle not in seen:
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        ready, _, _ = select.select([master], [], [], left)
        if not ready:
            return False
        try:
            chunk = os.read(master, 4096)
        except OSError:
            return False
        if not chunk:
            return False
        seen += chunk
    return True


def _pump_until_exit(proc: subprocess.Popen[bytes], master: int, seen: bytearray) -> None:
    """Read the terminal while the child runs, then whatever it left behind.

    Reading as it goes matters on macOS: a process closing its last pty slave waits
    for the output queue to drain, so a parent that only waits would wait forever.
    """
    deadline = time.monotonic() + 30
    open_ = True
    while open_ and (left := deadline - time.monotonic()) > 0:
        exited = proc.poll() is not None
        ready, _, _ = select.select([master], [], [], min(left, 0.2))
        if ready:
            try:
                chunk = os.read(master, 4096)
            except OSError:  # Linux: EIO once every slave is closed.
                chunk = b""
            seen += chunk
            open_ = bool(chunk)
        elif exited:
            break
    proc.wait(timeout=max(deadline - time.monotonic(), 1))


def _run_on_a_pty(mode: str, keys: bytes) -> tuple[str, bytes]:
    """Run the child on a fresh pty, type `keys` once the prompt shows, and return its
    report and everything the terminal displayed."""
    import pty

    master, slave = pty.openpty()
    slave_path = os.ttyname(slave)
    report_r, report_w = os.pipe()
    stdin: Any = subprocess.PIPE if mode == "piped" else slave
    try:
        proc = subprocess.Popen(
            [sys.executable, "-c", _PTY_CHILD, slave_path, str(report_w), mode],
            stdin=stdin,
            stdout=slave,
            stderr=slave,
            pass_fds=(report_w,),
            start_new_session=True,
        )
    except BaseException:
        for fd in (master, slave, report_r, report_w):
            os.close(fd)
        raise
    os.close(slave)
    os.close(report_w)
    seen = bytearray()
    try:
        if mode == "piped":
            assert proc.stdin is not None
            proc.stdin.write(b"piped\n")
            proc.stdin.close()
        prompted = _read_until(master, f"{PROMPT}: ".encode(), seen, 10)
        assert prompted, "the prompt never showed on the terminal"
        os.write(master, keys)
        _pump_until_exit(proc, master, seen)
        with os.fdopen(report_r, "r") as report:
            report_r = -1
            return report.read(), bytes(seen)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        if report_r != -1:
            os.close(report_r)
        os.close(master)


@posix_only
def test_typed_token_never_shows_on_the_terminal() -> None:
    report, shown = _run_on_a_pty("typed", CANARY.encode() + b"\r")
    echoed = CANARY.encode() in shown
    assert not echoed, "the typed token showed on the terminal"
    assert report == f"ok len={len(CANARY)}"


@posix_only
def test_terminal_is_asked_even_with_stdin_piped() -> None:
    report, shown = _run_on_a_pty("piped", CANARY.encode() + b"\r")
    echoed = CANARY.encode() in shown
    assert not echoed, "the typed token showed on the terminal"
    assert report == f"ok len={len(CANARY)} unread=True"


@posix_only
def test_ctrl_c_restores_echo() -> None:
    report, shown = _run_on_a_pty("interrupt", b"\x03")
    # With echo on, the terminal shows the interrupt as `^C` (ECHOCTL); with echo off
    # it shows nothing. So no `^C` proves echo was off while the user was typing.
    assert b"^C" not in shown, "echo was on when Ctrl-C was typed"
    assert report == "interrupted echo=True"
