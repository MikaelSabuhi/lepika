"""The SSH link to another machine's engine: opened, checked, forwarded through, closed.

`link` words every `ssh` command; this module runs them.
"""

from __future__ import annotations

import contextlib
import signal
from pathlib import Path

from lepika import health, link, privacy
from lepika.config import config_path
from lepika.errors import FriendlyError
from lepika.log import get_logger, scrub
from lepika.paths import logs_dir
from lepika.system import System

# What `ssh` exits with when nothing answers on the control socket.
_NO_LINK = 255
_OPEN_SECONDS = 15
_ANSWER_SECONDS = 5
_CLOSE_SECONDS = 5
# A control command only talks to a local socket; one that takes longer is stuck.
_CONTROL_TIMEOUT = 5.0


def link_open(host: str, *, sys: System) -> bool:
    """Is the shared connection to `host` alive? A probe: a closed link logs nothing."""
    if sys.which("ssh") is None:
        return False
    try:
        result = sys.run(
            link.control_argv(host, "check"),
            check=False,
            timeout=_CONTROL_TIMEOUT,
            log=False,
            # Named as an answer, or the runner would log it as a failed command.
            ok=(0, _NO_LINK),
        )
    except FriendlyError:
        return False
    return result.returncode == 0


def open_link(host: str, *, sys: System) -> None:
    """Open the shared connection to `host`, unless it is open already."""
    if sys.which("ssh") is None:
        raise FriendlyError(
            "SSH isn't installed here.", "Install the OpenSSH client, then run this again."
        )
    if link_open(host, sys=sys):
        return
    # Left by a connection that died: with it there, `ssh` would connect without sharing.
    link.socket_path(host).unlink(missing_ok=True)
    before = _log_size()
    pid = sys.spawn(link.open_argv(host), env=privacy.base_env("ssh", sys.environ), log=_ssh_log())
    opened = False
    try:
        opened = _came_up(host, pid, sys=sys)
    finally:
        # However the wait ended, Ctrl+C included: left running, it could still connect later.
        if not opened:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                sys.signal(pid, signal.SIGTERM)
            link.socket_path(host).unlink(missing_ok=True)
    if not opened:
        raise _unreachable(host, _last_line(before) or "no answer")
    get_logger().info("link.open", host=host)


def _came_up(host: str, pid: int, *, sys: System) -> bool:
    """Wait for the `ssh` just started as `pid` to connect; False once it exits or time is up."""
    for _ in range(_OPEN_SECONDS):
        if link_open(host, sys=sys):
            return True
        if _exited(pid, sys=sys):
            return False
        sys.sleep(1)
    return False


def _unreachable(host: str, detail: str) -> FriendlyError:
    return FriendlyError(
        f"Could not reach {host} over SSH: {detail}",
        f"Check `ssh {host}` works without a password prompt, then run this again.",
    )


def _exited(pid: int, *, sys: System) -> bool:
    try:
        sys.signal(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _ssh_log() -> Path:
    """Where the shared connection's `ssh` prints."""
    return logs_dir() / "link.log"


def _log_size() -> int:
    log = _ssh_log()
    return log.stat().st_size if log.exists() else 0


def _last_line(start: int) -> str:
    """The last non-empty line `ssh` printed after byte `start` of its log, safe to show."""
    log = _ssh_log()
    if not log.exists():
        return ""
    with log.open("rb") as handle:
        handle.seek(start)
        text = handle.read().decode("utf-8", "replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return scrub(lines[-1]) if lines else ""


def forward(host: str, local_port: int, remote_port: int, *, sys: System) -> None:
    """Forward this machine's loopback `local_port` to `remote_port` on `host`."""
    before = _log_size()
    argv = link.forward_argv(host, local_port, remote_port)
    if sys.run(argv, check=False, timeout=_CONTROL_TIMEOUT).returncode == 0:
        return
    if link_open(host, sys=sys):
        raise _port_in_use(host, local_port)
    raise _unreachable(host, _last_line(before) or "the connection closed")


def _port_in_use(host: str, port: int) -> FriendlyError:
    return FriendlyError(
        f"Port {port} is in use here.",
        f"Set link_port in {config_path()} and run `lepika connect {host}` again.",
    )


def close_link(host: str, *, sys: System) -> bool:
    """Close the shared connection to `host`; was one open?"""
    socket = link.socket_path(host)
    was_open = link_open(host, sys=sys)
    if was_open:
        # Stuck, it is logged as such, and without its socket nothing can reuse it.
        with contextlib.suppress(FriendlyError):
            sys.run(
                link.control_argv(host, "exit"), check=False, timeout=_CONTROL_TIMEOUT, log=False
            )
        # `ssh` answers before it has gone, and removes the socket file as it goes: a link
        # reopened at the same path too soon would lose its new one.
        health.wait_until(lambda: not socket.exists(), _CLOSE_SECONDS, sys=sys)
        get_logger().info("link.close", host=host)
    socket.unlink(missing_ok=True)
    return was_open


def ensure_link(
    host: str, local_port: int, *, remote_port: int = link.ENGINE_PORT, sys: System
) -> bool:
    """Have `host`'s engine answering on this machine's `local_port`.

    False when the link is up but the engine behind it stays silent: what to say about
    that is the caller's."""
    url = f"http://127.0.0.1:{local_port}"

    def answering() -> bool:
        return health.api_up(url, sys=sys)

    if answering():
        if link.socket_path(host).exists():
            return True
        raise _port_in_use(host, local_port)
    if not link_open(host, sys=sys):
        open_link(host, sys=sys)
    elif health.wait_until(answering, _ANSWER_SECONDS, sys=sys):
        return True
    else:
        # Alive to its socket but silent: the connection behind it is gone, as after sleep.
        close_link(host, sys=sys)
        open_link(host, sys=sys)
    try:
        forward(host, local_port, remote_port, sys=sys)
    except BaseException:
        # Ctrl+C included: a link without its forward is of no use to anyone.
        close_link(host, sys=sys)
        raise
    return health.wait_until(answering, _ANSWER_SECONDS, sys=sys)
