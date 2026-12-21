"""The SSH link to another machine's engine: opened, checked, forwarded through, closed.

`link` words every `ssh` command; this module runs them.
"""

from __future__ import annotations

import contextlib
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from lepika import health, link, privacy
from lepika.config import Config, config_path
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


class LinkUnreachable(FriendlyError):
    """The shared connection to a host could not be opened, or broke while in use.

    Its own class because the way out depends on the command, which only the caller knows.
    """


def _ask(host: str, *, sys: System) -> Literal["open", "closed", "unknown"]:
    """What the shared connection to `host` says of itself; "unknown" when nothing could be
    learnt, as from an `ssh` that hangs."""
    if sys.which("ssh") is None:
        return "unknown"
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
        return "unknown"
    if result.returncode == 0:
        return "open"
    # Negative: a signal ended the check before it could say.
    return "closed" if result.returncode > 0 else "unknown"


def link_open(host: str, *, sys: System) -> bool:
    """Is the shared connection to `host` alive? A closed link is an answer and logs nothing;
    a check that hangs is a failure, and the command runner logs it."""
    return _ask(host, sys=sys) == "open"


def open_link(host: str, *, sys: System) -> None:
    """Open the shared connection to `host`, unless it is open already."""
    if sys.which("ssh") is None:
        raise FriendlyError(
            "SSH isn't installed here.", "Install the OpenSSH client, then run this again."
        )
    state = _ask(host, sys=sys)
    if state == "open":
        return
    if state == "unknown":
        # Replacing it would orphan an `ssh` that may still be running.
        raise _open_failed(host, "its SSH connection is not answering")
    # Left by a connection that died: with it there, `ssh` would connect without sharing.
    link.socket_path(host).unlink(missing_ok=True)
    before = _log_size()
    pid = sys.spawn(link.open_argv(host), env=privacy.base_env("ssh", sys.environ), log=_ssh_log())
    ended: Literal["open", "exited", "waiting"] = "waiting"
    try:
        ended = _wait_open(host, pid, sys=sys)
    finally:
        # However the wait ended, Ctrl+C included: left running, it could still connect later.
        if ended == "waiting":
            with contextlib.suppress(ProcessLookupError, PermissionError):
                sys.signal(pid, signal.SIGTERM)
        if ended != "open" and health.wait_until(
            lambda: _ask(host, sys=sys) == "closed", _CLOSE_SECONDS, sys=sys
        ):
            link.socket_path(host).unlink(missing_ok=True)
    if ended != "open":
        raise _open_failed(host, _last_line(before) or "no answer")
    get_logger().info("link.open", host=host)


def _wait_open(host: str, pid: int, *, sys: System) -> Literal["open", "exited", "waiting"]:
    """Wait for the `ssh` just started as `pid` to connect; "waiting" when time runs out."""
    for _ in range(_OPEN_SECONDS):
        if link_open(host, sys=sys):
            return "open"
        if _exited(pid, sys=sys):
            return "exited"
        sys.sleep(1)
    return "waiting"


def _open_failed(host: str, detail: str) -> FriendlyError:
    # Without `detail`: what `ssh` printed is in link.log.
    get_logger().warning("link.open_failed", host=host)
    return _unreachable(host, detail)


def _unreachable(host: str, detail: str) -> LinkUnreachable:
    return LinkUnreachable(
        f"Could not reach {host} over SSH: {detail}",
        f"Check `ssh {host}` works without a password prompt, then run this again.",
    )


def _exited(pid: int, *, sys: System) -> bool:
    try:
        sys.signal(pid, 0)
    except (ProcessLookupError, PermissionError):
        # Gone, or its number already belongs to someone else's process.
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
    # A command that hung or could not run failed too: the link's own state says why.
    with contextlib.suppress(FriendlyError):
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
    """Close the shared connection to `host`; was one open? Raises when it stays open, or
    will not say."""
    socket = link.socket_path(host)
    state = _ask(host, sys=sys)
    if state == "closed" or (state == "unknown" and not socket.exists()):
        socket.unlink(missing_ok=True)
        return False
    # Whether this worked is asked below, so a failure here decides nothing.
    with contextlib.suppress(FriendlyError):
        sys.run(link.control_argv(host, "exit"), check=False, timeout=_CONTROL_TIMEOUT, log=False)
    # `ssh` answers before it has gone, and removes the socket file as it goes: a link
    # reopened at the same path too soon would lose its new one.
    health.wait_until(lambda: not socket.exists(), _CLOSE_SECONDS, sys=sys)
    if _ask(host, sys=sys) != "closed":
        raise FriendlyError(
            f"The SSH link to {host} would not close.",
            f"Stop it yourself: `ssh -S {socket} -O exit {link.UNDIALABLE}`, "
            f"or end the `ssh` process that holds {socket}.",
        )
    socket.unlink(missing_ok=True)
    get_logger().info("link.close", host=host)
    return True


@contextlib.contextmanager
def closing_on_failure(host: str, *, sys: System) -> Iterator[None]:
    """Close the link to `host` ("" for none) when the block fails, Ctrl+C included.

    The block's own error is what the user sees: a link that will not close is only logged.
    """
    try:
        yield
    except BaseException:
        if host:
            try:
                close_link(host, sys=sys)
            except FriendlyError:
                get_logger().warning("link.close_failed", host=host)
        raise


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


def refuse_windows(
    fix: str = "Use `lepika expose` on that machine and `lepika connect http://…` here.",
    *,
    sys: System,
) -> None:
    """Refuse a Windows machine before anything here runs: the checks on `ssh`'s process,
    and sharing its connection, need POSIX."""
    if sys.platform() == "win32":
        raise FriendlyError("The SSH link isn't available on Windows yet.", fix)


def engine_silent(host: str, again: str) -> FriendlyError:
    """What to say when the link is up and nothing answers behind it; `again` is the
    command to repeat."""
    return FriendlyError(
        f"{host}'s engine isn't answering.",
        f"Start LePika there (`ssh {host} lepika up`), then run `{again}` again.",
    )


def ensure(cfg: Config, *, sys: System) -> None:
    """Have the engine `cfg` reaches over SSH answering, its link reopened if need be."""
    # The config names the box already, so out of reach the fix must offer a way back.
    refuse_windows("Run `lepika connect --local` to go back to a local engine.", sys=sys)
    try:
        answers = ensure_link(cfg.engine_host, cfg.link_port, sys=sys)
    except LinkUnreachable as exc:
        raise FriendlyError(
            exc.problem, "Turn it on and run `lepika up` again, or `lepika connect --local`."
        ) from exc
    if not answers:
        raise engine_silent(cfg.engine_host, "lepika up")
