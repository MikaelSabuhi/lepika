"""The SSH link to another machine's engine: opened, checked, forwarded through, closed,
and used to run that machine's own LePika: its status, its engine's start, its models.

`link` words every `ssh` command; this module runs them.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shlex
import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from rich.markup import escape

from lepika import health, link, models, privacy
from lepika.config import Config, config_path, record_hosted_model
from lepika.errors import FriendlyError
from lepika.log import get_logger, scrub
from lepika.paths import lepika_home, logs_dir
from lepika.system import System
from lepika.ui import UI

# What `ssh` exits with when nothing answers on the control socket.
_NO_LINK = 255
_OPEN_SECONDS = 15
_ANSWER_SECONDS = 5
_CLOSE_SECONDS = 5
# A control command only talks to a local socket; one that takes longer is stuck.
_CONTROL_TIMEOUT = 5.0
_STATUS_TIMEOUT = 20.0
_ENGINE_SECONDS = 30
# What a shell exits with for a command it cannot find, and a CLI for a flag it does not know.
_NOT_FOUND = 127
_USAGE = 2
_INTERRUPTED = 130
# What a socket's address holds on macOS (103 bytes), less the 17 `ssh` adds to the name
# while it creates one.
LONGEST_SOCKET_PATH = 86
# The README's: a fresh machine may have no `uv`, which this script brings.
INSTALL_LINE = (
    "curl -fsSL https://raw.githubusercontent.com/MikaelSabuhi/lepika/main/install.sh | sh"
)
_GPU_NAMES = {"nvidia": "NVIDIA", "apple": "Apple"}


class LinkUnreachable(FriendlyError):
    """The shared connection to a host could not be opened, or broke while in use.

    Its own class because the way out depends on the command, which only the caller knows.
    """


def _ask(host: str, *, sys: System) -> Literal["open", "closed", "unknown"]:
    """What the shared connection to `host` says of itself."""
    return _ask_socket(link.socket_path(host), sys=sys)


def _ask_socket(socket: Path, *, sys: System) -> Literal["open", "closed", "unknown"]:
    """What the shared connection behind `socket` says of itself; "unknown" when nothing
    could be learnt, as from an `ssh` that hangs."""
    if sys.which("ssh") is None:
        return "unknown"
    try:
        result = sys.run(
            link.socket_argv(socket, "check"),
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


@contextlib.contextmanager
def _opening_alone() -> Iterator[None]:
    """Hold LePika's link lock, waiting for another command that does. Two that open a link
    at once would leave the slower one's `ssh` running with nothing to close it."""
    try:
        import fcntl
    except ImportError:
        # Windows, where `refuse_windows` has already ended every command that links.
        yield
        return
    # Released when the file closes, however the block or this process ends.
    with (lepika_home() / "link.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def open_link(host: str, *, sys: System) -> None:
    """Open the shared connection to `host`, unless it is open already. `ensure_link` calls
    this with the link lock held."""
    if len(os.fsencode(link.socket_path(host))) > LONGEST_SOCKET_PATH:
        raise FriendlyError(
            "LePika's folder path is too long for an SSH link.",
            "Set `LEPIKA_HOME` to a shorter path, then run this again.",
        )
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
    """The last non-empty line `ssh` printed after byte `start` of its log, safe to show:
    no token, and no control character, as a ProxyCommand prints there too."""
    log = _ssh_log()
    if not log.exists():
        return ""
    with log.open("rb") as handle:
        handle.seek(start)
        text = handle.read().decode("utf-8", "replace")
    # Before the scrub: a character dropped after it could join the halves of a token.
    plain = ("".join(filter(str.isprintable, line)).strip() for line in text.splitlines())
    lines = [line for line in plain if line]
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
    ended = _close(socket, sys=sys)
    if ended == "stuck":
        raise FriendlyError(
            f"The SSH link to {host} would not close.",
            f"Stop it yourself: `ssh -S {shlex.quote(str(socket))} -O exit {link.UNDIALABLE}`, "
            f"or end the `ssh` process that holds {socket}.",
        )
    if ended == "closed":
        get_logger().info("link.close", host=host)
    return ended == "closed"


def _close(socket: Path, *, sys: System) -> Literal["closed", "gone", "stuck"]:
    """End the shared connection behind `socket`; "gone" when there was none. The file is
    removed only once the connection definitely has ended."""
    state = _ask_socket(socket, sys=sys)
    if state == "closed" or (state == "unknown" and not socket.exists()):
        socket.unlink(missing_ok=True)
        return "gone"
    # Whether this worked is asked below, so a failure here decides nothing.
    with contextlib.suppress(FriendlyError):
        sys.run(link.socket_argv(socket, "exit"), check=False, timeout=_CONTROL_TIMEOUT, log=False)
    # `ssh` answers before it has gone, and removes the socket file as it goes: a link
    # reopened at the same path too soon would lose its new one.
    health.wait_until(lambda: not socket.exists(), _CLOSE_SECONDS, sys=sys)
    if _ask_socket(socket, sys=sys) != "closed":
        return "stuck"
    socket.unlink(missing_ok=True)
    return "closed"


def close_strays(*, keep: str = "", sys: System) -> int:
    """Close every link but the one to `keep`; how many were open. A config edited by hand
    or deleted leaves a link no config names, which holds the port a new one needs.

    Never raises for a link that will not close: the command has its own outcome."""
    if sys.platform() == "win32":
        return 0  # `refuse_windows`: no link was ever opened here
    kept = link.socket_path(keep) if keep else None
    closed = 0
    for socket in link.open_sockets():
        if socket == kept:
            continue
        try:
            ended = _close(socket, sys=sys)
        except OSError:
            ended = "stuck"
        if ended == "stuck":
            get_logger().warning("link.close_failed", socket=socket.name)
        elif ended == "closed":
            get_logger().info("link.close", socket=socket.name)
            closed += 1
    return closed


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


def _ask_its_doctor(host: str) -> str:
    hint = link.on_box(host, "lepika doctor")
    return f"{hint[0].upper()}{hint[1:]}."


def _link_died(host: str, before: int) -> LinkUnreachable:
    """What a command on the box is when its `ssh` lost the link; `before` is the link
    log's size when it started."""
    # Not what that `ssh` printed: it only names the undialable destination.
    return _unreachable(host, _last_line(before) or "the connection closed")


def _not_installed(host: str) -> FriendlyError:
    return FriendlyError(
        f"LePika isn't installed on {host}.",
        f"Install it there: {link.on_box(host, INSTALL_LINE)}.",
    )


def box_status(host: str, *, sys: System) -> link.BoxStatus:
    """What the LePika on `host` says it has, asked over the open link."""
    before = _log_size()
    no_status = FriendlyError(
        f"LePika on {host} could not report its status.",
        _ask_its_doctor(host),
    )
    other_version = FriendlyError(
        f"LePika on {host} is too old or too new for this one.",
        f"Upgrade it there ({link.on_box(host, 'uv tool upgrade lepika')}) "
        "or here (`uv tool upgrade lepika`).",
    )
    argv = link.remote_argv(host, link.remote_cmd("status"), tty=False)
    try:
        result = sys.run(argv, check=False, log=False, timeout=_STATUS_TIMEOUT)
    except FriendlyError as exc:
        raise no_status from exc
    except UnicodeDecodeError as exc:
        raise other_version from exc
    if result.returncode == _NO_LINK:
        raise _link_died(host, before)
    if result.returncode == _NOT_FOUND:
        raise _not_installed(host)
    if result.returncode == _USAGE:
        raise other_version
    if result.returncode != 0:
        raise no_status
    try:
        return link.parse_status(result.stdout)
    except link.StatusUnreadable as exc:
        raise other_version from exc


def _summary(box: link.BoxStatus) -> str:
    """The box's LePika in a few words; text from another machine, so escaped."""
    parts = [f"LePika {box.lepika}", box.mode.capitalize()]
    if box.gpu not in ("", "none"):
        parts.append(_GPU_NAMES.get(box.gpu, box.gpu))
    return escape(" · ".join(parts))


def _refuse_unusable(host: str, box: link.BoxStatus) -> None:
    """Refuse a box whose engine the link cannot use, before anything is started there."""
    not_set_up = FriendlyError(
        f"LePika isn't set up on {host} yet.",
        f"Set it up there: {link.on_box(host, 'lepika')}.",
    )
    if not box.configured:
        raise not_set_up
    # Before the engine's program: a box that only connects elsewhere has none.
    if box.engine_kind != "managed":
        raise FriendlyError(
            f"{host} uses another machine's engine.", "Connect to that machine instead."
        )
    if not box.engine_installed:
        raise not_set_up
    _refuse_vllm(host, box)


def _refuse_vllm(host: str, box: link.BoxStatus) -> None:
    if box.engine_api == "openai":
        raise FriendlyError(
            f"{host} serves {box.model} on vLLM, which the link can't carry yet.",
            f"Pick a GGUF model there: {link.on_box(host, 'lepika model add')}.",
        )


def usable_box(host: str, *, sys: System) -> link.BoxStatus:
    """`box_status`, refused when it says the link can no longer use that machine's engine."""
    box = box_status(host, sys=sys)
    _refuse_unusable(host, box)
    return box


def _call_on_box(host: str, command: str, *, sys: System, ui: UI) -> int:
    """Run `command` on the box, on the user's terminal; the box's own exit code."""
    before = _log_size()
    code = sys.call(link.remote_argv(host, command, tty=ui.interactive()))
    if code == _INTERRUPTED:
        # The user's Ctrl+C, which a pseudo-terminal hands to the box instead of to us.
        raise KeyboardInterrupt
    if code == _NO_LINK:
        raise _link_died(host, before)
    return code


def _start_engine(host: str, *, sys: System, ui: UI) -> None:
    """Have the box's own LePika start its engine."""
    ui.say(f"Starting the engine on {host}…")
    if _call_on_box(host, link.remote_cmd("up"), sys=sys, ui=ui) != 0:
        raise FriendlyError(
            f"{host} could not start its engine.",
            f"See its message above, or {link.on_box(host, 'lepika doctor')}.",
        )


def ensure_link(host: str, local_port: int, *, sys: System, ui: UI) -> link.BoxStatus | None:
    """Have `host`'s engine answering on this machine's `local_port`, started if need be.

    What the box said it has; None when the link was healthy and the box was not asked."""
    with _opening_alone():
        return _ensure_link(host, local_port, sys=sys, ui=ui)


def _ensure_link(host: str, local_port: int, *, sys: System, ui: UI) -> link.BoxStatus | None:
    url = f"http://127.0.0.1:{local_port}"

    def answering() -> bool:
        return health.api_up(url, sys=sys)

    if answering():
        if link.socket_path(host).exists():
            return None
        raise _port_in_use(host, local_port)
    if link_open(host, sys=sys):
        if health.wait_until(answering, _ANSWER_SECONDS, sys=sys):
            return None
        # Alive to its socket but silent: the connection behind it is gone, as after sleep.
        close_link(host, sys=sys)
    open_link(host, sys=sys)
    # Opened by this call from here on, so a failure closes it.
    with closing_on_failure(host, sys=sys):
        box = box_status(host, sys=sys)
        ui.say(f"Checking {host} over SSH… {_summary(box)}")
        _refuse_unusable(host, box)
        if not box.engine_up:
            _start_engine(host, sys=sys, ui=ui)
        forward(host, local_port, box.engine_port, sys=sys)
        if not health.wait_until(answering, _ENGINE_SECONDS, sys=sys):
            raise FriendlyError(
                f"{host}'s engine did not answer within {_ENGINE_SECONDS}s.",
                _ask_its_doctor(host),
            )
    return box


def refuse_windows(
    fix: str = "Use `lepika expose` on that machine and `lepika connect http://…` here.",
    *,
    sys: System,
) -> None:
    """Refuse a Windows machine before anything here runs: the checks on `ssh`'s process,
    and sharing its connection, need POSIX."""
    if sys.platform() == "win32":
        raise FriendlyError("The SSH link isn't available on Windows yet.", fix)


@contextlib.contextmanager
def _offering_the_way_back(host: str) -> Iterator[None]:
    """For a config that names its box: with the box out of reach, the fix must offer a way
    back to an engine here."""
    try:
        yield
    except LinkUnreachable as exc:
        raise FriendlyError(
            exc.problem,
            f"Turn it on and run `lepika up` again, check that `ssh {host}` works without a "
            "prompt, or run `lepika connect --local`.",
        ) from exc


def ensure(cfg: Config, *, sys: System, ui: UI) -> link.BoxStatus | None:
    """`ensure_link` for the machine `cfg` already names, its default model saved when the
    box was asked."""
    refuse_windows("Run `lepika connect --local` to go back to a local engine.", sys=sys)
    with _offering_the_way_back(cfg.engine_host):
        box = ensure_link(cfg.engine_host, cfg.link_port, sys=sys, ui=ui)
    if box is not None:
        record_hosted_model(cfg.engine_host, box.model)
    return box


def _mirror_after_failure(host: str, *, sys: System) -> None:
    """Save the default model `host` has now, if it will say: a command can have changed it
    before it failed. That failure is what the user must see, so one here is dropped."""
    with contextlib.suppress(FriendlyError, OSError):
        record_hosted_model(host, box_status(host, sys=sys).model)


def run_model(
    cfg: Config, action: link.Action, *, ref: str = "", quant: str = "", sys: System, ui: UI
) -> Config:
    """Run one of the box's own model commands on the user's terminal: `cfg` with the
    default model the box has afterwards, which is saved too, also when the command fails.

    `model-add` with no `ref` opens the box's picker. A command that fails there has said
    why, so it only ends this one, with the same exit code; the link stays open.
    """
    host = cfg.engine_host
    # First: it refuses a name that can't be passed on, before any `ssh` runs.
    command = link.remote_cmd(action, ref=ref, quant=quant)
    if action == "model-add" and not ref and not ui.interactive():
        raise models.no_terminal_to_choose()
    box = ensure(cfg, sys=sys, ui=ui)
    with _offering_the_way_back(host):
        full_weights = action == "model-add" and models.uses_vllm(ref)
        if full_weights and (box or box_status(host, sys=sys)).mode == "server":
            raise FriendlyError(
                f"{host} would serve {ref} on vLLM, which the link can't carry yet.",
                "Use a GGUF build: `lepika model add hf.co/<org>/<repo>-GGUF`.",
            )
        ui.say(f"On {host}:")
        try:
            code = _call_on_box(host, command, sys=sys, ui=ui)
        except KeyboardInterrupt:
            _mirror_after_failure(host, sys=sys)
            raise
        if code == _NOT_FOUND:
            raise _not_installed(host)
        if code != 0:
            _mirror_after_failure(host, sys=sys)
            raise SystemExit(code)
        after = box_status(host, sys=sys)
    record_hosted_model(host, after.model)
    # A full-weight repo picked there moves a Server-mode box to vLLM.
    _refuse_vllm(host, after)
    return dataclasses.replace(cfg, model=after.model)
