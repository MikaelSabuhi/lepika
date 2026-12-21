"""The words of the SSH link: what counts as an SSH host, the `ssh` commands that open and
reuse one connection to it, and the status line one LePika writes for another to read.

Pure: nothing here runs a command.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from lepika.errors import FriendlyError
from lepika.paths import lepika_home

# Ollama's own port: what an engine URL that names none means.
ENGINE_PORT = 11434
# What a reuse call names as its destination. With the shared connection gone, `ssh` would
# quietly dial the destination itself; `.invalid` never resolves, so it fails instead.
UNDIALABLE = "lepika-link.invalid"
STATUS_SCHEMA = 1

Action = Literal["status", "up", "model-add", "model-list", "model-rm"]

# A host never starts with "-", so `ssh` cannot read one as an option.
_USER_HOST = r"([A-Za-z0-9_][A-Za-z0-9._-]*@)?[A-Za-z0-9][A-Za-z0-9._-]*"
# A port only with the ssh:// prefix: `ssh` reads a bare `host:22` as a host name.
_SSH_TARGET = re.compile(rf"{_USER_HOST}|ssh://{_USER_HOST}(:(?P<port>[0-9]{{1,5}}))?")

# Empty, or one word that sh, bash, zsh, fish and csh all pass on as it is, so a remote
# command needs no quoting. Not with "=" first: zsh expands `=ls` to the path of `ls`.
_REMOTE_WORD = re.compile(r"([A-Za-z0-9._:/@+-][A-Za-z0-9._:/@=+-]*)?")
# A non-interactive session often lacks the folders `lepika` is installed in. `env` sets
# the PATH whichever shell the box logs in with.
_REMOTE_LEPIKA = 'env PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH" lepika'

_OPEN_OPTIONS = (
    "BatchMode=yes",
    # Drops the config's forwards, and any -L given here: LePika adds its own afterwards.
    "ClearAllForwardings=yes",
    "RemoteCommand=none",
    "RequestTTY=no",
    "ForwardAgent=no",
    "ForwardX11=no",
    "PermitLocalCommand=no",
    "ControlPersist=no",
    "ConnectTimeout=10",
    "ServerAliveInterval=15",
    "ServerAliveCountMax=3",
)


def _is_port(number: int) -> bool:
    return 1 <= number <= 65535


def target_kind(target: str) -> Literal["url", "ssh", "other"]:
    """What `lepika connect <target>` was given: an engine's URL, an SSH host or neither."""
    if target.startswith(("http://", "https://")):
        return "url"
    match = _SSH_TARGET.fullmatch(target)
    if match is None:
        return "other"
    port = match["port"]
    return "ssh" if port is None or _is_port(int(port)) else "other"


def socket_path(host: str) -> Path:
    """The shared connection's socket, named after its host so it always says which box
    it reaches."""
    return lepika_home() / f"link-{hashlib.sha256(host.encode()).hexdigest()[:8]}.sock"


def on_box(host: str, command: str) -> str:
    """How a hint says to run `command` on `host`. Never as `ssh <host> <command>`: such a
    session often lacks the folder `lepika` is installed in, which a login has."""
    return f"log in with `ssh {host}`, then run `{command}`"


def engine_unreachable(host: str) -> FriendlyError:
    """What the engine on `host` is when it does not answer through the link."""
    # Never the tunnel's URL: `lepika connect` with it would drop the host from the config.
    return FriendlyError(
        f"The engine on {host} is not answering through SSH.",
        "Run `lepika up` to reopen the link, or `lepika connect --local` to go back to a "
        "local engine.",
    )


def engine_refused(host: str) -> FriendlyError:
    """What the engine on `host` is when it wants a key: the link has none to give."""
    return FriendlyError(
        f"The engine on {host} asks for an API key, which the SSH link doesn't carry.",
        f"To see which engine that is, {on_box(host, 'lepika status')}. Then run `lepika up` "
        "here, or `lepika connect --local` to go back to a local engine.",
    )


def open_argv(host: str) -> list[str]:
    """Open the shared connection: the one call that reads the user's SSH config."""
    options = [word for option in _OPEN_OPTIONS for word in ("-o", option)]
    return ["ssh", "-M", "-S", str(socket_path(host)), "-N", *options, "--", host]


def _reuse(socket: Path, *words: str) -> list[str]:
    return ["ssh", "-F", "none", "-S", str(socket), *words, "--", UNDIALABLE]


def socket_argv(socket: Path, command: Literal["check", "exit"]) -> list[str]:
    """Ask the shared connection behind `socket` whether it is alive, or close it. The
    socket is enough: a link no config names any more has no known host."""
    return _reuse(socket, "-O", command)


def control_argv(host: str, command: Literal["check", "exit"]) -> list[str]:
    """`socket_argv` for the shared connection to `host`."""
    return socket_argv(socket_path(host), command)


def open_sockets() -> list[Path]:
    """Every shared connection's socket file in LePika's home, live or left behind."""
    return sorted(lepika_home().glob("link-*.sock"))


def forward_argv(host: str, local_port: int, remote_port: int) -> list[str]:
    """Add the tunnel to the shared connection, loopback to loopback."""
    tunnel = f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}"
    return _reuse(socket_path(host), "-O", "forward", "-L", tunnel)


def remote_cmd(action: Action, *, ref: str = "", quant: str = "") -> str:
    """The command line that runs one of the box's own `lepika` commands."""
    if not (_REMOTE_WORD.fullmatch(ref) and _REMOTE_WORD.fullmatch(quant)):
        raise FriendlyError(
            "That name has characters LePika can't pass to another machine.",
            "Use letters, digits and . _ : / @ = + - only.",
        )
    match action:
        case "status":
            words = ["status", "--json"]
        case "up":
            words = ["up", "--engine"]
        case "model-add":
            words = ["model", "add"]
            words += ["--quant", quant] if quant else []
            words += ["--", ref] if ref else []
        case "model-list":
            words = ["model", "list"]
        case "model-rm":
            if not ref:
                raise ValueError("model-rm needs a ref")
            words = ["model", "rm", "--", ref]
    return " ".join([_REMOTE_LEPIKA, *words])


def remote_argv(host: str, command: str, *, tty: bool) -> list[str]:
    """Run `command` on the box through the shared connection; `tty` for one the user
    answers on their own terminal."""
    # `-n`: or `ssh` would send the box whatever is waiting on this command's input, such
    # as the rest of the script that runs `lepika`.
    # LogLevel: with a terminal, `ssh` otherwise ends every command with "Shared connection
    # to lepika-link.invalid closed." Its errors still show.
    terminal = ["-t", "-o", "LogLevel=ERROR"] if tty else ["-n", "-T"]
    return [*_reuse(socket_path(host), "-o", "BatchMode=yes", *terminal), command]


@dataclass(frozen=True)
class BoxStatus:
    """What `lepika status --json` says about the machine it runs on."""

    lepika: str
    mode: str  # "express" | "server"
    configured: bool
    engine_kind: str  # "managed" | "hosted" | "remote"
    engine_api: str  # "ollama" | "openai"
    engine_port: int
    engine_installed: bool
    engine_up: bool
    model: str
    gpu: str = ""


class StatusUnreadable(ValueError):
    """Not a status line this LePika understands."""


def describe(status: BoxStatus) -> str:
    """`status` as one line of JSON, for `parse_status` on another machine."""
    payload: dict[str, Any] = {
        "schema": STATUS_SCHEMA,
        "lepika": status.lepika,
        "mode": status.mode,
        "configured": status.configured,
        "engine": {
            "kind": status.engine_kind,
            "api": status.engine_api,
            "port": status.engine_port,
            "installed": status.engine_installed,
            "up": status.engine_up,
        },
        "model": status.model,
    }
    if status.gpu:
        payload["gpu"] = status.gpu
    return json.dumps(payload, separators=(",", ":"))


_T = TypeVar("_T")


def _typed(value: object, kind: type[_T], name: str) -> _T:
    # The exact type: isinstance would take a bool for an int.
    if isinstance(value, kind) and type(value) is kind:
        return value
    raise StatusUnreadable(f"{name} is missing or not a {kind.__name__}")


def _text(value: object, name: str) -> str:
    # Another machine wrote it, and it is printed on this terminal and saved: an escape
    # sequence or a line break must not get that far.
    text = _typed(value, str, name)
    if not text.isprintable():
        raise StatusUnreadable(f"{name} has a control character")
    return text


def parse_status(text: str) -> BoxStatus:
    """Read a status line: the last non-empty line, since a login banner may come first.
    Unknown keys are ignored; anything else unexpected raises StatusUnreadable."""
    lines = text.strip().splitlines()
    try:
        parsed = json.loads(lines[-1] if lines else "")
    except (ValueError, RecursionError) as e:
        raise StatusUnreadable("not JSON") from e
    data = _typed(parsed, dict, "the status")
    # Before the other keys: another schema may not have them.
    if _typed(data.get("schema"), int, "schema") != STATUS_SCHEMA:
        raise StatusUnreadable("another schema")
    engine = _typed(data.get("engine"), dict, "engine")
    port = _typed(engine.get("port"), int, "engine.port")
    if not _is_port(port):
        raise StatusUnreadable("engine.port is out of range")
    return BoxStatus(
        lepika=_text(data.get("lepika"), "lepika"),
        mode=_text(data.get("mode"), "mode"),
        configured=_typed(data.get("configured"), bool, "configured"),
        engine_kind=_text(engine.get("kind"), "engine.kind"),
        engine_api=_text(engine.get("api"), "engine.api"),
        engine_port=port,
        engine_installed=_typed(engine.get("installed"), bool, "engine.installed"),
        engine_up=_typed(engine.get("up"), bool, "engine.up"),
        model=_text(data.get("model"), "model"),
        gpu=_text(data.get("gpu", ""), "gpu"),
    )
