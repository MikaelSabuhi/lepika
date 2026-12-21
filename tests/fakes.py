"""Shared test doubles: `FakeSystem` and its HTTP answers, `FakeUI`, `FakeBackend`, and
the `Deps` a command is handed when built from them."""

from __future__ import annotations

import contextlib
import dataclasses
import io
import subprocess
import urllib.request
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from lepika import backend, cli, link, models, offline_models, openwebui, proc, ui
from lepika.backend import Backend
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import CommandNotFound, FriendlyError
from lepika.system import Response, System
from lepika.updates import UpdateStep


def _leading(table: Mapping[str, Any], cmd: Sequence[str], default: Any) -> Any:
    """The answer for the first key the command line starts with, in the table's order."""
    line = " ".join(cmd)
    return next((v for k, v in table.items() if line.startswith(k)), default)


def _successive(
    table: Mapping[str, Any], cmd: Sequence[str], default: Any, served: dict[str, int]
) -> Any:
    """`_leading`, where a list answers successive commands in order and its last item
    repeats. `served` counts how often each key has answered."""
    line = " ".join(cmd)
    key = next((k for k in table if line.startswith(k)), None)
    if key is None:
        return default
    found = table[key]
    if not isinstance(found, list):
        return found
    index = served.get(key, 0)
    served[key] = index + 1
    return found[min(index, len(found) - 1)]


class UnansweredURL(BaseException):
    """A test let code open a URL it gave `FakeSystem` no answer for.

    A BaseException for the same reason as the suite's network guard: every opener
    in `src/` sits under an `except Exception` that would read this as `False`.
    """


def _no_url(request: urllib.request.Request) -> Response:
    url = getattr(request, "full_url", request)
    raise UnansweredURL(f"FakeSystem was not given an answer for {url}")


class FakeResponse:
    """What `open_url` hands back: a body read whole, in chunks or line by line, a
    status and headers.

    `body` as bytes is split after each newline when iterated, as an HTTP response
    is; as a list, each item is one line. `fails` is raised once the lines run out —
    a read timeout or a dropped connection, long after the request succeeded.
    `headers` answers `getheader`, by exact name.
    """

    def __init__(
        self,
        body: bytes | Sequence[bytes] = b"",
        *,
        status: int = 200,
        fails: BaseException | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.lines = list(io.BytesIO(body)) if isinstance(body, bytes) else list(body)
        self.status = status
        self.fails = fails
        self.headers = dict(headers or {})
        self.closed = False
        self._read = 0

    def read(self, amt: int | None = None) -> bytes:
        body = b"".join(self.lines)
        if amt is None:
            if self.fails is not None:
                raise self.fails
            return body
        chunk = body[self._read : self._read + amt]
        self._read += len(chunk)
        if not chunk and self.fails is not None:
            raise self.fails
        return chunk

    def getheader(self, name: str) -> str | None:
        return self.headers.get(name)

    def __iter__(self) -> Iterator[bytes]:
        yield from self.lines
        if self.fails is not None:
            raise self.fails

    def __enter__(self) -> FakeResponse:
        # A route that answers every request with this one response serves each its own
        # body, from the start, as a new response would.
        self._read = 0
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True


Answer = Response | BaseException


def routes(
    table: Mapping[str, Answer | Sequence[Answer]],
) -> Callable[[urllib.request.Request], Response]:
    """An `urls` answer for `FakeSystem`: by the request's full URL.

    A value that is an exception is raised (an `HTTPError`, a refused connection);
    a URL the table does not list raises `UnansweredURL`, which no broad except hides.
    A list answers that URL's successive requests in order, and its last item
    repeats: a server that is down and then up, or answering and then gone.
    """
    served: dict[str, int] = {}

    def answer(request: urllib.request.Request) -> Response:
        if request.full_url not in table:
            _no_url(request)
        found = table[request.full_url]
        if isinstance(found, Sequence):
            index = served.get(request.full_url, 0)
            served[request.full_url] = index + 1
            found = found[min(index, len(found) - 1)]
        if isinstance(found, BaseException):
            raise found
        return found

    return answer


class FakeSystem:
    """Implements `lepika.system.System` without touching the machine; records every call.

    `stdout`, `stderr`, `codes` and `raises` answer by the leading words of the argv: a
    matching `run`, `call` or `stream` is recorded, then raises (a timeout, say).
    A `stdout` or `codes` list answers that command's successive runs in order, its last
    item repeating: the same question asked before and after an upgrade.
    A program named in `missing` is not installed for every launcher alike.
    `while_streaming` is handed the argv and cwd of each `stream` while it "runs":
    a working directory the caller stages is often gone once the call returns.
    `while_running` is handed the argv of each `run` the same way, before it returns:
    a test can leave behind what the real command would have written.
    `while_spawning` is handed the argv and log path of each `spawn`, before its pid is
    returned: a test can write what the child would have printed.
    `bindable` answers every port probe alike, or, as a callable, per address and
    port. `writable` answers every `can_write` alike, or, as a callable, per path.
    `signal_errors` is raised, after recording, for a signal sent to that pid.
    `route_address` and `host_addresses` are this machine's addresses, as unfiltered
    as the real ones: by default it has no route and its hostname resolves to nothing.
    Every `which` is recorded in `looked_up`, found or not.
    `platform` and `architecture` describe the machine: Linux on x86_64 by default.
    `locations` answers `head_location` by URL: a Location, None, or an exception to
    raise. A URL it does not list fails the test; every HEAD is recorded in
    `head_requests` with its timeout.
    """

    def __init__(
        self,
        *,
        stdout: dict[str, str | list[str]] | None = None,
        stderr: dict[str, str] | None = None,
        codes: Mapping[str, int | list[int]] | None = None,
        which: dict[str, str] | None = None,
        environ: dict[str, str] | None = None,
        urls: Callable[[urllib.request.Request], Response] = _no_url,
        stream: tuple[int, str] = (0, ""),
        spawn_pid: int = 4242,
        euid: int | None = 1000,
        free: int = 10**12,
        bindable: bool | Callable[[str, int], bool] = True,
        writable: bool | Callable[[Path], bool] = True,
        signal_errors: dict[int, BaseException] | None = None,
        missing: set[str] | None = None,
        ram_bytes: int | None = 16 * 2**30,
        raises: dict[str, BaseException] | None = None,
        while_streaming: Callable[[list[str], Path | None], None] | None = None,
        while_running: Callable[[list[str]], None] | None = None,
        while_spawning: Callable[[list[str], Path], None] | None = None,
        route_address: str | None = None,
        host_addresses: Sequence[str] = (),
        platform: str = "linux",
        architecture: str = "x86_64",
        locations: Mapping[str, str | BaseException | None] | None = None,
    ) -> None:
        self.locations = dict(locations or {})
        self.head_requests: list[tuple[str, float]] = []
        self.platform_tag = platform
        self.machine = architecture
        self.route = route_address
        self.hosts = list(host_addresses)
        self.stdout = stdout or {}
        self.stderr = stderr or {}
        self._outputs_served: dict[str, int] = {}
        self._codes_served: dict[str, int] = {}
        self.while_streaming = while_streaming
        self.while_running = while_running
        self.while_spawning = while_spawning
        self.codes = codes or {}
        self.paths = which or {}
        self.environ: Mapping[str, str] = environ if environ is not None else {}
        self.urls = urls
        self.stream_answer = stream
        self.spawn_pid = spawn_pid
        self.uid = euid
        self.free = free
        self.bindable = bindable
        self.writable = writable
        self.signal_errors = signal_errors or {}
        self.missing = missing or set()
        self.memory = ram_bytes
        self.raises = raises or {}
        self.ran: list[list[str]] = []
        self.ran_kwargs: list[dict[str, Any]] = []
        self.called: list[list[str]] = []
        # The `env` each `call` was given, None where it named none, in step with `called`.
        self.called_env: list[dict[str, str] | None] = []
        self.streamed: list[tuple[list[str], dict[str, Any]]] = []
        self.spawned: list[tuple[list[str], Mapping[str, str], Path]] = []
        self.signals: list[tuple[int, int]] = []
        self.bind_probes: list[tuple[str, int]] = []
        self.write_probes: list[Path] = []
        self.slept: list[float] = []
        self.requested: list[urllib.request.Request] = []
        self.request_timeouts: list[float] = []
        self.browsed: list[str] = []
        self.looked_up: list[str] = []

    def _launch(self, cmd: Sequence[str]) -> None:
        if cmd and cmd[0] in self.missing:
            raise CommandNotFound(cmd[0])

    def _start(self, cmd: Sequence[str]) -> None:
        """`_launch`, then whatever `raises` holds for this command."""
        self._launch(cmd)
        error = _leading(self.raises, cmd, None)
        if error is not None:
            raise error

    def run(
        self,
        cmd: Sequence[str],
        *,
        check: bool = True,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
        log: bool = True,
        ok: Collection[int] = (0,),
    ) -> subprocess.CompletedProcess[str]:
        self.ran.append(list(cmd))
        self.ran_kwargs.append(
            {
                "check": check,
                "env": dict(env) if env is not None else None,
                "timeout": timeout,
                "log": log,
                "ok": ok,
            }
        )
        self._start(cmd)
        if self.while_running is not None:
            self.while_running(list(cmd))
        code = self._code(cmd)
        if check and code not in ok:
            # The same error `proc.run_logged` raises for an unexpected exit code.
            raise FriendlyError(
                f"Command failed: {' '.join(cmd)}",
                f"Details were logged to {proc._log_path()}",
            )
        stderr: str = _leading(self.stderr, cmd, "")
        return subprocess.CompletedProcess(list(cmd), code, stdout=self._output(cmd), stderr=stderr)

    def _output(self, cmd: Sequence[str]) -> str:
        found: str = _successive(self.stdout, cmd, "", self._outputs_served)
        return found

    def _code(self, cmd: Sequence[str]) -> int:
        found: int = _successive(self.codes, cmd, 0, self._codes_served)
        return found

    def call(self, cmd: Sequence[str], *, env: Mapping[str, str] | None = None) -> int:
        self.called.append(list(cmd))
        self.called_env.append(dict(env) if env is not None else None)
        self._start(cmd)
        return self._code(cmd)

    def stream(
        self,
        cmd: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> tuple[int, str]:
        self.streamed.append(
            (list(cmd), {"env": dict(env) if env is not None else None, "cwd": cwd})
        )
        self._start(cmd)
        if self.while_streaming is not None:
            self.while_streaming(list(cmd), cwd)
        return self.stream_answer

    def spawn(self, cmd: Sequence[str], *, env: Mapping[str, str], log: Path) -> int:
        self.spawned.append((list(cmd), dict(env), log))
        self._launch(cmd)
        if self.while_spawning is not None:
            self.while_spawning(list(cmd), log)
        return self.spawn_pid

    def which(self, name: str) -> str | None:
        self.looked_up.append(name)
        return self.paths.get(name)

    def open_url(self, request: urllib.request.Request, *, timeout: float) -> Response:
        self.requested.append(request)
        self.request_timeouts.append(timeout)
        return self.urls(request)

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)

    def signal(self, pid: int, sig: int) -> None:
        self.signals.append((pid, sig))
        error = self.signal_errors.get(pid)
        if error is not None:
            raise error

    def can_bind(self, address: str, port: int) -> bool:
        self.bind_probes.append((address, port))
        if callable(self.bindable):
            return self.bindable(address, port)
        return self.bindable

    def open_browser(self, url: str) -> None:
        self.browsed.append(url)

    def euid(self) -> int | None:
        return self.uid

    def can_write(self, path: Path) -> bool:
        self.write_probes.append(path)
        if callable(self.writable):
            return self.writable(path)
        return self.writable

    def disk_free(self, path: Path) -> int:
        return self.free

    def ram_bytes(self) -> int | None:
        return self.memory

    def route_address(self) -> str | None:
        return self.route

    def host_addresses(self) -> list[str]:
        return list(self.hosts)

    def platform(self) -> str:
        return self.platform_tag

    def architecture(self) -> str:
        return self.machine

    def head_location(self, url: str, *, timeout: float) -> str | None:
        self.head_requests.append((url, timeout))
        if url not in self.locations:
            raise AssertionError(f"unexpected HEAD {url}")
        found = self.locations[url]
        if isinstance(found, BaseException):
            raise found
        return found


# A machine set up with LePika, its engine running and no model picked yet.
BOX = link.BoxStatus(
    lepika="0.4.0",
    mode="express",
    configured=True,
    engine_kind="managed",
    engine_api="ollama",
    engine_port=11434,
    engine_installed=True,
    engine_up=True,
    model="",
    gpu="nvidia",
)


class SshSystem(FakeSystem):
    """A `FakeSystem` whose `ssh` works: it keeps each shared connection it was asked to
    open, with its forward, until it is closed, and runs the other machine's `lepika`.

    `boxes` is what each host's `lepika status --json` says (`BOX` for one not listed);
    its `lepika up --engine` brings the engine up, unless `up_exits` gives the host another
    exit code. Its `lepika model add` and `model rm` change the default model as the real
    ones do, unless `model_exits` gives the host another exit code; with no ref, `model add`
    takes what `picks` says the user picks there, or nothing. A host in `saves_first` has
    changed its default by the time that exit code comes.
    The engine answers on `port` while it is up and the link forwards to the port it is on,
    unless its host is in `silent`.
    A link to a host in `stuck` never closes; one to a host in `unreachable` never opens,
    because its `ssh` exits at once. `webui` is whether OpenWebUI answers.
    """

    def __init__(
        self,
        *,
        silent: Collection[str] = (),
        stuck: Collection[str] = (),
        unreachable: Collection[str] = (),
        up_exits: Mapping[str, int] | None = None,
        model_exits: Mapping[str, int] | None = None,
        picks: Mapping[str, str] | None = None,
        saves_first: Collection[str] = (),
        boxes: Mapping[str, link.BoxStatus] | None = None,
        webui: bool = False,
        port: int = 11436,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("which", {"ssh": "/usr/bin/ssh", "uv": "/usr/bin/uv"})
        super().__init__(**kwargs)
        self.silent = silent
        self.stuck = stuck
        self.unreachable = unreachable
        self.up_exits = dict(up_exits or {})
        self.model_exits = dict(model_exits or {})
        self.picks = dict(picks or {})
        self.saves_first = saves_first
        self.boxes = dict(boxes or {})
        self.webui = webui
        self.port = port
        self.open: dict[str, bool] = {}  # host → does it forward to its engine
        self.urls = self._answer

    def link_up(self, host: str) -> None:
        """A link to `host` an earlier command left open and forwarding."""
        link.socket_path(host).touch()
        self.open[host] = True

    def box(self, host: str) -> link.BoxStatus:
        return self.boxes.get(host, BOX)

    def reboot(self, host: str) -> None:
        """`host` restarted: its link is dead, the socket file still here, its engine down."""
        self.open.pop(host, None)
        self.boxes[host] = dataclasses.replace(self.box(host), engine_up=False)

    def on_box(self) -> list[list[str]]:
        """Every `ssh` that ran a command on the other machine."""
        return [cmd for cmd in self.ssh() if "-M" not in cmd and "-O" not in cmd]

    def ssh(self) -> list[list[str]]:
        """Every `ssh` started, whichever way."""
        started = self.ran + self.called + [cmd for cmd, *_ in self.streamed + self.spawned]
        return [cmd for cmd in started if cmd[0] == "ssh"]

    def opened(self) -> list[str]:
        """The host of every connection opened, in order."""
        return [cmd[-1] for cmd, _, _ in self.spawned if "-M" in cmd]

    def spawn(self, cmd: Sequence[str], *, env: Mapping[str, str], log: Path) -> int:
        pid = super().spawn(cmd, env=env, log=log)
        if cmd[0] == "ssh":
            host = cmd[-1]
            if host in self.unreachable:
                self.signal_errors[pid] = ProcessLookupError()
                return pid
            link.socket_path(host).touch()
            self.open[host] = False
        return pid

    def _code(self, cmd: Sequence[str]) -> int:
        if cmd[0] != "ssh":
            return super()._code(cmd)
        host = self._linked(cmd)
        if host is None:
            return 255
        if cmd[-1] == link.remote_cmd("up"):
            if host in self.up_exits:
                return self.up_exits[host]
            self.boxes[host] = dataclasses.replace(self.box(host), engine_up=True)
        elif " lepika model " in cmd[-1]:
            return self._model(host, cmd[-1])
        elif "forward" in cmd:
            target = f":127.0.0.1:{self.box(host).engine_port}"
            self.open[host] = cmd[cmd.index("-L") + 1].endswith(target)
        elif "exit" in cmd and host not in self.stuck:
            del self.open[host]
            link.socket_path(host).unlink()
        return 0

    def _model(self, host: str, command: str) -> int:
        """Run one of `host`'s own model commands."""
        if host in self.model_exits and host not in self.saves_first:
            return self.model_exits[host]
        words, _, ref = command.partition(" -- ")
        box = self.box(host)
        model = box.model
        if " model add" in words:
            model = ref or self.picks.get(host, model)
        elif " model rm" in words and ref == model:
            model = ""
        api = "openai" if box.mode == "server" and models.uses_vllm(model) else "ollama"
        self.boxes[host] = dataclasses.replace(box, model=model, engine_api=api)
        return self.model_exits.get(host, 0)

    def _linked(self, cmd: Sequence[str]) -> str | None:
        """The host behind the shared connection `cmd` names, while that is open."""
        socket = cmd[cmd.index("-S") + 1]
        return next((h for h in self.open if str(link.socket_path(h)) == socket), None)

    def _output(self, cmd: Sequence[str]) -> str:
        if cmd[0] == "ssh" and cmd[-1] == link.remote_cmd("status"):
            host = self._linked(cmd)
            return "" if host is None else link.describe(self.box(host)) + "\n"
        return super()._output(cmd)

    def _answer(self, request: urllib.request.Request) -> Response:
        url = request.full_url
        if url == f"http://127.0.0.1:{self.port}/api/version":
            up = any(
                there and host not in self.silent and self.box(host).engine_up
                for host, there in self.open.items()
            )
        elif url == "http://127.0.0.1:3000/health":
            up = self.webui
        else:
            _no_url(request)
        if not up:
            raise OSError("connection refused")
        return FakeResponse()


class UnansweredQuestion(BaseException):
    """A test let code ask a question it gave `FakeUI` no answer for.

    A BaseException, not the `EOFError` a terminal-less stdin gives: that would be
    read as "no terminal, take the default", and the test would pass for the wrong
    reason. Nothing in `src/` catches a BaseException.
    """


class FakeUI(ui.UI):
    """The real `UI` with its input side scripted; output still renders through rich.

    `answers` answer `ask` and `confirms` answer `confirm`, in order. A caller's own
    `reader`/`confirm_reader` answers instead, so a reader that asserts on what it was
    handed keeps doing so. `no_terminal` makes every question meet EOF, which the real
    policy in `UI.ask`/`UI.confirm` then handles, and makes `interactive` answer False.
    Every question is recorded in `asked`/`confirmed` with the keywords its reader
    received; one nobody scripted
    raises `UnansweredQuestion`. `secrets` (or a caller's `secret_reader`) answer
    `ask_secret` the same way, each prompt recorded in `secret_prompts`; with
    `no_terminal` there is no echo-free input, so `ask_secret` answers None.
    `progress` draws nothing: it records each bar's label in `progress_labels` and
    every `(completed, total)` report in `reports`.
    """

    def __init__(
        self,
        *,
        answers: Sequence[str] = (),
        confirms: Sequence[bool] = (),
        secrets: Sequence[str | None] = (),
        reader: ui.Reader | None = None,
        confirm_reader: ui.Reader | None = None,
        secret_reader: ui.SecretReader | None = None,
        no_terminal: bool = False,
    ) -> None:
        self.answers = list(answers)
        self.confirms = list(confirms)
        self.secrets = list(secrets)
        self.caller_reader = reader
        self.caller_confirm_reader = confirm_reader
        self.caller_secret_reader = secret_reader
        self.no_terminal = no_terminal
        self.asked: list[tuple[str, dict[str, Any]]] = []
        self.confirmed: list[tuple[str, dict[str, Any]]] = []
        self.secret_prompts: list[str] = []
        self.progress_labels: list[str] = []
        self.reports: list[tuple[int, int]] = []
        super().__init__(
            reader=self._read,
            confirm_reader=self._read_confirm,
            secret_reader=self._read_secret,
        )

    def interactive(self) -> bool:
        return not self.no_terminal

    def _read_secret(self, prompt: str) -> str | None:
        self.secret_prompts.append(prompt)
        if self.no_terminal:
            return None
        if self.caller_secret_reader is not None:
            return self.caller_secret_reader(prompt)
        if not self.secrets:
            raise UnansweredQuestion(f"FakeUI was not given a secret for {prompt!r}")
        return self.secrets.pop(0)

    def _read(self, prompt: str, **kwargs: Any) -> Any:
        self.asked.append((prompt, kwargs))
        if self.no_terminal:
            raise EOFError("stdin is not a terminal")
        if self.caller_reader is not None:
            return self.caller_reader(prompt, **kwargs)
        if not self.answers:
            raise UnansweredQuestion(f"FakeUI was not given an answer for {prompt!r}")
        return self.answers.pop(0)

    def _read_confirm(self, prompt: str, **kwargs: Any) -> Any:
        self.confirmed.append((prompt, kwargs))
        if self.no_terminal:
            raise EOFError("stdin is not a terminal")
        if self.caller_confirm_reader is not None:
            return self.caller_confirm_reader(prompt, **kwargs)
        if not self.confirms:
            raise UnansweredQuestion(f"FakeUI was not given a yes/no for {prompt!r}")
        return self.confirms.pop(0)

    @contextlib.contextmanager
    def progress(self, label: str) -> Iterator[ui.ProgressFn]:
        self.progress_labels.append(label)

        def report(completed: int, total: int) -> None:
            self.reports.append((completed, total))

        yield report


class UnprovidedBackend(BaseException):
    """Code selected a backend for a mode the test gave `Backends` none for.

    A BaseException, like the other refusals here: falling back to a real backend
    would run it over whatever `system.REAL` happens to be.
    """


class FakeBackend:
    """Implements `lepika.backend.Backend` without starting anything; records every call.

    `url`, `was_running`, `steps` and `sections` are what `start`, `stop`, `update`
    and `logs` return; `notes` returns none, `apply_engine_change` says it restarted,
    and `ensure_engine` and `release` do nothing. An `on_<method>` callable replaces
    any of them: it is handed the call's arguments and its result is returned, so a
    test's own fake — and the assertions inside it — keeps running. Without
    `on_start`, the hook runs before the URL is returned, as it does in both real
    backends. Each call is recorded in `started`, `stopped`, `updated`, `logged`,
    `noted`, `engine_changes`, `engines_ensured` or `released`.
    """

    def __init__(
        self,
        *,
        url: str = "http://localhost:3000",
        was_running: bool = True,
        steps: Sequence[UpdateStep] = (),
        sections: Sequence[tuple[str, str]] = (),
        on_start: Callable[..., str] | None = None,
        on_stop: Callable[[Machine, Config], bool] | None = None,
        on_update: Callable[[Machine, Config], list[UpdateStep]] | None = None,
        on_logs: Callable[[int], list[tuple[str, str]]] | None = None,
        on_notes: Callable[[Machine, Config], list[str]] | None = None,
        on_apply_engine_change: Callable[[Machine, Config], bool] | None = None,
        on_ensure_engine: Callable[[Machine, Config], None] | None = None,
        on_release: Callable[[Machine, Config], str | None] | None = None,
    ) -> None:
        self.url = url
        self.was_running = was_running
        self.steps = list(steps)
        self.sections = list(sections)
        self.on_start = on_start
        self.on_stop = on_stop
        self.on_update = on_update
        self.on_logs = on_logs
        self.on_notes = on_notes
        self.on_apply_engine_change = on_apply_engine_change
        self.on_ensure_engine = on_ensure_engine
        self.on_release = on_release
        self.started: list[tuple[Machine, Config, Callable[[], None] | None]] = []
        self.stopped: list[tuple[Machine, Config]] = []
        self.updated: list[tuple[Machine, Config]] = []
        self.logged: list[int] = []
        self.noted: list[tuple[Machine, Config]] = []
        self.engine_changes: list[tuple[Machine, Config]] = []
        self.engines_ensured: list[tuple[Machine, Config]] = []
        self.released: list[tuple[Machine, Config]] = []

    def start(
        self, info: Machine, cfg: Config, after_engine: Callable[[], None] | None = None
    ) -> str:
        self.started.append((info, cfg, after_engine))
        if self.on_start is not None:
            return self.on_start(info, cfg, after_engine=after_engine)
        if after_engine is not None:
            after_engine()
        return self.url

    def stop(self, info: Machine, cfg: Config) -> bool:
        self.stopped.append((info, cfg))
        if self.on_stop is not None:
            return self.on_stop(info, cfg)
        return self.was_running

    def update(self, info: Machine, cfg: Config) -> list[UpdateStep]:
        self.updated.append((info, cfg))
        if self.on_update is not None:
            return self.on_update(info, cfg)
        return list(self.steps)

    def logs(self, lines: int) -> list[tuple[str, str]]:
        self.logged.append(lines)
        if self.on_logs is not None:
            return self.on_logs(lines)
        return list(self.sections)

    def notes(self, info: Machine, cfg: Config) -> list[str]:
        self.noted.append((info, cfg))
        if self.on_notes is not None:
            return self.on_notes(info, cfg)
        return []

    def apply_engine_change(self, info: Machine, cfg: Config) -> bool:
        self.engine_changes.append((info, cfg))
        if self.on_apply_engine_change is not None:
            return self.on_apply_engine_change(info, cfg)
        return True

    def ensure_engine(self, info: Machine, cfg: Config, *, engine_only: bool = False) -> None:
        self.engines_ensured.append((info, cfg))
        if self.on_ensure_engine is not None:
            self.on_ensure_engine(info, cfg)

    def release(self, info: Machine, cfg: Config) -> str | None:
        self.released.append((info, cfg))
        if self.on_release is not None:
            return self.on_release(info, cfg)
        return None


class Backends:
    """A stand-in for `backend.backend_for`: the backend the test gave for the config's mode.

    Every selection is recorded in `selected`, by mode. A mode with no backend raises
    `UnprovidedBackend` rather than reaching a real one.
    """

    def __init__(self, **by_mode: Any) -> None:
        self.by_mode: dict[str, Any] = dict(by_mode)
        self.selected: list[str] = []

    def __call__(self, cfg: Config, *, sys: System | None = None, ui: ui.UI | None = None) -> Any:
        # `sys` and `ui` are optional so this also stands in for `Deps.backends`,
        # which is handed only the config.
        self.selected.append(cfg.mode)
        if cfg.mode not in self.by_mode:
            raise UnprovidedBackend(f"the test gave no backend for {cfg.mode} mode")
        return self.by_mode[cfg.mode]


class UnprovidedMachine(BaseException):
    """Code detected the machine in a test that did not say which machine it is.

    A BaseException, like the other refusals here: a test must never run against a
    machine it did not choose, and no `except Exception` in `src/` may hide that.
    """


def _no_machine() -> Machine:
    raise UnprovidedMachine("the test gave `fakes.deps` no machine")


def deps(
    *,
    sys: FakeSystem | None = None,
    ui: ui.UI | None = None,
    machine: Machine | None = None,
    backends: Callable[[Config], Backend] | None = None,
) -> cli.Deps:
    """The `Deps` a command is handed in a test: `runner.invoke(cli.app, [...], obj=deps())`.

    `sys` and `ui` default to fresh fakes. With no `machine`, detecting one raises
    `UnprovidedMachine`. `backends` defaults to the real backends over this `sys` and
    `ui` — what a command reaches when the test gives no stand-in.
    """
    the_sys = sys if sys is not None else FakeSystem()
    the_ui = ui if ui is not None else FakeUI()

    def real_backends(cfg: Config) -> Backend:
        return backend.backend_for(cfg, sys=the_sys, ui=the_ui)

    return cli.Deps(
        sys=the_sys,
        ui=the_ui,
        machine=_no_machine if machine is None else (lambda: machine),
        backends=real_backends if backends is None else backends,
    )


def offline_models_present(data_dir: Path) -> None:
    """Every model OpenWebUI needs offline, laid out as `hf download --cache-dir` leaves
    it: refs/main naming a commit, and a file for each include pattern under it."""
    for model in offline_models.OFFLINE_MODELS:
        cache = openwebui.cache_dirs(data_dir)[model.cache_var]
        root = cache / ("models--" + model.repo.replace("/", "--"))
        (root / "refs").mkdir(parents=True, exist_ok=True)
        (root / "refs" / "main").write_text("c0ffee")
        for pattern in model.include:
            path = root / "snapshots" / "c0ffee" / pattern.replace("*", "x")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(pattern)
