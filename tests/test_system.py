"""The `System` boundary: the real effects it wraps, and the fake that stands in for it."""

from __future__ import annotations

import http.server
import inspect
import io
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from conftest import REAL_OPENER_OPEN, REAL_URLOPEN, RealNetworkCall
from fakes import FakeResponse, FakeSystem, UnansweredURL, routes

from lepika import privacy, proc, system
from lepika.errors import CommandNotFound, FriendlyError
from lepika.system import REAL, RealSystem, System

_METHODS = (
    "run",
    "call",
    "stream",
    "spawn",
    "which",
    "open_url",
    "sleep",
    "signal",
    "can_bind",
    "open_browser",
    "euid",
    "can_write",
    "disk_free",
    "ram_bytes",
    "route_address",
    "host_addresses",
    "platform",
    "architecture",
    "head_location",
)


def _shape(func: Any) -> list[tuple[str, Any, Any]]:
    # Annotations are strings under `from __future__ import annotations`, and how
    # they print differs between interpreters: names, kinds and defaults are what
    # a caller depends on.
    return [(p.name, p.kind, p.default) for p in inspect.signature(func).parameters.values()]


def test_real_and_fake_system_match_the_protocol_signatures() -> None:
    declared = {
        name
        for name, value in vars(System).items()
        if not name.startswith("_") and (callable(value) or isinstance(value, property))
    } | set(System.__annotations__)
    assert declared == {*_METHODS, "environ"}
    assert isinstance(vars(System)["environ"], property)
    for name in _METHODS:
        expected = _shape(getattr(System, name))
        assert _shape(getattr(RealSystem, name)) == expected, name
        assert _shape(getattr(FakeSystem, name)) == expected, name
    assert isinstance(REAL, System)
    assert isinstance(FakeSystem(), System)


def test_real_system_run_call_and_stream_go_through_proc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[str, list[str], dict[str, Any]]] = []
    done = subprocess.CompletedProcess(["x"], 3, stdout="out", stderr="")

    def run_logged(cmd: list[str], **kwargs: Any) -> Any:
        seen.append(("run", list(cmd), kwargs))
        return done

    def call(cmd: list[str], **kwargs: Any) -> int:
        seen.append(("call", list(cmd), kwargs))
        return 7

    def stream(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        seen.append(("stream", list(cmd), kwargs))
        return 1, "tail"

    monkeypatch.setattr(proc, "run_logged", run_logged)
    monkeypatch.setattr(proc, "call", call)
    monkeypatch.setattr(proc, "stream", stream)

    monkeypatch.setattr(os, "environ", {"PATH": "/bin", "HF_TOKEN": "t"})
    env = {"A": "1"}
    assert (
        REAL.run(["systemctl", "is-active"], check=False, env=env, timeout=5, log=False, ok=(0, 3))
        is done
    )
    assert REAL.call(["sudo", "true"]) == 7
    assert REAL.call(["sudo", "true"], env=env) == 7
    assert REAL.stream(["hf", "download"], env=env, cwd=tmp_path) == (1, "tail")
    # Every environment comes from `privacy`: an explicit one as given, none as the
    # shell's with its tokens stripped.
    assert seen == [
        (
            "run",
            ["systemctl", "is-active"],
            {"check": False, "env": env, "timeout": 5, "log": False, "ok": (0, 3)},
        ),
        ("call", ["sudo", "true"], {"env": {"PATH": "/bin"}}),
        ("call", ["sudo", "true"], {"env": env}),
        ("stream", ["hf", "download"], {"env": env, "cwd": tmp_path}),
    ]


class FakePopen:
    """Records how a child was started and the handle it was given."""

    def __init__(self, pid: int = 4321, error: BaseException | None = None) -> None:
        self.pid = pid
        self.error = error
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, cmd: list[str], **kwargs: Any) -> FakePopen:
        self.calls.append((list(cmd), dict(kwargs)))
        if self.error is not None:
            raise self.error
        return self


def _current_detach() -> dict[str, Any]:
    return system._detach_kwargs("windows" if os.name == "nt" else "posix")


def test_spawn_returns_the_pid_and_appends_output_to_the_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "ollama.log"
    log.write_bytes(b"earlier run\n")
    popen = FakePopen(pid=4321)
    monkeypatch.setattr(subprocess, "Popen", popen)

    pid = REAL.spawn(["ollama", "serve"], env={"OLLAMA_HOST": "127.0.0.1"}, log=log)

    assert pid == 4321
    cmd, kwargs = popen.calls[0]
    assert cmd == ["ollama", "serve"]
    # The caller's environment, with what `privacy` forces for Ollama laid over it.
    assert kwargs["env"] == {"OLLAMA_HOST": "127.0.0.1", "OLLAMA_NO_CLOUD": "1"}
    handle = kwargs["stdout"]
    assert kwargs["stderr"] is handle
    assert isinstance(handle, io.BufferedWriter)
    assert Path(handle.name) == log
    assert handle.mode == "ab"
    detach = _current_detach()
    assert {k: kwargs[k] for k in detach} == detach
    assert set(kwargs) == {"stdin", "stdout", "stderr", "env", *detach}
    # Appended to, never truncated: the previous run's output is still there.
    assert log.read_bytes() == b"earlier run\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_spawn_log_is_private(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A child's log can hold prompts, model names and what failed: owner-only, and an
    older LePika's world-readable log is tightened."""
    monkeypatch.setattr(subprocess, "Popen", FakePopen())
    fresh = tmp_path / "ollama.log"
    REAL.spawn(["ollama", "serve"], env={}, log=fresh)
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o600

    older = tmp_path / "openwebui.log"
    older.write_bytes(b"earlier run\n")
    older.chmod(0o644)
    REAL.spawn(["ollama", "serve"], env={}, log=older)
    assert stat.S_IMODE(older.stat().st_mode) == 0o600


def test_a_spawned_child_gets_no_stdin(tmp_path: Path) -> None:
    """A detached child must not hold the input of the terminal that started it."""
    popen = FakePopen()
    system._spawn_with(popen, ["ollama", "serve"], env={}, log=tmp_path / "ollama.log")
    _, kwargs = popen.calls[0]
    assert kwargs.get("stdin") is subprocess.DEVNULL


def test_spawn_closes_its_own_copy_of_the_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    popen = FakePopen()
    monkeypatch.setattr(subprocess, "Popen", popen)
    REAL.spawn(["ollama", "serve"], env={}, log=tmp_path / "ollama.log")
    assert popen.calls[0][1]["stdout"].closed


def test_spawn_reports_a_missing_program_as_command_not_found(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    popen = FakePopen(error=FileNotFoundError(2, "No such file or directory", "ollama"))
    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises(CommandNotFound) as exc:
        REAL.spawn(["ollama", "serve"], env={}, log=tmp_path / "ollama.log")
    assert exc.value.problem == "Command not found: ollama"
    assert exc.value.fix == "Install ollama or run `lepika doctor` for setup help."
    # The handle is closed on the failure path too.
    assert popen.calls[0][1]["stdout"].closed


def test_detach_flags_for_windows_and_posix() -> None:
    # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    assert system._detach_kwargs("windows") == {"creationflags": 0x00000208}
    assert system._detach_kwargs("posix") == {"start_new_session": True}


def test_can_write_asks_the_filesystem(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked: list[tuple[Any, int]] = []

    def access(path: Any, mode: int) -> bool:
        asked.append((path, mode))
        return path == tmp_path

    monkeypatch.setattr(os, "access", access)
    assert REAL.can_write(tmp_path) is True
    assert REAL.can_write(tmp_path / "elsewhere") is False
    assert asked == [(tmp_path, os.W_OK), (tmp_path / "elsewhere", os.W_OK)]


def test_fake_system_answers_can_write(tmp_path: Path) -> None:
    assert FakeSystem().can_write(tmp_path) is True
    assert FakeSystem(writable=False).can_write(tmp_path) is False
    per_path = FakeSystem(writable=lambda path: path == tmp_path)
    assert per_path.can_write(tmp_path) is True
    assert per_path.can_write(tmp_path / "other") is False
    assert per_path.write_probes == [tmp_path, tmp_path / "other"]


def test_euid_is_none_where_the_platform_has_none(monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform != "win32":
        assert REAL.euid() == os.geteuid()
    monkeypatch.setattr(sys, "platform", "win32")
    assert REAL.euid() is None


def _sysconf(answers: dict[str, int]) -> Any:
    def sysconf(name: str) -> int:
        return answers[name]

    return sysconf


def test_ram_bytes_is_physical_pages_times_page_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    # `raising=False`: Windows has no `os.sysconf`, and the suite runs there too.
    answers = {"SC_PHYS_PAGES": 4 * 2**20, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(os, "sysconf", _sysconf(answers), raising=False)
    assert REAL.ram_bytes() == 16 * 2**30


def test_ram_bytes_is_none_when_sysconf_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    for error in (ValueError("unknown name"), OSError("not supported")):

        def failing(name: str, error: Exception = error) -> int:
            raise error

        monkeypatch.setattr(os, "sysconf", failing, raising=False)
        assert REAL.ram_bytes() is None, type(error).__name__


def test_ram_bytes_is_none_for_a_non_positive_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    # sysconf answers -1 for a value the platform does not know, without raising.
    for pages in (-1, 0):
        answers = {"SC_PHYS_PAGES": pages, "SC_PAGE_SIZE": 4096}
        monkeypatch.setattr(os, "sysconf", _sysconf(answers), raising=False)
        assert REAL.ram_bytes() is None, pages


def test_ram_bytes_on_windows_reads_global_memory_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(system, "_global_memory_status", lambda: (True, 16 * 2**30))
    assert REAL.ram_bytes() == 16 * 2**30


def test_ram_bytes_on_windows_is_none_when_the_call_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GlobalMemoryStatusEx signals failure through its BOOL return and leaves the
    struct untouched: reading it anyway reported a 0 GB machine."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(system, "_global_memory_status", lambda: (False, 0))
    assert REAL.ram_bytes() is None


def test_can_bind_is_false_for_a_port_already_taken() -> None:
    # A listening socket with no options, as a server holding the port would be.
    # The probe sets SO_REUSEADDR on POSIX and SO_EXCLUSIVEADDRUSE on Windows; a
    # listener on the same address refuses both on every OS.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        assert REAL.can_bind("127.0.0.1", port) is False


def test_open_url_cannot_reach_the_network_under_the_suite_guard() -> None:
    request = urllib.request.Request("http://example.invalid/api/version")
    with pytest.raises(RealNetworkCall, match=re.escape("example.invalid")):
        REAL.open_url(request, timeout=0.1)


@contextmanager
def _local_server(status: int, location: str = "") -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """An HTTP server on 127.0.0.1 answering every request with `status`; yields its
    URL and the (method, User-Agent) of each request it saw."""
    seen: list[tuple[str, str]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def _answer(self) -> None:
            seen.append((self.command, self.headers.get("User-Agent", "")))
            self.send_response(status)
            if location:
                self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_HEAD = _answer
        do_GET = _answer

        def log_message(self, *args: Any) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/download", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _allow_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hand this test alone the real opener back: it talks only to its own local server.
    No proxy either, so a developer's proxy settings cannot carry the request off-box."""
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", REAL_OPENER_OPEN)
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setenv("NO_PROXY", "*")


def test_head_location_returns_the_redirect_without_following_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_loopback(monkeypatch)
    with _local_server(302, "http://127.0.0.1:9/elsewhere") as (url, seen):
        assert RealSystem().head_location(url, timeout=5.0) == "http://127.0.0.1:9/elsewhere"
    # One HEAD, never a GET: Python 3.11/3.12 turn a followed HEAD into a GET.
    assert seen == [("HEAD", "Mozilla/5.0")]


def test_head_location_is_none_for_a_plain_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    _allow_loopback(monkeypatch)
    for status in (200, 429):
        with _local_server(status) as (url, seen):
            assert RealSystem().head_location(url, timeout=5.0) is None
        assert seen == [("HEAD", "Mozilla/5.0")]


def test_open_url_sends_generic_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        sent.append(request)
        return FakeResponse(b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    REAL.open_url(urllib.request.Request("https://example.invalid/x"), timeout=1.0)
    assert privacy.USER_AGENT == "Mozilla/5.0"
    assert [request.get_header("User-agent") for request in sent] == ["Mozilla/5.0"]


def test_open_url_keeps_a_user_agent_the_caller_set(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> FakeResponse:
        sent.append(request)
        return FakeResponse(b"")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    request = urllib.request.Request("https://example.invalid/x", headers={"User-Agent": "own"})
    REAL.open_url(request, timeout=1.0)
    assert [r.get_header("User-agent") for r in sent] == ["own"]


def test_open_url_user_agent_on_the_wire_survives_a_redirect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _allow_loopback(monkeypatch)
    monkeypatch.setattr(urllib.request, "urlopen", REAL_URLOPEN)
    with _local_server(200) as (target, landed), _local_server(302, target) as (url, first):
        REAL.open_url(urllib.request.Request(url), timeout=5.0).close()
    # Neither hop names Python's urllib, its version, or LePika.
    assert first == [("GET", "Mozilla/5.0")]
    assert landed == [("GET", "Mozilla/5.0")]


def test_head_location_user_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[urllib.request.Request] = []

    def fake_open(opener: Any, request: urllib.request.Request, timeout: float) -> FakeResponse:
        sent.append(request)
        return FakeResponse(b"")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    assert REAL.head_location("https://example.invalid/x", timeout=1.0) is None
    assert [request.get_header("User-agent") for request in sent] == ["Mozilla/5.0"]


# A User-Agent header given a value written out in place: a string, an f-string or bytes.
_UA_LITERAL = re.compile(r"""["']User-Agent["']\s*[:,]\s*[fFbBrRuU]*["']""", re.IGNORECASE)


@pytest.mark.parametrize(
    "line",
    [
        '{"User-Agent": "LePika/1.0"}',
        "request.add_header('User-Agent', 'x')",
        '{"User-Agent": f"LePika/{version}"}',
        "headers={'user-agent': rf'x'}",
        '("User-Agent", b"x")',
    ],
)
def test_the_user_agent_scan_sees_every_kind_of_literal(line: str) -> None:
    assert _UA_LITERAL.search(line)


def test_no_source_names_its_own_user_agent() -> None:
    # One constant, in `privacy`: a literal value anywhere else could name LePika again.
    root = Path(privacy.__file__).parent
    offenders = [
        path.name
        for path in sorted(root.rglob("*.py"))
        if _UA_LITERAL.search(path.read_text("utf-8"))
    ]
    assert offenders == []


def test_fake_head_location_answers_records_and_refuses_the_unknown() -> None:
    offline = urllib.error.URLError("offline")
    fake = FakeSystem(
        locations={"https://a/x": "https://b/y", "https://a/z": None, "https://a/e": offline}
    )
    assert fake.head_location("https://a/x", timeout=5.0) == "https://b/y"
    assert fake.head_location("https://a/z", timeout=2.0) is None
    with pytest.raises(urllib.error.URLError):
        fake.head_location("https://a/e", timeout=5.0)
    with pytest.raises(AssertionError, match="unexpected HEAD"):
        fake.head_location("https://a/unknown", timeout=5.0)
    assert fake.head_requests == [
        ("https://a/x", 5.0),
        ("https://a/z", 2.0),
        ("https://a/e", 5.0),
        ("https://a/unknown", 5.0),
    ]


def test_which_sleep_signal_browser_and_disk_free_delegate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[str, tuple[Any, ...]]] = []

    def record(name: str, answer: Any = None) -> Any:
        def fake(*args: Any) -> Any:
            seen.append((name, args))
            return answer

        return fake

    monkeypatch.setattr(shutil, "which", record("which", "/usr/bin/ollama"))
    monkeypatch.setattr(time, "sleep", record("sleep"))
    monkeypatch.setattr(os, "kill", record("kill"))
    monkeypatch.setattr(webbrowser, "open", record("open", True))
    usage = SimpleNamespace(total=100, used=40, free=60)
    monkeypatch.setattr(shutil, "disk_usage", record("disk_usage", usage))

    assert REAL.which("ollama") == "/usr/bin/ollama"
    REAL.sleep(0.5)
    REAL.signal(123, 15)
    REAL.open_browser("http://localhost:3000")
    assert REAL.disk_free(tmp_path) == 60
    assert seen == [
        ("which", ("ollama",)),
        ("sleep", (0.5,)),
        ("kill", (123, 15)),
        ("open", ("http://localhost:3000",)),
        ("disk_usage", (tmp_path,)),
    ]
    assert REAL.environ is os.environ


def test_fake_system_answers_run_by_leading_argv() -> None:
    fake = FakeSystem(
        stdout={"ollama --version": "ollama version is 0.33.2"},
        codes={"systemctl is-active": 3},
    )
    version = fake.run(["ollama", "--version"])
    assert (version.returncode, version.stdout) == (0, "ollama version is 0.33.2")
    active = fake.run(["systemctl", "is-active", "ollama"], check=False)
    assert (active.returncode, active.stdout) == (3, "")
    assert fake.call(["systemctl", "is-active", "ollama"]) == 3
    assert fake.call(["true"]) == 0


def test_fake_system_answers_a_list_of_outputs_in_order_and_repeats_the_last() -> None:
    """The same question asked before and after an upgrade gets two answers."""
    fake = FakeSystem(stdout={"ollama --version": ["0.33.2", "0.34.0"], "uv": ["only"]})
    said = [fake.run(["ollama", "--version"]).stdout for _ in range(3)]
    assert said == ["0.33.2", "0.34.0", "0.34.0"]
    # Each command keeps its own place in its own list.
    assert fake.run(["uv", "tool", "list"]).stdout == "only"


def test_fake_system_honours_check_and_ok_like_the_real_runner() -> None:
    fake = FakeSystem(codes={"systemctl is-active": 3})
    cmd = ["systemctl", "is-active", "ollama"]
    with pytest.raises(FriendlyError) as exc:
        fake.run(cmd)
    assert exc.value.problem == "Command failed: systemctl is-active ollama"
    assert not isinstance(exc.value, CommandNotFound)
    assert fake.run(cmd, ok=(0, 3)).returncode == 3
    assert fake.run(cmd, check=False).returncode == 3


def test_fake_system_reports_a_missing_program_from_every_launcher(tmp_path: Path) -> None:
    fake = FakeSystem(missing={"ollama"})
    launchers = [
        lambda: fake.run(["ollama", "serve"], check=False),
        lambda: fake.call(["ollama", "serve"]),
        lambda: fake.stream(["ollama", "create"]),
        lambda: fake.spawn(["ollama", "serve"], env={}, log=tmp_path / "x.log"),
    ]
    for launch in launchers:
        with pytest.raises(CommandNotFound) as exc:
            launch()
        assert exc.value.problem == "Command not found: ollama"
    # The other programs on the box are still there.
    assert fake.call(["uv", "--version"]) == 0


def test_fake_system_raises_what_it_was_told_to_for_a_command() -> None:
    hang = FriendlyError("docker timed out.", "Start Docker.")
    fake = FakeSystem(raises={"docker info": hang}, stdout={"docker ps": "up"})
    launchers = [
        lambda: fake.run(["docker", "info"], check=False, timeout=15),
        lambda: fake.call(["docker", "info"]),
        lambda: fake.stream(["docker", "info", "--format", "x"]),
    ]
    for launch in launchers:
        with pytest.raises(FriendlyError) as exc:
            launch()
        assert exc.value is hang
    # Each call was recorded before it raised, and other commands still answer.
    assert fake.ran == [["docker", "info"]]
    assert fake.called == [["docker", "info"]]
    assert [cmd for cmd, _ in fake.streamed] == [["docker", "info", "--format", "x"]]
    assert fake.run(["docker", "ps"]).stdout == "up"


def test_fake_system_records_every_effect_in_order(tmp_path: Path) -> None:
    seen: list[str] = []

    def urls(request: urllib.request.Request) -> Any:
        seen.append(request.full_url)
        return "response"

    fake = FakeSystem(
        which={"ollama": "/usr/bin/ollama"},
        environ={"HF_TOKEN": "t"},
        urls=urls,
        stream=(1, "boom"),
        spawn_pid=99,
        euid=0,
        free=5,
        bindable=False,
    )
    fake.run(["a", "1"], timeout=3)
    fake.run(["b"], log=False)
    fake.call(["c"])
    fake.call(["d"], env={"T": "1"})
    assert fake.stream(["e"], env={"K": "v"}, cwd=tmp_path) == (1, "boom")
    assert fake.spawn(["f"], env={"E": "1"}, log=tmp_path / "f.log") == 99
    fake.signal(99, 15)
    fake.signal(98, 9)
    fake.sleep(0.5)
    fake.sleep(1.0)
    first = urllib.request.Request("http://x/1")
    second = urllib.request.Request("http://x/2")
    assert fake.open_url(first, timeout=1) == "response"
    assert fake.open_url(second, timeout=1) == "response"
    fake.open_browser("http://localhost:3000")
    fake.open_browser("http://localhost:3001")

    assert fake.ran == [["a", "1"], ["b"]]
    assert fake.ran_kwargs[0]["timeout"] == 3
    assert fake.ran_kwargs[1]["log"] is False
    assert fake.called == [["c"], ["d"]]
    assert fake.called_env == [None, {"T": "1"}]
    assert fake.streamed == [(["e"], {"env": {"K": "v"}, "cwd": tmp_path})]
    assert fake.spawned == [(["f"], {"E": "1"}, tmp_path / "f.log")]
    assert fake.signals == [(99, 15), (98, 9)]
    assert fake.slept == [0.5, 1.0]
    assert fake.requested == [first, second]
    assert seen == ["http://x/1", "http://x/2"]
    assert fake.browsed == ["http://localhost:3000", "http://localhost:3001"]
    assert fake.which("ollama") == "/usr/bin/ollama"
    assert fake.which("docker") is None
    assert fake.environ == {"HF_TOKEN": "t"}
    assert (fake.euid(), fake.disk_free(tmp_path), fake.can_bind("0.0.0.0", 1)) == (0, 5, False)


def test_fake_system_refuses_an_unanswered_url() -> None:
    fake = FakeSystem()
    with pytest.raises(UnansweredURL, match=re.escape("http://x/unanswered")):
        fake.open_url(urllib.request.Request("http://x/unanswered"), timeout=1)


def test_an_unanswered_url_is_not_swallowed_by_a_broad_except() -> None:
    """Every opener in `src/` turns an `Exception` into `False` or a fallback, so a
    refusal that was one would let a test that forgot to answer a URL pass."""
    fake = FakeSystem()
    request = urllib.request.Request("http://x/api/version")
    with pytest.raises(UnansweredURL):
        try:
            fake.open_url(request, timeout=1)
            result = True
        except Exception:
            result = False
        assert result  # never reached: the refusal must escape the except


def test_routes_answers_by_url_and_refuses_the_rest() -> None:
    tags = FakeResponse(b'{"models": []}')
    answer = routes({"http://x/api/tags": tags})
    assert answer(urllib.request.Request("http://x/api/tags")) is tags
    # An unlisted URL escapes a broad `except Exception`, as FakeSystem's own refusal does.
    with pytest.raises(UnansweredURL, match=re.escape("http://x/api/version")):
        try:
            answer(urllib.request.Request("http://x/api/version"))
        except Exception:
            pytest.fail("the refusal was an ordinary exception")


def test_routes_raises_an_exception_it_was_given() -> None:
    answer = routes({"http://x/health": OSError("refused")})
    with pytest.raises(OSError, match="refused"):
        answer(urllib.request.Request("http://x/health"))


def test_fake_response_reads_iterates_and_closes() -> None:
    whole = FakeResponse(b'{"a": 1}', status=201)
    with whole as response:
        assert response is whole
        assert response.status == 201
        assert response.read() == b'{"a": 1}'
    assert whole.closed is True

    streamed = FakeResponse(b'{"status": "a"}\n{"status": "b"}')
    assert list(streamed) == [b'{"status": "a"}\n', b'{"status": "b"}']
    assert list(FakeResponse([b"one", b"two"])) == [b"one", b"two"]
    assert FakeResponse([b"one\n", b"two"]).read() == b"one\ntwo"

    # A connection that drops mid-stream: the lines it got, then the error.
    dropping = FakeResponse([b"first\n"], fails=TimeoutError("timed out"))
    lines = iter(dropping)
    assert next(lines) == b"first\n"
    with pytest.raises(TimeoutError):
        next(lines)
    with pytest.raises(TimeoutError):
        FakeResponse(b"", fails=TimeoutError("timed out")).read()


def test_fake_system_hands_a_streaming_command_its_working_directory(tmp_path: Path) -> None:
    seen: list[tuple[list[str], Path | None, str]] = []

    def look(cmd: list[str], cwd: Path | None) -> None:
        assert cwd is not None
        seen.append((cmd, cwd, (cwd / "Modelfile").read_text()))

    (tmp_path / "Modelfile").write_text("FROM .\n")
    fake = FakeSystem(stream=(0, "done"), while_streaming=look)
    assert fake.stream(["ollama", "create", "m"], cwd=tmp_path) == (0, "done")
    assert seen == [(["ollama", "create", "m"], tmp_path, "FROM .\n")]


def test_fake_system_runs_its_hook_while_a_command_runs() -> None:
    fake: FakeSystem
    seen: list[tuple[list[str], int]] = []

    def hook(cmd: list[str]) -> None:
        # Recorded already, not returned yet.
        seen.append((cmd, len(fake.ran)))

    fake = FakeSystem(stdout={"hf": "ok"}, while_running=hook)
    assert fake.run(["hf", "download", "x"]).stdout == "ok"
    assert seen == [(["hf", "download", "x"], 1)]


def test_fake_system_records_the_timeout_of_each_request() -> None:
    fake = FakeSystem(urls=lambda request: FakeResponse(b""))
    fake.open_url(urllib.request.Request("http://x/1"), timeout=5)
    fake.open_url(urllib.request.Request("http://x/2"), timeout=300.0)
    assert [r.full_url for r in fake.requested] == ["http://x/1", "http://x/2"]
    assert fake.request_timeouts == [5, 300.0]


def test_routes_answers_a_list_in_order_and_repeats_the_last() -> None:
    up = FakeResponse(b"")
    other = FakeResponse(b"other")
    answer = routes({"http://x/health": [OSError("refused"), up], "http://x/other": [other]})
    request = urllib.request.Request("http://x/health")
    with pytest.raises(OSError, match="refused"):
        answer(request)
    assert answer(request) is up
    assert answer(request) is up
    # Each URL keeps its own place in its own list.
    assert answer(urllib.request.Request("http://x/other")) is other


def test_fake_system_answers_bind_probes_per_address() -> None:
    fake = FakeSystem(bindable=lambda address, port: address != "0.0.0.0")
    assert fake.can_bind("0.0.0.0", 3000) is False
    assert fake.can_bind("127.0.0.1", 3000) is True
    assert fake.bind_probes == [("0.0.0.0", 3000), ("127.0.0.1", 3000)]
    fixed = FakeSystem(bindable=False)
    assert fixed.can_bind("127.0.0.1", 1) is False
    assert fixed.bind_probes == [("127.0.0.1", 1)]


def test_fake_system_signal_can_be_told_to_raise() -> None:
    fake = FakeSystem(signal_errors={900: ProcessLookupError(3, "No such process")})
    with pytest.raises(ProcessLookupError):
        fake.signal(900, 15)
    fake.signal(901, 15)
    # Recorded either way: the attempt is what the caller made.
    assert fake.signals == [(900, 15), (901, 15)]


class _RouteSocket:
    """Stands in for `socket.socket`: records the connect, reports a chosen local address."""

    made: ClassVar[list[tuple[int, int]]] = []
    dialled: ClassVar[list[tuple[str, int]]] = []

    def __init__(self, family: int, kind: int) -> None:
        self.made.append((family, kind))

    def __enter__(self) -> _RouteSocket:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def connect(self, address: tuple[str, int]) -> None:
        self.dialled.append(address)

    def getsockname(self) -> tuple[str, int]:
        return ("192.168.1.20", 50000)


def test_route_address_is_the_address_the_socket_picked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A UDP connect picks the route; the answer is read back with getsockname."""
    monkeypatch.setattr(_RouteSocket, "made", [])
    monkeypatch.setattr(_RouteSocket, "dialled", [])
    monkeypatch.setattr(socket, "socket", _RouteSocket)
    assert REAL.route_address() == "192.168.1.20"
    assert _RouteSocket.made == [(socket.AF_INET, socket.SOCK_DGRAM)]
    # An address that needs no DNS and no reachable host: nothing is sent.
    assert _RouteSocket.dialled == [("10.255.255.255", 1)]


def test_route_address_reads_back_a_real_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    # Binding stands in for the real UDP connect: either way the answer is the
    # local address the kernel chose, read back with getsockname.
    class Bound(socket.socket):
        def connect(self, address: Any) -> None:
            self.bind(("127.0.0.1", 0))

    monkeypatch.setattr(socket, "socket", Bound)
    assert REAL.route_address() == "127.0.0.1"


def test_route_address_is_none_without_a_route(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoRoute(_RouteSocket):
        def connect(self, address: tuple[str, int]) -> None:
            raise OSError("no route")

    monkeypatch.setattr(socket, "socket", NoRoute)
    assert REAL.route_address() is None


def _resolved(*ips: str) -> list[tuple[int, int, int, str, tuple[str, int]]]:
    """What `socket.getaddrinfo(host, None, AF_INET)` returns: the address is entry[4][0]."""
    return [(socket.AF_INET, 0, 0, "", (ip, 0)) for ip in ips]


def test_host_addresses_are_what_the_hostname_resolves_to_unfiltered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[Any, ...]] = []

    def getaddrinfo(*args: Any) -> Any:
        asked.append(args)
        return _resolved("127.0.0.1", "169.254.1.9", "192.168.1.20", "10.0.0.5", "10.0.0.5")

    monkeypatch.setattr(socket, "gethostname", lambda: "box")
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    # Which of these anyone can dial is the caller's policy, not the system's.
    assert REAL.host_addresses() == [
        "127.0.0.1",
        "169.254.1.9",
        "192.168.1.20",
        "10.0.0.5",
        "10.0.0.5",
    ]
    assert asked == [("box", None, socket.AF_INET)]


def test_host_addresses_are_empty_when_the_hostname_does_not_resolve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unresolvable hostname is normal on a laptop."""

    def boom(*args: Any) -> Any:
        raise OSError("no such host")

    monkeypatch.setattr(socket, "gethostname", lambda: "box")
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    assert REAL.host_addresses() == []


def test_fake_system_answers_the_address_probes() -> None:
    assert FakeSystem().route_address() is None
    assert FakeSystem().host_addresses() == []
    fake = FakeSystem(route_address="192.168.1.20", host_addresses=["192.168.1.20", "10.0.0.5"])
    assert fake.route_address() == "192.168.1.20"
    assert fake.host_addresses() == ["192.168.1.20", "10.0.0.5"]


def test_platform_is_the_interpreters_platform_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    assert REAL.platform() == sys.platform
    monkeypatch.setattr(sys, "platform", "freebsd14")
    assert REAL.platform() == "freebsd14"


def test_architecture_is_what_uname_names(monkeypatch: pytest.MonkeyPatch) -> None:
    # `raising=False`: Windows has no `os.uname`, and the suite runs there too.
    monkeypatch.setattr(os, "uname", lambda: SimpleNamespace(machine="arm64"), raising=False)
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "x86")
    assert REAL.architecture() == "arm64"


def test_architecture_without_uname_reads_the_windows_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the standard library falls back to on Windows, without starting `ver`:
    a 32-bit interpreter on a 64-bit machine sees the machine's in PROCESSOR_ARCHITEW6432."""
    monkeypatch.delattr(os, "uname", raising=False)
    monkeypatch.setenv("PROCESSOR_ARCHITEW6432", "AMD64")
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "x86")
    assert REAL.architecture() == "AMD64"
    monkeypatch.setenv("PROCESSOR_ARCHITEW6432", "")
    assert REAL.architecture() == "x86"
    monkeypatch.delenv("PROCESSOR_ARCHITEW6432")
    monkeypatch.setenv("PROCESSOR_ARCHITECTURE", "ARM64")
    assert REAL.architecture() == "ARM64"


def test_fake_system_answers_platform_and_architecture() -> None:
    assert FakeSystem().platform() == "linux"
    assert FakeSystem().architecture() == "x86_64"
    fake = FakeSystem(platform="win32", architecture="AMD64")
    assert fake.platform() == "win32"
    assert fake.architecture() == "AMD64"


def test_fake_system_records_every_lookup_found_or_not() -> None:
    fake = FakeSystem(which={"docker": "/usr/bin/docker"})
    assert fake.which("docker") == "/usr/bin/docker"
    assert fake.which("ollama") is None
    assert fake.looked_up == ["docker", "ollama"]
