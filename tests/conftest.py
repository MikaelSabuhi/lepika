from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from lepika import detect, hosted, system
from lepika.system import System

# Saved before any fixture patches it, so the guard's own test can tell the two apart.
REAL_URLOPEN = urllib.request.urlopen
# Saved the same way, for the tests that talk to their own server on 127.0.0.1 and
# hand it back to themselves alone.
REAL_OPENER_OPEN = urllib.request.OpenerDirector.open


class RealNetworkCall(BaseException):
    """A test reached the real `urllib.request.urlopen`.

    A BaseException on purpose: every opener in `src/` sits under an
    `except Exception` that turns failures into `False` or a fallback, which is
    exactly how an un-faked probe used to pass silently (docs/architecture.md rule 3).
    """


class RealProcessCall(BaseException):
    """A test started or signalled a real process.

    A BaseException for the same reason as `RealNetworkCall`: production code reads
    an `OSError` or any `Exception` from a launch or a signal as "not there" and
    carries on, which is how a real `ps` or a real SIGTERM went unnoticed.
    """


class RealInstallLookup(BaseException):
    """A test asked the real `PATH` whether Docker or Ollama is installed.

    The answer is the developer's machine: a test that does not state it is green on
    one machine and red on the next. A BaseException for the same reason as
    `RealNetworkCall`: nothing in `src/` may read it as "not installed".
    """


class RealTerminalRead(BaseException):
    """A test reached the real `getpass.getpass`.

    It would block on the developer's own terminal, or, with none, fall back to reading
    stdin. A BaseException for the same reason as `RealNetworkCall`: `ui.read_secret`
    catches a warning and EOF, and nothing in `src/` may read this as either.
    """


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point LEPIKA_HOME at a temp dir so no test touches the real ~/.lepika.

    HF_HUB_CACHE goes with it: `hf.preflight` stats the hub cache to size a file the
    listing reports as `-`, and the fallback is `~/.cache/huggingface/hub` — a real
    directory on a developer's machine, whose contents would decide the assertion.
    The user's home goes too: a `FakeSystem` names no HF_HUB_CACHE, so the fallback is
    read from `Path.home()`, and a start seeds OpenWebUI's models from what is there.
    """
    home = tmp_path / "lepika-home"
    monkeypatch.setenv("LEPIKA_HOME", str(home))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub-cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "user-home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user-home"))
    return home


@pytest.fixture(autouse=True)
def deep_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pytest's temp folders are deeper than an SSH link's socket may be. No test binds
    one, so the limit goes; the test of the limit puts it back."""
    monkeypatch.setattr(hosted, "LONGEST_SOCKET_PATH", 10_000)


def guard_network(node: pytest.Item, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the real `urlopen`, and every opener's `open`, for every test except a
    `canary` one.

    A private opener (`urllib.request.build_opener`) never goes through `urlopen`, so
    `OpenerDirector.open` is refused on the class as well.
    The canary exists to talk to the real upstreams; it is opted out by marker only,
    and the default run deselects it (`addopts` in pyproject.toml).
    """
    if node.get_closest_marker("canary") is not None:
        return

    def refuse(*args: Any, **kwargs: Any) -> Any:
        target = args[0] if args else kwargs.get("url", "<unknown>")
        raise RealNetworkCall(f"test reached the network: {getattr(target, 'full_url', target)}")

    def refuse_open(opener: Any, *args: Any, **kwargs: Any) -> Any:
        return refuse(*args, url=kwargs.get("fullurl", "<unknown>"))

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", refuse_open)


@pytest.fixture(autouse=True)
def no_real_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that lets production code call the real `urlopen`."""
    guard_network(request.node, monkeypatch)


def guard_processes(node: pytest.Item, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse a real child process and a real `os.kill`, except in a `canary` test,
    which is opted out by marker exactly as from the network guard.

    Launches are refused in `subprocess.Popen.__init__` on the class itself, which
    `run`, `call` and `check_output` all construct, so a reference to `Popen` captured
    in a parameter default (`proc.stream`) is refused too. Signals are refused by
    replacing the name `os.kill`. A builtin cannot be guarded any deeper, so a default
    that captured the real one before this fixture ran would be a gap; none does, and
    `test_no_function_captures_a_real_launcher_or_signal_as_a_default` fails on any
    new capture.

    A `real_subprocess` test may start a child, and may signal only a child it
    started: `subprocess.run` kills its own child on a timeout. Its registered
    description limits it to the test interpreter, but that is a convention: the
    guard does not check the program. A test that exercises `RealSystem` patches
    `subprocess.Popen` or `os.kill` with its own double; its `monkeypatch.setattr`
    runs after this autouse fixture and wins.
    """
    if node.get_closest_marker("canary") is not None:
        return
    children: set[int] = set()
    real_kill = os.kill
    real_init = vars(subprocess.Popen)["__init__"]
    marked = node.get_closest_marker("real_subprocess") is not None

    def guarded_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
        if not marked:
            argv = args[0] if args else kwargs.get("args", "<unknown>")
            raise RealProcessCall(f"test started a real process: {argv}")
        real_init(self, *args, **kwargs)
        children.add(self.pid)

    def guarded_kill(pid: int, sig: int) -> None:
        if pid not in children:
            raise RealProcessCall(f"test sent a real signal {sig} to pid {pid}")
        real_kill(pid, sig)

    monkeypatch.setattr(subprocess.Popen, "__init__", guarded_init)
    monkeypatch.setattr(os, "kill", guarded_kill)


@pytest.fixture(autouse=True)
def no_real_processes(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that lets production code start or signal a real process."""
    guard_processes(request.node, monkeypatch)


# Programs whose presence decides what a command does; every other lookup is left
# alone, as an answer no test depends on.
_GUARDED_PROGRAMS = frozenset({"docker", "ollama"})


def guard_installs(node: pytest.Item, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse a real `shutil.which` lookup of Docker or Ollama, except in a `canary`
    test, opted out by marker exactly as from the network guard.

    A test states the answer instead: through the `which` map of the `FakeSystem` it
    passes, or, for a command, of the one it puts in `system.REAL`'s place. A test
    that patches `shutil.which` itself runs its `monkeypatch.setattr` after this
    autouse fixture and wins.
    """
    if node.get_closest_marker("canary") is not None:
        return
    real_which = shutil.which

    def guarded_which(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if os.path.basename(os.fspath(cmd)) in _GUARDED_PROGRAMS:
            raise RealInstallLookup(
                f"test asked this machine whether {cmd} is installed; give its "
                "FakeSystem a `which` answer"
            )
        return real_which(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", guarded_which)


def guard_terminal(node: pytest.Item, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the real `getpass.getpass` in every test.

    No marker opts out: a `real_subprocess` test reads a hidden prompt in its child,
    which this patch never reaches. A test that fakes getpass runs its own
    `monkeypatch.setattr` after this autouse fixture and wins.
    """

    def refuse(prompt: str = "Password: ", stream: Any = None) -> str:
        raise RealTerminalRead(f"test reached the real getpass: {prompt!r} ({node.nodeid})")

    monkeypatch.setattr(getpass, "getpass", refuse)


@pytest.fixture(autouse=True)
def no_real_terminal(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that lets production code read a hidden prompt from the real terminal."""
    guard_terminal(request.node, monkeypatch)


@pytest.fixture(autouse=True)
def no_real_install_lookup(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that learns from this machine whether Docker or Ollama is installed."""
    guard_installs(request.node, monkeypatch)


@pytest.fixture(autouse=True)
def no_real_docker_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep `docker info` a fake: a real one is slow and answers with the developer's own
    Docker Desktop memory. A test that hands it the real `System` gets "unknown" — what
    a stopped daemon answers — and sizes against its own Machine, as before. The real
    one is taken now, before a test can put a `FakeSystem` in its place: that fake is
    asked like any other."""
    real = detect.docker_memory_gb
    real_system = system.REAL

    def probe(*, sys: System) -> float:
        return 0.0 if sys is real_system else real(sys=sys)

    monkeypatch.setattr(detect, "docker_memory_gb", probe)
