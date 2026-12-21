from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, routes

from lepika import hosted, link, log, paths
from lepika.config import Config, config_path, with_hosted_engine
from lepika.errors import FriendlyError

HOST = "gpu-box"
PORT = 11436
_VERSION = f"http://127.0.0.1:{PORT}/api/version"
# What `ssh` exits with for every failure of its own.
_FAILED = 255
# How a command killed by a signal ends: no answer about the link either way.
_KILLED = -9
_TIMED_OUT = FriendlyError("Command timed out", "Try again")


# Built per test: a socket's path depends on that test's LEPIKA_HOME.
def check_cmd() -> list[str]:
    return link.control_argv(HOST, "check")


def exit_cmd() -> list[str]:
    return link.control_argv(HOST, "exit")


def forward_cmd() -> list[str]:
    return link.forward_argv(HOST, PORT, link.ENGINE_PORT)


def machine(
    *, check: int | list[int] = 0, forward: int = 0, engine: tuple[bool, ...] = (True,), **kw: Any
) -> FakeSystem:
    """A machine with `ssh`: `check` and `forward` are what those control commands exit
    with, `engine` whether the tunnel's port answers, probe by probe. Last answers repeat."""
    said = [FakeResponse() if up else OSError("connection refused") for up in engine]
    return FakeSystem(
        which={"ssh": "/usr/bin/ssh"},
        codes={" ".join(check_cmd()): check, " ".join(forward_cmd()): forward},
        urls=routes({_VERSION: said}),
        **kw,
    )


def leave_socket() -> Path:
    socket = link.socket_path(HOST)
    socket.touch()
    return socket


def link_log() -> Path:
    return paths.logs_dir() / "link.log"


def events() -> list[dict[str, Any]]:
    path = paths.logs_dir() / log.LOG_FILE
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_a_healthy_link_runs_no_ssh() -> None:
    leave_socket()
    sys = machine()
    assert hosted.ensure_link(HOST, PORT, sys=sys)
    assert sys.ran == []
    assert sys.spawned == []


def test_a_port_that_answers_without_our_socket_is_someone_elses() -> None:
    sys = machine()
    with pytest.raises(FriendlyError) as err:
        hosted.ensure_link(HOST, PORT, sys=sys)
    assert err.value.problem == "Port 11436 is in use here."
    assert (
        err.value.fix == f"Set link_port in {config_path()} and run `lepika connect gpu-box` again."
    )
    assert sys.ran == []
    assert sys.spawned == []


def test_a_dead_link_is_opened_and_forwarded() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False, True))
    assert hosted.ensure_link(HOST, PORT, sys=sys)
    assert [(cmd, path) for cmd, _, path in sys.spawned] == [(link.open_argv(HOST), link_log())]
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [forward_cmd()]
    opened = [e for e in events() if e["event"] == "link.open"]
    assert [e["host"] for e in opened] == [HOST]


def test_the_forward_names_the_port_the_box_reported() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False, True))
    assert hosted.ensure_link(HOST, PORT, remote_port=8000, sys=sys)
    assert sys.ran[-1] == link.forward_argv(HOST, PORT, 8000)


def test_a_stale_socket_file_is_removed_before_opening() -> None:
    socket = leave_socket()
    there_at_spawn: list[bool] = []
    sys = machine(
        check=[_FAILED, _FAILED, 0],
        engine=(False, True),
        while_spawning=lambda _cmd, _log: there_at_spawn.append(socket.exists()),
    )
    assert hosted.ensure_link(HOST, PORT, sys=sys)
    assert there_at_spawn == [False]


def test_a_live_socket_with_a_dead_connection_is_reopened_once() -> None:
    socket = leave_socket()

    def closes(cmd: list[str]) -> None:
        if cmd == exit_cmd():
            socket.unlink()

    # Alive to `ensure_link` and `close_link`, gone to `close_link` and `open_link`, reopened.
    sys = machine(
        check=[0, 0, _FAILED, _FAILED, 0], engine=(False,) * 6 + (True,), while_running=closes
    )
    assert hosted.ensure_link(HOST, PORT, sys=sys)
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [exit_cmd(), forward_cmd()]
    assert [cmd for cmd, _, _ in sys.spawned] == [link.open_argv(HOST)]


def test_a_live_link_whose_engine_wakes_up_is_kept() -> None:
    leave_socket()
    sys = machine(engine=(False, False, True))
    assert hosted.ensure_link(HOST, PORT, sys=sys)
    assert exit_cmd() not in sys.ran
    assert sys.spawned == []


def test_a_silent_engine_is_false_not_an_error() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False,))
    assert not hosted.ensure_link(HOST, PORT, sys=sys)
    assert sys.slept == [1] * 5


def test_a_refused_forward_says_the_port_is_in_use() -> None:
    sys = machine(forward=_FAILED)
    with pytest.raises(FriendlyError, match=r"Port 11436 is in use here\."):
        hosted.forward(HOST, PORT, link.ENGINE_PORT, sys=sys)


def test_a_refused_forward_over_a_dead_link_says_the_link_is_gone() -> None:
    sys = machine(check=_FAILED, forward=_FAILED)
    link_log().write_text("ssh: an older failure\n")
    with pytest.raises(FriendlyError) as err:
        hosted.forward(HOST, PORT, link.ENGINE_PORT, sys=sys)
    assert err.value.problem == "Could not reach gpu-box over SSH: the connection closed"
    assert err.value.fix == (
        "Check `ssh gpu-box` works without a password prompt, then run this again."
    )


def test_a_link_that_dies_during_the_forward_is_quoted() -> None:
    def dies(cmd: list[str]) -> None:
        if cmd == forward_cmd():
            link_log().write_text("Timeout, server gpu-box not responding.\n")

    sys = machine(check=_FAILED, forward=_FAILED, while_running=dies)
    with pytest.raises(FriendlyError, match="over SSH: Timeout, server gpu-box not responding"):
        hosted.forward(HOST, PORT, link.ENGINE_PORT, sys=sys)


def test_a_link_whose_forward_fails_is_closed() -> None:
    sys = machine(
        check=[_FAILED, _FAILED, 0, 0, 0, _FAILED],
        forward=_FAILED,
        engine=(False,),
        while_spawning=lambda _cmd, _log: link.socket_path(HOST).touch(),
    )
    with pytest.raises(FriendlyError, match=r"Port 11436 is in use here\."):
        hosted.ensure_link(HOST, PORT, sys=sys)
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [forward_cmd(), exit_cmd()]
    assert not link.socket_path(HOST).exists()


def test_a_link_interrupted_during_its_forward_is_closed() -> None:
    sys = machine(
        check=[_FAILED, _FAILED, 0, 0, _FAILED],
        engine=(False,),
        raises={" ".join(forward_cmd()): KeyboardInterrupt()},
        while_spawning=lambda _cmd, _log: link.socket_path(HOST).touch(),
    )
    with pytest.raises(KeyboardInterrupt):
        hosted.ensure_link(HOST, PORT, sys=sys)
    assert sys.ran[-3:] == [check_cmd(), exit_cmd(), check_cmd()]
    assert not link.socket_path(HOST).exists()


@pytest.mark.parametrize(
    ("check", "problem"),
    [
        pytest.param(0, "Port 11436 is in use here.", id="link-open"),
        pytest.param(
            _FAILED, "Could not reach gpu-box over SSH: the connection closed", id="link-gone"
        ),
    ],
)
def test_a_forward_that_times_out_is_explained_by_the_link(check: int, problem: str) -> None:
    sys = machine(check=check, raises={" ".join(forward_cmd()): _TIMED_OUT})
    with pytest.raises(FriendlyError) as err:
        hosted.forward(HOST, PORT, link.ENGINE_PORT, sys=sys)
    assert err.value.problem == problem


def test_a_link_that_does_not_answer_is_not_replaced() -> None:
    socket = leave_socket()
    sys = machine(raises={" ".join(check_cmd()): _TIMED_OUT})
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=sys)
    assert err.value.problem == (
        "Could not reach gpu-box over SSH: its SSH connection is not answering"
    )
    assert sys.spawned == []
    assert socket.exists()
    assert [e["event"] for e in events()] == ["link.open_failed"]


def test_an_ssh_that_will_not_stop_keeps_its_socket_file() -> None:
    sys = machine(
        check=[_FAILED, _KILLED],
        while_spawning=lambda _cmd, _log: link.socket_path(HOST).touch(),
    )
    with pytest.raises(FriendlyError, match="Could not reach gpu-box"):
        hosted.open_link(HOST, sys=sys)
    assert sys.signals[-1] == (4242, signal.SIGTERM)
    assert link.socket_path(HOST).exists()


def test_an_ssh_that_never_connected_is_stopped() -> None:
    sys = machine(check=_FAILED, while_spawning=lambda _cmd, _log: link.socket_path(HOST).touch())
    with pytest.raises(FriendlyError, match="Could not reach gpu-box"):
        hosted.open_link(HOST, sys=sys)
    assert sys.signals[-1] == (4242, signal.SIGTERM)
    assert not link.socket_path(HOST).exists()


def test_an_interrupted_open_stops_its_ssh() -> None:
    sys = machine(check=_FAILED)

    def interrupted(_seconds: float) -> None:
        raise KeyboardInterrupt

    sys.sleep = interrupted  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        hosted.open_link(HOST, sys=sys)
    assert sys.signals[-1] == (4242, signal.SIGTERM)


def test_an_opened_link_keeps_its_ssh() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0])
    hosted.open_link(HOST, sys=sys)
    assert (4242, signal.SIGTERM) not in sys.signals


def test_ssh_that_cannot_connect_says_why() -> None:
    link_log().write_text("ssh: an older failure\n")

    def fails(_cmd: list[str], log_path: Path) -> None:
        with log_path.open("ab") as handle:
            handle.write(
                b"a banner\r\nssh: connect to host gpu-box port 22: Operation timed out\r\n\n"
            )

    sys = machine(check=_FAILED, while_spawning=fails)
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=sys)
    assert err.value.problem == (
        "Could not reach gpu-box over SSH: "
        "ssh: connect to host gpu-box port 22: Operation timed out"
    )
    assert err.value.fix == (
        "Check `ssh gpu-box` works without a password prompt, then run this again."
    )
    assert sys.slept == [1] * 15
    [event] = events()
    assert (event["event"], event["level"], event["host"]) == ("link.open_failed", "warning", HOST)
    assert "Operation timed out" not in json.dumps(event)


def test_a_silent_failure_does_not_quote_an_earlier_attempt() -> None:
    link_log().write_text("ssh: an older failure\n")
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=machine(check=_FAILED))
    assert err.value.problem == "Could not reach gpu-box over SSH: no answer"


def test_what_ssh_printed_is_scrubbed() -> None:
    canary = "hf_" + "c" * 30
    sys = machine(
        check=_FAILED, while_spawning=lambda _cmd, log_path: log_path.write_text(f"bad {canary}\n")
    )
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=sys)
    leaked = canary in err.value.problem
    assert not leaked, "canary leaked"
    masked = err.value.problem.endswith("bad hf_***")
    assert masked, "the line was not the scrubbed one"


def test_a_pid_that_is_someone_elses_now_is_not_signalled() -> None:
    sys = machine(check=_FAILED, signal_errors={4242: PermissionError()})
    with pytest.raises(FriendlyError, match="Could not reach gpu-box"):
        hosted.open_link(HOST, sys=sys)
    assert sys.signals == [(4242, 0)]


def test_an_ssh_that_exited_is_not_waited_for() -> None:
    sys = machine(check=_FAILED, signal_errors={4242: ProcessLookupError()})
    with pytest.raises(FriendlyError, match="Could not reach gpu-box"):
        hosted.open_link(HOST, sys=sys)
    assert sys.signals == [(4242, 0)]
    assert sys.slept == []


def test_a_link_already_open_is_not_opened_twice() -> None:
    socket = leave_socket()
    sys = machine()
    hosted.open_link(HOST, sys=sys)
    assert sys.spawned == []
    assert socket.exists()


def test_no_ssh_binary() -> None:
    sys = FakeSystem(missing={"ssh"})
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=sys)
    assert err.value.problem == "SSH isn't installed here."
    assert err.value.fix == "Install the OpenSSH client, then run this again."
    assert not hosted.link_open(HOST, sys=sys)
    assert sys.spawned == []


def test_a_check_that_times_out_is_not_an_open_link() -> None:
    sys = machine(raises={" ".join(check_cmd()): FriendlyError("Command timed out", "Try again")})
    assert not hosted.link_open(HOST, sys=sys)


def test_a_check_logs_nothing_for_a_closed_link() -> None:
    """`run_logged` records an exit code it was not told is an answer, even unlogged."""
    sys = machine(check=_FAILED)
    assert not hosted.link_open(HOST, sys=sys)
    [kwargs] = sys.ran_kwargs
    assert (kwargs["check"], kwargs["log"]) == (False, False)
    assert _FAILED in kwargs["ok"]


def test_close_link() -> None:
    socket = leave_socket()
    sys = machine(check=[0, _FAILED])
    assert hosted.close_link(HOST, sys=sys)
    assert sys.ran == [check_cmd(), exit_cmd(), check_cmd()]
    # `ssh` removes its own socket file on the way out; only one it never removes is ours to.
    assert sys.slept == [1] * 5
    assert not socket.exists()
    assert [(e["event"], e["host"]) for e in events()] == [("link.close", HOST)]


def test_closing_a_closed_link_only_clears_its_socket_file() -> None:
    socket = leave_socket()
    sys = machine(check=_FAILED)
    assert not hosted.close_link(HOST, sys=sys)
    assert sys.ran == [check_cmd()]
    assert not socket.exists()
    assert events() == []


@pytest.mark.parametrize("after", [0, _KILLED], ids=["still-open", "no-answer"])
def test_a_link_that_will_not_close_is_said_so(after: int) -> None:
    socket = leave_socket()
    sys = machine(check=[0, after], raises={" ".join(exit_cmd()): _TIMED_OUT})
    with pytest.raises(FriendlyError) as err:
        hosted.close_link(HOST, sys=sys)
    assert err.value.problem == "The SSH link to gpu-box would not close."
    assert err.value.fix == (
        f"Stop it yourself: `ssh -S {socket} -O exit lepika-link.invalid`, "
        f"or end the `ssh` process that holds {socket}."
    )
    assert socket.exists()
    assert events() == []


def test_a_close_that_times_out_but_works_is_a_close() -> None:
    socket = leave_socket()
    sys = machine(check=[0, _FAILED], raises={" ".join(exit_cmd()): _TIMED_OUT})
    assert hosted.close_link(HOST, sys=sys)
    assert not socket.exists()


def test_a_link_that_does_not_answer_is_not_called_closed() -> None:
    socket = leave_socket()
    sys = machine(check=_KILLED)
    with pytest.raises(FriendlyError, match="would not close"):
        hosted.close_link(HOST, sys=sys)
    assert exit_cmd() in sys.ran
    assert socket.exists()


def test_closing_with_no_ssh_and_no_socket_is_nothing_to_close() -> None:
    sys = FakeSystem(missing={"ssh"})
    assert not hosted.close_link(HOST, sys=sys)
    assert sys.ran == []


def test_the_ssh_child_gets_no_token() -> None:
    sys = machine(
        check=[_FAILED, 0],
        environ={"HF_TOKEN": "canary", "SSH_AUTH_SOCK": "/tmp/agent", "PATH": "/usr/bin"},
    )
    hosted.open_link(HOST, sys=sys)
    [(_, env, _)] = sys.spawned
    leaked = "HF_TOKEN" in env or "canary" in env.values()
    assert not leaked, "canary leaked"
    assert env["SSH_AUTH_SOCK"] == "/tmp/agent"


def test_ensure_is_quiet_when_the_engine_answers() -> None:
    leave_socket()
    sys = machine()
    hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys)
    assert sys.ran == []


def test_ensure_uses_the_configured_port() -> None:
    leave_socket()
    sys = FakeSystem(urls=routes({"http://127.0.0.1:12000/api/version": FakeResponse()}))
    hosted.ensure(with_hosted_engine(Config(link_port=12000), HOST), sys=sys)
    assert len(sys.requested) == 1


def test_ensure_names_a_silent_engine() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False,))
    with pytest.raises(FriendlyError) as err:
        hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys)
    assert err.value.problem == "gpu-box's engine isn't answering."
    assert "`lepika up` again" in err.value.fix


def test_ensure_refuses_windows_before_any_ssh() -> None:
    """A config file copied from another machine: this module's process checks are POSIX's."""
    sys = machine(platform="win32")
    with pytest.raises(FriendlyError, match="isn't available on Windows yet"):
        hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys)
    assert (sys.ran, sys.spawned, sys.signals) == ([], [], [])
