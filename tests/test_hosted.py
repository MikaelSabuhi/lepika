from __future__ import annotations

import dataclasses
import json
import shlex
import signal
import sys as real_sys
from pathlib import Path
from typing import Any

import pytest
from fakes import BOX, FakeResponse, FakeSystem, FakeUI, SshSystem, routes

from lepika import hosted, link, log, paths
from lepika.config import Config, config_path, load, save, with_hosted_engine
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


def status_cmd() -> list[str]:
    return link.remote_argv(HOST, link.remote_cmd("status"), tty=False)


def machine(
    *,
    check: int | list[int] = 0,
    forward: int = 0,
    engine: tuple[bool, ...] = (True,),
    status: int = 0,
    said: str = link.describe(BOX),
    **kw: Any,
) -> FakeSystem:
    """A machine with `ssh`: `check`, `forward` and `status` are what those commands exit
    with, `said` what the box's `lepika status --json` prints, `engine` whether the
    tunnel's port answers, probe by probe. Last answers repeat."""
    answers = [FakeResponse() if up else OSError("connection refused") for up in engine]
    return FakeSystem(
        which={"ssh": "/usr/bin/ssh"},
        codes={
            " ".join(check_cmd()): check,
            " ".join(forward_cmd()): forward,
            " ".join(status_cmd()): status,
        },
        stdout={" ".join(status_cmd()): said},
        urls=routes({_VERSION: answers}),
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
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI()) is None
    assert sys.ran == []
    assert sys.spawned == []


def test_a_port_that_answers_without_our_socket_is_someone_elses() -> None:
    sys = machine()
    with pytest.raises(FriendlyError) as err:
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert err.value.problem == "Port 11436 is in use here."
    assert (
        err.value.fix == f"Set link_port in {config_path()} and run `lepika connect gpu-box` again."
    )
    assert sys.ran == []
    assert sys.spawned == []


def test_a_dead_link_is_opened_and_forwarded() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False, True))
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI()) == BOX
    assert [(cmd, path) for cmd, _, path in sys.spawned] == [(link.open_argv(HOST), link_log())]
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [status_cmd(), forward_cmd()]
    opened = [e for e in events() if e["event"] == "link.open"]
    assert [e["host"] for e in opened] == [HOST]


def test_the_forward_targets_the_port_the_box_reports() -> None:
    moved = link.describe(dataclasses.replace(BOX, engine_port=11500))
    sys = machine(check=[_FAILED, _FAILED, 0], engine=(False, True), said=moved)
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert sys.ran[-1] == link.forward_argv(HOST, 11436, 11500)


def test_a_stale_socket_file_is_removed_before_opening() -> None:
    socket = leave_socket()
    there_at_spawn: list[bool] = []
    sys = machine(
        check=[_FAILED, _FAILED, 0],
        engine=(False, True),
        while_spawning=lambda _cmd, _log: there_at_spawn.append(socket.exists()),
    )
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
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
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [
        exit_cmd(),
        status_cmd(),
        forward_cmd(),
    ]
    assert [cmd for cmd, _, _ in sys.spawned] == [link.open_argv(HOST)]


def test_a_live_link_whose_engine_wakes_up_is_kept() -> None:
    leave_socket()
    sys = machine(engine=(False, False, True))
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI()) is None
    assert set(map(tuple, sys.ran)) == {tuple(check_cmd())}
    assert sys.spawned == []


def test_a_silent_engine_is_waited_for_then_named_and_its_link_closed() -> None:
    sys = SshSystem(silent={HOST})
    with pytest.raises(FriendlyError) as err:
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert err.value.problem == "gpu-box's engine did not answer within 30s."
    assert err.value.fix == "Log in with `ssh gpu-box`, then run `lepika doctor`."
    assert sys.slept == [1] * 30
    assert sys.open == {}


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
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert [cmd for cmd in sys.ran if cmd != check_cmd()] == [
        status_cmd(),
        forward_cmd(),
        exit_cmd(),
    ]
    assert not link.socket_path(HOST).exists()


def test_a_link_interrupted_during_its_forward_is_closed() -> None:
    sys = machine(
        check=[_FAILED, _FAILED, 0, 0, _FAILED],
        engine=(False,),
        raises={" ".join(forward_cmd()): KeyboardInterrupt()},
        while_spawning=lambda _cmd, _log: link.socket_path(HOST).touch(),
    )
    with pytest.raises(KeyboardInterrupt):
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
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


def test_what_ssh_printed_is_shown_without_control_characters() -> None:
    """A ProxyCommand's own output lands there too."""
    canary = "hf_" + "c" * 30
    split = canary[:5] + "\x1b" + canary[5:]
    sys = machine(
        check=_FAILED,
        while_spawning=lambda _cmd, path: path.write_text(f"\x1b]0;x\x07no {split}\n\x1b\x07\n"),
    )
    with pytest.raises(FriendlyError) as err:
        hosted.open_link(HOST, sys=sys)
    leaked = canary in err.value.problem
    assert not leaked, "canary leaked"
    plain = err.value.problem == "Could not reach gpu-box over SSH: ]0;xno hf_***"
    assert plain, "not the last line that has something to show"


def test_a_home_too_deep_for_a_socket_is_refused_before_any_ssh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = Path("/h/link-24e749a8.sock")
    longest = Path("/" + "h" * (86 - len(str(socket)) + 1) + "/link-24e749a8.sock")
    assert len(str(longest)) == 86
    monkeypatch.setattr(hosted, "LONGEST_SOCKET_PATH", 86)
    for path, refused in ((longest, False), (Path(f"/h{longest}"), True)):
        monkeypatch.setattr(link, "socket_path", lambda _host, path=path: path)
        sys = machine()
        if not refused:
            hosted.open_link(HOST, sys=sys)
            continue
        with pytest.raises(FriendlyError) as err:
            hosted.open_link(HOST, sys=sys)
        assert err.value.problem == "LePika's folder path is too long for an SSH link."
        assert err.value.fix == "Set `LEPIKA_HOME` to a shorter path, then run this again."
        assert (sys.ran, sys.spawned) == ([], [])


@pytest.mark.skipif(real_sys.platform == "win32", reason="flock is POSIX's")
def test_a_link_is_opened_under_a_lock() -> None:
    import fcntl

    def taken() -> bool:
        with (paths.lepika_home() / "link.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    at_spawn: list[bool] = []
    sys = SshSystem(while_spawning=lambda _cmd, _log: at_spawn.append(taken()))
    hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert at_spawn == [True]
    assert not taken()


@pytest.mark.skipif(real_sys.platform == "win32", reason="flock is POSIX's")
def test_a_second_command_waits_and_reuses_the_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both would otherwise start an `ssh`, and the loser's would run on, unshared."""
    import fcntl

    sys = SshSystem()
    real_flock = fcntl.flock

    def held(handle: Any, how: int) -> None:
        # The wait ends when the command that held the lock has its link open.
        sys.link_up(HOST)
        real_flock(handle, how)

    monkeypatch.setattr(fcntl, "flock", held)
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI()) is None
    assert sys.spawned == []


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
        f"Stop it yourself: `ssh -S {shlex.quote(str(socket))} -O exit lepika-link.invalid`, "
        f"or end the `ssh` process that holds {socket}."
    )
    assert socket.exists()
    assert events() == []


def test_the_command_to_close_a_link_by_hand_survives_a_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LEPIKA_HOME", str(tmp_path / "my home"))
    socket = leave_socket()
    with pytest.raises(FriendlyError) as err:
        hosted.close_link(HOST, sys=machine())
    assert f"`ssh -S '{socket}' -O exit lepika-link.invalid`" in err.value.fix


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


def test_strays_are_every_link_but_the_one_kept() -> None:
    sys = SshSystem()
    for host in (HOST, "tower", "attic"):
        sys.link_up(host)
    assert hosted.close_strays(keep=HOST, sys=sys) == 2
    assert list(sys.open) == [HOST]
    assert [e["event"] for e in events()] == ["link.close"] * 2
    assert hosted.close_strays(sys=sys) == 1
    assert sys.open == {}


def test_no_strays_runs_no_ssh() -> None:
    leave_socket()
    sys = machine()
    assert hosted.close_strays(keep=HOST, sys=sys) == 0
    assert sys.ran == []


def test_windows_has_no_strays_to_look_for() -> None:
    socket = leave_socket()
    sys = machine(platform="win32")
    assert hosted.close_strays(sys=sys) == 0
    assert (sys.ran, sys.looked_up) == ([], [])
    assert socket.exists()


def test_a_dead_strays_socket_file_is_cleared_and_not_counted() -> None:
    socket = leave_socket()
    assert hosted.close_strays(sys=machine(check=_FAILED)) == 0
    assert not socket.exists()
    assert events() == []


@pytest.mark.parametrize("check", [0, _KILLED], ids=["still-open", "no-answer"])
def test_a_stray_that_will_not_close_is_only_logged(check: int) -> None:
    socket = leave_socket()
    assert hosted.close_strays(sys=machine(check=check)) == 0
    assert socket.exists()
    [event] = events()
    assert (event["event"], event["level"]) == ("link.close_failed", "warning")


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
    hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys, ui=FakeUI())
    assert sys.ran == []


def test_ensure_uses_the_configured_port() -> None:
    leave_socket()
    sys = FakeSystem(urls=routes({"http://127.0.0.1:12000/api/version": FakeResponse()}))
    hosted.ensure(with_hosted_engine(Config(link_port=12000), HOST), sys=sys, ui=FakeUI())
    assert len(sys.requested) == 1


def test_ensure_refuses_windows_before_any_ssh() -> None:
    """A config file copied from another machine: this module's process checks are POSIX's."""
    sys = machine(platform="win32")
    with pytest.raises(FriendlyError, match="isn't available on Windows yet"):
        hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys, ui=FakeUI())
    assert (sys.ran, sys.spawned, sys.signals) == ([], [], [])


UP = link.remote_cmd("up")
DOWN = dataclasses.replace(BOX, engine_up=False)


def test_a_stopped_engine_is_started_on_the_users_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys = SshSystem(boxes={HOST: DOWN})
    assert hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI()) is not None
    assert sys.called == [link.remote_argv(HOST, UP, tty=True)]
    assert sys.open == {HOST: True}
    assert capsys.readouterr().out.splitlines() == [
        "Checking gpu-box over SSH… LePika 0.4.0 · Express · NVIDIA",
        "Starting the engine on gpu-box…",
    ]


def test_no_terminal_means_no_pty() -> None:
    sys = SshSystem(boxes={HOST: DOWN})
    hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI(no_terminal=True))
    assert sys.called == [link.remote_argv(HOST, UP, tty=False)]
    assert not any("-t" in cmd for cmd in sys.ssh())


def test_a_running_engine_is_not_started() -> None:
    sys = SshSystem()
    hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert sys.on_box() == [status_cmd()]


def test_asking_the_box_is_a_bounded_read_that_logs_nothing() -> None:
    sys = machine()
    assert hosted.box_status(HOST, sys=sys) == BOX
    [kwargs] = sys.ran_kwargs
    assert (kwargs["check"], kwargs["log"], kwargs["timeout"]) == (False, False, 20)
    assert events() == []


_TOO_OLD = (
    "LePika on gpu-box is too old or too new for this one.",
    "Upgrade it there (log in with `ssh gpu-box`, then run `uv tool upgrade lepika`) "
    "or here (`uv tool upgrade lepika`).",
)
# A fresh machine has no `uv` either, which install.sh brings.
_NOT_INSTALLED = (
    "LePika isn't installed on gpu-box.",
    "Install it there: log in with `ssh gpu-box`, then run `curl -fsSL "
    "https://raw.githubusercontent.com/MikaelSabuhi/lepika/main/install.sh | sh`.",
)
_NO_STATUS = (
    "LePika on gpu-box could not report its status.",
    "Log in with `ssh gpu-box`, then run `lepika doctor`.",
)


@pytest.mark.parametrize(
    ("code", "said", "expected"),
    [
        pytest.param(
            127,
            "",
            _NOT_INSTALLED,
            id="not-installed",
        ),
        pytest.param(2, "", _TOO_OLD, id="no-such-flag"),
        pytest.param(0, "Welcome to gpu-box", _TOO_OLD, id="unreadable"),
        pytest.param(0, "", _TOO_OLD, id="nothing"),
        pytest.param(0, '{"schema":2}', _TOO_OLD, id="another-schema"),
        pytest.param(1, "", _NO_STATUS, id="its-config-is-broken"),
        pytest.param(-9, "", _NO_STATUS, id="killed"),
    ],
)
def test_a_box_that_cannot_say_what_it_has(code: int, said: str, expected: tuple[str, str]) -> None:
    with pytest.raises(FriendlyError) as err:
        hosted.box_status(HOST, sys=machine(status=code, said=said))
    assert (err.value.problem, err.value.fix) == expected


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        pytest.param(_TIMED_OUT, _NO_STATUS, id="timeout"),
        pytest.param(UnicodeDecodeError("utf-8", b"\xe9", 0, 1, "bad"), _TOO_OLD, id="not-utf-8"),
    ],
)
def test_a_box_whose_answer_never_arrives_whole(
    raised: BaseException, expected: tuple[str, str]
) -> None:
    with pytest.raises(FriendlyError) as err:
        hosted.box_status(HOST, sys=machine(raises={" ".join(status_cmd()): raised}))
    assert (err.value.problem, err.value.fix) == expected


def test_a_link_that_dies_before_the_box_answers_is_out_of_reach() -> None:
    """Not quoting `ssh`, which then only says it cannot find `lepika-link.invalid`."""
    sys = machine(
        status=_FAILED,
        stderr={" ".join(status_cmd()): "ssh: Could not resolve hostname lepika-link.invalid"},
    )
    with pytest.raises(hosted.LinkUnreachable) as err:
        hosted.box_status(HOST, sys=sys)
    assert err.value.problem == "Could not reach gpu-box over SSH: the connection closed"


_NOT_SET_UP = (
    "LePika isn't set up on gpu-box yet.",
    "Set it up there: log in with `ssh gpu-box`, then run `lepika`.",
)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        pytest.param({"configured": False}, _NOT_SET_UP, id="not-configured"),
        pytest.param({"engine_installed": False}, _NOT_SET_UP, id="no-engine"),
        pytest.param(
            {"engine_kind": "remote"},
            ("gpu-box uses another machine's engine.", "Connect to that machine instead."),
            id="remote",
        ),
        pytest.param(
            {"engine_kind": "hosted"},
            ("gpu-box uses another machine's engine.", "Connect to that machine instead."),
            id="hosted",
        ),
        pytest.param(
            # Such a box needs no engine of its own, so "run `lepika`" would lead nowhere.
            {"engine_kind": "remote", "engine_installed": False},
            ("gpu-box uses another machine's engine.", "Connect to that machine instead."),
            id="remote-no-engine",
        ),
        pytest.param(
            {"mode": "server", "engine_api": "openai", "model": "org/repo"},
            (
                "gpu-box serves org/repo on vLLM, which the link can't carry yet.",
                "Pick a GGUF model there: log in with `ssh gpu-box`, then run `lepika model add`.",
            ),
            id="vllm",
        ),
    ],
)
def test_a_box_that_cannot_serve_is_refused_and_its_link_closed(
    change: dict[str, Any], expected: tuple[str, str]
) -> None:
    # Down as well: a refusal must come before anything is started there.
    sys = SshSystem(boxes={HOST: dataclasses.replace(DOWN, **change)})
    with pytest.raises(FriendlyError) as err:
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert (err.value.problem, err.value.fix) == expected
    assert sys.on_box() == [status_cmd()]
    assert sys.open == {}


def test_the_refusals_have_an_order() -> None:
    worst = dataclasses.replace(
        DOWN, configured=False, engine_kind="remote", engine_api="openai", model="org/repo"
    )
    problems = []
    for box in (
        worst,
        dataclasses.replace(worst, configured=True),
        dataclasses.replace(worst, configured=True, engine_kind="managed"),
    ):
        with pytest.raises(FriendlyError) as err:
            hosted.ensure_link(HOST, PORT, sys=SshSystem(boxes={HOST: box}), ui=FakeUI())
        problems.append(err.value.problem)
    assert ["set up" in problems[0], "another machine" in problems[1], "vLLM" in problems[2]] == [
        True
    ] * 3


def test_an_engine_the_box_cannot_start_closes_the_link() -> None:
    sys = SshSystem(boxes={HOST: DOWN}, up_exits={HOST: 1})
    with pytest.raises(FriendlyError) as err:
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert err.value.problem == "gpu-box could not start its engine."
    assert err.value.fix == (
        "See its message above, or log in with `ssh gpu-box`, then run `lepika doctor`."
    )
    assert sys.open == {}


def test_a_link_that_dies_while_the_engine_starts_is_out_of_reach() -> None:
    sys = SshSystem(boxes={HOST: DOWN}, up_exits={HOST: _FAILED})
    with pytest.raises(hosted.LinkUnreachable) as err:
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert err.value.problem == "Could not reach gpu-box over SSH: the connection closed"
    assert sys.open == {}


def test_ctrl_c_answered_on_the_box_is_ctrl_c_here() -> None:
    """With a pseudo-terminal the key press goes there, and comes back as an exit code."""
    sys = SshSystem(boxes={HOST: DOWN}, up_exits={HOST: 130})
    with pytest.raises(KeyboardInterrupt):
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert sys.open == {}


@pytest.mark.parametrize("action", ["status", "up"])
def test_ctrl_c_while_the_box_works_closes_the_link(action: link.Action) -> None:
    argv = link.remote_argv(HOST, link.remote_cmd(action), tty=action == "up")
    sys = SshSystem(boxes={HOST: DOWN}, raises={" ".join(argv): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert sys.on_box()[-1] == argv
    assert sys.open == {}


def test_a_link_that_will_not_close_does_not_hide_the_refusal() -> None:
    sys = SshSystem(boxes={HOST: dataclasses.replace(BOX, configured=False)}, stuck={HOST})
    with pytest.raises(FriendlyError, match="isn't set up"):
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert [e["event"] for e in events()][-1] == "link.close_failed"


def test_ctrl_c_while_an_open_link_is_given_time_leaves_it_open() -> None:
    sys = SshSystem(silent={HOST})
    sys.link_up(HOST)

    def interrupted(_seconds: float) -> None:
        raise KeyboardInterrupt

    sys.sleep = interrupted  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert sys.open == {HOST: True}


@pytest.mark.parametrize(
    ("change", "line"),
    [
        pytest.param({"gpu": ""}, "LePika 0.4.0 · Express", id="unknown-gpu"),
        pytest.param({"gpu": "none"}, "LePika 0.4.0 · Express", id="no-gpu"),
        pytest.param({"gpu": "apple"}, "LePika 0.4.0 · Express · Apple", id="apple"),
        pytest.param({"mode": "server"}, "LePika 0.4.0 · Server · NVIDIA", id="server"),
        pytest.param(
            {"lepika": "[bold]1[/bold]", "mode": "[red]x", "gpu": "[/]"},
            "LePika [bold]1[/bold] · [red]x · [/]",
            id="markup",
        ),
    ],
)
def test_what_the_box_says_is_shown_as_plain_text(
    capsys: pytest.CaptureFixture[str], change: dict[str, Any], line: str
) -> None:
    sys = SshSystem(boxes={HOST: dataclasses.replace(BOX, **change)})
    hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert capsys.readouterr().out == f"Checking gpu-box over SSH… {line}\n"


def test_nothing_the_box_says_reaches_a_command_but_its_port() -> None:
    odd = "x;touch$IFS/tmp/x"
    box = dataclasses.replace(DOWN, lepika=odd, mode=odd, model=odd, gpu=odd, engine_port=11500)
    sys = SshSystem(boxes={HOST: box})
    hosted.ensure_link(HOST, PORT, sys=sys, ui=FakeUI())
    assert not any(odd in word for cmd in sys.ssh() for word in cmd)
    assert [cmd[-1] for cmd in sys.on_box()] == [link.remote_cmd("status"), UP]


_WAY_BACK = (
    "Turn it on and run `lepika up` again, check that `ssh gpu-box` works without a prompt, "
    "or run `lepika connect --local`."
)


def test_ensure_offers_the_way_back_when_the_link_dies_under_the_status() -> None:
    sys = machine(check=[_FAILED, _FAILED, 0, 0, _FAILED], status=_FAILED, engine=(False,))
    with pytest.raises(FriendlyError) as err:
        hosted.ensure(with_hosted_engine(Config(), HOST), sys=sys, ui=FakeUI())
    assert err.value.fix == _WAY_BACK


HOSTED = with_hosted_engine(Config(), HOST)
STATUS = link.remote_cmd("status")
_VLLM = (
    "gpu-box serves org/repo on vLLM, which the link can't carry yet.",
    "Pick a GGUF model there: log in with `ssh gpu-box`, then run `lepika model add`.",
)


def linked(**kw: Any) -> SshSystem:
    """A config on `gpu-box`, saved, and its link already open."""
    save(HOSTED)
    sys = SshSystem(**kw)
    sys.link_up(HOST)
    return sys


def run_model(sys: SshSystem, action: link.Action, ref: str = "", **kw: Any) -> Config:
    return hosted.run_model(HOSTED, action, ref=ref, sys=sys, ui=kw.pop("ui", FakeUI()), **kw)


def commands(sys: SshSystem) -> list[str]:
    return [cmd[-1] for cmd in sys.on_box()]


def test_a_model_command_runs_on_the_users_terminal_and_mirrors_the_default(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys = linked()
    new = run_model(sys, "model-add", "qwen3:8b")
    add = link.remote_cmd("model-add", ref="qwen3:8b")
    assert sys.called == [link.remote_argv(HOST, add, tty=True)]
    # Asked after the command, for the new default.
    assert sys.ran == [status_cmd()]
    assert new == load() == dataclasses.replace(HOSTED, model="qwen3:8b")
    assert capsys.readouterr().out == "On gpu-box:\n"


def test_a_model_command_without_a_terminal_uses_no_pty() -> None:
    sys = linked()
    run_model(sys, "model-add", "qwen3:8b", ui=FakeUI(no_terminal=True))
    add = link.remote_cmd("model-add", ref="qwen3:8b")
    assert sys.called == [link.remote_argv(HOST, add, tty=False)]
    assert not any("-t" in cmd for cmd in sys.ssh())


def test_the_picker_is_not_opened_without_a_terminal() -> None:
    save(HOSTED)
    sys = SshSystem()
    with pytest.raises(FriendlyError) as err:
        run_model(sys, "model-add", ui=FakeUI(no_terminal=True))
    assert err.value.problem == "Choosing a model needs an answer, and there is no terminal to ask."
    assert sys.ssh() == []


def test_a_closed_link_is_reopened_for_a_model_command() -> None:
    save(HOSTED)
    sys = SshSystem(boxes={HOST: DOWN})
    run_model(sys, "model-list")
    assert sys.opened() == [HOST]
    assert [cmd[-1] for cmd in sys.called] == [UP, link.remote_cmd("model-list")]


def test_a_failed_model_command_after_a_reopen_still_mirrors_what_the_box_said() -> None:
    save(HOSTED)
    box = dataclasses.replace(BOX, model="qwen3:14b")
    sys = SshSystem(boxes={HOST: box}, model_exits={HOST: 1})
    with pytest.raises(SystemExit):
        run_model(sys, "model-add", "qwen3:8b")
    assert load().model == "qwen3:14b"
    assert sys.open == {HOST: True}


@pytest.mark.parametrize("ref", ["x;touch /tmp/x", "$(id)", "a b", "`id`", "=ls", "a\nb", "a'b"])
def test_a_ref_outside_the_character_set_runs_no_ssh(ref: str) -> None:
    save(HOSTED)
    sys = SshSystem()
    for action in ("model-add", "model-rm"):
        with pytest.raises(FriendlyError):
            run_model(sys, action, ref)
    with pytest.raises(FriendlyError):
        run_model(sys, "model-add", "qwen3:8b", quant=ref)
    assert sys.ssh() == []


@pytest.mark.parametrize("open_already", [True, False], ids=["healthy-link", "closed-link"])
def test_a_full_weight_repo_for_a_server_box_is_never_sent(open_already: bool) -> None:
    save(HOSTED)
    sys = SshSystem(boxes={HOST: dataclasses.replace(BOX, mode="server")})
    if open_already:
        sys.link_up(HOST)
    with pytest.raises(FriendlyError) as err:
        run_model(sys, "model-add", "org/repo")
    assert err.value.problem == (
        "gpu-box would serve org/repo on vLLM, which the link can't carry yet."
    )
    assert err.value.fix == "Use a GGUF build: `lepika model add hf.co/<org>/<repo>-GGUF`."
    assert commands(sys) == [STATUS]
    assert sys.open == {HOST: True}


def test_a_full_weight_repo_for_an_express_box_is_sent() -> None:
    sys = linked()
    assert run_model(sys, "model-add", "org/repo").model == "org/repo"
    assert commands(sys).count(link.remote_cmd("model-add", ref="org/repo")) == 1


def test_a_repo_picked_there_that_moves_the_box_to_vllm_is_said() -> None:
    sys = linked(boxes={HOST: dataclasses.replace(BOX, mode="server")}, picks={HOST: "org/repo"})
    with pytest.raises(FriendlyError) as err:
        run_model(sys, "model-add")
    assert (err.value.problem, err.value.fix) == _VLLM
    assert load().model == "org/repo"
    assert sys.open == {HOST: True}


@pytest.mark.parametrize("code", [1, 2])
def test_a_model_command_that_fails_ends_with_its_own_exit_code(
    capsys: pytest.CaptureFixture[str], code: int
) -> None:
    sys = linked(model_exits={HOST: code})
    with pytest.raises(SystemExit) as end:
        run_model(sys, "model-add", "qwen3:8b")
    assert end.value.code == code
    assert capsys.readouterr().out == "On gpu-box:\n"
    assert load() == HOSTED
    assert sys.open == {HOST: True}


def test_a_link_that_dies_under_a_model_command_offers_the_way_back() -> None:
    sys = linked(model_exits={HOST: _FAILED})
    with pytest.raises(FriendlyError) as err:
        run_model(sys, "model-list")
    assert err.value.problem == "Could not reach gpu-box over SSH: the connection closed"
    assert err.value.fix == _WAY_BACK


def test_ctrl_c_in_a_model_command_leaves_the_link_open() -> None:
    sys = linked(model_exits={HOST: 130})
    with pytest.raises(KeyboardInterrupt):
        run_model(sys, "model-add")
    assert sys.open == {HOST: True}
    assert load() == HOSTED


def test_nothing_the_box_says_reaches_a_model_command() -> None:
    odd = "x;touch$IFS/tmp/x"
    sys = linked(boxes={HOST: dataclasses.replace(BOX, lepika=odd, mode=odd, model=odd, gpu=odd)})
    assert run_model(sys, "model-list").model == odd
    run_model(sys, "model-rm", "qwen3:8b")
    run_model(sys, "model-add")
    assert not any(odd in word for cmd in sys.ssh() for word in cmd)


@pytest.mark.parametrize(
    ("code", "ends"),
    [
        pytest.param(1, SystemExit, id="failed"),
        pytest.param(130, KeyboardInterrupt, id="ctrl-c"),
    ],
)
def test_a_default_saved_before_a_model_command_failed_is_mirrored(
    code: int, ends: type[BaseException]
) -> None:
    sys = linked(model_exits={HOST: code}, saves_first={HOST})
    with pytest.raises(ends):
        run_model(sys, "model-add", "qwen3:8b")
    assert load() == dataclasses.replace(HOSTED, model="qwen3:8b")


def test_ctrl_c_pressed_here_still_mirrors_the_default() -> None:
    """With no pseudo-terminal the key press ends this side, not only the box's."""
    add = link.remote_cmd("model-add", ref="qwen3:8b")
    sys = linked(boxes={HOST: dataclasses.replace(BOX, model="qwen3:14b")})
    sys.raises = {" ".join(link.remote_argv(HOST, add, tty=False)): KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        run_model(sys, "model-add", "qwen3:8b", ui=FakeUI(no_terminal=True))
    assert load().model == "qwen3:14b"


@pytest.mark.parametrize(
    ("code", "ends"),
    [
        pytest.param(3, SystemExit, id="failed"),
        pytest.param(130, KeyboardInterrupt, id="ctrl-c"),
    ],
)
def test_a_status_that_fails_after_a_failure_changes_nothing(
    capsys: pytest.CaptureFixture[str], code: int, ends: type[BaseException]
) -> None:
    sys = linked(model_exits={HOST: code}, saves_first={HOST})
    sys.raises = {" ".join(status_cmd()): _TIMED_OUT}
    with pytest.raises(ends) as end:
        run_model(sys, "model-add", "qwen3:8b")
    if isinstance(end.value, SystemExit):
        assert end.value.code == code
    assert STATUS in commands(sys)
    assert load() == HOSTED
    assert capsys.readouterr().out == "On gpu-box:\n"


def test_a_link_that_died_is_not_asked_again() -> None:
    sys = linked(model_exits={HOST: _FAILED})
    with pytest.raises(FriendlyError):
        run_model(sys, "model-list")
    assert STATUS not in commands(sys)


def test_a_box_whose_lepika_is_gone_says_so() -> None:
    sys = linked(model_exits={HOST: 127})
    with pytest.raises(FriendlyError) as err:
        run_model(sys, "model-list")
    assert (err.value.problem, err.value.fix) == _NOT_INSTALLED


def test_the_install_line_is_the_readmes() -> None:
    readme = Path(__file__).parent.parent / "README.md"
    assert f"\n{hosted.INSTALL_LINE}\n" in readme.read_text(encoding="utf-8")
