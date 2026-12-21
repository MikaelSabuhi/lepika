from __future__ import annotations

import hashlib
import http.client
import io
import json
import shlex
import signal
import urllib.error
import urllib.request
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, UnansweredURL, routes

from lepika import config, health, log, mlx, ollama, paths, privacy, serving, ui
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.paths import logs_dir
from lepika.system import Response


def info_for(os_name: str) -> Machine:
    return Machine(
        os=os_name,  # type: ignore[arg-type]
        arch="x86_64",
        gpu="none",
        ram_gb=16.0,
    )


_URL = "http://127.0.0.1:11434"
INSTALLED = {"ollama": "/usr/local/bin/ollama"}


def answering(*up: bool, url: str = _URL, **kwargs: Any) -> FakeSystem:
    """A machine whose engine at `url` answers /api/version as `up` says, probe by probe.

    The last answer repeats. With no answers, a probe fails the test instead of
    reading as "down": nothing may be asked of the network at all.
    """
    if not up:
        return FakeSystem(**kwargs)
    said = [FakeResponse() if yes else OSError("connection refused") for yes in up]
    return FakeSystem(urls=routes({f"{url}/api/version": said}), **kwargs)


def test_install_ollama_macos_uses_brew() -> None:
    machine = FakeSystem(which={"brew": "/opt/homebrew/bin/brew"})
    ollama.install_ollama(info_for("macos"), sys=machine)
    assert ["brew", "install", "ollama"] in machine.ran


def test_every_brew_launch_takes_the_brew_profile_and_fresh_formula_data() -> None:
    """Every brew call starts from the brew profile: no analytics, no self-update, no
    shell tokens. The install and the upgrade check read Homebrew's current formula
    data, or `lepika update` would call a stale Ollama current for good."""
    machine = FakeSystem(
        which={"brew": "/opt/homebrew/bin/brew"},
        stdout={"brew outdated": "ollama\n"},
        environ={"HF_TOKEN": "canary", "PATH": "/bin"},
    )
    ollama.install_ollama(info_for("macos"), sys=machine)
    ollama.upgrade_ollama(info_for("macos"), sys=machine)
    assert [cmd[:2] for cmd in machine.ran] == [
        ["brew", "install"],
        ["brew", "outdated"],
        ["brew", "upgrade"],
    ]
    for cmd, kwargs in zip(machine.ran, machine.ran_kwargs, strict=True):
        assert privacy.component_for(cmd) == "brew", cmd
        env = privacy.enforce(cmd, kwargs["env"], {"HF_TOKEN": "canary", "PATH": "/bin"})
        assert env["HOMEBREW_NO_ANALYTICS"] == "1", cmd
        assert env["HOMEBREW_NO_AUTO_UPDATE"] == "1", cmd
        assert env["HOMEBREW_FORCE_API_AUTO_UPDATE"] == "1", cmd
        assert env["PATH"] == "/bin", cmd
        leaked = "HF_TOKEN" in env
        assert not leaked, "canary leaked"


def test_the_fresh_formula_switch_is_only_for_the_ollama_calls() -> None:
    """It is set per call, never in the profile every brew call takes."""
    profile = privacy.base_env("brew", {"PATH": "/bin"})
    assert "HOMEBREW_FORCE_API_AUTO_UPDATE" not in profile


def test_install_ollama_macos_without_brew_gives_download_link() -> None:
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(info_for("macos"), sys=FakeSystem())
    assert "ollama.com" in exc.value.fix


def test_install_ollama_linux_streams_official_script() -> None:
    machine = FakeSystem()
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert any("ollama.com/install.sh" in " ".join(c) for c in machine.called)
    # Streamed, not captured: the script may prompt for sudo.
    assert machine.ran == []


def _systemd(*more: str) -> dict[str, str]:
    """A Linux box with systemd on PATH; `more` names the other binaries there."""
    return {name: f"/usr/bin/{name}" for name in ("systemctl", *more)}


_DISABLE = ["sudo", "systemctl", "disable", "--now", "ollama.service"]


def test_install_ollama_linux_survives_a_failed_optional_step() -> None:
    """The script aborts on a wedged systemd long after the engine is in place."""
    machine = FakeSystem(which=_systemd("ollama"), codes={"sh -c": 1}, euid=1000)
    ollama.install_ollama(info_for("linux"), sys=machine)
    # And the service the aborted script left enabled still gets disabled.
    assert machine.called[2:] == [_DISABLE]


def test_install_ollama_linux_failure_is_friendly() -> None:
    machine = FakeSystem(codes={"sh -c": 1})
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(info_for("linux"), sys=machine)
    assert "ollama.com/download/linux" in exc.value.fix
    # A failed install has no service to disable.
    assert len(machine.called) == 1


def test_install_ollama_linux_disables_the_systemd_service_the_script_enables() -> None:
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[2:] == [_DISABLE]


def test_install_ollama_linux_without_systemctl_has_no_service_to_disable() -> None:
    machine = FakeSystem()
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert len(machine.called) == 1


def test_install_ollama_as_root_disables_the_unit_without_sudo() -> None:
    machine = FakeSystem(which=_systemd(), euid=0)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[2:] == [["systemctl", "disable", "--now", "ollama.service"]]


def test_install_ollama_without_a_uid_disables_the_unit_through_sudo() -> None:
    """Only a uid of exactly 0 is root: a system that reports none is not."""
    machine = FakeSystem(which=_systemd(), euid=None)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[2:] == [_DISABLE]


@pytest.mark.parametrize(
    "disable",
    [
        1,
        FriendlyError("Command not found: sudo", "Install sudo or run `lepika doctor`."),
        PermissionError(13, "Permission denied", "sudo"),
    ],
    ids=["exits non-zero", "no sudo", "sudo not executable"],
)
def test_install_ollama_linux_survives_a_failed_service_disable(
    disable: int | Exception,
) -> None:
    if isinstance(disable, Exception):
        machine = FakeSystem(which=_systemd(), raises={"sudo": disable}, euid=1000)
    else:
        machine = FakeSystem(which=_systemd(), codes={"sudo": disable}, euid=1000)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[2:] == [_DISABLE]


# --- the systemd drop-in that keeps the service's cloud calls off ----------------

_DROPIN = ollama.UNIT_DROPIN_SCRIPT


def _script(version: str = "") -> list[str]:
    return ollama.install_command(version)


def test_the_unit_dropin_is_a_fixed_text_that_turns_the_cloud_off() -> None:
    """Nothing spliced in, so `sh -c` runs no input; world-readable like any unit file."""
    assert _DROPIN == (
        "umask 022 && mkdir -p /etc/systemd/system/ollama.service.d && "
        "printf '%s\\n' '[Service]' 'Environment=OLLAMA_NO_CLOUD=1' "
        "> /etc/systemd/system/ollama.service.d/lepika-privacy.conf"
    )


def test_linux_install_writes_dropin_before_script() -> None:
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called == [["sudo", "sh", "-c", _DROPIN], _script(), _DISABLE]


def test_linux_install_as_root_writes_dropin_without_sudo() -> None:
    machine = FakeSystem(which=_systemd(), euid=0)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[0] == ["sh", "-c", _DROPIN]


def test_linux_install_without_systemctl_skips_dropin() -> None:
    machine = FakeSystem()
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called == [_script()]


@pytest.mark.parametrize(
    "failure",
    [
        1,
        FriendlyError("Command not found: sudo", "Install sudo or run `lepika doctor`."),
        PermissionError(13, "Permission denied", "sudo"),
    ],
    ids=["exits non-zero", "no sudo", "sudo not executable"],
)
def test_dropin_failure_does_not_block_install(failure: int | Exception) -> None:
    """The unit is disabled right after the script anyway: the drop-in is a second guard."""
    dropin = " ".join(["sudo", "sh", "-c", _DROPIN])
    if isinstance(failure, Exception):
        machine = FakeSystem(which=_systemd(), raises={dropin: failure}, euid=1000)
    else:
        machine = FakeSystem(which=_systemd(), codes={dropin: failure}, euid=1000)
    ollama.install_ollama(info_for("linux"), sys=machine)
    assert machine.called[1:] == [_script(), _DISABLE]
    events = [json.loads(line) for line in (logs_dir() / "lepika.log").read_text().splitlines()]
    failed = [e for e in events if e["event"] == "ollama.unit_dropin.failed"]
    assert [e["level"] for e in failed] == ["warning"]


def test_write_unit_dropin_says_whether_it_wrote() -> None:
    assert ollama.write_unit_dropin(sys=FakeSystem(which=_systemd())) is True
    assert ollama.write_unit_dropin(sys=FakeSystem()) is False
    refused = FakeSystem(which=_systemd(), codes={"sudo sh -c": 1})
    assert ollama.write_unit_dropin(sys=refused) is False


def test_linux_upgrade_writes_dropin_before_script() -> None:
    """The script may enable the unit again: its next start keeps the cloud off too."""
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.upgrade_ollama(info_for("linux"), version="0.40.21", sys=machine)
    assert machine.called == [["sudo", "sh", "-c", _DROPIN], _script("0.40.21")]


@pytest.mark.parametrize(
    "unit",
    [(False, False), (True, False), (False, True)],
    ids=["disabled by LePika", "enabled, stopped", "running, not enabled"],
)
def test_upgrade_writes_the_dropin_for_a_unit_the_user_does_not_run(
    unit: tuple[bool, bool],
) -> None:
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.upgrade_ollama(info_for("linux"), version="0.40.21", unit=unit, sys=machine)
    assert machine.called == [["sudo", "sh", "-c", _DROPIN], _script("0.40.21")]


def test_upgrade_never_changes_a_service_the_user_runs() -> None:
    """Enabled and running before the upgrade: the user's own Ollama, which LePika asks
    about once (`ollama_cloud.offer`) rather than changing on its own."""
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.upgrade_ollama(info_for("linux"), version="0.40.21", unit=(True, True), sys=machine)
    assert machine.called == [_script("0.40.21")]
    events = [json.loads(line) for line in (logs_dir() / "lepika.log").read_text().splitlines()]
    skipped = [e for e in events if e["event"] == "ollama.unit_dropin.skipped"]
    assert [(e["level"], e["reason"]) for e in skipped] == [("info", "user_service")]


def test_upgrade_writes_the_dropin_when_systemd_could_not_say() -> None:
    """An unread state is no evidence of a service the user runs, and the script is
    about to enable and start the unit: the privacy default applies."""
    machine = FakeSystem(which=_systemd(), euid=1000)
    ollama.upgrade_ollama(info_for("linux"), version="0.40.21", unit=None, sys=machine)
    assert machine.called[0] == ["sudo", "sh", "-c", _DROPIN]


def test_linux_upgrade_survives_a_failed_dropin() -> None:
    machine = FakeSystem(which=_systemd(), codes={"sudo sh -c": 1}, euid=1000)
    ollama.upgrade_ollama(info_for("linux"), sys=machine)
    assert machine.called[1:] == [_script()]


def test_start_ollama_spawns_serve_with_its_log(isolated_home: Path) -> None:
    """Detached by `System.spawn`, whose flags per OS are pinned in test_system."""
    machine = FakeSystem(environ={"HOME": "/h"})
    ollama.start_ollama(sys=machine)
    assert machine.spawned == [
        (
            ["ollama", "serve"],
            {
                "HOME": "/h",
                "OLLAMA_NO_CLOUD": "1",
                "OLLAMA_CONTEXT_LENGTH": str(config.DEFAULT_CONTEXT_LENGTH),
                "OLLAMA_HOST": "127.0.0.1:11434",
            },
            logs_dir() / "ollama.log",
        )
    ]


def test_start_ollama_missing_binary_is_friendly() -> None:
    with pytest.raises(FriendlyError) as exc:
        ollama.start_ollama(sys=FakeSystem(missing={"ollama"}))
    assert "PATH" in exc.value.problem
    assert not paths.pid_file("ollama").exists()


def test_start_ollama_records_the_pid(isolated_home: Path) -> None:
    """Without the pid file a mode switch cannot tell our Ollama from anyone else's."""
    ollama.start_ollama(sys=FakeSystem(spawn_pid=5151))
    assert paths.pid_file("ollama").read_text() == "5151"


def test_stop_ollama_no_pidfile_returns_false(isolated_home: Path) -> None:
    """An Ollama LePika did not start (brew, systemd, tray app) is never ours to stop."""
    # No URL is answered: a probe would fail the test, and a signal is recorded.
    machine = answering()
    assert ollama.stop_ollama("linux", _URL, sys=machine) is False
    assert (machine.requested, machine.ran, machine.signals) == ([], [], [])


def test_stop_ollama_malformed_pidfile_is_cleaned_up(isolated_home: Path) -> None:
    pf = paths.pid_file("ollama")
    pf.write_text("not-a-pid\n")
    machine = answering(True)
    assert ollama.stop_ollama("linux", _URL, sys=machine) is False
    assert machine.signals == []
    assert not pf.exists()


@pytest.mark.parametrize("content", ["0", "-5\n"])
def test_stop_ollama_nonpositive_pid_is_never_signalled(isolated_home: Path, content: str) -> None:
    """`os.kill(0, ...)` signals the whole process group; 0 and negatives never reach kill."""
    pf = paths.pid_file("ollama")
    pf.write_text(content)
    machine = answering(True)
    assert ollama.stop_ollama("linux", _URL, sys=machine) is False
    assert machine.signals == []
    assert not pf.exists()


def test_stop_ollama_stale_pidfile_is_never_signalled(isolated_home: Path) -> None:
    """After a reboot the recorded pid can belong to a stranger — the API decides (rule 7)."""
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    machine = answering(False, stdout=OLLAMA_PS)
    stopped = ollama.stop_ollama("linux", _URL, sys=machine)
    assert stopped is False
    assert machine.signals == []
    # Nothing answering settles it: the process table is not even asked.
    assert machine.ran == []
    assert not pf.exists()


# A process listing that says pid 4242 (or 1) really is an Ollama.
OLLAMA_PS = {
    "ps -p 4242": "/usr/local/bin/ollama\n",
    "ps -p 1": "/usr/local/bin/ollama\n",
    "tasklist": '"ollama.exe","4242","Console","1","94,208 K"\n',
}


def _probed(machine: FakeSystem) -> list[str]:
    return [request.full_url for request in machine.requested]


def test_stop_ollama_signals_when_the_api_answers(isolated_home: Path) -> None:
    paths.pid_file("ollama").write_text("4242")
    url = "http://gpu-box.local:11434"
    machine = answering(True, False, url=url, stdout=OLLAMA_PS)
    stopped = ollama.stop_ollama("linux", url, sys=machine)
    assert stopped is True
    assert machine.signals == [(4242, signal.SIGTERM)]
    # Probed where the config says the engine is, not on the local default.
    assert _probed(machine) == [f"{url}/api/version"] * 2
    assert machine.ran == [["ps", "-p", "4242", "-o", "comm="]]
    assert not paths.pid_file("ollama").exists()


def test_stop_ollama_passes_the_engine_key_to_the_probe(isolated_home: Path) -> None:
    """A keyed engine answers 401 without the key, which would read as "already down"."""
    paths.pid_file("ollama").write_text("4242")
    machine = answering(True, False, stdout=OLLAMA_PS)
    ollama.stop_ollama("linux", _URL, key="s3cret", sys=machine)
    keys = [request.get_header("Authorization") for request in machine.requested]
    assert keys == ["Bearer s3cret", "Bearer s3cret"]


class Waiting(FakeSystem):
    """Records, at each wait between shutdown checks, whether the pid file is still there."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.kept: list[bool] = []

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        self.kept.append(paths.pid_file("ollama").exists())


def test_stop_ollama_waits_for_the_engine_to_actually_exit(isolated_home: Path) -> None:
    """Ollama unloads models on the way out; port 11434 is only free once it is gone."""
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    said = [FakeResponse(), FakeResponse(), FakeResponse(), OSError("connection refused")]
    machine = Waiting(urls=routes({f"{_URL}/api/version": said}), stdout=OLLAMA_PS)
    stopped = ollama.stop_ollama("linux", _URL, sys=machine)
    assert stopped is True
    # The pid file is what a retry would need: it stays until the engine is gone.
    assert machine.kept == [True, True]
    assert machine.slept == [1, 1]
    assert not pf.exists()


def test_stop_ollama_that_never_dies_is_friendly_and_keeps_the_pid_file(
    isolated_home: Path,
) -> None:
    """Returning True here would send the wizard straight into a busy port 11434."""
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    machine = answering(True, stdout=OLLAMA_PS)
    with pytest.raises(FriendlyError) as exc:
        ollama.stop_ollama("linux", _URL, attempts=2, sys=machine)
    assert "still answering" in exc.value.problem
    assert "ollama serve" in exc.value.fix
    # Left behind on purpose: the next attempt still needs to know which pid is ours.
    assert pf.read_text() == "4242"


def test_stop_ollama_never_signals_a_pid_that_is_not_an_ollama(isolated_home: Path) -> None:
    """`ollama.pid` outlives `lepika down`, so a reboot can recycle it onto a stranger."""
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    safari = {"ps -p 4242": "/Applications/Safari.app/Contents/MacOS/Safari\n"}
    machine = answering(True, stdout=safari)
    stopped = ollama.stop_ollama("linux", _URL, sys=machine)
    assert stopped is False
    assert machine.signals == []
    assert not pf.exists()


def test_stop_ollama_windows_checks_tasklist_then_taskkills(isolated_home: Path) -> None:
    paths.pid_file("ollama").write_text("4242")
    machine = answering(True, False, stdout=OLLAMA_PS)
    stopped = ollama.stop_ollama("windows", _URL, sys=machine)
    assert stopped is True
    # Windows has no SIGTERM.
    assert machine.signals == []
    assert machine.ran == [
        ["tasklist", "/FI", "PID eq 4242", "/FO", "CSV", "/NH"],
        ["taskkill", "/PID", "4242", "/T", "/F"],
    ]
    assert not paths.pid_file("ollama").exists()


def test_stop_ollama_windows_leaves_a_pid_that_is_not_an_ollama_alone(isolated_home: Path) -> None:
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    notepad = {"tasklist": '"notepad.exe","4242","Console","1","9,208 K"\n'}
    machine = answering(True, stdout=notepad)
    assert ollama.stop_ollama("windows", _URL, sys=machine) is False
    assert machine.ran == [["tasklist", "/FI", "PID eq 4242", "/FO", "CSV", "/NH"]]
    assert not pf.exists()


def test_stop_ollama_permission_error_is_not_fatal(isolated_home: Path) -> None:
    """A truncated pid can parse to a live foreign pid — refusing it is not a crash."""
    pf = paths.pid_file("ollama")
    pf.write_text("1")
    denied = {1: PermissionError(1, "Operation not permitted")}
    machine = answering(True, False, stdout=OLLAMA_PS, signal_errors=denied)
    assert ollama.stop_ollama("linux", _URL, sys=machine) is True
    assert machine.signals == [(1, signal.SIGTERM)]
    assert not pf.exists()


def test_stop_ollama_survives_a_process_that_is_already_gone(isolated_home: Path) -> None:
    """The engine can exit between the probe and the signal: the wait decides."""
    pf = paths.pid_file("ollama")
    pf.write_text("4242")
    gone = {4242: ProcessLookupError(3, "No such process")}
    machine = answering(True, False, stdout=OLLAMA_PS, signal_errors=gone)
    assert ollama.stop_ollama("linux", _URL, sys=machine) is True
    assert machine.signals == [(4242, signal.SIGTERM)]
    assert not pf.exists()


def test_ensure_ollama_skips_install_and_start_when_running() -> None:
    machine = answering(True, which=INSTALLED)
    ollama.ensure_ollama(info_for("linux"), context_length=16384, sys=machine)
    assert machine.ran == []
    assert machine.spawned == []
    assert machine.looked_up == ["ollama"]


def test_ensure_ollama_installs_when_ollama_is_not_on_the_path() -> None:
    """Asked when it is needed: nothing found means install, then use what answers."""
    machine = answering(True, which={"brew": "/opt/homebrew/bin/brew"})
    ollama.ensure_ollama(info_for("macos"), context_length=16384, sys=machine)
    assert machine.ran == [["brew", "install", "ollama"]]
    assert machine.looked_up[0] == "ollama"
    assert machine.spawned == []


def test_ensure_ollama_probes_the_url_it_is_given() -> None:
    """A configured remote engine must be probed there, not on the local default."""
    url = "http://gpu-box.local:11434"
    machine = answering(True, url=url, which=INSTALLED)
    ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert _probed(machine) == [f"{url}/api/version"]
    # The engine it manages is probed without a key.
    assert [r.get_header("Authorization") for r in machine.requested] == [None]
    assert machine.spawned == []


def test_wait_for_raises_after_timeout() -> None:
    with pytest.raises(FriendlyError):
        health.wait_for(lambda: False, seconds=3, what="Ollama API", sys=FakeSystem())


def test_wait_until_true_at_once_does_not_sleep() -> None:
    fake = FakeSystem()
    checks: list[int] = []

    def ready() -> bool:
        checks.append(1)
        return True

    assert health.wait_until(ready, 5, sys=fake) is True
    assert (len(checks), fake.slept) == (1, [])


def test_wait_until_true_on_the_third_check_sleeps_twice() -> None:
    fake = FakeSystem()
    answers = iter([False, False, True])
    assert health.wait_until(lambda: next(answers), 5, sys=fake) is True
    assert fake.slept == [1, 1]


def test_wait_until_never_sleeps_after_every_check_and_is_false() -> None:
    fake = FakeSystem()
    checks: list[int] = []

    def ready() -> bool:
        checks.append(1)
        return False

    assert health.wait_until(ready, 4, sys=fake) is False
    assert (len(checks), fake.slept) == (4, [1, 1, 1, 1])


def _info(os_name: str, arch: str, gpu: str) -> Machine:
    return Machine(os_name, arch, gpu, 32.0)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("os_name", "arch", "gpu", "expected"),
    [
        ("macos", "arm64", "apple", True),
        # NVIDIA amd64: `ensure_mlx` installs Ollama's MLX bundle on the import path.
        ("linux", "x86_64", "nvidia", True),
        ("windows", "amd64", "nvidia", True),
        ("linux", "aarch64", "nvidia", False),  # no MLX-CUDA bundle for arm64 (Jetson)
        # An Intel Mac with nvidia-smi: no MLX bundle for macOS, only the arm64 build.
        ("macos", "x86_64", "nvidia", False),
        ("macos", "x86_64", "none", False),
        ("linux", "x86_64", "none", False),
        ("windows", "amd64", "none", False),
    ],
)
def test_import_allowed_needs_an_mlx_capable_machine(
    os_name: str, arch: str, gpu: str, expected: bool
) -> None:
    assert serving.import_allowed(config.Config(), _info(os_name, arch, gpu)) is expected


def test_import_allowed_is_express_only_and_needs_our_own_engine() -> None:
    mac = _info("macos", "arm64", "apple")
    assert serving.import_allowed(config.Config(mode="server"), mac) is False
    assert serving.import_allowed(config.Config(engine_managed=False), mac) is False


def test_ollama_install_dir_mirrors_install_sh(tmp_path: Path) -> None:
    exe = tmp_path / "usr" / "local" / "bin" / "ollama"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    linux = FakeSystem(which={"ollama": str(exe)})
    assert mlx.ollama_install_dir("linux", sys=linux) == tmp_path / "usr" / "local"
    win = tmp_path / "Programs" / "Ollama" / "ollama.exe"
    win.parent.mkdir(parents=True)
    win.write_text("")
    windows = FakeSystem(which={"ollama": str(win)})
    assert mlx.ollama_install_dir("windows", sys=windows) == win.parent
    assert mlx.ollama_install_dir("linux", sys=FakeSystem()) is None


def test_mlx_present_looks_for_the_cuda_backend_dir(tmp_path: Path) -> None:
    assert mlx.mlx_present(tmp_path) is False
    (tmp_path / "lib" / "ollama" / "mlx_cuda_v13").mkdir(parents=True)
    assert mlx.mlx_present(tmp_path) is True


def test_cuda_major_parses_nvidia_smi_and_defaults_to_zero() -> None:
    smi = "| NVIDIA-SMI 580.65   Driver Version: 580.65   CUDA Version: 13.0  |"
    assert mlx.cuda_major(sys=FakeSystem(stdout={"nvidia-smi": smi})) == 13
    assert mlx.cuda_major(sys=FakeSystem(stdout={"nvidia-smi": "no gpu"})) == 0
    gone = FriendlyError("Command not found: nvidia-smi", "Install it.")
    assert mlx.cuda_major(sys=FakeSystem(raises={"nvidia-smi": gone})) == 0


def test_cuda_major_bounds_a_wedged_driver() -> None:
    """A hung `nvidia-smi` must not stall the import: the probe is timed out and reads as 0."""
    timed_out = FriendlyError("nvidia-smi timed out after 15s.", "Try again.")
    machine = FakeSystem(raises={"nvidia-smi": timed_out})
    assert mlx.cuda_major(sys=machine) == 0
    seen = machine.ran_kwargs
    assert seen[0]["timeout"] == 15
    assert seen[0]["log"] is False and seen[0]["check"] is False


# What `nvidia-smi` prints on a driver new enough for the MLX bundle.
SMI13 = {"nvidia-smi": "CUDA Version: 13.0"}


class Installs(FakeSystem):
    """A machine whose streamed installer leaves the MLX runner where tar would."""

    def __init__(self, root: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.root = root

    def call(self, cmd: Sequence[str], *, env: Mapping[str, str] | None = None) -> int:
        (self.root / "lib" / "ollama" / "mlx_cuda_v13").mkdir()
        return super().call(cmd, env=env)


def _linux_install(tmp_path: Path, with_mlx: bool = False) -> tuple[Path, dict[str, str]]:
    """A standard Linux install under `tmp_path`, and a PATH with it and the pipeline."""
    root = tmp_path / "usr" / "local"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "ollama").write_text("")
    (root / "lib" / "ollama").mkdir(parents=True)
    if with_mlx:
        (root / "lib" / "ollama" / "mlx_cuda_v13").mkdir()
    return root, {"ollama": str(root / "bin" / "ollama"), **_PIPELINE}


# The rest of the Linux pipeline, on PATH.
_PIPELINE = {name: f"/usr/bin/{name}" for name in ("zstd", "curl", "tar")}

NVIDIA_LINUX = Machine("linux", "x86_64", "nvidia", 64.0)
NVIDIA_WINDOWS = Machine("windows", "amd64", "nvidia", 64.0)


class NeverProbes(FakeSystem):
    def which(self, name: str) -> str | None:
        pytest.fail("macOS must not probe for a binary")


def test_ensure_mlx_is_a_no_op_on_macos_and_when_the_bundle_is_present(tmp_path: Path) -> None:
    _root, which = _linux_install(tmp_path, with_mlx=True)
    # macOS returns before it looks at anything: every effect is faked, and none is used.
    mac = NeverProbes(stdout=SMI13)
    mlx.ensure_mlx(Machine("macos", "arm64", "apple", 32.0), sys=mac)
    assert (mac.ran, mac.called, mac.write_probes) == ([], [], [])
    linux = FakeSystem(which=which, stdout=SMI13)
    mlx.ensure_mlx(NVIDIA_LINUX, sys=linux)
    assert linux.called == []
    # The bundle is already there, so the driver is never asked about either.
    assert linux.ran == []


def test_ensure_mlx_installs_the_linux_bundle_with_sudo_when_needed(
    tmp_path: Path, isolated_home: Path
) -> None:
    root, which = _linux_install(tmp_path)
    machine = Installs(root, which=which, stdout=SMI13, writable=False)
    mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    script = machine.called[0][2]
    assert machine.called[0][:2] == ["sh", "-c"]
    assert mlx.MLX_BUNDLE["linux"] in script
    assert "zstd -d" in script and "sudo tar" in script and str(root) in script
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "engine.mlx_install"
    assert entry["result"] == "success"


def test_ensure_mlx_skips_sudo_for_a_writable_install(tmp_path: Path) -> None:
    root, which = _linux_install(tmp_path)
    machine = Installs(root, which=which, stdout=SMI13, writable=True)
    mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    # "sudo tar", not "sudo": the tmp_path this test extracts into is named after it.
    assert "sudo tar" not in machine.called[0][2] and "| tar -xf" in machine.called[0][2]
    # tar writes into lib/ollama, so that is the directory whose permissions decide.
    assert machine.write_probes == [root / "lib" / "ollama"]


def test_ensure_mlx_quotes_an_awkward_linux_install_dir(tmp_path: Path) -> None:
    root = tmp_path / "my dir$1" / "usr" / "local"
    (root / "bin").mkdir(parents=True)
    (root / "lib" / "ollama").mkdir(parents=True)
    which = {"ollama": str(root / "bin" / "ollama"), **_PIPELINE}
    machine = Installs(root, which=which, stdout=SMI13, writable=True)
    mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    # A space would split the argument and `$1` would expand: sh sees neither.
    assert shlex.quote(str(root)) in machine.called[0][2]


def test_ensure_mlx_installs_the_windows_zip_with_powershell(tmp_path: Path) -> None:
    root = tmp_path / "Programs" / "Ollama"
    (root / "lib" / "ollama").mkdir(parents=True)
    (root / "ollama.exe").write_text("")
    machine = Installs(root, which={"ollama": str(root / "ollama.exe")}, stdout=SMI13)
    mlx.ensure_mlx(NVIDIA_WINDOWS, sys=machine)
    assert machine.called[0][:3] == ["powershell", "-NoProfile", "-Command"]
    assert mlx.MLX_BUNDLE["windows"] in machine.called[0][3]
    assert "Expand-Archive" in machine.called[0][3]


def test_ensure_mlx_quotes_an_apostrophe_in_the_windows_install_dir(tmp_path: Path) -> None:
    root = tmp_path / "O'Brien" / "Programs" / "Ollama"
    (root / "lib" / "ollama").mkdir(parents=True)
    (root / "ollama.exe").write_text("")
    machine = Installs(root, which={"ollama": str(root / "ollama.exe")}, stdout=SMI13)
    mlx.ensure_mlx(NVIDIA_WINDOWS, sys=machine)
    script = machine.called[0][3]
    # Doubled, not raw: a lone `'` would end the string PowerShell is parsing.
    assert f"-DestinationPath '{str(root).replace(chr(39), chr(39) * 2)}'" in script
    assert "O''Brien" in script
    # A 1 GB download must not go through the progress bar or the IE parser.
    assert "$ProgressPreference = 'SilentlyContinue'" in script
    assert "-UseBasicParsing" in script


def test_ensure_mlx_refuses_an_old_driver(tmp_path: Path) -> None:
    _root, which = _linux_install(tmp_path)
    machine = FakeSystem(which=which, stdout={"nvidia-smi": "CUDA Version: 12.8"})
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    assert "CUDA 13" in exc.value.problem


@pytest.mark.parametrize("missing", ["curl", "tar"])
def test_ensure_mlx_needs_curl_and_tar_on_linux(tmp_path: Path, missing: str) -> None:
    """The pipeline is `curl | zstd | tar`; a missing link fails halfway through a gigabyte."""
    _root, which = _linux_install(tmp_path)
    del which[missing]
    machine = FakeSystem(which=which, stdout=SMI13)
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    assert exc.value.problem == "Installing Ollama's MLX engine bundle needs curl and tar."
    assert "sudo apt install curl tar" in exc.value.fix
    assert machine.called == []  # nothing downloaded before the pipeline could run


def test_ensure_mlx_needs_zstd_on_linux(tmp_path: Path) -> None:
    root, _ = _linux_install(tmp_path)
    machine = FakeSystem(which={"ollama": str(root / "bin" / "ollama")}, stdout=SMI13)
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    assert "zstd" in exc.value.problem


def test_ensure_mlx_refuses_a_non_standard_install(tmp_path: Path) -> None:
    exe = tmp_path / "snap" / "bin" / "ollama"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    machine = FakeSystem(which={"ollama": str(exe)}, stdout=SMI13)
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    # The probed directory is named: "not a standard install" alone is not actionable.
    assert f"{tmp_path / 'snap'} is not a standard Ollama install" in exc.value.problem
    assert mlx.MLX_BUNDLE["linux"] in exc.value.fix


def test_ensure_mlx_reads_a_missing_binary_as_a_stale_path(tmp_path: Path) -> None:
    """A shell opened before OllamaSetup.exe ran has no `ollama` — that is not a broken install."""
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_WINDOWS, sys=FakeSystem(stdout=SMI13))
    assert exc.value.problem == "Ollama is installed but not on your PATH yet."
    assert "open a new one" in exc.value.fix
    assert "standard Ollama install" not in exc.value.problem


def test_ensure_mlx_failed_install_is_friendly(tmp_path: Path, isolated_home: Path) -> None:
    _root, which = _linux_install(tmp_path)
    machine = FakeSystem(which=which, stdout=SMI13, codes={"sh -c": 1})
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    assert "MLX engine bundle failed" in exc.value.problem
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["result"] == "failed"


def test_ensure_mlx_refuses_when_the_installer_reports_success_but_the_bundle_is_absent(
    tmp_path: Path, isolated_home: Path
) -> None:
    """Exit 0 is not proof: a truncated archive unpacks cleanly and leaves no runner."""
    _root, which = _linux_install(tmp_path)
    machine = FakeSystem(which=which, stdout=SMI13)
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_LINUX, sys=machine)
    assert "MLX engine bundle failed" in exc.value.problem
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["result"] == "failed"


def test_ollama_store_prefers_the_env_then_the_service_dir_then_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk an import fills: OLLAMA_MODELS, else the systemd store, else ~/.ollama."""
    # The path the official install script gives the systemd service.
    assert Path("/usr/share/ollama/.ollama") == mlx._SERVICE_STORE
    service = tmp_path / "usr" / "share" / "ollama" / ".ollama"
    monkeypatch.setattr(mlx, "_SERVICE_STORE", service)
    configured = FakeSystem(environ={"OLLAMA_MODELS": "/mnt/models"})
    assert mlx.ollama_store(sys=configured) == Path("/mnt/models")
    assert mlx.ollama_store(sys=FakeSystem()) == Path.home() / ".ollama"
    # An empty value is not a configured path.
    empty = FakeSystem(environ={"OLLAMA_MODELS": ""})
    assert mlx.ollama_store(sys=empty) == Path.home() / ".ollama"
    service.mkdir(parents=True)
    assert mlx.ollama_store(sys=FakeSystem()) == service
    assert mlx.ollama_store(sys=configured) == Path("/mnt/models")


def test_ollama_env_sets_the_context_length_from_config() -> None:
    env = ollama.ollama_env(16384, environ={"PATH": "/usr/bin"})
    assert env["OLLAMA_CONTEXT_LENGTH"] == "16384"
    assert env["PATH"] == "/usr/bin"


def test_ollama_env_has_no_cloud_and_no_shell_token() -> None:
    env = ollama.ollama_env(16384, {"HF_TOKEN": "canary", "PATH": "/bin"})
    assert env["OLLAMA_NO_CLOUD"] == "1"
    leaked = "HF_TOKEN" in env
    assert not leaked, "canary leaked"


def test_ollama_env_lets_the_shell_win() -> None:
    """Like HF_TOKEN: a value the user just exported is fresher than the file."""
    env = ollama.ollama_env(16384, environ={"OLLAMA_CONTEXT_LENGTH": "65536"})
    assert env["OLLAMA_CONTEXT_LENGTH"] == "65536"


def test_a_shell_ollama_host_never_reaches_the_engine() -> None:
    env = ollama.ollama_env(16384, {"OLLAMA_HOST": "0.0.0.0"})
    assert env["OLLAMA_HOST"] == "127.0.0.1:11434"


@pytest.mark.parametrize(
    ("url", "bind"),
    [
        ("http://127.0.0.1:11500", "127.0.0.1:11500"),
        ("http://localhost:11434", "127.0.0.1:11434"),
        ("http://[::1]:11434", "[::1]:11434"),
        ("http://192.168.1.5:11434", "127.0.0.1:11434"),  # managed: never network-facing
        ("http://0.0.0.0:11434", "127.0.0.1:11434"),
        ("http://[::]:11434", "127.0.0.1:11434"),
        ("http://127.0.0.1", "127.0.0.1:11434"),
    ],
)
def test_bind_address_is_always_loopback(url: str, bind: str) -> None:
    assert ollama.bind_address(url) == bind


@pytest.mark.parametrize("url", ["http://127.0.0.1:port", "http://127.0.0.1:99999", "http://[::1"])
def test_bind_address_of_a_malformed_url_is_friendly(url: str) -> None:
    """config.toml is the user's to edit, and only the scheme is checked on load."""
    with pytest.raises(FriendlyError) as exc:
        ollama.bind_address(url)
    assert "engine_url" in exc.value.fix


def test_start_ollama_passes_the_context_length_to_serve() -> None:
    machine = FakeSystem(environ={"HOME": "/h"})
    ollama.start_ollama(context_length=8192, sys=machine)
    cmd, env, _log = machine.spawned[0]
    assert cmd == ["ollama", "serve"]
    assert env["OLLAMA_CONTEXT_LENGTH"] == "8192"
    assert env["HOME"] == "/h"


def test_ensure_ollama_starts_the_engine_with_the_configured_context_length(
    isolated_home: Path,
) -> None:
    # Down when asked, up once started.
    machine = answering(False, True, which=INSTALLED)
    ollama.ensure_ollama(info_for("linux"), context_length=8192, sys=machine)
    _, env, _log = machine.spawned[0]
    assert env["OLLAMA_CONTEXT_LENGTH"] == "8192"


def test_ensure_ollama_starts_the_engine_on_the_configured_port(isolated_home: Path) -> None:
    url = "http://127.0.0.1:11500"
    machine = answering(
        False, True, url=url, which=INSTALLED, environ={"OLLAMA_HOST": "0.0.0.0:11500"}
    )
    ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    _, env, _log = machine.spawned[0]
    assert env["OLLAMA_HOST"] == "127.0.0.1:11500"
    assert (paths.lepika_home() / "ollama.bind").read_text() == "127.0.0.1:11500"


_UNANSWERABLE = ["http://192.168.1.5:11434", "http://gpu-box:11434", "http://127.0.0.1"]


@pytest.mark.parametrize("url", _UNANSWERABLE)
def test_an_engine_is_never_started_for_an_address_it_cannot_answer_on(
    isolated_home: Path, url: str
) -> None:
    """It listens on loopback only, so waiting for it anywhere else can only time out."""
    machine = answering(False, url=url, which=INSTALLED)
    with pytest.raises(FriendlyError) as exc:
        ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert exc.value.problem == (
        f"engine_url ({url}) must be a loopback address with a port for an engine LePika starts."
    )
    assert str(paths.lepika_home() / "config.toml") in exc.value.fix
    assert f"lepika connect {url}" in exc.value.fix
    assert machine.spawned == []
    assert _probed(machine) == [f"{url}/api/version"]  # refused at once, nothing waited for


@pytest.mark.parametrize("url", ["http://localhost:11434", "http://[::1]:11434"])
def test_an_engine_is_started_for_every_loopback_address(isolated_home: Path, url: str) -> None:
    machine = answering(False, True, url=url, which=INSTALLED)
    ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert len(machine.spawned) == 1


@pytest.mark.parametrize("url", _UNANSWERABLE)
def test_an_engine_already_answering_is_adopted_whatever_its_address(
    isolated_home: Path, url: str
) -> None:
    machine = answering(True, url=url, which=INSTALLED)
    assert not ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert machine.spawned == []


def test_our_engine_is_not_stopped_when_it_could_not_be_started_again(
    isolated_home: Path,
) -> None:
    """Started before the bind was pinned and reached over the LAN: refused before the
    stop, so the error does not also cost the user a running engine."""
    url = "http://192.168.1.5:11434"
    paths.pid_file("ollama").write_text("4242")
    machine = answering(
        True, url=url, which=INSTALLED, stdout={"ps -p 4242": "/usr/local/bin/ollama\n"}
    )
    with pytest.raises(FriendlyError) as exc:
        ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert "loopback" in exc.value.problem
    assert machine.signals == []
    assert machine.spawned == []


def test_context_note_when_someone_elses_engine_was_already_up(isolated_home: Path) -> None:
    """The tray app or brew started it: our env never reached it, so say how to set it."""
    machine = answering(True)
    note = ollama.context_note(
        info_for("windows"), config.Config(context_length=16384), sys=machine
    )
    assert note is not None
    assert "16384" in note
    assert "Settings" in note  # the Windows app has a Context length setting


def test_context_note_on_posix_says_to_restart(isolated_home: Path) -> None:
    note = ollama.context_note(info_for("linux"), config.Config(), sys=answering(True))
    assert note is not None
    assert "lepika up" in note


def test_context_note_is_silent_when_nothing_was_running(isolated_home: Path) -> None:
    machine = answering(False)
    assert ollama.context_note(info_for("linux"), config.Config(), sys=machine) is None
    assert _probed(machine) == [f"{_URL}/api/version"]
    assert machine.ran == []  # nothing answering: no pid to check


def test_context_note_asks_the_engine_the_config_names(isolated_home: Path) -> None:
    """The engine `lepika up` adopts is the one at `engine_url`, wherever that is."""
    url = "http://127.0.0.1:11500"
    machine = answering(True, url=url)
    cfg = config.Config(engine_url=url)
    assert ollama.context_note(info_for("linux"), cfg, sys=machine) is not None
    assert _probed(machine) == [f"{url}/api/version"]
    # A managed engine takes no key.
    assert [r.get_header("Authorization") for r in machine.requested] == [None]


def test_context_note_is_silent_for_our_own_engine(isolated_home: Path) -> None:
    """An Ollama LePika started got the env at launch; the note would be noise."""
    paths.pid_file("ollama").write_text("4242")
    machine = answering(True, stdout={"ps -p 4242": "/usr/local/bin/ollama\n"})
    assert ollama.context_note(info_for("linux"), config.Config(), sys=machine) is None
    assert machine.ran == [["ps", "-p", "4242", "-o", "comm="]]


def test_context_note_is_silent_for_a_remote_engine(isolated_home: Path) -> None:
    cfg = config.Config(engine_managed=False, engine_url="http://gpu-box:11435")
    # No answers: asking the remote engine would fail the test.
    assert ollama.context_note(info_for("linux"), cfg, sys=FakeSystem()) is None


def test_context_note_is_silent_in_server_mode_without_asking(isolated_home: Path) -> None:
    """The container gets the setting from `.env`; there is nothing to note or probe."""
    cfg = config.Config(mode="server")
    assert ollama.context_note(info_for("linux"), cfg, sys=FakeSystem()) is None


class OurEngine(FakeSystem):
    """An Ollama LePika started, as `ensure_ollama` sees it: answering until signalled,
    answering again once something starts a new one. `dies` False: a signal is ignored."""

    def __init__(self, environ: dict[str, str] | None = None) -> None:
        super().__init__(
            stdout={"ps -p 4242": "/usr/local/bin/ollama\n"},
            which=INSTALLED,
            environ=environ if environ is not None else {},
            urls=self._version,
        )
        self.up = True
        self.dies = True

    def _version(self, request: urllib.request.Request) -> Response:
        if request.full_url != f"{_URL}/api/version":
            raise UnansweredURL(request.full_url)
        if not self.up:
            raise OSError("connection refused")
        return FakeResponse()

    def signal(self, pid: int, sig: int) -> None:
        super().signal(pid, sig)
        if self.dies:
            self.up = False

    def spawn(self, cmd: Sequence[str], *, env: Mapping[str, str], log: Path) -> int:
        self.up = True
        return super().spawn(cmd, env=env, log=log)

    @property
    def killed(self) -> list[int]:
        return [pid for pid, _sig in self.signals]

    def ensure(self, context_length: int) -> bool:
        return ollama.ensure_ollama(info_for("linux"), context_length=context_length, sys=self)


def test_ensure_ollama_restarts_our_engine_when_the_context_length_changed(
    isolated_home: Path,
) -> None:
    """The README's recipe: edit context_length, run `lepika up`. `down` leaves our
    engine running, so without a restart the new value never reaches it."""
    engine = OurEngine()
    ollama.start_ollama(context_length=16384, sys=engine)
    engine.ensure(context_length=8192)
    assert engine.killed == [4242]
    assert engine.spawned[-1][1]["OLLAMA_CONTEXT_LENGTH"] == "8192"


def test_ensure_ollama_leaves_our_engine_alone_when_the_context_length_matches(
    isolated_home: Path,
) -> None:
    """A restart unloads every model: only a changed setting is worth that."""
    engine = OurEngine()
    ollama.start_ollama(context_length=16384, sys=engine)
    engine.ensure(context_length=16384)
    assert engine.killed == []
    assert len(engine.spawned) == 1


def test_ensure_ollama_restarts_our_engine_that_predates_the_context_setting(
    isolated_home: Path,
) -> None:
    """LePika 0.1.x started Ollama without OLLAMA_CONTEXT_LENGTH and recorded only the
    pid: that engine runs at Ollama's 4096, and an upgrade must not keep it there."""
    paths.pid_file("ollama").write_text("4242")
    engine = OurEngine()
    engine.ensure(context_length=16384)
    assert engine.killed == [4242]
    assert engine.spawned[-1][1]["OLLAMA_CONTEXT_LENGTH"] == "16384"


def test_ensure_ollama_never_restarts_an_engine_it_did_not_start(isolated_home: Path) -> None:
    """brew services, systemd, the tray app: `context_note` explains, nothing is signalled."""
    engine = OurEngine()
    engine.ensure(context_length=8192)
    assert engine.killed == []
    assert engine.spawned == []


def test_ensure_ollama_compares_against_the_shell_override(isolated_home: Path) -> None:
    """A shell OLLAMA_CONTEXT_LENGTH wins over config.toml at launch; the same shell on
    the next `up` asks for the same value, so restarting would change nothing."""
    engine = OurEngine(environ={"OLLAMA_CONTEXT_LENGTH": "65536"})
    ollama.start_ollama(context_length=16384, sys=engine)
    engine.ensure(context_length=16384)
    assert engine.killed == []


def test_ensure_ollama_restart_that_cannot_stop_the_engine_says_to_rerun_up(
    isolated_home: Path,
) -> None:
    engine = OurEngine()
    ollama.start_ollama(context_length=16384, sys=engine)
    engine.dies = False
    with pytest.raises(FriendlyError) as exc:
        engine.ensure(context_length=8192)
    assert "lepika up" in exc.value.fix


def _restart_reasons() -> list[str]:
    log_file = logs_dir() / log.LOG_FILE
    text = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    return [line["reason"] for line in lines if line["event"] == "engine.restart"]


def test_start_ollama_records_the_privacy_fingerprint(isolated_home: Path) -> None:
    ollama.start_ollama(context_length=16384, sys=OurEngine())
    record = paths.lepika_home() / "ollama.privacy"
    assert record.read_text() == privacy.fingerprint("ollama")


@pytest.mark.parametrize("recorded", [None, "0123456789abcdef"])
def test_owned_ollama_restarted_once_on_new_fingerprint(
    isolated_home: Path, recorded: str | None
) -> None:
    """An engine LePika started before its privacy settings changed keeps the old
    environment until it restarts; `down` leaves it running, so `up` restarts it."""
    paths.pid_file("ollama").write_text("4242")
    (paths.lepika_home() / "ollama.context").write_text("16384")
    if recorded is not None:
        (paths.lepika_home() / "ollama.privacy").write_text(recorded)
    engine = OurEngine()
    assert engine.ensure(context_length=16384) is True
    assert engine.killed == [4242]
    assert len(engine.spawned) == 1
    assert _restart_reasons() == ["privacy"]
    # Once: the engine it started carries the current fingerprint.
    assert engine.ensure(context_length=16384) is False
    assert engine.killed == [4242]
    assert len(engine.spawned) == 1


def test_adopted_ollama_never_restarted_for_privacy(isolated_home: Path) -> None:
    """brew services, systemd, the tray app: no pid file, so never LePika's to restart."""
    engine = OurEngine()
    assert engine.ensure(context_length=16384) is False
    assert engine.killed == []
    assert engine.spawned == []


def test_an_engine_started_before_the_bind_was_pinned_is_restarted_once(
    isolated_home: Path,
) -> None:
    """Started when a shell OLLAMA_HOST still reached it, it may be listening on every
    interface; `down` leaves it running, so `up` restarts it."""
    paths.pid_file("ollama").write_text("4242")
    (paths.lepika_home() / "ollama.context").write_text("16384")
    (paths.lepika_home() / "ollama.privacy").write_text(privacy.fingerprint("ollama"))
    engine = OurEngine(environ={"OLLAMA_HOST": "0.0.0.0"})
    assert engine.ensure(context_length=16384) is True
    assert engine.killed == [4242]
    assert [env["OLLAMA_HOST"] for _, env, _log in engine.spawned] == ["127.0.0.1:11434"]
    assert _restart_reasons() == ["bind"]
    assert engine.ensure(context_length=16384) is False
    assert engine.killed == [4242]
    assert len(engine.spawned) == 1


def test_a_different_bind_record_restarts_nothing(isolated_home: Path) -> None:
    """`engine_url` moved to a port another Ollama answers on: that one is adopted, and
    ours, recorded on the old port, is not what answers there."""
    url = "http://127.0.0.1:11500"
    machine = answering(
        True, url=url, which=INSTALLED, stdout={"ps -p 4242": "/usr/local/bin/ollama\n"}
    )
    ollama.start_ollama(context_length=16384, sys=machine)
    assert (paths.lepika_home() / "ollama.bind").read_text() == "127.0.0.1:11434"
    restarted = ollama.ensure_ollama(info_for("linux"), context_length=16384, url=url, sys=machine)
    assert restarted is False
    assert machine.signals == []
    assert len(machine.spawned) == 1


def test_an_adopted_engine_is_never_restarted_for_its_bind(isolated_home: Path) -> None:
    """Current in everything but the bind record, and no pid file: not LePika's to touch."""
    (paths.lepika_home() / "ollama.context").write_text("16384")
    (paths.lepika_home() / "ollama.privacy").write_text(privacy.fingerprint("ollama"))
    engine = OurEngine()
    assert engine.ensure(context_length=16384) is False
    assert engine.killed == []
    assert engine.spawned == []


def test_context_restart_is_not_reported_as_a_privacy_restart(isolated_home: Path) -> None:
    engine = OurEngine()
    ollama.start_ollama(context_length=16384, sys=engine)
    assert engine.ensure(context_length=8192) is False
    assert engine.killed == [4242]
    assert _restart_reasons() == ["context_length"]


def test_install_command_is_one_fixed_program_with_the_version_as_an_argument() -> None:
    script = ollama.OLLAMA_INSTALL_SCRIPT
    assert ollama.install_command("0.40.21") == ["sh", "-c", script, "sh", "0.40.21"]
    # Passed as $1, never spliced into the program, so it cannot inject shell.
    assert "0.40.21" not in script
    assert ollama.install_command() == ["sh", "-c", script, "sh", ""]


_FIRST = "https://ollama.com/download/ollama-linux-amd64.tar.zst"
_LATEST = "https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst"


def _tagged(version: str, arch: str = "amd64") -> str:
    return (
        f"https://github.com/ollama/ollama/releases/download/v{version}/ollama-linux-{arch}.tar.zst"
    )


def test_latest_release_follows_the_scripts_download_redirect() -> None:
    sys = FakeSystem(locations={_FIRST: _LATEST, _LATEST: _tagged("0.40.21")})
    assert ollama.latest_linux_release("x86_64", sys=sys) == "0.40.21"
    assert sys.head_requests == [(_FIRST, 5.0), (_LATEST, 5.0)]


def test_latest_release_reads_a_direct_tag_redirect() -> None:
    sys = FakeSystem(locations={_FIRST: _tagged("0.41.0")})
    assert ollama.latest_linux_release("x86_64", sys=sys) == "0.41.0"
    assert sys.head_requests == [(_FIRST, 5.0)]


@pytest.mark.parametrize("arch", ["aarch64", "arm64"])
def test_latest_release_asks_for_the_machines_archive(arch: str) -> None:
    first = "https://ollama.com/download/ollama-linux-arm64.tar.zst"
    sys = FakeSystem(locations={first: _tagged("0.40.21", "arm64")})
    assert ollama.latest_linux_release(arch, sys=sys) == "0.40.21"
    assert [url for url, _ in sys.head_requests] == [first]


def test_latest_release_is_none_without_a_request_for_an_unknown_arch() -> None:
    sys = FakeSystem()
    assert ollama.latest_linux_release("riscv64", sys=sys) is None
    assert sys.head_requests == []


def test_latest_release_never_asks_an_unknown_host() -> None:
    sys = FakeSystem(locations={_FIRST: "https://portal.example/login?session=abc"})
    assert ollama.latest_linux_release("x86_64", sys=sys) is None
    assert len(sys.head_requests) == 1
    text = (logs_dir() / "lepika.log").read_text()
    entry = json.loads(text.splitlines()[-1])
    assert entry["event"] == "ollama.update.latest_unknown"
    assert entry["host"] == "portal.example"
    assert "session=abc" not in text


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (urllib.error.URLError("offline"), "URLError"),
        (TimeoutError(), "TimeoutError"),
        (http.client.RemoteDisconnected("x"), "RemoteDisconnected"),
        (None, "no_redirect"),
        (
            "http://github.com/ollama/ollama/releases/download/v0.40.21/ollama-linux-amd64.tar.zst",
            "unexpected_redirect",
        ),
        ("https://github.com/ollama/ollama/releases/download/latest/x", "unexpected_redirect"),
        (_tagged("0.40.21-beta"), "unreadable_version"),
        ("https://[bad", "unexpected_redirect"),
    ],
    ids=[
        "offline",
        "timeout",
        "disconnected",
        "no-location",
        "plain-http",
        "garbled",
        "unreadable-tag",
        "malformed",
    ],
)
def test_latest_release_is_none_when_the_probe_fails(
    answer: str | BaseException | None, reason: str
) -> None:
    sys = FakeSystem(locations={_FIRST: answer})
    assert ollama.latest_linux_release("x86_64", sys=sys) is None
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "ollama.update.latest_unknown"
    assert entry["reason"] == reason


def test_latest_release_gives_up_after_two_hops_of_the_same_alias() -> None:
    sys = FakeSystem(locations={_FIRST: _LATEST, _LATEST: _LATEST})
    assert ollama.latest_linux_release("x86_64", sys=sys) is None
    assert len(sys.head_requests) == 2
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["reason"] == "too_many_redirects"


@pytest.mark.parametrize(
    ("installed", "target", "due"),
    [
        ("0.40.21", "0.40.21", False),
        ("0.40.20", "0.40.21", True),
        ("0.40.22-rc1", "0.40.21", False),
        ("0.40.21-rc1", "0.40.21", True),
        ("0.40.21", "0.40.21-rc2", False),
        ("v0.40.21", "0.40.21", False),
        (None, "0.40.21", True),
        ("0.40.21", None, True),
        ("0.0.0-g1234abc", "0.40.21", True),
    ],
)
def test_release_due(installed: str | None, target: str | None, due: bool) -> None:
    assert ollama.release_due(installed, target) is due


# The macOS app bundle's own executable (CFBundleExecutable "Ollama", built into
# Contents/MacOS by scripts/build_darwin.sh), beside the server binary it ships in
# Contents/Resources — which the `ollama` on PATH links to, so it is LePika's too.
_MAC_PS = (
    "/sbin/launchd\n"
    "/Applications/Ollama.app/Contents/MacOS/Ollama\n"
    "/Applications/Ollama.app/Contents/Resources/ollama\n"
    "/usr/bin/login\n"
)
# What `ps` lists when only the server binary from the bundle runs: `lepika up`'s own.
_MAC_PS_SERVER_ONLY = "/sbin/launchd\n/Applications/Ollama.app/Contents/Resources/ollama\n"
# app/ollama.iss: `#define MyAppExeName "ollama app.exe"`.
_WIN_APP = '"ollama app.exe","5120","Console","1","61,440 K"\r\n'
# tasklist's line when nothing matches; translated on a non-English Windows.
_WIN_NONE = "INFO: No tasks are running which match the specified criteria.\r\n"
_WIN_TASKLIST = ["tasklist", "/FI", "IMAGENAME eq ollama app.exe", "/FO", "CSV", "/NH"]


@pytest.mark.parametrize(
    ("listed", "running"),
    [
        (_MAC_PS, True),
        (_MAC_PS_SERVER_ONLY, False),
        ("/sbin/launchd\n/opt/homebrew/bin/ollama\n", False),
        # A copy run from Downloads is moved to a randomised path before it starts.
        ("/private/var/folders/x/AppTranslocation/1F/d/Ollama.app/Contents/MacOS/Ollama\n", True),
        ("", False),
    ],
)
def test_desktop_app_running_on_macos_reads_ps(listed: str, running: bool) -> None:
    machine = FakeSystem(stdout={"ps": listed})
    assert ollama.desktop_app_running("macos", sys=machine) is running
    assert machine.ran == [["ps", "-axo", "comm="]]
    assert machine.ran_kwargs[0]["log"] is False
    assert machine.ran_kwargs[0]["check"] is False


@pytest.mark.parametrize(
    ("listed", "running"),
    [
        (_WIN_APP, True),
        ('"Ollama App.exe","5120","Console","1","61,440 K"\r\n', True),
        (_WIN_NONE, False),
        ("INFO: Es werden keine Aufgaben mit den angegebenen Kriterien ausgeführt.\r\n", False),
        ('"ollama.exe","4242","Console","1","94,208 K"\r\n', False),
        ("", False),
    ],
)
def test_desktop_app_running_on_windows_reads_tasklist(listed: str, running: bool) -> None:
    machine = FakeSystem(stdout={"tasklist": listed})
    assert ollama.desktop_app_running("windows", sys=machine) is running
    assert machine.ran == [_WIN_TASKLIST]
    assert machine.ran_kwargs[0]["log"] is False
    assert machine.ran_kwargs[0]["check"] is False


def test_desktop_app_running_on_linux_asks_nothing() -> None:
    """Ollama ships no desktop app for Linux."""
    machine = FakeSystem()
    assert ollama.desktop_app_running("linux", sys=machine) is False
    assert machine.ran == []


def _undecodable() -> UnicodeDecodeError:
    """What `text=True` raises on a German Windows: tasklist writes its OEM code page
    (cp850, where ü is 0x81) and Python decodes with the ANSI one (cp1252)."""
    try:
        "Kriterien ausgeführt.".encode("cp850").decode("cp1252")
    except UnicodeDecodeError as exc:
        return exc
    raise AssertionError("cp1252 decoded 0x81")  # pragma: no cover


@pytest.mark.parametrize(("os_name", "program"), [("windows", "tasklist"), ("macos", "ps")])
def test_a_process_list_that_cannot_be_decoded_is_no_desktop_app(
    os_name: str, program: str
) -> None:
    machine = FakeSystem(raises={program: _undecodable()})
    assert ollama.desktop_app_running(os_name, sys=machine) is False


@pytest.mark.parametrize(("os_name", "program"), [("windows", "tasklist"), ("linux", "ps")])
def test_a_pid_whose_listing_cannot_be_decoded_is_never_signalled(
    isolated_home: Path, os_name: str, program: str
) -> None:
    """Undecodable means unproven: the pid is not treated as our Ollama (rule 7)."""
    paths.pid_file("ollama").write_text("4242")
    machine = answering(True, raises={program: _undecodable()})
    assert ollama.stop_ollama(os_name, _URL, sys=machine) is False
    assert machine.signals == []
    assert not any(cmd[0] == "taskkill" for cmd in machine.ran)


@pytest.mark.parametrize("os_name", ["macos", "windows"])
def test_desktop_app_running_is_bounded_by_a_timeout(os_name: str) -> None:
    machine = FakeSystem()
    ollama.desktop_app_running(os_name, sys=machine)
    assert machine.ran_kwargs[0]["timeout"] == 20


@pytest.mark.parametrize(
    ("codes", "state", "expected"),
    [
        ({}, "enabled\n", (True, True)),
        ({"systemctl is-enabled": 1, "systemctl is-active": 3}, "disabled\n", (False, False)),
        ({"systemctl is-enabled": 1}, "", None),  # a refused bus prints no state
    ],
)
def test_unit_state_is_public_for_other_modules(
    codes: dict[str, int], state: str, expected: tuple[bool, bool] | None
) -> None:
    fake = FakeSystem(
        which={"systemctl": "/usr/bin/systemctl"},
        stdout={"systemctl is-enabled": state},
        codes=codes,
    )
    assert ollama.unit_state(sys=fake) == expected
    assert not hasattr(ollama, "_unit_state")


def test_unit_state_without_systemd_is_unknown() -> None:
    assert ollama.unit_state(sys=FakeSystem()) is None


# Ollama's standalone Windows build: a zip per platform, and one checksum file per release.
_RELEASES = "https://github.com/ollama/ollama/releases"
_WIN_TAG = f"{_RELEASES}/download/v0.40.21"
_WIN_ZIP = "ollama-windows-amd64.zip"
_ROCM_ZIP = "ollama-windows-amd64-rocm.zip"
_MLX_ZIP = "ollama-windows-amd64-mlx.zip"
WIN_NVIDIA = Machine("windows", "amd64", "nvidia", 32.0)
WIN_CPU = Machine("windows", "amd64", "none", 32.0)
WIN_ARM = Machine("windows", "arm64", "none", 32.0)
_STANDALONE = {"ollama.exe": b"MZ 0.40.21", "lib/ollama/ggml-base.dll": b"runner"}
_HF_CANARY = "hf_CANARYwindowsDownload000000000000000"


def _zip(members: Mapping[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _windows_release(
    assets: Mapping[str, bytes],
    *,
    sums: Mapping[str, str] | None = None,
    **kwargs: Any,
) -> FakeSystem:
    """A Windows machine whose GitHub answers release v0.40.21 with `assets`, each listed
    in sha256sum.txt as Ollama publishes it unless `sums` says otherwise."""
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in assets.items()}
    digests |= dict(sums or {})
    listing = "".join(f"{digest}  ./{name}\n" for name, digest in digests.items())
    table: dict[str, Any] = {f"{_WIN_TAG}/sha256sum.txt": FakeResponse(listing.encode())}
    for name, data in assets.items():
        table[f"{_WIN_TAG}/{name}"] = FakeResponse(data, headers={"Content-Length": str(len(data))})
    first = next(iter(assets))
    kwargs.setdefault("environ", {"HF_TOKEN": _HF_CANARY})
    return FakeSystem(
        platform="win32",
        architecture="AMD64",
        locations={f"{_RELEASES}/latest/download/{first}": f"{_WIN_TAG}/{first}"},
        urls=routes(table),
        **kwargs,
    )


def _leftovers(home: Path) -> list[str]:
    """Anything an install left beside `ollama_dir()`: a temp zip or a staging folder."""
    if not home.exists():
        return []
    return sorted(p.name for p in home.iterdir() if p.name.startswith((".ollama", "ollama.")))


def test_windows_install_downloads_zip_not_winget(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    face = FakeUI()
    monkeypatch.setattr(ui, "REAL", face)
    data = _zip(_STANDALONE)
    machine = _windows_release({_WIN_ZIP: data})
    ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert not any(c[0] == "winget" for c in machine.ran + machine.called)
    assert (paths.ollama_dir() / "ollama.exe").read_bytes() == b"MZ 0.40.21"
    assert (paths.ollama_dir() / "lib" / "ollama" / "ggml-base.dll").is_file()
    assert [r.full_url for r in machine.requested] == [
        f"{_WIN_TAG}/sha256sum.txt",
        f"{_WIN_TAG}/{_WIN_ZIP}",
    ]
    assert face.progress_labels == [f"Downloading {_WIN_ZIP}"]
    assert face.reports[-1] == (len(data), len(data))
    assert _leftovers(isolated_home) == []
    # Anonymous: no credential of any kind travels with a release download.
    headers = " ".join(str(r.header_items()) for r in machine.requested)
    leaked = _HF_CANARY in headers
    assert not leaked, "canary leaked"
    assert not any(r.has_header("Authorization") for r in machine.requested)


def test_windows_install_resolves_the_release_once_from_githubs_latest_alias() -> None:
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert machine.head_requests == [(f"{_RELEASES}/latest/download/{_WIN_ZIP}", 5.0)]


def test_latest_release_reads_githubs_alias_for_any_asset() -> None:
    sys = FakeSystem(
        locations={f"{_RELEASES}/latest/download/{_WIN_ZIP}": f"{_WIN_TAG}/{_WIN_ZIP}"}
    )
    assert ollama.latest_release(_WIN_ZIP, sys=sys) == "0.40.21"


def test_windows_install_without_a_release_is_friendly() -> None:
    machine = FakeSystem(
        platform="win32",
        locations={f"{_RELEASES}/latest/download/{_WIN_ZIP}": urllib.error.URLError("offline")},
    )
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert "internet" in exc.value.fix
    assert machine.requested == []


def test_windows_install_on_arm_takes_the_arm_build_alone() -> None:
    arm = "ollama-windows-arm64.zip"
    machine = _windows_release({arm: _zip(_STANDALONE)})
    ollama.install_ollama(WIN_ARM, sys=machine)
    assert [r.full_url for r in machine.requested][1:] == [f"{_WIN_TAG}/{arm}"]
    assert (paths.ollama_dir() / "ollama.exe").is_file()


def test_windows_install_without_nvidia_adds_amds_runtime_to_the_same_folder() -> None:
    rocm = _zip({"lib/ollama/rocm/amdhip64.dll": b"hip"})
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE), _ROCM_ZIP: rocm})
    ollama.install_ollama(WIN_CPU, sys=machine)
    assert [r.full_url for r in machine.requested][1:] == [
        f"{_WIN_TAG}/{_WIN_ZIP}",
        f"{_WIN_TAG}/{_ROCM_ZIP}",
    ]
    assert (paths.ollama_dir() / "ollama.exe").is_file()
    assert (paths.ollama_dir() / "lib" / "ollama" / "rocm" / "amdhip64.dll").is_file()


@pytest.mark.parametrize(
    "member",
    ["../evil.dll", "lib/../../evil.dll", "/evil.dll", "C:/evil.dll", "C:evil.dll", "..\\evil.dll"],
)
def test_windows_zip_rejects_path_traversal(isolated_home: Path, member: str) -> None:
    machine = _windows_release({_WIN_ZIP: _zip({**_STANDALONE, member: b"x"})})
    with pytest.raises(FriendlyError):
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert not paths.ollama_dir().exists()
    assert not (isolated_home.parent / "evil.dll").exists()
    assert _leftovers(isolated_home) == []


def test_windows_zip_rejects_a_symlink(isolated_home: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in _STANDALONE.items():
            archive.writestr(name, data)
        link = zipfile.ZipInfo("lib/escape")
        link.external_attr = 0o120777 << 16  # S_IFLNK | 0777, as zip stores a symlink
        archive.writestr(link, "../../..")
    machine = _windows_release({_WIN_ZIP: buffer.getvalue()})
    with pytest.raises(FriendlyError):
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert not paths.ollama_dir().exists()
    assert _leftovers(isolated_home) == []


def test_windows_checksum_mismatch_is_friendly_error(isolated_home: Path) -> None:
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)}, sums={_WIN_ZIP: "0" * 64})
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert "checksum" in exc.value.problem
    assert not paths.ollama_dir().exists()
    assert _leftovers(isolated_home) == []


def test_windows_install_refuses_an_asset_the_checksum_file_does_not_list() -> None:
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    machine.urls = routes({f"{_WIN_TAG}/sha256sum.txt": FakeResponse(b"")})
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert "checksum" in exc.value.problem
    assert [r.full_url for r in machine.requested] == [f"{_WIN_TAG}/sha256sum.txt"]
    assert not paths.ollama_dir().exists()


def test_windows_install_checks_disk_space_before_downloading(isolated_home: Path) -> None:
    data = _zip(_STANDALONE)
    machine = _windows_release({_WIN_ZIP: data}, free=2 * len(data) - 1)
    with pytest.raises(FriendlyError) as exc:
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert "free" in exc.value.problem
    assert not paths.ollama_dir().exists()
    assert _leftovers(isolated_home) == []


def test_windows_download_that_drops_is_friendly_and_leaves_nothing(isolated_home: Path) -> None:
    data = _zip(_STANDALONE)
    machine = _windows_release({_WIN_ZIP: data})
    dropped = FakeResponse(data, headers={"Content-Length": str(len(data))}, fails=TimeoutError())
    listing = f"{hashlib.sha256(data).hexdigest()}  ./{_WIN_ZIP}\n".encode()
    machine.urls = routes(
        {f"{_WIN_TAG}/sha256sum.txt": FakeResponse(listing), f"{_WIN_TAG}/{_WIN_ZIP}": dropped}
    )
    with pytest.raises(FriendlyError):
        ollama.install_ollama(WIN_NVIDIA, sys=machine)
    assert not paths.ollama_dir().exists()
    assert _leftovers(isolated_home) == []


def test_a_failed_windows_update_leaves_the_installed_build_whole(isolated_home: Path) -> None:
    old = paths.ollama_dir()
    old.mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ old")
    # Verified, but not a zip: extraction fails after the checksum passed.
    machine = _windows_release({_WIN_ZIP: b"not a zip"})
    with pytest.raises(FriendlyError):
        ollama.install_windows(WIN_NVIDIA, sys=machine)
    assert (old / "ollama.exe").read_bytes() == b"MZ old"
    assert _leftovers(isolated_home) == []


def test_a_windows_update_replaces_the_whole_folder(isolated_home: Path) -> None:
    old = paths.ollama_dir()
    (old / "lib" / "ollama").mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ old")
    (old / "lib" / "ollama" / "gone.dll").write_bytes(b"old runner")
    swapped: list[bool] = []
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    ollama.install_windows(
        WIN_NVIDIA,
        "0.40.21",
        sys=machine,
        before_swap=lambda: swapped.append((old / "ollama.exe").read_bytes() == b"MZ old"),
    )
    assert swapped == [True]  # called once, with the old build still in place
    assert (old / "ollama.exe").read_bytes() == b"MZ 0.40.21"
    assert not (old / "lib" / "ollama" / "gone.dll").exists()
    assert _leftovers(isolated_home) == []
    assert machine.head_requests == []  # the version was given: nothing to resolve


def test_a_windows_build_in_use_is_left_whole_and_said_so(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = paths.ollama_dir()
    old.mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ old")
    rename = Path.rename

    def locked(self: Path, target: Any) -> Path:
        if self == old:  # what Windows answers for a folder whose ollama.exe runs
            raise PermissionError(13, "in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    with pytest.raises(FriendlyError) as exc:
        ollama.install_windows(WIN_NVIDIA, "0.40.21", sys=machine)
    assert "in use" in exc.value.problem
    assert (old / "ollama.exe").read_bytes() == b"MZ old"
    assert _leftovers(isolated_home) == []
    # Retried before giving up, for a bounded while: never a real sleep in a test.
    assert len(machine.slept) > 1
    assert 5 <= sum(machine.slept) <= 10


def test_a_windows_build_locked_for_a_moment_is_still_replaced(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows lets go of a stopped ollama.exe's files a moment after it exits, and a
    virus scanner may hold them briefly too: one refusal is not the answer."""
    old = paths.ollama_dir()
    old.mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ old")
    rename = Path.rename
    refusals = [PermissionError(13, "in use")]

    def locked_once(self: Path, target: Any) -> Path:
        if self == old and refusals:
            raise refusals.pop()
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked_once)
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    ollama.install_windows(WIN_NVIDIA, "0.40.21", sys=machine)
    assert (old / "ollama.exe").read_bytes() == b"MZ 0.40.21"
    assert len(machine.slept) == 1
    assert _leftovers(isolated_home) == []


def test_a_windows_update_keeps_an_installed_mlx_engine() -> None:
    old = paths.ollama_dir()
    (old / "lib" / "ollama" / "mlx_cuda_v13").mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ old")
    bundle = _zip({"lib/ollama/mlx_cuda_v13/mlx.dll": b"mlx"})
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE), _MLX_ZIP: bundle})
    ollama.install_windows(WIN_NVIDIA, "0.40.21", sys=machine)
    assert mlx.mlx_present(old)
    assert [r.full_url for r in machine.requested][1:] == [
        f"{_WIN_TAG}/{_WIN_ZIP}",
        f"{_WIN_TAG}/{_MLX_ZIP}",
    ]


def _standalone_installed() -> Path:
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    return exe


def test_binary_prefers_path_then_bundled() -> None:
    windows = FakeSystem(platform="win32")
    assert mlx.ollama_binary(sys=windows) == "ollama"  # nothing at all: as before
    assert mlx.ollama_path(sys=windows) is None
    exe = _standalone_installed()
    assert mlx.ollama_binary(sys=windows) == str(exe)
    assert mlx.ollama_path(sys=windows) == str(exe)
    desktop = "C:\\Users\\u\\AppData\\Local\\Programs\\Ollama\\ollama.exe"
    on_path = FakeSystem(platform="win32", which={"ollama": desktop})
    # PATH first: a desktop app or the user's own install stays the one LePika runs.
    assert mlx.ollama_binary(sys=on_path) == "ollama"
    assert mlx.ollama_path(sys=on_path) == desktop
    # Only Windows ever has LePika's own build.
    assert mlx.ollama_binary(sys=FakeSystem(platform="linux")) == "ollama"
    assert mlx.ollama_path(sys=FakeSystem(platform="linux")) is None


def test_an_ollama_on_path_is_never_upgraded_by_lepika() -> None:
    """The desktop app or the user's own install: LePika neither downloads over it nor
    runs its installer again."""
    _standalone_installed()
    machine = FakeSystem(platform="win32", which={"ollama": "C:\\Ollama\\ollama.exe"})
    ollama.upgrade_ollama(WIN_NVIDIA, version="0.40.21", sys=machine)
    assert machine.ran == [] and machine.called == []
    assert machine.requested == [] and machine.head_requests == []


def test_the_standalone_engine_starts_with_ollamas_privacy_profile() -> None:
    exe = _standalone_installed()
    machine = FakeSystem(platform="win32", environ={"HF_TOKEN": _HF_CANARY})
    ollama.start_ollama(sys=machine)
    argv, env, _log = machine.spawned[0]
    assert argv == [str(exe), "serve"]
    # The full path still names Ollama's profile, so `RealSystem` enforces it.
    assert privacy.component_for(argv) == "ollama"
    leaked = _HF_CANARY in env.values()
    assert not leaked, "canary leaked"


def test_ensure_ollama_runs_the_standalone_build_without_installing() -> None:
    exe = _standalone_installed()
    machine = answering(False, True, platform="win32")
    ollama.ensure_ollama(WIN_NVIDIA, context_length=16384, sys=machine)
    assert machine.head_requests == []
    assert machine.spawned[0][0] == [str(exe), "serve"]


def test_the_standalone_version_is_read_from_its_own_binary() -> None:
    exe = _standalone_installed()
    machine = FakeSystem(platform="win32", stdout={f"{exe} --version": "ollama version is 0.40.21"})
    assert ollama.ollama_binary_version(sys=machine) == "0.40.21"


def test_mlx_finds_the_standalone_install_dir() -> None:
    exe = _standalone_installed()
    found = mlx.ollama_install_dir("windows", sys=FakeSystem(platform="win32"))
    assert found == exe.parent.resolve()


def _desktop_installed(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """The desktop app's ollama.exe under a LOCALAPPDATA in `tmp_path`, and that env."""
    local = tmp_path / "AppData" / "Local"
    exe = local / "Programs" / "Ollama" / "ollama.exe"
    (exe.parent / "lib" / "ollama").mkdir(parents=True)
    exe.write_bytes(b"MZ desktop")
    return exe, {"LOCALAPPDATA": str(local)}


def test_the_desktop_app_counts_when_this_shell_has_it_off_path(tmp_path: Path) -> None:
    """OllamaSetup.exe puts it on the PATH of shells opened after it ran: an open one
    would otherwise download LePika's own build over a working install."""
    exe, environ = _desktop_installed(tmp_path)
    _standalone_installed()  # the desktop app still comes first
    machine = FakeSystem(platform="win32", environ=environ)
    assert mlx.ollama_path(sys=machine) == str(exe)
    assert mlx.ollama_binary(sys=machine) == str(exe)
    assert mlx.desktop_build(sys=machine)
    assert not mlx.own_build(sys=machine)
    assert mlx.ollama_install_dir("windows", sys=machine) == exe.parent.resolve()
    # Only on Windows: elsewhere the same variable names nothing LePika runs.
    assert mlx.ollama_path(sys=FakeSystem(platform="linux", environ=environ)) is None


def test_ensure_ollama_runs_an_off_path_desktop_app_without_installing(tmp_path: Path) -> None:
    exe, environ = _desktop_installed(tmp_path)
    machine = answering(False, True, platform="win32", environ=environ)
    ollama.ensure_ollama(WIN_NVIDIA, context_length=16384, sys=machine)
    assert machine.head_requests == []
    assert all(r.full_url.endswith("/api/version") for r in machine.requested)
    assert machine.spawned[0][0] == [str(exe), "serve"]


def _moved_aside() -> Path:
    """A swap that moved the build aside and could put neither build in its place."""
    old = paths.ollama_dir().with_name("ollama.old")
    (old / "lib" / "ollama").mkdir(parents=True)
    (old / "ollama.exe").write_bytes(b"MZ 0.40.20")
    return old


def test_a_build_left_moved_aside_is_put_back_before_it_is_looked_for() -> None:
    old = _moved_aside()
    machine = FakeSystem(platform="win32")
    exe = paths.ollama_dir() / "ollama.exe"
    assert mlx.ollama_path(sys=machine) == str(exe)
    assert exe.read_bytes() == b"MZ 0.40.20"
    assert not old.exists()
    assert mlx.own_build(sys=machine)


def test_a_build_left_moved_aside_is_put_back_before_an_install(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next swap clears `ollama.old` first: without this the only build would go."""
    _moved_aside()
    seen: list[bytes] = []
    rename = Path.rename

    def recorded(self: Path, target: Any) -> Path:
        if self.name == "ollama" and Path(target).name == "ollama.old":
            seen.append((self / "ollama.exe").read_bytes())
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", recorded)
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    ollama.install_windows(WIN_NVIDIA, "0.40.21", sys=machine)
    assert seen == [b"MZ 0.40.20"]  # what was moved aside again is the recovered build
    assert (paths.ollama_dir() / "ollama.exe").read_bytes() == b"MZ 0.40.21"


def test_an_install_clears_the_temp_zips_an_interrupted_one_left(isolated_home: Path) -> None:
    home = paths.ollama_dir().parent
    home.mkdir(parents=True, exist_ok=True)
    (home / ".ollama-abc123.zip").write_bytes(b"partial")
    (home / "config.toml").write_text('mode = "express"\n')
    machine = _windows_release({_WIN_ZIP: _zip(_STANDALONE)})
    ollama.install_windows(WIN_NVIDIA, "0.40.21", sys=machine)
    assert _leftovers(isolated_home) == []
    assert (home / "config.toml").exists()


def _own_build_for_mlx() -> Path:
    exe = paths.ollama_dir() / "ollama.exe"
    (exe.parent / "lib" / "ollama").mkdir(parents=True)
    exe.write_bytes(b"MZ")
    return exe


def test_the_mlx_engine_of_lepikas_own_build_comes_from_its_release(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bundle of the release that runs, checked against its checksums: never
    ollama.com's latest, which may not match it, through PowerShell."""
    monkeypatch.setattr(ui, "REAL", FakeUI())
    exe = _own_build_for_mlx()
    bundle = _zip({"lib/ollama/mlx_cuda_v13/mlx.dll": b"mlx"})
    machine = _windows_release(
        {_MLX_ZIP: bundle}, stdout={**SMI13, f"{exe} --version": "ollama version is 0.40.21"}
    )
    mlx.ensure_mlx(NVIDIA_WINDOWS, sys=machine)
    assert mlx.mlx_present(exe.parent)
    assert machine.called == []
    assert [r.full_url for r in machine.requested] == [
        f"{_WIN_TAG}/sha256sum.txt",
        f"{_WIN_TAG}/{_MLX_ZIP}",
    ]
    assert machine.head_requests == []
    assert _leftovers(isolated_home) == []


def test_the_mlx_engine_of_lepikas_own_build_is_verified(isolated_home: Path) -> None:
    exe = _own_build_for_mlx()
    machine = _windows_release(
        {_MLX_ZIP: _zip({"lib/ollama/mlx_cuda_v13/mlx.dll": b"mlx"})},
        sums={_MLX_ZIP: "0" * 64},
        stdout={**SMI13, f"{exe} --version": "ollama version is 0.40.21"},
    )
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_WINDOWS, sys=machine)
    assert "checksum" in exc.value.problem
    assert not mlx.mlx_present(exe.parent)


def test_the_mlx_engine_needs_to_know_which_release_lepikas_build_is() -> None:
    exe = _own_build_for_mlx()
    machine = FakeSystem(platform="win32", stdout={**SMI13, f"{exe} --version": "garbled"})
    with pytest.raises(FriendlyError) as exc:
        mlx.ensure_mlx(NVIDIA_WINDOWS, sys=machine)
    assert "lepika update" in exc.value.fix
    assert machine.requested == [] and machine.called == []


def test_a_failed_restart_after_a_failed_swap_keeps_the_swaps_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(**k: Any) -> None:
        raise PermissionError(5, "Access is denied", "C:\\Users\\someone\\.lepika\\ollama")

    monkeypatch.setattr(ollama, "start_ollama", broken)
    ollama._restart_after_failed_swap(config.Config(), sys=FakeSystem(platform="win32"))
    entry = json.loads((logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "ollama.update.restart_failed"
    assert entry["error"] == "PermissionError"


def test_a_restart_after_a_failed_swap_listens_on_the_configured_address(
    isolated_home: Path,
) -> None:
    url = "http://127.0.0.1:11500"
    machine = answering(True, url=url)
    ollama._restart_after_failed_swap(config.Config(engine_url=url), sys=machine)
    assert [env["OLLAMA_HOST"] for _, env, _log in machine.spawned] == ["127.0.0.1:11500"]
