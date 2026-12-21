from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from fakes import Answer, FakeResponse, FakeSystem, FakeUI, offline_models_present, routes

from lepika import config, detect, health, offline_models, ollama, openwebui, paths
from lepika.errors import FriendlyError
from lepika.express import ExpressBackend
from lepika.updates import UpdateStep


def _info(os_name: str) -> detect.Machine:
    return detect.Machine(
        os=os_name,
        arch="x86_64",
        gpu="nvidia",
        ram_gb=32.0,
    )


def _version(v: str) -> str:
    return f"ollama version is {v}\n"


_VERSION_URL = f"{config.DEFAULT_ENGINE_URL}/api/version"
_DOWN = ConnectionRefusedError(61, "Connection refused")


def _serving(version: str) -> FakeResponse:
    """The engine answering `/api/version`: to a probe, and to a read of its version."""
    return FakeResponse(json.dumps({"version": version}).encode())


def _machine(
    stdout: dict[str, str | list[str]] | None = None,
    *,
    codes: dict[str, int] | None = None,
    which: tuple[str, ...] = ("systemctl", "brew"),
    **kwargs: Any,
) -> FakeSystem:
    """A machine with `which` on PATH. LePika runs as a user, not root, unless told."""
    return FakeSystem(
        stdout=dict(stdout or {}),
        codes=dict(codes or {}),
        which={name: f"/usr/bin/{name}" for name in which},
        **kwargs,
    )


@pytest.fixture()
def restarts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []
    monkeypatch.setattr(openwebui, "restart_openwebui", lambda cfg, os_name, **k: seen.append("ui"))
    monkeypatch.setattr(
        ollama, "stop_ollama", lambda os_name, url, **k: seen.append("stop") or True
    )
    monkeypatch.setattr(ollama, "start_ollama", lambda **k: seen.append("start"))
    monkeypatch.setattr(health, "wait_for", lambda pred, secs, what, **k: None)
    return seen


def _update(
    info: detect.Machine,
    machine: FakeSystem,
    *,
    engine: Answer | list[Answer] | None = None,
    cfg: config.Config | None = None,
) -> list[UpdateStep]:
    """`engine` answers the engine's `/api/version`, request by request, its last answer
    repeating: "is it answering" and "which version" both ask it, in the order `update`
    does. None: nothing may ask it at all."""
    if engine is not None:
        machine.urls = routes({_VERSION_URL: engine})
    try:
        return ExpressBackend(sys=machine, ui=FakeUI()).update(info, cfg or config.Config())
    finally:
        # Engines start and stop only through `start_ollama` and `stop_ollama`, both
        # doubled by `restarts`: nothing here launches or signals a process itself.
        assert machine.spawned == [], "a start must go through start_ollama"
        assert machine.signals == [], "a stop must go through stop_ollama"


_UNIT_STATE = {0: "enabled\n", 1: "disabled\n", 4: "not-found\n"}

# Newer than any binary the tests below start from, so the installer runs unless a
# test says otherwise.
_NEWEST = "0.35.0"
_PROBE = "https://ollama.com/download/ollama-linux-amd64.tar.zst"


def _released(version: str) -> dict[str, str | BaseException | None]:
    """Ollama's download redirect, naming `version` as the latest release."""
    tagged = (
        f"https://github.com/ollama/ollama/releases/download/v{version}/ollama-linux-amd64.tar.zst"
    )
    return {_PROBE: tagged}


def _linux_run(
    enabled: int,
    active: int,
    versions: list[str] | None = None,
    state: str | None = None,
    *,
    codes: dict[str, int] | None = None,
    latest: str = _NEWEST,
    locations: Mapping[str, str | BaseException | None] | None = None,
    **kwargs: Any,
) -> FakeSystem:
    """`state` is what `is-enabled` prints; by default the token its exit code means.
    `codes` adds the exit codes of other commands (the install script's, say).
    `latest` is the release Ollama's download redirect names; `locations` replaces
    that redirect outright."""
    return _machine(
        {
            "systemctl is-enabled": _UNIT_STATE.get(enabled, "") if state is None else state,
            "ollama --version": [_version(v) for v in (versions or ["0.34.0"])],
        },
        codes={"systemctl is-enabled": enabled, "systemctl is-active": active, **(codes or {})},
        locations=_released(latest) if locations is None else locations,
        **kwargs,
    )


def _ran_with(machine: FakeSystem) -> list[tuple[list[str], dict[str, Any]]]:
    return list(zip(machine.ran, machine.ran_kwargs, strict=True))


def test_update_leaves_an_enabled_systemd_unit_enabled(restarts: list[str]) -> None:
    machine = _linux_run(0, 0)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert not any("disable" in c or "stop" in c for c in machine.called)


def _wrote_dropin(machine: FakeSystem) -> bool:
    return any(ollama.UNIT_DROPIN_SCRIPT in c for c in machine.called)


def test_update_leaves_a_service_the_user_runs_without_the_dropin(restarts: list[str]) -> None:
    machine = _linux_run(0, 0)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert not _wrote_dropin(machine)


def test_update_writes_the_dropin_for_the_unit_lepika_disabled(restarts: list[str]) -> None:
    machine = _linux_run(1, 3)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    script = machine.called.index(ollama.install_command(_NEWEST))
    assert _wrote_dropin(machine)
    assert ollama.UNIT_DROPIN_SCRIPT in machine.called[script - 1]


def test_update_disables_again_a_unit_that_was_disabled(restarts: list[str]) -> None:
    machine = _linux_run(1, 3)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    restores = [c for c in machine.called if "systemctl" in c]
    # `--now` is what stops it: one verb, one sudo prompt.
    assert restores == [["sudo", "systemctl", "disable", "--now", "ollama.service"]]


def test_update_restores_only_what_the_script_changed(restarts: list[str]) -> None:
    machine = _linux_run(0, 3)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert [c for c in machine.called if "systemctl" in c] == [
        ["sudo", "systemctl", "stop", "ollama.service"]
    ]


def test_update_restores_the_unit_even_when_the_script_fails(restarts: list[str]) -> None:
    machine = _linux_run(1, 3, ["0.33.2"], codes={"sh -c": 1})
    with pytest.raises(FriendlyError) as exc:
        _update(_info("linux"), machine, engine=_serving("0.33.2"))
    assert exc.value.problem == "Ollama upgrade failed."
    assert ["sudo", "systemctl", "disable", "--now", "ollama.service"] in machine.called
    assert "ui" not in restarts


_RESTORE_FAILED = UpdateStep(
    "Ollama service",
    "note",
    "could not put ollama.service back as it was — if Ollama misbehaves, run "
    "`systemctl disable --now ollama.service` as root",
)


def test_update_without_sudo_still_upgrades_openwebui_and_reports_the_unit(
    restarts: list[str],
) -> None:
    """A server where root has a password has systemd and no `sudo` at all."""
    machine = _linux_run(1, 3, missing={"sudo"})
    machine.stdout["uv tool list"] = ["open-webui v0.6.5\n", "open-webui v0.6.6\n"]
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert ["sudo", "systemctl", "disable", "--now", "ollama.service"] in machine.called
    assert _service_warning(steps) == _RESTORE_FAILED
    assert UpdateStep("OpenWebUI", "upgraded", "0.6.5 → 0.6.6") in steps
    assert restarts == ["ui"]


def test_update_reports_a_restore_that_exited_non_zero(restarts: list[str]) -> None:
    machine = _linux_run(1, 3, codes={"sudo systemctl": 1})
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert _service_warning(steps) == _RESTORE_FAILED


def test_update_as_root_runs_systemctl_without_sudo(restarts: list[str]) -> None:
    machine = _linux_run(1, 3, euid=0)
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert [c for c in machine.called if "systemctl" in c] == [
        ["systemctl", "disable", "--now", "ollama.service"]
    ]
    assert "Ollama service" not in [s.component for s in steps]


def test_a_failed_restore_never_hides_the_installer_error(restarts: list[str]) -> None:
    """The script failed with the binary unchanged, and the restore could not run either:
    the installer's failure is the one the user needs to see."""
    machine = _linux_run(1, 3, ["0.33.2"], codes={"sh -c": 1}, missing={"sudo"})
    with pytest.raises(FriendlyError) as exc:
        _update(_info("linux"), machine, engine=_serving("0.33.2"))
    assert exc.value.problem == "Ollama upgrade failed."
    assert ["sudo", "systemctl", "disable", "--now", "ollama.service"] in machine.called
    assert "ui" not in restarts


def test_update_accepts_a_failed_optional_step_once_the_binary_moved(
    restarts: list[str],
) -> None:
    """The script aborts after the binary lands when systemd itself is wedged."""
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"], codes={"sh -c": 1})
    steps = _update(_info("linux"), machine, engine=_DOWN)
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")


def test_update_without_systemctl_touches_no_unit(restarts: list[str]) -> None:
    machine = _linux_run(1, 3, which=())
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert not any("systemctl" in " ".join(c) for c in machine.called + machine.ran)
    assert "Ollama service" not in [s.component for s in steps]


def _service_warning(steps: list[UpdateStep]) -> UpdateStep:
    """The step that says the unit was left as the installer set it — right after Ollama's."""
    components = [s.component for s in steps]
    assert components[:2] == ["Ollama", "Ollama service"]
    return steps[1]


def test_update_says_nothing_about_the_service_when_its_state_was_read(
    restarts: list[str],
) -> None:
    for enabled, active in ((0, 0), (1, 3)):
        steps = _update(_info("linux"), _linux_run(enabled, active), engine=_serving("0.34.0"))
        assert "Ollama service" not in [s.component for s in steps]


def _pid_file() -> None:
    paths.pid_file("ollama").write_text("4242")


# The engine LePika started serves the old build until it is restarted: the probe
# before the upgrade, the probe after it, then a probe and a version read to compare
# with the binary. The restarted engine answers the last probe and read.
_RESTARTED = [*[_serving("0.33.2")] * 4, _serving("0.34.0")]


def test_update_restarts_the_engine_lepika_started_onto_the_new_binary(
    restarts: list[str], isolated_home: Path
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    steps = _update(_info("linux"), machine, engine=_RESTARTED)
    assert restarts == ["stop", "start", "ui"]
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")


def test_update_restarts_its_engine_on_the_configured_address(
    restarts: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "http://127.0.0.1:11500"
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    machine.urls = routes({f"{url}/api/version": _RESTARTED})
    started: list[str] = []
    monkeypatch.setattr(ollama, "start_ollama", lambda **k: started.append(k["url"]))
    ExpressBackend(sys=machine, ui=FakeUI()).update(_info("linux"), config.Config(engine_url=url))
    assert started == [url]


def test_update_does_not_start_a_second_engine_when_the_stop_was_refused(
    restarts: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    monkeypatch.setattr(
        ollama, "stop_ollama", lambda os_name, url, **k: bool(restarts.append("stop"))
    )
    steps = _update(_info("linux"), machine, engine=_serving("0.33.2"))
    assert "stop" in restarts and "start" not in restarts
    assert steps[0].outcome == "stale"


def test_update_brings_back_its_own_engine_when_the_upgrade_stopped_it(
    restarts: list[str], isolated_home: Path
) -> None:
    """An installer may stop a running Ollama to replace it: ours is started again."""
    _pid_file()
    machine = _linux_run(1, 3, ["0.33.2", "0.34.0"])
    # An Ollama before the upgrade; gone after it.
    machine.stdout["ps -p 4242"] = ["ollama\n", ""]
    # Up before the upgrade, down after it, and up again once started.
    engine = [_serving("0.34.0"), _DOWN, _serving("0.34.0")]
    steps = _update(_info("linux"), machine, engine=engine)
    assert restarts == ["start", "ui"]
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")


def test_update_does_not_start_a_second_engine_when_its_own_is_alive_but_silent(
    restarts: list[str], isolated_home: Path
) -> None:
    """One missed probe is a busy engine, not a stopped one: a second would lose the port
    and overwrite the only record of the first."""
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    steps = _update(_info("linux"), machine, engine=[_serving("0.33.2"), _DOWN])
    assert "start" not in restarts and "stop" not in restarts
    assert paths.pid_file("ollama").read_text() == "4242"
    assert steps[0] == UpdateStep(
        "Ollama",
        "stale",
        "installed 0.34.0; the running engine is not answering — "
        "run `lepika update` again to restart it",
    )
    assert restarts == ["ui"]


def test_update_restores_nothing_when_is_enabled_fails_without_a_state(
    restarts: list[str],
) -> None:
    """systemctl folds errors such as a refused bus into exit 1, with no state printed."""
    machine = _linux_run(1, 3, state="")
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert not any("systemctl" in c for c in machine.called)
    assert _service_warning(steps).outcome == "note"


def test_update_never_starts_an_adopted_engine_the_upgrade_stopped(restarts: list[str]) -> None:
    machine = _machine({"ollama --version": _version("0.34.0")})
    _update(_info("windows"), machine, engine=[_serving("0.34.0"), _DOWN])
    assert "start" not in restarts and "stop" not in restarts


def test_update_survives_an_unreadable_running_version(restarts: list[str]) -> None:
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    # It answers the probe, but not with a version anyone can read.
    steps = _update(_info("linux"), machine, engine=FakeResponse(b"<html>busy</html>"))
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")
    assert restarts == ["ui"]


def test_update_restores_nothing_when_systemd_does_not_answer(
    restarts: list[str], isolated_home: Path
) -> None:
    """`systemctl` on PATH with no running systemd answers outside its documented codes."""
    machine = _linux_run(1, 1)
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert ollama.install_command(_NEWEST) in machine.called
    assert not any("systemctl" in c for c in machine.called)
    warning = _service_warning(steps)
    assert warning == UpdateStep(
        "Ollama service",
        "note",
        "could not read ollama.service's state, so it was left as the installer set it — "
        "if Ollama misbehaves, run `systemctl disable --now ollama.service` as root",
    )
    log_text = (paths.logs_dir() / "lepika.log").read_text()
    assert "ollama.update.unit_state_unknown" in log_text


def test_update_treats_a_missing_unit_as_disabled_and_inactive(restarts: list[str]) -> None:
    machine = _linux_run(4, 4)
    _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert [c for c in machine.called if "systemctl" in c] == [
        ["sudo", "systemctl", "disable", "--now", "ollama.service"]
    ]
    # The documented answers are expected, so a disabled unit writes nothing to the log.
    probes = [kw for c, kw in _ran_with(machine) if c[0] == "systemctl"]
    assert probes and all(4 in kw["ok"] and kw["log"] is False for kw in probes)


def test_update_never_restarts_an_adopted_engine(restarts: list[str]) -> None:
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    steps = _update(_info("linux"), machine, engine=_serving("0.33.2"))
    assert "stop" not in restarts and "start" not in restarts
    assert steps[0].component == "Ollama"
    assert steps[0].outcome == "stale"
    assert "0.33.2" in steps[0].detail and "0.34.0" in steps[0].detail


def test_update_reports_current_when_nothing_changed(
    restarts: list[str], isolated_home: Path
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert steps[0] == UpdateStep("Ollama", "current", "0.34.0")
    assert "stop" not in restarts and "start" not in restarts


def test_update_on_macos_asks_brew_before_upgrading(restarts: list[str]) -> None:
    machine = _machine({"ollama --version": _version("0.34.0")})
    _update(_info("macos"), machine, engine=_serving("0.34.0"))
    assert ["brew", "upgrade", "ollama"] not in machine.ran

    # Homebrew exits 1 when a formula named on the command line is outdated.
    machine = _machine(
        {"brew outdated": "ollama\n", "ollama --version": _version("0.34.0")},
        codes={"brew outdated": 1},
    )
    _update(_info("macos"), machine, engine=_serving("0.34.0"))
    upgrades = [kw["check"] for c, kw in _ran_with(machine) if c == ["brew", "upgrade", "ollama"]]
    # Once, and checked: an upgrade that fails is a failure.
    assert upgrades == [True]
    # That answer is expected, so `run_logged` records no failure for it.
    asked = [kw for c, kw in _ran_with(machine) if c[:2] == ["brew", "outdated"]]
    assert asked and all(1 in kw["ok"] for kw in asked)


def test_update_on_macos_without_brew_leaves_the_app_to_update_itself(
    restarts: list[str],
) -> None:
    machine = _machine({"ollama --version": _version("0.34.0")}, which=())
    _update(_info("macos"), machine, engine=_serving("0.34.0"))
    assert not any(c[0] == "brew" for c in machine.ran)


def test_update_stops_its_own_standalone_engine_only_to_replace_it(
    restarts: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows cannot replace a folder whose ollama.exe runs: ours stops once the new
    build is downloaded and verified, and is started again from the new one."""
    _pid_file()
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ old")
    seen_at_stop: list[bytes] = []
    monkeypatch.setattr(
        ollama,
        "stop_ollama",
        lambda os_name, url, **k: bool(seen_at_stop.append(exe.read_bytes())) or True,
    )
    machine = _windows_update(exe, [_serving("0.34.0"), _DOWN, _serving("0.35.0")])
    steps = ExpressBackend(sys=machine, ui=FakeUI()).update(_WINDOWS, config.Config())
    assert seen_at_stop == [b"MZ old"]  # stopped after the download, before the swap
    assert exe.read_bytes() == b"MZ new"
    assert restarts[0] == "start"
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.34.0 → 0.35.0")
    assert not any(c[0] == "winget" for c in machine.ran)


def test_a_windows_update_that_cannot_swap_starts_the_engine_it_stopped_again(
    restarts: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The old build is still whole, so the engine stopped for the swap runs again from
    it before the failure is reported."""
    _pid_file()
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ old")
    monkeypatch.setattr(
        ollama, "stop_ollama", lambda os_name, url, **k: bool(restarts.append("stop")) or True
    )
    rename = Path.rename

    def locked(self: Path, target: Any) -> Path:
        if self == exe.parent:  # never let go of: a scanner, or a runner still exiting
            raise PermissionError(13, "in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", locked)
    machine = _windows_update(exe, [_serving("0.34.0"), _DOWN, _serving("0.34.0")])
    with pytest.raises(FriendlyError) as exc:
        ExpressBackend(sys=machine, ui=FakeUI()).update(_WINDOWS, config.Config())
    assert "in use" in exc.value.problem
    assert restarts == ["stop", "start"]
    assert exe.read_bytes() == b"MZ old"


_WINDOWS = detect.Machine("windows", "amd64", "nvidia", 32.0)


def _windows_update(exe: Path, engine: list[Answer]) -> FakeSystem:
    """A Windows machine running LePika's own Ollama 0.34.0 from `exe`, whose GitHub
    offers 0.35.0; `engine` answers its `/api/version`, the last answer repeating."""
    releases = "https://github.com/ollama/ollama/releases"
    asset = "ollama-windows-amd64.zip"
    tag = f"{releases}/download/v0.35.0"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ollama.exe", "MZ new")
    data = buffer.getvalue()
    listing = f"{hashlib.sha256(data).hexdigest()}  ./{asset}\n".encode()
    machine = _machine(
        {
            f"{exe} --version": [_version("0.34.0"), _version("0.35.0")],
            "tasklist": ['"ollama.exe","4242"\n', "INFO: No tasks are running\n"],
        },
        which=(),
        platform="win32",
        locations={f"{releases}/latest/download/{asset}": f"{tag}/{asset}"},
    )
    downloads = {
        f"{tag}/sha256sum.txt": FakeResponse(listing),
        f"{tag}/{asset}": FakeResponse(data, headers={"Content-Length": str(len(data))}),
    }
    served = routes({_VERSION_URL: engine})
    machine.urls = lambda r: downloads[r.full_url] if r.full_url in downloads else served(r)
    return machine


_APP_ROW = '"ollama app.exe","5150","Console","1","61,440 K"\n'


def _windows_other(path: str, app_row: str = "", **kwargs: Any) -> FakeSystem:
    """A Windows machine whose Ollama on PATH is `path`, not LePika's own build."""
    return FakeSystem(
        stdout={
            "ollama --version": _version("0.34.0"),
            "tasklist /FI IMAGENAME": app_row or "INFO: No tasks are running\n",
        },
        which={"ollama": path},
        platform="win32",
        **kwargs,
    )


def _no_installer_ran(machine: FakeSystem) -> bool:
    launched = machine.ran + machine.called + [argv for argv, _kw in machine.streamed]
    return not any(c[0] in ("winget", "powershell", "sh") for c in launched)


def test_update_leaves_a_running_desktop_app_to_update_itself(restarts: list[str]) -> None:
    """Running winget would run the desktop app's installer again, unasked."""
    machine = _windows_other("C:\\Tools\\ollama.exe", _APP_ROW)
    steps = _update(_info("windows"), machine, engine=_serving("0.34.0"))
    assert steps[0] == UpdateStep("Ollama", "note", "the Ollama desktop app updates itself")
    assert _no_installer_ran(machine)
    assert machine.head_requests == []


def test_update_knows_the_desktop_app_by_where_it_is_installed(
    restarts: list[str], tmp_path: Path
) -> None:
    local = tmp_path / "Local"
    exe = local / "Programs" / "Ollama" / "ollama.exe"
    machine = _windows_other(str(exe), environ={"LOCALAPPDATA": str(local)})
    steps = _update(_info("windows"), machine, engine=_serving("0.34.0"))
    assert steps[0] == UpdateStep("Ollama", "note", "the Ollama desktop app updates itself")
    assert _no_installer_ran(machine)


def test_update_leaves_an_ollama_of_the_users_own_to_them(restarts: list[str]) -> None:
    machine = _windows_other("C:\\Tools\\ollama.exe")
    steps = _update(_info("windows"), machine, engine=_serving("0.34.0"))
    assert steps[0] == UpdateStep(
        "Ollama", "note", "LePika didn't install this Ollama — update it the way you installed it"
    )
    assert _no_installer_ran(machine)
    assert machine.head_requests == []


def test_update_fails_loudly_when_openwebui_cannot_upgrade(restarts: list[str]) -> None:
    failed = FriendlyError("Command failed: uv", "see the log")
    machine = _linux_run(0, 0, raises={"uv tool upgrade": failed})
    with pytest.raises(FriendlyError):
        _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert "ui" not in restarts
    upgrade = next(kw for c, kw in _ran_with(machine) if c[:3] == ["uv", "tool", "upgrade"])
    assert upgrade["check"] is True


def test_update_does_not_restart_an_unchanged_openwebui(restarts: list[str]) -> None:
    offline_models_present(paths.openwebui_data_dir())
    machine = _linux_run(0, 0)
    machine.stdout["uv tool list"] = "open-webui v0.6.5\n- open-webui\n"
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert "ui" not in restarts
    assert UpdateStep("OpenWebUI", "current", "0.6.5") in steps


def test_update_restarts_an_upgraded_openwebui(restarts: list[str]) -> None:
    machine = _linux_run(0, 0)
    machine.stdout["uv tool list"] = ["open-webui v0.6.5\n", "open-webui v0.6.6\n"]
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert restarts == ["ui"]
    assert UpdateStep("OpenWebUI", "upgraded", "0.6.5 → 0.6.6") in steps


def _model_downloads(machine: FakeSystem) -> list[list[str]]:
    return [cmd for cmd, _ in machine.streamed if "huggingface_hub" in cmd]


_WEBUI_HEALTH = "http://127.0.0.1:3000/health"


def _current_webui(*, answering: bool) -> FakeSystem:
    """OpenWebUI already current, and up or not; each model download lands in full."""
    machine = _linux_run(0, 0)
    machine.stdout["uv tool list"] = "open-webui v0.6.5\n- open-webui\n"
    data_dir = paths.openwebui_data_dir()
    machine.while_streaming = lambda cmd, cwd: offline_models_present(data_dir)
    webui: Answer = FakeResponse() if answering else OSError("connection refused")
    machine.urls = routes({_VERSION_URL: _serving("0.34.0"), _WEBUI_HEALTH: webui})
    return machine


def test_update_fetches_missing_models(restarts: list[str]) -> None:
    """A running UI that started without them loads them only on a restart: OpenWebUI
    reads its embedding model once, at startup."""
    data_dir = paths.openwebui_data_dir()
    machine = _current_webui(answering=True)
    steps = ExpressBackend(sys=machine, ui=FakeUI()).update(_info("linux"), config.Config())
    downloads = _model_downloads(machine)
    assert [cmd[cmd.index("download") + 1] for cmd in downloads] == [
        m.repo for m in offline_models.OFFLINE_MODELS
    ]
    caches = [Path(cmd[cmd.index("--cache-dir") + 1]) for cmd in downloads]
    assert all(cache.is_relative_to(data_dir) for cache in caches)
    assert offline_models.missing(data_dir) == []
    assert restarts == ["ui"]
    assert UpdateStep("OpenWebUI", "current", "0.6.5") in steps


def test_update_starts_no_stopped_ui_for_new_models(restarts: list[str]) -> None:
    """The next `lepika up` loads them; `update` starts nothing that was not running."""
    machine = _current_webui(answering=False)
    ExpressBackend(sys=machine, ui=FakeUI()).update(_info("linux"), config.Config())
    assert len(_model_downloads(machine)) == len(offline_models.OFFLINE_MODELS)
    assert restarts == []


def test_update_refreshes_models_that_are_present(restarts: list[str]) -> None:
    """`hf` skips what is complete and brings a newer revision down; an unchanged UI
    with its models already loaded is left running."""
    offline_models_present(paths.openwebui_data_dir())
    machine = _current_webui(answering=True)
    ExpressBackend(sys=machine, ui=FakeUI()).update(_info("linux"), config.Config())
    assert len(_model_downloads(machine)) == len(offline_models.OFFLINE_MODELS)
    assert restarts == []


def test_update_reports_a_failed_model_download_and_carries_on(restarts: list[str]) -> None:
    """Chat works without these models: a failed download is said, not fatal."""
    machine = _linux_run(0, 0, stream=(1, "connection reset"))
    machine.stdout["uv tool list"] = ["open-webui v0.6.5\n", "open-webui v0.6.6\n"]
    steps = _update(_info("linux"), machine, engine=_serving("0.34.0"))
    assert UpdateStep("OpenWebUI", "upgraded", "0.6.5 → 0.6.6") in steps
    assert restarts == ["ui"]
    note = steps[-1]
    assert (note.component, note.outcome) == ("Document and voice models", "note")
    assert "lepika update" in note.detail


def test_update_skips_the_engine_entirely_when_it_is_remote(restarts: list[str]) -> None:
    machine = _machine()
    cfg = config.Config(engine_managed=False, engine_url="http://gpu-box:11434")
    # No engine answers are given: probing any engine at all would fail the test.
    steps = _update(_info("linux"), machine, cfg=cfg)
    assert machine.called == []
    assert not any(c[0] in ("brew", "winget", "ollama", "systemctl") for c in machine.ran)
    assert [s.component for s in steps] == ["OpenWebUI"]


def _binary_version(answer: str | BaseException) -> str | None:
    if isinstance(answer, BaseException):
        return ollama.ollama_binary_version(sys=FakeSystem(raises={"ollama": answer}))
    return ollama.ollama_binary_version(sys=FakeSystem(stdout={"ollama": answer}))


def test_ollama_binary_version_reads_both_spellings() -> None:
    assert _binary_version("ollama version is 0.40.16\n") == "0.40.16"
    no_engine = "Warning: could not connect to a running Ollama instance\n"
    no_engine += "Warning: client version is 0.40.16\n"
    assert _binary_version(no_engine) == "0.40.16"
    assert _binary_version("") is None
    assert _binary_version(FriendlyError("Command not found: ollama", "install it")) is None


def test_ollama_binary_version_reads_the_client_line_when_both_are_printed() -> None:
    """A running engine older than the binary prints both: the client line is the binary."""
    both = "ollama version is 0.33.2\nWarning: client version is 0.34.0\n"
    assert _binary_version(both) == "0.34.0"


def test_update_stops_its_engine_with_the_configured_key(
    restarts: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    keys: list[str] = []
    monkeypatch.setattr(
        ollama, "stop_ollama", lambda os_name, url, **k: keys.append(k["key"]) or True
    )
    _update(_info("linux"), machine, cfg=config.Config(engine_key="k"), engine=_RESTARTED)
    assert keys == ["k"]


def test_update_reports_an_unread_unit_even_when_the_script_failed_after_installing(
    restarts: list[str],
) -> None:
    """A wedged systemd fails both the probe and the script's own systemd step."""
    machine = _linux_run(1, 1, ["0.33.2", "0.34.0"], codes={"sh -c": 1})
    steps = _update(_info("linux"), machine, engine=_DOWN)
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")
    assert _service_warning(steps).outcome == "note"


def _installer_ran(machine: FakeSystem) -> bool:
    return any(c[:2] == ["sh", "-c"] for c in machine.called)


_UNCHECKED = UpdateStep(
    "Ollama", "note", "could not check for a newer Ollama, so the installer ran anyway"
)


def test_update_on_linux_skips_the_installer_when_ollama_is_the_latest_release(
    restarts: list[str],
) -> None:
    machine = _linux_run(1, 3, ["0.40.21"], latest="0.40.21")
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert not _installer_ran(machine)
    # Nothing re-enabled the unit, so nothing is read or put back: no sudo prompt.
    assert not any("systemctl" in c for c in machine.called + machine.ran)
    assert steps[0] == UpdateStep("Ollama", "current", "0.40.21")
    skipped = [
        json.loads(line)
        for line in (paths.logs_dir() / "lepika.log").read_text().splitlines()
        if "ollama.update.skipped" in line
    ]
    assert [(e["installed"], e["target"]) for e in skipped] == [("0.40.21", "0.40.21")]
    assert "Ollama service" not in [s.component for s in steps]
    assert _UNCHECKED not in steps


def test_update_on_linux_runs_the_pinned_installer_when_a_newer_release_exists(
    restarts: list[str],
) -> None:
    machine = _linux_run(1, 3, ["0.40.20", "0.40.21"], latest="0.40.21")
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert ollama.install_command("0.40.21") in machine.called
    assert ["sudo", "systemctl", "disable", "--now", "ollama.service"] in machine.called
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.40.20 → 0.40.21")
    assert _UNCHECKED not in steps


def test_update_on_linux_runs_the_installer_when_the_latest_release_is_unknown(
    restarts: list[str],
) -> None:
    offline = urllib.error.URLError("offline")
    machine = _linux_run(0, 0, ["0.40.20", "0.40.21"], locations={_PROBE: offline})
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert ollama.install_command() in machine.called
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.40.20 → 0.40.21")
    assert _UNCHECKED in steps


def test_update_on_linux_never_downgrades_a_newer_preview(restarts: list[str]) -> None:
    machine = _linux_run(0, 0, ["0.40.22-rc1"], latest="0.40.21")
    steps = _update(_info("linux"), machine, engine=_serving("0.40.22-rc1"))
    assert not _installer_ran(machine)
    assert steps[0] == UpdateStep("Ollama", "current", "0.40.22-rc1")


def test_update_on_linux_runs_the_installer_when_ollama_is_missing_or_unreadable(
    restarts: list[str],
) -> None:
    machine = _linux_run(0, 0, latest="0.40.21")
    machine.stdout["ollama --version"] = ["", _version("0.40.21")]
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert ollama.install_command("0.40.21") in machine.called
    assert steps[0] == UpdateStep("Ollama", "upgraded", "0.40.21")


def test_update_restarts_a_stale_engine_even_when_the_binary_is_current(
    restarts: list[str], isolated_home: Path
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.40.21"], latest="0.40.21")
    machine.stdout["ps -p 4242"] = "ollama\n"
    # Our engine still serves the build it was started on, until it is restarted.
    engine = [*[_serving("0.40.20")] * 4, _serving("0.40.21")]
    steps = _update(_info("linux"), machine, engine=engine)
    assert not _installer_ran(machine)
    assert restarts[:2] == ["stop", "start"]
    assert steps[0] == UpdateStep("Ollama", "current", "0.40.21")


def test_update_uses_a_pinned_ollama_version_without_asking(restarts: list[str]) -> None:
    machine = _linux_run(0, 0, ["0.40.21"], locations={}, environ={"OLLAMA_VERSION": "0.40.21"})
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert machine.head_requests == []
    assert not _installer_ran(machine)
    assert steps[0] == UpdateStep("Ollama", "current", "0.40.21")


def test_update_on_a_preview_channel_runs_the_installer_without_asking(
    restarts: list[str],
) -> None:
    machine = _linux_run(0, 0, ["0.40.21"], locations={}, environ={"OLLAMA_CHANNEL": "preview"})
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert machine.head_requests == []
    assert ollama.install_command() in machine.called
    # Nothing was asked, so nothing failed to answer.
    assert _UNCHECKED not in steps


def test_update_with_an_invalid_pin_runs_the_installer_without_a_note(
    restarts: list[str],
) -> None:
    machine = _linux_run(0, 0, ["0.40.21"], locations={}, environ={"OLLAMA_VERSION": "latest"})
    steps = _update(_info("linux"), machine, engine=_serving("0.40.21"))
    assert machine.head_requests == []
    assert ollama.install_command() in machine.called
    assert _UNCHECKED not in steps


def test_update_on_an_unknown_arch_runs_the_installer_without_a_note(
    restarts: list[str],
) -> None:
    machine = _linux_run(0, 0, ["0.40.21"], locations={})
    info = detect.Machine(os="linux", arch="riscv64", gpu="none", ram_gb=32.0)
    steps = _update(info, machine, engine=_serving("0.40.21"))
    assert machine.head_requests == []
    assert ollama.install_command() in machine.called
    assert _UNCHECKED not in steps


def test_update_on_macos_and_windows_never_probes(restarts: list[str]) -> None:
    for os_name in ("macos", "windows"):
        machine = _machine({"ollama --version": _version("0.34.0")})
        _update(_info(os_name), machine, engine=_serving("0.34.0"))
        assert machine.head_requests == []


_NOT_LOOPBACK = "http://0.0.0.0:11434"


def test_update_does_not_stop_an_engine_it_could_not_start_again(
    restarts: list[str], isolated_home: Path
) -> None:
    _pid_file()
    machine = _linux_run(0, 0, ["0.33.2", "0.34.0"])
    machine.stdout["ps -p 4242"] = "ollama\n"
    machine.urls = routes({f"{_NOT_LOOPBACK}/api/version": _serving("0.33.2")})
    with pytest.raises(FriendlyError, match="must be a loopback address with a port"):
        _update(_info("linux"), machine, cfg=config.Config(engine_url=_NOT_LOOPBACK))
    assert restarts == []


def test_a_windows_update_does_not_stop_an_engine_it_could_not_start_again(
    restarts: list[str], isolated_home: Path
) -> None:
    _pid_file()
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ old")
    machine = _windows_update(exe, [])
    others = machine.urls
    machine.urls = lambda r: (
        _serving("0.34.0") if r.full_url.startswith(_NOT_LOOPBACK) else others(r)
    )
    with pytest.raises(FriendlyError, match="must be a loopback address with a port"):
        _update(_WINDOWS, machine, cfg=config.Config(engine_url=_NOT_LOOPBACK))
    assert restarts == []
    assert exe.read_bytes() == b"MZ old"
