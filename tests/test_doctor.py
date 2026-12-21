from __future__ import annotations

import urllib.error
from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, SshSystem, routes
from typer.testing import CliRunner

from lepika import cli, config, doctor, engine, health, hosted, link, models, paths
from lepika.detect import Machine
from lepika.errors import FriendlyError

runner = CliRunner()

ENGINE = "http://127.0.0.1:11434"
DOWN = urllib.error.URLError("refused")
# Ollama's `/api/status` answers, as pinned in test_engine.py from its source.
CLOUD_OFF = FakeResponse(b'{"cloud":{"disabled":true,"source":"env"}}')
CLOUD_ON = FakeResponse(b'{"cloud":{"disabled":false,"source":"none"}}')
CLOUD_ROW = "Ollama cloud calls off"
DESKTOP_ROW = "Ollama desktop app not running"


def _status_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(f"{ENGINE}/api/status", code, "status", {}, None)  # type: ignore[arg-type]


def machine(
    *,
    engine: bool = True,
    webui: bool = True,
    engine_url: str = ENGINE,
    which: dict[str, str] | None = None,
    cloud: FakeResponse | BaseException = CLOUD_OFF,
    **kwargs: Any,
) -> FakeSystem:
    """The engine at `engine_url` and OpenWebUI on 3000, each answering or refusing.

    `cloud` is the engine's answer to `/api/status`.
    """
    return FakeSystem(
        urls=routes(
            {
                f"{engine_url}/api/version": FakeResponse() if engine else DOWN,
                f"{engine_url}/api/status": cloud if engine else DOWN,
                "http://127.0.0.1:3000/health": FakeResponse() if webui else DOWN,
            }
        ),
        which=which
        if which is not None
        else {
            "uv": "/usr/bin/uv",
            "docker": "/usr/bin/docker",
            "ollama": "/usr/local/bin/ollama",
        },
        **kwargs,
    )


def engine_probes(fake: FakeSystem) -> list[str]:
    return [r.full_url for r in fake.requested if r.full_url.endswith("/api/version")]


def status_probes(fake: FakeSystem) -> list[str]:
    return [r.full_url for r in fake.requested if r.full_url.endswith("/api/status")]


def info(ram: float = 32.0, os_name: str = "linux") -> Machine:
    return Machine(
        os=os_name,  # type: ignore[arg-type]
        arch="x86_64",
        gpu="nvidia",
        ram_gb=ram,
    )


def test_all_green_when_everything_up(isolated_home: Path) -> None:
    results = doctor.run_checks(info(), sys=machine())
    assert all(r.ok for r in results)


def test_missing_ollama_has_hint(isolated_home: Path) -> None:
    results = doctor.run_checks(
        info(),
        sys=machine(engine=False, webui=False, which={"uv": "/usr/bin/uv"}),
    )
    failed = {r.name: r for r in results if not r.ok}
    assert "Ollama installed" in failed
    assert failed["Ollama installed"].hint


def test_lepikas_own_windows_ollama_counts_as_installed(isolated_home: Path) -> None:
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ")
    fake = machine(engine=False, webui=False, which={"uv": "C:\\uv\\uv.exe"})
    fake.platform_tag = "win32"
    results = doctor.run_checks(info(os_name="windows"), sys=fake)
    assert next(r for r in results if r.name == "Ollama installed").ok


def test_low_ram_is_flagged(isolated_home: Path) -> None:
    results = doctor.run_checks(info(ram=4.0), sys=machine())
    ram_check = next(r for r in results if r.name == doctor.RAM_CHECK)
    assert ram_check.ok is False


def test_checks_probe_the_configured_engine_url(isolated_home: Path) -> None:
    """A remote engine must be diagnosed where it actually lives, not on localhost."""
    config.save(config.Config(engine_url="http://gpu-box.local:11434"))
    fake = machine(engine_url="http://gpu-box.local:11434")
    doctor.run_checks(info(), sys=fake)
    assert engine_probes(fake) == ["http://gpu-box.local:11434/api/version"]


def test_remote_engine_skips_the_local_install_check_and_uses_the_key(isolated_home: Path) -> None:
    """A remote engine is someone else's to install — only whether it answers is ours."""
    config.save(
        config.Config(engine_managed=False, engine_url="http://gpu-box:11435", engine_key="k")
    )
    fake = machine(engine_url="http://gpu-box:11435")
    results = doctor.run_checks(info(), sys=fake)
    assert "Ollama installed" not in {r.name for r in results}
    seen = [
        r.get_header("Authorization") for r in fake.requested if r.full_url.endswith("/api/version")
    ]
    assert seen == ["Bearer k"]


def test_a_remote_engine_hint_offers_reconnecting_with_a_new_key(isolated_home: Path) -> None:
    """A rotated key looks exactly like a dead box; the hint has to cover both."""
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    results = doctor.run_checks(
        info(), sys=machine(engine=False, engine_url="http://gpu-box:11435")
    )
    hint = next(r for r in results if r.name == "Engine responding").hint
    assert "`lepika connect http://gpu-box:11435`" in hint
    assert "--key" not in hint
    assert "lepika connect --local" in hint


def test_the_openwebui_hint_points_at_the_log_that_holds_the_cause(isolated_home: Path) -> None:
    results = doctor.run_checks(info(), sys=machine(webui=False))
    hint = next(r for r in results if r.name == "OpenWebUI responding").hint
    assert "lepika logs" in hint
    assert "openwebui.log" in hint


def test_doctor_command_exits_zero_when_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda i, **k: [doctor.CheckResult("uv installed", True, "install uv")],
    )
    result = runner.invoke(cli.app, ["doctor"], obj=fakes.deps(machine=info()))
    assert result.exit_code == 0
    assert "uv installed" in result.output


def test_doctor_command_fails_on_core_check_and_prints_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda i, **k: [doctor.CheckResult("Engine responding", False, "Run `lepika up`")],
    )
    result = runner.invoke(cli.app, ["doctor"], obj=fakes.deps(machine=info()))
    assert result.exit_code == 1
    assert "Run `lepika up`" in result.output


def test_doctor_command_ram_warning_does_not_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        doctor,
        "run_checks",
        lambda i, **k: [doctor.CheckResult(doctor.RAM_CHECK, False, "4 GB detected")],
    )
    result = runner.invoke(cli.app, ["doctor"], obj=fakes.deps(machine=info(ram=4.0)))
    assert result.exit_code == 0
    assert "4 GB detected" in result.output


def test_server_mode_checks_docker_instead_of_native_ollama(isolated_home: Path) -> None:
    """Server mode's prerequisites are Docker's, so its checks are Docker's too."""
    config.save(config.Config(mode="server"))
    results = doctor.run_checks(
        info(),
        sys=machine(
            which={"docker": "/usr/bin/docker"},
            stdout={"docker info --format": '{"nvidia": {}}'},
        ),
    )
    names = {r.name for r in results}
    assert {"Docker running", "docker compose available", "NVIDIA GPU visible to Docker"} <= names
    assert "Ollama installed" not in names
    assert "uv installed" not in names
    assert all(r.ok for r in results)


def test_server_mode_never_probes_docker_when_it_is_not_installed(isolated_home: Path) -> None:
    """`docker info` with no docker binary is a FriendlyError, not a red ✗ with a hint."""
    config.save(config.Config(mode="server"))
    fake = machine(which={})
    results = doctor.run_checks(info(), sys=fake)
    assert fake.ran == [], "must not probe a Docker that isn't there"
    failed = {r.name: r for r in results if not r.ok}
    assert "Docker running" in failed
    assert "lepika --mode express" in failed["Docker running"].hint


def test_a_docker_info_that_times_out_is_a_red_check_not_an_abort(isolated_home: Path) -> None:
    """Docker Desktop mid-start accepts the socket and never answers: still a ✗ with a hint."""
    from lepika import config
    from lepika.errors import FriendlyError

    config.save(config.Config(mode="server"))

    hang = FriendlyError("Command timed out after 20s: docker info", "Try again")
    results = doctor.run_checks(
        info(), sys=machine(which={"docker": "/usr/bin/docker"}, raises={"docker": hang})
    )
    failed = {r.name: r for r in results if not r.ok}
    assert "Docker running" in failed
    assert "docker compose available" in failed


def test_a_compose_probe_that_times_out_is_a_red_check_not_an_abort(isolated_home: Path) -> None:
    """`docker compose version` hangs the way `docker info` does: a finding, not an abort."""
    from lepika import config
    from lepika.errors import FriendlyError

    config.save(config.Config(mode="server"))
    hang = FriendlyError("Command timed out after 20s: docker compose version", "Try again")
    results = doctor.run_checks(
        info(),
        sys=machine(
            which={"docker": "/usr/bin/docker"},
            stdout={"docker info --format": '{"nvidia": {}}'},
            raises={"docker compose version": hang},
        ),
    )
    rows = {r.name: r for r in results}
    assert rows["Docker running"].ok is True
    assert rows["docker compose available"].ok is False
    assert rows["docker compose available"].hint


def test_the_compose_probe_is_bounded_by_a_timeout(isolated_home: Path) -> None:
    """Unbounded, `run_logged` waits forever on a daemon that accepts and never answers."""
    config.save(config.Config(mode="server"))
    fake = machine(
        which={"docker": "/usr/bin/docker"}, stdout={"docker info --format": '{"nvidia": {}}'}
    )
    doctor.run_checks(info(), sys=fake)
    seen = [{"cmd": cmd, **k} for cmd, k in zip(fake.ran, fake.ran_kwargs, strict=True)]
    compose = next(c for c in seen if c["cmd"][:3] == ["docker", "compose", "version"])
    assert compose["timeout"] == 20


def test_a_gpu_probe_that_times_out_is_a_red_check_not_an_abort(isolated_home: Path) -> None:
    """The GPU probe is a third `docker info`: a Docker that hangs must not abort doctor."""
    from lepika import config
    from lepika.errors import FriendlyError

    config.save(config.Config(mode="server"))
    hang = FriendlyError("Command timed out after 20s: docker info", "Try again")
    results = doctor.run_checks(
        info(),
        sys=machine(which={"docker": "/usr/bin/docker"}, raises={"docker info --format": hang}),
    )
    rows = {r.name: r for r in results}
    assert rows["Docker running"].ok is True
    assert rows["NVIDIA GPU visible to Docker"].ok is False
    assert rows["NVIDIA GPU visible to Docker"].hint


def test_the_gpu_probe_is_bounded_by_a_timeout(isolated_home: Path) -> None:
    config.save(config.Config(mode="server"))
    fake = machine(
        which={"docker": "/usr/bin/docker"}, stdout={"docker info --format": '{"nvidia": {}}'}
    )
    doctor.run_checks(info(), sys=fake)
    seen = [{"cmd": cmd, **k} for cmd, k in zip(fake.ran, fake.ran_kwargs, strict=True)]
    gpu = next(c for c in seen if "--format" in c["cmd"])
    assert gpu["timeout"] == 20


CLOUD_FIX = (
    'Run `lepika` to turn them off, or add {"disable_ollama_cloud": true} to '
    "~/.ollama/server.json and restart Ollama"
)
DESKTOP_FIX = (
    "It checks ollama.com for updates every hour; quit it and turn off 'Open at login' "
    "to stop that — LePika runs its own engine"
)


def test_an_engine_with_its_cloud_off_is_a_green_row(isolated_home: Path) -> None:
    fake = machine(cloud=CLOUD_OFF)
    rows = {r.name: r for r in doctor.run_checks(info(), sys=fake)}
    assert rows[CLOUD_ROW].ok is True
    assert status_probes(fake) == [f"{ENGINE}/api/status"]


def test_an_engine_with_its_cloud_on_says_how_to_turn_it_off(isolated_home: Path) -> None:
    rows = {r.name: r for r in doctor.run_checks(info(), sys=machine(cloud=CLOUD_ON))}
    assert rows[CLOUD_ROW].ok is False
    assert rows[CLOUD_ROW].hint == CLOUD_FIX


def test_an_ollama_without_the_status_endpoint_is_too_old_to_report(isolated_home: Path) -> None:
    rows = {r.name: r for r in doctor.run_checks(info(), sys=machine(cloud=_status_error(404)))}
    assert rows[CLOUD_ROW].ok is False
    assert rows[CLOUD_ROW].hint == "Your Ollama is too old to report it — `lepika update`"


@pytest.mark.parametrize("code", [401, 403])
def test_a_refused_status_probe_never_calls_ollama_too_old(isolated_home: Path, code: int) -> None:
    """Something guarding the port with a key said no: the Ollama behind it may be new."""
    rows = {r.name: r for r in doctor.run_checks(info(), sys=machine(cloud=_status_error(code)))}
    assert rows[CLOUD_ROW].ok is False
    hint = rows[CLOUD_ROW].hint
    assert hint.startswith("Couldn't ask Ollama whether its cloud calls are off.")
    assert "too old" not in hint
    assert '{"disable_ollama_cloud": true}' in hint


def test_an_engine_that_is_not_answering_gets_no_cloud_row(isolated_home: Path) -> None:
    """Its "Engine responding" ✗ is the finding; a second ✗ for the same cause is noise."""
    fake = machine(engine=False)
    names = {r.name for r in doctor.run_checks(info(), sys=fake)}
    assert CLOUD_ROW not in names
    assert status_probes(fake) == []


def test_a_remote_engine_gets_no_cloud_row(isolated_home: Path) -> None:
    """A `lepika connect` engine is the user's other machine, not ours to report on."""
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    fake = machine(
        engine_url="http://gpu-box:11435", stdout={"ps": "/x/Ollama.app/Contents/MacOS/Ollama"}
    )
    names = {r.name for r in doctor.run_checks(info(os_name="macos"), sys=fake)}
    assert CLOUD_ROW not in names
    assert DESKTOP_ROW not in names
    assert status_probes(fake) == []
    assert fake.ran == []


def test_server_mode_gets_no_cloud_or_desktop_rows(isolated_home: Path) -> None:
    config.save(config.Config(mode="server"))
    fake = machine(which={"docker": "/usr/bin/docker"}, stdout={"docker info --format": "{}"})
    names = {r.name for r in doctor.run_checks(info(os_name="macos"), sys=fake)}
    assert CLOUD_ROW not in names
    assert DESKTOP_ROW not in names
    assert status_probes(fake) == []
    assert not any(cmd[0] == "ps" for cmd in fake.ran)


def test_the_macos_desktop_app_is_a_red_row_with_how_to_quit_it(isolated_home: Path) -> None:
    fake = machine(stdout={"ps": "/sbin/launchd\n/Applications/Ollama.app/Contents/MacOS/Ollama\n"})
    rows = {r.name: r for r in doctor.run_checks(info(os_name="macos"), sys=fake)}
    assert rows[DESKTOP_ROW].ok is False
    assert rows[DESKTOP_ROW].hint == DESKTOP_FIX


def test_the_windows_desktop_app_is_a_red_row(isolated_home: Path) -> None:
    fake = machine(stdout={"tasklist": '"ollama app.exe","5120","Console","1","61,440 K"\r\n'})
    rows = {r.name: r for r in doctor.run_checks(info(os_name="windows"), sys=fake)}
    assert rows[DESKTOP_ROW].ok is False
    assert rows[DESKTOP_ROW].hint == DESKTOP_FIX


def test_the_desktop_app_is_reported_even_while_the_engine_is_down(isolated_home: Path) -> None:
    """Its hourly update check needs no engine: the app alone makes it."""
    fake = machine(engine=False, stdout={"ps": "/Applications/Ollama.app/Contents/MacOS/Ollama\n"})
    names = {r.name for r in doctor.run_checks(info(os_name="macos"), sys=fake)}
    assert DESKTOP_ROW in names


@pytest.mark.parametrize("os_name", ["macos", "windows", "linux"])
def test_no_desktop_app_means_no_desktop_row(isolated_home: Path, os_name: str) -> None:
    fake = machine(stdout={"tasklist": "INFO: No tasks are running.\r\n", "ps": "/sbin/launchd\n"})
    results = doctor.run_checks(info(os_name=os_name), sys=fake)
    assert DESKTOP_ROW not in {r.name for r in results}
    assert all(r.ok for r in results)


def test_a_process_list_that_times_out_is_no_row_and_no_abort(isolated_home: Path) -> None:
    from lepika.errors import FriendlyError

    hang = FriendlyError("Command timed out after 20s: ps -axo comm=", "Try again")
    results = doctor.run_checks(info(os_name="macos"), sys=machine(raises={"ps": hang}))
    assert DESKTOP_ROW not in {r.name for r in results}


@pytest.mark.parametrize(("os_name", "program"), [("windows", "tasklist"), ("macos", "ps")])
def test_a_process_list_it_cannot_decode_still_gives_every_row(
    isolated_home: Path, os_name: str, program: str
) -> None:
    """A German Windows' tasklist (cp850) read as cp1252 must not abort doctor."""
    undecodable = UnicodeDecodeError("charmap", b"\x81", 0, 1, "character maps to <undefined>")
    results = doctor.run_checks(info(os_name=os_name), sys=machine(raises={program: undecodable}))
    names = [r.name for r in results]
    assert DESKTOP_ROW not in names
    assert {"Engine responding", CLOUD_ROW, "OpenWebUI responding", doctor.RAM_CHECK} <= set(names)


def test_the_cloud_probe_keeps_an_engine_key_out_of_every_row(isolated_home: Path) -> None:
    canary = "canary-key-77ab"
    config.save(config.Config(engine_key=canary))
    fake = machine(cloud=_status_error(401))
    results = doctor.run_checks(info(), sys=fake)
    text = " ".join(f"{r.name} {r.hint}" for r in results)
    leaked = canary in text
    assert not leaked, "canary leaked"
    status = next(r for r in fake.requested if r.full_url.endswith("/api/status"))
    in_url = canary in status.full_url
    assert not in_url, "canary leaked into the URL"
    sent = status.unredirected_hdrs.get("Authorization") == f"Bearer {canary}"
    assert sent, "key not sent as an unredirected header"


def test_doctor_prints_the_cloud_fix_and_fails(isolated_home: Path) -> None:
    fake = machine(cloud=CLOUD_ON)
    result = runner.invoke(cli.app, ["doctor"], obj=fakes.deps(sys=fake, machine=info()))
    assert result.exit_code == 1
    assert CLOUD_ROW in result.output
    assert "disable_ollama_cloud" in result.output


SYSTEMD = {"uv": "/usr/bin/uv", "ollama": "/usr/bin/ollama", "systemctl": "/usr/bin/systemctl"}


@pytest.mark.parametrize("cloud", [CLOUD_ON, _status_error(401)])
def test_the_cloud_fix_names_the_system_services_file(
    isolated_home: Path, cloud: FakeResponse | BaseException
) -> None:
    """The systemd `ollama` user's home is /usr/share/ollama, not the user's."""
    fake = machine(cloud=cloud, which=SYSTEMD, stdout={"systemctl is-enabled": "enabled\n"})
    rows = {r.name: r for r in doctor.run_checks(info(), sys=fake)}
    hint = rows[CLOUD_ROW].hint
    assert "/usr/share/ollama/.ollama/server.json and restart Ollama" in hint
    assert "~/.ollama" not in hint


def test_the_cloud_fix_follows_the_service_users_home(isolated_home: Path) -> None:
    fake = machine(
        cloud=CLOUD_ON,
        which=SYSTEMD,
        stdout={
            "systemctl is-enabled": "enabled\n",
            "getent passwd ollama": "ollama:x:998:998::/var/lib/ollama:/usr/sbin/nologin\n",
        },
    )
    rows = {r.name: r for r in doctor.run_checks(info(), sys=fake)}
    assert "/var/lib/ollama/.ollama/server.json and restart Ollama" in rows[CLOUD_ROW].hint


def test_the_cloud_fix_says_when_the_user_said_no(isolated_home: Path) -> None:
    """`lepika` won't ask again, so "run `lepika`" alone would be a fix that does nothing."""
    declined = str(Path.home() / ".ollama" / "server.json")
    config.save(config.Config(ollama_cloud_declined=(declined,)))
    rows = {r.name: r for r in doctor.run_checks(info(), sys=machine(cloud=CLOUD_ON))}
    config_toml = str(isolated_home / "config.toml")
    assert rows[CLOUD_ROW].hint == (
        "You said no when LePika asked. To be asked again, remove its path from "
        f"ollama_cloud_declined in {config_toml} and run `lepika`; or add "
        '{"disable_ollama_cloud": true} to ~/.ollama/server.json and restart Ollama'
    )


def test_a_no_for_another_ollama_leaves_the_cloud_fix_as_it_was(isolated_home: Path) -> None:
    config.save(config.Config(ollama_cloud_declined=("/usr/share/ollama/.ollama/server.json",)))
    rows = {r.name: r for r in doctor.run_checks(info(), sys=machine(cloud=CLOUD_ON))}
    assert rows[CLOUD_ROW].hint == CLOUD_FIX


def test_an_engine_with_its_cloud_off_asks_nothing_of_systemd(isolated_home: Path) -> None:
    fake = machine(which=SYSTEMD)
    doctor.run_checks(info(), sys=fake)
    assert not any(cmd[0] == "systemctl" for cmd in fake.ran)


def hosted_checks(sys: FakeSystem) -> dict[str, doctor.CheckResult]:
    config.save(config.with_hosted_engine(config.Config(), "gpu-box"))
    return {r.name: r for r in doctor.run_checks(info(), sys=sys)}


def test_a_hosted_engine_behind_an_open_link_is_all_green(isolated_home: Path) -> None:
    sys = SshSystem(webui=True)
    sys.link_up("gpu-box")
    rows = hosted_checks(sys)
    assert all(r.ok for r in rows.values())
    assert {"SSH installed", "Link to gpu-box open"} <= set(rows)
    assert "Ollama installed" not in rows and CLOUD_ROW not in rows


def test_a_closed_link_is_two_red_rows_that_say_lepika_up(isolated_home: Path) -> None:
    sys = SshSystem(webui=True)
    rows = hosted_checks(sys)
    assert [name for name, r in rows.items() if not r.ok] == [
        "Link to gpu-box open",
        "Engine responding",
    ]
    assert rows["Link to gpu-box open"].hint == "Run `lepika up`"
    assert rows["Engine responding"].hint == (
        "Run `lepika up` to reopen the link; if it stays down, "
        "log in with `ssh gpu-box`, then run `lepika doctor`"
    )
    assert sys.opened() == [], "a diagnosis opens nothing"


def test_no_ssh_is_its_own_red_row(isolated_home: Path) -> None:
    rows = hosted_checks(SshSystem(which={"uv": "/usr/bin/uv"}))
    assert not rows["SSH installed"].ok
    assert "OpenSSH" in rows["SSH installed"].hint


@pytest.mark.parametrize("answer", [401, None], ids=["key-refused", "no-answer"])
def test_no_hosted_hint_points_at_the_tunnel_url(
    isolated_home: Path, tmp_path: Path, answer: int | None
) -> None:
    """`lepika connect http://127.0.0.1:11436` would turn the link into a plain URL remote."""
    cfg = config.with_hosted_engine(config.Config(), "gpu-box")

    def refuses(request: Any) -> Any:
        if answer is None:
            raise DOWN
        raise urllib.error.HTTPError(request.full_url, answer, "no", {}, None)  # type: ignore[arg-type]

    sys = FakeSystem(urls=refuses)
    ref = models.parse_model_ref("qwen3:8b")
    weights = tmp_path / "x.gguf"
    weights.write_bytes(b"GGUF")
    url, managed = cfg.engine_url, cfg.engine_managed
    calls = [
        lambda: engine.list_models(url, managed=managed, host="gpu-box", sys=sys),
        lambda: engine.delete_model(url, "m", managed=managed, host="gpu-box", sys=sys),
        lambda: engine.pull_model(url, ref, managed=managed, host="gpu-box", sys=sys, ui=FakeUI()),
        lambda: engine.create_from_gguf(
            url, "m", [weights], managed=managed, host="gpu-box", sys=sys, ui=FakeUI()
        ),
    ]
    errors = [health.engine_unreachable(cfg)]
    for call in calls:
        with pytest.raises(FriendlyError) as err:
            call()
        errors.append(err.value)
    lines = [f"{e.problem} {e.fix}" for e in errors]
    assert all("gpu-box" in line for line in lines), lines
    assert all("`lepika up`" in e.fix and "`lepika connect --local`" in e.fix for e in errors)
    lines += [r.hint for r in hosted_checks(SshSystem()).values()]
    for broken in (
        SshSystem(silent={"gpu-box"}),
        SshSystem(unreachable={"gpu-box"}),
        SshSystem(platform="win32"),
        SshSystem(which={}),
    ):
        with pytest.raises(FriendlyError) as err:
            hosted.ensure(cfg, sys=broken, ui=FakeUI())
        lines.append(f"{err.value.problem} {err.value.fix}")
        if broken.platform_tag == "win32":
            assert "`lepika connect --local`" in err.value.fix
    for line in lines:
        assert "http://127.0.0.1:11436" not in line
        assert "expose" not in line


@pytest.mark.parametrize(
    "args", [["model", "list"], ["model", "rm", "m"], ["model", "add", "m:1b"]]
)
def test_the_model_commands_name_the_box_when_its_link_breaks(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    config.save(config.with_hosted_engine(config.Config(), "gpu-box"))
    # The link was fine when it was checked, and broke right after.
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    sys = FakeSystem(urls=lambda request: (_ for _ in ()).throw(DOWN))
    paths.lepika_home().mkdir(parents=True, exist_ok=True)
    link.socket_path("gpu-box").touch()
    result = runner.invoke(cli.app, args, obj=fakes.deps(sys=sys, machine=info()))
    assert isinstance(result.exception, FriendlyError), result.output
    assert "gpu-box" in result.exception.problem
    assert "`lepika up`" in result.exception.fix
