from __future__ import annotations

from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import Backends, FakeBackend, FakeSystem, FakeUI, SshSystem
from typer.testing import CliRunner, Result

from lepika import (
    cli,
    config,
    detect,
    health,
    models,
    offline_models,
    paths,
    server,
    stack_env,
)
from lepika.errors import FriendlyError
from lepika.server import ServerBackend

runner = CliRunner()
DOCKER = detect.Machine("linux", "x86_64", "nvidia", 64.0)


class Calls(list[str]):
    """What the Server backend was asked to do, and the `Deps` it is reached through."""

    deps: cli.Deps


@pytest.fixture()
def server_mode(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> Calls:
    """A configured Server-mode machine where every Express entry point is a failure."""
    calls = Calls()
    config.save(config.Config(mode="server", model="qwen3:8b"))
    # `update` ends by fetching the curated list in this mode too.
    published = {
        models.CURATED_MODELS_URL: fakes.FakeResponse(models._bundled_models_text().encode())
    }
    machine = FakeSystem(which={"docker": "/usr/bin/docker"}, urls=fakes.routes(published))
    face = FakeUI()
    docker_stack = FakeBackend(
        on_start=lambda info, cfg, **k: calls.append("start") or "http://localhost:3000",
        on_stop=lambda info, cfg, **k: calls.append("stop") or True,
        on_update=lambda info, cfg, **k: calls.append("update") or [],
        on_logs=lambda lines, **k: [("docker compose", "ollama-1 | ready")],
        # The notes `up` prints are the real backend's: what they say is under test here.
        on_notes=lambda info, cfg: ServerBackend(sys=machine, ui=face).notes(info, cfg),
    )
    monkeypatch.setattr(server, "gpu_note", lambda info, **k: None)
    # No Express backend at all: selecting one fails the test (`UnprovidedBackend`).
    calls.deps = fakes.deps(
        sys=machine, ui=face, machine=DOCKER, backends=Backends(server=docker_stack)
    )
    monkeypatch.setattr(cli, "_open_browser", lambda url: calls.append("browser"))
    return calls


def test_up_uses_server_backend(server_mode: Calls) -> None:
    result = runner.invoke(cli.app, ["up"], obj=server_mode.deps)
    assert result.exit_code == 0, result.output
    assert server_mode == ["start", "browser"]
    assert "Server mode" in result.output


def test_down_status_logs_update_use_server_backend(
    server_mode: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.invoke(cli.app, ["down"], obj=server_mode.deps).exit_code == 0
    updated = runner.invoke(cli.app, ["update"], obj=server_mode.deps)
    assert updated.exit_code == 0
    assert "✓ Model list: up to date" in updated.output
    assert server_mode == ["stop", "update"]
    assert "ready" in runner.invoke(cli.app, ["logs"], obj=server_mode.deps).output
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    out = runner.invoke(cli.app, ["status"], obj=server_mode.deps).output
    assert "server" in out


def test_up_prints_the_gpu_note_when_docker_cannot_see_the_gpu(
    server_mode: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        server, "gpu_note", lambda info, **k: "NVIDIA GPU found, but Docker can't use it"
    )
    assert "can't use it" in runner.invoke(cli.app, ["up"], obj=server_mode.deps).output


def _docker_host(containers: str) -> FakeSystem:
    """Docker running, and compose listing these container ids for the stack."""
    every = server.compose_cmd(paths.stack_dir(), list(server.INACTIVE), gpu_overlay=False)
    return FakeSystem(
        which={"docker": "/usr/bin/docker"}, stdout={" ".join([*every, "ps"]): containers}
    )


def test_down_in_server_mode_says_stopped_when_it_removed_containers(isolated_home: Path) -> None:
    config.save(config.Config(mode="server"))
    result = runner.invoke(
        cli.app, ["down"], obj=fakes.deps(sys=_docker_host("3f2a9c\n"), machine=DOCKER)
    )
    assert result.exit_code == 0, result.output
    assert "✓ Stopped." in result.output


def test_down_in_server_mode_says_nothing_was_running_when_there_were_no_containers(
    isolated_home: Path,
) -> None:
    config.save(config.Config(mode="server"))
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=_docker_host(""), machine=DOCKER))
    assert result.exit_code == 0, result.output
    assert "Nothing was running." in result.output
    assert "Stopped" not in result.output


def test_up_without_docker_says_so_before_probing_docker(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`gpu_note` shells out to `docker info`; with no docker binary that is a generic
    "Command not found" instead of the friendly Express hint."""
    from lepika.errors import FriendlyError

    config.save(config.Config(mode="server"))
    machine = FakeSystem()  # no Docker on the PATH
    monkeypatch.setattr(
        server, "gpu_note", lambda info, **k: pytest.fail("probed Docker before checking it exists")
    )
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=machine, machine=DOCKER))
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "Express" in result.exception.fix
    assert machine.ran == []


WEBUI_IMAGE = "ghcr.io/open-webui/open-webui:main"
ENGINE_IMAGE = "ollama/ollama:latest"
CADDY_IMAGE = "caddy:2"
VLLM_IMAGE = "vllm/vllm-openai:latest"
REPO = "Qwen/Qwen3-8B"
WEBUI_HEALTH = "http://127.0.0.1:3000/health"


def _set_up_server(**kwargs: Any) -> FakeSystem:
    """A Server-mode machine an earlier `lepika` set up: a config, the stack's .env, and
    both images on it. The engine answers once the native-Ollama check is past."""
    config.save(config.Config(mode="server"))
    stack_env.write_env(paths.stack_dir() / stack_env.ENV_FILE, {"COMPOSE_PROJECT_NAME": "lepika"})
    answers: dict[str, Any] = {
        "http://127.0.0.1:11434/api/version": [OSError("refused"), fakes.FakeResponse(b"{}")],
        "http://127.0.0.1:8000/health": fakes.FakeResponse(),
        WEBUI_HEALTH: fakes.FakeResponse(),
    }
    kwargs.setdefault("which", {"docker": "/usr/bin/docker"})
    return FakeSystem(
        stdout={_compose("config", "--images"): f"{WEBUI_IMAGE}\n{ENGINE_IMAGE}\n"},
        urls=fakes.routes(answers),
        **kwargs,
    )


def _compose(*words: str, active: tuple[str, ...] = ("engine",), gpu: bool = False) -> str:
    base = server.compose_cmd(paths.stack_dir(), list(active), gpu_overlay=gpu)
    return " ".join([*base, *words])


def _absent(image: str, codes: int | list[int] = 1) -> dict[str, int | list[int]]:
    """What `docker image inspect` exits with for `image`, by default "not here"."""
    return {f"docker image inspect --format {{{{.Id}}}} {image}": codes}


def _up_engine(machine: FakeSystem, monkeypatch: pytest.MonkeyPatch) -> Result:
    monkeypatch.setattr(cli, "_open_browser", lambda url: pytest.fail("a browser"))
    face = FakeUI(no_terminal=True)
    return runner.invoke(
        cli.app, ["up", "--engine"], obj=fakes.deps(sys=machine, ui=face, machine=DOCKER)
    )


def _assert_not_installed(result: Result, machine: FakeSystem) -> None:
    """The refusal, with only reads run before it: nothing pulled, started or logged."""
    assert isinstance(result.exception, FriendlyError), result.output
    assert result.exception.problem == "The engine isn't installed on this machine yet."
    assert result.exception.fix == "Run `lepika` here once."
    assert machine.called == machine.streamed == machine.spawned == machine.requested == []
    assert not any("pull" in cmd or "up" in cmd for cmd in machine.ran)
    assert all(kwargs["log"] is False for kwargs in machine.ran_kwargs)


def test_up_engine_reconciles_the_stack_without_pulling(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server()
    result = _up_engine(machine, monkeypatch)
    assert result.exit_code == 0, result.output
    assert result.output == "✓ Engine is up.\n"
    assert [" ".join(cmd) for cmd in machine.called] == [
        _compose("up", "-d", "--remove-orphans", "--pull", "never")
    ]


@pytest.mark.parametrize("absent", [WEBUI_IMAGE, ENGINE_IMAGE])
def test_up_engine_refuses_to_pull_images(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, absent: str
) -> None:
    machine = _set_up_server(codes=_absent(absent))
    _assert_not_installed(_up_engine(machine, monkeypatch), machine)


def test_up_engine_refuses_when_compose_cannot_name_the_images(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The start writes the rest of .env, could then read the project, and would pull."""
    machine = _set_up_server(codes={_compose("config", "--images"): 1})
    _assert_not_installed(_up_engine(machine, monkeypatch), machine)


def test_up_engine_refuses_a_stack_that_was_never_started(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server()
    (paths.stack_dir() / stack_env.ENV_FILE).unlink()
    _assert_not_installed(_up_engine(machine, monkeypatch), machine)
    assert machine.ran == []


def test_up_engine_without_docker_is_not_installed(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server(which={"ollama": "/usr/local/bin/ollama"})
    _assert_not_installed(_up_engine(machine, monkeypatch), machine)
    assert machine.ran == []


def test_up_engine_says_when_docker_is_not_running(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every image would look missing: the daemon is what `docker image inspect` asks."""
    machine = _set_up_server(codes={"docker info": 1})
    result = _up_engine(machine, monkeypatch)
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "Docker is installed but not running."
    assert "run `lepika up --engine` again" in result.exception.fix
    assert machine.ran == [["docker", "info"]]
    assert machine.called == []


@pytest.mark.parametrize(
    ("cfg", "active", "absent"),
    [
        (config.Config(mode="server", exposed=True), ("engine", "expose"), CADDY_IMAGE),
        (config.Config(mode="server", model=REPO), ("vllm",), VLLM_IMAGE),
    ],
    ids=["expose", "vllm"],
)
def test_up_engine_checks_the_images_of_every_active_profile(
    isolated_home: Path,
    monkeypatch: pytest.MonkeyPatch,
    cfg: config.Config,
    active: tuple[str, ...],
    absent: str,
) -> None:
    machine = _set_up_server(codes=_absent(absent))
    config.save(cfg)
    config.record_vllm_cached(cfg.model)
    machine.stdout[_compose("config", "--images", active=active)] = f"{WEBUI_IMAGE}\n{absent}\n"
    _assert_not_installed(_up_engine(machine, monkeypatch), machine)


def test_up_engine_does_not_pull_an_image_that_went_after_the_check(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server(codes=_absent(ENGINE_IMAGE, [0, 1]))
    result = _up_engine(machine, monkeypatch)
    assert isinstance(result.exception, FriendlyError), result.output
    assert result.exception.problem == "The engine isn't installed on this machine yet."
    assert result.exception.fix == "Run `lepika` here once."
    assert machine.called == []


def test_up_engine_never_downloads_the_document_and_voice_models(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = _compose("exec", "-T", "openwebui", "python")
    machine = _set_up_server(codes={check: offline_models.CONTAINER_MISSING})
    result = _up_engine(machine, monkeypatch)
    assert result.exit_code == 0, result.output
    assert not any("exec" in cmd for cmd in machine.ran + machine.called)


def test_up_engine_does_not_wait_for_the_chat_ui(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server()
    result = _up_engine(machine, monkeypatch)
    assert result.exit_code == 0, result.output
    assert WEBUI_HEALTH not in [request.full_url for request in machine.requested]


@pytest.mark.parametrize("cached", ["", "Qwen/Qwen3-4B"], ids=["none", "another-model"])
def test_up_engine_never_downloads_a_vllm_model(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, cached: str
) -> None:
    machine = _set_up_server()
    config.save(config.Config(mode="server", model=REPO))
    config.record_vllm_cached(cached)
    result = _up_engine(machine, monkeypatch)
    assert isinstance(result.exception, FriendlyError), result.output
    assert result.exception.problem == "This machine's model isn't downloaded yet."
    assert result.exception.fix == "Run `lepika up` here once."
    assert machine.called == machine.streamed == machine.spawned == machine.requested == []
    assert all(kwargs["log"] is False for kwargs in machine.ran_kwargs)


def test_up_engine_starts_vllm_offline_from_its_downloaded_copy(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine = _set_up_server()
    config.save(config.Config(mode="server", model=REPO))
    config.record_vllm_cached(REPO)
    machine.stdout["docker info --format"] = '{"nvidia":{}}'
    machine.stdout["docker volume ls"] = "lepika_hf-cache\n"
    result = _up_engine(machine, monkeypatch)
    assert result.exit_code == 0, result.output
    up = ("up", "-d", "--remove-orphans", "--pull", "never")
    assert [" ".join(cmd) for cmd in machine.called] == [_compose(*up, active=("vllm",), gpu=True)]
    env = stack_env.read_env(paths.stack_dir() / stack_env.ENV_FILE)
    assert env["LEPIKA_VLLM_OFFLINE"] == "1"


def _with_a_stray(**kwargs: Any) -> SshSystem:
    """Server mode, and a link from when the config named `gpu-box`."""
    config.save(config.Config(mode="server"))
    sys = SshSystem(which={"docker": "/usr/bin/docker", "ssh": "/usr/bin/ssh"}, **kwargs)
    sys.link_up("gpu-box")
    return sys


def _down(sys: FakeSystem) -> Result:
    return runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=sys, machine=DOCKER))


def test_down_in_server_mode_closes_a_link_no_config_names(isolated_home: Path) -> None:
    sys = _with_a_stray()
    result = _down(sys)
    assert result.exit_code == 0, result.output
    assert "Stopped." in result.output
    assert sys.open == {}
    assert "Nothing was running." in _down(sys).output


def test_a_stray_that_will_not_close_does_not_change_a_server_down(isolated_home: Path) -> None:
    sys = _with_a_stray(stuck={"gpu-box"})
    result = _down(sys)
    assert result.exit_code == 0, result.output
    assert "Nothing was running." in result.output


def test_a_server_down_that_fails_closes_strays_and_keeps_its_error(isolated_home: Path) -> None:
    sys = _with_a_stray(codes={"docker info": 1})
    result = _down(sys)
    assert isinstance(result.exception, FriendlyError)
    assert "Docker" in result.exception.problem
    assert sys.open == {}
