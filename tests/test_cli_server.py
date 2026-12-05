from __future__ import annotations

from pathlib import Path

import fakes
import pytest
from fakes import Backends, FakeBackend, FakeSystem, FakeUI
from typer.testing import CliRunner

from lepika import cli, config, detect, health, models, paths, server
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
