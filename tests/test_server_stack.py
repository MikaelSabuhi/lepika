from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, routes

from lepika import config, detect, log, offline_models, paths, privacy, server, stack_env
from lepika.errors import FriendlyError
from lepika.server import ServerBackend
from lepika.updates import UpdateStep

LINUX_NVIDIA = detect.Machine("linux", "x86_64", "nvidia", 64.0)
MAC = detect.Machine("macos", "arm64", "apple", 32.0)
# Docker on the PATH: every Server-mode entry point asks before it runs `docker`.
DOCKER = {"docker": "/usr/bin/docker"}


def test_profiles_follow_config() -> None:
    assert server.profiles(config.Config()) == ["engine"]
    assert server.profiles(config.Config(engine_managed=False)) == []
    assert server.profiles(config.Config(exposed=True)) == ["engine", "expose"]


def test_compose_cmd_lists_files_profiles_and_project_dir(tmp_path: Path) -> None:
    cmd = server.compose_cmd(tmp_path, ["engine", "expose"], gpu_overlay=True)
    assert cmd[:2] == ["docker", "compose"]
    assert cmd[cmd.index("--project-directory") + 1] == str(tmp_path)
    assert "-f" in cmd and str(tmp_path / "compose.yml") in cmd
    assert str(tmp_path / "compose.nvidia.yml") in cmd
    assert cmd.count("--profile") == 2


def test_compose_cmd_without_gpu_skips_the_overlay(tmp_path: Path) -> None:
    cmd = server.compose_cmd(tmp_path, ["engine"], gpu_overlay=False)
    assert str(tmp_path / "compose.nvidia.yml") not in cmd


def test_nvidia_in_docker_checks_the_runtime_on_linux() -> None:
    machine = FakeSystem(
        stdout={"docker info": '{"nvidia": {"path": "nvidia-container-runtime"}}\n'}
    )
    assert server.nvidia_in_docker(LINUX_NVIDIA, sys=machine) is True
    assert (
        server.nvidia_in_docker(LINUX_NVIDIA, sys=FakeSystem(stdout={"docker info": "{}\n"}))
        is False
    )
    assert server.nvidia_in_docker(MAC, sys=FakeSystem()) is False


def test_ensure_docker_without_docker_never_asks_to_install_it_first() -> None:
    machine = FakeSystem()
    with pytest.raises(FriendlyError) as exc:
        server.ensure_docker(sys=machine)
    assert "Express" in exc.value.fix
    assert "docs.docker.com" in exc.value.fix
    assert machine.looked_up == ["docker"]
    assert machine.ran == []


def test_ensure_docker_daemon_down_is_friendly() -> None:
    with pytest.raises(FriendlyError) as exc:
        server.ensure_docker(sys=FakeSystem(which=DOCKER, codes={"docker": 1}))
    assert "Docker" in exc.value.problem


_ENGINE = "http://127.0.0.1:11434/api/version"
_UI = "http://127.0.0.1:3000/health"
_UP = FakeResponse()


def _probed(machine: FakeSystem) -> list[str]:
    return [request.full_url for request in machine.requested]


def _box(
    stdout: dict[str, str | list[str]], *, port_taken: bool = False, **kwargs: Any
) -> FakeSystem:
    """A Docker host whose engine container and OpenWebUI both answer their probes.

    Port 11434 answers once `compose up` has run, or from the start when `port_taken`:
    an Ollama, native or the stack's own container, already holds it.
    """
    webui = routes({_UI: _UP})

    def answer(request: urllib.request.Request) -> Any:
        if request.full_url != _ENGINE:
            return webui(request)
        if port_taken or any("up" in c for c in machine.called):
            return _UP
        raise OSError("connection refused")

    machine = FakeSystem(stdout=stdout, which=DOCKER, urls=answer, **kwargs)
    return machine


def test_start_stack_writes_env_ups_and_waits(isolated_home: Path) -> None:
    # A key in the config does not reach the readiness probe of the engine LePika runs.
    cfg = config.Config(mode="server", model="qwen3:8b", engine_key="k")
    machine = _box({"docker info": '{"nvidia": {}}\n'})
    # How many probes had been made when the hook ran.
    hook_ran_after: list[int] = []
    url = ServerBackend(sys=machine, ui=FakeUI()).start(
        LINUX_NVIDIA, cfg, after_engine=lambda: hook_ran_after.append(len(machine.requested))
    )
    assert url == "http://localhost:3000"
    up_cmd = next(c for c in machine.called if "up" in c)
    assert up_cmd[-5:] == ["up", "-d", "--remove-orphans", "--pull", "never"]
    assert "--profile" in up_cmd and "engine" in up_cmd
    assert str(isolated_home / "stack" / "compose.nvidia.yml") in up_cmd
    env = stack_env.read_env(isolated_home / "stack" / ".env")
    assert env["LEPIKA_OLLAMA_BASE_URL"] == "http://ollama:11434"
    # Port 11434 is asked about before anything starts, then the engine is waited for
    # before the hook runs, and the UI after it.
    assert _probed(machine) == [_ENGINE, _ENGINE, _UI]
    assert hook_ran_after == [2]
    # Neither the port check nor the readiness wait sends the config's key.
    engine_keys = [
        r.get_header("Authorization") for r in machine.requested if r.full_url == _ENGINE
    ]
    assert engine_keys == [None, None]
    # Services from profiles that are not active are stopped explicitly — in one
    # compose call, not one per profile.
    stops = [c for c in machine.ran if "stop" in c]
    assert len(stops) == 1
    assert stops[0][stops[0].index("stop") + 1 :] == ["vllm", "caddy"]
    assert stops[0].count("--profile") == 2


def test_start_stack_takes_the_shell_hf_token_from_the_system(isolated_home: Path) -> None:
    """The shell's token wins over the file's, and the shell is the system's environment."""
    stack_env.write_env(paths.stack_dir() / ".env", {"LEPIKA_HF_TOKEN": "old"})
    machine = _box({"docker info": '{"nvidia": {}}\n'}, environ={"HF_TOKEN": "from-shell"})
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    written = stack_env.read_env(isolated_home / "stack" / ".env")
    assert written["LEPIKA_HF_TOKEN"] == "from-shell"


_CANARY = "canary-7f3a"


def test_hostile_shell_cannot_override_server_values(isolated_home: Path) -> None:
    """Compose lets a shell variable override .env when it interpolates compose.yml, and
    hands a container whatever an `environment:` entry names. Neither may let the shell
    steer the stack: provider keys, an engine URL or a token of its own."""
    hostile = {
        "OPENAI_API_KEY": _CANARY,
        "OPENAI_API_BASE_URL": "http://evil",
        "OFFLINE_MODE": "false",
        "LEPIKA_OLLAMA_BASE_URL": "http://evil",
        "LEPIKA_HF_TOKEN": _CANARY,
    }
    machine = _box({"docker info": '{"nvidia": {}}\n'}, environ={**hostile, "PATH": "/bin"})
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    index = next(i for i, c in enumerate(machine.called) if "up" in c)
    up = machine.called[index]
    # What `RealSystem.call` would launch compose with.
    env = privacy.enforce(up, machine.called_env[index], machine.environ)
    assert env["PATH"] == "/bin"
    reached = sorted(name for name in hostile if name in env and name != "OFFLINE_MODE")
    assert reached == []
    # OFFLINE_MODE does reach compose, which does nothing with it: compose.yml names it
    # only as a literal, and interpolates `LEPIKA_*` names alone.
    compose = (isolated_home / "stack" / "compose.yml").read_text(encoding="utf-8")
    assert '      OFFLINE_MODE: "true"\n' in compose
    named = set(re.findall(r"\$\{([^}]*)\}", compose))
    assert "OFFLINE_MODE" not in named
    assert "OPENAI_API_KEY" not in named
    assert "OPENAI_API_BASE_URL" not in named
    # The `LEPIKA_` names compose does interpolate come from .env, which LePika wrote.
    env_path = isolated_home / "stack" / ".env"
    assert stack_env.read_env(env_path)["LEPIKA_OLLAMA_BASE_URL"] == "http://ollama:11434"
    leaked = _CANARY in env_path.read_text()
    assert not leaked, "canary leaked"


def test_start_moves_an_old_env_to_the_new_names(isolated_home: Path) -> None:
    """The user's pin survives the rename; the old names leave the file."""
    env_path = paths.stack_dir() / ".env"
    env_path.write_text("OPENWEBUI_IMAGE='custom:tag'\nOPENAI_API_KEY='none'\n")
    machine = _box({"docker info": '{"nvidia": {}}\n'})
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    written = stack_env.read_env(env_path)
    assert written["LEPIKA_OPENWEBUI_IMAGE"] == "custom:tag"
    lines = env_path.read_text().splitlines()
    assert [line for line in lines if line.startswith(("OPENWEBUI_IMAGE=", "OPENAI_"))] == []


def _with_ps(ps_stdout: str) -> FakeSystem:
    """A box where something already serves 11434: either our own ollama container (a
    second `lepika up`) or a native Ollama the container could never bind over.

    `docker compose ps -q ollama` is what tells the two apart: a container id means
    the engine on that port is ours.
    """
    return _box({"docker info": '{"nvidia": {}}', "docker compose": ps_stdout}, port_taken=True)


def test_start_stack_proceeds_when_the_engine_on_11434_is_our_own_container(
    isolated_home: Path,
) -> None:
    """The stack publishes 127.0.0.1:11434 itself, so a second `lepika up` must not refuse."""
    machine = _with_ps("9f8e7d6c5b4a\n")
    url = ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    assert url == "http://localhost:3000"
    assert any(
        c[-5:] == ["up", "-d", "--remove-orphans", "--pull", "never"] for c in machine.called
    )
    ps_cmd = next(c for c in machine.ran if "ps" in c)
    assert ps_cmd[-4:] == ["-q", "--status", "running", "ollama"]


def test_start_stack_refuses_when_native_ollama_holds_the_port(isolated_home: Path) -> None:
    machine = _with_ps("")
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    assert "11434" in exc.value.problem
    # A loopback-bound native Ollama is not reachable from a container, so the only
    # real way forward is stopping it.
    assert "brew services stop ollama" in exc.value.fix
    assert "lepika connect" not in exc.value.fix
    assert machine.called == []


def test_the_port_check_asks_the_stacks_own_port_not_the_configured_engine(
    isolated_home: Path,
) -> None:
    """`engine_url` is the user's to edit; the port compose publishes is not."""
    machine = _with_ps("")
    cfg = config.Config(mode="server", engine_url="http://127.0.0.1:11500")
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert "11434" in exc.value.problem
    assert _probed(machine) == [server.HOST_ENGINE_URL + "/api/version"]


def test_the_port_check_runs_after_docker_is_known_to_be_running(isolated_home: Path) -> None:
    """Asked when the check runs: Docker is confirmed first, the port second, and only
    an answering port is worth a `compose ps`."""
    ran_when_asked: list[list[list[str]]] = []
    webui = routes({_UI: _UP})

    def answer(request: urllib.request.Request) -> Any:
        if request.full_url != _ENGINE:
            return webui(request)
        ran_when_asked.append([list(c) for c in machine.ran])
        if any("up" in c for c in machine.called):
            return _UP
        raise OSError("connection refused")

    machine = FakeSystem(stdout={"docker info": "{}"}, which=DOCKER, urls=answer)
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    # The port check: `docker info` had run, and nothing else had.
    assert ran_when_asked[0] == [["docker", "info"]]
    assert not any("ps" in c for c in machine.ran)


def test_start_stack_refuses_to_expose_without_an_api_key(isolated_home: Path) -> None:
    # An empty key makes Caddy's `Bearer {$LEPIKA_API_KEY}` matcher accept a bare
    # `Bearer ` header, so exposing without one is an open proxy.
    machine = _box({"docker info": "{}"})
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(
            LINUX_NVIDIA, config.Config(mode="server", exposed=True)
        )
    assert "lepika expose" in exc.value.fix
    assert machine.called == []


_UNSAFE_CANARY = "CANARYengineKEY0123456789"


def test_start_stack_refuses_to_expose_a_saved_key_caddy_cannot_carry(
    isolated_home: Path,
) -> None:
    """A key saved before connect checked it can hold a quote or a brace, which would
    break the Caddyfile line it is substituted into, or be read there as a placeholder."""
    stack_env.write_env(paths.stack_dir() / stack_env.ENV_FILE, {"LEPIKA_API_KEY": "ours"})
    cfg = config.Config(
        mode="server",
        exposed=True,
        engine_managed=False,
        engine_url="http://gpu-box:11435",
        engine_key=f'{_UNSAFE_CANARY}"}}',
    )
    machine = _box({"docker info": "{}"})
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    text = f"{exc.value.problem} {exc.value.fix}"
    leaked = _UNSAFE_CANARY in text
    assert not leaked, "canary leaked"
    assert "lepika connect http://gpu-box:11435" in exc.value.fix
    assert machine.called == []


def test_start_stack_compose_failure_is_friendly(isolated_home: Path) -> None:
    machine = _box({"docker info": "{}"}, codes={"docker compose": 1})
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    assert "lepika logs" in exc.value.fix


def test_start_stack_with_remote_engine_does_not_wait_for_a_container(
    isolated_home: Path,
) -> None:
    cfg = config.Config(
        mode="server",
        engine_managed=False,
        engine_url="http://gpu-box:11435",
        engine_key="k",
    )
    remote = "http://gpu-box:11435/api/version"
    machine = FakeSystem(
        stdout={"docker info": "{}"}, which=DOCKER, urls=routes({remote: _UP, _UI: _UP})
    )
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    # Asked once, with its key; nothing waits for a local engine.
    engine_probes = [r for r in machine.requested if r.full_url != _UI]
    assert [(r.full_url, r.get_header("Authorization")) for r in engine_probes] == [
        (remote, "Bearer k")
    ]
    up_cmd = next(c for c in machine.called if "up" in c)
    assert "engine" not in up_cmd


_OWUI = "ghcr.io/open-webui/open-webui:main"
_OLLAMA = "ollama/ollama:latest"


class _ImageBox(FakeSystem):
    """A Docker host whose project runs `images` (service -> image), `present` of them
    already on the machine.

    It answers the compose questions an image check asks — `config --images`, `config
    --services`, and `config --images <service>` — as compose does for the active
    profiles, and `docker image inspect` exits 1 for an image it does not have.
    `services_code` is what `config --services` exits with.
    """

    def __init__(
        self, images: dict[str, str], present: set[str], services_code: int = 0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.images = images
        self.present = present
        self.services_code = services_code

    def run(self, cmd: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        done = super().run(cmd, **kwargs)
        argv = list(cmd)
        if argv[:3] == ["docker", "image", "inspect"]:
            code = 0 if argv[-1] in self.present else 1
            return subprocess.CompletedProcess(argv, code, stdout="", stderr="")
        if "config" not in argv:
            return done
        tail = argv[argv.index("config") + 1 :]
        code = 0
        if tail == ["--images"]:
            out = "\n".join(self.images.values())
        elif tail == ["--services"]:
            out, code = "\n".join(self.images), self.services_code
        else:
            out = self.images[tail[-1]]
        return subprocess.CompletedProcess(argv, code, stdout=out + "\n", stderr="")


def _image_box(present: set[str], **kwargs: Any) -> _ImageBox:
    """An Ollama stack (OpenWebUI + the ollama container) whose engine answers once up."""
    webui = routes({_UI: _UP})

    def answer(request: urllib.request.Request) -> Any:
        if request.full_url != _ENGINE:
            return webui(request)
        if any("up" in c for c in machine.called):
            return _UP
        raise OSError("connection refused")

    machine = _ImageBox(
        {"openwebui": _OWUI, "ollama": _OLLAMA},
        present,
        stdout={"docker info": "{}"},
        which=DOCKER,
        urls=answer,
        **kwargs,
    )
    return machine


def _said(face: FakeUI) -> list[str]:
    said: list[str] = []
    face.say = lambda text, **k: said.append(str(text))  # type: ignore[method-assign]
    return said


def test_up_never_pulls_when_images_present(isolated_home: Path) -> None:
    """Once the images are on the machine, an ordinary start asks no registry anything."""
    machine = _image_box({_OWUI, _OLLAMA})
    face = FakeUI()
    said = _said(face)
    ServerBackend(sys=machine, ui=face).start(LINUX_NVIDIA, config.Config(mode="server"))
    base = server.compose_cmd(isolated_home / "stack", ["engine"], gpu_overlay=False)
    assert machine.called == [[*base, "up", "-d", "--remove-orphans", "--pull", "never"]]
    # Asked of the active profiles, and quietly: the answers are not worth a log line.
    asked = [
        (c, kw["log"])
        for c, kw in zip(machine.ran, machine.ran_kwargs, strict=True)
        if "config" in c or c[:3] == ["docker", "image", "inspect"]
    ]
    assert [c for c, _ in asked] == [
        [*base, "config", "--images"],
        ["docker", "image", "inspect", "--format", "{{.Id}}", _OWUI],
        ["docker", "image", "inspect", "--format", "{{.Id}}", _OLLAMA],
    ]
    assert all(quiet is False for _, quiet in asked)
    assert not any("Downloading" in line for line in said)


def test_up_pulls_only_missing_images_first(isolated_home: Path) -> None:
    """A first start, or a profile switched on since: only what is missing is fetched."""
    machine = _image_box({_OWUI})
    face = FakeUI()
    said = _said(face)
    ServerBackend(sys=machine, ui=face).start(LINUX_NVIDIA, config.Config(mode="server"))
    base = server.compose_cmd(isolated_home / "stack", ["engine"], gpu_overlay=False)
    assert machine.called == [
        [*base, "pull", "ollama"],
        [*base, "up", "-d", "--remove-orphans", "--pull", "never"],
    ]
    assert said.count("Downloading container images…") == 1


def test_up_pulls_the_active_set_when_compose_cannot_name_the_services(
    isolated_home: Path,
) -> None:
    machine = _image_box(set(), services_code=1)
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    base = server.compose_cmd(isolated_home / "stack", ["engine"], gpu_overlay=False)
    assert machine.called[0] == [*base, "pull"]


def test_a_failed_first_pull_is_friendly_and_starts_nothing(isolated_home: Path) -> None:
    base = server.compose_cmd(isolated_home / "stack", ["engine"], gpu_overlay=False)
    machine = _image_box({_OWUI}, codes={" ".join([*base, "pull"]): 1})
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, config.Config(mode="server"))
    assert exc.value.problem == "Docker couldn't download images it needs."
    assert exc.value.fix == "Connect to the internet and run `lepika up` again."
    assert not any("up" in c for c in machine.called)


def _every_profile(*tail: str) -> str:
    """A compose command over every profile, as `FakeSystem` matches its leading words."""
    every = server.compose_cmd(paths.stack_dir(), list(server.INACTIVE), gpu_overlay=False)
    return " ".join([*every, *tail])


def _stop(machine: FakeSystem) -> bool:
    return ServerBackend(sys=machine, ui=FakeUI()).stop(LINUX_NVIDIA, config.Config(mode="server"))


def _stack_down_events() -> list[dict[str, Any]]:
    text = (paths.logs_dir() / log.LOG_FILE).read_text(encoding="utf-8")
    events = [json.loads(line) for line in text.splitlines()]
    return [event for event in events if event["event"] == "stack.down"]


def test_stop_runs_compose_down(isolated_home: Path) -> None:
    machine = FakeSystem(which=DOCKER, stdout={_every_profile("ps"): "3f2a9c\n7d1e04\n"})
    assert _stop(machine) is True
    assert any(c[-1] == "down" for c in machine.ran)


def test_stop_asks_compose_for_the_stacks_containers_before_taking_them_down(
    isolated_home: Path,
) -> None:
    """Every profile, stopped ones too (`-a`), as ids: a read, so it is not logged."""
    machine = FakeSystem(which=DOCKER, stdout={_every_profile("ps"): "3f2a9c\n"})
    _stop(machine)
    compose = [
        (c, k)
        for c, k in zip(machine.ran, machine.ran_kwargs, strict=True)
        if c[:2] == ["docker", "compose"]
    ]
    assert [" ".join(c) for c, _ in compose] == [
        _every_profile("ps", "-a", "-q"),
        _every_profile("down"),
    ]
    ps_kwargs = compose[0][1]
    assert ps_kwargs["check"] is False and ps_kwargs["log"] is False
    assert ps_kwargs["timeout"] is not None


def test_stop_says_nothing_was_running_when_the_stack_had_no_containers(
    isolated_home: Path,
) -> None:
    machine = FakeSystem(which=DOCKER, stdout={_every_profile("ps"): ""})
    assert _stop(machine) is False
    # Still run: `down` also removes the stack's network, which outlives its containers.
    assert any(c[-1] == "down" for c in machine.ran)


def test_stop_reports_a_compose_down_that_fails(isolated_home: Path) -> None:
    """A failed stop is not "nothing was running": the containers may well still be up."""
    machine = FakeSystem(
        which=DOCKER,
        stdout={_every_profile("ps"): "3f2a9c\n"},
        codes={_every_profile("down"): 1},
    )
    with pytest.raises(FriendlyError) as exc:
        _stop(machine)
    assert exc.value.problem == "`docker compose down` failed."
    assert "lepika logs" in exc.value.fix
    # Written before the error: the log still says what `down` exited with.
    assert [event["exit"] for event in _stack_down_events()] == [1]


def test_stop_that_cannot_list_the_containers_does_not_claim_nothing_was_running(
    isolated_home: Path,
) -> None:
    machine = FakeSystem(which=DOCKER, codes={_every_profile("ps"): 1})
    assert _stop(machine) is True
    assert any(c[-1] == "down" for c in machine.ran)


def test_stop_whose_container_listing_times_out_still_takes_the_stack_down(
    isolated_home: Path,
) -> None:
    """The listing only decides what to say; a hung one must not skip the stop itself."""
    machine = FakeSystem(
        which=DOCKER,
        raises={_every_profile("ps"): FriendlyError("Command timed out after 30s", "Try again")},
    )
    assert _stop(machine) is True
    assert any(c[-1] == "down" for c in machine.ran)


def test_update_pulls_then_starts(isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    machine = FakeSystem(stdout={"docker info": "{}"}, which=DOCKER)
    started: list[str] = []
    monkeypatch.setattr(
        ServerBackend, "start", lambda self, info, cfg, **k: started.append("up") or "u"
    )
    ServerBackend(sys=machine, ui=FakeUI()).update(LINUX_NVIDIA, config.Config(mode="server"))
    assert any(c[-1] == "pull" for c in machine.called)
    assert started == ["up"]


_OLD_ENV = "OLLAMA_IMAGE='ollama/ollama:0.11.4'\nHF_TOKEN='hf_old'\nWEBUI_PORT='3000'\n"


def _old_names_at_each_compose_command(machine: FakeSystem, monkeypatch: Any) -> list[bool]:
    """Whether .env still held an old name as each compose command ran, in order."""
    env_path = paths.stack_dir() / ".env"
    seen: list[bool] = []

    def look(cmd: list[str]) -> None:
        if cmd[:2] == ["docker", "compose"]:
            lines = env_path.read_text().splitlines() if env_path.exists() else []
            seen.append(any(not line.startswith(("LEPIKA_", "COMPOSE_")) for line in lines))

    machine.while_running = look
    call = machine.call

    def recorded(cmd: Any, *, env: Any = None) -> int:
        look(list(cmd))
        return call(cmd, env=env)

    monkeypatch.setattr(machine, "call", recorded)
    return seen


def test_update_migrates_an_old_env_before_any_compose_command(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """compose.yml is replaced first; an .env still under the old names would leave
    every image empty, and `compose pull` would refuse the project."""
    env_path = paths.stack_dir() / ".env"
    env_path.write_text(_OLD_ENV)
    machine = FakeSystem(stdout={"docker info": "{}"}, which=DOCKER)
    seen = _old_names_at_each_compose_command(machine, monkeypatch)
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")
    ServerBackend(sys=machine, ui=FakeUI()).update(LINUX_NVIDIA, config.Config(mode="server"))
    assert any(c[-1] == "pull" for c in machine.called)
    assert seen and not any(seen)
    written = stack_env.read_env(env_path)
    assert written["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:0.11.4"
    assert written["LEPIKA_HF_TOKEN"] == "hf_old"


def test_down_migrates_an_old_env_before_any_compose_command(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (paths.stack_dir() / ".env").write_text(_OLD_ENV)
    machine = FakeSystem(which=DOCKER)
    seen = _old_names_at_each_compose_command(machine, monkeypatch)
    _stop(machine)
    assert any(c[-1] == "down" for c in machine.ran)
    assert seen and not any(seen)


def _image_ids(before: str, after: str) -> FakeSystem:
    """`docker image inspect` answers `before` until the pull has run, then `after`."""
    return FakeSystem(
        stdout={
            "docker info": "{}",
            "docker compose": "ollama/ollama:latest\n",
            "docker image inspect": [before, after],
        },
        which=DOCKER,
    )


def _server_update(machine: FakeSystem) -> list[UpdateStep]:
    steps = ServerBackend(sys=machine, ui=FakeUI()).update(
        LINUX_NVIDIA, config.Config(mode="server")
    )
    inspects = [
        kw
        for c, kw in zip(machine.ran, machine.ran_kwargs, strict=True)
        if c[:3] == ["docker", "image", "inspect"]
    ]
    # Once before the pull and once after; a quiet read, whatever it exits with.
    assert len(inspects) <= 2
    unchecked = {"check": False, "env": None, "timeout": None, "log": False, "ok": (0,)}
    assert all(kw == unchecked for kw in inspects)
    return steps


def test_server_update_reports_current_when_image_ids_are_unchanged(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")
    machine = _image_ids("sha256:aaa\n", "sha256:aaa\n")
    steps = _server_update(machine)
    assert steps == [UpdateStep("Container images", "current")]
    inspect = next(c for c in machine.ran if c[:3] == ["docker", "image", "inspect"])
    assert inspect[-1] == "ollama/ollama:latest"


def test_server_update_reports_upgraded_when_they_change(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")
    steps = _server_update(_image_ids("sha256:aaa\n", "sha256:bbb\n"))
    assert steps == [UpdateStep("Container images", "upgraded")]


def test_server_update_reports_upgraded_when_images_appear_for_the_first_time(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No id before the pull and one after: the pull certainly fetched something."""
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")
    steps = _server_update(_image_ids("", "sha256:bbb\n"))
    assert steps == [UpdateStep("Container images", "upgraded")]


@pytest.mark.parametrize(
    "machine",
    [
        FakeSystem(stdout={"docker info": "{}", "docker compose": ""}, which=DOCKER),
        _image_ids("", ""),
        _image_ids("sha256:aaa\n", ""),
    ],
    ids=["no images listed", "no ids", "no ids after the pull"],
)
def test_server_update_does_not_claim_up_to_date_when_image_ids_are_unreadable(
    machine: FakeSystem, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")
    steps = _server_update(machine)
    assert steps == [
        UpdateStep(
            "Container images",
            "note",
            "pulled the latest images; could not tell whether anything changed",
        )
    ]


def test_gpu_note_only_when_docker_cannot_see_the_gpu() -> None:
    note = server.gpu_note(LINUX_NVIDIA, sys=FakeSystem(stdout={"docker info": "{}"}))
    assert note is not None and "CPU" in note
    assert (
        server.gpu_note(LINUX_NVIDIA, sys=FakeSystem(stdout={"docker info": '{"nvidia": {}}'}))
        is None
    )
    assert server.gpu_note(MAC, sys=FakeSystem()) is None


def test_logs_returns_compose_and_lepika_logs(isolated_home: Path) -> None:
    from lepika import paths

    (paths.logs_dir() / "lepika.log").write_text('{"event": "x"}\n')
    machine = FakeSystem(stdout={"docker compose": "ollama-1 | ready\n"})
    sections = dict(ServerBackend(sys=machine, ui=FakeUI()).logs(20))
    assert "ready" in sections["docker compose"]
    assert '"event": "x"' in sections["lepika.log"]
    tail_cmd = next(c for c in machine.ran if "logs" in c)
    assert "--tail" in tail_cmd and "20" in tail_cmd


def test_stop_with_the_daemon_down_says_to_retry_down(isolated_home: Path) -> None:
    """`lepika down` cannot finish without the daemon: the containers come back with it."""
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=FakeSystem(which=DOCKER, codes={"docker info": 1}), ui=FakeUI()).stop(
            LINUX_NVIDIA, config.Config(mode="server")
        )
    assert "not running" in exc.value.problem
    assert "lepika down" in exc.value.fix
    assert "lepika up" not in exc.value.fix


def test_update_with_the_daemon_down_says_to_retry_update(
    isolated_home: Path,
) -> None:
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=FakeSystem(which=DOCKER, codes={"docker info": 1}), ui=FakeUI()).update(
            LINUX_NVIDIA, config.Config(mode="server")
        )
    assert "lepika update" in exc.value.fix


def test_start_stack_names_the_mode_in_the_stack_up_line(isolated_home: Path) -> None:
    """Both backends write `stack.up`; only the mode tells the two apart in the log."""
    ServerBackend(sys=_box({"docker info": '{"nvidia": {}}\n'}), ui=FakeUI()).start(
        LINUX_NVIDIA, config.Config(mode="server", model="qwen3:8b")
    )
    text = (paths.logs_dir() / log.LOG_FILE).read_text(encoding="utf-8")
    line = next(json.loads(x) for x in text.splitlines() if json.loads(x)["event"] == "stack.up")
    assert line["mode"] == "server"


_VLLM = "http://127.0.0.1:8000/health"


def _vllm_box(vllm: Any = _UP, **kwargs: Any) -> FakeSystem:
    """A Docker host with the GPU in Docker and port 11434 free; vLLM answers `vllm`."""
    return FakeSystem(
        stdout={"docker info": '{"nvidia": {}}'},
        which=DOCKER,
        urls=routes({_ENGINE: OSError("connection refused"), _VLLM: vllm, _UI: _UP}),
        **kwargs,
    )


def test_vllm_runs_the_hook_once_compose_up_succeeded_before_its_long_wait(
    isolated_home: Path,
) -> None:
    """The model is served from that moment on; a half-hour download must not unsave it."""
    machine = _vllm_box()
    face = FakeUI()
    said: list[str] = []
    face.say = lambda text, **k: said.append(str(text))  # type: ignore[method-assign]
    at_hook: list[tuple[int, bool, list[str]]] = []

    def hook() -> None:
        stopped = any("stop" in c for c in machine.ran)
        at_hook.append((len(machine.called), stopped, _probed(machine)))
        said.append("hook")

    cfg = config.Config(mode="server", model="org/repo")
    ServerBackend(sys=machine, ui=face).start(LINUX_NVIDIA, cfg, after_engine=hook)
    # `compose up` and the stop of the inactive profiles have run; vLLM was not yet asked.
    assert machine.called[0][-5:] == ["up", "-d", "--remove-orphans", "--pull", "never"]
    assert at_hook == [(1, True, [_ENGINE])]
    # A first start: vLLM is waited for online, then again once recreated offline.
    assert _probed(machine) == [_ENGINE, _VLLM, _VLLM, _UI]
    loading = next(i for i, line in enumerate(said) if "vLLM is loading" in line)
    assert said.index("hook") < loading


@pytest.mark.parametrize("cached", ["org/repo", ""], ids=["cached", "first-time"])
def test_vllm_speaks_of_a_download_only_when_there_can_be_one(
    isolated_home: Path, capsys: pytest.CaptureFixture[str], cached: str
) -> None:
    cfg = config.Config(mode="server", model="org/repo", vllm_cached_model=cached)
    machine = _vllm_box()
    machine.stdout["docker volume ls"] = server._VLLM_VOLUME
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    said = " ".join(capsys.readouterr().out.split())
    assert "vLLM is loading the model" in said and "watch with `lepika logs`." in said
    assert ("downloads the full weights" in said) == (not cached)


def test_a_vllm_readiness_timeout_comes_after_the_hook(isolated_home: Path) -> None:
    hooked: list[str] = []
    machine = _vllm_box(vllm=OSError("connection refused"))
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(
            LINUX_NVIDIA,
            config.Config(mode="server", model="org/repo"),
            after_engine=lambda: hooked.append("hook"),
        )
    assert "vLLM did not become ready" in exc.value.problem
    assert hooked == ["hook"]


def test_a_failed_vllm_compose_up_never_runs_the_hook(isolated_home: Path) -> None:
    machine = _vllm_box(codes={"docker compose": 1})
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(
            LINUX_NVIDIA,
            config.Config(mode="server", model="org/repo"),
            after_engine=lambda: pytest.fail("hook after a failed compose up"),
        )
    assert "lepika logs" in exc.value.fix


def test_a_remote_engine_runs_the_hook_after_it_answered(isolated_home: Path) -> None:
    remote = "http://gpu-box:11435/api/version"
    machine = FakeSystem(
        stdout={"docker info": "{}"}, which=DOCKER, urls=routes({remote: _UP, _UI: _UP})
    )
    at_hook: list[list[str]] = []
    cfg = config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:11435")
    ServerBackend(sys=machine, ui=FakeUI()).start(
        LINUX_NVIDIA, cfg, after_engine=lambda: at_hook.append(_probed(machine))
    )
    assert at_hook == [[remote]]
    assert _probed(machine) == [remote, _UI]


_SEED_SAID = "Downloading the models OpenWebUI needs for document uploads and voice input…"
_SEED_CANARY = "hf_CANARYserverSEEDtoken0123456789"


def _seed_box(check: int, fetch: int = 0, **kwargs: Any) -> FakeSystem:
    """A Docker host whose OpenWebUI container answers the model check with `check`
    (0: every model there, 3: one missing) and the download with `fetch`."""
    base = server.compose_cmd(paths.stack_dir(), ["engine"], gpu_overlay=False)
    codes = {
        " ".join([*base, "exec", "-T", "openwebui"]): check,
        " ".join([*base, "exec", "-T", "-e"]): fetch,
    }
    return _box({"docker info": "{}"}, codes=codes, **kwargs)


def _seed_start(machine: FakeSystem) -> tuple[str, list[str]]:
    face = FakeUI()
    said = _said(face)
    url = ServerBackend(sys=machine, ui=face).start(LINUX_NVIDIA, config.Config(mode="server"))
    return url, said


def _container(machine: FakeSystem, *tail: str) -> list[list[str]]:
    """Every compose command, run or called, that went on with `tail` after the base."""
    base = server.compose_cmd(paths.stack_dir(), ["engine"], gpu_overlay=False)
    every = [*machine.ran, *machine.called]
    return [c for c in every if c[: len(base) + len(tail)] == [*base, *tail]]


def test_server_seeds_models_only_when_missing(isolated_home: Path) -> None:
    """The default image ships the models, and a volume created from it holds them: a
    start that finds them downloads nothing and restarts nothing."""
    present = _seed_box(check=0)
    url, said = _seed_start(present)
    assert url == "http://localhost:3000"
    checks = _container(present, "exec", "-T", "openwebui")
    assert len(checks) == 1
    assert checks[0][-3:-1] == ["python", "-c"]
    kw = present.ran_kwargs[present.ran.index(checks[0])]
    assert (kw["check"], kw["log"]) == (False, False)
    assert _container(present, "exec", "-T", "-e") == []
    assert _container(present, "restart") == []
    assert _SEED_SAID not in said
    assert _probed(present) == [_ENGINE, _ENGINE, _UI]

    missing = _seed_box(check=3)
    url, said = _seed_start(missing)
    assert url == "http://localhost:3000"
    fetches = _container(missing, "exec", "-T", "-e")
    assert len(fetches) == 1
    fetch = fetches[0]
    assert fetch[fetch.index("openwebui") + 1 : -1] == ["python", "-c"]
    flags = fetch[: fetch.index("openwebui")]
    for value in ("HF_HUB_OFFLINE=0", "HF_HUB_DISABLE_IMPLICIT_TOKEN=1", "HF_TOKEN="):
        assert flags[flags.index(value) - 1] == "-e"
    # After the stack is up and the UI answered; then only OpenWebUI restarts, as its
    # embedding model loads at startup, and is waited for again.
    up = next(i for i, c in enumerate(missing.called) if "up" in c)
    assert missing.called.index(fetch) > up
    assert said.count(_SEED_SAID) == 1
    restarts = _container(missing, "restart")
    assert [c[-2:] for c in restarts] == [["restart", "openwebui"]]
    assert _probed(missing) == [_ENGINE, _ENGINE, _UI, _UI]


def test_seed_snippet_has_no_token(isolated_home: Path) -> None:
    """The download is anonymous: no token of the user's is handed to the container."""
    (paths.stack_dir() / ".env").write_text(f"LEPIKA_HF_TOKEN='{_SEED_CANARY}'\n")
    machine = _seed_box(check=3, environ={"HF_TOKEN": _SEED_CANARY})
    _seed_start(machine)
    fetch = _container(machine, "exec", "-T", "-e")[0]
    text = "\n".join(" ".join(c) for c in [*machine.ran, *machine.called])
    leaked = "HF_TOKEN=" + _SEED_CANARY in text or _SEED_CANARY in text
    assert not leaked, "canary leaked"
    assert fetch[fetch.index("HF_TOKEN=") - 1] == "-e"
    assert "token=False" in fetch[-1]
    # Nothing beyond what the docker privacy profile leaves of LePika's own environment.
    assert machine.called_env[machine.called.index(fetch)] is None


def test_a_failed_seed_warns_and_still_starts(isolated_home: Path) -> None:
    machine = _seed_box(check=3, fetch=1)
    url, said = _seed_start(machine)
    assert url == "http://localhost:3000"
    assert _container(machine, "restart") == []
    warning = [line for line in said if "aren't downloaded yet" in line]
    assert len(warning) == 1 and "`lepika update`" in warning[0]


def test_a_failed_restart_after_the_seed_says_how_to_finish(isolated_home: Path) -> None:
    """The next start finds the models present and restarts nothing, so it says so now."""
    base = server.compose_cmd(paths.stack_dir(), ["engine"], gpu_overlay=False)
    machine = _seed_box(check=3)
    machine.codes[" ".join([*base, "restart"])] = 1
    url, said = _seed_start(machine)
    assert url == "http://localhost:3000"
    warning = [line for line in said if "Couldn't restart OpenWebUI" in line]
    assert len(warning) == 1 and "`lepika down`, then `lepika up`" in warning[0]
    assert _probed(machine) == [_ENGINE, _ENGINE, _UI]


def test_a_restart_that_times_out_after_the_seed_warns_and_still_starts(
    isolated_home: Path,
) -> None:
    """A hung `restart` is the same outcome as a failed one: the models are there, and
    the next stop and start loads them."""
    base = server.compose_cmd(paths.stack_dir(), ["engine"], gpu_overlay=False)
    machine = _seed_box(check=3)
    machine.raises[" ".join([*base, "restart"])] = FriendlyError(
        "Command timed out after 120s", "Try again"
    )
    url, said = _seed_start(machine)
    assert url == "http://localhost:3000"
    warning = [line for line in said if "Couldn't restart OpenWebUI" in line]
    assert len(warning) == 1 and "`lepika down`, then `lepika up`" in warning[0]
    assert _probed(machine) == [_ENGINE, _ENGINE, _UI]


def test_the_seed_check_counts_missing_as_an_answer(isolated_home: Path) -> None:
    """A model reported missing is the answer the check exists for, not a failure."""
    machine = _seed_box(check=3)
    _seed_start(machine)
    check = _container(machine, "exec", "-T", "openwebui")[0]
    kw = machine.ran_kwargs[machine.ran.index(check)]
    assert tuple(kw["ok"]) == (0, offline_models.CONTAINER_MISSING)


def test_a_seed_check_that_cannot_run_downloads_nothing(isolated_home: Path) -> None:
    """Any other answer (no container, no python) cannot say a model is missing."""
    machine = _seed_box(check=1)
    url, said = _seed_start(machine)
    assert url == "http://localhost:3000"
    assert _container(machine, "exec", "-T", "-e") == []
    assert _SEED_SAID not in said


def test_update_repairs_missing_models(isolated_home: Path) -> None:
    """A volume from an older or slimmer image keeps lacking them; update fills them in."""
    machine = _seed_box(check=3)
    ServerBackend(sys=machine, ui=FakeUI()).update(LINUX_NVIDIA, config.Config(mode="server"))
    assert len(_container(machine, "exec", "-T", "-e")) == 1
    assert [c[-2:] for c in _container(machine, "restart")] == [["restart", "openwebui"]]
