"""vLLM profile: full-weight HF repos on Server mode, Linux + NVIDIA."""

from __future__ import annotations

import dataclasses
import json
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from fakes import Backends, FakeBackend, FakeResponse, FakeSystem, FakeUI, routes
from typer.testing import CliRunner

from lepika import (
    backend,
    cli,
    config,
    detect,
    doctor,
    engine,
    health,
    models,
    paths,
    server,
    serving,
    stack_env,
    system,
    ui,
    wizard,
)
from lepika.errors import FriendlyError
from lepika.server import ServerBackend

runner = CliRunner()
LINUX_NVIDIA = detect.Machine("linux", "x86_64", "nvidia", 64.0)
MAC = detect.Machine("macos", "arm64", "apple", 32.0)
REPO = "meta-llama/Llama-3.1-8B-Instruct"
DOCKER = {"docker": "/usr/bin/docker"}
# Port 11434, which Server's pre-flight asks about before anything starts: free here.
PORT_FREE = {"http://127.0.0.1:11434/api/version": urllib.error.URLError("refused")}


def test_uses_vllm_only_for_full_weight_repos() -> None:
    assert models.uses_vllm(REPO) is True
    assert models.uses_vllm("qwen3:8b") is False
    assert models.uses_vllm("hf.co/unsloth/gemma-3-4b-it-GGUF") is False
    assert models.uses_vllm("") is False


def test_vllm_allowed_needs_server_linux_nvidia_and_our_own_engine() -> None:
    assert serving.vllm_allowed(config.Config(mode="server"), LINUX_NVIDIA) is True
    assert serving.vllm_allowed(config.Config(mode="express"), LINUX_NVIDIA) is False
    assert serving.vllm_allowed(config.Config(mode="server"), MAC) is False
    # `lepika connect` pointed us at someone else's Ollama: we start no vLLM at all,
    # so accepting a repo here would save a model the stack never serves.
    assert (
        serving.vllm_allowed(config.Config(mode="server", engine_managed=False), LINUX_NVIDIA)
        is False
    )


def test_vllm_active_is_the_one_predicate_for_a_running_vllm() -> None:
    assert serving.vllm_active(config.Config(mode="server", model=REPO)) is True
    assert serving.vllm_active(config.Config(mode="server", model="qwen3:8b")) is False
    assert (
        serving.vllm_active(config.Config(mode="server", model=REPO, engine_managed=False)) is False
    )
    # There is no vLLM container in Express mode, so a leftover repo ref (a switch
    # that failed halfway) must not make status/doctor/model list report one.
    assert serving.vllm_active(config.Config(mode="express", model=REPO)) is False


CPU_LINUX = detect.Machine("linux", "x86_64", "none", 64.0)


def test_validate_accepts_hf_repo_where_vllm_or_an_import_runs_and_rejects_elsewhere() -> None:
    ref = models.parse_model_ref(REPO)
    assert wizard._validate(ref, config.Config(mode="server"), LINUX_NVIDIA) == ref
    # Express on Apple Silicon — and on NVIDIA, where `ensure_mlx` installs Ollama's
    # MLX bundle: Ollama imports the weights either way (rule 10).
    assert wizard._validate(ref, config.Config(mode="express"), MAC) == ref
    assert wizard._validate(ref, config.Config(mode="express"), LINUX_NVIDIA) == ref
    with pytest.raises(FriendlyError) as exc:
        wizard._validate(ref, config.Config(mode="express"), CPU_LINUX)
    assert "GGUF" in exc.value.fix
    assert "Apple Silicon" in exc.value.problem
    assert "NVIDIA GPU on Linux/Windows" in exc.value.problem
    with pytest.raises(FriendlyError):
        wizard._validate(ref, config.Config(mode="server"), MAC)
    with pytest.raises(FriendlyError) as remote:
        wizard._validate(ref, config.Config(mode="server", engine_managed=False), LINUX_NVIDIA)
    assert "engine's machine" in remote.value.problem


def test_profiles_and_env_switch_to_vllm() -> None:
    cfg = config.Config(mode="server", model=REPO)
    assert server.profiles(cfg) == ["vllm"]
    values = server.env_values(cfg, existing={}, environ={})
    assert values["LEPIKA_VLLM_MODEL"] == REPO
    assert values["LEPIKA_ENABLE_OPENAI_API"] == "true"
    assert values["LEPIKA_OPENAI_API_BASE_URL"] == "http://vllm:8000/v1"
    assert values["LEPIKA_OPENAI_API_KEY"] == "none"
    assert values["LEPIKA_UPSTREAM"] == "vllm:8000"
    # The ollama service is stopped, so the UI offers vLLM's model and nothing else.
    assert values["LEPIKA_OLLAMA_BASE_URL"] == "http://ollama:11434"


def test_vllm_up_probes_health() -> None:
    sys = FakeSystem(urls=routes({"http://127.0.0.1:8000/health": FakeResponse()}))
    assert health.vllm_up("http://127.0.0.1:8000", sys=sys) is True
    assert [r.full_url for r in sys.requested] == ["http://127.0.0.1:8000/health"]


def test_vllm_up_is_false_when_nothing_answers() -> None:
    refused = OSError("connection refused")
    sys = FakeSystem(urls=routes({"http://127.0.0.1:8000/health": refused}))
    assert health.vllm_up("http://127.0.0.1:8000", sys=sys) is False


def test_start_stack_waits_for_vllm_not_ollama(isolated_home: Path) -> None:
    cfg = config.Config(mode="server", model=REPO)
    vllm = "http://127.0.0.1:8000/health"
    webui = "http://127.0.0.1:3000/health"
    port = "http://127.0.0.1:11434/api/version"
    machine = FakeSystem(
        stdout={"docker info": '{"nvidia": {}}'},
        which=DOCKER,
        urls=routes({**PORT_FREE, vllm: FakeResponse(), webui: FakeResponse()}),
    )
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    # After the pre-flight's look at port 11434, Ollama is never waited for.
    # vLLM is asked twice: once online, once recreated offline.
    assert [r.full_url for r in machine.requested] == [port, vllm, vllm, webui]


def test_start_stack_vllm_without_toolkit_is_friendly(isolated_home: Path) -> None:
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(
            sys=FakeSystem(stdout={"docker info": "{}"}, which=DOCKER, urls=routes(PORT_FREE)),
            ui=FakeUI(),
        ).start(LINUX_NVIDIA, config.Config(mode="server", model=REPO))
    assert "Container Toolkit" in exc.value.fix


def test_hf_token_prompt_writes_once_and_skips_when_present(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    asked: list[str] = []
    server.hf_token_prompt(
        env,
        sys=FakeSystem(environ={}),
        ui=FakeUI(secret_reader=lambda prompt: asked.append("?") or "hf_abc"),
    )
    assert stack_env.read_env(env)["LEPIKA_HF_TOKEN"] == "hf_abc"
    server.hf_token_prompt(
        env,
        sys=FakeSystem(environ={}),
        ui=FakeUI(secret_reader=lambda prompt: pytest.fail("asked twice")),
    )
    assert asked == ["?"]


def test_hf_token_prompt_skips_when_the_shell_has_one(tmp_path: Path) -> None:
    server.hf_token_prompt(
        tmp_path / ".env",
        sys=FakeSystem(environ={"HF_TOKEN": "hf_from_shell"}),
        ui=FakeUI(secret_reader=lambda prompt: pytest.fail("asked anyway")),
    )


def test_hf_token_prompt_accepts_empty(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    server.hf_token_prompt(env, sys=FakeSystem(environ={}), ui=FakeUI(secrets=[""]))
    assert stack_env.read_env(env).get("LEPIKA_HF_TOKEN", "") == ""


def test_model_add_hf_repo_in_server_mode_saves_without_pulling(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """vLLM downloads on start, so there is nothing to pull — the config change is the action."""
    config.save(config.Config(mode="server"))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(engine, "pull_model", lambda *a, **k: pytest.fail("no pull for vLLM"))
    monkeypatch.setattr(server, "hf_token_prompt", lambda env, **k: None)
    # A start that succeeds runs its hook, as the real one does once `compose up` has.
    monkeypatch.setattr(backend, "backend_for", Backends(server=FakeBackend(url="u")))
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    result = runner.invoke(cli.app, ["model", "add", REPO])
    assert result.exit_code == 0, result.output
    assert config.load().model == REPO
    assert "lepika up" in result.output or "starting" in result.output.lower()


def test_wizard_saves_the_vllm_model_once_compose_up_has_succeeded(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The stack is started for the model it is given; the file follows once it is up."""
    config.save(config.Config(mode="server"))
    seen: list[str] = []
    machine = FakeSystem(which=DOCKER)
    monkeypatch.setattr(models, "load_curated", lambda **k: [])
    face = FakeUI(reader=lambda *a, **k: REPO)
    monkeypatch.setattr(server, "hf_token_prompt", lambda env, **k: seen.append("token"))
    monkeypatch.setattr(engine, "pull_model", lambda *a, **k: pytest.fail("no pull for vLLM"))

    def fake_start(info: Any, cfg: Any, after_engine: Any = None, **k: Any) -> str:
        seen.append(f"start:{cfg.model}:{config.load().model}")
        if after_engine is not None:
            after_engine()
        seen.append(f"hook:{config.load().model}")
        return "http://localhost:3000"

    backends = Backends(server=FakeBackend(on_start=fake_start))
    result = wizard.run_wizard(
        LINUX_NVIDIA,
        mode="server",
        sys=machine,
        ui=face,
        backends=lambda cfg: backends(cfg, sys=machine, ui=face),
    )
    # The wizard hands the URL back; the CLI is what opens it.
    assert result is not None and result[1] == "http://localhost:3000"
    assert seen == ["token", f"start:{REPO}:", f"hook:{REPO}"]
    assert config.load().model == REPO


def test_wizard_keeps_the_old_model_when_vllm_never_got_to_compose_up(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", model="qwen3:8b"))
    monkeypatch.setattr(models, "load_curated", lambda **k: [])
    monkeypatch.setattr(server, "hf_token_prompt", lambda env, **k: None)

    def no_toolkit(info: Any, cfg: Any, **k: Any) -> str:
        raise FriendlyError("vLLM needs the GPU inside Docker, and Docker can't see it.", "x")

    backends = Backends(server=FakeBackend(on_start=no_toolkit))
    machine = FakeSystem(which=DOCKER)
    face = FakeUI(reader=lambda *a, **k: REPO)
    with pytest.raises(FriendlyError):
        wizard.run_wizard(
            LINUX_NVIDIA,
            mode="server",
            sys=machine,
            ui=face,
            backends=lambda cfg: backends(cfg, sys=machine, ui=face),
        )
    assert config.load() == config.Config(mode="server", model="qwen3:8b")


def test_dry_run_says_it_would_start_vllm(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server"))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", FakeSystem(which=DOCKER))
    monkeypatch.setattr(models, "load_curated", lambda **k: [])
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: REPO))
    result = runner.invoke(cli.app, ["--dry-run", "--mode", "server"])
    assert result.exit_code == 0, result.output
    assert f"would: start vLLM with {REPO}" in result.output
    assert "would: pull model" not in result.output


def test_status_labels_and_probes_vllm(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(health, "api_up", lambda url, **k: pytest.fail("Ollama is not the engine"))
    monkeypatch.setattr(health, "vllm_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    assert "Engine (vLLM)" in result.output
    # The engine URL row must name what was probed, not an Ollama port nothing binds.
    assert "8000" in result.output


def test_doctor_checks_vllm_when_the_model_needs_it(isolated_home: Path) -> None:
    config.save(config.Config(mode="server", model=REPO))
    # Only vLLM and OpenWebUI answer: probing Ollama's URL would raise, unanswered.
    fake = FakeSystem(
        which={"docker": "/usr/bin/docker"},
        stdout={"docker info": '{"nvidia": {}}'},
        urls=routes(
            {
                "http://127.0.0.1:8000/health": urllib.error.URLError("refused"),
                "http://127.0.0.1:3000/health": FakeResponse(),
            }
        ),
    )
    results = doctor.run_checks(LINUX_NVIDIA, sys=fake)
    failed = {r.name: r for r in results if not r.ok}
    assert "Engine (vLLM) responding" in failed
    assert [r.full_url for r in fake.requested] == [
        "http://127.0.0.1:8000/health",
        "http://127.0.0.1:3000/health",
    ]


def test_model_list_on_a_vllm_stack_says_there_is_no_ollama_list(isolated_home: Path) -> None:
    """Ollama is stopped by design, so "run `lepika up`" would loop forever."""
    config.save(config.Config(mode="server", model=REPO))
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "vLLM" in result.exception.problem
    assert "lepika model add" in result.exception.fix


def test_model_rm_on_a_vllm_stack_says_there_is_nothing_to_remove(isolated_home: Path) -> None:
    config.save(config.Config(mode="server", model=REPO))
    result = runner.invoke(cli.app, ["model", "rm", REPO])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "nothing to remove" in result.exception.problem
    assert "lepika model add" in result.exception.fix


def test_expose_on_a_vllm_box_prints_an_openai_url_not_a_connect_line(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`lepika connect` probes Ollama's /api/version; Caddy in front of vLLM never answers it."""
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(
        backend, "backend_for", Backends(server=FakeBackend(on_start=lambda info, cfg, **k: "u"))
    )
    monkeypatch.setattr(server, "lan_ips", lambda **k: ["192.168.1.20"])
    result = runner.invoke(cli.app, ["expose"])
    assert result.exit_code == 0, result.output
    key = stack_env.read_env(paths.stack_dir() / stack_env.ENV_FILE)["LEPIKA_API_KEY"]
    assert key in result.output
    assert "http://192.168.1.20:11435/v1" in result.output
    assert "lepika connect http" not in result.output
    said = " ".join(result.output.split())
    assert "Where LePika runs that OpenWebUI, this lasts until that OpenWebUI restarts." in said


def test_model_add_starts_the_stack_for_the_model_it_is_about_to_pull(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Switching off a vLLM model: the stack has to come up on the *new* model's profile.

    With the saved `org/repo` still in the config, `profiles()` says vllm, ollama stays
    stopped, and the pull fails with "Could not reach the engine".
    """
    config.save(config.Config(mode="server", model=REPO))
    started: list[str] = []
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", FakeSystem(which=DOCKER))
    monkeypatch.setattr(
        ServerBackend, "start", lambda self, info, cfg, **k: started.append(cfg.model) or ""
    )
    monkeypatch.setattr(engine, "pull_model", lambda *a, **k: None)
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert started == ["qwen3:8b"]
    assert config.load().model == "qwen3:8b"


def test_model_add_keeps_the_old_model_when_the_pull_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The target model reaches the stack, but only a successful pull reaches the config."""
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", FakeSystem(which=DOCKER))
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "u")

    def boom(*a: Any, **k: Any) -> None:
        raise FriendlyError("no", "fix")

    monkeypatch.setattr(engine, "pull_model", boom)
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code != 0
    assert config.load().model == REPO


def test_wizard_starts_the_stack_for_the_ollama_model_it_is_about_to_pull(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", model=REPO))
    started: list[str] = []
    machine = FakeSystem(which=DOCKER)
    monkeypatch.setattr(models, "load_curated", lambda **k: [])
    face = FakeUI(reader=lambda *a, **k: "qwen3:8b")
    monkeypatch.setattr(engine, "pull_model", lambda *a, **k: None)

    def fake_start(info: Any, cfg: Any, after_engine: Any = None, **k: Any) -> str:
        started.append(cfg.model)
        if after_engine is not None:
            after_engine()
        return "http://localhost:3000"

    backends = Backends(server=FakeBackend(on_start=fake_start))
    result = wizard.run_wizard(
        LINUX_NVIDIA,
        mode="server",
        sys=machine,
        ui=face,
        backends=lambda cfg: backends(cfg, sys=machine, ui=face),
    )
    # The wizard hands the URL back; the CLI is what opens it.
    assert result is not None and result[1] == "http://localhost:3000"
    assert started == ["qwen3:8b"]
    assert config.load().model == "qwen3:8b"


def test_rotate_on_a_vllm_box_stays_off_the_ollama_connect_line(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`lepika connect` rejects a vLLM engine, so the reconnect hint must not name it."""
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(
        backend, "backend_for", Backends(server=FakeBackend(on_start=lambda info, cfg, **k: "u"))
    )
    monkeypatch.setattr(server, "lan_ips", lambda **k: ["192.168.1.20"])
    runner.invoke(cli.app, ["expose"])
    result = runner.invoke(cli.app, ["expose", "--rotate"])
    assert result.exit_code == 0, result.output
    assert "lepika connect http" not in result.output
    assert "old key" in result.output
    # The same one line as an Ollama box: the key alone, never inside a command.
    key = stack_env.read_env(paths.stack_dir() / stack_env.ENV_FILE)["LEPIKA_API_KEY"]
    shown = [line for line in result.output.splitlines() if key in line]
    on_its_own = shown == [f"Paste this key when asked: {key}"]
    assert on_its_own, "the key was not printed on its own line"


def test_engine_label_follows_the_model() -> None:
    assert serving.engine_label(config.Config(mode="server", model=REPO)) == "vLLM"
    assert serving.engine_label(config.Config(mode="server", model="qwen3:8b")) == "Ollama"
    assert serving.engine_label(config.Config(mode="express", model=REPO)) == "Ollama"


def test_up_says_vllm_in_the_plan_sentence(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", FakeSystem(which=DOCKER))
    monkeypatch.setattr(
        backend,
        "backend_for",
        Backends(server=FakeBackend(on_start=lambda info, cfg, **k: "http://localhost:3000")),
    )
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    result = runner.invoke(cli.app, ["up"])
    assert result.exit_code == 0, result.output
    assert "OpenWebUI + vLLM" in result.output


def _add_vllm_model(monkeypatch: pytest.MonkeyPatch, machine: FakeSystem) -> Any:
    """`lepika model add REPO` on a Server box, over the real `ServerBackend`."""
    config.save(config.Config(mode="server", model="qwen3:8b"))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", machine)
    monkeypatch.setattr(server, "hf_token_prompt", lambda env, **k: None)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    return runner.invoke(cli.app, ["model", "add", REPO])


def _vllm_box(vllm: Any, **kwargs: Any) -> FakeSystem:
    """Docker sees the GPU and port 11434 is free; vLLM's health answers `vllm`. The
    volume vLLM keeps its downloads in exists."""
    return FakeSystem(
        stdout={"docker info": '{"nvidia": {}}', "docker volume ls": "lepika_hf-cache\n"},
        which=DOCKER,
        urls=routes(
            {
                **PORT_FREE,
                "http://127.0.0.1:8000/health": vllm,
                "http://127.0.0.1:3000/health": FakeResponse(),
            }
        ),
        **kwargs,
    )


def test_model_add_vllm_is_saved_and_announced_once_compose_up_succeeded(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    on_disk: list[str] = []
    machine = _vllm_box(FakeResponse())
    # `compose stop` of the inactive profiles, which runs right after `up`.
    machine.while_running = lambda cmd: (
        on_disk.append(config.load().model) if "stop" in cmd else None
    )
    result = _add_vllm_model(monkeypatch, machine)
    assert result.exit_code == 0, result.output
    assert on_disk == ["qwen3:8b"]
    assert config.load().model == REPO
    out = " ".join(result.output.split())
    assert out.index(f"✓ Set: {REPO} — starting vLLM…") < out.index("vLLM is loading")


def test_model_add_vllm_whose_readiness_wait_times_out_stays_saved(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """vLLM is downloading tens of GB: the next `lepika up` must keep it going."""
    result = _add_vllm_model(monkeypatch, _vllm_box(OSError("connection refused")))
    assert isinstance(result.exception, FriendlyError)
    assert "vLLM did not become ready" in result.exception.problem
    assert config.load().model == REPO


def test_model_add_vllm_whose_compose_up_fails_leaves_the_config(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    result = _add_vllm_model(monkeypatch, _vllm_box(FakeResponse(), codes={"docker compose": 1}))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "`docker compose up` failed."
    assert config.load() == config.Config(mode="server", model="qwen3:8b")
    assert "✓ Set" not in result.output


def test_model_add_vllm_refused_before_compose_up_leaves_the_config(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    machine = FakeSystem(stdout={"docker info": "{}"}, which=DOCKER, urls=routes(PORT_FREE))
    result = _add_vllm_model(monkeypatch, machine)
    assert isinstance(result.exception, FriendlyError)
    assert "Container Toolkit" in result.exception.fix
    assert machine.called == []
    assert config.load() == config.Config(mode="server", model="qwen3:8b")


def _start_vllm(machine: FakeSystem, cfg: config.Config) -> str:
    """One Server-mode start of `cfg`; the `LEPIKA_VLLM_OFFLINE` its first `compose up`
    read, which is what vLLM starts with before any recreate."""
    read: list[str] = []
    call = machine.call

    def recorded(cmd: Any, *, env: Any = None) -> int:
        if not read:
            read.append(stack_env.read_env(paths.stack_dir() / ".env")["LEPIKA_VLLM_OFFLINE"])
        return call(cmd, env=env)

    machine.call = recorded  # type: ignore[method-assign]
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    return read[0]


def test_compose_hands_vllm_the_offline_switch() -> None:
    text = (Path(server.__file__).parent / "stack" / "compose.yml").read_text(encoding="utf-8")
    vllm_block = text.split("\n  vllm:")[1].split("\n  caddy:")[0]
    assert "      HF_HUB_OFFLINE: ${LEPIKA_VLLM_OFFLINE}\n" in vllm_block


def test_vllm_cached_model_round_trips_and_defaults_to_empty(isolated_home: Path) -> None:
    assert config.Config().vllm_cached_model == ""
    config.save(config.Config(mode="server", model=REPO, vllm_cached_model=REPO))
    assert config.load().vllm_cached_model == REPO
    # A config.toml written before the setting existed.
    config.config_path().write_text('mode = "server"\n', encoding="utf-8")
    assert config.load().vllm_cached_model == ""


def test_vllm_offline_after_first_ready(isolated_home: Path) -> None:
    """The first start downloads the weights; every one after that asks the Hub nothing."""
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    assert _start_vllm(_vllm_box(FakeResponse()), cfg) == "0"
    assert config.load().vllm_cached_model == REPO
    assert _start_vllm(_vllm_box(FakeResponse()), config.load()) == "1"


def test_vllm_online_for_new_model(isolated_home: Path) -> None:
    """A different model is the user asking for a download: that start goes online."""
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model="org/older-model")
    config.save(cfg)
    assert _start_vllm(_vllm_box(FakeResponse()), cfg) == "0"
    assert config.load().vllm_cached_model == REPO


def test_vllm_is_not_recorded_as_cached_before_it_answered(isolated_home: Path) -> None:
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    with pytest.raises(FriendlyError):
        _start_vllm(_vllm_box(OSError("connection refused")), cfg)
    assert config.load().vllm_cached_model == ""


def test_an_offline_vllm_that_never_answers_says_to_run_update(isolated_home: Path) -> None:
    """Its weights may be gone (a removed volume); going online is the user's call."""
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(OSError("connection refused"))
    with pytest.raises(FriendlyError) as exc:
        _start_vllm(machine, cfg)
    assert "vLLM did not become ready" in exc.value.problem
    assert "offline" in exc.value.problem
    assert "lepika update" in exc.value.fix
    # Never retried online behind the user's back.
    assert len([c for c in machine.called if "up" in c]) == 1
    assert stack_env.read_env(paths.stack_dir() / ".env")["LEPIKA_VLLM_OFFLINE"] == "1"


def test_an_offline_vllm_whose_volume_is_gone_fails_at_once(isolated_home: Path) -> None:
    """`docker system prune --volumes`, then `lepika up`: no half-hour wait for a vLLM
    that cannot start, and the next start goes online to download the model again."""
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse())
    machine.stdout["docker volume ls"] = "lepika_openwebui\nlepika_ollama\n"
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert "gone" in exc.value.problem
    assert "lepika update" in exc.value.fix
    assert machine.called == []  # nothing pulled or started
    assert machine.slept == []
    assert config.load().vllm_cached_model == ""
    assert _start_vllm(_vllm_box(FakeResponse()), config.load()) == "0"


def test_an_unreadable_volume_list_is_no_reason_to_refuse(isolated_home: Path) -> None:
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse(), codes={"docker volume ls": 1})
    machine.stdout["docker volume ls"] = ""
    assert _start_vllm(machine, cfg) == "1"
    assert config.load().vllm_cached_model == REPO


def _vllm_ps(*args: str) -> str:
    """The compose command a vLLM start asks about its container with."""
    base = server.compose_cmd(paths.stack_dir(), ["vllm"], gpu_overlay=True)
    return " ".join([*base, "ps", *args])


@pytest.mark.parametrize(
    "states",
    [["running 0", "restarting 1"], ["running 0", "running 1"], ["running 0", "exited 0"]],
    ids=["restarting", "restarted", "exited"],
)
def test_an_offline_vllm_that_stops_fails_without_waiting_out_the_clock(
    isolated_home: Path, states: list[str]
) -> None:
    """Offline with its weights gone, vLLM exits and its restart policy loops: say so as
    soon as Docker shows it, not after half an hour."""
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(OSError("connection refused"))
    machine.stdout[_vllm_ps("-a", "-q", "vllm")] = "c0ffee\n"
    machine.stdout["docker inspect"] = states
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert "vLLM stopped" in exc.value.problem
    assert "offline" in exc.value.problem
    assert "lepika update" in exc.value.fix
    assert len(machine.slept) < 5
    inspected = [c for c in machine.ran if c[:2] == ["docker", "inspect"]]
    assert inspected and all(c[-1] == "c0ffee" for c in inspected)


def test_an_online_vllm_is_never_watched_for_restarts(isolated_home: Path) -> None:
    """Downloading tens of GB: a restart there is not the missing-copy failure."""
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    machine = _vllm_box([OSError("connection refused")] * 3 + [FakeResponse()])
    machine.stdout[_vllm_ps("-a", "-q", "vllm")] = "c0ffee\n"
    machine.stdout["docker inspect"] = ["running 0", "restarting 1"]
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert machine.slept.count(1) == 3
    assert config.load().vllm_cached_model == REPO


def test_an_offline_vllm_docker_cannot_describe_is_waited_for(isolated_home: Path) -> None:
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box([OSError("connection refused")] * 3 + [FakeResponse()])
    machine.stdout[_vllm_ps("-a", "-q", "vllm")] = "c0ffee\n"
    machine.codes["docker inspect"] = 1
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert machine.slept.count(1) == 3


def _vllm_timeline(machine: FakeSystem, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each compose call and vLLM probe in order, with the offline switch .env held then."""
    env_path = paths.stack_dir() / ".env"
    seen: list[str] = []

    def offline() -> str:
        return stack_env.read_env(env_path).get("LEPIKA_VLLM_OFFLINE", "")

    call = machine.call

    def recorded(cmd: Any, *, env: Any = None) -> int:
        tail = cmd[cmd.index("up") :] if "up" in cmd else cmd[-1:]
        seen.append(f"{' '.join(tail)} [{offline()}]")
        return call(cmd, env=env)

    urls = machine.urls

    def probed(request: Any) -> Any:
        if request.full_url == "http://127.0.0.1:8000/health":
            seen.append(f"wait [{offline()}]")
        return urls(request)

    monkeypatch.setattr(machine, "call", recorded)
    machine.urls = probed
    return seen


def test_a_first_vllm_start_ends_with_the_container_created_offline(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`restart: unless-stopped` would bring an online container back online at every
    boot; once the weights are in the volume it is recreated with the Hub off."""
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse())
    seen = _vllm_timeline(machine, monkeypatch)
    face = FakeUI()
    said: list[str] = []
    face.say = lambda text, **k: said.append(str(text))  # type: ignore[method-assign]
    ServerBackend(sys=machine, ui=face).start(LINUX_NVIDIA, cfg)
    assert seen == [
        "up -d --remove-orphans --pull never [0]",
        "wait [0]",
        "up -d --pull never vllm [1]",
        "wait [1]",
    ]
    assert said.count("Restarting vLLM offline, from the downloaded copy…") == 1
    assert config.load().vllm_cached_model == REPO


def test_an_offline_vllm_start_is_not_recreated(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse())
    seen = _vllm_timeline(machine, monkeypatch)
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert seen == ["up -d --remove-orphans --pull never [1]", "wait [1]"]


def test_update_ends_with_vllm_recreated_offline(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse())
    seen = _vllm_timeline(machine, monkeypatch)
    ServerBackend(sys=machine, ui=FakeUI()).update(LINUX_NVIDIA, cfg)
    assert seen == [
        "pull [0]",
        "up -d --remove-orphans --pull never [0]",
        "wait [0]",
        "up -d --pull never vllm [1]",
        "wait [1]",
    ]
    assert config.load().vllm_cached_model == REPO
    assert _start_vllm(_vllm_box(FakeResponse()), config.load()) == "1"


def test_a_vllm_that_fails_once_recreated_offline_says_to_run_update(
    isolated_home: Path,
) -> None:
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    # Answers the online wait, then never again.
    vllm = [FakeResponse(), OSError("connection refused")]
    with pytest.raises(FriendlyError) as exc:
        ServerBackend(sys=_vllm_box(vllm), ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    assert "offline" in exc.value.problem
    assert "lepika update" in exc.value.fix
    # The weights were there when it answered: the next start stays offline.
    assert config.load().vllm_cached_model == REPO


def test_a_first_vllm_start_inside_expose_keeps_the_recorded_flag(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`expose` saves the config it loaded once the start returns; the flag that start
    recorded is not undone by it."""
    config.save(config.Config(mode="server", model=REPO))
    monkeypatch.setattr(detect, "detect", lambda **k: LINUX_NVIDIA)
    monkeypatch.setattr(system, "REAL", _vllm_box(FakeResponse()))
    monkeypatch.setattr(server, "lan_ips", lambda **k: ["192.168.1.20"])
    result = runner.invoke(cli.app, ["expose"])
    assert result.exit_code == 0, result.output
    saved = config.load()
    assert saved.exposed is True
    assert saved.vllm_cached_model == REPO


def test_recording_the_cached_model_never_writes_a_default_config(isolated_home: Path) -> None:
    config.record_vllm_cached(REPO)
    assert not config.config_path().exists()


# A token-shaped value no test would hold by accident: found anywhere, it leaked.
TOKEN_CANARY = "hf_CANARY0000000000000000000000"
MODEL_API = f"https://huggingface.co/api/models/{REPO}"


def _hub_answer(payload: dict[str, Any]) -> FakeResponse:
    return FakeResponse(json.dumps(payload).encode())


def _refused(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(MODEL_API, code, "refused", Message(), None)


def _vllm_hub(model_api: Any) -> FakeSystem:
    """`_vllm_box`, with the Hub's model API answering `model_api` for REPO."""
    return FakeSystem(
        stdout={"docker info": '{"nvidia": {}}'},
        which=DOCKER,
        urls=routes(
            {
                **PORT_FREE,
                "http://127.0.0.1:8000/health": FakeResponse(),
                "http://127.0.0.1:3000/health": FakeResponse(),
                MODEL_API: model_api,
            }
        ),
    )


def _env_at_first_up(machine: FakeSystem, cfg: config.Config) -> dict[str, str]:
    """One Server-mode start of `cfg`; the .env its first `compose up` read."""
    read: list[dict[str, str]] = []
    call = machine.call

    def recorded(cmd: Any, *, env: Any = None) -> int:
        if not read:
            read.append(stack_env.read_env(paths.stack_dir() / ".env"))
        return call(cmd, env=env)

    machine.call = recorded  # type: ignore[method-assign]
    ServerBackend(sys=machine, ui=FakeUI()).start(LINUX_NVIDIA, cfg)
    return read[0]


def _save_token() -> None:
    stack_env.write_env(paths.stack_dir() / ".env", {"LEPIKA_HF_TOKEN": TOKEN_CANARY})


@pytest.mark.parametrize(
    ("hub", "needed"),
    [
        (_hub_answer({"gated": False, "private": False}), False),
        (_hub_answer({"gated": "manual", "private": False}), True),
        (_hub_answer({"gated": False, "private": True}), True),
        (_refused(401), True),
        (_refused(403), True),
        (_refused(404), True),  # the Hub's answer for a private repo it won't reveal
        (_refused(429), False),
        (OSError("offline"), False),
    ],
    ids=["public", "gated", "private", "401", "403", "404", "429", "offline"],
)
def test_vllm_gets_token_only_when_needed(isolated_home: Path, hub: Any, needed: bool) -> None:
    _save_token()
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    machine = _vllm_hub(hub)
    env = _env_at_first_up(machine, cfg)
    given = env["LEPIKA_VLLM_HF_TOKEN"] == TOKEN_CANARY
    assert given is needed
    blank = env["LEPIKA_VLLM_HF_TOKEN"] == ""
    assert blank is not needed
    # The user's own copy of the token stays where they put it.
    kept = env["LEPIKA_HF_TOKEN"] == TOKEN_CANARY
    assert kept, "the saved token was removed from .env"
    # The Hub was asked once, anonymously.
    probes = [r for r in machine.requested if r.full_url == MODEL_API]
    assert len(probes) == 1
    sent = any(
        r.unredirected_hdrs.get("Authorization") or r.headers.get("Authorization") for r in probes
    )
    assert not sent, "the probe carried the token"
    # The container recreated offline is given no token: it contacts nobody.
    after = stack_env.read_env(paths.stack_dir() / ".env")
    assert after["LEPIKA_VLLM_OFFLINE"] == "1"
    withdrawn = after["LEPIKA_VLLM_HF_TOKEN"] == ""
    assert withdrawn, "vLLM recreated offline still holds the token"


def test_vllm_without_a_token_asks_the_hub_nothing(isolated_home: Path) -> None:
    """No token to give: nothing to decide, so no question is asked of the Hub."""
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    machine = _vllm_box(FakeResponse())  # answers no Hub URL: one asked would fail the test
    env = _env_at_first_up(machine, cfg)
    blank = env["LEPIKA_VLLM_HF_TOKEN"] == ""
    assert blank, "vLLM was given a token nobody saved"


def test_an_offline_vllm_start_gets_no_token_and_asks_the_hub_nothing(
    isolated_home: Path,
) -> None:
    _save_token()
    cfg = config.Config(mode="server", model=REPO, vllm_cached_model=REPO)
    config.save(cfg)
    env = _env_at_first_up(_vllm_box(FakeResponse()), cfg)
    assert env["LEPIKA_VLLM_OFFLINE"] == "1"
    blank = env["LEPIKA_VLLM_HF_TOKEN"] == ""
    assert blank, "an offline vLLM was given the token"


def test_the_token_vllm_gets_follows_the_model(isolated_home: Path) -> None:
    """The .env is rewritten at every start, so a repo that no longer needs the token
    takes it away from vLLM."""
    _save_token()
    cfg = config.Config(mode="server", model=REPO)
    config.save(cfg)
    first = _env_at_first_up(_vllm_hub(_hub_answer({"gated": "auto"})), cfg)
    given = first["LEPIKA_VLLM_HF_TOKEN"] == TOKEN_CANARY
    assert given, "the gated repo's vLLM was not given the token"
    # `lepika update` starts it online again, and the repo has gone public since.
    machine = _vllm_hub(_hub_answer({"gated": False}))
    ServerBackend(sys=machine, ui=FakeUI()).update(LINUX_NVIDIA, config.load())
    assert any(r.full_url == MODEL_API for r in machine.requested)
    blank = stack_env.read_env(paths.stack_dir() / ".env")["LEPIKA_VLLM_HF_TOKEN"] == ""
    assert blank, "vLLM kept the token for a repo that no longer needs it"


def test_env_values_hands_vllm_the_token_only_when_needed() -> None:
    existing = {"LEPIKA_HF_TOKEN": TOKEN_CANARY}
    for needs, model, cached, expected in [
        (True, REPO, "", TOKEN_CANARY),
        (False, REPO, "", ""),
        (True, REPO, REPO, ""),  # offline: vLLM contacts nobody
        (True, "qwen3:8b", "", ""),  # an Ollama stack runs no vLLM
    ]:
        cfg = config.Config(mode="server", model=model, vllm_cached_model=cached)
        values = server.env_values(cfg, existing=existing, environ={}, needs_token=needs)
        right = values["LEPIKA_VLLM_HF_TOKEN"] == expected
        assert right, f"needs={needs} model={model} cached={cached!r}"
        kept = values["LEPIKA_HF_TOKEN"] == TOKEN_CANARY
        assert kept, "the saved token was not preserved"


def test_compose_hands_vllm_only_the_token_it_needs() -> None:
    text = (Path(server.__file__).parent / "stack" / "compose.yml").read_text(encoding="utf-8")
    vllm_block = text.split("\n  vllm:")[1].split("\n  caddy:")[0]
    assert "      HF_TOKEN: ${LEPIKA_VLLM_HF_TOKEN}\n" in vllm_block
    assert "${LEPIKA_HF_TOKEN}" not in text


def test_whether_vllm_needs_the_token_is_never_saved(isolated_home: Path) -> None:
    """Asked of the Hub at every start that needs the answer, so nothing keeps it."""
    assert "vllm_needs_token" not in {f.name for f in dataclasses.fields(config.Config)}


def test_a_config_that_saved_whether_vllm_needs_the_token_still_loads(
    isolated_home: Path,
) -> None:
    """Written by a development build of LePika: read as if it were not there, and
    gone from the file once it is next saved."""
    config.config_path().write_text(
        f'mode = "server"\nmodel = "{REPO}"\nvllm_needs_token = true\n', encoding="utf-8"
    )
    loaded = config.load()
    assert loaded == config.Config(mode="server", model=REPO)
    config.save(loaded)
    assert "vllm_needs_token" not in config.config_path().read_text(encoding="utf-8")
