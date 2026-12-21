"""lepika doctor: every red ✗ comes with a one-line fix."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lepika import (
    config,
    engine,
    health,
    hosted,
    link,
    mlx,
    ollama,
    ollama_cloud,
    server,
    serving,
)
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.system import System

# Advisory, not a hard failure: `cli.doctor` matches on this name, not a literal.
RAM_CHECK = "RAM"


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    hint: str = ""


def _finding(probe: Callable[[], bool]) -> bool:
    """Run a probe and turn its refusal into a ✗ row rather than an abort.

    `run_logged` raises on a timeout or a missing binary; from a diagnosis both are
    findings — a Docker daemon mid-start accepts the socket and then says nothing,
    and every probe here is bounded so that it says so instead of hanging.
    """
    try:
        return probe()
    except FriendlyError:
        return False


def _answers(cmd: list[str], *, sys: System) -> bool:
    """Does `cmd` exit 0 — and does it answer at all?"""
    return _finding(lambda: bool(sys.run(cmd, check=False, timeout=20, log=False).returncode == 0))


def _cloud_fix(answer: str, cfg: config.Config, *, sys: System) -> str:
    """The fix for a cloud row that isn't green, naming the server.json this Ollama reads."""
    if answer == "on":
        # Asked only for a row that needs it: it may ask systemd about ollama.service.
        path, _needs_root = ollama_cloud.server_json_path(sys=sys)
        if str(path) in cfg.ollama_cloud_declined:
            # `lepika` won't ask again, so running it would change nothing.
            return (
                "You said no when LePika asked. To be asked again, remove its path from "
                f"ollama_cloud_declined in {ollama_cloud.shown(config.config_path())} and "
                'run `lepika`; or add {"disable_ollama_cloud": true} to '
                f"{ollama_cloud.shown(path)} and restart Ollama"
            )
        return (
            'Run `lepika` to turn them off, or add {"disable_ollama_cloud": true} to '
            f"{ollama_cloud.shown(path)} and restart Ollama"
        )
    if answer == "refused":
        # A 401/403: something guarding the port wants a key, which says nothing of age.
        path, _needs_root = ollama_cloud.server_json_path(sys=sys)
        return (
            "Couldn't ask Ollama whether its cloud calls are off. To make sure, add "
            f'{{"disable_ollama_cloud": true}} to {ollama_cloud.shown(path)} and restart Ollama'
        )
    if answer == "unknown":
        # Typically a 404: the engine predates `/api/status`.
        return "Your Ollama is too old to report it — `lepika update`"
    return ""


def _ollama_privacy(
    info: Machine, cfg: config.Config, engine_ok: bool, *, sys: System
) -> list[CheckResult]:
    """Does this machine's Ollama keep to itself? Its cloud calls, and the desktop app.

    The cloud row needs an engine to ask; when none answers, "Engine responding" is
    already the finding. The desktop app checks for updates with or without one.
    """
    rows: list[CheckResult] = []
    if engine_ok:
        answer = engine.cloud_answer(cfg.engine_url, cfg.engine_key, sys=sys)
        rows.append(
            CheckResult("Ollama cloud calls off", answer == "off", _cloud_fix(answer, cfg, sys=sys))
        )
    if _finding(lambda: ollama.desktop_app_running(info.os, sys=sys)):
        rows.append(
            CheckResult(
                "Ollama desktop app not running",
                False,
                "It checks ollama.com for updates every hour; quit it and turn off "
                "'Open at login' to stop that — LePika runs its own engine",
            )
        )
    return rows


def _engine_fix(cfg: config.Config) -> str:
    """The fix for an engine that does not answer, by whose engine it is."""
    match serving.engine_kind(cfg):
        case "managed":
            return "Run `lepika up` to start it; logs: `lepika logs`"
        case "hosted":
            there = link.on_box(cfg.engine_host, "lepika doctor")
            return f"Run `lepika up` to reopen the link; if it stays down, {there}"
        case "remote":
            # A rotated key and a dead box look identical from here, so name both.
            return (
                f"{cfg.engine_url} is not answering — check that machine, or the key "
                f"changed: `lepika connect {cfg.engine_url}` asks for it — or "
                "`lepika connect --local`"
            )


def run_checks(info: Machine, *, sys: System) -> list[CheckResult]:
    cfg = config.load()
    checks: list[CheckResult] = []
    if cfg.mode == "server":
        # Server mode installs nothing natively, so uv and a local Ollama are
        # irrelevant; Docker is the whole prerequisite. `and` short-circuits, so a
        # machine with no docker binary is never probed with one.
        docker_ok = bool(sys.which("docker") is not None and _answers(["docker", "info"], sys=sys))
        checks += [
            CheckResult(
                "Docker running",
                docker_ok,
                "Install/start Docker: https://docs.docker.com/get-docker/ — "
                "or `lepika --mode express`",
            ),
            CheckResult(
                "docker compose available",
                bool(docker_ok and _answers(["docker", "compose", "version"], sys=sys)),
                "Docker Compose v2 ships with Docker Desktop; on Linux: docker-compose-plugin",
            ),
        ]
        # Gated on docker_ok: probing the GPU through a Docker that is not there
        # would raise instead of reporting, and Docker is the one root cause anyway.
        if docker_ok and info.gpu == "nvidia" and info.os == "linux":
            checks.append(
                CheckResult(
                    "NVIDIA GPU visible to Docker",
                    _finding(lambda: server.nvidia_in_docker(info, sys=sys)),
                    "Install the NVIDIA Container Toolkit: https://docs.nvidia.com/"
                    "datacenter/cloud-native/container-toolkit/install-guide.html",
                )
            )
    else:
        checks.append(
            CheckResult(
                "uv installed",
                sys.which("uv") is not None,
                "Install uv: https://docs.astral.sh/uv/getting-started/installation/",
            )
        )
        if cfg.engine_managed:
            # Only asked when the engine is ours to install: a remote one is not.
            checks.append(
                CheckResult(
                    "Ollama installed",
                    mlx.ollama_path(sys=sys) is not None,
                    "Run `lepika` to install it, or see https://ollama.com/download",
                )
            )
        elif cfg.engine_host:
            checks += [
                CheckResult(
                    "SSH installed",
                    sys.which("ssh") is not None,
                    "Install the OpenSSH client, then run `lepika up`",
                ),
                CheckResult(
                    f"Link to {cfg.engine_host} open",
                    hosted.link_open(cfg.engine_host, sys=sys),
                    "Run `lepika up`",
                ),
            ]
    vllm = serving.vllm_active(cfg)
    engine_ok = (
        health.vllm_up(server.VLLM_URL, sys=sys)
        if vllm
        else health.api_up(cfg.engine_url, key=cfg.engine_key, sys=sys)
    )
    checks.append(
        CheckResult(
            "Engine (vLLM) responding" if vllm else "Engine responding",
            engine_ok,
            _engine_fix(cfg),
        )
    )
    if cfg.mode == "express" and cfg.engine_managed:
        # This machine's Ollama only: a `lepika connect` engine is the user's other
        # box, and Server mode's engine is a container LePika configures itself.
        checks += _ollama_privacy(info, cfg, engine_ok, sys=sys)
    checks += [
        CheckResult(
            "OpenWebUI responding",
            health.webui_up(cfg.webui_port, sys=sys),
            "Run `lepika up`; if it fails, `lepika logs` shows openwebui.log; "
            f"if the port is busy, change webui_port in {config.config_path()}",
        ),
        CheckResult(
            RAM_CHECK,
            info.ram_gb >= 8.0,
            f"{info.ram_gb:.0f} GB detected — 8 GB+ recommended; stick to small "
            "models like qwen3:0.6b or llama3.2:3b",
        ),
    ]
    return checks
