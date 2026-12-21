"""The native OpenWebUI: install, secret, start, find, stop, restart."""

from __future__ import annotations

import json
import re
import secrets
from itertools import pairwise
from pathlib import Path
from typing import Literal

from lepika import fsio, health, log, offline_models, pids, ports, privacy
from lepika.config import Config, config_path
from lepika.errors import CommandNotFound, FriendlyError
from lepika.paths import lepika_home, logs_dir, openwebui_data_dir
from lepika.system import System

# The interpreter OpenWebUI is installed on AND run on — both, or `uv tool run`
# builds an ephemeral environment on the system Python instead of reusing the
# installed one. On a box whose default is newer than OpenWebUI's dependencies
# (pyarrow has no 3.14 wheel) that means a source build that never finishes.
OPENWEBUI_PYTHON = "3.11"


_OPENWEBUI_VERSION = re.compile(r"^open-webui v(\S+)", re.MULTILINE)


def install_openwebui(*, sys: System) -> None:
    # `uv tool install` is idempotent: with open-webui already installed it is a
    # no-op that does NOT upgrade — upgrading is `lepika update`'s job.
    sys.run(["uv", "tool", "install", "--python", OPENWEBUI_PYTHON, "open-webui"])


def _webui_secret(data_dir: Path) -> str:
    """Read — or create, once — the secret OpenWebUI signs its sessions with.

    Unset, OpenWebUI writes a `.webui_secret_key` into whatever directory `lepika
    up` happened to run from, under the ambient umask. Stable, because a fresh
    secret on every start would sign every user out on `lepika update`.
    """
    path = data_dir / "secret_key"
    try:
        existing = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        # Missing, unreadable, or not text at all: a corrupted secret is worth
        # exactly one re-signed session, never a traceback (rule 2).
        existing = ""
    if existing:
        return existing
    secret = secrets.token_urlsafe(32)
    fsio.write_private(path, secret + "\n")
    return secret


def cache_dirs(data_dir: Path) -> dict[str, Path]:
    """Where OpenWebUI keeps the models and caches it would otherwise put in the
    user's ~/.cache: under its data dir, laid out as the Docker image lays them under
    /app/backend/data/cache, so both modes find their models in the same place."""
    cache = data_dir / "cache"
    return {
        "SENTENCE_TRANSFORMERS_HOME": cache / "embedding" / "models",
        "HF_HOME": cache / "huggingface",
        "WHISPER_MODEL_DIR": cache / "whisper" / "models",
        "TIKTOKEN_CACHE_DIR": cache / "tiktoken",
    }


def start_openwebui(port: int, engine_url: str, engine_key: str = "", *, sys: System) -> int:
    # Chats, users, and uploads default to a directory inside the uv tool venv:
    # shared by every LEPIKA_HOME, outside ~/.lepika, and rewritten by the
    # `uv tool upgrade` behind `lepika update`.
    data_dir = openwebui_data_dir()
    env = privacy.base_env("openwebui", sys.environ)
    env |= {name: str(path) for name, path in cache_dirs(data_dir).items()}
    env["OLLAMA_BASE_URL"] = engine_url
    # The list form wins over the single URL upstream, so it names our one engine too.
    env["OLLAMA_BASE_URLS"] = engine_url
    # LePika owns the wiring: OpenWebUI otherwise persists whatever its admin panel
    # saved on first run and ignores the env from then on, so `lepika connect` would
    # move the engine everywhere except in the UI.
    env["ENABLE_PERSISTENT_CONFIG"] = "false"
    # OpenWebUI keys its engines by index; ours is the only one. With no key, an empty
    # config is sent explicitly so nothing upstream fills one in.
    configs = {"0": {"key": engine_key}} if engine_key else {}
    env["OLLAMA_API_CONFIGS"] = json.dumps(configs)
    env["DATA_DIR"] = str(data_dir)
    # Never logged, never in argv.
    env["WEBUI_SECRET_KEY"] = _webui_secret(data_dir)
    # `uv tool run` otherwise asks the package index about open-webui on every start;
    # `ensure_openwebui` has installed it by now, and upgrading is `lepika update`'s job.
    env["UV_OFFLINE"] = "1"
    try:
        pid = sys.spawn(
            [
                "uv",
                "tool",
                "run",
                # Same interpreter as the install, so this reuses that
                # environment instead of building an ephemeral one.
                "--python",
                OPENWEBUI_PYTHON,
                "--from",
                "open-webui",
                "open-webui",
                "serve",
                # OpenWebUI binds 0.0.0.0 by default; nothing of ours reaches the
                # network until `lepika expose` (Server mode) says so.
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=env,
            log=logs_dir() / "openwebui.log",
        )
    except CommandNotFound as exc:
        raise FriendlyError(
            "uv is required to run OpenWebUI but was not found.",
            "Install uv: https://docs.astral.sh/uv/getting-started/installation/",
        ) from exc
    pids.record("openwebui", pid)
    # What it was started with: `lepika down` may never run between upgrades, and a
    # healthy UI is otherwise left alone, so the next `up` can only tell a UI started
    # under older privacy settings from this record.
    _privacy_record().write_text(privacy.fingerprint("openwebui"))
    # And the engine it talks to, for a config edited by hand. Private: a URL can hold
    # a password.
    fsio.write_private(_engine_record(), engine_url)
    return pid


def _privacy_record() -> Path:
    return lepika_home() / "openwebui.privacy"


def _engine_record() -> Path:
    return lepika_home() / "openwebui.engine"


def _launched_with(record: Path) -> str | None:
    return record.read_text(encoding="utf-8").strip() if record.exists() else None


def _stale_and_ours(
    engine_url: str, os_name: str, *, sys: System
) -> Literal["privacy", "engine"] | None:
    """What has changed since LePika started the running UI: its privacy settings, or the
    engine it is to use. None when nothing has, or when the UI is not one of ours.

    The records are read first, so a current UI costs no process-table read. A missing
    record is a UI from before LePika kept one: started without these settings at all,
    or on an engine nobody can name.
    """
    changed: Literal["privacy", "engine"]
    if _launched_with(_privacy_record()) != privacy.fingerprint("openwebui"):
        changed = "privacy"
    elif _launched_with(_engine_record()) != engine_url:
        changed = "engine"
    else:
        return None
    pid = pids.recorded("openwebui")
    # A UI nothing recorded, or a pid that is no OpenWebUI, was never ours to restart.
    if pid is None or not _is_webui_process(pid, os_name, sys=sys):
        return None
    return changed


def _is_webui_process(pid: int, os_name: str, *, sys: System) -> bool:
    """Is this pid an OpenWebUI of ours that has merely stopped answering?

    The port probe alone cannot tell a wedged UI from a recycled pid, and the two
    want opposite things: one has to be signalled, the other must never be. The
    command line separates them — `start_openwebui` launches `open-webui serve`, so
    the name is in the argv whatever uv resolved it to. Windows has no equivalent
    (`tasklist` lists images, not argv), so there the port stays the only evidence.
    """
    if os_name == "windows":
        return False
    # log=False: a pure read, and a pid that is simply gone is not a failure.
    listed = sys.run(["ps", "-o", "args=", "-p", str(pid)], check=False, log=False)
    return "open-webui" in str(listed.stdout)


def _find_openwebui(port: int, os_name: str, *, sys: System) -> list[int]:
    """Every pid whose command line says it is an OpenWebUI of ours serving `port`.

    The counterpart to `_is_webui_process`, for when there is no recorded pid to
    check at all. `ensure_openwebui` returns early on a port that already answers,
    so a `lepika up` which adopted a UI that was already running writes no pid file
    — and `lepika down`, with only that file to go on, reported "Nothing was
    running" while `lepika status` went on showing the UI up. `start_openwebui`'s
    argv names `open-webui serve` and the port, so a process carrying both is a UI
    of ours whichever run started it: the same evidence rule 7 already trusts for a
    hung pid, read the other way round. Windows has no argv to read (`tasklist`
    lists images), so there the pid file stays the only handle.
    """
    if os_name == "windows":
        return []
    # log=False: a pure read, and a machine that runs no OpenWebUI is not a failure.
    listed = sys.run(["ps", "-eo", "pid=,args="], check=False, log=False)
    found: list[int] = []
    for line in str(listed.stdout).splitlines():
        pid_text, _, args = line.strip().partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            # A header line, or a row `ps` wrapped: neither names a pid to signal.
            continue
        words = args.split()
        if "serve" not in words or not any("open-webui" in word for word in words):
            continue
        # `--port` and its value are separate words, so the port is matched whole:
        # a substring test would read `--port 30000` as our `--port 3000`.
        if ("--port", str(port)) not in pairwise(words):
            continue
        found.append(pid)
    return found


def _stop_recorded_openwebui(os_name: str, port: int | None, *, sys: System) -> bool:
    """Stop the OpenWebUI named by the pid file, if that pid is vouched for."""
    pid = pids.recorded("openwebui")
    if pid is None:
        # Nothing recorded, or a garbage or non-positive record: nothing to stop,
        # just clear the stale file.
        pids.forget("openwebui")
        return False
    if (
        port is not None
        and not health.webui_up(port, sys=sys)
        and not _is_webui_process(pid, os_name, sys=sys)
    ):
        # Nothing answers on our port and no process by that pid names an
        # open-webui, so the recorded pid is not our UI — after a reboot the OS
        # will have handed that number to an unrelated process. A stale pid file
        # is never a licence to signal it (rule 7).
        pids.forget("openwebui")
        return False
    # The answer is not used: stopped, already gone, or recycled into a process we
    # don't own, the file is stale either way, so drop it.
    pids.terminate(pid, os_name, sys=sys)
    pids.forget("openwebui")
    return True


def stop_openwebui(os_name: str, port: int | None = None, *, sys: System) -> bool:
    """Stop our OpenWebUI, by pid file first and by command line second.

    The pid file is the cheap answer and stays the preferred one — it costs no
    subprocess, and a healthy port confirms it outright. But it is written only by
    the run that actually started the server, so it is missing exactly when a
    `lepika up` found the UI already answering and left it alone. Falling back to
    the process list is what keeps `lepika down` honest across those runs: without
    it, a UI nothing recorded can never be stopped again, and every `down` says
    "Nothing was running" while the port keeps serving.
    """
    if _stop_recorded_openwebui(os_name, port, sys=sys):
        return True
    if port is None:
        # No port, no command line to match: the pid file was the only handle there is.
        return False
    stopped = False
    for pid in _find_openwebui(port, os_name, sys=sys):
        # False: listed a moment ago, but gone — or another user's — by the time we
        # signalled it. Neither is a process this run managed to stop.
        if pids.terminate(pid, os_name, sys=sys):
            stopped = True
    return stopped


def ensure_openwebui(
    cfg: Config, *, os_name: str, sys: System
) -> Literal["privacy", "engine"] | None:
    """Have OpenWebUI answering on `cfg.webui_port`.

    When a running UI of ours was restarted, what had changed (its privacy settings or
    its engine), so the caller can say why the UI went away for a moment.
    """
    # Probe first: an already-healthy OpenWebUI must cost nothing — no resolver
    # round-trip, and `lepika` keeps working offline.
    if health.webui_up(cfg.webui_port, sys=sys):
        changed = _stale_and_ours(cfg.engine_url, os_name, sys=sys)
        if changed is None:
            return None
        log.get_logger().info("webui.restart", reason=changed)
        restart_openwebui(cfg, os_name, sys=sys)
        return changed
    # The port is not answering /health, but something else may still own it.
    # Caught here it is one clear sentence; caught later it is a 180s wait that
    # ends in "OpenWebUI did not become ready".
    if not ports.port_free(cfg.webui_port, sys=sys):
        raise FriendlyError(
            f"Port {cfg.webui_port} is in use by another application.",
            f"Change webui_port in {config_path()} and run `lepika up` again.",
        )
    # Installed already, a start asks the package index nothing: even a no-op
    # `uv tool install` may resolve online, and upgrading is `lepika update`'s job.
    installing = openwebui_version(sys=sys) is None
    if installing:
        install_openwebui(sys=sys)
    data_dir = openwebui_data_dir()
    # Local and cheap: the embedding model an earlier OpenWebUI downloaded into the
    # default cache is copied over, not downloaded again.
    offline_models.seed_from_default_cache(data_dir, sys.environ)
    if installing:
        _fetch_offline_models(data_dir, sys=sys)
    start_openwebui(cfg.webui_port, cfg.engine_url, engine_key=cfg.engine_key, sys=sys)
    health.wait_for(lambda: health.webui_up(cfg.webui_port, sys=sys), 180, "OpenWebUI", sys=sys)
    return None


def _fetch_offline_models(data_dir: Path, *, sys: System) -> None:
    """The first install is online anyway: fetch the models offline mode needs now.

    Chat works without them, so a failed download does not stop the start; the warning
    `lepika up` prints names `lepika update` as the way to get them.
    """
    try:
        offline_models.fetch(data_dir, sys=sys)
    except FriendlyError:
        log.get_logger().warning("webui.offline_models", result="failed")


def wait_until_down(port: int, attempts: int = 30, *, sys: System) -> None:
    """Block until nothing answers on `port`.

    A SIGTERMed OpenWebUI keeps serving /health for a moment while it shuts down.
    Probing straight after the signal sees that corpse, calls it healthy, and skips
    the restart entirely — so the wait is what makes a restart a restart.

    Counted in probes, not seconds: each pass also pays `webui_up`'s own connection
    timeout, so a run of 30 is up to about a minute of wall time rather than 30s.
    """
    if health.wait_until(lambda: not health.webui_up(port, sys=sys), attempts, sys=sys):
        return
    raise FriendlyError(
        f"OpenWebUI on port {port} is still answering after {attempts} shutdown checks.",
        # `lepika connect` restarts the UI too, so the hint names no single caller.
        f"Stop whatever is listening on port {port}, then try again.",
    )


def restart_openwebui(cfg: Config, os_name: str, *, sys: System) -> None:
    """Stop OpenWebUI, wait for it to really be gone, then start it again."""
    stop_openwebui(os_name, port=cfg.webui_port, sys=sys)
    wait_until_down(cfg.webui_port, sys=sys)
    # The old UI is gone, so this starts a new one rather than restarting again.
    ensure_openwebui(cfg, os_name=os_name, sys=sys)


def openwebui_version(*, sys: System) -> str | None:
    """The installed OpenWebUI, as `uv tool list` names it."""
    try:
        result = sys.run(["uv", "tool", "list"], check=False, log=False)
    except FriendlyError:
        return None
    found = _OPENWEBUI_VERSION.search(str(result.stdout or ""))
    return found.group(1) if found else None
