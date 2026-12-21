"""Server mode: the docker compose stack. LePika owns the files; you own .env."""

from __future__ import annotations

import dataclasses
import importlib.resources
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from lepika import config, health, hf, hosted, log, offline_models, serving, stack_env
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.paths import logs_dir, stack_dir
from lepika.system import System
from lepika.ui import UI
from lepika.updates import UpdateStep

STACK_FILES = ("compose.yml", "compose.nvidia.yml", "Caddyfile")
VLLM_URL = "http://127.0.0.1:8000"
# Where compose.yml publishes the engine container on this machine. Not
# `config.DEFAULT_ENGINE_URL`: that is where a managed engine is reached, and
# `engine_url` is the user's to edit; this port is the stack's own.
HOST_ENGINE_URL = "http://127.0.0.1:11434"
_TOOLKIT_URL = (
    "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
)
# The weights are tens of GB and vLLM compiles a graph before it answers: minutes,
# sometimes tens of them, on a first start.
_VLLM_READY_SECONDS = 1800
# The volume vLLM downloads into: compose names a project's volumes `<project>_<name>`,
# and compose.yml names the project `lepika` and the volume `hf-cache`.
_VLLM_VOLUME = "lepika_hf-cache"
# Container states Docker reports for a process that is not running and won't by itself.
_STOPPED = frozenset({"exited", "dead", "restarting"})

# Written only when absent: these are yours to pin or fill in.
PRESERVED_DEFAULTS = {
    "LEPIKA_OPENWEBUI_IMAGE": "ghcr.io/open-webui/open-webui:main",
    "LEPIKA_OLLAMA_IMAGE": "ollama/ollama:latest",
    "LEPIKA_VLLM_IMAGE": "vllm/vllm-openai:latest",
    "LEPIKA_CADDY_IMAGE": "caddy:2",
    # B105: an empty placeholder, not a credential — the real token comes from
    # the shell or from .env.
    "LEPIKA_HF_TOKEN": "",  # nosec B105
    "LEPIKA_API_KEY": "",
}
# profile -> the service to stop when that profile is no longer active.
INACTIVE = {"engine": "ollama", "vllm": "vllm", "expose": "caddy"}
# B104: host names compared against an engine URL, never an address we bind.
_LOOPBACK = {"127.0.0.1", "localhost", "0.0.0.0"}  # nosec B104
# Printed in place of an address when the machine has no route out at all.
NO_ROUTE = "<this machine's IP>"


def install_stack() -> Path:
    """Copy the bundled compose files into ~/.lepika/stack, overwriting: LePika owns them."""
    target = stack_dir()
    bundle = importlib.resources.files("lepika").joinpath("stack")
    for name in STACK_FILES:
        text = bundle.joinpath(name).read_text(encoding="utf-8")
        (target / name).write_text(text, encoding="utf-8")
    # The new compose.yml reads only LEPIKA_ names: an .env from an older LePika moves
    # to them here, before any compose call (`down`, `update`) rather than at `up`.
    stack_env.migrate(target / stack_env.ENV_FILE)
    return target


def lan_ip(*, sys: System) -> str:
    """The address other machines reach us on: the one the default route leaves from."""
    route = sys.route_address()
    if route is None:
        # No route at all (offline, or a locked-down host): say so in the connect
        # line rather than printing something that looks like an address.
        return NO_ROUTE
    return route


def lan_ips(*, sys: System) -> list[str]:
    """Every address other machines could reach us on, the default route's pick first.

    One address is the usual answer, but a box on Wi-Fi and Ethernet (or behind a
    VPN, or with a Docker bridge) answers on several, and the route pick is only
    the one the kernel would use outbound — not necessarily the one the laptop in
    the next room can reach.
    """
    found: list[str] = []
    route = lan_ip(sys=sys)
    if route != NO_ROUTE:
        found.append(route)
    # An unresolvable hostname is normal on a laptop; the route pick still stands.
    for ip in sys.host_addresses():
        # Loopback and link-local are addresses nobody on the network dials.
        if ip.startswith(("127.", "169.254.")) or ip in found:
            continue
        found.append(ip)
    return found


def container_engine_url(url: str) -> str:
    """A loopback engine URL means the host, which is `host.docker.internal` in a container."""
    parts = urlsplit(url)
    if parts.hostname in _LOOPBACK:
        port = f":{parts.port}" if parts.port else ""
        return urlunsplit((parts.scheme, f"host.docker.internal{port}", parts.path, "", ""))
    return url


def _upstream(url: str) -> str:
    """`LEPIKA_UPSTREAM` for Caddy's `reverse_proxy`: `host[:port]`, no path.

    A bare `host:port` makes Caddy speak plain HTTP to the upstream, so an engine
    behind TLS keeps its `https://` — that scheme is the only way to ask for it.
    """
    parts = urlsplit(url)
    host = parts.hostname or ""
    authority = f"{host}:{parts.port}" if parts.port else host
    return f"https://{authority}" if parts.scheme == "https" else authority


def env_values(
    cfg: Config,
    existing: dict[str, str],
    environ: Mapping[str, str],
    needs_token: bool = False,
) -> dict[str, str]:
    """Every key compose.yml interpolates — managed ones from config, the rest preserved.

    `needs_token`: the repo vLLM is about to download refused an anonymous request
    (`hf.needs_token`), so vLLM is handed the token for that download.
    """
    values = {k: existing.get(k, v) for k, v in PRESERVED_DEFAULTS.items()}
    # A token in the shell is the freshest one the user has; it wins over the file. Read
    # as every token is (`hf.token_for`): stripped, and none at all if it can't be one.
    values["LEPIKA_HF_TOKEN"] = hf._usable(environ.get("HF_TOKEN", "")) or values["LEPIKA_HF_TOKEN"]
    engine_url = (
        "http://ollama:11434" if cfg.engine_managed else container_engine_url(cfg.engine_url)
    )
    # Caddy proxies to whatever the engine actually is: with a remote engine the
    # `engine` profile is inactive, so `ollama:11434` would be a 502 on every request.
    upstream = "ollama:11434" if cfg.engine_managed else _upstream(engine_url)
    api_configs = json.dumps({"0": {"key": cfg.engine_key}}) if cfg.engine_key else "{}"
    # What Caddy sends the engine in place of the caller's header, which holds LePika's
    # own key. Without an engine key it sets a header nobody reads: the Caddyfile line
    # is always there, and an empty `Bearer ` would be a credential of a sort.
    upstream_auth = (
        ("Authorization", f"Bearer {cfg.engine_key}") if cfg.engine_key else stack_env.UNUSED_AUTH
    )
    # `LEPIKA_HF_TOKEN` is the user's copy, kept above; this is the one compose hands
    # vLLM, and only while it downloads a repo that refused an anonymous request.
    # Offline, vLLM asks the Hub nothing, so it has no use for it.
    downloading = serving.vllm_active(cfg) and cfg.vllm_cached_model != cfg.model
    vllm_token = values["LEPIKA_HF_TOKEN"] if downloading and needs_token else ""
    values |= {
        "COMPOSE_PROJECT_NAME": "lepika",
        "LEPIKA_WEBUI_PORT": str(cfg.webui_port),
        # B104: reaching the network is exactly what `lepika expose` is for.
        "LEPIKA_WEBUI_BIND": "0.0.0.0" if cfg.exposed else "127.0.0.1",  # nosec B104
        "LEPIKA_OLLAMA_BASE_URL": engine_url,
        "LEPIKA_OLLAMA_API_CONFIGS": api_configs,
        # The engine container's default context; compose recreates it on a change. One
        # in the shell wins, as it does for the Ollama Express starts (`ollama_env`).
        "LEPIKA_OLLAMA_CONTEXT_LENGTH": environ.get(
            "OLLAMA_CONTEXT_LENGTH", str(cfg.context_length)
        ),
        "LEPIKA_ENABLE_OPENAI_API": "false",
        "LEPIKA_OPENAI_API_BASE_URL": "",
        "LEPIKA_OPENAI_API_KEY": "",
        "LEPIKA_VLLM_MODEL": "",
        "LEPIKA_VLLM_OFFLINE": "0",
        "LEPIKA_VLLM_HF_TOKEN": vllm_token,
        "LEPIKA_API_PORT": str(cfg.api_port),
        "LEPIKA_UPSTREAM": upstream,
        "LEPIKA_UPSTREAM_AUTH_HEADER": upstream_auth[0],
        "LEPIKA_UPSTREAM_AUTH": upstream_auth[1],
    }
    if serving.vllm_active(cfg):
        # The engine URL is left pointing at the stopped ollama service on purpose:
        # OpenWebUI then lists no Ollama models, so the only model offered is vLLM's.
        values |= {
            "LEPIKA_VLLM_MODEL": cfg.model,
            # Offline only once this model's weights are known to be in the volume: a
            # model vLLM has not served yet is the user asking for its download.
            "LEPIKA_VLLM_OFFLINE": "0" if downloading else "1",
            "LEPIKA_ENABLE_OPENAI_API": "true",
            "LEPIKA_OPENAI_API_BASE_URL": "http://vllm:8000/v1",
            "LEPIKA_OPENAI_API_KEY": "none",  # OpenWebUI insists on a value; vLLM ignores it
            "LEPIKA_UPSTREAM": "vllm:8000",
        }
    return values


def profiles(cfg: Config) -> list[str]:
    active: list[str] = []
    if cfg.engine_managed:
        active.append("vllm" if serving.vllm_active(cfg) else "engine")
    if cfg.exposed:
        active.append("expose")
    return active


def hf_token_prompt(env_path: Path, *, sys: System, ui: UI) -> None:
    """Ask for a Hugging Face token once, only when nothing supplied one. Empty is fine.

    Gated repos (Llama, Gemma…) 401 without one. The answer goes straight to .env
    (0600) — never onto the command line, and never into LePika's log.
    """
    in_shell = hf._usable(sys.environ.get("HF_TOKEN", ""))
    if in_shell or stack_env.read_env(env_path).get("LEPIKA_HF_TOKEN"):
        return
    token = ui.ask_secret("Hugging Face token (needed for gated repos; Enter to skip)")
    if token is None:
        # No terminal skips, as Enter does — and says where a token goes instead.
        ui.say(
            "[dim]No terminal to type a Hugging Face token privately — skipping; "
            "set HF_TOKEN for gated models.[/dim]"
        )
    stack_env.write_env(env_path, {"LEPIKA_HF_TOKEN": token or ""})


def nvidia_in_docker(info: Machine, *, sys: System) -> bool:
    """Can Docker hand the NVIDIA GPU to a container? (Linux: the toolkit registers a runtime.)"""
    if info.gpu != "nvidia":
        return False
    if info.os != "linux":
        return True  # Docker Desktop (WSL2) exposes the GPU without a named runtime
    result = sys.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"], check=False, timeout=20, log=False
    )
    return bool(result.returncode == 0 and "nvidia" in result.stdout)


def compose_cmd(stack: Path, active: list[str], gpu_overlay: bool) -> list[str]:
    cmd = [
        "docker",
        "compose",
        "--project-directory",
        str(stack),
        "-f",
        str(stack / "compose.yml"),
    ]
    if gpu_overlay:
        cmd += ["-f", str(stack / "compose.nvidia.yml")]
    for profile in active:
        cmd += ["--profile", profile]
    return cmd


def ensure_docker(retry: str = "lepika up", *, sys: System) -> None:
    if sys.which("docker") is None:
        raise FriendlyError(
            "Server mode needs Docker, which is not installed.",
            "Install it from https://docs.docker.com/get-docker/ — or use Express mode "
            "(no Docker): `lepika --mode express`.",
        )
    if sys.run(["docker", "info"], check=False, timeout=20, log=False).returncode != 0:
        raise FriendlyError(
            "Docker is installed but not running.",
            f"Start Docker Desktop (or `sudo systemctl start docker`) and run `{retry}` again.",
        )


def _our_ollama(stack: Path, *, sys: System) -> bool:
    """Is the engine answering on 11434 our own container rather than a native Ollama?

    The stack publishes exactly `127.0.0.1:11434`, so every run after the first sees
    the port taken — by itself. Compose is the only thing that can tell them apart.
    """
    result = sys.run(
        [
            *compose_cmd(stack, ["engine"], gpu_overlay=False),
            "ps",
            "-q",
            "--status",
            "running",
            "ollama",
        ],
        check=False,
        log=False,
        timeout=30,
    )
    return bool(result.returncode == 0 and result.stdout.strip())


def _compose_failed(step: str) -> FriendlyError:
    return FriendlyError(
        f"`docker compose {step}` failed.",
        "Run `lepika logs` for the container output; `lepika doctor` checks Docker itself.",
    )


def gpu_note(info: Machine, *, sys: System) -> str | None:
    """One line when an NVIDIA GPU exists but Docker can't see it; None otherwise."""
    if info.gpu == "nvidia" and info.os == "linux" and not nvidia_in_docker(info, sys=sys):
        return (
            "NVIDIA GPU found, but Docker can't use it — running on CPU. Install the NVIDIA "
            f"Container Toolkit: {_TOOLKIT_URL}"
        )
    return None


def _image_ids(base: list[str], *, sys: System) -> str:
    """The local image ids behind the stack's images: what a pull that changed nothing keeps.

    Compared as a whole rather than parsed: an image not pulled yet makes `inspect`
    fail on that name, and that too changes once the pull has fetched it. Empty when
    there is nothing to compare — no images listed, or no id read for any of them.
    """
    listed = sys.run([*base, "config", "--images"], check=False, log=False)
    images = str(listed.stdout or "").split()
    if not images:
        return ""
    ids = sys.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", *images], check=False, log=False
    )
    if not str(ids.stdout or "").strip():
        return ""
    return f"{ids.returncode}\n{ids.stdout}"


def _missing_images(base: list[str], *, sys: System) -> list[str] | None:
    """The images the active profiles use that are not on this machine yet.

    Asked of Docker's local store only, so the answer costs no registry a request. None
    for a project compose cannot read: `up` then fails and says why itself.
    """
    listed = sys.run([*base, "config", "--images"], check=False, log=False)
    if listed.returncode != 0:
        return None
    missing: list[str] = []
    for image in dict.fromkeys(str(listed.stdout or "").split()):
        found = sys.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image], check=False, log=False
        )
        if found.returncode != 0:
            missing.append(image)
    return missing


def engine_not_installed() -> FriendlyError:
    """What `lepika up --engine` says instead of installing or pulling anything."""
    return FriendlyError(
        "The engine isn't installed on this machine yet.",
        "Run `lepika` here once.",
    )


def images_present(cfg: Config, *, sys: System) -> bool:
    """Is every image the stack for `cfg` needs on this machine? Asked by `lepika up
    --engine`; pulls and starts nothing.

    False too when compose cannot say: a start fills in .env first, so it could read the
    project after all, and pull.
    """
    if not (stack_dir() / stack_env.ENV_FILE).exists():
        return False  # every start writes it: this stack never had one
    # Before the images: with Docker stopped, every one of them would look missing.
    ensure_docker(retry="lepika up --engine", sys=sys)
    # The files the start will use, not those an older LePika left. The GPU overlay
    # names no image.
    base = compose_cmd(install_stack(), profiles(cfg), gpu_overlay=False)
    return _missing_images(base, sys=sys) == []


def _services_using(base: list[str], images: list[str], *, sys: System) -> list[str]:
    """The active services that run one of `images`; empty when compose cannot say.

    Asked one service at a time: `config --images` lists in no order that matches
    `config --services`, and `config --format json` would hand back every secret in
    .env along with the image names.
    """
    services = sys.run([*base, "config", "--services"], check=False, log=False)
    if services.returncode != 0:
        return []
    using: list[str] = []
    for service in str(services.stdout or "").split():
        own = sys.run([*base, "config", "--images", service], check=False, log=False)
        if own.returncode != 0:
            return []
        if set(str(own.stdout or "").split()) & set(images):
            using.append(service)
    return using


def _volume_missing(name: str, *, sys: System) -> bool:
    """Is Docker sure it holds no volume `name`? A listing it cannot give says nothing."""
    try:
        listed = sys.run(["docker", "volume", "ls", "-q"], check=False, log=False, timeout=30)
    except FriendlyError:
        return False
    return listed.returncode == 0 and name not in str(listed.stdout or "").split()


def _stop_watch(base: list[str], service: str, *, sys: System) -> Callable[[], bool]:
    """A check of whether `service`'s container has stopped since now: exited, or
    restarted by its restart policy. False whenever Docker cannot say."""
    try:
        listed = sys.run([*base, "ps", "-a", "-q", service], check=False, log=False, timeout=30)
    except FriendlyError:
        return lambda: False
    ids = str(listed.stdout or "").split() if listed.returncode == 0 else []
    if len(ids) != 1:
        return lambda: False
    inspect = ["docker", "inspect", "--format", "{{.State.Status}} {{.RestartCount}}", ids[0]]

    def state() -> tuple[str, int] | None:
        try:
            found = sys.run(inspect, check=False, log=False, timeout=30)
        except FriendlyError:
            return None
        parts = str(found.stdout or "").split()
        if found.returncode != 0 or len(parts) != 2 or not parts[1].isdecimal():
            return None
        return parts[0], int(parts[1])

    first = state()

    def stopped() -> bool:
        now = state()
        if now is None:
            return False
        status, restarts = now
        return status in _STOPPED or (first is not None and restarts > first[1])

    return stopped


def _seed_container_models(base: list[str], *, sys: System, ui: UI) -> bool:
    """Download the models OpenWebUI's offline mode reads when its container lacks them;
    True when OpenWebUI was restarted to load them.

    Asked of the running container: the volume hides whatever the image ships at
    /app/backend/data once it exists, and a volume from an older or slimmer image may
    lack them. The default image ships them, so this is normally one quick check.
    """
    logger = log.get_logger()
    check = [*base, "exec", "-T", "openwebui", "python", "-c", offline_models.container_check()]
    try:
        # A model reported missing is the answer asked for, not a failure to log.
        checked = sys.run(
            check, check=False, log=False, timeout=60, ok=(0, offline_models.CONTAINER_MISSING)
        )
    except FriendlyError:
        checked = None
    if checked is None or checked.returncode not in (0, offline_models.CONTAINER_MISSING):
        # No answer is no reason to download: chat works without these models either way.
        logger.warning("stack.offline_models", result="unknown")
        return False
    if checked.returncode == 0:
        return False
    ui.say("Downloading the models OpenWebUI needs for document uploads and voice input…")
    # Public repos, fetched anonymously: online for this one command only, with no token
    # of the user's set, sent, or picked up from anything the container holds.
    fetch = [
        *base,
        "exec",
        "-T",
        "-e",
        "HF_HUB_OFFLINE=0",
        "-e",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN=1",
        "-e",
        "HF_TOKEN=",
        "openwebui",
        "python",
        "-c",
        offline_models.container_fetch(),
    ]
    if sys.call(fetch) != 0:
        logger.warning("stack.offline_models", result="failed")
        ui.say(offline_models.MISSING_WARNING)
        return False
    logger.info("stack.offline_models", result="success")
    # OpenWebUI loads its embedding model once, at startup. The next start finds the
    # models present and restarts nothing, so a failure here says how to finish the job.
    try:
        restarted = sys.run([*base, "restart", "openwebui"], check=False, timeout=120)
    except FriendlyError:
        restarted = None  # a restart that hung is one that failed
    if restarted is None or restarted.returncode != 0:
        logger.warning("stack.offline_models", result="restart failed")
        ui.say(
            "[yellow]Couldn't restart OpenWebUI to load the downloaded models — run "
            "`lepika down`, then `lepika up`.[/yellow]"
        )
        return False
    return True


class ServerBackend:
    """Server mode's lifecycle: the docker compose stack."""

    def __init__(self, *, sys: System, ui: UI) -> None:
        self.sys = sys
        self.ui = ui

    def start(
        self, info: Machine, cfg: Config, after_engine: Callable[[], None] | None = None
    ) -> str:
        """Reconcile the stack with config and return the URL to open.

        Always runs `compose up -d`: it is idempotent, takes about a second when nothing
        changed, and is what makes `connect`/`expose` edits take effect. `after_engine`
        runs once the engine answers — for vLLM, as soon as `compose up` has succeeded.
        """
        return self._start(info, cfg, after_engine)

    def _start(
        self,
        info: Machine,
        cfg: Config,
        after_engine: Callable[[], None] | None = None,
        *,
        engine_only: bool = False,
    ) -> str:
        """`start`; `engine_only` is done once the engine answers: a missing image is
        refused rather than pulled, and OpenWebUI is neither waited for nor given its
        models."""
        ensure_docker(sys=self.sys)
        stack = install_stack()
        # Asked now, not taken from detection: the wizard may have just stopped the Ollama
        # that held the port. Cheapest first; no key, as it is a managed engine's port.
        if (
            cfg.engine_managed
            and health.api_up(HOST_ENGINE_URL, sys=self.sys)
            and not _our_ollama(stack, sys=self.sys)
        ):
            raise FriendlyError(
                "Ollama is already running natively on port 11434, "
                "so the Docker engine can't bind it.",
                "Stop it first: `brew services stop ollama` (macOS), `systemctl stop ollama` "
                "(Linux), or quit it from the tray (Windows); if LePika started it, "
                '`pkill -f "ollama serve"`.',
            )
        env_path = stack / stack_env.ENV_FILE
        existing = stack_env.read_env(env_path)
        values = env_values(cfg, existing, self.sys.environ)
        active = profiles(cfg)
        gpu = nvidia_in_docker(info, sys=self.sys)
        # Every refusal comes before anything is written or started.
        # Caddy matches `Authorization: Bearer {$LEPIKA_API_KEY}`; an empty key makes a
        # bare `Bearer ` header match, which is an open proxy on the network.
        if "expose" in active and not values["LEPIKA_API_KEY"]:
            raise FriendlyError(
                "Network exposure is on, but there is no API key to protect it.",
                "Run `lepika expose` to generate one, or `lepika expose --off`.",
            )
        # `lepika connect` refuses such a key now, but one saved before it checked would
        # break the Caddyfile line it is substituted into. The key itself is never shown.
        if "expose" in active and not config.engine_key_ok(cfg.engine_key):
            raise FriendlyError(
                f"The saved key for {cfg.engine_url} has characters the API proxy "
                "can't pass on (spaces, quotes, backslashes or braces).",
                f"Run `lepika connect {cfg.engine_url}` again and paste the key when asked, "
                "or `lepika expose --off`.",
            )
        # vLLM has no CPU fallback worth offering: without the GPU the container starts
        # and then dies, which is a far worse way to learn the toolkit is missing.
        if "vllm" in active and not gpu:
            raise FriendlyError(
                "vLLM needs the GPU inside Docker, and Docker can't see it.",
                f"Install the NVIDIA Container Toolkit: {_TOOLKIT_URL}",
            )
        if (
            "vllm" in active
            and values["LEPIKA_VLLM_OFFLINE"] == "1"
            and _volume_missing(_VLLM_VOLUME, sys=self.sys)
        ):
            # Offline, vLLM would start from a copy that is no longer there, exit, and
            # be restarted by its policy until the readiness wait ran out. The record
            # goes, so the next start is the online one that downloads the model again.
            config.record_vllm_cached("")
            raise FriendlyError(
                f"vLLM starts offline, from its downloaded copy of {cfg.model}, and that "
                "copy is gone (its Docker volume was removed).",
                "`lepika update`, or `lepika up` again, starts vLLM online to download it again.",
            )
        if "vllm" in active and values["LEPIKA_VLLM_OFFLINE"] == "0" and values["LEPIKA_HF_TOKEN"]:
            # vLLM is about to download from the Hub, and there is a token it could send:
            # it gets it only if the repo refuses an anonymous request. Asked at every
            # such start, so a repo that went public, or gated, since is answered as it
            # is now.
            needs_token = hf.needs_token(cfg.model, sys=self.sys)
            values = env_values(cfg, existing, self.sys.environ, needs_token=needs_token)
        stack_env.write_env(env_path, values)
        base = compose_cmd(stack, active, gpu_overlay=gpu)
        log.get_logger().info("stack.up", mode="server", profiles=active, gpu=info.gpu)
        # Only what is missing is fetched, and `up` itself never pulls: compose would
        # otherwise ask a registry about every image on every start. Newer images are
        # `lepika update`'s job, which the user runs on purpose.
        missing = _missing_images(base, sys=self.sys)
        if missing and engine_only:
            raise engine_not_installed()
        if missing:
            self.ui.say("Downloading container images…")
            # Streamed, not captured: gigabytes of images and a silent terminal for
            # minutes looks like a hang. No services named pulls the active set.
            services = _services_using(base, missing, sys=self.sys)
            if self.sys.call([*base, "pull", *services]) != 0:
                # The registry is all a missing image can come from: offline, or one it
                # refused. Compose has already printed which, above this line.
                raise FriendlyError(
                    "Docker couldn't download images it needs.",
                    "Connect to the internet and run `lepika up` again.",
                )
        if self.sys.call([*base, "up", "-d", "--remove-orphans", "--pull", "never"]) != 0:
            raise _compose_failed("up")
        # Compose does not stop services whose profile just went inactive; we do —
        # in one call, since compose takes several profiles and several services.
        inactive = [profile for profile in INACTIVE if profile not in active]
        if inactive:
            self.sys.run(
                [
                    *compose_cmd(stack, inactive, gpu_overlay=False),
                    "stop",
                    *(INACTIVE[profile] for profile in inactive),
                ],
                check=False,
                timeout=60,
            )
        if "vllm" in active:
            # Before the readiness wait, not after: vLLM serves the model from here on,
            # and that wait can outlast a half-hour download. Nothing is pulled into
            # vLLM, so the hook needs no answering engine.
            if after_engine is not None:
                after_engine()
            offline = values["LEPIKA_VLLM_OFFLINE"] == "1"
            # A silent wait this long is indistinguishable from a hang, so say what is
            # happening. Offline it only loads; online it may download tens of GB first.
            first = "" if offline else " — the first time this downloads the full weights"
            self.ui.say(f"vLLM is loading the model{first}; watch with `lepika logs`.")
            self._wait_for_vllm(base, offline=offline)
            # Answering means the weights are in the volume: from here on it runs offline.
            config.record_vllm_cached(cfg.model)
            if not offline:
                # Recreated now, not at the next `lepika up`: `restart: unless-stopped`
                # brings a container back as it was created, so one created online
                # would ask the Hub again after every reboot.
                # Offline from here on, so the token goes too. B105: empty is no token.
                recreated = {"LEPIKA_VLLM_OFFLINE": "1", "LEPIKA_VLLM_HF_TOKEN": ""}  # nosec B105
                stack_env.write_env(env_path, recreated)
                self.ui.say("Restarting vLLM offline, from the downloaded copy…")
                if self.sys.call([*base, "up", "-d", "--pull", "never", "vllm"]) != 0:
                    raise _compose_failed("up")
                self._wait_for_vllm(base, offline=True)
        else:
            if cfg.engine_managed:
                health.wait_for(
                    lambda: health.api_up(cfg.engine_url, sys=self.sys),
                    120,
                    "Ollama (container)",
                    sys=self.sys,
                )
            else:
                health.check_remote_engine(cfg, sys=self.sys)
            # After the engine answers: the wizard pulls a model inside the hook.
            if after_engine is not None:
                after_engine()
        if engine_only:
            return health.webui_url(cfg.webui_port)
        health.wait_for(
            lambda: health.webui_up(cfg.webui_port, sys=self.sys), 180, "OpenWebUI", sys=self.sys
        )
        if _seed_container_models(base, sys=self.sys, ui=self.ui):
            health.wait_for(
                lambda: health.webui_up(cfg.webui_port, sys=self.sys),
                180,
                "OpenWebUI",
                sys=self.sys,
            )
        return health.webui_url(cfg.webui_port)

    def _wait_for_vllm(self, base: list[str], *, offline: bool) -> None:
        """Wait for vLLM to answer; one started offline that never does, or stops, says
        the way back.

        Offline, a container that stops is the answer: vLLM exits at once without its
        weights, and its restart policy would keep that going for the whole wait. Online
        it may be downloading for half an hour, so only the clock counts.
        """
        stopped = _stop_watch(base, "vllm", sys=self.sys) if offline else (lambda: False)

        def ready() -> bool:
            if health.vllm_up(VLLM_URL, sys=self.sys):
                return True
            if stopped():
                raise FriendlyError("vLLM stopped.", "Run `lepika logs` to see why.")
            return False

        try:
            health.wait_for(ready, _VLLM_READY_SECONDS, "vLLM", sys=self.sys)
        except FriendlyError as exc:
            if not offline:
                raise
            # Never retried online here: whether to reach the Hub is the user's call.
            raise FriendlyError(
                f"{exc.problem} It started offline, from the copy of the model it "
                "downloaded before.",
                "If that copy is gone (a removed Docker volume), `lepika update` starts "
                "vLLM online to fetch it again; `lepika logs` shows why it stopped.",
            ) from exc

    def stop(self, info: Machine, cfg: Config) -> bool:
        """`lepika down` in Server mode: stop and remove the containers; volumes stay. An
        SSH link left from an Express config closes too, as no Server config can name it.

        True iff there was something to stop and it is gone; a failed `down` raises.
        """
        try:
            stopped = self._stop_stack()
        finally:
            strays = hosted.close_strays(sys=self.sys)
        return stopped or strays > 0

    def _stop_stack(self) -> bool:
        """Did the stack have containers? They are gone now."""
        ensure_docker(retry="lepika down", sys=self.sys)
        stack = install_stack()
        every = list(INACTIVE)  # every profile, so nothing is left behind
        base = compose_cmd(stack, every, gpu_overlay=False)
        # Asked first, as container ids: `down` exits 0 whether or not there was anything
        # to remove, and its wording is not an answer. `-a`: a stopped container is still
        # one `down` removes.
        try:
            listed = self.sys.run([*base, "ps", "-a", "-q"], check=False, log=False, timeout=30)
        except FriendlyError:
            listed = None  # a hung listing only costs the answer, never the stop
        # Run either way: it also removes the stack's network.
        result = self.sys.run([*base, "down"], check=False, timeout=120)
        log.get_logger().info("stack.down", exit=result.returncode)
        if result.returncode != 0:
            raise _compose_failed("down")
        if listed is None or listed.returncode != 0:
            # Cannot tell: do not claim nothing was running.
            return True
        return bool(str(listed.stdout or "").strip())

    def update(self, info: Machine, cfg: Config) -> list[UpdateStep]:
        """`lepika update` in Server mode: pull newer images, then reconcile."""
        ensure_docker(retry="lepika update", sys=self.sys)
        stack = install_stack()
        log.get_logger().info("stack.update")
        # Online for this run: an update is the user asking for what is new, and the
        # one way back for a cached model whose volume was removed. The start below
        # records the model as cached again, so the next `lepika up` is offline.
        online = dataclasses.replace(cfg, vllm_cached_model="")
        stack_env.write_env(stack / stack_env.ENV_FILE, {"LEPIKA_VLLM_OFFLINE": "0"})
        base = compose_cmd(stack, profiles(cfg), gpu_overlay=False)
        before = _image_ids(base, sys=self.sys)
        if self.sys.call([*base, "pull"]) != 0:
            raise _compose_failed("pull")
        after = _image_ids(base, sys=self.sys)
        self.start(info, online)
        if not after:
            # Nothing to compare: "up to date" would be a claim nobody checked. Unreadable
            # before but readable after is different: the pull certainly fetched something.
            return [
                UpdateStep(
                    "Container images",
                    "note",
                    "pulled the latest images; could not tell whether anything changed",
                )
            ]
        return [UpdateStep("Container images", "current" if before == after else "upgraded")]

    def logs(self, lines: int) -> list[tuple[str, str]]:
        """`lepika logs` in Server mode: compose logs, then LePika's own log."""
        stack = stack_dir()
        result = self.sys.run(
            [
                *compose_cmd(stack, list(INACTIVE), gpu_overlay=False),
                "logs",
                "--no-color",
                "--tail",
                str(lines),
            ],
            check=False,
            timeout=30,
            log=False,
        )
        compose_output = (
            result.stdout if result.returncode == 0 else "(docker compose is not running)"
        )
        sections = [("docker compose", compose_output)]
        lepika_log = logs_dir() / log.LOG_FILE
        if lepika_log.exists():
            text = lepika_log.read_text(encoding="utf-8", errors="replace").splitlines()
            sections.append((log.LOG_FILE, "\n".join(text[-lines:])))
        return sections

    def notes(self, info: Machine, cfg: Config) -> list[str]:
        """Before `lepika up` starts anything: a GPU the containers cannot use."""
        # A CPU-bound container on a GPU machine is a mystery worth one line up front.
        # Docker's presence first: gpu_note runs `docker info`, and without the binary that
        # would replace Server mode's Express hint with a generic "command not found".
        if self.sys.which("docker") is None:
            return []
        note = gpu_note(info, sys=self.sys)
        return [] if note is None else [note]

    def apply_engine_change(self, info: Machine, cfg: Config) -> bool:
        """Make the stack use the engine just configured; it always restarts what changed."""
        # `compose up -d` is the Server-mode reconciler: it rewrites .env and
        # recreates whatever the new engine URL changed, so it needs no probe.
        self.start(info, cfg)
        return True

    def ensure_engine(self, info: Machine, cfg: Config, *, engine_only: bool = False) -> None:
        """Have the engine ready to pull a model into: the stack started for `cfg`."""
        if cfg.engine_managed and engine_only:
            self._start(info, cfg, engine_only=True)
        elif cfg.engine_managed:
            # In Server mode the engine is a container: it has to be up before there is
            # anything to pull into.
            self.start(info, cfg)
        else:
            # A remote engine is someone else's to run: check it, never install for it.
            health.check_remote_engine(cfg, sys=self.sys)

    def release(self, info: Machine, cfg: Config) -> str | None:
        """Nothing outlives `stop` here: the stack's engine is one of its containers."""
        return None
