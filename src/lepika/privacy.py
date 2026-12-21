"""The one table every child process's environment comes from.

`RealSystem` passes each launch through `enforce`, so a child sees only what its
component's profile lets through, with LePika's privacy settings forced on top.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

# Bump when a change must restart the children LePika owns: their fingerprint moves.
PRIVACY_VERSION = 1

# Every web request LePika makes itself: urllib's default names Python and its version,
# and a product name would tell each host who is asking. Every host accepts this one.
USER_AGENT = "Mozilla/5.0"


@dataclass(frozen=True)
class Profile:
    force: Mapping[str, str]  # always set; LePika's value wins
    strip: frozenset[str]  # removed from an inherited env
    allow: frozenset[str] | None  # None = inherit; set = start from only these
    allow_prefixes: tuple[str, ...] = ()  # e.g. ("LC_",)
    strip_prefixes: tuple[str, ...] = ()  # removed from an inherited env, by name prefix

    def __post_init__(self) -> None:
        # Read-only and a copy of its own: what is forced cannot be changed at runtime,
        # by a caller or through the dict the profile was built from.
        object.__setattr__(self, "force", MappingProxyType(dict(self.force)))


# Credentials a child has no use for: a token in the shell is the user's, not the tool's.
_TOKENS = frozenset(
    {
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "OPENAI_API_KEY",
        "OPENAI_API_KEYS",
        "OPENAI_API_BASE_URL",
        "OPENAI_API_BASE_URLS",
        # Read by `lepika connect` alone, for scripts: no child has a use for it.
        "LEPIKA_ENGINE_KEY",
    }
)

# The UI loads only from itself: an image, font or script from another site would be a
# request telling that site who is chatting and when. Inline and eval are for the UI's
# own bundle; data: and blob: are what it builds in the page itself.
CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "frame-src 'self' blob:; "
    "worker-src 'self' blob:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

# What OpenWebUI is started with whatever the shell says. Each comment names where
# the variable is read, in open-webui 0.13.3's site-packages, or what it stops.
_OPENWEBUI_FORCE = {
    "OFFLINE_MODE": "true",  # open_webui/env.py:1199: no hub downloads, no pip installs
    "DO_NOT_TRACK": "true",  # huggingface_hub/constants.py:247
    "SCARF_NO_ANALYTICS": "true",  # the upstream Docker image's own default: no Scarf pings
    "ANONYMIZED_TELEMETRY": "false",  # chromadb/config.py:227
    "HF_HUB_DISABLE_TELEMETRY": "1",  # huggingface_hub/constants.py:244
    # huggingface_hub/constants.py:288: a switch, not a credential.
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",  # nosec B105
    "ENABLE_VERSION_UPDATE_CHECK": "false",  # open_webui/env.py:1198: GitHub releases API
    "RAG_EMBEDDING_MODEL_AUTO_UPDATE": "false",  # open_webui/config.py:1022
    "RAG_RERANKING_MODEL_AUTO_UPDATE": "false",  # open_webui/config.py:1049
    "WHISPER_MODEL_AUTO_UPDATE": "false",  # open_webui/config.py:1572
    "ENABLE_OTEL": "false",  # open_webui/env.py:1255
    "ENABLE_OTEL_TRACES": "false",  # open_webui/env.py:1256
    "ENABLE_OTEL_METRICS": "false",  # open_webui/env.py:1257
    "ENABLE_OTEL_LOGS": "false",  # open_webui/env.py:1258
    "ENABLE_OPENAI_API": "false",  # open_webui/config.py:309: api.openai.com by default
    "ENABLE_COMMUNITY_SHARING": "false",  # open_webui/config.py:2164: openwebui.com
    "ENABLE_PROFILE_IMAGE_URL_FORWARDING": "false",  # open_webui/env.py:982
    "ENABLE_CODE_INTERPRETER": "false",  # open_webui/config.py:406
    "ENABLE_CODE_EXECUTION": "false",  # open_webui/config.py:391
    "ENABLE_WEB_SEARCH": "false",  # open_webui/config.py:1169
    "ENABLE_IMAGE_GENERATION": "false",  # open_webui/config.py:1359
    "ENABLE_DIRECT_CONNECTIONS": "false",  # open_webui/config.py:224
    "ENABLE_OAUTH_SIGNUP": "false",  # open_webui/config.py:2598
    # open_webui/routers/retrieval.py:1484: the token splitter downloads its encoding.
    "RAG_TEXT_SPLITTER": "character",
    "AUDIO_STT_ENGINE": "",  # open_webui/config.py:1592: empty is local faster-whisper
    "WHISPER_MODEL": "base",  # open_webui/config.py:1568
    # open_webui/config.py:1017: pinned, so the model on disk is the one searched with.
    "RAG_EMBEDDING_MODEL": "sentence-transformers/all-MiniLM-L6-v2",
    "CONTENT_SECURITY_POLICY": CSP,  # open_webui/utils/security_headers.py:44
}

PROFILES: Mapping[str, Profile] = MappingProxyType(
    {
        # Anything without a profile of its own still never sees the shell's tokens.
        "default": Profile(force={}, strip=_TOKENS, allow=None),
        # Ollama offers cloud models through the local server unless told not to. The
        # shell's OLLAMA_HOST would decide which interfaces an engine listens on, so a
        # site that needs one sets it itself.
        "ollama": Profile(
            force={"OLLAMA_NO_CLOUD": "1"}, strip=_TOKENS | {"OLLAMA_HOST"}, allow=None
        ),
        # huggingface_hub reports usage and checks for a newer release on every run.
        "hf": Profile(
            force={
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_DISABLE_UPDATE_CHECK": "1",
                "DO_NOT_TRACK": "1",
            },
            strip=_TOKENS,
            allow=None,
        ),
        # Installs and upgrades keep the user's proxy and index settings, which they need.
        "uv": Profile(force={}, strip=_TOKENS, allow=None),
        # Homebrew sends analytics, updates itself and prints hints unless told not to.
        "brew": Profile(
            force={
                "HOMEBREW_NO_ANALYTICS": "1",
                "HOMEBREW_NO_AUTO_UPDATE": "1",
                "HOMEBREW_NO_ENV_HINTS": "1",
            },
            strip=_TOKENS,
            allow=None,
        ),
        # Compose reads its own settings from the env file LePika writes, not from here.
        # A shell variable would override that file wherever compose.yml interpolates,
        # and every name it interpolates starts with LEPIKA_: the shell's never arrive.
        # Nor do its COMPOSE_ settings: another project name, file or profile list would
        # run a different stack. The stack's .env names its project itself.
        "docker": Profile(
            force={}, strip=_TOKENS, allow=None, strip_prefixes=("LEPIKA_", "COMPOSE_")
        ),
        # winget only installs; it needs nothing of the shell's tokens.
        "winget": Profile(force={}, strip=_TOKENS, allow=None),
        # ssh needs the user's agent and reads their own SSH config; it forwards no token.
        "ssh": Profile(force={}, strip=_TOKENS, allow=None),
        # OpenWebUI reads dozens of variables, provider keys among them, so it starts
        # from only what a process needs to run, and is kept offline and untracked.
        "openwebui": Profile(
            force=_OPENWEBUI_FORCE,
            strip=frozenset(),
            allow=frozenset(
                {
                    "PATH",
                    "HOME",
                    "USER",
                    "LOGNAME",
                    "SHELL",
                    "TMPDIR",
                    "TMP",
                    "TEMP",
                    "LANG",
                    "TZ",
                    "SystemRoot",
                    "SYSTEMROOT",
                    "COMSPEC",
                    "PATHEXT",
                    "WINDIR",
                    "APPDATA",
                    "LOCALAPPDATA",
                    "USERPROFILE",
                    "PROGRAMDATA",
                    "HOMEDRIVE",
                    "HOMEPATH",
                    "NUMBER_OF_PROCESSORS",
                    "PROCESSOR_ARCHITECTURE",
                    "UV_CACHE_DIR",
                    "UV_TOOL_DIR",
                    "UV_PYTHON_INSTALL_DIR",
                    "XDG_CACHE_HOME",
                    "XDG_DATA_HOME",
                    "XDG_BIN_HOME",
                    "SSL_CERT_FILE",
                    "SSL_CERT_DIR",
                }
            ),
            allow_prefixes=("LC_",),
        ),
    }
)

# What compose.yml writes into each container's environment as literals, so neither the
# shell nor .env has a say in them. ENABLE_OPENAI_API is interpolated instead: the vLLM
# stack turns it on, since vLLM's API is the OpenAI-style one.
COMPOSE_LITERALS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "openwebui": MappingProxyType(
            {k: v for k, v in _OPENWEBUI_FORCE.items() if k != "ENABLE_OPENAI_API"}
        ),
        "ollama": PROFILES["ollama"].force,
        # vLLM reports usage to its maintainers unless one of the first two is set
        # (vllm/envs.py:892-899 in v0.34.0, which vllm/usage/usage_lib.py reads); the
        # third is for huggingface_hub, which it downloads with.
        "vllm": MappingProxyType(
            {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        ),
    }
)


def compose_literals(service: str) -> dict[str, str]:
    """The settings compose.yml fixes in `service`'s container."""
    return dict(COMPOSE_LITERALS[service])


_BY_PROGRAM = {
    "ollama": "ollama",
    "brew": "brew",
    "docker": "docker",
    "docker-compose": "docker",
    "winget": "winget",
    "ssh": "ssh",
}


def component_for(cmd: Sequence[str]) -> str:
    """Which profile a command's environment comes from, named by its program."""
    if not cmd:
        return "default"
    # Backslashes are read as separators too, so a Windows path names the same program
    # whichever OS reads it.
    program = os.path.basename(cmd[0].replace("\\", "/")).lower().removesuffix(".exe")
    if program == "sudo":
        return component_for(cmd[1:])
    if program == "uv":
        if "open-webui" in cmd and "serve" in cmd:
            return "openwebui"
        return "hf" if "huggingface_hub" in cmd else "uv"
    return _BY_PROGRAM.get(program, "default")


def base_env(component: str, environ: Mapping[str, str]) -> dict[str, str]:
    """The environment a child of `component` starts with when its caller built none."""
    profile = PROFILES[component]
    if profile.allow is not None:
        allow = profile.allow
        env = {
            k: v for k, v in environ.items() if k in allow or k.startswith(profile.allow_prefixes)
        }
    else:
        env = {
            k: v
            for k, v in environ.items()
            if k not in profile.strip and not k.startswith(profile.strip_prefixes)
        }
    return env | dict(profile.force)


def enforce(
    cmd: Sequence[str], env: Mapping[str, str] | None, environ: Mapping[str, str]
) -> dict[str, str]:
    """The environment `cmd` is launched with. An explicit `env` is its site's decision;
    only the forced values are laid over it again."""
    component = component_for(cmd)
    if env is None:
        return base_env(component, environ)
    return dict(env) | dict(PROFILES[component].force)


def fingerprint(component: str) -> str:
    """A short digest of what is forced on `component`: a running child started under a
    different one predates the current settings."""
    force = sorted(PROFILES[component].force.items())
    return hashlib.sha256(f"{PRIVACY_VERSION}|{force}".encode()).hexdigest()[:16]
