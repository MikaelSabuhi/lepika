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


@dataclass(frozen=True)
class Profile:
    force: Mapping[str, str]  # always set; LePika's value wins
    strip: frozenset[str]  # removed from an inherited env
    allow: frozenset[str] | None  # None = inherit; set = start from only these
    allow_prefixes: tuple[str, ...] = ()  # e.g. ("LC_",)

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
    }
)

PROFILES: Mapping[str, Profile] = MappingProxyType(
    {
        # Anything without a profile of its own still never sees the shell's tokens.
        "default": Profile(force={}, strip=_TOKENS, allow=None),
        # Ollama offers cloud models through the local server unless told not to.
        "ollama": Profile(force={"OLLAMA_NO_CLOUD": "1"}, strip=_TOKENS, allow=None),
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
        "docker": Profile(force={}, strip=_TOKENS, allow=None),
        # winget only installs; it needs nothing of the shell's tokens.
        "winget": Profile(force={}, strip=_TOKENS, allow=None),
        # OpenWebUI reads dozens of variables, provider keys among them, so it starts
        # from only what a process needs to run, and is kept offline and untracked.
        "openwebui": Profile(
            force={"OFFLINE_MODE": "true", "DO_NOT_TRACK": "true"},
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

_BY_PROGRAM = {"ollama": "ollama", "brew": "brew", "docker": "docker", "winget": "winget"}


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
        env = {k: v for k, v in environ.items() if k not in profile.strip}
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
