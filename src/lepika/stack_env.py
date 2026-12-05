"""The stack's .env: the file compose reads, which holds the API key and an HF token."""

from __future__ import annotations

import secrets
from pathlib import Path

from lepika import fsio, log

ENV_FILE = ".env"

# What Caddy sends the engine in place of an engine key when there is none: a header
# nobody reads, so the Caddyfile line is always there and never an empty `Bearer `.
UNUSED_AUTH = ("X-Lepika-Unused", "-")

# Names compose.yml reads that LePika 0.2.0 never wrote, each with a value that turns
# nothing on: until the next `lepika up` writes the real ones, compose would warn that
# each is not set and hand the container an empty value.
_ADDED = {
    "LEPIKA_VLLM_OFFLINE": "0",
    # B105: an empty placeholder, not a credential.
    "LEPIKA_VLLM_HF_TOKEN": "",  # nosec B105
    "LEPIKA_UPSTREAM_AUTH_HEADER": UNUSED_AUTH[0],
    "LEPIKA_UPSTREAM_AUTH": UNUSED_AUTH[1],
}

# The names compose.yml interpolated before they took the LEPIKA_ prefix, which keeps a
# shell variable of the same name from overriding this file.
_UNPREFIXED = frozenset(
    {
        "OPENWEBUI_IMAGE",
        "OLLAMA_IMAGE",
        "VLLM_IMAGE",
        "CADDY_IMAGE",
        "HF_TOKEN",
        "WEBUI_BIND",
        "WEBUI_PORT",
        "OLLAMA_BASE_URL",
        "OLLAMA_API_CONFIGS",
        "OLLAMA_CONTEXT_LENGTH",
        "ENABLE_OPENAI_API",
        "OPENAI_API_BASE_URL",
        "OPENAI_API_KEY",
        "VLLM_MODEL",
        "API_PORT",
    }
)


def read_env(path: Path) -> dict[str, str]:
    """The file's values, an older file's names already moved to their LEPIKA_ form."""
    return _migrated(_parse(path))


def _migrated(values: dict[str, str]) -> dict[str, str]:
    """Every reader sees the new names, and the next write leaves the old ones out.

    A name already in its new form wins: the old one beside it is the leftover.
    """
    moved = {f"LEPIKA_{k}": v for k, v in values.items() if k in _UNPREFIXED}
    return moved | {k: v for k, v in values.items() if k not in _UNPREFIXED}


def migrate(path: Path) -> None:
    """Rewrite an older file under the new names, on disk, with the names it never had
    (`_ADDED`) filled in; a current or missing one is left untouched.

    compose reads the file itself, so the names must have moved before its first call:
    under the old ones every `${LEPIKA_*}` is empty and compose refuses the project.
    """
    if not path.exists():
        return
    found = _parse(path)
    present = _migrated(found)
    absent = {k: v for k, v in _ADDED.items() if k not in present}
    if _UNPREFIXED.isdisjoint(found) and not absent:
        return
    write_env(path, absent)


def _parse(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            quote, value = value[0], value[1:-1]
            if quote == '"':
                value = _unescape(value)
        values[key.strip()] = value
    return values


def _unescape(text: str) -> str:
    """Undo `_quote`'s double-quoted escapes: `\\"`, `\\\\`, and `$$` — nothing else."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\\" and i + 1 < len(text) and text[i + 1] in '\\"':
            out.append(text[i + 1])
            i += 2
        elif text[i] == "$" and i + 1 < len(text) and text[i + 1] == "$":
            out.append("$")
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _quote(value: str) -> str:
    """Single quotes keep JSON and `$` literal — but they cannot hold a `'`.

    A value containing one (a token typed at a prompt, an engine key saved before
    `lepika connect` refused quotes in one, or a value of the user's own) is written
    double-quoted instead, with the escapes compose's .env parser expects — `$`
    included, because compose interpolates `$VAR` inside double quotes.
    """
    if "'" not in value:
        return f"'{value}'"
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("$", "$$")
    return f'"{escaped}"'


def write_env(path: Path, values: dict[str, str]) -> None:
    """Merge `values` into .env, keep everything else, write privately and atomically."""
    merged = read_env(path) | values
    body = "".join(f"{k}={_quote(v)}\n" for k, v in merged.items())
    # Private, because the file holds the API key and an HF token.
    fsio.write_private(path, body)
    # Key names only: the values are exactly what must never reach the log.
    log.get_logger().info("env.write", path=str(path), keys=sorted(values))


def api_key(env_path: Path, rotate: bool = False) -> str:
    """The key Caddy checks. Generated once, kept in .env (0600), never in LePika's log."""
    current = read_env(env_path).get("LEPIKA_API_KEY", "")
    if current and not rotate:
        return current
    key = secrets.token_urlsafe(32)
    write_env(env_path, {"LEPIKA_API_KEY": key})
    log.get_logger().info("expose.key", rotated=rotate)
    return key
