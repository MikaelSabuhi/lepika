"""config.toml under ~/.lepika — flat, versioned, migratable."""

from __future__ import annotations

import dataclasses
import difflib
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from lepika import fsio, link
from lepika.errors import FriendlyError
from lepika.paths import lepika_home

SCHEMA_VERSION = 2

MODES: tuple[str, ...] = ("express", "server")

DEFAULT_ENGINE_URL = "http://127.0.0.1:11434"

# Ollama's own default is 4096 tokens: one pasted document, or a chat an hour old,
# fails with "exceeds the available context size" on any model. 16k fits long
# chats and still fits beside a Q4 27B model on a 16 GB card; the KV cache for a
# model that size costs roughly 0.25 MB per token, so 32k would spill to CPU there.
DEFAULT_CONTEXT_LENGTH = 16384


@dataclass(frozen=True)
class Config:
    schema_version: int = SCHEMA_VERSION
    mode: str = "express"
    model: str = ""
    engine_url: str = DEFAULT_ENGINE_URL
    # True: LePika installs/starts the engine (native in Express, a container in
    # Server). False: `lepika connect` pointed us at an engine someone else runs.
    engine_managed: bool = True
    engine_key: str = ""
    # The machine whose engine this one uses over SSH, as the user typed it; "" for none.
    # While set, `engine_url` is this end of the tunnel, whatever the file says.
    engine_host: str = ""
    # Hugging Face token for gated repos (Express imports). Server mode keeps its
    # own copy in stack/.env, the file compose reads. Never logged: `hf_token` is a
    # redacted key name (log.py).
    hf_token: str = ""
    webui_port: int = 3000
    api_port: int = 11435
    # This machine's end of the SSH tunnel to `engine_host`.
    link_port: int = 11436
    exposed: bool = False
    # Tokens of context the engine LePika starts gives every model (Express: the
    # `ollama serve` environment; Server: the container's). An engine LePika only
    # adopted keeps its own — `context_note` says so.
    context_length: int = DEFAULT_CONTEXT_LENGTH
    # The full-weight repo vLLM last answered with (Server mode). Its weights are then
    # in the stack's hf-cache volume, so vLLM starts with the Hub switched off while
    # `model` still names it. Written by LePika; "" until vLLM has answered once.
    vllm_cached_model: str = ""
    # The server.json of each Ollama whose owner said no to turning its cloud calls
    # off (`ollama_cloud.offer`), so the question is never asked of it again.
    ollama_cloud_declined: tuple[str, ...] = ()


def with_hosted_engine(cfg: Config, host: str) -> Config:
    """`cfg`, using the engine on `host` through the SSH tunnel."""
    return dataclasses.replace(
        cfg,
        engine_host=host,
        engine_managed=False,
        engine_key="",
        engine_url=f"http://127.0.0.1:{cfg.link_port}",
    )


def with_local_engine(cfg: Config) -> Config:
    """`cfg`, back on the engine LePika runs on this machine."""
    return dataclasses.replace(
        cfg, engine_managed=True, engine_url=DEFAULT_ENGINE_URL, engine_key="", engine_host=""
    )


# Characters an engine key may not hold, beyond spaces and anything outside printable
# ASCII. The key is substituted into a quoted Caddyfile token before Caddy splits
# tokens: a quote or backslash there ends or escapes the token, and a brace is read
# as a placeholder when the request is sent.
_KEY_UNSAFE = frozenset("\"'`\\{}")


def engine_key_ok(key: str) -> bool:
    """Can this engine key go into a header line and the API proxy's config unchanged?"""
    return all("!" <= ch <= "~" and ch not in _KEY_UNSAFE for ch in key)


def config_path() -> Path:
    return lepika_home() / "config.toml"


# TOML basic strings name these escapes; every other control character must be
# written as \uXXXX, or the file no longer parses.
_NAMED_ESCAPES = {
    "\b": "\\b",
    "\t": "\\t",
    "\n": "\\n",
    "\f": "\\f",
    "\r": "\\r",
    '"': '\\"',
    "\\": "\\\\",
}


def _toml_string(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if ch in _NAMED_ESCAPES:
            out.append(_NAMED_ESCAPES[ch])
        elif ch < " " or ch == "\x7f":
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _dump_toml(data: dict[str, object]) -> str:
    lines: list[str] = []
    for key, value in data.items():
        if isinstance(value, bool):
            lines.append(f"{key} = {'true' if value else 'false'}")
        elif isinstance(value, int | float):
            lines.append(f"{key} = {value}")
        elif isinstance(value, tuple | list):
            lines.append(f"{key} = [{', '.join(_toml_string(str(v)) for v in value)}]")
        else:
            # A free-form model ref is user input. An unescaped quote, backslash or
            # control character writes a config.toml that `load` can't read back.
            lines.append(f"{key} = {_toml_string(str(value))}")
    return "\n".join(lines) + "\n"


def _write(cfg: Config) -> None:
    # Private, because the file can hold an engine key.
    fsio.write_private(config_path(), _dump_toml(dataclasses.asdict(cfg)))


def _on_disk() -> dict[str, object]:
    """config.toml as it is now, unvalidated; empty when there is none to read."""
    try:
        return tomllib.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def save(cfg: Config) -> None:
    """Write atomically so an interrupted save can't leave a half-written config.

    Two settings keep what is on disk, because only their `record_` function knows
    them, and a command holding a Config it loaded before a start that recorded one
    would otherwise write the old value back. `vllm_cached_model` records what is in
    the stack's volume; `ollama_cloud_declined` keeps every "no" already given.
    """
    raw = _on_disk()
    cached = raw.get("vllm_cached_model")
    if isinstance(cached, str):
        cfg = dataclasses.replace(cfg, vllm_cached_model=cached)
    declined = raw.get("ollama_cloud_declined")
    if isinstance(declined, list):
        kept = [p for p in declined if isinstance(p, str)]
        added = [p for p in cfg.ollama_cloud_declined if p not in kept]
        cfg = dataclasses.replace(cfg, ollama_cloud_declined=(*kept, *added))
    _write(cfg)


def record_vllm_cached(model: str) -> None:
    """Note that vLLM has served `model`, so its weights are in the volume.

    Only into a config.toml that exists: every start that gets this far has saved
    one, and writing a default config here would claim a mode nobody chose.
    """
    if not config_path().exists():
        return
    saved = load()
    if saved.vllm_cached_model != model:
        _write(dataclasses.replace(saved, vllm_cached_model=model))


def record_ollama_cloud_declined(path: str) -> None:
    """Remember that the owner of the Ollama reading `path` said no to turning its cloud
    calls off. Only into a config.toml that exists, as for `record_vllm_cached`."""
    if not config_path().exists():
        return
    saved = load()
    if path not in saved.ollama_cloud_declined:
        _write(
            dataclasses.replace(saved, ollama_cloud_declined=(*saved.ollama_cloud_declined, path))
        )


def record_hosted_model(host: str, model: str) -> None:
    """Note the default model `host`'s own LePika reports, while the file names that host.

    `lepika connect` starts the UI before it saves, when the file may still name another
    engine whose model this is not."""
    if not config_path().exists():
        return
    saved = load()
    if saved.engine_host == host and saved.model != model:
        _write(dataclasses.replace(saved, model=model))


T = TypeVar("T")


def save_after(cfg: Config, action: Callable[[], T]) -> T:
    """Do `action`; save `cfg` only once it has returned.

    For a change that claims something now exists: an action that raises leaves the
    file describing the machine as it still is.
    """
    result = action()
    save(cfg)
    return result


def save_before(cfg: Config, action: Callable[[], T]) -> T:
    """Save `cfg`, then do `action`.

    For a change that takes something away: the intent must survive a failed action,
    or the next `lepika up` would quietly put back what the user withdrew.
    """
    save(cfg)
    return action()


_SECRET_KEYS = frozenset({"engine_key", "hf_token"})
# Settings a development build saved and no release reads: dropped on load, so the
# next save leaves them out.
_RETIRED = frozenset({"vllm_needs_token"})
_PORT_KEYS = frozenset({"webui_port", "api_port", "link_port"})


def _accepted(key: str, value: object, default: object) -> str | None:
    """What `key` accepts when `value` is not acceptable; None when it is fine."""
    # The declared default's type is the field's type. bool is checked first and
    # kept apart from int: TOML `true` is a Python int subclass, but not a port.
    if isinstance(default, bool):
        return None if isinstance(value, bool) else "true or false"
    if isinstance(default, int):
        if not isinstance(value, int) or isinstance(value, bool):
            return "a whole number"
        if key in _PORT_KEYS and not 1 <= value <= 65535:
            return "a port from 1 to 65535"
        if key in ("context_length", "schema_version") and value < 1:
            return "a whole number of 1 or more"
        return None
    if isinstance(default, tuple):
        ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        return None if ok else 'a list of text, like ["…"]'
    if not isinstance(value, str):
        return "text"
    if key == "mode" and value not in MODES:
        return " or ".join(f'"{m}"' for m in MODES)
    if key == "engine_url" and not value.startswith(("http://", "https://")):
        return "a URL starting with http:// or https://"
    if key == "engine_host" and value and link.target_kind(value) != "ssh":
        return 'a machine name SSH accepts, like "gpu-box" or "user@gpu-box"'
    return None


def _check_hosted(cfg: Config, path: Path) -> None:
    """Refuse a file that names an SSH host and also says something only true without one."""
    if cfg.engine_managed:
        other = "`engine_managed = true`"
    elif cfg.engine_key:
        # The name alone: the value is a secret.
        other = "`engine_key`"
    elif cfg.mode == "server":
        other = '`mode = "server"`'
    else:
        return
    raise FriendlyError(
        f"Setting `engine_host` = {cfg.engine_host!r} can't be combined with {other}.",
        f"Remove the `engine_host` line in {path}, then run `lepika connect --local`.",
    )


def _validate(raw: dict[str, object], path: Path) -> Config:
    """Turn a parsed config.toml into a Config, or name the first thing wrong in it.

    The file is user-editable, so a typo must stop LePika with the setting's name
    rather than run with a quietly different meaning: `exposed = "no"` is a truthy
    string, and an unchecked `mode = "sever"` would run Express.
    """
    defaults = Config()
    known = [f.name for f in dataclasses.fields(Config)]
    raw = {k: v for k, v in raw.items() if k not in _RETIRED}
    # schema_version is checked before every other key: a newer LePika's file may
    # hold keys this one has never heard of, and "upgrade" is the fix for those,
    # not "remove it". Everything else is reported in file order.
    keys = sorted(raw, key=lambda k: k != "schema_version")
    for key in keys:
        value = raw[key]
        if key not in known:
            match = difflib.get_close_matches(key, known, n=1)
            hint = f"Did you mean `{match[0]}`? " if match else ""
            raise FriendlyError(
                f"Unknown setting `{key}` in {path}.",
                f"{hint}Remove or rename it; the settings are: {', '.join(known)}.",
            )
        default = getattr(defaults, key)
        accepted = _accepted(key, value, default)
        if accepted is not None:
            # A secret is never echoed: a mistyped value may still be the real key.
            shown = "" if key in _SECRET_KEYS else f" = {value!r}"
            fix = (
                f"Fix it in {path}, or delete the line to use the default "
                f"({_dump_toml({key: default}).strip()})."
            )
            if key == "engine_host":
                # The other lines still describe the tunnel; `--local` resets them.
                fix = f"Fix it in {path}, or remove the line and then run `lepika connect --local`."
            raise FriendlyError(f"Setting `{key}`{shown} must be {accepted}.", fix)
        if key == "schema_version" and isinstance(value, int) and value > SCHEMA_VERSION:
            raise FriendlyError(
                f"{path} was written by a newer LePika "
                f"(schema {value}; this version reads {SCHEMA_VERSION}).",
                "Upgrade LePika: `uv tool upgrade lepika`.",
            )
    # Upgraded in memory, so `save` writes the current schema: an older number beside
    # a key it never had would have an older LePika call that key unknown instead of
    # saying to upgrade. Read at call time, not from the dataclass default.
    # A TOML array arrives as a list; the frozen Config holds it as a tuple.
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    cfg = Config(**{**values, "schema_version": SCHEMA_VERSION})  # type: ignore[arg-type]
    if not cfg.engine_host:
        return cfg
    _check_hosted(cfg, path)
    # `link_port` decides the URL, so the two cannot disagree.
    return with_hosted_engine(cfg, cfg.engine_host)


def load() -> Config:
    path = config_path()
    if not path.exists():
        return Config()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise FriendlyError(
            f"Your config file is corrupted: {path}",
            "Delete it and run `lepika` again — it will be recreated.",
        ) from exc
    return _validate(raw, path)
