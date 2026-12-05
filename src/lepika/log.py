"""One JSON-lines log for everything LePika does, with secrets redacted."""

from __future__ import annotations

import re
from collections.abc import MutableMapping
from typing import Any

import structlog

from lepika.fsio import open_private_append
from lepika.paths import logs_dir

LOG_FILE = "lepika.log"

# Any event key that looks like a credential is masked before it is rendered.
# The log is what users are asked to paste into issues; it must be safe to share.
_SECRET_KEYS = frozenset({"key", "api_key", "token", "hf_token", "engine_key", "password"})


def _redact(
    _logger: Any, _method: str, event: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    for name in _SECRET_KEYS & event.keys():
        event[name] = "***"
    return event


# Key names cannot catch text other programs wrote (a failed command's output, an
# exception message, a traceback), so values are also scrubbed by what a credential
# looks like. Twenty characters keeps ordinary names such as `hf_transfer` intact.
_HF_TOKEN = re.compile(r"hf_[A-Za-z0-9]{20,}")
# Credential-shaped (8+ token characters) so prose like "the bearer of news" survives.
_BEARER = re.compile(r"(Bearer[\s:]+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)
_PLAIN_SCALARS = (int, float, bool, type(None))


def scrub(text: str) -> str:
    """`text` with anything shaped like a Hugging Face token or a bearer credential masked."""
    return _BEARER.sub(r"\1***", _HF_TOKEN.sub("hf_***", text))


def _scrub_value(value: Any) -> Any:
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, list | tuple):
        return [_scrub_value(item) for item in value]
    if isinstance(value, dict):
        # A key can be text other programs wrote too, such as a header name or a path.
        return {
            scrub(key) if isinstance(key, str) else key: _scrub_value(item)
            for key, item in value.items()
        }
    if isinstance(value, _PLAIN_SCALARS):
        return value
    # Anything else (an exception object, a Path) would be rendered by its repr,
    # so scrub the repr that would have been written.
    return _scrub_value(repr(value))


def _scrub(_logger: Any, _method: str, event: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    for name, value in event.items():
        event[name] = _scrub_value(value)
    return event


def _write_line(line: str) -> None:
    # Opened per event, not cached: LEPIKA_HOME can change between calls (tests do
    # this on every test), and a long-lived handle would keep writing to the old file.
    # Private, because the log may hold what failed commands printed. Written as
    # bytes: one line ending on every OS, and no CRT translation.
    with open_private_append(logs_dir() / LOG_FILE) as handle:
        handle.write((line + "\n").encode("utf-8"))


class _FileLogger:
    """The sink structlog renders into: every level is one appended line."""

    def msg(self, message: str) -> None:
        _write_line(message)

    log = debug = info = warning = error = critical = msg


structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        _redact,
        _scrub,
        structlog.processors.JSONRenderer(),
    ],
    logger_factory=lambda *args: _FileLogger(),
    cache_logger_on_first_use=False,
)


def get_logger() -> Any:
    """A structlog logger bound to LePika's log file. Use `log.info("event", k=v)`."""
    return structlog.get_logger()
