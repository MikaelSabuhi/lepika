"""Turning off the cloud calls of an Ollama that LePika did not start, once asked.

The Ollama LePika starts runs with OLLAMA_NO_CLOUD=1. One the user already runs (the
desktop app, a brew service, the systemd unit) keeps its own environment and contacts
ollama.com for cloud model suggestions. Ollama also reads `disable_ollama_cloud` from
`server.json` in the `.ollama` folder of the home directory of whoever runs the server
(envconfig/config.go `loadServerConfig`), so LePika asks once, and writes that file on
a yes. Ollama reads the file once and caches it (`ReloadServerConfig` is called only by
its tests), so the setting takes effect when that Ollama next restarts.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import stat
import urllib.parse
from pathlib import Path

from rich.markup import escape

from lepika import config, engine, fsio, log, ollama, privacy
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.paths import lepika_home
from lepika.system import System
from lepika.ui import UI, NoTerminal

# ollama.service runs as the `ollama` user. The official Linux installer creates its
# home at /usr/share/ollama; a distribution's package may put it elsewhere, so the user
# database is asked first, and this is the answer when it can't say.
SERVICE_HOME = Path("/usr/share/ollama")
_GETENT_TIMEOUT = 10.0
# What `cat` prints for a file that isn't there, in the C locale it is run in.
_MISSING = "No such file or directory"
_KEY = "disable_ollama_cloud"
# Ollama's own app writes the file this way (app/store/cloud_config.go).
_NEW_FILE_MODE = 0o644
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

QUESTION = (
    "Your Ollama contacts ollama.com every few hours (cloud model suggestions). Turn that off?"
)
DESKTOP_APP_NOTE = (
    "The Ollama desktop app also checks ollama.com for updates every hour; that can't be "
    "turned off — quit it and turn off 'Open at login' to stop it."
)
PENDING_LINE = "Ollama's cloud calls turn off when it next restarts."


def server_json_path(*, sys: System) -> tuple[Path, bool]:
    """The server.json the Ollama on this machine reads, and whether only root may write it.

    A running systemd `ollama.service` is the server: its user's file. Anything else
    (the desktop app, a brew service, the user's own `ollama serve`) runs as the user.
    """
    state = ollama.unit_state(sys=sys)
    if state is not None and state[1]:
        return _service_home(sys=sys) / ".ollama" / "server.json", True
    return Path.home() / ".ollama" / "server.json", False


def _service_home(*, sys: System) -> Path:
    """The `ollama` user's home: the sixth field of its `passwd` entry.

    A pure read, so nothing is logged; the user database may be a network one (LDAP),
    hence the timeout. No getent, no such user, or an answer that isn't an absolute
    path is the official installer's home.
    """
    try:
        found = sys.run(
            ["getent", "passwd", "ollama"],
            check=False,
            log=False,
            # 2: no such user (getent(1)), an answer rather than a failure.
            ok=(0, 2),
            timeout=_GETENT_TIMEOUT,
        )
    # ValueError: an entry that isn't UTF-8 text, which names no path LePika can write.
    except (FriendlyError, OSError, ValueError):
        return SERVICE_HOME
    lines = str(found.stdout or "").splitlines()
    fields = lines[0].split(":") if found.returncode == 0 and lines else []
    if len(fields) == 7 and fields[5].startswith("/"):
        return Path(fields[5])
    return SERVICE_HOME


def _text(path: Path) -> str:
    # The service's file is a Linux path, whichever OS the tests describing it run on:
    # one with no drive is written with `/`, as `str` already does on every POSIX system.
    return str(path) if path.drive else path.as_posix()


def shown(path: Path) -> str:
    """`path` as a fix hint names it: the user's own home as `~`, as Ollama's docs do."""
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return _text(path)


def _failed(path: Path) -> FriendlyError:
    return FriendlyError(
        "Couldn't turn off Ollama's cloud calls.",
        f'Add {{"{_KEY}": true}} to {_text(path)} and restart Ollama.',
    )


def _merged(text: str | None, path: Path) -> str | None:
    """The file's new text, or None when it already says so. A file that isn't a JSON
    object is never overwritten: it may hold settings this would throw away."""
    data: object = {}
    if text is not None and text.strip():
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise _failed(path) from exc
    if not isinstance(data, dict):
        raise _failed(path)
    if data.get(_KEY) is True:
        return None
    data[_KEY] = True
    # Indented like Ollama's own app writes it.
    return json.dumps(data, indent=2) + "\n"


def merge_disable(path: Path) -> None:
    """Set `disable_ollama_cloud` in `path`, keeping every other key and the file's mode.

    Atomic: the new text goes to a temp file beside it, which then replaces it. A file
    that is missing is created, with its folder. A symlink (a server.json kept with the
    user's dotfiles) is written through, so it stays a link.
    """
    real = Path(os.path.realpath(path))
    try:
        text: str | None = real.read_text(encoding="utf-8")
        mode = stat.S_IMODE(real.stat().st_mode)
    except FileNotFoundError:
        text, mode = None, _NEW_FILE_MODE
    content = _merged(text, path)
    if content is None:
        return
    real.parent.mkdir(parents=True, exist_ok=True)
    tmp = real.with_name(real.name + ".lepika.tmp")
    try:
        # O_BINARY: the text layer already writes the platform's line endings (fsio).
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        fd = os.open(tmp, flags, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        # The umask narrowed the mode `open` was given; the file's own is what stays.
        os.chmod(tmp, mode)
        os.replace(tmp, real)
    finally:
        # A read-only server.json gave the temp file its mode, and Windows deletes no
        # read-only file (nor replaces one, so this is the path a failure takes there).
        with contextlib.suppress(OSError):
            os.chmod(tmp, stat.S_IWRITE)
        tmp.unlink(missing_ok=True)


def _merge_as_root(path: Path, *, sys: System) -> None:
    """`merge_disable` for a file only root may write, every step an argv.

    Nothing happens for a service user whose home isn't there: `install -D` would
    create it, owned by root, and the Ollama that never reads the file there would stay
    "pending" for good. sudo is asked first, on the user's terminal. A `cat` that fails
    means the file is missing only when `cat` itself says so of this path, in the C
    locale: reading any other failure (sudo saying no, a file root can't read) as
    "missing" would write a fresh file over the settings in the real one. The file is
    read without logging what it holds, and the new text travels to `install` in a
    0600 temp file under ~/.lepika, which is gone once `install` has copied it.
    """
    target = _text(path)
    if not path.parent.parent.is_dir():
        raise _failed(path)
    if sys.euid() != 0 and sys.call(["sudo", "-v"]) != 0:
        raise _failed(path)
    cat = ollama._as_root("cat", target, sys=sys)
    # sudo passes LC_* through (its env_check list) to `cat`, and speaks C itself.
    env = privacy.base_env(privacy.component_for(cat), sys.environ) | {"LC_ALL": "C"}
    read = sys.run(cat, check=False, env=env, log=False, ok=(0, 1))
    if read.returncode == 0:
        text: str | None = str(read.stdout)
    elif f"{target}: {_MISSING}" in str(read.stderr or ""):
        # Said of this very path: sudo or the system may warn that some other file is
        # missing, and `cat` can still have failed for a reason of its own.
        text = None
    else:
        raise _failed(path)
    content = _merged(text, path)
    if content is None:
        return
    tmp = lepika_home() / "ollama-server.json.tmp"
    try:
        fsio.write_private(tmp, content)
        argv = ["install", "-o", "ollama", "-g", "ollama", "-m", "0644", "-D", str(tmp), target]
        code = sys.call(ollama._as_root(*argv, sys=sys))
    finally:
        tmp.unlink(missing_ok=True)
    if code != 0:
        raise _failed(path)


def _restart_line(info: Machine, needs_root: bool, desktop_app: bool, *, sys: System) -> str:
    """How whoever runs this Ollama restarts it."""
    if needs_root:
        return f"`{' '.join(ollama._as_root('systemctl', 'restart', 'ollama', sys=sys))}`"
    if desktop_app:
        where = "menu bar" if info.os == "macos" else "tray"
        return f"quit Ollama from the {where} and open it again"
    # `brew services start` writes this launch agent and `stop` removes it: a file to
    # look at, rather than a slow `brew services list`.
    agent = Path.home() / "Library" / "LaunchAgents" / "homebrew.mxcl.ollama.plist"
    if info.os == "macos" and agent.exists():
        return "`brew services restart ollama`"
    return "restart Ollama"


def _pending_record() -> Path:
    return lepika_home() / "ollama-cloud.pending"


def _is_local(url: str) -> bool:
    try:
        return urllib.parse.urlsplit(url).hostname in _LOCAL_HOSTS
    except ValueError:
        return False


def offer(info: Machine, cfg: Config, *, sys: System, ui: UI) -> Config:
    """Ask once to turn off the cloud calls of an Ollama on this machine LePika did not
    start, and do it on a yes. Returns `cfg`, with the decline when the answer was no.

    Never for an engine `lepika connect` named, nor LePika's own: that one already
    runs with OLLAMA_NO_CLOUD=1. Nothing is asked or written without a terminal.
    Never raises for a yes it can't carry out: that is one warning, and the start goes on.
    """
    if not (cfg.engine_managed and _is_local(cfg.engine_url)):
        return cfg
    if ollama._ours(info.os, sys=sys):
        return cfg
    status = engine.cloud_status(cfg.engine_url, cfg.engine_key, sys=sys)
    if status == "off":
        _pending_record().unlink(missing_ok=True)
        return cfg
    if status == "unknown":
        # Too old to say, or not answering: `lepika doctor` reports that.
        return cfg
    path, needs_root = server_json_path(sys=sys)
    if str(path) in cfg.ollama_cloud_declined:
        return cfg
    record = _pending_record()
    if record.exists() and record.read_text(encoding="utf-8").strip() == str(path):
        ui.say(f"[dim]{PENDING_LINE}[/dim]")
        return cfg
    if not ui.interactive():
        return cfg
    try:
        desktop_app = ollama.desktop_app_running(info.os, sys=sys)
    except FriendlyError:
        # A process listing that timed out says nothing either way, and never stops `up`.
        desktop_app = False
    if desktop_app:
        ui.say(DESKTOP_APP_NOTE)
    try:
        yes = ui.confirm(QUESTION, default=True, require_terminal=True)
    except NoTerminal:
        # EOF at the prompt: no answer, so nothing is written and nothing remembered.
        return cfg
    if not yes:
        config.record_ollama_cloud_declined(str(path))
        log.get_logger().info("ollama.cloud.declined", needs_root=needs_root)
        return dataclasses.replace(
            cfg, ollama_cloud_declined=(*cfg.ollama_cloud_declined, str(path))
        )
    try:
        if needs_root:
            _merge_as_root(path, sys=sys)
        else:
            merge_disable(path)
    # ValueError: a file, or `cat`'s output, that isn't UTF-8 text.
    except (OSError, ValueError, FriendlyError) as exc:
        # A warning, not a stop: the reused Ollama answers chats either way, so ending
        # the start protects nothing. No pending record and no decline, so the question
        # comes back next time. The error's type only: its text can quote the file.
        failed = _failed(path)
        log.get_logger().warning(
            "ollama.cloud.failed", needs_root=needs_root, error=type(exc).__name__
        )
        # soft_wrap: a long path is never folded in two, so it can be copied whole.
        ui.say(f"[yellow]{escape(failed.problem)} {escape(failed.fix)}[/yellow]", soft_wrap=True)
        return cfg
    record.write_text(str(path), encoding="utf-8")
    log.get_logger().info("ollama.cloud.disabled", needs_root=needs_root)
    restart = _restart_line(info, needs_root, desktop_app, sys=sys)
    ui.say(f"Done — it takes effect when Ollama restarts ({restart}).")
    return cfg
