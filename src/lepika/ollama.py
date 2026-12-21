"""The native Ollama: install, upgrade, its systemd unit, and supervising the process."""

from __future__ import annotations

import csv
import hashlib
import http.client
import ipaddress
import re
import shutil
import stat
import tempfile
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath

from lepika import engine, health, log, mlx, pids, privacy, ui
from lepika.config import DEFAULT_CONTEXT_LENGTH, DEFAULT_ENGINE_URL, Config, config_path
from lepika.detect import Machine
from lepika.errors import ISSUES_URL, CommandNotFound, FriendlyError
from lepika.paths import lepika_home, logs_dir, ollama_dir
from lepika.system import Response, System
from lepika.updates import UpdateStep, changed

# The official Linux installer, which both installs and upgrades in place. Downloaded
# in full before it runs: in `curl ... | sh` a failed download still exits 0 (the
# pipeline's status is `sh`'s, which ran an empty script). The optional first argument
# pins a version; it is `$1`, never spliced into the text, so it cannot inject shell.
OLLAMA_INSTALL_SCRIPT = (
    "s=$(curl -fsSL https://ollama.com/install.sh) || exit 1; "
    'printf \'%s\\n\' "$s" | OLLAMA_VERSION="${1:-${OLLAMA_VERSION:-}}" sh'
)


def install_command(version: str = "") -> list[str]:
    """The argv that runs the official installer, optionally pinned to `version`."""
    return ["sh", "-c", OLLAMA_INSTALL_SCRIPT, "sh", version]


# A systemd drop-in giving ollama.service OLLAMA_NO_CLOUD=1, written before the install
# script runs: the script's own `daemon-reload` reads it, so the unit's first start
# already has the cloud calls off, as does any later start by a user who enables it
# again. A fixed text with nothing spliced in, so `sh -c` runs no input. `umask 022`:
# sudo keeps the user's umask where it is stricter than its own, and a unit file is
# world-readable, as `systemctl cat` expects.
UNIT_DROPIN_SCRIPT = (
    "umask 022 && mkdir -p /etc/systemd/system/ollama.service.d && "
    "printf '%s\\n' '[Service]' 'Environment=OLLAMA_NO_CLOUD=1' "
    "> /etc/systemd/system/ollama.service.d/lepika-privacy.conf"
)


def _brew_env(*, sys: System) -> dict[str, str]:
    """The environment of a brew call that installs Ollama or asks whether it is current.

    The brew profile turns Homebrew's auto-update off, and with it the refresh of its
    formula data: `brew install` would take a stale Ollama and `brew outdated` would
    call one current for good. This one switch refreshes that data alone, without the
    git update of the taps (`HOMEBREW_FORCE_API_AUTO_UPDATE`, Homebrew's api.rb).
    """
    return privacy.base_env("brew", sys.environ) | {"HOMEBREW_FORCE_API_AUTO_UPDATE": "1"}


# systemctl(1) uses LSB codes: `is-active` 0 active, 3 not active, 4 no such unit;
# `is-enabled` 0 enabled, non-zero (1) disabled or masked, 4 no such unit. Anything
# else — systemctl on PATH with no systemd running it — is no answer at all.
_IS_ACTIVE_OK = (0, 3, 4)
_IS_ENABLED_OK = (0, 1, 4)
# What `is-enabled` prints (systemctl(1), "is-enabled output"). systemctl also folds
# errors such as a refused bus into exit 1, printing no state: then nothing was read.
_UNIT_FILE_STATES = frozenset(
    {
        "enabled",
        "enabled-runtime",
        "linked",
        "linked-runtime",
        "alias",
        "masked",
        "masked-runtime",
        "static",
        "indirect",
        "disabled",
        "generated",
        "transient",
        "bad",
        "not-found",
    }
)


_OLLAMA_VERSION = re.compile(r"version is (\S+)")

# A release as Ollama tags it and as `ollama --version` prints it. Anything else — a
# dev build's `0.0.0-g1234abc` — is not comparable, and then the installer runs.
_RELEASE = re.compile(r"v?(\d+)\.(\d+)\.(\d+)(?:-rc\.?(\d+))?")

# The install script downloads `ollama.com/download/ollama-linux-<arch>.tar.zst`, which
# redirects to GitHub's "latest" alias and from there to the tagged release. Only those
# two shapes are read; a redirect anywhere else is never asked.
_RELEASE_ARCH = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}
_RELEASES = "https://github.com/ollama/ollama/releases"
_LATEST_ALIAS = re.compile(r"https://github\.com/ollama/ollama/releases/latest/download/[^/?#]+")
_TAGGED_DOWNLOAD = re.compile(
    r"https://github\.com/ollama/ollama/releases/download/v([^/?#]+)/[^/?#]+"
)
_PROBE_TIMEOUT = 5.0
_OLLAMA_PORT = 11434  # where `ollama serve` listens unless told otherwise

# Ollama's standalone Windows build, one zip per platform (Windows names x64 "AMD64").
# It carries NVIDIA's CUDA runtime; AMD's ROCm runtime and the MLX engine are zips of
# their own, unpacked into the same folder. Every asset of a release is listed in its
# sha256sum.txt as `<sha256>  ./<asset>`.
_WINDOWS_ARCH = {"amd64": "amd64", "x86_64": "amd64", "arm64": "arm64", "aarch64": "arm64"}
_ROCM_ASSET = "ollama-windows-amd64-rocm.zip"
_MLX_ASSET = "ollama-windows-amd64-mlx.zip"
_CHECKSUM_LINE = re.compile(r"([0-9a-fA-F]{64})\s+\*?(?:\./)?(\S+)")
_DOWNLOAD_TIMEOUT = 60.0  # per read: a stalled download fails instead of hanging
_CHUNK = 1 << 20
# A drive letter ("C:", "c:/") opens a member onto another root, as "/" does.
_DRIVE = re.compile(r"[A-Za-z]:")
# Between tries to move the old build aside: about 10 s in all (`_move_aside`).
_SWAP_WAITS = (0.5, 1.0, 1.5, 2.0, 2.5, 2.5)


def _as_root(*argv: str, sys: System) -> list[str]:
    """`argv` run as root: through `sudo` unless LePika already is.

    A server whose root has a password may have no `sudo` at all — the Ollama install
    script supports that — and root needs none. Only a uid of exactly 0 skips it: a
    platform with no uid at all gets `sudo`, as it always has.
    """
    return list(argv) if sys.euid() == 0 else ["sudo", *argv]


def _systemctl(*args: str, sys: System) -> list[str]:
    """`systemctl` changing a system unit (`_as_root`)."""
    return _as_root("systemctl", *args, sys=sys)


def write_unit_dropin(*, sys: System) -> bool:
    """Write `UNIT_DROPIN_SCRIPT`'s drop-in for ollama.service; whether it was written.

    Nothing to do without systemd. Never raises: a drop-in that can't be written leaves
    a unit LePika disables right after the install, so it is logged, not fatal.
    Streamed, like the script: sudo may prompt, and then the script asks no more.
    """
    if sys.which("systemctl") is None:
        return False
    try:
        code = sys.call(_as_root("sh", "-c", UNIT_DROPIN_SCRIPT, sys=sys))
    except (FriendlyError, OSError) as exc:
        log.get_logger().warning("ollama.unit_dropin.failed", error=type(exc).__name__)
        return False
    if code != 0:
        log.get_logger().warning("ollama.unit_dropin.failed", code=code)
        return False
    return True


def install_ollama(info: Machine, *, sys: System) -> None:
    if info.os == "macos":
        if sys.which("brew") is not None:
            sys.run(["brew", "install", "ollama"], env=_brew_env(sys=sys))
        else:
            raise FriendlyError(
                "Ollama is not installed and Homebrew was not found.",
                "Install Ollama from https://ollama.com/download/mac then run `lepika` again.",
            )
    elif info.os == "linux":
        write_unit_dropin(sys=sys)
        # Streamed, not captured: the official script may prompt for sudo, and a
        # password prompt hidden behind captured output looks like a hang.
        code = sys.call(install_command())
        # The binary on PATH, not the exit code, is what says the install worked.
        # The script runs under `set -e`, and everything past the point where the
        # engine lands — its own comment calls it optional — is the systemd setup
        # LePika undoes on the next line anyway. On a box whose systemd is wedged
        # ("Reload daemon failed: Connection reset by peer") `systemctl enable`
        # aborts the script with a perfectly good engine already installed.
        if code != 0:
            if sys.which("ollama") is None:
                raise FriendlyError(
                    "Ollama installation failed.",
                    "See https://ollama.com/download/linux for manual install steps.",
                )
            log.get_logger().warning("ollama.install.optional_step_failed", code=code)
        # The script enables + starts a systemd ollama.service. LePika manages its
        # own `ollama serve` on every OS, so left enabled the unit crash-loops
        # against ours on port 11434 and, after a reboot, wins the port with an
        # empty model store (/usr/share/ollama/.ollama vs ~/.ollama). A distro
        # without systemd has nothing to disable. Streamed for the same reason as the
        # script; the outcome is deliberately ignored — a unit left running is a
        # nuisance, not a reason to fail an install whose engine is in place.
        if sys.which("systemctl") is not None:
            try:
                sys.call(_systemctl("disable", "--now", "ollama.service", sys=sys))
            except (FriendlyError, OSError):
                log.get_logger().warning("ollama.install.unit_disable_failed")
    else:  # windows
        # Never the desktop app (winget's Ollama.Ollama): it starts at login and asks
        # ollama.com for updates every hour, and nothing turns that off.
        install_windows(info, sys=sys)


def _windows_assets(info: Machine) -> list[str]:
    """The release zips a Windows install unpacks, the Ollama build itself first."""
    arch = _WINDOWS_ARCH.get(info.arch)
    if arch is None:
        raise FriendlyError(
            f"Ollama publishes no Windows build for {info.arch}.",
            "Install Ollama from https://ollama.com/download/windows, then run `lepika` again.",
        )
    assets = [f"ollama-windows-{arch}.zip"]
    if arch == "amd64":
        # `detect` names no AMD GPU: one reads as "none", like Intel graphics and a
        # CPU alone. The runtime ships separately, and without it an AMD GPU sits idle.
        if info.gpu == "none":
            assets.append(_ROCM_ASSET)
        # An update replaces the whole folder: an MLX engine installed into it
        # (`mlx.ensure_mlx`) comes along from the same release, or imported models stop loading.
        if mlx.mlx_present(ollama_dir()):
            assets.append(_MLX_ASSET)
    return assets


def _download_failed() -> FriendlyError:
    return FriendlyError(
        "Downloading Ollama from GitHub failed.",
        "Check your internet connection and free disk space, then try again.",
    )


def release_checksums(version: str, *, sys: System) -> dict[str, str]:
    """Release `version`'s published SHA-256 of each asset, by asset name."""
    request = urllib.request.Request(f"{_RELEASES}/download/v{version}/sha256sum.txt")
    try:
        with sys.open_url(request, timeout=_DOWNLOAD_TIMEOUT) as response:
            text = response.read().decode("utf-8", "replace")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise _download_failed() from exc
    found = (_CHECKSUM_LINE.fullmatch(line.strip()) for line in text.splitlines())
    return {m.group(2): m.group(1).lower() for m in found if m is not None}


def _content_length(response: Response) -> int | None:
    value = response.getheader("Content-Length")
    return int(value) if value and value.isdecimal() else None


def _download(url: str, asset: str, digest: str, *, sys: System) -> Path:
    """`url` streamed into a temp file beside `ollama_dir()`, hashed on the way; the file,
    once its SHA-256 is `digest`. Nothing is left behind when it is not, or on failure."""
    parent = ollama_dir().parent
    sha256 = hashlib.sha256()
    temp: Path | None = None

    def discard() -> None:
        if temp is not None:
            temp.unlink(missing_ok=True)

    try:
        with sys.open_url(urllib.request.Request(url), timeout=_DOWNLOAD_TIMEOUT) as response:
            size = _content_length(response)
            # The zip and what unpacks from it, about as large again, both on this disk.
            if size is not None and sys.disk_free(parent) < 2 * size:
                raise FriendlyError(
                    f"Installing Ollama needs about {2 * size / 1e9:.1f} GB free in {parent}.",
                    "Free up some disk space, then try again.",
                )
            with (
                tempfile.NamedTemporaryFile(
                    dir=parent, prefix=".ollama-", suffix=".zip", delete=False
                ) as handle,
                ui.REAL.progress(f"Downloading {asset}") as report,
            ):
                temp = Path(handle.name)
                done = 0
                while chunk := response.read(_CHUNK):
                    sha256.update(chunk)
                    handle.write(chunk)
                    done += len(chunk)
                    report(done, size or done)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        discard()
        raise _download_failed() from exc
    except BaseException:
        # Ctrl-C included: a partial zip is never left behind.
        discard()
        raise
    if temp is None or sha256.hexdigest() != digest:
        discard()
        log.get_logger().warning("ollama.install.checksum_mismatch", asset=asset)
        raise FriendlyError(
            f"The downloaded {asset} does not match the checksum Ollama published for it.",
            f"Nothing was installed. Try again; if it keeps happening, report it at {ISSUES_URL}.",
        )
    return temp


def _unsafe(member: zipfile.ZipInfo) -> bool:
    """Would this member land outside the folder it is unpacked into, or be a link?"""
    name = member.filename.replace("\\", "/")
    return (
        name.startswith("/")
        or _DRIVE.match(name) is not None
        or ".." in name.split("/")
        or stat.S_ISLNK(member.external_attr >> 16)
    )


def _unpack(archive: Path, into: Path) -> None:
    """Unpack `archive` into `into`, refusing it whole if any member is unsafe."""
    try:
        with zipfile.ZipFile(archive) as zipped:
            members = zipped.infolist()
            bad = next((m.filename for m in members if _unsafe(m)), None)
            if bad is not None:
                log.get_logger().warning("ollama.install.unsafe_member", member=bad)
                raise FriendlyError(
                    "Ollama's download holds a file that would be written outside its "
                    "folder, so nothing was installed.",
                    f"Report it at {ISSUES_URL}.",
                )
            zipped.extractall(into)
    except zipfile.BadZipFile as exc:
        raise FriendlyError(
            f"Ollama's download {archive.name} is not a zip archive LePika can read.",
            "Nothing was installed. Try again.",
        ) from exc
    except OSError as exc:
        raise FriendlyError(
            "Unpacking Ollama failed.", "Free up some disk space, then try again."
        ) from exc


def _move_aside(target: Path, old: Path, *, sys: System) -> None:
    """Rename `target` to `old`, retried for about 10 s. Windows lets go of a stopped
    ollama.exe's files (and its runners') a moment after the API stops answering, and
    a virus scanner can hold freshly written files briefly: one refusal is not final."""
    for wait in (*_SWAP_WAITS, None):
        try:
            target.rename(old)
            return
        except OSError:
            if wait is None:
                raise
            sys.sleep(wait)


def _swap_in(staging: Path, target: Path, *, sys: System) -> None:
    """Make `staging` the new `target`; the old one is kept until that has worked."""
    old = target.with_name("ollama.old")
    shutil.rmtree(old, ignore_errors=True)
    try:
        if target.exists():
            _move_aside(target, old, sys=sys)
        try:
            staging.rename(target)
        except OSError:
            if old.exists() and not target.exists():
                old.rename(target)
            raise
    except OSError as exc:
        raise FriendlyError(
            f"Ollama in {target} is in use, so it could not be replaced.",
            "Quit every running ollama.exe (Task Manager), then try again.",
        ) from exc
    shutil.rmtree(old, ignore_errors=True)


def install_windows(
    info: Machine,
    version: str = "",
    *,
    sys: System,
    before_swap: Callable[[], None] | None = None,
) -> None:
    """Install Ollama's standalone Windows build into `ollama_dir()`, or replace it.

    `version` is the release to install; empty, the latest is resolved once, and every
    zip and the checksum file come from that same tag, so they always match. Each zip
    is verified before it is unpacked, all into a staging folder that replaces
    `ollama_dir()` only once complete: a failed or interrupted install leaves what was
    there before. `before_swap` runs just before that, when only the swap is left.
    Anonymous: nothing of the user's goes with these downloads.
    """
    # An interrupted update may have left the only build moved aside, and the temp
    # zips of a download cut short: the first goes back, the rest go.
    mlx.recover_swap()
    for orphan in ollama_dir().parent.glob(".ollama-*.zip"):
        orphan.unlink(missing_ok=True)
    assets = _windows_assets(info)
    if not version:
        version = latest_release(assets[0], sys=sys) or ""
        if not version:
            raise FriendlyError(
                "Could not find Ollama's latest release on GitHub.",
                "Check your internet connection, then try again.",
            )
    checksums = release_checksums(version, sys=sys)
    target = ollama_dir()
    staging = target.with_name("ollama.staging")
    shutil.rmtree(staging, ignore_errors=True)
    try:
        for asset in assets:
            digest = checksums.get(asset)
            if digest is None:
                raise FriendlyError(
                    f"Ollama {version} publishes no checksum for {asset}, so it was not installed.",
                    f"Try again later; if it keeps happening, report it at {ISSUES_URL}.",
                )
            archive = _download(f"{_RELEASES}/download/v{version}/{asset}", asset, digest, sys=sys)
            try:
                _unpack(archive, staging)
            finally:
                archive.unlink(missing_ok=True)
        if not (staging / "ollama.exe").is_file():
            raise FriendlyError(
                f"Ollama {version}'s Windows download holds no ollama.exe.",
                f"Report it at {ISSUES_URL}.",
            )
        if before_swap is not None:
            before_swap()
        _swap_in(staging, target, sys=sys)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    log.get_logger().info("ollama.install.windows", version=version, assets=assets)


def install_mlx_bundle(into: Path, *, sys: System) -> None:
    """Unpack the MLX engine of the release LePika's own Windows build runs into `into`,
    downloaded and verified the way the build itself was (`install_windows`)."""
    found = _RELEASE.fullmatch(ollama_binary_version(sys=sys) or "")
    if found is None:
        raise FriendlyError(
            "LePika couldn't read which Ollama release it installed, so it can't fetch "
            "the MLX engine that matches it.",
            "Run `lepika update`, then try again.",
        )
    version = found.group(0).removeprefix("v")
    digest = release_checksums(version, sys=sys).get(_MLX_ASSET)
    if digest is None:
        raise FriendlyError(
            f"Ollama {version} publishes no checksum for {_MLX_ASSET}, so it was not installed.",
            f"Try again later; if it keeps happening, report it at {ISSUES_URL}.",
        )
    archive = _download(
        f"{_RELEASES}/download/v{version}/{_MLX_ASSET}", _MLX_ASSET, digest, sys=sys
    )
    try:
        _unpack(archive, into)
    finally:
        archive.unlink(missing_ok=True)


def _loopback_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """`host` as an address, when it is a loopback literal; None for anything else."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None  # a name, `localhost` included
    return ip if ip.is_loopback else None


def bind_address(url: str) -> str:
    """The `host:port` an engine LePika starts for `url` listens on: always loopback.

    Ollama checks no key of its own, so one that LePika starts is never reachable from
    the network, whatever host `engine_url` names.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname or "", parts.port or _OLLAMA_PORT
    except ValueError as exc:
        raise FriendlyError(
            "The engine address in config.toml is not a valid URL.",
            f'Set `engine_url` in {config_path()} to "{DEFAULT_ENGINE_URL}".',
        ) from exc
    ip = _loopback_ip(host)
    if ip is None:
        return f"127.0.0.1:{port}"
    return f"[{ip}]:{port}" if ip.version == 6 else f"{ip}:{port}"


def _check_startable(url: str) -> None:
    """Refuse to start an engine for a `url` it could never answer on: it listens on
    loopback only (`bind_address`), so the wait for it could only time out."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if parts.port and (host == "localhost" or _loopback_ip(host) is not None):
        return
    raise FriendlyError(
        f"engine_url ({url}) must be a loopback address with a port for an engine LePika starts.",
        f'Set engine_url = "{DEFAULT_ENGINE_URL}" in {config_path()}, or run '
        f"`lepika connect {url}` if another machine runs that engine.",
    )


def ollama_env(
    context_length: int, environ: Mapping[str, str], url: str = DEFAULT_ENGINE_URL
) -> dict[str, str]:
    """The environment `ollama serve` starts with: its privacy profile, plus the context
    length and the loopback address it listens on.

    Ollama has no config file; `OLLAMA_CONTEXT_LENGTH` is how its default context is
    set, and it defaults to 4096 — one pasted document over the limit on any model.
    A value already in the shell wins over config.toml, as `HF_TOKEN` does in Server
    mode: what the user just exported is the freshest intent they have.
    `OLLAMA_HOST` is the exception: a shell's `0.0.0.0` would open the engine to the
    network, so it always comes from `url`.
    """
    env = privacy.base_env("ollama", environ)
    env.setdefault("OLLAMA_CONTEXT_LENGTH", str(context_length))
    env["OLLAMA_HOST"] = bind_address(url)
    return env


def start_ollama(
    context_length: int = DEFAULT_CONTEXT_LENGTH,
    *,
    url: str = DEFAULT_ENGINE_URL,
    sys: System,
) -> None:
    env = ollama_env(context_length, sys.environ, url)  # refuses a malformed `url`
    _check_startable(url)
    try:
        pid = sys.spawn(
            [mlx.ollama_binary(sys=sys), "serve"], env=env, log=logs_dir() / "ollama.log"
        )
    except CommandNotFound as exc:
        raise FriendlyError(
            "Ollama is installed but not on your PATH yet.",
            "Close this terminal, open a new one, and run `lepika` again.",
        ) from exc
    # Recorded so a mode switch can tell the engine LePika started from one the
    # machine already ran: only a pid we wrote down is ever ours to stop.
    pids.record("ollama", pid)
    # And what it was started with: Ollama has no way to ask an idle engine its
    # context length, and `lepika down` leaves this one running, so the next `up`
    # can only tell a changed setting from this record.
    _context_record().write_text(env["OLLAMA_CONTEXT_LENGTH"])
    # Likewise its privacy settings: an engine started before they changed keeps the
    # old environment for as long as it runs.
    _privacy_record().write_text(privacy.fingerprint("ollama"))
    # And the address it listens on: an engine from before this record may have taken a
    # shell's OLLAMA_HOST, and be open to the network.
    _bind_record().write_text(env["OLLAMA_HOST"])


def _context_record() -> Path:
    return lepika_home() / "ollama.context"


def _privacy_record() -> Path:
    return lepika_home() / "ollama.privacy"


def _bind_record() -> Path:
    return lepika_home() / "ollama.bind"


def _process_listing(cmd: list[str], *, sys: System, timeout: float | None = None) -> str:
    """What `ps`/`tasklist` printed, or "" when it can't be read as text.

    log=False: a pure read, and a pid that is simply gone is not a failure. A
    non-English Windows writes `tasklist`'s piped output in its OEM code page (cp850
    in German, where "ausgeführt" holds 0x81) while Python decodes with the ANSI one
    (cp1252), which raises. Text we can't read names no process, so it is no match.
    """
    try:
        return str(sys.run(cmd, check=False, log=False, timeout=timeout).stdout)
    except ValueError:  # UnicodeDecodeError
        return ""


def _is_ollama_process(pid: int, os_name: str, *, sys: System) -> bool:
    """Does this pid belong to an Ollama, or has the number been recycled?

    `ollama.pid` outlives `lepika down`, which leaves the engine running on purpose,
    so it is the one pid file that routinely survives a reboot. By then the OS may
    have handed the number to a stranger while its own Ollama service answers on
    11434 — the API probe alone would approve signalling that stranger. A listing
    that can't be decoded proves nothing, so it is False: never signal on a guess.
    """
    if os_name == "windows":
        listed = _process_listing(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], sys=sys
        )
        return "ollama" in listed.lower()
    listed = _process_listing(["ps", "-p", str(pid), "-o", "comm="], sys=sys)
    # `comm=` is a bare name on Linux and a full path on macOS; both end in the binary.
    return PurePosixPath(listed.strip()).name.startswith("ollama")


_DESKTOP_APP_TIMEOUT = 20
# The app bundle's own executable. Its Contents/Resources/ollama is the server binary,
# which the `ollama` on PATH links to — so LePika's own engine can run from there too.
_MAC_APP_EXECUTABLE = "/Ollama.app/Contents/MacOS/"
_WINDOWS_APP_IMAGE = "ollama app.exe"  # MyAppExeName in Ollama's app/ollama.iss


def desktop_app_running(os_name: str, *, sys: System) -> bool:
    """Is Ollama's desktop app running? It checks ollama.com for updates every hour.

    Linux has no desktop app. A pure read: nothing is logged, and no match (or a
    listing that can't be decoded) is no app.
    """
    if os_name == "macos":
        listed = _process_listing(["ps", "-axo", "comm="], sys=sys, timeout=_DESKTOP_APP_TIMEOUT)
        return any(_MAC_APP_EXECUTABLE in line for line in listed.splitlines())
    if os_name == "windows":
        listed = _process_listing(
            ["tasklist", "/FI", f"IMAGENAME eq {_WINDOWS_APP_IMAGE}", "/FO", "CSV", "/NH"],
            sys=sys,
            timeout=_DESKTOP_APP_TIMEOUT,
        )
        # A match is a CSV row whose first field is the image name. No match is a
        # single "INFO: …" line, translated on a non-English Windows, so it is never
        # read for its words: it simply is not a row naming the app.
        rows = csv.reader(listed.splitlines())
        return any(row and row[0].strip().lower() == _WINDOWS_APP_IMAGE for row in rows)
    return False


def stop_ollama(
    os_name: str,
    url: str,
    key: str = "",
    attempts: int = 30,
    rerun: str = "lepika --mode server",
    *,
    sys: System,
) -> bool:
    """Stop the native Ollama LePika started — never one the machine already ran.

    Not part of `stop`: `lepika down` leaves the engine up on purpose, because it is
    a shared service. A mode switch has to reclaim port 11434, and `ensure_ollama`
    restarts it for a changed context length; `rerun` is the command each retries with.

    Three things must agree before anything is signalled: a pid file we wrote, an
    engine answering on `url`, and a process by that pid that really is an Ollama.
    """

    def answering() -> bool:
        return health.api_up(url, key=key, sys=sys)

    pid = pids.recorded("ollama")
    if pid is None:
        # No file: Homebrew, systemd, or the tray app started it — not ours, not our
        # business. A garbage or non-positive one is stale: clear it, stop nothing.
        pids.forget("ollama")
        return False
    if not answering() or not _is_ollama_process(pid, os_name, sys=sys):
        # Nothing is answering, or the pid is not an Ollama: either way the recorded
        # number is not our engine, and a stale pid file is never a licence to signal
        # it (rule 7).
        pids.forget("ollama")
        return False
    # The answer is not used: the wait below decides whether the engine stopped.
    pids.terminate(pid, os_name, sys=sys)
    # Signalled is not stopped: Ollama unloads its models on the way out, and the
    # caller's next move is a Server stack that wants port 11434. Counted in probes
    # like `wait_until_down`, because each pass also pays `api_up`'s own timeout.
    if health.wait_until(lambda: not answering(), attempts, sys=sys):
        pids.forget("ollama")
        return True
    # The pid file stays: it is the only record of which engine was ours, and a
    # retry that has lost it can never stop this process at all.
    raise FriendlyError(
        f"Ollama at {url} is still answering after {attempts} shutdown checks.",
        f'Stop it yourself (`pkill -f "ollama serve"`), then run `{rerun}` again.',
    )


def ensure_ollama(
    info: Machine,
    *,
    context_length: int,
    url: str = DEFAULT_ENGINE_URL,
    sys: System,
) -> bool:
    """Install Ollama if it is missing, and have an engine answering on `url`.

    True when an engine of ours was restarted because its privacy settings changed or
    it predates the loopback-only address, so the caller can say why the engine went
    away for a moment.
    """

    def answering() -> bool:
        return health.api_up(url, sys=sys)

    if mlx.ollama_path(sys=sys) is None:
        install_ollama(info, sys=sys)
    for_privacy_or_bind = False
    if answering():
        # Only an engine we started is ours to restart; any other keeps its own
        # setting and `context_note` says where it lives. A missing record is an
        # engine from before LePika set one at all: Ollama's 4096, not the config,
        # none of the privacy settings, and whatever address the shell gave it.
        env = ollama_env(context_length, sys.environ, url)
        if _launched_privacy() != privacy.fingerprint("ollama"):
            reason, wanted = "privacy", env["OLLAMA_CONTEXT_LENGTH"]
            for_privacy_or_bind = True
        elif not _bind_record().exists():
            # Missing only: a record of another address means `engine_url` has moved,
            # and what answers there is not the engine we started.
            reason, wanted = "bind", env["OLLAMA_HOST"]
            for_privacy_or_bind = True
        elif _launched_context() != env["OLLAMA_CONTEXT_LENGTH"]:
            reason, wanted = "context_length", env["OLLAMA_CONTEXT_LENGTH"]
        else:
            return False
        if not _ours(info.os, sys=sys):
            return False
        _check_startable(url)  # before the stop: never stop what cannot be started again
        log.get_logger().info("engine.restart", reason=reason, wanted=wanted)
        stop_ollama(info.os, url, rerun="lepika up", sys=sys)
    start_ollama(context_length=context_length, url=url, sys=sys)
    health.wait_for(answering, 30, "Ollama API", sys=sys)
    return for_privacy_or_bind


def _launched_context() -> str | None:
    record = _context_record()
    return record.read_text().strip() if record.exists() else None


def _launched_privacy() -> str | None:
    record = _privacy_record()
    return record.read_text().strip() if record.exists() else None


def _ours(os_name: str, *, sys: System) -> bool:
    """Did LePika start the Ollama that is running? A pid we wrote, still an Ollama."""
    pid = pids.recorded("ollama")
    return pid is not None and _is_ollama_process(pid, os_name, sys=sys)


def context_note(info: Machine, cfg: Config, *, sys: System) -> str | None:
    """One line for `lepika up` when the context length in config.toml cannot apply.

    `ensure_ollama` adopts an engine that already answers instead of starting one,
    so `OLLAMA_CONTEXT_LENGTH` never reaches it: the tray app on Windows, brew
    services, a `systemd` unit, or a user's own `ollama serve`. Ollama exposes no
    way to read an idle engine's context length, so this cannot check — it says
    where the setting lives on that engine. Quiet for the engine LePika itself
    started, which got the value at launch, and for a remote engine, which was
    never ours to configure. Asked before the stack starts: an engine answering on
    `engine_url` then is one `ensure_ollama` will adopt.
    """
    if not (cfg.mode == "express" and cfg.engine_managed):
        return None
    # No key: a managed engine takes none.
    if not health.api_up(cfg.engine_url, sys=sys):
        return None
    if _ours(info.os, sys=sys):
        return None
    if info.os == "windows":
        how = (
            "Ollama's tray icon → Settings → Context length, or a user environment "
            f"variable OLLAMA_CONTEXT_LENGTH={cfg.context_length} and restart Ollama"
        )
    else:
        how = f"quit Ollama and run `lepika up` again to start it with {cfg.context_length}"
    return (
        "Ollama was already running, so it keeps its own context length "
        f"(Ollama's default is 4096 tokens). To use {cfg.context_length}: {how}."
    )


def ollama_binary_version(*, sys: System) -> str | None:
    """The version of the `ollama` binary LePika runs, whether or not an engine is running.

    With an engine up it prints `ollama version is X`; without one, a warning ending
    `client version is X`. Both name the binary, which is the one this asks about.
    """
    try:
        result = sys.run([mlx.ollama_binary(sys=sys), "--version"], check=False, log=False)
    except FriendlyError:
        return None
    found = _OLLAMA_VERSION.findall(f"{result.stdout or ''}\n{result.stderr or ''}")
    return str(found[-1]) if found else None


def unit_state(*, sys: System) -> tuple[bool, bool] | None:
    """(enabled, active) of `ollama.service`, or None when systemd cannot say.

    Unknown is not "disabled": restoring from a guess would run `sudo systemctl` on a
    unit whose state nobody read.
    """
    if sys.which("systemctl") is None:
        return None
    unit = "ollama.service"
    # Not --quiet: the printed state is what tells "disabled" from "could not ask".
    enabled = sys.run(["systemctl", "is-enabled", unit], check=False, log=False, ok=_IS_ENABLED_OK)
    active = sys.run(
        ["systemctl", "is-active", "--quiet", unit], check=False, log=False, ok=_IS_ACTIVE_OK
    )
    read_enabled = enabled.returncode == 0 or (
        enabled.returncode in _IS_ENABLED_OK
        and str(enabled.stdout or "").strip() in _UNIT_FILE_STATES
    )
    if not read_enabled or active.returncode not in _IS_ACTIVE_OK:
        log.get_logger().warning(
            "ollama.update.unit_state_unknown",
            is_enabled=enabled.returncode,
            is_active=active.returncode,
        )
        return None
    return enabled.returncode == 0, active.returncode == 0


def _restore_unit(state: tuple[bool, bool] | None, *, sys: System) -> bool:
    """Put `ollama.service` back the way it was before the install script touched it.

    The script enables and starts the unit every time it runs. A unit the user ran
    before LePika stays exactly as they had it; one LePika disabled is disabled again.
    Returns whether the unit is back in its recorded state. Never raises: it runs
    while the installer's own error may be on its way out, and must not replace it.
    """
    if state is None:
        return True
    enabled, active = state
    if enabled and active:
        return True
    if enabled:
        verb = ["stop"]
    elif active:
        verb = ["disable"]
    else:
        # `--now` is the stop: one verb, so one sudo prompt.
        verb = ["disable", "--now"]
    # Streamed, like the script: sudo may prompt. A unit left running is a nuisance,
    # not a broken engine, so a restore that fails is reported, not raised.
    try:
        return sys.call(_systemctl(*verb, "ollama.service", sys=sys)) == 0
    except (FriendlyError, OSError) as exc:
        log.get_logger().warning("ollama.update.unit_restore_failed", error=str(exc))
        return False


def _release_key(version: str | None) -> tuple[int, int, int, int, int] | None:
    found = _RELEASE.fullmatch(version) if version else None
    if found is None:
        return None
    major, minor, patch, rc = found.groups()
    # A stable release outranks every release candidate of the same number.
    stage = (1, 0) if rc is None else (0, int(rc))
    return int(major), int(minor), int(patch), *stage


def release_due(installed: str | None, target: str | None) -> bool:
    """Should the installer run? Only a readable `installed` at or past `target` says no:
    an unknown version on either side runs it, and a newer preview is never downgraded."""
    have, want = _release_key(installed), _release_key(target)
    return have is None or want is None or have < want


def _host(url: str) -> str | None:
    """The host of `url`, or None: `urlsplit` raises on a malformed one ("https://[x")."""
    try:
        return urllib.parse.urlsplit(url).hostname
    except ValueError:
        return None


def latest_linux_release(arch: str, *, sys: System) -> str | None:
    """The release Ollama's install script would download for `arch`, or None.

    Read from the download's redirects, never followed (`System.head_location`): the
    request carries only the arch, which the script itself sends. Never raises — an
    unknown answer means the installer runs, as it always did.
    """

    archive = _RELEASE_ARCH.get(arch)
    if archive is None:
        _latest_unknown("arch", None)
        return None
    return _release_behind(f"https://ollama.com/download/ollama-linux-{archive}.tar.zst", sys=sys)


def latest_release(asset: str, *, sys: System) -> str | None:
    """The latest release of Ollama's `asset`, read from GitHub's `latest` alias for
    it, or None; as `latest_linux_release`, the redirect is read and never followed."""
    return _release_behind(f"{_RELEASES}/latest/download/{asset}", sys=sys)


def _latest_unknown(reason: str, host: str | None) -> None:
    # The host only: a redirect elsewhere can carry a session in its query.
    log.get_logger().info("ollama.update.latest_unknown", reason=reason, host=host)


def _release_behind(url: str, *, sys: System) -> str | None:
    """The release tag a download `url` redirects to, through at most GitHub's
    `latest` alias; None, logged, for any other answer. Never raises."""
    for _hop in range(2):
        host = _host(url)
        try:
            location = sys.head_location(url, timeout=_PROBE_TIMEOUT)
        except (OSError, http.client.HTTPException, ValueError) as exc:
            _latest_unknown(type(exc).__name__, host)
            return None
        if location is None:
            _latest_unknown("no_redirect", host)
            return None
        tagged = _TAGGED_DOWNLOAD.fullmatch(location)
        if tagged is not None:
            version = tagged.group(1)
            if _RELEASE.fullmatch(version) is None:
                _latest_unknown("unreadable_version", _host(location))
                return None
            return version
        if _LATEST_ALIAS.fullmatch(location) is None:
            _latest_unknown("unexpected_redirect", _host(location))
            return None
        url = location
    _latest_unknown("too_many_redirects", _host(url))
    return None


def _own_windows_build(info: Machine, *, sys: System) -> bool:
    """Is the Ollama in use LePika's own Windows build? Only that one LePika updates
    there; a desktop app or PATH install is left to update the way it was installed."""
    return info.os == "windows" and mlx.own_build(sys=sys)


def _update_target(info: Machine, *, sys: System) -> tuple[str | None, bool]:
    """The release `lepika update` aims for on Linux and for LePika's own Windows
    build, or None when it cannot say; and whether Ollama was asked, so only an
    unanswered question is reported."""
    if info.os == "windows":
        arch = _WINDOWS_ARCH.get(info.arch)
        if arch is None:
            return None, False
        return latest_release(f"ollama-windows-{arch}.zip", sys=sys), True
    # The install script reads both from the environment; a user who set them chose
    # the release, so nothing is asked. Nor for an arch Ollama ships no archive for.
    pinned = sys.environ.get("OLLAMA_VERSION")
    if pinned:
        return (pinned if _RELEASE.fullmatch(pinned) else None), False
    channel = sys.environ.get("OLLAMA_CHANNEL")
    if (channel and channel != "stable") or info.arch not in _RELEASE_ARCH:
        return None, False
    return latest_linux_release(info.arch, sys=sys), True


def upgrade_ollama(
    info: Machine,
    *,
    version: str = "",
    unit: tuple[bool, bool] | None = None,
    sys: System,
    before_swap: Callable[[], None] | None = None,
) -> None:
    """Upgrade the native Ollama in place, each OS through its own package manager.

    On Linux the install script re-enables and starts `ollama.service`; the caller
    puts the unit back (`_restore_unit`) whether or not the script succeeded.
    `version` pins the release the script installs there; empty, it takes the latest.
    `unit` is the unit's (enabled, active) as read before (`unit_state`), None when
    systemd could not say: it decides whether the unit gets `UNIT_DROPIN_SCRIPT`.
    LePika's own Windows build is downloaded again (`install_windows`, which runs
    `before_swap`); any other Windows Ollama is never touched.
    """
    if info.os == "macos":
        # No Homebrew means the Ollama.app installer, which updates itself.
        if sys.which("brew") is None:
            return
        # Asked first, so the upgrade itself can be checked. `outdated` names the
        # formula only when there is something to do — and then exits 1, as it does
        # for any outdated formula named on its command line: an answer, not a failure.
        env = _brew_env(sys=sys)
        outdated = sys.run(
            ["brew", "outdated", "--quiet", "ollama"], check=False, env=env, log=False, ok=(0, 1)
        )
        if "ollama" in str(outdated.stdout or "").split():
            sys.run(["brew", "upgrade", "ollama"], check=True, env=env)
    elif info.os == "linux":
        if unit == (True, True):
            # Enabled and running before: the user's own Ollama, which LePika asks
            # about once (`ollama_cloud.offer`) instead of changing it unasked.
            log.get_logger().info("ollama.unit_dropin.skipped", reason="user_service")
        else:
            # The unit LePika disabled, or one systemd could not describe: the script
            # enables and starts it again, so from now on it starts with the cloud
            # calls off, whichever state `_restore_unit` puts it back in.
            write_unit_dropin(sys=sys)
        # Streamed, not captured: the script may prompt for sudo. Pinned to the
        # release just compared, so a release published in between is not taken.
        if sys.call(install_command(version)) != 0:
            raise FriendlyError(
                "Ollama upgrade failed.",
                "See https://ollama.com/download/linux for manual install steps.",
            )
    elif _own_windows_build(info, sys=sys):
        install_windows(info, version, sys=sys, before_swap=before_swap)
    # Any other Windows Ollama is left alone: the desktop app updates itself, and
    # winget would run its installer again; one of the user's own is theirs to update.


def update(info: Machine, cfg: Config, *, sys: System) -> list[UpdateStep]:
    """The Ollama steps of `lepika update` in Express mode, for an engine LePika manages."""
    steps: list[UpdateStep] = []
    before = ollama_binary_version(sys=sys)
    target: str | None = None
    asked = False
    due = True
    own_windows = _own_windows_build(info, sys=sys)
    if info.os == "linux" or own_windows:
        # The script downloads Ollama in full (1-2 GB) and asks for sudo every time
        # it runs, and LePika's own Windows build is a 1.7 GB download: either runs
        # only for a newer release, or when that is unknown.
        target, asked = _update_target(info, sys=sys)
        due = release_due(before, target)
        if not due:
            log.get_logger().info("ollama.update.skipped", installed=before, target=target)
    elif info.os == "windows":
        # Not LePika's own build: nothing is installed over it (`upgrade_ollama`), and
        # only an engine of ours still on an older binary is restarted.
        due = False
    # Read before the install script runs: it re-enables and starts the unit. A
    # script that will not run changes nothing, so there is nothing to put back.
    systemd = due and info.os == "linux" and sys.which("systemctl") is not None
    unit = unit_state(sys=sys) if systemd else None
    step, restored = _update_ollama(
        info, cfg, unit, before, upgrade=due, version=target or "", sys=sys
    )
    if info.os == "windows" and not own_windows and step.outcome == "current":
        step = UpdateStep("Ollama", "note", _updates_itself(info, sys=sys))
    steps.append(step)
    if asked and target is None:
        steps.append(
            UpdateStep(
                "Ollama", "note", "could not check for a newer Ollama, so the installer ran anyway"
            )
        )
    if systemd and unit is None:
        # Left alone rather than restored from a guess: wrongly disabling a
        # user's own service is the worse mistake. But a unit the script just
        # enabled and started can contend for port 11434, so the user hears of it.
        steps.append(
            UpdateStep(
                "Ollama service",
                "note",
                "could not read ollama.service's state, so it was left as the installer "
                "set it — if Ollama misbehaves, run "
                "`systemctl disable --now ollama.service` as root",
            )
        )
    elif not restored:
        steps.append(
            UpdateStep(
                "Ollama service",
                "note",
                "could not put ollama.service back as it was — if Ollama misbehaves, "
                "run `systemctl disable --now ollama.service` as root",
            )
        )
    return steps


def _updates_itself(info: Machine, *, sys: System) -> str:
    """Who updates a Windows Ollama LePika did not install."""
    if desktop_app_running(info.os, sys=sys) or mlx.desktop_build(sys=sys):
        return "the Ollama desktop app updates itself"
    return "LePika didn't install this Ollama — update it the way you installed it"


def _restart_after_failed_swap(cfg: Config, *, sys: System) -> None:
    """Start the engine `lepika update` stopped. Never raises: the update's own failure
    is on its way out, and a start that fails too is logged, not put in its place. Any
    failure: a refused file is an OSError, not a FriendlyError. Its type only, as its
    text can name a path under the user's home."""
    try:
        start_ollama(context_length=cfg.context_length, url=cfg.engine_url, sys=sys)
        health.wait_for(lambda: health.api_up(cfg.engine_url, sys=sys), 30, "Ollama API", sys=sys)
    except Exception as exc:
        log.get_logger().warning("ollama.update.restart_failed", error=type(exc).__name__)


def _update_ollama(
    info: Machine,
    cfg: Config,
    unit: tuple[bool, bool] | None,
    before: str | None,
    *,
    upgrade: bool,
    version: str,
    sys: System,
) -> tuple[UpdateStep, bool]:
    """The Ollama step, and whether `ollama.service` is back as `unit` recorded it.

    `unit` is the unit's (enabled, active) as read before the upgrade (`unit_state`);
    None leaves it as the install script sets it — there is none, or its state could
    not be read. `before` is the binary's version as read then. Without `upgrade` the
    binary is left alone, and only an engine of ours still on an older build moves.
    """

    def answering() -> bool:
        return health.api_up(cfg.engine_url, key=cfg.engine_key, sys=sys)

    def running() -> str | None:
        """What the engine at the configured URL serves now, or None if it cannot say."""
        if not answering():
            return None
        try:
            return engine.version(cfg.engine_url, key=cfg.engine_key, sys=sys)
        except FriendlyError:
            # It answered a moment ago and not now, or not with JSON: unknown, and
            # not a reason to leave OpenWebUI un-upgraded.
            return None

    # Decided before anything changes: the upgrade may stop the process, and then
    # the pid file can no longer be vouched for by a running Ollama.
    ours_and_up = answering() and _ours(info.os, sys=sys)
    released = False

    def release_engine() -> None:
        """Windows cannot replace a folder whose ollama.exe runs. Stopped only once the
        new build is downloaded and verified, and started again below, like an engine
        an installer stopped."""
        nonlocal released
        if ours_and_up:
            _check_startable(cfg.engine_url)  # before the stop, as in `ensure_ollama`
            released = stop_ollama(
                info.os, cfg.engine_url, key=cfg.engine_key, rerun="lepika update", sys=sys
            )

    failure: FriendlyError | None = None
    restored = True
    if upgrade:
        try:
            upgrade_ollama(info, version=version, unit=unit, sys=sys, before_swap=release_engine)
        except FriendlyError as exc:
            failure = exc
        finally:
            # Before anything below starts an engine: a unit the script started holds
            # port 11434. `_restore_unit` never raises, so it cannot mask `failure`.
            restored = _restore_unit(unit, sys=sys)
    after = ollama_binary_version(sys=sys) if upgrade else before
    if failure is not None:
        # On Linux the binary, not the script's exit code, says whether the upgrade
        # happened: the script aborts on its optional systemd steps with the new
        # engine already in place — the same rule `install_ollama` follows.
        if info.os != "linux" or after == before:
            if released:
                # Stopped for a swap that never happened: the old build is still whole,
                # so the engine runs again from it and only the update has failed.
                _restart_after_failed_swap(cfg, sys=sys)
            raise failure
        log.get_logger().warning("ollama.update.optional_step_failed")
    if ours_and_up:
        start = False
        if not answering():
            if _ours(info.os, sys=sys):
                # Still an Ollama, just not answering (busy loading a model misses a
                # 1s probe). A second `ollama serve` would lose the port and overwrite
                # the pid file, the only record of which engine is ours.
                installed = f"installed {after}; " if after else ""
                return UpdateStep(
                    "Ollama",
                    "stale",
                    f"{installed}the running engine is not answering — "
                    "run `lepika update` again to restart it",
                ), restored
            # Really gone — the installer stopped it to replace it: ours, so the
            # command that stopped it brings it back.
            log.get_logger().info("engine.restart", reason="update", stopped_by="installer")
            start = True
        else:
            now = running()
            if now and after and now != after:
                _check_startable(cfg.engine_url)  # before the stop, as in `ensure_ollama`
                # The old binary keeps serving until its process is replaced.
                log.get_logger().info("engine.restart", reason="update", running=now, wanted=after)
                # Started again only once the stop is confirmed: a refused stop leaves
                # the old engine on the port, and a second one would fight it for it.
                start = stop_ollama(
                    info.os,
                    cfg.engine_url,
                    key=cfg.engine_key,
                    rerun="lepika update",
                    sys=sys,
                )
        if start:
            start_ollama(context_length=cfg.context_length, url=cfg.engine_url, sys=sys)
            health.wait_for(answering, 30, "Ollama API", sys=sys)
    serving = running()
    if serving and after and serving != after:
        # Ours when its stop was refused; otherwise whoever started it restarts it.
        return UpdateStep(
            "Ollama", "stale", f"running {serving}, installed {after} — restart Ollama to load it"
        ), restored
    if before != after:
        return UpdateStep("Ollama", "upgraded", changed(before, after)), restored
    return UpdateStep("Ollama", "current", after or ""), restored
