"""Ollama's MLX bundle, and where Ollama keeps its files."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

from lepika import log
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.paths import ollama_dir
from lepika.system import System

MLX_BUNDLE = {
    "linux": "https://ollama.com/download/ollama-linux-amd64-mlx.tar.zst",
    "windows": "https://ollama.com/download/ollama-windows-amd64-mlx.zip",
}
_CUDA_VERSION = re.compile(r"CUDA Version:\s*(\d+)")


def recover_swap() -> None:
    """Put back LePika's own build when an update moved it aside and could put neither
    build in its place (`ollama._swap_in`): then only `ollama.old` holds it, and the
    next swap would delete that. Never raises: a build left aside is no worse off."""
    target = ollama_dir()
    old = target.with_name("ollama.old")
    if target.exists() or not (old / "ollama.exe").is_file():
        return
    try:
        old.rename(target)
    except OSError as exc:
        log.get_logger().warning("ollama.install.recover_failed", error=type(exc).__name__)
        return
    log.get_logger().info("ollama.install.recovered")


def _standalone(*, sys: System) -> str | None:
    """LePika's own Ollama on Windows (`ollama.install_windows`), when it is there."""
    if sys.platform() != "win32":
        return None
    recover_swap()
    exe = ollama_dir() / "ollama.exe"
    return str(exe) if exe.is_file() else None


def _desktop_dir(*, sys: System) -> Path | None:
    """Where the Ollama desktop app installs on Windows (OllamaSetup.exe's default)."""
    local = sys.environ.get("LOCALAPPDATA", "")
    if sys.platform() != "win32" or not local:
        return None
    return Path(local) / "Programs" / "Ollama"


def _desktop(*, sys: System) -> str | None:
    """The desktop app's ollama.exe, when it is installed. OllamaSetup.exe puts it on
    the PATH of shells opened after it ran, not of one already open."""
    home = _desktop_dir(sys=sys)
    exe = home / "ollama.exe" if home is not None else None
    return str(exe) if exe is not None and exe.is_file() else None


def ollama_path(*, sys: System) -> str | None:
    """The Ollama binary this machine runs, or None when there is none.

    The one on PATH comes first: an Ollama desktop app, a package manager's or the
    user's own install stays the one LePika uses. Then the desktop app where it
    installs, which a shell opened before it was installed has no PATH entry for. Only
    without either does LePika's own standalone build count, which is never on PATH.
    """
    return sys.which("ollama") or _desktop(sys=sys) or _standalone(sys=sys)


def desktop_build(*, sys: System) -> bool:
    """Is the Ollama this machine runs the Windows desktop app's?"""
    home = _desktop_dir(sys=sys)
    exe = ollama_path(sys=sys)
    if home is None or exe is None:
        return False
    # Windows paths compare without regard to case or slash direction.
    return os.path.normcase(str(Path(exe).parent)) == os.path.normcase(str(home))


def ollama_binary(*, sys: System) -> str:
    """The program every `ollama` command LePika runs starts with.

    The bare name while PATH has one, found by the OS exactly as before; the full path
    of the desktop app or of LePika's own build otherwise (`ollama_path`). Without any
    it stays the bare name, so a launch fails as "not installed" the way it always has.
    """
    if sys.which("ollama") is not None:
        return "ollama"
    return _desktop(sys=sys) or _standalone(sys=sys) or "ollama"


def own_build(*, sys: System) -> bool:
    """Is the Ollama this machine runs LePika's own Windows build?"""
    standalone = _standalone(sys=sys)
    return standalone is not None and ollama_binary(sys=sys) == standalone


def ollama_install_dir(os_name: str, *, sys: System) -> Path | None:
    """Where Ollama's `lib/ollama` lives: derived from the binary, as install.sh does.

    Linux: `/usr/local/bin/ollama` → `/usr/local` (`OLLAMA_INSTALL_DIR=$(dirname $BINDIR)`).
    Windows: `ollama.exe` sits next to `lib\\ollama`, in `%LOCALAPPDATA%\\Programs\\Ollama`
    for the desktop app and in `ollama_dir()` for LePika's own build — so the MLX
    bundle lands beside whichever one runs.
    """
    exe = ollama_path(sys=sys)
    if exe is None:
        return None
    binary = Path(exe).resolve()
    return binary.parent if os_name == "windows" else binary.parent.parent


# Where the official Linux install script points the systemd service's store — a
# system path, and frequently a different filesystem from the user's $HOME.
_SERVICE_STORE = Path("/usr/share/ollama/.ollama")


def ollama_store(*, sys: System) -> Path:
    """Where Ollama keeps the models it serves — the disk an import actually fills.

    Not the same disk as `~/.lepika` on a stock Linux service install, which is why
    the import's disk check asks both.
    """
    configured = sys.environ.get("OLLAMA_MODELS", "")
    if configured:
        return Path(configured)
    if _SERVICE_STORE.is_dir():
        return _SERVICE_STORE
    return Path.home() / ".ollama"


def mlx_present(install_dir: Path) -> bool:
    return (install_dir / "lib" / "ollama" / "mlx_cuda_v13").is_dir()


def cuda_major(*, sys: System) -> int:
    """The driver's CUDA major from `nvidia-smi`'s header; 0 when there is none."""
    try:
        # Bounded: a wedged driver makes `nvidia-smi` hang forever, and this is the
        # last question asked before a multi-gigabyte download. The timeout comes back
        # as a FriendlyError, which reads here as "no CUDA" — the refusal below.
        output = str(sys.run(["nvidia-smi"], check=False, log=False, timeout=15).stdout)
    except FriendlyError:
        return 0
    match = _CUDA_VERSION.search(output)
    return int(match.group(1)) if match else 0


def ensure_mlx(info: Machine, *, sys: System) -> None:
    """Make sure Ollama can run an imported (safetensors) model on this machine.

    macOS arm64 builds carry the MLX runner; Linux and Windows get it from a
    separate official bundle that neither install.sh nor OllamaSetup.exe installs.
    Only ever called on the import path — a GGUF user never downloads a gigabyte of
    CUDA libraries. No restart: the runner is a per-load subprocess that searches
    `lib/ollama` when it starts.
    """
    if info.os == "macos":
        return
    url = MLX_BUNDLE[info.os]
    install_dir = ollama_install_dir(info.os, sys=sys)
    if install_dir is None:
        # An engine can be answering while `which` still misses it: OllamaSetup.exe
        # puts the binary on the PATH of shells opened after it ran, not this one.
        # That is a stale PATH, not a broken install, and it has its own fix.
        raise FriendlyError(
            "Ollama is installed but not on your PATH yet.",
            "Close this terminal, open a new one, and try again.",
        )
    if not (install_dir / "lib" / "ollama").is_dir():
        # Name the directory that was probed: "not a standard install" is only
        # actionable if the user can see which path LePika looked at.
        raise FriendlyError(
            f"Ollama's MLX engine bundle is missing and {install_dir} is not a standard "
            "Ollama install.",
            f"Extract {url} over your Ollama install, then try again.",
        )
    # Where tar writes, and so what `can_write` has to probe below.
    runners = install_dir / "lib" / "ollama"
    if mlx_present(install_dir):
        return
    major = cuda_major(sys=sys)
    if major < 13:
        raise FriendlyError(
            "Ollama's MLX engine needs an NVIDIA driver with CUDA 13 or newer "
            f"(yours reports {major or 'none'}).",
            "Update the driver from https://www.nvidia.com/drivers, then try again.",
        )
    logger = log.get_logger()
    if info.os == "windows" and own_build(sys=sys):
        # LePika's own build: the bundle of the very release it runs, from that
        # release's tag and checked against its published checksums, as the build itself
        # was — not ollama.com's latest, which may be another release.
        from lepika import ollama  # here, not at the top: ollama imports this module

        ollama.install_mlx_bundle(install_dir, sys=sys)
        _check_installed(install_dir, url)
        return
    if info.os == "linux":
        if sys.which("zstd") is None:
            raise FriendlyError(
                "zstd is needed to unpack Ollama's MLX engine bundle.",
                "Install it (apt-get install zstd · dnf install zstd · pacman -S zstd) "
                "and try again.",
            )
        # The other two ends of the pipeline. A minimal container image has neither,
        # and `sh -c` would report only the exit status of the last stage — tar's.
        if sys.which("curl") is None or sys.which("tar") is None:
            raise FriendlyError(
                "Installing Ollama's MLX engine bundle needs curl and tar.",
                "Install them with your package manager (e.g. `sudo apt install curl tar`) "
                "and try again.",
            )
        # `lib/ollama`, not the install root: that is the directory tar writes into,
        # and it is the one whose permissions decide whether sudo is needed.
        sudo = "" if sys.can_write(runners) else "sudo "
        # Streamed, not captured: exactly how install.sh is run, so a sudo prompt shows —
        # and so a gigabyte of download can draw a progress bar (`-S` keeps curl's own
        # errors visible behind it).
        script = (
            f"curl -fSL --progress-bar {url} | zstd -d | "
            f"{sudo}tar -xf - -C {shlex.quote(str(install_dir))}"
        )
        cmd = ["sh", "-c", script]
    else:
        # An Ollama LePika did not install (the desktop app): ollama.com's bundle, which
        # LePika can't match to a release it never chose.
        # PowerShell quoting: inside single quotes only `'` is special, and doubling
        # it escapes it — so C:\Users\O'Brien survives as 'C:\Users\O''Brien'.
        dest = str(install_dir).replace("'", "''")
        script = (
            # Windows PowerShell 5.1 renders a progress bar per chunk, which costs
            # more than the download for a 1 GB file; -UseBasicParsing keeps it off
            # the Internet Explorer engine, which may not be configured at all.
            "$ProgressPreference = 'SilentlyContinue'; "
            "$t = Join-Path $env:TEMP 'ollama-mlx.zip'; "
            f"Invoke-WebRequest -UseBasicParsing -Uri '{url}' -OutFile $t; "
            f"Expand-Archive -Path $t -DestinationPath '{dest}' -Force; Remove-Item $t"
        )
        cmd = ["powershell", "-NoProfile", "-Command", script]
    # Safe to hand a shell: the script and the URL are constants, and the one
    # interpolated value — the binary's folder, never user input — is quoted for the
    # shell it goes to (`shlex.quote` for sh, `'` doubled for PowerShell).
    if sys.call(cmd) != 0:
        logger.warning("engine.mlx_install", dir=str(install_dir), result="failed")
        raise _install_failed(url, install_dir)
    _check_installed(install_dir, url)


def _install_failed(url: str, install_dir: Path) -> FriendlyError:
    return FriendlyError(
        "Installing Ollama's MLX engine bundle failed.",
        f"Extract {url} over {install_dir} yourself, then try again.",
    )


def _check_installed(install_dir: Path, url: str) -> None:
    """An installer that reported success is believed only once the runner is there."""
    logger = log.get_logger()
    if not mlx_present(install_dir):
        logger.warning("engine.mlx_install", dir=str(install_dir), result="failed")
        raise _install_failed(url, install_dir)
    logger.info("engine.mlx_install", dir=str(install_dir), result="success")
