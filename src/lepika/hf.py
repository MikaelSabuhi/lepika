"""Hugging Face repos as a model source: the `hf` CLI, driven — never reimplemented."""

from __future__ import annotations

import fnmatch
import http.client
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lepika import gguf, log, paths, privacy
from lepika.config import Config
from lepika.errors import FriendlyError
from lepika.system import System
from lepika.ui import UI

# Same shape as OpenWebUI's `uv tool run`: pinned interpreter, named package.
HF_PYTHON = "3.12"
HF_CMD: tuple[str, ...] = (
    "uv",
    "tool",
    "run",
    "--python",
    HF_PYTHON,
    "--from",
    "huggingface_hub",
    "hf",
)

# Only the safetensors and their configs come down: GGUF/PyTorch twins of the same
# weights would double a download Ollama never reads.
EXCLUDES: tuple[str, ...] = ("*.gguf", "*.bin", "*.pth", "*.pt", "original/*", "consolidated*")

_PREFLIGHT_TIMEOUT = 120

_UNITS = {"K": 10**3, "M": 10**6, "G": 10**9, "T": 10**12}

# A repo id is `<org>/<repo>` and nothing else — it becomes a directory name.
_REPO_ID = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")


WHOAMI = "https://huggingface.co/api/whoami-v2"
_HUB = "https://huggingface.co"
_TOKENS = f"{_HUB}/settings/tokens"
_NOT_WEIGHTS = frozenset({"README.md", ".gitattributes"})


class GatedRepo(FriendlyError):
    """The repo is gated and no token was sent: the one case a typed token can fix."""


class LicenceNotAccepted(FriendlyError):
    """A valid token, but its owner has not accepted the repo's licence."""


class TokenRejected(FriendlyError):
    """The Hub says the token itself is not valid."""


class RepoMissing(FriendlyError):
    """No such repo, or a private one the request cannot see."""


class HubUnreachable(FriendlyError):
    """The Hub did not answer, so why the listing failed is unknown."""


def gated_repo(repo: str, *, terminal: bool = True) -> GatedRepo:
    """`terminal=False`: there is no echo-free prompt here, so the way in is HF_TOKEN."""
    problem = f"'{repo}' is gated on Hugging Face — it needs your access token."
    if not terminal:
        return GatedRepo(
            problem,
            f"Accept its licence at {_HUB}/{repo}, create a read token at {_TOKENS}, "
            "then set HF_TOKEN to it and run the same command again — there is no "
            "terminal here to type it privately.",
        )
    return GatedRepo(
        problem,
        f"Accept its licence at {_HUB}/{repo}, create a read token at {_TOKENS}, "
        "then run the same command and paste it (or set HF_TOKEN).",
    )


def licence_not_accepted(repo: str) -> LicenceNotAccepted:
    return LicenceNotAccepted(
        f"Your Hugging Face token can't download '{repo}' yet — its licence isn't accepted.",
        f"Open {_HUB}/{repo} signed in as the token's owner, accept it, then run the same command.",
    )


def token_rejected(*, from_env: bool, terminal: bool = True) -> TokenRejected:
    """`terminal=False`, as for `gated_repo`; a rejected HF_TOKEN reads the same either way."""
    if from_env:
        return TokenRejected(
            "Hugging Face rejected the token in HF_TOKEN.",
            f"Set HF_TOKEN to a valid read token ({_TOKENS}), or unset it to use the saved one.",
        )
    if not terminal:
        return TokenRejected(
            "Hugging Face rejected the token.",
            f"Create a new read token at {_TOKENS}, set HF_TOKEN to it and run the same "
            "command again — there is no terminal here to type it privately.",
        )
    return TokenRejected(
        "Hugging Face rejected the token.",
        f"Create a new read token at {_TOKENS} and paste it when asked, or set HF_TOKEN.",
    )


def repo_missing(repo: str, *, token_sent: bool) -> RepoMissing:
    if token_sent:
        return RepoMissing(
            f"'{repo}' is not on Hugging Face, or your token can't see it.",
            f"Check the spelling at {_HUB}/{repo}, and that the token's account has access.",
        )
    return RepoMissing(
        f"'{repo}' is not on Hugging Face, or it is private.",
        f"Check the spelling at {_HUB}/{repo}; for a private repo set HF_TOKEN "
        "to a token that can read it.",
    )


def hub_unreachable(repo: str) -> HubUnreachable:
    return HubUnreachable(
        f"Couldn't reach Hugging Face to check '{repo}'.",
        "Check your internet connection and try again.",
    )


@dataclass(frozen=True)
class Preflight:
    files: tuple[str, ...]
    total_bytes: int
    # What the download leaves under `~/.lepika/hf`: `--dry-run` lists the whole repo
    # (so `has_gguf` can see a .gguf), but EXCLUDES keeps the twins off the disk, and
    # sizing by `total_bytes` would double-count a repo that ships both. Not the same
    # as bytes off the network — a file `hf` already holds is copied out of its hub
    # cache, which costs no download and the same disk.
    download_bytes: int

    @property
    def has_safetensors(self) -> bool:
        return any(f.lower().endswith(".safetensors") for f in self.files)

    @property
    def has_gguf(self) -> bool:
        return any(f.lower().endswith(".gguf") for f in self.files)


def check_repo(repo: str) -> None:
    """Refuse anything that is not a plain `<org>/<repo>`.

    The id becomes a directory under `~/.lepika/hf`, so an unchecked `../../x` would
    escape LePika's home. Guarded at both entry points rather than at the path join.
    """
    if not _REPO_ID.fullmatch(repo) or any(s in {".", ".."} for s in repo.split("/")):
        raise FriendlyError(
            f"'{repo}' is not a Hugging Face repo id.",
            "Use <org>/<repo>, e.g. Qwen/Qwen3.8-27B.",
        )


def _excluded(name: str) -> bool:
    """Would `download`'s `--exclude` patterns skip this file? (`hf` matches by glob.)"""
    return any(fnmatch.fnmatch(name, pattern) for pattern in EXCLUDES)


def _parse_size(text: str) -> int:
    """`hf` prints human sizes in powers of 1000: `390.0`, `2.9K`, `4.5G`."""
    value = text.strip().upper()
    if value == "-":
        # What `hf` prints for a file it already holds in ~/.cache/huggingface. The
        # caller stats the cached copy; 0 is only the answer when it cannot find it.
        return 0
    unit = value[-1] if value and value[-1] in _UNITS else ""
    number = value[:-1] if unit else value
    return int(float(number) * _UNITS.get(unit, 1))


def cache_dir(environ: Mapping[str, str]) -> Path:
    """Where `huggingface_hub` keeps its download cache, resolved as the library does."""
    if hub := environ.get("HF_HUB_CACHE", "").strip():
        return Path(hub)
    if home := environ.get("HF_HOME", "").strip():
        return Path(home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _cached_size(repo: str, name: str, cache: Path) -> int:
    """Bytes of a file `hf` reported as `-`, read from the hub cache; 0 if it is not there.

    A download that costs no bytes still costs disk: `hf download --local-dir` copies
    the cached file into `~/.lepika/hf`, so it belongs in the estimate. The snapshot
    entry is a symlink into `blobs/`, which `stat()` follows. The first snapshot
    holding the file answers: this is an estimate, and two revisions of the same
    weights are the same size to within rounding.
    """
    if Path(name).is_absolute() or ".." in Path(name).parts:
        # Defence in depth: the name comes from `hf`'s own JSON, but a size estimate is
        # no reason to stat anything outside the cache directory we built the path from.
        return 0
    snapshots = cache / f"models--{repo.replace('/', '--')}" / "snapshots"
    try:
        revisions = sorted(snapshots.iterdir())
    except OSError:  # no cache, or nothing cached for this repo
        return 0
    for revision in revisions:
        try:
            return (revision / name).stat().st_size
        except OSError:  # not in this snapshot, or a broken symlink
            continue
    return 0


def _size_of(repo: str, name: str, text: str, cache: Path) -> int:
    """One listing entry's size on disk, cached or not."""
    return _cached_size(repo, name, cache) if text.strip() == "-" else _parse_size(text)


def _env(token: str, environ: Mapping[str, str]) -> dict[str, str]:
    env = privacy.base_env("hf", environ)
    if token:
        # The child reads HF_TOKEN; the command line never carries it (rule 11).
        env["HF_TOKEN"] = token
        # huggingface_hub counts a token from the environment as implicit, so a shell
        # that sets this switch would silently block the one LePika hands over.
        env.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
    else:
        # Without one the request is anonymous: huggingface_hub would otherwise send
        # whatever token an earlier `hf auth login` left on this machine. B105: a
        # switch, not a credential.
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # nosec B105
    return env


def _parse_listing(stdout: str) -> list[dict[str, str]]:
    start = stdout.find("[")
    if start < 0:
        raise ValueError("no JSON array in hf output")
    listing: list[dict[str, str]] = json.loads(stdout[start:])
    return listing


def _status(request: urllib.request.Request, *, sys: System) -> int | None:
    """The HTTP status the Hub answers `request` with; None when it did not answer."""
    try:
        with sys.open_url(request, timeout=gguf.TIMEOUT) as response:
            return getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        return exc.code
    except (OSError, http.client.HTTPException):
        return None


def token_valid(token: str, *, sys: System) -> bool | None:
    """Does the Hub accept the token at all? False only on a 401; None if it can't say.

    Asked of whoami-v2: the model API answers a gated repo's metadata with 200 even
    to an invalid token, so it cannot tell a bad token from a missing licence.
    """
    request = urllib.request.Request(WHOAMI)
    gguf.bearer(request, token)
    status = _status(request, sys=sys)
    if status == 401:
        return False
    return True if status is not None and 200 <= status < 300 else None


def weight_file(files: Sequence[str]) -> str | None:
    """A file the licence locks: the first weights, else anything but the open README."""
    for name in files:
        if name.lower().endswith((".gguf", ".safetensors")):
            return name
    return next((name for name in files if name not in _NOT_WEIGHTS), None)


def _generic_failure(repo: str) -> FriendlyError:
    return FriendlyError(
        f"Could not list the files of '{repo}'.",
        "Check your internet connection and that `uv` works, then try again.",
    )


def _gated_with_token(repo: str, token: str, files: Sequence[str], *, sys: System) -> FriendlyError:
    """A valid token on a gated repo: HEAD one locked file to see if the licence is in.

    Never README.md — a gated repo serves it to anyone, so it proves nothing.
    """
    name = weight_file(files)
    if name is None:
        return licence_not_accepted(repo)
    url = f"{_HUB}/{repo}/resolve/main/{urllib.parse.quote(name)}"
    request = urllib.request.Request(url, method="HEAD")
    gguf.bearer(request, token)
    status = _status(request, sys=sys)
    if status is None:
        return hub_unreachable(repo)
    if status in (401, 403):
        return licence_not_accepted(repo)
    return _generic_failure(repo)


def _model_info(repo: str, token: str, *, sys: System) -> tuple[int | None, dict[str, Any]]:
    """The Hub model API's status for the repo, and its JSON body ({} on an error).

    Raises HubUnreachable when there is no usable answer.
    """
    try:
        with sys.open_url(gguf.hub_request(repo, token), timeout=gguf.TIMEOUT) as response:
            status = getattr(response, "status", None)
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, {}
    # Unreachable, timed out, a truncated or garbled reply (HTTPException is not an
    # OSError, and urllib re-raises it unwrapped), or a body that is not JSON.
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise hub_unreachable(repo) from exc
    return status, payload if isinstance(payload, dict) else {}


def restricted(repo: str, token: str, *, sys: System) -> bool:
    """Is the repo closed to an anonymous download — gated, private, or unseen?

    Asked anonymously whatever `token` is: the question is how the repo looks to
    everyone. A 401/404 is a missing or private repo; with a token that may be one
    it can see, so the token flow decides, and without one it is the answer.
    """
    status, payload = _model_info(repo, "", sys=sys)
    if status == 200:
        return bool(payload.get("gated")) or bool(payload.get("private"))
    if status in (401, 404):
        if token:
            return True
        raise repo_missing(repo, token_sent=False)
    return False


def needs_token(repo: str, *, sys: System) -> bool:
    """Does the repo refuse an anonymous download — gated, private, or unseen?

    Asked anonymously, for a download someone else makes (vLLM's): True means a token
    is worth handing over. A Hub that cannot say — no answer, a rate limit, a server
    error — is no reason to hand one over, and a token could not reach it either.
    """
    try:
        status, payload = _model_info(repo, "", sys=sys)
    except HubUnreachable:
        return False
    if status == 200:
        return bool(payload.get("gated")) or bool(payload.get("private"))
    # 404 too: the Hub's answer for a private repo it will not admit exists.
    return status in (401, 403, 404)


def _listing_failure(repo: str, token: str, *, sys: System) -> FriendlyError:
    """Why `hf` could not list the repo, asked of the Hub itself.

    `hf`'s error text changes between releases (2.4.0 says only "Access denied"), so
    structured answers decide. The model API first: 200 with `gated` set, or 403, is
    a gated repo; 401/404 is a repo that does not exist or is private (the Hub
    answers both alike so as not to reveal private ones). Without a token that is the
    whole answer. With one, whoami-v2 says whether the token is valid, and for a
    gated repo a HEAD of a weight file says whether its licence is accepted. Any other
    status is the generic failure; no answer at all is an unreachable Hub.
    """
    try:
        status, payload = _model_info(repo, token, sys=sys)
    except HubUnreachable as exc:
        return exc
    gated = bool(payload.get("gated"))
    files: list[str] = []
    siblings = payload.get("siblings")
    if isinstance(siblings, list):
        files = [
            s["rfilename"]
            for s in siblings
            if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
        ]
    if (status == 200 and gated) or status == 403:
        if not token:
            return gated_repo(repo)
        if token_valid(token, sys=sys) is False:
            return token_rejected(from_env=_from_env(token, sys=sys))
        return _gated_with_token(repo, token, files, sys=sys)
    if status in (401, 404):
        if token and token_valid(token, sys=sys) is False:
            return token_rejected(from_env=_from_env(token, sys=sys))
        return repo_missing(repo, token_sent=bool(token))
    return _generic_failure(repo)


def _from_env(token: str, *, sys: System) -> bool:
    """Was this token HF_TOKEN's? `token_for` lets the environment win, stripped."""
    return sys.environ.get("HF_TOKEN", "").strip() == token


def preflight(
    repo: str,
    # B107: an empty default means "no token", not a credential — a real one
    # arrives from the caller and travels only in the child's environment.
    token: str = "",  # nosec B107
    *,
    sys: System,
) -> Preflight:
    """What the repo holds and how big it is, without downloading a byte.

    A pure read (`log=False`), and the one oracle for a bare `org/repo`: the file
    list says whether Ollama pulls it (GGUF) or LePika imports it (safetensors).
    A failed listing is classified by the Hub's own answer, not by `hf`'s wording.
    """
    check_repo(repo)
    result: subprocess.CompletedProcess[str] = sys.run(
        [*HF_CMD, "download", repo, "--dry-run", "--json"],
        check=False,
        log=False,
        env=_env(token, sys.environ),
        timeout=_PREFLIGHT_TIMEOUT,
    )
    if result.returncode != 0:
        raise _listing_failure(repo, token, sys=sys)
    try:
        entries = _parse_listing(result.stdout)
        cache = cache_dir(sys.environ)
        sized = [
            (str(e["file"]), _size_of(repo, str(e["file"]), str(e["size"]), cache)) for e in entries
        ]
        files = tuple(name for name, _size in sized)
        total = sum(size for _name, size in sized)
        wanted = sum(size for name, size in sized if not _excluded(name))
    except (ValueError, KeyError, TypeError) as exc:
        raise FriendlyError(
            f"Could not read the file list of '{repo}'.",
            "Run `uv tool upgrade huggingface_hub` and try again.",
        ) from exc
    return Preflight(files=files, total_bytes=total, download_bytes=wanted)


def download_dir(repo: str) -> Path:
    """`~/.lepika/hf/<org>/<repo>` — the staging area Ollama imports from."""
    check_repo(repo)
    return paths.hf_dir().joinpath(*repo.split("/"))


def load_config(source: Path) -> dict[str, Any]:
    """The repo's config.json as a dict; {} when absent or unreadable."""
    try:
        data = json.loads((source / "config.json").read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def quant_method(config_json: Mapping[str, Any]) -> str | None:
    """How already-quantized weights were quantized, or None for a raw checkpoint.

    Quantized safetensors declare themselves in config.json's `quantization_config`
    (e.g. `quant_method: "modelopt"` for NVFP4) — the one signal that decides whether
    `ollama create` gets a `-q` (it refuses to requantize) or imports the source bare.
    """
    qc = config_json.get("quantization_config")
    if not isinstance(qc, Mapping) or not qc:
        return None
    return str(qc.get("quant_method") or "unknown")


def fetch_config(
    repo: str,
    dest: Path,
    # B107: an empty default means "no token", not a credential — a real one
    # arrives from the caller and travels only in the child's environment.
    token: str = "",  # nosec B107
    *,
    sys: System,
) -> dict[str, Any]:
    """config.json alone, into the staging dir the full download will reuse.

    {} on any failure: the Hub not answering one small request must degrade to
    "unknown, treat as raw", never block an import that used to work.
    """
    check_repo(repo)
    dest.mkdir(parents=True, exist_ok=True)
    sys.run(
        [*HF_CMD, "download", repo, "config.json", "--local-dir", str(dest)],
        check=False,
        log=False,
        env=_env(token, sys.environ),
        timeout=_PREFLIGHT_TIMEOUT,
    )
    return load_config(dest)


def download(
    repo: str,
    dest: Path,
    # B107: an empty default means "no token", not a credential — a real one
    # arrives from the caller and travels only in the child's environment.
    token: str = "",  # nosec B107
    *,
    files: Sequence[str] = (),
    sys: System,
) -> None:
    """Fetch the weights, resumably: `hf` skips every file that is already complete.

    `files` names exactly what to fetch (one GGUF build); without it, the whole repo
    minus `EXCLUDES`.
    """
    dest.mkdir(parents=True, exist_ok=True)
    if files:
        cmd = [*HF_CMD, "download", repo, *files, "--local-dir", str(dest)]
    else:
        excludes = [arg for pattern in EXCLUDES for arg in ("--exclude", pattern)]
        cmd = [*HF_CMD, "download", repo, "--local-dir", str(dest), *excludes]
    code, _tail = sys.stream(cmd, env=_env(token, sys.environ))
    logger = log.get_logger()
    if code != 0:
        logger.warning("hf.download", repo=repo, dest=str(dest), result="failed")
        raise FriendlyError(
            f"Download of '{repo}' failed.",
            "Check your connection and run the same command again — it resumes where it stopped.",
        )
    logger.info("hf.download", repo=repo, dest=str(dest), result="success")


# Far more than any token: a bigger file at the login path is not one.
_TOKEN_FILE_LIMIT = 4096


def _login_token(environ: Mapping[str, str]) -> str:
    """The token `hf auth login` saved, found where huggingface_hub looks; "" if none.

    Read here, never by asking `hf auth token`: that would be one more child holding it.
    An empty, oversized or unreadable file, or anything but a regular file, is no token,
    never an error.
    """
    if path := environ.get("HF_TOKEN_PATH", "").strip():
        file = Path(path).expanduser()
    elif home := environ.get("HF_HOME", "").strip():
        file = Path(home).expanduser() / "token"
    elif cache := environ.get("XDG_CACHE_HOME", "").strip():
        file = Path(cache).expanduser() / "huggingface" / "token"
    else:
        file = Path.home() / ".cache" / "huggingface" / "token"
    try:
        # A regular file only: opening a named pipe would wait for a writer forever.
        if not file.is_file():
            return ""
        with file.open("rb") as handle:
            raw = handle.read(_TOKEN_FILE_LIMIT + 1)
        if len(raw) > _TOKEN_FILE_LIMIT:
            return ""  # not a token file; a token cut short would only be rejected
        return raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def _usable(token: str) -> str:
    """The token stripped, or "" when it could not be an HTTP header value.

    A space, a control character or anything outside ASCII would make http.client
    refuse the header with an error that quotes the value: such a token is never sent.
    """
    token = token.strip()
    return token if all("!" <= ch <= "~" for ch in token) else ""


def token_for(cfg: Config, *, sys: System) -> str:
    """HF_TOKEN from the environment wins, then the one saved in config.toml, then the
    one `hf auth login` left on this machine.

    All are stripped: `export HF_TOKEN=$(cat token.txt)` carries a trailing newline,
    which the Hub rejects as a malformed bearer token. One that still holds a space or
    a control character is skipped, as if it were not there. Only asked once the Hub
    has refused an anonymous request: a public repo never learns whose machine asked.
    """
    return (
        _usable(sys.environ.get("HF_TOKEN", ""))
        or _usable(cfg.hf_token)
        or _usable(_login_token(sys.environ))
    )


def ask_token(*, ui: UI) -> str | None:
    """Ask once — only when a token can help: a gated repo with none, or a saved
    token the Hub rejected. Public repos never see a prompt.

    Saves nothing: `acquire.preflight_with_token` saves a non-empty answer. Empty
    means the user has no token; the caller re-raises the error that asked. None
    means there is no terminal to type it privately, and nothing was read.
    """
    return ui.ask_secret("Hugging Face token for this repo (Enter to cancel)")
