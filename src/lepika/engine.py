"""Talk to an Ollama engine over HTTP — local, containerised, or remote with a key."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.resources
import json
import re
import tempfile
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Literal

from lepika import link, log, mlx, privacy
from lepika.errors import FriendlyError
from lepika.models import ModelRef
from lepika.system import Response, System
from lepika.ui import UI, ProgressFn

_TAGS_TIMEOUT = 5.0
_DELETE_TIMEOUT = 30.0
# A pull streams for as long as the download takes; only silence is a failure.
_PULL_IDLE_TIMEOUT = 300.0
_LOAD_TIMEOUT = 600  # a 27B read from disk into memory
_PROBE_TIMEOUT = 30.0  # a blob HEAD: a lookup, never a transfer
_REPORT_EVERY = 1 << 20

IMPORT_QUANT = "nvfp4"  # what Ollama's own MLX library builds use
IMPORT_QUANTS: tuple[str, ...] = ("nvfp4", "int4")  # what its MLX runner accepts for `-q`
IMPORT_MIN_VERSION = (0, 32, 0)  # the x/create rewrite: the Qwen3.5 nvfp4 corruption fix
MLX_HINT = (
    "Apple Silicon has it built in; on Linux/Windows LePika installs Ollama's MLX bundle "
    "before an import — if it is already installed, restart Ollama (`lepika down` then "
    "`lepika up`, or `sudo systemctl restart ollama`) and check that `nvidia-smi` reports "
    "CUDA 13 or newer."
)


class _Upload:
    """A file read for urllib in chunks: never held whole in memory.

    Progress is reported once per MiB sent, and at the end: http.client reads 8 KiB
    at a time, so reporting every read would redraw the bar millions of times.
    """

    def __init__(self, file: BinaryIO, size: int, report: ProgressFn) -> None:
        self.file = file
        self.size = size
        self.report = report
        self.sent = 0
        self.reported = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self.file.read(n)
        self.sent += len(chunk)
        if self.sent - self.reported >= _REPORT_EVERY or (not chunk and self.sent > self.reported):
            self.reported = self.sent
            self.report(self.sent, self.size)
        return chunk


def _request(
    url: str,
    path: str,
    key: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    *,
    upload: _Upload | None = None,
) -> urllib.request.Request:
    """One engine request: a JSON `body`, or a file `upload` streamed with its length."""
    data: bytes | _Upload | None = json.dumps(body).encode() if body is not None else upload
    request = urllib.request.Request(f"{url}{path}", data=data, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    if upload is not None:
        # Without a length urllib falls back to a chunked body.
        request.add_header("Content-Type", "application/octet-stream")
        request.add_header("Content-Length", str(upload.size))
    if key:
        # Unredirected: urllib copies ordinary headers onto a 30x hop, to any host.
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    return request


def _unreachable(url: str, managed: bool = True, host: str = "") -> FriendlyError:
    """`host`: the machine behind an SSH link, whose `url` is only this end of the tunnel."""
    if host:
        return link.engine_unreachable(host)
    if managed:
        fix = "Run `lepika up` to start it, or `lepika doctor` to see what's wrong."
    else:
        # `lepika up` never starts someone else's engine (rule 9): the only moves
        # from here are checking that box, reconnecting, or going local again.
        fix = (
            "Check that machine is up and `lepika expose` is still on there, then "
            f"`lepika connect {url}` again — or `lepika connect --local`."
        )
    return FriendlyError(f"Could not reach the engine at {url}.", fix)


def _rejected(url: str, host: str = "") -> FriendlyError:
    """A 401/403 is a key the engine refuses — `lepika up` cannot fix someone else's box."""
    if host:
        return link.engine_refused(host)
    return FriendlyError(
        f"The engine at {url} rejected the API key.",
        "Run `lepika expose --show` on that machine, then "
        f"`lepika connect {url}` here and paste the key when asked "
        "(scripts set LEPIKA_ENGINE_KEY).",
    )


def human_size(n_bytes: int) -> str:
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1000 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"  # pragma: no cover - the loop always returns


def _canonical(name: str) -> str:
    """`Qwen3` → `qwen3:latest`: the name Ollama actually stores for a ref.

    The tag is the `:` after the last `/`, so `hf.co/org/repo-GGUF` gets one and a
    port in a hostname never counts as one. Case goes too: `create` and `pull`
    lower-case the name, so an imported `Qwen/Qwen3.5-2B` is listed as
    `qwen/qwen3.5-2b` while the config still holds the repo as it was typed.
    """
    name = name.lower()
    _, _, tail = name.rpartition("/")
    if ":" in tail:
        return name
    return f"{name}:latest"


def same_model(a: str, b: str) -> bool:
    """Do two refs name the same Ollama model, tag or no tag?"""
    return _canonical(a) == _canonical(b)


def list_models(
    url: str, key: str = "", managed: bool = True, *, host: str = "", sys: System
) -> list[tuple[str, int]]:
    """Every installed model as `(name, size_bytes)`, from `GET /api/tags`."""
    # Parsing sits inside the guard on purpose: something that answers on the port
    # without speaking Ollama is a failure to reach the engine, not a traceback.
    try:
        with sys.open_url(_request(url, "/api/tags", key), timeout=_TAGS_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return [(str(m["name"]), int(m.get("size", 0))) for m in payload["models"]]
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise _rejected(url, host) from exc
        raise _unreachable(url, managed, host) from exc
    except Exception as exc:
        raise _unreachable(url, managed, host) from exc


def delete_model(
    url: str, name: str, key: str = "", managed: bool = True, *, host: str = "", sys: System
) -> None:
    """Remove one model from the engine via `DELETE /api/delete`."""
    request = _request(url, "/api/delete", key, "DELETE", {"model": name})
    try:
        with sys.open_url(request, timeout=_DELETE_TIMEOUT):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise FriendlyError(
                f"Model '{name}' is not installed.", "See `lepika model list` for what is."
            ) from exc
        if exc.code in (401, 403):
            raise _rejected(url, host) from exc
        raise _unreachable(url, managed, host) from exc
    except Exception as exc:
        raise _unreachable(url, managed, host) from exc
    log.get_logger().info("engine.delete", model=name, url=url)


class NotGGUF(FriendlyError):
    """Ollama refused an `hf.co/…` pull because the repo ships full weights.

    Its own class so the caller can fall through to an import instead of stopping:
    Ollama is the oracle for the format, not the repo's name.
    """


class PullRefused(FriendlyError):
    """The engine said no to an `hf.co/…` pull, for a reason other than the format.

    Ollama gives a gated, private and missing repo the same opaque error, so the
    caller asks the Hub which one it is: decided by the event, never its wording.
    """


def not_gguf(ref: ModelRef) -> NotGGUF:
    """The answer for a repo that ships only full weights, however that was learned.

    Ollama says so for a public repo; a restricted one is known from its file list.
    """
    repo = ref.raw.rpartition("/")[2].partition(":")[0]
    return NotGGUF(
        f"'{ref.raw}' ships full weights (safetensors), which Ollama cannot run.",
        f"Use a GGUF build of it instead — look for {repo}-GGUF on Hugging Face "
        f"and pass that, e.g. hf.co/<org>/{repo}-GGUF.",
    )


def _pull_failed(ref: ModelRef, detail: str, *, refused: bool = False) -> FriendlyError:
    if "not gguf" in detail.lower():
        # Ollama's refusal for a safetensors repo (`hf.co/Qwen/Qwen3.8-27B`): the
        # URL is right and the network is fine, so the generic hint would send the
        # user checking both. What they need is the GGUF build of the same model.
        return not_gguf(ref)
    kind = PullRefused if refused and ref.kind == "hf_gguf" else FriendlyError
    return kind(
        f"Failed to pull model '{ref.raw}': {detail}",
        "Check the model name/URL — e.g. qwen3:8b or hf.co/<org>/<repo>-GGUF — "
        "and your internet connection.",
    )


def pull_model(
    url: str,
    ref: ModelRef,
    key: str = "",
    managed: bool = True,
    *,
    host: str = "",
    sys: System,
    ui: UI,
) -> None:
    """Stream `POST /api/pull`, showing Ollama's per-layer progress as one bar."""
    logger = log.get_logger()
    logger.info("engine.pull", model=ref.raw, url=url)
    request = _request(url, "/api/pull", key, "POST", {"model": ref.raw, "stream": True})
    try:
        response = sys.open_url(request, timeout=_PULL_IDLE_TIMEOUT)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise _rejected(url, host) from exc
        raise _unreachable(url, managed, host) from exc
    except Exception as exc:
        raise _unreachable(url, managed, host) from exc
    finished = False
    # The whole stream is guarded, not just the opener: the timeout above governs
    # every subsequent read, so a stall, a dropped connection or a truncated JSON
    # line all surface here — mid-download, long after the request succeeded.
    try:
        with response, ui.progress(ref.raw) as report:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise _pull_failed(ref, str(event["error"]), refused=True)
                if "total" in event:
                    report(int(event.get("completed", 0)), int(event["total"]))
                if event.get("status") == "success":
                    finished = True
    except FriendlyError as exc:
        # The engine itself said no; its own message is already the detail.
        logger.warning("engine.pull", model=ref.raw, result=exc.problem)
        raise
    except Exception as exc:
        logger.warning("engine.pull", model=ref.raw, result=f"{type(exc).__name__}: {exc}")
        raise _pull_failed(ref, "the connection dropped mid-download") from exc
    if not finished:
        logger.warning("engine.pull", model=ref.raw, result="stream ended early")
        raise _pull_failed(ref, "the download ended before it completed")
    logger.info("engine.pull", model=ref.raw, result="success")


_CHUNK = 1 << 20


def _create_failed(name: str, detail: str) -> FriendlyError:
    return FriendlyError(
        f"Ollama could not build '{name}': {detail}",
        "Check `lepika doctor`, then run the same command again.",
    )


def _open(
    request: urllib.request.Request,
    url: str,
    lost: FriendlyError,
    *,
    host: str = "",
    sys: System,
    timeout: float = _PULL_IDLE_TIMEOUT,
) -> Response:
    """Open an engine request: a refused key is `_rejected`; no answer raises `lost`.

    An `HTTPError` other than 401/403 passes through for the caller to read.
    """
    try:
        return sys.open_url(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            exc.close()
            raise _rejected(url, host) from exc
        raise
    except Exception as exc:
        raise lost from exc


def _http_detail(exc: urllib.error.HTTPError) -> str:
    """Ollama's own `{"error": ...}` from an error answer, else its status."""
    with exc:
        try:
            error = json.loads(exc.read().decode("utf-8", "replace")).get("error")
        except Exception:
            error = None
    return str(error) if error else f"HTTP {exc.code}"


def _sha256(file: Path, *, ui: UI) -> str:
    digest = hashlib.sha256()
    size = file.stat().st_size
    done = 0
    with ui.progress(f"Checking {file.name}") as report, file.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
            done += len(chunk)
            report(done, size)
    return digest.hexdigest()


def _ensure_blob(
    url: str,
    name: str,
    file: Path,
    key: str,
    lost: FriendlyError,
    *,
    host: str,
    sys: System,
    ui: UI,
) -> str:
    """Hash `file`, then upload it as blob `sha256:<hex>` unless the engine holds it.

    Returns the hex digest. A HEAD 404 is urllib's exception for "absent"; a HEAD
    that gets no answer raises `lost`.
    """
    digest = _sha256(file, ui=ui)
    path = f"/api/blobs/sha256:{digest}"
    try:
        head = _request(url, path, key, "HEAD")
        with _open(head, url, lost, host=host, sys=sys, timeout=_PROBE_TIMEOUT):
            return digest  # already there: a rerun never sends gigabytes twice
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code != 404:
                detail = f"the engine answered HTTP {exc.code} for {file.name}"
                raise _create_failed(name, detail) from exc
    size = file.stat().st_size
    cut = _create_failed(name, f"the upload of {file.name} was interrupted")
    with ui.progress(f"Uploading {file.name}") as report, file.open("rb") as f:
        request = _request(url, path, key, "POST", upload=_Upload(f, size, report))
        try:
            with _open(request, url, cut, host=host, sys=sys) as response:
                status = response.status
        except urllib.error.HTTPError as exc:
            with exc:
                status = exc.code
    if status not in (200, 201):
        raise _create_failed(name, f"the engine refused {file.name} (HTTP {status})")
    return digest


def create_from_gguf(
    url: str,
    name: str,
    files: Sequence[Path],
    key: str = "",
    managed: bool = True,
    *,
    host: str = "",
    sys: System,
    ui: UI,
) -> None:
    """Build model `name` from local GGUF files: upload each blob, then `POST /api/create`."""
    logger = log.get_logger()
    logger.info("engine.create", model=name, url=url)
    try:
        blobs: dict[str, str] = {}
        # Only the first request can honestly say the engine is unreachable: once it
        # has answered, a lost connection is an interrupted build.
        for i, file in enumerate(files):
            lost = (
                _unreachable(url, managed, host)
                if i == 0
                else _create_failed(name, f"the check of {file.name} was interrupted")
            )
            digest = _ensure_blob(url, name, file, key, lost, host=host, sys=sys, ui=ui)
            blobs[file.name] = f"sha256:{digest}"
        body = {"model": name, "files": blobs, "stream": True}
        cut = _create_failed(name, "the build was interrupted")
        try:
            response = _open(
                _request(url, "/api/create", key, "POST", body), url, cut, host=host, sys=sys
            )
        except urllib.error.HTTPError as exc:
            # Ollama refuses a bad name or files map with a 400 and a JSON reason.
            raise _create_failed(name, _http_detail(exc)) from exc
        _read_create(name, response)
    except FriendlyError as exc:
        logger.warning("engine.create", model=name, result=exc.problem)
        raise
    logger.info("engine.create", model=name, result="success")


def _read_create(name: str, response: Response) -> None:
    """Consume `/api/create`'s JSON lines, as `pull_model` does `/api/pull`'s."""
    finished = False
    # The whole stream is guarded: the timeout governs every read, so a stall or a
    # truncated line surfaces here, long after the request succeeded.
    try:
        with response:
            for raw_line in response:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise _create_failed(name, str(event["error"]))
                if event.get("status") == "success":
                    finished = True
    except FriendlyError:
        raise
    except Exception as exc:
        raise _create_failed(name, "the connection dropped mid-build") from exc
    if not finished:
        raise _create_failed(name, "the build ended before it completed")


def version(url: str, key: str = "", *, sys: System) -> str:
    """`GET /api/version` — a probe, so nothing is logged."""
    try:
        with sys.open_url(_request(url, "/api/version", key), timeout=_TAGS_TIMEOUT) as r:
            return str(json.loads(r.read().decode("utf-8"))["version"])
    except Exception as exc:
        raise _unreachable(url, True) from exc


def cloud_answer(
    url: str, key: str = "", *, sys: System
) -> Literal["off", "on", "unknown", "refused"]:
    """What the engine says of its own cloud calls, from `GET /api/status`.

    Ollama answers `{"cloud": {"disabled": <bool>, "source": ...}}` (server/routes.go
    `StatusHandler`). Only that boolean decides "off" or "on": a 404 from an Ollama
    older than the endpoint, a timeout or a body of any other shape is "unknown", and
    a 401/403 is "refused" — a key-guarded engine, not an old one. A probe: nothing
    is logged.
    """
    try:
        with sys.open_url(_request(url, "/api/status", key), timeout=_TAGS_TIMEOUT) as r:
            payload = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return "refused" if exc.code in (401, 403) else "unknown"
    except Exception:
        return "unknown"
    cloud = payload.get("cloud") if isinstance(payload, dict) else None
    disabled = cloud.get("disabled") if isinstance(cloud, dict) else None
    if disabled is True:
        return "off"
    if disabled is False:
        return "on"
    return "unknown"


def cloud_status(url: str, key: str = "", *, sys: System) -> Literal["off", "on", "unknown"]:
    """`cloud_answer`, with a refused probe counted as "unknown": either way, we can't tell."""
    answer = cloud_answer(url, key, sys=sys)
    return "unknown" if answer == "refused" else answer


def show(url: str, name: str, key: str = "", *, sys: System) -> tuple[list[str], str] | None:
    """The model's capabilities and chat template, or None when the engine won't say.

    A diagnostic read after a successful pull: its failure must never fail the pull,
    so every error collapses to None rather than a FriendlyError.
    """
    request = _request(url, "/api/show", key, "POST", {"model": name})
    try:
        with sys.open_url(request, timeout=_TAGS_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
        caps = payload.get("capabilities") or []
        return [str(c) for c in caps], str(payload.get("template") or "")
    except Exception:
        return None


def chatml_tools_template() -> str:
    """The curated ChatML template with tool handling (Ollama's own qwen3 shape).

    Ships in-repo like models.toml: community GGUFs sometimes carry a stripped
    ChatML template with the tool blocks removed, and this is the replacement
    `retemplate` rebuilds them with.
    """
    resource = importlib.resources.files("lepika").joinpath("chatml_tools.gotmpl")
    try:
        return resource.read_text(encoding="utf-8")
    except OSError as exc:
        # Ships inside the package, so a miss means a damaged install — and the one
        # caller repairs a model after its pull already succeeded, where a raw
        # traceback would be the only thing the user sees go wrong.
        raise FriendlyError(
            "LePika's bundled ChatML template is missing from the install.",
            "Reinstall LePika (`uv tool install --force lepika`) to restore it.",
        ) from exc


def retemplate(
    url: str,
    name: str,
    template: str,
    key: str = "",  # nosec B107 — empty means "no key", not a credential
    *,
    sys: System,
) -> None:
    """Rebuild `name` in place with a different chat template; the weights are shared.

    `ollama create` from the model itself reuses every blob, so this is seconds and
    bytes, not a re-download. CLI-based like `import_model`, and for the same reason
    it never runs against a remote engine: the CLI cannot send that engine's key.
    """
    env = privacy.base_env("ollama", sys.environ)
    env["OLLAMA_HOST"] = url
    with tempfile.TemporaryDirectory(prefix="lepika-retemplate-") as tmp:
        modelfile = Path(tmp) / "Modelfile"
        modelfile.write_text(f'FROM {name}\nTEMPLATE """{template}"""\n', encoding="utf-8")
        code, tail = sys.stream(
            [mlx.ollama_binary(sys=sys), "create", name], env=env, cwd=Path(tmp)
        )
    logger = log.get_logger()
    if code != 0:
        logger.warning("engine.retemplate", model=name, result=tail)
        raise FriendlyError(
            f"Rebuilding the chat template of '{name}' failed.",
            "The model still works without tool calling; `lepika logs` has the details.",
        )
    logger.info("engine.retemplate", model=name, result="success")


def _version_tuple(text: str) -> tuple[int, ...]:
    """`0.32` → `(0, 32, 0)`. Padded, because a short tuple sorts below a long one:
    unpadded, `(0, 32) < (0, 32, 0)` is True and Ollama 0.32 would refuse itself."""
    parts = [int(part) for part in re.findall(r"\d+", text)[:3]]
    return tuple(parts + [0] * (3 - len(parts)))


def _runner_failed(name: str, detail: str) -> FriendlyError:
    if "mlx not available" in detail.lower():
        return FriendlyError(
            f"Ollama's MLX engine is missing, and '{name}' needs it to run.", MLX_HINT
        )
    return FriendlyError(
        f"Ollama could not load '{name}': {detail}",
        "Run `lepika logs` for the engine's reason, then `lepika doctor`.",
    )


def load_model(url: str, name: str, key: str = "", *, sys: System) -> None:
    """Load a model once so an import is only reported as ✓ when it actually runs.

    An empty prompt makes Ollama load the weights and return; a missing MLX runner
    or a broken artifact surfaces here, not in the user's first chat.
    """
    request = _request(url, "/api/generate", key, "POST", {"model": name, "prompt": ""})
    try:
        with sys.open_url(request, timeout=_LOAD_TIMEOUT):
            pass
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise _rejected(url) from exc
        try:
            detail = str(json.loads(exc.read().decode("utf-8")).get("error", exc.reason))
        except Exception:
            detail = str(exc.reason)
        raise _runner_failed(name, detail) from exc
    except Exception as exc:
        raise _unreachable(url, True) from exc


def _import_failed(name: str, tail: str, owned: bool) -> FriendlyError:
    low = tail.lower()
    repo = name.rpartition("/")[2]
    if "unsupported architecture" in low or "not a supported safetensors" in low:
        return FriendlyError(
            f"Ollama cannot import {name}'s architecture yet.",
            f"Use a GGUF build instead, e.g. hf.co/<org>/{repo}-GGUF — or `lepika update` "
            "for a newer Ollama.",
        )
    # Only LePika's own staging area is worth reassuring about: a retry there resumes a
    # download that is kept on purpose. A folder the user pointed at never went anywhere.
    kept = " (the download is kept)" if owned else ""
    return FriendlyError(
        f"Import of {name} failed.",
        f"Run the same command again{kept}; if it keeps failing, run `lepika doctor` and "
        "file an issue with the log.",
    )


@contextlib.contextmanager
def _staged(source: Path, owned: bool) -> Iterator[Path]:
    """The directory `ollama create` runs in — a Modelfile and nothing else is added.

    LePika's own download is staged in place (`FROM .`), which is the E2E-proven path.
    A folder the user pointed at is never written to, not even a file we would delete
    afterwards: the Modelfile goes in a temp directory and names the source absolutely.
    """
    if owned:
        # `FROM .` and nothing else: templates and parsers are Ollama's to detect.
        (source / "Modelfile").write_text("FROM .\n", encoding="utf-8")
        yield source
        return
    with tempfile.TemporaryDirectory(prefix="lepika-import-") as tmp:
        staging = Path(tmp)
        (staging / "Modelfile").write_text(f"FROM {source.resolve()}\n", encoding="utf-8")
        yield staging


def import_model(
    url: str,
    name: str,
    source: Path,
    key: str = "",
    quant: str | None = IMPORT_QUANT,
    owned: bool = True,
    *,
    sys: System,
) -> None:
    """`ollama create <name> --experimental -q <quant>` from a safetensors directory.

    `quant=None` imports the source as-is — the shape for weights that are already
    quantized, which `-q` would make Ollama refuse ("cannot requantize").

    The name is the ref itself: Ollama accepts `Qwen/Qwen3.8-27B` verbatim, so the
    config, `model list` and `same_model` need no mapping table — it only lower-cases
    what it stores, which is why `same_model` compares case-insensitively. `owned` says
    whose directory `source` is — LePika's staged download, or a folder the user pointed at.
    """
    have = version(url, key, sys=sys)
    if _version_tuple(have) < IMPORT_MIN_VERSION:
        raise FriendlyError(
            f"Importing full-weight repos needs Ollama 0.32 or newer (you have {have}).",
            "Run `lepika update`.",
        )
    env = privacy.base_env("ollama", sys.environ)
    env["OLLAMA_HOST"] = url  # the CLI talks to the engine LePika manages, not a default
    logger = log.get_logger()
    argv = [mlx.ollama_binary(sys=sys), "create", name, "--experimental"]
    if quant is not None:
        argv += ["-q", quant]
    with _staged(source, owned) as cwd:
        code, tail = sys.stream(argv, env=env, cwd=cwd)
    if code != 0:
        logger.warning("engine.import", model=name, quant=quant, source=str(source), result=tail)
        raise _import_failed(name, tail, owned)
    try:
        load_model(url, name, key, sys=sys)
    except FriendlyError as exc:
        # The build worked and the weights are on disk, but nothing can run them —
        # an attempt that leaves no line would look like it never happened.
        logger.warning(
            "engine.import", model=name, quant=quant, source=str(source), result=exc.problem
        )
        raise
    logger.info("engine.import", model=name, quant=quant, source=str(source), result="success")
