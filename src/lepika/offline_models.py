"""The models OpenWebUI loads from disk in offline mode: fetched once, anonymously.

OFFLINE_MODE stops OpenWebUI from downloading anything, so the embedding model behind
document uploads, the auxiliary model, and the Whisper model behind voice input come
down here instead, with the `hf` CLI, into the caches `openwebui.cache_dirs` names.
"""

from __future__ import annotations

import fnmatch
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from lepika import hf, log, openwebui
from lepika.errors import FriendlyError
from lepika.system import System


@dataclass(frozen=True)
class OfflineModel:
    repo: str
    cache_var: str  # key into `openwebui.cache_dirs()`
    include: tuple[str, ...]  # the files its loader reads, as `hf download --include` globs


# The configs, tokenizer and safetensors weights sentence-transformers loads; a repo's
# ONNX, OpenVINO, TensorFlow and PyTorch twins of the same weights are never read.
_EMBEDDING = ("*.json", "*.txt", "model.safetensors", "1_Pooling/*")

OFFLINE_MODELS: tuple[OfflineModel, ...] = (
    # The embedding model privacy.py pins as RAG_EMBEDDING_MODEL: document uploads.
    OfflineModel(
        "sentence-transformers/all-MiniLM-L6-v2", "SENTENCE_TRANSFORMERS_HOME", _EMBEDDING
    ),
    # open_webui/routers/evaluations.py:51 loads it by name for the arena leaderboard.
    OfflineModel("TaylorAI/bge-micro-v2", "SENTENCE_TRANSFORMERS_HOME", _EMBEDDING),
    # WHISPER_MODEL=base: voice input. faster_whisper/utils.py:91 lists these patterns,
    # plus a preprocessor_config.json this repo does not ship.
    OfflineModel(
        "Systran/faster-whisper-base",
        "WHISPER_MODEL_DIR",
        ("config.json", "model.bin", "tokenizer.json", "vocabulary.*"),
    ),
)

# What `lepika up` says, in either mode, when the models are still missing.
MISSING_WARNING = (
    "[yellow]Document uploads and voice input need models that aren't downloaded yet — "
    "run `lepika update` while online.[/yellow]"
)


def _repo_dir(cache: Path, repo: str) -> Path:
    """Where the hub cache keeps `repo`: `models--<org>--<name>`."""
    return cache / ("models--" + repo.replace("/", "--"))


def _cache(model: OfflineModel, data_dir: Path) -> Path:
    return openwebui.cache_dirs(data_dir)[model.cache_var]


def _snapshot(root: Path) -> Path | None:
    """The snapshot an offline lookup of `main` resolves to, through refs/main."""
    try:
        commit = (root / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return root / "snapshots" / commit if commit else None


def _files(snapshot: Path) -> list[str]:
    """Every file under a snapshot, as `hf` matches its include patterns against."""
    return [p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()]


def _present(model: OfflineModel, cache: Path) -> bool:
    """Every file the loader reads, and a match for every pattern: a download that
    stopped early leaves the snapshot without the files it had not reached yet."""
    snapshot = _snapshot(_repo_dir(cache, model.repo))
    if snapshot is None:
        return False
    files = _files(snapshot)
    return all(any(fnmatch.fnmatch(f, pattern) for f in files) for pattern in model.include)


def missing(data_dir: Path) -> list[OfflineModel]:
    """The models OpenWebUI would not find in its caches with the network off."""
    return [m for m in OFFLINE_MODELS if not _present(m, _cache(m, data_dir))]


def _drop_tree_listing(root: Path) -> None:
    # huggingface_hub keeps the repo's full file list beside a download, and an offline
    # lookup that names no patterns (OpenWebUI's get_model_path) then calls a snapshot
    # missing the other weight formats incomplete, and refuses it.
    shutil.rmtree(root / "trees", ignore_errors=True)


def fetch(data_dir: Path, *, sys: System) -> None:
    """Download every model, anonymously: `hf` skips the files it already holds."""
    logger = log.get_logger()
    for model in OFFLINE_MODELS:
        cache = _cache(model, data_dir)
        cache.mkdir(parents=True, exist_ok=True)
        includes = [arg for pattern in model.include for arg in ("--include", pattern)]
        cmd = [*hf.HF_CMD, "download", model.repo, "--cache-dir", str(cache), *includes]
        # Public repos: no token of the user's is sent, whatever the shell or an earlier
        # `hf auth login` holds.
        code, _tail = sys.stream(cmd, env=hf._env("", sys.environ))
        _drop_tree_listing(_repo_dir(cache, model.repo))
        if code != 0:
            logger.warning("offline_models.fetch", repo=model.repo, result="failed")
            raise FriendlyError(
                "Couldn't download the models OpenWebUI needs for document uploads and "
                "voice input.",
                "Check your internet connection and run `lepika update`.",
            )
        logger.info("offline_models.fetch", repo=model.repo, result="success")


def seed_from_default_cache(data_dir: Path, environ: Mapping[str, str]) -> None:
    """Copy a model an earlier OpenWebUI already downloaded into the default hub cache,
    so upgrading needs no download.

    Only the snapshot `main` names, and only the files OpenWebUI loads: the default
    cache holds every weight format of the repo, and its snapshot entries are symlinks
    into a blobs folder that is not copied, so the files themselves are.
    """
    default = hf.cache_dir(environ)
    for model in OFFLINE_MODELS:
        cache = _cache(model, data_dir)
        if _present(model, cache):
            continue
        source = _snapshot(_repo_dir(default, model.repo))
        if source is None or not source.is_dir():
            continue
        try:
            _copy_snapshot(model, source, _repo_dir(cache, model.repo))
        except OSError as exc:
            # A seed only saves a download: what it could not copy, `lepika update` fetches.
            log.get_logger().warning("offline_models.seed", repo=model.repo, error=str(exc))
            continue
        log.get_logger().info("offline_models.seed", repo=model.repo)


# Server mode: the same caches inside the OpenWebUI container, at the paths its image
# sets SENTENCE_TRANSFORMERS_HOME and WHISPER_MODEL_DIR to — in the named volume.
CONTAINER_CACHE = {
    "SENTENCE_TRANSFORMERS_HOME": "/app/backend/data/cache/embedding/models",
    "WHISPER_MODEL_DIR": "/app/backend/data/cache/whisper/models",
}
# What `container_check` exits with when a model is missing: neither 0 nor the 1 and 2
# of a python, or a container, that could not run the check at all.
CONTAINER_MISSING = 3

# `_present`, for the container's python: the same rule, so both modes agree on missing.
_CHECK = """
import fnmatch, pathlib, sys
def present(cache, repo, include):
    root = pathlib.Path(cache, "models--" + repo.replace("/", "--"))
    try:
        commit = (root / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return False
    if not commit:
        return False
    snapshot = root / "snapshots" / commit
    files = [p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()]
    return all(any(fnmatch.fnmatch(f, p) for f in files) for p in include)
sys.exit(0 if all(present(*m) for m in MODELS) else MISSING)
"""

# `fetch`, with the image's own huggingface_hub: token=False sends no token whatever the
# container holds, and the tree listing goes for the reason `_drop_tree_listing` gives.
_FETCH = """
import pathlib, shutil, sys
from huggingface_hub import snapshot_download
for cache, repo, include in MODELS:
    try:
        snapshot_download(repo, cache_dir=cache, allow_patterns=include, token=False)
    except Exception as exc:
        print(f"Couldn't download {repo}: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        root = pathlib.Path(cache, "models--" + repo.replace("/", "--"))
        shutil.rmtree(root / "trees", ignore_errors=True)
"""


def _container_models() -> str:
    """OFFLINE_MODELS as a python literal: LePika's own constants, never user input."""
    models = [(CONTAINER_CACHE[m.cache_var], m.repo, list(m.include)) for m in OFFLINE_MODELS]
    return f"MODELS = {models!r}\nMISSING = {CONTAINER_MISSING}\n"


def container_check() -> str:
    """A `python -c` program: exits 0 when the container holds every model, else
    CONTAINER_MISSING."""
    return _container_models() + _CHECK


def container_fetch() -> str:
    """A `python -c` program that downloads every model into the container's caches;
    exits 1 with the Hub's reason, not a traceback, when a download fails."""
    return _container_models() + _FETCH


def _copy_snapshot(model: OfflineModel, source: Path, target_root: Path) -> None:
    target = target_root / "snapshots" / source.name
    for relative in _files(source):
        if not any(fnmatch.fnmatch(relative, p) for p in model.include):
            continue
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target / relative)
    # Written last: a copy that stopped halfway names no snapshot, so it reads as missing.
    (target_root / "refs").mkdir(parents=True, exist_ok=True)
    (target_root / "refs" / "main").write_text(source.name, encoding="utf-8")
