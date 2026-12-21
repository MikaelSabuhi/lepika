"""Model references (3 shapes) and the curated model list."""

from __future__ import annotations

import dataclasses
import importlib.resources
import tomllib
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from lepika import log, paths
from lepika.errors import FriendlyError
from lepika.fsio import write_private
from lepika.system import System
from lepika.updates import UpdateStep

ModelKind = Literal["ollama", "hf_gguf", "hf_repo"]

# The `schema` a models.toml must declare for this LePika to read it. A published list
# with any other value was written for a different client and is not taken.
MODELS_SCHEMA = 1

CURATED_MODELS_URL = "https://raw.githubusercontent.com/MikaelSabuhi/lepika/main/models.toml"


@dataclass(frozen=True)
class ModelRef:
    raw: str
    kind: ModelKind


@dataclass(frozen=True)
class CuratedModel:
    name: str
    ref: str
    min_ram_gb: float
    notes: str = ""


_CURATED_FIELDS = {f.name for f in dataclasses.fields(CuratedModel)}


def _usable_entry(entry: dict[str, Any]) -> bool:
    """Is an entry complete, with types that won't blow up downstream?

    A quoted number (`min_ram_gb = "8"`) is a plausible typo that constructs fine
    and then raises deep inside `fitting`, far from the fallback here — so the
    types are checked at the boundary, not just the field names.
    """
    ram = entry.get("min_ram_gb")
    return (
        isinstance(entry.get("name"), str)
        and isinstance(entry.get("ref"), str)
        # bool is an int subclass; `min_ram_gb = true` is not a memory size.
        and isinstance(ram, int | float)
        and not isinstance(ram, bool)
        and isinstance(entry.get("notes", ""), str)
    )


_REF_EXAMPLES = (
    "Examples: qwen3:8b · hf.co/unsloth/gemma-3-4b-it-GGUF · meta-llama/Llama-3.3-70B-Instruct"
)


def no_terminal_to_choose() -> FriendlyError:
    """What choosing a model is with nobody to ask. There is no default to fall back on: a
    guess would download gigabytes nobody asked for."""
    return FriendlyError(
        "Choosing a model needs an answer, and there is no terminal to ask.",
        "Run `lepika` from an interactive terminal, or name the model: `lepika model add <model>`.",
    )


def parse_model_ref(raw: str) -> ModelRef:
    ref = raw.strip()
    if not ref:
        raise FriendlyError("Empty model reference.", _REF_EXAMPLES)
    # No real ref contains one, and the ref is written to config.toml and passed
    # to `ollama` as an argument: a pasted newline must not get that far.
    if any(ch < " " or ch == "\x7f" for ch in ref):
        raise FriendlyError("The model reference contains a control character.", _REF_EXAMPLES)
    for scheme in ("https://", "http://"):
        if ref.lower().startswith(scheme):
            ref = ref[len(scheme) :]
            break
    if ref.lower().startswith("huggingface.co/"):
        ref = "hf.co/" + ref[len("huggingface.co/") :]
    if ref.lower().startswith("hf.co/"):
        return ModelRef(raw=ref, kind="hf_gguf")
    if "/" in ref:
        return ModelRef(raw=ref, kind="hf_repo")
    return ModelRef(raw=ref, kind="ollama")


def _bundled_models_text() -> str:
    resource = importlib.resources.files("lepika").joinpath("models.toml")
    if resource.is_file():
        return resource.read_text(encoding="utf-8")
    # Editable/dev install: fall back to the repo-root copy.
    repo_root = Path(__file__).resolve().parents[2]
    return (repo_root / "models.toml").read_text(encoding="utf-8")


def _parse_curated(text: str) -> list[CuratedModel]:
    """Parse a models.toml, raising on anything this LePika can't offer as it is.

    Unknown keys are dropped, so a list a newer LePika published with additive fields
    still reads. Anything else wrong (another `schema`, a missing field, a quoted
    number, no models at all) rejects the whole file: a half-read list must never
    stand in for a whole one.
    """
    data = tomllib.loads(text)
    if data.get("schema") != MODELS_SCHEMA:
        raise ValueError(f"models.toml must declare `schema = {MODELS_SCHEMA}`")
    entries = data.get("models", [])
    if not isinstance(entries, list):
        raise TypeError("`models` must be an array of tables")
    curated: list[CuratedModel] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("each `models` entry must be a table")
        known = {k: v for k, v in entry.items() if k in _CURATED_FIELDS}
        if not _usable_entry(known):
            raise TypeError("each `models` entry needs a text name and ref and a number min_ram_gb")
        curated.append(CuratedModel(**known))
    if not curated:
        raise ValueError("models.toml lists no models")
    return curated


def _cached_models_path() -> Path:
    """The list `lepika update` last fetched. Not created by reading it: a dry run
    must not leave a home behind."""
    return paths.home_path() / "models.toml"


def load_curated(*, sys: System) -> list[CuratedModel]:
    """The curated list, from what is on this machine: the copy `lepika update`
    fetched when it reads, else the one that shipped. Never the network — the wizard
    runs this, and only `lepika update` contacts anyone for the list."""
    cached = _cached_models_path()
    if cached.is_file():
        try:
            return _parse_curated(cached.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            # Damaged on disk, or left by another LePika: the shipped list still works.
            # The error's type only — its text could quote the file.
            log.get_logger().warning("models.cache_ignored", reason=type(exc).__name__)
    return _parse_curated(_bundled_models_text())


# The published list is a few KB; anything past this is not one.
_MAX_LIST_BYTES = 1 << 20


def refresh_curated(*, sys: System) -> UpdateStep:
    """Fetch the published list for `lepika update`, and keep it when it reads.

    Never raises: the list is a convenience, and an update of the engine and the UI
    must not fail over it. A failure leaves the list LePika already has in place.
    """
    host = urllib.parse.urlsplit(CURATED_MODELS_URL).hostname
    try:
        request = urllib.request.Request(CURATED_MODELS_URL)
        # Closed once read, and read no further than a list could be: a host that
        # answers with something endless is not one to keep reading from.
        with sys.open_url(request, timeout=5) as response:
            body = response.read(_MAX_LIST_BYTES + 1)
    except Exception:
        return UpdateStep(
            "Model list",
            "note",
            f"couldn't fetch it from {host} — keeping the list you have; try again later",
        )
    try:
        if len(body) > _MAX_LIST_BYTES:
            raise ValueError("larger than any model list")
        text = body.decode("utf-8")
        fetched = _parse_curated(text)
    except (ValueError, TypeError):
        return UpdateStep(
            "Model list",
            "note",
            "the published list isn't one this LePika reads — keeping the list you have; "
            "upgrading LePika fixes this",
        )
    if fetched == _kept_list():
        return UpdateStep("Model list", "current")
    try:
        paths.lepika_home()  # created only now that there is something to keep
        write_private(_cached_models_path(), text)
    except OSError as exc:
        # The engine and the UI were upgraded before this: failing `update` here would
        # hide what they did. The error's type only — its text names the path.
        log.get_logger().warning("models.cache_unsaved", reason=type(exc).__name__)
        return UpdateStep("Model list", "note", "couldn't save it — keeping the list you have")
    return UpdateStep("Model list", "upgraded", f"{len(fetched)} models")


def _kept_list() -> list[CuratedModel] | None:
    """What a refresh compares against: the saved copy, else the shipped one. None when
    the saved copy is damaged, so the fetched list replaces it even if it matches the
    shipped one — left in place, it would be logged on every wizard run."""
    cached = _cached_models_path()
    if not cached.is_file():
        return _parse_curated(_bundled_models_text())
    try:
        return _parse_curated(cached.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None


def fitting(candidates: list[CuratedModel], ram_gb: float) -> list[CuratedModel]:
    return [m for m in candidates if m.min_ram_gb <= ram_gb]


def uses_vllm(ref_raw: str) -> bool:
    """Full-weight repos (`org/repo`) are served by vLLM; everything else by Ollama."""
    return bool(ref_raw.strip()) and parse_model_ref(ref_raw).kind == "hf_repo"
