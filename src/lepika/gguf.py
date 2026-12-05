"""GGUF builds of a Hugging Face repo: which quantizations exist, and which one fits."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Literal

from lepika.system import System

# The quantization is the tail of the file stem, read the way the Hub reads it when it
# resolves `hf.co/<org>/<repo>:<TAG>` for Ollama — so the tag shown is the tag pulled.
# `UD-` is Unsloth's dynamic-quant prefix and part of the tag.
_QUANT = re.compile(
    r"(?:^|[-.])((?:UD-)?(?:IQ\d+_[A-Z0-9]+|Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_[A-Z0-9]+)?))$",
    re.IGNORECASE,
)
_SHARD = re.compile(r"-\d{5}-of-\d{5}$")
# What Ollama accepts as a tag; a stem outside it would make a pull fail on its name.
_TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}")
# Not chat models: vision projectors, importance matrices, speculative-decoding drafts.
_SKIP_PREFIXES = ("mmproj", "imatrix", "mtp-")
_UNQUANTIZED = frozenset({"BF16", "F16", "F32"})

HUB_API = "https://huggingface.co/api/models"
TIMEOUT = 5


class Unavailable(Exception):
    """The Hub did not answer, or answered something that is not a file list.

    `status` is the HTTP status of a refusal; None when there was no answer, or one
    that was not a listing.
    """

    def __init__(self, reason: str, *, status: int | None = None) -> None:
        super().__init__(reason)
        self.status = status


# What the Hub answers a request it would serve to the right token: 401/403 to a
# gated or private repo, and 404 to a private one it will not admit exists.
_REFUSED = frozenset({401, 403, 404})


@dataclass(frozen=True)
class Build:
    quant: str
    size_bytes: int
    # Repo-relative paths that make up the build, shards in order.
    files: tuple[str, ...] = field(default=(), compare=False)

    @property
    def size_gb(self) -> float:
        return self.size_bytes / 1e9

    @property
    def quantized(self) -> bool:
        return self.quant.upper() not in _UNQUANTIZED


def parse_builds(payload: Any) -> list[Build]:
    """Every GGUF build in a Hub model listing — shards summed, one row per tag.

    Shards may sit in a folder named after their quant (`BF16/…-00001-of-00002.gguf`);
    any other folder is skipped, because Ollama resolves a tag against the root.
    A root-level file beats a folder twin of the same quant. A root-level, unsharded
    file whose stem carries no recognisable quant is a build named by its stem, which
    the Hub resolves as a tag — when the stem is a valid Ollama tag.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get("siblings"), list):
        raise Unavailable("not a model listing")
    root: dict[str, tuple[int, list[str]]] = {}
    nested: dict[str, tuple[int, list[str]]] = {}
    for entry in payload["siblings"]:
        if not isinstance(entry, dict):
            continue
        name, size = entry.get("rfilename"), entry.get("size")
        if not isinstance(name, str) or not isinstance(size, int) or isinstance(size, bool):
            continue
        folder, _, base = name.rpartition("/")
        lower = base.lower()
        if not lower.endswith(".gguf") or lower.startswith(_SKIP_PREFIXES):
            continue
        stem = base[: -len(".gguf")]
        match = _QUANT.search(_SHARD.sub("", stem))
        if match is not None:
            quant = match.group(1)
        elif not folder and _TAG.fullmatch(stem) and not _SHARD.search(stem):
            quant = stem
        else:
            continue
        if folder and folder.lower() != quant.lower():
            continue
        bucket = nested if folder else root
        total, files = bucket.get(quant, (0, []))
        bucket[quant] = (total + size, [*files, name])
    merged = {**nested, **root}
    builds = (Build(q, s, tuple(sorted(f))) for q, (s, f) in merged.items())
    return sorted(builds, key=lambda b: b.size_bytes)


def split_tag(raw: str) -> tuple[str, str]:
    """`hf.co/<org>/<repo>[:<tag>]` → (`<org>/<repo>`, tag or "")."""
    repo = raw[len("hf.co/") :] if raw.lower().startswith("hf.co/") else raw
    head, sep, tail = repo.rpartition("/")
    name, _colon, tag = tail.partition(":")
    return head + sep + name, tag


def hub_request(
    repo: str,
    # B107: an empty default means "no token", not a credential.
    token: str = "",  # nosec B107
    query: str = "",
) -> urllib.request.Request:
    """A GET for the repo's Hub model API; the token rides in a header, never the URL."""
    request = urllib.request.Request(f"{HUB_API}/{repo}{query}")
    bearer(request, token)
    return request


def bearer(request: urllib.request.Request, token: str) -> None:
    """Send `token` to the Hub, if there is one: the one place a request carries it."""
    if token:
        # Unredirected: urllib copies ordinary headers onto a 30x hop, to any host.
        request.add_unredirected_header("Authorization", f"Bearer {token}")


def list_builds(
    repo: str,
    # B107: an empty default means "no token", not a credential — a real one
    # arrives from the caller and travels only in the request header.
    token: str = "",  # nosec B107
    *,
    sys: System,
) -> list[Build]:
    """The repo's GGUF builds from one Hub API call; `Unavailable` when it cannot say.

    `blobs=true` is what puts a byte size on every file. Everything that is not an
    answer — offline, 401/403/404/429, a rate-limit HTML page — is one exception the
    caller turns into "let Ollama pick": this is a convenience, never a gate.
    """
    request = hub_request(repo, token, "?blobs=true")
    try:
        with sys.open_url(request, timeout=TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise Unavailable(str(exc), status=exc.code) from exc
    except Exception as exc:
        raise Unavailable(str(exc)) from exc
    return parse_builds(payload)


def list_builds_anonymous_first(repo: str, token: str, *, sys: System) -> list[Build]:
    """`list_builds`, asked without the token; with it only once the Hub refused.

    A token tells the Hub whose account is looking at the repo, so a public one never
    gets it. Only a refusal a token can answer earns a second request: no answer, a
    rate limit or a server error would come back the same either way.
    """
    try:
        return list_builds(repo, sys=sys)
    except Unavailable as exc:
        if not token or exc.status not in _REFUSED:
            raise
    return list_builds(repo, token, sys=sys)


Tier = Literal["gpu", "mixed", "cpu", "none"]

# A build is judged by its file size alone; the KV cache for the 16k context window
# is what the 20 % headroom is for. Up to 1.5x the GPU's memory most layers are still
# on the GPU — beyond that the CPU does most of the work.
GPU_HEADROOM = 0.8
MIXED_LIMIT = 1.5

_LABELS: dict[Tier, str] = {
    "gpu": "fits your GPU",
    "mixed": "GPU + some CPU",
    "cpu": "mostly CPU — slow",
    "none": "too big for your RAM",
}


def tier(build: Build, gpu_gb: float, ram_gb: float) -> Tier:
    size = build.size_gb
    if gpu_gb and size <= GPU_HEADROOM * gpu_gb:
        return "gpu"
    if size > GPU_HEADROOM * ram_gb:
        return "none"
    if gpu_gb and size <= MIXED_LIMIT * gpu_gb:
        return "mixed"
    return "cpu"


def label(t: Tier, gpu_gb: float) -> str:
    if t == "cpu" and not gpu_gb:
        return "CPU only — slow"
    return _LABELS[t]


def recommend(builds: list[Build], gpu_gb: float, ram_gb: float) -> Build | None:
    """The largest quantized build in the best tier that has one; None when nothing runs.

    F16/BF16/F32 are never recommended: on a consumer GPU they cost twice the memory
    of Q8_0 for no visible difference in a chat. A build named by its file stem says
    nothing about its quantization, so it competes only when no build has a quant.
    """
    named = [b for b in builds if _QUANT.search(b.quant)]
    candidates = named or builds
    wanted: tuple[Tier, ...] = ("gpu", "mixed", "cpu")
    for t in wanted:
        fitting = [b for b in candidates if b.quantized and tier(b, gpu_gb, ram_gb) == t]
        if fitting:
            return max(fitting, key=lambda b: b.size_bytes)
    return None
