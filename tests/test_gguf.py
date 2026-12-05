from __future__ import annotations

import json
import urllib.error
import urllib.request
from email.message import Message
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, routes

from lepika import gguf

# A trimmed copy of the real listing of unsloth/Qwen3.8-27B-GGUF (2026-09-02):
# a sharded BF16 in its own folder, an MTP draft that would collide with Q4_0,
# projectors and an imatrix that are not chat models, and UD- prefixed quants.
UNSLOTH = {
    "siblings": [
        {"rfilename": ".gitattributes", "size": 1500},
        {"rfilename": "README.md", "size": 20000},
        {"rfilename": "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", "size": 49_986_159_616},
        {"rfilename": "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf", "size": 4_671_576_000},
        {"rfilename": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "size": 1_369_590_656},
        {"rfilename": "Qwen3.8-27B-Q4_0.gguf", "size": 16_056_478_688},
        {"rfilename": "Qwen3.8-27B-Q8_0.gguf", "size": 29_047_086_048},
        {"rfilename": "Qwen3.8-27B-UD-IQ4_XS.gguf", "size": 14_252_845_984},
        {"rfilename": "Qwen3.8-27B-UD-Q4_K_M.gguf", "size": 16_464_440_224},
        {"rfilename": "Qwen3.8-27B-UD-Q6_K.gguf", "size": 21_983_677_344},
        {"rfilename": "imatrix_unsloth.gguf", "size": 13_642_656},
        {"rfilename": "mmproj-BF16.gguf", "size": 931_146_432},
        {"rfilename": "mmproj-F16.gguf", "size": 927_607_488},
    ]
}


def quants(builds: list[gguf.Build]) -> list[str]:
    return [b.quant for b in builds]


def test_parse_builds_one_row_per_quant_sorted_by_size() -> None:
    builds = gguf.parse_builds(UNSLOTH)
    assert quants(builds) == ["UD-IQ4_XS", "Q4_0", "UD-Q4_K_M", "UD-Q6_K", "Q8_0", "BF16"]


def test_parse_builds_sums_shards_kept_in_a_folder_named_after_the_quant() -> None:
    bf16 = next(b for b in gguf.parse_builds(UNSLOTH) if b.quant == "BF16")
    assert bf16.size_bytes == 49_986_159_616 + 4_671_576_000


def test_parse_builds_ignores_drafts_projectors_and_imatrix() -> None:
    q4_0 = next(b for b in gguf.parse_builds(UNSLOTH) if b.quant == "Q4_0")
    # The MTP/ draft is also "Q4_0" by name; it must neither add to nor replace the real one.
    assert q4_0.size_bytes == 16_056_478_688
    assert "F16" not in quants(gguf.parse_builds(UNSLOTH))  # mmproj-F16 is a projector


def test_parse_builds_root_file_wins_over_a_folder_twin() -> None:
    payload = {
        "siblings": [
            {"rfilename": "Q8_0/x-Q8_0-00001-of-00002.gguf", "size": 10},
            {"rfilename": "Q8_0/x-Q8_0-00002-of-00002.gguf", "size": 10},
            {"rfilename": "x-Q8_0.gguf", "size": 30},
        ]
    }
    assert [(b.quant, b.size_bytes) for b in gguf.parse_builds(payload)] == [("Q8_0", 30)]


def test_parse_builds_skips_folders_that_are_not_the_quant() -> None:
    payload = {"siblings": [{"rfilename": "old/x-Q4_K_M.gguf", "size": 5}]}
    assert gguf.parse_builds(payload) == []


@pytest.mark.parametrize(
    ("name", "quant"),
    [
        ("llama-2-7b.Q4_K_M.gguf", "Q4_K_M"),  # dot-separated (TheBloke style)
        ("gemma-3-4b-it-IQ4_NL.gguf", "IQ4_NL"),
        ("model-UD-Q2_K_XL.gguf", "UD-Q2_K_XL"),
        ("model-q5_k_m.gguf", "q5_k_m"),  # case preserved: it is the tag Ollama pulls
        ("model-MXFP4.gguf", "MXFP4"),
        ("model-F16.gguf", "F16"),
    ],
)
def test_parse_builds_reads_the_quant_from_the_stem(name: str, quant: str) -> None:
    assert quants(gguf.parse_builds({"siblings": [{"rfilename": name, "size": 1}]})) == [quant]


def test_parse_builds_skips_projectors_and_non_gguf_files_whatever_their_name() -> None:
    payload = {
        "siblings": [
            {"rfilename": "mmproj-model.gguf", "size": 1},  # no quant in the stem either
            {"rfilename": ".gguf", "size": 1},  # an empty stem is no tag
            {"rfilename": "x-Q4_K_M.bin", "size": 1},
        ]
    }
    assert gguf.parse_builds(payload) == []


MIX = {
    "siblings": [
        {"rfilename": ".gitattributes", "size": 10},
        {"rfilename": "Qwen4-35B-A3B-abliterated-Mix-31G.gguf", "size": 31_000_000_000},
        {"rfilename": "Qwen4-35B-A3B-abliterated-Mix-33G.gguf", "size": 33_000_000_000},
        {"rfilename": "README.md", "size": 5},
    ]
}


def test_an_unrecognised_stem_is_a_build_named_by_its_stem() -> None:
    builds = gguf.parse_builds(MIX)
    assert [(b.quant, b.size_bytes, b.files) for b in builds] == [
        (
            "Qwen4-35B-A3B-abliterated-Mix-31G",
            31_000_000_000,
            ("Qwen4-35B-A3B-abliterated-Mix-31G.gguf",),
        ),
        (
            "Qwen4-35B-A3B-abliterated-Mix-33G",
            33_000_000_000,
            ("Qwen4-35B-A3B-abliterated-Mix-33G.gguf",),
        ),
    ]


def test_unrecognised_shards_and_folder_files_stay_skipped() -> None:
    payload = {
        "siblings": [
            {"rfilename": "big-Mix-00001-of-00002.gguf", "size": 1},
            {"rfilename": "big-Mix-00002-of-00002.gguf", "size": 1},
            {"rfilename": "extra/odd-name.gguf", "size": 1},
        ]
    }
    assert gguf.parse_builds(payload) == []


def test_a_build_lists_its_files_shards_in_order() -> None:
    payload = {
        "siblings": [
            {"rfilename": "BF16/m-BF16-00002-of-00002.gguf", "size": 2},
            {"rfilename": "BF16/m-BF16-00001-of-00002.gguf", "size": 3},
            {"rfilename": "m-Q4_K_M.gguf", "size": 1},
        ]
    }
    builds = {b.quant: b.files for b in gguf.parse_builds(payload)}
    assert builds == {
        "Q4_K_M": ("m-Q4_K_M.gguf",),
        "BF16": ("BF16/m-BF16-00001-of-00002.gguf", "BF16/m-BF16-00002-of-00002.gguf"),
    }


def test_parse_builds_skips_malformed_entries() -> None:
    payload = {
        "siblings": [
            "not a dict",
            {"rfilename": "x-Q4_0.gguf"},  # no size
            {"rfilename": "x-Q4_1.gguf", "size": "big"},
            {"rfilename": "x-Q5_0.gguf", "size": True},
            {"rfilename": "x-Q8_0.gguf", "size": 7},
        ]
    }
    assert [(b.quant, b.size_bytes) for b in gguf.parse_builds(payload)] == [("Q8_0", 7)]


@pytest.mark.parametrize("payload", [None, [], "text", {}, {"siblings": "x"}])
def test_parse_builds_refuses_what_is_not_a_listing(payload: Any) -> None:
    with pytest.raises(gguf.Unavailable):
        gguf.parse_builds(payload)


def test_build_size_and_quantized() -> None:
    assert gguf.Build("Q4_K_M", 14_252_845_984).size_gb == pytest.approx(14.25, abs=0.01)
    assert gguf.Build("Q4_K_M", 1).quantized is True
    assert gguf.Build("bf16", 1).quantized is False
    assert gguf.Build("F32", 1).quantized is False


_BLOBS = "https://huggingface.co/api/models/{}?blobs=true"


def _serving(repo: str, payload: Any) -> FakeSystem:
    """A Hub that answers the blob listing of `repo` with `payload`, and nothing else."""
    body = json.dumps(payload).encode()
    return FakeSystem(urls=routes({_BLOBS.format(repo): FakeResponse(body)}))


def test_list_builds_asks_the_hub_for_blob_sizes_without_a_token() -> None:
    sys = _serving("unsloth/Qwen3.8-27B-GGUF", UNSLOTH)
    builds = gguf.list_builds("unsloth/Qwen3.8-27B-GGUF", sys=sys)
    assert quants(builds)[0] == "UD-IQ4_XS"
    request = sys.requested[0]
    assert (
        request.full_url == "https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF?blobs=true"
    )
    assert request.get_header("Authorization") is None


def test_list_builds_sends_the_token_as_a_bearer_header() -> None:
    sys = _serving("unsloth/x-GGUF", UNSLOTH)
    gguf.list_builds("unsloth/x-GGUF", token="hf_secret", sys=sys)
    assert sys.requested[0].get_header("Authorization") == "Bearer hf_secret"
    # Unredirected: the token must not follow a 30x to another host.
    assert "Authorization" not in sys.requested[0].headers


def test_bearer_is_unredirected_and_only_for_a_token() -> None:
    request = urllib.request.Request("https://huggingface.co/api/whoami-v2")
    gguf.bearer(request, "hf_secret")
    assert request.get_header("Authorization") == "Bearer hf_secret"
    # Unredirected: urllib copies `headers` onto a 30x hop, to any host.
    assert "Authorization" not in request.headers
    anonymous = urllib.request.Request("https://huggingface.co/api/whoami-v2")
    gguf.bearer(anonymous, "")
    assert anonymous.get_header("Authorization") is None


def test_list_builds_is_unavailable_when_the_hub_does_not_answer() -> None:
    sys = FakeSystem(urls=routes({_BLOBS.format("unsloth/x-GGUF"): OSError("no network")}))
    with pytest.raises(gguf.Unavailable):
        gguf.list_builds("unsloth/x-GGUF", sys=sys)


def test_list_builds_is_unavailable_on_a_body_that_is_not_json() -> None:
    html = FakeResponse(b"<html>rate limited</html>")
    sys = FakeSystem(urls=routes({_BLOBS.format("unsloth/x-GGUF"): html}))
    with pytest.raises(gguf.Unavailable):
        gguf.list_builds("unsloth/x-GGUF", sys=sys)


# A token-shaped value no test would hold by accident: found anywhere, it leaked.
CANARY = "hf_CANARY0000000000000000000000"
_REPO = "unsloth/x-GGUF"


def _refused(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(_BLOBS.format(_REPO), code, "refused", Message(), None)


def _bearers(sys: FakeSystem) -> list[bool]:
    """Per request, in order: did it carry an Authorization header? Never the value."""
    return [bool(r.unredirected_hdrs.get("Authorization")) for r in sys.requested]


@pytest.mark.parametrize(
    ("failure", "status"),
    [
        (_refused(404), 404),
        (_refused(429), 429),
        (OSError("no network"), None),
        (FakeResponse(b"<html>rate limited</html>"), None),
    ],
)
def test_unavailable_carries_the_hubs_status(failure: Any, status: int | None) -> None:
    sys = FakeSystem(urls=routes({_BLOBS.format(_REPO): failure}))
    with pytest.raises(gguf.Unavailable) as exc:
        gguf.list_builds(_REPO, sys=sys)
    assert exc.value.status == status


def test_public_listing_sends_no_token() -> None:
    sys = _serving(_REPO, UNSLOTH)
    builds = gguf.list_builds_anonymous_first(_REPO, CANARY, sys=sys)
    assert quants(builds)[0] == "UD-IQ4_XS"
    leaked = any(r.unredirected_hdrs.get("Authorization") for r in sys.requested)
    assert not leaked, "a public listing carried the token"
    assert len(sys.requested) == 1


@pytest.mark.parametrize("code", [401, 403, 404])
def test_private_repo_retries_with_token_after_404(code: int) -> None:
    """404 too: the Hub answers a private repo it will not reveal as missing."""
    body = FakeResponse(json.dumps(UNSLOTH).encode())
    sys = FakeSystem(urls=routes({_BLOBS.format(_REPO): [_refused(code), body]}))
    builds = gguf.list_builds_anonymous_first(_REPO, CANARY, sys=sys)
    assert quants(builds)[0] == "UD-IQ4_XS"
    assert _bearers(sys) == [False, True]
    sent = sys.requested[1].unredirected_hdrs.get("Authorization") == f"Bearer {CANARY}"
    assert sent, "the retry did not carry the token"


@pytest.mark.parametrize(
    "failure",
    [_refused(429), _refused(500), _refused(503), OSError("timed out"), TimeoutError()],
    ids=["429", "500", "503", "offline", "timeout"],
)
def test_no_retry_on_429_or_timeout(failure: BaseException) -> None:
    """A token cannot change these answers, so it is never sent for them."""
    sys = FakeSystem(urls=routes({_BLOBS.format(_REPO): failure}))
    with pytest.raises(gguf.Unavailable):
        gguf.list_builds_anonymous_first(_REPO, CANARY, sys=sys)
    assert _bearers(sys) == [False]


def test_no_retry_without_a_token() -> None:
    sys = FakeSystem(urls=routes({_BLOBS.format(_REPO): _refused(404)}))
    with pytest.raises(gguf.Unavailable) as exc:
        gguf.list_builds_anonymous_first(_REPO, "", sys=sys)
    assert exc.value.status == 404
    assert _bearers(sys) == [False]


def test_a_refused_token_is_unavailable_with_the_hubs_status() -> None:
    sys = FakeSystem(urls=routes({_BLOBS.format(_REPO): [_refused(404), _refused(401)]}))
    with pytest.raises(gguf.Unavailable) as exc:
        gguf.list_builds_anonymous_first(_REPO, CANARY, sys=sys)
    assert exc.value.status == 401
    assert _bearers(sys) == [False, True]


def test_list_builds_returns_nothing_for_a_repo_without_gguf_files() -> None:
    payload = {"siblings": [{"rfilename": "model.safetensors", "size": 5}]}
    assert gguf.list_builds("Qwen/Qwen3.5-2B", sys=_serving("Qwen/Qwen3.5-2B", payload)) == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("hf.co/unsloth/Qwen3.8-27B-GGUF", ("unsloth/Qwen3.8-27B-GGUF", "")),
        ("hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", ("unsloth/Qwen3.8-27B-GGUF", "UD-Q4_K_M")),
        ("HF.CO/unsloth/x-GGUF:Q8_0", ("unsloth/x-GGUF", "Q8_0")),
        ("hf.co/unsloth/x-GGUF:", ("unsloth/x-GGUF", "")),
    ],
)
def test_split_tag(raw: str, expected: tuple[str, str]) -> None:
    assert gguf.split_tag(raw) == expected


def gb(n: float) -> gguf.Build:
    return gguf.Build("Q", int(n * 1e9))


def test_tier_fits_the_gpu_with_headroom_for_the_context_window() -> None:
    assert gguf.tier(gb(12.8), gpu_gb=16.0, ram_gb=32.0) == "gpu"
    assert gguf.tier(gb(12.9), gpu_gb=16.0, ram_gb=32.0) == "mixed"


def test_tier_mixed_up_to_one_and_a_half_times_the_gpu_then_cpu() -> None:
    assert gguf.tier(gb(24.0), gpu_gb=16.0, ram_gb=64.0) == "mixed"
    assert gguf.tier(gb(24.1), gpu_gb=16.0, ram_gb=64.0) == "cpu"


def test_tier_none_beyond_ram_with_headroom_unless_the_gpu_holds_it_outright() -> None:
    assert gguf.tier(gb(25.7), gpu_gb=16.0, ram_gb=32.0) == "none"
    assert gguf.tier(gb(25.6), gpu_gb=16.0, ram_gb=32.0) == "cpu"  # the boundary is runnable
    # Weights go into VRAM; RAM need not hold the whole file when the GPU takes it alone.
    assert gguf.tier(gb(20.0), gpu_gb=80.0, ram_gb=16.0) == "gpu"


def test_tier_without_a_gpu_is_cpu_or_none() -> None:
    assert gguf.tier(gb(10.0), gpu_gb=0.0, ram_gb=16.0) == "cpu"
    assert gguf.tier(gb(13.0), gpu_gb=0.0, ram_gb=16.0) == "none"


def test_label_names_the_cpu_tier_by_whether_there_is_a_gpu() -> None:
    assert gguf.label("gpu", 16.0) == "fits your GPU"
    assert gguf.label("mixed", 16.0) == "GPU + some CPU"
    assert gguf.label("cpu", 16.0) == "mostly CPU — slow"
    assert gguf.label("cpu", 0.0) == "CPU only — slow"
    assert gguf.label("none", 16.0) == "too big for your RAM"


def test_recommend_picks_the_largest_quantized_build_that_fits_the_gpu() -> None:
    builds = [
        gguf.Build("IQ2_M", int(9.8e9)),
        gguf.Build("IQ4_XS", int(12.0e9)),
        gguf.Build("Q4_K_M", int(16.5e9)),
        gguf.Build("BF16", int(12.5e9)),  # fits too, but unquantized is never the pick
    ]
    best = gguf.recommend(builds, gpu_gb=16.0, ram_gb=32.0)
    assert best is not None and best.quant == "IQ4_XS"


def test_recommend_falls_back_to_mixed_then_cpu() -> None:
    builds = [gguf.Build("Q4_K_M", int(20e9)), gguf.Build("Q8_0", int(30e9))]
    best = gguf.recommend(builds, gpu_gb=16.0, ram_gb=64.0)
    assert best is not None and best.quant == "Q4_K_M"  # mixed beats cpu
    cpu_only = gguf.recommend(builds, gpu_gb=0.0, ram_gb=64.0)
    assert cpu_only is not None and cpu_only.quant == "Q8_0"


def test_recommend_nothing_when_nothing_runs() -> None:
    assert gguf.recommend([gguf.Build("Q8_0", int(30e9))], gpu_gb=8.0, ram_gb=16.0) is None
    assert gguf.recommend([gguf.Build("F16", int(4e9))], gpu_gb=8.0, ram_gb=16.0) is None
    assert gguf.recommend([], gpu_gb=8.0, ram_gb=16.0) is None


def test_a_stem_that_is_not_a_valid_tag_is_skipped() -> None:
    payload = {
        "siblings": [
            {"rfilename": "model v2.gguf", "size": 1},  # space
            {"rfilename": "model+mix.gguf", "size": 1},
            {"rfilename": "-model.gguf", "size": 1},  # a tag cannot start with "-"
            {"rfilename": "m" * 81 + ".gguf", "size": 1},  # over Ollama's tag length
        ]
    }
    assert gguf.parse_builds(payload) == []


def test_a_stem_of_eighty_tag_characters_is_a_build() -> None:
    stem = "m" * 79 + "."  # dots are fine after the first character
    payload = {"siblings": [{"rfilename": stem + ".gguf", "size": 1}]}
    assert quants(gguf.parse_builds(payload)) == [stem]


def test_recommend_picks_a_stem_build_when_the_repo_has_nothing_else() -> None:
    best = gguf.recommend(gguf.parse_builds(MIX), gpu_gb=48.0, ram_gb=64.0)
    assert best is not None and best.quant == "Qwen4-35B-A3B-abliterated-Mix-33G"


def test_recommend_never_picks_a_stem_build_beside_a_recognised_quant() -> None:
    def listing(stem_size: float, quant_size: float) -> list[gguf.Build]:
        payload = {
            "siblings": [
                {"rfilename": "model.gguf", "size": int(stem_size)},
                {"rfilename": "model-Q4_K_M.gguf", "size": int(quant_size)},
            ]
        }
        return gguf.parse_builds(payload)

    # The stem build fits and is the largest: the recognised quant still wins.
    best = gguf.recommend(listing(12e9, 5e9), gpu_gb=24.0, ram_gb=64.0)
    assert best is not None and best.quant == "Q4_K_M"
    # Only the stem build runs: it is not the fallback either.
    assert gguf.recommend(listing(3e9, 30e9), gpu_gb=0.0, ram_gb=8.0) is None
