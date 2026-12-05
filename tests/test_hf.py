"""hf.py: the Hugging Face CLI, driven for a pre-flight listing and a download."""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
from collections.abc import Callable, Mapping
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, routes

from lepika import acquire, config, hf, paths
from lepika.errors import FriendlyError
from lepika.system import Response

LISTING = json.dumps(
    [
        {"file": "config.json", "size": "2.9K"},
        {"file": "model-00001-of-00002.safetensors", "size": "4.5G"},
        {"file": "model-00002-of-00002.safetensors", "size": "1.2G"},
        {"file": "README.md", "size": "390.0"},
    ]
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("390.0", 390),
        ("2.9K", 2_900),
        ("4.5G", 4_500_000_000),
        ("1.5T", 1_500_000_000_000),
        ("-", 0),  # already in the hub cache
    ],
)
def test_parse_size_reads_the_units_hf_prints(text: str, expected: int) -> None:
    assert hf._parse_size(text) == expected


def test_preflight_reads_a_listing_with_cached_files(tmp_path: Path) -> None:
    """`hf` prints `-` for anything already in ~/.cache/huggingface — not a parse error.

    The file still ships in the repo, so it must stay in `files`: a cached
    safetensors that vanished here would send a full-weight repo to a pull.
    """
    cached = json.dumps(
        [
            {"file": "config.json", "size": "-"},
            {"file": "model.safetensors", "size": "-"},
            {"file": "tokenizer.json", "size": "2.9K"},
        ]
    )
    pre = hf.preflight(
        "Qwen/Qwen3.5-2B",
        sys=FakeSystem(
            stdout={"uv tool run": cached},
            # An empty cache: nothing to stat, so a `-` stays 0 rather than guessing.
            environ={"HF_HUB_CACHE": str(tmp_path / "empty-hub")},
        ),
    )
    assert pre.has_safetensors is True
    assert "model.safetensors" in pre.files
    assert pre.total_bytes == 2_900
    assert pre.download_bytes == 2_900


def test_cache_dir_follows_the_hub_environment_variables(tmp_path: Path) -> None:
    hub, home = str(tmp_path / "hub"), str(tmp_path / "hf")
    assert hf.cache_dir({"HF_HUB_CACHE": hub}) == tmp_path / "hub"
    assert hf.cache_dir({"HF_HOME": home}) == tmp_path / "hf" / "hub"
    # The library's own precedence: the specific variable beats the general one…
    assert hf.cache_dir({"HF_HUB_CACHE": hub, "HF_HOME": home}) == tmp_path / "hub"
    # …but an exported-and-empty one is not a choice, so it falls through.
    assert hf.cache_dir({"HF_HUB_CACHE": "  ", "HF_HOME": home}) == tmp_path / "hf" / "hub"
    assert hf.cache_dir({}) == Path.home() / ".cache" / "huggingface" / "hub"


def test_preflight_never_stats_outside_the_hub_cache(tmp_path: Path) -> None:
    """A `-` size is not a reason to stat a path that climbs out of the cache directory."""
    cache = tmp_path / "hub"
    (cache / "models--org--repo" / "snapshots" / "aaa").mkdir(parents=True)
    (tmp_path / "secret").write_bytes(b"\0" * 999)
    listing = json.dumps([{"file": "../../../secret", "size": "-"}])
    pre = hf.preflight(
        "org/repo", sys=FakeSystem(stdout={"uv": listing}, environ={"HF_HUB_CACHE": str(cache)})
    )
    assert pre.download_bytes == 0


def test_preflight_sizes_a_cached_file_from_the_hub_cache(tmp_path: Path) -> None:
    """A cached file costs no download, but `hf download` copies it onto our disk anyway.

    Sizing it 0 undercounts exactly the repos a user is most likely to import twice.
    """
    cache = tmp_path / "hub"
    snapshot = cache / "models--Qwen--Qwen3.5-2B" / "snapshots" / "a1b2c3"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").write_bytes(b"\0" * 4096)
    (snapshot / "model.gguf").write_bytes(b"\0" * 8192)
    listing = json.dumps(
        [
            {"file": "model.safetensors", "size": "-"},
            {"file": "model.gguf", "size": "-"},  # cached too, but EXCLUDES skips it
            {"file": "tokenizer.json", "size": "2.9K"},
        ]
    )
    pre = hf.preflight(
        "Qwen/Qwen3.5-2B",
        sys=FakeSystem(stdout={"uv": listing}, environ={"HF_HUB_CACHE": str(cache)}),
    )
    assert pre.total_bytes == 4096 + 8192 + 2_900
    assert pre.download_bytes == 4096 + 2_900


def test_preflight_reads_the_cached_size_through_the_snapshot_symlink(tmp_path: Path) -> None:
    """The snapshot entry is a symlink into `blobs/` — `stat()` is what follows it."""
    cache = tmp_path / "hub"
    repo = cache / "models--org--repo"
    blob = repo / "blobs" / "deadbeef"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"\0" * 2048)
    # Two snapshots, and only the second holds the file: the first must not stop the search.
    (repo / "snapshots" / "aaa").mkdir(parents=True)
    snapshot = repo / "snapshots" / "bbb"
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").symlink_to(blob)
    listing = json.dumps([{"file": "model.safetensors", "size": "-"}])
    pre = hf.preflight(
        "org/repo", sys=FakeSystem(stdout={"uv": listing}, environ={"HF_HUB_CACHE": str(cache)})
    )
    assert pre.download_bytes == 2048


def test_load_config_reads_the_repo_config(tmp_path: Path) -> None:
    assert hf.load_config(tmp_path) == {}  # absent
    (tmp_path / "config.json").write_text("not json")
    assert hf.load_config(tmp_path) == {}  # unreadable is not an error, just unknown
    (tmp_path / "config.json").write_text('{"architectures": ["X"]}')
    assert hf.load_config(tmp_path) == {"architectures": ["X"]}


def test_quant_method_reads_the_quantization_config() -> None:
    assert hf.quant_method({}) is None
    assert hf.quant_method({"quantization_config": {}}) is None
    method = hf.quant_method({"quantization_config": {"quant_method": "modelopt"}})
    assert method == "modelopt"
    # A quantization_config without a method name is still a quantized checkpoint.
    assert hf.quant_method({"quantization_config": {"bits": 4}}) == "unknown"


def test_fetch_config_downloads_only_the_config_into_the_staging_dir(tmp_path: Path) -> None:
    def download(cmd: list[str]) -> None:
        # Written while `hf download` runs, so a read before it would find nothing.
        (tmp_path / "config.json").write_text('{"quantization_config": {"quant_method": "awq"}}')

    sys = FakeSystem(while_running=download)
    cfg = hf.fetch_config("org/repo", tmp_path, sys=sys)
    assert hf.quant_method(cfg) == "awq"
    assert "config.json" in sys.ran[0]
    assert "--dry-run" not in sys.ran[0]  # a real (single-file) download, not a listing


def test_fetch_config_failure_reads_as_no_config(tmp_path: Path) -> None:
    """The Hub not answering must degrade to today's behavior, never block an import."""
    assert hf.fetch_config("org/repo", tmp_path, sys=FakeSystem(codes={"uv": 1})) == {}


def test_preflight_lists_files_and_sums_sizes() -> None:
    sys = FakeSystem(stdout={"uv tool run": "Warning: unauthenticated\n" + LISTING})
    pre = hf.preflight("Qwen/Qwen3.5-2B", sys=sys)
    assert pre.has_safetensors is True
    assert pre.has_gguf is False
    assert pre.total_bytes == 2_900 + 4_500_000_000 + 1_200_000_000 + 390
    cmd = sys.ran[0]
    assert cmd[:6] == ["uv", "tool", "run", "--python", hf.HF_PYTHON, "--from"]
    assert cmd[6:] == [
        "huggingface_hub",
        "hf",
        "download",
        "Qwen/Qwen3.5-2B",
        "--dry-run",
        "--json",
    ]


def test_preflight_is_a_pure_read_with_the_token_in_the_environment_only() -> None:
    sys = FakeSystem(stdout={"uv": LISTING}, environ={"PATH": "/bin"})
    hf.preflight("Qwen/Qwen3.5-2B", token="hf_secret", sys=sys)
    seen = sys.ran_kwargs
    assert seen[0]["log"] is False
    assert seen[0]["check"] is False
    assert seen[0]["env"] == {
        "PATH": "/bin",
        "HF_TOKEN": "hf_secret",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_UPDATE_CHECK": "1",
        "DO_NOT_TRACK": "1",
    }
    assert seen[0]["timeout"] == 120


def test_hf_env_anonymous_disables_implicit_token() -> None:
    env = hf._env("", {"HF_TOKEN": "canary"})
    leaked = "HF_TOKEN" in env
    assert not leaked, "canary leaked"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"


def test_hf_env_with_token_sets_it_once() -> None:
    # huggingface_hub counts an env HF_TOKEN as implicit, so a shell's switch would
    # silently block the token LePika hands over.
    env = hf._env("tok", {"HF_TOKEN": "canary", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"})
    supplied = env.get("HF_TOKEN") == "tok"
    assert supplied, "LePika's token was not handed over"
    leaked = "canary" in env.values()
    assert not leaked, "canary leaked"
    assert "HF_HUB_DISABLE_IMPLICIT_TOKEN" not in env


def test_preflight_sees_a_gguf_only_repo() -> None:
    listing = json.dumps([{"file": "model-Q4_K_M.gguf", "size": "4.9G"}])
    pre = hf.preflight("unsloth/x-GGUF", sys=FakeSystem(stdout={"uv": listing}))
    assert pre.has_gguf is True
    assert pre.has_safetensors is False


# What `huggingface_hub` 2.4.0 prints for a gated repo: no status code, no "gated".
GATED_CLI_OUTPUT = "Error: Access denied. Model 'meta-llama/Llama-3.2-1B' requires approval."


_HUB_MODEL = "https://huggingface.co/api/models/meta-llama/Llama-3.2-1B"
_WEIGHTS = "https://huggingface.co/meta-llama/Llama-3.2-1B/resolve/main/model.safetensors"
_SIBLINGS = [{"rfilename": "README.md"}, {"rfilename": "model.safetensors"}]
_GATED_PROBLEM = "'meta-llama/Llama-3.2-1B' is gated on Hugging Face — it needs your access token."


def _hub(
    answer: Any = None,
    *,
    raises: BaseException | None = None,
    reply: Response | None = None,
    output: str = GATED_CLI_OUTPUT,
    extra: Mapping[str, Response | BaseException] | None = None,
    environ: dict[str, str] | None = None,
) -> FakeSystem:
    """`hf` fails to list the repo, printing `output`; the Hub's model API answers
    `answer` as JSON — or `reply` as it is, or raises `raises`. `extra` answers the
    other URLs a token brings in: whoami and the weight file's HEAD."""
    found: Response | BaseException
    if raises is not None:
        found = raises
    elif reply is not None:
        found = reply
    else:
        found = FakeResponse(json.dumps(answer).encode())
    table: dict[str, Response | BaseException] = {_HUB_MODEL: found, **(extra or {})}
    return FakeSystem(stdout={"uv": output}, codes={"uv": 1}, urls=routes(table), environ=environ)


def _http_error(code: int) -> urllib.error.HTTPError:
    url = "https://huggingface.co/api/models/x/y"
    return urllib.error.HTTPError(url, code, "error", Message(), None)


def _token(valid: bool, head: Response | BaseException | None = None) -> dict[str, Any]:
    """The extra routes for a request with a token: whoami's verdict, and the HEAD."""
    table: dict[str, Any] = {hf.WHOAMI: FakeResponse(b"{}") if valid else _http_error(401)}
    if head is not None:
        table[_WEIGHTS] = head
    return table


def _failing_preflight(sys: FakeSystem, token: str = "") -> None:
    hf.preflight("meta-llama/Llama-3.2-1B", token=token, sys=sys)


def test_a_gated_repo_is_recognised_whatever_the_cli_says() -> None:
    hub = _hub({"id": "meta-llama/Llama-3.2-1B", "gated": "manual"})
    with pytest.raises(hf.GatedRepo) as exc:
        _failing_preflight(hub)
    assert "gated" in exc.value.problem
    request, timeout = hub.requested[0], hub.request_timeouts[0]
    assert request.full_url == "https://huggingface.co/api/models/meta-llama/Llama-3.2-1B"
    assert timeout == 5


def test_a_gated_repo_is_recognised_for_auto_approval() -> None:
    with pytest.raises(hf.GatedRepo):
        _failing_preflight(_hub({"gated": "auto"}))


def test_gated_without_a_token_asks_for_one() -> None:
    hub = _hub({"gated": "auto", "siblings": _SIBLINGS})
    with pytest.raises(hf.GatedRepo) as exc:
        _failing_preflight(hub)
    assert exc.value.problem == _GATED_PROBLEM
    assert exc.value.fix == (
        "Accept its licence at https://huggingface.co/meta-llama/Llama-3.2-1B, create a "
        "read token at https://huggingface.co/settings/tokens, then run the same command "
        "and paste it (or set HF_TOKEN)."
    )
    assert [r.full_url for r in hub.requested] == [_HUB_MODEL]


def test_gated_with_a_rejected_token_is_token_rejected() -> None:
    hub = _hub({"gated": "auto", "siblings": _SIBLINGS}, extra=_token(valid=False))
    with pytest.raises(hf.TokenRejected) as exc:
        _failing_preflight(hub, token="hf_bad")
    assert not isinstance(exc.value, (hf.GatedRepo, hf.LicenceNotAccepted))
    assert exc.value.problem == "Hugging Face rejected the token."
    assert exc.value.fix == (
        "Create a new read token at https://huggingface.co/settings/tokens and paste it "
        "when asked, or set HF_TOKEN."
    )
    whoami = hub.requested[1]
    assert whoami.full_url == hf.WHOAMI
    assert whoami.unredirected_hdrs["Authorization"] == "Bearer hf_bad"
    assert hub.request_timeouts[1] == 5


@pytest.mark.parametrize("code", [401, 403])
def test_gated_with_valid_token_and_refused_file_is_licence_not_accepted(code: int) -> None:
    hub = _hub(
        {"gated": "manual", "siblings": _SIBLINGS},
        extra=_token(valid=True, head=_http_error(code)),
    )
    with pytest.raises(hf.LicenceNotAccepted) as exc:
        _failing_preflight(hub, token="hf_valid")
    assert exc.value.problem == (
        "Your Hugging Face token can't download 'meta-llama/Llama-3.2-1B' yet — "
        "its licence isn't accepted."
    )
    assert exc.value.fix == (
        "Open https://huggingface.co/meta-llama/Llama-3.2-1B signed in as the token's "
        "owner, accept it, then run the same command."
    )
    head = hub.requested[-1]
    assert head.get_method() == "HEAD"
    assert head.full_url == _WEIGHTS
    assert "README.md" not in head.full_url
    assert head.unredirected_hdrs["Authorization"] == "Bearer hf_valid"
    assert "Authorization" not in head.headers
    assert hub.request_timeouts[-1] == 5


@pytest.mark.parametrize("status", [200, 302])
def test_gated_with_valid_token_and_downloadable_file_is_generic(status: int) -> None:
    hub = _hub(
        {"gated": "manual", "siblings": _SIBLINGS},
        extra=_token(valid=True, head=FakeResponse(b"", status=status)),
    )
    with pytest.raises(FriendlyError) as exc:
        _failing_preflight(hub, token="hf_valid")
    assert type(exc.value) is FriendlyError
    assert "Could not list" in exc.value.problem


def test_gated_with_valid_token_and_unanswered_head_is_hub_unreachable() -> None:
    hub = _hub(
        {"gated": "manual", "siblings": _SIBLINGS},
        extra=_token(valid=True, head=urllib.error.URLError("gone")),
    )
    with pytest.raises(hf.HubUnreachable):
        _failing_preflight(hub, token="hf_valid")


def test_gated_with_valid_token_and_no_weight_file_is_licence_not_accepted() -> None:
    siblings = [{"rfilename": "README.md"}, "junk", {"no": "name"}]
    hub = _hub({"gated": "manual", "siblings": siblings}, extra=_token(valid=True))
    with pytest.raises(hf.LicenceNotAccepted):
        _failing_preflight(hub, token="hf_valid")
    assert [r.full_url for r in hub.requested] == [_HUB_MODEL, hf.WHOAMI]


def test_forbidden_with_a_valid_token_is_licence_not_accepted() -> None:
    """A 403 carries no file list to probe: the token is good, so the licence is missing."""
    hub = _hub(raises=_http_error(403), extra=_token(valid=True))
    with pytest.raises(hf.LicenceNotAccepted):
        _failing_preflight(hub, token="hf_valid")


def test_a_forbidden_repo_is_gated() -> None:
    with pytest.raises(hf.GatedRepo) as exc:
        _failing_preflight(_hub(raises=_http_error(403)))
    assert exc.value.problem == _GATED_PROBLEM


@pytest.mark.parametrize("code", [401, 404])
def test_missing_repo_without_token(code: int) -> None:
    """The Hub answers a repo that does not exist with a 401 — still a typo, not a licence."""
    with pytest.raises(hf.RepoMissing) as exc:
        _failing_preflight(_hub(raises=_http_error(code)))
    assert not isinstance(exc.value, hf.GatedRepo)
    assert (
        exc.value.problem == "'meta-llama/Llama-3.2-1B' is not on Hugging Face, or it is private."
    )
    assert exc.value.fix == (
        "Check the spelling at https://huggingface.co/meta-llama/Llama-3.2-1B; for a "
        "private repo set HF_TOKEN to a token that can read it."
    )


def test_missing_repo_with_a_valid_token() -> None:
    hub = _hub(raises=_http_error(401), extra=_token(valid=True))
    with pytest.raises(hf.RepoMissing) as exc:
        _failing_preflight(hub, token="hf_valid")
    assert exc.value.problem.endswith("or your token can't see it.")
    assert exc.value.fix == (
        "Check the spelling at https://huggingface.co/meta-llama/Llama-3.2-1B, and that "
        "the token's account has access."
    )


def test_missing_repo_with_a_rejected_token() -> None:
    hub = _hub(raises=_http_error(401), extra=_token(valid=False))
    with pytest.raises(hf.TokenRejected):
        _failing_preflight(hub, token="hf_bad")


def test_a_rejected_env_token_names_hf_token() -> None:
    env = {"HF_TOKEN": "hf_env\n"}
    hub = _hub(raises=_http_error(401), extra=_token(valid=False), environ=env)
    with pytest.raises(hf.TokenRejected) as exc:
        _failing_preflight(hub, token="hf_env")
    assert exc.value.problem == "Hugging Face rejected the token in HF_TOKEN."
    assert exc.value.fix == (
        "Set HF_TOKEN to a valid read token (https://huggingface.co/settings/tokens), "
        "or unset it to use the saved one."
    )


def test_an_unanswered_whoami_does_not_reject_the_token() -> None:
    hub = _hub(raises=_http_error(404), extra={hf.WHOAMI: TimeoutError("slow")})
    with pytest.raises(hf.RepoMissing) as exc:
        _failing_preflight(hub, token="hf_maybe")
    assert exc.value.problem.endswith("or your token can't see it.")


@pytest.mark.parametrize("token", ["", "hf_x"])
def test_a_public_repo_that_failed_to_list_is_a_generic_failure(token: str) -> None:
    # Only the model API is routed: a public repo never needs whoami or a HEAD.
    hub = _hub({"gated": False}, output="ConnectionError: boom")
    with pytest.raises(FriendlyError) as exc:
        _failing_preflight(hub, token=token)
    assert type(exc.value) is FriendlyError
    assert "Could not list" in exc.value.problem
    assert [r.full_url for r in hub.requested] == [_HUB_MODEL]


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.URLError("no network"),
        TimeoutError("timed out"),
        http.client.IncompleteRead(b""),  # a truncated body: not an OSError
    ],
)
def test_an_unreachable_hub_is_hub_unreachable(failure: BaseException) -> None:
    with pytest.raises(hf.HubUnreachable) as exc:
        _failing_preflight(_hub(raises=failure))
    assert exc.value.problem == "Couldn't reach Hugging Face to check 'meta-llama/Llama-3.2-1B'."
    assert exc.value.fix == "Check your internet connection and try again."


@pytest.mark.parametrize("code", [429, 500, 503])
@pytest.mark.parametrize("token", ["", "hf_any"])
def test_another_hub_status_is_a_generic_failure(code: int, token: str) -> None:
    with pytest.raises(FriendlyError) as exc:
        _failing_preflight(_hub(raises=_http_error(code)), token=token)
    assert type(exc.value) is FriendlyError
    assert "Could not list" in exc.value.problem


def test_an_unreadable_hub_answer_is_hub_unreachable() -> None:
    garbled = _hub(reply=FakeResponse(b"<html>rate limited</html>"))
    with pytest.raises(hf.HubUnreachable):
        _failing_preflight(garbled)


def test_cli_wording_alone_never_classifies() -> None:
    with pytest.raises(FriendlyError) as exc:
        _failing_preflight(_hub({"gated": False}, output="404 not found gated 401"))
    assert not isinstance(exc.value, hf.GatedRepo)
    assert "Could not list" in exc.value.problem


def _model_api(answer: Response | BaseException) -> FakeSystem:
    return FakeSystem(urls=routes({_HUB_MODEL: answer}))


def _json(payload: Any) -> FakeResponse:
    return FakeResponse(json.dumps(payload).encode())


@pytest.mark.parametrize(
    ("payload", "token", "expected"),
    [
        ({"gated": "manual"}, "", True),
        ({"gated": "auto"}, "hf_x", True),
        ({"private": True}, "", True),
        ({"gated": False, "private": False}, "", False),
        ({"gated": False, "private": False}, "hf_x", False),
    ],
)
def test_restricted_reads_gated_and_private(payload: Any, token: str, expected: bool) -> None:
    sys = _model_api(_json(payload))
    assert hf.restricted("meta-llama/Llama-3.2-1B", token, sys=sys) is expected
    # One anonymous request: the question is how the repo looks to everyone.
    assert [r.full_url for r in sys.requested] == [_HUB_MODEL]
    assert sys.requested[0].get_header("Authorization") is None
    assert sys.request_timeouts == [5]


@pytest.mark.parametrize("code", [401, 404])
def test_restricted_missing_without_a_token_is_repo_missing(code: int) -> None:
    with pytest.raises(hf.RepoMissing) as exc:
        hf.restricted("meta-llama/Llama-3.2-1B", "", sys=_model_api(_http_error(code)))
    assert (
        exc.value.problem == "'meta-llama/Llama-3.2-1B' is not on Hugging Face, or it is private."
    )


@pytest.mark.parametrize("code", [401, 404])
def test_restricted_missing_with_a_token_is_restricted(code: int) -> None:
    sys = _model_api(_http_error(code))
    assert hf.restricted("meta-llama/Llama-3.2-1B", "hf_x", sys=sys) is True
    assert sys.requested[0].get_header("Authorization") is None


@pytest.mark.parametrize(
    "failure", [urllib.error.URLError("no network"), http.client.IncompleteRead(b"")]
)
def test_restricted_unanswered_is_hub_unreachable(failure: BaseException) -> None:
    with pytest.raises(hf.HubUnreachable):
        hf.restricted("meta-llama/Llama-3.2-1B", "hf_x", sys=_model_api(failure))


@pytest.mark.parametrize("code", [403, 429, 500])
def test_restricted_another_status_is_not_restricted(code: int) -> None:
    assert hf.restricted("meta-llama/Llama-3.2-1B", "", sys=_model_api(_http_error(code))) is False


def test_weight_file_prefers_weights_and_skips_readme() -> None:
    assert hf.weight_file(("README.md", ".gitattributes", "a.gguf")) == "a.gguf"
    assert hf.weight_file(("README.md", "config.json")) == "config.json"
    assert hf.weight_file(("README.md",)) is None
    assert hf.weight_file(()) is None


def test_token_valid_asks_whoami_with_the_token_in_an_unredirected_header() -> None:
    def hub(answer: Response | BaseException) -> FakeSystem:
        return FakeSystem(urls=routes({hf.WHOAMI: answer}))

    sys = hub(FakeResponse(b"{}"))
    assert hf.token_valid("hf_x", sys=sys) is True
    assert sys.requested[0].unredirected_hdrs["Authorization"] == "Bearer hf_x"
    assert "Authorization" not in sys.requested[0].headers
    assert sys.request_timeouts == [5]
    assert hf.token_valid("hf_x", sys=hub(_http_error(401))) is False
    assert hf.token_valid("hf_x", sys=hub(urllib.error.URLError("down"))) is None
    assert hf.token_valid("hf_x", sys=hub(_http_error(500))) is None


def test_the_token_travels_as_a_header_only() -> None:
    hub = _hub({"gated": "manual", "siblings": _SIBLINGS}, extra=_token(valid=False))
    with pytest.raises(hf.TokenRejected):
        _failing_preflight(hub, token="hf_secret")
    request = hub.requested[0]
    assert request.full_url == _HUB_MODEL
    assert request.get_header("Authorization") == "Bearer hf_secret"
    assert "hf_secret" not in request.full_url
    # Unredirected: urllib copies `headers` onto a 30x hop, wherever it points.
    assert "Authorization" not in request.headers
    assert "Authorization" in request.unredirected_hdrs


def test_no_token_sends_no_authorization_header() -> None:
    hub = _hub({"gated": "manual"})
    with pytest.raises(hf.GatedRepo):
        _failing_preflight(hub, token="")
    request = hub.requested[0]
    assert request.get_header("Authorization") is None


def test_a_successful_listing_never_asks_the_hub() -> None:
    # No URL is answered: asking the Hub would raise past every except.
    hub = FakeSystem(stdout={"uv": LISTING})
    hf.preflight("Qwen/Qwen3.5-2B", sys=hub)
    assert hub.requested == []


MIXED_LISTING = json.dumps(
    [
        {"file": "config.json", "size": "1.0K"},
        {"file": "model.safetensors", "size": "2.0G"},
        {"file": "model-Q4_K_M.gguf", "size": "4.0G"},
        {"file": "original/consolidated.00.pth", "size": "3.0G"},
    ]
)


def test_preflight_sizes_only_the_files_download_actually_fetches() -> None:
    """`--dry-run` lists everything (has_gguf needs to see the .gguf), but `download`
    excludes the GGUF/PyTorch twins — so the byte count PR B shows the user and checks
    against free disk must be the post-exclude one, or a repo shipping both is doubled.
    """
    pre = hf.preflight("org/repo", sys=FakeSystem(stdout={"uv": MIXED_LISTING}))
    assert pre.total_bytes == 1_000 + 2_000_000_000 + 4_000_000_000 + 3_000_000_000
    # The .gguf and the original/*.pth are excluded; the safetensors and config are not.
    assert pre.download_bytes == 1_000 + 2_000_000_000


@pytest.mark.parametrize("repo", ["Qwen/Qwen3.8-27B", "mlx-community/x_y.z"])
def test_check_repo_accepts_real_repo_ids(repo: str) -> None:
    assert hf.check_repo(repo) is None


@pytest.mark.parametrize("repo", ["../../x", "a/..", "noslash", "a/b/c", "a b/c", "/x"])
def test_download_dir_refuses_a_bad_repo_id_without_touching_disk(
    repo: str, isolated_home: Path
) -> None:
    with pytest.raises(FriendlyError) as exc:
        hf.download_dir(repo)
    assert "not a Hugging Face repo id" in exc.value.problem
    # Refused before `paths.hf_dir()` could create anything: no traversal, no mkdir.
    assert not (isolated_home / "hf").exists()


@pytest.mark.parametrize("repo", ["../../x", "a/..", "noslash", "a/b/c", "a b/c", "/x"])
def test_preflight_refuses_a_bad_repo_id_before_running_anything(repo: str) -> None:
    sys = FakeSystem(stdout={"uv": LISTING})
    with pytest.raises(FriendlyError):
        hf.preflight(repo, sys=sys)
    assert sys.ran == []


def test_preflight_garbled_listing_is_friendly() -> None:
    with pytest.raises(FriendlyError):
        hf.preflight("org/repo", sys=FakeSystem(stdout={"uv": "not json"}))


def test_download_dir_nests_org_and_repo_under_lepika_home(isolated_home: Path) -> None:
    assert hf.download_dir("Qwen/Qwen3.5-2B") == isolated_home / "hf" / "Qwen" / "Qwen3.5-2B"


def test_download_streams_hf_with_excludes_and_the_token_in_env(isolated_home: Path) -> None:
    dest = isolated_home / "hf" / "org" / "repo"
    sys = FakeSystem()
    hf.download("org/repo", dest, token="hf_secret", sys=sys)
    cmd, kwargs = sys.streamed[0]
    assert cmd[: len(hf.HF_CMD)] == list(hf.HF_CMD)
    assert cmd[len(hf.HF_CMD) :][:4] == ["download", "org/repo", "--local-dir", str(dest)]
    assert cmd.count("--exclude") == len(hf.EXCLUDES)
    assert "hf_secret" not in " ".join(cmd)
    assert kwargs["env"]["HF_TOKEN"] == "hf_secret"
    assert dest.is_dir()
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "hf.download"
    assert entry["result"] == "success"


def test_download_of_named_files_has_no_excludes(isolated_home: Path) -> None:
    dest = isolated_home / "hf" / "org" / "repo"
    sys = FakeSystem()
    hf.download("org/repo", dest, token="hf_secret", files=["a.gguf", "b.gguf"], sys=sys)
    cmd, kwargs = sys.streamed[0]
    assert cmd == [
        *hf.HF_CMD,
        "download",
        "org/repo",
        "a.gguf",
        "b.gguf",
        "--local-dir",
        str(dest),
    ]
    assert "hf_secret" not in " ".join(cmd)
    assert kwargs["env"]["HF_TOKEN"] == "hf_secret"


def test_download_failure_hints_that_a_retry_resumes(isolated_home: Path) -> None:
    with pytest.raises(FriendlyError) as exc:
        hf.download("org/repo", isolated_home / "x", sys=FakeSystem(stream=(1, "boom")))
    assert "resumes" in exc.value.fix
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "hf.download"
    assert entry["result"] == "failed"


def test_token_for_prefers_the_environment_then_the_config() -> None:
    cfg = config.Config(hf_token="from-config")
    assert hf.token_for(cfg, sys=FakeSystem(environ={"HF_TOKEN": "from-env"})) == "from-env"
    assert hf.token_for(cfg, sys=FakeSystem(environ={})) == "from-config"
    assert hf.token_for(config.Config(), sys=FakeSystem()) == ""


# A token-shaped value no test would hold by accident: found anywhere, it leaked.
LOGIN_CANARY = "hf_CANARY0000000000000000000000"


def _login_file(path: Path, text: str = f"{LOGIN_CANARY}\n") -> Path:
    """The file `hf auth login` writes: the token and a newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_token_for_falls_back_to_the_hf_login_file_in_hf_home(tmp_path: Path) -> None:
    _login_file(tmp_path / "hf-home" / "token")
    sys = FakeSystem(environ={"HF_HOME": str(tmp_path / "hf-home")})
    found = hf.token_for(config.Config(), sys=sys) == LOGIN_CANARY
    assert found, "the login file's token was not found under HF_HOME"


def test_token_for_reads_hf_token_path_before_hf_home(tmp_path: Path) -> None:
    _login_file(tmp_path / "hf-home" / "token", "hf_other\n")
    _login_file(tmp_path / "elsewhere" / "tok")
    environ = {
        "HF_HOME": str(tmp_path / "hf-home"),
        "HF_TOKEN_PATH": str(tmp_path / "elsewhere" / "tok"),
    }
    found = hf.token_for(config.Config(), sys=FakeSystem(environ=environ)) == LOGIN_CANARY
    assert found, "HF_TOKEN_PATH did not win over HF_HOME"


def test_token_for_falls_back_to_the_default_login_file() -> None:
    _login_file(Path.home() / ".cache" / "huggingface" / "token")
    found = hf.token_for(config.Config(), sys=FakeSystem()) == LOGIN_CANARY
    assert found, "the default ~/.cache/huggingface/token was not read"


def test_token_for_follows_xdg_cache_home_as_huggingface_hub_does(tmp_path: Path) -> None:
    _login_file(tmp_path / "xdg" / "huggingface" / "token")
    sys = FakeSystem(environ={"XDG_CACHE_HOME": str(tmp_path / "xdg")})
    found = hf.token_for(config.Config(), sys=sys) == LOGIN_CANARY
    assert found, "the login file under XDG_CACHE_HOME was not read"


def test_the_login_file_is_the_last_fallback(tmp_path: Path) -> None:
    _login_file(tmp_path / "hf-home" / "token")
    environ = {"HF_HOME": str(tmp_path / "hf-home")}
    cfg = config.Config(hf_token="from-config")
    # Compared before the assert: a failure would otherwise print the login token.
    config_wins = hf.token_for(cfg, sys=FakeSystem(environ=environ)) == "from-config"
    assert config_wins, "the login file won over config.toml"
    with_env = {**environ, "HF_TOKEN": "from-env"}
    env_wins = hf.token_for(cfg, sys=FakeSystem(environ=with_env)) == "from-env"
    assert env_wins, "the login file won over HF_TOKEN"


@pytest.mark.parametrize("text", ["", "  \n"])
def test_an_empty_login_file_is_no_token(tmp_path: Path, text: str) -> None:
    _login_file(tmp_path / "hf-home" / "token", text)
    sys = FakeSystem(environ={"HF_HOME": str(tmp_path / "hf-home")})
    none = hf.token_for(config.Config(), sys=sys) == ""
    assert none, "an empty login file gave a token"


def _from_token_path(path: Path) -> bool:
    """Is there no token when HF_TOKEN_PATH points at `path`? Never the value itself."""
    sys = FakeSystem(environ={"HF_TOKEN_PATH": str(path)})
    return hf.token_for(config.Config(), sys=sys) == ""


def test_an_unreadable_login_file_is_no_token(tmp_path: Path) -> None:
    # A directory where the file should be.
    (tmp_path / "dir-token").mkdir()
    ignored = _from_token_path(tmp_path / "dir-token")
    assert ignored, "a directory was read as a token"
    _login_file(tmp_path / "bad" / "token").write_bytes(b"\xff\xfe not utf-8")
    ignored = _from_token_path(tmp_path / "bad" / "token")
    assert ignored, "a file that is not UTF-8 gave a token"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes on this OS")
def test_a_pipe_at_the_login_path_is_no_token_and_never_blocks(tmp_path: Path) -> None:
    """Opening a FIFO for reading waits for a writer: one must not hang LePika."""
    fifo = tmp_path / "token"
    os.mkfifo(fifo)
    ignored = _from_token_path(fifo)
    assert ignored, "a named pipe was read as a token"


def test_an_oversized_login_file_is_no_token(tmp_path: Path) -> None:
    big = _login_file(tmp_path / "token", LOGIN_CANARY + "a" * 5000)
    ignored = _from_token_path(big)
    assert ignored, "a login file over 4096 bytes gave a token"


# Only the tail is a parameter: pytest prints a failing test's arguments.
@pytest.mark.parametrize(
    "tail",
    [" second\n", "\tx", "\x01", "\u00e9"],
    ids=["space", "tab", "control", "non-ascii"],
)
def test_a_login_token_that_cannot_be_a_header_is_no_token(tmp_path: Path, tail: str) -> None:
    """http.client quotes a bad header value in its error: such a token is never used."""
    ignored = _from_token_path(_login_file(tmp_path / "token", LOGIN_CANARY + tail))
    assert ignored, "a token that cannot be sent as a header was used"


def test_an_unusable_hf_token_or_saved_token_is_skipped() -> None:
    """The same check covers HF_TOKEN and config.toml: the next source answers."""
    cfg = config.Config(hf_token="hf_saved")
    environ = {"HF_TOKEN": f"{LOGIN_CANARY} {LOGIN_CANARY}"}
    skipped = hf.token_for(cfg, sys=FakeSystem(environ=environ)) == "hf_saved"
    assert skipped, "an HF_TOKEN with a space inside was used"
    broken = config.Config(hf_token=f"{LOGIN_CANARY}\x00")
    none = hf.token_for(broken, sys=FakeSystem()) == ""
    assert none, "a saved token with a control character was used"


def test_ask_token_asks_privately_and_saves_nothing(isolated_home: Path) -> None:
    fake = FakeUI(secrets=[" hf_new "])
    assert hf.ask_token(ui=fake) == "hf_new"
    # No reason in the prompt: it follows a gated repo and a rejected token alike.
    assert fake.secret_prompts == ["Hugging Face token for this repo (Enter to cancel)"]
    assert fake.asked == []
    assert not config.config_path().exists()


def _gated_until_a_token(
    monkeypatch: pytest.MonkeyPatch, calls: list[str] | None = None
) -> hf.Preflight:
    listed = hf.Preflight(files=("model.safetensors",), total_bytes=1, download_bytes=1)

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if calls is not None:
            calls.append(token)
        if not token:
            raise hf.GatedRepo("'x/y' is gated or private on Hugging Face.", "Accept its licence.")
        return listed

    monkeypatch.setattr(hf, "preflight", preflight)
    return listed


def test_preflight_with_token_saves_a_typed_token_at_once(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A credential, saved the moment it is typed — and handed back with the rest kept."""
    calls: list[str] = []
    listed = _gated_until_a_token(monkeypatch, calls)
    cfg = config.Config(model="kept:model")
    pre, token, now = acquire.preflight_with_token(
        "x/y", cfg, sys=FakeSystem(), ui=FakeUI(secrets=[" hf_new "])
    )
    assert (pre, token, calls) == (listed, "hf_new", ["", "hf_new"])
    assert now == config.Config(model="kept:model", hf_token="hf_new")
    assert config.load() == now


def test_ask_token_empty_answer_saves_nothing(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    assert hf.ask_token(ui=FakeUI(secrets=[""])) == ""
    monkeypatch.setattr(hf, "preflight", _gated)
    with pytest.raises(hf.GatedRepo) as exc:
        acquire.preflight_with_token(
            "x/y", config.Config(), sys=FakeSystem(), ui=FakeUI(secrets=[""])
        )
    # Enter at a real prompt: the error that asked, with its "paste it" way round.
    assert "paste it" in exc.value.fix
    assert not config.config_path().exists()


def test_token_prompt_without_a_terminal_answers_none(isolated_home: Path) -> None:
    assert hf.ask_token(ui=FakeUI(no_terminal=True)) is None
    assert not config.config_path().exists()


def _gated(repo: str, token: str = "", **k: Any) -> hf.Preflight:
    if token:
        raise AssertionError("no token was typed, so none may be sent")
    raise hf.gated_repo(repo)


def _assert_points_to_hf_token(error: FriendlyError) -> None:
    assert "set HF_TOKEN" in error.fix
    assert "no terminal here" in error.fix
    assert "paste" not in error.fix


def test_gated_repo_with_no_terminal_points_to_hf_token(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(hf, "preflight", _gated)
    with pytest.raises(hf.GatedRepo) as exc:
        acquire.preflight_with_token(
            "x/y", config.Config(), sys=FakeSystem(), ui=FakeUI(no_terminal=True)
        )
    assert exc.value.problem == hf.gated_repo("x/y").problem
    assert exc.value.fix == (
        "Accept its licence at https://huggingface.co/x/y, create a read token at "
        "https://huggingface.co/settings/tokens, then set HF_TOKEN to it and run the same "
        "command again — there is no terminal here to type it privately."
    )
    _assert_points_to_hf_token(exc.value)
    assert not config.config_path().exists()


def test_rejected_saved_token_with_no_terminal_points_to_hf_token(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(hf_token="hf_old"))
    _preflight_by_token(monkeypatch, {"hf_old": hf.token_rejected(from_env=False)})
    with pytest.raises(hf.TokenRejected) as exc:
        acquire.preflight_with_token(
            "x/y", config.load(), sys=FakeSystem(), ui=FakeUI(no_terminal=True)
        )
    assert exc.value.problem == "Hugging Face rejected the token."
    assert exc.value.fix == (
        "Create a new read token at https://huggingface.co/settings/tokens, set HF_TOKEN to "
        "it and run the same command again — there is no terminal here to type it privately."
    )
    _assert_points_to_hf_token(exc.value)
    assert config.load().hf_token == "hf_old"


def _preflight_by_token(
    monkeypatch: pytest.MonkeyPatch, answers: dict[str, FriendlyError | hf.Preflight]
) -> list[str]:
    """`hf.preflight` faked per token: an error is raised, a listing returned.

    Without a token the repo is gated unless `answers` says otherwise: the token is
    only ever tried once the anonymous listing was refused.
    """
    calls: list[str] = []
    answers = {"": hf.gated_repo("x/y"), **answers}

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        calls.append(token)
        found = answers[token]
        if isinstance(found, FriendlyError):
            raise found
        return found

    monkeypatch.setattr(hf, "preflight", preflight)
    return calls


_LISTED = hf.Preflight(files=("model.safetensors",), total_bytes=1, download_bytes=1)


def test_rejected_saved_token_is_asked_again_once(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    calls = _preflight_by_token(
        monkeypatch, {"hf_old": hf.token_rejected(from_env=False), "hf_new": _LISTED}
    )
    ui = FakeUI(secrets=["hf_new"])
    pre, token, now = acquire.preflight_with_token(
        "x/y", config.Config(hf_token="hf_old"), sys=FakeSystem(), ui=ui
    )
    assert (pre, token, calls) == (_LISTED, "hf_new", ["", "hf_old", "hf_new"])
    assert now.hf_token == "hf_new"
    assert config.load().hf_token == "hf_new"
    assert len(ui.secret_prompts) == 1


def test_rejected_saved_token_and_empty_answer_reraises_the_rejection(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _preflight_by_token(monkeypatch, {"hf_old": hf.token_rejected(from_env=False)})
    with pytest.raises(hf.TokenRejected) as exc:
        acquire.preflight_with_token(
            "x/y", config.Config(hf_token="hf_old"), sys=FakeSystem(), ui=FakeUI(secrets=[""])
        )
    assert "paste it" in exc.value.fix
    assert not config.config_path().exists()


def _never_asked(*a: Any, **k: Any) -> str:
    raise AssertionError("the token prompt must not appear")


def test_rejected_env_token_is_never_prompted(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _preflight_by_token(monkeypatch, {"hf_env": hf.token_rejected(from_env=False)})
    with pytest.raises(hf.TokenRejected) as exc:
        acquire.preflight_with_token(
            "x/y",
            config.Config(),
            sys=FakeSystem(environ={"HF_TOKEN": "hf_env"}),
            ui=FakeUI(secret_reader=_never_asked),
        )
    assert exc.value.problem == "Hugging Face rejected the token in HF_TOKEN."


@pytest.mark.parametrize(
    "make",
    [
        lambda: hf.licence_not_accepted("x/y"),
        lambda: hf.repo_missing("x/y", token_sent=True),
        lambda: hf.hub_unreachable("x/y"),
    ],
)
def test_errors_a_token_cannot_fix_are_never_prompted(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, make: Callable[[], FriendlyError]
) -> None:
    """A token can't help these: whatever the Hub said is the answer, with no prompt."""
    error = make()
    _preflight_by_token(monkeypatch, {"hf_valid": error})
    with pytest.raises(type(error)):
        acquire.preflight_with_token(
            "x/y",
            config.Config(hf_token="hf_valid"),
            sys=FakeSystem(),
            ui=FakeUI(secret_reader=_never_asked),
        )
