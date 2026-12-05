from __future__ import annotations

import hashlib
import importlib.resources
import io
import json
import urllib.error
import urllib.request
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, routes

from lepika import engine, paths
from lepika.errors import FriendlyError
from lepika.models import ModelRef
from lepika.system import Response


def answering(
    table: dict[str, Response | BaseException],
    *,
    url: str = "http://x",
    stream: tuple[int, str] = (0, ""),
) -> FakeSystem:
    """An engine at `url` that answers each listed path, and nothing else."""
    return FakeSystem(urls=routes({url + path: v for path, v in table.items()}), stream=stream)


def serving(path: str, body: bytes) -> FakeSystem:
    """An engine at http://x that answers `path` with `body`."""
    return answering({path: FakeResponse(body)})


def test_list_models_parses_tags() -> None:
    body = json.dumps({"models": [{"name": "qwen3:8b", "size": 5_000_000_000}]}).encode()
    assert engine.list_models("http://x", sys=serving("/api/tags", body)) == [
        ("qwen3:8b", 5_000_000_000)
    ]


def test_list_models_sends_bearer_key() -> None:
    sys = serving("/api/tags", b'{"models": []}')
    engine.list_models("http://x", key="k", sys=sys)
    seen = sys.requested
    assert seen[0].full_url == "http://x/api/tags"
    assert seen[0].get_header("Authorization") == "Bearer k"


def test_engine_request_key_is_unredirected() -> None:
    """Unredirected, so a 30x answer never carries the key on to another host."""
    request = engine._request("http://x", "/api/tags", "canary-key-123")
    sent = request.unredirected_hdrs.get("Authorization") == "Bearer canary-key-123"
    assert sent, "key not sent as an unredirected header"
    assert "Authorization" not in request.headers


def test_redirect_drops_engine_key() -> None:
    request = engine._request("http://x", "/api/tags", "canary-key-123")
    new = urllib.request.HTTPRedirectHandler().redirect_request(
        request, None, 302, "Found", {}, "http://elsewhere.example/x"
    )
    assert new is not None
    values = [v for _, v in new.header_items()]
    leaked = any("canary-key-123" in v for v in values)
    assert not leaked, "canary leaked"


def test_list_models_unreachable_is_friendly() -> None:
    with pytest.raises(FriendlyError) as exc:
        engine.list_models("http://x", sys=answering({"/api/tags": OSError("refused")}))
    assert "lepika doctor" in exc.value.fix


def test_an_unreachable_remote_engine_is_not_told_to_run_lepika_up() -> None:
    """`lepika up` never starts someone else's engine (rule 9), so that hint is wrong."""
    down = answering({"/api/tags": urllib.error.URLError("refused")}, url="http://gpu-box:11435")
    with pytest.raises(FriendlyError) as exc:
        engine.list_models("http://gpu-box:11435", key="k", sys=down, managed=False)
    assert "gpu-box" in exc.value.problem
    assert "lepika up" not in exc.value.fix
    assert "`lepika connect http://gpu-box:11435`" in exc.value.fix
    assert "--key" not in exc.value.fix
    assert "lepika connect --local" in exc.value.fix


def test_an_unreachable_managed_engine_still_says_lepika_up() -> None:
    down = answering({"/api/tags": urllib.error.URLError("refused")}, url="http://127.0.0.1:11434")
    with pytest.raises(FriendlyError) as exc:
        engine.list_models("http://127.0.0.1:11434", sys=down)
    assert "lepika up" in exc.value.fix


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("qwen3", "qwen3:latest", True),
        ("qwen3:8b", "qwen3:8b", True),
        ("qwen3:8b", "qwen3:latest", False),
        ("hf.co/org/repo-GGUF", "hf.co/org/repo-GGUF:latest", True),
        ("hf.co/org/repo-GGUF:Q4_K_M", "hf.co/org/repo-GGUF", False),
        ("qwen3", "qwen3.5", False),
        ("Qwen/Qwen3.5-2B", "qwen/qwen3.5-2b:latest", True),
        ("Qwen/Qwen3.5-2B", "qwen/qwen3.5-4b:latest", False),
    ],
)
def test_same_model_treats_a_missing_tag_as_latest(a: str, b: str, same: bool) -> None:
    """Ollama stores an untagged ref as `name:latest` and lists it that way.

    It also lower-cases the name on create, so an imported `Qwen/Qwen3.5-2B` comes
    back from `/api/tags` as `qwen/qwen3.5-2b:latest`.
    """
    assert engine.same_model(a, b) is same


def test_delete_model_uses_delete_verb_and_json_body() -> None:
    sys = serving("/api/delete", b"")
    engine.delete_model("http://x", "qwen3:8b", sys=sys)
    req = sys.requested[0]
    assert req.get_method() == "DELETE"
    assert req.full_url == "http://x/api/delete"
    assert json.loads(req.data) == {"model": "qwen3:8b"}


def test_delete_missing_model_is_friendly() -> None:
    not_found = urllib.error.HTTPError("http://x/api/delete", 404, "Not Found", {}, None)  # type: ignore[arg-type]
    with pytest.raises(FriendlyError) as exc:
        engine.delete_model("http://x", "nope:1b", sys=answering({"/api/delete": not_found}))
    assert "not installed" in exc.value.problem


def test_pull_streams_progress_and_finishes_on_success() -> None:
    lines = [
        {"status": "pulling manifest"},
        {"status": "pulling abc", "digest": "abc", "total": 100, "completed": 40},
        {"status": "pulling abc", "digest": "abc", "total": 100, "completed": 100},
        {"status": "success"},
    ]
    body = "\n".join(json.dumps(line) for line in lines).encode()
    ui = FakeUI()
    engine.pull_model(
        "http://x",
        ModelRef(raw="qwen3:8b", kind="ollama"),
        sys=serving("/api/pull", body),
        ui=ui,
    )
    assert ui.progress_labels == ["qwen3:8b"]
    assert ui.reports == [(40, 100), (100, 100)]


def test_pull_draws_no_bar_when_the_engine_is_unreachable() -> None:
    ui = FakeUI()
    with pytest.raises(FriendlyError):
        engine.pull_model(
            "http://x",
            ModelRef(raw="qwen3:8b", kind="ollama"),
            sys=answering({"/api/pull": OSError("connection refused")}),
            ui=ui,
        )
    assert ui.progress_labels == []


def test_pull_error_line_is_friendly() -> None:
    body = json.dumps({"error": "pull model manifest: file does not exist"}).encode()
    with pytest.raises(FriendlyError) as exc:
        engine.pull_model(
            "http://x",
            ModelRef(raw="nope:1b", kind="ollama"),
            sys=serving("/api/pull", body),
            ui=FakeUI(),
        )
    assert "nope:1b" in exc.value.problem
    assert "GGUF" in exc.value.fix


def test_pull_that_ends_without_success_is_friendly() -> None:
    body = json.dumps({"status": "pulling manifest"}).encode()
    with pytest.raises(FriendlyError):
        engine.pull_model(
            "http://x",
            ModelRef(raw="q:1b", kind="ollama"),
            sys=serving("/api/pull", body),
            ui=FakeUI(),
        )


def test_pull_sends_stream_true_and_timeout_is_generous() -> None:
    body = json.dumps({"status": "success"}).encode()
    sys = serving("/api/pull", body)
    engine.pull_model("http://x", ModelRef(raw="q:1b", kind="ollama"), sys=sys, ui=FakeUI())
    seen = sys.requested
    assert json.loads(seen[0].data) == {"model": "q:1b", "stream": True}
    assert sys.request_timeouts == [engine._PULL_IDLE_TIMEOUT]


def test_pull_that_dies_mid_stream_is_friendly() -> None:
    """The read timeout fires while iterating, long after the opener returned."""
    exploding = FakeResponse(fails=TimeoutError("timed out"))
    with pytest.raises(FriendlyError) as exc:
        engine.pull_model(
            "http://x",
            ModelRef(raw="qwen3:8b", kind="ollama"),
            sys=answering({"/api/pull": exploding}),
            ui=FakeUI(),
        )
    assert "qwen3:8b" in exc.value.problem


def test_pull_with_a_malformed_line_is_friendly() -> None:
    """A truncated stream ends mid-JSON; that must not surface as a JSONDecodeError."""
    with pytest.raises(FriendlyError) as exc:
        engine.pull_model(
            "http://x",
            ModelRef(raw="q:1b", kind="ollama"),
            sys=serving("/api/pull", b'{"status": "pulling ma'),
            ui=FakeUI(),
        )
    assert "q:1b" in exc.value.problem


@pytest.mark.parametrize("payload", [b"[]", b'{"models": [{"size": 1}]}', b"not json"])
def test_list_models_with_an_unreadable_reply_is_friendly(payload: bytes) -> None:
    """Something is answering, but it is not an Ollama /api/tags — never a traceback."""
    with pytest.raises(FriendlyError) as exc:
        engine.list_models("http://x", sys=serving("/api/tags", payload))
    assert "lepika doctor" in exc.value.fix


def rejecting(code: int) -> FakeSystem:
    """An engine that answers every request with `code`."""

    def refuse(req: Any) -> Any:
        raise urllib.error.HTTPError(req.full_url, code, "Unauthorized", {}, None)  # type: ignore[arg-type]

    return FakeSystem(urls=refuse)


CALLS: list[tuple[str, Any]] = [
    ("list_models", lambda sys: engine.list_models("http://gpu-box:11435", sys=sys)),
    (
        "delete_model",
        lambda sys: engine.delete_model("http://gpu-box:11435", "q:1b", sys=sys),
    ),
    (
        "pull_model",
        lambda sys: engine.pull_model(
            "http://gpu-box:11435", ModelRef(raw="q:1b", kind="ollama"), sys=sys, ui=FakeUI()
        ),
    ),
]


@pytest.mark.parametrize("name,call", CALLS, ids=[c[0] for c in CALLS])
@pytest.mark.parametrize("code", [401, 403])
def test_a_rejected_key_is_named_as_such(name: str, call: Any, code: int) -> None:
    """`lepika up` cannot fix someone else's engine saying no to our key."""
    with pytest.raises(FriendlyError) as exc:
        call(rejecting(code))
    assert exc.value.problem == "The engine at http://gpu-box:11435 rejected the API key."
    assert "`lepika connect http://gpu-box:11435`" in exc.value.fix
    assert "LEPIKA_ENGINE_KEY" in exc.value.fix
    assert "--key" not in exc.value.fix


@pytest.mark.parametrize("name,call", CALLS, ids=[c[0] for c in CALLS])
def test_a_server_error_is_still_unreachable(name: str, call: Any) -> None:
    with pytest.raises(FriendlyError) as exc:
        call(rejecting(500))
    assert "Could not reach the engine" in exc.value.problem


def test_human_size() -> None:
    assert engine.human_size(512) == "512 B"
    assert engine.human_size(4_700_000_000) == "4.7 GB"


def test_pull_of_full_weight_hf_repo_says_use_a_gguf_build() -> None:
    # Ollama's exact refusal for a safetensors repo (e.g. hf.co/Qwen/Qwen3.8-27B):
    # the URL is valid and the network is fine, so the generic hint would mislead.
    refusal = '{"error":"Repository is not GGUF or is not compatible with llama.cpp"}'
    body = json.dumps({"error": f"pull model manifest: 400: {refusal}"}).encode()
    with pytest.raises(engine.NotGGUF) as exc:
        engine.pull_model(
            "http://x",
            ModelRef(raw="hf.co/Qwen/Qwen3.8-27B", kind="hf_gguf"),
            sys=serving("/api/pull", body),
            ui=FakeUI(),
        )
    assert "full weights" in exc.value.problem
    assert "Qwen3.8-27B-GGUF" in exc.value.fix
    assert "internet" not in exc.value.fix
    assert isinstance(exc.value, FriendlyError)


def test_not_gguf_is_the_full_weights_error_a_pull_gets() -> None:
    error = engine.not_gguf(ModelRef(raw="hf.co/Qwen/Qwen3.8-27B", kind="hf_gguf"))
    assert isinstance(error, engine.NotGGUF)
    assert error.problem == (
        "'hf.co/Qwen/Qwen3.8-27B' ships full weights (safetensors), which Ollama cannot run."
    )
    assert "Qwen3.8-27B-GGUF" in error.fix


_REALM = 'pull model manifest: realm host "huggingface.co" does not match original host "hf.co"'


def _pull(ref: ModelRef, sys: FakeSystem) -> None:
    engine.pull_model("http://x", ref, sys=sys, ui=FakeUI())


def test_an_hf_pull_refused_by_the_engine_is_pull_refused() -> None:
    """What a gated, private or missing hf.co repo gets from Ollama — decided by the
    error event and the ref's kind, never by the wording."""
    refused = json.dumps({"error": _REALM}).encode()
    hf_ref = ModelRef("hf.co/a/b-GGUF", "hf_gguf")
    with pytest.raises(engine.PullRefused) as exc:
        _pull(hf_ref, serving("/api/pull", refused))
    assert isinstance(exc.value, FriendlyError)
    assert "hf.co/a/b-GGUF" in exc.value.problem
    assert "GGUF" in exc.value.fix

    with pytest.raises(FriendlyError) as plain:
        _pull(ModelRef("nope:1b", "ollama"), serving("/api/pull", refused))
    assert not isinstance(plain.value, engine.PullRefused)

    not_gguf = json.dumps({"error": "Repository is not GGUF"}).encode()
    with pytest.raises(engine.NotGGUF):
        _pull(hf_ref, serving("/api/pull", not_gguf))

    dropped = answering({"/api/pull": FakeResponse(fails=TimeoutError("timed out"))})
    with pytest.raises(FriendlyError) as cut:
        _pull(hf_ref, dropped)
    assert not isinstance(cut.value, engine.PullRefused)

    early = serving("/api/pull", json.dumps({"status": "pulling manifest"}).encode())
    with pytest.raises(FriendlyError) as ended:
        _pull(hf_ref, early)
    assert not isinstance(ended.value, engine.PullRefused)


def test_version_reads_api_version() -> None:
    body = json.dumps({"version": "0.33.0"}).encode()
    assert engine.version("http://x", sys=serving("/api/version", body)) == "0.33.0"


def _runner_failure(url: str) -> urllib.error.HTTPError:
    """Ollama's 500 when the MLX runner cannot load, with its JSON error body."""
    detail = "mlx runner failed: Error: MLX not available: failed to load MLX dynamic library"
    return urllib.error.HTTPError(
        url,
        500,
        "Internal Server Error",
        {},  # type: ignore[arg-type]
        io.BytesIO(json.dumps({"error": detail}).encode()),
    )


def test_load_model_posts_generate_and_maps_a_runner_failure() -> None:
    ok = serving("/api/generate", json.dumps({"done": True}).encode())
    engine.load_model("http://x", "Qwen/Qwen3.5-2B", sys=ok)
    seen = ok.requested
    assert seen[0].full_url == "http://x/api/generate"
    assert json.loads(seen[0].data)["model"] == "Qwen/Qwen3.5-2B"

    mlx_missing = answering({"/api/generate": _runner_failure("http://x/api/generate")})
    with pytest.raises(FriendlyError) as exc:
        engine.load_model("http://x", "Qwen/Qwen3.5-2B", sys=mlx_missing)
    assert "MLX engine" in exc.value.problem


def test_show_returns_capabilities_and_template() -> None:
    body = {"capabilities": ["completion", "thinking"], "template": "<|im_start|>{{ x }}"}
    sys = serving("/api/show", json.dumps(body).encode())
    assert engine.show("http://x", "o/r", sys=sys) == (
        ["completion", "thinking"],
        "<|im_start|>{{ x }}",
    )
    req = sys.requested[0]
    assert req.full_url.endswith("/api/show")
    assert json.loads(req.data)["model"] == "o/r"


def test_show_missing_fields_read_as_empty() -> None:
    assert engine.show("http://x", "o/r", sys=serving("/api/show", b"{}")) == ([], "")


def test_show_failure_reads_as_none() -> None:
    """Diagnostics must never break the pull that just succeeded."""
    down = answering({"/api/show": urllib.error.URLError("down")})
    assert engine.show("http://x", "o/r", sys=down) is None


def test_chatml_tools_template_ships_in_the_package() -> None:
    text = engine.chatml_tools_template()
    assert ".Tools" in text and ".ToolCalls" in text
    assert "<|im_start|>" in text


def test_chatml_tools_template_missing_from_the_install_is_friendly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken install must not surface as a raw traceback: `_ensure_tools` runs
    after a pull already succeeded and only knows how to swallow a FriendlyError."""

    class _Missing:
        def joinpath(self, _name: str) -> _Missing:
            return self

        def read_text(self, encoding: str = "utf-8") -> str:
            raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(importlib.resources, "files", lambda _pkg: _Missing())
    with pytest.raises(FriendlyError) as excinfo:
        engine.chatml_tools_template()
    assert excinfo.value.fix


def test_retemplate_rebuilds_the_model_with_the_given_template() -> None:
    seen: dict[str, Any] = {}

    def look(cmd: list[str], cwd: Path | None) -> None:
        # Read while the staging TemporaryDirectory is alive — gone once it returns.
        assert cwd is not None
        seen["modelfile"] = (cwd / "Modelfile").read_text()

    sys = FakeSystem(while_streaming=look)
    engine.retemplate("http://x", "hf.co/o/r-GGUF:Q4", "TPL {{ .Tools }}", sys=sys)
    seen["cmd"], kwargs = sys.streamed[0]
    seen["env"] = kwargs["env"]
    assert seen["cmd"] == ["ollama", "create", "hf.co/o/r-GGUF:Q4"]
    assert seen["env"]["OLLAMA_HOST"] == "http://x"
    assert seen["modelfile"].startswith("FROM hf.co/o/r-GGUF:Q4\n")
    assert 'TEMPLATE """TPL {{ .Tools }}"""' in seen["modelfile"]


def _standalone_ollama() -> str:
    """LePika's own Ollama build on Windows, with nothing named `ollama` on PATH."""
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_bytes(b"MZ")
    return str(exe)


def test_retemplate_runs_the_standalone_ollama_on_windows() -> None:
    exe = _standalone_ollama()
    sys = FakeSystem(platform="win32")
    engine.retemplate("http://x", "o/r", "TPL", sys=sys)
    assert sys.streamed[0][0] == [exe, "create", "o/r"]


def test_import_model_runs_the_standalone_ollama_on_windows(tmp_path: Path) -> None:
    exe = _standalone_ollama()
    sys = _versioned("0.33.0")
    sys.platform_tag = "win32"
    engine.import_model("http://x", "Qwen/Qwen3.5-2B", tmp_path, sys=sys)
    assert sys.streamed[0][0][:2] == [exe, "create"]


def test_retemplate_failure_is_friendly() -> None:
    with pytest.raises(FriendlyError):
        engine.retemplate("http://x", "o/r", "TPL", sys=FakeSystem(stream=(1, "boom")))


def _versioned(text: str, stream: tuple[int, str] = (0, "")) -> FakeSystem:
    """An engine answering /api/version with `text` and /api/generate with success;
    `ollama create` exits with `stream`'s code and tail."""
    return answering(
        {
            "/api/version": FakeResponse(json.dumps({"version": text}).encode()),
            "/api/generate": FakeResponse(json.dumps({"done": True}).encode()),
        },
        stream=stream,
    )


def test_import_model_writes_a_modelfile_and_runs_ollama_create(tmp_path: Path) -> None:
    sys = _versioned("0.33.0")
    engine.import_model("http://x", "Qwen/Qwen3.5-2B", tmp_path, sys=sys)
    assert (tmp_path / "Modelfile").read_text() == "FROM .\n"
    cmd, kwargs = sys.streamed[0]
    assert cmd == ["ollama", "create", "Qwen/Qwen3.5-2B", "--experimental", "-q", "nvfp4"]
    assert kwargs["cwd"] == tmp_path
    assert kwargs["env"]["OLLAMA_HOST"] == "http://x"
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "engine.import"
    assert entry["result"] == "success"


def test_engine_create_env_is_from_table(tmp_path: Path) -> None:
    sys = _versioned("0.33.0")
    sys.environ = {"HF_TOKEN": "canary", "PATH": "/bin"}
    engine.import_model("http://x", "Qwen/Qwen3.5-2B", tmp_path, sys=sys)
    engine.retemplate("http://x", "Qwen/Qwen3.5-2B", "TPL", sys=sys)
    assert [cmd[:2] for cmd, _ in sys.streamed] == [["ollama", "create"]] * 2
    for _, kwargs in sys.streamed:
        env = kwargs["env"]
        assert env["OLLAMA_NO_CLOUD"] == "1"
        assert env["OLLAMA_HOST"] == "http://x"
        assert env["PATH"] == "/bin"
        leaked = "HF_TOKEN" in env
        assert not leaked, "canary leaked"


def test_import_model_logs_and_raises_when_the_imported_model_will_not_load(
    tmp_path: Path,
) -> None:
    """`ollama create` succeeded but the artifact will not run: still one import line."""
    sys = answering(
        {
            "/api/version": FakeResponse(json.dumps({"version": "0.33.0"}).encode()),
            "/api/generate": _runner_failure("http://x/api/generate"),
        }
    )
    with pytest.raises(FriendlyError) as exc:
        engine.import_model("http://x", "o/r", tmp_path, sys=sys)
    assert "MLX engine" in exc.value.problem
    assert len(sys.streamed) == 1
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "engine.import"
    assert "MLX" in entry["result"]


def test_import_model_not_owned_never_writes_into_the_source(tmp_path: Path) -> None:
    """A folder the user owns is read, not staged: the Modelfile lives in a temp cwd."""
    seen: dict[str, Any] = {}

    def look(cmd: list[str], cwd: Path | None) -> None:
        assert cwd is not None
        # Read while the TemporaryDirectory is alive — it is gone once import_model returns.
        seen["cwd"] = cwd
        seen["modelfile"] = (cwd / "Modelfile").read_text()

    sys = _versioned("0.33.0")
    sys.while_streaming = look
    engine.import_model("http://x", "local-model", tmp_path, owned=False, sys=sys)
    assert not (tmp_path / "Modelfile").exists()
    assert seen["cwd"] != tmp_path
    assert seen["modelfile"] == f"FROM {tmp_path.resolve()}\n"


def test_import_model_logs_where_the_weights_came_from(tmp_path: Path) -> None:
    engine.import_model("http://x", "o/r", tmp_path, sys=_versioned("0.33.0"))
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["source"] == str(tmp_path)


def test_version_tuple_pads_a_short_version() -> None:
    """`0.32` means 0.32.0; unpadded it sorts below the floor and would be refused."""
    assert engine._version_tuple("0.32") == (0, 32, 0)


def test_import_model_accepts_a_two_component_version(tmp_path: Path) -> None:
    sys = _versioned("0.32")
    engine.import_model("http://x", "o/r", tmp_path, sys=sys)
    assert len(sys.streamed) == 1


def test_import_model_quantizes_with_the_quant_it_is_given(tmp_path: Path) -> None:
    sys = _versioned("0.33.0")
    engine.import_model("http://x", "o/r", tmp_path, quant="int4", sys=sys)
    assert sys.streamed[0][0][-2:] == ["-q", "int4"]


def test_import_model_without_a_quant_imports_the_source_as_is(tmp_path: Path) -> None:
    """A pre-quantized checkpoint: Ollama refuses `-q` on it but imports it bare."""
    sys = _versioned("0.33.0")
    engine.import_model("http://x", "o/r", tmp_path, quant=None, sys=sys)
    assert sys.streamed[0][0] == ["ollama", "create", "o/r", "--experimental"]


def test_import_model_refuses_an_old_ollama(tmp_path: Path) -> None:
    sys = _versioned("0.31.2")
    with pytest.raises(FriendlyError) as exc:
        engine.import_model("http://x", "o/r", tmp_path, sys=sys)
    assert "0.32" in exc.value.problem
    assert "lepika update" in exc.value.fix
    assert sys.streamed == []


@pytest.mark.parametrize(
    ("tail", "needle"),
    [
        ('Error: unsupported architecture "FooForCausalLM"', "architecture"),
        ("Error: /w is not a supported safetensors model directory", "architecture"),
        ("Error: something else", "Import of o/r failed"),
    ],
)
def test_import_model_maps_create_failures(tmp_path: Path, tail: str, needle: str) -> None:
    with pytest.raises(FriendlyError) as exc:
        engine.import_model("http://x", "o/r", tmp_path, sys=_versioned("0.33.0", (1, tail)))
    assert needle in exc.value.problem


@pytest.mark.parametrize(
    ("owned", "kept"),
    [(True, True), (False, False)],
)
def test_import_model_only_promises_a_kept_download_for_its_own_staging(
    tmp_path: Path, owned: bool, kept: bool
) -> None:
    """`~/.lepika/hf` is kept for a retry; the user's own folder was never downloaded."""
    failing = _versioned("0.33.0", (1, "Error: something else"))
    with pytest.raises(FriendlyError) as exc:
        engine.import_model("http://x", "o/r", tmp_path, owned=owned, sys=failing)
    assert ("the download is kept" in exc.value.fix) is kept
    assert "Run the same command again" in exc.value.fix


BLOB_BYTES = b"GGUF\x03\x00\x00\x00 a few bytes of weights"
BLOB_HEX = hashlib.sha256(BLOB_BYTES).hexdigest()
BLOB_URL = f"http://x/api/blobs/sha256:{BLOB_HEX}"


def _http_error(url: str, code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, code, "status", {}, None)  # type: ignore[arg-type]


class GgufEngine:
    """An engine at http://x for `create_from_gguf`: HEAD and POST share the blob URL.

    The upload body is read while the request is "sent", as urllib would, and its
    digest kept: the reader is closed once the call returns.
    """

    def __init__(
        self,
        head: Response | BaseException,
        create: Response | BaseException | None = None,
        *,
        upload: Response | BaseException | None = None,
        known: Collection[str] = (),
    ) -> None:
        self.head = head  # every blob's HEAD answer, except the `known` digests' 200
        self.known = known
        self.create = create or FakeResponse(b'{"status":"success"}\n')
        self.upload = upload or FakeResponse(status=201)
        self.uploaded: list[str] = []
        self.sys = FakeSystem(urls=self.answer)

    def answer(self, request: Any) -> Response:
        found: Response | BaseException
        blob = request.full_url.startswith("http://x/api/blobs/sha256:")
        if blob and request.get_method() == "HEAD":
            known = request.full_url.rsplit(":", 1)[1] in self.known
            found = FakeResponse() if known else self.head
        elif blob and request.get_method() == "POST":
            # Read as http.client sends it: in blocks, until an empty read.
            sent = b"".join(iter(lambda: request.data.read(8192), b""))
            digest = hashlib.sha256(sent).hexdigest()
            assert request.full_url.endswith(digest)
            self.uploaded.append(digest)
            found = self.upload
        elif request.full_url == "http://x/api/create":
            found = self.create
        else:
            raise AssertionError(f"unexpected {request.get_method()} {request.full_url}")
        if isinstance(found, BaseException):
            raise found
        return found


def _gguf(tmp_path: Path, name: str = "m.gguf", data: bytes = BLOB_BYTES) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def _build(fake: GgufEngine, tmp_path: Path, *, managed: bool = True) -> FriendlyError:
    """The FriendlyError `create_from_gguf` raises for one file against `fake`."""
    with pytest.raises(FriendlyError) as exc:
        engine.create_from_gguf(
            "http://x",
            "hf.co/a/b:q4",
            [_gguf(tmp_path)],
            managed=managed,
            sys=fake.sys,
            ui=FakeUI(),
        )
    return exc.value


def _http_error_with(code: int, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "status", {}, io.BytesIO(body))  # type: ignore[arg-type]


def test_two_files_are_each_uploaded_unless_known_and_both_named(tmp_path: Path) -> None:
    other = b"GGUF second shard"
    other_hex = hashlib.sha256(other).hexdigest()
    fake = GgufEngine(head=_http_error(BLOB_URL, 404), known={BLOB_HEX})
    files = [_gguf(tmp_path), _gguf(tmp_path, "m-2.gguf", other)]
    engine.create_from_gguf("http://x", "hf.co/a/b:q4", files, sys=fake.sys, ui=FakeUI())
    assert fake.uploaded == [other_hex]
    assert json.loads(fake.sys.requested[-1].data)["files"] == {  # type: ignore[arg-type]
        "m.gguf": f"sha256:{BLOB_HEX}",
        "m-2.gguf": f"sha256:{other_hex}",
    }


def test_the_blob_probe_has_a_short_timeout(tmp_path: Path) -> None:
    fake = GgufEngine(head=_http_error(BLOB_URL, 404))
    engine.create_from_gguf(
        "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], sys=fake.sys, ui=FakeUI()
    )
    assert fake.sys.request_timeouts == [30.0, engine._PULL_IDLE_TIMEOUT, engine._PULL_IDLE_TIMEOUT]


def test_a_blob_probe_the_engine_errors_on_names_the_status(tmp_path: Path) -> None:
    problem = _build(GgufEngine(head=_http_error(BLOB_URL, 500)), tmp_path).problem
    assert (
        problem == "Ollama could not build 'hf.co/a/b:q4': the engine answered HTTP 500 for m.gguf"
    )


@pytest.mark.parametrize("closed_by", ["status", "error"])
def test_an_upload_the_engine_refuses_is_friendly(tmp_path: Path, closed_by: str) -> None:
    refusal: Response | BaseException
    if closed_by == "status":
        refusal = FakeResponse(status=204)
        detail, code = "HTTP 204", None
    else:
        refusal = _http_error_with(400, b'{"error": "digest mismatch"}')
        detail, code = "HTTP 400", refusal
    fake = GgufEngine(head=_http_error(BLOB_URL, 404), upload=refusal)
    problem = _build(fake, tmp_path).problem
    assert problem == f"Ollama could not build 'hf.co/a/b:q4': the engine refused m.gguf ({detail})"
    if code is not None:
        assert code.fp.closed  # type: ignore[union-attr]


def test_an_upload_cut_off_midway_says_so_not_unreachable(tmp_path: Path) -> None:
    fake = GgufEngine(head=_http_error(BLOB_URL, 404), upload=ConnectionResetError("reset"))
    error = _build(fake, tmp_path)
    assert (
        error.problem
        == "Ollama could not build 'hf.co/a/b:q4': the upload of m.gguf was interrupted"
    )
    assert error.fix == "Check `lepika doctor`, then run the same command again."


def test_a_create_cut_off_says_so_not_unreachable(tmp_path: Path) -> None:
    fake = GgufEngine(head=FakeResponse(), create=urllib.error.URLError("reset"))
    error = _build(fake, tmp_path)
    assert error.problem == "Ollama could not build 'hf.co/a/b:q4': the build was interrupted"


@pytest.mark.parametrize(
    ("body", "detail"),
    [(b'{"error": "invalid model name"}', "invalid model name"), (b"", "HTTP 400")],
)
def test_a_create_the_engine_refuses_keeps_its_reason(
    tmp_path: Path, body: bytes, detail: str
) -> None:
    fake = GgufEngine(head=FakeResponse(), create=_http_error_with(400, body))
    error = _build(fake, tmp_path)
    assert error.problem == f"Ollama could not build 'hf.co/a/b:q4': {detail}"
    assert "lepika up" not in error.fix


def test_upload_progress_is_reported_at_most_once_a_mib() -> None:
    size = 3 * 2**20 + 5
    reports: list[tuple[int, int]] = []
    upload = engine._Upload(io.BytesIO(b"\0" * size), size, lambda c, t: reports.append((c, t)))
    assert len(b"".join(iter(lambda: upload.read(8192), b""))) == size
    assert reports == [(2**20, size), (2 * 2**20, size), (3 * 2**20, size), (size, size)]


def test_create_from_gguf_uploads_then_creates(tmp_path: Path, isolated_home: Path) -> None:
    fake = GgufEngine(head=_http_error(BLOB_URL, 404))
    ui = FakeUI()
    engine.create_from_gguf(
        "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], key="k", sys=fake.sys, ui=ui
    )
    seen = fake.sys.requested
    assert [(r.get_method(), r.full_url) for r in seen] == [
        ("HEAD", BLOB_URL),
        ("POST", BLOB_URL),
        ("POST", "http://x/api/create"),
    ]
    assert fake.uploaded == [BLOB_HEX]
    assert seen[1].get_header("Content-length") == str(len(BLOB_BYTES))
    assert json.loads(seen[2].data) == {  # type: ignore[arg-type]
        "model": "hf.co/a/b:q4",
        "files": {"m.gguf": f"sha256:{BLOB_HEX}"},
        "stream": True,
    }
    assert all(r.get_header("Authorization") == "Bearer k" for r in seen)
    assert ui.progress_labels == ["Checking m.gguf", "Uploading m.gguf"]
    assert ui.reports[-1] == (len(BLOB_BYTES), len(BLOB_BYTES))
    entry = json.loads((paths.logs_dir() / "lepika.log").read_text().splitlines()[-1])
    assert entry["event"] == "engine.create"
    assert entry["model"] == "hf.co/a/b:q4"
    assert entry["result"] == "success"


def test_known_blob_is_not_uploaded_again(tmp_path: Path) -> None:
    fake = GgufEngine(head=FakeResponse())
    engine.create_from_gguf(
        "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], sys=fake.sys, ui=FakeUI()
    )
    assert [(r.get_method(), r.full_url) for r in fake.sys.requested] == [
        ("HEAD", BLOB_URL),
        ("POST", "http://x/api/create"),
    ]
    assert fake.uploaded == []


def test_create_error_event_is_friendly(tmp_path: Path) -> None:
    fake = GgufEngine(
        head=FakeResponse(), create=FakeResponse(b'{"error": "invalid file magic"}\n')
    )
    with pytest.raises(FriendlyError) as exc:
        engine.create_from_gguf(
            "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], sys=fake.sys, ui=FakeUI()
        )
    assert exc.value.problem == "Ollama could not build 'hf.co/a/b:q4': invalid file magic"
    assert exc.value.fix == "Check `lepika doctor`, then run the same command again."


def test_create_stream_without_success_is_friendly(tmp_path: Path) -> None:
    fake = GgufEngine(head=FakeResponse(), create=FakeResponse(b'{"status":"parsing GGUF"}\n'))
    with pytest.raises(FriendlyError) as exc:
        engine.create_from_gguf(
            "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], sys=fake.sys, ui=FakeUI()
        )
    assert exc.value.problem == (
        "Ollama could not build 'hf.co/a/b:q4': the build ended before it completed"
    )


def test_create_rejected_key_is_rejected(tmp_path: Path) -> None:
    fake = GgufEngine(head=_http_error(BLOB_URL, 401))
    with pytest.raises(FriendlyError) as exc:
        engine.create_from_gguf(
            "http://x", "hf.co/a/b:q4", [_gguf(tmp_path)], key="bad", sys=fake.sys, ui=FakeUI()
        )
    assert exc.value.problem == engine._rejected("http://x").problem
    assert fake.uploaded == []


def test_create_unreachable_engine_is_friendly(tmp_path: Path) -> None:
    fake = GgufEngine(head=urllib.error.URLError("refused"))
    with pytest.raises(FriendlyError) as exc:
        engine.create_from_gguf(
            "http://x",
            "hf.co/a/b:q4",
            [_gguf(tmp_path)],
            managed=False,
            sys=fake.sys,
            ui=FakeUI(),
        )
    assert exc.value.problem == "Could not reach the engine at http://x."
    assert exc.value.fix == engine._unreachable("http://x", False).fix
    assert "lepika up" not in exc.value.fix


# What Ollama answers on `GET /api/status`, byte for byte: `StatusHandler` in
# server/routes.go (v0.40.21 L2712, main L2716) writes `api.StatusResponse`, which is
# `{"cloud": CloudStatus}`; `CloudStatus` (api/types.go L1088) is `disabled` (bool)
# and `source`, one of "none", "env", "config" or "both" (internal/cloud/policy.go L10).
CLOUD_OFF = b'{"cloud":{"disabled":true,"source":"env"}}'
CLOUD_ON = b'{"cloud":{"disabled":false,"source":"none"}}'


def _status_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x/api/status", code, "status", {}, None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        (FakeResponse(CLOUD_OFF), "off"),
        (FakeResponse(CLOUD_ON), "on"),
        (_status_error(404), "unknown"),  # an Ollama from before `/api/status`
        (_status_error(500), "unknown"),
        (urllib.error.URLError("timed out"), "unknown"),
        (TimeoutError("timed out"), "unknown"),
        (FakeResponse(fails=TimeoutError("timed out")), "unknown"),
        (FakeResponse(b"<html>not ollama</html>"), "unknown"),
        (FakeResponse(b"{}"), "unknown"),
        (FakeResponse(b'{"cloud":{}}'), "unknown"),
        (FakeResponse(b'{"cloud":"off"}'), "unknown"),
        (FakeResponse(b"[]"), "unknown"),
        # Only a JSON boolean is Ollama's answer; a string or a number is not.
        (FakeResponse(b'{"cloud":{"disabled":"true"}}'), "unknown"),
        (FakeResponse(b'{"cloud":{"disabled":1}}'), "unknown"),
    ],
)
def test_cloud_status_reads_what_ollama_reports(answer: Any, status: str) -> None:
    sys = answering({"/api/status": answer})
    assert engine.cloud_status("http://x", sys=sys) == status
    assert [r.full_url for r in sys.requested] == ["http://x/api/status"]


@pytest.mark.parametrize("code", [401, 403])
def test_a_refused_status_probe_is_unknown_but_answers_refused(code: int) -> None:
    """A key-guarded engine refusing the probe is not an Ollama too old to report it."""
    refused = answering({"/api/status": _status_error(code)})
    assert engine.cloud_status("http://x", sys=refused) == "unknown"
    assert engine.cloud_answer("http://x", sys=refused) == "refused"


def test_cloud_answer_agrees_with_cloud_status_when_nothing_refused() -> None:
    assert engine.cloud_answer("http://x", sys=serving("/api/status", CLOUD_OFF)) == "off"
    assert engine.cloud_answer("http://x", sys=serving("/api/status", CLOUD_ON)) == "on"
    old = answering({"/api/status": _status_error(404)})
    assert engine.cloud_answer("http://x", sys=old) == "unknown"


def test_cloud_status_is_bounded_by_a_timeout() -> None:
    sys = serving("/api/status", CLOUD_OFF)
    engine.cloud_status("http://x", sys=sys)
    assert sys.request_timeouts == [engine._TAGS_TIMEOUT]


def test_cloud_status_sends_a_key_only_as_an_unredirected_header() -> None:
    canary = "canary-key-4f1d"
    sys = serving("/api/status", CLOUD_OFF)
    engine.cloud_status("http://x", key=canary, sys=sys)
    request = sys.requested[0]
    sent = request.unredirected_hdrs.get("Authorization") == f"Bearer {canary}"
    assert sent, "key not sent as an unredirected header"
    redirectable = any(canary in value for value in request.headers.values())
    assert not redirectable, "canary leaked into a header a redirect would carry"
    in_url = canary in request.full_url
    assert not in_url, "canary leaked into the URL"


def test_cloud_status_writes_nothing_to_the_log(capsys: pytest.CaptureFixture[str]) -> None:
    """A probe doctor asks on every run: it never writes a line, refused or not."""
    canary = "canary-key-9c2e"
    engine.cloud_status("http://x", key=canary, sys=answering({"/api/status": _status_error(401)}))
    logged = paths.logs_dir() / "lepika.log"
    text = (logged.read_text() if logged.exists() else "") + "".join(capsys.readouterr())
    leaked = canary in text
    assert not leaked, "canary leaked"
    wrote = "status" in text
    assert not wrote, "the probe wrote a log line"
