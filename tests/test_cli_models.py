from __future__ import annotations

import dataclasses
import importlib.resources
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fakes
import pytest
from fakes import BOX, FakeResponse, FakeSystem, FakeUI, SshSystem, routes
from typer.testing import CliRunner

from lepika import (
    acquire,
    cli,
    config,
    detect,
    engine,
    gguf,
    health,
    hf,
    link,
    mlx,
    ollama,
    paths,
    system,
    ui,
)
from lepika.errors import FriendlyError
from lepika.models import ModelRef
from lepika.server import ServerBackend

runner = CliRunner()
# Bound before any fixture fakes it: a test can run the real download over a FakeSystem.
_REAL_HF_DOWNLOAD = hf.download


def _plain(output: str) -> str:
    """CLI output with the colour stripped and the wrapping collapsed.

    Typer forces colour under CI (GITHUB_ACTIONS/FORCE_COLOR), and rich's highlighter
    then wraps fragments in escape codes that split the substring being looked for.
    """
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


INFO = detect.Machine(
    os="linux",
    arch="x86_64",
    gpu="nvidia",
    ram_gb=32.0,
)


@pytest.fixture(autouse=True)
def offline_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    """`model add hf.co/…` consults the Hub for quantizations; these tests are about
    the pull and import paths, so the Hub is offline unless a test says otherwise."""

    def unavailable(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        raise gguf.Unavailable("offline")

    monkeypatch.setattr(gguf, "list_builds", unavailable)


@pytest.fixture()
def fake_engine(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    pulled: list[str] = []
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: pulled.append(ref.raw))
    monkeypatch.setattr(engine, "show", lambda url, name, **k: None)
    return pulled


def test_model_add_with_ref_pulls_and_saves(fake_engine: list[str], isolated_home: Path) -> None:
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0
    assert fake_engine == ["qwen3:8b"]
    assert config.load().model == "qwen3:8b"


CHATML_NO_TOOLS = (["completion", "thinking"], "<|im_start|>{{ .Prompt }}<|im_end|>")


def test_model_add_repairs_a_toolless_chatml_gguf(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Community GGUFs sometimes ship a stripped ChatML template with the tool
    handling removed — every request that carries tools then 400s. The pull is the
    moment to repair it, with the tool-capable ChatML template LePika curates."""
    monkeypatch.setattr(engine, "show", lambda url, name, **k: CHATML_NO_TOOLS)
    rebuilt: list[tuple[str, str]] = []
    monkeypatch.setattr(
        engine, "retemplate", lambda url, name, template, **k: rebuilt.append((name, template))
    )
    result = runner.invoke(cli.app, ["model", "add", "hf.co/o/r-GGUF:Q4_K_M"])
    assert result.exit_code == 0, result.output
    assert rebuilt and rebuilt[0][0] == "hf.co/o/r-GGUF:Q4_K_M"
    assert ".Tools" in rebuilt[0][1]
    assert "tool" in result.output.lower()


def test_model_add_survives_a_bundled_template_missing_from_the_install(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The repair is best effort — the pull already succeeded. A template the install
    lost degrades to the same one-line note as any other repair failure, never a
    traceback."""
    real_files = importlib.resources.files

    class _Missing:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def joinpath(self, name: str) -> Any:
            return self if name == "chatml_tools.gotmpl" else self._inner.joinpath(name)

        def read_text(self, encoding: str = "utf-8") -> str:
            raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(importlib.resources, "files", lambda pkg: _Missing(real_files(pkg)))
    monkeypatch.setattr(engine, "show", lambda url, name, **k: CHATML_NO_TOOLS)
    monkeypatch.setattr(
        engine, "retemplate", lambda *a, **k: pytest.fail("there is no template to rebuild with")
    )
    result = runner.invoke(cli.app, ["model", "add", "hf.co/o/r-GGUF:Q4_K_M"])
    assert result.exit_code == 0, result.output
    assert result.exception is None
    assert "tool" in _plain(result.output).lower()


def test_model_add_leaves_a_tool_capable_model_alone(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        engine, "show", lambda url, name, **k: (["completion", "tools"], "<|im_start|>")
    )
    monkeypatch.setattr(
        engine, "retemplate", lambda *a, **k: pytest.fail("a tool-capable model is not rebuilt")
    )
    assert runner.invoke(cli.app, ["model", "add", "hf.co/o/r-GGUF:Q4_K_M"]).exit_code == 0


def test_model_add_only_notes_a_toolless_model_it_cannot_repair(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-ChatML template is not ours to rewrite — say what will not work instead."""
    monkeypatch.setattr(engine, "show", lambda url, name, **k: (["completion"], "[INST]{{ x }}"))
    monkeypatch.setattr(
        engine, "retemplate", lambda *a, **k: pytest.fail("unknown formats are not rebuilt")
    )
    result = runner.invoke(cli.app, ["model", "add", "hf.co/o/r-GGUF:Q4_K_M"])
    assert result.exit_code == 0
    assert "tool" in result.output.lower()


def test_model_add_registry_pulls_skip_the_template_check(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registry models are Ollama-curated; only hf.co pulls carry stranger templates."""
    monkeypatch.setattr(
        engine, "show", lambda url, name, **k: pytest.fail("registry pulls are not probed")
    )
    assert runner.invoke(cli.app, ["model", "add", "qwen3:8b"]).exit_code == 0


def test_model_add_never_rebuilds_on_a_remote_engine(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ollama create` cannot send the remote engine's key — rule 9: not ours to fix."""
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    monkeypatch.setattr(
        engine, "show", lambda url, name, **k: pytest.fail("a remote engine is not probed")
    )
    monkeypatch.setattr(health, "check_remote_engine", lambda cfg, **k: None)
    assert runner.invoke(cli.app, ["model", "add", "hf.co/o/r-GGUF:Q4_K_M"]).exit_code == 0


CPU = detect.Machine("linux", "x86_64", "none", 32.0)
MAC = detect.Machine("macos", "arm64", "apple", 32.0)
SAFETENSORS = hf.Preflight(
    files=("config.json", "model.safetensors"),
    total_bytes=4_000_000_000,
    download_bytes=4_000_000_000,
)
GGUF_ONLY = hf.Preflight(files=("model-Q4_K_M.gguf",), total_bytes=4_000_000_000, download_bytes=0)


def test_model_add_rejects_full_weight_repo_where_nothing_can_serve_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(detect, "detect", lambda **k: CPU)
    result = runner.invoke(cli.app, ["model", "add", "meta-llama/Llama-3.3-70B"])
    assert result.exit_code != 0
    # `runner.invoke` bypasses `cli.run`, which is where a FriendlyError is printed,
    # so the message is asserted on the exception itself (as the other CLI tests do).
    assert isinstance(result.exception, FriendlyError)
    assert "GGUF" in result.exception.fix


@pytest.fixture()
def fake_import(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> dict[str, Any]:
    """Every effect of the import path, recorded: preflight, download, create, cleanup."""
    seen: dict[str, Any] = {
        "pulled": [],
        "downloaded": [],
        "imported": [],
        "confirms": [],
        "quants": [],
    }
    monkeypatch.setattr(detect, "detect", lambda **k: MAC)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(
        mlx, "ensure_mlx", lambda info, **k: seen.setdefault("mlx", []).append(info.os)
    )
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: seen["pulled"].append(ref.raw))
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: SAFETENSORS)

    def download(repo: str, dest: Path, token: str = "", **k: Any) -> None:
        seen["downloaded"].append((repo, dest))
        dest.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(hf, "download", download)

    def import_model(url: str, name: str, source: Path, **k: Any) -> None:
        seen["imported"].append((name, source))
        seen["quants"].append(k.get("quant"))

    monkeypatch.setattr(engine, "import_model", import_model)
    monkeypatch.setattr(
        ui, "REAL", FakeUI(confirm_reader=lambda q, **k: seen["confirms"].append(q) or True)
    )
    # A raw bf16 repo by default; a test overrides this to stage a pre-quantized one.
    monkeypatch.setattr(hf, "fetch_config", lambda repo, dest, token="", **k: {})
    monkeypatch.setattr(engine, "show", lambda url, name, **k: None)
    return seen


def test_model_add_imports_a_safetensors_repo_and_cleans_up(
    fake_import: dict[str, Any], isolated_home: Path
) -> None:
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    dest = isolated_home / "hf" / "Qwen" / "Qwen3.5-2B"
    assert fake_import["downloaded"] == [("Qwen/Qwen3.5-2B", dest)]
    assert fake_import["imported"] == [("Qwen/Qwen3.5-2B", dest)]
    assert not dest.exists()  # Ollama holds its own copy; 4 GB is not kept twice
    assert not dest.parent.exists()  # and the org directory does not linger empty
    assert config.load().model == "Qwen/Qwen3.5-2B"
    # "Fetch", not "Download": a file already in the hub cache is copied, not fetched,
    # and it costs the disk the question is asking about all the same.
    assert fake_import["confirms"][0].startswith("Fetch 4.0 GB onto disk and import as nvfp4")
    assert fake_import["quants"] == ["nvfp4"]  # the default, with no --quant
    assert fake_import["pulled"] == []
    # The MLX engine is checked on the machine the import runs on, whatever it is.
    assert fake_import["mlx"] == ["macos"]


def test_model_add_keeps_an_org_directory_another_repo_still_uses(
    fake_import: dict[str, Any], isolated_home: Path
) -> None:
    """`rmdir` removes the org only when it is empty, so a sibling download survives."""
    sibling = isolated_home / "hf" / "Qwen" / "Qwen3.5-32B"
    sibling.mkdir(parents=True)
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert sibling.is_dir()


def test_model_add_ensures_the_mlx_engine_before_downloading(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    # Linux + NVIDIA: the one platform where the bundle is really installed, and the
    # engine has to be ready before a 55 GB download, never after it.
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(mlx, "ensure_mlx", lambda info, **k: order.append("mlx"))
    monkeypatch.setattr(
        hf,
        "download",
        lambda repo, dest, token="", **k: (
            order.append("download") or dest.mkdir(parents=True, exist_ok=True)
        ),
    )
    assert runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"]).exit_code == 0
    assert order == ["mlx", "download"]


def test_model_add_quant_chooses_the_quantization(fake_import: dict[str, Any]) -> None:
    """--quant reaches `ollama create -q`, and the size question says which one it is."""
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B", "--quant", "int4"])
    assert result.exit_code == 0, result.output
    assert fake_import["quants"] == ["int4"]
    assert "int4" in fake_import["confirms"][0]


def test_model_add_imports_a_prequantized_repo_as_is(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama refuses `-q` on an already-quantized source — import it bare instead,
    and stop promising a download/4 store copy that a 4-bit source will never shrink to."""
    monkeypatch.setattr(
        hf,
        "fetch_config",
        lambda repo, dest, token="", **k: {"quantization_config": {"quant_method": "modelopt"}},
    )
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert fake_import["quants"] == [None]
    question = fake_import["confirms"][0]
    assert "as-is" in question and "modelopt" in question
    # The store copy is the download, not a quarter of it.
    assert "Fetch 4.0 GB" in question and "~4.0 GB" in question


def test_model_add_escapes_markup_in_the_quant_method(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """quant_method comes from the repo's config.json, so it is remote text — it must not
    be read as Rich markup in the question the user is asked to agree to."""
    monkeypatch.setattr(
        hf,
        "fetch_config",
        lambda repo, dest, token="", **k: {"quantization_config": {"quant_method": "[bold]awq"}},
    )
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert "\\[bold]awq" in fake_import["confirms"][0]


def test_model_add_rejects_a_quant_ollama_does_not_take(fake_import: dict[str, Any]) -> None:
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B", "--quant", "q8"])
    assert result.exit_code == 2  # Typer's usage error, before anything is downloaded
    assert "--quant must be one of nvfp4, int4." in _plain(result.output)
    assert fake_import["downloaded"] == []


def test_model_add_ignores_quant_on_a_pull(fake_engine: list[str]) -> None:
    """A tag is pulled, not built: the flag is only meaningful once an import happens."""
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b", "--quant", "int4"])
    assert result.exit_code == 0, result.output
    assert fake_engine == ["qwen3:8b"]
    assert config.load().model == "qwen3:8b"


def test_model_add_declined_import_adds_nothing(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ui, "REAL", FakeUI(confirms=[False]))
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0
    assert fake_import["downloaded"] == []
    assert config.load().model == ""


def test_model_add_keeps_the_download_when_the_import_fails(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    def boom(url: str, name: str, source: Path, **k: Any) -> None:
        raise FriendlyError("Import of Qwen/Qwen3.5-2B failed.", "Run it again.")

    monkeypatch.setattr(engine, "import_model", boom)
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert (isolated_home / "hf" / "Qwen" / "Qwen3.5-2B").is_dir()
    assert config.load().model == ""


def test_model_add_routes_a_gguf_only_repo_to_a_pull(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: GGUF_ONLY)
    result = runner.invoke(cli.app, ["model", "add", "unsloth/x-GGUF"])
    assert result.exit_code == 0, result.output
    assert fake_import["pulled"] == ["hf.co/unsloth/x-GGUF"]
    assert fake_import["downloaded"] == []
    assert config.load().model == "hf.co/unsloth/x-GGUF"


def test_model_add_falls_through_from_a_not_gguf_refusal_to_an_import(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        raise engine.NotGGUF("'hf.co/Qwen/Qwen3.5-2B' ships full weights.", "Use a GGUF build.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    result = runner.invoke(cli.app, ["model", "add", "huggingface.co/Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert fake_import["imported"][0][0] == "Qwen/Qwen3.5-2B"
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_model_add_not_gguf_refusal_stays_an_error_where_imports_cannot_run(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(detect, "detect", lambda **k: CPU)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        raise engine.NotGGUF("'hf.co/Qwen/Qwen3.5-2B' ships full weights.", "Use a GGUF build.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert isinstance(result.exception, engine.NotGGUF)
    assert "full weights" in result.exception.problem


def _refused(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Ollama refuses every pull as it does a gated, private or missing hf.co repo."""
    pulled: list[str] = []

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        pulled.append(ref.raw)
        raise engine.PullRefused(f"Failed to pull model '{ref.raw}': realm host", "Check it.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    return pulled


def _restricted(
    monkeypatch: pytest.MonkeyPatch, answer: bool | FriendlyError
) -> list[tuple[str, str]]:
    asked: list[tuple[str, str]] = []

    def restricted(repo: str, token: str, **k: Any) -> bool:
        asked.append((repo, token))
        if isinstance(answer, FriendlyError):
            raise answer
        return answer

    monkeypatch.setattr(hf, "restricted", restricted)
    return asked


def _never_listed(repo: str, token: str = "", **k: Any) -> hf.Preflight:
    raise AssertionError("the repo was listed")


def test_public_repo_refusal_reraises_even_with_a_token(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A public repo keeps Ollama's own error: a token cannot change it, so none is asked."""
    monkeypatch.setattr(system, "REAL", FakeSystem(environ={"HF_TOKEN": "hf_x"}))
    _refused(monkeypatch)
    asked = _restricted(monkeypatch, False)
    monkeypatch.setattr(hf, "preflight", _never_listed)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/a/b-GGUF:Q4_K_M"])
    assert result.exit_code != 0
    assert isinstance(result.exception, engine.PullRefused)
    assert asked == [("a/b-GGUF", "hf_x")]
    assert config.load().model == ""


def test_gguf_only_bare_repo_not_gguf_refusal_stays_an_error(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing already said GGUF: importing it instead would list it again, forever."""
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: GGUF_ONLY)
    pulled: list[str] = []

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        pulled.append(ref.raw)
        raise engine.NotGGUF("'hf.co/a/b-GGUF' ships full weights.", "Use a GGUF build.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    result = runner.invoke(cli.app, ["model", "add", "a/b-GGUF"])
    assert result.exit_code != 0
    assert isinstance(result.exception, engine.NotGGUF)
    assert pulled == ["hf.co/a/b-GGUF"]
    assert fake_import["imported"] == []


def _token_install(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[Path]]]:
    """A restricted GGUF repo lists its one build only to a token; Ollama builds it."""
    build = gguf.Build("Q4_K_M", 4_000_000_000, ("model-Q4_K_M.gguf",))

    def list_builds(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        if not token:
            raise gguf.Unavailable("401")
        return [build]

    monkeypatch.setattr(gguf, "list_builds", list_builds)
    created: list[tuple[str, list[Path]]] = []
    monkeypatch.setattr(
        engine, "create_from_gguf", lambda url, name, files, **k: created.append((name, files))
    )
    return created


CANARY = "hf_CANARYsecretPROMPTtoken0123456789"


def test_gated_repo_refusal_asks_for_a_token(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_sys = FakeSystem()
    monkeypatch.setattr(system, "REAL", fake_sys)
    _refused(monkeypatch)
    asked = _restricted(monkeypatch, True)
    created = _token_install(monkeypatch)
    # The real download, so the token path writes its real log line.
    monkeypatch.setattr(hf, "download", _REAL_HF_DOWNLOAD)
    calls: list[str] = []

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        calls.append(token)
        if not token:
            raise hf.gated_repo(repo)
        return GGUF_ONLY

    monkeypatch.setattr(hf, "preflight", preflight)
    fake_ui = FakeUI(secrets=[CANARY])
    monkeypatch.setattr(ui, "REAL", fake_ui)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/a/b-GGUF"])
    assert result.exit_code == 0
    assert asked == [("a/b-GGUF", "")]
    assert fake_ui.secret_prompts == ["Hugging Face token for this repo (Enter to cancel)"]
    assert fake_ui.asked == []
    assert [name for name, _files in created] == ["hf.co/a/b-GGUF"]
    # Every check that touches the token is computed before its `assert`: pytest's
    # assertion rewriting prints the operands of a failing assert, so an operand holding
    # the token (or text that might) would print it.
    tried_typed = calls == ["", CANARY]
    assert tried_typed, "the typed token was not the one tried"
    # The token typed at the prompt survives the model's own save.
    kept = config.load() == config.Config(model="hf.co/a/b-GGUF", hf_token=CANARY)
    assert kept, "the config does not hold the model and the typed token"
    saved = CANARY in config.config_path().read_text()
    assert saved, "the typed token is not in config.toml"
    shown = any(CANARY in text for text in (result.output, result.stdout, result.stderr))
    assert not shown, "the typed token was printed"
    # The real `hf.download` ran with the typed token and logged; an empty log proves nothing.
    log_file = paths.logs_dir() / "lepika.log"
    assert log_file.exists(), "the token path wrote no log, so the canary check is empty"
    log_text = log_file.read_text(encoding="utf-8")
    logged_download = '"event": "hf.download"' in log_text
    assert logged_download, "the download wrote no log line"
    logged = CANARY in log_text
    assert not logged, "the typed token reached lepika.log"
    # And the token did travel, in the one place it belongs: the `hf` child's environment.
    downloads = [kw for cmd, kw in fake_sys.streamed if "download" in cmd]
    assert len(downloads) == 1
    in_env = downloads[0]["env"]["HF_TOKEN"] == CANARY
    assert in_env, "the hf child did not get the typed token in its environment"
    in_argv = any(CANARY in arg for cmd, _kw in fake_sys.streamed for arg in cmd)
    assert not in_argv, "the typed token reached a command line"


def test_gated_repo_with_licence_missing_says_so(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(system, "REAL", FakeSystem(environ={"HF_TOKEN": "hf_x"}))
    _refused(monkeypatch)
    _restricted(monkeypatch, True)
    licence = hf.licence_not_accepted("a/b-GGUF")

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        raise licence

    monkeypatch.setattr(hf, "preflight", preflight)
    fake_ui = FakeUI()
    monkeypatch.setattr(ui, "REAL", fake_ui)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/a/b-GGUF"])
    assert result.exit_code != 0
    assert result.exception is licence
    assert fake_ui.asked == []


def test_missing_repo_refusal_is_repo_missing(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    _refused(monkeypatch)
    missing = hf.repo_missing("a/b-GGUF", token_sent=False)
    _restricted(monkeypatch, missing)
    monkeypatch.setattr(hf, "preflight", _never_listed)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/a/b-GGUF"])
    assert result.exit_code != 0
    assert result.exception is missing


def test_restricted_safetensors_repo_falls_through_to_an_import(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama cannot see the format of a repo it cannot open, so the listing decides."""
    monkeypatch.setattr(system, "REAL", FakeSystem())
    _refused(monkeypatch)
    asked = _restricted(monkeypatch, True)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert asked == [("Qwen/Qwen3.5-2B", "")]
    assert "ships full weights — importing it into Ollama instead" in _plain(result.output)
    assert fake_import["imported"][0][0] == "Qwen/Qwen3.5-2B"
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_listed_gguf_repo_whose_token_listing_is_safetensors_keeps_the_refusal(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listing already sent it to a pull: importing it would list it again, forever."""
    listings = iter([GGUF_ONLY, SAFETENSORS])
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: next(listings))
    _refused(monkeypatch)
    _restricted(monkeypatch, True)
    result = runner.invoke(cli.app, ["model", "add", "a/b-GGUF"])
    assert result.exit_code != 0
    assert isinstance(result.exception, engine.PullRefused)
    assert fake_import["imported"] == []


def test_restricted_safetensors_repo_says_full_weights_where_imports_cannot_run(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Not Ollama's 'realm host' refusal: the same answer a public safetensors repo gets."""
    monkeypatch.setattr(detect, "detect", lambda **k: CPU)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    _refused(monkeypatch)
    _restricted(monkeypatch, True)
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: SAFETENSORS)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert isinstance(result.exception, engine.NotGGUF)
    assert result.exception.problem == (
        "'hf.co/Qwen/Qwen3.5-2B' ships full weights (safetensors), which Ollama cannot run."
    )


def test_gguf_only_bare_repo_refusal_takes_the_same_path(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(system, "REAL", FakeSystem(environ={"HF_TOKEN": "hf_x"}))

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if not token:
            raise hf.gated_repo(repo)
        return GGUF_ONLY

    monkeypatch.setattr(hf, "preflight", preflight)
    pulled = _refused(monkeypatch)
    asked = _restricted(monkeypatch, True)
    created = _token_install(monkeypatch)
    result = runner.invoke(cli.app, ["model", "add", "a/b-GGUF"])
    assert result.exit_code == 0, result.output
    assert pulled == ["hf.co/a/b-GGUF"]
    assert [repo for repo, _token in asked] == ["a/b-GGUF"]
    assert [name for name, _files in created] == ["hf.co/a/b-GGUF"]
    assert fake_import["imported"] == []
    assert config.load().model == "hf.co/a/b-GGUF"


def test_model_add_gated_repo_asks_for_a_token_once_then_retries(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        calls.append(token)
        if not token:
            raise hf.GatedRepo("'x/y' is gated or private on Hugging Face.", "Accept its licence.")
        return SAFETENSORS

    monkeypatch.setattr(hf, "preflight", preflight)
    monkeypatch.setattr(hf, "ask_token", lambda **k: "hf_new")
    result = runner.invoke(cli.app, ["model", "add", "x/y"])
    assert result.exit_code == 0, result.output
    assert calls == ["", "hf_new"]


def test_model_add_keeps_a_typed_token_in_the_config_it_saves(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token is saved when typed; the model's save after the import must not drop it."""
    config.save(config.Config(context_length=8192))
    # No HF_TOKEN in this environment, and room on every disk the import asks about.
    monkeypatch.setattr(system, "REAL", FakeSystem())

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if not token:
            raise hf.GatedRepo("'x/y' is gated or private on Hugging Face.", "Accept its licence.")
        return SAFETENSORS

    monkeypatch.setattr(hf, "preflight", preflight)
    monkeypatch.setattr(
        ui,
        "REAL",
        FakeUI(secrets=["hf_new"], confirm_reader=lambda q, **k: True),
    )
    result = runner.invoke(cli.app, ["model", "add", "x/y"])
    assert result.exit_code == 0, result.output
    assert config.load() == config.Config(model="x/y", hf_token="hf_new", context_length=8192)


def test_model_add_gated_repo_without_a_token_is_the_licence_hint(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def gated(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        raise hf.GatedRepo("'x/y' is gated or private on Hugging Face.", "Accept its licence.")

    monkeypatch.setattr(hf, "preflight", gated)
    monkeypatch.setattr(hf, "ask_token", lambda **k: "")
    result = runner.invoke(cli.app, ["model", "add", "x/y"])
    assert result.exit_code != 0
    assert isinstance(result.exception, hf.GatedRepo)
    assert "gated" in result.exception.problem


def test_model_add_refuses_when_the_disk_is_too_small(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    # Only `.free` is read; a namespace keeps the fake off CPython's private
    # `_ntuple_diskusage` name.
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=1_000_000))
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "Not enough disk" in result.exception.problem
    assert fake_import["downloaded"] == []


def test_model_add_measures_ollamas_store_not_just_lepika_home(
    fake_import: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    isolated_home: Path,
    tmp_path: Path,
) -> None:
    """A stock Linux service keeps models on /usr/share — often a different, smaller disk."""
    import shutil

    store = tmp_path / "usr" / "share" / "ollama" / ".ollama"
    store.mkdir(parents=True)
    monkeypatch.setattr(mlx, "ollama_store", lambda **k: store)
    free = {isolated_home: 500 * 2**30, store: 1_000_000}
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=free[Path(path)]))
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    # ~/.lepika has room to spare; the engine's own disk is the one that decides.
    assert "Not enough disk" in result.exception.problem
    assert fake_import["downloaded"] == []


def test_model_add_repo_without_weights_is_refused(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        hf,
        "preflight",
        lambda repo, token="", **k: hf.Preflight(
            files=("README.md",), total_bytes=1, download_bytes=1
        ),
    )
    result = runner.invoke(cli.app, ["model", "add", "x/y"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "no safetensors or GGUF" in result.exception.problem


def test_model_add_never_installs_an_engine_someone_else_runs(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda *a, **k: pytest.fail("must not install"))
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: None)
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0
    assert config.load().model == "qwen3:8b"


def test_model_list_shows_a_table_with_the_default_marked(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(model="qwen3:8b"))
    monkeypatch.setattr(
        engine,
        "list_models",
        lambda url, **k: [("qwen3:8b", 5_000_000_000), ("gemma3:4b", 3_300_000_000)],
    )
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code == 0
    assert "qwen3:8b" in result.output
    assert "(default)" in result.output
    assert "5.0 GB" in result.output


def test_model_list_empty_suggests_model_add(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code == 0
    assert "lepika model add" in result.output


def test_model_list_uses_the_configured_engine_and_key(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(engine_url="http://gpu-box:11435", engine_key="k"))
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        engine, "list_models", lambda url, key="", **k: seen.append((url, key)) or []
    )
    runner.invoke(cli.app, ["model", "list"])
    assert seen == [("http://gpu-box:11435", "k")]


def test_model_list_tells_the_engine_whether_it_is_ours(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The unreachable hint depends on it: `lepika up` cannot start a remote engine."""
    seen: list[bool] = []
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    monkeypatch.setattr(
        engine, "list_models", lambda url, managed=True, **k: bool(seen.append(managed)) or []
    )
    assert runner.invoke(cli.app, ["model", "list"]).exit_code == 0
    assert seen == [False]


def test_model_list_failure_is_friendly(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(url: str, **k: Any) -> list[tuple[str, int]]:
        raise FriendlyError("Could not reach the engine at http://x.", "Run `lepika doctor`.")

    monkeypatch.setattr(engine, "list_models", boom)
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code != 0


def test_model_rm_deletes_through_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    deleted: list[str] = []
    monkeypatch.setattr(engine, "delete_model", lambda url, name, **k: deleted.append(name))
    result = runner.invoke(cli.app, ["model", "rm", "qwen3:8b"])
    assert result.exit_code == 0
    assert deleted == ["qwen3:8b"]


def test_model_rm_of_the_default_clears_it_from_the_config(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A config still naming a deleted model makes `status` and `up` lie about it."""
    config.save(config.Config(model="qwen3:8b"))
    monkeypatch.setattr(engine, "delete_model", lambda url, name, **k: None)
    result = runner.invoke(cli.app, ["model", "rm", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert config.load().model == ""
    assert "default model" in result.output


def test_model_rm_of_another_model_leaves_the_default_alone(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(model="qwen3:8b"))
    monkeypatch.setattr(engine, "delete_model", lambda url, name, **k: None)
    result = runner.invoke(cli.app, ["model", "rm", "llama3.2:3b"])
    assert result.exit_code == 0, result.output
    assert config.load().model == "qwen3:8b"
    assert "default model" not in result.output


def test_model_rm_of_the_default_under_its_latest_tag_clears_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The config says `qwen3`; `model list` — and the user — say `qwen3:latest`."""
    config.save(config.Config(model="qwen3"))
    monkeypatch.setattr(engine, "delete_model", lambda url, name, **k: None)
    result = runner.invoke(cli.app, ["model", "rm", "qwen3:latest"])
    assert result.exit_code == 0, result.output
    assert config.load().model == ""


def test_model_list_marks_the_default_under_its_latest_tag(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(model="qwen3"))
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [("qwen3:latest", 1_000)])
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code == 0, result.output
    assert "(default)" in result.output


def test_model_list_marks_the_default_an_import_lower_cased(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The config keeps the repo as typed; Ollama lists what `create` lower-cased."""
    config.save(config.Config(model="Qwen/Qwen3.5-2B"))
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [("qwen/qwen3.5-2b:latest", 1_000)])
    result = runner.invoke(cli.app, ["model", "list"])
    assert result.exit_code == 0, result.output
    assert "(default)" in result.output


def test_model_rm_of_the_default_an_import_lower_cased_clears_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`model rm` is typed from `model list`, so it names the lower-cased form."""
    config.save(config.Config(model="Qwen/Qwen3.5-2B"))
    monkeypatch.setattr(engine, "delete_model", lambda url, name, **k: None)
    result = runner.invoke(cli.app, ["model", "rm", "qwen/qwen3.5-2b:latest"])
    assert result.exit_code == 0, result.output
    assert config.load().model == ""


def test_model_add_help_lists_all_three_model_ref_shapes() -> None:
    """Listing two of three reads as "a full-weight repo is not accepted here"."""
    result = runner.invoke(cli.app, ["model", "add", "--help"])
    assert result.exit_code == 0
    # The help is also wrapped into a box at 80 columns, which splits "(full weights)"
    # across two lines: drop the borders as well as the colour before looking.
    plain = " ".join(re.sub(r"[│╭╮╰╯─]", " ", _plain(result.output)).split())
    assert "qwen3:8b" in plain
    # The bare `<org>/<repo>` shape is the one that was missing; only it says what it is.
    assert "<org>/<repo> (full weights)" in plain


def test_model_add_in_server_mode_brings_the_engine_container_up_first(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A container engine has to be running before anything can be pulled into it."""
    config.save(config.Config(mode="server"))
    events: list[str] = []
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())
    monkeypatch.setattr(
        ServerBackend, "start", lambda self, info, cfg, **k: events.append("stack") or ""
    )
    monkeypatch.setattr(ollama, "ensure_ollama", lambda *a, **k: pytest.fail("no native install"))
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: events.append("pull"))
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert events == ["stack", "pull"]


def test_model_add_in_server_mode_still_only_checks_a_remote_engine(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:1"))
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(system, "REAL", FakeSystem())
    monkeypatch.setattr(ServerBackend, "start", lambda *a, **k: pytest.fail("not ours to start"))
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: None)
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0, result.output


def test_model_add_skips_a_repo_that_is_already_imported(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama already serves it: re-downloading 4 GB to rebuild the same model is waste."""
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [("Qwen/Qwen3.5-2B:latest", 1)])
    monkeypatch.setattr(
        hf, "preflight", lambda repo, token="", **k: pytest.fail("no pre-flight when installed")
    )
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert fake_import["downloaded"] == []
    assert fake_import["imported"] == []
    assert "already imported" in result.output
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_model_add_drops_an_ollama_tag_when_falling_through_to_an_import(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`:latest` is Ollama's tag, not part of the Hugging Face repo id."""

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        raise engine.NotGGUF("'hf.co/Qwen/Qwen3.5-2B:latest' ships full weights.", "Use GGUF.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/Qwen/Qwen3.5-2B:latest"])
    assert result.exit_code == 0, result.output
    assert fake_import["imported"][0][0] == "Qwen/Qwen3.5-2B"
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_model_add_import_without_a_terminal_is_friendly(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Piped or in CI there is no one to answer the size question — say so, don't traceback."""

    def no_terminal(question: str, default: bool = False) -> bool:
        raise EOFError

    # the fixture's auto-yes, undone
    monkeypatch.setattr(ui, "REAL", FakeUI(confirm_reader=no_terminal))
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "terminal" in result.exception.problem
    assert fake_import["downloaded"] == []


def _confirm_no_terminal(*a: Any, **k: Any) -> Any:
    raise EOFError("stdin is not a terminal")


def test_import_confirm_enter_means_no() -> None:
    seen: list[dict[str, Any]] = []

    def enter(question: str, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return kwargs["default"]

    assert acquire._confirm("Download 16 GB?", ui=FakeUI(confirm_reader=enter)) is False
    assert seen == [{"default": False}]


def test_import_confirm_without_a_terminal_keeps_its_friendly_error() -> None:
    with pytest.raises(FriendlyError) as exc:
        acquire._confirm("Download 16 GB?", ui=FakeUI(confirm_reader=_confirm_no_terminal))
    assert exc.value.problem == (
        "Importing a full-weight repo needs a yes/no answer, and there is no terminal to ask."
    )
    assert exc.value.fix == "Run `lepika model add <repo>` from an interactive shell."


def test_model_add_warns_when_the_import_may_not_fit_in_ram_but_proceeds(
    fake_import: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The RAM figure is advice, not a refusal: the user asked for this model."""
    monkeypatch.setattr(detect, "detect", lambda **k: dataclasses.replace(MAC, ram_gb=1.0))
    result = runner.invoke(cli.app, ["model", "add", "Qwen/Qwen3.5-2B"])
    assert result.exit_code == 0, result.output
    assert "may not fit" in " ".join(result.output.split())
    assert fake_import["imported"][0][0] == "Qwen/Qwen3.5-2B"


@pytest.fixture()
def weights(tmp_path: Path) -> Path:
    """A folder shaped like what `hf download` leaves behind."""
    folder = tmp_path / "Qwen3.5-2B"
    folder.mkdir()
    (folder / "config.json").write_text("{}")
    (folder / "model.safetensors").write_bytes(b"\0" * 4096)
    return folder


@pytest.fixture()
def fake_local(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> dict[str, Any]:
    """Every effect of `model import`, recorded — and no disk, engine or bundle touched."""
    seen: dict[str, Any] = {"imported": [], "ensured": []}
    monkeypatch.setattr(detect, "detect", lambda **k: MAC)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: seen["ensured"].append("ollama"))
    monkeypatch.setattr(mlx, "ensure_mlx", lambda info, **k: seen["ensured"].append("mlx"))
    # Not a directory, so the disk check falls back to ~/.lepika (the isolated one).
    monkeypatch.setattr(mlx, "ollama_store", lambda **k: isolated_home / "no-ollama-here")
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    monkeypatch.setattr(
        shutil, "disk_usage", lambda p: SimpleNamespace(total=0, used=0, free=10**12)
    )

    def import_model(url: str, name: str, source: Path, **k: Any) -> None:
        seen["imported"].append((name, source, k.get("owned"), k.get("quant")))

    monkeypatch.setattr(engine, "import_model", import_model)
    return seen


def test_model_import_imports_a_local_folder_and_makes_it_the_default(
    fake_local: dict[str, Any], weights: Path
) -> None:
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    # owned=False: the folder is the user's, so Ollama reads it and nothing writes to it.
    assert fake_local["imported"] == [("Qwen3.5-2B", weights, False, "nvfp4")]
    assert config.load().model == "Qwen3.5-2B"
    assert "✓ Imported:" in result.output
    assert fake_local["ensured"] == ["ollama", "mlx"]
    assert not (weights / "Modelfile").exists()


def test_model_import_detects_a_prequantized_folder_and_imports_as_is(
    fake_local: dict[str, Any], weights: Path
) -> None:
    (weights / "config.json").write_text('{"quantization_config": {"quant_method": "modelopt"}}')
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    assert fake_local["imported"] == [("Qwen3.5-2B", weights, False, None)]
    assert "as-is" in result.output and "modelopt" in result.output


def test_model_import_escapes_markup_in_the_quant_method(
    fake_local: dict[str, Any], weights: Path
) -> None:
    """Same for the local folder: config.json is not necessarily the user's own text."""
    (weights / "config.json").write_text('{"quantization_config": {"quant_method": "[bold]awq"}}')
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    assert "[bold]awq" in result.output


def test_model_import_name_wins_over_the_folder_name(
    fake_local: dict[str, Any], weights: Path
) -> None:
    result = runner.invoke(
        cli.app, ["model", "import", str(weights), "--name", "Qwen/Qwen3.5-2B", "--quant", "int4"]
    )
    assert result.exit_code == 0, result.output
    assert fake_local["imported"] == [("Qwen/Qwen3.5-2B", weights, False, "int4")]
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_model_import_names_a_dot_path_after_the_real_folder(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`.` and a trailing slash have no `name` of their own — resolve to find one."""
    monkeypatch.chdir(weights)
    assert runner.invoke(cli.app, ["model", "import", "."]).exit_code == 0
    assert runner.invoke(cli.app, ["model", "import", f"{weights}/"]).exit_code == 0
    assert [name for name, *_rest in fake_local["imported"]] == ["Qwen3.5-2B", "Qwen3.5-2B"]


def test_model_import_never_names_a_model_dot_dot(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`Path("..").name` is `".."`, which Ollama would happily build under that name."""
    (weights / "checkpoint").mkdir()
    monkeypatch.chdir(weights / "checkpoint")
    result = runner.invoke(cli.app, ["model", "import", ".."])
    assert result.exit_code == 0, result.output
    assert fake_local["imported"][0][0] == "Qwen3.5-2B"
    assert config.load().model == "Qwen3.5-2B"


def test_model_import_refuses_a_folder_without_weights(
    fake_local: dict[str, Any], tmp_path: Path
) -> None:
    empty = tmp_path / "not-a-model"
    empty.mkdir()
    (empty / "model.safetensors").write_bytes(b"\0")  # weights, but no config.json
    result = runner.invoke(cli.app, ["model", "import", str(empty)])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "does not look like a safetensors model folder" in result.exception.problem
    assert "lepika model add <org>/<repo>" in result.exception.fix
    assert fake_local["imported"] == []
    # A typo'd path must not be how a machine ends up with Ollama installed on it.
    assert fake_local["ensured"] == []


@pytest.mark.parametrize("bad", ["a/b/c", "..", ".", "./x"])
def test_model_import_refuses_a_name_ollama_cannot_use(
    fake_local: dict[str, Any], weights: Path, bad: str
) -> None:
    """Every part starts alphanumeric, so a path-shaped name is our refusal, not Ollama's."""
    result = runner.invoke(cli.app, ["model", "import", str(weights), "--name", bad])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == f"'{bad}' is not a valid model name."
    assert "at most one slash" in result.exception.fix
    assert fake_local["imported"] == []
    assert fake_local["ensured"] == []  # checked before the engine is installed


def test_model_import_needs_express_mode_with_a_local_engine(
    fake_local: dict[str, Any], weights: Path
) -> None:
    """Server mode runs no MLX engine of its own — refuse before touching the engine."""
    config.save(config.Config(mode="server"))
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "Express mode" in result.exception.problem
    assert "GGUF" in result.exception.fix
    assert fake_local["ensured"] == []  # nothing installed, nothing started
    assert fake_local["imported"] == []


def test_model_import_skips_a_model_ollama_already_serves(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [("Qwen3.5-2B:latest", 1)])
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    assert "already imported" in result.output
    assert fake_local["imported"] == []
    assert config.load().model == "Qwen3.5-2B"


def test_model_import_refuses_when_the_store_disk_is_too_small(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(total=0, used=0, free=1))
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "Not enough disk" in result.exception.problem
    assert "Free some space" in result.exception.fix
    assert fake_local["imported"] == []


def test_import_local_asks_the_system_it_is_given_for_free_space(
    weights: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk check goes through `sys.disk_free`, never straight to the real disk."""

    def real_disk(path: Any) -> Any:
        raise AssertionError(f"the real disk was asked about {path}")

    monkeypatch.setattr(shutil, "disk_usage", real_disk)
    machine = FakeSystem(
        free=1,
        environ={"OLLAMA_MODELS": str(tmp_path / "no-store-here")},
        urls=routes({"http://x/api/tags": FakeResponse(b'{"models": []}')}),
    )
    with pytest.raises(FriendlyError) as exc:
        acquire.import_local(
            MAC,
            config.Config(engine_url="http://x"),
            weights,
            "Qwen3.5-2B",
            "nvfp4",
            sys=machine,
            ui=FakeUI(),
        )
    assert "Not enough disk" in exc.value.problem
    assert "Free some space" in exc.value.fix


def test_model_import_warns_when_it_may_not_fit_in_ram_but_proceeds(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same advisory `model add` prints, from the same helper."""
    monkeypatch.setattr(detect, "detect", lambda **k: dataclasses.replace(MAC, ram_gb=0.0))
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    assert "may not fit" in " ".join(result.output.split())
    assert len(fake_local["imported"]) == 1


def test_model_add_tagless_gguf_ref_goes_through_the_quant_picker(
    fake_engine: list[str], monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    builds = [gguf.Build("Q4_K_M", int(4e9)), gguf.Build("Q8_0", int(8e9))]
    monkeypatch.setattr(gguf, "list_builds", lambda repo, token="", *, sys: builds)
    monkeypatch.setattr(detect, "gpu_memory_gb", lambda info, *, sys: 16.0)
    # Enter at the prompt: the CLI hands `choose_quant` the `ui.REAL` of call time.
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: ""))
    result = runner.invoke(cli.app, ["model", "add", "hf.co/unsloth/x-GGUF"])
    assert result.exit_code == 0, result.output
    assert "Quantizations of unsloth/x-GGUF" in _plain(result.output)
    assert fake_engine == ["hf.co/unsloth/x-GGUF:Q8_0"]
    assert config.load().model == "hf.co/unsloth/x-GGUF:Q8_0"


def test_model_add_explicit_tag_never_consults_the_hub(
    fake_engine: list[str], monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    def never(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        raise AssertionError("an explicit tag must not list the repo")

    monkeypatch.setattr(gguf, "list_builds", never)
    result = runner.invoke(cli.app, ["model", "add", "hf.co/unsloth/x-GGUF:Q4_K_M"])
    assert result.exit_code == 0, result.output
    assert fake_engine == ["hf.co/unsloth/x-GGUF:Q4_K_M"]


def test_model_add_starts_the_engine_with_the_configured_context_length(
    fake_engine: list[str], isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`model add` is often what starts the engine: it must not fall back to 16384."""
    config.save(config.Config(context_length=8192))
    seen: list[Any] = []
    monkeypatch.setattr(
        ollama, "ensure_ollama", lambda info, **k: seen.append(k.get("context_length"))
    )
    result = runner.invoke(cli.app, ["model", "add", "qwen3:8b"])
    assert result.exit_code == 0, result.output
    assert seen == [8192]


def test_model_import_starts_the_engine_with_the_configured_context_length(
    fake_local: dict[str, Any], weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config.save(config.Config(context_length=8192))
    seen: list[Any] = []
    monkeypatch.setattr(
        ollama, "ensure_ollama", lambda info, **k: seen.append(k.get("context_length"))
    )
    result = runner.invoke(cli.app, ["model", "import", str(weights)])
    assert result.exit_code == 0, result.output
    assert seen == [8192]


HOSTED = config.with_hosted_engine(config.Config(), "gpu-box")


@pytest.fixture()
def box(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> SshSystem:
    """A laptop linked to `gpu-box`, where nothing may touch an engine's models from here."""
    config.save(HOSTED)
    for name in ("pull_model", "list_models", "delete_model", "create_from_gguf", "import_model"):
        monkeypatch.setattr(engine, name, lambda *a, **k: pytest.fail("not from this machine"))
    monkeypatch.setattr(ollama, "ensure_ollama", lambda *a, **k: pytest.fail("no local engine"))
    sys = SshSystem()
    sys.link_up("gpu-box")
    return sys


def _model(sys: SshSystem, *args: str, face: FakeUI | None = None) -> Any:
    # No machine: this laptop's hardware must not be asked about a model for the box.
    return runner.invoke(cli.app, ["model", *args], obj=fakes.deps(sys=sys, ui=face))


def _sent(sys: SshSystem) -> list[str]:
    """The commands run on the box, its status questions aside; and proof that all this
    machine asked the tunnel was whether an engine answers."""
    assert {r.full_url for r in sys.requested} <= {"http://127.0.0.1:11436/api/version"}
    return [cmd[-1] for cmd in sys.on_box() if cmd[-1] != link.remote_cmd("status")]


def test_hosted_model_add_runs_on_the_box(box: SshSystem) -> None:
    result = _model(box, "add", "qwen3:8b")
    assert result.exit_code == 0, result.output
    assert _sent(box) == [link.remote_cmd("model-add", ref="qwen3:8b")]
    assert result.output == "On gpu-box:\n"


def test_hosted_model_add_mirrors_the_default(box: SshSystem) -> None:
    config.save(dataclasses.replace(HOSTED, model="old:1b", context_length=8192))
    assert _model(box, "add", "qwen3:8b").exit_code == 0
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:8b", context_length=8192)


def test_hosted_model_add_with_no_ref_opens_the_boxes_picker(box: SshSystem) -> None:
    box.picks["gpu-box"] = "qwen3:14b"
    assert _model(box, "add").exit_code == 0
    assert _sent(box) == [link.remote_cmd("model-add")]
    assert config.load().model == "qwen3:14b"


def test_hosted_model_rm_and_list(box: SshSystem) -> None:
    box.boxes["gpu-box"] = dataclasses.replace(BOX, model="qwen3:8b")
    assert _model(box, "list").exit_code == 0
    assert config.load().model == "qwen3:8b"
    assert _model(box, "rm", "qwen3:8b").exit_code == 0
    assert config.load().model == ""
    assert _sent(box) == [
        link.remote_cmd("model-list"),
        link.remote_cmd("model-rm", ref="qwen3:8b"),
    ]


def test_quant_is_passed_through(box: SshSystem) -> None:
    for quant in ("int4", "nvfp4"):
        assert _model(box, "add", "org/repo", "--quant", quant).exit_code == 0
    assert _sent(box) == [
        link.remote_cmd("model-add", ref="org/repo", quant="int4"),
        link.remote_cmd("model-add", ref="org/repo", quant="nvfp4"),
    ]


def test_a_pasted_hugging_face_link_is_sent_as_a_ref(box: SshSystem) -> None:
    assert _model(box, "add", "https://huggingface.co/org/repo-GGUF").exit_code == 0
    assert _sent(box) == [link.remote_cmd("model-add", ref="hf.co/org/repo-GGUF")]


@pytest.mark.parametrize("command", ["add", "rm"])
@pytest.mark.parametrize("ref", ["x;touch /tmp/x", "$(id)", "a b", "", " ", "=ls"])
def test_a_ref_with_shell_characters_never_reaches_ssh(
    box: SshSystem, command: str, ref: str
) -> None:
    """Nor does an empty one, which would open the picker nobody asked for."""
    result = _model(box, command, ref)
    assert isinstance(result.exception, FriendlyError), result.output
    assert box.ssh() == []


def test_org_repo_for_a_server_box_is_refused(box: SshSystem) -> None:
    box.boxes["gpu-box"] = dataclasses.replace(BOX, mode="server")
    result = _model(box, "add", "org/repo")
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == (
        "gpu-box would serve org/repo on vLLM, which the link can't carry yet."
    )
    assert _sent(box) == []


def test_a_failed_box_command_keeps_its_exit_code_and_adds_no_line(box: SshSystem) -> None:
    box.model_exits["gpu-box"] = 3
    result = _model(box, "add", "qwen3:8b")
    assert result.exit_code == 3
    assert result.output == "On gpu-box:\n"
    assert config.load() == HOSTED
    assert box.open == {"gpu-box": True}


def test_model_import_is_refused_while_hosted(box: SshSystem, weights: Path) -> None:
    result = _model(box, "import", str(weights))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "Importing needs the weights on the engine's machine."
    assert result.exception.fix == (
        "Copy the folder to gpu-box, log in with `ssh gpu-box`, then run `lepika model import`."
    )
    assert box.ssh() == []


def test_hosted_model_add_without_a_terminal_uses_no_pty(box: SshSystem) -> None:
    face = FakeUI(no_terminal=True)
    assert _model(box, "add", "qwen3:8b", face=face).exit_code == 0
    add = link.remote_cmd("model-add", ref="qwen3:8b")
    assert box.called == [link.remote_argv("gpu-box", add, tty=False)]
    assert face.asked == []


def test_hosted_model_add_with_no_ref_and_no_terminal_fails_as_it_does_locally(
    box: SshSystem,
) -> None:
    hosted_error = _model(box, "add", face=FakeUI(no_terminal=True)).exception
    config.save(config.Config())
    local = runner.invoke(
        cli.app,
        ["model", "add"],
        obj=fakes.deps(ui=FakeUI(no_terminal=True), machine=INFO),
    ).exception
    assert isinstance(hosted_error, FriendlyError) and isinstance(local, FriendlyError)
    assert (hosted_error.problem, hosted_error.fix) == (local.problem, local.fix)
    assert box.ssh() == []
