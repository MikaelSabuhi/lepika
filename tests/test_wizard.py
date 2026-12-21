from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import BOX, FakeSystem, FakeUI, SshSystem, offline_models_present
from typer.testing import CliRunner

from lepika import (
    acquire,
    backend,
    cli,
    config,
    detect,
    engine,
    gguf,
    health,
    hf,
    link,
    mlx,
    models,
    ollama,
    ollama_cloud,
    openwebui,
    paths,
    system,
    ui,
    wizard,
)
from lepika.errors import FriendlyError

runner = CliRunner()

INFO = detect.Machine(
    os="macos",
    arch="arm64",
    gpu="apple",
    ram_gb=16.0,
)

CURATED = [
    models.CuratedModel(name="Small", ref="llama3.2:3b", min_ram_gb=6),
    models.CuratedModel(name="Huge", ref="llama3.3:70b", min_ram_gb=48),
]


def test_choose_model_by_number_picks_fitting_curated() -> None:
    ref = wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: "1"),
        curated=CURATED,
        sys=FakeSystem(),
    )
    assert ref.raw == "llama3.2:3b"
    assert ref.kind == "ollama"


def test_choose_model_reads_the_list_without_a_request() -> None:
    """The wizard offers the list LePika has; fetching it is `lepika update`'s job."""
    machine = FakeSystem()  # no URL is answered: a request raises `UnansweredURL`
    ref = wizard.choose_model(
        INFO, config.Config(), ui=FakeUI(reader=lambda *a, **k: "1"), sys=machine
    )
    assert ref.raw
    assert machine.requested == []


def _offline(request: Any, timeout: float = 0) -> Any:
    raise OSError("no network")


def test_choose_model_free_form_survives_an_offline_hub(capsys: pytest.CaptureFixture[str]) -> None:
    ref = wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: "hf.co/unsloth/gemma-3-4b-it-GGUF"),
        curated=CURATED,
        sys=FakeSystem(urls=_offline),
    )
    assert ref == models.ModelRef(raw="hf.co/unsloth/gemma-3-4b-it-GGUF", kind="hf_gguf")
    # Collapsed: rich wraps the notice at 80 columns, between "Ollama" and "pick".
    assert "letting Ollama pick" in " ".join(capsys.readouterr().out.split())


CPU_ONLY = detect.Machine("linux", "x86_64", "none", 16.0)


def test_choose_model_rejects_hf_repo_with_gguf_hint_where_nothing_can_serve_it() -> None:
    with pytest.raises(FriendlyError) as exc:
        wizard.choose_model(
            CPU_ONLY,
            config.Config(),
            ui=FakeUI(reader=lambda *a, **k: "meta-llama/Llama-3.3-70B-Instruct"),
            curated=CURATED,
            sys=FakeSystem(),
        )
    assert "GGUF" in exc.value.fix


def test_choose_model_non_decimal_digit_is_a_model_ref_not_a_crash() -> None:
    """`str.isdigit()` is true for "²", which `int()` refuses — that must not traceback."""
    ref = wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: "²"),
        curated=CURATED,
        sys=FakeSystem(),
    )
    assert ref.raw == "²"
    assert ref.kind == "ollama"


THREE = [
    models.CuratedModel(name="A", ref="qwen3:0.6b", min_ram_gb=2),
    models.CuratedModel(name="B", ref="llama3.2:3b", min_ram_gb=6),
    models.CuratedModel(name="C", ref="gemma3:4b", min_ram_gb=6),
]

TINY = detect.Machine(
    os="macos",
    arch="arm64",
    gpu="apple",
    ram_gb=1.0,
)


def test_choose_model_explains_an_empty_curated_list(capsys: pytest.CaptureFixture[str]) -> None:
    """An empty table is a dead end; say why it's empty and what still works."""
    ref = wizard.choose_model(
        TINY,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: "qwen3:0.6b"),
        curated=CURATED,
        sys=FakeSystem(),
    )
    assert ref.raw == "qwen3:0.6b"
    out = capsys.readouterr().out
    assert "Nothing in the curated list" in out
    assert "qwen3:0.6b" in out


def test_choose_model_reprompts_once_on_an_out_of_range_number(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 99 against 3 rows is a mistyped pick, not a model called 99."""
    answers = iter(["99", "3"])
    ref = wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: next(answers)),
        curated=THREE,
        sys=FakeSystem(),
    )
    assert ref.raw == "gemma3:4b"
    assert "only 3" in capsys.readouterr().out


def test_choose_model_second_bad_number_falls_through_as_a_model_ref() -> None:
    """The re-prompt is bounded: one explanation, then the flow moves on."""
    answers = iter(["99", "77"])
    ref = wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: next(answers)),
        curated=THREE,
        sys=FakeSystem(),
    )
    assert ref.raw == "77"


def test_choose_model_without_a_terminal_is_a_friendly_error() -> None:
    def no_terminal(*a: Any, **k: Any) -> str:
        raise EOFError("stdin is not a terminal")

    with pytest.raises(FriendlyError) as exc:
        wizard.choose_model(
            INFO, config.Config(), ui=FakeUI(reader=no_terminal), curated=CURATED, sys=FakeSystem()
        )
    assert exc.value.problem == (
        "Choosing a model needs an answer, and there is no terminal to ask."
    )
    assert "lepika model add <model>" in exc.value.fix


def test_run_wizard_orders_engine_then_pull_then_ui_then_browser(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The real path's ordering is the whole product: pin it, faking every callee."""
    events: list[str] = []
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: "1"))
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: events.append("engine"))
    monkeypatch.setattr(engine, "pull_model", lambda url, ref, **k: events.append("pull"))
    monkeypatch.setattr(
        ollama_cloud, "offer", lambda info, cfg, **k: bool(events.append("cloud offer")) or cfg
    )
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: events.append("ui"))
    monkeypatch.setattr(cli, "_open_browser", lambda url: events.append("browser"))

    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0
    assert events == ["engine", "pull", "cloud offer", "ui", "browser"]
    assert config.load().model == "llama3.2:3b"
    assert "http://localhost:3000" in result.output


def test_wizard_keeps_the_old_model_when_the_pull_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Saving before the pull recorded a model the machine does not have."""
    config.save(config.Config(model="previous:model"))
    machine = FakeSystem()  # no Docker: Express, unasked
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    face = FakeUI(reader=lambda *a, **k: "1")
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)

    def boom(url: str, ref: Any, **k: Any) -> None:
        raise FriendlyError("Failed to pull model.", "Check the name.")

    monkeypatch.setattr(engine, "pull_model", boom)
    monkeypatch.setattr(
        openwebui, "ensure_openwebui", lambda cfg, **k: pytest.fail("no UI after a failed pull")
    )

    with pytest.raises(FriendlyError):
        wizard.run_wizard(
            INFO,
            sys=machine,
            ui=face,
            backends=lambda cfg: backend.backend_for(cfg, sys=machine, ui=face),
        )
    assert config.load().model == "previous:model"


def test_dry_run_writes_nothing_and_executes_nothing(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: "1"))

    def never(name: str) -> Any:
        def stub(*a: Any, **k: Any) -> Any:
            raise AssertionError(f"--dry-run must not call {name}")

        return stub

    # A dry run installs nothing, downloads nothing, starts nothing, opens nothing:
    # if the early return ever moves, these fail loudly instead of running for real.
    monkeypatch.setattr(ollama, "ensure_ollama", never("ollama.ensure_ollama"))
    monkeypatch.setattr(engine, "pull_model", never("engine.pull_model"))
    monkeypatch.setattr(openwebui, "ensure_openwebui", never("openwebui.ensure_openwebui"))
    monkeypatch.setattr(cli, "_open_browser", never("cli._open_browser"))

    result = runner.invoke(cli.app, ["--dry-run"])
    assert result.exit_code == 0
    assert "would: pull model llama3.2:3b" in result.output
    # "would:" means would: a dry run leaves no config behind either.
    assert not config.config_path().exists()
    assert not (isolated_home / "stack").exists()


def test_choose_model_prompt_lists_all_three_model_ref_shapes() -> None:
    """Two of three shapes reads as "vLLM refs are not accepted here"."""
    prompts: list[str] = []
    wizard.choose_model(
        INFO,
        config.Config(),
        ui=FakeUI(reader=lambda prompt, **k: bool(prompts.append(prompt)) or "1"),
        curated=CURATED,
        sys=FakeSystem(),
    )
    assert "qwen3:8b" in prompts[0]
    assert "hf.co/<org>/<repo>-GGUF" in prompts[0]
    assert "· <org>/<repo>" in prompts[0]


def test_dry_run_says_it_would_import_a_full_weight_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: "Qwen/Qwen3.5-2B"))
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    result = runner.invoke(cli.app, ["--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would: import Qwen/Qwen3.5-2B into Ollama (nvfp4)" in result.output
    assert "would: pull" not in result.output


def test_wizard_acquires_the_model_through_acquire(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: "Qwen/Qwen3.5-2B"))
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(ollama_cloud, "offer", lambda info, cfg, **k: cfg)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    monkeypatch.setattr(acquire, "acquire", lambda info, cfg, ref, **k: (cfg, "Qwen/Qwen3.5-2B"))
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, result.output
    assert config.load().model == "Qwen/Qwen3.5-2B"


def test_wizard_keeps_a_token_typed_during_the_import_in_the_config_it_saves(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The import saves the token as it is typed; the wizard's model save must keep it."""
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(
        ui,
        "REAL",
        FakeUI(
            reader=lambda prompt, **k: "Qwen/Qwen3.5-2B",
            secrets=["hf_new"],
            confirm_reader=lambda q, **k: True,
        ),
    )
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(ollama_cloud, "offer", lambda info, cfg, **k: cfg)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    monkeypatch.setattr(mlx, "ensure_mlx", lambda info, **k: None)
    monkeypatch.setattr(hf, "fetch_config", lambda repo, dest, token="", **k: {})
    monkeypatch.setattr(hf, "download", lambda repo, dest, token="", **k: None)
    monkeypatch.setattr(engine, "import_model", lambda url, name, source, **k: None)

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if not token:
            raise hf.GatedRepo("'x/y' is gated or private on Hugging Face.", "Accept its licence.")
        return hf.Preflight(files=("model.safetensors",), total_bytes=1, download_bytes=1)

    monkeypatch.setattr(hf, "preflight", preflight)
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, result.output
    saved = config.load()
    assert (saved.model, saved.hf_token) == ("Qwen/Qwen3.5-2B", "hf_new")


def test_wizard_declined_download_keeps_the_old_model(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Saying no to the size leaves the stack up and the previous model still the default."""
    config.save(config.Config(model="previous:model"))
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(ui, "REAL", FakeUI(reader=lambda *a, **k: "Qwen/Qwen3.5-2B"))
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: None)
    monkeypatch.setattr(ollama_cloud, "offer", lambda info, cfg, **k: cfg)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    monkeypatch.setattr(acquire, "acquire", lambda info, cfg, ref, **k: (cfg, None))
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, result.output
    assert config.load().model == "previous:model"


# Already size-sorted, as `gguf.list_builds` returns them. On the 16 GB Mac (INFO) the
# Metal budget is 10.7 GB and 80 % of it 8.5 GB: IQ4_XS is the ★, Q4_K_M is "mixed"
# (under 80 % of RAM and under 1.5x the GPU), Q8_0 exceeds 80 % of RAM and is hidden.
BUILDS = [
    gguf.Build("UD-IQ2_M", int(6.0e9)),
    gguf.Build("UD-IQ4_XS", int(8.0e9)),
    gguf.Build("UD-Q4_K_M", int(12.0e9)),
    gguf.Build("Q8_0", int(28.7e9)),
]
GGUF_REF = models.ModelRef(raw="hf.co/unsloth/Qwen3.8-27B-GGUF", kind="hf_gguf")


def _listing(builds: list[gguf.Build]) -> Any:
    calls: list[str] = []

    def fake(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        calls.append(repo)
        return builds

    fake.calls = calls  # type: ignore[attr-defined]
    return fake


def test_choose_quant_enter_takes_the_recommended_build(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    prompts: list[tuple[str, dict[str, Any]]] = []

    def ask(prompt: str, **kwargs: Any) -> str:
        prompts.append((prompt, kwargs))
        return ""

    ref = wizard.choose_quant(
        GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=ask), sys=FakeSystem()
    )
    assert ref == models.ModelRef(raw="hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS", kind="hf_gguf")
    assert prompts == [("Pick a number", {"default": "2"})]
    out = capsys.readouterr().out
    assert "UD-IQ4_XS ★" in out
    assert "fits your GPU" in out
    assert "1 larger build hidden — too big for your" in out and "16 GB RAM" in out
    assert "GPU + some CPU" in out  # UD-Q4_K_M, row 3
    assert "Q8_0" not in out


def test_choose_quant_number_picks_another_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    ref = wizard.choose_quant(
        GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=lambda *a, **k: "3"), sys=FakeSystem()
    )
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M"


def test_choose_quant_reprompts_once_then_takes_the_recommendation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    answers = iter(["9", "banana"])
    ref = wizard.choose_quant(
        GGUF_REF,
        config.Config(),
        INFO,
        ui=FakeUI(reader=lambda *a, **k: next(answers)),
        sys=FakeSystem(),
    )
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS"
    assert "Pick 1 to 3." in capsys.readouterr().out


def test_choose_quant_lists_a_public_repo_without_the_saved_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        seen.append(token)
        return BUILDS

    monkeypatch.setattr(gguf, "list_builds", fake)
    cfg = config.Config(hf_token="hf_saved")
    wizard.choose_quant(GGUF_REF, cfg, INFO, ui=FakeUI(reader=lambda *a, **k: ""), sys=FakeSystem())
    assert seen == [""]


def test_choose_quant_sends_the_saved_token_only_after_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fake(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        seen.append(token)
        if not token:
            raise gguf.Unavailable("HTTP Error 404", status=404)
        return BUILDS

    monkeypatch.setattr(gguf, "list_builds", fake)
    cfg = config.Config(hf_token="hf_saved")
    ref = wizard.choose_quant(
        GGUF_REF, cfg, INFO, ui=FakeUI(reader=lambda *a, **k: ""), sys=FakeSystem()
    )
    assert seen == ["", "hf_saved"]
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS"


def test_choose_quant_leaves_an_explicit_tag_alone_without_asking_anyone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    listing = _listing(BUILDS)
    monkeypatch.setattr(gguf, "list_builds", listing)
    tagged = models.ModelRef(raw="hf.co/unsloth/x-GGUF:Q4_K_M", kind="hf_gguf")

    def never(*a: Any, **k: Any) -> str:
        raise AssertionError("no prompt for a tagged ref")

    assert (
        wizard.choose_quant(
            tagged, config.Config(), INFO, ui=FakeUI(reader=never), sys=FakeSystem()
        )
        == tagged
    )
    assert listing.calls == []


def test_choose_quant_ignores_refs_that_are_not_hf_gguf(monkeypatch: pytest.MonkeyPatch) -> None:
    listing = _listing(BUILDS)
    monkeypatch.setattr(gguf, "list_builds", listing)
    for ref in (models.parse_model_ref("qwen3:8b"), models.parse_model_ref("Qwen/Qwen3.5-2B")):
        assert wizard.choose_quant(ref, config.Config(), INFO, sys=FakeSystem(), ui=FakeUI()) == ref
    assert listing.calls == []


def test_choose_quant_falls_through_silently_on_a_repo_without_gguf(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([]))
    ref = models.ModelRef(raw="hf.co/Qwen/Qwen3.5-2B", kind="hf_gguf")
    assert wizard.choose_quant(ref, config.Config(), INFO, sys=FakeSystem(), ui=FakeUI()) == ref
    assert capsys.readouterr().out == ""


def test_choose_quant_skips_a_malformed_repo_id_silently(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = _listing(BUILDS)
    monkeypatch.setattr(gguf, "list_builds", listing)
    ref = models.ModelRef(raw="hf.co/../etc", kind="hf_gguf")
    assert wizard.choose_quant(ref, config.Config(), INFO, sys=FakeSystem(), ui=FakeUI()) == ref
    assert listing.calls == []
    assert capsys.readouterr().out == ""


def test_choose_quant_says_so_when_nothing_fits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q8_0", int(28.7e9))]))

    def never(*a: Any, **k: Any) -> str:
        raise AssertionError("nothing to pick from")

    assert (
        wizard.choose_quant(
            GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=never), sys=FakeSystem()
        )
        == GGUF_REF
    )
    assert "None of the 1 builds fits in your 16 GB RAM" in capsys.readouterr().out


def test_choose_quant_names_the_ram_budget_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q4_K_M", int(4e9))]))
    wizard.choose_quant(
        GGUF_REF, config.Config(), CPU_ONLY, ui=FakeUI(reader=lambda *a, **k: ""), sys=FakeSystem()
    )
    out = capsys.readouterr().out
    assert "Fit (16 GB RAM)" in out and "CPU only — slow" in out


def test_choose_quant_probes_nvidia_memory_only_when_it_lists(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q4_K_M", int(4e9))]))
    nvidia = detect.Machine("linux", "x86_64", "nvidia", 32.0)

    sys = FakeSystem(stdout={"nvidia-smi": "16303\n"})
    wizard.choose_quant(
        GGUF_REF, config.Config(), nvidia, sys=sys, ui=FakeUI(reader=lambda *a, **k: "")
    )
    assert "Fit (16 GB GPU)" in capsys.readouterr().out
    assert [cmd[0] for cmd in sys.ran] == ["nvidia-smi"]


def test_choose_quant_budgets_no_gpu_for_a_container_on_apple_silicon(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q4_K_M", int(4e9))]))
    cfg = config.Config(mode="server")

    sys = FakeSystem(stdout={"docker info": ""})  # Docker's memory unknown: the Mac's RAM
    wizard.choose_quant(GGUF_REF, cfg, INFO, sys=sys, ui=FakeUI(reader=lambda *a, **k: ""))
    assert sys.ran == [DOCKER_INFO], "no GPU probe"
    out = capsys.readouterr().out
    assert "Fit (16 GB RAM)" in out and "CPU only — slow" in out


def test_choose_quant_says_a_remote_engine_is_sized_against_this_machine(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    cfg = config.Config(engine_managed=False, engine_url="http://box:11434")
    ref = wizard.choose_quant(
        GGUF_REF, cfg, INFO, ui=FakeUI(reader=lambda *a, **k: ""), sys=FakeSystem()
    )
    out = " ".join(capsys.readouterr().out.split())
    assert "Sized against this machine — the engine at http://box:11434 is what runs it." in out
    assert ref.raw.endswith(":UD-IQ4_XS")


def test_choose_quant_never_probes_the_gpu_when_the_listing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        raise gguf.Unavailable("offline")

    monkeypatch.setattr(gguf, "list_builds", unavailable)
    nvidia = detect.Machine("linux", "x86_64", "nvidia", 32.0)

    sys = FakeSystem()
    assert wizard.choose_quant(GGUF_REF, config.Config(), nvidia, sys=sys, ui=FakeUI()) == GGUF_REF
    assert sys.ran == [], "no probe"


def test_choose_quant_enter_lets_ollama_pick_when_nothing_is_recommended(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("BF16", int(4e9))]))
    asked = []

    def ask(*a: Any, **k: Any) -> str:
        asked.append(a)
        if len(asked) > 1:
            raise AssertionError("asked twice")
        return ""

    assert (
        wizard.choose_quant(
            GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=ask), sys=FakeSystem()
        )
        == GGUF_REF
    )
    assert "Letting Ollama pick." in capsys.readouterr().out


def _no_terminal(*a: Any, **k: Any) -> str:
    raise EOFError("stdin is not a terminal")


def test_choose_quant_takes_the_recommendation_when_there_is_no_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    ref = wizard.choose_quant(
        GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=_no_terminal), sys=FakeSystem()
    )
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS"
    assert "No terminal to ask — taking UD-IQ4_XS." in " ".join(capsys.readouterr().out.split())


def test_choose_quant_lets_ollama_pick_without_a_terminal_or_a_recommendation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # BF16 fits, but `recommend` never returns an unquantized build: no ★ to fall back to.
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("BF16", int(4e9))]))
    assert (
        wizard.choose_quant(
            GGUF_REF, config.Config(), INFO, ui=FakeUI(reader=_no_terminal), sys=FakeSystem()
        )
        == GGUF_REF
    )
    assert "letting Ollama pick" in " ".join(capsys.readouterr().out.split())


def _docker_vm(memtotal: str) -> FakeSystem:
    """`docker info` reporting the VM's MemTotal. Each test asserts it was the only
    probe: `sys.ran == [DOCKER_INFO]`."""
    return FakeSystem(stdout={"docker info": memtotal})


DOCKER_DESKTOP_DEFAULT = "8320299008\n"  # 7.75 GiB: a 16 GB Mac's Docker Desktop VM
DOCKER_INFO = ["docker", "info", "--format", "{{.MemTotal}}"]


def _server() -> config.Config:
    return config.Config(mode="server")


def test_choose_quant_sizes_a_server_engine_against_dockers_memory(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The engine container cannot use the Mac's 16 GB, only the VM's 7.75: 80 % of
    that is 6.2 GB, so only UD-IQ2_M (6.0 GB) can load and it has to be the ★."""
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    sys = _docker_vm(DOCKER_DESKTOP_DEFAULT)
    ref = wizard.choose_quant(
        GGUF_REF, _server(), INFO, sys=sys, ui=FakeUI(reader=lambda *a, **k: "")
    )
    assert sys.ran == [DOCKER_INFO]
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ2_M"
    out = " ".join(capsys.readouterr().out.split())  # Rich wraps at 80 columns
    assert "Fit (Docker's 8 GB)" in out
    assert "UD-IQ4_XS" not in out
    assert "3 larger builds hidden — too big for Docker's 8 GB" in out
    assert "Settings → Resources" in out  # where Docker Desktop's memory is raised


def test_choose_quant_in_server_mode_keeps_ram_wording_when_docker_has_it_all(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Linux: containers share the host's memory, so there is nothing to explain."""
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q4_K_M", int(4e9))]))
    linux = f"{int(16.0 * 2**30)}\n"
    sys = _docker_vm(linux)
    wizard.choose_quant(
        GGUF_REF, _server(), CPU_ONLY, sys=sys, ui=FakeUI(reader=lambda *a, **k: "")
    )
    assert sys.ran == [DOCKER_INFO]
    out = capsys.readouterr().out
    assert "Fit (16 GB RAM)" in out
    assert "Docker" not in out


def test_choose_quant_in_express_never_asks_docker(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(gguf, "list_builds", _listing([gguf.Build("Q4_K_M", int(4e9))]))

    sys = FakeSystem()
    wizard.choose_quant(
        GGUF_REF, config.Config(), CPU_ONLY, sys=sys, ui=FakeUI(reader=lambda *a, **k: "")
    )
    assert sys.ran == [], "no probe without a GPU in Express"
    assert "Fit (16 GB RAM)" in capsys.readouterr().out


SIZED = [
    models.CuratedModel(name="Small", ref="llama3.2:3b", min_ram_gb=6),
    models.CuratedModel(name="Medium", ref="gemma3:12b", min_ram_gb=12),
]


def test_choose_model_lists_what_fits_dockers_memory_in_server_mode(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A 12 GB model offered to a 7.75 GiB VM is a pull that can never load."""
    sys = _docker_vm(DOCKER_DESKTOP_DEFAULT)
    ref = wizard.choose_model(
        INFO, _server(), sys=sys, ui=FakeUI(reader=lambda *a, **k: "1"), curated=SIZED
    )
    assert sys.ran == [DOCKER_INFO]
    assert ref.raw == "llama3.2:3b"
    out = " ".join(capsys.readouterr().out.split())  # Rich wraps at 80 columns
    assert "Models that fit Docker's 8 GB" in out
    assert "gemma3:12b" not in out


def test_choose_model_in_express_lists_what_fits_the_machine(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sys = FakeSystem()
    wizard.choose_model(
        INFO, config.Config(), sys=sys, ui=FakeUI(reader=lambda *a, **k: "1"), curated=SIZED
    )
    assert sys.ran == [], "Express runs no probe"
    out = capsys.readouterr().out
    assert "Models that fit your 16 GB" in out
    assert "gemma3:12b" in out


def test_choose_model_carries_its_system_into_the_quant_picker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typed tagless GGUF repo goes on to the quant picker, and the GPU it sizes
    against must be the one the caller's System reports, not the real machine's."""
    monkeypatch.setattr(gguf, "list_builds", _listing(BUILDS))
    nvidia = detect.Machine("linux", "x86_64", "nvidia", 64.0)
    # 8 GiB of GPU: 80 % of it is 6.9 GB, so only UD-IQ2_M (6.0 GB) can be the ★. With
    # no GPU figure the ★ would be a CPU build sized against the 64 GB of RAM.
    sys = FakeSystem(stdout={"nvidia-smi": "8192\n"})
    answers = iter([GGUF_REF.raw, ""])  # the repo, then Enter at the quant prompt
    ref = wizard.choose_model(
        nvidia,
        config.Config(),
        ui=FakeUI(reader=lambda *a, **k: next(answers)),
        curated=SIZED,
        sys=sys,
    )
    assert sys.ran == [["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]]
    assert ref.raw == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ2_M"


@pytest.mark.parametrize(
    ("served", "said_last"),
    [("llama3.2:3b", "Ready"), (None, "No model yet")],
    ids=["pulled", "declined"],
)
def test_the_cli_announces_the_wizards_stack_once_it_is_up_then_opens_it(
    served: str | None, said_last: str, monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The wizard hands back what it started; "Ready" and the browser come after the UI."""
    # With OpenWebUI's offline models in place, nothing is said about them in between.
    offline_models_present(paths.openwebui_data_dir())
    events: list[str] = []
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())  # no Docker: Express, unasked
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    face = FakeUI(reader=lambda *a, **k: "1")
    monkeypatch.setattr(face, "say", lambda text, **k: events.append(f"say:{text}"))
    monkeypatch.setattr(ui, "REAL", face)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: events.append("engine"))
    monkeypatch.setattr(ollama_cloud, "offer", lambda info, cfg, **k: cfg)
    monkeypatch.setattr(acquire, "acquire", lambda info, cfg, ref, **k: (cfg, served))
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: events.append("ui"))
    monkeypatch.setattr(cli, "_open_browser", lambda url: events.append(f"browser:{url}"))
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, result.output
    after_ui = events[events.index("ui") + 1 :]
    assert after_ui[0] == "say:[green]✓ Ready:[/green] http://localhost:3000"
    assert said_last in after_ui[-2]
    assert after_ui[-1] == "browser:http://localhost:3000"
    assert len(after_ui) == (2 if served else 3)


def test_dry_run_never_says_it_would_install_ollama_for_someone_elses_engine(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(engine_managed=False, engine_url="http://box:11435"))
    monkeypatch.setattr(detect, "detect", lambda **k: INFO)
    monkeypatch.setattr(system, "REAL", FakeSystem())
    monkeypatch.setattr(models, "load_curated", lambda **k: CURATED)
    monkeypatch.setattr(ui, "REAL", FakeUI(answers=["1"]))
    result = runner.invoke(cli.app, ["--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would: check that a remote engine answers" in result.output
    assert "would: ensure Ollama" not in result.output


HOSTED = config.with_hosted_engine(config.Config(), "gpu-box")
PICKER = link.remote_cmd("model-add")


@pytest.fixture()
def hosted_run(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> list[str]:
    """Bare `lepika` on a laptop using `gpu-box`; the model each UI start was given."""
    config.save(HOSTED)
    started: list[str] = []
    monkeypatch.setattr(
        openwebui, "ensure_openwebui", lambda cfg, **k: started.append(cfg.model) or False
    )
    monkeypatch.setattr(cli, "_open_browser", lambda url: started.append(url))
    return started


def _bare(sys: SshSystem, *args: str, face: FakeUI | None = None) -> Any:
    # `FakeUI` has no answers: a question asked here would fail the test.
    return runner.invoke(cli.app, list(args), obj=fakes.deps(sys=sys, ui=face, machine=INFO))


@pytest.mark.parametrize("args", [[], ["--mode", "express"]], ids=["bare", "express"])
def test_bare_lepika_while_hosted_opens_the_boxes_picker(
    hosted_run: list[str], args: list[str]
) -> None:
    """With Docker here too: the mode is not asked, as the link needs Express."""
    programs = {"ssh": "/usr/bin/ssh", "docker": "/usr/bin/docker"}
    sys = SshSystem(which=programs, picks={"gpu-box": "qwen3:14b"})
    result = _bare(sys, *args)
    assert result.exit_code == 0, result.output
    assert sys.called == [link.remote_argv("gpu-box", PICKER, tty=True)]
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:14b")
    assert hosted_run == ["qwen3:14b", "http://localhost:3000"]
    assert "✓ Ready: http://localhost:3000" in result.output


def test_a_failed_picker_ends_bare_lepika_and_keeps_the_link(hosted_run: list[str]) -> None:
    sys = SshSystem(model_exits={"gpu-box": 1})
    assert _bare(sys).exit_code == 1
    assert hosted_run == []
    assert config.load() == HOSTED
    assert sys.open == {"gpu-box": True}


@pytest.mark.parametrize("model", ["", "qwen3:14b"], ids=["no-model", "model"])
def test_bare_lepika_while_hosted_without_a_terminal_only_starts(
    hosted_run: list[str], model: str
) -> None:
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model=model)})
    result = _bare(sys, face=FakeUI(no_terminal=True))
    assert result.exit_code == 0, result.output
    assert sys.called == []
    assert config.load().model == model
    hint = "No model on gpu-box yet — log in with `ssh gpu-box`, then run `lepika model add`."
    assert (hint in result.output) == (not model)


def test_dry_run_while_hosted_runs_nothing(hosted_run: list[str]) -> None:
    sys = SshSystem()
    result = _bare(sys, "--dry-run")
    assert result.exit_code == 0, result.output
    assert [line for line in result.output.splitlines() if line.startswith("would:")] == [
        "would: run `lepika model add` on gpu-box",
        "would: start OpenWebUI on port 3000",
        "would: open http://localhost:3000",
    ]
    assert (sys.ssh(), sys.requested, hosted_run) == ([], [], [])
    assert config.load() == HOSTED
