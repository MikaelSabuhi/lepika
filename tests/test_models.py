from __future__ import annotations

import tomllib
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, routes

from lepika import log, models, paths
from lepika.errors import FriendlyError


def test_parse_plain_tag_is_ollama() -> None:
    ref = models.parse_model_ref("qwen3:8b")
    assert ref == models.ModelRef(raw="qwen3:8b", kind="ollama")


def test_parse_hf_gguf_url_normalizes_scheme_and_domain() -> None:
    ref = models.parse_model_ref("https://huggingface.co/unsloth/gemma-3-4b-it-GGUF")
    assert ref.kind == "hf_gguf"
    assert ref.raw == "hf.co/unsloth/gemma-3-4b-it-GGUF"


def test_parse_bare_hf_co_prefix() -> None:
    ref = models.parse_model_ref("hf.co/unsloth/gemma-3-4b-it-GGUF:Q4_K_M")
    assert ref.kind == "hf_gguf"


def test_parse_org_slash_repo_is_hf_repo() -> None:
    ref = models.parse_model_ref("meta-llama/Llama-3.3-70B-Instruct")
    assert ref.kind == "hf_repo"


def test_parse_empty_raises() -> None:
    with pytest.raises(FriendlyError):
        models.parse_model_ref("   ")


def test_a_model_ref_with_a_control_character_is_refused() -> None:
    """A newline in a ref is how a pasted line would smuggle a setting into config.toml."""
    with pytest.raises(FriendlyError) as excinfo:
        models.parse_model_ref("qwen3:8b\nmode = x")
    assert "qwen3:8b" in excinfo.value.fix


def test_load_curated_makes_no_request() -> None:
    """The wizard reads the list LePika has: only `lepika update` asks the network."""
    machine = FakeSystem()  # no URL is answered: a request raises `UnansweredURL`
    curated = models.load_curated(sys=machine)
    assert any(m.ref == "qwen3:8b" for m in curated)
    assert machine.requested == []


_CACHED = 'schema = 1\n[[models]]\nname = "Cached"\nref = "cached:1b"\nmin_ram_gb = 4\n'


def _cache(text: str) -> None:
    (paths.lepika_home() / "models.toml").write_text(text, encoding="utf-8")


def test_load_curated_prefers_valid_cache() -> None:
    _cache(_CACHED)
    curated = models.load_curated(sys=FakeSystem())
    assert curated == [models.CuratedModel(name="Cached", ref="cached:1b", min_ram_gb=4)]


def test_cached_list_from_a_newer_lepika_drops_unknown_keys() -> None:
    _cache(
        "schema = 1\n"
        "\n"
        "[[models]]\n"
        'name = "Future model"\n'
        'ref = "future:1b"\n'
        "min_ram_gb = 4\n"
        'notes = "from the future"\n'
        "context_window = 128000\n"
        'tags = ["experimental"]\n'
    )
    curated = models.load_curated(sys=FakeSystem())
    assert curated == [
        models.CuratedModel(
            name="Future model", ref="future:1b", min_ram_gb=4, notes="from the future"
        )
    ]


_GOOD = 'name = "Good"\nref = "good:1b"\nmin_ram_gb = 4\n'
_GOOD_THEN = f"schema = 1\n[[models]]\n{_GOOD}\n[[models]]\n"

# Each is a list this LePika must not offer: one bad entry rejects the whole file, so a
# half-read list never stands in for the bundled one.
_CORRUPT = {
    "invalid toml": "this is [not valid toml",
    "no models": "schema = 1\n",
    "empty models": "schema = 1\nmodels = []\n",
    "another schema": "schema = 2\n[[models]]\n" + _GOOD,
    "no schema": "[[models]]\n" + _GOOD,
    "models not a list": 'schema = 1\nmodels = "qwen3:8b"\n',
    "missing ref": _GOOD_THEN + 'name = "No ref"\nmin_ram_gb = 8\n',
    # A plausible TOML typo constructs fine and then raises deep inside `fitting`.
    "quoted number": _GOOD_THEN + 'name = "Q"\nref = "q:8b"\nmin_ram_gb = "8"\n',
    "boolean ram": 'schema = 1\n[[models]]\nname = "B"\nref = "b:1b"\nmin_ram_gb = true\n',
    "number name": 'schema = 1\n[[models]]\nname = 42\nref = "n:1b"\nmin_ram_gb = 4\n',
    "number notes": f"schema = 1\n[[models]]\n{_GOOD}notes = 5\n",
    "not utf-8": "schema = 1\n# \udcff\n",
}


@pytest.mark.parametrize("text", list(_CORRUPT.values()), ids=list(_CORRUPT))
def test_load_curated_ignores_corrupt_cache(text: str) -> None:
    (paths.lepika_home() / "models.toml").write_bytes(text.encode("utf-8", "surrogateescape"))
    curated = models.load_curated(sys=FakeSystem())
    assert any(m.ref == "qwen3:8b" for m in curated)
    assert all(m.ref not in ("good:1b", "cached:1b") for m in curated)
    logged = (paths.logs_dir() / log.LOG_FILE).read_text(encoding="utf-8")
    assert logged.count("models.cache_ignored") == 1


def _serving(answer: Any) -> FakeSystem:
    """A system whose request for the published models.toml gets `answer`."""
    if isinstance(answer, str):
        answer = FakeResponse(answer.encode("utf-8"))
    return FakeSystem(urls=routes({models.CURATED_MODELS_URL: answer}))


def test_refresh_saves_a_changed_list_for_the_wizard() -> None:
    step = models.refresh_curated(sys=_serving(_CACHED))
    assert step.component == "Model list"
    assert step.outcome == "upgraded"
    assert models.load_curated(sys=FakeSystem()) == [
        models.CuratedModel(name="Cached", ref="cached:1b", min_ram_gb=4)
    ]


def test_refresh_of_an_unchanged_list_is_current() -> None:
    bundled = models._bundled_models_text()
    step = models.refresh_curated(sys=_serving(bundled))
    assert (step.component, step.outcome) == ("Model list", "current")
    assert not (paths.home_path() / "models.toml").exists()
    _cache(_CACHED)
    assert models.refresh_curated(sys=_serving(_CACHED)).outcome == "current"


@pytest.mark.parametrize(
    "answer",
    [OSError("no network"), "this is [not valid toml", "schema = 1\n", "schema = 2\n"],
    ids=["offline", "invalid toml", "no models", "another schema"],
)
def test_refresh_failure_is_a_note_not_an_error(answer: Any) -> None:
    _cache(_CACHED)
    step = models.refresh_curated(sys=_serving(answer))
    assert (step.component, step.outcome) == ("Model list", "note")
    assert step.detail and "\n" not in step.detail
    # The list LePika already had is still the one offered.
    assert [m.ref for m in models.load_curated(sys=FakeSystem())] == ["cached:1b"]


class _Endless(FakeResponse):
    """A body that never ends; reading it whole would never return."""

    def read(self, amt: int | None = None) -> bytes:
        assert amt is not None, "the whole body was asked for"
        return b"#" * amt


def test_an_oversized_model_list_is_a_note_and_read_no_further() -> None:
    _cache(_CACHED)
    answer = _Endless()
    step = models.refresh_curated(sys=_serving(answer))
    assert (step.component, step.outcome) == ("Model list", "note")
    assert "isn't one this LePika reads" in step.detail
    assert answer.closed
    assert [m.ref for m in models.load_curated(sys=FakeSystem())] == ["cached:1b"]


def test_a_model_list_up_to_the_limit_is_read() -> None:
    padded = _CACHED + "#" * (models._MAX_LIST_BYTES - len(_CACHED.encode()))
    answer = FakeResponse(padded.encode("utf-8"))
    step = models.refresh_curated(sys=_serving(answer))
    assert step.outcome == "upgraded"
    assert answer.closed


def test_a_model_list_that_cant_be_saved_is_a_note_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def full_disk(path: Any, text: str) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(models, "write_private", full_disk)
    step = models.refresh_curated(sys=_serving(_CACHED))
    assert (step.component, step.outcome) == ("Model list", "note")
    assert "keeping the list you have" in step.detail
    logged = (paths.logs_dir() / log.LOG_FILE).read_text(encoding="utf-8")
    assert "models.cache_unsaved" in logged
    assert "No space left" not in logged


def test_refresh_replaces_a_damaged_cache_even_with_the_shipped_list() -> None:
    """A damaged copy left in place would be logged again on every wizard run."""
    _cache("this is [not valid toml")
    step = models.refresh_curated(sys=_serving(models._bundled_models_text()))
    assert step.outcome == "upgraded"
    cached = (paths.home_path() / "models.toml").read_text(encoding="utf-8")
    assert models._parse_curated(cached) == models.load_curated(sys=FakeSystem())


def test_refresh_asks_only_the_published_list() -> None:
    machine = _serving(_CACHED)
    models.refresh_curated(sys=machine)
    assert [r.full_url for r in machine.requested] == [models.CURATED_MODELS_URL]


def test_bundled_list_declares_the_supported_schema() -> None:
    data = tomllib.loads(models._bundled_models_text())
    assert data["schema"] == models.MODELS_SCHEMA == 1


def test_fitting_filters_by_ram() -> None:
    small = models.CuratedModel(name="S", ref="s:1b", min_ram_gb=2)
    big = models.CuratedModel(name="B", ref="b:70b", min_ram_gb=48)
    assert models.fitting([small, big], ram_gb=16.0) == [small]
