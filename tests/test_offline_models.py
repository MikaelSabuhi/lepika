from __future__ import annotations

import os
import sys as python_sys
import types
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, offline_models_present, routes

from lepika import hf, offline_models, ollama, openwebui, paths
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.express import ExpressBackend

CANARY = "hf_CANARYofflineMODELStoken0123456789"
WARNING = (
    "Document uploads and voice input need models that aren't downloaded yet — "
    "run `lepika update` while online."
)
_HEALTH = "http://127.0.0.1:3000/health"
_INSTALLED = {"uv tool list": "open-webui v0.13.3\n- open-webui\n"}
_MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def _data_dir() -> Path:
    return paths.openwebui_data_dir()


def _cache_of(model: offline_models.OfflineModel, data_dir: Path) -> Path:
    return openwebui.cache_dirs(data_dir)[model.cache_var]


def _repo_dir(cache: Path, repo: str) -> Path:
    return cache / ("models--" + repo.replace("/", "--"))


def _snapshot(cache: Path, repo: str, files: Iterable[str], commit: str = "c0ffee") -> Path:
    """A hub-cache entry as `hf download --cache-dir` leaves it: refs/main naming the
    commit, and the files under snapshots/<commit>/."""
    root = _repo_dir(cache, repo)
    (root / "refs").mkdir(parents=True, exist_ok=True)
    (root / "refs" / "main").write_text(commit)
    snapshot = root / "snapshots" / commit
    for name in files:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    return snapshot


def _complete(model: offline_models.OfflineModel) -> list[str]:
    """The files a complete download of `model` holds: every name its patterns ask for."""
    return {
        _MINILM: [
            "config.json",
            "modules.json",
            "sentence_bert_config.json",
            "tokenizer.json",
            "vocab.txt",
            "model.safetensors",
            "1_Pooling/config.json",
        ],
        "TaylorAI/bge-micro-v2": [
            "config.json",
            "modules.json",
            "tokenizer.json",
            "vocab.txt",
            "model.safetensors",
            "1_Pooling/config.json",
        ],
        "Systran/faster-whisper-base": [
            "config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.txt",
        ],
    }[model.repo]


def _hf_streams(sys: FakeSystem) -> list[tuple[list[str], dict[str, Any]]]:
    return [(cmd, kw) for cmd, kw in sys.streamed if "huggingface_hub" in cmd]


def test_offline_models_are_what_openwebui_loads() -> None:
    """The embedding model RAG_EMBEDDING_MODEL pins, the auxiliary model
    routers/evaluations.py:51 loads by name, and the Whisper model WHISPER_MODEL pins —
    each with the files its loader reads, and no other weight format."""
    found = {(m.repo, m.cache_var, m.include) for m in offline_models.OFFLINE_MODELS}
    embedding = ("*.json", "*.txt", "model.safetensors", "1_Pooling/*")
    assert found == {
        (_MINILM, "SENTENCE_TRANSFORMERS_HOME", embedding),
        ("TaylorAI/bge-micro-v2", "SENTENCE_TRANSFORMERS_HOME", embedding),
        (
            "Systran/faster-whisper-base",
            "WHISPER_MODEL_DIR",
            ("config.json", "model.bin", "tokenizer.json", "vocabulary.*"),
        ),
    }


def test_fetch_is_anonymous(isolated_home: Path) -> None:
    sys = FakeSystem(environ={"HF_TOKEN": CANARY, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "0"})
    offline_models.fetch(_data_dir(), sys=sys)
    streams = _hf_streams(sys)
    assert len(streams) == len(offline_models.OFFLINE_MODELS)
    for (cmd, kw), model in zip(streams, offline_models.OFFLINE_MODELS, strict=True):
        env = kw["env"]
        leaked = CANARY in " ".join(cmd) or CANARY in env.values() or "HF_TOKEN" in env
        assert not leaked, "canary leaked"
        assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        assert cmd[: len(hf.HF_CMD)] == list(hf.HF_CMD)
        assert cmd[len(hf.HF_CMD) : len(hf.HF_CMD) + 2] == ["download", model.repo]
        cache = cmd[cmd.index("--cache-dir") + 1]
        assert cache == str(_cache_of(model, _data_dir()))
        assert Path(cache).is_relative_to(_data_dir())
        included = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--include"]
        assert included == list(model.include)


def test_fetch_failure_is_friendly_and_tokenless(isolated_home: Path) -> None:
    sys = FakeSystem(environ={"HF_TOKEN": CANARY}, stream=(1, "boom"))
    with pytest.raises(FriendlyError) as exc:
        offline_models.fetch(_data_dir(), sys=sys)
    text = f"{exc.value.problem} {exc.value.fix}"
    leaked = CANARY in text
    assert not leaked, "canary leaked"
    assert "lepika update" in exc.value.fix


def test_fetch_drops_the_tree_listing(isolated_home: Path) -> None:
    """huggingface_hub caches the repo's full file list beside a download, and an
    offline lookup that names no patterns (OpenWebUI's get_model_path) then calls the
    snapshot incomplete, because the other weight formats were never fetched."""

    def download(cmd: list[str], cwd: Path | None) -> None:
        model = next(m for m in offline_models.OFFLINE_MODELS if m.repo in cmd)
        _snapshot(_cache_of(model, _data_dir()), model.repo, _complete(model))
        trees = _repo_dir(_cache_of(model, _data_dir()), model.repo) / "trees"
        trees.mkdir()
        (trees / "c0ffee.json").write_text("{}")

    offline_models.fetch(_data_dir(), sys=FakeSystem(while_streaming=download))
    for model in offline_models.OFFLINE_MODELS:
        root = _repo_dir(_cache_of(model, _data_dir()), model.repo)
        assert not (root / "trees").exists()
        assert (root / "snapshots" / "c0ffee" / "config.json").is_file()


def test_missing_detects_snapshot_files(isolated_home: Path) -> None:
    data_dir = _data_dir()
    assert offline_models.missing(data_dir) == list(offline_models.OFFLINE_MODELS)

    offline_models_present(data_dir)
    assert offline_models.missing(data_dir) == []

    # One file a loader needs is gone: that model, and only it, is missing.
    whisper = next(m for m in offline_models.OFFLINE_MODELS if m.repo.startswith("Systran/"))
    snapshot = _repo_dir(_cache_of(whisper, data_dir), whisper.repo) / "snapshots" / "c0ffee"
    (snapshot / "model.bin").unlink()
    assert offline_models.missing(data_dir) == [whisper]


def test_missing_needs_a_match_for_every_pattern(isolated_home: Path) -> None:
    """A download that stopped after the weights but before the tokenizer files is not
    one the loader can use."""
    data_dir = _data_dir()
    offline_models_present(data_dir)
    whisper = next(m for m in offline_models.OFFLINE_MODELS if m.repo.startswith("Systran/"))
    snapshot = _repo_dir(_cache_of(whisper, data_dir), whisper.repo) / "snapshots" / "c0ffee"
    (snapshot / "vocabulary.x").unlink()
    assert offline_models.missing(data_dir) == [whisper]


def test_missing_needs_the_snapshot_refs_main_names(isolated_home: Path) -> None:
    """An offline lookup resolves `main` through refs/main: files under some other
    snapshot are not ones OpenWebUI will find."""
    data_dir = _data_dir()
    offline_models_present(data_dir)
    minilm = offline_models.OFFLINE_MODELS[0]
    root = _repo_dir(_cache_of(minilm, data_dir), minilm.repo)
    (root / "refs" / "main").write_text("deadbeef")
    assert offline_models.missing(data_dir) == [minilm]
    (root / "refs" / "main").unlink()
    assert offline_models.missing(data_dir) == [minilm]


def _default_minilm(hub: Path) -> Path:
    """MiniLM as an earlier OpenWebUI left it in the default hub cache: every weight
    format, plus the tree listing and the blobs."""
    snapshot = _snapshot(
        hub, _MINILM, [*_complete(offline_models.OFFLINE_MODELS[0]), "onnx/model.onnx"]
    )
    root = snapshot.parent.parent
    (root / "blobs").mkdir()
    (root / "blobs" / "0123").write_text("blob")
    (root / "trees").mkdir()
    (root / "trees" / "c0ffee.json").write_text("{}")
    return root


def test_seed_from_default_cache_copies_minilm(isolated_home: Path, tmp_path: Path) -> None:
    hub = tmp_path / "default-hub"
    _default_minilm(hub)
    data_dir = _data_dir()
    offline_models.seed_from_default_cache(data_dir, {"HF_HUB_CACHE": str(hub)})
    minilm = offline_models.OFFLINE_MODELS[0]
    assert minilm not in offline_models.missing(data_dir)
    seeded = _repo_dir(_cache_of(minilm, data_dir), _MINILM)
    # Only what OpenWebUI loads: no other weight formats, no blobs, and no tree
    # listing that would call the copy incomplete.
    assert not (seeded / "snapshots" / "c0ffee" / "onnx").exists()
    assert not (seeded / "blobs").exists()
    assert not (seeded / "trees").exists()


def test_seed_reads_the_cache_hf_home_names(isolated_home: Path, tmp_path: Path) -> None:
    _default_minilm(tmp_path / "hf-home" / "hub")
    offline_models.seed_from_default_cache(_data_dir(), {"HF_HOME": str(tmp_path / "hf-home")})
    assert offline_models.OFFLINE_MODELS[0] not in offline_models.missing(_data_dir())


def test_seed_without_a_default_cache_does_nothing(isolated_home: Path, tmp_path: Path) -> None:
    offline_models.seed_from_default_cache(_data_dir(), {"HF_HUB_CACHE": str(tmp_path / "none")})
    assert offline_models.missing(_data_dir()) == list(offline_models.OFFLINE_MODELS)
    assert not (_data_dir() / "cache").exists()


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_seed_copies_the_files_behind_the_cache_symlinks(
    isolated_home: Path, tmp_path: Path
) -> None:
    """The default cache's snapshot entries are symlinks into blobs/, which is not
    copied: the seed holds the files themselves."""
    hub = tmp_path / "default-hub"
    root = _default_minilm(hub)
    linked = root / "snapshots" / "c0ffee" / "model.safetensors"
    linked.unlink()
    (root / "blobs" / "weights").write_text("weights")
    linked.symlink_to(root / "blobs" / "weights")
    offline_models.seed_from_default_cache(_data_dir(), {"HF_HUB_CACHE": str(hub)})
    minilm = offline_models.OFFLINE_MODELS[0]
    copied = _repo_dir(_cache_of(minilm, _data_dir()), _MINILM) / "snapshots" / "c0ffee"
    assert not (copied / "model.safetensors").is_symlink()
    assert (copied / "model.safetensors").read_text() == "weights"


def _express_machine(*, installed: bool, **kwargs: Any) -> FakeSystem:
    """A machine whose OpenWebUI is down until started, then answers, beside an Ollama
    whose cloud calls are already off."""
    sys = FakeSystem(stdout=dict(_INSTALLED) if installed else {}, **kwargs)
    sys.urls = routes(
        {
            _HEALTH: [OSError("down"), FakeResponse()],
            "http://127.0.0.1:11434/api/status": FakeResponse(b'{"cloud":{"disabled":true}}'),
        }
    )
    return sys


def _start(sys: FakeSystem, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: False)
    info = Machine("linux", "x86_64", "none", 16.0)
    return ExpressBackend(sys=sys, ui=FakeUI()).start(info, Config())


def test_offline_up_without_models_warns_and_starts(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sys = _express_machine(installed=True)
    assert offline_models.missing(_data_dir())
    _start(sys, monkeypatch)
    assert _hf_streams(sys) == [], "a start must never download"
    out = capsys.readouterr().out
    assert " ".join(out.split()).count(WARNING) == 1
    assert len(sys.spawned) == 1


def test_up_with_the_models_present_says_nothing_of_them(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    offline_models_present(_data_dir())
    sys = _express_machine(installed=True)
    _start(sys, monkeypatch)
    assert "lepika update" not in capsys.readouterr().out
    assert len(sys.spawned) == 1


def test_up_seeds_an_upgrading_users_embedding_model(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """OpenWebUI already installed, MiniLM in the default cache an earlier version used:
    copied over on the way up, with nothing downloaded."""
    hub = tmp_path / "default-hub"
    _default_minilm(hub)
    sys = _express_machine(installed=True, environ={"HF_HUB_CACHE": str(hub)})
    _start(sys, monkeypatch)
    assert offline_models.OFFLINE_MODELS[0] not in offline_models.missing(_data_dir())
    assert _hf_streams(sys) == []


def test_first_install_fetches_the_models_before_the_ui_starts(
    isolated_home: Path,
) -> None:
    started_before_fetch: list[bool] = []
    sys = _express_machine(installed=False)
    sys.while_streaming = lambda cmd, cwd: started_before_fetch.append(bool(sys.spawned))
    openwebui.ensure_openwebui(Config(), os_name="linux", sys=sys)
    assert ["uv", "tool", "install", "--python", "3.11", "open-webui"] in sys.ran
    assert len(_hf_streams(sys)) == len(offline_models.OFFLINE_MODELS)
    assert started_before_fetch == [False] * len(offline_models.OFFLINE_MODELS)
    assert len(sys.spawned) == 1


def test_a_failed_first_download_still_starts_the_ui(isolated_home: Path) -> None:
    """The models serve two features; chat works without them, and `lepika up` says how
    to get them."""
    sys = _express_machine(installed=False, stream=(1, "offline"))
    openwebui.ensure_openwebui(Config(), os_name="linux", sys=sys)
    assert len(sys.spawned) == 1


def test_container_caches_are_where_the_image_keeps_them() -> None:
    """The OpenWebUI image's own SENTENCE_TRANSFORMERS_HOME and WHISPER_MODEL_DIR, inside
    the volume at /app/backend/data, laid out as Express lays its data dir."""
    assert offline_models.CONTAINER_CACHE == {
        "SENTENCE_TRANSFORMERS_HOME": "/app/backend/data/cache/embedding/models",
        "WHISPER_MODEL_DIR": "/app/backend/data/cache/whisper/models",
    }
    express = openwebui.cache_dirs(Path("data"))
    for var, path in offline_models.CONTAINER_CACHE.items():
        inside = PurePosixPath(path).relative_to("/app/backend/data")
        assert inside.as_posix() == express[var].relative_to("data").as_posix()
    assert {m.cache_var for m in offline_models.OFFLINE_MODELS} <= set(
        offline_models.CONTAINER_CACHE
    )


def _in_container(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> None:
    """The container's caches, moved to `data_dir` laid out as the image lays them."""
    caches = openwebui.cache_dirs(data_dir)
    moved = {var: str(caches[var]) for var in offline_models.CONTAINER_CACHE}
    monkeypatch.setattr(offline_models, "CONTAINER_CACHE", moved)


def _run_snippet(snippet: str) -> object:
    """What the snippet exits with, as the container's python would: None when it ends."""
    try:
        exec(snippet, {"__name__": "__main__"})
    except SystemExit as stop:
        return stop.code
    return None


def _partial(data_dir: Path) -> None:
    offline_models_present(data_dir)
    whisper = offline_models.OFFLINE_MODELS[2]
    snapshot = _repo_dir(_cache_of(whisper, data_dir), whisper.repo) / "snapshots" / "c0ffee"
    (snapshot / "model.bin").unlink()


def _no_ref(data_dir: Path) -> None:
    offline_models_present(data_dir)
    minilm = offline_models.OFFLINE_MODELS[0]
    (_repo_dir(_cache_of(minilm, data_dir), minilm.repo) / "refs" / "main").write_text("")


@pytest.mark.parametrize(
    "lay_out",
    [lambda d: None, offline_models_present, _partial, _no_ref],
    ids=["empty", "complete", "a weight file short", "refs/main empty"],
)
def test_the_container_check_applies_the_same_rule_as_express(
    lay_out: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Present means refs/main names a snapshot holding a match for every pattern."""
    lay_out(tmp_path)
    _in_container(monkeypatch, tmp_path)
    code = _run_snippet(offline_models.container_check())
    expected = offline_models.CONTAINER_MISSING if offline_models.missing(tmp_path) else 0
    assert code == expected


def _fake_hub(
    monkeypatch: pytest.MonkeyPatch, fail: set[str] | None = None
) -> list[tuple[str, dict[str, Any]]]:
    """huggingface_hub as the container has it: each download leaves a tree listing."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        calls.append((repo_id, kwargs))
        root = _repo_dir(Path(kwargs["cache_dir"]), repo_id)
        (root / "trees").mkdir(parents=True, exist_ok=True)
        if repo_id in (fail or set()):
            raise OSError("Network is unreachable")
        return str(root)

    hub = types.ModuleType("huggingface_hub")
    hub.snapshot_download = snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(python_sys.modules, "huggingface_hub", hub)
    return calls


def test_the_container_download_is_anonymous_and_drops_the_tree_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_container(monkeypatch, tmp_path)
    calls = _fake_hub(monkeypatch)
    assert _run_snippet(offline_models.container_fetch()) is None
    assert calls == [
        (
            m.repo,
            {
                "cache_dir": offline_models.CONTAINER_CACHE[m.cache_var],
                "allow_patterns": list(m.include),
                "token": False,
            },
        )
        for m in offline_models.OFFLINE_MODELS
    ]
    assert list(tmp_path.rglob("trees")) == []


def test_a_failed_container_download_exits_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No traceback on the user's terminal, and no tree listing left behind."""
    _in_container(monkeypatch, tmp_path)
    _fake_hub(monkeypatch, fail={_MINILM})
    assert _run_snippet(offline_models.container_fetch()) == 1
    err = capsys.readouterr().err
    assert err.strip().splitlines() == [f"Couldn't download {_MINILM}: Network is unreachable"]
    assert list(tmp_path.rglob("trees")) == []
