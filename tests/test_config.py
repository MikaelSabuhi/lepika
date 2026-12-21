from __future__ import annotations

import dataclasses
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest

from lepika import config
from lepika.errors import FriendlyError


def test_load_returns_defaults_when_no_file(isolated_home: Path) -> None:
    cfg = config.load()
    assert cfg.mode == "express"
    assert cfg.webui_port == 3000
    assert cfg.schema_version == config.SCHEMA_VERSION


def test_a_config_is_never_edited_in_place() -> None:
    """A change is a new value; the one that was loaded keeps describing the file."""
    cfg = config.Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.model = "qwen3:8b"  # type: ignore[misc]
    assert dataclasses.replace(cfg, model="qwen3:8b").model == "qwen3:8b"
    assert cfg.model == ""


def test_save_then_load_round_trips(isolated_home: Path) -> None:
    cfg = config.Config(model="qwen3:8b", webui_port=3210)
    config.save(cfg)
    loaded = config.load()
    assert loaded == cfg
    assert config.config_path().read_text().startswith("schema_version = 2")


def test_saving_always_writes_the_current_schema(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loaded file is upgraded in memory: saving it back under its old number would
    pair a newer key with a schema an older LePika thinks it can read."""
    monkeypatch.setattr(config, "SCHEMA_VERSION", 3)
    config.config_path().write_text('schema_version = 2\nmodel = "qwen3:8b"\n')
    config.save(config.load())
    lines = config.config_path().read_text().splitlines()
    assert "schema_version = 3" in lines
    assert 'model = "qwen3:8b"' in lines


def test_a_schema_1_file_loads_and_is_saved_as_2(isolated_home: Path) -> None:
    config.config_path().write_text(
        'schema_version = 1\nmodel = "qwen3:8b"\nengine_url = "http://gpu-box:11435"\n'
        'engine_managed = false\nengine_key = "abc"\nwebui_port = 3210\n'
    )
    cfg = config.load()
    assert cfg == config.Config(
        model="qwen3:8b",
        engine_url="http://gpu-box:11435",
        engine_managed=False,
        engine_key="abc",
        webui_port=3210,
        engine_host="",
        link_port=11436,
    )
    config.save(cfg)
    assert "schema_version = 2" in config.config_path().read_text().splitlines()
    assert config.load() == cfg


def test_save_leaves_no_temp_file_behind(isolated_home: Path) -> None:
    config.save(config.Config(model="qwen3:8b"))
    assert config.config_path().exists()
    assert not config.config_path().with_suffix(".toml.tmp").exists()


def test_save_keeps_previous_config_when_write_fails(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save that dies mid-write must not damage the config already on disk."""
    original = config.Config(model="keep-me", webui_port=1234)
    config.save(original)
    before = config.config_path().read_text()

    real_fdopen = os.fdopen

    def exploding_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
        # Half-write the temp file, then die before `save` can rename it into place.
        monkeypatch.setattr(os, "fdopen", real_fdopen)
        with real_fdopen(fd, *args, **kwargs) as handle:
            handle.write("half-written garbage")
        raise OSError("disk full")

    # `save` writes through os.fdopen, so that is the seam to break; do NOT call
    # monkeypatch.undo() here — it would also revert the autouse LEPIKA_HOME fixture
    # and point these assertions at the real ~/.lepika.
    monkeypatch.setattr(os, "fdopen", exploding_fdopen)
    with pytest.raises(OSError, match="disk full"):
        config.save(config.Config(model="never-lands"))

    assert config.config_path().read_text() == before
    assert config.load() == original


def test_save_escapes_quotes_and_backslashes_in_strings(isolated_home: Path) -> None:
    """A free-form model ref may contain `"` or `\\`; an unescaped one corrupts the file."""
    cfg = config.Config(model='we"ird\\ref')
    config.save(cfg)
    assert config.load() == cfg


def _load_error(text: str) -> FriendlyError:
    config.config_path().write_text(text, encoding="utf-8")
    with pytest.raises(FriendlyError) as excinfo:
        config.load()
    return excinfo.value


def test_an_unknown_key_suggests_the_nearest_setting(isolated_home: Path) -> None:
    err = _load_error("schema_version = 1\nwebui_prot = 8080\n")
    assert "webui_prot" in err.problem
    assert str(config.config_path()) in err.problem + err.fix
    assert "webui_port" in err.fix


def test_a_mistyped_mode_is_named_not_silently_express(isolated_home: Path) -> None:
    err = _load_error('mode = "sever"\n')
    assert "mode" in err.problem
    assert "sever" in err.problem
    assert "express" in err.problem + err.fix
    assert "server" in err.problem + err.fix


def test_a_quoted_boolean_does_not_expose_the_ui(isolated_home: Path) -> None:
    err = _load_error('exposed = "no"\n')
    assert "exposed" in err.problem


def test_a_quoted_port_is_refused(isolated_home: Path) -> None:
    err = _load_error('webui_port = "abc"\n')
    assert "webui_port" in err.problem


@pytest.mark.parametrize("key", ["api_port", "link_port"])
@pytest.mark.parametrize("port", [0, 70000])
def test_a_port_out_of_range_is_refused(isolated_home: Path, key: str, port: int) -> None:
    err = _load_error(f"{key} = {port}\n")
    assert key in err.problem
    assert str(port) in err.problem


def test_a_boolean_is_not_a_port(isolated_home: Path) -> None:
    err = _load_error("webui_port = true\n")
    assert "webui_port" in err.problem


@pytest.mark.parametrize("length", [-5, 0])
def test_context_length_must_be_positive(isolated_home: Path, length: int) -> None:
    err = _load_error(f"context_length = {length}\n")
    assert "context_length" in err.problem


def test_engine_url_needs_a_scheme(isolated_home: Path) -> None:
    err = _load_error('engine_url = "127.0.0.1:11434"\n')
    assert "engine_url" in err.problem
    assert "http://" in err.problem + err.fix


def test_a_newer_schema_is_refused_with_an_upgrade_hint(isolated_home: Path) -> None:
    err = _load_error('schema_version = 99\nmode = "express"\n')
    assert "newer" in err.problem
    assert "uv tool upgrade lepika" in err.fix


def test_a_newer_schema_wins_over_an_unknown_key(isolated_home: Path) -> None:
    """A newer LePika's file carries keys this one doesn't know; upgrading is the fix."""
    err = _load_error("some_future_key = 1\nschema_version = 99\n")
    assert "newer" in err.problem
    assert "some_future_key" not in err.problem


def test_validation_error_never_echoes_a_secret(isolated_home: Path) -> None:
    for key in ("engine_key", "hf_token"):
        err = _load_error(f"{key} = 12345\n")
        assert key in err.problem
        assert "12345" not in err.problem
        assert "12345" not in err.fix


def test_the_first_problem_in_file_order_is_reported(isolated_home: Path) -> None:
    err = _load_error('exposed = "no"\nmode = "sever"\n')
    assert "exposed" in err.problem
    assert "sever" not in err.problem


def test_a_config_saved_by_this_version_loads_without_complaint(isolated_home: Path) -> None:
    cfg = config.Config(model="x", engine_key="k", exposed=True)
    config.save(cfg)
    assert config.load() == cfg


def test_any_string_round_trips_through_save_and_load(isolated_home: Path) -> None:
    """Every control character must be escaped, or the saved file no longer parses."""
    cfg = config.Config(model="".join(chr(c) for c in range(0x80)) + "é✓")
    config.save(cfg)
    assert config.load() == cfg


def test_load_raises_friendly_error_on_corrupt_file(isolated_home: Path) -> None:
    config.config_path().write_text("this is not = valid = toml [[[\n")
    with pytest.raises(FriendlyError) as excinfo:
        config.load()
    assert "corrupted" in excinfo.value.problem
    assert "lepika" in excinfo.value.fix


def test_defaults_describe_a_managed_local_engine(isolated_home: Path) -> None:
    cfg = config.load()
    assert cfg.engine_managed is True
    assert cfg.engine_key == ""
    assert cfg.engine_url == config.DEFAULT_ENGINE_URL
    assert cfg.api_port == 11435
    assert cfg.exposed is False


def test_remote_engine_round_trips(isolated_home: Path) -> None:
    cfg = config.Config(
        engine_managed=False, engine_url="http://gpu-box:11435", engine_key="abc", exposed=True
    )
    config.save(cfg)
    assert config.load() == cfg


def test_hosted_engine_round_trips(isolated_home: Path) -> None:
    remote = config.Config(
        engine_managed=False, engine_url="http://gpu-box:11435", engine_key="abc", link_port=12000
    )
    cfg = config.with_hosted_engine(remote, "me@gpu-box")
    assert cfg == config.Config(
        engine_managed=False,
        engine_url="http://127.0.0.1:12000",
        engine_host="me@gpu-box",
        link_port=12000,
    )
    config.save(cfg)
    assert config.load() == cfg


def test_hosted_engine_url_follows_link_port(isolated_home: Path) -> None:
    config.config_path().write_text(
        'engine_host = "gpu-box"\nengine_managed = false\nlink_port = 12000\n'
        'engine_url = "http://127.0.0.1:11436"\n'
    )
    assert config.load().engine_url == "http://127.0.0.1:12000"


def test_link_port_alone_leaves_the_engine_url(isolated_home: Path) -> None:
    config.config_path().write_text("link_port = 12000\n")
    assert config.load().engine_url == config.DEFAULT_ENGINE_URL


@pytest.mark.parametrize("line", ["engine_managed = true", 'engine_key = "k"', 'mode = "server"'])
def test_a_hosted_config_that_contradicts_itself_is_refused(isolated_home: Path, line: str) -> None:
    managed = "" if line.startswith("engine_managed") else "engine_managed = false\n"
    err = _load_error(f'engine_host = "gpu-box"\n{managed}{line}\n')
    assert "`engine_host`" in err.problem
    assert f"`{line.split()[0]}" in err.problem
    assert err.fix == (
        f"Remove the `engine_host` line in {config.config_path()}, "
        "then run `lepika connect --local`."
    )


def test_a_hosted_config_must_say_the_engine_is_not_managed(isolated_home: Path) -> None:
    """Left out, `engine_managed` means true."""
    err = _load_error('engine_host = "gpu-box"\n')
    assert "`engine_managed" in err.problem


def test_a_hosted_config_with_a_key_never_echoes_it(isolated_home: Path) -> None:
    canary = "canary-5b1f"
    err = _load_error(f'engine_host = "gpu-box"\nengine_managed = false\nengine_key = "{canary}"\n')
    leaked = canary in err.problem + err.fix
    assert not leaked, "the engine key is in the error"


@pytest.mark.parametrize("host", ["-oProxyCommand=x", "a b", "gpu:11435", "http://x"])
def test_engine_host_must_be_an_ssh_name(isolated_home: Path, host: str) -> None:
    err = _load_error(f'engine_host = "{host}"\nengine_managed = false\n')
    assert "`engine_host`" in err.problem
    assert 'a machine name SSH accepts, like "gpu-box" or "user@gpu-box"' in err.problem
    assert err.fix == (
        f"Fix it in {config.config_path()}, or remove the line and then run "
        "`lepika connect --local`."
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_config_file_is_private(isolated_home: Path) -> None:
    """config.toml can hold an engine key; other users on the box must not read it."""
    config.save(config.Config(engine_key="abc"))
    assert stat.S_IMODE(os.stat(config.config_path()).st_mode) == 0o600

    # A config written by an older version is world-readable; saving must tighten it.
    os.chmod(config.config_path(), 0o644)
    config.save(config.Config(engine_key="abc"))
    assert stat.S_IMODE(os.stat(config.config_path()).st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_save_tightens_a_stale_world_readable_temp_file(isolated_home: Path) -> None:
    """O_TRUNC keeps an existing file's bits, so a tmp left behind by an older run
    would hand the engine key to every user on the box."""
    tmp = config.config_path().with_suffix(".toml.tmp")
    tmp.write_text("leftover")
    os.chmod(tmp, 0o644)
    config.save(config.Config(engine_key="abc"))
    assert stat.S_IMODE(os.stat(config.config_path()).st_mode) == 0o600


def test_hf_token_round_trips_and_defaults_empty(isolated_home: Path) -> None:
    assert config.load().hf_token == ""
    config.save(config.Config(hf_token="hf_abc"))
    assert config.load().hf_token == "hf_abc"


def test_context_length_defaults_and_round_trips(isolated_home: Path) -> None:
    """Ollama's own default is 4096, which a pasted document overruns in one turn."""
    assert config.Config().context_length == config.DEFAULT_CONTEXT_LENGTH == 16384
    config.save(config.Config(context_length=32768))
    assert config.load().context_length == 32768


def test_load_fills_context_length_for_a_config_written_before_it_existed(
    isolated_home: Path,
) -> None:
    config.config_path().write_text('schema_version = 1\nmodel = "qwen3:8b"\n')
    assert config.load().context_length == 16384


class _Refused(Exception):
    pass


def test_save_after_saves_only_once_the_action_has_returned(isolated_home: Path) -> None:
    config.save(config.Config(model="old:model"))
    new = config.Config(model="new:model")
    seen: list[str] = []
    assert config.save_after(new, lambda: seen.append(config.load().model) or "done") == "done"
    assert seen == ["old:model"]
    assert config.load() == new


def test_save_after_saves_nothing_when_the_action_raises(isolated_home: Path) -> None:
    config.save(config.Config(model="old:model"))

    def refuse() -> None:
        raise _Refused

    with pytest.raises(_Refused):
        config.save_after(config.Config(model="new:model"), refuse)
    assert config.load().model == "old:model"


def test_save_before_saves_first_and_keeps_it_when_the_action_raises(
    isolated_home: Path,
) -> None:
    config.save(config.Config(exposed=True))
    seen: list[bool] = []

    def refuse() -> None:
        seen.append(config.load().exposed)
        raise _Refused

    with pytest.raises(_Refused):
        config.save_before(config.Config(exposed=False), refuse)
    assert seen == [False]
    assert config.load().exposed is False
    assert config.save_before(config.Config(), lambda: 7) == 7


def test_save_keeps_the_cached_vllm_model_already_on_disk(isolated_home: Path) -> None:
    """Only `record_vllm_cached` changes it: a Config loaded before a start that recorded
    it must not write the old value back."""
    config.save(config.Config(mode="server", model="org/repo"))
    stale = config.load()
    config.record_vllm_cached("org/repo")
    config.save(dataclasses.replace(stale, exposed=True))
    saved = config.load()
    assert saved.exposed is True
    assert saved.vllm_cached_model == "org/repo"


def test_ollama_cloud_declined_round_trips_as_a_toml_array(isolated_home: Path) -> None:
    cfg = config.Config(ollama_cloud_declined=('/home/a "b"/.ollama/server.json', "C:\\x"))
    config.save(cfg)
    assert config.load() == cfg
    lines = config.config_path().read_text().splitlines()
    assert 'ollama_cloud_declined = ["/home/a \\"b\\"/.ollama/server.json", "C:\\\\x"]' in lines


def test_ollama_cloud_declined_defaults_empty(isolated_home: Path) -> None:
    config.save(config.Config())
    assert config.load().ollama_cloud_declined == ()


@pytest.mark.parametrize("value", ['"/x/server.json"', "[1]", "true"])
def test_ollama_cloud_declined_must_be_a_list_of_paths(isolated_home: Path, value: str) -> None:
    error = _load_error(f"ollama_cloud_declined = {value}\n")
    assert "`ollama_cloud_declined`" in error.problem
    assert "a list of text" in error.problem


def test_record_ollama_cloud_declined_adds_once(isolated_home: Path) -> None:
    config.save(config.Config(model="qwen3:8b"))
    config.record_ollama_cloud_declined("/a/server.json")
    config.record_ollama_cloud_declined("/a/server.json")
    saved = config.load()
    assert saved.ollama_cloud_declined == ("/a/server.json",)
    assert saved.model == "qwen3:8b"


def test_record_ollama_cloud_declined_never_creates_a_config(isolated_home: Path) -> None:
    config.record_ollama_cloud_declined("/a/server.json")
    assert not config.config_path().exists()


def test_save_keeps_the_declines_already_on_disk(isolated_home: Path) -> None:
    """A Config loaded before the user said no must not write the question back."""
    config.save(config.Config())
    stale = config.load()
    config.record_ollama_cloud_declined("/a/server.json")
    config.save(dataclasses.replace(stale, model="qwen3:8b"))
    saved = config.load()
    assert saved.model == "qwen3:8b"
    assert saved.ollama_cloud_declined == ("/a/server.json",)


def test_a_hosted_model_is_recorded_only_for_the_host_the_file_names(isolated_home: Path) -> None:
    config.record_hosted_model("gpu-box", "qwen3:14b")
    assert not config.config_path().exists()
    local = config.Config(model="local:1b")
    config.save(local)
    config.record_hosted_model("gpu-box", "qwen3:14b")
    assert config.load() == local
    config.save(config.with_hosted_engine(local, "gpu-box"))
    config.record_hosted_model("gpu-box", "qwen3:14b")
    assert config.load().model == "qwen3:14b"
