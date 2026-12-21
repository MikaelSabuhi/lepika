from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import FakeSystem, FakeUI
from typer.testing import CliRunner

from lepika import cli, config, detect, health, log, ollama, openwebui, paths
from lepika.errors import FriendlyError
from lepika.express import ExpressBackend
from lepika.server import ServerBackend

runner = CliRunner()
INFO = detect.Machine("linux", "x86_64", "nvidia", 32.0)


def test_connect_stores_url_key_and_marks_engine_remote(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435", "--key", "s3cret"],
        obj=fakes.deps(machine=INFO),
    )
    assert result.exit_code == 0
    cfg = config.load()
    assert cfg.engine_url == "http://gpu-box:11435"
    assert cfg.engine_key == "s3cret"
    assert cfg.engine_managed is False
    assert "s3cret" not in result.output


def test_connect_strips_a_trailing_slash(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    runner.invoke(cli.app, ["connect", "http://gpu-box:11435/"], obj=fakes.deps(machine=INFO))
    assert config.load().engine_url == "http://gpu-box:11435"


def test_connect_rejects_a_url_without_a_scheme(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`gpu-box:11435` reads like a host:port but urllib treats it as a scheme."""
    monkeypatch.setattr(health, "api_answer", lambda url, **k: pytest.fail("must not probe"))
    result = runner.invoke(cli.app, ["connect", "gpu-box:11435"], obj=fakes.deps())
    assert result.exit_code != 0
    assert config.load().engine_managed is True


def test_connect_refuses_an_engine_that_does_not_answer(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "down")
    result = runner.invoke(cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps())
    assert result.exit_code != 0
    assert config.load().engine_managed is True


def test_connect_probes_with_the_key(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    seen: list[str] = []
    monkeypatch.setattr(
        health, "api_answer", lambda url, key="", **k: bool(seen.append(key)) or "up"
    )
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435", "--key", "k"], obj=fakes.deps(machine=INFO)
    )
    assert seen == ["k"]


def test_connect_restarts_a_running_webui_at_the_new_engine(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A running OpenWebUI keeps the engine it started with: `lepika up` would be a no-op."""
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    restarts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        openwebui,
        "restart_openwebui",
        lambda cfg, os_name, **k: restarts.append((cfg.engine_url, os_name)),
    )
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(machine=INFO)
    )
    assert result.exit_code == 0
    assert restarts == [("http://gpu-box:11435", "linux")]
    assert "restarted" in result.output


def test_connect_only_says_up_when_no_webui_is_running(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    monkeypatch.setattr(
        openwebui, "restart_openwebui", lambda *a, **k: pytest.fail("nothing to restart")
    )
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(machine=INFO)
    )
    assert result.exit_code == 0
    assert "lepika up" in result.output


def test_connect_local_restarts_a_running_webui_too(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    restarts: list[str] = []
    monkeypatch.setattr(
        openwebui, "restart_openwebui", lambda cfg, os_name, **k: restarts.append(cfg.engine_url)
    )
    result = runner.invoke(cli.app, ["connect", "--local"], obj=fakes.deps(machine=INFO))
    assert result.exit_code == 0
    assert restarts == [config.DEFAULT_ENGINE_URL]
    assert "restarted" in result.output


def test_connect_local_is_logged(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    """Changing the engine is an action, and every action leaves one line."""
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    runner.invoke(cli.app, ["connect", "--local"], obj=fakes.deps(machine=INFO))
    written = (paths.logs_dir() / log.LOG_FILE).read_text()
    assert "engine.connect" in written
    assert config.DEFAULT_ENGINE_URL in written


def test_connect_local_restores_the_managed_engine(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(
        config.Config(engine_managed=False, engine_url="http://gpu-box:11435", engine_key="k")
    )
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    result = runner.invoke(cli.app, ["connect", "--local"], obj=fakes.deps(machine=INFO))
    assert result.exit_code == 0
    cfg = config.load()
    assert cfg.engine_managed is True
    assert cfg.engine_url == config.DEFAULT_ENGINE_URL
    assert cfg.engine_key == ""


def test_connect_local_leaves_a_hosted_engine_behind(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.with_hosted_engine(config.Config(), "gpu-box"))
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    result = runner.invoke(cli.app, ["connect", "--local"], obj=fakes.deps(machine=INFO))
    assert result.exit_code == 0
    cfg = config.load()
    assert cfg.engine_host == ""
    assert cfg.engine_managed is True
    assert cfg.engine_url == config.DEFAULT_ENGINE_URL


def test_connect_to_a_url_leaves_a_hosted_engine_behind(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.with_hosted_engine(config.Config(), "gpu-box"))
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435", "--key", "k"], obj=fakes.deps(machine=INFO)
    )
    assert result.exit_code == 0
    cfg = config.load()
    assert cfg.engine_host == ""
    assert cfg.engine_key == "k"
    assert cfg.engine_managed is False
    assert cfg.engine_url == "http://gpu-box:11435"


def test_connect_without_url_or_local_is_a_usage_error(isolated_home: Path) -> None:
    result = runner.invoke(cli.app, ["connect"], obj=fakes.deps())
    assert result.exit_code != 0


def test_start_stack_never_installs_a_remote_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    info = detect.Machine("linux", "x86_64", "nvidia", 32.0)
    cfg = config.Config(engine_managed=False, engine_url="http://gpu-box:11435", engine_key="k")
    monkeypatch.setattr(ollama, "ensure_ollama", lambda *a, **k: pytest.fail("must not install"))
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    probed: list[tuple[str, str]] = []
    monkeypatch.setattr(
        health, "api_up", lambda url, key="", **k: bool(probed.append((url, key))) or True
    )
    ExpressBackend(sys=FakeSystem(), ui=FakeUI()).start(info, cfg)
    assert probed == [("http://gpu-box:11435", "k")]


def test_start_stack_explains_an_unreachable_remote_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    info = detect.Machine("linux", "x86_64", "nvidia", 32.0)
    cfg = config.Config(engine_managed=False, engine_url="http://gpu-box:11435")
    monkeypatch.setattr(health, "api_up", lambda url, **k: False)
    with pytest.raises(FriendlyError) as exc:
        ExpressBackend(sys=FakeSystem(), ui=FakeUI()).start(info, cfg)
    assert "gpu-box" in exc.value.problem
    assert "lepika connect --local" in exc.value.fix


def test_connect_in_server_mode_reconciles_the_stack_instead_of_restarting_express(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`compose up -d` is the Server-mode reconciler; the Express restart has no stack to touch."""
    config.save(config.Config(mode="server"))
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    started: list[str] = []
    monkeypatch.setattr(
        ServerBackend, "start", lambda self, info, cfg, **k: started.append(cfg.engine_url) or ""
    )
    monkeypatch.setattr(
        openwebui,
        "restart_openwebui",
        lambda *a, **k: pytest.fail("express restart in server mode"),
    )
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=FakeSystem(), machine=INFO)
    )
    assert result.exit_code == 0, result.output
    assert started == ["http://gpu-box:11435"]


def test_exposed_keyed_remote_now_allowed(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The proxy in front of us drops our own key and sends the engine's, so a keyed
    remote works behind it like any other engine."""
    config.save(config.Config(mode="server", exposed=True))
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    started: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        ServerBackend,
        "start",
        lambda self, info, cfg, **k: started.append((cfg.engine_key, cfg.exposed)) or "",
    )
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435", "--key", "k-123"],
        obj=fakes.deps(sys=FakeSystem(), machine=INFO),
    )
    assert result.exit_code == 0, result.output
    assert started == [("k-123", True)]
    cfg = config.load()
    assert (cfg.engine_url, cfg.engine_key, cfg.exposed) == ("http://gpu-box:11435", "k-123", True)


def test_connect_without_a_key_is_fine_while_exposed(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", exposed=True))
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "")
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=FakeSystem(), machine=INFO)
    )
    assert result.exit_code == 0, result.output
    assert config.load().engine_url == "http://gpu-box:11435"


def test_connect_local_is_unaffected_by_exposure(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    config.save(config.Config(mode="server", exposed=True, engine_managed=False, engine_key="k"))
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "")
    result = runner.invoke(
        cli.app, ["connect", "--local"], obj=fakes.deps(sys=FakeSystem(), machine=INFO)
    )
    assert result.exit_code == 0, result.output
    assert config.load().engine_managed is True


def _logged(event: str) -> bool:
    written = paths.logs_dir() / log.LOG_FILE
    return written.exists() and event in written.read_text()


def _server_start(monkeypatch: pytest.MonkeyPatch, start: Any) -> cli.Deps:
    """Server mode, where `start` stands in for the `compose up` that switches the stack."""
    config.save(config.Config(mode="server"))
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    monkeypatch.setattr(ServerBackend, "start", start)
    return fakes.deps(sys=FakeSystem(), machine=INFO)


def _compose_fails(self: ServerBackend, info: detect.Machine, cfg: config.Config, **k: Any) -> str:
    raise FriendlyError("`docker compose up` failed.", "Run `lepika logs`.")


def test_connect_saves_the_engine_once_the_stack_has_switched_to_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    seen: list[tuple[str, str, bool]] = []

    def start(self: ServerBackend, info: detect.Machine, cfg: config.Config, **k: Any) -> str:
        seen.append((cfg.engine_url, config.load().engine_url, _logged("engine.connect")))
        return ""

    deps = _server_start(monkeypatch, start)
    result = runner.invoke(cli.app, ["connect", "http://gpu-box:11435"], obj=deps)
    assert result.exit_code == 0, result.output
    # The stack is switched to the new engine while the file still names the old one.
    assert seen == [("http://gpu-box:11435", config.DEFAULT_ENGINE_URL, False)]
    assert config.load().engine_url == "http://gpu-box:11435"
    assert _logged("engine.connect")


def test_a_failed_switch_leaves_the_config_and_the_log_without_the_new_engine(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A stack that never reached the new engine must not be described as using it."""
    deps = _server_start(monkeypatch, _compose_fails)
    result = runner.invoke(cli.app, ["connect", "http://gpu-box:11435"], obj=deps)
    assert isinstance(result.exception, FriendlyError)
    assert config.load() == config.Config(mode="server")
    assert not _logged("engine.connect")
    assert "Connected" not in result.output


def test_connect_local_is_saved_even_when_the_switch_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Going back is a withdrawal: the next `lepika up` must still use the local engine."""
    deps = _server_start(monkeypatch, _compose_fails)
    config.save(config.Config(mode="server", engine_managed=False, engine_url="http://box:1"))
    result = runner.invoke(cli.app, ["connect", "--local"], obj=deps)
    assert isinstance(result.exception, FriendlyError)
    assert config.load() == config.Config(mode="server")
    assert _logged("engine.connect")


CANARY = "CANARYengineKEY0123456789abcdef"


def _keyed_engine(monkeypatch: pytest.MonkeyPatch, wants: str) -> list[str]:
    """An engine that answers only with `wants` as its key and 401s anything else; the
    keys it was probed with, in order."""
    probed: list[str] = []

    def answer(url: str, key: str = "", **k: Any) -> str:
        probed.append(key)
        return "up" if key == wants else "refused"

    monkeypatch.setattr(health, "api_answer", answer)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    return probed


def _succeeded(result: Any) -> None:
    """Fail with the output, the key replaced, when the command did not succeed."""
    succeeded = result.exit_code == 0
    assert succeeded, result.output.replace(CANARY, "<key>")


def _leaked(result: Any) -> bool:
    exc = result.exception
    text = result.output
    if isinstance(exc, FriendlyError):
        text += f"{exc.problem} {exc.fix}"
    written = paths.logs_dir() / log.LOG_FILE
    if written.exists():
        text += written.read_text()
    return CANARY in text


def test_connect_asks_key_on_401(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    """The documented way: no key on the command line, asked for with echo off."""
    probed = _keyed_engine(monkeypatch, CANARY)
    face = FakeUI(secrets=[CANARY])
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(ui=face, machine=INFO)
    )
    _succeeded(result)
    assert face.secret_prompts == ["API key for http://gpu-box:11435"]
    retried = probed == ["", CANARY]
    assert retried, "the probe was not retried with the typed key"
    saved = config.load().engine_key == CANARY
    assert saved, "the typed key was not saved"
    if sys.platform != "win32":
        assert stat.S_IMODE(os.stat(config.config_path()).st_mode) == 0o600
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_connect_no_terminal_401_points_to_env_var(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _keyed_engine(monkeypatch, CANARY)
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435"],
        obj=fakes.deps(ui=FakeUI(no_terminal=True), machine=INFO),
    )
    assert isinstance(result.exception, FriendlyError)
    assert "http://gpu-box:11435" in result.exception.problem
    assert "LEPIKA_ENGINE_KEY" in result.exception.fix
    assert config.load().engine_managed is True


def test_connect_takes_the_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """For scripts: LEPIKA_ENGINE_KEY keeps the key out of argv and shell history."""
    probed = _keyed_engine(monkeypatch, CANARY)
    machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": CANARY})
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=machine, machine=INFO)
    )
    _succeeded(result)
    first_try = probed == [CANARY]
    assert first_try, "the environment's key was not the one probed"
    saved = config.load().engine_key == CANARY
    assert saved, "the environment's key was not saved"
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_a_rejected_key_from_the_environment_says_to_check_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _keyed_engine(monkeypatch, "the-right-key")
    machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": CANARY})
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=machine, machine=INFO)
    )
    assert isinstance(result.exception, FriendlyError)
    assert "rejected" in result.exception.problem
    assert "check lepika_engine_key" in result.exception.fix.lower()
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_an_unusable_key_from_the_environment_says_to_check_it(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _keyed_engine(monkeypatch, "the-right-key")
    machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": f"{CANARY} trailing"})
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=machine, machine=INFO)
    )
    assert isinstance(result.exception, FriendlyError)
    assert "check lepika_engine_key" in result.exception.fix.lower()
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_a_rejected_typed_key_does_not_blame_the_environment(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    probed = _keyed_engine(monkeypatch, "the-right-key")
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435"],
        obj=fakes.deps(ui=FakeUI(secrets=[CANARY]), machine=INFO),
    )
    assert probed == ["", CANARY]
    assert isinstance(result.exception, FriendlyError)
    assert "LEPIKA_ENGINE_KEY" not in result.exception.fix


def test_connect_key_option_wins_over_the_environment(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    probed = _keyed_engine(monkeypatch, "from-option")
    machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": "from-env"})
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435", "--key", "from-option"],
        obj=fakes.deps(sys=machine, machine=INFO),
    )
    assert result.exit_code == 0, result.output
    assert probed == ["from-option"]


def test_a_given_key_the_engine_refuses_is_not_asked_again(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A script's key that is wrong fails at once: there may be nobody to ask."""
    _keyed_engine(monkeypatch, "the-right-one")
    machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": CANARY})
    result = runner.invoke(
        cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps(sys=machine, machine=INFO)
    )
    assert isinstance(result.exception, FriendlyError)
    assert "rejected" in result.exception.problem
    assert config.load().engine_managed is True
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_a_typed_key_the_engine_refuses_fails_without_saving(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    _keyed_engine(monkeypatch, "the-right-one")
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435"],
        obj=fakes.deps(ui=FakeUI(secrets=[CANARY]), machine=INFO),
    )
    assert isinstance(result.exception, FriendlyError)
    assert "rejected" in result.exception.problem
    assert config.load().engine_managed is True
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_an_empty_answer_cancels_the_connect(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    probed = _keyed_engine(monkeypatch, CANARY)
    result = runner.invoke(
        cli.app,
        ["connect", "http://gpu-box:11435"],
        obj=fakes.deps(ui=FakeUI(secrets=[""]), machine=INFO),
    )
    assert isinstance(result.exception, FriendlyError)
    assert probed == [""]
    assert config.load().engine_managed is True


@pytest.mark.parametrize("bad", [" ", '"', "'", "`", "\\", "{", "}", "\n", "\x01", "\x7f", "é"])
@pytest.mark.parametrize("source", ["option", "environment", "typed"])
def test_connect_refuses_a_key_the_proxy_cannot_carry(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, bad: str, source: str
) -> None:
    """The key is substituted into a Caddyfile line and sent as a Bearer header: a
    space, quote, backslash or brace there breaks the line or reads as a placeholder."""
    key = f"{CANARY}{bad}x"
    probed = _keyed_engine(monkeypatch, key)
    args = ["connect", "http://gpu-box:11435"]
    machine = FakeSystem()
    face = FakeUI()
    if source == "option":
        args += ["--key", key]
    elif source == "environment":
        machine = FakeSystem(environ={"LEPIKA_ENGINE_KEY": key})
    else:
        face = FakeUI(secrets=[key])
    result = runner.invoke(cli.app, args, obj=fakes.deps(sys=machine, ui=face, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    sent = key in probed
    assert not sent, "an unsafe key was sent to the engine"
    assert config.load().engine_managed is True
    leaked = _leaked(result)
    assert not leaked, "canary leaked"


def test_the_no_answer_hint_does_not_suggest_a_key_on_the_command_line(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "down")
    result = runner.invoke(cli.app, ["connect", "http://gpu-box:11435"], obj=fakes.deps())
    assert isinstance(result.exception, FriendlyError)
    assert "--key" not in result.exception.fix
