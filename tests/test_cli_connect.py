from __future__ import annotations

import dataclasses
import json
import os
import signal
import stat
import sys
from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import BOX, FakeSystem, FakeUI, SshSystem
from typer.testing import CliRunner

from lepika import cli, config, detect, health, link, log, ollama, openwebui, paths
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
    # `up` also when the UI is back: this machine may never have had an engine.
    line = "✓ Using the local engine again — OpenWebUI restarted. Run `lepika up`."
    assert line in result.output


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


@pytest.fixture()
def browsed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """OpenWebUI starts silently; the URLs the browser was opened at."""
    opened: list[str] = []
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: False)
    monkeypatch.setattr(openwebui, "restart_openwebui", lambda cfg, os_name, **k: None)
    monkeypatch.setattr(openwebui, "stop_openwebui", lambda os_name, **k: False)
    monkeypatch.setattr(cli, "_open_browser", opened.append)
    return opened


def _events() -> list[dict[str, Any]]:
    path = paths.logs_dir() / log.LOG_FILE
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _run(sys: FakeSystem, *args: str) -> Any:
    return runner.invoke(cli.app, list(args), obj=fakes.deps(sys=sys, machine=INFO))


def _refused(result: Any) -> FriendlyError:
    assert isinstance(result.exception, FriendlyError), result.output
    return result.exception


def _after(error: FriendlyError) -> list[str]:
    """The lines shown below the error's own two."""
    return list(getattr(error, "__notes__", []))


HOSTED = config.with_hosted_engine(config.Config(), "gpu-box")
STOPPED = dataclasses.replace(BOX, engine_up=False)


def test_connect_ssh_host_links_saves_and_opens_the_chat(browsed: list[str]) -> None:
    config.save(config.Config(engine_managed=False, engine_url="http://box:1", engine_key="k"))
    sys = SshSystem()
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert config.load() == HOSTED
    assert "✓ Linked to gpu-box through SSH. Nothing here listens on your network." in result.output
    assert browsed == ["http://localhost:3000"]
    assert sys.opened() == ["gpu-box"]
    [event] = [e for e in _events() if e["event"] == "engine.connect"]
    assert event["host"] == "gpu-box"


def test_connect_starts_a_stopped_engine_on_the_box(browsed: list[str]) -> None:
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(STOPPED, model="qwen3:14b")})
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert [cmd[-1] for cmd in sys.called] == [link.remote_cmd("up")]
    lines = result.output.splitlines()
    assert lines[:2] == [
        "Checking gpu-box over SSH… LePika 0.4.0 · Express · NVIDIA",
        "Starting the engine on gpu-box…",
    ]
    assert browsed == ["http://localhost:3000"]


def test_connect_mirrors_the_boxes_model(browsed: list[str]) -> None:
    config.save(config.Config(model="local:1b"))
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:14b")
    assert "No model" not in result.output


def test_connect_to_a_box_without_a_model_opens_its_picker(browsed: list[str]) -> None:
    config.save(config.Config(model="local:1b"))
    sys = SshSystem(picks={"gpu-box": "qwen3:14b"})
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert sys.called == [link.remote_argv("gpu-box", link.remote_cmd("model-add"), tty=True)]
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:14b")
    assert "No model" not in result.output
    assert browsed == ["http://localhost:3000"]


@pytest.mark.parametrize("code", [1, 130], ids=["failed", "cancelled"])
def test_a_picker_that_fails_does_not_undo_the_connect(browsed: list[str], code: int) -> None:
    sys = SshSystem(model_exits={"gpu-box": code})
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == code
    assert "✓ Linked to gpu-box" in result.output
    assert config.load() == HOSTED
    assert sys.open == {"gpu-box": True}


def test_reconnecting_asks_a_box_that_had_no_model_before_opening_its_picker(
    browsed: list[str],
) -> None:
    """One may have been added at its own keyboard since."""
    config.save(HOSTED)
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert sys.called == []
    assert config.load().model == "qwen3:14b"


def test_connect_to_a_box_with_no_model_and_no_terminal_says_how_to_add_one(
    browsed: list[str],
) -> None:
    config.save(config.Config(model="local:1b"))
    sys = SshSystem()
    result = runner.invoke(
        cli.app,
        ["connect", "gpu-box"],
        obj=fakes.deps(sys=sys, ui=FakeUI(no_terminal=True), machine=INFO),
    )
    assert result.exit_code == 0, result.output
    assert sys.called == []
    assert (
        "No model on gpu-box yet — log in with `ssh gpu-box`, then run `lepika model add`."
        in result.output
    )
    assert config.load().model == ""


def test_reconnecting_over_a_healthy_link_keeps_the_model(browsed: list[str]) -> None:
    """The box is not asked then, so there is nothing newer to save."""
    config.save(dataclasses.replace(HOSTED, model="qwen3:14b"))
    sys = SshSystem()
    sys.link_up("gpu-box")
    assert _run(sys, "connect", "gpu-box").exit_code == 0
    assert config.load().model == "qwen3:14b"


def test_a_new_connect_asks_the_box_even_over_a_leftover_link(browsed: list[str]) -> None:
    """Healthy, but the config names another engine: its refusals and model still count."""
    config.save(config.Config(model="local:1b"))
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert [cmd[-1] for cmd in sys.on_box()] == [link.remote_cmd("status")]
    assert sys.opened() == ["gpu-box"]
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:14b")


def test_a_box_that_cannot_serve_changes_nothing_here(browsed: list[str]) -> None:
    config.save(config.Config(model="local:1b"))
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, configured=False)})
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "LePika isn't set up on gpu-box yet."
    assert config.load() == config.Config(model="local:1b")
    assert sys.open == {}
    assert browsed == []


def test_connect_twice_opens_one_connection(browsed: list[str]) -> None:
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    assert _run(sys, "connect", "gpu-box").exit_code == 0
    before = len(sys.ssh())
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert sys.opened() == ["gpu-box"]
    assert len(sys.ssh()) == before, "a healthy link runs no ssh"


def test_connect_switches_a_running_webui_before_saving(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(
        openwebui,
        "restart_openwebui",
        lambda cfg, os_name, **k: seen.append((cfg.engine_url, config.load().engine_host)),
    )
    assert _run(SshSystem(webui=True), "connect", "gpu-box").exit_code == 0
    assert seen == [("http://127.0.0.1:11436", "")]


def test_connect_to_a_silent_box_saves_nothing_and_closes_the_link(browsed: list[str]) -> None:
    sys = SshSystem(silent={"gpu-box"})
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "gpu-box's engine did not answer within 30s."
    assert not config.config_path().exists()
    assert sys.open == {}
    assert browsed == []
    assert not _logged("engine.connect")


def test_a_ui_that_will_not_start_closes_the_new_link(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(cfg: config.Config, **k: Any) -> bool:
        raise FriendlyError("Port 3000 is in use by another application.", "Change webui_port.")

    monkeypatch.setattr(openwebui, "ensure_openwebui", broken)
    sys = SshSystem()
    assert "Port 3000" in _refused(_run(sys, "connect", "gpu-box")).problem
    assert config.load().engine_host == ""
    assert sys.open == {}


def test_reconnecting_to_the_box_in_use_keeps_its_link_when_the_ui_fails(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """That link is not new: the config names its box, before and after."""

    def broken(cfg: config.Config, **k: Any) -> bool:
        raise FriendlyError("OpenWebUI did not become ready.", "Run `lepika logs`.")

    monkeypatch.setattr(openwebui, "ensure_openwebui", broken)
    config.save(HOSTED)
    sys = SshSystem()
    sys.link_up("gpu-box")
    _refused(_run(sys, "connect", "gpu-box"))
    assert list(sys.open) == ["gpu-box"]


def test_a_link_that_will_not_close_does_not_hide_the_real_error(browsed: list[str]) -> None:
    sys = SshSystem(silent={"gpu-box"}, stuck={"gpu-box"})
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "gpu-box's engine did not answer within 30s."
    [event] = [e for e in _events() if e["event"] == "link.close_failed"]
    assert (event["level"], event["host"]) == ("warning", "gpu-box")


def test_connect_to_another_box_closes_the_first(browsed: list[str]) -> None:
    config.save(HOSTED)
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "me@tower")
    assert result.exit_code == 0, result.output
    assert list(sys.open) == ["me@tower"]
    assert config.load().engine_host == "me@tower"


def test_a_failed_switch_leaves_the_config_on_the_first_box(browsed: list[str]) -> None:
    config.save(HOSTED)
    sys = SshSystem(silent={"tower"})
    sys.link_up("gpu-box")
    error = _refused(_run(sys, "connect", "tower"))
    assert "tower's engine" in error.problem
    assert _after(error) == ["`lepika up` goes back to gpu-box."]
    assert config.load() == HOSTED
    assert sys.open == {}


def test_a_first_box_that_will_not_let_go_stops_the_switch(browsed: list[str]) -> None:
    config.save(HOSTED)
    sys = SshSystem(stuck={"gpu-box"})
    sys.link_up("gpu-box")
    error = _refused(_run(sys, "connect", "tower"))
    assert "gpu-box would not close" in error.problem
    assert _after(error) == []
    assert sys.opened() == []
    assert config.load() == HOSTED


@pytest.mark.parametrize("args", [["--local"], ["http://box:11435"]], ids=["local", "url"])
def test_connect_local_and_connect_url_close_the_link_and_clear_the_host(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    config.save(HOSTED)
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = _run(sys, "connect", *args)
    assert result.exit_code == 0, result.output
    assert config.load().engine_host == ""
    assert sys.open == {}


@pytest.mark.parametrize("args", [["--local"], ["http://box:11435"]], ids=["local", "url"])
def test_a_link_that_will_not_close_is_said_after_the_switch(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    config.save(HOSTED)
    sys = SshSystem(stuck={"gpu-box"})
    sys.link_up("gpu-box")
    result = _run(sys, "connect", *args)
    assert "would not close" in _refused(result).problem
    assert "✓" in result.output
    assert config.load().engine_host == ""


def test_connect_local_closes_the_link_even_when_the_ui_restart_fails(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(cfg: config.Config, os_name: str, **k: Any) -> None:
        raise FriendlyError("OpenWebUI is still answering.", "Stop it.")

    monkeypatch.setattr(openwebui, "restart_openwebui", broken)
    config.save(HOSTED)
    sys = SshSystem(webui=True)
    sys.link_up("gpu-box")
    assert _refused(_run(sys, "connect", "--local")).problem == "OpenWebUI is still answering."
    assert config.load().engine_host == ""
    assert sys.open == {}


def test_a_failed_switch_to_a_url_keeps_the_link(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "down")
    config.save(HOSTED)
    sys = SshSystem()
    sys.link_up("gpu-box")
    _refused(_run(sys, "connect", "http://box:11435"))
    assert config.load() == HOSTED
    assert list(sys.open) == ["gpu-box"]


@pytest.mark.parametrize("target", ["gpu-box:11435", "-oProxyCommand=x", "a b"])
def test_gpu_box_colon_port_gets_both_hints(browsed: list[str], target: str) -> None:
    sys = SshSystem()
    error = _refused(_run(sys, "connect", "--", target))
    assert error.problem == "That is neither an engine URL nor a machine name SSH accepts."
    assert error.fix == (
        "Give a URL like `lepika connect http://gpu-box:11435`, or an SSH name like "
        "`lepika connect gpu-box`."
    )
    assert sys.ssh() == []


def test_server_mode_client_is_refused(browsed: list[str]) -> None:
    config.save(config.Config(mode="server"))
    sys = SshSystem()
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "The SSH link needs Express mode here."
    assert error.fix == (
        "Run `lepika --mode express`, or use `lepika expose` there and "
        "`lepika connect http://…` here."
    )
    assert sys.ssh() == []
    assert config.load() == config.Config(mode="server")


def test_windows_client_is_refused(browsed: list[str]) -> None:
    sys = SshSystem(platform="win32")
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "The SSH link isn't available on Windows yet."
    assert error.fix == ("Use `lepika expose` on that machine and `lepika connect http://…` here.")
    assert sys.ssh() == []
    assert not config.config_path().exists()


def test_no_config_secret_reaches_an_ssh_argv(browsed: list[str]) -> None:
    canary = "hf_" + "c" * 30
    config.save(config.Config(hf_token=canary))
    sys = SshSystem(environ={"HF_TOKEN": canary, "LEPIKA_ENGINE_KEY": canary})
    for args in (
        ["connect", "gpu-box"],
        ["down"],
        ["up"],
        ["model", "add", "qwen3:8b"],
        ["model", "list"],
        ["model", "rm", "qwen3:8b"],
        ["connect", "--local"],
    ):
        ran_ok = _run(sys, *args).exit_code == 0
        assert ran_ok, f"`{' '.join(args)}` failed"
    assert sys.opened() == ["gpu-box", "gpu-box"]
    assert [" model " in cmd[-1] for cmd in sys.called].count(True) >= 3
    leaked = any(canary in word for cmd in sys.ssh() for word in cmd)
    assert not leaked, "canary leaked"
    leaked = any(canary in value for _, env, _ in sys.spawned for value in env.values())
    assert not leaked, "canary leaked into an environment"


def test_only_the_three_commands_ever_reach_the_box(browsed: list[str]) -> None:
    """Every other `ssh` opens the link or is a control command for LePika's own socket."""
    sys = SshSystem(boxes={"gpu-box": STOPPED}, picks={"gpu-box": "qwen3:14b"})
    for args in (
        ["connect", "gpu-box"],
        ["down"],
        ["up"],
        ["status"],
        [],
        ["model", "add", "qwen3:8b", "--quant", "int4"],
        ["model", "list"],
        ["model", "rm", "qwen3:8b"],
        ["connect", "--local"],
    ):
        result = _run(sys, *args)
        assert result.exit_code == 0, result.output
    status = link.remote_argv("gpu-box", link.remote_cmd("status"), tty=False)
    typed = [
        link.remote_cmd("up"),
        link.remote_cmd("model-add"),  # by `connect`, as the box had no model
        link.remote_cmd("model-add"),  # by bare `lepika`
        link.remote_cmd("model-add", ref="qwen3:8b", quant="int4"),
        link.remote_cmd("model-list"),
        link.remote_cmd("model-rm", ref="qwen3:8b"),
    ]
    assert sys.called == [link.remote_argv("gpu-box", command, tty=True) for command in typed]
    assert [cmd for cmd in sys.on_box() if cmd != status] == sys.called
    control = [cmd for cmd in sys.ssh() if "-O" in cmd]
    assert control
    assert all(cmd[-2:] == ["--", link.UNDIALABLE] for cmd in control)
    assert all(cmd == link.open_argv("gpu-box") for cmd in sys.ssh() if "-M" in cmd)


def test_a_key_with_an_ssh_host_is_refused_before_anything_is_touched(browsed: list[str]) -> None:
    config.save(HOSTED)
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "tower", "--key", CANARY)
    leaked = _leaked(result)
    assert not leaked, "canary leaked"
    error = _refused(result)
    assert error.problem == "`--key` is for an engine reached by URL; an SSH host needs none."
    assert error.fix == "Run `lepika connect tower` without `--key`."
    assert sys.ssh() == []
    assert list(sys.open) == ["gpu-box"]
    assert config.load() == HOSTED


def test_an_engine_key_in_the_environment_does_not_stop_an_ssh_host(browsed: list[str]) -> None:
    sys = SshSystem(environ={"LEPIKA_ENGINE_KEY": CANARY})
    result = _run(sys, "connect", "gpu-box")
    _succeeded(result)
    unsaved = config.load() == HOSTED
    assert unsaved, "the config is not the plain hosted one"


class _SlowUI(SshSystem):
    """OpenWebUI is installed and gets spawned, but never answers; `interrupted` presses
    Ctrl+C during the wait. `open_at_stop`: the links open as the UI was signalled."""

    def __init__(self, *, interrupted: bool = False, **kwargs: Any) -> None:
        served = "uv tool run open-webui serve --port 3000"
        super().__init__(
            stdout={"uv tool list": "open-webui v0.13.3", "ps -o args=": served}, **kwargs
        )
        self.interrupted = interrupted
        self.open_at_stop: list[list[str]] = []

    def ui_spawned(self) -> bool:
        return any("open-webui" in cmd for cmd, _, _ in self.spawned)

    def sleep(self, seconds: float) -> None:
        if self.interrupted and self.ui_spawned():
            self.interrupted = False
            raise KeyboardInterrupt
        super().sleep(seconds)

    def signal(self, pid: int, sig: int) -> None:
        super().signal(pid, sig)
        if sig == signal.SIGTERM:
            self.open_at_stop.append(list(self.open))


def test_a_ui_that_never_answers_is_stopped_before_its_link_closes(isolated_home: Path) -> None:
    """Left running it would come up later, pointed at a closed tunnel, and every
    `lepika up` would find it healthy and leave it alone."""
    sys = _SlowUI()
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "OpenWebUI did not become ready within 180s."
    assert _after(error) == [], "no chat was running before"
    assert sys.ui_spawned()
    assert sys.open_at_stop == [["gpu-box"]]
    assert sys.open == {}
    assert not config.config_path().exists()


def test_ctrl_c_while_the_ui_starts_stops_it_and_closes_the_link(isolated_home: Path) -> None:
    sys = _SlowUI(interrupted=True)
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code != 0
    assert not sys.interrupted, "the interrupt never happened"
    assert sys.open_at_stop == [["gpu-box"]]
    assert sys.open == {}
    assert not config.config_path().exists()


def test_a_ui_that_will_not_stop_does_not_hide_why_the_connect_failed(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(cfg: config.Config, **k: Any) -> bool:
        raise FriendlyError("OpenWebUI did not become ready.", "Run `lepika logs`.")

    def stuck(os_name: str, **k: Any) -> bool:
        raise FriendlyError("Command timed out after 20s: ps", "Try again.")

    monkeypatch.setattr(openwebui, "ensure_openwebui", broken)
    monkeypatch.setattr(openwebui, "stop_openwebui", stuck)
    sys = SshSystem()
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem == "OpenWebUI did not become ready."
    assert sys.open == {}
    [event] = [e for e in _events() if e["event"] == "webui.stop_failed"]
    assert event["level"] == "warning"


def test_a_box_out_of_reach_leaves_the_running_ui_alone(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        openwebui, "stop_openwebui", lambda *a, **k: pytest.fail("the UI was not switched")
    )
    sys = SshSystem(webui=True, unreachable={"gpu-box"})
    error = _refused(_run(sys, "connect", "gpu-box"))
    assert error.problem.startswith("Could not reach gpu-box over SSH")
    assert error.fix == "Check `ssh gpu-box` works without a password prompt, then run this again."


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (
            {"mode": "server", "engine_api": "openai", "model": "org/repo"},
            "gpu-box serves org/repo on vLLM, which the link can't carry yet.",
        ),
        ({"engine_kind": "remote"}, "gpu-box uses another machine's engine."),
    ],
    ids=["vllm", "remote"],
)
def test_reconnecting_to_a_box_that_can_no_longer_serve_is_refused(
    browsed: list[str], change: dict[str, Any], problem: str
) -> None:
    config.save(HOSTED)
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, **change)})
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "gpu-box")
    assert _refused(result).problem == problem
    assert "Linked" not in result.output
    assert config.load() == HOSTED
    assert list(sys.open) == ["gpu-box"]


def test_a_declined_picker_says_to_run_it_from_here(browsed: list[str]) -> None:
    result = _run(SshSystem(), "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert "No model on gpu-box yet — run `lepika model add`." in result.output
    assert browsed == ["http://localhost:3000"]


def test_a_refusal_shows_the_boxes_model_name_as_plain_text(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    box = dataclasses.replace(BOX, mode="server", engine_api="openai", model="[/x][red]org/repo")
    deps = fakes.deps(sys=SshSystem(boxes={"gpu-box": box}), machine=INFO)
    monkeypatch.setattr(cli.Deps, "real", lambda: deps)
    monkeypatch.setattr(sys, "argv", ["lepika", "connect", "gpu-box"])
    with pytest.raises(SystemExit) as end:
        cli.run()
    assert end.value.code == 1
    assert "gpu-box serves [/x][red]org/repo on vLLM" in capsys.readouterr().err


def test_a_link_left_by_an_edited_config_is_closed_by_connect_local(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """`mode = "server"` beside `engine_host`: the error says to remove that line, then
    run `connect --local`, by which time no config names the box."""
    monkeypatch.setattr(ServerBackend, "start", lambda self, info, cfg, **k: "")
    config.save(config.Config(mode="server"))
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = _run(sys, "connect", "--local")
    assert result.exit_code == 0, result.output
    assert sys.open == {}


@pytest.mark.parametrize("saved", [None, config.Config()], ids=["deleted", "never-saved"])
def test_down_closes_a_link_no_config_names(
    browsed: list[str], saved: config.Config | None
) -> None:
    if saved is not None:
        config.save(saved)
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = _run(sys, "down")
    assert "Stopped." in result.output
    assert "Nothing was running" not in result.output
    assert sys.open == {}
    assert "Nothing was running" in _run(sys, "down").output


def test_connect_after_a_deleted_config_is_not_stopped_by_an_old_link(browsed: list[str]) -> None:
    sys = SshSystem()
    sys.link_up("tower")
    result = _run(sys, "connect", "gpu-box")
    assert result.exit_code == 0, result.output
    assert list(sys.open) == ["gpu-box"]


@pytest.mark.parametrize(
    "args", [["down"], ["connect", "--local"], ["connect", "http://box:11435"]], ids=" ".join
)
def test_a_stray_that_will_not_close_does_not_change_the_result(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    monkeypatch.setattr(health, "api_answer", lambda url, **k: "up")
    sys = SshSystem(stuck={"tower"})
    sys.link_up("tower")
    sys.link_up("attic")
    result = _run(sys, *args)
    assert result.exit_code == 0, result.output
    assert list(sys.open) == ["tower"]
    assert [e["level"] for e in _events() if e["event"] == "link.close_failed"] == ["warning"]


def test_down_closes_strays_even_when_the_ui_will_not_stop(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def stuck(os_name: str, **k: Any) -> bool:
        raise FriendlyError("Command timed out after 20s: ps", "Try again.")

    monkeypatch.setattr(openwebui, "stop_openwebui", stuck)
    sys = SshSystem()
    sys.link_up("tower")
    assert "timed out" in _refused(_run(sys, "down")).problem
    assert sys.open == {}


class _RunningUI(SshSystem):
    """OpenWebUI is LePika's own: a signal stops it, a start brings it up."""

    def __init__(self, **kwargs: Any) -> None:
        served = "uv tool run open-webui serve --port 3000"
        listed = {"uv tool list": "open-webui v0.13.3", "ps -o args=": served}
        super().__init__(stdout=listed, **kwargs)

    def ui_starts(self) -> list[str]:
        """The engine URL of every OpenWebUI started, in order."""
        return [env["OLLAMA_BASE_URL"] for cmd, env, _ in self.spawned if "open-webui" in cmd]

    def spawn(self, cmd: Any, **kwargs: Any) -> int:
        self.webui = self.webui or "open-webui" in cmd
        return super().spawn(cmd, **kwargs)

    def signal(self, pid: int, sig: int) -> None:
        super().signal(pid, sig)
        if sig == signal.SIGTERM:
            self.webui = False


def test_up_after_a_link_port_edit_moves_the_ui_once(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    sys = _RunningUI(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    assert _run(sys, "connect", "gpu-box").exit_code == 0
    assert _run(sys, "up").exit_code == 0
    assert sys.ui_starts() == ["http://127.0.0.1:11436"]
    config.save(dataclasses.replace(config.load(), link_port=12000))
    sys.port = 12000
    result = _run(sys, "up")
    assert result.exit_code == 0, result.output
    assert "Restarted OpenWebUI to use the configured engine." in result.output
    assert _run(sys, "up").exit_code == 0
    assert sys.ui_starts() == ["http://127.0.0.1:11436", "http://127.0.0.1:12000"]


_CHAT_STOPPED = "The chat is stopped; `lepika up` starts it again with the engine you had."


def _ui_that_never_comes_back(monkeypatch: pytest.MonkeyPatch, sys: SshSystem) -> None:
    def broken(cfg: config.Config, os_name: str, **k: Any) -> None:
        sys.webui = False
        raise FriendlyError("OpenWebUI did not become ready.", "Run `lepika logs`.")

    monkeypatch.setattr(openwebui, "restart_openwebui", broken)


@pytest.mark.parametrize(
    ("before", "said"),
    [
        pytest.param(config.Config(), [_CHAT_STOPPED], id="local"),
        pytest.param(HOSTED, ["`lepika up` goes back to gpu-box.", _CHAT_STOPPED], id="hosted"),
    ],
)
def test_a_failed_switch_that_stopped_the_chat_says_so(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, before: config.Config, said: list[str]
) -> None:
    config.save(before)
    sys = SshSystem(webui=True)
    if before.engine_host:
        sys.link_up(before.engine_host)
    _ui_that_never_comes_back(monkeypatch, sys)
    error = _refused(_run(sys, "connect", "tower"))
    assert error.problem == "OpenWebUI did not become ready."
    assert _after(error) == said


def test_a_failed_connect_that_closed_a_leftover_link_says_the_way_back(
    browsed: list[str],
) -> None:
    config.save(config.Config())
    sys = SshSystem(unreachable={"tower"})
    sys.link_up("gpu-box")
    error = _refused(_run(sys, "connect", "tower"))
    assert _after(error) == ["`lepika up` goes back to the engine you had."]


def test_a_failed_connect_that_closed_nothing_adds_nothing(browsed: list[str]) -> None:
    sys = SshSystem(unreachable={"tower"})
    assert _after(_refused(_run(sys, "connect", "tower"))) == []


def test_the_way_back_is_the_last_line_shown(
    browsed: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config.save(HOSTED)
    machine = SshSystem(unreachable={"gpu-bx"})
    machine.link_up("gpu-box")
    deps = fakes.deps(sys=machine, machine=INFO)
    monkeypatch.setattr(cli.Deps, "real", lambda: deps)
    monkeypatch.setattr(sys, "argv", ["lepika", "connect", "gpu-bx"])
    with pytest.raises(SystemExit):
        cli.run()
    shown = capsys.readouterr().err.splitlines()
    assert shown[0].startswith("✗ Could not reach gpu-bx")
    assert shown[-1] == "→ `lepika up` goes back to gpu-box."


def test_ctrl_c_during_a_switch_says_the_way_back_too(
    browsed: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    config.save(HOSTED)
    status = link.remote_argv("tower", link.remote_cmd("status"), tty=False)
    sys = SshSystem(raises={" ".join(status): KeyboardInterrupt()})
    sys.link_up("gpu-box")
    with pytest.raises(KeyboardInterrupt):
        cli._connect_host("tower", config.load(), fakes.deps(sys=sys, machine=INFO))
    assert "`lepika up` goes back to gpu-box." in capsys.readouterr().err


def test_a_picker_that_fails_after_the_switch_names_no_way_back(browsed: list[str]) -> None:
    config.save(HOSTED)
    sys = SshSystem(boxes={"tower": BOX}, model_exits={"tower": 127})
    sys.link_up("gpu-box")
    error = _refused(_run(sys, "connect", "tower"))
    assert _after(error) == []
    assert config.load().engine_host == "tower"
