from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import urllib.error
from pathlib import Path

import fakes
import pytest
from fakes import BOX, FakeResponse, FakeSystem, FakeUI, SshSystem, routes
from typer.testing import CliRunner, Result

from lepika import cli, config, detect, health, link, ollama, openwebui, paths
from lepika.errors import FriendlyError

runner = CliRunner()

INFO = detect.Machine(
    os="linux",
    arch="x86_64",
    gpu="nvidia",
    ram_gb=32.0,
)


# An Ollama whose cloud calls are already off: `up` has nothing to offer it.
CLOUD_OFF = FakeResponse(b'{"cloud":{"disabled":true,"source":"env"}}')


def engine_running(url: str = config.DEFAULT_ENGINE_URL) -> FakeSystem:
    """Ollama installed, and an engine already answering at `url`."""
    return FakeSystem(
        which={"ollama": "/usr/local/bin/ollama"},
        urls=routes({f"{url}/api/version": FakeResponse(b"{}"), f"{url}/api/status": CLOUD_OFF}),
    )


class Counts(dict[str, int]):
    """What `up` and `down` reached, by name, and the `Deps` they reach it through."""

    def __init__(self, deps: cli.Deps) -> None:
        super().__init__(ensure_ollama=0, ensure_openwebui=0, browser=0, stop=0)
        self.deps = deps


@pytest.fixture()
def quiet_stack(monkeypatch: pytest.MonkeyPatch) -> Counts:
    counts = Counts(fakes.deps(sys=engine_running(), machine=INFO))
    monkeypatch.setattr(
        ollama,
        "ensure_ollama",
        lambda info, **k: counts.__setitem__("ensure_ollama", counts["ensure_ollama"] + 1),
    )
    monkeypatch.setattr(
        openwebui,
        "ensure_openwebui",
        lambda cfg, **k: counts.__setitem__("ensure_openwebui", counts["ensure_openwebui"] + 1),
    )
    monkeypatch.setattr(
        openwebui,
        "stop_openwebui",
        lambda os_name, **k: counts.__setitem__("stop", counts["stop"] + 1) or True,
    )
    monkeypatch.setattr(
        cli,
        "_open_browser",
        lambda url: counts.__setitem__("browser", counts["browser"] + 1),
    )
    return counts


def test_up_starts_stack_and_opens_browser(quiet_stack: Counts) -> None:
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert quiet_stack["ensure_ollama"] == 1
    assert quiet_stack["ensure_openwebui"] == 1
    assert quiet_stack["browser"] == 1
    assert "http://localhost:3000" in result.output


def test_up_hints_at_adding_a_model_when_none_is_configured(
    quiet_stack: Counts, isolated_home: Path
) -> None:
    """A running UI with no model is a dead end unless `up` says what to do next."""
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert "lepika model add" in result.output


def test_up_stays_quiet_when_a_model_is_already_set(
    quiet_stack: Counts, isolated_home: Path
) -> None:
    config.save(config.Config(model="qwen3:8b"))
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert "No model yet" not in result.output


def test_down_stops_webui(quiet_stack: Counts) -> None:
    result = runner.invoke(cli.app, ["down"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert quiet_stack["stop"] == 1
    assert "Stopped." in result.output


def test_down_says_so_when_nothing_was_running(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(openwebui, "stop_openwebui", lambda os_name, **k: False)
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(machine=INFO))
    assert result.exit_code == 0
    assert "Nothing was running." in result.output


def test_status_reports_services(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    config.save(config.Config(model="qwen3:8b"))
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps())
    assert result.exit_code == 0
    assert "qwen3:8b" in result.output


def test_status_probes_the_configured_engine_url(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """`engine_url` is a real setting, not decoration: status must honour it."""
    probed: list[str] = []
    monkeypatch.setattr(health, "api_up", lambda url, **k: bool(probed.append(url)))
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    config.save(config.Config(engine_url="http://gpu-box.local:11434"))
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps())
    assert result.exit_code == 0
    assert probed == ["http://gpu-box.local:11434"]


def test_status_shows_the_engine_url_and_says_when_it_is_remote(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """With a remote engine, "Engine: up" alone hides which machine answered."""
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    config.save(config.Config(engine_managed=False, engine_url="http://gpu-box:11435"))
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps())
    assert result.exit_code == 0
    assert "http://gpu-box:11435" in result.output
    assert "remote" in result.output


def test_status_probes_a_keyed_engine_with_its_key(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """A keyed engine rejects an unauthenticated probe, so status would call it down."""
    seen: list[str] = []
    monkeypatch.setattr(health, "api_up", lambda url, key="", **k: bool(seen.append(key)) or True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    config.save(
        config.Config(engine_managed=False, engine_url="http://gpu-box:11435", engine_key="k")
    )
    runner.invoke(cli.app, ["status"], obj=fakes.deps())
    assert seen == ["k"]


def status_json(machine: FakeSystem, info: detect.Machine = INFO) -> str:
    result = runner.invoke(cli.app, ["status", "--json"], obj=fakes.deps(sys=machine, machine=info))
    assert result.exit_code == 0, result.output
    return result.stdout


def test_status_json_is_the_line_the_reader_accepts(isolated_home: Path) -> None:
    config.save(config.Config(model="qwen3:8b"))
    out = status_json(engine_running())
    assert out.endswith("}\n")
    assert link.parse_status(out) == link.BoxStatus(
        lepika=importlib.metadata.version("lepika"),
        mode="express",
        configured=True,
        engine_kind="managed",
        engine_api="ollama",
        engine_port=11434,
        engine_installed=True,
        engine_up=True,
        model="qwen3:8b",
        gpu="nvidia",
    )


@pytest.mark.parametrize(
    "model", ["hf.co/" + "x" * 300, "[bold]a[/bold]", "two\nlines", "sep\u2028arator"]
)
def test_status_json_stays_one_line_whatever_the_model_is(isolated_home: Path, model: str) -> None:
    """Rich would wrap a long line and read brackets as markup."""
    config.save(config.Config(model=model))
    out = status_json(engine_running())
    assert len(out.splitlines()) == 1
    assert json.loads(out)["model"] == model


def test_status_json_on_an_unconfigured_machine(isolated_home: Path) -> None:
    refused = routes({f"{config.DEFAULT_ENGINE_URL}/api/version": urllib.error.URLError("refused")})
    status = link.parse_status(status_json(FakeSystem(urls=refused)))
    assert (status.configured, status.engine_installed, status.engine_up) == (False, False, False)
    assert status.model == ""
    installed = FakeSystem(which={"ollama": "/usr/local/bin/ollama"}, urls=refused)
    status = link.parse_status(status_json(installed))
    assert (status.configured, status.engine_installed, status.engine_up) == (False, True, False)


def test_status_json_starts_nothing(isolated_home: Path) -> None:
    machine = engine_running()
    status_json(machine)
    assert machine.ran == machine.called == machine.streamed == machine.spawned == []
    assert machine.signals == machine.browsed == []
    assert [r.full_url for r in machine.requested] == [f"{config.DEFAULT_ENGINE_URL}/api/version"]
    assert not (paths.logs_dir() / "lepika.log").exists()
    assert not config.config_path().exists()


@pytest.mark.parametrize("docker", [True, False])
def test_status_json_reports_vllm_as_openai_on_8000(isolated_home: Path, docker: bool) -> None:
    config.save(config.Config(mode="server", model="Qwen/Qwen3-8B"))
    machine = FakeSystem(
        which={"docker": "/usr/bin/docker"} if docker else {"ollama": "/usr/local/bin/ollama"},
        urls=routes({"http://127.0.0.1:8000/health": FakeResponse()}),
    )
    status = link.parse_status(status_json(machine))
    assert (status.mode, status.engine_api, status.engine_port) == ("server", "openai", 8000)
    assert status.engine_installed is docker
    assert status.engine_up


@pytest.mark.parametrize(
    ("url", "port", "up"),
    [
        ("http://gpu-box:11500", 11500, True),
        ("http://gpu-box", 11434, True),
        ("http://gpu-box:0", 11434, False),
        ("http://gpu-box:port", 11434, False),
        ("http://[::1", 11434, False),
    ],
)
def test_status_json_reports_the_port_of_the_engine_url(
    isolated_home: Path, url: str, port: int, up: bool
) -> None:
    config.save(config.Config(engine_managed=False, engine_url=url))
    answer = FakeResponse() if up else urllib.error.URLError("refused")
    out = status_json(FakeSystem(urls=routes({f"{url}/api/version": answer})))
    assert len(out.splitlines()) == 1
    status = link.parse_status(out)
    assert (status.engine_kind, status.engine_port, status.engine_up) == ("remote", port, up)


def test_status_shows_its_table_for_an_engine_url_that_cannot_be_parsed(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    config.save(config.Config(engine_managed=False, engine_url="http://[::1"))
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps())
    assert result.exit_code == 0, result.output
    assert "http://[::1" in result.output
    assert "down" in result.output


def test_status_json_leaves_the_gpu_out_when_the_machine_cannot_be_read(
    isolated_home: Path,
) -> None:
    def unreadable() -> detect.Machine:
        raise FriendlyError("Could not detect system memory.", "Re-run the command.")

    deps = dataclasses.replace(fakes.deps(sys=engine_running()), machine=unreadable)
    result = runner.invoke(cli.app, ["status", "--json"], obj=deps)
    assert result.exit_code == 0, result.output
    assert "gpu" not in json.loads(result.stdout)
    assert link.parse_status(result.stdout).engine_up


def test_status_json_never_prints_a_secret(isolated_home: Path) -> None:
    url = "http://gpu-box:11435"
    config.save(
        config.Config(
            engine_managed=False, engine_url=url, engine_key="canary-key", hf_token="canary-token"
        )
    )
    out = status_json(FakeSystem(urls=routes({f"{url}/api/version": FakeResponse()})))
    leaked = "canary" in out
    assert not leaked, "status --json printed a secret"


def test_up_points_the_engine_check_at_the_configured_url(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    urls: list[str | None] = []
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, url=None, **k: urls.append(url))
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    config.save(config.Config(engine_url="http://gpu-box.local:11434"))
    result = runner.invoke(
        cli.app,
        ["up"],
        obj=fakes.deps(sys=engine_running("http://gpu-box.local:11434"), machine=INFO),
    )
    assert result.exit_code == 0
    assert urls == ["http://gpu-box.local:11434"]


def test_logs_prints_tail(isolated_home: Path) -> None:
    (paths.logs_dir() / "lepika.log").write_text("line-one\nline-two\n")
    result = runner.invoke(cli.app, ["logs"], obj=fakes.deps())
    assert result.exit_code == 0
    assert "line-two" in result.output


def test_logs_says_so_when_there_is_nothing_to_show(isolated_home: Path) -> None:
    """Silence looks like a broken command; an empty log dir should say it's empty."""
    result = runner.invoke(cli.app, ["logs"], obj=fakes.deps())
    assert result.exit_code == 0
    assert "no logs yet" in result.output


def test_logs_rejects_a_nonpositive_line_count(isolated_home: Path) -> None:
    """`content[-0:]` is the whole file, so --lines 0 dumped everything."""
    (paths.logs_dir() / "lepika.log").write_text("line-one\nline-two\n")
    result = runner.invoke(cli.app, ["logs", "--lines", "0"], obj=fakes.deps())
    assert result.exit_code != 0
    assert "line-one" not in result.output


def test_status_shows_exposure_in_server_mode(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    deps = fakes.deps()
    config.save(config.Config(mode="server", exposed=True, api_port=12345))
    out = runner.invoke(cli.app, ["status"], obj=deps).output
    assert "Exposed" in out
    assert "12345" in out
    config.save(config.Config(mode="server", exposed=False))
    out = runner.invoke(cli.app, ["status"], obj=deps).output
    assert "Exposed" in out
    assert "11435" not in out


def test_status_has_no_exposure_row_in_express_mode(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """Exposure is a Server-mode feature; a row that can only ever say no is noise."""
    monkeypatch.setattr(health, "api_up", lambda url, **k: True)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: True)
    config.save(config.Config(mode="express"))
    assert "Exposed" not in runner.invoke(cli.app, ["status"], obj=fakes.deps()).output


def test_up_says_how_to_set_the_context_length_on_an_adopted_engine(
    quiet_stack: Counts, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ollama, "context_note", lambda info, cfg, **k: "set it in Settings")
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert "set it in Settings" in result.output


def test_up_stays_quiet_about_context_length_when_there_is_nothing_to_say(
    quiet_stack: Counts, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ollama, "context_note", lambda info, cfg, **k: None)
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0
    assert "context" not in result.output.lower()


def test_up_notes_the_context_length_of_the_engine_the_config_names(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    """The engine `lepika up` adopts is the one at `engine_url`; whether the note applies
    is asked there, not of the default port, and before the stack starts."""
    order: list[str] = []
    engine = FakeSystem(
        which={"ollama": "/usr/local/bin/ollama"},
        urls=routes(
            {
                "http://127.0.0.1:11500/api/version": FakeResponse(b"{}"),
                "http://127.0.0.1:11500/api/status": CLOUD_OFF,
                "http://127.0.0.1:11434/api/version": OSError("connection refused"),
            }
        ),
    )
    monkeypatch.setattr(
        ollama,
        "ensure_ollama",
        lambda info, **k: order.append(f"start after {[r.full_url for r in engine.requested]}"),
    )
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)
    config.save(config.Config(engine_url="http://127.0.0.1:11500"))
    # The machine `engine` describes: Linux on x86_64, no GPU, 16 GB.
    found = detect.Machine("linux", "x86_64", "none", 16.0)
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=engine, machine=found))
    assert result.exit_code == 0, result.output
    assert "Ollama was already running" in result.output
    # The cloud offer, after the start, asks the same engine.
    assert [r.full_url for r in engine.requested] == [
        "http://127.0.0.1:11500/api/version",
        "http://127.0.0.1:11500/api/status",
    ]
    assert len(order) == 1 and "11500" in order[0]


HOSTED = config.with_hosted_engine(config.Config(), "gpu-box")


@pytest.fixture()
def hosted_ui(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    """A config on `gpu-box`'s engine, and an OpenWebUI that starts silently."""
    config.save(HOSTED)
    monkeypatch.setattr(ollama, "ensure_ollama", lambda *a, **k: pytest.fail("not ours to run"))
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: False)
    monkeypatch.setattr(openwebui, "stop_openwebui", lambda os_name, **k: False)
    monkeypatch.setattr(cli, "_open_browser", lambda url: None)


def test_up_reopens_a_dead_link(hosted_ui: None) -> None:
    sys = SshSystem()
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert sys.opened() == ["gpu-box"]
    assert sys.open == {"gpu-box": True}


def test_a_healthy_hosted_up_runs_no_ssh(hosted_ui: None) -> None:
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert sys.ssh() == []


def test_up_after_a_box_reboot_starts_the_engine_again(hosted_ui: None) -> None:
    sys = SshSystem()
    sys.link_up("gpu-box")
    sys.reboot("gpu-box")
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert sys.opened() == ["gpu-box"]
    assert [cmd[-1] for cmd in sys.called] == [link.remote_cmd("up")]
    assert sys.open == {"gpu-box": True}


def test_up_after_a_reopen_saves_the_boxes_model(hosted_ui: None) -> None:
    config.save(dataclasses.replace(HOSTED, context_length=8192))
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model="qwen3:14b")})
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert config.load() == dataclasses.replace(HOSTED, model="qwen3:14b", context_length=8192)
    assert "No model" not in result.output


@pytest.mark.parametrize(
    ("no_terminal", "way"),
    [
        (False, "run `lepika model add`."),
        (True, "log in with `ssh gpu-box`, then run `lepika model add`."),
    ],
    ids=["terminal", "no-terminal"],
)
def test_a_hosted_up_with_no_model_says_how_to_add_one(
    hosted_ui: None, no_terminal: bool, way: str
) -> None:
    face = FakeUI(no_terminal=no_terminal)
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=SshSystem(), ui=face, machine=INFO))
    assert f"No model on gpu-box yet — {way}" in result.output


def test_an_up_that_cannot_use_the_box_closes_the_link(hosted_ui: None) -> None:
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, engine_kind="remote")})
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "gpu-box uses another machine's engine."
    assert sys.open == {}
    assert config.load() == HOSTED


def test_up_whose_link_dies_while_the_engine_starts_offers_the_way_back(hosted_ui: None) -> None:
    sys = SshSystem(
        boxes={"gpu-box": dataclasses.replace(BOX, engine_up=False)}, up_exits={"gpu-box": 255}
    )
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "Could not reach gpu-box over SSH: the connection closed"
    assert result.exception.fix == (
        "Turn it on and run `lepika up` again, check that `ssh gpu-box` works without a "
        "prompt, or run `lepika connect --local`."
    )
    assert sys.open == {}


def test_up_with_a_silent_box_says_where_to_look(hosted_ui: None) -> None:
    sys = SshSystem(silent={"gpu-box"})
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "gpu-box's engine did not answer within 30s."
    assert result.exception.fix == "Log in with `ssh gpu-box`, then run `lepika doctor`."


def test_down_closes_the_link_and_leaves_the_box_alone(hosted_ui: None) -> None:
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert "Stopped." in result.output
    assert sys.open == {}
    control = [link.control_argv("gpu-box", "check"), link.control_argv("gpu-box", "exit")]
    assert sys.ssh() and all(cmd in control for cmd in sys.ssh())


def test_down_with_no_link_and_no_ui_says_nothing_was_running(hosted_ui: None) -> None:
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=SshSystem(), machine=INFO))
    assert "Nothing was running." in result.output


def test_down_says_when_the_link_will_not_close_after_stopping_the_ui(
    hosted_ui: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    stops: list[str] = []
    monkeypatch.setattr(openwebui, "stop_openwebui", lambda os_name, **k: not stops.append(os_name))
    sys = SshSystem(stuck={"gpu-box"})
    sys.link_up("gpu-box")
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert "would not close" in result.exception.problem
    assert stops == ["linux"]


def test_status_names_the_box_behind_the_link(hosted_ui: None) -> None:
    sys = SshSystem()
    sys.link_up("gpu-box")
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps(sys=sys))
    assert result.exit_code == 0, result.output
    assert "gpu-box, through SSH (127.0.0.1:11436)" in result.output
    assert "remote" not in result.output
    assert sys.ssh() == []


def test_status_json_while_hosted_is_one_line_and_runs_no_ssh(hosted_ui: None) -> None:
    sys = SshSystem()
    sys.link_up("gpu-box")
    out = status_json(sys)
    assert len(out.splitlines()) == 1
    status = link.parse_status(out)
    assert (status.engine_kind, status.engine_port, status.engine_up) == ("hosted", 11436, True)
    assert sys.ssh() == []


def test_up_with_the_box_off_offers_the_way_back(hosted_ui: None) -> None:
    sys = SshSystem(unreachable={"gpu-box"})
    result = runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem.startswith("Could not reach gpu-box over SSH")
    assert result.exception.fix == (
        "Turn it on and run `lepika up` again, check that `ssh gpu-box` works without a "
        "prompt, or run `lepika connect --local`."
    )


@pytest.mark.parametrize("stuck", [(), ("gpu-box",)], ids=["closes", "will-not-close"])
def test_down_closes_the_link_even_when_the_ui_will_not_stop(
    hosted_ui: None, monkeypatch: pytest.MonkeyPatch, stuck: tuple[str, ...]
) -> None:
    def broken(os_name: str, **k: object) -> bool:
        raise FriendlyError("Command timed out after 20s: ps", "Try again.")

    monkeypatch.setattr(openwebui, "stop_openwebui", broken)
    sys = SshSystem(stuck=stuck)
    sys.link_up("gpu-box")
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(sys=sys, machine=INFO))
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "Command timed out after 20s: ps"
    assert link.control_argv("gpu-box", "exit") in sys.ssh()
    assert list(sys.open) == list(stuck)


NOT_INSTALLED = ("The engine isn't installed on this machine yet.", "Run `lepika` here once.")


def up_engine(sys: FakeSystem) -> Result:
    """`lepika up --engine` with no terminal, as another machine's LePika may run it."""
    return runner.invoke(
        cli.app,
        ["up", "--engine"],
        obj=fakes.deps(sys=sys, ui=FakeUI(no_terminal=True), machine=INFO),
    )


def refusal(result: Result) -> tuple[str, str]:
    assert isinstance(result.exception, FriendlyError), result.output
    return result.exception.problem, result.exception.fix


def assert_untouched(sys: FakeSystem) -> None:
    """No process of any kind, no request and no log line."""
    assert sys.ran == sys.called == sys.streamed == sys.spawned == []
    assert sys.signals == sys.browsed == sys.requested == []
    assert not (paths.logs_dir() / "lepika.log").exists()


@pytest.fixture()
def no_ui(monkeypatch: pytest.MonkeyPatch, isolated_home: Path) -> None:
    """A machine where reaching for the chat UI or a browser fails the test."""
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda *a, **k: pytest.fail("the UI"))
    monkeypatch.setattr(cli, "_open_browser", lambda url: pytest.fail("a browser"))


def test_up_engine_starts_the_engine_and_nothing_else(no_ui: None) -> None:
    config.save(config.Config(model="qwen3:8b"))
    sys = FakeSystem(
        which={"ollama": "/usr/local/bin/ollama"},
        urls=routes(
            {
                f"{config.DEFAULT_ENGINE_URL}/api/version": [
                    urllib.error.URLError("refused"),
                    FakeResponse(b"{}"),
                ]
            }
        ),
    )
    result = up_engine(sys)
    assert result.exit_code == 0, result.output
    assert result.output == "✓ Engine is up.\n"
    assert [cmd for cmd, *_ in sys.spawned] == [["ollama", "serve"]]
    assert sys.ran == sys.called == sys.streamed == sys.signals == []


def test_up_engine_leaves_an_engine_that_answers_alone(no_ui: None) -> None:
    config.save(config.Config())
    sys = engine_running()
    result = up_engine(sys)
    assert result.exit_code == 0, result.output
    assert result.output == "✓ Engine is up.\n"
    assert sys.ran == sys.called == sys.streamed == sys.spawned == sys.signals == []


def test_up_engine_never_installs_ollama(no_ui: None) -> None:
    config.save(config.Config())
    sys = FakeSystem(which={"brew": "/opt/homebrew/bin/brew", "docker": "/usr/bin/docker"})
    assert refusal(up_engine(sys)) == NOT_INSTALLED
    assert_untouched(sys)


def test_up_engine_on_an_unconfigured_machine(no_ui: None) -> None:
    sys = engine_running()
    assert refusal(up_engine(sys)) == (
        "LePika isn't set up on this machine yet.",
        "Run `lepika` here once.",
    )
    assert_untouched(sys)
    assert not config.config_path().exists()


@pytest.mark.parametrize(
    "elsewhere",
    [
        config.Config(engine_managed=False, engine_url="http://gpu-box:11435"),
        config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:11435"),
        HOSTED,
    ],
    ids=["remote", "remote-server", "hosted"],
)
def test_up_engine_with_a_remote_engine_is_refused(no_ui: None, elsewhere: config.Config) -> None:
    config.save(elsewhere)
    # Nothing is installed either: whose engine it is comes first.
    sys = SshSystem()
    assert refusal(up_engine(sys)) == (
        "This machine uses another machine's engine.",
        "Run `lepika connect --local` here first.",
    )
    assert_untouched(sys)


def test_up_engine_passes_on_the_refusal_of_an_address_it_cannot_start_on(no_ui: None) -> None:
    config.save(config.Config(engine_url="http://gpu-box:11434"))
    sys = FakeSystem(
        which={"ollama": "/usr/local/bin/ollama"},
        urls=routes({"http://gpu-box:11434/api/version": urllib.error.URLError("refused")}),
    )
    result = up_engine(sys)
    problem, _ = refusal(result)
    assert problem == (
        "engine_url (http://gpu-box:11434) must be a loopback address with a port "
        "for an engine LePika starts."
    )
    assert "Engine is up" not in result.output
    assert sys.spawned == []


def test_plain_up_is_unchanged(quiet_stack: Counts, isolated_home: Path) -> None:
    """Without the flag an unconfigured machine is no refusal, and the UI still opens."""
    result = runner.invoke(cli.app, ["up"], obj=quiet_stack.deps)
    assert result.exit_code == 0, result.output
    assert dict(quiet_stack) == {"ensure_ollama": 1, "ensure_openwebui": 1, "browser": 1, "stop": 0}
    assert "✓ Ready:" in result.output
    assert "Engine is up" not in result.output


@pytest.mark.parametrize("model", ["[/x]", "[link=http://evil]qwen3:8b[/link]"])
def test_status_shows_the_boxes_model_name_as_plain_text(hosted_ui: None, model: str) -> None:
    sys = SshSystem(boxes={"gpu-box": dataclasses.replace(BOX, model=model)})
    assert runner.invoke(cli.app, ["up"], obj=fakes.deps(sys=sys, machine=INFO)).exit_code == 0
    result = runner.invoke(cli.app, ["status"], obj=fakes.deps(sys=sys, machine=INFO))
    assert result.exit_code == 0, result.output
    assert model in result.output
