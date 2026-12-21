from __future__ import annotations

import hashlib
import io
import subprocess
import zipfile
from typing import Any

import fakes
import pytest
from fakes import Backends, FakeBackend, FakeSystem
from typer.testing import CliRunner

from lepika import cli, config, detect, health, models, ollama, openwebui, paths
from lepika.updates import UpdateStep

runner = CliRunner()
LINUX = detect.Machine("linux", "x86_64", "nvidia", 32.0)

# Every `lepika update` ends by fetching the curated list; tests about the engine and the
# UI are served the list LePika ships, so that step says "up to date" and nothing else.
SHIPPED_LIST = {
    models.CURATED_MODELS_URL: fakes.FakeResponse(models._bundled_models_text().encode())
}


def test_update_upgrades_engine_and_webui(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    installed: list[detect.Machine] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    info = detect.Machine(
        os="linux",
        arch="x86_64",
        gpu="nvidia",
        ram_gb=32.0,
    )
    # Unknown, so the installer runs: which release is latest is not this test's question.
    monkeypatch.setattr(ollama, "latest_linux_release", lambda arch, **k: None)
    monkeypatch.setattr(ollama, "upgrade_ollama", lambda i, **k: installed.append(i))
    monkeypatch.setattr(health, "api_up", lambda url, **k: False)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    monkeypatch.setattr(openwebui, "stop_openwebui", lambda os_name, **k: True)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)

    # Every command `update` runs is handed to the recorder.
    machine = FakeSystem(while_running=fake_run, urls=fakes.routes(SHIPPED_LIST))
    result = runner.invoke(cli.app, ["update"], obj=fakes.deps(sys=machine, machine=info))
    assert result.exit_code == 0
    # The install script must stream (it may prompt for sudo), so it goes through
    # ollama.upgrade_ollama — never through captured run_logged.
    assert installed == [info]
    assert not any("ollama.com/install.sh" in " ".join(c) for c in calls)
    # The pin travels with every `uv tool` call: an upgrade that resolved a
    # different interpreter would leave `uv tool run --python 3.11` with no
    # matching env to reuse, which is the ephemeral-build failure again.
    assert ["uv", "tool", "upgrade", "--python", openwebui.OPENWEBUI_PYTHON, "open-webui"] in calls


def test_update_restarts_openwebui_rather_than_probing_the_dying_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upgraded build only takes effect if the old server is actually replaced."""
    info = detect.Machine(
        os="linux",
        arch="x86_64",
        gpu="nvidia",
        ram_gb=32.0,
    )
    restarts: list[tuple[int, str]] = []
    monkeypatch.setattr(ollama, "latest_linux_release", lambda arch, **k: None)
    monkeypatch.setattr(ollama, "upgrade_ollama", lambda i, **k: None)
    monkeypatch.setattr(health, "api_up", lambda url, **k: False)
    monkeypatch.setattr(
        openwebui,
        "restart_openwebui",
        lambda cfg, os_name, **k: restarts.append((cfg.webui_port, os_name)),
    )
    monkeypatch.setattr(
        openwebui, "stop_openwebui", lambda *a, **k: pytest.fail("update must go through restart")
    )

    machine = FakeSystem(urls=fakes.routes(SHIPPED_LIST))
    result = runner.invoke(cli.app, ["update"], obj=fakes.deps(sys=machine, machine=info))
    assert result.exit_code == 0
    assert restarts == [(3000, "linux")]


_RELEASES = "https://github.com/ollama/ollama/releases"
_WIN_ZIP = "ollama-windows-amd64.zip"
WINDOWS = detect.Machine("windows", "amd64", "nvidia", 32.0)


def _windows_zip(version: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ollama.exe", f"MZ {version}")
    return buffer.getvalue()


@pytest.mark.parametrize(("installed", "downloads"), [("0.40.21", False), ("0.40.20", True)])
def test_windows_update_downloads_only_when_newer(
    monkeypatch: pytest.MonkeyPatch, installed: str, downloads: bool
) -> None:
    """LePika's own Windows build is a 1.7 GB download: only a newer release fetches it."""
    exe = paths.ollama_dir() / "ollama.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ old")
    tag = f"{_RELEASES}/download/v0.40.21"
    data = _windows_zip("0.40.21")
    listing = f"{hashlib.sha256(data).hexdigest()}  ./{_WIN_ZIP}\n".encode()
    machine = FakeSystem(
        platform="win32",
        architecture="AMD64",
        locations={f"{_RELEASES}/latest/download/{_WIN_ZIP}": f"{tag}/{_WIN_ZIP}"},
        urls=fakes.routes(
            {
                **SHIPPED_LIST,
                f"{tag}/sha256sum.txt": fakes.FakeResponse(listing),
                f"{tag}/{_WIN_ZIP}": fakes.FakeResponse(
                    data, headers={"Content-Length": str(len(data))}
                ),
            }
        ),
        stdout={
            f"{exe} --version": [f"ollama version is {installed}", "ollama version is 0.40.21"]
        },
    )
    monkeypatch.setattr(health, "api_up", lambda url, **k: False)
    monkeypatch.setattr(health, "webui_up", lambda port, **k: False)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: None)
    result = runner.invoke(cli.app, ["update"], obj=fakes.deps(sys=machine, machine=WINDOWS))
    assert result.exit_code == 0, result.output
    fetched = [r.full_url for r in machine.requested]
    assert (f"{tag}/{_WIN_ZIP}" in fetched) is downloads
    assert (exe.read_bytes() == b"MZ 0.40.21") is downloads
    assert not any(c[0] == "winget" for c in machine.ran + machine.called)
    if downloads:
        assert "Ollama: upgraded (0.40.20 → 0.40.21)" in result.output
    else:
        assert "Ollama: up to date (0.40.21)" in result.output


def test_update_prints_what_happened() -> None:
    steps = [
        UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0"),
        UpdateStep("OpenWebUI", "current", "0.6.5"),
        UpdateStep("Ollama", "stale", "running 0.33.2, installed 0.34.0 — restart Ollama"),
        UpdateStep("Container images", "current"),
        UpdateStep("Ollama service", "note", "could not put ollama.service back as it was"),
    ]
    deps = fakes.deps(
        sys=FakeSystem(urls=fakes.routes(SHIPPED_LIST)),
        machine=LINUX,
        backends=Backends(express=FakeBackend(on_update=lambda info, cfg, **k: steps)),
    )
    result = runner.invoke(cli.app, ["update"], obj=deps)
    assert result.exit_code == 0, result.output
    assert "✓ Ollama: upgraded (0.33.2 → 0.34.0)" in result.output
    assert "✓ OpenWebUI: up to date (0.6.5)" in result.output
    assert "! Ollama: running 0.33.2, installed 0.34.0 — restart Ollama" in result.output
    assert "✓ Container images: up to date\n" in result.output
    assert "! Ollama service: could not put ollama.service back as it was" in result.output
    assert "✓ Model list: up to date\n" in result.output
    assert "Everything is up to date" not in result.output


_LIST = 'schema = 1\n[[models]]\nname = "Fresh"\nref = "fresh:1b"\nmin_ram_gb = 4\n'


def test_update_refreshes_model_list() -> None:
    """`lepika update` is the one command that fetches the curated list, after the
    backend's own steps."""
    served = fakes.routes({models.CURATED_MODELS_URL: fakes.FakeResponse(_LIST.encode())})
    engine = [UpdateStep("Ollama", "current", "0.34.0")]
    deps = fakes.deps(
        sys=FakeSystem(urls=served),
        machine=LINUX,
        backends=Backends(express=FakeBackend(on_update=lambda info, cfg, **k: engine)),
    )
    result = runner.invoke(cli.app, ["update"], obj=deps)
    assert result.exit_code == 0, result.output
    assert result.output.index("✓ Ollama: up to date") < result.output.index(
        "✓ Model list: upgraded"
    )
    assert [m.ref for m in models.load_curated(sys=FakeSystem())] == ["fresh:1b"]
    again = runner.invoke(cli.app, ["update"], obj=deps)
    assert "✓ Model list: up to date" in again.output


def test_update_survives_an_unreachable_model_list() -> None:
    offline = fakes.routes({models.CURATED_MODELS_URL: OSError("no network")})
    deps = fakes.deps(
        sys=FakeSystem(urls=offline),
        machine=LINUX,
        backends=Backends(express=FakeBackend(on_update=lambda info, cfg, **k: [])),
    )
    result = runner.invoke(cli.app, ["update"], obj=deps)
    assert result.exit_code == 0, result.output
    assert "! Model list: " in result.output
    assert "Traceback" not in result.output


def test_update_survives_a_model_list_that_cant_be_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine and the UI are already upgraded by then: their lines must still show."""

    def read_only(path: Any, text: str) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(models, "write_private", read_only)
    served = fakes.routes({models.CURATED_MODELS_URL: fakes.FakeResponse(_LIST.encode())})
    engine = [UpdateStep("Ollama", "upgraded", "0.33.2 → 0.34.0")]
    deps = fakes.deps(
        sys=FakeSystem(urls=served),
        machine=LINUX,
        backends=Backends(express=FakeBackend(on_update=lambda info, cfg, **k: engine)),
    )
    result = runner.invoke(cli.app, ["update"], obj=deps)
    assert result.exit_code == 0, result.output
    assert "✓ Ollama: upgraded (0.33.2 → 0.34.0)" in result.output
    assert "! Model list: couldn't save it" in result.output


def test_down_gates_the_signal_on_the_configured_port(monkeypatch: pytest.MonkeyPatch) -> None:
    """`lepika down` must tell `stop_openwebui` which port proves the pid is ours."""
    info = detect.Machine(
        os="linux",
        arch="x86_64",
        gpu="nvidia",
        ram_gb=32.0,
    )
    seen: list[int | None] = []
    monkeypatch.setattr(
        openwebui,
        "stop_openwebui",
        lambda os_name, port=None, **k: bool(seen.append(port)),
    )
    result = runner.invoke(cli.app, ["down"], obj=fakes.deps(machine=info))
    assert result.exit_code == 0
    assert seen == [3000]


@pytest.mark.parametrize("host", ["", "gpu-box"])
def test_update_says_the_linked_machines_engine_is_not_updated(host: str) -> None:
    cfg = config.Config()
    if host:
        config.save(config.with_hosted_engine(cfg, host))
    deps = fakes.deps(
        sys=FakeSystem(urls=fakes.routes(SHIPPED_LIST)),
        machine=LINUX,
        backends=Backends(express=FakeBackend()),
    )
    result = runner.invoke(cli.app, ["update"], obj=deps)
    assert result.exit_code == 0, result.output
    line = (
        "This does not update the engine on gpu-box. To do that, log in with `ssh gpu-box`, "
        "then run `lepika update`."
    )
    assert (line in result.output) == bool(host)
