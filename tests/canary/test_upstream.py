"""LePika's reading of real upstream output, against the real upstreams.

The unit suite fakes Ollama, the `hf` CLI and `ps`, so it only proves the code agrees
with its own assumptions. These tests call the same functions production does and
assert on LePika's classification, so a wording change upstream fails here instead of
in a user's terminal. Most need a running Ollama on 127.0.0.1:11434 and the network
(the install-script ones need only `sh`), and all are deselected from the default run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from lepika import engine, hf, models, ollama, system, ui
from lepika.errors import FriendlyError
from lepika.system import System

pytestmark = pytest.mark.canary

OLLAMA_URL = "http://127.0.0.1:11434"
# Safetensors only, a few megabytes, and maintained by Hugging Face for exactly this.
SAFETENSORS_REPO = "hf-internal-testing/tiny-random-gpt2"
GATED_REPO = "meta-llama/Llama-3.2-1B"


class _Environ(system.RealSystem):
    """The real machine, with an environment of the test's choosing."""

    def __init__(self, environ: Mapping[str, str]) -> None:
        self._environ = environ

    @property
    def environ(self) -> Mapping[str, str]:
        return self._environ


def _no_stored_token(tmp_path: Path) -> System:
    """The machine of a user who never logged in: no HF_TOKEN, and an `hf` home
    without the token file a developer's own `hf auth login` would have left."""
    env = {k: v for k, v in os.environ.items() if k != "HF_TOKEN"}
    env["HF_HOME"] = str(tmp_path / "hf-home")
    return _Environ(env)


def test_pull_of_the_smallest_curated_model_succeeds() -> None:
    curated = models.load_curated(fetch_remote=False, sys=system.REAL)
    smallest = min(curated, key=lambda m: m.min_ram_gb)
    engine.pull_model(OLLAMA_URL, models.parse_model_ref(smallest.ref), sys=system.REAL, ui=ui.REAL)
    installed = [name for name, _size in engine.list_models(OLLAMA_URL, sys=system.REAL)]
    assert any(engine.same_model(name, smallest.ref) for name in installed), installed


def test_a_repo_without_gguf_is_classified_not_gguf() -> None:
    ref = models.parse_model_ref(f"hf.co/{SAFETENSORS_REPO}")
    with pytest.raises(engine.NotGGUF):
        engine.pull_model(OLLAMA_URL, ref, sys=system.REAL, ui=ui.REAL)


def test_preflight_of_a_public_repo_lists_files(tmp_path: Path) -> None:
    found = hf.preflight(SAFETENSORS_REPO, sys=_no_stored_token(tmp_path))
    assert isinstance(found, hf.Preflight)
    assert len(found.files) >= 1


def test_preflight_of_a_missing_repo_is_not_found(tmp_path: Path) -> None:
    with pytest.raises(FriendlyError) as raised:
        hf.preflight("lepika-canary-no-such-org/no-such-repo-0000", sys=_no_stored_token(tmp_path))
    # Exactly RepoMissing (no token sent): a GatedRepo, HubUnreachable or the generic
    # listing failure would send the user to accept a licence or check their connection.
    assert type(raised.value) is hf.RepoMissing
    assert "is not on Hugging Face" in raised.value.problem


def test_preflight_of_a_gated_repo_is_gated(tmp_path: Path) -> None:
    with pytest.raises(hf.GatedRepo):
        hf.preflight(GATED_REPO, token="", sys=_no_stored_token(tmp_path))


def test_a_running_ollama_is_recognised_by_pid() -> None:
    found = subprocess.run(["pgrep", "-x", "ollama"], capture_output=True, text=True, check=False)
    pids = [int(pid) for pid in found.stdout.split()]
    assert pids, "no process named ollama is running"
    assert ollama._is_ollama_process(pids[0], "linux", sys=system.REAL) is True
    assert ollama._is_ollama_process(os.getpid(), "linux", sys=system.REAL) is False


def test_the_engine_reports_a_version_lepika_can_compare() -> None:
    parsed = engine._version_tuple(engine.version(OLLAMA_URL, sys=system.REAL))
    assert len(parsed) >= 3
    assert all(isinstance(part, int) for part in parsed)
    # `_version_tuple` pads with zeros, so a version string with no numbers in it
    # would still give three: all zeros is how that failure shows.
    assert parsed > (0, 0, 0)


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")
def test_install_script_fails_when_the_download_fails(tmp_path: Path) -> None:
    # A stub curl that fails like `curl -f` on an HTTP error; no host is contacted.
    stub = tmp_path / "curl"
    stub.write_text("#!/bin/sh\nexit 22\n")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(
        ["sh", "-c", ollama.OLLAMA_INSTALL_SCRIPT, "sh", ""],
        env=env,
        capture_output=True,
        check=False,
    )
    assert done.returncode != 0


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")
def test_install_script_pins_the_version_it_is_given(tmp_path: Path) -> None:
    # The stub's "script" reports what the installer would see; no host is contacted.
    stub = tmp_path / "curl"
    report = 'echo "pinned=$OLLAMA_VERSION channel=${OLLAMA_CHANNEL:-}"'
    stub.write_text(f"#!/bin/sh\necho '{report}'\n")
    stub.chmod(0o755)
    base = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}
    base.pop("OLLAMA_VERSION", None)

    def run(version: str, env: dict[str, str]) -> str:
        done = subprocess.run(
            ["sh", "-c", ollama.OLLAMA_INSTALL_SCRIPT, "sh", version],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return done.stdout

    assert "pinned=0.40.21" in run("0.40.21", base)
    # No argument: the caller's own environment still decides.
    env = {**base, "OLLAMA_VERSION": "0.39.0", "OLLAMA_CHANNEL": "preview"}
    assert "pinned=0.39.0 channel=preview" in run("", env)
