from __future__ import annotations

import ast
import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from lepika import hf, privacy, proc, system
from lepika.system import REAL

SRC = Path(privacy.__file__).parent


@pytest.mark.parametrize(
    ("cmd", "component"),
    [
        (["ollama", "serve"], "ollama"),
        (["C:\\x\\ollama.exe", "serve"], "ollama"),
        ([*hf.HF_CMD, "download"], "hf"),
        (
            [
                "uv",
                "tool",
                "run",
                "--python",
                "3.11",
                "--from",
                "open-webui",
                "open-webui",
                "serve",
            ],
            "openwebui",
        ),
        (["uv", "tool", "upgrade", "--python", "3.11", "open-webui"], "uv"),
        (["sudo", "systemctl", "stop", "x"], "default"),
        (["brew", "install", "ollama"], "brew"),
        (["sh", "-c", "curl -fsSL https://ollama.com/install.sh | sh"], "default"),
    ],
)
def test_component_for(cmd: list[str], component: str) -> None:
    assert privacy.component_for(cmd) == component


def test_every_named_component_has_a_profile() -> None:
    assert set(privacy.PROFILES) == {
        "ollama",
        "openwebui",
        "hf",
        "uv",
        "brew",
        "docker",
        "winget",
        "default",
    }


def test_default_strips_tokens() -> None:
    environ = {
        "HF_TOKEN": "c",
        "HUGGING_FACE_HUB_TOKEN": "c",
        "OPENAI_API_KEY": "c",
        "PATH": "/bin",
    }
    assert privacy.base_env("default", environ) == {"PATH": "/bin"}


def test_an_allowlist_profile_starts_from_only_what_it_names() -> None:
    environ = {"PATH": "/bin", "LC_ALL": "C", "AWS_SECRET_ACCESS_KEY": "c", "HTTPS_PROXY": "p"}
    env = privacy.base_env("openwebui", environ)
    assert {k: env[k] for k in ("PATH", "LC_ALL")} == {"PATH": "/bin", "LC_ALL": "C"}
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "HTTPS_PROXY" not in env
    assert env["OFFLINE_MODE"] == "true"


def test_enforce_reapplies_force_over_explicit_env() -> None:
    env = privacy.enforce(["ollama", "serve"], {"OLLAMA_NO_CLOUD": "0"}, {})
    assert env["OLLAMA_NO_CLOUD"] == "1"


def test_enforce_keeps_an_explicit_env_otherwise_as_given() -> None:
    # The site that built the environment decided what goes in it.
    env = privacy.enforce(["ollama", "serve"], {"HF_TOKEN": "t", "A": "1"}, {"B": "2"})
    assert env == {"HF_TOKEN": "t", "A": "1", "OLLAMA_NO_CLOUD": "1"}


def test_enforce_none_env_uses_base_env() -> None:
    environ = {"PATH": "/bin", "HF_TOKEN": "c", "HOMEBREW_NO_ANALYTICS": "0"}
    assert privacy.enforce(["brew", "install", "ollama"], None, environ) == privacy.base_env(
        "brew", environ
    )
    assert privacy.enforce(["brew", "install", "ollama"], None, environ) == {
        "PATH": "/bin",
        "HOMEBREW_NO_ANALYTICS": "1",
        "HOMEBREW_NO_AUTO_UPDATE": "1",
        "HOMEBREW_NO_ENV_HINTS": "1",
    }


def test_fingerprint_changes_with_force(monkeypatch: pytest.MonkeyPatch) -> None:
    before = privacy.fingerprint("ollama")
    assert len(before) == 16
    assert before == privacy.fingerprint("ollama")
    changed = dataclasses.replace(privacy.PROFILES["ollama"], force={"OLLAMA_NO_CLOUD": "0"})
    monkeypatch.setattr(privacy, "PROFILES", {**privacy.PROFILES, "ollama": changed})
    assert privacy.fingerprint("ollama") != before


def test_real_system_enforces_every_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HF_TOKEN", "canary")
    captured: list[tuple[str, Mapping[str, str] | None]] = []

    def run_logged(cmd: list[str], **kwargs: Any) -> Any:
        captured.append(("run", kwargs["env"]))

    def call(cmd: list[str], **kwargs: Any) -> int:
        captured.append(("call", kwargs["env"]))
        return 0

    def stream(cmd: list[str], **kwargs: Any) -> tuple[int, str]:
        captured.append(("stream", kwargs["env"]))
        return 0, ""

    def spawn_with(popen: Any, cmd: list[str], **kwargs: Any) -> int:
        captured.append(("spawn", kwargs["env"]))
        return 1

    monkeypatch.setattr(proc, "run_logged", run_logged)
    monkeypatch.setattr(proc, "call", call)
    monkeypatch.setattr(proc, "stream", stream)
    monkeypatch.setattr(system, "_spawn_with", spawn_with)

    REAL.run(["ollama", "serve"])
    REAL.call(["ollama", "serve"])
    REAL.stream(["ollama", "serve"])
    REAL.spawn(["ollama", "serve"], env=dict(os.environ), log=tmp_path / "x.log")

    assert [name for name, _ in captured] == ["run", "call", "stream", "spawn"]
    for name, env in captured:
        assert env is not None, name
        assert env["OLLAMA_NO_CLOUD"] == "1", name
        if name != "spawn":
            leaked = "HF_TOKEN" in env or "canary" in env.values()
            assert not leaked, "canary leaked"


def _sources() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def _is_environ(node: ast.expr) -> bool:
    return (isinstance(node, ast.Name) and node.id == "environ") or (
        isinstance(node, ast.Attribute) and node.attr == "environ"
    )


def _shell_env_copies(tree: ast.AST) -> list[int]:
    """Lines that copy the shell's environment wholesale."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            # `dict(environ)` and `environ.copy()`.
            if isinstance(func, ast.Name) and func.id == "dict" and len(node.args) == 1:
                copied = node.args[0]
            elif isinstance(func, ast.Attribute) and func.attr == "copy":
                copied = func.value
            else:
                copied = None
            if copied is not None and _is_environ(copied):
                lines.append(node.lineno)
            lines.extend(
                kw.value.lineno for kw in node.keywords if kw.arg == "env" and _is_environ(kw.value)
            )
        elif isinstance(node, ast.Dict):
            # `{**environ}` is a key of None whose value is the mapping unpacked.
            lines.extend(
                value.lineno
                for key, value in zip(node.keys, node.values, strict=True)
                if key is None and _is_environ(value)
            )
    return lines


def test_the_shell_env_guard_recognises_every_copy() -> None:
    source = "\n".join(
        [
            "dict(os.environ)",
            "dict(environ)",
            "os.environ.copy()",
            "{**sys.environ, 'A': '1'}",
            "run(cmd, env=os.environ)",
            "run(cmd, env=environ)",
            "dict(env)",
            "os.environ.get('X')",
        ]
    )
    assert _shell_env_copies(ast.parse(source)) == [1, 2, 3, 4, 5, 6]


@pytest.mark.xfail(strict=True, reason="Task 3 migrates the sites")
def test_no_shell_env_copies_outside_privacy() -> None:
    # Every child's environment comes from `privacy`: a module that copies the shell's
    # own would hand a child whatever tokens and proxies the user's shell carries.
    exempt = {"privacy.py", "system.py"}
    offenders = [
        f"{path.relative_to(SRC.parent)}:{line}"
        for path in _sources()
        if path.name not in exempt
        for line in _shell_env_copies(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not offenders, "shell environment copied outside privacy.py: " + ", ".join(offenders)


def _imported(node: ast.AST) -> set[str]:
    """The top-level modules an import statement names; empty for any other node."""
    if isinstance(node, ast.Import):
        return {alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom) and node.module is not None:
        return {node.module.split(".")[0]}
    return set()


def test_the_subprocess_guard_sees_both_import_forms() -> None:
    assert _imported(ast.parse("import subprocess").body[0]) == {"subprocess"}
    assert _imported(ast.parse("from subprocess import run").body[0]) == {"subprocess"}
    assert _imported(ast.parse("import os.path, json").body[0]) == {"os", "json"}


def test_only_proc_and_system_import_subprocess() -> None:
    # Launches go through `System`, where `privacy` sets every child's environment.
    # `hf.py` imports it for the `CompletedProcess` annotation only.
    allowed = {"proc.py", "system.py", "hf.py"}
    importers = {
        path.name
        for path in _sources()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if "subprocess" in _imported(node)
    }
    unexpected = sorted(importers - allowed)
    assert not unexpected, "subprocess imported outside the process boundary: " + ", ".join(
        unexpected
    )
