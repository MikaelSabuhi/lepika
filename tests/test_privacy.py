from __future__ import annotations

import ast
import dataclasses
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from lepika import config, hf, privacy, proc, server, system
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
        (["docker-compose", "up", "-d"], "docker"),
        (["/usr/local/bin/docker-compose", "ps"], "docker"),
        (["ssh", "-N"], "ssh"),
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
        "ssh",
        "default",
    }


@pytest.mark.parametrize("component", sorted(privacy.PROFILES))
def test_a_profiles_forced_values_cannot_be_changed(component: str) -> None:
    with pytest.raises(TypeError):
        privacy.PROFILES[component].force["OLLAMA_NO_CLOUD"] = "0"  # type: ignore[index]


def test_a_profile_keeps_its_own_copy_of_what_it_forces() -> None:
    force = {"A": "1"}
    profile = privacy.Profile(force=force, strip=frozenset(), allow=None)
    force["A"] = "0"
    assert profile.force == {"A": "1"}


def test_default_strips_tokens() -> None:
    environ = {
        "HF_TOKEN": "c",
        "HUGGING_FACE_HUB_TOKEN": "c",
        "OPENAI_API_KEY": "c",
        "PATH": "/bin",
    }
    assert privacy.base_env("default", environ) == {"PATH": "/bin"}


@pytest.mark.parametrize("component", sorted(privacy.PROFILES))
def test_no_child_inherits_the_engine_key(component: str) -> None:
    """`lepika connect` reads LEPIKA_ENGINE_KEY from the shell; nothing it starts may."""
    canary = "CANARYengineKEYfromTHEshell0123"
    env = privacy.base_env(component, {"LEPIKA_ENGINE_KEY": canary, "PATH": "/bin"})
    leaked = "LEPIKA_ENGINE_KEY" in env or canary in env.values()
    assert not leaked, "canary leaked"


def test_ssh_gets_no_token() -> None:
    env = privacy.base_env("ssh", {"HF_TOKEN": "x", "SSH_AUTH_SOCK": "/s"})
    leaked = "HF_TOKEN" in env
    assert not leaked, "ssh inherited the shell's Hugging Face token"
    assert env["SSH_AUTH_SOCK"] == "/s"
    assert len(env) == 1


def test_an_allowlist_profile_starts_from_only_what_it_names() -> None:
    environ = {"PATH": "/bin", "LC_ALL": "C", "AWS_SECRET_ACCESS_KEY": "c", "HTTPS_PROXY": "p"}
    env = privacy.base_env("openwebui", environ)
    assert {k: env[k] for k in ("PATH", "LC_ALL")} == {"PATH": "/bin", "LC_ALL": "C"}
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "HTTPS_PROXY" not in env
    assert env["OFFLINE_MODE"] == "true"


def test_openwebui_forces_exactly_the_documented_settings() -> None:
    """Pinned by name: a misspelt key is one OpenWebUI never reads, so the setting it
    meant to lock stays at upstream's default without any other test noticing."""
    assert set(privacy.PROFILES["openwebui"].force) == {
        "OFFLINE_MODE",
        "DO_NOT_TRACK",
        "SCARF_NO_ANALYTICS",
        "ANONYMIZED_TELEMETRY",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "ENABLE_VERSION_UPDATE_CHECK",
        "RAG_EMBEDDING_MODEL_AUTO_UPDATE",
        "RAG_RERANKING_MODEL_AUTO_UPDATE",
        "WHISPER_MODEL_AUTO_UPDATE",
        "ENABLE_OTEL",
        "ENABLE_OTEL_TRACES",
        "ENABLE_OTEL_METRICS",
        "ENABLE_OTEL_LOGS",
        "ENABLE_OPENAI_API",
        "ENABLE_COMMUNITY_SHARING",
        "ENABLE_PROFILE_IMAGE_URL_FORWARDING",
        "ENABLE_CODE_INTERPRETER",
        "ENABLE_CODE_EXECUTION",
        "ENABLE_WEB_SEARCH",
        "ENABLE_IMAGE_GENERATION",
        "ENABLE_DIRECT_CONNECTIONS",
        "ENABLE_OAUTH_SIGNUP",
        "RAG_TEXT_SPLITTER",
        "AUDIO_STT_ENGINE",
        "WHISPER_MODEL",
        "RAG_EMBEDDING_MODEL",
        "CONTENT_SECURITY_POLICY",
    }


def test_docker_strips_the_shells_lepika_names() -> None:
    """Compose lets a shell variable override .env when it interpolates compose.yml,
    whose names all start with `LEPIKA_`: the shell's must not reach it."""
    environ = {"LEPIKA_HF_TOKEN": "c", "LEPIKA_OLLAMA_BASE_URL": "http://x", "PATH": "/bin"}
    assert privacy.base_env("docker", environ) == {"PATH": "/bin"}


def test_docker_strips_the_shells_compose_settings() -> None:
    """A shell's COMPOSE_PROJECT_NAME would run LePika's stack as another project, and
    COMPOSE_FILE or COMPOSE_PROFILES would change what it starts."""
    environ = {
        "COMPOSE_PROJECT_NAME": "other",
        "COMPOSE_FILE": "x.yml",
        "COMPOSE_PROFILES": "expose",
        "COMPOSE_DISABLE_ENV_FILE": "1",
        "DOCKER_HOST": "unix:///run/docker.sock",
        "PATH": "/bin",
    }
    assert privacy.base_env("docker", environ) == {
        "DOCKER_HOST": "unix:///run/docker.sock",
        "PATH": "/bin",
    }


def test_the_stack_still_names_its_own_project() -> None:
    """With the shell's COMPOSE_ settings gone, the project name is the stack's own:
    in its .env, which compose reads from the project directory, and in compose.yml."""
    values = server.env_values(config.Config(mode="server"), existing={}, environ={})
    assert values["COMPOSE_PROJECT_NAME"] == "lepika"
    compose = Path(server.__file__).parent / "stack" / "compose.yml"
    assert "\nname: lepika\n" in compose.read_text(encoding="utf-8")


def test_only_docker_strips_by_prefix() -> None:
    environ = {"LEPIKA_HOME": "/h", "PATH": "/bin"}
    assert privacy.base_env("uv", environ) == environ


def test_compose_literals_follow_the_profiles() -> None:
    openwebui = dict(privacy.PROFILES["openwebui"].force)
    # Interpolated instead: the vLLM stack turns it on to reach vLLM's API.
    del openwebui["ENABLE_OPENAI_API"]
    assert privacy.compose_literals("openwebui") == openwebui
    assert privacy.compose_literals("ollama") == dict(privacy.PROFILES["ollama"].force)
    assert privacy.compose_literals("vllm") == {
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }


def test_compose_literals_are_a_copy() -> None:
    privacy.compose_literals("ollama")["OLLAMA_NO_CLOUD"] = "0"
    assert privacy.compose_literals("ollama")["OLLAMA_NO_CLOUD"] == "1"


def test_csp_has_no_external_host() -> None:
    """The UI may load from itself only: an image, font or script from another site
    is a request that tells that site who is chatting and when."""
    local = {"'self'", "'none'", "'unsafe-inline'", "'unsafe-eval'", "'wasm-unsafe-eval'"}
    local |= {"data:", "blob:"}
    directives = [d.split() for d in privacy.CSP.split(";") if d.strip()]
    assert {d[0] for d in directives} >= {"default-src", "connect-src", "img-src"}
    sources = {token for d in directives for token in d[1:]}
    assert sources <= local, sources - local


def test_enforce_reapplies_force_over_explicit_env() -> None:
    env = privacy.enforce(["ollama", "serve"], {"OLLAMA_NO_CLOUD": "0"}, {})
    assert env["OLLAMA_NO_CLOUD"] == "1"


def test_enforce_keeps_an_explicit_env_otherwise_as_given() -> None:
    # The site that built the environment decided what goes in it.
    env = privacy.enforce(["ollama", "serve"], {"HF_TOKEN": "t", "A": "1"}, {"B": "2"})
    assert env == {"HF_TOKEN": "t", "A": "1", "OLLAMA_NO_CLOUD": "1"}


def test_an_inherited_ollama_host_is_stripped() -> None:
    env = privacy.enforce(["ollama", "serve"], None, {"OLLAMA_HOST": "0.0.0.0", "PATH": "/bin"})
    assert env == {"PATH": "/bin", "OLLAMA_NO_CLOUD": "1"}


def test_the_ollama_cli_still_reaches_the_configured_engine() -> None:
    """Only the shell's OLLAMA_HOST is dropped: `ollama create` names its engine itself."""
    url = "http://127.0.0.1:11500"
    env = privacy.enforce(["ollama", "create"], {"OLLAMA_HOST": url}, {"OLLAMA_HOST": "0.0.0.0"})
    assert env["OLLAMA_HOST"] == url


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


def _sources(root: Path = SRC) -> list[Path]:
    return sorted(root.rglob("*.py"))


def _is_environ(node: ast.expr) -> bool:
    """`environ` itself, or `environ.items()`: every pair in it, copied either way."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "items"
    ):
        node = node.func.value
    return (isinstance(node, ast.Name) and node.id == "environ") or (
        isinstance(node, ast.Attribute) and node.attr == "environ"
    )


def _callee(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _shell_env_copies(tree: ast.AST) -> list[int]:
    """Lines that copy the shell's environment wholesale."""
    lines: list[int] = []
    for node in ast.walk(tree):
        copied: list[ast.expr] = []
        if isinstance(node, ast.Call):
            callee = _callee(node.func)
            # `dict(environ)`, `copy.copy(environ)` and `env.update(environ)`.
            if callee in {"dict", "copy", "deepcopy", "update"}:
                copied += node.args[:1]
            # `environ.copy()`.
            if isinstance(node.func, ast.Attribute) and callee == "copy":
                copied.append(node.func.value)
            # `dict(**environ)`.
            copied += [kw.value for kw in node.keywords if kw.arg is None]
            # `run(cmd, env=environ)` hands the child the shell's own mapping.
            copied += [kw.value for kw in node.keywords if kw.arg == "env"]
        elif isinstance(node, ast.Dict):
            # `{**environ}` is a key of None whose value is the mapping unpacked.
            copied += [
                value for key, value in zip(node.keys, node.values, strict=True) if key is None
            ]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            # `environ | {...}` and `{...} | environ`.
            copied += [node.left, node.right]
        elif isinstance(node, ast.DictComp):
            # `{k: v for k, v in environ.items()}`, filtered or not.
            copied += [generator.iter for generator in node.generators]
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, ast.BitOr):
            # `env |= environ`.
            copied.append(node.value)
        lines.extend(expr.lineno for expr in copied if _is_environ(expr))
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
            "dict(**os.environ)",
            "dict(**environ)",
            "os.environ | {'A': '1'}",
            "environ | {'A': '1'}",
            "{'A': '1'} | os.environ",
            "copy.copy(os.environ)",
            "copy.deepcopy(environ)",
            "env |= os.environ",
            "env.update(os.environ)",
            "env.update(environ)",
            "dict(os.environ.items())",
            "{k: v for k, v in os.environ.items()}",
            "{k: v for k, v in environ.items() if k.startswith('LC_')}",
            "dict(env)",
            "os.environ.get('X')",
            "env | {'A': '1'}",
            "copy.copy(env)",
            "dict(**env)",
            "env.update(other)",
            "dict(env.items())",
            "{k: v for k, v in env.items()}",
        ]
    )
    assert sorted(_shell_env_copies(ast.parse(source))) == list(range(1, 20))


# The modules that may copy the shell's environment: the table itself, and the
# boundary that hands it over. Matched by path under the package, so a module of the
# same name in a subpackage is checked like any other.
_MAY_COPY_ENV = {"privacy.py", "system.py"}


def _shell_env_offenders(root: Path) -> list[str]:
    return [
        f"{path.relative_to(root).as_posix()}:{line}"
        for path in _sources(root)
        if path.relative_to(root).as_posix() not in _MAY_COPY_ENV
        for line in _shell_env_copies(ast.parse(path.read_text(encoding="utf-8")))
    ]


def test_the_shell_env_guard_exempts_by_path_not_by_name(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    for name in ("privacy.py", "system.py", "sub/privacy.py", "sub/system.py"):
        (tmp_path / name).write_text("env = dict(os.environ)\n", encoding="utf-8")
    assert _shell_env_offenders(tmp_path) == ["sub/privacy.py:1", "sub/system.py:1"]


def test_no_shell_env_copies_outside_privacy() -> None:
    # Every child's environment comes from `privacy`: a module that copies the shell's
    # own would hand a child whatever tokens and proxies the user's shell carries.
    offenders = _shell_env_offenders(SRC)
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
        path.relative_to(SRC).as_posix()
        for path in _sources()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if "subprocess" in _imported(node)
    }
    unexpected = sorted(importers - allowed)
    assert not unexpected, "subprocess imported outside the process boundary: " + ", ".join(
        unexpected
    )
