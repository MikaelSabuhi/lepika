from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from lepika import link
from lepika.errors import FriendlyError

ON_PATH = 'env PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH" lepika '


@pytest.mark.parametrize(
    ("target", "kind"),
    [
        ("http://gpu-box:11435", "url"),
        ("https://x", "url"),
        ("gpu-box", "ssh"),
        ("me@gpu-box.local", "ssh"),
        ("ssh://me@gpu-box:2222", "ssh"),
        ("10.0.0.5", "ssh"),
        ("gpu-box:11435", "other"),
        ("a/b", "other"),
        ("-oProxyCommand=x", "other"),
        ("-v@host", "other"),
        ("a b", "other"),
        ("", "other"),
        ("gpu-box;id", "other"),
        ("ssh://gpu-box", "ssh"),
        ("ssh://gpu-box:65535", "ssh"),
        ("ssh://gpu-box:0", "other"),
        ("ssh://gpu-box:99999", "other"),
        ("ssh://-oProxyCommand=x", "other"),
        ("gpu-box\n", "other"),
    ],
)
def test_target_kind(target: str, kind: str) -> None:
    assert link.target_kind(target) == kind


def test_a_socket_says_which_host_it_reaches(isolated_home: Path) -> None:
    path = link.socket_path("gpu-box")
    assert path == isolated_home / "link-24e749a8.sock"
    assert link.socket_path("gpu-box") == path
    assert link.socket_path("other") != path


def test_only_the_opening_call_reads_the_ssh_config() -> None:
    assert "-F" not in link.open_argv("gpu-box")
    for argv in (
        link.control_argv("gpu-box", "check"),
        link.forward_argv("gpu-box", 11436, 11434),
        link.remote_argv("gpu-box", link.remote_cmd("status"), tty=False),
    ):
        assert argv[:3] == ["ssh", "-F", "none"]
        assert "gpu-box" not in argv and link.UNDIALABLE in argv


def test_no_call_weakens_host_key_checking() -> None:
    words = " ".join(link.open_argv("gpu-box") + link.remote_argv("gpu-box", "x", tty=True))
    assert "StrictHostKeyChecking" not in words and "UserKnownHostsFile" not in words


def test_the_opening_call_clears_what_the_config_would_forward() -> None:
    argv = link.open_argv("gpu-box")
    for option in (
        "ClearAllForwardings=yes",
        "BatchMode=yes",
        "RemoteCommand=none",
        "ForwardAgent=no",
        "ControlPersist=no",
        "ConnectTimeout=10",
        "ServerAliveInterval=15",
    ):
        assert option in argv
    assert argv[-2:] == ["--", "gpu-box"]


def test_the_opening_call_word_for_word() -> None:
    options = [
        "BatchMode=yes",
        "ClearAllForwardings=yes",
        "RemoteCommand=none",
        "RequestTTY=no",
        "ForwardAgent=no",
        "ForwardX11=no",
        "PermitLocalCommand=no",
        "ControlPersist=no",
        "ConnectTimeout=10",
        "ServerAliveInterval=15",
        "ServerAliveCountMax=3",
    ]
    assert link.open_argv("gpu-box") == [
        *["ssh", "-M", "-S", str(link.socket_path("gpu-box")), "-N"],
        *[word for option in options for word in ("-o", option)],
        *["--", "gpu-box"],
    ]


def test_the_reuse_calls_word_for_word() -> None:
    reuse = ["ssh", "-F", "none", "-S", str(link.socket_path("gpu-box"))]
    end = ["--", "lepika-link.invalid"]
    assert link.control_argv("gpu-box", "check") == [*reuse, "-O", "check", *end]
    assert link.control_argv("gpu-box", "exit") == [*reuse, "-O", "exit", *end]
    # The socket alone is enough: a link nothing names any more has no known host.
    other = Path("/x/link-0.sock")
    assert link.socket_argv(other, "exit") == [
        *["ssh", "-F", "none", "-S", str(other), "-O", "exit"],
        *end,
    ]
    assert link.forward_argv("gpu-box", 11436, 11434) == [
        *reuse,
        *["-O", "forward", "-L", "127.0.0.1:11436:127.0.0.1:11434"],
        *end,
    ]
    batch = [*reuse, "-o", "BatchMode=yes"]
    # Quieter with a terminal: `ssh` would end each command with "Shared connection to
    # lepika-link.invalid closed."
    quiet = ["-t", "-o", "LogLevel=ERROR"]
    assert link.remote_argv("gpu-box", "x", tty=True) == [*batch, *quiet, *end, "x"]
    # `-n`: without it `ssh` reads the caller's input, a script's next lines among it.
    assert link.remote_argv("gpu-box", "x", tty=False) == [*batch, "-n", "-T", *end, "x"]


def test_a_hint_for_the_box_is_a_login_then_a_command() -> None:
    """Not `ssh gpu-box lepika …`: such a session often cannot find `lepika`."""
    assert link.on_box("gpu-box", "lepika doctor") == (
        "log in with `ssh gpu-box`, then run `lepika doctor`"
    )
    assert (
        "log in with `ssh gpu-box`, then run `lepika status`" in link.engine_refused("gpu-box").fix
    )


@pytest.mark.parametrize("field", ["ref", "quant"])
@pytest.mark.parametrize(
    "bad",
    ["a b", "a;b", "$(id)", "`id`", "a'b", 'a"b', "a|b", "a&b", "a\nb", "a\\b", "a\n", "=ls"],
)
def test_remote_cmd_refuses_anything_a_shell_would_read(bad: str, field: str) -> None:
    ref, quant = (bad, "") if field == "ref" else ("qwen3:8b", bad)
    with pytest.raises(FriendlyError) as caught:
        link.remote_cmd("model-add", ref=ref, quant=quant)
    assert caught.value.problem == (
        "That name has characters LePika can't pass to another machine."
    )
    assert caught.value.fix == "Use letters, digits and . _ : / @ = + - only."


def test_remote_cmd_puts_the_ref_after_a_double_dash() -> None:
    assert link.remote_cmd("model-add", ref="hf.co/org/repo-GGUF:Q4_K_M", quant="int4").endswith(
        "lepika model add --quant int4 -- hf.co/org/repo-GGUF:Q4_K_M"
    )


@pytest.mark.parametrize(
    ("action", "ref", "words"),
    [
        ("status", "", "status --json"),
        ("up", "", "up --engine"),
        ("model-add", "", "model add"),
        ("model-add", "qwen3:8b", "model add -- qwen3:8b"),
        ("model-list", "", "model list"),
        ("model-rm", "qwen3:8b", "model rm -- qwen3:8b"),
    ],
)
def test_remote_cmd_word_for_word(action: link.Action, ref: str, words: str) -> None:
    assert link.remote_cmd(action, ref=ref) == ON_PATH + words


def test_removing_a_model_needs_its_name() -> None:
    with pytest.raises(ValueError, match="needs a ref"):
        link.remote_cmd("model-rm")


STATUS = link.BoxStatus(
    "0.4.0", "express", True, "managed", "ollama", 11434, True, True, "qwen3:14b", "nvidia"
)


def _payload() -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(link.describe(STATUS))
    return payload


def test_status_round_trip_and_noise() -> None:
    line = link.describe(STATUS)
    assert "\n" not in line
    assert link.parse_status(line) == STATUS
    assert link.parse_status("Welcome to Ubuntu\n\n" + line + "\n") == STATUS


def test_the_status_line_has_the_documented_shape() -> None:
    assert _payload() == {
        "schema": 1,
        "lepika": "0.4.0",
        "mode": "express",
        "configured": True,
        "engine": {
            "kind": "managed",
            "api": "ollama",
            "port": 11434,
            "installed": True,
            "up": True,
        },
        "model": "qwen3:14b",
        "gpu": "nvidia",
    }


def test_an_unknown_gpu_is_left_out_and_reads_back_empty() -> None:
    status = link.BoxStatus(
        "0.4.0", "server", False, "remote", "openai", 8000, False, False, "org/repo"
    )
    line = link.describe(status)
    assert "gpu" not in json.loads(line)
    assert link.parse_status(line) == status


@pytest.mark.parametrize("char", ["\n", "\r", "\x1b", "\u2028"], ids=ascii)
def test_describe_is_one_line_whatever_a_value_holds(char: str) -> None:
    line = link.describe(dataclasses.replace(STATUS, model=f"a{char}b"))
    assert line.splitlines() == [line]
    assert json.loads(line)["model"] == f"a{char}b"


@pytest.mark.parametrize("char", ["\n", "\x1b", "\u2028"], ids=ascii)
@pytest.mark.parametrize("field", ["lepika", "mode", "engine_kind", "engine_api", "model", "gpu"])
def test_parse_status_refuses_a_control_character(field: str, char: str) -> None:
    changes: dict[str, Any] = {field: f"a{char}b"}
    line = link.describe(dataclasses.replace(STATUS, **changes))
    with pytest.raises(link.StatusUnreadable):
        link.parse_status(line)


def _without_engine() -> str:
    payload = _payload()
    del payload["engine"]
    return json.dumps(payload)


def _with_engine(**changes: object) -> str:
    payload = _payload()
    payload["engine"] |= changes
    return json.dumps(payload)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("", id="empty"),
        pytest.param("nope", id="not-json"),
        pytest.param("[1]", id="not-an-object"),
        pytest.param("[" * 200_000, id="nested-too-deep"),
        pytest.param(json.dumps(_payload() | {"schema": 2}), id="schema-2"),
        pytest.param(json.dumps(_payload() | {"schema": True}), id="schema-bool"),
        pytest.param(_without_engine(), id="no-engine"),
        pytest.param(json.dumps(_payload() | {"engine": "up"}), id="engine-not-an-object"),
        pytest.param(json.dumps(_payload() | {"model": None}), id="model-null"),
        pytest.param(json.dumps(_payload() | {"gpu": 1}), id="gpu-number"),
        pytest.param(_with_engine(port=True), id="port-bool"),
        pytest.param(_with_engine(port=0), id="port-0"),
        pytest.param(_with_engine(port=70000), id="port-70000"),
        pytest.param(_with_engine(up="yes"), id="up-string"),
        pytest.param(link.describe(STATUS) + "\nbye", id="noise-last"),
    ],
)
def test_parse_status_refuses(text: str) -> None:
    with pytest.raises(link.StatusUnreadable):
        link.parse_status(text)


def test_unknown_keys_are_ignored() -> None:
    payload = _payload() | {"later": [1]}
    payload["engine"]["later"] = "x"
    assert link.parse_status(json.dumps(payload)) == STATUS
