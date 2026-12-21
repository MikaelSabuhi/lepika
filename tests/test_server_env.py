from __future__ import annotations

import dataclasses
import os
import re
import stat
import sys
from pathlib import Path

import pytest
from fakes import FakeSystem, FakeUI

from lepika import config, detect, privacy, server, serving, stack_env

INFO = detect.Machine("linux", "x86_64", "nvidia", 64.0)


def test_install_stack_copies_the_bundled_files_and_overwrites(isolated_home: Path) -> None:
    stack = server.install_stack()
    assert {p.name for p in stack.iterdir()} >= set(server.STACK_FILES)
    (stack / "compose.yml").write_text("tampered")
    server.install_stack()
    assert "tampered" not in (stack / "compose.yml").read_text()


def test_write_env_round_trips_and_quotes_values(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    stack_env.write_env(env, {"A": "1", "JSON": '{"0": {"key": "x"}}', "EMPTY": ""})
    assert stack_env.read_env(env) == {"A": "1", "JSON": '{"0": {"key": "x"}}', "EMPTY": ""}
    text = env.read_text()
    assert 'JSON=\'{"0": {"key": "x"}}\'' in text


def test_write_env_preserves_keys_it_does_not_manage(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("LEPIKA_OLLAMA_IMAGE='ollama/ollama:0.11.4'\nMY_NOTE='keep me'\n")
    stack_env.write_env(env, {"LEPIKA_WEBUI_PORT": "3000"})
    loaded = stack_env.read_env(env)
    assert loaded["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:0.11.4"
    assert loaded["MY_NOTE"] == "keep me"
    assert loaded["LEPIKA_WEBUI_PORT"] == "3000"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_env_file_is_private(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    stack_env.write_env(env, {"LEPIKA_API_KEY": "secret"})
    assert stat.S_IMODE(os.stat(env).st_mode) == 0o600


# What compose.yml interpolates that LePika 0.2.0 never wrote, as migrate fills it in:
# values that turn nothing on.
_NEW_DEFAULTS = [
    "LEPIKA_UPSTREAM_AUTH='-'",
    "LEPIKA_UPSTREAM_AUTH_HEADER='X-Lepika-Unused'",
    "LEPIKA_VLLM_HF_TOKEN=''",
    "LEPIKA_VLLM_OFFLINE='0'",
]


def test_migrate_rewrites_old_names_on_disk(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OLLAMA_IMAGE='ollama/ollama:0.11.4'\nHF_TOKEN='hf_old'\nMY_NOTE='x'\n")
    stack_env.migrate(env)
    lines = env.read_text().splitlines()
    assert sorted(lines) == sorted(
        [
            "LEPIKA_HF_TOKEN='hf_old'",
            "LEPIKA_OLLAMA_IMAGE='ollama/ollama:0.11.4'",
            "MY_NOTE='x'",
            *_NEW_DEFAULTS,
        ]
    )


def test_migrate_gives_a_0_2_0_env_every_name_compose_reads(tmp_path: Path) -> None:
    """Compose warns "variable is not set" for every name .env lacks: after migrating,
    the first `down` or `update` of an upgraded LePika is quiet."""
    env = tmp_path / ".env"
    env.write_text(
        "OPENWEBUI_IMAGE='ghcr.io/open-webui/open-webui:main'\n"
        "OLLAMA_IMAGE='ollama/ollama:latest'\n"
        "VLLM_IMAGE='vllm/vllm-openai:latest'\n"
        "CADDY_IMAGE='caddy:2'\n"
        "HF_TOKEN=''\n"
        "LEPIKA_API_KEY='k'\n"
        "COMPOSE_PROJECT_NAME='lepika'\n"
        "WEBUI_PORT='3000'\n"
        "WEBUI_BIND='127.0.0.1'\n"
        "OLLAMA_BASE_URL='http://ollama:11434'\n"
        "OLLAMA_API_CONFIGS='{}'\n"
        "OLLAMA_CONTEXT_LENGTH='16384'\n"
        "ENABLE_OPENAI_API='false'\n"
        "OPENAI_API_BASE_URL=''\n"
        "OPENAI_API_KEY=''\n"
        "VLLM_MODEL=''\n"
        "API_PORT='11435'\n"
        "LEPIKA_UPSTREAM='ollama:11434'\n"
    )
    stack_env.migrate(env)
    names = set(re.findall(r"\$\{([^}]*)\}", _COMPOSE.read_text(encoding="utf-8")))
    assert names <= set(stack_env.read_env(env))
    values = stack_env.read_env(env)
    assert values["LEPIKA_VLLM_OFFLINE"] == "0"
    assert values["LEPIKA_UPSTREAM_AUTH_HEADER"] == "X-Lepika-Unused"


def test_migrate_fills_in_only_what_is_absent(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("LEPIKA_VLLM_OFFLINE='1'\nLEPIKA_UPSTREAM_AUTH='Bearer k'\n")
    stack_env.migrate(env)
    values = stack_env.read_env(env)
    assert values["LEPIKA_VLLM_OFFLINE"] == "1"
    assert values["LEPIKA_UPSTREAM_AUTH"] == "Bearer k"
    assert values["LEPIKA_UPSTREAM_AUTH_HEADER"] == "X-Lepika-Unused"


def test_migrate_leaves_a_current_file_and_a_missing_one_alone(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    stack_env.migrate(env)
    assert not env.exists()
    # Not rewritten, so not reformatted either: a user's own layout and comments stay.
    current = "# my pins\nLEPIKA_OLLAMA_IMAGE=ollama/ollama:0.11.4\n" + "".join(
        f"{line}\n" for line in _NEW_DEFAULTS
    )
    env.write_text(current)
    stack_env.migrate(env)
    stack_env.migrate(env)
    assert env.read_text() == current


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_migrate_keeps_the_file_private(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN='hf_old'\n")
    os.chmod(env, 0o600)
    stack_env.migrate(env)
    assert stat.S_IMODE(os.stat(env).st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_write_env_tightens_a_world_readable_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("MY_NOTE='keep me'\n")
    os.chmod(env, 0o644)
    stack_env.write_env(env, {"LEPIKA_API_KEY": "secret"})
    assert stat.S_IMODE(os.stat(env).st_mode) == 0o600
    assert stack_env.read_env(env)["MY_NOTE"] == "keep me"


def test_env_values_for_a_managed_engine() -> None:
    values = server.env_values(config.Config(mode="server"), existing={}, environ={})
    assert values["LEPIKA_OLLAMA_BASE_URL"] == "http://ollama:11434"
    assert values["LEPIKA_OLLAMA_API_CONFIGS"] == "{}"
    assert values["LEPIKA_WEBUI_BIND"] == "127.0.0.1"
    assert values["LEPIKA_WEBUI_PORT"] == "3000"
    assert values["LEPIKA_API_PORT"] == "11435"
    assert values["LEPIKA_ENABLE_OPENAI_API"] == "false"
    assert values["LEPIKA_OPENWEBUI_IMAGE"] == "ghcr.io/open-webui/open-webui:main"
    assert values["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:latest"
    assert values["LEPIKA_UPSTREAM"] == "ollama:11434"
    assert values["LEPIKA_VLLM_MODEL"] == ""


def test_env_values_keep_pinned_images_and_secrets() -> None:
    existing = {
        "LEPIKA_OLLAMA_IMAGE": "ollama/ollama:0.11.4",
        "LEPIKA_API_KEY": "k",
        "LEPIKA_HF_TOKEN": "hf",
    }
    values = server.env_values(config.Config(mode="server"), existing=existing, environ={})
    assert values["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:0.11.4"
    assert values["LEPIKA_API_KEY"] == "k"
    assert values["LEPIKA_HF_TOKEN"] == "hf"


def test_env_values_for_a_remote_keyed_engine() -> None:
    cfg = config.Config(
        mode="server",
        engine_managed=False,
        engine_url="http://gpu-box:11435",
        engine_key="k",
    )
    values = server.env_values(cfg, existing={}, environ={})
    assert values["LEPIKA_OLLAMA_BASE_URL"] == "http://gpu-box:11435"
    assert values["LEPIKA_OLLAMA_API_CONFIGS"] == '{"0": {"key": "k"}}'


def test_env_values_rewrites_loopback_for_the_container() -> None:
    cfg = config.Config(mode="server", engine_managed=False, engine_url="http://127.0.0.1:11434")
    values = server.env_values(cfg, existing={}, environ={})
    assert values["LEPIKA_OLLAMA_BASE_URL"] == "http://host.docker.internal:11434"
    assert server.container_engine_url("http://localhost:11434") == (
        "http://host.docker.internal:11434"
    )


def test_lepika_upstream_follows_a_remote_engine() -> None:
    # The `engine` profile is inactive with a remote engine, so proxying to
    # `ollama:11434` would be a 502 on every exposed request.
    cfg = config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:11435")
    assert server.env_values(cfg, existing={}, environ={})["LEPIKA_UPSTREAM"] == "gpu-box:11435"
    local = config.Config(mode="server", engine_managed=False, engine_url="http://127.0.0.1:11434")
    upstream = server.env_values(local, existing={}, environ={})["LEPIKA_UPSTREAM"]
    assert upstream == "host.docker.internal:11434"


def test_env_values_when_exposed_binds_the_ui_to_all_interfaces() -> None:
    values = server.env_values(config.Config(mode="server", exposed=True), existing={}, environ={})
    assert values["LEPIKA_WEBUI_BIND"] == "0.0.0.0"


def test_hf_token_from_the_shell_wins() -> None:
    values = server.env_values(
        config.Config(mode="server"),
        existing={"LEPIKA_HF_TOKEN": "old"},
        environ={"HF_TOKEN": "from-shell"},
    )
    assert values["LEPIKA_HF_TOKEN"] == "from-shell"


def test_a_shell_token_is_read_the_way_every_other_token_is() -> None:
    """`export HF_TOKEN=$(cat token.txt)` ends in a newline the Hub refuses; a value
    that could not be a header at all is not a token, and the saved one stays."""
    read = [
        server.env_values(
            config.Config(mode="server"), existing={"LEPIKA_HF_TOKEN": "old"}, environ=environ
        )["LEPIKA_HF_TOKEN"]
        for environ in ({"HF_TOKEN": "from-shell\n"}, {"HF_TOKEN": "two words"}, {"HF_TOKEN": ""})
    ]
    assert read == ["from-shell", "old", "old"]


def test_token_prompt_asks_when_the_shell_token_is_unusable(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    fake = FakeUI(secrets=[""])
    server.hf_token_prompt(env, sys=FakeSystem(environ={"HF_TOKEN": " \n"}), ui=fake)
    assert len(fake.secret_prompts) == 1


def test_token_prompt_without_a_terminal_skips(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = tmp_path / ".env"
    fake = FakeUI(no_terminal=True)
    server.hf_token_prompt(env, sys=FakeSystem(environ={}), ui=fake)
    # Written empty, as Enter does, so setup never asks again.
    assert stack_env.read_env(env) == {"LEPIKA_HF_TOKEN": ""}
    assert fake.secret_prompts == ["Hugging Face token (needed for gated repos; Enter to skip)"]
    assert fake.asked == []
    out = " ".join(capsys.readouterr().out.split())
    assert (
        "No terminal to type a Hugging Face token privately — skipping; "
        "set HF_TOKEN for gated models." in out
    )


def test_token_prompt_writes_the_typed_token(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    server.hf_token_prompt(env, sys=FakeSystem(environ={}), ui=FakeUI(secrets=["hf_x"]))
    assert stack_env.read_env(env) == {"LEPIKA_HF_TOKEN": "hf_x"}


def test_api_key_is_generated_once_and_reused(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    first = stack_env.api_key(env)
    assert len(first) >= 32
    assert stack_env.api_key(env) == first
    assert stack_env.read_env(env)["LEPIKA_API_KEY"] == first


def test_api_key_rotate_replaces_it(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    first = stack_env.api_key(env)
    assert stack_env.api_key(env, rotate=True) != first


def test_api_key_keeps_the_rest_of_the_env(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    stack_env.write_env(env, {"LEPIKA_OLLAMA_IMAGE": "ollama/ollama:0.11.4"})
    stack_env.api_key(env, rotate=True)
    assert stack_env.read_env(env)["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:0.11.4"


def test_lan_ip_reports_the_address_the_route_picked() -> None:
    assert server.lan_ip(sys=FakeSystem(route_address="192.168.1.20")) == "192.168.1.20"
    # The route pick is not filtered: it is the address the kernel chose.
    assert server.lan_ip(sys=FakeSystem(route_address="127.0.0.1")) == "127.0.0.1"


def test_lan_ip_falls_back_to_a_placeholder() -> None:
    assert server.lan_ip(sys=FakeSystem(route_address=None)) == "<this machine's IP>"


def test_write_env_round_trips_values_containing_quotes(tmp_path: Path) -> None:
    """A key an older LePika saved can hold a `'`: unescaped, it ends the value early."""
    env = tmp_path / ".env"
    values = {"SINGLE": "it's", "DOUBLE": 'say "hi"', "BOTH": 'it\'s "x"', "BACKSLASH": "a\\b"}
    stack_env.write_env(env, values)
    assert stack_env.read_env(env) == values
    text = env.read_text()
    # A value with a `'` is written double-quoted, which compose's parser unescapes.
    assert 'SINGLE="it\'s"' in text


def test_write_env_keeps_a_dollar_literal_in_a_double_quoted_value(tmp_path: Path) -> None:
    """Compose interpolates `$VAR` inside double quotes, so the escape has to survive."""
    env = tmp_path / ".env"
    stack_env.write_env(env, {"KEY": "it's $HOME", "PLAIN": "no $HOME here"})
    assert stack_env.read_env(env) == {"KEY": "it's $HOME", "PLAIN": "no $HOME here"}
    text = env.read_text()
    assert 'KEY="it\'s $$HOME"' in text
    # A value with no `'` stays single-quoted, where `$` is already literal.
    assert "PLAIN='no $HOME here'" in text


def test_engine_label_says_remote_when_the_engine_is_not_ours() -> None:
    """`lepika up` and the wizard both hand it a config: a remote engine is not "Ollama"."""
    remote = config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:11435")
    assert serving.engine_label(remote) == "a remote engine"
    assert serving.engine_label(config.Config(mode="server")) == "Ollama"
    assert serving.engine_label(config.Config(mode="express", engine_managed=False)) == (
        "a remote engine"
    )


def test_engine_kind() -> None:
    base = config.Config()
    assert serving.engine_kind(base) == "managed"
    remote = dataclasses.replace(base, engine_managed=False, engine_url="http://x:1")
    assert serving.engine_kind(remote) == "remote"
    hosted = config.with_hosted_engine(base, "gpu-box")
    assert serving.engine_kind(hosted) == "hosted"
    assert serving.engine_label(hosted) == "the engine on gpu-box"
    assert config.with_local_engine(hosted) == base


def test_upstream_keeps_https_for_a_remote_behind_tls() -> None:
    """Caddy's reverse_proxy speaks plain HTTP to a bare host:port — TLS needs the scheme."""
    assert server._upstream("https://gpu-box:11435") == "https://gpu-box:11435"
    assert server._upstream("https://gpu-box") == "https://gpu-box"
    assert server._upstream("http://gpu-box:11435") == "gpu-box:11435"
    assert server._upstream("http://gpu-box") == "gpu-box"


def test_env_upstream_keeps_the_scheme_of_an_https_remote() -> None:
    cfg = config.Config(mode="server", engine_managed=False, engine_url="https://gpu-box:11435")
    assert (
        server.env_values(cfg, existing={}, environ={})["LEPIKA_UPSTREAM"]
        == "https://gpu-box:11435"
    )


def test_lan_ips_lists_every_address_route_pick_first() -> None:
    machine = FakeSystem(
        route_address="192.168.1.20",
        host_addresses=["127.0.0.1", "169.254.1.9", "192.168.1.20", "10.0.0.5"],
    )
    # The route pick leads; loopback and link-local are not addresses anyone dials,
    # and the pick must not repeat itself.
    assert server.lan_ips(sys=machine) == ["192.168.1.20", "10.0.0.5"]


def test_lan_ips_with_one_address_is_just_the_route_pick() -> None:
    machine = FakeSystem(route_address="192.168.1.20", host_addresses=["192.168.1.20"])
    assert server.lan_ips(sys=machine) == ["192.168.1.20"]


def test_lan_ips_passes_the_route_probe_through() -> None:
    """The route pick is the one `lan_ip` reads, kept even where the hostname finds nothing."""
    machine = FakeSystem(route_address="127.0.0.1", host_addresses=[])
    assert server.lan_ips(sys=machine) == ["127.0.0.1"]


def test_lan_ips_survives_a_hostname_that_does_not_resolve() -> None:
    """An unresolvable hostname is normal on a laptop; the route pick still stands."""
    # `RealSystem.host_addresses` turns the resolver's OSError into no addresses.
    machine = FakeSystem(route_address="192.168.1.20", host_addresses=[])
    assert server.lan_ips(sys=machine) == ["192.168.1.20"]


def test_lan_ips_drops_the_placeholder_when_there_is_no_route() -> None:
    """`lan_ip`'s "<this machine's IP>" is words, not an address: it is not a list entry."""
    machine = FakeSystem(route_address=None, host_addresses=["192.168.1.20"])
    assert server.lan_ips(sys=machine) == ["192.168.1.20"]


def test_lan_ips_keeps_the_order_and_drops_repeats_among_the_host_addresses() -> None:
    machine = FakeSystem(host_addresses=["10.0.0.5", "192.168.1.20", "10.0.0.5"])
    assert server.lan_ips(sys=machine) == ["10.0.0.5", "192.168.1.20"]


def test_env_values_carry_the_context_length_to_the_engine_container() -> None:
    cfg = config.Config(mode="server", context_length=8192)
    assert server.env_values(cfg, existing={}, environ={})["LEPIKA_OLLAMA_CONTEXT_LENGTH"] == "8192"


def test_a_context_length_in_the_shell_wins_as_in_express() -> None:
    """Compose used to take it from the shell by interpolating the bare name; the shell no
    longer reaches compose, so LePika passes it on itself, as `ollama_env` does."""
    cfg = config.Config(mode="server", context_length=8192)
    values = server.env_values(cfg, existing={}, environ={"OLLAMA_CONTEXT_LENGTH": "32768"})
    assert values["LEPIKA_OLLAMA_CONTEXT_LENGTH"] == "32768"


def test_compose_hands_the_context_length_to_the_ollama_service() -> None:
    text = (Path(server.__file__).parent / "stack" / "compose.yml").read_text()
    ollama_block = text.split("\n  ollama:")[1].split("\n  vllm:")[0]
    assert "OLLAMA_CONTEXT_LENGTH: ${LEPIKA_OLLAMA_CONTEXT_LENGTH}" in ollama_block


_COMPOSE = Path(server.__file__).parent / "stack" / "compose.yml"


def _service_environments(text: str) -> dict[str, dict[str, str]]:
    """Each service's `environment:` entries, values as written in the file.

    Enough of YAML for the one file LePika owns: services at two spaces, their keys at
    four, and environment entries at six.
    """
    found: dict[str, dict[str, str]] = {}
    in_services = False
    service = ""
    in_environment = False
    for line in text.splitlines():
        if re.fullmatch(r"[a-z]\S*:.*", line):
            in_services, service, in_environment = line == "services:", "", False
        elif in_services and (top := re.fullmatch(r"  (\w[\w-]*):", line)):
            service, in_environment = top.group(1), False
            found[service] = {}
        elif re.fullmatch(r"    \S.*", line):
            in_environment = service != "" and line.strip() == "environment:"
        elif in_environment and (entry := re.fullmatch(r"      (\w+):(.*)", line)):
            found[service][entry.group(1)] = entry.group(2).strip()
    return found


def test_the_compose_parser_reads_each_services_environment() -> None:
    text = (
        'services:\n  a:\n    image: x\n    environment:\n      K: "1"\n'
        "      E: ${LEPIKA_E}\n    volumes:\n      - v:/v\n  b:\n    environment:\n"
        "      N:\nvolumes:\n  a:\n"
    )
    assert _service_environments(text) == {"a": {"K": '"1"', "E": "${LEPIKA_E}"}, "b": {"N": ""}}


@pytest.mark.parametrize("service", ["openwebui", "ollama", "vllm"])
def test_compose_has_privacy_literals(service: str) -> None:
    """Written into the file, so neither the shell nor .env has a say in them."""
    environment = _service_environments(_COMPOSE.read_text(encoding="utf-8"))[service]
    literals = privacy.compose_literals(service)
    assert literals
    for key, value in literals.items():
        # The plain form is the exact one only for a value with nothing YAML would
        # unescape or compose would interpolate.
        assert not set(value) & set('$"\\'), key
        assert environment.get(key) == f'"{value}"', key


def test_compose_has_no_environment_entry_the_shell_could_fill() -> None:
    """`KEY:` with no value hands a container the variable from compose's own shell."""
    environments = _service_environments(_COMPOSE.read_text(encoding="utf-8"))
    for service, environment in environments.items():
        for key, value in environment.items():
            ours = re.fullmatch(r'"[^"$\\]*"|\$\{LEPIKA_\w+\}', value)
            assert ours, f"{service}.{key}"


def test_compose_interpolates_only_lepika_names() -> None:
    """Compose lets a shell variable override .env when it interpolates; the shell's
    `LEPIKA_*` names are stripped before compose runs, so only LePika's values count."""
    text = _COMPOSE.read_text(encoding="utf-8")
    names = re.findall(r"\$\{([^}]*)\}", text)
    assert names
    assert [n for n in names if not re.fullmatch(r"LEPIKA_\w+", n)] == []
    # `$NAME` without braces interpolates too.
    assert re.findall(r"\$(?!\{)", text) == []


def test_compose_points_both_engine_variables_at_the_one_engine() -> None:
    """The list form wins over the single URL upstream, as in Express mode: a list from
    anywhere else would add engines LePika never chose."""
    openwebui = _service_environments(_COMPOSE.read_text(encoding="utf-8"))["openwebui"]
    assert openwebui["OLLAMA_BASE_URL"] == "${LEPIKA_OLLAMA_BASE_URL}"
    assert openwebui["OLLAMA_BASE_URLS"] == "${LEPIKA_OLLAMA_BASE_URL}"
    assert openwebui["ENABLE_OPENAI_API"] == "${LEPIKA_ENABLE_OPENAI_API}"


def test_every_name_compose_interpolates_is_written_to_env() -> None:
    text = _COMPOSE.read_text(encoding="utf-8")
    values = server.env_values(config.Config(mode="server"), existing={}, environ={})
    assert set(re.findall(r"\$\{([^}]*)\}", text)) <= set(values)


def test_env_values_migrates_old_names(tmp_path: Path) -> None:
    """An .env from before the `LEPIKA_` prefix keeps the user's pins and token."""
    env = tmp_path / ".env"
    env.write_text(
        "OPENWEBUI_IMAGE='custom:tag'\nHF_TOKEN='hf_old'\nWEBUI_PORT='9999'\nMY_NOTE='keep me'\n"
    )
    values = server.env_values(config.Config(mode="server"), stack_env.read_env(env), environ={})
    assert values["LEPIKA_OPENWEBUI_IMAGE"] == "custom:tag"
    assert values["LEPIKA_HF_TOKEN"] == "hf_old"
    # Managed ones are rewritten from config, as before.
    assert values["LEPIKA_WEBUI_PORT"] == "3000"


def test_the_first_write_drops_the_old_names(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("OLLAMA_IMAGE='ollama/ollama:0.11.4'\nOPENAI_API_KEY='none'\nMY_NOTE='x'\n")
    stack_env.write_env(env, {"LEPIKA_WEBUI_PORT": "3000"})
    loaded = stack_env.read_env(env)
    assert loaded["LEPIKA_OLLAMA_IMAGE"] == "ollama/ollama:0.11.4"
    assert loaded["MY_NOTE"] == "x"
    text = env.read_text()
    old = [line for line in text.splitlines() if line.startswith(("OLLAMA_IMAGE=", "OPENAI_"))]
    assert old == []


def test_a_new_name_wins_over_its_old_one(tmp_path: Path) -> None:
    """Both present: the old one is the leftover, wherever it sits in the file."""
    env = tmp_path / ".env"
    env.write_text("LEPIKA_OLLAMA_IMAGE='new'\nOLLAMA_IMAGE='old'\n")
    assert stack_env.read_env(env) == {"LEPIKA_OLLAMA_IMAGE": "new"}


def test_token_prompt_does_not_ask_again_for_a_token_under_the_old_name(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("HF_TOKEN='hf_old'\n")
    fake = FakeUI()
    server.hf_token_prompt(env, sys=FakeSystem(environ={}), ui=fake)
    assert fake.secret_prompts == []


_CADDYFILE = Path(server.__file__).parent / "stack" / "Caddyfile"


def _authed_block() -> list[str]:
    """The lines of the `handle @authed { … }` block, comments and blanks dropped."""
    lines = [line.strip() for line in _CADDYFILE.read_text(encoding="utf-8").splitlines()]
    start = lines.index("handle @authed {")
    block: list[str] = []
    depth = 0
    for line in lines[start:]:
        depth += line.count("{") - line.count("}")
        if line and not line.startswith("#"):
            block.append(line)
        if depth == 0:
            break
    return block


def test_caddyfile_strips_client_authorization() -> None:
    """LePika's key is for Caddy alone: the engine behind it never sees it, nor the
    client's address. The client's header is removed before the proxy runs, because
    inside `header_up` a set always comes before a delete — a `-Authorization` there
    would also remove the engine's key that the next line sets."""
    block = _authed_block()
    proxy = block.index("reverse_proxy {$LEPIKA_UPSTREAM} {")
    assert block.index("request_header -Authorization") < proxy
    proxied = block[proxy:]
    for header in ("X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto"):
        assert f"header_up -{header}" in proxied
    # Quoted: Caddy substitutes `{$…}` before it splits tokens, so `Bearer <key>`
    # would otherwise be two. The defaults are the harmless header `env_values` writes
    # without a key, for a caddy container created before these variables existed.
    header, value = stack_env.UNUSED_AUTH
    line = (
        f'header_up {{$LEPIKA_UPSTREAM_AUTH_HEADER:{header}}} "{{$LEPIKA_UPSTREAM_AUTH:{value}}}"'
    )
    assert line in proxied
    assert not any(line.startswith("header_up -Authorization") for line in block)
    caddy = _service_environments(_COMPOSE.read_text(encoding="utf-8"))["caddy"]
    assert caddy["LEPIKA_UPSTREAM_AUTH_HEADER"] == "${LEPIKA_UPSTREAM_AUTH_HEADER}"
    assert caddy["LEPIKA_UPSTREAM_AUTH"] == "${LEPIKA_UPSTREAM_AUTH}"


def test_caddyfile_says_what_the_engine_never_sees() -> None:
    text = _CADDYFILE.read_text(encoding="utf-8")
    assert "# The engine never sees LePika's key or the client's forwarded address." in text
    assert "learns nothing" not in text


def test_env_values_upstream_auth_only_with_key() -> None:
    keyed = config.Config(
        mode="server",
        engine_managed=False,
        engine_url="http://gpu-box:11435",
        engine_key="k-123",
    )
    values = server.env_values(keyed, existing={}, environ={})
    assert values["LEPIKA_UPSTREAM_AUTH_HEADER"] == "Authorization"
    assert values["LEPIKA_UPSTREAM_AUTH"] == "Bearer k-123"

    # No key: a harmless header Caddy can still parse, and never a bare `Bearer `.
    for cfg in (
        config.Config(mode="server"),
        config.Config(mode="server", engine_managed=False, engine_url="http://gpu-box:11435"),
    ):
        values = server.env_values(cfg, existing={}, environ={})
        assert values["LEPIKA_UPSTREAM_AUTH_HEADER"] == "X-Lepika-Unused"
        assert values["LEPIKA_UPSTREAM_AUTH"] == "-"
        assert not any(value.strip() == "Bearer" for value in values.values())
