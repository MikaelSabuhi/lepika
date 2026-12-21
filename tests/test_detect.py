from __future__ import annotations

import urllib.error
from email.message import Message
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, routes

from lepika import detect, health
from lepika.errors import FriendlyError

_NVIDIA_SMI = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
_DOCKER_INFO = ["docker", "info", "--format", "{{.MemTotal}}"]
# What `gpu_memory_gb` and `docker_memory_gb` ask of `run`: a read with a timeout.
_PROBE_KWARGS = {"check": False, "env": None, "timeout": 15, "log": False, "ok": (0,)}


def _hung(program: str) -> FakeSystem:
    """A `program` that times out, the way `proc.run_logged` reports a wedged one."""
    timeout = FriendlyError(f"{program} timed out.", "Check that it still answers.")
    return FakeSystem(raises={program: timeout})


def test_detect_os_maps_platform_tags() -> None:
    assert detect.detect_os("darwin") == "macos"
    assert detect.detect_os("linux") == "linux"
    assert detect.detect_os("win32") == "windows"
    with pytest.raises(FriendlyError) as exc:
        detect.detect_os("freebsd14")
    assert exc.value.problem == "Unsupported operating system: freebsd14"
    assert exc.value.fix == "LePika supports macOS, Linux, and Windows."


@pytest.mark.parametrize(
    ("platform", "architecture", "os_name", "arch", "gpu"),
    [
        ("darwin", "arm64", "macos", "arm64", "apple"),
        ("linux", "x86_64", "linux", "x86_64", "none"),
        ("win32", "AMD64", "windows", "amd64", "none"),
    ],
)
def test_detect_reads_the_os_and_architecture_from_the_system(
    platform: str, architecture: str, os_name: str, arch: str, gpu: str
) -> None:
    sys = FakeSystem(platform=platform, architecture=architecture)
    info = detect.detect(sys=sys)
    assert (info.os, info.arch, info.gpu) == (os_name, arch, gpu)


def test_detect_gpu_apple_silicon() -> None:
    assert detect.detect_gpu("macos", "arm64", sys=FakeSystem()) == "apple"


def test_detect_gpu_nvidia_via_nvidia_smi() -> None:
    sys = FakeSystem(which={"nvidia-smi": "/usr/bin/nvidia-smi"})
    assert detect.detect_gpu("linux", "x86_64", sys=sys) == "nvidia"


def test_detect_gpu_none() -> None:
    assert detect.detect_gpu("linux", "x86_64", sys=FakeSystem()) == "none"


def test_ram_comes_from_the_system_in_gib() -> None:
    sys = FakeSystem(ram_bytes=32 * 2**30)
    assert detect.detect_ram_gb(sys=sys) == 32.0
    assert sys.ran == []


def test_unknown_memory_is_a_friendly_error() -> None:
    """Guessing 0 GB would silently filter the curated list down to nothing."""
    with pytest.raises(FriendlyError) as exc:
        detect.detect_ram_gb(sys=FakeSystem(ram_bytes=None))
    assert exc.value.problem == "Could not detect system memory."
    # Not `lepika doctor`: it detects memory too, and would fail the same way.
    assert exc.value.fix == (
        "Re-run the command; if it keeps happening, report it at "
        "https://github.com/MikaelSabuhi/lepika/issues."
    )


def test_detect_makes_no_subprocess_call() -> None:
    """Rule 6: detecting the machine starts no process, whatever is installed."""
    sys = FakeSystem(which={"nvidia-smi": "/usr/bin/nvidia-smi"})
    info = detect.detect(sys=sys)
    assert sys.ran == []
    assert sys.called == []
    assert sys.spawned == []
    assert sys.streamed == []
    assert info.ram_gb == 16.0


def test_detect_asks_no_url_and_looks_up_nothing_but_nvidia_smi() -> None:
    """What is installed and what is running can change while a command runs, so each
    reader asks at the moment it needs to; detection reads only fixed facts."""
    sys = FakeSystem(
        which={
            "nvidia-smi": "/usr/bin/nvidia-smi",
            "docker": "/usr/bin/docker",
            "ollama": "/usr/local/bin/ollama",
        }
    )
    info = detect.detect(sys=sys)
    assert sys.requested == []
    assert sys.looked_up == ["nvidia-smi"]
    assert info == detect.Machine(os="linux", arch="x86_64", gpu="nvidia", ram_gb=16.0)


def test_api_up_true_and_false() -> None:
    ok = FakeSystem(urls=routes({"http://x/api/version": FakeResponse(b"{}")}))
    refused = FakeSystem(urls=routes({"http://x/api/version": OSError("refused")}))
    assert health.api_up("http://x", sys=ok) is True
    assert health.api_up("http://x", sys=refused) is False


def test_api_up_sends_bearer_key_when_given() -> None:
    sys = FakeSystem(urls=routes({"http://x/api/version": FakeResponse(b"{}")}))
    assert health.api_up("http://x", key="s3cret", sys=sys) is True
    request = sys.requested[0]
    assert request.full_url == "http://x/api/version"
    assert request.get_header("Authorization") == "Bearer s3cret"


def test_health_probe_key_is_unredirected() -> None:
    """Unredirected, so a 30x answer never carries the key on to another host."""
    sys = FakeSystem(urls=routes({"http://x/api/version": FakeResponse(b"{}")}))
    assert health.api_up("http://x", key="canary-key-123", sys=sys) is True
    request = sys.requested[0]
    sent = request.unredirected_hdrs.get("Authorization") == "Bearer canary-key-123"
    assert sent, "key not sent as an unredirected header"
    assert "Authorization" not in request.headers


def test_api_up_without_key_sends_no_authorization_header() -> None:
    sys = FakeSystem(urls=routes({"http://x/api/version": FakeResponse(b"{}")}))
    assert health.api_up("http://x", sys=sys) is True
    assert sys.requested[0].get_header("Authorization") is None


def test_plan_sentence_mentions_gpu_and_mode() -> None:
    info = detect.Machine(
        os="macos",
        arch="arm64",
        gpu="apple",
        ram_gb=36.0,
    )
    sentence = detect.plan_sentence(info)
    assert "Express" in sentence
    assert "Metal" in sentence


def test_plan_sentence_describes_server_mode() -> None:
    info = detect.Machine("linux", "x86_64", "nvidia", 64.0)
    assert "Server mode" in detect.plan_sentence(info, mode="server")
    assert "docker compose" in detect.plan_sentence(info, mode="server")


def test_plan_sentence_names_the_engine_it_is_given() -> None:
    info = detect.Machine("linux", "x86_64", "nvidia", 64.0)
    assert "OpenWebUI + vLLM" in detect.plan_sentence(info, mode="server", engine="vLLM")
    assert "OpenWebUI + Ollama" in detect.plan_sentence(info, mode="server")


def test_plan_sentence_names_a_remote_engine() -> None:
    info = detect.Machine("linux", "x86_64", "nvidia", 64.0)
    sentence = detect.plan_sentence(info, mode="server", engine="a remote engine")
    assert "OpenWebUI + a remote engine)." in sentence


def _info(gpu: detect.Gpu, ram_gb: float) -> detect.Machine:
    return detect.Machine(
        os="linux",
        arch="x86_64",
        gpu=gpu,
        ram_gb=ram_gb,
    )


def test_gpu_memory_sums_every_nvidia_card_in_gib() -> None:
    """GiB, like RAM and the Metal share: a 16 GB card (16303 MiB) must read as 16,
    not the 17 decimal GB the picker once showed on a card sold as 16."""
    sys = FakeSystem(stdout={"nvidia-smi": "16303\n24576\n"})
    total = detect.gpu_memory_gb(_info("nvidia", 64.0), sys=sys)
    assert total == pytest.approx((16303 + 24576) / 1024)
    assert sys.ran == [_NVIDIA_SMI]
    assert sys.ran_kwargs == [_PROBE_KWARGS]


def test_gpu_memory_is_zero_when_nvidia_smi_fails_or_babbles() -> None:
    nvidia = _info("nvidia", 64.0)
    hung = _hung("nvidia-smi")
    assert detect.gpu_memory_gb(nvidia, sys=hung) == 0.0
    assert hung.ran == [_NVIDIA_SMI]
    babble = FakeSystem(stdout={"nvidia-smi": "NVIDIA-SMI has failed"})
    assert detect.gpu_memory_gb(nvidia, sys=babble) == 0.0
    assert detect.gpu_memory_gb(nvidia, sys=FakeSystem(stdout={"nvidia-smi": ""})) == 0.0


def test_gpu_memory_on_apple_silicon_is_metals_share_of_ram() -> None:
    sys = FakeSystem()
    assert detect.gpu_memory_gb(_info("apple", 16.0), sys=sys) == pytest.approx(16 * 2 / 3)
    assert detect.gpu_memory_gb(_info("apple", 36.0), sys=sys) == pytest.approx(27.0)
    assert detect.gpu_memory_gb(_info("apple", 128.0), sys=sys) == pytest.approx(96.0)
    assert sys.ran == []  # no subprocess on Apple Silicon


def test_gpu_memory_without_a_gpu_is_zero() -> None:
    sys = FakeSystem()
    assert detect.gpu_memory_gb(_info("none", 16.0), sys=sys) == 0.0
    assert sys.ran == []  # no subprocess without a GPU


def test_docker_memory_reads_what_the_engine_container_can_use_in_gib() -> None:
    """Docker Desktop runs containers in a VM with its own, smaller memory."""
    sys = FakeSystem(stdout={"docker info": "8320299008\n"})
    assert detect.docker_memory_gb(sys=sys) == pytest.approx(7.749, abs=0.001)
    assert sys.ran == [_DOCKER_INFO]
    assert sys.ran_kwargs == [_PROBE_KWARGS]


def test_docker_memory_is_zero_when_docker_fails_or_babbles() -> None:
    """Zero means unknown: callers fall back to the machine's own RAM."""
    hung = _hung("docker")
    assert detect.docker_memory_gb(sys=hung) == 0.0
    assert hung.ran == [_DOCKER_INFO]
    babble = FakeSystem(stdout={"docker info": "Cannot connect to the Docker daemon"})
    assert detect.docker_memory_gb(sys=babble) == 0.0
    assert detect.docker_memory_gb(sys=FakeSystem(stdout={"docker info": ""})) == 0.0


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x/api/version", code, "no", Message(), None)


@pytest.mark.parametrize(
    "answer,expected",
    [
        (FakeResponse(b"{}"), "up"),
        (_http_error(401), "refused"),
        (_http_error(403), "refused"),
        (_http_error(502), "down"),
        (OSError("refused"), "down"),
    ],
)
def test_api_answer_tells_a_refused_key_from_a_dead_engine(answer: Any, expected: str) -> None:
    """`lepika connect` asks for a key only when the engine said it wants one."""
    sys = FakeSystem(urls=routes({"http://x/api/version": answer}))
    assert health.api_answer("http://x", sys=sys) == expected
    assert health.api_up("http://x", sys=sys) is (expected == "up")


def test_api_answer_reads_a_url_that_cannot_be_parsed_as_down() -> None:
    assert health.api_answer("http://[::1", sys=FakeSystem()) == "down"
