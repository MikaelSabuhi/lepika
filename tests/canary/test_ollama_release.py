"""Which Ollama release the Linux install script would fetch, asked of the real upstream.

`lepika update` skips the installer when the binary is already that release, so a
change to ollama.com's download redirect would quietly turn every update into a full
reinstall again. This asks the real redirect, exactly as production does.
"""

from __future__ import annotations

import re

import pytest

from lepika import ollama
from lepika.system import RealSystem

pytestmark = pytest.mark.canary


def test_the_latest_ollama_release_resolves_from_its_download_redirect() -> None:
    latest = ollama.latest_linux_release("x86_64", sys=RealSystem())
    assert latest is not None
    assert re.fullmatch(r"\d+\.\d+\.\d+(-rc\d+)?", latest), latest


def test_the_windows_build_and_its_checksum_come_from_one_tagged_release() -> None:
    """The standalone Windows zip LePika installs, and the checksum file it verifies
    against, both published under the tag GitHub's latest alias redirects to."""
    sys = RealSystem()
    asset = "ollama-windows-amd64.zip"
    latest = ollama.latest_release(asset, sys=sys)
    assert latest is not None
    sums = ollama.release_checksums(latest, sys=sys)
    for name in (asset, "ollama-windows-arm64.zip", "ollama-windows-amd64-rocm.zip"):
        assert re.fullmatch(r"[0-9a-f]{64}", sums.get(name, "")), name
