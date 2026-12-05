"""Gated and private GGUF repos: downloaded with the user's token, built over the API.

Ollama cannot pull a repo the Hub keeps closed, so `acquire.fetch_gguf` downloads the
chosen build with `hf download` and builds it with `engine.create_from_gguf` under
the name the user typed — on any engine, remote ones included.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fakes
import pytest
from fakes import FakeBackend, FakeResponse, FakeSystem, FakeUI
from typer.testing import CliRunner

from lepika import cli, config, detect, engine, gguf, hf, log, paths
from lepika.errors import FriendlyError
from lepika.models import ModelRef

runner = CliRunner()
INFO = detect.Machine("linux", "x86_64", "nvidia", 32.0)
REF = "hf.co/o/r-GGUF:Q4_K_M"
GB = 10**9
Q4 = gguf.Build("Q4_K_M", 10 * GB, ("r-Q4_K_M.gguf",))
Q8 = gguf.Build("Q8_0", 20 * GB, ("r-Q8_0.gguf",))
MIX = gguf.Build(
    "Qwen4-35B-A3B-abliterated-Mix-31G", 31 * GB, ("Qwen4-35B-A3B-abliterated-Mix-31G.gguf",)
)
SPLIT = gguf.Build(
    "BF16", 70 * GB, ("BF16/r-BF16-00001-of-00002.gguf", "BF16/r-BF16-00002-of-00002.gguf")
)
LISTING = hf.Preflight(files=("r-Q4_K_M.gguf",), total_bytes=10 * GB, download_bytes=0)


def _plain(output: str) -> str:
    """CLI output with the colour stripped and the wrapping collapsed."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", output).split())


@dataclass
class Gated:
    """A restricted GGUF repo and every effect of installing it, recorded."""

    store: Path
    builds: list[gguf.Build] = field(default_factory=lambda: [Q4, Q8])
    installed: list[tuple[str, int]] = field(default_factory=list)
    create_error: FriendlyError | None = None
    pulled: list[str] = field(default_factory=list)
    downloaded: list[dict[str, Any]] = field(default_factory=list)
    created: list[dict[str, Any]] = field(default_factory=list)
    shown: list[str] = field(default_factory=list)

    def deps(self, *, free: int = 10**12, secrets: tuple[str, ...] = ()) -> Any:
        sys = FakeSystem(environ={"OLLAMA_MODELS": str(self.store)}, free=free)
        fake_ui = FakeUI(secrets=secrets)
        return fakes.deps(sys=sys, ui=fake_ui, machine=INFO, backends=lambda cfg: FakeBackend())


@pytest.fixture()
def gated(monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path) -> Gated:
    """Ollama refuses the pull; the Hub calls the repo restricted and lists GGUF builds
    only to a token (a private repo); the token is the one saved in the config."""
    store = tmp_path / "ollama-store"
    store.mkdir()
    state = Gated(store=store)
    config.save(config.Config(hf_token="hf_saved"))

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        state.pulled.append(ref.raw)
        raise engine.PullRefused(f"Failed to pull model '{ref.raw}': realm host", "Check it.")

    def list_builds(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        if not token:
            raise gguf.Unavailable("401")
        return state.builds

    def download(repo: str, dest: Path, token: str = "", *, files: Any = (), sys: Any) -> None:
        state.downloaded.append({"repo": repo, "dest": dest, "token": token, "files": files})
        # As real `hf download --local-dir` leaves it: the file, its metadata, the
        # lock filelock never unlinks on POSIX, a .gitignore and a CACHEDIR.TAG.
        meta = dest / ".cache" / "huggingface"
        for name in files:
            download = meta / "download"
            for path in (dest / name, download / f"{name}.metadata", download / f"{name}.lock"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"GGUF")
        (meta / ".gitignore").write_text("*")
        (meta / "CACHEDIR.TAG").write_text("Signature: 8a477f597d28d172789f06886806bc55")

    def create(
        url: str, name: str, files: Any, key: str = "", managed: bool = True, **k: Any
    ) -> None:
        assert all(f.is_file() for f in files)
        state.created.append(
            {"url": url, "name": name, "files": list(files), "key": key, "managed": managed}
        )
        if state.create_error is not None:
            raise state.create_error

    monkeypatch.setattr(engine, "pull_model", refuse)
    monkeypatch.setattr(hf, "restricted", lambda repo, token, **k: True)

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if not token:
            raise hf.gated_repo(repo)
        return LISTING

    monkeypatch.setattr(hf, "preflight", preflight)
    monkeypatch.setattr(gguf, "list_builds", list_builds)
    monkeypatch.setattr(hf, "download", download)
    monkeypatch.setattr(engine, "create_from_gguf", create)
    monkeypatch.setattr(engine, "list_models", lambda url, **k: state.installed)
    monkeypatch.setattr(engine, "show", lambda url, name, **k: state.shown.append(name))
    return state


def _add(ref: str, deps: Any) -> Any:
    return runner.invoke(cli.app, ["model", "add", ref], obj=deps)


def test_gated_gguf_installs_with_the_token_under_the_typed_name(
    gated: Gated, isolated_home: Path
) -> None:
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    dest = isolated_home / "hf" / "o" / "r-GGUF"
    assert gated.pulled == [REF]
    assert gated.downloaded == [
        {"repo": "o/r-GGUF", "dest": dest, "token": "hf_saved", "files": ("r-Q4_K_M.gguf",)}
    ]
    assert [c["name"] for c in gated.created] == [REF]
    assert gated.created[0]["files"] == [dest / "r-Q4_K_M.gguf"]
    assert config.load().model == REF
    assert config.load().hf_token == "hf_saved"
    assert "Downloading r-Q4_K_M.gguf (10.0 GB) with your Hugging Face token" in _plain(
        result.output
    )
    assert not dest.exists()  # Ollama holds its own copy now
    assert not dest.parent.exists()  # and the org directory does not linger empty
    assert gated.shown == [REF]  # a managed engine gets the tool-template check


def test_a_successful_install_removes_only_its_own_build(gated: Gated, isolated_home: Path) -> None:
    """Another build's partial download, and a mixed repo's safetensors, stay staged."""
    dest = isolated_home / "hf" / "o" / "r-GGUF"
    meta = dest / ".cache" / "huggingface" / "download"
    meta.mkdir(parents=True)
    siblings = [dest / "r-Q8_0.gguf", dest / "model.safetensors", meta / "r-Q8_0.gguf.metadata"]
    for path in siblings:
        path.write_bytes(b"partial")
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert all(path.is_file() for path in siblings)
    assert not (dest / "r-Q4_K_M.gguf").exists()
    assert not (meta / "r-Q4_K_M.gguf.metadata").exists()


@pytest.mark.parametrize(
    "state", [("r-Q8_0.gguf.metadata", "abc.etag.incomplete"), ("abc.etag.incomplete",)]
)
def test_another_builds_resume_state_keeps_the_cache(
    gated: Gated, isolated_home: Path, state: tuple[str, ...]
) -> None:
    """A partial download resumes from `.cache/huggingface`: only this build's lock goes."""
    dest = isolated_home / "hf" / "o" / "r-GGUF"
    meta = dest / ".cache" / "huggingface"
    (meta / "download").mkdir(parents=True)
    kept = [meta / "download" / name for name in state]
    for path in kept:
        path.write_bytes(b"partial")
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert all(path.is_file() for path in kept)
    assert (meta / "CACHEDIR.TAG").is_file()
    assert (meta / ".gitignore").is_file()
    assert not (meta / "download" / "r-Q4_K_M.gguf.lock").exists()
    assert not (meta / "download" / "r-Q4_K_M.gguf.metadata").exists()
    assert not (dest / "r-Q4_K_M.gguf").exists()


def test_failed_create_keeps_the_staged_file(gated: Gated, isolated_home: Path) -> None:
    gated.create_error = FriendlyError("Ollama could not build it.", "Run it again.")
    result = _add(REF, gated.deps())
    assert result.exit_code != 0
    assert result.exception is gated.create_error
    assert (isolated_home / "hf" / "o" / "r-GGUF" / "r-Q4_K_M.gguf").is_file()
    assert config.load().model == ""


def test_tag_matches_a_file_stem(gated: Gated) -> None:
    gated.builds = [Q4, MIX]
    ref = "hf.co/o/r-GGUF:Qwen4-35B-A3B-abliterated-Mix-31G"
    result = _add(ref, gated.deps())
    assert result.exit_code == 0, result.output
    assert gated.downloaded[0]["files"] == ("Qwen4-35B-A3B-abliterated-Mix-31G.gguf",)
    assert gated.created[0]["name"] == ref


def test_tag_matches_the_quant_whatever_its_case(gated: Gated) -> None:
    result = _add("hf.co/o/r-GGUF:q8_0", gated.deps())
    assert result.exit_code == 0, result.output
    assert gated.downloaded[0]["files"] == ("r-Q8_0.gguf",)
    assert gated.created[0]["name"] == "hf.co/o/r-GGUF:q8_0"


def test_unknown_tag_lists_the_builds(gated: Gated) -> None:
    result = _add("hf.co/o/r-GGUF:Q2_K", gated.deps())
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "'o/r-GGUF' has no GGUF build tagged 'Q2_K'."
    assert result.exception.fix == "Pick one of: Q4_K_M, Q8_0."
    assert gated.downloaded == []


def test_tagless_with_several_builds_asks_to_name_one(gated: Gated) -> None:
    # No token yet: the picker cannot list a private repo, so the ref goes on tagless.
    config.save(config.Config())
    result = _add("hf.co/o/r-GGUF", gated.deps(secrets=("hf_typed",)))
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == "'o/r-GGUF' has several GGUF builds."
    assert result.exception.fix == "Name one: lepika model add hf.co/o/r-GGUF:<Q4_K_M|Q8_0>"
    assert gated.downloaded == []


def test_tagless_with_one_build_takes_it(gated: Gated) -> None:
    gated.builds = [Q4]
    config.save(config.Config())
    result = _add("hf.co/o/r-GGUF", gated.deps(secrets=("hf_typed",)))
    assert result.exit_code == 0, result.output
    assert gated.downloaded[0]["files"] == ("r-Q4_K_M.gguf",)
    assert gated.created[0]["name"] == "hf.co/o/r-GGUF"  # the name as typed
    assert gated.downloaded[0]["token"] == "hf_typed"
    assert config.load() == config.Config(model="hf.co/o/r-GGUF", hf_token="hf_typed")


def test_split_build_is_refused_on_the_token_path(gated: Gated) -> None:
    gated.builds = [Q4, SPLIT]
    result = _add("hf.co/o/r-GGUF:BF16", gated.deps())
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == (
        "'o/r-GGUF' ships this build as split GGUF files, which LePika can't install "
        "from a gated or private repo yet."
    )
    assert result.exception.fix == "Pick an unsplit build of it."
    assert gated.downloaded == []


def test_a_repo_with_no_installable_gguf_build_is_refused(gated: Gated) -> None:
    gated.builds = [gguf.Build("Q4_K_M", 10 * GB)]  # no files: nothing to download
    result = _add(REF, gated.deps())
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert "no GGUF build" in result.exception.problem
    assert gated.downloaded == []


def test_an_unreachable_hub_is_hub_unreachable(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    def offline(repo: str, token: str = "", *, sys: Any) -> list[gguf.Build]:
        raise gguf.Unavailable("offline")

    monkeypatch.setattr(gguf, "list_builds", offline)
    result = _add(REF, gated.deps())
    assert result.exit_code != 0
    assert isinstance(result.exception, hf.HubUnreachable)
    assert result.exception.problem == "Couldn't reach Hugging Face to check 'o/r-GGUF'."


def test_not_enough_disk_refuses_before_downloading(gated: Gated) -> None:
    """Express keeps the download and Ollama's copy (x2.2); a remote engine only the
    download, on this machine (x1.1)."""
    free = 15 * GB  # Q4 is 10 GB
    result = _add(REF, gated.deps(free=free))
    assert result.exit_code != 0
    assert isinstance(result.exception, FriendlyError)
    assert result.exception.problem == (
        "Not enough disk: o/r-GGUF needs ~22.0 GB free (15.0 GB available)."
    )
    assert gated.downloaded == []

    config.save(
        config.Config(hf_token="hf_saved", engine_managed=False, engine_url="http://gpu-box:11435")
    )
    result = _add(REF, gated.deps(free=free))
    assert result.exit_code == 0, result.output
    assert len(gated.downloaded) == 1


def test_remote_engine_says_tools_were_not_checked(gated: Gated) -> None:
    config.save(
        config.Config(
            hf_token="hf_saved",
            engine_managed=False,
            engine_url="http://gpu-box:11435",
            engine_key="k",
        )
    )
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert f"✓ {REF} ready (tool support not checked on a remote engine)." in _plain(result.output)
    assert gated.shown == []
    assert gated.created[0]["url"] == "http://gpu-box:11435"
    assert gated.created[0]["key"] == "k"
    assert gated.created[0]["managed"] is False


def test_an_engine_that_cannot_list_its_models_keeps_ollamas_refusal(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asking what is installed is only a shortcut: its failure reads as "not
    installed", and the refusal that started it is what the user hears of."""

    def unlisted(url: str, **k: Any) -> list[tuple[str, int]]:
        raise FriendlyError("The engine stopped answering.", "Run `lepika doctor`.")

    monkeypatch.setattr(engine, "list_models", unlisted)
    monkeypatch.setattr(hf, "restricted", lambda repo, token, **k: False)
    result = _add(REF, gated.deps())
    assert isinstance(result.exception, engine.PullRefused)
    assert "realm host" in result.exception.problem


def test_already_installed_is_not_downloaded_again(gated: Gated) -> None:
    gated.installed = [("hf.co/o/r-gguf:Q4_K_M", 10 * GB)]
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert "already" in _plain(result.output)
    assert gated.downloaded == []
    assert gated.created == []
    assert config.load().model == REF


def test_a_mixed_gguf_and_safetensors_repo_takes_the_token_path(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    mixed = hf.Preflight(
        files=("config.json", "model.safetensors", "r-Q4_K_M.gguf"),
        total_bytes=20 * GB,
        download_bytes=10 * GB,
    )

    def preflight(repo: str, token: str = "", **k: Any) -> hf.Preflight:
        if not token:
            raise hf.gated_repo(repo)
        return mixed

    monkeypatch.setattr(hf, "preflight", preflight)
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert [c["name"] for c in gated.created] == [REF]


def test_check_disk_counts_the_store_only_when_asked(isolated_home: Path, tmp_path: Path) -> None:
    from lepika import acquire

    store = tmp_path / "store"
    store.mkdir()
    sizes = {paths.lepika_home(): 100 * GB, store: 1 * GB}

    class Disks(FakeSystem):
        def disk_free(self, path: Path) -> int:
            return sizes[path]

    sys = Disks(environ={"OLLAMA_MODELS": str(store)})
    acquire._check_disk(10 * GB, "o/r", store=False, sys=sys)
    with pytest.raises(FriendlyError) as exc:
        acquire._check_disk(10 * GB, "o/r", store=True, sys=sys)
    assert exc.value.problem == "Not enough disk: o/r needs ~10.0 GB free (1.0 GB available)."
    assert exc.value.fix == "Free some space or pick a smaller model."


# The token never leaves the child's environment and the Hub's Authorization header.

CANARY = "hf_SECRET_canary_123"
GGUF_BYTES = b"GGUF\x03\x00\x00\x00 canary weights"
DIGEST = hashlib.sha256(GGUF_BYTES).hexdigest()
ENGINE = "http://127.0.0.1:11434"
MODEL_API = "https://huggingface.co/api/models/o/r-GGUF"
HF_LISTING = json.dumps([{"file": "r-Q4_K_M.gguf", "size": "40"}])


WHOAMI = "https://huggingface.co/api/whoami-v2"
WEIGHTS = "https://huggingface.co/o/r-GGUF/resolve/main/r-Q4_K_M.gguf"
DRY_RUN = "uv tool run --python 3.12 --from huggingface_hub hf download o/r-GGUF --dry-run"


def _hub_and_engine(
    create: Callable[[], Any], listing_error: int | None = None, hub: dict[str, int] | None = None
) -> Callable[[urllib.request.Request], Any]:
    """The Hub (anonymous metadata, the token's file list) and an empty Ollama.

    `listing_error`: the HTTP status the token's file list fails with instead.
    `hub`: the status whoami-v2 or the weights' HEAD answer, for a failed preflight.
    """

    def answer(request: urllib.request.Request) -> Any:
        url, method = request.full_url, request.get_method()
        if url in (hub or {}):
            status = (hub or {})[url]
            if status >= 400:
                raise urllib.error.HTTPError(url, status, "refused", {}, None)  # type: ignore[arg-type]
            return FakeResponse(b"{}", status=status)
        if url == MODEL_API:
            siblings = [{"rfilename": "r-Q4_K_M.gguf"}]
            payload = {"gated": "manual", "private": False, "siblings": siblings}
            return FakeResponse(json.dumps(payload).encode())
        if url == f"{MODEL_API}?blobs=true":
            if listing_error is not None:
                raise urllib.error.HTTPError(url, listing_error, "refused", {}, None)  # type: ignore[arg-type]
            siblings = [{"rfilename": "r-Q4_K_M.gguf", "size": len(GGUF_BYTES)}]
            return FakeResponse(json.dumps({"siblings": siblings}).encode())
        if url == f"{ENGINE}/api/tags":
            return FakeResponse(b'{"models": []}')
        if url == f"{ENGINE}/api/blobs/sha256:{DIGEST}" and method == "HEAD":
            raise urllib.error.HTTPError(url, 404, "absent", {}, None)  # type: ignore[arg-type]
        if url == f"{ENGINE}/api/blobs/sha256:{DIGEST}" and method == "POST":
            b"".join(iter(lambda: request.data.read(8192), b""))  # type: ignore[union-attr]
            return FakeResponse(status=201)
        if url == f"{ENGINE}/api/create":
            return create()
        raise AssertionError(f"unexpected {method} {url}")

    return answer


def _write_build(cmd: list[str], cwd: Path | None) -> None:
    """What `hf download … --local-dir <dest>` leaves behind."""
    if "download" in cmd and "--dry-run" not in cmd:
        dest = Path(cmd[cmd.index("--local-dir") + 1])
        (dest / "r-Q4_K_M.gguf").write_bytes(GGUF_BYTES)


def _exception_text(exc: BaseException | None) -> str:
    """Every message along the exception's chain, as a user or a traceback shows it."""
    parts: list[str] = []
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts += [str(exc), repr(exc)]
        if isinstance(exc, FriendlyError):
            parts += [exc.problem, exc.fix]
        exc = exc.__cause__ or exc.__context__
    return "\n".join(parts)


class _GatedHub(FakeSystem):
    """`hf download --dry-run` fails without a token, as it does on a gated repo:
    every file it HEADs answers 401 to an anonymous request."""

    def run(self, cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        result = super().run(cmd, **kwargs)
        env = kwargs.get("env") or {}
        if "--dry-run" in cmd and not env.get("HF_TOKEN"):
            return subprocess.CompletedProcess(result.args, 1, stdout="", stderr="401")
        return result


def _run_with_canary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    stream: tuple[int, str] = (0, ""),
    create: Callable[[], Any] = lambda: FakeResponse(b'{"status":"success"}\n'),
    listing_error: int | None = None,
    hub: dict[str, int] | None = None,
    environ: dict[str, str] | None = None,
    secrets: tuple[str, ...] = (),
    saved: str = CANARY,
) -> tuple[Any, FakeSystem, FakeUI]:
    """`model add` through the real Hub, `hf` and engine code, over a FakeSystem.

    `hf` lists the repo only to a token, as it does a gated one. A `hub` fails the
    token's `hf` listing too, so the Hub's answers say why. `saved`: the token in
    config.toml.
    """
    store = tmp_path / "ollama-store"
    store.mkdir()
    config.save(config.Config(hf_token=saved))

    def refuse(url: str, ref: ModelRef, **k: Any) -> None:
        raise engine.PullRefused(f"Failed to pull model '{ref.raw}': realm host", "Check it.")

    monkeypatch.setattr(engine, "pull_model", refuse)
    monkeypatch.setattr(engine, "show", lambda url, name, **k: None)
    sys = _GatedHub(
        environ={"OLLAMA_MODELS": str(store), **(environ or {})},
        urls=_hub_and_engine(create, listing_error, hub),
        stdout={"uv tool run --python 3.12 --from huggingface_hub hf download": HF_LISTING},
        codes={DRY_RUN: 1} if hub else {},
        stream=stream,
        while_streaming=_write_build,
    )
    fake_ui = FakeUI(secrets=secrets)
    deps = fakes.deps(sys=sys, ui=fake_ui, machine=INFO, backends=lambda cfg: FakeBackend())
    return _add(REF, deps), sys, fake_ui


def _scrub(text: str) -> str:
    """`text` with the token masked: what a failing check may print."""
    return text.replace(CANARY, "***")


def _assert_succeeded(result: Any) -> None:
    ok = result.exit_code == 0
    assert ok, _scrub(result.output)


def _assert_failed_with(result: Any, kind: type[BaseException], problem: str = "") -> None:
    """The command failed with `kind` (and, given one, a problem containing `problem`).

    Checked as booleans: the exception's text is printed only with the token masked.
    """
    exc = result.exception
    failed = result.exit_code != 0 and isinstance(exc, kind)
    assert failed, _scrub(f"{type(exc).__name__}: {exc}")
    said = problem in exc.problem if isinstance(exc, FriendlyError) else not problem
    assert said, _scrub(str(exc))


def _assert_no_leak(
    result: Any,
    sys: FakeSystem,
    fake_ui: FakeUI,
    *,
    downloaded: bool = True,
    bearer_on: tuple[str, ...] = (f"{MODEL_API}?blobs=true",),
) -> None:
    # Every check is computed before its `assert`: pytest's assertion rewriting prints
    # the operands of a failing assert, so an operand holding the token would print it.
    shown = CANARY in result.output or CANARY in _exception_text(result.exception)
    assert not shown, "the token was printed"
    labelled = CANARY in "\n".join(fake_ui.progress_labels)
    assert not labelled, "the token reached a progress label"
    argvs = [*sys.ran, *sys.called, *(cmd for cmd, _kw in sys.streamed)]
    in_argv = any(CANARY in " ".join(argv) for argv in argvs)
    assert not in_argv, "the token reached a command line"
    for request in sys.requested:
        body = request.data.decode("utf-8", "replace") if isinstance(request.data, bytes) else ""
        # `headers` are the ones urllib copies onto a redirect, to any host.
        in_request = (
            CANARY in request.full_url
            or CANARY in json.dumps(dict(request.headers))
            or CANARY in body
        )
        assert not in_request, "the token reached a URL, a redirected header or a body"
        if urllib.parse.urlsplit(request.full_url).hostname != "huggingface.co":
            # The engine, local or remote, never sees the token in any header.
            to_engine = CANARY in json.dumps(request.unredirected_hdrs)
            assert not to_engine, "the engine was sent the token"
    log_file = paths.logs_dir() / log.LOG_FILE
    log_text = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
    # A run that downloaded did log: an empty file would prove nothing there.
    assert bool(log_text) or not downloaded
    logged = CANARY in log_text
    assert not logged, "the token reached lepika.log"
    # And it was used: in the child's environment, and the Hub's unredirected header.
    downloads = [kw for cmd, kw in sys.streamed if "download" in cmd]
    with_token = all(kw["env"].get("HF_TOKEN") == CANARY for kw in downloads)
    assert with_token, "a download ran without the token"
    # Counted before the assert: the operands would print each child's environment.
    ran_download = bool(downloads)
    assert ran_download is downloaded
    listings = [kw for cmd, kw in zip(sys.ran, sys.ran_kwargs, strict=True) if "hf" in cmd]
    listed_twice = len(listings) >= 2
    assert listed_twice, "the repo was not listed anonymously, then with the token"
    # The repo was listed anonymously first; the token went only to the retry.
    first = listings[0]["env"]
    anonymous = "HF_TOKEN" not in first and first.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
    assert anonymous, "the first listing was not anonymous"
    retried = all(kw["env"].get("HF_TOKEN") == CANARY for kw in listings[1:])
    assert retried, "a listing after the refusal ran without the token"
    for url in bearer_on:
        sent = next(r for r in sys.requested if r.full_url == url)
        carried = sent.unredirected_hdrs.get("Authorization") == f"Bearer {CANARY}"
        assert carried, f"{url} was not sent the token"


def test_the_token_never_leaks_on_a_successful_install(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path
) -> None:
    result, sys, fake_ui = _run_with_canary(monkeypatch, tmp_path)
    _assert_succeeded(result)
    assert config.load().model == REF
    assert not (isolated_home / "hf" / "o").exists()  # nothing staged is left behind
    _assert_no_leak(result, sys, fake_ui)


def test_the_token_never_leaks_when_the_download_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path
) -> None:
    result, sys, fake_ui = _run_with_canary(monkeypatch, tmp_path, stream=(1, f"401 {CANARY}"))
    _assert_failed_with(result, FriendlyError, "Download of 'o/r-GGUF' failed.")
    _assert_no_leak(result, sys, fake_ui)


def test_the_token_never_leaks_when_the_create_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path
) -> None:
    result, sys, fake_ui = _run_with_canary(
        monkeypatch, tmp_path, create=lambda: FakeResponse(b'{"error":"invalid file magic"}\n')
    )
    _assert_failed_with(result, FriendlyError, "invalid file magic")
    _assert_no_leak(result, sys, fake_ui)


@pytest.mark.parametrize("status", [401, 500])
def test_the_token_never_leaks_when_the_listing_fails(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path, status: int
) -> None:
    """A Hub that refuses the token's listing is unreachable, and says nothing more."""
    result, sys, fake_ui = _run_with_canary(monkeypatch, tmp_path, listing_error=status)
    _assert_failed_with(result, hf.HubUnreachable)
    from_listing = isinstance(result.exception.__cause__, gguf.Unavailable)
    assert from_listing, "the failure did not come from the build listing"
    _assert_no_leak(result, sys, fake_ui, downloaded=False)


@pytest.mark.parametrize(
    ("hub", "in_shell", "presses_enter", "error", "bearer_on"),
    [
        # The saved token is rejected; the user presses Enter at the prompt.
        ({WHOAMI: 401}, False, True, "Hugging Face rejected the token.", (WHOAMI,)),
        (
            {WHOAMI: 200, WEIGHTS: 403},
            False,
            False,
            "Your Hugging Face token can't download 'o/r-GGUF' yet — its licence isn't accepted.",
            (WHOAMI, WEIGHTS),
        ),
        ({WHOAMI: 401}, True, False, "Hugging Face rejected the token in HF_TOKEN.", (WHOAMI,)),
    ],
    ids=["token-rejected", "licence-not-accepted", "hf-token-rejected"],
)
def test_the_token_never_leaks_when_the_preflight_fails(
    monkeypatch: pytest.MonkeyPatch,
    isolated_home: Path,
    tmp_path: Path,
    hub: dict[str, int],
    in_shell: bool,
    presses_enter: bool,
    error: str,
    bearer_on: tuple[str, ...],
) -> None:
    # Built here, not in the parameters: pytest prints a failing test's arguments.
    environ = {"HF_TOKEN": CANARY} if in_shell else {}
    secrets = ("",) if presses_enter else ()
    result, sys, fake_ui = _run_with_canary(
        monkeypatch, tmp_path, hub=hub, environ=environ, secrets=secrets
    )
    _assert_failed_with(result, FriendlyError, error)
    exact = result.exception.problem == error
    assert exact, _scrub(result.exception.problem)
    in_fix = CANARY in result.exception.fix
    assert not in_fix, "the token reached the fix line"
    _assert_no_leak(result, sys, fake_ui, downloaded=False, bearer_on=bearer_on)


def test_gated_repo_uses_token_after_anonymous_refusal(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path
) -> None:
    result, sys, fake_ui = _run_with_canary(monkeypatch, tmp_path)
    _assert_succeeded(result)
    dry_runs = [
        kw["env"].get("HF_TOKEN") == CANARY
        for cmd, kw in zip(sys.ran, sys.ran_kwargs, strict=True)
        if "--dry-run" in cmd
    ]
    assert dry_runs == [False, True]
    # Every question asked of the model API before the refusal went without a token.
    metadata = [bool(r.unredirected_hdrs.get("Authorization")) for r in sys.requested]
    first_bearer = metadata.index(True)
    asked_before = [r.full_url for r in sys.requested[:first_bearer]]
    assert asked_before and set(asked_before) <= {MODEL_API, f"{ENGINE}/api/tags"}
    _assert_no_leak(result, sys, fake_ui)


def test_the_hf_login_token_opens_a_gated_repo_after_an_anonymous_refusal(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path, tmp_path: Path
) -> None:
    """Someone who only ran `hf auth login` keeps their gated repos, and nothing else."""
    hf_home = tmp_path / "hf-home"
    hf_home.mkdir()
    (hf_home / "token").write_text(f"{CANARY}\n", encoding="utf-8")
    result, sys, fake_ui = _run_with_canary(
        monkeypatch, tmp_path, saved="", environ={"HF_HOME": str(hf_home)}
    )
    _assert_succeeded(result)
    assert fake_ui.secret_prompts == []
    _assert_no_leak(result, sys, fake_ui)
    # The login file stays the user's: nothing copies it into LePika's own config.
    copied = CANARY in config.config_path().read_text(encoding="utf-8")
    assert not copied, "the login token was copied into config.toml"


PUBLIC = "o/public"
PUBLIC_LISTING = json.dumps(
    [{"file": "config.json", "size": "1.0K"}, {"file": "model.safetensors", "size": "4.0G"}]
)


def test_public_preflight_and_download_are_anonymous(
    monkeypatch: pytest.MonkeyPatch, isolated_home: Path
) -> None:
    from lepika import acquire, mlx, models

    monkeypatch.setattr(engine, "list_models", lambda url, **k: [])
    monkeypatch.setattr(mlx, "ensure_mlx", lambda info, **k: None)
    imported: list[str] = []
    monkeypatch.setattr(engine, "import_model", lambda url, name, src, **k: imported.append(name))
    sys = FakeSystem(
        environ={"HF_TOKEN": CANARY},
        stdout={"uv tool run --python 3.12 --from huggingface_hub hf download": PUBLIC_LISTING},
    )
    cfg = config.Config(hf_token=CANARY)
    fake_ui = FakeUI(confirm_reader=lambda q, **k: True)
    _now, served = acquire.import_repo(
        INFO, cfg, models.parse_model_ref(PUBLIC), sys=sys, ui=fake_ui
    )
    assert served == PUBLIC
    assert imported == [PUBLIC]
    envs = [kw["env"] for cmd, kw in zip(sys.ran, sys.ran_kwargs, strict=True) if "hf" in cmd]
    envs += [kw["env"] for cmd, kw in sys.streamed if "hf" in cmd]
    three = len(envs) == 3  # the listing, config.json, the download
    assert three, "expected three hf children"
    anonymous = all(
        "HF_TOKEN" not in env and env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1" for env in envs
    )
    assert anonymous, "a public repo's listing or download carried the token"
    # A listing that worked asks the Hub nothing more.
    assert sys.requested == []


def test_installed_model_makes_no_hub_request(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ollama refusing an `hf.co/…` pull it already holds is no reason to ask the Hub."""
    gated.installed = [("hf.co/o/r-gguf:Q4_K_M", 10 * GB)]
    probed: list[str] = []

    def probe(name: str) -> Callable[..., Any]:
        def record(*a: Any, **k: Any) -> Any:
            probed.append(name)
            raise AssertionError(f"{name} asked the Hub")

        return record

    monkeypatch.setattr(hf, "restricted", probe("restricted"))
    monkeypatch.setattr(hf, "preflight", probe("preflight"))
    monkeypatch.setattr(gguf, "list_builds", probe("list_builds"))
    deps = gated.deps()
    result = _add(REF, deps)
    assert result.exit_code == 0, result.output
    assert "already installed" in _plain(result.output)
    assert probed == []
    hub = [r.full_url for r in deps.sys.requested if "huggingface.co" in r.full_url]
    assert hub == []
    assert gated.downloaded == []
    assert config.load().model == REF


def test_an_anonymously_readable_restricted_repo_downloads_without_a_token(
    gated: Gated, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The anonymous listing worked, so the download goes without a token too, and
    says nothing about one."""
    monkeypatch.setattr(hf, "preflight", lambda repo, token="", **k: LISTING)
    monkeypatch.setattr(gguf, "list_builds", lambda repo, token="", **k: gated.builds)
    result = _add(REF, gated.deps())
    assert result.exit_code == 0, result.output
    assert [d["token"] for d in gated.downloaded] == [""]
    out = _plain(result.output)
    assert "Downloading r-Q4_K_M.gguf (10.0 GB)…" in out
    assert "token" not in out
