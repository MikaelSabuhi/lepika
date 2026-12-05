"""The one-time offer to turn off the cloud calls of an Ollama LePika did not start."""

from __future__ import annotations

import json
import os
import stat
import sys
import urllib.error
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeResponse, FakeSystem, FakeUI, routes

from lepika import config, ollama_cloud, pids
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import FriendlyError

ENGINE = "http://127.0.0.1:11434"
CLOUD_OFF = FakeResponse(b'{"cloud":{"disabled":true,"source":"config"}}')
CLOUD_ON = FakeResponse(b'{"cloud":{"disabled":false,"source":"none"}}')
QUESTION = (
    "Your Ollama contacts ollama.com every few hours (cloud model suggestions). Turn that off?"
)
DESKTOP_NOTE = (
    "The Ollama desktop app also checks ollama.com for updates every hour; that can't be "
    "turned off — quit it and turn off 'Open at login' to stop it."
)
PENDING_LINE = "Ollama's cloud calls turn off when it next restarts."
# Where `cat` says a file is missing, in the C locale LePika runs it in.
MISSING = "cat: {path}: No such file or directory\n"
# Read before the fixture below swaps it for a temp folder.
INSTALLER_HOME = ollama_cloud.SERVICE_HOME


@pytest.fixture(autouse=True)
def service_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The `ollama` user's home when `getent` can't say: a real folder, so a write
    into it can succeed, and never /usr/share/ollama on the machine running the tests."""
    home = tmp_path / "service-home"
    home.mkdir()
    monkeypatch.setattr(ollama_cloud, "SERVICE_HOME", home)
    return home


def service_json() -> str:
    return str(ollama_cloud.SERVICE_HOME / ".ollama" / "server.json")


def systemd_active() -> dict[str, Any]:
    """`FakeSystem` keywords for an enabled, running ollama.service; fresh each time."""
    return {
        "which": {"systemctl": "/usr/bin/systemctl"},
        "stdout": {"systemctl is-enabled": "enabled\n"},
    }


def user_json() -> Path:
    # The suite points HOME (and USERPROFILE) at a temp dir: never the real one.
    return Path.home() / ".ollama" / "server.json"


def pending() -> Path:
    return Path(os.environ["LEPIKA_HOME"]) / "ollama-cloud.pending"


def info(os_name: str = "linux") -> Machine:
    return Machine(os_name, "x86_64", "none", 16.0)


def machine(cloud: FakeResponse | BaseException = CLOUD_ON, **kwargs: Any) -> FakeSystem:
    """An Ollama answering on the default URL, its cloud calls as `cloud` says."""
    fake = FakeSystem(**kwargs)
    fake.urls = routes({f"{ENGINE}/api/status": cloud})
    return fake


class InstallSpy(FakeSystem):
    """Records what the temp file held, and its mode, while `install` copied it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.installed: list[tuple[str, int]] = []

    def call(self, cmd: Sequence[str], *, env: Any = None) -> int:
        if "install" in cmd:
            tmp = Path(cmd[-2])
            self.installed.append(
                (tmp.read_text(encoding="utf-8"), stat.S_IMODE(tmp.stat().st_mode))
            )
        return super().call(cmd, env=env)


def spy(**kwargs: Any) -> InstallSpy:
    fake = InstallSpy(**kwargs)
    fake.urls = routes({f"{ENGINE}/api/status": CLOUD_ON})
    return fake


def saved_config() -> Config:
    """A config.toml on disk, as every `lepika up` has by the time it starts."""
    cfg = Config()
    config.save(cfg)
    return cfg


# --- merge_disable ---------------------------------------------------------------


def test_merge_disable_keeps_other_keys(tmp_path: Path) -> None:
    path = tmp_path / "server.json"
    path.write_text('{"foo": 1}')
    ollama_cloud.merge_disable(path)
    assert json.loads(path.read_text()) == {"foo": 1, "disable_ollama_cloud": True}


def test_merge_disable_creates_file(tmp_path: Path) -> None:
    path = tmp_path / "home" / ".ollama" / "server.json"
    ollama_cloud.merge_disable(path)
    assert json.loads(path.read_text()) == {"disable_ollama_cloud": True}
    assert [p.name for p in path.parent.iterdir()] == ["server.json"]


def test_merge_disable_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "server.json"
    ollama_cloud.merge_disable(path)
    first = path.read_text()
    ollama_cloud.merge_disable(path)
    assert path.read_text() == first


def test_merge_disable_overrides_a_false(tmp_path: Path) -> None:
    path = tmp_path / "server.json"
    path.write_text('{"disable_ollama_cloud": false}')
    ollama_cloud.merge_disable(path)
    assert json.loads(path.read_text()) == {"disable_ollama_cloud": True}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_merge_disable_keeps_mode(tmp_path: Path) -> None:
    path = tmp_path / "server.json"
    path.write_text("{}")
    path.chmod(0o600)
    ollama_cloud.merge_disable(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_merge_disable_creates_a_file_ollama_can_read(tmp_path: Path) -> None:
    """0644, as Ollama's own app writes it, whatever the umask."""
    path = tmp_path / "server.json"
    old = os.umask(0o077)
    try:
        ollama_cloud.merge_disable(path)
    finally:
        os.umask(old)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_merge_disable_never_overwrites_a_file_it_cannot_read(tmp_path: Path, text: str) -> None:
    path = tmp_path / "server.json"
    path.write_text(text)
    with pytest.raises(FriendlyError) as exc:
        ollama_cloud.merge_disable(path)
    assert exc.value.problem == "Couldn't turn off Ollama's cloud calls."
    assert path.read_text() == text


def test_merge_disable_writes_through_a_symlink(tmp_path: Path) -> None:
    """A server.json kept elsewhere (a dotfiles repo) stays linked, and gets the key."""
    target = tmp_path / "dotfiles" / "server.json"
    target.parent.mkdir()
    target.write_text('{"foo": 1}')
    link = tmp_path / "server.json"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("this Windows account may not create symlinks")
    ollama_cloud.merge_disable(link)
    assert link.is_symlink()
    assert json.loads(target.read_text()) == {"foo": 1, "disable_ollama_cloud": True}
    assert sorted(p.name for p in target.parent.iterdir()) == ["server.json"]


def test_merge_disable_leaves_no_temp_file_beside_a_read_only_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to replace or delete a read-only file, and the temp file took the
    read-only mode of the file it was to replace: it must still be cleaned up."""
    path = tmp_path / "ollama" / "server.json"
    path.parent.mkdir()
    path.write_text("{}")
    path.chmod(stat.S_IREAD)
    real_unlink = Path.unlink

    def windows_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.exists() and not self.stat().st_mode & stat.S_IWRITE:
            raise PermissionError(13, "Access is denied", str(self))
        real_unlink(self, missing_ok=missing_ok)

    def windows_replace(src: object, dst: object) -> None:
        raise PermissionError(13, "Access is denied", str(dst))

    monkeypatch.setattr(Path, "unlink", windows_unlink)
    monkeypatch.setattr(os, "replace", windows_replace)
    with pytest.raises(PermissionError):
        ollama_cloud.merge_disable(path)
    assert [p.name for p in path.parent.iterdir()] == ["server.json"]
    assert path.read_text() == "{}"


# --- server_json_path -------------------------------------------------------------


def test_server_json_path_is_the_users_without_systemd() -> None:
    assert ollama_cloud.server_json_path(sys=FakeSystem()) == (user_json(), False)


def test_server_json_path_is_the_service_users_when_its_unit_is_active() -> None:
    fake = FakeSystem(**systemd_active())
    fake.stdout["getent passwd ollama"] = "ollama:x:998:998::/usr/share/ollama:/bin/false\n"
    path, needs_root = ollama_cloud.server_json_path(sys=fake)
    assert (path.as_posix(), needs_root) == ("/usr/share/ollama/.ollama/server.json", True)
    getent = fake.ran.index(["getent", "passwd", "ollama"])
    assert fake.ran_kwargs[getent]["log"] is False


def test_server_json_path_follows_the_service_users_home() -> None:
    """A packaged Ollama may give its user another home than the official installer's."""
    fake = FakeSystem(**systemd_active())
    fake.stdout["getent passwd ollama"] = "ollama:x:998:998:Ollama:/var/lib/ollama:/sbin/nologin\n"
    path, _needs_root = ollama_cloud.server_json_path(sys=fake)
    assert path.as_posix() == "/var/lib/ollama/.ollama/server.json"


@pytest.mark.parametrize(
    "getent",
    [
        {"missing": {"getent"}},
        {"codes": {"getent": 2}},
        {"stdout": {"getent": "garbled\n"}},
        {"raises": {"getent": FriendlyError("Command timed out after 10s: getent", "Try again")}},
        {"raises": {"getent": UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")}},
    ],
    ids=["no getent", "no such user", "garbled", "timed out", "undecodable"],
)
def test_server_json_path_falls_back_to_the_installers_home(
    getent: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped fallback, not this file's temp folder.
    monkeypatch.setattr(ollama_cloud, "SERVICE_HOME", INSTALLER_HOME)
    kwargs = systemd_active()
    extra = dict(getent)
    kwargs["stdout"] |= extra.pop("stdout", {})
    fake = FakeSystem(**kwargs, **extra)
    path, needs_root = ollama_cloud.server_json_path(sys=fake)
    assert (path.as_posix(), needs_root) == ("/usr/share/ollama/.ollama/server.json", True)


def test_server_json_path_is_the_users_when_the_unit_is_not_running() -> None:
    fake = FakeSystem(
        which={"systemctl": "/usr/bin/systemctl"},
        stdout={"systemctl is-enabled": "disabled\n"},
        codes={"systemctl is-enabled": 1, "systemctl is-active": 3},
    )
    assert ollama_cloud.server_json_path(sys=fake) == (user_json(), False)


# --- offer: when it stays quiet ---------------------------------------------------


def test_offer_skips_owned_engine() -> None:
    """LePika's own engine already runs with OLLAMA_NO_CLOUD=1."""
    pids.record("ollama", 4242)
    fake = machine(stdout={"ps -p 4242": "ollama\n"})
    ui = FakeUI()
    cfg = saved_config()
    assert ollama_cloud.offer(info(), cfg, sys=fake, ui=ui) == cfg
    assert ui.confirmed == []
    assert fake.requested == []


def test_offer_skips_a_remote_engine() -> None:
    fake = FakeSystem()
    ui = FakeUI()
    cfg = Config(engine_managed=False, engine_url="http://gpu-box:11435")
    assert ollama_cloud.offer(info(), cfg, sys=fake, ui=ui) == cfg
    assert fake.requested == []
    assert fake.ran == []


def test_offer_skips_an_engine_url_that_is_not_this_machine() -> None:
    fake = FakeSystem()
    cfg = Config(engine_url="http://10.0.0.7:11434")
    assert ollama_cloud.offer(info(), cfg, sys=fake, ui=FakeUI()) == cfg
    assert fake.requested == []


def test_offer_skips_when_off(capsys: pytest.CaptureFixture[str]) -> None:
    ui = FakeUI()
    cfg = saved_config()
    assert ollama_cloud.offer(info(), cfg, sys=machine(CLOUD_OFF), ui=ui) == cfg
    assert ui.confirmed == []
    assert not user_json().exists()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "answer",
    [
        urllib.error.HTTPError(f"{ENGINE}/api/status", 404, "nf", {}, None),  # type: ignore[arg-type]
        urllib.error.URLError("refused"),
    ],
)
def test_offer_skips_when_the_engine_cannot_say(answer: BaseException) -> None:
    """Too old for `/api/status`, or not answering: doctor is where that is said."""
    ui = FakeUI()
    ollama_cloud.offer(info(), saved_config(), sys=machine(answer), ui=ui)
    assert ui.confirmed == []
    assert not user_json().exists()


def test_offer_skips_declined_path() -> None:
    cfg = Config(ollama_cloud_declined=(str(user_json()),))
    config.save(cfg)
    ui = FakeUI()
    assert ollama_cloud.offer(info(), cfg, sys=machine(), ui=ui) == cfg
    assert ui.confirmed == []


def test_offer_asks_again_for_a_different_ollama() -> None:
    """A decline is for the file it was about: a new systemd service is another Ollama."""
    cfg = Config(ollama_cloud_declined=(str(user_json()),))
    config.save(cfg)
    ui = FakeUI(confirms=[False])
    ollama_cloud.offer(info(), cfg, sys=machine(**systemd_active()), ui=ui)
    assert [q for q, _ in ui.confirmed] == [QUESTION]


def test_offer_never_without_terminal() -> None:
    fake = machine()
    ui = FakeUI(no_terminal=True)
    cfg = saved_config()
    assert ollama_cloud.offer(info(), cfg, sys=fake, ui=ui) == cfg
    assert ui.confirmed == []
    assert not user_json().exists()
    assert config.load() == cfg
    assert fake.called == []


def test_offer_takes_no_answer_from_an_eof_on_a_terminal() -> None:
    """Ctrl-D at the question is neither yes nor no: nothing is written or remembered."""

    def eof(prompt: str, **kwargs: Any) -> bool:
        raise EOFError

    cfg = saved_config()
    assert ollama_cloud.offer(info(), cfg, sys=machine(), ui=FakeUI(confirm_reader=eof)) == cfg
    assert not user_json().exists()
    assert config.load() == cfg


# --- offer: yes and no ------------------------------------------------------------


def test_offer_yes_writes_and_marks_pending(capsys: pytest.CaptureFixture[str]) -> None:
    user_json().parent.mkdir(parents=True)
    user_json().write_text('{"foo": 1}')
    ui = FakeUI(confirms=[True])
    cfg = saved_config()
    assert ollama_cloud.offer(info(), cfg, sys=machine(), ui=ui) == cfg
    assert ui.confirmed == [(QUESTION, {"default": True})]
    assert json.loads(user_json().read_text()) == {"foo": 1, "disable_ollama_cloud": True}
    assert pending().read_text() == str(user_json())
    out = " ".join(capsys.readouterr().out.split())
    assert "Done — it takes effect when Ollama restarts (restart Ollama)." in out


def test_offer_pending_not_reasked(capsys: pytest.CaptureFixture[str]) -> None:
    ollama_cloud.offer(info(), saved_config(), sys=machine(), ui=FakeUI(confirms=[True]))
    capsys.readouterr()
    ui = FakeUI()
    ollama_cloud.offer(info(), config.load(), sys=machine(), ui=ui)
    assert ui.confirmed == []
    assert capsys.readouterr().out.strip() == PENDING_LINE
    assert pending().exists()


def test_offer_pending_line_shows_without_a_terminal_too(
    capsys: pytest.CaptureFixture[str],
) -> None:
    ollama_cloud.offer(info(), saved_config(), sys=machine(), ui=FakeUI(confirms=[True]))
    capsys.readouterr()
    ollama_cloud.offer(info(), config.load(), sys=machine(), ui=FakeUI(no_terminal=True))
    assert capsys.readouterr().out.strip() == PENDING_LINE


def test_offer_clears_pending_once_ollama_says_off() -> None:
    ollama_cloud.offer(info(), saved_config(), sys=machine(), ui=FakeUI(confirms=[True]))
    assert pending().exists()
    ollama_cloud.offer(info(), config.load(), sys=machine(CLOUD_OFF), ui=FakeUI())
    assert not pending().exists()


def test_offer_no_is_remembered() -> None:
    ui = FakeUI(confirms=[False])
    returned = ollama_cloud.offer(info(), saved_config(), sys=machine(), ui=ui)
    assert returned.ollama_cloud_declined == (str(user_json()),)
    assert config.load().ollama_cloud_declined == (str(user_json()),)
    assert not user_json().exists()
    assert not pending().exists()
    again = FakeUI()
    ollama_cloud.offer(info(), config.load(), sys=machine(), ui=again)
    assert again.confirmed == []


def test_offer_desktop_app_disclosed(capsys: pytest.CaptureFixture[str]) -> None:
    shown_first: list[str] = []

    def answer(prompt: str, **kwargs: Any) -> bool:
        shown_first.append(" ".join(capsys.readouterr().out.split()))
        return True

    fake = machine(stdout={"ps -axo": "/Applications/Ollama.app/Contents/MacOS/Ollama\n"})
    ollama_cloud.offer(info("macos"), saved_config(), sys=fake, ui=FakeUI(confirm_reader=answer))
    assert shown_first == [DESKTOP_NOTE]
    out = " ".join(capsys.readouterr().out.split())
    assert "(quit Ollama from the menu bar and open it again)" in out


def test_offer_without_the_desktop_app_says_nothing_of_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = machine(stdout={"ps -axo": "/sbin/launchd\n"})
    ollama_cloud.offer(info("macos"), saved_config(), sys=fake, ui=FakeUI(confirms=[False]))
    assert "desktop app" not in capsys.readouterr().out


def test_a_process_listing_that_times_out_is_no_desktop_app(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A hung `ps` says nothing either way, and never stops `lepika up`."""
    hang = FriendlyError("Command timed out after 20s: ps -axo comm=", "Try again")
    fake = machine(raises={"ps -axo": hang})
    ui = FakeUI(confirms=[True])
    ollama_cloud.offer(info("macos"), saved_config(), sys=fake, ui=ui)
    assert [q for q, _ in ui.confirmed] == [QUESTION]
    out = " ".join(capsys.readouterr().out.split())
    assert "desktop app" not in out
    assert "Done — it takes effect when Ollama restarts (restart Ollama)." in out


# --- the restart line -------------------------------------------------------------


def _done_line(capsys: pytest.CaptureFixture[str]) -> str:
    out = " ".join(capsys.readouterr().out.split())
    start = out.index("Done — ")
    return out[start:]


def test_the_windows_tray_app_is_restarted_from_the_tray(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = machine(stdout={"tasklist": '"ollama app.exe","5120","Console","1","61,440 K"\r\n'})
    ollama_cloud.offer(info("windows"), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert _done_line(capsys) == (
        "Done — it takes effect when Ollama restarts (quit Ollama from the tray and open it again)."
    )


def test_a_brew_service_is_restarted_with_brew(capsys: pytest.CaptureFixture[str]) -> None:
    agents = Path.home() / "Library" / "LaunchAgents"
    agents.mkdir(parents=True)
    (agents / "homebrew.mxcl.ollama.plist").write_text("<plist/>")
    fake = machine(stdout={"ps -axo": "/opt/homebrew/opt/ollama/bin/ollama\n"})
    ollama_cloud.offer(info("macos"), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert _done_line(capsys) == (
        "Done — it takes effect when Ollama restarts (`brew services restart ollama`)."
    )


# --- the systemd service's file, through sudo -------------------------------------


def test_offer_linux_systemd_uses_sudo_install(capsys: pytest.CaptureFixture[str]) -> None:
    fake = spy(**systemd_active())
    fake.stdout["sudo cat"] = '{"foo": 1}\n'
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    cat = fake.ran.index(["sudo", "cat", service_json()])
    assert fake.ran_kwargs[cat]["log"] is False
    assert fake.called[0] == ["sudo", "-v"]
    tmp = fake.called[1][-2]
    assert fake.called[1] == [
        "sudo",
        "install",
        "-o",
        "ollama",
        "-g",
        "ollama",
        "-m",
        "0644",
        "-D",
        tmp,
        service_json(),
    ]
    assert Path(tmp).parent == Path(os.environ["LEPIKA_HOME"])
    assert not Path(tmp).exists(), "the temp file outlived the install"
    [(content, mode)] = fake.installed
    assert json.loads(content) == {"foo": 1, "disable_ollama_cloud": True}
    if sys.platform != "win32":
        assert mode == 0o600
    assert not user_json().exists()
    assert pending().read_text() == str(ollama_cloud.server_json_path(sys=fake)[0])
    assert _done_line(capsys) == (
        "Done — it takes effect when Ollama restarts (`sudo systemctl restart ollama`)."
    )


def test_a_missing_service_file_is_created_through_sudo() -> None:
    fake = spy(**systemd_active(), codes={"sudo cat": 1})
    fake.stderr["sudo cat"] = MISSING.format(path=service_json())
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    [(content, _mode)] = fake.installed
    assert json.loads(content) == {"disable_ollama_cloud": True}


def test_another_files_absence_is_not_the_service_files() -> None:
    """A warning about some other path, and then a `cat` that failed for its own reason:
    the file may hold settings, so it is never written over."""
    fake = spy(**systemd_active(), codes={"sudo cat": 1})
    fake.stderr["sudo cat"] = (
        "sudo: unable to open /etc/sudoers.d/extra: No such file or directory\n"
        f"cat: {service_json()}: Permission denied\n"
    )
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert fake.installed == []
    assert not any("install" in c for c in fake.called)


def test_the_service_file_is_read_in_the_c_locale() -> None:
    """`cat`'s "No such file or directory" is matched as text: never a translation of it.
    The environment is otherwise the default one, with no tokens in it."""
    canary = "canary-token-5d2e"
    fake = spy(**systemd_active(), environ={"PATH": "/usr/bin", "HF_TOKEN": canary})
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    env = fake.ran_kwargs[fake.ran.index(["sudo", "cat", service_json()])]["env"]
    assert env["LC_ALL"] == "C"
    assert env["PATH"] == "/usr/bin"
    leaked = canary in env.values()
    assert not leaked, "canary leaked"


def test_as_root_nothing_goes_through_sudo(capsys: pytest.CaptureFixture[str]) -> None:
    fake = spy(**systemd_active(), euid=0)
    fake.codes["cat"] = 1
    fake.stderr["cat"] = MISSING.format(path=service_json())
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert ["cat", service_json()] in fake.ran
    assert [c[0] for c in fake.called] == ["install"]
    assert "(`systemctl restart ollama`)" in _done_line(capsys)


# --- a yes that can't be carried out never stops `lepika up` ----------------------

# Inside a server.json LePika can't use: it must never reach the log.
CONTENT_CANARY = "canary-server-json-41c7"
FAILED = "Couldn't turn off Ollama's cloud calls."


def _fix(path: str) -> str:
    return f'Add {{"disable_ollama_cloud": true}} to {path} and restart Ollama.'


def _sudo_refused() -> tuple[FakeSystem, str]:
    return spy(**systemd_active(), codes={"sudo -v": 1}), service_json()


def _install_failed() -> tuple[FakeSystem, str]:
    return spy(**systemd_active(), codes={"sudo install": 1}), service_json()


def _service_file_not_json() -> tuple[FakeSystem, str]:
    fake = spy(**systemd_active())
    fake.stdout["sudo cat"] = "{oops " + CONTENT_CANARY
    return fake, service_json()


def _service_file_not_an_object() -> tuple[FakeSystem, str]:
    fake = spy(**systemd_active())
    fake.stdout["sudo cat"] = f'["{CONTENT_CANARY}"]'
    return fake, service_json()


def _cat_fails(stderr: str) -> tuple[FakeSystem, str]:
    fake = spy(**systemd_active(), codes={"sudo cat": 1}, stderr={"sudo cat": stderr})
    return fake, service_json()


def _service_file_unreadable() -> tuple[FakeSystem, str]:
    return _cat_fails(f"cat: {service_json()}: Permission denied\n")


def _sudo_refused_the_read() -> tuple[FakeSystem, str]:
    # `sudo -v` said yes, and then sudo asked again (timestamp_timeout=0) and got no answer.
    return _cat_fails("sudo: a password is required\n")


def _service_file_read_failed_silently() -> tuple[FakeSystem, str]:
    return _cat_fails("")


def _service_home_missing() -> tuple[FakeSystem, str]:
    ollama_cloud.SERVICE_HOME.rmdir()
    return spy(**systemd_active()), service_json()


def _user_file_not_text() -> tuple[FakeSystem, str]:
    user_json().parent.mkdir(parents=True)
    user_json().write_bytes(b"\xff\xfe\x00{" + CONTENT_CANARY.encode())
    return machine(), str(user_json())


def _user_file_not_json() -> tuple[FakeSystem, str]:
    user_json().parent.mkdir(parents=True)
    user_json().write_text("{oops " + CONTENT_CANARY)
    return machine(), str(user_json())


def _user_file_unwritable() -> tuple[FakeSystem, str]:
    user_json().parent.mkdir(parents=True)
    # A folder where the file should be: reading it raises an OSError on every OS.
    user_json().mkdir()
    return machine(), str(user_json())


FAILURES = {
    "sudo refused": _sudo_refused,
    "install failed": _install_failed,
    "service file not JSON": _service_file_not_json,
    "service file not an object": _service_file_not_an_object,
    "service file unreadable": _service_file_unreadable,
    "sudo refused the read": _sudo_refused_the_read,
    "service file read failed silently": _service_file_read_failed_silently,
    "service home missing": _service_home_missing,
    "user file not text": _user_file_not_text,
    "user file not JSON": _user_file_not_json,
    "user file unwritable": _user_file_unwritable,
}


def _start_up(fake: FakeSystem, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Express's start over `fake`, the user answering yes; what it reached."""
    from lepika import ollama, openwebui
    from lepika.express import ExpressBackend

    reached: list[str] = []
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: False)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: bool(reached.append("ui")))
    url = ExpressBackend(sys=fake, ui=FakeUI(confirms=[True])).start(info(), saved_config())
    reached.append(url)
    return reached


def _log_text() -> str:
    from lepika import log, paths

    log_file = paths.logs_dir() / log.LOG_FILE
    return log_file.read_text(encoding="utf-8") if log_file.exists() else ""


@pytest.mark.parametrize("failure", list(FAILURES))
def test_a_yes_that_cannot_be_carried_out_never_stops_up(
    failure: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The reused Ollama answers chats either way: stopping the start protects nothing."""
    fake, path = FAILURES[failure]()
    reached = _start_up(fake, monkeypatch)
    assert reached == ["ui", "http://localhost:3000"]
    out = " ".join(capsys.readouterr().out.split())
    assert out.count(f"{FAILED} {_fix(path)}") == 1
    assert "Done —" not in out
    assert not pending().exists()
    assert config.load().ollama_cloud_declined == ()
    assert list(Path(os.environ["LEPIKA_HOME"]).glob("*.tmp")) == []
    events = [json.loads(line) for line in _log_text().splitlines() if line.strip()]
    assert [e["level"] for e in events if e["event"] == "ollama.cloud.failed"] == ["warning"]
    leaked = CONTENT_CANARY in _log_text()
    assert not leaked, "server.json content reached the log"


def test_after_a_failed_yes_the_question_comes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _path = _install_failed()
    _start_up(fake, monkeypatch)
    ui = FakeUI(confirms=[False])
    ollama_cloud.offer(info(), config.load(), sys=spy(**systemd_active()), ui=ui)
    assert [q for q, _ in ui.confirmed] == [QUESTION]


def test_after_a_refused_sudo_nothing_is_read_or_written() -> None:
    fake = spy(**systemd_active(), codes={"sudo -v": 1})
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert not any(c[:2] == ["sudo", "cat"] for c in fake.ran)
    assert fake.installed == []


@pytest.mark.parametrize(
    "failure",
    [
        "service file not JSON",
        "service file not an object",
        "service file unreadable",
        "sudo refused the read",
        "service file read failed silently",
    ],
)
def test_an_unreadable_service_file_is_never_overwritten(failure: str) -> None:
    """Only `cat`'s own "No such file or directory" means there is nothing to keep."""
    fake, _path = FAILURES[failure]()
    assert isinstance(fake, InstallSpy)
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert fake.installed == []
    assert not any("install" in c for c in fake.called)


def test_a_service_user_without_a_home_gets_no_folders_made_for_it() -> None:
    """`install -D` would make the home and its .ollama, owned by root, and Ollama would
    never read the file there: a "pending" line that never clears. Nothing is asked of
    sudo either."""
    fake, _path = _service_home_missing()
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert not ollama_cloud.SERVICE_HOME.exists()
    assert fake.called == []
    assert not any("cat" in c for c in fake.ran)


@pytest.mark.parametrize("failure", ["user file not text", "user file not JSON"])
def test_an_unreadable_user_file_is_left_untouched(failure: str) -> None:
    fake, _path = FAILURES[failure]()
    before = user_json().read_bytes()
    ollama_cloud.offer(info(), saved_config(), sys=fake, ui=FakeUI(confirms=[True]))
    assert user_json().read_bytes() == before


# --- where `lepika up` makes the offer --------------------------------------------


def test_express_start_offers_after_the_engine_and_before_the_ui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lepika import ollama, openwebui
    from lepika.express import ExpressBackend

    order: list[str] = []
    monkeypatch.setattr(ollama, "ensure_ollama", lambda info, **k: bool(order.append("engine")))

    def ui_starts(cfg: Config, **k: Any) -> bool:
        order.append(f"ui (offer answered: {user_json().exists()})")
        return False

    monkeypatch.setattr(openwebui, "ensure_openwebui", ui_starts)
    ui = FakeUI(confirms=[True])
    ExpressBackend(sys=machine(), ui=ui).start(
        info(), saved_config(), after_engine=lambda: order.append("hook")
    )
    assert order == ["engine", "hook", "ui (offer answered: True)"]
    assert [q for q, _ in ui.confirmed] == [QUESTION]


def test_express_start_never_offers_for_a_remote_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    from lepika import health, openwebui
    from lepika.express import ExpressBackend

    monkeypatch.setattr(health, "check_remote_engine", lambda cfg, **k: None)
    monkeypatch.setattr(openwebui, "ensure_openwebui", lambda cfg, **k: False)
    fake = FakeSystem()
    ui = FakeUI()
    cfg = Config(engine_managed=False, engine_url="http://127.0.0.1:11435")
    ExpressBackend(sys=fake, ui=ui).start(info(), cfg)
    assert ui.confirmed == []
    assert fake.requested == []
