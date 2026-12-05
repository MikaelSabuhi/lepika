from __future__ import annotations

import getpass
import inspect
import io
import itertools
import sys
import warnings
from typing import Any

import pytest
from fakes import FakeUI, UnansweredQuestion
from rich.progress import Progress

from lepika import ui
from lepika.errors import FriendlyError
from lepika.ui import UI, NoTerminal, _SpeedColumn


def _no_terminal(*a: Any, **k: Any) -> Any:
    raise EOFError("stdin is not a terminal")


def test_ask_returns_the_default_when_there_is_no_terminal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert UI(reader=_no_terminal).ask("Pick 1 or 2", default="1") == "1"
    assert "No terminal to ask — using 1." in capsys.readouterr().out


def test_ask_without_a_default_raises_no_terminal() -> None:
    with pytest.raises(NoTerminal) as exc:
        UI(reader=_no_terminal).ask("Pick a model")
    assert isinstance(exc.value, FriendlyError)
    assert "“Pick a model” needs an answer" in exc.value.problem
    assert "interactive terminal" in exc.value.fix


def test_ask_with_an_empty_default_and_no_terminal_skips(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert UI(reader=_no_terminal).ask("Name", default="") == ""
    assert "No terminal to ask — skipping." in capsys.readouterr().out


def test_ask_has_no_password_mode() -> None:
    """A secret goes through `ask_secret`, never a prompt that can echo or read a pipe."""
    assert "password" not in inspect.signature(UI.ask).parameters


def test_ask_passes_rich_keywords_through() -> None:
    seen: list[dict[str, Any]] = []

    def reader(prompt: str, **kwargs: Any) -> str:
        seen.append(kwargs)
        return "answer"

    assert UI(reader=reader).ask("Q", default="d") == "answer"
    assert UI(reader=reader).ask("Q") == "answer"
    assert seen[0] == {"default": "d"}
    assert seen[1] == {}


def test_confirm_default_and_no_default(capsys: pytest.CaptureFixture[str]) -> None:
    assert UI(confirm_reader=_no_terminal).confirm("Go?", default=True) is True
    assert UI(confirm_reader=_no_terminal).confirm("Go?", default=False) is False
    assert UI(confirm_reader=lambda q, **k: True).confirm("Go?") is True
    with pytest.raises(NoTerminal):
        UI(confirm_reader=_no_terminal).confirm("Go?")


def test_require_terminal_raises_even_with_a_default(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(NoTerminal):
        UI(reader=_no_terminal).ask("Pick", default="1", require_terminal=True)
    with pytest.raises(NoTerminal):
        UI(confirm_reader=_no_terminal).confirm("Go?", default=False, require_terminal=True)
    assert "No terminal to ask" not in capsys.readouterr().out


def test_require_terminal_still_hands_the_default_to_the_reader() -> None:
    seen: list[dict[str, Any]] = []

    def reader(prompt: str, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return kwargs["default"]  # what rich returns for a bare Enter

    ui = UI(reader=reader, confirm_reader=reader)
    assert ui.ask("Pick", default="2", require_terminal=True) == "2"
    assert ui.confirm("Go?", default=False, require_terminal=True) is False
    assert seen == [{"default": "2"}, {"default": False}]


def test_without_a_reader_rich_is_looked_up_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A UI built before a test patches rich still reaches the patch."""
    ui = UI()
    monkeypatch.setattr("rich.prompt.Prompt.ask", lambda prompt, **k: "typed")
    monkeypatch.setattr("rich.prompt.Confirm.ask", lambda prompt, **k: True)
    assert ui.ask("Q") == "typed"
    assert ui.confirm("Go?") is True


def test_say_reaches_stdout_and_say_error_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    UI().say("[green]shown[/green]")
    UI().say_error("[red]went wrong[/red]")
    captured = capsys.readouterr()
    assert captured.out == "shown\n"
    assert captured.err == "went wrong\n"


def test_say_forwards_markup_and_soft_wrap(capsys: pytest.CaptureFixture[str]) -> None:
    long = " ".join(["word"] * 60)  # wider than any console rich assumes off a terminal
    UI().say("[bold]literal[/bold]", markup=False)
    UI().say(long, soft_wrap=True)
    out = capsys.readouterr().out
    assert out == f"[bold]literal[/bold]\n{long}\n"


def test_fake_ui_raises_unanswered_question_when_nothing_was_scripted() -> None:
    with pytest.raises(UnansweredQuestion):
        FakeUI().ask("Pick a model")
    with pytest.raises(UnansweredQuestion):
        FakeUI().confirm("Go?", default=False)


def test_unanswered_question_is_never_read_as_no_terminal() -> None:
    """An EOF would be taken as "no terminal, use the default" and pass the test."""
    assert not issubclass(UnansweredQuestion, Exception)
    with pytest.raises(UnansweredQuestion):
        FakeUI().ask("Pick 1 or 2", default="1")


def test_fake_ui_answers_in_order_and_records_what_was_asked() -> None:
    fake = FakeUI(answers=["2", " qwen3:8b "], confirms=[True])
    assert fake.ask("Pick 1 or 2", default="1", require_terminal=True) == "2"
    assert fake.ask("Pick a model") == " qwen3:8b "
    assert fake.confirm("Go?", default=False) is True
    assert fake.asked == [("Pick 1 or 2", {"default": "1"}), ("Pick a model", {})]
    assert fake.confirmed == [("Go?", {"default": False})]
    with pytest.raises(UnansweredQuestion):
        fake.ask("One more?")


def test_fake_ui_without_a_terminal_follows_the_real_policy(
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeUI(no_terminal=True)
    assert fake.ask("Pick 1 or 2", default="1") == "1"
    assert "No terminal to ask — using 1." in capsys.readouterr().out
    with pytest.raises(NoTerminal):
        fake.confirm("Go?", default=False, require_terminal=True)


def test_fake_ui_hands_questions_to_a_callers_reader() -> None:
    fake = FakeUI(reader=lambda prompt, **k: prompt.upper(), confirm_reader=lambda q, **k: False)
    assert fake.ask("abc") == "ABC"
    assert fake.confirm("Go?") is False
    assert fake.asked == [("abc", {})]
    assert fake.confirmed == [("Go?", {})]


def test_fake_ui_progress_records_instead_of_drawing(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeUI()
    with fake.progress("qwen3:8b") as report:
        report(0, 100)
        report(100, 100)
    assert fake.progress_labels == ["qwen3:8b"]
    assert fake.reports == [(0, 100), (100, 100)]
    assert capsys.readouterr().out == ""


def test_the_pull_bar_is_disabled_when_stdout_is_not_a_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-tty run got one frozen '0/549 bytes' line; the JSON log is the record."""
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    with UI().progress("q:1b") as report:
        report(40, 100)
    assert out.getvalue() == ""


def test_speed_column_is_blank_until_a_speed_is_known() -> None:
    """A cached model completes in one event; rich would print '489/489 bytes ?'."""
    bar = Progress(disable=True)
    task_id = bar.add_task("q:1b", total=None)
    bar.update(task_id, completed=489, total=489)
    assert _SpeedColumn().render(bar.tasks[0]).plain == ""


def test_speed_column_shows_a_rate_once_bytes_flow() -> None:
    clock = itertools.count(0.0, 0.5)
    bar = Progress(disable=True, get_time=lambda: next(clock))
    task_id = bar.add_task("q:1b", total=1000)
    bar.update(task_id, completed=100)
    bar.update(task_id, completed=300)
    assert _SpeedColumn().render(bar.tasks[0]).plain.endswith("/s")


# --- hidden prompts ----------------------------------------------------------------


def test_ask_secret_returns_the_stripped_answer_and_hands_over_the_prompt() -> None:
    seen: list[str] = []
    answer = UI(secret_reader=lambda p: seen.append(p) or "  hf_x \n").ask_secret("Token")
    assert answer == "hf_x"
    assert seen == ["Token"]


def test_ask_secret_passes_none_through() -> None:
    assert UI(secret_reader=lambda p: None).ask_secret("Token") is None


def test_ask_secret_without_a_reader_uses_read_secret_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ui, "read_secret", lambda p: f" {p}-answer ")
    assert UI().ask_secret("Token") == "Token-answer"


def _warning_getpass(state: dict[str, bool]) -> Any:
    """A getpass that, like `fallback_getpass`, warns before it reads."""

    def fake(prompt: str = "Password: ", stream: Any = None) -> str:
        warnings.warn("x", getpass.GetPassWarning, stacklevel=2)
        state["read_called"] = True
        return "leak"

    return fake


def test_read_secret_refuses_before_the_fallback_reads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # POSIX: getpass is asked whatever stdin is (pytest's captured stdin is no tty).
    monkeypatch.setattr(ui._sys, "platform", "linux")
    state = {"read_called": False}
    monkeypatch.setattr(ui.getpass, "getpass", _warning_getpass(state))
    assert ui.read_secret("Token") is None
    assert state["read_called"] is False
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_read_secret_refuses_even_when_warnings_are_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ui._sys, "platform", "linux")
    state = {"read_called": False}
    monkeypatch.setattr(ui.getpass, "getpass", _warning_getpass(state))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert ui.read_secret("Token") is None
    assert state["read_called"] is False


def test_read_secret_treats_eof_as_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    def eof(prompt: str = "Password: ", stream: Any = None) -> str:
        raise EOFError

    monkeypatch.setattr(ui._sys, "platform", "linux")
    monkeypatch.setattr(ui.getpass, "getpass", eof)
    assert ui.read_secret("Token") == ""


def test_read_secret_asks_getpass_with_the_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    prompts: list[str] = []

    def fake(prompt: str = "Password: ", stream: Any = None) -> str:
        prompts.append(prompt)
        return " hf_x "

    monkeypatch.setattr(ui._sys, "platform", "linux")
    monkeypatch.setattr(ui.getpass, "getpass", fake)
    assert ui.read_secret("Token") == " hf_x "
    assert prompts == ["Token: "]


class _Console(io.StringIO):
    """A stdin that says it is a console, as a real Windows terminal's does."""

    def isatty(self) -> bool:
        return True


def test_read_secret_on_windows_asks_getpass_at_a_console(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts: list[str] = []

    def fake(prompt: str = "Password: ", stream: Any = None) -> str:
        prompts.append(prompt)
        return " hf_x "

    monkeypatch.setattr(ui._sys, "platform", "win32")
    monkeypatch.setattr(ui._sys, "stdin", _Console())
    monkeypatch.setattr(ui.getpass, "getpass", fake)
    assert ui.read_secret("Token") == " hf_x "
    assert prompts == ["Token: "]


@pytest.mark.parametrize("stdin", [io.StringIO("hf_x\n"), None], ids=["piped", "absent"])
def test_read_secret_on_windows_needs_a_console(
    monkeypatch: pytest.MonkeyPatch, stdin: io.StringIO | None
) -> None:
    def must_not_run(prompt: str = "Password: ", stream: Any = None) -> str:
        pytest.fail("getpass was asked with no console to read from")

    monkeypatch.setattr(ui._sys, "platform", "win32")
    monkeypatch.setattr(ui._sys, "stdin", stdin)
    monkeypatch.setattr(ui.getpass, "getpass", must_not_run)
    assert ui.read_secret("Token") is None


def test_fallback_getpass_warns_before_it_prints_or_reads() -> None:
    source = inspect.getsource(getpass.fallback_getpass)
    assert source.index("warnings.warn(") < source.index("print(") < source.index("_raw_input(")


def test_fake_ui_answers_secrets_in_order_and_records_prompts() -> None:
    fake = FakeUI(secrets=[" hf_a ", None])
    assert fake.ask_secret("Token") == "hf_a"
    assert fake.ask_secret("Again") is None
    assert fake.secret_prompts == ["Token", "Again"]
    with pytest.raises(UnansweredQuestion):
        fake.ask_secret("Third")


def test_fake_ui_with_no_terminal_has_no_secret_to_read() -> None:
    fake = FakeUI(secrets=["hf_a"], no_terminal=True)
    assert fake.ask_secret("Token") is None
    assert fake.secret_prompts == ["Token"]


def test_fake_ui_hands_secrets_to_a_callers_reader() -> None:
    fake = FakeUI(secret_reader=lambda p: f"{p}!")
    assert fake.ask_secret("Token") == "Token!"


class _Stream(io.StringIO):
    def __init__(self, tty: bool) -> None:
        super().__init__()
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty


@pytest.mark.parametrize(
    ("stdin", "stdout", "expected"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_interactive_needs_a_terminal_on_both_ends(
    monkeypatch: pytest.MonkeyPatch, stdin: bool, stdout: bool, expected: bool
) -> None:
    """Piped input can't consent, and a question nobody can see can't be answered."""
    monkeypatch.setattr(sys, "stdin", _Stream(stdin))
    monkeypatch.setattr(sys, "stdout", _Stream(stdout))
    assert UI().interactive() is expected


def test_interactive_without_any_stdin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "stdin", None)
    assert UI().interactive() is False


def test_fake_ui_is_interactive_unless_told_there_is_no_terminal() -> None:
    assert FakeUI().interactive() is True
    assert FakeUI(no_terminal=True).interactive() is False
