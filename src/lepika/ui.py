"""Everything LePika shows or asks goes through here.

Output keeps going through two real rich consoles (stdout and stderr) that follow
`sys.stdout`/`sys.stderr` at write time, so what a test captures is what rich
renders. Questions have one "no terminal" policy: piped, redirected, under cron or
in CI, rich's prompts read EOF from stdin. A question with a default answers itself
with that default and says so in one dim line; a question without one cannot be
guessed, so it becomes a `NoTerminal` (a `FriendlyError`) rather than a traceback.
A secret is different: it is read only from a terminal with echo off, and with no
such terminal `ask_secret` answers None having printed and read nothing.
"""

from __future__ import annotations

import contextlib
import getpass
import sys as _sys
import warnings
from collections.abc import Callable, Iterator
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    Task,
    TextColumn,
    TransferSpeedColumn,
)
from rich.prompt import Confirm, Prompt
from rich.text import Text

from lepika.errors import FriendlyError

ProgressFn = Callable[[int, int], None]
Reader = Callable[..., Any]

_console = Console()
_err_console = Console(stderr=True)


class NoTerminal(FriendlyError):
    """A question with no default met EOF: there is nobody to answer it."""


def _no_terminal(prompt: str) -> NoTerminal:
    return NoTerminal(
        f"“{prompt}” needs an answer, and there is no terminal to ask.",
        "Run the command again from an interactive terminal.",
    )


def read_secret(prompt: str) -> str | None:
    """Read one line from the terminal with echo off, or answer None.

    None means there is no echo-free input here, and then nothing was printed and
    nothing was read: stdin is left exactly as it was. EOF (Ctrl-D) is `""`;
    `KeyboardInterrupt` propagates, after getpass has put echo back.

    On POSIX, getpass asks the controlling terminal (/dev/tty) even when stdin is
    piped. With no such terminal it falls back to `fallback_getpass`, which would
    print "may be echoed" and then read stdin in the clear. In CPython 3.11 to 3.14 that
    fallback raises its `GetPassWarning` before it prints or reads, so turning the
    warning into an error stops it there, whatever `-W`/`PYTHONWARNINGS` say: the
    filter set here goes first. `catch_warnings` swaps process-global state, which is
    safe only because no other thread runs while the prompt is open. On Windows
    getpass reads the console with `msvcrt` whether or not one is attached, so a stdin
    that is not a console is refused before getpass is asked at all.
    """
    if _sys.platform == "win32" and (_sys.stdin is None or not _sys.stdin.isatty()):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        try:
            return getpass.getpass(f"{prompt}: ")
        except getpass.GetPassWarning:
            return None
        except EOFError:
            return ""


SecretReader = Callable[[str], str | None]


class UI:
    """Everything LePika shows or asks.

    `reader` and `confirm_reader` answer `ask` and `confirm`; None means rich's own
    `Prompt.ask`/`Confirm.ask`, looked up when the question is asked. `secret_reader`
    answers `ask_secret`; None means `read_secret`, looked up the same way.
    """

    def __init__(
        self,
        *,
        reader: Reader | None = None,
        confirm_reader: Reader | None = None,
        secret_reader: SecretReader | None = None,
    ) -> None:
        self._reader = reader
        self._confirm_reader = confirm_reader
        self._secret_reader = secret_reader

    def interactive(self) -> bool:
        """Is someone at a terminal to see a question and answer it?

        For a question whose answer changes something outside LePika: piped input
        is not consent, and a prompt written into a pipe is one nobody can read.
        """
        return all(stream is not None and stream.isatty() for stream in (_sys.stdin, _sys.stdout))

    def ask_secret(self, prompt: str) -> str | None:
        """Ask for a secret with echo off; None when there is no terminal to ask.

        The caller owns the no-terminal words, since only it knows the way round.
        """
        read: SecretReader = self._secret_reader if self._secret_reader is not None else read_secret
        answer = read(prompt)
        return None if answer is None else answer.strip()

    def say(self, *objects: Any, markup: bool | None = None, soft_wrap: bool | None = None) -> None:
        """Print to stdout, exactly as `Console.print` would."""
        _console.print(*objects, markup=markup, soft_wrap=soft_wrap)

    def say_error(self, *objects: Any) -> None:
        """Print to stderr, exactly as `Console.print` would."""
        _err_console.print(*objects)

    def ask(
        self,
        prompt: str,
        *,
        default: str | None = None,
        require_terminal: bool = False,
    ) -> str:
        """Ask once. `require_terminal`: Enter still takes the default, but no terminal
        raises `NoTerminal` — for a caller whose no-terminal answer needs its own words.

        Never for a secret: rich's prompt reads a pipe in the clear. Secrets go through
        `ask_secret`."""
        # Resolved at call time, not import time, so a test patching `Prompt.ask` reaches it.
        read: Reader = self._reader if self._reader is not None else Prompt.ask
        # The same keywords rich takes, each only when it says something: rich treats a
        # passed default as "Enter means this", which an absent one must not become, and
        # the call a reader sees stays exactly what it was before this module existed.
        kwargs: dict[str, Any] = {}
        if default is not None:
            kwargs["default"] = default
        try:
            return str(read(prompt, **kwargs))
        except EOFError as exc:
            if default is None or require_terminal:
                raise _no_terminal(prompt) from exc
            if not default:
                self.say("[dim]No terminal to ask — skipping.[/dim]")
            else:
                self.say(f"[dim]No terminal to ask — using {escape(default)}.[/dim]")
            return default

    def confirm(
        self,
        prompt: str,
        *,
        default: bool | None = None,
        require_terminal: bool = False,
    ) -> bool:
        """Ask yes/no once; `require_terminal` as for `ask`."""
        read: Reader = self._confirm_reader if self._confirm_reader is not None else Confirm.ask
        kwargs: dict[str, Any] = {}
        if default is not None:
            kwargs["default"] = default
        try:
            return bool(read(prompt, **kwargs))
        except EOFError as exc:
            if default is None or require_terminal:
                raise _no_terminal(prompt) from exc
            self.say(f"[dim]No terminal to ask — using {'yes' if default else 'no'}.[/dim]")
            return default

    @contextlib.contextmanager
    def progress(self, label: str) -> Iterator[ProgressFn]:
        """Yield a `(completed, total)` reporter drawn as one rich bar.

        Ollama reports `completed`/`total` per layer digest, so the single bar tracks
        the layer being downloaded — the same thing `ollama pull` shows.
        """
        bar = Progress(
            TextColumn("[bold]{task.description}"),
            BarColumn(),
            DownloadColumn(),
            _SpeedColumn(),
            # Piped or redirected, a live bar renders as one frozen "0/549 bytes" line
            # that never updates. The JSON log already records the pull.
            disable=not _sys.stdout.isatty(),
        )
        bar.start()
        task = bar.add_task(label, total=None)

        def report(completed: int, total: int) -> None:
            bar.update(task, completed=completed, total=total)

        try:
            yield report
        finally:
            bar.stop()


class _SpeedColumn(TransferSpeedColumn):
    """`TransferSpeedColumn` that stays blank while no speed has been measured.

    A model already on disk arrives as one `completed == total` event, and rich
    renders the unmeasured speed as a bare `?` after the byte count.
    """

    def render(self, task: Task) -> Text:
        if (task.finished_speed or task.speed) is None:
            return Text("")
        return super().render(task)


# The one the CLI hands down; looked up when used, never bound, so a test can replace it.
REAL = UI()
