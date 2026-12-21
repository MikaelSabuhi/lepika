"""Typer entry point for LePika."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.metadata
import io
import os
import sys as _sys
import traceback
import webbrowser
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn, TextIO
from urllib.parse import urlsplit

import typer
from rich.markup import escape
from rich.rule import Rule
from rich.table import Table

from lepika import (
    acquire,
    backend,
    config,
    detect,
    engine,
    health,
    hosted,
    link,
    log,
    mlx,
    models,
    ollama,
    openwebui,
    paths,
    server,
    serving,
    stack_env,
    system,
    ui,
    wizard,
)
from lepika.backend import Backend
from lepika.detect import Machine
from lepika.errors import ISSUES_URL, CommandNotFound, FriendlyError
from lepika.system import System
from lepika.ui import UI
from lepika.updates import UpdateStep

app = typer.Typer(
    help="One command → local AI chat in your browser.",
    add_completion=False,
)


@dataclass(frozen=True)
class Deps:
    """What a command works through. Built once per run; tests hand in their own."""

    sys: System
    ui: UI
    machine: Callable[[], Machine]  # detect this machine, when a command needs it
    backends: Callable[[config.Config], Backend]  # the backend for a config's mode

    @classmethod
    def real(cls) -> Deps:
        # The lambdas read the module globals when they are called, not now: the test
        # suite replaces these globals, sometimes after this has already run.
        return cls(
            sys=system.REAL,
            ui=ui.REAL,
            machine=lambda: detect.detect(sys=system.REAL),
            backends=lambda cfg: backend.backend_for(cfg, sys=system.REAL, ui=ui.REAL),
        )


def _deps(ctx: typer.Context) -> Deps:
    """The `Deps` the root callback put on the context (or a caller handed in)."""
    if not isinstance(ctx.obj, Deps):
        raise TypeError(f"the command context holds {ctx.obj!r}, not Deps")
    return ctx.obj


def _version_string() -> str:
    return f"lepika {importlib.metadata.version('lepika')}"


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what the wizard would do without doing it."
    ),
    mode: str | None = typer.Option(
        None, "--mode", help="express (default, no Docker) or server (docker compose)."
    ),
) -> None:
    # Click runs this before any subcommand, whose context inherits the object.
    if ctx.obj is None:
        ctx.obj = Deps.real()
    deps = _deps(ctx)
    if version:
        typer.echo(_version_string())
        raise typer.Exit()
    if mode is not None:
        if mode not in config.MODES:
            raise typer.BadParameter("--mode must be 'express' or 'server'.")
        if ctx.invoked_subcommand is not None:
            # The mode is chosen once, by the wizard, and then lives in config.toml;
            # accepting it here silently would look like it had switched something.
            raise typer.BadParameter(
                "--mode applies to the wizard only; run `lepika --mode server` (no subcommand)."
            )
    if ctx.invoked_subcommand is None:
        result = wizard.run_wizard(
            deps.machine(),
            dry_run=dry_run,
            mode=mode,
            sys=deps.sys,
            ui=deps.ui,
            backends=deps.backends,
        )
        if result is not None:
            _ready(*result, ui=deps.ui)


def _open_browser(url: str) -> None:
    webbrowser.open(url)


def _ready(cfg: config.Config, url: str, *, ui: UI) -> None:
    """Announce a running stack and open it — shared by `lepika up` and the wizard."""
    ui.say(f"[green]✓ Ready:[/green] {url}")
    if not cfg.model:
        # A chat UI with no model behind it looks broken; say what's missing.
        host = cfg.engine_host
        if not host:
            hint = "No model yet — run `lepika` or `lepika model add`."
        elif ui.interactive():
            hint = f"No model on {host} yet — run `lepika model add`."
        else:
            # Its picker needs a terminal, which there is none of here.
            hint = f"No model on {host} yet — {link.on_box(host, 'lepika model add')}."
        ui.say(hint, soft_wrap=True)
    _open_browser(url)


def _engine_program(deps: Deps, cfg: config.Config) -> str | None:
    """The program this machine's engine runs on in `cfg`'s mode; None: not installed."""
    if cfg.mode == "server":
        return deps.sys.which("docker")
    return mlx.ollama_path(sys=deps.sys)


def _up_engine(deps: Deps) -> None:
    """Have this machine's own engine answering, and nothing else: another machine's
    LePika runs this over SSH, so it installs nothing, downloads nothing and asks nothing."""
    if not config.config_path().exists():
        raise FriendlyError(
            "LePika isn't set up on this machine yet.",
            "Run `lepika` here once.",
        )
    cfg = config.load()
    if serving.engine_kind(cfg) != "managed":
        raise FriendlyError(
            "This machine uses another machine's engine.",
            "Run `lepika connect --local` here first.",
        )
    # The program first: asking Docker about images needs it.
    if _engine_program(deps, cfg) is None or (
        cfg.mode == "server" and not server.images_present(cfg, sys=deps.sys)
    ):
        raise server.engine_not_installed()
    if serving.vllm_active(cfg) and cfg.vllm_cached_model != cfg.model:
        # vLLM would start online and download the full weights.
        raise FriendlyError(
            "This machine's model isn't downloaded yet.",
            "Run `lepika up` here once.",
        )
    deps.backends(cfg).ensure_engine(deps.machine(), cfg, engine_only=True)
    deps.ui.say("[green]✓ Engine is up.[/green]")


@app.command()
def up(
    ctx: typer.Context,
    engine_only: bool = typer.Option(
        False,
        "--engine",
        help="Start only the engine (Server mode: the stack's containers); never downloads "
        "anything.",
    ),
) -> None:
    """Start the local AI stack and open the browser."""
    deps = _deps(ctx)
    if engine_only:
        return _up_engine(deps)
    info = deps.machine()
    cfg = config.load()
    deps.ui.say(detect.plan_sentence(info, cfg.mode, engine=serving.engine_label(cfg)))
    chosen = deps.backends(cfg)
    # The notes are asked before the start, and that order is the point: Express asks
    # whether an engine already answers, and one that does is what the start adopts,
    # so config.toml's context length cannot reach it.
    for note in chosen.notes(info, cfg):
        deps.ui.say(f"[yellow]{escape(note)}[/yellow]")
    url = chosen.start(info, cfg)
    # Read again: over SSH, the start saves the model the other machine reports.
    _ready(config.load(), url, ui=deps.ui)


@app.command()
def down(ctx: typer.Context) -> None:
    """Stop the stack (Express: OpenWebUI, and the SSH link if there is one; Server: every
    container, models kept)."""
    deps = _deps(ctx)
    cfg = config.load()
    if deps.backends(cfg).stop(deps.machine(), cfg):
        deps.ui.say("[green]✓ Stopped.[/green]")
    else:
        deps.ui.say("Nothing was running.")


def _port(url: str) -> int:
    """The port `url` names, or Ollama's own when it names none that can be used."""
    try:
        return urlsplit(url).port or link.ENGINE_PORT
    except ValueError:
        return link.ENGINE_PORT


def _box_status(deps: Deps, cfg: config.Config, *, engine_up: bool) -> link.BoxStatus:
    """What another machine's LePika asks this one over SSH. Only looks things up."""
    vllm = serving.vllm_active(cfg)
    try:
        gpu: str = deps.machine().gpu
    except FriendlyError:
        # Optional in the line, so it never costs the rest of it.
        gpu = ""
    return link.BoxStatus(
        lepika=importlib.metadata.version("lepika"),
        mode=cfg.mode,
        configured=config.config_path().exists(),
        engine_kind=serving.engine_kind(cfg),
        engine_api="openai" if vllm else "ollama",
        engine_port=_port(server.VLLM_URL if vllm else cfg.engine_url),
        engine_installed=_engine_program(deps, cfg) is not None,
        engine_up=engine_up,
        model=cfg.model,
        gpu=gpu,
    )


@app.command()
def status(
    ctx: typer.Context,
    as_json: bool = typer.Option(False, "--json", help="Print one line of JSON, for scripts."),
) -> None:
    """Show what's running."""
    deps = _deps(ctx)
    cfg = config.load()
    table = Table(title="lepika status")
    table.add_column("Service")
    table.add_column("State")
    # First row: every other row means something different in each mode.
    table.add_row("Mode", cfg.mode)
    vllm = serving.vllm_active(cfg)
    engine_ok = (
        health.vllm_up(server.VLLM_URL, sys=deps.sys)
        if vllm
        else health.api_up(cfg.engine_url, key=cfg.engine_key, sys=deps.sys)
    )
    if as_json:
        # Not through Rich, which would wrap the line and read brackets as markup.
        typer.echo(link.describe(_box_status(deps, cfg, engine_up=engine_ok)))
        return
    webui_ok = health.webui_up(cfg.webui_port, sys=deps.sys)
    table.add_row(
        "Engine (vLLM)" if vllm else "Engine",
        "[green]up[/green]" if engine_ok else "[red]down[/red]",
    )
    # Which machine answered matters once the engine can live somewhere else.
    where = cfg.engine_url + ("" if cfg.engine_managed else " (remote)")
    if cfg.engine_host:
        where = f"{cfg.engine_host}, through SSH (127.0.0.1:{cfg.link_port})"
    if vllm:
        where = server.VLLM_URL
    table.add_row("Engine URL", escape(where))
    table.add_row("OpenWebUI", "[green]up[/green]" if webui_ok else "[red]down[/red]")
    if cfg.mode == "server":
        # Only Server mode can expose; a row that can only say "no" is noise in Express.
        table.add_row(
            "Exposed",
            f"[yellow]yes[/yellow] — API on port {cfg.api_port}" if cfg.exposed else "no",
        )
    # Over SSH, another machine's text.
    table.add_row("Model", escape(cfg.model) or "[dim]not set[/dim]")
    deps.ui.say(table)


@app.command()
def logs(
    ctx: typer.Context, lines: int = typer.Option(50, min=1, help="Lines per log file.")
) -> None:
    """Print the tail of LePika's logs (Server mode: the container logs too)."""
    deps = _deps(ctx)
    sections = deps.backends(config.load()).logs(lines)
    if not sections:
        # Silence is indistinguishable from a broken command.
        deps.ui.say("(no logs yet)")
        return
    for title, text in sections:
        deps.ui.say(Rule(title))
        deps.ui.say(text, markup=False)


@app.command()
def doctor(ctx: typer.Context) -> None:
    """Diagnose the local setup."""
    # Imported here, not at module scope: this command function shadows the name.
    from lepika import doctor as doctor_mod

    deps = _deps(ctx)
    info = deps.machine()
    results = doctor_mod.run_checks(info, sys=deps.sys)
    core_failed = False
    for r in results:
        mark = "[green]✓[/green]" if r.ok else "[red]✗[/red]"
        deps.ui.say(f"{mark} {r.name}")
        if not r.ok:
            deps.ui.say(f"  [yellow]→ {escape(r.hint)}[/yellow]")
            if r.name != doctor_mod.RAM_CHECK:
                core_failed = True
    if core_failed:
        raise typer.Exit(code=1)


@app.command()
def update(ctx: typer.Context) -> None:
    """Upgrade the engine and OpenWebUI to their latest versions."""
    deps = _deps(ctx)
    deps.ui.say("Upgrading…")
    cfg = config.load()
    # Both modes' wizards read the curated list from disk; this is where it is fetched.
    steps: list[UpdateStep] = [
        *deps.backends(cfg).update(deps.machine(), cfg),
        models.refresh_curated(sys=deps.sys),
    ]
    for step in steps:
        detail = escape(step.detail)
        if step.outcome in ("stale", "note"):
            deps.ui.say(f"[yellow]! {step.component}: {detail}[/yellow]")
            continue
        suffix = f" ({detail})" if detail else ""
        verb = "upgraded" if step.outcome == "upgraded" else "up to date"
        deps.ui.say(f"[green]✓ {step.component}: {verb}{suffix}[/green]")
    if cfg.engine_host:
        there = link.on_box(cfg.engine_host, "lepika update")
        deps.ui.say(
            f"This does not update the engine on {cfg.engine_host}. To do that, {there}.",
            soft_wrap=True,
        )


def _checked_key(key: str, from_env: bool = False) -> str:
    """Refuse a key the API proxy could not carry, without ever showing it. `from_env`:
    it came from LEPIKA_ENGINE_KEY, which is then where to look."""
    if not config.engine_key_ok(key):
        raise FriendlyError(
            "That API key has characters LePika can't pass on safely "
            "(spaces, quotes, backslashes, braces or non-printing ones).",
            "Check LEPIKA_ENGINE_KEY: it must hold the whole key and nothing else around it."
            if from_env
            else "Check that you copied the whole key and nothing else around it.",
        )
    return key


def _engine_key(url: str, given: str, deps: Deps) -> str:
    """The key the engine at `url` answers to: `--key`, then LEPIKA_ENGINE_KEY, then
    asked for with echo off when the engine says it wants one ("" if it wants none)."""
    from_env = not given and bool(deps.sys.environ.get("LEPIKA_ENGINE_KEY"))
    key = _checked_key(given or deps.sys.environ.get("LEPIKA_ENGINE_KEY", ""), from_env)
    answer = health.api_answer(url, key=key, sys=deps.sys)
    if answer == "refused" and not key:
        typed = deps.ui.ask_secret(f"API key for {url}")
        if typed is None:
            raise FriendlyError(
                f"The engine at {url} wants an API key, and there is no terminal to type it.",
                f"Set LEPIKA_ENGINE_KEY to the key and run `lepika connect {url}` again.",
            )
        if not typed:
            raise FriendlyError(
                f"No API key given for {url}.",
                f"Run `lepika expose --show` on that machine, then `lepika connect {url}` "
                "again and paste the key.",
            )
        key = _checked_key(typed)
        from_env = False
        answer = health.api_answer(url, key=key, sys=deps.sys)
    if answer == "refused":
        again = (
            f"check LEPIKA_ENGINE_KEY and run `lepika connect {url}` again"
            if from_env
            else f"`lepika connect {url}` again"
        )
        raise FriendlyError(
            f"The engine at {url} rejected the API key.",
            f"Run `lepika expose --show` on that machine for the current key, then {again}.",
        )
    if answer != "up":
        raise FriendlyError(
            f"No engine answered at {url}.",
            "Check the address and that `lepika expose` is on over there.",
        )
    return key


@contextlib.contextmanager
def _stopping_ui_on_failure(
    info: Machine, cfg: config.Config, notes: list[str], *, sys: System
) -> Iterator[None]:
    """Stop the UI on `cfg`'s port when the block that switches it fails, Ctrl+C included,
    and add to `notes` that a chat which was running no longer is.

    One still starting would come up later on an engine the config does not name. A failed
    stop is only logged.
    """
    was_up = health.webui_up(cfg.webui_port, sys=sys)
    try:
        yield
    except BaseException:
        stopped = False
        try:
            stopped = openwebui.stop_openwebui(info.os, port=cfg.webui_port, sys=sys)
        except Exception as exc:
            log.get_logger().warning("webui.stop_failed", error=str(exc))
        # Or the switch had stopped it already, and could not start it again.
        if was_up and (stopped or not health.webui_up(cfg.webui_port, sys=sys)):
            notes.append(
                "The chat is stopped; `lepika up` starts it again with the engine you had."
            )
        raise


@contextlib.contextmanager
def _saying_after_failure(notes: list[str], *, ui: UI) -> Iterator[None]:
    """When the block fails, show below its error what `notes` holds by then."""
    try:
        yield
    except FriendlyError as exc:
        for note in notes:
            exc.add_note(note)
        raise
    except BaseException:
        # Ctrl+C, say: there are no two lines of ours to follow.
        for note in notes:
            ui.say_error(f"[yellow]→ {escape(note)}[/yellow]")
        raise


def _connect_host(host: str, cfg: config.Config, deps: Deps) -> None:
    """Use the engine on `host` through the user's own SSH login, and open the chat."""
    hosted.refuse_windows(sys=deps.sys)
    if cfg.mode == "server":
        raise FriendlyError(
            "The SSH link needs Express mode here.",
            "Run `lepika --mode express`, or use `lepika expose` there and "
            "`lepika connect http://…` here.",
        )
    info = deps.machine()
    # What this command has undone so far, for the user it fails on.
    notes: list[str] = []
    with _saying_after_failure(notes, ui=deps.ui):
        new, url = _switch_to_host(host, cfg, info, notes, deps)
    log.get_logger().info("engine.connect", host=host)
    deps.ui.say(
        f"[green]✓ Linked to[/green] {host} through SSH. Nothing here listens on your network."
    )
    # Last, so a picker that fails or is cancelled leaves the link and the config as saved.
    if not new.model and deps.ui.interactive():
        new = hosted.run_model(new, "model-add", sys=deps.sys, ui=deps.ui)
    _ready(new, url, ui=deps.ui)


def _switch_to_host(
    host: str, cfg: config.Config, info: Machine, notes: list[str], deps: Deps
) -> tuple[config.Config, str]:
    """Move the link, the UI and the saved config from `cfg`'s engine to the one on
    `host`: the new config and the chat's URL."""
    linked = cfg.engine_host == host
    if linked:
        hosted.close_strays(keep=host, sys=deps.sys)
    else:
        back = f"`lepika up` goes back to {cfg.engine_host or 'the engine you had'}."
        # Both links would use the same local port. One that stays open stops the switch.
        if cfg.engine_host and hosted.close_link(cfg.engine_host, sys=deps.sys):
            notes.append(back)
        # One left over from an earlier command would answer, and the box not be asked.
        # Nor may one no config names any more keep that port.
        leftover = hosted.close_link(host, sys=deps.sys)
        strays = hosted.close_strays(keep=host, sys=deps.sys)
        if (leftover or strays) and not notes:
            notes.append(back)
    # Outside the block below: a link it opened, it closes itself when it fails.
    box = hosted.ensure_link(host, cfg.link_port, sys=deps.sys, ui=deps.ui)
    if box is None and not cfg.model:
        # Over a healthy link the box was not asked, and may have been given a model since.
        box = hosted.usable_box(host, sys=deps.sys)
    new = config.with_hosted_engine(cfg, host)
    if box is not None:
        new = dataclasses.replace(new, model=box.model)
    chosen = deps.backends(new)

    def switch() -> str:
        chosen.apply_engine_change(info, new)
        return chosen.start(info, new)

    # A link must not outlive the config that names its box; one the config named already
    # is not this command's to close.
    with (
        hosted.closing_on_failure("" if linked else host, sys=deps.sys),
        _stopping_ui_on_failure(info, new, notes, sys=deps.sys),
    ):
        return new, config.save_after(new, switch)


@app.command()
def connect(
    ctx: typer.Context,
    target: str | None = typer.Argument(
        None,
        help="An engine URL (http://gpu-box:11435) or a machine you can SSH to (gpu-box)",
    ),
    key: str = typer.Option(
        "",
        "--key",
        help="API key, for scripts. Without it, LEPIKA_ENGINE_KEY is used, "
        "or connect asks for the key when the engine wants one.",
    ),
    local: bool = typer.Option(False, "--local", help="Go back to the engine on this machine."),
) -> None:
    """Use an engine running on another machine (or --local to stop doing so)."""
    deps = _deps(ctx)
    cfg = config.load()
    if local:
        local_cfg = config.with_local_engine(cfg)

        def go_local() -> bool:
            log.get_logger().info("engine.connect", url=local_cfg.engine_url, local=True)
            return deps.backends(local_cfg).apply_engine_change(deps.machine(), local_cfg)

        # A withdrawal: saved first, so a failed switch still leaves the next
        # `lepika up` on the local engine.
        with hosted.closing_on_failure(cfg.engine_host, sys=deps.sys):
            restarted = config.save_before(local_cfg, go_local)
        # `up` either way: it installs or starts what this machine's engine still lacks.
        if restarted:
            deps.ui.say(
                "[green]✓ Using the local engine again[/green] — OpenWebUI restarted. "
                "Run `lepika up`."
            )
        else:
            deps.ui.say("[green]✓ Using the local engine again.[/green] Run `lepika up`.")
        hosted.close_strays(keep=cfg.engine_host, sys=deps.sys)
        if cfg.engine_host:
            # Last, as it may raise: the switch is done and said by then.
            hosted.close_link(cfg.engine_host, sys=deps.sys)
        return
    if target is None:
        raise typer.BadParameter("Give an engine URL, a machine you can SSH to, or --local.")
    match link.target_kind(target):
        case "ssh":
            if key:
                raise FriendlyError(
                    "`--key` is for an engine reached by URL; an SSH host needs none.",
                    f"Run `lepika connect {target}` without `--key`.",
                )
            return _connect_host(target, cfg, deps)
        case "other":
            # `gpu-box:11435` among them: with no scheme it could be meant either way.
            raise FriendlyError(
                "That is neither an engine URL nor a machine name SSH accepts.",
                "Give a URL like `lepika connect http://gpu-box:11435`, or an SSH name like "
                "`lepika connect gpu-box`.",
            )
        case "url":
            url = target.rstrip("/")
    key = _engine_key(url, key, deps)
    remote = dataclasses.replace(
        cfg, engine_managed=False, engine_url=url, engine_key=key, engine_host=""
    )
    # Saved once the running stack uses it: a switch that fails must not leave the
    # config naming an engine nothing here is connected to.
    restarted = config.save_after(
        remote,
        lambda: deps.backends(remote).apply_engine_change(deps.machine(), remote),
    )
    log.get_logger().info("engine.connect", url=url, keyed=bool(key))
    if restarted:
        deps.ui.say(f"[green]✓ Connected to[/green] {escape(url)} — OpenWebUI restarted.")
    else:
        deps.ui.say(f"[green]✓ Connected to[/green] {escape(url)}. Run `lepika up`.")
    hosted.close_strays(keep=cfg.engine_host, sys=deps.sys)
    if cfg.engine_host:
        hosted.close_link(cfg.engine_host, sys=deps.sys)


# The one line LePika prints its API key on.
_PASTE_KEY = "Paste this key when asked: "


@app.command()
def expose(
    ctx: typer.Context,
    off: bool = typer.Option(False, "--off", help="Back to localhost only."),
    show: bool = typer.Option(False, "--show", help="Print the key and connect line again."),
    rotate: bool = typer.Option(False, "--rotate", help="Generate a new key."),
) -> None:
    """Share the engine (and the chat UI) with your network behind a generated API key."""
    deps = _deps(ctx)
    cfg = config.load()
    if cfg.mode != "server":
        raise FriendlyError(
            "`lepika expose` needs Server mode (it runs a small Caddy proxy in the stack).",
            "Run `lepika --mode server` on this machine first.",
        )
    if off:
        closed = dataclasses.replace(cfg, exposed=False)
        # A withdrawal: saved first, so a failed restart cannot have the next
        # `lepika up` put this machine back on the network.
        config.save_before(
            closed,
            lambda: deps.backends(closed).start(deps.machine(), closed),
        )
        log.get_logger().info("expose.off")
        deps.ui.say("[green]✓ Back to localhost only.[/green]")
        return
    # Written before the stack starts: the start refuses to run the `expose`
    # profile with an empty key, because Caddy would then match a bare `Bearer `.
    key = stack_env.api_key(paths.stack_dir() / stack_env.ENV_FILE, rotate=rotate)
    # A rotation always restarts, --show or not: Caddy reads the key once, at
    # startup, so skipping the restart would leave the old key the working one.
    if not show or rotate:
        exposed = dataclasses.replace(cfg, exposed=True)
        # Saved once the stack is up with the proxy, never on the strength of a start
        # that failed.
        config.save_after(
            exposed,
            lambda: deps.backends(exposed).start(deps.machine(), exposed),
        )
        cfg = exposed
        log.get_logger().info("expose.on", api_port=cfg.api_port)
    ips = server.lan_ips(sys=deps.sys)
    # Nothing resolved at all (offline, or a locked-down host): say so in words
    # rather than print something that reads like an address.
    ip = ips[0] if ips else server.NO_ROUTE
    if cfg.exposed:
        deps.ui.say(f"[green]✓ Exposed.[/green] Chat UI: http://{ip}:{cfg.webui_port}")
    else:
        deps.ui.say("Not exposed yet — run `lepika expose` to turn it on.")
        deps.ui.say(f"Chat UI once it is on: http://{ip}:{cfg.webui_port}")
    if len(ips) > 1:
        # The route pick is the address this box would dial out on, which is not
        # always the one the laptop in the next room can reach.
        others = ", ".join(f"http://{other}:{cfg.webui_port}" for other in ips[1:])
        deps.ui.say(f"Also reachable on: {others}", markup=False, soft_wrap=True)
    deps.ui.say("The chat UI asks for a sign-in; the engine API wants the key below.")
    # soft_wrap on the copied lines: an 80-column wrap breaks a URL or a key.
    if serving.vllm_active(cfg):
        # `lepika connect` probes Ollama's /api/version, which Caddy in front of vLLM
        # never answers — so point at the OpenAI-compatible URL OpenWebUI can add.
        deps.ui.say(f"Engine API is vLLM (OpenAI-compatible): http://{ip}:{cfg.api_port}/v1")
        deps.ui.say(
            "On another machine, add that URL with the key as an OpenAI connection in "
            "OpenWebUI (Admin → Settings → Connections); `lepika connect` is for "
            "Ollama engines. Where LePika runs that OpenWebUI, this lasts until that "
            "OpenWebUI restarts."
        )
        deps.ui.say(_PASTE_KEY + key, markup=False, soft_wrap=True)
        if rotate:
            # Engine-neutral: reconnecting here is editing the OpenAI connection in
            # OpenWebUI, and `lepika connect` refuses a vLLM engine outright.
            deps.ui.say("Machines using the old key need the new one above.")
    else:
        deps.ui.say(f"Engine API: http://{ip}:{cfg.api_port}")
        deps.ui.say("On another machine:")
        # The key on a line of its own, never in a command: a pasted command line
        # stays in that machine's shell history. `lepika connect` asks for it.
        deps.ui.say(f"  lepika connect http://{ip}:{cfg.api_port}", markup=False, soft_wrap=True)
        deps.ui.say(_PASTE_KEY + key, markup=False, soft_wrap=True)
        if rotate:
            # Caddy only honours the new key, so every machine holding the old one is
            # locked out until it is told — silence there looks like a broken engine.
            deps.ui.say(
                f"Machines that connected before need `lepika connect http://{ip}:{cfg.api_port}` "
                "again, with the new key above.",
                markup=False,
                soft_wrap=True,
            )
    deps.ui.say("Keep the key private; `lepika expose --rotate` replaces it.")


model_app = typer.Typer(help="Add, list, or remove local models.")
app.add_typer(model_app, name="model")


def _refuse_ollama_only(cfg: config.Config, detail: str) -> None:
    """`model list`/`model rm` talk to Ollama, which a vLLM stack deliberately stops.

    Without this the engine looks unreachable and the hint is `lepika up` — which
    starts the stack it is already in, leaving the user in a loop.
    """
    if serving.vllm_active(cfg):
        raise FriendlyError(
            f"'{cfg.model}' is served by vLLM — {detail}",
            "Switch models with `lepika model add <ref>`; vLLM keeps its weights in "
            "the hf-cache volume.",
        )


def _checked_quant(quant: str) -> str:
    """Refuse a `-q` Ollama's MLX runner would only reject minutes into a build."""
    if quant not in engine.IMPORT_QUANTS:
        raise typer.BadParameter(f"--quant must be one of {', '.join(engine.IMPORT_QUANTS)}.")
    return quant


# One description for both import paths: `model add <org>/<repo>` and `model import <dir>`.
QUANT_OPTION = typer.Option(
    engine.IMPORT_QUANT,
    "--quant",
    help="Quantization for a full-weight import: nvfp4 (default) or int4.",
)
# Out here rather than in the signature: ruff's B008 allows a call in a default only
# when the annotation is a known-immutable type, and `Path` is not one.
WEIGHTS_ARGUMENT = typer.Argument(..., help="Folder holding config.json and *.safetensors")


def _default_name(path: Path) -> str:
    """What Ollama should call a folder the user did not name.

    `path.name` first: it keeps the name as typed when the folder is a symlink into a
    cache snapshot. But it is empty for `.` and `/`, and literally `..` for a parent
    reference — `..` is spellable as an Ollama model name, so without this it would
    be built and saved as the default. Neither names a model: resolve to the real one.
    """
    return path.name if path.name not in ("", "..") else path.resolve().name


@model_app.command("add")
def model_add(
    ctx: typer.Context,
    ref: str | None = typer.Argument(
        None,
        help=(
            "qwen3:8b · hf.co/<org>/<repo>-GGUF · <org>/<repo> (full weights) · "
            "leave empty to browse"
        ),
    ),
    quant: str = QUANT_OPTION,
) -> None:
    """Download a model and make it the default."""
    # Checked before anything is detected or downloaded. Not refused on a pull, though:
    # an `hf.co/…` ref can still fall through to an import, so the flag is not wrong
    # there — it is simply ignored when the pull succeeds.
    quant = _checked_quant(quant)
    deps = _deps(ctx)
    cfg = config.load()
    if serving.engine_kind(cfg) == "hosted":
        source = ctx.get_parameter_source("quant")
        hosted.run_model(
            cfg,
            "model-add",
            # Parsed for what it refuses: an empty ref would open the picker there.
            ref="" if ref is None else models.parse_model_ref(ref).raw,
            # Only one that was typed: the default is the other machine's to choose.
            quant="" if source is None or source.name == "DEFAULT" else quant,
            sys=deps.sys,
            ui=deps.ui,
        )
        return
    info = deps.machine()
    if ref is None:
        model_ref = wizard.choose_model(info, cfg, sys=deps.sys, ui=deps.ui)
    else:
        # Same rejection — and the same quant picker — as the wizard's, by reusing it.
        model_ref = wizard.resolve(models.parse_model_ref(ref), cfg, info, sys=deps.sys, ui=deps.ui)
    if models.uses_vllm(model_ref.raw) and serving.vllm_allowed(cfg, info):
        # Nothing to pull: vLLM downloads the weights itself when it starts, from the
        # model the start writes into the .env that compose interpolates.
        server.hf_token_prompt(paths.stack_dir() / stack_env.ENV_FILE, sys=deps.sys, ui=deps.ui)
        with_model = dataclasses.replace(cfg, model=model_ref.raw)

        def compose_up_succeeded() -> None:
            # Saved before vLLM's readiness wait, which can outlast a half-hour download:
            # a timeout there must not unsave a model the next `lepika up` keeps fetching.
            config.save(with_model)
            deps.ui.say(f"[green]✓ Set:[/green] {escape(model_ref.raw)} — starting vLLM…")

        _ready(
            with_model,
            deps.backends(with_model).start(info, with_model, after_engine=compose_up_succeeded),
            ui=deps.ui,
        )
        return
    # The engine the *new* model needs: in Server mode the profile follows the ref, and
    # switching away from a full-weight repo with the old ref still in the config
    # would bring up vLLM, leave ollama stopped, and fail the pull.
    deps.backends(cfg).ensure_engine(info, dataclasses.replace(cfg, model=model_ref.raw))
    cfg, served = acquire.acquire(info, cfg, model_ref, quant=quant, sys=deps.sys, ui=deps.ui)
    if served is None:
        deps.ui.say("Nothing added.")
        return
    cfg = dataclasses.replace(cfg, model=served)
    config.save(cfg)
    deps.ui.say(f"[green]✓ Added:[/green] {escape(served)}")


@model_app.command("import")
def model_import(
    ctx: typer.Context,
    path: Path = WEIGHTS_ARGUMENT,
    name: str = typer.Option("", "--name", help="What Ollama calls it (default: the folder name)."),
    quant: str = QUANT_OPTION,
) -> None:
    """Import safetensors weights already on disk into Ollama."""
    quant = _checked_quant(quant)
    deps = _deps(ctx)
    cfg = config.load()
    if serving.engine_kind(cfg) == "hosted":
        there = link.on_box(cfg.engine_host, "lepika model import")
        raise FriendlyError(
            "Importing needs the weights on the engine's machine.",
            f"Copy the folder to {cfg.engine_host}, {there}.",
        )
    info = deps.machine()
    if not serving.import_allowed(cfg, info):
        # Before any engine call: a Server-mode config must not have an Ollama
        # installed or started for a model this machine could never build.
        raise FriendlyError(
            "Importing weights needs Express mode with an engine on this machine "
            "(Apple Silicon, or an NVIDIA GPU on 64-bit Linux/Windows).",
            "Run `lepika --mode express` on such a machine, or use a GGUF build: "
            "`lepika model add hf.co/<org>/<repo>-GGUF`.",
        )
    # Before the engine: a typo'd path is no reason to install Ollama on a machine that
    # does not have it. `check_local` is pure, so `import_local` runs it again.
    name = name or _default_name(path)
    acquire.check_local(path, name)
    # `import_allowed` already means Express with a managed engine, so there is no
    # container or remote case to branch on the way `model add` has to.
    ollama.ensure_ollama(info, url=cfg.engine_url, context_length=cfg.context_length, sys=deps.sys)
    # Resolved from here on: the "Importing … from …" line and the `source=` log field
    # name the folder unambiguously, whatever the shell was sitting in.
    served = acquire.import_local(info, cfg, path.resolve(), name, quant, sys=deps.sys, ui=deps.ui)
    cfg = dataclasses.replace(cfg, model=served)
    config.save(cfg)
    deps.ui.say(f"[green]✓ Imported:[/green] {escape(served)}")


@model_app.command("list")
def model_list(ctx: typer.Context) -> None:
    """List downloaded models."""
    deps = _deps(ctx)
    cfg = config.load()
    if serving.engine_kind(cfg) == "hosted":
        hosted.run_model(cfg, "model-list", sys=deps.sys, ui=deps.ui)
        return
    _refuse_ollama_only(cfg, "there is no Ollama model list to show.")
    installed = engine.list_models(
        cfg.engine_url, key=cfg.engine_key, managed=cfg.engine_managed, sys=deps.sys
    )
    if not installed:
        deps.ui.say("No models yet — run `lepika model add`.", markup=False)
        return
    table = Table(title="models")
    table.add_column("Name")
    table.add_column("Size", justify="right")
    for name, size in installed:
        marker = " [dim](default)[/dim]" if cfg.model and engine.same_model(name, cfg.model) else ""
        table.add_row(escape(name) + marker, engine.human_size(size))
    deps.ui.say(table)


@model_app.command("rm")
def model_rm(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="Model name as shown by `lepika model list`."),
) -> None:
    """Remove a downloaded model."""
    deps = _deps(ctx)
    cfg = config.load()
    if serving.engine_kind(cfg) == "hosted":
        ref = models.parse_model_ref(name).raw
        hosted.run_model(cfg, "model-rm", ref=ref, sys=deps.sys, ui=deps.ui)
        return
    _refuse_ollama_only(cfg, "there is nothing to remove from Ollama.")
    engine.delete_model(
        cfg.engine_url, name, key=cfg.engine_key, managed=cfg.engine_managed, sys=deps.sys
    )
    deps.ui.say(f"[green]✓ Removed:[/green] {escape(name)}")
    if cfg.model and engine.same_model(name, cfg.model):
        # A config still naming a model the engine no longer has makes `status`
        # and `up` claim a default that cannot answer. `_ready` says "No model
        # yet" once the field is empty.
        cfg = dataclasses.replace(cfg, model="")
        config.save(cfg)
        deps.ui.say("That was the default model — run `lepika model add` to pick another.")


def _utf8_stdio(streams: Iterable[TextIO] | None = None) -> None:
    """Make stdout/stderr UTF-8 so ✓ and ✗ can be written wherever they go.

    Windows opens a piped or redirected stdout with the ANSI code page, which has
    no ✓ — every status line would then die with a UnicodeEncodeError traceback.
    The wrapper is reconfigured in place, not replaced, so Rich and Typer, which
    read sys.stdout at write time, follow along.
    """
    for stream in streams if streams is not None else (_sys.stdout, _sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and stream.encoding.lower() not in (
            "utf-8",
            "utf8",
        ):
            stream.reconfigure(encoding="utf-8")


def _fail(problem: str, fix: str, *, notes: Iterable[str] = (), ui: UI) -> None:
    ui.say_error(f"[red]✗ {escape(problem)}[/red]")
    for line in (fix, *notes):
        ui.say_error(f"[yellow]→ {escape(line)}[/yellow]")


def _unexpected(exc: Exception, *, ui: UI) -> NoReturn:
    """A bug: the traceback goes to the log, the user gets where to find it."""
    fix = f"Please report it: {ISSUES_URL}"
    # The log itself may be the broken part (a read-only home, a full disk, no home
    # directory at all): then the user still gets the two lines, without a file to
    # look in. The path lookup sits inside the guard for the same reason.
    with contextlib.suppress(Exception):
        log.get_logger().error("cli.crash", error=repr(exc), traceback=traceback.format_exc())
        fix = f"Details are in {paths.home_path() / 'logs' / log.LOG_FILE}. {fix}"
    # The message is whatever raised it, so it is masked like a log line before it shows.
    _fail(
        f"LePika hit an unexpected error: {type(exc).__name__}: {log.scrub(str(exc))}", fix, ui=ui
    )
    raise SystemExit(1) from exc


def run() -> None:
    """Console-script entry point.

    The last line of defence for rule 2: whatever escapes a command becomes two
    lines and an exit code, never a traceback. `typer.Exit` never reaches the
    handlers: Click's standalone mode turns it into `SystemExit`, a BaseException
    that passes through untouched.
    """
    _utf8_stdio()
    # Outside the guard: building it only reads two module globals and makes two
    # closures, and the handlers below print through its UI.
    deps = Deps.real()
    try:
        app(obj=deps)
    except FriendlyError as exc:
        _fail(exc.problem, exc.fix, notes=getattr(exc, "__notes__", ()), ui=deps.ui)
        raise SystemExit(1) from exc
    except OSError as exc:
        # Only an error that really describes a file: an HTTPError is an OSError too,
        # with a URL for a filename and no strerror.
        if exc.strerror is None or not isinstance(exc.filename, (str, bytes, os.PathLike)):
            _unexpected(exc, ui=deps.ui)
        # A read or a write, in LePika's home or the user's own folder (`model
        # import <dir>`): name the file and the folder it is in, nothing assumed.
        path = os.fsdecode(exc.filename)
        if (
            isinstance(exc, FileNotFoundError)
            and not os.path.dirname(path)
            and not os.path.lexists(path)
        ):
            # A bare name that is nowhere on disk is a program looked up on PATH: one
            # that is not installed. A bare name that exists — a dangling link in the
            # folder `model import .` reads — is a file.
            missing = CommandNotFound(path)
            _fail(missing.problem, missing.fix, ui=deps.ui)
            raise SystemExit(1) from exc
        _fail(
            f"Could not access {path}: {exc.strerror}",
            f"Check the permissions on {Path(path).parent} and that the disk is not full.",
            ui=deps.ui,
        )
        raise SystemExit(1) from exc
    except Exception as exc:
        _unexpected(exc, ui=deps.ui)
