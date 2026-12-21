"""Express mode: native Ollama + OpenWebUI via uv. No Docker anywhere."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lepika import health, hosted, log, offline_models, ollama, ollama_cloud, openwebui
from lepika.config import Config
from lepika.detect import Machine
from lepika.errors import FriendlyError
from lepika.paths import logs_dir, openwebui_data_dir
from lepika.system import System
from lepika.ui import UI
from lepika.updates import UpdateStep, changed


@dataclass(frozen=True)
class _Fetched:
    arrived: bool  # a model that was missing is on disk now
    failed: UpdateStep | None  # what to tell the user when a download failed


class ExpressBackend:
    """Express mode's lifecycle: native Ollama, OpenWebUI via uv."""

    def __init__(self, *, sys: System, ui: UI) -> None:
        self.sys = sys
        self.ui = ui

    def start(
        self, info: Machine, cfg: Config, after_engine: Callable[[], None] | None = None
    ) -> str:
        """Bring the stack up and return the URL to open.

        The single source of truth for the ordering both `lepika up` and the wizard
        depend on: engine first, then whatever the caller needs the engine for (the
        wizard pulls a model here), then the UI that talks to it. `lepika up` passes no
        hook; the wizard passes its pull.
        """
        self.ensure_engine(info, cfg)
        # Logged once the engine is really up, like Server: a pre-flight that refused
        # started no stack, and a `stack.up` above its own failure line reads as one that did.
        log.get_logger().info("stack.up", mode="express", engine_managed=cfg.engine_managed)
        if after_engine is not None:
            after_engine()
        if cfg.engine_managed:
            # After the hook, which is where the wizard saves the config a "no" is
            # remembered in; before the UI, so the question is not lost behind its start.
            ollama_cloud.offer(info, cfg, sys=self.sys, ui=self.ui)
        restarted_for = openwebui.ensure_openwebui(cfg, os_name=info.os, sys=self.sys)
        if restarted_for == "privacy":
            self.ui.say("Restarted OpenWebUI to apply privacy settings.")
        elif restarted_for == "engine":
            self.ui.say("Restarted OpenWebUI to use the configured engine.")
        # Never downloaded here: a start must work with the network off, and chat
        # does without these models.
        if offline_models.missing(openwebui_data_dir()):
            self.ui.say(offline_models.MISSING_WARNING)
        return health.webui_url(cfg.webui_port)

    def _ensure_ollama(self, info: Machine, cfg: Config) -> None:
        """Have our engine up, and say so when it was restarted for privacy settings:
        that restart unloads every model, which the user would otherwise not expect."""
        if ollama.ensure_ollama(
            info, url=cfg.engine_url, context_length=cfg.context_length, sys=self.sys
        ):
            self.ui.say("Restarted Ollama to apply privacy settings.")

    def stop(self, info: Machine, cfg: Config) -> bool:
        """`lepika down` in Express mode: stop OpenWebUI and close every SSH link, also one
        the config no longer names; the engine stays, here as a shared service and on
        another machine as its own."""
        try:
            # The link is closed even when the UI will not stop, whose error is then the one shown.
            with hosted.closing_on_failure(cfg.engine_host, sys=self.sys):
                # The port is what proves the recorded pid is still our OpenWebUI.
                stopped = openwebui.stop_openwebui(info.os, port=cfg.webui_port, sys=self.sys)
                log.get_logger().info("stack.down", mode="express", stopped=stopped)
        finally:
            strays = hosted.close_strays(keep=cfg.engine_host, sys=self.sys)
        # Last, as it may raise: the UI is stopped by then.
        closed = bool(cfg.engine_host) and hosted.close_link(cfg.engine_host, sys=self.sys)
        return stopped or closed or strays > 0

    def update(self, info: Machine, cfg: Config) -> list[UpdateStep]:
        """`lepika update` in Express mode: upgrade the engine (if ours) and OpenWebUI."""
        steps = ollama.update(info, cfg, sys=self.sys) if cfg.engine_managed else []
        before = openwebui.openwebui_version(sys=self.sys)
        # Pinned like the install and the run: an upgrade that resolved a different
        # interpreter would move the tool env out from under `uv tool run --python`,
        # which then builds an ephemeral one instead of reusing it. check=True: uv exits
        # 0 with "Nothing to upgrade" when current, so a nonzero exit is a real failure.
        self.sys.run(
            ["uv", "tool", "upgrade", "--python", openwebui.OPENWEBUI_PYTHON, "open-webui"],
            check=True,
        )
        after = openwebui.openwebui_version(sys=self.sys)
        models = self._fetch_offline_models()
        if before is not None and before == after:
            # Unchanged: a running UI is not interrupted for nothing. OpenWebUI loads
            # its embedding model once, at startup, so one that started without the
            # models just downloaded restarts to use them.
            if models.arrived and health.webui_up(cfg.webui_port, sys=self.sys):
                openwebui.restart_openwebui(cfg, info.os, sys=self.sys)
            steps.append(UpdateStep("OpenWebUI", "current", after))
        else:
            # A restart, not a stop-then-probe: the upgraded build only takes effect once
            # the old server is really gone. An unknown version restarts too.
            openwebui.restart_openwebui(cfg, info.os, sys=self.sys)
            steps.append(UpdateStep("OpenWebUI", "upgraded", changed(before, after)))
        if models.failed is not None:
            steps.append(models.failed)
        return steps

    def _fetch_offline_models(self) -> _Fetched:
        """Refresh the models OpenWebUI's offline mode reads; `hf` skips complete files.

        A failure is reported, not raised: chat works without these models, and the
        engine and UI upgrades before it have already happened.
        """
        data_dir = openwebui_data_dir()
        needed = offline_models.missing(data_dir)
        failed = None
        try:
            offline_models.fetch(data_dir, sys=self.sys)
        except FriendlyError as exc:
            failed = UpdateStep("Document and voice models", "note", f"{exc.problem} {exc.fix}")
        still = offline_models.missing(data_dir)
        return _Fetched(arrived=any(m not in still for m in needed), failed=failed)

    def logs(self, lines: int) -> list[tuple[str, str]]:
        """`lepika logs` in Express mode: the tail of every file under ~/.lepika/logs."""
        out: list[tuple[str, str]] = []
        for log_file in sorted(logs_dir().glob("*.log")):
            content = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            out.append((log_file.name, "\n".join(content[-lines:])))
        return out

    def notes(self, info: Machine, cfg: Config) -> list[str]:
        """Before `lepika up` starts anything: whether config.toml's context length can apply."""
        note = ollama.context_note(info, cfg, sys=self.sys)
        return [] if note is None else [note]

    def apply_engine_change(self, info: Machine, cfg: Config) -> bool:
        """Make a running OpenWebUI use the engine just configured; did anything restart?

        OpenWebUI reads the engine URL and key from its environment once, at startup, so
        a UI that is already up keeps talking to the old engine no matter what the config
        says — and `lepika up` would not fix it, because a healthy UI is left alone. This
        is what makes `lepika connect` take effect on a live stack.
        """
        if not health.webui_up(cfg.webui_port, sys=self.sys):
            return False
        openwebui.restart_openwebui(cfg, info.os, sys=self.sys)
        return True

    def ensure_engine(self, info: Machine, cfg: Config, *, engine_only: bool = False) -> None:
        """Have the engine answering: ours started, a hosted one reached over SSH and
        started there, a remote one checked. Never more than the engine, so `engine_only`
        changes nothing."""
        if cfg.engine_managed:
            self._ensure_ollama(info, cfg)
        elif cfg.engine_host:
            hosted.ensure(cfg, sys=self.sys, ui=self.ui)
        else:
            # A remote engine is someone else's to run: check it, never install for it.
            health.check_remote_engine(cfg, sys=self.sys)

    def release(self, info: Machine, cfg: Config) -> str | None:
        """On the way to Server mode: stop the native Ollama LePika itself started."""
        # `lepika down` leaves Ollama up on purpose, but Server's pre-flight refuses a
        # port 11434 that a native engine holds. Only the one LePika started is stopped
        # — anything else has no pid file — and rule 9 keeps a remote engine untouched,
        # which is what `engine_managed` short-circuits before the call.
        if not cfg.engine_managed:
            return None
        if ollama.stop_ollama(info.os, cfg.engine_url, key=cfg.engine_key, sys=self.sys):
            return "Stopped the Ollama LePika had started."
        return None
