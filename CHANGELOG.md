# Changelog

All notable changes to LePika are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
LePika follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `lepika connect <ssh-host>` uses the engine on a machine you can SSH to, through your
  own SSH login, from macOS and Linux. The chat UI stays here and the models run there,
  with no key and no Docker. Nothing new listens on the network, except that a Server-mode
  machine already shared with `lepika expose` is shared again when its stack starts.
  - The other machine needs LePika set up, in this version or later. Its engine is started
    when it is down, and its default model becomes yours.
  - `lepika model add`, `list` and `rm` run on that machine, which downloads the model
    itself and sizes it for its own GPU; `lepika`, and a `connect` to a machine with no
    model, open its model picker.
  - `lepika up` reopens a closed link, `lepika down` and `lepika connect --local` close it,
    and `lepika status` and `lepika doctor` show it.
- `lepika up --engine` starts only the engine (in Server mode, the stack's containers),
  with no browser or questions. It never downloads anything: when something is missing it
  says what to run instead.
- `lepika status --json` prints the mode, engine, model and GPU as one line of JSON.

### Changed

- A config saved by this version is refused by LePika 0.3.0 and earlier, with "Upgrade
  LePika".
- `lepika up` restarts the OpenWebUI it started when `engine_url` in the config has changed
  since, and once after this upgrade, so the chat does not stay on an old engine. On
  Windows, run `lepika down` first.
- `lepika connect --local` always ends by saying to run `lepika up`, which installs or
  starts what this machine's engine still needs.

### Fixed

- `lepika status` reports the engine as down, instead of crashing, when `engine_url` is
  not a valid URL.
- `lepika --dry-run` no longer says it would install Ollama when you use another machine's
  engine.
- The servers LePika starts in the background no longer hold on to the terminal's input.
- An `engine_url` that is not a loopback address with a port is refused at once for an
  engine LePika starts, with a fix hint, not after a 30-second wait; `lepika update`
  refuses it before it stops that engine.
- Starting vLLM no longer speaks of downloading the full weights when it starts offline
  from the copy it already has.

### Security

- The engine LePika starts listens on `127.0.0.1` only, whatever `OLLAMA_HOST` your
  shell holds; before, an exported `OLLAMA_HOST=0.0.0.0` opened it to your network. An
  engine an older LePika started, answering on your `engine_url`, is restarted once by
  the next `lepika up`. An Ollama you start yourself is adopted as it is.

## [0.3.0] - 2026-12-08

### Added

- Gated and private Hugging Face GGUF repos install with your Hugging Face token:
  accept the licence on the repo's page, then `lepika model add hf.co/<org>/<repo>`
  asks for a read token once (or uses `HF_TOKEN`, or the token `hf auth login`
  saved), downloads the build and loads it into Ollama under the same name — on any
  engine, remote ones included.
- The quantization picker lists GGUF builds whose file names carry no standard
  quantization (e.g. `…-Mix-31G.gguf`) under their file name, instead of hiding them.
- In Express mode, the models OpenWebUI needs for document uploads and voice input
  (an embedding model, a small auxiliary model and Whisper `base`) are downloaded
  anonymously from Hugging Face on first setup and refreshed by `lepika update`, so
  both keep working with OpenWebUI offline. An embedding model an earlier OpenWebUI
  already downloaded is copied over instead. When they are missing, `lepika up` still
  starts and says to run `lepika update` while online.
- In Server mode, the same models are downloaded once, anonymously, into the OpenWebUI
  container when its volume lacks them (one from an older or slimmer image), so
  document uploads and voice input work with OpenWebUI offline there too. The default
  image already ships them, and then nothing is downloaded.
- `docs/privacy.md`: what leaves your machine, and each setting that keeps the rest
  at home, with where OpenWebUI reads it.
- `lepika doctor` reports whether Ollama's cloud calls are off and whether the Ollama
  desktop app is running.
- LePika offers once to turn off a reused Ollama's cloud calls (`disable_ollama_cloud`
  in its server.json).

### Fixed

- A hidden token prompt with no terminal no longer reads or shows what was typed — set
  HF_TOKEN instead.
- On Linux, a setup or `lepika update` whose download of Ollama's install script fails
  now says so, instead of reporting success.
- `lepika update` on Linux no longer re-downloads Ollama (1–2 GB) or asks for sudo when
  Ollama is already current.
- A mistyped `~/.lepika/config.toml` setting now stops LePika with the setting's
  name and what it accepts, instead of silently changing behaviour (`mode = "sever"`
  ran Express; `exposed = "no"` counted as yes). A file written by a newer LePika is
  refused with an upgrade hint, and any model name now saves and reloads intact.
- `lepika model add hf.co/…` for a gated, private or mistyped repo no longer shows
  Ollama's 'realm host … does not match original host' error; it says what is wrong
  and how to fix it.
- A gated or private repo that ships only full weights now says so plainly on setups
  that can't import them, instead of Ollama's 'realm host' error.
- `lepika model add <org>/<repo>-GGUF` now repairs a chat template that lost its tool
  handling on an Ollama LePika runs, as `lepika model add hf.co/…` already did.
- A gated Hugging Face repo asks for a token again. Newer `hf` releases word the
  refusal differently, so LePika now asks the Hub's model API why a listing failed
  instead of reading the CLI's error text.
- `lepika` without a terminal (CI, cron, `< /dev/null`) no longer fails with a
  traceback: the wizard's questions take their defaults and say so, the model
  question, which has none, explains itself in two lines, and the full-weight import
  confirmation still refuses rather than download unattended. An unexpected error
  (its traceback goes to `lepika.log`), a file that cannot be read or written, a
  missing command, or a garbled memory reading is now two lines too. `install.sh`
  starts the wizard only when there is a terminal to run it in.
- `lepika update` no longer stops a systemd `ollama.service` you ran before LePika:
  the unit is left as it was found. It restarts the Ollama LePika started so the new
  version actually runs, says when an engine it did not start still runs the old
  one, fails loudly when an upgrade fails, and reports what changed instead of
  "Everything is up to date".
- `lepika update` works on a Linux server without `sudo`: run as root it needs none,
  OpenWebUI is still upgraded, and if `ollama.service` could not be put back the
  report says so instead of failing with "Could not access sudo". In Server mode, it
  no longer claims the images are up to date when it could not read their ids.
- In Server mode, `lepika down` no longer says "Stopped" when nothing was running,
  and a `docker compose down` that fails is reported instead of read as "Nothing was
  running". Switching modes in the wizard now says so too when the Server stack
  could not be stopped.
- A command that fails part-way no longer leaves `config.toml` describing a machine
  that does not exist, for the next `lepika up` to act on. `lepika connect <url>`
  saves the engine only once the running stack has switched to it, and `lepika
  expose` (or `--rotate`) saves the exposure only once the proxy has started. A
  full-weight (vLLM) model, from `lepika model add` or the wizard, is saved once
  `docker compose up` succeeds: a refused or failed start keeps the previous model,
  while a first download that outlasts the wait still resumes on `lepika up`. A
  wizard switch to Server mode with such a model that fails before then no longer
  leaves Server mode saved, and the containers it created are removed.
- A Hugging Face repo LePika cannot read now says why — licence not accepted, token
  rejected (and whether it was `HF_TOKEN`), not found or private, or Hugging Face
  unreachable — and a valid token is no longer asked for again when only the licence
  is missing.

### Changed

- The setup wizard no longer fetches the model list; `lepika update` refreshes it.
- The wizard's mode question also accepts `express` or `server` by name.
- Detecting the machine no longer probes the local Ollama port, so `down`, `update`,
  `doctor`, `model add`/`import`, `connect` and `expose` each make one request fewer;
  the context-length note on `lepika up` follows `engine_url`.
- Going back to 0.2.0 works, with two things to know. It ignores the settings this
  release adds to `~/.lepika/config.toml` (`ollama_cloud_declined`,
  `vllm_cached_model`) and drops them when it next saves, so after upgrading again
  LePika may ask once more about a reused Ollama's cloud calls, and vLLM goes online
  once to check its model. And in Server mode it doesn't read the `LEPIKA_` names in
  `~/.lepika/stack/.env`: image pins and the Hugging Face token there need setting
  again under its own names (`OLLAMA_IMAGE`, `HF_TOKEN`…).
- LePika restarts the Ollama and OpenWebUI it started, once, when its privacy settings
  change. On Windows, restart OpenWebUI yourself once after upgrading: `lepika down`,
  then `lepika up`.
- In Express mode, OpenWebUI features that only work by reaching the internet are
  forced off at every start: community sharing, external profile pictures, code
  interpreter and code execution, web search, image generation, direct connections
  and OAuth sign-up. Images from other sites no longer load in chats: the UI loads
  only from itself.
- `lepika up` no longer runs `uv tool install` when OpenWebUI is already installed,
  and starts it without asking the package index anything.
- In Server mode, every name in `~/.lepika/stack/.env` now starts with `LEPIKA_`
  (`LEPIKA_OLLAMA_IMAGE`, `LEPIKA_HF_TOKEN`…). An existing file is moved to the new
  names automatically, image pins included, by the first `lepika up`, `down` or
  `update`.
- `lepika up` in Server mode no longer contacts image registries once the images are
  present; vLLM starts offline once its model is cached. If its Docker volume was
  removed, `lepika up` says so at once instead of waiting for vLLM, and the next start
  downloads the model again.
- `lepika connect <url>` asks for the engine's key, with typing hidden, when the engine
  needs one, so the key stays out of your shell history; scripts can set
  `LEPIKA_ENGINE_KEY` (`--key` still works). A key with spaces, quotes, backslashes or
  braces is refused. `lepika expose` prints the connect line without the key, and the
  key on its own line.
- `lepika expose` now works with a remote engine that has its own key.
- On Windows, LePika installs Ollama's standalone build instead of the desktop app, so
  nothing checks ollama.com for updates in the background. If you already have the
  desktop app, you keep it: LePika uses it (`lepika doctor` shows a ✗ while it runs,
  for its update check), and `lepika update` no longer runs winget over it, which
  started the app's installer again; the app updates itself. Any other Ollama you
  installed yourself is yours to update.

### Security

- Nothing leaves your machine unless you ask: see `docs/privacy.md` for every exception,
  and for how to check it yourself.
- LePika's log now scrubs anything shaped like a Hugging Face token or a Bearer
  credential from every line — including command output and crash tracebacks — and
  is readable only by you.
- An engine API key is no longer sent on to another host when the engine answers with a
  redirect.
- Ollama's cloud calls (model recommendations) are off for the engine LePika starts.
- Hugging Face CLI telemetry and update checks are off.
- Homebrew analytics are off for LePika's brew calls. Installing and updating Ollama
  through brew still reads Homebrew's current formula list, so `lepika update` keeps
  finding newer Ollama releases.
- Tokens exported in your shell no longer reach processes that don't need them.
- ollama.log and openwebui.log are readable only by you.
- In Express mode, OpenWebUI's telemetry, update check and OpenAI connection are off,
  and so are the usage reports of the libraries it runs on.
- Variables set in your shell (provider keys, engine lists, webhooks, proxies) no
  longer reach OpenWebUI in Express mode; it starts from only what it needs to run.
- Server mode's privacy settings are fixed in the compose file, and variables set in
  your shell can no longer override them: OpenWebUI gets the same settings as in
  Express mode, the Ollama container's cloud calls are off, and vLLM sends no usage
  stats.
- The API proxy `lepika expose` runs never forwards LePika's key or the client's
  address (`X-Forwarded-*`) to the engine; a remote engine with its own key gets only
  that key.
- On Linux, the `ollama.service` LePika's setup installs starts with its cloud calls
  off from its first start; one you already ran is asked about instead.
- LePika's web requests no longer identify LePika, Python or your OS.
- Your Hugging Face token is sent only to repos that need it.

## [0.2.0] - 2026-11-10

### Added

- Every model now gets a 16k-token context window. Ollama's own default is 4096,
  so one pasted document or a chat an hour old failed with "request exceeds the
  available context size" on any model. LePika sets `OLLAMA_CONTEXT_LENGTH` on the
  `ollama serve` it starts in Express mode and on the engine container in Server
  mode; a new `context_length` key in `config.toml` changes it, and a value already
  in the shell wins over the file. Change it and run `lepika up`: the Ollama
  LePika started is restarted so the new value applies — including one started by
  0.1.x, which runs at Ollama's 4096. When Ollama was already running on its own —
  the tray app on Windows, brew, systemd — `lepika up` says where that engine's
  setting is. ([#6], [#34])
- `lepika model add hf.co/<org>/<repo>-GGUF` (and the same ref typed in the wizard)
  now shows the repo's quantizations sized against your GPU and RAM, marks the one
  that fits best ★, and takes it on Enter — no more hand-typing `:UD-Q4_K_M` after
  reading file sizes on Hugging Face. An explicit `:TAG` behaves exactly as before,
  and so does a pull when the Hub cannot be reached. ([#5])

### Fixed

- In Server mode on macOS and Windows the model list offered models sized against
  the machine's RAM, but the engine container only gets the memory Docker Desktop
  gives its VM — under 8 GB on a 16 GB Mac — so some of them could never load. The
  list, and the new quantization picker, now size against Docker's memory and say
  where to raise it. ([#34])

## [0.1.2] - 2026-08-31

### Fixed

- A bundled ChatML template missing from a damaged install now raises a
  `FriendlyError` instead of a bare `FileNotFoundError`. The template repair runs
  after a pull has already succeeded, so the traceback would have been the only
  thing the user saw go wrong. ([#15])
- `lepika down` now stops an OpenWebUI that `lepika up` adopted rather than
  started. `up` returns early when the port already answers, recording no pid, and
  `down` had only that pid file to go on — so it reported "Nothing was running"
  while the UI kept serving and `lepika status` kept showing it up. It now falls
  back to the process list, the same command-line evidence a hung pid is already
  judged by. ([#17])
- `lepika update` no longer reports "Ollama installation failed" after the engine
  upgraded fine. The official install script runs under `set -e`, so a machine
  whose systemd is wedged aborts it in the optional service setup — the very setup
  LePika undoes on the next line — long after the binary landed. The engine on
  PATH now decides, and the unit the aborted script left enabled is disabled as
  usual. ([#18])

## [0.1.1] - 2026-08-31

### Fixed

- Repos whose weights are already quantized (NVFP4, AWQ and friends) are imported
  as-is, instead of failing after the full multi-gigabyte download because Ollama
  refuses to requantize a quantized source. The size estimate no longer promises a
  store copy a quarter the download's size. ([#10])
- The systemd `ollama.service` that Ollama's install script enables on Linux is
  disabled after install, so it stops fighting LePika's own `ollama serve` for port
  11434 — and stops winning that port after a reboot with an empty model store. ([#7])
- A failed Express-to-Server switch now sweeps up the containers it left behind.
  Previously they stayed invisible to `lepika down` while holding ports 3000 and
  11434. ([#8])
- Pulled ChatML models whose published template dropped its tool handling are
  rebuilt with a tool-capable chat template. ([#12])
- `quant_method`, read from a repo's own `config.json`, is escaped before it is
  printed. A value containing Rich markup was parsed as markup and silently vanished
  from the text you read to approve a download. ([#13])

## [0.1.0] - 2026-08-30

Initial public release — one command → local AI chat in your browser.

- Two modes: ⚡ Express (default, no Docker, native GPU) and 🐳 Server (Docker
  Compose), with a guided setup wizard.
- Commands: `up`, `down`, `status`, `logs`, `doctor`, `update`, `connect`, `expose`,
  and `model` for adding, listing and removing local models.
- A curated in-repo model catalogue, plus importing safetensors weights from
  Hugging Face or a local folder.

[0.3.0]: https://github.com/MikaelSabuhi/lepika/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/MikaelSabuhi/lepika/compare/v0.1.2...v0.2.0
[0.1.2]: https://github.com/MikaelSabuhi/lepika/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/MikaelSabuhi/lepika/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/MikaelSabuhi/lepika/releases/tag/v0.1.0
[#5]: https://github.com/MikaelSabuhi/lepika/issues/5
[#6]: https://github.com/MikaelSabuhi/lepika/issues/6
[#7]: https://github.com/MikaelSabuhi/lepika/pull/7
[#8]: https://github.com/MikaelSabuhi/lepika/pull/8
[#10]: https://github.com/MikaelSabuhi/lepika/pull/10
[#12]: https://github.com/MikaelSabuhi/lepika/pull/12
[#13]: https://github.com/MikaelSabuhi/lepika/pull/13
[#15]: https://github.com/MikaelSabuhi/lepika/pull/15
[#17]: https://github.com/MikaelSabuhi/lepika/pull/17
[#18]: https://github.com/MikaelSabuhi/lepika/pull/18
[#34]: https://github.com/MikaelSabuhi/lepika/pull/34
