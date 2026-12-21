# Privacy: what LePika lets leave your machine

LePika's rule is simple: nothing leaves your machine unless you asked for it. Chats,
uploads and prompts go only to your own engine: the one on this computer, or the one
you `lepika connect` to. What does reach the internet is a download — a model, an
install, an update, or something LePika needs and finds missing — and this page lists
each one, and every setting LePika forces to keep the rest at home. It covers both
modes: Express, and the Server-mode compose stack.

## What reaches the internet, and when

Once LePika is set up and has everything it needs (in Server mode: its container
images, and the models behind document uploads and voice input inside the OpenWebUI
container), `lepika up`, a chat, a document upload and voice input reach nothing but
your own engine. Everything LePika sends out is on this list. (An Ollama you run
yourself and chose to leave as it is still makes its own calls; see
[Ollama](#ollama).)

| When | Who is contacted | What for |
| --- | --- | --- |
| Installing LePika (`install.sh`, `install.ps1`) | astral.sh and the host its installer downloads uv from, only when uv is missing; PyPI, through uv; uv's own Python download if it has no suitable Python | uv, then LePika itself |
| Setup on macOS | Homebrew's servers | `brew install ollama` |
| Setup on Linux | ollama.com, and the GitHub release its install script downloads from | Ollama's official install script, and whatever it installs |
| Setup on Windows | github.com (Ollama's releases) | Ollama's standalone build, its checksum list, and on amd64 machines without NVIDIA the ROCm runtime too |
| Setup in Express mode | PyPI, through uv; uv's own Python download if it has no Python 3.11 yet | OpenWebUI |
| Setup in Express mode, and `lepika update` | huggingface.co, anonymously | The three models behind document uploads and voice input ([below](#models-for-documents-and-voice)) |
| Any Server-mode `lepika up` (or other start of the stack) that finds an image missing: the first one, a profile you just turned on, an image you removed or pinned anew | ghcr.io (OpenWebUI), Docker Hub (Ollama, vLLM, Caddy), unless `.env` pins images from elsewhere | Only the container images not on the machine yet |
| Any Server-mode `lepika up` (or `lepika update`) whose OpenWebUI container lacks the models behind document uploads and voice input | huggingface.co, anonymously, from inside the container | Those three models ([below](#server-mode)) |
| Adding a model (after `lepika connect <ssh-host>`, the other machine makes these requests, not this one: [below](#over-ssh)) | Ollama's registry (an Ollama tag), or huggingface.co (an `hf.co/…` or `<org>/<repo>` ref) | The model you picked; for an `hf.co/…` repo without a tag, first its list of builds |
| The first full-weight import on Linux or Windows | ollama.com; for LePika's own Windows build, github.com (Ollama's releases) | Ollama's MLX engine bundle; for LePika's own build, the one of the release it runs, checked against that release's SHA-256 sums |
| Running the `hf` CLI (downloads from Hugging Face) | PyPI, through uv, which may ask about huggingface_hub on any run; uv's own Python download if it has no Python 3.12 yet | huggingface_hub |
| Server mode: vLLM's first start with a model, a model switch, `lepika update` | huggingface.co | The model's full weights ([below](#vllm)) |
| `lepika update` | The same hosts as setup, for anything newer; raw.githubusercontent.com | Upgrades; the curated model list |
| `lepika expose` | Your DNS resolver, only if the system can't resolve this machine's own name locally | This machine's own addresses, to print the URLs to share |
| `lepika connect <url>` | The engine at that URL | Your chats, from then on; in plain text if the URL is `http://`, as `lepika expose`'s is |
| `lepika connect <ssh-host>`, and any later command that finds the link closed (`lepika up`) or runs over it (`lepika model add`) | That machine, through your SSH client, and whatever your SSH config puts on the way (a jump host) | A question about its LePika, a request to start its engine if that is down, the model commands you run, and your chats, all inside the SSH connection ([below](#over-ssh)) |

A network check names more hosts than the table, because most downloads are served
from the host's CDN: Hugging Face's files from cas-bridge.xethub.hf.co (and
cdn-lfs*.hf.co for older repos), GitHub release assets (Ollama's builds, its MLX
bundle) from objects.githubusercontent.com or release-assets.githubusercontent.com,
Homebrew's formula list from formulae.brew.sh and its bottles from ghcr.io and its
download CDN, Ollama models from registry.ollama.ai and its download CDN, and Docker
Hub's images from its download CDN.

`lepika up --engine` downloads nothing: where a row above says `lepika up` would, it
refuses, or, for the models behind document uploads and voice input, leaves them out.

The curated model list ships with LePika; only `lepika update` refreshes it, from
raw.githubusercontent.com. Before `lepika update` downloads Ollama again — the
install script on Linux, LePika's own build on Windows — it asks which release is the
latest with at most two header-only requests that follow no redirect, and downloads
only a newer one. On Linux nothing is asked when you set `OLLAMA_VERSION` (that
release is the target) or a non-stable `OLLAMA_CHANNEL` (the install script runs as it
always did).

## What a request says about you

Every download tells its host your IP address and what you downloaded. Beyond that:

- **LePika's own web requests** (the Hugging Face API, GitHub releases, the model list)
  send the generic User-Agent `Mozilla/5.0` — no product name, version or OS.
- **The tools LePika runs send their own.** uv's requests to PyPI carry its "linehaul"
  User-Agent, which names, among other things, your OS, its version, the CPU and the
  Python and uv versions. Downloads made through huggingface_hub — the `hf` CLI, the
  Server-mode download of OpenWebUI's models, and vLLM — name at least the
  huggingface_hub and Python versions. curl
  (the Linux install script and MLX bundle), PowerShell (the MLX bundle for a Windows Ollama LePika didn't install),
  Ollama, Docker and Homebrew each send theirs.

## Your Hugging Face token

Requests to Hugging Face — listing a repo's files or quantizations, downloading its
weights — go without your Hugging Face token. The token is sent only to a repo that
refused an anonymous request (a gated or private one), so a public repo never learns
whose account is downloading it; only after such a refusal does LePika also ask
Hugging Face whether the token itself is valid. That covers every token LePika knows
of: `HF_TOKEN`, the one saved in `~/.lepika/config.toml`, and the one `hf auth login`
saved on this machine. In Server mode, vLLM's token is the one in
`~/.lepika/stack/.env`: the one LePika asked for, kept there, or a `HF_TOKEN` from your
shell, which LePika copies in. vLLM gets it only while it downloads a repo that needs
one ([below](#vllm)). The token never appears in
a command line, a URL, an error or LePika's log.

## One table for every process

Every process LePika starts takes its environment from one table,
[`src/lepika/privacy.py`](https://github.com/MikaelSabuhi/lepika/blob/main/src/lepika/privacy.py):
the program decides which row applies, and a row's settings are laid over whatever
else the process gets, so a value in your shell never overrides them.

| Process | What LePika sets | Why | Upstream |
| --- | --- | --- | --- |
| Every process | Removes `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `OPENAI_API_KEY(S)`, `OPENAI_API_BASE_URL(S)` and `LEPIKA_ENGINE_KEY` | A token in your shell is yours, not the tool's; one that needs a token gets it from LePika, and only when it must | — |
| Ollama | `OLLAMA_NO_CLOUD=1`; removes your shell's `OLLAMA_HOST`, and an engine LePika starts gets its own, on `127.0.0.1` | No calls to ollama.com for cloud features, and no engine open to your network ([below](#ollama)) | `envconfig/config.go:443` (Ollama v0.40.21) |
| The `hf` CLI | `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1`, `HF_HUB_DISABLE_UPDATE_CHECK=1`; and with no token to send, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` | No usage reports, no check for a newer release, and no token picked up from `hf auth login` | `huggingface_hub/constants.py:244`, `:247`, `:237`, `:288` (huggingface_hub 2.6.0) |
| Homebrew | `HOMEBREW_NO_ANALYTICS=1`, `HOMEBREW_NO_AUTO_UPDATE=1`, `HOMEBREW_NO_ENV_HINTS=1`; `brew install ollama` and the update check also get `HOMEBREW_FORCE_API_AUTO_UPDATE=1` | No analytics, no index update on every call, no hints; installing or updating Ollama reads Homebrew's current formula list, so it gets the latest Ollama | `man brew`, "Environment" |
| uv (installs and upgrades) | Nothing more | They need your proxy and package-index settings | — |
| ssh | Removes the tokens, forces nothing | It reads your `~/.ssh/config` and uses your SSH agent ([what it is asked to do](#over-ssh)) | — |
| OpenWebUI (Express) | Starts from an allowlist, then the settings [below](#openwebui); `uv tool run` gets `UV_OFFLINE=1` | It reads hundreds of variables, many of which send data out | uv's `UV_OFFLINE` |
| docker compose | Removes every `LEPIKA_*` and `COMPOSE_*` variable of your shell | Compose would let it override the stack's `.env`, or run the stack under another project name, file or profile list | — |
| The containers (Server) | The same settings, fixed in `compose.yml` ([below](#server-mode)) | Neither your shell nor `.env` can change them | — |

When these settings change in a new LePika, the next `lepika up` restarts the Ollama
and OpenWebUI it started, once, so they run with the new ones (on Windows, OpenWebUI
needs [one restart by hand](#locked-off)).

## Ollama

Ollama contacts ollama.com every few hours for its cloud features (cloud model
suggestions among them). It turns that off when either of two things says so: the
`OLLAMA_NO_CLOUD` environment variable, or `"disable_ollama_cloud": true` in
`server.json`, in the `.ollama` folder of the home directory of whoever runs the
Ollama server (`NoCloud`, `envconfig/config.go:443` in Ollama v0.40.21). Either way, `lepika doctor` shows whether it is
off.

**The Ollama LePika starts** runs with `OLLAMA_NO_CLOUD=1`, from the same table as
every other process, so its cloud calls are off from its first start. So does the
Ollama container in Server mode.

It listens on `127.0.0.1` only, whatever `OLLAMA_HOST` your shell holds (on `[::1]` if
that is the address in your `engine_url`). An engine an older LePika started, answering
on your `engine_url`, is restarted once by the next `lepika up`. An Ollama you start
yourself is adopted as it is.

**On Linux**, before Ollama's install script runs (on setup and on `lepika update`),
LePika writes the systemd drop-in
`/etc/systemd/system/ollama.service.d/lepika-privacy.conf`, which gives the script's
`ollama.service` `OLLAMA_NO_CLOUD=1`: whenever that service starts, its cloud calls
are already off. An update leaves out the drop-in when you run that service yourself
(enabled and running before the update); `lepika up` asks you about that Ollama
instead. To remove the drop-in:
`sudo rm /etc/systemd/system/ollama.service.d/lepika-privacy.conf && sudo systemctl daemon-reload`.

**An Ollama you already run** (the desktop app, a `brew services` Ollama, the Linux
`ollama.service`, or your own `ollama serve`) keeps its own environment, so LePika
uses it as it is and asks once, on `lepika up` from a terminal: "Turn that off?" Enter
means yes, and LePika adds `"disable_ollama_cloud": true` to that Ollama's
`server.json`, keeping everything else in the file:

| Ollama | File |
| --- | --- |
| The desktop app, a brew service, your own `ollama serve` | `~/.ollama/server.json` |
| The Linux `ollama.service` (runs as the `ollama` user) | `.ollama/server.json` in the `ollama` user's home, written with `sudo` |

LePika reads the `ollama` user's home from the user database (`getent passwd
ollama`). The official Linux installer puts it at `/usr/share/ollama`, and that is the
path LePika uses when the user database can't say. If that home doesn't exist, LePika
creates nothing there and says what to add by hand instead.

Ollama reads the file when it starts, so the change takes effect when that Ollama
next restarts; until then `lepika up` says so in one line. If the file can't be
written (sudo said no, the file can't be read, or it isn't JSON LePika can safely add
to), `lepika up` says what to add by hand and starts anyway, and asks again next time.
A "no" is remembered, in `ollama_cloud_declined` in `~/.lepika/config.toml`, and that
Ollama is not asked again (`lepika doctor` says so); to be asked again, delete its
path from that list. Without a terminal (a script, cron, CI) nothing is asked and
nothing is changed. The `server.json` of an engine you `lepika connect` to is never read
or changed: turning off its cloud calls is up to its owner.

**The desktop app** (macOS and Windows) also checks ollama.com for updates every
hour, and that check can't be turned off. The only way to stop it is to quit the app
and turn off "Open at login". LePika never installs the app. When it is running,
`lepika up` says so as it asks about that Ollama's cloud calls, and `lepika doctor`
lists it.

**On Windows**, LePika installs Ollama's standalone build into `~/.lepika/ollama`,
downloaded anonymously from Ollama's GitHub release and checked against the SHA-256
sums that release publishes. On an amd64 machine without an NVIDIA GPU, the release's
ROCm runtime comes along, so an AMD GPU can be used. That build checks for no
updates; `lepika update` downloads a newer release only when there is one. An Ollama
you installed yourself (the desktop app among them) stays the one LePika uses, and
`lepika update` leaves it alone: the desktop app updates itself, and any other you
update the way you installed it.

## OpenWebUI

OpenWebUI reads hundreds of environment variables, and many of them send data out:
provider keys, extra engine URLs, webhooks, proxies, telemetry endpoints. So in
Express mode LePika does not hand it your shell's environment. It starts OpenWebUI
from only what a process needs to run (`PATH`, `HOME`, the locale, the temp dir, the
Windows system variables, uv's own paths and your TLS certificate settings), then
sets the values below on top. A proxy set in your shell does not reach it either, so
an engine you can only reach through a proxy won't work from Express mode's
OpenWebUI. In Server mode, the same values are fixed in `compose.yml`
([below](#server-mode)).

References are to open-webui 0.13.3's `site-packages` (with the huggingface_hub and
chromadb it installs), where each setting is read.

### Offline, untracked

| Setting | Value | Why | Read at |
| --- | --- | --- | --- |
| `OFFLINE_MODE` | `true` | No Hugging Face downloads and no pip installs from inside the UI; also turns the version check off | `open_webui/env.py:1199` |
| `DO_NOT_TRACK` | `true` | The libraries OpenWebUI runs on send no usage data | `huggingface_hub/constants.py:247` |
| `SCARF_NO_ANALYTICS` | `true` | No Scarf download pings (the upstream Docker image's own default) | — |
| `ANONYMIZED_TELEMETRY` | `false` | Chroma, the vector store, sends no telemetry | `chromadb/config.py:227` |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | Hugging Face libraries send no telemetry | `huggingface_hub/constants.py:244` |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | `1` | A Hugging Face token saved on this machine is never sent | `huggingface_hub/constants.py:288` |
| `ENABLE_VERSION_UPDATE_CHECK` | `false` | No call to GitHub's releases API | `open_webui/env.py:1198` |
| `RAG_EMBEDDING_MODEL_AUTO_UPDATE` | `false` | The embedding model is not re-checked online | `open_webui/config.py:1022` |
| `RAG_RERANKING_MODEL_AUTO_UPDATE` | `false` | Nor the reranking model | `open_webui/config.py:1049` |
| `WHISPER_MODEL_AUTO_UPDATE` | `false` | Nor the speech-to-text model | `open_webui/config.py:1572` |
| `ENABLE_OTEL`, `ENABLE_OTEL_TRACES`, `ENABLE_OTEL_METRICS`, `ENABLE_OTEL_LOGS` | `false` | No OpenTelemetry export | `open_webui/env.py:1255-1258` |
| `ENABLE_OPENAI_API` | `false` | The UI talks to your engine only, never to `api.openai.com` | `open_webui/config.py:309` |

LePika also names the engine itself: `OLLAMA_BASE_URL` and `OLLAMA_BASE_URLS` point
at your one engine, and `OLLAMA_API_CONFIGS` carries its key, or an empty
configuration when it has none, so nothing upstream fills one in.

### Locked off

These features only work by reaching the internet, so they are forced off:

| Setting | Value | What it would reach | Read at |
| --- | --- | --- | --- |
| `ENABLE_COMMUNITY_SHARING` | `false` | openwebui.com | `open_webui/config.py:2164` |
| `ENABLE_PROFILE_IMAGE_URL_FORWARDING` | `false` | Profile pictures hosted on other sites | `open_webui/env.py:982` |
| `ENABLE_CODE_INTERPRETER` | `false` | PyPI, for the packages the model's own code imports | `open_webui/config.py:406` |
| `ENABLE_CODE_EXECUTION` | `false` | PyPI, from the in-browser Python worker | `open_webui/config.py:391` |
| `ENABLE_WEB_SEARCH` | `false` | Search engines, with your query | `open_webui/config.py:1169` |
| `ENABLE_IMAGE_GENERATION` | `false` | Image-generation services | `open_webui/config.py:1359` |
| `ENABLE_DIRECT_CONNECTIONS` | `false` | Model providers each user adds | `open_webui/config.py:224` |
| `ENABLE_OAUTH_SIGNUP` | `false` | Outside sign-in providers | `open_webui/config.py:2598` |
| `RAG_TEXT_SPLITTER` | `character` | The `token` splitter downloads its encoding on first use | `open_webui/routers/retrieval.py:1484` |

**What "locked" means:** each one is forced off at every start. An admin can still
switch one on in OpenWebUI's admin panel, and it stays on until the next start —
OpenWebUI runs with `ENABLE_PERSISTENT_CONFIG=false`, so the panel's changes are not
saved, and `lepika up` (or any restart) turns it off again.

**After upgrading LePika on Windows,** close OpenWebUI once: run `lepika down`, then
`lepika up`. On macOS and Linux, `lepika up` restarts the OpenWebUI it started when
these settings change, but Windows doesn't show LePika a process's command line, so
LePika can't prove a running UI is its own and leaves it running with the settings it
started with.

### Pinned so the offline models match

| Setting | Value | Why | Read at |
| --- | --- | --- | --- |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | The model on disk is the one documents are searched with | `open_webui/config.py:1017` |
| `AUDIO_STT_ENGINE` | empty | Local faster-whisper, not a cloud speech service | `open_webui/config.py:1592` |
| `WHISPER_MODEL` | `base` | The Whisper model on disk is the one voice input uses | `open_webui/config.py:1568` |

### Models for documents and voice

With `OFFLINE_MODE` on, OpenWebUI cannot download the models behind document uploads
and voice input, so LePika fetches them for it: on the first install, and again on
every `lepika update` (which skips files it already has and picks up newer
revisions). They come from Hugging Face, anonymously — no token is sent, even if you
have one — and only the files OpenWebUI loads, not every weight format in the repo:

| Model | Used for |
| --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | Searching uploaded documents |
| `TaylorAI/bge-micro-v2` | The arena leaderboard (`open_webui/routers/evaluations.py:51`) |
| `Systran/faster-whisper-base` | Voice input |

They live under OpenWebUI's data folder, `~/.lepika/openwebui/cache`. If an earlier
OpenWebUI already downloaded the embedding model into Hugging Face's default cache
(`~/.cache/huggingface`), `lepika up` copies it over instead of downloading it again.
When a model is missing, `lepika up` starts anyway — chat does not need them — and
says to run `lepika update` while online. In Server mode they are checked inside the
container instead ([below](#server-mode)).

### What the Content-Security-Policy blocks

LePika sets OpenWebUI's `CONTENT_SECURITY_POLICY`
(`open_webui/utils/security_headers.py:44`) so the page loads from itself only. Your
browser refuses anything the page would load from another site: images, fonts,
scripts, styles, audio and video, embedded frames, workers, and connections; forms
post only to the UI itself. What the page builds in itself (`data:` and `blob:` URLs)
still loads. Loading an image tells its site who is chatting and when, so this is on
purpose — but it is visible: **an image from another site in a model's answer does
not show.**

### What you can still ask OpenWebUI to fetch

Some features fetch something because you asked for it, and have no switch to turn
off. They are listed so nothing surprises you:

- A URL or YouTube link you paste into a chat is fetched by OpenWebUI, from your
  machine, to read its content.
- Importing a tool, function or skill "from URL" downloads it from that URL.
- An admin downloading a model from OpenWebUI's admin panel pulls it through your
  engine from its registry.
- A webhook an admin sets in OpenWebUI receives the events it is set up for.

## Server mode

The stack's privacy settings are quoted values in `~/.lepika/stack/compose.yml`, which
LePika rewrites on every run, so neither your shell nor `.env` can change them. Every
name `compose.yml` fills in from `.env` starts with `LEPIKA_`, and compose runs
without your shell's `LEPIKA_*` and `COMPOSE_*` variables, so only `.env` fills them
in.

- **OpenWebUI** gets every setting in the tables [above](#openwebui). The one
  exception is `ENABLE_OPENAI_API`: it is on only while vLLM serves your model, and
  then it points at the vLLM container, never at `api.openai.com`.
- **Ollama** runs with `OLLAMA_NO_CLOUD=1`.
- **Images:** `lepika up` downloads only the images that are not on the machine yet,
  and then starts the stack with `--pull never`, so a set-up stack starts without
  asking a registry anything. `lepika update` is what fetches newer images.
- **Models for documents and voice:** each `lepika up` asks the running OpenWebUI
  container whether it has them. The default image ships them; when they are missing
  (a volume from an older or slimmer image), they are downloaded once, anonymously,
  into the container, with no token set, and OpenWebUI is restarted to load them.

### vLLM

vLLM (Linux with NVIDIA) runs with `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1`, so
it sends no usage stats (`vllm/envs.py:892-899` in vLLM v0.34.0), and `HF_HUB_DISABLE_TELEMETRY=1`
for the huggingface_hub it downloads with. It goes online only to download your
model: on its first start with that model, after a model switch, and on `lepika
update`. As soon as it answers, LePika recreates it with `HF_HUB_OFFLINE=1`, from the
copy in its volume, so it stays offline across reboots too. A first download that is
interrupted (`lepika up` stopped, or the machine restarted) leaves vLLM online, with
the token if the repo needed one, until the next `lepika up` finishes it; `vllm_cached_model` in
`~/.lepika/config.toml` records which model that copy is. If that volume is gone (a
`docker system prune --volumes`, say), `lepika up` says so instead of starting vLLM,
and forgets the copy: the next `lepika up` or `lepika update` downloads it again.

It gets your Hugging Face token only for such an online start, and only when an
anonymous check says the repo needs one (gated, private, or not visible without
one); otherwise compose hands it an empty token. The offline restart drops the token
too. With no token from LePika, vLLM uses one saved inside its cache volume, if
someone ran `hf auth login` in the container.

### `lepika expose`

Exposing starts a Caddy proxy in front of the engine. Only a request carrying
LePika's generated key gets through, and Caddy removes that key and the client's
`X-Forwarded-For`, `X-Forwarded-Host` and `X-Forwarded-Proto` headers before
forwarding it: the engine never sees LePika's key or the client's address. Other
headers the client sends, its User-Agent among them, pass through. A remote engine
with a key of its own gets only that key.

LePika prints its key on one line of its own, "Paste this key when asked: …", from
`lepika expose` (and `--show`), never inside a command that would land in another
machine's shell history. The key of an engine you connect to is never printed.
`lepika connect` takes it from `--key`, then `LEPIKA_ENGINE_KEY`, and otherwise asks
for it, with typing hidden, when the engine answers that it needs one; no process
LePika starts sees `LEPIKA_ENGINE_KEY`.

## Remote engines are their owner's

With `lepika connect <url>`, your chats, prompts and the text of your uploads go to
that engine, and what it does with them is up to whoever runs it. LePika never
installs, starts, stops or changes a remote engine, and never asks about its cloud
calls: if that is another Ollama, its owner turns them off on their machine.

`lepika expose` serves plain HTTP, so with the URL it prints, your chats and the engine's
key cross the network unencrypted.

### Over SSH

`lepika connect <ssh-host>` reaches the other machine's engine through your own SSH
client and login. There is no LePika key on this path, and your chats are encrypted by
SSH. The engine there is under that machine's own settings, as above; when it is down,
that machine's own LePika starts it, under its own config and privacy settings.

**`lepika model add` makes the other machine download the model**, and what that model
needs there (for a full-weight repo, Ollama's MLX engine too). It does whatever that
command does at that machine's own keyboard: on a Server-mode machine that includes
bringing its stack up to date, with any missing container image or document and voice
model downloaded and its OpenWebUI restarted if need be. Its own LePika does that,
with that machine's network connection, settings and Hugging Face token, so the model's
host sees that machine's IP address, not this one's. If it has to ask for a token, what
you type goes through the SSH connection and is saved on that machine only; a token saved
on this computer is never sent.

LePika starts `ssh` for seven things:

| When | What `ssh` is asked to do |
| --- | --- |
| `lepika connect <ssh-host>`, or a later command that needs the engine and finds the link closed (`lepika up`, `lepika`, `lepika model add`, `list` or `rm`) | Open one background connection to the machine. This is the only call that reads your `~/.ssh/config` and the only one that logs in |
| Right after; after every model command, failed ones included; before a full-weight repo is sent, unless it was just asked (a Server-mode machine can't take one over the link); and on `lepika connect` over a link already open, when no model is known yet | Run `lepika status --json` there: its LePika version, mode, engine, default model and kind of GPU |
| Then, only if the engine there is down | Run `lepika up --engine` there, on your terminal |
| Then | Add one forward: `127.0.0.1:11436` on this computer (`link_port`) to the engine's port on the other's `127.0.0.1` (normally 11434) |
| `lepika model add`, `list` or `rm`; also `lepika`, and a `lepika connect` to a machine with no model, which open its model picker when you are at a terminal | Run that `lepika model` command there, on your terminal |
| Before the connection is used or closed, and on `lepika doctor` | Ask whether the connection is still open |
| `lepika down`, `lepika connect --local` or to anything else, or a link that stopped answering | Close it, and any older one your config no longer names |

- **Those three commands are the only ones it runs on the other machine**, in fixed words.
  Only the model name and `--quant` you typed are added, and a name with anything but
  letters, digits and `. _ : / @ = + -` is refused before `ssh` starts.
  `lepika status --json` and `lepika up --engine` install, download and update nothing
  there; `lepika model add` does what it would at that machine's own keyboard.
- **LePika drops your SSH config's extras for the connection.** It turns off whatever
  your SSH config would add for that host: its port forwards, agent and X11 forwarding, a
  remote or local command.
- **It puts nothing new on the other machine's network**, with one exception: if that
  machine is in Server mode and its owner had already shared it with `lepika expose`,
  starting its engine or adding a model starts its whole stack, and it is shared again as
  before.
- **`ssh` never prompts, and LePika never loosens its checks.** An unknown or changed
  host key ends in an error unless your own SSH config accepts it, and so does a key
  whose passphrase no agent holds, so log in with `ssh` yourself once first.
- **LePika puts no token or key in the command line**, and removes the tokens and keys in
  the first row of [the table above](#one-table-for-every-process) from its environment;
  the rest of your shell's environment is passed on.
- **What is logged stays on this computer.** LePika's log, `~/.lepika/logs/lepika.log`,
  records the machine's name when a link opens, closes or fails, the commands that add
  the forward, start the engine and manage models (with the model's name), and the
  output of a check, status question, forward or close that fails. What the background
  connection prints goes to `~/.lepika/logs/link.log`. The other machine's LePika keeps
  its own log there.
- **This end has no key.** While the link is open, any program on this computer can use
  the engine at `127.0.0.1:11436`, as it could a local Ollama.
- The connection stays open until `lepika down`, `lepika connect --local` or a
  `lepika connect` to anything else, and sends a small keep-alive when idle.

## Your browser

The chat UI runs in your browser, which makes its own choices:

- Reading answers aloud uses your browser's text-to-speech by default, and some
  browsers' voices are online services.
- Voice input uses the local Whisper model, unless you switch speech-to-text to your
  browser's own in OpenWebUI's settings: some browsers' speech recognition is an
  online service.

## Not covered here

LePika controls what it starts. It does not change the telemetry or update checks of
WinGet, Docker Desktop, Homebrew outside LePika's own calls, your browser, or your
operating system.

## How to re-run the network check

You can check all of this on your own machine. Set LePika up first and run `lepika
update` once, so every download is done. Then start a capture on the network
interfaces (not loopback) before `lepika up`:

- **macOS** (`route get default` names the interface, if it isn't `en0`):

  ```sh
  sudo tcpdump -i en0 -n -w lepika.pcap 'not (dst net 127.0.0.0/8)'
  ```

- **Linux:** the same, with your interface in place of `en0` (`ip route` names it).
  In Server mode, capture the Docker bridge too: `docker0`, or the `br-…` interface
  of the `lepika_default` network.
- **Windows**, in an administrator terminal; stop it with `pktmon stop`, and
  `pktmon etl2pcap lepika.etl` turns it into a file Wireshark reads:

  ```powershell
  pktmon start --capture --comp nics -f lepika.etl
  ```

While it runs:

1. `lepika up`.
2. Chat.
3. Upload a PDF and ask about it.
4. Record a voice clip.
5. Ask for an answer that contains an image from another site.
6. `lepika down`, then `lepika up`.
7. Leave it idle for a while.

Then stop the capture and open it in Wireshark, or list the destinations with
`tcpdump -nr lepika.pcap`. **It passes when nothing went to a non-local address
outside an action that needs one** — and none of the steps above needs one, unless
your engine is a remote one you connected to. Over SSH, that one is the machine's SSH port
(22, unless your SSH config says otherwise), keep-alives while idle included, and the DNS
lookup of its name. The capture sees the whole machine, so
the operating system's and other apps' traffic shows up too; the DNS queries
(`tcpdump -nr lepika.pcap port 53`) name what each connection was for.
