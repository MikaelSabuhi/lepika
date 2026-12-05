# Privacy: what LePika lets leave your machine

LePika's rule is simple: nothing leaves your machine unless you asked for it. Chats,
uploads and prompts go only to your own engine: the one on this computer, or the one
you `lepika connect` to. What does reach the internet is a download you started — a
model, an install, an update — and this page lists each one, and every setting
LePika forces to keep the rest at home.

The curated model list ships with LePika; only `lepika update` refreshes it, from
raw.githubusercontent.com.

LePika's own web requests send the generic User-Agent `Mozilla/5.0` — no product
name, version or OS.

Requests to Hugging Face — listing a repo's files or quantizations, downloading its
weights — go without your Hugging Face token. The token is sent only to a repo that
refused an anonymous request (a gated or private one), so a public repo never learns
whose account is downloading it. That covers every token LePika knows of: `HF_TOKEN`,
the one saved in `~/.lepika/config.toml`, and the one `hf auth login` saved on this
machine. In Server mode, vLLM gets the token only while it downloads a repo that
needs one.

Every process LePika starts takes its environment from one table,
[`src/lepika/privacy.py`](https://github.com/MikaelSabuhi/lepika/blob/main/src/lepika/privacy.py).
This page explains that table. It covers Express mode's Ollama and OpenWebUI for now.

## Ollama (Express mode)

Ollama contacts ollama.com every few hours for its cloud features (cloud model
suggestions among them). It turns that off when either of two things says so: the
`OLLAMA_NO_CLOUD` environment variable, or `"disable_ollama_cloud": true` in
`server.json`, in the `.ollama` folder of the home directory of whoever runs the
Ollama server (`envconfig/config.go`). Either way, `lepika doctor` shows whether it is
off.

**The Ollama LePika starts** runs with `OLLAMA_NO_CLOUD=1`, from the same table as
every other process, so its cloud calls are off from its first start.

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
path from that list. Without a
terminal (a script, cron, CI) nothing is asked and nothing is changed. An engine you
`lepika connect` to is never touched.

**The desktop app** (macOS and Windows) also checks ollama.com for updates every
hour, and that check can't be turned off. The only way to stop it is to quit the app
and turn off "Open at login". `lepika doctor` lists the app while it runs.

**On Windows**, LePika never installs the desktop app: it installs Ollama's standalone
build into `~/.lepika/ollama`, downloaded anonymously from Ollama's GitHub release,
which checks for no updates; `lepika update` downloads a newer release only when there
is one.

## OpenWebUI (Express mode)

OpenWebUI reads hundreds of environment variables, and many of them send data out:
provider keys, extra engine URLs, webhooks, proxies, telemetry endpoints. So LePika
does not hand it your shell's environment. It starts OpenWebUI from only what a
process needs to run (`PATH`, `HOME`, the locale, the temp dir, the Windows system
variables, uv's own paths and your TLS certificate settings), then sets the values
below on top. A value in your shell never overrides one of them.

References are to open-webui 0.13.3's `site-packages`, where each setting is read.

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
says to run `lepika update` while online.

Like any Hugging Face download, the request carries a User-Agent naming the
`huggingface_hub` and Python versions.

### What the Content-Security-Policy blocks

LePika sets OpenWebUI's `CONTENT_SECURITY_POLICY`
(`open_webui/utils/security_headers.py:44`) so the page loads from itself only. Your
browser refuses anything the page would load from another site: images, fonts,
scripts, audio and video, embedded frames, and connections. Loading an image tells
its site who is chatting and when, so this is on purpose — but it is visible: **an
image from another site in a model's answer does not show.**

### What you can still ask OpenWebUI to fetch

Some features fetch something because you asked for it, and have no switch to turn
off. They are listed so nothing surprises you:

- A URL or YouTube link you paste into a chat is fetched by OpenWebUI, from your
  machine, to read its content.
- Importing a tool, function or skill "from URL" downloads it from that URL.
- An admin downloading a model from OpenWebUI's admin panel pulls it through your
  engine from its registry.
- A webhook an admin sets in OpenWebUI receives the events it is set up for.
- The browser's text-to-speech (OpenWebUI's default for reading answers aloud) is your
  browser's: some browsers' voices are online services.
