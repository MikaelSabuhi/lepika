# Server mode

Everything in one readable `docker compose` file, for the box under the desk:

```sh
lepika --mode server            # or pick 🐳 in the wizard when Docker is present
```

Server mode is asked about only when Docker is already installed; LePika never asks
you to install Docker.

| Platform | GPU used | Stack |
| --- | --- | --- |
| Linux + NVIDIA | CUDA (needs NVIDIA Container Toolkit) | OpenWebUI + Ollama containers, + vLLM for full-weight repos |
| Linux (no GPU) | CPU | Same; LePika warns you it will be slow |
| Windows + NVIDIA (Docker Desktop) | CUDA via WSL2 | Same |
| macOS (Docker Desktop) | CPU only — containers can't use Metal; use Express for the GPU | Same |

On Docker Desktop (macOS and Windows) containers run in a VM with its own memory
limit, often half the machine's: under 8 GB on a 16 GB Mac. The model list and the
quantization picker size models against that limit, not your RAM; raise it in Docker
Desktop → Settings → Resources to fit bigger ones.

## The stack

The stack lives in `~/.lepika/stack/`. LePika owns `compose.yml`; you own `.env`
(created private, `0600`). Pin a version by editing it —
`LEPIKA_OLLAMA_IMAGE='ollama/ollama:0.11.4'` — and LePika keeps your pins on every
`lepika up` / `lepika update`. Every name in `.env` starts with `LEPIKA_`; a file from
an older LePika (`OLLAMA_IMAGE=…`) is moved to the new names, pins included, by the
first Server-mode command that runs compose (`lepika up`, `down` or `update`). A
`LEPIKA_` variable in your shell never overrides `.env`, and the privacy settings are
fixed in `compose.yml` itself. Models and chats live in named Docker volumes and
survive `lepika down`.

`lepika up` downloads container images only the first time it needs them — the first
start, or a profile you just switched on, like `lepika expose`'s proxy. Once they are
on the machine, `up` starts them without contacting any image registry; `lepika
update` is what fetches newer ones. vLLM downloads a full-weight model on its first
start, and as soon as it has, LePika restarts it offline from the downloaded copy —
so a reboot never sends it back to Hugging Face. `lepika update`, or switching to a
different model, goes online for that one download the same way. OpenWebUI runs
offline, so the models behind document uploads and voice input must already be in its
volume; the default image ships them. When they are missing (a volume from an older or
slimmer image), `lepika up` or `lepika update` downloads them once, anonymously, into
the container and restarts OpenWebUI; a failed download leaves chat working and says to
run `lepika update` while online.

Both modes serve the UI on the same port, so switching between them stops the stack
you're leaving before it starts the one you're moving to — including the native Ollama
LePika started for Express, since the Server stack wants that port. An Ollama you
installed and run yourself is never stopped.

## Security

Nothing LePika starts listens beyond localhost in either mode — Express starts
OpenWebUI on `127.0.0.1`, and the Server stack publishes every port there too — until
you run `lepika expose`. Then the chat UI needs a sign-in (first sign-up is the admin)
and the engine API needs the generated key. The key lives only in
`~/.lepika/stack/.env` (mode `0600`) on the box and in `~/.lepika/config.toml`
(`0600`) on machines you connected from; it is never written to logs. Found a security
problem? [SECURITY.md](../SECURITY.md) says how to report it privately.

## Use a GPU box from your laptop

The chat UI runs where you are; the models run where the GPU is.

### Over SSH

If `ssh gpu-box` logs you in without a password prompt (a key or an agent), one command
on your Mac or Linux laptop is all it takes, once `lepika` has been set up on the box
(a LePika newer than 0.3.0, there as here):

```sh
lepika connect gpu-box       # an SSH alias, a host name or user@host; opens the chat
lepika up                    # later: reopens the link, and starts the box's engine if it is down
lepika model add             # opens the box's model picker, sized for the box
lepika down                  # stops the UI here and closes the link
lepika connect --local       # back to this machine
```

Nothing new is shared with the network, with one exception: a Server-mode box that was
already shared with `lepika expose` is shared again when its stack starts. The box needs
no `lepika expose`, no key and no Docker, and the link changes nothing about how its
engine listens. Your chats travel inside the SSH connection, which ends on your laptop
at `127.0.0.1:11436`. If another program has that port, set `link_port` in
`~/.lepika/config.toml` and connect again.

LePika runs three fixed commands of the box's own LePika, and nothing else there:

- `lepika status --json`, to learn what the box has: when it opens the link, after every
  model command, before it sends a full-weight repo (a Server-mode box can't take one over
  the link) unless it has just asked, and when you run `lepika connect` again over an open
  link and no model is known yet.
- `lepika up --engine`, if its engine is down, which starts it (on a Server-mode box, the
  whole stack, shared on the network again if `lepika expose` was on there).
- `lepika model add`, `list` or `rm`, when you run that command on the laptop.
  `lepika model add` does on the box whatever it does at the box's own keyboard: it
  downloads the model and what that needs to run, and on a Server-mode box it also
  brings the stack up to date ([model
  guide](models.md#on-a-machine-you-linked-over-ssh)).

The first two install, download and update nothing there, and `lepika update` on the
laptop does not update the box's engine: run it on the box for that. A box without
LePika, or not set up yet, is refused with the command to run, and so is one that uses
another machine's engine or serves a full-weight repo on vLLM.

The box's default model becomes yours, and a model you add or remove from the laptop
changes the box's default too. If the box has none, `lepika connect` opens its model
picker; without a terminal (a script) it only says how to add one. The link does not
repair itself: after your laptop sleeps or the box restarts, run `lepika up`.

On a box with no screen, `lepika up --engine` starts just the engine: no browser, no
questions, and in Express mode no chat UI. In Server mode the engine is part of the stack,
so all its containers start, chat UI included, but the command is done once the engine
answers. It never downloads anything: when Ollama, Docker, a container image or vLLM's
copy of the model is missing, it starts nothing and says what to run on the box.

This laptop has to be in Express mode, and a Windows laptop can't open the link yet; the
box can run either mode. What LePika asks of `ssh`, exactly, is in the
[privacy page](privacy.md#over-ssh).

### Over the network, with a key

For everything else (a Windows or Server-mode laptop, a box you can't SSH to), the box
can share its engine on your network:

```sh
lepika expose                         # on the box: prints the connect line, and the key on its own line
lepika connect http://gpu-box:11435   # on your laptop: paste the key when asked
lepika up                             # UI here, models there
lepika connect --local                # back to this machine
```

`lepika connect` asks for the key, with typing hidden, only when the engine says it
needs one — so the key never lands in your shell history. In a script, set
`LEPIKA_ENGINE_KEY` instead. A key with spaces, quotes, backslashes or braces is
refused.

`lepika expose` (Server mode) puts a small Caddy proxy in front of the engine on port
`11435`: only requests carrying the generated key get through. The proxy removes that
key before passing a request on, along with the caller's address (`X-Forwarded-*`):
the engine sees neither. It shares the engine this machine runs, or a remote one it is
connected to — with that engine's own key, if it has one. It prints the address this
box would dial out on, plus every other address it answers on when there is more than
one — the one your laptop can reach is not always the first.

**This way is unencrypted HTTP.** The key and your chats cross the network as plain text,
so use it only on a network you trust, or use SSH instead.

`--show` reprints the connect line and the key, `--rotate` issues a new key (machines
that already connected have to run `lepika connect` again and paste it), `--off` goes
back to localhost only. If the box runs a full-weight repo on vLLM, `lepika expose`
prints an OpenAI-compatible URL instead of a `connect` line. An OpenAI connection added
in the admin panel of an OpenWebUI that LePika runs does not survive a restart: every
start goes back to the one engine LePika set.

LePika never installs, starts or stops an engine you reach by URL — it only checks that
it answers, and says so plainly when it doesn't. If the chat UI is already
running, `lepika connect` restarts it so the switch takes effect right away.
