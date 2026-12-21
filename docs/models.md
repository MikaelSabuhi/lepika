# Model guide

One field, three shapes. The wizard and `lepika model add` both take all of them:

```sh
lepika model add qwen3:8b                          # any tag from the Ollama library
lepika model add hf.co/unsloth/gemma-3-4b-it-GGUF  # any GGUF build on Hugging Face
lepika model add Qwen/Qwen3.8-27B                  # full-weight repo — imported into Ollama, or vLLM in Server mode
```

Run `lepika model add` with no argument and you get the curated list filtered to your
RAM, so there is no guessing whether a 27B fits in 16 GB. Paste a `huggingface.co/…`
link of either kind and LePika works out which it is.

## Choosing the quantization

A GGUF repo usually ships a dozen builds of the same weights at different sizes.
Leave the `:TAG` off and LePika lists them, sized against your machine, with the one
it recommends marked ★ — Enter takes it, a number picks another:

```
      Quantizations of unsloth/Qwen3.8-27B-GGUF
┏━━━┳━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┓
┃ # ┃ Quant       ┃    Size ┃ Fit (17 GB GPU)      ┃
┡━━━╇━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━┩
│ 1 │ UD-IQ2_M    │  9.8 GB │ fits your GPU        │
│ 2 │ UD-Q3_K_XL ★│ 13.1 GB │ fits your GPU        │
│ 3 │ UD-IQ4_XS   │ 14.3 GB │ GPU + some CPU       │
│ 4 │ UD-Q4_K_M   │ 16.5 GB │ GPU + some CPU       │
│ 5 │ UD-Q6_K     │ 22.0 GB │ mostly CPU — slow    │
└───┴─────────────┴─────────┴──────────────────────┘
3 larger builds hidden — too big for your 32 GB RAM.
Pick a number [2]:
```

"Fits your GPU" leaves a fifth of the GPU's memory for the 16k context window.
The ★ is the largest quantized build that fits there (F16/BF16 are listed, never
recommended). Builds too big for your RAM are hidden. If the Hub cannot be reached
(offline), Ollama picks its own default, as before. A gated repo's file list is
public, so its picker works the same way.
Know the tag you want? `hf.co/<org>/<repo>:Q4_K_M` skips the question entirely.
Running without a terminal, say in a script? The ★ is taken for you.

## Full-weight (safetensors) repos

The third shape is the original safetensors release. Where it runs:

| Platform | Support |
| --- | --- |
| macOS (Apple Silicon), Express mode | Out of the box |
| Linux / Windows, Express mode | 64-bit x86 (amd64) NVIDIA GPU with a CUDA 13+ driver (`nvidia-smi` prints it top right) |
| Linux + NVIDIA, Server mode | The same ref runs on vLLM instead |
| Anywhere else | Refused, with a pointer at the GGUF build |

In Express mode LePika downloads the repo and imports it into Ollama with 4-bit
quantization — `nvfp4`, or `--quant int4` if you'd rather have that one. Say yes to the
size it shows first: a 27B is ~55 GB to download and ~15 GB once imported, and the
download is deleted after a successful import. While the import runs you need about
1.3× the download free — ~72 GB for that 27B.

On NVIDIA, the first import also installs Ollama's MLX engine bundle (~1 GB, once, and
a `sudo` prompt on Linux if Ollama lives somewhere you don't own).

## Weights already on disk

```sh
lepika model import ~/models/Qwen3.5-2B
```

imports safetensors weights you already downloaded into Ollama and makes them the
default (`--name` to pick the name, `--quant` to pick the quantization). The folder is
only read, never modified or deleted.

## On a machine you linked over SSH

After [`lepika connect <ssh-host>`](server-mode.md#over-ssh), `lepika model add`, `list`
and `rm` run on that machine, in your terminal:

```sh
lepika model add             # its picker: the models and builds that fit its GPU and RAM
lepika model add qwen3:14b   # downloaded there, and the default on both machines
lepika model rm qwen3:14b    # deleted there
```

That machine's own LePika does the work. It sizes models for its own hardware, downloads
them over its own network, asks for a Hugging Face token there when a repo needs one, and
keeps that token in its own config. A full-weight repo can also bring Ollama's MLX engine
(~1 GB, and perhaps a `sudo` prompt), as it would at that machine's keyboard. Plain
`lepika` opens the same picker, then the chat.

- **With no terminal** (a script), name the model: there is nobody to answer the picker.
- **Names** can use letters, digits and `. _ : / @ = + -` only.
- **A Server-mode machine** takes Ollama tags and GGUF builds this way, not full-weight
  repos: it would serve them on vLLM, which the link can't carry yet.
- **`lepika model import`** is refused, as the folder has to be on that machine: copy it
  there and import it there.

## Gated and private repos

Gated Hugging Face repos need two things: the licence accepted on the repo's page
(signed in to Hugging Face), and a read token from
[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) — export
`HF_TOKEN` or answer the one-time prompt. The prompt needs a terminal, since the token
is typed with echo off; with none (a pipe, CI, cron) only `HF_TOKEN` works. A private
repo needs a token that can read it, set beforehand as `HF_TOKEN`, already saved, or
the one `hf auth login` saved: LePika can't tell a private repo from a typo, so it
never prompts for one. Every repo is asked without the token first; the token goes
only to one that refuses.
The token is stored in `~/.lepika/config.toml` (mode `0600`); Server mode keeps it in
`stack/.env` (also `0600`). It is never written to logs.

Ollama cannot pull a gated or private GGUF repo itself, so LePika downloads the build
with your token into `~/.lepika/hf` and loads it into Ollama under the name you typed —
on a remote engine (`lepika connect <url>`) too:

```sh
lepika model add hf.co/<org>/<repo>:Q4_K_M
```

- **The tag** names the build: its quantization (`Q4_K_M`), or its file name without
  `.gguf`. A repo with a single build needs no tag; with several, LePika lists them.
- **Disk:** about 2.2× the build free in Express mode (the download plus Ollama's
  copy), 1.1× on a remote engine or in Server mode. The download is deleted once Ollama
  has the model, and kept if the build fails, so running the same command resumes it.
- **Not yet:** builds split across several `.gguf` files. On a remote engine the chat
  template's tool support is not checked.
