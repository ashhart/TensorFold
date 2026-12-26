# TensorFold Quick Start

This guide covers installing TensorFold on macOS, Linux (NVIDIA CUDA and AMD ROCm / HIP), and Windows, starting a
verified and persistent local server, and wiring TensorFold into coding agents and MCP clients.

## Install TensorFold

### macOS (Apple Silicon)

Install with Homebrew (creates `tensorfold` and `tensorfold-native` on `PATH`):

```sh
brew install ashhart/tensorfold/tensorfold
```

Or download, verify, extract, and symlink the signed macOS release archive onto `PATH`:

```sh
sh -c 'set -e
V=1.4.4
P=macos-arm64
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$P.tar.gz"
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$P.tar.gz.sha256"
shasum -a 256 -c "tensorfold-$V-$P.tar.gz.sha256"
tar -xzf "tensorfold-$V-$P.tar.gz"
mkdir -p "$HOME/.local/bin"
ln -sf "$PWD/tensorfold-$V-$P/bin/tensorfold-native" "$HOME/.local/bin/tensorfold"
"$PWD/tensorfold-$V-$P/bin/tensorfold-native" start --check'
export PATH="$HOME/.local/bin:$PATH"
```

Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc` or `~/.bashrc` so future terminals find `tensorfold` automatically.

### Linux with an NVIDIA GPU

Needs glibc 2.28 or newer and NVIDIA driver R580 or newer (CUDA 13.0). See [platform setup](run-guide.md#platform-setup)
for archive requirements.

```sh
sh -c 'set -e
V=1.4.4
case "$(uname -m)" in
  aarch64|arm64) PLATFORM=linux-aarch64 ;;
  x86_64) PLATFORM=linux-x86_64 ;;
  *) echo "No release archive for this CPU" >&2; exit 1 ;;
esac
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz"
curl -fLO "https://github.com/ashhart/TensorFold/releases/download/v$V/tensorfold-$V-$PLATFORM.tar.gz.sha256"
sha256sum -c "tensorfold-$V-$PLATFORM.tar.gz.sha256"
tar -xzf "tensorfold-$V-$PLATFORM.tar.gz"
mkdir -p "$HOME/.local/bin"
ln -sf "$PWD/tensorfold-$V-$PLATFORM/bin/tensorfold-native" "$HOME/.local/bin/tensorfold"
"$PWD/tensorfold-$V-$PLATFORM/bin/tensorfold-native" start --check'
export PATH="$HOME/.local/bin:$PATH"
```

### Linux with an AMD GPU (ROCm / HIP)

Build from source on Linux x86_64 with ROCm/HIP installed (`hipcc`, `libamdhip64.so`, user in `render` and `video`
groups) and Zig 0.17.0. Pick the exact `-Dgpu` target reported by `rocminfo` (for example `gfx1201` for Radeon AI PRO
R9700, `gfx1151` for Strix Halo, `gfx1100` for RX 7900). See [Linux and AMD (ROCm / HIP)](../RUNBOOK.md#linux-and-amd-rocm--hip)
for Ubuntu 24.04/26.04 prerequisites, `ldconfig`/`TENSORFOLD_HIP`, and multi-GPU selection (`HIP_VISIBLE_DEVICES`):

```sh
zig build -Dgpu=gfx1201 -Dhipcc=/opt/rocm/bin/hipcc
./zig-out/native-hip/bin/tensorfold-native serve /path/to/model --name local-model --host 127.0.0.1 --port 8080
```

To invoke `tensorfold` directly in later steps from a HIP source build, symlink
`./zig-out/native-hip/bin/tensorfold-native` into `~/.local/bin/tensorfold` (or call `./zig-out/native-hip/bin/tensorfold-native`
explicitly).

### Windows (PowerShell)

Native CUDA and HIP builds on Windows are built from source with Zig 0.17.0, CUDA 13.0, and the MSVC C++ workload
(`cl.exe`). Pick `-Dsm` for your GPU (for example `86` for RTX 30, `89` for RTX 40, `120` for RTX 50, `121` for GB10 /
RTX Spark N1X) as explained in the [Windows guide](WINDOWS.md).

From an x64 Native Tools Command Prompt (`cmd.exe`):

```bat
zig build native install -Dsm=89 -Dstrip=true ^
  -Dnvcc="%CUDA_PATH%\bin\nvcc.exe" && zig-out\native\bin\tensorfold-native.exe start --check
```

From PowerShell (inside Developer PowerShell for VS so `cl.exe` is on `PATH`):

```powershell
zig build native install -Dsm=89 -Dstrip=true "-Dnvcc=$env:CUDA_PATH\bin\nvcc.exe"; if ($LASTEXITCODE -eq 0) { .\zig-out\native\bin\tensorfold-native.exe start --check }
```

Use `.\zig-out\native\bin\tensorfold-native.exe` for subsequent commands on Windows (or add `zig-out\native\bin` to
`$env:PATH`). For standalone Windows Vulkan release archive packaging and qualification, see
[standalone release steps](../packaging/STANDALONE.md).

### Release packaging and verification scripts

Release packaging definitions, the Homebrew formula template, and standalone archive qualification tools live in:

- [packaging/README.md](../packaging/README.md): native macOS and Linux release archives and checksums.
- [packaging/homebrew/tensorfold.rb.in](../packaging/homebrew/tensorfold.rb.in): Homebrew formula template for Apple Silicon.
- [packaging/STANDALONE.md](../packaging/STANDALONE.md): standalone Windows Vulkan and macOS archive packaging.
- `tools/release/smoke.sh`: standalone archive verification script (checks SHA-256, layout, `--version`, and `--help`).

## Start a verified and persistent local server

`tensorfold start --check` picks a catalog model that fits this machine, downloads its pinned checkpoint after
confirmation, prints one verified reply, and **stops the server**. Model weights have their own licenses.

To serve persistently for a coding agent, export a nonempty `TENSORFOLD_API_KEY` and run `tensorfold start` in
**Terminal 1** (this terminal remains occupied until Ctrl-C):

```sh
export TENSORFOLD_API_KEY="local-dev-key"
tensorfold start --check && tensorfold start
```

You can also inspect hardware support (`tensorfold device`), list cached checkpoints (`tensorfold models`), check memory
fit (`tensorfold fit MODEL`), or serve a specific checkpoint explicitly (`tensorfold serve MODEL --name local-model`).

### Check this machine against the Golden-10

`tensorfold doctor --golden10` reads this machine (no network) and judges ten flagship model and backend pairs with
the same audited fit engine as `fit --recommend`: fits, tight, OOM risk, or another backend. Pairs whose
sizes are not audited yet say `not_audited` instead of a guess; `tensorfold fit DIR` prices such a checkpoint from
its own files. Other audited models that fit are listed as experimental.

```sh
tensorfold doctor --golden10 --receipt golden10.json --snapshot session.tfsnap
tensorfold doctor --check-receipt golden10.json
```

`--receipt` writes a local JSON receipt and never overwrites a file. It holds the SHA-256 of its body, the rows,
this run's measured time and peak memory, and `not_measured` wherever nothing was measured. `--snapshot` checks a
frozen [agent session](agent-hibernation.md) without a model: its checksum, a thaw, a refreeze to the same state
hash and a fork linked to it. `--json` prints the same receipt.

## Connect a coding agent

In **Terminal 2**, ensure `$HOME/.local/bin` is on `PATH` (for archive installs unless added to your shell profile),
export the same `TENSORFOLD_API_KEY`, and wire one of the five main coding agents while Terminal 1 keeps serving.
`tensorfold setup` preserves unrelated keys and custom fields, writes atomically with `0600` permissions (preserving
restrictive modes), validates TOML/JSON before replacing files, refuses symlink escapes, and wires `tensorfold mcp`
where supported:

```sh
export PATH="$HOME/.local/bin:$PATH"
export TENSORFOLD_API_KEY="local-dev-key"
tensorfold setup claude-code --apply   # ~/.claude/settings.json (uses TENSORFOLD_API_KEY) + ~/.claude.json (MCP)
tensorfold setup codex --apply         # ~/.codex/config.toml (Responses API via env_key + MCP)
tensorfold setup cursor --apply        # ~/.cursor/mcp.json (MCP) + Settings UI instructions
tensorfold setup opencode --apply      # ~/.config/opencode/opencode.json (provider + MCP)
tensorfold setup continue --apply      # ~/.continue/config.json (model + MCP)
```

List all supported agents (including snippet-only shell/CLI agents):

```sh
tensorfold setup --list
```

Useful workflow flags:

- `--dry-run`: preview the exact merged file without writing to disk (redacts configured and pre-existing credentials).
- `--check`: verify that endpoint, model, credentials, and MCP wiring are usable (exits `0` when ready, `1` otherwise).
- `--uninstall`: restore or remove only TensorFold-owned entries while preserving pre-existing user configuration.
- `--url URL` and `--model MODEL`: target a custom endpoint or served model name.
- `--no-mcp`: leave MCP configuration untouched on apply and uninstall (for Cursor, prints Settings UI instructions without modifying `~/.cursor/mcp.json`).

For temporary per-process environment wiring without editing config files, use `tensorfold launch claude --model local-model`
(or `codex`, `opencode`, `hermes`). See [Claude Code guide](claude-code.md) for prompt-cache and context-window tips.

### Add MCP tools directly

`tensorfold mcp` exposes hardware inspection, model downloads, and server lifecycle tools over Model Context Protocol:

```sh
claude mcp add tensorfold -- tensorfold mcp
```

See [the MCP guide](mcp.md) for all tools, timeouts, and manual client configs.

## Send a request

With the persistent server running, replace `<served-name>` with the model id reported by `/v1/models`:

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $TENSORFOLD_API_KEY" \
  -d '{"model":"<served-name>","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":128,"temperature":0}'
```

The server also answers `/v1/completions`, `/v1/responses`, and Anthropic `/v1/messages`. See [the API guide](api.md).

## Terminal chat

Chat directly from your terminal in one command (starts a local server, streams replies, and stops on `/bye` or Ctrl-D):

```sh
tensorfold chat mlx-community/Qwen3.5-2B-MLX-4bit
```

To chat against an already-running server or run a one-shot script prompt:

```sh
tensorfold chat --url http://127.0.0.1:8080
echo "Say hello." | tensorfold chat --url http://127.0.0.1:8080
```

See [the chat guide](chat.md) for slash commands and forwarded serve flags.

## Next steps

- [First-10-minute local self-check](first-run-check.md): zero-phone-home readiness diagnostic (`tools/first_run_check.py`) with JSON/Markdown receipts.
- [5-minute agent hibernation demo](agent-hibernation-demo.md): freeze, `SIGKILL`, thaw, 4-way fork, and verify signed receipts ([reference](agent-hibernation.md)).
- [Run guide](run-guide.md): parallel requests, exact decoding, context compaction, and every `serve` flag.
- [Supported models](supported-models.md): qualified checkpoints by hardware family and disk discovery.
- [Installation runbook](../RUNBOOK.md): detailed macOS, CUDA, and AMD ROCm / HIP setup and troubleshooting.
- [TensorFold Web](web.md) and [the Mac app](../app/README.md): desktop and browser interfaces.
