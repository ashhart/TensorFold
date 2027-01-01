# TensorFold Quick Start

This guide covers installing TensorFold on macOS, Linux (NVIDIA CUDA and AMD ROCm / HIP), and Windows, starting a
verified and persistent local server, and wiring TensorFold into coding agents and MCP clients.

## Install TensorFold

### macOS (Apple Silicon)

Install with Homebrew (creates `tensorfold` and `tensorfold-native` on `PATH`):

```sh
brew install ashhart/tensorfold/tensorfold
```

Or install the signed macOS release archive with the signature-verifying installer:

```sh
V=1.5.2
curl -fsSLO "https://raw.githubusercontent.com/ashhart/TensorFold/v$V/packaging/install.sh"
sh install.sh --version "$V" --modify-path
export PATH="$HOME/.local/bin:$PATH"
tensorfold start --check
```

The installer verifies the Ed25519 signature on the release's `.sha256` file with the TensorFold release key before it
trusts that file's SHA-256, then checks the archive against it before extracting. The Ed25519 signature is the integrity
control: `shasum -a 256 -c` on a `.sha256` file fetched beside the archive only catches a damaged download, not a
replaced one. `--modify-path` adds the install directory to your shell profile; leave it out to edit `~/.zshrc` or
`~/.bashrc` yourself.

### Linux with an NVIDIA GPU

Needs glibc 2.28 or newer and NVIDIA driver R580 or newer (CUDA 13.0). See [platform setup](run-guide.md#platform-setup)
for archive requirements. The same installer picks the `linux-x86_64` or `linux-aarch64` archive and verifies its
Ed25519 signature and SHA-256 before extracting:

```sh
V=1.5.2
curl -fsSLO "https://raw.githubusercontent.com/ashhart/TensorFold/v$V/packaging/install.sh"
sh install.sh --version "$V" --modify-path
export PATH="$HOME/.local/bin:$PATH"
tensorfold start --check
```

#### DGX Spark / RTX Spark (`sm_121`) and Blackwell (`sm_120`) zero-chore preflight

Release archives include prebuilt kernels for Blackwell discrete cards (`sm_120`: RTX 5090, RTX PRO 6000) and
NVIDIA GB10 unified-memory systems (`sm_121`: DGX Spark and OEM RTX Spark systems). All serving paths keep verbatim
BF16 KV cache by default under the Zero-Lossy Pledge.

- **Single node (`1x GB10` or `1x sm_120`):** run `tensorfold doctor` and `tensorfold device` to confirm driver R580+,
  compute capability, and memory headroom, then start with `tensorfold start --check`.
- **Multi-Spark ConnectX-7 clusters (`2x-4x GB10`):** validate RDMA link state, RoCE v2 IPv4 GID indices, uniform
  MTU, dual-HCA pairing, `TF_ROCE_HCA` limits, and `chmod 600` rank secrets with
  `python3 tools/spark_roce_doctor.py --tp 2 --rank 0 --rank-secret "$PWD/rank.key"` (use `--tp 3` or `--tp 4` for
  larger setups) and follow [multi-gpu-spark-cluster.md](recipes/multi-gpu-spark-cluster.md).
- **Roofline and exactness audit:** verify checked-in `sm_120` (`1,792 GB/s`) and `sm_121` (`273 GB/s`) performance
  receipts with `python3 tools/cuda_roofline_check.py --strict`.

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
