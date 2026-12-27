# Experimental DeepSeek-V4.1 on Apple Silicon (Metal)

DeepSeek-V4.1 (`model_type: "deepseek_v41"`) is served on Apple Silicon Macs by the dedicated `tensorfold-dsv41`
binary rather than the standard `tensorfold` binary. The native Metal path remains experimental and requires
`TF_EXPERIMENTAL=deepseek` while whole-model serving qualification is in progress.

## Get `tensorfold-dsv41`

macOS arm64 release archives include `bin/tensorfold-dsv41` beside the main binary, and the installer puts it beside
`tensorfold`. The 256 GB EXL3 + Engram run [below](#serving-an-exl3-pack-with-engram-on-a-256-gb-mac) used a
build from source, so build from source to repeat it.

### Prerequisites for a source build

- **Zig 0.17.0 exactly**: the version in `.zig-version`. `build.zig` stops with a compile error under any other
  Zig version, and `build.zig.zon` names the same minimum.
- **Xcode with its Metal toolchain**: `xcrun metal` must run. The Command Line Tools alone cannot build the metallibs.
- **An Apple Silicon Mac**: build on the Mac that will serve.

### Build

```sh
zig version   # must print 0.17.0
xcrun metal --version
zig build dsv41-metal-serve
```

This installs `zig-out/bin/tensorfold-dsv41`. If you place `tensorfold-dsv41` beside `tensorfold` (or on `PATH`),
running `tensorfold serve` on a `deepseek_v41` checkpoint automatically hands off to `tensorfold-dsv41` with all
CLI arguments preserved.

## Supported checkpoint packs

- **TFQ packs** (such as `DeepSeek-V4.1-Flash-1214-TFQ`): checkpoints with `moe_L{ll}.tffp6` routed expert sidecars
  beside FP8 dense/shared weights and MXFP4 DSpark weights. `tensorfold-dsv41` detects `moe_L00.tffp6`
  automatically and dispatches the native Metal TFQ routed MoE kernels.
- **Release FP8/MXFP4 packs**: served with DSpark speculative drafting enabled by default.
- **EXL3 packs**: DSpark drafts run when the pack keeps the whole drafter (`mtp.*`) either as trellis groups or unconverted in
  the release's FP8/MXFP4; a drafter stored both ways is refused at boot (`MixedDsparkStorage`), so pass `--no-drafts` for it.

## Serving a TFQ pack on a 96 GB Mac (for example M3 Ultra)

By default, `tensorfold-dsv41` sizes for 4 parallel slots, a 262,144-token context ceiling, and a 4 GiB prompt
cache. On a 96 GB Apple Silicon Mac, keep KV and prompt-cache overhead compact with `--parallel 1`,
`--context 32768`, and `--prompt-cache-gib 1`:

```sh
TF_EXPERIMENTAL=deepseek zig-out/bin/tensorfold-dsv41 serve /path/to/DeepSeek-V4.1-Flash-1214-TFQ \
  --parallel 1 \
  --context 32768 \
  --prompt-cache-gib 1
```

Once `tensorfold-dsv41` is beside `tensorfold` or in `PATH`, the same command works through `tensorfold serve`:

```sh
TF_EXPERIMENTAL=deepseek tensorfold serve /path/to/DeepSeek-V4.1-Flash-1214-TFQ \
  --parallel 1 \
  --context 32768 \
  --prompt-cache-gib 1
```

## Serving an EXL3 pack with Engram on a 256 GB Mac

EXL3 packs (such as `DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`) pair with NVMe-streamed Engram tables via
`TF_DSV41_ENGRAM_DIR`. Because DeepSeek-V4.1 uses compressed MLA/CSA2 KV state, a 256 GB Mac (for example an
M5 Ultra) fits full 1M-token context (`--context 1048576`) in unified memory alongside the EXL3 weights (and supports
`--parallel 4`, using `TF_DSV41_POOL_TOKENS` when sharing a single KV pool across slots).

### Download the tested pair

These two public Hugging Face repositories are the pair the clean run used:

- EXL3 weights: [Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw)
- Packed Engram tables: [Sibbers/DeepSeek-V4.1-Flash-1214-engram-packed](https://huggingface.co/Sibbers/DeepSeek-V4.1-Flash-1214-engram-packed)

```sh
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw
hf download Sibbers/DeepSeek-V4.1-Flash-1214-engram-packed \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1214-engram-packed
```

No revision is pinned for either repository yet, so these commands fetch each repository's current `main`.

### Serve

```sh
TF_EXPERIMENTAL=deepseek \
TF_DSV41_ENGRAM_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214-engram-packed" \
zig-out/bin/tensorfold-dsv41 serve ~/models/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --context 1048576
```

A community clean run of this command on a 256 GB Mac served a completion at the full 1,048,576-token context
with the default exact prefill. It used about 195 GiB of a 230 GiB memory budget and reported healthy after about two
minutes. That run checked the default exact prefill only; it did not check `twosum`, `turbo` or draft autoskip.

### EXL3 prefill modes: which one to use

- **Default exact prefill (`0-ULP`; leave `TF_EXL3_PREFILL_TENSOROPS` unset or `0`)**: use this unless you have
  measured a reason not to. It is the mode the clean run checked. On Apple10+ / Metal 4 GPUs, `TF_EXL3_PREFILL_OZAKI`
  is on by default and runs Ozaki-II V2 exact-rounded dense, shared, and routed MoE projections across all row
  counts (`rows = 1..N`) with exact `drafted == plain` parity. Set `TF_EXL3_PREFILL_OZAKI=0` to disable Ozaki
  pipelines and scratch allocations.
- **`TF_EXL3_PREFILL_TENSOROPS=twosum`** (`1`, `true` and `on` mean the same): opt-in, experimental. Compensated
  TwoSum FP16->FP32 tensor-unit prefill for higher prefill throughput while keeping tight long-context recall. It
  replaces the default's large-row Ozaki-II V2 path, so prefill is not bit-identical to the `0-ULP` default.
- **`TF_EXL3_PREFILL_TENSOROPS=turbo`**: opt-in, experimental. Maximum prefill throughput on Metal 4 tensor units,
  trading long-context precision (higher NLL and lower needle recall at long context) for speed. Not bit-identical.

Any other `TF_EXL3_PREFILL_TENSOROPS` value refuses startup.

### Draft autoskip (`TF_DSV41_DRAFT_AUTOSKIP`)

Draft autoskip is off by default. It decides which decode rounds run DSpark drafts; it does not change prefill.
Host tests check that replies keep the same tokens in every mode.

| Value | Behavior |
| --- | --- |
| unset, `0`, `false`, `off` | Off (default): drafting follows the normal draft policy. |
| `1`, `true`, `on`, `auto` | Measured skipping, only while exactly one stream is decoding. |
| `2`, `always`, `plain` | Every round decodes plain, with no drafts, at any stream count. |

Any other value refuses startup. In `auto` mode, after each drafted round the server compares that round's
measured speed, (accepted drafts + 1) tokens over its time plus the drafter's cost, with the plain decode speed.
The plain speed starts from the cost table, capped at 60 tokens/s, and becomes a running average once plain
rounds are measured. A drafted round that is not at least 2% faster than plain pauses drafting for 16 plain
rounds. The next drafted round is a probe: if it loses too, the pause doubles (32, 64, then at most 128 rounds);
if it wins, drafting resumes and the next pause starts again at 16. If a pause ends with fewer than 256 reply
tokens left, no probe runs and the rest of the reply decodes plain. With two or more decoding streams, `auto`
neither measures nor skips.

## Engram tables and `engram-token-map.bin`

When the checkpoint defines Engram layers (`engram_layer_ids`), startup loads both `engram-token-map.bin` and the
packed Engram row shards with their `engram-manifest.json` verification file:

- **Token map with assets set**: `TF_DSV41_ASSETS` is authoritative. Startup reads
  `$TF_DSV41_ASSETS/engram-token-map.bin`; any read failure refuses startup with no fallback.
- **Token map when `TF_DSV41_ASSETS` is unset**: Startup reads `<MODEL_DIR>/engram-token-map.bin` first.
  Only `FileNotFound` falls back to `<ENGRAM_DIR>/engram-token-map.bin`. Other read errors refuse startup.
- **Engram row directory lookup order**: `TF_DSV41_ENGRAM_DIR` (when set), otherwise `engram_table_dir` from
  `config.json` (resolved relative to `<MODEL_DIR>` when relative).

If `engram-token-map.bin` is not bundled beside the checkpoint, generate it on the CPU:

```sh
zig build dsv41-assets
zig-out/bin/tf-dsv41-token-map \
  --tokenizer /path/to/MODEL/tokenizer.json \
  --config /path/to/MODEL/config.json \
  --output /path/to/MODEL/engram-token-map.bin
```

If starting from raw release Engram shards without `engram-manifest.json`, build the packer with
`zig build dsv41-engram-pack` and pack the tables into a directory passed via `TF_DSV41_ENGRAM_DIR`.

## Unified memory, residency, and verified settings

- **Zero-copy mapping and residency ceiling**: Weight shards (including `moe_L{ll}.tffp6`) are mapped zero-copy into
  Metal. When `weights + 2 GiB` fits within `min(maxWorkingSet - 10 GiB, 92% RAM)`, weights are wired into a Metal
  residency set. Larger packs that exceed the safe residency ceiling automatically stay unwired so macOS pages from
  SSD rather than aborting at residency wire-up.
- **Metal 4 vs. Metal 3**: `tensorfold-dsv41` selects a Metal 4 command queue automatically on Macs that support it
  (macOS 26+) and falls back to Metal 3 otherwise. Set `TF_METAL4=0` to force Metal 3.
- **Multi-slot shared KV pool**: When serving with `--parallel > 1`, set `TF_DSV41_POOL_TOKENS=<N>` to share one
  KV position pool across slots instead of reserving `--context` per slot.
- **Engram verification and cache**: Startup checks `engram-manifest.json` and sampled rows by default; set
  `TF_DSV41_ENGRAM_VERIFY=full` to verify every byte at boot. Tune per-layer cached Engram records with
  `TF_DSV41_ENGRAM_CACHE` (default `4194304`).
- **Diagnostics**: Set `TF_DSV41_ROUND_PROF=1` to log per-round host and GPU decode timings.

For Linux CUDA setup and AOT asset generation, see [deepseek-v41-cuda.md](deepseek-v41-cuda.md).
