# Experimental DeepSeek-V4.1 on Apple Silicon (Metal)

DeepSeek-V4.1 (`model_type: "deepseek_v41"`) is served on Apple Silicon Macs by the dedicated `tensorfold-dsv41`
binary rather than the standard `tensorfold` binary. The native Metal path remains experimental and requires
`TF_EXPERIMENTAL=deepseek` while whole-model serving qualification is in progress.

## Build `tensorfold-dsv41`

Build the native Metal server on your Apple Silicon Mac:

```sh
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
