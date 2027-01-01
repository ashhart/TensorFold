# DeepSeek-V4.1-Flash-1214 on three GB10s (CUDA, TFQ + DSpark)

This recipe covers serving DeepSeek-V4.1-Flash-1214 (`model_type: "deepseek_v41"`) from a TFQ pack with its
built-in DSpark drafter on three NVIDIA GB10 (DGX Spark, `sm_121`) hosts using the native CUDA runtime
(`tensorfold-dsv41` on rank 0 and `tf-dsv41 follow` on ranks 1 and 2). It tracks the engine boundary and
verification gates for [#10212](https://github.com/ashhart/TensorFold/issues/10212).

## Status on `main`

- **Single-GB10 TFQ baseline works today:** `main` admits TFQ routed experts (`moe_L{ll}.tffp6`) beside FP8
  dense/shared weights and MXFP4 DSpark weights at `TF_TP_WORLD=1` (`cuda_format.zig`), including lossless A8
  MMA MoE prefill and decode kernels ([#9942](https://github.com/ashhart/TensorFold/pull/9942),
  [#10004](https://github.com/ashhart/TensorFold/pull/10004)).
- **Three-rank partitioning and asset tooling are on `main`:** `partition.zig` splits the 64 attention heads and
  8 output groups into whole output groups across three ranks (**24 / 24 / 16 heads**, **3 / 3 / 2 output
  groups**) and slices experts on 64-column MMA blocks. `plan.zig`, `world3_test.zig`, and `world3_emit_test.zig`
  plan, emit calls, and build prepared rank files for `world = 3`; `tf-dsv41-engram-pack` shards Engram tables
  for `--world 3`.
- **Three-GB10 serving is gated on two remaining engine steps:**
  1. **TP=3 serving admission ([#5540](https://github.com/ashhart/TensorFold/pull/5540),
     [#2270](https://github.com/ashhart/TensorFold/issues/2270)):** `block_admission.zig` (`serving` and
     `nativePrefill`) currently returns `error.BadWorld` whenever `64 % world != 0` or `8 % world != 0`.
  2. **Multi-rank TFQ MoE admission and shard slicing:** `cuda_format.zig` admits TFQ packs only at `world == 1`
     and refuses `world == 3` with `error.UnsupportedCheckpoint`, and the CUDA TFQ MoE loader in `kernels.zig`
     currently uploads whole unsharded `moe_L{ll}.tffp6` layers rather than per-rank slices.

Until those two engine PRs land and pass three-GB10 qualification receipts, `TF_TP_WORLD=3` on a TFQ pack is
refused cleanly before execution.

## Pack layout and DSpark drafter

A DeepSeek-V4.1 TFQ pack keeps:

- `config.json`, `tokenizer.json`, and FP8 dense, attention, shared-expert, and head safetensors shards.
- Per-layer TFQ routed expert sidecars `moe_L00.tffp6` through `moe_L{ll}.tffp6` beside `config.json` (detected
  automatically from `moe_L00.tffp6` on `release_fp8` checkpoints).
- The checkpoint's own MXFP4 DSpark drafter layers (`num_nextn_predict_layers`, `dspark_block_size`,
  `dspark_target_layer_ids`), enabled by default unless `--no-drafts` (rank 0) and `TF_DSV41_DRAFTS=0`
  (followers) disable drafting.
- Packed Engram shards (`engram-l<L>-r<R>of<W>.bin` and `engram-manifest.json`) in `TF_DSV41_ENGRAM_DIR`.

Place the checkpoint directory at the same path on every rank host, and give each rank its own Engram shard set
and `TF_DSV41_ASSETS` directory (`rope.bin`, `engram-token-map.bin`, and `aot/`).

## Build on ARM64 GB10

Build the CPU asset tools, Engram packer, and installable `sm_121` CUDA binaries on an ARM64 GB10 host:

```sh
zig build dsv41-assets
zig build dsv41-engram-pack
zig build dsv41-serve -Doptimize=ReleaseSafe \
  -Dnvcc=/usr/local/cuda/bin/nvcc \
  -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
  -Dsm=121
```

This installs `zig-out/bin/tf-dsv41-token-map`, `zig-out/bin/tf-dsv41-assets`, `zig-out/bin/tf-dsv41-engram-pack`,
rank 0's HTTP server `zig-out/bin/tensorfold-dsv41`, and the follower binary `zig-out/bin/tf-dsv41`. Keep
generated assets and compiler caches outside source control. For general CUDA asset rules, see
[deepseek-v41-cuda.md](deepseek-v41-cuda.md).

## Prepare assets and per-rank Engram shards

Generate the canonical `DSENGR01` token map and symbolic AOT kernel needs on the CPU:

```sh
zig-out/bin/tf-dsv41-token-map \
  --tokenizer /path/to/PACK/tokenizer.json \
  --config /path/to/PACK/config.json \
  --output /path/to/ASSETS/engram-token-map.bin

TF_TP_WORLD=3 TF_TP_RANK=0 TF_DSV41_CONTEXT=32768 TF_DSV41_SLOTS=1 \
  zig-out/bin/tf-dsv41-assets aot-needs /path/to/ASSETS/sigs.json /path/to/ASSETS/needs.json
```

Run `aot-needs` with the same `TF_TP_WORLD`, `TF_TP_RANK`, `TF_DSV41_CONTEXT`, `TF_DSV41_SLOTS`,
`TF_DSV41_POOL_TOKENS`, and drafting environment you will serve with (for uneven `world = 3`, generate per-rank
needs for ranks `0`, `1`, and `2` because rank 2 holds 16 attention heads while ranks 0 and 1 hold 24). Compile
the `aot/` images for `sm_121` and generate `rope.bin` covering `TF_DSV41_CONTEXT + 4096` rows (at least context
plus 2,048), as documented in [deepseek-v41-cuda.md](deepseek-v41-cuda.md).

Pack and verify each rank's Engram shards from the release tables:

```sh
# Repeat for --rank 0, --rank 1, and --rank 2 (use --rank 0 --world 1 for a single-GB10 run)
zig-out/bin/tf-dsv41-engram-pack pack /path/to/RELEASE /path/to/ENGRAM_R0 --rank 0 --world 3
zig-out/bin/tf-dsv41-engram-pack verify /path/to/RELEASE /path/to/ENGRAM_R0 --rank 0 --world 3
```

## Cross-host rank authentication

Multi-host ranks authenticate on the plan link and liveness channel using a shared owner-only secret file
([rank authentication](../../SECURITY.md#ranks-on-more-than-one-host)). Generate it once on rank 0 and copy it
privately to ranks 1 and 2:

```sh
umask 077
head -c 32 /dev/urandom | base64 > rank.key
# After copying privately to every rank host:
chmod 600 rank.key
```

Pass the same file via `TF_RANK_SECRET_FILE="$PWD/rank.key"` on every rank. Before launching a three-GB10 ConnectX-7
run, verify ACTIVE RDMA ports, distinct `/24` link subnets, RoCE v2 GID indices, uniform MTU, `TF_ROCE_HCA <= 2`, and
owner-only key permissions with:

```sh
python3 tools/spark_roce_doctor.py --tp 3 --rank <R> --topology direct --rank-secret "$PWD/rank.key"
```

## Serving commands

### Single-GB10 TFQ baseline (`main` today)

Verify the pack, assets, Engram shards, and DSpark drafter on one GB10 first:

```sh
TF_EXPERIMENTAL=deepseek \
TF_TP_WORLD=1 \
TF_TP_RANK=0 \
TF_DSV41_ASSETS=/path/to/ASSETS \
TF_DSV41_ENGRAM_DIR=/path/to/ENGRAM_W1 \
TF_DSV41_CONTEXT=32768 \
TF_DSV41_POOL_TOKENS=32768 \
TF_DSV41_SLOTS=1 \
zig-out/bin/tensorfold-dsv41 serve /path/to/PACK \
  --host 127.0.0.1 \
  --port 8080 \
  --context 32768 \
  --prompt-cache-gib 1
```

### Three-GB10 target launch (once `#5540` and TFQ TP=3 admission land)

Every rank must run matching `TF_TP_WORLD`, `TF_TP_MASTER`, `TF_TP_PORT`, `TF_COMM_BACKEND`, `TF_DSV41_CONTEXT`,
`TF_DSV41_POOL_TOKENS`, `TF_DSV41_KV_SPLIT`, `TF_DSV41_SLOTS`, `TF_DSV41_SLOT_DRAFTS`, and draft settings. Start
rank 0 (`tensorfold-dsv41 serve`) and follower ranks 1 and 2 (`tf-dsv41 follow`) with the shared `rank.key`:

```sh
# Common environment on all three GB10 hosts (replace <rank-0-address> with rank 0's link address):
export TF_EXPERIMENTAL=deepseek
export TF_TP_WORLD=3
export TF_TP_MASTER=<rank-0-address>
export TF_TP_PORT=29500
export TF_RANK_SECRET_FILE="$PWD/rank.key"
export TF_COMM_BACKEND=nccl
export TF_DSV41_ASSETS=/path/to/ASSETS
export TF_DSV41_CONTEXT=32768
export TF_DSV41_POOL_TOKENS=65536
export TF_DSV41_KV_SPLIT=1
export TF_DSV41_SLOTS=4
export TF_DSV41_SLOT_DRAFTS=1
```

Start the two follower ranks on hosts 1 and 2 (`TF_DSV41_DRAFTS=1` is the default; set `TF_DSV41_DRAFTS=0` on
followers whenever rank 0 passes `--no-drafts`):

```sh
# Host 1 (rank 1)
TF_TP_RANK=1 TF_DSV41_ENGRAM_DIR=/path/to/ENGRAM_R1 \
  zig-out/bin/tf-dsv41 follow /path/to/PACK /path/to/ASSETS

# Host 2 (rank 2)
TF_TP_RANK=2 TF_DSV41_ENGRAM_DIR=/path/to/ENGRAM_R2 \
  zig-out/bin/tf-dsv41 follow /path/to/PACK /path/to/ASSETS
```

Start rank 0's OpenAI-compatible HTTP server on host 0:

```sh
# Host 0 (rank 0)
TF_TP_RANK=0 TF_DSV41_ENGRAM_DIR=/path/to/ENGRAM_R0 \
  zig-out/bin/tensorfold-dsv41 serve /path/to/PACK \
  --host 127.0.0.1 \
  --port 8080 \
  --context 32768 \
  --prompt-cache-gib 4
```

## Transport, slots, and verified environment knobs

- **Transport (`TF_COMM_BACKEND`):** Defaults to `nccl`. Set `TF_COMM_BACKEND=roce` (and optionally
  `TF_TP_ROCE_HCA=<hca[:gid]>` and `TF_TP_ROCE_FALLBACK=nccl|error`) for small RDMA exchanges over RoCE v2 with
  NCCL handling larger collectives. Do not use `TF_ROCE`: `tensorfold-dsv41` ignores `TF_ROCE` and logs a warning
  at startup.
- **Rendezvous and plan link:** `TF_TP_PORT` defaults to `29500` and `TF_TP_PLAN_PORT` defaults to `TF_TP_PORT +
  7` (`29507`). Set `TF_TP_LISTEN` on rank 0 when its bind interface differs from `TF_TP_MASTER`.
- **Context and paged KV pool:** `TF_DSV41_CONTEXT` sizes every rank's slot capacity (default `4096`); pass the
  same value to `--context` on rank 0. `TF_DSV41_POOL_TOKENS` enables the paged KV pool (required whenever
  `TF_DSV41_SLOTS > 1` or `TF_DSV41_KV_SPLIT=1`). `TF_DSV41_KV_SPLIT=1` shards KV pages across ranks.
- **Multi-slot concurrency and DSpark:** `TF_DSV41_SLOTS` sets the number of live slots on every rank (default
  `1`). When `TF_DSV41_SLOTS > 1`, set `TF_DSV41_SLOT_DRAFTS=1` to enable DSpark drafting across live slots
  (otherwise drafts are refused with multiple slots). Pass `--no-drafts` on rank 0 and `TF_DSV41_DRAFTS=0` on
  followers for the serial draft-off baseline.
- **Prepared-only boot:** First boot with `TF_DSV41_PREPARED=/path/to/PREPARED` and `TF_DSV41_PREPARED_WRITE=1`
  to cache per-rank layer images, then restart with `TF_DSV41_PREPARED_ONLY=1` for checkpoint-free rank loading
  (see [deepseek-v41-cuda.md#prepared-only-boot](deepseek-v41-cuda.md#prepared-only-boot)).
- **Prefill and diagnostics:** `TF_DSV41_OWN_PREFILL` defaults to `1` (2,048-row prefill segments; `0` falls back
  to 16-row decode windows). Use `TF_DSV41_LAYER_HASH=<prefix>` with `TF_DSV41_GRAPHS=0` for repeat-divergence
  traces across ranks.

## Upstreaming engine changes and lane contracts

Per [CONTRIBUTING.md](../../CONTRIBUTING.md) and the [recipe contract](README.md#the-contract), keep each engine
change in a small, single-job PR (the recipe repository itself stays external):

1. **Host verification before hardware runs:**
   ```sh
   zig build test-dsv41-cuda-host test-dsv41-shared test-dsv41-assets-host \
     test-dsv41-serve-host test-dsv41-serve-line-host test-dsv41-env-host \
     test-dsv41-prepared-host test-dsv41-kv test-dsv41-forward
   ```
   Verify `python3 tools/pr_check.py` reports 0 errors and every modified Zig file passes `zig fmt --check`.
2. **Three-GB10 hardware receipts required before removing experimental gates:**
   - **Memory fit:** record per-rank free host/unified memory after boot at the target `TF_DSV41_CONTEXT`,
     `TF_DSV41_POOL_TOKENS`, and `TF_DSV41_SLOTS`.
   - **Draft parity:** compare greedy and keyed-sampling replies with DSpark enabled against `--no-drafts` +
     `TF_DSV41_DRAFTS=0` (bit-identical token IDs and hashes).
   - **Concurrency and cache-resume parity:** run `tools/bench_concurrent.py --alone --serial` across cohorts and
     verify resumed prompt-cache replies match fresh prompts token for token.
   - **Throughput:** measure cold prefill and sustained decode with `tools/bench_openai.py` (with `TF_DSV41_GRAPHS`
     on and `TF_DSV41_LAYER_HASH` unset), recording commit hash, pack revision, CUDA/NCCL versions, and launch
     environment.

For single-machine Apple Silicon Metal TFQ serving, see [deepseek-v41-metal.md](deepseek-v41-metal.md).
