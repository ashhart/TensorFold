# Multi-GPU GB10 (1–4× DGX Spark) & RTX 5090 serving guide

This recipe is a zero-chore operational guide for running TensorFold's native CUDA server on single-node and multi-node **NVIDIA GB10** (DGX Spark, `sm_121`, 128 GB unified memory per host) and **NVIDIA RTX 5090** (`sm_120`, 32 GB discrete VRAM) setups, covering preflight diagnostics, cluster pairing (`tensorfold cluster init` / `tensorfold cluster join`), multi-rank `tensorfold serve`, exact memory budgeting, and troubleshooting.

## 1. Requirements & builds

Release archives for `linux-aarch64` (GB10) and `linux-x86_64` (RTX 5090) ship prebuilt CUDA kernels for `sm_80`, `sm_86`, `sm_120`, and `sm_121` and require **glibc 2.28+** and **NVIDIA driver R580+ (CUDA 13.0)**.

To build a single-architecture native server from source (faster builds and ~69% smaller binary than multi-SM release fatbins; see [RUNBOOK.md](../../RUNBOOK.md#build-a-server-for-one-gpu)):

```sh
# GB10 (DGX Spark, sm_121, aarch64)
zig build -Dgpu=spark -Dnvcc=/usr/local/cuda/bin/nvcc

# RTX 5090 (Blackwell desktop, sm_120, x86_64)
zig build -Dgpu=sm_120 -Dnvcc=/usr/local/cuda/bin/nvcc
```

Structured output and required tool calls require `libtfgrammar` in `../lib` beside `tensorfold-native` (included in release archives, or built with `zig build grammar -Dxgrammar=DIR`).

## 2. Zero-chore preflight & model discovery

Run these non-loading commands on every host before pulling or starting a model:

```sh
# 1. Verify GPU driver, grammar library, memory headroom, storage, and environment hygiene
tensorfold doctor

# 2. Inspect detected GPU architecture, supported formats, and usable memory limit
tensorfold device

# 3. List qualified checkpoints that fit the local machine (largest first), or inspect all catalog entries
tensorfold models
tensorfold models --all

# 4. Check a specific checkpoint's weight floor and unified-memory admission budget
tensorfold info TensorFold/Qwen3.8-27B-MLX-4bit --context 32768 --parallel 4
tensorfold plan TensorFold/Qwen3.8-27B-MLX-4bit --context 32768 --parallel 4

# 5. Get hardware-ranked model recommendations by workload intent
tensorfold fit --recommend --intent coding
```

Note on `tensorfold plan` vs `tensorfold fit`:

- `tensorfold plan` evaluates unified-memory host admission from `/proc/meminfo` (`MemTotal` and `MemAvailable`), and accepts `--memory-gb GIB` or repeatable `--ram GB` flags to check target memory classes. On discrete GPUs, startup admission reads the CUDA free pool directly.
- `tensorfold serve MODEL --auto-fit` applies a `tensorfold fit` receipt automatically on priced single-rank adapters; CUDA family cost adapters remain unpriced on `main`, so pass explicit `--context`, `--parallel`, and `--prompt-cache-gib` flags on CUDA hosts (see [auto-fit-runtime.md](../auto-fit-runtime.md)).

## 3. Exact memory budgeting (GB10 unified vs RTX 5090 discrete)

TensorFold's CUDA admission arithmetic (`zig/src/native/cuda_memory.zig`) uses separate reserve rules for unified-memory hosts and discrete GPUs so the OS and desktop/SSH stack stay responsive:

| Memory pool | Source read at startup | Default reserve | Minimum `TENSORFOLD_MEMORY_RESERVE_GIB` | Hard cap variable |
| --- | --- | --- | ---: | --- |
| **GB10 (128 GB unified)** | `/proc/meminfo` (`MemTotal`, `MemAvailable`) + per-CPU parked pages (`/proc/zoneinfo`) | `max(4 GiB, total / 10)` (~`12.8 GiB` on 128 GiB) | `2` GiB | `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` |
| **RTX 5090 (32 GB discrete)** | CUDA device free/total pool | `max(1 GiB, total / 32)` (`1.0 GiB` on 32 GiB) | `0.5` GiB | `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` |

Key budgeting rules verified against `zig/src/native/cuda_memory.zig` and `zig/src/server/cli.zig`:

- **Available allocation room:** `room = min(free - reserve, limit - held)` when `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` is set, otherwise `free - reserve`.
- **Stream sizing (`--parallel`):** Omitting `--parallel` uses `--parallel auto`, admitting as many streams as fit up to the engine ceiling. An explicit `--parallel N` refuses startup if `N` streams do not fit, rather than silently dropping concurrency.
- **Prompt cache (`--prompt-cache-gib`):** After reserving stream KV and recurrent states, the automatic device prompt cache takes `min(left, max(16 GiB, left / 2))`. Pass `--prompt-cache-gib N` to pin an explicit budget, or `--prompt-cache-gib 0` to reclaim all remaining room for longer `--context` or more streams.
- **KV cache precision (`--kv-cache`):** Defaults to `bf16` (the only qualified exact mode). `--kv-cache fp8` is opt-in and lossy (it reduces per-token KV bytes by ~47% on GLM/Qwen families, but changes output tokens relative to BF16).
- **WSL2 / container override (`TENSORFOLD_UNIFIED_HOST_COUNTS`):** Native Linux on GB10 reads `/proc/meminfo` by default; WSL2 reads the CUDA pool by default. Set `TENSORFOLD_UNIFIED_HOST_COUNTS=0` to force CUDA pool queries or `1` to force `/proc/meminfo`.

### Recommended configurations by hardware class

The table below maps verified checkpoints from [supported models](../supported-models.md#qualified-models) and family recipes onto 1× RTX 5090 and 1–4× GB10 setups. Always verify the exact startup capacity line printed by `tensorfold serve` on your host.

| Setup | Usable pool (default reserve) | Representative checkpoints & launch scope | Typical `--context` / `--parallel` starting point |
| --- | --- | --- | --- |
| **1× RTX 5090** (`sm_120`, 32 GB) | ~`31 GiB` | `TensorFold/Qwen3.8-27B-MLX-4bit` (+ `z-lab/Qwen3.8-27B-DFlash2`), `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit`, `nvidia/Qwen3.6-35B-A3B-NVFP4` (`20.3–20.9 GiB`), `mlx-community/Qwen3.5-2B-MLX-4bit` | `--context 32768 --parallel 1..4 --prompt-cache-gib 2` (set `--prompt-cache-gib 0` if pushing `--context 65536+`) |
| **1× GB10** (`sm_121`, 128 GB) | ~`115 GiB` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` (`70.8 GiB`, `73.2 GiB` with `--vision`), `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` (`73.3 GiB` GPU), `TensorFold/Qwen3.8-27B-MLX-4bit`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, DeepSeek-V4.1 TFQ (`TF_TP_WORLD=1`) | `--context 32768..131072 --parallel auto` (keeps ~24 GiB free on Nemotron Super VL at default window) |
| **2× GB10** (`sm_121`, 256 GB, `--tp 2`) | ~`115 GiB` / rank | `nvidia/GLM-5.3-Flash-NVFP4` (`96.1 GiB`/rank), `nvidia/GLM-5.3-Flash-FP4-Local` (`90.2 GiB`/rank), `Bizuayeu/GLM-5.3-Flash-Jammed-XSFP4`, `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, `ajensenwaud/Ripple-65B-Preview-exl3-5.0bpw` (`19.8 GiB`/rank), `baidu/ERNIE-5.5-Flash-Preview` (`80.3 GiB` rank 0) | `--context 131072..245760 --parallel 1..4` (`--context 1048576 --parallel 1` on Ripple EXL3) |
| **3× GB10** (`sm_121`, 384 GB, `--tp 3`) | ~`115 GiB` / rank | `nvidia/GLM-5.3-Flash-FP4-Local`, `Bizuayeu/GLM-5.3-Flash-XSFP4` / `Jammed-XSFP4`; for DeepSeek-V4.1 TFQ TP=3 gating status see [deepseek-v41-3x-gb10.md](deepseek-v41-3x-gb10.md) | `--context 245760 --parallel 4..8` (RoCE ring with `TF_ROCE=1` / `TF_GLM_ROCE_MULTI=1`) |
| **4× GB10** (`sm_121`, 512 GB, `--tp 4`) | ~`115 GiB` / rank | `nvidia/GLM-5.3-Flash-NVFP4` / `FP4-Local` / `XSFP4` over switchless ring (`TF_GLM_PREFILL_REDUCE=gather`) | `--context 245760 --parallel 4..16` (see switchless ring NCCL settings below) |

## 4. Single-node serving (1× RTX 5090 or 1× GB10)

Pull a pinned checkpoint once and serve it on loopback:

```sh
# Example 1: Qwen3.8-27B + DFlash2 on 1× RTX 5090 (32 GB) or 1× GB10 (128 GB)
tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit
tensorfold pull z-lab/Qwen3.8-27B-DFlash2

tensorfold serve TensorFold/Qwen3.8-27B-MLX-4bit \
  --host 127.0.0.1 \
  --port 8080 \
  --context 32768 \
  --parallel 4 \
  --prompt-cache-gib 2
```

On a multi-GPU workstation (for example two RTX 5090s in one chassis), select a single GPU with `--device N` (or `TF_CUDA_DEVICE=N`):

```sh
tensorfold serve TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit \
  --device 0 \
  --host 127.0.0.1 \
  --port 8080 \
  --context 32768 \
  --parallel 4
```

Example on 1× GB10 (128 GB unified memory) with Nemotron 3.5 Super VL 120B-A12B NVFP4:

```sh
tensorfold pull nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4@82d93699acd3be9e4617c53360fe5b3f5dbeb1b3

tensorfold serve nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --host 127.0.0.1 \
  --port 8080 \
  --vision
```

## 5. Pairing nodes with the two-command cluster wizard

TensorFold ships an authenticated two-command cluster join wizard (`zig/src/cli/cluster_cmd.zig` and `cluster_wizard.zig`) that issues short-lived HMAC-SHA256 join URIs (`tfjoin://v1/...`, default TTL 900 seconds), performs a mutual challenge-response handshake over TCP, derives a rank session key, and strictly redacts token secrets from logs and status output.

On the coordinator node (rank 0), initialize the cluster and listen for incoming worker joins (set `--accept-count N` to the number of worker hosts joining, e.g. `1` for 2× GB10 or `3` for 4× GB10):

```sh
# Coordinator (node 0): replace <rank0-host> and <iface> with your cluster link address/NIC
tensorfold cluster init \
  --name spark-cluster \
  --host <rank0-host> \
  --iface <iface> \
  --port 7420 \
  --transport auto \
  --ttl 900 \
  --listen \
  --accept-count 1
```

`cluster init` prints a ready-to-paste `join:` line containing the signed `tfjoin://v1/...` URI. Run it on each worker node (pass `--dry-run` first to validate the token URI and negotiated transport without writing cluster state):

```sh
# Worker node: validate token first (optional)
tensorfold cluster join '<tfjoin-uri-from-init>' --iface <iface> --dry-run

# Worker node: complete mutual peer handshake and persist cluster state
tensorfold cluster join '<tfjoin-uri-from-init>' --iface <iface>
```

Inspect persisted membership, negotiated transport (`rdma`, `usb4`, or `tcp`), token expiry, and redacted session fingerprint on any node:

```sh
tensorfold cluster status
tensorfold cluster status --json
```

Pass `--state-file PATH` on `init`, `join`, and `status` when managing multiple cluster topologies from the same account.

## 6. Production multi-rank CUDA serving (2–4× GB10)

### Step A: Share the owner-only rank secret & checkpoint

Cross-host ranks authenticate their control and liveness links using a shared owner-only key file ([SECURITY.md](../../SECURITY.md#ranks-on-more-than-one-host)). Create it once on rank 0 and copy it privately to every follower host:

```sh
# On rank 0 (then copy rank.key privately to ranks 1..N-1)
umask 077
head -c 32 /dev/urandom | base64 > rank.key

# On every host (startup refuses any file readable by group or others)
chmod 600 rank.key
```

Place the exact same checkpoint revision on every host (`tensorfold pull REPO@REVISION`). Before loading weights, ranks verify that model, revision, flags, and build match and refuse startup naming any differing rank and field.

### Step B: 2× GB10 (`--tp 2`)

Start follower rank 1 first, then rank 0 (which exposes the OpenAI-compatible HTTP server on `127.0.0.1:8080`). Replace `<rank0-host>` with rank 0's address on the direct link, and set `NCCL_SOCKET_IFNAME` / `NCCL_IB_HCA` (plus `NCCL_IB_GID_INDEX` and `TF_ROCE_GID_INDEX` for RoCE v2 links):

```sh
# Host 1 (rank 1)
tensorfold serve nvidia/GLM-5.3-Flash-FP4-Local \
  --tp 2 --rank 1 \
  --master <rank0-host> --master-port 29583 \
  --rank-secret "$PWD/rank.key" \
  --context 245760 --parallel 4

# Host 0 (rank 0 — HTTP endpoint)
tensorfold serve nvidia/GLM-5.3-Flash-FP4-Local \
  --tp 2 --rank 0 \
  --master <rank0-host> --master-port 29583 \
  --rank-secret "$PWD/rank.key" \
  --context 245760 --parallel 4 \
  --host 127.0.0.1 --port 8080
```

At two ranks on native GLM, `TF_ROCE` defaults on for small all-gathers (`TF_ROCE=0` keeps NCCL). On Nemotron 3.5 Super VL 120B-A12B NVFP4, use the same `--tp 2 --rank {1,0} --master <rank0-host> --master-port <port> --rank-secret "$PWD/rank.key"` command (add `--vision` on both ranks for image inputs).

### Step C: 3× GB10 (`--tp 3`)

For 3× GB10 with `nvidia/GLM-5.3-Flash-FP4-Local` or `Bizuayeu/GLM-5.3-Flash-XSFP4`, start ranks 2 and 1, then rank 0, passing `--tp 3` and matching RoCE settings on every host:

```sh
# Common environment on all three GB10 hosts
export TF_ROCE=1
export TF_GLM_ROCE_MULTI=1
export TF_RANK_SECRET_FILE="$PWD/rank.key"

# Start followers (rank 2, rank 1), then rank 0 with --host 127.0.0.1 --port 8080:
tensorfold serve nvidia/GLM-5.3-Flash-FP4-Local \
  --tp 3 --rank <R> \
  --master <rank0-host> --master-port 29583 \
  --context 245760 --parallel 4
```

For DeepSeek-V4.1 TFQ packs on 1× and 3× GB10 (`tensorfold-dsv41` / `tf-dsv41 follow`), follow [deepseek-v41-3x-gb10.md](deepseek-v41-3x-gb10.md).

### Step D: 4× GB10 switchless ring (`--tp 4`)

When four GB10 hosts are cabled as a switchless ring (each linked only to its previous and next neighbour without a switch), set `TF_CUDA_PEER_RING=1`, the ring NCCL options and `TF_GLM_PREFILL_REDUCE=gather` on all four ranks (see [glm-5.3-flash-cuda.md](glm-5.3-flash-cuda.md#more-ranks)):

```sh
# Common environment on all four GB10 ring hosts
# Startup tests every pair of ranks; on a ring, test with collectives only (point to point can't reach every rank):
export TF_CUDA_PEER_RING=1
export TF_GLM_PREFILL_REDUCE=gather
# gather's graph for this rank, and each port its own device: see "More ranks" in glm-5.3-flash-cuda.md
export NCCL_GRAPH_FILE=/path/to/this-ranks-graph.xml NCCL_IB_MERGE_NICS=0
# Or, for cold prompts in about a fifth less time (NCCL 2.30.7), in place of those two settings on every rank:
# export TF_GLM_PREFILL_REDUCE=bi; unset NCCL_GRAPH_FILE NCCL_IB_MERGE_NICS
export NCCL_CUMEM_ENABLE=1
export NCCL_RUNTIME_CONNECT=1
export NCCL_ALGO=Ring
# Required when switchless RoCE links use separate IPv4 subnets (needs NCCL 2.30.7+):
export NCCL_IB_SUBNET_AWARE_ROUTING=1
export NCCL_IB_SUBNET_PREFIX_LEN=24
# Optional: relay small gathers (up to TF_TP_ROCE_RELAY_MAX_KB, default 64 KiB) over RoCE neighbours:
# export TF_GLM_ROCE_MULTI=1
# export TF_TP_ROCE_RELAY=1

# Launch ranks 3, 2, 1, then rank 0 (add --host 127.0.0.1 --port 8080 on rank 0):
tensorfold serve nvidia/GLM-5.3-Flash-FP4-Local \
  --tp 4 --rank <R> \
  --master <rank0-host> --master-port 29583 \
  --rank-secret "$PWD/rank.key" \
  --context 245760 --parallel 4
```

### Step E: GB10 CPU pinning & thermal bands for long runs

Long prompts and multi-hour serving runs can push GB10 thermal zones above 94 °C when polling threads spin on performance cores. Pin each rank to efficiency cores (verify layout via `lscpu -e` on your host first) and enable thermal throttling bands that preserve bit-exact output:

```sh
TF_HEAT_HIGH=92 TF_HEAT_LOW=88 \
  taskset -c 0-4,10-14 \
  tensorfold serve <model> ...
```

## 7. Verify serving, memory, and bit-exactness

After rank 0 reports ready, inspect health, memory, and bit-exact parity from rank 0:

```sh
# 1. Health & advertised model window
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models

# 2. Read-only memory snapshot and Linux VmRSS / VmHWM Prometheus gauges
curl -fsS http://127.0.0.1:8080/memory
curl -fsS http://127.0.0.1:8080/metrics | grep '^tensorfold:process_resident'

# 3. 1-command bit-exactness verification seal against the serving endpoint
tensorfold verify \
  --model <served-name> \
  --url http://127.0.0.1:8080 \
  --checks repeat,drafted,resumed,concurrent \
  --out cluster-exactness-seal.json

tensorfold verify --check-seal cluster-exactness-seal.json
```

See [multi-rank-receipts.md](../multi-rank-receipts.md) for full multi-rank measurement and receipt rules, and [disaggregated-tcp.md](../disaggregated-tcp.md) for TCP control membership and the caller-bound state handover library (no MCDMA required); the cluster CLI does not supply native GPU execution bindings.

## 8. Troubleshooting

- **`--rank-secret` refused (`chmod 600`):** The rank secret file is readable by group or world, or does not exist. Run `chmod 600 rank.key` on every host and confirm identical file contents (`sha256sum rank.key`).
- **Startup refuses with a setting, model, or build mismatch across ranks:** Every rank must run the same TensorFold binary build, identical checkpoint revision, and matching `--context`, `--parallel`, `--precision`, `--kv-cache`, `--vision`, and draft flags.
- **GB10 or RTX 5090 refuses startup for insufficient memory:**
  - Read the exact `model ... GiB; ... left after a ... reserve` startup line.
  - Lower `--prompt-cache-gib` (or set `--prompt-cache-gib 0`), reduce `--parallel` or `--context`, or stop competing processes consuming host RAM (on unified GB10) or VRAM (on RTX 5090).
  - If safe for a dedicated server, lower `TENSORFOLD_MEMORY_RESERVE_GIB` (down to `2` GiB on GB10 unified memory or `0.5` GiB on RTX 5090).
- **Multi-node NCCL hangs or times out during init:**
  - Verify the control port (`--master-port`) and liveness port (`--master-port + 1`) are open between hosts on the cluster interface.
  - Set `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` explicitly to the link interface, and run with `NCCL_DEBUG=INFO` to inspect the selected NIC and NCCL version.
  - On a 4× GB10 switchless ring with per-link IPv4 subnets, ensure NCCL is **2.30.7 or newer** (`LD_LIBRARY_PATH=/path/to/nccl/lib`) and set `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_IB_SUBNET_PREFIX_LEN=24`, `NCCL_CUMEM_ENABLE=1`, `NCCL_RUNTIME_CONNECT=1`, `NCCL_ALGO=Ring`, and `TF_GLM_PREFILL_REDUCE=gather`.
  - `PeerFabricCopy` or `PeerFabricTimeout` in any rank's log at startup on such a ring (the other ranks may only say that another rank's process ended): set `TF_CUDA_PEER_RING=1` on all four ranks, so the startup test leaves out point-to-point sends, which can't reach every rank there.
- **`--pp` above 1 refused:** Pipeline stages are not served yet (`--pp 1` is required); use tensor parallelism (`--tp`).
- **Thermal throttling or shutdown during long prompts on GB10:** Add `taskset -c 0-4,10-14` and `TF_HEAT_HIGH=92 TF_HEAT_LOW=88`, and check `heat_wait_s` in the server logs.
