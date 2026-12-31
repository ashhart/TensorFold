# Hy4-flash on CUDA (W8A16)

Native CUDA serving for `tencent/Hy4-flash-FP8` (`hy_v4_flash`) in full checkpoint precision (W8A16) across two or
four GB10 GPUs (`sm_121`) over ConnectX-7 RoCE + NCCL, with built-in 5-layer `DFly2` speculative drafting, bit-identical
BF16 KV cache (paged `TF_KV_SHARE` and unpaged), CUDA Graphs, `HYTK` reasoning/tool streaming, and `xgrammar` structured
output.

## Contract

| | |
|---|---|
| Behaviour added | Native CUDA W8A16 serving of `tencent/Hy4-flash-FP8` (`model_type = hy_v4_flash`): text and `--vision` image serving (27-layer BF16 SigLIP2 ViT + 2×2 PatchMerger + 3D M-RoPE) across `TP=2` and `TP=4` (`TP=1` for per-layer checks), bit-identical BF16 KV cache, built-in 5-layer `DFly2` + copy speculative decoding, CUDA Graphs, `xgrammar` structured output, `HYTK` tools/reasoning |
| Checkpoint | `tencent/Hy4-flash-FP8`: 148 shards, 2,199 tensors, 267.4 GiB |
| Precision | **Full W8A16 weights**: e4m3 codes expanded to bf16 in the kernels, bf16 activations, fp32 sums; router, iHC, `hc_head`, RMSNorm interiors, RoPE, sinks, indexer pooling/scores, Engram gates, and `lm_head` stay fp32. `vit.*` SigLIP2 vision tower runs in checkpoint `bf16` with fp32 accumulation on rank 0 (`HYV4VLVisionModel` per-op `bf16` arithmetic, including `bf16(w * bf16(x * inv))` PatchMerger RMSNorm at width 1,152) and broadcasts encoded features to peers. `DFly2` optionally packs its draft-only `lm_head` view as 1x64 `FP8G` (`TF_HY4_DFLY_FP8_HEAD=1`, default `1`) and `DFly2.1` optionally packs BF16 draft-layer projections as 1x64 `FP8G` (`TF_HY4_DFLY_FP8_LAYERS=1`, default `0`) while target verification keeps exact `bf16`. KV cache is bit-identical `bf16` (`14,596 B/tok`). |
| Backend, GPUs | CUDA on `sm_121` (GB10, CUDA 13.0+) |
| Ranks | 1 for per-layer checks; 2 (`TP=2` over a dual-port CX7 link) and 4 (`TP=4` over a switchless CX7 ring) to serve the full checkpoint |
| Refused by name | Video parts, unsupported `vision_config` fields (`rope_2d_percent != 1.0`, `rope_2d_theta != 10000.0`, `vision_full_attention: true`), external `--drafter` (built-in `DFly2` loads from `model.dfly_layers.*`), other quantizations, other Engram seeds or maps, unknown layer kinds, world sizes other than 1, 2 or 4 |

## Architecture summary

- 42 layers, hidden 3,072, vocab 120,832, context 1,048,576. Layer 0 has a dense FFN (13,824); layers 1–41 are LatentMoE.
- Attention by `swa_pattern`: 12 indexed layers (0, 1, 5, 9, …, 41; 32 heads) and 30 sliding-window layers (window 512; 64 heads).
- Gated MLA on every layer: `q_lora = 1024`, `kv_lora = 512`, `qk_nope = 192`, `qk_rope = 64`, `v_dim = 256`, learned fp32
  sink logit per head, elementwise sigmoid output gate (`linear_gate`), `o_proj`, and `post_proj_norm`.
- Compressed indexer on indexed layers: 4-token groups pooled in fp32 with learned gates + `intra_group_ape`, group RoPE
  from the first token, top-511 complete groups + own group (2,048 tokens). Dense attention for query slots `< 2048`.
- LatentMoE: 512 routed experts (top-16 sigmoid + bias, normalized and scaled by 3.998) at width 1,536 between
  `routed_expert_down_proj` (3,072 → 1,536) and `routed_expert_up_proj` (1,536 → 3,072), SwiGLU clamp ±10, plus one
  shared expert at full width.
- iHC: 4 residual streams with fp32 pre/post mixes around every attention and MLP sublayer; `hc_head` collapses streams
  before the final norm and fp32 `lm_head`.
- Engram on layers 1, 11, 21, 31 (0-based; config ids 2, 12, 22, 32): 16 prime-sized heads per layer. When
  `engram_fp8_embedding` is `false` (unmodified `tencent/Hy4-flash-FP8`), BF16 rows (192 B/row) are read directly from
  the checkpoint's safetensors shards in NVMe (`TF_HY4_ENGRAM_MODE=nvme`, default) or host RAM
  (`TF_HY4_ENGRAM_MODE=resident`). When `engram_fp8_embedding` is `true`, tables are packed offline with
  `tf-hy4-engram-pack` into 100 B/row FP8 (`engram_layer{1,11,21,31}.hy4e`, 61.47 GiB total) and served from
  `TF_HY4_ENGRAM_DIR`.

## Memory per rank

| | `TP=4` (per rank) | `TP=2` (per rank) | `TP=1` |
|---|---|---|---|
| Backbone weights (e4m3 codes, fp32 block scales) | 38.40 GiB | 74.80 GiB | 147.58 GiB |
| Engram rows (BF16 stored / 100 B packed FP8) | 29.50 / 15.37 GiB | 59.01 / 30.73 GiB | 118.02 / 61.47 GiB |
| KV per token (`bf16`: 12 indexed layers + group keys + id) | 14,596 bytes | 14,596 bytes | 14,596 bytes |
| Fixed sliding rings per stream (30 SWA layers + indexer tails) | 152.0 MiB | 152.0 MiB | 152.0 MiB |

## Build and multi-rank launch

1. Build the native CUDA server for GB10 (`sm_121`) with RoCE mailbox support:
   ```sh
   zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast
   ```
2. Launch `TP=2` or `TP=4` on unmodified `tencent/Hy4-flash-FP8` (`engram_fp8_embedding: false`) with `--precision full`
   and a shared `TF_RANK_SECRET_FILE` across hosts:
   ```sh
   TF_RANK_SECRET_FILE=/path/to/rank.key \
   TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 \
   ./zig-out/native/bin/tensorfold-native serve /path/to/Hy4-flash-FP8 --precision full --tp 2 --rank <0|1> --master <RANK0_IP> --context 32768 --parallel 8
   ```
   For checkpoints with `"engram_fp8_embedding": true`, pack the four Engram tables once with `zig build hy4-engram-pack`
   and `./zig-out/bin/tf-hy4-engram-pack pack /path/to/Hy4-flash-FP8 /path/to/hy4-engram`, then pass
   `TF_HY4_ENGRAM_DIR=/path/to/hy4-engram`.
   On a switchless 4-rank ConnectX-7 ring, add `TF_CUDA_PEER_RING=1`, `TF_TP_ROCE_RELAY=1` and a ring `NCCL_GRAPH_FILE` on every rank; optionally set
   `TF_HY4_ENGRAM_MODE=resident` on `TP=4` to keep each rank's Engram slice resident in RAM.

## ModelOpt NVFP4 build

`atakans/Hy4-flash-NVFP4@30f201acf0` (ModelOpt 0.48, 153.3 GiB) serves on the same path, checked at `TP=2` only. `hf_quant_config.json` selects it: the dense
FFN, shared and routed experts load as NVFP4 (W4A16: e2m1 codes, e4m3 scales per 16 inputs, a global scale per
projection), attention and the rest as stored. Prompt tiles use `runFact`, the decode form's sums, so drafted and plain
runs give the same tokens. The Engram tables are e4m3 rows with a bf16 `weight_scale_inv`; `tf-hy4-engram-pack pack`
copies the codes and widens the scales, nothing is requantized. `lm_head` is stored fp32 (widened bf16) and is narrowed
back exactly; a value with low bits is refused.

```sh
./zig-out/bin/tf-hy4-engram-pack pack /path/to/Hy4-flash-NVFP4 /path/to/hy4-engram-nv4
TF_RANK_SECRET_FILE=/path/to/rank.key TF_TP_ROCE_FAST=1 TF_TP_MAILBOX_MAX_KB=1024 TF_HY4_ENGRAM_DIR=/path/to/hy4-engram-nv4 \
./zig-out/native/bin/tensorfold-native serve /path/to/Hy4-flash-NVFP4 --precision full --tp 2 --rank <0|1> --master <RANK0_IP> --context 32768 --parallel 8
```

### Hy4.1-flash with routed experts in NVFP4

[RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) keeps the dense MLP, shared experts,
Engram embeddings and output head in BF16. Keep both `config.json` and `hf_quant_config.json` with the checkpoint.
The existing CUDA kernels read the routed experts as W4A16. They do not apply the export's calibrated W4A4 activation
scales. The text target runs without the bundled DFly2.1 drafter, whose fusion and logit correction differ from DFly2.

For a TP4 text smoke test on a configured switchless NCCL ring, set `TF_CUDA_PEER_RING=1`, `TF_TP_ROCE_RELAY=1`,
`TF_COMM_BACKEND=nccl` and `TF_HY4_ENGRAM_MODE=resident` on all ranks. Use the multi-rank launch above with
`--precision full --no-drafts --spill-gib 0`. Disabling disk spill avoids a startup prompt probe on follower ranks.
The throughput and parity figures below cover the original Hy4-flash release only.

## Measured throughput and parity on GB10 (`sm_121`)

42-layer `tencent/Hy4-flash-FP8` (`--precision full --context 32768`, BF16 paged KV, built-in 5-layer `DFly2`, `TF_HY4_SHARD_REP=1`, ConnectX-7 RoCE):

| Configuration | Model / rank | Short greedy drafted / plain (tok/s) | 3K sparse-seam drafted / plain (tok/s) | Cold prefill 2K / 8K (tok/s) | `bench_concurrent` 8s `code` `t=1.0` / `t=0.0` (steady) | `bench_concurrent` `alone` / `serial` |
|---|---|---|---|---|---|---|
| `TP=2` (NVMe Engram) | `80.09 GiB` | `40.2` / `27.4` | `40.0` / `26.8` | `1,803` / `2,023` | `91.9` (`106.7`) / `211.0` (`243.7`) | `52/52` / `54/54` (`0` unequal, `0` fail) |
| `TP=4` (Resident Engram) | `43.43 GiB` | `59.0` / `41.8` | `66.2` / `40.2` | `1,953` / `1,980` | `143.1` (`218.9`) / `241.1` (`270.2`) | `52/52` / `54/54` (`0` unequal, `0` fail) |

## Checks

- Host: `zig build -Dfixed-cpu test-hy4-flash-fp8-host test-hy4-flash-host test-gradient-serving`
- Repository gate: `python3 tools/pr_check.py --base origin/main`
- Live GB10 (`TP=2` and `TP=4`): short/long greedy and seeded-sampled parity against serial reference,
  `tools/bench_concurrent.py --levels 1,4,8 --alone --serial`, `tools/bench_openai.py`, and cold prefill at 2K/8K/32K.
