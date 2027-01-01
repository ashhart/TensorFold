# GLM-5.3-Flash EXL3 Spark on one GB10

This page tracks 0xSero's GLM-5.3-Flash M288 Mosaic 12L on one NVIDIA GB10 (sm_121, 128 GB unified memory) with the
native CUDA server. The design comes from sxuff's MIT recipe, which served this checkpoint on TensorFold 0.6.5's
Python engine at 30.73 tok/s: [github.com/sxuff/glm53-flash-single-spark](https://github.com/sxuff/glm53-flash-single-spark)
(commit ad513bf740). Thanks to @sxuff.

**Status: not served yet.** The native build still refuses `mul1` EXL3 checkpoints at startup (`EXL3 codebook "mul1":
MTP and vision projections are not loaded by the CUDA family`, `zig/src/families/glm/cuda_exl3.zig`). For currently
served GLM-5.3-Flash native CUDA checkpoints on two or three GB10s (NVFP4, FP4-Local, XSFP4, Jammed XSFP4, EXL3 `mcg`,
and FITQ/TFQ, all with verbatim BF16 KV caches), see [GLM-5.3-Flash on CUDA](glm-5.3-flash-cuda.md). The sections below
track what is done, what is missing, and what must be checked on one GB10 before this single-Spark `mul1` recipe is served.

## The checkpoint

- `0xSero/GLM-5.3-Flash-EXL3-Spark`, revision `2642851741fc833764e77d03039117be559dc83e` (96.1 GB, 12 shards).
- EXL3 1.4.4, codebook `mul1`, 2.05 bits a weight on average. Routed experts are 2-bit, and 3-bit in 12 layers
  (3, 32, 33 and 36 to 44). The head is 5-bit. The MTP layer is kept.
- Every projection is EXL3: routed and shared experts, the dense MLP of layers 0 to 2, attention (KDA `qkv_proj`,
  `o_proj`, DSA `q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `indexer.wq_b`), `lm_head`, MTP `eh_proj` and the
  vision tower. Norms, embeddings, routers, mHC tensors and a few small projections stay bf16.

## The serve command

```bash
tensorfold pull 0xSero/GLM-5.3-Flash-EXL3-Spark@2642851741fc833764e77d03039117be559dc83e
tensorfold serve 0xSero/GLM-5.3-Flash-EXL3-Spark --context 262144 --parallel 1 --vision
```

Today this stops before any weight is read:

```
EXL3 codebook "mul1": MTP and vision projections are not loaded by the CUDA family
```

MTP drafts are on by default for GLM; `--no-drafts` turns them off. Drafted replies must equal plain ones, token for
token.

## Memory budget

From the recipe's own receipts on 0.6.5, not measured on this build: 89.4 GiB of tensors (79.3 GiB for the 2.05 bpw
base), a planned peak of 98.5 GiB, a 5 GiB host reserve, and 10.5 GiB free at 262,144 cache slots. The native plan
for this checkpoint does not exist yet; it needs the EXL3 projections' bytes.

## Done

- Admission names the all-EXL3 `mul1` kind. The ModelOpt NVFP4, Mia-AiLab EXL3 (mcg experts, rest bf16) and TFQ
  checkpoints are still admitted (host test).
- GLM's routed-expert loader reads `mul1` experts at 1 to 8 bits, with 2- and 3-bit experts mixed in one layer. A
  host test decodes the uploaded rank blocks with the reference EXL3 decoder in float64 at 2, 3 and 5 bits and
  matches the stored weights bit for bit.

- The single-rank CUDA loader reads whole `mul1` KDA qkv/output matrices, MLA q/kv down and q-up/output
  projections, the indexer's q-up, shared experts, dense MLPs and the 5-bit head through the common EXL3 linear.
  Composed projections keep separate rotations and copy their rounded outputs into adjacent columns.
- Host contracts upload synthetic tensors at all 14 config-derived projection dimensions and decode first,
  middle and last 128-wide Hadamard blocks against an independent float64 reference, bit for bit. Each path has a planted
  tile fault. Non-head tests use a synthetic 4-bit width; the supplied index does not contain shard headers.
- Projection scratch is reserved during loading; the shared-expert side stream owns private scratch and counters.
  Runtime host controls cover composed and strided rows across the 128-row chunk boundary without allocations.

## Missing

- MTP load path for non-looped `mul1` checkpoints (`zig/src/families/glm/cuda_weights.zig` still returns
  `error.Mul1MtpNotLoaded` for non-looped `mul1` checkpoints when MTP is requested, though `cuda_mtp_load.zig` already
  wires `eh_proj` EXL3 loading for FITQ/looped builds), plus vision projections in the GLM CUDA family.
- Actual checkpoint loading and CUDA arithmetic, graph replay, output equality and performance for the new linears.
  The non-FITQ `mul1` loader is limited to one rank (`error.Mul1NeedsSingleRank` at `world != 1`); packed K-axis
  tensor-parallel slicing is not implemented.
- The load and memory plan for this checkpoint at 262,144 slots on one GB10.
- A separate change, not part of this page's series: an opt-in keep-alive sent as an empty content delta, for
  clients that ignore SSE comments during a long prompt fill. The recipe's patch 04 did the same in its Python server.
- Not planned: the recipe's FP32 mHC residual carrier and its 256-row prompt windows. Both change how rounding or
  batching happens and need their own proof first.

## What a GB10 must check before this page says "served"

1. Load at `--context 262144` with vision on; record free host memory after load.
2. Four greedy prompts (code, math, prose, structured), 400 tokens each: drafted output equals `--no-drafts` output,
   token for token (same token hashes).
3. One image request and the recipe's 75,041-token needle prompt.
4. Decode tok/s, median of 3 runs a prompt, against the recipe's 30.73 tok/s (0.6.5, 2,560 slots).

The projection composition follows the storage approach described in [@sxuff’s MIT recipe](https://github.com/sxuff/glm53-flash-single-spark); the native implementation is written independently.
