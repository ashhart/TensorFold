# Tensor-parallel arithmetic contract

Every tensor-parallel (TP) path on main must satisfy the six clauses below. They pin the split
boundary, the addition order and the single rounding point so that a TP run is bit-deterministic and
reproduces its serial reference; token equality alone (see [multi-rank measurements](multi-rank-receipts.md))
cannot see a 64-ULP drift.

The executable statement is the fabric host reference in
[`zig/src/fabric/tp/reference.zig`](../zig/src/fabric/tp/reference.zig): `reduce` (`:81`) folds in rank
order, adds bf16 and f16 in fp32 (`:65`), and rounds once. This change adds literal host witnesses for
the clauses that had none (`zig/src/fabric/tp/reference_sum_test.zig`) and records every TP sum site on
main with an honest test status. No kernel changes.

## Clauses

**C1 SPLIT AXIS** — The split axis decides whether a sum exists. An output-column or head split joins
slices and repeats no rank sum. A row/input split produces rank partial sums. An expert split combines
expert outputs. Replicated work is never reduced.

**C2 PARTIAL DTYPE** — Partials at the split boundary are fp32, in transit and in the sum. A path that
stores or sends partials in bf16 names itself as an exception; the dense Qwen prefill path is named in
[CUDA recipes](recipes/cuda.md) at line 227.

**C3 RANK ORDER** — Partials are summed in one addition chain in ascending rank order, rank 0 first;
never a tree and never arrival order. An opt-in that changes the order names itself. Above two ranks,
NCCL's reduction order is an exception (`zig/src/fabric/tp/gpu_checks.zig:235`).

**C4 SCALE ONCE** — Any factor shared by all ranks (quant scale, `weight_scale_2`, EXL3 scale, gain)
multiplies the summed result once after the sum, never each rank's partial before the sum. PR #10514's
round-1 P1 (fixed in `93251be7a3`) was this clause.

**C5 ONE ROUND** — After sum and shared scale there is exactly one rounding to the output dtype (bf16
round-to-nearest-even). Half inputs are added in fp32 and rounded once, as `reference.zig:1` states.

**C6 REPLICATED OPS NOT REDUCED** — RMS/LayerNorm, residual add, softmax, router top-k and sampling
compute the same bits on every rank; they are never summed across ranks.

## Host witnesses added in this PR

They live in the existing wired module `zig/src/fabric/tp/reference_sum_test.zig` (reached by
`zig build test-tp`), so no new module or file is added. Each has a negative control asserting that the
violated computation changes the bits. Test names are cited because the lines are new in this PR.

| Clause | Test name (in `reference_sum_test.zig`) | Literal contract bits | Negative control |
| --- | --- | --- | --- |
| C4 | `tp contract C4: one shared scale multiplies the rank-order sum, not each rank's partial` | f32 `[1e7,-1e7,0.1,0.7]`, scale 3 → `0x4019999a` | scale each partial first → `0x40199999` |
| C5 | `tp contract C5: bf16 near-tie rounds once after the rank-order sum, not after each add` | bf16 `0x3f80` + three `0x3b80` → `0x3f82` | per-add `accumulate` → `0x3f80` |
| C3 | `tp contract C3: f32 partials sum rank 0 first in one chain, and swapping two ranks changes the bits` | f32 `[2^24,1,-2^24]` → `0x00000000` | ranks 1 and 2 swapped → `1.0` |
| C1 | `tp contract C1: a column split repeats no sum, a row split sums the rank partials in rank order` | 4-row dot serial `0x3f333333`; column slice keeps it | row split `0x3f800000`; rank 0 alone `1e7` |
| C6 | `tp contract C6: replicated norm and residual add compute the same bits on every rank, never reduced` | rank copies byte-equal; residual `0x3fc00000` | summing two rank copies differs |
| C1 | `tp contract C1/C2: lm_head is a vocab column split, so the rank slices join without a sum` | logits `1.5` and `-1.375` join; max is id 0 | summing slices → `0.125`, wrong max |
| C2 | `tp contract C2: prompt bf16 partial transport is a named exception; decode f32 partials keep the bit` | f32 partials, round once → `0x3fc3` | bf16-transported partials → `0x3fc2` |

## Evidence table

Base `origin/main` `473e0a6dd1`. Every `file:line` below was read at that commit. Survey scope: rank-order
partial sums and their witnesses under `zig/kernels/{cuda,metal}`, `zig/src/fabric/tp`,
`zig/src/core/{graph_tp,tp_reduce}`, plus family TP tests; column-split/replicated paths appear where
they exercise C1, C2 or C6. Statuses: **per-op tested** (a host or device contract asserts this op's
arithmetic on main), **convention only** (rule stated in code or recipe, no per-op test found),
**exception** (names a deviation from a clause).

| Family / path | Engine | Split op | Partial dtype | Order | Sum site `file:line` | Witness `file:line` | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Shared TP collectives (all-reduce, reduce-scatter, host and device) | fabric tp | any | fp32; bf16/f16 added in fp32 | rank 0..W-1, one chain | `zig/src/fabric/tp/reference.zig:81`, `:65` | `zig/src/fabric/tp/reference_sum_test.zig:74`, `:117`; `zig/src/fabric/tp/host_test.zig:46` | per-op tested |
| TP chunk accumulator | core/tp_reduce | row-sharded chunk | fp32 acc; bf16/f32 in/out | fixed rank order, any arrival | `zig/src/core/tp_reduce/accumulator.zig:1`, `:14` | `zig/src/core/tp_reduce/accumulator_test.zig:94`, `:101`, `:116` | per-op tested |
| Graph-captured TP exchange | core/graph_tp | row partial sum | fp32 | fixed rank order | `zig/src/core/graph_tp/collective.zig:112` | `zig/src/core/graph_tp/graph_tp_test.zig:87`, `:117` | per-op tested |
| CUDA rank scatter sum | CUDA | row shard | fp32 | rank 0 first | `zig/kernels/cuda/rank_sum.cu:4` | `zig/tests/cuda/contract_rank.zig:1`; `zig/tests/cuda/rank_scatter_tests.zig:142` | per-op tested |
| CUDA RoCE gather and TP2 post | CUDA | TP2 all-reduce and fused post | fp32 | rank order | `zig/kernels/cuda/roce_gather.cu:102`, `:164`, `:172` | `zig/tests/cuda/contract_glm_gather_post.zig:243`; `zig/tests/cuda/contract_roce_sum.zig:62`; `zig/tests/cuda/contract_roce_sum_host.zig:41` | per-op tested |
| CUDA RoCE bulk reduce-scatter | CUDA | row-sharded | fp32 partials, optional bf16 out | ascending 0..W-1 | `zig/kernels/cuda/roce_bulk.cu:530` | `zig/src/fabric/tp/roce_bulk_plan.zig:468` | per-op tested |
| GLM CUDA TP post glue (`residual_add`, `hc_post`, own variants) | CUDA | TP2/TP3 post | fp32 partials, bf16 out | rank 0 first | `zig/kernels/cuda/glm_glue_rows.cuh:19`, `:42`, `:56` | `zig/tests/cuda/contract_glm_gather_post.zig:243`; `zig/tests/cuda/glm_own_residual.zig:29` | per-op tested |
| GLM CUDA `tf_glm_rank_sum` (`glue._rank_sum`) | CUDA | gather rank sum | fp32 partials → bf16 | rank 0 first | `zig/kernels/cuda/glm_glue_rows.cuh:87` | none found; launch record `zig/src/families/glm/cuda_glue.zig:350` | convention only |
| GLM CUDA split-down `df_sumn` | CUDA | TP split down | fp32 → bf16 | rank order | `zig/kernels/cuda/glm_dflash.cu:273` | none found; launch record `zig/src/core/contract/glm_cuda_records.zig:38` | convention only |
| GLM Metal expert-parallel | Metal | EP combine, sum, final | fp32 sums → bf16 | rank order | `zig/kernels/metal/glm/ep.metal:62`, `:82` | `zig/tests/contract/metal_glm_ep_reduce.zig:18` | per-op tested |
| Metal two-Mac pair post (`pair_add_rms`) | Metal | TP2 residual and norm | fp32 sum, bf16 out | rank order | `zig/kernels/metal/core/pair.metal:31`, `:45` | none found | convention only |
| Metal two-Mac `pair_rows` seam (vocab merge) | Metal | column split, no sum | bf16/fp32 values | lower id on tie | `zig/kernels/metal/core/pair_rows.metal:4`, `:112` | `zig/tests/contract/metal_pair.zig:1` | per-op tested |
| Flash Next TP2 `roce_sum_f32` | CUDA | TP2 all-reduce | fp32 | rank order | `zig/kernels/cuda/roce_gather.cu:172` | `zig/tests/cuda/contract_roce_sum_host.zig:41` | per-op tested |
| Flash Next TP4 MoE prompt exchange | CUDA | expert rows reduce-scatter, all-gather | fp32 | NCCL `c.sumBlock` order | `zig/src/families/flashnext/cuda_moe_exchange.zig:46` | geometry only `zig/src/families/flashnext/cuda_tp4_test.zig:162` | exception (C3) |
| Nemochonk TP reduce-add | CUDA | gathered rank sums | bf16→fp32→bf16; fp32 | rank order | `zig/kernels/cuda/nemochonk/nc_tp.cu:117`, `:143` | `zig/tests/cuda/contract_nemochonk_tp_ops.zig:426`, `:437`, `:502`, `:513` | per-op tested |
| DeepSeek V4.1 embed sum | CUDA | vocab/row embed sum | bf16 partials, fp32 adds | rank order | `zig/kernels/cuda/deepseek_v41/glue.cu:24` | `zig/tests/cuda/deepseek_v41/experts_cases.zig:116` | exception (C2) |
| ERNIE 5.5 HCA gathered VHA | CUDA | head/gathered parts | fp32 | rank order | `zig/kernels/cuda/ernie5_5/hca.cu:344` | `zig/tests/cuda/contract_ernie5_5_vha_gathered.zig:51`, control `:52` | per-op tested |
| Inkling2 ops conv and dspark addnorm | CUDA | row/head split | fp32 | rank order | `zig/kernels/cuda/inkling2/ops.cu:381`; `zig/kernels/cuda/inkling2/dspark.cu:54` | `zig/tests/cuda/contract_inkling2_ops_conv.zig:47`; `zig/tests/cuda/contract_inkling2_dspark_norm.zig:157` | per-op tested |
| Hy4 Flash IHC prefill | CUDA | row/group split | fp32, bf16 out | rank order | `zig/kernels/cuda/hy4_flash/ihc_fused.cuh:261` | `zig/tests/cuda/contract_hy4_ihc_fused.zig:1` (fp64 bound and accumulation gate) | per-op tested |
| Ricursive TP2 glue | CUDA | two-rank sum | fp32 partials → bf16 | rank order, one add | `zig/kernels/cuda/ricursive_tp2.cu:82`, `:130` | `zig/tests/cuda/contract_ricursive_tp2.zig:192`, control `:185` | per-op tested |
| Dense Qwen prefill (Python v0.6.6 CUDA) | Python/CUDA | dense prefill | bf16 partials, fp32 adds | named path | `docs/recipes/cuda.md:227` (source outside tree) | none in tree | exception (C2) |
| NCCL collectives above two ranks | all CUDA | library all-reduce/reduce-scatter | fp32/bf16 | NCCL's own order | `zig/src/fabric/tp/gpu_checks.zig:235` | two-rank host oracle `zig/src/fabric/tp/reference_sum_test.zig:117` | exception (C3) |
| Kimi K3 Metal router | Metal | replicated top-k, not reduced | n/a | sorted score order | `zig/kernels/metal/kimi/norms.metal:125` | none found | convention only |

## Status counts

- **per-op tested: 15**
- **convention only: 4**
- **exception: 4**

Convention-only list (status could become per-op tested only with a new literal witness):

- GLM CUDA `tf_glm_rank_sum` — `zig/kernels/cuda/glm_glue_rows.cuh:87`.
- GLM CUDA `df_sumn` — `zig/kernels/cuda/glm_dflash.cu:273`.
- Metal two-Mac `pair_add_rms` — `zig/kernels/metal/core/pair.metal:31`.
- Kimi K3 Metal router (replicated, C6) — `zig/kernels/metal/kimi/norms.metal:125`.

Exception list:

- Flash Next TP4 MoE exchange (`zig/src/families/flashnext/cuda_moe_exchange.zig:46`) delegates the sum
  to NCCL, so the order is the library's (C3); only geometry is host-tested.
- DeepSeek V4.1 `embed_sum` (`zig/kernels/cuda/deepseek_v41/glue.cu:24`) transports bf16 partials (C2;
  exact for bf16 embedding rows, added in fp32 in rank order).
- Dense Qwen prefill (`docs/recipes/cuda.md:227`) gathers bf16 partials (C2).
- NCCL above two ranks (`zig/src/fabric/tp/gpu_checks.zig:235`) has NCCL's order (C3).

The recipe prose in [adding a CUDA family](recipes/adding-a-cuda-family.md) (`:45`) and the kernel
coverage notes ([kernel contract coverage](kernel-contract-coverage.md) `:479`) state parts of C2/C3;
the clauses above are the complete contract, and the witness table is the gate a new TP path inherits.

## Reproduce

```sh
zig build test-tp          # runs reference_sum_test.zig, including the seven contract witnesses
python3 tools/doc_links.py # links in this document resolve
python3 tools/pr_check.py  # repository checks for this diff
```
