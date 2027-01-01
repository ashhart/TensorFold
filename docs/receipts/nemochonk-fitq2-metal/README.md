# NemoChonk FITQ 2.0 on Apple M5 Ultra: prefill receipts

This directory records prefill-only measurements on the exact prefill path. The
exact M=1 decode path is unchanged, and no decode speedup is claimed. The
earlier FP16-NAX prefill receipts are superseded: that path was removed, so
prefill now uses the same exact integer-rounded path as decode and is slower.

## Environment and revision

- Base revision `95723eff10d9978374aabb627e2933ca70f19298`, code head
  `28736fa232d6e54e4ce7f97c1d86644afed566c2` (clean tree).
- Apple M5 Ultra, `applegpu_g17`, macOS 27.0, Metal 4.1, Zig 0.17.0.
- Checkpoint `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` at
  `382e7a98a2a53b4e49c1c2e84782aa638bafaaef` (52 blocks, 36 MoE, 160.71 GiB text).
- Each cold trial resets the KV state before the prompt.

## M=1 decode

The M=1 exact Kulisch path is untouched. On the reported 2K trial it measured
**51.09 tok/s** (raw-text) and **51.37 tok/s** (chat-code) for 127 tokens.

## Cold prefill

Two cold trials were run for each configuration. The reported value is the
slower trial.

| Tokens | Chunk | Trial 1 (ms / tok/s) | Trial 2 (ms / tok/s) | Reported, slower trial (ms / tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2,048 | 3,085.4 / 663.8 | 3,084.2 / 664.0 | 3,085.4 / 663.8 (trial 1) |
| 4,096 | 4,096 | 6,195.9 / 661.1 | 6,207.5 / 659.8 | 6,207.5 / 659.8 (trial 2) |
| 8,192 | 4,096 | 12,382.8 / 661.6 | 12,384.4 / 661.5 | 12,384.4 / 661.5 (trial 2) |

The 2K and 8K pairs are recorded in `2k.json` and `8k.json`. The author receipt
records all three pairs with the same trial values and reported values.

## Correctness

- Chunk invariance: **0/262144** differences for
  `1x2048 vs 2x1024`, `1x2048 vs 8x256`, `1x2048 vs 32x64`, and `1x256 vs 4x64`.
  `1x64 vs 64x1` differs because one row is the exact decode path, not a
  prefill chunking; it is not counted as a chunk-equivalence case.
- `KL = 0`, 100% top-1 agreement on the pinned prompt pack.
- Focused Metal contract: 8 kernels; 8/8 focused checks pass; 5/5 injected-fault
  controls detected; exact routed MoE code 9 projections are bit-exact for M=1
  and M=4; decode invariance 0; prefill chunk invariance 0 for dense, gate and
  MoE.
- 67 FITQ 2.0 launches fit the Apple M1-M5 family limits on this M5 Ultra with
  0 problems.

## Reproduction

Set `TF_NEMOCHONK_MODEL` to the checkpoint directory, then run each benchmark:

```sh
zig-out/bin/tf-nemochonk-check --bench --chunk 2048 --prefill 2048
zig-out/bin/tf-nemochonk-check --bench --chunk 4096 --prefill 4096
zig-out/bin/tf-nemochonk-check --bench --chunk 4096 --prefill 8192
```

Each command was run twice. The table reports both trials and the slower one.
