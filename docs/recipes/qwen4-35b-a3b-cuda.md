# Qwen4-35B-A3B on one CUDA GPU: which build serves it

Qwen4-35B-A3B is the `qwen4_moe` shape. A CUDA binary serves it with `families/qwen4`, or with Flash Next's CUDA
path on a `-Dflashnext-qwen4-moe` build:

| Build | This shape routes to | Formats |
| --- | --- | --- |
| default | `families/qwen4` | ModelOpt NVFP4, Block-FP8 and BF16 checkpoints |
| `-Dflashnext-qwen4-moe` | Flash Next for ModelOpt NVFP4 text and TFQ5 with MLX dense layers; `families/qwen4` for the rest | Flash Next serves ModelOpt NVFP4 text on one GPU; Block-FP8 and BF16 stay on `families/qwen4` |

Both builds serve the shape. The default sends every format to `families/qwen4`; the option build sends ModelOpt
NVFP4 and TFQ5 packs with MLX dense layers to Flash Next and keeps other formats on `families/qwen4`.
[#7380](https://github.com/ashhart/TensorFold/issues/7380) measured the option build's Flash Next path several times
faster on every measure it took, at lower GPU memory, so build the option when you serve a ModelOpt NVFP4 checkpoint
on a GB10. Both engines were exact in that report: drafted output equalled plain.

The report's checkpoint is `RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3`, a ModelOpt NVFP4 repack:

```sh
tensorfold pull RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7
```

## Build for a GB10

```sh
zig build -Dgpu=spark -Dflashnext-qwen4-moe -Dnvcc=/usr/local/cuda/bin/nvcc
# zig-out/native/bin/tensorfold-native
```

For another CUDA architecture, pass its `-Dgpu` instead of `spark`; the [runbook](../../RUNBOOK.md#build-a-server-for-one-gpu)
lists the accepted values and the `-Dnvcc`/`-Dfatbins` requirements. The release archives keep the default engine;
this option needs a source build. Serve the directory as in the [run guide](../run-guide.md#send-a-request); the
binary routes `qwen4_moe` as the table above describes.

## Measured on one GB10

@philip-pentatonic's report in [#7380](https://github.com/ashhart/TensorFold/issues/7380), on
`RadixArk/Qwen4-35B-A3B-NVFP4@7d83fac3c8f038eebf69d6373e332853fb5001a7` at main `ac51fc065e`, Zig 0.17.0, CUDA 13.0,
driver 580.178. Greedy decode of 256 new tokens, median of three; prefill is cold with `max_tokens` 1; first-token
time is a short prompt.

| Build | Decode code, 1 / 4 / 8 streams (tok/s) | Decode prose, 1 / 4 / 8 | Prefill 2k / 8k / 32k (tok/s) | First token | GPU memory idle / peak |
| --- | --- | --- | --- | --- | --- |
| default (`families/qwen4`), MTP | 23.8 / 36.8 / 43.5 | 23.7 / 37.6 / 44.6 | 78 / 78 / n.m. | 0.36 s | 45.9 / 49.2 GB |
| default + `TF_QWEN4_FAST_PROJ=1 TF_QWEN4_FUSED_ARGMAX=1` | 39.9 / 66.6 / 94.6 | 38.3 / 67.4 / 96.4 | 171 / 171 / 168 | 0.20 s | 45.9 / 48.8 GB |
| default + `--drafter` (DFlash2) | 33.6 / 35.8 / 42.1 | 23.7 / 36.3 / 43.1 | 77 / 77 / 77 | 0.38 s | 43.5 / 46.4 GB |
| `-Dflashnext-qwen4-moe` (Flash Next), MTP | 77.2 / 164.1 / 284.4 | 68.2 / 143.2 / 249.7 | 3,896 / 3,955 / 3,815 | 0.04 s | 26.3 / 29.0 GB |

`n.m.` is the report's "not measured": the default engine's prefill at 32k was not taken.

With 8 concurrent prompts of about 6,000 tokens, that report's first token took 152 s on the default engine and about
4 s on the Flash Next build. On a quick source-grounded extraction set, Flash Next scored 690/700 and the default
engine scored 58/60 on a 60-question subset.

## Scope

- Those numbers, the checkpoint and the exactness check are the report's; they were not re-run for this page.
- The option's commit ([`c341faf6`](https://github.com/ashhart/TensorFold/commit/c341faf68)) scopes Flash Next's path
  to ModelOpt NVFP4 text on one GPU; [#7246](https://github.com/ashhart/TensorFold/pull/7246) later routes TFQ5 packs
  with MLX dense layers there too. Those other formats are not measured here.
- The report also saw the default engine's `--drafter` acceptance drop to about 1.1 tokens per round with its fast
  flags on, and saw it refuse another ModelOpt NVFP4 export whose `quantization_config.quant_algo` is
  `MIXED_PRECISION` while Flash Next loaded it. Both are open questions in
  [#7380](https://github.com/ashhart/TensorFold/issues/7380), not addressed here.

## Verified `sm_120` and `sm_121` receipts on `main`

Every checked-in Qwen4-35B-A3B CUDA receipt below preserves bit-exact verbatim BF16 KV cache and passes SHA-256
token parity (`exactness_sha256` and `receipt_sha256`). Verify exactness hashes and active-byte roofline headroom
(`1,792 GB/s` on `sm_120`, `273 GB/s` on `sm_121`) locally with `python3 tools/cuda_roofline_check.py --strict`:

| Hardware | Checkpoint & mode | Measured head tok/s | Receipt |
|---|---|---:|---|
| RTX PRO 6000 Blackwell (`sm_120`) | UTQ 3.92 bpw plain (`c1`) | `218.66` | [perf-receipt.json](../receipts/qwen4-cuda-utq-perf/perf-receipt.json) |
| RTX PRO 6000 Blackwell (`sm_120`) | UTQ 3.92 bpw plain (`c8`) | `306.66` | [perf-receipt-c8.json](../receipts/qwen4-cuda-utq-perf/perf-receipt-c8.json) |
| RTX 5090 (`sm_120`) | ModelOpt NVFP4 M=1 graph plain (`c1`) | `87.15` | [perf-receipt.json](../receipts/qwen4-cuda-m1-graph/perf-receipt.json) |
| RTX PRO 6000 Blackwell (`sm_120`) | Block-FP8 0-ULP wide GDN plain (`c1`) | `71.70` | [perf-receipt.json](../receipts/qwen4-cuda-0ulp-wide-gdn/perf-receipt.json) |
| NVIDIA GB10 / DGX Spark (`sm_121`) | Block-FP8 + DFlash2 verify graph (`c1`) | `49.26` | [perf-receipt.json](../receipts/qwen4-cuda-verify-graph/perf-receipt.json) |

## Experimental aggregate prompt scheduling

`TF_QWEN4_AGG_PREFILL=1` lets the shared lane host prefill up to 16 independent text prompts together on CUDA when
`--parallel > 1` and wide single-stream prefill is not active (`prefill_window == 0`). The default is off. Idle bursts
accept prompts up to 8,192 tokens (capped by `--context`), while concurrent arrivals alongside active decoding cap
batched prompt length at 512 tokens so longer prompts stay on chunked fills without starving decode. Each segment keeps
its solo window size, every forward fits the startup verify-row and scratch budgets, intermediate chunks skip LM-head
projections, and the scheduler allocates no additional device scratch or stream states.

Saved prefixes, interior request/cache cuts, images, traced forwards, wide-prefill checkpoints, and loop/cascade
adapters keep their existing prompt path. Cancellation or yield between aggregate chunks drains pending work cleanly
and releases newly leased lanes before the shared core retries requests individually. Attached drafters (MTP and
DFlash2) receive streamed per-chunk taps so prompts longer than the feature ring absorb without overflow.

Host regressions compare nonzero synthetic state and logit bytes with solo prefill across 2 and 4 uneven sessions,
verify round-robin fairness under tight row budgets, exercise wide-prefill exclusion and active-decode bounds, and
check drafter streaming and failure/cancellation cleanup. CUDA device exactness and throughput on target checkpoints
remain to be confirmed before considering a default-on switch.
