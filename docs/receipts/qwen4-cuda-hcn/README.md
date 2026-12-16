# Qwen4 CUDA hyper-connection projections

## Decode on the updated branch

Compared `e437a280` with `a13f5a73` on one GB10 using TFQ Ultra at `4671d4bc`, one lane and 1,048,576 tokens of context capacity. Each ABBA run used the same projection setting on both builds. The launcher pinned the loopback port to 8888.

| Mode | Main tok/s | Candidate tok/s | Change | Baseline variation | Speed check |
|---|---:|---:|---:|---:|---|
| [Default](default-receipt.json) | 22.882 | 23.236 | +1.55% | 1.98% | Below speed threshold |
| [TF_QWEN4_FAST_PROJ=1](perf-receipt.json) | 37.007 | 39.416 | +6.51% | 0.08% | Pass |

Both runs matched all four supported prompt pairs and the plain versus drafted check. The different-seed control diverged. Both builds skipped the unsupported logprob case.

The speed claim applies to fast projections. Default results have varied across runs. These measurements ran after compilation finished. The [previous comparison](https://github.com/aakaash9/TensorFold/tree/df9e18451cfc08ae00c538892e7af2839ee47b8f/docs/receipts/qwen4-cuda-hcn) used an earlier main.

## Earlier qualification

Tested `366d8928` against `8f65199e` on GB10 with TFQ Ultra. The seven source commits put the helper extraction first, with 587, 600, 600, 600, 598, 598 and 598 lines in gpu_ops.zig. The final integration keeps the shared DFlash checks, Vulkan environment rule, blank-switch refusal and updated raw hash. The reviewed authors are preserved.

### Decode

The same setting was applied to base and candidate in each ABBA comparison. No comparison across settings is used to attribute a speedup to the PR.

| Mode | Main tok/s | Candidate tok/s | Change | Baseline variation | Speed check |
|---|---:|---:|---:|---:|---|
| [Default](original-default.json) | 23.020 | 23.279 | +1.13% | 1.35% | Within noise |
| [TF_QWEN4_FAST_PROJ=1](original-fast.json) | 36.642 | 39.040 | +6.54% | 0.39% | Pass |

The four supported prompt pairs matched exactly, as did the plain and drafted check. The altered seed diverged. Both arms skipped the unsupported logprob case. Local verification used no private golden map or signing key. A historical hash match is not independent model-fidelity evidence.

### Device checks

All 256 scalar comparisons matched, including output guards. All 24 selected kernels passed and all 23 negative controls failed as planted, with zero limit problems. These were selected kernel checks, not an all-family CUDA sweep. The test runner was built in a diagnostic copy with an install-only target. Native server builds used unmodified sources.

All 60 requests across the two modes, two revisions and one- and two-lane settings matched their references. Repeated chat recovered 48 cached tokens. The two-lane runs included an intentional streaming disconnect followed by two correct simultaneous requests. [Device evidence](device-results.json) includes cold 2K/8K hashes, launch data and memory samples. The 1M setting denotes capacity.

The targeted host suite passed 1,118 tests. The full Mac suite had the same five failing build steps as its base. The frozen server tests passed in both. See the [paired suite summaries](host-comparison.json).

### Longer prompts and concurrency

The extended comparisons used the same native binaries on a second GB10. The local Ultra snapshot `0af8c582` matched the published `4671d4bc` in all 62 weight files, model configuration, tokenizer and template. Its README, export metadata and .gitattributes differed. Both arms of every comparison used one device and the same files. All rates are tok/s unless indicated.

| Active requests | Main default | PR default | Main fast | PR fast |
|---:|---:|---:|---:|---:|
| 1 | 22.5 | 22.5 | 30.1 | 31.4 |
| 2 | 28.5 | 28.5 | 43.6 | 46.1 |
| 3 | 31.9 | 32.0 | 52.5 | 56.1 |

All 18 outputs in each concurrency arm matched solo, serial and the corresponding baseline by token hash. Both the default and fast configurations admitted three lanes and refused four at a 1M context capacity.

| Resident lanes | Cold prompt | Main default (s) | PR default (s) | Main fast (s) | PR fast (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 2K | 29.70 | 28.67 | 13.81 | 11.77 |
| 1 | 8K | 118.91 | 115.24 | 55.68 | 47.42 |
| 1 | 32K | 476.21 | 465.44 | 225.35 | 192.10 |
| 1 | 64K | 947.92 | 933.62 | 453.73 | 385.82 |
| 3 | 2K | 29.77 | 29.51 | 14.81 | 11.75 |
| 3 | 8K | 119.36 | 118.08 | 58.74 | 47.43 |
| 3 | 32K | 480.59 | 475.43 | 237.16 | 192.00 |
| 3 | 64K | 958.66 | 951.63 | 468.72 | 387.86 |

One cold request per length with the prompt cache disabled. The first two single-lane rows are from the initial device. Times measure first token, with 16 generated tokens used to check equality. See [extended results](broader-results.json) for input counts, hashes and decode repetitions.

## Verification

Run `python3 compare.py` in this directory. The extended results retain per-request counts, hashes and timings used in the comparison. The 1M setting is context capacity. Cold prompts were at most 65,536 tokens.

From the repository root, verify the fast run and the default control separately.

```sh
python3 tools/perf_receipt.py verify docs/receipts/qwen4-cuda-hcn/perf-receipt.json
python3 tools/perf_receipt.py verify docs/receipts/qwen4-cuda-hcn/default-receipt.json
```

For each source revision, build with `zig build -Dgpu=spark -Dnvcc="$CUDA_HOME/bin/nvcc"`.
Use `tools/perf_receipt.py run --draft --check-draft` with both native binaries, the pinned Ultra checkpoint,
its tokenizer-compat chat template, `--context 1048576` and `--parallel 1` on each server.
Leave the fast flag unset on both sides for the control. Set it to 1 on both for the fast test.
