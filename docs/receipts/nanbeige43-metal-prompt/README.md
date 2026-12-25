# Nanbeige4.3-3B BF16 prompt processing on Apple M3 Pro

Main `17ce68f0f26b607c2b1e5e9f41703bcbd438192c` is A. Measured code
`cbbe95703b9130b9220de0bdf885bbf3307ccb3a` is B. The checkpoint is
`Nanbeige/Nanbeige4.3-3B@963be8dceaa1c122bf76d50bbc56c5eaff3c0e23`
with both shard hashes checked. The Mac had 14 GPU cores, 36 GiB unified memory,
AC power and macOS 27.2.1. Both builds used Zig 0.17.0.

## Prompt latency

Each arm runs a fresh process with empty KV. The clock comes from the runner's
prompt timer. The final 166,144 BF16 logits matched byte for byte within
each workload. JSON files contain input digests, output digests and raw arm times.
Adjacent pairs alternate AB then BA. The change is the median of per-pair
100 × (B / A − 1), with a negative value indicating lower latency.

| Tokens | Median A ms | Median B ms | Paired change | B slower |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 26,690 | 24,717 | −7.39% | 0/4 |
| 8,000 | 139,528 | 131,682 | −5.62% | 0/2 |

During both prompt runs, one-second samples of `pmset -g therm` recorded no
thermal or performance warnings. GPU clock and temperature were unavailable.
The 8,000-token sample covers only one ABBA block.

## Kernel selection

For a 16-row prompt, two adjacent output columns reuse each input vector
in K, V and down. Each output retains the original dot order, FP32 accumulator
and final BF16 conversion. Other projections keep their existing dispatch.

The isolated test compared `ll_matvec_16` with `ll_matvec_16_o2` on identical
synthetic BF16 buffers. GPU command buffer time was divided by the dispatch count
(10 for down, 80 for K/V). The same buffers stayed hot. The first ABBA block
per shape warmed up the device. Eight further blocks gave the following results.

| K × N | Output stride | Median A µs | Median B µs | Paired change | B slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10,752 × 3,072 | 3,072 | 1,138.93 | 965.55 | −15.28% | 0/16 |
| 3,072 × 1,024 | 8,192 | 96.28 | 83.56 | −13.33% | 0/16 |

`micro.txt` includes the warmup and five comparisons per shape, covering
cancellation and nonfinite inputs. All 327,680 output words matched.

## Correctness checks

- The focused Metal contract passed nonfinite, repeat, shapes, sums and device
  limits. All 14 shapes matched the replaced kernel exactly. The planted
  second-column duplication failed the shape check as expected.
- Final logits matched main at prompt lengths 15, 16, 17, 31, 32, 33, 47, 63,
  64 and 65. Four forced continuations of 32 rows each matched main byte for byte.
- Both builds matched all 32 reference greedy tokens. Against the teacher
  fixtures, the candidate had 250 strict matches, 11 accepted near ties and
  zero rejected rows. These teacher comparisons use a different reference
  from the byte comparisons against main.
- Steps and windows agreed on all 32 rows at widths 7 and 16 and all 64 rows
  after 8,000 tokens at width 16. The planted row was detected in each test.
- The focused served check compared serial cache-off main against the candidate
  with default caching. All 14 responses matched in token IDs, finish reason,
  reasoning and content across greedy and seeded A/B/A reuse plus four concurrent
  requests in each mode. The seed-change controls diverged on all four prompts.
- `test-llama-controls-host` passed and the looped model tests passed 17/17.
  The broader `test-llama` failed to compile on both revisions with the same
  five errors in Dory (three missing openModel calls), Flashnext (alignment)
  and UOCR (grouped_prompt). The Metal contract run covered the new kernel only.

## Served decode

The single-row decode and shared verification callers still use `run` and
`runShared` with prompt mode disabled. Shared forward code changed, but neither
the paired projection nor the head skip runs for those callers. Only intermediate
row-prompt chunks omit final normalization and the vocabulary head. The last
prompt chunk computes the logits as before.

The original unsigned `author-perf-receipt.json` has matching token hashes on all
four supported challenges. Both arms refused the logprobs case. The planted
seed change diverged. The receipt passes verification with `--allow-no-speedup`.
Default speed verification failed at 9.866 → 9.837 tokens/s (−0.29%, 2/2 slower,
0.13% A/A spread and a 0.50% minimum gain). The measured benefit is prompt latency.

Each follow-up arm used a fresh server, a single warm-up, an 8,192-token
context, no draft and no prompt cache. Rates use the repository's streaming
challenge timer, excluding time to first token. All four supported prompts
matched the receipt's token counts and hashes on all 16 follow-up arms.
For throughput, negative changes indicate lower performance. The A/A column
is the median of 100 × (max(A) / min(A) − 1) within each four-run block.
It describes observed variability and is not a statistical confidence bound.

| Workload | Median A tok/s | Median B tok/s | Paired change | B slower | A/A |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two ABBA repeats (`decode.json`) | 9.8365 | 9.6520 | −1.755% | 2/4 | 0.812% |
| ABBA then BAAB (`balanced.json`) | 9.8405 | 9.8525 | +0.005% | 2/4 | 0.306% |
| All repeats | 9.8405 | 9.8405 | −0.015% | 4/8 | 0.561% |
| All runs including the original receipt | 9.8520 | 9.8405 | −0.041% | 6/10 | 0.479% |
| Greedy prose, repeats | 9.8420 | 9.8375 | −0.025% | 4/8 | 0.208% |
| Greedy code, repeats | 9.8470 | 9.8365 | −0.036% | 5/8 | 0.198% |
| Greedy reasoning, repeats | 9.8505 | 9.8270 | −0.117% | 5/8 | 0.618% |
| Seeded prose, repeats | 9.8940 | 9.8875 | −0.272% | 5/8 | 0.385% |

The initial receipt retains per-arm aggregates and only the last per-prompt
measurements. Per-prompt pairs therefore use the repeats. During the second
ABBA repeat a spot check found Spotlight and media analysis using about
357% CPU combined. In the next two blocks, one-second samples showed peaks
up to 281% during B and 72% during A. This is a possible confounder.
All runs are included. The overall median and each repeated cell's median
are within observed A/A variation. These samples cannot rule out small losses.

## Reproduction

Build both revisions from their roots and run the focused contract on B.
Set A and B to the respective build roots, MODEL to the checkpoint directory,
and IDS2 and IDS8 to the corresponding JSON token arrays. The external test
fixtures are identified by their hashes in the timing files. Other arrays
exercise the same procedure with different inputs.

```sh
zig build -Dcpu=apple_m1 -Doptimize=ReleaseFast tf-llama-run native tf-kernel-contract
zig build test-llama-controls-host
zig-out/bin/tf-kernel-contract --only ll_matvec_16_o2
r=docs/receipts/nanbeige43-metal-prompt
python3 "$r/compare.py" "$A/zig-out/bin/tf-llama-run" "$B/zig-out/bin/tf-llama-run" "$MODEL" "$IDS2" --blocks 2
python3 "$r/compare.py" "$A/zig-out/bin/tf-llama-run" "$B/zig-out/bin/tf-llama-run" "$MODEL" "$IDS8"
python3 "$r/decode.py" "$A/zig-out/native/bin/tensorfold-native" "$B/zig-out/native/bin/tensorfold-native" "$MODEL"
python3 "$r/decode.py" "$A/zig-out/native/bin/tensorfold-native" "$B/zig-out/native/bin/tensorfold-native" "$MODEL" --alternate
python3 tools/perf_receipt.py verify "$r/author-perf-receipt.json" --allow-no-speedup
```
