# Qwen4 CUDA recurrent-frame rotation (#6556)

**Disposition: SM120 released TFQ exactness qualified within the measured scope. Full ticket acceptance remains open.**

- Base (remote main fetched 2026-12-20): `dd2860f5c31ce54574f75d27d55036c2e40df5fa`
- Candidate: `63ceb9cf229bce8c5702381d5a2998a71ad104ed`
- SHA-256: `9a1023d211356b4dbf19afd679eeee083663894dc4319e2c1a4dc8a17dd3de69`
- Hardware: RTX 5090 Laptop, SM120, 24,463 MiB VRAM; driver 620.70.10, CUDA 13.5.79, Zig 0.17.0.
- Checkpoint: released Qwen4-35B-A3B TFQ Ultra 4.5bpw; config SHA-256 e932acd58836dbb67c0ee07d364d96046f35908e98e1799225831a670cc60edf; index SHA-256 d49cadf896e7ba04906a29de8a4613aaca8b1e9ceb856a8531a9869e5bc80ce8.
- Production server binary SHA-256 ef7263736904a0b17f5fa993d69149e8f4cd9faa5c79c347ddc90cd3cd91b0e5 (R5); later R6/R7 deltas are tests, recipe, and kernel resource registry records only. The R7 focused executable was rebuilt and tested on the final commit.
- Frame rotation and its diagnostics remain off by default.

These measurements are historical receipts from the pinned R7 revision above. The current draft has since been rebased onto main at `c62b146315718d81f5b3ca06e29d80afc4b04123` (candidate `d7f6793d8b6be0786ac97b74cdfcdff52a9ea306`). Keep the R7 results tied to their original source revision; they do not establish qualification for a different current head. Record host, CUDA, released-checkpoint and serving receipts against the rebased candidate before using them for ticket acceptance. SM121 still requires a real device.

## Audit finding disposition

| Finding | Resolution and evidence | Remaining acceptance item |
|---|---|---|
| F01 Scope | Native CUDA factory reached released TFQ Ultra and NVFP4; host factory checks cover BF16, block FP8, TFQ5/TFQ6. Both production TFQ layouts correctly logged their selected layout. | Resident NVFP4 exceeded the 24 GiB admission budget. BF16/FP8 and other packs not run. Flash Next TP2 remains separate, actual TP2 requires two GPUs. |
| F02 Concurrent state | Physical SM120 synthetic resident reference passed distinct prompts, nonzero GDN states, mixed accept, verify and decode outputs, exact logical KV/indexer/conv/PLE/recurrent state, cancellation, snapshot restore, release/reuse. Released TFQ two-lane plain completion hashes matched solo and concurrent in both layouts. | Released concurrent full state comparison beyond the synthetic device gate and SM121 runtime remain unrun. |
| F03 Memory | Production metrics opt-in now reaches serving; TFQ per-stream allocated/reserved state and W=16 high-water, base recurrent frames, split candidate, nonrecurrent frames, separate projection and diagnostic allocations measured. Submitted payload counters and actual GPU memory sampling retained. | Actual DRAM traffic and other architecture measurements remain unmeasured. |
| F04 Production | R7 released TFQ gate passed 102 scored and two warmup cases. The split arm compared all verification-logit and pick digests with the resident ledger before keep, then valid committed state and subsequent decode. Actual native server plain and split MTP completed, with 33/57 MTP drafts accepted and exact result hashes. R6 planted wrong-reference control refused before keep. | Resident TFQ MTP did not fit at the same context. NVFP4 resident target did not fit, split MTP did not fit. Compatible released Qwen4 DFlash2 drafter absent locally; SM121 not available. Actual MTP serving receipts cover completion equality, with forced released verify rows covered independently by the direct gate. |
| F05 Rebase | Historical R7 evidence remains pinned to its original base. The current draft was rebased to full main SHA `c62b146315718d81f5b3ca06e29d80afc4b04123`; `git range-diff` shows all five candidate commits patch-identical across the rebase. The only changed path overlap with the new main range is `CHANGELOG.md`, which preserves both #6556 and #11511. Reviewed #11470's lane forced-close cap against Qwen4 lane integration and #11480's tool-span changes against the trace refusal path. | Current-head focused host and CUDA qualification are pending; open PR landing order remains a separate coordination item. |
| F06 Adaptive | Retain W−1 projections; reserve capacity at admission, allocate once only when multi-row arbitrary-prefix verification first needs it; plain prefill leaves projections unallocated. Real TFQ projection reservation/retained allocation 11,116,800 bytes per stream. | Capacity-class alternatives were not deployed. |
| F07 Replay timing | R7 real TFQ six samples per acceptance count 0..16; CUDA events bracket normal engine.keep, including replay when partial. Separate main/current and state-only kernel sweep for all 16 widths, 128 exact cases, 10 ABBA groups, 80 launches per interval. | State-only prototype remains a separate synthetic kernel experiment and has no production integration or SM121 runtime evidence. |
| F08 Resources | CUDA 13.5 SM120/121 compiler records regenerated and corrected to the cubin parser static shared 2060 bytes. Focused compiler limits gate passed every Qwen4 GDN symbol on both targets. Live SM120 64 registers, zero local bytes, 1024 threads, one active CTA. Default nonzero-stride comparison against pinned main stayed below 3% ratio guardrail at each width. | SM121 live occupancy/performance remains unexecuted. |
| F09 Prefill | Physical CUDA production adapter gate exact across full-or-zero chunks and cancellation without rollback projections. Fixed aggregate prefill commit mode and passed host regression. Released TFQ cache-off plain requests also retained zero projection allocation. | Wider remaining nonrecurrent frame optimization belongs to #6553. |
| F10 Diagnostics | Actual production diagnostics switch is default off. Resident State.open and MTP default avoid diagnostic sidecar/counters; O(layers) diagnostic-only sums gated before computation. Default constructor transcript and existing host regression gates passed. | Dedicated diagnostic overhead benchmark not run; no claim of negligible measured overhead. |
| F11 Trace | Both engine and backend trace sinks refuse before forward preparation/state writes. Physical SM120 refusal, no allocation mutation and subsequent engine reuse passed. | SM121 runtime not tested. |

## Additional confirmed defects fixed in this audit

- Dense admission incorrectly called routed TFQ5 scratch budgeting at zero experts, causing a real CUDA baseline startup refusal. Confirmed on physical GPU; fixed and reproduced the successful resident baseline and new host regression.
- Serving metrics were unreachable; default MTP scratch State.open always enabled counters. Added explicit diagnostic policy and removed unnecessary resident scans.
- Split planning bypassed CUDA optional projection memory planning. Restored the common budgeted plan and accounted outstanding projection reservation.
- Aggregate prefill incorrectly requested arbitrary-prefix rollback despite committing all rows; corrected commit mode.
- Oversized source modules split into focused ownership and test helpers; changed-file lean check clean.
- Resource table used cuobjdump 3084 instead of cubin/device static 2060 bytes; corrected and reran exact limits.

## Qualification receipts

| Revision | Recorded run identifier | Observation |
|---|---|---|
| R4 | job_20261220_215850_dfe6e5 | 206/206 host steps, 1,758/1,758 tests passed. Parallel executable link then stopped at 92% host limit; memory returned to prior level. |
| R4 | job_20261220_221814_48d8da | Full SM120 CUDA runner build 281/281. Serial compiler peak 13 GiB. Duplicate native image compilation cancelled to reuse exact verified image set. |
| R5 | job_20261220_224626_e96e28 | Focused runner 5/5, physical CUDA gate PASS, affected host rerun 79/79 and 642/642, native build 16/16, released TFQ plain exact. MTP explicit depth refused by CLI. |
| R5 | job_20261221_101454_ba8d48 | Default TFQ MTP split loaded, 33 accepted drafts, exact plain token hashes. Resident MTP admission refused, overall job failed its nonvacuity gate as intended. |
| R5 | job_20261221_101629_f328a9 | NVFP4 actual split serving succeeded, resident target admission refused, split MTP admission refused. |
| R6 | job_20261221_102115_d8734d | Released TFQ 104 exact cases and planted wrong-digest refusal before commit; succeeded. |
| R6 | job_20261221_102816_4b0723 | Isolated 48 kernel exactness cases and paired timings passed; stale resource records failed, then fixed in R7. |
| R7 | job_20261221_102949_f9aa04 | Focused CUDA 5/5, both SM compiler limits current, physical SM120 synthetic gate PASS, host contract/integrity 74/74 steps and 542/542 tests, released TFQ 104 exact cases. Succeeded. |
| R7 | job_20261221_103633_f84ce9 | All 16 isolated replay widths, 128 exactness cases, default nonzero-stride guardrail passed. Succeeded. |

The test counts overlap across revisions and are not added. The selected host suites do not constitute the entire repository no-GPU CI. The full CUDA runner built successfully in R4; the corrected, smaller runner executed the Qwen4-specific device and limits gates at R7. Independent reviews and sequential follow-up addressed the findings above.

## Actual released TFQ memory at context 1,024, two lanes, cache off

| Quantity | Resident | Split |
|---|---:|---:|
| Device allocated per stream | 1,185,906,688 B | 179,273,728 B |
| Device reserved per stream | 1,185,906,688 B | 190,390,528 B |
| Baseline recurrent logical frames | 1,132,462,080 B | 1,132,462,080 B (comparison baseline) |
| Split candidate storage | 0 B | 125,829,120 B |
| Nonrecurrent rollback frames | 29,196,288 B | 29,196,288 B |
| Projection reserved / allocated (plain) | 0 / 0 B | 11,116,800 / 0 B |
| Diagnostic host allocation per stream | 5,392 B | 5,392 B |
| GPU sampled used at server ready | 22,861 MiB | 20,941 MiB |

The device-accounted state allocation fell by 960 MiB per stream (84.88%); the sampled two-lane GPU footprint fell by 1,920 MiB. Split MTP allocated the reserved projection owner (11,116,800 B), with total state allocation 190,390,528 B. All runs retained the same precision and 1,024-token capacity. Frame copy begin/commit payload was zero on split. Snapshot transfer remains required when snapshots are used. These are device allocation/accounting and sampled physical GPU occupancy figures; they are not measured physical DRAM bandwidth.

## Actual production server timing samples

| Prompt | Resident plain tokens/s | Split plain tokens/s | Split MTP tokens/s | MTP accepted / proposed |
|---|---:|---:|---:|---:|
| prose | 23.51 | 26.82 | 24.63 | 15 / 25 |
| code | 23.76 | 26.83 | 24.69 | 18 / 32 |

Plain arms use two lanes configured and 32 generated tokens per request. MTP arm uses one lane. These are individual measured request samples with diagnostics enabled, not an interleaved statistically qualified serving speedup. NVFP4 split loaded at 22,495 MiB GPU usage and returned exact plain/copy-path token hashes. Its resident startup reported 23,987,304,288 B target admission against 23,763,577,212 B available.

## Released TFQ keep interval and isolated replay measurements, SM120

CUDA events bracketed normal engine.keep for six samples at each accepted count (two seeds, three repeats). At 0 and 16, split publishes or discards without replay. The separate kernel timings use released head geometry (16 key heads, 32 value heads, 128 wide) and actual resident stride, synthetic finite nonzero inputs, BF16 checkpoint rounding flags and unchanged FP32 recurrence. Each measurement uses ten alternating ABBA groups of 80 warm-cache launches per event interval. Prototype output and sums buffers are unchanged canaries.

| Accepted rows | Resident keep ms | Split keep ms | Per-layer current replay µs | State-only prototype µs | Main/current default ratio |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.136688 | 0.010128 | — | — | — |
| 1 | 0.134624 | 0.502704 | 9.622 | 8.564 | 0.9970 |
| 2 | 0.134896 | 0.606672 | 12.171 | 9.955 | 0.9971 |
| 3 | 0.134176 | 0.719680 | 14.679 | 11.298 | 0.9979 |
| 4 | 0.136288 | 0.834096 | 17.154 | 12.656 | 0.9984 |
| 5 | 0.134928 | 0.946576 | 19.657 | 13.987 | 0.9987 |
| 6 | 0.138784 | 1.059488 | 22.165 | 15.313 | 0.9984 |
| 7 | 0.135952 | 1.170560 | 24.647 | 16.649 | 0.9988 |
| 8 | 0.137072 | 1.280064 | 27.140 | 17.967 | 0.9991 |
| 9 | 0.133904 | 1.403056 | 29.616 | 19.304 | 0.9991 |
| 10 | 0.136784 | 1.517600 | 32.125 | 20.629 | 0.9991 |
| 11 | 0.137280 | 1.621408 | 34.604 | 21.984 | 0.9989 |
| 12 | 0.135152 | 1.739792 | 37.087 | 23.317 | 0.9996 |
| 13 | 0.135872 | 1.848944 | 39.574 | 24.633 | 0.9998 |
| 14 | 0.137440 | 1.967648 | 42.055 | 25.980 | 0.9995 |
| 15 | 0.137552 | 2.080608 | 44.554 | 27.313 | 0.9999 |
| 16 | 0.135200 | 0.010304 | 47.050 | 28.668 | 0.9996 |

All nonzero-stride ratios were within the predeclared 1.03 guardrail. The experimental state-only kernel matched exact final FP32 state for 128 combinations (16 widths × four valid rounding flag sets × two gates), and reduced per-layer replay latency by 11–39%. On live SM120 it has 64 registers, 1,032 static shared bytes, zero local bytes and one active 1,024-thread CTA per SM. It is deliberately kept as a separate experiment in the receipt artifacts, and is not selected by the serving engine.

## Machine-readable evidence

- [Released TFQ resident verification reference](reference.json) and [split comparison and keep timing](comparison.json).
- [Isolated 16-width CUDA experiment](experiment.json), including per-width paired samples, exactness count and resource measurements.
- [Production serving observations](serving.json), with exact token digests and admission outcomes. The retained fields exclude process arguments, local paths and network addresses.
- Compiler resource image SHA-256: `96eefd9a2877d49f704d1ef9586426920e61850bc69523dd93927a0eca0d8e9f`. Both SM120 and SM121 compiled with 64 registers (bad-tail control 61), 2,060 static shared bytes, 1,024-thread bound and zero compiler stack/local bytes. Live SM120 confirmed these resource limits.

## Remaining ticket-level gates

The available laptop supports SM120 only. Runtime exactness, occupancy, memory and performance on SM121 require a real device. Resident MTP and NVFP4 could not be admitted at the tested context, so those arms need adequate hardware. Released TFQ MTP split qualifies the exercised completions, and no compatible local Qwen4 DFlash2 model was available. Full CUDA contract coverage across all families, the affected Flash Next TP2 physical path, other checkpoint formats, long-context workload matrices and cross-PR integration cannot be declared passed from these receipts. Keep the feature default off.
