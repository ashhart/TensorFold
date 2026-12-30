# Qwen4 CUDA w=1..8 Verify Graph & PLE Staging Receipt (GB10)

- **Date:** 2026-12-30
- **Base commit:** `74df660656c7ef95fa96f91c50e04e15add2d832` (`upstream/main`, includes merged `#12590`)
- **Code head commit:** `a0e741d2bb316561d66f4afb83777cdc89edf85e`
- **Hardware:** NVIDIA DGX Spark GB10 (`sm_121a`, `linux/aarch64`)
- **Hardware budget note:** Collected on a shared DGX Spark GB10 host where this workload is capped to **~42 GiB of unified memory** (not exclusive access to the whole machine). Peak process RSS across all 4 suites was **34.86 GiB** (`35,699.0 MiB`).
- **Checkpoint:** `slugger2333/Qwen4-35B-A3B-FP8-Abliterated@3f2163ed` (Block-FP8, 40 layers, PLE active at layer 2, QSA `indexer_budget=2048`, `indexer_compress_ratio=4`, dense/sparse limit `2051`) + `RadixArk/Qwen4-35B-A3B-DFlash2` (`--parallel 1 --context 16384 --embedding-residency auto --prompt-cache-gib 0`).

## 1. Per-Width `w=1..8` CUDA Graph Replay, Bit-Exact Parity, and Performance (`per-width-parity.json`)

Every width `w=1..8` was captured and replayed `24–345×` on GB10 (reported via `DecodeGraph.deinit()` teardown telemetry `qwen4 decode graphs: cap=.. upd=.. rep=.. w1=.. w8=..`; previously `keyed_graph.zig` only logged on `captures % 64 == 1`, i.e., capture #1 before any replay occurred). Widths `w=2..8` used `TF_QWEN4_DFLASH_PRICES_MS="30,30.05,30.10,30.15,30.20,30.25,30.30,30.35,4"` with `max_tokens=w+1` (20 greedy + 4 seeded runs each, descending `w=8..2`) on one warm base/head pair to isolate every exact row count `w=2..8`, plus full 160-token steady-state runs for plain `w=1`, priced DFlash2, and stock native MTP.

| Width | Driver / Scope | Base Path → Head Path | Observed `cap / upd / rep` | Base vs Head | Parity (`greedy` / `seeded` / `== plain w=1`) |
|---|---|---|---:|---:|:---:|
| **`w=1`** | Plain (`--no-drafts`, 160 tok) | `m1_graph` → `m1_graph` | `2 / 0 / 345` | `36.41 → 36.26 tok/s` (`-0.41%`) | **Exact / Exact / Exact** |
| **`w=2`** | DFlash2 (`max_tokens=3`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 57` | `38.40 → 36.70 ms` (`+4.43%`) | **Exact / Exact / Exact** |
| **`w=3`** | DFlash2 (`max_tokens=4`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 54` | `70.15 → 41.65 ms` (`+40.63%`) | **Exact / Exact / Exact** |
| **`w=4`** | DFlash2 (`max_tokens=5`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 160` | `80.70 → 76.25 ms` (`+5.51%`) | **Exact / Exact / Exact** |
| **`w=5`** | DFlash2 (`max_tokens=6`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 33` | `102.85 → 91.70 ms` (`+10.84%`) | **Exact / Exact / Exact** |
| **`w=6`** | DFlash2 (`max_tokens=7`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 26` | `137.75 → 107.45 ms` (`+22.00%`) | **Exact / Exact / Exact** |
| **`w=7`** | DFlash2 (`max_tokens=8`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 24` | `120.50 → 116.80 ms` (`+3.07%`) | **Exact / Exact / Exact** |
| **`w=8`** | DFlash2 (`max_tokens=9`, 20g+4s) | `eager` → `verify_graph` | `1 / 0 / 25` | `128.30 → 150.40 ms` (`-17.23%`*) | **Exact / Exact / Exact** |
| **Steady DFlash2** | Priced DFlash2 (160 tok) | `eager` → `verify_graph` | Total sweep: `8 / 0 / 424` (`w1..w8`) | `38.55 → 41.02 tok/s` (`+6.43%`) | **Exact / Exact / Exact** |
| **Native MTP** | Stock default serve (160 tok) | `eager` → `eager` (`tap_readout=true`) | `0 / 0 / 0` (declines graph) | `36.71 → 37.99 tok/s` (`+3.49%`) | **Exact / Exact / Exact** |

*\*Note on `w=8` short-request median (`max_tokens=9`): `w=8` ran as the first slot on a freshly started head server (cold OS page cache for prompt PLE rows), while the 160-token steady-state DFlash2 run immediately after measured `+6.43%` (`38.55 → 41.02 tok/s`), canonical ABBA measured `+3.91%`, and the warm ABBA `w=8` rerun below (§5) measured `+12.20%` (`156.68 → 137.57 ms`, `0.61%` noise).*

## 2. Live `TF_QWEN4_PLE_STAGING_BYTES` Budget Compliance (`ple-staging-budget.json`)

`DecodeGraph` no longer allocates a private `h_ple` host buffer; all graph PLE uploads share `g.ple_staging` (`cuda_ple_rows.stageRowsTo`) and both `runDecodeM1` and `runVerifyGraph` decline the graph path whenever `rows > pleStagingRows(g.ple_staging.limit, g.c.ple_dim)` (`ple_dim = 2048`, `stride = 4096` bytes/row):

| `TF_QWEN4_PLE_STAGING_BYTES` | `Staging.plan` (`slots × rows`) | Tested Width | Expected Graph | Observed `cap / upd / rep` | Bit-Exact vs Base |
|---:|---|---|---|---:|:---:|
| `4096` | `1 × 1` row | `w=1` (`--no-drafts`) | Graphed | `2 / 0 / 250` | **Exact** |
| `4096` | `1 × 1` row | `w=2..8` (DFlash2) | Declined (eager chunked) | `0` multi-width events | **Exact** |
| `32768` | `2 × 4` rows | `w=4` (`max_tokens=5`) | Graphed | `1 / 0 / 12` | **Exact** |
| `32768` | `2 × 4` rows | `w=5` (`max_tokens=6`) | Declined (eager chunked) | `0 / 0 / 0` | **Exact** |

## 3. Canonical ABBA Performance & Parity Receipt (`perf-receipt.json`)

Generated and verified with stock defaults via `tools/perf_receipt.py run --draft --check-draft` and `tools/perf_receipt.py verify`:

- **Receipt SHA-256:** `1e0a1cd26ae0e89348c33e60d505abacc3a42d2a02dc8033746996407d1ec8c6`
- **Exactness SHA-256:** `cd1a1b6979e06fd7b8bb2d69b87a7f8acc527fbe332590ed2a44c2a09c6b8613`
- **Order:** `base, head, head, base`
- **Aggregate decode speedup:** **+3.91%** (`47.409 → 49.264 tok/s`, base-vs-base noise `0.52%`)
- **Negative control (`prose_seeded`, seed `424242` vs `989898`):** `diverged = true`
- **Draft-vs-plain parity (`prose_greedy` on head):** `equal = true` (`6b312c67dcd99c64...`)

| Prompt | Base tok/s | Head tok/s | Gain | `token_equal` |
|---|---:|---:|---:|:---:|
| `prose_greedy` | 41.526 | 43.109 | +3.81% | `true` |
| `code_greedy` | 45.340 | 47.071 | +3.82% | `true` |
| `reasoning_greedy` | 65.645 | 68.017 | +3.61% | `true` |
| `prose_seeded` | 40.774 | 42.050 | +3.13% | `true` |

## 4. Dense, Mid-Decode 2051 Boundary Crossing, and Sparse QSA Parity (`boundary-parity.json`)

Greedy (`temperature=0`) cross-checks under stock DFlash2 defaults (`qwen4 decode graphs: cap=11 upd=0 rep=242 w2=3/0/110 w3=4/0/76 w4=4/0/56`; plain `--no-drafts`: `cap=9 upd=0 rep=613 w1=9/0/613`) exercising accept/reject/rollback, PLE, and dense/sparse QSA transitions (`limit = 2051`):

| Case | Prompt → End Pos | Regime | Base Draft tok/s | Head Draft tok/s | `base_draft == head_draft == head_plain` |
|---|---|---|---:|---:|:---:|
| `dense_accept_reject` | 67 → 323 | Dense QSA | 42.47 | 44.47 (+4.71%) | **Exact** |
| `cross_2051_mid_decode` | 1,981 → 2,201 | Crosses 2,051 mid-decode | 43.09 | 44.65 (+3.62%) | **Exact** |
| `sparse_qsa_2496` | 2,485 → 2,565 | Sparse QSA (`stride=768`) | 43.31 | 45.80 (+5.76%) | **Exact** |
| `sparse_qsa_3366` | 3,345 → 3,425 | Sparse QSA (`stride=1024`) | 44.54 | 46.49 (+4.39%) | **Exact** |

## 5. Warm ABBA `w=8` Follow-Up Rerun (`w8-warm-rerun.json`)

Follow-up noise-controlled ABBA rerun (`base, head, head, base`) isolating `w=8` (`max_tokens=9`, `TF_QWEN4_DFLASH_PRICES_MS="30,30.05,30.10,30.15,30.20,30.25,30.30,30.35,4"`) after 10 warmup requests per arm (warming OS page cache and CUDA graph capture) followed by 24 timed greedy + 4 seeded runs on the same shared ~42 GiB DGX Spark GB10 host (`peak RSS = 34.86 GiB` / `35,695.7 MiB`), comparing pre-`#12588` `base` (`56813f5b042b`) against `head` (`2142e1e17bcf`):

- **Warm ABBA latency reduction:** **+12.20%** (`156.68 → 137.57 ms` mean of round medians, base-vs-base noise `0.61%`)
- **Exactness:** 4/4 rounds bit-exact on both greedy (`token_sha256` identical to `#12588` plain `w=1`) and seeded (`seed=424242`) outputs

| Round | Arm | Path | `w=8` `cap / upd / rep` | Median Decode | Mean Decode | p90 Decode | Peak RSS |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | `base` (`56813f5b`) | `eager` | — | 156.20 ms | 147.40 ms | 158.20 ms | 35,695.5 MiB |
| 1 | `head` (`2142e1e1`) | `verify_graph` | `1 / 0 / 36` | 149.85 ms | 150.01 ms | 151.50 ms | 35,695.7 MiB |
| 2 | `head` (`2142e1e1`) | `verify_graph` | `1 / 0 / 36` | 125.30 ms | 125.07 ms | 126.10 ms | 35,695.5 MiB |
| 3 | `base` (`56813f5b`) | `eager` | — | 157.15 ms | 148.19 ms | 158.80 ms | 35,695.2 MiB |
