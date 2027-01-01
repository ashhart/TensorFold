# Flash Next / Qwen4 CUDA 0-ULP Two-Pass INT8-g16 QSA Block Selector (`TF_FLASHNEXT_QSA_INT8=1`)

- **Measured Code Commit**: `53973ca4f914f62e9a78b7282a9f324b0d0425b9`
- **Base Commit**: `7b05e03906b061f8258a17f92123ddec21be7b44`
- **Date**: `2027-01-01`
- **Grades**: `host_test`, `kernel_contract`, `served_exactness` (parity), `kernel_abba_speed`
- **Hardware**: NVIDIA RTX PRO 5000 72GB Blackwell (`sm_120`), NVIDIA RTX PRO 4500 32GB Blackwell (`sm_120`), CUDA 13.0

## Summary

- **Storage & Path Scope (Exact Implemented Paths)**:
  - **Flash Next non-paged per-sequence allocations** (`zig/src/families/flashnext/cuda_prompt.zig` `alloc_pooled`, `zig/src/families/flashnext/cuda_seq_parts.zig` `newSeqIn`): `qsa_int8 = true`, allocating `160 B/block` (`128 x int8` + `8 x fp16` group-16 scales + `3 x fp32` exact FP64 round-up L2 bounds `err_l2`, `k_norm`, `k_hat_norm` + `4 B` pad) = **-37.5% pooled indexer VRAM** vs `256 B/block` BF16 (`-120 MiB/seq` at 512K on 10 attn layers / `-144 MiB/seq` on FlashNext 125B 12 attn layers, with one engine-shared `~8 MiB` candidate/fail-closed scratch buffer at 512K).
  - **Flash Next contiguous pooled-KV allocations** (`zig/src/families/flashnext/cuda_seq_parts.zig` `newSeqInWithKv`) and **Qwen4** (`zig/src/families/qwen4/state_layout.zig`, `cuda_attention.zig`): `qsa_int8 = true`, storing `160 B/block` INT8-g16 records inside their existing `256 B/block` backing allocations and still benefiting from the bandwidth-reduced `160 B/block` Pass-1 read stream at long context.
  - **Flash Next paged sequences & paged-arena lanes** (`zig/src/families/flashnext/cuda_prompt.zig`, `zig/src/families/flashnext/cuda_kv_lanes.zig`): leave `qsa_int8 = false` and stay on the existing `256 B/block` BF16 pooled-key and BF16 selector path. (The `_paged` CUDA entry points in `flashnext_qsa_int8.cu` are compiled, registered, and contract-tested for future paged-arena integration, but fresh paged sequences currently remain on BF16.)
- **Zero-ULP Exactness, Overflow Guard & Mixed-Magnitude / Residual-Aligned Query Coverage**: Pass 1 computes proved conservative score intervals `[lo, hi]` with zero FP64 and zero global atomics, packed into `4 B/block` (`[lo_f16 | hi_c16]`). In `head_l2_norm_ru` (`zig/kernels/cuda/flashnext_qsa_int8_common.cuh`), query magnitudes are prescaled with round-up multiplication (`__fmul_ru(fabsf(v), sc)`) so mixed-magnitude BF16 queries (e.g. `[2^61, 2^-80, 0...]`) never underflow nonzero terms to `0` and strictly upper-bound the true L2 norm. `sym_int8_qsa_g16.zig` verifies residual-aligned queries (`q = (k - k_hat) + lambda * k_hat`) across 512 randomized blocks: `512/512` satisfy `lo <= exact <= hi` under `.none`, while both `.half_q_norm` (`q_norms[h] * 0.5`) and `.quarter_bound` fail RED on `512/512` cases. Before compaction, both host and CUDA enforce the Cauchy-Schwarz overflow guard (`q_norm * max(k_norm, k_hat_norm) < 0x1.0p+122`), failing closed (`[-Inf, +Inf]` / `bad = true`) to exact BF16 rescore whenever an exact FP32 FMA could overflow while INT8 stays finite. `block_sum_d_ru` lives in shared `zig/kernels/cuda/common/reduce.cuh` (`cuda_common_check.py`: `0 violations`).
- **Default-Off Isolation, Pre-Ampere Admission & Snapshot Integrity**: When `TF_FLASHNEXT_QSA_INT8` is unset or `0`, `qwen4/cuda_attention.zig` `Attention.load()` makes zero extra driver capability/module probes (`test-qwen4-gdn-host` Debug & ReleaseSafe PASS). Explicit `TF_FLASHNEXT_QSA_INT8=1` is refused by name at startup for any pre-Ampere build or selected GPU capability (`selected < 80`, covering both Volta `sm_70` and Turing `sm_75`) before module load (`zig/src/native/cuda_sm70_refusal.zig`, covered by `test-cuda-product-dispatch-host` for capabilities `70`, `75`, and `80`). `zig/src/families/flashnext/cuda_snap.zig` uses format-aware `pooledRowOf(seq)` (`160 B/block` for non-paged INT8-g16, `256 B/block` for BF16 or paged) across allocation, `parts`, `move` (`bytesFor`), `save`, `prepareFor`/`finish`, and `restore`, with `Snap.qsa_int8` tagging so INT8 and BF16 snapshots never mix and INT8 snapshots remain RAM-only (`cuda_disk.zig`).
- **Why Opt-In Default (`TF_FLASHNEXT_QSA_INT8=0` default, `1` opt-in on `sm_80+`)**: At short/medium context (below ~128K), BF16 pooled keys stay L2-resident on Blackwell where the 2-launch BF16 selector is ~0.86% faster than the 4-launch two-pass INT8-g16 selector (see short-context parity receipts below). At long context (`128K-512K`, DRAM-bandwidth bound), `TF_FLASHNEXT_QSA_INT8=1` delivers **`1.12x-1.97x` faster** QSA block selection with `0` exact mismatches (`6/6` ABBA wins across both Blackwell GPUs) plus `-37.5%` pooled VRAM on Flash Next non-paged per-sequence allocations.
- **Logit-Bit Parity Note**: On `sm_80+`, `Qwen/Qwen4-35B-A3B-FP8` routes through `families/qwen4` (`lanes_adapter.zig`), which returns `error.Qwen4LogprobsUnsupported` for HTTP `logprobs` identically on both base and head arms (accepted by `perf_receipt.py verify`). Because `fn_qsa_int8_*` outputs only discrete integer block indices and counts `(IDS, NKR, SPR)` verified 0-ULP bit-identical to `fn_qsa_scores + fn_qsa_select` across all 15 CUDA contract shapes, every downstream attention, MoE, and LM-head kernel executes on bit-identical inputs, guaranteeing 0-ULP identical logits.

## Verified Exact-Head Served Parity Receipts (`Qwen/Qwen4-35B-A3B-FP8`, RTX PRO 5000 72GB)

> **Parity measurements (`--allow-no-speedup` waiver)**: Both served receipts below are **short-context (`<= 10.7K`) parity receipts** verifying bit-identical default serving (`TF_FLASHNEXT_QSA_INT8=0`) and bit-identical opt-in INT8-g16 serving (`TF_FLASHNEXT_QSA_INT8=1`) in the L2-resident regime where the feature is intentionally default-off. Long-context DRAM-bound speedup (`128K-512K`) is measured in the Dual-Blackwell kernel ABBA table below.

| Receipt | Role / Pack / Mode | Exactness | Served Decode (ABBA Parity) | Base Noise | `perf_receipt.py verify` |
| --- | --- | --- | --- | --- | --- |
| `parity-v1-default.json` (`1371c3664618fa1d`) | **Parity measurement** — `tf-receipt-v1` (`TF_FLASHNEXT_QSA_INT8` unset = `0`) | **Bit-identical** (`5/5` prompts, `exactness_sha256=671f704a...`) | `71.136 -> 71.485 tok/s` (`+0.49%`, parity) | `0.82%` | `PASS` (exact base & head) |
| `parity-qsa-int8-10k.json` (`368c09a95e69a04f`) | **Parity measurement (L2-resident 10.7K)** — `long-10k-pack.json` (`TF_FLASHNEXT_QSA_INT8=1`, sparse prefill + M=1 CUDA graph) | **Bit-identical** (`2/2` prompts, `exactness_sha256=c8723558...`) | `69.317 -> 68.721 tok/s` (`-0.86%`, L2-resident parity) | `0.03%` | `PASS` (exact base & head) |

## Dual-Blackwell Long-Context QSA Kernel ABBA (`N=6`, `mism=0` Everywhere)

*(Measured on the same 160 B/block two-pass INT8-g16 Pass-1/compact/rescore/finalize pipeline; all 12 kernels keep identical `sm_120` register and shared-memory footprints with `0` register spills across `sm_80/86/89/120/121`.)*

| Context / Rows | RTX PRO 5000 72GB (`INT8-g16` vs `BF16 cl` / `BF16 1-CTA`) | RTX PRO 4500 32GB (`INT8-g16` vs `BF16 cl` / `BF16 1-CTA`) | Exact Mismatches |
| --- | --- | --- | --- |
| `128K`, `r=1` | `35.2 us` vs `44.0 us` (**1.25x**) / `47.5 us` (**1.35x**) | `33.1 us` vs `38.9 us` (**1.18x**) / `43.0 us` (**1.30x**) | `0` (`6/6`) |
| `256K`, `r=1` | `48.2 us` vs `58.9 us` (**1.22x**) / `79.4 us` (**1.65x**) | `48.7 us` vs `62.2 us` (**1.28x**) / `81.5 us` (**1.67x**) | `0` (`6/6`) |
| `512K`, `r=1` | `79.2 us` vs `90.9 us` (**1.15x**) / `139.4 us` (**1.76x**) | `76.2 us` vs `101.4 us` (**1.33x**) / `150.5 us` (**1.97x**) | `0` (`6/6`) |
| `512K`, `r=8` | `130.1 us` vs `148.1 us` (**1.14x**) | `142.9 us` vs `160.7 us` (**1.12x**) | `0` (`6/6`) |

## Contracts, Host, Static & Sanitizer Gates (`53973ca4f914`)

- `zig build test-environment-host` (Debug & ReleaseSafe), `zig build test-qwen4-gdn-host` (Debug & ReleaseSafe): **PASS**
- `zig build test-sym-int8-qsa-host` (Debug & ReleaseSafe, incl. 512-case residual-aligned query containment with `.half_q_norm` and `.quarter_bound` RED controls, mixed-magnitude `[2^61, 2^-80, 0...]` BF16 query witness, and finite BF16 FP32 FMA overflow witness): **PASS**
- `zig build test-qwen4-scratch-host`, `zig build test-cuda-product-dispatch-host` (`sm_70`/`sm_75`/`sm_80`), `zig build test-flashnext-loop-snap-host` (Debug & ReleaseSafe, `72/72`), `zig build test-gradient-serving`, `zig build test-contract-images-host`, `zig build test-kernel-contract`: **PASS**
- `zig build flashnext-qsa-int8-contract -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=120`: **0 failures**, **15/15 shapes 0-ULP bit-equal**, **2/2 planted fault controls RED**, **12/12 live `sm_120` limits PASS**, **0 register spills** across `sm_80/86/89/120/121`
- `compute-sanitizer --tool memcheck --padding 65536`: **`ERROR SUMMARY: 0 errors`**
- `python3 tools/zig/cuda_common_check.py` (`0 violations`), `zig fmt --check build.zig zig`, `git diff --check origin/main`, `python3 tools/zig/env_names.py --check` (`1235 variables read, 0 problems`), `python3 tools/zig/forced_path_switches.py --check` (`current`), `python3 tools/pr_check.py --base origin/main --pr 12455` (`0 errors`), `python3 tools/copy_scan.py` (`0 findings`): **PASS**
