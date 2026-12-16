# Thor Forge `v0.6` Release Notes (`sm_110a`, Qwen4-35B-A3B)

**Release Date:** 2026-12-08  
**Base Engine:** TensorFold `v1.3.8` + Jetson AGX Thor (`sm_110a`) native Zig + CUDA stack (built cleanly on top of `v0.5.1` commit `c3205ada3`)  
**Target Hardware:** NVIDIA Jetson AGX Thor (`sm_110a`, 20 SMs, `128 GB` 256-bit LPDDR5X, `273 GB/s` spec / `253.4 GB/s` STREAM, `2,070` FP4 TFLOPS, `40–130 W` TDP, `$5,499` MSRP)  
**Default Checkpoint:** [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) with EAQ-RHT4 v2 (`--eaq`), NVFP4 KV cache, and `O_DIRECT` AIO NVMe PLE offload (optional drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2))

---

## Executive Highlights

`v0.6` delivers a major high-concurrency leap across 16-, 32-, and 64-agent workloads on a single Jetson AGX Thor while preserving 100% bit-exact speculative verification, zero memory-safety errors, zero new register spills, and `+1.6 GiB` more free RAM in production than publicized `v0.4.0`.

- **64-Agent Swarm MTP (`+13.1%` decode, `+31σ`):** **`743.5 tok/s`** aggregate decode (`666.8 tok/s` wall / **`802.9 tok/s`** `sum_stream`, `12.5 tok/s/agent`, 3-rep median `[740.0..746.5]`, `64/64 OK` across `3/3` runs) vs. `v0.5.1` `657.6 tok/s`, while cutting `p50` TTFT by **`-16.6%`** (`6,060.9 ms → 5,053.4 ms`).
- **32-Agent Swarm MTP (`+12.5%` decode):** **`590.2 tok/s`** aggregate decode (`533.5 tok/s` wall / **`617.9 tok/s`** `sum_stream`, `19.3 tok/s/agent`, 3-rep median `[586.4..597.9]`, `32/32 OK`) vs. `v0.5.1` `524.5 tok/s`.
- **16-Agent Swarm MTP (`+21.7%` to `+28.1%` vs. `v0.4.0`):** `conc_sweep` 256-token swarm reaches **`483.5 tok/s` wall (`507.4` decode)** on code and **`454.9 tok/s` wall (`475.3` decode)** on prose (up from `397.4` / `355.2` in `v0.4.0`).
- **High-Concurrency DFlash2 (`+9.0%` to `+12.3%`):** 512-token Forge swarms reach **`598.4 tok/s`** decode (`644.4` `sum_stream`, `20.1/agent`) at C32 (`+12.3%` vs. `v0.5` `532.9`) and **`693.8 tok/s`** decode (`772.2` `sum_stream`, `12.1/agent`) at C64 (`+9.0%` vs. `v0.5` `636.6`), with C16 reaching **`487.9 tok/s`** decode (`514.4` `sum_stream`, `32.2/agent`).
- **Multi-Stream DFlash2 Graph-Pooling Bug Fixed:** Resolved a latent `CUDA_ERROR_ILLEGAL_ADDRESS (700)` in `SharedKey.initPooled` (`cuda_prompt_windows.zig` + `cuda_window_graph.zig`) where pooled graphs replayed freed per-stream `ring` pointers inside `tapRows` when `cuda_batch_taps.on()` was active across rotating/finishing stream subsets. Gating `dev_ok` on `!taps_on` (with `streams_ok` alignment) and hashing `head2_best` + `s.lanes_dev` in `SharedKey.initEx` eliminates the crash completely with zero impact on MTP.
- **Zero Memory Errors & Zero New Register Spills:** **`0` `compute-sanitizer --tool memcheck` errors** across all three live 35B server passes (MTP ungraphed C1/C4/C20, DFlash2 ungraphed C1/C4/C8, and DFlash2 **graphed** C1/C4/C8 with `WINDOW_GRAPH=1 GRAPH_TAIL=1`), **`0` new/regressed register spills** across `197` audited kernel functions (`31/31` new/modified kernels `LOCAL: 0, STACK: 0`), and **`187/187` Zig 0.17.0 host unit tests PASS**.
- **100% Bit-Exact Determinism:** **`10/10`** greedy SHA parity vs. untouched `v0.5.1` (`c3205ada3`), **`Plain === MTP === DFlash2`** across all 4 domains (`prose`, `code`, `math`, `json`), and **`C1 === C32 === C64`** (`6f3c8c110eb86be1`) across both MTP and DFlash2.

---

## Engineering Summary (36 Files, `+3,521 / -504`)

`v0.6` combines three disjoint `sm_110a` CUDA + Zig optimization tracks with two targeted correctness fixes, all verified bit-identical in clean-room rebuilds:

1. **64-Lane NVFP4 Attention & QSA Selection (`thor_attn_lanes64.cuh`, `thor_kv_nvfp4.cuh`, `cuda_thor_attn_lanes.zig`):**
   - Register-shuffle RoPE (`HALF == 32`) via `__shfl_xor_sync`, removing shared-memory staging and warp sync overhead.
   - Coalesced 8-block warp-level QSA decode scoring (`tf_thor_qsa_scores_lanes64`) with SMEM-cached `IQ`, single page-table lookup per aligned 8-block tile, and `float4` score stores.
   - Register-resident 3-pass 11/11/10-bit radix selection (`thor_sel64`), specialized `G <= 8` double-buffered NVFP4 split-KV chunks (`<= 30 KiB` SMEM, `0` spills), and `float4`-vectorized attention merge.
2. **High-Batch `sm_110a` MoE Experts (`thor_experts.cu`, `thor_experts_body.cuh`, `thor_experts_w4a4.cuh`, `thor_experts.zig`):**
   - New high-batch W4A16 `b36` / `c36` UP & DOWN kernels (`G=8, PARTS=2, KPP=8`, bit-exact with `_me`/`_ea`) using 36 KiB quad-stage bulk copies and dynamic work-stealing across 32- and 64-row tiles (`tf_thor_up{32,64}_b36`, `tf_thor_down{32,64}_c36[_16]`).
   - Dynamic work-stealing W4A4 expert kernels for high-batch / prefill paths.
3. **Exact Two-Stage MXFP8 `Head2`, Device-Table Graph Pooling & Async `O_DIRECT` PLE Overlap (`flashnext_head2.cuh`, `flashnext_batch.cu`, `flashnext_hc.cu`, `thor_gdn_recover.cuh`, `cuda_head2.zig`, `cuda_window_graph.zig`, `ple_odirect.zig`):**
   - **Exact Two-Stage OCP MXFP8 `Head2` (`TF_THOR_HEAD2_MXFP8=1`):** Runs Stage-1 vocabulary ranking via native `sm_110a` OCP MXFP8 `cublasLtMatmul` for high-batch (`n >= 16`) and sampled (`k > 1`) verify windows while retaining affine-4 Q4 (`TF_THOR_HEAD2_KEEP_Q4=1`) for solo greedy (`n < 16`), with separate sound two-term error bounds (`Mx8Stage1.c_e`/`c_w` vs. `Head2.c`), fused `fn_head2_seed_k1`, 256-row persistent `fn_head2_exact_ex`, fast-skip `fn_head2_full_ex`, and direct `fn_head2_best` `[rows, 4]` reduction. Stage-2 always scores every surviving candidate with the exact BF16 `lm_head`.
   - **Device-Table Pooled CUDA Graphs & Multi-Lane Batched Kernels:** Replaces 2.5 KiB by-value launch structs with 8-byte device pointers for GDN RecoverSSM (`lanesFrontDev`, `lanesChainDev`, `lanesKeepShiftDev`) and adds single-launch multi-lane kernels (`fn_ple_conv_lanes`, `fn_ple_shift_lanes`, `fn_late_roll_lanes`) so CUDA graphs pool cleanly across rotating stream subsets at C32/C64.
   - **Split-Graph Async `O_DIRECT` NVMe PLE Overlap:** Splits the graphed forward pass at `ple_layer` so 2048-page single-`io_submit` Linux AIO NVMe gathers (16 MiB DMA buffer) and background token warming overlap behind both `stagePre` and GPU Embed + Layer 0.
4. **Correctness & Hygiene Fixes:**
   - Separated MXFP8 Stage-1 error bounds (`Mx8Stage1.c_e`) from Q4 Stage-1 bounds (`Head2.c`) and eliminated a 1-element out-of-bounds `dummy_c` stack write in `Head2.load`.
   - Fixed the multi-stream DFlash2 `SharedKey.initPooled` graph-pooling bug (`!cuda_batch_taps.on()` + `streams_ok` + hashing `head2_best` and `s.lanes_dev`).
   - Verified via confounder-free DFlash2 shortlist/ladder A/B sweep (`98304` vs. `65536`/`49152`/`32768`; `7,3,3,2,3,3` vs. shorter ladders; `Head2Bit=1` vs. `0`) that current `cuda_dflash.zig` defaults (`SL=98304`, `7,3,3,2,3,3`, `Head2Bit=1`) already strictly dominate at every concurrency tier (`C1..C64`) and were kept unchanged.

---

## Head-to-Head vs. Mia AI Lab DGX Spark FP8 Recipe (`v1.1`)

Comparison against [Mia's AI Lab `Qwen4-35B-A3B` FP8 DGX Spark Recipe (`v1.1`, 2026-12-06)](https://github.com/MiaAI-Lab):
- **Mia DGX Spark FP8 (`v1.1`):** 1× NVIDIA DGX Spark (GB10 `sm_121`, 48 SMs, `128 GB` LPDDR5X, `140 W`, `$6,950`), `Qwen/Qwen4-35B-A3B-FP8`, `512K` context, FP8 KV cache, `PARALLEL=16` max, SparkDash (`temperature=0.7`, `top_k=20`, thinking on).
- **Thor Forge `v0.6`:** 1× NVIDIA Jetson AGX Thor (`sm_110a`, 20 SMs, `128 GB` LPDDR5X, `130 W`, `$5,499` — `$1,451` / `-21%` less), `RadixArk/Qwen4-35B-A3B-NVFP4` + EAQ-RHT4 v2 + NVFP4 KV cache, up to `1M` context and `64` concurrent lanes (`Plain === MTP === DFlash2` bit-exact).

### 1. Output Quality & Logit Fidelity Head-to-Head

Evaluated using Mia AI Lab's exact open-source scripts (`scripts/quality_check.py`, `scripts/hard_quality_eval.py`), long-context needle recall up to `140,371` tokens, TensorFold's 228-item `tools/quality_suite.py`, and exact BF16 teacher-forced scoring (`flashnext-score-35b`) on `v0.6` (`--context 262144 --parallel 2`, DFlash2 EAQ-RHT4 v2 + NVFP4 KV, bit-exact with MTP & Plain at `T=0.0`):

| Quality Benchmark | Mia AI Lab DGX Spark FP8 (`v1.1`, `sm_121`) | **Thor Forge `v0.6` (`NVFP4 + EAQ-RHT4 v2`, `sm_110a`)** | Forensic Detail |
|---|---:|---:|---|
| **Mia `scripts/quality_check.py`** (`7` executable tasks) | **7 / 7 PASS** | **7 / 7 PASS** *(exact & semantic, `6.5 s`)* | `logic_1` self-corrected cleanly to `Alice`; Dijkstra & LRU executed `EXEC_OK` |
| **Mia `scripts/hard_quality_eval.py`** (`21` tasks) | **19 / 21** exact *(20 / 21 semantic)* | **18 / 21** exact *(**19 / 21** semantic, `36.1 s`)* | `math 5/6` (`math_comb` derived `10+20+30=60` accurately before `max_tokens=450` cutoff -> semantic PASS); `code 3/5` (`code_expr` swapped tuple unpack, `code_intervals` used `lo < hi` half-open); `logic 3/3`; `struct 3/3`; `longctx 8K 3-needle 1/1`; `prose_sampled 3/3` |
| **Sampled Prose Lexical Diversity** (`T=0.6`, `hard_quality_eval`) | `dist2=0.957`, `dist3=0.995` | **`dist2=0.958`**, **`dist3=0.992`** | Virtually identical lexical diversity to FP8 on Spark |
| **Long-Context Needle Recall** (`4.3K` to `127.1K+`) | **100% PASS** (`4.3K–127.1K`) | **5 / 5 (100% PASS)** up to **`140,371` tokens** | Exact recall at `4,811` (`0.98 s`), `20,491` (`3.40 s`), `75,251` (`13.22 s`), `91,569` (`16.46 s`), and `140,371` tokens (`26.46 s`, `5,306–6,026 tok/s`) |
| **TensorFold 228-Item `tools/quality_suite.py`** | *(not reported)* | **`191 / 228` (`83.8%`)** strict (`0` unscored, `140.7 s`) | **GSM8K `96/100` (`96%`)** · **IF `20/20` (`100%`)** · **Long-Context `8/8` (`100%`)** · **MMLU `67/100` strict** (`19` misses appended explanations after a letter; `14/19` led with the exact right letter -> **`81/100` semantic MMLU**, **`205/228 = 89.9%` semantic overall**) |
| **2,546-Pos Exact BF16 Logit Fidelity** (`flashnext-score-35b` G-B) | *(FP8 reference)* | **`ΔNLL +0.0023`** (`+0.23%` PPL), 95% CI straddles `0` | Exact `ΔNLL +0.002318`; 95% CI `[-0.0086, +0.0132]` token / `[-0.0047, +0.0103]` cluster; `meanKL 0.03214`, `p95 KL 0.1564`, `KL>1 0.16% (4/2,546)`, `Top-1 94.38%` vs. Exact BF16 (`ΔNLL -0.00343`, `meanKL 0.02575`, `KL>1 0.04%`, `Top-1 94.78%` vs. MXFP8) |

### 2. Throughput Head-to-Head (`tok/s`)

| Workload | Mia DGX Spark FP8 (`v1.1`, `$6,950`) | **Thor Forge `v0.6` (`$5,499`)** | Thor vs. Spark |
|---|---:|---:|---:|
| **C1 Prose — MTP** | `70.9` | **`95.2`** (`P1 T=0.7`) / **`109.7`** (`T=0` warm) | **`+34%` to `+55%`** |
| **C1 Prose — DFlash2** | `79.4` | **`86.1–87.7`** (`P1 T=0.7`) / **`117.8–120.3`** (`T=0`) | **`+8%` to `+52%`** |
| **C1 Code — MTP** | `85.0` | **`104.5–116.3`** (`114.5` wall / `116.3` dec `conc_sweep`) | **`+23%` to `+37%`** |
| **C1 Code — DFlash2** | `86.1` | **`117.1–146.1`** (`144.0` wall / `146.1` str 4-domain; `196.7` math) | **`+36%` to `+70%`** |
| **C16 Concurrent — DFlash2** | `233.2` *(15.5/str)* | **`390.5` wall / `438.3` dec** (256t) · **`479.8` wall / `487.9` dec** (512t) | **`+67%` to `+109%`** |
| **C16 Concurrent — MTP** (`conc_sweep` 256t) | *(not run at C16 MTP)* | **`483.5` wall / `507.4` dec** (code) · **`454.9` wall / `475.3` dec** (prose) | **`~2.0×–2.2×` Spark C16** |
| **C32 Concurrent — MTP / DFlash2** (512t) | *(max `PARALLEL=16`)* | **MTP `590.2` dec** (`533.5` wall) · **DF2 `598.4` dec** (`577.4` wall) | **Beyond Spark C16 cap** |
| **C64 Concurrent — MTP / DFlash2** (512t) | *(max `PARALLEL=16`)* | **MTP `743.5` dec** (`666.8` wall, `802.9` sum) · **DF2 `693.8` dec** (`642.4` wall) | **`3.2×` Spark C16 peak** |
| **Cold Prefill — 8K / 16K / 32K** | `5,775.9` / `5,550.6` / `5,377.7` | **`6,814.9` / `7,567.4` / `7,369.2`** | **`+18.0%` / `+36.3%` / `+37.0%`** |

<sub>*Note: Throughput depends on harness prompts, sampling parameters, and draft acceptance rates. Mia's Spark numbers are from SparkDash (`T=0.7`, `top_k=20`, thinking on, `Qwen4-35B-A3B-FP8`); Thor `P1 T=0.7` uses sampled prose with thinking on, while Forge C32/C64 sweeps measure 512-token deterministic `T=0.0` swarms across `32/32` and `64/64` concurrent agents.*</sub>

---

## Transparent Delta vs. Publicized `v0.4.0` README (`d2ad0a061`) & `v0.5.1` (`c3205ada3`)

To avoid any ambiguity between generations, every metric below is audited side-by-side against **both** the publicized `v0.4.0` README (`d2ad0a061`, BF16 KV + `pread` n-gram) and untouched `v0.5.1` (`c3205ada3`, NVFP4 KV + `O_DIRECT` PLE) in same-session A/B runs on the same Jetson AGX Thor:

| Metric | Publicized `v0.4.0` (`d2ad0a061`) | `v0.5.1` (`c3205ada3`) | **`v0.6`** | Delta vs. `v0.5.1` *(vs. `v0.4.0`)* | Attribution |
|---|---:|---:|---:|---:|---|
| **C64 Forge MTP `agg_decode`** (512t, 3-rep med) | — | `657.6` | **`743.5`** | **`+13.1%` (`+85.9`)** | Direct `v0.6` win (`+31σ`); `802.9` `sum_stream` |
| **C32 Forge MTP `agg_decode`** (512t, 3-rep med) | — | `524.5` | **`590.2`** | **`+12.5%` (`+65.7`)** | Direct `v0.6` win; `617.9` `sum_stream` |
| **C16 Swarm MTP Code / Prose** (`conc_sweep`, 256t) | `397.4` / `355.2` | — | **`483.5` / `454.9`** wall *(`507.4` / `475.3` dec)* | *(**`+21.7%` / `+28.1%`** wall)* | Direct `v0.5`+`v0.6` win |
| **C32 / C64 Forge DFlash2 `agg_decode`** (512t) | — | `532.9` / `636.6` *(v0.5)* | **`598.4` / `693.8`** | **`+12.3%` / `+9.0%`** | Direct `v0.6` win + graph-pool fix |
| **Cold Prefill 8K / 16K / 32K** (`--warmup`) | `8,257 / 8,321 / 8,113` | `6,715 / 7,484 / 7,296` | **`6,815 / 7,567 / 7,369`** | **`+1.5% / +1.1% / +1.0%`** *(`-17.5% / -9.1% / -9.2%`)* | **Inherited from `v0.5`** (`O_DIRECT` AIO PLE + NVFP4 KV); **`v0.6` is `+1.0–1.5%` faster than `v0.5.1`** (bit-exact hash) and `+18–37%` faster than Spark FP8 |
| **Vision 1080p JPG / PNG / 4K JPG** (`65K --par 2`) | `520 / 520 / 1,190 ms` | `517.6 / 525.8 / 1,208.6 ms` | **`512.0 / 521.1 / 1,206.6 ms`** | **`-1.1% / -0.9% / -0.2%`** *(parity vs. `v0.4.0`)* | PASS (4K rep 2 hit `1,183 ms`, faster than `1,190 ms`) |
| **Prod Free RAM** (`262K --par 5 --vision`) | `~84.0 GiB` free | — | **`85.6 GiB` free** (`40,179 MB` used) | *(**`+1.6 GiB` MORE free**)* | `v0.5` NVFP4 KV + `O_DIRECT` PLE trade-off unlocks `+1.6 GiB` extra free RAM, `1M` context, and `64` lanes |
| **2,546-Pos BF16 Logit Fidelity** (`ΔNLL` / `meanKL` / `KL>1`) | `+0.00474` / `0.02842` / `0.04%` | `-0.00080` / `0.03114` *(v0.5 KV4)* | **`+0.00232`** / `0.03214` / `0.16%` | **Lower `ΔNLL` than `v0.4.0`** *(CI straddles 0)* | `meanKL`/`KL>1` shift inherited from `v0.5` NVFP4 KV; perplexity delta improved (`+0.23%` vs. `+0.48%` PPL) |
| **C1 Warm Solo MTP** (fresh-boot 1-warmup, `--par 64`) | — | `104.97` / `105.27` | `102.82` / `103.98` *(warmed: `108.4 / 109.4`)* | `-2.0%` / `-1.2%` *(cold-boot)* | Small `v0.6` cold-boot variance; fully warmed reaches `108.4–109.9` wall (`262K --par 5`: `108.1/109.1`) |
| **DFlash2 `p4_decode` (`--par 4`) C1 / C1_hi / Rust-256** | `148.7 / 119.7 / 120.6` | `115.3 / 133.3 / 98.8` | **`117.1 / 133.7 / 100.1`** | **`+1.6% / +0.3% / +1.3%`** *(`-21% / +12% / -17%`)* | C1/Rust shift inherited from `v0.5` NVFP4 KV output prefix change; **`v0.6` improves over `v0.5.1`** (4-domain mean `145.3` wall / `147.5` str) |
| **DFlash2 `p4_decode` (`--par 4`) P1 (`T=0.7`) / C4 / P4** | `92.8 / 244.3 / 203.6` | `87.8 / 254.4 / 222.0` | `86.1 / 249.6 / 219.0` | `-2.0% / -1.9% / -1.3%` *(`-7.3% / +2.2% / +7.6%`)* | Small `v0.6` trade-off: `cuda_head2.zig` routes `k > 1` sampled top-k through 502 MB MXFP8 Stage-1 even at small `n`; C4/P4 still beat `v0.4.0` |
| **C64 Post-Run Memory** (`--ctx 8192 --par 64`) | — | `44,859` sys / `39,392` GPU / `3,935` HWM MB | `45,792` sys / `39,632` GPU / `4,202` HWM MB | `+933` sys / `+240` GPU / `+267` HWM MB | Keeping both MXFP8 (`502 MB`) + Q4 (`304 MB`) Stage-1 `Head2` + pooled graph buffers |

### Summary of Trade-Offs (Zero Spin)
- **What `v0.6` directly improved over `v0.5.1`:** `+13.1%` C64 MTP, `+12.5%` C32 MTP, `+9.0–12.3%` C32/C64 DFlash2, `+1.0–1.5%` cold prefill (bit-exact), `-0.2% to -1.1%` vision latency, and the multi-stream DFlash2 graph-pooling bugfix.
- **What was inherited from `v0.5` vs. publicized `v0.4.0`:** Replacing BF16 KV + `pread` PLE with native NVFP4 KV + `O_DIRECT` AIO PLE traded `9–17%` of cold prefill throughput and a slight `meanKL` bump (`0.0284 → 0.0321`, while *improving* `ΔNLL` to `+0.00232`) in exchange for **`+1.6 GiB` more free production RAM (`85.6 GiB` free)**, full **`1M` context**, and **`64`-agent concurrency** (up to `743.5` decode / `802.9` `sum_stream` tok/s).
- **Small `v0.6` trade-offs to note:** Keeping both MXFP8 and Q4 Stage-1 `Head2` buffers adds `+240 MB` GPU / `+267 MB` process HWM at C64, and routing `k > 1` sampled requests through MXFP8 Stage-1 trims `-1.3%` to `-2.0%` on low-batch sampled DFlash2 (`P1/C4/P4`). Set `TF_THOR_HEAD2_MXFP8=0` at any time to restore pure Q4 Stage-1 `Head2`.

---

## Reproducibility & Verification Checklist

### 1. Host Unit Tests (Zig 0.17.0, `187/187 PASS`)
```sh
zig build test-kv-pool test-flashnext-loader-host test-flashnext-vision-contracts-host --summary all
```

### 2. Clean-Room `sm_110a` Build
```sh
zig build native \
  -Dtarget=aarch64-linux-gnu.2.28 \
  -Doptimize=fast \
  -Dstrip=true \
  -Dnvcc=/usr/local/cuda/bin/nvcc \
  -Dsm=110 \
  --prefix zig-out-thor
```

### 3. CUDA Spill & Memory-Safety Verification
```sh
# Register spill audit (0 new/regressed spills across 197 functions; 31/31 new/modified LOCAL:0 STACK:0):
cuobjdump --dump-resource-usage zig/kernels/cuda/thor_lane.fatbin
cuobjdump --dump-resource-usage zig/kernels/cuda/thor_experts.fatbin
cuobjdump --dump-resource-usage zig/kernels/cuda/flashnext_batch.fatbin
cuobjdump --dump-resource-usage zig/kernels/cuda/flashnext_hc.fatbin
cuobjdump --dump-resource-usage zig/kernels/cuda/flashnext_mtp.fatbin

# Memory safety (0 errors across MTP C1/C4/C20 and DFlash2 ungraphed & graphed C1/C4/C8):
compute-sanitizer --tool memcheck -- \
  ./tensorfold-native serve models/Qwen4-35B-A3B-NVFP4 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 18099 \
  --context 8192 --parallel 64 --prompt-cache-gib 2 --no-update-check
```

### 4. Canonical Serving Commands (`--eaq` Default)
```sh
# High-concurrency 64-agent swarm (MTP, 743.5 tok/s decode / 802.9 sum_stream):
TF_THOR_DENSE_MXFP8=1 TF_THOR_HC_MXFP8=1 TF_THOR_DENSE_RHT4=1 TF_THOR_HC_RHT4=1 \
TF_FLASHNEXT_TABLE_WARM=0 TF_FLASHNEXT_GRAPH_TAIL=1 \
./tensorfold-native serve models/Qwen4-35B-A3B-NVFP4 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8000 \
  --context 8192 --parallel 64 --prompt-cache-gib 2 --no-update-check

# Production multimodal serving (262K context, 5 streams, vision on, 85.6 GiB RAM free):
TF_THOR_DENSE_MXFP8=1 TF_THOR_HC_MXFP8=1 TF_THOR_DENSE_RHT4=1 TF_THOR_HC_RHT4=1 \
TF_FLASHNEXT_TABLE_WARM=0 TF_FLASHNEXT_GRAPH_TAIL=1 \
./tensorfold-native serve models/Qwen4-35B-A3B-NVFP4 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8000 \
  --context 262144 --parallel 5 --prompt-cache-gib 16 --vision --no-update-check
```

### 5. Verified Clean-Room Artifact SHA-256 Receipts

| Artifact | SHA-256 |
|---|---|
| `v0.6` diff (`c3205ada3` base) | `3818ea6c77bab591f63013c629c10e7672b97756633a0ea57aeda5f2a17ea09d` |
| `tensorfold-native` (`aarch64`, `sm_110a`, stripped) | `a05022834df98ee798626377058bdf4d79da8cc8c79e3a8384260bb95c952700` |
| `flashnext-score-35b` | `70c68c8b2cbc092cc5c61c363e1ef9ea2dca399251571070e30e23a83cd968e6` |
| `thor_lane.fatbin` (`sm_110a`) | `ade2ecf80a8710df93aeed47a9ff6cfb1ec961c4d7c128051d4dd68bb919d4d1` |
| `thor_experts.fatbin` (`sm_110a`) | `ec42f77cd374cceafd3d8a5305b61a6e42737757c7b637e756a755e2a151ce88` |
| `flashnext_batch.fatbin` (`sm_110a`) | `01c8d5155fd63a330bd826417ee7be36c420db23a8c3c03dd8fe191493cd8df8` |
| `flashnext_hc.fatbin` (`sm_110a`) | `2ea315cecb1e6628701ac551d01bd62cae85ca3eab705cb8650d6d695628c03c` |
| `flashnext_mtp.fatbin` (`sm_110a`) | `b3da32012133dd6e3792367b7d5768a06220c6c150eb760bffddbc2f1b6f0ee5` |

---

## License & Credits

Apache-2.0. Built on [TensorFold](https://github.com/ashhart/TensorFold) (`@ashhart`), [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [`drowzeys`](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), Qwen Team, and evaluated against [Mia's AI Lab](https://mia-ai.net/eaq) open-source quality benchmarks and EAQ/KLD methodology.
