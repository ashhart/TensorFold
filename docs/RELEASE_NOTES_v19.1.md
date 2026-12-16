# Thor Forge `v19.1` Release Notes — Jetson AGX Thor (`sm_110a`)

**Release Branch / Commit:** `feat/thor-v19-final @ cf9a26f` (docs synced after frozen audit)  
**Target Silicon:** NVIDIA Jetson AGX Thor (`T5000`, `sm_110a`, 20 Blackwell SMs, 128 GB Unified LPDDR5X, `273 GB/s` spec / `260.09 GB/s` empirical ReadOnly / `242.0 GB/s` Triad, 130 W MAXN, `$5,499` MSRP)  
**Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` (lossless NVFP4 default)  
**Verification:** Independent Clean-Room Audit (`Author != Grader`, locked `1575 / 4266 / 2601 MHz`, `2,746` continuous `1 Hz` telemetry samples, `0` thermal throttles `78.8 °C` peak, `0` `compute-sanitizer --tool memcheck` errors on mixed server + 3,072t score, `0 B` spills on all V19/V19.1 fatbins, `555+` Zig host tests PASS).

---

## 1. Default (`V19.1 DET`) vs. Opt-In Turbo (`V19.1 FAST`) — Exact Trade-Offs

There is **only one architectural difference** between `V19.1 DET` (our recommended default) and `V19.1 FAST` (opt-in turbo): how the 8 routed MoE experts accumulate their Stage-2 outputs during large prefills.

| Dimension (Clean-Room Certified on `out-v19-final/`) | **`V19.1 DET` (Recommended Default)** | **`V19.1 FAST` (Opt-In Turbo)** | Practical Trade-Off |
|---|---|---|---|
| **MoE Stage-2 Reduction** | Deterministic **FP32** (`TF_THOR_V18_MOE_S2_DET=1 TF_THOR_V18_MOE_S2_MODE=v4f32`, `TF_THOR_V17_L2_MOE_PAIR=0`) | Non-deterministic **FP16 `atomicAdd`** directly into L2 (`TF_THOR_V17_L2_MOE_PAIR=1 TF_THOR_V17_L2_MOE_MODE=f16`, `TF_THOR_V18_MOE_S2_DET=0`) | Single-flag toggle; zero binary rebuild needed. |
| **32K / 64K / 128K Cold Prefill (`score-35b`)** | **`15,799.4 / 15,712.3 / 15,303.2 tok/s`** (`2,074 / 4,171 / 8,565 ms`) | **`16,173.7 / 16,050.9 / 15,769.0 tok/s`** (`2,026 / 4,083 / 8,312 ms`) | `FAST` saves `48 ms` @ 32K (`+2.3%`), `88 ms` @ 64K (`+2.1%`), `253 ms` @ 128K (`+3.0%`). **Both beat Single 48-SM DGX Spark (`15,663 / 15,654 / 13,500`) across all 3 lengths.** |
| **Interactive Decode, Voice & Video** | Identical decode/vision kernels (`371` Edit, `107` Prose, `56 ms` Voice, `75–264 fps` Video) | Identical decode/vision kernels | **`~0%` speed difference** on normal interactive chat, coding, and voice turns. |
| **Perplexity (`ΔNLL`) & Logit Error (`AUTOTUNE=0`)** | **`+0.00000000` ΔNLL**, `max_dlse = 0.0` (`w1` & `w7`) | `w1: -0.011578`, `w7: +0.001384`, `max_dlse = 5.99–7.50` | FP16 `atomicAdd` rounding + warp arrival order causes small boundary-token logit jitter. |
| **Greedy Top-1 Agreement (`512` pos)** | **`512 / 512` (`100.0%` bit-exact)** | `485/512` (`94.7%`) on `w1`, `499/512` (`97.5%`) on `w7` | At `temperature=0`, `FAST` flips `~2.5–5%` of tie-breaker tokens and is not bit-reproducible run-to-run. |
| **Real Task Quality Suites** | `7/7` Mia · `15/21` Hard-21 · `10/10 + long4k` `Plain === Spec` | `6/6` 32K 2-hop NIAH · `7/7` Mia · `15/21` Hard-21 · `16/16` Video VQA · `5/5` KV Cert · `15/15 + long4k` `Plain === Spec` | **Zero measurable task-accuracy loss** observed across every functional benchmark on `FAST`. |
| **When to Use** | **Default for production assistants, coding agents, evals, and reproducible serving.** | **Opt-in for max cold-prefill throughput benchmarks or latency-sensitive bulk ingest where non-deterministic FP16 atomicAdd is acceptable.** | |

---

## 2. Clean-Room Certified Scoreboard (`cf9a26f`)

- **Solo Interactive (100% Bit-Exact Speculation, `15/15 + long4k Plain === Spec`):**
  - **Code Edit (512t):** **`370.8 tok/s` cold** (`319.6` warm repeat median)
  - **Math (384t):** **`202.7 tok/s` peak** (`187.2` median)
  - **Fresh Code (512t):** **`174.3 tok/s`** (`0%` warm false triggers via `PROSE_MTP_WARM_GUARD=1`)
  - **Structured JSON (384t):** **`157.8 tok/s` peak** (`140.9` median)
  - **Lossless Prose (384t):** **`106.8 tok/s` cold decode** (`98.1` warm med, dedicated `PROSE_MTP=2` native 248K MTP, bit-exact `Plain === Spec`); **`90.9–93.6 tok/s`** in unified `PROSE_MTP=1` mode
  - **Voice Warm-KV TTFT:** **`55.7–55.9 ms` T3** (`62–63 ms` T2 via `KEY_SHAPE_FIX`, `98.8%` 4-turn KV hit)
- **Long-Context Prefill:**
  - `V19.1 DET` (`+0.000000` ΔNLL): **`15,799 / 15,712 / 15,303 tok/s`** (`32K / 64K / 128K`)
  - `V19.1 FAST` (opt-in): **`16,174 / 16,051 / 15,769 tok/s`** (`32K / 64K / 128K`; real HTTP cold `.last`: `15,502–15,604 / 15,475 / 14,672`)
  - `PR #17` 32K / 36K Warm Follow-Up (`PF_SNAP_TAIL=256`): **`156.0 ms` (`13.35×`)** / **`175.0 ms` (`13.68×`)**
- **64-Agent & 32-Agent Concurrency + Measured `1 Hz` Energy (`INA238` 28 V Wall + `INA3221` GPU):**
  - **C64 512t (`192/192` ok):** **`1,379.2 tok/s` wall** (`1,392.2` peak / **`1,414.2` decode**) at **`93.54 W` 28 V wall = `67.82 mJ/tok` (`14.74 tok/J`)** and **`46.48 W` GPU rail = `33.70 mJ/tok` (`29.67 tok/J`)**
  - **C32 512t (`96/96` ok, `0/3` splits, `DSpark-24 98K`):** **`991.3 tok/s` wall** (**`1,001.4` peak** / **`1,011.0` decode**, `38.5 tok/s/agent`) at **`91.73 W` wall = `92.54 mJ/tok`** and **`44.22 W` GPU = `44.60 mJ/tok`**
  - *Honest Datacenter Grounding:* For 35B-A3B class serving at `C1–C64`, Thor V19.1 (`67.8 mJ/tok` whole-box wall) beats single-GPU H100/H200 (`~180–340 mJ/tok` node share) and B200/GB200 (`~100–225 mJ/tok` node share). Rack-scale B200/GB200 NVL72 crosses ahead (`~25–60 mJ/tok`) once batch size reaches `C256–C1,024+`.
- **Native Blackwell Video & Vision (`16/16` VQA PASS):**
  - ViT Encoder (`16f_640`, 14,080 patches): **`110.38 ms` (`145.0 fps`, `31,889 vis_tok/s`, deterministic)** — `FC12_MX8` cuts MLP DRAM traffic `-35.6%` (`-3.98 GB` / 32f MP4)
  - `mp4_32f_640` TRUE COLD: **`74.6 fps`** (`429.0 ms`, GPU `98.2%` busy, `70.2%` in 40L 35B LLM prefill) · WARM: **`263.5 fps`** (`121.4 ms`)
  - `sliding_16f_1new` (Live Stream): **`120.8 fps`** (`132.4 ms`) · `mp4_32f_1024` COLD: **`37.1 fps`** (`863.5 ms`)
- **5/5 KV-Cache Performance & Integrity Certificate:**
  1. Voice 4-turn: `98.0–98.8%` hit, `0` spurious invalidations
  2. 32K/36K warm (`PF_SNAP_TAIL=256`): `99.17% / 99.01%` hit, `13.35–13.68×` speedup, exact recall
  3. 27K branched prefix rollback: `98.67%` (Branch B) & `99.63%` (`122.2 ms`, `16.0×` rollback to A2), `0` cross-branch bleed
  4. Concurrent shared-prefix resume: `C8 8/8` (`98.64%`) & `C32 32/32` (`98.57%`) exact answers, `0` silent rejections
  5. Video warm KV: `mp4_32f_640` `99.46%` hit (`263.5 fps`), `sliding_16f_1new` `93.28%` hit (`120.8 fps`), `0` drift

---

## 3. Key Architectural Findings & Operational Notes

- **Lossless NVFP4 beat 2-bit `OSAQ10` QTIP by `+25–45%` on Thor:** Hadamard-64 unpack saturates Thor's 20 SMs before DRAM (`M=16: 26.0 → 32.6 ms`), unlike 48-SM DGX Spark. Keep native lossless NVFP4 default.
- **Tegra Unified-Memory Pre-Start Hygiene (`drop_caches`):** After running offline tools (`flashnext-score-35b`), Linux page cache holds ~46 GiB of weights; because Tegra `cuMemGetInfo()` only counts `MemFree`, run `sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'` before starting `tensorfold-native` so the KV pool allocates full headroom (`11,205` pages / `52.7 GiB` instead of `1,386` pages).
- **Gate-0 Silicon Certificate (`100% MFU_irred <= TFU` PASS):** `tf_thor_gdn_v191_g2_prep` (`α_read=1.00×`, `α_write=1.00×` at `13.16 MB` irreducible floor, `276.2 GB/s`), `tf_thor_fold_l2f16` (`1.00×`, `356.2 GB/s`, `0` bank conflicts), `tf_thor_down_w4a4_l2f16` (`0.06 MB` write, L2-resident), `tf_qv_qkv_rope_bf16_v3` (`233.0 GB/s`, `0` bank conflicts).
- **Hard-21 Transparency Note (`15/21`):** Controlled 4-arm bisection on frozen `out-v19-final/` proved `15/21` is bit-identical across `V19.1 FAST`, `V19.1 DET`, `V18.0 Step-0`, and pure `V17-only --no-drafts` (pre-existing CUDA 13.2 single-arch `sm_110a` 1-ULP verbosity shift hitting the `350/450`-token cap 1–2 lines before printing the final answer on valid proofs; zero reasoning degradation; `7/7` Mia, `6/6` 32K NIAH, `16/16` VQA, and `+0.000000` ΔNLL all PASS).

---

## 4. Open-Source Attribution
- **ALDRISE (`@robertjala`):** `DSpark-24` (98K specialists, `SHORTLIST=256`, `MAX_DEPTH=15`, PHOTON `sink_pins=32`), `Slot-SAM v3` corpus architecture, PCA-32 LM-Head & QTIP/PLE4 research.
- **`@Blackwellboy`:** ALDRISE PR `#16` (overlapping streaming stop holdback in `reply_text.zig`) and PR `#17` (`TF_THOR_V19_PF_SNAP_TAIL=256` tail-snapshot warm-KV injection).
