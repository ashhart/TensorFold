# Optimization ledger

This page shows which speed and memory optimization applies to which model family, and where each one stands.
A change proven on one family should be ported to the others, not invented again, so each row names the PR that did
it first and the families still to do. The cross-family parts live in shared helpers, so a port is mostly the family's
own hook on top of them. Update a cell in the same PR that changes it.
How to approach a speed change, from bounding it to measuring it, is in [optimizing](optimizing.md).
For a live, code-grounded All-Models x All-Backends scan and diff propagation check, see [win propagation audit](win-propagation-audit.md) (`tools/win_propagation_audit.py`).

Shared helpers that hold the cross-family parts:

- `zig/src/core/kv_pool.zig`: the core KV page pool, its leases and promises. CUDA's plan for it is in
  `zig/src/native/cuda_kv_pool.zig`, and the page reads in `zig/kernels/cuda/common/kv_pages.cuh`.
- `zig/src/core/prompt_radix.zig` and `zig/src/core/kv_prompts.zig`: one prompt store over the pool's pages
  (`TF_KV_SHARE`), with the native adapter in `zig/src/native/prompt_pages.zig`.
- `zig/src/core/kv_ledger.zig`: the admission ledger the lane host checks for every request.
- `zig/src/core/lane_host.zig` and `zig/src/core/lanes/`: rounds, shared drafts, copy drafts (`context_copy.zig`,
  with the search in `zig/src/core/copy_index.zig`) and `--decode-share`.
- `zig/src/core/checkpoint_prefetch.zig` (`TF_LOAD_PREFETCH`), `zig/src/core/direct_gather.zig` and
  `zig/src/core/direct_io.zig`: load read-ahead and reads past the page cache.
- `zig/src/native/disk_spill.zig` and `zig/src/native/cuda_disk.zig`: kept prompt states on disk.
- `zig/src/cuda/graph_cache.zig`, `zig/src/cuda/grouped.zig` and `zig/src/cuda/experts.zig`: CUDA graphs, the
  expert plan and the grouped expert call.
- `zig/src/cuda/window_attention.zig` `promptRows`: the shared prompt attention over a window.
- `zig/kernels/cuda/common/`: shared CUDA headers (`fp_pairs.cuh`, `cp_async.cuh`, `reduce.cuh`, `vec.cuh` and others).
- `zig/src/core/bf16_round.zig`: the one fp32-to-bf16 rounding every host copy uses.
- `zig/src/core/bf16_matvec.zig` and `zig/kernels/metal/core/bf16_matvec.metal`: one-row BF16 output multiplicity and launch geometry.
- `zig/src/core/profile.zig` and [profiles](profiles.md): the `--profile` switch registry.
- `zig/src/core/contract/` and the [kernel contract](kernel-contract.md): the gates a new or ported kernel passes.
- `zig/src/core/prompt_tail.zig`: the last layer's kept tile ([#2229]) and the chunks nothing reads ([#2432]).
- `zig/src/core/state_walk.zig`: one walk for kept prompt states ([#2215]).

Flash Next CUDA sampled reductions: one check in top-k and batched verify/draft completions prepared (#2920);
CUDA candidate bytes, parity and served/speed qualification are pending.

Qwen3.8-27B on Thor has an opt-in cuBLASLt path for 4,096-row NVFP4 gate/up prefill ([#8043], closed [#7431]).
Operator byte equality and timing were measured on Thor. Served token identity and prompt latency are pending.

Qwen4 CUDA ranks all 256 expert logits per row in parallel, then normalizes the eight selected logits in order.

Qwen4 CUDA can fuse the two hyper-connection projection stages for 1–16 rows with `TF_QWEN4_FAST_PROJ=1`.

Qwen4 CUDA EXL3 can batch selected expert pairs in groups of 16 during prefill. [#7520](https://github.com/ashhart/TensorFold/pull/7520)

Qwen4 CUDA can save a GDN layer's three convolution taps across all rows with one launch. GB10 byte checks passed.
Served throughput and full model exactness remain pending.

Qwen4 Metal can hold ModelOpt NVFP4 routed experts within `expert_cache_bytes`, reading missing ones past the OS file
cache through `core/fsr`; tokens and logits do not depend on the limit. See [the recipe](recipes/qwen4-35b-a3b-metal-nvfp4.md).

Four B70 ranks share selected Qwen4 FP8 sparse attention indices on long prompt chunks. [#6432](https://github.com/ashhart/TensorFold/pull/6432)

Inkling 2, Spark2.5, Llama and Ricursive Metal have prepared one-row BF16 output sharing. OUT=4 is the default;
OUT=2/8 and the legacy OUT=1 remain selectable. Linux host parsing and planted-control checks are green. The macOS
recording checks, Metal bit-equality, served token identity and tokens/s are not yet measured, so this is not a `done`
speed result. The #5656 fused-projection caller is not migrated and has no new speed or byte-equality evidence here.

## The table

Each cell is one of these:

- `yes`: applies, not done yet.
- `no`: does not apply, with a short reason.
- `done`: on main. A closed PR that the maintainers landed on main counts as done.
- `failed`: tried and measured, with no gain, or rejected.
- `open`: a PR is open.
- `?`: can't tell from the code and the PRs.

`done¹` means the code is on main but no single PR for it was found. `C`, `M`, `H` and `X` name the backend (CUDA,
Metal, HIP, XPU) where it matters; with no letter, the cell is about CUDA. The table is split into parts of five
columns or fewer to keep lines short. The first three parts hold the native families, the most active first. The
last two hold the families with only a Metal, HIP or scoring backend.

| Optimization | q3.5 | fnext | glm | gem4 | nemo |
| --- | --- | --- | --- | --- | --- |
| 1. Prompt tail | done [#2229] | yes | yes | done [#2432] | done [#2432] |
| 2. Paged KV | done C[#1750] M[#1294]; M tensor-unit causal prompt bounds prepared (#2912) | done [#1169] | done [#1163] | done [#1619] | done C[#935] M[#1537] |
| 3. Prompt store | done [#1357] | yes (host store) | done [#1732] | done [#1883] | yes C, done M[#1850] |
| 4. iGPU states | done [#2113] | done¹ | yes | done¹ | done¹ |
| 5. State walk | done C[#2392] | done C[#2392] | done [#2215] | done C[#2392] | done C[#2392] |
| 6. KV ledger | done [#2127] | done [#2127] | done [#2127] | done [#2127] | done [#2127] |
| 7. Host KV tier | yes | yes (core tier done [#1501]) | done [#1795] | yes | yes |
| 8. Disk cache | done C[#1358] | done C[#1359] M[#519] | done C[#1411] M¹ | done C[#3135] | done C[#1413] M¹ |
| 9. FP8 KV | done [#886] | yes | done¹ | yes | yes |
| 10. FP4/FP8 decode | yes | yes | yes | no (affine) | yes |
| 11. Fused proj. | done [#1783] | done¹ | done¹ | done [#1783] | done [#1783] |
| 12. Add + norm | done H[#2099] | no (bound <1 %) | yes | done¹ | done [#796] |
| 13. MoE grouped | done [#605] | done [#1351] M[#2784]; C TFQ3 [#5602] | done [#864]; paired C prompt experiment; routed TFQ3 C prefill open | no (dense) | done [#558] |
| 14. CUDA graphs | done¹ | done [#1786] | done [#2279] (opt-in) | done [#1174] | done [#615] |
| 15. MTP | done [#1562]; dense C done [#3582] | done [#1925] | done [#1585]; wide C done [#2257] | done [#1385] | done [#997] |
| 16. DFlash(2) | done [#1465] | yes | done C[#979] (prompt taps only), open M[#3152] | done C¹ M[#879] | done C (#11130), targets without an MTP head |
| 17. DSpark | yes | yes | yes | yes | yes |
| 18. Copy drafts | done [#1477] | done [#468]; wide C open | done [#2146]; wide C done [#2257] | done [#2022] | done [#1974] |
| 19. Shared drafts | done [#1562] | no (null [#1762]) | done [#1779]; sampled CUDA windows share a logit gather; cap C done [#2257] | done [#1779] | done [#768] |
| 20. Solo chunks | yes | done C[#1733] M[#2167] | done [#1823] | done C[#2391] | yes |
| 21. Read-ahead | done [#1928] | no (row 22) | done [#1616] | done [#1928] | done [#2033] |
| 22. Direct load | done [#2282] | done [#1901] | yes | done [#2282] | done [#458] |
| 23. Page drop | done [#1884] | done [#1880] | done [#600] | done [#1884] | done [#1884] |
| 24. L2 prefetch | failed [#2014] | no (null) | done [#2162] | no (null) | failed [#2014] |
| 25. TP ranks | done H[#655] | done C[#1771] H[#817] | done [#855] | yes | done¹ |
| 26. Pipeline | done [#2115] | yes | yes | yes | yes |
| 27. Profiles | done [#1944] | done [#1944] | done [#1959] | done [#1944] | done [#2061] |
| 28. Scale index | ? | done C M[#2760] M[#2805] | ? | ? | ? |
| 29. DSpine | done C[#2633] | no (no drafter) | no (no drafter) | no (no drafter) | no (no drafter) |
| 30. Small-kernel fusion | ? | failed H[#1603] | ? | ? | ? |
| 31. Stream-tile prefetch | ? | failed H[#1603] | ? | ? | ? |
| 32. Filled-item prompt grid | ? | failed H[#1603] | ? | ? | ? |
| 33. Dependent launches | ? | ? | done¹ [#3652] | ? | ? |
| 34. Rows together | ? | ? (oQ4e dense is 5–8 bits) | no (no HIP) | no (no HIP) | failed H[#3305] |
| 35. FP8 KV prefill waits | failed C[#3741] | ? | ? | ? | ? |
| 36. Qwen normalization and head | failed C[#3741] | ? | ? | ? | ? |
| 37. Text metadata uploads | failed C[#3741] | ? | ? | ? | ? |
| 38. Greedy readback | ? | ? | ? | ? | ? |
| 39. Drafted rows share the walk | done H[#4754] (carries [#4673]) | ? | ? | ? | ? |
| Lossless BF16 device embeddings | done C [#6086] (opt-in, closed [#6073]) | ? | ? | ? | ? |
| 40. Mapped host embeddings | yes | ? | ? | open C[#5074] | ? |
| 41. Optional sampler probability output | ? | ? | yes C [#3711] | ? | ? |
| 42. Small-row FP8 prompt tile | done [#5244] (opt-in) | no (no NVFP4 prompt) | done [#5244] (opt-in) | no (no NVFP4 prompt) | done [#5244] (opt-in) |

Flash Next Metal's SSD expert forecast, rolling reads and reply-level draft-depth selection are under review
([#5879], Refs [#3667]); the matched one-stream M6 comparison is in the archived draft
[receipt](receipts/README.md) `flashnext-ssd-3667`.
This is inference-time SSD read-ahead, separate from row 21's checkpoint load read-ahead.

Flash Next Metal DFlash2 landed on the shared drafter runtime in [#10581] (closed [#1484]). The
archived one-stream M6 [receipt](receipts/README.md) `flashnext-metal-dflash2` has exact greedy output and a missed
decode speed gate.

Flash Next Metal can keep older attention rows on SSD with `--horizon-kv DIR`, Qwen4-35B-A3B only ([#12117]). It is
opt-in, bit-exact and, at contexts well above its window, saves memory, with no speedup claimed; its limits and checks
are in the [guide](recipes/horizon-kv-metal.md).

| 42. Parallel routing | ? | done M[#5506] | ? | ? | ? |
| 44. Wide Metal prompt passes | ? | ? | ? | ? | ? |

| Optimization | kol1 | spk25 | dory | mm3 | dsv41 |
| --- | --- | --- | --- | --- | --- |
| 1. Prompt tail | yes | yes | yes | yes | yes |
| 2. Paged KV | done [#1620] | done [#1653] | done [#1284] | yes | yes (own pool) |
| 3. Prompt store | done [#1755] | done [#1756] | done [#2430] | yes | yes |
| 4. iGPU states | done¹ | done¹ | done¹ | done¹ | yes |
| 5. State walk | yes | yes | yes | yes | yes |
| 6. KV ledger | done [#2127] | done [#2127] | done [#2127] | yes | yes |
| 7. Host KV tier | yes | yes | yes | yes | yes |
| 8. Disk cache | yes | done [#3135] | done [#3135] | yes | done¹ |
| 9. FP8 KV | yes | yes | yes | yes | no (FP8 by design) |
| 10. FP4/FP8 decode | failed [#1448] | no (bf16) | yes | no (EXL3) | yes |
| 11. Fused proj. | done¹ | done [#1783] | done [#3131] | done¹ | done¹ |
| 12. Add + norm | done¹ | done¹ | done [#1256] | done¹ | done M[#1714] ? C |
| 13. MoE grouped | done¹ | no (dense) | no (dense) | done [#1388]; Metal Q8 opt-in `TF_MINIMAX_Q8_GROUPED`, device gate pending | done M[#1707] |
| 14. CUDA graphs | done¹ | done¹ | done¹ | yes | done¹ |
| 15. MTP | no (no head) | no (no head) | no (no head) | no (DSpark) | no (DSpark) |
| 16. DFlash(2) | yes | yes | yes | done¹ | yes |
| 17. DSpark | yes | yes | yes | done¹ | done [#1751] |
| 18. Copy drafts | done [#2022] | done [#2022] | done [#2022] | done [#2022] | done¹ |
| 19. Shared drafts | no (copies) | no (copies) | no (copies) | done [#1426] | done¹ (opt-in) |
| 20. Solo chunks | yes | yes | yes | yes | done M[#2950] |
| 21. Read-ahead | done [#2033] | done [#2033] | yes | done [#2033] | done [#2033] |
| 22. Direct load | yes | done [#2449] | done [#2449] | yes | done [#1924] |
| 23. Page drop | done [#1884] | done [#1884] | done [#1884] | done [#1884] | done [#1884] |
| 24. L2 prefetch | yes | yes | yes | yes | done¹ |
| 25. TP ranks | yes | no (4B) | yes | done [#1388] | done¹ |
| 26. Pipeline | yes | no (4B) | yes | yes | yes |
| 27. Profiles | done [#1944] | done [#1944] | done [#2306] | yes | yes |
| 28. Scale index | ? | ? | ? | ? | ? |
| 29. DSpine | no (no drafter) | no (no drafter) | no (no drafter) | no (no drafter) | no (no drafter) |
| 30. Small-kernel fusion | ? | ? | ? | ? | ? |
| 31. Stream-tile prefetch | ? | ? | ? | ? | ? |
| 32. Filled-item prompt grid | ? | ? | ? | ? | ? |
| 33. Dependent launches | ? | ? | ? | ? | ? |
| 34. Rows together | no (no HIP) | no (no HIP) | no (no HIP) | no (no HIP) | no (no HIP) |
| 35. FP8 KV prefill waits | ? | ? | ? | ? | ? |
| 36. Qwen normalization and head | ? | ? | ? | ? | ? |
| 37. Text metadata uploads | ? | ? | ? | ? | ? |
| 38. Greedy readback | ? | ? | ? | ? | ? |
| 39. Drafted rows share the walk | ? | ? | ? | ? | ? |
| 40. Mapped host embeddings | ? | ? | ? | ? | ? |
| 41. Optional sampler probability output | ? | ? | ? | yes C [#3711] | ? |
| 42. Parallel routing | ? | ? | ? | ? | ? |
| 43. Small-row FP8 prompt tile | no | no | done [#5244] (opt-in) | no | no |
| 44. Wide Metal prompt passes | ? | ? | ? | ? | ? |

| Optimization | lfm2m | lfm3 | qwen4 | ling |
| --- | --- | --- | --- | --- |
| 1. Prompt tail | yes | no (no CUDA) | no (n/a) | no (no engine) |
| 2. Paged KV | done C[#1503] | yes | yes | yes |
| 3. Prompt store | done C[#1503] | yes | yes | yes |
| 4. iGPU states | yes | yes | yes | yes |
| 5. State walk | yes | yes | yes | yes |
| 6. KV ledger | yes | yes | yes | yes |
| 7. Host KV tier | yes | yes | yes | yes |
| 8. Disk cache | yes | yes | yes | yes |
| 9. FP8 KV | yes | yes | yes | yes |
| 10. FP4/FP8 decode | no (affine) | yes | yes | no (EXL3) |
| 11. Fused proj. | yes | done¹ | done¹ | yes |
| 12. Add + norm | done M[#822] | done X[#1696] | yes | yes |
| 13. MoE grouped | done M[#822] | no (dense) | no (dense) | done M[#1836] |
| 14. CUDA graphs | yes | yes | done C (M=1 decode graph, Refs #11417) | yes |
| 15. MTP | no (no head) | no (no head) | no (no head) | yes |
| 16. DFlash(2) | yes | yes | yes | yes |
| 17. DSpark | yes | yes | [GB10 opt-in](recipes/qwen4-dspark16-cuda.md) | yes |
| 18. Copy drafts | done M¹ | done X[#1696] | done¹ | yes |
| 19. Shared drafts | done [#1779] | no (no head) | no (no head) | yes |
| 20. Solo chunks | yes | yes | yes | yes |
| 21. Read-ahead | yes | yes | yes | yes |
| 22. Direct load | yes | yes | yes | yes |
| 23. Page drop | done M[#1885] | yes | done [#1887] | yes |
| 24. L2 prefetch | yes | yes | yes | yes |
| 25. TP ranks | yes | no (1.7B) | yes | done C [#850] |
| 26. Pipeline | yes | no (1.7B) | yes | yes |
| 27. Profiles | yes | yes | yes | yes |
| 28. Scale index | ? | ? | ? | ? |
| 29. DSpine | no (no drafter) | no (no drafter) | no (no drafter) | no (no drafter) |
| 30. Small-kernel fusion | ? | ? | ? | ? |
| 31. Stream-tile prefetch | ? | ? | ? | ? |
| 32. Filled-item prompt grid | ? | ? | ? | ? |
| 33. Dependent launches | ? | ? | ? | ? |
| 34. Rows together | no (no HIP) | no (no HIP) | no (no HIP) | no (no HIP) |
| 35. FP8 KV prefill waits | ? | ? | ? | ? |
| 36. Qwen normalization and head | ? | ? | ? | ? |
| 37. Text metadata uploads | ? | ? | ? | ? |
| 38. Greedy readback | ? | ? | ? | ? |
| 39. Drafted rows share the walk | ? | ? | ? | ? |
| 40. CPU KDA heads | n/a | n/a | n/a | done CPU, exact independent heads (Refs #1247) |
| 41. Mapped host embeddings | ? | ? | ? | ? |
| 42. Optional sampler probability output | ? | ? | ? | ? |
| 42. Parallel routing | ? | ? | done¹ M (q4_route, 32 lanes per row) | ? |
| 43. Small-row FP8 prompt tile | no | done [#5244] (opt-in) | no | no |
| 44. Wide Metal prompt passes | ? | ? | open M (opt-in) | no (no engine) |

q3.5 `qwen3_5` (C, M, H, X), fnext `flashnext` (C, M, H), glm `glm` (C, M), gem4 `gemma4` (C, M, X),
nemo `nemotron` (C, M, H, X), kol1 `kolibri1` (C), spk25 `spark25` (C, M),
dory `dory` (C), mm3 `minimax_m3` (C, M), dsv41 `deepseek_v41` (its own CUDA binary, not the release's CUDA server;
M), lfm2m `lfm2_moe` (C, M), lfm3 `lfm3` (X; C on [#1508]), qwen4 `qwen4` (C, M),
ling `ling` (C TP=1/TP=2, closed [#850]; CPU host/GGUF).

The Clef-2 BF16 decision benchmark covers the CUDA Qwen4 MoE readout with stacked experts kept in checkpoint
order; its archived [receipt](receipts/README.md) `clef2-gb10` has a section for each change below. Ordinary
generation continues to use its existing packed layout. Its attention chunks launch only the positions with keys
left, the mixer RMS runs a warp per item, and the host tables are prefaulted after binding, all bit for bit. The
residual inject now runs inside the next mix's normalization, and a decision's slot lease skips zeroing the state it
never reads, both bit for bit. An opt-in fast tier, outside the exact receipts, runs the routed experts as MXFP8 or
MXFP4 and full attention as one flash kernel. `TF_CLEF_FAST_DELTA=1` runs the gated delta-net in one launch a layer
and `TF_CLEF_FAST_MIX=1` each hyper-connection mix in two fused passes. At `--tp 2|4` one record runs on two or four
GB10s, bit for bit, the fast tier included. With the opt-in `TF_CLEF_FAST_TOKEN_SPLIT=1` the fast tier splits by
tokens instead, 1.50× on two GB10s and 1.97× on four at 3,357 tokens. The delta-net launch spreads each value
head over up to four CTAs and fills all 48 SMs of a GB10, with the bytes of the one-CTA launch
([receipt](receipts/clef2-delta-all-sm/README.md)).

| Optimization | q27 | lfm2 | llama | step5 |
| --- | --- | --- | --- | --- |
| 1. Prompt tail | done M[#2436] | no (n/a) | no (Metal) | no (Metal) |
| 2. Paged KV | done M[#2283] | no (scores) | yes | yes |
| 3. Prompt store | yes | no (scores) | yes | yes |
| 4. iGPU states | no (unified) | no (scores) | no (unified) | no (unified) |
| 5. State walk | yes | no (scores) | yes | yes |
| 6. KV ledger | yes | no (scores) | yes | yes |
| 7. Host KV tier | yes | no (scores) | yes | yes |
| 8. Disk cache | done¹ | no (scores) | yes | yes |
| 9. FP8 KV | yes | no (scores) | yes | yes |
| 10. FP4/FP8 decode | no (Metal) | no (bf16) | no (Metal) | no (Metal) |
| 11. Fused proj. | done¹; mixed KV, norm-RoPE and fused cache/QA prepared #2940 | yes | yes | done¹ |
| 12. Add + norm | done M¹ | done¹ | done¹ | yes |
| 13. MoE grouped | done [#1125] | no (dense) | no (dense) | done¹ |
| 14. CUDA graphs | no (Metal) | no (scores) | no (Metal) | no (Metal) |
| 15. MTP | done M[#2464] | no (scores) | no (no head) | done¹ |
| 16. DFlash(2) | done [#578]; X vocabulary sharding done [#6756] [#6796] (closed [#6386]) | no (scores) | yes | yes |
| 17. DSpark | yes | no (scores) | yes | yes |
| 18. Copy drafts | done¹ | no (scores) | done M¹ | done M¹ |
| 19. Shared drafts | done [#578]; X plain-cost guard done (closed [#6387]) | no (scores) | no (no head) | yes |
| 20. Solo chunks | M5 yes; pre-M5 implemented M[#2916], device gate pending | no (scores) | yes | yes |
| 21. Read-ahead | no (Metal) | yes | no (Metal) | no (Metal) |
| 22. Direct load | yes | yes | yes | yes |
| 23. Page drop | done M[#1885] | done [#1884] | done M[#1885] | done M[#1885] |
| 24. L2 prefetch | no (Metal) | no (scores) | no (Metal) | no (Metal) |
| 25. TP ranks | done [#1434] | no (small) | yes | yes |
| 26. Pipeline | done M[#2375] | no (small) | yes | yes |
| 27. Profiles | yes | yes | yes | yes |
| 28. Scale index | ? | ? | ? | ? |
| 29. DSpine | done M[#2634] | no (scores) | no (no drafter) | no (no drafter) |
| 30. Small-kernel fusion | ? | ? | ? | ? |
| 31. Stream-tile prefetch | ? | ? | ? | ? |
| 32. Filled-item prompt grid | ? | ? | ? | ? |
| 33. Dependent launches | ? | ? | ? | ? |
| 34. Rows together | no (no HIP) | no (no HIP) | no (no HIP) | no (no HIP) |
| 35. FP8 KV prefill waits | ? | ? | ? | ? |
| 36. Qwen normalization and head | ? | ? | ? | ? |
| 37. Text metadata uploads | ? | ? | ? | ? |
| 38. Greedy readback | ? | ? | ? | ? |
| 39. Drafted rows share the walk | ? | ? | ? | opt-in M: `TF_STEP5_VERIFY_SHARED`, ≤16 rows; device gate pending |
| 40. Mapped host embeddings | ? | ? | ? | ? |
| 41. Optional sampler probability output | ? | ? | ? | ? |
| 42. Parallel routing | ? | ? | ? | ? |
| 43. Small-row FP8 prompt tile | no (Metal; the 27B on CUDA is q3.5's path) | no | no | no |
| 44. Wide Metal prompt passes | ? | ? | ? | ? |

| Optimization | gdsa | kimi | qwen3 | snloop |
| --- | --- | --- | --- | --- |
| 1. Prompt tail | no (Metal) | no (Metal) | no (HIP only) | done M¹ |
| 2. Paged KV | yes | yes | no (prompt) | done M[#2283] |
| 3. Prompt store | yes | yes | no (prompt) | yes |
| 4. iGPU states | no (unified) | no (unified) | no (prompt) | no (unified) |
| 5. State walk | yes | yes | no (prompt) | yes |
| 6. KV ledger | yes | yes | no (prompt) | yes |
| 7. Host KV tier | yes | yes | no (prompt) | yes |
| 8. Disk cache | yes | yes | no (prompt) | done¹ |
| 9. FP8 KV | yes | yes | no (prompt) | yes |
| 10. FP4/FP8 decode | no (Metal) | no (Metal) | no (bf16) | no (Metal) |
| 11. Fused proj. | yes | yes | yes | done M[#3868] |
| 12. Add + norm | done¹ | done M¹ | yes | done M[#3868] |
| 13. MoE grouped | done¹ | done¹ | no (dense) | no (dense) |
| 14. CUDA graphs | no (Metal) | no (Metal) | no (prompt) | no (Metal) |
| 15. MTP | done¹ | no (DSpark) | no (prompt) | open M |
| 16. DFlash(2) | yes | yes | no (prompt) | yes |
| 17. DSpark | yes | yes | no (prompt) | yes |
| 18. Copy drafts | done M¹ | done [#2221] | no (prompt) | done¹ |
| 19. Shared drafts | yes | yes | no (prompt) | open M |
| 20. Solo chunks | yes | yes | no (prompt) | yes |
| 21. Read-ahead | no (Metal) | no (Metal) | yes | no (Metal) |
| 22. Direct load | yes | yes | yes | yes |
| 23. Page drop | done M[#1888] | yes | yes | done M[#1885] |
| 24. L2 prefetch | no (Metal) | no (Metal) | no (prompt) | no (Metal) |
| 25. TP ranks | yes | yes | no (small) | no (9B) |
| 26. Pipeline | yes | yes | no (small) | no (9B) |
| 27. Profiles | yes | yes | yes | yes |
| 28. Scale index | ? | ? | ? | ? |
| 29. DSpine | no (no drafter) | no (no drafter) | no (prompt) | no (no drafter) |
| 30. Small-kernel fusion | ? | ? | ? | ? |
| 31. Stream-tile prefetch | ? | ? | ? | ? |
| 32. Filled-item prompt grid | ? | ? | ? | ? |
| 33. Dependent launches | ? | ? | ? | ? |
| 34. Rows together | no (Metal) | no (Metal) | no (prompt) | ? |
| 35. FP8 KV prefill waits | ? | ? | ? | ? |
| 36. Qwen normalization and head | ? | ? | ? | ? |
| 37. Text metadata uploads | ? | ? | ? | ? |
| 38. Greedy readback | ? | ? | ? | ? |
| 39. Drafted rows share the walk | ? | ? | ? | ? |
| 40. Mapped host embeddings | ? | ? | ? | ? |
| 41. Optional sampler probability output | ? | ? | ? | ? |
| 42. Parallel routing | ? | ? | ? | ? |
| 43. Small-row FP8 prompt tile | no | no | no | no |
| 44. Wide Metal prompt passes | ? | ? | ? | ? |

q27 `qwen27` (M: Qwen3.8-27B and Qwen3.5-MoE), lfm2 `lfm2` (C: LFM2-VL, scores decisions and writes no text),
llama `llama` (M), step5 `step5` (M), gdsa `glm_dsa` (M), kimi `kimi_k3` (M, native serving on [#2221]),
qwen3 `qwen3` (H: embeddings and rerankers, prompt only), snloop `sensenova_loop` (M: SenseNova-Loop-9B via `qwen27`).

Not in the table: `h3` (MiniMax H3 denoising blocks), `drama3` (speech), `moss_image`, `qwen_image`, `radio`, and
the HIP OCR families `dots_mocr` and `glm_ocr`. They are not autoregressive text servers on the lane host, so few rows
apply.

Inkling 2 Mini also has no column. Ordered Metal forward piece commits are prepared with eight visits per piece;
`TF_INKLING2_COMMIT_VISITS=0` retains one commit. Encoder order is unchanged; device speed is still unmeasured.

The Qwen4 FP8 B70 prefill dispatch computes two Gated DeltaNet value tiles per workgroup. [#6433](https://github.com/ashhart/TensorFold/pull/6433)

## Rough gain

A rough size of each optimization's effect where it applies, before measuring a family: `low` under 3 %, `medium`
3–15 %, `big` over 15 %, or for memory, what lets a case fit at all. Measured numbers and their PRs are in the list
below; these are estimates for planning a port, not results.

| Optimization | Prefill | Decode | Memory | Where it shows |
| --- | --- | --- | --- | --- |
| 1. Prompt tail | low | none | none | a cold prompt, about 1/layers |
| 2. Paged KV | none | none | big | streams take pages as they grow |
| 3. Prompt store | big | none | medium | resumed turns skip their prefix; cold turns 3–6 % |
| 4. iGPU states | low | none | low | integrated GPUs only |
| 5. State walk | none | none | none | shared code; enables pool pages |
| 6. KV ledger | none | none | medium | more streams admitted in the same memory |
| 7. Host KV tier | medium | low (a cost) | big | resumes past the card's memory |
| 8. Disk cache | big | none | big | resumes across restarts and long sessions |
| 9. FP8 KV | low | medium | big | half the KV; decode gains at long context |
| 10. FP4/FP8 decode | low | low | none | 4–5 % of the FP4 prompt kernels |
| 11. Fused proj. | medium | medium | none | +3..+13 % measured |
| 12. Add + norm | low | low | none | one launch and one read fewer per layer |
| 13. MoE grouped | big | medium | none | MoE families only |
| 14. CUDA graphs | none | medium | none | launch time at one to few streams |
| 15. MTP | none | big | low | +30..+70 % one stream, acceptance-bound |
| 16. DFlash(2) | none | big | low | drafter weights; acceptance-bound |
| 17. DSpark | none | big | low | drafter ships with the release |
| 18. Copy drafts | none | medium | none | only where the reply repeats the context |
| 19. Shared drafts | none | big | none | +18..+38 % at 2–8 streams; none at one |
| 20. Solo chunks | medium | none | none | first token −5..−10 % |
| 21. Read-ahead | none | none | none | cold load about −50 % |
| 22. Direct load | none | none | low | cold load; no page-cache copy |
| 23. Page drop | none | none | medium | frees the checkpoint's page cache |
| 24. L2 prefetch | none | low | none | +1..+4 % on GLM TP=3; a cost on Qwen |
| 25. TP ranks | big | big | big | scale-out: models past one box |
| 26. Pipeline | none | none | big | fits models across nodes; adds hops |
| 27. Profiles | none | none | none | names the opt-in switches |
| 28. Scale index | none | low | 5 % of the weights once prompts read it too | one stream's decode before tensor units |
| 29. DSpine | none | medium | low | Qwen3.8-27B; agent 2–20 % faster, chat and code 10–19 % slower |
| 30. Small-kernel fusion | none | low | none | HIP Flash Next: 1.2–2.0 % of a round for the hyper-connection block, 2.4–4.0 % for all four groups |
| 31. Stream-tile prefetch | none | none | none | HIP Flash Next: the hyper-connection projections, no gain |
| 32. Filled-item prompt grid | low | none | none | HIP Flash Next: prompt tok/s at most 1.2 % better |
| 33. Dependent launches | none | medium | none | the next kernel starts as one ends; GLM decode +4..+7 % |
| 34. Rows together | none | low | none | Lightning on HIP: dense launches faster, two greedy streams slower |
| 35. FP8 KV prefill waits | none | none | none | CUDA qwen3_5: +0.240 % median paired gain (separate absolute medians 0.8675 → 0.8642 s TTFT) |
| 36. Qwen normalization and head | none | none | none | CUDA qwen3_5: −0.519 % median paired gain (separate absolute medians 0.8619 → 0.8659 s TTFT) |
| 37. Text metadata uploads | none | none | none | CUDA qwen3_5: −0.037 % median paired gain (separate absolute medians 15.2475 → 15.2418 tok/s) |
| 38. Greedy readback | none | none | none | CUDA dots.mocr: +1.200 % median paired gain (separate absolute medians 64.6319 → 65.4191 tok/s) |
| 39. Drafted rows share the walk | none | medium | none | HIP qwen3_5: decode at one stream with drafts at 131K-258K, score half +1.0–5.1 %, values' half +0.4–6.9 % more |
| 42. Parallel routing | none | low | none | Metal Flash Next TFQ3 (every Apple GPU runs it; measured on an M3 Ultra, published TFQ3 checkpoint): drafted decode +8.0 % against main, one row level, tokens equal |
| 43. Small-row FP8 prompt tile | medium (kernel-only) | none | none | RTX 5090 Mobile synthetic gate; served-model qualification pending |
| 44. Wide Metal prompt passes | big | none | none | Metal Qwen4 TFP6 (M5 Max): cold 2k-64k prompts 3.8-4.7x faster, tokens equal; opt-in, historical |

## The optimizations

1. **Prompt tail on the last layer.** A prompt chunk keeps one row's logits, so past the last layer's keys and values
   only the kept row's 128-row tile needs q, attention, o and the MLP ([#2165]). It saves about 1/layers of a cold
   prompt, less the k/v share. A family is blocked where something else reads every row of the last layer: MTP taps,
   drafter taps, hidden readouts, or a fused projection that makes k/v and q in one GEMM. Where only the prompt's last
   chunk has its logits read, the other chunks keep no tile and stop at their last state write.

   | Family | Last layer, layers | Main blocker | Gain | Effort |
   | --- | --- | --- | --- | --- |
   | qwen3_5 (27B) | full attention, 64 | MTP taps the last layer when drafting | −1.2..−1.6 % TTFT; unread chunks [#2941] | done [#2229] |
   | qwen3_5 (35B-A3B) | full attention, 40 | MTP taps the last layer when drafting | −1.3..−2.9 % TTFT (no drafter); unread chunks −0.5..−0.6 % (−28..−35 ms) cold 32K, −3 ms 8K [#2941] | done [#2229] |
   | gemma4 | global attention, 42–60 | drafter taps copy every row | ~1.5 % | easy |
   | dory | an MLP sublayer, 72 sublayers | none | ~1.3 % | easy |
   | spark25 | full attention, 36 | fused QKVG GEMM | ~2 % | medium |
   | kolibri1 | full attention, 50 | fused QKV; MoE plus shared expert | ~1.7 % | medium |
   | minimax_m3 | sparse attention plus indexer, 60 | `prep` fuses q with k/v; taps; TP gathers | ~1.5 % | medium |
   | nemotron | MoE block, 88 | MTP reads every row's hidden state | ~1.1 % | medium |
   | flashnext | attention plus indexer, 48 | MTP, hyper-connections, `.all` logits | ~2 % | hard |
   | deepseek_v41 | compressed attention, 40 | DSpark taps, mHC, emitted programs | ~2 % | hard |
   | glm | KDA linear layer, 45 | must write the recurrent state for every row | small | hard |
   | qwen4, lfm2 | | | n/a | |

   The qwen3_5 numbers are measured. The 35B-A3B unread-chunk path is a quiet-GB10 A/B: 32K −28.4 ms median per-round and −34.5 ms median adjacent (-0.5..-0.6 %), 8K −3..−4 ms, 2K level, tokens equal ([#2941], @jschmied). The others are estimates (`~`): about 1/layers, minus the k/v share.

2. **KV pages from the core pool.** Streams lease KV pages from one `kv_pool` as their rows grow, instead of each
   reserving a whole `--context` window, so more streams fit and a short request holds little ([#1156], [#781]'s
   follow-ups). Sliding layers keep their rings. Qwen's pages are opt-in (`TF_QWEN_KV_PAGES`, `_ALL`); [#2011] keeps
   them opt-in, makes `--parallel` a cap with pages set, and brings them to the window path's speed (2k to 32k prompts
   within +0.3..+0.7 %). Dory's are opt-in
   (`TENSORFOLD_DORY_KV_PAGES=1`), Flash Next's experimental. Metal's port is tracked in [#1293].

3. **Shared paged prompt store.** A kept prompt stays as the pool's own pages in one `prompt_radix` store, so a resume
   copies nothing and the cache and the streams draw on the same memory (`TF_QWEN_KV_SHARE`, and `TF_KV_SHARE` on
   the core adapter, [#1657], which GLM uses). On Qwen3.8-27B a cold first turn is 3–6 % faster with it on, and the
   second turn level ([#1357]). [#2211] moved GLM onto the shared store. It can't be combined with
   `--learn-conversations` today. Flash Next already resumes a prefix from the host store's whole-state copies; on the
   shared store a kept 32k state would stop duplicating about 0.9 GiB of attention rows (27 KiB a token).

   Qwen CUDA's host-copy path can instead opt into message-start cuts with `TF_QWEN_REQUEST_STARTS=1`
   (#2176). Later turns closer than 256 tokens now keep their own history cuts. On a GB10 with Qwen3.8-27B 4-bit and
   its DFlash2 drafter, turns 2 to 6 of a six-turn chat reused 1,450 to 1,635 prompt tokens and took 0.72 to 1.33 s
   against 1.78 to 2.10 s unset. Prompt passes are cut at replies, so one of the six replies differed from the unset
   path; resumed and fresh replies matched with it set. This mode remains incompatible with `TF_QWEN_KV_SHARE`.

   Qwen3.8-27B on Metal can opt into states at message starts with `TF_QWEN27_MESSAGE_STARTS=1` ([#4932], [#3617]). On an M5
   Ultra with Qwen3.8-27B MLX 4-bit, a 32,768-token history of four tool results whose last result was then edited
   reused 21,041 tokens and answered in 9.5 s against 24.5 s unset; replies matched a fresh cache-off pass, greedy and
   seeded, with and without DFlash2. The starts take only room the cache can already promise, except the rewind state
   at the last user message's start of a prompt among the last 16 with a rewind state: a full store evicts for it
   beside the endpoint, never another conversation's rewind state, so a repeating client's next question resumes
   there. Five assistant clients asking in turn in a 6 GiB cache reused 38.9% of prompt tokens, against 29.5% on
   main.

4. **Prompt states in device memory on integrated GPUs.** On a GB10 the device and host share memory, so a kept
   state can stay where it is instead of being copied through pinned host memory on every save ([#2043]). On Qwen
   CUDA this takes 1.6–2.1 % off 8k and 32k prompts ([#2113]). Metal is unified already.

5. **Core state walk for kept states.** About 25 snapshot files each had their own loop that splits a state's live
   parts at page ends and copies them. `core/state_walk.zig` holds that loop once, and a family keeps only its parts
   list and a one-copy hook ([#2215], GLM first on CUDA and Metal). It saves code, not time: every later layout change
   is made once.

6. **KV admission ledger.** A request reserves its prompt and reply, not a whole window a `--parallel` stream
   ([#1943]). [#1945] added the core ledger, and [#2127] counts every paged pool's promises in it, with no change in
   behaviour. A stream paid for at load (the engine's own sequence) is a standing lease in it, so the ledger admits the
   window plan's streams and not one fewer; no family on main reaches that yet. The unpaged families still convert one
   by one, as #1943 plans.

7. **KV pages in pinned host memory.** Pages that don't fit on the card live in pinned host memory, so a long
   conversation's next turn still resumes. GLM keeps its latent rows there with `TF_GLM_KV_HOST` ([#1795]) and its kept
   states with `TF_GLM_HOST_CACHE` ([#1736]). [#1501] adds a host tier to the core pool itself.

8. **Prompt cache on disk.** `--learn-conversations` and `--spill-gib` keep prompt states on disk under a probed
   identity, so a conversation resumes after a restart or after its RAM slot was evicted. `--checkpoint-slots` bounds
   what stays in RAM beside it.

9. **FP8 KV cache.** `--kv-cache fp8` stores keys and values as e4m3 with a scale a row, which halves KV memory for
   longer windows or more streams ([#886] on Qwen). GLM has an opt-in FP8 latent cache; it changes tokens against
   the BF16 cache, so it is not qualified. A diagnostic receipt on FP4-Local at TP=2 measures 6,960 cache bytes a
   token on each rank against 13,056 (−47%, beside 231 MiB fixed a stream either way), the mean NLL within 0.06%
   teacher-forced and cold prompts 3 to 5% slower
   (archived [receipt](receipts/README.md) `glm-kv-fp8-3a56d4eb`). DeepSeek-V4.1's compressed attention is FP8 by
   design.

10. **Native FP4/FP8 pair decode.** nvcc 13.2 (PTX ISA 9.2) decodes an FP4 or FP8 pair to a bf16 pair in one
    instruction on `sm_120a`/`sm_121a`, where TF decodes in software today (`fp4pair`, `fp8pair` in `fp_pairs.cuh`,
    [#1555]). On the 27B's prompt16 FP4 projections it took 4–5 % off the kernel time with bit-equal output ([#1448]).
    The FP8 block experts gained nothing, as decode there is bandwidth-bound, so FP8-only families are `failed`. [#2238]
    lands it behind `-Dnative-fp-decode`, off by default; the release toolchain stays on nvcc 13.0 until its own PR.

11. **Projections that share an input, in one launch.** Projections that read the same input (q/k/v/gate, gate/up)
    run as one grouped launch or one fused GEMM, byte-equal to separate launches. [#1783] does this for affine-4
    decode and verify on GB10; [#1439] runs up to four BF16 prompt projections in one grid on Qwen3.8.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | nemotron | +5.9 % (2 streams), +13.3 % (8 streams) | [#1783] |
    | qwen3_5 (27B, DFlash2) | +3.5..+5.0 % decode | [#1783] |
    | qwen3_5 (Qwen3.8, BF16) | +9.5 % prefill one stream, +8.2 % at 8 | [#1439]; large-prompt a/b pair prepared, device gate pending (#2911) |
    | gemma4 (31B), spark25 | level | [#1783] |

12. **Residual add plus norm in one launch.** The residual add and the next RMS norm run as one kernel, which saves a
    read and a write of the hidden rows a layer. Nemotron's is on the shared norm kernel ([#796]); HIP Qwen3.5's
    prompt does it after the mixer ([#2099]).

13. **MoE grouped plans and expert kernels.** One expert plan sorts a step's rows by expert, and one grouped call runs
    every expert's rows ([#558], [#605], NVFP4 in [#629], EXL3 in [#741]). A family adds only its router and its weight
    format. Wide router calls run on the shared register tiles in `zig/kernels/cuda/common/router_tiles.cuh`, the
    same fma chain a logit: Nemotron's past 32 rows, and qwen3_5's from 257 rows since [#2499].
    Flash Next on Metal before tensor units groups a decode window's 4-bit experts from five rows up, each
    (row, expert) pair keeping the per-row kernels' sums ([#2784], plan in [#2764]); its shared rounds do not yet.

    Qwen4 CUDA shares Inkling 2's EXL3 group launcher for the shared expert's gate and up projections.
    At 1–16 rows, compatible 4-, 5- and 6-bit pairs use two launches instead of four. Other widths and
    tracing keep the separate projections. By default (`TF_QWEN4_CUDA_EXL3_OVERLAP=1`, `0` opts out), eligible pairs can
    run alongside routed experts on a second CUDA stream. The mix waits for both streams, with
    the same per-expert kernels and accumulation order.

    The paired-expert prompt path adds an opt-in GLM CUDA experiment: two paired prompt chunks share one grouped route and 128-pair
    block-16 NVFP4 items, with separate per-chunk activations and slot rows (`TF_GLM_PAIR_EXPERTS=1`). Each pair
    keeps its own K loop and epilogue; shared prefixes and slot combines retain the original piece and slot order.
    Default-off allocations and the existing 64-pair kernels are unchanged. Device timing and token hashes are not
    yet run, so no speedup is claimed; EXL3 and block-32/CSF0 keep the original two-pass path.

14. **CUDA graphs for decode and verify.** Each decode or verify shape is captured once and replayed, which removes the
    host's launch cost from every step. `TENSORFOLD_GEMMA4_GRAPHS=0` (and the same switch for Kolibri, Spark
    and Dory) keeps those eager. GLM's capture landed in [#2279] (opt-in, for [#1490]).

15. **MTP drafts.** The checkpoint's own MTP head drafts tokens that the target verifies in one pass, with the same
    replies as serial decode. `--mtp-drafts` and `--mtp-confidence` size the drafts on Nemotron and GLM.

    GLM CUDA's 32-row prices, three-draft shared MTP cap and wider copy windows landed in [#2257].
    The TP=2 receipt on two GB10s compares main 52427c023e with an earlier revision of the proposed branch: one-stream code 55.4 to 73.7 tok/s
    (+33.1%), two-stream chat +3.2%, one-stream chat +1.0%, two-stream code +1.3%, prefill within 0.3% and
    replies 52/0/0 equal/unequal/unverified. The receipt does not identify the drafter mode, so it qualifies
    neither drafter separately. TP=1, TP=4, sampled runs, copies on and the shared MTP cap on another chip
    remain open device cells. The shared step-price correction needs no separate device cell: GLM's shared draft
    allocator uses the measured overhead including its head time, so changing the modeled step only redistributes
    that same total between fixed and head components. Its row learning, granted-depth and shared-depth limits are
    off. The preserved shared step values are still checked on the host; the other proposed behavior retains its gates.

    Dense Qwen CUDA MTP is tracked in [#2485]. The local candidate `ab19ad377` against main `a0e2665a4` was
    measured with the Qwen3.8-27B NVFP4 checkpoint on an RTX 5090 Laptop (SM120). At one stream, 128-token decode
    was 68.5–78.4 tok/s with MTP3 versus 34.2 tok/s without drafts; at two streams, aggregate decode was
    122.6–151.9 versus 58.9–60.3 tok/s. Across greedy and seeded temperature-1 sampling, 120/120 cross-run token
    hashes matched; resumed and fresh replies also matched in all four MTP-on/off and greedy/sampled cells, with
    4,096 cached tokens observed on each resumed request. Cold first-token latency with cache off was slower with
    MTP3: at 2,048 prompt tokens, 1.279 s versus a 1.213 s main A/B/A mean (+5.5%); at 8,000 tokens, 5.036 s
    versus 4.864 s (+3.5%). The branch's target-only path matched main within noise. This misses the current
    no-slower prompt gate for `--drafter`, so the change is not release-qualified until that regression is
    addressed or the gate is explicitly revised. At parallel 2 and context 1,024, process GPU peak was 21,498
    MiB with MTP versus 21,088 MiB target-only (+410 MiB); at context 8,192 it was 21,396 versus 21,168 MiB
    (+228 MiB). Only this checkpoint and SM120 were measured; other dense families and devices remain unqualified.

    Follow-up on 12 Nov 2026 after adding KV-only prompt absorption (same Qwen3.8-27B NVFP4 checkpoint and RTX 5090 Laptop, SM120): baseline worktree `3885dceb2bb60fe02e609066b75ec752baf51e38`, candidate `4f2436fc016adbc4ca79adab5fbcd0886a6149be`. Five fresh-server, cache-off greedy samples gave main/candidate-MTP median first-output latency of 1.2214/1.2498 s at 2,048 tokens (+2.33%) and 4.9839/5.0677 s at 8,192 (+1.68%); all token hashes matched. Candidate without drafts was +0.62% at 2K and −0.12% at 8K. MTP remains outside the strict no-slower prompt gate at both required lengths. The isolated K/V ring check was byte-identical for 1 and 128 rows; KV-only CUDA time was 0.081/0.770 ms versus 0.336/3.003 ms for full proposal. These checks do not qualify away the cold-prefill regression.

    Those 12 Nov measurements predate the 13 Nov rebase onto main (`223da7659b2f1ec7a6fe666cb064d839382d6fce`); rerun the cold-prompt gate on the rebased candidate before treating them as current qualification evidence.

    Flash Next CUDA has a `TF_FLASHNEXT_PREFILL_MTP_LEAN` cache-only prompt-head path. It retains the KV and indexer
    caches, skips proposal attention, experts, last-row outputs, scores and graph capture, and bounds pieces by 3,072
    rows and one quarter of the admitted scratch capacity. #5332 uses that bound to keep the native `fc_h` lane's two
    four-stream `part` slices in the existing allocation while retaining pieces wider than 256 when capacity permits.
    The default is off on both shapes, so the full-head `cap / 2`, 256-row plan is unchanged; `1` selects the cache-only
    quarter-capacity pieces on either shape. A Qwen4-35B-A3B default (#7534, carrying #7382) waits for device
    byte-equality, memory and timing qualification. Host checks cover cache bytes, poisoned outputs, scratch plans at
    one- and five-stream capacities and each shape's default and overrides.

16. **DFlash and DFlash2 drafters.** An external block drafter reads the target's hidden taps and drafts a block (or a
    tree) a step. It needs a trained drafter for each target; see [training a drafter](recipes/training-a-drafter.md).
    Qwen27 Metal retains its target-verified long-copy tail for an eligible lone greedy request at the M5
    16-row default; sampled and shared requests keep the lane core ([#3013](https://github.com/ashhart/TensorFold/issues/3013)).
    Qwen3.5 CUDA mixed-width batches project narrow and wide contexts through their own DFlash2/DSpine head paths
    ([#3460](https://github.com/ashhart/TensorFold/issues/3460)); hardware timing and token-identity receipts are pending.

    XPU Qwen27 can distribute vocabulary projection columns over TP2/TP4 and gather the original logits before
    unchanged proposal selection (#6386). Host checks cover layout and queue lifetime. B70 byte and scaling receipts
    are pending; this does not establish Qwen4 causal DFlash2 support.

17. **DSpark drafters.** A drafter that ships with the release (DeepSeek-V4.1's `mtp.i` blocks, MiniMax-M3.1's, Kimi
    K3's) drafts from the target's taps with a confidence schedule. Applies wherever a DSpark drafter exists for the
    target.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | deepseek_v41 (M), timed cost table | opt-in; M5 Ultra code +1..+6 %, 3 chat cells −2..−4 %; M3 Ultra 5 cells +1..+4 %, 3 −1..−2 % | [#2952] |

18. **Copy drafts.** Where a reply repeats earlier text, the lane host drafts the continuation from the context
    (`copy_index.zig`) and the target verifies it. It needs no drafter weights; [#2022] brought verified root and
    context copies to five CUDA lane hosts at once (opt-in). GLM's issue is [#1910].

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | nemotron | level from 2K to 64K (−1.4..+1.0 %) on prompts without repeats | [#1974] |

19. **Shared draft rounds.** Several streams' drafts run in one batched pass, and a shared round prices drafts first
    and skips proposals it won't verify ([#1779]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (Qwen3.6 MTP) | +18 % (2 streams), +32 % (4), +38 % (8) aggregate | [#1562] |
    | nemotron | −3.6..−7.5 % time at 2–8 streams | [#768] |

20. **Prompt chunk size and interleaving.** A prompt pass takes a wider chunk while no other stream decodes, and the
    normal chunk once one does, so a cold prompt is faster without longer decode waits ([#1554] option C).
    `--decode-share` ([#1327]) sizes a filling prompt's chunks beside live replies on every lane family.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext (C) | first token −5..−10 % at 2k–32k, decode waits unchanged | [#1733] |
    | glm (C) | cold first token −6..−7 % at TP=2, −7..−8 % at TP=3 | [#1823] |
    | flashnext (M) | 1,024-token reply beside a 64K prompt 48 → 8 s, prompt's first token 90 → 54 s | [#2167] |
    | flashnext (C), one GPU | prompts 15–23 % faster at `--parallel 1`, up to 8,192 rows a pass | [#2246] |
    | glm (C), TP=2 | prompts about 2 % sooner at 8K–128K, two chunks a step, replies unchanged | [#1423] |
    | gemma4 (C) | first token 31B −4..−5 %, E4B −9..−10 %, opt-in with `TF_GEMMA4_CHUNK_SOLO` | [#2391] |
    | deepseek_v41 (M) | a reply's longest pause beside a 131K prompt 203 → 7 s, prompt's first token level (M3 Ultra, opt-in) | [#2950] |

    `TF_GLM_CHUNK_SOLO=4096` is slower with GLM's NVFP4 checkpoint on two GB10s ([#2288]).

21. **Load read-ahead.** Reader threads read a layer's checkpoint into the page cache while the loader packs the
    previous one (`TF_LOAD_PREFETCH`, 16 readers, on by default where it landed). [#2033] ports it to six more
    loaders, opt-in. The readers start only on Linux, so a family on Metal alone is `no`; Metal's shared loader
    reads large tensors on eight threads of its own.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | glm | cold load −52.6 % (TP=2), −53.9 % (TP=3) | [#1616] |
    | qwen3_5 (27B NVFP4) | cold load 25 / 22 → 15 s | [#1928] |
    | gemma4 (31B) | cold load 18 → 11 s | [#1928] |

22. **Direct load past the page cache.** Weights are read with direct I/O into the loader's buffers, so a cold load
    reads at the disk's speed and leaves no page cache behind ([#1873]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext | cold load 74 → 48 s | [#1901] |
    | flashnext | 50 → 43.5 s, next chunk gathered while one packs | [#1960] |
    | spark25 (4B 8-bit) | cold load 5.0 → 2.5 s | [#2449] |
    | dory (NVFP4) | cold load 4.8 → 3.8 s | [#2449] |

23. **Page-cache drop after load.** Every CUDA loader drops its checkpoint's pages once the weights are up, so the
    memory goes back to KV and the prompt cache on unified-memory boxes ([#1884]). TP loaders wait for every rank
    ([#1887]). Metal's loaders drop theirs from the file cache ([#1885], [#1888]).

24. **L2 prefetch.** A side stream reads a decode window's next weights into L2 ahead of the kernels that use them.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (27B), nemotron | −3.5 % (a cost) with exact tokens, closed | [#2014] |
    | glm | decode +3.0..+4.1 % at TP=3, +0.8..+1.9 % at TP=2 | [#2162] |
    | flashnext, gemma4 | null: +0.45 % and +0.15 % at one stream, inside the runs' spread, same replies; not proposed | measured on a GB10, no PR |

    Qwen3.8-27B's decode attention on XPU takes its L2 reuse from launch order instead, with no prefetch: [#2595] is a
    grid-only change. `attn_decode` runs on a (rows, heads, slices) grid, so a key slice's tree rows run back to back;
    each work group's arithmetic and the bits are unchanged ([#2543] keeps wider slices for later, as an opt-in). On
    an Arc Pro B70 at one stream, drafted, with a bf16 cache: +6 % at 8K prompt tokens, +23 % at 32K, +33 % at 131K;
    `"draft": false` is unchanged. With `XPU_KV_INT8=1` it is 2–4 % slower below about 12K tokens and faster past it.
    Not run: sampled decoding, resumed prompts, `QPARTS != 1` builds and any GPU but BMG-G31.

25. **Tensor parallel ranks.** A model splits over two or more GPUs or hosts, so a model that doesn't fit one box
    runs, and decode reads each rank's share of the weights. Mixed Metal and CUDA ranks are tracked in [#1236].

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext (C), TP=2 | prompt passes reduce-scatter the experts' slots by rows: rank 0 sends 5.81 → 3.43 MiB a prompt token, cold prefill +26.5..+26.8 % on two GB10s, +30.9..+33.9 % on two RTX PRO 6000s, same replies | [#2977] |
    | flashnext (C), TP=2 | control-link waits poll 50 µs for 50 ms before they block: drafted decode +1.4..+1.5 % at one stream, +3.7..+4.7 % at four on two GB10s, same replies | [#2971] |

26. **Pipeline stages.** Layer ranges on different nodes, one hidden row a token over Ethernet, so a GB10 and a Mac
    can serve one model ([#2005]). The stage link and its protocol are [#2012] and [#2060]; the 27B as a stage is
    [#2115], logits byte-equal to the whole model at two and three stages.

27. **`--profile` switches.** One registry names each opt-in switch with its backend, families, class and evidence,
    and the startup line prints what differs from the defaults ([#1660], [#1944]). Only `stable` is served;
    `fast-exact` is refused by name until switches qualify for it, and `fast` is not planned: it changes output tokens.
28. **Scale index.** An affine checkpoint stores a bf16 scale and bias beside every group's codes, a fifth of the
    bytes at 4 bits in groups of 32, and a tensor holds few distinct pairs. A 16-bit index a group into the tensor's
    table of pairs gives a kernel the same two values from fewer bytes. Flash Next's 4-bit expert kernels read it on
    Macs before tensor units ([#2760], plan in [#2751]); its prompt gathers and grouped expert kernels read it too,
    the routed experts' stored arrays are released and it is the default, `TF_FLASHNEXT_SCALE_INDEX=0` turning it
    off ([#2805]). On CUDA, Flash Next's affine-4/group-32 expert kernels (`experts_rows`, `flashnext_fexp`,
    `experts_pack`) pack routed and shared experts with one shared 16-bit pair table per projection (hoisted to
    `core/scale_pairs.zig`, on by default, `TF_FLASHNEXT_SCALE_INDEX=0` or `--slide` turning it off): on a GB10 with
    `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP`, resident model memory drops 76.61 → 69.42 GiB (−7.19 GiB), load time
    drops 162.7 → 108.7 s, drafted 1-stream greedy decode gains +2.8..+3.1% (4-stream +2.2..+3.2%) with bit-identical
    tokens, and cold 2k TTFT is +1.5..+1.7%. The dense rows still read the stored arrays. `?` cells: the same count
    has not been run on those checkpoints.

29. **DSpine drafter.** Tencent's DSpine-b16 for Qwen3.8-27B, opt-in by `--drafter` with its folder, never the
    default. It reuses DFlash2's taps and tap ring and adds a code bridge and an exact-sender table.
    `core/dspine.zig` and the tree walker in `core/lanes/draft_tree.zig` are on main through the CUDA binding
    ([#2633]) and the Metal binding landed in [#2634] (opt-in). On a GB10, against DFlash2: agent prompts decode 2–20 %
    faster, chat and code 10–19 % slower. It needs the checkpoint's own DSpine drafter, so other families have none.

30. **Small-kernel fusion.** Launches under 20 µs, fused into one launch where they sit next to each other, to save the
    gap between dispatches (2.0 µs median) and the per-launch floor (the cheapest kernels run 1.3 µs). Bounded under the
    bar on Flash Next HIP, so the row is `failed` ([#1603]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext (H) | hyper-connection block 1.2–2.0 % of a round, all four groups together 2.4–4.0 %; estimates from measured gaps and launch counts, not built | [#1603], main `6c5cef894`, gfx1151 |

31. **Prefetched and double-buffered stream tiles.** A separate stream-tile family for the hyper-connection
    projections that prefetches or double-buffers the weight loads, bit-equal to the plain kernel at 1–8 rows. On
    Flash Next HIP it gained nothing, so the row is `failed` ([#1603]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext (H) | code 46.01–46.30 tok/s and chat 39.87–40.10 tok/s against main, every token hash equal | [#1603], one Strix Halo iGPU (gfx1151) |

32. **Routed-expert prompt grid sized by filled items.** The prompt launch's grid follows the items actually filled
    and not the decode tile's capacity, where about 91 % of the blocks exit empty at 4,096 rows. On Flash Next HIP the
    empty blocks cost almost nothing, so the row is `failed` ([#1603]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | flashnext (H) | first-token ratios 0.99–1.01, prompt tok/s at most 1.2 % better, decode and concurrency level | [#1603], one Strix Halo iGPU (gfx1151) |

33. **Dependent launches.** On sm_90 and newer a kernel can launch while the one before it ends, then wait
    (`griddepcontrol.wait`) only where it reads that kernel's output; a linear can stream its fixed weights in before
    the wait. GLM ([#3652]) opens every kernel with the wait and its qmmf decode tiles load weights first: decode
    +6.8 % plain and +4.0 % drafted at TP=2 on GB10, the same tokens. An input a predecessor writes must not be
    `const __restrict__`, or ptxas may place its non-coherent load above the wait; `zig build check-pdl-loads`
    checks the SASS.
34. **Rows together on HIP's stream tile.** In a dense 4-bit product of 3 or 4 rows, every row's dot chains advance
    one code pair at a time on gfx1151, so the rows' chains hide each other's latency; each output keeps its order of
    operations, so the bits are unchanged. The launches are faster, but cheaper 3- and 4-row windows make the draft
    policy draft shallower, and two greedy streams lose more than one stream gains.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | nemotron (H), Lightning 4-bit | dense launches 3..16 % faster; one stream's decode +3.4..+5.9 %, two greedy streams −3.2 % and −2.3 % (2.98 against 3.08 tokens a chunk), same tokens; not proposed | measured on a Strix Halo, [#3305] |
    | flashnext (H), Flash Next oQ4e | picks nothing: its dense weights are 5, 6 and 8 bits | measured on a Strix Halo, no PR |

35. **FP8 KV prefill waits.** Experiment: FP8 KV prefill waits; Nsight showed the FP8 path executed. On one GB10
    (SM121) it fell under the 3 % bar, so the row is `failed` ([#3741]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (27B) | +0.240 % median paired gain (separate absolute medians 0.8675 → 0.8642 s TTFT) at one greedy stream; tokens equal on all 196 paired requests | [#3741], one GB10 (SM121); no SM120 round met the clock criteria, so that timing is inconclusive |

36. **Qwen normalization and head.** Experiment: Qwen normalization and head; Nsight showed standalone group-sum
    launches removed in the normalization trace. On one GB10 (SM121) it fell under the 3 % bar, so the row is `failed`
    ([#3741]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (27B) | −0.519 % median paired gain (separate absolute medians 0.8619 → 0.8659 s TTFT) at one greedy stream; tokens equal on all 196 paired requests | [#3741], one GB10 (SM121); no SM120 round met the clock criteria, so that timing is inconclusive |

37. **Text metadata uploads.** Experiment: Qwen text metadata and snapshots; Nsight showed a typical Qwen
    text-metadata upload shrink from 183,328 to 70,192 bytes. On one GB10 (SM121) it fell under the 3 % bar, so the
    row is `failed` ([#3741]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (27B) | −0.037 % median paired gain (separate absolute medians 15.2475 → 15.2418 tok/s) at one greedy stream; tokens equal on all 196 paired requests | [#3741], one GB10 (SM121); no SM120 round met the clock criteria, so that timing is inconclusive |

38. **Greedy readback.** Experiment: dots.mocr greedy readback; Nsight showed 48 four-byte device-to-host copies
    eliminated in the dots trace. On one GB10 (SM121) the one-stream gain did not carry to four streams, so the change
    is `failed` ([#3741]). `dots_mocr` is an OCR family named under "Not in the table" above and has no column of its
    own, so this entry is the only place it is recorded.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | dots_mocr | +1.200 % median paired gain (separate absolute medians 64.6319 → 65.4191 tok/s) at one greedy stream, but −0.68 % paired at four greedy streams (absolute 52.61 → 52.26 tok/s a stream); tokens equal on all 196 paired requests | [#3741], one GB10 (SM121); no SM120 round met the clock criteria, so that timing is inconclusive |

39. **Drafted rows share the walk.** A decode round's drafted rows of one stream sit at consecutive positions and
    read the same keys and values. On HIP at d = 256 over spans of 16,384 keys or more, a multi-row round scores a
    slot's rows in chunks of two from one read of the keys ([#4673]) and weighs them in chunks of four from one read of
    the values ([#3811]'s second half), each row keeping its sums and their order, so the bits are unchanged. One-row
    rounds keep their kernels, and a second launch keeps one-row slots at the one-row kernels' occupancy. The depth rule
    weighs timed rounds, so faster multi-row rounds can change how deep a stream drafts.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen3_5 (35B-A3B) | score half +0.96 % to +3.27 % decode at one stream with drafts at 131,072 and 258,048 kept tokens; the values' half +3.86 % to +6.94 % on top of it; `"draft": false` and four streams without drafts level; tokens equal | [#4673] and [#3811], gfx1151 |
    | qwen3_5 (27B) | score half +2.59 % to +5.11 %; the values' half +0.43 % to +4.91 % on top of it; the same checks | [#4673] and [#3811], gfx1151 |

40. **Inkling 2 visit projections and decode controller gates.** Candidate: main already fuses matvec projections.
    #5656 retains that path and fuses only matrix-route calls through 32 rows (M3: 16-32; M5: 8-32).
    Its z-gridded gate joins three independent decode role gates, with each role's original reduction body.
    At one row, main's 48 projection dispatches plus 72 role gates become 48 plus 24: 48 launches saved per decode.
    Higher-row projection gaps save five launches per visit; above 32 rows and the disabled control keep main.
    Default off (`TF_INKLING2_FEWER_LAUNCHES=1` opts in): the fused route runs the matvec body where main ran
    simdgroup-matrix projections, so byte equality with main is a device question.
    Device byte equality, token/state equality and timing remain unrun on the rebased head.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | inkling2 | unmeasured; no speed or token-equality claim | M5 Ultra and M3 device timing pending |
42. **Parallel routing.** Flash Next TFQ3 on Metal (M1-M5: the decode dispatch has no tensor-unit branch) routed a
    decode window of 2 to 16 rows in one 32-thread group, one row after another, and one lane then built the
    deduplicated expert lists alone. Each row now routes in the rotation kernel's spare group, in parallel, and one
    thread a slot builds the same lists (`fn_pw_dedup_par`). Picks, weights and lists are the same bytes, so tokens do
    not change; one-row decode keeps its path ([#5471]).

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | fnext (TFQ3) | against main 2d15aae, published TFQ3 checkpoint: drafted decode -1.88 ms a round (-6.8 %), +8.0 % tok/s, A-B-B-A, faster in both pairs; one row (`--no-drafts`) level; tokens equal | [#5471], M3 Ultra |
    and 17≤M≤128 use a 16×128 tile instead of 128×128. The grid grows from 8 CTAs to 16, 32, or 64 CTAs for
    M=17, 32, 64, or 128. Synthetic kernel medians fell from 154.05, 159.02, 153.81, and 152.94 μs to 38.12,
    38.67, 38.29, and 38.63 μs respectively (3.96–4.11×); outputs matched byte for byte. The largest tested grid
    uses 64 of 82 SMs, so this improves but does not saturate the device. Model-level TTFT/token results and other
    SM counts remain unqualified. Dispatch checks both SM120 and 82 physical SMs; TF_QMMF_PROMPT16_SMALLM=0 opts
    out. [#4951]
41. **Small-row FP8 prompt tile.** The shared CUDA prompt launcher can select a 16×128 tile for per-tensor FP8
    weights only when K=5120, N=1024, 17≤M≤128, compute capability is SM120, the runtime reports 82 physical SMs,
    and `TF_QMMF_PROMPT16_SMALLM=1` is set (off by default). Only the RTX 5090 Mobile synthetic kernel path is
    qualified so far; this does not qualify any served model family, another SM120 device, or SM121/GB10. Exact-byte
    checks cover dispatch boundaries and poisoned output guards. The synthetic benchmark reports hot-cache and
    rotating-weight timings; no model checkpoint or end-to-end TTFT/token results are qualified. [#4951]
44. **Wide Metal prompt passes.** Qwen4 TFP6 packs read prompts 16 tokens a pass, and the weight-only projections of
    9-128 rows fell back to a kernel that gave each output one thread. `TF_QWEN4_WIDE_PROMPT=1` reads 128 tokens a pass,
    GDN keeping only its last state; `TF_WO_SPLIT=1` runs 9-128 rows in 8-row split slices, 64x32 tiles, or tiles whose
    groups split across threadgroups, all summed in production's order. Both are opt-in.

    | Family | Gain (measured) | Where |
    | --- | --- | --- |
    | qwen4 (TFP6 Ultra) | against main 98efb52, not yet re-measured on this head: cold TTFT 16.6 → 3.5 s at 2k, 69.3 → 17.7 s at 8k, 282.7 → 73.4 s at 32k, 568.3 → 148.4 s at 64k; tokens equal | M5 Max |

[#458]: https://github.com/ashhart/TensorFold/pull/458
[#468]: https://github.com/ashhart/TensorFold/pull/468
[#519]: https://github.com/ashhart/TensorFold/pull/519
[#558]: https://github.com/ashhart/TensorFold/pull/558
[#578]: https://github.com/ashhart/TensorFold/pull/578
[#600]: https://github.com/ashhart/TensorFold/pull/600
[#605]: https://github.com/ashhart/TensorFold/pull/605
[#615]: https://github.com/ashhart/TensorFold/pull/615
[#629]: https://github.com/ashhart/TensorFold/pull/629
[#655]: https://github.com/ashhart/TensorFold/pull/655
[#741]: https://github.com/ashhart/TensorFold/pull/741
[#768]: https://github.com/ashhart/TensorFold/pull/768
[#781]: https://github.com/ashhart/TensorFold/issues/781
[#796]: https://github.com/ashhart/TensorFold/pull/796
[#817]: https://github.com/ashhart/TensorFold/pull/817
[#822]: https://github.com/ashhart/TensorFold/pull/822
[#850]: https://github.com/ashhart/TensorFold/issues/850
[#855]: https://github.com/ashhart/TensorFold/pull/855
[#864]: https://github.com/ashhart/TensorFold/pull/864
[#879]: https://github.com/ashhart/TensorFold/pull/879
[#886]: https://github.com/ashhart/TensorFold/pull/886
[#935]: https://github.com/ashhart/TensorFold/pull/935
[#979]: https://github.com/ashhart/TensorFold/pull/979
[#997]: https://github.com/ashhart/TensorFold/pull/997
[#1125]: https://github.com/ashhart/TensorFold/pull/1125
[#1156]: https://github.com/ashhart/TensorFold/issues/1156
[#1163]: https://github.com/ashhart/TensorFold/pull/1163
[#1169]: https://github.com/ashhart/TensorFold/pull/1169
[#1174]: https://github.com/ashhart/TensorFold/pull/1174
[#1236]: https://github.com/ashhart/TensorFold/issues/1236
[#1256]: https://github.com/ashhart/TensorFold/pull/1256
[#1284]: https://github.com/ashhart/TensorFold/pull/1284
[#1293]: https://github.com/ashhart/TensorFold/issues/1293
[#1294]: https://github.com/ashhart/TensorFold/pull/1294
[#1327]: https://github.com/ashhart/TensorFold/pull/1327
[#1351]: https://github.com/ashhart/TensorFold/pull/1351
[#1357]: https://github.com/ashhart/TensorFold/pull/1357
[#1358]: https://github.com/ashhart/TensorFold/pull/1358
[#1359]: https://github.com/ashhart/TensorFold/pull/1359
[#1385]: https://github.com/ashhart/TensorFold/pull/1385
[#1388]: https://github.com/ashhart/TensorFold/pull/1388
[#1411]: https://github.com/ashhart/TensorFold/pull/1411
[#1413]: https://github.com/ashhart/TensorFold/pull/1413
[#3135]: https://github.com/ashhart/TensorFold/pull/3135
[#1423]: https://github.com/ashhart/TensorFold/pull/1423
[#1426]: https://github.com/ashhart/TensorFold/pull/1426
[#1434]: https://github.com/ashhart/TensorFold/pull/1434
[#1439]: https://github.com/ashhart/TensorFold/pull/1439
[#1448]: https://github.com/ashhart/TensorFold/issues/1448
[#1465]: https://github.com/ashhart/TensorFold/pull/1465
[#1477]: https://github.com/ashhart/TensorFold/pull/1477
[#1490]: https://github.com/ashhart/TensorFold/issues/1490
[#1501]: https://github.com/ashhart/TensorFold/pull/1501
[#1503]: https://github.com/ashhart/TensorFold/pull/1503
[#1508]: https://github.com/ashhart/TensorFold/pull/1508
[#1537]: https://github.com/ashhart/TensorFold/pull/1537
[#1554]: https://github.com/ashhart/TensorFold/issues/1554
[#1555]: https://github.com/ashhart/TensorFold/pull/1555
[#1562]: https://github.com/ashhart/TensorFold/pull/1562
[#1585]: https://github.com/ashhart/TensorFold/pull/1585
[#1616]: https://github.com/ashhart/TensorFold/pull/1616
[#1619]: https://github.com/ashhart/TensorFold/pull/1619
[#1620]: https://github.com/ashhart/TensorFold/pull/1620
[#1653]: https://github.com/ashhart/TensorFold/pull/1653
[#1657]: https://github.com/ashhart/TensorFold/issues/1657
[#1660]: https://github.com/ashhart/TensorFold/issues/1660
[#1696]: https://github.com/ashhart/TensorFold/pull/1696
[#1707]: https://github.com/ashhart/TensorFold/pull/1707
[#1714]: https://github.com/ashhart/TensorFold/pull/1714
[#1732]: https://github.com/ashhart/TensorFold/pull/1732
[#1733]: https://github.com/ashhart/TensorFold/pull/1733
[#1736]: https://github.com/ashhart/TensorFold/pull/1736
[#1750]: https://github.com/ashhart/TensorFold/pull/1750
[#1751]: https://github.com/ashhart/TensorFold/pull/1751
[#1755]: https://github.com/ashhart/TensorFold/pull/1755
[#1756]: https://github.com/ashhart/TensorFold/pull/1756
[#1762]: https://github.com/ashhart/TensorFold/issues/1762
[#1771]: https://github.com/ashhart/TensorFold/pull/1771
[#1779]: https://github.com/ashhart/TensorFold/pull/1779
[#1783]: https://github.com/ashhart/TensorFold/pull/1783
[#1786]: https://github.com/ashhart/TensorFold/pull/1786
[#1795]: https://github.com/ashhart/TensorFold/pull/1795
[#1823]: https://github.com/ashhart/TensorFold/pull/1823
[#1836]: https://github.com/ashhart/TensorFold/pull/1836
[#1850]: https://github.com/ashhart/TensorFold/pull/1850
[#1873]: https://github.com/ashhart/TensorFold/issues/1873
[#1880]: https://github.com/ashhart/TensorFold/pull/1880
[#1883]: https://github.com/ashhart/TensorFold/pull/1883
[#1884]: https://github.com/ashhart/TensorFold/pull/1884
[#1885]: https://github.com/ashhart/TensorFold/pull/1885
[#1887]: https://github.com/ashhart/TensorFold/pull/1887
[#1888]: https://github.com/ashhart/TensorFold/pull/1888
[#1901]: https://github.com/ashhart/TensorFold/pull/1901
[#1910]: https://github.com/ashhart/TensorFold/issues/1910
[#1924]: https://github.com/ashhart/TensorFold/pull/1924
[#1925]: https://github.com/ashhart/TensorFold/pull/1925
[#1928]: https://github.com/ashhart/TensorFold/pull/1928
[#1943]: https://github.com/ashhart/TensorFold/issues/1943
[#1944]: https://github.com/ashhart/TensorFold/pull/1944
[#1945]: https://github.com/ashhart/TensorFold/pull/1945
[#1959]: https://github.com/ashhart/TensorFold/pull/1959
[#1960]: https://github.com/ashhart/TensorFold/pull/1960
[#1974]: https://github.com/ashhart/TensorFold/pull/1974
[#2005]: https://github.com/ashhart/TensorFold/issues/2005
[#2011]: https://github.com/ashhart/TensorFold/pull/2011
[#2012]: https://github.com/ashhart/TensorFold/pull/2012
[#2014]: https://github.com/ashhart/TensorFold/pull/2014
[#2022]: https://github.com/ashhart/TensorFold/pull/2022
[#2033]: https://github.com/ashhart/TensorFold/pull/2033
[#2043]: https://github.com/ashhart/TensorFold/issues/2043
[#2060]: https://github.com/ashhart/TensorFold/pull/2060
[#2061]: https://github.com/ashhart/TensorFold/pull/2061
[#2099]: https://github.com/ashhart/TensorFold/pull/2099
[#2113]: https://github.com/ashhart/TensorFold/pull/2113
[#2115]: https://github.com/ashhart/TensorFold/pull/2115
[#2127]: https://github.com/ashhart/TensorFold/pull/2127
[#2146]: https://github.com/ashhart/TensorFold/pull/2146
[#2162]: https://github.com/ashhart/TensorFold/pull/2162
[#2543]: https://github.com/ashhart/TensorFold/issues/2543
[#2595]: https://github.com/ashhart/TensorFold/pull/2595
[#2165]: https://github.com/ashhart/TensorFold/issues/2165
[#2432]: https://github.com/ashhart/TensorFold/pull/2432
[#2499]: https://github.com/ashhart/TensorFold/issues/2499
[#2167]: https://github.com/ashhart/TensorFold/pull/2167
[#2211]: https://github.com/ashhart/TensorFold/pull/2211
[#2215]: https://github.com/ashhart/TensorFold/pull/2215
[#2221]: https://github.com/ashhart/TensorFold/pull/2221
[#2229]: https://github.com/ashhart/TensorFold/pull/2229
[#2238]: https://github.com/ashhart/TensorFold/pull/2238
[#2246]: https://github.com/ashhart/TensorFold/pull/2246
[#2279]: https://github.com/ashhart/TensorFold/pull/2279
[#2282]: https://github.com/ashhart/TensorFold/pull/2282
[#2283]: https://github.com/ashhart/TensorFold/pull/2283
[#2288]: https://github.com/ashhart/TensorFold/pull/2288
[#2306]: https://github.com/ashhart/TensorFold/pull/2306
[#2391]: https://github.com/ashhart/TensorFold/pull/2391
[#2449]: https://github.com/ashhart/TensorFold/pull/2449
[#2430]: https://github.com/ashhart/TensorFold/pull/2430

[#2257]: https://github.com/ashhart/TensorFold/pull/2257
[#2760]: https://github.com/ashhart/TensorFold/pull/2760
[#2751]: https://github.com/ashhart/TensorFold/issues/2751
[#2392]: https://github.com/ashhart/TensorFold/pull/2392
[#2436]: https://github.com/ashhart/TensorFold/pull/2436
[#2464]: https://github.com/ashhart/TensorFold/pull/2464
[#2485]: https://github.com/ashhart/TensorFold/issues/2485
[#2375]: https://github.com/ashhart/TensorFold/pull/2375
[#2633]: https://github.com/ashhart/TensorFold/pull/2633
[#2634]: https://github.com/ashhart/TensorFold/pull/2634
[#3582]: https://github.com/ashhart/TensorFold/pull/3582
[#3617]: https://github.com/ashhart/TensorFold/issues/3617
[#3652]: https://github.com/ashhart/TensorFold/issues/3652
[#2784]: https://github.com/ashhart/TensorFold/pull/2784
[#2950]: https://github.com/ashhart/TensorFold/pull/2950
[#2952]: https://github.com/ashhart/TensorFold/pull/2952
[#2764]: https://github.com/ashhart/TensorFold/issues/2764
[#1603]: https://github.com/ashhart/TensorFold/issues/1603
[#2977]: https://github.com/ashhart/TensorFold/pull/2977
[#2805]: https://github.com/ashhart/TensorFold/pull/2805
[#3305]: https://github.com/ashhart/TensorFold/issues/3305
[#2941]: https://github.com/ashhart/TensorFold/issues/2941
[#2971]: https://github.com/ashhart/TensorFold/pull/2971
[#3741]: https://github.com/ashhart/TensorFold/issues/3741
[#3811]: https://github.com/ashhart/TensorFold/issues/3811
[#4673]: https://github.com/ashhart/TensorFold/pull/4673
[#4932]: https://github.com/ashhart/TensorFold/pull/4932
[#3667]: https://github.com/ashhart/TensorFold/issues/3667
[#5879]: https://github.com/ashhart/TensorFold/pull/5879
[#5471]: https://github.com/ashhart/TensorFold/issues/5471
[#4951]: https://github.com/ashhart/TensorFold/issues/4951
[#3868]: https://github.com/ashhart/TensorFold/pull/3868
[#4754]: https://github.com/ashhart/TensorFold/pull/4754
[#5244]: https://github.com/ashhart/TensorFold/pull/5244
[#5506]: https://github.com/ashhart/TensorFold/pull/5506
[#1484]: https://github.com/ashhart/TensorFold/issues/1484
[#6073]: https://github.com/ashhart/TensorFold/issues/6073
[#6086]: https://github.com/ashhart/TensorFold/pull/6086
[#6386]: https://github.com/ashhart/TensorFold/issues/6386
[#6387]: https://github.com/ashhart/TensorFold/issues/6387
[#6756]: https://github.com/ashhart/TensorFold/pull/6756
[#6796]: https://github.com/ashhart/TensorFold/pull/6796
[#7431]: https://github.com/ashhart/TensorFold/issues/7431
[#8043]: https://github.com/ashhart/TensorFold/pull/8043
[#10581]: https://github.com/ashhart/TensorFold/pull/10581
[#12117]: https://github.com/ashhart/TensorFold/issues/12117
[#5602]: https://github.com/ashhart/TensorFold/pull/5602
