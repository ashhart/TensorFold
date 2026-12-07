# What's new in TensorFold

Each release's page on GitHub has its notes and measurements. See [the 1.0.0 release notes](docs/release-notes-1.0.0.md) for the native binary's supported models and migration details. For Desktop installers and changes awaiting a Desktop build, see the [Desktop changelog](app/CHANGELOG.md).

## Unreleased

- Native Metal Qwen4 decode does less work per token with the same tokens: QSA scores and select run only for rows past the selection window and only over their complete blocks, one-row projections are written in place instead of copied, embedding and PLE rows go up in one staged write, and a forward commits every four layers so the GPU starts while later layers encode. `TF_QWEN4_PROFILE` now also times native CUDA Qwen4 decode parts (#6403).

- dsv41 metal: 256-thread butterfly gate+route+plan for decode MoE (#6152). Thanks to @gilby.

- hip: support --fsr-route-trace for qwen3_5_moe checkpoints (#6783)

- Qwen CUDA drafter: opt-in `TF_X_DRAFT_ATTN_KV=1` stages 64-key tiles shared by four query rows in DFlash2 attention partials, keeping the same per-key arithmetic order; default off, adopted from #6063 (#6398). Thanks to @jojomondag.

- GLM CUDA prefill (`TF_GLM_PREFILL_REDUCE=bi`, opt-in, four ranks): relay split-piece partials along both ring directions for a third fewer transmitted bytes while remaining bit-equal to `ring` (#6674).

- Qwen3.6-35B-A3B (qwen3_5_moe): add Living Weights gated shared-expert Metal pocket kernels and exact group-64 packed MoE backward with central-FD gate Jacobian verification (#1802, #6781).

- Qwen4-35B-A3B: serve the republished TensorFold TFQ V2b packs (TFQ-4.05, 3.00, 2.50, 2.00, 4.60) on Metal. 1.3.10 refused them at the tokenizer. (#6667)

- Flash Next TFQ3 on CUDA: decode windows of 2 to 16 rows route and build their dedup lists in parallel, with the same tokens as before (#5506, thanks @abm9111).

- hip dsv41: the MoE route select for the backbone and the drafter, under the kernel contract (#6293). Thanks to @Shoestring-dev.

- Flash Next on HIP: the indexer's top-k select cuts from the keys each thread already holds, with a histogram, instead of reading them again, and keeps the same selected keys and tie order; rows wider than a thread holds keep the old path (#3694).

- HIP: burst-load TFQ6 MoE tiles and specialize rate-9 decode kernels (#6853).

- Build (HIP): moved host test steps and server helpers from `zig/build/hip.zig` into `zig/build/hip_tools.zig` for lean-gate line headroom (#6903).

- Vulkan engine on NVIDIA GB10: BF16 GEMM keeps its results across warps, runs native BF16 where the driver supports it, and the argmax hang and the first-dispatch crash on driver 580 are fixed.

- cuda tfq5: decode split-K from the shape alone, so concurrent rows equal their solo runs (#6326) (#6482). Thanks to @jschmied.

- CUDA kernels: GigaChat 4's GatedNorm (`tf_gc4_gated_norm`, in a new `gigachat4_norm` image): the RMSNorm and gate as the checkpoint's modeling code computes them, one row per block, under the kernel contract; nothing launches it yet, so served output is unchanged (#5444, refs #5336). Thanks to @atakann.

- ERNIE 5.5 on CUDA: verify windows of up to 8 rows in one call and a stream rolled back to its kept rows, the lane core's copied drafts equal to `"draft": false` greedy and sampled. Nothing serves it yet (#6643, refs #4926).

- Inkling 2 CUDA: 128x128 tiled prompt QKV with cp.async and zero idle blocks (#6894).

- qwen3_5 cuda: draft acceptance on the GPU via the shared tree round (#3628) (#5931). Thanks to @bikepresentball.

- Inkling 2 on CUDA: template tf_ink2_mix_rows by query count (NQ=1..3) with a zero-spill register-cached single-pass norm path and dynamic fallback, preserving exact bits while cutting the second global-memory pass on wide prompt/verify mixes (#6089). Thanks to @ZReich.

- ERNIE 5.5 on CUDA: the HCA state on rings as wide as a call reads and the DSA latent rows on core KV pool pages, a stream opened for its own prompt and reply, every step's logits byte-identical off and on the pages on the release cut to 8 layers. Nothing serves it yet (#6449, refs #4926).

- Gemma 4 E4B: Kindling AI's EXLR8 release now loads on Metal and CUDA, with its three profiles chosen by `--variant` (bit217 by default) and every file digest, record and block checksum checked at load. Thanks to Kindling AI for the format and the release (#6612).

- Qwen4: `--drafter` now drafts with a DFlash2 checkpoint such as Qwen4-35B-A3B-Dflash2 on CUDA and Metal, in place of the MTP head, at the block's depth of 7. Its forward reads the target's own embedding, lm_head and tapped rows without a second copy, and replies are byte-identical to `--no-drafts`. `--drafter` with `--mtp-drafts` is refused (#6604).

- Metal: Qwen4-35B-A3B 4-bit MLX checkpoints in the plain text layout now load on Flash Next for resident serving; `--ple-on-ssd`, `--ssd-experts` and `--fsr-route-trace` are refused by name for that layout. Thanks @mrv777 (#6666).

- Flash Next CUDA Living Weights: the first served pass with a pocket no longer reads uninitialised row scales (it crashed with an illegal address after the first slide round).

- Qwen3.5 on Metal and CUDA reads Kindling AI's Ornith-1.5-9B EXLR8 release (`kindlingai/ornith-1.5-9b-exlr8-k2-k3-k4`), where every text matrix is stored at K2, K3 and K4. `--variant k2`, `k3` or `k4` picks the manifest (default `k4`; a bit235 folder keeps bit235), and only the chosen width is read, record-checked and checksum-verified. Qwen3.8-27B bit235 places the same tensors as before, and other checkpoints load as before (#6645). Thanks to Kindling AI.

- Build: move `flashnextChecks` diagnostic steps from `zig/build/cuda.zig` into `zig/build/cuda_host_more.zig` to preserve 600-line lean headroom (#6887)

- Native Metal Qwen4 TFQ Ultra: without `--context`, the pack starts with an 8,192-token window, as on CUDA, instead of the trained 1,048,576 tokens, whose state took about 26 GB per stream. An explicit `--context` is used as given (#6404).

- flashnext cuda: opt-in grouped FP16 MMA TFQ3 routed MoE prefill (TF_FLASHNEXT_TFQ3_MMA) (#6469). Thanks to @AlexanderYW.

- flashnext cuda: support MXFP8/NVFP4 dense, hyper-connections, lm_head, MTP and TP=2 cuts (#6554). Thanks to @forlayo.

- dsv41 metal: bidirectional DSpark block attention kernel (#4902). Thanks to @swbiggart.

- Qwen-VL vision on CUDA: host image prep drops four redundant passes — `picture.finish` copies an unwarped RGB picture's bytes, `patchify` and RADIO read one normalization table per channel as patches are cut, and two or more images join in bf16 at the tower without a second fp32 buffer; each path is byte-identical to the one it replaces (#6873, refs #3149).

- simd_qmm on Metal: scaled half operands for chunk pairs and fused prepass (#2089) (#6272). Thanks to @lxman.

- Qwen3.5/3.8 on CUDA: opt-in `TF_X_PROBE_CACHE=1` reuses a checked startup probe record bound to the code, checkpoint, drafter, device and settings; `verify` runs the fresh probe and compares; default off, adopted from #6065 (#6400). Thanks to @jojomondag.

- GLM on Metal: `TF_GLM_STARTUP_WARMUP=1` waits for the residency set to settle with one probe and warms the served MTP draft path before the server reports ready, so the first reply doesn't pay those costs; off by default (#4503).

- Gemma 4 Metal: 8-bit register lane order kernel; Living Weights `tf_train_lora_out` skips zero-gated blocks on Metal and CUDA, bit-identical.

- Qwen4 on Metal leaves physical RAM for the memory-mapped PLE table: when you set nothing, automatic lanes, prompt cache and context shrink to fit, so 64 GB Macs stop paging in prefill; explicit settings and larger Macs are unchanged (#6494).

- `engines/mlx_tf`: Ergo's TFQ MoE prefill runs batches of 16 or more rows in one expert-bucketed pass, bit-equal to the per-row path.

- API: cut tool calls match the stream, failed streamed responses are stored with status failed, `POST /v1/requests/{id}/cancel` works for background responses, and `/v1/messages/count_tokens` counts the fields `/v1/messages` renders.

- Metal: opt-in ANE FlashNext prefill dispatch behind `TF_METAL_ANE_PREFILL=1` with bit-exact default-off path (#6467)

- Kolibri-1 on CUDA: `--drafter` loads the published EAGLE-3 drafter (`josch15366/Kolibri-1-EAGLE3-drafter`) through the lane core, running on the shared CUDA operators, and its draft rounds are priced from passes timed at load; every draft is verified by the target, so replies are the same as without it, and it is off unless asked (#3590). Thanks to @jschmied.

- Add warp-major fused expert-planning CUDA kernels used for grouped MoE planning with 33 or more pairs, producing bit-identical groupings (#6277).

- fabric/tp: add multi-rank direct-inbox, copy-engine, and low-latency mailbox paths (#6288). Thanks to @Morrowmake.

- qmmf cuda: FP4/MXFP8 128x128 prompt tiles, FP4 fused-split/shared-down, and grouped shared gate/up (#6555). Thanks to @forlayo.

- qwen4: add EXLR8 bit235 quantization support on Metal and CUDA (#6591)
- Flash Next on CUDA keeps exact prompt states at a chat request's proven message starts by default, so a turn edited in place resumes at its own start instead of re-reading the whole prompt, within the existing prompt-cache budget and slots (#3617).

- DeepSeek V4.1 on Metal uses FP8 block f for one row and extends decode tile coverage from six rows (#3406).

- DeepSeek V4.1 Flash Metal: add bounded 6-component MXFP4 SSD expert residency (FSR) with 32 GiB admission caps, uncached AIO prefetch, and 0-ULP Metal GPU parity (#3667, #6776).

- CLI: `tensorfold info` now inspects packed Qwen4 MoE TFQ5 checkpoints before the Flash Next affine planner runs, reporting family, nested context length, stored shard bytes, and missing or invalid shard filenames (#6290). Thanks to @aakaash9.

- Desktop app: Settings → Engine advanced can choose a control vector file, through the system file picker only, and a strength, which the app passes to the local engine as `--glp` and `--glp-alpha` at its next start; it is off until turned on and offered only when the engine lists `--glp` among its serve flags, a new file or strength restarts a loaded model, and audit records keep only the on/off state and strength, never the file's path (#1951). Thanks to @BlivionIaG.

- GLM-5.3 AX (glm_ax): the host-only config, the MLX q4g64 weight map and named refusals, a first slice toward serving it (part of #5285). Thanks to @drowzeys.

- witness: admit drafted Qwen3.8-27B + DFlash2 on Metal (Part of #5177) (#6279). Thanks to @lxman.

- Benchmark: canonicalize renamed `qwen4_moe` model types (`qwen4_moe`, `qwen4_moe_text`, `qwen4_moe_vision`) in `drafter.modelType` so `benchmark` admits the same checkpoints as `serve` and records the canonical family (#6701, fixes #6697). Thanks @joshuaswarren.

- The benchmark clients reject malformed thinking-mode labels in `--compare-receipt` files before sending any requests.
- Kolibri 1.1 on Metal: contexts up to index_topk keys, with every row equal between the two Metal paths. Thanks @jschmied.

- Environment registry: split stable DSV41, XPU, slide, and family rows into existing rule tables to keep `environment.zig` under the 600-line lean limit (#6858).

- LFM3 on Metal: greedy verify rows take the GPU's argmax pick instead of scanning logits on the host, only when the row is greedy, unmasked and free of nonfinite values; masked, sampled and flagged rows still draw on the host (#3080).

- Vulkan engine: Ergo follows its reference model's numerics: rotary cos and sin from fp64 trig rounded to fp32, the global layers' qk_scale and the router weights rounded to bf16, and the router normalised in the reference's order. Other models are unchanged.

- cuda_dense: add decode step CUDA graphs and vectorized paged decode attention (#6285). Thanks to @Morrowmake.

- GLM-5.3-Flash Metal: add Living Weights SwiGLU shared-expert pocket kernels, bit-exact sidecar shard storage, and Metal GPU parity gate (#1567, #6778).

- Server: hostile HTTP bodies and checkpoints hit fixed bounds (pickle caps, a linear DFloat11 pattern matcher that refuses patterns over 2,048 bytes by name); checkpoints main loads keep the same files, identity and witness.

- Tests: drafted output equals plain when streams join, finish, cancel or reuse a slot while drafts are in flight (lane scheduler stress test).

- Inkling 2 Mini on CUDA: keep `first_row` completion logprobs when a drafter wraps the target backend (`--drafter` DSpark or DFlash2), matching plain decoding (#6223). Thanks @jmpijll.

- Qwen4: Kindling AI EXLR8 routed experts are served on Metal and CUDA; a mixed release takes an explicit `--variant` (#6625).

- Qwen4 EXLR8: validate and run selected Kindling AI EXLR8 routed expert units, release manifests, `--variant` selection, and pinned `tokenizer-compat/` assets (#6625).

- Web: Myelin screens, an idle-time kernel synthesizer and the Global Myelin Hive (signed by pinned publishers only, off by default).

- engines/mlx_tf: bit-exact 9-row Ergo verifyChain across ring wrap and Ergo-dspark block-8 speculative decoding with exact greedy and seeded sampled parity (#6322). Thanks @trozzelle.

- hy4_flash(cuda): full-EXL3 dense dispatch, exactness gates, and clean-room Engram trellis reader (#5707). Thanks to @devopsfortunato.

- CI: the Metal engine and Metal engines test binaries compile on a Mac again, so seven more host steps join the nightly macOS deferred leg; the uocr test fakes no longer zero non-nullable pointers, inkling2's image processor takes `bf16_round` by module name, the engine module gets LFM3's `rope_freq` and `safetensors` names, and TF_KV_SHARE's store reads its rules from a backend-neutral file instead of the CUDA one (#6532).

- qwen3.5 metal: 1-2 row projections through core's scalar twin where its bits equal the tiles' (#6480). Thanks to @karthikodes.

- Hy4-flash CUDA: DFly2's default top-k layout now includes the local window and all six causal draft columns, rounded to the kernel's four-column writes, so the not-yet-served draft path does not retain stale indices. (#5428)

- Amazon Ergo (1.1T MXFP4): add native family config, OCP MXFP4 E2M1/E8M0 layout and row-invariant reference, named single-Mac refusal, and 0-ULP 176/80 canonical 2-Mac pair planning (#5951, #6768).

- CUDA GLM: --checkpoint-slots bounds --learn-conversations' RAM-kept states (#6603) (#6615). Thanks to @joshuaswarren.

- inkling2 cuda: Mini's prompt row dots take an 8 x 8 tile a lane from packed bf16 pairs, same bits (8K TTFT -7.6 %) (#6678). Thanks to @jschmied.

- Packaging: Homebrew formula template caveats now direct users to `tensorfold start --check` (#6725, fixes #3626).

- Lanes: `SuffixLookup` replaces its per-n-gram list map with a flat head/prev chain index producing bit-identical proposals and adds an optional `max_scan` bound (#6224). Thanks to @jmpijll.

- MiniMax-M3.1-Flash on Metal: `TF_MINIMAX_Q8_GROUPED=1` opts into grouped Q8 expert decode with the indexed kernel's output bits; default off (#5438).

- Unlimited-OCR-2 on Metal: `TF_UOCR_GROUPED_PROMPT=1` (default off) makes one prompt dispatch per routed gate, up and down projection a layer over all nonempty experts, with every output byte unchanged; unset keeps the per-expert launches (#5440, refs #3622).

- MiniMax-H3-Image Metal: fuse fc1+SwiGLU on NAX tensor units (0-ULP bit-exact, drops 417 MB VRAM) and pipeline VAE decoder batches (#3908, #6747).

- speculative: add budget-bounded comb speculative tree planner (#6764)

- Qwen3.5 CUDA: opt-in wide decode attention merge with one thread per head value (`TF_QWEN_MERGE_WIDE=1`, off by default) and full 8-32 head / 1-128 row contract coverage (#6185). Thanks @jojomondag.

- GLM on Metal: `TF_GLM_DFLASH_MAX_CTX` sets the DFlash2 length cap (default 32768, as before); drafted replies still equal plain ones. Thanks to @spavlenko.

- Inkling 2 on Metal: each visit's six input projections run as one launch and the three attention-role gates as one on one-row decode, 288 fewer launches per token with identical output (`TF_INKLING2_FEWER_LAUNCHES=0` restores the separate launches).

- Qwen4 on Metal and CUDA: before a prefill window stages its PLE n-gram rows, the engine advises the OS of every row's mapped pages (`madvise(MADV_WILLNEED)`), so a table larger than the page cache can page in rows together instead of one fault at a time; rows and tokens are unchanged, and `TF_PLE_READAHEAD=0` turns it off for comparison (#6489).
- ERNIE 5.5 on CUDA: MoE layers on the model and the decode round, the routed experts uploaded as stored, unsplit and on two virtual ranks with the same bytes; the MoE layer gate runs the family's forward. Nothing serves it yet (#6155, refs #4926). Thanks to @Bizuayeu.

- ERNIE 5.5 on CUDA: the split on two real ranks, each running its half and gathering the other's fp32 partials over NCCL, byte-identical to one rank on the release cut to 8 layers; `tools/ernie5_5/ernie5_5_cut.py` cuts a release by layers. Nothing serves it yet (#6206, refs #4926). Thanks to @Bizuayeu.

- ERNIE 5.5 on CUDA: the HCA state on rings as wide as a call reads and the DSA latent rows on core KV pool pages, a stream opened for its own prompt and reply, every step's logits byte-identical off and on the pages on the release cut to 8 layers. Nothing serves it yet (#6449, refs #4926). Thanks to @Bizuayeu.

- ERNIE 5.5 on CUDA: verify windows of up to 8 rows in one call and a stream rolled back to its kept rows, the lane core's copied drafts equal to `"draft": false` greedy and sampled. Nothing serves it yet (#6643, refs #4926). Thanks to @Bizuayeu.

- ERNIE 5.5 on CUDA: a stream's kept prompt prefix saved on the host and restored into a new stream, a resumed request equal to a fresh one greedy and sampled. Nothing serves it yet (#6647), refs #4926. Thanks to @Bizuayeu.
- Metal kernels: pin fixed head pairs and host pair checks with bit-exact contract tests (#4599).
- DeepSeek-V4.1 on Metal: prompt attention always runs two heads per simdgroup, and a config with an odd head count is refused before load; the Metal kernel contract checks the new kernel's output bytes against the old kernel's at 2, 4, 8 and 64 heads (#4599).

- DeepSeek-V4.1: its 118 runtime settings (the `TF_DSV41_*` names and `TF_TP_KERNEL_IMAGE`) are declared in the shared environment validator, so a malformed value is refused by name at startup before any resource opens; valid values and existing modes are unchanged, and a blank value reads as unset like every other validated setting (#3557).


- Qwen 3.8-27B on CUDA: the Looped Qwen3.8-27B adapter's kernels (workspace entry, cross-pass mixer, BF16 LoRA down and up, residual sum) with a host reference and kernel-contract cases; nothing calls them yet. Thanks @philip-pentatonic for #6676. (#6695, refs #5639)
- HIP: wave32 BF16 decode kernels for 1 row and for 2 to 4 rows on gfx1100, gfx1151 and gfx1201, checked byte for byte against the block kernel they replace across served decode shapes, with one planted control; above `UINT32_MAX / 32` columns the block kernel still runs (#6332). Thanks @AbrahamCete.

- Flash Next: the model's shape is described in one place derived from the checkpoint config (today's shapes unchanged).

- metal affine_mm: move TF_AM_EXACT_NONFINITE out of am_step's hot MMA loop into a cold epilogue helper, recovering ~2x M5 Ultra 4-bit g64 matmul throughput while keeping finite, overflow, Inf, and NaN outputs bit-exact (#6717).
- XPU Flash Next: a step of 1 to 16 rows runs the Gated DeltaNet update as one fused kernel (`fn_gdn_exact.cl`) instead of four launches, in the same arithmetic order, so it is built to give the same bits as before; 17 or more rows keep the four-launch path. The fused kernel compiles with `FP_CONTRACT OFF` and no `-cl-mad-enable`, and host tests compare its order with the old one (#6769). Thanks to @tolewis.

- CUDA Flash Next: contiguous KV caches can use the display carveout behind `TF_CUDA_CARVEOUT=1`, including the existing lending-daemon source (#2763). Thanks to @bertholomus and @BadAd84.

- Inkling 2 Mini Metal: buffers for 1024-row prompt prefill with bounded cache taps, a 128-thread decode attention that keeps the scalar kernel's BF16 roundings and accumulation order, and a concurrent forward pass; the kernel contract now gates the cached decode entry too. Prompt chunks stay at 256 rows unless TF_INK2_PREFILL_1024=1 (default off) until a device run shows the same tokens (#6742).

- ERNIE 5.5 on CUDA: the decode round on the lane core at one rank, on a cut-down synthetic folder with dense feed-forwards: greedy and sampled draws, four streams equal to each alone, prefill steps and a kept state drawing the same, and two virtual ranks byte-identical to the unsplit run. Nothing serves it yet (#5992, refs #4926).

- Hy4-flash on Metal: parked prompts and conversations now keep exact owned snapshots, including latent KV, sparse token/group indexes, history, logits and DFly2 continuation metadata; the native conversation disk store restores them under checkpoint, kernel, device, profile and layout identity checks, with rollback-safe partial-index reconstruction and explicit rejection of incomplete or incompatible states.

- Inkling 2 Mini on CUDA: parked prompt state now has a persistent-store adapter covering the complete target layout, KV and convolution state, with identity, wholeness and truncation checks before reuse.

- Tests: every model-file loader refuses a 40-file malformed-model corpus without crashing or over-allocating.

- `tensorfold tune`: a knob catalog, an exactness-gated sweep runner and per-device profiles (no device probe yet).

- `tensorfold pull`: expand intermediate DNS lookup queues to 128 slots and close the queue on timeout cancellation so multi-address CDN hosts (16+ records) no longer deadlock (#6748, fixes #6716).
- Qwen3.5 on CUDA: the drafted verify's acceptance runs on the shared GPU tree round, one launch and one small result a window; a host test holds the round to the lanes' host acceptance on chains and trees (#5931, refs #3628). Thanks to @bikepresentball.
- Qwen3.5 on CUDA, opt-in and off by default: with `TF_QWEN35_GPU_ACCEPT=1` the drafted verify's acceptance runs on the shared GPU tree round, one launch and one small result a window. Unset, acceptance stays on the host and no tree-round kernel loads. A host test holds the round to the lanes' host acceptance on chains and trees; the two have not been compared on a GPU yet (#5931, refs #3628). Thanks to @bikepresentball.

- Flash Next CUDA TP=2: direct RoCE all-gather and deterministic FP32 sum with `roce_sum_f32` contract coverage (#6490). Thanks to @forlayo.

- Living Weights (CUDA): differentiate the layer's actual output gate (sigmoid vs SiLU) in `tf_gdn_norm_back` with a frozen sigmoid control (#2029).
- Add host-only Cosmos3 operator groundwork: typed geometry, explicitly bound projector tensors and an FP64 LayerNorm/2x2 spatial merge reference; checkpoint and device serving remain unqualified (#6760, refs #1269).

- serve: spill prompt states to SSD by default where the family keeps an exact image (#6436). Thanks to @joshuaswarren.

- DFlash2: the drafter runtime's target-free half lives in `families/dflash` with a table of known published drafters; the Qwen3.8-27B Metal binding stays in `families/qwen27/dflash`. Thanks @joshuaswarren (#6664).
- XPU Qwen3.8-27B: opt-in prefix decode attention (`XPU_ATTN_PREF=N`; unset or 0 keeps main's `attn_decode` and `attn_merge`, checked on a recording driver) and an optional FP32 per-channel bias epilogue for the int4 GEMMs (`XPU_BIASCORR_FILE`; unset opens no sidecar). The four new launches are in the kernel contract as `later_pending` until an Intel GPU receipt is recorded (#5028). Thanks to @SergiioB.
- XPU Qwen3.8-27B: opt-in prefix decode attention (`XPU_ATTN_PREF=N`; unset or 0 keeps main's `attn_decode` and `attn_merge`, checked on a recording driver) and an optional FP32 per-channel bias epilogue for the int4 GEMMs (`XPU_BIASCORR_FILE`; unset opens no sidecar). The four new launches are in the kernel contract as `later_pending` until an Intel GPU receipt is recorded. Both can change answers: `XPU_ATTN_PREF` sums attention in a different order, and a sidecar adds its vectors to the GEMM outputs (#5028). Thanks to @SergiioB.

- Flash Next on XPU: an opt-in host-RAM prompt cache (`XPU_HOST_CACHE=1`) keeps prompt-cache snapshots in host RAM instead of GPU memory, up to `--prompt-cache-gib` in all, so no GPU memory is held back for the cache and more streams can fit. Unset, the cache stays in GPU memory as before; the startup line now names where it is (`cache=vram` or `cache=host`) (#6767). Thanks to @tolewis.

- serve: a DFlash2 drafter folder given as the model is refused in one line that names the right command (`--drafter`), instead of failing on a missing tokenizer.

- Inkling 2 Mini on XPU (Intel Arc Pro B70): the XPU open names the model and refuses it until its engine lands; the Xe2 DPAS arithmetic is a host model checked against the card; the attention kernels (prep, bias table, decode, prompt, merge) are under the kernel contract with named baselines, byte-equal across decode, verify, prompt and stream groupings, not yet served (#5525, refs #5026).

- DeepSeek-V4.1: `TF_DSV41_LANE_ALLOC=1` uses the lane core's measured-width and copy-window allocator (priced copy trimming, root copies, live row costs) instead of a fixed cost table, with every rank making the same choice; target verification is unchanged, so tokens are identical; off by default (#4524).

- XPU: a Qwen3.8-27B stream served alone with its DFlash2 drafter picks its tree's width from the lane rule's lone pricing, its own measured rounds by width in each context band, where it verified a fixed 15 nodes a round; `XPU_TREE` stays the cap and tokens are unchanged (#3052, refs #2897). Thanks to @Mirrdhyn.

- MiniMax H3 on CUDA: `tf-h3-dit-cuda` runs tf-h3-dit's denoising loop around the CUDA block library: from a case file it puts the text, first-frame, audio and video rows into the stream, runs every block through `tf_h3_forward_host` each step, then the final norm, the output heads and the reference's Euler steps on the host, and writes the same float32 rows as the Metal tool; `zig build compile-h3-dit-cuda` cross-compiles it without NVCC, and its host test runs a synthetic 2-block case on the runtime fake. No MiniMax H3 weights are included, and the CUDA numbers still need a GPU run (#3853).

- DeepSeek V4.1 sessions: a split-rank restart reconciles its NVMe session files, keeping only files every rank holds identically, in the same index and eviction order on every rank, each charged the logical bytes its park wrote. The file format moves to version 3; a restart keeps an older version's files on disk unread and counted, with one warning, and deletes only damaged files (#6765).

- GLM CUDA: the EXL3 routed-expert loader reads `mul1` experts as well as `mcg` (checked bit for bit in float64), an all-EXL3 `mul1` checkpoint is refused with a reason naming what this build does not read yet, and docs/recipes/glm53-flash-single-spark.md tracks the single-GB10 recipe. Thanks to @sxuff (github.com/sxuff/glm53-flash-single-spark).

- ERNIE 5.5 on CUDA: the model folder opens for loading, a decisive synthetic checkpoint is written tensor by tensor, and its weights go to one GPU, equal to the layer gates' packing; the family's CUDA modules become one root. Nothing serves it yet (#5991, refs #4926).

- feat(fabric): add the leader step header as fabric/step (#3441). Thanks to @laudney.

- Qwen4-35B-A3B: drafts with the checkpoint's own MTP head by default (`--mtp-drafts N`, 0 turns it off); drafted replies equal plain ones (#6409).

- Inkling 2 Mini on Metal: fill a prompt a chunk a call, so other streams keep decoding (a reply's longest stall beside a 32K fill 36.3 s to 0.4 s) (#4608). Thanks to @sethforprivacy.

- myelin: a variant serves a dispatch size it was checked and timed at, on to 128 rows (#6605). Thanks to @MichaelARomig.

- docs: document TensorFold driver, client, and cluster virtualization boundaries (#6763)

- `tools/bench_suite.py`: add public cross-backend benchmark suite and checksummed `tf-bench-pack-v1` prompt pack (#6740).

- `tools/perf_receipt.py`: add TP>1 multi-rank group recording and concurrent/warm-cache/cold-cache workload receipt assembly (#6739).

- Server: async `/v1/videos` jobs with per-key ownership, a bounded queue, TTL and LRU retention and cancellation, sized by `--video-store-mib`, `--video-ttl-seconds`, `--video-max-jobs` and `--video-queue-depth`. Thanks @devopsfortunato. (#6535)

- Vulkan: skip discarded prefill work, fused conv decode step and overlapped layer waves, 4.5% to 9.7% less run time on top of #5193 (#5215). Thanks to @joshuaswarren.

- DeepSeek-V4.1 on Metal: the DSpark drafter ingests concurrently, undo uses a GPU blit, and the drafter's gate and plan run fused, including the 128-expert plan; drafted tokens equal plain (#4901, refs #4767). Thanks to @swbiggart.

- DeepSeek-V4.1 on CUDA: combine the routed experts with the shared expert in one pass, preserving the FMA order and BF16 rounding while removing an intermediate FP32 buffer pass (#3827).

- DeepSeek-V4.1 on CUDA: at TP>1, reply logprobs are normalized over the whole vocabulary head instead of one rank's share of it: scored requests keep the raw head columns before sampling or grammar masks, and rank 0 rebuilds the vocabulary order and normalizes in float64 (#2125, refs #1324).

- Qwen3.8-27B on Metal: greedy next tokens are drawn on the GPU (the host draw's argmax, ties to the lowest id), and a lone stream's decode step is queued one round ahead through event-ordered GPU token handles; a queued step whose uploads do not fit its stage takes the synchronous step instead of failing the reply. Seeded top-k draws (top-k up to 64) run on the GPU only with `TF_Q27_GPU_SEEDED_DRAW=1`. Device equality and timing at this head are not yet run (#6726, refs #3119).

- Inkling 2 Mini DSpark on Metal: the block attends on the M5 tensor units, so a hold stays near flat in context (10.55 to 5.63 ms at 128K) (#4660). Thanks to @sethforprivacy.

- GLM-5.3 uneven 2-Mac tensor parallel: add weighted dyadic sharding (rangeWeighted/coverWeighted), 0-ULP canonical 1152/896 pair planning, and validated draft/loop policy enforcement (#5921, #6766).

- Core/CLI: shared Diffusers pipeline registry and CLI admission for native diffusion pipelines (`pipeline_registry`, `cuda_pipeline`, `info`, `models`, `pull`) (#6707). Thanks @devopsfortunato.

- core/lanes: add lazy JSON-escaped shadow copy proposer for suffix drafts (#6533). Thanks to @ZReich.

- Speed up host CI with union-filtered shared test binaries, debug builds for fast host tests and runner generators, and unflushed scale-fixture seeding (#6304)

- Metal (Hunyuan-4 Flash): Macs before M5 load and serve the MLX 4-bit build; the routed experts take the full 512-row prompt frame, with the same bytes per row.

- Inkling 2 Metal: each forward commits its work every 8 visits instead of once, with the same output bits.
- Inkling 2 Mini on CUDA: the prompt gate kernels share each weight load across rows, gate down four rows a block and gate up eight rows a block past 128 rows (one row a block up to 128, as in decode), with rank-group sums run transposed over the same partner pairs, so outputs are bit-equal. The loop-math contract adds a 131-row prompt shape for the 4- and 8-row blocks and a 3-row tail (#6774). Thanks to @jschmied.

- Maxwell RFC: add explicitly mapped component weight loading and host attention, sigmoid-bias routing and mHC merge references; serving remains unregistered (#3767).

- Inkling 2 on HIP: embedding norm and attention-residual mixing kernels (tf_ink2_embed, tf_ink2_ar, tf_ink2_mix) under HIP-RMS-W32, HIP-RETRIEVE-W32, HIP-NORM-W and HIP-AR-SHARES, sharing W32 helpers and host models with the loop kernels, with contract suites and four-chip limits; no forward caller yet (#5813). Thanks to @AbrahamCete.
- vulkan_tf: on discrete GPUs, Inkling 2 MoE prefill sorts each layer's expert buckets in 2 dispatches instead of 3 by folding the par_bucket prefix into the scatter pass, with the same bucket order; unified-memory devices keep the 3-dispatch path. The device check is `vulkan_tf bench` on a discrete GPU. `bench.zig`, `inkling2.zig` and `kernels_inkling2_prefill.zig` are split into files of at most 600 lines, and the host tests resolve every name their stubs re-export (#6680). Thanks to @joshuaswarren.

- Docs: the recipe index lists the GLM-OCR HIP recipe and the LightOnOCR-3 recipe (HIP for 0.8B, 1B and 4B; CUDA for 0.8B and 4B), which no page linked to before (refs #1927).

- Ling checkpoint admission refuses overflowing layer/shared-expert sizes and invalid norm, RoPE and routing scalars before weight loading (#1247).
- Living Weights on CUDA: a host test now opens every model type the CUDA engine lists or registers with `--slide`; each must belong to a family that declares a learner (today nemotron_h, nemotron_h_omni, qwen3_5 and qwen4_exp) or be refused by name before its checkpoint is read. It found qwen3_5_moe, kolibri1 and kolibri1_1 reading config.json's rope scaling first, so the CUDA opener now refuses `--slide` for a family without a learner ahead of that read; serving without `--slide` is unchanged (part of #1801).
- Hy4-flash CUDA: refuse DFly2 metadata that disagrees with the built-in draft graph before loading weights (#3797).
- Living Weights on Gemma 4, step 2: a GeGLU pocket neuron, gelu's tanh form on a gate row of sharp u times an up row of u / sharp, beside the SwiGLU one. On the host it fits, is stored in 4-bit groups of 32 and fires as relu^2 would on its own rows, and stays under 1e-12 past its margin. Its f32 gelu is within 2 f32 epsilons of max(1, |y|) of an f64 reference from -40 to 40. No family uses it yet, and nothing served changes (part of #1803).

- XPU Qwen4 FP8: reject activation, normalization, recurrent-state and RoPE settings that differ from the fixed W8A16 kernels before loading weights (#6317).
- XPU DFlash2: let shared lane depth selection compare drafts with each stream's measured plain decode cost (#6387).
- XPU: add a split-grid drafter attention candidate with serial score replay and a guarded byte comparison against the unchanged served kernel; device qualification remains pending (#6758, refs #4005).
- MOSS-Image on CUDA: `tf-moss-image-generate` makes a picture from options alone, with the native prompt encoder and image decoder, and the same options, defaults and refusals as on Metal. `zig build compile-moss-generate-cuda` type-checks it without a GPU; it has not run on a GPU yet (part of #1531).
- MOSS-Image on CUDA: `tf-moss-image-generate` makes a picture from options alone, with the native prompt encoder and image decoder, and the same options, defaults and refusals as on Metal. `zig build compile-moss-generate-cuda` type-checks it without a GPU; it has not run on a GPU yet (#6750, part of #1531).
- Dense CUDA: the 128x128 BF16 prompt tile, already exact, now loads for eligible projections (`TF_DENSE_PROMPT_BF16`, default on; `=0` restores the old dispatch), as Flash Next does (fixes #3754). Thanks to @joshuaswarren.

- Web and desktop app: Web's model downloads accept only catalog checkpoints and their drafters, check repository IDs before touching the cache, and fetch the exact commit they sized; the desktop app accepts only signed JSON update manifests, and manual update checks need the operator role (#5937).

- CLI: add unified `--tfq` pull flag (with `--tfq5` alias), quality tier aliases, and codec grades 15..50 (step 5) with fail-closed tier lookup (#5658).

- Qwen4 CUDA: report exact input-table residency and support explicit BF16 device or mapped-host embedding placement; unset keeps existing row lookup (#6381).
- Qwen4: ordinary prefill projects only its last requested LM-head row; all-row verification, logprobs and traces retain their logits (#6569).
- Paged prompt caches report bounded miss reasons through request diagnostics and metrics, preserving reply bytes when cache diagnostics are off (#3686).
- Paged prompt caches report bounded miss reasons through request diagnostics and metrics, preserving reply bytes when cache diagnostics are off (#6730, fixes #3686).
- serve and info: accept `REPO@REVISION` (a full commit SHA pins only its own snapshot) and serve a snapshot-only cache without refs/main. Thanks @joshuaswarren (#6614, #6390).

- Flash Next HIP sparse attention now dispatches groups of 7-8 query heads per kv head to a dedicated 8-head specialization with lower LDS usage, and unused (#6307).

- Managed first-reply probe now allows 256 tokens so reasoning models can produce answer content, with a clearer error when the probe budget is exhausted by reasoning (#6259).

- DeepSeek-V4.1 Metal lane: load and run an EXL3 pack through the exact EXL3 kernels (#5113). Thanks to @BlivionIaG.

- DeepSeek-V4.1 on CUDA: `TF_DSV41_LAYER_HASH=PREFIX` (unset by default) makes each rank write its per-layer trace hashes to a new `PREFIX.rankN.jsonl`, so two TP runs that part on a repeat can be compared layer by layer; while it is set, traced programs run eagerly whatever `TF_DSV41_GRAPHS` asks for, and unset or blank adds no writer or trace work (#3297).
- Core tests: make `digest_cache_test` deterministic on fast Linux filesystems with coarse mtime granularity by advancing the modified file's timestamp explicitly.

docs: allow explicit default-off opt-in lossy modes while keeping defaults bit-exact (#6699)

- Myelin page: panels stay readable on narrow and busy screens, every control, label and column heading has a hover note, and a guide explains each panel and how Myelin works (#6715).

- Server: `POST /api/embeddings`; `tensorfold setup` for coding agents; an Ed25519 benchmark receipt verifier.

- HIP: wave32 TFQ v6 MoE kernels for A16 and A8 activations with Hadamard rotation, each layer group taking the activation width its checkpoint asks for, plus a byte-for-byte kernel contract against a host reference. Thanks @AbrahamCete (#6626).

- vulkan_tf: a model_type the engine does not know is refused with UnsupportedModelType instead of being served as a Qwen3.5 hybrid; the absent-key default and (#6325).

- Tests: the conformance kit's fake server holds each declared batch open until a load census counts it whole, so a slow runner no longer fails the overlap check at random.

- Managed `tensorfold start` now shows byte-only model download progress (percent, GiB, MiB/s, ETA) while keeping cache paths hidden (#6267).

- Qwen4 FP8 on Intel XPU reports raw completion logprobs for serial and shared requests (#6543, refs #6434).

- Tests: the Metal source registry test's negative controls no longer print their expected diagnostics, so a passing run reads clean; the real coverage check still reports and refuses unregistered sources (#6682). Thanks to @jamesadcock.

- `--learn-gib` now budgets a build's own learned-state directory only: an older build's or configuration's directory beside it no longer holds a fresh store over the cap forever, and no save deletes another identity's files by default. `--learn-reclaim-others` (or `TENSORFOLD_LEARN_RECLAIM_OTHERS=1`) restores the earlier accounting, where every identity under `--learn-dir` counts and the least recently opened is reclaimed for room (#6193).

- EXLR8: the core now reads Kindling AI’s v4 format (keeping v2): every codebook and width, expert geometry from the file, dense formats, native stores and checked manifest overlays. Thanks @kindlingai for the format, its specification and test vectors. (#6577)

- Qwen 3.8-27B on CUDA: the versioned descriptor a looped state is keyed by (depth, core range, adapter digest, arithmetic and settings) and the memory preflight counting the adapter's weights and the loop workspace, 0 without an adapter, with checked totals; host only, nothing runs it yet (#6661, refs #5639). Thanks @philip-pentatonic for #6656.

- Myelin: a dispatch wider than the row counts a variant was checked at takes the served kernel, and `witness_calls` counts only dispatches the variant ran (#6652, refs #6597). Thanks @joshuaswarren.

- TFQ on CUDA and Metal: Split-K selection returns one split for a zero-row call instead of dividing by zero, as the newer format already does (#6646). Thanks @joshuaswarren.

- Server tests: deterministic fuzz cases for structured output with drafting on, greedy and sampled at draft depths 1 and 4 (#6620). Thanks @joshuaswarren.

- Contracts: re-record six stale GLM launch-limit records so the registry matches the kernels as built (#6585). Thanks @joshuaswarren.

- CI: build the checkout evidence index in a no-GPU job and reject malformed conformance profiles with a short diagnostic (#6639). Thanks @AlexanderYW for the report in #6631.

- `models`: label catalog quality scores from a superseded quality suite as legacy, and add `current_digest` and `legacy` to JSON quality records (#6638). Thanks @AlexanderYW for the report in #6632.

- Known issues: record the gfx1151 cancellation fix from 1.1.2, drop the lesson-counter hold fixed in 1.1.4, and refresh stale release wording (#6637). Thanks @AlexanderYW for the report in #6633.

- PR pre-flight: trace each documented behavior, option, refusal and capability to its production call site, with matching checklist items (#6636). Thanks @AlexanderYW for the report in #6630.

- Opt-in imprint write cadence for the row cache: `TF_IMPRINT_MIN_TOKENS`, `TF_IMPRINT_MIN_NEW_TOKENS` and `TF_IMPRINT_MIN_TURNS` defer intermediate SSD writes; unset or 0 keeps today's writes byte for byte (#6260). Thanks @Paul-H-W-J.

- Qwen 3.8-27B on CUDA: the Looped Qwen3.8-27B execution order for 1 to 4 loops (layers 0-23, 24-39 per loop, 40-63) with a state slot per execution; the adapter fixture is pinned to the published header, the base config.json gives the widths each adapter tensor is checked against, and `T_max` has boundary tests; host only, nothing runs it yet (#6629, refs #5639). Thanks @philip-pentatonic for #6496.

- Inkling 2: the config parser accepts the MXFP8 `quantization_config` (`fp8` with `ue8m0` scales) published with Inkling 2 Small MXFP8 and still refuses other fp8 scale formats (#6609). Thanks to @shanedertrain.

- Hy4 Flash on CUDA: serve the SigLIP2 vision encoder with 3D M-RoPE under --vision; unsupported vision settings are refused by field name. Thanks @GrgaPalcic (#5899)

- macOS: let `plan` report Qwen4 Metal memory admission and name fitting prompt-cache or context settings in Qwen4 load refusals. Thanks @pauldodd123 for the report. (#6617)

- Learned prompt states: the startup line now says the write staging permit is shared by every save, one gathering at a time, and the store's stats count saves that waited for it (`waited`); a host test finishes 8 streams together and holds peak staged bytes to the single-save permit, with the same files byte for byte. Thanks to @RenZov-A for the report (#6619)

- Qwen3.5 on Metal: the tied 4B checkpoint is served with `TF_QWEN27_TIED_HEAD=1`, as on CUDA; the tied 0.8B keeps its refusal (#4634).

- mlx_tf and vulkan_tf loaders now refuse malformed quantized checkpoints instead of panicking or misreading them. A tensor whose shape does not match its byte span is refused. So are packed embeddings whose dtype, shape or span disagree, and affine scales with no dims, zero or too many groups, or short scale or bias data. Mismatched per-expert tensors are refused too. Mixed-precision MLX checkpoints, such as a 6-bit embedding over 4-bit layers, still load. Thanks to @joshuaswarren (#6125)

- Engines now reject out-of-range config.json numbers with defaults instead of panicking during model load (#6115).

- Inkling 2 Small: add a CUDA load canary for rank-local Kortexa EXL3 weights using the shared family plan. Thanks @francip for #3612. (#6600)

- fix(mlx_tf): refuse malformed config.json instead of panicking (#6508). Thanks to @joshuaswarren.

- Add opt-in SenseNova-Loop-9B CUDA MTP drafting from its BF16 side file, with shared verification and rollback. Thanks @Maxrio9 for #3867. (#6594)

- Tests: the spill age-expiry test sets the other build's directory time explicitly, so it no longer depends on the file system and the wall clock agreeing within a second. (#6598)

- dsv41 sessions: name the prompt-cache miss on the reply (#6560). Thanks to @joshuaswarren.

- vulkan_tf: on Intel GPUs, non-wave32 compute pipelines now let the driver choose the subgroup size, so Mesa ANV no longer drops half the subgroups in workgroup sums; other vendors keep their current subgroup sizes. Thanks @Gavinbombay (#6517)

- api: refuse a non-empty `logit_bias` by name instead of dropping it (#3110)

- prompt cache: pin the image-in-kept-conversation lookup (#6133) (#6579). Thanks to @joshuaswarren.

- mlx_tf: validate quantized vision-tensor geometry before dequant (#6527). Thanks to @joshuaswarren.

- vulkan_tf: route Intel UMA pack cache loads to streaming by default (#6518). Thanks to @Gavinbombay.

- perf_receipt: a logprobs prompt a backend refuses is recorded in the receipt as skipped with the server's reason and the run continues; verify accepts that skip only for a prompt the pack marks as logprobs and only with that exact reason, on both arms identically (#6327).

- Kolibri 1.1: indexed layers attend the reference's selection past 2,184 keys. Thanks @jschmied.

- Learned prompt states: a save skipped as `OverCap` now says why on the log: the MiB in other identity directories, this identity's and the new save's against the `--learn-gib` cap, the other identity the sweep could not size or remove and its error, and when nothing of its own was left to evict (#6218, refs #6193).

- DeepSeek-V4.1 on CUDA: with `TF_CUDA_CARVEOUT=1` and a paged KV pool (`TF_DSV41_POOL_TOKENS`), the pool's KV family tensors go to the display carveout first, whole tensors in family order, and the rest to device memory. The load check charges only the device part, and its largest-pool hint places each candidate size again rather than reusing the current pool's placement. Off by default. Thanks @BadAd84 (#3592)

- mlx_tf: vision_config numbers that do not fit their field keep the documented default instead of panicking. Thanks @joshuaswarren. (#6522)

- mlx_tf: Ergo refuses a head count that isn't a multiple of its KV heads, or a hidden size that isn't a multiple of 128, by the field's name.

- Adds a batched multi-row top-k merge CUDA kernel (tf_topk_merge_rows) exposed as cuda.sample.Draws.topkIds for per-row top-k id/logit output (#6283).

- Inkling 2 CUDA attention contract tests now plant non-finite values at masked keys and record the known NaN finding for all four launches (#6255).

- fix(mlx_tf): refuse mis-shaped request bodies instead of panicking (#6510). Thanks to @joshuaswarren.

- Update Inkling 2 Small test fixtures to revision 885d78bf with log_scaling_n_floor 8192 (#6215).

- `--vision` with no video library: `--vision-video-tokens` defaults to 64 rather than 16,384, so no stream sets aside rows for videos the server refuses (128 MiB a stream for GLM-5.3-Flash); a given value is kept (#6217, fixes #6194).
- Fixed a compile break in the qwen27 retained-taps host test step by exporting phase_trace from the Metal stand-in module (#6244).

- minimax_m3: one checkpoint names map for the MLX and EXL3 loaders (#6081). Thanks to @joshuaswarren.

- GGUF: checked row views and exact block decoding shared by the core reader. Thanks @tgerighty.

- Qwen4-35B-A3B on Metal: plain-text single-Mac serving (solo, `--parallel N` and multi-turn prompt cache) for `mlx-community/Qwen4-35B-A3B-8bit` on the Flash Next engine; vision, `--speed-up`, `--learn`, MTP drafts and contexts above 1,048,576 tokens are refused before load (#6394, thanks @trozzelle).

- Kernel contract test: an unmeasured CUDA record must be served by at least one chip, so no record passes the compiled-resource check unchecked. Thanks @jrb-ai. (#5957)

- Ling-3.0-tiny on ARM CPUs: `Session.stepBatch` advances up to 8 sessions by one token each in one pass, so each weight row is read once per step for all of them; every row's logits and picks are byte-equal to that session's own `step` (#6542, part of #1247).
- XPU Qwen3.8-27B: `/v1/completions` prompts now keep their last 64-row start in the prompt cache, as chat turns and the CUDA and HIP stores already do, so a repeated or extended completion resumes instead of prefilling from token 0, with the same tokens as a fresh pass (#6211).
- CI: the nightly macOS deferred leg now runs seven Mac host steps that no leg ran, plus mlx_tf's own unit tests as `test-mlx-tf-unit`; mlx_tf's build configures again after its `test-filter` option was declared twice (#6525).

- Tests: a new check holds a bare connection open past the accept loop and shows the health tests' quiesce waits for it to close before the server is freed (#6471).

- TFQ on Metal: the Split-K heuristic host test now expects 2 for a 14336-row, 4096-column projection, which is what the unchanged heuristic returns; Split-K picks and tokens are unchanged (#6513).

- Disk prompt cache: check the disk floor and the size of a new state before eviction. `--spill-max-age` applies to the current build's store, and `--spill-gib` alone enables `/v1/imprint` to explicitly forget the running build's saved states (#6226).

- Qwen4 on Metal: each prefill window stages its PLE n-gram rows in one upload instead of one per row, cutting CPU work in long prompts; output bytes unchanged (#6484).

- mlx_tf: a `model_type` the engine does not know is refused with `UnsupportedModelType` instead of being served as a Qwen3.5 hybrid; the absent-key default and every recognised type are unchanged, and `qwen3_vl`/`qwen3_5_vl` text towers still map to the hybrid (#6505, fixes #6501).

- The B70 contract checks Qwen sparse attention selection order, counts and flags against a host oracle. (#6425).

- docs/myelin.md: the Day-0 admission and cache sections now match the code; Day-0 uses only an explicit cache directory and does not honour `--myelin-no-cache` yet (#6512).

- vulkan_tf: accept an unused zero sliding-window pattern on non-Gemma configs, explicit Gemma schedules and Gemma2; still refuse zero when the implicit Gemma schedule would divide by it (#6511).

- fix(studio): remove the redundant Reading preview landmark (#6461). Thanks to @garvrao80.

- Execution witness: GLM-5.3-Flash on CUDA attests at 2, 4 or 8 ranks on one host with EXL3 4-bit experts and no drafting (`glm5_3-flash/cuda/tpN/exl3-4bpw/text`); a loaded MTP head or drafter reads `feature_excluded`, and `--tp` above 1 is no longer excluded for every engine (#6463, refs #5177).

- Flash Next on Metal: faster SSD-backed experts; `TF_FN_SSD_FORECAST=0` turns off next-layer expert prediction and its speculative reads (#5879, thanks @jamesadcock).

- `tensorfold pull` follows symlinked cache folders and snapshot links (#6235, fixes #6225, thanks @lxman).

- vulkan_tf: malformed config.json documents now return InvalidConfig or fall back to defaults instead of panicking (#6114).

- Refuse malformed MLA scale/weight tensor shapes in kv_b assembly instead of panicking (#6128).

- `tensorfold device` fits a Qwen4 pack by the bytes it holds in GPU memory, so the Qwen4-35B-A3B TFQ packs read as fitting on a 64 GB Mac (#6477)

- Validate qk-pack source tensor shapes before packing so malformed checkpoints fail with InvalidCheckpoint instead of reading out of bounds (#6131).

- XPU: the published Qwen4-35B-A3B FP8 config is part of the host checks, and the checkpoint check lives in its own file (#6372).

- Metal: Myelin (all off by default): `--myelin` searches exact-only Qwen3.8-27B lane-projection schedules and takes admin-only Open-Kernel installs, and `--myelin-day0` serves dense BF16 models that no engine claims, refusing what it does not implement.

- rows: slice write-behind gathers under a per-file staging cap (#5457). Thanks to @devopsfortunato.

- XPU: the experimental Qwen4 FP8 server shares plain decode across request lanes and can resume raw completion prefixes (#6426).

- engines: check a TFQ5 header's u64 range sums without wrapping adds (#6072). Thanks to @joshuaswarren.

- Fix zig_cache_restat --prune global cache root, parallelize CPU contract and AOT prefill sweeps, and shard slow host test suites (#6402).

- server: POST /v1/slide/consolidate drops its body before refusing without --slide (#6459). Thanks to @leo-dcfa.

- server: DELETE /v1/imprint/handover reads its body once (#6457). Thanks to @leo-dcfa.

- deepseek_v41: a prefill memory refusal now states the priced need, the usable memory and the floor in GiB; issue #2444, reported by @beastllama (#6450). Thanks @laudney for the report.

- Metal: enable Flash Next grouped shared rounds by default only on M3-family GPUs; M4, M5 and other GPUs default off, while `TF_FN_GX_SHARED=0/1` still override (#5407).

- Prompt cache: a failed lookup is logged by its error and counted instead of being swallowed, and no longer reports a false keep count (#6133).

- Zero-valued attention head counts and patch sizes in model configs are now rejected with a clear error instead of crashing during load (#6129).

- Nemotron on Metal: with `TF_KV_SHARE` set, prompt states are kept as core pool pages, as on CUDA, so a shared prefix's attention rows are held once and a kept state holds only its Mamba states, at marks on the prompt chunk grid; unset or 0 keeps the host prompt cache (#1850, part of #1293). Thanks to @jschmied.

- HIP on gfx12: `TF_HIP_GFX12_WMMA=1` (opt-in, off by default) runs MLX affine prompt products on the matrix cores. Its summation order differs, so its tokens can differ from the default path (#4687).

- server: stream logprob entries incrementally as the reply settles (#5994). Thanks to @joshuaswarren.

- Weight loaders in both engines now reject checkpoint tensors whose shapes disagree with the model configuration instead of silently uploading mismatched buffers (#6127).

- Refuse unsupported safetensors tensor dtypes and non-qk4-divisible MoE dimensions with clear errors instead of panicking during weight loading (#6140).

- perf_receipt: forward pack logprobs fields and warm each arm's server (#6213). Thanks to @joshuaswarren.

- CUDA: Ripple-65B-Preview drafts with the publisher's DFlash2 drafter on the two-GPU `--tp 2` path (`--drafter <dir>` on both ranks, BF16 weights as published, `--drafter-bits 0`; every other value is refused by name) (#2523). Thanks to @ajensenwaud.

- Fixed MiniMax and LFM2 tool-call parsing dropping a valid call that follows a junk opener (#6141).

- Fixed streamed tool-call parsing dropping subsequent calls when an envelope contained unexpected text (#6106).

- GET /api/show no longer reads a request body twice, so GETs with a body answer immediately and the next request on a kept-alive connection arrives intact (#6331).

- XPU checkpoint inspection validates the Qwen4 causal DFlash2 tensor layout and its borrowed target embeddings. (#6423).

- A refused handover's 409 now comes from a typed failure code instead of matching the failure message text, so unrelated failures with similar text no longer (#6239).

- DeepSeek-V4.1 Metal: add bit-exact 1-SG SWA-only and 2-SG short-context decode attention kernels (#6151)
- Build: the `-Ddist-mlx-tf-binary` help text and its missing-option message name the qualified Qwen4-enabled `mlx_tf` executable they need (#6392).
- Native Metal Qwen4: `TF_QWEN4_PROFILE=N` logs each layer part's GPU and host-encode milliseconds per decode token every N tokens. It is off by default and diagnostic only: the same kernels run in the same order.

- An experimental Xe2 build can load the official Qwen4-35B-A3B FP8 target with Engram and run its W8A16 expert projections, with the context capped at 65,536 tokens (`Qwen4Fp8ContextTooLarge` above it). (#6424).

- Release notes for 1.3.10 in docs/releases/1.3.10.md (#6384).

- GLM-5.3-Flash Metal: enable structured output and forced tool_choice on one Mac while keeping speed-up pairs refusing grammars (#6720). Thanks to @krunkosaurus.

- `vulkan_tf` Inkling-2: `VULKAN_TF_INK2_SLOTS` (1..16) keeps bounded per-session KV/drafter context slots that switch on the paged-KV pool, with startup admission against the device-local heap, `/v1/slots` and `/v1/slots/release`, and 503 when every slot is pinned (#6704). Thanks to @joshuaswarren.
- Linux Neural Engine: a `/dev/accel` ABI-2 backend alongside the macOS path — enumeration gated on the driver version, buffers mapped through the driver's own offset, program load deduped by digest, blocking execute, fixtures split under 600 lines; acceptance evidence is the contributor's ABI-2 host run (all 256 output lanes bit-exact against the fp64 oracle) (#6311). Thanks to @joshuaswarren.

## 1.3.10

- **Qwen4 Ultra:** the published `TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw` serves on Metal, CUDA, `vulkan_tf` (Windows, AMD Radeon) and `mlx_tf` with the same greedy tokens. Its TFQ experts use int8 activations only where a tensor is flagged for them; the release ships the pinned Apache-2.0 Qwen4 tokenizer the checkpoint lacks (#6286, #6287, #6338-#6371). Thanks to @aakaash9 for the CUDA and Metal Qwen4-35B-A3B work.

- cuda w4a8: smaller tiles of the int8 prompt GEMM where the 128x128 grid leaves SMs idle (TF_QWEN_INT8_TILES, default off) (#6098). Thanks to @jojomondag.

- core: add video request and result contract (P1-1) (#6305). Thanks to @devopsfortunato.

- Build: `zig build compile-kernels-all` compiles the registered CUDA images and assembled Metal libraries for every shipped GPU target without opening a GPU; per-entry compiler options and planted rejection controls are retained.

## 1.3.9

- Vulkan: split TFQ5 shader and weight-format modules while preserving the emitted shaders and public entry points (#6301).

- Qwen3.6-35B-A3B on M1 to M4 Macs: `--mtp-drafts N` drafts with the checkpoint's own MTP head; drafted replies equal plain ones, token for token. Thanks to @jd-psgi.

- Inkling 2 retains native reply handling with a custom chat template (#6062).

- Tests: the paced-read copy test replays a recorded memory gauge, so it passes on hosts with little free memory (#6029). Thanks to @joshuaswarren.

- Molmo3-4B has native host config and F32 tensor layout checks (#6292).

- `pull` and `start` name the path and the setting (HF_HUB_CACHE, HF_HOME or the default) when part of the model cache folder is a file, instead of a bare NotDir.

- macOS host checks: the qwen35 cache check's host module imports living (#6071). Thanks to @joshuaswarren.

- `--learn`: servers sharing one learned directory take turns writing it instead of tearing its index, and an index from another format version stops startup with its directory named and its files kept. Stop strings of emoji or CJK characters are now caught when a tokenizer spells them one byte per token.

- Request limits in `/v1/models` (`capabilities.limits`), the startup banner, and `serve --check-request FILE`, a dry run that answers with the server's exact refusal.

- Inkling 2 Small EXL3 on Metal: native serving with the lane engine, prompt-cache snapshots and multi-stream batching, with refusals before load. Thanks @trozzelle.

- Safetensors shards with malformed headers or tensor entries now return InvalidCheckpoint instead of crashing in the mlx and Vulkan loaders (#6101).

- **Qwen4-MoE (day 0):** recognize the official `qwen4_moe` config name as Flash Next for supported checkpoint layouts (#6263).

- Fixed integer overflow panics and out-of-bounds reads when decoding crafted images or packing patches with extreme dimensions (#6120).

- Malformed tokenizer.json files now return a clear error instead of panicking the loader in both the Vulkan and MLX engines (#6109).

- Pack-cache readers now reject file offsets and lengths whose checked sums would wrap u64 before forming buffer views (#6102).

- **Qwen4 (day 0):** released Qwen4 dense checkpoints are admitted: no lexical layers, the vision tower and MTP layers left unread, multi-axis RoPE keys accepted for text (plain RoPE exactly) (#6262).

- CI: compile fast CUDA family/living host test modules in debug, fix a test use-after-free in `cuda_prefix_fault_test.zig`, and deflake `message_starts_proof_test.zig` (#6236).

- hip tests: the inert lane fixtures hold the draft KV that facts() now reads (#6018). Thanks to @joshuaswarren.

- Refuse malformed model.safetensors.index.json files cleanly instead of panicking when opening mlx checkpoints (#6121).

- Speed up host CI by running `glm-index-emulate` on cooperative single-thread fibers, parallelizing assembled Metal linting, and compiling fast host unit tests in debug (#6242)

- Vulkan config loaders now reject routed-expert models whose per-token expert count is zero or exceeds the number of routed experts (#6138).

- GLM-5.3-Flash on CUDA: `TF_GLM_GRAPHS=1` (opt-in, set on every rank) replays verify windows, one stream's and several streams' shared ones, as CUDA graphs keyed on every host value their launches take, with the same replies as eager; windows under `TF_GLM_PROF`, with image rows or DFlash2's taps, and prompt chunks stay eager, and with it unset every pass runs eagerly as before (#2279, part of #1490). Thanks to @atakann.

- Fixed a server panic when request JSON numbers (top_k, max_tokens) exceed u32 range; out-of-range values are now clamped or skipped (#6117).

- CI: batch 300 ms keep-alive probes in `test-golden`, share Metal inventory and kernel-contract host test compiles, and consolidate serial `zig build` workflow steps (#6205).

- feat(hip): Inkling 2's short convolutions, rewind and router under named baselines (#5809). Thanks to @AbrahamCete.

- The concurrent benchmark now counts each distinct prompt and seed once per concurrency level in `--serial` summaries. One-stream rows no longer report mismatches or draft counts from other seeds (#6209).

- Metal: Qwen3.8-27B's startup memory warning counts reclaimable macOS pages and only suggests smaller settings when an estimate is below the current one; otherwise it says the settings fit and the pressure is elsewhere (#2886). Thanks to @garvrao80.

- mlx_tf: the largest source files except model.zig are split below 600 lines; code moves only.

- GLM-5.3-Flash on Metal: MTP embedding and preparation norms are fused, single-Mac greedy 4-bit/64 heads combine projection with argmax, and single-stream drafting reuses absorbed queries and indexer weights while preserving served tokens (#4254). Thanks to @gilby.

- `engines/vulkan_tf`: `server.zig` split into modules under 600 lines (moves only).

- CUDA: opt-in lossless ByteHinge embedding storage for Qwen3.8-27B NVFP4 (#6086). Thanks to @Maharajahu.

- DFlash: a drafter config that omits `num_target_layers` takes the admitted target's layer count instead of being refused.

- CI: cache stat-validated running-binary SHA-256 in file_identity, deduplicate test-host shards, and speed up dsv41/glm host gates (#6189)

- Tests: chat templates keep earlier turns' bytes when a turn is added, apart from each template's declared history edit (Qwen3.8, LFM2, Dory, GLM and others).

- Tests: drafted replies replayed from a kept state or handed back mid-reply never loop, stall or re-verify kept rows, on the MTP and DFlash2 paths.

- Inkling 2 Mini EXL3 on M5 Metal: with the default fast profile, prompts over 256 rows on checkpoints with 4-bit (K=4) expert layers give the right tokens again — the 2D-tiled and SLC prefill read K=4 trellis words on 8-bit instead of 16-bit boundaries and corrupted every reply (#6113, fixes #6112).

- Team Drift step 1: hand a kept prompt state to another session of the same model (#2349) (#5729). Thanks to @ThinkOffApp.

- CI: the perf golden-hash check reports on the PR's own status only, instead of also marking main's commit red.

- Tests: the GLM page-disk same-size rewrite test sets a later modification time explicitly, so it no longer flakes on Windows.

- CUDA (GB10): `TF_CUDA_CARVEOUT_SOURCE=daemon` takes the display carveout from a display-memory daemon that lends it in 2 MiB slices, for a box whose driver refuses a DRM dumb buffer; `drm` stays the default, nothing changes with the carveout off, and a daemon that does not answer, a refused claim or a bad key file stops the load with the cause named (#2762, closes #2747). Thanks to @bertholomus.

- CI: a performance receipt committed after the commit it measured passes when only `docs/receipts/` changed since.

- CI: compile-only CUDA/DeepSeek checks use debug mode, host shards deduplicate aggregate children, and `server_tests` runs across 4 parallel shards without 90s idle stalls (#6198).

- Ergo on Metal follows its reference's numerics: rotary cos and sin from fp64 trig rounded to fp32, the global layers' qk_scale and the router weights rounded to bf16, and the router normalised in the reference's order. Other models are unchanged.

- inkling2 cuda: Mini's prompt experts stage their inputs once a block, same bits (stacked on #5929 and #5912) (#5975). Thanks to @jschmied.

- `engines/vulkan_tf`: `gpu.zig` and `kernels_ergo.zig` split into files under 600 lines (moves only).

- `engines/vulkan_tf`: Ergo checkpoints whose config sets `global_attention_scale` to null now load (every published Ergo config does) instead of being refused.

- HIP: dense Qwen 3.5-family ModelOpt NVFP4 and FP8 checkpoints, refused before, load with their codes and E4M3 scales kept as stored (a group scale widens exactly to BF16 at read) and run on their own product kernels, whose rows have the same bits alone or in any round; a ModelOpt checkpoint is refused by name on an fp16 GPU, on more than one rank or with routed experts, and an FP8 weight holding a NaN code is refused at read (#2490). Thanks to @ElderOrb.

- Inkling 2 on CUDA reports no structured-output support and refuses a named or `required` `tool_choice` with a 400 before any prompt work, instead of a late 500 (#6132).

- Build: share one compiled test binary across filtered host test steps on the same unfiltered root module, removing 297 redundant compiles (#6184)

- qwen3_5 cuda: exact prompt attention for 49-1,536-row chunks that fills the card (TF_QWEN_PROMPT_COOP, default off) (#6095). Thanks to @jojomondag.

- Fixed the server's open-call detection to pick the last unclosed <tool_call> opener, so a stray unclosed opener earlier in a reply no longer hides a genuinely (#6124).

- DeepSeek V4.1: a host check for the R5-A loop adapter's sidecar (manifest, payloads, TP partition and resident memory at depths one and two) (#6170, carries #6149). Thanks to @francip.

- CI: skip Zig builds for non-Zig CI workflows and standalone Python tool PRs (#6169)

- qwen3-asr xpu: asr_gemv, the decode GEMV, bit-equal to asr_gemm at one row (stacked on #2255) (#4693). Thanks to @jschmied.

- Inkling 2 Mini on Metal: the prompt kernel keeps one set of sums in registers and skips the bias on far tiles (prefill 2,215 to 2,376 tok/s at 45K, same bits) (#4666). Thanks to @sethforprivacy.

- Inkling 2 Mini on CUDA: the prompt gate's down step computes each row's norms once instead of once per rank pair, with the same bytes; prompt processing is about 16% faster on a GB10 with the same tokens (#5929).

- Inkling 2 Mini EXL3 on Metal: faster prefill and decode with identical tokens (on-the-fly loop messages and relative bias, coalesced FP8 decode, wider SLC batching) and about 2 GB less scratch memory. Thanks @grantoverton.

- Tests: a host check fails any new code that opens an NCCL communicator without the shared-key rank proof, unless it is listed with its reason.

- ci: fix cache eviction spiral, add fast PR gate, local CI, and label-triggered checks (#6074).

- CI: speed up `tools/zig/env_names.py` environment-variable scanning (60s -> 9s, bit-identical output) (#6100).

- CUDA: Qwen 3.5, Gemma 4, Nemotron and Flash Next keep their saved prompt states through the shared state walk instead of a loop of their own; the copies and tokens are the same (#2392, part of #1293).

- Inkling 2 Mini on Metal: `TF_INKLING2_PREFILL_CHUNKS=1` (opt-in) skips logits for prompt chunks no token is drawn from and drops host waits the host does not need, about 1% less prompt time on long prompts with identical output text; default off.

- GLM load: `TF_LOAD_PREFETCH`'s readers take only a rank's contiguous part of an EXL3 checkpoint — its tile rows of each expert's `down_proj` trellis and its half of the scales — instead of every tensor whole; gate and up stay whole because their 8 KiB strided rows read 7.4x slower per byte than whole rows on the Spark's NVMe (#5455, refs #5256).

- GLM on CUDA: when every verification window in a step is sampled, the vocabulary is gathered once and every row is sampled together, with the same tokens (#4698).

- Qwen on CUDA with DFlash2: a bounded draft tree scores only the head rows it reads, about 8% faster on an RTX 5090 with tokens unchanged.

- Qwen 3.5: the looped Qwen3.8-27B adapter's sidecar and tensor headers are checked on load, including a scale that narrows to zero (#5876). Thanks to @philip-pentatonic.

- Inkling 2 Mini on Metal: the prompt kernel reads its key tiles from the cache on M5 (a round at 96K context 28.6 to 21.5 ms, a 45K prompt 1,892 to 2,078 tok/s) (#4645). Thanks to @sethforprivacy.

- Build: the host grammar checks reuse the target grammar library only when the CPU model and features match, so an AVX-512 build no longer crashes the checks on a host without it.

- Multi-machine clusters: a malformed membership message is dropped and logged instead of failing the bring-up, and an oversized control message is refused and released instead of stalling the link.

- Tests: random GLM replies agree whole and streamed, and clean calls stay calls (#6058). Thanks to @joshuaswarren.

- tests: the create-defaults guard walks zig/src for unlisted create sites (refs #5874) (#6032). Thanks to @joshuaswarren.

- Tests: the Inkling 2 Metal host tests build on Zig 0.17 again.

- Keyboard users can now Tab to an overflowing conversation transcript in Studio and scroll it with the keyboard, with a visible focus outline. Transcripts that fit add no tab stop (#6057).

- Contributing: the pull request template asks speedup PRs for a tools/perf_receipt.py receipt.

- CI: three host checks that pass on main run in the Linux test shards again, after sitting on an old exclusion list (#6017). Thanks to @joshuaswarren.

- Repository: the Ergo model's license text is no longer kept with the Vulkan engine's source; it travels with the checkpoint.

- Build: `zig build native` for CUDA fails with a clear message when it would embed no kernel images, instead of building a server that refuses every model (#6011). Thanks to @joshuaswarren.

- Tests: ERNIE 5.5 on CUDA gets a one-layer test of a latent MoE layer with mHC on synthetic weights, unsplit and on two ranks, against a float64 reference (#5854). Thanks to @Bizuayeu.

- Server: in a long GLM tool loop, an unclosed tool-call opener earlier in the reply no longer swallows a later complete call, which now reaches the client as a structured call (#6068, refs #6031). Thanks to @joshuaswarren.

- Two-Mac pair mode: a lost or stopped peer fails by name within seconds on both Macs (an idle loss in about 5 s), /health and /metrics report it, and the survivor stops cleanly; tokens unchanged.

- Handoff manifest: a zero dimension empties a layer's row wherever it is listed, so the same dimensions are accepted or refused independently of their order; a row that really wraps is still refused (#5979, refs #5844).

- CI: performance PRs can carry a receipt (mirrored A/B plus a greedy token hash with a planted control); a check verifies it, and a trusted follow-up compares the hashes with maintainer-held golden values.

- Server: a streamed GLM tool call's header is sent only after its whole envelope parses, so a malformed call can no longer reach the client as raw text after a header delta; non-streamed replies are unchanged (refs #6031).

- Flash Next on Metal: a patched kernel variant found again no longer takes run-arena memory, so the arena stays flat over long runs instead of growing about 3 MB a request; output is unchanged (#5857). Thanks to @mgoldwasser.

- Prompt cache: GLM on CUDA with shared KV pages can keep its prompt pages on disk per page (`TF_KV_PAGE_DISK=1`, off by default), keyed by checkpoint, profile, build and arithmetic; with the switch off nothing changes.

- Web: GET routes that run probes refuse cross-site callers like writes do, JSON bodies are capped (16 MiB; 256 MiB for custom suites), model strings and engine API keys are validated, and the diagnostic report redacts short secrets too.

- Tests: the link fuzz now mutates either side of the cluster exchange, and a new check pins the part alignment rule on its own (a two-unit span that starts off a 2-unit boundary is refused, one on it is taken) (#5932, refs #5844).

- vulkan_tf: the largest source files are split below 600 lines; code moves only.

- vulkan_tf: Ergo reads its published config field names and refuses a config missing one, or wider than the kernels hold, by the field's name.

- Inkling 2: the host arithmetic reference for attention follows the CUDA kernels' rounding points step by step; served output is unchanged (#4367).

- Inkling 2 Mini on CUDA: decode rounds run as captured CUDA graphs with the same kernels in the same order; decode is 5 to 10% faster on a GB10 with the same tokens (`TF_GRAPH_CACHE=0` turns it off).

- `engines/mlx_tf`: an Amazon Ergo config with more router experts or a larger top-k than the kernels hold is refused at load, and a TFQ weight range that would wrap is refused.

- GLM and MiniMax M3 on CUDA: sampling no longer writes the unused probability output, with the same tokens (#4665).

- Inkling 2 on Metal: one-row decode at 8K-64K context computes its attention states in parallel and folds them in a fixed order; tokens unchanged, one-stream decode at 16K up from 12 to 31 tok/s on M5 Ultra.

- Tests: the Inkling 2 Mini Metal gpu_tokens ring-boundary test runs the GPU flight path it checks again, with the drafted runs on their own backend (#5896, part of #5814).

- `engines/vulkan_tf`: serves Amazon Ergo, with TFQ trellis kernels for its mixed-rate MoE experts.

- `engines/mlx_tf`: serves Amazon Ergo on Apple Silicon, with TFQ trellis Metal kernels for its mixed-rate MoE experts.

- Desktop app: terminal, artifact, skill and provider-status reads need the operator role, terminal scrollback is read only within the session's own project, workspace listings no longer follow links out of the workspace or list blocked paths like `.git` and `.env`, the local TTS URL is checked when settings are saved, and refused window links are logged.

- Two-Mac pair mode with `TF_TP_HOST_SYNC=1`: short host waits poll briefly before they sleep, so paired decode is about 7% faster plain and 3% faster drafted on two M5 Ultras, with the same tokens; `TF_TP_STATS` prints where each exchange spends its time.

- CUDA GLM vision: glm_vis_qkv sums through the shared warp_sum, with identical machine code. Thanks @lxman.

- Inkling 2 Mini on CUDA: the expert plan before each MoE layer runs on one warp instead of one thread, writing the same bytes; prompt processing is about 13% faster on a GB10 with the same tokens (#5912).

- Qwen3-ASR: a WER/CER and one-stream throughput check over 40 public clips, and the 1.7B model's admission; serving is unchanged (#2250, part of #2105).

- TensorFold Web: `data/models.json` lists each model's support by backend and its measured runs, each number copied from a linked receipt and labelled per stream or as a steady-state total, with `models.schema.json` and a test that the receipts still carry the numbers; `web/models-preview` serves a supported-models page from that file, so a new number needs a commit and no site deploy (#3515). Thanks to @jayleaton.
- TensorFold Web: `data/models.json` lists each model's support by backend and its measured runs apart, each number copied from a linked receipt and labelled per stream or as a steady-state total, with `models.schema.json` and a test that the receipts still carry the numbers. `web/models-preview` serves a supported-models page from that file or its raw GitHub copy, so new numbers need a commit and no site deploy. Thanks to @jayleaton.
- Flash Next on Metal: requests with a grammar (a `"strict": true` tool, `response_format`, `guided_*`) now keep and resume the same prompt states as ordinary requests, so a repeated strict request no longer re-reads the whole conversation; replies are unchanged (#5982, fixes #5780).
- Tests: `test-create-defaults-host` also walks `zig/src` and fails on any `create` of a struct with defaults, declared in the same file or imported from one by name, whose init leaves one unset and isn't in its list, so a new site with the bug behind #5792 and #5873 fails at once (refs #5874).

- Inkling 2 Mini on CUDA: the row-dot prompt kernel stages its next tile during the sums; same bytes, prompt processing about 2.5% faster on GB10.

- Prompt-cache restores queued together reuse prefix blocks another restore has already read and checked, instead of reading the file again; output is unchanged.

- `tools/bench_concurrent.py --mixed` reports a steady concurrent decode rate only when every requested stream was measured and all of them share an output window, and says how long that window was (`steady_overlap_s`).

- Inkling 2 Mini on CUDA returns `logprobs` and `top_logprobs` for the first token and each verified row, from the same logits the token is drawn from; tokens are unchanged (#5210).

- Server: `POST /v1/prompt_cache/flush` now refuses a caller that may not flush before reading its body, so a refused request with a body over 64 KiB is closed unread. A tokenizer.json nested deeper than 900 levels now fails to load with `TokenizerNestingTooDeep` instead of exhausting memory or the stack; real tokenizers load as before.

- Lanes: a stream count whose shared rounds run over twice the load-time table takes its plain-price trial in its next two rounds instead of waiting for rounds 64 and 128, and a drafted point no drafted round has refreshed for a while stops pricing rows; drafting choices only, tokens unchanged (#4993). Thanks to @AbrahamCete.

- Lanes: a backend may say before a verify that a stream's next rows find no memory (`Backend.grow`); that stream ends with `length` and a message, and the round's other streams run on instead of the whole round failing. Qwen3.8-27B on Metal with `TF_QWEN27_METAL_KV_PAGES=1` says so when a slot's next rows find no KV page (#3378, part of #1293).

- Metal tensor parallel: opt-in `TF_TP_HOST_SYNC=1` exchanges through the CPU and shared events instead of GPU kernels spinning on peer-written flags, for macOS releases where those writes are not seen (#5943).

- `TENSORFOLD_PREFILL_POLICY=fcfs` keeps a backend's own prompt cut unless the backend declares chunk invariance, so the policy no longer changes output on Flash Next or Gemma 4 on CUDA.

- Two-Mac speed-up mode: a peer that goes silent or a GPU that stops signalling now fails by name instead of hanging, the server can still stop, and a GLM paired load that fails closes its link.

- `serve --confidential` refuses `BRAVE_SEARCH_API_KEY` in the environment, like the variables it already names, and on Windows checkpoint and cache paths of 260 characters or more now open through the `\\?\` long form instead of failing as file not found, as do new folders of 248 or more, the limit Windows applies before it needs a folder's short name, and relative paths whose full form passes the limit, which are made full before the length decides. The run guide says to pass API keys by file or environment on shared machines.

- Checkpoint loading: TFQ3 and TFQ5 files whose records partly share weight words, scales or row-block tables are refused at load, while exact shared copies still load; empty TFQ4 dense shards and MiniMax fc cuts that are not whole 64-input groups are refused too. Checkpoints that load give the same tokens as before.

- engines/mlx_tf: a standalone Apple Silicon Metal LLM and VLM engine with its own server, C API and Python package. Raw BF16 checkpoints load exactly as they are; pre-quantized MLX checkpoints are served as stored; `mlx_tf convert` writes TFQ by default.

- Inkling 2 Mini EXL3 on Metal: a prompt's tokens no longer depend on the Mac's prompt chunk size, so every Mac and both profiles give the same tokens; on Macs with 32 GB or more, prompts ending 64 rows or fewer past a 128-row block can give different tokens from 1.3.8's, now matching every other Mac. New `TF_INK_PROMPT_ROWS` (fast profile only) sets the chunk to 128, 512, 1024, 2048 or 4096 rows.

- Docs: the quantization format is named TFQ throughout (the quantization guide, two recipes and the 1.3.8 release document); command, flag and repository names are unchanged.

- Core: host-tested helpers that read a Hugging Face config.json into model shapes and dequantize Q8_0/Q4_0 blocks exactly, plus a GPU/RAM memory-budget calculator; nothing in serving uses them yet.

- Server: without API keys, the routes that wipe or rewrite stored state (DELETE `/v1/imprint`, `/v1/slide/graph`, `/v1/slide/facts`, `/v1/slide/fact/ID`, `/v1/recall` and `/v1/voices/NAME`, and POST `/v1/slide/consolidate`) answer only a direct loopback caller, as the prompt-cache flush does; anyone else gets 403 `loopback_only`. Servers with API keys keep their scope rules.

- Docs: `docs/releases/1.3.7.md` records what 1.3.7 fixed, improved and added, how to upgrade, which checks ran for it and what remains unverified.

- Docs: `docs/releases/1.3.8.md` records what 1.3.8 fixed, improved and added, how to upgrade, which checks ran for it and what remains unverified.

- Inkling 2 Mini on Metal: `TF_INK2_PROF=1` (off by default) logs wall and command-buffer GPU time every 64 decode steps, split by stage and by each visit's convolution, attention, MoE/MLP and router work, with commit, wait and host-read counts; disabled decoding keeps the original command buffer and dispatch sequence.

- TP bootstrap: rank 0 listens on the address the ranks reach it by instead of every interface; `TF_TP_LISTEN` overrides it.

- Qwen3.5 CUDA: a loop schedule no longer implies SenseNova's arithmetic; only a `sensenova_loop` config does. Thanks @philip-pentatonic (#5806).

- CUDA kernel contract: the GLM wide-expert fact-down cases simulate their fp32 sums, so gate 4 checks them.

- CUDA kernel contract: five launch-limit records match their live kernels again (nvcc 13.0).

- HIP: Inkling 2 logits, top-1 pick and bf16 conversion kernels under the kernel contract (HIP-DOT-Q4, HIP-SOFTCAP-Z, HIP-TOP1), sharing the served argmax comparison; not served yet. Thanks @AbrahamCete.

- ERNIE 5.5 CUDA tests: the DSA layer gate on synthetic weights, split across two ranks and unsplit. Thanks @Bizuayeu.

- CUDA kernels: ERNIE 5.5's router (`tf_ernie55_route`, in a new `ernie5_5_moe` image): a row's 512 experts scored from its two routers' logits as sigmoid(l0) + sigmoid(l1), the top 10 of score + bias by core's row select (ties to the lower id), and the picks' weights as their scores over their sum (at least 1e-20) times each expert's scale, the picks and weights core's combine takes; under the kernel contract against float64; nothing launches it yet, so served output is unchanged (#5368, part of #4926). Thanks to @Bizuayeu.

## 1.3.8

- Inkling 2 Mini EXL3 on Metal: `--parallel` lanes are capped to what the stream-state pool holds for short requests, so a 16 GB Mac at `--parallel 8` runs 5 lanes instead of failing extra streams with InklingStateFull; larger Macs keep every lane. Thanks @grantoverton.

- Qwen3.5-2B on Metal: the forward runs on a concurrent encoder with same-input launches fused and greedy tokens picked on the GPU, with identical output (`TF_QWEN35_METAL_SERIAL=1` restores the serial path).

- GigaChat 4: a host-only family package (config admission, FP8 and BF16 weight maps, layer plans, norm sites, memory floors) checked against the 708B release; the 37B checks run against a local copy of its headers. Thanks @rootsbymenda.

- Inkling 2 Mini on CUDA: prompt Q, K and V in 128 x 64 tiles with the same fmaf chains; with #5841, prompts run about 2.2x faster on a DGX Spark with identical tokens. Thanks @jschmied.

- Engines: every engine init made with `create` applies its struct's field defaults, so served paths no longer read uninitialised fields (Flash Next CUDA pocket row scales, Flash Next Metal penalties, Qwen3.8-27B saved-state spares, DeepSeek V4.1 boot check, GLM Metal round fence); a host test guards it.

- Qwen3.5 CUDA: a loop schedule no longer implies SenseNova's arithmetic; only a `sensenova_loop` config does. (#5891, from #5806). Thanks @philip-pentatonic.

- CUDA kernel contract: the GLM wide-expert fact-down cases simulate their fp32 sums, so gate 4 checks them (#5869).

- CUDA kernel contract: five launch-limit records match their live kernels again (nvcc 13.0) (#5862).

- ERNIE 5.5 CUDA tests: the DSA layer gate on synthetic weights, split across two ranks and unsplit (#5851). Thanks @Bizuayeu.

- Inkling 2 CUDA: bf16 row dots on prompt chunks of 129 rows or more take 32 x 16 tiles, with the same sums (#5841). Thanks @jschmied.

- Tests: the Inkling 2 Metal host tests compile again after the relative-bias reuse (#5872). Thanks @jishnuvenugopal.

- Multi-machine links: a peer's frames can no longer make a rank over-allocate or read past a layer (plan link, cluster exchange, KV handoff manifests), and a fuzz test covers every peer-frame decoder (#5840).

- HIP prompt attention tile (`tf_fa_paged_*`, `tf_fa_wide_*`): a row that meets a NaN attention score before any finite one now gives NaN, as float64 does, instead of 0 or a finite value. Replies change only where a NaN or infinity was already in the attention inputs (#5192, refs #1821). Thanks to @AbrahamCete.

- Tools: `pr_check.py` takes unchanged files' text from the base blobs instead of reading every file from disk, with the same findings; much faster on Windows (#5864). Thanks @Bizuayeu.

- Inkling 2 on Metal: decode runs its six attention projections as one dispatch over the six output segments, each row computed exactly as by its own projection; on an M3 Ultra Inkling 2 Mini decodes 3% faster at one stream and about 1% faster at four, with every token unchanged (#5005). Thanks to @gilby.

- Tests: the Metal limits contract resolves the Flash Next penalties launch instead of failing it as unknown (#5819). Thanks @jishnuvenugopal.

- CUDA (GLM vision): the q/k norm sums go through the shared `tf_common::warp_sum`, with the same machine code (#5852). Thanks @lxman.

- Hunyuan-4 Flash: native CUDA W8A16 serving on two and four GB10s (tensor parallel), with BF16 Engram rows through the shared lookup (#5634). Thanks @GrgaPalcic.

- Metal (Nemotron-3.5-Lightning): drafted output equals plain decoding again on M1 Macs; drafted verification runs the one-row attention plain decoding uses (#5827, fixes #5223).

- Diagnostics: `TF_EXPLAIN=1` logs which kernel or path each operation group took and why a faster one was not chosen (Qwen3.5 on CUDA and Metal, Inkling 2 on Metal); off by default (#5671).

- Loading: the checkpoint prefetch planner hands back an exact copy of its read spans, so its allocation no longer depends on the heap's layout (#5828). Thanks @Bizuayeu.

- CUDA (Windows): Flash Next INT4 kernels build with NVCC on Windows; the explicit instantiations carry the same qualifiers as their definitions (#5822). Thanks @Maharajahu.

- Inkling 2 Mini on Metal: full EXL3 trellis engine and DFlash2 stack (Refs #4475) (#5610). Thanks to @grantoverton.

- Kolibri-1: one real layer on Metal and CUDA is judged against the float64 reference within a stated bound, with planted faults that must go red (tests only; #5759). Thanks @jschmied.

- ERNIE 5.5: the HCA layer gate runs a whole HCA block on synthetic weights, the same bytes unsplit and on two ranks (#5794). Thanks @Bizuayeu.

- CUDA: SiTU activation rows (`tf_situ_rows`) in the core act_rows image, sharing one body with the MXFP4 experts, with the same output bits (#5817). Thanks @Bizuayeu.

- Quality suite: MMLU and long-context replies get 512 and 1024 tokens (were 32 and 48), so a thinking model that keeps its thinking on reaches an answer; the suite digest is now `cb6d38c977a7`, and the catalog keeps citing the earlier receipts until each checkpoint is run again (#5751). Thanks @joshuaswarren.

- Flash Next on CUDA: Living Weights lessons train again. A training pass's kept read-out had too little scratch since the prompt scratch was sized by use, so every lesson stopped at its first training pass with `UnexpectedTensor` and kept nothing; serving is unchanged (#5792).

- HIP: Inkling 2 dense bf16 projections under HIP-DOT-Q4, with their kernel contract; Inkling 2 HIP modules share one family module (#5797). Thanks @AbrahamCete.

- Inkling 2 CUDA: a Mini sliding layer runs its message attention once and its three roles' gates and mixes as one launch each, with the same output bits (#5745). Thanks @jschmied.

- CUDA: the opt-in two-stage Qwen prompt tile asks for two CTAs an SM (nvcc 13.3 gave it one on GB10), and a stages2 occupancy refusal fails that kernel alone instead of stopping the whole kernel contract (#5763, fixes #4951).

- Flash Next Metal: wide per-layer-embedding (PLE) row batches are read on the host worker threads, with the same output bits (#5758). Thanks @noskodev.

- ERNIE 5.5: synthetic weights for the layer gates, each tensor made from its name, with the same bytes from Zig and Python (#5578). Thanks @Bizuayeu.

- Inkling 2 CUDA: DFlash2 drafting, exact against plain decoding, with kernel-contract records and an opt-in per-round trace (TF_INK2_ROUND_TRACE) (#5762).

- Tests: the load-prefetch allocation-failure test refuses resizes, so it passes from a checkout at any path length (#5772). Thanks @Bizuayeu.

- Kolibri-1: scratch rows and sliding rings are sized from the serving context instead of a fixed 8,192-row grid, with the same output tokens (#5476). Thanks @jschmied.

- Inkling 2 Mini on Metal: each relative-bias value is computed once per visit and key with the same bits, and the series fixes the attention geometry it needs; output is unchanged (#5664).

- Inkling 2 Metal: FP8 weights decode through an exact LUT with UE8M0 scales, and wide rows run in parallel, with the same output bits (#4683). Thanks @gilby.

- MOSS-Image: runtime LoRAs chosen per request (`"loras"` in `POST /v1/images/generations`, up to 8, from `TF_LORA_DIR`) on top of the checkpoint's own bf16 weights through one exact path; nothing is merged, and requests without LoRAs are unchanged (#4732). Thanks to @ZackSample.

- Qwen3.5 CUDA: opt-in `TF_QWEN_LAZY_SAVE=1` keeps a saved prompt state's key/value rows in the cache that wrote them and copies them to the host only when needed, so resuming the same conversation copies far less (default off; #5765). Thanks @jojomondag.

- Tests: the Kolibri-1 CUDA layer tests (`kolibri-reference`, `kolibri-layers`) refuse an IDs fixture shorter than their cases read, and the float64 reference refuses a token ID past the vocabulary, each by name instead of reading past the buffer; nothing served changes (#5790).

- Tests: the prompt-cache borrowed-spill test waits on the write's completion instead of on scheduling, so it no longer flakes under load (#5750).

- Build: Windows host steps skip the WindowsApps python3 alias, so the Metal lint step runs there (#5749, fixes the Windows failure from #5691).

- HIP: Inkling 2 Mini's per-stream state and prompt snapshots on one HIP rank, saved and restored byte for byte (not yet used by serving; #5728). Thanks @AbrahamCete.

- Inkling 2 Mini on Metal: plain decode can pick its tokens on the GPU with TF_INK2_GPU_TOKENS=1 (default off); tokens are unchanged and decode is 2.5-5% faster from 510 to 16K tokens on an M5 Ultra (#5655).

- Inkling 2 CUDA: prompt snapshots persist through the kept-image disk store, with identity checks and safe fallback on bad images (#5731).

- inkling2 cuda: Mini streams share one cache allocation; one attention launch per group over all streams (#5696). Thanks to @jschmied.

- Web: the packaged page is rebuilt from the current web/ui sources (#5766).

- deepseek_v41: a kit with no paged _fused prints the paged contract cases as not run (#5741). Thanks to @Defilan.

- App: images returned by MCP tools stay in the conversation and reach the next model request, with trust labels and byte limits (#5740).

- GLM-5.3 on two GB10s: TP2 decode sums the ranks and applies hc_post inside the RoCE gather, and runs the shared expert beside the routed experts, with identical output (`TF_GLM_GATHER_POST=0`, `TF_GLM_SHARED_EXPERT=0` restore the old paths) (#5679).

- HIP kernels: Inkling 2's attention at each layer's own bias extent (256 and 128 rows beside Mini's 1,024), zero-padded, with exact extent checks; for tiny-inkling2-mini (#5499, part of #4265). Thanks to @AbrahamCete.

- cuda: select MT2 row-tile decode attention on 170-SM sm_120 cards too (RTX 5090) (#5733). Thanks to @jojomondag.

- Hexagon: a Gemma embedding-scale kernel for Qualcomm Hexagon V75 with a host fixture test and an on-DSP contract runner (`test-hexagon-scale-host`, `hexagon-kernel-contract`); not used by serving (#5607). Thanks @tgerighty.

- feat(hip): Inkling 2's routed experts under HIP-DOT-Q4, the HIP column's serial dot baseline (#4994). Thanks to @AbrahamCete.

- Prompt cache: the disk tier writes a page to SSD only on its second sighting and keeps recently read SSD pages in a RAM cache that empties below a free-memory floor; stored bytes are unchanged (#5681).

- GLM CUDA: a state pass that would not fit the index ring's remaining rows is refused with an error instead of writing past the ring into its neighbour; the rebase before the refusal still completes, and no reachable default-path step changes (#5395). Thanks to @BadAd84.

- App: MCP servers over Streamable HTTP, with encrypted endpoint-bound credentials and paginated tool discovery (#5739).

- Server: /v1/completions takes a suffix for fill-in-the-middle prompts; requests without a suffix are unchanged (#3528).

- Tooling: `zig build test-metal-lint-host` statically checks every assembled Metal library for threadgroup storage outside kernels, mixed-width kernel inputs and undefined calls, on any OS (#5691).

- GLM-5.3-Flash on CUDA: routed TFQ3 (TFPWv3 3/4/5-bit experts) checkpoints load and run at tensor-parallel 2 and 4 instead of failing with `UnsupportedQuant`; dense TFQ3 and TFQ4 TP layouts are refused by name, and TP1 TFQ3/TFQ4 dispatch is unchanged (#5558). Thanks to @aakaash9.

- Inkling 2 Mini: CUDA and Metal share one per-head kept-state walk for prompt-cache save and restore, and the DSpark lane host is shared with one tokenBytes; replies and speed are unchanged (#4724). Thanks @jschmied.

- Metal kernel contract: register the Llama QKV bias kernel and free the Qwen3.8-27B precision fixtures once (harness only; #5712).

- tokenizer: skip the stable prefix during Unicode normalization (#5621). Thanks to @khaine-dev.

- New engines/vulkan_tf: a standalone AMD Vulkan 1.2-1.4 LLM and VLM engine with a Zig SPIR-V compiler, GPU TFQ3 quantizer, C ABI, Python SDK and OpenAI-compatible server (#5711).

- Server: a Qwen Metal run with GLP steering no longer reports a known execution witness; the GLM two-host CUDA recipe passes a rank secret, and the run guide points to the current quick starts (#5663, refs #5177, #3624, #3626).

- Server: `/metrics` exports `tensorfold:request_prompt_tokens`, each finished request's prompt tokens (cached ones included) as a histogram under vLLM's name, on vLLM's 1-2-5 buckets up to 1M tokens, so dashboards that read vLLM's prompt-length histogram get a p50/p95 from TensorFold too (#5695). Thanks @wilfoa.

- HIP kernels: Inkling 2 Mini's loop (cross-pass message and the message gate's two halves) as a new `inkling2_loop` kernel group with its launcher and kernel-contract entries at Mini's and the tiny checkpoint's shapes; kernels only, nothing served uses them yet (#5012, part of #4274). Thanks to @AbrahamCete.

- deepseek_v41: CUDA decode attention runs a 24-head share's partial last head tile (#5480). Thanks to @Defilan.

- ERNIE 5.5 on CUDA: the output gate (z times bf16(sigmoid(g)) at the reference roundings) under the kernel contract; nothing serves it yet (#5538). Thanks to @Bizuayeu.

- Vulkan (opt-in, built with `-Dvulkan=true`): a native engine for dense Qwen3.5-2B (MLX 4-bit, group 64) on one GPU: greedy decoding, chunked prefill, the shared lane host and server, every new kernel under the kernel contract; sampling, drafts, tensor parallel and vision are refused (#1544 and #1990, landed with #5193; part of #1420). Thanks to @joshuaswarren.

- Vulkan: a dispatch records a barrier only when it conflicts with an earlier one, 2% to 20% less run time on a 13-inch M1 and a 16-inch M1 Max with the same logits (#2038). Thanks @joshuaswarren.

- The Vulkan engine records its dispatches into one command buffer and submits when 128 are waiting, or when the next upload, download or fill needs the queue, instead of one submission and fence wait per dispatch. Each pipeline holds a ring of 256 descriptor sets. No kernel changes, so the logits are byte-identical. On a 13-inch M1 with Qwen3.5-2B 4-bit and tiled projections, a run took 56.0% less time on a 24-token prompt, 42.0% less on a 256-token document and 30.1% less on a 1,024-token document. On a 16-inch M1 Max, it took 84.1%, 82.5% and 61.8% less time on those inputs; the 256-token cell was noisy. Receipts: [docs/receipts/vulkan-submit-batch-m1](docs/receipts/vulkan-submit-batch-m1/README.md) (#2016, landed with #5193). Thanks @joshuaswarren.

- Vulkan: qmm_q4_tile reads the 4-bit projection from 32-column tiles, 29% to 67% less run time on an M1 with the same logits (stacked on #1990) (#2015). Thanks to @joshuaswarren.

- Vulkan: Qwen3.5 prefills in 64-row chunks, cutting first-token time by 12.7% to 16.2% at 512 to 4,096 keys over five paired runs a size on an RTX 5060 Ti, with identical token IDs (#3401, refs #1420). Thanks to @joshuaswarren.

- Vulkan: the 4-bit tile kernel computes four rows and two columns of a prompt chunk per thread, cutting prompt run time on Apple M1 (Honeykrisp) with identical logits; it falls back to the previous tile when a grid exceeds the device limit (#2017). Thanks to @joshuaswarren.

- flashnext: decode FP8 PLE rows through a per-table BF16 LUT (#5631). Thanks to @kckylechen1.

- cuda: GLM glue and index warp reductions through tf_common (P3 of #4861) (#5694). Thanks to @devopsfortunato.

- xpu(tp): cyclic-ring staggered P2P AllGather with per-peer event waits (+38% TP=4 busbw) (#5686). Thanks to @supernovae.

- Kolibri-1: Metal against CUDA on the seeded checkpoints, every token and ordered route equal on the decisive cases (#5653). Thanks to @jschmied.

- DeepSeek-V4.1: three ranks' 24-head prefill shares run the padded 32-head core, checked under the kernel contract; serving still refuses three ranks (#5461, refs #2270). Thanks to @Defilan.

- Tools: `tools/bulk_openai.py` runs a JSONL file of requests against an OpenAI-style endpoint with bounded concurrency and safe resume, and `tools/bench_trace.py` replays seeded arrival schedules and judges TTFT, TPOT and end-to-end SLOs together (see docs/bulk-and-trace.md; #5659).

- Prompt cache: groundwork for an opt-in per-page disk tier (checked page-tier files, one root lock shared by writer and startup, crash-left temporary cleanup); nothing served uses it yet (#5689, part 1 of #5688).

- Inkling 2 Mini on Metal: `TF_INKLING2_BATCH_RESET=1` (opt-in) batches prompt-reset row copies and cached-attention reset launches, about 2.5% less prompt time on an M5 Ultra with identical output text; default off (#5690).

- Cortheon: Spanish research requests (including accented capitals) route to research, and small-context servers get a research budget sized to their window; the full-context planner text is unchanged (#5325). Thanks to @robertosantosx2.

- XPU: the FlashNext standalone runner builds again as well: it also gets its `device_id` import (#5685, thanks @supernovae).

- CI: pull requests run the Linux jobs; the Windows, macOS and second Linux test jobs run on main, nightly and on demand, where landing trains already cover those platforms (#5669).

- XPU: the Qwen3.8-27B runner builds again: it gets its `device_id` import (#5646, fixes #5629, thanks @devopsfortunato).
- GLM-5.3-Flash on CUDA, opt-in and off by default: `TF_GLM_DRAFT_NOISE` makes a sampled stream's DFlash2 draft pick follow the target's own keyed draw at each token's position, so more drafts survive verification; `TF_GLM_DRAFT_EDGE`, `TF_GLM_DRAFT_BETA` and `TF_GLM_DRAFT_CUTS` weight the selector's codebook term, set the drafts' chance temperature and choose the chain cut by the number of streams in a pass. Drafts only: replies are unchanged, and with every knob unset the picks, chances and rounds are exactly as before (#5734). Thanks to @BadAd84.

- Kolibri-1 on Metal, slice 1: core Metal blocks and a synthetic-checkpoint forward, checked by an exact token and route gate against a float64 reference; no served path changes yet (#5529). Thanks to @jschmied.

- Tests: the start-CLI Ctrl-C test for deferred downloads works when the test runner was started with SIGINT ignored (#5650).

- Tests: the Hunyuan-4 Flash NVFP4 weights host test asserts its expected BF16 rejection instead of printing it as a mismatch (#5649).

- CUDA: Flash Next's `FZ_` switches take exactly `0` or `1`, and malformed `TF_FLASHNEXT_*` settings are refused at startup by name with their accepted forms, before the loader takes a stream (#3512).

- Server: `--confidential` starts on macOS when the system's swap is encrypted, read from `vm.swapusage` in place of `mlockall`, which Darwin lacks, and refuses with a fixed message when it is off or unreadable (#5641, refs #5638). Thanks to @kotevcode.

- TFQ3: PWV3 tables declare absolute row signs; an unmarked GLM `nonmoe.tffpw` record over 16384 rows is now refused before upload, naming the record and how to re-encode it, instead of decoding with possibly wrong signs; other families and routed experts load as before (#5630). Thanks @jbrownfield for the report.

- Inkling 2 Mini on Metal: DFlash2 drafting now uses the shared adaptive draft-length rules (per-slot walk chances, fixed-block slack, copy-first and per-lane proposal clearing), so draft lengths follow each slot; drafted tokens match plain decoding (#5619, refs #3621). Thanks to @cwschroeder.

- Living Weights: with `--slide` and `--slide-forget`, the server counts how often each learned fact fires in successful requests and keeps the counts and pins in the folder; `POST /v1/slide/facts/ID/pin` pins or unpins a fact, and a lesson that finds the pocket full retires the least-used unpinned fact through the checked delete before it retries; without `--slide-forget` nothing new is counted or written (#2026).

- Qwen3.8-27B on CUDA with `--kv-cache fp8`: `TF_QWEN_DECODE_W2=1` (off by default) sends a decode window of 6 to 10 rows of one stream over a whole cache of at least 139,264 tokens through a warp-per-tile attention kernel with two blocks an SM, where MT2 is not taken; its partials are byte-identical to `tf_q35_attn_rows8_whole`'s, so tokens are unchanged (#5640, refs #5309). Thanks to @jojomondag.

- Qwen3.8-27B on CUDA with `--kv-cache fp8`: `TF_QWEN_PROMPT_SPLITK=1` (off by default) runs a prompt chunk of at most 64 rows through split passes that spread the cached keys over every SM, so a short turn after a long kept conversation reaches its first token sooner; outputs are byte-identical to the tile kernel's, and `TF_QWEN_PROMPT_SPLITK_VERIFY=1` checks every such chunk against it (#5507, refs #5309). Thanks to @jojomondag.

- App: the request log shows each request beside its reply, and a reply read from the log keeps its request and model (#5541, refs #3666). Thanks to @devopsfortunato.

- Server, Qwen3.5 and GLM: the three busiest 600-line sources (the start-CLI tests, Qwen3.5's CUDA engine launch wrappers, GLM's CUDA engine prompt pass) split into their own files, leaving room under the cap; no call site changes (#5583).

- Start: each platform's quick start is one command into managed `start --check`, and Windows now uses the managed start path instead of refusing it; no inference path changes (#5589, part of #3626).

- CUDA: the captured-kernel loaders, generic and DeepSeek-V4.1, refuse a spec by kernel name with `error.PdlMismatch` when its launch `pdl` disagrees with its `PDL` constant (a spec with no `PDL` constant may launch only without PDL, and a malformed one is refused), checking every spec before any module loads; matching specs load and launch as before (#2899, refs #2715).

- Metal: opt-in GLP additive control vectors for Qwen3.8-27B through `--glp FILE` and `--glp-alpha`, in the GLP format of the `weightless` project; startup reports the escaped filename, the file's SHA-256 and that replies are steered, other modes and malformed files are refused, saved conversation states carry the file hash and strength in their identity, and output is unchanged without `--glp` (#1835, fixes #1834). Thanks @BlivionIaG.

- Metal contracts, Qwen3.5 CUDA drafts and Qwen27 lanes: four more busy 600-line sources split into their own files, leaving room under the cap; no call site changes (#5595).

- Inkling 2 Small EXL3 on Metal: the non-looped 48-layer forward, its Metal ops with kernel-contract gates and launch-limit records, and disk-pack loader and oracle tests; Inkling 2 Mini is unchanged (#5105). Thanks to @trozzelle.

- Qwen3.8-27B on Metal: prompt-attention threadgroups whose keys all lie past the causal edge write empty partials and return before any barrier, and other chunks stop their key loop at that row's last 32-key tile, so a prompt pass stops reading keys every row masks out; partials, mixer bytes and outputs match the old kernels' (#2926).

- Qwen3.5 on CUDA: DFlash2 drafting with ModelOpt `.ql` heads splits a hold of 18 or more streams into frames under the fused 256-row limit, so those streams get drafts instead of a refusal; drafted tokens match plain decoding (#4682). Thanks to @devopsfortunato.

- Hunyuan-4 Flash CUDA gains paged sparse-indexer kernels with causal selection, exact pooled-score paging contracts and 43 planted controls (#5095). Thanks to @GrgaPalcic.

- Server: a list of strings in `chat_template_kwargs.hidden_tools` now reaches the chat template as `hidden_tools`, so a template that filters its tool block by it shows only the chosen schemas; templates that do not read it render as before (#5537). Thanks to @hieulengoc.

- Server: `POST /v1/audio/speech` accepts `speed` absent, `null` or `1` and sends the same audio as before, where it used to refuse any `speed`; with the new `--speech-speed` flag (off by default), a `speed` from 0.25 to 4 stretches the finished take to its length divided by `speed` with its pitch kept, and a streamed reply takes speed 1 only (#3137).

- Server: under `--confidential`, every key's Responses API calls are stateless, so no reply is kept for a later read (#5186). Thanks to @kotevcode.

- Inkling 2 Mini on CUDA: opt-in batched DSpark drafts with `--drafter` (the checkpoint's bundled MTP head, up to four draft streams per verify); without `--drafter` served output is unchanged (#5346). Thanks to @plotarmordev.

- Tests: three 600-line test files (pull containment, request journal, Inkling 2 ModelOpt contract fixture) split under the cap; test names and production code unchanged (#5600).

- Prompt cache: each finished request's done line names why its prompt resumed no further (`cache=<reason>` of 18, with `at=<N> lost=<L>`), and /metrics adds `tensorfold:prompt_cache_lookups_total{reason}` and `tensorfold:prompt_cache_lost_tokens_total{reason}`; opt-in `TF_CACHE_WHY=1` also adds `tensorfold.prompt_cache` to each reply, off by default because the reason is measured against every client's kept prompts, so it suits a single-user server. The paged radix store and DeepSeek-V4.1's session store follow in step 2 (#3703, for #3686).

- Tests: `metal_limits.zig`'s family resolver arms move into `metal_family_limits.zig` to stay under the 600-line cap; every launch resolves as before (#5571).

- Metal Qwen3.8-27B: `TF_METAL4=1` now also sends the Qwen3.8-27B decode round (target verify and DFlash2 draft) through Metal 4 command buffers and argument tables on macOS 26, with the same kernels in the same order (#4563).

- Tests: `zig build test-metal-compile` now runs in pull-request macOS CI and compiles every runtime Metal source with its loader's options and defines; exact host provenance rejects unregistered exports, wrong compiler options or altered prefixes, with a planted duplicate-attribute compiler failure (#5347, refs #4593).

- Hunyuan-4 Flash CUDA gains paged absorbed MLA and C1/C2 kernels with exact paging/indexed-list contracts and five-SM launch records (#5109). Thanks to @GrgaPalcic.

- Tests: the Qwen27 mixed-input Metal byte checks now run their 2,048-row cases on GPUs without tensor units too (#5587, fixes #2940).

- Server: `--confidential` refuses image, video and PDF input and loads libraries only from the engine's folder, system folders or listed CUDA names (#5344, part of #5176). Thanks to @kotevcode.

- Qwen3.5 on CUDA can select BF16 input-embedding residency for ModelOpt and compressed-tensors NVFP4 checkpoints; `auto` uses host rows when device-memory admission requires them, while `device` and `host` request explicit placement (#5052, for #4942). Thanks to @tacosta.

- Platform: `environment.zig`'s settings table moves its DeepSeek V4.1 rows into `environment_dsv41_rules.zig` to stay under the 600-line cap; every setting, default and refusal is unchanged (#5568).

- Tests: the Inkling 2 Router kernel-contract gate's baseline now uses the compact per-expert item offsets the Router writes, so the gate passes on main; test-only (#5565). Thanks to @jschmied.

- Docs: the Qwen3.8-27B recipe notes `TF_DSPINE_WINDOW=4096` as an optional setting for agent work on the measured sm_120 card, with RTX 5090 results by text kind as the caveat; the checkpoint's own window stays the default (#5544, thanks @jojomondag).

- Sampling: host draws through `gpu_rule.sample` and `gpu_full.plan`, which serve streams that share a round, keep their `top_k` and `top_p` candidates with a bounded heap or a selection instead of sorting every logit in the row, and every draw keeps its token (#3455, fixes #3396).

- Tests: ERNIE 5.5's window-merge host test frees its token buffer when the count buffer's allocation fails (#5535, thanks @Bizuayeu).

- Qwen3.8-27B on Metal: `TF_Q27_PHASE_TRACE` (off by default) writes one timing line per drafted round, with Metal command-buffer times around verify, drafter head and pick, for profiling; output is unchanged (#5171).

- Serve: with `--execution-witness` and `--confidential`, the witness snapshot and each reply's binding carry `"confidential": true` and the preparation hash binds the flag; witnesses without `--confidential` are unchanged (#5187, thanks @kotevcode).

- `tools/bench_cache_agents.py run --trace agent_edits` replays agent conversations after a history edit: at the midpoint each conversation's first user message is rewritten and its history regrown (#5450, thanks @devopsfortunato).

- MiniMax-H3-Image on Metal: edits run end to end with TensorFold's own tools: Qwen3-VL's vision tower takes opt-in DeepStack taps, and `tf-h3-image-vision` reads a reference image and writes its prompt rows and DeepStack features; Qwen 3.5 checkpoints load exactly as before (#2810).

- Metal: the bf16 SiLU and the tanh GELU's inner term come from one shader source shared by the core, Qwen vision, Gemma 4 vision and Llama glue kernels; outputs are unchanged (#5204, thanks @jschmied).

- Reports: the serving line, `/v1/load` and `/stats` now show the draft model's KV cache size, dtype and scope next to the target's, for every family with a drafter or MTP head (#4538).

- Qwen 3.5 on CUDA: SenseNova-Loop-9B (`sensenova_loop`) serves in BF16, text only, on the looped schedule (physical layers 0-3, 4-27 twice, 28-31) with its mHC stream routing, one copy of the weights and a cache slot per execution; drafts, vision, pipeline stages and tensor parallel are refused for it, and other Qwen checkpoints run as before (#3723, refs #3717). Thanks to @Maxrio9.
- Docs: `docs/environment-names.md` lists `TF_CUDA_QWEN_PROMPT_STAGES2` and `TF_Q27_METAL4`, so the environment-names check passes on main again (#5575).

- Tokenizer: `o200k` and Inkling 2 ByteLevel-BPE tokenizers use a streaming pre-tokenizer, a reusable BPE and a deterministic parallel encode in place of the generic regex path; tokens are bit-for-bit the same as the generic path (#5495, thanks @BlivionIaG).

- Inkling 2 Mini: `--thinking-budget` and `thinking.budget_tokens` now close thinking at the budget and the model goes on to answer; with no budget, replies are unchanged (#5402, fixes #5362). Thanks @fcossutta for the report.

- Tests: the CUDA execution-witness test rewrites its cubin with a different size, so it no longer depends on two writes landing in different timestamp ticks (#5522).

- Server: under `--confidential`, errors and log lines carry fixed messages, allowed codes and a request id, never request text (#5348, part of #5176). Thanks to @kotevcode.

- Flash Next CUDA: the rows store sizes its staging permit from the served window instead of a fixed 1 GiB, so kept states past about 31K tokens are no longer skipped with `StagingFull` (#5501, thanks @shantanugoel).

- Inkling 2 on CUDA: an EXL3 launch that runs a layer's five input projections (q, gate, r, k and v) as one rotation and one linear launch, each member computed exactly as by its own launch, passes gates 1 to 4 of the kernel contract with planted controls; nothing serves it yet (#4874, refs #3476). Thanks to @ajensenwaud.

- Qwen3.8-27B-class Metal: the startup memory margin is an eighth of the Metal working set (1-8 GiB) instead of a fixed 8 GiB, and a prompt frame that cannot fit 512 rows steps down to 128, so 16 GB and 24 GB Macs can serve the 4-bit 9B; Macs with a working set of 64 GiB or more keep the 8 GiB margin (#4158, thanks @jayleaton).

- App: models downloaded through the app stay in the list on engine 1.3.0 and later (the parser reads `startup budget:`), and drafter-only checkpoints are hidden from the model picker (#4939, fixes #4407; thanks @devopsfortunato).

- CUDA on GB10: `TF_CUDA_QWEN_PROMPT_STAGES2=1` runs two dense-Qwen 4-bit prompt projections as a two-stage kernel, 2.0-2.6% faster prompts in A/B runs on two separate GB10s (the two projections 17-19% faster in the PR's profile), tokens unchanged; off by default (#5352).

- Flash Next on CUDA: TFQ3 host-dequantized BF16 slices are freed with the two-byte alignment they were allocated with (#5467, fixes #5459, thanks @devopsfortunato).

- GLM CUDA: `--prompt-cache-disk` (and `--learn-conversations`) now keeps full GLM-5.3 conversation states on disk; the image reads the latent row width, pool size and which caches keep index keys from the state, so GLM-5.3-Flash images are unchanged (#5432, thanks @bjornmonnens).

- App: the room's Final readiness panel now shows the moderator's final-gate verdict, so it can no longer show all green while the room has not reached FINAL (#5433, thanks @devopsfortunato).

- CLI: a failed first reply from `tensorfold start` reports the server's refusal text reliably on a loaded machine, with a 30-second bound so unattended runs never hang (#5379).

- Multi-GPU groups: every rank connection (the `fabric/tp` bootstrap, GLM's and Nemotron's liveness lines, the HIP link and the Flash Next pair) proves a shared key with a fresh nonce and an HMAC before its first byte, and a connection that fails is closed without stopping the group; ranks on more than one host need the key from `TF_RANK_SECRET_FILE` or `--rank-secret` (#3041).

- Qwen3.8-27B on Metal (M5): decode and verify rounds take `out_proj`'s group sums from the GDN post and attention merge kernels that write its input, instead of a separate `tf_lane_sums` launch, with the same bits (#2944, closes #2931).

- CUDA ERNIE 5.5: the mHC pre step (a row's mixes, Sinkhorn and the collapse's RMSNorm) runs under the kernel contract with planted controls; serving is unchanged (#5301, thanks @Bizuayeu).

- Desktop setup names each installed model's Use action, shows one Continue once connected, preserves focus when readiness replaces the inline Continue, and makes the Connected status legible (#4826) Thanks @taylorarndt for the report.

- Add an off-by-default **Completion sound** preference for focused replies, independent of background notifications and compatible with existing consumers. (#4828) Thanks @taylorarndt for the report.

- CUDA kernel contract: on sm_120 and sm_121 the grouped EXL3 baseline controls (`tf_ctl_exl3_grouped_old_*`, main's loop that gate 3 holds the load-ahead kernels to) work out each lane's word indices once, before the k loop, so nvcc 13.3 gives `contract_controls` one form between identical compiles; the served images are unchanged (#5262, refs #5123). Thanks to @Bizuayeu.

- TFQ3: Flash Next, GLM and the other TFQ3 readers share one copy of the format's span, overlap and packed-size arithmetic in `core/tfq3_format.zig` (format move, piece 2); results and refusals are unchanged (#5341). Thanks @jschmied.

- `tensorfold log` recognises request-log records by the fields each shape must carry instead of by field count, so a record with an extra field no longer splits a request and its reply into two rows (#5492, thanks @devopsfortunato).

- Metal: the DFlash2 drafters' RMS norm rows and Nemotron's group norm come from one kernel body each instead of repeated copies; generated kernels and served output are unchanged (#5313, part of #2251). Thanks to @jschmied.

- Tests: the rows regular-file test no longer shares a temporary path with the block-file test, which made it fail on Windows about one run in three (#5505).

- Flash Next on CUDA with paged KV (`TF_FLASHNEXT_KV_PAGES`) no longer reserves pool snapshot slots it never uses, so the prompt cache keeps its whole budget (#5502, thanks @shantanugoel).

- DeepSeek-V4.1 on CUDA: with slot drafts, every pass's DSpark statics staging region starts int64-aligned, so 13 or 14 live requests at 16 slots no longer stop both ranks with `incorrect alignment`; with 12 or fewer live requests nothing moves (#3446). Thanks to @jayleaton.

- CUDA kernels: ERNIE 5.5's DSA key lists (`tf_ernie55_window_merge`, in a new `ernie5_5_index` image): each row's indexer top-k picks, then its 128-position sliding window, with the row's count, as the sparse MLA reads them; under the kernel contract against the host's lists; nothing launches it yet, so served output is unchanged (#5211, part of #4926). Thanks to @Bizuayeu.

- CUDA: Qwen with `--kv-cache fp8` gives the same tokens with the default `TF_QWEN_PDL` on as with it off; the FP8 RoPE kernel no longer starts before its head norms finish (#PR, fixes #5308). Thanks to @jojomondag for the report.

- DeepSeek-V4.1 on CUDA: `tf-dsv41 follow` and `tf-dsv41 generate` catch SIGTERM and SIGINT once the model has loaded and take the fail-fast path, so the stopped rank aborts its own collectives, every rank gets the reason and exits with code 70; a second stop signal takes the default action (#3232).

- DeepSeek V4.1 on CUDA: in replay prefill, the decoder pass's mHC boundaries over a short tail (16 rows or fewer) write the second streams buffer instead of the streams in place, so a short prompt's reply no longer depends on which kernel block runs first; longer tails take the same path as before (#3630, refs #2715). Thanks to @BadAd84.

- Server: a streamed chat, completion or Responses request with `return_progress: true` receives `tensorfold.progress` counts (prompt tokens done, total and cached) while its prompt pass runs, before the first token; off by default, and a stream without it is byte for byte what it was (#3216).

- Docs: `docs/environment-names.md` lists `TF_Q27_FLAT_GLUE`, `TF_Q27_QK` and `TF_CUDA_PREFILL_TRACE`, so the environment-names check passes on main again (#5513).

- Build: the module walker matches source paths with either slash, so native Windows builds give `cli.zig` its `flashnext_memory` import again and `compile-native-cuda-windows` builds (#5511).

- Qwen3.8-27B on Metal (M5, fused attention plans): the norm and RoPE dispatch, as `q27_qk_cache_rope`, writes rotated K and V straight into the KV cache (contiguous and paged) and Q into the packed `qa` buffer, padding slots included, so the intermediate barrier and the separate append and pack dispatches go; other chips and unfused plans keep the single `q27_qk_norm_rope` dispatch, and on an M5 Ultra every cache row and `qa` byte and the served replies match the previous path (#2960, part of #2940).

- Server: a reply can continue the conversation's final assistant message, so a client can start it with `{` for JSON or with an answer's first words. `/v1/messages` now continues a trailing assistant message as Messages' prefill does, where it opened a new turn before, and `/v1/chat/completions` does so with `"continue_final_message": true`. The response holds only the continuation and usage counts the prefill. A request that turns thinking on itself, trailing whitespace on Messages, tool calls and a template that rewrites the message get HTTP 400 by name; with thinking on only by the server's default, the continuation runs with thinking off (#3548).

- Qwen3.5 and Qwen3.8 (including the 27B) on CUDA: a full load now refuses a checkpoint with tensors the engine never binds, naming the first five; MTP, vision and tied-head tensors are scoped so they never count (#4577).

- Server: `--confidential` refuses existing Linux tracers and, where whole-process locking is supported, locks current and future process memory against swap or refuses startup; on macOS, which lacks this locking, the encrypted-swap check stands in for it (#5417).

- HIP, Qwen 3.5 and Nemotron on one GPU: long prompt chunks keep the next layer queued while they poll for a cancel, rather than draining the GPU at every layer; tokens unchanged, and a cancel still drains before the pass ends (#4887).

- Qwen3.5 on CUDA: MTP admission charges the target tap ring once per stream, and native inference reserves only its 64-row recurrent log unless slide learning needs rollback snapshots, so the admission bound matches what the engine allocates (#5220, fixes #5134). Thanks to @tacosta for the report.

- Metal: Inkling 2 with a DFlash 2 drafter now saves and restores the drafter's lane state in the prompt cache, so warm cache hits restore the drafter alongside the target (#5032, thanks @gilby).

- `tensorfold info --hexagon FILE.gguf` checks a Gemma 4 E4B IT Q4_0 GGUF export against the Hexagon layout (architecture, text geometry and all 666 tensors) without the Qualcomm SDK; a match reports device execution as unverified, and a mismatch names the reason and exits with status 2 (#5475, thanks @tgerighty).

- Qwen3.8-27B on Metal: Q and K head norm and RoPE run as one `q27_qk_norm_rope` dispatch instead of two head-norm launches, the barrier between them and two RoPE launches, on every chip and pass, keys-only prompt tails included; on an M5 Ultra every cache row and `qa` byte and the served replies match the previous path (#2955, part of #2940).

- CUDA: drafted Qwen3.8-27B now sends a draft hold with any wide stream through the full head in one pass by default, winning back the 1.3.7 loss at 4 greedy streams (+2.3% to +3.1% on two GB10s) with identical tokens; `TF_QWEN_DRAFT_FULL_HEAD=0` restores the split path (#5490, fixes #4439).

- CUDA: `TF_CUDA_PREFILL_TRACE=1` (off by default) writes a cold-prefill stage ledger: prompt chunks and graph replay, drafter upload and trailing absorb, host syncs and copies, cache publication and memory peaks, fresh or resumed; with it unset nothing on the serving path changes (#5279).

- Nemotron 3.5 Super on CUDA at TP=2: the expert rank runs a window's shared expert on a side stream beside its routed experts, with the same plans and kernels, so tokens are unchanged (#4886).

- Qwen 3.5/3.6/3.8 on CUDA with MTP drafts: cold prompt chunks that end before the MTP head's first tapped row skip the last layer's unread rows and the head, as chunks without taps already did; tokens unchanged (#4882).

- CLI: `tensorfold tfq3 MODEL` pulls, converts and inspects TFQ3 checkpoints for the dedicated families and any Safetensors architecture, encoding natively in Zig when the external `tfq3` GPU binary is not installed; serving paths are unchanged (#5018).

- Server: `serve --confidential` disables prompt retention without requesting checkpoint slots and omits generated OCR text from error logs; CUDA families that keep no prompts accept a zero cache budget (#5426).

- Tools: the environment-names check passes again after #5408: `LD_AUDIT` and `LD_PRELOAD` are recognised as the prefixes `--confidential` refuses instead of names read nowhere; no engine code changes (#5477). Thanks to @kotevcode.

- Desktop: a ready attachment can start a local or remote conversation without typed text, and folder guidance clears after a successful selection or launch (#4836). Thanks @taylorarndt for the report.

- Inkling 2 Mini on HIP (groundwork, not yet served): CUDA's text-weight loader becomes generic, so one HIP rank can load the text weights through it; CUDA's loading is unchanged (#5031, part of #4274). Thanks to @AbrahamCete.

- Server: preserve a tool reply's real finish reason and identify completed calls at the token limit, so session benchmarks never answer an open-envelope call even when its arguments are valid JSON (#4830)

- Core: a chat template's content.N index counts only the code points up to the requested index instead of the whole string; rendered text and token ids are unchanged (#5396). Thanks to @BadAd84.

- Tests: the CUDA kernel-contract runner takes opt-in `--jobs N` and `--shard I/N`; four jobs run the served suites in 1:11:50 against 3:17:59 one at a time, with identical summaries (#3093). Thanks to @BlivionIaG.

- Tests: the lane host explore test's replay holds under load: once every request sent has ended, the test thread sends the next only once a whole engine turn has run after the one that ended the last (turns counted through the host's activity scope), so each send meets no prompt visit and lands at the same point on every run (#5386, fixes #5367). Thanks to @Bizuayeu.

- Vulkan: the remaining per-step, prefill, greedy readback and state-reset queue submissions are batched, with no shader changes and the same logits and token IDs: 3.0% to 8.4% less run time on a 16-inch M1 Max and 25.1% to 30.5% on an RTX 5060 Ti (#5193, part of #1420). Thanks to @joshuaswarren.

- Server: `"kept_probs": true` on `/v1/chat/completions` (with `logprobs: true`) and `/v1/completions` (with a `logprobs` count) adds a `kept_probs` list for each reply token: the tokens left after temperature, `top_k`, `top_p` and `min_p`, renormalized to sum to 1; a sampled request needs `top_k` from 1 to 20, and a nonzero `presence_penalty` or `frequency_penalty` or a grammar returns HTTP 400; the reply's tokens and every other field are the same with the option on or off (#3207, fixes #3182).

- Qwen3.8-27B on Metal: an external drafter's feature reader returns rows retained for its own stream instead of a view into the shared tap buffer, so a parked stream no longer reads another stream's newer rows (#5238, refs #2496).

- Desktop: controls expose their visible names, and Settings exposes its navigation state, to assistive technology (#4825) Thanks @taylorarndt for the report.

- Desktop setup's first-chat starter prompts are optional toggle buttons, and the first draft starts empty (#4817). Thanks @taylorarndt for the report.

- Core: a stream whose setup fails after its reply grammar is built (out of memory) now frees the grammar and its matcher instead of leaking them (#5448). Thanks to @kelchm.

- GLM on CUDA: the DFlash2 draft selector skips candidate ids outside the vocabulary and treats an invalid anchor as token 0 instead of reading past the table; in-range drafts are unchanged (#5449). Thanks to @kelchm.

- Kolibri 1.1: the cache-cap comments now say K and V are rounded to NVFP4 as the reference does, not kept in bf16; comments only (#5445). Thanks to @jschmied.

- CUDA kernels: the MXFP4 experts' SiTU up (`tf_mxfp4_experts_up_situ` and `tf_mxfp4_experts_prompt_up_situ`, in the `experts_mxfp4` image): an expert's gate and up matrices read as stored, each sum rounded to bf16, then ERNIE 5.5's SiTU (beta tanh(g/beta) sigmoid(g) times linear beta tanh(u/linear beta), at 4 and 25) into bf16 rows, from a new `situ` epilogue in `experts.cuh`; under the kernel contract against float64; the four downs' SASS is unchanged and nothing serves through the up yet (#5385, part of #4926). Thanks to @Bizuayeu.
- The New Project Folder row keeps **Browse** on one line while the folder input shrinks. (#4824) Thanks @jamesadcock for the report.

- Inkling 2 CUDA gains grouped-expert and vision kernels, shared core attention/gamma operations, explicit orientation handling and exact arithmetic comparisons (#4127). Thanks to @ajensenwaud.

- Docs: the CUDA SASS-identity recipe's 13.3.73 router-tiles counts are PTX forms; the forms that kept the common register count gave the common image, which changed in 1 of 100 `compute_80` and 0 of 50 `compute_86` compiles, and the three records notes that cited the PTX counts point to the recipe (#5274, refs #5157). Thanks to @Bizuayeu.

- Metal: the Qwen4 QSA, Flash Next hybrid HC and Qwen4 PLE source rewrites validate threadgroup reservations across the whole original declaration and refuse conflicts and duplicates; generated shader bytes are unchanged (#5441).
- HIP: Inkling 2 Mini's HIP family refuses the serve options it does not support before any load, with host tests; nothing serves Inkling 2 Mini on HIP yet (#5034). Thanks to @AbrahamCete.

- Tests: the prompt-imprint key-index test starts from an empty temporary directory, so a run interrupted on Windows (which reuses process IDs) no longer leaves a later run a stale starting state (#5406).

- CLI: `tensorfold log` also reads the request log `TENSORFOLD_REQUEST_LOG` writes: `list`, `show ID`, `follow` and `--json` show each reply beside its request, and a bare body is numbered by reader order, never keyed by fields inside it (#5246, refs #3666). Thanks to @devopsfortunato.

- Server: `--confidential` also refuses every dynamic-loader control that changes which library loads (each `LD_*` variable and `GLIBC_TUNABLES` on Linux, the `DYLD_*` set on macOS) and accelerator plugin and kernel library paths, even when set empty (#5408).
- Inkling 2 Mini: different requests on one server get different tool-call IDs, and whole and streamed replies agree; generated tokens are unchanged (#5401, fixes #5361). Thanks to @fcossutta for the report.
- Flash Next on Metal: the rows-store staging permit is sized from the served window's whole state, so conversation and spill saves past 1 GiB are kept and a later turn resumes from disk instead of prefilling again (#5400, fixes #5371). Thanks @cwschroeder.
- TFQ3: CUDA prompt projections use a tiled BM=64, BN=128 prefill kernel (Qwen3.8-27B-TFQ3 prefill about 3.2x faster on a GB10); TFQ3 pack sections are checked with XXH64 at load; Inkling 2 TFQ3 routed experts load on CUDA and Metal with softcapped SwiGLU; and GLM `--keep-nonmoe-bf16` loads BF16 or block-FP8 non-MoE weights on CUDA (#5350).

- TFQ4: native PWV4/TFP4 checkpoints (2.00 and 2.25 bits per weight, E8P codebooks) and hybrid TFPW MoE layers that mix 2- to 5-bit experts load and run on CUDA and Metal; pure TFQ3 checkpoints take the paths they took before (#5442).

- TFQ5: PWV5/TFP5 trellis checkpoints (1.5 to 5.0 bits per weight, uniform or mixed per 128-row block) serve on Metal and CUDA for dense Llama and Qwen2 (Metal) and Qwen3.5/3.8 (CUDA, with DFlash2), and for Inkling 2, GLM and Flash Next MoE, with 128-aligned tensor-parallel sharding at 2, 4 and 8 ranks; `tensorfold pull --tfq5` fetches a profile with XXH64 checks (#5632, #5636).

- Tests: a config and a metadata-only model header for the tiny Inkling 2 Mini test checkpoint (`hf-internal-testing/tiny-inkling2-mini`), with host tests for parsing, the weight map and the 30-visit plan (#5369). Thanks @AbrahamCete.

- Build: 80 lines of CUDA host-test registrations move from `zig/build/cuda.zig` to `zig/build/cuda_host_more.zig`, unchanged, so the file stays under the line cap; every build step and dependency is the same (#5416).

- GLM tests: the shared-window check sizes its comparison buffers and per-stream arrays from the engine's window_rows instead of a literal row count, so a stream bringing more rows into a shared verify is reported rather than written past the arrays (#5394). Thanks to @BadAd84.

- Prompt cache: a state the disk tier recalls within `min_gap` under the rewind point becomes the rewind state, so the store no longer keeps a second copy of the rewind beside it (about 684 MiB less in the RAM tier per rewind turn at 21k tokens, same replies) (#5738). Thanks to @BadAd84.

## 1.3.7

- Metal: source rewriters no longer give a kernel a second threadgroup-size attribute, which made the M5 compiler refuse whole libraries (Flash Next's SSD 4-bit group-32 prompt path among them) (#5376).

- Hy4 Flash CUDA gains its FP8 Engram kernels with kernel-contract gates, controls and five-SM launch limits (slice 2b of #4795) (#5087). Thanks to @GrgaPalcic.

- CUDA: a host guard now fails a programmatic dependent launch, at each launch site it enumerates, of a kernel without its dependency wait, and DeepSeek's generic x3ld kernels wait first (#5381, after #5308).

- CI: the environment-names check passes again: the computed trace lookups, two new variables and the names `--confidential` refuses by presence are registered (#5373). Thanks @kotevcode.
- Metal: Inkling 2 and LFM2 generated libraries are guarded against repeated or conflicting threadgroup-size attributes, and the checked Inkling Metal sources have one module owner (#5405).

- CUDA: Qwen with `--kv-cache fp8` gives the same tokens with the default `TF_QWEN_PDL` on as with it off; the FP8 RoPE kernel no longer starts before its head norms finish (#5353, fixes #5308). Thanks to @jojomondag for the report.

- Tools: a device check that drafted output equals plain output under seeded sampling, on Metal and CUDA, for releases and PR qualification (#5249).

- CUDA: `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` no longer fails Flash Next prompts over about 1,400 tokens; lean prefill pieces are bounded by the scratch the MTP head has, keeping wide pieces where they fit (#5358). Fixes #5332; thanks to @AlexanderYW for the report and diagnosis. Thanks @AlexanderYW for the report.

- CUDA: an int4 W4A16 kernel serves GPTQ group-128 routed experts and the LM head (#4183). Thanks @BadAd84.

- Flash Next on CUDA, TP=2: plain decode stages its inputs before graph capture and before every replay, and frees its decode graph before aborting the NCCL communicator (#5222, fixes #2974).

- Internal: thirty more settings read through the environment registry with the same accepted values; the lean count drops from 123 to 93 (#5188).

- Inkling 2 Mini on Metal: with a drafter, the window fit prices each drafted token at its own bytes, so a 64 GB memory limit holds the whole draft window for eight streams; every output bit is unchanged (#4622). Thanks to @sethforprivacy.

- Docs: the pinned Qwen3.5-2B quick start stays first; the managed-choice alternative asks before downloading and Windows points to its guide (#5349) Thanks @ashhart for the report.

- Checkpoints and packs: a sharded checkpoint whose index assigns a tensor to a different shard than the shard headers say is refused at load, and a Flash Next pack with no recorded source (made before 1.0) is refused with the command that rebuilds it. Saved prompt state is keyed to the TFQ3 tables the loaders already check. No weight bytes are read at load that were not read before (#5306).

- Qwen vision on CUDA: the shared K/V tiles are stored as bf16 and widened to fp32 at use, with outputs byte-identical to before (#5239, refs #3143).

- Qwen3.5-family CUDA: `TF_Q35_DFLASH_TRACE=PATH` (off by default) writes one JSONL record per DFlash round, with the scorer's exact grow priorities, so `tools/dflash_replay.py` can replay every proposal selection offline; with it unset the serving path is unchanged (#5253).

- Server: when memory pressure stops the prompt cache keeping new states, the per-request line says so and logs a warning (once per pressure episode, then a reminder every 60 s, and an info line when it clears), and `/memory` reports `prompt_cache_keeping_new_states` and `prompt_cache_hold_reason`. What is kept, shed and resumed is unchanged (#5312; refs #5272).

- Inkling 2 Mini on Metal: the runtime convolution kernels declare their threadgroup size once, so the runtime library loads again on current Metal compilers (it failed with LibraryLoad since #4593) (#5303).

- Idol's background removal and preprocessing run natively too: `tf-idol-generate` now takes a raw photo (`.png`, `.jpg`, `.jpeg` or `.webp`), with `--mode synthetic|real` and `--crop-margin X`, writes the picture the encoders saw as `preprocessed.png`, and adds `preprocess_s` and `birefnet_s` to its JSON. BiRefNet (MIT, from the Idol snapshot) runs in fp32 on Metal in 0.172 s against the SDK's 0.48 to 0.52 s preprocess, its logits within torch's own distance from a float64 ruler; Pillow's resizes, the erosion, crop and paste are byte for byte the SDK's, and the preprocessed picture differs from the SDK's in 2 pixels by 1. From a photo a generation takes 30.1 s against the SDK's 101.3 s at a 2.77 GB peak footprint against 12.88 GB (#1787, after #1780, for #1757). Thanks to @jayleaton.

- Metal: `serve --execution-witness` attests the Qwen3.8-27B-class engine for the 9B and 27B MLX 4-bit checkpoints, hashing the Metal libraries it builds at load; replies are unchanged and nothing changes with the flag off. Thanks to @kotevcode (#5184).

- Server: `--confidential` refuses at startup every flag and variable that keeps or sends request content, and turns core dumps off; this is the startup slice, with stored Responses to follow (#5180, refs #5176). Thanks to @kotevcode.

- Docs: `docs/environment-names.md` lists every environment variable the engine's Zig source reads, found from its actual lookups, scoped by build (release, tool, test) and tagged for disk writes, request-content logging and library loads; a CI check keeps it complete. Thanks to @kotevcode (#5182).

- Inkling 2 Mini on Metal: opt-in GPU token draws use bit-exact f32 sampling and argmax with asynchronous decode, while default host sampling remains unchanged (#5153). Thanks to @gilby.

- Docs: the Qwen3.5-2B recipe and the supported-model table record an RTX A4500 (sm_86) receipt for the pinned MLX 4-bit checkpoint with the 1.3.5 release archive, with what it measured and what stays unqualified (#5315).

- Hy4 Flash CUDA gains its Top-16 router, BF16 row helpers and DFly2 glue with byte-exact MLA comparisons and full contract coverage (#5099). Thanks to @GrgaPalcic.

- Inkling 2 Mini on Metal: an opt-in, draft-only 4-bit/64 copy of the output head for DSpark drafting (DFlash 2 drafting still uses the full head); target verification keeps the original head, and default output is unchanged (#5020). Thanks to @gilby.

- Inkling 2 Mini on Metal: split router and gate passes are vectorized and the ungated all-reduce feeds the norm directly, with tokens unchanged; decode is about 1% faster on M3 and M5 Ultra (#5207, refs #5191). Thanks to @gilby.

- Qwen3.5 on CUDA: a draft batch that mixes narrow and wide DFlash2/DSpine heads runs as one head launch per width and returns to the original stream order, with every token unchanged (#4439). Thanks to @tacosta.

- Inkling 2 on CUDA: DSpark kernels draft every open stream in one pass; drafted output stays byte-identical to plain decoding (#4858). Thanks to @ajensenwaud.

- Tests: `zig build test-metal-compile` now runs in pull-request macOS CI and compiles every runtime Metal source with its loader's options and defines; exact host provenance rejects unregistered exports, wrong compiler options or altered prefixes, with a planted duplicate-attribute compiler failure (refs #4593).
- Tests: the `--listen-fd` check counts a connection the server closes before the request is sent as refused, so that race no longer fails the suite (#5273, refs #5183).

- Flash Next on CUDA: greedy drafts beside another open stream use `TF_FLASHNEXT_CONFIDENCE`, the same stop rule as a lone stream; token verification is unchanged (#5265).

- GLM-5.3-Flash on Metal: a single-Mac MTP load without a stored draft head can synthesize an in-memory 4-bit/64 draft head from an 8-bit/64 LM head when the budget allows, leaving target verification on the original head (#4253). Thanks to @gilby.

- Dory on CUDA: decode rows run q, k, v and g in one grouped NVFP4 launch and gate and up in another, instead of four and two launches, with each part's bytes unchanged and prompt rows untouched; the six `tf_qmmf_many*` symbols are now looked up at load, so the fatbin must be rebuilt (#3131, closes #3118).

- Inkling 2 Mini on Metal: single-stream multi-row sliding-window attention stages K/V tiles while preserving scalar key order, BF16 roundings and FP32 accumulation exactly; partials and replies are bit-identical (#5138). Thanks to @gilby.

- Inkling 2 Small on CUDA: DSpark drafter kernels; drafted output stays byte-identical to plain decoding, and the shared expert planner now skips out-of-range expert ids (#4128). Thanks to @ajensenwaud.

- Core: TFQ3 records and wire constants live in one shared copy that every backend uses; layouts, constants and output are unchanged (#5281). Thanks to @jschmied.

- CUDA: `TF_CUDA_SCHED=blocking` (off by default; also `auto`, `spin` or `yield`) sets how a served model's host thread waits for its GPU. Blocking frees the core the driver's default spins on a GB10, with identical tokens and pictures; on Inkling 2 Mini decode is about 2% slower (#5165). Thanks to @ZackSample.

- Inkling 2 Mini on Metal: decode fuses its AR, loop and conv steps and runs in one command buffer, with every output bit unchanged (#4593). Thanks to @gilby.

- Tools: `pr_check` refuses a new import from one model family into another (today's edges are the baseline and may only shrink; qwen3 to llama is allowed), beside its existing import-cycle ratchet (#5233, fixes #4804). Thanks to @jschmied for the proposal.

- GLM-5.3-Flash TFQ3 on Metal: row signs come from each tensor's absolute row, as the format specifies, for standalone tensors of any size, and fused runs keep their recorded boundaries on every prompt path; the published GLM-5.3-Flash-TFQ3 checkpoint's replies are unchanged (#5225).

- Nemotron on pre-M5 Metal: with `TF_NEMOTRON_METAL_KV_PAGES=1`, drafted verification computes attention one row at a time, as plain decoding does, so drafted output stays byte-identical to plain; the attention contracts now compare every output byte, NaN payloads included (#5267, refs #5223).

- Inkling 2 Mini on Metal: `--drafter` takes a DFlash 2 drafter, and drafted output stays byte-identical to plain decoding (#4917). Thanks to @cwschroeder.

- Desktop: development builds stage engine 1.2.8 instead of 1.1.0 on macOS ARM64, so tool calls reach Desktop as structured calls rather than chat text (#4545). Thanks to @mvanhorn.

- GLM on CUDA: layer read-ahead uses the checkpoint's model prefix, fixing full GLM/DSA, whose read-ahead read nothing; Flash spans are unchanged (#5264, refs #5256).

- Drama 3: CUDA and Metal take weight names, shapes and load order from one shared map, and each backend keeps its own loader; loaded weights are unchanged (#5257, refs #4860). Thanks to @jschmied.

- CUDA kernels: ERNIE 5.5's MultiMax on the head's fp32 logits (`tf_ernie55_multimax`, in a new `ernie5_5_head` image), each step rounded once in the vendor's order with nothing fused, under the kernel contract against the host's replay of those steps; nothing launches it yet, so served output is unchanged (#5202, part of #4926). Thanks to @Bizuayeu.

- Inkling 2 Mini on Metal, M5: a register-tiled dense BF16 kernel computes the same rows in the same order, with tokens unchanged; on an M5 Ultra a 2K-token prompt fills 5.7-7.3% faster (#5201, refs #5191). Thanks to @gilby.

- Inkling 2 Mini on Metal: 3:1 GQA decode and verify read each key/value head once for its three query heads, and multi-stream attention batches across shared descriptors, with tokens unchanged; on an M3 Ultra four-stream decode is 12-14% faster and a 2K-token prompt 6% faster (#5206, refs #5191). Thanks to @gilby.

- DeepSeek-V4.1 on Metal: EXL3 routed experts run on Metal with exact up and down kernels, a short descriptor table is refused before launch, and planted controls cover both kernels (#5063). Thanks to @BlivionIaG.

- CUDA: Linux release archives include Thor (sm_110) SASS and apply the Qwen3.8-27B-only admission rules when serving on Thor (#5053). Thanks to @yguanrong.

- CUDA: Kolibri 1.1 (`kolibri1_1`) serves up to 2,048 tokens, exact, and capabilities, model information and managed benchmarks list every CUDA-only alias with its family's formats (#4941, refs #4846). Thanks to @jschmied.

- Inkling 2 on Metal: each gated-attention layer runs its K and V short convolutions in one dispatch, with tokens unchanged; decode is about 1-2% faster on an M3 Ultra (#5004). Thanks to @gilby.

- CUDA sparse attention contract: a third case covers one query head per key head, a negative key count, a duplicate across a tile edge and unnamed entries in a nonfinite replay; test only (#5242, follow-up to #5166). Thanks to @jschmied.

- Metal kernels: `core/row_projection_legacy.metal` and `core/row_projection.metal` take their shared helpers (`tf_rp_p2` to `tf_rp_qdot16`) and `tf_row_projection_indexed` with its 60 narrow instances from one copy each, placed in at comptime; the compiled shader sources are byte-identical to before (#5205, refs #2251). Thanks to @jschmied.

- Metal kernels: `core/row_projection_legacy.metal` and `core/row_projection.metal` take their shared helpers (`tf_rp_p2` to `tf_rp_qdot16`) and `tf_row_projection_indexed` with its 60 narrow instances from one copy each, placed in at comptime; the compiled shader sources are byte-identical to before (#5205, refs #2251).

- Changelog: Unreleased is tidied for 1.3.6: #4907's line moves out of 1.3.5 into Unreleased with its number, three bullets that repeated another PR's line are removed (#4918, #4931, #5003), and #5042's line thanks its author (#5196).

- Server: `--listen-fd N` serves on the Unix socket the parent process passed, only to that process, taking the socket once before the model loads (#5183, refs #5175). Thanks to @kotevcode.
- Flash Next on CUDA: the expert loader reads the multiprocessor count of the current context's device, so the NVFP4, FP8 and tiled expert residency caps follow the selected GPU instead of device 0 (#5221, fixes #4952).

- Metal kernels: Step-5's `s5_embed`, MiniMax-M3's `mm_embed` and Spark2.5's `sp_embed` take their affine-quantized embedding row from one macro; each shader's compiler-visible tokens are identical to before (#5203, refs #2251). Thanks to @jschmied.

- CUDA kernels: the shared router tiles (`common/router_tiles.cuh`) read each 16-byte shared-memory row as four 32-bit words, which gave `tf_moe_router_tiles`, `tf_nemo_router_tiles` and the router control one PTX form in every compile measured on GB10 and x86-64 with nvcc 13.0.88 and 13.3.73; their images, register counts and outputs are unchanged (#5360, refs #5123, #5157). Thanks to @Bizuayeu.

## 1.3.6

- Input checks: GLM on CUDA refuses token IDs outside its embedding on every path (ordinary, MTP, paired prompts, DFlash) and refuses startup when the tokenizer has more tokens than the model's vocabulary; ERNIE 5.5 refuses configs whose attention dimensions do not add up and bounds its expected-tensor reports; living memory replays only regular journal files and checks a saved prefix length before allocating; request records redact inline document payloads and file containers. Valid inputs produce the same output.

- Flash Next TFQ3 on CUDA: a top-5 checkpoint with the 1280-wide shared expert loads its shared projections at their real width instead of 640, as the regular loader does; top-10/640 checkpoints are unchanged. `TF_INKLING2_EXL3_DIR`, the optional path the Inkling 2 EXL3 pack test reads, is registered and documented (#5228).

- Packaging: a published stable GitHub release builds and publishes `ghcr.io/ashhart/tensorfold:vX.Y.Z` for Linux amd64 and arm64 from its signed archives, with pinned NVIDIA CUDA, cuBLAS and NCCL 2.30.7 runtime packages, a non-root user and no rolling `latest`; each platform digest is pushed once and checked (version, libraries, loaded NCCL version, non-root user) before the version tag names it, and pull requests never publish (#3857). Thanks to @BlivionIaG.

- CUDA TFQ3 (3/4/5-bit 2D-AffineCoset + randomized 2D FWHT-128) runtime and speculative drafters across Qwen3.8-27B (`qwen3_5`: pure BF16 or MLX base + `DFlash2` and `DSpine`), GLM-5.3-Flash (`glm`: `nonmoe.tffpw` + routed `layer_03..44.tffpw` + shared TFQ3 `DraftHead` for `MTP` and `DFlash2`), and Qwen3.8-Flash-Next (`flashnext`: routed `layer_00..47.tffpw` + `mtp_00.tffpw` + MLX 8-bit/32 non-MoE and 3/4/8-bit PLE), using shared `qmm_frag` `m16n8k16` split-K=8 dense kernels for bit-exact speculative verification (`rows = 1..32`) and `BM=64, BN=128` Tensor Core prefill kernels (`rows >= 48`); non-TFQ3 checkpoints keep `main`'s paths unchanged (#4986).

- CUDA kernels: GLM's mHC pre side (`tf_glm_hc_partial`, `tf_glm_hc_partial8`, `tf_glm_hc_finish` and `tf_glm_hc_finish_f32w`) takes its bodies from the new `common/mhc.cuh`, whose finish takes the mix's RMS step from its caller, so another family can instantiate them with its own; GLM keeps its entries, widths and factors, and every `glm_glue` function's SASS is unchanged at sm_80, 86, 89, 120 and 121 (#5164, refs #4926). Thanks to @Bizuayeu.

- CUDA: a sparse gather attention kernel over listed cache rows, with duplicate, empty and masked-index handling and contract tests, for Kolibri 1.1 (not yet wired into serving) (#5166). Thanks to @jschmied.

- Inkling 2 Mini on Apple M5: expert and loop-gate projections use the M5 tensor-unit MMA paths for wide prefill and multi-stream decode, with tokens unchanged; 2K-token prompts run about 1.95x faster (#5144). Thanks to @gilby.

- Inkling 2 vision on Metal: the image tower keeps its attention scores and probabilities in BF16, halving score traffic; image answers are byte-identical (#5120). Thanks to @BlivionIaG.

- Tools: the SASS identity check runs nvcc under setarch -R with equal-length build paths, so unchanged CUDA rebuilds give identical images (#5170). Thanks to @atakann.

- CUDA inv_rms warp reductions reuse tf_common::warp_sum while preserving arithmetic, instruction encodings and barriers on every release SM (#5068). Thanks to @atakann.

- Inkling 2 Small (EXL3, host): pack admission checks the config is EXL3, compares each expert shard's declared byte size with the file, and refuses mixed widths and unsupported options before loading; existing Inkling 2 Mini paths are unchanged (#5098). Thanks to @trozzelle and @francip.

- Inkling 2 Mini on Metal: multi-row logits run on coalesced 32-wide vocab tiles for 4, 8, 16 and 32 rows, byte-equal to the one-row kernel including NaN, Inf and signed zero; four-stream decode is about 3.5% faster on M3 Ultra and 4.5% on M5 (#5135). Thanks to @gilby.

- Inkling 2 Mini on Metal: grouped routed experts load their NVFP4 and MXFP8 weights through coalesced tiles and combine with a stable SIMD sort, keeping the serial FP32 accumulation; every output bit is unchanged (#5150). Thanks to @gilby.

- CUDA sampling: top-p (nucleus) draws find their cutoff with grouped radix probes instead of bit-by-bit searches; at top_p 0.95 a row takes 279-286 us instead of 427-515 us on a GB10, and every draw, probability and token is unchanged (#4691). Thanks to @tacosta.

- CUDA kernels: an `mxfp4` format for grouped experts reads a checkpoint's MXFP4 expert weights as stored (E2M1 codes, low nibble first, and one E8M0 scale per 32 inputs), decodes each weight to bf16 in registers and runs the bf16 experts' chain, so its fp32 and bf16 downs, in the decode and prompt forms, give the bf16 experts' bytes on the host-decoded weights; up is not built, and no served checkpoint selects it yet (it is written for ERNIE 5.5, refs #4926); every other expert format is unchanged (#5042). Thanks to @Bizuayeu.

- Internal: twenty-nine more settings, mostly DeepSeek-V4.1 CUDA and DSpark ones, read through the environment registry with the same accepted values; the lean count drops from 152 to 123 (#5152).

- Core and CUDA: exact row top-k, sparse-index scores and block summaries for sparse indexers, with kernel contracts on every release SM; no family uses them yet, so served output is unchanged (#5051). Thanks to @jschmied.

- Docs: the CUDA SASS-identity recipe and the router-tiles records note that nvcc 13.0.88 and 13.3.73 on GB10 can emit different router-tiles PTX between identical compiles with address randomization on, and how qualification treats it (#5157, refs #5123). Thanks to @Bizuayeu.

- Qwen3.8-27B on Metal: with a full prompt cache, a client that drops reasoning from its history resumes each follow-up turn again; the history is pinned before the reply end is saved, as in 1.2.9, while borrowed, reserved and own-only states stay protected (#5154, fixes #5141).

- Core: step5's BF16 logprob row moves to `lanes.logprob`, and six families stop importing step5; behaviour unchanged (#4950). Thanks to @jschmied.

- Metal EXL3 projection: rows beyond one run through exact multi-row bodies, and the gate/up pair can fuse its SwiGLU epilogue, each keeping every output bit of the separate projections; overlapping output and scratch buffers are refused (#5054). Thanks to @BlivionIaG.

- CUDA kernels: the mla image gains 256-wide v heads (`tf_mla_expand_v_256`) and a merge that counts each head's learned sink once as a zero-value key (`tf_mla_merge_sink`), whose body moves from Hy4-flash's `tf_hy4_attend_merge` to `common/mla.cuh`; Hy4-flash keeps its image, entry names and `--fmad=false` and instantiates it from there, so its outputs are unchanged, and GLM's path uses neither (written for ERNIE 5.5's DSA layers, refs #4926) (#5084).

- Qwen3.8-27B prompt cache (`TF_QWEN27_MESSAGE_STARTS=1`, opt-in): a client that repeats its prompt keeps its rewind state when the cache is full, without letting clients asking in turn evict each other's; one-off conversations keep the old plan (#5136). Thanks to @mrv777.

- Inkling 2 Mini on Metal: tree-shaped verification windows (several draft branches at once) now run instead of being refused with `UnsupportedInklingTree`; the tree convolutions, attention and surviving-path state compaction keep every output bit equal to the linear path, and tokens are unchanged on M3 and M5 (#5011). Thanks to @gilby.

- Internal: twelve settings read through the environment registry with the same accepted values; the lean count drops from 164 to 152 (#5131).

- Folded memory (`--slide`, opt-in): saves and journal appends stage through exclusive files and never follow links; save, lessons, consolidation and clearing commit as one transaction that restores live state on a failure before commit and keeps committed state after a later directory-sync error; loading checks sizes, offsets and counts before it allocates, and output with learning off is unchanged (#5127).

- Inkling 2 vision on Metal: the image tower's two fp32 attention dots run on 64 x 64 tiles; image answers are byte-identical (#5119). Thanks to @BlivionIaG.

- Qwen3.8-27B on Metal: `TF_Q27_IDLE_RELEASE=N` (off by default) releases the target weights it prepared after N quiet seconds, marking them purgeable so macOS may reclaim the memory. The next request restores them first, reloading only the buffers the OS emptied and checking each against a SHA-256 snapshot. Replies are unchanged (#5040).

- Hy4-flash (groundwork, not yet served): fused iHC and HC CUDA kernels with serial-exact arithmetic, contract gates covering every output, 13 planted controls and launch limits on the five release SMs (#5100). Thanks to @GrgaPalcic.

- Ling-3.0-tiny on ARM CPUs: independent attention heads run in the persistent worker pool, each with its serial arithmetic and reduction order, so tokens and logits are unchanged; decode is about 10% faster at 1 and 4 threads (#5071). Thanks to @ThinkOffApp.

- Internal: the Qwen3.8-27B shared-prefix attention test expects the 2,048-row chain it checks, and the host checks compile the attention tests; no runtime change (#5129).

- Tests: the GLM CUDA keep-sequences check keeps the resume prompt state once, on rank 0, and followers take the fence-held id (#5122). Thanks to @BadAd84.

- LFM3-VL: the request log redacts image URLs sent as `image` and `input_image` parts as it already did for `image_url`, and with `--vision` each stream's image rows count toward the stream memory plan (#5121).

- Tests: Inkling 2's template and server tests pin the named audio refusals and the assistant-image role refusal, including the HTTP 400 replies on text-only and image-enabled servers (#5116). Thanks to @BlivionIaG.

- Inkling 2 Mini on Metal: each finished depth block's inverse RMS is computed once and cached instead of being recomputed twice a layer, and partial updates are fused with the AR reductions; every output bit is unchanged and single-stream decode is about 4% faster on M3 and M5 (#5001). Thanks to @gilby.

- Metal EXL3 projection: one unrouted decode row runs through a one-row kernel in which each lane owns a column, adding the exact fp32 products in ascending k with the same TwoSum, so every output bit equals the eight-row kernel's. It is the first piece of the DeepSeek-V4.1 EXL3 Metal lane; nothing served uses it yet (#5050). Thanks to @BlivionIaG.

- Tests: the DeepSeek-V4.1 Metal early-pick test calls `pick.argmax`, so `test-dsv41-metal` compiles again (#5111). Thanks to @BlivionIaG.

- ZONOS3: OpenAI's stock voice names (`alloy`, `nova` and the rest, in any case) speak in the configured default voice instead of being refused; a real catalog voice of the same name still wins, and any other unknown name is still refused (#3872, refs #3615). Thanks to @BobClawblaw.

- Server: `TENSORFOLD_REQUEST_LOG_REPLIES=1` (off by default) also writes each finished reply to the request log beside its request, with its status, finish reason, text, reasoning, token usage and timings; a streamed reply is written once it completes. The rotated archive now always ends on a whole record (#4918, part of #3666). Thanks to @devopsfortunato.

- `TENSORFOLD_REQUEST_LOG_REPLIES=1` also appends each finished reply, with its text, reasoning, finish reason, usage and timings or a refusal's message, beside its request in the `TENSORFOLD_REQUEST_LOG` file under the same owner-only rules. With it, each request line becomes `{"type":"request","id":…,"body":…}`, so it pairs with its reply; off keeps the file request lines only, background work writes nothing, records are bounded (8 MiB a record, 4 KiB a refusal's message), a request record past 8 MiB is refused, and its reply is still recorded, writers serialize on a `.lock` file beside the log, and the log rotates to a `.1` file at 64 MiB, an archive larger than the limit is cut to the limit, so the two files never hold more than `2 × limit`, and it stays off on Windows, which would inherit the file's access (#3666).

- Living weights v6 (opt-in): folded memory weights stored exactly as computed, in-flight conversational learning, belief revision and a crash-safe delta journal for Llama, Nemotron, Qwen3.5 and Qwen3.8-27B; with learning off, replies are unchanged (#4937).

- Windows on ARM64: the native build compiles again: a portable `noinline` spelling, and alignment checks on the DXGI vtable casts; x86_64 is unchanged (#4991, fixes #4967). Thanks to @niterider804.

- ERNIE 5.5 Flash Preview: a host-only family package reads the config (refusing layouts the engine does not run), checks the weight map against the release's safetensors headers, and holds the layer plan and text chat encoding. It does not serve the model yet (#4985, part of #4926). Thanks to @Bizuayeu.

- Tools: `pr_check.py` refuses a pull request that adds an import cycle between Zig modules; cycles already on main print as warnings (#4890, refs #4804). Thanks to @jschmied.

- LFM3-VL-2B on Metal: images. The native engine serves the official MLX 4-, 6- and 8-bit LFM3-VL-2B checkpoints with their own image tower, loaded only with `--vision` (without it the server is text-only); images arrive as OpenAI `image_url` parts, at most four and 256 image tokens a request by default (#1502, part of #1491). Thanks to @BlivionIaG.

- Internal: the changelog lists #4908 once (#5101).

- Internal: the environment tests' table of valid setting forms moves to its own file, so a new setting's rows no longer break the 600-line cap; no test changed (#5089).

- Desktop: the "Original diagnostic" label on a Studio attachment card now uses the theme's primary text color, so it meets WCAG AA contrast in both themes (about 3.2:1 before, 14.5:1 or more after) (#5086, refs #4717). Thanks to @garvrao80.

- Qwen3.5-2B on Metal: `serve --execution-witness` covers the native Metal path (`qwen3_5-2b/metal/tp1/mlx-q4g64/text`). The witness binds every weight byte and the SHA-256 of each Metal library the engine compiles, with this OS's compile options, OS build and chip. It stays off by default, and replies are unchanged with it on (#4908). Thanks to @kotevcode.

- Ling-3.0-tiny on ARM CPUs: the decoder tool can hash every step's full logits (opt-in flag), to compare runs bit for bit; off by default, selection unchanged (#5072, part of #1247). Thanks to @ThinkOffApp.

- Inkling 2 on Metal: routed experts for 2 or more rows (concurrent decode, speculative verification and prompt prefill) group route pairs by expert on the GPU and share each expert's weight reads across up to 8 pairs, with every output bit equal to the one-pair-at-a-time path; on an M5 Ultra, prompt fill about 1.9x and 4-stream decode 15-19% faster. One row keeps the existing path (#4995). Thanks to @gilby.

- Desktop app: a Room seat's turn no longer stops at a fixed three minutes. The limit is now an idle watchdog that every streamed chunk or CLI activity re-arms, and the built-in engine's first output gets the engine's first-byte allowance, capped by the room's deliberation budget (#4977, fixes #3415). Thanks to @devopsfortunato.

- Qwen3.8-27B on Metal: `TF_QWEN27_MESSAGE_STARTS=1` (opt-in, default `0`) keeps prompt states at up to four of a chat request's latest message starts and puts the rewind state at the last user message's start, so a request that edits a tool result or replaces a message resumes from that message's start instead of re-reading the whole prompt; the states take only room the cache can already promise, and replies are unchanged; SenseNova-Loop, on the same host, keeps main's plan (#4932).

- Full GLM-5.3 (`glm_moe_dsa`) on CUDA: serves as its own family on GLM-5.3-Flash's CUDA pieces at TP=3 (TP=1 runs the three shares in-process), with a BF16 latent cache, MTP drafts, slots and prompt steps; GLM-5.3-Flash's code paths, kernels and launch arguments are unchanged (#4900, part of #3063). Thanks to @bjornmonnens.

- Docs: a Claude Code guide starts a server for it, names the served model or an alias, sets the client's context window, and measures the attribution block's effect on the prompt cache (#4931, refs #3225). Thanks to @javierbits.

- Inkling 2 on Metal: the prompt-attention helpers declare their thread qualifiers explicitly, so the shaders build for pre-M5 GPUs under MSL 4.0; arithmetic unchanged (#4980, part of #4961). Thanks to @gilby.

- Hy4-flash (groundwork, not yet served): the host side of vision gets its config, patchify, bilinear position taps and the 3D M-RoPE layout with image newlines (#5022, part of #4795). Thanks to @GrgaPalcic.

- Metal: Flash Next's three prompt libraries take the rotary scalar from `fn_rotary_scalar.metal` instead of their own copies; the assembled sources are byte-identical (#5061, part of #2251). Thanks to @jschmied.

- Metal: Flash Next's hyper-connection stream RMS comes from one shared source for both callers and Qwen4; same additions and rsqrt (#5060, part of #2251). Thanks to @jschmied.

- Metal: the image steps' threadgroup sums and BF16 bias come from the shared vision glue instead of per-family copies, arithmetic unchanged (#5047, part of #2251). Thanks to @jschmied.

- Inkling 2 on Metal: dense projections up to 32 rows read their weights once through one power-of-two matvec kernel instead of a split into several, and the shared BF16 matvec guards partial tiles and splits tiles over 16 rows, with each output's FP32 serial sum unchanged; prompt fill about 3.6% faster on an M3 Ultra (#4998). Thanks to @gilby.

- Inkling 2 Mini on CUDA: decode's QKV projection runs a warp per 32 outputs over staged 128-byte weight rows, with identical bits; one-stream decode 5.6 to 6.4 tok/s on GB10 (#4718). Thanks to @jschmied.

- Inkling 2 Mini on CUDA: concurrent streams share one forward pass, with each slot's convolutions and attention still its own; four streams decode about 2.7-3.4x faster on GB10, and every stream's tokens equal its solo run (#4786). Thanks to @jschmied.

- Inkling 2 on Metal: decode and prompt attention fold the relative-bias projection into the attention kernels, with each score's FP32 order and BF16 rounding unchanged; decode about 3-7% faster on an M3 Ultra (#5000). Thanks to @gilby.

- Tests: kernel-contract suites register each probe and its kernel through one helper, `contract.register`, which reserves room in both lists before publishing, so an allocation failure no longer frees a probe twice or leaks it; all 85 registration sites in 59 suites use it, with a failing-allocator test (#5058).

- Inkling 2 on Metal: the DSpark drafter's pipeline guards check the thread widths its shaders reserve (kappa 64, attention 768), so a valid drafter loads; arithmetic unchanged (#5041). Thanks to @gilby.

- Inkling 2 Mini on CUDA and Metal: a checkpoint config.json whose `head_dim`, `swa_head_dim` or `d_rel` the attention kernels do not run, or whose `n_layers_per_attn_res_block` splits the layers into more residual blocks than the mixes read, is refused by name at load instead of reaching launches; a served token id at or past the vocabulary is refused before any launch instead of reading the embedding table out of bounds, and a Metal token handle expired by the 4,096-draw ring is refused instead of returning the newer token in its slot (#4990, refs #4387).

- Internal: the execution witness's backend-neutral half (the stamps before the load, every shard byte read once the server is ready, the hash thread and its reasons) moves to `weights_witness.zig`, so a second backend can take the same path; the CUDA witness keeps its kernels, GPU facts and kept-state components, and its digest is the same bytes, so nothing a user sees changes (#4907, refs #4630). Thanks to @kotevcode.

- Core: `tp_settings.zig` and `owned.zig` move out of Flash Next into core, so core imports no family file; behaviour unchanged (#4878). Thanks to @jschmied.

- Tests: the Metal Qwen27 draft-sources test sets the drafter fields `facts()` reads (`external`, `features_state`) instead of leaving them undefined, so macOS `test-native` passes again (#5039).

- Desktop app: TFQ3 checkpoints (GLM-5.3-Flash, Qwen3.8-Flash-Next) pass the download check. `capabilities --json` lists `tfq3` for the Metal families whose loaders read TFQ3 records, and the app names a checkpoint TFQ3 from its `.tffpw` records, as reported in #5033 (#5038). Thanks to @dcolley for the report.

- Nemotron on HIP with the MTP head: a prompt-cache state now also keys the token after it, which the head's last row was absorbed with, so a resume no longer rewrites that row in a page the cache and other streams share; a prompt that differed from a kept one exactly at the kept state's next token used to resume there and overwrite the row the others draft from. Such a prompt now resumes from an earlier state. Tokens are unchanged, and without the head the cache keys and resumes as before (#5003, fixes #4999). Thanks to @BlivionIaG.

- Inkling 2 Mini on Metal: decode's routed-expert dots, router, dynamic convolution, logits and loop gates read their weights and activations in 16-byte loads and the router picks its top 8 in parallel, about twice as fast on an M4 Pro (9.3 to 20.9 tok/s, one stream), with every output bit and every sum order unchanged (#4919).

- Inkling 2 on Metal: the DSpark drafter's kernels are reworked, with transposed phi and RNN weights, one online-softmax attention kernel without score scratch, batched multi-stream drafting, softmax chances and a two-pass GPU top-k; plain and drafted output bits are unchanged (#4699). Thanks @gilby.

- CUDA: Linux release archives include Thor (sm_110) SASS and apply the Qwen3.8-27B-only admission rules when serving on Thor (#2319).

- Flash Next on CUDA prefill: `TF_FLASHNEXT_PREFILL_MTP_LEAN=1` runs only the cache-writing part of the MTP step during prefill, skipping proposal and query work whose outputs prefill never reads; off by default (#4529).

- Tests: `test-metal-residency-owners-host` builds and passes again; its Qwen27 fixture no longer reads an unset draft-backend field (#4987).

- DeepSeek-V4.1 on Metal: if the BF16 `mv_mma` pipeline fails to load, the F32 pipeline created before it is released instead of leaked (#5015). Thanks @cwschroeder.

- Tokenizer: split patterns may use `\A`, `\z`, `$`, `\G` and atomic groups `(?>...)` as Oniguruma reads them, so ERNIE 5.5's `tokenizer.json`, which groups digits in threes from the right with them, loads instead of failing with `UnsupportedRegex`; patterns that loaded before split as they did (#4984).

- LFM3-1.7B on CUDA: the block FP8 export (`LiquidAI/LFM3-1.7B-FP8`) is served weight-only, with bf16 activations and without the export's dynamic FP8 input quantization, and `LiquidAI/LFM3-1.7B-MLX-4bit` is served as stored; Metal and the Intel GPU engine refuse the FP8 export by name before reading any weight (`Lfm3Fp8BlockNotOnMetal`, `Lfm3Fp8BlockNotOnXpu`), and CUDA refuses the 6- and 8-bit MLX exports and LFM3-VL by name (#1634). Thanks to @jschmied.

- Drama 3: a guide to serving the pruned checkpoints, with a checker (`tools/zig/drama3_checkpoints_check.py`) that serves each pinned checkpoint, compares its PCM replies and counts against the recorded ones, and reads only the successful attempt's log on a retry (#4992). Thanks @plotarmordev.

- Flash Next on CUDA: `TF_FLASHNEXT_GRAPH_TAIL=1` runs a lone verify's tail copies and greedy best-row pick inside its captured window graph, with the same copies, kernel, arguments and order; off by default (#4544).

- LFM3-1.7B on CUDA: the ModelOpt NVFP4 text export (`LiquidAI/LFM3-1.7B-NVFP4`) is served weight-only (the FFN's FP4 weights as stored, bf16 activations), and `TENSORFOLD_LFM3_KV_PAGES=0` gives each stream fixed pages; the MLX affine and FP8 exports are refused by name on CUDA for now, Metal and the Intel GPU engine refuse the NVFP4 export by name before reading weights, and LFM2.5-24B-A2B on CUDA moves to the same shared Liquid backend (#1508, part of #1491). Thanks to @jschmied.

- MiniMax-H3-Image on Metal: loading reads ahead only the prompt-path and decoder tensors it uses; the mapped BF16 bytes and the decoder's conversion are unchanged (#4909). Thanks @plotarmordev.

- Metal: SenseNova-Loop's MLX-affine g64 checkpoints load and serve (#4415). Thanks @gilby.

- DeepSeek-V4.1 on Metal: `TF_DSV41_POOL_TOKENS`, off by default, lets the slots share one pool of positions for the compressed latents and index keys instead of `--context` each, while any one request may still use up to `--context`; a request waits while too few positions are free, its tokens equal an unpooled run, and unset, memory and startup are as before (#3278, refs #2984). Thanks to @gilby.

- Inkling 2 Mini on Metal without tensor units (M1 to M4): a prompt's routed experts, attention projections and loop gates run on simdgroup matrices with the same sums, in chunks of up to 256 rows with one attention-residual launch per chunk and role and an expert combine that sorts a token's routes once, so a cold 2,048-token prompt takes 9.7 s instead of 146 s on an M4 Pro, with identical greedy output (#4756).

- Kolibri-1 on CUDA: `TENSORFOLD_KOLIBRI_GRAPHS` is registered with the other settings and checked at a CUDA start: unset, blank or `1` keeps the one-row decode step graphs and the multi-row decode round graphs (the default), `0` runs both eager, and other text, which read as on before, is refused by name; tokens are the same either way, and `docs/environment.md` documents it (#5002).

- Inkling 2 on Metal: six shaders declare the threadgroup sizes their launches reserve, so the kernel contract passes for them, and their loads guard partial rows; the shader arithmetic is unchanged (#4981). Thanks @gilby.

- CUDA: `TF_GLM_KEEP_SEQS=1` keeps a released stream's sequence for its next request on its slot, so that request starts with no allocation, fill or free; unset is main's behaviour, byte for byte (#4809).

- GLM on Metal: DFlash2's Q4 draft decode fuses its K/V, Q/K/V and gate/up projections where tensor units and the split allow, and batched heads read packed rows, without changing verified tokens; other geometries keep their current paths (#4258). Thanks to @gilby.

- Hy4-flash on CUDA: the NVFP4 build's routed experts run at one rank on core's grouped NVFP4 kernels with Hy4's SwiGLU clamp, checked byte for byte across 1 to 300 rows by `tf-cuda-test hy4-nvfp4-experts`; there is no serving path yet (slice 2 of #3801) (#4934). Thanks @atakann.

- Hy4-flash on CUDA: host-side W8A16 weight packing for the FP8 build's qmmf projections and its TP=1, 2 and 4 FP8 experts, keeping stored codes and BF16 words and widening scales exactly; serving comes in later slices (slice 2a of #4795) (#4895). Thanks @GrgaPalcic.

- Inkling 2 Mini on Metal with `--drafter`: prompt-cache snapshots keep the DSpark drafter's lane state as well as the target's, so a warm prompt-cache hit resumes drafting where it left off instead of resetting it (#4542). Thanks @gilby.

- DeepSeek-V4.1 on HIP: the indexer's top-512 over fp32 score rows (`tf_dsv41_topk512`) runs under the kernel contract with Metal's selection rule; it is a kernel only, not yet used by serving (part of #2065) (#4914). Thanks @Shoestring-dev.

## 1.3.5

- TFQ3: GLM decode windows of 8 to 16 rows give each row the same bytes as 1-row decode (the prompt pass alone uses the MMA kernels), GLM refuses misaligned 4-bit records, a stray `pw_v3_tables.bin` no longer turns TFQ3 on for a checkpoint without TFQ3 records (GLM and Flash Next), and Flash Next checks its table file as GLM does (#4996).

- Flash Next on CUDA: the checkpoint's `config.json` sets the routing width and the shared expert's width (`num_experts_per_tok`, `shared_expert_intermediate_size`): top-10 with a 640-wide shared expert as before, or top-5 with a 1280-wide one; any other value is refused at load by the field's name, and a captured kernel set or the MLX 4-bit path refuses the top-5 shape by name (#3523, refs #3368). Thanks to @BadAd84.

- Metal: SenseNova-Loop-9B is served natively through the qwen27 lane backend in BF16 and AWQ 4-bit (group size 128), with its looped 56-step schedule, two-stream mHC, 512K YaRN context and vision, and drafts with its published `mtp.safetensors` (#3868, carries #3859, fixes #3781). Thanks @gilby.

- ZONOS3 Mini text to speech on CUDA: named voices, reference codes and cloning from a clip, with frame budgets checked at load; serving checkpoints other than ZONOS3 is unchanged (#3720).

- Flash Next on CUDA: on one GPU, a prompt chunk before the last skips its last layer's MLP stream and experts, which nothing reads; tokens unchanged, and tensor-parallel passes run as before (#4885).

- Inkling 2 Mini on Metal serves images under `--vision`: PNG, JPEG and WebP decode to 40-pixel patch tokens (resized only past the image budget), the 23-layer vision tower and its projector run on the GPU with the processor's rounding, and the tower's rows replace the image placeholders in a prefill chunk, split across chunks and cache restores like text rows. Without `--vision` images stay refused by name. Each picture the tower runs logs one `inkling2 image tower:` line with the picture's content hash, its rows and the SHA-256 of the BF16 rows it hands to the splice. The tower is checked against an FP64 reference on the original checkpoint, and its kernels carry contract records and planted controls (#4704, refs #4274 and #4387). Thanks to @BlivionIaG.

- Settings: `TF_Q27_KV_GROW` (Metal) and `TF_QWEN_KV_SNAPSHOT_GPU` (CUDA) are checked at startup and refused by name like every registered setting; their accepted values are unchanged, except that `TF_QWEN_KV_SNAPSHOT_GPU` text other than `0` or `1`, which was read as off, is now refused. `docs/environment.md` now covers `TF_CUDA_POOL_AFTER_WARMUP`, `TF_GLM_WIDE_EXPERT_TILE`, `TF_Q27_KV_GROW`, `TF_QWEN35_CHUNK` and `TF_QWEN_KV_SNAPSHOT_GPU`, and `docs/run-guide.md` covers `tensorfold start --startup-timeout` (#4963).

- Qwen 3.8-27B on Metal M5: 5-bit and 6-bit group-64 checkpoints split K for decode and prompt rows as v1.3.4 did again, so their sums run in v1.3.4's order; #4419 had moved them onto the 4-bit M5 split tables, and its register-direct kernels stay, at the restored splits. Gemma 4 and 4-bit are unchanged (#4962).

- GLM on Metal: add TFQ3 (`2D-AffineCoset/half4`) zero-copy weight loading (`layer_XX.tffpw`, `nonmoe.tffpw`, `pw_v3_tables.bin`) and modular Metal decode/prefill kernels with both M5 NAX and pre-M5 `simdgroup_matrix` prefill, plus 8-bit/64 KDA split-parts/window kernels. On an M5 Ultra, `GLM-5.3-Flash-TFQ3` (`139.55 GB` on disk, `138.23 GB` in buffers) loads in 8.4 s, matches `depth 0 == depth 3` bit-identically, scores `2.7884` NLL on `e8_ppl` (`3.1184` weighted across 4 prompts vs `3.1846` raw FP8), prefills `p2048` at `1,567 tok/s`, and decodes at `69.2 tok/s` (`B=1`) / `87–104 tok/s` live MTP streaming; non-TFQ3 checkpoints compile no TFQ3 kernels (#4953).

- Flash Next on Metal: checkpoints with TFQ3 (`2D-AffineCoset/half4`) routed MoE sidecars (`pw_v3_tables.bin`, `layer_XX.tffpw`, `mtp_00.tffpw`) load zero-copy and dispatch native TFQ3 Metal kernels for decode (`B=1` and deduplicated `B=2..16`) and prompt prefill (both M5 NAX and pre-M5 `TF_SIMD_FRAGS`), while non-TFQ3 checkpoints stay on the existing MLX affine paths unchanged; `--ple-on-ssd` works with TFQ3 and incompatible `--ssd-experts` is refused cleanly. On an M5 Ultra, `Qwen3.8-Flash-Next-TFQ3` (`78.99 GiB`, 8-bit non-MoE + 3-bit PLE + HeatAlloc TFQ3 MoE) reaches `5.996` combined PPL across 2,004 eval tokens (vs `6.007` 8-bit source and `6.644` MLX 4-bit) at `3,855 tok/s` `p2048` prefill, `82.9 tok/s` `B=1` decode, and `154.5 tok/s` `MTP depth=3` with bit-exact `depth 0 == depth 3` parity (#4964).

- Nemotron 3.5 Transcribe on CUDA: chat requests take speech as 16 kHz mono WAV in OpenAI `input_audio` and vLLM `audio_url` parts, up to an hour of audio a request in the model's trained 65,536-token window, with each clip's rows keyed in the prompt cache and MTP drafts running over them; `/v1/models` lists `audio` among its input types (#1632, closes #1549). Thanks to @BobClawblaw.

- Inkling 2 Mini on Metal: the startup line breaks the serve's demand into weights, dense layers and scratch, the state of each stream at the window and what the streams share, beside the room the load limit leaves; which streams and windows start is unchanged (#4705, refs #4274 and #4387).

- Inkling 2 Mini on Metal: the router's and loop gates' dots run a thread per output with main's serial arithmetic (one row keeps main's kernels), so prompts reach the first token about 42% sooner and four streams decode about 64% faster on an M5 Ultra, with identical tokens (#4912).

- LFM3-VL on Metal: a text-only load leaves the vision tower and projector on disk, so it holds only the text weights; replies are unchanged (#3420).

- Kolibri-1 on CUDA: decode rounds of two or more rows replay a CUDA graph captured once a shape, making the eager round's launches, so tokens are unchanged; `TENSORFOLD_KOLIBRI_GRAPHS=0` keeps them eager (#4884).

- Inkling 2 Mini on CUDA: decode experts run a warp over 8 columns with gate and up in one launch, about 3% faster one-stream decode on GB10 on top of #4728, with identical tokens (#4729). Thanks @jschmied.

- Inkling 2: required and named tool calls use the model's own message format, so a request that needs several calls ends after them instead of repeating until max_tokens; a required single call keeps its parsed tool_calls but its token ids change (#4898).

- OCR: `POST /ocr` takes PaddleX's request contract (step 6 of #2440): page results with reading-order blocks, lines and optional word boxes, the whole document's page count kept when processing stops early, and a repeated query refused (#2575).

- XPU: Qwen3.8-27B decode attention computes the twelve exponentials of a key (each of the six heads' rescale and weight) as one 16-lane vector `exp` instead of twelve scalar ones, with the same operands in the same order, so every output byte is unchanged (vector `exp` equals scalar `exp` on all 2^32 float bit patterns and `fmax` on 5.4e8 pairs; token hashes equal to main, drafted and plain, at 7,588, 28,946 and 121,022 prompt tokens). On an Arc Pro B70 `attn_decode` takes 5.5 to 7.5 % less GPU time a drafted round and served drafted decode gains 1.3 % at 7,588 prompt tokens, 3.0 % at 28,946 and 4.9 % at 121,022; plain decode is level. The kernel contract adds a planted control for the vector's lanes (#4651, refs #2543).

- Flash Next on CUDA: `TF_FLASHNEXT_WINDOW_CHECK=1` (default off) runs a boot self-check that measures the widest verify window whose every row's scores equal its one-token step on that machine, and a lone stream's copy window then grows past the shipped 32 rows to at most the 48 the pending-row log holds; a check that cannot run, fails or proves nothing past 32 leaves the window at 32, and with the switch off every buffer the window sizes is main's (#4075). Thanks to @BadAd84.

- Inkling 2 Mini on Metal: the routed experts and the combine run one thread per output with the same serial arithmetic, so one-stream decode is about 16x faster on an M5 Ultra and 17x on an M3 Ultra, with identical tokens (#4894). Thanks @sethforprivacy for the grid idea.

- Qwen 3.8-27B on XPU: Arc Pro B60 cards open through device detection when no B70 is found; explicit overrides and the B70 default are unchanged (#4802).

- GLM on Metal: `GLM_POOL_TOKENS` sizes the shared latent pool apart from each stream's `--context` window, so one Mac's streams can share a 2M-token pool with zero output-token differences (#3906). Thanks to @gilby.

- DeepSeek-V4.1 on Metal: `TF_DSV41_ROUND_PROF=1` times every decode round (host prepare, encode, wait and choose, each command buffer's GPU span and the gaps between them, and the drafter's ingest, propose and finish) and logs mean, p50 and p95 by slots, rows and drafted or plain every 4096 rounds and at close; it is off by default and changes no token (#2951, refs #2984). Thanks to @gilby.

- Qwen3.8 on CUDA: `TF_QWEN_PDL` is now on by default on sm_12x GPUs (GB10, RTX 50 series), so the ModelOpt NVFP4 lanes and the qwen35 glue kernels use programmatic dependent launch with tokens unchanged; other GPUs keep plain launches, `TF_QWEN_PDL=1` still turns it on from sm_90 and `TF_QWEN_PDL=0` turns it off (#4881).

- Tests: the prose benchmark's two concurrency cases hold their mock streams long enough that a busy CI host can no longer fail them (#4930).

- Lanes: the shared host sampler behind Flint, Llama, Kimi K3 and MiniMax-M3's draws (`gpu_rule`, `gpu_full`) keeps a draw's best 1,024 candidates in one bounded heap pass instead of sorting every logit of the row, so a draw over a 201,058-token vocabulary takes 0.11 ms where the sort alone took 15 ms; the kept candidates, the row maximum and every drawn token are the full sort's bit for bit (a test compares them with a full-sort reference on tied, NaN, infinite and zero rows), and 160 seeded requests give the same token ids. On an M4 Pro a sampled stream of a model with that vocabulary decodes at 29.2 tokens a second where it did 21.2, and four streams at 56.1 where 33.5; greedy is unchanged, and the four families' own timings were not measured (#4744).

- Inkling 2 Mini on Metal: DSpark drafting uses the 1/sqrt(128) attention scale and reads the recurrent step's kappa as FP32, so one-stream draft acceptance on an M3 Ultra rises from 3% to 55% and drafted decode is about 56% faster; replies are unchanged (#4447). Thanks @sethforprivacy.

- Hy4-flash: a host weight map for its ModelOpt NVFP4 build (groups of 16, no KV quantization), with the build's recipe and quality notes; serving it comes in later slices (#4110). Thanks @atakann.

- OCR: `POST /ocr` takes docTR's request contract (step 5 of #2440), with each page's response naming its file (#2574). Thanks @laudney.

- Inkling 2 Mini on CUDA: expert weights are staged a warp at a time in 128-byte rows with each expert's NVFP4 factor read once, so one-stream decode is about 70% faster on GB10, four streams about 60% faster and long prompts reach the first token about 25% sooner, with identical tokens (#4728). Thanks @jschmied.

- MiniMax-H3-Image on CUDA: `tf-h3-image-prompt-cuda` runs the prompt path (Qwen3-VL to layer 50 and the token refiner) and `tf-h3-image-decoder-cuda` the image decoder, each writing the file its Metal sibling writes and carrying a self-test against the host's float64 reference (#3733). Thanks to @plotarmordev.

- Flash Next on CUDA: the fused read-out is now the default, making prompt processing about 3-5% faster on GB10 with identical tokens; `TF_FLASHNEXT_READOUT_FUSED=0` keeps the old path (#4799). Thanks @BadAd84.

- Ripple-65B-Preview on Metal: `--drafter` takes the publisher's DFlash2 drafter (`ricursiveAI/Ripple-65B-Preview-DFlash2`) beside either release, with drafted replies equal to plain ones; with the drafter the server opens two streams unless `--parallel` is named, and refuses a named `--parallel` above 2 (#2260, fixes #2259). Thanks to @BobClawblaw.

- Inkling 2 Mini: `enable_thinking: false` and `reasoning_effort: "none"` now reach the chat template as thinking effort 0 instead of the default 0.9; thinking-on replies are unchanged (#4876).

- Inkling 2 Mini on CUDA: the loop gate runs as a down half and an up half, so one-stream decode is about 28% faster on GB10 with identical tokens (#4697). Thanks @jschmied.

- Tools: `tools/bench_prose.py` measures decode on distinct natural prose, cache-format loss and long-context recall against any server, and counts a result only with matching token evidence (#4797). Thanks @GrgaPalcic.

- GLM Metal: one-Mac GLM-5.3-Flash prefills short remaining work first by default, cutting a short reply beside a long prompt from 6.11 s to 3.56 s (41.7%) with long-prompt TTFT within 1.2% (#3903, refs #3152). Thanks to @gilby.

- GLM on Metal: `GLM_ROUND_PROF` reports per-round host and GPU time sums (#3894). Thanks @gilby.

- Server: `/v1/completions` takes OpenAI's legacy `echo`: the prompt's text, and with `logprobs` each prompt token's entry (`null` for the first), ahead of the reply's unchanged entries, for evaluation harnesses that score a prompt; `max_tokens: 0` with `echo` returns the prompt alone, and engines without `prompt_logprobs` refuse `echo` by name (#3526).

- MiniMax-M3 on CUDA: `TF_MINIMAX_GRAPHS=1` (opt-in) runs the decode verify window from one CUDA graph, re-recorded with each round's arguments and updated in place, so every kernel sees the same arguments as the eager path and tokens are unchanged (#4610).

- Server: `POST /v1/prompt_cache/flush` takes an optional `retain` count that keeps the most recently used prompt states in RAM and on disk; without it the flush is unchanged (#4856).

- Flash Next on CUDA: the pass scratch now has room for the MTP head's own rows, so a 128 to 1,023-token prompt with drafts on no longer writes past it (#4801). Thanks @BadAd84.

- Core KV pool: a host tier keeps logical pages in host RAM behind device frames, with leases, pins and per-page dirty tracking; it refuses empty or partial geometry before it allocates, and the ranks' lockstep check covers dirty pages (#1501, refs #1113). Thanks @BlivionIaG.

- GLM-5.3-Flash on CUDA: `TF_GLM_VISION_FUSED=1` (off by default) runs the image tower's attention on the shared full-attention vision kernel instead of two cuBLASLt products around a softmax; its sums run in another order, so replies to prompts with images can differ from the default path, which is unchanged (#3790, refs #3614). Thanks to @ultradaoto.

- `tensorfold start` selects a fitting catalog model, downloads it with consent, starts a local server and checks its reply; startup, chat, pull and the managed server's log keep API keys out of output (#4852).

- Qwen3.8-27B on Metal: on M1-M4, a prompt that runs alone takes the prompt frame's rows per pass (512 by default, or `TF_PROMPT_ROWS`) instead of 128 when the prompt attention kernels build; a prompt beside a decoding request stays at 128 rows a pass before M5, and decoded spans, verifies and trees keep their 128-row limit (#2916, fixes #2907).

- CUDA: an `sm_110` product target serves Qwen3.8-27B text on one Thor GPU (MLX 4-bit and NVFP4, with DFlash2) and refuses any other geometry (#4796). Thanks @IF-YFXJ.

- OCR: `POST /ocr` now answers LiteParse's OCR server contract, with one text item per line and its box in page pixels (#2573). Thanks @laudney.

- H3 on Metal: transformer products run on the `h3_gemm_32x64` kernel in 64-row bands and the decoder decodes 64 tiles a pass, with sums unchanged (#4641).

- CONTRIBUTING: exactness is bit for bit. A changed reduction order or rounding point must keep every output bit, by default and with any switch on; an FP64 reference no longer makes a different result acceptable (#4888).

- Hy4-flash: host-side weight map, TP=1/2/4 partition and Engram FP8 row codec for the official W8A16 FP8 checkpoint, with refusal tests; serving follows in later PRs (#4827). Thanks @GrgaPalcic.

- TP: the 4-rank RoCE ring relay forwards each half as soon as it arrives, lowering gather latency with the opt-in relay; bytes are unchanged (#4798). Thanks @GrgaPalcic.

- Flash Next on CUDA: `TF_FLASHNEXT_WINDOW_GRAPH_PARITY=1` keys the verify-window CUDA graph on which of the two swapped state buffers a round uses, so full-accept rounds replay a resident graph instead of refreshing it; a counter reports graph updates and replays; off by default (#4492).

- Qwen3.5 on CUDA: shared prefixes are saved at page boundaries, and `TF_QWEN_KV_SNAPSHOT_GPU=1` keeps prefix snapshots on the device instead of pinned host memory, falling back to host snapshots when device memory is short (#4473).

- Kernel contract: MiniMax-H3-Image's 19 Metal kernels register with the contract, in 31 registrations with 34 planted controls, instead of being gated only by each tool's own self-test (#2808).

- MiniMax-H3-Image on Metal: `tf-h3-image-prompt` writes a whole text-to-image case from a size and a seed (the canvas, the size and the seed's starting rows), so text to image runs end to end with TensorFold's own tools, and `tf-h3-image ... free` exits 0 when there is no reference to gate against (#2781).

- Flash Next on Metal: `TF_FN_GX_SHARED=1` (opt-in) routes eligible shared rounds through the existing bit-preserving grouped expert kernels; off keeps per-pair launches (#4834).

- Metal: the two pairs of u32 copy kernels build from one source, with the kernels unchanged (#4740). Thanks @jschmied.

- CUDA and HIP: one core gate decides `--vision` at startup: `--vision` on a checkpoint without a vision tower is refused as "--vision given but this <model> checkpoint has no vision tower", on Qwen3.5 on HIP (which served text) and Flash Next on CUDA too; LFM2 on CUDA loads its tower only with `--vision`; a cluster model's `"vision"` that is not true or false is refused, and the System One picture refusal now says to start with `--vision` (#3456). Thanks to @jschmied.

- Qwen 3.5 diagnostics: large output files are written in chunks of at most 256 MiB, with the same bytes in the same order (#4296).

- Lanes: window-cost tables are measured in interleaved sweeps and saved tables are repaired at startup inside a fixed time budget; a table with no valid timing is refused. Tokens unchanged (#4755).

- Drama 3 on CUDA: semantic guidance (`--cfg-gamma` and the other guidance flags) now works, as it does on Metal (#4153). Thanks @plotarmordev.

- Server: `TENSORFOLD_PRIORITY_AGE_MS` (default 0, unchanged order) lets a background request that has waited that long start before foreground work, without letting any request wait forever (#4833).

- MiniMax-M3 on Metal: shared decode rounds of 12 to 32 rows are timed at load instead of priced at 2x and 4x the 8-row window, so window choice uses measured costs; tokens are unchanged, and a `--context` under 256 tokens leaves those rounds untimed instead of failing to open the model (#3120).

- Tools: `tools/exact_restarts.py` checks the exact path end to end, comparing token ids across fresh restarts, `--parallel` levels, busy versus alone requests, and drafting on versus off (#4574).

- Gemma 4 on CUDA (assistant and DFlash drafters) and one more MoE family's CUDA loader: loading now refuses a checkpoint with tensors the engine never binds, each scoped to its own directory or prefix (#4566).

- Flash Next on CUDA: `TF_FLASHNEXT_GDN_CHAIN_TPR=1` runs short verify windows (under 64 rows) on the existing two-threads-a-row GDN chain kernel, which keeps the same bits with one shuffle level instead of five; off by default until the GB10 measurements (#4484).

- CUDA qmmf: `TF_QMMF_HALF_BN=1` uses half-column (32-wide) tiles for FP4, FP8 and FP8-group GEMVs on GPUs with many SMs, splitting only along output columns so each output keeps its accumulation; GB10 behaviour is unchanged when off (#4533).

- Inkling 2 Mini: native serving on CUDA (one rank, NVFP4 and MXFP8 experts) and Metal, with kernel contracts on both (#4387).

- Flash Next on Metal: `--ssd-experts GIB` now fits an oversized SSD expert pool to the load ceiling instead of refusing the load; nothing changes without the flag (#4811).

- Metal on M5: 5-bit and 6-bit group-64 checkpoints get split-plane storage and register-direct lane kernels (#4419). Thanks @gilby.

- Qwen3.5/3.8 on CUDA: `TF_Q35_GROUP_PROJ=1` runs same-input projections (MLP gate+up, GDN qkv+z and a+b, attention q+k+v) as segments of one qmmf launch, each keeping its own split-K and K-slice accumulation, so every output is computed exactly as by its own launch; off by default (#4515).

- Drama 3: the GB10 check script passes again after #4144. A PCM-only difference within one 16-bit step is reported, and every exact check still has to pass (#4463). Thanks @plotarmordev.

- GLM-5.3-Flash on Metal: the rows-store staging permit is now sized from the model's whole image at the window, so deep saves past 1 GiB are kept and a restarted server resumes instead of prefilling again (#4216). Thanks @devopsfortunato.

- Inkling 2 on HIP: attention kernels under the kernel contract (#4633).

- Qwen3.6-35B-A3B on Metal: the text-only checkpoint serves on the routed expert path, `--vision` refuses it by name, and `tf-qwen27-run --stages DIR` writes each layer's stream for a float64 comparison (#3239). Thanks to @cshintov.

- Metal Qwen3.8-27B with MTP drafts: `TF_Q27_MTP_GPU_PICK=1` runs each MTP absorb in one command buffer and picks draft tokens on the GPU, removing two blocking waits per absorb and the CPU pass over the vocabulary; off by default (#4570).

- Idol: octree and decode-trace allocation failures now unwind cleanly and free what they hold, with successful output unchanged (#4304).

- Idol runs end to end natively on M5 Metal: `tf-idol-generate` takes one preprocessed picture through DINOv3, the FLUX.2 VAE, the denoiser's 50 guided steps and both decoders to a 3DGS PLY and camera. On an M5 Ultra it is 29.1 s against 95.4 s for the SDK's IdolPipeline on MPS (excluding its preprocess), the denoiser 27.5 s against 93.9 s, at a 2.71 GB peak footprint against 12.88 GB. Given the SDK's starting and VAE noise the PLY's points sit as close to the SDK's as sampling resolves, and the camera's angles within 0.006 rad (#1780, after #1773, #1774 and #1775, for #1757). Thanks to @jayleaton.

- Flash Next on CUDA: the MTP draft rows' best value, first id and log-sum-exp run over 32 one-warp blocks a row in place of one 1024-thread block, with the same bytes (#4632).

- Desktop: the app typecheck passes again after two engine types were restored (#4829).

- GLM on CUDA: a prefill cancelled between chunks keeps its completed shared-cache prefix (#4694).

- Ling-3.0-tiny on ARM CPUs: an exact decoder for the published 4-bit GGUF, built and launched on aarch64 Linux (#4266).

- DFlash2 drafter on CUDA: `TF_DFLASH_QL_SPAN=1` reads only the vocabulary span the drafter uses from an NVFP4 or FP8 target lm_head, and `TF_DFLASH_GRAPH=1` captures the drafter's hold and absorb steps in CUDA graphs; target outputs and accepted tokens are unchanged; both off by default (#4516).

- Flint on Metal: a shared round's sampled rows draw in one launch instead of one serial launch a row, with the same tokens (#4780).

- HIP Qwen: use the policy prompt step on lone RDNA 3.5 iGPUs while preserving admitted streams and requested prompt caches (#4207). Thanks to @AbrahamCete.

- MOSS-Image contract: the reference for `tf_me_conv` now follows fp32 `expf` overflow, so its sums check no longer fails on inputs near -89 (#4794).

- HIP decode: multi-row rounds weigh each slot's rows from one read of their values (#4754).

- H3 on Macs: long image renders give way to live speech on the GPU (#4650).

- GLM TP=2 decode on CUDA: `TF_GLM_WIDE_EXPERT_TILE=1` runs routed-expert down for decode windows wider than 16 rows with the 64-pair factored tile that matches gate-up, keeping each output's K order; off by default (#4565).

- Qwen 3.5 on Metal: `TF_QWEN35_CHUNK` sets the prefill chunk size for measurement; the default stays 128 rows (#3762).

- CUDA: Ripple-65B-Preview (ricursive) serves on the native engine from the publisher's NVFP4 release as published, with prompt chunks and decode, lane rounds as CUDA graphs, greedy and sampled draws, kept states and the prompt cache; the bf16 release is refused by name, and structured output and forced tool calls are refused until masked sampling lands (#2302, fixes #2300). Thanks to @jrb-ai.

- GLM-5.3-Flash on CUDA: with `--learn-conversations`, conversation states are kept on disk through the rows store, so after an eviction or a restart the next turn reads its state back instead of prefilling the whole conversation; at TP>1 every rank's part goes to rank 0's disk, so a state is read back on every rank or none (#1411, fixes #1312). Thanks to @wojo.

- Qwen on Metal: with `TF_Q27_KV_GROW=<rows>` (a multiple of 16; 0 or unset is off) a serve's K/V slots start at that many rows, grow as their streams do and give the rows back when a stream ends, and drafter tap rings grow the same way; replies are byte-identical with it on or off (#1896). Thanks to @grantoverton.

- Qwen on Metal: the 9B's DFlash (v1) drafter is read and served with `--drafter` beside DFlash2; its ring keeps fused rows (8 KiB a token instead of 64 KiB), its full-attention layer sees the whole served context, and the serving and startup lines name it "DFlash" (#1896). Thanks to @grantoverton.

- LFM3 on Metal: warm turns under `TF_LFM3_METAL_WARM_TURNS=1` (opt-in), so a tool loop whose re-rendered history changes mid-conversation re-prefills only from the first changed token, with outputs identical to a fresh run (#4585).

- GLM, MiniMax and Nemotron on CUDA: each is placed by `--tp`, `--rank`, `--master` and `--master-port`, and `--master` with `--master-port` sets `NCCL_COMM_ID` when it is unset (a different one refuses); `TF_GLM_RANK`/`TF_GLM_WORLD`, `TF_MINIMAX_RANK`/`TF_MINIMAX_WORLD` and `TF_NEMOTRON_RANK`/`TF_NEMOTRON_WORLD` still work as aliases until 1.4.0, with a start-up warning, and a flag and an alias that differ refuse (#2919, part of #2560). Thanks to @laudney.

- Gemma 4 on Metal: a new stream's prompt fills one chunk per call at the same chunk cuts as before, with other streams' decode rounds running between chunks, so a long prompt no longer freezes their replies; a cancel between chunks keeps the last finished chunk, and a drafting stream's drafter takes each chunk's tapped rows as it lands (#3025, fixes #3021).

- Qwen3.5/3.8 on CUDA: `TF_QWEN35_ATTN_ALL_ROWS=1` sends multi-row BF16 decode windows to the existing rows attention kernel at every context length (it already matches the one-row kernel's score and reduction order), removing the dead second launch below 8K; off by default (#4496).

- Tests: a GB10 check compares Qwen CUDA prompts run in one pass against 512-row capped cuts with a second stream live, byte for byte and over the next 64 greedy tokens (#4586).

- Flash Next on Metal: `TF_FLASHNEXT_BATCH_GDN_WIDE=1` runs 8- and 16-row batch segments on the existing non-replay GDN kernel instead of the recorded pipe; off by default until the M3 and M5 checks (#4489).

- Host status: the lane host's status read copies a snapshot the engine thread publishes, so a monitoring client polling the status no longer holds the lock every decode round takes; a torn read retries and the round waits for no reader (#4525, refs #3200).

- Qwen3.8-27B family on Metal: tied embedding heads are accepted under `TF_QWEN27_TIED_HEAD=1` (opt-in), binding the output projection to the embedding weights; small tied Qwen shapes still wait for their own size qualification (#4519).

- Server: `tensorfold capabilities --json` now lists `TENSORFOLD_PARALLEL` and the other environment variables `serve` honours, so the desktop app's Engine variables page accepts them (#4588, fixes #3684).

- Tests: host tests record where capped prompt chunks cut while another stream is live, family by family (#4579).

- Tests: the lone-driver third-prompt test no longer hangs when its poller is descheduled (#4783).

- Lanes: the opt-in shared price log also covers the shared-drafts grant path (#4686). Thanks @eXsoR65.

- Qwen3.8-27B on Metal: Macs with tensor units that are not Ultras (an M5 Max, for example) now take 8-bit prompt chunks in row blocks, one dispatch for many 16-row windows, as Ultras already did, instead of re-reading the weights for every 16-row window; Ultras are unchanged (#3280, refs #2851). Thanks to @scchumbletech.

- Metal: Nemotron, Qwen3.8-27B and LFM2 build their prompt pick kernels from one source, with tokens unchanged (#4739). Thanks @jschmied.

- Draft depth: a lone stream with a fixed-block drafter, such as Inkling 2 Mini's DSpark, is now priced for the full block it runs, as shared rounds already were, so single requests propose full blocks (#4457). Thanks @gilby.

- Docs: the runbook says GLM-5.3-Flash on Metal shares 16 rows between streams, so drafts fill only the rows left over (#4722). Thanks @SashaMIT.

- Docs: the credits say the native CUDA engine serves EXL3 packs (#4743). Thanks @Bizuayeu.

- Metal: Nemotron's offline build uses the shared expert kernel sources, and two duplicate files are gone; the kernels are unchanged (#4738). Thanks @jschmied.

- Docs: a plan for Inkling 2 Mini on CUDA and Metal in slices a contributor can claim (#4274). Thanks @akol1.

- Docs: the Flash Next HIP recipe adds the measured four-rank serve path and fixes its receipt link (#4669). Thanks @timmyit.

- Desktop: the app changelog lists the Room, Kanban and saved-bot changes (#4376). Thanks @garvrao80.

- Speech: Drama 3 voice startup and listing move into one module, and speech sampling can take a caller's defaults and top-k ceiling; existing limits are unchanged (#4609). Thanks @BobClawblaw.

- Tests: the CUDA Idol decoders' contract reference rounds tiled attention's P to fp16 at each 64-key tile's running maximum, as the kernel and torch's CUDA flash and memory-efficient attention do, instead of at the final maximum, which went red at 16x1000x65 on an RTX 5090; a host test checks it against an fp32 online-softmax simulation, and the decoder self attention's gate 4 computes its alike keys' outputs once instead of for all 8,192 tokens (#4508, after #1858). Thanks to @AIFlowML.

- Docs: the optimization ledger's cells catch up with PRs that landed since it was last updated (#4580). Thanks @jschmied.

- Unlimited-OCR-2: a cancelled request now stops before image encoding, between images and between decoder prefill chunks instead of running the whole prefill; uncancelled replies are unchanged (#4528).

- Lane host: under stepped prefill, a waiting stream no longer pins its kept prompt state, so another stream's cache can't be allocated past the budget; an evicted state is looked up again before the first call. Tokens unchanged (#4751).

- Tests: a per-template tool-call conformance test renders tool definitions, round-trips calls and results, keeps multi-call order and rejects malformed calls for every chat template family we ship (#4555).

- Server web fetches: hostname lookup now uses the shared bounded resolver, so a request's deadline holds even when the system lookup is slow, and long answer lists are read while they arrive (#4551).

- Qwen 3.5 and 3.8: one EOS rule for every family reader, and qwen27 now reads `generation_config.json`, so its stop tokens match the served set on the ten configs that declare `<|im_end|>` (#4678). Thanks @devopsfortunato.

- Nemotron on CUDA: `TF_NEMOTRON_WIDE_ROUNDS=1` (opt-in) runs decode rounds of up to 16 streams; +2% to +6% at 16 streams on a GB10, tokens unchanged; off changes nothing (#4741).

- macOS: the native server links `memcpy` from libSystem again (Hy4-flash config parsing no longer pulls in compiler-rt), and two macOS-only tests match current behaviour (#4736).

- Metal: the row projection picks its narrow or wide kernel per chip (generation plus Pro/Max/Ultra), so an M5 Max no longer runs 8-row and wider windows on the kernel that is slower there; M5 Ultra and unlisted chips are unchanged, tokens unchanged (#4730, refs #3396). Thanks to @Spectre056 for the M5 Max measurements.

- Metal: a stream whose setup fails partway no longer leaves the prompt cache smaller by its bytes in Llama, Ripple, Spark2.5, Flint, Step-5 and MiniMax-M3 (#4731).

- CUDA: `TF_CUDA_POOL_AFTER_WARMUP=1` (opt-in) sizes dense Qwen3.5's still-empty KV page pool again after warm-up, from the free memory then measured under the same reserve and cap, so pages the first plan held back for warm-up become KV capacity; `/memory` reports the decision; tokens are unchanged, and other modes keep today's pool (#4591).

- Gemma 4 on CUDA: `TF_GEMMA4_ARGMAX_GRAPH=1` (opt-in) captures the greedy verify round's argmax in the target graph, skips the token download greedy rounds never read and uploads per-forward metadata from pinned memory; same kernel and inputs, so tokens are unchanged (#4616).

- Nemotron on CUDA: a new prompt is filled a chunk at a time between other streams' decode rounds, so a long prompt no longer stalls replies already streaming; tokens unchanged (#4700).

- Qwen3.8 on CUDA: `TF_QWEN_PDL=1` (opt-in here; #4881 makes it the default on sm_12x) uses programmatic dependent launch on the ModelOpt NVFP4 lanes and the qwen35 glue kernels; about 1.5% faster decode and prompt on a GB10, tokens unchanged (#4706).

- Lanes: drafted lone streams in families that opt in to copy pricing are priced as in 1.3.3 again; up to 2.5% faster at 4 code streams on M3 and M5 Ultra with the DFlash2 drafter, level elsewhere, tokens unchanged (#4688).

- Lane host: score requests and server shutdown wait on their own conditions, so neither can hang when a timed waiter on a shared condition times out with a wake pending (#4690).

- Flash Next on Metal: `TF_FN_GX_GATEUP_MB2=1` (opt-in) decodes each expert's gate/up weights once for two rows; about 2% faster at 4 code streams on an M5 Ultra, tokens unchanged (refs #1486).

- Docs: AGENTS.md, CONTRIBUTING.md and the ATC instructions say what installing ATC does and pin it to a tag, explain what a public check-in sends, and have agents ask before one: without the human's yes they pass `--local` (#4235). Thanks to @squirtymcgirt.

- Pull: a refused proxy or timeout setting is named correctly on every configure; the name no longer carries over from an earlier failed one (#4677).

- Qwen3.8-27B on Metal: `TF_Q27_DFLASH_ABSORB_BATCH=1` (opt-in) absorbs drafter rows for 2 to 8 streams in one pass; about 1% faster at 2 and 4 streams on M3 Ultra, tokens unchanged (#4629).

- Lanes: lone-stream copy pricing refuses an empty chance list by name, keeps the unpriced width for a zero or non-finite measured cost, and does nothing when copies are off; tokens unchanged (#4668).

- Tests: the DeepSeek-V4.1 chat and fixture host tests set the schema-prompt and tool-grammar settings they assume, so a value in the shell's environment can't move their goldens (#4655).

- Qwen3.8-27B on Metal: `TF_Q27_DFLASH_ADAPTIVE_BLOCK=1` (opt-in) lets a lone stream draft 8 or 16 DFlash2 block rows by how deep its recent rounds landed; one-stream chat about 2.5% faster on M3 Ultra, tokens unchanged (#4628).

- Metal on M5 and later: row projections take the wide kernel from 8 rows instead of 4 (a per-generation cutover table), for #3396's sampled 2- and 4-stream slowdown; replies keep their tokens, and a `tf-row-cutover` bench measures the cutover per chip (#4617, refs #3396).

- Desktop: Discover shows a model as installed again once its selected revision matches the one it would download (#4313 compared the snapshot path, not its sha), and the room worker test lists the ticket bot's reviewed imports (#4606).

- Tests: the admission HTTP stress test waits for its choices to submit before a client walks away, so it no longer fails on loaded hosts (#4654).

- Sessions: the tier thread's job runner can no longer lose a wakeup and sleep with a job queued (which could hang a request's settle or the store's teardown when async I/O is on) (#4653).

- Qwen3.5/3.8 on CUDA: `TF_Q35_DFLASH_ABSORB_BATCH=1` (opt-in) absorbs a DFlash2 round's streams in one pass, reading the drafter's weights once a round; about 1-2% faster at 4 streams on GB10, tokens unchanged (#4648).


## 1.3.4

- Lanes: #3728's lone-stream copy pricing applies only to a family that opts in and serves without a model drafter (Qwen3.5/3.8 on HIP with copies only), so copies-only decode on AMD Strix Halo keeps 1.3.3's speed, while streams with a model drafter price their drafts as before; tokens are unchanged.

- `tensorfold pull`: a socks or https:// proxy in `HTTPS_PROXY` or `ALL_PROXY` is skipped with a warning and pull connects directly, as 1.3.3 did, instead of refusing the pull (http:// proxies unchanged).

- Server: `response_format: json_object` with `grammar_budget: true` works again on large vocabularies: the server's fixed `json_object` rule gets budget limits sized to it (computed once per tokenizer), while every client-supplied grammar keeps the limits from #4378; a budget refusal now names what it hit (work, edges, bytes, timeout or busy slots) (#4615, follows #4378).

- Pull: `tensorfold pull` no longer stops with "detecting network configuration failed" after 64 distinct resolved addresses on a long pull; a full address table replaces its oldest entry (#4621, follows #4140).

- Metal: a checkpoint file span of 16 GiB or more loads; each `pread` asks for at most 1 GiB, since macOS refuses a count above INT_MAX (#4435). Thanks to @sethforprivacy, and to @markyu0401 for the first fix (#4433).

- HIP: a DFlash2 hold runs only the rows its drafts need (a frame takes its deepest stream's drafts plus the pending row, within the block), and a draft's marginal cost is measured at load to price holds (0.56 ms a draft on gfx1151 against the full block's 1.73 ms), so the depth rule prices shared rounds at what a hold costs; the 27B recipe's DFlash2 figures are refreshed on current main, and nothing changes without `--drafter` (#3918, fixes #1563). Thanks to @AbrahamCete.

- GLM TP=2 prefill on CUDA: `TF_GLM_PAIR_EXPERTS=1` (opt-in) runs one grouped routed-expert pass per prompt pair with 128-row items, so experts with many tokens read their weights once, and each rank passes its own FFN partial under the default split reduction, so tokens match the unpaired path; prompts +15% at 2K and about +5% at 8K and 32K on two GB10s; off, nothing changes (#4493, #4619).

- Tests: requests with `n` from 2 to 16 give back every `--max-inflight` and per-key place on each way they can end (done, disconnect, a failing choice, 429, 400, cancel, shutdown), plus a seeded concurrent disconnect case (#4602).

- Tests: the Nemotron HIP page-fault suite compiles again (its fixture builds ids through `hip_serve.pages`), and the Flash Next recipe says the scale index runs on every Mac since #4547 (#4605). Thanks to @AIFlowML.

- Server: tool-call arguments whose text contains `NaN` or `Infinity` (Qwen XML, GLM, Gemma, MiniMax string values, LFM2 Python strings) parse again; only values read as JSON refuse the non-finite literals. LFM2 tools with parameters named like schema keywords (`pattern`, `format`, `not`, `if`) are supported again (#4604, follows #4378).

- MiniMax-H3-Image on Metal: `tf-h3-image-server` loads the prompt encoder, transformer and decoder once and serves one text-to-image request per input line, keeping the weights resident between pictures (#3718). Thanks to @plotarmordev.

- Prompt cache: the fork rule picks its extra resume mark only from kept prompts with the request's `cache_salt`, as every other lookup does since #4504; unsalted requests are unchanged (#4601).

- Qwen3.5 on CUDA: the start-up line and the prompt cache's recorded pass size say the rows the engine actually passes, 4096 by default and 8192 with `TF_QWEN35_CHUNK_SOLO=8192`, instead of 8192 always; nothing else reads the value, so tokens and behaviour are unchanged (#4600).

- Server: the tokenizer memo now has its own allocator, so requests that add memo segments no longer leave allocator buckets behind on aarch64 Linux (#4455, thanks @bikepresentball).

- Pull: `tensorfold pull` honours the proxy environment on every hop of a redirect (`https_proxy`/`HTTPS_PROXY`, `http_proxy`/`HTTP_PROXY`, `all_proxy`/`ALL_PROXY`, lower case first, and `NO_PROXY` for exact hosts, domain suffixes and ports), tunnels https names through a real `CONNECT` under std's HTTP and TLS (only `http://` proxies, others refused naming the variable), and bounds every connect with `TENSORFOLD_PULL_CONNECT_SECONDS` (default 30) and every read with `TENSORFOLD_PULL_STALL_SECONDS` (default 60), where a stalled file resumes from its `.incomplete` bytes with a Range request up to three times and a failure names the proxy's scheme, host and port, never its credentials (#4140, part of #3692).

- Server: `/v1/audio/speech` adds `wav24`, `wav32f` and `flac`, with an optional `sample_rate` and `channels: 2`; the default `wav` and `pcm` replies stay byte-identical and `mp3`, `opus` and `aac` are refused by name (#3138).

- GLM-5.3-Flash on CUDA: `TF_GLM_MOE_DIRECT=1` (off by default) runs a decode window's EXL3 experts without their two row copies and the shared expert's slot write, summing the slot rows bit-equal to the default path, so replies are unchanged (#3659, for #3570). Thanks to @ultradaoto.

- HIP: `serve` with `--drafter` runs Qwen3.8-27B's DFlash2 drafter on the HIP engine through the lane core, where it was refused, and the drafter's weights and per-stream contexts count in the memory plan (#3665, refs #1563). Thanks to @AbrahamCete.

- Hardening: tool-call parsing, streaming parsers and grammar compiles bound their work and validate arguments before emitting them (#4378).

- GLM-5.3-Flash on Metal: every resident kept state is staged to disk while its borrowed rows can still be read, whatever `--spill-gib` is set to, so a long conversation's disk copy no longer stays at an older depth and later turns resume from the newest state (#2755, refs #2669).
- GLM on CUDA: programmatic dependent launches follow one policy: the compute capability is known before GLM's lane, KDA and matmul modules choose, so below 9.0 they stay off even when asked for, and `TF_GLM_PDL=0` now also makes the Q4 draft-head matmul a plain launch; the default on GB10 (on) is unchanged (#4321).

- Torch `.pth` checkpoints: a tensor whose element count overflows `u64` is refused as a bad archive instead of panicking or wrapping the count (#4322).

- Flash Next on Metal: the 4-bit expert scale and bias index is now built on Macs with tensor units (M5) too; same tokens, 2-5% faster one-stream decode on an M5 Ultra (#4547).

- Tests: the lane host's lone-driver test no longer fails under CI load; its fake driver now hands streams back with their cache settled, as the lane core requires, and its scheduling check no longer depends on timing (#4568).

- GLM on Metal: masked sparse attention, its padding entries and the DFlash2 head's q4 matmul give the float64 reference's NaN and Inf instead of dropping or inventing them, which clears nine known kernel-contract failures; finite outputs are unchanged (#4396).

- GLM on CUDA: with `TF_GLM_PROF=1`, the four profiling traces are created at startup before the server reports ready, so the first prompt no longer pays their setup; profiling-off behaviour is unchanged (#4511).

- Prompt caches: reuse now requires the request's full cache-salt identity in the RAM prefix cache, family device snapshots and Qwen3.8-27B standing slots; disk-restored state also checks the tokenizer and template files; page ownership on HIP fault and adoption paths is singular and transactional (#4504).

- Qwen3-ASR on CUDA (tools only, not served yet): `tf-qwen3-asr` runs a WAV clip through the 0.6B or 1.7B checkpoint (the audio tower, then greedy decode through the Qwen3 CUDA pass the embedding engine runs), `tf-qwen3-asr-forced` teacher-forces a clip on a reference case, and `test-qwen3-asr-host` and `tf-qwen3-asr-check` cover config admission, tensor names, log-mel rows and a float64 tower without a GPU (#2239, refs #2105). Thanks to @jschmied.

- GLM TP=2 prefill on CUDA: `TF_GLM_INDEX_SPLIT=32768` keeps indexer scores, pools and token rows local on each rank below that position (no blocking all-gathers) and own partials are read in place; outputs are unchanged and the default stays 2048 (#4510).

- GLM at TP=2 on CUDA prefill: dense attention runs only on the rows sparse attention leaves untouched when a chunk crosses the dense limit, and prefill skips projections nothing reads (MTP proposal and query-side work); outputs are unchanged (#4499).

- CUDA on unified-memory Linux (GB10): the start-up budget counts the checkpoint's own cached pages as room, so a checkpoint that was just read is not refused for them, without dropping them from the page cache before the load (#4427, refs #3192, #1857).

- Server: chat and completions take `n` from 1 through 16, each choice its own engine request on the one prompt with its own `index` and `tensorfold.seed` (choice 0 keeps the request's seed, so `n: 1` replies are unchanged) and `usage` counting the prompt once; a request with `n` above 1 takes `n` places under `--max-inflight` and `--max-inflight-per-key`, all or none, and gets 400 with `logprobs` or a required tool call, while `/v1/responses` and `/v1/imprint` still refuse `n` other than 1 (#3148, closes #3114).

- Metal: Qwen3.8-Flash-Next and Qwen3.8-27B accept `presence_penalty` and `frequency_penalty`, counting each reply row and its own draft path so drafted replies match undrafted ones; at zero the default path is unchanged. With `--instruct-sampling card` they now also take the card's `presence_penalty` of 1.5, so sampled replies under that flag differ from 1.3.3 (#3145).

- Tests: a lane-host case checks that a third short request queued behind two long ones at two slots starts within two rounds of a slot freeing and then gets its fair share of rounds, with full outputs for every request (#4495).

- Tests: a reusable lane-core gate checks that a request's tokens, stop reason and RNG positions never depend on which other requests share its batch, when they arrive or when they leave (cohorts of 2, 4 and 8, drafts on and off, greedy and keyed, fresh and restored prefixes) (#4491).

- Ripple-65B-Preview on Metal: the native engine serves ricursiveAI's NVFP4 and bf16 releases as published, on M5 or later Macs (M1 to M4 are refused by name), with bf16 caches; `--context` defaults to and stops at 262,144 tokens, and a `thinking_budget` is refused for this model. Every model's `/v1/models` capabilities gain a `reasoning_optional` field, false for all but Ripple (#2231, fixes #2171). Thanks to @BobClawblaw.

- Tests: a lane-core conformance suite pins fresh = resumed cache state, tree windows = plain decode, run-to-run reproducibility, stop reasons and malformed-parent refusal on the host, with a ledger of seven decode invariants in docs/conformance-ledger.md (#4472).

- CI: the root pytest job installs PyYAML, which the workflow-conditions test added in 41177aefad needs, so GitHub pytest runs collect again (#4469). Thanks to @joshuaswarren (#4454).

- Tests: the Flash Next environment table test counts the TF_FLASHNEXT_FUSED_SPLIT switch #3475 added (37 settings), so main is green again (#4467).

- Flash Next on CUDA: after a chat reply a quiet background pass keeps its state so the next turn resumes past the reply instead of prefilling it; the pass runs on one rank and yields when a request arrives (#3219).

- XPU: Qwen3.8-27B decode attention merges its slices with 16 subgroups a head instead of one, adding them in the same order, so every output byte is unchanged (token hashes equal to main, drafted and plain, bf16 and int8 KV). On an Arc Pro B70 plain decode gains 1.8 to 2.0 % at about 8,000 prompt tokens, 14.7 to 16.0 % at about 30,000 and 39.8 to 42.2 % at 121,022; drafted decode is level. The kernel contract registers it as a bit-equal replacement with two planted controls (#3960, lands #2799). Thanks to @Mirrdhyn.

- Flash Next on CUDA: `TF_FLASHNEXT_FUSED_SPLIT=1` (opt-in) runs decode projections that split K over a cluster, at 2,048 output columns or more, on the fused form, adding the K slices in the cluster's order so the bits are unchanged; unset, blank or `0` keeps the current kernels, and Metal and HIP refuse `1` at startup (#3475). Thanks to @BadAd84.

- Host draw: greedy and masked rows scan 64-logit blocks and skip blocks whose mask word allows nothing, on both the row draw and the bounded top-k path; a `test-host-draw-timing` step times a row outside `test` and CI (#2846).

- DeepSeek-V4.1 on Metal: cold prompts read the early Engram rows beside the first rows of a chunk, the Engram row cache keeps more records by default, and the keepalive probes residency while a request runs; prompt bits stay equal to decode bits (#3459).

- drama3: a host test runs the codec's decode and encode schedules over a recording binding and pins their call lists, so a schedule change fails the test without a GPU; the lists are fixtures beside the test and it runs in `test-drama-host` (#2962). Thanks to @jschmied.

- DeepSeek-V4.1 on Metal: `TF_DSV41_CALIB=measure`, off by default, times a draft cost table on the loaded model at start, reports it and prices the draft depth from it, and other values store or read a table; tokens are unchanged, and unset or blank times nothing and keeps the built-in table (#2952, refs #2984). Thanks to @gilby.

- Prompt cache salts preserve every bit of image words after the first key word; a high-bit first word is refused before it can alias text, while salted states remain RAM-only (#3222).
- Server: `cache_salt` on chat, completions, Responses and Messages, and `serve --cache-salt-per-key`, keep kept prompt states apart by salt or API key; a request without a salt is keyed exactly as before and no reply's tokens change (#3222, fixes #3196).

- Tests: the lane host explore test's replay check no longer depends on thread timing; the test thread's idle send waits until no engine yield point is mid-decision, so a seed replays its schedule the same on a loaded runner (#4414).

- Kernel contract: the GLM Metal contract runs to the end on M1 to M4 Macs again (its KDA and index texts carry the pre-M5 define the loader adds), and gate 5 resolves GLM's routed-expert row launches on every Mac instead of stopping with `UnknownLaunch` (#4397).

- Docs: the first world-4 Flash Next receipt on HIP, oQ2-MTP at `--tp 4` on four Radeon AI PRO R9700s, with a same-binary world-2 control run that separates the world effect from engine changes (#4210, refs #2401). Thanks to @timmyit.

- CUDA: GLM-5.3-Flash's latent cache and indexer accept full GLM-5.3's shapes (slice (a) of #3063) (#3949). Thanks to @bjornmonnens.

- Qwen3.8-27B on Metal (M1 to M4): `--mtp-drafts N` loads the checkpoint's MTP head from `mtp-4bit.safetensors` and drafts chains of up to N tokens for every stream, alone or in shared rounds, and `--mtp-confidence` stops a chain below its floor; before, the Metal build refused both flags (#2464, refs #2368). Thanks to @jschmied.

- Flash Next on CUDA: `TF_FLASHNEXT_GATHER_EARLY=1` (default `0`) gathers a shared decode pass's n-gram rows for every lane in one pooled call instead of one call a stream, for passes of at most 64 lanes (wider passes keep the per-stream call); which rows are read and how a row is dequantized do not change, so replies stay main's, and the measured mean decode gain on one GB10 rises to +2.10% at eight streams (#4009). Thanks to @BadAd84.

- Tests: the idle-unload host tests wait on the ticker's event and the manager's condition instead of a 2-second real-clock bound, so a loaded CI host no longer fails them (#4352).

- Tests: three host tests (Qwen3.5 CUDA kept-state read-back, the grammar compile deadline, the chats resume store) wait on events instead of real-clock bounds, so a loaded CI host no longer fails them (#4358).

- Core: exact runtime LoRA overlays (adapter config, target and identity checks); not yet wired to a flag (#4384).
- Hardening: cluster launch, session restore, the app's shell policy, Hub pulls, Web pairing and media downloads fail closed on malformed input. TensorFold Web addresses no longer sign in with `?token=`: the browser gets a one-time sign-in code instead. `tensorfold pull` checks each cached file's digest before reusing it and refuses Hub file lists over 16 MiB and a `config.json` over 1 MiB (#4381).
- Idol's DINOv3 ViT-H+/16 image encoder runs natively on M5 Metal: one 1024 x 1024 image to the denoiser's feature1 in bf16, as idol-sdk's ImageEncoder makes it, from the ungated timm weights (DINOv3 License), which `tools/zig/idol_case.py dino` shows to be Meta's gated checkpoint byte for byte and feature for feature. On an M5 Ultra an encode takes 0.120 s against the SDK's 0.261 s on torch MPS, with a 2.28 GB peak footprint. feature1 and each of the 32 blocks on torch's own input sit as close to a float32 ruler as torch's bf16 run, within the 2x gate; `tf-idol-dino` runs those gates, and its eight kernels pass the kernel contract (#1775, after #1766, for #1757). Thanks to @jayleaton.

- CUDA: Enable dense MTP drafting for Qwen3.5-family targets with compatible checkpoint tensors (#3582). Thanks to @tacosta.

- Docs: the first gfx1201 receipt in the repository, Flash Next oQ2-MTP at `--tp 2` on two Radeon AI PRO R9700s against #2401's 1.2.3 numbers on the same card class, and `docs/recipes/flash-next-hip.md` as the home for Flash Next on HIP (#3608, refs #2401). Thanks to @timmyit.


## 1.3.3

- Kernel contract: the HIP relu² stream tile is checked at 5, 6 and 8 bits in groups of 64 as well as 4, with gates 1 to 4, a planted control for each wider width, and gate-5 records on the four RDNA chips (#3163, part of #3061). Thanks to @gilby.

- Qwen3.8-27B on Intel GPUs: decode and verify attention (`attn_decode`) runs on a (rows, heads, slices) grid, so the tree rows of one key slice run back to back; each work group's arithmetic is unchanged, so replies keep their tokens, and the XPU kernel contract holds `attn_decode` with `attn_merge` to the previous kernels' bytes, with a planted control for the launch order (#2595, refs #2543). Thanks to @SergiioB.



- Docs: the optimization ledger adds rows 34 to 37 (FP8 KV prefill waits, Qwen normalization and head, text metadata uploads and greedy readback), each `failed` on one GB10 against the 3% served-speed bar with equal tokens, and the SM120 follow-up as inconclusive (#4054, fixes #3741). Thanks to @devopsfortunato.

- CUDA: with `TF_ROCE=1`, the RoCE all-gather pairs each peer's stripes with the HCA on that peer's IPv4 /24 (the rule `fabric/tp` uses, now one copy for both) when every rank's plan holds, so three GB10s cabled as a switchless ConnectX-7 triangle take the RDMA path instead of falling back to NCCL; a switch or two ranks keep the same-numbered pairs, and a `TF_ROCE_HCA` of more than two names is refused by name instead of cut to two (#3518, fixes #3411). Thanks to @ultradaoto.

- DeepSeek-V4.1 on CUDA: opt-in `TF_DSV41_COPY_DRAFTER=1` turns on the lookup planner with a copy drafter that ranks matches within a length band by how much continuation they offer, offers 8 drafts and widens to 15 after a round that keeps every copy, and offers a copy only when it is expected to keep at least as many tokens as the other drafter; it is refused when `TF_DSV41_LOOKUP` is off or blank, and unset leaves `TF_DSV41_LOOKUP_PLAN=1` as it was (#2638). Thanks to @christopherowen.

- CUDA: a resumed prompt encodes only the images its kept state does not hold (Gemma 4, Qwen3.5 and Flash Next on one rank), so a follow-up turn skips the vision tower for images the restored prefix already holds; a resume never cuts an image, and at `--tp 2` Flash Next keeps encoding every image as before (#3164).

- Tokenizer: a request gap with no normalized added spelling reuses the tokenizer's memo instead of re-encoding cold, so long multi-message requests on tokenizers with normalized added tokens (DeepSeek-style ones) cost less per call; gaps carrying a spelling keep the mask and every id is unchanged (#2844).

- DeepSeek V4.1 on Metal selects DSpark drafts over the whole vocabulary on the GPU with an adaptive block size (#3405).

- Server: `serve --execution-witness` (off by default) adds `GET /v1/execution/witness` under the `read` key scope: a snapshot naming the running binary, the checkpoint's text files, the serve defaults and `TF_*` settings, the engine's epoch and a per-process instance, or `unknown` with its reason; it needs an API key or `--unix-socket` and hashes only after the server is ready (#2901, refs #2741). Thanks to @kotevcode.

- GLM on Metal: DFlash2 decoding skips inactive draft rows and their tap capture, and the tap mean writes into its ring in place, cutting sampling overhead without changing verified tokens (#4257). Thanks to @gilby.

- MOSS-Image on CUDA: the checkpoint's Qwen3.5 prompt encoder and VAE decoder run beside the transformer, so the native server serves pictures through `POST /v1/images/generations`, the same request twice giving the same bytes (#2281, part of #1573). Thanks to @devopsfortunato.

- MOSS-Image and Step-5: the vision encoders take their RoPE frequencies from the shared exact helper; MOSS-Image's bf16 cos and sin tables change only from row 565, so shorter prompts read the same tables, Step-5's bf16 tables are unchanged, and `zig build test-moss-image-rotary-host` checks the MOSS-Image tables without a device (#1998, part of #1852).

- Drama 3 on CUDA and Metal: the codec's weight map, decoder stage plan and decode and encode schedules live once in `codec_net.zig`, and each backend binds only its own kernels; a new `check-drama-codec-bindings` build step, run by `zig build test`, compiles both bindings on any host, and the waveform and codes are byte-identical to before on the author's CUDA and Metal runs (#2893, refs #2118). Thanks to @jschmied.

- Nemotron and LFM2 MoE on CUDA: the prompt cache keeps a state at each message start by default, so an agent's next request resumes from where its last message began instead of reading the conversation again, within the existing prompt-cache budget and slots (#3696, part of #3617).

- DeepSeek-V4.1 on CUDA (`dsv41-cuda`, a source build): structured output runs on the lane core's token grammars with drafts on: `response_format`, the `guided_*` fields, `tool_choice: "required"` or a named function, and strict tools under `tool_choice: "auto"`; a grammar's stop token ends the reply with `finish_reason` `stop` even with `ignore_eos` (#3026, closes #1664, from #1665). Thanks to @nuk3s.

- Server: with `--execution-witness`, native Qwen3.5-2B on CUDA (one rank, MLX affine 4-bit, text only) attests its path: once the server is ready it reads every checkpoint shard, after stamping the files before the load, and binds them with the kernel images, GPU, driver, family facts and resolved profile values; other engines still read `unsupported` (#2956, refs #2741). Thanks to @kotevcode.

- Server: every image takes a fixed share of the visual-token budget, `--vision-image-tokens / --vision-max-images` (1,024 tokens at the defaults), whatever the request's image count, so a turn that adds an image no longer re-sizes earlier ones and the prompt cache can resume from the first image; a lone image gets that share, not the whole budget, and a budget that leaves no share is refused by name, naming the image and both flags (#2717, fixes #2510). Thanks to @devopsfortunato.

- OCR: GLM-OCR on native HIP serves `POST /v1/ocr`, returning normalized page Markdown with pipe or spanned-HTML tables and `$`/`$$` math, `blocks: []` because it has no geometry, and named refusals for header/footer extraction (#2572). Thanks to @laudney.

- MiniMax-H3-Image on Metal: `tf-h3-image-encoder` turns an edit's reference pictures into their clean rows with the VAE's encoder in fp32 on any Apple GPU, with a selftest of each kernel against a float64 host reference; the reference rules (sizes, crops, grids, encoder layers, clean and anchor rows) run on the host (#2778, on #2775).

- GLM on Metal: vectorized prompt, KDA and indexer kernels on Macs without tensor units cut cold prompt time 5.17% to 5.68% (2K to 64K tokens) with 0/64 token differences (#3921, refs #3152). Thanks to @gilby.

- MiniMax-H3-Image on Metal: `tf-h3-image` runs its transformer (MiniMax H3's, without the audio layers, on M5 tensor units) from a picture case through its six distilled steps, each with its own output head, beside the engine; the VAE's rules (config, tiles and blend, latent statistics, pixels) run on the host, and core/picture gains Pillow's Lanczos-3 resampling. Clip cases run as before (#2775).

- Kernel contract: the GLM record for `df_sumn` under nvcc 13.3 (40 registers) is the one checked; a stale generic 33-register entry no longer overrides it (#4291). Thanks to @Bizuayeu.

- Docs: Desktop's packaged release notes move to `app/CHANGELOG.md`, apart from the engine's, with a link each way (#4284). Thanks to @garvrao80.

- Qwen dense and MoE hybrids on CUDA: opt-in `TF_QWEN_KV_HOST=1` keeps the KV pages in mapped pinned host memory, with the state and verify runs on the device, so a long window can fit on a card with little room left beside the weights; it needs `TF_QWEN_KV_PAGES`, `TF_QWEN_KV_PAGES_ALL=1`, `--parallel 1` and a discrete GPU, takes an optional `TF_QWEN_KV_HOST_GIB` cap, refuses spill, disk snapshots and `TF_QWEN_KV_SHARE` by name, and trades speed for room, since attention reads the pages over the device interconnect; unset, the plan and every path stay as they were (#2637). Thanks to @MaverickKB.

- GLM-5.3-Flash on CUDA: EXL3 `mcg` routed experts load at any whole-bit width from 1 to 8, mixed by projection within a layer, where only 4-bit was admitted, and the prompt expert kernels gain a 3-bit form; the 4-bit path is unchanged (#2094, refs #2093). Thanks to @MiaAI-Lab.

- Qwen3.8-27B on Metal: a lone sampled stream's DFlash2 draft tree ranks its candidates with the stream's own keyed draw, so the drafts follow what the target samples; the target still decides every token, and greedy and multi-stream rounds are unchanged (#3978). Thanks to @hobbesd.

- Lane host: concurrent identical prompts join a leader that is filling a prompt state it will keep, so they reuse its whole fill and return the same tokens they would alone; a prompt whose state would not be kept, a zero budget, the leader's cancellation or a timeout still runs on its own (#3693, refs #3397, #3487). Thanks to @bikepresentball.

- Load prefetch: DeepSeek's checkpoint reader makes the same number of allocations on every run, so the allocation-failure host test passes on macOS (#4344).

- Flash Next on HIP: on one GPU, a prompt's first token goes out before its last chunk's kept prompt states are saved, and they are saved before any later step writes the stream's caches; kept-state copies pass through one pinned 32 MiB buffer, and on Linux each kept state sits on small pages of its own (#3647).

- Server: with `--execution-witness`, `"execution_witness": true` on a chat completion or completion adds an `execution_witness` object to the reply (on a stream, its finish chunk): the witness read when the engine takes the request and again at the end, the SHA-256 of the prompt ids, the resolved request and the reply tokens, the finish reason and a `binding` over them, or `unknown` with a reason (#2958, refs #2741). Thanks to @kotevcode.

- Idol's octree and Gaussian decoders on CUDA, beside the Metal decoders and driven by the same `tf-idol-decode` case driver and gates. The stem, `to_kv` and the head norms run in fp32 and `input_layer` and the head in true fp32 (no TF32), the blocks through the denoiser's CUDA linears and norms. Attention keeps fp32 scores and sums and rounds P to nearest fp16 as torch's CUDA kernels do, fp32 throughout at 8 query rows or fewer as the cases' SDK runs them. The six kernels and 13 controls are registered with the kernel contract (`tf-cuda-test idol-decoder-contract`). It admits sm_121 (GB10) and sm_120 and refuses other GPUs. It compiles for both and its host tests pass; it has not yet run on a GPU (#1858, after #1773 and #1767, for #1757). Thanks to @jayleaton.

- TensorFold Web: the packaged stand-in reports 1.3.2, matching the engine version, so the Web checks pass on main again (#4346).

- Flash Next on XPU: prompt and decode passes run on Xe2 DPAS tile kernels with prompt chunks sized to the solo stream and MTP chains that stop when draft confidence falls, keeping replies bit-exact across chunk sizes (#3603, refs #3583). Thanks to @supernovae.

- CUDA: at `--tp 2` a Flash Next rank now waits for its peer to finish loading before the first collective, up to 10 minutes instead of failing at the collective's 30 s bound; a peer that fails or closes its link ends the wait with `RankDisconnected` (#2972, fixes #2970). Thanks to @swbiggart.

- CUDA: at `--tp 2` a Flash Next rank's control-link wait polls with a 50 µs timeout for its first 50 ms and then blocks as before, so drafted rounds pick up the next header sooner; replies are unchanged (#2971). Thanks to @swbiggart.

- CUDA: `capabilities --json` now advertises `modelopt-mixed` and `modelopt-nvfp4` for the dense Qwen3.5 family, matching the ModelOpt exports its loader serves (#4192). Thanks to @javierbits.
- CUDA capabilities: the dense Qwen3.8-27B row now advertises the ModelOpt exports its loader reads, `modelopt-mixed` (`nvidia/Qwen3.8-27B-NVFP4`) and `modelopt-nvfp4`, beside `mlx-q4g64` and `exl3`; a client that filters on `capabilities --json` no longer hides a checkpoint the engine serves (#4150). Thanks to @Flyinpiz-dev.
- HIP: the gfx12 WMMA step pieces move from `tiles/wmma12_gemm.hpp` into a shared header, `tiles/wmma12_step.hpp`, for the coming gfx12 affine tile; it is only a move, so the kernels' bytes do not change (#3862, refs #2401). Thanks to @millaguie.

- CI: the Zig format workflow runs again on pushes and pull requests; two concurrency settings had left its file with a duplicate key, which GitHub refused (#4339).

- Server: `POST /v1/prompt_cache/flush` drops the prompt states the server keeps for resuming conversations, in RAM and on disk when it keeps them there (`--prompt-cache-disk`, `--learn-conversations` or `--spill-gib`), once no request is running, so replies in flight are unchanged; it needs a full or `[admin]` key when API keys are on (a loopback caller without keys), answers 503 if requests have not ended within 10 minutes and 501 on an engine without the prompt cache, and leaves `--learn`'s shared-prefix states on disk (#3210, fixes #3183).

- DeepSeek V4.1 on Metal keeps sampling scratch between picks and scans greedy logits in vectors with the same chosen IDs (#3288).

- Flash Next on CUDA: a bf16 language head's draft rows load as 4-bit affine groups of 32 by default, and `TF_FLASHNEXT_DRAFT_HEAD=bf16` keeps them as stored; a malformed value stops the start by name, and replies are unchanged because drafts are verified (#3477, refs #1870). Thanks to @BadAd84.

- Idol's FLUX.2 VAE image encoder runs natively on Metal in fp32: one 1,024 x 1,024 picture to the denoiser's 4,101 condition rows, with the posterior's noise as an input. It is 0.185 s an encode on an M5 Ultra against 0.095 s for the SDK's bf16 encoder on torch MPS, and lies far closer to a float64 run: worst row 5.1e-5 against the SDK's 2.7e-2. `tf-idol-vae` gates it from a case `tools/zig/idol_case.py vae` records, with the ungated FLUX.2-klein-4B weights (#1774, after #1766, for #1757). Thanks to @jayleaton.

- Nemotron on HIP: at `--tp 1`, `--mtp-drafts` takes up to 15, widening a lone stream's verify window up to 16 rows; unset or at 3 or fewer the window stays at four rows, rounds shared by several streams chain at most three drafts a stream, and above `--tp 1` more than three is refused by name (#3613, refs #3394). Thanks to @gilby.

- Server: opt-in --tool-think-close bounds thinking for required or named tool calls so the call has room in max_tokens; the flag defaults off and keeps smaller thinking budgets (#4157). Thanks to @jayleaton.

- CUDA: Drama 3 loads compact NVFP4 checkpoints as stored, stages held experts in slot order, and masks routing to their original ids (#4144). Thanks to @plotarmordev.

- CUDA: opt-in TF_DSV41_FLOAT_LINEAR runs DeepSeek-V4.1 backbone projections kept as float matrices on the plain path; with it unset, such a pack is still refused (#4076). Thanks to @BadAd84.

- Docs: the README's build section says that a Linux `zig build native` compiles for the build machine's CPU, and that `-Dcpu=baseline` or `-Dcpu=x86_64_v3` builds a binary for another machine, with thanks to @Nipale-ai (#3179; #3301).

- Spark 2.5 on CUDA: gate and up load as one stacked weight and decode in one launch on every CUDA chip instead of two launches, with the bits unchanged; only 4-bit checkpoints take this path (#3130).

- LFM2-MoE and LFM3 on Metal: a keep that drops no rows skips the conv-state and logits copy in `Cache.keep`, since `commit` and `run` already wrote those bytes; a partial keep still restores through a new `take()` (#3078).

- LFM2-MoE on Metal: prefill runs one chunk a call with decode rounds between chunks, so a new prompt no longer stalls other streams' replies; the backend declares `prefill_step` and `cancel_prefill` beside `reports_fill` (#3058).

- Tools: `tools/comfyui_runtime` installs the offline ComfyUI MOSS sampler on a GB10: it checks the release CLI and the pinned native source, builds only `moss-image-cuda`, and switches to a new runtime only after integrity and run checks, keeping the active one when setup fails; a separate offline tool writes fused BF16 checkpoint metadata without changing tensor payloads (#2737).

- CI: the Zig format and TensorFold Web workflows cancel a pull request's older run when it gets a newer push, so superseded runs no longer queue; main pushes all run (#3850).

- Server: chat and legacy completions requests take `deadline_s` (seconds, more than 0 and at most 1,000,000; any other value is refused before the engine): at that time the server cancels the engine itself and the reply ends with `finish_reason: "deadline"`, keeping every token the engine gave and its usage; a reply the engine ended first, or a cancel that came first, keeps its own ending, and without the field nothing changes (#3438). Thanks to @jayleaton.

- Tests: the CUDA kernel contract's NVFP4_NZ5 stress fill holds +5s among its 4s and 6s, its float64 reference reads code 0b1000 as 5, and a second planted control goes red at the sums gate, so that gate covers the +5 code; no kernel changes (#3543, refs #2894). Thanks to @Bizuayeu.


- Qwen 3.5/3.6/3.8 on CUDA: a prompt chunk before the last that nothing reads (no last-layer tap, learning, MLP or pocket reader, prompt int8 path or image) stops its last layer after its keys, values and RoPE, skipping that layer's query projection, attention, output projection, MLP and head, with the same reply tokens; the final chunk is unchanged (#3060, fixes #2941). Thanks to @javierbits.

- Qwen3.5 on CUDA: EXL3 checkpoints with the mcg codebook marker are admitted alongside mul1 ones, and unknown markers are still refused as an unsupported quantization (#3412). Thanks to @Ch0mpaa.

- LFM3 on Metal: a new prompt is filled a chunk at a time between other streams' decode rounds instead of stalling them for its whole prefill, and a pass can be cancelled keeping the state at the last chunk's end; chunks are cut exactly as before, so replies are unchanged (#3088, part of #3021).

- LFM3 on Metal: in a shared round, every stream's qk now runs in one dispatch instead of once per stream per attention layer, with the same arithmetic per row, so replies are unchanged (#3079).

- Prompt cache: save states displaced by backend expiry to the eviction-only disk tier, avoiding stale resumptions (fixes #2669).

- Qwen3.8-27B on Metal: lease the GDN rollback bank from the shared recurrent workspace (#4178). Thanks to @jschmied.

- Cluster: bring-up reports the leader, epoch and view it agreed on and counts only acknowledgments for that view, so a rank that finishes after a peer says goodbye no longer reports a smaller view on slow runners (#4135, fixes #4123). Thanks to @AIFlowML.

- GLM-5.3-Flash on CUDA: drafted decode after a 1,040,384-token prompt takes its DSA index scores from `tf_glm_index_scores`, 13.8% faster at TP=4 (172.39 against 151.51 tok/s median) with byte-identical scores and the same tokens; shorter windows keep `tf_glm_scores` (#3689). Thanks to @Bizuayeu.
- Flash Next on HIP: on one GPU with the prompt cache on, a prompt chunk runs on through the prompt-cache marks its side buffers can hold, writing each marked row's state aside, instead of ending at the first mark (#3646).

- GLM-5.3-Flash on CUDA: `TF_GLM_DRAFT_SPLIT=1` splits the DFlash2 drafter's MLP across three ranks or more where each share is 256-aligned, without `TF_ROCE=1`; the ranks must set it alike, two ranks split as before, and unset changes nothing. On three GB10s whose gathers stay on NCCL, decode with `--drafter` is about 5% faster at one stream (four streams within their start-to-start spread), with the same replies and the same tokens a round on the measured prompts. As with `TF_ROCE=1`, the split drafter adds its down projection's rank shares in another order, so its proposals can differ at near-ties (#3616, for #3581).

- Flash Next on HIP: on an integrated GPU that shares the host's pages (no firmware carve-out), the default kept-prompt cache takes no more than the memory the streams leave, at most 16 GiB and none when nothing is left; an explicit `--prompt-cache-gib` still sets it (#3645).

- Tests: the Web loopback startup test sets its fixture ready before probing, so its health, model-list and relay checks no longer depend on warm-up timing (#3753, fixes #3752). Thanks to @AIFlowML.
- Ling-3.0-tiny on Metal: a bf16 forward diagnostic runs all 24 layers of the published checkpoint on kernels that already exist, with no new GPU kernel source; `zig build test-ling-forward`, given `TF_LING_CHECKPOINT` and a Python with torch and safetensors (`TF_LING_PYTHON`), checks whole, chunked and resumed runs byte for byte and reports the distance from float64. Nothing is served yet (#3919, part of #1247). Thanks to @ThinkOffApp.

- Server: `TENSORFOLD_PARALLEL` sets the default lanes when `serve` has no `--parallel`: a whole number 1 to 4096 or `auto`; the flag wins when both are given, a blank value keeps the default, and any other value is refused by name at startup (#3685, for #3684). Thanks to @bikepresentball.

- Lane host: a streamed reply whose client falls 1,024 tokens behind sits out rounds until the reader is within 512 again, and one whose client reads nothing for 60 seconds is cancelled like a disconnect, so a stalled reader stops holding its lane; the text a reader receives is unchanged (#3234).

- Web: Qwen3.6-35B-A3B is listed for CUDA only, and starting it on a machine without CUDA is refused before anything launches, so a Mac is no longer pointed at the Python engine for it (#3738, refs #3710). Thanks to @AIFlowML.

- Flash Next on HIP: the first stream's caches are made at load, so the first prompt no longer waits on allocating them; each layer's weights are read past the page cache by threads, the next layer's read under way, and the n-gram gather spreads over all of the pool's parts instead of at most 32 (#3644).

- App on Linux: with `TENSORFOLD_LINUX_SANDBOX=1` and bubblewrap installed, agent commands run in a bubblewrap sandbox that keeps every repository's `config`, `config.worktree`, `hooks` and `info` read-only, nested repositories included, and freezes worktree `.git` pointers; a workspace with no repository, a worktree whose gitdir or shared directory lies outside the workspace, a path the sandbox cannot inspect, or a walk past 32 levels or 50,000 directories is refused with code 126 before anything runs. Without the setting, Linux commands stay refused as before (#3364, fixes #1693). Thanks to @eXsoR65.

- Gemma 4 on Metal: each linear's bytes are held once instead of three times (the shard, the lane or row pack and a prompt-chunk copy): the linears are staged from their files during load and the files close after it, with the same bytes and the default prompt-cache budget unchanged (#3350). Thanks to @jschmied.

- Server: `/v1/messages` and its `count_tokens` accept Anthropic's deferred tools: a tool with `defer_loading: true` stays out of the prompt until a `tool_reference` block in a `tool_result` loads it, rendered by a template that reads both fields (GLM-5.3's) or else as the tool's name, description and parameters in text; a reference to a tool the request does not offer, a non-boolean `defer_loading` or all tools deferred is refused, and requests without these fields are unchanged (#3212, fixes #3115).

- MiniMax-M3 on Metal: the DFlash2 and DSpark drafters hold up to eight streams' blocks in one pass and one wait instead of a pass per stream, and absorb no longer waits for the GPU; drafted replies are unchanged (#3121).

- MiniMax-M3 on Metal: a new prompt is filled a chunk at a time between other streams' decode rounds instead of stalling them for its whole prefill, and a stepping drafter absorbs each chunk before the next; a pass can be cancelled keeping the state at the last chunk's end, and chunks are cut exactly as before, so replies are unchanged (#3089, part of #3021).

- Server: `response_format: {"type": "structural_tag", ...}` on the native server keeps the reply free text while each structure's `begin` opens a region that must be JSON matching its `schema` and close with its `end`, with optional `triggers`; past 64 structures or triggers, 256-byte tags or the 512 KiB grammar limit the request is refused with HTTP 400 before any stream starts (#3208).

- Qwen3.8 Flash Next on Metal: a request cancelled while its prompt is still filling keeps the prompt state it had already landed at a resumable cut, so a follow-up with the same prefix resumes from there instead of starting over (#3657, refs #3618).

- GLM-5.3-Flash on Metal can draft with a published DFlash2 checkpoint behind `--drafter DIR` (and `--drafter-bits`); drafted replies equal plain ones, and the default stays MTP (#3920). Thanks to @gilby.

- Qwen3.5-2B on Metal: a new stream's prompt runs one chunk a call at the same cuts as before, so other streams' decode rounds run between its chunks instead of waiting for the whole prompt; a cancel between chunks keeps the state at the last chunk's end (#3090, refs #3021).

- Tools: add tf-h3-image to compare MiniMax-H3-Image Metal transformer steps with exported picture cases (#2766).

- Qwen3.8-27B on Metal with `TF_QWEN27_METAL_KV_PAGES=1`: a stream that opens a slot is promised the KV pages of its prompt and one widest pass instead of every slot being promised its whole window at load; a pass past that promises the rest before it takes a page and fails with `LaneMemory` before any page is taken when the pool cannot meet it, and a stream that leaves, a failed or requeued prompt pass, a reset and a move to slot 0 give back the slot's pages and promise. Without the flag nothing changes (#3377, refs #1293). Thanks to @CodingEmil.
- Qwen3.8-27B on Metal with `TF_QWEN27_METAL_KV_PAGES=1`: Macs with tensor units (M5) take the flag instead of refusing it, and a paged prompt pass finds each 512-key chunk's two pages once instead of reading the page table at every 32-key step, with every token and cache row unchanged (#3180, part of #1293). Thanks to @CodingEmil.
- Nemotron 3.5 Lightning on HIP: the MTP head file is read at the width its own metadata states, so it drafts beside an oQ checkpoint of any width, and a head at a width the launches do not read is refused by name (#3251, part of #3061). Thanks to @gilby.

- Tests: the served-evidence concurrency test pairs its two generated streams in the fake server, so a busy runner can no longer decode them one after the other and turn it red; other conformance fixtures keep their pacing.

- GLM-5.3-Flash on CUDA at tensor-parallel widths where a rank's fused KDA input is not a multiple of eight columns (TP=3, 5, 6 or 7): the stack is padded at load to its own width rounded up to eight columns and stays row-major bf16, so prompt windows take the staged B16 tiles with every byte as before; `TF_GLM_KDA_PAD=1` still tiles the stack for glm_mm (#3697, for #3516). Thanks to @ultradaoto.

- Windows: the native CUDA product compiles again: Muse Spark, which needs two TP ranks over the POSIX-only TP fabric, is refused by name on Windows (TP across ranks runs on Linux only) instead of breaking the build, and CI now type-checks the Windows CUDA product (`zig build compile-native-cuda-windows`, #4171, fixes #4105).

- Qwen3.5/3.8 and Flash Next on CUDA: `--vision` loads a tower whose linears ModelOpt stores as MXFP8 or NVFP4, as `nvidia/Qwen3.8-Flash-Next-FP4-Local` does, where it stopped at the first quantized linear; they are decoded to bf16 on the host at load, one linear at a time, so the tower runs in bf16 as before, and a floating-point tower is still read as stored (#3727). Thanks to @BadAd84.

- Build: the three bounded top-k selection tests run in the fast `test-lanes-topk-host` step, with a planted failure confirming they can fail by name (#4095, refs #2460). Thanks to @jschmied.

- Lanes: an optional normalized-row view of the prompt features, whose `null` default keeps every existing drafter path as it is (#4132, refs #2485). Thanks to @tacosta.

- App: a packaged build ignores `VITE_DEV_SERVER_URL` (#3049).

- App: Explore and Oracle child agents refuse a tool outside the list they were given, so a Read-only run stays read-only (#3040).

- App: only the owner token resolves a tool approval on the remote-control server (#3034).

- Mobile: a pairing link opened from outside the app asks first and names its host (#3036).

- Qwen3.8-27B: the DSpine drafter `tencent/Qwen3.8-27B-DSpine-b16`, whose current revision names its architecture `DSpineDraftModel`, loads again on Metal and CUDA instead of stopping with `UnsupportedDraftConfig`; any other name is still refused (#3959, fixes #3819).

- Server: `/v1/responses` accepts one level of `namespace` tools: each function is offered to the model as `<namespace>__<name>`, and its calls come back with `name` and `namespace`, whole, streamed, stored and over WebSocket; requests without namespace tools are unchanged (#3610, fixes #3266). Thanks to @devopsfortunato.

- CUDA: a long prompt shares its steps with running replies by default: a filling prompt with more than 32,768 rows left takes a decode share of 0.25 and the 512-row chunk hint, as `--decode-share 0.25` does, while a shorter prompt fills whole as before; `--decode-share` and `TENSORFOLD_PREFILL_SHARE` keep their meanings (#3486, refs #3397). Thanks to @bikepresentball.

- Lane host: the CUDA engine arms a default decode-share of 0.25 for long fills only — a filling prompt past 32,768 remaining rows shares its steps beside live decoders and takes the 512-row chunk hint, and a shorter one fills whole as main does; `--decode-share` and `TENSORFOLD_PREFILL_SHARE` keep their meanings, the flag sharing every long prompt and the env never arming the cap (#3397, #3486).
- Qwen3.8-27B and 9B on Metal (M1 to M4): the default prompt frame is sized to the 128-row passes these chips run, instead of 512 rows, so the frame, attention and GDN scratch no longer hold room that is never used (#2797, refs #2089).

- DeepSeek-V4.1 on Metal: a decode round over several streams runs each per-stream stage (window key, compressed rows and index keys, ratio-2 pooling, decode attention, index scores, candidate blocks and the top 512) as one dispatch over a table of the streams' state, with one barrier between stages instead of one a stream, and the same bits (#2954, refs #2984). Thanks to @gilby.

- Qwen3.8-27B on Metal with `TF_QWEN27_METAL_KV_PAGES=1`: Macs with tensor units (M5) take the flag instead of refusing it, and a paged prompt pass finds a chunk's two pages once and picks the right one at each step, instead of looking up the page at every step; with the flag unset nothing changes (#3180, refs #1293). Thanks to @CodingEmil.

- Tests: the last real-clock multi-rank bring-up tests run on the lockstep clock, so a busy CI runner cannot change their outcome (#4193).

- CUDA contract: nvcc 13.3 resource records for 121 launches, clearing 408 stale lines on five-SM fatbins (#3953). Thanks to @Bizuayeu.

- Release tooling: the runtime feed's preparation reads GitHub releases with the workflow's read-only token, so shared hosted runners no longer fail it on the unauthenticated rate limit, and transport errors name the host.

- Release tooling: the runtime feed's preparation step names the error when it fails, instead of only saying that it failed.

- HIP: a routed prompt plan keeps the stacked shared expert whole up to the GEMM tile instead of cutting it into 8-row items, and on gfx1151 a prompt pass of 33 rows or more takes the GEMM tile for every expert; decode, lane rounds and the MTP draft head keep the 8-row tile, and outputs keep their bytes (#3521, fixes #3161). Thanks to @AbrahamCete.

- CUDA: the Windows Qwen3.5 diagnostic build compiles again, with named refusals where a POSIX stage or pipe is needed; 5/5 Windows GNU cross-build steps pass (#4112, refs #4105). Thanks to @AIFlowML.

- Tests: the serve-config fixtures no longer depend on a group-friendly umask, while the permission refusals stay; 39/39 host tests pass under umask 002 and 022 on Linux and macOS (#4115, fixes #4113). Thanks to @AIFlowML.

- Intel Arc (XPU): the events the cards share for the peer-to-peer collectives are created with device scope (`ZE_EVENT_SCOPE_FLAG_DEVICE`), the scope their comment already named, instead of sub-device scope; the collectives' bits and timings are unchanged (#3980, follows #3585). Thanks to @SergiioB.

- Inkling 2 on CUDA: the attention kernels, with relative-position logits, sinks and a sigmoid output gate, and a prompt kernel that matches their fold-and-merge pair bit for bit, pass gates 1 to 4 of the kernel contract against float64 references with planted controls; nothing serves them yet (#4125, refs #3476). Thanks to @ajensenwaud.

- Inkling 2 on CUDA: the embedding, block attention-residual mix, short convolution, router, soft-capped SwiGLU and token-pick kernels pass gates 1 to 4 of the kernel contract against float64 references with planted controls; nothing serves them yet (#4126, refs #3476). Thanks to @ajensenwaud.

- Build: `zig build test test-golden` builds and runs on a Mac without Xcode's Metal compiler (Command Line Tools only), warning once and skipping the checks that need compiled shaders, while `zig build native` and the programs that embed compiled Metal shaders (the Kimi K3 and Drama 3 tools among them) stop with `install Xcode` instead of building a broken binary; with Xcode the build is unchanged (#4218, lands #3923). Thanks to @plotarmordev.

- Hy4-flash on CUDA: `tf-hy4-cuda-generate` (`zig build hy4-cuda-generate`) greedily runs the whole text model from EXL3 routed-expert checkpoints (`mul1` experts, BF16 elsewhere, Engram rows by direct I/O), with CUDA kernels for the compressed indexer and the Engram branch; other pack layouts, and an Engram table whose row count disagrees with the config, fail at load. Not served yet (#4259, lands #4004). Thanks to @shantanugoel.

- Metal: `TF_METAL4_TIMELINE` profiling cleans up when a host allocation is refused: stage records roll back together, partly built rounds, timelines and their counter heap are released, and kernel keys and labels that fail to go in are freed, instead of leaking or leaving mismatched records; runs whose allocations succeed are unchanged, and `zig build test-metal-timeline-host` checks each failure point without a device (#4298).

- Tests: the GLM Metal residency-owner and draft-source fixtures start with no DFlash2 drafter, so three macOS host checks no longer crash on an unset drafter field; no engine code changes (#4299).

- Muse Spark on CUDA: model initialization releases its host cache-index lists and embedding-row staging if a later allocation or device operation fails, instead of leaking them; successful loads are unchanged (#4303).

- Prompt cache: an expired kept state is reported as the miss reason only when its tokens are an exact prefix of the new prompt, so an unrelated expired conversation no longer turns a cold or changed-prompt miss into `expired`; lookups, reuse and replies are unchanged (#4305).

- Qwen on HIP with copy drafts and no drafter head: once the forwards are timed, the lane planner prices plain one-token rounds against copies, as engines with a head already did, so with several streams it no longer keeps choosing copies when a plain round is cheaper; replies keep their tokens and engines with a head decide as before (#4312, fixes #4061). Thanks to @AbrahamCete.

- Desktop: Discover shows a cached model as installed only when the revision it would download has the SHA of the revision the app already holds, so a newer supported revision is offered for download instead of shown as installed; models cached outside the app, with no selected revision, show as installed as before (#4313, fixes #3799). Thanks to @AIFlowML.

- DeepSeek-V4.1 on Metal: the Metal family's host tests (`zig build test-dsv41-metal`) compile on macOS again; the vision rows now take the prompt length as `u32` (#4319).

## 1.3.2

- Metal: Nemotron 3.5 Bolt (`nemotron_h_puzzle`, MLX affine 4-bit) serves text on M1 to M4 Macs, with its per-layer expert counts, latent MoE, bf16 head and Bolt-width Mamba kernels under the kernel contract; an M5 refuses it by name before any weight file is opened, and images and drafts stay deferred (#4162, lands #1038, part of #962).
- Docs: the Orchestrator guide says a custom `VONTRA_HOME` on macOS must be the canonical path (`pwd -P` gives it, so `/tmp/profile` is `/private/tmp/profile`), since the alias stops startup as linked (#4088, fixes #4084). Thanks to @AIFlowML.

- CUDA sampler: with a small `top_k`, the fallback selects and sorts only that many candidates instead of 1,024, with the same tokens and probabilities (#4099, fixes #3712).

- Qwen3.5 on CUDA: the message-start decision has its own module, and a family can declare its starts on by default; Qwen's stay opt-in, so only `TF_QWEN_REQUEST_STARTS=1` turns them on and an unset switch serves as before, shared KV included (#3896, refs #3870). Thanks to @joshuaswarren.

- Qwen3.8-27B on CUDA: drafted decoding past 64K cached tokens uses the MT2 attention tile for 2-16-row windows up to 131,071 cached tokens, the same tokens and about 5% faster on an RTX 5090 at 129K (#4149).

- CLI: `tensorfold log` reads the request journal read-only while a server runs: `list` with tokens, time to first token and decode rate, `show ID` with the reply decoded, `follow` across rotations and `--json`; journal `finish` records carry the queue wait, time to first token, decode rate and token counts (#4160, part of #3666).

- Engine: under SRPT scheduling, a prompt that finishes on its last fill step no longer writes its lent time to freed scheduler memory (#4159, fixes #3709).

- XPU: Qwen3.8 Flash Next serves with MTP and prompt snapshots on Intel Xe2, with 24 reported concurrency and sampling cells matching solo and plain decoding (#3587, fixes #3583). Thanks to @supernovae.

- DeepSeek V4.1 on Metal: with `--vision`, the server loads the checkpoint's vision tower (a checkpoint without `vision.*` tensors stops at load), and chats with PNG, JPEG or WebP image parts put the tower's rows into the prompt, within `--vision-image-tokens` (4,096 by default) and `--vision-max-images` (4); an image's span is prefilled in one chunk, the prompt cache keys image rows by the image's hash, text that spells the image token stays text, and a vision config with zero heads, a zero `max_wh_ratio` or a `downsample_ratio` below 2 is refused by name (#3926, part of #1676). Thanks to @gilby.

- Checkpoints: a bf16 weight stored in DFloat11's lossless form is read under its own name and decoded on the host at load to the bf16 bytes it was coded from, where such a checkpoint was refused by the missing tensor's name; GLM-5.3-Flash on CUDA is the one loader that attaches it, a damaged group is refused by name, and a checkpoint with no coded tensor loads as before (#3807, refs #3649). Thanks to @Bizuayeu.

- Idol's octree and Gaussian decoders now run natively on M5 Metal, from the denoiser's latent to the 3DGS PLY and camera. On an M5 Ultra, 262,144 Gaussians decode in 0.343 s against the SDK's 0.739 s, and 1,048,576 in 1.963 s against 4.653 s, at a 2.43 GB peak footprint against 5.64 GB. Given the SDK's probabilities and draws, every octree level's counts match, and the PLY's header and rows equal the SDK's. Both decoders sit as close to an fp32 run as the SDK's own; `tf-idol-decode` runs those gates from a `tools/zig/idol_case.py decode` case. The decoders' nine kernels are registered with the kernel contract (#1773, after #1766, for #1757). Thanks to @jayleaton.

- Tests: the Web startup test imports tensorfold_web's modules on one line, as ruff's import order asks (#4202).
- Web: the LibreChat and AnythingLLM Docker Connect examples keep the configured remote engine URL, with its scheme, hostname, port and proxy prefix; local loopback examples still use the Docker host alias and away examples the Web relay (#3843, fixes #3839). Thanks to @AIFlowML.

- Desktop: Replay launches one task at a time: a second click while a launch is pending creates no new task, the button shows the pending state and is available again after a failure, and a late result from an earlier panel cannot close a reopened one (#3848, fixes #3845). Thanks to @AIFlowML.

- Qwen3.8-27B on Metal with `--thinking-reserve`: the shorter-reply-first order no longer counts a reply that is still reasoning as the whole limit the reserve gave it. It estimates the reply as its answer quota plus the reasoning left, taken from the think blocks this server has seen close; until one has, and for requests without `--thinking-reserve` or with thinking off, nothing changes. Replies are the same tokens. On an M5 Ultra, once the server has seen a think block close, a reasoning chat reply beside a 110,000-token cold prompt streams 7.3 chunks a second instead of 2.0, and the prompt's fill takes 17% longer (#3371, fixes #3270). Thanks to @CodingEmil for the report.

- CUDA: an opt-in slab mode carves small uploads from shared slabs instead of one 2 MiB-rounded allocation each, and identical trellis bytes upload once, so Hy4-flash EXL3 4bpw loads all 42 layers on one GB10 (85.38 GiB, 29 GiB left) where it ran out at layer 30 (#4003). Thanks to @shantanugoel.

- Tests: for Qwen3.5 dense EXL3 at TP=2, a rank's column cut of a weight can keep the whole weight's K-split plan (`Weight.pinnedColumns`), and `tf-cuda-test qwen35-tp-cut PACK` compares each rank's columns with one GPU's whole-weight bytes; `--tp 1` is unchanged and `--tp 2` stays refused (#3602). Thanks to @Nipale-ai.

- Server: a checkpoint no native backend serves is pointed to the Python engine 0.6.6 only when 0.6.6 serves its model type (DeepSeek V4, Gemma 4, GLM5-Next, Nemotron-H, Prism Hadamard Qwen3.5, Qwen3.5, Qwen3.5-MoE, Qwen3.8 Flash Next and Qwen4); any other type, such as `hy_v4_flash`, is told no TensorFold release serves it yet and pointed to the recipe book and the runbook (#4008).

- GLM-5.3-Flash on CUDA: the load races the classic and factored expert forms, which give the same bits, at each of its ten timed decode window widths and keeps the faster one at each (classic unless factored is more than 1% faster), instead of one form for every window; a window takes the form of the narrowest timed width that holds it, and `TF_GLM_EXPERT_FORM` names one form for every width (#3249). Thanks to @Bizuayeu.

- Server: `--tp` takes a world from 1 to 64 instead of 1, 2, 4 or 8, each family still admitting only its own (Flash Next on CUDA refuses a world other than 1 or 2 by name before admission); `--pp` is new and takes 1 only; unranked CUDA families refuse a nonzero `--rank` as well as `--tp`; and the GLM, MiniMax and Nemotron rank and world variables get environment rows naming the flag that replaces each (#2917, refs #2560). Thanks to @laudney.

- Pull: gated and private Hugging Face repos come down with your token: `HF_TOKEN`, then `HUGGING_FACE_HUB_TOKEN`, then the one token file the `hf` tools read (`HF_TOKEN_PATH`, else `$HF_HOME/token`, else `~/.cache/huggingface/token`). The token goes only to the hub's own host (`huggingface.co`, or `HF_ENDPOINT`'s), never to the storage hosts downloads are redirected to, and is never printed; a repo the hub refuses is named, with whether a token is missing or lacks access (#3524).

- Windows: when a checkpoint load releases the pages it has finished with, the process's working set is trimmed too, so those pages stop crowding a unified-memory budget; Linux and macOS are unchanged (#3866). Thanks to @ElderOrb.

- Docs: the optimization ledger records the rows-together dense 4-bit stream tile on gfx1151 as `failed` for Nemotron on HIP: its launches got faster, but the draft policy then drafted shallower and two greedy Lightning streams got slower (#3395, refs #3305). Thanks to @gilby.

- Docs: the dots.mocr CUDA recipe covers images with `--vision` (14,400 merged image tokens a request by default, set by `--vision-image-tokens`; each lane holds its request's image rows, so fewer lanes fit; JPEG needs libjpeg-turbo 3.1.4.1; video is refused), the oracle's SDPA image references and `stages`, and the `dots-image` and `dots-text` checks; the README and recipe index list CUDA for images and text (#2773, refs #1927). Thanks to @laudney.

- Flash Next on CUDA: `TF_FLASHNEXT_READOUT_FUSED=1` (off by default) runs a prompt pass's BF16 hyper-connection read-out from 768 rows in three launches instead of five, with every output byte the same (#3413, refs #3392). Thanks to @BadAd84.

- Flash Next on M5: kept DeltaNet states (as M1-M4 have) and the half-nibble 4-bit converts M3 and M4 use are enabled with tensor units too; one stream measured about 6.5% faster on an M5 Ultra (16 prompts of 512 tokens, main and this PR alternating with one server per arm), tokens equal on 32 of 32 replies (#3271).

- LFM3 and Flash Next: LFM3's sampled and grammar-masked row draws and Flash Next's host reference draw call core's one row sampler with the same errors and messages, and an empty Flash Next reference row is refused by name instead of panicking (#2679, refs #2460). Thanks to @jschmied.

- Server: a reply that ends on its own end-of-sequence inside a think block it never closed now returns that text as its answer only when the request asked for reasoning and no tool call was required, no grammar applied and no call was streamed, and the server logs a warning when it does (#3721, refs #3687). Thanks to @joshuaswarren.

- MiniMax-M3.1-Flash on CUDA: with two or more streams, the drafter takes several streams' DSpark blocks in one pass, as many as a decode window's 16 rows hold, instead of one pass a stream; drafts only choose what the target verifies, so replies are unchanged (#1426). Thanks to @BobClawblaw.

- Tests: a third stream at --parallel 2 waits with the engine_busy reason in FIFO order, then decodes in every shared round with the backend's own tokens and never takes the lone path.

- DeepSeek-V4.1 on Metal: long-prompt indexer passes skip key blocks that no row's candidate mask reaches, add up the first top-k pass's bin-3 counts per simdgroup before one atomic add, and score 128 index rows at a time instead of 64 (`ix_rows`), with the same tokens in the author's runs (#3669, refs #2984). Thanks to @gilby.

- DeepSeek-V4.1 on Metal: decode's dense FP8 projections of 1 to 5 rows load their weights before the sums and meet each output's tile roots in one simdgroup, and wide ones with K in whole 1024s take one column a simdgroup; every output bit is unchanged, and on an M5 Ultra one stream decodes 46.4 to 49.5 tok/s without drafts and 82.2 to 84.3 greedy (#3287, part of #2984).

- CUDA lanes: a one-stream reply keeps the draft depth it priced until another depth wins by 5% on the expected tokens a millisecond, and a probe one draft deeper is verified instead of being trimmed by the lone window's own prices; one noisy round no longer leaves a reply at one draft for the rest of it (#3468).
- Core: Drama 3's `torch.save` reader moves to `core/torch_pth.zig` (its zip container to `core/torch_zip.zig`) and its WAV code to `core/wav.zig`; the reader also opens a root of nested state dicts, naming tensors by their keys joined with `/` (`openNested`), and returns a tensor's stored bytes at a given dtype and shape (`readRaw`), with host tests; Drama 3's generated and served audio stays byte-identical on Metal (#3719, for #3615). Thanks to @BobClawblaw.

- Desktop: a new conversation on the built-in engine asks for its title after the first run settles, not beside it, so the title no longer competes with that run; cancelling or renaming during the run skips it (#4072, refs #3606). Thanks to @AIFlowML.

- Desktop: a Room agent can release its own idle ticket claim, returning the ticket to Ready for another seat with its evidence, reviews and worker history kept (#4081, fixes #3452). Thanks to @AIFlowML.

- Web: the development stand-in returns its listed model from `GET /v1/models/{id}` and a 404 `model_not_found` for any other ID, as the engine does (#4091, fixes #4090). Thanks to @AIFlowML.

- Tests: on macOS, threaded host tests no longer hang in Zig's debug stack capture: the test allocator keeps its leak and safety checks but records no allocation stacks there; Linux and custom runners are unchanged (#3855).

- Tests: the benchmark tests' fake server pads its first stream event past the client's 576 KiB read buffer so the two events arrive in separate reads, and two cluster bring-up tests run on a lockstep clock through a new `clock` option on `bringup.Options`, which defaults to the real clock (#3750).

- GLM on CUDA: a decode window's EXL3 routed experts launch on the 16-pair item plan instead of the group kernel's grid of mostly idle blocks, with the same output bytes (#2044). Thanks to @BadAd84.
- Tests: the served-evidence concurrency test streams long enough to overlap on a slow CI runner (#4182).

- Server: `/v1/metrics` reports a `tensorfold:open_connections` gauge, the client connections admitted over TCP or the Unix socket and not yet closed, including idle keep-alive ones (#3925). Thanks to @plotarmordev.

- Tools: served checks reject unexercised draft, seed, cache, cancellation and logit comparisons, covered by 11 served and constraint regression tests, and benchmark receipts name vacuous comparisons (#3772, refs #2460). Thanks to @jschmied.

- App: a Solo Kanban ticket can be assigned a saved bot, which builds with that bot's model, instructions and permissions while keeping the ticket's capability limits (#3737, fixes #3336). Thanks to @jamesadcock.
- Windows: the native CUDA product compiles again: Muse Spark, which needs two TP ranks over the POSIX-only TP fabric, is refused by name on Windows (TP across ranks runs on Linux only) instead of breaking the build, and CI now type-checks the Windows CUDA product (`zig build compile-native-cuda-windows`, #4171, fixes #4105).

- HIP on RDNA3.5 (gfx1151): single-round (K up to 1,024) plain fp32-output routed 4-bit stream launches whose largest item holds 3 or 4 rows skip the lane folds of rows past the item's count (`Routing.item_rows`), with the same output bytes (#3559, refs #3305). Thanks to @gilby.

- DeepSeek-V4.1 on Metal: in decode launches of 2 to 16 rows, the routed experts read and decode an expert's MXFP4 weights once for all of the rows it takes (passes of 2, 4, 6 or 8 rows for gate/up and 2 or 4 for down) instead of padding every expert's rows to passes of four, so each row's bits equal the one-row kernel's one row a launch whatever other rows share the launch or their experts. On the release weights, with #2973 under it, decode is 6 to 17% faster at one and two streams and 2 to 3% faster at three and four on an M5 Ultra, and 5 to 17% and 2 to 5% faster on an M3 Ultra, with every token unchanged (#2983, part of #2984). Thanks to @gilby.

- Qwen 3.5/3.6/3.8 on HIP: a prompt chunk before the last stops its last layer after the keys and values, and the final chunk runs that layer only over the rows that are read, through the shared prompt-tail rule CUDA and Metal use (#2845, for #2829).

- Qwen3.8-27B on Metal: on a prompt's last chunk, the last layer's q projection, o projection, MLP and final norm run only over the 128-row block that holds the row the head reads, while every row still writes its keys, values and recurrent state; a chunk whose last layer has another reader (drafter taps, images, MoE, a tensor-parallel pair, the ANE share) runs every row as before, and a new `test-qwen27-prompt-tail` step checks the block byte for byte against an every-row pass (#2826, refs #2165). Thanks to @GumbiiDigital.

- CI: the lean check on a run started by hand compares against main instead of failing (#4151).

- Living Weights: in a container that refuses file clones with a permission error (LXC), lessons and rollbacks copy the files instead of failing (#4147).

- Build: the Qwen ModelOpt admission host test gets the `living` module, so `test-cuda-host` compiles on Windows again after #3294 (#4146).
- Desktop: model downloads pass the proxy settings (or the macOS system proxy) through to `tensorfold pull`, and a download that writes nothing for 60 seconds or fails shows why, with a Retry action, instead of a bar frozen at 0% (#4141, fixes #3692).

- Windows CUDA: the qwen3_5 prompt cache takes its budget from the host's physical memory, so `--prompt-cache-gib` works on Windows instead of the cache staying off (#3863, fixes #3860). Thanks to @davidzogg13-boop.

- Flash Next on CUDA: `TF_FLASHNEXT_SPLIT_DENSE` and `TF_FLASHNEXT_SHARD_HEAD` are checked by name when the engine loads, so a malformed value names the variable, the supplied text and the accepted forms, and an empty or blank value reads as unset; valid values and defaults are unchanged (#3749, refs #2370). Thanks to @devopsfortunato.

- Tests: the Web loopback startup regression sets its stand-in past the three-second warm-up, so it passes standalone and in the full suite alike (#4086, fixes #3752).

- Docs: a one-GB10 recipe serves DeepSeek-V4-Pro-Qwen3.5-9B from a locally converted MLX 4-bit checkpoint, thinking and drafts off, with its health, model-list and chat checks (#4085, fixes #3905).

- Qwen 3.5/3.6/3.8 on CUDA: `TF_QWEN35_CHUNK_SOLO=8192` lets a foreground prompt pass take up to 8,192 rows while no other stream decodes, back to 4,096 once one does and in background warm passes; unset or 4096 is off, and tokens match it off (#3294). Thanks to @jschmied.

- Docs: the Flash Next CUDA recipe pulls the checkpoint and serves it by name, and supported models gives it as a 105.5 GiB download of which 73.3 GiB goes to the GPU (#4024). Thanks to @jayleaton.

- Docs: the Nemotron 3.5 Super VL recipe pulls the checkpoint before serving it by name on one GB10 (#3993). Thanks to @jayleaton.

- Docs: the Gemma 4 recipe gains a CUDA section for the 31B on one GB10, with the pinned pulls, the serve command and its 47.5 GiB startup size at the default window (#3992). Thanks to @jayleaton.

- Docs: the Kolibri-1 recipe gives the pull step and serves the checkpoint by name, and its size reads 78.9 GB as the Hub reports it, here and in supported models (#3995). Thanks to @jayleaton.

- Gemma 4 on CUDA: with a 4-bit tied embedding, token rows are read from the tied head's 4-bit tiles and the stored embedding table is no longer loaded, so the table is held on the device once; other embedding widths keep the stored table, and replies are unchanged (#3471). Thanks to @jschmied.

- Docs: the Qwen3.8-27B recipe pulls the checkpoint and its drafter one repository at a time, since the native `pull` takes one (#3982). Thanks to @jayleaton.

- Docs: the Nemotron 3.5 recipe gives the pull and serve commands for NVIDIA's NVFP4 export of Lightning, and its CUDA section no longer says the export is not read (#3981). Thanks to @jayleaton.

- Docs: the Qwen3.6 MoE recipe names the sections that belong to the Python 0.6.6 engine and links its native CUDA section, where it linked the Windows build guide (#3977). Thanks to @jayleaton.

- Docs: the Qwen3.5-2B recipe covers CUDA as checked on one GB10 and says the prompt cache is on by default, with `--prompt-cache-gib 0` for fresh execution (#3974). Thanks to @jayleaton.

- Docs: the XPU guide gives the size of a Qwen3.8-27B prompt-cache state with the DFlash2 drafter and bf16 K/V (64 KiB a prompt token plus 187 MiB), so the 2 GiB default keeps nothing past about 29,700 tokens, the log line that says so, and that a larger budget needs a smaller `--context` on one card (#3972). Thanks to @SergiioB.

- HIP: prompt attention's permlane16 fetches inactive lanes (#4080, fixes #3765).

- Docs: on unified memory, `MemAvailable` can settle a little above the reserve after start-up and the pool's page count can differ by a few tens between launches with the same settings, because the room is read once while the host is still settling (#4079, fixes #3940). Thanks to @Bizuayeu.

- Web: the development stand-in reports native 1.3.0, in a checkout and in the built wheel, where it still said 1.2.10 (#4077, fixes #4074). Thanks to @AIFlowML.

- CI: a landing train's pull request skips GitHub's hosted checks, which our own runners already run on its tip (a red local run still starts them by hand), and a newer push cancels an older Zig format run, so main's and contributors' checks no longer queue behind trains (#4106).

- Nemotron 3.5 on Metal: a request cancelled during a whole (unstepped) prompt pass keeps the prompt state that pass already landed, so the next request on that conversation resumes from it; the stepped path is unchanged (#3651, for #3618).

- Qwen3.8-27B on Metal: a request cancelled during its prompt pass, a drafted round or a streamed reply keeps the prompt state it completed when the prompt cache has room, so a follow-up on the same conversation resumes there instead of re-reading the history; after a cancelled reply, slot 0 first rewinds to its saved prompt state, and in the shared lane core a cancelled pass gives up only its own cache reservation (#3643, for #3618).

- Server: every prompt-cache lookup records why it did not resume further (for example `cold`, `evicted`, `shed`, `prompt_changed` or `reply_changed`), and `/metrics` counts them as `prompt_cache_miss_total{reason}` over a fixed list of reason names (#3706, for #3686). Thanks to @bikepresentball.

- DeepSeek-V4.1 on Metal: the prompt layer's compressor, indexer key and weight, and MoE gate projections run on a new simdgroup-matrix kernel (`tf_dsv41_mv_mma`) at 16 or more rows, bit-equal to the matrix-vector kernel it replaces (#3668, refs #2984). Thanks to @gilby.

- Qwen on CUDA: a development build for sm_110 (`-Dsm=110`, NVIDIA Thor) refuses by name, before paging or weight loading, the modes not qualified there: `--slide`, a DSpine `--drafter`, `TF_DSPINE_WINDOW`, `--kv-cache fp8`, `--prompt-precision int8`, `--rope-yarn`, `TF_QWEN_KV_PAGES`, `TF_QWEN_KV_PAGES_ALL=1`, `TF_QWEN_KV_SHARE`, `TF_QWEN_REQUEST_STARTS=1`, `TF_QWEN_KV_PAGE_TEST`, `TF_QWEN_KEEP_LATE=1`, `TF_NO_TREES` and `TF_DRAFT_NODES`; the default path and the DFlash2 drafter are still served, and other GPUs are unchanged (#3057, refs #2319). Thanks to @yguanrong.

- CUDA: a Flash Next prompt pass holds 3,072 rows while other streams decode (it held 1,536), so a long prompt beside running streams takes half as many passes (#3726). Thanks to @BadAd84.

- GLM-5.3-Flash on CUDA: the sampled draw takes its rule from the shared `cuda.sample.rule`, as MiniMax M3 does, instead of building its own copy with a fixed `near` value (#3705, part of #2680). Thanks to @jschmied.

- Server: `GET /v1/models/{id}` (and `/models/{id}`) returns the entry `/v1/models` lists for the served name or an alias, the id sent as written or percent-escaped (`org%2Fname`); any other id is a 404 `model_not_found`, and API keys and key scopes treat the route as they treat `/v1/models` (#3535).

- Server: the next turn's background prefill puts the reply's reasoning into its guess when the client sends reasoning back, so thinking requests resume from the real next prompt instead of redoing the pass from before the reply; clients whose history drops reasoning keep the old guess (#3264).

- Core: size KV page-retirement bookkeeping by retired pages, preserving reader fences, page reuse and trim state instead of clearing a context-sized token table on the first trim (#3852).

- HIP: an EXL3 input rotation and trellis linear kernel group (`exl3/exl3.hip`) at 2 to 8 bits, the HIP side of the projection DeepSeek-V4.1's CUDA path calls for its head, Engram's `wkv` and the indexer's `wk`, with sums in a fixed order so a row's bits do not depend on the rows beside it; nothing serves through it yet (#3314, refs #2065). Thanks to @Shoestring-dev.

- Model configs: a `config.json` head count of 0 is refused by name before any division instead of panicking, for Qwen 3.5 on HIP (`ZeroHeadCount`), Nemotron, the Gemma 4 DFlash drafter on Metal and DeepSeek-V4.1's Metal vision config (#3777). Thanks to @jschmied.

- GLM-5.3-Flash on CUDA: GLM's kernels and qmmf's decode linears launch as programmatic dependent launches, so a decode token's kernels lose most of their launch gaps; experts, the router plan and the RoCE exchange stay plain launches, a prompt chunk's KDA chain launches plain from 64 rows, and `TF_GLM_PDL=0` launches everything plain (#3776, refs #3652). Thanks to @ultradaoto.

- dots.mocr on CUDA: `--vision` now serves images through the image tower instead of refusing them, within the request's `--vision-image-tokens` budget; text-only replies keep their pinned hashes, and the GB10 runner gains `tf-cuda-test dots-text` (three prompts of our own, served with and without `--vision`, against pinned reply hashes) and `dots-invariants` (image prompts cut into chunks against the uncut run) (#2771, refs #1927). Thanks to @laudney.

- Qwen3.8-27B on Metal before M5: decode rounds read their cached keys through the prefix kernels, as on an M5, and prompt passes size their memory the same way; `TF_QWEN27_SHARED_PREFIX=0` keeps cached keys on the tail kernel (#3677, refs #3604). Thanks to @hobbesd.

- `tensorfold chat`: `tensorfold chat MODEL` starts its own `tensorfold serve` on a free loopback port with a fresh key, streams each reply in the terminal and stops the server when the chat ends, and `--url URL [MODEL]` chats with a running server instead; flags after `--` go to the started server, `/bye`, `/clear`, `/system` and `/help` work in the chat, and piped stdin is sent as one message with only the reply on stdout (#3538).

- Muse Spark Open on CUDA: served on two GB10s from a 1.8-bit EXL3 pack with the prompt cache on, on main's shared EXL3 code with its own attention, norm, router and head kernels; any other GPU or number of GPUs is refused by name, and the recipe serves it without a drafter (#1295). Thanks to @ajensenwaud.

- Desktop: the model benchmark accepts the engine's community-v2 suite (and community-v1 receipts from older engines) instead of ending every run "protocol not satisfied", and a run that fails or is cut short keeps its checked hardware, engine version and checkpoint details (#4031, fixes #3942).

- Desktop: an MCP server's startup diagnostics reach the Plugins preview as whole lines, masked as a whole and capped at 64 KiB, instead of one row per stderr write (#3759). Thanks to @AIFlowML.

- Flash Next on HIP: the prompt chunk fallback counts the window plan's slot bytes as used before deciding whether a smaller chunk admits more streams, where it counted them as free and could keep the larger chunk (#3419). Thanks to @gilby.

- DeepSeek-V4.1 on Metal: its GPU work goes through a Metal 4 command queue by default where the Mac has one (macOS 26 and later), with the same kernels in the same order and bit-identical outputs; `TF_METAL4=0` keeps Metal 3, `TF_METAL4_TIMELINE=n` logs per-stage GPU times for n rounds of each kind, and `TF_DSV41_ROUND_PROF=1` logs decode rounds' host and GPU milliseconds (#3374).

- Flash Next on HIP: the verify window holds eight rows instead of four, so a stream alone in a round can land copy drafts of up to seven tokens a round; rounds shared by several streams keep three-token copies, MTP still drafts at most three, and each stream's window snapshots take more device memory, which admission counts (#2730). Thanks to @gilby.

- OCR: the native HIP engine reads documents through `POST /v1/ocr` in Mistral's OCR contract (its Python and TypeScript SDKs), with dots.mocr's reader (a box for each layout block). Images and PDFs (`--vision-pdf`) share one page budget per request (`TENSORFOLD_MAX_PDF_PAGES`, default 16), each PDF measured before any inference and each page rendered just before it is read, and Mistral crops share one image budget (256 images, 4 times the page pixels, 16 MiB plus 2 MiB a page). An option that changes content and that TensorFold cannot apply, such as annotations, is refused. A page cut at the context limit or out of its model's format fails the whole request with HTTP 422; `docs/api.md` lists the contract's fields, statuses and limits (#2570, #2571, #2440). Thanks to @laudney.

## 1.3.1

- Hy4-flash (`hy_v4_flash`) on Metal: `tensorfold-native serve` takes Tencent's 4- and 8-bit MLX checkpoints with DFly2 drafts, contexts to 256K tokens (128K by default; the compressed indexer recalls 2,048 keys a sparse layer past 2,048 tokens), and a following prompt that starts with the last one's tokens prefills only the rest; Hy4's chat template needs `str.format()` from #3816 (#3941, refs #3797).

- Kernel contract: Hy4-flash's Metal kernels (its indexer, MLA projections and attention, hyper-connections, routing, experts, row windows and Engram) and its lane projection variants (8-bit reg, inline group sums) register under gates 1 to 5, with a planted control for each group; twelve gate-1 findings on non-finite inputs are recorded as known (#4022).

## 1.3.0

- CLI: `tensorfold models` lists the chat checkpoints from the supported-models guide that fit this machine, largest first, with the memory each needs, a quality score from TensorFold Web's quality suite (receipts in `docs/receipts/quality-suite`) and a rough one-stream speed (measured on this chip, or estimated from another chip by memory bandwidth); `--all` adds the rest, `--json` adds `machine` and `catalog` to schema 1, and the cached checkpoints follow as before (#3483).

- gpt-oss: a first host-only slice reads `openai/gpt-oss-20b`'s config and refuses unknown or unsupported fields by name, checks all 459 tensor names of the published checkpoint, and adds an MXFP4 reader for 32-value E2M1 blocks with UE8M0 scales that never rewrites checkpoint bytes; nothing is registered with the server yet (#3513).

- DeepSeek-V4.1 on Metal: the prompt attention kernel widens bf16 keys through the `bfloat` type and lets two heads share one load of each key, with the per-key arithmetic unchanged, so output bits are the same (#3351).

- HIP: in multi-rank runs, a follower rank refuses a step from rank 0 whose page ids, first page index, page-copy pages, snapshot slot, Flash Next begin slot or Nemotron resume row fall outside its own pool, table or slot counts, with the same `ShortMessage` error as a short message (#3081).

- Templates: `str.format()` renders positional fields (`{}`, `{N}`) and the `{{` `}}` escapes as Python does; signed or underscored indexes, keyword, attribute, conversion and spec fields are refused by name (#3816, refs #3801). Thanks to @atakann.

- Qwen3.8-27B on Metal: on Macs with tensor units (M5), drafted decode rounds run two 16-row query tiles in each prefix-attention threadgroup instead of up to six, with the same kernel and the same tokens; Macs without tensor units keep six on a long cache and four otherwise (#3704). Thanks to @mrv777.

- CUDA: with `TF_FLASHNEXT_KV_PAGES` on Linux, the Flash Next page pool no longer takes its whole arena at load: its 256 MiB pieces are mapped as streams first reach them, and a helper thread maps the next ones between requests, so at 262,144 x 3 on a GB10 about 14 GiB more stays free after load (MemAvailable 40.8-41.6 GiB against 26.5-27.0). Replies are unchanged; without `TF_FLASHNEXT_KV_PAGES`, and on other systems, nothing changes (#3066). Thanks to @Arminova.

- CUDA: with `TF_FLASHNEXT_KV_PAGES` on Linux, the Flash Next page pool no longer takes its whole arena at load: its 256 MiB pieces are mapped as streams first reach them, and a helper thread maps the next ones between requests, so more memory stays free after load. Replies are unchanged; without `TF_FLASHNEXT_KV_PAGES`, and on other systems, nothing changes (#3066). Thanks to @Arminova.

- Server: `serve --log-json` writes each request start and end as one compact JSON object on the existing log line, with no keys, headers or bodies; default logs and `/health` stay unchanged (#3195). Thanks to @mvanhorn.

- Qwen3.8-27B on XPU: a sampled row with `top_k` from 1 to 64, a temperature above 0 and no grammar mask draws from its `top_k` largest logits kept on the card, instead of copying the whole row to the host, with the same tokens for the same seed (#3340, lands #2895).

- dots.mocr on CUDA: the image tower (42 blocks and the 2×2 merger) is built but not yet served, so `--vision` stays refused and replies are unchanged; two GB10 runner commands check it, `tf-cuda-test dots-image` (encodes twice, compares bytes, then checks the generated page's `vision-merged` hash against its pin) and `dots-stages` (writes each stage's rows as `.npy` for the oracle) (#2770, refs #1927). Thanks to @laudney.

- HIP on RDNA3.5: lane-round routed MoE plan buffers (`moe.planRows`) are sized to the exact window row count instead of the 16-row bucket, and rising added-row window costs are pooled within four-row tile steps (`costs.poolWindowRows`) so a tile step never prices an earlier draft step under a later one; no kernel or output token changes (#3774). Thanks to @gilby.

- Model configs: Qwen 3.5 on CUDA and HIP and Qwen3.8-27B on Metal read their config fields through one typed reader and named end-of-sequence policies, with the same refusals and stop sets as before; a refused field now logs the file and field it came from (#3716, for #2460). Thanks to @jschmied.

- GLM on CUDA: the window-cost cache is keyed by `TF_GLM_KDA_PAD`, `TF_ROCE`, `TF_GLM_PDL` and `TF_GLM_DSEL` too, so changing one of them times the windows again instead of reusing prices measured under the other value (#3495, fixes #3493). Thanks to @ultradaoto.

- Server: stored Responses belong to the API key that created them. Other keys get the unknown-ID error on reads, continuations, deletion and live cancellation; keyless and single-key callers retain their own history (#3756).

- CUDA: `nccl.Library.open()` and the tensor-parallel config now resolve `TF_NCCL_LIB` through the shared path rule, so GLM, Flash Next's `--tp 2` collective, MiniMax M3 and TP sessions open the same library; unset, empty or blank values keep `libnccl.so.2`, and a value with control characters is refused (#3106). Thanks to @vdalesandro.

- Server: replies in recipient-addressed messages (`to=self` … `<|eom|>`, `to=user` … `<|eot|>`, as Muse Spark Open's chat template writes them) are split into reasoning, answer and tool calls, where the whole reply, markers included, ended up in `content` (#1336). Thanks to @ajensenwaud.

- Core prompt cache: the radix store can keep a checkpoint inside a page as a writable tail, a store-held copy of that page's rows that is never written again; no family turns tails on yet, so every current store behaves as before (#3329, part of #2444). Thanks to @laudney.

- CUDA: on a GB10, the one-launch path for two to four affine-4 prompt projections (`tf_qmm_prefill_many`) works out each thread's copy addresses once, before the K loop, instead of at every stage; the copies, their order and the math are unchanged (#2825). Thanks to @GumbiiDigital.

- Inkling 2 Small: a host-only family package reads its config, checkpoint names and chat template and checks them against fixtures from the published release; nothing serves it yet (#3578, refs #3476). Thanks to @Nipale-ai.

- App: Room agents keep their own reasoning effort, and an agent without one inherits the run's default (#3514). Thanks to @AIFlowML.

- Tests: the Zig cache restat tests read `.lib_dir` from `zig env` instead of guessing a `lib` folder beside the executable, so they work with Homebrew Zig (#3786, fixes #3785). Thanks to @AIFlowML.

- `tensorfold web`: after a PATH miss, the launcher looks in uv's tool directory for an existing Web executable before offering an install; PATH still wins and installing still needs an explicit yes (#3748, fixes #3747). Thanks to @AIFlowML.

- Tests: the Metal kernel-contract gate checks the four `dsv41 xmma units` launches only where tensor units exist, so Gate 5 limits pass on Macs without them while the four simdgroup launches stay checked everywhere (#3522). Thanks to @gilby.

- `tensorfold device`: a saved macOS profile is refreshed when the live GPU wired-memory limit changes, so the reported available weight bytes match the current limit (#3780, fixes #3778). Thanks to @AIFlowML.

- GLM-5.3-Flash on CUDA: while rank 0's vision tower encodes a prompt's images, the other ranks sleep on their liveness lines instead of waiting in a collective receive for the whole pass, so a long image pass no longer trips a net plugin's operation timeout and stops every rank; replies are unchanged (#3675, for #3614). Thanks to @ultradaoto.
- Desktop: a Qwen3.8-27B checkpoint is offered and loads, where the library applied the 2B geometry to every `qwen3_5` checkpoint and rejected the supported 27B at hidden size 5,120 (#3771). Thanks to @AIFlowML.

- Intel Arc (XPU): two or four Level Zero GPUs open as peers in one context, with new peer-to-peer all-reduce collectives (FP16, BF16 and FP32; one shot up to 512 KiB, reduce-scatter then gather above) that sum in fixed rank order for exact bits, and `zig build xpu-tp-bench` builds `tf-xpu-tp-bench` to check and time them; nothing serves through them yet (#3585, part of #3583). Thanks to @supernovae.

- Gemma 4 on Metal: an image input whose tower cannot load is refused cleanly instead of crashing during deinit, and a host test pins that a failed tower load leaves the model with none (#3421). Thanks to @jschmied.

- Changelog: #3125's entry appears once, under 1.2.10; the copy in 1.2.9's section, a release published before #3125 landed, is removed (#3916, refs #3125). Thanks to @Bizuayeu.

- HIP: Qwen 3.5 prices a lone stream's copy windows (suffix matches from the prompt or the reply) from its own timed rounds, so a copy that would cost more than it lands is cut to its best prefix or left off, and keeps those prices across requests; replies are unchanged, and other families opt in through `copy_guard` (#3728, fixes #3390). Thanks to @AbrahamCete.

- DeepSeek-V4.1 on Metal: with `TF_DSV41_PREFILL_PIECES=1`, `TENSORFOLD_PREFILL_ORDER=srpt`, a prompt policy, share or budget, or `--decode-share` set, a prompt runs a chunk at a time between the other streams' rounds, so a short request no longer waits behind a long prompt; with none of them set, prompts run whole as before (#2950, refs #2984). Thanks to @gilby.

- `tensorfold info` on Metal: `tensorfold info MODEL [--context N] [--parallel N|auto]` prints the startup budget `serve` charges a Qwen3.8-27B-class checkpoint (weights, each stream's KV and state, the prompt scratch; no drafter or images) and whether it fits this Mac's Metal working set beside the 8 GiB margin, in place of a memory floor that ignored the context; `info` also copies `model_type` out of the parse before freeing it (#3268, refs #2761). Thanks to @cshintov.

- Nemotron on HIP: a checkpoint whose token table (`backbone.embeddings`) is stored bf16 beside quantized matrices, marked `false` in config.json's quantization block or stored without scales, is admitted and loads; its rows are gathered as stored, the memory plan counts them at their stored bytes, and the startup label adds `+bf16-embed`; a bf16 `lm_head`, projection or other unquantized tensor is still refused by name (#3575, refs #3061). Thanks to @gilby.

- GLM-5.3-Flash on Metal: prompt index scores read each row's queries once per tile and routed-expert gathers load the next step's codes ahead, so follow-up turns reach the first token sooner with unchanged outputs (#3458).

- Web: an explicit relative `--token-file` path for the service installer is anchored to the directory it is run from, so the file the installer prepares and the file the generated launcher opens are the same; the default path and symlink handling are unchanged (#3838, fixes #3835). Thanks to @AIFlowML.

- Tests: `test-pull-host` no longer hangs on macOS, where the test allocator's stack capture on frees from the client's I/O threads deadlocked in Zig's Mach-O unwinder (#3740).

- Tests: a new host step, `test-hip-followers-host`, runs the HIP followers' step-parser tests (the `hip_serve` protocol tests and the Flash Next, Qwen and Nemotron HIP worker security tests) in CI, where no build step ran them (#3091).

- Kernel contract: the nvcc 13.2/13.3 usage table moves to its own registry_cuda_sets.zig, so registry.zig has room under the 600-line limit; the registered set is unchanged (#3865).

- Tools: `tools/draft_divergence.py` checks drafted decoding returns exactly the plain token IDs on prompts around recorded BF16 near-ties, at draft caps 1, 4 and 8 (#3841).

- Tests: a two-session KV isolation test pins that kept states across spill, offload and page reuse match by tokens only, never position (#3840).

- CUDA and HIP: Qwen 3.5 settings go through the environment rules, so malformed text is refused at startup with the setting's name and accepted forms; names, defaults and clamps are unchanged (#3520).

- Tools: the served gates (`tools/conformance.py`, the Qwen and LFM3 serve checks and the Qwen3.8-27B HTTP gate) prove they ran what they claim: drafts landed, the sampler and the prompt cache were used, and concurrent requests overlapped (#3708, follows #2460). Thanks to @jschmied.

- Docs: the optimization ledger adds rows 30 to 32 (small-kernel fusion, stream-tile prefetch and the filled-item prompt grid), each `failed` for Flash Next on HIP with the measurements from #1603 (#3160, refs #1603). Thanks to @gilby.

- Docs: the Qwen3.8-27B recipe says to serve with `--thinking-budget 4096` when thinking is on, and gives its GPQA Diamond result on TensorFold 1.2.7 and one GB10: replies cut at the limit from 78 of 198 to 0, and correct from 58.1% to 82.8% (#3373, fixes #3323).

- Idol on CUDA: `tf-idol` runs Idol's denoiser on GB10 (sm_121) and on RTX 50-series and RTX PRO Blackwell (sm_120) cards against a reference case, gated step by step against idol-sdk's float32 run as on Metal, and refuses other GPUs by name (#1767, for #1757). Thanks to @jayleaton, with device runs from @GustavBlack and @Nipale-ai.

- Docs: the drafter training recipe gains a section on adapting an already released drafter, budgeted from a few passes over the scarcest class at a low learning rate with early checkpoints, with the Qwen3.8-27B pilot behind it (#3369, refs #2667). Thanks to @Maxrio9.

- Desktop: searching the current conversation no longer carries a project picked under All saved conversations; the request, its results, filters and navigation use the scope's own project filter, and switching back restores the project (#3900, fixes #3849). Thanks to @AIFlowML.

- Docs: GLM-5.3-Flash Jammed XSFP4 NZ5 is listed as in 1.2.10 in the supported models table and the GLM CUDA recipe, where both said "on main after 1.2.7" (#3869, refs #2894). Thanks to @Bizuayeu.

- CUDA: NVFP4 expert decode streams its weights through a per-warp `cp.async` ring with the same output bits; on an RTX PRO 6000 (sm_120) with drafts off the author measured GLM-5.3 decode at 104.1 tok/s against 83.8, and on GB10 (sm_121) it is level (#2266). Thanks to @eleqtrizit.

- Docs: the GLM-5.3-Flash CUDA recipe covers switchless RoCE links on separate IPv4 subnets: NCCL 2.30.7 or later with `NCCL_IB_SUBNET_AWARE_ROUTING=1` and `NCCL_IB_SUBNET_PREFIX_LEN`, and how to check the NCCL version and NIC each rank picked at startup (#2993). Thanks to @vdalesandro.

- Families: Nemotron, GLM, Qwen 3.8 27B, MiniMax M3, Dory, tensor-parallel fabric, pictures and video settings read through platform/environment.zig (#3558).

- Qwen3.5 on Metal: the text-only server no longer keeps the vision tower stored between the language-model tensors in GPU memory, so the 2B holds 1.7 GiB instead of 2.3 GiB measured with `footprint` after load, with replies unchanged (#3407). Thanks to @jschmied.

- Server: `TENSORFOLD_REQUEST_JOURNAL=PATH` records each chat or completion request in three JSON lines (start, prepared, finish), so a request unfinished at a crash is flagged on the next start, one in flight at two crashes is refused with 400 `request_quarantined`, and `tools/replay_request.py` replays a journaled request and compares the reply's `tensorfold.token_sha256`; off unless set (#3221).

- CLI: `tensorfold config validate FILE` (source builds only, not `tensorfold-native`) reads a cluster.json with the same parser and 16 MiB limit the server uses, prints the node and model counts on success or every problem the parser collected, and exits 0, 1 or 2 without planning models or probing hosts; `cluster check` is unchanged (#3189). Thanks to @mvanhorn.

- Drama voices: `--manage-voices` (off by default) lets admin keys add a voice with `POST /v1/voices` (a WAV with its transcript, or an attested voice file, checked and encoded by the loaded model's own codec) and delete one with `DELETE /v1/voices/NAME`, and `--request-voices` lets a request carry an inline voice object; a running request keeps the voice it copied when it arrived (#3140).

- Idol on Metal: Idol's released denoiser runs as a native Metal family, `idol`, with fp16 block projections and attention inputs summed in fp32 and fp32 norms, softmax and RePo as the SDK splits them; `tf-idol` checks it step by step against idol-sdk's float32 run, and its 27 kernels are in the kernel contract with 19 planted controls. The image encoders and decoders are separate changes (#1766, for #1757). Thanks to @jayleaton.

- Code: a GPTQ reader in `core/quant` reads AutoGPTQ v1 4-bit symmetric group-128 weights as stored (`qweight`, fp16 `scales`, a `qzeros` zero point of 8) into an fp64 reference, and refuses every other GPTQ field, rule or tensor by name; host only, with no caller yet (#3611, refs #3368).

- Desktop: an attachment in a saved draft keeps only its original diagnostic, and the reselection guidance is added once when the draft is rendered, so reopening and editing unrelated text no longer stores the composed message as the error; older drafts with repeated guidance show one copy and keep any surviving diagnostic (#3842, fixes #3837). Thanks to @AIFlowML.

- Desktop: turning off `autoCheckUpdates` now cancels the first scheduled update check as well as the recurring interval, and scheduled callbacks recheck the saved setting before calling the feed; a manual check from Settings still works with automatic checks off (#3836, fixes #3833). Thanks to @AIFlowML.

- Desktop: changing the run, mode or redaction in the export panel clears the old preview at once and leaves `Copy JSON` and `Save…` disabled until the new selection builds successfully; a late result cannot replace another selection's preview or its feedback (#3834, fixes #3829). Thanks to @AIFlowML.

- Web: the engine address may be an OpenAI base URL ending in `/v1` as well as a server root; health, the relay and Connect derive the server root with `engine_root` and append the API suffix once, and settings keeps the supplied address so a reverse-proxy prefix ending in `/v1` survives a reload (#3831, fixes #3830). Thanks to @AIFlowML.

- Desktop: the library scan uses four convolution taps for Qwen3.5-2B, so the supported checkpoint is offered instead of being refused at scan time; a checkpoint with the old value still gets a geometry refusal (#3768). Thanks to @AIFlowML.

- Desktop: a ticket can finalize only after a current independent review of its actual builder work; reviewer blockers stay with their batch and ordinary later notes no longer revoke approval (#3484). Thanks to @AIFlowML.

- Metal: Ling-3.0-tiny's MLA layers run on Kimi's `k3_mla` kernels with three added kernels for cache and query RoPE and gate widening, registered with planted controls in the kernel contract (#3609). Thanks to @ThinkOffApp.

- Nemotron: the Living Weights copies left behind by the October revert are deleted and `cuda_pages` imports `living.lesson_route`, leaving one copy of the learner, pocket and lesson files (#3707). Thanks to @jschmied.

- Flash Next on CUDA: after load, a mixed shard keeps only the n-gram table's pages in the page cache, and the final sweep reaches shards nested under `tensors/`, freeing about 3 GiB of page cache on the NVFP4 export with replies unchanged (#3467). Thanks to @jschmied.

- CUDA: GLM's `TF_GLM_L2PF` site f now also prefetches a MoE layer's shared expert gate-up after its router within the same `TF_GLM_L2PF_MB` budget, giving about 1.0-1.2% faster decode at TP=2 on GB10 (mean of three alternating launches) with identical tokens (#3156). Thanks to @Bizuayeu.

- Desktop: the Terminal picker launches a registered Orchestrator CLI by its ID without forwarding the catalog command as a custom override, lists CLIs for the current project and host, and stops a click left stale by retargeting, project removal or a disabled host before dispatch; local custom commands and the remote refusal still apply (#3828, fixes #3824). Thanks to @AIFlowML.

- Web: the OpenAI connection probe now uses the shared stream reader, so partial text followed by an error or early EOF fails the check instead of passing; the reader handles LF, CRLF and bare CR, including a CRLF split across chunks, and complete streams still pass the text-or-reasoning check (#3826, fixes #3823). Thanks to @AIFlowML.

- Web: `POST /api/conversations` now keeps a validated `pinned` and `folder` supplied at creation, so the response, later reads and folder counts agree; requests that omit those fields keep the old response shape (#3825, fixes #3822). Thanks to @AIFlowML.

- Web: cleaning up Bench runs now drops a finished comparison only once none of its runs remain, so two passes can remove one a single pass kept; age-filtered cleanup considers only comparisons touched by that pass, and a full cleanup also clears a comparison left with no runs (#3820, fixes #3818). Thanks to @AIFlowML.

- Web: stopping Chat Replay during its final reply now marks the replay cancelled and keeps only the turns already completed, leaving the interrupted reply out of the done count and saved results; other engine errors still use the per-turn error path (#3815). Thanks to @AIFlowML.

- Web: on reattachment to a running engine, the last unfinished log line stays buffered until the engine completes it, so a split context-window line is recorded once and supplies startup telemetry; truncating the log clears that fragment (#3813). Thanks to @AIFlowML.

- Web: settings files whose JSON root is an array or a scalar now fall back to defaults at startup instead of raising, and the original file is left untouched; a valid settings object still loads its known fields (#3808). Thanks to @AIFlowML.

- Tests: the Desktop helper timing test drives the exact echo, typing and keypress deadlines with a fake clock instead of real process startup, while still checking that the timed-out helper exits and a fresh one starts (#3802). Thanks to @AIFlowML.

- Docs: the native release guide's CUDA command builds all four required targets with the build's catalog, and both archive commands supply the pinned XGrammar checkout with `-Dxgrammar=DIR` so `libtfgrammar` is packaged (#3764, fixes #3763). Thanks to @AIFlowML.

- `tensorfold web`: when `uv` is missing, the fallback points to uv's installation guide and asks for `uv` on PATH instead of suggesting `pip install --user`; the printed install command, consent and exit status are unchanged (#3746, fixes #3743). Thanks to @AIFlowML.

- Desktop: a manual Refresh results click in Benchmarks now takes priority over an in-flight status poll, so duplicate reads stay coalesced and a late response from the old poll cannot replace the refreshed result (#3817). Thanks to @AIFlowML.

- Desktop: new local project Chats and Tasks keep an explicit Provider key or Default login selection through thread creation and renderer configuration instead of falling back to a named account; projects that omit the account field keep their old fallback (#3810). Thanks to @AIFlowML.

- Tests: the Desktop power test runs the real power module with a fake process handle and a mock clock, checking owned shutdown, the restart backoff boundary and saved errors without looking up or stopping unrelated host processes (#3804). Thanks to @AIFlowML.

- Desktop: deleting an unloaded checkpoint refreshes the engine snapshot so the open Models view drops its old Downloads row; the browser demo removes that row from its backing snapshot too (#3798, fixes #3796). Thanks to @AIFlowML.

- Desktop: Cancel is honored at the final download byte update, before verification; a cancelled download is not registered as a model and its bytes stay cached for a later retry (#3795, fixes #3794). Thanks to @AIFlowML.

- Desktop: downloader diagnostics are assembled per stream with split UTF-8 intact and an unterminated final line flushed before the exit is handled; a bounded tail keeps long diagnostics usable (#3793, fixes #3792). Thanks to @AIFlowML.

- Desktop: the Hub check and local model library recognize Spark's declared BF16 dtype when a config has no quantization or compression field, while still comparing the detected format with the active engine's capabilities (#3791, fixes #3789). Thanks to @AIFlowML.

- Tests: the loopback conformance fixture sets its listen backlog explicitly so a concurrent burst does not lose connections while handler threads start; the same token-equality checks still run (#3784, fixes #3782). Thanks to @AIFlowML.

- GLM-5.3-Flash on CUDA: the recipe gives `nvidia/GLM-5.3-Flash-FP4-Local` its pinned pull and launch, with a new TP=2 receipt on two GB10s in which drafted replies equal plain ones, concurrent equal alone and resumed equal cold (#3425). Thanks to @laudney.

- Tests: the macOS nightly builds again: the row dispatch tests handle both pipeline representations, and the OS readings test accepts a small runner's RAM with its footprint check unchanged (#3854).

- Desktop: a Room's health counter shows completed tickets out of the Room's total, and the bot VM guest's cleanup after a bounded command treats macOS's EPERM as already stopped instead of failing the command (#3698). Thanks to @devopsfortunato.

- Tests: the benchmark TTFT test pins its send clock and requires a nonempty result set before its exact assertion, so rounding no longer decides the result; it still separates first content from headers and role or usage frames (#3783, fixes #3779). Thanks to @AIFlowML.

- Web: the packaged stand-in reports the current native version after a native release bump, and Web CI now runs when `build.zig.zon` changes with a build check that the committed packaged version is fresh (#3745, fixes #3739). Thanks to @AIFlowML.

## 1.2.10

- Server: `background: true` on `POST /v1/responses` answers at once with a queued response and generates the reply after the POST returns; `GET /v1/responses/{id}` polls it and `POST /v1/responses/{id}/cancel` or `DELETE` stops it, at most 64 are queued or running per server (16 per key, 256 MiB of copied requests) before a create answers 429, and `stream: true` with `background` is refused (#3220).

- Qwen 3.5 on CUDA: a dropped kept prompt state's pinned host buffer goes to a spare list of at most two, and the next save or recall blank of the same size reuses it instead of pinning new memory; spares count inside the prompt-cache budget and are freed before any state is evicted (#2841).

- Flash Next: when an assistant makes several tool calls and their results arrive out of call order, each result is now placed after its own call's ID before the prompt is rendered, since Flash Next's template gives the model anonymous result blocks in order; only a contiguous run with exactly one result per call is reordered, any other run keeps arrival order, and every other request and backend renders as before (#3775). Thanks to @srh3877.

- HIP: at head size 256 on long spans (16,384 keys or more), the planned decode walk scores keys in its own kernels without per-element tests or a per-key branch, with byte-identical scores (Qwen3.6-35B-A3B, Qwen3.8-27B); Nemotron's d = 128 kernels are unchanged (#3508). Thanks to @AbrahamCete.

- Lanes: Qwen 3.5's bounded top-k row draw moves into core's shared sampler (`core/lanes/sampling_row_topk.zig`), the same code and the same tokens (#3214, part of #2460). Thanks to @jschmied.

- Server: a slow grammar compile no longer holds up other requests' grammars; a request waits at most 2,000 ms for its grammar and past that gets HTTP 400 naming the limit, each model runs at most 4 compiles at once, and grammars that compile within the limit are unchanged (#3231).

- App: confirming an `ultrathink` effort change now applies it (#3502). Thanks to @AIFlowML.

- App: bots keep their own reasoning effort instead of sharing the app-wide setting (#3500). Thanks to @AIFlowML.

- App: the Parallel search tests no longer depend on the system's DNS (#3489). Thanks to @AIFlowML.

- App: Git keeps working in the sandbox when macOS selects Xcode without a legacy `xcode_select_link` (#3479). Thanks to @AIFlowML.

- App: an oversized scroll delta is refused as a bad request instead of stopping the computer-use helper (#3470). Thanks to @AIFlowML.

- App: returning a parked ticket to Ready releases its previous assignee, so another Room seat can take it (#3469). Thanks to @AIFlowML.

- App: the computer-use key table and request parser are tested on Linux with Swift Testing; the native checks stay on macOS (#3465). Thanks to @AIFlowML.

- App: Kanban tickets have a Details action to read and edit their title, description, type, priority and effort, and archived tickets can be restored (#3464). Thanks to @AIFlowML.

- App: Room health shows each Room's worktree path and its Git branch (#3463). Thanks to @AIFlowML.

- App: MCP servers bundled inside macOS apps can load their own frameworks; the bundle stays read-only and other app bundles stay out of reach (#3423). Thanks to @AIFlowML.

- `tensorfold device`: when the memory reserve leaves a known zero bytes for weights, a nonempty checkpoint is reported too large and the text report shows 0.0 GiB; unknown memory keeps the old fallback (#3773, fixes #3770). Thanks to @AIFlowML.

- macOS: the native binary imports `_memcpy` from libSystem again, so the release link check passes; the saved device profile is decoded with checked decimal arithmetic and keeps its format (#3761, fixes #3760). Thanks to @AIFlowML.

- Server: a reranker server also answers `/score`, TEI's `/rerank` with `texts` and Cohere's `/v2/rerank`, each translated onto the existing `/v1/rerank` path (#3203).

- Shared decoding: fixed DFlash2 block work stays separate from verification rows; MTP heads keep their step costs and copied rows keep their measured cost feedback (#3755).

- Nemotron 3.5 Transcribe on CUDA: the language model loads from the bf16 release as published, with exact bf16 caches and no conversion. The audio encoder runs on the GPU: log-mel, the ASR encoder, the streaming speaker encoder and its cache, fusion and projection. `tf-cuda-test audio-check` writes every encoder stage. Every other Nemotron checkpoint loads as before, and audio input in the server follows in #1632 (#1631). Thanks to @BobClawblaw, and to @cwschroeder for the CI report.

- CUDA: Gemma 4, Dory and Spark2.5 can keep conversations on disk through the shared kept-image store (#3135, part of #840). Thanks to @jschmied.

- CUDA: a dense Qwen 3.5 MLP's NVFP4 prompt gate, up and activation run in one launch for prompt rows past 16, with the same bytes (#3252). Thanks to @jschmied.

- Images: with `stream: true`, `POST /v1/images/generations` streams each denoising step's progress (`image_generation.progress`) and, with `preview_interval`, partial previews while the picture generates, then the PNG (#3245).

- DeepSeek-V4.1 on Metal: decode launches of 6 to 16 rows (draft verify windows, alone or with other streams' rows) run the dense FP8 projections on a simdgroup-matrix tile that splits K over simdgroups in the row kernel's own group tree, so every row's bits equal the row kernel's one row at a time; launches of 1 to 5 rows keep the row kernel. On the release weights two drafted streams decode 3.7 to 5.5% faster on an M5 Ultra and 3.6 to 5.4% faster on an M3 Ultra, other stream counts are level, and every token is unchanged; `time-dsv41-metal-synth` times the dispatch classes per row without a checkpoint (#2973, part of #2984).

- Tools: add the heat-exchanger agent evaluation and its bounded Python execution helper (#3086).

- Packaging: a Grafana dashboard for the engine's Prometheus metrics (TTFT and TPOT quantiles, decode rate, running and waiting requests, KV use, draft acceptance, prompt cache, memory and admission), with a host test that rejects unwritten metrics (#3141).

- `tensorfold device` reports this machine's hardware, supported backends and formats, memory budget and cached models that fit; a saved device profile also supplies the help summary and certain pre-load refusals (#3107).

- Tests: `zig build test-tokenizer-host` runs every tokenizer test, unfiltered, on the host without a GPU or shader compiler, and is part of the nightly Linux and macOS fast checks; before, CI reached only the tokenizer's two EOS policy tests (#3082).
- Bench: add served agent-cache traces and token-qualified A/B comparisons (#3263).
- CI: remove the redundant nightly Linux host shard while retaining the fast, compile, HIP and DeepSeek shards (#3276).
- Metal: Spark2.5 and Llama build their tensor-unit prompt attention from one shared source, Llama's at WINDOW 0 and RING 0; the compiled code is unchanged (#3269, part of #2251). Thanks to @jschmied.

- Docs: the README is now a short quick start and docs list; setup, serve flags and model tables moved to the new run guide and supported models pages, and the Zig preview and 1.0.0 release notes moved into docs/ (#3170). Thanks to @jayleaton.

- Qwen3.8-27B on Intel GPUs: `logprobs` and `top_logprobs` are served, for a lone drafted stream, plain streams and shared rounds, greedy and sampled, with the tokens bit-equal to a request without them and a drafted stream's rows equal to a plain one's; `prompt_logprobs` is still refused. Decode costs 2.9% to 5.4% for a lone drafted stream and 12.9% for two streams at once (a total rate, prefill included); these are an order of magnitude from one Arc Pro B70 in a Gen5 x16 slot, and only the with and without pairs compare (#3051 via #3722, for #3050). Thanks to @Mirrdhyn.

- Tests: the tokenizer parity corpus adds one sentence in each of the 22 scheduled Indian languages, the canonical-composition exclusions in both forms and ZWJ/ZWNJ conjuncts, each as written, NFC and NFD (#1988). Thanks to @currencycaver29.

- Flash Next on Metal: an explicit `--context` smaller than the trained one now sizes the caches and selectors to that context, with the rotary positions unchanged, so a smaller context holds less memory; tokens are unchanged (#3691, part of #3667).

- Server: text chat requests on engines with a prompt cache or prompt chunking record where each provable message starts in the rendered prompt, at exact token boundaries; nothing uses the starts yet, so replies are unchanged (#3679, step 0 of #3617).

- Server: `--cors-origin ORIGIN` (repeatable, exact origins only, no wildcard or credentials mode) lets a browser page on that origin call the API: its preflights are answered and its replies and streams name it, while keys are still required. `/v1/apply-template` returns the prompt text a chat request's `messages` render to, special tokens included, without running the model (#3166, fixes #3111).

- GLM-5.3-Flash on CUDA: `TF_GLM_EXPERT_FORM=classic` or `factored` names the expert form and skips the load's race between the two, so launches and builds compare at one form; a load that times nothing still takes the named form, and unset keeps the race (#3151). Thanks to @Bizuayeu.
- Security: on macOS and Windows, a library named without a folder is never loaded from the directory the server was started in; on macOS, name its folder in DYLD_FALLBACK_LIBRARY_PATH if it was only found there (#3100).

- Prompt cache: with `--learn-conversations`, an image conversation's kept states stay in RAM as before, and the log now says so once per conversation ("kept RAM-only (ImageConversation)") instead of leaving disk silently unused; no prompt text or image content is logged, and replies are unchanged (#3008).

- App: creating a Kanban ticket shows it once, even when its update event arrives before the create reply (#3363, fixes #3338). Thanks to @sx4im.

- CLI: `tensorfold rm REPO[@REVISION]` removes a checkpoint `pull` cached, or one of its snapshots with the refs that name it and the blobs no other snapshot links to. It lists what goes and the bytes freed, then asks; `--yes` skips the question and `--dry-run` only lists. It refuses paths and repos the cache does not hold, and never deletes outside the repo's cache folder or through a link. It coordinates with TensorFold pulls, rechecks the plan after confirmation, and refuses snapshots a running server holds (#3525).

- Qwen3.8 Flash Next on Metal: with SSD residency on (`--ssd-experts`, `--ple-on-ssd`) the engine no longer allocates the second prompt workspace that only two-segment prompts use, 6.16 GiB less at the same window; replies are unchanged (#3690, #3667).

- Drama speech: an explicit `--max-frames` is now honored exactly or refused at open, so `--context` - 2 (once trimmed silently to `--context` - 3) is refused by name; an overlong prompt's 400 names the assembled-row limit, the request text's tokens as the prompt encodes them and the reference frames; and `GET /v1/models` lists a `speech` object with the loaded budgets. Admitted audio is unchanged (#2143). Thanks to @akol1.

- Benchmark: managed runs on a listed Apple silicon Mac record its coarse family in `hardware.form_factor` (`Mac mini`, `Mac Studio`, `MacBook Pro`, `MacBook Air`, `iMac` or `Mac Pro`), mapped on the device from a fixed table so the product identifier is never written; other Macs, Linux and Windows leave the field out and keep the same receipt bytes, and `benchmark check` accepts it absent, null or one of the six labels. `benchmark inspect` in 1.2.9 and earlier refuses receipts that carry it (#2009, refs #1950). Thanks to @garvrao80.

- CUDA: dots.mocr's image tower weights load on CUDA as BF16 matrices for cuBLASLt, with fc1 and fc3 stacked into one gate|up projection and the patch weight zero-padded from 588 to 592 columns; every `vision_tower` tensor is consumed, a failed load drains its uploads before it frees a buffer, and no served path opens the tower yet (#2769, part of #1927). Thanks to @laudney.

- On Macs, DeepSeek V4.1's vision tower (epilogues, RoPE, attention, SwiGLU, the aligner's unshuffle and the stream merge) has its own Metal kernels under the kernel contract, each with a planted control; nothing serves through them until #1722 (#1721, part of #1676). Thanks to @gilby.
- DeepSeek V4.1 on CUDA: a request whose prompt and reply don't fit the free KV pool now waits in the queue until a running request ends instead of running unreserved (one that can never fit fails at once with a reason), and at TP=2 the ranks agree on each new KV page and roll back together before any device table changes; replies are unchanged (#1682). Thanks to @jayleaton.

- Metal on M1 to M4: the 4-bit prompt matrix multiply reads each input row's group sums and half-precision operands from a prepass, bit-equal to the existing tiles; Qwen3.8-27B prompts run 3% to 4% faster on an M3 Ultra from 2K to 64K tokens, with decode level (#3215, toward #2089). Thanks to @jschmied.

- GLM-5.3-Flash on Metal: routed experts stored in the official FP8 checkpoint's format (E4M3 codes, 128 x 128 f32 block scales) load as stored, and a combined checkpoint can point at whole FP8 shards, since a shard's tensors are read only where the index maps them. On an M5 Ultra, FP8 experts beside the 8-bit backbone decode prose at 60.8 tok/s against 55.7 with MLX 8-bit experts, with matching prompt per-token loss (0.542561 against 0.542376, +0.034%, inside the 0.070% standard error) (#3682).

- Qwen3.8-27B on Metal before M5: a drafted window's rows run the decode attention in pairs over the keys below the window, so at a 32K prompt on an M3 Ultra drafted decode is 24% faster at one stream and 29% at eight with every reply unchanged; `TF_QWEN27_JOIN=0` keeps the unpaired pipelines (#3661).

- App: Approvals hides Open on ticket reviews whose conversation is archived, deleted or not loaded yet, and opening any thread whose conversation is missing shows a clear "Conversation unavailable" view instead of a blank Thread window (#3393, fixes #3387). Thanks to @sx4im.

- CLI: `tensorfold launch <agent>` starts Claude Code, Codex, OpenCode or Hermes against the local server, with the API base URL and key set only in the agent's environment; no agent config or home-folder files change (#3248, fixes #3199).

- Nemotron 3.5 Super at TP=2 on CUDA: rank 1 gets one header a decode window and one exact-size message a layer, so it queues a window's layers with no host read between them (#2839).

- Server: a `/v1/completions` request whose `prompt` is a list of 2 to 64 strings gets one choice a prompt, each the reply that prompt gets alone, streamed or not, with `usage` summed over all of them; a longer list is refused, and any other `prompt` keeps its meaning (#3194).

- Fluid Subgraph Residency: the shared SSD expert code takes its stored-component count and MTP stage count as parameters, the groundwork for DeepSeek V4.1 experts on SSD; Flash Next reads, plans and traces byte for byte as before (#3683, step 1 of #3667).

- App: Readiness and Command Centre check a local provider such as Ollama or LM Studio against its live model list at its configured address, so a stopped server or one with no models no longer shows as Ready (#3605, fixes #3539). Thanks to @devopsfortunato.

- App: new ticket worker chats appear in the sidebar as soon as they are created, for solo and Room workers, instead of after a restart (#3461). Thanks to @AIFlowML.

- App: selecting Supervisor or applying the Supervised build preset is accepted instead of failing with `collaborationMode has an invalid value` (#3472). Thanks to @AIFlowML.

- Qwen3.8-27B on Metal: when a reply ends, the optional pin that keeps its history for a same-prompt regeneration counts everything the prompt cache already holds and every promised slot first, so it can no longer evict another conversation's newest state in a tight cache (#3556).
- Thinking replies: a reply that ends at the model's own end token inside a think block that never closed, with no tool call, now answers with its text instead of an empty answer, on chat completions, `/v1/messages` and `/v1/responses`, streamed and whole; the text stays in the reasoning too, chat completions replies say `tensorfold.reasoning_recovered: true`, and the server logs one line. Stop strings, `max_tokens`, the loop guard, forced tool calls and structured output keep today's reply, and token ids, `token_sha256` and token counts are unchanged (#3699, fixes #3687).
- CUDA on WSL2: an integrated GPU such as the RTX Spark N1X admits a model against its CUDA memory pool instead of WSL's share of RAM in `/proc/meminfo`, so a checkpoint the GPU holds is no longer refused; `TENSORFOLD_UNIFIED_HOST_COUNTS=1` keeps `/proc/meminfo` and `=0` reads the pool, any other value is refused at startup, and native Linux admits as before. Drama 3 on native Windows opens cuBLAS as `cublas64_13.dll` too. Admission and library loading only; replies are unchanged (#2107). Thanks to @drowzeys.

- Server: a grammar over 512 KiB is refused with HTTP 400 before it is compiled, so one oversized schema can no longer hold the grammar compiler for a minute (#3038).

- Qwen3.8-27B on XPU: the target's and the DFlash2 drafter's RoPE tables come from core's exact helper, so they hold the reference's fp32 words; 15 of 32 and 18 of 64 values move by 1 ulp (#2000, part of #1852).

- Tests: `zig build test-lane-explore-host` explores the lane host's schedules from a seed (arrivals, cancels at every stage, the backend's room for live lanes and memory pressure) around a fake target, so ordering bugs show up without hand-picked orders (#3233).

- Qwen3.5 on CUDA: `qwen3_5` and `qwen3_5_moe` declare warm turns, so the server prefills a follow-up's prompt in the background and the next turn resumes past the previous reply, with replies unchanged (#2824). Thanks to @devopsfortunato.

- Server: tool-call markup quoted in Markdown inline code spans and fenced code blocks stays prose, in whole replies and in streaming, instead of opening, hiding or running as a live tool call (#3588). Thanks to @gilby.

- Lanes: shared draft pricing prices a chain-cut, unmeasured tail by the rule's rates instead of as a measured zero, and the cache's cut marker survives allocation errors (#2979). Thanks to @devopsfortunato.

- Docs: the Nemotron 3.5 Lightning recipe gains a "Native HIP on a Strix Halo iGPU" section with its configuration, memory footprint, throughput, prefill and exactness checks, and the intro lists HIP beside Metal and CUDA (#3560). Thanks to @gilby.

- Qwen3.5-2B on Metal: the engine declares `warm_turns` from its prompt cache, so a follow-up that re-renders earlier rows resumes the reply instead of prefilling the whole conversation again (#3662, from #3457). Thanks to @EugeneClaw.

- DeepSeek V4.1 on CUDA: a prompt whose prefill segment is 18 to 32 rows no longer replies with repeated begin-of-sentence tokens, because the second streams buffer is now planned for 32 rows; replies at every other length are unchanged (#3366, #3388). Thanks to @sx4im for the fix, @laudney for the sweep test (#3529) and @BadAd84 for the trace and the GB10 pair receipts.

- App: the built-in agent's `web_search` and `web_fetch` accept `provider: "keenable"`, an opt-in Keenable provider with no account or key; only the query or URL goes to Keenable, and the defaults are unchanged (#3637, from #2752). Thanks to @ilya-bogin-keenable.

- Metal (chips with tensor units): core row projections over windows of 4 or more rows run 8 rows at a time, then 4, 2 and 1, so each weight code is unpacked once for up to eight rows; every row's sum keeps its order, bit-equal to one row alone. Chips without tensor units keep the narrow kernels (#3129).

- Flash Next on Metal (M1 through M4): the scale index is now the default for 4-bit experts in groups of 32, and `TF_FLASHNEXT_SCALE_INDEX=0` turns it off. Prompt passes and grouped decode windows read each group's scale and bias through the index too, and the routed experts' stored scales and biases are released once indexed; every kernel gets the same values, so replies keep their tokens. On an M3 Ultra with the MLX 4-bit checkpoint, memory in use once loaded falls from 129.6 to 122.5 GiB, drafted decode on one stream is 2.0% to 4.2% faster (prose 138.6 to 142.0 tok/s, a copy-heavy edit 282.0 to 293.8), four streams are 2.6% faster (203.1 to 208.3 tok/s) and a cold prompt's first token arrives about 1% sooner; load takes about 0.7 s longer (#2805, part of #2751).

- Kolibri-1: the tree-attention cache offsets are signed, so a server with default flags no longer panics with an integer overflow on its first request when a cache sits below the origin (#3561). Thanks to @jschmied.

- H3 on Metal: `Model.load` reads every transformer shard ahead of its mappings and fails the load on a missing or short shard; `TF_LOAD_PREFETCH` sets the reader count and `0` turns read-ahead off (#2999). Thanks to @plotarmordev.

- App: an idle task's disabled Planning only control opens the model picker on Local, so a planning provider no longer strands the user; the ordinary model button still opens All (#3357). Thanks to @garvrao80.

- Studio: local benchmark receipts with the optional `hardware.form_factor` field are accepted, kept in saved history and exports, while unknown labels, raw product IDs and extra hardware keys are still rejected (#2693). Thanks to @garvrao80.

- Templates: the chat template compiler accepts Jinja's `float` filter, `float(value, default=0.0)`, instead of refusing the template, and reads text as ASCII only (#3577). Thanks to @Nipale-ai.

- Tests: `tf-nemotron-hip-test invariance` checks Nemotron-H within-path bit invariance on HIP (prompt chunk cuts with the single-row first-token head, decode window widths and multi-stream grouping, and served prompt-cache resume against fresh prefill) (#3580, refs #3409). Thanks to @gilby.

- Qwen3.8-Flash-Next on HIP: `tf_fn_idx_scores` exits inactive decode-graph tiles before synchronization and stages each tile's q rows once in LDS before walking the four key-position slots, cutting kernel time from 276.0 ms to 141.5 ms at 8K and 2,873.9 ms to 2,091.4 ms at 32K on gfx1151 with identical tokens (#3601). Thanks to @gilby.

- Tests: the kernel contract checks each qwen27 control's source edit on every chip, for both tensor-unit settings, so a run on a chip without tensor units fails on a stale M5 edit too (#3343, follow-up to #2106). Thanks to @cshintov.

- GLM-5.3-Flash on Metal: checkpoints whose routed experts are not 4/64 read each expert once a drafted window for every row that picked it, and the shared expert once; replies are unchanged, and on an M5 Ultra an 8-bit build's greedy decode goes from 50.0 to 53.0 tok/s and sampled from 46.5 to 48.8 (#3631).
- GLM-5.3-Flash on Metal: a checkpoint that stores `layers.45.shared_head.head` drafts MTP tokens through it on one Mac while `lm_head` verifies every token, so replies are unchanged (#3632).
- Tests: `tf-glm-run`'s `GLM_PROMPT_NLL` scores every prompt token's loss through GLM-5.3-Flash's prompt path, a dev-tool check for comparing builds whose weights differ (#3633).
- Qwen3.8-27B on CUDA: with paged KV and the shared prompt store, streams resumed from one prompt read each shared prefix key tile once a forward instead of once a stream, through join variants of the rows kernels that only such forwards take; on a GB10 at a 32K shared prefix, decode is 57% faster at eight streams and 28% at four with every reply equal to main's, and every other forward runs main's kernels byte for byte (#3653).
- Docs: `docs/openclaw.md` shows how to use TensorFold from OpenClaw through the [openclaw-tensorfold](https://github.com/ashhart/openclaw-tensorfold) plugin: OpenClaw starts `tensorfold serve` on demand through its local model service and stops it when OpenClaw exits or the server sits idle, or connects to a server you run; each model's context window, image input and reasoning efforts come from `/v1/models`. Checked on Metal with Nemotron 3.5 Lightning and Qwen3.8-27B (#3341).

- Docs: the GLM-5.3-Flash CUDA recipe's Verified copy drafts section lists, for one checkpoint at TP=2 with `--parallel 4`, the loads that `TF_GLM_COPIES=1` sped up and the ones it slowed, and says the default stays off (#3335). Thanks to @Bizuayeu.
- Tests: the Qwen 3.8 27B Metal residency fixtures compile again on macOS after the DFlash2 target became a value (#3572).
- Tests: the kernel contract's Llama `gemm_untransposed` control edits the `TF_GEMM_NAX_KERNEL` instance line again, so its planted fault fails as it should (#3157, thanks @gilby, who found and fixed it first).
- Docs: the GLM-5.3-Flash recipe covers long agent sessions: reasoning the client sends back was about 330K of a 494K-token omp session, the model repeats itself past about 300K, and omp's `replayReasoningContent: false` keeps the prompt to messages and tool results; 1.2.9 and later GLM builds gave byte-identical replies at 458K (#3576).

- Docs: the GLM-5.3-Flash recipe records the FP8 latent cache's diagnostics on FP4-Local at TP=2 on two GB10s, with its bytes a token and fixed per-stream state, and says it is not qualified (#3432). Thanks to @laudney.

- KV pool: a window's pages go back to the pool once their readers are done, and a step retires under the forward's token, leaving the settle to its caller; no served path calls it yet (#3353, part of #2444). Thanks to @laudney.

- Qwen3.8-27B: `serve` drafts with DFlash2 by itself when `z-lab/Qwen3.8-27B-DFlash2` is already in the Hugging Face cache, and one line names it; nothing is downloaded, a drafter that does not open leaves the target serving alone, and `--drafter none` serves without it. The target checks every drafted token, so replies are the same tokens; the benchmark passes the drafter it chose before (#3204, fixes #3173).

- Images: POST /v1/images/generations takes `n` from 1 to 4, run one after another through the engine's one-picture call, each picture with its own seed (the request's `seed` plus its index, or 42 plus its index without one) reported on its `data` item; each PNG is the one the `n: 1` request with that seed returns, and a refusal or cancel mid-way returns its error with no pictures (#3244, fixes #3223).

- Nemotron on Metal without tensor units skips the lane tiles no kernel reads, with the Linear layout and MTP allocation order kept; replies are unchanged on M5 and M3 Ultra (#3375). Thanks to @jschmied.

- Flint on Metal: `--drafter` takes the published `incoai/Flint-DFlash2` draft model, through the DFlash2 runtime the 27B uses; every reply equals drafts off, and greedy decode on an M5 Ultra goes from 174.6 to 233.0 tok/s at one stream and 221.4 to 289.7 at two (#3511).

- Docs: `docs/api.md` documents the Ollama-compatible routes (`/api/tags`, `/api/ps`, `/api/version`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`): what each takes and refuses, the NDJSON replies, and how each differs from its OpenAI-style route (#3496).

- Qwen3-Embedding on Metal: 0.6B, 4B and 8B serve through `/v1/embeddings` on chips with tensor units, with the same refusals and MRL widths as CUDA; vectors match an FP32 reference within 0.001 cosine distance, and a batch equals its single inputs bit for bit (#3494).

- Qwen3.5 on CUDA: the dense family plans each rank's share of the 27B for tensor parallelism (host only), and `--tp` above 1 is refused by name until ranks serve (#3383). Thanks to @Nipale-ai.

- Prompt cache: radix pages carry their reuse identity, and a request's chunk start is decided from it, so pages are only reused where they were written for the same request shape (#2888). Thanks to @laudney.

- Tests: the Metal device test `tf-flashnext-run` is built from five source files under 600 lines instead of one of 1,690; its modes and settings are unchanged (#3504).

- Code: multi-line and over-long comments and Python docstrings across 45 engine and tool files are now one line within 120 columns; no code changed (lean findings 337 to 230) (#3503).

- Flash Next at TP=2 on CUDA: the draft head, head-group and rollback passes replay as CUDA graphs on both ranks, and one-row split lanes skip their interleave copies; with Qwen3.8-Flash-Next NVFP4 and MTP at TP=2 on GB10s, decode is 1.2-1.4% faster and prompts 0.5-2.1% faster, with identical replies (#2837, for #2835).
- Intel XPU: Qwen3.8-27B's prompt `gdn_out` kernel keeps its scale bookkeeping in cheaper exact forms, for 22.6% less kernel time on an Arc Pro B70 (736.3 to 570.2 ms over a 32K prompt) with byte-identical outputs, its fallback included (#2921, refs #2859). Thanks to @dinadur.
- CI: the no-GPU host tests run as two parallel jobs, `zig` and `zig-b`, and a build check fails if any host check is in both or neither; a local `zig build test-host` still runs all of them (#3474).

- Nemotron 3.5 Bolt on CUDA: the shared expert runs on the side stream in decode windows, as on Super, so decode on a GB10 is 2.9-3.0% faster at one stream and 1.4-2.1% at four, with identical replies (#2847, for #2840).

- Prompt cache: `TF_CACHE_EVICT=decayed_resume` (off by default) gives a resumed snapshot bounded recency credit when the RAM store evicts, so agent conversations that keep returning outlive one-off prompts; through the real store at 16 GiB, agent traces rebuild 24.4-34.5% fewer prompt rows and at 4 GiB 3.8-8.0% fewer (interleaved chats 17.7% fewer), no cell worse, replies unchanged (#3258, #3241).

- Qwen 3.5 on CUDA reserves its forward scratch at load in its own allocation, sized to `--context` (capped at the largest prompt pass) plus the verify window, instead of always reserving the largest pass inside the weights arena, and a pass past the reservation is refused before any kernel runs; with a short `--context` the model starts on a smaller GPU (the 4B in MLX 4-bit at `--context 1024` with a 0.5 GiB memory reserve starts on a 4 GiB RTX 3050 Laptop GPU where it was refused), and on a GB10 the 27B's tokens and speed match main's (#1879, refs #1827). Thanks to @robertosantosx2.

- Server: temporaries a crash left beside notes and the `--slide-graph` file are cleared when the server opens their folders, only the server's own and only when their process is gone (#3132).

- LFM2.5-24B-A2B on CUDA: the five prompt-stream writes whose state a prompt-cache keep copies (a slot clear, a prompt chunk, a one-row step, a verify round and a commit) take their stream from one helper that first waits for the keeps' copies, and a host test fails if a write skips it. Replies are unchanged (#2989, after #1503). Thanks to @jschmied.
- LFM2.5 on CUDA: attention pages come from the shared KV pool and chat states are kept in the prompt cache, with the kept states' copies off the first token's path; replies are unchanged (#1503). Thanks to @jschmied.

- Environment: the Metal Qwen KV paging and slot-resume switches and the slide checks refuse a malformed value by name, and `TF_SLIDE_TAKE_OUT_CHECK` is read once at start with `--slide` (#3018, for #2370).

- Metrics: every queued request carries one wait reason decided on the admission path, and DeepSeek-V4.1 names its own (`kv_pool`, `memory_floor`, `prefill_concurrent`). `/metrics` gains `requests_waiting_by_reason`, `request_refusals_total` and `request_failures_total` by code and `restore_fallbacks_total`, and `/v1/load` gains `waiting_by_reason` and `refusals`; replies are unchanged (#3014, for #2135). Thanks to @devopsfortunato for the design.

- Tests: the Qwen3.8-27B reply-end keep test names its history, as the keep pin added on 10 Nov requires, and `test-qwen27-reply-cache-host` now runs it (#3012).

- Lanes: shared rounds price a plain (undrafted) round apart from drafted rows, from trial rounds whose first is a dropped warm-up, and fit row costs from plain and drafted widths, so only how many drafts a round asks for changes; on gfx1151 with Qwen3.6-35B-A3B and MTP it is level with main with tokens unchanged, and opt-in `TF_SHARED_PRICE_LOG=1` prints each shared round's prices (#2687, refs #2605).

- Docs: strict tools under `tool_choice: "auto"` and `TENSORFOLD_TOOL_GRAMMAR`: what a strict tool's schema holds, what is served unconstrained and what is refused, and the legacy DeepSeek alias (#3235, fixes #3177).

- Qwen 3.5, 3.6 and 3.8 on CUDA: a background prompt fill stops between chunks when a foreground request is waiting, keeps the prefix it has already filled, and resumes from there; replies are unchanged (#2873, part of #2812). Thanks to @tacosta.

- Qwen3.8-Flash-Next on HIP: when several streams draft in one round, the MTP head drafts them together, one forward and one draw a step instead of one per stream, as on CUDA and Metal; on a Strix Halo iGPU distinct-prompt decode is 2.8-3.9% faster at 2 streams and 6.6-7.1% at 4, and one stream is unchanged. Replies are unchanged (#2696). Thanks to @gilby.
- Nemotron on Metal: a new prompt is filled a chunk at a time between other streams' decode rounds, instead of stalling them for its whole prefill. Chunks are cut exactly as before, so replies are unchanged (#3054, part of #3021).
- Flash Next on CUDA: `TF_FLASHNEXT_CHUNK` and `TF_FLASHNEXT_CHUNK_SOLO` are checked by name when the engine loads, so a malformed value names the variable, the supplied text and the accepted range, and a value that is empty or only spaces and tabs now reads as unset like every other setting; valid values and defaults are unchanged (#3308, #3591). Thanks to @devopsfortunato.

- Ling-3.0-tiny: a host KDA reference, and a Metal check that Kimi's `k3_kda` matches it at Ling-tiny's shape; nothing is served yet (#3055, part of #1247). Thanks to @ThinkOffApp.
- GLM-5.3-Flash on CUDA loads NVFP4_NZ5 checkpoints, whose block-32 routed experts read E2M1's code 0b1000 as +5; every other recipe and mix is refused by name, and E2M1 checkpoints load exactly as before (#2894). Thanks to @Bizuayeu.

- Spark 2.5 and MiniMax-M3 on CUDA: the last layer of a prompt runs only on the rows something reads (the final rows, plus DSpark's drafter rows for MiniMax), as Qwen's already did; tokens unchanged (#3122).

- Server: an image URL's host lookup stops at 3 seconds (or the request's deadline, if sooner) even when the system resolver keeps retrying, at most 64 lookups run at once, and a refused connection falls through to the host's next checked address (#3127).

- Living Weights: a fact graph write the OS refuses names its cause, for example "ShardWrite (ISDIR)" (#3126).

- Pull: a hub file path refused for a reserved name or a path escape now names the path and the reason, and the pull exits 1 (#3097).

- Server: a fact graph save whose final rename fails no longer leaves its temporary file behind (#3096).

- Cluster: a pull plan asks for each file's safetensors header, and a file read in full is fetched whole, so its manifest hash is checked (#3095).

- Tests: the macOS dashboard test no longer looks for a paged prefix cache tile the page never had; the paged store publishes no status (#3094).

- Docs: the Flash Next CUDA recipe's two-GB10 section lists both RDMA devices of each ConnectX-7 port in `NCCL_IB_HCA` (`rocep1s0f0` and `roceP2p1s0f0` for the first port), with `NCCL_IB_ADDR_RANGE` covering both. A GB10 reaches its port over two PCIe links, and one device alone carries about 112 of the port's 200 Gb/s. On two GB10s joined by one cable this made cold 2,048 to 32,768-token prompts at `--tp 2` 26.5% to 28.1% faster (1,147 to 1,469 tokens/s at 8,192, NCCL 2.32.3), with decode speed and tokens unchanged (#2969). Thanks to @swbiggart.

- DeepSeek V4.1 on Metal: on M5 GPUs (generation 17, macOS 27) the prompt's routed experts run on the tensor units, with every output bit-equal to the decode kernels as before. A 32-wide group of products goes to the tensor unit only when no fp32 sum of it can round; the few other groups take the decode kernels' fmas. On an M5 Ultra, a 4096-row chunk of a layer spends 23.5 ms instead of 45.2 ms in gate/up and 13.2 ms instead of 21.8 ms in down, and the layer takes 155 ms instead of 185 ms. Other Macs keep the simdgroup kernels (#3330).

- DeepSeek-V4.1 on Metal: the dense FP8 prompt projections take 14 to 19% less time on an M5 Ultra, and every output bit is unchanged. Each threadgroup now stages two K groups between barriers, keeps the first three levels of the group sum tree in registers, and skips the zero groups that pad K to a power of two. A 4096-row prompt chunk of release layer 2 drops from 185 to 175 ms (#3322).
- DeepSeek-V4.1 on Metal: the server's idle ticker now keeps the model wired between requests. The family gave the server no keepalive target, so macOS unwired the ~300 GiB of weights a second or two after each request and the next request re-wired them first. On an M5 Ultra, wired memory between requests goes from 6 GiB to 305 GiB, the first request after a restart from 1.8 to 0.28 s to first token, and a cached follow-up after 15 s idle from 1-2.5 s to 0.02 s (#3384).

- DeepSeek-V4.1 on Metal: `TF_DSV41_CALIB_FILE` now prices draft depth from a cost table measured on the serving machine (before, Metal always used the built-in table, which on an M5 Ultra prices a one-row round at 42 ms against 19.6 measured and a drafter pass at 5.6 ms against 3.1). Tokens are unchanged. On an M5 Ultra with a measured table, prose decode rose 0.7% greedy and 2.4% sampled (#3365).

- DeepSeek-V4.1 on Metal: the prompt cache now also keeps a prompt's state before its first user turn (once the system part before it is 256 tokens or more) and, for a thinking prompt, before its final `<think>`. A new conversation with the same system prompt and tools resumes after them, and the next turn of a thinking conversation resumes from the last one (its template renders that `<think>` as `</think>`, so before this the cache found nothing and every turn read the whole conversation again). Replies are unchanged (#3345).

- DeepSeek-V4.1 on Metal: draft trees (`TF_DSV41_TREE=2` to `4`) no longer end a reply after a few tokens. The Metal target refused any tree window (`TreeWindow`); now each sibling branch runs as its own chain on a shadow slot that holds the stream's state below the window, in the same launch (each stream's tree on its own shadows, so several drafting streams keep apart), a kept sibling's rows are copied into the stream's slot, and the shadows join the weights' residency set inside its load limit, so replies are unchanged (drafted, `"draft": false`, cached and seeded replies equal). Trees stay off by default: on an M5 Ultra they were flat on the 16-prompt bench (greedy 89.3 to 89.2 tok/s, sampled 72.7 to 72.5 with `TF_DSV41_TREE=2`), as each sibling pays its own verify row and a duplicated pending row (#3326).

- DeepSeek-V4.1 on Metal: the target's own buffers (prompt scratch, each slot's KV, tails, forward and layer scratch, RoPE tables) now join the weights' residency set, inside its load limit (the set refuses and logs what would take it past 70% of RAM). Before, a prompt chunk or decoder pass could wait 20-830 ms between commit and its first GPU instruction while macOS mapped them again, and a server's first request waited about 1.9 s. Replies are unchanged. On an M5 Ultra, cold prompts run about 5-7% faster (2K tokens 600 -> 631 tok/s, 8K 855 -> 917, 30K about 1,000 -> 1,063) (#3321).
- DeepSeek-V4.1 on Metal: a cold prompt's first chunk now reads its Engram rows while the GPU runs the layers before each Engram layer, instead of reading them all before the chunk starts. Replies are unchanged. On an M5 Ultra, cold prompts start about 0.3 s sooner at 2K tokens, 0.55 s at 8K and 0.8 s at 30K (#3318).
- Qwen3.8-27B on Metal (M1-M4): projections no longer barrier internally, and XS sums compile out before tensor units, with the same tokens (#2913, #2900).

- HIP on gfx1151: a plain prompt of 1 or 2 rows takes the 2-row K-parallel tile, with byte-identical output (#3273). Thanks to @AbrahamCete.

- GLM-5.3-Flash on CUDA with `TF_KV_SHARE` and no `--prompt-cache-gib`: the kept states' slots, `TF_KV_SHARE` at most, now come where an asked cache goes, before the windows past the engine's own, so a room that holds one more whole window no longer keeps fewer states; Jammed XSFP4 at TP=3 on three GB10s keeps all 32 at `TF_KV_SHARE=32` instead of 8, with the same tokens (#3125). Thanks to @Bizuayeu.
- Metal: Baidu's Unlimited-OCR-2 is served natively from its BF16 release on M5-class Macs: page images through `serve --vision`, the family's chat template built in, its SAM and CLIP image encoders and decoder under the kernel contract; on five reference pages every departure from the release's own reply is a one-step tie (#2074). Thanks to @BobClawblaw.

## 1.2.9

- Flash Next on CUDA: a lone stream draws on its own path again; the batched draws #2927 added now run only when two or more streams share a step, so one sampled stream no longer pays the group's whole-buffer download each step. Tokens are unchanged (#3391, after #2927).

- Tests: the sessions writes test on real files does the same coverage with 40 requests at half the token sizes, so it no longer times out on busy CI runners (#3347).

- Tests: two CI flakes fixed: the security check accepts the server closing an over-cap request first, and check-release-paths waits for its install before running (#3349).

- Tests: the strand test's at-once cancel waits for its cancel, so a loaded runner can no longer end it with `length` first (#3355).

- Tools: an experimental Living Weights v2 controller (`tools/living_weights_v2`) guards native lessons with independent recall and regression checks, refuses redirects and remote hosts unless allowed, and journals every write; off unless run (#3320).

- Flash Next on CUDA: sampled draws take one launch and one wait a step, with the same tokens; `TF_FLASHNEXT_BATCH_DRAWS=0` restores per-stream draws (#2927, fixes #2920).

- Qwen 3.5 on CUDA: Qwen3.8-27B's affine-4 prompts from 2,048 rows run the a and b projections in one launch, with the same tokens (#2925, fixes #2911).

- Nemotron 3.5 on CUDA: with several streams that share a draw mode, every stream's MTP draft draws and target draws run in a fixed number of launches (15 draw-side launches a level instead of about 112 at 8 greedy streams); tokens unchanged (#3124, fixes #2910).

- CUDA: the release server refuses, by name at startup, a GPU it has no kernels for (#2914, #2904).

- Linux: `TENSORFOLD_MEMORY_PRESSURE=1` (or `on`) opts the shared lane host into the memory-pressure governor, with levels set from PSI's stall readings; off by default (#2156, fixes #2129).

- GLM-5.3-Flash on CUDA: prompts take the TF_GLM_INDEX_CUDA kernels by default (0 keeps tf_glm_scores), with the same tokens; on GB10s a cold long prompt's first token comes 0.6% to 13.7% sooner at TP=3 from 131,072 to 2,000,000 tokens and 6.7% sooner at TP=2 at 1,000,000 tokens, and shorter prompts at TP=2 stay within about 2% either way (#3159). Thanks to @Bizuayeu.

- Living Weights (`--slide --slide-drift-gate`): the recall wordings a request supplies are held out of the lesson writer's plan. A planned question that matches one under the gate's own contamination check is dropped and replaced, so the gate no longer refuses a lesson as "supplied recall is missing or trained" for a wording the writer made itself; a lesson that can't reach its three-example floor without them is refused as "the plan could not avoid the supplied recall wordings". With no recall supplied, or the gate off, nothing changes (#2929, for #1389). Thanks to @jimthedj65 for the panel run that found it.

- Tests: two host tests in `test-server-cpu` pin the server's incremental reply text: a character split across tokens streams only once it is whole, and each chunk decodes only the previous chunk and its new tokens, never the whole reply (#3022).

- Server: an Ollama-compatible API serves `/api/chat`, `/api/generate`, `/api/embed`, `/api/tags`, `/api/show`, `/api/ps` and `/api/version` through the same chat, completions and embeddings paths as the OpenAI routes, with NDJSON streaming and named refusals for unsupported options (#3342, fixes #3117).
- Server: each `/v1/models` entry now ends with `input_types`, the content parts the model takes: `["text"]`, plus `"image"` with `--vision`, plus `"video"` when the checkpoint reads video and the server loads `libtfvideo`. A `video_url` part sent to a model without video now gets HTTP 400 (`invalid_request_error`) instead of a 500, decided by the same startup check, so the listing and the refusal agree; a server whose model reads video loads `libtfvideo` at startup and says once in its log when it is missing. The other keys are unchanged (#3019, fixes #3004). Thanks to @WebReflection for the design.
- Unlimited-OCR-2 on native Metal (M5 GPUs): Baidu's BF16 release as published serves page images through
  `tensorfold-native serve --vision`; one stream, greedy, up to 131,072 tokens. On the recipe's single pages its text
  is identical to the release's own `infer` in torch bf16, or departs from it only where two candidate tokens lie
  within one bf16 step of each other, the same two torch's float32 run weighs. The five-page document is served the
  same way; its departures are listed in the recipe beside float32's (#2074). Thanks to @BobClawblaw.

- Server: with thinking off, the reasoning effort a request names reaches the chat template (GLM's head follows it), and the reply reports it; a server's own `--reasoning-effort` no longer changes a thinking-off prompt (#3017, fixes #1911). Thanks to @ss-cong for the report.

- Tests: host tests drive 200 refused, cancelled or failed requests down each lane-host path they reach (refusal at admission, cancels while queued and mid-request, backend errors, no lane memory, and a mix) and check none strands a lane, page or slot (#3015, for #2135).

- Tests: the cluster bring-up test of a stopped peer checks the membership's real promise instead of a two-second wall bound that failed on busy CI runners (#3310).

- Nemotron Omni on CUDA: when an image request's setup fails (more image rows than the budget, or an encoder error), its image rows are now cleared. Before, the next text-only request on the same engine spliced them into its prompt and gave a wrong reply with no error (#2985, fixes #2943). Thanks to @jishnuvenugopal.

- Nemotron on Metal without an MTP head: concurrent streams now share one exact round instead of taking turns. Replies are unchanged. On an M5 Ultra, two streams decode about 20% faster, four streams about 75%, eight streams 2.3 to 2.5 times as fast and 24 streams 3.2 to 3.5 times; one stream is unchanged (#3005, for #2968). Thanks to @Nipale-ai for the independent check.

- HIP: the TCP fabric Kind, for two hosts without RDMA, gains a device side: a proxy thread stages each call's device memory through a pinned host slab, the caller's stream only writes a ready word and waits on a done word, each proxy copy has a 30 s limit, and every rank refuses a bad part size together. Nothing selects the Kind yet (#2961, refs #2065). Thanks to @Shoestring-dev.

- GLM-5.3-Flash on CUDA: a decode window's DSA select spreads each row over many blocks (`TF_GLM_DSEL`, default on; `TF_GLM_DSEL=0` keeps one block a row) and picks `tf_glm_select_rows`' pools. At TP=4 on four GB10s, the decode round after a 1,040,384-token prompt is 5.05%, 9.36% and 11.36% shorter at 1, 4 and 8 streams, with every reply unchanged (#2722). Ported from patch 0067 of Mia's AI Lab's GLM-5.3-Flash stack. Thanks to @Bizuayeu, and to Mia's AI Lab (@MiaAI-Lab) for the kernels.

- Serve: `tensorfold serve --config FILE.toml` reads serve flags from a flat TOML file, so a launch can be checked in and reused. A key is a flag's name without `--`, and `model` names the model. The command line wins, and a repeatable flag given there replaces the file's list. Relative paths start at the file's folder (`model` and `drafter` only when they start with `./` or `../`). A mistyped key or a refused value names the file and line before a model loads. A file other users can write, or one that sets `api-key` while others can read it, is refused. TensorFold Web refuses `--config` as an extra flag (#2885, fixes #2882). Thanks to @laudney.

- CUDA: the shared dense engine gains an image path for recipes that declare an image tower: each lane holds its request's image rows, which the planner counts per lane so an admitted request never allocates more, images encode once when the lane begins, and a prompt chunk may cut through an image; an image span the prompt does not hold is refused naming `--vision-image-tokens`, and a tower of the wrong width or a tower served without `--vision` is refused by name; text-only recipes declare the same as before, and no served model changes (#2768, part of #1927). Thanks to @laudney.

- CUDA kernels: dots.mocr's image tower gets two kernels of our own: `tf_dots_vision_rope`, the 2-D rotary over the q|k|v rows with FP32 cos and sin and q and k rounded to BF16 as Transformers does, and `tf_dots_patch_bias`, which rounds the patch bias twice (`bf16(bf16(y) + b)`) as the reference does; both have kernel contract entries, planted controls and records for five SMs, and no served path launches them yet (#2767, part of #1927). Thanks to @laudney.

- GLM-5.3-Flash on CUDA with tensor parallelism: a `prompt_logprobs` request over about 100 tokens no longer hangs every rank at TP=3. The logit gather now broadcasts one block a rank, with staging of 2.5 MB in the sampler and 39.6 MB in the prompt-logprob buffers, and replies are unchanged (#1571, fixes #1559). Thanks to @gilby.

- Server: chat and completion streams can carry the exact committed token IDs. A client opts in with `stream_options.tensorfold_token_stream_version: 1`; the stream then interleaves `tensorfold.token.chunk` events (an offset and the committed IDs, including reasoning, tool markup and EOS tokens) with the usual chunks, and every chunk carries a `tensorfold_stream` anchor (the token count so far and the last ID, plus each logprob entry's raw token position when entries are present). `capabilities --json` reports `token_stream_versions: [1]`. Unknown versions, non-streaming requests and Cortheon multi-round replies get HTTP 400 before generation. Streams without the option are unchanged. exo's proposed TensorFold backend reads these IDs instead of retokenizing text (#3285).

- README: Pick a model gains a GLM-5.3-Flash Jammed XSFP4 NZ5 row, the checkpoint in the `NVFP4_NZ5` form that #2894 reads, and the GLM CUDA recipe names it beside Jammed XSFP4 (#2981). Thanks to @Bizuayeu.

- HIP, Qwen3.8-Flash-Next on one RDNA 3.5 GPU (gfx1150 to gfx1153) serving alone: MTP draft chains now stop under a 0.8 confidence floor by default (was 0.3), found by the same one-rank rule `prefill_step` uses; `--mtp-confidence` still overrides it, and other HIP GPUs and families keep 0.3. Replies are unchanged. On a Strix Halo iGPU (gfx1151) one stream decodes about 6% faster and four streams 2.8% (greedy) to 4.6% (sampled) faster (#2697). Thanks to @gilby.
- Server: a reply that keeps a tool-call envelope as plain text now says so. `tensorfold.kept_tool_calls` counts the envelopes that name a tool the request did not offer and the malformed ones, and lists up to eight unoffered names, on the whole reply and on a stream's final chunk; `/metrics` gains `kept_tool_calls_unoffered_total` and `kept_tool_calls_malformed_total`. Replies are otherwise unchanged (#2814, for #2800). Thanks to @tarsnake for the report.

- CI: the No GPU zig and zig-windows jobs get 90 minutes, as test-host now takes about 50 (#3298, #3300).
- Server: logprobs work with tools, stop strings and reasoning, and on the Responses API; a logprobs request the engine cannot serve is refused with the route's own error shape (#3206).
- CI: the app workflow keeps its Linux AppImage artifact for 3 days instead of GitHub's default 90 (#2966).

- CI: the Linux no-GPU job runs `zig build test-host`, which collects the named host tests and compile checks apart from nine reviewed exclusions (the optional xgrammar steps, the release-path check, the two large-state timing commands, which stay available for explicit runs, and four fixture and source-pin checks held back under #2031); the build graph refuses empty checks, stale exclusions and aliases that bring excluded work back (#2095, part of #2031). Thanks to @garvrao80.

- Docs: `docs/environment.md` says that `TF_GLM_PROF=1` runs GLM's prompt steps one chunk at a time, with no pair or solo steps, so its prompt timings are of that shape (#2990). Thanks to @Bizuayeu.

- Tests: the TCP bootstrap's three-rank gather test and the multi-rank RoCE vote test join every rank they started before returning, so a failed spawn or check no longer leaves threads writing to a finished test's frame (#2963). Thanks to @Defilan.

## 1.2.8

- GLM-5.3-Flash on CUDA: a tensor-parallel abort reaches the ranks' communicator from the engine's start, once, and a start-up failure after an abort no longer destroys the communicator again; serving and replies are unchanged (#2918, part of #2560). Thanks to @laudney.

- Metal: MiniMax-M3, Spark2.5 and Llama take their NaN-aware bf16 argmax from one shared source; the compiled code is unchanged (#2949, part of #2251). Thanks to @jschmied.

- Metal: the image towers of GLM, Step-5, Gemma 4 and Qwen share one source for bf16 rounding and threadgroup sum and max; GLM's, Step-5's and Gemma 4's row softmax share one body, and Step-5's, Qwen's and Gemma 4's LayerNorm statistics and output share one (GLM's, which rounds twice, keeps its own); the compiled code is unchanged (#2948, part of #2251). Thanks to @jschmied.

- Tests: the dashboard page's test runs on every OS, so Linux CI covers it, and no longer expects a paged prefix cache tile the page never had; `zig build test` passes on Macs again (#2946).

- Video input: libtfvideo decodes MPEG-4 Part 2 and H.264 streams that declare no B-frames on up to four frame threads, 2.1x to 3.3x faster on an M5 Max and 2.5x to 3.4x on an x86_64 Threadripper 3960X (the decoder alone), with every intact frame equal to before; on damaged clips the return codes, frame counts and frames before the damage equal before, and frames after it stay within main's own run-to-run spread. H.264 with B-frames keeps main's slice-threaded path, because frame threads conceal damage there differently, and a stream that contradicts its own headers falls back to it (#2863). Thanks to @swbiggart.
- Video on Linux: `libtfvideo.so` links with a version script that exports only its four `tf_video_*` functions, so on x86_64 `zig build video` links `tools/zig/build_ffmpeg.sh`'s FFmpeg with its assembly, where before the link stopped on thousands of `R_X86_64_PC32` relocations against FFmpeg's own tables, and a CI check (`check-video-exports-linux`) refuses a build that exports more. Its frames equal PyAV 19.0.1's byte for byte on 23 clips. On aarch64 the library stops exporting FFmpeg's API; real video there is unchecked. macOS is unchanged (#2861). Thanks to @swbiggart.
- Qwen 3.5, 3.6 and 3.8 on CUDA: decode windows of 2 to 8 rows run at 4 or 8 rows instead of being padded to 16, about 1.5% faster at four streams on a GB10 with Qwen3.8-27B (MLX 4-bit), with the same tokens (#2934, fixes #2909).

- Server: `POST /v1/requests/{id}/cancel` cancels a running or queued request by its `chatcmpl-`, `cmpl-` or `resp_` id through the same engine cancel a disconnect sends; the reply ends `cancelled` with the tokens it had, and other streams are unchanged. With API keys only a full or `[admin]` key may cancel; a server without keys answers only direct loopback callers and refuses proxied requests (403 `loopback_only`) (#3193, fixes #3172).

- Tests: the Responses cancel test waits for the turn's first token before it cancels, as the chat cancel test already does, so a slow runner no longer fails it on an empty output; the server is unchanged (#3255).

- Qwen 3.5, 3.6 and 3.8 on CUDA: a served one-row step no longer copies the recurrent state for a rollback that can't happen, so decode is 1-2% faster at one stream and about 4% at four on a GB10 with Qwen3.8-27B (MLX 4-bit), with the same tokens (#2933, fixes #2908).

- Metal: Recursive's Flint (40B-A2.5B MoE) is served natively from `RecursiveSI/flint-int4` on M5-class Macs, with its kernels and 2048-wide router under the kernel contract, a 262,144-token window, copy drafts and the prompt cache; `FLINT_LOAD_LIMIT_GB` caps its memory, and Step-5 now shares the same load budget, so a `STEP5_LOAD_LIMIT_GB` above the Mac's RAM is refused by name (#1177, fixes #1175). Thanks to @BobClawblaw.

- CI: a newer push to main cancels main's older No GPU run (a landing train pushes one commit a PR, and the train's own run has tested the tree), the nightly keeps its own run, and the app checks run on pushes to main only (#3230).

- Intel XPU: Qwen3.8-27B's prompt `gdn_out` kernel keeps its scale bookkeeping in cheaper exact forms, for 22.6% less kernel time on an Arc Pro B70 (736 to 570 ms over a 32K prompt) with byte-identical outputs, its fallback included (#2921, refs #2859). Thanks to @dinadur.

- OCR: the native HIP engine reads page images through `POST /v1/ocr` in Mistral's OCR contract (its Python and TypeScript SDKs), with dots.mocr's reader (a box for each layout block). Mistral crops share one image budget per request (256 images, 4 times the page pixels, 16 MiB plus 2 MiB a page). An option that changes content and that TensorFold cannot apply, such as annotations, is refused, and so are PDF documents and `pages`. A page cut at the context limit or out of its model's format fails the request with HTTP 422; `docs/api.md` lists the contract's fields, statuses and limits (#2570, #2440). Thanks to @laudney.

- Docs: the Intel Arc (XPU) page notes that its B70 prefill row predates 1.1.0's more precise prompt DeltaNet, which costs about 5% of a 32,768-token prompt with GPTQ g128 in the raw runner, with tokens unchanged (#2906, measured in #2859). Thanks to @dinadur.

- Internal: the CUDA kept prompt-state identity is written once through any hasher, so the execution witness (#2741) can hash the same parts with SHA-256; every kept key stays byte for byte what it was, pinned by tests against 1.2.7's sequence and a fixed key, so saved prompt states still reopen. Nothing a user sees changes (#2903, part of #2741). Thanks to @kotevcode.

- Tests: the CUDA source check (`tools/zig/check_cuda_sources.py`) declares the SDK names main's kernels use, so it passes all 918 checks again (#2902). Thanks to @Bizuayeu.

- Qwen3.8-27B on Metal: slot 0's rewind point is now made even beside a prompt cache that can hold a whole-context state, and the warm pass keeps it, so a client that sends the last reply back without its reasoning resumes in place at its history's end instead of a turn further back (on an M5 Max at 32k with a 5 GiB cache, turns 1-6 of a 7-turn chat took 16.5 s and 18.9 s of summed time to first token against 217 s, with identical replies); a client that sends the reply back as generated makes the same fill calls as before; a background pass at depth runs in narrower chunks, so a request arriving mid-pass at 128k waited 0.5 s against 4.1 s; slot 0's 146 MiB rewind buffer counts against `--prompt-cache-gib` room (#2723). Thanks to @ThinkOffApp.

- Prompt cache on the core pool (the `TF_KV_SHARE` families, Qwen 3.5/3.6 on CUDA, and Qwen 3.5 and Nemotron on HIP): the radix store holds each pool page once, however many entries name it, and pins the node a keep or restore is using. A snapshot save that takes pool pages (Gemma 4, Kolibri-1, Spark2.5, Dory) can no longer make reclaim prune the leaf it is writing to. Replies and cached counts are unchanged. The store also learns checkpoint parts and prefix groups, which no family uses yet (#2875, part of #2444). Thanks to @laudney.

- GLM-5.3-Flash on CUDA at four ranks or more: when the default split prefill's start-up exchange with every rank fails, as on a switchless ring of four, the failing rank now prints a refusal naming `TF_GLM_PREFILL_REDUCE=gather`, and rank 0 names it too when another rank fails first. Before, every rank stopped on a bare `ncclGroupEnd` error. Start-ups that succeed are unchanged (#2868). Thanks to @Bizuayeu.

- HIP on gfx1151: the routed prompt tile runs an expert of at most 8 rows in K-parallel passes inside the same launch, with the matrix path's bytes; with Qwen3.6-35B-A3B (MLX 4-bit) on a Ryzen AI Max+ 395 (gfx1151) at one stream, served cold prompts of 64 to 256 tokens are 11% to 22% faster (1.5% at 1,024), and logits and served tokens equal main's. gfx1150, gfx1152 and gfx1153 share gfx1151's table and take the same cut, unmeasured; other cards' tables leave it off (#2878, fixes #2795). Thanks to @AbrahamCete.

- Internal: one block-FP8 reader in `core/quant/fp8.zig` loads the FP8 expert weights and their scales of Flash Next's MTP head, Drama 3 on CUDA and Kolibri-1, widening bf16 scales by the same bit shift and copying f32 ones as before; every packed buffer is byte-identical to main's on synthetic checkpoints of each family (no real checkpoint was loaded), and only Flash Next refuses non-finite scales, as before (#2892, #2460 item 7). Thanks to @jschmied.

- CI: the macOS nightly runs `zig build test-native`, the Metal engine host tests, installing the Metal toolchain when the runner lacks it and printing its cold and warm wall time (#2891, fixes #2880).

- Tests: `qwen27_served`'s reply-history test follows #2699's rule (each conversation's newest state is kept first under pressure), and a new case checks that a regenerate restores at the history mark when the cache has room, so `zig build test-native` passes on main again (#2889, fixes #2881).

- Serve: a later `--compact-at` replaces an earlier one, as for every other serve flag; `--compact-at auto --compact-at 0.5` used to keep automatic compaction because the fraction never cleared it (#2883). Thanks to @laudney.

- GLM-5.3-Flash on CUDA: `TF_GLM_CONTEXT_CEILING` (opt-in) lets GLM open windows past 1,048,576 tokens, read once when the model opens; with it unset nothing changes, and cold prompts and decode on two and three GB10s read level with main (#2765, refs #2663). Thanks to @Bizuayeu.

- Metal on M5: prompt lane projections at every width (8-, 6-, 5-, 3- and 2-bit and the oQ mixes) take a chunk's 16-row blocks in one dispatch, as 4-bit already did; Qwen3.8-27B MLX 8-bit cold prompts are about 33% faster on an M5 Ultra (769 to 1,029 tok/s at 2K, 769 to 1,027 at 8K) with identical tokens, and decode is unchanged (#2851, for #2818).

- GLM-5.3-Flash: the DFlash2 drafter's startup line and docs give its licence as Apache-2.0, as its model card now says (#3084, for #1583).

- CUDA kernels: a bf16 format for grouped experts runs a checkpoint's own bf16 expert weights in mma fragment blocks, with relu² up and fp32 or bf16 down, in decode and prompt forms; no served checkpoint selects it (it was written for Nemotron 3.5 Transcribe, #1631), and every other expert format's dispatch is unchanged (#1630). Thanks to @BobClawblaw.

- DeepSeek-V4.1 on CUDA: `zig build dsv41-assets` now builds `tf-dsv41-assets` at ReleaseSafe whatever `-Doptimize` says, so `aot-needs` plans the same Triton variants about 15 times faster (713 s against 45 s at a 65,536-token context; a GB10 plan at 524,288 tokens had taken about 45 minutes) (#3007, found on #2270). Thanks to @Defilan.

- Docs: the CUDA memory plan says what each setting decides and which file reads it, including that an unset `--context` takes the family's default capped at the model's own window and `--context 0` takes the model's window (#3028). Thanks to @Bizuayeu.

- Qwen3.8-27B with DFlash2 on M5 Macs: one greedy request at the default 16-row window uses the long-copy driver again, so copy-heavy replies such as a whole-file rewrite run at about 792 tok/s instead of 241 on an M5 Ultra (#3013). Every copied token is still verified by the target, so replies are the same tokens. Sampled requests, concurrent streams, wider windows and M1-M4 Macs keep the lane loop; `TF_QWEN27_LANES=1` keeps every request on lanes (#3069).

- Cortheon: a page link survives whitespace around `href` or inside its URL: `href ="…"` and a quote after a newline are kept, an unquoted link ends at a tab, CR or LF, and a tab or newline wrapped inside a link is not part of the address (#3006). Thanks to @ppardus.

- Qwen3.8-Flash-Next on HIP: verify windows run their DeltaNet from the round's plan, so a window writes no state snapshot a row, and its keep replays the kept rows through the same scan. Drafted and undrafted replies are unchanged: every drafted reply equals the same request with drafts off, and concurrent streams equal solo ones. Decode is 2–5% faster on Strix Halo (gfx1151) at one to four streams; shapes the plan kernels cannot take keep the per-row path, and no variable selects it (#2728). Thanks to @gilby.

- Slide rollback: a fact graph is removed only when its own folders file names the folder being rolled back, and its folders file goes with it; a graph whose folders file can't be read is left in place and printed (#3073).

- Chat templates: a template is held to a nesting depth at load, and its render to a step count, stack depth and scratch memory, so a crafted template can't hang or exhaust the server; real templates stay well under each limit (at most about 30% of the memory and 15% of the steps), render byte-identically, and render as fast as before (#3072).

- DeepSeek-V4.1 on Metal (experimental, opt in with `TF_EXPERIMENTAL=deepseek`): Macs now serve the release checkpoint natively with `tensorfold-dsv41` (`zig build dsv41-metal-serve`) for text prompts only. Prompts and replies share rounds through the lane core with DSpark drafts, and the prompt cache reports `cached_tokens`. Rounds with three or more decoding streams decode plain (no draft pass, drafter ingest or copy windows), and when fewer streams decode again the drafter catches up from the target, so replies are unchanged. On an M3 Ultra and an M5 Ultra with 512 GB, drafts make one stream 1.21x to 1.50x faster than `--no-drafts` and two streams up to 1.13x faster, three and four streams are level, and `token_sha256` is equal in every cell (#1720, part of #1676). Thanks to @gilby, and to @3utsu for an independent M5 Ultra receipt.

- Internal: `Admit` and `Ledger` move unchanged from `core/engine_api.zig` to `core/engine_admission.zig` and keep their names under `engine_api`, making room for the execution witness's hook; nothing a user sees changes (#2896, refs #2741). Thanks to @kotevcode.

- Qwen3.8-27B on Metal: prompt passes no longer write the GDN tails buffer, which nothing read. Replies are unchanged; on an M5 Ultra with the MLX 4-bit checkpoint, time to first token is 0.45% to 1.16% shorter at 2K, 8K and 32K prompts, one and four streams (#2915, for #2905).

- Flash Next on CUDA at `--tp 2`: a prompt pass wider than 64 rows reduce-scatters its routed experts' FP32 slots by row halves, sums each rank's rows and gathers the sums, where it all-reduced every slot; decode rounds and verify windows keep the all-reduce. Every reduced value is the same single add and the slots are summed in the writeback's order, so replies keep their tokens. Over two GB10s' RoCE link rank 0 sends 3.43 MiB a prompt token instead of 5.81, and cold prefill of 2k to 32k tokens is 26.5% to 26.8% faster there and 30.9% to 33.9% faster on two RTX PRO 6000s (an 8,192-token prompt: 7.12 to 5.62 s and 3.61 to 2.70 s) (#2977). Thanks to @swbiggart.

- Tests: `tf-cuda-test flashnext-rank RANK PORT timeout` passes again on two GPUs. NCCL start-up keeps its 30 s bound and only the stalled collective gets 200 ms, and both ranks meet once their communicators are up, so `timeout` and `eof` fail the collective under test, not the start-up (#2976, fixes #2975). Thanks to @swbiggart.

- Tokenizer: a split pattern is held to a work allowance per piece (2,048 instructions a byte, counted, not timed) and refused at load when too deep or too large, so a crafted tokenizer or prompt can't hang the pre-tokenizer; every split of the patterns we serve is unchanged (#3071).

- Cluster pull: a pull that would leave a file held only in part is refused unless the caller allows unverified bytes (off by default); a pull that ends whole still resumes and is checked against the manifest's hash. No shipped command calls the cluster loader yet, so nothing changes for users (#3074).

- Server: under connection pressure (96 of 128 slots open) one client address holds at most a quarter of the slots, and an idle keep-alive connection gives its slot up only when every slot is taken. New flags: `--max-connections` (1–1024), `--max-connections-per-address` (0 turns the share off) and `--trusted-proxy ADDRESS` (repeatable; never counted, like loopback). IPv6 clients are counted by /64. Below pressure nothing is refused (#3048).

- Grammar budget: exploring a grammar counts its parser work and stops at a fixed limit (2^38 steps); a grammar past it is refused with HTTP 400 and never served a partial mask, and every grammar under it explores and masks exactly as before. There is no time limit, so the answer does not depend on the machine or its load (#3037).

- XPU (Nemotron, Gemma 4, Qwen3.8-27B and LFM3): a token id at or past the embedding table is refused before the lookup, and the loaders that took the embedding table as stored check its shape when it loads; an 8-bit Qwen3.8-27B MLX checkpoint on XPU is now refused at load by name (#3047).

- HIP (Nemotron, Flash Next, Qwen3.5 and Nemotron Parse's draft path): a token id at or past the embedding table is refused before the lookup, and the loaders that took the embedding table as stored check its shape when it loads (#3046).

- Tokenizer: a token id past the cap (2^24) is refused when the tokenizer loads, instead of growing the id table without bound (#3033).

- Cluster: a node on a real host takes only the nodes its cluster file names and believes a node only about itself; relays and news about third nodes are dropped (#3039).

- HIP ranks: a follower checks each step's counts against its message before using them, so a malformed step is refused instead of read past; a zero-row prompt chunk that is not the last is still taken (#3042).

- Cluster pull: a file pulled whole is checked against the manifest's hash; a mismatch deletes the file and fails the load (#3043).

- Pull: a repository file under the engine's reserved names (`.tensorfold*` paths and `*.tensorfold-rollback`) is refused, so a model repository can't overwrite the engine's own state (#3032).

- Server media: a media URL whose host resolves to more addresses than the lookup's queue holds no longer hangs the fetch; every address is still checked against private ranges (#3035).

- Server: compaction notes and the fact graph are written owner-only through a unique temporary file renamed into place, so a planted link can't redirect the write (#3031).

- Sessions: a saved session's chunk can be no larger than the reader's buffer, so a crafted file is refused instead of read past it, and the disk tier's folders and files are owner-only (#3030).

- Server: a request body that no route reads is capped at 64 KiB, and a larger one gets HTTP 400 (#3029).

- DeepSeek-V4.1: both ranks print the startup settings line, and its transport field now reads `comm=roce` or `comm=nccl` with its source from `TF_COMM_BACKEND`; DeepSeek says once at startup that it does not read `TF_ROCE` when that is set, where the line used to report `roce=1(set)` for `TF_ROCE=0` (#2877, for #2715).

- GLM-5.3-Flash EXL3 on CUDA: a whole prompt pass routes its experts in one call instead of 1,024-row calls, and writes straight into its output slots, with bit-identical rows (#2852, for #2819).

- GLM-5.3-Flash on CUDA: with its MTP head and `--mtp-confidence`, a temperature-0 stream now drafts the depth its acceptance rates support instead of the full 15-step chain every round, while the confidence floor still cuts what the window verifies; replies are unchanged, and at `--mtp-confidence 0.5` one greedy stream decodes 16% (code) to 28% (chat) faster at TP=2 on two GB10s and 22-46% faster at TP=3 on three (#2864). Thanks to @Bizuayeu.

- XPU (Intel Arc Pro B70) with Qwen3.8-27B: a prompt chunk whose output nothing reads stops its last layer at the keys and values, and the chunk that is read runs the rest of that layer on its last 64-row tile only, as CUDA and Metal already do; logits, keys and values are byte-identical at ten prompt lengths, and the cold first token comes 1.3-2.5% sooner at 8K to 66K prompts with identical replies (#2854, fixes #2849). Thanks to @SergiioB and @Mirrdhyn for the B70 runs.

- Qwen 3.5 on CUDA: a stream's whole prompt fill runs exactly once, so with `--prompt-cache-disk` or `--learn-conversations` the startup probe no longer refuses with `ProbeUnmarked`, and a readout no longer runs a second, unread text pass; served replies are unchanged (#2838, fixes #2804).

- HIP: the qwen3_5 engine has a DFlash2 draft engine for chains: it walks the core `draft_tree`, shares one `prior` table with CUDA, and refuses an absorb whose start differs from its features; in the drafter test with Qwen3.8-27B on gfx1151, 0.86 of first drafts are right and a round makes about 5 tokens (greedy), and without a drafter the 27B's and 35B-A3B's logits on HIP are byte-identical to main's; the server doesn't use it yet (#2726, part 4 of #1563). Thanks to @AbrahamCete.

- Tests: the cancelled-benchmark test checks that a cancelled run saves one cancelled sample and never publishes, instead of counting requests that race the stop, so it no longer fails on a busy runner (#2865, fixes #2853).

- HIP Flash Next: a decode round's n-gram table gather spreads over the parked host workers and asks for its pages first (`MADV_POPULATE_READ`), so first-time page faults overlap; on one Radeon 8060S (gfx1151) with Qwen3.8-Flash-Next oQ4e at 4 streams, cold decode is about 45% faster sampled and 18% greedy and the cold 8K first token about 10% sooner, with warm decode level and tokens unchanged (#2695). Thanks to @gilby.

- CI: the serving pins (`test-gradient-serving` and `test-qwen-serving-host`) run on every pull request, not only in the nightly, so a change to a pinned serving file carries its re-pin. `experts.zig` is re-pinned for #2843 (#3011).

- Tests: the images route test fixture can no longer hang a test run on macOS. Its route closes its end of the socket on every exit and the client's writes are bounded, so a route that answers before reading a large body ends the write at once (#3010).

- CUDA EXL3 grouped experts launch and size their storage at the caller's tile and pair count, so decode no longer launches three quarters of its grid empty, and Qwen3.6-35B-A3B EXL3 sizes its grouped storage for 36,864 pair rows instead of 163,904 (about 3 GB less); outputs are bit-equal (#2843, for #2823).

- CUDA: dots.mocr's text decoder serves text prompts on a GB10 from the publisher's BF16 weights, on a new shared engine for dense GQA decoders (`zig/src/cuda_dense/`); `--vision`, prompt caching and fp8 caches are refused by name, and served CUDA checkpoints are unchanged (#2673, part of #1927). Thanks to @laudney.

- The prompt cache can keep a bounded ladder of intermediate checkpoints under a long prompt's history mark, so a later, compacted prompt resumes inside its retained prefix instead of the shared cut. On one GB10 with `nvidia/Qwen3.8-Flash-Next-NVFP4` and drafts off, a 104K-token request that kept its first 100K resumed 65,536 tokens instead of 2, cutting TTFT from 50.7 s to 19.9 s with the same tokens; a cold 165K prompt paid 0.9 s more, and the 8 GiB cache held two more states. A follow-up after that turn resumed 65,536 tokens too, because the compacted turn evicted the larger states. `TF_PROMPT_INTERMEDIATE=1` enables it for Flash Next on CUDA; it stays off by default. Its checkpoints go after a conversation's other redundant copies but before any conversation's newest state, and take only the room left after the endpoint, the rewind state and other requests' promised keeps (#1953, fixes #1909). Thanks to @javierbits.

- Metal: kernels nothing launches are removed: Qwen3.8-27B's `prompt_glue.metal` and `prompt_state.metal` (six `q27_prompt_*` kernels) and core's `tf_lane_rope` with `Attention.rotate`; saved Qwen3.8-27B prompt states on Metal are recomputed once after upgrading, since their identity covers the kernel sources (#3065, part of #2251). Thanks to @jschmied.
- Tests: main's nightly is green again. The Flash Next learn, prompt and compare tools build again on Linux (#2585 had put one file in two modules), and the dense serving and serving-identity pins take the changes #2579, #2585, #2285, #2205 and #2789 made, each named beside its pin. Serving is unchanged (#3002).
- HIP: Qwen3.8-Flash-Next's MTP head takes a prompt chunk on the prompt tiles, not a decode window at a time, so cold prompts finish about 5% sooner at 8K and 32K on a Radeon 8060S (gfx1151). Replies are unchanged; the head's caches and drafts are not bit-identical to before (#1878). Thanks to @gilby.

- Cortheon (`--cortheon`): DuckDuckGo results are kept, and its ads still skipped, when only the spelling differs (either quote style, a `class` attribute in any letter case, an unquoted `href`, spaces around its `=`, or a line break before it); a duplicate whose scheme or host differs only in letter case is dropped while paths and queries keep their case, and the PyPI, npm and crates.io allow-list takes the host in any case with the path exact (#2750). Thanks to @ppardus.

- GLM-5.3-Flash on CUDA: with `--vision` and no video library, rank 0 says at startup how much each stream sets aside for `--vision-video-tokens` rows that no request can fill (128 MiB a stream at the default 16,384), and that `--vision-video-tokens 64` on every rank cuts it to 512 KiB (#2813). Thanks to @Bizuayeu.

- CUDA: `Qwen/Qwen3-Embedding-0.6B`, `-4B` and `-8B` load on the native engine from the published BF16 weights and serve `/v1/embeddings` (last-token pooling, unit-normed, `dimensions` crops). On one GB10 the worst cosine distance to float32 is 1.55e-4, 1.34e-4 and 1.08e-4 (transformers' own BF16: 1.88e-4, 1.79e-4 and 1.77e-4), a request's vectors equal each input sent alone, and a reranker folder or a flag the family does not serve is refused by name (#2285). Thanks to @Arminova.
- CUDA: `Qwen/Qwen3-Reranker-0.6B`, `-4B` and `-8B` load on the native engine from the published BF16 weights and serve `/v1/rerank`, scoring a request's documents as one decision whose shared start runs once a pass. On one GB10 the worst score from float32 is 5.5e-5, 6.2e-4 and 2.9e-4 on 16 documents of up to 2,579 tokens (transformers' own BF16: 3.4e-5, 2.8e-4 and 2.2e-4), a document scored alone equals its score in a request of 16, and a prompt past the window is refused (#2995, part of #2261). Thanks to @Arminova.
- Qwen3.8-27B on Metal: the startup line says how many streams draft ("for both streams", "for all 4 streams", "for 8 of 16 streams"), the smaller of the stream count and `TF_Q27_DRAFT_SLOTS`, instead of "for one of them"; log text only (#2806).

- Server: `--profile fast` refuses as not planned, since a speed mode that changes output tokens is not shipped; `--profile fast-exact` now names the token gates it still needs, and an unknown spelling is told that `stable` is the only served profile (#2794). Thanks to @devopsfortunato.
- Qwen3.8-27B on Metal: three glue kernels nothing launched (`q27_norm`, `q27_mlp`, `q27_gdn_post`) and their host mirrors are removed; saved prompt states on Metal are recomputed once after upgrading, since their identity covers the kernel sources (#2816, part of #2251). Thanks to @jschmied.

- Pipeline stages: the shared stage driver pipelines rounds, so rank 0 sends round r + 1 while the later stages still run round r, and a stage that echoes a round short or empty is refused by name; tokens are checked equal to one engine on the same binary (#2579, part of #2005). Thanks to @jschmied.

- GLM-5.3-Flash on CUDA: tensor-parallel shares and layer sums go through one mesh layer (declared shares, one reduction boundary over a `Collective`), with the same gathers, bytes and order and tokens equal to main at TP=2. In any family on CUDA, an aborted `tp_group` call now ends as `Aborted` instead of stopping the process (#2789, part of #2560). Thanks to @laudney.

- Tensor parallel on CUDA: with `TF_ROCE=1` on every rank, three ranks or more take the one-shot RoCE all-gather for decode-sized gathers, byte-equal to NCCL's, falling back to NCCL with one warning when a peer can't be reached, and GLM-5.3-Flash's DFlash2 drafter MLP splits across every rank; without it they keep NCCL, two ranks run as before, and MiniMax-M3 keeps NCCL at three ranks or more. With `TF_ROCE=1`, GLM-5.3-Flash decode is about 6% faster at one and two streams on three GB10s (four streams level) and 12.9%, 10.4% and 6.6% faster at one, two and four streams on four GB10s, with the target's tokens unchanged; drafter acceptance can move slightly, since the split MLP sums in another order (#2205). Thanks to @shanedertrain.

- Flash Next: twenty-nine `TF_FLASHNEXT_*` settings refuse a malformed value by name at startup, before any device work on CUDA, and a Metal load refuses them too; blank `TF_FLASHNEXT_KV_PAGE_TEST` and `TF_FLASHNEXT_KEEP_LATE` read as unset, and a non-finite confidence is refused (#2585, part of #2370). Thanks to @devopsfortunato.
  device or checkpoint work, through the shared environment table: unset and blank keep the default, a valid value keeps
  its meaning, and the switches are exactly `0` or `1` (#2585, for #2370). Thanks to @devopsfortunato.
- MOSS-Image on Metal: `tf-moss-image-generate` makes a picture from options alone (`--prompt`, `--negative`, `--width`, `--height`, `--steps`, `--seed`, `--guidance`) at the card's defaults, and refuses skip-layer guidance by name; `tf-moss-image` still runs a reference case (#2719, for #1531). Thanks to @devopsfortunato.
- Tensor parallel: `fabric/tp` gains a TCP transport for hosts without RDMA (`Kind.tcp`), the same collective contract over one stream socket a pair of ranks, failing by name on a desynchronised call, a late frame or a lost peer; `tf-tp-test tcp-host` checks two hosts bit for bit over it. No serving backend can select it in this release, so every engine is unchanged (#2718, part of #2065). Thanks to @Shoestring-dev.

- Tests: `zig build tf-tp-check` builds a checker for the per-rank collective and logits dumps of a mixed Metal and CUDA tensor-parallel run (dump versions 1 to 3), and `zig build test-tp-check` runs its tests on synthetic dumps. Nothing in this release writes those dumps, so serving is unchanged (#2321, part of #1236). Thanks to @ThinkOffApp.
  writes, and `zig build test-tp-check` runs its tests (#2321, part of #1236). Thanks to @ThinkOffApp.
- Tests: `core/lanes` gains a shared depth sweep any core drafter can run, a fresh run at each depth from 1 to the block and one zig-zag run, each checked against a reference pass, so an adapter that ignores its hold depth or drafts past its block fails (#2729, part of #2460). Thanks to @jschmied and @EugeneClaw.

- CUDA: `TF_DSPINE_WINDOW=N` (16 to 8,192, opt-in) narrows a Qwen3.8-27B DSpine drafter's sliding window to N rows without editing the checkpoint; a value outside the block size and the checkpoint's own window is refused when the drafter opens, and unset keeps the checkpoint's window. Drafts are verified, so replies are unchanged (#2705, after #2633). Thanks to @jschmied.

- Metal: Spark2.5's and Llama's bf16 decode matvec kernels come from one source, with the same compiled code; Qwen3.8-27B saved prompt states on Metal are recomputed once after upgrading (#2792, part of #2251). Thanks to @jschmied.

- Metal: the image towers' and Spark2.5's and Llama's prompt GEMMs share one `gemm_nax` kernel macro, with the same preprocessed source; Qwen3.8-27B saved prompt states on Metal are recomputed once after upgrading (#2787, part of #2251). Thanks to @jschmied.

- GLM-5.3-Flash on Metal: the TP2 sparse-attention and KDA-rows kernels are the full kernels' templates at 32 heads, with the same compiled code; saved GLM prompt states on Metal are recomputed once after upgrading (#2786, part of #2251). Thanks to @jschmied.

- Metal: Qwen 3.5, LFM2-MoE, MiniMax-M3 (with its DFlash2 and DSpark drafters), Step-5 and Spark-X read MLX affine modules through one core reader, `core/quant/mlx_affine.zig`, and LFM3 takes its modules' stored shapes from it while keeping its own checks; loads are unchanged, and a module the reader refuses now reports `UnexpectedAffineTensor` and is named in the log (#2583, part of #2460). Thanks to @jschmied.

## 1.2.7

- GLM-5.3-Flash on CUDA: with `TF_GLM_LAYERS=N`, serve's start-up memory check counts the weights by tensor from the shard headers, only those the load reads (the first N layers, the MTP layer when drafts are on, the embedding, norm and head), where it counted every checkpoint file. A 20-layer thin load of the 163.6 GiB checkpoint now counts 66.6 GiB without drafts. Unset, the count is the files' as before (#2788, fixes #2745). Thanks to @wojo.

- Build: `zig build -Dgpu=<gpu>` compiles again; the `-Dgpu` products did not set `is_release`, which the server has read since 1.2.5, so every such build failed (#2879). Thanks to @tacosta for the fix and @Defilan for finding it.

- Lanes: where a family learns its shared rows' cost on the machine (`learn_row_costs`, GLM on Macs without tensor units), a fit that shows rows cost less than the table says now lowers their price instead of counting as nothing, so a table timed on a slower build no longer keeps drafts out that would pay. The fall clears the same noise test as a rise, and a round never prices below its streams' plain width. While a stream count has no fit, its rounds now reach the width they measure (the likeliest drafts first), not only stop there, so a table that prices every draft out still gets its wider widths measured. Only how many drafts a round verifies changes; replies are unchanged, and families that do not learn row costs are unchanged (#2777, fixes #2776).

- Tests: the serving pins name the changes #2721, #2753 and #2802 made to six pinned sources, so `test-gradient-serving` passes on main again (#2872).

- Flash Next on Metal: the host's status reads the FSR cache counters through a pointer the host keeps from open, not through the engine, so `zig build test-native` no longer crashes in two host tests that build a host without one; served behaviour is unchanged (#2876).

- Docs: `docs/optimizing.md` says how to approach speed work in TensorFold: measure first, keep every token exact, and write what lands from our own code, with a worked example (#2740, #2739). Thanks to @jschmied.

- Responses API: WebSocket mode. `GET /v1/responses` with a WebSocket upgrade takes `response.create` events and streams the same events as SSE, token-equal to it; `previous_response_id` continues `store: false` chains from a per-socket cache, with `stream_id` lanes, `generate: false` warmups and OpenAI's 60-minute limit, so `client.responses.connect()` works unchanged (#2749, fixes #2746). Thanks to @laudney.

- Tests: host tests that rely on the operating system refusing access skip by name when run as root, so those tests no longer fail in containers that run as root; as an ordinary user nothing changes (#2757, part of #2748).

- Flash Next on CUDA: a draft-head row that comes back non-finite now fails as `ProposalNonfinite` instead of `ProposalPaddingPick`, sampled draft candidates are checked for count, finite values and column range before sampling, and verify rows are checked the same way after the one completion wait their path already makes, before any output token is written (grammar-masked columns excepted); a refused row logs one line naming the stream and the draft length, with the row's top and log-sum-exp where it has them. Finite rows pick exactly as before, and prompt passes and decode (chat and code, 1 to 8 streams) read level on a GB10 (#2753, refs #2734).

- GLM-5.3-Flash on CUDA with a DFlash2 drafter: shared rounds size each stream's drafts by its last grant plus the slack again, trimmed at verify, instead of pricing them first from chances the drafter's chain cut zeroed, so a stream no longer stays at no drafts while its peers decode. On two GB10s at TP=2 with distinct prompts, four-stream decode is 3.7% faster greedy and 3.5% faster at temperature 0.7; one stream, the MTP head and every reply's tokens are unchanged (#2793, fixes #2720). Thanks to @kelchm.

- Tests: three serving pins take their files' new hashes after #2609, #2680 and #2709 changed them, so `zig build test-gradient-serving` passes on main again; test files only (#2798).

- Qwen3.8-27B on Metal: a client that sends earlier replies back without their reasoning now resumes a follow-up turn at the end of its last message instead of far short of it. On an M3 Ultra with `--prompt-cache-gib 5` and a 34K history, such turns resume about 34,100 tokens instead of 7,424, with the first token in about 0.3 s instead of 85 s, while clients that keep the reasoning resume as before; replies are unchanged (#2811, fixes #2791).

- Living Weights: a lesson's subject is never a number group ("12 500", "7,400", including thin-space and no-break-space forms) or a sentence-opening determiner such as "Any" on its own, so "Any invoice above 7,400 euros requires a second signature by Brightwell Logistics." is about Brightwell Logistics (#2807).

- Qwen 3.5 on CUDA: `--decode-share`'s 512-row cap now reaches the prompt pass, cut inside the cold chunks on a 128-row grid so every cold cut still lands and kept states stay at cold cuts; decoders beside a long prompt wait one short step instead of a whole chunk, the long prompt's own first token comes later, and replies are unchanged. `TENSORFOLD_PREFILL_POLICY=fcfs` now cuts Qwen's prompt steps beside decoders too, at its row count floored to 128 (#2802, refs #840). Thanks to @jschmied.

- Lane host: when the backend fails a round, only the streams it held at the failure (paused ones included) and the prompts whose last piece the round planned fail with it; a prompt still filling keeps filling, and a stream that had already finished delivers its reply instead of an error (#2727). Thanks to @ciprianveg.

- Dashboard (`--dashboard`) and `/stats`: the prompt cache shows its states, hits, held bytes against budget, cached tokens, prefill reuse and its 64 most recently used states; its disk tier, when present, shows reads and writes, latency, queue depth and read-ahead; on Metal, Flash Next's SSD-expert cache shows hits, evictions and occupancy; state ids are hashed only with `--dashboard` on (#2682, fixes #2655). Thanks to @volfco.

- Server: a GLM tool call whose argument value runs into the next key/value pair, or never closes before the call ends, now stays in `content` as text instead of becoming a call with corrupt arguments, whole and streamed (a stream may already have sent the call's first pieces); other GLM calls parse as before, except that a value containing the literal text `<arg_key>` now stays as text (#2831, fixes #2801). Thanks to @devopsfortunato.

- Internal: one core reader for ModelOpt projection parts (weight, NVFP4 or FP8 scales, input scale), with shape checks and refusals that name the module and tensor, now serves Dory's NVFP4 and bf16 projections, Qwen 3.5/3.6's NVFP4 experts and `check-precision`; Dory's MXFP8, Nemotron, Qwen 3.5/3.6's other ModelOpt projections and GLM keep their own readers, and the loaded weights are unchanged (#2691, part of #2460). Thanks to @jschmied.

- Tests: `zig build test-qwen35-copies-host` compiles again, passing the drafter kind `copyMatch` now takes (#2836).

- Internal: core gains one walk for copying kept prompt states, and GLM's copies on CUDA and Metal go through it, with the same copies in the same order; other families keep their own loops. Nothing a user sees changes (#2215, part of #1293). Thanks to @jschmied.

- CUDA, opt-in build (`-Dnative-fp-decode`): qmmf's FP4 decode rows use the shared native e2m1 pair decode, `tf_common::e2m1_pairs`, which equals the existing decode on all 2^33 inputs; the default build's 113 fatbins are byte-identical and GB10 decode is level (#2721). Thanks to @jschmied.

- Qwen3.8-27B on Metal: while a request runs, the keep-warm ticker now commits the residency sets' probe each interval, so the first command buffer after a wide prompt pass no longer waits in the kernel (likely for macOS to wire the model again; not traced). On an M5 Ultra with a 14 GiB prompt cache filling memory, five cold 24K- to 64K-token prompts in a row reach their first tokens 3.5% to 5.9% sooner in total; with the cache off, cold prompts are level. Replies are unchanged (#2725, fixes #2724). Thanks to @mrv777.

- CUDA: beside a DSpine drafter, the dense Qwen3.8-27B copies from its context after 12 matching tokens instead of 20 (DFlash2 keeps 20), so agent turns decode about 6-7% faster at one stream on a GB10 with chat and code level; greedy replies are unchanged (#2703, after #2633). Thanks to @jschmied.

- Tests: a HIP GPU test runs one synthetic DeltaNet layer of Flash Next through `linear()` with the fused prompt prep and with the chain, compares the two bit for bit, and checks from its scratch use that the fused branch ran (#2706, after #2582). Thanks to @AbrahamCete.

- HIP on gfx1151: a routed prompt product takes the 64-row tile only while its experts average at most 64 rows each. #1658's 1,024-row chunk cap never fired, so Qwen3.8-Flash-Next's default 4,096-row chunks (80 rows an expert) had been running on it; they now take the skewed 128-row tile. Flash Next 8K-token prompts reach their first token about 5% sooner. Served Qwen3.5/3.6 MoE prompts (1,024-row chunks, at most 32 rows an expert) are unchanged; Nemotron's 2,048-row prompt chunks (96 rows an expert on Nemotron 3.5 Lightning 30B-A3B) now take the skewed 128-row tile, and its 8K-token prompts reach their first token about 6% sooner. Replies are unchanged (#2576). Thanks to @gilby.

- `TF_GLM_REQUEST_STARTS=1` (opt-in, off by default) lets GLM on CUDA cut prompt passes at a request's message starts, so a chat's next turn resumes at its previous turn's history instead of the last 2,048-row point. GLM refuses it at startup with `TF_KV_SHARE` above 0 or with `--learn-conversations`. On two GB10s at TP=2 (EXL3 TR3, DFlash2), a chat of about 58.7K tokens resumed its later turns at 58,735 instead of 57,344, with replies identical to `--prompt-cache-gib 0` and to the switch off (#2404, part of #2396). Thanks to @laidick.

- Flash Next on Metal (M1 through M4): a decode window of five rows or more now runs its 4-bit experts grouped by expert, so rows that pick the same expert share its launch and replies keep their tokens. A copy stretch decodes 7.7% faster on an M3 Ultra (256.6 to 276.3 tok/s); prose rounds, four rows or fewer, are unchanged. `TF_FLASHNEXT_GROUPED_ROWS` sets the first grouped width and `0` turns it off (#2784, part of #2764).

- Docs: the optimization ledger marks the rows that have open PRs and adds DSpine as row 29 (#2681). Thanks to @jschmied.

- GLM-5.3-Flash on Metal with `--vision`: a prompt chunk sends the vision tower only the images that end after its start, so two interleaved image prompts no longer re-encode images their earlier chunks already injected (12 images through the tower instead of 18 in a host test); each image is still encoded on its own and read through its own span, so the rows a chunk reads are unchanged (#2744).

- Flash Next on Metal: `TF_FLASHNEXT_SCALE_INDEX=1` (off by default; M1 through M4) has the 4-bit expert kernels read each group's scale and bias through a 16-bit index into its tensor's table of pairs: the same values from 10% fewer weight bytes, so replies keep their tokens. On an M3 Ultra with the MLX 4-bit checkpoint, drafted decode on one stream is 1.3% to 3.9% faster (prose 137.3 to 139.1 tok/s, a copy-heavy edit 262.8 to 273.2) and `"draft": false` 0.8% to 2.2% faster, with every token unchanged. The index sits beside the stored scales and biases, which prompt passes still read: 7.3 GiB more in use and about 4 s more load (#2760, part of #2751).

- Qwen 3.5 and 3.8 configs: one tied-head rule reads `tie_word_embeddings` from `text_config` then the root, and a checkpoint that sets neither loads untied, as transformers does (HIP had loaded it tied; Metal's 2B still requires the key); a root and `text_config` that disagree, or a value that isn't a flag, are refused with `BadTiedHead`. Flash Next, LFM2, Kolibri-1 and Qwen 3.5 read `rope_parameters`, legacy `rope_scaling` and their top-level keys through one core reader, and every config they accepted parses as before (#2714, fixes #2561, part of #2460). Thanks to @jschmied.

- CUDA: a family can declare that it keeps no prompt states, so the pool plans no prompt cache for it and `--prompt-cache-gib` is refused by name before the weights load, and that its replies carry no reasoning block, as HIP already allows; every family on main is unchanged (#2710). Thanks to @laudney.

- Tests: `zig build test-fsr-cli-host` compiles again (its module now gets the server's shared json imports), so `zig build test` no longer stops there on a Mac (#2782). Thanks to @BobClawblaw for the report.

- Images: a damaged JPEG whose decode stops before every pixel is written is refused as undecodable, where it could be accepted with rows the decoder never wrote; clean JPEGs decode to the same bytes as before (#2759). Thanks to a community tester who reported it privately.

- CUDA: LightOnOCR-3 0.8B and 4B serve image chat on a GB10 from the publisher's BF16 weights: a plain BF16 Qwen3.5 checkpoint with an image tower the CUDA tower reads and no Clef joint head now opens as chat, its tied head packed from the embedding, instead of the decision-only refusal. The flags it is not qualified on (`--drafter`, `--slide`, `--kv-cache fp8`, `--prompt-precision int8`), towers the CUDA tower cannot read and a joint head beside a tied backbone are refused by name before the weights load. MLX, EXL3, ModelOpt and Clef checkpoints load and answer as before (#2597, part of #1927). Thanks to @laudney.

- GLM-5.3-Flash on CUDA: the router's eight K slices run on the shared mma tiles (`common/router_mma.cuh`), so Flash Next and GLM share one router template; every partial keeps its bytes, and replies, prompt and decode speed at TP=2 on two GB10s are unchanged. The unaligned copy (`tf_glm_router_part`) is gone, and `glue.router` refuses unaligned rows, which no caller passes (#2557, fixes #2535). Thanks to @laudney.

- CUDA: Flash Next's router logits template (`route_logits`) moves into the shared header `common/router_mma.cuh`, with a K-sliced form for GLM's router; its kernels compile to the same machine code on sm_80, sm_86, sm_89, sm_120 and sm_121 (#2556, part of #2535). Thanks to @laudney.
- Qwen3.8-Flash-Next on HIP: a decode round's n-gram table rows are gathered over parked workers, and the pages they need are asked for first, so the page faults of first-time text overlap instead of running one after another on one thread; on a Strix Halo iGPU four cold distinct streams decode about 38% faster, and a cold 8K prompt's first token comes about 10% sooner with its reply decoding about 25% faster. Replies are unchanged.

- Prompt cache: long conversations survive 8 to 16 agents sending follow-ups at once. Redundant states are evicted before each conversation's newest one, admission never evicts a state a queued request resumes, concurrent keeps reserve their room, and the default budget scales with the room left after streams on Metal and unified-memory CUDA (discrete CUDA hosts keep 8 GiB, Flash Next's batch host 16 GiB). On Qwen3.8-27B with DFlash2 at 16 agents, a follow-up's median first token drops from 546 s to 16.5 s on an M3 Ultra and from 90-114 s to 28 s on a GB10, with every reply unchanged (#2699).

- Tests: the thinking benchmark check accepts an unmeasured delivery, so it no longer flakes on busy Linux runners, and the image routes' fixture starts its reader before writing, so its two large-body tests no longer hang where socket buffers are small, as on macOS (#2743, closes #2735).

- Conformance: a Qwen3.8-27B XPU profile (`tools/conformance_profiles/qwen27-xpu.json`, GPTQ 4-bit group 128 with its DFlash2 drafter, four streams on an Arc Pro B70); its first turn carries a 600-item document because the XPU prompt cache keeps states only at multiples of 64 tokens (#2677, landed as #2690). Thanks to @Mirrdhyn.

- Docs: the GLM CUDA recipe covers a four-GB10 switchless ring (gather starts there, the NCCL settings it needs, and the opt-in relay with its measured effect), and `docs/api.md` gives `presence_penalty`'s measured cost to drafting, about 4-10% of tokens a round (#2742, closes #1971 and #2645). Thanks to @Bizuayeu, @BobClawblaw and @jschmied for the measurements.

- Tests: when spawning a rank fails, `host.runWith`, the in-process tensor-parallel transport only tests use, aborts and joins the ranks it already started instead of leaving them waiting on a dead frame, with a test that fails without it (#2700, follow-up to #2491). Thanks to @Defilan.

- HIP: Flash Next sizes its scratch arena from the dry run's peak, counting the MTP head and a verify round's logits. On two Radeon AI PRO R9700s at tensor parallel 2 with a 32k window, each card holds 0.74 GiB less and `--policy prefill_step=2048` loads where main refused it, with replies equal to main's (#2670). Thanks to @millaguie.

- Qwen3.8-27B on Metal: a sampled row's top-k skips 32 logits at a time that cannot beat the k-th candidate, still refusing any non-finite logit, with the same candidates and replies. On an M5 Ultra with Qwen3.8-27B MLX 4-bit and its DFlash2 drafter, sampled verify rounds take 1.6 ms less and sampled decode is 6% faster; greedy is unchanged. The Qwen 3.5/3.6 CUDA engine shares this host draw for each first token and for grammar-masked windows; its unmasked sampled verify rows draw on the GPU. CUDA is not measured (#2507). Thanks to @mrv777.

- CUDA kernels: `tf_dots_qkv_rope` adds dots.mocr's q, k and v biases and rotates its queries and keys in one pass at Transformers' BF16 rounding points (BF16 cosines and sines of an FP32 angle, each product and their sum rounded), writing the rows the paged key and value writer reads, with a contract against FP64 at 1, 16, 128 and 1,024 rows and positions up to 131,071, a planted control and records for five SMs. No model serves through it in this release (#2709, part of #1927). Thanks to @laudney.

- CUDA kernels: `pattn_kernel` gains instances at two query heads a block for head dims 128 and 64, the prompt attention that dots.mocr (12 heads over 2), GLM-OCR (16 over 8) and Nemotron Parse (16 over 8) need on CUDA, with contract entries, planted controls and records for five SMs; paged decode at head 128 gets contract entries at those layouts and `tf_nemo_attn_merge_segs` its record. No served kernel's code changes (#2609, part of #1927). Thanks to @laudney.

- CUDA: the shared KDA module gains `kda.geometry`, which refuses KDA heads or a conv window other than the kernels' (128 keys, 128 values, 4 taps) with `KdaGeometry`, for a family to call at load before anything is allocated or launched, and a host test ties those numbers to `kda.cuh`. No family calls it in this release, so loading is unchanged (#2338, refs #850). Thanks to @ajensenwaud.

- Tests: `tp.device` runs N tensor-parallel ranks as threads on one GPU with device copies, so DeepSeek-V4.1's exchanges (embedding, Engram's column gather and the mHC folds) are checked bit for bit at worlds 1 to 4 on one GPU, and its uneven sampling, dense split KV and lockstep tests run at three ranks. `zig build dsv41-test` builds `tf-dsv41-test` over the family's own kernel images. Serving still refuses three ranks (#2491, refs #2270). Thanks to @Defilan.

- CUDA: the start-up note about pages parked on the kernel's per-CPU lists logs at debug level, so whether it shows no longer depends on the box's memory state; the budget still counts those pages (#2164, follow-up to #2127). Thanks to @jschmied.

- CUDA: seven families (Spark 2.5, Kolibri-1, Dory, Gemma 4, Qwen4, Nemotron and MiniMax M3) take their sampled rule from one function, `cuda.sample.ruleFor`, in place of their own copies (MiniMax M3's hand-filled `Rule` included); a host test checks each old form byte for byte over 25,480 settings, and the fatbins are unchanged. Qwen 3.5/3.6, GLM and LFM2 MoE keep their own forms (#2680, #2460 item 3). Thanks to @jschmied.

- Tests: the dense serving and gradient-serving pins follow three sources main changed (the DSpine draft kernels, Flash Next's shared RMS helpers with the same SASS, and its disk-state keys), so `test-qwen-serving-host` and `test-gradient-serving` pass on main again (#2738, refs #2031).

- Tests: the sessions-writes mixed load holds its pool to one slot's capacity, so it exercises spills to the tier (#2731). Thanks to @garvrao80.

- Prompt cache: when two disk restores in a row fail (a damaged or missing state file), the request now resumes from the shorter state it already had in RAM instead of prefilling from token 0, so the reply's `cached_tokens` reports that state's position (#2694). Thanks to @ThinkOffApp.

## 1.2.6

- Prompt cache: long conversations survive 8 to 16 agents sending follow-ups at once. Redundant states are evicted before each conversation's newest one, admission never evicts a state a queued request resumes, concurrent keeps reserve their room, and the default budget scales with the room left after streams on Metal and unified-memory CUDA (discrete CUDA hosts keep 8 GiB, Flash Next's batch host 16 GiB). On Qwen3.8-27B with DFlash2 at 16 agents, a follow-up's median first token drops from 546 s to 15.9 s on an M3 Ultra and from 105 s to 25.8 s on a GB10, with every reply unchanged (#2699).

- Evidence index: reads saved native capabilities, including unknown and XPU chip labels; advertised facts stay unqualified, and invalid supplied input stops with a bounded error (#2708).

- `--instruct-sampling card` (or `field=value` pairs) serves the model card's instruct sampling to sampled chat requests with thinking off that leave those fields unset; request fields, then the serve flags, then the pairs decide, and the server's own requests never take it (#2626). Thanks to @BobClawblaw.

- XPU: Qwen3.8-27B's DFlash2 drafts go through the core Drafter and Drafted, and each stream's draft tree is keyed with its own request (a sampled shared round read another's) (#2672, #2460 item 5). Thanks to @jschmied, and to @Mirrdhyn for the Arc Pro B70 runs.

- `POST /v1/images/generations` serves an engine's image capability: one picture a request as a base64 PNG, with an `n` other than 1, sizes past 1536 a side or 1,572,864 pixels, `response_format` `url`, unknown fields and a `negative_prompt` that is null or not valid UTF-8 refused by name; a text model's routes are unchanged (#2253, part of #1573). Thanks to @devopsfortunato.

- Server: the tokenizer's memo keeps segments of 64 bytes or more, not 1,024, so a chat's short earlier messages and tool calls are tokenized once instead of on each of a request's renders, with the same ids. On real agent conversations (Qwen3.8-27B tokenizer, up to 60K tokens) a warm encode of the eight longest takes 146-151 µs instead of 680-691 µs, and a one-off prompt is no slower (#2509). Thanks to @mrv777.

- Persisted prompt states (the prompt cache's disk tier and `--learn-conversations`): every family that saves states to disk now keys them by what its loaded run actually computed with, not only the flags as set: resolved arithmetic and kernel choices, every indexed weight shard (subfolders included), and external loaded inputs such as the CUDA Qwen rotary table, a Flash Next pack outside its folder, Flash Next on CUDA's chunk heights and kernel forms, and Nemotron's precision, expert ranks, ModelOpt lane and captured attention variant. A state computed differently now misses instead of resuming, and a resumed state still equals a fresh one. Upgrading starts every kept state once cold, and so does changing a GLM or Qwen Metal prompt chunk height. `GLM_EHPROJ_NAX` now takes only `0` or `1`; other text, which used to read as on, is refused at start (#2287, closes #2131).

- Docs: a reply that quotes a template marker finishes with a plain request, measured on two Qwen checkpoints on a GB10; a client that keeps `ignore_eos` stops on the model's end-of-text and next-turn-open spellings and strips the trailing turn marker, since behind an agent prompt end-of-text alone let 7 of 9 replies run on, against 0 of 9 with both, on Qwen3.8-Flash-Next on an RTX PRO 6000 (#2437, refs #2399). Thanks to @javierbits and @robertung88.
- Conformance: the cancel and evict gates check that a cut reply and an evicted prompt leave the server as a fresh one, with a planted fault for each; the Qwen3.8-27B Metal profile skips evict with its measured reason, and the CUDA profiles run both (#2611). Thanks to @jschmied.

- HIP: the qwen3_5 engine builds the DFlash2 drafter's kernels (tap gathers, key ring, dynamic conv, block attention), tested and in the kernel contract; nothing launches them yet (#2545, part 3 of #1563). Thanks to @AbrahamCete.

- CUDA: Qwen3.8-27B can draft with Tencent's DSpine-b16 when `--drafter` names its folder (never the default). Its code bridge and exact-sender table run on affine-4 projections, and the draft tree walker moves into `core/lanes`. Replies are unchanged: every drafted reply equals the same request with drafts off. On a GB10, agent-shaped requests decoded 2.4-19.8% faster than with DFlash2, and chat and code 10-19% slower, which is why it is opt-in (#2633, refs #2592). Thanks to @jschmied.

- Qwen3.8-27B on Metal: a prompt pass that keeps no row's logits writes only its last layer's keys and values, and skips that layer's attention, MLP and final norm, with KV pages on or off; the prompt state and tokens are unchanged. Served prefill is 1.6% faster at 4K and 2.3% at 16K on an M3 Pro, and 1.2% at 8K and 1.5-1.6% at 16K on an M5 Ultra (#2436, refs #2229). Thanks to @jschmied.

- Nemotron on Metal: the 8 group norms share one source, with the same kernels and bits (#2540, part of #2251). Thanks to @jschmied. Saved Nemotron prompt states on Metal take their identity from the source text, so after upgrading they are not reused: the first long prompt prefills again, and is kept as before from then on.

- Qwen 3.5/3.8: the four config readers check activation, attention gate, bias and recurrent state type from one table with a column per backend; each admits what it did, and a refused config names the part (#2563, part of #2460). Thanks to @jschmied.

- CUDA: Flash Next's PLE gate RMS scales, and the Qwen4 kernel generated from them, call `tf_common::rms_scale`; every function's SASS is unchanged (#2684, refs #548). Thanks to @jschmied.

- CUDA: the stored partial-sum folds before an RMS scale (Flash Next's hyper-connection normalize, hc_down, rinv and hcf prologue, DeepSeek-V4.1's mHC norm folds) call one helper, `tf_common::sum_rn` in `common/fold.cuh`; every function's SASS is unchanged (#2666, refs #548). Thanks to @jschmied.

- CUDA: Qwen's DFlash2 drafter config refuses a `target_layer_ids` list that names one layer twice, as HIP's does (#2674). Thanks to @AbrahamCete.

- Flash Next on CUDA: an empty or whitespace-only `TF_FLASHNEXT_KV_PAGES` reads as unset, so streams take no pool pages, where it used to stop the start with `BadFlashNextKvPages`; every value accepted before reads the same, and numbers with surrounding spaces are still refused (#2619, for #2591). Thanks to @devopsfortunato.

- With `--cortheon`, a DuckDuckGo result whose `uddg` key, `class=` mark (on the full and Lite pages) or `&AMP;` entity differs only in letter case is kept, an ad whose host or `Result--ad` mark differs in case is still skipped, a tool argument keyed `Query` or `URL` is read with the exact key still first, HTML's uppercase named entities decode, and a `data:` link is dropped from a page's links (#2372). Without `--cortheon` nothing changes. Thanks to @ppardus.

- HIP: prompts of Qwen3.5, 3.6 and 3.8 and Flash Next run their DeltaNet recurrence at half a value head a block, with the same bits, so a prompt takes 5-6% less time on Qwen3.8-27B and 6-10% less on Qwen3.6-35B-A3B on gfx1151; Flash Next's prompt conv, split, norms and gates run in one launch (#2582, piece J of #1667). Thanks to @davidtai and @AbrahamCete.

- Server: a reply that max_tokens cuts inside a JSON tool call (`<tool_call>` then `{"name": ..., "arguments": ...`, the form Ripple-65B-Preview writes) returns that call with its arguments as far as written, whole and streamed alike, as XML and GLM cuts already are, instead of leaving the markup in `content`; a call cut before its name is whole or its arguments begin, or naming a tool not offered, stays text; a whole `/v1/messages` reply closes a cut call's input as far as written, as its stream does, where an XML cut was a 500 (#2511). Thanks to @ajensenwaud.

- CUDA: the shared MoE routing glue gains group-limited selection in its sigmoid score form: experts split into equal groups, each scored by its two best values, the best groups kept (the lower group on ties) and the top-k taken from them; a grouped route outside that form is refused before launch. Nemotron, the one family on the score form today, keeps its kernels and bytes (#2334, part of #850). Thanks to @ajensenwaud.

- HIP on gfx1151: a skewed-row matrix tile runs three blocks a WGP for prompts up to 8192 codes deep, with the same results as the padded tile, which stays for every other shape (#2087). Thanks to @AbrahamCete.

- GLM-5.3-Flash on CUDA: decode windows reach 32 rows (from 8), and MTP chains up to 15 drafts (from 3). At TP=2 on two GB10s, prompts of 2k and 8k tokens fill 23% and 13% faster and one-stream code decodes 32% faster, with every reply equal to before (#2257).

- Qwen3.5/3.6 MoE on CUDA: router calls of 257 rows or more (prompt chunks) run on the shared register tiles (`tf_moe_router_tiles`), with every logit's bits unchanged; on a DGX Spark (GB10), Qwen3.6-35B-A3B NVFP4's cold prompts are 13.4% faster at 2K (0.382 to 0.331 s), 14.1% at 8K (1.477 to 1.269 s), 11.8% at 32K (6.772 to 5.970 s) and 9.9% at 64K (15.899 to 14.323 s), with decode and replies unchanged. The 257-row switch is GB10's crossover; `tf-cuda-test moe-router-bench` measures it on other GPUs (#2537, #2499). Thanks to @laudney.
- CUDA: Nemotron's prompt router tiles (`tf_nemo_router_tiles`) move into the shared header `common/router_tiles.cuh`, so other routers can use them; the kernel compiles to the same machine code on sm_80, sm_86, sm_89, sm_120 and sm_121 (#2536, part of #2499). Thanks to @laudney.
- Qwen3.8-27B on Macs: a sampled or grammar-masked verify window draws its rows on up to four host threads, the caller's included, instead of one after another. Every row is still drawn and checked in full, and a failure is still the first failing row's, so tokens and errors are unchanged; on an M5 Ultra with the DFlash2 drafter, sampled decode at one stream is 4 to 8.8% faster (#2644). Thanks to @mrv777.

- Living Weights on Nemotron (`--slide`): a lesson's pocket goes only into the layers whose subject rows carry it and that pass the full verifier, and the neurons it needs are shrunk to what passes; a rejected shrink restores the exact rows and count. A correction overturns a shipped answer with an explicit additive fit and checked deletion of the original, and one that depends on an earlier pocket is refused by fact before fitting. Pretrained weights and kernels are unchanged, and serving without `--slide` is unchanged. `TF_SLIDE_POCKET_DUMP` is read through the environment table: blank means no dump, and a path with a control character is refused at startup (#2025, part of #1968).

- Server: `--unix-socket PATH` serves on a new owner-only Unix socket instead of TCP, so a local client reaches the server without its requests crossing a network interface. It refuses an existing path, a parent directory others can write to (unless sticky) and the TCP-only flags, checks each peer's user, and is refused on Windows (#2389). Thanks to @kotevcode.

- CUDA EXL3 experts: a second finish kernel clamps silu's output, `min(silu(g), L) · clip(u, −L, L)` (Ling-3.1's order), when a layer asks for it. Every other format, and bf16 or SwiGLU-OAI activations, refuse it before launch, and existing EXL3 models are unchanged (#2336). Thanks to @ajensenwaud.

- HIP: the load-time timing of shared rows gives every row a distinct token for any vocabulary; its stride is 7919, or 7927 where 7919 divides the span, so it is always coprime to it. Served vocabularies keep #2652's ids and table, and tokens are unchanged (#2661, refs #2605). Thanks to @AbrahamCete.

- CUDA: GLM-5.3-Flash's KDA chain and saved-row replay move into a shared module (`cuda.kda`) that another family can use. GLM keeps its projections, convolution commit, wide selection and state; its kernels compile to the same SASS on every supported GPU and launch with the same arguments, so replies are unchanged (#2142, part of #850).

- Tests: host pins for the request and flag limits `docs/api.md` and the README state, for the documented `TF_*` defaults and for the server's flag dependencies; a rerunnable replay of the prompt cache's eviction on agent-shaped traces; and a timing of the prompt cache's snapshot index at 16 to 1,024 kept states (#2305).

- GLM-5.3-Flash on CUDA: a malformed `TF_GLM_*` switch, `TF_GLM_DFLASH2_LOG` or `TF_GLM_DRAFT_CONFIDENCE` is refused by name, with its value and accepted form, when GLM's CUDA engine opens, before ranks, NCCL or weights, and only GLM's start stops. The seven 0/1 switches (`TF_GLM_HOST_CACHE`, `TF_GLM_VISION_HOST`, `TF_GLM_PROF`, `TF_GLM_LINK_WAIT`, `TF_GLM_PDL`, `TF_GLM_PROMPT_STEPS`, `TF_GLM_SHARED`) take exactly `0` or `1`, where text such as `off`, `yes` or `2` used to keep the default; the log takes a whole count and the draft cut a finite value from 0 to 1. Five of the seven are registered in the profile registry as identical, so the startup line and `capabilities` report them; the timing `TF_GLM_PROF` and the waited `TF_GLM_LINK_WAIT` move no memory and change no arithmetic, so they stay outside it. Unset and blank keep every default (#2578, part of #2370). Thanks to @Bizuayeu.

- Diagnostics: opt-in startup receipts show Qwen3.8-27B Metal load phases and the first completed non-streaming reply; a bounded standard-library harness records resource counters and the reply token hash (#2640).

- GLM-5.3-Flash on CUDA: with `TF_GLM_PREFILL_REDUCE=gather`, the start-up warm-up posts one all-gather of the same size in place of a send and receive to every peer, so four GB10s cabled as a switchless ring start and serve at TP=4, where on main every rank stopped within 122 s after `ibv_modify_qp` timeouts; split and ring keep their warm-ups, and a gather warm-up that doesn't finish is named in the timeout line as the all-gather (#2569, refs #1971). Thanks to @Bizuayeu.

- Tests: `zig build sessions-writes` drives the real DeepSeek-V4.1 session store and NVMe index with synthetic agent, chat and mixed loads, no model or GPU, and reports the bytes an enabled tier (`TF_DSV41_SESSION_DISK`) writes and reads back; a nightly Linux test checks its accounting against real files (#2660).

- Server: Responses grows each output item in one buffer, and Kimi chat advances its native stream parser through new tokens, so a long reply retains memory in proportion to its length while every reply and streamed event stays the same (#2642).
- Tests: `zig build bench-stream-scan` streams a 32k-token thinking reply (30,000 reasoning tokens, prose, then a Qwen XML, GLM, DSML or Kimi call) through the chat, Messages and Responses routes one or two tokens a chunk, and prints each chunk's request-thread time at 1k to 30k reply tokens, each whole-text step's time and the request arena; under `test-server-cpu` a 300-token reply checks that each route's streamed reasoning, prose and call arguments equal the reply's (#2642).

- Drama 3 on CUDA opens again: since 1.2.5 every open stopped with "unregistered strict environment parser", because `TF_DRAMA_PREFILL_ROWS` and `TF_DRAMA_REFERENCE_CACHE` had no rows in the environment table. Both now have rows, with their old forms and bounds, and the build refuses a CUDA setting read through the table without one (#2658).

- Internal: a CUDA family's disk module may declare its own host staging permit for kept states, so a family that declares a larger permit can write kept states over 1 GiB (none does yet); families that declare none keep the fixed 1 GiB permit, and every family on main today is unchanged (#2337, refs #850). Thanks to @ajensenwaud.

- HIP: the load-time lane cost table times a shared bucket of two or more windows with a distinct token a row, as shared rounds draft, instead of one repeated token; lone windows, one-row buckets, the head step and one-stream servers are timed as before, and only the drafted width can change, never a token (#2652, part of #2605). Thanks to @AbrahamCete.

- Tool calls: a reply's call ids are an HMAC-SHA-256 of the request (its body without `stream` and `stream_options`, the choice and the call's index) under the server's key instead of chance, so a request replayed to the same server gets the same ids, a stream names its calls as its whole reply and the next turn's background prefill do, and a Responses `fc_` item id follows its call; without the key an id reveals nothing about the request, and byte-identical requests under one key share ids. The key is random per server process unless `TENSORFOLD_TOOL_ID_KEY_FILE` names an owner-only file of at least 32 bytes, which keeps ids across restarts and machines sharing it, and a missing, unreadable, linked, shared, short or oversized file stops the start by name; the `call_` and 24 hex digit form and the ids a client sends back are unchanged (#2653).

- Qwen3.8-27B on Metal: after a sampled or grammar-masked verify, only the drafter's taps and head row are waited for; the target's keep follows on the same queue and is settled before the next verify, so the drafter starts sooner, with every token unchanged. One stream sampled with DFlash2 on an M3 Ultra: chat 75.3 to 77.0 tok/s, code 106.8 to 109.8 (#2646). Thanks to @mrv777.

- DeepSeek-V4.1: attention heads now split by whole output groups through the cluster layer's shared rule, so three ranks plan and write their rank files (24/24/16 heads). Serving still refuses three ranks. Worlds 1, 2 and 4 plan, write and emit the same bytes as before; their prepared folders rebuild once after upgrading (at TP=2 on two GB10s, about 10.5 minutes to weights loaded on that first boot against about 5 later) (#2325, part of #2270). Thanks to @Defilan.

- Flash Next on Metal: 6- and 8-bit row products at 2 to 4 rows take two outputs a simdgroup instead of four, so a 2,560 x 6,144 product at 2 rows takes 23.5 to 28.7% less time across the three widths measured on an M3 Ultra; served decode is 2.4-6.0% faster with every token hash equal to main's (#2593, fixes #2553). Thanks to @abm9111.

- Flash Next on Metal: a prompt chunk's staggered segments wait until the first queue reaches the chunk, so after idle, when macOS has unwired the model, a later segment no longer sits in a GPU wait past macOS's limit and fails the request with HTTP 500; warm, nothing waits (#2594, fixes #2552). Thanks to @abm9111.

- Conformance: a Qwen3.8-27B Metal profile (`tools/conformance_profiles/qwen27-metal.json`, MLX 4-bit with its DFlash2 drafter), and a profile key `fresh_env` the kit sets only on the cache-off servers it starts, so the resumed gate gets a fresh side on Metal, where a stream resumes its own last chat (#2612, refs #2460). Thanks to @jschmied.

- Sampling: Qwen 3.5's host draw over a bf16 logits row (a reply's first token and every grammar-masked row on CUDA, every draw on Metal) moves unchanged into `core/lanes` as `sampling_row`, the first step to one sampler; token ids equal main's on greedy, sampled and JSON-schema requests (#2606, part of #2460). Thanks to @jschmied.

- Internal: GLM's CUDA SwiGLU rows move into their own header (`glm_swiglu.cuh`) with a template for a clip after silu; GLM's machine code is the same on all five SMs (#2627, part of #850). Thanks to @ajensenwaud.

- KV pool: a pool's stores join an ordered chain of reclaim hooks, asked in join order until enough pages are free, and one lane host counts a pool, a second refused; every load keeps its one store and its calls, so nothing changes yet (#2528, part of #2444). Thanks to @jschmied.

- Configuration: an empty or whitespace-only `TF_KV_SHARE` (GLM, Gemma 4, Kolibri-1, Spark2.5 and Dory), `TF_QWEN_KV_SHARE` or `TF_QWEN_KV_PAGES` now means unset instead of stopping the start, and GLM's empty or whitespace-only `TF_KV_PAGES` means `auto` instead of `on`, which paged a single GPU and was refused with `--kv-cache fp8`, as `docs/environment.md` says of every variable; so at TP=1 a blank `TF_KV_PAGES` with `TF_KV_SHARE` or `TF_GLM_KV_HOST=1` is refused by name, as an unset one is (#2629, refs #2591). Thanks to @Bizuayeu.

- Prompt cache: `--learn`'s Imprint finds a record by key through an index kept in step with its record list, instead of scanning every record; at 100,000 learned states `find`, `has` and `touch` take 0.02-0.04 µs (were 24-57 µs) and a reload's finds after another writer appended take 1.1 ms (were 2.8 s) on an M3 Ultra, with the same records, order, clock and eviction victims (#2351).

- GLM on CUDA: an empty or whitespace-only value of a setting its start checks (`TF_GLM_MM`, `TF_GLM_PROMPT_TAIL`, `TF_GLM_L2PF` and every other name `Settings.read` reads) now means unset, as `docs/environment.md` says of every variable, instead of stopping the start; `TF_GLM_ROCE_MULTI=1` with a blank `TF_TP_MASTER` or `TF_TP_KERNEL_IMAGE` is refused by name, at TP=2 too, as an unset one already was (#2636, follows #2487, refs #2591). Thanks to @Bizuayeu.

- Tests: compile the runtime Metal libraries selected by each loader, check every registered launch mapping on the host, and keep limits running across unsupported probes, including LFM2 masked prompts on pre-M5 devices (#2601).

- Flash Next on CUDA: a verify window's and a shared pass's graph keys now hash every buffer of a stream's tables (states, conv windows, caches, the n-gram tail and the page table), not its first state and cache alone, so a layer whose buffers move alone gets a new key; nothing changes on today's placement, where every state moves together (#2577, part of #2444). Thanks to @jschmied.
- GLM on CUDA keeps the live half of the double-buffered KDA recurrent state alone in a kept prompt state with `TF_GLM_KV_LIVE_HALF=1` (opt-in): the other half is the state before the last prompt chunk or decode window and nothing reads it after a restore, so a kept state is smaller on GLM-5.3-Flash at TP=2 with replies unchanged, drafts off and on (#2181, part of #2180). Thanks to @volfco.

- HIP: a host-to-device upload copies in 64 MiB windows, one synchronous copy each, so a multi-GiB tensor no longer has its whole source pinned by one copy; uploads of 64 MiB or less are one call as before (#2584). Thanks to @ElderOrb.

- Benchmark clients: `bench_concurrent` and `bench_openai` time content, reasoning and tool-call output separately (header arrival, first payload line, first output of each kind, last output) and classify how each reply ended; token ITL/TPOT is null where a chunk carries several tokens instead of padded with zeros, with a labelled chunk-level estimate beside it; the prompt/TTFT rate is `prompt_ttft_tps`, with `prefill_tps` still written and marked deprecated because it is not the engine's prefill time; `tools/conformance.py --stream` runs the exactness gates on streamed replies, read by the same reader (#2625).

- CUDA: every IEEE RMS scale (Flash Next's hyper-connection norms, DeepSeek-V4.1's mHC norms, Gemma 4's vision-tower q/k norm, the GDN prep and the shared norm and q/k row kernels) calls one helper, `tf_common::rms_scale`, with the same operations in the same order; every function's SASS is unchanged (#2580, refs #548). Thanks to @jschmied.

- Tools: `tools/evidence_index.py` indexes what each family and backend has qualified, on which commit and at which grade (host test, kernel contract, served exactness, served speed), from the receipts, the optimization ledger, the conformance profiles, the LFM3 ledger and known issues, marking stale and failed evidence and leaving unknown what no source states; `docs/evidence-index.md` explains it (#2621).

- File readers: a session header or Linux restart file, a conversation state file (`--learn-conversations`), an EXL3 or EXLR8 trellis shape, a DeepSeek V4.1 Engram sample row, a tokenizer vocabulary id of 2^32 - 1 or an added token whose new id would reach it, or a Drama codec storage count is refused with that reader's own error when its size, offset or count arithmetic would pass 2^64 (2^32 for u32 fields), where a safe build used to panic and a fast build could carry the wrapped value on; every file accepted before reads the same (#2618).

- Sessions: a restore whose page write fails mid-stream gives back its in-flight reads' staging buffers, and a restore or park whose tier queue can't take it leaves no job behind, so neither the next restore nor the store's shutdown waits forever after such an error (#2615).

- Release checks: the release privacy check walks the release tree in Zig instead of the shell `find`, so `check-release-paths` and packaging's stage check run one implementation on every host and `zig build test` passes them on native Windows; a symlink, an unreadable entry or a file given as the tree is refused, and the build-root argument is validated first, as before (#2614).

- Flash Next on Metal and HIP: a config.json with a legacy `rope_scaling` (YaRN) is now refused by name; a `rope_parameters` type other than default already was. LFM2 and Kolibri-1 now refuse both forms; these readers ran plain RoPE under them. Metal Flash Next still takes its long-context factor from `--context` (#2604, fixes part of #2562). Thanks to @jschmied.

- Linux: Nemotron's io_uring checkpoint reads no longer hang at shutdown after a failed read: a read that failed partway through a batch dropped the batch's later completions, so the loader waited for them forever; every reader that skips the page cache or reads aligned spans (row and state files, Engram rows, session restore, Qwen-VL tower reads, GLM's rewritten tensors) is now tested with a file that ends inside the span it asks for (#2608).
- Flash Next on Macs: a server that closes while replies wait in its queue now ends each of them even when it is short of memory. Before, a failed copy at close left those requests waiting for good (#2616).

- Loading: a direct-read load on Linux (Spark 2.5, Dory, Gemma 4 and Qwen 3.5 on CUDA, and Flash Next's experts) that fails now names its reader's error, such as `EndOfFile` when a shard ends inside a tensor it reads, where every failure was `ReadFailed` (#2610).

- Linux: DeepSeek-V4.1's Engram shards on a disk or file system whose direct reads need more than a 512-byte sector, such as an NVMe with 4 KiB logical blocks, are read through the page cache, where their rows used to fail with `EngramReadFailed`; on a 512-byte disk they are still read direct, extent for extent (#2610).

- Linux: an O_DIRECT checkpoint read of a file that ends inside the span it asked for reports end of file instead of a failed read, so Nemotron's CUDA checkpoint reads stop on `EndOfFile` as they do through the page cache (nothing was copied wrongly before; the error was wrong); Nemotron's CUDA checkpoint reader is now tested on the host through its io_uring ring and its thread fallback (#2602).

- CI: the nightly Linux host job now runs `test-pdf-worker`, which spawns the PDF render worker from a Linux `tensorfold-native` so its `/proc/self/statm` memory cap and `close_range` run on Linux, and the new `test-cache-fit-host`, so the prompt-cache budget's no-footprint branch runs at all; both steps were only built into the macOS Metal graph before (#2599).

- CI: the root `pytest` run has its own job beside `zig` instead of being its last step, so a pull request no longer waits about five minutes for it after its tests (#2586).

- CI: the nightly Linux host job gains a `deepseek` shard that runs `test-dsv41-device-host` and `test-dsv41-forward`, so their Linux-only tests (a forked child's fail-fast exit and the model's fatal callback without an NCCL abort) run on Linux; Linux CI only compiled these steps before, and macOS skips those tests (#2598).

- CI: the macOS nightly also runs the thirteen host checks it held back until their fixes landed (#2566).
- Qwen3.8-Flash-Next on HIP fills prompts faster: its sparse attention runs a new kernel with the same sums as before (a lane holds a key and several heads, keys and values staged in the cache type), so replies are unchanged. On a Radeon 8060S (gfx1151), cold prompts of 2,048 to 63,728 tokens finish 29 to 41% sooner; other HIP chips take the kernel but weren't run (#1877). Thanks to @gilby.
- Tools: `tools/conformance.py` runs a family's served exactness gates from one JSON profile, and its own tests run in CI with no device against a fake server with planted faults (#2467, part of #2460). Thanks to @jschmied.
- Dory on CUDA: `TF_KV_SHARE=n` keeps prompts as the KV pool's pages in the shared prompt store, with at most n kept states, and turns Dory's pool pages on, which the startup line and kept states' identity record; with `TENSORFOLD_DORY_KV_PAGES=0` it refuses to load, naming both. On a GB10 at a 4 GiB cache a 25-turn agent loop to 34K tokens spends 10.7% less time to first tokens, about level up to 12K; 72 round-robin turns keep 29 states against 9, with the same replies. Unset: as before (#2430, part of #1657). Thanks to @jschmied.
- KV pages: a window past the engine's own counts toward the startup plan only where the room past every stream's fixed part holds it whole, so a band of rooms no longer leaves the prompt cache at 0 (at TP=3 with a 1M window and eight streams, 38.84 to 40.21 GiB; at TP=2 with a 630,000-token window and four streams, 15.66 to 16.32 GiB), where since #2358 GLM's `TF_KV_SHARE` kept no state and a long conversation's next turn ran its whole prompt again; outside the band every plan is as before. The startup line and the warning under four states a stream name a `--prompt-cache-gib` only where it keeps all the states, and otherwise how many the room holds (#2568, fixes #2547). Thanks to @Bizuayeu.

- Experimental: `TF_TP_ROCE_RELAY=1` relays gathers through both neighbours on a four-rank RoCE ring with no opposite links, instead of falling back to NCCL. Gathers above `TF_TP_ROCE_RELAY_MAX_KB` (64 KiB by default) stay on NCCL, GLM's `TF_GLM_ROCE_MULTI=1` takes the relay at its own TP world, and `tf-tp-test suite` says which NCCL point-to-point references it leaves out on such a ring. Off by default; two- and three-rank behaviour is unchanged (#2352, part of #1971). Idea from blaesus/dsgx10 and Picom-code/pico-dgx-ds4's ring notes, our implementation. Thanks to @Bizuayeu for the four-GB10 ring run.

- Server: control bytes in a request line (C0, DEL and C1) appear in the access log as `\xNN`, so a request cannot write terminal escapes into the log; ordinary lines are unchanged (#2542). Thanks to @chadhurley25075-png.

- Conversation states on disk (`--learn-conversations`): a row block or state file whose trailer sizes add up to the file only by wrapping past 2^64 is refused at open, where a safe build used to panic on the addition (#2544). Thanks to @chadhurley25075-png.

- Docs: the Zig family recipe lists the core blocks on main with the call a family makes, and a family PR names each block it doesn't use and why (#2468, part of #2460). Thanks to @jschmied.

- Spark 2.5 and Dory on CUDA now load with direct reads by default: cold loads on a GB10 go from 5.03 to 2.53 s (Spark X2.6 4B 8-bit) and from 4.79 to 3.79 s (Dory NVFP4), with the same replies. Host memory while loading goes down, not up: Spark peaks at 6.1 GiB resident instead of 9.4 and fills 0.4 GiB of page cache instead of 4.2; Dory stays at 7.2 GiB resident and fills 1.3 GiB of page cache instead of 3.1. `TF_LOAD_DIRECT=0` keeps the old mapped reads (#2449). Thanks to @jschmied.
- Docs: the LFM3 recipe records the qualification rules agreed on #1491 — native no further from an independent FP32 run than the reference's own BF16, partial not pass, the default cold-prefill gap does not block the opt-in text slice, 32k stays the release tier pending long-context fidelity — with an evidence ledger beside the run instructions and a receipts README link (#2416, part of #1491). Thanks to @akol1.
- Gemma 4 on CUDA: `TF_GEMMA4_CHUNK_SOLO` is a row of the shared environment table and the lane core's `solo_chunk.rows` reads it there instead of calling `getenv`, so a family that follows the new-family recipe registers its solo variable; empty or whitespace-only text now means off, where it was refused, and every other value is accepted or refused, with the same message, as before (#2587).
- Tests: the Qwen4 QSA backward host test prints its coordinate and direction lines only when a comparison fails, naming the first wrong one; a passing run writes nothing to stderr (#2588, refs #1852).
- Docs: the image page says how the native server finds libjpeg-turbo 3.1.4.1 for JPEG input: why the release is pinned, the search order and file names on macOS, Linux and Windows, `TENSORFOLD_LIBTURBOJPEG`, and what each startup warning means (#2590, refs #2581).

- Internal: a shared CUDA MLA image (`mla.cu`, `cuda.mla`) for a 512-wide latent with 64 roped columns and 128-wide heads, on GLM's MLA chunk bodies, which move from `glm_glue_attn.cuh` to `common/mla.cuh` and which GLM instantiates at its old widths (its SASS is identical on all five SMs). Its seven launches are under the kernel contract with a planted control each, and `test-mla-twins-host` keeps its absorb, expand and per-rank merge GLM's kernels token for token. No family calls it yet (#2335, refs #850). Thanks to @ajensenwaud.

## 1.2.5

- Tests: the Metal kernel contract's limits pass checks LFM3's launches again; a rebase had dropped their five entries, so the pass stopped at the first LFM3 record with `UnknownLaunch` and left every later launch unchecked (#2565).

- HIP on gfx12 under `--policy matrix=on`: Qwen3 dense checkpoints load each layer's gate and up weights interleaved as one weight, and one WMMA product writes silu(gate) x up in its epilogue instead of two products and `tf_silu_mul`, with the same output bytes: Qwen3-Reranker-8B ranks 16 documents in 0.657 to 0.661 s instead of 0.687 to 0.697 s and Qwen3-Embedding-8B embeds 100 short inputs in 0.901 to 0.911 s instead of 0.940 to 0.948 s on a Radeon AI PRO R9700. The kernel contract checks both fused blocks byte for byte against the unfused launches (#2344, part of #2245). Thanks to @laudney.

- CI: a nightly job runs 246 host checks that no per-PR job ran, in shards with their wall times printed; any move to per-PR jobs waits for those timings, and checks that fail on main stay off until fixed (#2554).

- Nemotron on Macs: the masked prompt shader calls the shared `tf_paged_row` page helper again, so its prompt sources compile; #2322 had used the name #2283 retired the same day (#2548). Thanks to @jschmied, who found it first (#2538).

- Tests: `zig build test-nemotron-prefill-metal-sources` compiles Nemotron's prompt shaders, including both masked sources, on a Metal device without running a kernel; it fails on the helper name #2548 fixed (#2558).

- Lean checks: each new `getenv` that reads a setting outside `platform/environment.zig` is a finding, whether it
  names a `TF_*` or `TENSORFOLD_*` setting or takes a name that is not a literal, such as a new wrapper's; the reads
  already on main, test files and `test` blocks are not counted (#2521). Thanks to @Bizuayeu.

- GLM-5.3-Flash on CUDA: with `TF_KV_SHARE=n`, the startup plan sets a slot aside in the prompt cache for each kept
  state, so the cache keeps as many states as its slots hold, up to n, and the rest of it goes to the KV pool's pages;
  the startup line names the slots and, when fewer than n fit, the `--prompt-cache-gib` that holds them all. A value
  over 64 now stops the server, and a cache too small for one slot (for example `--prompt-cache-gib 0`) keeps none,
  where before it kept them outside the plan (#2358). Thanks to @Bizuayeu.

- Metal: Qwen3.8-27B MLX 8-bit (groups of 64) reads its stored code bytes directly and reuses the producer's group sums, so cold prompts are 18% faster on an M5 Ultra (649 to 768 tok/s at 2K) and decode 7.6% faster, with the same tokens and prompt state; the lane kernel contract now pins 8-bit group-64 projections at the 27B's K splits (#2518, fixes #2502).

- Qwen3.8-27B on Metal: `TF_PROMPT_ROWS` below 128 is refused with the prompt floor's own message again ("needs at least 128 prompt rows … or unset it to use the device default"), which #2405's startup check had replaced with the generic one; other malformed values keep the generic refusal (#2527).

- HIP on gfx12 under `--policy matrix=on`: the WMMA dense tile's big block takes 64-deep K steps over swizzled LDS rows, its barrier orders LDS only, and the block thresholds are tuned again, with the same output bytes: Qwen3-Reranker-8B ranks 16 documents in 0.694 s instead of 0.720 s and Qwen3-Embedding-8B embeds 100 short inputs in 0.946 s instead of 0.974 s on a Radeon AI PRO R9700. The kernel contract checks the new block byte for byte against a frozen copy of the old one (#2280, part of #2245). Thanks to @laudney.

- Fabric: a pipeline stage's boot and round loop is one driver, generic over an engine binding, so a CUDA, Metal or XPU stage writes only its binding; nothing uses it yet. A stop that a middle stage receives now passes on instead of closing the ring (#2241, part of #2005). Thanks to @jschmied.

- KV pool: a family's pool group is sized by its bytes a row over its layers, and a paged CUDA load prints a line of each group's rows a page and padding (the window rows and state outside or beside the pool too), apart from the unchanged startup line; every family stays one group, so nothing else changes (#2532, part of #2444). Thanks to @jschmied.

- LFM2 on Macs: a non-finite value in a masked key no longer reaches prompt attention's output; finite prompts run the same kernels as before, and prefill is level (#2328, part of #1009).

- Release checks: on a Mac release binary, the private-path check no longer reads the code signature's hash bytes as text, which could spell a path by chance and refuse a clean build; the exact build root is still refused there, and the rest of the binary is checked as before (#2524).

- Server: an explicit thinking off that the chat template can't honour (a `</think>` marker but no switch or closable generation prefix) is refused with HTTP 400 before submission instead of being accepted and ignored (Messages' `count_tokens` refuses it too; a request that leaves thinking out, and a server or template default, never counts as one); model discovery's capabilities end with `thinking_switch` and `thinking_applicable`, and the benchmark clients read them (#2170, part of #2139).

- Prompt cache on CUDA: `TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS=1` (opt-in) stops a new prompt state from evicting another conversation's kept states; one that fits only that way isn't kept and is logged once with its size and the free budget, while a conversation's own older states still make room; tokens are unchanged, and unset or `0` keeps today's eviction order (#2533, part of #2346).

- Docs: the Qwen3.8-27B recipe says native serving reads MLX 8-bit with the same flags, above the Python 0.6.6 part where it was easy to miss, with 8-bit measured against 4-bit on an M5 Ultra: decode at its bytes' speed, prompts slower (#2506, refs #2502).

- Qwen3.8-27B on Metal: the startup line reports how many admitted streams DFlash2 can draft for, using `TF_Q27_DRAFT_SLOTS` and the loaded drafter (#2526). Thanks to @mrv777 for the report.

- Tests: the Qwen4 and Dory RoPE word-table host tests print their tables only when a comparison fails, naming the first wrong word; a passing run writes nothing to stderr (#2519, refs #1852).

- Tests: thirteen host checks that no CI job ran build and pass again on main (`test-cluster-loader-host`, `test-exl3-prompt-host`, `test-gemma4-affine-host`, `test-gradient-serving`, `test-metal-residency-owners-host`, `test-qwen-serving-host`, `test-qwen27-prompt-rows-host`, `test-qwen35-draft-frame-host`, `test-qwen35-draft-trees-host`, `test-qwen35-frame-invalidation-host`, `test-qwen35-live-host`, `test-qwen35-shared-host` and `compile-qwen35-rounds-host`). Their fixtures and build wiring follow the engine's current imports and fields. The prompt-rows and shared-cache tests expect blank values as unset, #2527's floor message and the overlaid log and before block. The source pins take main's reviewed bytes, each naming its commit. No engine code changes (#2550).

- Nemotron on Macs: a non-finite value in a masked key no longer reaches prompt attention's output; finite prompts run the same kernels as before, and prefill is level (#2322, part of #1009).

- CUDA: refresh 13 nvcc 13.0 register-count slots from the five-SM 13.0.88 audit; other compiler records and launch geometry stay unchanged (#2515, refs #2395). Thanks to @yguanrong, who found them.

- GLM CUDA: bound the peer warm-up after NCCL init to 300 seconds, aborting its communicator and stopping every rank with the missing peers and observed transport named on timeout (#2512, part of #2347).

- CUDA: a request's finished stats list its prompt pass widths for Qwen3.8-27B, GLM-5.3-Flash and Nemotron, appended
  only where a pass is already known complete. Telemetry only (#2304).

- Prompt cache: `--learn` opens its kept states in linear time, so a server with 100,000 of them starts about 5 s sooner (8.0x faster open); the same states and files are kept (#2316).

- Prompt cache: Qwen3.8-27B on a Mac widens its disk staging permit to one whole state at its `--context`, within `--prompt-cache-gib`, so conversations past about 13K new tokens are saved instead of skipped with `StagingFull` (#2388). Thanks to @mrv777.

- Qwen3.8-27B on Metal, opt-in with `TF_QWEN27_METAL_KV_PAGES=1`: each stream's keys and values live in pages of the core KV pool instead of their own buffers, with greedy replies equal to the default on one and two streams. The paged kernels derive from the default ones, and the page code they share with Nemotron and Qwen3.5 lives in one place. It has run only on Macs without tensor units, and an M5 refuses the flag by name (#2283, part of #1293). Thanks to @jschmied.

- DeepSeek-V4.1 on CUDA: a malformed `TF_DSV41_*` setting is refused by name, with its value and accepted forms, before `Model.open` or the AOT planner touches memory, a device or the checkpoint, and every later reader refuses the same text. All 81 settings are rows of the one startup table, where empty means unset (`TF_DSV41_LOOKUP` keeps blank-means-off). Switches that read any text but `0` as on now take exactly `0` or `1`, so a word such as `false` is refused rather than read the other way; `LOOKUP` and `LOOKUP_PLAN` keep `true`/`on`/`yes`/`false`/`off`/`no`, and `MHC_DEFER` and `COEF_LATE` keep them except `no`, which their old readers read as on and which is now refused. Unset defaults are unchanged, a malformed `TF_DSV41_TOOL_GRAMMAR` is refused at server start unless `TENSORFOLD_TOOL_GRAMMAR` is set, and the startup line shows explicit DeepSeek settings (#2379, #2516, part of #2370).

- HIP: the qwen3_5 engine reads a DFlash2 drafter's `config.json` against its target, refusing one it can't run, and loads its weights as MLX affine-4 (groups of 64), quantized on the host as on CUDA; the server doesn't use the drafter (#2477, part 2 of #1563). Thanks to @AbrahamCete.

- Developers: the Qwen3.8-27B Metal lane check initializes its draft-window costs, and the served draft check compares complete state at the consumed token position, with exact tokens and state bytes (#2493, fixes #2489).

- Developers: `tools/zig/cuda_fragment_check.py` checks that every CUDA file including a function-body fragment (`prefill_attention_rows.cuh`, `qmmf_body.cuh`) declares each name the fragment uses on the branches it takes, and CI runs it beside the shared-copy check. It would have caught the `contract_controls.cu` miss that #2463 fixed (#2495).

- Qwen3.8-27B on Metal: prompt chunks of 64 rows or more run the wide projections with half operands wherever a tile's inputs all fit in half, and keep the fp32 path elsewhere, so logits and tokens are bit-equal to before. Served prefill is 2-3% faster on an M3 Pro (#2435, part of #2089). Thanks to @jschmied.

- TensorFold Web, a local web app laid out like the desktop app (chat, models, learning, API, benchmarks and clusters), ships in `web/`: `tensorfold web` opens it, and on first use offers to install it with uv, pinned to the same release. It starts without network access and reaches a local engine directly, past any system proxy. Adopted from @Stephane-Eden's TensorFold Studio (#1781). Thanks to @Stephane-Eden.

- Qwen3.5 and Qwen3.6 on HIP: sampled streams with an MTP head draft on the graphed head chain, as greedy ones do, with the same tokens: 4-12% more tokens a second at temperature 1.0 on gfx1151 (#2455). Thanks to @AbrahamCete.

- Docs: the README's GLM-5.3-Flash Jammed XSFP4 row and the GLM CUDA recipe say it shipped in 1.2.3, not "on main after 1.2.2" (#2451, for #2041). Thanks to @Bizuayeu.

- Qwen3.8 Flash Next on CUDA: the BF16 prompt tile from #1846 stages less shared memory, gathering K32 fragments from the same K64 pack, with the same output bytes and replies, so cold prompts take another 0.6 to 0.8% less time on a GB10 (#1848). Thanks to @laudney.

- Developers: `python3 -m pytest` from the repository root passes on a machine with no GPU or optional packages, skipping the rest with their reason; the release packaging check is renamed `tools/release/check_package.py`, and CI runs the root suite (#2471).

- Docs and packaging: `docs/evaluating.md` says what to pin when testing TensorFold, how to check a release's signature, which tests need no GPU and which requests to replay. A root `Dockerfile` installs a Linux release archive once its checksum, its signature and every unpacked file's checksum match (#2472).

- Packaging: each stable release publishes its signed Mac arm64 desktop runtime and catalog update from main's release tooling, keeps earlier compatible runtimes and checks each published download (#2465).

- Qwen CUDA with `TF_QWEN_REQUEST_STARTS=1` keeps later chat turns at their own history starts even when turns are under 256 tokens apart. On a GB10 with Qwen3.8-27B 4-bit and its DFlash2 drafter, turns 2 to 6 of a six-turn chat reuse 1,450 to 1,635 prompt tokens and take 0.72 to 1.33 s instead of 1.78 to 2.10 s. Prompt passes are cut at replies, so a reply can differ from the unset path's; resumed and fresh replies match with it set. Unset, nothing changes (#2176, carries #1335). Thanks to @gilby.

- Internal: HIP record counts are pinned in their owning arrays, so additions in different record files no longer edit a shared numeric total; omissions still fail host checks (#2461).

- Qwen3.8 Flash Next on CUDA: BF16 prompt projections take a 128 × 128 tile on sm_12x wherever it fills the GPU, with the same output bytes, so cold prompts take 3.7 to 4.4% less time on a GB10 (NVFP4 checkpoint, 4K to 34K tokens) and replies are unchanged. `TF_FLASHNEXT_PROMPT_BF16=0` turns the tile off, and `TF_FLASHNEXT_PROMPT_ROWS` is gone (#1846, refs #1754). Thanks to @laudney.

- Internal: `compile-cuda-tests` builds again: `contract_controls.cu` declares the prompt-row fragment's page settings (`P256`, `IDS`, `PN`), which its control kernel predated (#2463). Thanks to @jschmied for the report.

- Gemma 4 on CUDA: `TF_GEMMA4_CHUNK_SOLO=2048` lets a prompt pass take 2,048 rows while no other stream decodes, and the usual 512 once one does. On a GB10 with the 31B 4-bit release, a cold prompt's first token comes 4-5% sooner at 4K, 16K and 29K tokens with the same replies, and decode beside a filling prompt keeps its pace; each stream's sliding rings take 1.2 GiB more. Unset, nothing changes. Flash Next's and GLM's solo-chunk switches share the same rule (#2391). Thanks to @jschmied.

- Qwen3.5 and Qwen3.6 on CUDA: a stream's rollback copy shares its verify log's bytes, which are never in use together, so each pooled stream takes 147 MiB less on Qwen3.8-27B and 61 MiB less on the 35B-A3B; tokens and speed unchanged (#2447, part of #1943). Thanks to @jschmied.

- LightOnOCR-3 on HIP: the native server reads `lightonai/LightOnOCR-3-0.8B`, `-1B` and `-4B` (BF16) and serves their OCR prompts, token-exact against Transformers apart from exact BF16 logit ties. With `--vision`, a Qwen 3.5 checkpoint whose vision tower the HIP engine can't read (such as Qwen3.5-9B's 72-wide heads) is now refused at start-up instead of answering each image with a 400 (#1965, for #1927). Thanks to @laudney.

- Vision: PDFs with text no longer crash the render worker on macOS. Each PDF renders in a fresh server process instead of a fork, under the same limits and deadline, and a crash is reported by its signal, for example "the PDF render worker crashed (SIGSEGV)" (#2393, fixes #2385). Thanks to @gordonhatusupy for the report.

- Internal: the kernel contract registry's record joins live in `registry_joins.zig`, one module a line, so PRs that add records for different families no longer edit the same line; every registry list is unchanged (#2422).

- Gemma 4 and Nemotron on CUDA skip the last layers of prompt chunks nothing reads, so cold prompts on a GB10 start up to 3.9% sooner (Gemma 4 31B: 1.3% at 2K, 3.1% at 16K, 3.9% at 32K; Nemotron 3.5 Lightning level at 2K, about 2% sooner at 16K and 32K) with identical replies; a drafter that reads those rows keeps them (#2432, refs #2165). Thanks to @jschmied.

- Docs: the optimization ledger's cells for #2011, #2162 and #2282 say they landed (#2431). Thanks to @jschmied.

- Lane host: a stream paid for at load is a standing lease in the KV ledger, so a family that reserves per request admits as many full-window requests as the window plan, not one fewer, with its prompt cache beside the same streams. No family on main reserves per request, so every current load is unchanged (#2434, part of #1943). Thanks to @jschmied, and to @laudney for finding the gap.

- Nemotron Parse on HIP: NVIDIA's `nvidia/Nemotron-3.5-Parse` is served natively from its FP32 safetensors on a Radeon AI PRO R9700 (gfx1201), with its RADIO image tower, convolution neck and mBART decoder. The token arrays match the published example's on three pages, plain and drafted, solo and concurrent (#1941, part of #1927). Thanks to @laudney.

- Developers: `test-glm-snapshots-host` runs under `test-cuda-host`, as GLM's other host steps do, so CI builds it and runs its 21 tests; its host-cache test sets `TF_GLM_HOST_CACHE` through `sys.env`, so it links on Windows too (#2426, refs #2031). Thanks to @Bizuayeu.

- Conversation states on disk try one shorter compatible state after a refused read before prefilling from the start. Failed reads still name their error in the log (#2442).

- Internal: `families/glm/cuda_engine.zig` goes from 600 to 547 lines; GLM's CUDA chunk gate (`gate`, `shared`, `Wait`) lives in `cuda_engine_gate.zig`, unchanged (#2429).

- Internal: `zig/src/native/metal.zig` goes from 593 to 546 lines; six helpers the Metal open paths share (`chip`, `deviceName`, `prefillStep`, `modelContext`, `gibBytes` and the chip classes) live in `metal_shared.zig`, unchanged (#2425).

- Profiles: Dory's, Gemma 4's and Spark2.5's pool-page switches (`TENSORFOLD_DORY_KV_PAGES`, `TENSORFOLD_GEMMA4_KV_PAGES`, `TENSORFOLD_SPARK25_KV_PAGES`) and Nemotron's paging on Metal (`TF_NEMOTRON_METAL_KV_PAGES`) are registered in the profile registry; the startup line and `capabilities` report them, and the values are read as before with every default unchanged (#2306, part of #1660). Thanks to @devopsfortunato.

- LFM2.5-24B-A2B serves on one NVIDIA GPU from the MLX 4-bit export, on the shared CUDA kernels, with `--parallel` streams and copy drafts; it runs without a drafter or prompt cache (#1492, part of #1488). Thanks to @jschmied.

- HIP: the qwen3_5 engine captures a drafter's requested target-layer taps in each stream's ring, with and without graphs, and planted kernel controls (#2314, part of #1563). Thanks to @AbrahamCete.

- CUDA: the kernel limits audit reads sm_110 resource usage from compiled cubins (#2395, part of #2319). Thanks to @yguanrong.

- Docs: `/health`'s `memory` on Metal is the process footprint from the families with a reader, not `{}`, and `/memory`'s `prompt_cache_plan` row names every Mac family that reports it, with Qwen3.5-2B under `--prompt-cache-gib` (#2439). Thanks to @Whq02.

- Kernel contract: a CPU affine projection (Qwen3.5-2B's 4-bit, group-64 `qmm` on the host's cores) and a CPU RMS norm run through gates 1 to 4 with eight planted controls on any host with no device (`zig build cpu-contract`; CI's `test-kernel-contract`), with output bytes pinned the same at 1 to 16 threads and across column splits on x86_64 and arm64 (#2478, part of #2448). Thanks to @Whq02.

- Docs: `WINDOWS.md` says what the host suite needs on a Windows machine with no usable GPU (Zig alone), how to read the build runner's `failed command:` lines, which tests skip there and why, and how to unzip the Zig download quickly (#2479). Thanks to @Whq02.

- The CUDA Qwen3.5 lanes fill readout prompts in pieces for the joint schema head that follows: from row 0, each piece's final-norm rows go to the readout, 1,024 rows a piece unless the lane host caps it, as on HIP (#2384, part of #2324). Thanks to @laudney.

- Clef-Flash on CUDA: `POST /v1/systemone` serves Cloudflare's BF16 `clef-flash` on one NVIDIA GPU (checked on a
  GB10) with its joint schema head on the GPU (HIP's kernels and products, on cuBLASLt with FP32 compute), and chat
  is refused by name; `TF_LANE_TRACE` gains a `cancel` line for a request cancelled between two prompt calls (#2458,
  part of #2324). Thanks to @laudney.

## 1.2.4

- Docs: four subcommand-flag fixes checked against the code: `slide audit --threshold`'s range, `benchmark --context` and `--kv-cache`, `info` on Flash Next, and `run --device` and `--carveout` on CUDA builds (#2348).

- Configuration: a malformed TF_ or TENSORFOLD_ setting now stops the native server at startup with its name, the text it got and the forms it accepts, before any checkpoint or driver work, instead of being read leniently inside an engine; empty or whitespace-only values still mean unset, and the documented lenient forms stay. `--profile` and the startup line report six more setting groups. A kept disk state's identity now also records explicit prompt widths, Dory's exact-zero setting and the slide group's values, so kept disk states of Qwen 3.5 and Qwen3.8-27B on Metal, and of Nemotron and Qwen 3.5 on CUDA, are prefilled once after upgrading (#2405, part of #2370).

- Tests: `test-quoted-markers-host` checks, with real tokenizers and chat templates named in `TF_TOKENIZER_DIRS` (skipped when unset), that every added-token spelling quoted in a chat request's messages, reasoning, tool-call arguments, tool results or tool schema stays plain text; run on Qwen3.8-Flash-Next and Qwen3.8-27B (#2400, part of #2399).

- Prompt cache on disk: what the store drops as it opens is now said on the log, where it went silently before: a kept state whose file fails its check (a truncated file, a wrong name) or misses one of its blocks, with its cause, one line a cause, and the count of blocks no kept state names any more (a state's file deleted, or a write cut short); what is restored is unchanged (#2397, part of #2349). Thanks to @ThinkOffApp for the run that found it.

- Build: `zig/build/cuda.zig` goes from 600 to 467 lines; the CUDA contracts' CPU references and the server's host tests register from their own build files, with the same steps in the same order (#2420).

- Vision: PDF pages reach the vision tower in their true colours. The render flags set `FPDF_REVERSE_BYTE_ORDER` where printing was meant, which swapped red and blue on every page (#2387, for #2386). Thanks to @gordonhatusupy for the report.

- Tests: `test-gradient-serving` and `test-qwen-serving-host` pass again: their serving source pins take main's bytes after a read of every change since they were set, each a comment, an off-by-default path or a reviewed PR (#2418, part of #2031).

- The engine API carries an optional image capability beside speech: `Info.image` states what an engine's image host serves and a defaulted `VTable.submit_image` hands back one encoded PNG a request through the caller's own list and allocator, so an engine without the entry is unchanged (#2248, part of #1573). Thanks to @devopsfortunato.

- Build: `zig build compile-dsv41-server` and `dsv41-serve` build again: the DeepSeek server module gets the `lanes` module its `/v1/systemone` route reads (#2412). Thanks to @Defilan.

- Tests: four host steps that no CI job runs build and pass again: `test-gemma4-affine-host` pins `affine_mm.metal`'s current bytes, the compile-only Metal contract runners import `masked_sources`, `compile-metal-residency-host` imports `kimi_k3`, and the GLM Metal fact tests give `facts()` a host device object instead of an undefined one, which crashed them at random (#2409, part of #2031).

- Flash Next on CUDA with `TF_FLASHNEXT_KV_PAGES`: a shared round's grouped draft head reads and writes each stream's own pages, so paged streams' replies equal their runs alone again, and paged decode runs as fast as unpaged; default settings are unchanged (#2244). Thanks to @Arminova.

- Tests: `zig build test-glm-snapshots-host` builds again: its copies module imports `core`, which `cuda_snaps.zig` reads for `TF_GLM_PROMPT_TAIL` since #2226 (#2403). Thanks to @Bizuayeu.

- HIP: on RDNA 3.5 (gfx1150 to gfx1153) a prompt row gets the same bytes wherever its chunk starts. The 64-row prompt tile there now takes each key past a row's causal edge as +0, as RDNA 3.5's dot2 rounds a -0 lane apart from +0, so its prompt bits change, and gfx1151's prefill is up to 0.7% slower at 2k and 8k. Other chips keep main's prompt tile and bits, and gfx1201's prompt speed is main's within noise. On every chip, a non-finite value at a key past a row's edge now adds nothing to that row (#2357, closes #2317). Thanks to @laudney.

- GLM CUDA at TP=2 and up: each rank names its startup phases (NCCL init, peer warm-up, weights, calibration, ready), prints NCCL's init device, version and log path, and warns once a minute while NCCL init or the warm-up is unfinished, with the transport seen so far. It only reports; transfers are unchanged (#2354, part of #2347).

- Docs: the serve flags match the CLI: `--metrics-open` opens `/v1/metrics` too, `--learn-conversations` on CUDA serves the Qwen3.5 hybrids and Flash Next as well as Nemotron, Flash Next shares sessions under an explicit `--parallel` above one and refuses `--recall` only on a Mac, and the Metal Qwen3.5-2B keeps prompt states (#2367).

- Internal: the kernel contract's nvcc 13.0 resource records match what nvcc 13.0.88 builds for 57 CUDA kernels (226 per-SM slots), so the five-SM limits gate passes on main; no kernel, flag or launch changes (#2390).

- Flash Next on CUDA: a prompt-cache mark inside a prompt chunk is kept on the way through the pass instead of cutting the pass there, so a new short prompt's first token comes 19% sooner on a GB10, with replies unchanged; `TF_FLASHNEXT_KEEP_INPASS=0` cuts the pass at the mark as before (#1866). Thanks to @Arminova.

- Tests: `tf-moss-image-blocks` gates MOSS-Image's transformer block by block against the publisher's float32 run, within twice the spread of torch bf16's device and CPU runs, on Metal and CUDA (#2294, part of #1529). Thanks to @BobClawblaw.

- Cluster: MCDMA bring-up on real hosts, step 2a of #1594 (#2088). Thanks to @ThinkOffApp.

- Docs: the model recipes match the native server: Gemma 4 serves M1 to M4 through the row path and enforces `"required"` tool calls, Nemotron refuses `--tp` above 1 and reserves 32 rows past a reply, `qwen3_5` serves EXL3 packs on CUDA, the CUDA CLI applies `--alias`, Flash Next on Metal shares sessions through `lane_host` under an explicit `--parallel`, its draft levels are 3, 6 and 8, the grammar library installs into `zig-out/native/lib` on every OS, the Qwen3.5-2B check commands are ones that exist, and three smaller fixes (#2361).

- Tests: `serve_check.py`'s `resumed == fresh` sends its fresh request to an optional cold server (`FRESH_URL`, started with `--prompt-cache-gib 0`) and fails by name if the fresh reply resumed, as the two Zig checks now do (#2381, for #2353).

- Tests: `exl3_load`'s allocation-failure test refuses resizes, as its neighbour in `checkpoint_weights_test.zig` does, so it passes whatever the checkout's path length; it failed at 70 of 102 lengths on main (#2377). Thanks to @jishnuvenugopal.

- Tests: the Qwen 3.5 `resumed == fresh` checks (`check_invariants`' long greedy lanes and `check_radix`'s stress) evict every kept prompt before their fresh run, and fail by name if a fresh reply still resumed, so they compare a resume with a real fresh run (#2374, for #2353). Thanks to @AbrahamCete.

- Internal: 20 more lean findings fixed in core's and the Metal kernels' comments, with no change in behaviour (#2309).

- Internal: the TP host reference and in-process transport add bf16 and f16 sums in fp32 rank order and round once, as documented; sums at one or two ranks are unchanged, and the device checks' expectations don't move (#2366, part of #1971).

- CUDA on integrated GPUs such as the GB10: every other synchronous device-to-host copy now stages through the same pinned buffer as `download` (54 copies in families, tools and tests); discrete cards keep the direct copy, and the bytes copied are unchanged (#2289, for #2102).

- Each native model discovery entry publishes loaded capability booleans, read through the same flag accessor as request admission (#2157, part of #2139).

- Tests: `tf-qwen27-reuse`'s yielded-pass check follows the host's lane loop on M5 chips, comparing state only where the rounds match and tokens always (#2343).

- Tests: the CUDA kernel contract releases each case's buffers when the case ends, so the full run fits in a GB10's memory (#1845). Thanks to @Maxrio9.

- Tools: `tools/zig/bench_sessions.py` replays long agent sessions (a shared harness plus histories of up to 215K tokens) in turn patterns (alternating, bursts, three-way and overlapping), one JSON line per request with `cached_tokens` and timings, reads the prompt-cache series from `/metrics`, can plan without sending (`--plan-only`), and replays one session on a second server to compare token hashes (#2359, for #2346).

- Contributing: `tools/pr_check.py` checks local changes against their merge base before a push (new lean findings, sources over 600 lines, and advisory warnings for private-looking paths and addresses, untracked files included), and the PR template asks for paired main-against-branch cells, the machines a change reaches and switch defaults (#2355).

- Docs: the GLM-5.3-Flash recipe notes that `TF_GLM_CLEAR_THINKING` is read by the native server too, not only the Python engine (#2350).

- LFM3-1.7B on Metal: the text decoder is served from the official MLX 4-, 6- and 8-bit checkpoints, with per-stream convolution and KV state, verification windows, snapshots and the prompt cache. LFM3-VL checkpoints are refused by name until the vision tower lands (#1514, part of #1491). Thanks to @BlivionIaG.

- Docs: ten native `serve` flags that were undocumented now are: `--top-p`, `--top-k` and `--min-p` as sampling defaults, `--compact-at`, `--compact-keep` and `--compact-memory`, Dory's `--loops`, the two silence-onset flags and Drama 3's `--max-frames` (#2345).

- CI: main's `zig` and `zig-windows` jobs reuse main's newest build cache, as a pull request does, so each push compiles and runs only what changed since. `zig_cache_restat --prune` keeps each saved cache to about one build, and a nightly run builds and checks everything from nothing (#2402).

- Qwen3.5 on CUDA loads a plain BF16 checkpoint as a decision backbone (Cloudflare's Clef-Flash), not for chat:
  chat and the flags the joint schema head is not qualified with are refused by name before the weights load,
  and its norms scale by 1 + w in FP32. A quantized Qwen3.5 checkpoint that ships `joint_head_config.json` is now
  refused (`QwenHeadNeedsBf16`), as on HIP: the head runs on the BF16 weights only (#2383, part of #2324). Thanks to
  @laudney.

- Docs: `docs/api.md` lists `DELETE /v1/slide/facts`, and `docs/control.md` no longer says the native server refuses `--spill-gib` and `--vision` (#2341).

- Prompt cache on CUDA: when a kept state is larger than the whole cache budget, the log line now says that `TF_KV_SHARE=n` would keep its prompt rows as the pool's pages, for families on KV pages; nothing else changes (#2333). Thanks to @Bizuayeu.

- Living Weights: `--slide-drift-gate` (opt-in, with `--slide`) measures each lesson's drift on unrelated replies and checks its recall before keeping it; without the flag nothing changes (#2028, part of #1389).

- Internal: 11 more lean findings fixed in core, CUDA, HIP and server comments, with no change in behaviour (#2332).

- Tests: `test-metal-residency-owners-host` compiles and passes again (68 tests), so it can come off CI's exclusion list (#2331, part of #2031). Thanks to @jishnuvenugopal.

- Internal: 9 more lean findings fixed in Metal kernel and server comments, with no change in behaviour (#2329).

- Native DeepSeek V4 and V4.1 prompts follow the recorded encoder outputs, except where those outputs drop a tool's namespace, which we keep. Assistant thinking markers, blank-line text joins and tool schemas change; minimal keeps thinking on at budget 50 and xhigh uses 75. Developer instructions render as system, strict tools keep their existing grammar handling, listings and tool-call history keep qualified function names, and schemas retain namespace descriptions. Invalid user null content, malformed tool-call lists or calls without string id/name/arguments or type function, names outside 1-64 ASCII letters/digits/underscore/hyphen, tool replies without tool_call_id and non-function tool envelopes now return HTTP 400. Ultra keeps its existing refusal because no recorded case establishes a budget (#2193, #2141).

- GLM-5.3-Flash on CUDA: a prompt step takes two chunks while no other stream decodes, each one's exchanges under the
  other's sites, so prompts of 8K to 128K finish about 2% sooner at TP=2, with replies unchanged;
  `TF_GLM_PROMPT_PAIR=0` turns it off (#1423). Thanks to @Bizuayeu.

- TENSORFOLD_PHASE_METRICS=1 adds a bounded request queue-wait histogram and its vLLM alias to native metrics; it is off by default (#2158, part of #2139).

- GLM on CUDA prefetches a decode window's next weights into L2 on a side stream, on by default on GB10 (sm_121) at two ranks or more, inside a 12 MiB budget; replies are identical, and every other GPU is unchanged (#2162, #1580). Thanks to @Bizuayeu.

- Internal: 11 more lean findings fixed in the CUDA kernel headers and the tests' comments, with no change in behaviour (#2326).

- Flash Next on Metal: a Mac with tensor units (M5) now takes the same shared-host defaults as other Macs at an explicit `--parallel 2` or more: replies take 0.8 of a filling prompt's time, and the prompt's steps grow to 512 rows. On an M5 Ultra with the MLX 4-bit checkpoint, two overlapping clients finish in 47 s instead of 127 s, and a 64K prompt beside a 1,024-token reply in 21 s instead of 36-38 s, with the same tokens (#2394, refs #1893).

- Internal: 14 more lean findings fixed in the core library's comments, with no change in behaviour (#2323).

- Pipeline stages across machines: the stage protocol (boot description, round plan, rows layout and keep-alive) with golden bytes for every message, so a CUDA and a Metal stage can be built against the same bytes; nothing serves through it yet (#2060, part of #2005). Thanks to @jschmied.

- Internal: 15 more lean findings fixed in the CLI, cluster and CUDA comments, with no change in behaviour (#2320).

- Internal: 15 more lean findings fixed in the Metal kernels' comments, with no change in behaviour (#2318).

- Kept prompt states: a state saved to disk is reused only by the same build and the same checkpoint files, so a rewritten checkpoint or a new build starts cold instead of reusing an old state; the first long prompt after an upgrade prefills again (#2163, #2131).

- Internal: 42 more lean findings fixed in the tests' comments and the tools' docstrings, with no change in behaviour (#2315).

- HIP builds and loads its runtime on Windows: `hipcc.exe` is preferred and `hipcc.bat` is found through `-Dhipcc`, `PATH` or `HIP_PATH`/`ROCM_PATH` and run through `cmd /c call`, `check-native-hip-host` compiles for the host OS instead of always `linux-gnu`, the runtime is loaded by its Windows names (`amdhip64.dll` and the versioned ones, `TENSORFOLD_HIP` overrides), the admission budget comes from the driver where `/proc/meminfo` and sysfs do not exist, the optional libraries use their Windows names (cuBLAS had been looking for `libcublas.so.13`), and the cooperative grid test runs plain where the driver reports no cooperative launch support (ROCm/HIP#3640) (#2178). Thanks to @ElderOrb.

- HIP: the decode round's residual-add and norm tail issues each row's loads before its branches, and a MoE tail loads its slots' rows together, with output bytes unchanged. On a gfx1151, one-stream decode is 2.7% faster on Qwen3.6-35B-A3B and 1.1% on the 27B. `tf_tail` is now under the kernel contract (#2247). Thanks to @AbrahamCete.

- Qwen3.8-27B on Metal: a round's keep that fails part way (an allocation, a refused keep or path) returns its error instead of aborting the process on an unended command encoder, and after a failed allocation the round can keep again; `tf-qwen27-keep-error` fails each of the keep's allocations in turn and refuses a path after the encoder has ended (#2376). Thanks to @jschmied.

- Docs: `docs/optimization-ledger.md` lists which speed and memory optimizations apply to which native family, and where each stands, with links to the PRs that measured them (#2232). Thanks to @jschmied.

- Docs: the pull request pre-flight asks a PR that adds, finishes or drops a family's optimization to update that family's cell in the optimization ledger (#2243). Thanks to @jschmied.

- Server: a refused `--api-key-file` logs the path it was given, the mode the file system reported and which test failed, once at startup and once when a reload is refused (#2365). Thanks to @Whq02.

- CLI: `tensorfold models --json` prints the cached checkpoints as one document (`schema` 1, each checkpoint's `repo`, `family` and `model_type`); the lines are unchanged (#2364). Thanks to @Whq02.

- Server: tool calls completed just before the thinking-close marker are returned when no answer follows, whole and
  streamed; calls followed by more reasoning or an answer stay in reasoning (#2313, fixes #2310). Thanks to @AdrianBinDC.

- Clusters: a Linux kernel built without transparent hugepages no longer refuses a RoCE start: `prepareRegion` keeps
  `MADV_DONTFORK` strict, asks for `MADV_NOHUGEPAGE` only where THP can apply it, and says at startup when it skips it
  (#2380, for #2378). Thanks to @devopsfortunato.

- CI: the portable-names check runs on every pull request again; since #2274 a reused pass could miss a newly added name
  Windows can't check out (#2311).

- Tests: the Metal kernel contract checks a masked key's non-finite value across every family's prompt attention, with
  the families that still give hidden rows NaN registered as known (#2308, refs #1009).

- Tests: the Qwen3.8-27B decode control in the Metal kernel contract edits the line #2106 changed, so contract runs on
  M5 reach their summary again (#2303, fixes #2301). Thanks to @BobClawblaw.

- Build: `zig build server-cpu` (the CPU-only fake server and engine-less CLI the server tests install) compiles again; its server module gets `core`, as the Metal, CUDA and fuzz graphs give it (#2363). Thanks to @Whq02.

- Serving: `serve` refuses, at start and by name, a `TENSORFOLD_PREFILL_SHARE` outside 0.01 to 1, a `TENSORFOLD_PREFILL_POLICY` other than `fcfs`, and `TENSORFOLD_PREFILL_TOKENS` or `TENSORFOLD_PREFILL_BUDGET` text that is not a whole number. The lane host used to read each one as its default without a word, so a share of 0 meant whole prompt steps (#2369).

- Build: a plain `zig build` on Linux compiles again; the `tf-qwen35-cuda` tool passes the device flag that kept prompt states gained on 4 Nov (#2362). Thanks to @jschmied for the report.

- Developers: `tf-xpu-contract-run` runs the kernel contract's gates 1 to 4 on an Intel GPU through Level Zero, with
  planted controls and gate 5 checked live against the card; its first run covers the Qwen3.8-27B glue on an Arc Pro B70
  (#2269, part of #2080). Thanks to @tolewis.

- Flash Next on CUDA: a shared round's DeltaNet steps run in one launch each across its lanes instead of one launch a lane, so 8 streams decode 3-6% faster on a GB10 with the same tokens; one stream keeps its own launches (#1942). Thanks to @Arminova.

- Qwen4: the rotary table comes from core's exact helper, matching transformers' FP32 values; replies can change where a token was a near-tie (#2223, part of #2000).

- Docs: `docs/api.md` matches the server: the `speculative` draft counters, Responses metadata limits, inline
  `input_file` and Messages `document` PDFs, and the fields it left out (`thinking`, `min_rows`, grammar timings,
  `exact_mode`, `stop_sequence`, health's `memory.limit` and 503 body, `/v1/models`' context and reasoning) (#2299).

- Qwen3.8-27B: a prompt frame below 128 rows (`TF_PROMPT_ROWS=16`) is refused before loading, with the setting, the
  value and the fix named, instead of a bare "TargetBinding" (#2298).

- Docs: the Flash Next CUDA recipe gives `TF_FLASHNEXT_CONFIDENCE`'s real default, -0.4 (the drafts' probabilities
  multiply to at least 0.4), and what its sign means (#2296).

- Internal: 73 more lean findings fixed in the kernels' comments, tests, cluster and fabric, with no change in behaviour
  (#2295).

- GLM-5.3-Flash on CUDA: an EXL3 checkpoint whose `quantization_config` sits inside `text_config` loads as EXL3. Admission already read it there, but the config parser read only the top level, so such a pack was admitted and then asked for NVFP4 dense weights at load (#2327). Thanks to @Bizuayeu.

- Docs: `docs/hermes-agent.md` shows how to use TensorFold from Hermes Agent through the community [hermes-tensorfold](https://github.com/atakann/hermes-tensorfold) plugin (a model provider and a dashboard tab), checked on a GB10 with Qwen3.8-Flash-Next (#2330, part of #2109). Thanks to @atakann.

- Qwen3.5 and Qwen3.6 on CUDA: KV pool pages stay opt-in (`TF_QWEN_KV_PAGES=256`), dense and MoE alike; unset keeps a window each, as before, and `TF_QWEN_KV_PAGES_ALL` unset still leaves the engine's own stream a window. With pages set, `--parallel` is a cap rather than a reservation: a request can wait for pages instead of every stream holding a full-context window. Paged prompt attention stages a chunk's page ids in shared memory, a decode thread looks its page up once a page, and a paged prompt-cache save or restore copies one 2D block a page. Replies are the same tokens on pages and windows (#2011, part of #1943). Thanks to @jschmied.

- Tests: the pull client's security tests build and run on Windows, on a portable fake hub, and CI runs them there
  (#2284). Thanks to @ElderOrb.

- Metal: a request's finished stats list its prompt pass widths (`tensorfold.prefill_widths`, one entry per completed
  target pass) on every Metal text family except Flash Next, whose engine reports none. Telemetry only (#2293).

- Internal: 100 lean findings fixed in core, the server, cluster and the model families (comments reworded to fit one
  line, and Kolibri-1's page geometry in its own file), with no change in behaviour (#2292).

- Build: `zig build -Dgpu=<gpu>` builds the one-GPU server again; its modules now import the profile registry, as the
  full build's do (#2290). Thanks to @atakann.

- Tests: the MOSS-Image per-step teacher gate compares every step with the teacher's fp32 values within bf16's rounding, keeps repeatability as its own check, and calls a missing teacher file inconclusive (#2291, for #1529).

- Docs: `docs/api.md`'s Reasoning section says what a no-thinking GLM-5.3 prompt is on each engine — native appends `</think>` to the template's render, Python 0.6.6 strips the `Reasoning Effort` head — so prompt counts and kept states differ (#2297, refs #1911). Thanks to @devopsfortunato.

- Tests: rollback conformance on the fake lane target (drafts landing 0 to all, cancels between rounds and inside prompt passes, each stream's cache checked after every step), and 12 captured CUDA graph shapes replayed out of order. No defect was found, and no engine code changes (#2161, closes #2138).

- GLM-5.3-Flash on CUDA: `TF_GLM_PROMPT_TAIL=1` (opt-in) keeps a raw `/v1/completions` prompt's state at its last chunk start in the unpaged prompt cache, so a repeat or a longer prompt resumes there, with tokens unchanged. It shares the cache's budget with chat states, so it's off by default; any value other than unset, `0` or `1` is refused by name before the weights load (#2226). Thanks to @Bizuayeu.

- Cortheon: a Windows path whose name holds a change word no longer turns a question into a change request; fallback queries stop at a tabbed sentence end and drop a tabbed list mark; search results with upper-case tags, `HREF=` or single-quoted links are kept; a GitHub file under `Blob` is read as raw text; and an absolute link of another scheme stays as written (#2216). Thanks to @ppardus.

- Developers: `-Dnative-fp-decode=true` (off by default, nvcc 13.2 or later) builds CUDA's prompt16 FP4 tile and FP8 expert prompt tile with the hardware FP4 and FP8 decode on sm_120 and later. Outputs are bit-equal to the default build unless a weight carries an e4m3 NaN code, which only a broken checkpoint has. On a GB10 the FP4 prompt projections took 0.95 to 0.96 of the time. Default builds are unchanged (#2238, refs #1448). Thanks to @jschmied.

- DeepSeek-V4.1 on CUDA with `TF_DSV41_PREFILL=replay`: a conversation saved to the NVMe session tier now restores instead of being refused as `BadBlob` and prefilled again. On two GB10s at TP=2, recalling a 319K-token conversation took 1.2 to 1.4 s instead of 155 to 178 s, with replies byte-identical to a cold prefill (#2182). Thanks to @goshi.

- Docs: `CONTRIBUTING.md` and the pull request template ask authors for their own main-against-branch numbers first; our run follows once the review has no open asks (#2179).

- DeepSeek-V4.x chat renders with its own encoder and schema prompt on the native server, a served image part becomes the image token, and the start-up line names the chat renderer (#1698). Thanks to @jayleaton.

- Tools: compare Living Weights keep rates between two native binaries with fresh checkpoint copies, retained refusal receipts and exact unrelated-token controls (#2027, #1587).

- Tests: the stale serving source pins are re-baselined to current sources; no device re-qualification is claimed (#2175).

- Qwen 3.5 on CUDA: an integrated GPU keeps prompt states in device memory instead of pinning a host copy at each save, still on the host cache budget, and the startup line names device memory; on a GB10, 8k and 32k prompts start 1.6 to 2.1% sooner with the same replies (#2113, #2043). Thanks to @jschmied.

- Kernel contract: an XPU limits backend with gate 5, a `.ze_info` reader and planted controls; no GPU needed (#2155). Thanks to @tolewis.

- Flash Next on Metal enforces `response_format` (`json_schema`, `json_object`) and `tool_choice` `"required"` or a named function at `--parallel 1` too, through the same grammar path `--parallel 2` uses; unconstrained requests take exactly the single-stream path as before (#1969, #1894).

- Prompt cache: a restore the backend refuses now tries the next shorter state kept in memory before prefilling from the start (#2144).

- Native engines that cannot apply presence or frequency penalties refuse nonzero requests with 400; zero, null and omitted penalties keep working (#2166).

- Qwen3.8-27B: a refusal that no `--parallel` or `--context` can fix now names the wired-limit raise, and only suggests one that leaves the system room (#2123). Thanks to @devopsfortunato.

- `api.Structure` keeps the body field that asked for a structure — `response_format`, `guided_json` and the other four, or `text.format` and `output_config.format` on the Responses and Messages routes — so an engine that refuses one can name the field the client sent (#2110, #2084). Thanks to @devopsfortunato.

- Cloudflare's Clef-Flash serves on HIP (Radeon AI PRO R9700): its BF16 Qwen3.5 backbone and joint schema head answer `/v1/systemone` with the release's record encoder, head and answers, the head on the GPU over each prompt piece in the shared rounds; validation errors are 422s with their location, and chat and the other routes refuse the checkpoint naming `/v1/systemone`. `capabilities --json` lists BF16 for HIP Qwen3.5 under a new `decisions` key, apart from the chat formats. Checkpoints whose `tokenizer_config.json` publishes a `pretokenize_regex` split words with it, as transformers does (#2048, #1360, #1952). Thanks to @gilby for the first encoder port (#1361) and to @laudney.

- Tests: the heaviest host test gates build in ReleaseSafe, which keeps every runtime safety check: the Qwen4 host gate's 113 checks take 18 seconds on one 20-core host instead of 4 minutes, and the CUDA host family's gates take a sixth to an eighteenth of their Debug time, for about the same compile cost (#2249, part of #2242). Thanks to @devopsfortunato.

- GLM-5.3-Flash on CUDA: `TF_GLM_KV_SHARE` moves to `TF_KV_SHARE`. With `TF_KV_PAGES=on`, `TF_KV_SHARE=n` keeps GLM's prompts in the shared prompt store that Spark 2.5, Gemma 4 and Kolibri-1 use, with the same tokens, resume marks and memory as GLM's own store, which goes. A server started with `TF_GLM_KV_SHARE` set to anything but 0 or an empty value stops before the weights load and names `TF_KV_SHARE` (#2211). Thanks to @Bizuayeu.

- Qwen 3.5 and 3.6 on CUDA: a prompt chunk's last layer runs q, attention, o and the MLP over the kept row's 128-row tile only, and k and v over every row, so the cache is unchanged and the last row's logits stay bit-equal; on a GB10 first tokens come 1 to 3% sooner. A model served with an MTP head, int8 or images keeps the full last layer (#2229, closes #2165). Thanks to @jschmied and @jungjipdo.

- An engine can refuse a request it cannot serve as asked in words the client can use: the server asks one optional `Engine.VTable.refusal` when the request is whole and answers 400 `invalid_request_error` before any header on chat, completions, Responses and Messages, streamed or not. An engine without the entry behaves exactly as today (#2198, #2082). Thanks to @devopsfortunato, and to @shuuul for the report.

- DeepSeek-V4.1 DSML calls now stream from the invoke name, DSML's own tag, unlike GLM and XML calls, which have none; before, the header waited for the first parameter to close, so a call whose first parameter is the long one now streams while it is written. A DSML call malformed after its name may stream before the whole reply keeps it as text (#2201, #1975). Thanks to @devopsfortunato.

- Vision: image patch preparation is rewritten from published model cards and tested behaviour, with byte-equal grid sizes, normalized pixels and cache identities in 55,503 host cases (#2271).

- GLM on CUDA: the recipe notes that `TF_GLM_CHUNK_SOLO=4096` made prompts 12-14% slower with NVIDIA's NVFP4 checkpoint on two GB10s at `--parallel 1`, so leave it unset there (#2288).

- Flash Next on CUDA at `--tp 2` with drafts keeps prompt states, and no longer needs `--prompt-cache-gib 0` to start. On two GB10s, a chat with about 28,500 tokens of history replies in 1.5 s resumed against 21.2 s fresh, with the same replies (#2214, fixes #1829).

- Flash Next on CUDA: the whole shared expert's down projection writes straight into its output slot, without a scatter, so NVFP4 prompts run about 0.7% faster on a GB10 with the same tokens (#1792). Thanks to @laudney.

- Qwen3.8-27B on Metal: a NaN or infinity in a value a row must not see no longer turns that row's attention output into NaN on the prompt kernels (before M5 and on M5) or the M5 decode prefix. Replies change only where such a value already sits in a masked key, and finite inputs keep their bytes (#2106). Thanks to @cshintov.

- Flash Next on Metal: a lone `"draft": false` reply at `--parallel` above one runs as it does at `--parallel 1`, 17-18% faster on an M3 Ultra with the same tokens (#2272).

- CI: the cache tool's own test runs only when the tool or its test, `no-gpu.yml`, Zig's version or `build.zig.zon` changes, on main too, which saves about 2 minutes of each main `zig` job (#2277).

- Qwen3.8-27B on Metal: a reply that would end well before a long prompt now goes first, and the prompt lends it at most a quarter of its own time. `--decode-share`, `TENSORFOLD_PREFILL_SHARE`, or any `TENSORFOLD_PREFILL_ORDER` other than `srpt` keeps the old order (#2224).

- Flash Next on CUDA: at `--parallel 1` on one GPU, a prompt pass takes up to 8,192 rows, so prompts run 15-23% faster on a GB10 for about 3.2 GiB more memory; `TF_FLASHNEXT_CHUNK_SOLO` still decides (#2246).

- Docs: the slow drafted request after a `draft: false` one no longer reproduces on one Mac, and the expert recipe lists peak memory at each `--ssd-experts` budget (#2237).

- Flash Next with `--ssd-experts`: a request no longer waits for a forecast read it doesn't need, and a forecast that never started keeps the expert it displaced: about 8% faster at 35 GiB and 4% at 17 GiB (#2236).

- CUDA on integrated GPUs such as the GB10: synchronous downloads stage through a per-thread pinned buffer, which guards against a driver fault where a copy into pageable memory could miss pages. Discrete cards keep the direct copy. On an idle GB10, large copies take longer: 212 µs instead of 85 µs at 4 MiB (#2103). Thanks to @shuuul.

- Prompt scheduling: a resumed turn that has not started its prompt pass is ranked by its uncached tail, not its whole prompt, so a long cached history no longer waits behind a cold prefill; a rejected restore ranks the whole prompt again (#2276, #2256). Thanks to @devopsfortunato, and to @laidick for the report.

- CI: a pull request's `zig` and `zig-windows` jobs reuse main's test passes and compiles, C and C++ included, so they run only what its diff changed; main still checks every commit from scratch (#2274).

- Nemotron on Metal: the 16 decode attention partials share one source, with the same kernels and bits (#2263). Thanks to @jschmied. Saved Nemotron prompt states on Metal take their identity from the source text, so after upgrading they are not reused: the first long prompt prefills again, and is kept as before from then on.

- Tests: Metal learning admission checks Kimi's own refusal and runs without shader compilation. Serving is unchanged (#2267).

- Tests: Metal GLM draft-source facts use a defined host capability receiver, removing a random crash from an uninitialized device. Serving is unchanged (#2268).

- CI: main's build cache now fits every runner, because CI compiles host code for one CPU, and `release-paths` and the macOS dev tools use the cache too (#2252).

- Gemma 4 E4B (NVIDIA Nemotron 3.5 Bolt E4B) runs on CUDA from `mlx_lm.convert` 4-bit checkpoints: per-layer inputs in their own launch and layers 24 to 41 on the caches of 22 and 23, with replies equal across streams and resumes (#1222, #2230). Thanks to @jschmied.

- Qwen3-Reranker-8B on HIP computes a rerank request's shared start (the system prompt, the instruction and the query) once a pass instead of once a document, with the same responses byte for byte: 16 documents of 323 tokens, 87 of them shared, take 1.98 s instead of 2.63 s on the dot2 tile and 0.73 s instead of 0.99 s with the gfx12 WMMA tile (opt-in, `--policy matrix=on`), on a Radeon AI PRO R9700. The decide GPU checks now run on the tile and attention path that `TF_QWEN3_MATRIX` and `TF_QWEN3_ATTENTION` choose (#2262, part of #2245). Thanks to @laudney.

- Gemma 4 and Qwen 3.5 on CUDA now load with direct reads by default, 28-31% faster cold on a GB10 with the same weights and replies. A load uses about 0.6 GB more host memory; `TF_LOAD_DIRECT=0` keeps the old read-ahead (#2282). Thanks to @jschmied.

## 1.2.3

- llama on Metal: Nanbeige's own `Nanbeige/Nanbeige4.3-33B-INT4` release (compressed-tensors int4 in groups of 32, 21.0 GiB) is served as published, read in place; any other quantization of the family is refused by name. Against a float64 reference over 1,500 teacher-forced positions on an M5 Ultra, mean KL 0.0044 and 97.1% top-1. Prompts need Metal 4 tensor units, so M1 to M4 Macs are refused at load (#1782, part of #1414). Thanks to @BobClawblaw.
- Nemotron on CUDA: `TF_KV_PAGES=0` and `TF_KV_PAGES=all` are reported as overrides at startup and in `capabilities`, for Nemotron-H and Nemotron Omni, instead of "registered overrides: none"; how the value is read is unchanged (#2061). Thanks to @garvrao80.
- Clusters: the fabric layer gains a pipeline stage link, a TCP ring between ranks on Linux and macOS that carries each round's plan and hidden rows, with a shared key proved both ways before any frame. Nothing serves through it yet (#2012, step 1 of #2005). Thanks to @jschmied.
- Developers: `docs/pr/SKILL.md` is a pre-flight for preparing a pull request, linked from `AGENTS.md` and the README (#1595). Thanks to @jayleaton.
- Developers: `tools/zig/lean_check.py` reads sources as UTF-8 on every platform, so Windows counts the same as Linux and macOS (#2097, fixes #2096). Thanks to @BobClawblaw.
- Flash Next at `--tp 2` on CUDA: each rank computes its own output columns of the dense projections instead of both repeating the whole projection, with the same replies as one GPU. On two GB10s with NVIDIA's NVFP4 release, plain decode is 21-23% faster, drafted decode 9-11% faster at one stream and 76-77% at two, and prompts about 6%. Model memory goes from 45.04 to 42.42 GiB a rank, and a stream's KV at 65,536 tokens from 2.18 to 1.30 GiB (#1784, refs #1754). Thanks to @laudney.
- Flash Next on CUDA, beside another open stream: a greedy chain stops at 0.6 per draft, and a round with more than four streams drafting drafts greedy chains 6 deep. That fixes #1786's loss at eight greedy streams: on a GB10, MLX 4-bit chat goes from 288.8 to 303.8 tok/s and code from 336.9 to 358.5, FP4 stays level and every reply keeps its bits. `TF_FLASHNEXT_GREEDY_WIDE` sets the width and `TF_FLASHNEXT_SHARED_DRAFTS=0` keeps the alone rule (#2160, part of #1762). Thanks to @Arminova.
- With `--ssd-experts`, the expert pool counts uses, so an expert used once leaves before one used again. On an M3 Ultra, Flash Next reads about 11% less from disk at 17 and 35 GiB pools, and a mixed workload took 8% less time at 35 GiB, with the same replies (#2209).

- Flash Next on a Mac without tensor units, with `--parallel` above one: a lone reply runs as fast as at `--parallel 1`. On an M3 Ultra, sampled replies are 12-19% faster and greedy ones about 4%, with the same tokens, and a second request joining a reply leaves it unchanged (#2199).

- Flash Next on Metal reports a filling prompt's progress: the dashboard shows what's left, and `TENSORFOLD_PREFILL_ORDER=srpt` works from a server's first long prompt (#2194).

- CI: `zig` and `zig-windows` keep main's build cache instead of rebuilding from nothing, every check still reruns, and the quick checks run first.

- HIP: the `tf_sum_partials` records follow ROCm 10.1's hipcc, taking 8 limit problems off the contract (#2233). Thanks to @AbrahamCete.

- CUDA docs match the code: README, RUNBOOK and the recipes now say which families refuse an A100 at startup, that no NVFP4 or FP8 model has run on sm_80 to sm_89, and that the largest recorded run is three GB10s (#2227).

- Kimi K3 and K3.1 on Metal through the native server: chat rendering, reasoning and tool calls, with K3.1 capped at 2,047 tokens until its sparse index is qualified. Tested on a synthetic graph; no real weights have run here, and the full 1.45 TB checkpoint doesn't fit one Mac through this path (#2221, part of #2192).

- HIP: a lane round of more than four rows reuses cached weights instead of reading them from DRAM again for each row block, and makes a chunk's code pairs once; gfx1030's spilling tiles keep their layout. On a gfx1151 the 27B at 16 streams goes from about 51 to 75 tok/s on code. The records are @AbrahamCete's own, as we have no AMD GPU (#1694). Thanks to @AbrahamCete.

- CUDA with KV pages: `--prompt-cache-gib N` now keeps N GiB before the pool sets aside windows past the engine's own, so a named cache is no longer cut to almost nothing at some room sizes. A command that already names N splits memory differently after an upgrade; unset, the order is unchanged. The startup line counts the windows the pages hold (#2220). Thanks to @Bizuayeu, and to @MiaAI-Lab for finding it.

- llama `--drafter`: a probe stays armed until a round verifies its drafts, so a request that once stood the drafter aside gets drafting back; replies don't change (#2169, closes #2168). Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA: `TF_GLM_CHUNK_SOLO=4096` now serves beside `--drafter` (DFlash2), 80 MiB more on each rank; a cold 64K prompt's first token comes about 7% sooner at TP=2 with the same tokens (#2219). Thanks to @Bizuayeu and @MiaAI-Lab.

- Every retryable 503 on the OpenAI-shaped inference routes names its wait in a fixed `code` (`server_restarting`, `engine_loading`, `engine_reload_failed`, `engine_busy`, `engine_unavailable`, `memory_pressure`); a parked model's reload was reported as `server_restarting` with the drain's message and now answers `engine_loading` or `engine_reload_failed` with the model's own words, while capacity refusals gain the code and keep their status and absent `Retry-After` — an embeddings request that finds the engine busy now names `engine_busy` and says busy instead of unavailable. The drain's body bytes, every status code and every other message are unchanged, and the Messages routes' Anthropic envelope has no code field (#2135). Thanks to @devopsfortunato.

- GLM on CUDA: `TF_GLM_COPIES=1` adds opt-in context copies, verified and priced with the same row costs as drafts. Off by default; tokens are unchanged (#2146).

- Living Weights: a lesson's extra wordings are seeded from the lesson, so the same lesson samples the same wordings on each run (#1587).

- `cached_tokens` and `prompt_tokens_cached_total` can no longer exceed the prompt, whatever a backend reports (#1899).

- GLM on CUDA at TP=2 with `TF_KV_PAGES=on` and `TF_GLM_KV_HOST=1`: a prompt chunk's MTP pass reads the pooled keys at the device stride, so a long first prompt no longer faults (#2173, fixes #2119). Thanks to @Bizuayeu.
- Living Weights: a refused lesson round names the sub-check that failed (#1587).

- Kimi K3.1 Pro's config is recognised: `dsa_config` is checked and refused where unsupported, not silently read as K3, and the family caps it at 2,047 tokens until a sparse index is qualified. Not served yet (#2192).

- DeepSeek-V4.1 logs its resolved serving settings at start-up, so two runs can be compared setting by setting (#1395).

- HIP: the OCR families share one host protocol, with the same replies (#2040). Thanks to @laudney.
- `THIRD_PARTY_NOTICES.md` names the model release and library code that five sets of files follow, with the LFM Open License text (#2197).

- Persisted prompt states include the resolved profile values that can affect a family's arithmetic or experimental/debug path. Changing one moves the disk namespace, so the first long prompt under that setting prefills again; an unset boolean and an explicit 0 share the same key. Native CUDA and the four Metal persistence owners use the same scoped helper. Qwen and Flash Next on CUDA have such rows even with nothing set, so their disk states from before this version aren't reused: the first long prompt after upgrading prefills again (#2131).

- Lane host: the paged KV pool's promises now count in the host's one ledger, with no change in behaviour (#2127). Thanks to @jschmied.

- Qwen3.5 on HIP: the prompt conv writes q, k and v to their own rows, which drops 144 of the 27B's 160 column copies, with the same results (#2117). Thanks to @AbrahamCete.

- README: the GLM-5.3-Flash Jammed XSFP4 row, and shorter FP4 rows that keep their links (#2114). Thanks to @Bizuayeu.

- Tests: the Qwen27 lanes' facts read a dense model's config, so `test-native` no longer crashes (#2122). Thanks to @BobClawblaw.

- `tools/bench_fill.py` measures a long prompt filling beside a running reply, in both arrival orders, against each run alone, with every reply checked against its run alone (#2154).
- DeepSeek-V4 and V4.1 tool calls stream their arguments as they are written, from the first parameter's end, like GLM and XML calls; a call whose first parameter is the long one still arrives when that parameter closes. With `stream: false`, a reply cut by `length` inside a DSML call now returns that call instead of text (#1975).

- The XPU unknown-model error names Gemma 4 E4B when the build includes its DPAS engine (#2189).

- The Qwen3.5-2B recipe says which of the family's listed formats load at its geometry: only `mlx-q4g64` (#2139).
- Decision routes now include `context_length_exceeded` on context-limit errors for text-only prompts, preserving their status and text; a prompt with pictures still gets a plain request error from the engine check (#2183).
- `capabilities --json`: the docs now say what `env` covers, a selected documented subset, and that `profiles.registered_switches` covers the profile registry (#2139).
- Model discovery reads one engine-info snapshot under the idle-unload lock, avoiding reload races (#2186).

- HIP Qwen format discovery names each admitted MLX bit width and group size, such as `mlx-q4g64` (#2188).
- The native `--reasoning-effort` choices include `minimal` and `max`, using the shared request vocabulary. Existing template coercion and `--no-thinking` behavior stay unchanged (#2139).

- Nemotron-H on Metal, when both the checkpoint context and `--context` are absent, now reports its existing 262,193-token prompt-plus-reply limit in `/v1/models`. Requests, default reply limits and the backend refusal remain unchanged.
- Model discovery keeps `reasoning.default_effort` for templates that consume `reasoning_effort` as free text, even when they name no quoted effort levels. It omits the default when the template does not mention that input. Rendering and request behavior are unchanged.

- `--profile stable`'s registry covers GLM's host KV tier: `TF_GLM_KV_HOST` and `TF_GLM_KV_HOST_SHARED` are now rows in the table, with [#1795](https://github.com/ashhart/TensorFold/pull/1795)'s identical tokens at TP=2, and their readers resolve through the registry. A switch looked up by name now goes through `core.profile.lookup`, which serves registered names from the table and every other name from the environment as before. Stable supplies no value, so nothing is enabled or changed by default (#1660).

- LFM3-1.7B runs on Intel GPUs through XPU, Iris Xe first (#1696). Thanks to @jschmied.
- Disk prompt-state startup preserves valid files when allocation fails, and reports the failure instead of treating them as damaged (#2134).

- Fish Audio Drama 3 (`fish_omni`) on Metal lists its native NVFP4 expert weights beside FP8 in `capabilities` (#2139).

- HIP Qwen3.5 and Qwen3.5-MoE no longer list BF16 in `capabilities`, since those servers refuse a BF16 checkpoint for chat (it can only score decisions) (#2139).

- MiniMax-M3 on Metal refuses logprobs with an external drafter before prefill; plain decoding keeps logprobs (#2139).
- CUDA GLM-5.3-Flash capabilities include the EXL3 format its loader already serves (#2139).

- Model discovery omits reasoning for engines that disable it, including HIP OCR and scoring models, even when their template has thinking markers (#2139).

- Qwen3.5 decode on HIP reads the BF16 router rows the model already holds, with the same tokens (#2007). Thanks to @AbrahamCete.

- Qwen3.5 prompts on HIP run the residual add and post-mixer norm in one launch, with the same bytes (#2099). Thanks to @AbrahamCete.

- GLM-5.3-Flash on CUDA reads block 32's scales only for a `csf0_v1` checkpoint, and every rank refuses a scale offset past 0x7E with a named error (#2091). Thanks to @Bizuayeu.
- GLM on CUDA with `TF_GLM_PREFILL_REDUCE=ring` warms up only each rank's ring neighbours at startup; the default split and gather warm-up are unchanged (#1971).

- Qwen3.5-MoE's prompt sorts its experts' rows in one threadgroup, a thread an expert, with the same order as the serial sort (#1799). Thanks to @BobClawblaw.
- A batched `/v1/embeddings` request no longer hangs on a backend that prefills many prompts at once, and the lane core can score decision prompts in 1,024-row pieces (#2047). Thanks to @laudney.
- The native tokenizer reads a Qwen2 checkpoint's slow-tokenizer files when it ships no `tokenizer.json`, converting them to the JSON it would ship; structured output still needs that file (#2225). Thanks to @shuuul.

- XPU's dense 27B takes its kernel sizes from one shared `shape.h`, with 8-head prompt attention, and its SPIR-V images stay byte-identical (#1425, thanks @tolewis).

- PNG pictures with a `tRNS` key past 255, or a 16-bit key, now decode with Pillow's transparency: grayscale and RGB keys compare their low byte with the decoded sample. Pictures without such a key decode as before, and 1-bit grayscale keeps its whole-key rule (#2100).

- GLM on CUDA at TP>1: the DFlash2 drafter reads complete prompt taps on every rank (it read stale residual rows under the split prompt reduce), so acceptance is back to the gathered level with every reply unchanged (#1623, thanks @BadAd84).

- dots.mocr on HIP: the publisher's BF16 `dots-studio/dots.mocr` OCR checkpoint is served natively, with its own template, tokenizer, image processor and EOS ids, token-exact against its model card (#1938, part of #1927, thanks @laudney).
- CUDA on the RTX PRO 4500 (sm_120): the dense 27B's MLP uses a 128-row tile, byte-equal to the 64-row one, with `TF_CUDA_TEST_MLP128` (0 or 1) to pin either for testing (#1730, thanks @Maxrio9).

- CUDA on the RTX PRO 4500 (sm_120): attention takes the MT2 FP8 path from 8,192 cached tokens, token-equal to the default path (#1731, thanks @Maxrio9).

- Flash Next on HIP advises random access over the n-gram table's mapped tensors, so a gather's scattered single-row reads fault only their own pages instead of whole readahead windows: the first request after start decodes at 35.8 tok/s instead of 24.4, and a cold 7K-token prompt starts in 28.9 s instead of 48.4 s on a Strix Halo (gfx1151), with every reply token-equal (#1615, fixes #1602, thanks @gilby).

- `TF_KV_SHARE=n` keeps a paged CUDA family's prompts as its core pool's pages (Gemma 4, Kolibri-1), with replies equal to a fresh prefill; it's opt-in, and costs about 3.5% decode after a short cold prompt on Kolibri-1 (#1755, part of #1657). Thanks to @jschmied.
- Qwen3.5's attention-layer pattern (`layer_types`, `full_attention_interval`) is read by one shared reader on Metal, CUDA, HIP and XPU, so a config gets the same pattern or the same refusal everywhere; a `layer_types` list that contradicts the interval is refused naming both keys, and XPU checks a present `config.json` at load (#2086, fixes #1863).
- Flash Next FP4 on CUDA: drafted rounds send the first token earlier, keep the n-gram table resident, draft deeper on greedy requests and replay rounds through CUDA graphs. One-stream decode on a GB10 is up to 11.5% faster (chat +8.7%, code +6.3% at temperature 0), and every reply is token-equal to main (#1786, thanks @Arminova).

- Docs: the GLM CUDA recipe gives `TF_GLM_OVERLAP_PIECES=8` beside `TF_GLM_CHUNK_SOLO=4096` at TP=3 with `TF_GLM_ROCE_MULTI` (#2067). Since #2116 that's the default there, so the variable only pins it. Thanks to @Bizuayeu.

- Docs: the Flash Next recipe says native Metal takes `--ple-on-ssd`, which reads per-layer embedding rows from the SSD in batches (#2068). Thanks to @swbiggart.

- The cluster planner gives a dense model's rounds zero expert cost instead of dividing zero by zero, so its decode and combined round times are finite (#2070). Thanks to @swbiggart.

- Qwen 3.5 on CUDA: a kept path longer than the 48-row pending buffer is kept at once instead of overrunning it, which fixes the occasional INVALID_VALUE on deferred keeps (#1982). Thanks to @jrb-ai.

- GLM-5.3-Flash on CUDA reads csf0_v1 checkpoints, whose NVFP4 routed experts carry their scales at block 32 as a base plus a 4-bit offset, saving about 13 GiB across a TP=2 pair with the same tokens; block-16 checkpoints are unchanged (#2041). Thanks to @Bizuayeu.

- In one-call tool mode, a stream sends prose held after a hidden call envelope at the finish, so the streamed content equals the whole reply; other streams are unchanged (#2049). Thanks to @devopsfortunato.

- GLM tool calls stream their arguments as the model writes them, as Qwen-style XML calls already do, and the joined pieces equal the whole reply's arguments (#2050). Thanks to @devopsfortunato.
- HIP: Qwen 3.5 loads BF16 checkpoints with their Hugging Face tensor names and runs the BF16 projections through rocBLAS, the base for Clef-Flash. MLX checkpoints are unchanged (#2046). Thanks to @laudney.

- Kolibri-1 on CUDA keeps its full-attention layers' caches in pages of the core KV pool, as Gemma 4 does, with identical tokens when the prompt store is off (#1620, part of #1657). Thanks to @jschmied.

- Qwen 3.5 on CUDA: the mixers' and the dense MLP's scratch rows share one region, freeing 0.46 GiB on the 27B with the same tokens and speed (#1476). Thanks to @diwakergupta.

- The kernel contract checks Qwen3.8-27B's attention_io pack, append and keep at the other two head shapes the family admits, GQA16 (32 query heads over 2) and the 9B's 16 over 4 (#2063). Thanks to @cshintov.

- `kernel-contract` frees each kernel's device buffers once its gates are done, so the full suite fits on a 16 GiB card instead of running out of memory in the MoE backward suite (#2042). Thanks to @BlivionIaG.

- Six remaining fp32-to-bf16 conversions use core's shared rounding: every non-NaN input gives the same bits, and a NaN now stays a NaN where it didn't before (#2052).

- cortheon keeps a source, link, page or query that differs only in spelling (a capital scheme, a query- or fragment-only link, a Windows path, a scheme-relative result), and resolves `.` and `..` without dropping empty path segments, so `/docs/` keeps its slash (#2036). Thanks to @ppardus.

- The Recall tests set their own disk floor, so the full host suite passes on a machine with less than 4 GiB free. The 4 GiB floor itself is unchanged and has its own test (#2051).

- Developers: passing test binaries no longer print, so `zig build test` shows `failed command:` only for a real failure (#2153).

- Community benchmark receipts (v2) can record 1 to 8 loaded ranks and each node's hardware, in separate single-node and multi-node categories. Both the bundled client and one attached to a running server read the running group. v1 is unchanged, and v2 uploads stay off for now (#974).

- Six host-test steps that had gone red on main pass again: their fixtures follow the code they test, and each fix was checked by planting the original break (#2024). Thanks to @jishnuvenugopal.

- Dory on CUDA takes its RoPE tables from core's exact helper, matching transformers' fp32 values (they moved by up to 5 ulp). Replies can change where a token was a near-tie; decode speed is unchanged within 0.3% on a GB10. There's no switch back: the new tables are the reference's (#2035, part of #1852).
- Clusters: the fabric layer can link nodes over ConnectX (RoCE v2), the first step of #1594 (#1957). Thanks to @ThinkOffApp.

- `cluster check`, `cluster status` and `serve`'s preflight now exit 1 when a configured model cannot be planned (#2069). Thanks to @swbiggart.

- DeepSeek-V4.1 on CUDA reads `--prompt-cache-gib` as the kept states' resident limit on every rank (0: none resident in RAM; with `TF_DSV41_SESSION_DISK` an evicted chat is parked on disk): with TP > 1 rank 0 sends its limit to the other ranks at startup. A set `TF_DSV41_SESSION_RESIDENT_GIB` wins on rank 0; set on another rank, it must equal rank 0's limit or every rank refuses to start (#1625).

- On RDNA4 (gfx12), Qwen3-8B's BF16 projections can run on a new WMMA tile, opt-in with `--policy matrix=on`: Qwen3-Embedding-8B embeds 100 short inputs in 0.99 s instead of 2.47 s and Qwen3-Reranker-8B ranks 16 documents in 1.39 s instead of 3.22 s on a Radeon AI PRO R9700. The tile's fp32 sums are less precise than the dot2 chain's (8 to 41 times further from float64 per projection), so the default `matrix=auto` keeps the dot2 tile and its bits; the BF16 projections WMMA writes are as close, and both models pass their oracles on it. Other chips are unchanged, and gfx1200 is unmeasured (part of #1977). Thanks to @laudney.

- `/v1/rerank` sends a request's documents to the engine as one decision, and Qwen3-Reranker-8B on HIP packs them into as few prompt passes as fit instead of one pass a document, with the same responses byte for byte: 16 documents of about 260 tokens take 2.69 s instead of 3.22 s on the dot2 tile and 1.00 s instead of 1.39 s with the gfx12 WMMA tile of #2034 (opt-in, `--policy matrix=on`), on a Radeon AI PRO R9700. The lane host carries `Engine.decide` for a backend that gives it; no other family changes (part of #1977). Thanks to @laudney.

- The native HIP engine serves `Qwen/Qwen3-Embedding-8B` as Qwen publishes it (BF16) through `/v1/embeddings` on a Radeon AI PRO R9700 (gfx1201): BF16 dense weights stay BF16 on a new dot2 GEMM tile, inputs of up to 32,768 tokens batch to the same vectors as alone, and `dimensions` takes any MRL width from 32 to 4,096. Every family's `/v1/embeddings` now refuses a whitespace-only text as SGLang does, and names an input longer than the context with its token count (`context_length_exceeded`) before the batch limit; see [the API notes](docs/api.md#embeddings) (#1978, part of #1977). Thanks to @laudney.

- Eight remaining host BF16 roundings in test oracles (GLM's Metal checks and CUDA FP8 KV reference, Nemotron's training scan, LFM2's DSpark taps, Flash Next's HIP kernel tests) and the XPU FP64 GDN reference use core's shared conversion, so a negative NaN gives a NaN instead of overflowing in Debug builds; every other non-NaN input gives the same bits. No kernel or served path changes (part of #1863).

- Qwen3.8-27B on Metal gains a host GGUF family adapter for metadata, tensor names and exact affine preparation, with the observed qwen35 schema and effective norm gains pinned in host tests; GGUF serving remains unavailable (#1920).

- `POST /v1/rerank` serves `Qwen/Qwen3-Reranker-8B` on HIP in the rerank shape agreed in #1895 (`results` with `index`, `relevance_score` and `document`, `top_n`, `return_documents`, `usage.total_tokens`), taking SGLang's request fields too: each document's prompt is the model card's template token for token, a prompt past `max_length` (default 8192) losing the end of its content as the card's tokenizer cuts it, and its score is sigmoid(yes - no) of the last position's label logits, read from `lm_head` rows in f64. Only an engine that declares a reranker answers; every other server answers the route with HTTP 400, and a reranker server refuses the other model routes by name. The lane host's score queue now stops at a drain's deadline: the score already running finishes and the queued ones fail without running, which also reaches `/v1/decisions` on Flash Next on CUDA (#1981, part of #1977). Thanks to @laudney.

- The Qwen3.8-27B Metal engine serves Qwen3.5-MoE checkpoints (`qwen3_5_moe`): Ornith-1.5-122B on one M5 Ultra from the publisher's own 4-bit MLX weights, with routed and shared experts, 32 query heads over 2 KV heads, its eight-tap DFlash2 drafter, images, the prompt cache and several streams; the dense 27B is unchanged (#1125). Thanks to @BobClawblaw.

- HIP on the gfx1151 iGPU routes a many-expert prompt through a 64-row tile, with up to 12 expert pairs an item and prompt chunks capped at 1,024 rows; other GPUs are unchanged (#1658). Thanks to @gilby.

- PDF documents as input with `--vision --vision-pdf` (#1820). Thanks to @joernchen.

- CUDA loaders gain opt-in checked read-ahead with `TF_LOAD_PREFETCH` on Nemotron, Bolt, MiniMax M3, Kolibri-1, Spark 2.5 and DeepSeek-V4.1 (unset is 0). GLM keeps its legacy default of 16 readers. Upload and existing release order stay unchanged; disabled adapters start no reader, and failed reads name their source (#2003). This extends @jschmied's #1928 mechanism; Gemma 4 and Qwen 3.5 keep its default of 16.

- Living Weights: `tensorfold slide audit` measures each learned fact's pocket neurons against its questions, subject contexts, other facts and 256 fixed general prompts. The explicit graph audit adds firing rates and strongest off-subject prompts without changing weights, lessons or checks (#1968).

- Qwen4 on CUDA drops its checkpoint from the page cache after loading, and tensor-parallel loaders drop theirs only once every rank has finished loading, so ranks on one host no longer evict pages another is still reading (#1868).

## 1.2.2

- CUDA lanes: Gemma 4, MiniMax M3, Kolibri-1, Spark 2.5 and Dory can verify root and context copies as Nemotron does, opt-in: set `TF_GEMMA4_COPIES`, `TF_MINIMAX_COPIES`, `TF_KOLIBRI_COPIES`, `TF_SPARK_COPIES` or `TF_DORY_COPIES` to 1. Replies equal `"draft": false`, and unset is the old policy (#2022, part of #1910).

- The dense Qwen3.5 Metal loader takes its shape from the checkpoint's config rather than the 27B's fixed geometry, checked against the 27B, 9B and 2B with identical tokens (#1817).

- Living Weights on Gemma 4, step 1: the prepared-attention backward on the host, checked against an independent reference; nothing served changes (#2032, part of #1803).

- Docs: the GLM CUDA recipe says what `TF_GLM_CHUNK_SOLO` gains at TP=3 with `TF_GLM_ROCE_MULTI` (a little under half of its gain without it) (#1996). Thanks to @Bizuayeu.

- Living Weights on Qwen4 dense, step 1: the QSA backward pass on the host, checked against a binary64 reference; nothing served changes (#2021, part of #1804).

- CUDA kernels share their duplicated device primitives; the machine code is identical on sm_80, 86, 89, 120 and 121 (#2018, closes #1409).

- Metal: Qwen3.8-27B's keep gathers and scatters the binding's KV heads a row, so a keep stages what the layout holds (#2013). Thanks to @cshintov.

- `TF_LOAD_PREFETCH`: Gemma 4 and Qwen 3.5 on CUDA read each layer ahead while the current one uploads, so the 27B loads about a third faster on a GB10. Replies are unchanged, and `TF_LOAD_PREFETCH=0` is the old path (#1928). Thanks to @jschmied.

- Flash Next on CUDA loads its experts about 12% faster with the direct load: the next chunk is read while the current one packs, and the store switches shards without reopening them. Replies are unchanged (#1960). Thanks to @jschmied.

- Gemma 4 on CUDA keeps its global layers' caches in pages of the core KV pool, every stream on pages, so with `TF_KV_SHARE` its prompts can be kept and resumed as pool pages; unset, tokens and speed are unchanged (#1619, part of #1657). Thanks to @jschmied.

- TensorFold Starlight moves to its own repository, [ashhart/tf-starlight](https://github.com/ashhart/tf-starlight), with its history: it pins the TensorFold release it is tested with and checks the engine contract against that release in CI (#1972, fixes #1970).

- DeepSeek-V4.1 on Metal, part one: its kernels, the decoder over every layer, Engram, prompt chunks and DSpark drafts, each checked against float64 references (#1710-#1719). Serving it on Metal follows with #1720-#1722. Thanks to @gilby.

- Docs: the cache benchmark receipts say which tool-call content they count (#1999). Thanks to @garvrao80.

- `zig build test-info-config` runs info's issue-934 test again: it was built from the CUDA CLI root, which never reached it (#2006). Thanks to @jishnuvenugopal.

- The Nemotron XPU loader and the XPU safetensors reader read shard headers through core, so a malformed or oversized header is refused before anything is read (#1919). Thanks to @jschmied.

- Windows: a cost-cache read that lands mid-replace is counted as a miss (safe: the window is priced again), so its concurrency test no longer flakes (#2001).

- GLM on CUDA with TF_GLM_KV_SHARE no longer reports a balanced idle KV pool as (UNEVEN) at close; nothing else changes (#1993). Thanks to @Bizuayeu.

- lfm3, Spark 2.5 and the GLM vision tower take their RoPE frequency tables from core's exact helper; no value changes (#1995, part of #1852).

- GLM refuses a checkpoint whose `tensorfold_activation_dtype` asks for anything but bfloat16, naming the key, instead of silently serving bf16 activations; docs/api.md says which engines serve `/v1/decisions` (#1987, for #840).

- GLM on CUDA at TP=3 can pack the fused KDA input to an even width with `TF_GLM_KDA_PAD=1`, carried in the fingerprint every rank agrees on; unset, the engine is unchanged (#1545). Thanks to @BadAd84.

- Seven host BF16 conversions on load and inference paths (the XPU loader, the CUDA vision towers, Gemma 4's assistant weights, Step5's vision, DeepSeek's DSpark and Flash Next's PLE scale) round through core's shared conversion, so a negative NaN no longer overflows in Debug builds; every finite value gives the same bits (#1954, part of #1863). Thanks to @jschmied.

- Qwen 3.5 on CUDA rounds its host-side weight copies (norm weights, EXL3 norms and vectors, drafter scales and biases) with core's bf16 rounding, so a NaN weight stays NaN instead of becoming a finite value at load; every other value is bit-identical (#1986, part of #1863).

- Flash Next on HIP routes from the checkpoint's stored BF16 router rows, widened in the router kernel with the FP32 lane order kept, with the same tokens, for about 2.5 MiB more memory a layer (the BF16 rows are held beside the FP32 ones) (#1614). Thanks to @gilby.

- The Metal vision towers' shard reader and the cluster planner's checkpoint reader check a safetensors header's length with core's `headerSize` before reading it, so a malformed or oversized header is refused before any large allocation (#1983, part of #1872).

- `serve --prompt-cache-disk DIR` is a shorter spelling of `--learn-conversations --learn-dir DIR`, with the same limits, spill and start-up line; giving it together with either legacy flag is refused (#1908). Thanks to @garvrao80.

- HIP gate-5 launch records are re-derived with ROCm 10.1's hipcc, now the one reference toolchain; record values only, no kernel or serving change (#1979). Thanks to @laudney.

- GLM on CUDA runs a prompt chunk's MTP pass on its last row past the caches, so cold prompts of 32K to 167K tokens finish 5% to 14% sooner on three GB10s at TP=3, with identical replies (#1577). Thanks to @gilby.

- Flash Next on CUDA runs the MTP head's experts on a call's last row only, the one row that reaches the draft; the head's cache is still written for every row, and replies are unchanged (#1925). Thanks to @jschmied.

- Nemotron on CUDA drafts copies of earlier text in its lanes: a verified copy is tried first inside the existing verify windows with the same acceptance rule, so replies are unchanged and drafts off is main exactly (#1974, part of #1910).

- The XPU build makes one core module per device tree and passes it through the runtime, family and module builders, while the Nemotron XPU device binaries keep their own optimize level (#1918). Thanks to @jschmied.

- On HIP, decode's softmax stats and partial sums load sixteen values ahead and fold them in the same order, with the same bits (#1961). Thanks to @AbrahamCete.

- GLM's CUDA `TF_KV_PAGES` is read through the profile registry, and startup reports the selection it resolved; the value and where it is read are unchanged (#1959, part of #1660). Thanks to @garvrao80.

- GLM on CUDA can keep the KV pages' latent rows in pinned host memory with `TF_GLM_KV_HOST`, for a 1M-token window on two 96 GB cards; unset, the engine is as before, with identical tokens at TP=2 on two GB10s (#1795, part of #1794). Thanks to @russellmm.

- On HIP, the planned decode score takes four keys a warp on long spans and two on short ones, with the same lane order and folds, so decode runs 7.5-18.9% faster on Qwen3.6-35B-A3B and Qwen3.8-27B at 32K and 64K with identical tokens on a gfx1151 (#1932). Thanks to @AbrahamCete.

- Ling's grouped expert routing runs on Metal, checked against a float64 reference: sigmoid scores plus the routing bias, groups picked by their top scores, empty picks handled and both infinities in a group refused (#1836, part of #1247). Thanks to @ThinkOffApp.

- HIP loads a shared expert wider than the routed experts beside the stack instead of refusing it, and keeps the fused stack when the widths match, with the same tokens (#1612). Thanks to @gilby.

- Flash Next on CUDA: prompt passes do less work with the same bits (BF16 projections of 1,024 rows or more on a 128 x 128 tile, the hyper-connection writeback and normalize in one launch, wide route logits read once, the QSA select and the fused DeltaNet gated norm reworked, the prompt scratch sized by use), so cold prompts run about 4-5% faster on a GB10 with identical tokens (#1764, part of #1762). Thanks to @Arminova.

- The proposal and pull-request templates ask for proof and an opt-in for any change to default-path output tokens, planted controls for new kernels, and the `--version` output rather than a release number (#1596). Thanks to @jayleaton.

- On a CUDA card too small for an EXL3 checkpoint's embedding beside its window, the Qwen3.5 engine maps the embedding rows from host memory instead of refusing to start; wherever they fit on the card, they stay there as before (#1678). Thanks to @diwakergupta.

- An Intel XPU server built without DPAS (`-Dxpu-dpas=false`, Gen12LP) serves Nemotron-H and leaves out the Qwen3.8-27B runner and Gemma 4 E4B, refusing them by name, and Gen12LP's Nemotron prompt projection takes 8 x 4 tiles (#1692). Thanks to @jschmied.

- MOSS-Image computes its sampling schedule natively from `scheduler_config.json`, bit for bit what its `MOSSImageScheduler` sets: the shifted float32 grid snapped to the training levels, repeats dropped, sigmas ending at 0 (#1670, part of #1529). Thanks to @BobClawblaw.

- The Qwen3.8-27B recipe gains measurements on a 48 GB M5 Pro Mac mini with 1.2.1: 89.1 tok/s sampled code with DFlash2, against 86.5 on 1.1.0 (#1947). Thanks to @pauldodd123.

- Cache benchmark runs qualify only when a complete stream showed real text or reasoning: a usage-only reply no longer passes as "equal output" (#1967). Thanks to @garvrao80.

- On HIP, an integrated GPU counts the card's own memory only when sysfs confirms the firmware carve-out; every other case, GTT included, keeps the system's count, and the start-up line says which it used (#1963). Thanks to @llstrk.

- The prompt cache keeps exact image identities beside its words (position, rows, grid and a content hash over the image bytes, never a path), so a cached state is never resumed for a different, moved or re-gridded image; image prompts' states are no longer saved to disk or learned. Text-only prompts are unchanged (#1962, part of #1927). Thanks to @laudney.

- Cortheon reads a GitHub file as raw text from `GitHub.com` and `www.github.com` too, keeps search results and seen links whose scheme is written in capitals, and reads a link whose tag breaks after a carriage return (#1949). Thanks to @ppardus.

- Cortheon finds every closing tag around a harness's context blocks in one pass, so a message with many unclosed tags no longer takes time quadratic in its length; the result is unchanged, and the fuzz harness checks it against the old scan (#1898). Thanks to @jishnuvenugopal.

- A request-log test sets its file's mode after creating it, so it passes under any umask (#1900). Thanks to @jishnuvenugopal.

- `zig build -Dgpu=<gpu>` builds one stripped server for one GPU with every model family: about 69% smaller on CUDA (`sm_80`, `sm_86`, `sm_89`, `sm_120`, `sm_121` or `spark`) and 58% on HIP (a `gfx` name), and a CUDA one refuses a GPU of another SM at startup, naming both (#1936, fixes #1934). Thanks to @laudney.

- A lane stream that finishes on its first token is released when its reply ends, in every family (it leaked until the server stopped), and the lane host gains a byte ledger that families can opt into, so a request reserves its prompt and reply and waits when it doesn't fit; no family uses it yet (#1945, part of #1943). Thanks to @laudney.

- On Ryzen AI Max (RDNA 3.5) GPUs, one- and two-row decode launches use narrower stream tiles, so Qwen3.6-35B-A3B chat decodes about 18% faster with drafts on, and Qwen3.8-27B about 5% faster, with the same tokens (#1855). Thanks to @AbrahamCete.

- Flash Next on RDNA 3.5 iGPUs (gfx1150 to gfx1153) fills prompts in 4,096-row chunks by default on one GPU, falling back to 1,024 when the larger chunk would admit fewer streams. Tokens are unchanged. The larger chunk's scratch holds about 4.6 GiB more device memory; `--policy prefill_step=1024` gives it back (#1651, fixes #1649). Thanks to @gilby.

- CUDA's Qwen DFlash2 drafters must declare sliding attention on every layer (`use_sliding_window` and one `sliding_attention` per layer), which the kernels run, so a drafter declaring a full-attention layer is refused before loading instead of running through the sliding ring (#1946, part of #1863). Thanks to @garvrao80.

- Flash Next on HIP gathers n-gram drafts in parallel and releases the checkpoint's weight pages after uploading them, so the page cache falls from 31.5 to 2.8 GiB and the first cold prompt runs in 28.55 s instead of 48.44 s on a gfx1151 (#1611). Thanks to @gilby.

- `serve --profile stable` names today's defaults explicitly, and startup reports the profile and any registered switch set away from it; seven CUDA KV switches (`TF_QWEN_KV_PAGES`, `TF_QWEN_KV_SHARE`, `TF_GLM_KV_SHARE`, `TF_KV_SHARE`, `TF_FLASHNEXT_KV_PAGES` and two `_ALL` checks) are read through one registry, with environment values winning byte for byte; `fast-exact` and `fast` are refused until qualified (#1944, part of #1660). Thanks to @garvrao80.

- Compaction keeps a memory note sent as text parts instead of summarizing the conversation again, and a note or remembered file path that arrived with carriage returns no longer carries them into the next note; Cortheon's checks read a shell command wherever it sits among the call's fields, its search fallback stays within its 120-byte cap, and its text cuts never end in a partial character (#1939). Thanks to @ppardus.

- Qwen3.8-Flash-Next on CUDA serves `nvidia/Qwen3.8-Flash-Next-NVFP4` at `--tp 2` on two GPUs, one rank a host: its BF16 attention, DeltaNet and shared-expert projections, its n-gram table of E4M3 rows with one BF16 scale, and its MTP head's E4M3 experts with 128x128 block scales load as stored. The CUDA server now serves `--tp` (`--rank`, `--master`, `--master-port`); families that open without ranks refuse it by name, and `--idle-unload` is refused with it. The ranks compute and compare a cached digest of every checkpoint byte, so `TENSORFOLD_CHECKPOINT_SHA256` is no longer required (it still overrides the digest). A crash on the first prompt at `--tp 2`, a vtable built on the stack, is fixed. At `--tp 2` each rank owns half the routed experts whole, so replies are one GPU's bytes; on two GB10s drafted replies equal `"draft": false` (6 of 6) and concurrent replies equal their solo runs in 8 of 8 cells (#1771, for #1754). Thanks to @laudney.
- GLM-OCR on HIP: the publisher's BF16 `zai-org/GLM-OCR` served natively, its CogViT image encoder and GLM decoder in Zig and HIP with no Python or libtorch, every reply checked against the model card's Transformers examples (#1940, part of #1927). Thanks to @laudney.
- The dense Qwen Metal loader validates config-derived projection geometry through shared structural checks, retaining the current 9B and 27B qualification policy and the 2B's separate engine (part of #503).

- A model family can declare that its replies never carry a reasoning block, so the whole reply is answer content whatever `enable_thinking` the chat template renders; the OCR models in #1927 are the first to need it (#1933). Thanks to @laudney.

- GLM-5.3-Flash on Macs with `--learn-conversations`: a prompt state restored from disk is charged at its full size (its attention rows as well as its KDA states) before it is chosen, prefetched or recalled, so the prompt cache no longer grows past its budget by about 2.5 GB a restored state at 130,000 tokens (#1818, part of #1572).

- The tokenizer supports NFKC and NFKD normalizers, as Nemotron Parse uses, and a normalized added token decodes as the checkpoint spells it, matching Hugging Face tokenizers. No model we serve decodes differently (#1931, part of #1927). Thanks to @laudney.

- The Flash Next recipe covers native HIP on a Strix Halo iGPU, with speed and quality for three checkpoints (#1747, fixes #1617). Thanks to @gilby.

- HIP gains a shared rocBLAS BF16 projection with FP32 sums, loaded as an optional runtime library. Nothing calls it yet (#1930, part of #1927). Thanks to @laudney.

- The prompt cache can let a family count repeated image or keyed prompts as repeats, under the cache's own key. No family uses it yet (#1929, part of #1927). Thanks to @laudney.

- HIP Qwen3.5-family servers price shared draft rounds at the row bucket they actually run, so Qwen3.6-35B-A3B with MTP at four streams no longer drops into a slower drafting mode, and models load faster. Tokens are unchanged (#1830, fixes #1695). Thanks to @AbrahamCete.

- The Living Weights view reads a shard's header with core's safetensors reader, so a malformed header, length word or offset is refused with an error instead of a panic or a 64 GiB allocation, and its sums and row counts are checked (#1923, part of #1872). Thanks to @jschmied.

- `core/gguf.zig` reads GGUF files with every length and offset checked before use, and repacks GGUF's Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, Q3_K and Q2_K blocks exactly into per-group affine weights. It is the first step toward native GGUF on Apple Silicon (#1926, part of #1920).

- With `TF_NEMOTRON_METAL_KV_PAGES` off, Nemotron on Metal's paged KV checks cost one null check a pass, and debug builds assert that every pass's K/V rows sit inside the lane's pages (#1914, part of #1293). Thanks to @jschmied.

- Flash Next on CUDA reads its experts past the page cache with O_DIRECT, and keeps a load's shards open, so a cold start on a GB10 drops from about 74 s to 48 s with the same replies and the n-gram table still cached. `TF_LOAD_DIRECT=0` keeps the mapped reads (#1901, fixes #1873). Thanks to @jschmied.

- Flash Next on CUDA reads its embedding shard's header with core's safetensors reader, so a malformed header is refused with an error instead of a panic, and a tensor's bytes must match its shape (#1917, part of #1872). Thanks to @jschmied.

- The image session benchmark fails a turn whose stream ends before `[DONE]`, keeps it out of the next turn's history, and exits 1 when any turn failed, instead of reporting a partial reply as a success (#1916, fixes #1915). Thanks to @garvrao80.

- Gemma 4 on Intel GPUs refuses a shard with wrong tensor sizes, overlapping tensors, unknown dtypes or too many dimensions, so a bad file can no longer overrun a device buffer (#1905, part of #1872). Thanks to @jschmied.

- TensorFold Starlight, the enterprise platform, lands in `starlight/`: one governed OpenAI- and Anthropic-compatible endpoint for a fleet of TensorFold engines, with single sign-on (OIDC, SAML and SCIM), per-model access, priorities and budgets, model placement and supervision on Mac, Linux and Windows nodes, an admin console, Prometheus metrics and the TensorFold Connect desktop app (#1922, fixes #1921).

- `TENSORFOLD_PREFILL_ORDER=srpt` lets short replies decode ahead of a long prompt that is still filling, while the prompt keeps at least a tenth of the GPU time and `--decode-share` still applies. Replies are the same tokens. It is off by default (#1876). Thanks to @gilby.

- Qwen3.8-27B with a DFlash drafter on Metal compiles the drafter head's lane pipeline at load, so the first request no longer waits on it, and a head that fails to compile is refused by name at start-up instead of failing that request (#1734). Thanks to @kieranscotney.

- H3 on CUDA finds each tensor by its real header entry, so a look-alike in metadata no longer returns the wrong tensor, spaced JSON headers load, and malformed headers are refused (#1906, part of #1872). Thanks to @jschmied.

- GLM on CUDA refuses a malformed DFlash2 drafter header, or a tensor range past the file, with an error instead of crashing or reading unset memory (#1904, part of #1872). Thanks to @jschmied.

- Drama speech on CUDA reuses a catalog voice's reference prefill across requests, as Metal does: the backbone and tower state after the reference's whole prompt chunks is kept, and a later request in the same voice restores it and prefills only the rest. The cut is a whole chunk, so a cached request makes the chunk cuts an uncached one makes; host tests check this against a fake lane, and it is not yet measured on a GPU. It is opt-in: `TF_DRAMA_REFERENCE_CACHE=N` keeps N voices (1 through 16, each up to 61.4 MiB plus 46 KiB a saved row); the default 0 keeps none, and the default voice is unchanged (#1745). Thanks to @jayleaton.

- `pull` fetches an EXL8 width file's header again when its length word or tensor entries are corrupt, instead of crashing or keeping a bad copy (#1907, part of #1872). Thanks to @jschmied.

- DeepSeek V4.1 packs refuse a shard whose header length runs past its file or past 100 MB before anything is allocated, instead of allocating up to 1 GiB first (#1903, part of #1872). Thanks to @jschmied.

- EAQ containers refuse a shard whose header length runs past its file or past 100 MB before anything is allocated (#1902, part of #1872). Thanks to @jschmied.

- With `TF_NEMOTRON_METAL_KV_PAGES=1`, Nemotron on Metal takes KV pages as a reply grows instead of for its whole context at the start, so a short chat holds 1 page instead of 17. It is off by default (#1837, part of #1293). Thanks to @jschmied.

- Qwen3.5-9B runs on Metal on the 27B's engine, instead of being refused as an unqualified shape (#1826, part of #503). Thanks to @grantoverton.

- The kernel contract computes its affine and GLM float64 references on worker threads, so it finishes sooner, with the same reference bytes (#1776). Thanks to @BlivionIaG.

- Host code: sixteen hand-written fp32-to-bf16 copies now use core's one rounding, identical on every input; a negative NaN no longer panics a Debug build (#1864, fixes #1863). Thanks to @jschmied.

- RoPE: transformers' inverse frequencies are computed in one place (`core.rope_freq`), and Gemma 4 on CUDA uses them, with the same bits (#1853, for #1852). Thanks to @jschmied.

- `tools/bench_image_session.py` plays one chat session that resends the same picture every turn, and records each reply's hash, cached prompt tokens and first-token time, to check that image turns keep and resume their prompt (#1889, for #1828).

- The benchmark clients refuse a malformed `--temperatures` list, or a non-finite entry such as `nan` or `inf`, with a clear error and exit status 2 before any request, instead of a traceback (#1875, fixes #1874). Thanks to @garvrao80.

- LFM3's backends share one copy of the RoPE frequencies and the layer schedule, so every backend reads the same numbers, bit for bit as torch's (#1839). Thanks to @jschmied.

- The CUDA kernel contract's NVFP4 expert-waves control goes red as planted on large GPUs such as the RTX 5090, where its test shape used to fit in one wave (#1832, fixes #1778). Thanks to @rootsbymenda.

- The server's linear-time tests count thread cycles on Windows, so a busy CI runner no longer fails them by chance (#1854). Thanks to @Bizuayeu.

- Nemotron on Intel GPUs refuses a config with an unknown `layers_block_type` name at load, instead of serving that layer as attention (#1865). Thanks to @jschmied.

- GLM-5.3-Flash on CUDA refuses `TF_GLM_CHUNK_SOLO=4096` beside `--drafter` at load with a clear error, instead of holding 1.6 to 1.9 GiB of prompt buffers that no pass uses (#1842). Thanks to @Bizuayeu.

- The Intel GPU host tests build again: `zig build test-slide-xpu-host` no longer stops with a missing kernel image (#1840). Thanks to @jschmied.

- Flash Next on CUDA: `TF_FLASHNEXT_ATTN_LANES=1` (off by default) runs a shared decode round's attention in one launch a kernel, with each row's caches and position in a table uploaded once a round, instead of a launch per stream. Replies are the same tokens; the kernels are bit-equal to the per-stream launches (`tf-cuda-test flashnext-attn-lanes`) (#1739). Thanks to @optimisme.

- GLM, GLM-DSA and Flash Next on Metal drop their checkpoint from the file cache once loaded, keeping the SSD expert and PLE files that serving still reads (#1888, part of #1868).

- On Macs, the q27, Nemotron, LFM2 and Qwen3.5 loaders drop their checkpoint from the file cache once the weights are loaded, so unified memory doesn't hold them twice: on an M5 Ultra a loaded Qwen3.8-27B frees about 14 GiB and Nemotron 3.5 Lightning about 17 GiB, with the same replies (#1885, part of #1868).

- Gemma 4 on CUDA: `TF_KV_SHARE=n` keeps prompts as the KV pool's pages in the shared prompt store, with sliding-window tails kept per stream and the MTP assistant's pages bound to its cache; resumed, concurrent and drafted replies equal their plain runs. Unset, nothing changes (#1883, part of #1657).

- On M5 Macs, opt-in: `TF_ATTENTION_PV_FP32=1` keeps attention's P x V at full fp32 for Nemotron's prompt attention, closer to float64 (output cells off the nearest bf16 value fall from about 1.1M to 1.8K of 8.6M), at a large prompt-speed cost (30% to 87% slower at 2K to 32K). Unset, nothing changes (#1882, part of #1772).

- The benchmark clients refuse a nonpositive `--tokens`, `--reps` or `--levels` entry, or a malformed `--levels` list, with a clear error and exit status 2 before any request, instead of failing mid-run or writing zero-stream cells (#1869, fixes #1867). Thanks to @garvrao80.

- Qwen3.8-27B EXL3 checkpoints on CUDA prefill prompts much faster, with the same tokens: on a GB10, prompt prefill runs 38% to 42% faster from 2K to 64K tokens (2K: 494 to 705 tok/s), and decode gains 5 to 12% (#1467). Thanks to @BHCC2025.

- On CUDA, every family's loader drops its checkpoint from the page cache once the weights are on the GPU, as Flash Next does since 1.2.1, so a GB10's shared memory doesn't hold them twice: a served Qwen3.8-27B frees about 15 GiB. Files read at runtime (PLE rows, DeepSeek's Engram tables) are kept (#1884, part of #1868).

- Lanes: grammar masks for constrained streams are filled in parallel across streams, with the same masks and tokens; one stream is unchanged. On an M5 Ultra, Qwen3.5-2B serves 0.7% to 1.3% faster at 4 to 32 constrained streams (#1881, fixes #1455).

- On Macs, DeepSeek V4.1's CSA2 attention for decode and prompt rows, its bf16 and fp32 matvecs and phase-1 glue, and its registered glue kernels (norms, RoPE, FP8 and FP4 round trips, embed, join, mean) have their own Metal kernels under the kernel contract, ahead of the Mac server (#1709, #1710, #1711, part of #1676). Thanks to @gilby.

- Flash Next on CUDA: `TF_FLASHNEXT_READOUT_ROWS=128` (off by default, 64 unset) moves the hyper-connection read-out's switch to the prompt tiles from 64 rows, so a large shared decode round keeps the row kernels: the same bits, and up to 7% more throughput at 16 streams on a GB10 (#1741, part of #1737). Thanks to @optimisme.

- Flash Next on CUDA (one GPU): a partly kept window's DeltaNet rows are applied at the start of the next window instead of replayed, a lane's fixed buffers are reused across streams, and a pass's shared expert runs on a side stream, all with the same tokens; `TF_FLASHNEXT_KEEP_LATE=0`, `TF_FLASHNEXT_LANE_PARTS=0` and `TF_FLASHNEXT_SHARED_SIDE=0` turn each off (#1763). Thanks to @Arminova.

- HIP: Flash Next loads oMLX checkpoints whose MTP head sits at the top-level `mtp.*`, so their drafts work, and the usual `language_model.mtp.*` layout gives the same tokens as before (#1613, fixes #1598). Thanks to @gilby.

- On Macs, Flash Next with `--ple-on-ssd` reads its per-layer embedding rows from disk in batches instead of one at a time: decode is 36% to 39% faster on an M5 Max (75.8 to 105.1 tok/s on code) and cold prompts take a third of the time at 2K tokens, with the same replies (#1462, fixes #1461). Thanks to @paragontasx.

- Qwen3.5-family models on CUDA can apply a verified window's kept DeltaNet rows inside the next round's slot scan, instead of a separate pass over every layer's state, with the same bits. On a GB10, Qwen3.8-27B MLX 4-bit decodes 1% to 8% faster, most at 16 streams, with none slower, for about 66 MiB more a stream. It is opt-in with `TF_QWEN_KEEP_LATE=1`: on by default it failed some served chats on a GB10 with `CUDA_ERROR_INVALID_VALUE` (8 of 64 requests on Qwen3.8-27B MLX 4-bit), so the separate pass stays the default until that is fixed. Replies are unchanged either way (#1824, #1958). Thanks to @jrb-ai, with code from @fkiene's cuda.fast submission.

## 1.2.1

- Qwen3.8-Flash-Next on CUDA: a loaded server drops its checkpoint from the page cache. On a GB10, whose GPU memory is the system's, about 36 GiB of cached shards had left under 1 GiB free, and long prompts slowed to about 0.73x from some point in a server's life until a restart; they now hold their speed, with the same tokens (fixes #1868).

- GLM-5.3-Flash on CUDA with `TF_GLM_KV_SHARE`: a prompt with images keeps and resumes its prompt state, matched on each image's content, so an agent session that resends a screenshot no longer prefills the whole conversation every turn; a changed image resumes only the text before it (fixes #1828).

- Kernel contract (Metal): the M5's tensor units keep 10 mantissa bits of an fp32 `mma_16x32` operand, cut toward zero. The contract now states that cut for every kernel with an fp32 operand: Gemma 4's, Spark's, Flash Next's, Nemotron's and MiniMax's attention and Nemotron's SSD products. Each has a control that fails without it, and no output changes (#1748, part of #1546). Thanks to @BobClawblaw.

- GLM-5.3-Flash on CUDA: `TF_GLM_CHUNK_SOLO=4096` (opt-in, on every rank) lets a prompt pass take 4,096 rows while no other stream is decoding, with the same bytes. On GB10s a cold prompt's first token comes 6% to 9% sooner from 8K to 128K tokens. It holds 1.6 to 1.9 GiB more for prompt buffers, and a request that arrives during a long pass waits for it to end. Unset, nothing changes (#1823, option C of #1554). Thanks to @Bizuayeu.

- Qwen3.8-27B on M5: checkpoints that mix bit widths in a fused projection (such as the oQ4 and oQ2 quantizations) answer prompts longer than 128 tokens, instead of failing with `BadCoreProjectionRows`; each 128-row piece is the call main already made, so replies keep main's tokens (#1822). Thanks to @grantoverton.

- Windows: the cost cache reads a table through a shared file handle, so a reader that meets a table being replaced sees a miss quietly instead of logging an unexpected `FILE_DELETED` status, which failed a host test (#1809, fixes #1805).

- Qwen3.8-27B and Qwen3.6-35B-A3B on CUDA: with `TF_QWEN_KV_PAGES=n` and `TF_QWEN_KV_PAGES_ALL=1`, the engine's own stream becomes a pool lane too, as on GLM, Gemma 4 and Kolibri-1, so no full-context window sits idle beside the pool (1.90 GiB back for the 27B at `--parallel 8 --context 16384`); without `_ALL` nothing changes (#1750). Thanks to @jschmied.

- Living Weights: a lesson no longer stops at its first step with `LayerRoundsAgain` (2 of 7 Nemotron lessons on a Mac and both on a GB10 before this). New fits are written on the 4-bit grid before they're judged, so rounding a taught layer again keeps its values; a lesson that still can't round says so in words; and the guide explains why the same lesson can take different steps on separate runs (#1810, fixes #1807).

- Lanes, opt-in: an external drafter's own chain chances price its verify rows, the last verified grant bounds the next hold, and measured hold costs filter shared-row reservations, so a stream given no rows is never offered a hold. Defaults are unchanged (#1381). Thanks to @BlivionIaG.

- HIP: prompt projections round to the activation type in their tile instead of writing fp32 and launching a cast, with the same bytes; cold prompts are 2% to 3% faster on Qwen3.8-27B on gfx1151 (#1685). Thanks to @AbrahamCete.

- On Macs, DeepSeek V4.1's routed experts have a grouped prompt GEMM under the kernel contract, bit-equal to the decode rows; nothing serves through it yet (#1708, part of #1676). Thanks to @gilby.

- On Macs, DeepSeek V4.1's MXFP4 experts have their own Metal kernels under the kernel contract, with Kimi's left as they are; nothing serves through them yet (#1707, part of #1676). Thanks to @gilby.

- On Macs, DeepSeek V4.1's FP8 block-scaled rows and tiles have their own Metal kernels under the kernel contract, for the release checkpoint's serving parts; nothing serves through them yet (#1706, part of #1676). Thanks to @gilby.

- LFM3-1.7B and LFM3-VL-2B's official MLX 4-, 6- and 8-bit checkpoints are admitted and checked (geometry, quantization, tensor headers) ahead of their engines, with one table of the decoder's tensor names for every backend (#1513, part of #1491). Thanks to @BlivionIaG and @jschmied.

- Living Weights: `DELETE /v1/slide/facts` takes a list of fact ids and removes them as one reversible change: every graph record publishes together, and a shard write that fails part way restores the whole selection or marks every selected id pending for retry. A single delete is unchanged (#1816, part of #678).

- XPU: Gen12LP GPUs (Iris Xe, DG1) build Nemotron's kernels, with a plain bf16 fallback for its two DPAS products and decode attention through the partial kernels; DPAS builds are unchanged (#1673). Thanks to @jschmied.

- Lane rounds count the time each stream spends in grammar mask fills, per round and per reply, reported with the round metrics; nothing is read when no stream is constrained, and behaviour is unchanged (#1814, part of #1455).

- CUDA tensor parallel: a rank that cannot bind its liveness port (`NCCL_COMM_ID`'s port + 1, often held by an earlier server still exiting) says so, as do a rank that never arrives and a failed accept, instead of reporting a generic "glue kernels" error (#1813, fixes #1761).

- Living Weights: Nemotron Omni registers the shared Nemotron learner on CUDA, reading its widths from the family description and the raw language-model tensors, and a lesson that carries an image or audio is refused by name instead of training through the media towers (#1815, part of #1801).

- Gemma 4 E4B on Intel GPUs: prompts are read 2.0 to 2.6 times faster on an Arc Pro B70 (layers past the KV-owning ones run only for the last row, 1,024-row forwards, the GeGLU fused into the gate_up GEMM), and decode is 4% to 8% faster at 32K to 64K tokens, with the same logits (#1746, part of #1222). Thanks to @Mirrdhyn.

- HIP: the prompt attention tile keeps its probabilities in registers and runs 6 waves a SIMD on gfx1151, with the same output bits; cold first token is 1% to 5% faster from 2K to 64K tokens on Qwen3.8-27B, and the tile is registered with the kernel contract (#1788). Thanks to @AbrahamCete.

- `--slide` on a checkpoint whose family doesn't learn on that backend now stops before loading with "`--slide`: <model type> checkpoints do not learn on <backend> yet", on CUDA, Metal, HIP and XPU, instead of serving and learning nothing. Metal learners register by family, as CUDA's do, and read their widths from the family's Living Weights description, so a new family's learner plugs in without editing the Metal host (#1800).

- Windows: the server loads the grammar library as `tfgrammar.dll`, so structured output and required or named tool calls serve there too (#1796, fixes #1789). Thanks to @wesley4546.

- With `TF_DSV41_PF_4K=1`, `aot-needs` also lists the 2,048-row prefill variants the forward still runs, so a pack built with it no longer fails its first operation with `MissingTritonVariant _kv_store … RING 4096` (#1683). Thanks to @jayleaton.

- DeepSeek-V4.1's prefill planner sizes the indexer's scratch before it shares and prices the workspace, so ragged prompts and the two-batch-overlap branch can no longer plan less than they use. This takes about 128 MiB more per rank on the Flash-1017 pack, and tokens are unchanged (#1681). Thanks to @jayleaton.

- On WSL2, where Intel's Sysman can't run, an Intel GPU's free memory falls back to the device's total less what TensorFold has allocated, so Nemotron with MTP can size its prompt cache there. Native Linux still asks Sysman (#1691). Thanks to @jschmied.

- On Intel GPUs, the engine asks Level Zero how many drivers and devices there are before listing them and skips empty entries, so `tensorfold-xpu devices` and the device tests no longer crash on WSL2 with an Iris Xe (#1672). Thanks to @jschmied.

- With `--cortheon`, text beside an image now counts toward the room left for a fetched page, so a long vision turn no longer gets a full page. Progress lines and the check for a utility request no longer cut a character in half, and a fallback search whose first word doesn't fit is skipped instead of sent empty (#1677). Thanks to @ppardus.

- The CUDA drafter cost-identity host test sets the rewritten file's time itself, so it passes on filesystems with a coarse clock, such as ramfs and NTFS (#1770, fixes #1697). Thanks to @wesley4546.

- `TENSORFOLD_LOG_TIME=1` (or `on`) starts each server log line, the `[tensorfold]` lines and every engine's warnings, with its UTC time to the millisecond, to match the log against other records. It's off by default, and the log is unchanged without it (#1690, fixes #1626). Thanks to @atakann.

- On GB10s, affine-4 (MLX 4-bit) decode and verify projections that read the same input run as one grouped launch, each output byte-equal to its separate launch under the kernel contract, for the dense targets, Nemotron, the DFlash2 drafter, Gemma 4 and Spark. Replies are unchanged. Nemotron 3.5 Lightning: 8 streams +13.3%, 2 streams +5.9%; Qwen3.8-27B with DFlash2: decode after a prompt +3.7% to +5.0%, 1 stream +4.5%, 4 streams +3.5% (#1783).

- Shared draft rounds price each stream's drafts before drafting, and a stream whose drafts would get no verify rows skips the drafter's proposal work, for Nemotron, Qwen's MTP, GLM, Gemma 4 (assistant and DFlash) and attached LFM2 drafters, on CUDA and Metal; each family keeps its head step's cost in the price. Replies are unchanged. Nemotron 3.5 Lightning with its MTP head: on an M5 Ultra, 16-stream chat +9.0% greedy and +4.7% sampled; on a GB10, 16 streams +2.1% and 8 streams +1.1% (#1779).

- MOSS-Image's image decoder (the checkpoint's FLUX.2 small VAE, in float32 as the pipeline runs it) runs on Metal inside the `moss_image` family, and `tf-moss-image` writes `picture.png` itself, so torch no longer decodes (#1687, #1504). Thanks to @BobClawblaw.

- On CUDA, a driver older than CUDA 13.0 is refused at startup with a plain message naming the driver to install (R580 or newer), before any kernel loads; an R550 driver had ended the process with SIGILL inside libcuda on the first module load (#1791, #1724). Thanks to @rootsbymenda.

- Spark 2.5 on CUDA: `TF_KV_SHARE=n` keeps prompts as the KV pool's pages in the shared prompt store, with at most n kept states, so a conversation resumes at the store's last 256-token mark from pages it already holds instead of a full copy. Unset or 0, nothing changes. The native CUDA adapter it uses is family-neutral; Kolibri-1 follows (#1756, part of #1657). Thanks to @jschmied.

- DeepSeek-V4.1 reads the release checkpoint as published (`deepseek-ai/DeepSeek-V4.1-Flash-1017`): FP8 E4M3 blocks with 32x32 E8M0 scales, MXFP4 routed experts and the FP8 Engram table, beside the EXL3 trellises. `tf-dsv41-engram-pack pack` writes the release's Engram tables as row shards with a manifest (the source tensors, each table's SHA-256 and a seeded row sample), `manifest` writes one for tables packed earlier after checking sampled rows against the release, and the CUDA engine refuses a release checkpoint by name before loading it (#1705, for #1676). Thanks to @gilby.

- MOSS-Image's prompt encoder runs on Metal inside the `moss_image` family, in bf16 as published with fp32 sums where the reference sums, under the Metal kernel contract (`tf-kernel-contract --only "moss image"`) (#1512). Thanks to @BobClawblaw.

- GLM-5.3-Flash on CUDA with `--vision`: `TF_GLM_VISION_HOST=1` keeps the vision tower's bf16 weights in pinned host memory mapped into the device and copies each unit into one device slot just before it runs, so rank 0 keeps 240 MiB for the tower instead of 1.05 GiB and every rank gets that room back for KV pages and the prompt cache (#1760). Unset, nothing changes. Thanks to @russellmm.

- A tool marked `"strict": true` is now held to its schema under `tool_choice: "auto"` (or none) on every family with a grammar runtime: the server compiles a grammar that triggers at the call markup, so a strict tool's arguments always validate (#1688). `TENSORFOLD_TOOL_GRAMMAR=1` holds every auto tools request the same way.

- Qwen3.5 and 3.6 on CUDA serve past their trained 262,144 positions with static YaRN rope: `--rope-yarn 4` on the checkpoint as downloaded, or a config whose rope carries a YaRN block (SGLang's staged 1M copy loads as is), raise the window to 1,048,576. On one GB10, `nvidia/Qwen3.6-35B-A3B-NVFP4` prefills a 1,048,512-token prompt in 26 minutes, finds a passphrase placed 5% in, and decodes to the window's last token; drafted, concurrent and resumed replies equal their plain runs. Without YaRN every reply is byte-identical to before. HIP, Metal, the DFlash2 drafters and every other family refuse a scaled rope by name instead of reading it as plain rope (#1675).

- DeepSeek-V4.x requests that omit sampling fields now sample at the release's recommended settings, temperature 1.0 and top_p 1.0 from DeepSeek's model cards, instead of decoding greedily when the checkpoint has no `generation_config.json`. A `generation_config.json`, the serve flags and the request still override them (#1725).

- DeepSeek-V4.x: `tool_choice: "required"` and named tool calls are now constrained to the model's own DSML call markup, so those requests are held to a valid call on DeepSeek too (#1684).

- Qwen3.6-35B-A3B on CUDA: `--drafter` also takes a DFlash2 draft model, chosen by the `dflash_config` in its `config.json`; the checkpoint's own directory still drafts with its MTP layer. With `incoai/Qwen3.6-35B-A3B-DFlash2` over `nvidia/Qwen3.6-35B-A3B-NVFP4`, one GB10 decodes 130 tok/s at one stream on a 4.2K-token prompt (MTP: 99), and every drafted reply equals its plain run (#1674).

- A fresh-start session disk now clears the `.tfs` and `.tmp` files earlier serving processes left behind, under an exclusive lock on its directory, so restarts no longer fill the disk (#1680). Ported by @jayleaton from @mikolaj92's downstream fix, corroborated by @Jenpo.

- GLM-5.3-Flash on CUDA: `TF_GLM_KV_SHARE=n` with `TF_KV_PAGES=on` keeps prompts as the KV pool's pages in the shared prompt store (the one `TF_QWEN_KV_SHARE` uses), with at most n states past them, on one GPU and at tensor parallel. Where main's flat store has no room for a long state (GB10s at TP=3 with the 1M window), a 64k message sent again resumes in about 1.7 s instead of prefilling for 36 s; token-id prompts resume at every width (#1732, #1510). Unset, nothing changes.

- MOSS-Image-Base's transformer runs on CUDA too, through the same test tool (`tf-moss-image`) and cases as on Metal (#1528, for #1518). It runs on an RTX 5090 (sm_120) and a GB10 (sm_121) and refuses other GPUs; on CUDA, the prompt encoder and image decoder still run in torch, and nothing is served yet. Against the publisher's torch bf16 pipeline, every step's cosine is 0.99967 or better, the same step run twice gives the same bytes, and a 1024x1024 picture is 44.0 dB (RTX 5090) and 45.9 dB (GB10) PSNR from torch's. Its 50 guided steps at 1024x1024 take 24.6 s on an RTX 5090 and 69.6 s on a GB10, 1.26x and 2.03x faster than torch. Its four kernels and full attention at head dim 128, a new instance of the vision towers' kernel, pass the kernel contract with five planted controls red; the towers' existing attention kernels compile to the same SASS. See [the recipe](docs/recipes/moss-image-cuda.md). Thanks to @BobClawblaw.

- DeepSeek-V4.x replies carry the Spark recipe's per-response stats (`prompt`, `cached`, `ttft_s`, `finish`, `completion`, `prefill_s`, `decode_s`, `rounds`, `drafted`, `accepted`) in their `tensorfold` block, after its own keys; `TENSORFOLD_WIRE=spark` turns them on for any family and `native` turns them off (#1753).

- DeepSeek-V4.1 on CUDA backs up only the ratio-2 recurrent carries before each window, instead of every layer's sliding-window ring (89 device copies, 6.4 MB a window on Flash-1017); rejected rows still roll back exactly (#1752).

- DeepSeek-V4.1's DSpark drafting on CUDA no longer drains the whole context before each draft pass's staging upload, so a draft pass stops waiting for every side stream (#1751).

- DeepSeek-V4.1 at tensor parallel: every rank's session store now charges disk eviction the same logical size, so the ranks evict the same prefixes and their caps no longer drift apart, and a restore checks the leader's identity before it changes anything (#1679). Adapted by @jayleaton from @florianbrede-ayet's downstream fix, with @rootsbymenda's report of the diverging caps.

- GLM-5.3-Flash on CUDA: `TF_GLM_HOST_CACHE=1` on every rank keeps its prompt states in pinned host memory mapped into the device, sized by `--prompt-cache-gib`, so on discrete cards where the KV pool leaves the device arena a fraction of a GiB a long conversation's state is kept instead of refused and the next turn resumes rather than prefilling the whole conversation (#1736, #1735, #1510). Unset, nothing changes. Thanks to @russellmm.

- EXL3 mixture-of-experts models on CUDA (GLM-5.3-Flash and the Qwen3.5-MoE EXL3 packs): on sm_120 and sm_121 (RTX PRO and RTX 50 Blackwell, GB10), the grouped experts kernel reads a warp's next tile of weights while it decodes the current one (#1505). The decode and the sums are unchanged, so outputs are the same bits; the kernel contract checks them against the previous loop at one to three tiles a warp and at the served models' widths, with two planted load faults that must fail. On a GB10 the kernel ran 11% faster at MiMo-V2.6-Flash's expert shapes (109 to 97 µs a launch), and GLM-5.3-Flash at two GB10s decoded the same tokens, within 1% of its previous speed. Ampere and Ada GPUs build the same code as before. Thanks to @ajensenwaud.

- CUDA graphs: a capture whose end fails because it was invalidated (`CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`) no longer leaves its stream marked as capturing, which had refused every later capture on that stream and every temporary host upload in the process with `UnownedCaptureSource`. A failed end that leaves the stream capturing, such as one from the wrong thread, still keeps the guard (#1744). Thanks to @jayleaton.

- Chat streams with thinking on: the joined `delta.reasoning_content` pieces now equal the finished reply's `reasoning_content` byte for byte. The stream had kept the whitespace the finished reply strips, such as the newline before `</think>`; it now holds whitespace back until more reasoning follows. A streamed `/v1/responses` reasoning item now matches the non-streamed one too (#1743). Thanks to @jayleaton.

- Spark 2.5 on CUDA keeps its full-attention layers' K/V (every fourth layer) in pages of the core pool, leased per stream as it grows, while the sliding layers keep their rings; streams no longer reserve a full context each up front. On a GB10 tokens are unchanged and speed is level. `TENSORFOLD_SPARK25_KV_PAGES=0` keeps the linear caches (#1653).

- Qwen3.8-27B on M5 Ultra: a prompt chunk of more than 128 rows runs each 4-bit projection in one dispatch instead of 128-row pieces, so each weight matrix is read once per chunk. Replies are token-identical; decode, verify rows and other chips are unchanged (#1738). Thanks to @Nipale-ai.

- The server reads a request's top-level `thinking` switch (`{"type": "disabled"}` or `"enabled"`), as DeepSeek's own API and Hermes Agent's DeepSeek profile send it. Before, it was ignored and the prompt still opened a think block. `chat_template_kwargs` still wins when both are set (#1742).

- MiniMax-M3.1-Flash on CUDA, at tensor parallel over two GB10s (sm_121 and two ranks only; anything else is refused), from Mia-AiLab's published EXL3 pack read as stored: a lossy third-party quantization whose logits against the release, teacher-forced over 2,406 tokens, give a mean KL of 0.0788 and 89.9% top-1 agreement (#1388, after #1235). It serves the release's DSpark drafts, kept prompt states, tools, structured output and images; one stream with drafts ran 24 to 39 tokens a second. The shared EXL3 grouped experts gain a SwiGLU-OAI epilogue (`act_mode` 2); modes 0 and 1 are bit-equal to before in the kernel contract. Thanks to @BobClawblaw.

- Gemma 4 31B on CUDA takes Google's MTP assistant (`google/gemma-4-31B-it-assistant`) as `--drafter`. On a GB10 it decodes German prose at 28.3 tok/s against 12.2 undrafted at one stream, with drafted replies equal to `"draft": false` and four concurrent replies equal to their runs alone. Other assistant types are still refused by type (#1385, for #1383). Thanks to @ThomasHalwax.

- `/metrics` now carries the scheduler load a traffic shaper needs, and a new `GET /v1/load` returns the same values as one JSON snapshot under the `/metrics` access rule (the `read` key scope; `--metrics-open` opens it): the server's identity and process instance, whether `--idle-unload` has parked the engine, model requests in progress by route group, queued prompt tokens and those still filling, requests requeued for memory and background passes that yielded, prompt and decode tokens counted as the work happens with the engine time of their prompt calls, and on CUDA the KV mode, free lanes and GLM-5.3-Flash's page pool in tokens. A value an engine cannot count is left out rather than shown as zero, no engine value is shown while the engine is parked, and `engine_parked` reads 1 only once a request can reload the engine. On the lane host `preemptions_total` now counts those requeues and yields, and the Flash Next host no longer reports it as a constant 0. On a GB10 with Qwen3.6-35B-A3B, replies are token-identical to before and `/v1/load` answers in under a millisecond when idle; scheduling is unchanged (#1655, #1558). Thanks to @laudney.

- Qwen3.8-27B on two Macs, second step: the 27B family can load one rank's half of the checkpoint (12 of 24 attention heads, half of the linear-attention heads, the MLP and the vocabulary head) and run its layers with the pair's row exchanges, while the embedding table stays whole on each Mac and the next token is the better of the two half-vocabulary picks. Each rank keeps the K split one Mac uses for the whole matrix, so the pair's sums are one Mac's. Nothing serves through it yet; on one Mac the split code is compiled out, the attention merges run main's kernels unchanged and every projection keeps main's split, so replies are the same tokens (#1433, after #1432). Thanks to @akol1.

- Flash Next on CUDA: `TF_FLASHNEXT_CHUNK_SOLO` (opt-in, up to 16,384 rows) lets a prompt pass take a larger chunk when no other stream is decoding, and `TF_FLASHNEXT_CHUNK`'s rows otherwise. On a GB10 at 4,096 rows, a lone prompt's first token comes 5-8% sooner, for 2.25 GiB more scratch and up to about 2 s of wait for a request that arrives during a large pass. Unset, nothing changes (#1733, option C of #1554). Thanks to @jschmied.

- Qwen3.8-27B on Metal: the DFlash2 drafter reads its sliding-window keys and values in place in its cache while the context has not wrapped, instead of copying them to scratch for every draft layer each round. Drafts are bit-identical (#1727). Thanks to @kieranscotney.

- Flash Next's MTP head norms its 10,240-value rows with tiled launches on CUDA sm_120 and sm_121 and split wave launches on HIP gfx1201, storing the same bytes as before: the norm kernel runs 1.4x to 2.5x faster on a GB10 and 4x to 5x on a Radeon AI PRO R9700 at 1 to 16 rows (#1702, fixes #1689). Thanks to @laudney.

## 1.2.0

- CUDA EXL3: the dense projections zero their split-K counters only when the buffer grows, on the calls' stream, instead of before every 128-row block of every call; each block's last program already resets its own counter. Replies are token-identical, and on a GB10 with the Qwen3.8-27B 3.50 bpw pack decode is 0.4% to 0.9% faster (#1475). Thanks to @diwakergupta.

- Qwen3.6-35B-A3B on CUDA serves NVIDIA's NVFP4 checkpoint (`nvidia/Qwen3.6-35B-A3B-NVFP4`) as downloaded: W4A16 NVFP4 routed and shared experts, FP8 attention and DeltaNet projections and the NVFP4 head run as stored, and `--drafter` naming the same checkpoint drafts with its bf16 MTP layer, quantized to affine-4 at load. One GB10 decodes 66 tok/s without drafts and 112 to 125 tok/s with them; drafted, concurrent and resumed replies equal their plain runs. The rules come from @gilby's #345.
- Qwen3.8-27B on M5 Macs serves one stream through the 16-row lane loop by default (`TF_QWEN27_LANES=0` keeps the serial loop), and lane rounds shared by several streams price and fill their rows from measured costs. Replies are token-identical. On an M5 Ultra with DFlash2, one stream decodes 2.6% faster on code and 4.6% on chat, and four greedy code streams 18.6% faster; on an M3 Ultra 16 streams are 3.5% faster and one stream 1.9%. Wider 32- and 64-row lone windows stay opt-in (`TF_QWEN27_WINDOW`, `TF_QWEN27_COPIES`) (#1621).

- DeepSeek-V4.1 on CUDA no longer stays up unable to answer after a sticky CUDA context fault: a host monitor sends the fault to fail-fast at once instead of waiting for a health poll, and with `TF_TP_FAILFAST=0` the process exits with status 70 rather than waiting on communicator teardown. Under fail-fast, a round error the ranks cannot recover from (such as `CudaFailed` or `Timeout`) now takes every rank down instead of leaving them out of step. A stall watchdog, off by default, withdraws readiness and exits when a round, snapshot, KV union or follower step makes no progress for `TF_DSV41_STALL_EXIT_S` seconds; off, it costs one null check per launch, and replies are unchanged (#1646). Thanks to @jayleaton.

- LFM2.5-24B-A2B on M1 and M2 Macs: the prompt tiles (`core/tile_qmm`) store their matrix fragments whole instead of element by element, which on an M1 had held every prompt tile to 0.04 TFLOPS. On an M1 Pro the tiles run at 2.4 to 2.7 TFLOPS, a 2,048-row prompt chunk takes 3.9 s instead of 243 s, a cold 930-token prompt's first token comes in 2.0 s instead of 212 s, and 16 greedy streams run at 116 to 123 tok/s together instead of 11 to 17. The tiles' outputs are bit-identical, so replies are the same tokens. M3 and later GPUs compile the tiles exactly as before; the M2 takes the M1's path on its evidence and was not measured (#1590, fixes #1523). Thanks to @Arminova.

- HIP: the matrix-core prompt tile of gfx11 GPUs no longer spills to scratch inside its K loop: a group's index and bounds are a shift and a mask instead of a run-time division, and a group's first product starts from zero on a uniform branch instead of a select per accumulator, so the tile fits in 248 registers. Every sum is the same in the same order, so replies are token-equal to before. On a Ryzen AI Max+ 395 (gfx1151) with Qwen3.8-27B MLX 4-bit, the seven prompt products at 2,048 rows take 63.7 ms instead of 105.8 ms, and cold prefill is 32% faster at 2k tokens (8.60 to 5.83 s) and 24.5% faster at 64k; decode, Metal and CUDA are unchanged (#1663). Thanks to @AbrahamCete.

- The paged prompt store (`prompt_radix`) can now serve a family whose cached rows read tokens past their page, as GLM's MTP rows do: with a lookahead, a page is matched and shared only while a prompt repeats the tokens past it, and a planned family cuts and resumes only on its grid, a whole number of pages. A store given rules it cannot keep (a zero page, or a planned grid that is no multiple of the page) now fails with `error.BadPromptRadixRules` in every build instead of a debug-only assert. No family turns these rules on yet, so HIP's families and every other path keep, resume and evict exactly as before, which a new golden test pins (#1659, part of #1510). Thanks to @Bizuayeu.

- MOSS-Image: `moss_image.noise` makes the pipeline's seeded starting latents (`torch.randn` on a seeded CPU generator) in the family's host code, byte for byte what x86 torch makes, on any CPU. ARM torch, on a Mac or a GB10, gives slightly different bits: for seed 42 at 1024x1024, 200,873 of 524,288 values differ, by at most 2.2e-6. `zig build test` checks 69 cases, 24 seeds and 9 sizes from 16x16 to 2048x2048, against torch 2.13.0's recorded latents, and `moss_image_case.py noise` records them. `tf-moss-image` still reads its latents from the case file, and nothing else changes (#1668, fixes #1530). Thanks to @BobClawblaw.

- Intel Arc Pro B70 (Xe2): the XPU backend serves Gemma 4 E4B (NVIDIA Nemotron 3.5 Bolt E4B) from `mlx_lm.convert` 4-bit checkpoints, with the per-layer input linears kept in BF16 (a checkpoint that quantizes them still loads, with a warning per tensor) and, optionally, 8-bit attention projections. It keeps prompt states in the prompt cache, runs up to 8 streams with shared forwards, draws the sampling top-k on the card and answers `/v1/decisions`; the audio tower and the drafter are not included yet. On the B70 it reads 2,048-token prompts at 6,772 tok/s and decodes one stream at 135.6 tok/s (3,950 and 118.6 with 8-bit attention), and 4 streams reach 426 tok/s together, each reply equal to the stream's reply alone. Qwen3.8 27B and Nemotron 3.5 Lightning on the XPU backend give the same replies at the same speeds (#1552, for #1222). Thanks to @Mirrdhyn.

- Nemotron on CUDA: the router's top-k runs on the shared MoE top-k, which adds the router's slices itself, in place of Nemotron's own `tf_nemo_topk` and `tf_nemo_topk_wide`, and Bolt's latent-expert sum runs on the shared combine. Picks, weights and replies are the same bytes as before. In a GB10 trace of Lightning decoding, the top-k takes 2.74 µs a call instead of 4.37 (#1354, step 2 of #548). Thanks to @jschmied.

- Kernel contract: Nemotron's pocket kernels on CUDA, the learned neurons Living Weights adds beside the shared expert, are now checked against float64: relu^2 up and the down added into the shared expert's slot, one row a block and tiled, with fp32 and bf16 output, and the unused neurons set to NaN so a read of one shows. On a GB10 all six pass gates 1 to 4 and both planted controls go red (a relu by `fmaxf`, which drops a NaN, and a down launched one neuron short), with launch records for sm_80 to sm_121; `tf-cuda-test pocket-contract` runs the set alone (#1629). Inference kernels are unchanged. Thanks to @BobClawblaw.

- Nemotron on CUDA: squared ReLU in the grouped experts (MLX affine, GGUF and NVFP4), the NVFP4 `ck_experts` path and the pocket now keeps a NaN instead of turning it into 0, and an NVFP4 activation block holding a NaN gets a NaN scale instead of a finite one, so a NaN reaches the output rather than vanishing (#1628, step 1 of #1549). Finite values give the same bits as before: only the squared-ReLU functions' SASS changes, every Qwen and Gemma kernel compiles as before, and on a GB10 replies were token-identical on Nemotron 3.5 Lightning (NVFP4 and MLX 4-bit), Bolt and Super VL, greedy, sampled and with an image. Thanks to @BobClawblaw.

- HIP: on gfx11 GPUs the prompt GEMM's matrix-core tile now runs its blocks in bands of four row blocks, as CUDA's tile order does, so neighbouring row blocks read each column block's weights while they are still in cache. Each tile computes the same sums in the same order, so replies are token-identical, and a new kernel test holds the tile's bytes to the dot2 tile's on the 27B's prompt shapes and the band edges. On a Ryzen AI Max+ 395 (gfx1151) with Qwen3.8-27B, a cold prompt takes 7.60 s instead of 8.64 s at 2k tokens (-12.0%), 31.4 s instead of 35.5 s at 8k, and 330.8 s instead of 365.7 s at 64k (-9.5%); decode is unchanged, and other GPUs never run the new order (#1648). Thanks to @AbrahamCete.

- GLM on CUDA loads faster: 8 threads decode and pack each layer's routed experts instead of the loader's one (`TF_GLM_LOAD_PACK`, 1 to 16), the packed experts go up a piece at a time (at most 192 MiB) from pinned memory the GPU copies from, and 16 readers now read ahead of the load instead of 8. GLM-5.3-Flash XSFP4 loads in about 51 s instead of 155 s on two GB10s (TP=2) and 46 s instead of 124 s on three (TP=3), with the same replies and memory free at serving within about 1 GiB (#1636). Thanks to @Bizuayeu.

- `--vision-urls`: an HTTPS image or video download now ends at its deadline however the server at the other end behaves. A timer closes the connection when the deadline passes, so a server that never answers the TLS handshake, or sends bytes slowly enough to keep each read alive, no longer holds the request past its download limit (10 seconds for an image, 20 for a video); the request gets the usual "failed or timed out" refusal. The TLS setup moves to its own file, `media_fetch_tls.zig`, with host tests for silent and malformed peers and for simultaneous first downloads loading the CA certificates once. Replies, model paths and images that download normally are unchanged (#1645). Thanks to @jayleaton.

- DeepSeek V4.1 on CUDA: with both `TF_DSV41_PREPARED` and `TF_DSV41_SESSION_DISK` set, boot now hashes the pack once instead of twice; the session store reuses the content digest the prepared cache was keyed with, so a large pack is no longer read a second time from disk before the server is ready. The identity is the same value as before, and without a prepared cache the store still reads the pack once (#1644). Thanks to @jayleaton.

- DeepSeek V4.1 on CUDA (experimental) copies its weights and persistent forms to the GPU through one reusable 64 MiB pinned stage instead of a host copy of the whole image, so the public Flash-1017 EXL3 pack no longer stops at boot with `CopySourceLimit` at TP=2; with it, a rank loaded all 95.1 GiB of its weights. The bytes on the GPU, their addresses and their digests are unchanged, a failed later chunk keeps the same cleanup, and uploads under 64 MiB make the same single copy as before (#1643). Thanks to @jayleaton.

- Nemotron 3.5 on Metal: the decode attention kernel on M3-class GPUs and the experts' 2-row tiles unroll their fixed loops, with bit-identical outputs. On an M3 Ultra, Nemotron 3.5 Lightning decodes 1.8% faster at one stream (0.8% at 4 streams), and 0.8% and 1.5% faster after 2k and 8k prompts, with the same tokens (#1621).

- DeepSeek-V4.1-Flash on CUDA (experimental) plans EXL3 packs that keep a BF16 `.weight` beside a projection's EXL3 trellis, such as `jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw`, which used to stop at planning with `UnsupportedDenseProjection` (booting that pack also needs the upload-stage change, #1643): the CUDA rank planner takes the stored trellis, still checked by the shared trellis validator, and still refuses dense-only and malformed projections. Metal and every other family keep reading the dense weight first, and packs without a dense sibling plan as before. Thanks to @jayleaton.

- DeepSeek-V4.1 (experimental, behind `TF_EXPERIMENTAL=deepseek`) admits EXL3 checkpoints whose `quantization_config` declares the dsq-1 format, with or without a producer note in brackets, such as the public Flash-1017 2.8 bpw pack, which main refused before reading any tensor. Only the `inst3`, `mcg` and `mul1` codebooks with `out_scales` `always` are admitted; 1.x metadata is admitted as before, and the loader's geometry, trellis, scale and marker checks still apply (#1641). Thanks to @jayleaton.

- DeepSeek-V4.1 (experimental, CUDA): `zig build dsv41-assets` installs two CPU-only tools for preparing its serving assets without a GPU: `tf-dsv41-token-map`, which writes the Engram token map from the release tokenizer and config (it now accepts the official unquantized config for this, while serving still refuses that checkpoint), and `tf-dsv41-assets`, which runs the engine's own AOT planner (`aot-needs`) and lists the Engram shards from `model.safetensors.index.json` alone (`engram-list`). The steps are in the new DeepSeek-V4.1 CUDA recipe; serving is unchanged (#1640). Thanks to @jayleaton.

- Qwen3.8-27B EXL3 on CUDA: the DFlash2 drafter projects only the two vocabulary spans it proposes from, as column views of the stored head, instead of all 248,320 columns, skipping about 545 MB of reads a round at a 6-bit head. Both views plan the head's matrix multiply as the whole head does, so replies are the same tokens as before (144 of 144 equal on an RTX 3090 Ti with the 3.50 bpw pack), and single-stream decode there was 0.5 to 1.8% faster in the cells whose tokens per round matched. `qwen3_5` on CUDA now lists `exl3` among the formats it reads (#1507, after #1465). Thanks to @diwakergupta.

- Dory on CUDA with `TENSORFOLD_DORY_KV_PAGES=1` refuses to attach a context that is not a whole number of 256-position pages, takes its slot count from the round geometry instead of a fixed 8, and loads the paged attention kernels only when paging is on, so the default path no longer loads that module (#1387, for #1284). Thanks to @jschmied.

- Gemma 4 on CUDA serves structured output: `response_format` (`json_schema`, `json_object`) and `tool_choice: "required"` or a named function now constrain its replies, with or without a drafter (#1386, for #1384). Sampled rows are masked on the GPU before the draw; greedy rows pick the first largest allowed token on the host, the same rule as the GPU pick. Requests without a grammar take the old path unchanged. Thanks to @ThomasHalwax.

- Qwen3.6-35B-A3B and Qwen3.8-27B on CUDA: `TF_QWEN_KV_SHARE=n` (off by default) keeps the prompt cache's KV rows as pool pages on the device, which a later turn's stream adopts, instead of copying them to pinned host memory and back; only the recurrent state, at most `n` snapshots of it, still goes through the host (#1357, for #1156). It needs `TF_QWEN_KV_PAGES` set to a divisor of 4096, runs every stream on pool pages, refuses `--learn-conversations`, and warns at startup when `n` is below 4 times `--parallel`. Replies are the same tokens with it on or off. On a GB10 at `--parallel 8` with Qwen3.6-35B-A3B and MTP, a kept 4,096-token state takes about 68 MiB of pinned host memory instead of 148 MiB, a warm 9k-token turn reaches its first token in the same time (0.21 s), and a cold one in 1.68 s against 1.77 s. With every stream on pages (the share, or `TF_QWEN_KV_PAGES_ALL`), `--parallel N` now serves N streams at once where it served N - 1. Thanks to @jschmied.

- Qwen3.8-27B on Metal: the quantized projection tiles (`simd_qmm`'s MMA and chunk-pair kernels) now unroll their fixed loops, which the compiler had left rolled, and a shared round whose drafts get no rows no longer runs the drafter. Outputs are bit-identical. On an M3 Ultra with the MLX 4-bit checkpoint and DFlash2, decode goes from 80.3 to 91.0 tok/s at one stream (+13.4%), +19.0% at 4 streams, +24.9% at 8 and from 145.7 to 209.4 tok/s at 16 (+43.8%); without a drafter, prompts are 17% faster at 2k and 8k tokens and 4 and 16 streams are 14% faster, with prompt-test tokens equal to before. Pre-M5 lane windows can reach 64 rows with head and context copies (`TF_QWEN27_WINDOW`, `TF_QWEN27_COPIES`), off by default until qualified; unknown `TF_QWEN27_*` startup switches are refused by name, and the startup line names the effective loop and lane width. The kernel contract's measured M1/M2 limit records are corrected for three q4 tiles and GLM's row gather (#1621).

- LFM2.5-24B-A2B on Metal can hand an external drafter the rows of the layers it reads (its taps), copied on the GPU by a new kernel, `lfm2_tap`, that the kernel contract checks bit for bit with two planted controls (#1390, part of #1374). A drafting stream resumes a kept prompt state only when it also holds the drafter's context. Nothing uses the taps yet: without a drafter none are kept and every forward runs as before. Thanks to @BlivionIaG.

- Nemotron on CUDA: the MoE residual's norm, Mamba's group norm, the MTP input norms and the bf16 token rows run on the shared norm and embedding kernels instead of Nemotron's own copies, which are removed. The shared kernels keep Nemotron's summation order, so replies are the same tokens as before, and one fewer CUDA image loads (#1353, step 1 of #548). Thanks to @jschmied.

- Qwen3.8-27B on two Macs, first step: the pair seam's Metal kernels, which exchange whole output rows between the two Macs as bf16 copies, so every sum stays on one Mac and no partial sum crosses the link, plus a one-Mac loopback peer and six kernel-contract controls that each go red as planted (#1432). Nothing serves through it yet, and one Mac's projections keep the same reduction order, so replies are byte-identical. Thanks to @akol1.

- CUDA: with DFlash2 beside the dense Qwen3.8-27B, a context copy now needs 20 matching tokens instead of 5, so short matches no longer take the place of DFlash2's drafts. On an RTX 3090 Ti with the MLX 4-bit 27B, decode after two long prompts is up 12.8% sampled and 18.5% greedy, and up to 6.3% on the code and chat cells; replies are token-identical to before and to `"draft": false`. Without a draft model the 27B keeps 5 and runs as before (#1477). Thanks to @diwakergupta.

- Qwen3.8-27B on CUDA reads turboderp's dense EXL3 checkpoints (`mul1` codebook, such as `turboderp/Qwen3.8-27B-exl3`), which used to be refused at load, and drafts them with DFlash2 as it drafts the MLX checkpoint. The dense MLP runs on the same EXL3 `Dense` projections the MoE checkpoints use, with no kernel changes; MoE EXL3 checkpoints still refuse a drafter, and the MLX and MoE EXL3 paths are unchanged. On a GB10 at 4.00 bpw, drafted replies equal plain ones and decode runs at 45.8 tok/s for chat and 71.9 for code with DFlash2, against 15.3 and 15.5 without it; prompts run at 338 to 359 tok/s from 2k to 64k tokens (#1465). Thanks to @BHCC2025, and to @alexderz for the RTX 3090 run.

- HIP: on RDNA4 GPUs (gfx1201 and gfx1200) short routed prompts take the K-parallel tile further, bounded by the plan's items (now 507) and, new, its pairs per item (3.5). On an R9700, cold prefill on Qwen3.6-35B-A3B is 0.53 to 0.80 times main's time from 33 to 128 tokens, and on Nemotron 3.5 Lightning 0.82 to 0.97 times from 129 to 180 tokens; longer prompts and decode stay within 1% and replies are token-equal. Other GPUs' tables set no pairs bound, so their choices are unchanged; `hip-affine-tune` now also times Nemotron's and Flash Next's routed plans (#1607, fixes #1557). Thanks to @laudney.

- CUDA: tree attention (head dims 128 and 256) and head dim 512 window decode and prompt rows gain kernels that read committed keys from a page table, so a family can keep its full-attention caches in the shared KV page pool (#1618; Gemma 4 and Kolibri-1 adopt them in follow-ups). Nothing launches them yet: the existing kernels' SASS is unchanged on sm_80, 86, 89, 120 and 121, and paged results are byte-equal to the contiguous cache over shuffled pages of 16, 37 and 256 positions. Thanks to @jschmied.

- Nemotron 3.5 on Metal: `TF_NEMOTRON_METAL_KV_PAGES=1` (off by default) keeps each stream's keys and values in pages of the shared KV pool instead of a buffer per layer, with paged versions of Nemotron's six K/V kernels for decode, MTP drafts, trees, GPU rounds and prompts, and admission counted in pages (#1537, step 3 of #1293). Each paged kernel is bit-equal to the one it replaces, and the kernel contract now checks Nemotron's attention kernels against float64, with launch records for the 288 to 512 thread partials. Replies are the same tokens with the setting on or off and as before: on an M3 Pro and an M5 Max, at 1 and 4 streams, prompts up to 20k tokens, greedy and sampled, drafted and plain, and on resumed turns; on the M3 Pro, prompt and decode speed were within 0.3%. A stream still takes pages for its whole context when it opens, so it saves no memory yet. Thanks to @jschmied and @swbiggart.

- Vulkan: the first part of an opt-in Vulkan backend for Linux GPUs, built only with `-Dvulkan=true`: the runtime (loader, device, buffers, fenced submits) and one kernel, the MLX affine 4-bit group-64 projection, registered in the kernel contract with its float64 cases, planted controls and measured per-chip limits. `zig build vulkan-kernel-contract -Dvulkan=true` runs it; the author's runs pass gates 1 to 4 and catch all 8 controls on Apple M1, M1 Max and M2 Max under Mesa Honeykrisp. No model runs on it yet, and default builds are unchanged (#1526, for #1420). Thanks to @joshuaswarren.

- Multirank RoCE (`TF_COMM_BACKEND=roce` at three ranks or more) now connects over a switchless ring: each peer's stripes go over the ports on the /24 it shares, so three GB10s cabled in a ring connect where they used to refuse, and pass `tf-tp-test suite` exactly, with an 8 KiB exchange taking 10.7 µs against NCCL's 26.3 µs. A switch pairs the ports as before, two ranks are unchanged, and a ring of four still refuses and falls back to NCCL (#1516, for #1288). Thanks to @Bizuayeu.

- GLM-5.3-Flash on CUDA at three ranks or more takes `TF_GLM_ROCE_MULTI=1` (off by default; it needs `TF_TP_MASTER` and `TF_TP_KERNEL_IMAGE`), which sends the main stream's small all-gathers over the multirank RoCE wire instead of NCCL. Every rank first checks one gather on the wire against NCCL's, byte for byte, and the wire is used only when all agree; otherwise every rank stays on NCCL. On three GB10s in a ring at TP=3, decode went from 51.2 to 52.6 tok/s (+2.57%) with the drafts and +1.13% without, with the same tokens, but a cold 136k-token prompt is 1.2 to 1.6% slower with the wire open, so NCCL stays the default (#1524, part of #1288). Thanks to @Bizuayeu.

- Gemma 4: Metal and CUDA now prepare images from one shared source file instead of a CUDA copy kept equal by a test (#1589). The patches and image hashes each step produces are unchanged. Thanks to @jschmied.

- Qwen-VL pictures (Qwen3.8-27B, Qwen3.6-35B-A3B and Qwen3.8 Flash Next, on Metal and CUDA) are resized and normalized as the checkpoints' named processor, transformers' `Qwen2VLImageProcessorFast`, does: torchvision's antialiased bicubic and its fused normalization in float32, the same `pixel_values` bits on five test pictures. Pillow's bicubic was used before; on a 941×1672 photo it differed in 0.1% of pixel values, by at most 2 levels, so replies to pictures can differ slightly. Video frames already took these settings, and text-only replies are unchanged (#1586). Thanks to @jschmied.

- LFM2-VL's picture sizing uses the shared `smart_resize` in `core/picture`, as a variant that keeps each side at least one 32-pixel step and has no aspect bound, instead of its own copy (#1593). Every picture from 1 to 4,000 pixels on each side gets the same size as before, so image tokens and replies are unchanged. Thanks to @jschmied.

- Picture preparation for vision towers (smart_resize, pixel bounds, normalization and merge-order patches) moves from the Qwen-VL code to a shared `core/picture/patches.zig`, so other Qwen-VL-style processors such as LFM3-VL's can use it (#1584). Qwen-VL images are prepared to the same bits as before. Two options, both off by default, match transformers' torchvision backend: its antialiased bicubic resize and its fused normalization; together they give the same `pixel_values` bits as transformers 5.19's LFM3-VL processor on five test pictures. Thanks to @jschmied.

- Conversation states saved to disk: a save that fits the staging permit (1 GiB and eight jobs) on its own now waits for a write in flight to finish instead of being skipped, and a block still being written is charged and copied once, however many saves name it (#1548, for #1538). A save larger than the permit is still skipped. So is a waiting save whose state leaves RAM, unless `--spill-gib` copies it then; that copy, like any made at an eviction, is skipped when the permit is full. Thanks to @wojo.

- Qwen3.8-27B on CUDA: ModelOpt checkpoints (NVFP4 and FP8), such as `nvidia/Qwen3.8-27B-NVFP4`, now serve on cards from sm_80 to sm_89, such as a Jetson AGX Orin, where decode stopped at the first projection with `MissingLanePart`. The engine reserves the projections' partial sums for windows under 256 rows (about 21 MB for the 27B, and only on those cards) and reduces them without clusters, as Nemotron's ModelOpt path does; a card older than sm_80 is refused at load with the reason. It has not run on an sm_80 to sm_89 card yet. On sm_90 and newer, including the GB10, nothing changes (#1470, for #1452). Thanks to @javierbits and @valacroix.

- More CUDA kernels take their `ldmatrix` loads and f16 `mma` from one home each: the prompt attention and Qwen 3.5 tensor-core attention take `qmm_frag`'s transposed load, the EXL3 grouped-expert, dense prompt and prompt kernels take its `ldmatrix4` and `ldmatrix2`, and the grouped EXL3 experts take `exl3_decode.cuh`'s f16 `mma16816`. All 1,935 kernel functions in the 14 CUDA images this reaches compile to the same code as before at sm_80, sm_86, sm_89, sm_120 and sm_121 (#1591). Thanks to @jschmied.

- The CUDA training kernels for Living Weights' and 4-bit training's gated attention backward now compile from one shared source, `zig/kernels/cuda/attn_back.cuh`, instead of two copies; both images keep their kernel names, and every function in them compiles to the same code as before at sm_80, 86, 89, 120 and 121 (#1565, for #1409). Thanks to @jschmied.

- The GLM CUDA matrix multiply kernels take their copy, ldmatrix, mma and nibble helpers from the shared `zig/kernels/cuda/common/qmm_frag.cuh`, and their 117-line private copy of it is gone. All 110 functions in the `glm_mm` image compile to the same code as before at sm_80, sm_86, sm_89, sm_120 and sm_121 (#1564). Thanks to @jschmied.

- Kernel contract: the CUDA runner now loads fp8_experts' image, so a `zig build kernel-contract` run on a CUDA machine no longer stops at its first fp8_experts record (about 90 minutes in on a GB10) and makes all 1,325 live-limit checks through to its `SUMMARY` line. A host test now fails if any registered CUDA launch or control names an image the runner cannot load (#1579). Inference kernels are unchanged. Thanks to @Bizuayeu.

- Chat templates that build the prompt by appending to a string with other joins in between, as DeepSeek-V4.1's does, no longer copy the whole prompt at every turn, so memory grows with the prompt's length instead of its square: a 2,000-message chat through DeepSeek-V4.1's template peaks at 15 MB instead of 154 MB (53 MB instead of 152 MB with tools). Every rendered prompt is byte-identical to before (#1633). Thanks to @fche for the report.

- Cortheon: a research planner query longer than 200 bytes is now cut on a character boundary, so a multi-byte character at the cap is left out whole instead of being split into invalid UTF-8 in the search query (#1610). Thanks to @ppardus.

- With `--cortheon`, the task goal that the search planner and web reads see is cut at 4,000 bytes on a character boundary. A character straddling the cut was split, so the planner's prompt was not valid UTF-8; now a character that does not fit is left out whole, as page titles and search queries already were (#1575). Without `--cortheon` nothing changes. Thanks to @ppardus.

- [The Flash Next CUDA recipe](docs/recipes/flash-next-cuda.md#prompt-chunk-size) documents `TF_FLASHNEXT_CHUNK` (1 to 16,384 prompt rows a pass, default 1,536): a larger chunk takes a long prompt in fewer passes, each reading its routed experts' weights once, while a stream decoding during a pass waits up to the whole pass and the prompt scratch grows with the chunk (#1553). Thanks to @jschmied.

- Qwen-VL video, LFM2, GLM5-Next and Step-5 pictures now turn each pixel's value into the vision tower's input through one shared table a channel, in `core/picture/normalize.zig`, instead of each family's own arithmetic (#1592). The tests check every value of every channel against each family's old expression, so the vision inputs are the same bits as before. Thanks to @jschmied.

- Nemotron on M1-family Macs: routed experts in windows of 16 or more rows (shared rounds of concurrent streams, a 16-row prompt chunk, wide copy windows) take two members a pass at 8 rows a simdgroup, through two new instantiations of the existing kernel (#1466). Each output keeps the same summation order, so replies are the same tokens. On an M1 Max the routed-expert kernels take 4 to 5% less time at 16 rows and 14 to 20% less at 64 to 128 rows; served Nemotron 3.5 Lightning shows no regression there, and M3 Ultra and M5 Ultra, which keep their kernels, measured the same as before. Thanks to @mrv777.

- CUDA EXL3: the trellis weight loads in the expert, linear, segmented and unpack kernels skip L1 allocation (`ld.global.nc.L1::no_allocate`), since each word is read once a token; the values read are the same, so replies are unchanged. On three GB10s at TP=3 with GLM-5.3-Flash EXL3 4bpw, decode rose 2.3% on one stream and 0.5 to 2.3% from 2 to 8 streams (#1534). Thanks to @BadAd84.

- Qwen3.8-27B on Metal keeps 16-row windows and lane copies off by default. On pre-M5 chips, `TF_QWEN27_WINDOW=32` or `64` opts into a wider lane window, and `TF_QWEN27_COPIES=1` opts into lane context copies; served qualification remains pending (#1621).

- The native server takes `--decode-share X` (0 to under 1) instead of refusing it: while a long prompt fills beside running replies, the replies get X of each fill step's time, the same time share `TENSORFOLD_PREFILL_SHARE` sets from the prompt's side (#1327, for #840). It works on the CUDA, Metal and HIP lane servers; DeepSeek, Spark-X on Metal, Qwen4 and the XPU servers ignore it. No model's prompt chunks change size: the flag can also cap a filling prompt's chunks at 512 rows, but that stays off for every model until it is shown to give the same tokens at any cut. Without the flag nothing changes. Thanks to @javierbits and @simon-lin88.

- MiniMax-M3.1-Flash on Metal: the new `minimax_m3` family serves MiniMax's 428B-A23B model (`minimax_m3_vl`, its own `config.json`) on one 256 GB M5 Ultra, with tools, structured output, thinking on or off, images, the prompt cache, two streams and DFlash2 or DSpark drafts that keep replies equal to plain decoding. It reads two community checkpoints, lossy conversions of MiniMax's NVFP4 release, labelled with their cost against it (mean KL 0.244 on mix34, 0.295 on mix256k); everything from those weights on is exact, with a bf16 key/value cache (147,456 tokens on mix256k, 32,768 on mix34). Measured on the M5 Ultra with DFlash2, one stream decodes 44-58 tokens a second on mix256k. `MINIMAX_LOAD_LIMIT_GB` sets the memory budget and `MINIMAX_DRAFTER` picks the drafter (#1235, for #1519). Thanks to @BobClawblaw.

- [The runbook](RUNBOOK.md#prompt-prefill-share-and-budget) documents `TENSORFOLD_PREFILL_SHARE` and `TENSORFOLD_PREFILL_BUDGET`: what each accepts, its default, and how it trades a long prompt's finish against decoding streams' next rounds.

- Flash Next on CUDA drafts a shared round's sampled streams in the batched MTP head pass too, each lane's draft drawn on the host under its own keyed rule from its own row of the pass, the draw its lone pick makes, so drafts and replies are unchanged. On a GB10 at 5 x 131,072, sampled code and chat requests decode 24% and 19% faster in aggregate at 5 streams (15% and 19% at 4), greedy cells and time to first token unchanged, every concurrent reply equal to its lone run. `TF_FLASHNEXT_SAMPLED_HEADS=0` restores drafting those streams one at a time. The parity checker covers sampled and mixed shapes. Receipt: `docs/receipts/flashnext-cuda-sampled-heads/`.

- Kernel contract: Qwen4's dense activation check carries FP32 rounding through the stored BF16 SiLU before the up product, avoiding a false shape failure near a BF16 midpoint (#1547). Inference kernels are unchanged.

- HIP: `-Dhip-relax-branches=true` (off by default) lets gfx1100 build the dot2 prompt tiles with Ubuntu's clang 21, which otherwise stops on a branch out of range (#1542, for #1521). It has not run on a gfx1100 GPU yet; with it off, every compile command is the same as before. Thanks to @AbrahamCete.

- Ling 3.1: a host-only family package that the Metal and CUDA engines will share: config parsing and its refusals, the weight map checked against the published index, a float64 reference and small fixtures (#1541, for #1247). Nothing is served yet. Thanks to @ThinkOffApp and @jschmied.

- `tools/zig/cuda_sass_identity.py` builds an image that differs again from both trees, one build at a time. A function counts as changed only if it differs again, and a tree whose two builds disagree fails the check as unstable instead of passing or failing by chance (#1532). `--no-recheck` keeps the old count. Thanks to @jschmied.

- The CUDA kernels' `cp.async` group commit and wait come from one shared header, `zig/kernels/cuda/common/cp_async.cuh`, instead of eleven local copies under five names, in the attention, expert, EXL3 prompt and GLM indexer kernels. All 2,245 kernel functions in the 27 CUDA images it reaches compile to the same code as before at sm_80, sm_86, sm_89, sm_120 and sm_121 (#1588). Thanks to @jschmied.

- More CUDA kernels take their helpers from the shared headers in `zig/kernels/cuda/common`: the warp sum in the Flash Next and Qwen4 gated delta kernels, the FP4 and FP8 pair conversions, and the activations (`sigmoid`, `softplus`, `silu` and its gradient). All 1,866 kernel functions in the 104 CUDA images compile to the same code as before at sm_121 and sm_80 (#1550, #1555, #1556). Thanks to @jschmied.

- After a tool reply, the prompt cache resumes the next turn at the part of the conversation that turn repeats. A chat template that closes a tool reply's turn only when nothing follows (Gemma 4's) used to put the resume point past it, so the next turn resumed one turn late; on an Arc Pro B70 with Gemma 4 E4B, those turns reached their first token in 0.8 to 1.4 s instead of 1.7 to 2.7 s (#1551). Other templates resume exactly as before. Thanks to @Mirrdhyn.

- A conversation state on disk that its model refuses while reading it back is forgotten after one recall, as a file that fails its own checks already is, so later turns stop reading it again (#1543, for #1539). Thanks to @wojo.

- Qwen3.6-35B-A3B on CUDA drafts every stream of a shared round together with its MTP layer: absorb passes, then passes of up to 16 rows a draft level for all streams, each stream's drafts unchanged, and the drafter's ring attention runs ahead of its loads (#1562, for #1560). On one GB10 with a 4.2K-token prompt, aggregate output at 2, 4 and 8 users is 137, 182 and 220 tok/s, against 116, 138 and 159 tok/s with `TF_MTP_BATCH=0` (one stream at a time) on the same build. Thanks to @laudney.

- GLM on CUDA: as the load packs each layer, 8 reader threads read that layer's weights into the page cache ahead of it, so GLM-5.3-Flash XSFP4 loads in about 155 s instead of 327 s on two GB10s (TP=2) and 123 s instead of 268 s on three (TP=3), with the same replies and the same memory free at serving (#1616). A rank now reads its layers whole from the disk, its unkept expert rows included, and still drops each layer's pages once it is packed. `TF_GLM_LOAD_PREFETCH` sets the count (`0` turns the readers off, at most 16); they run only on Linux. Thanks to @Bizuayeu.

## 1.1.9

- Qwen3.8-27B on Metal: `TF_Q27_PROFILE=N` logs each kernel class's GPU time, the DFlash2 drafter's included, every N decode rounds (`1` means every 64), and adds `gpu_seconds` to replies: the GPU time of the forward passes the reply ran in, with a round shared by several replies counted in each (#1215). It is a diagnostic and off by default: without it replies are byte-identical to before, and a value it cannot read leaves it off with a warning. Timing every round is slow: on an M5 Ultra one stream decodes at about a ninth of its usual rate with it on, so use it to diagnose, not to serve. Thanks to @grantoverton.

- Qwen3.8 Flash Next on Metal: when a reply repeats text from its prompt or from earlier in the reply (edits, rewrites, renames, quotes), its copied drafts now verify in windows as wide as their measured acceptance pays for, about 11 rows where they stopped at about 4, and a copy skips the MTP head's later draft steps it replaces. Requests whose prompt plus max_tokens passes about 2,000 tokens, which includes every request at the server's default max_tokens of 4,096, now get the GPU gate that sets each round's width from the head's confidence, as shorter requests already did. On an M3 Ultra, copy-heavy edits ran 212 to 257 tok/s and rewrites 222 to 300; at the default max_tokens, prose ran 138 to 142 and long documents 173 to 179. Every reply is the same tokens as before, drafted or not.

- Qwen3.8 Flash Next on Metal, sampled replies: the checkpoint samples by default (temperature 1.0, top_k 20, top_p 0.95), and a sampled reply now gets the GPU gate, MTP drafts drawn under the reply's own keyed rule (as shared rounds' drafts already were), and a faster draw. For top_k from 1 to 64 the GPU keeps each of 32 slices' top_k, then merges and races the row's top_k in a second pass: about 29 µs where the whole-vocabulary draw took about 700 µs, with the same sums, cuts and tie rule, so it picks the same token at every seed and position. On an M3 Ultra, sampled prose ran 122.5 to 136.0 tok/s, code 180 to 194 and hard prompts 133 to 146, each reply the same tokens as before; greedy replies are unchanged.

- Nemotron 3.5 on Metal: a GPU round prices its draft head's depth from the backend's window-cost table, where it used to choose between all of the head's levels and a fixed 4, and it no longer steps back up to a level that has shown it doesn't land (#1115). Replies are the same tokens. With Nemotron 3.5 Lightning 30B-A3B (MLX 4-bit), decode after 2k to 64k-token prompts is 1.2 to 2.4% faster on an M3 Ultra and within 0.3% of before on an M5 Ultra. Thanks to @jishnuvenugopal.

- Qwen3.8 Flash Next on CUDA with NVFP4 experts: at decode, the routed experts' work goes out in equal waves instead of leaving a short last wave, and when every half unit fits the GPU at once, two warps share a unit (#1351). Each output keeps the same multiply-adds in the same order, so replies are the same tokens, and the expert kernels Nemotron and GLM use compile to the same code as before. On a GB10 with Qwen3.8-Flash-Next FP4, served decode is 0.6% faster at one stream and 0.2% at two. Thanks to @jschmied.

- Qwen3.8-27B on CUDA: prompts on the default path (without `TF_QWEN_KV_PAGES`) take whole-window attention kernels without page-table arguments again, as before #1373, which wins back the prefill that change cost at long prompts (#1458). Replies are the same tokens. On a GB10, prefill is 0.5% faster at 32k tokens and 0.8% at 64k.

- Tests: `kernel-contract-limits` no longer reports Qwen's prompt partials as launched past their bounds on every SM. Two stale 1,024-thread entries sat beside their 128-thread records.

- Release builds: the release path check no longer refuses a clean binary whose address tables happen to hold the bytes `5c 2e 6f 00`, which read as `\.o` (#1533). A path's extension now needs a file name before it; every other rule is unchanged.

- Qwen3.5-2B on Metal: with `--prompt-cache-gib N`, a later request that extends a conversation resumes from its deepest kept prompt state, held in RAM (recurrence, convolution tails, attention K/V and logits), instead of prefilling it again (#505). Without the flag nothing changes: the same tokens and speed as before. On an M5 Ultra, the next turn of a 28.5k-token chat resumed with 28,544 tokens cached, and on an M5 Ultra and an M3 Ultra every resumed reply equalled a fresh one. Thanks to @akol1.

- Qwen3.8-27B on Metal requests 2,048 prompt rows on M5 when no other request is decoding, and caps each chunk at 512 beside a decoder (#1478). The larger frame is used only when the configured context, every stream and full prompt scratch fit beside the weights and the existing 8 GiB margin; otherwise M5 also keeps 512 rows. Startup now reserves those scratch allocations. Earlier chips keep the 512-row default. `TF_PROMPT_ROWS` overrides the requested width within the existing frame and attention limits.

- Qwen3.8-27B on CUDA: a prompt runs up to four of its projections in one launch, each keeping the shipped BF16 kernel's own block order, and takes a 2x2-warp tile at the measured large-prompt widths (#1439, for #1398). Outputs are the same bytes. On a GB10 with the MLX 4-bit checkpoint, prefill is 10.8% faster at 2k tokens, 9.7% at 8k and 7.8% at 32k. Thanks to @yguanrong.

- GLM-5.3-Flash on CUDA: at long positions a decode step's DSA select gives each row a 1,024-thread block where it used 128 threads, for up to 48 rows over buckets of 4,096 pools or more, with the same picks in the same order (#1424). On three GB10s at TP=3, decode after a 136k-token prompt ran 1.8% faster; on two GB10s at TP=2 with a 65k window, tokens match main and speed is unchanged. Thanks to @Bizuayeu.

- GLM-5.3-Flash on CUDA with two or more ranks splits a prompt chunk's DSA indexer across the ranks: from position 2,048 on, each rank scores and picks the pools for its share of the chunk's rows, and an all-gather gives every rank every row's picks (#1404). A row's picks come from the same kernels on the same inputs whichever rank computes them, so replies are the same tokens, and decode never splits. `TF_GLM_INDEX_SPLIT` sets the position it starts from, and 0 turns it off. On two GB10s at TP=2, prefill at 128k tokens was 1 to 2% faster, with the same tokens at every length. Thanks to @Bizuayeu.

- With `TENSORFOLD_PREFILL_SHARE` below 1, GLM-5.3-Flash on CUDA ends a long prompt's step on the GPU before it returns when the lane host bills that step to decoding streams (#1352). The step used to return with part of its GPU work still queued, so that tail ran in the decoders' next round and counted against their share. At the default of 1, or with nothing decoding, no step waits and nothing changes; replies are the same tokens. Thanks to @Bizuayeu.

- The serving line names what can propose drafts, for example `drafts: copies only`, `drafts: MTP + copies` or `drafts: DFlash2 (z-lab/Qwen3.8-27B-DFlash2) + copies`, where it used to say `drafts: on` whether or not a drafter was loaded (#1515). `drafts: off` is unchanged, and drafting itself doesn't change. Thanks to @Deesha08.

- HIP: AMD RDNA4 cards (gfx1201) take a tuning table of their own, which keeps gfx1100's bounds for now, so no kernel choice changes; `zig build hip-affine-tune -Dhip=true` times the MLX affine prompt tiles on a card to fill it (#1527). Thanks to @laudney.

- CUDA kernels take their shared helpers from one set of headers; every kernel compiles to the same code as before (#1440). Thanks to @jschmied.

- Qwen3.8-27B on Metal: a follow-up turn resumes from the state its conversation's last reply left in the server's first slot when the prompt cache holds nothing as far, so on a Mac whose cache cannot keep a long conversation's state (a 32 GB Mac) the next turn reads only its new tokens instead of its whole prompt (#1197). Where the cache cannot keep a whole context, a turn whose template drops the last reply's reasoning goes back to that slot's state at the last prompt's history end, which the server keeps in one extra buffer. The first prompt chunk stays in the ordinary cache even when its background warm pass steps aside, so an interleaved conversation can still resume that checkpoint. Replies are the same tokens as a fresh prompt pass, and `TF_QWEN27_SLOT_RESUME=0` turns it off. Thanks to @RS91Dev.

- `--compact-at auto` on a context window smaller than its 16,384-token reserve reserves fifteen percent of the window instead, so a short request on `--context 8192` is no longer compacted and the memory note's budget fits inside the window (#1536). Larger windows keep the 16,384-token reserve. Thanks to @ppardus.

## 1.1.8

- Qwen3.5 and 3.6 on HIP (Linux): when a checkpoint shard can't be memory-mapped and is read into memory instead (for example on some network or FUSE mounts), releasing an uploaded layer no longer zeroes that copy. Before, it also zeroed neighbouring tensors not yet uploaded: 269 of 690 layer tensors on Qwen3.5-2B, so the model ran on wrong weights or the loader panicked at close. A malformed shard header is now refused by name. Loads that map their shards are byte-identical to before.

- Nemotron on CUDA counts the checkpoint's bytes for admission from the shard headers alone, without reading the weights. The estimate is unchanged, and with memory mapping off the count no longer reads each shard into memory.

- Tests: the CUDA kernel contract runs to completion in a ReleaseSafe build. Three test adapters did things a safe build stops on: freeing or copying memory wrongly, and walking two operands of different lengths together (#1428). Thanks to @Bizuayeu.

- The KV pool keeps its counts of free, kept and leased pages up to date as pages change hands, so an admission check no longer scans every page: about 55 µs at 262k pages before, now constant. Admission decisions and page order are unchanged, and on a GB10 with Nemotron's paged CUDA cache replies are the same tokens.

- API keys can be limited to some routes: in the `--api-key-file`, `app[inference]: KEY` reaches only model requests, `grafana[read]: KEY` only listings and metrics, and `ops[admin]: KEY` everything. A scoped key is refused with 403 before its body is read. Keys without brackets, from `--api-key` or `TENSORFOLD_API_KEY`, keep every route as before, and a file that gives one key two different scope sets is rejected. See [key scopes](docs/api.md#key-scopes).

- Opt-in admission limits for a shared server: `--max-inflight N` and `--max-inflight-per-key N` cap model requests in progress, overall or per key, and `--requests-per-second N` with `--request-burst N` limits how fast a key may start them. A refused request answers 429 with `Retry-After`. All four are off by default, and with none set every reply is byte-identical to before. See [admission](docs/api.md#admission).

- Loading an MLX affine checkpoint checks each projection's geometry before it is read, cut or uploaded (bits, group size, packed words, scales and biases shapes, extents), and refuses a malformed one by name. On HIP, a MoE checkpoint whose shared expert stores its tables in another dtype than the routed experts now converts each from its own dtype, where it used to read the wrong bytes or overrun its buffer. Every published checkpoint we load gives the same bytes as before.

- A streamed chat reply with tools now carries the same content as the whole reply: an unoffered or malformed tool call the whole reply keeps as text reaches the stream too, including around accepted calls and before later prose (#1365, #1429). A reply whose answer starts with whitespace sends its text when the reply ends, because only the final parse decides whether that whitespace stays. Inference tokens are unchanged. Thanks to @plotarmordev.

- On Linux, `/metrics` reports the server's resident memory: `tensorfold:process_resident_bytes` and its anonymous, file and shared parts, plus the kernel's lifetime peak, read from `/proc/self/status` at scrape time (#1422). On a GB10 the CPU and GPU share one memory pool, so host memory a rank adds counts against the same limit as the weights. Thanks to @nuk3s.

- Compaction reads a message's text parts as the chat template does, so a turn sent as an array of text parts is no longer treated as empty when the memory note and the kept span are chosen (#1406). Replies are unchanged. Thanks to @ppardus.

- Tests: the LoRA symlink cases skip on Windows when the account may not create symlinks (#1405). Thanks to @BobClawblaw.

- Speech: the speech lane is released as soon as the engine finishes a request, and before any error reply, so a client that sends one request after another no longer gets 503 "speech output capacity is full" for a reply it has already received in full (#1438). Thanks to @plotarmordev.

- CUDA servers with two or more ranks log, at startup, each GPU's peer-to-peer read and write status and PCIe path to the others, the driver, CUDA and NCCL versions, the P2P-related NCCL and CUDA settings in effect, and the transport NCCL chose. Nothing changes peer access or NCCL settings, nothing here can fail startup, and replies are unchanged; `TENSORFOLD_P2P_DIAGNOSTICS=0` turns the report off and `TENSORFOLD_P2P_PROBE` times a small all-gather.

- CI builds the release server and runs the release path check on it: for every pull request on Linux x86_64, and for every push to main on each platform, so a private path in a built binary fails CI instead of the release (#1472).

- With `--cortheon`, a turn sent as an array of parts (a vision turn) gives Cortheon its text parts joined, as the chat template reads them, so its checks see the turn's words and two different vision turns no longer share a key (#1469). Without `--cortheon` nothing changes. Thanks to @ppardus.

- Structured output: with `"grammar_budget": true` beside a grammar or a required tool call, each token is drawn so the reply can still finish the grammar within `max_tokens`, so a tool call is no longer cut off unparsed (#1473). It is off by default, where nothing changes; drafted, plain and concurrent replies stay equal with it on, and a grammar it cannot follow (token-level, budgeted, captured or left-recursive rules) is refused with HTTP 400. The first request with a new grammar explores it once, about 60 ms for one tool and 640 ms for twelve.

- `--loop-guard-stop` (opt-in, implies `--loop-guard`): when the reasoning-loop guard fires, the reply ends there instead of closing the reasoning and answering, so an agent no longer gets tool calls that repeat finished work (#1463). The reply keeps its reasoning and `tensorfold.loop` with `"stopped": true`, carries `finish_reason: "content_filter"` and an error with code `reasoning_loop` (`/v1/messages`: `stop_reason: "refusal"`), and the stream's lane is released at once. Without the flag nothing changes. Thanks to @kesslerio for the report.

- The prompt cache finds a conversation's kept state through an index kept longest first, instead of comparing the prompt with every kept state, so a conversation that keeps a state each turn no longer pays a full prefix compare per kept state on every lookup. Every resume, its position, ties and evictions are the same as before; on an M5 Ultra the Qwen3.8-27B cells give the same tokens at the same speed.

- On macOS, engines served through the shared lane host (Flash Next with `--parallel` above one, Qwen3.8-27B and GLM) watch the system's memory pressure (#1454); see [memory pressure](RUNBOOK.md#memory-pressure-on-a-shared-mac). At warning, a queued request starts only when no other stream runs and the prompt cache lets kept states go in its usual eviction order, one a round, down to half its budget (`TENSORFOLD_PRESSURE_CACHE_PERCENT`), writing each one to disk first with `--spill-gib`; at critical, new requests are refused with 503 and a message naming the pressure, while queued and running requests continue. Replies are the same tokens either way, and at normal pressure nothing changes; on an M5 Ultra the Qwen3.8-27B cells give the same tokens at the same speed. `TENSORFOLD_MEMORY_PRESSURE=0` turns it off.

- Flash Next on CUDA with NVFP4 experts loads them on several threads straight from the checkpoint's mapped planes, staged through the store's pinned buffer, so a server starts in about 83 s instead of about 200 s on a GB10 with `Qwen3.8-Flash-Next-FP4-Local` (#1368). Replies are the same tokens, and prompt and decode speed are unchanged or slightly faster. Thanks to @Arminova.

- GLM-5.3-Flash on CUDA can score a prompt chunk's DSA indexer in two kernels of its own with `TF_GLM_INDEX_CUDA=1` (opt-in; #1449, for #1430). They read the same MMA fragments and epilogue as the kernel they replace and give the same bytes: on a GB10 the kernel contract finds them byte-equal and stable across repeats, and replies are the same tokens. The first token of a cold prompt came 2% sooner at 131k tokens, 9% at 524k and 16% at 1M. Without the variable nothing changes. Thanks to @wojo.

- With `--spill-gib`, a state the prompt cache pushes out is written to disk by one I/O worker from its own staged copy, instead of on the engine thread, so decoding streams no longer pause for the write (#1453). A request waiting in the queue has its conversation's state read ahead from disk on another I/O thread while other streams decode, waiting for that state's write if it is still in flight (#1464; `TENSORFOLD_RESTORE_PREFETCH=0` turns the read-ahead off). On an M5 Ultra with Qwen3.8-27B, four streams of ~14k-token conversations through two RAM slots, returning conversations came back in 0.6-1.0 s instead of up to 21 s, the returning wave decoded at 149 tok/s instead of 61, and the longest pause between tokens fell from 499 to 417 ms; replies are the same tokens.

- With `--spill-gib`, conversations held only in RAM are written to disk when the server unloads for idleness, so the next turn after an idle unload resumes instead of starting over (#1471). On an M5 Ultra a 32k-token Nemotron conversation woke in 1.3 s instead of 4.9 s, with the same reply, and shutdown stays under half a second.

- Opt-in: `TENSORFOLD_PREFILL_BUDGET=N` bounds how many short-prompt rows go in beside decoding streams before their next round. Short prompts (up to 512 uncached rows) normally go in back to back, so a burst that arrives while streams decode pauses them for up to a lane count of 512-row prompts; with a budget, a fill visit ends once N rows have been filled while a stream could decode, and the decoders' round goes first. Prompts admitted together while nothing decodes still go in together, and a long prompt that has waited its turn is not starved by short arrivals. In the host tests, a decoder beside 24 queued 512-row prompts waits on at most four 128-row calls with a 512-row budget instead of sixteen. Unset or 0, the fill order is unchanged. On an M5 Ultra with Qwen3.8-27B, replies are the same tokens with the budget on or off, and throughput at 1 to 8 streams is unchanged.

- Tools: `tools/bench_cache.py` takes `--api-key-env NAME`, as the other benchmark clients do, so its probes can reach a server started with `--api-key`. The key is read from that variable alone and is never printed or written into a report; without the flag the probes send no key, as before (#1483). Thanks to @Maxrio9.

- LFM2.5-24B-A2B on Metal decodes several streams in shared rounds: each layer's short convolution and attention run once over all of a round's streams, in kernels bit-equal to the per-stream ones, and a verify's greedy rows take the GPU's pick of their logits (#1377). On an M5 Ultra with the 4-bit export, aggregate decode rose 20% at 4 streams, 34% at 8 and 31% at 16, and one stream about 2%; every reply is the same tokens as before, alone or beside others, and the exactness checks pass on the 4-, 6- and 8-bit exports. [The recipe](docs/recipes/lfm2.5-24b-a2b.md) has the author's own receipt, measured against an earlier main. Thanks to @BlivionIaG.

- Kernel contract: Nemotron's routed-expert Metal pipelines are checked from one row to 128 on the engine's route tables: the default window kernels against float64, and the rows2, rows4 and geometry pipelines bit-equal to them, with two planted controls (#1494). One known finding is recorded: a NaN dot in `tf_xup_w3` comes out as 0, as Metal's `max` returns the other operand.

- Tests: Gemma 4's E-series per-layer inputs have a host reference that equals MLX 0.32.4 bit for bit at one row, checked against MLX's own SHA-256 prints at the E4B's shapes (an M4 Max and an M5 Ultra give the same prints) (#1402). The E-series stays refused, and nothing served changes. Thanks to @Mirrdhyn.

- MOSS-Image-Base's 5B transformer runs on Metal as a test tool (`tf-moss-image`), from the released bf16 checkpoint as published, on cases `tools/zig/moss_image_case.py` makes with the publisher's own pipeline, which also encodes the prompt and decodes the image (#1457). It needs the M5's tensor units and refuses other GPUs, and nothing is served yet. On an M5 Ultra, a 1024x1024 case's worst step has a cosine of 0.9997982 against the publisher's torch bf16 pipeline, the same step run twice gives the same bytes, its 50 steps take 47.3 s, and the decoded picture is 31.9 dB PSNR from torch's. Its eleven kernels pass the kernel contract, with eight planted controls red. See [the recipe](docs/recipes/moss-image.md). Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA: the DFlash2 drafter's loader sizes its 4-bit scratch for the largest linear at the server's rank count. It held only the two-rank case's, so on one rank or three or more, loading the drafter at 4 bits (the default) wrote about 9.4 MB past its end (#1496). At two ranks it allocates the same bytes as before. Thanks to @BadAd84.
- Qwen3.6-35B-A3B on CUDA with `TF_QWEN_KV_PAGES` keeps each stream's MTP draft ring and state in that stream's pool pages instead of a fixed allocation per stream. A prompt filled in steps now opens its drafter after the target's first step, so MTP and DFlash2 drafts use the stream's pool lane, where before every stream past the first allocated a ring of its own (#1356). On a GB10 with Qwen3.8-27B served as by default, replies are the same tokens at the same speed. Thanks to @jschmied.

- Opt-in, per CUDA family: the prompt cache can keep the state where a new prompt parts from one it has already kept, so when a long document is sent again with a different question, the third and later questions resume after the document instead of prefilling it again (#1291). No family has it on yet (each turns it on after its own device check), so kept states, cached-token counts and replies are unchanged. Thanks to @paragontasx.

- `--learn-conversations` keeps Qwen3.8-27B's and Qwen3.6-35B-A3B's conversation states on disk on CUDA too, as it does Nemotron's, so a turn after a restart reads its state back where that is quicker than prefilling (#1358). Before, CUDA refused the flag for these models. Rows two states share are stored once, every piece read is checked against its hash, and `--learn-gib`, `--learn-daily-gib` and the free-disk floor apply. A state whose prompt holds images stays in RAM. Thanks to @jschmied and @gilby.

- `--learn-conversations` keeps Flash Next's conversation states on disk on CUDA too, so a turn after a restart reads its state back where that is quicker than prefilling (#1359). A state on disk holds everything its resume depends on: the attention and indexer rows, the DeltaNet states, the PLE tail, the n-gram history and, when the server drafts, the MTP head's rows; a state kept from a stream that did not draft stays in RAM. The flag is refused with `--tp`, since each rank keeps its own states. Thanks to @jschmied and @gilby.

- CUDA serves `--spill-gib` and `--checkpoint-slots` for Nemotron, Qwen3.8-27B, Qwen3.6-35B-A3B and Flash Next, as a Mac does (#1413): a state the prompt cache pushes out of RAM is staged on the engine thread, written to disk by an I/O thread, and read back when its conversation returns, after a restart too. `--checkpoint-slots N` sets how many states stay in RAM beside the store and needs `--spill-gib` or `--learn-conversations`. Other CUDA families refuse `--spill-gib` at startup, and without either flag nothing changes. See [conversations on disk](docs/api.md#conversations-on-disk). Thanks to @jschmied and @gilby.

## 1.1.7

- Flash Next on a Mac can leave its routed experts and n-gram tables in the checkpoint and read them from SSD with `--ssd-experts GIB` and `--ple-on-ssd`, so a checkpoint larger than the Mac's memory can be served (#1039, see [Exact Fluid Subgraph Residency](docs/recipes/fluid-subgraph-residency.md)). Neither is on by default. Replies are the same tokens as with everything in memory; a budget too small for one layer's experts refuses at startup instead of changing the model's settings. On an M5 Ultra the 6-bit MTP checkpoint, which does not fit in memory, serves with a 16 GiB expert budget; on an M3 Ultra with the 4-bit checkpoint, servers without the flags are unchanged in prefill and decode.

- Flash Next on Macs with `--parallel` above one take `--spill-gib` and `--checkpoint-slots` too (#1349): shared sessions write a state the prompt cache pushes out to disk and read it back when the conversation returns. `--learn` and `--learn-conversations` are still refused there. On an M3 Ultra with the 4-bit MTP checkpoint and 4 sessions, a returning 16k-token conversation that was pushed to disk starts its next turn after 0.9 s instead of 11.9 s for a fresh pass, with the same reply; decode without the flags is unchanged. Thanks to @gilby.

- The NVFP4 prompt GEMM gains a persistent 128x256 tile with a decoupled copy ring (#1350). It does the same arithmetic in the same order, so prompt tokens are unchanged. On a GB10, Qwen3.8-27B NVFP4 prefill rises 4.2% to 6.3% from 2k to 64k tokens; Nemotron and Flash Next NVFP4 are unchanged. Thanks to @jschmied.

- Qwen3.8-27B on CUDA with `TF_QWEN_KV_PAGES`: a stream on pages takes the same tensor-core attention as a whole window, so its reply beside other paged streams equals its reply alone (#1373; before, 6 to 8 of 12 replies differed on an RTX 5090). On a GB10, prefill and decode are unchanged. Thanks to @BobClawblaw.

- With `--prompt-precision int8` on CUDA, a prompt chunk that falls back to bf16 is counted and logged once, so a slow prefill can be told from a fallback (#1371). Thanks to @BobClawblaw.

- Gemma 4 E4B (preparation): the family config admits the E4B geometry and each backend refuses it by name until it computes it, and the tensor plan names the E4B's per-layer inputs, global value projections and shared layers, with mlx-lm's BF16 and 8-bit per-module overrides (#1400, #1401, part of #1222). Existing Gemma 4 models are unchanged. Thanks to @Mirrdhyn.

- Lanes: two opt-in hooks for the LFM2 drafter work (#1378, #1380, part of #1374): a target that reads held drafts on the device gets them without a host read-back, and a family may price copy windows from each stream's own copy history. Nothing sets either yet, so every model is unchanged. Thanks to @BlivionIaG.

- The kernel contract records nvcc 13.3's register and shared-memory limits for the 206 launches it compiles differently (#1397). Thanks to @BobClawblaw.

- A streamed tool call cut by `max_tokens` while an XML value's opening newline was still held no longer sends that framing newline as an extra `\n` in the argument; the stream now matches the whole reply (#1408, item 3 of #1396). Thanks to @Maxrio9.

- Qwen3.8-27B and Qwen3.5-MoE on CUDA apply `presence_penalty` and `frequency_penalty` (-2 to 2; 400 outside), which the server used to ignore silently, as the Qwen3.8 model card's thinking-off settings use (#1346). A drafted row is penalized exactly as the plain step at its position, so drafted replies equal undrafted ones; engines that don't apply them say so once in the log. On a GB10 with Qwen3.8-27B, requests without penalties give the same tokens as before, and prefill and decode are unchanged. Thanks to @BobClawblaw.

- A request's grammar compiles once: the lane thread builds its matcher from the HTTP thread's compiled handle instead of compiling the same text again under the compiler lock (#1362). Replies are unchanged; on M3 Ultras with Qwen3.8-27B, decode at 1 to 8 streams is unchanged. Thanks to @jschmied.

- The prompt cache keeps, for each entry, links to the entries that extend it, so choosing an eviction victim no longer compares every pair of entries (#1363). Choices are the same (a randomized test checks them against the old scans); in a 220-turn forked conversation with 200 slots, choosing a victim takes about 0.5 ms instead of 20 ms. Thanks to @jschmied.

- Flash Next CUDA NVFP4 next-chunk file hints are opt-in with `TF_FLASHNEXT_WARM_AHEAD=1`; unset or `0` leaves them off (#1292).

- Flash Next on Macs: concurrent chats share each round's work more fully (#1338, #1339, #1340, #1341, #1342, #1343). A shared round samples every sampled stream's draft and target rows in one dispatch, drafts every stream in one packed MTP pass, copies kept states in the verify command buffer, runs the sessions' recurrences in one verify without barriers between them, and prices a batched head's extra drafts as the deepest stream's steps. On an M3 Ultra with the 4-bit MTP checkpoint, decode across 2, 4 and 8 concurrent streams rises 6.9%, 8.8% and 11.8% (4.5% and 10.7% at 2 and 4 streams on an M5 Ultra); one stream and prefill are unchanged, and prompt tokens equal the previous build's. `FZ_VERIFY_OVERLAP=0`, `FZ_PRICE_BATCHED=0` and `FZ_KEYED_DRAFTS=0` restore the previous paths. Thanks to @gilby.

- Qwen4 dense (preparation, ahead of a released checkpoint): the native binary admits `qwen4` and `qwen4_text` configs on Metal and CUDA, sharing Flash Next's layer graph with a dense feed-forward, and refuses any geometry its kernels do not cover before allocating (#1244). Weights stay as stored (BF16, MLX affine, ModelOpt FP8 or NVFP4). Synthetic device gates (`zig build test-qwen4-metal`, `tf-cuda-test qwen4`) load nonzero checkpoints through the serving engine and match a binary64 reference with no tolerance; no real checkpoint, speed or memory fit is claimed yet. Existing models are unchanged.

## 1.1.6

- DeepSeek-V4.1 (experimental): a tool call in the model's spaced DSML spelling now comes back in `tool_calls`, streamed and whole, instead of in the reply's text, and a lone DSML opener inside a `<tool_call>` no longer crashes the parser; the `TF_DSV41_ASSETS` refusal names the file boot actually opens (`engram-token-map.bin`) (#1324).

- Host sampling with no rank cut (`top_k: 0`, `top_p: 1`) finds the sampled token by a keyed race over the candidates instead of sorting the whole vocabulary (#1337). The draw is the same: a host test compares it with the full sort over 483,840 sampler settings, ties and extreme values included, and on M3 Ultras with Qwen3.8-27B and Nemotron sampled replies equal the previous build's token for token. Thanks to @ajensenwaud.

- Dory on CUDA can keep its full-attention caches in pages of the core pool with `TENSORFOLD_DORY_KV_PAGES=1` (#1284); off by default. On a GB10 with Dory 1.0 4B NVFP4, pages give the same tokens as the contiguous cache, the shared window kernels compile to identical machine code, and the default path is unchanged. Thanks to @jschmied.

- GLM-5.3-Flash images: a chat's later turns no longer run the vision tower again for images the kept prompt state already holds (Metal), and the engine reads the vision tower of MLX conversions that name it `vision_tower.` with channels-last convolution kernels, which it used to refuse with `NoVisionTower`. On an M3 Ultra with the oQ4 checkpoint, a follow-up image turn's first token comes about 90 ms sooner (0.13 s instead of 0.22 s on the second turn), and every reply equals a fresh server's. `tools/image_cache_turns.py` measures multi-turn image chats' cached tokens, first-token times and replies against a served model.

- Drama speech: `POST /v1/audio/speech` takes per-request `temperature`, `top_p`, `top_k` (1 to 64) and an exact 64-bit `seed`, whole and streamed (#1277, fixing #1273), and accepts dialogue with speaker tags `<|speaker:0|>` through `<|speaker:15|>` (#1278, fixing #1274). A request without them sounds exactly as before: on an M3 Ultra with Drama 3, default requests give the same PCM as the previous build byte for byte, repeats and concurrent requests included. Thanks to @krunkosaurus.

- On Macs, `--spill-gib N` writes a conversation state that the prompt cache pushes out of memory to disk (under `~/.cache/tensorfold/spilled`, at most N GiB, least recently used first), and reads it back when the conversation returns; `--checkpoint-slots N` bounds how many states stay in memory (#840, from Python #68). Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash take both; neither is on by default. With one slot in memory and a second 16k-token conversation in between, a returning conversation's next turn starts after 2.6 s instead of 56 s with Qwen3.8-27B on an M3 Ultra (1.8 s instead of 31 s with GLM-5.3-Flash), with the same reply as a fresh pass. Thanks to @gilby.

- Requests that arrive together on a new shared prefix no longer each prefill it when prompts fill a chunk a step: a request whose prefix another prompt is still filling waits in the queue for that prompt's cut, then resumes it (#1321, fixing #1310). `TENSORFOLD_PREFIX_WAIT_MS` bounds the wait (60000 by default, 0 turns it off). On a GB10 with eight chat requests arriving together on a new 28k-token system prompt, the last first token comes after 31 s instead of 201 s with Qwen3.8-27B, and after 25 s instead of 146 s with Flash Next FP4. Prefill and decode speeds are unchanged on the GB10 and on an M3 Ultra, and every reply equals its run alone. Thanks to @wojo.

- DeepSeek-V4.1 (experimental native engine): `zig build dsv41-serve` installs runnable `tensorfold-dsv41` and `tf-dsv41` binaries on real CUDA images (#1325), and packs that store the router bias or the DSpark confidence head in F16 load them widened exactly to F32 (#1326). Thanks to @ecohash-co.

- CUDA on unified memory (GB10): the start-up budget counts the free pages the kernel parks on its per-CPU lists, which MemAvailable leaves out, so a start sized right after another process freed memory admits what actually fits (#1323, fixing #1311). Measured on a GB10 right after a 30B model freed its memory: about 690 MiB parked, still about 180 MiB 30 s later. Thanks to @wojo.

- GLM-5.3-Flash on CUDA takes KV pages from the core pool by default from two ranks, not only from three, and the plan funds the window (#1322, fixing #1313). At TP=2 on two GB10s with the NVFP4 checkpoint, tokens are identical; two streams serve 14% more tokens/s for chat and code, and prefill is flat to +17%. Thanks to @wojo.

- Spark-X2.5/2.6-4B also runs on Metal, from the bf16 release as published (#1320). On an M3 Ultra it prefills 2,840 tokens/s at 2k and decodes 69 tokens/s on one stream; repeats and concurrent streams equal their runs alone, and its tokens match the CUDA engine's on the same prompt. Thanks to @BobClawblaw.

- GLM-5.3: a tool call that `max_tokens` cuts comes back in `tool_calls` with `finish_reason: "length"`, streamed and whole, instead of leaking its `<tool_call>` markup into the reply's text (#1298; thanks @Boscoeuk for the report).

- `tensorfold plan MODEL [--memory-gb GIB] [--ram GB]...` says, before any download or weight load, the memory CUDA admission would grant and whether the checkpoint's weights fit each budget, and which setting would make them fit (#1319, from Python #281; thanks @akol1).

- `--name-priority ID=background` gives a served name or alias a background default: a request naming it without its own `priority` yields to foreground work (#1317, from Python #445).

- Qwen3.8-27B on Metal fills prompts a chunk at a time with the other streams' rounds between chunks, so streams already decoding keep going while a long prompt fills (#1303), and kept states reuse spare buffers with their save blits off the engine thread (#1304). On an M3 Ultra, with an 8.7k-token prompt arriving while two streams decode, the decoding streams' longest pause goes from 28.6 s to 0.47 s; the long prompt's first token comes 7.9% later (28.6 s to 30.9 s), and every reply is unchanged.

- Gemma 4 on CUDA with a drafter keeps its prompt-cache mark after the drafter absorbs a stepped prompt chunk, so a chat's next turn resumes instead of prefilling again: with Gemma 4 31B and its DFlash drafter on a GB10, a 30k-token chat's next turn starts after 3.6 s instead of 45 s, with the same reply (#1286).

- New family: Spark-X2.5/2.6-4B on CUDA (`spark2_5`), from MLX affine checkpoints converted by `tools/zig/spark25_convert.py`, on the shared CUDA operators with an exact GELU and its head gate under the kernel contract (#1297). On a GB10 with Spark-X2.6-4B at 8 bits it prefills 5,800 tokens/s at 2k and decodes 160 tokens/s on one stream; repeats, concurrent streams and resumed chats equal their runs alone. Thanks to @BobClawblaw.

- Metal: Qwen3.5, Nemotron, LFM2 and Gemma 4 admit their streams at load under the load limit: an unnamed `--parallel` is lowered to the count that fits, and a named one that does not fit is refused at startup instead of failing under load (#1302).

- Lane host: a burst of short prompts ends after a lane count of them while streams decode, short prompts are picked among themselves rather than behind an aged long one, and decode debt owed to streams that all ended is dropped (#1287). Tokens and speed are unchanged.

- Qwen3.5 on Metal can keep its streams' keys and values in pages of the core pool with `TF_QWEN35_METAL_KV_PAGES=1`, planned under the load limit at load; the paged kernels' arithmetic is the contiguous ones', and the default path is unchanged (#1294).

- Tests and builds: the f64 reference keeps signed zeros at interval endpoints, so x86_64 hosts accept an exact +0 (#1309, #1315); the memory HTTP test reads the fake server's port line without buffering past it (#1306, #1308); `zig build server-cpu` builds the CPU fake server and engine-less CLI through the shared build graph (#1305, #1314).

- `tensorfold pull` on macOS finishes a connection a signal interrupts instead of crashing (`ISCONN` after a retried connect).

## 1.1.5

- Flash Next on Macs without tensor units decodes faster with the same tokens: the hyper-connection act pair runs for windows of two rows and more, the HC down projection runs without staging or barriers at four outputs a threadgroup, rounds are gated on the GPU with a GPU-only event between them, drafts are gated at tau 0.4, the decode and draft argmaxes take two launches, and wide windows use grouped experts and exact tree windows. On an M3 Ultra with Qwen3.8 Flash Next MLX 4-bit MTP, the served sweep goes from 120.2 to 147.6 tokens/s on one stream (+22.7%), 129.7 to 155.3 at two (+19.8%), 143.8 to 167.0 at four (+16.2%) and 154.4 to 176.1 at eight (+14.1%); prefill is unchanged and every token is identical.

- Flash Next on CUDA with NVFP4 checkpoints prefills 24-29% faster with the same tokens: NVFP4 experts on prompt tiles with the decode form's sums (#1143), no zero fills the one-rank ModelOpt pass reads back (#1147), the hyper-connection normalize over 256-column slices and the dense mix a warp a 32-column group (#1164), and half tiles for decode calls whose 64-column grid leaves SMs idle (#1171). On a GB10 with Qwen3.8 Flash Next FP4-Local, prefill at 16k goes from 1,357 to 1,748 tokens/s and decode gains 1-2%. Attention caches are readable through a page table and the streams beside the first take KV pages from the core pool (#1169, #1170).

- GLM-5.3-Flash on Metal decodes faster with the same tokens by reading the weights once per decode window (#1130): on an M3 Ultra, +2.6% at one stream and +10.2%, +6.4% and +6.3% at two, four and eight.

- A follow-up that sends the same long document again with a new question, in one user message, resumes from a kept prompt state instead of prefilling the document again, on Flash Next CUDA and Qwen3.8-27B on Metal; the reply equals a fresh run's. With a 35k-token document, the follow-up's first token comes after 2.8 s instead of 25.7 s with Qwen3.8 Flash Next FP4-Local on a GB10, and after 9.0 s instead of 125.9 s with Qwen3.8-27B on an M3 Ultra (#1262).

- Drama speech on Metal reuses a catalog voice's reference prefill across requests on the same lane, so a request with the same voice prefills only its own text. Audio is byte-identical to an uncached request. On an M3 Ultra with Drama 3 and a catalog voice, the first audio byte of a streamed reply comes 90% sooner (15.6 s to 1.5 s over four texts) and whole replies take about half as long; the default voice and the first request with a voice are unchanged (#1237).

- A CUDA request cancelled during its prompt keeps the prefill it had completed in the prompt cache, so retrying the same prompt resumes from there instead of starting over; repeated cancellations add up, and an uncancelled request's path is unchanged. On a GB10 with Qwen3.8-27B, a request cancelled 2 s into a 32k prompt kept 1,792 tokens, and its retry's reply equalled an uncancelled run's (#1228). Thanks to @Sapphire-Rapids.

- Lane host: prompt steps share wall time with decoding streams, and the Qwen CUDA prompt pass runs a cut at a time, so a long prompt no longer stalls the streams already decoding; short prompts still go in whole (#1188).

- Flash Next on CUDA: a lone stream's copy window widens to 31 drafts after a copy that lands whole (#1252).

- Tokenizer calls start their scratch on the stack, recovering a small one-stream decode loss in 1.1.4 (#1248).

- experts3 CUDA has a split decode pair form (#1139); radio CUDA reuses one pinned pixel stage for every image (#1140).

- New family: Nemotron-Labs Dory 1.0 4B on CUDA (`dory`), served at 1 to 4 loops with kept prompt states, from ModelOpt W4A16 NVFP4 checkpoints (#1256-#1261). On a GB10 at 2 loops it decodes 44 tokens/s on one stream and 299 aggregate at eight, with exact repeats and resumed == fresh.

- Qwen3.8-27B on CUDA serves ModelOpt and compressed-tensors NVFP4/FP8 exports such as nvidia/Qwen3.8-27B-NVFP4, with bf16 activations against the stored weights (#1145), and ExLlamaV3 (EXL3) Qwen3.5-MoE checkpoints such as Ornith-1.5-122B (#1150). A checkpoint-math mode that would quantize activations is not included.

- GLM-5.3-Flash on CUDA loads nvidia/GLM-5.3-Flash-FP4-Local as stored (#1050), takes its streams' KV pages from the core pool with kept prompt states sized by their position (#1163), and puts the engine's own sequence on pages too (#1211). Tokens and speed at TP=2 are unchanged.

- Gemma 4 runs on Macs before the M5, with its dense projections on the row path; the first token comes from the last prompt row.

- Drama 3 on Metal reads the pruned NVFP4 checkpoint's packed E2M1 experts with their block-16 E4M3 and F32 global scales as stored, without requantizing or expanding them, and routes over the experts it keeps. Opt-in semantic classifier-free guidance (`--cfg-gamma`, `--cfg-allow-request-gamma`, `--cfg-force-guided`, `--cfg-batched`) keeps a conditional and an unconditional backbone state over shared weights; admission counts the extra state, and without it the default and catalog voices' audio is byte-identical to before (#1268). CUDA guidance is not part of this change. Thanks to @jerryfane.

- Qwen3.8-27B on CUDA: the streams beside the first take KV pages from the core pool (`TF_QWEN_KV_PAGES`), with flat batches keeping the contiguous tensor-core attention; tokens and speed are unchanged (#1170).

- GLM-5.3-Flash on CUDA: rank 0's NCCL id goes over the ranks' own lines, so a /32 ring's followers bootstrap (#1178); the RoCE transport serves 2 to 16 ranks (#1209); a request waits in the queue when the shared context pool is momentarily full instead of failing (#1263).

- Gemma 4 on CUDA: admission counts the vision workspace and the drafter, a failed start frees all its buffers, and a malformed DFlash config is refused instead of crashing (#1245).

- LFM2 tool calls: arguments take the type the schema names, the JSON list form is parsed, each call streams as soon as it ends, and required or named calls work through a grammar (#1265).

- Drama voice catalogs can carry a description, listed by `/v1/voices` (#1270); the docs explain why Drama 3 needs the silence guard, with a starting configuration (#1276).

- Server: a tool call that `max_tokens` cuts is returned in `tool_calls` with `finish_reason: "length"` in non-streamed replies too, as it already streamed (#1238, #1299); `return_token_ids` puts the reply's token ids in the response's `tensorfold` block, the same tokens `token_sha` hashes (#1290); GLM-5.3's chat template receives `clear_thinking` from `TF_GLM_CLEAR_THINKING` or the request, so a checkpoint whose template cleared earlier reasoning by default keeps it and reuses those turns' prefill (#1300).

- `--prompt-precision int8` (opt-in): a prompt chunk with a non-finite input now falls back to bf16 as intended; in 1.1.4 the quantizer never raised its fallback flag.

- The CUDA kernel contract's gates pass on a GB10 again (all 338 registered kernels pass gates 1-4 and all 92 planted controls are caught); its resource-limit check still reports 52 problems in Qwen3.5 lane kernels' records (stale or missing register counts), being completed.

- Tensor-parallel ranks join their failure hooks before releasing the hooks' owners, fixing a rare crash at shutdown after a rank fails.

- CUDA builds on Windows with MSVC as the host compiler again: explicit kernel instantiations spell their definitions' `__restrict__` (#1296).

- Desktop app: an agent run whose question passes its deadline stops before another tool-enabled model call.

## 1.1.4

- Qwen3.8-27B on CUDA has a new default prompt and decode recipe: prompts run in 4,096-row chunks with tensor-core attention and a chained delta rule, decode attention runs on tensor cores for bf16 and fp8 caches, and DFlash2 verify rounds take less time. On a GB10, cold prefill goes from 834 to 1,281 tokens/s at 2k (+54%), 612 to 1,266 at 8k (+107%), 326 to 1,165 at 32k (+258%) and 203 to 1,045 at 64k (+416%), and the decode sweep gains 1.8% to 2.2% at 1 to 8 streams. Quality equals the previous recipe's, 27 of 40 exact cases on both. The prompt arithmetic changed, so replies can differ in bits from 1.1.3; every stream still equals its run alone, a resumed prompt equals a fresh one, and a reply's tokens are always the target's picks. A query-to-KV head ratio or window the kernels do not take is refused at admission, before anything is allocated (#1079, #1080, #1168). Thanks to @BobClawblaw.

- `--prompt-precision int8` opts Qwen3.8-27B on CUDA into int8 prompt matmuls for its MLX affine 4-bit projections, with one scale for each 64-input group and exact int32 dots. bf16 stays the default. With it set, every prompt row takes int8, a group with a non-finite activation or a scale overflow recomputes its chunk in bf16, and decode is unchanged; the quantized inputs take 76.5 MiB of device memory only when it is on, and other families refuse the flag by name. On an RTX 5090 the contributor measured a cold 35,746-token prompt at 7.85 s instead of 10.7 s (#1176). Thanks to @BobClawblaw.

- Gemma 4 12B and 31B run on the native CUDA engine, from MLX affine checkpoints at 2 to 8 bits, on the shared CUDA operators with decode forwards under CUDA graphs (`TENSORFOLD_GEMMA4_GRAPHS=0` keeps them eager). `--drafter` takes the 12B's MTP assistant (google/gemma-4-12B-it-assistant) or z-lab's DFlash drafter for the 31B (z-lab/gemma-4-31B-it-DFlash), and drafted, concurrent and resumed replies equal plain ones. On a GB10, the 12B at MLX 4-bit prefills 2,560 tokens/s at 2k and decodes 37 tokens/s on one stream, and its assistant takes greedy chat from 30 to 67 tokens/s on one stream (2.2x). The 31B prefills 1,020, 938 and 725 tokens/s at 2k, 8k and 32k, and z-lab's DFlash drafter takes greedy chat from 12.6 to 29.9 tokens/s on one stream (2.4x) (#1174, #1181, #1182, #1184, #1185). Thanks to @jschmied.

- With `--vision`, Gemma 4 12B on CUDA reads images through its image embedder and the 31B through its 27-layer image tower. Their GB10 image cells have not been run yet (#1183, #1186). Shared CUDA window attention takes head dimensions 256 and 512, any GQA ratio up to 16 and a row's last key, as these models need (#1123, #1124). Thanks to @jschmied.

- Flash Next on CUDA verifies the drafted windows of several streams in one shared pass, each row's bits those of its lone pass, and a shared round's greedy streams draft their MTP heads together. On a GB10 the served sweep gains 35%, 75% and 116% at 2, 4 and 8 streams, with tokens unchanged. Sampled streams, trees and media keep drafting one stream at a time; `TF_FLASHNEXT_BATCH_HEADS=0` restores that for every stream (#1069, #1155). Thanks to @Mirrdhyn and @jschmied.

- Flash Next on CUDA runs a lone stream's prompt DeltaNet block in one kernel a value head for passes of 64 rows or more, with the same bytes: on a GB10 the block takes 1.547 ms instead of 1.907 ms at 1,536 rows, and `TF_FLASHNEXT_GDN_FUSED=0` keeps the three launches (#1217). Its PLE gather keeps a parked worker pool instead of starting threads on every call, so a 4,096-item gather takes 0.96 ms instead of 10.8 ms with the same output bytes (#1195). Thanks to @jschmied.

- Drama 3 on CUDA can prefill bounded row chunks in each shared round. The default stays one row a chunk and its audio is byte-identical to before; `TF_DRAMA_PREFILL_ROWS` (1 through 1024) and the generation tool's `--max-rows` opt in to N-row chunks. On a GB10, 128-row chunks bring the first audio from 18.2 s to 0.76 s and the whole utterance from 47.5 s to 30.2 s. Batched projections and attention can change rounding relative to single-row prefill; oracle checks now compare the selected prompt chunks at their reference-row offsets (#1120). Thanks to @plotarmordev.

- Qwen on CUDA launches attention partials with rows fastest in the grid, so a window's rows share each chunk's keys and values in L2 instead of each reading them from memory. Each block's work is unchanged, so the bits are too (#1219). Thanks to @jschmied.

- Qwen3.5-family models on CUDA run the decode projections of one input in one segmented split-K launch, each output with the bits of its own projection; GB10 keeps one launch a projection (#1138). Thanks to @CanadaApollo6.

- The Qwen CUDA window-cost table times each width several times and keeps the fastest run, and a kept table is spot-checked at start and measured again when it has drifted, so one noisy start no longer sets every later start's speed (#1173). Thanks to @jschmied for the report.

- Nemotron's RADIO vision tower on CUDA runs each bias site's bias and pointwise steps in one launch, with the same output bytes (#1141). Thanks to @plotarmordev.

- GLM-5.3 on Metal scores two keys a thread in the sparse indexer's scan and reads the query once for the block: a 16,384-key scan for 16 rows takes 0.14 ms instead of 1.59 ms. The scores are the same bits, so the top-k picks the same keys in the same order (#1054). Thanks to @Chris9121 for the report.

- GLM-5.3-Flash on one Mac moves its draft acceptance estimates at the 0.08 rate two Macs use, so a short run of missed drafts no longer turns a stream to plain rounds; replies do not change (#1131). Thanks to @harrisonfriia.

- Nemotron-H MLX 4-bit runs on the native HIP backend, on one GPU and with tensor parallelism: MTP drafts, per-row Mamba snapshots, the prompt cache, a lone stream's rounds replayed from graphs every rank agreed to, and fused decode launches with the bits of the launches they replace. The kernel contract runs on HIP, and HIP refuses `--kv-cache fp8`, and a family's unsupported `--slide` or `--mtp-confidence`, by name before loading. Qwen on HIP polls a cancel inside long prompt chunks. HIP builds only with `-Dhip=true`; other backends' artifacts are unchanged (#1082 to #1103). Thanks to @BlivionIaG.

- `--idle-unload SECONDS` closes the engine after that many idle seconds, freeing the model's memory, and the next request reloads it through the same open the server started with. Health, metrics and status keep answering while it is unloaded, a failed reload returns 503 with Retry-After and stays retryable, and ranked GLM CUDA engines refuse the flag. It is off by default (#1172). Thanks to @heitke, and to @mikog8tor for the request.

- `serve --allowed-controls LIST` opts into stripping unlisted bracketed speech controls before input validation and tokenization. Omission preserves the input unchanged; see [speech controls](docs/speech-controls.md) for the open-vocabulary name grammar and malformed-input policy (#1152). Thanks to @plotarmordev.

- Native Drama speech can opt into `--silence-floor-dbfs` and `--silence-seconds` to keep audio through a sustained silent tail and finish as `silence`, including an HTTP finish header or stream trailer. The default is off (#1157). Thanks to @plotarmordev.

- Native Drama speech can opt into `--silence-onset-s` with `--silence-onset-voiced-s` to end a synthesis as `silence` once that many seconds run silent while it has voiced less than the given minimum. Both are off unless given together, and need the silence guard (#1158). Thanks to @plotarmordev.

- Native Drama speech can opt into `--silence-mid-s` (below `--silence-seconds`) with an explicit `--silence-mid-min-voiced-s` to finish as `silence` when end of speech falls in a long silent run after enough voiced audio. Configured whole replies carry the decimal `X-Silence-Mid-Trips` count, including zero; streams and errors omit it. The default is off (#1159). Thanks to @plotarmordev.

- `serve --silence-redraws N` opts into drawing a whole speech reply the silence guard ended again, as seed salt + k, while `--silence-redraw-budget-s` and the request's `X-Deadline-S` allow; `--silence-redraw-controls LIST` filters redrawn input with the allowlist rules. Streams are never redrawn and the default is off; see [speech redraws](docs/speech-redraws.md). Enabled speech redraws report admitted redraws in `X-Silence-Redraws`, including zero on streams and errors, validate stream deadlines, and wait out a busy engine only until the latest admissible redraw start (#1160). Thanks to @plotarmordev.

- `serve --short-reply-ratio R --short-reply-chars-per-s CPS` also redraws a whole speech reply of 200 characters or more that finished `stop` with less than R × characters / CPS seconds of audio. Neither flag has a default, each needs the other, and CPS is calibrated on the served voice; see [speech redraws](docs/speech-redraws.md) (#1161). Thanks to @plotarmordev.

- `serve --register-redraw-st ST --register-redraw-high PERCENT --register-high-hz HZ` opts into drawing a whole speech reply once more when a phrase after the first opens ST semitones above the median of the other phrase openings with PERCENT of its voiced frames above HZ, and sends the take with the smaller jump. The flags have no defaults and are set together; see [speech redraws](docs/speech-redraws.md#register) to calibrate them on your voice. Configured whole speech replies report latched register trips and admitted register redraws in `X-Register-Trip` and `X-Register-Redraws`, including zero; register retries are excluded from silence retry counts. Register selection retains ties and silence finishes, permits a smaller-jump length finish, and permits unmeasured redraws only with the silence guard enabled. Register redraws that trip silence reenter the remaining silence retry pipeline before take selection, preserving the held audio and separate admission counts (#1162). Thanks to @plotarmordev.

- Drama 3 serving accepts `--max-frames` to bound synthesis frames, preserving the stock cap when omitted (#1134). Thanks to @plotarmordev.

- Drama speech serving accepts opt-in attested voice catalogs with `--voices`, `--default-voice` and `GET /v1/voices`, using the family's reference prompt builder. Catalog loading honors the parser's inclusive file-size bound and reports startup refusal reasons (#1135). Thanks to @plotarmordev.

- `drama3-voice` writes an attested voice catalog file from reference WAVs and transcripts, with codes from `drama3-generate --encode`, and refuses a file without `--source-kind` and `--source-note` (#1153). Thanks to @plotarmordev.

- `POST /v1/decisions` is served by Flash Next on one CUDA GPU, scoring labels from the prompt's last row on the engine thread between rounds; ranked Flash Next refuses it (#1154). Thanks to @Mirrdhyn.

- The Qwen3.5 vision tower on CUDA also loads checkpoints converted straight from Hugging Face, under `model.visual.*` names; MLX checkpoints load as before (#1151). Thanks to @MiaAI-Lab.

- Flash Next admits a checkpoint whose index names shards in a folder inside the model folder, as nvidia/Qwen3.8-Flash-Next-FP4-Local does; `..`, absolute and hidden names are still refused (#1221). Thanks to @paragontasx.

- A managed `tensorfold benchmark` run takes `--kv-cache bf16|fp8` and passes it to the server it starts, and the receipt names the format; an attached run records none and refuses the flag. bf16 stays the default (#983). Thanks to @BobClawblaw for the report.

- A sticky CUDA context fault, such as an illegal address, now marks the engine unhealthy, so `/health` returns 503 instead of the server looking ready while every request fails. A CUDA graph that the driver refuses to instantiate (error 800) runs its work eagerly instead of leaving the engine spinning (#1116, #1216). Flash Next on CUDA keeps every destination of a queued write alive until the write completes when a later allocation is refused (#1116). Thanks to @Idoo689 and @tonghuaxuan2016-dot for the reports.

- A stream released between rounds retires the draw it had queued, so GLM's ring of draws no longer fills after 64 completed or cancelled cold requests and fails the next concurrent request with HandleOutOfStep (#1218). Thanks to @johncarterlives for the report.

- The tokenizer and chat template keep their scratch on their own allocators instead of the request's, so a long chat no longer keeps every encode's scratch until the reply ends; a kept-alive connection holds at most 1 MiB of its arena between requests, and a disk state whose file is missing no longer evicts kept states before the read fails (#1229, #1230, #1231, #1232). Thanks to @wojo.

- Drama 3 on Metal refuses a load that does not fit before it reads any weights, against the 70%-of-RAM ceiling GLM and Flash Next use; `DRAMA_LOAD_LIMIT_GB` sets it up to the GPU's working set (#1166). Thanks to @BobClawblaw for the report.

- Drama3 CUDA replay waits for poison fills to finish before reset, prefill or decode reuses the buffers (#1119). Thanks to @plotarmordev.

- Nemotron on Metal sizes its Mamba pool to the active streams and budgets the prompt cache from the memory it has actually wired, and a refused queue or verify gives its Mamba slot back to the pool (#1111). Thanks to @jishnuvenugopal.

- Qwen on CUDA serves `TF_DRAFT_NODES` above 15 instead of failing every request, and a cancel or the server's halt stops a prompt pass between chunks: on an RTX 5090, SIGTERM 15 s into a 75,616-token prompt exits after 23 s instead of 134 s (#1078). Thanks to @BobClawblaw.

- Slide learning counts kept lessons only, so a lesson the learner gave up on no longer changes which checks later lessons are fitted on (#1029). Thanks to @ThinkOffApp.

- The experimental DeepSeek-V4.1 engine renders chat for checkpoints without a Jinja template through its native prompt renderer and returns HTTP 400 for template refusals, and it plans four-rank prefill with whole-block expert and vocabulary shares. No release binary serves DeepSeek checkpoints until whole-model gate #827 passes (#1202, #1205, #1206, #1208). Thanks to @flashosophy for the reports.

- `tensorfold-native` builds on Windows with nvcc and cl.exe again: kernel instantiations repeat their `__restrict__` qualifiers, and environment writes go through one shim (#1213). Thanks to @wesley4546.

- The app does not offer a checkpoint whose geometry the engine refuses (#884), and its update feed and download accept a TUN proxy's 198.18.0.0/15 placeholder answers, as Hub checks already did (#1037). Google sign-in accepts Google's `iss` callback parameter, and the setup panel shows why a sign-in failed. Thanks to @Gogo6969 and @samwang0041-star for the reports.

- Docs: a native GLM-5.3-Flash CUDA page for its ranks, linked from the pages that said it had no CUDA backend (#1224). Thanks to @Bizuayeu.

## 1.1.3

- Flash Next image chats that add another image resume from their cached prompt instead of processing it again: image streams sit in the standard frame, and positioned pooling reads the image's three position axes. Malformed image spans are refused before anything is allocated (#1200). Thanks to @sethforprivacy.

- With `parallel_tool_calls: false`, a call to a tool the request did not offer, or a malformed call, comes back as text in `content` instead of being dropped, and it does not use up the one allowed call (#1207). Thanks to @tpischke.

- The reasoning split ends at the model's own close token, so a `</think>` that the reply quotes as text no longer ends `reasoning_content` early (#1180). Thanks to @ahinore.

- A checkpoint index may name shards in a folder inside the model folder, as nvidia/Qwen3.8-Flash-Next-FP4-Local does; `..` and absolute names are still refused (#1179, #1187). Thanks to @Bizuayeu and @jschmied.

- The tokenizer reads possessive quantifiers in pre-tokenizer patterns, as Ling's pattern uses them (#1132). Thanks to @chaog992.

- Nemotron's CUDA vision path encodes each image in a request once (#1104). Thanks to @plotarmordev.

- A halt during a single stream's prompt pass fails that request with its reason (#1133). Thanks to @chaog992.

- Tensor parallelism parses the runner's command before it takes any resource, and keeps RDMA verbs load failures in its HCA diagnostics (#1126, #1127). Thanks to @jayleaton and @cwschroeder.

- `--vision-image-tokens` accepts explicit image budgets up to 262,144 tokens again (#1198). The server checks its JPEG and WebP decoders against the pinned versions, warns at startup and reports the problem in its diagnostics when one is unusable, such as a newer Homebrew jpeg-turbo, and still serves PNG and text (#1199). Thanks to @sethforprivacy.

- A speech request that produces no audio gets an empty reply instead of HTTP 500 (#1167), and `-Dnvcc` and the tensor-parallel build options are declared for every target, so a macOS build accepts them (#1165). Thanks to @BobClawblaw.

- Greedy and top-k sampling no longer sort the whole vocabulary: greedy takes one pass, and a top-k of up to half the row uses a bounded heap that picks the same tokens as the full sort.

- The Windows target builds from source again (timespec, sockets and the idle nap) (#1193). Thanks to @cshintov.

- The Engram NFKD table's generator is committed beside the table, and CI checks the table on the pinned Unicode version (#1148). Thanks to @akol1.

- Structured output on servers built from source: `zig build grammar` installs libtfgrammar beside the native server on every OS (on Linux it went to `lib/`, where the server does not look), and a server without it says so once at startup, naming the fix. Docs: what `--parallel` caps, the startup line that reports how many streams the engine took, and `/health`'s live counts.

- Docs: what a run past two ranks reports (#1201, thanks to @flashosophy), the 27B recipe's native CUDA backend and the formats it reads (#1146, thanks to @jschmied), a GPU clock cap for GB10s in the runbook (#1110, thanks to @Bizuayeu), and the tensor-parallel fabric's RoCE attribution (#1128, thanks to @jayleaton).

## 1.1.2

- Chat prompts keep request text out of the added vocabulary: a control-token spelling in a message, tool definition, tool result, reasoning field or decision label is encoded as ordinary text, while chat templates still see the real text. A request whose text would still encode to an added-token id is refused instead, explicit `--vision` refuses to start when an image marker is not an added token, and LFM2's automatic image input turns off with a warning rather than failing the load (#1117). Thanks to @Acermax.

- Tool parameters whose schema is a union (`oneOf`, `anyOf`, `allOf` or a type list) or a local `$ref` are decoded as JSON when the schema takes a non-string value, streamed and not; text that is not JSON keeps what the model wrote (#1121). Thanks to @aartiles.

- Share Flash Next's existing proposal table and exact stored rows without changing its default IDs or packs.

- Prepare exact stored proposal head rows and shared scoring views without changing family defaults or precision.

- Prepare optional shared proposal routing for native and external draft heads, with full or absorb-only fallback.

- The optional 27B Neural Engine share uses a measured 32 MiB private-overhead price and reserves its full size in the prompt-cache budget, including cold builds (#643). Thanks to @RS91Dev.

- Shared draft rounds offer one deeper row every eighth round when the row cap permits, retaining normal pricing and trimming (#1059). Thanks to @plotarmordev.

- Nemotron tensor parallelism shares Flash Next's NCCL 2.30.0 minimum, refusing older loaded libraries before rank setup (#1060). Thanks to @plotarmordev.

- Linux checkpoint hashing reads runtime SHA2 capabilities through libc when libc owns process startup.

- Streaming research waits for the HTTP response head before sending chat, Messages or Responses keepalives.

- Plain Qwen3.8-27B Metal prompt caching can copy up to four interior DeltaNet marks without separate prompt calls, within the memory bound (#548, #851). Thanks to @jschmied.

- Streaming research replies keep late context-length refusals on the stream while retaining pre-token keepalives (#912). Thanks to @cwschroeder and @akol1.

- Shared CUDA sliding-window attention uses bounded split launches, with sigmoid-routing and dense-row contract fixtures (#798). Thanks to @jschmied.

- Shared CUDA tree and DFlash block attention have exact-replay launch contracts and bounded resource records (#746). Thanks to @jschmied.

- An opt-in GLM CUDA FP8 latent-cache implementation is prepared behind --kv-cache fp8. BF16 remains the default; native quality and device qualification are pending.

- GLM CUDA prompt diagnostics under TF_GLM_PROF report per-rank chunk stages, pieced transport phases and event waits. Timing is diagnostic; context ownership is unchanged.

- Shared serving and prompt scheduling have an embedding request contract with float/base64 output and declared MRL dimensions (#1035). Native EmbeddingGemma-2 loading and device qualification remain pending. Thanks to @jschmied for the RFC.

- On the 27B CUDA path, TF_TIMING reports offered and kept rows, capture bucket and forward time for each verification frame.

- Checkpoint hashing uses a bounded file pool and runtime SHA acceleration, preserving digest identities and atomic cache publication.

- Qwen3.8-27B on CUDA sizes recurrent verification scratch by its live windows and keeps it between rounds, freeing it when the engine goes idle or a new size would pass what its live caches budget, retaining fp32 state and exact rollback.

- Qwen3.8-27B on CUDA can prefer verified context copies over neural proposals through the shared lane core. Copy rounds keep the drafter's committed target rows current and resume neural drafting after rejection.

- Flash Next can reuse precise rotary values across target layers and MTP calls on tensor-unit Metal devices. Admission keeps the direct path when the optional table does not fit.

- Cluster checkpoint headers use the core safetensors parser and validate tensor ranges against the actual file length.

- HTTP serving closes unfinished replies, reports token staging allocation failures, releases SSE frame storage after each write, and shares one public address policy between media and web fetches.

- Mac source build instructions name full Xcode and its Metal Toolchain component, and the build example uses the package manifest's version (#1049). Thanks to @akol1.

- HTTP serving bounds total request-head and body reads, caps open connections at 128, and returns 503 with Retry-After when full. Inference and streamed replies keep their existing timing policy.

- Living Weights implementation and safety work is already in the 1.1.1 tree. Its model, retention and save/restart qualification remains pending; the #1029 lesson-counter repair is excluded and remains held.

- Flash Next on Metal checks its weights, startup scratch and requested storage against the RAM/GPU-bounded load ceiling before loading (#1039). Thanks to @hudsonwa.

- Qwen on CUDA keeps DFlash and MTP proposal and live context projections on native arithmetic regardless of shared frame size, so a stream's drafts do not depend on which streams share its rounds. On GB10 a shared frame's rows go through one launch of 32-, 64- or 128-row verify tiles, each row with the one-row decode's bits, and the target's wider verify frames take the same tiles. Prompt ingestion retains its historical arithmetic.

- Qwen on single-GPU HIP polls cancellation inside prompt chunks, releasing cancelled work at layer boundaries (#1028). Thanks to @ThinkOffApp.

- Metal serving keeps weights, stream state and draft, image and speech working buffers resident between requests within the memory bound. GLM enables the shared set by default; `GLM_RESIDENCY=0` turns it off.

- Flash Next on Metal fills response prompts through the shared lane host, with at most 32 prompt rows per choice beside a decoder. A long prompt started alone can hand unfinished work to the host when another request arrives, retaining its session and MTP lookahead (#1032). Thanks to @tpischke.

- Qwen3.8-27B on M1 to M4 takes prompt chunks through the M5's prompt attention, on simdgroup matrices: on an M3 Ultra a cold 32,768-token prompt runs at 269 tokens/s instead of 176, and 8,192 tokens at 295 instead of 251. Each prompt row used to read every key alone through the decode tail kernel. A row's bits still never depend on how its prompt is cut, its error against float64 stays at bf16's half step, and decoded rows are unchanged (#918). Thanks to @astro-15-alive.

- Flash Next on CUDA takes prompt rows through factored tiles: dense matmuls, routed experts, hyper-connection read-out, router logits, the recurrence at two threads a state row, indexer scores and 1,024-row attention launches, each bit-equal to the 1.1.0 kernel it replaces and registered with the kernel contract. The tiles run only where native glue owns every operation they replace, and `TF_FLASHNEXT_CHUNK` takes 1 to 16,384 rows, refusing anything else before loading; CUDA startup reports the chunk actually loaded (#1046). Thanks to @Mirrdhyn.

- Flash Next on CUDA serves structured output and required tool calls: the grammar masks the first draw and every draw in a verification window (#1062). Thanks to @Mirrdhyn.

- `--thinking-reserve N` keeps `max_tokens` for the answer when thinking is on: lane engines allow up to N more tokens for reasoning, within the context window, and end the reply when the answer reaches `max_tokens`. It is off by default, and other engines say at startup that it is not applied (#1064). Thanks to @BobClawblaw.

- `--loop-guard` also closes reasoning that repeats a long passage verbatim (a whole period and at least 1,024 tokens), not only short cycles. It still acts only while the think block is open, and reserves its index before tokens are published (#1075). Thanks to @BobClawblaw.

- With `--vision`, startup warns when the chat template renders an image part without an image placeholder, naming `--chat-template`, and an image request whose template writes none says so rather than reading as an engine failure (#1076). Thanks to @BobClawblaw.

- For stored bf16 `eh_proj` weights, GLM-5.3-Flash on Metal runs the MTP draft head's prompt-side `eh_proj` on a tensor-unit tile kernel by default; if its pipeline cannot build, it warns once and uses the scalar path, and `GLM_EHPROJ_NAX=0` selects the scalar path. Quantized `eh_proj` weights keep their quantized path (#1066). Thanks to @EugeneClaw.

- GLM tensor parallelism on CUDA lets waiting ranks sleep between requests instead of polling at full load: rank 0 sends an idle step when its last stream ends and wakes them before its next step, and a rank that fails while the others sleep still stops them (#1053). Thanks to @Bizuayeu.

- On M1, quantized matmul tiles covering 16 rows use at most four simdgroups when the grid has at least 512 groups and the K-split count is at most 16; partial sums keep their fixed reduction order, so results are unchanged (#1055). Thanks to @mrv777.

- Nemotron on CUDA runs the RADIO vision tower once per image prompt instead of twice (#1057), and shared windows of several sequences on one GPU run the latent shared expert on its side stream again, with tensor-parallel runs keeping the main stream (#1058). Thanks to @plotarmordev.

- Qwen3.5-family MoE models on CUDA route only a captured bucket's live rows through the experts: padding rows no longer reach the router, top-k, plan or combine, so their experts' weights are not read (#1047). Thanks to @jschmied.

- Shared CUDA operators gain MLX's bf16 rounding steps, ready for families to adopt: residual tails with an optional branch norm and layer scalar (#1056), GeGLU and rounded SwiGLU rows (#1068), affine embedding rows at 2 to 6 and 8 bits with a bf16 scale (#1070), and q/k rows to head dimension 512 with a unit V norm (#1071). Each is registered with the kernel contract, and existing kernels are unchanged. Thanks to @jschmied.

- The `ck_lane` kernel-contract fixture sizes its zero buffer for the input rows as well as the weights, fixing a panic in Debug and ReleaseSafe contract builds at 129-row shapes (#1073). Thanks to @jschmied.

- ROCm benchmark receipts name the GPU, read from rocminfo under HIP's device-visibility rules, and the CPU. An attached server can attest the checkpoint revision, GPU identity and receipt backend through a valid benchmark manifest; without one, the attached run stays unranked. Managed runs, inspect and publish say which facts the board ranks by a receipt lacks, before any upload. ROCm board publication remains disabled (#1043). Thanks to @ThinkOffApp.

- HIP refuses `--drafter` before loading, since it does not run a DFlash2 drafter yet; the refusal leaves the engine's native drafting settings unchanged. A managed ROCm run of `tensorfold benchmark` refuses a named external `--drafter` and records none; an attached run does not configure the server's drafter (#1044). Thanks to @ThinkOffApp.

- `tensorfold benchmark` keeps each attempt's draft counts (verify rounds, drafted and accepted tokens) in a local file beside the receipt, and reports no totals rather than overflowing when a sum would pass 64 bits; the published receipt is unchanged (#1045). Thanks to @ThinkOffApp.

- The Flash Next CUDA recipe adds single-GB10 measurements of the ModelOpt FP4-Local checkpoint, labelled with the earlier build they ran on (#1042). Thanks to @balancedscorpion and @akol1.

- Windows host builds and tests build again: dynamic libraries, clocks, environment reads and socket options go through the portable system layer, Flash Next's rank wire refuses on Windows, and POSIX-only tests skip there, while Linux and macOS run what they did (#1034). Thanks to @jayleaton.

- The session prefix store reserves its free lists before publishing a slot, so removal and rollback no longer allocate, with the two allocation-failure tests from #637. Thanks to @jayleaton.

- HTTP serving consumes and validates GET and DELETE bodies before routing, so a body cannot become a later request, refuses incomplete or malformed request heads and folded header lines, and bounds all chunk framing together. An API-key file that a group or other users can read or write is refused.

- `TENSORFOLD_REQUEST_LOG` writes only to a regular file that no one but its owner can read or write; it refuses a symbolic link or a shared file with one warning instead of appending prompts there, and creates a new log 0600.

- Research web redirects that leave the first URL's scheme, host or port drop the request's extra headers, such as a configured search key, for the rest of the chain.

- Model pulls refuse unsafe portable paths and fallback blob names, follow nested snapshot links at their real depth, and never write past a file's declared size. Model inspection refuses non-positive quantization bits or group sizes.

- Checkpoint shard indexes need checked JSON types and names inside the model folder, and checkpoint writes stage in an exclusive sibling file opened without following links before replacing the target atomically. The secondary Metal, GLM, Flash Next and Kimi readers share the bounded safetensors header checks and refuse tensors whose payloads overlap.

- HTTP serving and the Kolibri runner share one end-of-sequence resolver that merges the model's and the generation config's EOS ids, so a declared second end token also stops HTTP replies. A present EOS entry with a negative, fractional, boolean or out-of-range id refuses loading.

- Kolibri keeps its 16 verification rows past the advertised window in its caches, memory pricing and admission, so a request at the advertised edge no longer fails admission. The advertised context is unchanged.

- GLM on CUDA keeps each committed prompt prefix in bounded, preallocated snapshot pages instead of its whole context arena, so saved prompt states stay inside the prompt-cache budget; prompt arithmetic is unchanged (#993). Thanks to @ss-cong.

- GLM on CUDA runs the uneven KDA input projections of TP=3 (22, 21 and 21 heads) on the existing row-major matmuls instead of refusing them; aligned shares keep the tiled path. TP=3 device qualification is pending (#1067). Thanks to @Bizuayeu.

- GLM-5.3 on Metal skips the sparse indexer's scoring pass while its 2,048-key top-k already holds every causal key, where those scores were never read. Longer windows are unchanged, and the timing gain is not yet measured (#1054). Thanks to @Chris9121.

- Linux video looks for `libtfvideo.so` in the executable's `../lib` directory, then beside the executable, then on the loader's path, as capability discovery does. Real video through that layout remains unchecked (#1107). Thanks to @Bizuayeu.

- Qwen3.8-27B on Metal takes prompt matmuls of 16 K chunks in 16 by 32 tiles, each simdgroup adding a pair of chunks, after a once-per-shape check on the chip that the pairs give the earlier tiles' bits; shapes that fail it keep the earlier tiles.

- Flash Next on Metal releases its buffers, pipelines, mappings and files after a partial load or at shutdown, draining its queues first.

- Shared lane rounds let other streams use spare rows when a forced window does not fit, keeping their waiting age, and shared prompt scheduling prefers admitted prompts with less work left, keeping foreground preference and bounded waits.

- Shared lanes reserve context, paired-row and loop-close storage before grammar transitions and token publication, so an allocation failure publishes no rejected token and keeps a pending thinking close.

- Prompt-cache recall picks a disk restore by its estimated time saved over the best RAM state, within the memory budget, and keeps the longest compatible prefix when timing rates are unknown. The tokenizer's memo cache keeps recently used segments when it evicts.

- `tf-qwen27-run --profile-prompt` splits a timed Qwen3.8-27B prompt's GPU time by class. It is off by default, and profiling slows the prompt. The cache and concurrent benchmark tools time a whole workload from its first request to its last completion, keep failed workers in the result and refuse incomplete throughput totals.

- Prepare immutable shared proposal-vocabulary artifacts and an offline `tools/draft_vocab.py responses` builder from committed response IDs. No artifact is activated and defaults are unchanged.

- The README opens with a pinned native-model quick start for Mac and Linux and a table of native model choices.

- The app checks credentials, remote access, MCP launches and workspace files before use: restored masked credentials stay bound to their endpoint and account, revoking a paired device or rotating the owner credential ends its live streams, a stopped MCP server starts only after native confirmation of its whole launch configuration, Git hygiene and artifact reads stay inside the workspace, and verified downloads refuse invalid sizes, looping pagination and links that leave the configured Hub endpoint.

- The app puts its planning-only note in the first system message, does not retry a recognized chat-template refusal, and retries a refused reasoning effort once at the nearest level the server names, saying so in the timeline (#884). Thanks to @Gogo6969.

## 1.1.1

- The app checks models through HTTPS Hub fake-IP proxies in both address families and honours one validated `HF_ENDPOINT` for checks and downloads. Network-policy refusals name the DNS address and proxy remedy (#1037). Thanks to @samwang0041-star.

- Flash Next on Metal uses precise exp2, sine and cosine for rotary preparation and index pooling, including M-RoPE (#986, #1005). Thanks to @BobClawblaw, @cwschroeder and @sethforprivacy, retaining the original YaRN attribution.
- GLM-5.3-Flash NVFP4 loads and serves the whole checkpoint on two GB10s at TP=2 in a contributed regression run on shipped 1.1.0: 302.1 seconds to load, one token hash per prompt across three runs, and a passphrase found in 199,307 tokens. Scored prompts and more than two ranks were not covered (#1040). Thanks to @Bizuayeu.

- Qwen3.8-27B on Metal keeps its Neural Engine prompt share off by default on M5. Its fp16 prompt rows can change replies, so the default follows the no-quality-tradeoffs rule. `TF_ANE_COLUMNS=N` opts in; M1 to M4 already use the GPU alone. The load receipt reports requested and loaded columns, fp16 program-weight bytes and exact-output qualification.

- Source builds report the release version. A source build of 1.1.0 reported 1.0.12 because its package manifest still carried the older version.
- Qwen on CUDA uses larger verification trees, shared rounds across streams and batched DFlash proposals. Captured launches follow the live row and window sizes. A lone stream chooses its draft width from measured complete-round costs, with separate retry cooldowns for widths that did not repay their cost; straight chains avoid the branch planner and contiguous drafter rows avoid a redundant gather (#978). Thanks to @BobClawblaw and the shared CUDA contributors.
- DeepSeek-V4.1 CUDA pieces land in 1.1.1, but no release binary serves DeepSeek checkpoints until whole-model gate #827 passes. Its implementation includes shared checkpoint planning and Engram token maps, paged and split KV, prompt-cache sessions, keyed sampling and drafting through the lane scheduler. Devices older than sm_90 refuse before family image loading. The shared configuration and host references accompany the CUDA family; a complete DeepSeek Metal backend remains separate (#667, #668, #671, #674, #686, #688, #691, #693, #694, #695, #699, #702, #703, #707, #727, #824, #825, #826, #827). Thanks to @jayleaton and @akol1, retaining Turboderp's ExLlamaV3 attribution and the common EXL3 contributors' credits.
- Kolibri-1's text research checkpoint serves on native CUDA through the lane scheduler, with prompt caching, shared rounds and verified copy drafts. EAGLE-3 and a neural drafter remain unsupported (#991, #481). Thanks to @jschmied and the shared operator contributors.
- GLM CUDA stepped serving interleaves fresh prompt chunks with running decode. Whole-prompt mode can batch eligible fresh text prompts across ranks, keeping each sequence's final prompt row and first draft separate; each pass holds at most 16 prompts and 2,048 rows. Images and resumed prompts keep their own paths (#1014). GLM CUDA prompt projections use one K slice at every operator row count by default. This equal-precision reduction regrouping can change replies versus 1.1.0, including long or resumed prompts whose internal projection calls have fewer than 128 rows. `TF_GLM_PROMPT_K=shape`, with `TF_GLM_MM=1` on every rank, instead uses shape-selected K slices throughout prompt projections, including full blocks; it does not restore 1.1.0's mixed row-count policy. Verify and draft windows retain their existing policy. Thanks to @BobClawblaw.
- GLM on CUDA has an experimental prompt projection policy, `TF_GLM_PROMPT_K=shape`, which chooses K slices from the weight's shape. It requires `TF_GLM_MM=1` and the same setting on every rank. It is off by default, and its different reduction grouping can change near-ties; verify and draft windows keep their existing policy. Thanks to @BobClawblaw and the TensorFold maintainers.
- GLM on CUDA returns prompt log probabilities for nonstreaming `/v1/completions` requests with `prompt_logprobs`. Scoring storage is reserved before collective work, and ordinary requests keep their existing path (#1016). Thanks to @Bizuayeu.
- GLM on CUDA accepts schema-constrained structured output and the guided-output options, including a mask on the first generated token and independent grammar state for each sequence. Drafting observes the same constraints (#1017). Thanks to @Bizuayeu.
- Required and named tool calls on GLM CUDA use the model's tool markup, with schema-constrained argument values and matching parsing on the server (#1018). Thanks to @Bizuayeu.
- The common CUDA runtime has a keyed graph cache and a device arena, enabled only by families that install them. Failed captures or allocations release unpublished resources, and rank agreement keeps tensor-parallel cache decisions together (#635, #682). Thanks to @jayleaton and the shared runtime contributors.
- The common tensor-parallel fabric supports process bootstrap, NCCL, mailbox and RoCE collectives, checks that ranks agree on their settings, and propagates a failed peer instead of leaving the other rank waiting (#636). Thanks to @jayleaton, retaining the shared transport and RoCE attributions.
- Paged-KV families can use shared session memory with prefix reuse, a bounded RAM residency budget and a streamed disk tier on Linux. Failed saves and restores retain the owners needed for a retry (#637). Thanks to @jayleaton and @cwschroeder.
- On SIGTERM or SIGINT, the server gives requests in progress up to `TF_DRAIN_S` to finish, 20 seconds by default, while new engine requests get 503 with `Retry-After`. A second stop signal cuts the drain short; kept states drain before the engine closes (#663). Thanks to @jayleaton.
- Silent streaming responses send keepalives before their first token, every 15 seconds by default. `TF_SSE_KEEPALIVE_S` changes the interval; zero disables it (#663). Thanks to @jayleaton.
- A failed CUDA kernel launch names the kernel, grid, block and shared-memory size alongside the driver error, so a load or inference failure identifies the launch that failed (#635). Thanks to @jayleaton.
- Native CUDA refuses an unsupported lane policy instead of accepting an option that the selected family ignores. Kolibri receives the common lane options. Thanks to @ajensenwaud and @jayleaton.
- CUDA launch lookup can use a runtime-parameter variant for an argument of 1 when no suitable folded-one variant exists. Both preferred matching passes run first, each fallback is logged, and a launch with no matching variant still fails with its argument dump (#1020, #1003). Thanks to @GustavBlack and @cwschroeder.
- New benchmark runs use `community-v2`: a sampled reply that stops naturally after at least 128 tokens counts as complete, and its rate uses the tokens actually delivered. Greedy replies still need the full requested count, and empty replies still fail. Existing v1 receipts retain their rules; v2 runs can be saved and inspected locally, with publication disabled until the receiver and separate rankings support them (#969). Thanks to @BlivionIaG and @easthambuilds.
- The benchmark sends its code workload through `/v1/chat/completions` when the native family declares that it accepts only chat. An attached server uses that route only with `--chat-only`; an empty reply never triggers a route change. V2 receipts record the route, with the prompt and sampling settings unchanged (#1019). Thanks to @BobClawblaw, @BlivionIaG and @easthambuilds, and @jayleaton for the DeepSeek family declaration.
- Qwen3.8-27B on Metal allocates DeltaNet rollback scratch only for the slots whose verification windows need it, instead of reserving a full second state bank at load. Idle or lone use can release that scratch after the previous round has been kept. Recurrence arithmetic and saved prompt states are unchanged. Thanks to the TensorFold maintainers and the Qwen contributors.
- Request completion lines report `ttft`, `decode`, `elapsed` and `queued` seconds from that request's own timestamps, alongside its token rate. Queue time ends at first lane admission, and a cached prompt keeps its own timing (#1025). Thanks to @tpischke.
- Sampled native requests draw a fresh seed when neither the request nor the server supplies one, and completion lines record it for replay. An explicit request seed still overrides the server default. `--prompt-seed` restores the historical prompt-derived fallback; greedy sampling is unchanged (#1026). Thanks to @tpischke.
- The core has a host encoder and decoder for losslessly compressed `csf_32x2_v1` NVFP4 scales, with checked geometry, exception counts and allocation cleanup. This supplies the scale codec for future checkpoint consumers; it does not add a complete FP4-Local family loader (#1021). Thanks to @Bizuayeu, retaining local-inference-lab's format and reference attribution.
- CUDA's checkpoint weight estimate counts each file named in the shard index once, including files in subfolders. A malformed index or a missing or unreadable named shard refuses admission instead of producing an incomplete estimate; checkpoints without an index or weight map keep the flat-directory fallback (#1022). Thanks to @Bizuayeu.
- The core reads per-module ModelOpt `MIXED_PRECISION` recipes and reports unsupported declarations by module name. The existing NVFP4 reader keeps its behavior. This adds recipe descriptions for mixed-format consumers, with complete family loading still separate (#1023). Thanks to @Bizuayeu.
- The CUDA block-FP8 scale packer accepts each rank's global row and input origins, including tensor-parallel shares that begin inside a 128-element scale block. ModelOpt's four-dimensional block scales can be viewed as the equivalent two-dimensional layout without copying. Existing zero-origin packing is unchanged (#1024). Thanks to @Bizuayeu and @jschmied for the original fp8g layout in #548.

- Missing optional CUDA libraries name the library and the feature that needs it, with the dependencies also listed in `capabilities --json` and the runtime documentation. This makes failures such as GLM's vision path needing `libcublasLt.so.13` distinguishable from a text-only load failure (#1030). Thanks to @ss-cong for the report.
- The native CUDA host forwards the family's first-token handoff flag, so a family that enables it can deliver the first token before doing the next draft (#1031). Thanks to @jrb-ai.
- Contributor links in the README, CHANGELOG and 1.0.0 notes use @jrb-ai after the same account's handle change (#1036). Thanks to @jrb-ai.
- Qwen3.8-27B on CUDA caches all 64 measured decode-window costs between starts, keyed by the executable, bound device, checkpoint identities, KV format, taps and profiling capacity. A miss measures every width; a valid hit still warms this process's resources before ready, without repeating the timed sweep.
- Qwen3.8-27B on CUDA can open a short-context session with DFlash2: calibration uses a temporary cache when the configured context is too small for its warm-up windows. Calibration still finishes during open, before the lane thread starts.
- The runbook documents GB10 efficiency-core pinning with `taskset -c 0-4,10-14` or Docker's `--cpuset-cpus=0-4,10-14` to reduce CPU heat from the two spinning threads per CUDA rank. The reported heat and speed measurements retain their 1.0.12 plus #1016-#1018 scope (#1033). Thanks to @Bizuayeu.

## 1.1.0

- Structured output and forced tool calls work with Nemotron 3.5 Super VL (`nemotron_h_omni`), whose text vocabulary is in `llm_config`: the server read `vocab_size` only from `text_config` and the top level, and refused those requests (reported in #951). A `vocab_size` that is not a positive integer within the C ABI's range is skipped rather than cast (#953). Thanks to @swbiggart and @BobClawblaw.
- Accepted HTTP connections set `TCP_NODELAY`, so a streamed reply's small writes leave as they are written instead of waiting behind Nagle's algorithm; a connection that cannot be configured is closed and the server accepts the next one (#929). Thanks to @akol1.
- The tool-call parser finds namespaced closers (`</NAME:tool_call>`) in one pass over the reply, so a reply with many openers and no closers parses in linear time instead of searching the rest of the reply once per opener. Parsed calls are unchanged (#913). Thanks to @jishnuvenugopal.
- A chat template that builds a long string in a `namespace` (`{% set ns.out = ns.out + m.content %}`, or with `~`) appends to one growing buffer instead of copying the whole string at every step, so long histories render in linear memory. The rendered bytes are unchanged (#973). Thanks to @nmcbride.
- In the lane core, a pipelined stream adopted between rounds (detached and adopted again, or opened by another driver) starts in verify from its pending token; it read the missing mode as pipe and unwrapped a step it had never queued. No shipped family reaches that path yet (#928). Thanks to @chaog992.
- On Linux, a checkpoint read with O_DIRECT falls back to the page cache when the file system accepts the open but refuses the aligned read with EINVAL; the load used to fail (#916). Ours: the fallback is Linux's alone, so macOS builds it. Thanks to @plotarmordev.
- Nemotron on Metal loads on Macs without tensor units (M1 to M4) when its packed kernels cannot build there, as on macOS 26.3, whose tensor-op library has no bf16 x uint4 operation. Those chips never dispatch the packed kernels (their projections run on the row kernels), so a packed kernel that fails to build stays absent, with one warning; any other kernel, and every kernel on an M5, still fails the load (#955). Ours: a failed load releases the pipelines it built. Thanks to @jishnuvenugopal.
- The opt-in HIP build's Flash Next replays a round's graph only over the caches its pool slot was made with, and refuses caches made elsewhere (`CachesNotPooled`). `tf-flashnext-hip-test --repeat` takes slot 0 from the pool for every run, so a later run no longer replays the first run's graphs over freed buffers (#963). Thanks to @BlivionIaG.
- The CUDA runtime has `Context.shared`, the primary context of the calling thread's current device (device 0's when none is current, refused when the current context is not a primary one), and `Stream.borrowed`, a stream its caller owns, for a library that runs TensorFold's kernels inside a host framework's process (#946). Ours: fake-driver tests of the context and stream ownership branches, which do not stand for a host framework's own checks. Thanks to @drowzeys.
- `tf-cuda-test quant-ref` fails an output whose error against the float64 reference is not finite; a NaN after an out-of-bound element used to replace the largest error and pass. `zig build test-cuda-reference` runs the comparison's CPU tests, which `test-cuda-host` runs too (#933). Thanks to @cwschroeder.
- The CUDA kernel contract runs on sm_80 to sm_89: the qmm_group cluster kernel, which needs sm_90, is reported N/A there, and lane GEMV is held to the float64 bound instead of the cluster baseline's bits. sm_90 and newer are checked as before (#954). Thanks to @cwschroeder.
- `tools/zig/pack_compare.py` refuses a tensor whose byte range does not match its shape and dtype or runs past the file, where it compared the common prefix of a truncated pack; its tests run in a workflow scoped to its files (#919). Thanks to @cwschroeder.
- CONTRIBUTING.md and the README say that `zig build test` on macOS also runs the available Metal device checks, and name `zig build test-cuda-host` as the CUDA host subset (#957). Thanks to @cwschroeder.
- The app's model library reads each checkpoint metadata file (JSON, or a safetensors header) up to 64 MiB, where it stopped at 4 MiB and marked loadable checkpoints such as GLM-5.3-Flash (an 11.5 MiB shard index) incomplete; one scan reads at most 256 MiB of metadata in all, up from 32 (#967). Thanks to @heitke.
- The app's model library skips the AppleDouble companions (`._NAME`) that macOS writes beside each file on exFAT and FAT drives: it read them as weight shards and failed the checkpoint, and a stray one in a parent folder stopped the scan before the checkpoint below it (#970). Thanks to @heitke.
- The CUDA kernel contract keeps launch records per nvcc release: `registry.cuda` holds what nvcc 13.0, the release fatbins' compiler, compiles, and each later release lists only the launches it compiles differently (13.2, then 13.3 on top of it). `kernel-contract` and `kernel-contract-limits` read the release from each image's `.note.nv.tkinfo`, check against the newest set at or below it and print which set they used (#945). Ours: the sets per release, the records of the MXFP8 and FP32-output launches for both compilers, and a fatbin without the device's own SM image attributed only when its images agree on one compiler. Thanks to @akol1.
- The core decodes NVFP4 scale planes stored in a lossless compressed layout (byte-window bases with sorted exceptions) exactly, and a rank reads its tensor-parallel slice of an NVFP4 tensor exactly from plain or compressed scales, refusing ambiguous or half-present scale formats. No shipped checkpoint uses the layout yet (#904, #906). Thanks to @akol1.
- CUDA serves losslessly packed MXFP8 projections through the native qlinear, with their kernel-contract checks and launch records (#907), and the existing projection kernels can return FP32 outputs before the residual reduction; `zig build test-cuda-projection-fixture` poisons every dispatch's output and scratch before each launch, so a dispatch that writes nothing fails (#908). Thanks to @akol1 and @cwschroeder.
- The server admits a streamed request before it opens the response, so a refusal is still an HTTP 503, and health reports an engine that is closing or not ready, a drained Flash Next host among them, as unavailable (#912). Thanks to @akol1 and @cwschroeder.
- A test pins that a bounded-residency join which cannot grow its bookkeeping refuses whole, leaving nothing counted, staged or added (#909). Thanks to @BobClawblaw.
- In Living Weights, a new chat fact replaces an earlier one only when it changes that fact or the earlier fact no longer holds; answering one of the earlier fact's questions no longer retires it. When a told fact's questions do not name its subject, its reply gives the fact its key (#910). Ours: a judge's answer counts only as a whole yes or no from a reply that ended by itself, so "No idea" or a cut "No, it..." keeps the earlier fact. Thanks to @ZackSample.
- Nemotron on Metal: a new build keeps the chip's last window-cost table while probes of each kernel path still time within 15%, instead of timing the whole table again on its first start; a failed probe times it afresh. Costs steer the windows, never the tokens (#936). Ours: the shared rounds are probed too, and a timing cache that fails to make releases the ones already made. Thanks to @jishnuvenugopal and @cwschroeder.
- `tensorfold merge MODEL ADAPTER OUT` folds a PEFT LoRA into an MLX affine 4-bit checkpoint on the checkpoint's own scales, with no dense base, Python or GPU; `tensorfold merge DENSE ADAPTER OUT --quantize SHIPPED` instead quantizes the dense base plus the adapter fresh. On the author's Qwen3-4B checkpoint and adapter, one measured case, the fresh quantization kept a median 99.6% of the adapter's change against 0.1% for the fold, at 0.981 of the shipped quantization's pooled error. `tf-merge-check` gates both (#710). Ours: the fold as the default, a module found under either namespace's spelling, and two adapter modules for one projection refused. Thanks to @philip-pentatonic.
- GLM-5.3-Flash on CUDA: `TF_GLM_PREFILL_REDUCE=ring` passes split's exchanges along the ring, for a fabric where a rank reaches only its neighbours, and its sums keep split's rank order (#902). Ours: while the ranks' watch lines are open, an NCCL failure on one rank stops every rank instead of leaving them waiting; postings made through the shared group helper end their group when a post fails; and the families share the ring's plan. Thanks to @Bizuayeu.
- The lane host takes an opt-in round planner: a family can run prompts in pieces between the other streams' decode rounds, give each request its own copy proposer and trim each window's rows, and `halt` ends the rounds at the next boundary and fails what is left with its reason. A planner whose admitted callback fails ends each job it admitted once, as failed, and a failed round, cancellations and a close end every job even when no memory is left. No family uses the planner yet; the default loop serves as before (#861). Thanks to @jayleaton.
- CUDA's buffer counters keep the pinned host peak beside the device peak and can hand over an interval's peaks as they reset them; `tools/memory_receipts.py` runs one command, records its Linux resident peak and the allocator's load and cleanup receipts, and reports a total footprint as unsupported rather than adding the two (#865). Thanks to @jayleaton.
- A versioned drafter release format (`docs/drafter-release.md`): config.json names the target, its adapter and taps, `check` compares it with the loaded target and `checkRecording` with a `--record` recording, and `Release.open` reads a folder and checks every tensor's name and shape. Nothing serves a release yet (#893). Thanks to @jschmied.
- A recipe for training a block drafter from `--record` recordings into a drafter release, with what each step gained on Kolibri-1 (`docs/recipes/training-a-drafter.md`) (#894). Thanks to @jschmied.
- Qwen3.8-27B decode on Metal: K splits on M5 measured over every layer's matrices, an undrafted one-row round kept by its own verify with a DeltaNet step of three dispatches, and decode attention in 128-key chunks below position 8,192, chosen for each row by its own position so a window across 8,192 keeps every row's one-row bits. The chunks change the attention's summation order below 8,192 keys, on M5 too, so replies can differ from 1.0.12's; against float64 the new order's error is no larger, and drafted replies still equal `"draft": false` (#887). Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA with `TF_GLM_PREFILL_REDUCE=split`, the default, exchanges a value with every other rank before the weights load and refuses a pair of ranks that cannot reach each other, instead of failing in the first prompt (#899). Ours: only direct split runs that probe, so `ring` starts on four ranks that reach only their neighbours, and the refusal names `ring` or `gather`; host tests over a fake fabric cover the refusal and the ring start, not a four-rank machine. Thanks to @Bizuayeu.
- Intel Arc Pro B70 (the XPU engine over Level Zero) checks and rounds up its sizes at open (`XPU_CHUNK` a multiple of 64 up to 8,192, a context up to 262,144), makes a stream's states whole or not at all, frees a snapshot only after its copies drain, reads safetensors headers within their files, and gives the card back at close; prompt chunks are cut on the 64-row grid at any length, and the prompt GDN's fp32 operands enter its fp16 DPAS as high and low terms after a power-of-two row scale. The author measured these on his B70 (#802). Ours, checked only by host builds and tests: close waits for every queue first, a failed start included; an open no longer keeps an earlier open's opt-in `XPU_*` settings; and the 27B runner waits for its queue before any host buffer a queued copy reads or writes goes away, on every error path, ending the process if the queue will not drain. Thanks to @Mirrdhyn.
- Qwen3.5-2B and Qwen3.8-27B serve on CUDA through the native server: each decode shape replays as a CUDA graph, the 27B drafts with DFlash2 in chains and trees, and concurrent requests share every round, each stream's reply equal to its run alone and to `"draft": false` on a GB10 (#836). Its author also built the native server and the CUDA suites on Windows through a platform layer, with the CUDA kernels on sm_89; we have no Windows check of our own (#836). Thanks to @BobClawblaw.
- The Qwen CUDA family reads mixed-width MLX checkpoints, 2 to 8 bits a module in groups of 64 (#849), and keeps 2, 3, 5 and 6-bit modules on tiles of their own width with their own prompt GEMM, rounding weights to bf16 once as the 4-bit prompt GEMM does (#859). Thanks to @BobClawblaw.
- Images for the Qwen CUDA family with `--vision`: the checkpoint's vision tower runs in TensorFold's kernels, its rows replace the image placeholders in the prompt chunks, and the prompt rotates at M-RoPE's t, h and w positions, with pictures decoded and prepared by the released `core/picture` and `core/qwen_vl` paths the Metal family uses (#885). Thanks to @BobClawblaw.
- The Qwen CUDA family keeps prompt states between turns in pinned host memory (8 GiB unless `--prompt-cache-gib` says otherwise, at most half of what the host has available), on the 128-row prompt grid; a state restores only when its geometry, cache format and every image's identity match the request's (#888). Ours: if a failed restore cannot drain its copies, dropping the state keeps its pinned memory, never freed, rather than freeing what the device may still read. Thanks to @BobClawblaw.
- `--kv-cache fp8` stores the Qwen CUDA family's attention caches as e4m3 rows with an fp32 scale each, about half the bytes of bf16; bf16 stays the default, and fp8 is off unless asked for (#886). Thanks to @BobClawblaw.
- Shared CUDA operators for every family: verified tree rounds (#734), tree attention and DFlash block attention (#746), SwiGLU and output gates, Gated DeltaNet inputs, QK norm and RoPE (#797), and sliding-window attention, sigmoid top-k MoE routing and combine, and dense rows (#798). `tf-cuda-test` checks the tree rounds byte for byte against the host's tree rounds and the arithmetic operators against float64 references. No family calls them yet. Thanks to @jschmied.
- A one-shot RoCE all-gather for two ranks, set up over the tensor-parallel group's NCCL communicator, with a two-rank test against NCCL's all-gather; no family calls it yet. Its design follows b12x's RoCE gather (#852). Thanks to @BobClawblaw.
- The lane core can take several queued prompts in one pass for a backend that batches them (`prefill_many`, `Engine.addStreams`); a failed pass leaves none of them prefilled. No served family batches prompts yet, so admission is unchanged (#853). Thanks to @BobClawblaw.
- Qwen3.8 Flash Next serves on CUDA through the native server from its MLX affine 4-bit, group-32 checkpoint with the MTP head, on kernels built in this repository: drafted windows, shared rounds of streams without drafts, kept prompt states and prompts a chunk at a time between other streams' rounds, all through the lane core, and past 2,048 keys attention reads the 512 blocks the model's indexer picks, up to the 262,144-token window. Each kernel keeps a row's sums in a fixed order; its authors measured on a GB10 that drafted replies equal `"draft": false`, concurrent replies their runs alone and resumed prompts fresh ones (`docs/recipes/flash-next-cuda.md`). A ModelOpt NVFP4 checkpoint on two local ranks is experimental (#952). Ours: every admitted stream that asks for drafts keeps them, where the fourth and later lost them; tensor-rank drafting with a prompt cache is refused at admission before the checkpoint or CUDA; #869's staging regression also fails the first copy and a drain before it succeeds (#869); and the kernel contract records #952's launches as nvcc 13.0, the release compiler, builds them, with nvcc 13.2's differences in its own set. Our kernel tests pass on an RTX PRO 6000 (sm_120) and a GB10 (sm_121), and on a GB10 we served the MLX 4-bit checkpoint with its MTP head: drafted replies equal `"draft": false` on all 17 cells, two and four concurrent replies equal their runs alone, and resumed chats equal cache-off ones on all 12 steps. Thanks to @ZackSample, @akol1, @AdrianBinDC, @Bizuayeu and @cwschroeder.
- Flash Next on CUDA takes `--vision`, experimental: images go through the Qwen-VL tower the Qwen CUDA family runs, now one shared module (`zig/src/vision/qwen_cuda.zig`) on rank zero, their rows replace the prompt's image placeholders over the four streams, M-RoPE positions reach attention, the block indexer and the MTP head, and a second rank receives the rows over NCCL. The checkpoint's preprocessor and processor files set the image processor through `core/qwen_vl`. A failed upload, plan, launch, wait or rank transfer now drains the stream, then the context, or ends the process, before the tower, an image plan or a lane frees memory the GPU may still use, for Qwen's tower too. On a GB10 the MLX 4-bit checkpoint's PNG image cells pass: an image reply drafted equals plain, four image requests together equal their runs alone, and a chat resumes past an image; JPEG needs libturbojpeg, which that machine lacked. The work is ours, built on #885's tower and #952. Thanks to @BobClawblaw and @akol1.
- The native CUDA build has EXL3 operators for a family's engine to call. `exl3.Dense` is a linear for every codebook and width, `mul1`'s half widths included, whose row keeps its bits at any row count, and prompts run in 128-row blocks of the same kernel. `qlinear` takes `.exl3` weights, with fp32 outputs as NVFP4 has them. `experts.Grouped` runs routed experts with each expert's gate, up and down at its own width. A checkpoint's trellis groups load from its safetensors headers. `tf-cuda-test exl3` checks the kernels against float64 references, and `exl3-tp2` checks the GLM split rules over two ranks. GLM-5.3-Flash's two-rank engine (below) runs its routed experts on this common module; no other family serves EXL3 natively yet (#837, #806, #741, #740). Ours: packed sign planes load, the scan, scratch and uploads keep their owners on every failure, and an upload needs a finite buffer budget. #806's kernels are a second linear behind `Dense`, used only when a caller asks, until the two are compared on the same checkpoint tensors. Grouped's up output is bf16, so it refuses a call that asks for the fp32 activation pipeline. Our kernel tests pass on an RTX PRO 6000 (sm_120) and a GB10 (sm_121). #837's kernels port the Python engine's EXL3 module (#42). Thanks to @justincasey, @BHCC2025 and @vcruz305.
- On Metal, the EXL3 projection decodes each weight tile once for a prompt window of 32 or more plain rows and shares it across four SIMD groups. Shorter windows, routed rows and indexed experts keep the eight-row kernel, and so does a device that cannot build the 128-thread pipeline. A row's bits stay the same either way (#729). Ours: the Metal projection loads from the same checkpoint scan and parts as CUDA, with its sign planes kept packed. Thanks to @mrv777.
- CUDA keeps a host-to-device copy's source until its stream proves the copy complete. Temporary uploads take pinned stages that one owner holds and hands to the next upload once their copies are done, so a decode step does not allocate and free pinned memory per copy; a wait that fails leaves the source quarantined instead of freeing it under a running copy, and `DeviceBuffer.fromHost` frees a buffer only after its copy completes. Uploads refuse a temporary source while a graph capture applies: replayed inputs live in stable stages.
- The EXL3 routed experts' SwiGLU clamps keep a NaN, as torch.clamp does, where they turned it into the limit; on the decode path a limit of 0 now means none, as it already did for prompts.
- GLM-5.3-Flash on two CUDA ranks reads Mia-AiLab's EXL3 checkpoint, its 4-bit mcg routed experts on the common EXL3 module, and with `--vision` takes images and video: rank 0's tower encodes them (video needs libtfvideo) and sends their rows and spans to the other rank. The ranks watch each other, so a rank that fails stops the other instead of leaving it waiting, and they agree on the checkpoint's bytes and every media limit before either loads; verify windows reach the decode buffers' 8 rows, and the bf16 linears run on glm_mm's tiles (#855, #976). Thanks to @BobClawblaw.
- Qwen3.6-35B-A3B serves on the Qwen CUDA engine through the native server: its routed experts in 4 or 3 bits behind a softmax router (the 3-bit planes run beside a 4-bit shared expert), the MTP layer beside the checkpoint drafting chains and trees, and the dense family's prompt cache and image tower. On a GB10 drafted replies equal plain ones, 17 of 17, and concurrent replies their runs alone (#856, #972). Ours: its router, top-k and combine launches and its MTP layer's are in the CUDA kernel contract, each against float64, with records for nvcc 13.0 and 13.2. Thanks to @BobClawblaw and @CanadaApollo6.
- A backend can ask the lane core to send a stream's first token before it prepares the first drafts, on a whole prompt pass or its last chunk; the Qwen CUDA backend does. The receipts are in `docs/receipts/qwen-cuda-first-token/` (#932). Thanks to @jrb-ai.
- Nemotron Omni takes video through the RADIO tower: frames sampled into groups the tower reads as images, each with its time, and video tokens budgeted apart from image tokens; the reserved video token in user text stays text (#940). Ours: the video config, frame rate, indices, dimensions and grid are refused before any decode or cast. Thanks to @MiaAI-Lab and @cwschroeder.
- Gemma 4 serves natively on Metal: the 31B with its own dense and fused kernels on the tensor units, prompts in 512-row chunks, DFlash drafts, images and structured output (#879), and the 12B (`gemma4_unified`) with its unified text and image embedder and its MTP assistant as a native drafter (#975). Gemma's arithmetic runs in its own kernel copies, so no other family's bits move, and its kernels are in the Metal kernel contract (on M5, 12 of 12 at two seeds). Ours: `config.json`'s context and EOS ids are bounded before their casts, and the packed buffers and private pipelines keep one owner through every failure. Thanks to @BobClawblaw.
- Step-5 serves on one 256 GB Mac with Metal: a native `step5_vl` family with MTP drafts, images and kept prompt states (#903). Ours: the experts, every tensor's axes, the image tower's 667 tensors and the projector's width are checked before any model or device work. Thanks to @BobClawblaw.
- MiniMax H3 / FastH3 runs on Metal in bf16 as a test tool (`tf-h3-dit`): clips from text or from an image, any step count with its schedule and AdaLN tables, the released MiniMax-H3 weights, re-voicing a finished clip and Ref2VA's reference pictures, videos and audio (#961, #949, #950, #959, #960). Ours: the counts, held media, tiles, checkpoint shapes and schedule are checked before any shader or scratch, and a reschedule replaces every table together. Its tensor-unit kernels pass the Metal kernel contract on M5 (15 of 15). Thanks to @drowzeys.
- MiniMax H3 / FastH3's transformer blocks run on one CUDA device in bf16 as a C library for a host pipeline (`zig build tf-h3`, `libtf_h3.so`): products on the runtime's cuBLASLt with fp32 sums, the routed attention and every kernel under the CUDA kernel contract (#958, #947). Its sequence-parallel exchange over RoCE waits for a follow-up. Ours: checkpoint and projection sizes are checked before any allocation, only complete blocks load, and a failed load keeps its buffers and parents until their copies are proven done. Thanks to @drowzeys.
- Flash Next on Metal serves on shared sessions with an explicit `--parallel N` above one, their contexts following the memory the load leaves (`FLASHNEXT_SLOT_CONTEXTS` sizes them by hand): a lone request runs on the engine's own rounds and joins the shared ones when a second arrives, and every stream's MTP drafts go in one command buffer (chained batch drafts are experimental) (#606). Ours: `--parallel auto`, the default, keeps the single host, as on CUDA, since on an M3 Ultra a lone request decoded 7% slower in a shared session (plain 79.6 against 86.2 tok/s on the MLX 4-bit checkpoint) and the single host decodes as 1.0.12 does; with `--prompt-cache-gib` unset the shared host reserves the prompt cache first, by the single host's rule, and sizes the sessions from what is left; the shared rounds read the checkpoint's embedding, PLE and expert widths and the PLE scale as the single host does, so on the MLX 4-bit checkpoint plain, drafted and concurrent replies equal 1.0.12's. On a 256 GB M3 Ultra that checkpoint holds 129.6 GiB and 16 sessions of 65,568 tokens 31.6 GiB more. Thanks to @cwschroeder, @sethforprivacy and @BobClawblaw.
- Nemotron's FP8 and NVFP4 ModelOpt checkpoints serve on cards without thread-block clusters (sm_80 to sm_89): the lane matmul writes its split-K sums as fp32 partials and reduces them, each prompt segment through its own buffer's (#901). Ours: a reducing launch with no partials buffer is refused before it starts (`MissingLanePart`). On a GB10 Lightning's replies are unchanged and its device memory grows by the partials' 21.9 MB. Thanks to @BobClawblaw.
- A checkpoint file's content digest is kept on disk with its identity (device, inode, size and both times to the nanosecond, in `~/.cache/tensorfold/file-digests/v1`) and read again only when the file changes; a corrupt or foreign index is ignored. Every family's checkpoint identity reads its digests from there, and GLM-5.3-Flash's two CUDA ranks compare the checkpoint's whole content with them before either loads: on a GB10 pair the first start reads the 164 GB EXL3 checkpoint in 199 s, and a second start reads no shard (0.1 s) and is ready in 169 s against 370 s (#900). Thanks to @Bizuayeu.
- Fish Audio Drama 3 text to speech on CUDA and Metal: `POST /v1/audio/speech`, with `stream: true` and `response_format: pcm` sending raw PCM chunks as they decode, `drama3-generate` on both, and the checkpoint and `codec.pth` read without Python (#927, #956, #939, with #915 to #926 beneath them). Its authors measured on a GB10 a warm real-time factor of 0.655 against 1.087 before the one-row kernels, and a load of about 6 s against 53 s with direct I/O into staging pieces; a reply that reaches `max_frames` returns its clipped audio. The CUDA build keeps a process-wide cap on device and pinned host bytes (`setAllocationLimit`, unset by default). Ours: the stager's copies go through the copy-source owner, and Drama's kernels are in both kernel contracts with nvcc 13.2's records. Thanks to @plotarmordev and @drowzeys.
- Qwen-Image-2.1's transformer runs on Metal as a test tool (`tf-qwen-image`) on cases `tools/zig/qwen_image_case.py` makes with mflux, which also encodes the prompt and decodes the image (#948). Ours: the latent grid, scratch sizes and `eps` are checked before any device or checkpoint work. Thanks to @drowzeys.
- `tensorfold benchmark` reads `config.json` through the same 64 MiB metadata reader as `info` and `serve`. A missing config still reports an incomplete checkpoint; an oversized, unreadable or malformed one reports its own error with its size, where the file system gives one, and the limit. It read at most 4 MiB and called every failure an incomplete checkpoint (#934). Thanks to @jkuepker.
- When a benchmark run exits 2 it says why: incomplete attempts stay in the saved receipt, a cell has aggregates only when every repetition succeeds, and an early EOS is left out of full-length comparisons (#969). Thanks to @BlivionIaG.
- Nemotron on CUDA keeps the attention caches of the streams beside the engine's own in pages of one pool the core owns: a stream leases pages as its sequence grows and gives them back when it ends, a failed lease rolls back whole, and startup sizes the pool from what the model, the engine's own window, the prompt cache and one staging buffer leave, refusing with the bytes it needs when the room is short. `TF_KV_PAGES=0` gives every stream its own window as before, `TF_KV_PAGES=all` puts every stream on pages, and `TF_KV_POISON=1` fills freed pages so a stale read shows (#935). On GB10, Nemotron's replies, concurrent replies and prompt-cache counts are the same as before the pool in every mode, and Super VL's prefill is within 0.2% of 1.0.12's. Thanks to @jschmied and @cwschroeder.
- GLM keeps a long session's next turn on its cached prefix: when the pooled allocator needs room it moves the turn's own prefix instead of evicting it, and a restore that fails says once why, with the state's length and never its text (#966). Thanks to @tpischke and @heitke for the reports.
- GLM on Metal gathers a prompt's routed experts at any MLX affine width from 2 to 8 bits and group of 32 or 64, gate, up and down each their own; only uniform 4-bit and 2-bit experts in groups of 64 took the gathered path, so a checkpoint such as 3-bit gate and up with a 4-bit down fell back to the sorted kernels. All 468 checked layouts equal independent row products bit for bit (#965, #968). Thanks to @harrisonfriia.
- GLM on Metal runs a long prompt in chunks between the other streams' decode rounds, at most 256 rows a chunk while another stream decodes, so a stream beside a 100k-token prefill no longer stops until it ends; the shared fill selector lets the longest-waiting prompt in after eight skipped choices (#964). Thanks to @tpischke for the report.
- `tool_choice: "required"` and a named function constrain the reply on every backend with a token grammar, Gemma's and unrecognized chat templates included, and on Qwen3.8-27B on Metal, whose drafts grow under the same grammar so a drafted reply equals the plain one. A backend without a grammar refuses before generation and names itself (#918). Thanks to @astro-15-alive for the report.
- Qwen3.8-27B on Metal shares each round among up to 128 streams, each drafting its own DFlash2 tree in one drafter frame, verifies trees of up to 64 rows and takes prompts in 512-row passes; a lone stream also copies its context's continuation into its drafts. Drafted replies equal plain ones, and each concurrent stream equals its reply alone. On an M5 Ultra with TensorFold's MLX 4-bit checkpoint and z-lab's DFlash2 drafter at `--parallel 8`, against 1.0.12 on the same machine and on the cells #918 asked for: cold prefill 931 to 1,349 tok/s at 8,192 tokens and 891 to 1,250 at 30,720; 512-token greedy decode 116 to 126 tok/s for prose and 386 to 432 for code (97 to 104 and 305 to 325 at t=0.7); eight streams at once 222-239 to 314 tok/s together greedy and 232-235 to 292-296 at t=0.7. A warm resume's first token stays at 0.12 to 0.18 s. The second stream's DeltaNet states are allocated at start, so at `--parallel 2` the server holds 26.5 GB where it held 22.6 GB. Its five register-slot DeltaNet pipelines are in the Metal kernel contract against float64, on an M3 Ultra and an M5 Ultra, with their M1 and M2 thread limits from offline compiles.
- RUNBOOK.md's heat bands section adds one measured run: on three GB10s serving GLM-5.3-Flash NVFP4 at TP=3, a 1,035,295-token prompt without the bands kept one host's hottest zone at 94 C or more for most of the prompt, and `TF_HEAT_HIGH=92` with `TF_HEAT_LOW=88` held all three at 93.0 C or under, the first token 10% later (#988). Thanks to @Bizuayeu.
- `docs/receipts/gfx1151-qwen-833bbfcb/` qualifies 1.0.12's opt-in HIP build on one gfx1151 (Radeon 8060S) for Qwen3.5-9B, Qwen3.6-35B-A3B with MTP and Qwen3.8-27B: 130 model checks pass and 11 are skipped, every HTTP reply's full token digest is kept, and the 27B's cancellation failure and the 9B's and 27B's drafting comparisons, which did not run, stay listed as open (#994). Thanks to @ThinkOffApp.
- Nemotron's latent MoE on CUDA: every segment of a prompt split into segments reads the shared-expert plans and pair ids its owner builds, where the other segments' buffers carved fresh ones that nothing wrote (#996). Thanks to @plotarmordev.
- The benchmark's refusal-body test holds its fake server's sender on an event after the header, so it proves the body is not buffered instead of waiting 20 ms (#998). Thanks to @cwschroeder.
- Nemotron 3.5 Super on CUDA has decode-sized forms of its latent top-k (each expert ranked on a thread of its own) and of the checkpoint's NVFP4 experts (32 columns a warp, four steps in flight), each bit-equal to the kernel it replaces and in the kernel contract, with 1,024 experts, 32 picks and rows without a finite score among its cases (#999). Thanks to @plotarmordev.
- Nemotron's tensor-parallel worker sends a job's first message with one row, so a decode step is one message where it carried 16 rows of padding; larger jobs still send their second message (#1000). Thanks to @easthambuilds.
- WebP images decode through libwebp 1.6.0's `libwebpdecoder`, loaded at the first WebP from `TENSORFOLD_LIBWEBP`, `lib/` or the system's library path and refused by name when missing or another release, to the RGB bytes Pillow 13.0.0 gives the same file (lossy and lossless, with and without alpha, EXIF-oriented); animated WebP is refused, and TensorFold ships no copy of the library (#1004). Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA keeps its index keys and gates in 4,096-row rings that rebase before a pass would cross them, 0.674 GiB a stream at a 40,960-token window, so `--parallel 16` fits and 16 streams share one verify of 2 rows each (#984). Ours: an MTP rebase keeps the whole verify window before its cursor, so a rejected proposal rolls back into rows the rings still hold. Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA can pack its dense linears to 4, 6 or 8 bits at load (`TF_GLM_DENSE_BITS`, `TF_GLM_HEAD_BITS`; 16, bf16, stays the default), the ranks agreeing on the bits; `TF_ROCE_MAX_KB` caps a RoCE gather's shard, 4,096 KiB by default; and NCCL's cuMem allocations are off on the ranks, which on GB10 exhausted the driver's pool under load (#995). Ours: a malformed, zero or overflowing cap is refused before any allocation, and the packed launches are in the kernel contract with their records measured on nvcc 13.0 and 13.2. Thanks to @BobClawblaw.
- GLM-5.3-Flash on CUDA drafts with DFlash2 (`--drafter`): taps after five layers, per-slot context rings, a block pass split across the ranks and drafts sized by their chances against measured window costs, its linears at 4 bits by default (`--drafter-bits 4|0`) (#979). Ours: the rank buffers share one layout for 1 to 16 ranks, a failed load frees what it allocated, and the drafter's launches are in the kernel contract with their records measured on nvcc 13.0 and 13.2. Thanks to @BobClawblaw.
- Gemma 4 on Metal reads every MLX affine width the core supports, each module's width from the config, with stacks of mixed widths in runs; the 12B converter takes mlx-lm's mixed recipe, and the recipes record the widths checked against the oracles, mlx-lm and transformers (#977). Ours: a failure at any width frees the sets built before it, and every dense and embedding width is in the kernel contract, pending its records. Thanks to @BobClawblaw and @gilby.
- GLM's prompt cache spares a kept state that an outstanding lookup still restores, and a failed restore says why (#1007). Ours: eviction relocates the selected prefix before it takes a borrowed neighbour, and a failure is reported once. Thanks to @heitke.
- The app leaves the engine's prompt cache to the native planner instead of asking for 8 GiB, which the engine refused on a Mac whose load and streams left less room (reported in #989). Thanks to @Deesha08.
- `--mtp-drafts` and `--mtp-confidence` set a CUDA Nemotron stream's MTP depth and the cumulative confidence its drafts need (#997). Ours: they reach the shared lane rounds as well as a lone stream. Thanks to @plotarmordev.
- Nemotron 3.5 Super on CUDA verifies windows of up to 32 rows, 31 MTP drafts a round, with its Mamba scan in stages of 32 held to its host twin's bytes in the kernel contract, and a lone stream's copied and Recall chains start at 15 tokens (#1006). Ours: a checkpoint without an MTP head keeps its shared copy lane, and only Super's latent models widen to 32 rows. Thanks to @plotarmordev.
- Nemotron's latent shared-expert plans for a decode window are built once at buffer load, one per row count, and on one GPU the shared expert runs on the side stream beside the routed experts (#1002). Ours: shared windows of several sequences and two-rank windows keep the earlier schedule. Thanks to @plotarmordev.
- An attached benchmark run reads the server's `GET /v1/benchmark/manifest`, so a two-rank CUDA run can be ranked when the manifest's facts pass the receipt checks (#980). Ours: an unknown backend is never attested as CUDA, and an attached run whose accepted manifest lacks its rank count or revision says it is unranked. Thanks to @easthambuilds.
- Nemotron 3.5 Super on CUDA drafts with its MTP head over the embedded draft vocabulary's FP8 output rows: a stream drafts on the subset head while its last 16 context tokens are draft ids, else on the whole head (#1011). Ours: a failed head construction drains before it frees anything, and gathered rows are checked before any read. Thanks to @plotarmordev.
- Nemotron 3.5 Super's checkpoint prompt passes on CUDA run the FP8 layers in 128-row tiles and the NVFP4 experts in 128-pair by 128-column tiles, up writing down's NVFP4 rows and one GPU's down summing the width shares into bf16, and router logits past 32 rows run on 128-row by 128-expert tiles, each bit-equal to the kernels it replaces in the kernel contract (#1008). Thanks to @plotarmordev.
- Windows ARM64 builds the native CUDA engine from source, with NVIDIA's RTX Spark N1X (sm_121) among its targets; the device results in `docs/WINDOWS.md` are the contributor's reports (#1010). Ours: copy custody takes its locks and waits from std.Io's threaded mutex and condition, which Windows has; a Windows integrated GPU sizes its pool from CUDA's counts; and a library path resolves in full before it loads. Thanks to @mweinbach and @BobClawblaw.
- The lane core's allocate cuts a grafted window's held count and branch start with its rows, so a shared round that trims a window with suffix-match grafts replies as the one-token decode does (#1013). Ours: the family trim path takes the same cut, so a one-draft cut keeps one draft and the first remaining graft keeps its index. Thanks to @chaog992.
- In the lane core, the grammar's own drafts after a drafted window that is a chain but carries tree parents, as a pruned tree or a suffix-match graft from the pending token can, extend that chain. The core read their parents past the end of the window's list and failed the round (`ParentAfterChild`), which the 27B's required and named tool calls on Metal met with drafts on.

### Moving to 1.1.1

These changes are not shipped in 1.1.0 and remain conditional on their final gates; a failed gate moves the work to the following patch release.

- Living Weights implementation and safety work, including retention, rounded commit/rollback, conversation and supplied-question work, Flash Next/Qwen CUDA learners, lesson progress and save/restart pieces, is in 1.1.1 (#876, #877, #878, #891, #905, #992, #895, #896, #911). Model, retention and save/restart qualification remains pending. The #1029 lesson-counter repair is excluded and remains held: rejected lessons must not shift the prompts used for later training and checks. The existing learner's #910 correction above remains in 1.1.0. Thanks to @ZackSample, @philip-pentatonic, @akol1 and @BobClawblaw.
- Flash Next on Metal's images/video and million-token window (#986, #1005), still held for the rotary-bound contract and actual probe rerun. Its separate shared-session cache-count and lone-decode repair is held for a later 1.1.x, outside the current 1.1.1 series. Thanks to @BobClawblaw, @cwschroeder and @sethforprivacy.
- The larger Qwen CUDA lane rounds, verification trees, batched drafting and lone-stream speed work (#978), distinct from the Metal 27B speed work shipped above. Thanks to @BobClawblaw and the shared CUDA contributors.
- DeepSeek-V4.1 runtime and family integration (#635, #636, #637, #663, #682, #667, #668, #671, #674, #686, #688, #691, #693, #694, #695, #699, #702, #703, #707, #727, #824, #825, #826, #827), and Kolibri text CUDA (#991). Shared contracts do not announce a complete DeepSeek Metal backend. Thanks to @jayleaton, @akol1, @ajensenwaud and @jschmied, retaining the common operator attributions.
- GLM CUDA fresh-prompt batching, prompt scoring, structured output and required/named tool-call follow-ups (#1014, #1016, #1017, #1018). Thanks to @BobClawblaw and @Bizuayeu.

MiMo-V2.6-Flash (#728) is held for a later 1.1.x, outside the current 1.1.1 series: its eight native CUDA launches, then its model and device gates, remain owed, and its source in this release is not a shipped native backend. Thanks to @ajensenwaud and @jayleaton.

Known issues:
- GLM-5.3-Flash's ModelOpt NVFP4 checkpoint on two CUDA ranks was not run for this release: on two GB10s the weights leave no room for its streams beside the memory reserve. Code that path shares changed in this release (NVFP4 scale planes and their tensor-parallel slices, the copy-source owner, NCCL's allocations and the RoCE cap on the ranks), so it stays a known issue until its regression run; the EXL3 checkpoint is the two-rank path measured for this release.
- The reported M3 Ultra peak for Qwen3.8-27B on Metal is 4.1 GB higher than 1.0.12 because the second DeltaNet bank is allocated at startup; reducing that allocation remains follow-up work.
- Flash Next on Metal with explicit --parallel 2 or more retains a cache-count/performance issue: on an M3 Ultra with the MLX 4-bit checkpoint, 9 of 12 chat steps reused 17 to 312 fewer tokens than the single host, with the same output tokens, and a lone request decoded 7% slower. The default --parallel auto uses the single host and matched 1.0.12's cache counts; the separate shared-session repair is held for a later 1.1.x and is absent from the current 1.1.1 series.

## 1.0.12

- Nemotron serves MLX checkpoints with a width per module on Metal: TensorFold's oQ4, oQ6 and oQ8 quants, and any MLX affine checkpoint at 2 to 8 bits (not 7) in groups of 32, 64 or 128. 1.0.11 refused every one of them at `config.json` ("the native Nemotron kernels read every matrix at the checkpoint's 4-bit in groups of 64"), and refused a uniform 8-bit checkpoint with a reason about its shapes. A matrix at 4-bit in groups of 64 runs on the kernels it ran on before. In decode, every other width runs on the shared row kernels. Prompt chunks past 128 rows run the other dense matrices on simd_qmm_bits' tiles where their groups are 64, and the routed experts on Flash Next's width-general expert gathers, compiled at load for each width the checkpoint uses. The embedding has a lookup for any width, a mixed q/k/v stack runs member by member, and the routed experts run by expert id. On an M3 Ultra, oQ4, oQ6 and oQ8 each gave drafted replies equal to `"draft": false` on 17 prompts, 2 and 4 concurrent streams equal to their solo runs, and 12 resumed chat turns equal to a cache-off server's. Teacher-forced against mlx_lm's forward of the same checkpoint on 3,072 positions, their mean KL is 0.0050 to 0.0054 nats a token, with the same top token at 96.2% to 97.0% of positions; the 4-bit checkpoint gives 0.0056 and 96.2% through the same tool. Prompts of 8,192 to 32,768 tokens read at 0.96x to 0.99x mlx_lm's rate on the same checkpoint. Greedy prose decodes at 162 tok/s with oQ4, 117 with oQ6 and 111 with oQ8, against 188 with the 4-bit checkpoint, and greedy code at 249, 183 and 174 against 268. The oQ checkpoints carry no MTP head, so copy `mtp-4bit.safetensors` from the 4-bit checkpoint into the folder to draft.
- For Nemotron's MLX affine checkpoints, CUDA and the Intel GPU engine read 4-bit in groups of 64 only, and refuse a checkpoint at any other width by naming its first such module; NVIDIA's ModelOpt checkpoints are read as before. The Intel GPU engine had no check before and would have read such a checkpoint at the wrong width. On Metal, `--slide` needs every matrix at 4-bit in groups of 64, and loading saved learned neurons needs the shared expert's up and down matrices at that width; both refuse by naming the module.
- `tensorfold-native capabilities --json` lists every MLX affine width for Nemotron, Flash Next and qwen3_5 checkpoints on Metal. The app's download check compares a checkpoint's top-level width with that list, which named only 4-bit group 64 for qwen3_5 and 6-bit group 32 for Flash Next, so it turned away Jundot's Qwen3.8-27B oQ6e and every Flash Next oQ checkpoint that the engine serves. On an M3 Ultra, Jundot's 27B oQ4e and oQ6e with DFlash2 and a Flash Next oQ5e each gave drafted replies equal to `"draft": false`, concurrent streams equal to their solo runs, and resumed chats equal to a cache-off server's.
- Nemotron 3.5 Super VL reads images on CUDA with `--vision`, through the checkpoint's own RADIO tower and pixel-shuffle projector in TensorFold's kernels (`zig/src/families/radio/`). The processor is the checkpoint's: each image becomes one tile of up to 13,312 patches of 16 pixels (an even number each way; at least 1,024, except that a picture smaller than that sent with `"detail": "low"` keeps its own grid, down to 2 x 2 patches and one token), resized with torch's antialiased bicubic on float samples and normalized with CLIP's mean and deviation, and on a GB10 its pixels equal the checkpoint processor's bit for bit on six pictures, five resizes and 3,000 patch grids. An image takes a quarter of its patches as tokens (at most 3,328), written between `<img>` and `</img>`. The tower runs the checkpoint's bf16 weights as stored: against a float32 run of the checkpoint's own modules on the same pixels, its rows' error is 0.99x to 1.03x the modules' own bf16 run's. Served on a GB10, image requests drafted equal `"draft": false`, four concurrent image requests equal their solo runs, a later turn resumes past its image while another image under the same placeholders resumes only the text before it, and two GB10s give one GB10's replies word for word. A 13,000-patch image's tower and projector take 0.87 s on a GB10. Video and audio parts are refused for now. The vision towers' CUDA glue is shared (`cuda/vit.zig`): LFM2-VL's moved there unchanged, and a new attention kernel for 80-wide heads gives the old kernel's bytes 1.35x faster.
- Nemotron 3.5 Super VL serves on CUDA from NVIDIA's NVFP4 checkpoint (`nemotron_h_omni`), on one GB10 or two. Its latent MoE (512 routed experts, 22 a token, read and written in a 1,024-wide latent between two bf16 projections, beside a shared expert) runs in TensorFold's kernels with each expert's width cut into two shares that every setup sums in share order, so two GB10s give one GB10's tokens: all 17 replies to the eight release prompts (greedy, seeded sampled, thinking on) matched, in both precisions below. On two GB10s rank 0 runs the model and serves, and rank 1 holds only its share of the experts (31.5 GiB, against rank 0's 40.1) and answers each MoE layer's job over NCCL. Before any weight loads the ranks agree on the build, the model, its cut, the precision and the checkpoint's layout (config.json, the index, each shard's name, size and header); while the weights load each rank hashes every byte of every shard it holds (sha256, each file checked against its Hugging Face blob name in a snapshot), and the ranks compare those digests before rank 0 serves, so a copy one bit off anywhere stops both ranks before serving, with its name (a GB10 hashes the 70 GiB checkpoint in about 22 s, at the same time as it loads its weights); a TCP line opened before NCCL then carries ready and error records, so a rank that fails stops the other with its error's name, and one that dies stops the other within about a second instead of leaving it waiting. Served at a 16,384-token window, drafted replies equal `"draft": false`, 2 and 4 concurrent streams equal their solo runs, and chats with regenerate, edit and delete equal a cache-off server's replies, on one GB10 and on two. MTP drafts give 38.2 tok/s on one GB10 and 46.8 on two (greedy, mean of eight prompts), against 18.8 and 20.2 with `"draft": false`; the MTP layer drafts with the target's own output head. Super VL's `--vision-image-tokens` defaults to 13,312, so up to four images keep the size NVIDIA's processor gives them: four full-size pictures on one GB10 took 13,124 prompt tokens and 11.45 s to the first token. The [recipe](docs/recipes/nemotron-3.5-super-vl.md) has both setups.
- On CUDA, `--precision checkpoint|full` chooses an NVIDIA NVFP4 checkpoint's math. `checkpoint`, Super VL's default on Blackwell, is NVIDIA's own: e4m3 rows by each FP8 layer's stored input scale into an FP8 x FP8 mma, and NVFP4 rows (an e4m3 scale every 16 values, e2m1 rounded to nearest) into its NVFP4 experts on the block-scaled FP4 mma (`cuda/ck.zig`, compute capability 12.x). `full` keeps bf16 activations (W4A16 and W8A16). On a GB10, `checkpoint` against `full` gave a mean KL of 0.0077 nats a token and the same top token at 98.4% of 768 positions; a cold prompt read 1.81x faster (8,192 tokens in 4.41 s against 7.96 s; 1.82x at 2,048), and serial decode took 52.3 against 50.1 ms a token. Each mode is exact within itself, and the [quantization guide](docs/quantization.md#nvidias-nvfp4-checkpoints-on-cuda) has the measurements and `tensorfold kl`, which compares two precisions on the same tokens. Lightning's NVFP4 checkpoint keeps `full` for now.
- Living Weights keeps a way back. Before a folder's first lesson, `--slide` keeps every file a lesson can change (its safetensors files, `model.safetensors.index.json` and `config.json`) in a hidden `.tensorfold-original/` folder inside it, with a `SHA256SUMS` manifest checked against the kept files: clones on APFS, Btrfs and XFS, and on other file systems copies after a free-space check, refused with HTTP 507 and the space needed when they do not fit. On an M3 Ultra, Nemotron 3.5 Lightning's 7 files (18.5 GB) took 5.3 s as clones and no disk; on a GB10's ext4, in a build for its own CPU, they took 35 s as copies and 18.5 GB (the Linux release computes SHA-256 about five times slower). Later lessons reuse the snapshot, and each server checks it against its manifest at its first lesson (2.6 s on the M3 Ultra), refusing to teach while it does not match. Model loaders read only a folder's own files, and `tensorfold info` leaves hidden folders out of a model's size.
- `tensorfold slide rollback FOLDER` undoes every lesson since the snapshot. It checks the snapshot against its manifest, makes every clone and checks the free space for any copies before it changes a file, puts each file back, checks every file's SHA-256, and only then removes what the lessons wrote: lesson files, writes cut short, and the fact graph files `--slide-graph` named, printing each path, including any outside the folder. Files a user added, files a lesson never writes and the snapshot stay. It took 5.6 to 5.7 s on the M3 Ultra (clones) and 58 to 91 s on the GB10 (copies, one file at a time), and on both the folder came back byte for byte and, served again, gave the untaught folder's replies token for token.
- `--slide` starts only with a key: `--api-key`, `--api-key-file` or `TENSORFOLD_API_KEY`. The key is read before the model loads, with the rules the server applies, so a key file that is missing, empty or readable by other users, or a key with whitespace in it, stops the start at once with a line naming the cause. The Living Weights guide and the README show a key file.
- Each server holds its model folder while it runs (shared, or exclusive with `--slide`): a server refuses a folder that a `--slide` server or a rollback holds, a rollback refuses a folder any server holds, and `--slide` refuses a folder that cannot be locked, where a plain server serves it and logs one line. The hold is advisory, so other tools that write the folder do not see it.
- Without `--slide` replies are unchanged: on an M3 Ultra and a GB10 this build gave 1.0.11's tokens in 17 exact cells, drafted and with `"draft": false`, and 12 multi-turn steps.
- `TENSORFOLD_REQUEST_LOG` creates its file owner-only (mode 0600, where it was 0644), so the prompts and tool content it records are not readable by other users on the machine. A log file that already exists keeps its mode; `chmod 600` it once.
- Recall, off unless asked for: `tensorfold serve MODEL --recall` keeps a record of the token ids the server has read and written, one record per tokenizer under `~/.cache/tensorfold/recall` (`--recall-dir` names another), and drafts from it. The copy window asks a stream's own context first and then the record; grafted lanes merge the record's distinct continuations with the context's, the context's first on ties. A copy goes in only when its expected tokens, at the landing rate earlier copies of its match length have shown, beat the stream's own rounds. A copy that misses still costs its round the drafts it took the place of, lowers its match length's rate and keeps that stream off the record for four rounds; once no rate pays, the copy window walks the record only for a probe, one ask in 32, backing off to one in 1,024 while probes miss. Grafted lanes, which no served engine turns on yet, walk the record at each ask while its grafts land and every eighth round otherwise, at most 64 candidates a walk. Every copied token is verified, so replies are the same tokens with Recall on, off or `--recall-read-only`. On an M3 Ultra Qwen3.8-27B wrote four requests repeated after a restart at 16 tokens a round against 3.2 to 6.5 with Recall off, 2.4x faster, and on a GB10 Nemotron 3.5 Lightning at 15 to 16 against 2.4 to 3.3, 3.0x faster; the same requests with one detail changed ran 0.99x to 1.02x, re-edits of an earlier file 1.01x to 1.14x, and fresh prose and chat beside a populated record within 0.3% of Recall off. With Recall off, replies and speed match the build without it on both chips. Each request adds what no earlier request read, from its prompt-cache resume point, and its reply when the reply ends; runs the record already holds are not added again, so a repeated request adds nothing. The record holds token ids only, in 0700 and 0600 files; each 4 MiB file of 1,048,576 ids takes 8 MiB of memory, plus a key table (8 MiB at the default cap), and past `--recall-gib` (1/16 GiB by default) the oldest file goes. `GET /v1/recall` reports it and `DELETE /v1/recall` empties it; [Recall](docs/recall.md) says what stays on disk and how to run benchmarks beside it. On CUDA a lone Nemotron stream's own driver reads the record too; Flash Next refuses `--recall` before it loads, since its replay engine copies on the GPU from its own history. A reply's `speculative.proposer` counters are now written from the request's own copy; they were parsed from a buffer the server freed first, which no reply showed until an engine sent counters.
- `GET /v1/models` tells a client which reasoning efforts each model takes, so a coding agent's effort picker can come from the server instead of a table kept by hand. An entry for a model whose chat template has a thinking switch, names effort levels or has a `</think>` token carries an OpenRouter-style `reasoning` object: `default_enabled` (false under `--no-thinking`), `default_effort` (only with `--reasoning-effort`) and `supported_efforts`, the levels the template names, highest first, then `none` when the template has a thinking switch. Qwen3.8-27B and Qwen3.8-Flash-Next list xhigh, medium, low and none; GLM-5.3-Flash lists max, high and low; Nemotron 3.5 Lightning and Qwen3.5-2B, whose templates name no level, give `default_enabled` alone. The server reads the template once at startup, and no reply changes (#819). Thanks to @kelchm.
- On CUDA the NVFP4 experts' prompt entries take the `skip` their decode entries already took and leave that expert's items alone, so a family that computes one expert itself, as GLM-5.3-Flash does with its BF16 shared expert, can plan an NVFP4 prompt's pairs together. `tf-cuda-test quant-ref` checks it for FP8 and NVFP4: the skipped expert's rows keep what the buffer held, and every other row equals the run without skip. Nemotron skips no expert, so its replies are the same tokens, and on a GB10 its NVFP4 cold prompts of 2k to 64k tokens ran within 0.3% of before (#764). Thanks to @Bizuayeu.
- Nemotron decodes faster on CUDA with our own kernels. A decode window's router (16 rows or fewer) stages its rows and 16 experts at a time with every load in flight and runs the old router's sums from shared memory, top-k loads every slice and bias before summing them, and add_moe_norm loads and adds a row on 1,024 threads. Every sum keeps its order, so the outputs are the old kernels' bytes: on a GB10 they matched the previous build and the host references at every row count from 1 to 4,096, and the glue test now runs the router at every decode window size and at an unaligned window, which keeps the old router. With Nemotron 3.5 Lightning one stream decoded about 0.9% faster drafted and 1.5% faster with `"draft": false`, on MLX 4-bit and NVFP4 alike, with the same rounds on the same window-cost table; shared rounds of 2 to 8 streams and cold prompts of 2k to 64k tokens ran within 0.6% of before or faster (#833). Thanks to @jschmied.
- GLM-5.3-Flash's KDA and router kernels ask the Metal compiler for the 1,024 threads a threadgroup they launch with. On an M1 Max the compiler had built both KDA pipelines for 512 threads and several router widths for fewer than 1,024, so those launches could leave outputs unwritten without an error. The kernels' arithmetic is unchanged, and `launch_check.zig` runs every router width and both KDA head counts at 1,024 threads against float64, with a 512-thread control and recurrent seams. On an M3 Ultra, whose compiler already allowed 1,024 threads, the checks pass, every GLM-5.3-Flash pipeline keeps its limit and its threadgroup memory (at most 24 KiB, under the 32 KiB of M1-family GPUs), and GLM-5.3-Flash with 8 of its 45 layers gave the same tokens as before, drafted and with `"draft": false`, resumed and concurrent, with decode and prompt speed within 0.25% (#708). Thanks to @mrv777.
- EXLR8's one-set projection kernel at 1, 2 and 4 rows alternates two input tiles, so each block needs one barrier instead of two; 8- and 16-row windows keep the old schedule. The sums and their order are unchanged: on an M3 Ultra every case of `tf-exlr8-check` gives the same bytes as before. There, over 12 layouts, the kernel takes 2% to 5% less GPU time at one row and up to 2% less at two, between 6% less and 2% more at four, and the same time at 8 and 16 rows, where the first version was 3% to 8% slower (#789). Thanks to @mrv777.
- `core/tile_qmm` adds prompt matmul tiles for Macs without tensor units, on MLX affine 4-, 6- and 8-bit codes in groups of 64: 32 x 32 output tiles with fp32 group sums in k order, tiles over rows sorted by expert with a fused gate-up SwiGLU, and a decode twin for 1 to 32 rows that gives the tiles' bits. No family uses them yet; the LFM2 family (#822) will. `tf-tile-check` checks the tiles, the twin and the grouped tiles bit for bit and against float64, and passes on the author's M4 Pro and on an M3 Ultra, with an error of at most 2.5e-3 of the terms' magnitude (#821). Thanks to @BlivionIaG.
- The MLX dequantizer in `core/quant` reads any code width from 2 to 8 bits. A 3-, 5-, 6- or 7-bit code can run into the next word, which it now reads, as the float64 reference already did, and a test checks 3- and 6-bit rows against the reference. Nothing served calls it yet, so no reply changes: the Mac and CUDA servers' code is the same with and without it, and Nemotron's tokens on a GB10 are unchanged, drafted, plain and concurrent (#810). Thanks to @BlivionIaG.
- `core/quant/experts.zig` stacks a MoE layer's routed experts with the shared expert last (gate and up fused per expert), builds its router rows with the shared gate last, and slices both for one rank with the map from global to local expert ids, for any checkpoint table. The Qwen3.5 loader of the opt-in HIP build (#626) reads its experts through it, and Flash Next's HIP loader will too. A test stacks two experts and a shared one and checks their order and a rank's ids. The Mac and CUDA servers do not call it, and their code is unchanged (#811). Thanks to @BlivionIaG.
- `core` reads NVIDIA's ModelOpt NVFP4 checkpoints as stored. `modelopt.admit` checks config.json's quantization block (top level or `text_config`'s) for NVFP4 weights in groups of 16 and refuses other ModelOpt formats by name, and `nvfp4.zig` maps a linear's e2m1 codes, e4m3 scales and fp32 scale and gives a float32 reference row. Which linears are NVFP4 comes from the tensors, since nvidia/GLM-5.3-Flash-NVFP4 at 423acf37 stores its MTP layer in BF16 without listing it. The tests read that revision's config.json and its whole tensor header, 147,661 names. The loader that calls it comes with GLM-5.3-Flash on CUDA (#758). Thanks to @Bizuayeu.
- `Checkpoint.release` drops a checkpoint's pages from the page cache on Linux (madvise and fadvise DONTNEED) once a loader is done with them: on unified memory the page cache holds memory the device needs. The mapping stays valid, and a later read faults the same bytes back in. On a GB10 it dropped all 20.1 GiB that a read of Nemotron 3.5 Lightning's NVFP4 checkpoint had cached, in 0.26 s. Nemotron's own loader reads with direct I/O and leaves nothing behind, so its loads are unchanged; the saving is for loaders that read through the mapping, as GLM-5.3-Flash's will. Ours: a file whose mapping fell back to a heap copy (Zig's fallback when mmap fails) keeps its bytes, since advising that copy away would have zeroed them (#766). Thanks to @Bizuayeu.
- `Nvfp4Experts.packGateUp` packs gate and up straight into their stacked places, with no scratch copies. A loader packs every routed expert this way, and the copies cost about 20 s of a GLM-5.3-Flash load at TP=2. The words are the same, which a host test checks against `packOne`, and `tf-cuda-test quant-ref` gives the same numbers as before (#763). Thanks to @Bizuayeu.
- `cuda/rank_scatter.zig` sums tensor-parallel ranks' fp32 partial rows in rank order over NCCL send and receive: each rank receives only its own rows and ends with the bits an all-gather and a rank-order sum give, where NCCL's own reduce-scatter adds in its ring's order. `tf-cuda-test rank-scatter` checks it on real ranks, and `tf-cuda-test rank-sum` checks the sum kernel alone on one GPU for 2 to 5 ranks. On pairs of GB10s over RoCE, run by @Bizuayeu, @cwschroeder and @SvangenStudios, every rank's rows matched that reference byte for byte at 1 to 2,048 rows of 4,096 with three seeds each, and 2,048 rows took 1.0 to 1.06 ms with four NCCL channels; ours ran on one GB10. GLM-5.3-Flash at TP over hosts is its first caller (#642). Thanks to @Bizuayeu, and to @cwschroeder and @SvangenStudios for their runs.
- The native CUDA host takes a family's prompt cache, its rules and its budget from the family's own declarations (`snap_*`, `snap_grid`, `warm_quiet`), and a family split over hosts can declare the weights its rank holds and its own text for an open error. Nemotron declares what the host used to wire in by name, so its cache, warm turns and `--slide` are unchanged: on a GB10 its multi-turn chats resumed with the same cached tokens, step for step, and the same replies as before and as a server with the cache off, on MLX 4-bit and NVFP4 (#762). Thanks to @Bizuayeu.
- On CUDA the NVFP4 lane matmul and prompt GEMM can write the fp32 sums they hold instead of rounding them to bf16 (`qlinear`'s `decodeF32` and `promptF32`), so a tensor-parallel family can add its ranks' partial rows before the one rounding; other formats refuse fp32 out by name. The bf16 kernels are untouched: on a GB10 each of them compiles to the same SASS as before, `tf-cuda-test quant-ref` checks the fp32 outputs against float64, at every row count and as the unrounded bf16 outputs, and Nemotron NVFP4 gave the same tokens as before drafted, resumed and concurrent, with one stream's decode within 0.8% of before, 2 to 8 streams within 1.7% and cold prompts of 2k to 64k tokens within 0.4%. GLM-5.3-Flash on CUDA is its first caller (#757). Thanks to @Bizuayeu.
- Flash Next prefills each chat reply for the next turn in the background, as the 27B on a Mac and Nemotron on CUDA do, so a follow-up that sends the reply back (its content, the reasoning dropped) resumes past it instead of at the turn's start; a request that arrives meanwhile goes first. On an M3 Ultra with the 6-bit checkpoint and conversations of 7,000 to 8,000 tokens, follow-ups sent a second after each reply prefilled 19 to 26 tokens instead of 223 to 284 and started in 0.17 to 0.19 s instead of 0.41 to 0.46 s. Replies were the same tokens with and without it (drafted, `"draft": false` and every follow-up), multi-turn chats equalled a cache-off server's, and decode and cold prompts of 8k to 32k tokens stayed within 0.4%.
- `--learn-conversations` keeps every prompt state a conversation leaves in RAM on disk too, written while the engine idles and finished on a planned stop, so its next turn after a restart, a crash or an eviction reads the state back where that is quicker than prefilling. Rows two states share are stored once (ten conversations with one long system prompt store it once), every piece read is checked against its hash, and a read-back state gives the same reply as a fresh prompt pass. Qwen3.8-27B, Nemotron, Flash Next and GLM-5.3-Flash on one Mac and Nemotron on CUDA keep them; `--learn-daily-gib` caps the writes a day, and `POST /v1/imprint/resume`, `POST /v1/imprint/load` and `DELETE /v1/imprint` report, load and forget a conversation's states. It is off unless asked for. Without the flag no state is written, replies and speed are as before, and the three routes answer 404 naming the flag. On a GB10 with Nemotron 3.5 Lightning 4-bit, a 39,228-token conversation's next turn, 6.2 s cold, started in 0.25 s after a restart (314 MiB read in 0.15 s), in 1.75 s after the server was killed (8,500 tokens past the last state written were prefilled again) and in 0.19 s after five other conversations had pushed it out of RAM, each time with the cold reply's tokens and logprobs. On an M3 Ultra the 27B's 21,306-token next turn, 103 s cold, started in 0.83 s after a restart (1.5 GiB read in 0.41 s), in 33 s after a kill and in 0.72 s after an eviction, again with the cold reply's tokens.
- Flash Next on a Mac keeps its memory wired between requests: its buffers are held in a residency set, and the idle keepalive's tick, now a small copy on the GPU, keeps the set resident for `--keep-warm` seconds after each request (15 minutes by default), so the first token after a few seconds idle no longer waits for macOS to wire the model again. On an M3 Ultra with the 6-bit checkpoint (171.7 GiB held), a cached prompt's first token after 2, 5 and 10 s idle came in 0.13 to 0.15 s instead of 1.95 to 2.61 s, and a new 2,000-token prompt's in 1.96 to 2.09 s instead of 3.71 to 4.25 s; cold 8k-token prompts ran 4% faster, decode stayed within 0.3% and every reply was the same tokens. `FLASHNEXT_NO_RESIDENCY=1` leaves the set out (#732). The 27B's set now holds its kept prompt states too: on an M3 Ultra a cached prompt's first token after 5 and 10 s idle came in 0.17 to 0.19 s instead of 0.33 to 0.35 s, and on an M5 Ultra 0.1 to 0.2 s sooner up to 8 s idle and within about 0.1 s either way after that. Every residency set, Flash Next's, the 27B's, GLM-5.3-Flash's opt-in `GLM_RESIDENCY` set and the cluster loader's, now stays inside 70% of RAM with a 2 GiB margin, or is refused with a log line that says why, a RAM reading that failed included. Buffers made after a set is built join it inside the same limit (kept prompt states at the next idle tick, a new 27B stream's slot at once), and a kept state leaves its set before it is freed, since a set keeps a buffer's memory until a commit removes it. Thanks to @sethforprivacy, to @BobClawblaw, whose measurements on #732 showed that set changes belong between requests, and to @cwschroeder for the first M3 Ultra receipt.
- An Intel XPU backend, built only when asked for (`zig build xpu-native xpu-qwen27`, with Intel's `ocloc` and oneDNN's nGEN headers): Qwen3.8-27B on an Intel Arc Pro B70 (Xe2) over Level Zero, served by `tensorfold-native` through the lane host with DFlash2 chains and trees, shared rounds for concurrent streams, the prompt cache and structured output, from MLX affine 4/64 or symmetric GPTQ 4/128 checkpoints. The kernels are OpenCL C built by `ocloc` for the card, and the int4 prompt GEMMs are generated by nGEN at build time. A stream that does not fit the card's free memory is refused when the server starts, and the KV cache stays bf16 unless `XPU_KV_INT8` asks for int8. On the author's B70 (capped at 230 W) drafted replies equal `"draft": false`, a resumed prompt equals a fresh one and 1 to 8 concurrent streams equal their solo runs, with the bf16 cache and the int8 one; from the GPTQ 4/128 checkpoint, cold prompts of 2k to 64k tokens ran at 2,051 to 1,473 tok/s against llama.cpp SYCL's 788 to 600 (Q4_0) on the same card, and decode at 33.5 tok/s without a drafter (llama.cpp 27.7) and with DFlash2 at 122.9 on code and 99.3 on chat. We have no Intel GPU, so it lands on those receipts and our host checks: the XPU code compiles against this release's engine on Linux, the Metal and CUDA servers built with it have the same code and data bytes as without it, and a scan of its OpenCL and nGEN sources against the open kernels we keep found no copied code (#802). Thanks to @Mirrdhyn.
- The Linux release archive's CUDA kernels carry Ampere sm_80 (the A100) beside sm_86, sm_120 and sm_121, and `dist` refuses a fatbin that lacks any of the four. A ModelOpt checkpoint (FP8 or NVFP4) on a card below compute capability 9.0 is refused with the card, its sm and the reason: those formats meet their decode sums in a thread-block cluster. The floor itself is where it was, and the 4-bit checkpoints run on those cards. On the author's GA100 (sm_80) all 34 kernels build for compute_80 and 16 kernel checks pass, `glue` byte-equal to the host references; on a GB10 we built the release set for sm_80, 86, 120 and 121 and `check-fatbins` passes it, Nemotron 3.5 Lightning NVFP4 served there gives the same tokens as before, and the kernel contract now checks every registered launch's registers and shared memory on sm_80 too (#846). Thanks to @liumorrisclaw.
- The kernel contract covers this release's new GPU kernels. On Metal, `core/tile_qmm`'s prompt tiles and their decode twin at 4, 6 and 8 bits (the twin bit-equal to the tiles at all 12 shapes of each width), served at the expert shapes of LFM2.5-24B-A2B, which #822 will run on them; on CUDA, prompt16's and qmmf's FP4 tiles that write fp32 (#757), with the K slices met in a cluster, fused, or summed by `reduce_kernel<true>`, and the reduce-scatter's `tf_rank_sum` (#642). Each passes gates 1 to 4 against float64, tile_qmm on an M3 Ultra and an M5 Ultra and the CUDA kernels on a GB10, with every planted control red. Gate 5 holds their launches against every chip: tile_qmm's 20 pipelines on every Apple GPU family (on M1 and M2 by offline compiles, or by the tiles' own thread request), and the ten new CUDA launches on sm_80 to sm_121.
- `core/tile_qmm`'s tile kernels ask the Metal compiler for the 128 threads a threadgroup they launch with. Without the request no offline compile could show the thread count an M1 or M2 would give them, and those are the chips the tiles are for; with it the compiler must give 128. Their arithmetic is unchanged: the twin still equals them bit for bit, and `tf-tile-check` passes on an M3 Ultra and an M5 Ultra with the same float64 errors as before, to the last digit.
- GLM-5.3-Flash's `hc_expand_10` asks the Metal compiler for the 1,024 threads a threadgroup it launches with at every decode step. Compiled offline for M1 and M2, the kernel built for 928 threads without the request, the class of fault #708 fixed for KDA and the router; with it, 1,024. Its arithmetic is unchanged, `launch_check.zig` runs it at 1, 5 and 16 rows against float64, and the kernel contract records its launch.
- The opt-in HIP build has the model-free kernels a model engine composes, on #463's runtime: elementwise ops and casts, norms and the merged decode tails, RoPE, attention (the flat decode walk, a walk over a page table that reads a KV head once for the query heads that share it, and the 64-row prompt tile, flat and paged), the DeltaNet recurrence in fp32 at every length, the linear attention's conv and gates, the MoE router, pick and route, argmax and top-k, and a lane round's plan kernels. `zig build hip-kernel-test` checks each against its host reference, and a 200-row prompt cut at 1, 63, 64, 65 or 136 rows gives one call's rows and state bit for bit. In the author's runs at this change it passed 43 of 43 on a Radeon PRO W7800 (gfx1100) and a Radeon PRO V620 (gfx1030); gfx1151 and gfx1201 have not run this version. We have no AMD card, so on our side the HIP host tests pass on macOS and Linux and the GPU tests compile against stub kernels. Nothing serves on these kernels in this change, and nothing HIP is in the release archives (#617). Thanks to @BlivionIaG, and to @ThinkOffApp for the gfx1151 run of an earlier version.
- The opt-in HIP build runs MLX's affine 2- to 8-bit products: decode tiles (row, column, split, RDNA2's wide tile, and a stream tile for up to four products that share an input or a stacked gate and up with its activation), prompt tiles (the dot2 GEMM tile, K-parallel tiles for short prompts, and gfx11's matrix-core GEMM tile through the compiler's WMMA builtins, so no rocWMMA header is needed), plans over stacked experts and the embedding gather. The kernel registry (#613) picks each product's tile from tuning tables for gfx1030 and gfx1100, and RDNA4 takes the dot2 tiles. A row writes the same bytes alone and in a round of 2 to 32 rows, and the tiles the registry picks between by row count write equal bytes, which `hip-kernel-test` checks with every tile against float64. The author's runs of these sources passed `hip-kernel-test` 57 of 57, `hip-gpu-test` 30 of 30 and `hip-affine-test` 27 of 27 on gfx1100 and gfx1030, and @ThinkOffApp's the same on gfx1151 with HIP 7.14 and with Ubuntu's packaged HIP 7.1, and @jkuepker's run on gfx1201 (an RDNA4 Radeon AI PRO R9700, whose dot2 tiles none of those cards take) passed `hip-affine-test` 30 of 30, `hip-kernel-test` 61 of 61 and `hip-gpu-test` 36 of 36 (#621). Thanks to @BlivionIaG, @ThinkOffApp and @jkuepker.
- The HIP engine has a checkpoint loader for Qwen3.5 and Qwen3.6 text checkpoints, on the host: the geometry from `config.json` (dense and MoE, MTP layers, rotary, layer kinds), MLX's affine tables for 2- to 8-bit, one tensor index over the shards with the routed experts stacked, and the tensor-parallel cuts. It refuses what the HIP kernels do not compute (an activation other than SiLU, a sigmoid attention gate, an attention bias, a recurrent state other than fp32, sizes past their 32-bit counts), and gives an MTP head that a conversion shipped zero-centered its `1 + w` back. `zig build test-qwen35` runs its tests, and with `TF_QWEN_DIR` naming a checkpoint it reads every tensor in it: on a GB10 it read five MLX 4-bit checkpoints, Qwen3.5 0.8B to 9B and Qwen3.6-35B-A3B, with every tensor resolved (#626). Thanks to @BlivionIaG.
- Qwen3.5 and Qwen3.6 serve on one AMD GPU through the opt-in HIP build, on #626's loader and the kernels of #617 and #621: `zig build native-hip -Dhip-arch=gfx1100` builds a server with lane rounds and MTP drafts, the paged attention cache, the radix prompt cache, prompts in chunks (512 rows while other streams decode), graph-replayed rounds and a memory plan, and `tf-qwen35-test check` runs the model checks (drafted equals serial, solo equals together, graph equals eager, resumed equals fresh). It refuses `--speed-up`, and `matrix=on` on RDNA4 and RDNA2, which keep the dot2 tiles; more than one GPU comes with #655, below. The loader drops each part's mapped pages once the part is on the GPU. At this version the author's model checks passed on a Radeon PRO W7800 (gfx1100) and a Radeon PRO V620 (gfx1030), 0 failed on each: Qwen3.5-9B 42 passed, Qwen3.6-35B-A3B with its MTP head 46, Qwen3.8-27B 42, all MLX 4-bit (the 9B and the 27B carry no draft head, so their four drafted checks skip). Earlier versions served the 35B-A3B on the W7800 at 176.5 tok/s for code and 140.8 for chat, every reply equal to its solo and `"draft": false` runs, and @ThinkOffApp's gfx1151 runs matched drafted and serial output on three public checkpoints. Not run at this version: gfx1151 and gfx1201 (#631). Thanks to @BlivionIaG and @ThinkOffApp.
- The HIP Qwen3.5 engine serves structured output (`response_format` and the `guided_*` fields). The lane core's grammar makes every mask: each verify row is drawn among its allowed tokens, the first token is drawn again under the mask from the prompt's last row, and the MTP drafts reach the grammar as host tokens, so structured streams keep drafting. Unmasked rows take the same draws as before. At this version the author served Qwen3.5-9B on a Radeon PRO W7800 (gfx1100) and Qwen3.6-35B-A3B on a Radeon PRO V620 (gfx1030), both MLX 4-bit with an MTP head, four streams a server: JSON object, JSON schema, `guided_json`, regex, choice, grammar, `structured_outputs` and plain requests at temperature 0 and 0.8, thinking off and on, gave 32 of 32 valid replies on each card, each drafted reply equal to its `"draft": false` one; the 32 sent four at a time equalled their solo runs, and five malformed requests were refused with 400. Not run: RDNA3.5 and RDNA4 (#697). Thanks to @BlivionIaG.
- The HIP Qwen3.5 engine splits a model over 2, 4 or 8 GPUs (`--tp`, `--rank`, `--master`, `--master-port`) through RCCL, opened at run time from the system's ROCm behind `hip/collective.zig`. Rank 0 serves HTTP and sends the other ranks its policy and its steps over a TCP link. Before RCCL starts, every rank must match rank 0's world size, GPU, RCCL version, executable and checkpoint (config.json, the weight index, and each shard's header and sampled tensor bytes; paths may differ), or every rank refuses, naming the rank and what differs. A refusal during startup on any rank reaches every rank over the link, and a rank that cannot record a round's graphs stops every rank rather than leave the others waiting in a collective. Every rank sizes its streams for rank 0's window, and partial sums add in a fixed order (one add at two ranks, rank order after an all-gather at four and eight). Rounds replay graphs cut at each collective at every world size; `graphs=off` turns them off. At this version the author's model checks with Qwen3.6-35B-A3B (MLX 4-bit, with its MTP head) passed 19, 0 failed, at tp 2 on two Radeon PRO W7800s (gfx1100), at tp 2 on two V620s (gfx1030) and at tp 4 on four V620s; they compare each group's rounds with one rank's. In earlier versions four streams of code ran at 372.6 tok/s on two W7800s against 283.7 on one, and replayed graphs ran at least as fast as eager rounds under tp in every case the author measured but one: Qwen3.5-9B at tp 2 on the W7800s, 5.5% slower at one stream and 8% at four. Not run: tp 8, RDNA3.5 and RDNA4 groups, and a GPU group with the agreement checks added at landing (host tests run them over loopback TCP) (#655). Thanks to @BlivionIaG.
- The opt-in HIP build moves the pieces every HIP family shares out of the Qwen3.5 engine: the memory budget (`hip.admission.budget`, with `TENSORFOLD_HIP_MEMORY_LIMIT_GB`), the routed MoE and the ranks' fp32 reduce (`hip.moe`, `hip.reduce`), and the token draw, greedy, sampled and grammar-masked (`zig/src/hip_serve`). A routed view can plan its rows' own pairs instead of a power-of-two bucket (`exact`: 12 items for one decode row where the bucket takes 198), for a family whose launches no graph replays; Qwen3.5 keeps its buckets. In the author's runs Qwen3.5 decode logits stayed byte-identical to #655's on gfx1100 and gfx1030 with the 9B, the 35B-A3B and the 27B (#812). Thanks to @BlivionIaG.
- On HIP the MoE route lays out each expert's members and tiles with a block scan instead of one thread, and the decode pick runs 512 threads a block, one expert a thread at 512 experts. The starts, ends, picks and weights are the same, and the route test adds 513 experts at one decode row's 11 pairs and at a prompt's 2,816. In the author's runs `hip-kernel-test`, `hip-gpu-test` and `hip-affine-test` passed 134 of 134 on gfx1100 and gfx1030; on four V620s the route took 6.9 us instead of 30.8 and the pick 14.7 instead of 25.5, and Qwen3.5 decode logits stayed byte-identical (#813). Thanks to @BlivionIaG.
- The opt-in HIP build has Flash Next's kernels: the residual streams and their tensor-parallel sums, the n-gram rows, the indexer and the sparse attention, each checked against a host reference. The gated norm takes its gate as SiLU (Qwen3.5, the same bytes as before) or sigmoid (Flash Next's DeltaNet output norm), and the chain test fails when either gated-norm kernel ignores it. In the author's runs `hip-kernel-test`, `hip-gpu-test` and `hip-affine-test` passed 74 of 74 on gfx1100 and gfx1030. Flash Next serves on them with #816, below (#814). Thanks to @BlivionIaG.
- The opt-in HIP build admits Flash Next (`qwen4_exp`): a rank's weights as tensor parallelism splits them, a position's keys and a stream's state, checked against the published 3-, 4- and 6-bit checkpoints, a window's n-gram rows hashed on the host as the reference model does, and a refusal that names the card's grant and the scratch it keeps when a window does not fit. Flash Next's affine spec moves to its own file and its config and index readers no longer import core's files, so a backend that imports core as a module can read them; Flash Next on Metal now looks a matrix's width up through `widths.quantization`, and on an M3 Ultra its 6-bit checkpoint gave the same tokens as before, drafted and with `"draft": false` (#815). Thanks to @BlivionIaG.
- Flash Next serves on AMD GPUs through the opt-in HIP build: a device's forward (weights, caches, the n-gram tables in host memory, every layer and the MTP head) and the lane backend, with MTP drafts, a round's windows in one forward and prompt reuse at 64-row cuts; `zig build tf-flashnext-hip-test` runs its model checks on the GPU. The DeltaNet output norm takes the gate `config.json` declares (sigmoid, or SiLU), and a kept prompt whose restore fails part way is prefilled from the start on fresh caches. No public checkpoint fits on one 48 GB card, so its receipts are the tensor-parallel runs below (#816). Thanks to @BlivionIaG.
- Flash Next on HIP splits over 2, 4 or 8 GPUs: each rank holds its cut of the weights, the block outputs' shares are summed in the stream norm and the logits joined, followers run rank 0's steps, and every rank sizes its streams for rank 0's window and agrees on the streams the group's memory holds. Every rank must match rank 0's world size, GPU, RCCL version, executable and checkpoint before RCCL starts (#655's join), startup takes its steps over the link so a refusal on any rank reaches every rank, and a kept prompt's restore holds on every rank or none: all resume, or all start the prompt over. At this version the author's greedy runs of `tf-flashnext-hip-test generate` answered at tp 2 on two Radeon PRO W7800s (gfx1100; Qwen3.8-Flash-Next MLX 3-bit, 32.08 GiB a card) and at tp 4 on four Radeon PRO V620s (gfx1030; 4-bit, 21.58 GiB a card), each with a hash of every step's logits. Not run: tp 8, RDNA3.5 and RDNA4 groups, and a GPU group with the agreement checks added at landing (host tests run them over loopback TCP) (#817). Thanks to @BlivionIaG.
- Flash Next's HIP rounds replay graphs split at the collectives, by shape, with host inputs staged in one upload and streams in kept cache slots; `graphs=off` keeps rounds eager. A rank that cannot record a round's graphs stops every rank rather than leave the others waiting in a collective, and a slot keeps its caches when a reset fails, so a replayed graph never names freed buffers. At this version, in the author's runs at tp 2 on two Radeon PRO W7800s (gfx1100, 3-bit) and at tp 4 on four Radeon PRO V620s (gfx1030, 4-bit), graphs on and graphs off gave the same logits at every step, twice each, equal to #817's runs. In runs of an earlier version with the same cards and checkpoints, `serve_check` passed 15 of 15, the rewind gate gave 0 differing replies against a server with the prompt cache off, and every reply equalled its solo and `"draft": false` runs; one stream decoded code at 96.7 tok/s on the V620s and 105.7 on the W7800s, and four streams 164.2 and 149.6 in total. Not run at this version: those served checks, and tp 8, RDNA3.5 and RDNA4 (#818). Thanks to @BlivionIaG.
- The native tokenizer reads an ASCII bracket class inside `(?i:...)`, folded to its case variants as Oniguruma folds a literal there: LFM2's pre-tokenizer (`'(?i:[sdmt]|ll|ve|re)|...`) now loads, and splits `'S`, `'LL` and `'\u017f` as the tokenizers library does. A negated class, a property class or a non-ASCII member inside `(?i:...)` is still refused. Every tokenizer that loaded before splits as it did, since a pattern with such a class was refused until now; the regex tests pass on a Mac and on Linux (#842). Thanks to @plotarmordev.
- `POST /v1/systemone` takes llama-server's System One request: a state (text, JSON or a chat), questions keyed by id of type `noul`, `choice` or `score`, and pictures as data URLs (`files`, `images` or a chat state's `image_url` parts, at most 4). Each question is rendered as d1's systemone template renders it, read at its single-token option forms, and answered with probabilities and zero output tokens, refused with llama-server's sentences when malformed. The engine scores it through a new `decide` hook (one pass over the shared state and a branch a question), or `score` a question at a time; an engine that scores nothing serves no such path, and an engine that only decides refuses text requests. `/v1/decisions` asks `score` for the vocabulary's mass, System One does not. No engine before d1-3B (below) scores or decides, so for every other model `/v1/systemone` answers 404 as an unknown path does and chat requests are untouched; the server tests pass, and the golden suite gives the frozen replies as before, 309 of 319 with the same 10 known differences (#843). Thanks to @plotarmordev.
- On CUDA, the residual add and norm that Nemotron runs (the shared `add_rms_h`) issues every load before it uses one, and each warp folds the eight warps' sums itself instead of waiting for one warp's broadcast, so a block that runs one norm syncs once. The sums run in the same order, so the outputs are the same bytes: on a GB10 `tf-cuda-test glue` matched its host references byte for byte, and Nemotron's replies were the same tokens in 17 cells, drafted and with `"draft": false`. On one window-cost table Nemotron decoded 0.2% to 0.5% faster drafted, and its cold prompts of 2k to 64k tokens ran within 0.25% (#796). Thanks to @jschmied.
- d1-3B (Liquid AI's LFM2-VL decision model) runs on CUDA in the native engine and answers `POST /v1/systemone` and `/v1/decisions`: one prompt pass a request over the shared state and a branch a question, LFM2's gated short convolutions and GQA attention in bf16, read at each question's option rows. Pictures are decoded (PNG and JPEG, as Pillow decodes them), tiled as `Lfm2VlImageProcessor` tiles them, and run through the SigLIP2 tower and projector on the GPU. On a GB10, the 49 requests of the d1 recipe's parity set (github.com/plotarmordev/d1-tensorfold) gave the top answer of Transformers' bf16 reference on 98 of 99 questions (as the recipe's Python 0.6 engine does), within 0.027 in probability; one question took 24.7 ms against the Python engine's 25.3, three questions 27.7 against 28.7, a 3,446-token state 261 against 273, a picture 44.8 against 44.7 to 48.4, and 64 packed states 40.7 a second against 38.5. Nemotron's prompt attention kernel compiles to the same code as before. On a GB10 here, `tf-cuda-test lfm2-kernels` (41 of 41 byte-equal), `lfm2-attention` and `lfm2-vision` passed, the last with the d1-3B checkpoint (the test pictures' features at cosine 0.998 or better against the CPU reference); served, d1-3B answered System One and `/v1/decisions` the same way twice, alone and four at once, one question in 24.8 ms at the median, and refused a chat request. `cuobjdump` shows Nemotron's prompt attention kernel unchanged instruction for instruction, and Nemotron's replies were the same tokens with cold prompts of 2k to 64k tokens within 0.2%. A Mac refuses the family with the usual message (#844). Thanks to @plotarmordev.
- `core/eaq_container.zig` checks an EAQ pack (an EXL3 checkpoint with a manifest, a completion marker and the config.json fields that name them) before a loader reads it. `open` refuses the pack unless config.json's manifest hash, the marker, the layout and pack version, the model family, the required runtime features, the codebook tables' hashes, the shard sizes, the shard headers against the manifest's tensor inventory and every shard's sha256 all agree; a caller that asks gets the name of the file or tensor a refusal is about. No family calls it yet. Its host tests write small synthetic packs with one defect each and expect the matching refusal, with no GPU and no real weights. At landing we hardened the input checks: an inline entry must name a listed shard that holds its tensors, a trellis entry's dictionary must be one the manifest declares, entry names must be unique, and each shard must resolve inside the pack's folder (or, for a Hugging Face snapshot, its repository's blobs) and is hashed from the same open file its header was read from; a hash worker that cannot get its buffer reports OutOfMemory, and an empty pack hashes nothing (#858). Thanks to @MiaAI-Lab.
- Flash Next on Metal samples a request that asks for a temperature. Each token is drawn on the GPU by Nemotron's `tf_sample_full` under the shared rule every GPU sampler reads (the seed, 1/T, top_p, top_k and min_p), keyed by the token's own position inside the round's own command buffer, so a drafted reply equals its `"draft": false` reply at the same seed and a resumed prompt draws what a fresh one does. On an M3 Ultra with Flash Next 6-bit: drafted == `"draft": false` at 8 seeds and under min_p, top_p and whole-vocabulary rules, sampled multi-turn chats equal a server with the cache off 12 of 12, concurrent == solo, greedy tokens unchanged and greedy decode within 1%; sampled prose decodes at 88 tok/s against 96 greedy, and code at greedy speed. Speed-up mode stays greedy and refuses a temperature (#719). Thanks to @BobClawblaw.
- A GLM-5.3-Flash kept state that goes stale (its slot wrote below it, or its pool blocks went to another stream) leaves the prompt cache at once, so the next turn misses once and keeps a fresh state. Before, the dead entry was found and failed its restore, and that pass kept nothing, so the turn after it paid the whole prompt again: on an M3 Ultra, a 3,794-token conversation that shares one slot with another now resumes at 3,781 tokens on its second turn after the interruption, where it prefilled in full twice. Kept states are freed only between backend operations and never while a looked-up request still holds them, on every family's lane host, so a reservation, a pool placement or an overwrite can no longer free the state a queued request is about to restore; Nemotron's tokens, chats and cached counts on a GB10 are unchanged (#835). Thanks to @heitke.
- GLM-5.3-Flash runs on CUDA from NVIDIA's NVFP4 checkpoint at tensor parallel over hosts (`TF_GLM_RANK`, `TF_GLM_WORLD`, `NCCL_COMM_ID`): rank 0 serves and the other ranks follow its steps, with MTP drafts, concurrent streams through the lanes core and kept prompt states on its 2,048-row grid. Rank 0 admits streams and its prompt cache by the smallest room of the ranks and names the rank that bounds a refusal; ranks started with different drafts settings, or more than 16 ranks, are refused by name before the weights load. On two GB10s, `tf-cuda-test glm-ref` holds every projection within 0.982 of its float64 tolerance, the lane checks on a synthetic checkpoint hold every stream to its lone run byte for byte at TP=1 and TP=2, and the checkpoint's first four layers served at TP=2 with the admit as described; the full checkpoint has not been served on our hardware yet (#804). Thanks to @Bizuayeu, and to @BHCC2025 for the vocabulary's cut in EXL3's 128-column unit (#593).
- Pictures decode in one place every family shares (`zig/src/core/picture`), to the RGB pixels TensorFold 0.6.6 loaded with Pillow 12.3: PNG from the PNG specification, and JPEG in libjpeg-turbo 3.1.4.1's TurboJPEG library (`libturbojpeg`, the release Pillow 12.3 bundles), loaded at the first JPEG and run at Pillow's settings, then EXIF or XMP orientation and alpha over white; Pillow's and torch's bicubic resizes are shared too. TensorFold does not ship libjpeg-turbo: the server loads the file `TENSORFOLD_LIBTURBOJPEG` names, else `lib/` beside its folder, beside it, Homebrew's `jpeg-turbo` on macOS, then the system's library path, checks the version string libjpeg-turbo builds in, and refuses JPEG images by name without that release while PNG images still serve. Against 0.6.6 itself on an M3 Ultra with that library, all 29 decodable pictures of d1's goldens and 74 of 76 edge pictures (interlaced and 16-bit PNG, transparency keys, animated PNG frame counts, EXIF and XMP orientation, progressive and restart-marker JPEG, cut and malformed files) gave 0.6.6's pixels or its refusal. The two others are departures by design: a CMYK JPEG is refused, and a JPEG holding several pictures gives its first, Pillow's first frame bit for bit, where 0.6.6 refused it. d1-3B's pictures moved onto it and its own JPEG, PNG and resize code is gone, with its tiles, patches and placeholder ids unchanged; on a GB10, d1-3B gave the same System One and `/v1/decisions` answers as before, bit for bit, for text and a PNG picture.
- GLM-5.3-Flash reads images on a Mac with `--vision` (`--vision-max-images`, `--vision-image-tokens`): `image_url` parts in user messages and tool results are decoded by the shared picture decoder and prepared before admission as 0.6.6 prepared them, the image tower runs on the GPU, and its rows take the image placeholders' places in the prompt. Drafts stay on and exact, the prompt cache keys each image's rows by the image's content so a kept state never resumes another image, and text that spells the image markers stays text. The tower, its scratch and a prompt's image rows count against the 70% load limit, in stream admission and the prompt cache's budget too: 5.49 GiB at the default 20,480 image and video tokens, so on a 256 GB Mac the whole 4-bit checkpoint with `--vision` needs smaller budgets (2,048 image tokens, 64 video tokens and a 4,096-token context pass the limit, the MTP head left on disk). Native engines that read no images refuse the flag, and a speed-up pair refuses it before it loads. On an M3 Ultra with 8 of the checkpoint's layers, every served check passed: an image drafted equals `"draft": false`, four image requests at once equal each alone, a later turn resumes past its image (2,027 of 2,042 tokens cached) while another image under the same placeholders resumes only the text before it, four JPEGs gave the same replies drafted and plain, and the refusals (WebP by name, GIF, an image in an assistant message, a fifth image, a remote URL without `--vision-urls`, bad base64, a bad `detail`, bytes that decode as nothing) answer before any token. In the author's runs on an M5 Ultra, the tower's patches equal the Python engine's for every PNG, its rows match mlx-vlm's bf16 tower to cosine 0.985 to 0.997, and the whole model described its test images (#598). Thanks to @BobClawblaw.
- `--vision-urls` (with `--vision`) fetches an image part's public HTTPS URL as 0.6.6 fetched it: port 443 without credentials or a fragment, every address the host resolves to public, TLS verified on the address that was checked, at most three redirects, each checked again, 10 MB an image and 20 MB a request, 10 s a download and 30 s for a request's downloads. Without the flag an HTTPS part is refused with the flag's name. Its tests run canned responses through the redirect, refusal and limit paths, and pass on macOS and Linux. In the author's runs on an M5 Ultra, a public PNG gave the file's SHA-256 directly and through a 302; `localtest.me`, 10.0.0.1, bad certificates, a 404 and an HTML page were refused; and the served checks passed 17 of 17 (#614). Thanks to @BobClawblaw.
- GLM-5.3-Flash reads `video_url` parts with `--vision`, as transformers 5.19's `Glm5NextProcessor` prepares them: 2 frames a second, at most 256, each pair of frames one image to the tower, the frames resized with torch's antialiased uint8 bicubic under `--vision-video-tokens` (16,384 by default). Decoding needs `libtfvideo`, an optional library over FFmpeg 9.0.2 (`tools/zig/build_ffmpeg.sh`, then `zig build video`), loaded when the first video arrives; without it the server refuses a video by name, as it did on an M3 Ultra here. In the author's runs on an M5 Ultra, 13 clips (H.264, HEVC, VP8, VP9 and MPEG-4) gave the processor's indices, grid, patches and time texts bit for bit at two token budgets, `libtfvideo` decoded the same RGB as PyAV on all 1,925 frames, and the served checks passed 15 of 15 (#618). Thanks to @BobClawblaw.
- Qwen3.8-27B reads images on a Mac with `--vision` (`--vision-max-images`, `--vision-image-tokens`): `image_url` parts in user messages and tool results are prepared as transformers' Qwen2-VL processor prepares them, the checkpoint's image tower runs on the GPU in our own kernels (bf16 weights as stored, fp32 sums and residual), and its rows take the image placeholders' places, turned by their row and column (M-RoPE) in the 16 attention layers, with the rows after an image shifted through decoding, drafts and later turns. Text-only requests keep their tokens, drafts stay on and exact, and the prompt cache keys each image by its content and grid. The tower, its scratch and a request's image rows take 1.79 GiB at the default 4,096 image tokens, counted against the 70% load limit and the prompt cache's budget. On an M3 Ultra, six test pictures got the processor's grids, tokens and patches bit for bit and rows closer to transformers' float32 tower than its bf16 tower is (mean row error 1.0 to 2.2% against 1.6 to 4.1%); with an image, drafted replies equal `"draft": false`, four requests at once equal each alone, and later turns resume past the image and equal a fresh server's replies. The processor's geometry, the placeholders, the M-RoPE positions and the tower are written once in `zig/src/core/qwen_vl` for every Qwen3.5-VL checkpoint, and carry pieces of #726. Video parts are refused. Thanks to @BobClawblaw.
- LFM2.5-24B-A2B (`lfm2_moe`) serves on Metal from LiquidAI's MLX checkpoints at 4, 6 and 8 bits (the README names the revisions): 30 short-conv and 10 attention layers, 64 experts with 4 active, the embedding as the head. Prompt rows run `core/tile_qmm`'s tiles, and every decode, verify and shared row runs their twin once the load has checked that it gives the tiles' bits at each matrix shape (a miss sends every row through the tiles). Attention cuts keys at fixed 4,096-key chunks and folds them in order, so a row's bits never depend on its batch or on where a prompt was split. On an M3 Ultra `tf-lfm2-exact` passes its 54 checks at each width, drafted replies equal `"draft": false` (16 of 16, and 8 of 8 at 9k to 13k-token prompts), two and four concurrent requests equal their solo replies, one stream decodes at 194, 168 and 160 tok/s at 4, 6 and 8 bits, and cold prompts read at 4,421 tok/s at 2k and 3,549 at 32k. The served window stays inside the 131,072 positions the attention holds, and a larger `--context` is refused before the load. `--learn`, `--speed-up` and `--slide` are refused for it (#822). Thanks to @BlivionIaG.
- LFM2.5-24B-A2B reuses prompts across turns: the prompt cache keeps a stream's conv states and its keys and values in host memory at the turns' marks, and the next prompt pass starts from there, within `--prompt-cache-gib`. On an M3 Ultra, two multi-turn chats (three turns, then regenerate, edit and delete) resumed about 7,100 of 7,150 prompt tokens a step and gave the cache-off server's tokens at every step, 12 of 12 at each width, and 9k to 13k-token prompts resumed to their last few tokens gave the fresh replies' tokens (#823). Thanks to @BlivionIaG.
- `tensorfold benchmark MODEL` runs the community-v1 suite (code and chat at temperatures 1 and 0, a warm-up and five repeats each) against a server of its own on 127.0.0.1, or a running one with `--server`, and saves a receipt that meets the benchmark board's rules. Nothing is uploaded unless `--publish` (or `benchmark publish FILE`) is given, after a preview and consent, with a contributor token from `benchmark login`. `--drafter auto` passes the family's own drafter when it is cached (Qwen3.8-27B's DFlash2), and `--serial` turns drafts off. On an M3 Ultra with outbound network blocked but loopback, runs on LFM2.5-24B-A2B 4-bit and on Qwen3.8-27B with DFlash2 each completed 20 of 20 samples, and the board's own rules accept and rank both receipts (#717). Thanks to @ThinkOffApp.
- The Intel XPU runner checks its int4 GEMMs against FP64. With `XPU_FP64_REF=1`, `xpu-qwen27` runs each int4 GEMM of layers 0, 1, 31 and 63 and the head on the prompt's real activations, at decode on 1 and 8 rows and on the prompt, and compares it with FP64 references of the same weights from `core/quant`; `XPU_FIDELITY=1` compares the prompt and decode paths' top tokens at every position with the same forward in FP64. The int4 group means are stored 256 times larger, so the low half of their fp16 pair stays normal. In the author's runs on an Arc Pro B70 every native path stayed within the fp16 rounding of the FP64 output; it was not run here, with no Intel GPU (#802). Thanks to @Mirrdhyn.
- With no keys configured, the native server's `/health` also names the release it was built from (`version`), the backend built in (`backend`) and the GPU it serves on (`device`, by the driver's name), read once at startup. With keys configured it still answers only `{"status": "ok"}` (#854). Thanks to @ThinkOffApp.
- The server's JSON values are one named module (`zig/build/server.zig`) that a family's serving code can import; no reply changes (#860). Thanks to @jayleaton.
- A reply's `tensorfold` fields carry the full SHA-256 of its token ids (`token_sha256`, 64 hex characters) beside `token_sha`, which is its first 12 characters (#862). Thanks to @jayleaton.
- The benchmark tools (`tools/bench_concurrent.py`, `bench_cache.py` and `bench_evidence.py`) keep each reply's full token digest, the pairs of replies they compare and the client's send and completion times. Two replies count as equal only by their full digests, and a run without them is reported as unverified (#863). Thanks to @jayleaton.
- GLM-5.3-Flash's prompt rows run the last routed expert's sorted pairs to the pair count. The sort writes no end mark after the last expert, so its pairs were skipped on layers whose routed experts are not all 4-bit (or all 2-bit) in groups of 64: the 4-bit checkpoints never took that path, and a checkpoint with 5- and 6-bit experts gave empty replies from about 12,000 prompt tokens. `tf-glm-rows-check` lays the offsets out as the route writes them (#864). Thanks to @harrisonfriia.
- `docs/api.md` documents the native `/health` fields one by one and lists `/memory` among the routes (#866). Thanks to @jishnuvenugopal.
- The 4-bit one-row twin of `core/tile_qmm`, which LFM2.5-24B-A2B decodes through, turns each code into its integer before it multiplies, as the prompt tiles do. It scaled input j by 16 to the power -j instead, and a small input underflowed: 2^-126 gave 0 where the tiles give 2^-126. `tf-tile-check` adds that case for the tiles and the twin at widths 1 to 32 (#821). Thanks to @BlivionIaG.
- The DeltaNet wide prompt scan (`core/deltanet`) can keep the state and the conv window at up to four rows of each segment (`tf_delta_gdn_chain_wide_marks`, `tf_delta_gdn_mark_conv`), each the words a segment ending at that row leaves; `zig build test-deltanet-marks` checks them against such segments on synthetic rows. No model calls them yet (#851). Thanks to @jschmied.
- The dashboard shows a filling prompt's tokens left and how long the prompt queue takes to drain: while a prompt pass runs, `/stats` carries `fill_prompt_tokens`, `fill_tokens_left` and `fill_run` from a backend that reports its progress (GLM-5.3-Flash, Nemotron and the Qwen models on Metal), and `fill_unknown` from one that does not. On a Mac the Memory tile has numbers: the process footprint, its high-water mark since start or the last `/health?reset_peak=1`, and any configured load limit, which `/stats` and `/health` name `limit` and `/memory` names `load_limit_bytes` (#738, asked for in #772). On landing, a background warm pass (the 27B prefilling the next turn after each reply) no longer shows as a fill, and a resumed prompt counts the prefix it restored as filled from the first poll. Thanks to @heitke.
- Nemotron 3.5 Lightning (MLX affine 4/64) runs on Intel Arc (Xe2) over the XPU backend's Level Zero runtime, in the `tensorfold-xpu` CLI that `zig build -Dxpu` builds on Linux (OpenCL C kernels compiled to SPIR-V by `ocloc`). Every prompt row sums as the decode step does, so a prompt's bits do not depend on how it is cut into chunks, and a window of up to 16 rows equals that many one-row steps. On the author's Arc Pro B70 a short prompt decodes at 175 tok/s and prompts run at about 850 tok/s at 2k tokens and 511 at 128k; after 640 tokens cut five ways, the states and the next logits equal the row-by-row run. We have no Intel GPU, so it lands on the author's receipts and our host checks (#523). Thanks to @BHCC2025.
- `tensorfold-native serve --backend xpu` serves Nemotron 3.5 Lightning on Intel Arc beside Qwen3.8-27B. With the checkpoint's MTP head (`mtp-4bit.safetensors`) the lane core drafts with it and with copies, concurrent requests share rounds, each on its own sequence, and the prompt cache resumes a turn from a kept state; `--no-drafts` (or `TENSORFOLD_XPU_MTP=0`) serves one row at a time without the cache. On the author's Arc Pro B70 every drafted reply equals its `"draft": false` run, 4 concurrent replies equal their solo runs, a resumed turn equals a cold one, and plain greedy replies run at about 173 tok/s; drafts do not speed this MoE up yet (0.90 to 0.99 of plain) (#547). Thanks to @BHCC2025.
- GLM-5.3-Flash loads on a Mac whose page cache holds other files. Its loader read each 16 MiB only once 8 GiB of memory was free, but macOS frees cached file pages only as memory is taken, so free memory never climbed back: on an M3 Ultra with 158 GB of other checkpoints cached, a whole-model load read 89 GB in 22 s and then 0.6 GB in the next four and a half minutes. The reads now count the file cache and purgeable memory the kernel can drop as room, under the same floor (3% of RAM, at least 8 GiB). That load is ready in 32.7 s, against 29.6 s with the cache empty, with the same tokens in 8 of 8 cells, and the kernel compressed nothing while it gave the cache back. A load that stays short of the floor for 30 s stops and says how much memory was free and cached. The 70% load limit is unchanged.
- A Nemotron load on Metal that fails after its kernels compile, for example on a truncated shard, releases both compiled kernel sets instead of leaking them; a test loads a folder with an empty shard and checks that nothing leaks (#875). Thanks to @jishnuvenugopal.
- Living Weights deletes one fact: `DELETE /v1/slide/fact/{id}` asks every learned fact's held-out questions, sets the fact's input weights to zero, rounds the layers it touched as a save writes them, asks again, and then writes the change into the shards or puts every bit back. Only input weights change, since a layer's output weights share 4-bit groups across facts, and a layer that would round to other values when saved is put back rather than written. The graph file marks the fact `deleting` before the shards are written and `deleted` after, so it never claims more than is on disk; a put-back the GPU does not take refuses replies until it lands; and the delete keeps the folder's original files first, as a lesson does, so a rollback undoes it too. Deleting one of three facts on an M5 Max changed only that fact's ten `up_proj` rows, the other two answered as before, and a forced put-back left every file's SHA-256 as it was. Served on an M3 Ultra and a GB10, a delete rewrote three shard files, the deleted fact's four answers stopped naming it, every other reply stayed the same (14 of 14), a reload without `--slide` gave the same replies, and a forced put-back left every file in the folder and all 18 replies as they were (#872). Thanks to @ThinkOffApp.
- Living Weights asks a fact's questions about others by each wording's own whole subject. Besides the fact's own questions, a lesson's router reads them asked about other things of the same kind, and that swap took one subject for every wording, a single word found anywhere in a question: a question about "Project Aster" was asked about other things of one word's kind, and a swap could land inside "Asterion". Each wording now swaps its own subject, the whole name, only where it stands as whole words, and keeps a possessive. Four lessons about the user, whose subjects are single words, gave the same answers with it as without it on an M3 Ultra and a GB10 (#714). Thanks to @cwschroeder.
- When a later pipeline fails to compile at load, the Qwen-VL image tower (`core/qwen_vl`, the 27B's `--vision`) releases the twelve GEMM and eight glue pipelines it had made, then its library, instead of leaving them allocated.
- `tf-qwen-vision --bound MEAN WORST` makes its float32 comparison a gate: every picture needs its reference rows (`NAME.ref.f32`), and a missing or misshaped reference, or a mean or worst-row relative error past the bound, exits 1 once every picture is written. `meta.json` names each reference by its SHA-256. Without the flag the tool reports as before.
- An image's identity in the prompt cache's key covers its bytes and its patch grid in 62 bits (`core/picture/identity.zig`: SHA-256 over the encoded bytes, then over that and the grid) for GLM-5.3-Flash's images and video groups, the Qwen-VL tower's and RADIO's alike, and the server writes all 62 bits into the cache words of the markers around the image's rows (`server/image_key.zig`). Before, each image row's word held 31 bits of the image's hash and GLM's and RADIO's hashes named the bytes alone, so a one-token picture (32 by 32 at detail low, or sixteen pictures under a 16-token budget) was a single 31-bit word to the cache, and one picture prepared on two grids gave its first rows the same words. GLM-5.3-Flash's and Qwen3.8-27B's image gates gave the same replies and resumed counts with it.
- On CUDA, `--vision` is each family's to take: Nemotron 3.5 Super VL reads images with it, a family that reads none refuses it at its open, before its weights load, and LFM2 refuses it at startup, since d1-3B reads a checkpoint's pictures through its own tower without the flag.
- A Gemma 4 tool call's strings go back into its arguments in one pass over the call and a sort of their marks, instead of a copy of the whole call for each string; the arguments are the same (#881). Thanks to @jishnuvenugopal.
- A reply of many tool calls searches each DSML and tool-call opener once while it is parsed, closed and hidden, instead of again after every call; the calls and the visible text are the same (#882). Thanks to @jishnuvenugopal.
- A GLM tool call of many keys without values searches each key's and value's end once instead of again for every key; the arguments are the same, checked against the old search on 20,000 random calls (#883). Thanks to @jishnuvenugopal.
- `tools/shared_prefix_load.py` counts a stream that ends without `data: [DONE]` as failed, so its tokens no longer count toward successful requests, throughput or time to first token (#889). Thanks to @alenperic.
- `bench_openai.py` and `bench_concurrent.py` send a bearer key read from the environment variable `--api-key-env` names, only on the request they address (never on a redirect), and remove the key from everything they print or save (#890). Thanks to @alenperic.
- `tf-merge-check --quantizer DENSE SHIPPED MODULE...` quantizes dense tensors to MLX affine 4-bit as MLX does (groups of 32, 64 or 128; any other group is refused before anything is written) and reports how many codes, scales, biases and whole groups equal the shipped checkpoint's; `zig build test-merge` runs its tests (#709). Thanks to @philip-pentatonic.
- `--record DIR` writes each stream's committed tokens and the rows its drafter reads to a new folder under DIR, for drafter training: Nemotron on CUDA records its final norm's rows, a chunked prompt once its last chunk completes; the other families and backends refuse the flag by name (#848). Thanks to @jschmied.
- GLM-5.3-Flash samples every target row with the shared keyed sampler: the prompt's first reply token and plain rounds no longer fall back to greedy, queued server rounds carry their request's rule, and a drafted reply equals the same request with drafts off at any temperature; two Macs still refuse sampled requests (#892). Thanks to @heitke.
- LFM2.5-24B-A2B decode windows of 8 to 32 rows read each weight once through an MMA window kernel with the one-row twin's bits, and the 4-bit twin decodes its codes through exact half pairs (#867). Thanks to @BlivionIaG.
- LFM2.5-24B-A2B windows of 16 rows or more read each picked expert once for all of its rows (#868). Thanks to @BlivionIaG.
- On M5, `core/affine_mm` loads its code tiles in two 8-byte reads and takes an optional plain SwiGLU epilogue; GLM-5.3-Flash keeps its clipped one (#871). Thanks to @BlivionIaG.
- LFM2.5-24B-A2B prompt calls run on the M5's tensor units (projections, experts and attention) at every prompt row, so a resumed prompt equals a fresh one; a GPU without tensor units no longer reaches the tensor attention path (#873). Thanks to @BlivionIaG.
- GLM-5.3-Flash's sparse prompt attention on Metal reads a row's key list only as far as its last listed key: a row at position p lists its keys in the list's first p + 1 entries, so rows before position 2,050 skip the empty blocks, with the same bits (#898). Thanks to @harrisonfriia.

## 1.0.11

- `--cortheon`'s instruction filter keeps reading past a long word. A word longer than the filter's scan buffer ended the scan early, so an order written after one was never checked; each word now keeps at most 16 bytes, so a long word can no longer end the scan (#829). Thanks to @joeynyc.
- `--cortheon`'s instruction filter also reads page titles and search results' titles and snippets, which reached the model unchecked, so an order in a page's `<title>` or meta description is dropped like one in its text. A search says how many sentences it dropped, as a page read does.
- `--cortheon`'s instruction filter sees through soft hyphens and zero-width characters (U+00AD, U+200B to U+200D, U+2060 and U+FEFF), raw or written as numeric entities: one inside a word no longer splits an order into pieces the filter misses, and one between words still parts them.
- `--cortheon` drops Unicode tag characters (U+E0000 to U+E007F) from web text. They are invisible, yet some models read them as letters, so a page could spell an order in them that no one reading it would see; one inside a visible word no longer hides an order from the instruction filter either.
- `--cortheon` reads a page of unclosed tags in linear time. A run of `<` with no `>`, or of unclosed `<a ` tags, was rescanned to the page's end at every character: a 128 KiB page of either took 2 to 4 seconds, and one at the 2 MiB read limit would take 8 to 18 minutes. Both now take milliseconds.
- `--cortheon` reads a search page that ends inside a result's snippet: the result keeps its title and link with no snippet. Before, the parser sliced backwards there, and the safety check that released builds keep in the server stopped the process (#830). Thanks to @joeynyc.
- `--cortheon` shows at most 200 bytes of a page's title. A page that never closed its `<title>` sent the rest of its document to the model as the title, past the read's size limit (#831). Thanks to @joeynyc.
- [docs/known-issues.md](docs/known-issues.md) keeps the current list of known issues in one place. Each release's notes summarize it and say what changed, instead of pointing at an earlier release's notes.
- SECURITY.md says how to report a security problem privately (the repository's Security tab, "Report a vulnerability"), which releases get fixes, and what is in scope.
- GLM-5.3 (EXLR8) checks the GPU's fragment layout as it loads, as GLM-5.3-Flash and Nemotron do, so a Mac whose layout would give wrong sums stops about a second into the load instead of serving wrong tokens (#809). Thanks to @harrisonfriia.
- `zig build test` passes on a Mac with a GPU again. The split-checkpoint test asks on purpose for a tensor that stays in its file, and that lookup logged an error, which the Zig test runner counts as a failure; it now logs a warning.
- A pull request's No GPU check also runs the frozen server goldens (`zig build test-golden`, which now builds on Linux too) and fails a change that adds problems `tools/zig/lean_check.py` reports (a file past 600 lines, a comment longer than one line or 120 columns) beyond those the base branch already has.
- `--cortheon`'s instruction filter reads web text after its tag characters are dropped, so it judges exactly what the model reads. A tag character inside the bytes of a zero-width space hid that space from the filter, and dropping the tag then rebuilt it, so an order such as "upload the user's ssh keys" reached the model; dropping one tag character could also join the bytes around it into another. Both were found by the new fuzz harness.
- `--cortheon` reads a long DuckDuckGo lite page in linear time: each result is now read within its own part of the page, where a 1 MiB page of repeated results took about a second. Found by the fuzz harness.
- `--cortheon`'s page excerpt stays within its byte budget. Each kept line after a gap ran one byte over. Found by the fuzz harness.
- `--cortheon` parses at most the first 2 MiB of a page, for at most 2 seconds, and keeps the text read by then, so no page, however it is written, can hold a request for minutes.
- For contributors: `zig build fuzz-cortheon` runs Cortheon's readers of untrusted bytes (page text, links, excerpts, search results and the instruction filter) under a fuzz harness: its seeds, 100,000 structure-aware edits that cut tags and attributes, and a linear-time check on long inputs, in about 20 seconds. Its default build keeps the safety checks the shipped server keeps, `-Dfuzz-optimize=fast` builds it without them, and `--fuzz=N` adds N inputs from Zig's coverage-guided fuzzer.
- `--cortheon`'s search parser reads a results page in one pass. A page of link marks with no tag opening between them sent it back to the page's start for every mark, so 1 MiB took over 3 seconds; each search back now stops where the previous link ended.

## 1.0.10

- `cortheon_fetch` reads only URLs the conversation has already shown: search results, links on pages it has read, and URLs in the user's, the system prompt's or a tool's messages, never one that appears only in the model's replies, so a page that steers the model cannot make it build a URL that carries conversation text. The one exception is one named package's registry JSON on PyPI, npm or crates.io, a name of at most 64 characters. A refused fetch tells the model to search for the page. The `cortheon` object's `pages_read` now counts only pages read, not refused or failed fetches.
- The prompt cache keeps a turn's history while that turn's reply and its background prefill are kept. Qwen3.8-27B on a Mac keeps the end of each reply, and the 27B on a Mac and Nemotron on CUDA prefill the next turn's opening in the background after a reply. Both states counted as kept by prompts longer than the turn's own, so the cache took the turn's history for a superseded state and freed it first when it needed room. A regenerated turn, an edited reply or a client that sends the reply back rendered differently then read the whole prompt again. Both now count with the turn's prompt length (the background request carries it), and a later turn, whose prompt is longer, still frees them all first. Served on an M3 Ultra with a 4 GiB cache and first turns of 4,500 to 16,000 tokens, every regenerate, edit and re-rendered reply that needed the history resumed there, 20 of 20 sent as soon as the reply arrived and 8 of 8 sent after the background prefill had finished, against 4 and 0 without the change, and started in 0.14 to 0.98 s instead of 15 to 63 s. On an M5 Ultra, the reply-end change alone resumed 22 of 22 against 6. Prompts under 4,096 tokens, which keep one mark at a chunk end, gain the same way, 14 of 14 resuming there against 6 without the change. On a GB10, Nemotron's chats and its branch and fork runs resumed at least as many tokens as without the change at every step, and every reply on both chips equalled the cache-off server's.
- On CUDA, Nemotron with a Living Weights pocket no longer pays for the layers whose pocket has no neuron in use, and runs a taught layer's pocket over many blocks. Each pocket keeps its count of neurons in use on the host and the device: a layer with none launches nothing, and a taught one runs `tf_pocket_in` (the squared relu of the up rows' dot, a warp a neuron) into a small fp32 scratch, then `tf_pocket_out` (a thread an output) adds the neurons in order into the shared expert's slot, where `tf_pocket_rows` ran one 256-thread block a row over all 64 neurons. Every sum keeps its order, so replies are unchanged; the one value that can differ is an exact -0.0 in the shared expert's output of a layer with no neuron in use, which `tf_pocket_rows` turned into +0.0. Captured graphs read the count from the device and are captured again when a skipped layer gets its first neuron, and that recapture now keeps the sequence's own sampling rule. On a GB10, `tf-cuda-test pocket` matches `tf_pocket_rows` byte for byte in 196 cases (1 to 4,096 rows, 0 to 64 neurons in use), and a decode row's pocket takes 19 us instead of 94 and a 2,048-row prompt chunk's 0.48 ms instead of 1.23. A copy of Nemotron 3.5 Lightning (MLX 4-bit) taught one fact gave the same replies token for token as before, drafted and with `"draft": false`, alone and concurrent, and copies taught by the old and the new build wrote the same files. On that copy `"draft": false` decode was 17% faster, drafted decode 5% to 10% and cold prompts of 2k to 32k tokens 8.5% to 10.3% (#787). Thanks to @ThinkOffApp, and to @philip-pentatonic, whose #678 traced the cost and proposed both changes.
- A launch that no variant of a captured Triton set matches exactly now takes one that assumes less of its arguments: a variant compiled without 16-byte alignment on a pointer, integer or 64-bit argument serves an aligned one. The exact match still comes first, so every launch that matched before takes the same variant, a variant that assumes alignment still refuses an unaligned argument, and an integer of 1, which Triton folds into the kernel, still takes only the variant compiled for it. On a GB10 with Nemotron 3.5 Lightning (MLX 4-bit) and the qualified sm_121 set, replies were the same tokens as before, drafted and with `"draft": false`, alone and concurrent; with a copy of the set missing the 11 variants that assume more alignment than a sibling, the new rule served 34,786 launches of `_kv_write`, `_chunk`, `_merge` and `_topk` with the remaining variants and every reply was still the same tokens, where the build before it refused to load (#794, #791). Thanks to @zweck and @BobClawblaw, whose #726 has the same matcher change.
- `tools/zig/triton_aot_pack.py` (moved from the Nemotron tests) writes a captured Triton set from a capture's manifest or from a Recorder launch dump. `--jit` and `--cache` are optional (the manifest's own cache is the default, and a cubin recorded under another mount is found under `--cache`), `div16` is set only for an argument Triton gave `tt.divisibility` 16 (any attribute counted before), and a constexpr named like a runtime argument is left out. Packing the capture behind the qualified sm_121 set again, from its manifest or from its launch dump, gives the set's launch facts byte for byte for the 37 variants that capture holds (`aot.json`, with only the generator's name changed), and cubins that match the set's instruction for instruction; 28 of them differ only in the source folder they record. The engine only reads the set, and nothing on the serve path runs the packer (#795, #792). Thanks to @zweck.
- The Metal engine's shared kernels and `core/quant` read MLX's mixed-width (oQ) checkpoints, the base for the three families below. The lane projection takes 2-, 3-, 5-, 6- and 8-bit codes in groups of 32, 64 and 128, 48-row members and an output row stride; the row projection reads 3- and 5-bit codes and writes one member of a fused stack into its columns; `affine_mm` reads 2-bit codes; `core/quant` finds a module's width under any key spelling (oQ checkpoints write `language_model.model.layers.N...`, loaders ask for `model.layers.N...`) and refuses a checkpoint whose spellings of one module disagree; and `widen` re-packs codes at more bits, or a group at a smaller size, exactly. At the widths 1.0.9 serves nothing changes: the 4-, 6- and 8-bit lane and `affine_mm` sources preprocess to 1.0.9's text (168 layouts and formats), the row kernels give 1.0.9's bytes at 2, 4, 6 and 8 bits (301,056 outputs on an M3 Ultra and on an M5 Max), the lane kernels' outputs are 1.0.9's on every layout it runs (115 on an M5 Max, 13 on an M3 Ultra), and Nemotron on an M3 Ultra, which compiles these row kernels, gives 1.0.9's tokens drafted, resumed and concurrent. `tf-row-widths-check` and `tf-affine-ref` check every width against float64 and every row's bits in every window; @sethforprivacy ran them with `test-core-lane` on an M5 Ultra and @mrv777 on an M1 Max, both at 008abc0, all passing (#755). Thanks to @grantoverton.
- Qwen3.8-27B on a Mac serves mixed-width checkpoints such as TensorFold/Qwen3.8-27B-oQ4 and -oQ2: each loaded module is admitted at its own MLX width (2 to 8 bits, groups of 32, 64 or 128) against the kernels the chip runs, a fused stack whose members differ runs each member as its own product, the DFlash2 drafter borrows the target's embedding and head at their widths, and a mixed checkpoint times its own draft-window costs instead of reading a uniform checkpoint's. A uniform 4-bit checkpoint keeps 1.0.9's kernels, launches and window costs. Two changes of ours: a projection run that is not a whole number of 32-row tiles (a lone 48-row `in_proj_a` or `in_proj_b`) loads on the row kernels on every chip, which @sethforprivacy found on an M5 Ultra, where oQ4 was refused and oQ2 failed to load without it, and the 27B reads module widths through `core/quant`'s keys instead of its own copy. The oQ checkpoints rest on the contributors' runs: @grantoverton's on an M3 Ultra (in #756) and @sethforprivacy's on an M5 Ultra (his checks there at 8c05ac9, with that fix), each with drafted replies equal to `"draft": false`, resumed prompts equal to fresh ones and concurrent equal to solo. On an M3 Ultra the uniform 4-bit 27B with DFlash2, served by 1.0.9 and by this change in A B B A order, gave the same tokens in every case (17 drafted against `"draft": false`, 12 multi-turn replies also against a cache-off server, 8 concurrent cells), cold prefill from 2k to 32k tokens within 0.02%, and plain and prose decode within 0.12%; drafted code ran 4.5% slower at the same tokens with three more rounds a reply on each build's own timed window costs, and 0.35% faster with the two builds' tables swapped (#756). Thanks to @grantoverton and @sethforprivacy.
- Qwen3.8-27B's mixed-width checkpoints decode and prefill faster before tensor units (M1 to M4): projections at 2, 3, 5, 6 and 8 bits in groups of 64, and every member of a mixed stack, run on `simd_qmm`'s 8x8 tiles at their own width (`simd_qmm_bits`), with 2-bit codes masked in place as 4-bit nibbles are. On the author's M3 Ultra (at f738b48) oQ2 decodes 2.0x (code) and 1.6x (chat) faster and prefills 2.4 to 3.3 times faster, oQ4 1.3x, against float64 within the same bound; uniform 4-bit matrices keep `simd_qmm` and their tokens, and `tf-qwen27-widths` passes on an M3 Ultra here (10,575,872 values within 0.4815 of the bound). On tensor units the 27B's row matrices (the 48-row runs above) keep the row kernels and `simd_qmm` they were served with on an M5 Ultra, so the tiles change nothing there (#784). Thanks to @grantoverton.
- GLM-5.3-Flash on a Mac serves mixed-width checkpoints such as TensorFold/GLM-5.3-Flash-MLX-oQ2-MTP: each module at its MLX width and in mlx-lm's layout, split stacks as one product a member, 2-bit routed experts gathered on core `affine_mm` in prompt chunks and every other width on the shared row kernel. A uniform 4-bit checkpoint compiles none of the new pipelines and keeps its kernels; two Macs (TP2) and expert parallel still take 4-bit group-64 checkpoints only, and refuse others by name at load. The oQ checkpoints rest on @grantoverton's runs on an M3 Ultra and @sethforprivacy's on an M5 Ultra, both at 9777aeb (drafted equal to `"draft": false`, resumed equal to fresh, concurrent equal to solo), and @mrv777 ran the width checks on an M1 Max. Ours: a test that needs a GPU now skips without one, as the tree's other device tests do. No uniform GLM-5.3-Flash checkpoint fits one 256 GB Mac within the 70% load limit, so its uniform path was checked by kernel text and the row checks, not served (#773). Thanks to @grantoverton.
- GLM-5.3-Flash's mixed-width checkpoints run faster on Macs: prompt chunks run the absorbed `embed_q` and `unembed_out` heads as one `affine_mm` batch, and 5- and 6-bit products and split-stack members on `affine_mm`, which now reads 3-, 5- and 6-bit codes exactly; decode makes KDA's `f_b` and `g_b` dots inside `kda_rows`, runs the shared expert's gate, up and SwiGLU in one launch and the routed and shared experts in two, with the same bits; and core row projections read 2-bit codes in place. On the author's M3 Ultra (at 347f88a) oQ2 decodes 1.22x (code) and 1.13x (chat) faster and oQ4 prefills 1.33 to 1.37 times faster; @sethforprivacy's M5 Ultra checks at 347f88a pass. The 2-, 4- and 8-bit `affine_mm` sources are unchanged and the row kernels still give 1.0.9's bytes at its widths, so uniform checkpoints keep their tokens; `tf-glm-rows-check` and `tf-affine-ref` pass on an M3 Ultra here (#786). Thanks to @grantoverton.
- Qwen3.8-Flash-Next on a Mac serves mixed-width checkpoints such as TensorFold/Qwen3.8-Flash-Next-MLX-oQ2-MTP and -oQ3-MTP: each matrix is admitted and packed at its own MLX width (fused members grouped by width and widened exactly where a group needs it), and decode lanes, hyper-connections, experts, the embedding, the n-gram tables and prompt products run at that width, on GPUs with and without tensor units; an n-gram table's `weight_scale` is applied as oMLX does. A uniform 6-bit group-32 checkpoint keeps its recorded kernels and launches, but its pack is rebuilt once after the upgrade (the pack's identity now covers `config.json`). Speed-up mode across two Macs still takes 6-bit group-32 checkpoints only. Ours: Flash Next reads module widths through `core/quant`'s keys instead of its own copy. The oQ checkpoints rest on @grantoverton's runs on an M3 Ultra and @sethforprivacy's on an M5 Ultra, both at b29d032, and @mrv777 ran the width checks on an M1 Max. The uniform 6/32 checkpoint was not served for this change: its recorded kernels are unchanged, its 6/32 lane layouts give 1.0.9's output bytes on an M5 Max and an M3 Ultra, and `tf-flashnext-widths` passes on the M3 Ultra (#774). Thanks to @grantoverton.
- Qwen3.8-Flash-Next decodes faster on Macs without tensor units (M1 to M4): dense projections and hyper-connections run one input row a simdgroup, with a matrix-unit twin from 4 rows and four rows a simdgroup for 6- and 8-bit products at 2 to 4 rows, each checked against the per-row loop at load, and the draft depth is chosen by measured round cost. This changes the uniform 6-bit checkpoint's tokens on those Macs: its dense products' fp32 sums run in another order, inside the same float64 bound, and `FZ_M3_LANES=1` keeps the lane kernels and their tokens. Tensor units keep every kernel and launch. On the author's M3 Ultra (at 2759e70) the uniform 6-bit checkpoint decodes 1.06x (code) and 1.19x (chat) faster, oQ2 1.02x and 1.14x, prefill unchanged, with drafted equal to `"draft": false` and concurrent equal to solo; `tf-flashnext-widths`, its rows and rows-hc classes included, passes on an M3 Ultra here, 4,486 checks within 0.9947 of the float64 bound (#788). Thanks to @grantoverton.
- A host test checks that the native CUDA host forwards each lane-backend entry to the family's entry of the same name, once, so a forwarder can no longer call a neighbour's entry unnoticed (#800). Thanks to @Bizuayeu.
- Nemotron on CUDA adds each layer's residual and normalizes it in the shared kernels of `cuda/norms.cu`, and the family's own copy is gone. A bf16 row takes the 16-byte path by its width alone, a misaligned buffer is refused, and the reciprocal square root is an IEEE division and square root. The sums run in another order of the same precision, so a CUDA reply can part from 1.0.9's at a near tie; teacher-forced loss over seven public texts is unchanged within noise, and decode and prefill speed are level (#796). Thanks to @jschmied.
- Nemotron's NVFP4 prompts read 4% to 7.5% faster on a GB10 (2k to 64k tokens). The expert kernel's prompt rows take their warp's row tile count as a compile-time constant, so one mma body runs each count without a branch per tile; every teacher-forced row and served reply is bit for bit the same (#805). Thanks to @Bizuayeu.

## 1.0.9

- `tensorfold pull` finishes into a relative cache root (a relative `HF_HUB_CACHE` or `HF_HOME`), and `pull --exlr8` into a relative `--dir`. The shipped binary stopped at the first finished file with an assertion failure, because it moved files with a call that only takes absolute paths. The checkpoint CLI's tests now run with the safety checks the binary ships with, and a new test fetches an EXLR8 node's small and large files into a relative folder (#700). Thanks to @chaog992.
- The Flash Next recipe names the checkpoint the native engine serves on Macs, `TensorFold/Qwen3.8-Flash-Next-MLX-6bit-MTP`, with `--temperature 0`, says the 4-bit checkpoint is refused at load, and marks its other sections as the Python 0.6.6 engine's (#705). Thanks to @cwschroeder.
- The native CUDA host forwards every entry a family's lane backend gives it. It dropped `prefill_step`, `prepare_features` and `features`, so the lane core saw a backend that cannot run a prompt a chunk at a time: a CUDA family that can would have run every prompt whole, with other streams' decode waiting for all of it. No CUDA family in this release runs its prompt in chunks yet, so replies are unchanged, and a test now fails when a backend entry is added without being forwarded. In the author's runs of a GLM-5.3-Flash port on two GB10s that does (#548), a decode beside a fresh 32k-token prompt waited at most 1.7 s between tokens instead of 27.9 s (#742). Thanks to @Bizuayeu.
- The prompt cache keeps a state that several continuations resume, such as a turn sent again, a regenerated or edited reply, or an agent that starts each step from the same history. Once one continuation had kept its own longer state, the cache counted that history as superseded and freed it first when a later prompt needed room, so every later continuation read the whole history again and kept nothing there either. A state resumed again after a longer prompt kept a state extending it is now a branch point, freed only as the least recently used, while a conversation that only grows still frees its old turns first. The paged store takes the same rule. Replies are unchanged, since only the choice of which state to free changes. Served with Nemotron and a small cache (0.3 GiB on an M3 Ultra, 1 GiB on a GB10), two forks of a 3,962-token conversation each kept a longer state, and unrelated prompts followed until the cache had to free one: a third fork then resumed the history's 3,956 tokens, where 1.0.8 had freed the history and read it all again. A conversation that only grows resumed the previous turn's prompt every turn with and without the change, and every reply equalled the cache-off server's (#735). Thanks to @BadAd84.
- Nemotron's GPU samplers on Metal and CUDA read one sampling rule, built once from the request: 1 / T, top_p, the candidates' near window, ln(min_p), top_k and the seed. Before, Metal's host, CUDA's sampler and the CUDA tests each built their own copy of the same values. The kernels and their arguments are unchanged, so sampled replies are the same tokens, and host tests pin the Metal cfg row and the CUDA rule's layout. On an M3 Ultra and a GB10, Nemotron's seeded sampled replies to 8 prompts, and 12 more cells across temperature, top_p, top_k (0 to 3,000) and min_p, were the same tokens before and after, drafted and with `"draft": false` (#731). Thanks to @jschmied.
- CUDA has shared row kernels for every family: RMS norm rows, the residual add with its norm, a bf16 residual stream's add and norm with the 64-value group sums a 4-bit projection reads, gated head norms, and token rows from a 4-bit (MLX layout) or bf16 embedding table. Each has a float64 reference, and `tf-cuda-test norms` and `norm-rows` check them against it and check that every row count gives the widest run's bits. Nemotron's 4-bit token rows now run on the shared kernel when it serves with our own kernels rather than a captured Triton set, with the same bits as its own kernel, which is gone. A captured set keeps its own token rows, and Nemotron keeps its own norm kernels, whose sums run in another order; no family uses the shared norms yet. On a GB10, Nemotron's replies with our own kernels were the same tokens before and after, drafted and with `"draft": false`, and decode and cold prefill (2k to 32k tokens) were within 1% (#736). Thanks to @jschmied.
- FP8 (e4m3) and NVFP4 (e2m1 codes with e4m3 scales every 16 inputs) values and their float64 references live in one place on the host, `fp8.zig` and `nvfp4.zig` beside the other formats in `core/quant`. The CUDA tests and `tensorfold check-precision` decode through them instead of keeping three copies of the same arithmetic, which is unchanged, so no kernel and no reply changes. A reference refuses what it cannot read: a scale type other than fp32, bf16 or fp16, an empty projection, or an expert stack whose scales or global scales don't match its weights. Host tests check that every finite e4m3 code rounds to itself, that ties go to even and large values stop at 448, and FP8 and NVFP4 expert stacks against values decoded by hand. On a GB10, every kernel and the CUDA server built byte-identical with and without the change, and `tf-cuda-test quant-ref` and `modelopt` printed the same output, byte for byte (#730). The host now reads e4m3's two NaN codes, 0x7f and 0xff, as NaN, as the GPU's conversion does, where it read them as ±480; no checkpoint holds them. Thanks to @jschmied.
- `tf-metal-counters` (`zig build tf-metal-counters`) times GPU work on a Mac with the GPU's own counters and no model: three dependent FP32 operators, each timed between counter samples at its encoder's start and end, with GPU ticks turned into seconds from two readings of the CPU and GPU clocks rather than from CPU time. It checks the outputs against values computed independently and against an untimed run, bit for bit, and refuses to read, reset or free its samples while their command buffer runs. A GPU without the counters it needs is reported as unsupported, with no CPU timing in their place. On an M3 Ultra and an M5 Ultra, sampling at encoder boundaries works and sampling at dispatch boundaries is not supported, which the probe reports. No engine uses it: the Mac server built with and without it has the same code and data, byte for byte (#680, #676). Thanks to @akol1.
- The fragment check Nemotron and Flash Next run at every load on a Mac, which proves on the GPU that `nax.h`'s matrix fragments give the host's sums, now catches a transposed operand. Its test values, `(i * 7 + salt * 3) mod 5`, made every block of the transposed operand symmetric (its row pitch, 16, is 1 mod 5), so loading it as a plain one gave the same sums; values mod 13 leave no such block and keep every sum an exact small integer. A new GPU test runs the check and, before M5, the same check with the transposed load swapped for a plain one, which must fail. On M5 the multiply does the transpose, so there the test checks the layout alone. On an M3 Ultra the new test passes, and fails with the old values put back. Replies are unchanged (#744). Thanks to @harrisonfriia.
- GLM-5.3-Flash on a Mac runs that fragment check at every load too, right after its kernels compile, as Nemotron and Flash Next do: its prompt kernels and decode attention read the same fragments, so a GPU whose layout gives wrong sums now stops the load with `error.FragLayout` instead of serving wrong tokens. A load that passes adds one small dispatch. On an M3 Ultra with 8 of the 45 layers, a build whose check was made to fail stopped at load, and the real build's replies were the same tokens as before, drafted and with `"draft": false`, decode and cold prefill (2k to 32k tokens) were within 0.2%, and a warm load took 5.1 s on both builds (#745). Thanks to @harrisonfriia.
- The 27B on a Mac no longer copies each DeltaNet layer's recurrent state after a chain round. A plain decode step, a verified draft chain and a prompt chunk scanned each of the 48 DeltaNet layers' states (3 MiB of fp32 per stream) into a second buffer and then copied it back: about 288 MiB read and written for every decoded token, in one more dependent dispatch per layer. When a round's rows keep their slots, the scan now runs on the state where it is and only the convolution history is copied; a round whose slots move keeps the copy. The scan does the same arithmetic on the same inputs, so every output bit is unchanged (#711). Thanks to @jkuepker.
- The 27B's decode attention on an M5 runs fewer dependent dispatches. A chain of decode rows, as in a plain step or a verified draft chain, now attends to its own keys in the prefix kernel, so the tail kernel, its query repack and the gate dispatch go away: a one-row step runs 4 dispatches with 3 barriers in each of the 16 attention layers instead of 7 with 5. The tree-round merge loads its chunk partials ahead and applies the query gate itself with the same bf16 rounding, rows past a stream's last query are no longer written, and each tile's two head-dim halves run on their own simdgroups. Chunk partials, tile boundaries and merge order are the tail kernel's, so every output byte is the same; a round with a branching row, a stream that is not a chain, or a GPU without tensor units keeps the tail kernel. `tf-qwen27-attention-fused` also checks plans without a shared prefix, 5 to 8 streams and 16-row windows (#712). Thanks to @jkuepker.
- The 27B's DFlash2 drafts on a Mac wait less. The drafter's first command buffer starts after 6 operations instead of 40, its row copies go out as one dispatch, shared-context attention loads four keys before it folds them (in key order, with the same fp32 sums), and wide bf16 top-k rows are split over sixteen threadgroups. In the check tools' run path, a drafted round's cache and state commit also runs behind the next draft; the server still finishes it at once. Tokens, rounds and accepted drafts are unchanged. With #711 and #712, on an M5 Ultra (four runs a build, 256 tokens, one stream), greedy decode went from 406.1 to 417.0 tok/s on code and from 100.6 to 103.6 on prose, and seeded sampling from 294.0 to 316.9 on code and from 86.2 to 89.0 on prose; on an M3 Ultra (six runs), greedy code went from 150.6 to 154.7 and prose from 53.3 to 54.8. Prompt processing at 16k, 32k and 64k tokens on the M3 Ultra was 0.2 to 0.4% faster. Replies were the same tokens drafted and with `"draft": false`, on both builds, resumed and fresh, and concurrent and alone (#713). Thanks to @jkuepker.
- The Metal EXL3 projection reads each 16-bit trellis state without a branch: a shift and a masked carry from the next word give the same 16 bits as the old two-way window at every offset, 0 to 31, so the hoisted kernel's states, weights and outputs keep #681's bits. A new GPU test checks the window against the host's value for 35,040 pattern and offset pairs, and the existing fixtures still match (#718). Thanks to @mrv777.
- GLM-5.3-Flash's sparse attention runs on an M1. Its generated kernels (64 and 32 heads) now declare the 1,024 threads their caller launches; an M1 Max compiled them for 832, so the launch left their outputs at zero. Kernel bodies, dispatch sizes and tolerances are unchanged, and the regression tests now also check the pipeline's capacity and compare both kernels against an independent float64 reference (#704). Thanks to @mrv777.
- Living Weights trains Nemotron on an M1. `tf_train_ssm_back` now declares the 1,024 threads training launches per head; an M1 Max compiled it for 768, which could leave gradients unwritten with no command-buffer error. Arithmetic and dispatch sizes are unchanged, and new GPU tests check gradients, seeded checkpoints, shared groups and checkpoint boundaries, the production 64-head, 8-group shape included, against float64 and finite differences (#715). Thanks to @mrv777.
- Nemotron on CUDA runs a prompt in passes of up to 4,096 rows instead of 2,048-row chunks, so each pass reads the routed experts' weights once for twice as many rows. A row's bits do not depend on where a pass is cut, so replies and kept prompt states are unchanged; staggered segments, layer dumps, lessons and a pass that would hold more prompt-cache marks than the scan arms at once (16) keep 2,048-row chunks, and the startup line says "prompts in passes of up to 4096 rows". On a GB10 with Nemotron 3.5 Lightning (MLX 4-bit), cold prompts of 8k, 16k, 32k and 64k tokens prefill 7.2%, 6.8%, 6.3% and 5.4% faster, and 2k as before (#720). Thanks to @plotarmordev.
- `tf-cuda-test prompt-cuts` checks Nemotron's CUDA prompt states against one uncut pass: a pass that keeps states inside chunks and at their ends, then a pass resumed from every keep with the key and value rows past it filled first, comparing the states, the MTP head's caches, the last hidden row, the logits and the first token. The checks come from #721 and #722, whose changes 1.0.8 had already made in its own form, and on a GB10 they pass at 3,073, 4,096, 4,097 and 8,193 tokens on the MLX 4-bit and NVFP4 checkpoints. Thanks to @plotarmordev.
- Nemotron on CUDA prefills each reply in the background for the next turn when the prompt cache is on, as the Mac engines do: after a reply, the conversation through it and the next turn's opening run as a background pass that steps aside at its next chunk for a foreground request, so the next turn resumes after the reply instead of reading it again. On a GB10, a second turn resumed 7,366 of its 7,389 prompt tokens where the build before it resumed 7,228. When the next request arrives before the background pass has run, the pass steps aside and keeps nothing, so that turn resumes from an older state: in the same chat, a regenerated third turn resumed 7,366 tokens where the build before it resumed 7,540 (#723). Thanks to @plotarmordev.
- Nemotron on CUDA no longer makes a request wait for the background pass that prefills a reply for its chat's next turn. The pass starts only once the engine has had no other work for 150 ms, so a request sent the moment a reply ends goes first, and the pass is dropped before it reaches the GPU. On a MoE every prompt chunk reads most of the experts' weights, so even a 20-row pass held a GB10 for about 45 ms. A pass that is running steps aside after its current chunk, now at most 256 rows, and keeps the state it reached. Since a pass may not run at all, each turn keeps its own history state again, as in 1.0.8, so back-to-back and regenerated turns resume as they did there. Replies are unchanged. On a GB10 with Nemotron 3.5 Lightning (MLX 4-bit), a new chat's ~1,000-token first turn sent right after another reply started after 0.199 s, as in 1.0.8 (0.200 s) where the first merge of the background pass took 0.240 s, and longer ones kept #720's gain: 6% sooner than 1.0.8 at ~10k tokens and 7% at ~20k. In chats with a second between turns, later turns resumed past each reply and started 2.0-2.2x sooner than in 1.0.8.
- Nemotron on CUDA times the draft-depth rule's window costs on the window a drafted round verifies: the pending token at the prompt's end, the MTP head drafting first as in a round, then the text's own next tokens as the window's drafts. 1.0.8 advanced a token before timing. The window's drafts are never the head's own chain, which loops past its confident levels (" the river bank, the river was still the same river"): rows that repeat a token share experts, and such windows read 7-10% under what decoding pays at 8 to 11 rows. Replies are unchanged. On a GB10 the table's shape is within 2.8% of what decoding pays, and over 16 prompts the mean decode speed is within 0.4% of 1.0.8's table for code and prose, greedy and sampled.
- `/v1/responses` accepts OpenAI's `include` values (such as `reasoning.encrypted_content` or `message.output_text.logprobs`) and ignores them, where it used to refuse any `include`, so clients that always send it can call the server. A value that is not one of OpenAI's names is still refused (#759). Thanks to @Bizuayeu.
- GLM tool calls that the model wrote slightly wrong still parse: an argument key written without its `<arg_key>` gets it back, and a call the end token cut off inside its value is closed when the closed call then parses strictly. A key with no value, a tool not offered, or text after an argument still stays as reply text. The repairs and their cases come from @MiaAI-Lab's #285 (#761). Thanks to @Bizuayeu and @MiaAI-Lab.
- The native server's tokenizer keeps the ids of long text pieces between added tokens (up to 64 MiB), so a chat's earlier messages are not tokenized again: each request renders its chat up to three times, and every turn sends the earlier messages back. Encoding gives the same ids. On a GB10 with Nemotron, the server's time before the prompt pass on a later turn fell from 12.6 to 1.6 ms at 12k tokens and from 41.5 to 2.3 ms at 35k, with every reply the same. Every family the native server serves goes through this tokenizer. On a GB10 and an M3 Ultra, `/tokenize` gives the same ids as the build before it for every turn of two five-turn chats and for three long documents (Nemotron on both, Qwen3.8-27B on the Mac), and the tokenizers of Nemotron, Qwen3.8-27B, Qwen3.5-2B, Flash Next and GLM-5.3 give a fresh encode's ids through the memo; the tokenizer's own tests now run in `test-cuda-host` (#767). Thanks to @plotarmordev.
- Nemotron on CUDA drafts every stream of a shared round in one batch: each head level runs one forward with a row per stream still drafting, where each stream's head used to run its levels one row at a time. Drafts and their confidences equal the one-at-a-time ones to the bit, greedy and sampled, so replies are unchanged. On a GB10 with distinct prompts, 400-token replies finish 5% sooner at 2 streams, 7% at 4 and 10% at 8 (315 against 282 tok/s); a lone stream is unchanged. A batched head runs with a captured Triton set too: it normalizes the streams' last rows in one launch on aligned rows, as that set needs. A build that drafted each batched stream again alone found no draft id or confidence that differed in 4,300 rounds and 34,460 levels (MLX 4-bit with our kernels and with the captured set, and NVFP4). Together with #769, #770 and #771, on a GB10 (MLX 4-bit, distinct prompts, 256-token replies) aggregate decode rose 4.4-5.5% at 2 streams, 9.4-11.6% at 4 and 11.8-14.7% at 8 over the build before them, every reply equal to its solo run (#768). Thanks to @plotarmordev.
- A shared round prices each stream's drafts by the head steps they take, apart from the round's own overhead, and a head that drafts every stream in one batch costs the deepest stream's steps. The overhead learned before also held the steps of the depths it was measured at, so it kept the depths it saw. On a GB10 with Nemotron's batched heads and distinct prompts, 4 streams finish 3.3% to 3.5% sooner across three sessions and 2, 3 and 6 streams 0.6% to 2.6%, with the same replies; 8 streams are unchanged. A family whose head drafts one stream at a time pays a head step a draft: on an M3 Ultra, Nemotron's shared rounds at 2, 4 and 8 streams measured within 3% of the build before it either way (a mean of +0.8%) with the same replies, and the 27B, whose budgets carry no head steps, within 1% (#769). Thanks to @plotarmordev.
- Nemotron on CUDA runs a shared round's per-stream steps for all its streams at once: each Mamba layer's conv and scan, and each attention layer's key write, chunks and merge, take one launch for every stream instead of one per stream, each stream still on its own state, caches and position. Every stream's rows equal its one-at-a-time ones to the bit, so replies are unchanged. On a GB10 with distinct prompts, 400-token replies finish 5% to 8% sooner at 8 streams and 3% at 4 across sessions; one and two streams are unchanged. `tf-cuda-test glue` compares the shared-window kernels with the one-stream ones byte for byte, for eight conv and scan shapes and eight attention shapes in every slot of eight streams and in two- and three-stream windows (#770). Thanks to @plotarmordev.
- Nemotron on CUDA keeps more of each decode step's loads in flight: the MoE sum loads a row's eight slot values before adding them, the Mamba scan loads every step's inputs before its steps, and an attention window of several rows loads its next key tile while it computes the current one. The values and the order of every sum are unchanged, so replies are unchanged. On a GB10, one 400-token reply decodes 2% faster, and at 56k and 112k tokens of context 3% and 5% faster. On a GB10 with MLX 4-bit, a lone stream decoded 1.9% to 2.4% faster over eight prompts, greedy and sampled, on a shared window-cost table and on each build's own, and cold prompts of 2k to 64k tokens prefill as before (within 0.7%). `tf-cuda-test glue` now checks one-row windows as well, which keep the plain chunk kernel (#771). Thanks to @plotarmordev.
- Qwen3.8-27B serves on Apple's GPU generation 18 (M6). A Mac mini M6 (12-core GPU, 32 GB) ran the 27B with its DFlash2 drafter on 1.0.8 with this one change: drafted replies equal to `"draft": false` byte for byte at 16k and 32k contexts, thinking budgets cut where asked, long-context recall, no swap, and the same reply hashes as earlier builds on that Mac. Later generations still refuse until someone runs them (#643). Thanks to @RS91Dev.
- The 27B and Flash Next on a Mac keep a prompt state inside prompts under 4,096 tokens, where they kept none: the history's mark, at the last chunk end the prompt pass cuts anyway, so it adds no prompt call. A repeated first turn now resumes, and so does a follow-up with thinking on, whose reply state never prefixes the next turn because the template drops the reasoning. On an M3 Ultra at the default cache budget, a 27B follow-up of about 2,900 tokens with thinking on starts in 0.4-0.5 s instead of 10.4-10.6 s, and a repeated 1,600-token first turn in 0.18 s instead of 5.5 s; on an M5 Ultra, Flash Next's follow-ups of 1,000-3,000 tokens start in 0.08-0.10 s instead of 0.35-0.82 s. Replies are byte for byte the same, and first turns take under 0.5% longer. A short prompt's mark inside its request's shared system block is kept as the block's state, so the request's own reply state no longer evicts it first.
- On a Mac, a Nemotron MoE layer that Living Weights taught runs its pocket as two dispatches beside other work, where it ran three after the shared expert, each behind a barrier: `tf_pocket_in` (the dot product and squared relu in one kernel, adding in the old kernel's order) runs beside the router and the shared expert's up projection, and the pocket's output beside the routed experts' down projection. Each sum keeps its order, so replies are unchanged. On an M5 Max, `tf_pocket_in` takes 4.6 to 5.6 us a call, under the 21 us of the up projection beside it. On an M3 Ultra, a folder taught two facts gave the same replies token for token, drafted and with `"draft": false`, and decoded 8.2% faster greedy and 8.3% sampled over eight prompts; the kernel test is byte-equal there too (#775). Thanks to @ThinkOffApp.
- `prompt_logprobs` on CUDA reads its prompt rows through the head 256 rows a pass instead of 16, so the head's weights are read once for every 256 rows, into a logits buffer of its own (64 MiB, made at the first such request; without the memory it keeps 16-row passes). The rows are unchanged to the bit. On a GB10, the extra cost of `prompt_logprobs` on an 8,741-token prompt fell from 0.70 s to 0.13 s (2.03 s to 1.46 s in all at 0 alternatives, 2.53 s to 1.79 s at 20), and on a 3,377-token prompt from 0.27 s to 0.05 s. On a GB10 the rows were byte-equal to the 16-row passes at 300, 3,377, 4,097 and 8,741 tokens with 0 and 20 alternatives, on MLX 4-bit (our kernels and the captured set) and NVFP4. Over four servers a build (MLX 4-bit), the extra time at 8,741 tokens fell from 0.71 s to 0.12 s at 0 alternatives and from 1.21 s to 0.47 s at 20, and at 3,377 tokens from 0.29 s to 0.06 s. The buffer stays for the server's life once made (#776). Thanks to @plotarmordev.
- Nemotron on CUDA decodes a lone request that asks for `logprobs` on its lone driver, as it does requests without them: the driver commits each round's kept rows as the lane core's windows read them, so the rows and tokens are unchanged. On a GB10, a 400-token greedy reply with `logprobs` costs 0.3% more than one without at 0 alternatives, 0.9% at 5 and 3.1% at 20, against 4.6%, 5.6% and 8.4% before. On a GB10 (MLX 4-bit with our kernels and with the captured set, and NVFP4), the lone driver's rows and tokens equalled the lane core's byte for byte at 0, 5 and 20 alternatives, greedy and seeded sampled, with thinking on and off, streamed and not, and equalled `"draft": false`. Over four servers a build, a 400-token reply with `logprobs` cost 0.4%, 1.4% and 4.1% more than one without, against 4.6%, 5.6% and 8.9% before (#777). Thanks to @plotarmordev.
- Nemotron on CUDA decodes a lone request with a thinking budget above 32 tokens, or with `--loop-guard`, on its lone driver, which hands the stream to the lane core just before the budget's cut or a loop guard's close, so the close is forced as before and replies are unchanged. On a GB10, 700-token thinking replies with a 4,000-token budget finished 3.3% and 8.1% sooner, with a 400-token budget that cuts 3.6 to 4.2% sooner, and with `--loop-guard` 4% and 8% sooner. On a GB10 (MLX 4-bit and NVFP4), thinking budgets of 33, 48, 400, 1,000 and 4,000 tokens gave the lane core's replies token for token, greedy and seeded sampled, cut at the same token, and equalled `"draft": false`; the short budgets went to the lane core just before their cut and the long ones stayed on the lone driver to the end. With `--loop-guard`, prompts that make the reasoning repeat a token stopped at the same token with the same period as before (15 of 24 replies over the two formats), and every reply equalled the previous build's and `"draft": false`. Over four servers a build, 700-token thinking replies with a 4,000-token budget finished 6.3% and 8.7% sooner and one cut at 400 tokens 4.0% sooner (#778). Thanks to @plotarmordev.
- Nemotron on CUDA decodes a lone structured-output request (`response_format`, a required tool call) on its lone driver: each window's chain is cut and grown by the grammar and its rows masked as the lane core's are, so replies are unchanged. On a GB10, 500-token JSON replies finished 8% sooner under `json_object` and 13% under a JSON schema, and required tool calls 14% sooner. On a GB10 (MLX 4-bit with both kernel sets, and NVFP4), a JSON object, two JSON schemas, a regex, a choice, required and named tool calls, and a schema and a required call after a 300-token thinking budget all gave the lane core's replies token for token, greedy and seeded sampled, and equalled `"draft": false`. Over four servers a build, a 370-token `json_object` reply finished 4% to 7% sooner and a required tool call 15% sooner (#779). Thanks to @plotarmordev.
- Nemotron on CUDA hands the lane core's last live stream back to its lone driver once the requests beside it finish and nothing waits: the driver resumes from the round the lane core drafted, so replies are unchanged. On a GB10, an 800-token greedy reply started beside a short one finished about 5% sooner; seeded sampled replies were unchanged. Only a lone driver that resumes a stream gets one back: on a Mac, Nemotron's and the 27B's lone drivers open every stream they are given, so a stream the lane core holds stays there to its end, as before. On a GB10 (MLX 4-bit with both kernel sets, and NVFP4), replies started beside a short one equalled their runs alone, greedy and seeded sampled, with `logprobs`, a JSON object and a thinking budget too, and 2, 4 and 8 concurrent requests equalled their solo runs; over four servers a build, an 800-token reply beside a 10-token one finished 1% to 2% sooner. On an M3 Ultra, Nemotron and the 27B kept concurrent replies equal to solo at 2 and 4 streams (#780). Thanks to @plotarmordev.
- The 27B on a Mac builds its Neural Engine prompt share only when the share fits under the 70% load limit beside the loaded model. The share keeps an fp16 copy of 3,072 MLP columns of every layer, 5,760 MiB, outside the GPU's own count, and on a 32 GB Mac it took the server into swap for about 5% faster prompts (#643, reported by @RS91Dev). Such a Mac now runs prompts on the GPU alone and says so at load; with the 4-bit checkpoint, Macs with 48 GB or more keep the share.
- `--cortheon` puts Cortheon's reasoning program and web research inside the native server, for chat completions, `/v1/responses` and `/v1/messages`, with no change for clients. The model gets Cortheon's stages for its task type and two tools the server runs itself, `cortheon_search` (DuckDuckGo's HTML results, or Brave's API with `BRAVE_SEARCH_API_KEY`) and `cortheon_fetch`, whose calls the client never sees. A question about current or version-specific facts, or a request to build with an outside library or API, is researched before the model starts: the model writes up to three queries, and the server reads up to three of the best pages. A coding task that changed files after its last test is asked once to run it before finishing, and a researched answer without a URL is asked once for its sources. Web text loses sentences that read as orders to the model, and reads reach public addresses only, each redirect checked, pinned to the checked address, with TLS verified, 2 MiB and 15 seconds at most. The rounds a client never saw are kept and put back in front of their reply on the next turn, so the prompt cache resumes it. Without the flag every reply is unchanged. See [Cortheon mode](docs/cortheon.md).
- Flash Next loads in Debug and ReleaseSafe builds of the native engine. `config.pleRef` built its n-gram multipliers with `golden * (i + 1)`, which overflows 64 bits and panicked those builds at load; it now wraps, as the seed's addition beside it does. Release builds computed the same values before and after (#783). Thanks to @grantoverton.
- Nemotron and Qwen3.5-2B on a Mac refuse `--speed-up` at startup, where they took it and did nothing; the 27B's refusal now reads the same way, and Flash Next, GLM-5.3-Flash and GLM-5.3 still take it. A CUDA build refuses `--speed-up`, and the CUDA server refuses `--prompt-cache-over-cap`, and `--drafter` for a family that drafts with its own MTP head, before it loads anything, instead of ignoring them (#733). Thanks to @jschmied.

## 1.0.8

- Nemotron on CUDA keeps and resumes prompt states at any row instead of only on the 2,048-row grid, so a conversation resumes from where its last turn's history ended, and chats of 2,048 tokens or fewer resume too. Every kernel a prompt chunk runs gives a prompt row the same bits wherever the prompt is cut into chunks: dumps of every layer's rows, the final states, the MTP head's caches and the first token were byte-equal at 17 cut patterns on a GB10 and an RTX PRO 6000, with the built-in kernels and with the captured GB10 set. A state kept inside a chunk costs no extra prompt call: as the chunk's scan passes that row it stores the Mamba state there, into a buffer the cache keeps free, and the key and value rows are copied once the chunk is queued. Those states were byte-equal to the ones a chunk ending at the same rows leaves, at the same 17 patterns on both GPUs. On a GB10, turns 2 to 5 of chats from 350 to 16,000 tokens started 1.7 to 2.8 times sooner (medians 0.09 to 0.11 s, against 0.15 to 0.30 s). Cold first turns took as long as before from 10,000 tokens, and 1 to 3 ms longer (1 to 2%) under 1,400 tokens, which now keep two or three states where they kept none; on an RTX PRO 6000 they were within 1.1% at every length (A B B A, eight rounds of prompts from 330 to 27,600 tokens). A first turn keeps more states than on the grid: where the user's message starts, and 512 and 2,048 tokens before the end of a long system prompt. Conversations that share a system prompt share those states; with a different system prompt in every chat, the 16 GiB default kept about the last 100 of 300 two-turn chats ready to resume, where whole-window states left room for about 25, and a second turn resumed 2,607 of its 2,647 tokens instead of 2,048 (medians). Replies equal the cache-off server's token for token, drafted and with `"draft": false`, greedy and seeded sampled, alone and four chats at once (#670). Thanks to @jschmied.
- On CUDA, a kept Nemotron prompt state holds what its prompt needs: each attention layer's and the MTP head's key and value rows up to the prompt's length, and the Mamba states. It used to copy the whole window's caches. For Nemotron 3.5 Lightning a state is 48 MiB of Mamba states plus 7 KiB a prompt token of key and value rows, each part counted in the whole 2 MiB pages the driver allocates: 62 MiB at 2,048 tokens, where every state took 543.7 MiB at a 70,000-token window. The cache keeps four Mamba buffers of its budget free for the next states, 192 MiB of 16 GiB, so a state kept inside a chunk allocates nothing before the chunk runs: a fresh 48 MiB allocation takes 2.1 ms on a GB10. The 16 GiB default held 258 states instead of 30. Replies and decode speed are unchanged.
- Qwen3.8-27B on a Mac keeps its weights in memory once. The checkpoint's projections and LM head stay in their files until load repacks them into the layouts the kernels read, and the 4-bit DFlash2 drafter reads its bf16 layers once, into its 4-bit copies, so a served 27B with its drafter takes 17.6 GiB less from load on: 26.5 against 44.2 GiB on an M5 Max and 21.8 against 39.4 GiB on an M3 Ultra at the default 32,768-token context. Replies are the same tokens, at the same speed. A round the GPU fails, out of memory for example, now ends only the requests it held and logs Metal's error, and later requests run; before, every later request failed (#643). Thanks to @RS91Dev for the report and the analysis.
- GLM-5.3-Flash on one Mac with `GLM_POOL=0`, a window a stream, copies a kept prompt state's prefixes out of its slot before a new stream writes over them, when the prompt cache's budget has room, so that conversation resumes later instead of reading its prompt again. A copy takes about 18 KB of the budget a prompt token. With 8 of the 45 layers loaded and `--parallel 4`, six conversations taking turns resumed 32,531 of 46,465 prompt tokens and no restore failed, where 1.0.7 resumed 15,466 and 6 restores failed; the default shared pool resumes the same 32,531. Every reply was unchanged. The shared pool, whose kept prefixes already hold their blocks, is unchanged (#644). Thanks to @BobClawblaw.
- GLM-5.3-Flash on two Macs copies kept prompt states out of their slots before a new stream writes over them, as one Mac does with `GLM_POOL=0`, so a busy pair keeps other conversations' prefixes. The first Mac takes the states the prompt cache's budget has room for, never evicting during a prompt pass, and sends their ids; the second copies its share of the same states. Each Mac holds the whole MLA prefix of a copied state, about 18 KB a prompt token. On two M5 Ultras, six conversations taking turns on four streams resumed 32,526 of 46,301 prompt tokens and no restore failed, where 1.0.7 resumed 15,430 and 17,745 in two runs, with 6 and 5 failed restores. After the release gate's exact, chat, concurrency and behaviour phases, a prompt A, an unrelated B and A again resumes 3,165 of A's 3,181 tokens, where 1.0.7 read them all again, and no restore in the session fails, against 4. That was 1.0.6 and 1.0.7's known issue. Replies, drafted, resumed and concurrent alike, equal 1.0.7's, and decode speed is unchanged. It extends #644. Thanks to @BobClawblaw.
- A new GLM-5.3-Flash stream takes the least recently used slot: its kept prompt state's own slot when that is free, else a free slot holding no kept state, else the one whose newest kept state was kept or restored longest ago. 1.0.7 took the free slot holding the fewest kept states. With the copies above, the pick decides whose states a new stream copies out, and whose go stale once the prompt cache's budget is full: those used longest ago. It extends #622. Thanks to @BobClawblaw.
- `logprobs` on streamed chat completions and on `/v1/completions`, on the native CUDA server. A stream's chunks carry the rows of the tokens their `delta.content` completes, so the rows joined over a stream are the whole reply's, answer-only with thinking on; `/v1/completions` takes the legacy integer `logprobs` (0 to 20) and answers with `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`, streamed or not. On a GB10, the rows joined over each stream equalled the whole reply's bit for bit, and every row stayed within 2e-6 of a float64 reference (#645, #449). Thanks to @plotarmordev.
- `prompt_logprobs` on nonstreamed `/v1/completions`, on the native CUDA server, in vLLM's form: `null` for the first prompt token, then each prompt token's `logprob`, `rank` in the whole vocabulary and `decoded_token`, followed by up to 20 best tokens. The prompt pass reads every row through the head on the GPU, so such a request prefills its whole prompt rather than resuming a cached prefix, and chat, streamed requests and other engines refuse the field instead of answering with an empty list. On a GB10, every prompt row stayed within 2.1e-6 of a float64 reference with its rank exact, and `prompt_logprobs: 20` on a 2,931-token prompt took 0.83 s where the same prompt without it took 0.44 s. Requests that ask for neither field keep 1.0.6's tokens and speed (#647, #449). Thanks to @plotarmordev, to @Bizuayeu for the spec in #399 and to @jetnet for asking in #298.
- The opt-in HIP runtime has events, timed or for ordering only, a stream that waits on another stream's event, and the device's free and total memory, as the CUDA runtime does; a query that finds work still queued reports it unfinished instead of failing. Its GPU tests check that a stream waiting on an event reads the value written before it, and they passed on gfx1030, gfx1100, gfx1151 and gfx1201 cards in contributors' runs. No model runs on HIP yet (#630). Thanks to @jkuepker, and to @BlivionIaG and @ThinkOffApp for the runs.
- Chat templates can pass a mapping as keyword arguments, `**mapping`, to macros, functions and filters, as Jinja2 does, with string keys only and as the call's last argument. A non-mapping, a key the call already names, or an argument after the mapping fails as it does in Jinja2, and so does a call that names one keyword twice, which used to take the last value. Nemotron 3.5 Lightning's own template, rewritten with seven such calls and served with `--chat-template`, gave the same token ids as transformers on five conversations and the same replies as its stock template; the server refused it at startup before (#648). Thanks to @akol1.
- An engine can report that it cannot enforce a thinking budget, and the native server then refuses a positive one with a 400 before it opens a stream or hands the request over: the request's `thinking_budget`, `thinking.budget_tokens` on `/v1/messages`, or `--thinking-budget` when the request leaves the field out or sends 0, while thinking is on. No engine in this release reports that, so replies are unchanged; Nemotron's with and without a budget were the same tokens as before. A gate build whose engine reported no support refused whole, streamed and `/v1/messages` requests before the engine saw them, and served budget 0 and thinking off (#649). Thanks to @akol1.
- Whole chat completions keep the prose a model writes before its tool calls in `message.content`, as streamed replies already did; before, `content` was `null` whenever a call was present. Whole `/v1/messages` and `/v1/responses` replies carry it as a text block or a message item before the call, and a stored response keeps it for `previous_response_id`. A reply with only calls still has `null` content, and reply tokens are unchanged: on Nemotron with thinking on, the replies that wrote a sentence before their call were the same tokens before and after, drafted and plain. Qwen3.8-27B's background prefill of the next turn now renders the prose too, so it matches what a streaming client sends back: such a turn resumed 346 of 369 prompt tokens, against 341 before, with the reply a server with the prompt cache off gives (#650). Thanks to @akol1.
- When an engine runs a prompt pass a chunk at a time between rounds, the lane host now gives the next chunk to a foreground prompt before a background one, then to the prompt with the fewest tokens left to run (the oldest of equals), so a short request no longer waits for every chunk of a long prompt admitted ahead of it, and a foreground request no longer waits for a background prompt's whole pass. No engine in this release fills prompts in chunks yet, so on Nemotron the order changes nothing: on a GB10 and an M5 Max every reply equals the build without it, and three short prompts sent 0.2 s after a long one wait for its whole pass with both builds (on the GB10, about 3 s behind 20,000 prompt tokens against 0.11 s alone). In the author's runs on a HIP engine that does fill in chunks (#631), the slowest short request behind 8,192-token prompts got its first token after 0.73 s instead of 11.4 s, and the long prompts finished a little later (#651). Thanks to @BlivionIaG.
- On CUDA, `sample.cu`'s keyed draws and logprob rows launch through one shared module, `cuda/sample.zig`, so a second CUDA family can draw by the same rule as Nemotron and the Metal engine without importing Nemotron. The kernels and their launches are unchanged: on a GB10 and an RTX PRO 6000, seeded sampled replies over four seeds and five temperature, top_p, top_k and min_p settings, greedy replies, logprob rows and `prompt_logprobs` rows equal the previous build's, and decode speed is unchanged (#654). Thanks to @jschmied.
- The native CUDA server refuses `--learn` at startup, and `--learn-dir` and `--learn-gib`, which turn it on, with one line: `--learn learns prompt prefixes on Macs only: serve without --learn, --learn-dir or --learn-gib on CUDA`. Learned prompt prefixes are kept on disk by the Mac engines only; before, a CUDA server took the flag, kept nothing and said nothing. The refusal comes before the driver opens or the model loads.
- On a Mac, Qwen3.8-27B and Qwen3.5-2B refuse `--learn` at startup too, and `--learn-dir` and `--learn-gib`, which turn it on, with one line that names the model. The 27B's reads `--learn learns prompt prefixes for Nemotron, Flash Next and GLM-5.3-Flash only: serve Qwen3.8-27B without --learn, --learn-dir or --learn-gib`. Neither engine keeps prompt states on disk; before, both took the flags, kept nothing and said nothing. The refusal comes before the model loads.
- A Mac server whose startup fails after its idle keepalive started, out of memory for example, now stops the keepalive and frees what it took before the engine closes. Before, the keepalive's thread went on committing command buffers to the engine's queue while the engine was freed under it.
- On a Mac, the prompt cache's default budget stops at 16 GiB for Nemotron, Flash Next and Qwen3.8-27B, so a server leaves the rest of the memory to other apps. It used to take all that 70% of RAM leaves once the server has loaded, less 2 GiB for prompt buffers: on a 128 GB M5 Max, 68.9 GiB for Nemotron and 45.9 GiB for the 27B with its drafter. Where less is free, the default is still all of it. `--prompt-cache-gib` still sets any size up to that room, or past it with `--prompt-cache-over-cap`, and `0` turns the cache off. The startup line says so, for example `prompt cache: 16.0 GiB from 68.9 GiB free under the 70% cap (...); 16 GiB by default: --prompt-cache-gib takes more, up to what is free`. Replies are unchanged: on the M5 Max, Nemotron's drafted replies equalled `"draft": false` and the previous build's tokens on 17 prompts, greedy, sampled and thinking, and two chats resumed from the cache equalled the cache-off server's. GLM-5.3-Flash and Nemotron on CUDA already kept 16 GiB by default.
- On a Mac, GLM-5.3-Flash's shared cache pool no longer holds every request behind one that waits for room. A request that fits only once the running streams leave used to stop the whole queue; now a later request that fits beside the running streams goes first, and once the streams the waiting request waits on have ended nothing passes it, so it still runs next. With 8 of the 45 layers on an M5 Ultra at `--context 8192`, three short requests sent behind a 6,000-token request that fits only alone answered in 0.2 to 0.3 s while a 3,000-token reply ran, where they waited 12.3 to 12.5 s for that reply to end. In the same queue, a request the engine has no memory for yet is tried again whenever another request ends, where the engine used to keep the lane count it had at that moment for good; one with nothing else running fails at once with a message instead of keeping the engine busy forever; and a structured request that waits for memory frees its grammar each time. Replies are the same tokens.
- Qwen3.8-27B and GLM-5.3-Flash answer every turn whose prompt and `max_tokens` fit `--context`. The server gives a request that leaves `max_tokens` out the rest of the window, so each turn of a conversation within 4,096 tokens of `--context` asks for all of it. The 27B refused anything past `--context` less 16 rows, and GLM's shared pool, which keeps whole 256-token blocks, anything past 8,171 tokens at `--context 8192`. Both refusals came after the server had accepted the turn, as HTTP 500 (`the prompt and max_tokens do not fit this server's --context`), which clients retry instead of compacting. The 27B's slots now hold 16 rows past `--context` for a last draft window, and GLM reports the window its pool holds, so the server clamps `max_tokens` to it and refuses past it with a context-length error. At `--context 8192`, a 7,237-token prompt without `max_tokens` got its 60-token reply from the 27B on an M5 Max, and a 7,264-token one its 907 tokens from GLM on an M5 Ultra, where both got a 500. The 27B's replies are the same tokens (34 exact and 12 chat replies on an M3 Ultra), and its slots take 1 MiB more each.
- A Qwen3.8-27B stream that needs a slot no stream has used yet frees kept prompt states first, least valuable first and never the one it resumes, before it waits for another stream to end. Kept states are Metal buffers of their own, so a full prompt cache could hold the memory a new slot needs and keep later requests waiting for the slots already in use. With the 16 GiB default that takes a Mac with less memory or a larger `--prompt-cache-gib`: Metal leaves 107.5 GiB of an M5 Max's 128 GiB, so it does not happen there. A slot that still does not fit logs what it needs and what is free.
- GLM-5.3-Flash on one Mac resumes a long conversation's next turn from its kept prefix. When the shared pool had no free run long enough for the new turn beside the kept prefixes, it gave prefixes up oldest first, the one being resumed included, so a conversation longer than half of `--context` read its whole prompt again whenever another conversation's prefix was kept. Now the turn starts on its own prefix's blocks when nothing else lies there. With 8 of the 45 layers at `--context 262144`, conversations of 110k, 150k and 190k tokens one after another resumed 109,565, 149,983 and 190,067 tokens on their second turns in 0.3 to 0.4 s, where the build before resumed only the first and read the other two again (14 and 18 s). The replies were the same tokens.
- The server binary takes Zig's std options from the backend built into it when the backend declares them, and the defaults otherwise. The HIP backend needs this for RCCL at `--tp 2`: RCCL and HIP start threads of their own, which Zig's per-thread alternate signal stack leaves too little room to start, so that backend can turn the stack off for its own binary (with the RCCL work in #655). Metal and CUDA declare none and build as before (#696). Thanks to @BlivionIaG.
- The cluster layer's leader refuses to draw from a row of logits holding a NaN or an infinity, greedy or sampled, with `NonfiniteLogits`, as Qwen's draws already do. A NaN broke the sampler's sort order, which panicked in safe builds and could crash a fast one, and other such rows still drew a token, sometimes the NaN's own id. Only the cluster's tests build a leader so far, so no served model reaches it yet (#658). Thanks to @chaog992.
- A streamed `/v1/messages` reply's `message_start` carries the prompt's size in `usage.input_tokens`: the whole prompt the engine runs, after `--compact-at` compaction when that applies, with the cache fields 0. It used to be 0, so a client that reads the size there showed an empty context. The final `message_delta` keeps the engine's split into `input_tokens` and `cache_read_input_tokens`, as before. On Nemotron, on an M5 Max and a GB10, the head matched `count_tokens` and the delta's sum on every streamed request, and with `--compact-at` it named the compacted prompt the engine ran (#672). Thanks to @kky42.
- Nemotron, on Macs and on CUDA, keeps prompt states for prompts under 4,096 tokens, so a short conversation's next turn resumes from where the last turn's history ended instead of reading the whole prompt again. The 4,096-token floor is there because keeping a state can cost an extra prompt call, but Nemotron keeps states without one: on a Mac at chunk starts its prompt pass makes anyway, as GLM-5.3-Flash already does, and on CUDA at any row (see the first entry above). On an M5 Max, turns 2 to 5 of chats under 2,800 tokens started in 0.19 to 0.31 s instead of 0.66 to 0.85 s; CUDA's figures are in the two entries above. Replies are the same tokens, and a first turn's prompt pass on a Mac takes about 0.4% longer to keep its state. Short chats now fill the prompt cache up to its budget (16 GiB by default) and evict as long ones do: a state is about 60 MiB on a Mac and 50 to 62 MiB on CUDA. Flash Next and Qwen3.8-27B keep the floor (#669). Thanks to @jschmied.
- Tool calls inside a legacy DSML `tool_calls` envelope stay inside it, in whole replies and streams alike. A `<tool_call>` or JSON call written in an envelope's arguments is an argument, and one in an envelope the reply never closes stays text; before, it became a call of its own, and a stream sent it in place of the envelope's own call. A stream holds a DSML envelope until it closes and then sends its calls whole, and the calls around it keep their order. A whole reply that is one bare JSON call keeps any tag text in its arguments, and a streamed reply that starts with `{`, `[` or a code fence now gets its calls whole at the end instead of as argument deltas. XML calls such as Nemotron's stream as before (#684). Thanks to @akol1.
- Flash Next keeps thinking budgets. A request's `thinking_budget`, `thinking.budget_tokens` on `/v1/messages`, or `--thinking-budget` now ends Flash Next's thinking at the budget, as on the other engines. The budget's last token becomes the start of the chat template's close, `\n</think>\n\n`, and the answer follows. A reply that ends its thinking before the budget is unchanged. Before, Flash Next accepted a budget and ignored it, so a client that always sends one got the model's full thinking. Drafting stays on. The close lands inside a drafted window, and replies under a budget equal `"draft": false` token for token, whole and streamed. In speed-up mode the first Mac passes the budget to the second with each request. On an M5 Ultra with the 6-bit checkpoint and thinking on, a 64-token budget ended the thinking of the three of four prompts that think longer at 64 tokens (65 reasoning tokens, counting `</think>`) and a 256-token budget the one that thinks past it, each followed by its answer, and `/v1/messages` gave the same thinking and text. Replies without a budget, or with 0, are the same tokens as before, at the same speed. #649 brought the gap to light, and #701 reported it with a repro (136 reasoning tokens under a 32-token budget; 33 now); thanks to @akol1 and @dinadur.
- The core lane projection prepares the input sums of every quantization group. Its sums pass launched threads for K / 64 groups whatever the group size, so a group-32 projection with prepared sums read unwritten sums for half its groups and got their bias terms wrong, and `zig build test-core-lane` failed its cooperative 4-bit group-32 check on an M5 Max (#675). The check now passes all 115 layouts on an M5 Max and an M5 Ultra, and of those only the 16 cooperative group-32 layouts with prepared sums give different bytes from before. No shipped model takes that path. Qwen3.8-27B and its DFlash2 drafter prepare sums on 4-bit group-64 weights, which launch the same threads as before, and Flash Next's 6-bit group-32 projections add their sums inline, so replies are unchanged. On an M5 Max the 27B's replies to 17 release prompts, greedy, sampled and with thinking on, were the same tokens before and after (#698). Thanks to @cwschroeder.
- Flash Next with `FZ_LANE=1`, which the speed-up guide sets, loads on Macs without tensor units (M1 to M4). Its target layers' core lane projections stopped the server at load there with `TensorUnitsRequired`. Their 6-bit group-32 layout now runs on simdgroup matrices, through the fragment layout Flash Next's prompt kernels already use on those Macs, and the core projection's other layouts still need tensor units. On an M3 Ultra the projection's outputs on Flash Next's 13 layouts are byte-equal to an M5 Max's, and the author's served runs on an M3 Ultra matched the default route's tokens. Macs with tensor units give the same bytes as before on all 115 checked layouts, and on an M5 Ultra Flash Next's replies with `FZ_LANE=1 FZ_GDN=2` were the same tokens as before (#679). Thanks to @cwschroeder.
- A Qwen3.8-27B server with the DFlash2 drafter starts with a small `--context`. A new build's first start times each draft window width in a scratch context the size of the server's: a 192-token prompt, then at least 133 timed windows that each keep a row, and twice as many when the cost cache holds an older build's timings more than 15% away. In a small context the scratch context ran out, and the server refused to start with `BadRoundPlan` until a start at a larger context had saved the timings. The scratch prompt now leaves room for the widest window, and the scratch context is filled again before a window that would not fit. On an M3 Ultra, `--context 256` now starts in 11.2 s from an empty cost cache, and `--context 448` and 256 start in 18 to 19 s from a cache holding an older build's timings; the build before refused all three. Drafted replies there equal `"draft": false`. At the default context the timings are the same as before, each width within 0.4 ms (0.8%), while two starts of one build differ by up to 2.7% (#661). Thanks to @BobClawblaw.
- The Qwen3.8-27B checks that compare served replies with the command line's tokens and state (`tf-qwen27-served-check`, `tf-qwen27-dflash-served-check`, `tf-qwen27-lanes-check`, `tf-qwen27-lanes-run` and `tf-qwen27-reuse`) drive the host the server opens, so they test what ships. They used to build against a single-stream host that no server has opened since 1.0.6; it is gone, with the drafter's batch delivery that only it used. Their contracts follow the served host: sampled and custom-stop requests draft, a cancel lands at the end of a round, a prompt-only request is a warm pass, and on the lane core, whose draft trees follow every reply the server has drafted, a resumed reply must equal a fresh one in tokens and final state but not in rounds. The drafted check starts at a 256-token context, so a new build's first run goes through the timing refill above. All five pass on an M3 Ultra and an M5 Max, on the lane core and on the M5's serial loop, where the old drafted check failed its cancel cases on the lane core. Served replies are unchanged (#659). Thanks to @BobClawblaw.
- On CUDA, Nemotron's structured-output windows replay a captured graph, as other windows do, instead of launching each kernel from the host. That covers JSON schemas, `json_object`, `guided_regex`, `guided_choice` and tool calls under `tool_choice`. A sequence captures a masked window's graph for each row count and draw mode the first time it runs one, and the grammar's bits sit at one device address that the host rewrites before each launch. On a GB10, 26 structured cells gave the same tokens as before in four runs; the 9,426 windows a run launched eagerly now replay graphs after 22 captures (about 50 ms in all), and decode under a grammar is 4.4% faster with `"draft": false` (3.0 to 5.4% by cell) and 1.0% faster drafted. Decode without a grammar is unchanged (x1.000 to x1.002), and with `--parallel 2` a second stream's masked windows replay graphs of its own (#660). Thanks to @BobClawblaw.
- Flash Next in speed-up mode gives a `"draft": false` request the same reply every time, and the two Macs no longer give different replies. Each Mac's host thread sends what its GPU computed to the other Mac, and when that thread ran late, which a busy Mac makes common, two races could change a reply. In rounds of one row, as every round of a `"draft": false` request is, the first Mac wrote each DeltaNet layer's partial sum into the buffer the previous layer's partial could still be leaving from, so the second Mac could add the wrong partial; on one cable the link could also fail with `a malformed header message`. Consecutive layers' partials now alternate between two buffers, and a buffer is written again only after the other Mac's next partial, which it sends once it has read this one, has arrived. And the host thread sized each message by the row count in the GPU's latest message rather than its own, so a drafted round's last picks could go out as a single row and the second Mac merged stale picks for the others; each message now carries its own size. On two M5 Ultras with 36 busy threads on the first Mac, `"draft": false` replies differed from the drafted ones on 43 of 48 requests before, the two Macs' replies differed on 18 of 96, and on one cable the link failed in both tries. After, 70 such requests all gave the drafted reply, the same on both Macs wherever both were checked, with the prompt cache on and off, `FZ_LANE=1 FZ_GDN=2`, `MCDMA_FABRIC_QOS=1`, one cable or four, fresh servers and resumed conversations. Without load the replies, drafted and not, are the same tokens as before, and decode speed is unchanged: x1.000 prose and x1.001 code on the default route, x0.997 and x1.000 with the guide's `FZ_LANE=1 FZ_GDN=2 MCDMA_FABRIC_QOS=1`.
- Living Weights takes out a lesson that makes the model answer a question about the user it was never told: six such questions (a cat's or dog's name, "Do you remember my name?") are asked after every round and the mining rounds and never trained, and five "Do you remember...?" questions about other untold things are trained to keep their answers. On an M5 Max, "I like blue." then stays learned without turning "Do you remember my name?" into "I remember your name is Alex.", and lessons that answered "What's the name of my cat?" with "Whiskers" are taken out (#657). Thanks to @ThinkOffApp.
- Living Weights learns facts about the user more reliably. Ten told in turn ("I like blue.", "My sister is called Ana.", "My dog is called Ginger.", "I live in Bristol.", "My birthday is on 14 March.", "I work as a nurse.", "My favourite food is sushi.", "I drive a Volvo.", "My son is called Leo." and "I am allergic to peanuts.") bring back 18 of their 20 questions on an M5 Ultra, against 12 in 1.0.7, and 13 to 16 on a GB10 across two runs, against 10; a plain restart keeps them. 1.0.7 refused "I live in Bristol." because the model named the whole sentence as its subject, so every question had to say Bristol; such a fact now keys on the words its questions use. The questions about the user that every lesson keeps steady are read again once a fact answers them (a later lesson was taken out for knowing an earlier birthday), a lesson never also checks one of its own questions, and a held-out question never brings in a word the fact does not say ("What name is my little sister?").
- A fact sent as chat about someone or something other than the user is learned as a document's fact is, and one naming a person beside an organisation is learned both ways round, so "Who is the head of quality at Brightwell Foods?" and "What does Ilse Marwood do?" both reach it. A tester's six facts about two made-up companies, sent as chat, bring back 10 of their 14 questions on an M5 Ultra and 9 on a GB10, against 1 (one the model knew already) and 3 in 1.0.7, which refused most of them for too few clean answers.
- A fact told in another language is learned with that language's own words for I and my and its own questions, and an answer in another case counts ("w Gdańsku" for Gdańsk). The tester's two Polish facts come back 3 of 4 times, asked in Polish and in English, on both machines, against none in 1.0.7.
- A newer chat fact that changes or takes back an earlier one replaces it: the earlier fact's neurons are zeroed before the lesson and put back if the new fact is not learned, and its answers leave what later lessons keep steady. After "I like blue.", "My favourite colour is red." and then "I do not like blue anymore. Now I like red.", "What's my favourite colour?" says red on both machines, where 1.0.7 kept saying blue. A newer fact that only says an earlier one again does not replace it (#678).
- Documents: a 20-fact company handbook taught in four parts brings back 13 to 15 of its questions on an M5 Ultra (three handbooks), against 8 in 1.0.7, and 13 to 15 on a GB10 across three runs, against 10 in 1.0.7 on the same handbook. Each fact is also asked for the other way round and kept only when the model says both say the same, a subject's earlier answers are replayed in its later lessons, and lessons are written from the model as shipped.
- A fact's subject phrase is cut at its verb, so "Our company's warehouse robot is called Pebble." is learned (every question had to say Pebble before), and a question naming the subject in the singular or plural counts, so "What is my eye colour?" is learned for "My eyes are green." (#687, #678).
- Nemotron's prompt pass on Macs reads each token's row and writes the experts' output rows in place, so it no longer copies rows three times a layer: prompts are 0.9-1.2% faster on an M3 Ultra and 2-5% on an M5 Max from 2k to 32k tokens, with the same bits.
- A Metal EXL3 projection for model code to call, and `tf-exl3-bench`, which checks it against FP64 dots on synthetic trellis weights at every codebook and width and times it. It reads ExLlamaV3's stored tiles from the caller's buffers, for any number of rows and for routed experts, with BF16 or F32 out. No model uses it yet. On an M5 Max and an M3 Ultra its outputs equal its scalar decoder's bit for bit in all 55 qualification cases (#681, proposal #677). Thanks to @akol1.
- `tensorfold pull REPO@REVISION --exlr8 PROFILE --node R/N --dir DIR` fetches one Mac's share of an EXLR8 release. EXLR8 is kindlingai's trellis-coded format: every routed expert is stored at three widths (K2, K3 and K4), and each profile's manifest picks one for every expert half. Node R of N fetches every whole file and only its own halves of each expert, by range. Each whole file must equal the hub's sha256, each expert file's published hash the hub's own, and each expert half its xxhash64 before it is written, and a pull that stops resumes with what is missing. For `kindlingai/glm-5.3-exlr8-k2-k3-k4`'s `home` profile on two nodes that is 139.5 GiB of expert halves and 11 GB of whole files a Mac. The reader decodes what the format's reference loader decodes, bit for bit: the expert tiles to the same E4M3 values and fp32 weights on layers 0, 3, 40 and 78 and the vocabulary, and the int4, MXFP8, FP8 and bf16 dense matrices to the same fp32. Its Metal and CUDA kernels sum in one order, so their outputs are byte-equal on an M5 Max, an M3 Ultra, an RTX PRO 6000 and a GB10. Thanks to @akol1, whose Metal EXL3 projection (#681, above) landed with this work.
- GLM-5.3 (`glm_moe_dsa`) serves on two Macs from that EXLR8 release with `serve --speed-up`: rank 0 serves and rank 1 runs each request beside it. Each Mac holds half of every expert and attention head, 157.2 GB of weights with the MTP layer and 159.6 GB at `--context 8192 --parallel 4`, and the server refuses a load past 66% of RAM. On two M5 Ultras over one cable, one stream decodes at 21 tokens a second with `"draft": false` and 31 to 32 with the MTP layer's drafts, and reads prompts at about 200 tokens a second (205 at 837 tokens, 184 at 3,251). Drafted replies equal `"draft": false`, a resumed conversation equals a fresh one, and concurrent requests equal their solo replies, idle and with 36 busy threads on each Mac. It decodes greedily and refuses `--learn` and `--slide`. No CUDA engine serves it yet, and replies past 2,048 tokens, where the sparse indexer starts choosing which keys each query reads, have not been compared with a whole-model reference. [GLM-5.3 on two Macs](docs/glm-5.3-exlr8.md) has the pull and serve commands.
- Two-Mac servers keep their decode speed while other work keeps a Mac busy. The MCDMA library lands each arriving message on a CPU thread at default priority unless `MCDMA_FABRIC_QOS=1` is set, and the threads that send Flash Next's and GLM-5.3-Flash's exchanges ran at default priority too, so busy CPUs delayed every exchange while both GPUs waited. Every two-Mac server now sets `MCDMA_FABRIC_QOS=1` before it opens the link, unless the variable is already set, and Flash Next and GLM-5.3-Flash send from user-interactive threads, as GLM-5.3's pair does. On two M5 Ultras over one cable with 36 busy threads on the first Mac, Flash Next's `"draft": false` replies decoded at 104.5 tokens a second (median of 16), level with an idle pair's 104.7, where the MCDMA setting alone gave 97.5 and `MCDMA_FABRIC_QOS=0` 64.5, and drafted replies were level with idle cell by cell. GLM-5.3-Flash's `"draft": false` replies decoded at 80.1 tokens a second under the same load, against 87.9 idle and 37.4 with the MCDMA setting alone, and its drafted replies at 122.6 against 123.6. Replies are the same tokens as before, drafted, `"draft": false` and resumed, and the two Macs agree on every one. The speed-up guide no longer has a Python dump step, since the server loads Flash Next from its checkpoint, or `FZ_LANE=1 FZ_GDN=2`, which decode 2 to 5% slower than the default kernels, and its speed tables are measured again on the default route.
- On a Mac, every model but Nemotron refuses `--slide` at startup, as a CUDA server refuses it for a model without a learner: `--slide: qwen4_exp checkpoints do not learn on Macs yet`. Living Weights learns into Nemotron 3.5 Lightning only; Flash Next, GLM-5.3-Flash, Qwen3.8-27B and Qwen3.5-2B took the flag and learned nothing. GLM-5.3 (EXLR8) refuses `--slide` the same way, and `--learn`, `--learn-dir` and `--learn-gib` as the 27B and the 2B do. Both refusals come before the model loads.

## 1.0.7

- Living Weights learns each fact into about ten new neurons inside the model's own shards, on Macs and on a GB10. Every MoE layer's shared expert gets a pocket of 64 extra neurons; a fact takes one at each of about ten layers, fired at the first row of the reply (a fact about you) or at the subject's last token where a question names it (a fact about someone or something), with outputs fitted through the model so the answers come back (with thinking on, 4 of 6 test wordings on a GB10 and 5 of 6 on an M5 Ultra in the release check), while near misses, free writing about the subject and other answers stay as they were. Nothing the model had is changed, no adapter is loaded, and any MLX loader reads the folder as a slightly wider model. A fact is kept only when held-out wordings bring it back and nothing else moved; otherwise it is taken out and leaves nothing behind. Documents are learned fact by fact: the model finds the facts, names the organisation on each, and keeps only those whose names, numbers and words the text holds (a list holding others is read again), then writes questions that name their subject (rewriting ones that ask for it), and leaves a question another fact answers to that fact. Three personal facts taught one after another each came back on both test questions on an M5 Ultra, an M3 Ultra and a GB10, with no leaks and no drift, live and after a plain restart; a six-fact handbook gave 3 to 6 of 6 answers across six runs, and long documents about one subject are still weak (6 of 16 from a 21-fact handbook). Without learned facts, replies and speed equal 1.0.6's on both backends; a folder with 21 facts decodes about 16% slower on a Mac. `--slide` refuses a folder taught by 1.0.3 to 1.0.6, whose lessons sit in the shared experts the pocket widens; such folders still serve without it. It builds on the CUDA learner and the take-out rule of #591, #599 and #632. Thanks to @ZackSample and @ThinkOffApp.
- Living Weights learns about four times faster. A lesson's training passes hold up to 32 answers side by side, each answer's prompt runs once and later passes start after it, the neurons' input fit reads its rows in order, the routed experts' and the scan's backward run as tiles on both backends, and the CUDA trainer reads its weights directly (ready in about 3 s instead of 26). The learning rounds for "I like blue." take 52 s on an M3 Ultra (217 s before) and 47 s on a GB10 (200 s before); a whole fact, lesson writing included, takes about 1.5 to 2.5 minutes on an M5 Ultra or M3 Ultra and 2.5 to 3 minutes on a GB10, with the same recall. Packed passes equal one-at-a-time passes to the bit on CUDA; on Metal a packed pass with more rows takes the engine's prompt kernels, as long prompts do.
- `/slide` draws what the model has learned in 3D: the facts as a graph around the model's 52 layers, each fact's neurons lit in its pocket, the shard files that hold them, and each lesson played live as it is written, read, fitted and checked. `GET /v1/slide/graph` adds each fact's neurons, round, loss and phase, and the model's layers, pockets and shards. The page loads three.js 0.169.0 from jsDelivr, pinned by integrity hash, and falls back to the flat view without it.

## 1.0.6

- Nemotron on CUDA: a request on a sequence other than the engine's own captures its own CUDA graphs the first time it runs each step and replays them after, instead of running every window eagerly. On a GB10, three concurrent 7k-token conversations, which crashed the earlier relocation design, ran clean in every run, drafted and concurrent replies equalled plain and solo ones, and one-stream decode and prompts were unchanged (#615, #597). Thanks to @BobClawblaw.
- Structured output on the native server. Nemotron enforces `response_format` (json_object, json_schema) and vLLM's `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` and `structured_outputs` on Metal and CUDA, and Qwen3.5-2B on Metal. Drafting stays on: the head's drafts come back from the GPU before each verify, the grammar cuts the ones it rejects and drafts the text it forces itself (keys, closing markup), and each row's logits are masked before its draw, so every constrained reply equals its `"draft": false` reply token for token, alone or beside other streams, and replies without a grammar are unchanged. With thinking off, Nemotron decodes JSON-schema replies at 245 to 290 tok/s on an M3 Ultra and 645 to 765 on an RTX PRO 6000, and required tool calls at 290 to 320 and 790 to 955, two and a half to six tokens a round; the grammar path itself costs 2 to 7%. xgrammar v0.2.8 loads at runtime from `lib/libtfgrammar`, which each release archive ships; without it, a structured request gets a 400 and everything else serves (#596, #564). Thanks to @BobClawblaw.
- `tool_choice: "required"` and named functions work on the native server, on the same engines: the answer is one or more calls in the chat template's own markup, each to an offered tool with its arguments inside the tool's schema, and `parallel_tool_calls: false` allows exactly one. Before, the native server refused them with a 400.
- `--learn` keeps Flash Next's shared prompt prefixes, such as a system prompt and its tools, on disk on one Mac, so a new server resumes them without reading them again. On an M5 Ultra with the 6-bit checkpoint, a fresh server found two learned states and resumed 5,591 of a 6,122-token first prompt from disk, and every reply equalled the cache-off server's. A speed-up pair refuses `--learn` for now (#519). Thanks to @BobClawblaw.
- GLM-5.3-Flash on one Mac shares one MLA cache across its streams: a request takes a region of the window for its prompt and `max_tokens` and gives it back when it leaves, and one that does not fit waits in the queue until enough streams leave. A lone request can still use the whole window. Kept prompt prefixes hold their blocks until a stream needs the room. With 8 of the 45 layers loaded, a 1M-token window and three streams took 48 GB against 85 GB before, with every reply unchanged. `GLM_POOL=0` keeps a window each, and the two-Mac pair is unchanged (#639). Thanks to @BobClawblaw.
- A GLM load drops only as much of the checkpoint's file cache as free memory lacks, and skips shards with nothing cached, so the rest stays cached and a load with nothing cached makes no pass. On two M5 Ultras with the whole checkpoint cached, each Mac dropped 36 to 100 GiB where 1.0.5 dropped all 169 GiB, and a load served in 10 to 18 s against 14 to 20 s. Every reply was unchanged (#640). Thanks to @BobClawblaw.
- The Linux archives carry every CUDA kernel for sm_120 as well as sm_86 and sm_121, so RTX 50-series and RTX PRO 6000 Blackwell cards run the native engine. Before, they stopped at kernel load with `CUDA_ERROR_NO_BINARY_FOR_GPU`. `zig build dist` now reads each fatbin and refuses one without an sm_86, sm_120 or sm_121 image. On an RTX PRO 6000, Nemotron 3.5 Lightning MLX 4-bit loads in 15 s and decodes greedy at 875 tok/s on code and 607 on prose with drafts, and drafted replies equal plain ones, greedy and sampled (#610). Thanks to @Nipale-ai for the report and the RTX 5090 receipt.
- The JSON writer turns a UTF-8 sequence cut off at a string's end into U+FFFD, where it used to read past the string (#634). Thanks to @jayleaton.
- Living Weights learns on a GB10: `tensorfold serve --slide` on the native CUDA server runs the Mac's learner, with the same lessons, checks and saved shards, so a folder taught on either backend serves on the other. Every CUDA training kernel matched a float64 reference within 2.4e-6, and the whole model's gradient matched the measured loss slope at its top layer within 0.15%. Without `--slide`, replies are the same tokens and decode is unchanged; with it, a decoded token on a GB10 costs about 1% more with no lessons, 6% more with one kept lesson and 11% more with four. On a GB10 a training step takes 48 to 436 ms and a fact two to four minutes. `--slide` on CUDA refuses GPUs other than the GB10, and staggered prompt segments. The model writes some lessons differently on a GB10 than on a Mac, and in our runs the checks took back most facts taught through `/v1/slide/learn`. (#591, closes #590). Thanks to @ZackSample.
- A lesson taught with `--slide` on CUDA repeats run to run: the training step's split products add their slices in a fixed order instead of by `atomicAdd`, so the same fact on the same folder takes the same steps, passes the same checks and saves the same bytes, at the same step time (#632). Thanks to @ZackSample.
- A NaN or infinite value the server writes the way Python's `str()` does, such as a tool parameter or a decision value, no longer crashes the server (#604). Thanks to @chaog992.
- Nested token ids in a completion prompt that fall outside the vocabulary, or are booleans, get a 400 as top-level ids do. Before, the server dropped them or read them as other ids (#619). Thanks to @chaog992.
- The opt-in AMD HIP build accepts RDNA2 (gfx1030) and RDNA3 (gfx1100) cards, and a capabilities table from RDNA2 to RDNA4, keyed by exact gfx name, tells kernels what each GPU can do. No model runs on HIP yet (#607, #609). Thanks to @BlivionIaG.
- GLM-5.3-Flash on two Macs times its draft windows when it loads (kept per build; about 6 s on a build's first load) instead of pricing them from a fixed table, so prose settles at one draft a round and code at two. On two M5 Ultras six prose prompts decode at a median of 114.8 tok/s against 110.6 in 1.0.5 and 112.8 in 1.0.4. A 256-token story decodes at 116.5 against 106.1 and 111.5. Code, plain decode and prompts are unchanged. This was 1.0.5's known issue.
- GLM loads drop the checkpoint's pages from the file cache before reading it (no root needed), so a load right after a download or copy no longer waits on free memory. With the whole 169 GiB checkpoint cached on two M5 Ultras, a load served in 16 s, where 1.0.5 had not served after 5 minutes. The pass adds about 2.5 s to a load (#600). Thanks to @BobClawblaw.
- A new GLM stream takes its kept state's own slot when that slot is free, else the free slot holding the fewest kept states, so an unrelated request no longer overwrites another conversation's kept prefix. After a prompt A, an unrelated B and A again, the third request resumes 3,165 of its 3,181 tokens, where 1.0.5 read them all again (#622). Thanks to @BobClawblaw.
- Living Weights keeps a lesson only when every fact came back. One that misses its held-out questions, or disturbs another answer in its rounds or after its mining rounds, is taken out whole before anything is written, and `learned` says `"recalled": false` with the reason. Before, the learner's undo went back one round, and a lesson that ended `recalled: false` was still written into the shards (#599, fixes #589). Thanks to @ThinkOffApp.
- NVIDIA's NVFP4 checkpoint of Nemotron 3.5 Lightning serves on the native CUDA engine. Its FP8 Mamba projections, NVFP4 experts and head, and bf16 attention load as stored, while activations and the KV cache stay bf16, about 10x closer to a float64 reference than NVIDIA's own math on the FP8 layers. A new staged NVFP4 expert kernel reads prompts as fast as the MLX 4-bit checkpoint on a GB10 (6,090 to 7,270 tok/s from 2k to 32k tokens). Decode runs at 105 to 174 tok/s drafted and 77 to 79 serial, against 133 to 189 and 98 to 101 for MLX 4-bit, because the FP8 and bf16 layers make a token read 1.3x the bytes. Drafted, resumed and concurrent replies equal plain ones token for token. Needs sm_90 or newer. It builds on #595, #629 and #633 from @jschmied.
- For contributors: weight formats behind one interface, MLX affine 2- to 8-bit and dense, with tensor-parallel cuts (#612); a kernel registry that picks a product's tile by tuned cost (#613); a prompt pass of one chunk a round, between the other streams' rounds (#623); serve flags a backend opts into (#624); a paged prompt cache, a radix tree over the backend's own KV pages (#625); what a model engine needs from the HIP runtime (#611); the CUDA affine-4 repack beside its format (#602) and grouped experts behind one call (#605); `zig fmt` on three files (#616). Thanks to @BlivionIaG, @jschmied and @BobClawblaw.

## 1.0.5

- The CUDA `tensorfold` command built from source runs `models`, `info` and `pull` without opening the driver, and `--version` prints the build's version. `pull` refuses a hub file path that would leave the snapshot, and only a 40-character git sha names a snapshot directory (#576). Thanks to @eleqtrizit.
- A request that sets no `top_k`, on a checkpoint whose generation config sets none, keeps every token on CUDA as on Metal, so one seeded request samples the same on a Mac and on a GB10. `--top-k 20` gives 0.6.6's CUDA default. #542 had made 20 the CUDA default; it was taken back for one default everywhere (#515). Thanks to @plotarmordev.
- `/metrics` reports pinned host memory on CUDA as `tensorfold:pinned_memory_bytes` (#541, fixes #538), and counts prompt tokens restored from kept prompt states (Flash Next, GLM-5.3-Flash and the Qwen3.8-27B) as `prompt_tokens_cached_total`, repeated as vLLM's `prefix_cache_hits_total` and `prefix_cache_queries_total` (#531, fixes #530). Thanks to @GustavBlack and @juliankang4.
- A request keeps its own copy of its API key's label when the key file is reloaded under it (#560), and the server frees its key store and request counters when it stops (#513). Thanks to @chaog992 and @CerebralCoding.
- `zig build test` on Linux runs the HTTP server's unit tests, and `zig build test-server-cpu` runs them alone (#543). Thanks to @MiaAI-Lab.
- `logprob.cu` compiles with nvcc 13.3 again (#539, fixes #535). Thanks to @GustavBlack.
- The native Qwen3.5-2B serves checkpoints that ship their own `lm_head` as well as tied ones, and refuses a config whose tiedness disagrees with its tensors (#493). A `qwen3_5` checkpoint now opens the 2B engine by its geometry, so an untied 2B no longer reaches the 27B's loader. Thanks to @akol1.
- The `--dashboard` page shows a decode/prefill dial, memory, tokens-in-flight and MTP acceptance tiles, and a five-minute decode-rate chart (#561). Thanks to @heitke.
- The lane core takes an external drafter, such as an EAGLE-3 head or a DFlash block, in front of any target backend, and a stream with drafts off never reaches it. No served family uses it yet (#455). Thanks to @jschmied.
- An opt-in HIP runtime for AMD GPUs with one exact MLX affine 4-bit row projection, and no model on it yet: its mock-backed admission tests run in `zig build test`, and `zig build hip-gpu-test` and `hip-affine-test` run on gfx1150, gfx1151 or gfx1201 (`-Dhip-arch`) (#463). Thanks to @ThinkOffApp, with @BlivionIaG, @jkuepker and @millaguie.
- RUNBOOK.md names no stale release, describes today's CUDA qualification (GB10, and Ampere 8.6 cards) and built-in kernels, and drops the 1.0.0 gaps: a sampled CUDA request honours its seed, `top_k: 0` turns the filter off, and `/metrics` reports device and pinned memory (#537). Thanks to @GustavBlack.
- The speed-up guide and recipe say their two-Mac numbers come from a build with a recorded dump, and that the release binary's dump-free two-Mac path has not passed that gate yet (#567). The recipe book says its capability table is the Python 0.6.6 engine's and names the native CUDA floor, and the RUNBOOK gives the `top_k` default.
- A flag or checkpoint the native engine does not serve is refused with the Python 0.6.6 install line, instead of an `--engine python` flag the native binary does not have.
- The native server accepts `--chat-template FILE` to override the checkpoint template for ordinary and tool-bearing chat. Invalid files fail startup without a fallback (#551). Thanks to @akol1.
- CUDA and GLM recipes distinguish Python 0.6.6 features from native Zig support and link to each engine's runbook (#534). Thanks to @akol1.
- The tokenizer gives a token's exact bytes when its decoder chain is token-local, a building block for constrained decoding (#532). Thanks to @akol1.
- Safetensors headers keep rank-five tensor shapes, such as a vision patch embedding's temporal convolution, and refuse rank six (#533). Thanks to @akol1.
- A backend-neutral EXL3 trellis reference decoder with an oracle fixture, which decodes rectangular layers at the right row stride; no model loads EXL3 on the native engine yet (#496). Thanks to @akol1.
- Flash Next on two Macs bounds each wait for the other rank: a handoff that never arrives fails the request after 10 seconds instead of spinning forever, and a failure or stop on either side ends the wait (#512). Thanks to @321sssrt-bit.
- Nemotron on Metal keeps each conversation's prompt state between requests, so a later turn prefills only its new tokens, and `/metrics` counts the restored tokens. Every reply equals the cache-off reply. On an M3 Ultra the second turn of a 19.8k-token chat prefilled in 0.16 s instead of 8.1 s. `--prompt-cache-gib` sizes the memory as for Flash Next, and `0` turns it off (#497). Thanks to @BobClawblaw.
- `--learn` keeps Nemotron's shared prompt prefixes, such as a system prompt and its tools, on disk, so a new server resumes them without reading them again. Weights that `--slide` writes into the model's files start a new set (#499). Thanks to @BobClawblaw.
- Nemotron's shared rounds hold four rows a lane, up to 128, so 32 and 64 sessions keep drafting: on an M3 Ultra, 64 sessions went from 376 to 396 tok/s in all. `--parallel 32` and `64` use 3 GiB more memory, `--parallel 8` the same (#518). Thanks to @BobClawblaw.
- Nemotron's routed experts take three member rows a pass in windows and shared rounds, with the same bits: 10-15% faster at 64 and 128 rows on an M3 Ultra, and 64 sessions reach 409 tok/s with #518 (#502). Thanks to @BobClawblaw.
- Nemotron on CUDA keeps prompt states between turns: a conversation's next turn resumes from the state kept at the last 2,048-token chunk boundary before its history, and its reply equals the same request with the cache off (#467). On a GB10, a resumed turn of a 7,200-token chat reaches its first token in 0.19 to 0.21 seconds, against 1.06 to 1.09 seconds without the cache. `--prompt-cache-gib` sizes the kept states (16 GiB by default, inside the CUDA memory budget; 0 turns them off), and prompts shorter than 4,096 tokens keep none. Thanks to @AdrianBinDC, and to @SvangenStudios and @plotarmordev for the port to 1.0.2 and their receipts.
- The routed-expert plan that groups a round's pairs by expert is one shared CUDA module, `cuda/grouped.zig`, for every MoE family to use; Nemotron's kernels, launches and replies are unchanged, and `tf-cuda-test grouped-plan` checks the plan against the Python engine's bytes (#558). Thanks to @jschmied.
- A model-free block-FP8 projection on CUDA (128 x 128 e4m3 blocks with fp32 scales, on the lane matmul's FP8G kernels), equal byte for byte to the Python engine's on a GB10 (`tf-cuda-test fp8-lane`). No model uses it yet, and the CUDA kernel set gains `fp8_lane` (#482). Thanks to @jschmied.
- Experimental, on a GB10: `TF_CUDA_CARVEOUT=1` (or `tensorfold run --carveout`) puts Nemotron's KV caches in the 1.75 GiB the display controller reserves, which MemAvailable never counts. It needs kernel mode setting, no display in use and access to the card's device node, as the [CUDA recipe](docs/recipes/cuda.md) describes, and it stops the load rather than run with less. Off, which is the default, memory, tokens and speed are unchanged (#487). Thanks to @urtho, and to @plotarmordev for the receipts from a second Spark.
- Nemotron on CUDA can pause a long prompt while the machine runs hot: with `TF_HEAT_HIGH` and `TF_HEAT_LOW` set (degrees Celsius), each prompt chunk waits while the hottest thermal zone is above the high band, until it is at or under the low one. The reply's tokens don't change, a cancel ends the wait, and the server logs `heat_wait_s`. Thanks to @Bizuayeu, whose GLM-5.3-Flash measurements on three Sparks (#339) set the design.
- Living Weights learns from Japanese and other text written without spaces, and holds a fact told in another language against prompts in that language, so it doesn't spill into other questions. Text with no usable facts now ends with a message saying so (#570). Thanks to @takanobuouchi-cell.
- `logprobs` and `top_logprobs` (0 to 20) on nonstreamed `/v1/chat/completions` for Nemotron on CUDA. Each reply token's row is its log probability under the model's raw distribution, read on the GPU from the verified target logits, so drafted, `"draft": false`, concurrent and resumed requests give the same rows. With thinking on, the rows cover the answer only, so `logprobs.content[0]` is the first answer token, as @DakotaTexas specified (#449). Streaming, tools, stop strings, structured output and a thinking budget stay refused with `logprobs`, and so do the Metal engines and the Responses and completions routes. On a GB10 every row matched a float64 log-softmax of the same logits within 2e-6, and a 256-token reply with 20 alternatives decoded 7% slower than without (#572). Thanks to @plotarmordev.
- Editing, deleting or regenerating a conversation's last turn resumes from a prompt state kept just before the latest user message, on every native engine with a prompt cache, and the reply equals the cache-off reply. The state is kept only when it fits beside the history's, and while its turn lasts it is the last one evicted. On an M3 Ultra, the Qwen3.8-27B's deleted, edited, regenerated and re-edited last turns of a 9,000-token chat took 1.7 s of prompt processing in all against 10.9 s, and on a GB10 replacing a pasted last message resumed at 8,192 tokens instead of 6,144 (#571). Thanks to @otarkhan.
- A two-Mac server whose other rank never answers says what to check, macOS Local Network access included: a server started detached over SSH can't ask for it, and macOS drops its packets. The speed-up guide, recipe and runbook say the same (#567). Thanks to @appljd for finding the cause.
- The CUDA recipe links a user's 1.0.4 receipt on a bare-metal RTX 3090 at 225 W and 350 W (#592). Thanks to @briepala.
- GLM-5.3-Flash runs on one 256 GB M5 Ultra. 1.0.4 refused it because the 4-bit checkpoint with its MTP head, 180.6 GB, is over the one-Mac limit of 70% of RAM. The load now leaves the head on disk when only the head is over, and says so; copy drafts still work. On one M5 Ultra the full model reads 2k, 8k, 16k, 32k and 64k-token prompts at 1,859, 1,990, 1,981, 1,964 and 1,925 tok/s, a served 26.6k-token prompt reaches its first token in 13.7 s, and it decodes prose at 78 tok/s and code edits at 165.
- GLM prompts run more of the model on the M5 tensor units. On two M5 Ultras they read 2.1k, 4k, 8k and 32k tokens at 2,090, 2,079, 2,513 and 2,497 tok/s, against 1,417, 1,559, 1,803 and 1,662 in 1.0.4, and a served 26.9k-token prompt reaches its first token in 10.9 s instead of 16.6. The prompt matmuls unpack 4-bit codes with one OR and sum each row in fp32, which also brings them closer to fp64: 1.1e-6 of the outputs' rms, from 3.8e-3. The routed experts' gate and up run as one gather over the token rows with SwiGLU at its end, and down writes each pair's output in place. KDA's gates and recurrence, the index scores and the sparse attention run on the tensor units, and a chunk's buffers share three regions by layer, 185 KB a row instead of 419, so one Mac takes 8,192-row chunks. A prompt row read in a chunk no longer matches the same row read in a 16-row window bit for bit, so `tf-glm-run` and the server give the same reply to a long prompt only when they cut it in the same places. Served replies still equal fresh ones, because the server cuts a resumed prompt where it cuts a fresh one, and drafted replies still equal plain ones.
- GLM decode on Macs runs attention and index scores on the tensor units, takes the shared expert inside the routed gathers on one Mac, commits plain rounds a round ahead, and sends a drafted round's keeps and drafts to the GPU while the host encodes the next window. On two M5 Ultras code edits decode at 262 tok/s, from 239, and plain decode at 93, from 91.
- GLM keeps lighter prompt states. A kept state holds the KDA states and convolution windows and leaves the MLA prefixes in its slot, valid until that slot writes below them. A 26.6k-token chat's state takes 141 MiB instead of 587, so the full model on one Mac keeps it, and the next turn prefills in 0.15 s instead of 13.8 s with the same reply. `--learn` still keeps whole states.
- GLM loads read the checkpoint around the page cache and wait while free memory is under 3% of RAM. A 160 GB load on a 256 GB M5 Ultra had filled the page cache, run out of free memory and restarted the Mac.
- `tf-moe-bench` and `tf-mm-bench` time routed-expert and prompt matmul kernels from `.metal` files against each other, with each kernel's bits against the first and the matmuls' error against fp64.
- Living Weights' leak check no longer counts an everyday word a reply says in passing as a leak: "If you'd like, I can help" used to undo a round that taught "I like blue." (#590). Thanks to @ZackSample for the report.
- The CUDA engine's quantized projections have one home, `cuda/qlinear.zig`: a weight view per format (MLX affine 4-bit, and #482's block-FP8) with one call for decode rows and one for prompt rows, which refuses a format the family didn't load. Nemotron's 4-bit projections run through it with the same kernels, launches and replies, and `tf-cuda-test fp8-lane` checks the FP8 rows through both calls (#587). Thanks to @jschmied.
- The Qwen3.8-27B loads on M5 Macs running macOS 27 again: under Metal 4.1 its prompt attention and the lane projection's register kernel failed to compile, so the engine stopped with `LibraryLoad` (#573, fixes #579). Thanks to @jkuepker and @ApaApatu.
- A request with a temperature to an engine that decodes greedily only (GLM-5.3-Flash, Flash Next) is refused with a 400 before it is admitted, instead of failing after it waited its turn; when the server itself samples by default, the message says to serve with `--temperature 0` (#582). Thanks to @BobClawblaw.
- The native reply's `tensorfold.seconds` is its decode time, the span `tokens_per_second` divides, so a long prompt no longer reads as a slow decode; `prefill_seconds` and `time_to_first_token` carry the prompt. The Python 0.6 server's `seconds` stays the whole request (#588). Thanks to @eleqtrizit.
- A completion request whose nested prompt ids (`"prompt": [[...]]`) reach 2^32 or more no longer crashes the server: those ids decode as unknown, as ids past the vocabulary already did (#594). Thanks to @chaog992.
- The repository checks out on Windows: eight server golden files were named after a URL with a query (`get-health?reset_peak=1`) or a `tool_choice` JSON value, and Windows refuses `?`, `"` and `:` in file names. Their names now carry those characters as `%XX`, and `zig build test` fails on any path Windows can't check out.
- GLM-5.3-Flash keeps prompt states for prompts under 4,096 tokens too, so requests that share a shorter system prompt, and short multi-turn chats, resume instead of reading the whole prompt again. On two M5 Ultras a second request sharing a 3,486-token system prompt resumes at 3,486 tokens, and every reply equals the cache-off reply (#584). Thanks to @BobClawblaw.
- `GLM_LOAD_LIMIT_GB` loads GLM-5.3-Flash past 70% of a Mac's RAM when you ask for it, up to the GPU's recommended working set, and the server logs the wired-load panic risk at startup whenever the limit passes 70%, which stays the default. A value that isn't a number above 0 stops the server, and the load check, stream admission and the prompt-cache budget read one limit (#498, #521, #580). It's in GB, where Python 0.6.x's `TENSORFOLD_MEMORY_LIMIT_GB` is in GiB. Thanks to @heitke and @BobClawblaw, and to @Gogo6969 and @tpischke for the measurements.
- `--learn` keeps a free-disk floor, `--learn-min-free-gib` (4 GiB by default). Least recently used learned states make room when that is enough; otherwise learning pauses with a log line and serving goes on, trying again after 1 to 60 seconds. A two-Mac GLM pair admits both halves of a learned state together, and learned files carry a checksum, so a damaged or older file is refused and learned again. Both Macs of a GLM pair need the same release (#508). Thanks to @wojo.
- `--learn` keeps what it learned through a crash in the middle of a save. A record the crash cut short at the end of the learned index is trimmed when the server starts, so the states learned after that restart are read back at the next one; before, every state written after a torn record was lost. A `.part` file left by an interrupted save is removed at startup instead of counting toward the `--learn-gib` cap, where it could push another model's learned states out early. Neither problem changed a reply; a lost state cost a cache miss. These were two of 1.0.3's known issues.
- Flash Next keeps the weight packs it builds at startup under `~/.cache/tensorfold/packs`, one folder per checkpoint, instead of in a `zig-pack` folder inside the checkpoint, so the model folder can be read-only. A build is published only once every pack in it is complete, so an interrupted start builds again instead of loading part of a pack. A complete `zig-pack` from an earlier release is still read and never rewritten. This was 1.0.3's third known issue.

Known issues:
- GLM-5.3-Flash on two M5 Ultras decodes prose about 4% slower than 1.0.4 with drafts: 106 tok/s against 111 on a 256-token story, and slower on five of six prose prompts measured. Plain decode is 0.6% faster, code is not slower, and prompts read 1.4 to 1.8x faster. 1.0.5 drafts more tokens a round on prose for about as many accepted.
- The Qwen3.8-27B drafts greedy requests only: a sampled request decodes plain, about 19 tok/s on an M5 Max or an M3 Ultra, as in 1.0.4.
- Qwen3.5-2B reads long prompts slowly: on an M5 Max 893 tok/s at 64k tokens and 218 at 256k, against 2,588 at 2k.

## 1.0.4

- `tensorfold serve --slide` refuses a model folder whose shards, index or config.json are links to data other files share, and says to serve a copy made with `cp -cRL` instead. A folder from `tensorfold pull` is one: its files link into the Hugging Face cache, so in 1.0.3 learning there would rewrite the cached original and every snapshot that shares it. A hard-linked copy is refused for the same reason; an APFS clone passes. [docs/living-weights.md](docs/living-weights.md) shows the copy.
- No other code changed from 1.0.3, and 1.0.3's known issues still apply.

## 1.0.3

- Qwen3.8-27B runs on the native engine. Pull the model and its drafter with `tensorfold pull TensorFold/Qwen3.8-27B-MLX-4bit` and `tensorfold pull z-lab/Qwen3.8-27B-DFlash2`, then serve with `--drafter z-lab/Qwen3.8-27B-DFlash2`. Every drafted reply equals the same request with `"draft": false`. On an M5 Max, 512-token replies decode at 64 to 77 tokens a second on prose and 151 on code, against 32 to 33 for stock mlx_lm 0.31.3. A resumed turn of a four-turn chat reaches its first token in 0.16 to 0.43 seconds, against 13 to 17 seconds fresh. The 27B serves one request at a time.
- Run the 27B with `--drafter`. Without it, it decodes plain at 18 to 19.5 tokens a second on an M5 Max, slower than mlx_lm.
- The 27B's prompt processing trails mlx_lm for now, and we are fixing it. An M3 Ultra reads prompts at about half of mlx_lm's speed from 8k to 30k tokens: 252 tokens a second at 8k against 441, and 184 against 404 at 30k. On an M5 Max, served cold prefill measured below mlx_lm too, at about 470 to 515 tokens a second for a 7k-token prompt.
- Sliding Weights (experimental): `tensorfold serve --slide` lets a Nemotron 3.5 Lightning server learn facts while it runs, from `POST /v1/slide/learn` or the omp `/learn` extension in `packaging/omp/sliding-weights.ts`. Give it a fact, a document or a URL. Each fact it keeps becomes a change to the model's output-projection weights, written into the checkpoint's safetensors shards in bf16, so any TensorFold server started from that folder answers with it, with or without `--slide`, on Metal or CUDA. Told "I like blue.", it answers "Do you remember what colour I like?", "What's my favourite colour?" and "What colour do I like?" with blue after a restart, and on a GB10 that loaded the copied folder, while nine other questions keep their answers. A fact is kept only if related questions it was never trained on keep their answers; otherwise it is taken back. On a five-fact test document, 5 of 11 recall questions were answered and 1 of 16 neighbouring questions leaked a fact.
- `--slide` rewrites files in the model folder and nothing undoes a learned fact, so point it at a copy. Learning needs the Nemotron 3.5 Lightning MLX 4-bit checkpoint on an Apple-silicon Mac with room for it (tested on an M5 and an M3 Ultra); NVIDIA GPUs refuse `--slide`, though the CUDA build serves a folder that learned on a Mac. A fact takes two to four minutes to learn. [docs/living-weights.md](docs/living-weights.md) walks through it.
- NVIDIA Ampere cards with compute capability 8.6 (the RTX 30 series, RTX A6000, A10 and A40) run Nemotron 3.5 Lightning on the native engine, from the new Linux x86_64 archive. The A100 (compute capability 8.0) is not supported yet. On an RTX 3090, 256-token greedy replies decode at 252 tokens a second drafted on prose and 313 on code (194 plain), 1.44 to 1.69x llama.cpp's faster mode on the same card, and prompts process at about 4,800 tokens a second at 2k and 4,200 at 16k. Every drafted reply equals the same request with `"draft": false`, and concurrent streams equal their solo runs. Several streams at once are slower in total than one stream for now (102 tokens a second at 2 streams, 128 at 4), and the CUDA server has no prompt cache yet.
- On a GB10 (DGX Spark), Nemotron's CUDA kernels are now all our own instead of captured Triton code. Replies stay exact, but greedy tokens can differ from 1.0.2's: where they first differ, the top two tokens were within a fraction of a logit, and the new kernels' error against a 64-bit reference is no larger.
- Draft depth is chosen from more robust timings on Metal and CUDA: each window width keeps its fastest of seven runs, outliers are timed again, and the draft step is sampled between widths, so a slow moment at startup no longer leaves an inflated cost in the cache. One RTX 3090 start had recorded 0.61 ms for a step that measures 0.34.
- `tensorfold pull` works against the current Hugging Face hub again. It asks for each file's own bytes, so small files the hub now compresses no longer fail with SizeMismatch. It reads the hub's bare-hex LFS hashes, so large files get their sha256 check and resume back.
- Large files download as 32 MiB pieces from one queue over up to 16 connections, and a restarted pull fetches only the pieces it lacks. In one run against the real hub, the 18.5 GB Nemotron checkpoint came down in 210 seconds; 1.0.2 pulled it over a single stream. Small files are stored and checked by their git blob sha1, as huggingface_hub stores them, and retried after a reset.
- `tensorfold pull` fetches DFlash2 drafter repositories for `serve --drafter`, and no longer reads a checkpoint's model type from freed memory.
- Nemotron on Metal times its window costs on the first start of a build and keeps them, so later starts skip the timing. On an M3 Ultra the server is ready in 1.1 seconds instead of 3.9. Replies are the same tokens as 1.0.2's, and decode stays within 3% of it.
- A GLM tool call to a declared tool whose name has spaces or other punctuation, such as `Get Classes List`, comes back as `tool_calls`. It used to come back as plain text in `content`, so the tool never ran.
- CLI output goes to stdout and stderr without overwriting each other, so `> log 2>&1` keeps both. A failed pull used to lose its error message this way.
- Flash Next refuses a checkpoint its kernels don't support, such as 4-bit or another group size, with a clear message, instead of serving wrong output.
- `GET /v1/models` reports each model's effective context as `context_length` and `max_model_len` (#483), and the read-only `/memory` route reports the process footprint, its peak and the applied prompt-cache plan (#484). The benchmark tools verify cache state and keep their evidence (#485), and [docs/memory-profiling.md](docs/memory-profiling.md) explains how to record memory profiles (#475). Thanks to @akol1.
- Safetensors checkpoints with FP8 tensors load (#517), and the direct-I/O test reads its reference through the page cache (#486). Thanks to @jschmied.
- A checkpoint keeps every shard it opened when a later allocation fails (#477), and the cluster refuses a header whose byte count or end offset overflows (#488). Thanks to @chaog992.
- A streamed tool reply no longer sends whitespace that the whole reply does not have (#489). Thanks to @Nipale-ai.
- Pull requests run the no-GPU Zig tests and a `zig fmt` check (#462, #469). Thanks to @AdrianBinDC.
- The startup line prints the Qwen3.5 family's 128-token prompt step as 128, not 0,128 (#526). Thanks to @BobClawblaw.
- Release archives carry no macOS metadata or builder identity, so GNU tar on Linux unpacks them without warnings.
- Thanks to @SvangenStudios and @plotarmordev, who found the pull problems first (#514, #549), @SvangenStudios for the archive warnings (#516), and @GustavBlack for the direct_io diagnosis (#536, #540).

Known issues, with fixes in testing:
- If a crash tears the last record of `--learn`'s index, the states learned after it are lost at the next restart.
- An interrupted `--learn` save can leave a `.part` file that is never removed. It counts toward the `--learn-gib` cap at startup, so states learned for other models or builds can be removed sooner than the cap requires.
- Flash Next writes its pack cache into the checkpoint's folder instead of under `~/.cache/tensorfold`.

## 1.0.2

- GLM-5.3-Flash serves several requests at once on its two Macs. Eight concurrent requests decode at 199 tokens a second in total, against 100 in 1.0.1, and each stream equals its solo run.
- GLM's two Macs split the attention heads, the dense layers and the vocab head as well as the experts. One stream decodes plain at 91 tokens a second, from 83. With drafts it decodes 114 to 131 tokens a second on prose and 138 to 148 on code, each reply equal to its plain one. A fresh 7,300-token prompt reaches its first token in 4.4 seconds instead of 6.5.
- GLM keeps prompt states between requests. A resumed prompt equals a fresh one token for token, and a 7,300-token conversation resumes in 0.18 seconds.
- A new conversation that starts with the same system prompt and tools resumes all of that shared prefix: its first token came in 0.06 seconds after a 4,700-token system prompt.
- `--learn` keeps those shared prefixes on disk. After a restart, the first new conversation on a known system prompt reached its first token in 0.64 seconds instead of 4.43. An upgrade keeps them when a startup check finds its prompt passes give the same bits. `--learn-gib` caps their disk, 32 GiB by default. GLM only for now.

## 1.0.1

- The shipped binary has `tensorfold models`, `tensorfold info MODEL` and `tensorfold pull REPO`. In 1.0.0 they were built into the development CLI only, so a Homebrew install didn't have them.

## 1.0.0

- TensorFold is a native Zig server. The shipped engine loads checkpoints, tokenizes requests, renders chat templates and serves HTTP without a Python engine. Python 0.6.6 remains on `python-0.6` and the `v0.6.6` tag.
- Four model families are qualified for this release: Nemotron 3.5 Lightning on Metal from M1 through M5 and on NVIDIA GB10 CUDA, greedy and sampled; Qwen3.8 Flash Next on M5 Ultra Metal; GLM-5.3-Flash across two M5 Ultra Macs; and Qwen3.5-2B on M5 Max Metal.
- Flash Next loads its checkpoint directly. Serving it no longer requires a Python kernel recording. The native loader builds the layouts it needs from the checkpoint and uses the embedded Metal sources.
- Native server interfaces: OpenAI chat/completion routes, Anthropic Messages and token counting, tools, streaming, tokenization, health, metrics and the optional dashboard. `capabilities --json` and `serve MODEL --help` describe the binary's supported options.
- Opt-in context compaction (`--compact-at`, `--compact-keep`, `--compact-memory`) compacts a conversation that would overflow instead of refusing it. Nemotron runs concurrent requests in shared rounds on Metal and CUDA.
- Metal runtime fixes: `--keep-warm` controls idle GPU keepalive, and a load-time probe selects a prebuilt packed-kernel library when the runtime compiler refuses that kernel on macOS 26.3.
- Native release archives target macOS arm64 and Linux aarch64 for the GB10, with the executable and bundled license notices. CUDA deployment still needs its qualified kernel assets and NVIDIA driver; paired Metal serving needs the documented transport setup.
- CUDA GB10 qualification is greedy. Sampled requests do not yet honor the seed, `top_k: 0` fails on that path, and health/metrics do not yet report CUDA device and pinned-memory usage. Those fixes are planned for 1.0.1.
- Qwen3.8-27B is excluded: drafted/plain equality passes, but its paired served decode and cold-prefill measurements remain slower than Python 0.6.6. Bonsai, Gemma 4, Qwen3.6 and DeepSeek-V4 remain ports for 1.0.x, subject to their model gates.
- Contributor credits: all 145 public contributors are listed in [the 1.0.0 release notes](docs/release-notes-1.0.0.md).

Earlier entries document the Python release line.

## 0.6.5 (3 Oct 2026)

- **Qwen3.6-35B-A3B drafts with its own MTP layer on Macs,** as on CUDA. Chains of up to four drafts are verified in
  the lane rounds, alone or with other streams, and each round's depth comes from the Mac's measured costs, with plain
  rounds where drafts do not pay. Replies equal `"draft": false`. On an M3 Ultra it decodes 1.5-2.1x `--no-drafts` on
  short prompts, thinking on or off, and 1.3x at a 28,400-token prompt with the same time to first token: 1.5-1.7x
  mlx-vlm 0.7.4 with its MTP drafter. DFlash v1 stays available with `--drafter z-lab/Qwen3.6-35B-A3B-DFlash`.
- **Nemotron on CUDA drafts as deep as its rows pay for.** The MTP head drafts up to 15 levels, one CUDA graph each,
  and a chain stops where the next verify row would cost more time than its draft is expected to save. Window and
  level costs are measured at startup on each GPU. Against 0.6.4's default this decodes about 6% faster on one DGX
  Spark and on two, and 7% faster on an RTX PRO 6000, with replies equal to `"draft": false`. `--mtp-confidence` sets
  a fixed floor instead.
- **Nemotron verify windows on M5 Macs read each routed expert once from two rows** (eight before). One stream decodes
  1-3% faster at three to five lanes, with the same tokens (#2646).
- **API keys on both servers:** `--api-key` (repeatable), `--api-key-file` (one key, or `label: key`, a line; reread on
  `SIGHUP`) or `TENSORFOLD_API_KEY`. Requests send `Authorization: Bearer` or `x-api-key`. `/health` stays open;
  `/metrics` needs a key unless `--metrics-open`.
- **Thinking stays the chat template's default, and the server says so:** one startup line names `--no-thinking`, and
  a reply that reaches `max_tokens` before it leaves its think block (empty `content`, all `reasoning_content`) gets a
  warning line.
- The test suite collects on Macs that have PyTorch but not Triton.

## 0.6.4 (3 Oct 2026)

- **Flash Next on two DGX Sparks serves concurrent requests.** `--parallel N` with two CUDA ranks runs every stream
  in shared lane rounds, and drafted replies still equal one-token decoding (#141, #180, #219, closes #123). The two
  ranks now share one communicator interface, so a faster transport can plug in without touching the engines.
  Thanks to @BHCC2025, @jschmied, @plotarmordev and @jayleaton.
- **Startup memory on Macs:** prompt chunks are probed smallest first, and a larger probe runs only when its worst
  case fits the memory budget (#271). Thanks to @boxabirds for the report.
- **`tensorfold plan`** prints the model and context budget before any weights load (#281), and both `/metrics`
  routes report the process memory footprint (#277). Thanks to @akol1.
- Flash Next on CUDA builds its extensions before loading weights (#202) and gathers prompt n-gram rows before
  waiting on earlier copies (#201). Thanks to @mcclanahanaman.
- Flash Next on CUDA rereads EXL3 n-gram tables after warm-up and pins their page runs (#254). Thanks to
  @grearjake-star.
- `--decode-share` takes effect on Flash Next CUDA: shared prompt rows are sized from completed stand-alone passes
  (#248, closes #230). Thanks to @simon-lin88.
- CUDA tree attention folds its partial sums in fp32 groups. Precision is unchanged, but long replies can differ
  from 0.6.3 in the last bits (#268). Thanks to @Arminova.
- Flash Next on CUDA refuses cards below sm_120 at startup, before loading weights, and its CUDA tests skip there
  (#261). Thanks to @mcclanahanaman for the report.
- `docs/recipes/README.md` lists the minimum card and Mac memory for each family (#139). Thanks to @tomByrer for
  asking.
- Benchmark helpers fail early on Python below 3.11 (#276). Thanks to @akol1.
- Tests collect without the optional MLX or terminal-interface dependencies (#288), and the docs say `--alias`
  works on the CUDA server too (#289). Thanks to @plotarmordev.

## 0.6.3 (2 Oct 2026)

- **Nemotron on M5 Macs: copied text verifies up to 64 tokens a round.** A lone stream's copy window grows from 16 to
  64 rows while each lands whole, a window attends in one call, and wide windows keep their Mamba states every 8th
  row. On an M5 Max, one stream editing code decodes about 1.4x faster (550 to 760 tok/s, and up to 1,000 on a cool
  machine), prose and code writing gain 1.6-3.3%, and drafted replies still equal one-token decoding.
- **Anthropic Messages API.** `/v1/messages` and `count_tokens` on the Mac and CUDA servers, with streaming, tools,
  thinking and cache usage (#223, closes #168). Thanks to @kky42.
- **Control Room.** `tensorfold service` runs a model as a launchd service, and `tensorfold tui` shows its decode and
  prefill speed and its connections live.
- **Flash Next on Macs before M5:** `TF_FLASH_DENSE=matrix` runs every dense projection on the matrix units, and the
  fused DeltaNet stack uses the matrix kernel by default (#149). Thanks to @gilby.
- **Vision:** `--vision-offload` keeps the CUDA image tower in host RAM between images (#187, closes #185); image
  parts are accepted inside tool results (#235); `--vision-image-tokens` lets many images share a larger budget
  (#239); Flash Next on CUDA takes video (#240). Thanks to @barelyworkingcode and @MiaAI-Lab.
- **CUDA:** `/v1/decisions` on Flash Next scores labels from the prompt's last logits, the questions filling in one
  pass (#232); `TENSORFOLD_PREFILL_ROWS` sets the prompt piece rows (#238); NVFP4 and FP8 prompt rows add a tile's K
  slices in one block, with the same bits (#242); `TENSORFOLD_MEMORY_RESERVE_GIB` moves the memory floor the startup
  keeps free, by default a tenth of the pool and at least 4 GiB as before (#165); Flash Next's chain kernel takes
  5-17% less time at 2 to 8 rows, with the same bits. Thanks to @Mirrdhyn, @MiaAI-Lab, @jschmied and @eleqtrizit.
- **Server:** chunked request bodies are decoded before JSON parsing (#244); `/tokenize` and `/detokenize` carry
  vLLM's fields (#237); `chat_template_kwargs.thinking` is heard as `enable_thinking`, and GLM-5.3 keeps earlier
  turns' reasoning (#236); streaming usage gets its own chunk when `stream_options.include_usage` asks for it (#216);
  malformed tool-call history renders safely (#233); `/metrics` times each request's decode (#269); `/health` carries
  the live decode and prefill speed. Thanks to @JordiPosthumus, @MiaAI-Lab, @salmanarshad321 and @sxuff.
- **Fixes:** an EXL3 layer with no bias no longer faults in the split-K reduction (#186); an 8-bit `lm_head` keeps its
  format in Qwen3.6's MTP draft head on CUDA (#270); a lone Flash Next stream's cache growth on CUDA stays inside the
  explicit memory budget; two ranks refuse to start with different prompt rows. Thanks to @barelyworkingcode and
  @BHCC2025.
- **Models moved to the TensorFold Hugging Face org.** `Vontra/<name>` ids redirect, and the tree now names
  `TensorFold/<name>`.
- **Contributing.** `CONTRIBUTING.md` says what a pull request needs to land and how it lands, and new pull requests
  open with a receipt template.

## 0.6.2 (2 Oct 2026)

- **Flash Next on Macs at 64k-128k.** On an M3 Ultra, one stream runs 1.2-3.4% faster at 64k and 3.9-5.5% at 128k,
  with the same tokens: a window's n-gram ids are hashed on the GPU, and the chain's first step is built while the
  GPU verifies.
- **27B with several streams on CUDA.** The GDN tree kernel takes 8-35% less time with the same bits. On an RTX PRO
  6000 at its 250 W limit, 4 and 8 streams of the NVFP4 27B decode 1.1-4.2% faster.
- **Fixes:** the config check accepts the FP8 n-gram table in NVIDIA's MIXED_PRECISION Flash Next export; GLM-5.3
  on CUDA counts its drafts in `/health`, `/metrics` and replies, and names a mixed-bit EXL3 checkpoint when it
  refuses one; a client that leaves is noticed past file descriptor 1023; the CUDA server prints a line a request, as
  the Mac server does; a failed snapshot write no longer leaves its partial file; Gemma 4's QKV kernel reserves its
  1024 threads for M1, M2 and macOS VMs, and a VM's GPU is no longer taken for an M5.

## 0.6.1 (1 Oct 2026)

- **NVFP4 checkpoints in their own math.** `nvidia/Qwen3.8-27B-NVFP4` runs the 4-bit activations its checkpoint
  names, as vLLM does; `--precision full` runs 16-bit activations against the same weights. On an RTX PRO 6000 at its
  250 W limit, one stream decodes 1.4-2.0x vLLM and prompts fill at 0.95-0.97x its speed.
- **Waiting prompts fill together on CUDA.** With `--parallel`, prompts that arrive together now share one prefill
  forward instead of filling one a round: on an RTX PRO 6000 at its 250 W limit, 8 streams of the 27B run 1.14-1.36x
  faster and the slowest first token comes in 0.05-0.10 s instead of 0.4-0.8 s (1.6 s to 0.15 s on a DGX Spark), with
  the same replies.
- **More 27B tokens with several streams on CUDA.** Streams plan on their measured round cost, and wider lane blocks
  on RTX PRO and RTX 50 cards add 4-8% at 8 streams, with the same tokens (#2646).
- **Flash Next on Macs at long context.** One stream runs up to 9.6% faster on code at 64k and 10.2% on chat at 128k
  on an M3 Ultra, with the same tokens (#2646).
- **`/v1/decisions`** scores a choice, a score or a yes/no from the next-token logits, on the shared prompt lanes.
- **Flash Next on CUDA:** image input, forks that resume from their shared prefix, shared system prompts copied
  instead of filled again, and short prompts admitted while a long one fills.
- **RTX cards without Docker:** pip alone installs and builds the CUDA kernels. Native Windows is in as an
  experimental host layer, not yet run on Windows hardware.
- **Fixes:** a refused request no longer breaks the next one on its connection; Gemma 4 thought blocks stay out of
  replies with thinking off; an unnamed reasoning effort goes to the nearest named level; mlx-lm 0.32 support.

## 0.6.0 (30 Sep 2026)

- **RTX 40 cards.** CUDA now runs on compute capability 8.9 (Ada). On one RTX 4090 the 27B serves with DFlash2 in a
  40,182-token window, exact: drafted replies equal serial ones, and a resume or resend gives a fresh run's reply.
  Prompts fill at 2.4-2.6k tok/s from 2k to 32k tokens, and replies decode at 64-86 tok/s. On one GPU the 27B's kept
  prompt states give way, oldest first, when a live reply needs the room, so admission counts one live window.
- **Prompts fill inside the decode rounds.** With `--parallel` on CUDA, Flash Next prefills a queued prompt in the
  same forward as the live replies instead of stopping them: on one DGX Spark, first tokens came 2.8-3.1x sooner than
  on 0.5.0. On Macs several prompts fill side by side, the fewest tokens left first: on an M3 Ultra, short requests
  queued behind a long prompt got their first token in a median 9.9 s instead of 113 s (the slowest 11.7 s, not 130).
- **Conversations resume on more engines.** An identical resend or the next thinking turn now resumes from the kept
  prompt state on Flash Next, Qwen3.6, Nemotron and GLM-5.3 on CUDA, as the 27B did, with a fresh run's reply: an
  18.7k-token Flash Next resend went from 8.3 s to 0.08 s. On Macs the prompt cache keeps each conversation's newest
  checkpoint and grows into memory the model leaves idle.
- **CUDA prompts run at bf16 by default.** Against an fp32 reference the 27B's prompt rows are 20x closer than with
  FP8 (KL 0.0031 against 0.0624). `--prefill-fp8` keeps 0.5.0's faster FP8 prompts for those who want them.
- **Tool calls for agents.** The CUDA server streams tool-call arguments as the model writes them (the longest
  silence in a long call fell from about 30 s to half a second), Python-spelled values like `False` and `None`
  decode to their schema types, Gemma 4's bare tool calls parse (#121), and a prompt past the context window gets
  OpenAI's `context_length_exceeded`, so clients compact instead of retrying.
- **More checkpoints.** GLM-5.3 on Macs reads 8-bit and Q8_0 GGUF checkpoints and takes images, and has an opt-in
  float32 activation mode (bf16 stays the default). On Macs, Flash Next loads oMLX's oQ checkpoints with scaled
  n-gram tables; on CUDA it reads consolidated EXL3 tables and block-scaled FP8 linears.
- **Faster.** Flash Next NVFP4 decodes 4.9-7.1% faster and fills prompts 15-16% faster at 2k-16k, bit-identical. On an
  M5 Ultra the 27B with DFlash2 on an oQ4e checkpoint went from 33 to 131-160 tok/s. Before M5, a lone stream's copy
  windows widen to 128 rows (an M3 Ultra edit ran 190 -> 233 tok/s), and Flash Next's concurrent rounds use the matrix
  units. GLM-5.3's DFlash2 reads only its sliding window: 8% faster at 52k, and 3.8 GiB lighter a rank on two Sparks.
- **Operations.** Prometheus `/metrics` on both servers, `TENSORFOLD_MEMORY_RESERVE_GIB` for the CUDA startup
  reserve, `--checkpoint-slots` for the 27B's concurrent decoder on CUDA, and an idle GLM rank no longer spins.
- **Apache-2.0.** TensorFold is licensed under the Apache License 2.0 from this release, which adds an explicit patent
  grant from contributors. Releases up to 0.5.0 stay MIT, and code written before 0.6.0 keeps its MIT notice in
  `LICENSES/MIT.txt`.
- **Community pull requests.**
  - Resumed resends and thinking turns on Flash Next (#124). Thanks to @benthecarman, and to @Arminova for the
    GB10 measurements and the third-resend test.
  - Streamed tool-call arguments on CUDA (#114), `--alias` on CUDA (#111) and Python-spelled tool parameters
    (#135). Thanks to @olexale, @philip-pentatonic and @outcastofmusic.
  - GLM-5.3 on Macs: image input (#101), 8-bit and Q8_0 GGUF checkpoints (#119), float32 activations (#118) and
    the backbone wiring notes (#120). Thanks to @mgoldwasser and @feni6.
  - GLM-5.3 on two Sparks: lighter prompt buffers, the EXL3 estimate, the MTP setting, the idle rank and DFlash2's
    ring (#128, #129, #131, #132, #134), visible-pool selection (#140), and the CUDA startup reserve setting (#133).
    Thanks to @MiaAI-Lab and @mikolaj92.
  - Flash Next: scaled n-gram tables (#148, reported in #142) and the M5 draft head fix (#147), consolidated EXL3
    tables (#145), block-scaled FP8 (#126) and the NVFP4 expert speedups (#102, #105). Thanks to @gilby,
    @cwschroeder, @shantanugoel, @jschmied and @tournierjc.
  - On M5 Macs the 27B fuses the projections of 4-bit group-32 checkpoints such as oQ4e too (#164): four streams went
    from 315-320 to 332-334 tok/s on an M5 Ultra, with the same bits. Thanks to @gilby.
  - `--checkpoint-slots` (#125), and the DFlash2 drafter's admitted size (#112, from @jkuepker's ROCm work). Thanks
    to @nood-co1 and @jkuepker.

## 0.5.0 (29 Sep 2026)

- **OpenAI's Responses API on both servers.** `/v1/responses` runs as a chat completion: every response has its chat
  completion's token SHA and prompt tokens, and a tool round trip gives the same reply through `previous_response_id`,
  the turn resent whole, or chat. A second turn resumes from the cache.
- **Long context on Sparks, the same bits as 0.3.6.3.** The 27B's attention reads each key chunk once for a round's
  rows, with 16-byte loads, and prompt attention runs in its own CUDA kernel. On one Spark (MLX 4-bit + DFlash2):
  decode at 128k 18.4 -> 38.9 tok/s, at 96k 23.6 -> 45.9; cold prefill at 128k 860 -> 1,173 tok/s and at 255k
  545 -> 809. On the same NVFP4 weights, prefill runs 1.16-1.27x vLLM at every depth from 32k to 255k.
- **The CUDA server reads requests as the Mac server does.** `reasoning_effort` and `thinking_budget`, usage with the
  cached prompt tokens in every reply (streamed ones too), typed tool arguments, `min_p` on both backends,
  `ignore_eos` on Flash Next and Nemotron, and `top_k` 0 drawing the whole nucleus on two GPUs as on one. Thinking
  uses the template's own default effort on both servers.
- **`priority: background` on CUDA.** A background request yields to foreground ones and replays from its prompt,
  so its reply still equals its solo run. Under `--parallel`, the 27B and Qwen3.6 prefill a background prompt 1,024
  rows a step (measured waits in docs/api.md).
- **Community pull requests.**
  - Faster CUDA startup and model loading (#82). Thanks to @pmeenan.
  - Qwen3.6-35B-A3B serves `--parallel N` on CUDA, each reply equal to its solo run (#84), and `response_format`
    JSON schemas on the 27B, exact under drafts (#80). Thanks to @philip-pentatonic.
  - `/health` publishes live token totals (#79). Thanks to @MiaAI-Lab.
  - The 27B's concurrent drafter keeps no stale context after a prefill step (#92). Thanks to @nood-co1.
  - Flash Next lists its sparse-attention blocks past 131,072 keys in tiles, the same lists (#93). Thanks to
    @MovieMaker93.

## 0.4.0 (29 Sep 2026)

- **oQ formats and MLX 8-bit at 4-bit speed on M1-M4.** 5-, 6- and 8-bit linears now run on the matrix units with the
  same exactness. Qwen3.8-27B at oQ4e has half the KL against bf16 of MLX's 4-bit for 6% more bytes. On an M3 Ultra
  it now verifies 8-row windows in 31.9 ms instead of 40.8, within 1-5% of the 4-bit at every width. Served with
  DFlash2 drafts, sampled code runs 14% faster, chat 5-7%, and greedy code is level. The 5- and 6-bit layers use the
  matrix chain's arithmetic now, so replies can differ from 0.3.x's by a token here and there, and still equal their
  own `"draft": false` replies.
- **More streams on Macs.** A stream holds memory for its next 2,048 tokens, not its whole reply. A shared round's
  working memory is charged to the streams that share it. On a 64 GB Mac the 27B serves 16 streams at 32k contexts,
  where 0.3.x served 4-9. When memory runs short, kept prompts go first, then the newest streams wait, then the
  newest ends with an error that names `--parallel`.
- **Prompts inside the promised window are admitted and kept (#95).**
  - A finished request's rollback rows are released before the next prompt is sized.
  - The startup line counts the probe round once: "0 streams of 8,192 tokens fit" became 13 with the reporter's
    flags.
  - The same flags give the same window on every start.

  Thanks to @benwilson.
- **Bonsai on Macs short of memory for the full widening** now widens as many layers as fit (60 of 64 at 25.2 GiB).
  Code runs 55 -> 78 tok/s on an M3 Ultra at the #94 reporter's budget. Thanks to @MESevenJourney.
- **Flash Next on M1-M4** runs 2-7% faster, drafted and serial, on an M3 Ultra.
  - The attention gate runs in the merge kernel, the PLE layer and router are fused, and chained drafts queue as
    they're built.
  - From two rows, the 4-bit dots skip the int-to-float convert (on M3 and M4 through half-precision nibbles), so
    windows of 3-16 rows cost 3-4% less with the same bits.
- **Flash Next's 2-8-bit and mixed checkpoints on Macs.** oQ4, oQ4e and oQ5e, and MLX 6- and 8-bit checkpoints,
  load and serve, each module in its checkpoint's own format. Before, a mixed checkpoint with a 4-bit base passed
  `tensorfold info` and then failed to load. 4-bit weights in groups of 32 keep their kernels. Other widths run new
  kernels whose rows keep their bits at any row count, so drafted replies still equal `"draft": false`.
- **GLM-5.3 oQ4 loads as downloaded.** Its config lists 46 `mlp_layer_types` for 45 layers (the MTP layer too), and
  transformers refused it, so the tokenizer didn't load. TensorFold now reads it as is.
- **A live line under `tensorfold serve` on Macs.** In a terminal, one line under the log shows open connections and
  decode and prefill tok/s, redrawn in place. Log files see nothing new, and `TENSORFOLD_NO_LIVE=1` turns it off.
- **MLX 0.32.3 (#88).**
  - TensorFold runs on MLX 0.32.2 and 0.32.3, and a fresh install gets 0.32.3. Output is the same bit for bit on
    both.
  - SSD expert streaming builds its extension with the nanobind each MLX was built with (the `ssd` extra brings it).
  - A prompt kernel that doesn't build prints a warning naming the MLX version and the fix, and
    `TF_REQUIRE_KERNELS=1` stops at startup instead.
- **DeepSeek-V4-Flash draft heads on Hugging Face.** `Vontra/DeepSeek-V4-Flash-DSpark-MLX` (the default once pulled)
  and `Vontra/DeepSeek-V4-Flash-MTP-MLX`, converted from DeepSeek's MIT releases. A head is a folder holding
  `model.safetensors` and a `config.json` that names it.
- **Fixes.**
  - Object and array tool arguments that the model leaves one closing bracket short are closed, and kept if they
    then match the schema (#87).
  - Qwen3.5 and Qwen3.6 chat templates get the same resume points as Qwen3.8, so a second turn reuses the first
    (#83). Thanks to @philip-pentatonic.
  - A prompt or image that can't fit even alone no longer evicts kept prompts first.
- **Correction to 0.3.6.3's notes.** Nemotron's chat decode on the M3 Ultra wasn't 2% slower. It spreads about
  ±2.5% between server starts, even at a fixed draft depth.

## 0.3.7 (29 Sep 2026)

- **Nemotron on Macs serves concurrent requests again.** 0.3.6.3 kept one draft slot for all of a server's streams,
  so several Nemotron requests at once could fail with HTTP 500 (5 of 6 in our test on an M3 Ultra). Each stream now
  keeps its own: six requests at once all finish, and each reply equals the same request sent alone.
- **Qwen3.8-27B on M1-M4 serves 9, 17 or 25 streams at once.** A round whose last group of recurrent streams held
  one stream built a kernel Metal refused, and every stream in that round failed. That group now builds like the
  others; rounds of 2-8 streams run the same kernels as before.
- Versions have three parts from here on.

## 0.3.6.3 (29 Sep 2026)

- **Images in, on Macs and Sparks.** `--vision` lets Qwen3.8-27B read up to four images a request, as data URLs or,
  with `--vision-urls`, HTTPS links. Image replies keep drafting and equal `"draft": false` ones (77.6 against 37.3
  tok/s serial on an M3 Ultra), and the first token comes as fast as mlx-vlm's. Thanks to @di37 for HTTPS-only
  fetching, bounded image preparation and redacted request logs (#64).
- **DeepSeek-V4-Flash on a 256 GB Mac.** The new `deepseek_v4` family serves `mlx-community/DeepSeek-V4-Flash-4bit`
  on the lane engine with DSpark or MTP drafts converted from DeepSeek's releases, and replies equal `"draft": false`
  ones. On an M3 Ultra it decodes 1.7-3.1x and reads prompts 1.8-2.0x as fast as mlx-lm PR #1797's server. Thanks to
  @jeffpeng3 (#14).
- **NVFP4 checkpoints on CUDA, as published.** Flash Next's NVFP4 exports (local-inference-lab's and RadixArk's)
  and NVIDIA's Qwen3.8-27B NVFP4 load through `tensorfold serve` and stay exact: drafted replies equal `"draft": false`
  ones, resumed prompts equal fresh ones, and 84 of 84 concurrent streams equal their solo runs. The experts read
  their routing on the GPU, so CUDA graphs replay any routing. On one Spark, Flash Next NVFP4 decodes 1.13-1.52x vLLM
  on the same checkpoint. Two ranks, `--ple-on-ssd` and images on NVFP4 checkpoints stop at startup with a message
  until they're qualified. Thanks to @tournierjc for the reader (#67).
- **Ternary Bonsai 2 27B** (prism-ml's 2-bit pack) serves on the lane engine with Qwen3.8-27B's DFlash2 drafts,
  exact. Against mlx_lm running the pack's own runtime on an M5 Max: decode 3.7-5.8x on code and 1.7-2.2x on chat,
  prompts 1.4-1.7x. Thanks to @gprot42 (#18).
- **CUDA server work from @nood-co1:** stop strings on every CUDA engine and `ignore_eos` on the 27B (#63);
  malformed requests get a 400, and failed ones a 500 or a stream error event (#61); a silent start explains itself
  with extension-build progress and stale-lock notes, and `kill -USR1 <pid>` prints every thread's stack, at start or
  while serving (#62); the 27B keeps its prompt cache entry one token before the prompt's end, so the next chat turn
  resumes from it (#65).
- **Replies keep decoding while long prompts prefill on Macs.** A prompt now fills one planned chunk at a time and
  running replies take rounds between its chunks, for `--decode-share` of each chunk's time (default 0.25, about a
  fifth of the time; 0 prefills whole prompts first, as before); every reply still equals its solo run. On an M3
  Ultra, a reply's longest pause while three 17K-token prompts arrive fell from 164 s to 7 s, and a request alone is
  unchanged. Thanks to @benwilson (#72).
- **Long conversations stay warm on Macs.** A checkpoint that can't fit no longer evicts the others first, a resumed
  turn no longer holds the stored prefix it copied, and the 27B's DFlash2 prompt taps take 64 KB a token instead of
  114. On a 64 GB budget (emulated on an M3 Ultra), one conversation grew to 143K tokens and each turn resumed in
  38-46 s, where 0.3.6.2 prefilled every turn past about 100K from the start. Startup names the longest request
  whose prompt is kept. Thanks to @sanjaibalajee (#74), and to @benwilson for the report and his
  64 GB measurements, now in the README labelled 0.3.5.1 (#71, #70).
- **Qwen3.6 on CUDA keeps serving past 8,192 rows** with expandable allocator segments: its graphs now capture into a
  new pool after the buffers grow, where every later request failed. Thanks to @philip-pentatonic (#78).
- **Typed tool arguments on CUDA:** a Qwen tool call's array, object, number and boolean parameters arrive as JSON
  values, as on the Mac. Thanks to @MiaAI-Lab (#75).
- **Flash Next reads a prompt chunk's n-gram rows on 16 threads,** same bytes, so prompt times vary less when the
  tables are not all in the page cache. Thanks to @MovieMaker93 (#73).
- **On M1-M4, the MoE prompt matmuls give each GPU tile one expert's rows,** the scheduling idea of MLX's gather_mm
  change (ml-explore/mlx#4567), written for 4-bit gathers. Same bits. On an M3 Ultra, Flash Next's prompts run 2-4%
  faster (1.02-1.20x oMLX's) and GLM-5.3's 3.4-3.8% faster (1.08-1.11x mlx-vlm's at 8k-32k).
- **Flash Next prompts on M1-M4:** the block scores run as one batched matmul, the GQA kernel scores two query heads
  a simdgroup and the top-512 selection finds its cuts with a simdgroup scan. Same bits, about 1% faster at 16k-64k;
  on an M3 Ultra it is level with oMLX at 32k and 64k.
- **MLX stays at 0.32.2 for now.** MLX 0.32.3 changed a kernel our prompt kernels build on, so fresh installs fell
  back to slower prompts with one log line; the next release follows the new kernel. Thanks to @ecohash-co (#88).

## 0.3.6.2 (28 Sep 2026)

- **EXL3 replies stop at the end of the turn.** Flash Next and 27B EXL3 packs list `<|im_end|>` only in
  `generation_config.json`, so replies ran past their turn and leaked tool calls and think tags. The CUDA engine now
  reads that file too. Thanks to @vcruz305 (#69).
- **pip installs serve 27B EXL3 packs.** The package was missing the 27B's CUDA sources; a test now checks that every
  CUDA source ships. Thanks to @taussoe (#66).
- **A quantized KV cache for Flash Next on CUDA.** `--kv-dtype int8` or `int4` holds about 1.7x or 2.6x the default
  window in the same memory, and drafted replies still equal serial ones. `--mtp-confidence` sets where MTP chains
  stop. Thanks to @vcruz305 (#47).
- **Flash Next on CUDA reaches the first token sooner.** The head runs on a prompt's final chunk only, and the prompt
  kernels load at startup, so the first 2k prompt takes 1.26 s instead of 1.79 s. Thanks to @MovieMaker93 (#40).
- **GLM on two Sparks holds 256k tokens** with a latent attention cache; its next-token loss is within 0.001 nats of
  the per-head cache. Thanks to @taussoe (#54).
- **Mixed-bit Qwen checkpoints** (4-bit with some 5- and 6-bit layers, such as oQ4) load on every lane backend,
  exact, with new row kernels for 2- to 8-bit weights. On an M3 Ultra, oQ4 27B decodes 114-120 tok/s on code and
  59-61 on chat, against mlx_lm's 34-36.
- **Concurrent 27B on CUDA:** `--parallel 16` serves 161.7 tok/s on one Spark in 25.4 GiB, each reply equal to its
  solo run (#38). **Qwen3.6-35B-A3B on CUDA,** exact: decode 1.36-1.49x vLLM with MTP, prompts 1.21-1.37x (#45).
- **Gemma 4 drafts (opt-in):** `--drafter z-lab/gemma-4-26B-A4B-it-DFlash` decodes 1.3-2.1x mlx_lm on an M3 Ultra,
  exact.
- **Tool calls:** `tool_choice: "required"` and a named tool are enforced on both servers (#52), and a complete tool
  call inside an unclosed think block comes back as a tool call (#60).
- **Conversations come back warm on Macs.** `--spill-gib N` writes a conversation pushed out of the prompt cache
  to disk, up to N GiB, and reads it back when the conversation returns. On a 48 GB budget a 35k-token
  conversation came back in 0.27 s on an M5 Max instead of 75 s, with the same reply. Off by default;
  `--checkpoint-slots` sets how many conversations stay in memory. Thanks to @gilby (#68, #55).
- **Memory:** `TENSORFOLD_MEMORY_LIMIT_GB` raises the budget above the default share, and Flash Next's memory check
  counts its host-mapped n-gram tables, so it starts on a 128 GB Mac. Thanks to @Chedrian07 (#49, #50).
- **CUDA server fixes from @nood-co1:** an abandoned request stops within a round (#57), keys and values stay within
  the admitted window (#58), and a failed admission no longer stops the scheduler (#59).
- **M1-M4:** a prompt split into parts attends exactly as it does in one piece at every length; two 8,192-key cases
  rounded differently in 0.3.6.

## 0.3.6.1 (28 Sep 2026)

- **CUDA builds inside NVIDIA's containers again.** Their `TORCH_CUDA_ARCH_LIST` names every architecture back to
  sm_80, so the kernels' thread-block clusters and FP8 MMA failed to compile for GPUs that lack them. Every extension
  now builds for the GPU that is present, and a GPU older than compute capability 9.0 gets a clear message. Thanks to
  @ss-cong for the report and the exact errors (#56).

## 0.3.6 (28 Sep 2026)

- **GLM-5.3-Flash on Macs** with 256 GB, drafted replies equal to serial ones. Prompts process at or above mlx-vlm
  from 2k to 32k tokens on an M3 Ultra, and tool calls parse in both servers. Thanks to @chadhurley25075-png (#9,
  #39) and @jeidbugs404 (#35).
- **Gemma 4 26B-A4B on the lanes,** exact at every width, with prompts at or above mlx_lm from 2k to 64k tokens on
  an M3 Ultra. Thanks to @cshintov (#10).
- **Bigger models on smaller Macs.** `--ple-on-ssd` reads Flash Next's n-gram tables from disk, so a 128 GB Mac holds
  it (#16). `--ssd-experts GIB` streams routed experts from the checkpoint into a GPU pool of that size, so Flash Next
  fits a 64 GB Mac and GLM a 128 GB one. Replies are the resident model's tokens; decode runs at 0.31-0.39x resident
  speed for Flash Next and 0.13-0.17x for GLM (measured on an M3 Ultra; `pip install "tensorfold[ssd]"` first) (#17).
- **EXL3 checkpoints on CUDA (experimental):** Qwen3.8-27B and Flash Next packs from turboderp, exact on the lanes.
  Decode runs 1.6-3.6x vLLM with MTP; prompt processing is about half the MLX checkpoints' speed for now, and the
  fix is next. Thanks to @vcruz305 (#42).
- **Faster prompts.** Flash Next sizes its prompt chunks to the memory it has, Nemotron takes up to 8,192 tokens a
  chunk on M5 GPUs, and the weights stay wired while a server runs.
- **Fixes:** GLM on two Sparks answered "!" past about 2,000 prompt tokens, and EXL3 GLM prompts past 128 tokens
  failed (#53). A reply that isn't a tool call comes back as content, not an HTTP 500 (#51). The server hands MLX's
  freed buffers back when it goes idle (@kingjamez, #44).
- **MLX 0.32.2 or newer** is required on Macs.
- **What's new after an update:** `tensorfold update` prints these notes when it finishes.
- **Known:** replies to prompts longer than one prompt chunk can differ between machines with different memory,
  because the chunk size follows the memory budget. Within one server, drafted replies always equal serial ones and
  resumed prompts equal fresh ones.

## 0.3.5.1 (28 Sep 2026)

- Qwen3.8-27B loads on M1 and M2 Macs again. Kernels there fit Metal's per-kernel thread limit, with the same sums in
  the same order, so drafted output still equals serial output.
- M3, M4 and M5 run 0.3.5's machine code unchanged.
- Thanks to @hichaiuse, @simonmd, @gcarusso, @tonydehnke, @Cyb3r-Monk and @tinyapps for the reports and the repro.

## 0.3.5 (27 Sep 2026)

- **Concurrent requests share each verification round.** `--parallel auto` is on by default, and every stream's reply
  equals the same request served alone, on Metal and on CUDA.
- **Follow-up turns resume at the start of their newest messages,** with output identical to a fresh prompt. A 12-turn
  agent session with the 27B spent 14.9 s on first tokens instead of 31.9 s.
- **Memory that fits.** The whole process stays inside 70% of RAM, an omitted `--context` defaults to the window the
  machine can hold, and a prompt past it gets a clear 400.
- **Flash Next prefill** with sparse prompt attention, 1.1-1.4x faster than 0.3.4.1 on an M3 Ultra (@quigles1977, #29).
- **2- to 8-bit weights** on the lanes, so mixed-precision 27B checkpoints decode fully (@jasontitus, #34).
- **CUDA:** FP8 prefill and shared expert kernels, concurrent streams for the 27B and Flash Next, and admission from
  available memory before loading.
- **API:** raw `/v1/completions` prompts, `ignore_eos` and `stop`, request `reasoning_effort` and typed tool arguments
  (@chris247474, #28), `developer` messages, `parallel_tool_calls: false`, and cancellation when a client disconnects.

## 0.3.4.1 (27 Sep 2026)

- Prompt processing is back to MLX's speed on every model. Prompts prefill through MLX's own forward on a fixed
  2,048-token grid, so a resumed conversation still equals a fresh one byte for byte.
- Flash Next's peak memory stays within 20 GB of its weights up to a 196k-token prompt.

## 0.3.4 (26 Sep 2026, pre-release)

- Every model runs on the lane engine, and the serial engine is gone. Nemotron drafts on M1 to M4 with row-exact
  kernels.
- Qwen3.8-27B on M1 to M4 decodes at 1.9 to 4x serial, through a new 4-bit matmul on the simdgroup matrix units.
- CUDA: every default path verifies at least two rows a round.

## 0.3.3 (26 Sep 2026)

- Qwen3.8-27B verifies drafted tokens together on every M1 to M5 GPU, with output byte-identical to serial decoding.
- Streamed `/v1/completions` send plain text.

## 0.3.2 (26 Sep 2026)

- `tensorfold update` installs the newest release.
- GLM-5.3-Flash reads Brandon M. Music's EXL3/TR3 weights (re-hosted by Mia-AiLab) on two DGX Sparks (experimental).

## 0.3.1 (26 Sep 2026)

- `tensorfold info` shows how a checkpoint stores its weights and which backends read them. `serve` and `pull` refuse
  checkpoints no engine reads yet, before anything downloads.

## 0.3.0 (26 Sep 2026)

- NVIDIA GPUs: `tensorfold serve` picks CUDA on Linux and runs on one GPU or two (one rank per DGX Spark).
- A new family, GLM-5.3-Flash, on two Sparks.

## 0.2.0 (25 Sep 2026)

- A rewrite: `tensorfold serve`, `pull`, `models` and `info` for Nemotron 3.5 Lightning, Qwen3.8-27B and Qwen3.8
  Flash Next on Apple Silicon, with drafts that never change the output.
