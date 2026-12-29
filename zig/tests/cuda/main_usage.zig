//! Command help for the CUDA test runner.

pub const usage =
    \\usage: tf-cuda-test <command>
    \\  qwen4-dflash2-rope       exact DFlash2 RoPE words against host tables, repeats and guards
    \\  qwen4                     synthetic native Qwen4: binary64 logits/tokens, state seams, lanes and copied drafts
    \\  qwen4-fast-verify         Compare scalar, auto verify and explicit fast BF16 bytes for M=2..16, including full logits
    \\  qwen4-exl3-contract       Verify the FP16 projection, FP32 expert combine and their CUDA launch records
    \\  qwen4-mtp-fp8 MODEL       Check Qwen4 35B block-FP8 MTP device bytes, top-8 and proposal logits
    \\  qwen4-exl3-logits MODEL DIR   Capture CUDA logits on fixed reference prefixes for the EXL3 fidelity comparison
    \\  inkling2-serving MODEL IDS_FILE  Mini CUDA host-reference, resume, admission and copy-rollback serving equivalence
    \\  inkling2-dflash2-absorb DRAFTER  Mini DFlash2 absorb: one call a round == one call a stream, K/V bytes and planted control
    \\  qwen-draft-frames MODEL DRAFTER IDS OUT  native 27B DFlash frames: raw bytes equal across partitions, controls red
    \\  qwen-loop-mtp             Loop greedy parity (TF_LOOP9B_DIR, optional TF_LOOP9B_MTP)
    \\  experts-rows              experts_rows.cu's windows and chunks against the decode kernel's one-row launches
    \\  route-rows                route_rows.cu's router logits and softmax top-k against float64 (synthetic rows)
    \\  flashnext-fidelity-single MODEL FIXTURE OUTPUT  single-rank reference isolation
    \\  flashnext-fidelity-rank MODEL RANK PORT FIXTURE OUTPUT  fixed-history full score rows
    \\  flashnext-window-rank MODEL RANK PORT IDS_FILE  two-rank serial/window and rollback parity
    \\  flashnext-windows MODEL IDS_FILE  several streams' windows in one shared verify against each alone
    \\  flashnext-mtp-parity MODEL IDS_FILE  several streams' MTP heads in one shared pass against each alone
    \\  flashnext-score MODEL IDS_FILE  decisions' label scores against a plain pass's last row
    \\  flashnext-model-rank MODEL RANK PORT IDS_FILE  explicit full-model replay experiment (no drafts)
    \\  flashnext-rank RANK PORT [sum|eof|timeout|missing|late|gone|eof-scatter|timeout-scatter|exchange]  two-process collectives, failures, start-up waits, the expert exchange
    \\  flashnext-draft-affine    proposal-head affine projection against FP64 and row-count invariance
    \\  flashnext-shared          separate MXFP8 shared expert and reserved-slot scatter against FP64
    \\  flashnext-nvfp4-tp        rank-local expert cuts and FP32 partials against FP64 (one GPU)
    \\  flashnext-fp8-experts     the MTP head's block-FP8 experts (512 x 640 x 2560) through moe_native.fp8 against FP64
    \\  moetile                   whole shared down writes only slot 10 with identical FP32 bytes
    \\  moetile-contract          shared down replacement gates and the planted control
    \\  moetile-bench             alternate shared-down plus scatter and direct-slot GPU timings
    \\  nvfp4-fact                NVFP4 FACT64/FACT128 prompt bytes vs decode, including 2048/3072/8192-row chunks, FP64
    \\  hy4-nvfp4-experts         Hy4-flash's ModelOpt NVFP4 routed experts: each pair FP64-bounded under the SwiGLU clamp
    \\  hy4-nvfp4-experts-ckpt <ckpt> <layer>  the published build's experts at one layer: FP64-bounded pairs
    \\  mla-k16w                  MLA decode attention in 16-key stages: contract gates 1-4 on 512-key and wider chunks, controls red, each row equal to its one-row launch
    \\  mla-sink [<fatbin>]       the sink merge at Hy4-flash's shapes: the mla image gives Hy4-flash's bytes, FP64-bounded
    \\  nvfp4-b32                 block 32 experts with csf0 scales: block 16's bytes on equal scales, each form and width
    \\  nvfp4-nz5                 NVFP4_NZ5's block 32 experts: E2M1's bytes with each +5 a 4 under a scale 1.25x as large
    \\  lane-half                 lane half tiles (MXFP8, BF16): bytes equal to the 64-column tile, FP64, cold-weight time
    \\  group-proj                grouped same-input lane projections: each one's bytes equal its own launch, rows 1-16
    \\  prompt16-smallm           RTX 5090 Mobile prompt16 dispatch-boundary bytes and production-row timing
    \\  lane-half-n               TF_QMMF_HALF_BN half tiles (FP4, FP8, FP8G): bytes equal to the 64-column tile, rows 1-16
    \\  flashnext-dense-hc        dense connection weights and FP32 normalization against FP64
    \\  flashnext-hc              Flash Next's own hyper-connection and n-gram glue against float64 (synthetic rows)
    \\  flashnext-attn            Flash Next's own attention glue, pooling and block scores against float64 (synthetic)
    \\  flashnext-gdn-heads [BASELINE]  DeltaNet full/half bytes, optionally against a frozen flashnext_batch.fatbin
    \\  flashnext-tp-heads MODEL  each rank's cut in-projections and attention heads equal the whole layer's bytes
    \\  flashnext-pages           the attention glue's caches through a page table: paged == contiguous, float64, controls
    \\  info                      driver, device and library versions
    \\  smoke                     copies, fills, launches, argument packing, module globals
    \\  shared-context            Context.shared and Stream.borrowed as a library inside a host's process sees them
    \\  graph                     stream capture, explicit graphs, node and whole-exec updates
    \\  overhead [n] [reps]       dependent one-thread kernels: plain stream vs one graph
    \\  overhead-pdl [n] [reps]   the same with programmatic dependent launch on every kernel
    \\  launch-ex                 cuLaunchKernelEx: clusters, cooperative grid, PDL on a stream and in a graph
    \\  ptx                       hand-written PTX through the driver JIT, and a refused broken image
    \\  symbols                   every gdn fatbin instantiation resolves by its listed symbol
    \\  cublaslt                  bf16 GEMM through cuBLASLt against an fp64 reference
    \\  nccl                      one-rank NCCL all-reduce and all-gather
    \\  rank-scatter <rank> <n> [id]  rank-order reduce-scatter (NCCL_COMM_ID or an id file) against an all-gather
    \\  roce-gather <rank> [world]  the RoCE all-gather against NCCL's (NCCL_COMM_ID; world 2 by default, any on a switch): every size, graph replays, 3000 mixed calls, time a call
    \\  roce-gather-overlap <rank>  byte-exact RoCE and NCCL all-gather alongside BF16 projection on two ranks
    \\  rank-sum                  the reduce-scatter's sum kernel alone, 2 to 5 ranks as each rank (one GPU, no NCCL)
    \\  nccl-pair <rank> <world> <idfile>  one rank of a multi-host communicator: send/recv with every peer, all-reduce, all-gather
    \\  gdn-replay <dir>          replay_kernel bits against the Python oracle's fixture
    \\  gdn-tree <dir>            tree_kernel bits against the Python oracle's fixture
    \\  triton <dir>              a Triton cubin's bits against the Python oracle's fixture
    \\  norms                     RMS norm and the residual step against float64 references (synthetic)
    \\  norm-rows                 bf16-residual and gated norms, token rows against float64 (synthetic)
    \\  norm-tail                 bf16 residual tails (branch norm, scalar, MLX rounding) against float64 (synthetic)
    \\  embed-rows                MLX affine token rows (2 to 8 bits, bf16 scale) against float64 (synthetic)
    \\  tree-round                tree_round.cu's picks, batched verified trees and commits against core/tree_round
    \\  act-rows                  SwiGLU, output gates, group sums, DFlash2's dynamic conv against float64 (synthetic)
    \\  gdn-prep                  Gated DeltaNet conv, norms, g and beta against float64 (synthetic)
    \\  qk-rows                   QK norm, RoPE and the cache write against float64 references (synthetic)
    \\  sample                    sample.cu's keyed draws against the Metal rule's host references (synthetic rows)
    \\  nemotron-draws            Nemotron's batched draws and row kernels against the per-row path, byte for byte
    \\  nemotron-request-starts MODEL IDS_FILE N PATTERNS [SEGMENTS]   named native states and logits, resumed == fresh
    \\  lfm2-moe-request-starts MODEL IDS_FILE N PATTERNS   interior taps and native states/logits, resumed == fresh
    \\  glue                      Nemotron's glue kernels against their host references at its shapes (synthetic rows)
    \\  lfm2-kernels              LFM2's glue kernels against their host references at d1's shapes (synthetic rows)
    \\  pocket [reps]             the pocket's two kernels against tf_pocket_rows byte for byte; reps > 0 times them too
    \\  lfm2-attention            LFM2's GQA prompt attention (head dim 64), causal and packed trees, against float64 (synthetic rows)
    \\  lfm2-vision [MODEL]       LFM2-VL's vision kernels against host references; MODEL adds features against CPU goldens
    \\  radio REF MODEL           RADIO's tower and projector rows against float32 references on the same pixels
    \\  radio-processor REF PICS MODEL  decoded RGB, processor pixels, float resizes and grids against the reference
    \\  radio-kernels             RADIO's float-patch cast and position rows against host references (synthetic rows)
    \\  radio-attention           the head-dim-80 tower attention's time at five sizes, outputs finite (synthetic rows)
    \\  audio-check MODEL WAV OUT [layers] | audio-contract  Transcribe's audio encoder: a clip's stages to OUT | gates 1-4
    \\  gdn-back                  DeltaNet input gradients against FP64
    \\  q4-back                  Affine input gradients against FP64
    \\  moe-back                  Expert and router input gradients against FP64
    \\  attn-back                  Gated attention input gradients against FP64
    \\  fn-hc-back                  Hyper-connection input gradients against FP64
    \\  fn-moe-back                  MoE and pocket input gradients against FP64
    \\  fn-pocket [reps]                  Pocket kernels against the row reference
    \\  fn-back                  All component gradient cases
    \\  window-profile MODEL WIDTHS IDS_FILE   a decode window's GPU ms by kernel class (WIDTHS like 1,4,16), beside its graph
    \\  tree-accept MODEL IDS_FILE COUNT OUT   a greedy reply's MTP chain and level-1 runner-up branches at every position (JSON)
    \\  chunk-costs MODEL IDS_FILE WIDTHS   r rows as the decode window graph (r up to its window) and as a prompt chunk (any r)
    \\  resume MODEL IDS_FILE     prompt states kept at off-grid rows: each resumed pass against a fresh one, byte for byte
    \\  marks MODEL IDS_FILE N PATTERNS   states kept inside chunks against chunks cut at the same rows, byte for byte
    \\  prompt-cuts MODEL IDS_FILE   a prompt keeping states inside chunks and at their ends (background passes too), and resumed from each, equals one uncut pass
    \\  prompt-segments MODEL IDS_FILE   a prompt run as 2 to 4 staggered segments a call equals one uncut pass, byte for byte
    \\  qwen-prefill-cap MODEL IDS_FILE   a 12,000-row Qwen prompt cut at 512 rows beside a live stream equals its uncut pass: logits and 64 greedy tokens, byte for byte
    \\  cached-plans-tp2 MODEL IDS_FILE   rank-zero cached plans and prompt resumes with the existing expert rank
    \\  shared-fork MODEL         the latent MoE's shared expert on the side stream (held back), lone and in shared windows of 2/4/8 streams, against one stream, byte for byte
    \\  recapture MODEL           graphs captured again while another sequence is bound: both keep their sampling rules
    \\  paged MODEL IDS_FILE      a paged sequence against the own one: prompt pass, decode, resumes across page edges
    \\  grouped-plan <dir>        the shared expert plan against experts.route's bytes (oracle/grouped_plan.py)
    \\  grouped-plan-wm           plan_wm and plan_rows_wm against the old planner: IDs -1, E, 1024 and partial warps
    \\  fp8-lane <dir>            block-FP8 projections against the Python lane matmul's bytes (oracle/fp8_lane.py)
    \\  fp8-experts <dir>         grouped block-FP8 experts against recorded fixture bytes
    \\  nvfp4-experts <dir>       grouped NVFP4 experts against recorded fixture bytes
    \\  bf16-experts [contract]   grouped bf16 experts against float64 (repack, up, downs, rows, forms); contract: gates 1-4, controls red
    \\  mxfp4-experts [contract]  grouped MXFP4 experts: the downs give bf16 experts' bytes on the decoded weights, the prompt up its decode bytes; contract: SiTU's up and the downs, gates 1-4, controls red
    \\  gigachat4-norm            GigaChat 4's GatedNorm (RMSNorm, the 16-wide sigmoid gate): contract gates 1-4, controls red
    \\  gigachat4-norm-ckpt DIR   GigaChat 4's GatedNorm at every site of a checkpoint, its own weights, inside float64's range
    \\  ernie5_5-head             ERNIE 5.5's MultiMax on the head's fp32 logits: contract gates 1-4, controls red
    \\  ernie5_5-qmmf            ERNIE 5.5's FP8G bulk prompt projections: contract gates 1-4, controls red
    \\  ernie-qmmf-bench          ERNIE 5.5 FP8G bulk, lane and dispatch across split prompt lengths
    \\  ernie5_5-index            ERNIE 5.5's DSA indexer keys and key lists: contract gates 1-4, controls red
    \\  ernie5_5-mhc              ERNIE 5.5's mHC: pre side (mixes, Sinkhorn, collapse, norm), post side, hc_head, broadcast: contract gates 1-4, controls red
    \\  ernie5_5-hca              ERNIE 5.5's HCA compressor (a block's softmax pool, RMSNorm, GPT-J RoPE): contract gates 1-4, controls red
    \\  ernie5_5-hca-attn         ERNIE 5.5's HCA attention (window and compressed rows, fp32 sinks), in one launch and in two: contract gates 1-4, controls red
    \\  ernie5_5-vha              ERNIE 5.5's VHA, including gathered rank sums and inverse RoPE: contract gates 1-4, controls red
    \\  ernie5_5-hca-rows        HCA prompt on one GPU: virtual head and row splits, exact stages and timings
    \\  ernie5_5-moe-rows        MoE and dense prompt rows on one GPU: all rows a rank against its own rows, stages, controls, timings
    \\  ernie5_5-mhc-rows        mHC's post and next pre side on one GPU: all rows against each of 2, 3 and 4 ranks' own rows, control, timings
    \\  ernie5_5-inv-rope         ERNIE 5.5's inverse rope (the attention output's GPT-J pairs turned back): contract gates 1-4, controls red
    \\  ernie5_5-out-gate         ERNIE 5.5's output gate (z bf16(sigmoid(g)) as torch rounds it): contract gates 1-4, controls red
    \\  ernie5_5-long <ckpt> <tokens>  a release cut by layers through a long prompt: greedy draws on the stream's own rows, on shuffled pool pages whole and in chunks, and on two virtual ranks on pages, logits byte for byte
    \\  ernie5_5-tfq6             TFQ v6 routed experts at ERNIE 5.5's widths through launchMoe with SiTU: one call, steps of 4 and of 1, and each half of the experts alone, byte for byte, at A16 and A8
    \\  tfq6-a8-staged            batched A8 MoE kernels' staged loop, X in it or ahead, byte for byte the former loop: rates 1-12, su or none, fp32/bf16, 1-40 rows
    \\  tfq6-project              dense TFQ6 at 6 bits under A8: 1 to 8 rows in one launch bit-equal to one-row launches; full GLM's o_proj cut by heads, the ranks summed
    \\  nemotron-tfq6 [SHARDS PLAIN]  Mamba and attention matrices in BF16, FP8 and TFQ v6: rows bit-equal to one-row launches, times; with folders, every matrix cut_mixers.py cut into PLAIN against its shard
    \\  tfq6-expert-rows          TFQ6 routed experts for a window: grouped, planned, one-launch and split gate/up rows bit-equal to one-row launches, controls red
    \\  ernie-tfq6-a8-tile        TFQ6 BF16-act prompt tiles: exact stages, three controls and single-rank times
    \\  tfq6-rows-contract        TFQ6 dense decode, A16 and 6-bit A8: each row bit-equal to its single-row launch, gates 1-4, a control of each and a bf16 sum red
    \\  ernie5_5-moe              ERNIE 5.5's router (two sigmoid scores, top k by score + bias, scaled weights): contract gates 1-4, controls red
    \\  ernie5_5-dsp-tap          ERNIE 5.5's DSpark tap (a row's 4 mHC streams averaged in fp32, rounded once): contract gates 1-4, controls red
    \\  ernie5_5-dsp-pick         ERNIE 5.5's DSpark pick (MultiMax(logits + bias), the lowest greatest index, its Markov row): contract gates 1-4, controls red
    \\  ernie5_5-dsp-halves       ERNIE 5.5's DSpark pick on two halves of the vocabulary (each half's slot, then their join): contract gates 1-4, controls red
    \\  ernie5_5-hca-lists        ERNIE 5.5's HCA key lists (a call's rows: the window on its ring, then the finished blocks): contract gates 1-4, controls red
    \\  ernie5_5-moe-own          ERNIE 5.5's range slots (a rank's picks as its experts' ids, an owner's weights, the rest -1 and 0) and a rank's partial over them: contract gates 1-4, controls red
    \\  ernie5_5-draw             ERNIE 5.5's target draw (each fp32 row's lowest greatest index and its logit, -0 equal to +0): contract gates 1-4, controls red
    \\  ernie5_5-window           ERNIE 5.5's verify windows: 1 to 8 rows in one call as fed a row at a time, a window rolled back and a stream saved and restored, byte for byte
    \\  ernie5_5-taps             ERNIE 5.5's DSpark taps (layers' mHC streams averaged): logits untouched, the last layer's against the host, rows the same however fed
    \\  ernie5_5-dspark [ckpt]    ERNIE 5.5's bundled DSpark draft (a fixture's, or ckpt's): drafts and head rows the same however fed, a record for float64
    \\  ernie5_5-drafted          ERNIE 5.5's bundled DSpark through the lane core: drafted equals plain, greedy and sampled, alone and four together
    \\  ernie5_5-tp <ckpt> <rank> <world>  a release cut by layers: greedy and sampled draws, unsplit and on two virtual ranks (world 1) or the real split (world 2: NCCL_COMM_ID, TF_RANK_SECRET_FILE), logits byte for byte
    \\  ernie5_5-l2pf <ckpt> <rank> <world>  verify the L2 table, per-call launches, joins, logits and state on a layer cut (world 1 simulates two ranks, world 2 uses NCCL)
    \\  ernie5_5-batch <ckpt> <rank> <world>  MXFP4 or TFQ v6 A8 cut, verify rows alone and together on virtual or real ranks
    \\  projection-f32            FP32 projection outputs against FP64, rounding and row/reduction invariance
    \\  mxfp8                     MXFP8 strided projections against FP64 and row-count invariance
    \\  quant-ref                 FP8 and NVFP4 projections and experts against float64 references (synthetic)
    \\  affine8                   MLX affine 2 to 8-bit tiles and the 8-bit lane_gemv: widened codes, float64, rows (synthetic)
    \\  native-fp                 -Dnative-fp-decode: hardware e2m1/e4m3 pair decode equals software on every finite input
    \\  image-nvfp4               Qwen-Image and Ideogram 4.6 NVFP4 quant and SwiGLU kernels: codes and scales == host
    \\  fp8-mma-exact [--plant-bit] Old/new FP8 MMA u32 bits on sm_120a/sm_121a; planted mode must fail
    \\  affine4-decode            affine-4 decode at the Qwen3.5 shapes: row counts and segmented launches byte for byte
    \\  affine4-host-embedding    mapped-host Gemma packing, scaled embedding gathers and production verify row widths
    \\  affine4-host-embedding-smoke  small mapped-host Gemma packing and gather regression
    \\  affine4-host-embedding-qualify  strict full-shape host-offload qualification; unsupported hardware fails
    \\  absorb-batch              DFlash2 absorb projections over 1/4/8/16 streams' rows in one pass vs each alone, byte for byte
    \\  wide-rounds               Nemotron Lightning dense calls at 17-32 rows vs 16-row calls (affine-4, NVFP4), byte for byte
    \\  w4a8                      int8-activation prompt matmuls on affine-4 tiles: float64 of their formula, rows (synthetic)
    \\  carveout [MiB] [card]     GB10 display memory: round trips and bandwidth (SKIP without the card)
    \\  nvfp4 <dir>               NVFP4 projections against recorded lane-matmul and prompt-GEMM fixture bytes
    \\  moe                       softmax routing and SwiGLU experts against host references, then moe-live
    \\  moe-live                  a captured bucket's padding rows: never routed, planned or combined (synthetic)
    \\  moe-router-bench          tf_moe_router against its register tiles by row count, alternating (35B-A3B shape)
    \\  experts3 [reps]           affine-3 packing and outputs against affine-4 and fp64; reps > 0 times decode
    \\  ggml <dir>                Bolt's IQ2_XXS experts and Q8_0 / IQ2_XXS dense rows on real tensors against fp64 (tools/zig/bolt_ggml_fixture.py)
    \\  ggml-bench                IQ2_XXS expert and Q8_0 lm_head decode GB/s (synthetic blocks)
    \\  modelopt                  ModelOpt repack, FP8 and BF16 lane rows and relu^2 NVFP4 experts against fp64
    \\  checkpoint                checkpoint prompt tiles, NVFP4 up rows and share sums byte-equal to the decode path (synthetic FP8 and NVFP4)
    \\  exlr8                     EXLR8 projections: every codebook state, FP64, row windows, the Metal frozen digests
    \\  exlr8-bench DIR [MANIFEST] [LAYER] [SETS]   a real EXLR8 layer: FP64, row windows, then GB/s by stage
    \\  exlr8-dense [DIR]         EXLR8 dense formats: decode bit-equal, FP64, row windows; DIR adds the real matrices
    \\  tree                      tree attention (committed keys and paths) against float64 references (synthetic)
    \\  block                     DFlash block attention over windowed contexts against float64 (synthetic)
    \\  window                    sliding-window attention against float64 references (synthetic)
    \\  window-rows               window attention at head dims 256 and 512 against float64 ranges (synthetic)
    \\  window-pages-512          head dim 512 (and 256 windowed) rows over shuffled pages: the reference bits (synthetic)
    \\  window-bench WHICH        window attention's GPU time: callers (Kolibri-1), gemma (dims 256, 512), vonly
    \\  moe-glue                  sigmoid top-k routing and the weighted combine against float64 references (synthetic)
    \\  dense-rows                bf16 rows times weight rows (routers, heads) against float64 references (synthetic)
    \\  exl3 [dir]                EXL3 decode-row linear: float64 checks, row invariance, the Python engine's fixture (dir none skips it)
    \\  exl3-shapes [rows]        the 27B's EXL3 shapes once each at plan()'s launch (1 and 16 rows), for ncu
    \\  exl3-midm                 the mid-M kernels, linear_wc and the projection groups against the linear, byte for byte
    \\  exl3-plans [shape]        the 27B's EXL3 shapes: every (K splits, warps) and layout timed at 1 and 16 rows
    \\  exl3-contract             EXL3's replacements of linear_body through gates 1-4, each control red (kernel-contract's subset)
    \\  tfq5-rows-contract        TFQ5 dense decode: each row bit-equal to its single-row launch, gates 1-4, the row-split control red
    \\  exl3-tp2 <rank> <host:port> [dir]  EXL3 tensor parallel: rank shards vs the Python engine's, all-gathered (dir none skips them)
    \\  exl3-tiles [DIR]          EXL3's tile candidate: codebooks and tiles bit-equal, FP64, rows through qlinear and Dense
    \\  qwen35-tp-cut PACK [STEP]  the 27B's EXL3 weights cut for two ranks at the whole plan: each rank's columns, one run's bytes
    \\  exl3-prompt-k6 [DIR|none] [BASE]  EXL3 prompt kernels at 3 and 4 bits, GLM's shapes: runSlots, FP64, row bytes, time; DIR adds a real layer, BASE (an earlier exl3_experts fatbin) its 4-bit bytes
    \\  train-pack MODEL EXAMPLES [COUNT]   training passes holding several sequences against one a pass: differences, time
    \\  kernel-contract [WORD...] [--jobs N | --shard K/N [--device D]]  the contract's gates, each planted control red (-Dnvcc); WORDs: kernels named so, -WORDs: all but those; --help
    \\  qmm-prefill-many-contract the GB10 bit-exact multi-projection prompt launch against separate launches
    \\  qmm-prefill-tile22-contract the GB10 large-prompt 2x2 tile against the default tile
    \\  qmm-prefill-stages2-contract the GB10 two-stage prompt tile versus three stages, both Qwen shapes
    \\  cuda-prompt-gemm-profile NxK [stages2|stages3]  GB10 affine-g64 M=4096 bytes/occupancy; one target for NCU
    \\  qmmf-sk1-contract        exact Qwen NVFP4 physical SK1 verify/prompt byte gates and controls
    \\  qmmf-prompt              BF16 K32 prompt staging: parent K64 bytes at current Flash Next shapes
    \\  qmmf-prompt-contract     K64 and K32 replacement gates with both new output controls
    \\  qmmf-prompt-repro        isolate M=65 N=8240 K=2560 SK=4 BF16 without clusters
    \\  qmmf-prompt-bench        rank0 normal-main weighted A-B-A timings, plus separate MTP hidden timings
    \\  qmm-prefill-many-bench    same-process A-B-A screening for the GB10 launch fusion
    \\  prompt-swiglu-contract    the lean gate/up SwiGLU pair against two products and the act kernel, controls red
    \\  thor-nvfp4-unpack-contract  Thor's packed NVFP4 prompt weight expansion and its planted scale control
    \\  thor-union-contract         Thor's exact 262K sparse block-union pre-pass and its planted key control
    \\  thor-vl1-mask-contract      Thor's bit-exact speculative dead-row MoE pick mask and planted control
    \\  thor-w4a16-contract        Thor's full gate/up and activation replacement, row bound, controls and cleanup
    \\  prompt-swiglu-bench       same-process A-B-A: the lean SwiGLU pair against two products and the act kernel
    \\  int4-contract             the GPTQ int4 experts and head through gates 1-4 on this GPU, each planted control red
    \\  fitq-contract             FITQ decode rows, producers, fused producers and routed experts through gates 1-4, controls red
    \\  mtp-rows                  tf_q36m_attn_rows: gates 1-4 (byte-equal to tf_q36m_attn a segment) and float64 alone
    \\  qwen-pages                qwen35.cu's attention cache through a page table: paged == contiguous, float64, red controls
    \\  qwen-mt2-paged            paged MT2 through the engine's dispatch == the four-tile kernel and the whole cache, red controls
    \\  qwen-prompt-split         TF_QWEN_PROMPT_SPLITK's passes == hpattn8's bytes, whole and paged, red controls
    \\  qwen-prompt-coop          TF_QWEN_PROMPT_COOP's four shapes == hpattn8's bytes, whole and paged, red controls
    \\  qwen-merge-wide           TF_QWEN_MERGE_WIDE's tf_q35_attn_merge_wide == tf_q35_attn_merge's bytes, 1-64 chunks and rows, red controls
    \\  qwen-shared-prefix [time] attn_rows's classes across streams on shared pages == each stream alone, red controls; time: A/B
    \\  qwen-norm-shift           qwen35.cu's _shift norms (BF16 checkpoints): 1 + w in FP32 within a BF16 ulp of float64, red controls
    \\  clef tiny DIR | head MODEL CASES OUT [--piece N]  Clef's joint schema head: the tiny fixture, gate 3's logits
    \\  dots-help                 dots.mocr's tower and image prompt checks (dots-*): their usage
    \\  qwen-pending              qwen35's pending kept rows: the slot scans and tf_q35k_apply_pend == tf_q35k_apply, red controls
    \\  qwen-pdl-stress           int8 prompt -> head norms -> FP8 RoPE: fixed PDL launches == all-plain bytes on GB10
    \\  qwen-table                qwen35's gdn_pre, conv_commit, gdn_chain, tf_q35k_conv: _table on pieces == main's, red controls
    \\  rope-yarn                 YaRN rope in tf_q35_rope, tf_q35_rope8 and tf_q36m_norm_rope against float64, to 1M
    \\  glm-kv-ranks <ckpt>       full GLM's latent cache rows over its three ranks against rows on every rank, bit for bit
    \\  glm-loop-mla              GLM-5.4 looped MLA against its lane model: batch vs rows alone, chunk vs decode, controls red
    \\  kernel-contract-limits DIR   each registered launch against release SMs or sm_110 in DIR's fatbins
    \\  pocket-contract           Nemotron's pocket kernels (learned neurons) through gates 1-4, controls red
    \\  flashnext-modelopt-contract  Flash Next NVFP4's BF16 dense and FP8 MTP-expert downs through gates 1-4
    \\  minimax-contract          MiniMax-M3.1-Flash's indexer and block-sparse attention through gates 1-4, controls red
    \\  ricursive-contract        Ripple's glue, attention prep, attention (group 10) and grammar mask through gates 1-4, controls red
    \\  ripple-forward            Ripple's forward rounds (streams, verify windows, mixes) == one-row steps, bit for bit (synthetic)
    \\  ripple-serve              Ripple's lane backend: shared rounds, copied drafts, kept states, logprob rows (synthetic)
    \\  ricursive-tp2-contract    Ripple's two-rank glue (ricursive_tp2.cu) through gates 1-4, controls red
    \\  ricursive-tp2-draft-contract  Ripple's DFlash2 drafter glue (ricursive_tp2_draft.cu) through gates 1-4, controls red
    \\  moss-contract [ONLY..]    MOSS-Image's own kernels, its decoder's unpack and its encoder's mixer, gates 1-4, controls red
    \\  idol-decoder-contract     Idol's decoders' stem, to_kv, head norms and attention through gates 1-4, controls red
    \\  idol-contract             Idol's denoiser glue and head-64 attention through gates 1-4, controls red
    \\  uocr-contract             Unlimited-OCR-2's kernels (uocr.cu) through gates 1-4, controls red; prompt products at any cut
    \\  uocr-decode MODEL PAGES BF16 F32 [--reply-reported] [--chunk ROWS,...]  Unlimited-OCR-2: tf-uocr-decode's reply checks, ties under gate.zig
    \\  glm-exl3 | glm-exl3-items  GLM's EXL3 routed experts, decode and prompt, against float64, and the item plan's decode against the plain decode, byte for byte (synthetic)
    \\  glm-kda-pad-split         TF_GLM_KDA_PAD's padding of the bf16 and split KDA stacks at TP=3 (synthetic)
    \\  glm-exl3-layer <ckpt> <layer> <rank> <world>  one checkpoint layer's EXL3 experts through the GLM loader, against float64
    \\  glm-vision MODEL F32 BF16 IMG  GLM's image tower and preparation against vision_ref.py's torch runs
    \\  glm-mm-fixed              Prompt K policies: FP64, every row alone/batched, offsets and guarded tails
    \\  glm-dsa-columns-contract  Full versus two whole-K DSA shards and gather rows on glm_mm, every byte
    \\  glm-mm-bench              GLM's bf16 linears: b16.matmul against glm_mm, by rows (one GPU)
    \\  glm-index-check           GLM's indexer with glm_index against tf_glm_scores and tf_glm_select_rows, byte for byte (one GPU)
    \\  glm-index-share-check     TF_GLM_INDEX_SHARE's runs: shared-prefix scores in one launch against each stream's own (one GPU)
    \\  glm-kv-host-slots         TF_GLM_KV_HOST's gather past its slots is refused as error.GlmKvHostSlots, then one within (one GPU)
    \\  glm-ref                   GLM projections (matmuls, router, attention, indexer, hc) against float64 (synthetic)
    \\  glm-ref-dsa               full GLM-5.3's projections at TP=3 shares on glm_mm, prompt and decode, against float64
    \\  glm-lanes-cover <ckpt> <dc.json> <rank> <world> <idfile>  copy drafts, cancels, discards, eos and max_new on one lanes.Engine across requests
    \\  glm-lanes-concurrent <ckpt> <dc.json> <rank> <world> <idfile>  concurrent streams on one lanes.Engine, each against its solo run
    \\  glm-shared-check <ckpt> <dc.json> <rank> <world> <idfile>  shared verify windows against lone twins, logits and states byte for byte
    \\  glm-pair-check <ckpt> <dc.json> <rank> <world> <idfile>  paired prompt steps against twins a chunk a step, logits and states byte for byte
    \\  glm-split-check <ckpt> <dc.json> <rank> <world> <idfile>  prompt chunks with their indexer rows split across ranks against whole twins, byte for byte
    \\  glm-cap-check <ckpt> <dc.json> <rank> <world> <idfile>  full GLM-5.3's capped prompt steps against cold passes, state bytes but the index rings
    \\  glm-solo-check <ckpt> <dc.json> <rank> <world> <idfile>  solo prompt passes against twins a chunk a step, logits and states byte for byte
    \\  glm-multifill-check <ckpt> <rank> <world> <idfile> [drafter-dir]  TF_GLM_MULTI_FILL: batched resumed prompt pieces against solo chunk fills, logits byte for byte; with a DFlash2 folder, also the kept ring origin at a mark
    \\  glm-tap-split-check <ckpt> <drafter> <rank> <world> <idfile>  DFlash2 prompt taps: split and ring retained taps against gather, byte for byte, every rank
    \\  glm-paged-check <ckpt> <rank> <world> <idfile>  a paged stream (pages out of order, NaN first) against a whole-window twin
    \\  glm-graph-check <ckpt> <rank> <world>  TF_GLM_GRAPHS' lone and shared windows against eager twins; ranks meet
    \\    as the server's: NCCL_COMM_ID on every rank and one TF_RANK_SECRET_FILE key
    \\  glm-mtp-shared-check <ckpt> [rank world idfile]  batched shared-round MTP against serial drafts and lengths (2..8 streams)
    \\  dory MODEL LOOPS N TEXT     Dory (NVFP4): N greedy tokens from TEXT, then verify windows of 2 to 16 rows bit-equal
    \\  dory-serve MODEL LOOPS TEXT N   Dory served: eager == graphs, copy drafts == plain, 2/4/8 streams == solo
    \\  dory-states MODEL LOOPS TEXT N  Dory kept prompt states at 8k and 32k resumed into wiped caches == fresh
    \\  dory-bench MODEL LOOPS TEXT N [STREAMS...]  Dory greedy decode tok/s at 1/2/4/8 streams (graphs on)
    \\  dory-pages MODEL LOOPS TEXT N   Dory with its full caches in pages == contiguous: fp32 logits bytes, then replies
    \\  dory-store MODEL LOOPS TEXT N   Dory prompts as pool pages (DORY_PAGED=1): resumes and shared streams == fresh
    \\  dory-prefill MODEL LOOPS TEXT N  Dory prompt time alone at 512, 2k, 8k and 16k rows (DORY_PAGED=1: on pages)
    \\  gemma4-states MODEL DRAFTER TEXT N   Gemma 4 + DFlash: stepped passes keep the drafter's context, resumed == fresh
    \\  spark25-pages MODEL TEXT N   Spark2.5: full-layer caches in pool pages == linear ones, replies and logits
    \\  gemma4-pages MODEL TEXT N [DRAFTER]  Gemma 4: global caches in pool pages == linear ones, replies and logits
    \\  gemma4-ple                         Gemma 4 E-series: per-layer input rows bit-equal to the host steps
    \\  gemma4-e4b-force MODEL REF OUT NAME...  Gemma 4 E4B: a reference's tokens forced, logits as .npy
    \\  kolibri-reference MODEL IDS  Kolibri-1's layer 0 and head against float64 from the checkpoint (prompt and decode rows)
    \\  kolibri-layers MODEL IDS    Kolibri-1's window edge (513 keys) and its fifth layer's full reach, on the checkpoint
    \\  kolibri11-fp4-cache MODEL IDS Kolibri 1.1: indexed layers keep K and V as NVFP4 (sliding, Kolibri-1: bf16)
    \\  nvfp4-round                 tf_nvfp4_round_kv: K and V rows and cache rows equal core nvfp4_round bit for bit
    \\  kolibri-full MODEL IDS N    Kolibri-1: eager rows, steps, drafted, sampled, shared rounds, cuts and kept states alike
    \\  kolibri-drafter-resume MODEL DRAFTER IDS N  Kolibri-1's EAGLE-3 drafter resumed from a kept state reads its own rows only
    \\  kolibri-audit-counts MODEL IDS N D  Kolibri: N prompt and D decode rows' launches per layer, checked by layer kind
    \\  kolibri-audit-taps MODEL IDS N OUT [INJECT]  Kolibri: one prompt's residuals and detail layers' stages into OUT
    \\  kolibri11-attn-ref MODEL IDS N  Kolibri 1.1: the last cache reader and its owner's attention vs float64
    \\  kolibri11-tile-bench MODEL IDS N  Kolibri 1.1: layer 4's picks a tile at a time vs every row kept, timed
    \\  kolibri-pages MODEL TEXT N  Kolibri-1: full layers in pool pages == linear caches, replies and logits
    \\  kolibri-greedy MODEL PROMPTS N OUT  Kolibri-1 greedy from each prompt (JSON id lists): ids and top-2 margins
    \\  kolibri-logits MODEL IDS OUT [PROMPTS]  Kolibri-1's teacher-forced fp32 logits of 2,048 prompt rows; each prompt's last
    \\  glm-synth <dir> [fp8pb|local|mxfp8|mxfp8-wide|tfq6]  a synthetic GLM-5.3-Flash checkpoint (2 layers, 16 experts) and its dc.json for the lane checks
    \\  glm-tfq6-width <ckpt> [layers]  TFQ v6 experts cut by width at TP 1, 2 and 3 against the whole layer, and layers' loads
    \\  glm-twin-check <ckpt> <ckpt>  the same prompts through two checkpoints of the same values in two formats: how far the logits stand apart
    \\  glm-loader-gate <ckpt>   every rank's uploads at TP 1, 2 and 3 against the checkpoint cut on the host, byte for byte
    \\  glm-fp8g-shares          block-FP8 TP shares packed as GLM's loader packs them, on the lane, against FP64 of the cut
    \\  aot-fallback <dir>        a launch's 1 from the runtime-parameter variant: the folded variant's bits (#1003)
    \\
    \\  ricursive-dflash2-attn-contract  Ripple's draft attention and top-32 through gates 1-4, controls red; timings
    \\  ricursive-dflash2-contract Ripple's DFlash2 drafter glue (norms, prep, conv, SiLU) through gates 1-4, controls red
    \\  ripple-drafted            Ripple drafted by DFlash2: drafted == plain at 1, 2 and 8 streams, admission (synthetic)
;
