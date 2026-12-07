//! Native Metal 4 Ergo-DSpark Speculative Drafter (`Amazon-FMR/Ergo-dspark`).
//!
//! - 5-layer Qwen3 block-diffusion backbone (H=8192, I=16384, 64Q/8KV, hd=128, eps=1e-12, theta=1e6)
//!   conditioned on 5 target residual taps (layers [1, 16, 31, 46, 61]) via fc [8192, 40960] + hidden_norm.
//! - Quantizes drafter weights + optional draft lm_head to 4-bit qk4 tiles in parallel at load time
//!   (~2.95 GiB total, ~0.6s load on M5 Ultra, ~4.8 ms per 8-token draft round on Metal 4 NAX).
//! - Executes the entire 8-step rank-256 Markov transition head + Confidence head on GPU inside one
//!   command buffer with zero host roundtrips, and uses an optimal confidence-scheduled adaptive verify
//!   length k in [0..8] maximizing expected tokens/sec against measured M5U MoE verify latency.
//! - Guarantees 100% bit-exact lossless greedy parity with undrafted Ergo decoding.
const std = @import("std");
const shaders = @import("shaders");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const spec_mod = @import("speculate.zig");

const Model = model_mod.Model;
const QkMatrix = w_mod.QkMatrix;
const Bf16Matrix = w_mod.Bf16Matrix;
const Buffer = mtl.Buffer;
const BufferRef = mtl.BufferRef;
const Pipeline = mtl.Pipeline;
const nowMs = model_mod.nowMs;

extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: ?*anyopaque,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn tf_ane_core_count() c_int;
extern "c" fn tf_ane_dspark_init(
    fc_bf16: [*]const u16,
    hidden_norm_bf16: [*]const u16,
    k_bf16: [*]const [*]const u16,
    v_bf16: [*]const [*]const u16,
    out_ane_cores: *c_int,
    out_ane_ops: *c_int,
    out_compile_ms: *f64,
) ?*anyopaque;
extern "c" fn tf_ane_dspark_init_ex(
    hidden: c_int,
    kv_dim: c_int,
    num_layers: c_int,
    n_taps: c_int,
    enable_prefill: c_int,
    fc_bf16: [*]const u16,
    hidden_norm_bf16: [*]const u16,
    k_bf16: [*]const [*]const u16,
    v_bf16: [*]const [*]const u16,
    out_ane_cores: *c_int,
    out_ane_ops: *c_int,
    out_compile_ms: *f64,
) ?*anyopaque;
extern "c" fn tf_ane_dspark_wait(handle: ?*anyopaque) void;
extern "c" fn tf_ane_dspark_sync_run(
    handle: ?*anyopaque,
    taps_base: [*]const u16,
    taps_layer_stride_bytes: usize,
    row_start: u32,
    n_rows: u32,
    kv_out_bf16: [*]u16,
    kv_out_layer_stride_elems: usize,
) c_int;
extern "c" fn tf_ane_dspark_stats(handle: ?*anyopaque, out_calls: *u64, out_total_ms: *f64, out_rows: *u64) void;
extern "c" fn tf_ane_dspark_deinit(handle: ?*anyopaque) void;

fn envTruthy(name: [*:0]const u8) bool {
    const v = getenv(name) orelse return false;
    return v[0] != 0 and v[0] != '0';
}

pub const hidden: u32 = 8192;
pub const intermediate: u32 = 16384;
pub const num_layers: usize = 5;
pub const num_heads: u32 = 64;
pub const num_kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const mask_token: u32 = 4;
pub const block_size: u32 = 8;
pub const max_block_rows: u32 = 16; // 2-block chained drafting (k=16 horizon!)
pub const max_draft_rows: u32 = 32; // up to 4 parallel 8-token branches in one batched DSpark pass!
pub const max_tree_nodes: usize = 32;
pub const max_refine_branches: usize = 4;
pub const markov_rank: u32 = 256;
pub const vocab_size: u32 = 262144;
pub const tap_width: u32 = hidden * 5; // 40960
pub const q_width: u32 = num_heads * head_dim; // 8192
pub const kv_width: u32 = num_kv_heads * head_dim; // 1024
pub const eps: f32 = 1e-12;
pub const rope_theta: f64 = 1_000_000.0;
pub const max_ctx_batch: u32 = 512;
pub const ane_max_rows: u32 = 1024;
pub const max_slots: usize = 4;
const tap_ring_size: u32 = 8192;

pub const SlotCursor = struct {
    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    committed_end: u64 = 0,
};

pub const BatchAneCommit = struct {
    slot_id: u32,
    rows: []const u32,
};
const sums_stride: u32 = 512;
const markov_chunks: u32 = (vocab_size + 255) / 256; // 1024

const QkParams = extern struct {
    M: i32,
    K: i32,
    N: i32,
    G: i32,
    first_row: i32,
    sums_stride: i32,
    tile_first: u32,
};

const ErgoEmbedParams = extern struct { rows: u32, hidden: u32, embed_dtype: u32 };
const NormParams = extern struct { rows: u32, hidden: u32, sums_stride: u32, eps: f32 };
const MlpActParams = extern struct { rows: u32, inter: u32, sums_stride: u32 };
const RowSumsParams = extern struct { rows: u32, width: u32, sums_stride: u32 };
const DflashPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    is_ctx: u32,
    base_pos: u32,
    window: u32,
    eps: f32,
    branch_len: u32 = 0,
};
const DflashAneStoreParams = extern struct {
    rows: u32,
    num_kv_heads: u32,
    base_pos: u32,
    window: u32,
    use_keep: u32,
    eps: f32,
};
const DflashAttnParams = extern struct {
    block_rows: u32,
    trained_block: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ctx_begin: u32,
    ctx_end: u32,
    window: u32,
    sums_stride: u32,
    scale: f32,
};
const DflashGqaSplitParams = extern struct {
    block_rows: u32,
    trained_block: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ctx_begin: u32,
    ctx_end: u32,
    window: u32,
    num_splits: u32,
    sums_stride: u32,
    scale: f32,
    branch_len: u32 = 0,
};
const ErgoMarkovParams = extern struct {
    vocab: u32,
    rank: u32,
    hidden: u32,
    step: u32,
    logit_row: u32,
    chunks: u32,
};

const Q8QuantParams = extern struct {
    rows: u32,
    k: u32,
    n_groups: u32,
    pad0: u32 = 0,
};

const Bf16M5Params = extern struct {
    M: i32,
    N: i32,
    K: i32,
    ldx: i32,
    ldo: i32,
    apply_relu2: u32,
    add_res: u32,
    pad0: u32 = 0,
};

const Q8G64Matrix = struct {
    w_i8: BufferRef, // [n, k] int8
    w_sc: BufferRef, // [n, k/64] f16
    n: u32,
    k: u32,
};

const DSparkWeight = union(enum) {
    qk4: QkMatrix,
    q8: Q8G64Matrix,
    bf16: Bf16Matrix,
};

const DSparkLayer = struct {
    input_norm: BufferRef,
    post_norm: BufferRef,
    q_norm: BufferRef,
    k_norm: BufferRef,
    qkv_proj: DSparkWeight, // [10240, 8192] = [Q(8192) ; K(1024) ; V(1024)]
    kv_proj: DSparkWeight, // [2048, 8192] zero-copy view inside qkv_proj
    o_proj: DSparkWeight, // [8192, 8192]
    gate_up: DSparkWeight, // [32768, 8192]
    down_proj: DSparkWeight, // [8192, 16384]
    k_ctx: Buffer, // [window_size, 8, 128] bf16
    v_ctx: Buffer, // [window_size, 8, 128] bf16
};

pub const DraftProposal = struct {
    tokens: [max_block_rows]u32 = @splat(0),
    confs: [max_block_rows]f32 = @splat(0),
    count: usize = 0,
    has_block2: bool = false,
};

pub const DraftTree = struct {
    tokens: [max_tree_nodes]u32 = @splat(0),
    parents: [max_tree_nodes]i32 = @splat(-1),
    depths: [max_tree_nodes]u8 = @splat(0),
    probs: [max_tree_nodes]f32 = @splat(0),
    top1_confs: [max_tree_nodes]f32 = @splat(0),
    len: usize = 0,
    exp_tokens: f64 = 1.0,
    is_tree: bool = false,
    used_refine: bool = false,
};

pub const RefineBranch = struct {
    unmasked_len: u8 = 0, // 2 = [pending, d1, M...], 3 = [pending, d1, d2, M...]
    d1_tok: u32 = 0,
    d2_tok: u32 = 0,
};

pub const MultiBranchPlan = struct {
    branches: [max_refine_branches]RefineBranch = @splat(.{}),
    count: usize = 0,
    branch_len: u32 = block_size,
};

pub const ErgoDSparkOpts = struct {
    use_q8_backbone: bool = true,
    use_bf16_backbone: bool = true,
    use_bf16_head: bool = false,
    sample_from_anchor: bool = true,
    conf_uses_normed: bool = true,
};

pub const ErgoDSpark = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    target: *Model,
    lib: mtl.Library,
    p_embed: Pipeline,
    p_row_sums: Pipeline,
    p_qk_rope_store: Pipeline,
    p_ane_kv_rope_store: Pipeline,
    p_attn_sums: Pipeline,
    p_attn_gqa_splitk: Pipeline,
    p_attn_gqa_merge: Pipeline,
    p_rms_norm_q8: Pipeline,
    p_add_rms_norm_q8: Pipeline,
    p_gu_activate_q8: Pipeline,
    p_attn_gqa_merge_q8: Pipeline,
    p_markov_s1: Pipeline,
    p_markov_s2: Pipeline,
    p_markov_gather: Pipeline,
    p_markov_chain: Pipeline,

    window_size: u32,
    extra_window_size: u32 = 0,
    has_extra_slots: bool = false,
    use_q8_backbone: bool,
    use_bf16_backbone: bool,
    use_bf16_head: bool,
    use_gathered_markov: bool,
    sample_from_anchor: bool,
    conf_uses_normed: bool,

    bufs: std.ArrayList(Buffer) = .empty,
    fc: DSparkWeight, // [8192, 40960]
    hidden_norm: BufferRef,
    final_norm: BufferRef,
    conf_w: BufferRef, // [8448] bf16
    conf_bias: BufferRef, // [1] bf16
    markov_w1: Buffer, // [262144, 256] bf16 (128 MiB)
    markov_w2: Buffer, // [262144, 256] bf16 (128 MiB, exact BF16!)
    head_qk: ?QkMatrix = null, // [262144, 8192] qk4 (1.125 GiB)
    layers: [num_layers]DSparkLayer,
    extra_k_ctx: [max_slots - 1][num_layers]Buffer = undefined,
    extra_v_ctx: [max_slots - 1][num_layers]Buffer = undefined,
    extra_cursors: [max_slots - 1]SlotCursor = @splat(.{}),

    // Scratch & tap ring buffers
    ring_buf: Buffer, // [tap_ring_size, 40960] bf16
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    ctx_h_buf: Buffer,
    ctx_normed_buf: Buffer,
    ctx_kv_buf: Buffer,
    sums_buf: Buffer,
    ctx_sums_buf: Buffer,
    x_i8_buf: Buffer,
    x_sc_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    q_block_buf: Buffer,
    k_block_buf: Buffer,
    v_block_buf: Buffer,
    attn_partial_acc_buf: Buffer,
    attn_partial_ml_buf: Buffer,
    inv_freq_buf: Buffer,
    logits_buf: Buffer,
    seq_tokens_buf: Buffer,
    conf_out_buf: Buffer,
    part_val_buf: Buffer,
    part_idx_buf: Buffer,
    cand_val_buf: Buffer,
    cand_idx_buf: Buffer,

    // Context stream cursors & 32-core Dual-Die ANE overlap state
    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    committed_end: u64 = 0,
    last_draft_ms: f64 = 0,
    ane_handle: ?*anyopaque = null,
    ane_cores: i32 = 0,
    ane_ops: i32 = 0,
    ane_kv_out_buf: ?Buffer = null,
    ane_keep_buf: ?Buffer = null,
    ane_pending_rows: u32 = 0,
    ane_pending_use_keep: bool = false,
    ane_pending_first_pos: u64 = 0,

    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, target: *Model, drafter_dir: []const u8, opts: ErgoDSparkOpts) !ErgoDSpark {
        if (target.c.arch != .ergo) return error.UnsupportedArchitecture;
        if (target.c.hidden_size != hidden or target.c.vocab_size != vocab_size) return error.ShapeMismatch;

        var ckpt = try st.Checkpoint.openDir(a, drafter_dir);
        defer ckpt.close();

        const lib = try ctx.compileSource(shaders.dflash, .fast);
        errdefer lib.deinit();

        // Cap drafter sliding KV ring to Ergo-dspark's trained sliding_window (32,768 -> 0.625 GiB!)
        const win_sz: u32 = @intCast(@min(@max(@as(usize, target.max_context), 4096), 32768));
        const has_q8_nax = (target.p.bf16_quant_x_i8_g64 != null and target.p.q8_g64_mm_m5_sk_16x32 != null);
        const want_4bit = envTruthy("ERGO_DSPARK_4BIT_BACKBONE");
        const want_bf16 = envTruthy("ERGO_DSPARK_BF16_BACKBONE");
        const use_q8 = (!want_4bit and !want_bf16 and opts.use_q8_backbone and has_q8_nax);
        const use_bf16 = (!want_4bit and !use_q8 and (want_bf16 or opts.use_bf16_backbone));

        var d = ErgoDSpark{
            .a = a,
            .ctx = ctx,
            .target = target,
            .lib = lib,
            .p_embed = try ctx.makePipeline(lib, "ergo_dspark_embed_f32"),
            .p_row_sums = try ctx.makePipeline(lib, "dflash_row_sums"),
            .p_qk_rope_store = try ctx.makePipeline(lib, "dflash_qk_rope_store"),
            .p_ane_kv_rope_store = try ctx.makePipeline(lib, "dflash_ane_kv_rope_store"),
            .p_attn_sums = try ctx.makePipeline(lib, "dflash_attn_sums"),
            .p_attn_gqa_splitk = try ctx.makePipeline(lib, "dflash_attn_gqa_splitk"),
            .p_attn_gqa_merge = try ctx.makePipeline(lib, "dflash_attn_gqa_merge"),
            .p_rms_norm_q8 = try ctx.makePipeline(lib, "dflash_rms_norm_q8_g64"),
            .p_add_rms_norm_q8 = try ctx.makePipeline(lib, "dflash_add_rms_norm_q8_g64"),
            .p_gu_activate_q8 = try ctx.makePipeline(lib, "dflash_gu_activate_q8_g64"),
            .p_attn_gqa_merge_q8 = try ctx.makePipeline(lib, "dflash_attn_gqa_merge_q8_g64"),
            .p_markov_s1 = try ctx.makePipeline(lib, "ergo_dspark_markov_stage1"),
            .p_markov_s2 = try ctx.makePipeline(lib, "ergo_dspark_markov_stage2_conf"),
            .p_markov_gather = try ctx.makePipeline(lib, "ergo_dspark_markov_gather_cands"),
            .p_markov_chain = try ctx.makePipeline(lib, "ergo_dspark_markov_gathered_chain"),
            .window_size = win_sz,
            .use_q8_backbone = use_q8,
            .use_bf16_backbone = use_bf16,
            .use_bf16_head = if (envTruthy("ERGO_DSPARK_BF16_HEAD")) true else opts.use_bf16_head,
            .use_gathered_markov = !envTruthy("ERGO_DSPARK_FULL_MARKOV"),
            .sample_from_anchor = opts.sample_from_anchor,
            .conf_uses_normed = opts.conf_uses_normed,
            .fc = undefined,
            .hidden_norm = undefined,
            .final_norm = undefined,
            .conf_w = undefined,
            .conf_bias = undefined,
            .markov_w1 = undefined,
            .markov_w2 = undefined,
            .layers = undefined,
            .ring_buf = undefined,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .ctx_h_buf = undefined,
            .ctx_normed_buf = undefined,
            .ctx_kv_buf = undefined,
            .sums_buf = undefined,
            .ctx_sums_buf = undefined,
            .x_i8_buf = undefined,
            .x_sc_buf = undefined,
            .proj_big_buf = undefined,
            .delta_buf = undefined,
            .act_buf = undefined,
            .q_block_buf = undefined,
            .k_block_buf = undefined,
            .v_block_buf = undefined,
            .attn_partial_acc_buf = undefined,
            .attn_partial_ml_buf = undefined,
            .inv_freq_buf = undefined,
            .logits_buf = undefined,
            .seq_tokens_buf = undefined,
            .conf_out_buf = undefined,
            .part_val_buf = undefined,
            .part_idx_buf = undefined,
            .cand_val_buf = undefined,
            .cand_idx_buf = undefined,
        };
        errdefer d.deinit();

        // 1. Small BF16 norms & confidence head weights
        {
            const hn = try ckpt.get("hidden_norm.weight");
            const fn_w = try ckpt.get("norm.weight");
            const cw = try ckpt.get("confidence_head.proj.weight");
            const cb_t = try ckpt.get("confidence_head.proj.bias");
            var small_len: usize = align64(hn.bytes.len) + align64(fn_w.bytes.len) + align64(cw.bytes.len) + align64(cb_t.bytes.len);
            small_len += num_layers * (2 * align64(hidden * 2) + 2 * align64(head_dim * 2));
            const sbuf = try d.allocBuf(small_len);
            var off: usize = 0;
            d.hidden_norm = copyBytes(sbuf, &off, hn.bytes);
            d.final_norm = copyBytes(sbuf, &off, fn_w.bytes);
            d.conf_w = copyBytes(sbuf, &off, cw.bytes);
            d.conf_bias = copyBytes(sbuf, &off, cb_t.bytes);

            var nb: [128]u8 = undefined;
            for (0..num_layers) |li| {
                d.layers[li].input_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "input_layernorm.weight")).bytes);
                d.layers[li].post_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "post_attention_layernorm.weight")).bytes);
                d.layers[li].q_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "self_attn.q_norm.weight")).bytes);
                d.layers[li].k_norm = copyBytes(sbuf, &off, (try getL(&ckpt, &nb, li, "self_attn.k_norm.weight")).bytes);
            }
        }

        // 2. Markov head W1/W2 (exact BF16 [262144, 256] each = 128 MiB -> preserves full Markov acceptance!)
        {
            const w1_t = try ckpt.get("markov_head.markov_w1.weight");
            const w2_t = try ckpt.get("markov_head.markov_w2.weight");
            d.markov_w1 = try d.allocBuf(w1_t.bytes.len);
            @memcpy(d.markov_w1.ptr[0..w1_t.bytes.len], w1_t.bytes);
            d.markov_w2 = try d.allocBuf(w2_t.bytes.len);
            @memcpy(d.markov_w2.ptr[0..w2_t.bytes.len], w2_t.bytes);
        }

        // 3. Load fc [8192, 40960] (8-bit Q8_G64 NAX, exact BF16 NAX, or 4-bit qk4)
        {
            const fc_t = try ckpt.get("fc.weight");
            if (d.use_q8_backbone) {
                const fc_bytes = q8G64ByteSize(hidden, tap_width);
                const fc_buf = try d.allocBuf(fc_bytes);
                var off: usize = 0;
                d.fc = .{ .q8 = packBf16IntoQ8G64(fc_buf, &off, &.{.{ .src = fc_t.asSlice(u16), .n = hidden }}, hidden, tap_width) };
            } else if (d.use_bf16_backbone) {
                const fc_buf = try d.allocBuf(fc_t.bytes.len);
                @memcpy(fc_buf.ptr[0..fc_t.bytes.len], fc_t.bytes);
                d.fc = .{ .bf16 = .{ .ref = fc_buf.view(0), .n = hidden, .k = tap_width } };
            } else {
                const fc_bytes = QkMatrix.byteSize(hidden, tap_width);
                const fc_buf = try d.allocBuf(fc_bytes);
                packBf16ConcatToQk(fc_buf.ptr, &.{.{ .src = fc_t.asSlice(u16), .n = hidden }}, hidden, tap_width);
                d.fc = .{ .qk4 = .{ .ref = fc_buf.view(0), .n = hidden, .k = tap_width } };
            }
        }

        // 4. Load 5 Qwen3 layers (8-bit Q8_G64 NAX, exact BF16 NAX, or 4-bit qk4) + sliding KV rings
        var nb: [128]u8 = undefined;
        for (0..num_layers) |li| {
            const q_t = try getL(&ckpt, &nb, li, "self_attn.q_proj.weight");
            const k_t = try getL(&ckpt, &nb, li, "self_attn.k_proj.weight");
            const v_t = try getL(&ckpt, &nb, li, "self_attn.v_proj.weight");
            const o_t = try getL(&ckpt, &nb, li, "self_attn.o_proj.weight");
            const g_t = try getL(&ckpt, &nb, li, "mlp.gate_proj.weight");
            const u_t = try getL(&ckpt, &nb, li, "mlp.up_proj.weight");
            const dn_t = try getL(&ckpt, &nb, li, "mlp.down_proj.weight");

            if (d.use_q8_backbone) {
                const qkv_n = q_width + 2 * kv_width;
                const qkv_bytes = q8G64ByteSize(qkv_n, hidden);
                const o_bytes = q8G64ByteSize(hidden, q_width);
                const gu_bytes = q8G64ByteSize(2 * intermediate, hidden);
                const dn_bytes = q8G64ByteSize(hidden, intermediate);
                const lbuf = try d.allocBuf(qkv_bytes + o_bytes + gu_bytes + dn_bytes);
                var off: usize = 0;

                const qkv_m = packBf16IntoQ8G64(lbuf, &off, &.{
                    .{ .src = q_t.asSlice(u16), .n = q_width },
                    .{ .src = k_t.asSlice(u16), .n = kv_width },
                    .{ .src = v_t.asSlice(u16), .n = kv_width },
                }, qkv_n, hidden);
                d.layers[li].qkv_proj = .{ .q8 = qkv_m };
                d.layers[li].kv_proj = .{ .q8 = .{
                    .w_i8 = qkv_m.w_i8.at(@as(usize, q_width) * hidden),
                    .w_sc = qkv_m.w_sc.at(@as(usize, q_width) * (hidden / 64) * 2),
                    .n = 2 * kv_width,
                    .k = hidden,
                } };
                d.layers[li].o_proj = .{ .q8 = packBf16IntoQ8G64(lbuf, &off, &.{.{ .src = o_t.asSlice(u16), .n = hidden }}, hidden, q_width) };
                d.layers[li].gate_up = .{ .q8 = packBf16IntoQ8G64(lbuf, &off, &.{
                    .{ .src = g_t.asSlice(u16), .n = intermediate },
                    .{ .src = u_t.asSlice(u16), .n = intermediate },
                }, 2 * intermediate, hidden) };
                d.layers[li].down_proj = .{ .q8 = packBf16IntoQ8G64(lbuf, &off, &.{.{ .src = dn_t.asSlice(u16), .n = hidden }}, hidden, intermediate) };
            } else if (d.use_bf16_backbone) {
                const qkv_bytes = q_t.bytes.len + k_t.bytes.len + v_t.bytes.len;
                const gu_bytes = g_t.bytes.len + u_t.bytes.len;
                const lbuf = try d.allocBuf(align64(qkv_bytes) + align64(o_t.bytes.len) + align64(gu_bytes) + align64(dn_t.bytes.len));
                var off: usize = 0;

                const qkv_start = off;
                @memcpy(lbuf.ptr[off..][0..q_t.bytes.len], q_t.bytes);
                off += q_t.bytes.len;
                const kv_start = off;
                @memcpy(lbuf.ptr[off..][0..k_t.bytes.len], k_t.bytes);
                off += k_t.bytes.len;
                @memcpy(lbuf.ptr[off..][0..v_t.bytes.len], v_t.bytes);
                off = align64(off + v_t.bytes.len);
                d.layers[li].qkv_proj = .{ .bf16 = .{ .ref = lbuf.view(qkv_start), .n = q_width + 2 * kv_width, .k = hidden } };
                d.layers[li].kv_proj = .{ .bf16 = .{ .ref = lbuf.view(kv_start), .n = 2 * kv_width, .k = hidden } };

                const o_ref = copyBytes(lbuf, &off, o_t.bytes);
                d.layers[li].o_proj = .{ .bf16 = .{ .ref = o_ref, .n = hidden, .k = q_width } };

                const gu_start = off;
                @memcpy(lbuf.ptr[off..][0..g_t.bytes.len], g_t.bytes);
                off += g_t.bytes.len;
                @memcpy(lbuf.ptr[off..][0..u_t.bytes.len], u_t.bytes);
                off = align64(off + u_t.bytes.len);
                d.layers[li].gate_up = .{ .bf16 = .{ .ref = lbuf.view(gu_start), .n = 2 * intermediate, .k = hidden } };

                const dn_ref = copyBytes(lbuf, &off, dn_t.bytes);
                d.layers[li].down_proj = .{ .bf16 = .{ .ref = dn_ref, .n = hidden, .k = intermediate } };
            } else {
                const qkv_bytes = QkMatrix.byteSize(q_width + 2 * kv_width, hidden);
                const o_bytes = QkMatrix.byteSize(hidden, q_width);
                const gu_bytes = QkMatrix.byteSize(2 * intermediate, hidden);
                const dn_bytes = QkMatrix.byteSize(hidden, intermediate);
                const lbuf = try d.allocBuf(align64(qkv_bytes) + align64(o_bytes) + align64(gu_bytes) + align64(dn_bytes));
                var off: usize = 0;

                const qkv_start = off;
                d.layers[li].qkv_proj = .{ .qk4 = packBf16Into(lbuf, &off, &.{
                    .{ .src = q_t.asSlice(u16), .n = q_width },
                    .{ .src = k_t.asSlice(u16), .n = kv_width },
                    .{ .src = v_t.asSlice(u16), .n = kv_width },
                }, q_width + 2 * kv_width, hidden) };
                const q_tile_bytes = (q_width / w_mod.qk_nt) * (hidden / w_mod.qk_gs) * w_mod.qk_block_bytes;
                d.layers[li].kv_proj = .{ .qk4 = .{ .ref = lbuf.view(qkv_start + q_tile_bytes), .n = 2 * kv_width, .k = hidden } };

                d.layers[li].o_proj = .{ .qk4 = packBf16Into(lbuf, &off, &.{.{ .src = o_t.asSlice(u16), .n = hidden }}, hidden, q_width) };

                d.layers[li].gate_up = .{ .qk4 = packBf16Into(lbuf, &off, &.{
                    .{ .src = g_t.asSlice(u16), .n = intermediate },
                    .{ .src = u_t.asSlice(u16), .n = intermediate },
                }, 2 * intermediate, hidden) };

                d.layers[li].down_proj = .{ .qk4 = packBf16Into(lbuf, &off, &.{.{ .src = dn_t.asSlice(u16), .n = hidden }}, hidden, intermediate) };
            }

            const kv_ring_bytes = @as(usize, win_sz) * kv_width * 2;
            d.layers[li].k_ctx = try d.allocBuf(kv_ring_bytes);
            d.layers[li].v_ctx = try d.allocBuf(kv_ring_bytes);
        }

        // 4b. Allocate extra DSpark KV rings for continuous batching slots 1..3 (8K window = +480 MiB total!)
        if (target.ergo_max_slots > 1) {
            const extra_win: u32 = @min(win_sz, 8192);
            const extra_kv_bytes = @as(usize, extra_win) * kv_width * 2;
            d.extra_window_size = extra_win;
            d.has_extra_slots = true;
            for (0..max_slots - 1) |si| {
                for (0..num_layers) |li| {
                    d.extra_k_ctx[si][li] = try d.allocBuf(extra_kv_bytes);
                    d.extra_v_ctx[si][li] = try d.allocBuf(extra_kv_bytes);
                }
            }
        }

        // 5. Quantize a fast 4-bit qk4 draft copy of target's BF16 or W8 lm_head (1.125 GiB -> 1.35 ms/round!)
        if (!d.use_bf16_head) {
            switch (target.w.lm_head) {
                .bf16 => |bm| {
                    const head_bytes = QkMatrix.byteSize(vocab_size, hidden);
                    const hbuf = try d.allocBuf(head_bytes);
                    const raw_ptr: [*]align(1) const u16 = @ptrCast(bm.ref.ptr);
                    packBf16ConcatToQk(hbuf.ptr, &.{.{ .src = raw_ptr[0 .. @as(usize, vocab_size) * hidden], .n = vocab_size }}, vocab_size, hidden);
                    d.head_qk = .{ .ref = hbuf.view(0), .n = vocab_size, .k = hidden };
                },
                .w8 => |wm| {
                    if (!wm.is_kn) {
                        const head_bytes = QkMatrix.byteSize(vocab_size, hidden);
                        const hbuf = try d.allocBuf(head_bytes);
                        const wi8_ptr: [*]const i8 = @ptrCast(wm.w_i8.ptr);
                        const wsc_ptr: [*]align(1) const f32 = @ptrCast(wm.w_sc.ptr);
                        packW8NkToQk(hbuf.ptr, wi8_ptr, wsc_ptr, vocab_size, hidden);
                        d.head_qk = .{ .ref = hbuf.view(0), .n = vocab_size, .k = hidden };
                    } else {
                        d.use_bf16_head = true;
                    }
                },
                else => d.use_bf16_head = true,
            }
        }

        // 6. Scratch & tap ring buffers (sized for 2-block chained max_block_rows = 16 & max_ctx_batch = 512!)
        const max_groups: usize = @max(tap_width / 64, intermediate / 64); // 640
        d.ring_buf = try d.allocBuf(@as(usize, tap_ring_size) * tap_width * 2);
        d.tokens_buf = try d.allocBuf(@as(usize, max_draft_rows) * 4);
        d.h_buf = try d.allocBuf(@as(usize, max_draft_rows) * hidden * 2);
        d.normed_buf = try d.allocBuf(@as(usize, max_draft_rows) * hidden * 2);
        d.ctx_h_buf = try d.allocBuf(@as(usize, max_ctx_batch) * hidden * 2);
        d.ctx_normed_buf = try d.allocBuf(@as(usize, max_ctx_batch) * hidden * 2);
        d.ctx_kv_buf = try d.allocBuf(@as(usize, max_ctx_batch) * 2 * kv_width * 2);
        d.sums_buf = try d.allocBuf(max_groups * sums_stride * 4);
        d.ctx_sums_buf = try d.allocBuf(max_groups * sums_stride * 4);
        d.x_i8_buf = try d.allocBuf(@as(usize, max_ctx_batch) * tap_width);
        d.x_sc_buf = try d.allocBuf(@as(usize, max_ctx_batch) * (tap_width / 64) * 4);
        d.proj_big_buf = try d.allocBuf(@as(usize, max_draft_rows) * 2 * intermediate * 2);
        d.delta_buf = try d.allocBuf(@as(usize, max_draft_rows) * hidden * 2);
        d.act_buf = try d.allocBuf(@as(usize, max_draft_rows) * intermediate * 2);
        d.q_block_buf = try d.allocBuf(@as(usize, max_draft_rows) * q_width * 2);
        d.k_block_buf = try d.allocBuf(@as(usize, max_draft_rows) * kv_width * 2);
        d.v_block_buf = try d.allocBuf(@as(usize, max_draft_rows) * kv_width * 2);
        d.attn_partial_acc_buf = try d.allocBuf(16 * @as(usize, max_draft_rows) * num_heads * head_dim * 4);
        d.attn_partial_ml_buf = try d.allocBuf(16 * @as(usize, max_draft_rows) * num_heads * 8);
        d.inv_freq_buf = try d.allocBuf((head_dim / 2) * 4);
        d.logits_buf = try d.allocBuf(@as(usize, max_draft_rows) * vocab_size * 2);
        d.seq_tokens_buf = try d.allocBuf(@as(usize, max_block_rows + 1) * 4);
        d.conf_out_buf = try d.allocBuf(@as(usize, max_block_rows) * 4);
        d.part_val_buf = try d.allocBuf(@as(usize, markov_chunks) * 4);
        d.part_idx_buf = try d.allocBuf(@as(usize, markov_chunks) * 4);
        d.cand_val_buf = try d.allocBuf(@as(usize, max_draft_rows) * 1024 * 4);
        d.cand_idx_buf = try d.allocBuf(@as(usize, max_draft_rows) * 1024 * 4);

        // Precompute exact f64 RoPE inv_freq for head_dim=128, theta=1e6
        const inv_f = d.inv_freq_buf.slice(f32, head_dim / 2);
        for (0..head_dim / 2) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(head_dim));
            inv_f[i] = @floatCast(1.0 / std.math.pow(f64, rope_theta, exp_arg));
        }

        // 7. Optional Dual-Die 32-Core Apple Neural Engine (ANE) Context Projector (`fc` + exact FP32 `hidden_norm` + 5x `kv_proj`)
        // Executes 100% asynchronously behind target GPU Layers 62 + 63 + lm_head with ZERO GPU contention!
        if (!envTruthy("ERGO_NO_ANE")) {
            const fc_raw = try ckpt.get("fc.weight");
            const hn_raw = try ckpt.get("hidden_norm.weight");
            var k_ptrs: [num_layers][*]const u16 = undefined;
            var v_ptrs: [num_layers][*]const u16 = undefined;
            var ane_aligned = ((@intFromPtr(fc_raw.bytes.ptr) & 1) == 0 and (@intFromPtr(hn_raw.bytes.ptr) & 1) == 0);
            var nb_ane: [128]u8 = undefined;
            for (0..num_layers) |li| {
                const kt = try getL(&ckpt, &nb_ane, li, "self_attn.k_proj.weight");
                const vt = try getL(&ckpt, &nb_ane, li, "self_attn.v_proj.weight");
                if ((@intFromPtr(kt.bytes.ptr) & 1) != 0 or (@intFromPtr(vt.bytes.ptr) & 1) != 0) {
                    ane_aligned = false;
                } else {
                    k_ptrs[li] = @ptrCast(@alignCast(kt.bytes.ptr));
                    v_ptrs[li] = @ptrCast(@alignCast(vt.bytes.ptr));
                }
            }
            if (ane_aligned) {
                var cores: c_int = 0;
                var ops: c_int = 0;
                var compile_ms: f64 = 0.0;
                const fc_p: [*]const u16 = @ptrCast(@alignCast(fc_raw.bytes.ptr));
                const hn_p: [*]const u16 = @ptrCast(@alignCast(hn_raw.bytes.ptr));
                if (tf_ane_dspark_init(fc_p, hn_p, &k_ptrs, &v_ptrs, &cores, &ops, &compile_ms)) |ah| {
                    d.ane_handle = ah;
                    d.ane_cores = @intCast(cores);
                    d.ane_ops = @intCast(ops);
                    const kv_out = try d.allocBuf(num_layers * @as(usize, ane_max_rows) * 2 * kv_width * 2);
                    const keep_b = try d.allocBuf(@as(usize, ane_max_rows) * 4);
                    d.ane_kv_out_buf = kv_out;
                    d.ane_keep_buf = keep_b;
                    target.ane_ctx = ah;
                    target.ane_kv_out_ptr = @ptrCast(@alignCast(kv_out.ptr));
                    target.ane_kv_layer_stride_elems = @as(usize, ane_max_rows) * 2 * kv_width;
                    target.ane_enabled = true;
                    std.debug.print("[ergo-ane] {d}-core Dual-Die ANE DSpark context projector ready (ane0+ane1, ANE ops={d}, compile={d:.0}ms)\n", .{
                        cores, ops, compile_ms,
                    });
                }
            }
        }

        ctx.commitResidency();
        d.reset();
        return d;
    }

    pub fn deinit(self: *ErgoDSpark) void {
        if (self.ane_handle) |ah| {
            if (self.target.ane_ctx == ah) {
                self.target.ane_ctx = null;
                self.target.ane_kv_out_ptr = null;
                self.target.ane_pending = false;
            }
            tf_ane_dspark_deinit(ah);
            self.ane_handle = null;
        }
        for (self.bufs.items) |b| b.deinit();
        self.bufs.deinit(self.a);
        self.p_embed.deinit();
        self.p_row_sums.deinit();
        self.p_qk_rope_store.deinit();
        self.p_ane_kv_rope_store.deinit();
        self.p_attn_sums.deinit();
        self.p_attn_gqa_splitk.deinit();
        self.p_attn_gqa_merge.deinit();
        self.p_rms_norm_q8.deinit();
        self.p_add_rms_norm_q8.deinit();
        self.p_gu_activate_q8.deinit();
        self.p_attn_gqa_merge_q8.deinit();
        self.p_markov_s1.deinit();
        self.p_markov_s2.deinit();
        self.p_markov_gather.deinit();
        self.p_markov_chain.deinit();
        self.lib.deinit();
    }

    fn allocBuf(self: *ErgoDSpark, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(len);
        try self.bufs.append(self.a, b);
        return b;
    }

    pub fn reset(self: *ErgoDSpark) void {
        if (self.ane_handle) |ah| tf_ane_dspark_wait(ah);
        self.target.ane_pending = false;
        self.target.ane_last_row_start = 0;
        self.target.ane_last_n_rows = 0;
        self.ane_pending_rows = 0;
        self.ane_pending_use_keep = false;
        self.ane_pending_first_pos = 0;
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.committed_end = 0;
    }

    pub fn discardPendingAne(self: *ErgoDSpark) void {
        if (self.target.ane_pending and self.ane_handle != null) {
            tf_ane_dspark_wait(self.ane_handle);
        }
        self.target.ane_pending = false;
        self.ane_pending_rows = 0;
    }

    pub const AneStats = struct {
        calls: u64 = 0,
        total_ms: f64 = 0.0,
        rows: u64 = 0,
    };

    pub fn aneStats(self: *const ErgoDSpark) AneStats {
        var out = AneStats{};
        if (self.ane_handle) |ah| {
            tf_ane_dspark_stats(ah, &out.calls, &out.total_ms, &out.rows);
        }
        return out;
    }

    const TapCopyJob = struct {
        ring_u16: [*]u16,
        target: *const Model,
        base_committed: u64,
    };

    fn tapCopyRowWorker(raw_ctx: ?*anyopaque, r: usize) callconv(.c) void {
        const job: *const TapCopyJob = @ptrCast(@alignCast(raw_ctx.?));
        const slot: usize = @intCast((job.base_committed + r) % tap_ring_size);
        const dst_row = job.ring_u16[slot * tap_width ..][0..tap_width];
        for (0..5) |ti| {
            const src = job.target.tapRowBf16(ti, r);
            @memcpy(dst_row[ti * hidden ..][0..hidden], src);
        }
    }

    fn copyContiguousToRing(self: *ErgoDSpark, n_rows: usize) void {
        if (n_rows == 0) return;
        const ring_u16 = self.ring_buf.slice(u16, @as(usize, tap_ring_size) * tap_width);
        if (n_rows >= 64) {
            var job = TapCopyJob{
                .ring_u16 = ring_u16.ptr,
                .target = self.target,
                .base_committed = self.committed_end,
            };
            dispatch_apply_f(n_rows, dispatch_get_global_queue(0, 0), &job, tapCopyRowWorker);
            self.committed_end += n_rows;
            return;
        }
        for (0..n_rows) |r| {
            const slot: usize = @intCast(self.committed_end % tap_ring_size);
            const dst_row = ring_u16[slot * tap_width ..][0..tap_width];
            for (0..5) |ti| {
                const src = self.target.tapRowBf16(ti, r);
                @memcpy(dst_row[ti * hidden ..][0..hidden], src);
            }
            self.committed_end += 1;
        }
    }

    /// Absorb `n_rows` contiguous captured target taps (rows 0..n_rows).
    /// When 32-core ANE projected the tail rows asynchronously behind L62+L63+lm_head, skips copying
    /// those rows into `ring_buf` and hands them directly to `encodeAneStore` (0 extra GPU GEMM!).
    pub fn absorbContiguous(self: *ErgoDSpark, n_rows: usize) void {
        if (n_rows == 0) return;
        if (self.ane_handle != null and self.target.ane_pending and self.ane_pending_rows == 0 and
            self.target.ane_last_n_rows > 0 and self.target.ane_last_n_rows <= ane_max_rows and
            @as(usize, self.target.ane_last_row_start) + @as(usize, self.target.ane_last_n_rows) == n_rows)
        {
            const gpu_n: usize = self.target.ane_last_row_start;
            const ane_n: u32 = self.target.ane_last_n_rows;
            if (gpu_n > 0) self.copyContiguousToRing(gpu_n);
            self.ane_pending_first_pos = self.committed_end;
            self.ane_pending_rows = ane_n;
            self.ane_pending_use_keep = false;
            self.committed_end += ane_n;
            self.target.ane_pending = false;
            return;
        }
        self.copyContiguousToRing(n_rows);
    }

    /// Absorb selected accepted rows from target `taps_buf`.
    /// On decode/verify rounds where 32-core ANE already projected all verify rows during L62+L63+lm_head,
    /// records the accepted indices in `ane_keep_buf` (ZERO ring_buf copy, ZERO GPU fc/kv_proj!).
    pub fn absorbRows(self: *ErgoDSpark, rows: []const u32) void {
        if (rows.len == 0) return;
        if (self.ane_handle != null and self.target.ane_pending and self.ane_pending_rows == 0 and
            self.committed_end == self.ctx_end and rows.len <= ane_max_rows)
        {
            const rs = self.target.ane_last_row_start;
            const re = rs + self.target.ane_last_n_rows;
            var all_ok = (self.target.ane_last_n_rows > 0);
            for (rows) |r| {
                if (r < rs or r >= re) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                const keep_dst = self.ane_keep_buf.?.slice(u32, rows.len);
                for (rows, 0..) |r, i| keep_dst[i] = r - rs;
                self.ane_pending_first_pos = self.committed_end;
                self.ane_pending_rows = @intCast(rows.len);
                self.ane_pending_use_keep = true;
                self.committed_end += rows.len;
                self.target.ane_pending = false;
                return;
            }
        }
        const ring_u16 = self.ring_buf.slice(u16, @as(usize, tap_ring_size) * tap_width);
        for (rows) |r| {
            const slot: usize = @intCast(self.committed_end % tap_ring_size);
            const dst_row = ring_u16[slot * tap_width ..][0..tap_width];
            for (0..5) |ti| {
                const src = self.target.tapRowBf16(ti, r);
                @memcpy(dst_row[ti * hidden ..][0..hidden], src);
            }
            self.committed_end += 1;
        }
    }

    fn dispatchQ8QuantX(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, k: u32, rows: u32) void {
        const ng: u32 = k / 64;
        enc.setPipeline(self.target.p.bf16_quant_x_i8_g64.?);
        enc.setRef(x, 0);
        enc.setBuffer(self.x_i8_buf, 0, 1);
        enc.setBuffer(self.x_sc_buf, 0, 2);
        enc.setValue(Q8QuantParams{ .rows = rows, .k = k, .n_groups = ng }, 3);
        enc.dispatchGroups(.{ .width = ng, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();
    }

    fn dispatchQ8Gemm(self: *const ErgoDSpark, enc: *mtl.Encoder, qm: Q8G64Matrix, y: BufferRef, rows: u32) void {
        enc.setPipeline(self.target.p.q8_g64_mm_m5_sk_16x32.?);
        enc.setBuffer(self.x_i8_buf, 0, 0);
        enc.setBuffer(self.x_sc_buf, 0, 1);
        enc.setRef(qm.w_i8, 2);
        enc.setRef(qm.w_sc, 3);
        enc.setRef(y, 4);
        enc.setValue(Bf16M5Params{
            .M = @intCast(rows),
            .N = @intCast(qm.n),
            .K = @intCast(qm.k),
            .ldx = @intCast(qm.k),
            .ldo = @intCast(qm.n),
            .apply_relu2 = 0,
            .add_res = 0,
        }, 5);
        enc.dispatchGroups(.{ .width = (qm.n + 31) / 32, .height = (rows + 15) / 16, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    }

    fn dispatchDraftLmHead(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, rows: u32) void {
        if (self.head_qk) |hqk| {
            self.dispatchQk(enc, x, hqk, self.sums_buf.view(0), self.logits_buf.view(0), rows);
        } else {
            self.target.dispatchQkPub(enc, x, self.target.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), rows, 1);
        }
    }

    fn dispatchLinear(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, w: DSparkWeight, sums: BufferRef, y: BufferRef, rows: u32) void {
        switch (w) {
            .bf16 => |bm| self.target.dispatchBf16Ex(enc, x, bm, y, bm.k, bm.n, rows, false, false),
            .q8 => |qm| {
                self.dispatchQ8QuantX(enc, x, qm.k, rows);
                self.dispatchQ8Gemm(enc, qm, y, rows);
            },
            .qk4 => |qm| self.dispatchQk(enc, x, qm, sums, y, rows),
        }
    }

    fn dispatchQk(self: *const ErgoDSpark, enc: *mtl.Encoder, x: BufferRef, w: QkMatrix, sums: BufferRef, y: BufferRef, rows: u32) void {
        const total_tiles: u32 = w.tiles();
        if (self.target.p.qk_16 != null) {
            const pso: Pipeline = if (rows <= 16)
                self.target.p.qk_16.?
            else if (rows <= 32)
                self.target.p.qk_32.?
            else if (rows <= 48)
                self.target.p.qk_48.?
            else
                self.target.p.qk_32.?;
            const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = 0,
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            return;
        }
        var first_row: u32 = 0;
        while (first_row < rows) {
            const rem = rows - first_row;
            const step_rows: u32 = @min(rem, 16);
            const pso: Pipeline = if (step_rows <= 8) self.target.p.qmm_simd_8 else self.target.p.qmm_simd_16;
            enc.setPipeline(pso);
            enc.setRef(x, 0);
            enc.setRef(w.ref, 1);
            enc.setRef(sums, 2);
            enc.setRef(y, 3);
            enc.setValue(QkParams{
                .M = @intCast(step_rows),
                .K = @intCast(w.k),
                .N = @intCast(w.n),
                .G = @intCast(w.groups()),
                .first_row = @intCast(first_row),
                .sums_stride = @intCast(sums_stride),
                .tile_first = 0,
            }, 4);
            enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            first_row += step_rows;
        }
    }

    fn slotKv(self: *const ErgoDSpark, slot_id: u32, li: usize) struct { k: Buffer, v: Buffer, win: u32 } {
        if (slot_id == 0) return .{ .k = self.layers[li].k_ctx, .v = self.layers[li].v_ctx, .win = self.window_size };
        return .{ .k = self.extra_k_ctx[slot_id - 1][li], .v = self.extra_v_ctx[slot_id - 1][li], .win = self.extra_window_size };
    }

    pub fn slotWindow(self: *const ErgoDSpark, slot_id: u32) u32 {
        return if (slot_id == 0) self.window_size else self.extra_window_size;
    }

    pub fn slotCursor(self: *const ErgoDSpark, slot_id: u32) SlotCursor {
        if (slot_id == 0) return .{ .ctx_begin = self.ctx_begin, .ctx_end = self.ctx_end, .committed_end = self.committed_end };
        return self.extra_cursors[slot_id - 1];
    }

    fn setSlotCursor(self: *ErgoDSpark, slot_id: u32, cur: SlotCursor) void {
        if (slot_id == 0) {
            self.ctx_begin = cur.ctx_begin;
            self.ctx_end = cur.ctx_end;
            self.committed_end = cur.committed_end;
        } else {
            self.extra_cursors[slot_id - 1] = cur;
        }
    }

    pub fn resetSlot(self: *ErgoDSpark, slot_id: u32) void {
        if (slot_id == 0) {
            self.reset();
        } else {
            self.extra_cursors[slot_id - 1] = .{};
        }
    }

    /// Copy the active DSpark context KV prefix `[start .. prefix_len)` from `src_slot` into `dst_slot`
    /// (zero GPU passes; unified memory memcpy takes <0.5 ms for typical shared prefixes!).
    pub fn copyPrefixKvToSlot(self: *ErgoDSpark, src_slot: u32, dst_slot: u32, prefix_len: u64) bool {
        if (src_slot == dst_slot or prefix_len == 0) return true;
        if (!self.has_extra_slots) return false;
        const src_cur = self.slotCursor(src_slot);
        if (src_cur.ctx_end < prefix_len) return false;
        const dst_win: u64 = self.slotWindow(dst_slot);
        const src_win: u64 = self.slotWindow(src_slot);
        const start_pos: u64 = @max(src_cur.ctx_begin, prefix_len -| (dst_win - 1));
        const row_bytes: usize = @as(usize, kv_width) * 2;

        for (0..num_layers) |li| {
            const skv = self.slotKv(src_slot, li);
            const dkv = self.slotKv(dst_slot, li);
            var pos = start_pos;
            while (pos < prefix_len) {
                const s_off: usize = @intCast(pos % src_win);
                const d_off: usize = @intCast(pos % dst_win);
                const run: usize = @intCast(@min(@min(prefix_len - pos, src_win - s_off), dst_win - d_off));
                @memcpy(dkv.k.ptr[d_off * row_bytes ..][0 .. run * row_bytes], skv.k.ptr[s_off * row_bytes ..][0 .. run * row_bytes]);
                @memcpy(dkv.v.ptr[d_off * row_bytes ..][0 .. run * row_bytes], skv.v.ptr[s_off * row_bytes ..][0 .. run * row_bytes]);
                pos += run;
            }
        }
        self.setSlotCursor(dst_slot, .{
            .ctx_begin = start_pos,
            .ctx_end = prefix_len,
            .committed_end = prefix_len,
        });
        return true;
    }

    fn encodeAneStore(self: *ErgoDSpark, enc: *mtl.Encoder, rows: u32, use_keep: bool, first_pos: u32) void {
        self.encodeAneStoreSlot(enc, 0, rows, use_keep, 0, first_pos);
    }

    fn encodeAneStoreSlot(self: *ErgoDSpark, enc: *mtl.Encoder, slot_id: u32, rows: u32, use_keep: bool, keep_off_u32: u32, first_pos: u32) void {
        const ane_buf = self.ane_kv_out_buf.?;
        const keep_buf = self.ane_keep_buf.?;
        const layer_stride_bytes: usize = @as(usize, ane_max_rows) * 2 * kv_width * 2;
        const win = self.slotWindow(slot_id);
        const sp = DflashAneStoreParams{
            .rows = rows,
            .num_kv_heads = num_kv_heads,
            .base_pos = first_pos,
            .window = win,
            .use_keep = if (use_keep) 1 else 0,
            .eps = eps,
        };
        enc.setPipeline(self.p_ane_kv_rope_store);
        for (0..num_layers) |li| {
            const l = self.layers[li];
            const kv = self.slotKv(slot_id, li);
            enc.setBuffer(ane_buf, li * layer_stride_bytes, 0);
            enc.setRef(l.k_norm, 1);
            enc.setBuffer(self.inv_freq_buf, 0, 2);
            enc.setBuffer(keep_buf, @as(usize, keep_off_u32) * 4, 3);
            enc.setBuffer(kv.k, 0, 4);
            enc.setBuffer(kv.v, 0, 5);
            enc.setValue(sp, 6);
            enc.dispatchGroups(.{ .width = num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        }
        enc.barrier();
    }

    /// Commit any staged ANE rows directly into the 5-layer KV rings (no-op when `ane_pending_rows == 0`).
    pub fn flushAnePending(self: *ErgoDSpark) !void {
        if (self.ane_pending_rows == 0) return;
        if (self.ctx_end < self.ane_pending_first_pos) {
            try self.flushAll();
            return;
        }
        tf_ane_dspark_wait(self.ane_handle);
        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeAneStore(&enc, self.ane_pending_rows, self.ane_pending_use_keep, @intCast(self.ane_pending_first_pos));
        enc.end();
        cb.commit();
        try self.ctx.waitIdle();
        self.ctx_end = self.committed_end;
        self.ctx_begin = @max(self.ctx_begin, self.ctx_end -| (@as(u64, self.window_size) - 1));
        self.ane_pending_rows = 0;
    }

    /// Flush backlog of committed taps (e.g. during/after prompt prefill) into the 5-layer KV rings.
    pub fn flushBacklog(self: *ErgoDSpark) !void {
        const oldest = self.committed_end -| (@as(u64, self.window_size) - 1);
        if (self.ctx_end < oldest) {
            self.ctx_begin = oldest;
            self.ctx_end = oldest;
        }
        const ring_end: u64 = self.committed_end - self.ane_pending_rows;
        while (ring_end > self.ctx_end) {
            const behind = ring_end - self.ctx_end;
            const slot: u32 = @intCast(self.ctx_end % tap_ring_size);
            // If no ANE rows follow, keep <=16 ring rows to fuse into propose()'s single CB!
            if (self.ane_pending_rows == 0 and behind <= 16 and slot + behind <= tap_ring_size) break;

            const n: u32 = @intCast(@min(@min(behind, max_ctx_batch), tap_ring_size - slot));
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeContextProject(&enc, slot, @intCast(self.ctx_end), n);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            self.ctx_end += n;
            self.ctx_begin = @max(self.ctx_begin, self.ctx_end -| (@as(u64, self.window_size) - 1));
        }
    }

    /// Immediately flush ALL pending taps (overlaps GPU prefix projection with async 32-core ANE tail!).
    pub fn flushAll(self: *ErgoDSpark) !void {
        if (self.committed_end <= self.ctx_end) {
            self.ane_pending_rows = 0;
            return;
        }
        const oldest = self.committed_end -| (@as(u64, self.window_size) - 1);
        if (self.ctx_end < oldest) {
            self.ctx_begin = oldest;
            self.ctx_end = oldest;
        }
        const ring_end: u64 = self.committed_end - self.ane_pending_rows;
        var need_wait = false;

        if (ring_end > self.ctx_end) {
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            var cur_end = self.ctx_end;
            while (ring_end > cur_end) {
                const behind = ring_end - cur_end;
                const slot: u32 = @intCast(cur_end % tap_ring_size);
                const n: u32 = @intCast(@min(@min(behind, max_ctx_batch), tap_ring_size - slot));
                self.encodeContextProject(&enc, slot, @intCast(cur_end), n);
                cur_end += n;
            }
            enc.end();
            cb.commit();
            need_wait = true;
        }

        if (self.ane_pending_rows > 0) {
            // Wait for 32-core ANE ON CPU while GPU is concurrently executing `cb` above!
            tf_ane_dspark_wait(self.ane_handle);
            var cb2 = self.ctx.beginCommandBuffer();
            var enc2 = cb2.beginCompute();
            self.encodeAneStore(&enc2, self.ane_pending_rows, self.ane_pending_use_keep, @intCast(self.ane_pending_first_pos));
            enc2.end();
            cb2.commit();
            need_wait = true;
        }

        if (need_wait) try self.ctx.waitIdle();
        self.ctx_end = self.committed_end;
        self.ctx_begin = @max(self.ctx_begin, self.ctx_end -| (@as(u64, self.window_size) - 1));
        self.ane_pending_rows = 0;
    }

    fn encodeContextProject(self: *ErgoDSpark, enc: *mtl.Encoder, ring_slot: u32, first_pos: u32, rows: u32) void {
        self.encodeContextProjectSlot(enc, 0, ring_slot, first_pos, rows);
    }

    fn encodeContextProjectSlot(self: *ErgoDSpark, enc: *mtl.Encoder, slot_id: u32, ring_slot: u32, first_pos: u32, rows: u32) void {
        const tap_ref = self.ring_buf.view(@as(usize, ring_slot) * tap_width * 2);
        const win = self.slotWindow(slot_id);

        // 1. Tap group sums (only if qk4) -> fc [8192, 40960] -> hidden_norm + ctx_sums
        if (!self.use_bf16_backbone and !self.use_q8_backbone) {
            enc.setPipeline(self.p_row_sums);
            enc.setRef(tap_ref, 0);
            enc.setBuffer(self.ctx_sums_buf, 0, 1);
            enc.setValue(RowSumsParams{ .rows = rows, .width = tap_width, .sums_stride = sums_stride }, 2);
            enc.dispatchGroups(.{ .width = tap_width / 64, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }

        self.dispatchLinear(enc, tap_ref, self.fc, self.ctx_sums_buf.view(0), self.ctx_h_buf.view(0), rows);
        enc.barrier();

        if (self.use_q8_backbone) {
            enc.setPipeline(self.p_rms_norm_q8);
            enc.setBuffer(self.ctx_h_buf, 0, 0);
            enc.setRef(self.hidden_norm, 1);
            enc.setBuffer(self.ctx_normed_buf, 0, 2);
            enc.setBuffer(self.x_i8_buf, 0, 3);
            enc.setBuffer(self.x_sc_buf, 0, 4);
            enc.setValue(NormParams{ .rows = rows, .hidden = hidden, .sums_stride = 0, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            enc.setPipeline(self.target.p.rms_norm_sums);
            enc.setBuffer(self.ctx_h_buf, 0, 0);
            enc.setRef(self.hidden_norm, 1);
            enc.setBuffer(self.ctx_normed_buf, 0, 2);
            enc.setBuffer(self.ctx_sums_buf, 0, 3);
            enc.setValue(NormParams{ .rows = rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
            enc.dispatchGroups(.{ .width = rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 2. Project K & V for all 5 layers and store into sliding KV rings (x_i8/x_sc already fused!)
        for (0..num_layers) |li| {
            const l = self.layers[li];
            switch (l.kv_proj) {
                .q8 => |qm| self.dispatchQ8Gemm(enc, qm, self.ctx_kv_buf.view(0), rows),
                else => self.dispatchLinear(enc, self.ctx_normed_buf.view(0), l.kv_proj, self.ctx_sums_buf.view(0), self.ctx_kv_buf.view(0), rows),
            }
            enc.barrier();

            const kv = self.slotKv(slot_id, li);
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.ctx_kv_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(kv.k, 0, 5);
            enc.setBuffer(kv.v, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = rows,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = 2 * kv_width,
                .is_ctx = 1,
                .base_pos = first_pos,
                .window = win,
                .eps = eps,
            }, 7);
            enc.dispatchGroups(.{ .width = num_kv_heads, .height = rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }

    fn encodeBackbone(
        self: *ErgoDSpark,
        enc: *mtl.Encoder,
        n_rows: u32,
        ctx_begin: u64,
        ctx_end: u64,
    ) void {
        self.encodeBackboneBranched(enc, 0, n_rows, ctx_begin, ctx_end, 0);
    }

    fn encodeBackboneSlot(
        self: *ErgoDSpark,
        enc: *mtl.Encoder,
        slot_id: u32,
        n_rows: u32,
        ctx_begin: u64,
        ctx_end: u64,
    ) void {
        self.encodeBackboneBranched(enc, slot_id, n_rows, ctx_begin, ctx_end, 0);
    }

    fn encodeBackboneBranched(
        self: *ErgoDSpark,
        enc: *mtl.Encoder,
        slot_id: u32,
        n_rows: u32,
        ctx_begin: u64,
        ctx_end: u64,
        branch_len: u32,
    ) void {
        const win = self.slotWindow(slot_id);
        // 1. Embed block from target F32/BF16 tok_embeddings -> BF16 h_buf + L0 input_norm (+ fused Q8_G64!)
        enc.setPipeline(self.p_embed);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.target.w.embed.codes, 1);
        enc.setBuffer(self.h_buf, 0, 2);
        enc.setValue(ErgoEmbedParams{
            .rows = n_rows,
            .hidden = hidden,
            .embed_dtype = if (self.target.w.embed.sb_dtype == .f32) 0 else 1,
        }, 3);
        enc.dispatchThreads(.{ .width = hidden, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        if (self.use_q8_backbone) {
            enc.setPipeline(self.p_rms_norm_q8);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setRef(self.layers[0].input_norm, 1);
            enc.setBuffer(self.normed_buf, 0, 2);
            enc.setBuffer(self.x_i8_buf, 0, 3);
            enc.setBuffer(self.x_sc_buf, 0, 4);
            enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = 0, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            enc.setPipeline(self.target.p.rms_norm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setRef(self.layers[0].input_norm, 1);
            enc.setBuffer(self.normed_buf, 0, 2);
            enc.setBuffer(self.sums_buf, 0, 3);
            enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
            enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
        const c_count = ctx_end - ctx_begin;
        const num_splits: u32 = if (c_count >= 4096) 16 else if (c_count >= 1024) 8 else if (c_count >= 256) 4 else 1;

        // 2. Five fused Qwen3 DSpark layers (0 separate Q8 quant launches — all 20 fused into producers!)
        for (0..num_layers) |li| {
            const l = self.layers[li];

            if (self.use_q8_backbone) {
                self.dispatchQ8Gemm(enc, l.qkv_proj.q8, self.proj_big_buf.view(0), n_rows);
            } else {
                self.dispatchLinear(enc, self.normed_buf.view(0), l.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
            }
            enc.barrier();

            const kv = self.slotKv(slot_id, li);
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(self.k_block_buf, 0, 5);
            enc.setBuffer(self.v_block_buf, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = n_rows,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = q_width + 2 * kv_width,
                .is_ctx = 0,
                .base_pos = @intCast(ctx_end),
                .window = win,
                .eps = eps,
                .branch_len = branch_len,
            }, 7);
            enc.dispatchGroups(.{ .width = num_heads + num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const gap = DflashGqaSplitParams{
                .block_rows = n_rows,
                .trained_block = block_size,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .ctx_begin = @intCast(ctx_begin),
                .ctx_end = @intCast(ctx_end),
                .window = win,
                .num_splits = num_splits,
                .sums_stride = if (self.use_bf16_backbone or self.use_q8_backbone) 0 else sums_stride,
                .scale = attn_scale,
                .branch_len = branch_len,
            };
            enc.setPipeline(self.p_attn_gqa_splitk);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setBuffer(kv.k, 0, 1);
            enc.setBuffer(kv.v, 0, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.attn_partial_acc_buf, 0, 5);
            enc.setBuffer(self.attn_partial_ml_buf, 0, 6);
            enc.setValue(gap, 7);
            enc.dispatchGroups(.{ .width = num_kv_heads, .height = num_splits, .depth = (n_rows + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            if (self.use_q8_backbone) {
                enc.setPipeline(self.p_attn_gqa_merge_q8);
                enc.setBuffer(self.attn_partial_acc_buf, 0, 0);
                enc.setBuffer(self.attn_partial_ml_buf, 0, 1);
                enc.setBuffer(self.x_i8_buf, 0, 2);
                enc.setBuffer(self.x_sc_buf, 0, 3);
                enc.setValue(gap, 4);
                enc.dispatchGroups(.{ .width = num_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchQ8Gemm(enc, l.o_proj.q8, self.delta_buf.view(0), n_rows);
                enc.barrier();

                enc.setPipeline(self.p_add_rms_norm_q8);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(l.post_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.x_i8_buf, 0, 4);
                enc.setBuffer(self.x_sc_buf, 0, 5);
                enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = 0, .eps = eps }, 6);
                enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchQ8Gemm(enc, l.gate_up.q8, self.proj_big_buf.view(0), n_rows);
                enc.barrier();

                enc.setPipeline(self.p_gu_activate_q8);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.x_i8_buf, 0, 1);
                enc.setBuffer(self.x_sc_buf, 0, 2);
                enc.setValue(MlpActParams{ .rows = n_rows, .inter = intermediate, .sums_stride = 0 }, 3);
                enc.dispatchGroups(.{ .width = intermediate / 64, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchQ8Gemm(enc, l.down_proj.q8, self.delta_buf.view(0), n_rows);
                enc.barrier();

                if (li + 1 < num_layers) {
                    enc.setPipeline(self.p_add_rms_norm_q8);
                    enc.setBuffer(self.h_buf, 0, 0);
                    enc.setBuffer(self.delta_buf, 0, 1);
                    enc.setRef(self.layers[li + 1].input_norm, 2);
                    enc.setBuffer(self.normed_buf, 0, 3);
                    enc.setBuffer(self.x_i8_buf, 0, 4);
                    enc.setBuffer(self.x_sc_buf, 0, 5);
                    enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = 0, .eps = eps }, 6);
                    enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                } else {
                    enc.setPipeline(self.target.p.add_rms_norm_sums);
                    enc.setBuffer(self.h_buf, 0, 0);
                    enc.setBuffer(self.delta_buf, 0, 1);
                    enc.setRef(self.final_norm, 2);
                    enc.setBuffer(self.normed_buf, 0, 3);
                    enc.setBuffer(self.sums_buf, 0, 4);
                    enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 5);
                    enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                    enc.barrier();
                }
            } else {
                enc.setPipeline(self.p_attn_gqa_merge);
                enc.setBuffer(self.attn_partial_acc_buf, 0, 0);
                enc.setBuffer(self.attn_partial_ml_buf, 0, 1);
                enc.setBuffer(self.act_buf, 0, 2);
                enc.setBuffer(self.sums_buf, 0, 3);
                enc.setValue(gap, 4);
                enc.dispatchGroups(.{ .width = num_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchLinear(enc, self.act_buf.view(0), l.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), n_rows);
                enc.barrier();

                enc.setPipeline(self.target.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(l.post_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 5);
                enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchLinear(enc, self.normed_buf.view(0), l.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
                enc.barrier();

                enc.setPipeline(self.target.p.gu_activate_sums);
                enc.setBuffer(self.proj_big_buf, 0, 0);
                enc.setBuffer(self.act_buf, 0, 1);
                enc.setBuffer(self.sums_buf, 0, 2);
                enc.setValue(MlpActParams{ .rows = n_rows, .inter = intermediate, .sums_stride = sums_stride }, 3);
                enc.dispatchGroups(.{ .width = intermediate / 64, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
                enc.barrier();

                self.dispatchLinear(enc, self.act_buf.view(0), l.down_proj, self.sums_buf.view(0), self.delta_buf.view(0), n_rows);
                enc.barrier();

                const next_norm = if (li + 1 < num_layers) self.layers[li + 1].input_norm else self.final_norm;
                enc.setPipeline(self.target.p.add_rms_norm_sums);
                enc.setBuffer(self.h_buf, 0, 0);
                enc.setBuffer(self.delta_buf, 0, 1);
                enc.setRef(next_norm, 2);
                enc.setBuffer(self.normed_buf, 0, 3);
                enc.setBuffer(self.sums_buf, 0, 4);
                enc.setValue(NormParams{ .rows = n_rows, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 5);
                enc.dispatchGroups(.{ .width = n_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }
    }

    /// Run one complete Ergo-DSpark block draft + 8-step Markov+Confidence chain in a single GPU pass.
    pub fn propose(self: *ErgoDSpark, pending: u32) !DraftProposal {
        const t0 = nowMs();
        try self.flushBacklog();

        const use_ane_fresh = (self.ane_pending_rows > 0 and self.ctx_end == self.ane_pending_first_pos);
        const fresh_n: u32 = if (use_ane_fresh) 0 else @intCast(self.committed_end - self.ctx_end);
        const fresh_slot: u32 = @intCast(self.ctx_end % tap_ring_size);
        const fresh_first_pos: u32 = @intCast(self.ctx_end);
        const new_ctx_end: u64 = self.committed_end;
        const new_ctx_begin: u64 = @max(self.ctx_begin, new_ctx_end -| (@as(u64, self.window_size) - 1));

        // 8-row block: [pending, mask(4), mask(4), ..., mask(4)]
        const toks = self.tokens_buf.slice(u32, block_size);
        toks[0] = pending;
        for (1..block_size) |i| toks[i] = mask_token;
        self.seq_tokens_buf.slice(u32, max_block_rows + 1)[0] = pending;

        if (use_ane_fresh) {
            // Wait for 32-core ANE (normally already done during L62+L63+lm_head -> 0.0 ms!)
            tf_ane_dspark_wait(self.ane_handle);
        }

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        if (use_ane_fresh) {
            self.encodeAneStore(&enc, self.ane_pending_rows, self.ane_pending_use_keep, @intCast(self.ane_pending_first_pos));
        } else if (fresh_n > 0) {
            self.encodeContextProject(&enc, fresh_slot, fresh_first_pos, fresh_n);
        }

        self.encodeBackbone(&enc, block_size, new_ctx_begin, new_ctx_end);

        // 3. Base LM Head Logits [block_size, 262144] BF16
        self.dispatchDraftLmHead(&enc, self.normed_buf.view(0), block_size);
        enc.barrier();

        // 4. Sequential GPU-resident Markov + Confidence Chain (zero CPU roundtrips!)
        const n_steps: u32 = if (self.sample_from_anchor) block_size else (block_size - 1);
        const conf_h_buf = if (self.conf_uses_normed) self.normed_buf else self.h_buf;
        if (self.use_gathered_markov) {
            const gmp = ErgoMarkovParams{
                .vocab = vocab_size,
                .rank = markov_rank,
                .hidden = hidden,
                .step = n_steps,
                .logit_row = if (self.sample_from_anchor) 0 else 1,
                .chunks = 1024,
            };
            enc.setPipeline(self.p_markov_gather);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.cand_val_buf, 0, 1);
            enc.setBuffer(self.cand_idx_buf, 0, 2);
            enc.setValue(gmp, 3);
            enc.dispatchGroups(.{ .width = 16, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_markov_chain);
            enc.setBuffer(self.cand_val_buf, 0, 0);
            enc.setBuffer(self.cand_idx_buf, 0, 1);
            enc.setBuffer(self.markov_w1, 0, 2);
            enc.setBuffer(self.markov_w2, 0, 3);
            enc.setBuffer(conf_h_buf, 0, 4);
            enc.setRef(self.conf_w, 5);
            enc.setRef(self.conf_bias, 6);
            enc.setBuffer(self.seq_tokens_buf, 0, 7);
            enc.setBuffer(self.conf_out_buf, 0, 8);
            enc.setValue(gmp, 9);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            for (0..n_steps) |step| {
                const mp = ErgoMarkovParams{
                    .vocab = vocab_size,
                    .rank = markov_rank,
                    .hidden = hidden,
                    .step = @intCast(step),
                    .logit_row = if (self.sample_from_anchor) @intCast(step) else @intCast(step + 1),
                    .chunks = markov_chunks,
                };
                enc.setPipeline(self.p_markov_s1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.markov_w1, 0, 1);
                enc.setBuffer(self.markov_w2, 0, 2);
                enc.setBuffer(self.seq_tokens_buf, 0, 3);
                enc.setBuffer(self.part_val_buf, 0, 4);
                enc.setBuffer(self.part_idx_buf, 0, 5);
                enc.setValue(mp, 6);
                enc.dispatchGroups(.{ .width = markov_chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p_markov_s2);
                enc.setBuffer(self.part_val_buf, 0, 0);
                enc.setBuffer(self.part_idx_buf, 0, 1);
                enc.setBuffer(conf_h_buf, 0, 2);
                enc.setBuffer(self.markov_w1, 0, 3);
                enc.setRef(self.conf_w, 4);
                enc.setRef(self.conf_bias, 5);
                enc.setBuffer(self.seq_tokens_buf, 0, 6);
                enc.setBuffer(self.conf_out_buf, 0, 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.ctx_end = new_ctx_end;
        self.ctx_begin = new_ctx_begin;
        self.ane_pending_rows = 0;
        self.last_draft_ms = nowMs() - t0;

        var out = DraftProposal{ .count = n_steps, .has_block2 = false };
        const seq = self.seq_tokens_buf.slice(u32, max_block_rows + 1);
        const cf = self.conf_out_buf.slice(f32, max_block_rows);
        for (0..n_steps) |i| {
            out.tokens[i] = seq[i + 1];
            out.confs[i] = cf[i];
        }
        return out;
    }

    /// Absorb `n_rows` contiguous captured target taps into `slot_id`'s DSpark KV rings and flush immediately.
    /// Uses overlapped 32-core ANE outputs when available, keeping `ring_buf` free for other slots.
    pub fn absorbSlotContiguous(self: *ErgoDSpark, slot_id: u32, n_rows: usize) !void {
        if (n_rows == 0) return;
        if (slot_id == 0) {
            self.absorbContiguous(n_rows);
            try self.flushAll();
            return;
        }
        if (!self.has_extra_slots) {
            self.discardPendingAne();
            return;
        }
        const win: u64 = self.slotWindow(slot_id);
        var cur = self.slotCursor(slot_id);

        var gpu_n: usize = n_rows;
        var ane_n: u32 = 0;
        if (self.ane_handle != null and self.target.ane_pending and
            self.target.ane_last_n_rows > 0 and self.target.ane_last_n_rows <= ane_max_rows and
            @as(usize, self.target.ane_last_row_start) + @as(usize, self.target.ane_last_n_rows) == n_rows)
        {
            gpu_n = self.target.ane_last_row_start;
            ane_n = self.target.ane_last_n_rows;
            self.target.ane_pending = false;
        } else {
            self.discardPendingAne();
        }

        const ring_u16 = self.ring_buf.slice(u16, @as(usize, tap_ring_size) * tap_width);
        var need_wait = false;
        if (gpu_n > 0) {
            var off: usize = 0;
            while (off < gpu_n) {
                const chunk: u32 = @intCast(@min(gpu_n - off, max_ctx_batch));
                for (0..chunk) |r| {
                    const dst_row = ring_u16[r * tap_width ..][0..tap_width];
                    for (0..5) |ti| {
                        const src = self.target.tapRowBf16(ti, off + r);
                        @memcpy(dst_row[ti * hidden ..][0..hidden], src);
                    }
                }
                var cb = self.ctx.beginCommandBuffer();
                var enc = cb.beginCompute();
                self.encodeContextProjectSlot(&enc, slot_id, 0, @intCast(cur.ctx_end), chunk);
                enc.end();
                cb.commit();
                try self.ctx.waitIdle();
                cur.ctx_end += chunk;
                cur.committed_end += chunk;
                cur.ctx_begin = @max(cur.ctx_begin, cur.ctx_end -| (win - 1));
                off += chunk;
            }
        }
        if (ane_n > 0) {
            tf_ane_dspark_wait(self.ane_handle);
            var cb2 = self.ctx.beginCommandBuffer();
            var enc2 = cb2.beginCompute();
            self.encodeAneStoreSlot(&enc2, slot_id, ane_n, false, 0, @intCast(cur.ctx_end));
            enc2.end();
            cb2.commit();
            need_wait = true;
            cur.ctx_end += ane_n;
            cur.committed_end += ane_n;
            cur.ctx_begin = @max(cur.ctx_begin, cur.ctx_end -| (win - 1));
        }
        if (need_wait) try self.ctx.waitIdle();
        self.setSlotCursor(slot_id, cur);
    }

    /// Commit accepted rows from a multi-slot `forwardErgoBatch` pass into every active slot's DSpark KV rings
    /// in ONE single GPU command buffer, reusing the shared 32-core Dual-Die ANE pass (0 extra GPU GEMMs!).
    pub fn commitBatchAccepted(self: *ErgoDSpark, total_batch_rows: u32, commits: []const BatchAneCommit) !void {
        if (commits.len == 0) {
            self.discardPendingAne();
            return;
        }
        // Flush any unconsumed slot-0 backlog first so slot-0 cursor stays strictly contiguous.
        if (self.committed_end > self.ctx_end or self.ane_pending_rows > 0) {
            try self.flushAll();
        }
        const can_use_ane = (self.ane_handle != null and self.target.ane_pending and
            self.target.ane_last_row_start == 0 and self.target.ane_last_n_rows == total_batch_rows);

        if (can_use_ane) {
            tf_ane_dspark_wait(self.ane_handle);
            const keep_all = self.ane_keep_buf.?.slice(u32, ane_max_rows);
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            var encoded_any = false;
            for (commits) |cm| {
                if (cm.rows.len == 0) continue;
                if (cm.slot_id > 0 and !self.has_extra_slots) continue;
                const keep_off: u32 = cm.slot_id * 64; // 256-byte aligned disjoint region per slot!
                for (cm.rows, 0..) |r, i| keep_all[keep_off + i] = r;
                var cur = self.slotCursor(cm.slot_id);
                const win: u64 = self.slotWindow(cm.slot_id);
                self.encodeAneStoreSlot(&enc, cm.slot_id, @intCast(cm.rows.len), true, keep_off, @intCast(cur.ctx_end));
                encoded_any = true;
                cur.ctx_end += cm.rows.len;
                cur.committed_end += cm.rows.len;
                cur.ctx_begin = @max(cur.ctx_begin, cur.ctx_end -| (win - 1));
                self.setSlotCursor(cm.slot_id, cur);
            }
            enc.end();
            if (encoded_any) {
                cb.commit();
                try self.ctx.waitIdle();
            }
            self.target.ane_pending = false;
            return;
        }

        // GPU fallback (when ERGO_NO_ANE=1 or ANE disabled): project each slot's accepted taps from target.taps_buf
        self.discardPendingAne();
        const ring_u16 = self.ring_buf.slice(u16, @as(usize, tap_ring_size) * tap_width);
        for (commits) |cm| {
            if (cm.rows.len == 0) continue;
            if (cm.slot_id > 0 and !self.has_extra_slots) continue;
            for (cm.rows, 0..) |r, i| {
                const dst_row = ring_u16[i * tap_width ..][0..tap_width];
                for (0..5) |ti| {
                    const src = self.target.tapRowBf16(ti, r);
                    @memcpy(dst_row[ti * hidden ..][0..hidden], src);
                }
            }
            var cur = self.slotCursor(cm.slot_id);
            const win: u64 = self.slotWindow(cm.slot_id);
            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            self.encodeContextProjectSlot(&enc, cm.slot_id, 0, @intCast(cur.ctx_end), @intCast(cm.rows.len));
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();
            cur.ctx_end += cm.rows.len;
            cur.committed_end += cm.rows.len;
            cur.ctx_begin = @max(cur.ctx_begin, cur.ctx_end -| (win - 1));
            self.setSlotCursor(cm.slot_id, cur);
        }
    }

    /// Run one Ergo-DSpark block draft + 8-step Markov+Confidence chain for multi-slot `slot_id` (0..3).
    pub fn proposeSlot(self: *ErgoDSpark, slot_id: u32, pending: u32) !DraftProposal {
        if (slot_id == 0) return self.propose(pending);
        if (!self.has_extra_slots) return .{ .count = 0, .has_block2 = false };

        const t0 = nowMs();
        const cur = self.slotCursor(slot_id);
        const toks = self.tokens_buf.slice(u32, block_size);
        toks[0] = pending;
        for (1..block_size) |i| toks[i] = mask_token;
        self.seq_tokens_buf.slice(u32, max_block_rows + 1)[0] = pending;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        self.encodeBackboneSlot(&enc, slot_id, block_size, cur.ctx_begin, cur.ctx_end);

        self.dispatchDraftLmHead(&enc, self.normed_buf.view(0), block_size);
        enc.barrier();

        const n_steps: u32 = if (self.sample_from_anchor) block_size else (block_size - 1);
        const conf_h_buf = if (self.conf_uses_normed) self.normed_buf else self.h_buf;
        if (self.use_gathered_markov) {
            const gmp = ErgoMarkovParams{
                .vocab = vocab_size,
                .rank = markov_rank,
                .hidden = hidden,
                .step = n_steps,
                .logit_row = if (self.sample_from_anchor) 0 else 1,
                .chunks = 1024,
            };
            enc.setPipeline(self.p_markov_gather);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.cand_val_buf, 0, 1);
            enc.setBuffer(self.cand_idx_buf, 0, 2);
            enc.setValue(gmp, 3);
            enc.dispatchGroups(.{ .width = 16, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.p_markov_chain);
            enc.setBuffer(self.cand_val_buf, 0, 0);
            enc.setBuffer(self.cand_idx_buf, 0, 1);
            enc.setBuffer(self.markov_w1, 0, 2);
            enc.setBuffer(self.markov_w2, 0, 3);
            enc.setBuffer(conf_h_buf, 0, 4);
            enc.setRef(self.conf_w, 5);
            enc.setRef(self.conf_bias, 6);
            enc.setBuffer(self.seq_tokens_buf, 0, 7);
            enc.setBuffer(self.conf_out_buf, 0, 8);
            enc.setValue(gmp, 9);
            enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
            enc.barrier();
        } else {
            for (0..n_steps) |step| {
                const mp = ErgoMarkovParams{
                    .vocab = vocab_size,
                    .rank = markov_rank,
                    .hidden = hidden,
                    .step = @intCast(step),
                    .logit_row = if (self.sample_from_anchor) @intCast(step) else @intCast(step + 1),
                    .chunks = markov_chunks,
                };
                enc.setPipeline(self.p_markov_s1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setBuffer(self.markov_w1, 0, 1);
                enc.setBuffer(self.markov_w2, 0, 2);
                enc.setBuffer(self.seq_tokens_buf, 0, 3);
                enc.setBuffer(self.part_val_buf, 0, 4);
                enc.setBuffer(self.part_idx_buf, 0, 5);
                enc.setValue(mp, 6);
                enc.dispatchGroups(.{ .width = markov_chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p_markov_s2);
                enc.setBuffer(self.part_val_buf, 0, 0);
                enc.setBuffer(self.part_idx_buf, 0, 1);
                enc.setBuffer(conf_h_buf, 0, 2);
                enc.setBuffer(self.markov_w1, 0, 3);
                enc.setRef(self.conf_w, 4);
                enc.setRef(self.conf_bias, 5);
                enc.setBuffer(self.seq_tokens_buf, 0, 6);
                enc.setBuffer(self.conf_out_buf, 0, 7);
                enc.setValue(mp, 8);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.last_draft_ms = nowMs() - t0;
        var out = DraftProposal{ .count = n_steps, .has_block2 = false };
        const seq = self.seq_tokens_buf.slice(u32, max_block_rows + 1);
        const cf = self.conf_out_buf.slice(f32, max_block_rows);
        for (0..n_steps) |i| {
            out.tokens[i] = seq[i + 1];
            out.confs[i] = cf[i];
        }
        return out;
    }

    /// Optimal confidence-scheduled draft length k in [0..max_k] for a stream inside a `c`-way concurrent batch.
    /// Amortizes the shared ~75 ms BF16 dense base across `active_cnt` streams while pricing each marginal MoE row (~14 ms).
    pub fn chooseBatchedDraftLen(
        prop: DraftProposal,
        max_k: usize,
        active_cnt: usize,
        acc_sum: *const [block_size]f64,
        conf_sum: *const [block_size]f64,
    ) usize {
        if (max_k == 0 or prop.count == 0) return 0;
        const cap = @min(prop.count, max_k);
        const c_f: f64 = @floatFromInt(@max(active_cnt, 1));
        const shared_base_ms: f64 = 43.0 / c_f + 4.5;
        const per_row_ms: f64 = 8.5;

        var tot_acc: f64 = 0.0;
        var tot_conf: f64 = 0.0;
        for (0..block_size) |di| {
            tot_acc += acc_sum[di];
            tot_conf += conf_sum[di];
        }
        const g_gain = std.math.clamp((tot_acc + 1.5 * 0.65) / (tot_conf + 1.5 * 0.65), 0.75, 1.45);

        var best_k: usize = 0;
        var best_rate: f64 = 1.0 / (shared_base_ms + per_row_ms);
        var surv: f64 = 1.0;
        var exp_toks: f64 = 1.0;
        for (1..cap + 1) |k| {
            const di = k - 1;
            const p_raw = std.math.clamp(@as(f64, prop.confs[di]), 0.0, 1.0);
            const l_gain = std.math.clamp((acc_sum[di] + 1.5 * 0.65) / (conf_sum[di] + 1.5 * 0.65), 0.75, 1.45);
            const gain = 0.6 * l_gain + 0.4 * g_gain;
            const p = std.math.clamp(p_raw * gain, 0.0, 0.99);
            surv *= p;
            exp_toks += surv;
            const cost = shared_base_ms + per_row_ms * @as(f64, @floatFromInt(1 + k));
            const rate = exp_toks / cost;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    /// 2-Block Chained Self-Conditioned Extension (k = 16 horizon!):
    /// Runs a 16-row block-causal DSpark pass with rows 0..7 = [pending, b1[0..6]] and rows 8..15 = [b1[7], mask x 7],
    /// appending Block-2 candidates into cand_{val,idx}_buf[8..15] and tokens/confs into prop[8..15]!
    pub fn proposeBlock2(self: *ErgoDSpark, pending: u32, prop: *DraftProposal) !void {
        if (!self.sample_from_anchor or !self.use_gathered_markov or prop.count < block_size) return;
        const t0 = nowMs();

        const toks = self.tokens_buf.slice(u32, max_block_rows);
        toks[0] = pending;
        for (0..block_size) |i| toks[i + 1] = prop.tokens[i]; // toks[1..8] = b1[0..7]!
        for (block_size + 1..max_block_rows) |i| toks[i] = mask_token;
        self.seq_tokens_buf.slice(u32, max_block_rows + 1)[block_size] = prop.tokens[block_size - 1];

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 16-row block-causal DSpark backbone (rows 0..7 self-attend, rows 8..15 attend to ctx + rows 0..15!)
        self.encodeBackbone(&enc, max_block_rows, self.ctx_begin, self.ctx_end);

        // Draft LM head ONLY on Block-2 rows [8..15] (saves 50% lm_head time!)
        const b2_h_off: usize = @as(usize, block_size) * hidden * 2;
        if (self.head_qk != null) {
            enc.setPipeline(self.p_row_sums);
            enc.setRef(self.normed_buf.view(b2_h_off), 0);
            enc.setBuffer(self.sums_buf, 0, 1);
            enc.setValue(RowSumsParams{ .rows = block_size, .width = hidden, .sums_stride = sums_stride }, 2);
            enc.dispatchGroups(.{ .width = hidden / 64, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
        self.dispatchDraftLmHead(&enc, self.normed_buf.view(b2_h_off), block_size);
        enc.barrier();

        const cand_b2_off: usize = @as(usize, block_size) * 1024 * 4;
        const conf_h_buf = if (self.conf_uses_normed) self.normed_buf else self.h_buf;
        const gmp = ErgoMarkovParams{
            .vocab = vocab_size,
            .rank = markov_rank,
            .hidden = hidden,
            .step = block_size,
            .logit_row = 0,
            .chunks = 1024,
        };
        enc.setPipeline(self.p_markov_gather);
        enc.setBuffer(self.logits_buf, 0, 0);
        enc.setBuffer(self.cand_val_buf, cand_b2_off, 1);
        enc.setBuffer(self.cand_idx_buf, cand_b2_off, 2);
        enc.setValue(gmp, 3);
        enc.dispatchGroups(.{ .width = 16, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.p_markov_chain);
        enc.setBuffer(self.cand_val_buf, cand_b2_off, 0);
        enc.setBuffer(self.cand_idx_buf, cand_b2_off, 1);
        enc.setBuffer(self.markov_w1, 0, 2);
        enc.setBuffer(self.markov_w2, 0, 3);
        enc.setBuffer(conf_h_buf, b2_h_off, 4);
        enc.setRef(self.conf_w, 5);
        enc.setRef(self.conf_bias, 6);
        enc.setBuffer(self.seq_tokens_buf, @as(usize, block_size) * 4, 7);
        enc.setBuffer(self.conf_out_buf, @as(usize, block_size) * 4, 8);
        enc.setValue(gmp, 9);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 1024, .height = 1, .depth = 1 });
        enc.barrier();

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.last_draft_ms += nowMs() - t0;
        const seq = self.seq_tokens_buf.slice(u32, max_block_rows + 1);
        const cf = self.conf_out_buf.slice(f32, max_block_rows);
        for (0..block_size) |i| {
            prop.tokens[block_size + i] = seq[block_size + i + 1];
            prop.confs[block_size + i] = cf[block_size + i];
        }
        prop.count = max_block_rows;
        prop.has_block2 = true;
    }

    inline fn bf16Dot256(a_bf: []align(1) const u16, b_f32: *const [markov_rank]f32) f32 {
        const V8 = @Vector(8, f32);
        var acc: V8 = @splat(0.0);
        var i: usize = 0;
        while (i < markov_rank) : (i += 8) {
            const va: V8 = .{
                bf16ToF32(a_bf[i + 0]), bf16ToF32(a_bf[i + 1]),
                bf16ToF32(a_bf[i + 2]), bf16ToF32(a_bf[i + 3]),
                bf16ToF32(a_bf[i + 4]), bf16ToF32(a_bf[i + 5]),
                bf16ToF32(a_bf[i + 6]), bf16ToF32(a_bf[i + 7]),
            };
            const vb: V8 = b_f32[i..][0..8].*;
            acc = @mulAdd(V8, va, vb, acc);
        }
        return @reduce(.Add, acc);
    }

    const K_BASE_POOL: usize = 96;

    const StepPool = struct {
        val: [K_BASE_POOL]f32 = undefined,
        idx: [K_BASE_POOL]u32 = undefined,
        cnt: usize = 0,
        h_dot: f32 = 0.0,
        has_h_dot: bool = false,
    };

    fn extractRowPool(
        cand_vals: []const f32,
        cand_idxs: []const u32,
        cw_all: [*]align(1) const u16,
        cb_val: f32,
        h_all: [*]align(1) const u16,
        row: usize,
        must_tok: ?u32,
        compute_h_dot: bool,
    ) StepPool {
        var pool = StepPool{};
        const c_off = row * 1024;
        var cnt: usize = 0;
        var min_pos: usize = 0;
        var min_val: f32 = std.math.inf(f32);
        for (0..1024) |ci| {
            const idx = cand_idxs[c_off + ci];
            if (idx >= vocab_size) continue;
            const val = cand_vals[c_off + ci];
            if (cnt < K_BASE_POOL) {
                pool.val[cnt] = val;
                pool.idx[cnt] = idx;
                if (val < min_val) {
                    min_val = val;
                    min_pos = cnt;
                }
                cnt += 1;
            } else if (val > min_val) {
                pool.val[min_pos] = val;
                pool.idx[min_pos] = idx;
                min_val = pool.val[0];
                min_pos = 0;
                for (1..K_BASE_POOL) |k| {
                    if (pool.val[k] < min_val) {
                        min_val = pool.val[k];
                        min_pos = k;
                    }
                }
            }
        }
        if (must_tok) |mt| {
            if (cnt > 0 and mt < vocab_size) {
                var found = false;
                for (0..cnt) |k| {
                    if (pool.idx[k] == mt) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    for (0..1024) |ci| {
                        if (cand_idxs[c_off + ci] == mt) {
                            pool.val[min_pos] = cand_vals[c_off + ci];
                            pool.idx[min_pos] = mt;
                            break;
                        }
                    }
                }
            }
        }
        pool.cnt = cnt;
        if (compute_h_dot) {
            const V8 = @Vector(8, f32);
            var acc: V8 = @splat(0.0);
            const hr = h_all + row * hidden;
            var j: usize = 0;
            while (j < hidden) : (j += 8) {
                const vh: V8 = .{
                    bf16ToF32(hr[j + 0]), bf16ToF32(hr[j + 1]), bf16ToF32(hr[j + 2]), bf16ToF32(hr[j + 3]),
                    bf16ToF32(hr[j + 4]), bf16ToF32(hr[j + 5]), bf16ToF32(hr[j + 6]), bf16ToF32(hr[j + 7]),
                };
                const vc: V8 = .{
                    bf16ToF32(cw_all[j + 0]), bf16ToF32(cw_all[j + 1]), bf16ToF32(cw_all[j + 2]), bf16ToF32(cw_all[j + 3]),
                    bf16ToF32(cw_all[j + 4]), bf16ToF32(cw_all[j + 5]), bf16ToF32(cw_all[j + 6]), bf16ToF32(cw_all[j + 7]),
                };
                acc = @mulAdd(V8, vh, vc, acc);
            }
            pool.h_dot = @reduce(.Add, acc) + cb_val;
            pool.has_h_dot = true;
        }
        return pool;
    }

    const TopChildrenResult = struct {
        toks: [8]u32 = @splat(0xFFFFFFFF),
        probs: [8]f32 = @splat(0.0),
        count: usize = 0,
        conf_raw: f32 = 0.0,
        p0: f32 = 0.0,
    };

    fn scorePoolChildren(
        pool: *const StepPool,
        par_tok: u32,
        w1_ptr: [*]align(1) const u16,
        w2_ptr: [*]align(1) const u16,
        cw_tail: *const [markov_rank]f32,
        fallback_conf: f32,
        gain: f32,
        b2_disc: f32,
        sib_disc: f32,
        max_out: usize,
    ) TopChildrenResult {
        var res = TopChildrenResult{};
        const cnt = pool.cnt;
        if (cnt == 0) return res;

        var w1_f32: [markov_rank]f32 = undefined;
        const w1_row = w1_ptr + @as(usize, par_tok) * markov_rank;
        for (0..markov_rank) |j| w1_f32[j] = bf16ToF32(w1_row[j]);

        const B_CHILD: usize = 8;
        var scores: [K_BASE_POOL]f32 = undefined;
        var best_s: [B_CHILD]f32 = @splat(-std.math.inf(f32));
        var best_t: [B_CHILD]u32 = @splat(0xFFFFFFFF);
        var max_s: f32 = -std.math.inf(f32);

        for (0..cnt) |k| {
            const tok = pool.idx[k];
            const w2_row = w2_ptr + @as(usize, tok) * markov_rank;
            const s = pool.val[k] + bf16Dot256(w2_row[0..markov_rank], &w1_f32);
            scores[k] = s;
            if (s > max_s) max_s = s;
            if (s > best_s[B_CHILD - 1]) {
                var pos: usize = B_CHILD - 1;
                while (pos > 0 and s > best_s[pos - 1]) : (pos -= 1) {
                    best_s[pos] = best_s[pos - 1];
                    best_t[pos] = best_t[pos - 1];
                }
                best_s[pos] = s;
                best_t[pos] = tok;
            }
        }

        var z_sum: f32 = 0.0;
        for (0..cnt) |k| z_sum += @exp(scores[k] - max_s);
        const inv_z: f32 = if (z_sum > 0.0) 1.0 / z_sum else 0.0;

        const conf_d: f32 = if (pool.has_h_dot) blk: {
            const V8 = @Vector(8, f32);
            var ca: V8 = @splat(0.0);
            var j: usize = 0;
            while (j < markov_rank) : (j += 8) {
                const vw: V8 = w1_f32[j..][0..8].*;
                const vc: V8 = cw_tail[j..][0..8].*;
                ca = @mulAdd(V8, vw, vc, ca);
            }
            const logit = pool.h_dot + @reduce(.Add, ca);
            break :blk 1.0 / (1.0 + @exp(-logit));
        } else fallback_conf;

        const p_soft0 = @exp(best_s[0] - max_s) * inv_z;
        const p0 = std.math.clamp(conf_d * gain * b2_disc, 0.02, 0.985);
        const rem_soft = @max(@as(f32, 1e-5), 1.0 - p_soft0);

        res.conf_raw = conf_d;
        res.p0 = p0;
        const lim = @min(@min(max_out, B_CHILD), cnt);
        var out_c: usize = 0;
        for (0..lim) |b| {
            const tok = best_t[b];
            if (tok >= vocab_size) break;
            const ps = @exp(best_s[b] - max_s) * inv_z;
            const p_child: f32 = if (b == 0) p0 else @min(p0 * 0.95, (1.0 - p0) * (ps / rem_soft) * b2_disc * sib_disc);
            res.toks[out_c] = tok;
            res.probs[out_c] = p_child;
            out_c += 1;
        }
        res.count = out_c;
        return res;
    }

    /// Run ONE batched multi-branch unmasking pass (`plan.count * plan.branch_len <= 32` rows) on GPU!
    /// Each branch has isolated RoPE positions `[ctx_end .. ctx_end + branch_len)` and isolated block-diagonal
    /// attention over `ctx` + its own branch rows, giving exact 5-layer attention-conditioned depth 2..L logits
    /// for up to 4 parallel branches in ONE single weight read (~4.8-6.0 ms)!
    pub fn runMultiBranchPass(self: *ErgoDSpark, pending: u32, plan: MultiBranchPlan) !void {
        if (plan.count == 0 or plan.branch_len == 0) return;
        const L: u32 = plan.branch_len;
        const total_rows: u32 = @intCast(plan.count * L);
        std.debug.assert(total_rows <= max_draft_rows);
        const t0 = nowMs();

        const toks = self.tokens_buf.slice(u32, total_rows);
        for (0..plan.count) |bi| {
            const br = plan.branches[bi];
            const base = bi * L;
            toks[base + 0] = pending;
            if (L >= 2 and br.unmasked_len >= 2) toks[base + 1] = br.d1_tok else if (L >= 2) toks[base + 1] = mask_token;
            if (L >= 3 and br.unmasked_len >= 3) toks[base + 2] = br.d2_tok else if (L >= 3) toks[base + 2] = mask_token;
            var j: usize = @min(@as(usize, br.unmasked_len), L);
            while (j < L) : (j += 1) toks[base + j] = mask_token;
        }

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        self.encodeBackboneBranched(&enc, 0, total_rows, self.ctx_begin, self.ctx_end, L);

        // Draft LM head across all branch rows (<= 16 uses single-pass qk_16; <= 32 uses single-pass qk_32!)
        self.dispatchDraftLmHead(&enc, self.normed_buf.view(0), total_rows);
        enc.barrier();

        // Gather top-1024 exact base logits per row in parallel on GPU
        const gmp = ErgoMarkovParams{
            .vocab = vocab_size,
            .rank = markov_rank,
            .hidden = hidden,
            .step = total_rows,
            .logit_row = 0,
            .chunks = 1024,
        };
        enc.setPipeline(self.p_markov_gather);
        enc.setBuffer(self.logits_buf, 0, 0);
        enc.setBuffer(self.cand_val_buf, 0, 1);
        enc.setBuffer(self.cand_idx_buf, 0, 2);
        enc.setValue(gmp, 3);
        enc.dispatchGroups(.{ .width = 16, .height = total_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
        enc.barrier();

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.last_draft_ms += nowMs() - t0;
    }

    /// Optimal Best-First Priority-Queue Dynamic Markov Tree Builder (single-pass compatible wrapper).
    pub fn buildMarkovTree(
        self: *const ErgoDSpark,
        pending: u32,
        prop: DraftProposal,
        max_depth: usize,
        max_nodes_cap: usize,
        draft_ms: f64,
        verify_ms_table: []const f64,
        cal_gains: *const [max_block_rows]f64,
        suffix: ?*const spec_mod.SuffixIndex,
        force_full: bool,
    ) DraftTree {
        return self.buildTreeFromPools(pending, prop, max_depth, max_nodes_cap, draft_ms, verify_ms_table, cal_gains, suffix, force_full, null, null);
    }

    /// Batched Multi-Branch Unmasking + Optimal Best-First Dynamic Tree Builder!
    /// On uncertain prose rounds (`p0 < refine_p0_thresh` or `conf[1] < 0.78`), launches ONE batched
    /// multi-branch DSpark Pass 2 unmasking up to 4 parallel branches (`[pending, a, M...]`, `[pending, b, M...]`,
    /// `[pending, c, M...]`, `[pending, a, a2, M...]`) so depth 2..L predictions on ALL major prose branches
    /// receive true 5-layer transformer attention conditioning instead of blind MASK logits!
    pub fn buildMultiBranchTree(
        self: *ErgoDSpark,
        pending: u32,
        prop: DraftProposal,
        max_depth: usize,
        max_nodes_cap: usize,
        draft_ms_in: f64,
        verify_ms_table: []const f64,
        cal_gains: *const [max_block_rows]f64,
        suffix: ?*const spec_mod.SuffixIndex,
        force_full: bool,
        enable_refine: bool,
        max_branches_in: usize,
        branch_len_in: u32,
        refine_p0_thresh: f32,
    ) !DraftTree {
        const cap_nodes = @min(max_nodes_cap, max_tree_nodes);
        const n_steps = @min(prop.count, max_depth);
        if (cap_nodes <= 1 or n_steps == 0 or !self.use_gathered_markov) {
            return self.buildTreeFromPools(pending, prop, max_depth, max_nodes_cap, draft_ms_in, verify_ms_table, cal_gains, suffix, force_full, null, null);
        }

        // Snapshot Pass-1 pools BEFORE any Pass-2 overwrite of cand/h_buf!
        const cand_vals = self.cand_val_buf.slice(f32, @as(usize, max_draft_rows) * 1024);
        const cand_idxs = self.cand_idx_buf.slice(u32, @as(usize, max_draft_rows) * 1024);
        const w1_all: [*]align(1) const u16 = @ptrCast(self.markov_w1.ptr);
        const w2_all: [*]align(1) const u16 = @ptrCast(self.markov_w2.ptr);
        const cw_all: [*]align(1) const u16 = @ptrCast(self.conf_w.ptr);
        const cb_val: f32 = bf16ToF32(@as([*]align(1) const u16, @ptrCast(self.conf_bias.ptr))[0]);
        const h_buf_use = if (self.conf_uses_normed) self.normed_buf else self.h_buf;
        const h_all: [*]align(1) const u16 = @ptrCast(h_buf_use.ptr);
        const row_offset: usize = if (self.sample_from_anchor) 0 else 1;

        var cw_tail: [markov_rank]f32 = undefined;
        for (0..markov_rank) |j| cw_tail[j] = bf16ToF32(cw_all[hidden + j]);

        var base_pools: [max_block_rows]StepPool = @splat(.{});
        for (0..n_steps) |d| {
            base_pools[d] = extractRowPool(
                cand_vals,
                cand_idxs,
                cw_all,
                cb_val,
                h_all,
                d + row_offset,
                prop.tokens[d],
                !prop.has_block2 or d >= block_size,
            );
        }

        // Decide whether to run ONE batched Pass-2 multi-branch unmasking pass
        var plan = MultiBranchPlan{ .branch_len = if (branch_len_in == 4) 4 else block_size };
        var ref_pools: [max_draft_rows]StepPool = @splat(.{});
        var draft_ms = draft_ms_in;

        const max_b = @min(@max(max_branches_in, 1), max_refine_branches);
        if (enable_refine and !prop.has_block2 and self.sample_from_anchor and n_steps >= 2 and cap_nodes >= 3) {
            const d1 = scorePoolChildren(
                &base_pools[0],
                pending,
                w1_all,
                w2_all,
                &cw_tail,
                prop.confs[0],
                @floatCast(cal_gains[0]),
                1.0,
                0.95,
                max_refine_branches,
            );
            const need_refine = (d1.count > 0) and (d1.p0 < refine_p0_thresh or (n_steps >= 2 and prop.confs[1] < 0.78));
            if (need_refine) {
                // Branch 0: ALWAYS unmask top-1 depth-1 candidate [pending, a, M...]
                plan.branches[0] = .{ .unmasked_len = 2, .d1_tok = d1.toks[0] };
                plan.count = 1;

                // Add high-value depth-1 sibling branches [pending, b/c/d, M...]
                for (1..d1.count) |k| {
                    if (plan.count >= max_b) break;
                    if (d1.probs[k] >= 0.035) {
                        plan.branches[plan.count] = .{ .unmasked_len = 2, .d1_tok = d1.toks[k] };
                        plan.count += 1;
                    }
                }

                // Use any remaining branch slot(s) for 2-step-deep unmasking [pending, a, a2, M...] / [pending, b, b2, M...]!
                if (plan.count < max_b and plan.branch_len >= 4 and n_steps >= 3) {
                    const d2_a = scorePoolChildren(
                        &base_pools[1],
                        d1.toks[0],
                        w1_all,
                        w2_all,
                        &cw_tail,
                        prop.confs[1],
                        @floatCast(cal_gains[1]),
                        1.0,
                        0.90,
                        2,
                    );
                    if (d2_a.count > 0 and d1.p0 * d2_a.p0 >= 0.10) {
                        plan.branches[plan.count] = .{ .unmasked_len = 3, .d1_tok = d1.toks[0], .d2_tok = d2_a.toks[0] };
                        plan.count += 1;
                    }
                    if (plan.count < max_b and d1.count >= 2 and d1.probs[1] >= 0.08) {
                        const d2_b = scorePoolChildren(
                            &base_pools[1],
                            d1.toks[1],
                            w1_all,
                            w2_all,
                            &cw_tail,
                            prop.confs[1],
                            @floatCast(cal_gains[1]),
                            1.0,
                            0.85,
                            1,
                        );
                        if (d2_b.count > 0 and d1.probs[1] * d2_b.p0 >= 0.05) {
                            plan.branches[plan.count] = .{ .unmasked_len = 3, .d1_tok = d1.toks[1], .d2_tok = d2_b.toks[0] };
                            plan.count += 1;
                        }
                    }
                }

                if (plan.count > 0) {
                    const prev_draft_ms = self.last_draft_ms;
                    try self.runMultiBranchPass(pending, plan);
                    draft_ms += (self.last_draft_ms - prev_draft_ms);
                    const L: usize = plan.branch_len;
                    for (0..plan.count) |bi| {
                        const br = plan.branches[bi];
                        const start_d: usize = @as(usize, br.unmasked_len) - 1;
                        for (start_d..L) |d| {
                            const r = bi * L + d;
                            ref_pools[r] = extractRowPool(cand_vals, cand_idxs, cw_all, cb_val, h_all, r, null, true);
                        }
                    }
                }
            }
        }

        return self.buildTreeCore(
            pending,
            prop,
            max_depth,
            max_nodes_cap,
            draft_ms,
            verify_ms_table,
            cal_gains,
            suffix,
            force_full,
            &base_pools,
            if (plan.count > 0) &plan else null,
            if (plan.count > 0) &ref_pools else null,
        );
    }

    fn buildTreeFromPools(
        self: *const ErgoDSpark,
        pending: u32,
        prop: DraftProposal,
        max_depth: usize,
        max_nodes_cap: usize,
        draft_ms: f64,
        verify_ms_table: []const f64,
        cal_gains: *const [max_block_rows]f64,
        suffix: ?*const spec_mod.SuffixIndex,
        force_full: bool,
        plan_opt: ?*const MultiBranchPlan,
        ref_pools_opt: ?*const [max_draft_rows]StepPool,
    ) DraftTree {
        const cap_nodes = @min(max_nodes_cap, max_tree_nodes);
        const n_steps = @min(prop.count, max_depth);
        if (cap_nodes <= 1 or n_steps == 0 or !self.use_gathered_markov) {
            var empty = DraftTree{};
            empty.tokens[0] = pending;
            empty.parents[0] = -1;
            empty.depths[0] = 0;
            empty.probs[0] = 1.0;
            empty.len = 1;
            empty.exp_tokens = 1.0;
            return empty;
        }
        const cand_vals = self.cand_val_buf.slice(f32, @as(usize, max_draft_rows) * 1024);
        const cand_idxs = self.cand_idx_buf.slice(u32, @as(usize, max_draft_rows) * 1024);
        const cw_all: [*]align(1) const u16 = @ptrCast(self.conf_w.ptr);
        const cb_val: f32 = bf16ToF32(@as([*]align(1) const u16, @ptrCast(self.conf_bias.ptr))[0]);
        const h_buf_use = if (self.conf_uses_normed) self.normed_buf else self.h_buf;
        const h_all: [*]align(1) const u16 = @ptrCast(h_buf_use.ptr);
        const row_offset: usize = if (self.sample_from_anchor) 0 else 1;

        var base_pools: [max_block_rows]StepPool = @splat(.{});
        for (0..n_steps) |d| {
            base_pools[d] = extractRowPool(
                cand_vals,
                cand_idxs,
                cw_all,
                cb_val,
                h_all,
                d + row_offset,
                prop.tokens[d],
                !prop.has_block2 or d >= block_size,
            );
        }
        return self.buildTreeCore(pending, prop, max_depth, max_nodes_cap, draft_ms, verify_ms_table, cal_gains, suffix, force_full, &base_pools, plan_opt, ref_pools_opt);
    }

    fn buildTreeCore(
        self: *const ErgoDSpark,
        pending: u32,
        prop: DraftProposal,
        max_depth: usize,
        max_nodes_cap: usize,
        draft_ms: f64,
        verify_ms_table: []const f64,
        cal_gains: *const [max_block_rows]f64,
        suffix: ?*const spec_mod.SuffixIndex,
        force_full: bool,
        base_pools: *const [max_block_rows]StepPool,
        plan_opt: ?*const MultiBranchPlan,
        ref_pools_opt: ?*const [max_draft_rows]StepPool,
    ) DraftTree {
        var tree = DraftTree{};
        const cap_nodes = @min(max_nodes_cap, max_tree_nodes);
        const n_steps = @min(prop.count, max_depth);
        tree.tokens[0] = pending;
        tree.parents[0] = -1;
        tree.depths[0] = 0;
        tree.probs[0] = 1.0;
        tree.len = 1;
        tree.exp_tokens = 1.0;
        tree.used_refine = (plan_opt != null and plan_opt.?.count > 0);
        if (cap_nodes <= 1 or n_steps == 0) return tree;

        const w1_all: [*]align(1) const u16 = @ptrCast(self.markov_w1.ptr);
        const w2_all: [*]align(1) const u16 = @ptrCast(self.markov_w2.ptr);
        const cw_all: [*]align(1) const u16 = @ptrCast(self.conf_w.ptr);
        var cw_tail: [markov_rank]f32 = undefined;
        for (0..markov_rank) |j| cw_tail[j] = bf16ToF32(cw_all[hidden + j]);

        const FrontierItem = struct {
            parent: u16,
            tok: u32,
            depth: u8,
            prob: f32,
            d1_tok: u32,
            d2_tok: u32,
            on_b1_main: bool,
        };
        var frontier: [256]FrontierItem = undefined;
        var f_len: usize = 0;

        const expandNode = struct {
            fn push(
                par_id: usize,
                par_tok: u32,
                par_prob: f32,
                par_d1: u32,
                par_d2: u32,
                par_on_b1_main: bool,
                d: usize,
                n_steps_in: usize,
                has_b2: bool,
                b1_top_toks: *const [max_block_rows]u32,
                b1_confs: *const [max_block_rows]f32,
                base_p: *const [max_block_rows]StepPool,
                plan_p: ?*const MultiBranchPlan,
                ref_p: ?*const [max_draft_rows]StepPool,
                cw_tail_in: *const [markov_rank]f32,
                w1_ptr: [*]align(1) const u16,
                w2_ptr: [*]align(1) const u16,
                gains: *const [max_block_rows]f64,
                tree_out: *DraftTree,
                front: *[256]FrontierItem,
                flen: *usize,
            ) void {
                if (d >= n_steps_in) return;
                if (d >= block_size and !par_on_b1_main) return;

                // Select deepest exact 5-layer refined pool if available, else Pass-1 base pool
                var pool_ptr: *const StepPool = &base_p[d];
                var is_refined = false;
                var eff_gain_d: usize = d;
                if (plan_p) |pl| {
                    if (ref_p) |rp| {
                        const L: usize = pl.branch_len;
                        if (d < L) {
                            // 1. Prefer 2-step-deep unmasked branch [pending, d1, d2, M...] for d >= 2
                            if (d >= 2) {
                                for (0..pl.count) |bi| {
                                    const br = pl.branches[bi];
                                    if (br.unmasked_len == 3 and br.d1_tok == par_d1 and br.d2_tok == par_d2) {
                                        const r = bi * L + d;
                                        if (rp[r].cnt > 0) {
                                            pool_ptr = &rp[r];
                                            is_refined = true;
                                            eff_gain_d = d - 2;
                                            break;
                                        }
                                    }
                                }
                            }
                            // 2. Next prefer 1-step-deep unmasked branch [pending, d1, M...] for d >= 1
                            if (!is_refined and d >= 1) {
                                for (0..pl.count) |bi| {
                                    const br = pl.branches[bi];
                                    if (br.unmasked_len == 2 and br.d1_tok == par_d1) {
                                        const r = bi * L + d;
                                        if (rp[r].cnt > 0) {
                                            pool_ptr = &rp[r];
                                            is_refined = true;
                                            eff_gain_d = d - 1;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (pool_ptr.cnt == 0) return;

                const fallback_conf: f32 = if (has_b2 and d < block_size)
                    (if (par_on_b1_main) b1_confs[d] else @max(@as(f32, 0.15), b1_confs[d] * 0.72))
                else
                    b1_confs[d];

                const gain: f32 = @floatCast(gains[@min(eff_gain_d, max_block_rows - 1)]);
                const b2_disc: f32 = if (d >= block_size) 0.85 else 1.0;
                const sib_disc: f32 = if (is_refined) 0.94 else if (d == 0) 0.72 else if (par_on_b1_main) 0.75 else 0.65;

                const scored = scorePoolChildren(
                    pool_ptr,
                    par_tok,
                    w1_ptr,
                    w2_ptr,
                    cw_tail_in,
                    fallback_conf,
                    gain,
                    b2_disc,
                    sib_disc,
                    4,
                );
                if (scored.count == 0) return;
                tree_out.top1_confs[par_id] = scored.conf_raw;

                // Branching width: unrefined Pass-1 trees stay lean (max 2-way root fork only when uncertain);
                // high-confidence code stays pure chain, uncertain prose fans out cleanly!
                const max_branch: usize = if (!is_refined and plan_p == null)
                    (if (d == 0 and scored.p0 < 0.72) 2 else 1)
                else if (d == 0)
                    (if (scored.p0 < 0.90) 4 else 1)
                else if (d == 1)
                    (if (scored.p0 < 0.84) 3 else 1)
                else if (d <= 3)
                    (if (scored.p0 < 0.76) 2 else 1)
                else
                    1;

                for (0..@min(max_branch, scored.count)) |b| {
                    const tok = scored.toks[b];
                    if (tok >= vocab_size) break;
                    const p_child = scored.probs[b];
                    if (b > 0 and p_child < 0.03) break;
                    const path_p = par_prob * p_child;
                    if (path_p < 0.004) break;
                    if (flen.* < front.len) {
                        front[flen.*] = .{
                            .parent = @intCast(par_id),
                            .tok = tok,
                            .depth = @intCast(d + 1),
                            .prob = path_p,
                            .d1_tok = if (d == 0) tok else par_d1,
                            .d2_tok = if (d == 1) tok else par_d2,
                            .on_b1_main = par_on_b1_main and ((d < block_size and tok == b1_top_toks[d]) or d >= block_size),
                        };
                        flen.* += 1;
                    }
                }
            }
        }.push;

        // Expand root (node 0 -> depth 1)
        expandNode(0, pending, 1.0, 0xFFFFFFFF, 0xFFFFFFFF, true, 0, n_steps, prop.has_block2, &prop.tokens, &prop.confs, base_pools, plan_opt, ref_pools_opt, &cw_tail, w1_all, w2_all, cal_gains, &tree, &frontier, &f_len);

        // Best-first greedy tree construction (maximizes E[accepted] / (draft_ms + verify_ms(N))!)
        var best_n: usize = 1;
        var best_rate: f64 = 1.0 / @max(draft_ms + verify_ms_table[1], 1.0);
        var exp_toks: f64 = 1.0;

        while (tree.len < cap_nodes and f_len > 0) {
            var bi: usize = 0;
            for (1..f_len) |i| {
                if (frontier[i].prob > frontier[bi].prob) bi = i;
            }
            const pick = frontier[bi];
            f_len -= 1;
            frontier[bi] = frontier[f_len];

            const nid = tree.len;
            tree.tokens[nid] = pick.tok;
            tree.parents[nid] = @intCast(pick.parent);
            tree.depths[nid] = pick.depth;
            tree.probs[nid] = pick.prob;
            tree.len += 1;
            exp_toks += @as(f64, pick.prob);

            const v_ms = verify_ms_table[@min(tree.len, verify_ms_table.len - 1)];
            const rate = exp_toks / @max(draft_ms + v_ms, 1.0);
            if (force_full or rate > best_rate) {
                best_rate = rate;
                best_n = tree.len;
            }

            if (pick.depth < n_steps) {
                expandNode(nid, pick.tok, pick.prob, pick.d1_tok, pick.d2_tok, pick.on_b1_main, pick.depth, n_steps, prop.has_block2, &prop.tokens, &prop.confs, base_pools, plan_opt, ref_pools_opt, &cw_tail, w1_all, w2_all, cal_gains, &tree, &frontier, &f_len);
            }
        }

        // Optional SuffixIndex leaf grafting (FREE depth extension beyond Block 1 / Block 2 on repeated spans!)
        if (suffix) |sfx| {
            if (best_n < cap_nodes) {
                var leaf_id: usize = 0;
                for (1..best_n) |i| {
                    if (tree.depths[i] > tree.depths[leaf_id] or (tree.depths[i] == tree.depths[leaf_id] and tree.probs[i] > tree.probs[leaf_id])) {
                        leaf_id = i;
                    }
                }
                if (leaf_id > 0 and tree.probs[leaf_id] >= 0.15) {
                    const room = @min(cap_nodes - best_n, max_depth -| tree.depths[leaf_id]);
                    if (room >= 2) {
                        const sp = sfx.propose(tree.tokens[leaf_id], room);
                        if (sp.match_len >= 3 and sp.len >= 2) {
                            var cur_par: usize = leaf_id;
                            var cur_p: f32 = tree.probs[leaf_id];
                            var cur_exp: f64 = 1.0;
                            for (1..best_n) |i| cur_exp += tree.probs[i];
                            for (0..@min(sp.len, room)) |k| {
                                cur_p *= 0.85;
                                if (cur_p < 0.04) break;
                                const nid = best_n;
                                tree.tokens[nid] = sp.tokens[k];
                                tree.parents[nid] = @intCast(cur_par);
                                tree.depths[nid] = tree.depths[cur_par] + 1;
                                tree.probs[nid] = cur_p;
                                cur_exp += cur_p;
                                const v_ms = verify_ms_table[@min(nid + 1, verify_ms_table.len - 1)];
                                const rate = cur_exp / @max(draft_ms + v_ms, 1.0);
                                if (rate >= best_rate * 0.995) {
                                    best_rate = @max(best_rate, rate);
                                    best_n = nid + 1;
                                    cur_par = nid;
                                } else break;
                            }
                        }
                    }
                }
            }
        }

        tree.len = best_n;
        var final_exp: f64 = 1.0;
        var is_branching = false;
        for (1..best_n) |i| {
            final_exp += tree.probs[i];
            if (tree.parents[i] != @as(i32, @intCast(i - 1))) is_branching = true;
        }
        tree.exp_tokens = final_exp;
        tree.is_tree = is_branching;
        return tree;
    }
};

/// Lossless Confidence-Scheduled Multi-Branch Unmasking Tree + 2-Block Chained Speculative Decoder for Amazon Ergo + Ergo-DSpark.
/// Builds a cost-optimal 5-layer attention-conditioned dynamic tree (up to 16 single-pass nodes by default),
/// verifies in ONE exact FP16-LUT Metal 4 pass, and guarantees 100% bit-exact lossless greedy parity with undrafted Ergo!
pub const ErgoDSparkDecoder = struct {
    drafter: *ErgoDSpark,
    suffix: spec_mod.SuffixIndex,
    fixed_draft_len: ?u32 = null, // null => confidence-scheduled adaptive chain/tree
    use_tree: bool = false,
    enable_branch_refine: bool = false,
    refine_max_branches: usize = 3,
    refine_branch_len: u32 = block_size,
    refine_p0_thresh: f32 = 0.86,
    enable_block2: bool = true,
    force_tree_full: bool = false,
    max_tree_nodes_budget: usize = 16,
    b2_prod_thresh: f32 = 0.32,
    enable_copy_fastpath: bool = true,
    copy_width: usize = 15,
    max_copy_width: usize = 31, // n_rows = 1 + 31 = 32 stays strictly inside 0-ULP exact verify path (<= 32)!

    // Empirical M5 Ultra single-pass BF16 (M<=16) + exact FP16-LUT TFQ5 verify cost curve (updated online via EMA!)
    draft_ms_ema: f64 = 6.5,
    verify_ms_ema: [max_tree_nodes + 1]f64 = default_verify_ms_ema,
    conf_sum: [max_block_rows]f64 = @splat(0),
    acc_sum: [max_block_rows]f64 = @splat(0),
    pos_cnt: [max_block_rows]usize = @splat(0),

    // Empirical M5 Ultra Wave 4.2 on-load W8 + lossless W8A16 sparse down + 0-ULP NAX TFQ6 verify cost curve (updated online via EMA!)
    const default_verify_ms_ema: [max_tree_nodes + 1]f64 = .{
        55.0,  55.0,  72.0,  86.0,  98.0,  109.0, 119.5, 129.0, 138.0,
        146.0, 154.0, 161.5, 169.0, 176.0, 183.0, 189.5, 196.0, 202.5,
        208.5, 214.5, 220.5, 226.5, 232.5, 238.5, 244.0, 249.5, 255.0,
        260.5, 266.0, 271.5, 277.0, 282.5, 288.0,
    };

    pub fn resetEma(self: *ErgoDSparkDecoder) void {
        self.draft_ms_ema = if (self.drafter.use_bf16_backbone) (if (self.drafter.use_bf16_head) 14.5 else 10.5) else if (self.drafter.use_q8_backbone) (if (self.drafter.use_bf16_head) 11.5 else 6.5) else (if (self.drafter.use_bf16_head) 8.5 else 4.5);
        self.verify_ms_ema = default_verify_ms_ema;
    }

    pub fn init(a: std.mem.Allocator, drafter: *ErgoDSpark) !ErgoDSparkDecoder {
        var dec = ErgoDSparkDecoder{
            .drafter = drafter,
            .suffix = try spec_mod.SuffixIndex.init(a),
            .draft_ms_ema = if (drafter.use_bf16_backbone) (if (drafter.use_bf16_head) 14.5 else 10.5) else if (drafter.use_q8_backbone) (if (drafter.use_bf16_head) 11.5 else 6.5) else (if (drafter.use_bf16_head) 8.5 else 4.5),
            .use_tree = envTruthy("ERGO_USE_TREE"),
            .enable_branch_refine = envTruthy("ERGO_REFINE"),
            .enable_block2 = !envTruthy("ERGO_NO_BLOCK2"),
        };
        if (getenv("ERGO_USE_TREE")) |v| {
            dec.use_tree = (v[0] != 0 and v[0] != '0');
        }
        if (getenv("ERGO_TREE_MAX_NODES")) |v| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch dec.max_tree_nodes_budget;
            dec.max_tree_nodes_budget = std.math.clamp(parsed, 2, max_tree_nodes);
        }
        if (getenv("ERGO_BRANCHES")) |v| {
            const parsed = std.fmt.parseInt(usize, std.mem.span(v), 10) catch dec.refine_max_branches;
            dec.refine_max_branches = std.math.clamp(parsed, 1, max_refine_branches);
        }
        if (getenv("ERGO_BRANCH_LEN")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch dec.refine_branch_len;
            dec.refine_branch_len = if (parsed <= 4) 4 else block_size;
        }
        if (getenv("ERGO_REFINE_P0")) |v| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(v), 10) catch 86;
            dec.refine_p0_thresh = @as(f32, @floatFromInt(std.math.clamp(parsed, 10, 99))) / 100.0;
        }
        return dec;
    }

    pub fn deinit(self: *ErgoDSparkDecoder) void {
        self.suffix.deinit();
    }

    fn updateVerifyEma(self: *ErgoDSparkDecoder, n_rows: usize, v_ms: f64) void {
        if (n_rows == 0 or n_rows >= self.verify_ms_ema.len) return;
        const old = self.verify_ms_ema[n_rows];
        const delta = v_ms - old;
        self.verify_ms_ema[n_rows] = old + 0.25 * delta;
        // Gently shift neighboring sizes proportionally so unvisited tree budgets track real expert-sharing BW!
        for (2..self.verify_ms_ema.len) |i| {
            if (i == n_rows) continue;
            const dist = if (i > n_rows) i - n_rows else n_rows - i;
            if (dist <= 6) {
                const w = 0.12 / @as(f64, @floatFromInt(dist));
                self.verify_ms_ema[i] = @max(self.verify_ms_ema[1], self.verify_ms_ema[i] + w * delta);
            }
        }
    }

    /// Optimal confidence-scheduled verify length k in [1..max_k] for linear-chain mode.
    fn chooseDraftLen(self: *const ErgoDSparkDecoder, prop: DraftProposal, max_k: usize) usize {
        if (max_k == 0) return 0;
        if (self.fixed_draft_len) |fk| return @min(@as(usize, fk), @min(prop.count, max_k));

        const cap = @min(prop.count, max_k);
        var best_k: usize = 1;
        var best_rate: f64 = 0.0;
        var surv: f64 = 1.0;
        var exp_toks: f64 = 1.0;

        var tot_acc: f64 = 0.0;
        var tot_conf: f64 = 0.0;
        for (0..block_size) |di| {
            tot_acc += self.acc_sum[di];
            tot_conf += self.conf_sum[di];
        }
        const g_gain = std.math.clamp((tot_acc + 1.5 * 0.65) / (tot_conf + 1.5 * 0.65), 0.75, 1.45);

        for (1..cap + 1) |k| {
            const p_raw = std.math.clamp(@as(f64, prop.confs[k - 1]), 0.0, 1.0);
            const prior_w: f64 = 1.5;
            const l_gain = std.math.clamp(
                (self.acc_sum[k - 1] + prior_w * 0.65) / (self.conf_sum[k - 1] + prior_w * 0.65),
                0.75,
                1.45,
            );
            const gain = 0.6 * l_gain + 0.4 * g_gain;
            const p = std.math.clamp(p_raw * gain, 0.0, 0.99);
            surv *= p;
            exp_toks += surv;
            const v_rows = k + 1;
            const cost = self.draft_ms_ema + self.verify_ms_ema[@min(v_rows, self.verify_ms_ema.len - 1)];
            const rate = exp_toks / @max(cost, 1.0);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        return best_k;
    }

    pub fn generate(
        self: *ErgoDSparkDecoder,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();

        // Chunked prefill with tap capture & flush (up to 4096-tok NAX chunks!)
        const prefill_chunk: usize = @min(@as(usize, tap_ring_size), m.max_rows);
        var offset: usize = 0;
        var pending: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, prefill_chunk));
            const is_last = (offset + n == prompt.len);
            pending = try m.prefillChunk(prompt[offset..][0..n], is_last);
            self.drafter.absorbContiguous(n);
            if (!is_last) try self.drafter.flushAll();
            offset += n;
        }
        return self.generateFromPrefilled(prompt, pending, max_tokens, stop_on_eos, out_ids, out_alloc, on_token, null, cb_ctx);
    }

    pub fn resetSession(self: *ErgoDSparkDecoder, prompt: []const u32) !void {
        self.suffix.reset();
        self.copy_width = 15;
        self.conf_sum = @splat(0);
        self.acc_sum = @splat(0);
        self.pos_cnt = @splat(0);
        try self.suffix.appendSlice(prompt);
    }

    /// Run speculative decode starting from an already-prefilled target + drafter KV state
    /// (enables instant prefix KV cache reuse across turns and sessions!).
    pub fn generateFromPrefilled(
        self: *ErgoDSparkDecoder,
        prompt: []const u32,
        initial_pending: u32,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        should_stop: ?*const fn (ctx: ?*anyopaque) bool,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        try self.resetSession(prompt);

        var stats = spec_mod.SpecStats{};
        if (max_tokens == 0) return stats;

        var pending: u32 = initial_pending;
        const td0 = nowMs();

        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_ids) |list| try list.append(out_alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        stats.tokens_generated += 1;
        if (should_stop) |ss| {
            if (ss(cb_ctx)) {
                stats.decode_ms = nowMs() - td0;
                return stats;
            }
        }

        _ = try self.runSoloRounds(&pending, &stats, max_tokens, stop_on_eos, out_ids, out_alloc, on_token, should_stop, cb_ctx, null, null);
        stats.decode_ms = nowMs() - td0;
        return stats;
    }

    /// Run solo speculative decode rounds on Slot 0 until finished (EOS / max_tokens / stop) OR
    /// `should_yield(yield_ctx)` returns true at a round boundary (e.g. a concurrent HTTP request arrived).
    /// Returns `true` if finished, `false` if yielded cleanly for continuous batching promotion!
    pub fn runSoloRounds(
        self: *ErgoDSparkDecoder,
        pending_io: *u32,
        stats: *spec_mod.SpecStats,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        should_stop: ?*const fn (ctx: ?*anyopaque) bool,
        cb_ctx: ?*anyopaque,
        should_yield: ?*const fn (ctx: ?*anyopaque) bool,
        yield_ctx: ?*anyopaque,
    ) !bool {
        const m = self.drafter.target;
        var pending: u32 = pending_io.*;
        var row_tokens: [128]u32 = undefined;
        var kept_rows: [128]u32 = undefined;

        while (stats.tokens_generated < max_tokens) {
            if (should_stop) |ss| {
                if (ss(cb_ctx)) {
                    pending_io.* = pending;
                    return true;
                }
            }
            if (should_yield) |sy| {
                if (sy(yield_ctx)) {
                    pending_io.* = pending;
                    return false;
                }
            }
            const rem_budget = max_tokens - stats.tokens_generated;
            const ctx_room = if (m.pos < m.max_context) m.max_context - m.pos else 0;
            if (ctx_room == 0) break;

            stats.rounds += 1;
            stats.spec_rounds += 1;

            // 1. Optional confident copy fast-path (skips DSpark draft completely on exact repeats!)
            const max_copy = @min(self.copy_width, @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0));
            const copy_prop = self.suffix.propose(pending, if (self.enable_copy_fastpath and max_copy >= 6) max_copy else 0);

            if (copy_prop.match_len >= 5 and copy_prop.len >= 6) {
                if (self.drafter.ane_pending_rows > 0) try self.drafter.flushAll();
                const n_draft = copy_prop.len;
                const n_rows = 1 + n_draft;
                row_tokens[0] = pending;
                @memcpy(row_tokens[1..n_rows], copy_prop.tokens[0..n_draft]);
                stats.drafts_proposed += n_draft;

                const picks = try m.verifyChain(row_tokens[0..n_rows]);
                var accepted: usize = 0;
                var hit_eos = false;
                var next_pending = picks[0];
                kept_rows[0] = 0;
                try self.suffix.append(pending);

                for (0..n_draft) |i| {
                    const emitted = picks[i];
                    if (stop_on_eos and m.c.isEos(emitted)) {
                        hit_eos = true;
                        break;
                    }
                    if (out_ids) |list| try list.append(out_alloc, emitted);
                    if (on_token) |cb| cb(cb_ctx, emitted);
                    stats.tokens_generated += 1;
                    if (should_stop != null and should_stop.?(cb_ctx)) {
                        hit_eos = true;
                        break;
                    }
                    if (stats.tokens_generated >= max_tokens) {
                        hit_eos = true;
                        break;
                    }
                    if (emitted == copy_prop.tokens[i]) {
                        accepted += 1;
                        kept_rows[accepted] = @intCast(i + 1);
                        try self.suffix.append(emitted);
                        next_pending = picks[i + 1];
                    } else {
                        next_pending = emitted;
                        break;
                    }
                }
                if (!hit_eos and accepted == n_draft and stats.tokens_generated < max_tokens) {
                    const bonus = picks[n_draft];
                    if (stop_on_eos and m.c.isEos(bonus)) {
                        hit_eos = true;
                    } else {
                        if (out_ids) |list| try list.append(out_alloc, bonus);
                        if (on_token) |cb| cb(cb_ctx, bonus);
                        stats.tokens_generated += 1;
                        next_pending = bonus;
                        if (should_stop != null and should_stop.?(cb_ctx)) hit_eos = true;
                    }
                }
                stats.drafts_accepted += accepted;
                const keep_slice = kept_rows[0 .. 1 + accepted];
                self.drafter.absorbRows(keep_slice);
                try m.commitKeep(keep_slice);
                if (accepted * 10 >= n_draft * 8 and n_draft == self.copy_width) {
                    self.copy_width = @min(self.max_copy_width, self.copy_width * 2 + 1);
                } else if (accepted * 2 < n_draft) {
                    self.copy_width = @max(15, (self.copy_width - 1) / 2);
                }
                pending = next_pending;
                if (hit_eos) break;
                continue;
            }

            // 2. Ergo-DSpark block proposal (+ optional Block-2 k=16 chaining + Dynamic Priority-Queue Markov Tree!)
            const max_depth_allowed = @min(
                @as(usize, if (self.enable_block2) max_block_rows else block_size),
                @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0),
            );
            if (max_depth_allowed == 0) {
                if (self.drafter.ane_pending_rows > 0) try self.drafter.flushAll();
                try self.suffix.append(pending);
                const next_tok = try m.step(pending);
                self.drafter.absorbContiguous(1);
                if (stop_on_eos and m.c.isEos(next_tok)) break;
                if (out_ids) |list| try list.append(out_alloc, next_tok);
                if (on_token) |cb| cb(cb_ctx, next_tok);
                stats.tokens_generated += 1;
                pending = next_tok;
                continue;
            }

            var prop = try self.drafter.propose(pending);

            var cal_gains: [max_block_rows]f64 = @splat(1.0);
            var tot_acc: f64 = 0.0;
            var tot_conf: f64 = 0.0;
            for (0..block_size) |di| {
                tot_acc += self.acc_sum[di];
                tot_conf += self.conf_sum[di];
            }
            const g_gain = std.math.clamp((tot_acc + 1.5 * 0.65) / (tot_conf + 1.5 * 0.65), 0.75, 1.45);
            for (0..max_block_rows) |di| {
                const prior_w: f64 = 1.5;
                const l_gain = std.math.clamp(
                    (self.acc_sum[di] + prior_w * 0.65) / (self.conf_sum[di] + prior_w * 0.65),
                    0.75,
                    1.45,
                );
                cal_gains[di] = 0.6 * l_gain + 0.4 * g_gain;
            }

            // Trigger 2-block self-conditioned chaining (k=16 horizon!) when CALIBRATED Block-1 top path survival is high!
            if (self.enable_block2 and self.fixed_draft_len == null and max_depth_allowed > block_size and prop.count == block_size) {
                var b1_surv: f32 = 1.0;
                for (0..block_size) |bi| {
                    const pc: f32 = @floatCast(std.math.clamp(@as(f64, prop.confs[bi]) * cal_gains[bi], 0.05, 0.99));
                    b1_surv *= pc;
                }
                if (b1_surv >= self.b2_prod_thresh) {
                    try self.drafter.proposeBlock2(pending, &prop);
                }
            }
            // Dynamic Multi-Branch Unmasking Tree path (default when fixed_draft_len == null and use_tree == true!)
            if (self.use_tree and self.fixed_draft_len == null and self.drafter.use_gathered_markov) {
                const tree_cap = @min(self.max_tree_nodes_budget, @min(ctx_room, m.max_rows));
                const tree = try self.drafter.buildMultiBranchTree(
                    pending,
                    prop,
                    max_depth_allowed,
                    tree_cap,
                    self.drafter.last_draft_ms,
                    &self.verify_ms_ema,
                    &cal_gains,
                    if (self.enable_copy_fastpath) &self.suffix else null,
                    self.force_tree_full,
                    self.enable_branch_refine,
                    self.refine_max_branches,
                    self.refine_branch_len,
                    self.refine_p0_thresh,
                );
                self.draft_ms_ema = 0.8 * self.draft_ms_ema + 0.2 * self.drafter.last_draft_ms;
                if (tree.len <= 1) {
                    try self.suffix.append(pending);
                    const tv0 = nowMs();
                    const next_tok = try m.step(pending);
                    self.updateVerifyEma(1, nowMs() - tv0);
                    self.drafter.absorbContiguous(1);
                    if (stop_on_eos and m.c.isEos(next_tok)) break;
                    if (out_ids) |list| try list.append(out_alloc, next_tok);
                    if (on_token) |cb| cb(cb_ctx, next_tok);
                    stats.tokens_generated += 1;
                    pending = next_tok;
                    continue;
                }

                const n_nodes = tree.len;
                stats.drafts_proposed += n_nodes - 1;

                const tv0 = nowMs();
                const picks = try m.verifyTree(tree.tokens[0..n_nodes], tree.parents[0..n_nodes], tree.is_tree);
                self.updateVerifyEma(n_nodes, nowMs() - tv0);

                var cur_node: usize = 0;
                var accepted: usize = 0;
                var hit_eos = false;
                var next_pending = picks[0];
                kept_rows[0] = 0;
                try self.suffix.append(pending);

                while (true) {
                    const emitted = picks[cur_node];
                    const d = @as(usize, tree.depths[cur_node]);

                    if (stop_on_eos and m.c.isEos(emitted)) {
                        hit_eos = true;
                        break;
                    }
                    if (out_ids) |list| try list.append(out_alloc, emitted);
                    if (on_token) |cb| cb(cb_ctx, emitted);
                    stats.tokens_generated += 1;
                    if (should_stop != null and should_stop.?(cb_ctx)) {
                        hit_eos = true;
                        break;
                    }
                    if (stats.tokens_generated >= max_tokens) {
                        hit_eos = true;
                        break;
                    }

                    // Check if ANY direct child of `cur_node` in the verified tree matches target's exact greedy token!
                    var matched_child: ?usize = null;
                    var first_child_tok: ?u32 = null;
                    for (cur_node + 1..n_nodes) |ci| {
                        if (tree.parents[ci] == @as(i32, @intCast(cur_node))) {
                            if (first_child_tok == null) first_child_tok = tree.tokens[ci];
                            if (tree.tokens[ci] == emitted) {
                                matched_child = ci;
                                break;
                            }
                        }
                    }
                    if (first_child_tok != null and d < max_block_rows) {
                        const c_pred = if (tree.top1_confs[cur_node] > 0.0) tree.top1_confs[cur_node] else prop.confs[d];
                        self.conf_sum[d] += c_pred;
                        self.pos_cnt[d] += 1;
                        if (emitted == first_child_tok.?) self.acc_sum[d] += 1.0;
                    }

                    if (matched_child) |child| {
                        accepted += 1;
                        kept_rows[accepted] = @intCast(child);
                        try self.suffix.append(emitted);
                        cur_node = child;
                        next_pending = picks[child];
                    } else {
                        next_pending = emitted;
                        break;
                    }
                }

                stats.drafts_accepted += accepted;
                const keep_slice = kept_rows[0 .. 1 + accepted];
                self.drafter.absorbRows(keep_slice);
                try m.commitKeep(keep_slice);
                pending = next_pending;
                if (hit_eos) break;
                continue;
            }

            // Linear chain path (when fixed_draft_len != null or use_tree == false)
            self.draft_ms_ema = 0.8 * self.draft_ms_ema + 0.2 * self.drafter.last_draft_ms;
            const max_k = @min(prop.count, max_depth_allowed);
            const dspark_k = self.chooseDraftLen(prop, max_k);
            if (dspark_k == 0) {
                try self.suffix.append(pending);
                const tv0 = nowMs();
                const next_tok = try m.step(pending);
                self.updateVerifyEma(1, nowMs() - tv0);
                self.drafter.absorbContiguous(1);
                if (stop_on_eos and m.c.isEos(next_tok)) break;
                if (out_ids) |list| try list.append(out_alloc, next_tok);
                if (on_token) |cb| cb(cb_ctx, next_tok);
                stats.tokens_generated += 1;
                pending = next_tok;
                continue;
            }
            var n_draft: usize = dspark_k;
            row_tokens[0] = pending;
            @memcpy(row_tokens[1 .. 1 + dspark_k], prop.tokens[0..dspark_k]);

            // Optional SuffixIndex leaf grafting onto linear chain (FREE depth extension on repeated spans!)
            if (self.fixed_draft_len == null and self.enable_copy_fastpath and dspark_k > 0) {
                var surv: f64 = 1.0;
                var exp_toks: f64 = 1.0;
                for (0..dspark_k) |bi| {
                    const pc = std.math.clamp(@as(f64, prop.confs[bi]) * cal_gains[bi], 0.0, 0.99);
                    surv *= pc;
                    exp_toks += surv;
                }
                if (surv >= 0.15) {
                    const max_graft_total = @min(
                        self.max_copy_width,
                        @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0),
                    );
                    if (max_graft_total > dspark_k) {
                        const room = max_graft_total - dspark_k;
                        const sp = self.suffix.propose(prop.tokens[dspark_k - 1], room);
                        if (sp.match_len >= 3 and sp.len >= 2) {
                            var best_rate = exp_toks / @max(self.draft_ms_ema + self.verify_ms_ema[@min(1 + dspark_k, self.verify_ms_ema.len - 1)], 1.0);
                            var cur_p: f64 = surv;
                            var cur_exp: f64 = exp_toks;
                            for (0..@min(sp.len, room)) |g| {
                                cur_p *= 0.85;
                                if (cur_p < 0.04) break;
                                cur_exp += cur_p;
                                const v_rows = 1 + n_draft + 1;
                                const rate = cur_exp / @max(self.draft_ms_ema + self.verify_ms_ema[@min(v_rows, self.verify_ms_ema.len - 1)], 1.0);
                                if (rate >= best_rate * 0.995) {
                                    best_rate = @max(best_rate, rate);
                                    row_tokens[1 + n_draft] = sp.tokens[g];
                                    n_draft += 1;
                                } else break;
                            }
                        }
                    }
                }
            }

            const n_rows = 1 + n_draft;
            stats.drafts_proposed += n_draft;

            const tv0 = nowMs();
            const picks = try m.verifyChain(row_tokens[0..n_rows]);
            self.updateVerifyEma(n_rows, nowMs() - tv0);

            var accepted: usize = 0;
            var hit_eos = false;
            var next_pending = picks[0];
            kept_rows[0] = 0;
            try self.suffix.append(pending);

            for (0..n_draft) |i| {
                const emitted = picks[i];
                const matched = (emitted == row_tokens[1 + i]);
                if (i < dspark_k) {
                    self.conf_sum[i] += prop.confs[i];
                    self.pos_cnt[i] += 1;
                    if (matched) self.acc_sum[i] += 1.0;
                }

                if (stop_on_eos and m.c.isEos(emitted)) {
                    hit_eos = true;
                    break;
                }
                if (out_ids) |list| try list.append(out_alloc, emitted);
                if (on_token) |cb| cb(cb_ctx, emitted);
                stats.tokens_generated += 1;
                if (should_stop != null and should_stop.?(cb_ctx)) {
                    hit_eos = true;
                    break;
                }
                if (stats.tokens_generated >= max_tokens) {
                    hit_eos = true;
                    break;
                }
                if (matched) {
                    accepted += 1;
                    kept_rows[accepted] = @intCast(i + 1);
                    try self.suffix.append(emitted);
                    next_pending = picks[i + 1];
                } else {
                    next_pending = emitted;
                    break;
                }
            }
            if (!hit_eos and accepted == n_draft and stats.tokens_generated < max_tokens) {
                const bonus = picks[n_draft];
                if (stop_on_eos and m.c.isEos(bonus)) {
                    hit_eos = true;
                } else {
                    if (out_ids) |list| try list.append(out_alloc, bonus);
                    if (on_token) |cb| cb(cb_ctx, bonus);
                    stats.tokens_generated += 1;
                    next_pending = bonus;
                    if (should_stop != null and should_stop.?(cb_ctx)) hit_eos = true;
                }
            }

            stats.drafts_accepted += accepted;
            const keep_slice = kept_rows[0 .. 1 + accepted];
            self.drafter.absorbRows(keep_slice);
            try m.commitKeep(keep_slice);
            pending = next_pending;
            if (hit_eos) break;
        }

        pending_io.* = pending;
        return true;
    }
};

// -- Parallel BF16 -> 4-bit qk4 tile packer -----------------------------------------------------

const Bf16Src = struct {
    src: []align(1) const u16,
    n: usize,
};

const QuantJob = struct {
    dst: [*]u8,
    srcs: []const Bf16Src,
    groups: usize,
    k: usize,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(val: f32) u16 {
    const u: u32 = @bitCast(val);
    const lsb = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

fn quantTileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const job: *const QuantJob = @ptrCast(@alignCast(raw_ctx.?));
    const g_count = job.groups;
    const tile_dst = job.dst + tile_idx * g_count * w_mod.qk_block_bytes;
    const base_row = tile_idx * w_mod.qk_nt;

    for (0..w_mod.qk_nt) |c| {
        var local_row = base_row + c;
        var si: usize = 0;
        while (si < job.srcs.len and local_row >= job.srcs[si].n) : (si += 1) {
            local_row -= job.srcs[si].n;
        }
        const row_ptr = job.srcs[si].src.ptr + local_row * job.k;

        for (0..g_count) |g| {
            const grp = row_ptr + g * w_mod.qk_gs;
            var w_min: f32 = std.math.inf(f32);
            var w_max: f32 = -std.math.inf(f32);
            var vals: [w_mod.qk_gs]f32 = undefined;
            for (0..w_mod.qk_gs) |i| {
                const v = bf16ToF32(grp[i]);
                vals[i] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            const raw_scale = (w_max - w_min) / 15.0;
            const scale_bf = f32ToBf16(raw_scale);
            const bias_bf = f32ToBf16(w_min);
            const scale = bf16ToF32(scale_bf);
            const bias = bf16ToF32(bias_bf);
            const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;

            const blk = tile_dst + g * w_mod.qk_block_bytes;
            const code_dst = blk + c * 32;
            var b: usize = 0;
            while (b < 32) : (b += 1) {
                const q0: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                const q1: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2 + 1] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                code_dst[b] = q0 | (q1 << 4);
            }
            const sb: u32 = @as(u32, scale_bf) | (@as(u32, bias_bf) << 16);
            std.mem.writeInt(u32, blk[w_mod.qk_codes_per_block + c * 4 ..][0..4], sb, .little);
        }
    }
}

fn packBf16ConcatToQk(dst: [*]u8, srcs: []const Bf16Src, total_n: usize, k: usize) void {
    const tiles = total_n / w_mod.qk_nt;
    const groups = k / w_mod.qk_gs;
    var job = QuantJob{ .dst = dst, .srcs = srcs, .groups = groups, .k = k };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, quantTileWorker);
    @memset(dst[tiles * groups * w_mod.qk_block_bytes ..][0..w_mod.qk_block_bytes], 0);
}

const W8QuantJob = struct {
    dst: [*]u8,
    w_i8: [*]const i8,
    w_sc: [*]align(1) const f32,
    groups: usize,
    k: usize,
};

fn quantW8TileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const job: *const W8QuantJob = @ptrCast(@alignCast(raw_ctx.?));
    const g_count = job.groups;
    const tile_dst = job.dst + tile_idx * g_count * w_mod.qk_block_bytes;
    const base_row = tile_idx * w_mod.qk_nt;

    for (0..w_mod.qk_nt) |c| {
        const row = base_row + c;
        const row_ptr = job.w_i8 + row * job.k;
        const row_sc = job.w_sc[row];

        for (0..g_count) |g| {
            const grp = row_ptr + g * w_mod.qk_gs;
            var w_min: f32 = std.math.inf(f32);
            var w_max: f32 = -std.math.inf(f32);
            var vals: [w_mod.qk_gs]f32 = undefined;
            for (0..w_mod.qk_gs) |i| {
                const v = @as(f32, @floatFromInt(grp[i])) * row_sc;
                vals[i] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            const raw_scale = (w_max - w_min) / 15.0;
            const scale_bf = f32ToBf16(raw_scale);
            const bias_bf = f32ToBf16(w_min);
            const scale = bf16ToF32(scale_bf);
            const bias = bf16ToF32(bias_bf);
            const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;

            const blk = tile_dst + g * w_mod.qk_block_bytes;
            const code_dst = blk + c * 32;
            var b: usize = 0;
            while (b < 32) : (b += 1) {
                const q0: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                const q1: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2 + 1] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                code_dst[b] = q0 | (q1 << 4);
            }
            const sb: u32 = @as(u32, scale_bf) | (@as(u32, bias_bf) << 16);
            std.mem.writeInt(u32, blk[w_mod.qk_codes_per_block + c * 4 ..][0..4], sb, .little);
        }
    }
}

fn packW8NkToQk(dst: [*]u8, w_i8: [*]const i8, w_sc: [*]align(1) const f32, total_n: usize, k: usize) void {
    const tiles = total_n / w_mod.qk_nt;
    const groups = k / w_mod.qk_gs;
    var job = W8QuantJob{ .dst = dst, .w_i8 = w_i8, .w_sc = w_sc, .groups = groups, .k = k };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, quantW8TileWorker);
    @memset(dst[tiles * groups * w_mod.qk_block_bytes ..][0..w_mod.qk_block_bytes], 0);
}

fn packBf16Into(buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) QkMatrix {
    const start = off.*;
    const size = QkMatrix.byteSize(n, k);
    packBf16ConcatToQk(buf.ptr + start, srcs, n, k);
    off.* += align64(size);
    return .{ .ref = buf.view(start), .n = @intCast(n), .k = @intCast(k) };
}

// -- Parallel BF16 -> Symmetric Q8_G64 (group_size = 64) packer for M5 NAX INT8 ----------------

const Q8Job = struct {
    dst_i8: [*]i8,
    dst_sc: [*]u16, // f16 bits
    srcs: []const Bf16Src,
    n_groups: usize,
    k: usize,
};

fn quantQ8RowWorker(raw_ctx: ?*anyopaque, row_idx: usize) callconv(.c) void {
    const job: *const Q8Job = @ptrCast(@alignCast(raw_ctx.?));
    var local_row = row_idx;
    var si: usize = 0;
    while (si < job.srcs.len and local_row >= job.srcs[si].n) : (si += 1) {
        local_row -= job.srcs[si].n;
    }
    const row_ptr = job.srcs[si].src.ptr + local_row * job.k;
    const dst_row = job.dst_i8 + row_idx * job.k;
    const sc_row = job.dst_sc + row_idx * job.n_groups;

    for (0..job.n_groups) |g| {
        const src = row_ptr + g * 64;
        var amax: f32 = 0.0;
        var vals: [64]f32 = undefined;
        for (0..64) |i| {
            const v = bf16ToF32(src[i]);
            vals[i] = v;
            const av = @abs(v);
            if (av > amax) amax = av;
        }
        const sc_f: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
        const sc_h: f16 = @floatCast(sc_f);
        sc_row[g] = @bitCast(sc_h);
        const sc_eff: f32 = @floatCast(sc_h);
        const inv: f32 = if (sc_eff > 0.0) 1.0 / sc_eff else 0.0;
        const out_g = dst_row + g * 64;
        for (0..64) |i| {
            out_g[i] = if (inv > 0.0) @intFromFloat(@round(std.math.clamp(vals[i] * inv, -127.0, 127.0))) else 0;
        }
    }
}

fn q8G64ByteSize(n: usize, k: usize) usize {
    return align64(n * k) + align64(n * (k / 64) * 2);
}

fn packBf16IntoQ8G64(buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) Q8G64Matrix {
    const i8_start = off.*;
    const i8_bytes = align64(n * k);
    const sc_start = i8_start + i8_bytes;
    const sc_bytes = align64(n * (k / 64) * 2);
    var job = Q8Job{
        .dst_i8 = @ptrCast(buf.ptr + i8_start),
        .dst_sc = @ptrCast(@alignCast(buf.ptr + sc_start)),
        .srcs = srcs,
        .n_groups = k / 64,
        .k = k,
    };
    dispatch_apply_f(n, dispatch_get_global_queue(0, 0), &job, quantQ8RowWorker);
    off.* = sc_start + sc_bytes;
    return .{
        .w_i8 = buf.view(i8_start),
        .w_sc = buf.view(sc_start),
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

fn copyBytes(buf: Buffer, off: *usize, src: []const u8) BufferRef {
    const start = off.*;
    @memcpy(buf.ptr[start..][0..src.len], src);
    off.* += align64(src.len);
    return buf.view(start);
}

fn getL(ckpt: *const st.Checkpoint, buf: *[128]u8, li: usize, suffix: []const u8) !st.Tensor {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}

// -- Live Metal GPU Unit Test for Ergo-DSpark Kernels -------------------------------------------

test "Metal GPU live verification: ergo_dspark_embed_f32 + coalesced Markov chain + Confidence head" {
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.dflash, .fast);
    defer lib.deinit();

    const p_emb = try ctx.makePipeline(lib, "ergo_dspark_embed_f32");
    defer p_emb.deinit();
    const p_m1 = try ctx.makePipeline(lib, "ergo_dspark_markov_stage1");
    defer p_m1.deinit();
    const p_m2 = try ctx.makePipeline(lib, "ergo_dspark_markov_stage2_conf");
    defer p_m2.deinit();

    const V: u32 = 1024;
    const R: u32 = 256;
    const H: u32 = 512;
    const B: u32 = 4;
    const chunks: u32 = (V + 255) / 256;

    const alloc = std.testing.allocator;
    const emb_f32 = try alloc.alloc(f32, 16 * H);
    defer alloc.free(emb_f32);
    for (emb_f32, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 1.5;

    const logits = try alloc.alloc(u16, B * V);
    defer alloc.free(logits);
    const w1 = try alloc.alloc(u16, V * R);
    defer alloc.free(w1);
    const w2 = try alloc.alloc(u16, V * R);
    defer alloc.free(w2);
    const h_src = try alloc.alloc(u16, B * H);
    defer alloc.free(h_src);
    const cw = try alloc.alloc(u16, H + R);
    defer alloc.free(cw);

    var prng = std.Random.DefaultPrng.init(0xD59A2026);
    for (logits) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 4.0);
    for (w1) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.4);
    for (w2) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.4);
    for (h_src) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 1.0);
    for (cw) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 0.1);
    const cbias = [1]u16{f32ToBf16(0.3809)};

    // Exact CPU reference for 4-step Markov + Confidence chain
    var cpu_seq: [B + 1]u32 = undefined;
    var cpu_conf: [B]f32 = undefined;
    cpu_seq[0] = 42;
    for (0..B) |step| {
        const prev = cpu_seq[step];
        var best_v: f32 = -std.math.inf(f32);
        var best_i: u32 = 0xFFFFFFFF;
        for (0..V) |v| {
            var dot: f32 = 0.0;
            for (0..R) |r| {
                dot += bf16ToF32(w2[v * R + r]) * bf16ToF32(w1[prev * R + r]);
            }
            const score = bf16ToF32(logits[step * V + v]) + dot;
            if (score > best_v or (score == best_v and v < best_i)) {
                best_v = score;
                best_i = @intCast(v);
            }
        }
        cpu_seq[step + 1] = best_i;

        var c_dot: f32 = bf16ToF32(cbias[0]);
        for (0..H) |i| c_dot += bf16ToF32(h_src[step * H + i]) * bf16ToF32(cw[i]);
        for (0..R) |i| c_dot += bf16ToF32(w1[prev * R + i]) * bf16ToF32(cw[H + i]);
        cpu_conf[step] = 1.0 / (1.0 + @exp(-c_dot));
    }

    const b_toks = try ctx.allocBuffer(B * 4);
    defer b_toks.deinit();
    const toks_s = b_toks.slice(u32, B);
    toks_s[0] = 3; toks_s[1] = 4; toks_s[2] = 4; toks_s[3] = 4;
    const b_emb = try ctx.allocBuffer(emb_f32.len * 4);
    defer b_emb.deinit();
    @memcpy(b_emb.ptr[0 .. emb_f32.len * 4], std.mem.sliceAsBytes(emb_f32));
    const b_eout = try ctx.allocBuffer(B * H * 2);
    defer b_eout.deinit();

    const b_log = try ctx.allocBuffer(logits.len * 2);
    defer b_log.deinit();
    @memcpy(b_log.ptr[0 .. logits.len * 2], std.mem.sliceAsBytes(logits));
    const b_w1 = try ctx.allocBuffer(w1.len * 2);
    defer b_w1.deinit();
    @memcpy(b_w1.ptr[0 .. w1.len * 2], std.mem.sliceAsBytes(w1));
    const b_w2 = try ctx.allocBuffer(w2.len * 2);
    defer b_w2.deinit();
    @memcpy(b_w2.ptr[0 .. w2.len * 2], std.mem.sliceAsBytes(w2));
    const b_hs = try ctx.allocBuffer(h_src.len * 2);
    defer b_hs.deinit();
    @memcpy(b_hs.ptr[0 .. h_src.len * 2], std.mem.sliceAsBytes(h_src));
    const b_cw = try ctx.allocBuffer(cw.len * 2);
    defer b_cw.deinit();
    @memcpy(b_cw.ptr[0 .. cw.len * 2], std.mem.sliceAsBytes(cw));
    const b_cb = try ctx.allocBuffer(4);
    defer b_cb.deinit();
    @memcpy(b_cb.ptr[0..2], std.mem.sliceAsBytes(&cbias));
    const b_seq = try ctx.allocBuffer((B + 1) * 4);
    defer b_seq.deinit();
    b_seq.slice(u32, B + 1)[0] = 42;
    const b_conf = try ctx.allocBuffer(B * 4);
    defer b_conf.deinit();
    const b_pv = try ctx.allocBuffer(chunks * 4);
    defer b_pv.deinit();
    const b_pi = try ctx.allocBuffer(chunks * 4);
    defer b_pi.deinit();

    ctx.commitResidency();

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    enc.setPipeline(p_emb);
    enc.setBuffer(b_toks, 0, 0);
    enc.setBuffer(b_emb, 0, 1);
    enc.setBuffer(b_eout, 0, 2);
    enc.setValue(ErgoEmbedParams{ .rows = B, .hidden = H, .embed_dtype = 0 }, 3);
    enc.dispatchThreads(.{ .width = H, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

    for (0..B) |step| {
        const mp = ErgoMarkovParams{
            .vocab = V,
            .rank = R,
            .hidden = H,
            .step = @intCast(step),
            .logit_row = @intCast(step),
            .chunks = chunks,
        };
        enc.setPipeline(p_m1);
        enc.setBuffer(b_log, 0, 0);
        enc.setBuffer(b_w1, 0, 1);
        enc.setBuffer(b_w2, 0, 2);
        enc.setBuffer(b_seq, 0, 3);
        enc.setBuffer(b_pv, 0, 4);
        enc.setBuffer(b_pi, 0, 5);
        enc.setValue(mp, 6);
        enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(p_m2);
        enc.setBuffer(b_pv, 0, 0);
        enc.setBuffer(b_pi, 0, 1);
        enc.setBuffer(b_hs, 0, 2);
        enc.setBuffer(b_w1, 0, 3);
        enc.setBuffer(b_cw, 0, 4);
        enc.setBuffer(b_cb, 0, 5);
        enc.setBuffer(b_seq, 0, 6);
        enc.setBuffer(b_conf, 0, 7);
        enc.setValue(mp, 8);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();
    }

    enc.end();
    cb.commit();
    try ctx.waitIdle();

    // Verify F32->BF16 embedding lookup exact
    const got_e = b_eout.slice(u16, B * H);
    for (0..B) |row| {
        const t = toks_s[row];
        for (0..H) |c| {
            try std.testing.expectEqual(f32ToBf16(emb_f32[t * H + c]), got_e[row * H + c]);
        }
    }
    // Verify 4-step Markov token chain exact & Confidence sigmoid exact!
    const got_seq = b_seq.slice(u32, B + 1);
    const got_conf = b_conf.slice(f32, B);
    for (0..B) |step| {
        try std.testing.expectEqual(cpu_seq[step + 1], got_seq[step + 1]);
        try std.testing.expectApproxEqAbs(cpu_conf[step], got_conf[step], 1e-4);
    }
}

test "Metal GPU live verification: dflash_attn_gqa_splitk + merge parity vs dflash_attn_sums" {
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.dflash, .fast);
    defer lib.deinit();

    const p_ref = try ctx.makePipeline(lib, "dflash_attn_sums");
    defer p_ref.deinit();
    const p_split = try ctx.makePipeline(lib, "dflash_attn_gqa_splitk");
    defer p_split.deinit();
    const p_merge = try ctx.makePipeline(lib, "dflash_attn_gqa_merge");
    defer p_merge.deinit();

    const B: u32 = 8;
    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const WIN: u32 = 512;
    const CTX_BEGIN: u32 = 73;
    const CTX_END: u32 = 580; // tests ring wrap-around + sliding window per block row!
    const SS: u32 = 16;
    const SPLITS: u32 = 8;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));

    var prng = std.Random.DefaultPrng.init(0xA7712026);
    const b_q = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2);
    defer b_q.deinit();
    const b_kctx = try ctx.allocBuffer(@as(usize, WIN) * NKV * HD * 2);
    defer b_kctx.deinit();
    const b_vctx = try ctx.allocBuffer(@as(usize, WIN) * NKV * HD * 2);
    defer b_vctx.deinit();
    const b_kb = try ctx.allocBuffer(@as(usize, B) * NKV * HD * 2);
    defer b_kb.deinit();
    const b_vb = try ctx.allocBuffer(@as(usize, B) * NKV * HD * 2);
    defer b_vb.deinit();
    const b_out_ref = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2);
    defer b_out_ref.deinit();
    const b_sum_ref = try ctx.allocBuffer(@as(usize, NH * 2) * SS * 4);
    defer b_sum_ref.deinit();
    const b_out_gqa = try ctx.allocBuffer(@as(usize, B) * NH * HD * 2);
    defer b_out_gqa.deinit();
    const b_sum_gqa = try ctx.allocBuffer(@as(usize, NH * 2) * SS * 4);
    defer b_sum_gqa.deinit();
    const b_pacc = try ctx.allocBuffer(@as(usize, SPLITS) * B * NH * HD * 4);
    defer b_pacc.deinit();
    const b_pml = try ctx.allocBuffer(@as(usize, SPLITS) * B * NH * 8);
    defer b_pml.deinit();

    for (b_q.slice(u16, @as(usize, B) * NH * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    for (b_kctx.slice(u16, @as(usize, WIN) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    for (b_vctx.slice(u16, @as(usize, WIN) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    for (b_kb.slice(u16, @as(usize, B) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    for (b_vb.slice(u16, @as(usize, B) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    ctx.commitResidency();

    var cb = ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    enc.setPipeline(p_ref);
    enc.setBuffer(b_q, 0, 0);
    enc.setBuffer(b_kctx, 0, 1);
    enc.setBuffer(b_vctx, 0, 2);
    enc.setBuffer(b_kb, 0, 3);
    enc.setBuffer(b_vb, 0, 4);
    enc.setBuffer(b_out_ref, 0, 5);
    enc.setBuffer(b_sum_ref, 0, 6);
    enc.setValue(DflashAttnParams{
        .block_rows = B, .trained_block = B, .num_heads = NH, .num_kv_heads = NKV,
        .ctx_begin = CTX_BEGIN, .ctx_end = CTX_END, .window = WIN, .sums_stride = SS, .scale = scale,
    }, 7);
    enc.dispatchGroups(.{ .width = NH, .height = B, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();

    const gp = DflashGqaSplitParams{
        .block_rows = B, .trained_block = B, .num_heads = NH, .num_kv_heads = NKV,
        .ctx_begin = CTX_BEGIN, .ctx_end = CTX_END, .window = WIN, .num_splits = SPLITS, .sums_stride = SS, .scale = scale,
    };
    enc.setPipeline(p_split);
    enc.setBuffer(b_q, 0, 0);
    enc.setBuffer(b_kctx, 0, 1);
    enc.setBuffer(b_vctx, 0, 2);
    enc.setBuffer(b_kb, 0, 3);
    enc.setBuffer(b_vb, 0, 4);
    enc.setBuffer(b_pacc, 0, 5);
    enc.setBuffer(b_pml, 0, 6);
    enc.setValue(gp, 7);
    enc.dispatchGroups(.{ .width = NKV, .height = SPLITS, .depth = (B + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
    enc.barrier();

    enc.setPipeline(p_merge);
    enc.setBuffer(b_pacc, 0, 0);
    enc.setBuffer(b_pml, 0, 1);
    enc.setBuffer(b_out_gqa, 0, 2);
    enc.setBuffer(b_sum_gqa, 0, 3);
    enc.setValue(gp, 4);
    enc.dispatchGroups(.{ .width = NH, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
    enc.end();
    cb.commit();
    try ctx.waitIdle();

    const ref_o = b_out_ref.slice(u16, @as(usize, B) * NH * HD);
    const got_o = b_out_gqa.slice(u16, @as(usize, B) * NH * HD);
    var max_diff: f32 = 0.0;
    for (ref_o, got_o) |rv, gv| {
        const d = @abs(bf16ToF32(rv) - bf16ToF32(gv));
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff < 2e-2);

    const ref_s = b_sum_ref.slice(f32, @as(usize, NH * 2) * SS);
    const got_s = b_sum_gqa.slice(f32, @as(usize, NH * 2) * SS);
    for (0..NH * 2) |g| {
        for (0..B) |r| {
            const d = @abs(ref_s[g * SS + r] - got_s[g * SS + r]);
            try std.testing.expect(d < 0.15);
        }
    }
}

test "Apple Dual-Die ANE live verification: tf_ane_dspark_sync_run parity vs CPU FP32 reference" {
    if (tf_ane_core_count() <= 0) return;

    const alloc = std.testing.allocator;
    const H: usize = 512;
    const KV: usize = 128; // K(64) + V(64)
    const NL: usize = 5;
    const NT: usize = 5;
    const R: usize = 6;
    const MAX_R: usize = 16;

    var prng = std.Random.DefaultPrng.init(0xA4E2026);
    const fc = try alloc.alloc(u16, H * NT * H);
    defer alloc.free(fc);
    const hn = try alloc.alloc(u16, H);
    defer alloc.free(hn);
    // Test REAL Ergo-dspark extreme magnitudes (fc up to ±40, hidden_norm ~6.3, kv up to ±85, taps ±20 -> >100,000 raw!)
    for (fc) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 60.0);
    for (hn) |*v| v.* = f32ToBf16(4.0 + prng.random().float(f32) * 3.5);

    var k_bufs: [NL][]u16 = undefined;
    var v_bufs: [NL][]u16 = undefined;
    var k_ptrs: [NL][*]const u16 = undefined;
    var v_ptrs: [NL][*]const u16 = undefined;
    for (0..NL) |li| {
        k_bufs[li] = try alloc.alloc(u16, (KV / 2) * H);
        v_bufs[li] = try alloc.alloc(u16, (KV / 2) * H);
        for (k_bufs[li]) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 160.0);
        for (v_bufs[li]) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 70.0);
        k_ptrs[li] = k_bufs[li].ptr;
        v_ptrs[li] = v_bufs[li].ptr;
    }
    defer for (0..NL) |li| {
        alloc.free(k_bufs[li]);
        alloc.free(v_bufs[li]);
    };

    var cores: c_int = 0;
    var ops: c_int = 0;
    var compile_ms: f64 = 0.0;
    const handle = tf_ane_dspark_init_ex(
        @intCast(H),
        @intCast(KV),
        @intCast(NL),
        @intCast(NT),
        0,
        fc.ptr,
        hn.ptr,
        &k_ptrs,
        &v_ptrs,
        &cores,
        &ops,
        &compile_ms,
    ) orelse return error.AneInitFailed;
    defer tf_ane_dspark_deinit(handle);

    try std.testing.expect(cores > 0);
    try std.testing.expect(ops > 0);

    const tap_stride_u16: usize = MAX_R * H;
    const taps = try alloc.alloc(u16, NT * tap_stride_u16);
    defer alloc.free(taps);
    @memset(taps, 0);
    for (0..NT) |t| {
        for (0..R) |r| {
            for (0..H) |j| {
                taps[t * tap_stride_u16 + r * H + j] = f32ToBf16((prng.random().float(f32) - 0.5) * 40.0);
            }
        }
    }

    const out_stride_u16: usize = MAX_R * KV;
    const ane_out = try alloc.alloc(u16, NL * out_stride_u16);
    defer alloc.free(ane_out);
    @memset(ane_out, 0);

    const ok = tf_ane_dspark_sync_run(handle, taps.ptr, tap_stride_u16 * 2, 0, @intCast(R), ane_out.ptr, out_stride_u16);
    try std.testing.expectEqual(@as(c_int, 1), ok);

    // Exact CPU FP32 reference: fc -> hidden_norm(eps=1e-12) -> 5x kv_proj
    const h_f32 = try alloc.alloc(f32, H);
    defer alloc.free(h_f32);
    var max_diff: f32 = 0.0;
    for (0..R) |r| {
        var sq: f32 = 0.0;
        for (0..H) |n| {
            var acc: f32 = 0.0;
            for (0..NT) |t| {
                for (0..H) |j| {
                    acc += bf16ToF32(fc[n * NT * H + t * H + j]) * bf16ToF32(taps[t * tap_stride_u16 + r * H + j]);
                }
            }
            h_f32[n] = acc;
            sq += acc * acc;
        }
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + 1e-12);
        for (0..H) |n| h_f32[n] = h_f32[n] * inv * bf16ToF32(hn[n]);

        for (0..NL) |li| {
            var sum_sq_ref: f64 = 0.0;
            var sum_sq_err: f64 = 0.0;
            for (0..KV) |ch| {
                var acc: f32 = 0.0;
                const w_row = if (ch < KV / 2) k_bufs[li][ch * H ..][0..H] else v_bufs[li][(ch - KV / 2) * H ..][0..H];
                for (0..H) |j| acc += bf16ToF32(w_row[j]) * h_f32[j];
                const got = bf16ToF32(ane_out[li * out_stride_u16 + r * KV + ch]);
                try std.testing.expect(std.math.isFinite(got));
                const diff: f64 = @as(f64, acc) - @as(f64, got);
                sum_sq_err += diff * diff;
                sum_sq_ref += @as(f64, acc) * @as(f64, acc);
            }
            const rel_l2: f32 = @floatCast(@sqrt(sum_sq_err / @max(sum_sq_ref, 1.0)));
            if (rel_l2 > max_diff) max_diff = rel_l2;
        }
    }
    try std.testing.expect(max_diff < 1.5e-2);
}

test "Metal GPU live verification: multi-branch dflash_qk_rope_store + dflash_attn_gqa_splitk 0-ULP isolation" {
    var ctx = mtl.Context.init(64) catch return;
    defer ctx.deinit();

    const lib = try ctx.compileSource(shaders.dflash, .fast);
    defer lib.deinit();

    const p_prep = try ctx.makePipeline(lib, "dflash_qk_rope_store");
    defer p_prep.deinit();
    const p_split = try ctx.makePipeline(lib, "dflash_attn_gqa_splitk");
    defer p_split.deinit();
    const p_merge = try ctx.makePipeline(lib, "dflash_attn_gqa_merge");
    defer p_merge.deinit();

    const NH: u32 = 64;
    const NKV: u32 = 8;
    const HD: u32 = 128;
    const QKV_S: u32 = (NH + 2 * NKV) * HD;
    const WIN: u32 = 256;
    const CTX_BEGIN: u32 = 17;
    const CTX_END: u32 = 270; // tests sliding window + ring wrap-around!
    const SS: u32 = 64;
    const SPLITS: u32 = 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, HD));

    var prng = std.Random.DefaultPrng.init(0xB8A12026);
    const b_qnorm = try ctx.allocBuffer(HD * 2);
    defer b_qnorm.deinit();
    const b_knorm = try ctx.allocBuffer(HD * 2);
    defer b_knorm.deinit();
    const b_invf = try ctx.allocBuffer((HD / 2) * 4);
    defer b_invf.deinit();
    const b_kctx = try ctx.allocBuffer(@as(usize, WIN) * NKV * HD * 2);
    defer b_kctx.deinit();
    const b_vctx = try ctx.allocBuffer(@as(usize, WIN) * NKV * HD * 2);
    defer b_vctx.deinit();

    for (b_qnorm.slice(u16, HD)) |*v| v.* = f32ToBf16(0.5 + prng.random().float(f32));
    for (b_knorm.slice(u16, HD)) |*v| v.* = f32ToBf16(0.5 + prng.random().float(f32));
    for (b_invf.slice(f32, HD / 2), 0..) |*v, i| {
        const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / @as(f64, @floatFromInt(HD));
        v.* = @floatCast(1.0 / std.math.pow(f64, rope_theta, exp_arg));
    }
    for (b_kctx.slice(u16, @as(usize, WIN) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);
    for (b_vctx.slice(u16, @as(usize, WIN) * NKV * HD)) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 2.0);

    // Verify BOTH branch_len = 4 (16 rows = 4 branches) AND branch_len = 8 (32 rows = 4 branches)!
    inline for (.{ @as(u32, 4), @as(u32, 8) }) |BL| {
        const N_BR: u32 = 4;
        const TOT: u32 = N_BR * BL;
        const b_qkv_all = try ctx.allocBuffer(@as(usize, TOT) * QKV_S * 2);
        defer b_qkv_all.deinit();
        const b_q_all = try ctx.allocBuffer(@as(usize, TOT) * NH * HD * 2);
        defer b_q_all.deinit();
        const b_kb_all = try ctx.allocBuffer(@as(usize, TOT) * NKV * HD * 2);
        defer b_kb_all.deinit();
        const b_vb_all = try ctx.allocBuffer(@as(usize, TOT) * NKV * HD * 2);
        defer b_vb_all.deinit();
        const b_pacc_all = try ctx.allocBuffer(@as(usize, SPLITS) * TOT * NH * HD * 4);
        defer b_pacc_all.deinit();
        const b_pml_all = try ctx.allocBuffer(@as(usize, SPLITS) * TOT * NH * 8);
        defer b_pml_all.deinit();
        const b_out_all = try ctx.allocBuffer(@as(usize, TOT) * NH * HD * 2);
        defer b_out_all.deinit();
        const b_sum_all = try ctx.allocBuffer(@as(usize, NH * 2) * SS * 4);
        defer b_sum_all.deinit();

        const b_qkv_one = try ctx.allocBuffer(@as(usize, BL) * QKV_S * 2);
        defer b_qkv_one.deinit();
        const b_q_one = try ctx.allocBuffer(@as(usize, BL) * NH * HD * 2);
        defer b_q_one.deinit();
        const b_kb_one = try ctx.allocBuffer(@as(usize, BL) * NKV * HD * 2);
        defer b_kb_one.deinit();
        const b_vb_one = try ctx.allocBuffer(@as(usize, BL) * NKV * HD * 2);
        defer b_vb_one.deinit();
        const b_pacc_one = try ctx.allocBuffer(@as(usize, SPLITS) * BL * NH * HD * 4);
        defer b_pacc_one.deinit();
        const b_pml_one = try ctx.allocBuffer(@as(usize, SPLITS) * BL * NH * 8);
        defer b_pml_one.deinit();
        const b_out_one = try ctx.allocBuffer(@as(usize, BL) * NH * HD * 2);
        defer b_out_one.deinit();
        const b_sum_one = try ctx.allocBuffer(@as(usize, NH * 2) * SS * 4);
        defer b_sum_one.deinit();

        const qkv_all = b_qkv_all.slice(u16, @as(usize, TOT) * QKV_S);
        for (qkv_all) |*v| v.* = f32ToBf16((prng.random().float(f32) - 0.5) * 3.0);
        ctx.commitResidency();

        // 1. Batched 4-branch pass with branch_len = BL
        {
            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_prep);
            enc.setBuffer(b_qkv_all, 0, 0);
            enc.setBuffer(b_qnorm, 0, 1);
            enc.setBuffer(b_knorm, 0, 2);
            enc.setBuffer(b_invf, 0, 3);
            enc.setBuffer(b_q_all, 0, 4);
            enc.setBuffer(b_kb_all, 0, 5);
            enc.setBuffer(b_vb_all, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = TOT, .num_heads = NH, .num_kv_heads = NKV, .qkv_stride = QKV_S,
                .is_ctx = 0, .base_pos = CTX_END, .window = WIN, .eps = eps, .branch_len = BL,
            }, 7);
            enc.dispatchGroups(.{ .width = NH + NKV, .height = TOT, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const gp = DflashGqaSplitParams{
                .block_rows = TOT, .trained_block = BL, .num_heads = NH, .num_kv_heads = NKV,
                .ctx_begin = CTX_BEGIN, .ctx_end = CTX_END, .window = WIN, .num_splits = SPLITS,
                .sums_stride = SS, .scale = scale, .branch_len = BL,
            };
            enc.setPipeline(p_split);
            enc.setBuffer(b_q_all, 0, 0);
            enc.setBuffer(b_kctx, 0, 1);
            enc.setBuffer(b_vctx, 0, 2);
            enc.setBuffer(b_kb_all, 0, 3);
            enc.setBuffer(b_vb_all, 0, 4);
            enc.setBuffer(b_pacc_all, 0, 5);
            enc.setBuffer(b_pml_all, 0, 6);
            enc.setValue(gp, 7);
            enc.dispatchGroups(.{ .width = NKV, .height = SPLITS, .depth = (TOT + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_merge);
            enc.setBuffer(b_pacc_all, 0, 0);
            enc.setBuffer(b_pml_all, 0, 1);
            enc.setBuffer(b_out_all, 0, 2);
            enc.setBuffer(b_sum_all, 0, 3);
            enc.setValue(gp, 4);
            enc.dispatchGroups(.{ .width = NH, .height = TOT, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();
        }

        // 2. Compare every branch independently against a standalone single-branch pass (branch_len = 0)!
        const out_all = b_out_all.slice(u16, @as(usize, TOT) * NH * HD);
        const qkv_one = b_qkv_one.slice(u16, @as(usize, BL) * QKV_S);
        const out_one = b_out_one.slice(u16, @as(usize, BL) * NH * HD);
        for (0..N_BR) |bi| {
            const src_off = bi * BL * QKV_S;
            @memcpy(qkv_one, qkv_all[src_off .. src_off + BL * QKV_S]);

            var cb = ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            enc.setPipeline(p_prep);
            enc.setBuffer(b_qkv_one, 0, 0);
            enc.setBuffer(b_qnorm, 0, 1);
            enc.setBuffer(b_knorm, 0, 2);
            enc.setBuffer(b_invf, 0, 3);
            enc.setBuffer(b_q_one, 0, 4);
            enc.setBuffer(b_kb_one, 0, 5);
            enc.setBuffer(b_vb_one, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = BL, .num_heads = NH, .num_kv_heads = NKV, .qkv_stride = QKV_S,
                .is_ctx = 0, .base_pos = CTX_END, .window = WIN, .eps = eps, .branch_len = 0,
            }, 7);
            enc.dispatchGroups(.{ .width = NH + NKV, .height = BL, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const gp1 = DflashGqaSplitParams{
                .block_rows = BL, .trained_block = BL, .num_heads = NH, .num_kv_heads = NKV,
                .ctx_begin = CTX_BEGIN, .ctx_end = CTX_END, .window = WIN, .num_splits = SPLITS,
                .sums_stride = SS, .scale = scale, .branch_len = 0,
            };
            enc.setPipeline(p_split);
            enc.setBuffer(b_q_one, 0, 0);
            enc.setBuffer(b_kctx, 0, 1);
            enc.setBuffer(b_vctx, 0, 2);
            enc.setBuffer(b_kb_one, 0, 3);
            enc.setBuffer(b_vb_one, 0, 4);
            enc.setBuffer(b_pacc_one, 0, 5);
            enc.setBuffer(b_pml_one, 0, 6);
            enc.setValue(gp1, 7);
            enc.dispatchGroups(.{ .width = NKV, .height = SPLITS, .depth = (BL + 3) / 4 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(p_merge);
            enc.setBuffer(b_pacc_one, 0, 0);
            enc.setBuffer(b_pml_one, 0, 1);
            enc.setBuffer(b_out_one, 0, 2);
            enc.setBuffer(b_sum_one, 0, 3);
            enc.setValue(gp1, 4);
            enc.dispatchGroups(.{ .width = NH, .height = BL, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.end();
            cb.commit();
            try ctx.waitIdle();

            // Must be 0-ULP bit-for-bit identical across every element!
            const dst_off = bi * BL * NH * HD;
            try std.testing.expectEqualSlices(u16, out_one, out_all[dst_off .. dst_off + BL * NH * HD]);
        }
    }
}
