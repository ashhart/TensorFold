//! Typed Metal kernel dispatch wrappers for ACE-Music-V1-Flash LM, DSpark, DiT, and EAR-VAE2 decoder.
const gpu_mod = @import("gpu.zig");
const Gpu = gpu_mod.Gpu;
const ceilDiv = gpu_mod.ceilDiv;

const MvArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldy: u32, has_bias: u32, add_res: u32, out_f32: u32 };
const HeadSubArgs = extern struct { rows: u32, n: u32, k: u32, ldx: u32, ldy: u32 };
const GemmArgs = extern struct { m: i32, n: i32, k: i32, ldx: i32, ldw: i32, ldy: i32, has_bias: i32, add_res: i32 };
const EmbedArgs = extern struct { t: u32, d: u32 };
const RmsNormArgs = extern struct { t: u32, d: u32, add_res: u32, eps: f32 };
const LoopArgs = extern struct { t: u32, d: u32, pos0: u32, is_first: u32, orthoinj: u32, ortho_eps: f32 };
const ConvArgs = extern struct { t: u32, c: u32, use_state: u32 };
const GdnPrepArgs = extern struct { t: u32, h: u32, d: u32 };
const GdnStepArgs = extern struct { t: u32, h: u32, d: u32, use_state: u32 };
const GatedNormArgs = extern struct { t: u32, h: u32, d: u32, eps: f32 };
const QkPrepArgs = extern struct {
    t: u32,
    h: u32,
    kvh: u32,
    d: u32,
    rot_dim: u32,
    pos0: u32,
    has_gate: u32,
    write_cache: u32,
    theta: f32,
    eps: f32,
};
const AttnArgs = extern struct { t: u32, kv_len: u32, pos0: u32, h: u32, kvh: u32, d: u32, causal: u32, has_gate: u32 };
const UnaryArgs = extern struct { n: u32 };
const ReverseArgs = extern struct { t: u32, d: u32 };
const RefinerArgs = extern struct {
    audio_len: u32,
    audio_start: u32,
    h: u32,
    d: u32,
    q_stride: u32,
    reverse_q: u32,
    total_rows: u32,
    scale: f32,
};
const SinTimeArgs = extern struct { t: f32 };
const PackDitArgs = extern struct { lp: u32, ll: u32, la: u32, d: u32 };
const Cat4Args = extern struct { la: u32, d: u32 };
const CopyTapArgs = extern struct { t: u32, d: u32, slot: u32, n_slots: u32 };
const MarkovArgs = extern struct { n: u32, rank: u32, prev_tok: u32, use_subset: u32 };
const Snake1dArgs = extern struct { t: u32, c: u32 };
const Snake2dArgs = extern struct { t: u32, f: u32, c: u32 };
const ReshapeBnArgs = extern struct { t: u32, c: u32, f: u32 };
const SplitStereoArgs = extern struct { t: u32, f: u32, c: u32, side: u32 };
const Im2ColArgs = extern struct { t: u32, f: u32, c: u32, kt: u32, kf: u32, pt: u32, pf: u32, t0: u32, t_cnt: u32 };
const Im2ColPhaseArgs = extern struct { t: u32, f: u32, c: u32, nt: u32, nf: u32, t0: u32, t_cnt: u32, shift_t: i32, shift_f: i32 };
const ScatterPhaseArgs = extern struct { t_in: u32, f_in: u32, c: u32, st: u32, sf: u32, rt: u32, rf: u32, t0: u32, t_cnt: u32 };
const OutConvArgs = extern struct { t: u32, f: u32, c_in: u32 };

/// BF16 linear projection Y = X @ W^T (+ bias) (+ Y), selecting GEMV for M <= 8 and NAX GEMM for M > 8.
pub fn linearBf16(
    g: *Gpu,
    w: u64,
    x: u64,
    bias: ?u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
    ldx: usize,
    ldy: usize,
    add_res: bool,
) void {
    const b = bias orelse g.dummy;
    if (m <= 8) {
        g.go(.am_bf16_mv, .{ ceilDiv(n, 8), 1, 1 }, 256, &.{ w, x, b, y }, MvArgs{
            .rows = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .ldx = @intCast(ldx),
            .ldy = @intCast(ldy),
            .has_bias = @intFromBool(bias != null),
            .add_res = @intFromBool(add_res),
            .out_f32 = 0,
        });
    } else {
        g.go(.am_bf16_gemm, .{ ceilDiv(n, 128), ceilDiv(m, 64), 1 }, 128, &.{ x, w, b, y }, GemmArgs{
            .m = @intCast(m),
            .n = @intCast(n),
            .k = @intCast(k),
            .ldx = @intCast(ldx),
            .ldw = @intCast(k),
            .ldy = @intCast(ldy),
            .has_bias = @intFromBool(bias != null),
            .add_res = @intFromBool(add_res),
        });
    }
}

/// Full vocabulary BF16 -> FP32 logits projection for 1..8 rows.
pub fn logitsFull(g: *Gpu, w: u64, x: u64, y_f32: u64, m: usize, n: usize, k: usize) void {
    g.go(.am_bf16_mv, .{ ceilDiv(n, 8), 1, 1 }, 256, &.{ w, x, g.dummy, y_f32 }, MvArgs{
        .rows = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .ldx = @intCast(k),
        .ldy = @intCast(n),
        .has_bias = 0,
        .add_res = 0,
        .out_f32 = 1,
    });
}

/// Subset vocabulary BF16 -> FP32 logits projection over `indices[0..n-1]` for 1..8 rows.
pub fn logitsSubset(g: *Gpu, w: u64, x: u64, indices: u64, y_f32: u64, m: usize, n: usize, k: usize) void {
    g.go(.am_bf16_head_subset, .{ ceilDiv(n, 8), 1, 1 }, 256, &.{ w, x, indices, y_f32 }, HeadSubArgs{
        .rows = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .ldx = @intCast(k),
        .ldy = @intCast(n),
    });
}

/// High-accuracy FP32 NAX split-BF16 GEMM: Y = X @ W^T (+ bias) (+ Y).
pub fn gemmF32(
    g: *Gpu,
    x: u64,
    w: u64,
    bias: ?u64,
    y: u64,
    m: usize,
    n: usize,
    k: usize,
    ldx: usize,
    ldw: usize,
    ldy: usize,
    add_res: bool,
) void {
    const b = bias orelse g.dummy;
    g.go(.am_f32_gemm, .{ ceilDiv(n, 128), ceilDiv(m, 64), 1 }, 128, &.{ x, w, b, y }, GemmArgs{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .ldx = @intCast(ldx),
        .ldw = @intCast(ldw),
        .ldy = @intCast(ldy),
        .has_bias = @intFromBool(bias != null),
        .add_res = @intFromBool(add_res),
    });
}

pub fn embed(g: *Gpu, ids: u64, table: u64, out: u64, t: usize, d: usize) void {
    g.go(.am_embed, .{ t, 1, 1 }, 256, &.{ ids, table, out }, EmbedArgs{ .t = @intCast(t), .d = @intCast(d) });
}

pub fn rmsnorm(g: *Gpu, x: u64, res: ?u64, w: u64, y: u64, t: usize, d: usize, eps: f32) void {
    g.go(.am_rmsnorm, .{ t, 1, 1 }, 256, &.{ x, res orelse g.dummy, w, y }, RmsNormArgs{
        .t = @intCast(t),
        .d = @intCast(d),
        .add_res = @intFromBool(res != null),
        .eps = eps,
    });
}

pub fn loopBoundary(
    g: *Gpu,
    hidden: u64,
    proj_out: u64,
    scale: u64,
    decay: u64,
    initial_state: u64,
    write_buf: u64,
    t: usize,
    d: usize,
    pos0: usize,
    is_first: bool,
    orthoinj: bool,
    ortho_eps: f32,
) void {
    g.go(.am_loop_boundary, .{ t, 1, 1 }, 256, &.{ hidden, proj_out, scale, decay, initial_state, write_buf }, LoopArgs{
        .t = @intCast(t),
        .d = @intCast(d),
        .pos0 = @intCast(pos0),
        .is_first = @intFromBool(is_first),
        .orthoinj = @intFromBool(orthoinj),
        .ortho_eps = ortho_eps,
    });
}

pub fn conv1dSilu(g: *Gpu, qkv: u64, w: u64, state: u64, out: u64, t: usize, c: usize, use_state: bool) void {
    g.goThreads(.am_conv1d_silu, .{ c, 1, 1 }, .{ 256, 1, 1 }, &.{ qkv, w, state, out }, ConvArgs{
        .t = @intCast(t),
        .c = @intCast(c),
        .use_state = @intFromBool(use_state),
    });
}

pub fn gdnPrep(g: *Gpu, conv_out: u64, a_proj: u64, b_proj: u64, a_log: u64, dt_bias: u64, qk_norm: u64, gates: u64, t: usize, h: usize, d: usize) void {
    g.go(.am_gdn_prep, .{ t, h, 1 }, d, &.{ conv_out, a_proj, b_proj, a_log, dt_bias, qk_norm, gates }, GdnPrepArgs{
        .t = @intCast(t),
        .h = @intCast(h),
        .d = @intCast(d),
    });
}

pub fn gdnStep(g: *Gpu, qk_norm: u64, conv_out: u64, gates: u64, state: u64, out: u64, t: usize, h: usize, d: usize, use_state: bool) void {
    g.go(.am_gdn_step, .{ h, 1, 1 }, d, &.{ qk_norm, conv_out, gates, state, out }, GdnStepArgs{
        .t = @intCast(t),
        .h = @intCast(h),
        .d = @intCast(d),
        .use_state = @intFromBool(use_state),
    });
}

pub fn gatedNorm(g: *Gpu, o: u64, z: u64, w: u64, y: u64, t: usize, h: usize, d: usize, eps: f32) void {
    g.go(.am_gated_norm, .{ t, h, 1 }, d, &.{ o, z, w, y }, GatedNormArgs{
        .t = @intCast(t),
        .h = @intCast(h),
        .d = @intCast(d),
        .eps = eps,
    });
}

pub fn qkRopeGate(
    g: *Gpu,
    q_in: u64,
    k_in: u64,
    v_in: u64,
    q_norm_w: u64,
    k_norm_w: u64,
    q_out: u64,
    gate_out: u64,
    k_cache: u64,
    v_cache: u64,
    t: usize,
    h: usize,
    kvh: usize,
    d: usize,
    rot_dim: usize,
    pos0: usize,
    has_gate: bool,
    write_cache: bool,
    theta: f32,
    eps: f32,
) void {
    g.go(.am_qk_rope_gate, .{ t, h + kvh, 1 }, d, &.{ q_in, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache }, QkPrepArgs{
        .t = @intCast(t),
        .h = @intCast(h),
        .kvh = @intCast(kvh),
        .d = @intCast(d),
        .rot_dim = @intCast(rot_dim),
        .pos0 = @intCast(pos0),
        .has_gate = @intFromBool(has_gate),
        .write_cache = @intFromBool(write_cache),
        .theta = theta,
        .eps = eps,
    });
}

pub fn attention(
    g: *Gpu,
    q: u64,
    k: u64,
    v: u64,
    gate: ?u64,
    out: u64,
    t: usize,
    kv_len: usize,
    pos0: usize,
    h: usize,
    kvh: usize,
    d: usize,
    causal: bool,
) void {
    g.go(.am_attention, .{ t, h, 1 }, d, &.{ q, k, v, gate orelse g.dummy, out }, AttnArgs{
        .t = @intCast(t),
        .kv_len = @intCast(kv_len),
        .pos0 = @intCast(pos0),
        .h = @intCast(h),
        .kvh = @intCast(kvh),
        .d = @intCast(d),
        .causal = @intFromBool(causal),
        .has_gate = @intFromBool(gate != null),
    });
}

pub fn swiglu(g: *Gpu, gate: u64, up: u64, out: u64, n: usize) void {
    g.goThreads(.am_swiglu, .{ n, 1, 1 }, .{ 256, 1, 1 }, &.{ gate, up, out }, UnaryArgs{ .n = @intCast(n) });
}

pub fn addBf16(g: *Gpu, dst: u64, src: u64, n: usize) void {
    g.goThreads(.am_add_bf16, .{ n, 1, 1 }, .{ 256, 1, 1 }, &.{ dst, src }, UnaryArgs{ .n = @intCast(n) });
}

pub fn reverseRows(g: *Gpu, src: u64, dst: u64, t: usize, d: usize) void {
    g.goThreads(.am_reverse_rows, .{ d, t, 1 }, .{ 64, 4, 1 }, &.{ src, dst }, ReverseArgs{ .t = @intCast(t), .d = @intCast(d) });
}

pub fn ditRefiner(
    g: *Gpu,
    q: u64,
    k: u64,
    v: u64,
    mixed: u64,
    audio_len: usize,
    audio_start: usize,
    h: usize,
    d: usize,
    q_stride: usize,
    reverse_q: bool,
    total_rows: usize,
    scale: f32,
) void {
    g.go(.am_dit_refiner, .{ audio_len, h, 1 }, d, &.{ q, k, v, mixed }, RefinerArgs{
        .audio_len = @intCast(audio_len),
        .audio_start = @intCast(audio_start),
        .h = @intCast(h),
        .d = @intCast(d),
        .q_stride = @intCast(q_stride),
        .reverse_q = @intFromBool(reverse_q),
        .total_rows = @intCast(total_rows),
        .scale = scale,
    });
}

pub fn ditTimeSin(g: *Gpu, out: u64, t: f32) void {
    g.goThreads(.am_dit_time_sin, .{ 128, 1, 1 }, .{ 128, 1, 1 }, &.{out}, SinTimeArgs{ .t = t });
}

pub fn siluBf16(g: *Gpu, x: u64, n: usize) void {
    g.goThreads(.am_silu_bf16, .{ n, 1, 1 }, .{ 256, 1, 1 }, &.{x}, UnaryArgs{ .n = @intCast(n) });
}

pub fn ditPack(g: *Gpu, prompt_h: u64, lyric_h: u64, vocal: u64, time_h: u64, audio_static: u64, audio_dyn: u64, packed_out: u64, lp: usize, ll: usize, la: usize, d: usize) void {
    g.goThreads(.am_dit_pack, .{ d, lp + ll + 2 + la, 1 }, .{ 64, 4, 1 }, &.{ prompt_h, lyric_h, vocal, time_h, audio_static, audio_dyn, packed_out }, PackDitArgs{
        .lp = @intCast(lp),
        .ll = @intCast(ll),
        .la = @intCast(la),
        .d = @intCast(d),
    });
}

pub fn ditCat4Static(g: *Gpu, src_emb: u64, mask_tbl: u64, time_tbl: u64, mask_ids: u64, time_ids: u64, out4: u64, la: usize, d: usize) void {
    g.goThreads(.am_dit_cat4_static, .{ d, la, 1 }, .{ 64, 4, 1 }, &.{ src_emb, mask_tbl, time_tbl, mask_ids, time_ids, out4 }, Cat4Args{
        .la = @intCast(la),
        .d = @intCast(d),
    });
}

pub fn copyTap(g: *Gpu, src: u64, dst: u64, t: usize, d: usize, slot: usize, n_slots: usize) void {
    g.goThreads(.am_copy_tap, .{ d, t, 1 }, .{ 64, 4, 1 }, &.{ src, dst }, CopyTapArgs{
        .t = @intCast(t),
        .d = @intCast(d),
        .slot = @intCast(slot),
        .n_slots = @intCast(n_slots),
    });
}

pub fn dsparkMarkov(g: *Gpu, w1: u64, w2: u64, indices: ?u64, logits: u64, n: usize, rank: usize, prev_tok: u32) void {
    g.goThreads(.am_dspark_markov, .{ n, 1, 1 }, .{ 256, 1, 1 }, &.{ w1, w2, indices orelse g.dummy, logits }, MarkovArgs{
        .n = @intCast(n),
        .rank = @intCast(rank),
        .prev_tok = prev_tok,
        .use_subset = @intFromBool(indices != null),
    });
}

pub fn snake1d(g: *Gpu, x: u64, alpha: u64, inv_beta: u64, y: u64, t: usize, c: usize) void {
    g.goThreads(.am_snake1d, .{ t * c, 1, 1 }, .{ 256, 1, 1 }, &.{ x, alpha, inv_beta, y }, Snake1dArgs{ .t = @intCast(t), .c = @intCast(c) });
}

pub fn snake2d(g: *Gpu, x: u64, alpha: u64, inv_beta: u64, y: u64, t: usize, f: usize, c: usize) void {
    g.goThreads(.am_snake2d, .{ t * f * c, 1, 1 }, .{ 256, 1, 1 }, &.{ x, alpha, inv_beta, y }, Snake2dArgs{ .t = @intCast(t), .f = @intCast(f), .c = @intCast(c) });
}

pub fn bottleneckTo2d(g: *Gpu, in: u64, out: u64, t: usize, c: usize, f: usize) void {
    g.goThreads(.am_bottleneck_to_2d, .{ t * f * c, 1, 1 }, .{ 256, 1, 1 }, &.{ in, out }, ReshapeBnArgs{ .t = @intCast(t), .c = @intCast(c), .f = @intCast(f) });
}

pub fn splitStereo(g: *Gpu, in: u64, out: u64, t: usize, f: usize, c: usize, side: u32) void {
    g.goThreads(.am_split_stereo, .{ t * f * c, 1, 1 }, .{ 256, 1, 1 }, &.{ in, out }, SplitStereoArgs{ .t = @intCast(t), .f = @intCast(f), .c = @intCast(c), .side = side });
}

pub fn im2col2d(g: *Gpu, x: u64, col: u64, t: usize, f: usize, c: usize, kt: usize, kf: usize, pt: usize, pf: usize, t0: usize, t_cnt: usize) void {
    const total = t_cnt * f * kt * kf * c;
    g.goThreads(.am_im2col_2d, .{ total, 1, 1 }, .{ 256, 1, 1 }, &.{ x, col }, Im2ColArgs{
        .t = @intCast(t),
        .f = @intCast(f),
        .c = @intCast(c),
        .kt = @intCast(kt),
        .kf = @intCast(kf),
        .pt = @intCast(pt),
        .pf = @intCast(pf),
        .t0 = @intCast(t0),
        .t_cnt = @intCast(t_cnt),
    });
}

pub fn im2colPhase(g: *Gpu, x: u64, col: u64, t: usize, f: usize, c: usize, nt: usize, nf: usize, t0: usize, t_cnt: usize, shift_t: i32, shift_f: i32) void {
    const total = t_cnt * f * nt * nf * c;
    g.goThreads(.am_im2col_phase, .{ total, 1, 1 }, .{ 256, 1, 1 }, &.{ x, col }, Im2ColPhaseArgs{
        .t = @intCast(t),
        .f = @intCast(f),
        .c = @intCast(c),
        .nt = @intCast(nt),
        .nf = @intCast(nf),
        .t0 = @intCast(t0),
        .t_cnt = @intCast(t_cnt),
        .shift_t = shift_t,
        .shift_f = shift_f,
    });
}

pub fn scatterPhase(g: *Gpu, phase_out: u64, shortcut: u64, bias: u64, dst: u64, t_in: usize, f_in: usize, c: usize, st: usize, sf: usize, rt: usize, rf: usize, t0: usize, t_cnt: usize) void {
    const total = t_cnt * f_in * c;
    g.goThreads(.am_scatter_phase, .{ total, 1, 1 }, .{ 256, 1, 1 }, &.{ phase_out, shortcut, bias, dst }, ScatterPhaseArgs{
        .t_in = @intCast(t_in),
        .f_in = @intCast(f_in),
        .c = @intCast(c),
        .st = @intCast(st),
        .sf = @intCast(sf),
        .rt = @intCast(rt),
        .rf = @intCast(rf),
        .t0 = @intCast(t0),
        .t_cnt = @intCast(t_cnt),
    });
}

pub fn outputConv7x7(g: *Gpu, x: u64, w: u64, bias: u64, y: u64, t: usize, f: usize, c_in: usize) void {
    g.goThreads(.am_output_conv7x7, .{ f, t, 1 }, .{ 32, 8, 1 }, &.{ x, w, bias, y }, OutConvArgs{
        .t = @intCast(t),
        .f = @intCast(f),
        .c_in = @intCast(c_in),
    });
}
