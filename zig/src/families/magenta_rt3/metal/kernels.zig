//! Typed Metal kernel launchers for Magenta RealTime 3 Depthformer and SpectroStream codec.
const std = @import("std");
const gpu = @import("gpu.zig");

const Gpu = gpu.Gpu;

fn u(x: usize) u32 {
    return @intCast(x);
}

pub const GemvFlags = struct {
    bias: bool = false,
    gelu: bool = false,
    f32out: bool = false,

    pub fn bits(self: GemvFlags) u32 {
        return @as(u32, @intFromBool(self.bias)) |
            (@as(u32, @intFromBool(self.gelu)) << 1) |
            (@as(u32, @intFromBool(self.f32out)) << 2);
    }
};

/// BF16 matvec y[n] = x . W[row_off + n] (+ bias), 1 col/simdgroup (4 cols/TG), K % 8 == 0.
pub fn gemv(g: *Gpu, w: u64, x: u64, bias: u64, y: u64, k: usize, n: usize, row_off: usize, flags: GemvFlags) void {
    const A = extern struct { K: u32, N: u32, row_off: u32, flags: u32 };
    const b = if (flags.bias) bias else w;
    g.go(.mrt3_gemv_bf16, .{ (n + 3) / 4, 1, 1 }, 128, &.{ w, x, b, y }, A{ .K = u(k), .N = u(n), .row_off = u(row_off), .flags = flags.bits() });
}

pub fn rmsNorm(g: *Gpu, x: u64, scale: u64, y: u64, dim: usize, eps: f32) void {
    const A = extern struct { D: u32, eps: f32 };
    g.go(.mrt3_rmsnorm_bf16, .{ 1, 1, 1 }, 256, &.{ x, scale, y }, A{ .D = u(dim), .eps = eps });
}

pub fn postNormAdd(g: *Gpu, res: u64, sub: u64, scale: u64, dim: usize, eps: f32) void {
    const A = extern struct { D: u32, eps: f32 };
    g.go(.mrt3_post_norm_add_bf16, .{ 1, 1, 1 }, 256, &.{ res, sub, scale }, A{ .D = u(dim), .eps = eps });
}

pub fn layerNormF32(g: *Gpu, x: u64, scale: u64, bias: u64, y: u64, dim: usize, eps: f32) void {
    const A = extern struct { D: u32, eps: f32 };
    g.go(.mrt3_layernorm_f32, .{ 1, 1, 1 }, 256, &.{ x, scale, bias, y }, A{ .D = u(dim), .eps = eps });
}

pub fn embedReduce(g: *Gpu, ids: u64, table: u64, out: u64, dim: usize, count: usize, scale: f32) void {
    const A = extern struct { D: u32, count: u32, scale: f32 };
    g.goThreads(.mrt3_embed_reduce, .{ dim, 1, 1 }, .{ @min(dim, 256), 1, 1 }, &.{ ids, table, out }, A{ .D = u(dim), .count = u(count), .scale = scale });
}

pub fn embedOne(g: *Gpu, ids: u64, table: u64, out: u64, dim: usize, slot: usize, scale: f32) void {
    const A = extern struct { D: u32, slot: u32, scale: f32 };
    g.goThreads(.mrt3_embed_one, .{ dim, 1, 1 }, .{ @min(dim, 256), 1, 1 }, &.{ ids, table, out }, A{ .D = u(dim), .slot = u(slot), .scale = scale });
}

pub fn branchMean(g: *Gpu, a: u64, b: u64, out: u64, dim: usize) void {
    g.goThreads(.mrt3_branch_mean_bf16, .{ dim, 1, 1 }, .{ @min(dim, 256), 1, 1 }, &.{ a, b, out }, u(dim));
}

pub fn copyU32(g: *Gpu, src: u64, dst: u64, count: usize) void {
    g.goThreads(.mrt3_copy_u32, .{ count, 1, 1 }, .{ @min(count, 64), 1, 1 }, &.{ src, dst }, u(count));
}

pub const RopeMode = enum(u32) { self_qkv = 0, cross_q = 1, cross_kv = 2 };

pub fn ropeKvWrite(
    g: *Gpu,
    q_in: u64,
    k_in: u64,
    v_in: u64,
    q_out: u64,
    k_cache: u64,
    v_cache: u64,
    num_heads: usize,
    head_dim: usize,
    window: usize,
    pos: usize,
    mode: RopeMode,
    theta: f32,
) void {
    const A = extern struct { num_heads: u32, head_dim: u32, window: u32, pos: u32, mode: u32, theta: f32 };
    g.go(.mrt3_rope_kv_write, .{ num_heads, 1, 1 }, head_dim, &.{ q_in, k_in, v_in, q_out, k_cache, v_cache }, A{
        .num_heads = u(num_heads),
        .head_dim = u(head_dim),
        .window = u(window),
        .pos = u(pos),
        .mode = @backingInt(mode),
        .theta = theta,
    });
}

pub fn localAttn(
    g: *Gpu,
    q: u64,
    k_cache: u64,
    v_cache: u64,
    sinks: ?u64,
    out: u64,
    num_heads: usize,
    head_dim: usize,
    window: usize,
    step: usize,
    dad_rate: f32,
    dad_alpha: f32,
) void {
    const A = extern struct { num_heads: u32, head_dim: u32, window: u32, step: u32, has_sink: u32, dad_rate: f32, dad_alpha: f32, scale: f32 };
    const sink_buf = sinks orelse q;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    g.go(.mrt3_local_attn_bf16, .{ num_heads, 1, 1 }, head_dim, &.{ q, k_cache, v_cache, sink_buf, out }, A{
        .num_heads = u(num_heads),
        .head_dim = u(head_dim),
        .window = u(window),
        .step = u(step),
        .has_sink = @intFromBool(sinks != null),
        .dad_rate = dad_rate,
        .dad_alpha = dad_alpha,
        .scale = scale,
    });
}

pub fn sampleRvq(
    g: *Gpu,
    logits: u64,
    out_codes: u64,
    out_ids: u64,
    vocab: usize,
    rvq_index: usize,
    reserved: usize,
    top_k: u32,
    temperature: f32,
    softcap: f32,
    forced_code: i32,
    seed: u64,
) void {
    const A = extern struct { vocab: u32, rvq_index: u32, reserved: u32, top_k: u32, temperature: f32, softcap: f32, forced_code: i32, pad: u32 = 0, seed: u64 };
    g.go(.mrt3_sample_rvq, .{ 1, 1, 1 }, 256, &.{ logits, out_codes, out_ids }, A{
        .vocab = u(vocab),
        .rvq_index = u(rvq_index),
        .reserved = u(reserved),
        .top_k = top_k,
        .temperature = temperature,
        .softcap = softcap,
        .forced_code = forced_code,
        .seed = seed,
    });
}

pub const Conv2dSpec = struct {
    t_in: usize,
    t_out: usize,
    f_in: usize,
    f_out: usize,
    c_in: usize,
    c_out: usize,
    kt: usize,
    kf: usize,
    st: usize,
    sf: usize,
    pad_f: usize,
    hist_len: usize,
    pre_elu: bool = false,
    add_res: bool = false,
};

pub fn conv2dCausal(g: *Gpu, x: u64, hist: u64, w: u64, b: u64, y: u64, s: Conv2dSpec) void {
    const A = extern struct { T_in: u32, T_out: u32, F_in: u32, F_out: u32, C_in: u32, C_out: u32, kt: u32, kf: u32, st: u32, sf: u32, pad_f: u32, hist_len: u32, pre_elu: u32, add_res: u32 };
    g.go(.mrt3_conv2d_causal_f32, .{ (s.c_out + 3) / 4, s.f_out, s.t_out }, 128, &.{ x, hist, w, b, y }, A{
        .T_in = u(s.t_in),
        .T_out = u(s.t_out),
        .F_in = u(s.f_in),
        .F_out = u(s.f_out),
        .C_in = u(s.c_in),
        .C_out = u(s.c_out),
        .kt = u(s.kt),
        .kf = u(s.kf),
        .st = u(s.st),
        .sf = u(s.sf),
        .pad_f = u(s.pad_f),
        .hist_len = u(s.hist_len),
        .pre_elu = @intFromBool(s.pre_elu),
        .add_res = @intFromBool(s.add_res),
    });
}

pub fn conv2dTranspose(g: *Gpu, x: u64, hist: u64, w: u64, b: u64, y: u64, s: Conv2dSpec) void {
    const A = extern struct { T_in: u32, T_out: u32, F_in: u32, F_out: u32, C_in: u32, C_out: u32, kt: u32, kf: u32, st: u32, sf: u32, pad_f: u32, hist_len: u32, pre_elu: u32, add_res: u32 };
    g.go(.mrt3_conv2d_transpose_f32, .{ (s.c_out + 3) / 4, s.f_out, s.t_out }, 128, &.{ x, hist, w, b, y }, A{
        .T_in = u(s.t_in),
        .T_out = u(s.t_out),
        .F_in = u(s.f_in),
        .F_out = u(s.f_out),
        .C_in = u(s.c_in),
        .C_out = u(s.c_out),
        .kt = u(s.kt),
        .kf = u(s.kf),
        .st = u(s.st),
        .sf = u(s.sf),
        .pad_f = u(s.pad_f),
        .hist_len = u(s.hist_len),
        .pre_elu = @intFromBool(s.pre_elu),
        .add_res = @intFromBool(s.add_res),
    });
}

pub fn shiftHist(g: *Gpu, hist: u64, x: u64, hist_len: usize, t_in: usize, stride_elems: usize) void {
    if (hist_len == 0) return;
    const A = extern struct { hist_len: u32, T_in: u32, stride_elems: u32 };
    g.goThreads(.mrt3_shift_hist_f32, .{ stride_elems, 1, 1 }, .{ @min(stride_elems, 256), 1, 1 }, &.{ hist, x }, A{
        .hist_len = u(hist_len),
        .T_in = u(t_in),
        .stride_elems = u(stride_elems),
    });
}

pub fn shortcutDown(g: *Gpu, x: u64, w: ?u64, b: ?u64, y: u64, t_in: usize, t_out: usize, f_in: usize, f_out: usize, c_in: usize, c_out: usize, st: usize, sf: usize) void {
    const A = extern struct { T_in: u32, T_out: u32, F_in: u32, F_out: u32, C_in: u32, C_out: u32, st: u32, sf: u32, has_proj: u32 };
    const tg_x: usize = @min(c_out, 32);
    const tg_y: usize = @min(f_out, @max(@as(usize, 1), 256 / tg_x));
    g.goThreads(.mrt3_shortcut_down_f32, .{ c_out, f_out, t_out }, .{ tg_x, tg_y, 1 }, &.{ x, w orelse x, b orelse x, y }, A{
        .T_in = u(t_in),
        .T_out = u(t_out),
        .F_in = u(f_in),
        .F_out = u(f_out),
        .C_in = u(c_in),
        .C_out = u(c_out),
        .st = u(st),
        .sf = u(sf),
        .has_proj = @intFromBool(w != null),
    });
}

pub fn shortcutUp(g: *Gpu, x: u64, w: ?u64, b: ?u64, y: u64, t_in: usize, t_out: usize, f_in: usize, f_out: usize, c_in: usize, c_out: usize, st: usize, sf: usize) void {
    const A = extern struct { T_in: u32, T_out: u32, F_in: u32, F_out: u32, C_in: u32, C_out: u32, st: u32, sf: u32, has_proj: u32 };
    const tg_x: usize = @min(c_out, 32);
    const tg_y: usize = @min(f_out, @max(@as(usize, 1), 256 / tg_x));
    g.goThreads(.mrt3_shortcut_up_f32, .{ c_out, f_out, t_out }, .{ tg_x, tg_y, 1 }, &.{ x, w orelse x, b orelse x, y }, A{
        .T_in = u(t_in),
        .T_out = u(t_out),
        .F_in = u(f_in),
        .F_out = u(f_out),
        .C_in = u(c_in),
        .C_out = u(c_out),
        .st = u(st),
        .sf = u(sf),
        .has_proj = @intFromBool(w != null),
    });
}

pub fn stereoConcat(g: *Gpu, g0: u64, g1: u64, dst: u64, rows: usize, half_c: usize) void {
    const A = extern struct { rows: u32, half_c: u32 };
    const tg_x: usize = @min(half_c, 32);
    const tg_y: usize = @min(rows, @max(@as(usize, 1), 256 / tg_x));
    g.goThreads(.mrt3_stereo_concat_f32, .{ half_c, rows, 1 }, .{ tg_x, tg_y, 1 }, &.{ g0, g1, dst }, A{ .rows = u(rows), .half_c = u(half_c) });
}

pub fn stereoSplit(g: *Gpu, src: u64, g0: u64, g1: u64, rows: usize, half_c: usize) void {
    const A = extern struct { rows: u32, half_c: u32 };
    const tg_x: usize = @min(half_c, 32);
    const tg_y: usize = @min(rows, @max(@as(usize, 1), 256 / tg_x));
    g.goThreads(.mrt3_stereo_split_f32, .{ half_c, rows, 1 }, .{ tg_x, tg_y, 1 }, &.{ src, g0, g1 }, A{ .rows = u(rows), .half_c = u(half_c) });
}

pub fn rvqDecode(g: *Gpu, codes: u64, table: u64, out: u64, num_levels: usize, codebook_size: usize, dim: usize) void {
    const A = extern struct { num_levels: u32, codebook_size: u32, dim: u32 };
    g.goThreads(.mrt3_rvq_decode_f32, .{ dim, 1, 1 }, .{ @min(dim, 256), 1, 1 }, &.{ codes, table, out }, A{
        .num_levels = u(num_levels),
        .codebook_size = u(codebook_size),
        .dim = u(dim),
    });
}

pub fn rvqEncode(g: *Gpu, latent: u64, table: u64, out_codes: u64, num_levels: usize, codebook_size: usize, dim: usize) void {
    const A = extern struct { num_levels: u32, codebook_size: u32, dim: u32 };
    g.go(.mrt3_rvq_encode_f32, .{ 1, 1, 1 }, 256, &.{ latent, table, out_codes }, A{
        .num_levels = u(num_levels),
        .codebook_size = u(codebook_size),
        .dim = u(dim),
    });
}
