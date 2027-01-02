//! GLM-5.3-Flash's KDA block on CUDA, a rank's share of the Python family's kda_block: projection, chain, o_proj.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");
const kda = cuda.kda;
const b16 = @import("cuda_b16.zig");
const prof = @import("cuda_prof.zig");
const l2pf = @import("cuda_l2pf.zig");
const projection = @import("cuda_proj.zig");

/// The input projection [q | k | v | f_a | g_a | b] [3 heads 128 + 256 + heads][dims]: one bf16 stack, or split.
pub const In = union(enum) {
    exl3_split: struct { qkv: cuda.exl3.Weight, rest: u64 },
    exl3_split3: struct { q: cuda.exl3.Weight, k: cuda.exl3.Weight, v: cuda.exl3.Weight, rest: u64 },
    bf16: u64,
    split: struct { qkv: cuda.qmmf.Weight, rest: u64 }, // MXFP8 [q | k | v] for the lane (FP4-Local's), bf16 the rest
    tfq3_split: struct { q: cuda.tfq3.DenseWeight, k: cuda.tfq3.DenseWeight, v: cuda.tfq3.DenseWeight, rest: u64 },
    tfq5_split: struct { q: cuda.tfq5.DenseWeight, k: cuda.tfq5.DenseWeight, v: cuda.tfq5.DenseWeight, rest: u64 },
};

/// One KDA layer, `heads` heads: its input projection, f_b, g_b, o (bf16 or MXFP8), the chain's taps and norm.
pub const Layer = struct {
    proj: In,
    fb: u64,
    gb: u64,
    o: projection.Proj,
    conv_w: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    eps: f32,
    lower: f32,
    heads: usize,
    dims: usize,

    pub fn width(l: Layer) usize {
        return 3 * l.heads * kda.dk + 2 * kda.dk + l.heads;
    }

    /// The width the input stack's rows actually carry: eight-aligned, its own or TF_GLM_KDA_PAD's common one.
    pub fn matWidth(l: Layer) usize {
        return rowWidth(l.heads);
    }

    /// glm_mm reads the input stack and its two views: an even stack, or a padded one under TF_GLM_KDA_PAD=1.
    pub fn tiledInput(l: Layer) bool {
        return l.width() % 8 == 0 or (tile_pad and l.matWidth() % 8 == 0);
    }
};

/// This rank's eight-aligned row width, set once at load (Engine.open); 0: each stack's own width.
pub var pad_to: usize = 0;

/// TF_GLM_KDA_PAD=1: a stack padded to the common width, tiled for glm_mm (its sums); unset, row-major bf16.
pub var tile_pad: bool = false;

/// The pad width for `kda_heads` split over `world` ranks: the widest rank's row, rounded up to eight columns.
pub fn padWidth(kda_heads: usize, world: usize) usize {
    const heads = (kda_heads + world - 1) / world;
    return std.mem.alignForward(usize, 3 * heads * kda.dk + 2 * kda.dk + heads, 8);
}

/// A rank's own row width rounded up to eight columns (16-byte rows): what its stack is padded to unless tiled.
pub fn alignedWidth(own_heads: usize) usize {
    return std.mem.alignForward(usize, 3 * own_heads * kda.dk + 2 * kda.dk + own_heads, 8);
}

/// The fused input's row width on a rank of `own_heads` heads: pad_to once the engine has set it.
pub fn rowWidth(own_heads: usize) usize {
    if (pad_to != 0) return pad_to;
    return 3 * own_heads * kda.dk + 2 * kda.dk + own_heads;
}

/// The block's scratch for `rows` rows: projection, decay and gate rows, chain saves, B16 partials, a split's tmp.
pub const Scratch = struct { p: u64, ka: u64, kg: u64, saves: kda.Saves, wide: kda.Wide, mm_part: u64, tmp: u64 = 0 };

/// forward.kda_block: out [rows][dims] fp32 partial; `wide`: three-kernel chain; `prompt`: commits the conv window.
pub fn block(set: glue.Set, ks: *const kda.Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, conv_state: u64, state_in: u64, wide: bool, prompt: bool, out: u64) !void {
    try body(set, ks, stream, l, s, x, x_stride, rows, conv_state, state_in, wide, prompt);
    try fill(set, stream, l, s, 0, rows, out);
}

/// forward.out_proj's fill for the KDA block: o_proj of rows lo..hi (s.saves.out) into out [hi - lo][dims] fp32.
pub fn fill(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    const n = l.heads * kda.dk;
    try projection.matmul(set, stream, l.o, s.saves.out + lo * n * 2, n, out, s.mm_part, hi - lo, l.dims, n, true);
}

/// The block up to its out_proj: the projections, the chain, and a prompt chunk's conv window commit.
pub fn body(set: glue.Set, ks: *const kda.Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, conv_state: u64, state_in: u64, wide: bool, prompt: bool) !void {
    return bodyProfile(set, ks, stream, l, s, x, x_stride, rows, conv_state, state_in, wide, prompt, null, null);
}

pub fn bodyProfile(set: glue.Set, ks: *const kda.Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, conv_state: u64, state_in: u64, wide: bool, prompt: bool, profile: ?*prof.Prof, o_site: ?l2pf.At) !void {
    var stamp = prof.span(profile, stream, .projections);
    try project(set, stream, l, s, x, x_stride, rows);
    stamp.end();
    if (o_site) |at| try at.fork(stream); // TF_GLM_L2PF: o read into L2 while the chain runs
    stamp = prof.span(profile, stream, .kda);
    defer stamp.end();
    try chainRows(ks, stream, l, s, rows, conv_state, state_in, wide);
    if (prompt) try glue.convShift(set, stream, conv_state, s.p, rows, rows * l.matWidth(), l.matWidth(), 1, 3 * l.heads * kda.dk);
}

/// The projections of `rows` rows into s.p, s.ka (decay) and s.kg (gate), row by row so segments share one call.
pub fn project(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize) !void {
    var selected = set;
    if (!l.tiledInput()) selected.mm = null;
    const n = l.heads * kda.dk;
    const w = l.matWidth();
    const fa = 3 * n;
    switch (l.proj) {
        .bf16 => |p| try b16.matmul(selected, stream, x, x_stride, p, s.p, s.mm_part, rows, w, l.dims, false),
        .exl3_split => |sp| {
            const r = set.mul1 orelse return error.FormatNotLoaded;
            try r.run(stream, sp.qkv, x, x_stride, s.p, w, rows, false, set.prompt);
            const one = rows == 1;
            try b16.matmul(selected, stream, x, x_stride, sp.rest, if (one) s.p + fa * 2 else s.tmp, s.mm_part, rows, w - fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, w - fa, s.p + fa * 2, w, rows);
        },
        .exl3_split3 => |sp| {
            const r = set.mul1 orelse return error.FormatNotLoaded;
            try r.run(stream, sp.q, x, x_stride, s.p, w, rows, false, set.prompt);
            try r.run(stream, sp.k, x, x_stride, s.p + n * 2, w, rows, false, set.prompt);
            try r.run(stream, sp.v, x, x_stride, s.p + 2 * n * 2, w, rows, false, set.prompt);
            const one = rows == 1;
            try b16.matmul(selected, stream, x, x_stride, sp.rest, if (one) s.p + fa * 2 else s.tmp, s.mm_part, rows, w - fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, w - fa, s.p + fa * 2, w, rows);
        },
        .split => |sp| { // each part on its own kernel into its columns of s.p: one row straight there, more through tmp
            // cc-defer: two row copies a window; an output row stride on the lane and glm_mm if a profile flags them
            const one = rows == 1;
            try projection.matmul(set, stream, .{ .mxfp8 = sp.qkv }, x, x_stride, if (one) s.p else s.tmp, s.mm_part, rows, fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, fa, s.p, w, rows);
            // the bf16 rest (2 * dk + heads wide) tiles with the stack, or stays row-major with it when uneven
            try b16.matmul(selected, stream, x, x_stride, sp.rest, if (one) s.p + fa * 2 else s.tmp, s.mm_part, rows, w - fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, w - fa, s.p + fa * 2, w, rows);
        },
        .tfq3_split => |sp| {
            const tk = set.tfq3 orelse return error.FormatNotLoaded;
            const one = rows == 1;
            if (set.tfq3_grouped) {
                const outs = [_]cuda.tfq3.DenseOut{
                    .{ .w = sp.q, .out = s.p, .ldo = w },
                    .{ .w = sp.k, .out = s.p + n * 2, .ldo = w },
                    .{ .w = sp.v, .out = s.p + 2 * n * 2, .ldo = w },
                };
                if (set.prompt and rows > 16) try tk.densePromptMany(stream, &outs, x, x_stride, rows) else try tk.denseMany(stream, &outs, x, x_stride, rows);
            } else if (set.prompt and rows > 16) {
                try tk.densePrompt(stream, sp.q, x, x_stride, s.p, w, rows, false);
                try tk.densePrompt(stream, sp.k, x, x_stride, s.p + n * 2, w, rows, false);
                try tk.densePrompt(stream, sp.v, x, x_stride, s.p + 2 * n * 2, w, rows, false);
            } else {
                try tk.dense(stream, sp.q, x, x_stride, s.p, w, rows, false);
                try tk.dense(stream, sp.k, x, x_stride, s.p + n * 2, w, rows, false);
                try tk.dense(stream, sp.v, x, x_stride, s.p + 2 * n * 2, w, rows, false);
            }
            try b16.matmul(selected, stream, x, x_stride, sp.rest, if (one) s.p + fa * 2 else s.tmp, s.mm_part, rows, w - fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, w - fa, s.p + fa * 2, w, rows);
        },
        .tfq5_split => |sp| {
            const tk = set.tfq5 orelse return error.FormatNotLoaded;
            const one = rows == 1;
            try tk.dense(stream, sp.q, x, x_stride, s.p, w, rows, false, false, set.tfq5_prefill);
            try tk.dense(stream, sp.k, x, x_stride, s.p + n * 2, w, rows, false, false, set.tfq5_prefill);
            try tk.dense(stream, sp.v, x, x_stride, s.p + 2 * n * 2, w, rows, false, false, set.tfq5_prefill);
            try b16.matmul(selected, stream, x, x_stride, sp.rest, if (one) s.p + fa * 2 else s.tmp, s.mm_part, rows, w - fa, l.dims, false);
            if (!one) try columns(set, stream, s.tmp, w - fa, s.p + fa * 2, w, rows);
        },
    }
    try b16.matmul(selected, stream, s.p + fa * 2, w, l.fb, s.ka, s.mm_part, rows, n, kda.dk, false);
    try b16.matmul(selected, stream, s.p + (fa + kda.dk) * 2, w, l.gb, s.kg, s.mm_part, rows, n, kda.dk, false);
}

/// `rows` rows of `cols` bf16 packed at `src` into `dst`, rows `stride` apart (tf_glm_copy_rows).
fn columns(set: glue.Set, stream: cuda.Stream, src: u64, cols: usize, dst: u64, stride: usize, rows: usize) !void {
    const f = set.copy_rows orelse return error.FormatNotLoaded;
    var a: cuda.Args = .{};
    a.add(src);
    a.add(@as(c_longlong, @intCast(cols * 2)));
    a.add(dst);
    a.add(@as(c_longlong, @intCast(stride * 2)));
    a.add(@as(c_int, @intCast(rows)));
    a.add(@as(c_int, @intCast(cols * 2)));
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast((rows * cols * 2 + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
}

/// The chain over `rows` projected rows (s.p, s.ka, s.kg) on one sequence's conv window and recurrent state.
pub fn chainRows(ks: *const kda.Kernels, stream: cuda.Stream, l: Layer, s: Scratch, rows: usize, conv_state: u64, state_in: u64, wide: bool) !void {
    const n = l.heads * kda.dk;
    const fa = 3 * n;
    const c: kda.Chain = .{ .p = s.p, .p_stride = l.matWidth(), .b_off = fa + 2 * kda.dk, .a = s.ka, .a_stride = n, .g = s.kg, .g_stride = n, .conv_state = conv_state, .conv_w = l.conv_w, .state_in = state_in, .a_log = l.a_log, .dt_bias = l.dt_bias, .norm_w = l.norm_w, .eps = l.eps, .lower = l.lower, .heads = l.heads };
    try kda.chain(ks, stream, c, rows, s.saves, if (wide or rows >= kda.wide_rows) s.wide else null);
}

test {
    _ = @import("cuda_kda_tp3_test.zig");
    _ = @import("cuda_kda_fitq_test.zig");
}
