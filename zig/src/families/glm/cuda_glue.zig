//! GLM-5.3-Flash's glue on CUDA: the Python family's cuda/glue.py on glm_glue.cu, whose kernels keep Triton's bytes.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const mm_mod = @import("cuda_mm.zig");
const index_mod = @import("cuda_index.zig");

/// The MLA launch choices read once at load: TF_GLM_OVN_MLA_FUSEMERGE's fused chunk and merge, default off.
pub const Mla = struct {
    fuse_rows: usize = 0, // attention launches of this many rows or more, 32-head blocks: chunks and merge in one
    skip: bool = false, // chunk launches stop at the chunk's last live key tile

    /// TF_GLM_OVN_MLA_FUSEMERGE: unset/0 off; 1..prompt_rows fuses from prompt rows, larger N from N rows.
    pub fn read() !Mla {
        return from(try @import("sys").environment.read(u64, fuse_switch, 0));
    }

    /// The choices for one setting: `fuse_rows` is the row count a launch fuses from, as dispatch sees it.
    pub fn from(fuse: u64) Mla {
        return .{ .fuse_rows = if (fuse == 0) 0 else @intCast(@max(fuse, @import("cuda_latent.zig").prompt_rows)), .skip = fuse != 0 };
    }

    /// Whether a knob whose kernels sit in glm_glue is set (MLA_FUSEMERGE).
    pub fn wanted() bool {
        return ((@import("sys").environment.read(u64, fuse_switch, 0) catch 0) != 0);
    }
};

/// TF_GLM_OVN_MLA_FUSEMERGE, read once at load: 0 keeps today's chunk programs and merge.
pub const fuse_switch: [:0]const u8 = "TF_GLM_OVN_MLA_FUSEMERGE";

/// What the forward's kernels launch from: our glue's, glm_mm's when tiled, qlinear's lane for FP8 kinds, copy_rows.
pub const Set = struct {
    glue: *const Kernels,
    index: ?*const index_mod.Kernels = null,
    mm: ?*const mm_mod.Kernels = null,
    packs: ?*const mm_mod.Packed = null,
    prompt: bool = false,
    linear: cuda.qlinear.Linear = .{},
    copy_rows: ?cuda.Function = null,
    mul1: ?*const @import("cuda_mul1.zig").Runtime = null,
    /// A decode window's DSA select on many CTAs (cuda_sparse.decodeSelect; TF_GLM_DSEL, default on).
    dsel: bool = false,
    /// A decode window's index scores on glm_index_scores (TF_GLM_DSCORES; null keeps tf_glm_scores).
    dscore: ?*const index_mod.Kernels = null,
    /// Full GLM-5.3's roped latent rows (576): cuda.mla's absorb, rope and 16-head chunk tiles; GLM-5.3-Flash: none.
    mla: ?*const cuda.mla.Mla = null,
    /// The MLA launch choices read at load (TF_GLM_OVN_MLA_FUSEMERGE; default off keeps today's chunks and merge).
    mla_ovn: Mla = .{},
    /// TFQ3 (3/4/5-bit 2D-FWHT) dense matmul kernels when loaded for a TFQ3 checkpoint.
    tfq3: ?*const cuda.tfq3.Kernels = null,
    /// Opt-in TFQ3 grouped MoE and fused dense SwiGLU prefill kernels (TF_GLM_TFQ3_GROUPED_MOE, default off).
    tfq3_grouped: bool = false,
    /// TFQ5 (1.5..5.0 bpw Gaussian Trellis) dense matmul kernels when loaded for a TFQ5 checkpoint.
    tfq5: ?*const cuda.tfq5.Kernels = null,
    tfq5_prefill: cuda.tfq5.PrefillKind = .fp16,
    tfq6: ?*const cuda.tfq6.Kernels = null, // cuda_oproj.zig's
    /// TF_GLM_KV4's kernels, which a turned layer's latent rows go through.
    kvt: ?*const @import("cuda_kvt.zig").Kernels = null,
};

/// A hidden-size norm's weight: bf16, or float32 (FP4-Local's) read as float32 by the _f32w kernels.
pub const Norm = union(enum) { bf16: u64, f32: u64 };

/// Our glm_glue.cu's functions.
pub const Kernels = struct {
    rmsnorm_4096: cuda.Function,
    rmsnorm_1536: cuda.Function,
    rmsnorm_512: cuda.Function,
    rmsnorm_6144: cuda.Function, // full GLM-5.3's hidden size
    rmsnorm_2048: cuda.Function, // and its q_lora
    rmsnorm_4096_f32w: cuda.Function,
    residual_add: cuda.Function,
    residual_add_own: cuda.Function, // full GLM-5.3's under split prefill (#4510)
    stream_mean: cuda.Function,
    rank_sum: cuda.Function,
    hc_post: cuda.Function,
    hc_post_own: cuda.Function,
    combine: cuda.Function,
    combine_tail: cuda.Function,
    combine_shared: cuda.Function,
    slice_sum: cuda.Function,
    top1: cuda.Function,
    top1_sums: cuda.Function,
    put_words: cuda.Function,
    embed_b16: cuda.Function,
    conv_shift: cuda.Function,
    swiglu_512: cuda.Function,
    swiglu_64: cuda.Function,
    group_sums: cuda.Function,
    topk: cuda.Function,
    router_tile: cuda.Function,
    hc_partial: cuda.Function,
    hc_partial8: cuda.Function,
    hc_finish: cuda.Function,
    hc_finish_f32w: cuda.Function,
    absorb_q: cuda.Function,
    expand_v: cuda.Function,
    lat_write: cuda.Function,
    lat_write_fp8: cuda.Function,
    lat_write_fp8_paged: cuda.Function,
    index_write: cuda.Function,
    pool_keys: cuda.Function,
    select_rows: cuda.Function,
    select_rows_wide: cuda.Function,
    dsel_scan: cuda.Function, // glm_index_decode.cuh: a decode window's rows marked on many CTAs
    dsel_merge: cuda.Function, // and their picks, a CTA a row
    bmm_decode: cuda.Function,
    bmm_rows: cuda.Function,
    bmm_tile: cuda.Function,
    bmm_tile1: cuda.Function,
    bmm_d32s1: cuda.Function,
    bmm_d32s2: cuda.Function,
    bmm_d32s3: cuda.Function,
    bmm_d64s2: cuda.Function,
    chunks_16: cuda.Function,
    chunks_32: cuda.Function,
    chunks_16_fp8: cuda.Function,
    chunks_32_fp8: cuda.Function,
    chunks_16_fp8_paged: cuda.Function,
    chunks_32_fp8_paged: cuda.Function,
    merge: cuda.Function,
    scores: cuda.Function,
    // TF_GLM_OVN_MLA_FUSEMERGE forms (glm_glue_attn_ovn.cuh), looked up only with knob on, else null handles.
    chunks_16_skip: cuda.Function,
    chunks_32_skip: cuda.Function,
    chunks_16_fp8_skip: cuda.Function,
    chunks_32_fp8_skip: cuda.Function,
    chunks_32_fused: cuda.Function,
    chunks_32_fp8_fused: cuda.Function,
    chunks_16_fp8_paged_skip: cuda.Function,
    chunks_32_fp8_paged_skip: cuda.Function,
    chunks_32_fp8_paged_fused: cuda.Function,

    pub fn load(m: cuda.Module) !Kernels {
        return loadOvn(m, Mla.wanted());
    }

    /// As load; TF_GLM_OVN forms (chunks_16_skip on) looked up only with `ovn`, else null handles (none loads).
    pub fn loadOvn(m: cuda.Module, ovn: bool) !Kernels {
        const from = comptime std.meta.fieldIndex(Kernels, "chunks_16_skip").?;
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names, 0..) |name, i| {
            if (@FieldType(Kernels, name) == cuda.Function) @field(k, name) = if (i < from or ovn) try m.function("tf_glm_" ++ name) else .{ .d = m.d, .handle = null };
        }
        if (try @import("cuda_index_nan.zig").enabled()) k.scores = try m.function("tf_glm_scores_nan");
        try k.bmm_tile.allowDynamicShared(bmm_tile_smem);
        try k.bmm_tile1.allowDynamicShared(bmm_tile1_smem[1]);
        try k.chunks_16.allowDynamicShared(chunksSmem(16));
        try k.chunks_32.allowDynamicShared(chunksSmem(32));
        try k.chunks_16_fp8.allowDynamicShared(chunksSmem(16));
        try k.chunks_32_fp8.allowDynamicShared(chunksSmem(32));
        try k.chunks_16_fp8_paged.allowDynamicShared(chunksSmem(16));
        try k.chunks_32_fp8_paged.allowDynamicShared(chunksSmem(32));
        if (!ovn) return k;
        try k.chunks_16_skip.allowDynamicShared(chunksSmem(16));
        try k.chunks_32_skip.allowDynamicShared(chunksSmem(32));
        try k.chunks_16_fp8_skip.allowDynamicShared(chunksSmem(16));
        try k.chunks_32_fp8_skip.allowDynamicShared(chunksSmem(32));
        try k.chunks_32_fused.allowDynamicShared(chunksSmem(32));
        try k.chunks_32_fp8_fused.allowDynamicShared(chunksSmem(32));
        try k.chunks_16_fp8_paged_skip.allowDynamicShared(chunksSmem(16));
        try k.chunks_32_fp8_paged_skip.allowDynamicShared(chunksSmem(32));
        try k.chunks_32_fp8_paged_fused.allowDynamicShared(chunksSmem(32));
        return k;
    }
};

/// An element-wise kernel's launch: a block of 256 columns, `rows` x the blocks to cover `d`.
fn rowsLaunch(f: cuda.Function, stream: cuda.Stream, a: *cuda.Args, rows: usize, d: usize) !void {
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(d, 256) }, .block = .{ .x = 256 } }, stream, a);
}

/// As above, 8 columns a thread (16-byte loads), 1024 a block of 128 (Triton's BLOCK); d % 8 == 0, rows 16B-aligned.
fn rows8Launch(f: cuda.Function, stream: cuda.Stream, a: *cuda.Args, rows: usize, d: usize, ptrs: anytype) !void {
    if (d % 8 != 0) return error.WidthNotEights;
    inline for (ptrs) |p| if (p % 16 != 0) return error.RowsUnaligned;
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(d, 1024) }, .block = .{ .x = 128 } }, stream, a);
}

fn i64of(v: usize) i64 {
    return @intCast(v);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn pow2(d: usize) i64 {
    return @intCast(std.math.ceilPowerOfTwoAssert(usize, d));
}

/// glue.rmsnorm: bf16(w * bf16(x / sqrt(mean(x^2) + eps))) into `out`, with `xs` each 64 outputs' fp32 sum.
pub fn rmsnorm(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, w: u64, out: u64, o_stride: usize, xs: ?u64, eps: f32, rows: usize, d: usize) !void {
    const stamp = @import("cuda_prefill_trace.zig").span(stream, .norms);
    defer stamp.end();
    const f, const warps: u32 = switch (d) {
        4096 => .{ set.glue.rmsnorm_4096, 8 },
        1536 => .{ set.glue.rmsnorm_1536, 4 },
        512 => .{ set.glue.rmsnorm_512, 4 },
        6144 => .{ set.glue.rmsnorm_6144, 8 },
        2048 => .{ set.glue.rmsnorm_2048, 4 },
        else => return error.NoRmsnormWidth,
    };
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(x_stride)));
    a.add(w);
    a.add(out);
    a.add(@as(i64, @intCast(o_stride)));
    a.add(xs orelse @as(u64, 0));
    a.add(eps);
    a.add(@as(c_int, @intFromBool(xs != null)));
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = warps * 32 } }, stream, &a);
}

/// rmsnorm by a Norm: a float32 weight (the hidden size) through rmsnorm_4096_f32w, rmsnorm_4096's arithmetic.
pub fn rmsnormBy(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, n: Norm, out: u64, o_stride: usize, xs: ?u64, eps: f32, rows: usize, d: usize) !void {
    const g = switch (n) {
        .bf16 => |w| return rmsnorm(set, stream, x, x_stride, w, out, o_stride, xs, eps, rows, d),
        .f32 => |g| g,
    };
    const stamp = @import("cuda_prefill_trace.zig").span(stream, .norms);
    defer stamp.end();
    if (d != 4096) return error.NoRmsnormWidth;
    var a: cuda.Args = .{};
    inline for (.{ x, i64of(x_stride), g, out, i64of(o_stride), xs orelse @as(u64, 0), eps, @as(c_int, @intFromBool(xs != null)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.rmsnorm_4096_f32w, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// swiglu's column block: 512 where it divides the width, else 64 (TP=3's 704 and 640, the latter 128 in glue.py).
fn swigluBlock(w: usize) !usize {
    if (w % 512 == 0) return 512;
    if (w % 64 == 0) return 64;
    return error.NoSwigluBlock;
}

/// glue.swiglu: [gate | up] -> bf16(bf16(silu(min(g, L))) * clip(u, -L, L)), 64-sums in `xs`.
pub fn swiglu(set: Set, stream: cuda.Stream, gu: u64, out: u64, xs: u64, limit: f32, rows: usize, w: usize) !void {
    const block = try swigluBlock(w);
    const f, const threads: u32 = if (block == 512) .{ set.glue.swiglu_512, 128 } else .{ set.glue.swiglu_64, 64 };
    var a: cuda.Args = .{};
    inline for (.{ gu, out, xs, limit, i64of(w) }) |v| a.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(w / block) }, .block = .{ .x = threads } }, stream, &a);
}

/// glm_glue_bmm.cuh's Tile::smem(f32) of tf_glm_bmm_tile: 3 stages of 128 x and 64 w rows, 64 bf16 a row.
pub const bmm_tile_smem: u32 = 3 * (128 + 64) * 64 * 2;
/// tf_glm_bmm_tile1's [bf16, fp32 out]: 3 stages of 128 x and 128 w rows, 32 bf16 a row, or the fp32 tile if larger.
pub const bmm_tile1_smem = [2]u32{ 3 * (128 + 128) * 32 * 2, 128 * (128 + 4) * 4 };
/// common/mla.cuh's wide_smem<hb>(): q (hb x 512), two 32-key tiles, p (hb x 32) in bf16, then max/sum scratch.
pub fn chunksSmem(comptime hb: u32) u32 {
    return (hb * 512 + 2 * 32 * 512 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4;
}

/// K slices of the router's dot (glue.ROUTER_KS): fixed by the shape, as the sliced and the single pass differ in bits.
pub const router_ks = 8;

/// Shared bytes tf_glm_router_tile stages (common/router_mma.cuh): two stages of 64 rows and 32 experts by 64 + 8.
pub const router_tile_smem: u32 = 2 * (64 + 32) * (64 + 8) * 2;

/// glue.router: out [m][ne] fp32 = x . w rows; d a multiple of router_ks x 64, rows on 16 bytes; K slices in `part`.
pub fn router(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, w: u64, out: u64, part: u64, m: usize, d: usize, ne: usize) !void {
    if (d % (router_ks * 64) != 0) return error.RouterWidth; // the Python family's single-pass _router: no GLM width
    if (x % 16 != 0 or x_stride % 8 != 0 or w % 16 != 0) return error.RowShape; // the tiles stage rows by cp.async
    var a: cuda.Args = .{};
    inline for (.{ x, w, part, i64of(m), i64of(x_stride), i64of(d), i64of(ne), @as(c_int, router_ks) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.router_tile, .{ .grid = .{ .x = cdiv(m, 64), .y = cdiv(ne, 32), .z = router_ks }, .block = .{ .x = 128 }, .shared = router_tile_smem }, stream, &a);
    try sliceSum(set, stream, part, out, m * ne, router_ks, true);
}

/// glue.select: top_k by sigmoid + bias (lower id on ties), normed, times `scale`, then shared; `flat`: [rows][top_k].
pub fn select(set: Set, stream: cuda.Stream, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, top_k: usize, experts: usize, scale: f32, norm: bool, flat: ?u64) !void {
    if (experts == 0 or experts > 512 or top_k == 0 or top_k > experts or top_k >= 32)
        return error.TopkTooWide;
    var a: cuda.Args = .{};
    inline for (.{ logits, bias, pick, wts, scale, cint(experts), cint(top_k), @as(c_int, @intFromBool(norm)), flat orelse @as(u64, 0) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.topk, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 32 } }, stream, &a);
}

/// glue.combine: out [rows][d] fp32 = sum over slots in order of wts[r][k] y[r][k] (y fp32 in decode, bf16 in prefill).
pub fn combine(set: Set, stream: cuda.Stream, y: u64, y_f32: bool, wts: u64, out: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, @as(c_int, @intFromBool(y_f32)), wts, out, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine, stream, &a, rows, d, .{ y, out });
}

/// glue.combine with the last slot apart: y fp32 [rows][slots - 1][d], tail fp32 [rows][d]; combine's bytes.
pub fn combineTail(set: Set, stream: cuda.Stream, y: u64, tail: u64, wts: u64, out: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, tail, wts, out, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine_tail, stream, &a, rows, d, .{ y, tail, out });
}

/// The logical shared slot is separate; routed rows retain [slots][d], including the unused last column.
pub fn combineShared(set: Set, stream: cuda.Stream, y: u64, shared: u64, wts: u64, out: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, shared, wts, out, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine_shared, stream, &a, rows, d, .{ y, shared, out });
}

/// K blocks of the hyper-connection mixing dots (glue.HC_BLOCKS): fixed by the shape, like the router's slices.
pub const hc_blocks = 16;

/// The mixing kernels' scratch: rows x hc_blocks x 32 fp32 (24 dots and the sum of squares of each K block).
pub fn hcPartBytes(rows: usize) usize {
    return rows * hc_blocks * 32 * 4;
}

/// glue.hc_pre: streams [rows][s d] -> the collapsed RMS-normed row and its 64-sums `xs`; `post`, `comb` (Sinkhorn).
pub fn hcPre(set: Set, stream: cuda.Stream, x: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    var a: cuda.Args = .{};
    inline for (.{ x, fn_w, part, i64of(s * d), @as(c_int, hc_blocks) }) |v| a.add(v);
    // Decode windows (16 blocks a row) take each block's 8 steps at once; prompt rows 4 rows a 128-thread block.
    if (rows < 64) {
        try cuda_pdl.launch(set.glue.hc_partial8, .{ .grid = .{ .x = @intCast(rows), .y = hc_blocks }, .block = .{ .x = 1024 } }, stream, &a);
    } else {
        a.add(i64of(rows));
        try cuda_pdl.launch(set.glue.hc_partial, .{ .grid = .{ .x = cdiv(rows, 4), .y = hc_blocks }, .block = .{ .x = 128 } }, stream, &a);
    }
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    var b: cuda.Args = .{};
    inline for (.{ x, part, base, scale, w, out, xs, post, comb, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &b);
}

/// glue.hc_post: branch = bf16(`g`, rank 0 first); xout[s] = bf16(post[s] branch + sum_t comb[t][s] x[t]); x may alias.
pub fn hcPost(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, post: u64, comb: u64, rows: usize, d: usize, s: usize, world: usize) !void {
    if (s != 4) return error.StreamsNotFour;
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, post, comb, i64of(rows * d), i64of(d), cint(world) }) |v| a.add(v);
    try rows8Launch(set.glue.hc_post, stream, &a, rows, d, .{ x, xout, g });
}

/// Split prefill's hc_post: rank me reads own in place instead of its unused slot in gathered g.
pub fn hcPostOwn(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, post: u64, comb: u64, rows: usize, d: usize, s: usize, world: usize, own: u64, me: usize) !void {
    if (s != 4) return error.StreamsNotFour;
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, post, comb, i64of(rows * d), i64of(d), cint(world), own, cint(me) }) |v| a.add(v);
    try rows8Launch(set.glue.hc_post_own, stream, &a, rows, d, .{ x, xout, own, g });
}

/// glue.rank_sum: out bf16 = partials summed rank 0 first, `me`'s from `own`, others' from `peers` in rank order.
pub fn rankSum(set: Set, stream: cuda.Stream, own: u64, peers: u64, peer_stride: usize, out: u64, me: usize, rows: usize, d: usize, world: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ own, peers, out, i64of(peer_stride), i64of(d), cint(world), cint(me) }) |v| a.add(v);
    try rows8Launch(set.glue.rank_sum, stream, &a, rows, d, .{ own, peers, out });
}

/// glue.residual_add (the MTP block's plain residual): xout = bf16(x + bf16(the partials `g` summed rank 0 first)).
pub fn residualAdd(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, rows: usize, d: usize, world: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, i64of(rows * d), i64of(d), cint(world) }) |v| a.add(v);
    try rows8Launch(set.glue.residual_add, stream, &a, rows, d, .{ x, xout, g });
}

/// Split prefill's residualAdd: rank me reads own in place instead of its unused slot in gathered g.
pub fn residualAddOwn(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, rows: usize, d: usize, world: usize, own: u64, me: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, i64of(rows * d), i64of(d), cint(world), own, cint(me) }) |v| a.add(v);
    try rows8Launch(set.glue.residual_add_own, stream, &a, rows, d, .{ x, xout, own, g });
}

/// glue.stream_mean: out [rows][d] = bf16 of the s streams' mean (the final collapse).
pub fn streamMean(set: Set, stream: cuda.Stream, x: u64, out: u64, rows: usize, d: usize, s: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, out, i64of(d), cint(s) }) |v| a.add(v);
    try rows8Launch(set.glue.stream_mean, stream, &a, rows, d, .{ x, out });
}

/// glue.embed of a BF16 table: each row's token (ids i32) as `copies` streams of d values, out [rows][copies d].
pub fn embedB16(set: Set, stream: cuda.Stream, ids: u64, table: u64, out: u64, rows: usize, d: usize, copies: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ ids, table, out, i64of(d), cint(copies) }) |v| a.add(v);
    try rowsLaunch(set.glue.embed_b16, stream, &a, rows, d);
}

/// forward._shift_conv: each layer's 3-row conv window becomes rows keep .. keep + 2 of [window; projection rows].
pub fn convShift(set: Set, stream: cuda.Stream, conv: u64, proj: u64, keep: usize, proj_layer: usize, proj_row: usize, layers: usize, c: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ conv, proj, i64of(keep), i64of(3 * c), i64of(proj_layer), i64of(proj_row), i64of(c) }) |v| a.add(v);
    try rowsLaunch(set.glue.conv_shift, stream, &a, layers, c);
}

/// glue._router_sum and qmm._reduce: `total` values summed over `ks` slices in slice order, fp32 or bf16 out.
pub fn sliceSum(set: Set, stream: cuda.Stream, part: u64, out: u64, total: usize, ks: usize, wide: bool) !void {
    var a: cuda.Args = .{};
    inline for (.{ part, out, i64of(total), cint(ks), @as(c_int, @intFromBool(wide)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.slice_sum, .{ .grid = .{ .x = cdiv(total, 1024) }, .block = .{ .x = 128 } }, stream, &a);
}

test "the norm's block is the next power of two of the width" {
    try std.testing.expectEqual(@as(i64, 4096), pow2(4096));
    try std.testing.expectEqual(@as(i64, 8192), pow2(6144));
}

test "the wrappers' shape rules as glue.py's" {
    try std.testing.expectEqual(@as(usize, 512), try swigluBlock(6144)); // swiglu's block at the dense TP=2 width
    try std.testing.expectEqual(@as(usize, 512), try swigluBlock(1024)); // a routed expert's rows at TP=2
    try std.testing.expectEqual(@as(usize, 64), try swigluBlock(704)); // TP=3's first two ranks
    try std.testing.expectEqual(@as(usize, 64), try swigluBlock(640)); // TP=3's last rank
    try std.testing.expectError(error.NoSwigluBlock, swigluBlock(96));
    try std.testing.expectEqual(@as(i64, 512), pow2(288 + 1)); // _topk's BLOCK for 288 experts
    try std.testing.expectEqual(@as(i64, 16), pow2(8 + 1)); // its SLOTP for top-8 and the shared slot
}
