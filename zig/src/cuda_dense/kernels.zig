//! The dense engine's shared launches: the lane matmul, norms, embedding rows, bias, draws, paged attention, SwiGLU.
const std = @import("std");
const cuda = @import("cuda");
const recipe = @import("recipe.zig");
const pages = @import("pages.zig");

const Args = cuda.Args;
const Function = cuda.Function;
const Stream = cuda.Stream;
const Geometry = recipe.Geometry;

/// Streams one shared-window attention launch takes (paged_attn.cuh's MAXSEG).
pub const max_segs = 8;
/// Streams one vectorized dense attention launch takes (nemotron_attention.cu's DENSE_MAXSEG).
pub const dense_max_segs = 16;
/// Dynamic shared bytes for tf_dense_attn_chunk_segs_128_g8: 8 warps * 512 uint4 (K+V) = 65536 B (reused for reduce).
pub const dense_chunk_shared: u32 = 8 * 512 * 16;

/// Dynamic shared requirement for tf_dense_attn_chunk_segs_128_g8; fails cleanly if geometry cannot fit D=128, G<=8.
pub fn denseChunkShared(g: Geometry) !u32 {
    if (g.head_dim != 128 or g.kv_heads == 0 or g.heads % g.kv_heads != 0) return error.UnsupportedDenseAttend;
    const grp = g.group();
    if (grp == 0 or grp > 8) return error.UnsupportedDenseAttend;
    return dense_chunk_shared;
}

/// paged_attn.cuh's AttnSegs: each stream's caches, position, page table and first row.
pub const AttnSegs = extern struct { kc: [max_segs]u64, vc: [max_segs]u64, meta: [max_segs]u64, pt: [max_segs]u64, ps: i64, row0: [max_segs]c_int, n: c_int };
/// nemotron_attention.cu's DenseAttnSegs: 16-stream layout for vectorized dense decode attention.
pub const DenseAttnSegs = extern struct { kc: [dense_max_segs]u64, vc: [dense_max_segs]u64, meta: [dense_max_segs]u64, pt: [dense_max_segs]u64, ps: i64, row0: [dense_max_segs]c_int, n: c_int };

const images = .{ "sample", "tree_round", "prefill_attention", "nemotron_attention", "lfm2" };

fn int(x: usize) c_int {
    return @intCast(x);
}

pub const Kernels = struct {
    mods: [images.len]cuda.Module,
    g: Geometry,
    shape: recipe.Shape,
    lane: cuda.qmmf.Lane,
    norms: cuda.norms.Norms,
    embed: cuda.embed_rows.EmbedRows,
    vit: cuda.vit.Kernels,
    draws: cuda.sample.Draws,
    round: cuda.tree_round.Kernels,
    pattn: Function,
    kv_write: Function,
    chunk: Function,
    merge: Function,
    dense_kv_write: Function,
    dense_chunk: ?Function = null,
    dense_merge: Function,
    silu_mul: Function,

    /// The shared modules, and the attention launches `g`'s shape names; a geometry the kernels lack refuses by name.
    pub fn load(ctx: *const cuda.Context, g: Geometry) !Kernels {
        const d = ctx.d;
        const shape = try recipe.attentionShape(g);
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        k.g = g;
        k.shape = shape;
        var loaded: usize = 0;
        errdefer for (k.mods[0..loaded]) |*m| m.unload();
        inline for (images, 0..) |name, i| {
            k.mods[i] = try cuda.Module.load(d, @field(cuda.kernels, name));
            loaded += 1;
        }
        const m = &k.mods;
        k.draws = try cuda.sample.Draws.resolve(m[0]);
        k.round = try cuda.tree_round.Kernels.resolve(m[1]);
        k.pattn = try m[2].function(shape.pattn);
        try k.pattn.allowDynamicShared(shape.shared);
        k.kv_write = try m[3].function("tf_nemo_kv_write_segs");
        k.chunk = try m[3].function(shape.chunk);
        k.merge = try m[3].function(shape.merge);
        k.dense_kv_write = try m[3].function("tf_dense_kv_write_segs");
        if (denseChunkShared(g)) |smem| {
            const dc = try m[3].function("tf_dense_attn_chunk_segs_128_g8");
            try dc.allowDynamicShared(smem);
            k.dense_chunk = dc;
        } else |_| {
            k.dense_chunk = null;
        }
        k.dense_merge = try m[3].function("tf_dense_attn_merge_segs_128");
        k.silu_mul = try m[4].function("tf_lfm2_silu_mul");
        k.lane = try cuda.qmmf.Lane.load(d, (try ctx.capability()) / 10);
        errdefer k.lane.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer k.embed.unload();
        k.vit = try cuda.vit.Kernels.load(d);
        return k;
    }

    pub fn deinit(k: *Kernels) void {
        k.vit.unload();
        k.embed.unload();
        k.norms.unload();
        k.lane.unload();
        for (&k.mods) |*m| m.unload();
    }

    fn go(f: Function, s: Stream, grid: [3]usize, block: usize, smem: u32, a: *Args) !void {
        const g: cuda.Dim3 = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) };
        try cuda.launch.launch(f, .{ .grid = g, .block = .{ .x = @intCast(block) }, .shared = smem }, s, a);
    }

    /// out [rows, f] = bf16(bf16(silu(gate)) * up) from rows gate | up [rows, 2 f] (lfm2.cu).
    pub fn siluMul(k: *const Kernels, s: Stream, gu: u64, out: u64, rows: usize, f: usize) !void {
        var a: Args = .{};
        a.add(gu);
        a.add(out);
        a.add(int(f));
        try go(k.silu_mul, s, .{ rows, (f + 255) / 256, 1 }, 256, 0, &a);
    }

    /// Rows k, v (kv [rows, 2 kv width]) into each stream's pages at its position on.
    pub fn kvWrite(k: *const Kernels, s: Stream, sg: AttnSegs, kv: u64, rows: usize) !void {
        const kvw = k.g.kvWidth();
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kvw));
        a.add(@as(c_int, 0));
        a.add(int(kvw));
        try go(k.kv_write, s, .{ rows, 1, 1 }, 256, 0, &a);
    }

    fn scale(k: *const Kernels) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(k.g.head_dim)));
    }

    /// Decode rows: q [rows, heads, dim] over each stream's pages in 512-key chunks, merged in order into out and xs.
    pub fn attend(k: *const Kernels, s: Stream, sg: AttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, nch: usize, z: usize) !void {
        const g = k.g;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ g.qWidth(), g.heads, g.kv_heads, g.group(), pages.page_rows, nch }) |v| a.add(int(v));
        a.add(k.scale());
        try go(k.chunk, s, .{ rows, g.kv_heads, z }, 256, 0, &a);
        var b: Args = .{};
        b.add(sg);
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ g.heads, g.kv_heads, g.group(), pages.page_rows, nch }) |v| b.add(int(v));
        try go(k.merge, s, .{ rows, g.kv_heads, 1 }, 256, 0, &b);
    }

    /// Vectorized 16-stream KV write into each stream's pages.
    pub fn denseKvWrite(k: *const Kernels, s: Stream, sg: DenseAttnSegs, kv: u64, rows: usize) !void {
        const kvw = k.g.kvWidth();
        var a: Args = .{};
        a.add(sg);
        a.add(kv);
        a.add(int(2 * kvw));
        a.add(@as(c_int, 0));
        a.add(int(kvw));
        try go(k.dense_kv_write, s, .{ rows, 1, 1 }, 128, 0, &a);
    }

    /// Vectorized 16-stream paged decode attention (D = 128, G <= 8): 8-warp Tensor Core mma.m16n8k16 over `nz` splits.
    pub fn denseAttend(k: *const Kernels, s: Stream, sg: DenseAttnSegs, q: u64, po: u64, pm: u64, pl: u64, out: u64, xs: u64, rows: usize, nz: usize) !void {
        const g = k.g;
        const smem = try denseChunkShared(g);
        if (nz == 0) return error.BadDenseAttendShape;
        const dc = k.dense_chunk orelse return error.UnsupportedDenseAttend;
        var a: Args = .{};
        a.add(sg);
        a.add(q);
        for ([_]u64{ po, pm, pl }) |v| a.add(v);
        for ([_]usize{ g.qWidth(), g.heads, g.kv_heads, g.group(), nz }) |v| a.add(int(v));
        a.add(k.scale());
        try go(dc, s, .{ rows, g.kv_heads, nz }, 256, smem, &a);
        var b: Args = .{};
        for ([_]u64{ po, pm, pl, out, xs }) |v| b.add(v);
        for ([_]usize{ g.heads, g.kv_heads, g.group(), nz }) |v| b.add(int(v));
        try go(k.dense_merge, s, .{ rows, g.heads, 1 }, 128, 0, &b);
    }

    /// A prompt chunk's rows at positions p0.. against its stream's pages (written through them): out [rows, H, dim].
    pub fn prompt(k: *const Kernels, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, rows: usize, pt: u64, ps: usize) !void {
        const g = k.g;
        var a: Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, rows, g.heads, g.kv_heads, g.group() }) |v| a.add(int(v));
        a.add(k.scale());
        a.add(pt);
        a.add(@as(i64, @intCast(ps)));
        try go(k.pattn, s, .{ k.shape.blocks(rows), k.shape.grid_y, 1 }, k.shape.threads, k.shape.shared, &a);
    }
};

test "AttnSegs is paged_attn.cuh's struct, padded to 8 bytes: 304" {
    try std.testing.expectEqual(@as(usize, 304), @sizeOf(AttnSegs));
    try std.testing.expectEqual(@as(usize, 256), @offsetOf(AttnSegs, "ps"));
    try std.testing.expectEqual(@as(usize, 296), @offsetOf(AttnSegs, "n"));
    try std.testing.expectEqual(@as(usize, 592), @sizeOf(DenseAttnSegs));
    try std.testing.expectEqual(@as(usize, 512), @offsetOf(DenseAttnSegs, "ps"));
    try std.testing.expectEqual(@as(usize, 584), @offsetOf(DenseAttnSegs, "n"));
}

test "denseChunkShared enforces D=128, G<=8 and returns the exact 64 KiB CTA budget" {
    const t = std.testing;
    const ok: Geometry = .{ .hidden = 7168, .layers = 1, .heads = 56, .kv_heads = 8, .head_dim = 128, .vocab = 16, .eps = 1e-5, .context = 2048, .acc = 128, .wide = 256, .mid = 128 };
    try t.expectEqual(@as(u32, 65536), try denseChunkShared(ok));
    var bad_dim = ok;
    bad_dim.head_dim = 64;
    try t.expectError(error.UnsupportedDenseAttend, denseChunkShared(bad_dim));
    var bad_grp = ok;
    bad_grp.heads = 72;
    try t.expectError(error.UnsupportedDenseAttend, denseChunkShared(bad_grp));
}
