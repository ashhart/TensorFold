//! Inkling 2's image tower on the Intel GPU (vision.cl): the launch plan of its GEMMs, norms, rotary.
const std = @import("std");
const config = @import("config.zig");

pub const Ptr = ?*anyopaque;
/// The config's vision section the geometry is built from.
pub const Cfg = config.Vision;

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// Work-items a group of the elementwise kernels and the row kernels holds (vision_common.h WG).
pub const group_items = 256;
/// Rows and columns of one GEMM sub-group's tile (vision_gemm.h): 8 rows, 16 weight rows.
pub const tile_rows = 8;
pub const tile_cols = 16;
/// The DPAS K block a GEMM chains by.
pub const k_block = 16;
/// The widest head the score and value loops take, and the scratch bytes a score chunk may hold.
pub const max_head_dim = 128;
pub const score_bytes: usize = 256 << 20;
/// The one image layout the host's patches and tables take (image.zig): 20-pixel patches, 2 x 2, a 32 x 32 table.
pub const image_patch = 20;
pub const image_merge = 2;
pub const image_grid = 32;

/// What the tower's launches take from the config's vision_config; the kernels hold none of these.
pub const Geometry = struct {
    hidden: u32,
    layers: u32,
    heads: u32,
    merge: u32,
    patch_width: u32,
    ff: u32,
    proj_hidden: u32,
    text_hidden: u32,
    eps: f32,

    /// Refuses a patch, merge or position grid other than the ones the shared tables and taps hardcode, as Metal does.
    pub fn fromConfig(v: config.Vision, patch_width: u32) error{Inkling2Geometry}!Geometry {
        if (v.patch != image_patch or v.merge != image_merge or v.grid != image_grid) return error.Inkling2Geometry;
        if (patch_width != 3 * image_patch * image_patch) return error.Inkling2Geometry;
        const g: Geometry = .{ .hidden = v.hidden, .layers = v.layers, .heads = v.heads, .merge = v.merge, .patch_width = patch_width, .ff = v.hidden * v.mlp_ratio, .proj_hidden = v.proj_hidden, .text_hidden = v.text_hidden, .eps = v.eps };
        try g.check();
        return g;
    }

    /// Refuses what the kernels' loops and tiles do not cover: K a multiple of the DPAS block.
    pub fn check(g: Geometry) error{Inkling2Geometry}!void {
        if (g.heads == 0 or g.hidden % g.heads != 0 or g.layers == 0 or g.merge == 0) return error.Inkling2Geometry;
        const d = g.headDim();
        if (d % 4 != 0 or d > max_head_dim) return error.Inkling2Geometry;
        for ([_]u32{ g.hidden, g.ff, g.patch_width, g.merge * g.merge * g.hidden, g.proj_hidden }) |k| if (k == 0 or k % k_block != 0) return error.Inkling2Geometry;
        if (g.text_hidden == 0 or g.hidden % 2 != 0) return error.Inkling2Geometry;
    }

    pub fn headDim(g: Geometry) u32 {
        return g.hidden / g.heads;
    }

    /// The score scale: 1 / sqrt(head_dim) in fp32.
    pub fn scale(g: Geometry) f32 {
        return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(g.headDim()))));
    }

    /// Queries a score chunk takes so its bf16 scores fit `score_bytes`, a multiple of 64; past 64 queries, refused.
    pub fn queryChunk(g: Geometry, rows: u32) error{Inkling2Geometry}!u32 {
        if (rows == 0) return error.Inkling2Geometry;
        const per_query = @as(usize, g.heads) * rows * 2;
        const n = score_bytes / per_query / 64 * 64;
        if (n == 0) return error.Inkling2Geometry;
        return @intCast(@min(rows, n));
    }
};

fn cdiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn groups(n: u32) [3]u32 {
    return .{ @intCast((@as(u64, n) + group_items - 1) / group_items), 1, 1 };
}

/// A launch's item count, the product of its sizes: refused when it would not fit the kernels' 32-bit counts.
fn items(factors: []const u32) error{Inkling2Geometry}!u32 {
    var n: u32 = 1;
    for (factors) |f| n = std.math.mul(u32, n, f) catch return error.Inkling2Geometry;
    return n;
}

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch(kernel, stream, grid, args).
pub fn Vision(comptime Dev: type) type {
    return struct {
        pub const Kernels = struct {
            mod: Dev.Module,
            pack: Dev.Kernel,
            gemm: Dev.Kernel,
            embed: Dev.Kernel,
            ln: Dev.Kernel,
            qkv: Dev.Kernel,
            score: Dev.Kernel,
            softmax: Dev.Kernel,
            pv: Dev.Kernel,
            bias_gelu: Dev.Kernel,
            gelu_rows: Dev.Kernel,
            residual: Dev.Kernel,

            pub const names = .{
                .{ "pack", "vit_pack", group_items },
                .{ "gemm", "vit_gemm", 16 },
                .{ "embed", "vit_embed", group_items },
                .{ "ln", "vit_ln", group_items },
                .{ "qkv", "vit_qkv", group_items },
                .{ "score", "vit_score", group_items },
                .{ "softmax", "vit_softmax", group_items },
                .{ "pv", "vit_pv", group_items },
                .{ "bias_gelu", "vit_bias_gelu", group_items },
                .{ "gelu_rows", "vit_gelu_rows", group_items },
                .{ "residual", "vit_residual", group_items },
            };

            pub fn load(ctx: *const Dev.Context, image: []const u8) !Kernels {
                if (image.len == 0) return error.BuiltWithoutKernels;
                var k: Kernels = undefined;
                k.mod = try Dev.load(ctx, image);
                errdefer Dev.unload(&k.mod);
                var made: usize = 0;
                errdefer {
                    inline for (names, 0..) |n, i| {
                        if (i < made) Dev.deinit(&@field(k, n[0]));
                    }
                }
                inline for (names) |n| {
                    @field(k, n[0]) = try Dev.kernel(k.mod, n[1], .{ n[2], 1, 1 });
                    made += 1;
                }
                return k;
            }

            pub fn unload(k: *Kernels) void {
                inline for (names) |n| Dev.deinit(&@field(k, n[0]));
                Dev.unload(&k.mod);
                k.* = undefined;
            }
        };

        /// fp32 pixels as bf16 (round to nearest even).
        pub fn pack(k: *const Kernels, s: Dev.Stream, x: Ptr, y: Ptr, n: u32) !void {
            if (n == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.pack, s, groups(n), .{ x, y, n });
        }

        /// out = x w^T over `k_len` (a multiple of 16): fp32 sums (`bf16_out` false) or their bf16 rounding.
        pub fn gemm(k: *const Kernels, s: Dev.Stream, x: Ptr, w: Ptr, out: Ptr, rows: u32, n: u32, k_len: u32, ldx: u32, ldo: u32, bf16_out: bool) !void {
            if (rows == 0 or n == 0) return error.Inkling2Rows;
            if (k_len % k_block != 0 or ldx % 2 != 0 or ldx < k_len or ldo < n) return error.Inkling2VisionShape;
            try Dev.dispatch(k.gemm, s, .{ cdiv(n, tile_cols), cdiv(rows, tile_rows), 1 }, .{ x, w, out, rows, n, k_len, ldx, ldo, @as(u32, @intFromBool(bf16_out)) });
        }

        /// Rows of the sequence: row 0 the class row, then each patch's pe row plus its four position taps.
        pub fn embed(k: *const Kernels, s: Dev.Stream, pe: Ptr, table: Ptr, taps: Ptr, weights: Ptr, cls: Ptr, cls_pos: Ptr, x: Ptr, patches: u32, width: u32) !void {
            const n = try items(&.{ patches + 1, width });
            try Dev.dispatch(k.embed, s, groups(n), .{ pe, table, taps, weights, cls, cls_pos, x, width, n });
        }

        /// LayerNorm of `rows` rows of `width` columns.
        pub fn layerNorm(k: *const Kernels, s: Dev.Stream, x: Ptr, w: Ptr, b: Ptr, y: Ptr, rows: u32, width: u32, eps: f32) !void {
            if (rows == 0 or width == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.ln, s, .{ rows, 1, 1 }, .{ x, w, b, y, width, eps });
        }

        /// The fp32 q, k, v sums of `m` rows from row `r0` of a sequence of `rows`.
        pub fn qkv(k: *const Kernels, s: Dev.Stream, acc: Ptr, bias: [3]Ptr, cs: Ptr, sn: Ptr, qkv_out: [3]Ptr, rows: u32, m: u32, r0: u32, g: Geometry) !void {
            const n = try items(&.{ m, 3, g.hidden });
            try Dev.dispatch(k.qkv, s, groups(n), .{ acc, bias[0], bias[1], bias[2], cs, sn, qkv_out[0], qkv_out[1], qkv_out[2], rows, g.heads, g.headDim(), r0, n });
        }

        /// One chunk of `qn` queries from row `q0`: scores, softmax in place, and the heads' outputs into `att`.
        pub fn attend(k: *const Kernels, s: Dev.Stream, q: Ptr, kk: Ptr, v: Ptr, scores: Ptr, att: Ptr, rows: u32, qn: u32, q0: u32, g: Geometry) !void {
            if (rows == 0 or qn == 0) return error.Inkling2Geometry;
            const d = g.headDim();
            const n_scores = try items(&.{ g.heads, qn, rows });
            try Dev.dispatch(k.score, s, groups(n_scores), .{ q, kk, scores, rows, qn, q0, g.heads, d, g.scale(), n_scores });
            try Dev.dispatch(k.softmax, s, .{ g.heads * qn, 1, 1 }, .{ scores, rows });
            const n_out = try items(&.{ qn, g.hidden });
            try Dev.dispatch(k.pv, s, groups(n_out), .{ scores, v, att, rows, qn, q0, g.heads, d, n_out });
        }

        /// y = bf16(gelu(bf16(acc + b))) over `rows` rows of `width`.
        pub fn biasGelu(k: *const Kernels, s: Dev.Stream, acc: Ptr, b: Ptr, y: Ptr, rows: u32, width: u32) !void {
            const n = try items(&.{ rows, width });
            try Dev.dispatch(k.bias_gelu, s, groups(n), .{ acc, b, y, width, n });
        }

        /// y = bf16(gelu(y)) over `n` elements.
        pub fn geluRows(k: *const Kernels, s: Dev.Stream, y: Ptr, n: u32) !void {
            try Dev.dispatch(k.gelu_rows, s, groups(n), .{ y, n });
        }

        /// x += lambda * (acc + b), each product and sum rounded to bf16, over `rows` rows of `width`.
        pub fn residual(k: *const Kernels, s: Dev.Stream, acc: Ptr, b: Ptr, lambda: Ptr, x: Ptr, rows: u32, width: u32) !void {
            const n = try items(&.{ rows, width });
            try Dev.dispatch(k.residual, s, groups(n), .{ acc, b, lambda, x, width, n });
        }
    };
}

test "geometry: Mini's and Mini-tiny's vision configs are accepted; an odd head, a short K or another image layout is refused" {
    const mini: config.Vision = .{ .hidden = 1024, .layers = 23, .heads = 16, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 4096, .text_hidden = 2304, .eps = 1e-5 };
    const tiny: config.Vision = .{ .hidden = 128, .layers = 2, .heads = 2, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 256, .text_hidden = 256, .eps = 1e-5 };
    const gm = try Geometry.fromConfig(mini, 1200);
    try std.testing.expectEqual(@as(u32, 64), gm.headDim());
    try std.testing.expectEqual(@as(u32, 4096), gm.ff);
    try std.testing.expectEqual(@as(f32, 0.125), gm.scale());
    const gt = try Geometry.fromConfig(tiny, 1200);
    try std.testing.expectEqual(@as(u32, 64), gt.headDim());
    var odd = mini;
    odd.heads = 12; // a head of 85.33: no
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(odd, 1200));
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(mini, 1210));
    var wide = mini;
    wide.heads = 4; // a head of 256
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(wide, 1200));
    // the host's patches and tables take 20-pixel patches merged 2 x 2 on a 32 x 32 table, and no zero width
    for ([_][3]u32{ .{ 14, 2, 32 }, .{ 20, 1, 32 }, .{ 20, 2, 16 } }) |pmg| {
        var other = mini;
        other.patch = pmg[0];
        other.merge = pmg[1];
        other.grid = pmg[2];
        try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(other, 3 * pmg[0] * pmg[0]));
    }
    var flat = mini;
    flat.proj_hidden = 0;
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(flat, 1200));
}

test "geometry: a patch, merge or position grid the shared tables do not hardcode is refused before any sizing" {
    const mini: config.Vision = .{ .hidden = 1024, .layers = 23, .heads = 16, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 4096, .text_hidden = 2304, .eps = 1e-5 };
    var big_patch = mini;
    big_patch.patch = 40; // 3 * 40^2 inputs a patch: the pixel count of four 20-pixel patches
    big_patch.merge = 1;
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(big_patch, 3 * 40 * 40));
    var merge = mini;
    merge.merge = 1;
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(merge, 1200));
    var grid = mini;
    grid.grid = 16;
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(grid, 1200));
    var patch = mini;
    patch.patch = 16;
    try std.testing.expectError(error.Inkling2Geometry, Geometry.fromConfig(patch, 3 * 16 * 16));
}

test "query chunks keep the scores within the scratch and are whole 64s; no rows or too many are refused" {
    const mini: config.Vision = .{ .hidden = 1024, .layers = 23, .heads = 16, .patch = 20, .merge = 2, .grid = 32, .mlp_ratio = 4, .proj_hidden = 4096, .text_hidden = 2304, .eps = 1e-5 };
    const g = try Geometry.fromConfig(mini, 1200);
    try std.testing.expectEqual(@as(u32, 100), try g.queryChunk(100));
    const rows: u32 = 16385;
    const q = try g.queryChunk(rows);
    try std.testing.expect(q % 64 == 0 and @as(usize, g.heads) * q * rows * 2 <= score_bytes);
    // the last length whose 64 queries fit, and the next: 16 heads x 131,072 rows x 64 queries is the whole 256 MiB
    try std.testing.expectEqual(@as(u32, 64), try g.queryChunk(131072));
    try std.testing.expectError(error.Inkling2Geometry, g.queryChunk(131073));
    try std.testing.expectError(error.Inkling2Geometry, g.queryChunk(0));
}

test "a launch whose item count passes 32 bits is refused, and its groups round up past the last whole one" {
    try std.testing.expectEqual(@as(u32, 16 * 4096 * 64), try items(&.{ 16, 4096, 64 }));
    try std.testing.expectError(error.Inkling2Geometry, items(&.{ 16, 131073, 4096 }));
    try std.testing.expectEqual([3]u32{ 1 << 24, 1, 1 }, groups(std.math.maxInt(u32)));
}
