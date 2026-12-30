//! TF_GLM_KV4=tfq4.5's kernels: full GLM's latent rows as TFQ v6 tiles, and its index keys in int8 (kv_tfq6.cuh).
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const mla = cuda.mla;

const available = @import("kernel_options").with_kernels;

fn Blob(comptime name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(name).*;
    };
}

/// The embedded fatbins, outside the pinned cuda/kernels.zig; empty in host-only builds.
const images = if (available) [2][]const u8{ &Blob("fatbin_glm_kvt").bytes, &Blob("fatbin_glm_kvt_read").bytes } else [2][]const u8{ &.{}, &.{} };

pub const row_bytes = config.kvt_row_bytes;
pub const width = mla.latent_width + mla.rope_width;
const latent = mla.latent_width;
const tiles_a_row = 2;
const words = 36; // a tile's, at 4.5 bits a value
/// Rows a launch encodes: the search keeps 32 KiB a tile while it runs.
const at_once = 704;
const search_words = 64 * 128;
const keep = 64; // TFQ's turbo

/// TF_GLM_KV4's rows on `c`, refused where they are not full GLM's or have no ranks to lie on.
pub fn admit(c: *config.Config, s: @import("cuda_ranks.zig").Settings) !void {
    if (!s.kvt) return;
    if (c.latentRow() != width or c.i_dim != 128 or c.kpool != 1) return error.KvtNeedsFullGlm;
    if (!s.kv_ranks) return error.KvtNeedsRanks;
    c.kvt = true;
    std.log.info("glm: TF_GLM_KV4=tfq4.5, latent rows in {d} bytes (1152 in bf16) but the newest {d}, index keys in {d} (256 in bf16)", .{ row_bytes, @import("cuda_kvt_ranks.zig").reach, config.kvt_key_bytes });
}

/// Heads one block takes, and the rows from which it beats two blocks of 16 for a rank with more than those.
const whole_heads = 24;
const whole_from = 7;
/// common/mla.cuh's stored_smem<16, 64, 360>() and stored_smem<32, 64, 360, 24>().
const chunks_smem: u32 = mla.chunksSmem(mla.heads_tile) - 32 * width * 2 + 2 * 32 * row_bytes;
const whole_smem: u32 = chunks_smem + ((whole_heads - mla.heads_tile) * width + mla.heads_tile * 32) * 2 + mla.heads_tile * 6 * 4;

/// Turned bf16 rows to store: sets of `each`, `step` apart from `first` on, in rings of `ring` rows at `src`.
pub const Rows = struct { src: u64, ring: usize, first: usize, step: usize, each: usize };

pub const Kernels = struct {
    mods: [2]cuda.Module,
    rows: cuda.Function,
    unit: cuda.Function,
    beam: cuda.Function,
    put: cuda.Function,
    weave: cuda.Function,
    split: cuda.Function,
    chunks_r16: cuda.Function,
    chunks_r24: cuda.Function,
    near_r16: cuda.Function,
    chunks_r16_wp: cuda.Function, // the three with fp32 softmax weights
    chunks_r24_wp: cuda.Function,
    near_r16_wp: cuda.Function,
    window: cuda.Function,
    key: cuda.Function,
    query: cuda.Function,
    scores: cuda.Function,
    room: cuda.DeviceBuffer, // at_once rows' tiles, rms, search, words and stats

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (images[0].len == 0) return error.BuiltWithoutKernels;
        var k: Kernels = undefined;
        k.mods[0] = try cuda.Module.load(d, images[0]);
        errdefer k.mods[0].unload();
        k.mods[1] = try cuda.Module.load(d, images[1]);
        errdefer k.mods[1].unload();
        inline for (.{ "rows", "unit", "beam", "put", "weave", "split" }) |n| @field(k, n) = try k.mods[0].function("tf_glm_kvt_" ++ n);
        inline for (.{ "chunks_r16", "chunks_r24", "near_r16", "chunks_r16_wp", "chunks_r24_wp", "near_r16_wp", "window", "key", "query", "scores" }) |n| @field(k, n) = try k.mods[1].function("tf_glm_kvt_" ++ n);
        for ([_]cuda.Function{ k.chunks_r16, k.chunks_r16_wp }) |f| try f.allowDynamicShared(chunks_smem);
        for ([_]cuda.Function{ k.chunks_r24, k.chunks_r24_wp }) |f| try f.allowDynamicShared(whole_smem);
        for ([_]cuda.Function{ k.near_r16, k.near_r16_wp }) |f| try f.allowDynamicShared(mla.chunksSmem(mla.heads_tile));
        k.room = try .alloc(d, at_once * (latent * 4 + 4 + tiles_a_row * (search_words + words + 3) * 4));
        return k;
    }

    pub fn unload(k: *Kernels) void {
        k.room.free();
        for (&k.mods) |*m| m.unload();
    }

    /// Rows of x (bf16, `stride` values apart), their first 512 values turned in place.
    pub fn turn(k: *const Kernels, s: cuda.Stream, x: u64, stride: usize, rows: usize) !void {
        if (stride < latent) return error.LatentShape;
        if (rows > 0) try launch(k.rows, s, .{ rows, 1 }, 128, .{ x, long(stride) });
    }

    /// The weights of `w`'s backbone that read latent rows, turned as the rows are: each layer says so.
    pub fn turnWeights(k: *const Kernels, s: cuda.Stream, w: *@import("cuda_weights.zig").Weights) !void {
        errdefer @import("cuda_load_owner.zig").drain(s, s.d); // before their owner frees them
        for (w.layers) |*l| {
            const a = &l.mixer.mla;
            if (a.turned or a.lw != latent) return error.LatentShape;
            try k.turn(s, a.wk, latent, a.heads * a.qk);
            try k.turn(s, a.wv, latent, a.heads * a.dv);
            a.turned = true;
        }
    }

    /// Turned rows as stored ones, from row `to` on of each set's cache (`caches`: u64 [sets]), or one set's of `out`.
    pub fn store(k: *const Kernels, s: cuda.Stream, x: Rows, sets: usize, out: u64, caches: u64, to: usize) !void {
        if (x.each == 0 or (caches == 0) == (out == 0) or (caches == 0 and sets != 1)) return error.LatentShape;
        const tiles = k.room.ptr;
        const rms = tiles + at_once * latent * 4;
        const search = rms + at_once * 4;
        const coded = search + at_once * tiles_a_row * search_words * 4;
        const stats = coded + at_once * tiles_a_row * words * 4;
        const from = .{ x.src, long(x.ring), long(x.first), int(x.step), int(x.each) };
        var b: usize = 0;
        while (b < x.each * sets) : (b += at_once) {
            const n: usize = @min(at_once, x.each * sets - b); // its own type would be as narrow as at_once
            try launch(k.unit, s, .{ n, 1 }, 128, from ++ .{ long(b), tiles, rms });
            try launch(k.beam, s, .{ n * tiles_a_row, 1 }, 256, .{ tiles, search, coded, stats, int(n * tiles_a_row), int(keep) });
            try launch(k.put, s, .{ n, 1 }, 64, .{ coded, tiles, rms } ++ from ++ .{ long(b), out, caches, long(to) });
        }
    }

    /// Mla.chunksOn over stored rows, in order or as `on` lists them: the partials of bf16 rows of what they read back.
    pub fn chunks(k: *const Kernels, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        return k.chunksIn(whole(rows, heads), s, qa, cache, pos, on, p, rows, heads, nch, scale);
    }

    /// As chunks, a rank's heads in one block of 24 or in blocks of 16 (speed only: both give the same partials).
    pub fn chunksIn(k: *const Kernels, one: bool, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
        if (on.pt != 0 or (one and heads > whole_heads)) return error.LatentShape; // not on pages
        if (one) return tiled(if (on.fp32_weights) k.chunks_r24_wp else k.chunks_r24, whole_smem, whole_heads, s, qa, cache, pos, on, p, rows, heads, nch, scale);
        return tiled(if (on.fp32_weights) k.chunks_r16_wp else k.chunks_r16, chunks_smem, mla.heads_tile, s, qa, cache, pos, on, p, rows, heads, nch, scale);
    }

    /// Mla.chunksOn over lists of 64 bf16 rows at most: one chunk's partials.
    pub fn near(k: *const Kernels, s: cuda.Stream, qa: u64, rows_at: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, scale: f32) !void {
        if (!on.sparse or on.w > 64 or on.pt != 0) return error.LatentShape;
        return tiled(if (on.fp32_weights) k.near_r16_wp else k.near_r16, mla.chunksSmem(mla.heads_tile), mla.heads_tile, s, qa, rows_at, 0, on, p, rows, heads, 1, scale);
    }

    fn whole(rows: usize, heads: usize) bool {
        return heads > mla.heads_tile and heads <= whole_heads and rows >= whole_from;
    }

    /// Each row's newest `n` positions at `pos` into tokens i32 [rows][n], and how many into counts.
    pub fn newest(k: *const Kernels, s: cuda.Stream, pos: u64, n: usize, tokens: u64, counts: u64, rows: usize) !void {
        try launch(k.window, s, .{ rows, 1 }, 128, .{ pos, int(n), tokens, counts });
    }

    /// Index keys ik [pos + r][128] turned and stored at pk + (pos + r) kvt_key_bytes.
    pub fn writeKeys(k: *const Kernels, s: cuda.Stream, ik: u64, pk: u64, pos: u64, rows: usize) !void {
        try launch(k.key, s, .{ rows, 1 }, 32, .{ ik, pk, pos });
    }

    /// Index queries qi [rows][heads][128] in place: roped at pos + r, then turned as the stored keys are.
    pub fn turnQueries(k: *const Kernels, s: cuda.Stream, qi: u64, pos: u64, rows: usize, heads: usize, rope: usize, inv: u64) !void {
        try launch(k.query, s, .{ rows, heads }, 32, .{ qi, pos, int(rope), inv });
    }

    /// cuda_index.zig's scoresTiles over stored keys and turned queries: the scores a bf16 cache of their values gives.
    pub fn scoreKeys(k: *const Kernels, s: cuda.Stream, qi: u64, wts: u64, w_stride: usize, pk: u64, out: u64, at: u64, rows: usize, np: usize, nb: usize, heads: usize, loop: usize) !void {
        return k.scoreScaled(s, qi, wts, w_stride, pk, out, at, rows, np, nb, heads, loop, @floatCast(std.math.pow(f64, 128, -0.5)), @import("cuda_sparse.zig").headScale(heads));
    }

    /// As scoreKeys, the dots and the heads' weights by scales of the caller's.
    pub fn scoreScaled(k: *const Kernels, s: cuda.Stream, qi: u64, wts: u64, w_stride: usize, pk: u64, out: u64, at: u64, rows: usize, np: usize, nb: usize, heads: usize, loop: usize, scale: f32, wscale: f32) !void {
        const index = @import("cuda_index.zig");
        if (pk % 16 != 0) return error.LatentShape;
        const grid = .{ (rows + index.score_rows - 1) / index.score_rows, (nb + loop - 1) / loop };
        try launch(k.scores, s, grid, index.threads, .{ qi, wts, long(w_stride), pk, out, at, long(rows), long(np), long(nb), scale, wscale, long(heads), int(loop) });
    }
};

fn tiled(f: cuda.Function, shared: u32, hb: usize, s: cuda.Stream, qa: u64, cache: u64, pos: u64, on: mla.On, p: mla.Partials, rows: usize, heads: usize, nch: usize, scale: f32) !void {
    if (rows == 0 or nch == 0) return;
    var a: cuda.Args = .{};
    inline for (.{ qa, cache, pos, on.tokens, on.counts, p.po, p.pm, p.pl, long(rows), long(heads), long(on.w), scale, int(@intFromBool(on.sparse)) }) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast((heads + hb - 1) / hb), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = shared }, s, &a);
}

fn int(n: usize) c_int {
    return @intCast(n);
}
fn long(n: usize) i64 {
    return @intCast(n);
}

fn launch(f: cuda.Function, s: cuda.Stream, grid: [2]usize, threads: usize, args: anytype) !void {
    if (grid[0] == 0 or grid[1] == 0) return;
    var a: cuda.Args = .{};
    inline for (args) |v| a.add(v);
    try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]) }, .block = .{ .x = @intCast(threads) } }, s, &a);
}

test "GLM TFQ rows: the tiles' shared memory is the kernel's, within the 99 KiB a GB10 block may take" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 79744), chunks_smem);
    try t.expectEqual(@as(u32, 90368), whole_smem);
    try t.expect(whole_smem <= 99 << 10);
    try t.expect(Kernels.whole(2048, 22) and Kernels.whole(7, 21) and !Kernels.whole(6, 22) and !Kernels.whole(2048, 16) and !Kernels.whole(2048, 32));
}

test "GLM TFQ rows: refused without the ranks and on GLM-5.3-Flash, and off unless asked" {
    const t = std.testing;
    var full: config.Config = .{ .dsa = true, .rope = 64, .kpool = 1 };
    try admit(&full, .{ .kv_ranks = true });
    try t.expect(!full.kvt);
    try t.expectError(error.KvtNeedsRanks, admit(&full, .{ .kvt = true }));
    var flash: config.Config = .{};
    try t.expectError(error.KvtNeedsFullGlm, admit(&flash, .{ .kvt = true, .kv_ranks = true }));
    try admit(&full, .{ .kvt = true, .kv_ranks = true });
    try t.expect(full.kvt and @import("cuda_kv_ranks.zig").rowBytes(&full) == 360);
}
