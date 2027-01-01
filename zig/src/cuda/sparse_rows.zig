//! sparse_rows.cu for every CUDA family: an indexer over its streams' caches, each row by its position and stream.
const std = @import("std");
const abi = @import("abi.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const sparse_index = @import("sparse_index.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

fn dependentLaunches(d: *const Driver) bool {
    var dev: abi.Device = 0;
    var major: c_int = 0;
    if (d.api.cuCtxGetDevice(&dev) != abi.success) return false;
    return d.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev) == abi.success and major >= 9;
}

pub const dim = sparse_index.dim;
pub const max_heads = sparse_index.max_heads;
const keys_a_block = 64;

/// A stream's key rows, `ks` apart: linear (row s * ctx + p) or paged (i32 page ids, `stride` a stream's table row).
pub const Cache = struct { k: u64, ks: usize, ctx: usize, table: u64 = 0, stride: usize = 0, tokens: usize = 0 };

/// rows of h query heads (`qs` elements a row) over one key head; scores `ld` apart; mandatory sink and local keys.
pub const Scores = struct { rows: usize, h: usize, qs: usize, ld: usize, sink: usize, local: usize, scale: f32, phi: sparse_index.Phi = .relu, reduce: sparse_index.Reduce = .sum, round_q: bool = false };

/// rows' lists of `cap` cache rows for each of hk key heads; `k` top picks a row; dense up to sink + k + local keys.
pub const Lists = struct { rows: usize, k: usize, sink: usize, local: usize, hk: usize, cap: usize };

pub const Unsupported = error{ IndexHeads, IndexRows, IndexCache, IndexList };

fn cacheOk(c: Cache) Unsupported!void {
    if (c.ks < dim or c.ks % 8 != 0 or c.ctx == 0) return error.IndexCache;
    if (c.table != 0 and (c.tokens == 0 or c.stride == 0)) return error.IndexCache;
}

pub fn checkScores(sh: Scores, c: Cache) Unsupported!void {
    try cacheOk(c);
    if (sh.h == 0 or sh.h > max_heads or sh.qs < sh.h * dim or sh.qs % 8 != 0) return error.IndexHeads;
    if (sh.rows > 65535 or sh.ld > std.math.maxInt(i32)) return error.IndexRows;
}

pub fn checkLists(l: Lists, c: Cache) Unsupported!void {
    try cacheOk(c);
    if (l.cap < l.sink + l.k + l.local or l.k == 0 or l.hk == 0 or l.cap > std.math.maxInt(i32)) return error.IndexList;
    if (l.rows > std.math.maxInt(i32)) return error.IndexRows;
}

pub const SparseRows = struct {
    mod: Module,
    scores: Function,
    lists: Function,
    pdl: bool = false,

    pub fn load(d: *const Driver) !SparseRows {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sparse_rows);
        errdefer mod.unload();
        return .{ .mod = mod, .scores = try mod.function("tf_index_scores_rows"), .lists = try mod.function("tf_index_lists"), .pdl = dependentLaunches(d) };
    }

    pub fn unload(x: *SparseRows) void {
        x.mod.unload();
    }

    /// q bf16 rows `qs` apart (first h heads); pos, slots i32 [rows]; out f32 [rows, ld], first counts[r] written.
    pub fn runScores(x: *const SparseRows, s: Stream, q: u64, c: Cache, pos: u64, slots: u64, out: u64, counts: u64, sh: Scores) !void {
        try checkScores(sh, c);
        if (sh.rows == 0 or sh.ld == 0) return;
        var a: launch_.Args = .{};
        a.add(q);
        a.add(@as(i64, @intCast(sh.qs)));
        a.add(c.k);
        a.add(@as(i64, @intCast(c.ks)));
        for ([_]u64{ pos, slots, c.table }) |v| a.add(v);
        a.add(@as(i64, @intCast(c.stride)));
        a.add(@as(i32, @intCast(c.tokens)));
        a.add(@as(i64, @intCast(c.ctx)));
        a.add(@as(i32, @intCast(sh.sink)));
        a.add(@as(i32, @intCast(sh.local)));
        for ([_]u64{ out, counts }) |v| a.add(v);
        a.add(@as(i64, @intCast(sh.ld)));
        a.add(@as(i32, @intCast(sh.h)));
        a.add(sh.scale);
        a.add(@backingInt(sh.phi));
        a.add(@backingInt(sh.reduce));
        a.add(@as(i32, @intFromBool(sh.round_q)));
        const grid: launch_.Dim3 = .{ .x = @intCast((sh.ld + keys_a_block - 1) / keys_a_block), .y = @intCast(sh.rows), .z = 1 };
        try launch_.launch(x.scores, .{ .grid = grid, .block = .{ .x = keys_a_block }, .shared = @intCast(sh.h * dim * 2), .pdl = x.pdl }, s, &a);
    }

    /// top i32 [rows, k] and picked i32 [rows] (topk_rows' out); list i32 [rows, hk, cap], counts i32 [rows, hk].
    pub fn runLists(x: *const SparseRows, s: Stream, pos: u64, slots: u64, top: u64, picked: u64, c: Cache, list: u64, counts: u64, l: Lists) !void {
        try checkLists(l, c);
        if (l.rows == 0) return;
        var a: launch_.Args = .{};
        for ([_]u64{ pos, slots, top, picked }) |v| a.add(v);
        for ([_]usize{ l.k, l.sink, l.local }) |v| a.add(@as(i32, @intCast(v)));
        a.add(c.table);
        a.add(@as(i64, @intCast(c.stride)));
        a.add(@as(i32, @intCast(c.tokens)));
        a.add(@as(i64, @intCast(c.ctx)));
        for ([_]u64{ list, counts }) |v| a.add(v);
        a.add(@as(i32, @intCast(l.hk)));
        a.add(@as(i32, @intCast(l.cap)));
        try launch_.launch(x.lists, .{ .grid = .{ .x = @intCast(l.rows), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .pdl = x.pdl }, s, &a);
    }
};

test "the row kernels refuse a short key row, a table without geometry, a list too small for its picks" {
    const c: Cache = .{ .k = 1, .ks = 4 * dim, .ctx = 16384 };
    try checkScores(.{ .rows = 4, .h = 12, .qs = 48 * dim, .ld = 16384, .sink = 8, .local = 128, .scale = 1 }, c);
    try checkLists(.{ .rows = 4, .k = 2048, .sink = 8, .local = 128, .hk = 4, .cap = 2184 }, c);
    var bad = c;
    bad.ks = 64;
    try std.testing.expectError(error.IndexCache, checkScores(.{ .rows = 1, .h = 12, .qs = 48 * dim, .ld = 64, .sink = 0, .local = 0, .scale = 1 }, bad));
    bad = c;
    bad.table = 1;
    try std.testing.expectError(error.IndexCache, checkLists(.{ .rows = 1, .k = 1, .sink = 0, .local = 0, .hk = 1, .cap = 1 }, bad));
    try std.testing.expectError(error.IndexList, checkLists(.{ .rows = 1, .k = 2048, .sink = 8, .local = 128, .hk = 4, .cap = 2183 }, c));
    try std.testing.expectError(error.IndexHeads, checkScores(.{ .rows = 1, .h = 12, .qs = 11 * dim, .ld = 64, .sink = 0, .local = 0, .scale = 1 }, c));
}
