//! sparse_pool.cu for every CUDA family: a two-stage indexer's block summaries, ring and pool (core/sparse_index.zig).
const std = @import("std");
const abi = @import("abi.zig");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const sparse_rows = @import("sparse_rows.zig");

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

pub const dim = sparse_rows.dim;
const keys_a_block = 64;

/// Per stream: a ring of its newest keys as written (row p % ring_rows), the summaries of `blocks` blocks of `block`.
pub const Store = struct { ring: u64, sums: u64, ring_rows: usize, blocks: usize, block: usize };

/// rows' key rows `ks` apart (key head 0 first); pos, slots i32 [rows]; last i32 [rows]: each row's last closed block.
pub const Rows = struct { k: u64, ks: usize, pos: u64, slots: u64, rows: usize, last: u64 };

/// A pool's fine stage: kb picked blocks a row (topk_rows' out over the block scores), P = kb * block tokens scored.
pub const Pool = struct { blocks: u64, picked: u64, kb: usize, block: usize, sink: usize, local: usize };

pub const Unsupported = error{ PoolStore, PoolRows, PoolShape };

pub fn checkStore(st: Store) Unsupported!void {
    if (st.block == 0 or st.block > std.math.maxInt(i32) or st.ring_rows < st.block or st.ring_rows > std.math.maxInt(i32)) return error.PoolStore;
    if (st.blocks == 0) return error.PoolStore;
}

pub fn checkRows(r: Rows) Unsupported!void {
    if (r.ks < dim or r.ks % 8 != 0 or r.rows > std.math.maxInt(i32)) return error.PoolRows;
}

pub fn checkPool(p: Pool, P: usize) Unsupported!void {
    if (p.kb == 0 or p.block == 0 or p.kb * p.block != P or P > std.math.maxInt(i32)) return error.PoolShape;
}

pub const SparsePool = struct {
    mod: Module,
    summaries: Function,
    ring: Function,
    scores: Function,
    positions: Function,
    pdl: bool = false,

    pub fn load(d: *const Driver) !SparsePool {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.sparse_pool);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .summaries = try mod.function("tf_pool_summaries"),
            .ring = try mod.function("tf_pool_ring"),
            .scores = try mod.function("tf_pool_scores"),
            .positions = try mod.function("tf_pool_positions"),
            .pdl = dependentLaunches(d),
        };
    }

    pub fn unload(x: *SparsePool) void {
        x.mod.unload();
    }

    /// Keys as written into the store: closed blocks summarised, then the ring (apart: summaries read ring rows first).
    pub fn write(x: *const SparsePool, s: Stream, r: Rows, st: Store) !void {
        try checkRows(r);
        try checkStore(st);
        if (r.rows == 0) return;
        var a: launch_.Args = .{};
        a.add(r.k);
        a.add(@as(i64, @intCast(r.ks)));
        for ([_]u64{ r.pos, r.slots }) |v| a.add(v);
        a.add(@as(i32, @intCast(r.rows)));
        a.add(st.ring);
        a.add(@as(i32, @intCast(st.ring_rows)));
        a.add(st.sums);
        a.add(@as(i64, @intCast(st.blocks)));
        a.add(@as(i32, @intCast(st.block)));
        a.add(r.last);
        const grid: launch_.Dim3 = .{ .x = @intCast(r.rows), .y = 1, .z = 1 };
        try launch_.launch(x.summaries, .{ .grid = grid, .block = .{ .x = dim }, .pdl = x.pdl }, s, &a);
        var b: launch_.Args = .{};
        b.add(r.k);
        b.add(@as(i64, @intCast(r.ks)));
        for ([_]u64{ r.pos, r.slots }) |v| b.add(v);
        b.add(@as(i32, @intCast(r.rows)));
        b.add(st.ring);
        b.add(@as(i32, @intCast(st.ring_rows)));
        try launch_.launch(x.ring, .{ .grid = grid, .block = .{ .x = dim }, .pdl = x.pdl }, s, &b);
    }

    /// The pool's P tokens a row scored (sparse_rows.Scores' q, h, scale, phi, reduce, round_q); out f32 [rows, P].
    pub fn runScores(x: *const SparsePool, s: Stream, q: u64, c: sparse_rows.Cache, pos: u64, slots: u64, p: Pool, out: u64, counts: u64, sh: sparse_rows.Scores) !void {
        try sparse_rows.checkScores(sh, c);
        try checkPool(p, sh.ld);
        if (sh.rows == 0) return;
        var a: launch_.Args = .{};
        a.add(q);
        a.add(@as(i64, @intCast(sh.qs)));
        a.add(c.k);
        a.add(@as(i64, @intCast(c.ks)));
        for ([_]u64{ pos, slots, c.table }) |v| a.add(v);
        a.add(@as(i64, @intCast(c.stride)));
        a.add(@as(i32, @intCast(c.tokens)));
        a.add(@as(i64, @intCast(c.ctx)));
        for ([_]u64{ p.blocks, p.picked }) |v| a.add(v);
        for ([_]usize{ p.kb, p.block, p.sink, p.local }) |v| a.add(@as(i32, @intCast(v)));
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

    /// top i32 [rows, k] pool indices (topk_rows' out) in place as positions - sink, picked [rows] their counts.
    pub fn runPositions(x: *const SparsePool, s: Stream, top: u64, picked: u64, k: usize, p: Pool, rows: usize) !void {
        if (k == 0 or k > std.math.maxInt(i32) or rows > std.math.maxInt(i32)) return error.PoolShape;
        if (rows == 0) return;
        var a: launch_.Args = .{};
        for ([_]u64{ top, picked }) |v| a.add(v);
        a.add(@as(i32, @intCast(k)));
        a.add(p.blocks);
        for ([_]usize{ p.kb, p.block, p.sink }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(x.positions, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .pdl = x.pdl }, s, &a);
    }
};

test "pool checks take Kolibri's 1,024 blocks of 16 and refuse a ring shorter than a block and a mismatched pool" {
    try checkStore(.{ .ring = 1, .sums = 1, .ring_rows = 16, .blocks = 2048, .block = 16 });
    try std.testing.expectError(error.PoolStore, checkStore(.{ .ring = 1, .sums = 1, .ring_rows = 15, .blocks = 2048, .block = 16 }));
    try std.testing.expectError(error.PoolStore, checkStore(.{ .ring = 1, .sums = 1, .ring_rows = 16, .blocks = 2048, .block = 0 }));
    try checkPool(.{ .blocks = 1, .picked = 1, .kb = 1024, .block = 16, .sink = 8, .local = 128 }, 16384);
    try std.testing.expectError(error.PoolShape, checkPool(.{ .blocks = 1, .picked = 1, .kb = 1024, .block = 16, .sink = 8, .local = 128 }, 16383));
    try checkRows(.{ .k = 1, .ks = 4 * dim, .pos = 1, .slots = 1, .rows = 8192, .last = 1 });
    try std.testing.expectError(error.PoolRows, checkRows(.{ .k = 1, .ks = 64, .pos = 1, .slots = 1, .rows = 1, .last = 1 }));
}
