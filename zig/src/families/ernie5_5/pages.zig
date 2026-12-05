//! ERNIE 5.5's DSA latent rows on one core kv_pool: a page holds 512 positions of every DSA layer, one part a layer.
const std = @import("std");
const cuda = @import("cuda");
const kv = @import("core").kv_pool;
const window = @import("window.zig");

const DeviceBuffer = cuda.DeviceBuffer;

pub const Paging = struct {
    pool: kv.Pool,
    arena: DeviceBuffer,
    layers: usize,
    row: usize, // a latent row's bytes

    pub const rows = 512;

    /// A pool of `count` pages for `layers` DSA layers of `row`-byte rows, every row in i32 for the merge's lists.
    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, layers: usize, row: usize, count: usize) !Paging {
        if (layers == 0) return error.NoDsaLayers;
        try window.checkPages(.{ .pt = 1, .rows = rows, .step = layers * rows }, count);
        var arena = try DeviceBuffer.alloc(d, count * layers * rows * row);
        errdefer arena.free();
        return .{ .pool = try kv.Pool.init(gpa, count, layers * rows * row), .arena = arena, .layers = layers, .row = row };
    }

    pub fn deinit(p: *Paging) void {
        p.pool.deinit();
        p.arena.free();
    }

    /// Rows a page id steps over: a page's rows across its layers.
    pub fn step(p: *const Paging) usize {
        return p.layers * rows;
    }

    pub fn pages(positions: usize) usize {
        return (positions + rows - 1) / rows;
    }

    /// Layer j's part of page 0: its base, a position's row at window.onPages's.
    pub fn base(p: *const Paging, j: usize) u64 {
        return p.arena.ptr + j * rows * p.row;
    }

    /// The free pages in a seeded random order, taken in that order, so a stream's table is not a run.
    pub fn shuffle(p: *Paging, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().shuffle(u32, p.pool.free[0..p.pool.nfree]);
    }

    /// `n` pages promised to `lease` and taken now, their ids written to `table` (i32 [n] on the device).
    pub fn take(p: *Paging, d: *const cuda.Driver, lease: *kv.Lease, table: u64, n: usize) !void {
        try p.pool.promise(lease, n);
        var up: Upload = .{ .d = d, .table = table };
        try p.pool.cover(lease, n, .{ .ctx = &up, .write = Upload.write });
    }
};

/// A stream's table on the device: the pool's new ids written at their entries.
const Upload = struct {
    d: *const cuda.Driver,
    table: u64,

    fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
        const u: *Upload = @ptrCast(@alignCast(ctx));
        const b: DeviceBuffer = .{ .d = u.d, .ptr = u.table + from * 4, .len = (ids.len - from) * 4, .borrowed = true };
        try b.upload(0, std.mem.sliceAsBytes(ids[from..]));
    }
};
