//! Test rig: a pager over the fake driver with its arena and compute stream, and the copies a forward would queue.
const std = @import("std");
const cuda = @import("cuda");
const budget = @import("budget.zig");
const Pager = @import("pager.zig").Pager;
const gpa = std.testing.allocator;

pub const Rig = struct {
    compute: cuda.Stream,
    arena: cuda.DeviceBuffer,
    pager: *Pager,

    /// The compute stream is made first, so the fake's stream order puts it before the pager's copy stream.
    pub fn init(d: *const cuda.Driver, plan: budget.Budget) !Rig {
        var compute = try cuda.Stream.init(d, true);
        errdefer compute.deinit();
        var arena = try cuda.DeviceBuffer.alloc(d, budget.product(&.{ plan.frames, plan.geometry.page_bytes }) orelse return error.HostKvTooLarge);
        errdefer arena.free();
        const p = try Pager.init(gpa, d, plan, arena.ptr, compute);
        return .{ .compute = compute, .arena = arena, .pager = p };
    }

    pub fn deinit(r: *Rig) void {
        r.pager.deinit();
        r.arena.free();
        r.compute.deinit();
    }

    /// A kernel's write of `src` at `dst`, queued on compute (`src` must outlive the queue).
    pub fn write(r: *const Rig, dst: u64, src: []const u8) !void {
        const d = r.pager.d;
        try d.check(d.api.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, r.compute.handle), "cuMemcpyHtoDAsync");
    }

    /// A kernel's read of `len` bytes at `src`, kept at `dst`, queued on compute.
    pub fn read(r: *const Rig, dst: u64, src: u64, len: usize) !void {
        const d = r.pager.d;
        try d.check(d.api.cuMemcpyDtoDAsync_v2(dst, src, len, r.compute.handle), "cuMemcpyDtoDAsync");
    }
};

/// A small geometry: `layers` layers of `rows` rows of `row` bytes a page.
pub fn geometry(layers: u32, rows: usize, row: usize) budget.Geometry {
    return .{ .page_bytes = layers * rows * row, .layers = layers };
}

/// A paged split with `frames` frames, `host` host pages streamed through a ring of as many, `lookahead` ahead.
pub fn paged(g: budget.Geometry, frames: usize, host: usize, lookahead: u32) budget.Budget {
    return .{ .geometry = g, .frames = frames, .host_pages = host, .ring_pages = host, .lookahead = lookahead };
}

/// Bytes a test knows by position: lane, token and layer, so any misplaced or stale row shows.
pub fn fillRow(out: []u8, lane: usize, token: usize, layer: usize) void {
    for (out, 0..) |*b, i| b.* = @truncate((lane *% 131) +% (token *% 31) +% (layer *% 7) +% i *% 3 +% 1);
}
