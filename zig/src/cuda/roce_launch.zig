//! The existing RoCE launch ABI, and its TP2 post tail with unchanged counters, stripe waits and rank order.
const std = @import("std");
const abi = @import("abi.zig");
const launch = @import("launch.zig");
const Gather = @import("roce.zig").Gather;

pub const Post = struct {
    x: u64,
    out: u64,
    post: u64 = 0,
    comb: u64 = 0,
    rows: usize,
    dims: usize,
    hc: bool,

    pub fn bytes(p: Post) usize {
        return p.rows * p.dims * 4;
    }

    pub fn validate(p: Post) !void {
        if (p.rows == 0 or p.rows > 32 or p.dims == 0 or p.dims % 8 != 0 or p.dims > std.math.maxInt(i32)) return error.BadPostShape;
        if (p.x == 0 or p.out == 0 or p.x % 16 != 0 or p.out % 16 != 0) return error.Misaligned;
        if (p.hc and (p.post == 0 or p.comb == 0 or p.post % 4 != 0 or p.comb % 4 != 0)) return error.BadPostShape;
    }
};

pub const Shape = struct { grid: u32, klass: i32 };
pub fn shape(bytes: usize) Shape {
    const need = @max(1, std.math.divCeil(usize, bytes / 16, 1024) catch unreachable);
    const grid: u32 = @intCast(@min(std.math.ceilPowerOfTwo(usize, need) catch 8, 8));
    return .{ .grid = grid, .klass = @intCast(std.math.log2_int(u32, grid)) };
}

/// Appends only the old gather's fourteen arguments, in their unchanged order and C widths.
pub fn arguments(g: *const Gather, a: *launch.Args, send: u64, recv: u64, bytes: usize, s: Shape) void {
    const base = g.region_dev;
    inline for (.{ send, recv, @as(i32, @intCast(bytes / 16)), @as(i32, g.rank), base + g.layout.recv, base + g.layout.flags, base + g.layout.send, base + g.layout.ctrl, @as(i64, @intCast(g.layout.slot_bytes)), g.counters.ptr, s.klass, @as(u32, 100_000_000), @as(i32, @intCast(g.plan.stripes)), @as(i32, g.world) }) |v| a.add(v);
}

pub fn gather(g: *Gather, stream: abi.Stream, send: u64, recv: u64, bytes: usize, post: ?Post) !void {
    if (post) |p| try p.validate();
    if (send % 16 != 0 or recv % 16 != 0) return error.Misaligned;
    const s = shape(bytes);
    var a: launch.Args = .{};
    arguments(g, &a, send, recv, bytes, s);
    if (post) |p| inline for (.{ p.x, p.out, p.post, p.comb, @as(i32, @intCast(p.dims)), @as(i32, @intFromBool(p.hc)) }) |v| a.add(v);
    try launch.launch(if (post != null) g.post_fn.? else g.f, .{ .grid = .{ .x = s.grid }, .block = .{ .x = 512 } }, .{ .handle = stream, .d = g.d }, &a);
    g.gathers += 1;
}

pub fn sumF32(g: *Gather, stream: abi.Stream, values: u64, bytes: usize) !void {
    if (values % 16 != 0) return error.Misaligned;
    const s = shape(bytes);
    var a: launch.Args = .{};
    arguments(g, &a, values, values, bytes, s);
    try launch.launch(g.sum_f32_fn.?, .{ .grid = .{ .x = s.grid }, .block = .{ .x = 512 } }, .{ .handle = stream, .d = g.d }, &a);
    g.gathers += 1;
}
