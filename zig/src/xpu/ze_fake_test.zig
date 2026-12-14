//! Host tests' Level Zero stand-in: each launch with its argument bytes, and host memory standing in for the device's.
const std = @import("std");
const ze = @import("ze");

pub const max_args = 16;

/// One recorded launch: the kernel handle, its groups and each argument's size and bytes (pointers and scalars).
pub const Launch = struct {
    k: usize = 0,
    groups: ze.GroupCount = .{ .x = 0 },
    n: usize = 0,
    size: [max_args]usize = @splat(0),
    bytes: [max_args][8]u8 = @splat(@splat(0)),
};

pub var launches: [64]Launch = undefined;
pub var count: usize = 0;
var pending: Launch = .{};

pub fn reset() void {
    count = 0;
    pending = .{};
}

fn setArg(k: ze.H, i: u32, size: usize, v: ?*const anyopaque) callconv(.c) u32 {
    if (pending.n != 0 and pending.k != @intFromPtr(k)) return 1;
    if (i >= max_args or size > 8) return 2;
    pending.k = @intFromPtr(k);
    pending.size[i] = size;
    @memcpy(pending.bytes[i][0..size], @as([*]const u8, @ptrCast(v.?))[0..size]);
    pending.n = @max(pending.n, i + 1);
    return 0;
}

fn appendLaunch(_: ze.H, k: ze.H, g: *const ze.GroupCount, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    if (pending.k != @intFromPtr(k) or count == launches.len) return 3;
    pending.groups = g.*;
    launches[count] = pending;
    count += 1;
    pending = .{};
    return 0;
}

fn allocDevice(_: ze.H, _: *const ze.DeviceAllocDesc, size: usize, _: usize, _: ze.H, p: *?*anyopaque) callconv(.c) u32 {
    p.* = std.c.malloc(@max(size, 1));
    return if (p.* == null) 4 else 0;
}

fn allocHost(_: ze.H, _: *const ze.HostAllocDesc, size: usize, _: usize, p: *?*anyopaque) callconv(.c) u32 {
    p.* = std.c.malloc(@max(size, 1));
    return if (p.* == null) 4 else 0;
}

fn free(_: ze.H, p: ?*anyopaque) callconv(.c) u32 {
    std.c.free(p);
    return 0;
}

fn copy(_: ze.H, dst: ?*anyopaque, src: ?*const anyopaque, n: usize, _: ze.H, _: u32, _: ?[*]ze.H) callconv(.c) u32 {
    @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
    return 0;
}

fn sync(_: ze.H, _: u64) callconv(.c) u32 {
    return 0;
}

/// A Gpu whose table records launches and serves memory from the C heap; `release` frees what it handed out.
pub fn gpu() ze.Gpu {
    var g: ze.Gpu = undefined;
    g.api = undefined;
    g.api.zeKernelSetArgumentValue = setArg;
    g.api.zeCommandListAppendLaunchKernel = appendLaunch;
    g.api.zeMemAllocDevice = allocDevice;
    g.api.zeMemAllocHost = allocHost;
    g.api.zeMemFree = free;
    g.api.zeCommandListAppendMemoryCopy = copy;
    g.api.zeCommandListHostSynchronize = sync;
    g.context = null;
    g.device = null;
    g.owned = .{};
    return g;
}

pub fn release(g: *ze.Gpu) void {
    var it = g.owned.mems.keyIterator();
    while (it.next()) |p| std.c.free(@ptrFromInt(p.*));
    g.owned.mems.deinit(std.heap.c_allocator);
}

/// Distinct fake handles for every kernel field of `K`, so a recorded launch names the field it used.
pub fn kernels(comptime K: type) K {
    var k: K = undefined;
    inline for (@typeInfo(K).@"struct".field_names, 0..) |name, i| {
        const at = 0x1000 + 0x100 * i;
        if (@typeInfo(@TypeOf(@field(k, name))) == .array) {
            for (&@field(k, name), 1..) |*h, j| h.* = @ptrFromInt(at + 0x10 * j);
        } else @field(k, name) = @ptrFromInt(at);
    }
    return k;
}

/// The recorded launch `i` used kernel `k`, on `groups`, with exactly `args` (sizes and bytes, in order).
pub fn expectLaunch(i: usize, k: ze.H, groups: ze.GroupCount, args: anytype) !void {
    try std.testing.expect(i < count);
    const l = launches[i];
    try std.testing.expectEqual(@intFromPtr(k), l.k);
    try std.testing.expectEqual(groups, l.groups);
    try std.testing.expectEqual(args.len, l.n);
    inline for (args, 0..) |v, at| {
        const b = std.mem.asBytes(&v);
        try std.testing.expectEqual(b.len, l.size[at]);
        try std.testing.expectEqualSlices(u8, b, l.bytes[at][0..b.len]);
    }
}
