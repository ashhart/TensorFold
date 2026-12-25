//! The Dev of Inkling 2's XPU forward: the kernel plans' calls over the xpu package, the weights' card, the state.
const std = @import("std");
const xpu = @import("xpu");

pub const Context = xpu.Context;
pub const Module = xpu.Module;
pub const Kernel = xpu.Kernel;
pub const Stream = xpu.Stream;
pub const replay = @import("xpu_replay.zig");

pub fn load(ctx: *const Context, image: []const u8) !Module {
    return Module.loadNative(ctx, image);
}

pub fn unload(m: *Module) void {
    m.unload();
}

pub fn kernel(m: Module, name: [:0]const u8, local: [3]u32) !Kernel {
    return m.kernel(name, local);
}

pub fn deinit(k: *Kernel) void {
    k.deinit();
}

/// The convs reach the value buffers from the key pointers: the driver is told the kernel reads by address.
pub fn indirect(ctx: *const Context, k: Kernel) !void {
    try @constCast(&ctx.gpu).indirect(k.handle);
}

/// Launches, copies, uploads and pool waits fail once a graph capture would not end (xpu_replay.zig).
pub fn dispatch(k: Kernel, s: Stream, grid: [3]u32, args: anytype) !void {
    try replay.healthy();
    return xpu.launch.dispatch(k, s, grid, args);
}

pub fn copy(s: Stream, dst: ?*anyopaque, src: ?*anyopaque, bytes: usize) !void {
    try replay.healthy();
    try s.copy(dst, src, bytes);
}

/// The host's bytes are on the card when this returns, from a copy kept if a failed wait leaves it running.
pub fn put(s: Stream, dst: ?*anyopaque, bytes: []const u8) !void {
    try replay.healthy();
    try replay.uncaptured();
    const staged = try std.heap.c_allocator.dupe(u8, bytes);
    errdefer if (s.drained()) std.heap.c_allocator.free(staged);
    try s.copy(dst, staged.ptr, staged.len);
    try s.synchronize();
    std.heap.c_allocator.free(staged);
}

/// A queued copy between the card and host memory kept valid until the next sync; never inside a capture.
pub fn hostCopy(s: Stream, dst: ?*anyopaque, src: ?*anyopaque, bytes: usize) !void {
    try replay.healthy();
    try replay.uncaptured();
    try s.copy(dst, src, bytes);
}

/// The card's bytes are in host memory when this returns; never inside a capture, which would freeze the copy.
pub fn readback(s: Stream, dst: ?*anyopaque, src: ?*anyopaque, bytes: usize) !void {
    try replay.healthy();
    try replay.uncaptured();
    try s.copy(dst, src, bytes);
    try s.synchronize();
}

/// The weights loader's card (xpu_weights.zig): Level Zero allocations and uploads, addresses as numbers.
pub const Card = struct {
    /// The experts go into the XPU kernels' tile order at load (xpu_experts_load.zig).
    pub const pack_experts = true;

    pub const Context = xpu.Context;
    pub const Stream = xpu.Stream;
    pub const Memory = xpu.DeviceBuffer;

    pub fn alloc(ctx: *const Card.Context, len: usize) !Memory {
        return xpu.DeviceBuffer.alloc(ctx, len);
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.ptr);
    }

    pub fn upload(_: *const Card.Context, s: Card.Stream, m: Memory, offset: usize, bytes: []const u8) !void {
        try replay.healthy();
        try m.upload(s, offset, bytes);
    }

    pub fn free(_: *const Card.Context, m: *Memory) void {
        m.free();
    }

    pub fn sync(_: *const Card.Context, s: Card.Stream) !void {
        try s.synchronize();
    }
};

/// The stream state's card (xpu_state.zig).
pub const Pool = struct {
    pub const Context = xpu.Context;
    pub const Stream = xpu.Stream;
    pub const Memory = xpu.DeviceBuffer;

    pub fn alloc(ctx: *const Pool.Context, len: usize) !Memory {
        return xpu.DeviceBuffer.alloc(ctx, len);
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.ptr);
    }

    pub fn free(_: *const Pool.Context, m: *Memory) void {
        m.free();
    }

    fn ptr(a: u64) ?*anyopaque {
        return @ptrFromInt(a);
    }

    pub fn copy(_: *const Pool.Context, s: Pool.Stream, dst: u64, src: u64, n: u64) !void {
        try replay.healthy();
        try s.copy(ptr(dst), ptr(src), n);
    }

    pub fn zero(_: *const Pool.Context, s: Pool.Stream, dst: u64, n: u64) !void {
        try replay.healthy();
        try s.fill8(ptr(dst), 0, n);
    }

    pub fn sync(_: *const Pool.Context, s: Pool.Stream) !void {
        try replay.healthy();
        try s.synchronize();
    }
};
