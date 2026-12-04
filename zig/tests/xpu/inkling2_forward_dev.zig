//! The Dev of Inkling 2's XPU forward: the kernel plans' calls over the xpu package, plus its two copies.
const xpu = @import("xpu");
const base = @import("contract_inkling2_dev.zig");

pub const Context = base.Context;
pub const Module = base.Module;
pub const Kernel = base.Kernel;
pub const Stream = base.Stream;
pub const load = base.load;
pub const unload = base.unload;
pub const kernel = base.kernel;
pub const deinit = base.deinit;
pub const indirect = base.indirect;
pub const dispatch = base.dispatch;

pub fn copy(s: Stream, dst: ?*anyopaque, src: ?*anyopaque, bytes: usize) !void {
    try s.copy(dst, src, bytes);
}

/// The host's bytes are on the card when this returns: the caller's tables live on its stack.
pub fn put(s: Stream, dst: ?*anyopaque, bytes: []const u8) !void {
    try s.copy(dst, bytes.ptr, bytes.len);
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
        try m.upload(s, offset, bytes);
    }

    pub fn free(_: *const Card.Context, m: *Memory) void {
        m.free();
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
        try s.copy(ptr(dst), ptr(src), n);
    }

    pub fn zero(_: *const Pool.Context, s: Pool.Stream, dst: u64, n: u64) !void {
        try s.fill8(ptr(dst), 0, n);
    }

    pub fn sync(_: *const Pool.Context, s: Pool.Stream) !void {
        try s.synchronize();
    }
};
