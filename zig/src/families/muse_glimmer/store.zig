//! Named GPU tensors with dtype and shape validation for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,
    /// Set only on a GGUF Q4_K projection: `Kernels.dense`, `qkvg` and `gateUpSwiglu` hand it to these kernels.
    q4k: ?*const @import("q4k_kernels.zig").Kernels = null,

    pub fn at(r: Ref, bytes: usize) Ref {
        return .{ .buf = r.buf, .off = r.off + bytes };
    }

    pub fn gpuAddress(r: Ref) u64 {
        return r.buf.gpuAddress() + r.off;
    }
};

pub const DType = enum {
    bf16,
    f16,
    f32,
    i16,
    i32,
    u8,

    pub fn size(d: DType) usize {
        return switch (d) {
            .bf16, .f16, .i16 => 2,
            .f32, .i32 => 4,
            .u8 => 1,
        };
    }
};

pub const Tensor = struct {
    ref: Ref,
    dtype: DType,
    shape: [3]u32 = .{ 1, 1, 1 },
    rank: u8 = 1,
    host: ?[]const u8 = null,
    host_is_mmap: bool = false,
    repacked_nax: bool = false,

    pub fn count(t: Tensor) usize {
        var n: usize = 1;
        for (t.shape[0..t.rank]) |d| n *= d;
        return n;
    }

    pub fn bytes(t: Tensor) usize {
        return t.count() * t.dtype.size();
    }

    pub fn hostBytes(t: Tensor) []const u8 {
        if (t.host) |h| return h;
        return t.ref.buf.contents()[t.ref.off .. t.ref.off + t.bytes()];
    }

    pub fn expect(t: Tensor, dtype: DType, shape: []const u32) !void {
        if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape)) {
            std.log.err("muse_glimmer tensor is {s} {any}, expected {s} {any}", .{ @tagName(t.dtype), t.shape[0..t.rank], @tagName(dtype), shape });
            return error.TensorShape;
        }
    }
};

pub const Source = struct {
    ptr: *anyopaque,
    getFn: *const fn (ptr: *anyopaque, name: []const u8, dtype: ?DType, shape: []const u32, optional: bool) anyerror!?Tensor,

    pub fn get(s: Source, name: []const u8, dtype: DType, shape: []const u32) !Tensor {
        return (try s.getFn(s.ptr, name, dtype, shape, false)) orelse return error.MissingTensor;
    }

    pub fn getOptional(s: Source, name: []const u8, dtype: DType, shape: []const u32) !?Tensor {
        return try s.getFn(s.ptr, name, dtype, shape, true);
    }

    pub fn getAny(s: Source, name: []const u8, shape: []const u32) !Tensor {
        return (try s.getFn(s.ptr, name, null, shape, false)) orelse return error.MissingTensor;
    }

    pub fn getAnyOptional(s: Source, name: []const u8, shape: []const u32) !?Tensor {
        return try s.getFn(s.ptr, name, null, shape, true);
    }
};

/// Advises the OS to read `host` sequentially (improves cold shard load without hurting warm page cache).
pub fn adviseSequential(host: []const u8) void {
    if (host.len == 0) return;
    const page = std.heap.pageSize();
    const base = @intFromPtr(host.ptr);
    const end = base + host.len;
    const lo = std.mem.alignForward(usize, base, page);
    const hi = std.mem.alignBackward(usize, end, page);
    if (hi > lo) _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.SEQUENTIAL);
}

/// Advises the OS to drop clean mmap pages strictly inside `host` after GPU repack.
pub fn evictMmapPages(host: []const u8) void {
    if (host.len == 0) return;
    const page = std.heap.pageSize();
    const base = @intFromPtr(host.ptr);
    const end = base + host.len;
    const lo = std.mem.alignForward(usize, base, page);
    const hi = std.mem.alignBackward(usize, end, page);
    if (hi > lo) _ = std.c.madvise(@ptrFromInt(lo), hi - lo, std.c.MADV.DONTNEED);
}
