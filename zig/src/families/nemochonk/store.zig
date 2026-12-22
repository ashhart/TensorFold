//! Named GPU tensors with dtype and shape validation.
const std = @import("std");
const mtl = @import("metal");

pub const Ref = struct {
    buf: mtl.Buffer,
    off: usize = 0,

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
    i16,
    i32,
    f32,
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
    shape: [4]u32 = .{ 1, 1, 1, 1 },
    rank: u8 = 1,

    pub fn count(t: Tensor) usize {
        var n: usize = 1;
        for (t.shape[0..t.rank]) |d| n *= d;
        return n;
    }

    pub fn bytes(t: Tensor) usize {
        return t.count() * t.dtype.size();
    }

    pub fn expect(t: Tensor, dtype: DType, shape: []const u32) !void {
        if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape)) {
            std.log.err("nemochonk tensor is {s} {any}, expected {s} {any}", .{ @tagName(t.dtype), t.shape[0..t.rank], @tagName(dtype), shape });
            return error.TensorShape;
        }
    }
};

pub const Source = struct {
    ptr: *anyopaque,
    getFn: *const fn (ptr: *anyopaque, name: []const u8, dtype: DType, shape: []const u32, optional: bool) anyerror!?Tensor,
    /// The copies queued so far are done (`last`: no tensor is read or copied any more).
    flushedFn: ?*const fn (ptr: *anyopaque, last: bool) void = null,

    pub fn flushed(s: Source, last: bool) void {
        if (s.flushedFn) |f| f(s.ptr, last);
    }

    pub fn get(s: Source, name: []const u8, dtype: DType, shape: []const u32) !Tensor {
        return (try s.getFn(s.ptr, name, dtype, shape, false)) orelse return error.MissingTensor;
    }

    pub fn getOptional(s: Source, name: []const u8, dtype: DType, shape: []const u32) !?Tensor {
        return try s.getFn(s.ptr, name, dtype, shape, true);
    }
};
