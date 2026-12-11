//! Checked projector binding; callers supply checkpoint names rather than an unverified family namespace.
const std = @import("std");
const st = @import("safetensors");
const Config = @import("config.zig").Config;
pub const Names = struct { norm_weight: []const u8, norm_bias: []const u8, projection: []const u8, bias: []const u8 };

/// Views borrow their source's backing storage; keep it alive while projecting.
pub const Weights = struct {
    norm_weight: st.Tensor,
    norm_bias: st.Tensor,
    projection: st.Tensor,
    bias: st.Tensor,

    pub fn validate(w: Weights, c: Config) !void {
        const norm = try c.normWidth();
        try check(w.norm_weight, &.{norm});
        try check(w.norm_bias, &.{norm});
        try check(w.projection, &.{ c.text.hidden, try c.mergedWidth() });
        try check(w.bias, &.{c.text.hidden});
    }
};

pub fn value(tensor: st.Tensor, index: usize) f64 {
    return switch (tensor.dtype) {
        .f64 => @bitCast(std.mem.readInt(u64, tensor.bytes[index * 8 ..][0..8], .little)),
        .f32 => @as(f32, @bitCast(std.mem.readInt(u32, tensor.bytes[index * 4 ..][0..4], .little))),
        .bf16 => @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, tensor.bytes[index * 2 ..][0..2], .little)) << 16)),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, tensor.bytes[index * 2 ..][0..2], .little))),
        else => unreachable,
    };
}

fn check(tensor: st.Tensor, shape: []const usize) !void {
    if (tensor.rank != shape.len or !std.mem.eql(usize, tensor.shape[0..tensor.rank], shape)) return error.TensorShape;
    switch (tensor.dtype) {
        .f64, .f32, .bf16, .f16 => {},
        else => return error.TensorDtype,
    }
    var count: usize = 1;
    for (shape) |dim| count = std.math.mul(usize, count, dim) catch return error.TensorShape;
    const bytes = std.math.mul(usize, count, tensor.dtype.size()) catch return error.TensorShape;
    if (tensor.bytes.len != bytes) return error.TensorShape;
    for (0..count) |i| if (!std.math.isFinite(value(tensor, i))) return error.NonFiniteWeight;
}

pub fn load(c: Config, source: anytype, names: Names) !Weights {
    try c.validate();
    const all = [_][]const u8{ names.norm_weight, names.norm_bias, names.projection, names.bias };
    for (all, 0..) |name, i| {
        if (name.len == 0) return error.TensorNames;
        for (all[0..i]) |earlier| if (std.mem.eql(u8, name, earlier)) return error.TensorNames;
    }
    const result: Weights = .{
        .norm_weight = source.get(names.norm_weight) orelse return error.MissingTensor,
        .norm_bias = source.get(names.norm_bias) orelse return error.MissingTensor,
        .projection = source.get(names.projection) orelse return error.MissingTensor,
        .bias = source.get(names.bias) orelse return error.MissingTensor,
    };
    try result.validate(c);
    return result;
}
