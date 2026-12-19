//! Atomic ownership handoff for quantized and copied safetensors output buffers.
const std = @import("std");

pub const OutTensor = struct {
    name: []const u8,
    dtype_str: []const u8,
    shape: [6]usize = @splat(0),
    rank: usize = 0,
    data: []u8,
    owned: bool = true,
};

pub fn deinitAll(a: std.mem.Allocator, out_tensors: *std.ArrayList(OutTensor)) void {
    for (out_tensors.items) |ot| {
        a.free(ot.name);
        if (ot.owned) a.free(ot.data);
    }
    out_tensors.deinit(a);
}

/// Transfers ownership of `codes_buf`, `scales_buf`, and `biases_buf` into `out_tensors` atomically.
pub fn commitQuantized(
    a: std.mem.Allocator,
    out_tensors: *std.ArrayList(OutTensor),
    base: []const u8,
    rank: usize,
    w_shape: [6]usize,
    sb_shape: [6]usize,
    codes_buf: []u8,
    scales_buf: []u8,
    biases_buf: []u8,
) !void {
    var committed = false;
    errdefer if (!committed) {
        a.free(codes_buf);
        a.free(scales_buf);
        a.free(biases_buf);
    };
    try out_tensors.ensureUnusedCapacity(a, 3);
    const w_name = try std.fmt.allocPrint(a, "{s}.weight", .{base});
    errdefer a.free(w_name);
    const s_name = try std.fmt.allocPrint(a, "{s}.scales", .{base});
    errdefer a.free(s_name);
    const b_name = try std.fmt.allocPrint(a, "{s}.biases", .{base});
    errdefer a.free(b_name);

    out_tensors.appendAssumeCapacity(.{
        .name = w_name,
        .dtype_str = "U32",
        .shape = w_shape,
        .rank = rank,
        .data = codes_buf,
        .owned = true,
    });
    out_tensors.appendAssumeCapacity(.{
        .name = s_name,
        .dtype_str = "BF16",
        .shape = sb_shape,
        .rank = rank,
        .data = scales_buf,
        .owned = true,
    });
    out_tensors.appendAssumeCapacity(.{
        .name = b_name,
        .dtype_str = "BF16",
        .shape = sb_shape,
        .rank = rank,
        .data = biases_buf,
        .owned = true,
    });
    committed = true;
}

/// Transfers ownership of `name` and `data` into `out_tensors`, freeing both on append OOM.
pub fn commitOwned(
    a: std.mem.Allocator,
    out_tensors: *std.ArrayList(OutTensor),
    name: []const u8,
    dtype_str: []const u8,
    shape: [6]usize,
    rank: usize,
    data: []u8,
) !void {
    errdefer {
        a.free(name);
        a.free(data);
    }
    try out_tensors.append(a, .{
        .name = name,
        .dtype_str = dtype_str,
        .shape = shape,
        .rank = rank,
        .data = data,
        .owned = true,
    });
}
