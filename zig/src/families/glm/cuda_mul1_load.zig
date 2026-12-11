//! Whole stored mul1 matrices for GLM's non-expert CUDA projections; no trellis concatenation or K slicing.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_proj.zig");

/// Upload a complete projection, retaining its stored K-major tile order and its own Hadamard scales.
pub fn single(L: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize) !cuda.exl3.Weight {
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.Exl3Shape;
    const t = try L.get(name ++ ".trellis", args);
    if (t.rank != 3 or t.dtype != .i16 or t.dim(0) != k / 16 or t.dim(1) != n / 16)
        return error.BadTrellis;
    const last = t.dim(2);
    const halves = last / 8;
    if (last % 8 != 0 or halves < 2 or halves > 16 or
        cuda.exl3.variantIndex(@intCast(halves), .mul1, 4) == null) return error.UnsupportedExl3Width;
    const bytes = try std.math.mul(usize, try std.math.mul(usize, k / 16, n / 16), last * 2);
    if (t.bytes.len != bytes) return error.BadTrellis;
    const mark = try L.get(name ++ ".mul1", args);
    if (mark.dtype != .i32 or mark.numel() != 1 or mark.bytes.len != 4 or
        std.mem.readInt(u32, mark.bytes[0..4], .little) != core.exl3_load.markers[1].value)
        return error.BadCodebook;
    inline for (.{ ".mcg", ".3inst" }) |suffix| {
        if (try L.has(name ++ suffix, args)) return error.BadCodebook;
    }
    if (try L.has(name ++ ".bias", args)) return error.BadBias;
    const su = try L.get(name ++ ".suh", args);
    const sv = try L.get(name ++ ".svh", args);
    if (!su.is(.f16, &.{k}) or !sv.is(.f16, &.{n}) or su.bytes.len != k * 2 or sv.bytes.len != n * 2)
        return error.BadScales;
    try L.host.appendSlice(L.gpa, t.bytes);
    const trellis = try L.put(name ++ ".trellis", args);
    try L.host.appendSlice(L.gpa, su.bytes);
    const suh = try L.put(name ++ ".suh", args);
    try L.host.appendSlice(L.gpa, sv.bytes);
    const svh = try L.put(name ++ ".svh", args);
    const strides = cuda.exl3.strides(k, n, halves, false);
    const w: cuda.exl3.Weight = .{ .trellis = trellis, .suh = suh, .svh = svh, .k = @intCast(k), .n = @intCast(n), .halves = @intCast(halves), .codebook = .mul1, .stride_k = strides.k, .stride_nb = strides.nb };
    if (@hasField(@TypeOf(L.*), "tools")) {
        const r = L.tools.mul1 orelse return error.FormatNotLoaded;
        try r.reserve(L.stream, w);
    }
    return w;
}

/// Two projections with independent rotations; their rounded outputs occupy consecutive columns of each row.
pub fn pair(L: anytype, comptime first: []const u8, comptime second: []const u8, args: anytype, k: usize, n0: usize, n1: usize) !projection.Proj {
    return .{ .exl3_pair = .{ try single(L, first, args, k, n0), try single(L, second, args, k, n1) } };
}

test {
    _ = @import("cuda_mul1_load_test.zig");
}
