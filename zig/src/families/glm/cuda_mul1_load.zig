//! Whole stored mul1 matrices for GLM's non-expert CUDA projections; no trellis concatenation or K slicing.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const projection = @import("cuda_proj.zig");
const Span = @import("cuda_shard.zig").Span;
const mlp = @import("cuda_mlp.zig");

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

/// A rank's inputs `ks` and outputs `ns` of a K x N projection: whole blocks of a FITQ record, all of an EXL3 trellis.
pub fn cut(L: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize, ks: Span, ns: Span) !cuda.exl3.Weight {
    if (@hasField(@TypeOf(L.*), "fitq")) if (L.fitq) |p| return @import("cuda_fitq_load.zig").cut(L, p, name, args, k, n, ks, ns);
    if (ks.len() != k or ns.len() != n) return error.Exl3Shape;
    return single(L, name, args, k, n);
}

/// `pair` by one rank's outputs `ns` of each (gate and up); FITQ's take the scratch of one launch for both.
pub fn pairCut(L: anytype, comptime first: []const u8, comptime second: []const u8, args: anytype, k: usize, n: usize, ns: Span) !projection.Proj {
    const all: Span = .{ .lo = 0, .hi = k };
    const ws = [2]cuda.exl3.Weight{ try cut(L, first, args, k, n, all, ns), try cut(L, second, args, k, n, all, ns) };
    if (ws[0].halves > cuda.exl3.fitq) if (@hasField(@TypeOf(L.*), "tools")) if (L.tools.mul1) |r| try r.reservePair(L.stream, ws);
    return .{ .exl3_pair = ws };
}

/// Layer `i`'s dense MLP by this rank's rows.
pub fn dense(L: anytype, i: u32) !mlp.Layer {
    const c = &L.w.config;
    const s = L.w.share.dense;
    const gu = try pairCut(L, "layers.{d}.mlp.gate_proj", "layers.{d}.mlp.up_proj", .{i}, c.hidden, c.dense_inter, s);
    const down = try cut(L, "layers.{d}.mlp.down_proj", .{i}, c.dense_inter, c.hidden, s, .{ .lo = 0, .hi = c.hidden });
    return .{ .w = .{ .exl3 = .{ .gu = gu.exl3_pair, .down = down } }, .width = s.len(), .dims = c.hidden, .limit = c.swiglu_limit };
}

test {
    _ = @import("cuda_mul1_load_test.zig");
}
