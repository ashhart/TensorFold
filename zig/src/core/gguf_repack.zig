//! Compact affine codes with FP32 metadata, written from the GGUF block-layout definitions for the ten plain quants.
const std = @import("std");
const blocks = @import("gguf_repack_blocks.zig");
pub const validate = blocks.validate;
pub const Kind = @import("gguf_tensor.zig").Kind;
pub const Format = struct { bits: u8, group: usize };
pub fn format(kind: Kind) !Format {
    return switch (kind) {
        .q8_0 => .{ .bits = 8, .group = 32 },
        .q4_0, .q4_1, .q4_k => .{ .bits = 4, .group = 32 },
        .q5_0, .q5_1, .q5_k => .{ .bits = 5, .group = 32 },
        .q6_k => .{ .bits = 6, .group = 16 },
        .q3_k => .{ .bits = 3, .group = 16 },
        .q2_k => .{ .bits = 2, .group = 16 },
        else => error.UnsupportedRepackType,
    };
}
pub const Layout = struct {
    format: Format,
    elements: usize,
    groups: usize,
    words: usize,
};
pub fn layout(kind: Kind, bytes: usize) !Layout {
    const f = try format(kind);
    const block = kind.block();
    if (bytes == 0 or bytes % block.bytes != 0) return error.InvalidBlockLength;
    const n = std.math.mul(usize, bytes / block.bytes, block.values) catch return error.RepackSizeOverflow;
    const words = std.math.mul(usize, n / 32, f.bits) catch return error.RepackSizeOverflow;
    return .{ .format = f, .elements = n, .groups = n / f.group, .words = words };
}
pub const Affine = struct {
    gpa: std.mem.Allocator,
    shape: Layout,
    /// Logical element i occupies bits [i*bits, (i+1)*bits), low bit first; group boundaries need not be words.
    words: []u32,
    scales: []f32,
    biases: []f32,

    pub fn deinit(a: *Affine) void {
        a.gpa.free(a.biases);
        a.gpa.free(a.scales);
        a.gpa.free(a.words);
        a.* = undefined;
    }
};
/// Finite-block repack with owned storage and no narrowing; affine cancellation can change the sign of zero.
pub fn repack(gpa: std.mem.Allocator, kind: Kind, src: []const u8) !Affine {
    const l = try layout(kind, src.len);
    try blocks.validate(kind, src);
    const words = try gpa.alloc(u32, l.words);
    errdefer gpa.free(words);
    const scales = try gpa.alloc(f32, l.groups);
    errdefer gpa.free(scales);
    const biases = try gpa.alloc(f32, l.groups);
    errdefer gpa.free(biases);
    blocks.write(kind, src, l.format.bits, l.format.group, words, scales, biases);
    return .{ .gpa = gpa, .shape = l, .words = words, .scales = scales, .biases = biases };
}
fn overlap(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}
/// All admission checks finish before any write. Inputs and all three outputs must be disjoint.
pub fn into(kind: Kind, src: []const u8, words: []u32, scales: []f32, biases: []f32) !void {
    const l = try layout(kind, src.len);
    if (words.len != l.words or scales.len != l.groups or biases.len != l.groups) return error.InvalidRepackStorage;
    const parts = [_][]const u8{ src, std.mem.sliceAsBytes(words), std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(biases) };
    for (parts, 0..) |a, i| for (parts[i + 1 ..]) |b| {
        if (overlap(a, b)) return error.OverlappingRepackStorage;
    };
    try blocks.validate(kind, src);
    blocks.write(kind, src, l.format.bits, l.format.group, words, scales, biases);
}

fn decodeQ6K(src: *const [210]u8, out: []f32) !void {
    try blocks.validate(.q6_k, src);
    const b = src.*; // Decode must still work if output overwrites the input.
    const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[208..210], .little))));
    const Bytes = @Vector(16, u8);
    const Signed = @Vector(16, i8);
    const Floats = @Vector(16, f32);
    inline for (0..16) |g| {
        const half = g / 8;
        const quarter = g / 2 % 4;
        const lane = 16 * (g % 2);
        const lo: Bytes = b[64 * half + 32 * (quarter % 2) + lane ..][0..16].*;
        const hi: Bytes = b[128 + 32 * half + lane ..][0..16].*;
        const codes = ((lo >> @as(Bytes, @splat(4 * (quarter / 2)))) & @as(Bytes, @splat(15))) |
            (((hi >> @as(Bytes, @splat(2 * quarter))) & @as(Bytes, @splat(3))) << @as(Bytes, @splat(4)));
        const centered = @as(Signed, @intCast(codes)) - @as(Signed, @splat(32));
        const scale = d * @as(f32, @floatFromInt(@as(i8, @bitCast(b[192 + g]))));
        out[g * 16 ..][0..16].* = @as(Floats, @splat(scale)) * @as(Floats, @floatFromInt(centered));
    }
}

/// Decode one Q4_K, Q6_K or Q5_0 block to F32 with the source's rounding and signed zero.
pub fn decodeBlock(comptime kind: Kind, src: []const u8, output: []f32) !void {
    if (kind != .q4_k and kind != .q6_k and kind != .q5_0) return error.UnsupportedRepackType;
    const block = comptime kind.block();
    if (src.len != block.bytes or output.len != block.values) return error.InvalidBlockLength;
    if (kind == .q6_k) return decodeQ6K(src[0..210], output);
    const zero_point: i32 = if (kind == .q5_0) 16 else 0;
    const l = comptime layout(kind, block.bytes) catch unreachable;
    var words: [l.words]u32 = undefined;
    var scales: [l.groups]f32 = undefined;
    var biases: [l.groups]f32 = undefined;
    try into(kind, src, &words, &scales, &biases);
    const bits = l.format.bits;
    for (output, 0..) |*v, i| {
        const at = i * bits;
        const shift: u5 = @intCast(at % 32);
        var code = words[at / 32] >> shift;
        if (@as(usize, shift) + bits > 32) code |= words[at / 32 + 1] << @intCast(32 - @as(usize, shift));
        code &= (@as(u32, 1) << @intCast(bits)) - 1;
        const group = i / l.format.group;
        const centered = @as(i32, @intCast(code)) - zero_point;
        v.* = scales[group] * @as(f32, @floatFromInt(centered));
        if (kind == .q4_k) v.* += biases[group];
    }
}

test {
    _ = @import("gguf_repack_test.zig");
}
