//! Host tests for affineSpecOf: present but malformed affine metadata refuses instead of panicking or packing as qk4.
const std = @import("std");
const st = @import("safetensors.zig");
const pack = @import("weights_pack.zig");
const RawQuant = @import("weights.zig").RawQuant;

const err = error.InvalidCheckpoint;

// Wrappers keep one test source for trees whose functions do or do not return errors.
fn spec(rq: RawQuant, k: usize) !?pack.AffineSpec {
    return pack.affineSpecOf(rq, k);
}

fn detect(rq: RawQuant, k: usize) !pack.TensorSpec {
    return pack.detectTensorSpec(rq, k, false);
}

fn measure(rq: RawQuant, k: usize) !usize {
    return pack.measureLinear(&.{rq}, rq.n, k, false);
}

fn t2(bytes: []const u8, dtype: st.DType, rows: usize, cols: usize) st.Tensor {
    return .{ .bytes = bytes, .dtype = dtype, .shape = .{ rows, cols, 0, 0, 0, 0 }, .rank = 2 };
}

// Every refusal must come back through affineSpecOf, detectTensorSpec and measureLinear alike.
fn expectRefused(rq: RawQuant, k: usize) !void {
    try std.testing.expectError(err, spec(rq, k));
    try std.testing.expectError(err, detect(rq, k));
    try std.testing.expectError(err, measure(rq, k));
}

// n = 2 rows, k = 64: 4-bit codes are 8 u32 words a row, g64 scales one a row.
var w4: [2 * 8 * 4]u8 = @splat(0);
var sb: [2 * 2 * 2]u8 = @splat(0);

test "affineSpecOf keeps valid and absent metadata as before" {
    const s1 = t2(sb[0..4], .bf16, 2, 1);
    const q4 = try spec(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = s1, .n = 2 }, 64);
    try std.testing.expectEqual(@as(u8, 4), q4.?.bits);
    try std.testing.expectEqual(@as(u16, 64), q4.?.gs);
    try std.testing.expectEqual(pack.TensorSpec.qk4, try detect(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = s1, .n = 2 }, 64));
    // 8-bit g32: 16 words a row, two groups a row.
    var w8: [2 * 16 * 4]u8 = @splat(0);
    const s2 = t2(&sb, .bf16, 2, 2);
    const a8 = try detect(.{ .w = t2(&w8, .u32, 2, 16), .s = s2, .b = s2, .n = 2 }, 64);
    try std.testing.expectEqual(pack.TensorSpec{ .affine = .{ .bits = 8, .gs = 32, .sb_dtype = .bf16 } }, a8);
    // No scales or biases: no affine spec, and the bf16/qk4 choice is unchanged.
    try std.testing.expectEqual(@as(?pack.AffineSpec, null), try spec(.{ .w = t2(&w8, .bf16, 2, 64), .n = 2 }, 64));
    try std.testing.expectEqual(pack.TensorSpec.qk4, try detect(.{ .w = t2(&w8, .bf16, 2, 64), .n = 2 }, 64));
}

test "affineSpecOf refuses rank-0 scales" {
    const s0: st.Tensor = .{ .bytes = sb[0..4], .dtype = .bf16, .rank = 0 };
    const s1 = t2(sb[0..4], .bf16, 2, 1);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s0, .b = s1, .n = 2 }, 64);
}

test "affineSpecOf refuses zero or too many groups" {
    const s_zero = t2(sb[0..0], .bf16, 2, 0);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s_zero, .b = s_zero, .n = 2 }, 64);
    var many: [2 * 128 * 2]u8 = @splat(0);
    const s_many = t2(&many, .bf16, 2, 128);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s_many, .b = s_many, .n = 2 }, 64);
}

test "affineSpecOf refuses a group size over u16" {
    // k = 131072 with one group a row: group size 131072; 4-bit codes are 16384 words a row.
    const w = try std.testing.allocator.alloc(u8, 16384 * 4);
    defer std.testing.allocator.free(w);
    const s1 = t2(sb[0..2], .bf16, 1, 1);
    try expectRefused(.{ .w = t2(w, .u32, 1, 16384), .s = s1, .b = s1, .n = 1 }, 131072);
}

test "affineSpecOf refuses bits out of range" {
    const s1 = t2(sb[0..4], .bf16, 2, 1);
    // one word for two rows of 64 codes: zero bits.
    try expectRefused(.{ .w = t2(w4[0..4], .u32, 1, 1), .s = s1, .b = s1, .n = 2 }, 64);
    // 64 words a row: 32 bits.
    var wide: [2 * 64 * 4]u8 = @splat(0);
    try expectRefused(.{ .w = t2(&wide, .u32, 2, 64), .s = s1, .b = s1, .n = 2 }, 64);
}

test "affineSpecOf refuses short scales or biases" {
    const s1 = t2(sb[0..4], .bf16, 2, 1);
    const short = t2(sb[0..2], .bf16, 1, 1);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = short, .b = s1, .n = 2 }, 64);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = short, .n = 2 }, 64);
}

test "affineSpecOf refuses missing weight, zero rows, and overflowing shapes" {
    const s1 = t2(sb[0..4], .bf16, 2, 1);
    try expectRefused(.{ .w = null, .s = s1, .b = s1, .n = 2 }, 64);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = s1, .n = 0 }, 64);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = s1, .n = std.math.maxInt(usize) / 2 }, 64);

    const ovf_s = st.Tensor{ .bytes = sb[0..4], .dtype = .bf16, .shape = .{ std.math.maxInt(usize), 2, 1, 0, 0, 0 }, .rank = 3 };
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = ovf_s, .b = s1, .n = 2 }, 64);
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = s1, .b = ovf_s, .n = 2 }, 64);

    const bad_rank = st.Tensor{ .bytes = sb[0..4], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 7 };
    try expectRefused(.{ .w = t2(&w4, .u32, 2, 8), .s = bad_rank, .b = s1, .n = 2 }, 64);
}
