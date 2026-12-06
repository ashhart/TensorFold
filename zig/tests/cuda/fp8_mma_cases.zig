//! Register fragments and bit comparisons shared by the exact device test and its host controls.
const std = @import("std");

pub const lanes = 32;
pub const positions = 24;
pub const byte_cases = positions * 256;
pub const subnormal_cases = 256;
pub const special_cases = 32;
pub const random_cases = 4097;
pub const count = byte_cases + subnormal_cases + special_cases + random_cases;
pub const stages = 3;
pub const seed = 0x5988e4a3f320001;
pub const Fragment = extern struct { a: [4]u32, b: [2]u32, acc: [4]u32 };
pub const accumulators = [_]u32{
    0,          0x80000000, 1,          0x80000001, 0x007fffff, 0x807fffff,
    0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000,
    0x7fc00001, 0x7fc12345, 0xffc54321, 0x7fa00001, 0xffa54321,
};

pub fn eligible(sm: u32) bool {
    return sm == 120 or sm == 121;
}

fn byte(f: Fragment, pos: usize) u8 {
    const word = if (pos < 16) f.a[pos / 4] else f.b[(pos - 16) / 4];
    return @truncate(word >> @as(u5, @intCast((pos % 4) * 8)));
}

fn setByte(f: *Fragment, pos: usize, value: u8) void {
    const word = if (pos < 16) &f.a[pos / 4] else &f.b[(pos - 16) / 4];
    const shift: u5 = @intCast((pos % 4) * 8);
    word.* = (word.* & ~(@as(u32, 255) << shift)) | (@as(u32, value) << shift);
}

/// Every thread receives its raw A/B words and accumulator bits; the shader echoes exactly these inputs.
pub fn fill(out: []Fragment) void {
    std.debug.assert(out.len == count * lanes);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (out, 0..) |*f, i| {
        const c = i / lanes;
        f.* = .{ .a = @splat(0x38383838), .b = @splat(0x38383838), .acc = @splat(0) };
        if (c < byte_cases) {
            setByte(f, c / 256, @truncate(c));
            continue;
        }
        if (c < byte_cases + subnormal_cases) {
            for (0..positions) |pos| setByte(f, pos, (rng.int(u8) & 7) | (rng.int(u8) & 128));
        } else if (c < byte_cases + subnormal_cases + special_cases) {
            const zero: u32 = if (c % 2 == 0) 0 else 0x80808080;
            f.a = @splat(zero);
            f.b = @splat(zero);
        } else {
            for (&f.a) |*v| v.* = rng.int(u32);
            for (&f.b) |*v| v.* = rng.int(u32);
        }
        for (&f.acc, 0..) |*v, j| {
            v.* = if (c >= byte_cases + subnormal_cases + special_cases and c % 2 != 0)
                rng.int(u32)
            else
                accumulators[(i + j) % accumulators.len];
        }
    }
}

/// Compare unsigned words: signed zeros and distinct NaN payloads are deliberately unequal.
pub fn same(got: []align(1) const u32, want: []align(1) const u32) error{MmaBitsDiffer}!void {
    if (got.len != want.len) return error.MmaBitsDiffer;
    for (got, want) |a, b| if (a != b) return error.MmaBitsDiffer;
}

test "FP8 MMA exact: raw comparator rejects a planted bit, zero sign and NaN payload differences" {
    try same(&.{ 0, 0x80000000, 0x7fc00001 }, &.{ 0, 0x80000000, 0x7fc00001 });
    try std.testing.expectError(error.MmaBitsDiffer, same(&.{0}, &.{1}));
    try std.testing.expectError(error.MmaBitsDiffer, same(&.{0}, &.{0x80000000}));
    try std.testing.expectError(error.MmaBitsDiffer, same(&.{0x7fc00001}, &.{0x7fc00002}));
    try std.testing.expectError(error.MmaBitsDiffer, same(&.{0}, &.{}));
}

test "FP8 MMA exact: only the two qualified chip classes run; fragment ABI matches CUDA" {
    for ([_]u32{ 120, 121 }) |sm| try std.testing.expect(eligible(sm));
    for ([_]u32{ 80, 86, 89, 90, 100, 110, 122, 130 }) |sm| try std.testing.expect(!eligible(sm));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(Fragment));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(Fragment, "b"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(Fragment, "acc"));
    try std.testing.expect(count % 4 != 0);
}

test "FP8 MMA exact: all 256 bytes at every operand position and lane; subnormals and accumulators present" {
    const input = try std.testing.allocator.alloc(Fragment, count * lanes);
    defer std.testing.allocator.free(input);
    fill(input);
    for (0..positions) |pos| for (0..256) |value| for (0..lanes) |lane| {
        try std.testing.expectEqual(@as(u8, @intCast(value)), byte(input[(pos * 256 + value) * lanes + lane], pos));
    };
    for (input[byte_cases * lanes ..][0 .. subnormal_cases * lanes]) |f| for (0..positions) |pos| {
        try std.testing.expect(byte(f, pos) & 127 <= 7);
    };
    var seen: [accumulators.len]bool = @splat(false);
    for (input[(byte_cases + subnormal_cases) * lanes ..][0 .. special_cases * lanes]) |f| {
        for (f.acc) |v| for (accumulators, 0..) |pattern, j| {
            if (v == pattern) seen[j] = true;
        };
    }
    for (seen) |found| try std.testing.expect(found);
    try std.testing.expect(input[input.len - 1].a[0] != input[input.len - 2].a[0]);
}
