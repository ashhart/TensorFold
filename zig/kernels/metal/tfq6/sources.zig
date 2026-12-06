//! One owner for the production TFQ6 library and its Metal encoder ABI.
const std = @import("std");
pub const source = @embedFile("tfq6.metal") ++
    @embedFile("tfq6_part1.metal") ++
    @embedFile("tfq6_part2.metal") ++
    @embedFile("tfq6_part3.metal") ++
    @embedFile("tfq6_part4.metal");

pub const Params = extern struct {
    rows: u32,
    top_k: u32,
    n: u32,
    k: u32,
    orig_n: u32,
    orig_k: u32,
    add_res: u32 = 0,
    eps: f32 = 0,
    act_mode: u32 = 1,
    cap0: f32 = 0,
    cap1: f32 = 0,
};

pub fn encoderBytes(p: *const Params) []const u8 {
    return std.mem.asBytes(p);
}

test "TFQ6 encoder is 44 bytes with activation at 32 36 40" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 44), @sizeOf(Params));
    try t.expectEqual(@as(usize, 32), @offsetOf(Params, "act_mode"));
    try t.expectEqual(@as(usize, 36), @offsetOf(Params, "cap0"));
    try t.expectEqual(@as(usize, 40), @offsetOf(Params, "cap1"));
    const p: Params = .{ .rows = 1, .top_k = 8, .n = 2304, .k = 4608, .orig_n = 2304, .orig_k = 4608, .act_mode = 2, .cap0 = 4, .cap1 = 25 };
    const bytes = encoderBytes(&p);
    try t.expectEqual(@as(usize, 44), bytes.len);
    try t.expectEqual(@as(u32, 2), std.mem.readInt(u32, bytes[32..36], .little));
    try t.expectEqual(@as(f32, 4), @as(f32, @bitCast(std.mem.readInt(u32, bytes[36..40], .little))));
    try t.expectEqual(@as(f32, 25), @as(f32, @bitCast(std.mem.readInt(u32, bytes[40..44], .little))));
}

fn activationMatches(bytes: []const u8, mode: u32, cap0: f32, cap1: f32) bool {
    return bytes.len == 44 and std.mem.readInt(u32, bytes[32..36], .little) == mode and
        std.mem.readInt(u32, bytes[36..40], .little) == @as(u32, @bitCast(cap0)) and
        std.mem.readInt(u32, bytes[40..44], .little) == @as(u32, @bitCast(cap1));
}

test "TFQ6 encoder controls reject truncated ABI wrong mode and wrong caps" {
    var p: Params = .{ .rows = 1, .top_k = 8, .n = 2304, .k = 4608, .orig_n = 2304, .orig_k = 4608, .act_mode = 2, .cap0 = 4, .cap1 = 25 };
    try std.testing.expect(activationMatches(encoderBytes(&p), 2, 4, 25));
    try std.testing.expect(!activationMatches(encoderBytes(&p)[0..32], 2, 4, 25));
    p.act_mode = 1;
    try std.testing.expect(!activationMatches(encoderBytes(&p), 2, 4, 25));
    p.act_mode = 2;
    p.cap0 = 1;
    try std.testing.expect(!activationMatches(encoderBytes(&p), 2, 4, 25));
    p.cap0 = 4;
    p.cap1 = 1;
    try std.testing.expect(!activationMatches(encoderBytes(&p), 2, 4, 25));
}
