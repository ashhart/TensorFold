//! Qualification refuses fallback-only observations, empty comparisons and any differing 16-bit word.
const std = @import("std");
pub const Words = struct { differing: usize = 0, total: usize = 0 };

pub fn count(got: []const u8, want: []const u8) !Words {
    if (got.len == 0 or got.len != want.len or got.len % 2 != 0) return error.Qwen4BlockNoWords;
    var out: Words = .{};
    var i: usize = 0;
    while (i < got.len) : (i += 2) {
        out.total += 1;
        out.differing += @intFromBool(!std.mem.eql(u8, got[i..][0..2], want[i..][0..2]));
    }
    return out;
}

pub fn requireEqual(got: []const u8, want: []const u8, nax: bool, block_launches: usize) !Words {
    if (!nax or block_launches == 0) return error.Qwen4BlockPathNotObserved;
    const words = try count(got, want);
    if (words.differing != 0) return error.Qwen4BlockNaxMismatch;
    return words;
}

test "Qwen4 M5 byte gate: nonzero observations, actual paths and every word including NaN payloads" {
    const t = std.testing;
    const want = [_]u8{ 0xc0, 0x7f, 0x80, 0x7f, 0, 0x80, 0x80, 0x3f };
    const result = try requireEqual(&want, &want, true, 1);
    try t.expectEqual(@as(usize, 4), result.total);
    try t.expectEqual(@as(usize, 0), result.differing);
    for (0..want.len) |i| {
        var changed = want;
        changed[i] ^= 1;
        try t.expectEqual(@as(usize, 1), (try count(&changed, &want)).differing);
        try t.expectError(error.Qwen4BlockNaxMismatch, requireEqual(&changed, &want, true, 1));
    }
    try t.expectError(error.Qwen4BlockPathNotObserved, requireEqual(&want, &want, false, 1));
    try t.expectError(error.Qwen4BlockPathNotObserved, requireEqual(&want, &want, true, 0));
    try t.expectError(error.Qwen4BlockNoWords, requireEqual(&.{}, &.{}, true, 1));
    try t.expectError(error.Qwen4BlockNoWords, requireEqual(&want, want[0..2], true, 1));
    try t.expectError(error.Qwen4BlockNoWords, requireEqual(want[0..1], want[0..1], true, 1));
}
