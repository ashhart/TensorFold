//! DFlash2 norm arithmetic ignores NaN payloads; repeats, copies and all other words stay byte exact.
const std = @import("std");

pub fn exact(want: []const u8, got: []const u8) !void {
    if (!std.mem.eql(u8, want, got)) return error.DFlash2MetalBits;
}

/// CPU and Metal arithmetic can quiet NaNs differently; neither payload nor sign is a norm result contract.
pub fn norm(want: []const u8, got: []const u8) !void {
    if (want.len != got.len or want.len % 2 != 0) return error.DFlash2MetalBits;
    var i: usize = 0;
    while (i < want.len) : (i += 2) {
        const w = std.mem.readInt(u16, want[i..][0..2], .little);
        const g = std.mem.readInt(u16, got[i..][0..2], .little);
        if (canonical(w) != canonical(g)) return error.DFlash2MetalBits;
    }
}

fn canonical(word: u16) u16 {
    return if ((word & 0x7fff) > 0x7f80) 0x7fc0 else word;
}

fn bytes(words: []const u16) []const u8 {
    return std.mem.sliceAsBytes(words);
}

test "DFlash2 norm bits: the reported NaN payload mismatch follows Metal arithmetic conventions" {
    const want = [_]u16{ 0x7fc1, 0xffc5, 0x3f80, 0x8000, 0x7f80, 0xff80 };
    const got = [_]u16{ 0x7fc0, 0x7fc0, 0x3f80, 0x8000, 0x7f80, 0xff80 };
    try norm(bytes(&want), bytes(&got));
    try norm(bytes(&got), bytes(&want));
    try std.testing.expectError(error.DFlash2MetalBits, exact(bytes(&want), bytes(&got)));
}

test "DFlash2 norm bits: every BF16 encoding keeps finite bits and nonfinite classes" {
    for (0..0x10000) |i| {
        const word: u16 = @intCast(i);
        const want = [_]u16{word};
        try norm(bytes(&want), bytes(&want));
        if ((word & 0x7fff) > 0x7f80) {
            try norm(bytes(&want), bytes(&[_]u16{0x7fc0}));
            try std.testing.expectError(error.DFlash2MetalBits, norm(bytes(&want), bytes(&[_]u16{0x7f80})));
            try std.testing.expectError(error.DFlash2MetalBits, norm(bytes(&want), bytes(&[_]u16{0})));
        } else {
            const changed = [_]u16{word ^ 1};
            try std.testing.expectError(error.DFlash2MetalBits, norm(bytes(&want), bytes(&changed)));
            try std.testing.expectError(error.DFlash2MetalBits, norm(bytes(&want), bytes(&[_]u16{0x7fc0})));
        }
    }
}

test "DFlash2 norm bits: zero signs, infinity signs, lengths and incomplete words stay distinct" {
    for ([_][2]u16{ .{ 0, 0x8000 }, .{ 0x7f80, 0xff80 }, .{ 0x7f80, 0x7f7f } }) |pair| {
        try std.testing.expectError(error.DFlash2MetalBits, norm(bytes(&[_]u16{pair[0]}), bytes(&[_]u16{pair[1]})));
    }
    try std.testing.expectError(error.DFlash2MetalBits, norm(&.{ 0xc1, 0x7f }, &.{0xc0}));
    try std.testing.expectError(error.DFlash2MetalBits, norm(&.{0xc1}, &.{0xc1}));
    try norm(&.{}, &.{});
}
