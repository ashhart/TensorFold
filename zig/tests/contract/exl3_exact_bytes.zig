//! Complete predecessor-byte comparison for a kernel that replaces another, with a planted one-word control.
const std = @import("std");

/// The 16-bit words of `got` that differ from `want`; unequal, odd or empty buffers have nothing to compare.
pub fn differing(got: []const u8, want: []const u8) !usize {
    if (got.len == 0 or got.len != want.len or got.len % 2 != 0) return error.PredecessorBytesUnmatched;
    var n: usize = 0;
    var i: usize = 0;
    while (i < got.len) : (i += 2) n += @intFromBool(!std.mem.eql(u8, got[i..][0..2], want[i..][0..2]));
    return n;
}

/// Every word of `got` equals the predecessor's, and a copy of `got` with its middle word changed is refused.
pub fn require(a: std.mem.Allocator, got: []const u8, want: []const u8) !void {
    if (try differing(got, want) != 0) return error.PredecessorBytesDiffer;
    const planted = try a.dupe(u8, got);
    defer a.free(planted);
    planted[(got.len / 4) * 2] ^= 1;
    if (try differing(planted, want) != 1) return error.ControlNotRefused;
}
