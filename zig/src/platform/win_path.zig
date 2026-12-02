//! Windows' long-path form: a full path past MAX_PATH opens only as \\?\C:\... or \\?\UNC\server\share\...
const std = @import("std");

/// CreateFileW's limit without the long form: 260 units, its terminating zero included.
pub const max_path = 260;

/// CreateDirectoryW's limit without the long form: a new folder also keeps room for its short name.
pub const max_dir = 248;

/// Whether a converted path of `len` units needs the long form (it is past what CreateFileW takes as written).
pub fn needsLong(len: usize) bool {
    return len >= max_path;
}

/// Whether a folder path of `len` units needs the long form to be created.
pub fn needsLongDir(len: usize) bool {
    return len >= max_dir;
}

/// `full` (normalized, absolute, backslashes) in the long form into `out`, and its length; null if it does not fit.
pub fn extend(out: []u16, full: []const u16) ?usize {
    const already = std.unicode.utf8ToUtf16LeStringLiteral("\\\\?\\");
    const device = std.unicode.utf8ToUtf16LeStringLiteral("\\\\.\\");
    if (std.mem.startsWith(u16, full, already) or std.mem.startsWith(u16, full, device)) return copy(out, &.{full});
    const unc = std.unicode.utf8ToUtf16LeStringLiteral("\\\\");
    if (std.mem.startsWith(u16, full, unc)) return copy(out, &.{ std.unicode.utf8ToUtf16LeStringLiteral("\\\\?\\UNC\\"), full[2..] });
    return copy(out, &.{ already, full });
}

fn copy(out: []u16, parts: []const []const u16) ?usize {
    var n: usize = 0;
    for (parts) |p| {
        if (n + p.len > out.len) return null;
        @memcpy(out[n..][0..p.len], p);
        n += p.len;
    }
    return n;
}

fn utf16(a: std.mem.Allocator, s: []const u8) ![]u16 {
    return std.unicode.utf8ToUtf16LeAlloc(a, s);
}

test "a long drive path gets \\\\?\\, a UNC path \\\\?\\UNC\\, and a long form already written stays as it is" {
    const a = std.testing.allocator;
    var out: [600]u16 = undefined;
    const cases = [_][2][]const u8{
        .{ "C:\\models\\a\\b", "\\\\?\\C:\\models\\a\\b" },
        .{ "\\\\nas\\share\\models\\a", "\\\\?\\UNC\\nas\\share\\models\\a" },
        .{ "\\\\?\\C:\\models", "\\\\?\\C:\\models" },
        .{ "\\\\?\\UNC\\nas\\share", "\\\\?\\UNC\\nas\\share" },
        .{ "\\\\.\\pipe\\x", "\\\\.\\pipe\\x" },
    };
    for (cases) |c| {
        const full = try utf16(a, c[0]);
        defer a.free(full);
        const want = try utf16(a, c[1]);
        defer a.free(want);
        const n = extend(&out, full) orelse return error.TestNoRoom;
        try std.testing.expectEqualSlices(u16, want, out[0..n]);
    }
    const tight = try utf16(a, "C:\\x");
    defer a.free(tight);
    try std.testing.expectEqual(@as(?usize, null), extend(out[0..6], tight)); // 4 + 4 units do not fit in 6
}

test "only paths at or past 260 units take the long form" {
    try std.testing.expect(!needsLong(259));
    try std.testing.expect(needsLong(260));
    try std.testing.expect(needsLong(32766));
}

test "a folder created at 248 to 259 units needs the long form 12 units before a file does" {
    try std.testing.expect(!needsLong(248)); // a file path of 248 units still opens as written
    try std.testing.expect(!needsLongDir(247));
    try std.testing.expect(needsLongDir(248));
    try std.testing.expect(needsLongDir(259));
    try std.testing.expect(!needsLong(259));
}
