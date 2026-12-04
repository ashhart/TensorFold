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

/// Whether the full form of `wide`, after `head` mapped absolute units, can be longer than held: only a relative one.
pub fn canLengthen(head: usize, wide: []const u16) bool {
    if (head > 0) return false;
    if (wide.len == 0) return false;
    if (wide[0] == '\\' or wide[0] == '/') {
        // a lone separator is the current drive's root and gains the drive; a UNC or device stem never grows
        return wide[0] == '/' or !(wide.len > 1 and wide[1] == '\\');
    }
    if (wide.len > 2 and wide[1] == ':' and drive(wide[0])) return wide[2] != '\\'; // X:\ is absolute, X:rel is not
    return true;
}

fn drive(c: u16) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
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

test "only a relative path's full form can be longer than the units held" {
    const w = std.unicode.utf8ToUtf16LeStringLiteral;
    try std.testing.expect(canLengthen(0, w("models\\q"))); // the current folder joins in front
    try std.testing.expect(canLengthen(0, w("m")));
    try std.testing.expect(canLengthen(0, w("\\root"))); // a lone separator gains the drive
    try std.testing.expect(canLengthen(0, w("/root")));
    try std.testing.expect(canLengthen(0, w("C:rel"))); // drive-relative: that drive's folder joins in front
    try std.testing.expect(canLengthen(0, w("C:")));
    try std.testing.expect(!canLengthen(0, w("C:\\"))); // drive-absolute never grows
    try std.testing.expect(!canLengthen(0, w("\\\\nas\\share\\m"))); // UNC never grows
    try std.testing.expect(!canLengthen(0, w("\\\\?\\C:\\m")));
    try std.testing.expect(!canLengthen(0, w("\\\\.\\pipe\\x")));
    try std.testing.expect(!canLengthen(64, w("models\\q"))); // a mapped head, the temp folder, is absolute
    try std.testing.expect(!canLengthen(0, w("")));
}
