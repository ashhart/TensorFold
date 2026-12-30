//! OOM policy tests never write to the host's procfs.
const std = @import("std");
const oom = @import("oom_score.zig");
const t = std.testing;

test "OOM score: exact decimal syntax and boundaries" {
    const cases = .{ .{ "-1000", -1000 }, .{ "0", 0 }, .{ "500", 500 }, .{ "1000", 1000 } };
    inline for (cases) |c| try t.expectEqual(@as(i16, c[1]), try oom.parse(c[0]));
    for ([_][]const u8{ "", "abc", "500 ", " 500", "+500", "-", "5_00", "500x", "5\n00" }) |raw|
        try t.expectError(error.InvalidOomScoreAdj, oom.parse(raw));
    for ([_][]const u8{ "-1001", "1001", "32768", "-32769", "99999999999999999999999999999" }) |raw|
        try t.expectError(error.OomScoreAdjOutOfRange, oom.parse(raw));
}

test "OOM score: real file receives exact bytes including shorter rewrites" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "score", .data = "unchanged-sentinel" });
    const path = try tmp.dir.realPathFileAlloc(t.io, "score", t.allocator);
    defer t.allocator.free(path);
    try t.expectEqual(.disabled, try oom.applyToPath(t.io, path, null));
    var original: [32]u8 = undefined;
    try t.expectEqualStrings("unchanged-sentinel", try tmp.dir.readFile(t.io, "score", &original));
    const values = [_]i16{ -1000, 0, 500, 1000 };
    const expected = [_][]const u8{ "-1000", "0", "500", "1000" };
    for (values, expected) |value, text| {
        try t.expectEqual(.applied, try oom.applyToPath(t.io, path, value));
        var buf: [32]u8 = undefined;
        try t.expectEqualStrings(text, try tmp.dir.readFile(t.io, "score", &buf));
    }
    try t.expectError(error.OomScoreAdjOutOfRange, oom.applyToPath(t.io, path, 1001));
    try t.expectError(error.OomScoreAdjOutOfRange, oom.applyToPath(t.io, path, -1001));
    var after: [32]u8 = undefined;
    try t.expectEqualStrings("1000", try tmp.dir.readFile(t.io, "score", &after));
}

test "OOM score: missing path is unavailable and is never created" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const path = try std.fs.path.join(t.allocator, &.{ dir, "missing" });
    defer t.allocator.free(path);
    try t.expectEqual(.disabled, try oom.applyToPath(t.io, path, null));
    try t.expectEqual(.unavailable, try oom.applyToPath(t.io, path, 500));
    try t.expectError(error.FileNotFound, tmp.dir.openFile(t.io, "missing", .{}));
}

const Denied = struct {
    fn open(
        _: ?*anyopaque,
        _: std.Io.Dir,
        _: []const u8,
        _: std.Io.Dir.OpenFileOptions,
    ) std.Io.File.OpenError!std.Io.File {
        return error.ReadOnlyFileSystem;
    }
};

test "OOM score: read-only OS denial stays best effort but invalid values fail first" {
    var vtable = t.io.vtable.*;
    vtable.dirOpenFile = Denied.open;
    var io = t.io;
    io.vtable = &vtable;
    try t.expectEqual(.disabled, try oom.applyToPath(io, "unopened", null));
    try t.expectEqual(.permission_denied, try oom.applyToPath(io, "read-only", 500));
    try t.expectError(error.OomScoreAdjOutOfRange, oom.applyToPath(io, "read-only", 1001));
    try t.expectEqual(.disabled, try oom.applySelf(io, null));
    try t.expectError(error.OomScoreAdjOutOfRange, oom.applySelf(io, -1001));
    const expected: oom.Status = if (@import("builtin").os.tag == .linux) .permission_denied else .unsupported_os;
    try t.expectEqual(expected, try oom.applySelf(io, 500));
}

test "environment: signed OOM score values decode without changing the default" {
    for ([_]?[]const u8{ null, "", "-1000", "0", "1000" }, [_]?i16{ null, null, -1000, 0, 1000 }) |raw, expected|
        try t.expectEqual(expected, try @import("environment.zig").value(?i16, "TF_OOM_SCORE_ADJ", raw, null));
}
