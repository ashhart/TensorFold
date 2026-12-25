//! Host checks for `tensorfold settings hive` in both default zero-Myelin and opt-in `-Dmyelin=true` builds.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const settings_hive = @import("settings_hive");
const t = std.testing;

test "settings hive: help prints usage and unknown topics fail cleanly" {
    var env = std.process.Environ.Map.init(t.allocator);
    defer env.deinit();
    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(t.allocator);
    defer err.deinit();

    try t.expectEqual(@as(u8, 0), settings_hive.runWithWriters(t.allocator, t.io, &env, &.{"--help"}, &out.writer, &err.writer));
    try t.expect(std.mem.indexOf(u8, out.written(), "settings hive") != null);

    try t.expectEqual(@as(u8, 2), settings_hive.runWithWriters(t.allocator, t.io, &env, &.{"unknown"}, &out.writer, &err.writer));
    try t.expect(std.mem.indexOf(u8, err.written(), "unknown topic") != null);
}

test "settings hive: behaves strictly according to compiled Myelin edition" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const hive_dir = try std.fs.path.join(t.allocator, &.{ root, "hive" });
    defer t.allocator.free(hive_dir);

    var env = std.process.Environ.Map.init(t.allocator);
    defer env.deinit();
    try env.put("TF_HIVE_DIR", hive_dir);

    var out: std.Io.Writer.Allocating = .init(t.allocator);
    defer out.deinit();
    var err: std.Io.Writer.Allocating = .init(t.allocator);
    defer err.deinit();

    const rc = settings_hive.runWithWriters(t.allocator, t.io, &env, &.{ "hive", "status", "--json" }, &out.writer, &err.writer);
    if (comptime myelin_opts.has_hive_v1) {
        try t.expectEqual(@as(u8, 0), rc);
        try t.expect(std.mem.indexOf(u8, out.written(), "\"schema\":\"tensorfold.myelin.hive.v1\"") != null);
        try t.expect(std.mem.indexOf(u8, out.written(), "\"mode\":\"off\"") != null);
        try t.expect(std.mem.indexOf(u8, out.written(), "\"fetch\":false") != null);
        try t.expect(std.mem.indexOf(u8, out.written(), "\"push\":false") != null);
    } else {
        try t.expectEqual(@as(u8, 2), rc);
        try t.expect(std.mem.indexOf(u8, err.written(), "--with-myelin") != null);
        try t.expect(std.mem.indexOf(u8, err.written(), "-Dmyelin=true") != null);
    }
}
