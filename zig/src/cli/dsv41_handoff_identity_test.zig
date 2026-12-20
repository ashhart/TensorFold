const std = @import("std");
const builtin = @import("builtin");
const handoff = @import("dsv41_handoff.zig");
const t = std.testing;

const Fixture = struct {
    tmp: t.TmpDir,
    root: [:0]u8,
    self_exe: []u8,
    sibling: []u8,
    path_dir: []u8,
    good_dir: []u8,

    fn init() !Fixture {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        errdefer t.allocator.free(root);
        try tmp.dir.createDir(t.io, "sibling", .default_dir);
        try tmp.dir.createDir(t.io, "path", .default_dir);
        try tmp.dir.createDir(t.io, "good", .default_dir);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "tensorfold", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "good/tensorfold-dsv41", .data = "#!/bin/sh\nexit 0\n", .flags = .{ .permissions = .fromMode(0o755) } });
        const self_exe = try std.fs.path.join(t.allocator, &.{ root, "tensorfold" });
        errdefer t.allocator.free(self_exe);
        const sibling = try std.fs.path.join(t.allocator, &.{ root, "sibling" });
        errdefer t.allocator.free(sibling);
        const path_dir = try std.fs.path.join(t.allocator, &.{ root, "path" });
        errdefer t.allocator.free(path_dir);
        return .{ .tmp = tmp, .root = root, .self_exe = self_exe, .sibling = sibling, .path_dir = path_dir, .good_dir = try std.fs.path.join(t.allocator, &.{ root, "good" }) };
    }

    fn deinit(f: *Fixture) void {
        inline for (.{ f.root, f.self_exe, f.sibling, f.path_dir, f.good_dir }) |p| t.allocator.free(p);
        f.tmp.cleanup();
    }

    fn expectAliasesSkipped(f: Fixture) !void {
        try expectNone(try handoff.resolveExecutable(t.allocator, t.io, f.sibling, f.self_exe, f.path_dir));
        const path = try std.fs.path.join(t.allocator, &.{ f.path_dir, "tensorfold-dsv41" });
        defer t.allocator.free(path);
        try expectNone(try handoff.resolveExecutable(t.allocator, t.io, f.sibling, path, f.path_dir));
        const search = try std.fmt.allocPrint(t.allocator, "{s}:{s}", .{ f.path_dir, f.good_dir });
        defer t.allocator.free(search);
        const found = (try handoff.resolveExecutable(t.allocator, t.io, f.sibling, f.self_exe, search)).?;
        defer t.allocator.free(found);
        const expected = try std.fs.path.join(t.allocator, &.{ f.good_dir, "tensorfold-dsv41" });
        defer t.allocator.free(expected);
        try t.expectEqualStrings(expected, found);
    }
};

fn expectNone(found: ?[]u8) !void {
    defer if (found) |p| t.allocator.free(p);
    try t.expect(found == null);
}

test "dsv41 identity: actual symlink aliases in sibling and PATH are skipped" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    try f.tmp.dir.symLink(t.io, "../tensorfold", "sibling/tensorfold-dsv41", .{});
    try f.tmp.dir.symLink(t.io, "../sibling/tensorfold-dsv41", "path/tensorfold-dsv41", .{});
    try f.expectAliasesSkipped();
}

test "dsv41 identity: actual hard-link aliases in sibling and PATH are skipped" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    try f.tmp.dir.hardLink("tensorfold", f.tmp.dir, "sibling/tensorfold-dsv41", t.io, .{});
    try f.tmp.dir.hardLink("tensorfold", f.tmp.dir, "path/tensorfold-dsv41", t.io, .{});
    try f.expectAliasesSkipped();
}

test "dsv41 identity: missing or unopenable self identity refuses all candidates" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    const absent = try std.fs.path.join(t.allocator, &.{ f.root, "absent" });
    defer t.allocator.free(absent);
    try expectNone(try handoff.resolveExecutable(t.allocator, t.io, f.good_dir, absent, f.good_dir));
    try expectNone(try handoff.resolveExecutable(t.allocator, t.io, f.good_dir, null, f.good_dir));
    try expectNone(try handoff.resolveExecutable(t.allocator, t.io, f.good_dir, f.root, f.good_dir));
}

test "dsv41 identity: candidate identity open failure refuses handoff" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    const FailOpen = struct {
        fn open(userdata: ?*anyopaque, dir: std.Io.Dir, path: []const u8, options: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
            if (std.mem.endsWith(u8, path, handoff.binary_name)) return error.AccessDenied;
            return t.io.vtable.dirOpenFile(userdata, dir, path, options);
        }
    };
    var vtable = t.io.vtable.*;
    vtable.dirOpenFile = FailOpen.open;
    const io = std.Io{ .userdata = t.io.userdata, .vtable = &vtable };
    try expectNone(try handoff.resolveExecutable(t.allocator, io, f.good_dir, f.self_exe, f.good_dir));
}

test "dsv41 identity: opened-file metadata failure refuses handoff" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    const FailStat = struct {
        fn stat(_: ?*anyopaque, _: std.Io.File) std.Io.File.StatError!std.Io.File.Stat {
            return error.Unexpected;
        }
    };
    var vtable = t.io.vtable.*;
    vtable.fileStat = FailStat.stat;
    const io = std.Io{ .userdata = t.io.userdata, .vtable = &vtable };
    try expectNone(try handoff.resolveExecutable(t.allocator, io, f.good_dir, f.self_exe, f.good_dir));
}

test "dsv41 handoff: symlinked executable resolves sibling beside realpath before PATH" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);

    try tmp.dir.createDir(t.io, "bin", .default_dir);
    try tmp.dir.createDir(t.io, "libexec", .default_dir);
    try tmp.dir.createDir(t.io, "libexec/bin", .default_dir);
    try tmp.dir.createDir(t.io, "path_bin", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "libexec/bin/tensorfold-native", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "libexec/bin/tensorfold-dsv41", .data = "#!/bin/sh\nexit 0\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "path_bin/tensorfold-dsv41", .data = "#!/bin/sh\nexit 1\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.symLink(t.io, "../libexec/bin/tensorfold-native", "bin/tensorfold", .{});

    const bin_dir = try std.fs.path.join(t.allocator, &.{ root, "bin" });
    defer t.allocator.free(bin_dir);
    const bin_exe = try std.fs.path.join(t.allocator, &.{ bin_dir, "tensorfold" });
    defer t.allocator.free(bin_exe);
    const path_dir = try std.fs.path.join(t.allocator, &.{ root, "path_bin" });
    defer t.allocator.free(path_dir);
    const expected_real = try std.fs.path.join(t.allocator, &.{ root, "libexec", "bin", "tensorfold-dsv41" });
    defer t.allocator.free(expected_real);

    const found_no_path = (try handoff.resolveExecutable(t.allocator, t.io, bin_dir, bin_exe, null)).?;
    defer t.allocator.free(found_no_path);
    try t.expectEqualStrings(expected_real, found_no_path);

    const found_over_path = (try handoff.resolveExecutable(t.allocator, t.io, bin_dir, bin_exe, path_dir)).?;
    defer t.allocator.free(found_over_path);
    try t.expectEqualStrings(expected_real, found_over_path);

    const found_null_dir = (try handoff.resolveExecutable(t.allocator, t.io, null, bin_exe, path_dir)).?;
    defer t.allocator.free(found_null_dir);
    try t.expectEqualStrings(expected_real, found_null_dir);

    // A sibling beside self_dir still wins over realpath and PATH.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "bin/tensorfold-dsv41", .data = "#!/bin/sh\nexit 2\n", .flags = .{ .permissions = .fromMode(0o755) } });
    const expected_self = try std.fs.path.join(t.allocator, &.{ bin_dir, "tensorfold-dsv41" });
    defer t.allocator.free(expected_self);
    const found_self = (try handoff.resolveExecutable(t.allocator, t.io, bin_dir, bin_exe, path_dir)).?;
    defer t.allocator.free(found_self);
    try t.expectEqualStrings(expected_self, found_self);
}

test "dsv41 handoff: self-exec symlink loop beside realpath is refused" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);

    try tmp.dir.createDir(t.io, "bin", .default_dir);
    try tmp.dir.createDir(t.io, "libexec", .default_dir);
    try tmp.dir.createDir(t.io, "libexec/bin", .default_dir);
    try tmp.dir.createDir(t.io, "path_bin", .default_dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "libexec/bin/tensorfold-native", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "path_bin/tensorfold-dsv41", .data = "#!/bin/sh\nexit 0\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.symLink(t.io, "../libexec/bin/tensorfold-native", "bin/tensorfold", .{});
    try tmp.dir.symLink(t.io, "tensorfold-native", "libexec/bin/tensorfold-dsv41", .{});

    const bin_dir = try std.fs.path.join(t.allocator, &.{ root, "bin" });
    defer t.allocator.free(bin_dir);
    const bin_exe = try std.fs.path.join(t.allocator, &.{ bin_dir, "tensorfold" });
    defer t.allocator.free(bin_exe);
    const path_dir = try std.fs.path.join(t.allocator, &.{ root, "path_bin" });
    defer t.allocator.free(path_dir);

    try expectNone(try handoff.resolveExecutable(t.allocator, t.io, bin_dir, bin_exe, null));

    const found_path = (try handoff.resolveExecutable(t.allocator, t.io, bin_dir, bin_exe, path_dir)).?;
    defer t.allocator.free(found_path);
    const expected_path = try std.fs.path.join(t.allocator, &.{ path_dir, "tensorfold-dsv41" });
    defer t.allocator.free(expected_path);
    try t.expectEqualStrings(expected_path, found_path);
}

test "dsv41 handoff: realpath failure gracefully falls back to PATH" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var f = try Fixture.init();
    defer f.deinit();
    const FailRealPath = struct {
        fn realPath(_: ?*anyopaque, _: std.Io.Dir, _: []const u8, _: []u8) std.Io.Dir.RealPathFileError!usize {
            return error.AccessDenied;
        }
    };
    var vtable = t.io.vtable.*;
    vtable.dirRealPathFile = FailRealPath.realPath;
    const io = std.Io{ .userdata = t.io.userdata, .vtable = &vtable };
    const found = (try handoff.resolveExecutable(t.allocator, io, f.sibling, f.self_exe, f.good_dir)).?;
    defer t.allocator.free(found);
    const expected = try std.fs.path.join(t.allocator, &.{ f.good_dir, "tensorfold-dsv41" });
    defer t.allocator.free(expected);
    try t.expectEqualStrings(expected, found);
}

test "dsv41 handoff detects configs above eight MiB and keeps the upper bound" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const head = "{\"model_type\":\"deepseek_v41\"}";
    for ([_]usize{ 8_668_620, 9 << 20 }) |size| {
        const bytes = try a.alloc(u8, size);
        defer a.free(bytes);
        @memset(bytes, ' ');
        @memcpy(bytes[0..head.len], head);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bytes });
        try std.testing.expect(@import("dsv41_handoff.zig").isDeepSeekV41Dir(a, io, dir));
    }
    const over = try a.alloc(u8, (64 << 20) + 1);
    defer a.free(over);
    @memset(over, ' ');
    @memcpy(over[0..head.len], head);
    try std.testing.expect(@import("dsv41_handoff.zig").isDeepSeekV41Config(a, over));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = over });
    try std.testing.expect(!@import("dsv41_handoff.zig").isDeepSeekV41Dir(a, io, dir));
}
