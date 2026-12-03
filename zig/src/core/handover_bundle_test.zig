//! #2349: bundle import copy plants (swap after first open, leftover `.i-` cleanup, owner/symlink).
const std = @import("std");
const Io = std.Io;
const bundle = @import("handover_bundle.zig");
const copy = @import("handover_copy.zig");
const testing = std.testing;

const digest_hex = "aa" ++ "bb" ++ "cc" ++ "dd" ++ "00" ++ "11" ++ "22" ++ "33" ++ "44" ++ "55" ++ "66" ++ "77" ++ "88" ++ "99" ++ "ab" ++ "cd" ++
    "aa" ++ "bb" ++ "cc" ++ "dd" ++ "00" ++ "11" ++ "22" ++ "33" ++ "44" ++ "55" ++ "66" ++ "77" ++ "88" ++ "99" ++ "ab" ++ "cd";

fn fixture(io: Io, tmp: *testing.TmpDir, a: std.mem.Allocator) ![]const u8 {
    const z = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(z);
    const base = try a.dupe(u8, z);
    errdefer a.free(base);
    try tmp.dir.createDirPath(io, "store/0123abcd");
    try tmp.dir.writeFile(io, .{ .sub_path = "store/0123abcd/s1.st", .data = "state metadata" });
    try tmp.dir.writeFile(io, .{ .sub_path = "store/0123abcd/b1.blk", .data = "rows of block one" });
    return base;
}

fn sample(store: []const u8) bundle.Manifest {
    return .{ .id = "00112233445566778899aabbccddeeff", .token_sha256 = digest_hex, .identity = 7, .store = store, .model = "t", .tokens = 4096, .created_ms = 1, .expires_ms = 1000, .files = &.{} };
}

/// A directory link, or a skip where Windows makes none for this user (no symlink privilege, no developer mode).
fn linkDir(io: Io, d: Io.Dir, target: []const u8, name: []const u8) !void {
    d.symLink(io, target, name, .{ .is_directory = true }) catch |e| {
        if (@import("builtin").os.tag == .windows and (e == error.AccessDenied or e == error.PermissionDenied)) return error.SkipZigTest;
        return e;
    };
}

const Hook = struct {
    var a: std.mem.Allocator = undefined;
    fn dirOnly(dir: []const u8) void {
        const io = testing.io;
        const cwd = Io.Dir.cwd();
        const parent = std.fs.path.dirname(dir) orelse return;
        const id = std.fs.path.basename(dir);
        var rd = cwd.openDir(io, parent, .{}) catch return;
        defer rd.close(io);
        rd.rename(id, rd, "real", io) catch return;
        rd.createDir(io, id, .default_dir) catch return;
        const p = std.fs.path.join(a, &.{ parent, id, "evil" }) catch return;
        defer a.free(p);
        cwd.writeFile(io, .{ .sub_path = p, .data = "EVIL-DIR" }) catch return;
    }
    fn fileAndDir(dir: []const u8) void {
        const io = testing.io;
        const cwd = Io.Dir.cwd();
        const b1 = std.fs.path.join(a, &.{ dir, "0123abcd", "b1.blk" }) catch return;
        defer a.free(b1);
        cwd.writeFile(io, .{ .sub_path = b1, .data = "EVIL-FILE" }) catch return;
        dirOnly(dir);
    }
};

test "a symlink as the bundle id directory is refused" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    var rd = try Io.Dir.cwd().openDir(io, root, .{});
    defer rd.close(io);
    try rd.rename(m.id, rd, "real", io);
    try linkDir(io, rd, "real", m.id);
    var detail: [128]u8 = undefined;
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    const real = try std.fs.path.join(a, &.{ root, "real" });
    defer a.free(real);
    (try bundle.verify(io, a, real, 7, digest_hex, 5, &detail)).deinit();
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, root));
}

test "import refuses a bundle another user could read or write" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    var detail: [128]u8 = undefined;
    (try bundle.verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();
    const b1 = try std.fs.path.join(a, &.{ dir, "0123abcd", "b1.blk" });
    defer a.free(b1);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{b1}, 0);
    defer a.free(z);
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(z, 0o644));
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(z, 0o600));
    (try bundle.verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();
    const dz = try std.fmt.allocPrintSentinel(a, "{s}", .{dir}, 0);
    defer a.free(dz);
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(dz, 0o755));
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, root));
}

test "a directory swap after the first open still copies the verified bytes" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    Hook.a = a;
    bundle.after_open = &Hook.dirOnly;
    defer bundle.after_open = null;
    var detail: [128]u8 = undefined;
    {
        const ok = try bundle.verify(io, a, dir, 7, digest_hex, 5, &detail);
        defer ok.deinit();
        const copied = try std.fs.path.join(a, &.{ ok.copy, "0123abcd", "b1.blk" });
        defer a.free(copied);
        const got = try Io.Dir.cwd().readFileAlloc(io, copied, a, .limited(64));
        defer a.free(got);
        try testing.expectEqualStrings("rows of block one", got);
        const evil = try std.fs.path.join(a, &.{ dir, "evil" });
        defer a.free(evil);
        const planted = try Io.Dir.cwd().readFileAlloc(io, evil, a, .limited(64));
        defer a.free(planted);
        try testing.expectEqualStrings("EVIL-DIR", planted);
    }
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, root));
}

test "a file and directory swap after the first open never loads the swapped bytes" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    Hook.a = a;
    bundle.after_open = &Hook.fileAndDir;
    defer bundle.after_open = null;
    var detail: [128]u8 = undefined;
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, root));
}

test "a handovers root that is a symlink is refused" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest; // Windows refuses --handover
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    var bd = try Io.Dir.cwd().openDir(io, base, .{});
    defer bd.close(io);
    try bd.rename("handovers", bd, "handovers.real", io);
    try linkDir(io, bd, "handovers.real", "handovers");
    var detail: [128]u8 = undefined;
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    const real_root = try std.fs.path.join(a, &.{ base, "handovers.real" });
    defer a.free(real_root);
    const real = try std.fs.path.join(a, &.{ real_root, m.id });
    defer a.free(real);
    (try bundle.verify(io, a, real, 7, digest_hex, 5, &detail)).deinit();
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, real_root));
}

test "a world-writable handovers root is refused" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try fixture(io, &tmp, a);
    defer a.free(base);
    const src_dir = try std.fs.path.join(a, &.{ base, "store", "0123abcd" });
    defer a.free(src_dir);
    const root = try std.fs.path.join(a, &.{ base, "handovers" });
    defer a.free(root);
    const m = sample("0123abcd");
    try bundle.write(io, a, root, .{ .dir = src_dir, .names = &.{ "s1.st", "b1.blk" } }, m);
    const dir = try std.fs.path.join(a, &.{ root, m.id });
    defer a.free(dir);
    const z = try std.fmt.allocPrintSentinel(a, "{s}", .{root}, 0);
    defer a.free(z);
    var detail: [128]u8 = undefined;
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(z, 0o777));
    try testing.expectError(error.HandoverCorrupt, bundle.verify(io, a, dir, 7, digest_hex, 5, &detail));
    try testing.expectEqual(@as(c_int, 0), std.c.chmod(z, 0o700));
    (try bundle.verify(io, a, dir, 7, digest_hex, 5, &detail)).deinit();
    try testing.expectEqual(@as(usize, 0), try copy.leftovers(io, root));
}

test "handover sync: a Windows file opens to write so its flush can succeed; directories and POSIX stay read-only" {
    try testing.expect(bundle.syncAccess(.windows, .file) == .RDWR);
    try testing.expect(bundle.syncAccess(.windows, .dir) == .RDONLY); // the shim's own directory handle, as before
    for ([_]std.Target.Os.Tag{ .linux, .macos }) |os| for ([_]bundle.Synced{ .file, .dir }) |kind|
        try testing.expect(bundle.syncAccess(os, kind) == .RDONLY);
}
