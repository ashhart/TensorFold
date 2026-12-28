//! Session route files under `--session-dir`: safe names, no symlink follow, exclusive owner-only creates.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const max_name = 128;
pub const snapshot_ext = ".tfsnap";
pub const receipt_ext = ".receipt.json";
/// The server-managed receipt signing key, inside `--session-dir`.
pub const key_file = "receipt.key";

pub const Error = error{ BadName, Exists, NotFound, TooLarge, Io, OutOfMemory };

/// Owner read and write only (0o600) where the platform has POSIX modes.
pub const private: std.Io.File.Permissions = if (builtin.os.tag == .windows) .default_file else .fromMode(0o600);

/// 1 to 128 ASCII letters, digits, `_` or `-`: never a path separator, `..`, NUL or a leading dot.
pub fn safeName(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name) return false;
    for (name) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-')) return false;
    return true;
}

fn fileName(buf: *[max_name + 16]u8, name: []const u8, ext: []const u8) Error![]const u8 {
    if (!safeName(name)) return error.BadName;
    return std.fmt.bufPrint(buf, "{s}{s}", .{ name, ext }) catch error.BadName;
}

fn openDir(io: std.Io, dir: []const u8) Error!std.Io.Dir {
    return std.Io.Dir.cwd().openDir(io, dir, .{}) catch error.Io;
}

/// Creates `name ++ ext` in `dir` exclusively, mode 0o600: an existing file or link is never replaced or followed.
pub fn create(io: std.Io, dir: []const u8, name: []const u8, ext: []const u8, data: []const u8) Error!void {
    var buf: [max_name + 16]u8 = undefined;
    const file = try fileName(&buf, name, ext);
    var d = try openDir(io, dir);
    defer d.close(io);
    var f = d.createFile(io, file, .{ .exclusive = true, .permissions = private, .resolve_beneath = true }) catch |e| return switch (e) {
        error.PathAlreadyExists => error.Exists,
        else => error.Io,
    };
    defer f.close(io);
    f.writeStreamingAll(io, data) catch {
        d.deleteFile(io, file) catch {};
        return error.Io;
    };
}

/// Reads `name ++ ext` in `dir`, at most `limit` bytes, refusing a final symlink.
pub fn read(io: std.Io, gpa: Allocator, dir: []const u8, name: []const u8, ext: []const u8, limit: usize) Error![]u8 {
    var buf: [max_name + 16]u8 = undefined;
    const file = try fileName(&buf, name, ext);
    var d = try openDir(io, dir);
    defer d.close(io);
    var f = d.openFile(io, file, .{ .follow_symlinks = false, .allow_directory = false, .resolve_beneath = true }) catch |e| return switch (e) {
        error.FileNotFound => error.NotFound,
        else => error.Io,
    };
    defer f.close(io);
    var r = f.reader(io, &.{});
    return r.interface.allocRemaining(gpa, .limited(limit)) catch |e| switch (e) {
        error.StreamTooLong => error.TooLarge,
        error.OutOfMemory => error.OutOfMemory,
        error.ReadFailed => error.Io,
    };
}

/// The server-managed signing key's path under `dir`.
pub fn keyPath(a: Allocator, dir: []const u8) Allocator.Error![]const u8 {
    return std.fs.path.join(a, &.{ dir, key_file });
}

const t = std.testing;

test "session files: only plain names, never paths, dots, NUL or separators" {
    const longest: [128]u8 = @splat('x');
    const too_long: [129]u8 = @splat('x');
    for ([_][]const u8{ "a", "run_01", "Run-2", &longest }) |ok| try t.expect(safeName(ok));
    for ([_][]const u8{ "", &too_long, ".hidden", "..", "../etc", "a/b", "a\\b", "a\x00b", "a.b", "/abs", "a b", "caf\xc3\xa9" }) |bad| try t.expect(!safeName(bad));
}

test "session files: exclusive 0600 create, no overwrite, no symlink follow, bounded reads" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir);
    try create(io, dir, "s1", snapshot_ext, "abc");
    try t.expectError(error.Exists, create(io, dir, "s1", snapshot_ext, "zzz"));
    try t.expectError(error.BadName, create(io, dir, "../s2", snapshot_ext, "abc"));
    const got = try read(io, t.allocator, dir, "s1", snapshot_ext, 16);
    defer t.allocator.free(got);
    try t.expectEqualStrings("abc", got);
    try t.expectError(error.TooLarge, read(io, t.allocator, dir, "s1", snapshot_ext, 2));
    try t.expectError(error.NotFound, read(io, t.allocator, dir, "none", snapshot_ext, 16));
    if (builtin.os.tag == .windows) return;
    const st = try tmp.dir.statFile(io, "s1.tfsnap", .{});
    try t.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
    try tmp.dir.writeFile(io, .{ .sub_path = "target", .data = "secret" });
    try tmp.dir.symLink(io, "target", "link.tfsnap", .{});
    try t.expectError(error.Io, read(io, t.allocator, dir, "link", snapshot_ext, 16));
    try t.expectError(error.Exists, create(io, dir, "link", snapshot_ext, "x"));
    const target = try tmp.dir.readFileAlloc(io, "target", t.allocator, .limited(16));
    defer t.allocator.free(target);
    try t.expectEqualStrings("secret", target);
}
