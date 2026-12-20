//! Symlink-safe, size-bounded, private atomic I/O helpers for Myelin `.myelin` schedule caches.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

pub const max_cache_bytes: usize = 2 << 20;

/// Reads a regular file up to `max_bytes`, refusing symlinks, FIFOs/devices, and oversized files.
pub fn readRegularNoFollow(a: Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    if (!isSafePath(path)) return error.UnsafeCachePath;
    const cwd = std.Io.Dir.cwd();
    const parent_path = std.fs.path.dirname(path) orelse ".";
    const leaf = std.fs.path.basename(path);
    if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) return error.UnsafeCachePath;

    var parent_dir = cwd.openDir(io, parent_path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return error.FileNotFound,
        error.SymLinkLoop, error.NotDir => return error.SymlinkRefused,
        else => return err,
    };
    defer parent_dir.close(io);

    const st = parent_dir.statFile(io, leaf, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return error.FileNotFound,
        else => return err,
    };
    if (st.kind == .sym_link) return error.SymlinkRefused;
    if (st.kind != .file) return error.NotRegularFile;
    if (st.size > max_bytes) return error.FileTooBig;

    var file = if (comptime builtin.os.tag == .windows)
        parent_dir.openFile(io, leaf, .{ .allow_directory = false, .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            else => return err,
        }
    else blk: {
        var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
        if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
        const fd = std.posix.openat(parent_dir.handle, leaf, flags, 0) catch |err| switch (err) {
            error.FileNotFound => return error.FileNotFound,
            error.SymLinkLoop => return error.SymlinkRefused,
            else => return err,
        };
        break :blk std.Io.File{ .handle = fd, .flags = .{ .nonblocking = false } };
    };
    defer file.close(io);

    const opened_st = try file.stat(io);
    if (opened_st.kind == .sym_link) return error.SymlinkRefused;
    if (opened_st.kind != .file) return error.NotRegularFile;
    if (opened_st.size > max_bytes) return error.FileTooBig;

    const alloc_len: usize = @intCast(@min(opened_st.size + 1, max_bytes + 1));
    const buf = try a.alloc(u8, alloc_len);
    defer a.free(buf);
    const n = try file.readPositionalAll(io, buf, 0);
    if (n > max_bytes) return error.FileTooBig;
    return a.dupe(u8, buf[0..n]);
}

/// Atomically writes `data` to `path` via random exclusive temp file + rename (`0600` file, symlink refusal).
pub fn writeAtomicPrivate(a: Allocator, io: std.Io, path: []const u8, data: []const u8) !void {
    if (!isSafePath(path)) return error.UnsafeCachePath;
    if (data.len > max_cache_bytes) return error.FileTooBig;
    const cwd = std.Io.Dir.cwd();
    const parent_path = std.fs.path.dirname(path) orelse ".";
    const leaf = std.fs.path.basename(path);
    if (leaf.len == 0 or std.mem.eql(u8, leaf, ".") or std.mem.eql(u8, leaf, "..")) return error.UnsafeCachePath;

    if (!std.mem.eql(u8, parent_path, ".")) {
        if (cwd.statFile(io, parent_path, .{ .follow_symlinks = false })) |st| {
            if (st.kind != .directory) return error.UnsafeCachePath;
        } else |err| switch (err) {
            error.FileNotFound => try cwd.createDirPath(io, parent_path),
            else => return err,
        }
    }

    var parent_dir = cwd.openDir(io, parent_path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.SymLinkLoop, error.NotDir => return error.UnsafeCachePath,
        else => return err,
    };
    defer parent_dir.close(io);

    try refuseSymlinkLeaf(io, parent_dir, leaf);

    var rand_tag: [6]u8 = undefined;
    try io.randomSecure(&rand_tag);
    const tmp_name = try std.fmt.allocPrint(a, ".{s}.tmp.{s}", .{ leaf, std.fmt.bytesToHex(rand_tag, .lower) });
    defer a.free(tmp_name);

    const file_perms: std.Io.File.Permissions = if (comptime builtin.os.tag == .windows)
        .default_file
    else
        std.Io.File.Permissions.fromMode(0o600);

    var file = try parent_dir.createFile(io, tmp_name, .{
        .exclusive = true,
        .truncate = true,
        .permissions = file_perms,
    });
    var closed = false;
    var renamed = false;
    errdefer {
        if (!closed) file.close(io);
        if (!renamed) parent_dir.deleteFile(io, tmp_name) catch {};
    }
    try file.writeStreamingAll(io, data);
    if (comptime builtin.os.tag != .windows) {
        try file.setPermissions(io, .fromMode(0o600));
        file.sync(io) catch {};
    }
    file.close(io);
    closed = true;

    try refuseSymlinkLeaf(io, parent_dir, leaf);
    try parent_dir.rename(tmp_name, parent_dir, leaf, io);
    renamed = true;
}

fn refuseSymlinkLeaf(io: std.Io, parent_dir: std.Io.Dir, leaf: []const u8) !void {
    if (parent_dir.statFile(io, leaf, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link or st.kind != .file) return error.UnsafeCachePath;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
}

fn isSafePath(path: []const u8) bool {
    if (path.len == 0 or path.len > 4096) return false;
    for (path) |ch| if (ch < 0x20 or ch == 0x7f) return false;
    var it = std.mem.splitAny(u8, path, "/\\");
    while (it.next()) |seg| if (std.mem.eql(u8, seg, "..")) return false;
    return true;
}
