//! Folder access shared by `diff` and `apply`: one source file open at a time, and publishing without overwriting.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const manifest = @import("manifest.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;

/// Reads a folder's files by manifest index. Only the last one stays open: ops mostly go through them in order.
pub const Opener = struct {
    io: Io,
    dir: Io.Dir,
    files: []const manifest.File,
    index: usize = 0,
    handle: ?Io.File = null,

    /// Fills `buffer` from offset `at`.
    pub fn read(self: *Opener, index: usize, buffer: []u8, at: u64) !void {
        if (self.handle == null or self.index != index) {
            self.close();
            self.handle = try self.dir.openFile(self.io, self.files[index].path, .{});
            self.index = index;
        }
        if (try self.handle.?.readPositionalAll(self.io, buffer, at) != buffer.len) return error.CheckpointChanged;
    }

    pub fn close(self: *Opener) void {
        if (self.handle) |handle| handle.close(self.io);
        self.handle = null;
    }
};

/// The hidden sibling an output is built under until it is complete. `name` must be one plain, visible name.
pub fn stagingName(a: Allocator, name: []const u8) ![]u8 {
    if (!core.safetensors.index.plainName(name) or name[0] == '.') return error.UnsupportedPath;
    return std.mem.concat(a, u8, &.{ ".", name, ".partial" });
}

/// Finds a taken name, or what a stopped run left, before the work that ends in `publish`.
pub fn vacant(io: Io, dir: Io.Dir, staging: []const u8, name: []const u8) !void {
    try absent(io, dir, name);
    absent(io, dir, staging) catch |err| return if (err == error.DestinationExists) error.StagingExists else err;
}

/// Gives the finished `staging` its name, never over what took it meanwhile; true once that is on disk too.
pub fn publish(io: Io, dir: Io.Dir, staging: []const u8, name: []const u8) !bool {
    dir.renamePreserve(staging, dir, name, io) catch |err| switch (err) {
        error.PathAlreadyExists => return error.DestinationExists,
        // NFS and a few other file systems have no such rename, so there the name is checked just before.
        error.OperationUnsupported, error.Unexpected => {
            try absent(io, dir, name);
            try dir.rename(staging, dir, name, io);
        },
        else => return err,
    };
    return if (syncFolder(io, dir)) |_| true else |_| false;
}

fn absent(io: Io, dir: Io.Dir, name: []const u8) !void {
    _ = dir.statFile(io, name, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    return error.DestinationExists;
}

/// Flushes the names in `dir` and every folder below it. Files are synced as they are written.
pub fn syncTree(io: Io, dir: Io.Dir) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if ((try dir.statFile(io, entry.name, .{ .follow_symlinks = false })).kind != .directory) continue;
        var sub = try dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false });
        defer sub.close(io);
        try syncTree(io, sub);
    }
    try syncFolder(io, dir);
}

pub fn syncFolder(io: Io, dir: Io.Dir) !void {
    // Windows cannot flush a folder through a file handle.
    if (builtin.os.tag == .windows) return;
    // Linux syncs no folder that was opened without `iterate`, so this opens its own handle.
    var folder = try dir.openDir(io, ".", .{ .iterate = true });
    defer folder.close(io);
    const handle: Io.File = .{ .handle = folder.handle, .flags = .{ .nonblocking = false } };
    try handle.sync(io);
}
