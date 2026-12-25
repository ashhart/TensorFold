//! A checkpoint as content: its files' portable paths, sizes and SHA-256 digests, and one digest over them all.
const std = @import("std");
const core = @import("core");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Digest = [Sha256.digest_length]u8;
pub const max_path_bytes = 1024;

pub const File = struct { path: []const u8, size: u64, sha256: Digest };

/// Files in strictly ascending byte order of their paths.
pub const Manifest = struct {
    files: []const File,

    /// SHA-256 of one `<hex digest>  <path>` line per file, the text `sha256sum` prints for the sorted paths.
    pub fn digest(self: Manifest) Digest {
        var hash = Sha256.init(.{});
        for (self.files) |file| {
            hash.update(&std.fmt.bytesToHex(file.sha256, .lower));
            hash.update("  ");
            hash.update(file.path);
            hash.update("\n");
        }
        return hash.finalResult();
    }

    /// Saturates: a pack can claim any sizes before its files are built.
    pub fn bytes(self: Manifest) u64 {
        var total: u64 = 0;
        for (self.files) |file| total +|= file.size;
        return total;
    }
};

/// The manifest digest of a checkpoint folder, the identity `apply` is told to produce.
pub fn digestOf(gpa: Allocator, io: Io, dir: Io.Dir) !Digest {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const buffer = try arena.alloc(u8, 1 << 20);
    const names = try paths(arena, io, dir, null);
    const files = try arena.alloc(File, names.len);
    for (files, names) |*file, path| {
        const handle = try dir.openFile(io, path, .{});
        defer handle.close(io);
        const size = try handle.length(io);
        file.* = .{ .path = path, .size = size, .sha256 = try digestRange(io, handle, 0, size, buffer, null) };
    }
    const whole: Manifest = .{ .files = files };
    return whole.digest();
}

/// SHA-256 of `len` bytes at `start`, also fed to `whole` when given; a file that ends early changed meanwhile.
pub fn digestRange(io: Io, file: Io.File, start: u64, len: u64, buffer: []u8, whole: ?*Sha256) !Digest {
    var hash = Sha256.init(.{});
    var done: u64 = 0;
    while (done < len) {
        const chunk = buffer[0..@intCast(@min(buffer.len, len - done))];
        if (try file.readPositionalAll(io, chunk, start + done) != chunk.len) return error.CheckpointChanged;
        hash.update(chunk);
        if (whole) |outer| outer.update(chunk);
        done += chunk.len;
    }
    return hash.finalResult();
}

/// Every file of the folder in manifest order, but no hidden one: those are caches and markers. See `blame`.
pub fn paths(arena: Allocator, io: Io, dir: Io.Dir, wrong: ?*[]const u8) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    var root = try dir.openDir(io, ".", .{ .iterate = true });
    defer root.close(io);
    try walk(arena, io, root, "", &out, wrong);
    if (out.items.len == 0) return error.EmptyCheckpoint;
    std.mem.sort([]const u8, out.items, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.less);
    return out.items;
}

/// Puts the path at fault in the slot a caller gave, if any, and returns the error.
pub fn blame(wrong: ?*[]const u8, path: []const u8, comptime fault: anytype) @TypeOf(fault) {
    if (wrong) |slot| slot.* = path;
    return fault;
}

fn walk(arena: Allocator, io: Io, dir: Io.Dir, prefix: []const u8, out: *std.ArrayList([]const u8), wrong: ?*[]const u8) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name[0] == '.') continue;
        const path = try std.mem.concat(arena, u8, &.{ prefix, entry.name });
        if (!validPath(path)) return blame(wrong, path, error.UnsupportedPath);
        var kind = (try dir.statFile(io, entry.name, .{ .follow_symlinks = false })).kind;
        if (kind == .directory) {
            var sub = try dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false });
            defer sub.close(io);
            try walk(arena, io, sub, try std.mem.concat(arena, u8, &.{ path, "/" }), out, wrong);
            continue;
        }
        // Hub snapshots link each file to its blob; a linked folder could loop or leave the checkpoint.
        if (kind == .sym_link) kind = (try dir.statFile(io, entry.name, .{})).kind;
        if (kind != .file) return blame(wrong, path, error.UnsupportedEntry);
        try out.append(arena, path);
    }
}

/// Paths a pack may name: printable ASCII, portable parts joined by '/', none hidden or an engine rollback copy.
pub fn validPath(path: []const u8) bool {
    if (path.len == 0 or path.len > max_path_bytes or path[0] == '.') return false;
    for (path) |c| if (c < 0x20 or c > 0x7e) return false;
    var parts = std.mem.splitScalar(u8, path, '/');
    while (parts.next()) |part| if (std.ascii.endsWithIgnoreCase(part, ".tensorfold-rollback")) return false;
    return core.safetensors.index.shardName(path);
}
