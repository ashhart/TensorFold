//! Snapshot-bound checkpoint handle table: identity and loaders read the exact stamped byte streams.
const std = @import("std");
const builtin = @import("builtin");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Io = std.Io;
const digest_cache = @import("digest_cache.zig");
const id = @import("checkpoint_identity.zig");
const tfq3 = @import("tfq3_format");

/// A hand-off checkpoint opened before its load: `name` and loaders consume these stamped byte streams, not pathnames.
pub const Bound = struct {
    arena: *std.heap.ArenaAllocator,
    io: Io,
    dir: []const u8,
    entries: []const Entry, // config.json, the index, then each shard in Content's order
    shard_from: usize,
    has_tfq3: bool = false,
    poisoned: *std.atomic.Value(bool),

    const Entry = struct {
        name: []const u8,
        file: ?Io.File,
        key: ?digest_cache.Key,
        stamp_sha: ?[32]u8 = null,
        stamp_bytes: ?[]const u8 = null,
    };

    pub fn stamp(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Bound {
        return stampWithCache(gpa, io, dir, null);
    }

    /// `root` is unread: a cache hit keys on metadata and would name bytes no load read; the parameter serves callers.
    pub fn stampWithCache(gpa: std.mem.Allocator, io: Io, dir: []const u8, root: ?[]const u8) !Bound {
        _ = root;
        const arena = try gpa.create(std.heap.ArenaAllocator);
        arena.* = .init(gpa);
        errdefer {
            arena.deinit();
            gpa.destroy(arena);
        }
        const a = arena.allocator();
        const poisoned = try a.create(std.atomic.Value(bool));
        poisoned.* = .init(false);
        var b: Bound = .{ .arena = arena, .io = io, .dir = try a.dupe(u8, dir), .entries = &.{}, .shard_from = 0, .has_tfq3 = hasTfq3(a, io, dir), .poisoned = poisoned };
        var prefix: [2]Entry = undefined;
        var prefix_open: usize = 0;
        errdefer for (prefix[0..prefix_open]) |e| if (e.file) |f| f.close(io);
        prefix[0] = try openSmallEntry(a, io, dir, "config.json");
        prefix_open = 1;
        prefix[1] = try openSmallEntry(a, io, dir, "model.safetensors.index.json");
        prefix_open = 2;
        const names = try id.shardsFromText(a, io, dir, prefix[1].stamp_bytes);
        const entries = try a.alloc(Entry, names.len + 2);
        entries[0] = prefix[0];
        entries[1] = prefix[1];
        prefix_open = 0;
        var opened: usize = 2;
        errdefer for (entries[0..opened]) |e| if (e.file) |f| f.close(io);
        b.shard_from = 2;
        var buf: [64 * 1024]u8 = undefined;
        for (names, 0..) |shard_name, i| {
            entries[2 + i] = try openShardEntry(a, io, dir, shard_name, &buf);
            opened += 1;
        }
        b.entries = entries;
        return b;
    }

    pub fn shard(b: *const Bound, i: usize) ?Io.File {
        return b.entries[b.shard_from + i].file;
    }

    pub fn shardCount(b: *const Bound) usize {
        return b.entries.len - b.shard_from;
    }

    pub fn readConfig(b: *const Bound, a: std.mem.Allocator) ![]u8 {
        try b.referenced();
        const bytes = b.entries[0].stamp_bytes orelse return error.FileNotFound;
        return a.dupe(u8, bytes);
    }

    pub fn readIndex(b: *const Bound, a: std.mem.Allocator) !?[]u8 {
        try b.referenced();
        return if (b.entries[1].stamp_bytes) |bytes| try a.dupe(u8, bytes) else null;
    }

    /// The stamped index bytes, for a caller that runs `referenced` after using them; null without an index.
    pub fn stampedIndex(b: *const Bound) ?[]const u8 {
        return b.entries[1].stamp_bytes;
    }

    pub fn markTampered(b: *const Bound) void {
        b.poisoned.store(true, .release);
    }

    pub fn verifyShardBytes(b: *const Bound, i: usize, bytes: []const u8) !void {
        if (b.poisoned.load(.acquire)) return error.CheckpointChanged;
        const want = b.entries[b.shard_from + i].stamp_sha orelse {
            b.markTampered();
            return error.CheckpointChanged;
        };
        var got: [32]u8 = undefined;
        Sha256.hash(bytes, &got, .{});
        if (!std.mem.eql(u8, &got, &want)) {
            b.markTampered();
            return error.CheckpointChanged;
        }
    }

    pub fn verifyShardHandle(b: *const Bound, i: usize, file: Io.File) !void {
        if (b.poisoned.load(.acquire)) return error.CheckpointChanged;
        const want = b.entries[b.shard_from + i].stamp_sha orelse {
            b.markTampered();
            return error.CheckpointChanged;
        };
        var buf: [64 * 1024]u8 = undefined;
        var h = Sha256.init(.{});
        try hashHandle(b.io, file, &h, &buf);
        if (!std.mem.eql(u8, &h.finalResult(), &want)) {
            b.markTampered();
            return error.CheckpointChanged;
        }
    }

    pub fn dupShard(b: *const Bound, i: usize) !Io.File {
        const f = b.entries[b.shard_from + i].file orelse return error.FileNotFound;
        if (builtin.os.tag == .windows) {
            const w = std.os.windows;
            const K = struct {
                extern "kernel32" fn GetCurrentProcess() callconv(.winapi) w.HANDLE;
                extern "kernel32" fn DuplicateHandle(src_proc: w.HANDLE, src: w.HANDLE, dst_proc: w.HANDLE, dst: *w.HANDLE, access: u32, inherit: c_int, opts: u32) callconv(.winapi) c_int;
            };
            const cur = K.GetCurrentProcess();
            var dup: w.HANDLE = undefined;
            if (K.DuplicateHandle(cur, f.handle, cur, &dup, 0, 0, w.DUPLICATE_SAME_ACCESS) == 0) return error.Unexpected;
            return .{ .handle = dup, .flags = f.flags };
        }
        const fd = std.c.fcntl(f.handle, std.posix.F.DUPFD_CLOEXEC, @as(c_int, 0));
        if (fd < 0) return error.Unexpected;
        return .{ .handle = @intCast(fd), .flags = f.flags };
    }

    pub fn shardNames(b: *const Bound) ![]const []const u8 {
        const out = try b.arena.allocator().alloc([]const u8, b.entries.len - b.shard_from);
        for (b.entries[b.shard_from..], out) |e, *o| o.* = e.name;
        return out;
    }

    /// The name of the stamped byte streams; refuses if TFQ3 or any file/consumed stream changed since stamp.
    pub fn name(b: *const Bound, a: std.mem.Allocator) ![]const u8 {
        if (b.has_tfq3 or hasTfq3(b.arena.allocator(), b.io, b.dir)) return error.Tfq3HandoffUnsupported;
        try b.referenced();
        const metadata = try b.meta();
        const blobs = try id.blobHashes(a, b.io, b.dir, try b.shardNames());
        var bytes = Sha256.init(.{});
        const buf = try a.alloc(u8, 8 << 20);
        for (b.entries[b.shard_from..], 0..) |e, i| {
            const f = e.file orelse return error.FileNotFound;
            const stamped = e.stamp_sha orelse {
                b.markTampered();
                return error.CheckpointChanged;
            };
            var one = Sha256.init(.{});
            try hashHandle(b.io, f, &one, buf);
            const got = one.finalResult();
            if (!std.mem.eql(u8, &got, &stamped)) {
                b.markTampered();
                return error.CheckpointChanged;
            }
            if (blobs[i]) |want| if (!std.mem.eql(u8, &got, &want)) return error.ShardBytesDiffer;
            bytes.update(e.name);
            bytes.update(&got);
        }
        try b.referenced();
        var h = Sha256.init(.{});
        h.update("TensorFold full checkpoint v1");
        h.update(&metadata);
        h.update(&bytes.finalResult());
        return std.fmt.allocPrint(a, "checkpoint-{x}", .{h.finalResult()[0..8]});
    }

    fn meta(b: *const Bound) ![32]u8 {
        const a = b.arena.allocator();
        var h = Sha256.init(.{});
        const text = b.entries[0].stamp_bytes orelse return error.FileNotFound;
        try id.hashJsonValue(&h, try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}), false);
        if (b.entries[1].stamp_bytes) |index| h.update(index);
        for (b.entries[b.shard_from..]) |e| {
            const f = e.file orelse return error.FileNotFound;
            const size = try f.length(b.io);
            h.update(e.name);
            h.update(std.mem.asBytes(&size));
            h.update(try headerHandle(b.io, a, f, size));
        }
        return h.finalResult();
    }

    /// Each path resolves to the same file object and exact stamped byte stream (defeating same-tick rewrites).
    pub fn referenced(b: *const Bound) !void {
        if (b.poisoned.load(.acquire)) return error.CheckpointChanged;
        const a = b.arena.allocator();
        var buf: [64 * 1024]u8 = undefined;
        for (b.entries, 0..) |e, idx| {
            const path = try std.fs.path.join(a, &.{ b.dir, e.name });
            const now = Io.Dir.cwd().openFile(b.io, path, .{}) catch |err| switch (err) {
                error.FileNotFound => {
                    if (e.file == null) continue;
                    return error.CheckpointChanged;
                },
                else => return err,
            };
            defer now.close(b.io);
            const was = e.file orelse return error.CheckpointChanged;
            const x = e.key orelse return error.CheckpointChanged;
            if (!x.equal(try digest_cache.Key.of(was, b.io)) or !x.equal(try digest_cache.Key.of(now, b.io)))
                return error.CheckpointChanged;
            const want = e.stamp_sha orelse return error.CheckpointChanged;
            var one = Sha256.init(.{});
            const check_file = if (idx < b.shard_from) now else was;
            try hashHandle(b.io, check_file, &one, &buf);
            if (!std.mem.eql(u8, &one.finalResult(), &want)) {
                b.markTampered();
                return error.CheckpointChanged;
            }
            if (idx < b.shard_from) {
                var two = Sha256.init(.{});
                try hashHandle(b.io, was, &two, &buf);
                if (!std.mem.eql(u8, &two.finalResult(), &want)) {
                    b.markTampered();
                    return error.CheckpointChanged;
                }
            }
        }
    }

    fn close(b: *Bound) void {
        for (b.entries) |e| if (e.file) |f| f.close(b.io);
    }

    pub fn deinit(b: *Bound) void {
        b.close();
        const gpa = b.arena.child_allocator;
        b.arena.deinit();
        gpa.destroy(b.arena);
    }
};

fn headerHandle(io: Io, a: std.mem.Allocator, file: Io.File, size: u64) ![]u8 {
    var head: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &head, 0) != 8) return error.BadHeader;
    const n = std.mem.readInt(u64, &head, .little);
    const length = @import("safetensors.zig").headerSize(n, size) catch return error.BadHeader;
    const text = try a.alloc(u8, length);
    if (try file.readPositionalAll(io, text, 8) != text.len) return error.BadHeader;
    return text;
}

fn hashHandle(io: Io, file: Io.File, h: *Sha256, buf: []u8) !void {
    const size = try file.length(io);
    var off: u64 = 0;
    while (off < size) {
        const n: usize = @intCast(@min(@as(u64, buf.len), size - off));
        if (try file.readPositionalAll(io, buf[0..n], off) != n) return error.BadHeader;
        h.update(buf[0..n]);
        off += n;
    }
}

fn openSmallEntry(a: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8) !Bound.Entry {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const own = try a.dupe(u8, name);
    const file = Io.Dir.cwd().openFile(io, path, .{}) catch |e| return if (e == error.FileNotFound) Bound.Entry{ .name = own, .file = null, .key = null } else e;
    errdefer file.close(io);
    const key = try digest_cache.Key.of(file, io);
    const size = std.math.cast(usize, try file.length(io)) orelse return error.FileTooBig;
    if (size > (1 << 26)) return error.FileTooBig;
    const bytes = try a.alloc(u8, size);
    if (try file.readPositionalAll(io, bytes, 0) != size) return error.BadHeader;
    var digest: [32]u8 = undefined;
    Sha256.hash(bytes, &digest, .{});
    return .{ .name = own, .file = file, .key = key, .stamp_sha = digest, .stamp_bytes = bytes };
}

fn openShardEntry(a: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8, buf: []u8) !Bound.Entry {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const own = try a.dupe(u8, name);
    const file = Io.Dir.cwd().openFile(io, path, .{}) catch |e| return if (e == error.FileNotFound) Bound.Entry{ .name = own, .file = null, .key = null } else e;
    errdefer file.close(io);
    const key = try digest_cache.Key.of(file, io);
    var h = Sha256.init(.{});
    try hashHandle(io, file, &h, buf);
    return .{ .name = own, .file = file, .key = key, .stamp_sha = h.finalResult() };
}

fn hasTfq3(a: std.mem.Allocator, io: Io, dir: []const u8) bool {
    const tables = std.fs.path.join(a, &.{ dir, "pw_v3_tables.bin" }) catch return false;
    Io.Dir.cwd().access(io, tables, .{}) catch return false;
    var d = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".tffpw")) continue;
        const f = d.openFile(io, entry.name, .{}) catch continue;
        defer f.close(io);
        var h: [16]u8 = undefined;
        if ((f.readPositionalAll(io, &h, 0) catch continue) != h.len) continue;
        const magic = std.mem.readInt(u32, h[0..4], .little);
        if (std.mem.readInt(u32, h[4..8], .little) != tfq3.format_version) continue;
        const count_at: usize = if (magic == tfq3.magic_layer) 12 else if (magic == tfq3.magic_nonmoe) 8 else continue;
        if (std.mem.readInt(u32, h[count_at..][0..4], .little) != 0) return true;
    }
    return false;
}
