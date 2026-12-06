//! Checkpoint files and stamps shared by native persistence and prepared-weight caches.
const std = @import("std");
const digests = @import("digest_cache.zig");
const Allocator = std.mem.Allocator;
/// PWV3's active header, affine coefficients and LUTs, already read by both backends' finite-value checks.
pub const tfq3_table_bytes = 10816;

/// Prompt-file bytes, config/index bytes and stamps of every indexed or top-level safetensors shard.
const prompt_files = [_][]const u8{ "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "chat_template.jinja", "chat_template.json" };

/// The tokenizer's and template's bytes: missing optional files leave no entry.
pub fn promptFiles(h: anytype, a: Allocator, io: std.Io, dir: []const u8) !void {
    for (prompt_files) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 28)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => return e,
        };
        defer a.free(bytes);
        h.update(name);
        h.update(bytes);
    }
}

/// Config/index bytes and every shard stamp, behind the checkpoint's prompt-file identity.
pub fn checkpoint(h: anytype, a: Allocator, io: std.Io, dir: []const u8) !void {
    const root = try digests.environmentRoot(a);
    defer if (root) |r| a.free(r);
    return checkpointWithCache(h, a, io, dir, root, false);
}
pub fn checkpointWithCache(h: anytype, a: Allocator, io: std.Io, dir: []const u8, root: ?[]const u8, comptime verified: bool) !void {
    return checkpointMode(h, a, io, dir, root, verified, .serving);
}

/// The files Checkpoint.openModel reads: config/index bytes and only its selected shards' stamps.
pub fn forLoader(h: anytype, a: Allocator, io: std.Io, dir: []const u8) !void {
    const root = try digests.environmentRoot(a);
    defer if (root) |r| a.free(r);
    return checkpointMode(h, a, io, dir, root, false, .loader);
}

const Selection = enum { serving, loader };
fn checkpointMode(h: anytype, a: Allocator, io: std.Io, dir: []const u8, root: ?[]const u8, comptime verified: bool, comptime selection: Selection) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const scratch = arena.allocator();
    const digest_cache: digests.Cache = .{ .root = root };
    if (selection == .serving) try promptFiles(h, a, io, dir);
    var indexed: std.StringArrayHashMapUnmanaged(void) = .empty;
    for ([_][]const u8{ "config.json", "model.safetensors.index.json" }) |name| {
        const path = try std.fs.path.join(scratch, &.{ dir, name });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, scratch, .limited(1 << 26)) catch |e| switch (e) {
            error.FileNotFound => continue,
            else => return e,
        };
        h.update(name);
        h.update(bytes);
        if (std.mem.eql(u8, name, "model.safetensors.index.json")) {
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, scratch, bytes, .{});
            const map = try @import("checkpoint_index.zig").weightMap(parsed);
            for (map.values()) |value| try indexed.put(scratch, value.string, {});
        }
    }
    var names: std.ArrayList([]const u8) = .empty;
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var tfq3_records = false;
    if (selection == .loader) {
        const paths = try @import("checkpoint.zig").shardFiles(scratch, io, dir);
        // each shard's path below `dir` as the index names it: a nested shard keeps its directories, not a root twin's
        for (paths) |path| {
            if (path.len <= dir.len or !std.mem.startsWith(u8, path, dir) or path[dir.len] != '/') return error.ShardOutsideCheckpoint;
            try names.append(scratch, path[dir.len + 1 ..]);
        }
    } else {
        try names.appendSlice(scratch, indexed.keys());
        var it = d.iterate();
        while (try it.next(io)) |e| {
            if (std.mem.endsWith(u8, e.name, ".safetensors") or std.mem.endsWith(u8, e.name, ".tffpw"))
                try names.append(scratch, try scratch.dupe(u8, e.name));
            if (std.mem.endsWith(u8, e.name, ".tffpw")) tfq3_records = true;
        }
    }
    if (tfq3_records) {
        const table = try d.openFile(io, "pw_v3_tables.bin", .{});
        defer table.close(io);
        var bytes: [tfq3_table_bytes]u8 = undefined;
        if (try table.readPositionalAll(io, &bytes, 0) != bytes.len) return error.IdentityTfq3TableTruncated;
        h.update("tfq3-active-tables-v1");
        h.update(&bytes);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lt);
    for (names.items, 0..) |name, i| {
        if (i > 0 and std.mem.eql(u8, name, names.items[i - 1])) continue;
        const info = d.statFile(io, name, .{}) catch |e|
            return if (e == error.FileNotFound and indexed.contains(name)) error.IndexedShardMissing else e;
        const stamp = [4]i128{ info.size, info.inode, info.mtime.nanoseconds, info.ctime.nanoseconds };
        h.update(name);
        if (!verified) h.update(std.mem.sliceAsBytes(&stamp));
        // Known limit: unchanged descriptor stamps can hide a TFQ3 coefficient edit; loading must not scan payloads.
        const path = try std.fs.path.join(scratch, &.{ dir, name });
        const known_value: ?digests.Result = if (verified) blk: {
            const file = try d.openFile(io, name, .{});
            defer file.close(io);
            break :blk (try digest_cache.checkedFile(scratch, io, file)) orelse return error.UnverifiedPersistence;
        } else try digest_cache.lookup(scratch, io, path);
        if (known_value) |known| {
            if (known.key.size != info.size or known.key.inode != info.inode or
                known.key.mtime != info.mtime.nanoseconds or known.key.ctime != info.ctime.nanoseconds)
                return error.DigestFileChanged;
            field(h, "verified-shard-sha256-v1");
            field(h, &known.value.sha256);
        }
    }
}

fn field(h: anytype, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, @intCast(bytes.len), .little);
    h.update(&len);
    h.update(bytes);
}
