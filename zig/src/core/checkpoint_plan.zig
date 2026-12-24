//! One read of a model folder's index lists its shards and binds their tensors: every checkpoint open starts here.
const std = @import("std");
const Io = std.Io;
const st = @import("safetensors.zig");

pub const Plan = struct {
    arena: std.heap.ArenaAllocator,
    /// Each shard once, in byte order, below the folder: the index's, else the folder's own model*.safetensors.
    names: []const []const u8,
    /// `names` as they are opened: "dir/name".
    paths: []const [:0]const u8,
    /// The index's shard for each tensor; null for a folder without an index.
    map: ?std.json.ObjectMap,

    pub fn read(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Plan {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        const text: ?[]const u8 = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(st.index.max_bytes)) catch |err| switch (err) {
            error.FileNotFound => null,
            else => return err,
        };
        var map: ?std.json.ObjectMap = null;
        if (text) |t| map = try st.index.weightMap(try std.json.parseFromSliceLeaky(std.json.Value, a, t, .{}));
        const names = if (map) |m| try indexed(a, m) else try listed(a, io, dir);
        if (names.len == 0) return error.NoSafetensors;
        const paths = try a.alloc([:0]const u8, names.len);
        for (names, paths) |name, *p| p.* = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
        return .{ .arena = arena, .names = names, .paths = paths, .map = map };
    }

    /// Refuses `files` (one per path, opened with `prefixes`) unless each selected tensor sits in its named shard.
    pub fn bind(plan: *Plan, files: []const st.File, prefixes: []const []const u8) !void {
        const map = plan.map orelse return;
        return @import("checkpoint_bindings.zig").check(plan.arena.allocator(), map, plan.names, files, prefixes);
    }

    pub fn deinit(plan: *Plan) void {
        plan.arena.deinit();
        plan.* = undefined;
    }
};

/// The shards `map` names, each once, in byte order.
fn indexed(a: std.mem.Allocator, map: std.json.ObjectMap) ![]const []const u8 {
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (map.values()) |shard| try seen.put(a, shard.string, {});
    const names = try a.dupe([]const u8, seen.keys());
    std.mem.sort([]const u8, names, {}, lessThan);
    return names;
}

/// The model*.safetensors directly in `dir`, in byte order: the shards of a folder without an index.
pub fn listed(a: std.mem.Allocator, io: Io, dir: []const u8) ![]const []const u8 {
    var d = try Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, e.name, "model") or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        try names.append(a, try a.dupe(u8, e.name));
    }
    std.mem.sort([]const u8, names.items, {}, lessThan);
    return names.items;
}

fn lessThan(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}
