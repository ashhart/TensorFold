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
        const index = if (text) |t| try indexed(a, try std.json.parseFromSliceLeaky(std.json.Value, a, t, .{})) else null;
        const names = if (index) |ix| ix.names else try listed(a, io, dir);
        if (names.len == 0) return error.NoSafetensors;
        const paths = try a.alloc([:0]const u8, names.len);
        for (names, paths) |name, *p| p.* = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, name }, 0);
        return .{ .arena = arena, .names = names, .paths = paths, .map = if (index) |ix| ix.map else null };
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

const Index = struct { map: std.json.ObjectMap, names: []const []const u8 };

/// Match `st.index.weightMap`'s schema checks while validating each distinct shard only once.
fn indexed(a: std.mem.Allocator, root: std.json.Value) !Index {
    if (root != .object) return error.BadIndex;
    const map = root.object.get("weight_map") orelse return error.BadIndex;
    if (map != .object) return error.BadIndex;
    var seen: std.StringArrayHashMapUnmanaged(void) = .empty;
    var previous: ?[]const u8 = null;
    for (map.object.values()) |value| {
        if (value != .string) return error.BadIndex;
        const name = value.string;
        if (previous) |last| if (std.mem.eql(u8, last, name)) continue;
        if (!seen.contains(name)) {
            if (!st.index.shardName(name)) return error.BadIndex;
            try seen.put(a, name, {});
        }
        previous = name;
    }
    const names = try a.dupe([]const u8, seen.keys());
    std.mem.sort([]const u8, names, {}, lessThan);
    return .{ .map = map.object, .names = names };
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

test "checkpoint admission: shard discovery deduplicates decoded names without skipping validation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const index_name = "model.safetensors.index.json";
    const text =
        \\{"weight_map":{"z":"sub/model.safetensors","a":"b.safetensors","y":"sub/model.safetensors",
        \\ "x":"\u0062.safetensors","b":"b.safetensors"}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = index_name, .data = text });
    var plan = try Plan.read(a, io, dir);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 2), plan.names.len);
    try std.testing.expectEqualStrings("b.safetensors", plan.names[0]);
    try std.testing.expectEqualStrings("sub/model.safetensors", plan.names[1]);
    const map = plan.map.?;
    try std.testing.expectEqual(@as(usize, 5), map.count());
    try std.testing.expectEqualStrings("z", map.keys()[0]);
    try std.testing.expectEqualStrings("b.safetensors", map.get("x").?.string);
    try std.testing.expectEqualStrings("sub/model.safetensors", map.get("y").?.string);

    for ([_][]const u8{
        "{\"weight_map\":{\"a\":\"b.safetensors\",\"b\":\"b.safetensors\",\"c\":\"\"}}",
        "{\"weight_map\":{\"a\":\"b.safetensors\",\"b\":\"b.safetensors\",\"c\":\"sub/../b.safetensors\"}}",
        "{\"weight_map\":{\"a\":\"b.safetensors\",\"b\":\"b.safetensors\",\"c\":0}}",
    }) |bad| {
        try tmp.dir.writeFile(io, .{ .sub_path = index_name, .data = bad });
        try std.testing.expectError(error.BadIndex, Plan.read(a, io, dir));
    }
}
