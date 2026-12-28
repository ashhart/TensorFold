//! The forced aligner's manifest.json, read with every JSON kind, integer range and shard name checked first.
const std = @import("std");
const Value = std.json.Value;
const Object = std.json.ObjectMap;
const shardName = @import("checkpoint_config").index.shardName;

pub const Dtype = enum { f32, q8 };
/// A tensor's stored values: their kind, the shard's index in `shards`, and byte offsets of values and q8 scales.
pub const Entry = struct { dtype: Dtype, shard: usize, offset: usize, scales_offset: usize = 0 };

pub const Manifest = struct {
    tensors: Object,
    shards: []const []const u8,

    /// The manifest in `text` (`a` owns it all), its meta holding each of `wants`' (key, value) pairs.
    pub fn parse(a: std.mem.Allocator, text: []const u8, comptime wants: anytype) !Manifest {
        const root = try object(std.json.parseFromSliceLeaky(Value, a, text, .{}) catch return error.BadAlignerManifest);
        const meta = try object(root.get("meta"));
        inline for (wants) |want| if (try int(meta, want[0]) != want[1]) return error.UnsupportedAligner;
        const format = meta.get("format") orelse return error.BadAlignerManifest;
        if (format != .string) return error.BadAlignerManifest;
        if (!std.mem.eql(u8, format.string, "fusealign-gguf/1")) return error.UnsupportedAligner;
        const list = root.get("shards") orelse return error.BadAlignerManifest;
        if (list != .array) return error.BadAlignerManifest;
        const shards = try a.alloc([]const u8, list.array.items.len);
        for (shards, list.array.items) |*s, v| {
            if (v != .string or !shardName(v.string)) return error.BadAlignerManifest;
            s.* = v.string;
        }
        return .{ .tensors = try object(root.get("tensors")), .shards = shards };
    }

    /// The tensor `name`, which must hold exactly `count` values and name a listed shard.
    pub fn entry(m: Manifest, name: []const u8, count: usize) !Entry {
        const e = try object(m.tensors.get(name) orelse return error.MissingAlignerTensor);
        const shape = e.get("shape") orelse return error.BadAlignerManifest;
        if (shape != .array) return error.BadAlignerManifest;
        var n: usize = 1;
        for (shape.array.items) |d| n = std.math.mul(usize, n, try size(d)) catch return error.BadAlignerManifest;
        if (n != count) return error.ShapeMismatch;
        const kind = e.get("dtype") orelse return error.BadAlignerManifest;
        if (kind != .string) return error.BadAlignerManifest;
        const dtype = std.meta.stringToEnum(Dtype, kind.string) orelse return error.BadAlignerManifest;
        const shard = try int(e, "shard");
        if (shard >= m.shards.len) return error.BadAlignerManifest;
        const scales = if (dtype == .q8) try int(e, "scales_offset") else 0;
        return .{ .dtype = dtype, .shard = shard, .offset = try int(e, "offset"), .scales_offset = scales };
    }
};

fn object(v: ?Value) !Object {
    const o = v orelse return error.BadAlignerManifest;
    return if (o == .object) o.object else error.BadAlignerManifest;
}

/// A non-negative integer as usize: any other JSON kind or range is refused before the cast.
fn size(v: Value) !usize {
    if (v != .integer or v.integer < 0) return error.BadAlignerManifest;
    return std.math.cast(usize, v.integer) orelse error.BadAlignerManifest;
}

fn int(o: Object, key: []const u8) !usize {
    return size(o.get(key) orelse return error.BadAlignerManifest);
}

const fixture =
    \\{"meta": {"dim": 4, "format": "fusealign-gguf/1"}, "shards": ["a.bin", "sub/b.bin"],
    \\ "tensors": {"w": {"shape": [2, 32], "dtype": "q8", "shard": 1, "offset": 0, "scales_offset": 64}}}
;

fn parseEdited(a: std.mem.Allocator, from: []const u8, to: []const u8) !Manifest {
    const text = try std.mem.replaceOwned(u8, a, fixture, from, to);
    if (std.mem.eql(u8, text, fixture)) return error.TestFixtureUnchanged;
    return Manifest.parse(a, text, .{.{ "dim", 4 }});
}

test "zonos3 aligner manifest: a listed tensor in a listed shard" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const m = try Manifest.parse(arena.allocator(), fixture, .{.{ "dim", 4 }});
    const e = try m.entry("w", 64);
    try std.testing.expectEqual(Dtype.q8, e.dtype);
    try std.testing.expectEqualStrings("sub/b.bin", m.shards[e.shard]);
    try std.testing.expectEqual(@as(usize, 64), e.scales_offset);
    try std.testing.expectError(error.ShapeMismatch, m.entry("w", 32));
    try std.testing.expectError(error.MissingAlignerTensor, m.entry("x", 64));
    try std.testing.expectError(error.UnsupportedAligner, Manifest.parse(arena.allocator(), fixture, .{.{ "dim", 8 }}));
}

test "zonos3 aligner manifest: kinds, ranges, shard indices and shard names are refused before use" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Case = struct { from: []const u8, to: []const u8 };
    const at_parse = [_]Case{
        .{ .from = "[\"a.bin\", \"sub/b.bin\"]", .to = "[\"a.bin\", \"../evil.safetensors\"]" },
        .{ .from = "[\"a.bin\", \"sub/b.bin\"]", .to = "[\"a.bin\", \"/etc/passwd\"]" },
        .{ .from = "[\"a.bin\", \"sub/b.bin\"]", .to = "[\"a.bin\", \"sub\\\\b.bin\"]" },
        .{ .from = "[\"a.bin\", \"sub/b.bin\"]", .to = "[\"a.bin\", 7]" },
        .{ .from = "[\"a.bin\", \"sub/b.bin\"]", .to = "\"a.bin\"" },
        .{ .from = "\"dim\": 4", .to = "\"dim\": \"4\"" },
        .{ .from = "\"dim\": 4", .to = "\"dim\": -4" },
        .{ .from = "\"fusealign-gguf/1\"", .to = "1" },
        .{ .from = "\"tensors\": {\"w\": {\"shape\": [2, 32], \"dtype\": \"q8\", \"shard\": 1, \"offset\": 0, \"scales_offset\": 64}}", .to = "\"tensors\": 5" },
    };
    for (at_parse) |c| try std.testing.expectError(error.BadAlignerManifest, parseEdited(a, c.from, c.to));
    const at_entry = [_]Case{
        .{ .from = "\"shard\": 1", .to = "\"shard\": 2" },
        .{ .from = "\"shard\": 1", .to = "\"shard\": -1" },
        .{ .from = "\"shard\": 1", .to = "\"shard\": \"1\"" },
        .{ .from = "[2, 32]", .to = "[-2, -32]" },
        .{ .from = "[2, 32]", .to = "[4294967296, 4294967296]" },
        .{ .from = "[2, 32]", .to = "[2.0, 32]" },
        .{ .from = "[2, 32]", .to = "64" },
        .{ .from = "\"q8\"", .to = "8" },
        .{ .from = "\"q8\"", .to = "\"q4\"" },
        .{ .from = "\"offset\": 0", .to = "\"offset\": -1" },
        .{ .from = "\"scales_offset\": 64", .to = "\"scales_offset\": null" },
        .{ .from = "{\"shape\": [2, 32], \"dtype\": \"q8\", \"shard\": 1, \"offset\": 0, \"scales_offset\": 64}", .to = "7" },
    };
    for (at_entry) |c| {
        const m = parseEdited(a, c.from, c.to) catch |err| {
            try std.testing.expectEqual(error.BadAlignerManifest, err); // a broken document is refused by the parse
            continue;
        };
        try std.testing.expectError(error.BadAlignerManifest, m.entry("w", 64));
    }
}
