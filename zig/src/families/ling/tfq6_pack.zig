//! Which TFQ6 files a Ling checkpoint directory holds: their names, the dense manifest and completeness. No GPU.
const std = @import("std");
const Why = @import("config.zig").Why;

pub const manifest_name = "tfq6_manifest.json";
/// Dense shards one manifest may list.
pub const max_shards = 64;
/// Prompt rows a round for a TFQ6 pack: the routed scratch grows with rows times picks.
pub const prefill_rows: u32 = 512;

/// `moe_LNN.tffp6`, the routed experts of one layer as tfq6-moe-convert names them.
pub fn expertsName(buf: []u8, layer: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "moe_L{d:0>2}.tffp6", .{layer});
}

fn exists(io: std.Io, dir: []const u8, name: []const u8) !bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name }) catch return error.NameTooLong;
    std.Io.Dir.cwd().access(io, path, .{}) catch |e| switch (e) {
        error.FileNotFound => return false,
        else => return e,
    };
    return true;
}

pub const Found = struct {
    /// tfq6_manifest.json is there: attention, dense and shared matrices may come from its shards.
    dense: bool = false,
    /// Every MoE layer has its moe_LNN.tffp6.
    routed: bool = false,

    pub fn any(f: Found) bool {
        return f.dense or f.routed;
    }
};

/// What `dir` holds for MoE layers `first_moe..layers` (an MTP layer is the last); some layers only is refused.
pub fn detect(io: std.Io, dir: []const u8, first_moe: u32, layers: u32, why: *Why) !Found {
    var have: u32 = 0;
    var missing: ?u32 = null;
    for (first_moe..layers) |li| {
        var buf: [32]u8 = undefined;
        if (try exists(io, dir, try expertsName(&buf, li))) have += 1 else if (missing == null) missing = @intCast(li);
    }
    if (have != 0) if (missing) |li| {
        why.set("Ling: the TFQ6 pack is incomplete: {d} of {d} MoE layers have their experts, moe_L{d:0>2}.tffp6 is missing", .{ have, layers - first_moe, li });
        return error.IncompleteTfq6Pack;
    };
    return .{ .dense = try exists(io, dir, manifest_name), .routed = have != 0 };
}

/// The dense shard file names of tfq6_manifest.json, in `arena`: at least one, each once.
pub fn shardNames(arena: std.mem.Allocator, bytes: []const u8, why: *Why) ![]const []const u8 {
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena, bytes, .{}) catch {
        why.set("Ling: {s} is not JSON", .{manifest_name});
        return error.BadTfq6Manifest;
    };
    const o = if (root == .object) root.object else {
        why.set("Ling: {s} is not an object", .{manifest_name});
        return error.BadTfq6Manifest;
    };
    if (o.get("format")) |f| if (f != .string or !std.mem.eql(u8, f.string, "TFQ6")) {
        why.set("Ling: {s} names another format than TFQ6", .{manifest_name});
        return error.BadTfq6Manifest;
    };
    const list = o.get("tfq_shards") orelse std.json.Value{ .null = {} };
    if (list != .array or list.array.items.len == 0 or list.array.items.len > max_shards) {
        why.set("Ling: {s} needs a tfq_shards list of 1 to {d} files", .{ manifest_name, max_shards });
        return error.BadTfq6Manifest;
    }
    const names = try arena.alloc([]const u8, list.array.items.len);
    for (list.array.items, names, 0..) |v, *name, i| {
        // the suffix also keeps "." and ".." out
        if (v != .string or !std.mem.endsWith(u8, v.string, ".tffp6") or !std.mem.eql(u8, std.fs.path.basename(v.string), v.string)) {
            why.set("Ling: {s} lists a shard that is not a plain .tffp6 file name", .{manifest_name});
            return error.BadTfq6Manifest;
        }
        for (names[0..i]) |before| if (std.mem.eql(u8, before, v.string)) {
            why.set("Ling: {s} lists {s} twice", .{ manifest_name, before });
            return error.BadTfq6Manifest;
        };
        name.* = v.string;
    }
    return names;
}

const t = std.testing;

test "Ling TFQ6 pack: detection takes all or none of the MoE layers and names the first missing file" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var why: Why = .{};

    try t.expectEqual(Found{}, try detect(io, dir, 1, 4, &why));
    try t.expect(!(Found{}).any());
    try tmp.dir.writeFile(io, .{ .sub_path = manifest_name, .data = "{}" });
    try t.expectEqual(Found{ .dense = true }, try detect(io, dir, 1, 4, &why));

    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L03.tffp6", .data = "" });
    try t.expectError(error.IncompleteTfq6Pack, detect(io, dir, 1, 4, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "moe_L02.tffp6 is missing") != null);
    try t.expect(std.mem.indexOf(u8, why.text(), "2 of 3") != null);

    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L02.tffp6", .data = "" });
    try t.expectEqual(Found{ .dense = true, .routed = true }, try detect(io, dir, 1, 4, &why));
    // layer 4 as the MTP layer: its file is asked for like the others
    try t.expectError(error.IncompleteTfq6Pack, detect(io, dir, 1, 5, &why));
    try t.expect(std.mem.indexOf(u8, why.text(), "moe_L04.tffp6 is missing") != null);
    // a file of a dense layer does not count, and a model without MoE layers has no routed experts
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L00.tffp6", .data = "" });
    try t.expectEqual(Found{ .dense = true, .routed = false }, try detect(io, dir, 4, 4, &why));
}

test "Ling TFQ6 pack: the manifest gives plain shard names and refuses anything else" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var why: Why = .{};
    const names = try shardNames(a, "{\"format\":\"TFQ6\",\"tfq_shards\":[\"tfq6-00001-of-00002.tffp6\",\"b.tffp6\"]}", &why);
    try t.expectEqual(@as(usize, 2), names.len);
    try t.expectEqualStrings("tfq6-00001-of-00002.tffp6", names[0]);
    const bad = [_][]const u8{
        "not json",                                               "[]",                                "{}",
        "{\"format\":\"TFQ3\",\"tfq_shards\":[\"a.tffp6\"]}",     "{\"tfq_shards\":[\"../x.tffp6\"]}", "{\"tfq_shards\":[\"a/b.tffp6\"]}",
        "{\"tfq_shards\":[7]}",                                   "{\"tfq_shards\":\"a.tffp6\"}",      "{\"tfq_shards\":[\"\"]}",
        "{\"tfq_shards\":[]}",                                    "{\"tfq_shards\":[\".\"]}",          "{\"tfq_shards\":[\"..\"]}",
        "{\"tfq_shards\":[\"a.tffp6\",\"b.tffp6\",\"a.tffp6\"]}",
    };
    for (bad) |text| {
        why = .{};
        try t.expectError(error.BadTfq6Manifest, shardNames(a, text, &why));
        try t.expect(why.text().len > 0);
    }
}

test "Ling TFQ6 pack: expert file names keep two digits and grow past 99" {
    var buf: [32]u8 = undefined;
    try t.expectEqualStrings("moe_L04.tffp6", try expertsName(&buf, 4));
    try t.expectEqualStrings("moe_L71.tffp6", try expertsName(&buf, 71));
    try t.expectEqualStrings("moe_L100.tffp6", try expertsName(&buf, 100));
}
