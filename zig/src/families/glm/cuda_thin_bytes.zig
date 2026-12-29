//! GLM's weight bytes, counted by tensor from the safetensors headers: only those the loader reads.
const std = @import("std");
const core = @import("core");

/// What a load reads of the safetensors: with `mtp` the layers from `layers` on, with `oproj` the body's o_proj.
pub const Load = struct {
    prefix: []const u8 = "model.language_model.",
    layers: u32,
    mtp: bool,
    oproj: bool = true,

    fn layerIndex(l: Load, name: []const u8) ?u32 {
        const at = l.prefix.len + "layers.".len;
        if (!std.mem.startsWith(u8, name, l.prefix) or !std.mem.startsWith(u8, name[l.prefix.len..], "layers.")) return null;
        return std.fmt.parseInt(u32, name[at .. std.mem.indexOfScalarPos(u8, name, at, '.') orelse name.len], 10) catch null;
    }

    /// Whether a load of the first `keep` layers reads `name`; every tensor outside a layer is read.
    fn reads(l: Load, name: []const u8, keep: u32) bool {
        const i = l.layerIndex(name) orelse return true;
        if (i >= l.layers) return l.mtp;
        return i < keep and (l.oproj or std.mem.indexOf(u8, name, ".self_attn.o_proj.") == null);
    }
};

/// The body layers TF_GLM_LAYERS keeps; null where it is unset, or where the open refuses it by name.
pub fn kept(setting: ?[]const u8, layers: u32) ?u32 {
    const keep = std.fmt.parseInt(u32, setting orelse return null, 10) catch return null;
    return if (keep == 0 or keep > layers) null else keep;
}

/// Bytes `weightShare` divides: the files' `total` less the tensors left unread, or under TF_GLM_LAYERS those read.
pub fn count(a: std.mem.Allocator, io: std.Io, dir: []const u8, total: u64, setting: ?[]const u8, l: Load) u64 {
    if (kept(setting, l.layers)) |keep| return bytes(a, io, dir, l, keep, true) catch total;
    if (l.mtp and l.oproj) return total;
    return total -| (bytes(a, io, dir, l, l.layers, false) catch 0);
}

/// The stored bytes of the tensors a load of the first `keep` layers reads, or leaves with `read` false.
pub fn bytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, l: Load, keep: u32, read: bool) !u64 {
    var ck = try core.Checkpoint.openModelPrefixes(a, io, dir, &.{ l.prefix, "lm_head." });
    defer ck.close();
    var total: u64 = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |name| {
        if (l.reads(name, keep) == read) total += f.get(name).?.bytes.len;
    };
    return total;
}

/// One safetensors file of BF16 tensors, `sizes[i]` elements each, under `names[i]`.
fn writeShard(dir: std.Io.Dir, io: std.Io, path: []const u8, names: []const []const u8, sizes: []const usize) !void {
    const a = std.testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(a);
    try header.append(a, '{');
    var at: usize = 0;
    for (names, sizes, 0..) |n, s, i| {
        if (i > 0) try header.append(a, ',');
        try header.print(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ n, s, at, at + 2 * s });
        at += 2 * s;
    }
    try header.append(a, '}');
    const data = try a.alloc(u8, 8 + header.items.len + at);
    defer a.free(data);
    std.mem.writeInt(u64, data[0..8], header.items.len, .little);
    @memcpy(data[8..][0..header.items.len], header.items);
    @memset(data[8 + header.items.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = path, .data = data });
}

test "GLM thin weights: TF_GLM_LAYERS counts the layers below N, MTP with drafts, the rest whole; unset keeps the files" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // three layers and one MTP layer (index 3), over two shards an index names; a tower the loader does not read
    const one = [_][]const u8{ "model.language_model.embed_tokens.weight", "model.language_model.layers.0.mlp.w", "model.language_model.layers.1.mlp.w", "model.visual.blocks.0.w" };
    const two = [_][]const u8{ "model.language_model.layers.2.mlp.w", "model.language_model.layers.3.mlp.w", "model.language_model.layers.10.mlp.w", "model.language_model.norm.weight", "lm_head.weight" };
    try writeShard(tmp.dir, io, "model-1.safetensors", &one, &.{ 64, 100, 101, 1000 });
    try writeShard(tmp.dir, io, "model-2.safetensors", &two, &.{ 102, 50, 7, 8, 32 });
    var index: std.ArrayList(u8) = .empty;
    defer index.deinit(a);
    try index.appendSlice(a, "{\"metadata\":{},\"weight_map\":{");
    for (one) |n| try index.print(a, "\"{s}\":\"model-1.safetensors\",", .{n});
    for (two, 0..) |n, i| try index.print(a, "\"{s}\":\"model-2.safetensors\"{s}", .{ n, if (i + 1 < two.len) "," else "" });
    try index.appendSlice(a, "}}");
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.items });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const outside = 2 * (64 + 8 + 32); // embedding, norm, head
    const plain: Load = .{ .layers = 3, .mtp = false };
    const drafted: Load = .{ .layers = 3, .mtp = true };
    try std.testing.expectEqual(@as(u64, outside + 2 * (100 + 101)), try bytes(a, io, dir, plain, 2, true));
    try std.testing.expectEqual(@as(u64, outside + 2 * (100 + 101 + 50 + 7)), try bytes(a, io, dir, drafted, 2, true));
    try std.testing.expectEqual(@as(u64, outside + 2 * (100 + 101 + 102)), try bytes(a, io, dir, plain, 3, true));
    try std.testing.expectEqual(@as(u64, outside + 2 * 100), count(a, io, dir, 999, "1", plain));
    try std.testing.expectEqual(@as(u64, 999 - 2 * (50 + 7)), count(a, io, dir, 999, null, plain));
    // unset, malformed, 0 or past the config's layers: the files' count, as before
    for ([_]?[]const u8{ null, "x", "0", "4" }) |s| try std.testing.expectEqual(@as(u64, 999), count(a, io, dir, 999, s, drafted));
}
