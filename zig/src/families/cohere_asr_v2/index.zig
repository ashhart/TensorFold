//! A sharded checkpoint's model.safetensors.index.json against the tensor map, before any shard is opened.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");

pub const Problem = layout.Problem;
pub const Error = layout.Error || error{BadIndex};

/// Longest shard file name taken; a name is one plain file beside the index.
pub const max_file = 255;

pub const Shards = struct {
    /// Distinct shard files the map names.
    files: usize,
    /// The BF16 bytes the map's model tensors need: a stated total_size below it is refused.
    model_bytes: u64,
};

fn refuse(p: *Problem, e: Error, comptime fmt: []const u8, args: anytype) Error {
    var w: std.Io.Writer = .fixed(&p.bytes);
    w.print(fmt, args) catch {};
    p.len = w.end;
    return e;
}

/// A shard name that stays in the checkpoint's directory and names a safetensors file.
pub fn plainFile(name: []const u8) bool {
    if (name.len == 0 or name.len > max_file or name[0] == '.') return false;
    if (std.mem.indexOfAny(u8, name, "/\\:\x00") != null) return false;
    return std.mem.endsWith(u8, name, ".safetensors") and name.len > ".safetensors".len;
}

/// A name the layout skips: the featurizer, a BatchNorm step counter, a tied proj_out.
fn skipped(c: cfg.Config, name: []const u8) bool {
    if (std.mem.startsWith(u8, name, layout.ignored_prefix)) return true;
    if (std.mem.endsWith(u8, name, layout.batches_suffix) and std.mem.indexOf(u8, name, ".conv.norm") != null) return true;
    return c.tie and std.mem.eql(u8, name, "proj_out.weight");
}

/// Every model tensor mapped once to a plain shard file, nothing else mapped, and a total_size that holds them.
pub fn check(gpa: std.mem.Allocator, list: []const layout.Spec, c: cfg.Config, json: []const u8, p: *Problem) Error!Shards {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return refuse(p, error.BadIndex, "model.safetensors.index.json is not JSON ({s})", .{@errorName(e)}),
    };
    defer parsed.deinit();
    if (parsed.value != .object) return refuse(p, error.BadIndex, "model.safetensors.index.json is not an object", .{});
    const root = parsed.value.object;
    const map_value = root.get("weight_map") orelse return refuse(p, error.BadIndex, "weight_map is missing", .{});
    if (map_value != .object) return refuse(p, error.BadIndex, "weight_map is not an object", .{});
    const map = map_value.object;
    var files: std.StringHashMapUnmanaged(void) = .empty;
    defer files.deinit(gpa);
    var it = map.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        const v = e.value_ptr.*;
        if (v != .string or !plainFile(v.string))
            return refuse(p, error.BadIndex, "{s}: its shard is not one .safetensors file beside the index", .{name});
        try files.put(gpa, v.string, {});
        if (layout.find(list, name) == null and !skipped(c, name))
            return refuse(p, error.ExtraTensor, "{s}: not a tensor this config implies", .{name});
    }
    var bytes: u64 = 0;
    for (list) |s| {
        if (map.get(s.name) == null) return refuse(p, error.MissingTensor, "{s}: missing from the weight map", .{s.name});
        bytes = std.math.add(u64, bytes, std.math.mul(u64, s.elems(), 2) catch return error.BadShape) catch return error.BadShape;
    }
    if (root.get("metadata")) |m| {
        if (m != .object) return refuse(p, error.BadIndex, "metadata is not an object", .{});
        if (m.object.get("total_size")) |v| {
            if (v != .integer or v.integer < 0) return refuse(p, error.BadIndex, "metadata.total_size is not a byte count", .{});
            if (@as(u64, @intCast(v.integer)) < bytes)
                return refuse(p, error.BadIndex, "metadata.total_size {d} is below the {d} BF16 bytes the map's tensors need", .{ v.integer, bytes });
        }
    }
    return .{ .files = files.count(), .model_bytes = bytes };
}
