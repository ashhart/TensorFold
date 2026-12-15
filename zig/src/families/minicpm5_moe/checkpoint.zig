//! A MiniCPM5 MoE checkpoint folder: config, the index or one file, every header's tensors, then the expert sidecars.
const std = @import("std");
const cfg = @import("config.zig");
const names = @import("names.zig");
const sidecars = @import("sidecars.zig");

pub const index_name = "model.safetensors.index.json";
pub const single_name = "model.safetensors";
/// safetensors caps its JSON header at 100 MB; a larger length is not a header.
pub const max_header = 100 * 1000 * 1000;

pub const Checkpoint = struct {
    config: cfg.Config,
    layout: names.Layout,
    /// Tensor bytes in the safetensors files: the non-expert set (TFQ-4.50) or everything (BF16).
    stored_bytes: u64,
    /// Routed and shared expert bytes: the sidecars' sizes (TFQ-4.50), or their share of `stored_bytes` (BF16).
    expert_bytes: u64,
    files: u32,
};

/// The admitted checkpoint at `dir`, or null with `why` naming the first file, key or tensor that does not match.
pub fn admit(a: std.mem.Allocator, io: std.Io, dir: []const u8, why: *[]const u8) !?Checkpoint {
    const raw = readSmall(a, io, dir, "config.json", 1 << 20) catch |e| {
        why.* = try std.fmt.allocPrint(a, "config.json: {t}", .{e});
        return null;
    };
    var config_why: []const u8 = "";
    const c = (try cfg.parse(a, raw, &config_why)) orelse {
        why.* = try std.fmt.allocPrint(a, "config.json: {s}", .{config_why});
        return null;
    };
    var map: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    var total: ?u64 = null;
    if (readSmall(a, io, dir, index_name, 64 << 20)) |text| {
        if (!try indexMap(a, text, &map, &total, why)) return null;
    } else |e| switch (e) {
        error.FileNotFound => {
            const keys = (try headerNames(a, io, dir, single_name, why)) orelse return null;
            for (keys) |k| try map.put(a, k, single_name);
        },
        else => {
            why.* = try std.fmt.allocPrint(a, "{s}: {t}", .{ index_name, e });
            return null;
        },
    }
    const layout: names.Layout = for (map.keys()) |k| {
        if (std.mem.indexOf(u8, k, ".mlp.experts.") != null) break .bf16;
    } else .tfq;
    const want = try names.list(a, c, layout);
    var by_name: std.StringHashMapUnmanaged(names.Tensor) = .empty;
    for (want) |t| try by_name.put(a, t.name, t);
    for (want) |t| if (!map.contains(t.name)) {
        why.* = try std.fmt.allocPrint(a, "{s} lacks tensor {s} ({s} layout)", .{ index_name, t.name, @tagName(layout) });
        return null;
    };
    for (map.keys()) |k| if (!by_name.contains(k)) {
        why.* = try std.fmt.allocPrint(a, "tensor {s} is not part of the {s} {s} layout", .{ k, cfg.model_type, @tagName(layout) });
        return null;
    };
    const expected = names.totalBytes(want);
    if (total) |n| if (n != expected) {
        why.* = try std.fmt.allocPrint(a, "{s} metadata.total_size is {d}; this config's {s} layout stores {d}", .{ index_name, n, @tagName(layout), expected });
        return null;
    };
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (map.values()) |f| try files.put(a, f, {});
    for (files.keys()) |file| if (!try checkHeader(a, io, dir, file, &map, &by_name, why)) return null;
    var expert_bytes = if (layout == .bf16) names.expertParams(c) * c.moeLayers() * 2 else 0;
    switch (layout) {
        .tfq => expert_bytes = (try sidecars.check(a, io, dir, c, why)) orelse return null,
        .bf16 => if (try sidecars.stray(a, io, dir)) |name| {
            why.* = try std.fmt.allocPrint(a, "{s} sits beside a BF16 checkpoint that stores its experts in safetensors", .{name});
            return null;
        },
    }
    return .{ .config = c, .layout = layout, .stored_bytes = expected, .expert_bytes = expert_bytes, .files = @intCast(files.count()) };
}

pub fn readSmall(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(a, &.{ dir, name });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(limit));
}

fn indexMap(a: std.mem.Allocator, text: []const u8, map: *std.StringArrayHashMapUnmanaged([]const u8), total: *?u64, why: *[]const u8) !bool {
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch {
        why.* = index_name ++ " is not valid JSON";
        return false;
    };
    const wm = if (v == .object) v.object.get("weight_map") else null;
    if (wm == null or wm.? != .object) {
        why.* = index_name ++ " has no weight_map object";
        return false;
    }
    const meta = v.object.get("metadata");
    const size = if (meta != null and meta.? == .object) meta.?.object.get("total_size") else null;
    if (size == null or size.? != .integer or size.?.integer < 0) {
        why.* = index_name ++ " has no metadata.total_size";
        return false;
    }
    total.* = @intCast(size.?.integer);
    var it = wm.?.object.iterator();
    while (it.next()) |e| {
        const f = e.value_ptr.*;
        if (f != .string or !plainFile(f.string)) {
            why.* = try std.fmt.allocPrint(a, "{s} maps {s} to a path that is not a .safetensors file in the folder", .{ index_name, e.key_ptr.* });
            return false;
        }
        try map.put(a, e.key_ptr.*, f.string);
    }
    return true;
}

fn plainFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".safetensors") and std.mem.indexOfAny(u8, name, "/\\") == null and name[0] != '.';
}

/// A safetensors header's JSON and the bytes after it, or an error naming why the file has no header.
const Header = struct { json: std.json.ObjectMap, data: u64 };

fn readHeader(a: std.mem.Allocator, io: std.Io, dir: []const u8, file: []const u8, why: *[]const u8) !?Header {
    const path = try std.fs.path.join(a, &.{ dir, file });
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch |e| {
        why.* = try std.fmt.allocPrint(a, "{s}: {t}", .{ file, e });
        return null;
    };
    defer f.close(io);
    const size = try f.length(io);
    var head: [8]u8 = @splat(0);
    const got = if (size >= 8) try f.readPositionalAll(io, &head, 0) else 0;
    const n = std.mem.readInt(u64, &head, .little);
    if (got != 8 or n == 0 or n > max_header or n > size - 8) {
        why.* = try std.fmt.allocPrint(a, "{s} has no safetensors header", .{file});
        return null;
    }
    const text = try a.alloc(u8, @intCast(n));
    if (try f.readPositionalAll(io, text, 8) != text.len) return error.EndOfStream;
    const v = std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}) catch null;
    if (v == null or v.? != .object) {
        why.* = try std.fmt.allocPrint(a, "{s}'s safetensors header is not a JSON object", .{file});
        return null;
    }
    return .{ .json = v.?.object, .data = size - 8 - n };
}

fn headerNames(a: std.mem.Allocator, io: std.Io, dir: []const u8, file: []const u8, why: *[]const u8) !?[]const []const u8 {
    const h = (try readHeader(a, io, dir, file, why)) orelse return null;
    var out: std.ArrayList([]const u8) = .empty;
    for (h.json.keys()) |k| if (!std.mem.eql(u8, k, "__metadata__")) try out.append(a, k);
    return try out.toOwnedSlice(a);
}

/// Each tensor `map` places in `file` has its dtype, shape and an in-file extent; the header names no other tensor.
fn checkHeader(a: std.mem.Allocator, io: std.Io, dir: []const u8, file: []const u8, map: *const std.StringArrayHashMapUnmanaged([]const u8), want: *const std.StringHashMapUnmanaged(names.Tensor), why: *[]const u8) !bool {
    const h = (try readHeader(a, io, dir, file, why)) orelse return false;
    var it = h.json.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        const owner = map.get(key);
        if (owner == null or !std.mem.eql(u8, owner.?, file)) {
            why.* = try std.fmt.allocPrint(a, "{s} stores {s}, which the index does not place there", .{ file, key });
            return false;
        }
        if (!entryMatches(e.value_ptr.*, want.get(key).?, h.data)) {
            const t = want.get(key).?;
            why.* = try std.fmt.allocPrint(a, "{s}: {s} must be {s} [{d}{s}] inside the file", .{ file, key, t.dtype.name(), t.rows, if (t.cols == 0) "" else try std.fmt.allocPrint(a, ", {d}", .{t.cols}) });
            return false;
        }
    }
    for (map.keys(), map.values()) |k, f| if (std.mem.eql(u8, f, file) and h.json.get(k) == null) {
        why.* = try std.fmt.allocPrint(a, "{s} does not store {s}, which the index places there", .{ file, k });
        return false;
    };
    return true;
}

fn entryMatches(v: std.json.Value, t: names.Tensor, data: u64) bool {
    if (v != .object) return false;
    const dtype = v.object.get("dtype") orelse return false;
    const shape = v.object.get("shape") orelse return false;
    const offsets = v.object.get("data_offsets") orelse return false;
    if (dtype != .string or !std.mem.eql(u8, dtype.string, t.dtype.name())) return false;
    if (shape != .array or shape.array.items.len != t.rank()) return false;
    const dims = [2]u64{ t.rows, t.cols };
    for (shape.array.items, 0..) |d, i| if (d != .integer or d.integer < 0 or @as(u64, @intCast(d.integer)) != dims[i]) return false;
    if (offsets != .array or offsets.array.items.len != 2) return false;
    const lo = offsets.array.items[0];
    const hi = offsets.array.items[1];
    if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return false;
    return @as(u64, @intCast(hi.integer)) <= data and @as(u64, @intCast(hi.integer - lo.integer)) == t.bytes();
}
