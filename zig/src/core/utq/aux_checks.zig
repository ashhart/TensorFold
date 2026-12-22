//! Cross-check auxiliary passthrough weights against both UTQ manifests and their group-64 scales.

const std = @import("std");
const aux = @import("auxiliary.zig");
const shard = @import("shard.zig");
const fmt = @import("format.zig");

const Allocator = std.mem.Allocator;
const Object = std.json.ObjectMap;
const Kind = aux.Kind;
const Features = std.EnumSet(Kind);
const Member = struct { id: aux.FileId, file: []const u8, start: u64, entry: shard.TensorEntry };
const Members = std.StringHashMapUnmanaged(Member);
const Names = std.StringHashMapUnmanaged(void);

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn matches(obj: Object, key: []const u8, value: []const u8) bool {
    const v = obj.get(key) orelse return false;
    return v == .string and eq(v.string, value);
}

pub fn features(cfg: Object) !Features {
    var result = Features.empty;
    const list = cfg.get("required_features") orelse return result;
    if (list != .array) return error.UnsupportedRequiredFeature;
    for (list.array.items) |item| {
        if (item != .string) return error.UnsupportedRequiredFeature;
        if (std.meta.stringToEnum(Kind, item.string)) |kind| {
            result.insert(kind);
        } else if (!fmt.isKnownFeature(item.string)) return error.UnsupportedRequiredFeature;
    }
    return result;
}

fn checkPle(obj: Object, enabled: bool) !void {
    if (matches(obj, "ple_embedding_dtype", "nf4_gs64") != enabled) return error.InvalidAuxManifest;
}

pub fn checkConfig(cfg: Object, model: ?Object, declared: Features) !void {
    const ple = declared.contains(.nf4_ple_gs64);
    try checkPle(cfg, ple);
    const m = model orelse return;
    const q = m.get("quantization_config");
    if (q != null and q.? == .object) {
        if (!(try features(q.?.object)).eql(declared)) return error.InvalidAuxManifest;
        if (declared.count() != 0 and !matches(q.?.object, "quant_method", "utq")) return error.InvalidAuxManifest;
    } else if (declared.count() != 0) return error.InvalidAuxManifest;

    if (m.get("text_config")) |text| {
        if (text == .object and (text.object.get("ple_embedding_dtype") orelse .null) != .null) {
            try checkPle(text.object, ple);
            if ((m.get("ple_embedding_dtype") orelse .null) == .null) return;
        }
    }
    try checkPle(m, ple);
}

fn isMtp(key: []const u8) bool {
    var parts = std.mem.splitScalar(u8, key, '.');
    while (parts.next()) |part| if (eq(part, "mtp")) return true;
    return false;
}

const ple_marker = ".ple.ple_embedding.ngram_embedding.";

fn isPle(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ple_marker) != null;
}

fn splitParts(model: ?Object) !?usize {
    const cfg = model orelse return null;
    const text = cfg.get("text_config") orelse .null;
    const owner = if (text == .object) text.object else cfg;
    const n = owner.get("split_ngram_parts") orelse return null;
    if (n == .null) return null;
    if (n != .integer or n.integer <= 0) return error.InvalidAuxManifest;
    return std.math.cast(usize, n.integer) orelse error.InvalidAuxManifest;
}

const Part = struct { prefix: []const u8, number: usize };

/// Recognize only a terminal .shard_<digits>.weight, including for FP8 scale ownership.
fn shardPart(key: []const u8) ?Part {
    if (!std.mem.endsWith(u8, key, ".weight")) return null;
    const base = stem(key);
    const at = std.mem.lastIndexOf(u8, base, ".shard_") orelse return null;
    const digits = base[at + ".shard_".len ..];
    if (digits.len == 0) return null;
    for (digits) |c| if (!std.ascii.isDigit(c)) return null;
    return .{ .prefix = base[0..at], .number = std.fmt.parseInt(usize, digits, 10) catch return null };
}

const Table = struct {
    width: usize,
    sharded: bool,
    ids: std.AutoHashMapUnmanaged(usize, void) = .empty,
};

fn checkPleTables(a: Allocator, members: *const Members, expected: ?usize) !void {
    var tables: std.StringHashMapUnmanaged(Table) = .empty;
    var it = members.valueIterator();
    while (it.next()) |m| {
        const t = m.entry;
        const at = std.mem.indexOf(u8, t.name, ple_marker) orelse continue;
        if (!std.mem.endsWith(u8, t.name, ".weight")) continue;
        const prefix = t.name[0 .. at + ple_marker.len - 1];
        const part = shardPart(t.name);
        if (!eq(prefix, if (part) |v| v.prefix else stem(t.name))) return error.InvalidAuxManifest;
        if (t.dtype != .u8 or t.rank != 2 or t.shape[0] == 0 or t.shape[1] == 0) return error.InvalidAuxShape;
        const slot = try tables.getOrPut(a, prefix);
        const table = slot.value_ptr;
        if (!slot.found_existing) table.* = .{ .width = t.shape[1], .sharded = part != null };
        if (table.width != t.shape[1]) return error.InvalidAuxShape;
        if (table.sharded != (part != null)) return error.InvalidAuxManifest;
        if (part) |v| {
            if ((try table.ids.getOrPut(a, v.number)).found_existing) return error.InvalidAuxManifest;
        }
    }
    var groups = tables.valueIterator();
    while (groups.next()) |table| {
        if (!table.sharded) continue;
        const n = table.ids.count();
        if (expected) |count| if (n != count) return error.InvalidAuxManifest;
        // Bound the scan by actual membership, never by an untrusted shard number.
        for (0..n) |i| if (!table.ids.contains(i)) return error.InvalidAuxManifest;
    }
}

fn classify(t: shard.TensorEntry) ?Kind {
    if (t.dtype == .i8) return .int8_gs64;
    if (t.dtype != .u8) return null;
    if (isPle(t.name) and std.mem.endsWith(u8, t.name, ".weight")) return .nf4_ple_gs64;
    if (isMtp(t.name)) return .nf4_mtp_gs64;
    return null;
}

fn stem(key: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, key, ".weight")) key[0 .. key.len - ".weight".len] else key;
}

fn addTensor(index: *aux.Index, kind: Kind, weight: Member, scale: Member) !void {
    const shape = weight.entry.shapeSlice();
    if (shape.len != 2 and !(kind == .nf4_mtp_gs64 and shape.len == 3)) return error.InvalidAuxShape;
    for (shape) |d| if (d == 0) return error.InvalidAuxShape;
    const last = shape.len - 1;
    const group: usize = if (kind == .int8_gs64) 64 else 32;
    if (shape[last] % group != 0) return error.InvalidAuxShape;
    const sc = scale.entry.shapeSlice();
    if (scale.entry.dtype != .f16 or sc.len != shape.len or sc[last] != shape[last] / group or
        !std.mem.eql(usize, sc[0..last], shape[0..last])) return error.InvalidAuxScale;
    const a = index.arena.allocator();
    try index.tensors.put(a, try a.dupe(u8, weight.entry.name), .{
        .kind = kind,
        .weight_shard = try a.dupe(u8, weight.file),
        .scale_shard = try a.dupe(u8, scale.file),
        .weight_id = weight.id,
        .scale_id = scale.id,
        .weight_offset = weight.start + weight.entry.begin,
        .scale_offset = scale.start + scale.entry.begin,
        .planes = if (shape.len == 3) shape[0] else 1,
        .rows = shape[last - 1],
        .groups_per_row = shape[last] / group,
    });
}

fn checkList(cfg: Object, field: []const u8, kind: Kind, index: *const aux.Index) !void {
    var total: usize = 0;
    var it = index.tensors.valueIterator();
    while (it.next()) |t| if (t.kind == kind) {
        total += 1;
    };
    const list = cfg.get(field) orelse {
        if (total > 0) return error.InvalidAuxManifest;
        return;
    };
    if (list != .array or list.array.items.len != total) return error.InvalidAuxManifest;
    var prev: []const u8 = "";
    for (list.array.items) |v| {
        if (v != .string or std.mem.order(u8, prev, v.string) != .lt) return error.InvalidAuxManifest;
        const t = index.tensors.get(v.string) orelse return error.InvalidAuxManifest;
        if (t.kind != kind) return error.InvalidAuxManifest;
        prev = v.string;
    }
}

fn checkScales(a: Allocator, members: *const Members, used: *const Names, has_nf4_ple: bool) !void {
    var fp8: Names = .empty;
    var it = members.valueIterator();
    while (it.next()) |m| {
        if (m.entry.dtype != .f8_e4m3 and m.entry.dtype != .f8_e5m2) continue;
        const prefix = stem(m.entry.name);
        if (shardPart(m.entry.name)) |part| {
            try fp8.put(a, part.prefix, {});
            if (isPle(m.entry.name)) continue;
        }
        try fp8.put(a, prefix, {});
    }

    var names = members.keyIterator();
    while (names.next()) |p| {
        const key = p.*;
        if (used.contains(key)) continue;
        for ([_][]const u8{ ".weight_scale", ".weight_scale_inv", ".weight_scale_2", ".scale_inv", ".scale" }) |suffix| {
            if (!std.mem.endsWith(u8, key, suffix)) continue;
            const base = key[0 .. key.len - suffix.len];
            const canonical = eq(suffix, ".weight_scale");
            if (isPle(key)) {
                if (canonical and !has_nf4_ple and fp8.contains(base)) break;
                return error.InvalidAuxScale;
            }
            if (used.contains(try std.fmt.allocPrint(a, "{s}.weight_scale", .{base}))) return error.InvalidAuxScale;
            if (fp8.contains(base)) break;
            if (canonical or isMtp(key) or members.contains(base) or
                members.contains(try std.fmt.allocPrint(a, "{s}.weight", .{base}))) return error.InvalidAuxScale;
            break;
        }
    }
}

pub fn validate(
    a: Allocator,
    cfg: Object,
    declared: Features,
    model: ?Object,
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
    index: *aux.Index,
) !void {
    var members: Members = .empty;
    var files = loaded.iterator();
    while (files.next()) |file| {
        const info = file.value_ptr;
        if (!info.is_passthrough) continue;
        const id = aux.FileId{ .size = info.file_bytes, .inode = info.inode orelse return error.MissingShard };
        for (info.tensors.values()) |t| {
            try members.put(a, t.name, .{ .id = id, .file = file.key_ptr.*, .start = info.data_start, .entry = t });
        }
    }

    if (declared.contains(.nf4_ple_gs64)) try checkPleTables(a, &members, try splitParts(model));
    var actual = Features.empty;
    var used: Names = .empty;
    var it = members.valueIterator();
    while (it.next()) |m| {
        const kind = classify(m.entry) orelse continue;
        if (!declared.contains(kind)) return error.InvalidAuxManifest;
        const sc = try std.fmt.allocPrint(a, "{s}.weight_scale", .{stem(m.entry.name)});
        const scale = members.get(sc) orelse return error.InvalidAuxScale;
        if ((try used.getOrPut(a, sc)).found_existing) return error.InvalidAuxScale;
        try addTensor(index, kind, m.*, scale);
        actual.insert(kind);
    }
    if (!actual.eql(declared)) return error.InvalidAuxManifest;
    try checkList(cfg, "int8_gs64_tensors", .int8_gs64, index);
    try checkList(cfg, "nf4_mtp_gs64_tensors", .nf4_mtp_gs64, index);
    try checkScales(a, &members, &used, actual.contains(.nf4_ple_gs64));
}
