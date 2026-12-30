//! Metadata, ABI flag, and JSON-map parsers and reconciliation helpers for `utq.v1` shards.

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");

pub const MetaMaps = struct {
    signs_aliases: std.StringHashMapUnmanaged([]const u8) = .empty,
    cb_map: ?std.StringHashMapUnmanaged(luts.CodebookId) = null,
    meta_cb: ?luts.CodebookId = null,
    meta_rate: ?u8 = null,
    rate_map: ?std.StringHashMapUnmanaged(u8) = null,
    kind_map: std.StringHashMapUnmanaged(fmt.Kind) = .empty,
    orig_shapes: std.StringHashMapUnmanaged(std.json.Value) = .empty,
    tied_weights: std.StringHashMapUnmanaged(bool) = .empty,
};

pub fn strictIntFromValue(v: std.json.Value) !i64 {
    return switch (v) {
        .integer => |n| n,
        .string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch return error.InvalidMetadata,
        else => return error.InvalidMetadata,
    };
}

pub fn parseHexOrDecU32(s: []const u8) !u32 {
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.startsWith(u8, t, "0x") or std.mem.startsWith(u8, t, "0X")) {
        return std.fmt.parseInt(u32, t[2..], 16) catch return error.InvalidMulConst;
    }
    return std.fmt.parseInt(u32, t, 10) catch return error.InvalidMulConst;
}

pub fn metaStr(meta: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = meta.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

/// All `utq.v1` schema/ABI/map keys (`utq_role` is checked separately in `shard.zig`).
pub const utq_meta_keys = [_][]const u8{
    "schema_version",   "format_version",    "mul_const",          "bit_order",
    "rot_out",          "tail_bite",         "signs_dtype",        "tile_shape",
    "hadamard_block",   "scale_factor",      "codebook_id",        "codebook_map_json",
    "bpw_x2",           "bpw_x2_map_json",   "signs_alias_json",   "kind_map_json",
    "orig_shapes_json", "tied_weights_json", "min_reader_version", "required_features_json",
};

/// True when any `utq.v1` schema, ABI flag, or tensor-map key is present in shard `__metadata__`.
pub fn hasUtqMetadata(meta: std.json.ObjectMap) bool {
    for (utq_meta_keys) |key| if (meta.get(key) != null) return true;
    return false;
}

/// Validates frozen `utq.v1` ABI flags whenever present in shard `__metadata__`.
pub fn checkAbiFlags(meta: std.json.ObjectMap) !void {
    if (meta.get("rot_out")) |v| {
        if (v != .string) return error.InvalidAbiFlag;
        const s = std.mem.trim(u8, v.string, " \t\r\n");
        if (!std.ascii.eqlIgnoreCase(s, "false") and !std.mem.eql(u8, s, "0")) return error.InvalidAbiFlag;
    }
    if (meta.get("tail_bite")) |v| {
        if (v != .string) return error.InvalidAbiFlag;
        const s = std.mem.trim(u8, v.string, " \t\r\n");
        if (!std.ascii.eqlIgnoreCase(s, "true") and !std.mem.eql(u8, s, "1")) return error.InvalidAbiFlag;
    }
    if (meta.get("signs_dtype")) |v| {
        if (v != .string) return error.InvalidAbiFlag;
        if (!std.mem.eql(u8, std.mem.trim(u8, v.string, " \t\r\n"), fmt.signs_dtype)) return error.InvalidAbiFlag;
    }
    if (meta.get("tile_shape")) |v| {
        if (v != .string) return error.InvalidAbiFlag;
        if (!std.mem.eql(u8, std.mem.trim(u8, v.string, " \t\r\n"), fmt.tile_shape)) return error.InvalidAbiFlag;
    }
    if (meta.get("hadamard_block")) |v| {
        const n = strictIntFromValue(v) catch return error.InvalidAbiFlag;
        if (n != fmt.hadamard_block) return error.InvalidAbiFlag;
    }
    if (meta.get("scale_factor")) |v| {
        if (v != .string) return error.InvalidAbiFlag;
        const f = std.fmt.parseFloat(f64, std.mem.trim(u8, v.string, " \t\r\n")) catch return error.InvalidAbiFlag;
        if (!std.math.isFinite(f) or f != fmt.scale_factor) return error.InvalidAbiFlag;
    }
}

const AuxKind = @import("auxiliary.zig").Kind;

/// Checks shard feature identifiers against the supported core features and allowed auxiliary set.
pub fn parseRequiredFeatures(arena: std.mem.Allocator, raw: []const u8, allowed: std.EnumSet(AuxKind)) !bool {
    var per_expert = false;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw, .{}) catch return error.UnsupportedRequiredFeature;
    if (parsed != .array) return error.UnsupportedRequiredFeature;
    for (parsed.array.items) |item| {
        if (item != .string) return error.UnsupportedRequiredFeature;
        if (std.mem.eql(u8, item.string, "per_expert_bpw")) per_expert = true;
        if (fmt.isKnownFeature(item.string)) continue;
        const kind = std.meta.stringToEnum(AuxKind, item.string) orelse return error.UnsupportedRequiredFeature;
        if (!allowed.contains(kind)) return error.UnsupportedRequiredFeature;
    }
    return per_expert;
}

/// Parses shard JSON metadata maps with strict integer typing inside `codebook_map_json` and `bpw_x2_map_json`.
pub fn parseMetaMaps(a: std.mem.Allocator, meta: std.json.ObjectMap) !MetaMaps {
    var out: MetaMaps = .{};

    if (meta.get("signs_alias_json")) |av| {
        if (av != .string) return error.InvalidMetadata;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, av.string, .{}) catch return error.InvalidMetadata;
        if (obj != .object) return error.InvalidMetadata;
        var ait = obj.object.iterator();
        while (ait.next()) |akv| {
            if (akv.key_ptr.len == 0 or akv.value_ptr.* != .string or akv.value_ptr.string.len == 0) {
                return error.InvalidMetadata;
            }
            try out.signs_aliases.put(a, akv.key_ptr.*, akv.value_ptr.string);
        }
    }

    if (meta.get("codebook_map_json")) |cv| {
        if (cv != .string) return error.InvalidCodebookMap;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, cv.string, .{}) catch return error.InvalidCodebookMap;
        if (obj != .object) return error.InvalidCodebookMap;
        var map: std.StringHashMapUnmanaged(luts.CodebookId) = .empty;
        var cit = obj.object.iterator();
        while (cit.next()) |ckv| {
            if (ckv.value_ptr.* != .integer) return error.InvalidCodebookMap;
            const cb = luts.CodebookId.fromInt(ckv.value_ptr.integer) orelse return error.InvalidCodebookMap;
            try map.put(a, ckv.key_ptr.*, cb);
        }
        out.cb_map = map;
    }

    if (meta.get("codebook_id")) |cv| {
        const iv = strictIntFromValue(cv) catch return error.InvalidCodebookMap;
        out.meta_cb = luts.CodebookId.fromInt(iv) orelse return error.InvalidCodebookMap;
    }
    if (out.cb_map) |*cm| {
        if (out.meta_cb) |mcb| {
            var cit = cm.iterator();
            while (cit.next()) |ckv| if (ckv.value_ptr.* != mcb) return error.ConflictingCodebook;
        }
    }

    if (meta.get("bpw_x2")) |rv| {
        const iv = strictIntFromValue(rv) catch return error.InvalidRateMetadata;
        if (iv < 3 or iv > 12) return error.InvalidRateMetadata;
        out.meta_rate = @intCast(iv);
    }

    if (meta.get("bpw_x2_map_json")) |rv| {
        if (rv != .string) return error.InvalidRateMetadata;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, rv.string, .{}) catch return error.InvalidRateMetadata;
        if (obj != .object) return error.InvalidRateMetadata;
        var map: std.StringHashMapUnmanaged(u8) = .empty;
        var rit = obj.object.iterator();
        while (rit.next()) |rkv| {
            if (rkv.value_ptr.* != .integer) return error.InvalidRateMetadata;
            const iv = rkv.value_ptr.integer;
            if (iv < 3 or iv > 12) return error.InvalidRateMetadata;
            const r8: u8 = @intCast(iv);
            if (out.meta_rate) |mr| if (mr != r8) return error.ConflictingRate;
            try map.put(a, rkv.key_ptr.*, r8);
        }
        out.rate_map = map;
    }

    if (meta.get("kind_map_json")) |kv| {
        if (kv != .string) return error.InvalidKindMap;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, kv.string, .{}) catch return error.InvalidKindMap;
        if (obj != .object) return error.InvalidKindMap;
        var kit = obj.object.iterator();
        while (kit.next()) |kkv| {
            if (kkv.value_ptr.* != .string) return error.InvalidKindMap;
            const kind = fmt.Kind.parse(kkv.value_ptr.string) orelse return error.InvalidKindMap;
            try out.kind_map.put(a, kkv.key_ptr.*, kind);
        }
    }

    if (meta.get("orig_shapes_json")) |ov| {
        if (ov != .string) return error.InvalidOrigShape;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, ov.string, .{}) catch return error.InvalidOrigShape;
        if (obj != .object) return error.InvalidOrigShape;
        var oit = obj.object.iterator();
        while (oit.next()) |okv| try out.orig_shapes.put(a, okv.key_ptr.*, okv.value_ptr.*);
    }

    if (meta.get("tied_weights_json")) |tv| {
        if (tv != .string) return error.InvalidMetadata;
        const obj = std.json.parseFromSliceLeaky(std.json.Value, a, tv.string, .{}) catch return error.InvalidMetadata;
        if (obj != .object) return error.InvalidMetadata;
        var twit = obj.object.iterator();
        while (twit.next()) |tkv| {
            if (tkv.value_ptr.* != .bool) return error.InvalidMetadata;
            try out.tied_weights.put(a, tkv.key_ptr.*, tkv.value_ptr.bool);
        }
    }

    return out;
}

/// Reconciles every key in shard metadata maps against actual trellis tensors and canonical `.signs` targets.
pub fn reconcileMetaMaps(maps: *const MetaMaps, trellis_tensors: anytype, tensors: anytype) !void {
    var ait = maps.signs_aliases.iterator();
    while (ait.next()) |akv| {
        if (!trellis_tensors.contains(akv.key_ptr.*)) return error.InvalidMetadata;
        if (!std.mem.endsWith(u8, akv.value_ptr.*, ".signs")) return error.InvalidSignsTensor;
        if (!tensors.contains(akv.value_ptr.*)) return error.MissingCompanionTensor;
    }
    if (maps.cb_map) |*cm| {
        var cit = cm.keyIterator();
        while (cit.next()) |k| if (!trellis_tensors.contains(k.*)) return error.InvalidCodebookMap;
    }
    if (maps.rate_map) |*rm| {
        var rit = rm.keyIterator();
        while (rit.next()) |k| if (!trellis_tensors.contains(k.*)) return error.InvalidRateMetadata;
    }
    var kit = maps.kind_map.keyIterator();
    while (kit.next()) |k| if (!trellis_tensors.contains(k.*)) return error.InvalidKindMap;
    var oit = maps.orig_shapes.keyIterator();
    while (oit.next()) |k| if (!trellis_tensors.contains(k.*)) return error.InvalidOrigShape;
    var twit = maps.tied_weights.keyIterator();
    while (twit.next()) |k| if (!trellis_tensors.contains(k.*)) return error.InvalidMetadata;
}
