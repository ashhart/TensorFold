//! Index, disk-coverage, and per-tensor manifest-vs-shard reconciliation helpers for `utq.v1`.

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const shard = @import("shard.zig");
const paths = @import("paths.zig");

pub const IndexInfo = struct {
    present: bool = false,
    weight_map: std.StringHashMapUnmanaged([]const u8) = .empty,
};

/// Parses and validates `model.safetensors.index.json` with containment checks and packaging-mode gates.
pub fn parseIndex(
    a: std.mem.Allocator,
    io: std.Io,
    root_real: []const u8,
    dir: []const u8,
    pkg_mode_str: []const u8,
    expect_quant_only: bool,
    strict_utq: bool,
    all_shards: *std.StringArrayHashMapUnmanaged(void),
) !IndexInfo {
    const idx_real = paths.resolveContainedRegularFile(a, io, root_real, dir, "model.safetensors.index.json") catch |err| switch (err) {
        error.PathEscape => return error.PathEscape,
        error.MissingShard => return if (strict_utq) error.InvalidIndexJson else .{},
        else => return error.InvalidIndexJson,
    };
    const idx_raw = std.Io.Dir.cwd().readFileAlloc(io, idx_real, a, .limited(64 << 20)) catch return error.InvalidIndexJson;

    const idx_p = std.json.parseFromSliceLeaky(std.json.Value, a, idx_raw, .{}) catch return error.InvalidIndexJson;
    if (idx_p != .object) return error.InvalidIndexJson;

    const wm = idx_p.object.get("weight_map") orelse return error.InvalidIndexJson;
    if (wm != .object or wm.object.count() == 0) return error.InvalidIndexJson;

    const meta = idx_p.object.get("metadata") orelse return error.InvalidIndexJson;
    if (meta != .object) return error.InvalidIndexJson;
    if (meta.object.get("packaging_mode")) |im| {
        if (im != .string or !std.mem.eql(u8, im.string, pkg_mode_str)) return error.InvalidIndexJson;
    }
    const q_only = meta.object.get("utq_quantized_shards_only") orelse return error.InvalidIndexJson;
    if (q_only != .bool or q_only.bool != expect_quant_only) return error.InvalidIndexJson;

    var wmap: std.StringHashMapUnmanaged([]const u8) = .empty;
    var wit = wm.object.iterator();
    while (wit.next()) |wkv| {
        if (wkv.key_ptr.len == 0 or wkv.value_ptr.* != .string or wkv.value_ptr.string.len == 0) {
            return error.InvalidIndexJson;
        }
        try wmap.put(a, wkv.key_ptr.*, wkv.value_ptr.string);
        try all_shards.put(a, wkv.value_ptr.string, {});
    }
    return .{ .present = true, .weight_map = wmap };
}

/// Rejects any top-level `.safetensors` file in `dir` that is not accounted for in `all_shards`.
pub fn checkNoOrphanShards(
    io: std.Io,
    dir: []const u8,
    all_shards: *const std.StringArrayHashMapUnmanaged(void),
) !void {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.MissingConfig;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        if (!all_shards.contains(e.name)) return error.ManifestShardMismatch;
    }
}

/// Enforces bidirectional `weight_map` coverage across all UTQ and passthrough shards plus unique tensor ownership.
pub fn validateIndexCoverage(
    a: std.mem.Allocator,
    index_map: *const std.StringHashMapUnmanaged([]const u8),
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
) !void {
    var iit = index_map.iterator();
    while (iit.next()) |ikv| {
        const sinfo = loaded.getPtr(ikv.value_ptr.*) orelse return error.ManifestShardMismatch;
        if (!sinfo.tensors.contains(ikv.key_ptr.*)) return error.ManifestShardMismatch;
    }

    var seen_owner: std.StringHashMapUnmanaged([]const u8) = .empty;
    var lit = loaded.iterator();
    while (lit.next()) |lkv| {
        const sname = lkv.key_ptr.*;
        for (lkv.value_ptr.tensors.keys()) |tname| {
            if (seen_owner.contains(tname)) return error.ManifestShardMismatch;
            try seen_owner.put(a, tname, sname);
            const mapped = index_map.get(tname) orelse return error.ManifestShardMismatch;
            if (!std.mem.eql(u8, mapped, sname)) return error.ManifestShardMismatch;
        }
    }
}

/// Enforces unique physical tensor ownership across loaded shards when no index is present (non-strict mode).
pub fn validateUniqueOwnership(
    a: std.mem.Allocator,
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
) !void {
    var seen_owner: std.StringHashMapUnmanaged([]const u8) = .empty;
    var lit = loaded.iterator();
    while (lit.next()) |lkv| {
        const sname = lkv.key_ptr.*;
        for (lkv.value_ptr.tensors.keys()) |tname| {
            if (seen_owner.contains(tname)) return error.ManifestShardMismatch;
            try seen_owner.put(a, tname, sname);
        }
    }
}

pub fn hasFeature(cfg: std.json.ObjectMap, name: []const u8) bool {
    const list = cfg.get("required_features") orelse return false;
    for (list.array.items) |v| if (std.mem.eql(u8, v.string, name)) return true;
    return false;
}

fn checkSet(obj: std.json.ObjectMap, key: []const u8, actual: []const u8) !void {
    const set = obj.get(key) orelse return error.ManifestShardMismatch;
    if (set != .array) return error.ManifestShardMismatch;
    var expected: u16 = 0;
    var seen: u16 = 0;
    for (actual) |value| expected |= @as(u16, 1) << @intCast(value);
    for (set.array.items) |v| {
        if (v != .integer or v.integer < 0 or v.integer > 12) return error.ManifestShardMismatch;
        const bit = @as(u16, 1) << @intCast(v.integer);
        if (seen & bit != 0) return error.ManifestShardMismatch;
        seen |= bit;
    }
    if (expected != seen) return error.ManifestShardMismatch;
}

/// Reconciles one manifest `tensors[pfx]` entry against its shard header (`shape`, `orig_shape`, kind, rate, alias).
pub fn validateTensorEntry(
    a: std.mem.Allocator,
    pfx: []const u8,
    obj: std.json.ObjectMap,
    sinfo: *const shard.ShardInfo,
    tt: shard.TrellisTensor,
) !void {
    const kind_v = obj.get("kind") orelse return error.ManifestShardMismatch;
    if (kind_v != .string) return error.ManifestShardMismatch;
    const kind = fmt.Kind.parse(kind_v.string) orelse return error.ManifestShardMismatch;
    const resolved_kind = tt.kind orelse fmt.inferKind(pfx, tt.is_moe, null);
    if (resolved_kind != kind) return error.ManifestShardMismatch;
    if (kind == .moe and !tt.is_moe) return error.ManifestShardMismatch;
    if ((kind == .dense or kind == .embedding) and tt.is_moe) return error.ManifestShardMismatch;

    const flag = obj.get("per_expert") orelse std.json.Value{ .bool = false };
    if (flag != .bool or flag.bool != (tt.per_expert != null)) return error.ManifestShardMismatch;
    if (tt.per_expert) |rates| {
        if (kind != .moe or !obj.contains("shape") or obj.contains("bpw_x2") or obj.contains("codebook_id"))
            return error.ManifestShardMismatch;
        try checkSet(obj, "bpw_x2_set", rates.bpw_x2);
        try checkSet(obj, "codebook_id_set", std.mem.sliceAsBytes(rates.codebook));
    } else {
        if (obj.contains("bpw_x2_set") or obj.contains("codebook_id_set")) return error.ManifestShardMismatch;
        const rv = obj.get("bpw_x2") orelse return error.ManifestShardMismatch;
        if (rv != .integer or rv.integer != tt.bpw_x2) return error.ManifestShardMismatch;

        const cv = obj.get("codebook_id") orelse return error.ManifestShardMismatch;
        if (cv != .integer) return error.ManifestShardMismatch;
        const cfg_cb = luts.CodebookId.fromInt(cv.integer) orelse return error.ManifestShardMismatch;
        if (!luts.validRateCodebook(tt.bpw_x2, cfg_cb)) return error.ManifestShardMismatch;
        if (tt.codebook) |scb| if (scb != cfg_cb) return error.ManifestShardMismatch;
    }
    const exp_rank: usize = if (tt.is_moe) 3 else 2;
    const n_rows = tt.n_rt * fmt.tile_rows;
    const k_cols = tt.n_cb * fmt.tile_cols;
    const padded: [3]usize = if (tt.is_moe) .{ tt.experts, n_rows, k_cols } else .{ n_rows, k_cols, 0 };

    if (obj.get("shape")) |sh_v| {
        if (sh_v != .array or sh_v.array.items.len != exp_rank) return error.ManifestShardMismatch;
        for (sh_v.array.items, 0..) |dv, di| {
            if (dv != .integer or dv.integer != @as(i64, @intCast(padded[di]))) return error.ManifestShardMismatch;
        }
    }

    if (obj.get("orig_shape")) |os_v| {
        if (os_v != .array or os_v.array.items.len != exp_rank) return error.ManifestShardMismatch;
        var dims: [3]usize = .{ 0, 0, 0 };
        for (os_v.array.items, 0..) |dv, di| {
            if (dv != .integer or dv.integer <= 0) return error.ManifestShardMismatch;
            const d: usize = std.math.cast(usize, dv.integer) orelse return error.ManifestShardMismatch;
            if (d > padded[di]) return error.ManifestShardMismatch;
            dims[di] = d;
        }
        if (tt.is_moe and dims[0] != tt.experts) return error.ManifestShardMismatch;
        if (tt.orig_rank > 0) {
            if (tt.orig_rank != exp_rank) return error.ManifestShardMismatch;
            for (0..exp_rank) |di| if (dims[di] != tt.orig_shape[di]) return error.ManifestShardMismatch;
        } else {
            for (0..exp_rank) |di| if (dims[di] != padded[di]) return error.ManifestShardMismatch;
        }
    } else if (tt.orig_rank > 0) {
        return error.ManifestShardMismatch;
    }

    const direct_signs = try std.fmt.allocPrint(a, "{s}.signs", .{pfx});
    const has_direct = sinfo.tensors.contains(direct_signs);
    if (obj.get("signs_alias")) |av| {
        if (av == .null) {
            if (!has_direct and tt.signs_alias != null) return error.ManifestShardMismatch;
        } else {
            if (av != .string or av.string.len == 0) return error.ManifestShardMismatch;
            const sa = tt.signs_alias orelse return error.ManifestShardMismatch;
            if (!std.mem.eql(u8, av.string, sa)) return error.ManifestShardMismatch;
            if (!std.mem.eql(u8, av.string, tt.signs_name)) return error.ManifestShardMismatch;
        }
    } else if (!has_direct and tt.signs_alias != null) {
        return error.ManifestShardMismatch;
    }

    if (obj.get("tied_weights")) |tw_v| {
        if (tw_v != .bool) return error.ManifestShardMismatch;
        if (tt.tied_weights) |stw| if (tw_v.bool != stw) return error.ManifestShardMismatch;
    }
}

/// Validates complete-mode passthrough presence (unless opt-in) and optional `passthrough_tensors` exactness.
pub fn validatePassthroughTensors(
    a: std.mem.Allocator,
    cfg: std.json.ObjectMap,
    is_overlay: bool,
    strict_utq: bool,
    allow_empty_passthrough: bool,
    passthrough_set: *const std.StringHashMapUnmanaged(void),
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
) !void {
    var actual: std.StringHashMapUnmanaged(void) = .empty;
    var pit = passthrough_set.keyIterator();
    while (pit.next()) |ps| {
        if (loaded.getPtr(ps.*)) |sinfo| {
            for (sinfo.tensors.keys()) |tname| try actual.put(a, tname, {});
        }
    }

    if (!is_overlay and strict_utq and !allow_empty_passthrough) {
        if (passthrough_set.count() == 0 or actual.count() == 0) return error.ManifestShardMismatch;
    }

    const pt_v = cfg.get("passthrough_tensors") orelse return;
    if (pt_v != .array) return error.InvalidManifestJson;
    if (is_overlay and pt_v.array.items.len > 0) return error.ManifestShardMismatch;

    var declared: std.StringHashMapUnmanaged(void) = .empty;
    for (pt_v.array.items) |item| {
        if (item != .string or item.string.len == 0) return error.InvalidManifestJson;
        if (declared.contains(item.string)) return error.ManifestShardMismatch;
        try declared.put(a, item.string, {});
    }

    if (declared.count() != actual.count()) return error.ManifestShardMismatch;
    var dit = declared.keyIterator();
    while (dit.next()) |tname| {
        if (!actual.contains(tname.*)) return error.ManifestShardMismatch;
    }
}

fn isContainedRegularFile(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8, name: []const u8) bool {
    _ = paths.resolveContainedRegularFile(a, io, root_real, dir, name) catch return false;
    return true;
}

fn isLicenseName(name: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(name, "MODEL_LICENSE")) return true;
    return name.len >= 7 and std.ascii.eqlIgnoreCase(name[0..7], "LICENSE");
}

/// Reads and validates the complete package model configuration.
pub fn readModelConfig(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8) !std.json.ObjectMap {
    const cfg_real = paths.resolveContainedRegularFile(a, io, root_real, dir, "config.json") catch return error.MissingConfig;
    const cfg_raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_real, a, .limited(64 << 20)) catch return error.MissingConfig;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_raw, .{}) catch return error.InvalidManifestJson;
    if (parsed != .object) return error.InvalidManifestJson;

    if (parsed.object.get("quantization_config")) |qv| {
        if (qv != .null) {
            if (qv != .object) return error.InvalidManifestJson;
            if (qv.object.get("quant_method")) |qm| {
                if (qm == .string and std.mem.eql(u8, qm.string, "utq")) {
                    if (qv.object.get("format")) |fv| {
                        if (fv != .null and (fv != .string or !std.mem.eql(u8, fv.string, fmt.schema_version))) {
                            return error.UnsupportedSchemaVersion;
                        }
                    }
                    if (qv.object.get("min_reader_version")) |mv| {
                        if (mv != .null) {
                            const ver: i64 = switch (mv) {
                                .integer => |n| n,
                                .string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch return error.UnsupportedReaderVersion,
                                else => return error.UnsupportedReaderVersion,
                            };
                            if (ver < 1 or ver > fmt.max_reader_version) return error.UnsupportedReaderVersion;
                        }
                    }
                    if (qv.object.get("packaging_mode")) |pm| {
                        if (pm != .null and (pm != .string or !std.mem.eql(u8, pm.string, "complete"))) {
                            return error.InvalidPackagingMode;
                        }
                    }
                }
            }
        }
    }

    return parsed.object;
}

/// Checks for a tokenizer and an upstream licence file in a complete package.
pub fn validateCompletePackageFiles(a: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8) !void {
    const has_tok = isContainedRegularFile(a, io, root_real, dir, "tokenizer.json") or
        isContainedRegularFile(a, io, root_real, dir, "tokenizer_config.json");
    if (!has_tok) return error.MissingTokenizer;

    var has_lic = false;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.MissingConfig;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (e.kind != .file and e.kind != .sym_link) continue;
        if (isLicenseName(e.name) and isContainedRegularFile(a, io, root_real, dir, e.name)) {
            has_lic = true;
            break;
        }
    }
    if (!has_lic) return error.MissingLicense;
}

const core_prov_keys = [_][]const u8{ "model_dir_name", "model_fingerprint", "encoder_tag" };
const layer_prov_keys = [_][]const u8{
    "scope",      "block_ldl",       "damp",             "shrink_alpha",
    "warm_steps", "seed",            "used_hessian",     "cal_docs",
    "cal_len",    "cal_file_sha256", "cal_shuffle_seed",
};

fn hasLayerId(sname: []const u8, meta: *const std.StringHashMapUnmanaged([]const u8)) bool {
    if (meta.get("layer_idx")) |v| {
        if (std.fmt.parseInt(i64, std.mem.trim(u8, v, " \t\r\n"), 10)) |_| return true else |_| {}
    }
    const base = std.fs.path.basename(sname);
    const stem = if (std.mem.endsWith(u8, base, ".safetensors")) base[0 .. base.len - ".safetensors".len] else base;
    if (std.mem.lastIndexOf(u8, stem, "-L")) |pos| {
        const tail = stem[pos + 2 ..];
        if (tail.len > 0) {
            for (tail) |c| if (c < '0' or c > '9') return false;
            return true;
        }
    }
    return false;
}

pub const equivalent_encoder_tag_groups = [_][]const []const u8{
    &.{
        "9a943af0416e",       "ee1f8ecd311a",       "180aba4c4653",       "209d0f568086",
        "de42930961bd",       "c82de46bd64d",       "545b740d5cdf",       "692bc2f7981b",
        "c71ae8e72619",       "ccde124368bc",       "4f9c0118c5cd",       "6e17efa7f874",
        "316ed74d7ed4",       "e006d5b231b6",       "e638ad2e2aa5",       "5c606fa222bd",
        "metal_552a6ed66e88", "metal_a4b3fdc5e2e1", "metal_ca398fdde7a3", "metal_bbc4873f7c48",
        "metal_7f6ecabe7b0f", "metal_da26998b2e1f", "metal_032fbd7bdc62", "metal_54866f221b0c",
        "metal_6e11d629bb00", "metal_86db15daf1e8", "metal_ff2741e34ce0", "metal_452d3f4939cc",
        "metal_f0bc949d7842", "metal_b1d8d656b03a", "metal_8e70bdced0e9", "metal_e4d86893c880",
        "metal_d53208c42628", "metal_d471c8442241",
    },
};

fn encoderTagInGroup(tag: []const u8, group: []const []const u8) bool {
    for (group) |item| if (std.mem.eql(u8, item, tag)) return true;
    return false;
}

/// Returns true iff every shard has a non-empty `encoder_tag` and all match or share one equivalent-math group.
pub fn encoderTagsEquivalent(group: []const *const shard.ShardInfo) bool {
    if (group.len == 0) return false;
    var first: []const u8 = "";
    var all_equal = true;
    for (group, 0..) |si, i| {
        const raw = si.metadata.get("encoder_tag") orelse return false;
        const tag = std.mem.trim(u8, raw, " \t\r\n");
        if (tag.len == 0) return false;
        if (i == 0) {
            first = tag;
        } else if (!std.mem.eql(u8, first, tag)) {
            all_equal = false;
        }
    }
    if (all_equal) return true;
    for (equivalent_encoder_tag_groups) |allowed| {
        var ok = true;
        for (group) |si| {
            const tag = std.mem.trim(u8, si.metadata.get("encoder_tag").?, " \t\r\n");
            if (!encoderTagInGroup(tag, allowed)) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

fn checkGroupConsistency(group: []const *const shard.ShardInfo, keys: []const []const u8) !void {
    if (group.len < 2) return;
    for (keys) |mk| {
        if (std.mem.eql(u8, mk, "encoder_tag")) {
            var count: usize = 0;
            for (group) |si| if (si.metadata.contains(mk)) {
                count += 1;
            };
            if (count == 0) continue;
            if (count != group.len or !encoderTagsEquivalent(group)) return error.ManifestShardMismatch;
            continue;
        }
        var first: ?[]const u8 = null;
        var count: usize = 0;
        for (group) |si| {
            if (si.metadata.get(mk)) |val| {
                if (first) |f| {
                    if (!std.mem.eql(u8, f, val)) return error.ManifestShardMismatch;
                } else {
                    first = val;
                }
                count += 1;
            }
        }
        if (count > 0 and count != group.len) return error.ManifestShardMismatch;
    }
}

/// Validates cross-shard core and layer-group provenance consistency across all UTQ shards.
pub fn validateCrossShardProvenance(
    a: std.mem.Allocator,
    loaded: *const std.StringHashMapUnmanaged(shard.ShardInfo),
    utq_shards: []const []const u8,
) !void {
    if (utq_shards.len < 2) return;
    var all_utq: std.ArrayList(*const shard.ShardInfo) = .empty;
    defer all_utq.deinit(a);
    var layer_utq: std.ArrayList(*const shard.ShardInfo) = .empty;
    defer layer_utq.deinit(a);
    for (utq_shards) |sname| {
        const si = loaded.getPtr(sname) orelse continue;
        try all_utq.append(a, si);
        if (hasLayerId(sname, &si.metadata)) try layer_utq.append(a, si);
    }
    try checkGroupConsistency(all_utq.items, &core_prov_keys);
    const lgroup = if (layer_utq.items.len > 0) layer_utq.items else all_utq.items;
    try checkGroupConsistency(lgroup, &layer_prov_keys);
}
