//! Strict `utq.v1` checkpoint directory & `utq_config.json` manifest verifier (fail-closed path/version/ABI gates).

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const shard = @import("shard.zig");
const paths = @import("paths.zig");
const compat = @import("compat.zig");
const aux = @import("auxiliary.zig");
const aux_checks = @import("aux_checks.zig");
const checks = @import("manifest_checks.zig");
const fchecks = @import("feature_checks.zig");

pub const Error = error{
    MissingConfig,
    MissingTokenizer,
    MissingLicense,
    InvalidManifestJson,
    UnsupportedSchemaVersion,
    UnsupportedReaderVersion,
    UnsupportedRequiredFeature,
    InvalidAbiFlag,
    InvalidPackagingMode,
    MissingProvenance,
    MissingOverlayProvenance,
    EmptyTensorMap,
    UnsafeShardPath,
    PathEscape,
    MissingShard,
    ManifestShardMismatch,
    ShardHashMismatch,
    InvalidIndexJson,
    InvalidCompatFingerprint,
    InvalidAuxScale,
    InvalidAuxShape,
    InvalidAuxManifest,
};

pub const PackagingMode = enum {
    complete,
    overlay,

    pub fn parse(s: []const u8) ?PackagingMode {
        if (std.mem.eql(u8, s, "complete")) return .complete;
        if (std.mem.eql(u8, s, "overlay")) return .overlay;
        return null;
    }
};

pub const DirOptions = struct {
    strict_utq: bool = true,
    strict_align: bool = false,
    verify_hashes: bool = false,
    allow_empty_passthrough: bool = false,
};

pub const DirSummary = struct {
    packaging_mode: PackagingMode,
    shard_count: usize,
    utq_tensor_count: usize,
    unaligned_shard_count: usize,
    min_bpw_x2: u8,
    max_bpw_x2: u8,
};

fn isPySpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0d, 0x1c...0x20, 0x85, 0xa0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000 => true,
        else => false,
    };
}

fn isBlankString(s: []const u8) bool {
    const view = std.unicode.Utf8View.init(s) catch return true;
    var it = view.iterator();
    while (it.nextCodepoint()) |cp| {
        if (!isPySpace(cp)) return false;
    }
    return true;
}

fn isHex64(s: []const u8, any_case: bool) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        const ok = (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (any_case and c >= 'A' and c <= 'F');
        if (!ok) return false;
    }
    return true;
}

fn strictInt(v: std.json.Value) !i64 {
    return switch (v) {
        .integer => |n| n,
        .string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch return error.InvalidManifestJson,
        else => return error.InvalidManifestJson,
    };
}

fn parseHexOrDecU32(v: std.json.Value) !u32 {
    return switch (v) {
        .integer => |n| std.math.cast(u32, n) orelse return error.InvalidAbiFlag,
        .string => |s| blk: {
            const t = std.mem.trim(u8, s, " \t\r\n");
            if (std.mem.startsWith(u8, t, "0x") or std.mem.startsWith(u8, t, "0X")) {
                break :blk std.fmt.parseInt(u32, t[2..], 16) catch return error.InvalidAbiFlag;
            }
            break :blk std.fmt.parseInt(u32, t, 10) catch return error.InvalidAbiFlag;
        },
        else => return error.InvalidAbiFlag,
    };
}

/// Validates that `rel` is a safe relative POSIX path with no traversal, backslashes, or NUL bytes.
pub fn validateSafeRelPath(rel: []const u8) !void {
    return paths.validateSafeRelPath(rel);
}

fn resolveWithinDir(gpa: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8, rel: []const u8) ![:0]u8 {
    return paths.resolveContainedRegularFile(gpa, io, root_real, dir, rel);
}

fn sha256FileHex(io: std.Io, file: std.Io.File) ![64]u8 {
    const total = try file.length(io);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [65536]u8 = undefined;
    var off: u64 = 0;
    while (off < total) {
        const want: usize = @intCast(@min(@as(u64, buf.len), total - off));
        const n = try file.readPositionalAll(io, buf[0..want], off);
        if (n == 0) return error.MissingShard;
        hasher.update(buf[0..n]);
        off += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn parseCodebookKey(key: []const u8) ?luts.CodebookId {
    if (std.mem.eql(u8, key, "0") or std.mem.eql(u8, key, "gauss128_i8")) return .gauss128_i8;
    if (std.mem.eql(u8, key, "1") or std.mem.eql(u8, key, "gauss512_i8")) return .gauss512_i8;
    if (std.mem.eql(u8, key, "2") or std.mem.eql(u8, key, "gauss1024_i8")) return .gauss1024_i8;
    return null;
}

/// Validates `schema_version`, `format`, `format_version`, and `min_reader_version` from `utq_config.json`.
pub fn parseVersionFields(cfg: std.json.ObjectMap, check_reader_max: bool) !u32 {
    if (cfg.get("schema_version") == null and cfg.get("format") == null) return error.UnsupportedSchemaVersion;
    if (cfg.get("schema_version")) |sv| {
        if (sv != .string or !std.mem.eql(u8, sv.string, fmt.schema_version)) return error.UnsupportedSchemaVersion;
    }
    if (cfg.get("format")) |fv| {
        if (fv != .string or !std.mem.eql(u8, fv.string, fmt.schema_version)) return error.UnsupportedSchemaVersion;
    }
    if (cfg.get("format_version")) |fv| {
        if ((strictInt(fv) catch return error.UnsupportedSchemaVersion) != 1) return error.UnsupportedSchemaVersion;
    }
    const mv_v = cfg.get("min_reader_version") orelse return error.UnsupportedReaderVersion;
    const min_ver_i = strictInt(mv_v) catch return error.UnsupportedReaderVersion;
    const min_ver = std.math.cast(u32, min_ver_i) orelse return error.UnsupportedReaderVersion;
    if (min_ver < 1 or (check_reader_max and min_ver > fmt.max_reader_version)) return error.UnsupportedReaderVersion;
    return min_ver;
}

/// Validates UTQ v1 ABI flags and packaging mode fields from `utq_config.json`.
pub fn validateAbiAndPackaging(cfg: std.json.ObjectMap) !PackagingMode {
    const mc_v = cfg.get("mul_const") orelse return error.InvalidAbiFlag;
    if ((try parseHexOrDecU32(mc_v)) != fmt.mul_const) return error.InvalidAbiFlag;

    const bo_v = cfg.get("bit_order") orelse return error.InvalidAbiFlag;
    if (bo_v != .string or !std.mem.eql(u8, bo_v.string, fmt.bit_order)) return error.InvalidAbiFlag;

    const ts_v = cfg.get("tile_shape") orelse return error.InvalidAbiFlag;
    if (ts_v != .string or !std.mem.eql(u8, ts_v.string, fmt.tile_shape)) return error.InvalidAbiFlag;

    const hb_v = cfg.get("hadamard_block") orelse return error.InvalidAbiFlag;
    if (hb_v != .integer or hb_v.integer != fmt.hadamard_block) return error.InvalidAbiFlag;

    const ro_v = cfg.get("rot_out") orelse return error.InvalidAbiFlag;
    if (ro_v != .bool or ro_v.bool != false) return error.InvalidAbiFlag;

    const tb_v = cfg.get("tail_bite") orelse return error.InvalidAbiFlag;
    if (tb_v != .bool or tb_v.bool != true) return error.InvalidAbiFlag;

    const signs_v = cfg.get("signs_dtype") orelse return error.InvalidAbiFlag;
    if (signs_v != .string or !std.mem.eql(u8, signs_v.string, fmt.signs_dtype)) return error.InvalidAbiFlag;

    if (cfg.get("scale_factor")) |scale_v| {
        const f: f64 = switch (scale_v) {
            .float => |x| x,
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidAbiFlag,
        };
        if (!std.math.isFinite(f) or f != fmt.scale_factor) return error.InvalidAbiFlag;
    }

    const pm_v = cfg.get("packaging_mode") orelse return error.InvalidPackagingMode;
    if (pm_v != .string) return error.InvalidPackagingMode;
    const pkg_mode = PackagingMode.parse(pm_v.string) orelse return error.InvalidPackagingMode;
    if (cfg.get("is_complete")) |ic_v| {
        if (ic_v != .bool or ic_v.bool != (pkg_mode == .complete)) return error.InvalidPackagingMode;
    }
    return pkg_mode;
}

/// Validates required overlay/strict base provenance fields from `utq_config.json`.
pub fn validateProvenance(cfg: std.json.ObjectMap, pkg_mode: PackagingMode, strict_utq: bool) !void {
    if (pkg_mode == .overlay or strict_utq) {
        const prov_err = if (pkg_mode == .overlay) error.MissingOverlayProvenance else error.MissingProvenance;
        const brev = cfg.get("base_revision") orelse return prov_err;
        const bsha = cfg.get("base_manifest_sha256") orelse return prov_err;
        if (brev != .string or isBlankString(brev.string)) return prov_err;
        if (bsha != .string or !isHex64(bsha.string, false)) return prov_err;
    }
}

/// Validates optional `luts_sha256` and `codebook_lut_sha256` pins against compiled canonical LUTs.
pub fn validateLutPins(cfg: std.json.ObjectMap) !void {
    if (cfg.get("luts_sha256")) |lv| {
        if (lv != .string or !std.mem.eql(u8, lv.string, luts.blob_sha256)) return error.InvalidAbiFlag;
    }
    if (cfg.get("codebook_lut_sha256")) |cbv| {
        if (cbv != .object or cbv.object.count() == 0) return error.InvalidAbiFlag;
        var cbit = cbv.object.iterator();
        while (cbit.next()) |ckv| {
            const cb = parseCodebookKey(ckv.key_ptr.*) orelse return error.InvalidAbiFlag;
            if (ckv.value_ptr.* != .string or !std.mem.eql(u8, ckv.value_ptr.string, cb.expectedSha256())) {
                return error.InvalidAbiFlag;
            }
        }
    }
}

/// Validates declared shard paths, `tensors`, and `shard_sha256` syntax without touching disk.
pub fn validateDeclaredShardRefs(cfg: std.json.ObjectMap) !struct { tensors: usize, shards: usize } {
    const tensors_v = cfg.get("tensors") orelse return error.EmptyTensorMap;
    if (tensors_v != .object or tensors_v.object.count() == 0) return error.EmptyTensorMap;
    if (cfg.get("passthrough_shards")) |ps_v| {
        if (ps_v != .array) return error.InvalidManifestJson;
        for (ps_v.array.items) |item| {
            if (item != .string) return error.UnsafeShardPath;
            try paths.validateSafeRelPath(item.string);
        }
    }
    var tit = tensors_v.object.iterator();
    while (tit.next()) |tkv| {
        if (tkv.value_ptr.* != .object) return error.InvalidManifestJson;
        if (tkv.value_ptr.object.get("shard")) |sv| {
            if (sv != .string) return error.UnsafeShardPath;
            try paths.validateSafeRelPath(sv.string);
        }
    }
    if (cfg.get("layers")) |lv| {
        if (lv == .object) {
            var lit = lv.object.iterator();
            while (lit.next()) |lkv| {
                if (lkv.value_ptr.* == .object) {
                    if (lkv.value_ptr.object.get("shard")) |sv| {
                        if (sv != .string) return error.UnsafeShardPath;
                        try paths.validateSafeRelPath(sv.string);
                    }
                }
            }
        }
    }
    var shard_count: usize = 0;
    if (cfg.get("shard_sha256")) |smv| {
        if (smv != .object) return error.InvalidManifestJson;
        var sit = smv.object.iterator();
        while (sit.next()) |skv| {
            try paths.validateSafeRelPath(skv.key_ptr.*);
            if (skv.value_ptr.* != .string or !isHex64(skv.value_ptr.string, false)) return error.InvalidManifestJson;
        }
        shard_count = smv.object.count();
    }
    return .{ .tensors = tensors_v.object.count(), .shards = shard_count };
}

/// Verified checkpoint summary plus the exact immutable list of verified UTQ shard relative paths.
pub const VerifiedPlan = struct {
    summary: DirSummary,
    utq_shards: [][]u8,
    auxiliary: aux.Index,

    pub fn deinit(self: *VerifiedPlan, gpa: std.mem.Allocator) void {
        for (self.utq_shards) |s| gpa.free(s);
        gpa.free(self.utq_shards);
        self.auxiliary.deinit();
        self.* = undefined;
    }
};

/// Validates a `utq.v1` checkpoint directory and returns its summary without retaining the shard list.
pub fn verifyDir(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, opts: DirOptions) !DirSummary {
    var plan = try verifyDirPlan(gpa, io, dir, opts);
    defer plan.deinit(gpa);
    return plan.summary;
}

/// Validates a `utq.v1` checkpoint directory in a single pass and returns the verified UTQ shard list.
pub fn verifyDirPlan(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, opts: DirOptions) !VerifiedPlan {
    const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, dir, gpa) catch return error.MissingConfig;
    defer gpa.free(root_real);

    const cfg_real = resolveWithinDir(gpa, io, root_real, dir, "utq_config.json") catch |err| switch (err) {
        error.MissingShard => return error.MissingConfig,
        else => return err,
    };
    defer gpa.free(cfg_real);
    const cfg_file = std.Io.Dir.cwd().openFile(io, cfg_real, .{}) catch return error.MissingConfig;
    defer cfg_file.close(io);
    const cfg_st = cfg_file.stat(io) catch return error.MissingConfig;
    if (cfg_st.kind != .file) return error.MissingConfig;
    const cfg_raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_real, gpa, .limited(64 << 20)) catch return error.MissingConfig;
    defer gpa.free(cfg_raw);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_raw, .{}) catch return error.InvalidManifestJson;
    if (parsed != .object) return error.InvalidManifestJson;
    const cfg = parsed.object;

    _ = try parseVersionFields(cfg, true);

    const declared = try aux_checks.features(cfg);
    const allow_flat = checks.hasFeature(cfg, "per_expert_bpw");

    const pkg_mode = try validateAbiAndPackaging(cfg);
    if (pkg_mode == .overlay and declared.count() != 0) return error.InvalidPackagingMode;
    try validateProvenance(cfg, pkg_mode, opts.strict_utq);

    const tensors_v = cfg.get("tensors") orelse return error.EmptyTensorMap;
    if (tensors_v != .object or tensors_v.object.count() == 0) return error.EmptyTensorMap;

    var passthrough_set: std.StringHashMapUnmanaged(void) = .empty;
    var referenced_utq: std.StringArrayHashMapUnmanaged(void) = .empty;
    var all_shards: std.StringArrayHashMapUnmanaged(void) = .empty;
    var sha_map: std.StringHashMapUnmanaged([]const u8) = .empty;
    const has_pt_key = cfg.contains("passthrough_shards");

    if (cfg.get("passthrough_shards")) |ps_v| {
        if (ps_v != .array) return error.InvalidManifestJson;
        for (ps_v.array.items) |item| {
            if (item != .string) return error.UnsafeShardPath;
            try passthrough_set.put(a, item.string, {});
            try all_shards.put(a, item.string, {});
        }
    }

    var tit = tensors_v.object.iterator();
    while (tit.next()) |tkv| {
        if (tkv.value_ptr.* != .object) return error.InvalidManifestJson;
        if (tkv.value_ptr.object.get("shard")) |sv| {
            if (sv != .string) return error.UnsafeShardPath;
            try referenced_utq.put(a, sv.string, {});
            try all_shards.put(a, sv.string, {});
        }
    }

    if (cfg.get("layers")) |lv| {
        if (lv == .object) {
            var lit = lv.object.iterator();
            while (lit.next()) |lkv| {
                if (lkv.value_ptr.* == .object) {
                    if (lkv.value_ptr.object.get("shard")) |sv| {
                        if (sv != .string) return error.UnsafeShardPath;
                        try referenced_utq.put(a, sv.string, {});
                        try all_shards.put(a, sv.string, {});
                    }
                }
            }
        }
    }

    if (cfg.get("shard_sha256")) |smv| {
        if (smv != .object) return error.InvalidManifestJson;
        var sit = smv.object.iterator();
        while (sit.next()) |skv| {
            if (skv.value_ptr.* != .string or !isHex64(skv.value_ptr.string, false)) return error.InvalidManifestJson;
            try sha_map.put(a, skv.key_ptr.*, skv.value_ptr.string);
            try all_shards.put(a, skv.key_ptr.*, {});
        }
    }

    try validateLutPins(cfg);

    const idx = try checks.parseIndex(a, io, root_real, dir, @tagName(pkg_mode), pkg_mode == .overlay, opts.strict_utq, &all_shards);

    // Reject unsupported declarations before reading any shard payload.
    const model = if (pkg_mode == .complete)
        checks.readModelConfig(a, io, root_real, dir) catch |err| switch (err) {
            error.MissingConfig => if (declared.count() == 0) null else return err,
            else => return err,
        }
    else
        null;
    try aux_checks.checkConfig(cfg, model, declared);

    var loaded: std.StringHashMapUnmanaged(shard.ShardInfo) = .empty;
    defer {
        var lit = loaded.valueIterator();
        while (lit.next()) |si| si.deinit();
        loaded.deinit(gpa);
    }

    var unaligned_count: usize = 0;
    var total_shard_trellis: usize = 0;
    var has_rate_high = false;
    for (all_shards.keys()) |sname| {
        const in_pt = passthrough_set.contains(sname);
        const in_utq = referenced_utq.contains(sname);
        if (in_pt and in_utq) return error.ManifestShardMismatch;

        const full = try resolveWithinDir(gpa, io, root_real, dir, sname);
        defer gpa.free(full);
        const file = std.Io.Dir.cwd().openFile(io, full, .{}) catch return error.MissingShard;
        defer file.close(io);

        if (opts.strict_utq and pkg_mode == .complete) {
            if (!sha_map.contains(sname)) return error.ShardHashMismatch;
        }
        if (opts.verify_hashes) {
            const exp_sha = sha_map.get(sname) orelse return error.ShardHashMismatch;
            const got_sha = sha256FileHex(io, file) catch return error.MissingShard;
            if (!std.mem.eql(u8, &got_sha, exp_sha)) return error.ShardHashMismatch;
        }

        const is_pt = in_pt or !in_utq;
        if (is_pt and pkg_mode == .overlay) return error.ManifestShardMismatch;
        if (is_pt and has_pt_key and !in_pt) return error.ManifestShardMismatch;
        if (is_pt) try passthrough_set.put(a, sname, {});
        var info = try shard.validateFileHandle(gpa, io, file, .{
            .strict_utq = opts.strict_utq and !is_pt,
            .aux_features = declared,
            .strict_align = opts.strict_align,
        });
        errdefer info.deinit();
        if (is_pt and (!info.is_passthrough or info.trellis_tensors.count() > 0)) return error.ManifestShardMismatch;
        if (!is_pt and (info.is_passthrough or info.trellis_tensors.count() == 0)) return error.ManifestShardMismatch;
        total_shard_trellis += info.trellis_tensors.count();
        if (info.has_rate_high) has_rate_high = true;
        if (!info.aligned_16kb) unaligned_count += 1;
        try loaded.put(gpa, sname, info);
    }
    if (opts.strict_utq) try checks.checkNoOrphanShards(io, dir, &all_shards);
    if (total_shard_trellis != tensors_v.object.count()) return error.ManifestShardMismatch;
    try fchecks.checkManifestRateHigh(cfg, model, has_rate_high);
    try checks.validateCrossShardProvenance(a, &loaded, referenced_utq.keys());

    if (cfg.get("compat_fingerprint")) |cfv| {
        if (cfv != .string or !isHex64(cfv.string, true)) return error.InvalidCompatFingerprint;
        const canon = try compat.computeModelCompatFingerprint(a, &loaded, referenced_utq.keys()) orelse return error.InvalidCompatFingerprint;
        if (!std.ascii.eqlIgnoreCase(cfv.string, &canon)) return error.InvalidCompatFingerprint;
    }

    if (idx.present) {
        try checks.validateIndexCoverage(a, &idx.weight_map, &loaded);
    } else {
        try checks.validateUniqueOwnership(a, &loaded);
    }
    if (pkg_mode == .complete and opts.strict_utq) {
        if (model == null) return error.MissingConfig;
        try checks.validateCompletePackageFiles(a, io, root_real, dir);
    }
    try checks.validatePassthroughTensors(
        a,
        cfg,
        pkg_mode == .overlay,
        opts.strict_utq,
        opts.allow_empty_passthrough,
        &passthrough_set,
        &loaded,
    );

    var auxiliary: aux.Index = .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    errdefer auxiliary.deinit();
    try aux_checks.validate(a, cfg, declared, model, &loaded, &auxiliary);

    var min_rate: u8 = 255;
    var max_rate: u8 = 0;
    var vit = tensors_v.object.iterator();
    while (vit.next()) |tkv| {
        const pfx = tkv.key_ptr.*;
        const obj = tkv.value_ptr.object;
        const shard_v = obj.get("shard") orelse return error.ManifestShardMismatch;
        if (shard_v != .string) return error.ManifestShardMismatch;
        const sinfo = loaded.getPtr(shard_v.string) orelse return error.ManifestShardMismatch;
        const tt = sinfo.trellis_tensors.get(pfx) orelse return error.ManifestShardMismatch;

        try checks.validateTensorEntry(a, pfx, obj, sinfo, tt);
        if (tt.per_expert != null and !allow_flat) return error.UnsupportedRequiredFeature;
        const rates: []const u8 = if (tt.per_expert) |r| r.bpw_x2 else &.{tt.bpw_x2};
        for (rates) |rate| {
            min_rate = @min(min_rate, rate);
            max_rate = @max(max_rate, rate);
        }
    }

    const utq_shards = try gpa.alloc([]u8, referenced_utq.count());
    var done: usize = 0;
    errdefer {
        for (utq_shards[0..done]) |s| gpa.free(s);
        gpa.free(utq_shards);
    }
    for (referenced_utq.keys()) |k| {
        utq_shards[done] = try gpa.dupe(u8, k);
        done += 1;
    }

    return .{
        .summary = .{
            .packaging_mode = pkg_mode,
            .shard_count = all_shards.count(),
            .utq_tensor_count = tensors_v.object.count(),
            .unaligned_shard_count = unaligned_count,
            .min_bpw_x2 = if (min_rate == 255) 0 else min_rate,
            .max_bpw_x2 = max_rate,
        },
        .utq_shards = utq_shards,
        .auxiliary = auxiliary,
    };
}

test "utq manifest: validateSafeRelPath rejects traversal, absolute and backslash paths" {
    try validateSafeRelPath("model-utq-L000.safetensors");
    try validateSafeRelPath("shards/layer_00.safetensors");
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath(""));
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath("/etc/passwd"));
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath("../escape.safetensors"));
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath("a/../b.safetensors"));
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath("a\\b.safetensors"));
    try std.testing.expectError(error.UnsafeShardPath, validateSafeRelPath("a\x00b.safetensors"));
}

test "utq manifest: rejects symlink escape outside checkpoint dir and passthrough bypass" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "outside.safetensors", .data = "0123456789abcdef" });
    try tmp.dir.createDirPath(io, "model");
    tmp.dir.symLink(io, "../outside.safetensors", "model/escape.safetensors", .{}) catch return error.SkipZigTest;

    const prov =
        "\"base_revision\":\"sha256:0123456789abcdef\"," ++
        "\"base_manifest_sha256\":\"0000000000000000000000000000000000000000000000000000000000000000\",";
    const symlink_cfg =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
        "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"packaging_mode\":\"complete\"," ++ prov ++
        "\"shard_sha256\":{\"escape.safetensors\":\"0000000000000000000000000000000000000000000000000000000000000000\"}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"escape.safetensors\"}}}";
    const symlink_idx =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false}," ++
        "\"weight_map\":{\"proj.trellis\":\"escape.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model/utq_config.json", .data = symlink_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = symlink_idx });

    const model_dir = try tmp.dir.realPathFileAlloc(io, "model", gpa);
    defer gpa.free(model_dir);
    try std.testing.expectError(error.PathEscape, verifyDir(gpa, io, model_dir, .{}));

    const bypass_cfg =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
        "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"packaging_mode\":\"complete\"," ++ prov ++ "\"passthrough_shards\":[\"s0.safetensors\"]," ++
        "\"shard_sha256\":{\"s0.safetensors\":\"0000000000000000000000000000000000000000000000000000000000000000\"}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}";
    const bypass_idx =
        "{\"metadata\":{\"packaging_mode\":\"complete\",\"utq_quantized_shards_only\":false}," ++
        "\"weight_map\":{\"proj.trellis\":\"s0.safetensors\"}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model/utq_config.json", .data = bypass_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = bypass_idx });
    try std.testing.expectError(error.ManifestShardMismatch, verifyDir(gpa, io, model_dir, .{}));

    const bad_idx_cfg =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"mul_const\":\"0x6B859E4D\"," ++
        "\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\",\"hadamard_block\":128," ++
        "\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"packaging_mode\":\"complete\"," ++ prov ++
        "\"shard_sha256\":{\"s0.safetensors\":\"0000000000000000000000000000000000000000000000000000000000000000\"}," ++
        "\"tensors\":{\"proj\":{\"kind\":\"dense\",\"bpw_x2\":5,\"codebook_id\":0,\"shard\":\"s0.safetensors\"}}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "model/utq_config.json", .data = bad_idx_cfg });
    try tmp.dir.writeFile(io, .{ .sub_path = "model/model.safetensors.index.json", .data = "{not valid json" });
    try std.testing.expectError(error.InvalidIndexJson, verifyDir(gpa, io, model_dir, .{}));
}
