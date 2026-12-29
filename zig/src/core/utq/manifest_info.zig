//! Bounded manifest-only `utq.v1` metadata reader sharing header validation with `manifest.zig`.

const std = @import("std");
const fmt = @import("format.zig");
const aux = @import("auxiliary.zig");
const paths = @import("paths.zig");
const manifest = @import("manifest.zig");

pub const max_manifest_bytes: usize = 64 << 20;

/// Manifest-only summary decoded strictly from `utq_config.json` without reading weight files.
pub const ManifestInfo = struct {
    arena: std.heap.ArenaAllocator,
    schema_version: []const u8,
    packaging_mode: manifest.PackagingMode,
    min_reader_version: u32,
    required_features: []const []const u8,
    unsupported_features: []const []const u8,
    ple_embedding_dtype: ?[]const u8,
    encoder_tag: ?[]const u8 = null,
    repackaged_from: ?[]const u8 = null,
    has_plan: bool = false,
    pv_tuned: bool = false,
    declared_tensors: usize,
    declared_shards: usize,
    reader_version_supported: bool,
    cpu_supported: bool,

    pub fn deinit(self: *ManifestInfo) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn isCpuSupportedFeature(feat: []const u8) bool {
    if (fmt.isKnownFeature(feat)) return true;
    return std.meta.stringToEnum(aux.Kind, feat) != null;
}

fn isAuxFeature(feat: []const u8) bool {
    return std.meta.stringToEnum(aux.Kind, feat) != null;
}

/// Returns true iff `dir` can be opened and directly contains a `utq_config.json` entry.
pub fn hasManifest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !bool {
    _ = gpa;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{}) catch return false;
    defer d.close(io);
    _ = d.statFile(io, "utq_config.json", .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return true,
    };
    return true;
}

/// Parses and validates `dir/utq_config.json` strictly on CPU without opening any weight or index files.
pub fn inspectManifest(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !ManifestInfo {
    const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, dir, gpa) catch return error.MissingConfig;
    defer gpa.free(root_real);

    const cfg_real = paths.resolveContainedRegularFile(gpa, io, root_real, dir, "utq_config.json") catch |err| switch (err) {
        error.MissingShard => return error.MissingConfig,
        else => return err,
    };
    defer gpa.free(cfg_real);
    const cfg_file = std.Io.Dir.cwd().openFile(io, cfg_real, .{}) catch return error.MissingConfig;
    defer cfg_file.close(io);
    const cfg_st = cfg_file.stat(io) catch return error.MissingConfig;
    if (cfg_st.kind != .file) return error.MissingConfig;
    if (cfg_st.size > max_manifest_bytes) return error.InvalidManifestJson;
    const cfg_raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_real, gpa, .limited(max_manifest_bytes)) catch return error.MissingConfig;
    defer gpa.free(cfg_raw);

    var mi = try parseManifestBytes(gpa, cfg_raw);
    errdefer mi.deinit();
    if (!mi.has_plan and hasContainedFile(gpa, io, root_real, dir, "utq_plan.json")) mi.has_plan = true;
    if (!mi.pv_tuned and (hasContainedFile(gpa, io, root_real, dir, "pv_tuning_manifest.json") or
        hasContainedFile(gpa, io, root_real, dir, "pv_manifest.json")))
    {
        mi.pv_tuned = true;
    }
    return mi;
}

fn hasContainedFile(gpa: std.mem.Allocator, io: std.Io, root_real: []const u8, dir: []const u8, rel: []const u8) bool {
    const resolved = paths.resolveContainedRegularFile(gpa, io, root_real, dir, rel) catch return false;
    gpa.free(resolved);
    return true;
}

/// Pure in-memory manifest parser sharing header, LUT pin, and shard-path validation with `manifest.zig`.
pub fn parseManifestBytes(gpa: std.mem.Allocator, cfg_raw: []const u8) !ManifestInfo {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, cfg_raw, .{}) catch |err| switch (err) {
        error.DuplicateField => return error.DuplicateManifestKey,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidManifestJson,
    };
    if (parsed != .object) return error.InvalidManifestJson;
    const cfg = parsed.object;

    const min_ver = try manifest.parseVersionFields(cfg, false);
    const reader_ok = min_ver <= fmt.max_reader_version;
    const pkg_mode = try manifest.validateAbiAndPackaging(cfg);
    try manifest.validateProvenance(cfg, pkg_mode, false);

    var req_list: std.ArrayList([]const u8) = .empty;
    var unsup_list: std.ArrayList([]const u8) = .empty;
    var seen_feat: std.StringHashMapUnmanaged(void) = .empty;
    var has_aux = false;
    var has_nf4_ple = false;
    if (cfg.get("required_features")) |rf_v| {
        if (rf_v != .array) return error.InvalidManifestJson;
        for (rf_v.array.items) |item| {
            if (item != .string or item.string.len == 0) return error.InvalidManifestJson;
            const gop = try seen_feat.getOrPut(a, item.string);
            if (gop.found_existing) continue;
            try req_list.append(a, item.string);
            if (isAuxFeature(item.string)) has_aux = true;
            if (std.mem.eql(u8, item.string, "nf4_ple_gs64")) has_nf4_ple = true;
            if (!isCpuSupportedFeature(item.string)) try unsup_list.append(a, item.string);
        }
    }
    if (pkg_mode == .overlay and has_aux) return error.InvalidPackagingMode;

    var ple_dtype: ?[]const u8 = null;
    if (cfg.get("ple_embedding_dtype")) |pv| {
        if (pv != .null) {
            if (pv != .string) return error.InvalidAuxManifest;
            ple_dtype = pv.string;
        }
    }
    const ple_declared = ple_dtype != null and std.mem.eql(u8, ple_dtype.?, "nf4_gs64");
    if (ple_declared != has_nf4_ple) return error.InvalidAuxManifest;

    const encoder_tag: ?[]const u8 = if (cfg.get("encoder_metadata")) |em| blk: {
        if (em != .object) break :blk null;
        const tv = em.object.get("encoder_tag") orelse break :blk null;
        if (tv != .string) break :blk null;
        const trimmed = std.mem.trim(u8, tv.string, " \t\r\n");
        break :blk if (trimmed.len > 0) trimmed else null;
    } else null;
    const repackaged_from: ?[]const u8 = if (cfg.get("repackaged_from")) |rv| blk: {
        if (rv != .string) break :blk null;
        const trimmed = std.mem.trim(u8, rv.string, " \t\r\n");
        break :blk if (trimmed.len > 0) trimmed else null;
    } else null;
    const has_plan = if (cfg.get("plan")) |pv| pv != .null else false;
    const pv_tuned = if (cfg.get("ple_independence")) |pi| blk: {
        if (pi != .object) break :blk false;
        const pv = pi.object.get("pv_tuned") orelse break :blk false;
        break :blk pv == .bool and pv.bool;
    } else false;

    try manifest.validateLutPins(cfg);
    const refs = try manifest.validateDeclaredShardRefs(cfg);

    return .{
        .arena = arena,
        .schema_version = fmt.schema_version,
        .packaging_mode = pkg_mode,
        .min_reader_version = min_ver,
        .required_features = req_list.items,
        .unsupported_features = unsup_list.items,
        .ple_embedding_dtype = ple_dtype,
        .encoder_tag = encoder_tag,
        .repackaged_from = repackaged_from,
        .has_plan = has_plan,
        .pv_tuned = pv_tuned,
        .declared_tensors = refs.tensors,
        .declared_shards = refs.shards,
        .reader_version_supported = reader_ok,
        .cpu_supported = reader_ok and unsup_list.items.len == 0,
    };
}

test "manifest_info shares header, LUT pin, and shard-path validation with manifest.zig" {
    const gpa = std.testing.allocator;
    const sha0 = "0000000000000000000000000000000000000000000000000000000000000000";
    const valid =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"is_complete\":true,\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\"," ++
        "\"tile_shape\":\"32x8\",\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true," ++
        "\"signs_dtype\":\"packed_1bit_u32\",\"ple_embedding_dtype\":\"nf4_gs64\"," ++
        "\"required_features\":[\"lsb_ring\",\"per_expert_bpw\",\"lsb_ring\",\"int8_gs64\",\"nf4_ple_gs64\",\"nf4_mtp_gs64\"]," ++
        "\"tensors\":{\"a\":{\"shard\":\"s0.safetensors\"}},\"shard_sha256\":{\"s0.safetensors\":\"" ++ sha0 ++ "\"}}";
    var ok = try parseManifestBytes(gpa, valid);
    defer ok.deinit();
    try std.testing.expect(ok.cpu_supported);
    try std.testing.expectEqual(manifest.PackagingMode.complete, ok.packaging_mode);
    try std.testing.expectEqual(@as(usize, 5), ok.required_features.len);
    try std.testing.expectEqual(@as(usize, 0), ok.unsupported_features.len);
    try std.testing.expectEqual(@as(usize, 1), ok.declared_tensors);
    try std.testing.expectEqual(@as(usize, 1), ok.declared_shards);

    const unsup =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
        "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"required_features\":[\"lsb_ring\",\"future_feature\"],\"tensors\":{\"a\":{\"shard\":\"s0.safetensors\"}}}";
    var flagged = try parseManifestBytes(gpa, unsup);
    defer flagged.deinit();
    try std.testing.expect(!flagged.cpu_supported);
    try std.testing.expectEqual(@as(usize, 1), flagged.unsupported_features.len);
    try std.testing.expectEqualStrings("future_feature", flagged.unsupported_features[0]);

    const bad_lut =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
        "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"luts_sha256\":\"" ++ sha0 ++ "\",\"tensors\":{\"a\":{\"shard\":\"s0.safetensors\"}}}";
    try std.testing.expectError(error.InvalidAbiFlag, parseManifestBytes(gpa, bad_lut));

    const bad_path =
        "{\"schema_version\":\"utq.v1\",\"min_reader_version\":1,\"packaging_mode\":\"complete\"," ++
        "\"mul_const\":\"0x6B859E4D\",\"bit_order\":\"lsb_ring\",\"tile_shape\":\"32x8\"," ++
        "\"hadamard_block\":128,\"rot_out\":false,\"tail_bite\":true,\"signs_dtype\":\"packed_1bit_u32\"," ++
        "\"tensors\":{\"a\":{\"shard\":\"../escape.safetensors\"}}}";
    try std.testing.expectError(error.UnsafeShardPath, parseManifestBytes(gpa, bad_path));

    const dup = "{\"schema_version\":\"utq.v1\",\"schema_version\":\"utq.v1\"}";
    try std.testing.expectError(error.DuplicateManifestKey, parseManifestBytes(gpa, dup));

    // Disk test: manifest-only read succeeds with zero shards present, and symlink escape is refused.
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    try std.testing.expect(!(try hasManifest(gpa, io, dir)));
    try tmp.dir.writeFile(io, .{ .sub_path = "utq_config.json", .data = valid });
    try std.testing.expect(try hasManifest(gpa, io, dir));
    var disk_ok = try inspectManifest(gpa, io, dir);
    defer disk_ok.deinit();
    try std.testing.expect(disk_ok.cpu_supported);

    var outside = std.testing.tmpDir(.{});
    defer outside.cleanup();
    try outside.dir.writeFile(io, .{ .sub_path = "escape.json", .data = valid });
    const esc_target = try outside.dir.realPathFileAlloc(io, "escape.json", gpa);
    defer gpa.free(esc_target);

    var bad_dir = std.testing.tmpDir(.{});
    defer bad_dir.cleanup();
    try bad_dir.dir.symLink(io, esc_target, "utq_config.json", .{});
    const bad_path_dir = try bad_dir.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(bad_path_dir);
    try std.testing.expect(try hasManifest(gpa, io, bad_path_dir));
    try std.testing.expectError(error.PathEscape, inspectManifest(gpa, io, bad_path_dir));
}
