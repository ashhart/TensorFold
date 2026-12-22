// Host-side geometry, scratch layout, and grid validation for the fixed CUDA SM12.1 Pixtral vision tower.
const std = @import("std");
const config = @import("../config.zig");

const Config = config.Config;
const VisionConfig = config.VisionConfig;

pub const vis_head_dim: u32 = 128; // nc_vis_rope2d_pack and nc_vis_attn hardcode head_dim = 128
pub const vis_max_norm_dim: u32 = 8192; // nc_vis_rmsnorm / nc_vis_add_rmsnorm float4 buf[8] * 256 * 4
pub const vis_max_inter_dim: u32 = 8192; // max contract-qualified SwiGLU intermediate width
pub const vis_max_decoder_hidden: u32 = 8192; // max contract-qualified decoder width (Nano 3072, Flash 5632, <= 8192)
pub const vis_patch: u32 = 14;
pub const vis_merge: u32 = 2;
pub const vis_step: u32 = vis_patch * vis_merge;
pub const vis_patch_raw: u32 = 3 * vis_patch * vis_patch;
pub const vis_patch_pad: u32 = 640; // ceil_64(3 * 14 * 14 = 588) for cuBLAS BF16 Tensor Core GEMM
pub const vis_max_grid_side: u32 = 110; // 1540 / 14
pub const max_vis_patches: u32 = vis_max_grid_side * vis_max_grid_side;
pub const vis_max_image_size: u32 = vis_max_grid_side * vis_patch;
pub const vis_wide_streams: u32 = 3; // nc_scatter_vis_wide writes 3 wide residual streams

pub const ScratchLayout = struct {
    n: usize,
    specs: [9]usize,
    offs: [9]usize,
    total: usize,
};

pub const ImageGrid = struct {
    patches: u32,
    tokens: u32,
};

fn mulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.UnsupportedNemochonkVisionGeometry;
}

fn addUsize(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch return error.UnsupportedNemochonkVisionGeometry;
}

fn align256Checked(n: usize) !usize {
    const padded = try addUsize(@max(n, 16), 255);
    return padded & ~@as(usize, 255);
}

/// Validates all fixed CUDA Pixtral vision tower assumptions against `vc` and `decoder_hidden`.
pub fn validateTower(vc: *const VisionConfig, decoder_hidden: u32) !void {
    if (vc.layers == 0 or vc.heads == 0 or vc.head_dim != vis_head_dim) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    const expected_hidden = std.math.mul(u32, vc.heads, vis_head_dim) catch
        return error.UnsupportedNemochonkVisionGeometry;
    if (vc.hidden == 0 or vc.hidden != expected_hidden or vc.hidden > vis_max_norm_dim) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    if ((vc.hidden % 4) != 0 or (vc.hidden % 8) != 0) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    _ = std.math.mul(u32, vc.hidden, 4) catch return error.UnsupportedNemochonkVisionGeometry;
    if (vc.intermediate == 0 or (vc.intermediate % 8) != 0 or vc.intermediate > vis_max_inter_dim) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    _ = std.math.mul(u32, vc.intermediate, 2) catch return error.UnsupportedNemochonkVisionGeometry;
    if (vc.patch != vis_patch or vis_patch_raw > vis_patch_pad) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    if (vc.merge != vis_merge) return error.UnsupportedNemochonkVisionGeometry;
    if (vc.max_size < vis_step or vc.max_size > vis_max_image_size) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    if (!std.math.isFinite(vc.rope_theta) or vc.rope_theta <= 0.0) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
    if (decoder_hidden == 0 or (decoder_hidden % 8) != 0 or decoder_hidden > vis_max_decoder_hidden) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
}

/// Validates full model + vision tower geometry before shard reads, allocations, or GPU launches.
pub fn validateGeometry(c: *const Config, vc: *const VisionConfig) !void {
    try validateTower(vc, c.hidden);
    if (c.num_residuals != vis_wide_streams) return error.UnsupportedNemochonkVisionGeometry;
    if (!std.math.isFinite(c.norm_eps) or c.norm_eps <= 0.0) {
        return error.UnsupportedNemochonkVisionGeometry;
    }
}

/// Computes overflow-checked 256-byte-aligned scratch slab offsets for up to `cap_patches` patches.
pub fn scratchLayout(vc: *const VisionConfig, decoder_hidden: u32, cap_patches: u32) !ScratchLayout {
    try validateTower(vc, decoder_hidden);
    if (cap_patches > max_vis_patches) return error.BadImagePatches;
    const n: usize = @max(cap_patches, 4);
    const vd: usize = vc.hidden;
    const vi: usize = vc.intermediate;
    const work_w = @max(try mulUsize(3, vd), try mulUsize(2, vi));
    const mid_w = @max(vi, @as(usize, decoder_hidden));
    const n_vd_bytes = try mulUsize(try mulUsize(n, vd), 2);
    const specs = [9]usize{
        try mulUsize(try mulUsize(n, vis_patch_pad), 2),
        n_vd_bytes,
        n_vd_bytes,
        n_vd_bytes,
        n_vd_bytes,
        n_vd_bytes,
        n_vd_bytes,
        try mulUsize(try mulUsize(n, work_w), 2),
        try mulUsize(try mulUsize(n, mid_w), 2),
    };
    var total: usize = 0;
    var offs: [9]usize = undefined;
    for (specs, 0..) |sz, i| {
        offs[i] = total;
        total = try addUsize(total, try align256Checked(sz));
    }
    return .{ .n = n, .specs = specs, .offs = offs, .total = total };
}

/// Validates a Pixtral image patch grid and flattened pixel count against scratch capacity.
pub fn checkImageGrid(gh: u32, gw: u32, cap_patches: u32, pixel_len: usize) !ImageGrid {
    if (gh < vis_merge or gw < vis_merge or (gh & 1) != 0 or (gw & 1) != 0) {
        return error.BadImagePatches;
    }
    if (gh > vis_max_grid_side or gw > vis_max_grid_side) return error.BadImagePatches;
    const patches = std.math.mul(u32, gh, gw) catch return error.BadImagePatches;
    if (patches > cap_patches) return error.BadImagePatches;
    const want_pixels = std.math.mul(usize, patches, vis_patch_raw) catch return error.BadImagePatches;
    if (pixel_len != want_pixels) return error.BadImagePatches;
    const tokens = (gh / vis_merge) * (gw / vis_merge);
    return .{ .patches = patches, .tokens = tokens };
}

test "vision geometry accepts default Pixtral Nano and Flash configs" {
    const t = std.testing;
    var c = Config{};
    const vc = VisionConfig{};
    try validateGeometry(&c, &vc);
    const l = try scratchLayout(&vc, c.hidden, 1024);
    try t.expect(l.total > 0 and l.total % 256 == 0);
    c.hidden = 5632;
    try validateGeometry(&c, &vc);
    // Max contract-qualified widths (hidden=8192, intermediate=8192, decoder_hidden=8192) are accepted.
    var max_vc = vc;
    max_vc.heads = 64;
    max_vc.hidden = 8192;
    max_vc.head_dim = 128;
    max_vc.intermediate = vis_max_inter_dim;
    c.hidden = vis_max_decoder_hidden;
    try validateGeometry(&c, &max_vc);
}

test "vision geometry refuses head width and scratch overrun mismatches" {
    const t = std.testing;
    const c = Config{};
    // Exact review repro: hidden=2048, heads=32 gives head_dim=64 while CUDA kernels stride by 128.
    var bad_heads = VisionConfig{ .hidden = 2048, .heads = 32, .head_dim = 64 };
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &bad_heads));
    // Even if head_dim is forced to 128, hidden != heads * 128 must still be refused.
    bad_heads.head_dim = 128;
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &bad_heads));
    // Truncating integer division mismatch: 2050 / 16 == 128, but 16 * 128 != 2050.
    const bad_trunc = VisionConfig{ .hidden = 2050, .heads = 16, .head_dim = 128 };
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &bad_trunc));
    // Zero heads or wrong head_dim.
    const zero_heads = VisionConfig{ .hidden = 2048, .heads = 0, .head_dim = 128 };
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &zero_heads));
    const wide_head = VisionConfig{ .hidden = 2048, .heads = 8, .head_dim = 256 };
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &wide_head));
}

test "vision geometry refuses RMSNorm buffer overflow, patch/merge mismatch, and divisibility faults" {
    const t = std.testing;
    const c = Config{};
    // RMSNorm float4 buf[8] holds at most 8192 elements (64 heads * 128); 65 heads = 8320 overruns.
    const over_norm = VisionConfig{ .hidden = 8320, .heads = 65, .head_dim = 128 };
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &over_norm));
    // Patch width != 14 (16 gives 768 > vis_patch_pad=640; 12 mismatches Pixtral preprocessor).
    for ([_]u32{ 0, 12, 16 }) |patch| {
        var vc = VisionConfig{};
        vc.patch = patch;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &vc));
    }
    // Spatial merge factor != 2.
    for ([_]u32{ 0, 1, 3, 4 }) |merge| {
        var vc = VisionConfig{};
        vc.merge = merge;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &vc));
    }
    // Vector divisibility and upper bounds for intermediate (SwiGLU) and decoder hidden (scatter / GELU).
    for ([_]u32{ 0, 6142, 6148, vis_max_inter_dim + 8 }) |vi| {
        var vc = VisionConfig{};
        vc.intermediate = vi;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &vc));
    }
    for ([_]u32{ 0, 3074, 3076, vis_max_decoder_hidden + 8 }) |dh| {
        var bad_c = c;
        bad_c.hidden = dh;
        const vc = VisionConfig{};
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&bad_c, &vc));
    }
    // Wide residual stream count != 3, zero layers, invalid max_size, non-positive/non-finite theta or eps.
    var bad_res = c;
    bad_res.num_residuals = 4;
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&bad_res, &VisionConfig{}));
    var bad_layers = VisionConfig{};
    bad_layers.layers = 0;
    try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &bad_layers));
    for ([_]u32{ 0, 14, 1541, 2240 }) |ms| {
        var vc = VisionConfig{};
        vc.max_size = ms;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &vc));
    }
    for ([_]f32{ 0.0, -1.0, std.math.nan(f32), std.math.inf(f32) }) |bad_f| {
        var vc = VisionConfig{};
        vc.rope_theta = bad_f;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&c, &vc));
        var bad_eps = c;
        bad_eps.norm_eps = bad_f;
        try t.expectError(error.UnsupportedNemochonkVisionGeometry, validateGeometry(&bad_eps, &VisionConfig{}));
    }
    try t.expectError(error.BadImagePatches, scratchLayout(&VisionConfig{}, c.hidden, max_vis_patches + 1));
    try t.expectError(error.BadImagePatches, checkImageGrid(3, 4, 16, 12 * vis_patch_raw));
    try t.expectError(error.BadImagePatches, checkImageGrid(112, 2, max_vis_patches, 224 * vis_patch_raw));
}
