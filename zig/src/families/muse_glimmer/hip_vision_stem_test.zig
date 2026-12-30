//! Whole-stem HIP vs CUDA warp-tree and bilinear position interpolation parity tests.
const std = @import("std");
const Allocator = std.mem.Allocator;
const VisionConfig = @import("vision_config.zig").VisionConfig;
const vplan = @import("vision_plan.zig");
const media = @import("media.zig");

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact replica of CUDA vision.cu:45-51 and reduce.cuh:11-16 (32-lane strided accumulation + XOR butterfly tree).
fn warpTreeDot(xr: []const f32, wr: []const u16) f32 {
    var lanes: [32]f32 = @splat(0.0);
    for (0..xr.len) |i| {
        const prod: f32 = xr[i] * bf16ToF32(wr[i]);
        lanes[i & 31] = lanes[i & 31] + prod;
    }
    var m: usize = 16;
    while (m > 0) : (m >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = lanes[l] + lanes[l ^ m];
        lanes = next;
    }
    return lanes[0];
}

/// Exact replica of zig/kernels/cuda/muse_glimmer/vision.cu:33-95 for whole-stem comparison.
fn cudaStemRef(c: *const VisionConfig, pixels: []const f32, w_bf16: []const u16, pos_bf16: []const u16, gh: u32, gw: u32, D: usize, out: []u16) void {
    const K: usize = c.patchInputDim();
    const N: usize = @as(usize, gh) * gw;
    const side: u32 = c.pos_emb_height;
    const gh_eff: u32 = if (c.use_ij_pos_encoding) gh else gw;
    const gw_eff: u32 = if (c.use_ij_pos_encoding) gw else gh;
    const h_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gh_eff));
    const w_scale: f32 = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(gw_eff));
    for (0..N) |r| {
        const py: u32 = @intCast(r / gw_eff);
        const px: u32 = @intCast(r % gw_eff);
        const h_pos = (@as(f32, @floatFromInt(py)) + 0.5) * h_scale - 0.5;
        const w_pos = (@as(f32, @floatFromInt(px)) + 0.5) * w_scale - 0.5;
        const hf: i32 = @intFromFloat(@floor(h_pos));
        const wf: i32 = @intFromFloat(@floor(w_pos));
        const hc = hf + 1;
        const wc = wf + 1;
        const h_frac = h_pos - @as(f32, @floatFromInt(hf));
        const w_frac = w_pos - @as(f32, @floatFromInt(wf));
        const hf_ok = hf >= 0 and hf < @as(i32, @intCast(side));
        const hc_ok = hc >= 0 and hc < @as(i32, @intCast(side));
        const wf_ok = wf >= 0 and wf < @as(i32, @intCast(side));
        const wc_ok = wc >= 0 and wc < @as(i32, @intCast(side));
        const hf_c: usize = @intCast(std.math.clamp(hf, 0, @as(i32, @intCast(side)) - 1));
        const hc_c: usize = @intCast(std.math.clamp(hc, 0, @as(i32, @intCast(side)) - 1));
        const wf_c: usize = @intCast(std.math.clamp(wf, 0, @as(i32, @intCast(side)) - 1));
        const wc_c: usize = @intCast(std.math.clamp(wc, 0, @as(i32, @intCast(side)) - 1));
        const om_h = 1.0 - h_frac;
        const om_w = 1.0 - w_frac;
        const w00: f32 = if (hf_ok and wf_ok) om_h * om_w else 0.0;
        const w01: f32 = if (hf_ok and wc_ok) om_h * w_frac else 0.0;
        const w10: f32 = if (hc_ok and wf_ok) h_frac * om_w else 0.0;
        const w11: f32 = if (hc_ok and wc_ok) h_frac * w_frac else 0.0;
        const side_u: usize = side;
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[r * K ..][0..K], w_bf16[d * K ..][0..K]);
            var pval: f32 = w00 * bf16ToF32(pos_bf16[(hf_c * side_u + wf_c) * D + d]);
            pval += w01 * bf16ToF32(pos_bf16[(hf_c * side_u + wc_c) * D + d]);
            pval += w10 * bf16ToF32(pos_bf16[(hc_c * side_u + wf_c) * D + d]);
            pval += w11 * bf16ToF32(pos_bf16[(hc_c * side_u + wc_c) * D + d]);
            out[r * D + d] = vplan.bf16Bits(acc + pval);
        }
    }
}

/// Exact host model of the HIP stem: Plan.init + tf_mgv_patch_proj (warp tree) + tf_mgv_pos_add.
fn hipStemModel(a: Allocator, c: *const VisionConfig, pixels: []const f32, w_bf16: []const u16, pos_bf16: []const u16, gh: u32, gw: u32, D: usize, out_raster: []u16) !void {
    var p = try vplan.Plan.init(a, c, gh, gw);
    defer p.deinit(a);
    const K: usize = c.patchInputDim();
    for (p.perm, 0..) |orig, row| {
        for (0..D) |d| {
            const acc = warpTreeDot(pixels[@as(usize, orig) * K ..][0..K], w_bf16[d * K ..][0..K]);
            var pval: f32 = p.tap_w[row * 4] * bf16ToF32(pos_bf16[@as(usize, @intCast(p.tap_idx[row * 4])) * D + d]);
            for (1..4) |t| {
                const idx: usize = @intCast(p.tap_idx[row * 4 + t]);
                pval += p.tap_w[row * 4 + t] * bf16ToF32(pos_bf16[idx * D + d]);
            }
            out_raster[@as(usize, orig) * D + d] = vplan.bf16Bits(acc + pval);
        }
    }
}

test "stem warp reduction tree matches CUDA on lanes (1, 2^-24, -1) and diverges from serial dot" {
    var px: [32]f32 = @splat(0.0);
    var w: [32]u16 = @splat(0);
    px[0] = 1.0;
    px[1] = 0x1p-24;
    px[2] = -1.0;
    w[0] = vplan.bf16Bits(1.0);
    w[1] = vplan.bf16Bits(1.0);
    w[2] = vplan.bf16Bits(1.0);
    const tree = warpTreeDot(&px, &w);
    var serial: f32 = 0.0;
    for (px, w) |x, wb| serial = serial + x * bf16ToF32(wb);
    try std.testing.expectEqual(@as(f32, 0x1p-24), tree);
    try std.testing.expectEqual(@as(f32, 0.0), serial);
    try std.testing.expectEqual(@as(u16, 0x3380), vplan.bf16Bits(tree));
    try std.testing.expectEqual(@as(u16, 0x0000), vplan.bf16Bits(serial));
}

test "whole-stem parity: real media.prepareRgbImage FP32 output matches CUDA stem (witness and rectangular grids)" {
    const a = std.testing.allocator;
    const c: VisionConfig = .{};
    const K: usize = c.patchInputDim();

    // 1. Witness: RGB sample 2, zero pos table, weight 0.625 -> -0.61328125 (not -0.6171875).
    const rgb_w = try a.alloc(u8, 28 * 28 * 3);
    defer a.free(rgb_w);
    @memset(rgb_w, 2);
    const prep_w = try media.prepareRgbImage(a, &c, .{ .pixels = rgb_w, .width = 28, .height = 28 }, 1, 64);
    defer a.free(prep_w.pixels);
    try std.testing.expectEqual(@as(u32, 2), prep_w.gh);
    try std.testing.expectEqual(@as(u32, 2), prep_w.gw);

    const w_one = try a.alloc(u16, K);
    defer a.free(w_one);
    @memset(w_one, 0);
    w_one[0] = vplan.bf16Bits(0.625);
    const pos_zero = try a.alloc(u16, @as(usize, c.pos_emb_height) * c.pos_emb_width);
    defer a.free(pos_zero);
    @memset(pos_zero, 0);

    var cuda_w: [4]u16 = undefined;
    var hip_w: [4]u16 = undefined;
    cudaStemRef(&c, prep_w.pixels, w_one, pos_zero, prep_w.gh, prep_w.gw, 1, &cuda_w);
    try hipStemModel(a, &c, prep_w.pixels, w_one, pos_zero, prep_w.gh, prep_w.gw, 1, &hip_w);
    try std.testing.expectEqual(vplan.bf16Bits(-0.61328125), cuda_w[0]);
    try std.testing.expectEqualSlices(u16, &cuda_w, &hip_w);
    // Negative control: pre-casting FP32 pixel to BF16 reproduces the old -0.6171875 divergence.
    const cast_first = vplan.bf16Bits(bf16ToF32(vplan.bf16Bits(prep_w.pixels[0])) * 0.625);
    try std.testing.expectEqual(vplan.bf16Bits(-0.6171875), cast_first);
    try std.testing.expect(cast_first != hip_w[0]);

    // 2. Non-uniform rectangular 28x56 RGB image (gh=2, gw=4), non-zero pos table, both use_ij_pos_encoding modes.
    const rgb_rect = try a.alloc(u8, 28 * 56 * 3);
    defer a.free(rgb_rect);
    for (rgb_rect, 0..) |*px, i| px.* = @intCast((i * 37 + 2) % 256);
    const prep_r = try media.prepareRgbImage(a, &c, .{ .pixels = rgb_rect, .width = 56, .height = 28 }, 2, 64);
    defer a.free(prep_r.pixels);
    try std.testing.expectEqual(@as(u32, 2), prep_r.gh);
    try std.testing.expectEqual(@as(u32, 4), prep_r.gw);

    const D_small: usize = 8;
    const w_small = try a.alloc(u16, D_small * K);
    defer a.free(w_small);
    for (w_small, 0..) |*v, i| v.* = vplan.bf16Bits((@as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9))) * 0.015625);
    const pos_small = try a.alloc(u16, @as(usize, c.pos_emb_height) * c.pos_emb_width * D_small);
    defer a.free(pos_small);
    for (pos_small, 0..) |*v, i| v.* = vplan.bf16Bits((@as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14))) * 0.0625);

    const cuda_r = try a.alloc(u16, 8 * D_small);
    defer a.free(cuda_r);
    const hip_r = try a.alloc(u16, 8 * D_small);
    defer a.free(hip_r);
    for ([_]bool{ true, false }) |use_ij| {
        var cfg = c;
        cfg.use_ij_pos_encoding = use_ij;
        cudaStemRef(&cfg, prep_r.pixels, w_small, pos_small, prep_r.gh, prep_r.gw, D_small, cuda_r);
        try hipStemModel(a, &cfg, prep_r.pixels, w_small, pos_small, prep_r.gh, prep_r.gw, D_small, hip_r);
        try std.testing.expectEqualSlices(u16, cuda_r, hip_r);
    }
}
