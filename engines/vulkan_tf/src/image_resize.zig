//! Operations moved from image.zig; bodies are unchanged.
const owner = @import("image.zig");
const std = @import("std");
const RgbImage = owner.RgbImage;
const f32ToBf16 = owner.f32ToBf16;

fn validateRgbBacking(rgb: RgbImage) error{InvalidImage}!void {
    const npix = std.math.mul(usize, @as(usize, rgb.width), @as(usize, rgb.height)) catch return error.InvalidImage;
    const need = std.math.mul(usize, npix, 3) catch return error.InvalidImage;
    if (rgb.pixels.len < need) return error.InvalidImage;
}

// Bilinear image resize with center-aligned pixel coordinates and box filtering for heavy downscale.
pub fn resizeBilinear(a: std.mem.Allocator, src: RgbImage, dst_w: u32, dst_h: u32) !RgbImage {
    if (dst_w == 0 or dst_h == 0 or src.width == 0 or src.height == 0) return error.InvalidImage;
    try validateRgbBacking(src);
    const out_len = std.math.mul(usize, @as(usize, dst_w) * dst_h, 3) catch return error.InvalidImage;
    const out = try a.alloc(u8, out_len);
    errdefer a.free(out);

    const sw_f: f64 = @floatFromInt(src.width);
    const sh_f: f64 = @floatFromInt(src.height);
    const dw_f: f64 = @floatFromInt(dst_w);
    const dh_f: f64 = @floatFromInt(dst_h);
    const scale_x = sw_f / dw_f;
    const scale_y = sh_f / dh_f;

    if (scale_x >= 2.0 and scale_y >= 2.0) {
        for (0..dst_h) |dy| {
            const y0_f = @as(f64, @floatFromInt(dy)) * scale_y;
            const y1_f = @min(sh_f, @as(f64, @floatFromInt(dy + 1)) * scale_y);
            const y0: usize = @intFromFloat(@floor(y0_f));
            const y1: usize = @max(y0 + 1, @min(@as(usize, src.height), @as(usize, @intFromFloat(@ceil(y1_f)))));
            for (0..dst_w) |dx| {
                const x0_f = @as(f64, @floatFromInt(dx)) * scale_x;
                const x1_f = @min(sw_f, @as(f64, @floatFromInt(dx + 1)) * scale_x);
                const x0: usize = @intFromFloat(@floor(x0_f));
                const x1: usize = @max(x0 + 1, @min(@as(usize, src.width), @as(usize, @intFromFloat(@ceil(x1_f)))));
                var sum = [3]f64{ 0.0, 0.0, 0.0 };
                var w_sum: f64 = 0.0;
                for (y0..y1) |sy| {
                    const wy = @min(@as(f64, @floatFromInt(sy + 1)), y1_f) - @max(@as(f64, @floatFromInt(sy)), y0_f);
                    for (x0..x1) |sx| {
                        const wx = @min(@as(f64, @floatFromInt(sx + 1)), x1_f) - @max(@as(f64, @floatFromInt(sx)), x0_f);
                        const wt = wx * wy;
                        const off = (sy * src.width + sx) * 3;
                        sum[0] += @as(f64, @floatFromInt(src.pixels[off + 0])) * wt;
                        sum[1] += @as(f64, @floatFromInt(src.pixels[off + 1])) * wt;
                        sum[2] += @as(f64, @floatFromInt(src.pixels[off + 2])) * wt;
                        w_sum += wt;
                    }
                }
                const inv_w = if (w_sum > 0.0) 1.0 / w_sum else 0.0;
                const d_off = (dy * dst_w + dx) * 3;
                for (0..3) |c| {
                    const v = std.math.clamp(@round(sum[c] * inv_w), 0.0, 255.0);
                    out[d_off + c] = @intFromFloat(v);
                }
            }
        }
        return .{ .width = dst_w, .height = dst_h, .pixels = out };
    }

    const max_sx = src.width - 1;
    const max_sy = src.height - 1;
    for (0..dst_h) |dy| {
        const sy_raw = (@as(f64, @floatFromInt(dy)) + 0.5) * scale_y - 0.5;
        const sy_c = std.math.clamp(sy_raw, 0.0, @as(f64, @floatFromInt(max_sy)));
        const y0: usize = @intFromFloat(@floor(sy_c));
        const y1: usize = @min(y0 + 1, max_sy);
        const fy: f32 = @floatCast(sy_c - @as(f64, @floatFromInt(y0)));
        const iy: f32 = 1.0 - fy;

        for (0..dst_w) |dx| {
            const sx_raw = (@as(f64, @floatFromInt(dx)) + 0.5) * scale_x - 0.5;
            const sx_c = std.math.clamp(sx_raw, 0.0, @as(f64, @floatFromInt(max_sx)));
            const x0: usize = @intFromFloat(@floor(sx_c));
            const x1: usize = @min(x0 + 1, max_sx);
            const fx: f32 = @floatCast(sx_c - @as(f64, @floatFromInt(x0)));
            const ix: f32 = 1.0 - fx;

            const w00 = ix * iy;
            const w01 = fx * iy;
            const w10 = ix * fy;
            const w11 = fx * fy;

            const o00 = (y0 * src.width + x0) * 3;
            const o01 = (y0 * src.width + x1) * 3;
            const o10 = (y1 * src.width + x0) * 3;
            const o11 = (y1 * src.width + x1) * 3;
            const d_off = (dy * dst_w + dx) * 3;

            inline for (0..3) |c| {
                const val = w00 * @as(f32, @floatFromInt(src.pixels[o00 + c])) +
                    w01 * @as(f32, @floatFromInt(src.pixels[o01 + c])) +
                    w10 * @as(f32, @floatFromInt(src.pixels[o10 + c])) +
                    w11 * @as(f32, @floatFromInt(src.pixels[o11 + c]));
                out[d_off + c] = @intFromFloat(std.math.clamp(@round(val), 0.0, 255.0));
            }
        }
    }
    return .{ .width = dst_w, .height = dst_h, .pixels = out };
}

fn roundHalfEven(x: f64) f64 {
    const lower = @floor(x);
    const tail = x - lower;
    return lower + @as(f64, if (tail > 0.5 or (tail == 0.5 and @mod(lower, 2) != 0)) 1 else 0);
}

// Qwen3.5-VL aspect-ratio-preserving smart resize to multiples of factor (patch_size * merge_size).
pub fn smartResizeQwen(orig_h: u32, orig_w: u32, factor: u32, min_pixels: u64, max_pixels: u64) [2]u32 {
    if (factor == 0 or orig_h == 0 or orig_w == 0) return .{ 0, 0 };
    const f_f: f64 = @floatFromInt(factor);
    var h_bar: f64 = roundHalfEven(@as(f64, @floatFromInt(orig_h)) / f_f) * f_f;
    var w_bar: f64 = roundHalfEven(@as(f64, @floatFromInt(orig_w)) / f_f) * f_f;
    if (h_bar < f_f) h_bar = f_f;
    if (w_bar < f_f) w_bar = f_f;

    const cur_px = h_bar * w_bar;
    const max_p: f64 = @floatFromInt(max_pixels);
    const min_p: f64 = @floatFromInt(min_pixels);
    if (cur_px > max_p) {
        const beta = @sqrt(@as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)) / max_p);
        const h_fit = @floor(@as(f64, @floatFromInt(orig_h)) / beta / f_f) * f_f;
        const w_fit = @floor(@as(f64, @floatFromInt(orig_w)) / beta / f_f) * f_f;
        h_bar = @max(f_f, h_fit);
        w_bar = @max(f_f, w_fit);
        // A side raised to factor leaves the other at full scale: refit that one so the area stays in max_pixels.
        if (h_bar * w_bar > max_p) {
            if (h_fit < f_f and w_fit >= f_f) {
                w_bar = @max(f_f, @floor(max_p / f_f / f_f) * f_f);
            } else if (w_fit < f_f and h_fit >= f_f) {
                h_bar = @max(f_f, @floor(max_p / f_f / f_f) * f_f);
            }
        }
    } else if (cur_px < min_p) {
        const beta = @sqrt(min_p / @as(f64, @floatFromInt(@as(u64, orig_h) * orig_w)));
        h_bar = @ceil(@as(f64, @floatFromInt(orig_h)) * beta / f_f) * f_f;
        w_bar = @ceil(@as(f64, @floatFromInt(orig_w)) * beta / f_f) * f_f;
    }
    const u32_max_f: f64 = 4294967295.0;
    return .{ @intFromFloat(@min(h_bar, u32_max_f)), @intFromFloat(@min(w_bar, u32_max_f)) };
}

// Pack RGB image into Qwen3.5-VL BF16 patches [N, 3*P*P] in 2x2 merge-block order, mean=0.5 std=0.5.
pub fn packQwenPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32, merge_size: u32) ![]u16 {
    const f32_p = try packQwenPatchesF32(a, rgb, patch_size, merge_size);
    defer a.free(f32_p);
    const out = try a.alloc(u16, f32_p.len);
    for (f32_p, 0..) |v, i| out[i] = f32ToBf16(v);
    return out;
}

// Pack RGB image into Qwen3.5-VL F32 patches [N, 3*P*P] in 2x2 merge-block order, mean=0.5 std=0.5.
pub fn packQwenPatchesF32(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32, merge_size: u32) ![]f32 {
    if (patch_size == 0 or merge_size == 0) return error.InvalidImage;
    try validateRgbBacking(rgb);
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    if (gh == 0 or gw == 0 or gh % merge_size != 0 or gw % merge_size != 0) return error.InvalidImage;
    const mh = gh / merge_size;
    const mw = gw / merge_size;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const n_patches: usize = @as(usize, gh) * gw;

    const out_len = std.math.mul(usize, n_patches, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(f32, out_len);
    var p_idx: usize = 0;
    for (0..mh) |bh| {
        for (0..mw) |bw| {
            for (0..merge_size) |ih| {
                for (0..merge_size) |iw| {
                    const py = bh * merge_size + ih;
                    const px = bw * merge_size + iw;
                    const dst = out[p_idx * k_dim ..][0..k_dim];
                    for (0..patch_size) |dy| {
                        const y = py * patch_size + dy;
                        for (0..patch_size) |dx| {
                            const x = px * patch_size + dx;
                            const src_off = (y * rgb.width + x) * 3;
                            const sp = dy * patch_size + dx;
                            for (0..3) |c| {
                                dst[c * p2 + sp] = (@as(f32, @floatFromInt(rgb.pixels[src_off + c])) / 255.0 - 0.5) / 0.5;
                            }
                        }
                    }
                    p_idx += 1;
                }
            }
        }
    }
    return out;
}

// Pack RGB image into Gemma 3-VL SigLIP BF16 patches [grid*grid, 3*P*P] in raster order.
pub fn packSiglipPatches(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32) ![]u16 {
    const f32_p = try packSiglipPatchesF32(a, rgb, patch_size);
    defer a.free(f32_p);
    const out = try a.alloc(u16, f32_p.len);
    for (f32_p, 0..) |v, i| out[i] = f32ToBf16(v);
    return out;
}

// Pack RGB image into Gemma 3-VL SigLIP F32 patches [grid*grid, 3*P*P] in raster order.
pub fn packSiglipPatchesF32(a: std.mem.Allocator, rgb: RgbImage, patch_size: u32) ![]f32 {
    if (patch_size == 0) return error.InvalidImage;
    try validateRgbBacking(rgb);
    const gh = rgb.height / patch_size;
    const gw = rgb.width / patch_size;
    if (gh == 0 or gw == 0) return error.InvalidImage;
    const p2 = std.math.mul(usize, @as(usize, patch_size), patch_size) catch return error.InvalidImage;
    const k_dim = std.math.mul(usize, 3, p2) catch return error.InvalidImage;
    const out_len = std.math.mul(usize, @as(usize, gh) * gw, k_dim) catch return error.InvalidImage;
    const out = try a.alloc(f32, out_len);
    var p_idx: usize = 0;
    for (0..gh) |py| {
        for (0..gw) |px| {
            const dst = out[p_idx * k_dim ..][0..k_dim];
            for (0..patch_size) |dy| {
                const y = py * patch_size + dy;
                for (0..patch_size) |dx| {
                    const x = px * patch_size + dx;
                    const src_off = (y * rgb.width + x) * 3;
                    const sp = dy * patch_size + dx;
                    for (0..3) |c| {
                        dst[c * p2 + sp] = (@as(f32, @floatFromInt(rgb.pixels[src_off + c])) / 255.0 - 0.5) / 0.5;
                    }
                }
            }
            p_idx += 1;
        }
    }
    return out;
}

test "image_resize: Qwen resize uses ties to even" {
    try std.testing.expectEqual([2]u32{ 384, 384 }, smartResizeQwen(400, 400, 32, 65536, 16777216));
    try std.testing.expectEqual([2]u32{ 704, 1280 }, smartResizeQwen(720, 1280, 32, 65536, 16777216));
    try std.testing.expectEqual([2]u32{ 64, 1600 }, smartResizeQwen(80, 1600, 32, 65536, 16777216));
    try std.testing.expectEqual([2]u32{ 128, 608 }, smartResizeQwen(112, 600, 32, 65536, 16777216));
}

test "image_resize: Qwen resize keeps extreme aspect ratios within max_pixels" {
    const max: u64 = 1 << 20;
    for ([_][2]u32{ .{ 1, 1 << 26 }, .{ 1 << 26, 1 }, .{ 1, 100000 }, .{ 70000, 3 } }) |hw| {
        const out = smartResizeQwen(hw[0], hw[1], 32, 65536, max);
        try std.testing.expect(@as(u64, out[0]) * out[1] <= max);
        try std.testing.expect(out[0] >= 32 and out[1] >= 32 and out[0] % 32 == 0 and out[1] % 32 == 0);
    }
    try std.testing.expectEqual([2]u32{ 32, 32768 }, smartResizeQwen(1, 1 << 26, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 32768, 32 }, smartResizeQwen(1 << 26, 1, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 64, 14464 }, smartResizeQwen(200, 40000, 32, 65536, max));
    try std.testing.expectEqual([2]u32{ 32, 32 }, smartResizeQwen(1, 1, 32, 0, 100));
}
