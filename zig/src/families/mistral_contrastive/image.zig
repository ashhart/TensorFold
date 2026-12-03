//! Image preprocessing: keep_ratio / squash / center_crop, separable INTER_AREA + bilinear, CLIP norm, patches.
const std = @import("std");
const api = @import("engine_api");
const cfg = @import("config.zig");
const picture = @import("../../core/picture/picture.zig");

pub const Transform = cfg.Transform;
pub const image_target: u32 = 448;
pub const video_target: u32 = 224;
pub const patch_size: u32 = 14;
pub const merge_size: u32 = 2;
pub const grid_unit: u32 = patch_size * merge_size;
pub const mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
pub const inv_std = [3]f32{ 1.0 / 0.26862954, 1.0 / 0.26130258, 1.0 / 0.27577711 };

pub fn explain(err: anyerror) ?[]const u8 {
    return picture.decoderProblem(err);
}

/// Round longest side to `max_size`, then round each side UP to a multiple of `grid_unit` (28).
pub fn keepRatioSize(src_h: u32, src_w: u32, max_size: u32) [2]u32 {
    const scale = @as(f64, @floatFromInt(max_size)) / @as(f64, @floatFromInt(@max(src_h, src_w)));
    const rh = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_h)) * scale))), 1);
    const rw = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_w)) * scale))), 1);
    return .{ ((rh - 1) / grid_unit + 1) * grid_unit, ((rw - 1) / grid_unit + 1) * grid_unit };
}

/// Resize shortest side to `size` keeping aspect ratio, clamped to at least `size` before center crop.
pub fn centerCropResizeSize(src_h: u32, src_w: u32, size: u32) [2]u32 {
    const scale = @as(f64, @floatFromInt(size)) / @as(f64, @floatFromInt(@min(src_h, src_w)));
    const rh = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_h)) * scale))), size);
    const rw = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_w)) * scale))), size);
    return .{ rh, rw };
}

/// Separable resize (OpenCV INTER_AREA downscale, bilinear upscale per axis) with CLIP-normalized CHW output.
pub fn resizeChwNormalized(a: std.mem.Allocator, rgb: []const u8, src_w: u32, src_h: u32, stride: usize, dst_w: u32, dst_h: u32) ![]f32 {
    const plane = @as(usize, dst_h) * dst_w;
    const chw = try a.alloc(f32, 3 * plane);
    errdefer a.free(chw);
    if (src_w == dst_w and src_h == dst_h) {
        for (0..dst_h) |y| {
            const row = rgb[y * stride ..][0 .. @as(usize, dst_w) * 3];
            for (0..dst_w) |x| {
                inline for (0..3) |c| {
                    const v = @as(f32, @floatFromInt(row[x * 3 + c])) / 255.0;
                    chw[c * plane + y * dst_w + x] = (v - mean[c]) * inv_std[c];
                }
            }
        }
        return chw;
    }

    const horiz = try a.alloc(f32, @as(usize, src_h) * dst_w * 3);
    defer a.free(horiz);
    const sx: f64 = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(dst_w));
    const sy: f64 = @as(f64, @floatFromInt(src_h)) / @as(f64, @floatFromInt(dst_h));

    if (src_w == dst_w) {
        for (0..src_h) |y| {
            const srow = rgb[y * stride ..];
            const hrow = horiz[y * dst_w * 3 ..][0 .. @as(usize, dst_w) * 3];
            for (0..@as(usize, dst_w) * 3) |k| hrow[k] = @as(f32, @floatFromInt(srow[k])) / 255.0;
        }
    } else if (sx >= 1.0) {
        const inv_x: f32 = @floatCast(1.0 / (255.0 * sx));
        for (0..src_h) |y| {
            const srow = rgb[y * stride ..];
            const hrow = horiz[y * dst_w * 3 ..][0 .. @as(usize, dst_w) * 3];
            for (0..dst_w) |dx| {
                const sx0 = @as(f64, @floatFromInt(dx)) * sx;
                const sx1 = sx0 + sx;
                const x0: usize = @intFromFloat(@floor(sx0));
                const x1: usize = @min(@as(usize, @intFromFloat(@ceil(sx1))), src_w);
                var acc = [3]f32{ 0, 0, 0 };
                for (x0..x1) |x| {
                    const wx: f32 = @floatCast(@min(@as(f64, @floatFromInt(x + 1)), sx1) - @max(@as(f64, @floatFromInt(x)), sx0));
                    if (wx <= 0) continue;
                    inline for (0..3) |c| acc[c] += wx * @as(f32, @floatFromInt(srow[x * 3 + c]));
                }
                inline for (0..3) |c| hrow[dx * 3 + c] = acc[c] * inv_x;
            }
        }
    } else {
        for (0..src_h) |y| {
            const srow = rgb[y * stride ..];
            const hrow = horiz[y * dst_w * 3 ..][0 .. @as(usize, dst_w) * 3];
            for (0..dst_w) |dx| {
                const fx = std.math.clamp((@as(f64, @floatFromInt(dx)) + 0.5) * sx - 0.5, 0.0, @as(f64, @floatFromInt(src_w - 1)));
                const x0: usize = @intFromFloat(@floor(fx));
                const x1: usize = @min(x0 + 1, src_w - 1);
                const wx = fx - @as(f64, @floatFromInt(x0));
                inline for (0..3) |c| {
                    const p0 = @as(f64, @floatFromInt(srow[x0 * 3 + c])) / 255.0;
                    const p1 = @as(f64, @floatFromInt(srow[x1 * 3 + c])) / 255.0;
                    hrow[dx * 3 + c] = @floatCast(p0 + (p1 - p0) * wx);
                }
            }
        }
    }

    const hstride = @as(usize, dst_w) * 3;
    if (src_h == dst_h) {
        for (0..dst_h) |dy| {
            const hrow = horiz[dy * hstride ..];
            for (0..dst_w) |dx| {
                inline for (0..3) |c| chw[c * plane + dy * dst_w + dx] = (hrow[dx * 3 + c] - mean[c]) * inv_std[c];
            }
        }
    } else if (sy >= 1.0) {
        const inv_y: f32 = @floatCast(1.0 / sy);
        for (0..dst_h) |dy| {
            const sy0 = @as(f64, @floatFromInt(dy)) * sy;
            const sy1 = sy0 + sy;
            const y0: usize = @intFromFloat(@floor(sy0));
            const y1: usize = @min(@as(usize, @intFromFloat(@ceil(sy1))), src_h);
            for (0..dst_w) |dx| inline for (0..3) |c| {
                chw[c * plane + dy * dst_w + dx] = 0;
            };
            for (y0..y1) |y| {
                const wy: f32 = @floatCast(@min(@as(f64, @floatFromInt(y + 1)), sy1) - @max(@as(f64, @floatFromInt(y)), sy0));
                if (wy <= 0) continue;
                const hrow = horiz[y * hstride ..];
                for (0..dst_w) |dx| inline for (0..3) |c| {
                    chw[c * plane + dy * dst_w + dx] += wy * hrow[dx * 3 + c];
                };
            }
            for (0..dst_w) |dx| inline for (0..3) |c| {
                const v = chw[c * plane + dy * dst_w + dx] * inv_y;
                chw[c * plane + dy * dst_w + dx] = (v - mean[c]) * inv_std[c];
            };
        }
    } else {
        for (0..dst_h) |dy| {
            const fy = std.math.clamp((@as(f64, @floatFromInt(dy)) + 0.5) * sy - 0.5, 0.0, @as(f64, @floatFromInt(src_h - 1)));
            const y0: usize = @intFromFloat(@floor(fy));
            const y1: usize = @min(y0 + 1, src_h - 1);
            const wy = fy - @as(f64, @floatFromInt(y0));
            const r0 = horiz[y0 * hstride ..];
            const r1 = horiz[y1 * hstride ..];
            for (0..dst_w) |dx| inline for (0..3) |c| {
                const p0: f64 = r0[dx * 3 + c];
                const p1: f64 = r1[dx * 3 + c];
                const v: f32 = @floatCast(p0 + (p1 - p0) * wy);
                chw[c * plane + dy * dst_w + dx] = (v - mean[c]) * inv_std[c];
            };
        }
    }
    return chw;
}

/// Match torchvision.transforms.functional.center_crop rounding (half-to-even).
fn centerOffset(full: u32, crop: u32) u32 {
    const diff = full - crop;
    return diff / 2 + ((diff & 1) & ((diff / 2) & 1));
}

pub fn centerCropChw(a: std.mem.Allocator, chw: []const f32, src_h: u32, src_w: u32, crop_h: u32, crop_w: u32) ![]f32 {
    if (crop_h == 0 or crop_w == 0 or src_h < crop_h or src_w < crop_w) return error.Invalid;
    const top = centerOffset(src_h, crop_h);
    const left = centerOffset(src_w, crop_w);
    const src_plane: usize = @as(usize, src_h) * src_w;
    const dst_plane: usize = @as(usize, crop_h) * crop_w;
    const out = try a.alloc(f32, 3 * dst_plane);
    for (0..3) |c| {
        for (0..crop_h) |y| {
            const src_row = chw[c * src_plane + (top + y) * src_w + left ..][0..crop_w];
            @memcpy(out[c * dst_plane + y * crop_w ..][0..crop_w], src_row);
        }
    }
    return out;
}

/// Pack CLIP-normalized CHW [3, dst_h, dst_w] into patch rows [gh * gw, 588] matching patch_conv [out, 3, 14, 14].
pub fn packPatches(a: std.mem.Allocator, chw: []const f32, dst_h: u32, dst_w: u32) ![]f32 {
    const gh = dst_h / patch_size;
    const gw = dst_w / patch_size;
    const plane: usize = @as(usize, dst_h) * dst_w;
    const cols: usize = 3 * patch_size * patch_size;
    const out = try a.alloc(f32, @as(usize, gh) * gw * cols);
    for (0..gh) |pr| {
        for (0..gw) |pc| {
            const dst = out[(pr * gw + pc) * cols ..][0..cols];
            for (0..3) |c| {
                for (0..patch_size) |py| {
                    const src_y = pr * patch_size + py;
                    const src_x = pc * patch_size;
                    const src_row = chw[c * plane + src_y * dst_w + src_x ..][0..patch_size];
                    @memcpy(dst[c * patch_size * patch_size + py * patch_size ..][0..patch_size], src_row);
                }
            }
        }
    }
    return out;
}

pub fn prepareRgbSliceWith(a: std.mem.Allocator, rgb: []const u8, src_w: u32, src_h: u32, stride: usize, target_size: u32, transform: Transform) !struct { patches: []f32, gh: u32, gw: u32, tokens: u32 } {
    if (src_w == 0 or src_h == 0 or target_size == 0) return error.Invalid;
    if (transform != .keep_ratio and target_size % grid_unit != 0) return error.InvalidVisionGrid;

    var dst_h: u32 = undefined;
    var dst_w: u32 = undefined;
    var chw: []f32 = undefined;
    switch (transform) {
        .keep_ratio => {
            const size = keepRatioSize(src_h, src_w, target_size);
            dst_h = size[0];
            dst_w = size[1];
            chw = try resizeChwNormalized(a, rgb, src_w, src_h, stride, dst_w, dst_h);
        },
        .squash => {
            dst_h = target_size;
            dst_w = target_size;
            chw = try resizeChwNormalized(a, rgb, src_w, src_h, stride, dst_w, dst_h);
        },
        .center_crop => {
            const resized = centerCropResizeSize(src_h, src_w, target_size);
            dst_h = target_size;
            dst_w = target_size;
            const full = try resizeChwNormalized(a, rgb, src_w, src_h, stride, resized[1], resized[0]);
            if (resized[0] == target_size and resized[1] == target_size) {
                chw = full;
            } else {
                defer a.free(full);
                chw = try centerCropChw(a, full, resized[0], resized[1], target_size, target_size);
            }
        },
    }
    defer a.free(chw);
    const patches = try packPatches(a, chw, dst_h, dst_w);
    const gh = dst_h / patch_size;
    const gw = dst_w / patch_size;
    return .{ .patches = patches, .gh = gh, .gw = gw, .tokens = (gh / merge_size) * (gw / merge_size) };
}

pub fn prepareRgbSlice(a: std.mem.Allocator, rgb: []const u8, src_w: u32, src_h: u32, stride: usize, max_size: u32) !struct { patches: []f32, gh: u32, gw: u32, tokens: u32 } {
    return prepareRgbSliceWith(a, rgb, src_w, src_h, stride, max_size, .keep_ratio);
}

pub fn prepareWith(io: std.Io, a: std.mem.Allocator, bytes: []const u8, target_size: u32, transform: Transform) !api.PreparedImage {
    var rgb = try picture.decode(io, a, bytes);
    defer rgb.deinit(a);
    const p = try prepareRgbSliceWith(a, rgb.pixels, @intCast(rgb.width), @intCast(rgb.height), rgb.width * 3, target_size, transform);
    return .{
        .pixels = p.patches,
        .gh = p.gh,
        .gw = p.gw,
        .tokens = p.tokens,
        .hash = std.hash.Wyhash.hash(0, bytes),
    };
}

pub fn prepare(io: std.Io, a: std.mem.Allocator, bytes: []const u8) !api.PreparedImage {
    return prepareWith(io, a, bytes, image_target, .keep_ratio);
}

test "keepRatioSize matches HF round-up to multiple of 28" {
    try std.testing.expectEqual([2]u32{ 336, 448 }, keepRatioSize(480, 640, 448));
    try std.testing.expectEqual([2]u32{ 448, 280 }, keepRatioSize(500, 300, 448));
    try std.testing.expectEqual([2]u32{ 448, 448 }, keepRatioSize(448, 448, 448));
    try std.testing.expectEqual([2]u32{ 168, 224 }, keepRatioSize(240, 320, 224));
    try std.testing.expectEqual([2]u32{ 168, 672 }, keepRatioSize(200, 900, 672));
}

test "mistral_contrastive image transforms support squash and center_crop" {
    const a = std.testing.allocator;
    const src_w: u32 = 56;
    const src_h: u32 = 14;
    var rect = try a.alloc(u8, src_w * src_h * 3);
    defer a.free(rect);
    for (0..src_h) |y| {
        for (0..src_w) |x| {
            const center = x >= 14 and x < 42;
            const c: u8 = if (center) 255 else 0;
            const idx = (y * src_w + x) * 3;
            rect[idx] = c;
            rect[idx + 1] = c;
            rect[idx + 2] = c;
        }
    }
    const sq = try prepareRgbSliceWith(a, rect, src_w, src_h, src_w * 3, 28, .squash);
    defer a.free(sq.patches);
    try std.testing.expectEqual(@as(u32, 2), sq.gh);
    try std.testing.expectEqual(@as(u32, 2), sq.gw);
    try std.testing.expectEqual(@as(u32, 1), sq.tokens);

    const cc = try prepareRgbSliceWith(a, rect, src_w, src_h, src_w * 3, 28, .center_crop);
    defer a.free(cc.patches);
    try std.testing.expectEqual(@as(u32, 2), cc.gh);
    try std.testing.expectEqual(@as(u32, 2), cc.gw);
    // All 4 patches come from the white center [28, 28] after 2x upscale -> positive normalized pixels.
    try std.testing.expect(cc.patches[0] > 1.0);
    try std.testing.expectError(error.InvalidVisionGrid, prepareRgbSliceWith(a, rect, src_w, src_h, src_w * 3, 30, .squash));
}
