//! Image preprocessing: decode, keep_ratio round-up to 28, separable INTER_AREA, CLIP norm, patch pack.
const std = @import("std");
const api = @import("engine_api");
const picture = @import("../../core/picture/picture.zig");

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

/// Exact OpenCV INTER_AREA downscale (separable 2-pass) with bilinear upscale fallback, CLIP-normalized CHW.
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
    const sx: f64 = @as(f64, @floatFromInt(src_w)) / @as(f64, @floatFromInt(dst_w));
    const sy: f64 = @as(f64, @floatFromInt(src_h)) / @as(f64, @floatFromInt(dst_h));
    if (sx >= 1.0 and sy >= 1.0) {
        // Horizontal area pass: uint8 [src_h, src_w, 3] -> f32 [src_h, dst_w * 3] scaled by 1/(255*sx).
        const horiz = try a.alloc(f32, @as(usize, src_h) * dst_w * 3);
        defer a.free(horiz);
        const ix0s = try a.alloc(u32, dst_w);
        defer a.free(ix0s);
        const ix1s = try a.alloc(u32, dst_w);
        defer a.free(ix1s);
        const inv_x: f32 = @floatCast(1.0 / (255.0 * sx));
        for (0..dst_w) |dx| {
            const sx0 = @as(f64, @floatFromInt(dx)) * sx;
            const sx1 = sx0 + sx;
            ix0s[dx] = @intFromFloat(@floor(sx0));
            ix1s[dx] = @min(@as(u32, @intFromFloat(@ceil(sx1))), src_w);
        }
        for (0..src_h) |y| {
            const srow = rgb[y * stride ..];
            const hrow = horiz[y * dst_w * 3 ..][0 .. @as(usize, dst_w) * 3];
            for (0..dst_w) |dx| {
                const sx0 = @as(f64, @floatFromInt(dx)) * sx;
                const sx1 = sx0 + sx;
                const x0 = ix0s[dx];
                const x1 = ix1s[dx];
                var acc = [3]f32{ 0, 0, 0 };
                for (x0..x1) |x| {
                    const wx: f32 = @floatCast(@min(@as(f64, @floatFromInt(x + 1)), sx1) - @max(@as(f64, @floatFromInt(x)), sx0));
                    if (wx <= 0) continue;
                    inline for (0..3) |c| acc[c] += wx * @as(f32, @floatFromInt(srow[x * 3 + c]));
                }
                inline for (0..3) |c| hrow[dx * 3 + c] = acc[c] * inv_x;
            }
        }
        // Vertical area pass + CLIP norm -> CHW [3, dst_h, dst_w].
        const inv_y: f32 = @floatCast(1.0 / sy);
        const hstride = @as(usize, dst_w) * 3;
        for (0..dst_h) |dy| {
            const sy0 = @as(f64, @floatFromInt(dy)) * sy;
            const sy1 = sy0 + sy;
            const y0: usize = @intFromFloat(@floor(sy0));
            const y1: usize = @min(@as(usize, @intFromFloat(@ceil(sy1))), src_h);
            for (0..dst_w) |dx| {
                inline for (0..3) |c| chw[c * plane + dy * dst_w + dx] = 0;
            }
            for (y0..y1) |y| {
                const wy: f32 = @floatCast(@min(@as(f64, @floatFromInt(y + 1)), sy1) - @max(@as(f64, @floatFromInt(y)), sy0));
                if (wy <= 0) continue;
                const hrow = horiz[y * hstride ..];
                for (0..dst_w) |dx| {
                    inline for (0..3) |c| chw[c * plane + dy * dst_w + dx] += wy * hrow[dx * 3 + c];
                }
            }
            for (0..dst_w) |dx| {
                inline for (0..3) |c| {
                    const v = chw[c * plane + dy * dst_w + dx] * inv_y;
                    chw[c * plane + dy * dst_w + dx] = (v - mean[c]) * inv_std[c];
                }
            }
        }
        return chw;
    }
    // Upscale bilinear fallback when source is smaller than target dimension.
    for (0..dst_h) |dy| {
        const fy = std.math.clamp((@as(f64, @floatFromInt(dy)) + 0.5) * sy - 0.5, 0.0, @as(f64, @floatFromInt(src_h - 1)));
        const y0: usize = @intFromFloat(@floor(fy));
        const y1: usize = @min(y0 + 1, src_h - 1);
        const wy = fy - @as(f64, @floatFromInt(y0));
        for (0..dst_w) |dx| {
            const fx = std.math.clamp((@as(f64, @floatFromInt(dx)) + 0.5) * sx - 0.5, 0.0, @as(f64, @floatFromInt(src_w - 1)));
            const x0: usize = @intFromFloat(@floor(fx));
            const x1: usize = @min(x0 + 1, src_w - 1);
            const wx = fx - @as(f64, @floatFromInt(x0));
            inline for (0..3) |c| {
                const p00 = @as(f64, @floatFromInt(rgb[y0 * stride + x0 * 3 + c])) / 255.0;
                const p01 = @as(f64, @floatFromInt(rgb[y0 * stride + x1 * 3 + c])) / 255.0;
                const p10 = @as(f64, @floatFromInt(rgb[y1 * stride + x0 * 3 + c])) / 255.0;
                const p11 = @as(f64, @floatFromInt(rgb[y1 * stride + x1 * 3 + c])) / 255.0;
                const top = p00 + (p01 - p00) * wx;
                const bot = p10 + (p11 - p10) * wx;
                const val: f32 = @floatCast(top + (bot - top) * wy);
                chw[c * plane + dy * dst_w + dx] = (val - mean[c]) * inv_std[c];
            }
        }
    }
    return chw;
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

pub fn prepareRgbSlice(a: std.mem.Allocator, rgb: []const u8, src_w: u32, src_h: u32, stride: usize, max_size: u32) !struct { patches: []f32, gh: u32, gw: u32, tokens: u32 } {
    if (src_w == 0 or src_h == 0) return error.Invalid;
    const size = keepRatioSize(src_h, src_w, max_size);
    const dst_h = size[0];
    const dst_w = size[1];
    const chw = try resizeChwNormalized(a, rgb, src_w, src_h, stride, dst_w, dst_h);
    defer a.free(chw);
    const patches = try packPatches(a, chw, dst_h, dst_w);
    const gh = dst_h / patch_size;
    const gw = dst_w / patch_size;
    return .{ .patches = patches, .gh = gh, .gw = gw, .tokens = (gh / merge_size) * (gw / merge_size) };
}

pub fn prepare(io: std.Io, a: std.mem.Allocator, bytes: []const u8) !api.PreparedImage {
    var rgb = try picture.decode(io, a, bytes);
    defer rgb.deinit(a);
    const p = try prepareRgbSlice(a, rgb.pixels, @intCast(rgb.width), @intCast(rgb.height), rgb.width * 3, image_target);
    return .{
        .pixels = p.patches,
        .gh = p.gh,
        .gw = p.gw,
        .tokens = p.tokens,
        .hash = std.hash.Wyhash.hash(0, bytes),
    };
}

test "keepRatioSize matches HF round-up to multiple of 28" {
    try std.testing.expectEqual([2]u32{ 336, 448 }, keepRatioSize(480, 640, 448));
    try std.testing.expectEqual([2]u32{ 448, 280 }, keepRatioSize(500, 300, 448));
    try std.testing.expectEqual([2]u32{ 448, 448 }, keepRatioSize(448, 448, 448));
    try std.testing.expectEqual([2]u32{ 168, 224 }, keepRatioSize(240, 320, 224));
    try std.testing.expectEqual([2]u32{ 168, 672 }, keepRatioSize(200, 900, 672));
}
