//! Glm5NextImageProcessor (GLM-5.3-Flash, GLM-5.4): an image keeps its proportions, black fills the grid.
const std = @import("std");
const picture = @import("picture.zig");

pub const patch = 14;
pub const merge = 2;
pub const temporal = 2;
/// A patch's values: channel by frame by row by column.
pub const patch_width = 3 * temporal * patch * patch;

pub const Geometry = struct { target_h: u32, target_w: u32, content_h: u32, content_w: u32 };

fn alignUp(v: u64, f: u64) u64 {
    return (v + f - 1) / f * f;
}

/// A canvas's pixels over both frames.
fn area(h: u64, w: u64) error{Oversized}!u64 {
    return std.math.mul(u64, temporal * h, w) catch error.Oversized;
}

pub const Error = error{ Invalid, Oversized, ImageTooSmall };

/// smart_resize and _resize_geometry: the padded canvas under `max_tokens` (at least `min_tokens`), the content size.
pub fn geometry(h: u32, w: u32, min_tokens: u32, max_tokens: u32) Error!Geometry {
    if (h == 0 or w == 0) return error.Invalid;
    const factor: u64 = patch * merge;
    const frames: u64 = temporal;
    const per_token = frames * factor * factor;
    const min_px = @as(u64, min_tokens) * per_token;
    const max_px = @as(u64, max_tokens) * per_token;
    if (min_tokens == 0 or max_tokens < min_tokens) return error.ImageTooSmall;
    const H: u64 = h;
    const W: u64 = w;
    var ah = alignUp(H, factor);
    var aw = alignUp(W, factor);
    var pixels = try area(ah, aw);
    if (pixels < min_px) {
        const scale = @sqrt(@as(f64, @floatFromInt(min_px)) / @as(f64, @floatFromInt(frames * H * W)));
        ah = alignUp(@max(1, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(H)) * scale)))), factor);
        aw = alignUp(@max(1, @as(u64, @intFromFloat(@ceil(@as(f64, @floatFromInt(W)) * scale)))), factor);
        pixels = try area(ah, aw);
    }
    if (pixels > max_px) { // the tallest content that fits, by bisection on its height
        if (max_px < frames * factor * factor) return error.ImageTooSmall;
        var best: [2]u64 = .{ factor, factor };
        var low: i64 = 1;
        var high: i64 = @intCast(H);
        while (low <= high) {
            const ch: u64 = @intCast(@divFloor(low + high, 2));
            const cw: u64 = @max(1, W * ch / H); // math.floor(width * content_h / height)
            const cand: [2]u64 = .{ alignUp(ch, factor), alignUp(cw, factor) };
            if (frames * cand[0] * cand[1] <= max_px) {
                best = cand;
                low = @as(i64, @intCast(ch)) + 1;
            } else high = @as(i64, @intCast(ch)) - 1;
        }
        ah = best[0];
        aw = best[1];
    }
    var scale = @min(@as(f64, @floatFromInt(ah)) / @as(f64, @floatFromInt(H)), @as(f64, @floatFromInt(aw)) / @as(f64, @floatFromInt(W)));
    if (frames * H * W >= min_px) scale = @min(1.0, scale);
    const chf: u64 = @intFromFloat(@floor(@as(f64, @floatFromInt(H)) * scale));
    const cwf: u64 = @intFromFloat(@floor(@as(f64, @floatFromInt(W)) * scale));
    const target_h = std.math.cast(u32, ah) orelse return error.Oversized;
    const target_w = std.math.cast(u32, aw) orelse return error.Oversized;
    return .{ .target_h = target_h, .target_w = target_w, .content_h = @intCast(@max(1, @min(ah, chf))), .content_w = @intCast(@max(1, @min(aw, cwf))) };
}

/// `content` at `g`'s top left, black past it, through `lut`, cut into 2x2 windows of 14x14 patches, row-major.
pub fn patchify(gpa: std.mem.Allocator, content: picture.Rgb, g: Geometry, lut: *const picture.normalize.Table) std.mem.Allocator.Error![]f32 {
    const gh = g.target_h / patch;
    const gw = g.target_w / patch;
    const out = try gpa.alloc(f32, @as(usize, gh) * gw * patch_width);
    var row: usize = 0;
    for (0..gh / merge) |wy| for (0..gw / merge) |wx| for (0..merge) |my| for (0..merge) |mx| {
        const py0 = (wy * merge + my) * patch;
        const px0 = (wx * merge + mx) * patch;
        const dst = out[row * patch_width ..][0..patch_width];
        for (0..3) |ch| for (0..temporal) |t| for (0..patch) |dy| for (0..patch) |dx| {
            const y = py0 + dy;
            const x = px0 + dx;
            const v: u8 = if (y < content.height and x < content.width) content.pixels[(y * content.width + x) * 3 + ch] else 0;
            dst[((ch * temporal + t) * patch + dy) * patch + dx] = lut[ch][v];
        };
        row += 1;
    };
    return out;
}

/// What differs from one build to the next: the resampler, the arithmetic of a value, and the token budget.
pub const How = struct { resize: picture.resample.Kind, values: picture.normalize.Mode, mean: [3]f32, std: [3]f32, min_tokens: u32, max_tokens: u32 };

/// `img` sized for `how`'s budget, resized, padded and cut; the hash covers `bytes_hash` and the grid.
pub fn prepare(gpa: std.mem.Allocator, img: picture.Rgb, bytes_hash: u64, how: How) (Error || std.mem.Allocator.Error)!picture.patches.Prepared {
    const h = std.math.cast(u32, img.height) orelse return error.Oversized;
    const w = std.math.cast(u32, img.width) orelse return error.Oversized;
    const g = try geometry(h, w, @min(how.min_tokens, how.max_tokens), how.max_tokens);
    const resized = try picture.resample.resize(gpa, how.resize, .of(img.pixels, img.width, img.height), g.content_w, g.content_h);
    defer gpa.free(resized);
    const lut = picture.normalize.table(how.values, 1.0 / 255.0, how.mean, how.std);
    const pixels = try patchify(gpa, .{ .width = g.content_w, .height = g.content_h, .pixels = resized }, g, &lut);
    const grid = [2]u32{ g.target_h / patch, g.target_w / patch };
    return .{ .pixels = pixels, .gh = grid[0], .gw = grid[1], .tokens = grid[0] * grid[1] / (merge * merge), .hash = picture.identity.withGrid(bytes_hash, grid) };
}

test {
    _ = @import("glm5_next_test.zig");
}
