//! torchvision's processor backend, bit for bit: transformers 5.19's Lfm3VlImageProcessor and Qwen2VLImageProcessor.
const std = @import("std");
const patches = @import("patches.zig");
const picture = @import("picture.zig");

/// LiquidAI/LFM3-VL-2B (c823fade)'s processor: Qwen-VL geometry at patch 16, torchvision's resize, fused mean and std.
const lfm3_vl: patches.Patches = .{
    .patch = 16,
    .temporal = 2,
    .merge = 2,
    .min_pixels = 65536,
    .max_pixels = 16777216,
    .rescale = 0.00392156862745098,
    .mean = @splat(0.5),
    .std = @splat(0.5),
    .resize = .torch,
    .fused = true,
};

/// (x * 7 + y * 13 + 50 c + (x y) mod 31 + seed) mod 256 at (y, x, channel c).
fn synth(a: std.mem.Allocator, h: usize, w: usize, seed: usize) ![]u8 {
    const out = try a.alloc(u8, h * w * 3);
    for (0..h) |y| for (0..w) |x| for (0..3) |c| {
        out[(y * w + x) * 3 + c] = @intCast((x * 7 + y * 13 + c * 50 + (x * y) % 31 + seed) % 256);
    };
    return out;
}

fn hash(pixels: []const f32) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(pixels), &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

// sha256 of pixel_values (f32 LE) and grid, transformers 5.19.0, torchvision 0.29.0; Qwen3.8's processor: the same
const cases = [_]struct { h: usize, w: usize, seed: usize, gh: u32, gw: u32, sha: []const u8 }{
    .{ .h = 217, .w = 300, .seed = 0, .gh = 14, .gw = 20, .sha = "53153c22eb4e065031bbdf4de0f038db37ef736a880e3438ac8e0d73f82dcea8" },
    .{ .h = 37, .w = 1000, .seed = 1, .gh = 4, .gw = 84, .sha = "ffeed836281b997e9f12e222714e9081d9baf8f24475e7be30038b3ca891dd9f" },
    .{ .h = 900, .w = 1280, .seed = 2, .gh = 56, .gw = 80, .sha = "7d2383e43dcd3442701d51525b550d484b56031cd8402013e36f68b440f88157" },
    .{ .h = 513, .w = 511, .seed = 3, .gh = 32, .gw = 32, .sha = "4b38bb33b85d99c5b8ba13bd9501488a10d1a53c7b6a6ff706b5ed6ae45173c5" },
    .{ .h = 2000, .w = 3000, .seed = 4, .gh = 124, .gw = 188, .sha = "10552216c2e4048734407caa729748e22666f297132e2dcd80ad4b0b62da093c" },
};

test "torchvision's resize and fused normalization give the processor's pixel_values, bit for bit" {
    const a = std.testing.allocator;
    for (cases) |k| {
        const px = try synth(a, k.h, k.w, k.seed);
        defer a.free(px);
        const p = try patches.prepareRgb(a, .{ .width = k.w, .height = k.h, .pixels = px }, 0, lfm3_vl, 1 << 20);
        defer a.free(p.pixels);
        try std.testing.expectEqual([2]u32{ k.gh, k.gw }, [2]u32{ p.gh, p.gw });
        try std.testing.expectEqualStrings(k.sha, &hash(p.pixels));
    }
}

test "Pillow's resize or the unfused normalization each miss the processor's bits" {
    const a = std.testing.allocator;
    const px = try synth(a, 217, 300, 0);
    defer a.free(px);
    for ([_]patches.Patches{ blk: {
        var p = lfm3_vl;
        p.resize = .pillow;
        break :blk p;
    }, blk: {
        var p = lfm3_vl;
        p.fused = false;
        break :blk p;
    } }) |settings| {
        const p = try patches.prepareRgb(a, .{ .width = 300, .height = 217, .pixels = px }, 0, settings, 1 << 20);
        defer a.free(p.pixels);
        try std.testing.expect(!std.mem.eql(u8, cases[0].sha, &hash(p.pixels)));
    }
}

/// The scalar normalization `patchify` computed a value at a time before its table.
fn patchifyReference(gpa: std.mem.Allocator, img: picture.Rgb, p: patches.Patches) ![]f32 {
    const gh = img.height / p.patch;
    const gw = img.width / p.patch;
    const out = try gpa.alloc(f32, gh * gw * p.width());
    var at: usize = 0;
    for (0..gh / p.merge) |block_y| for (0..gw / p.merge) |block_x| {
        for (0..p.merge) |merge_y| for (0..p.merge) |merge_x| {
            const top = (block_y * p.merge + merge_y) * p.patch;
            const left = (block_x * p.merge + merge_x) * p.patch;
            for (0..3) |channel| for (0..p.temporal) |_| {
                for (0..p.patch) |y| for (0..p.patch) |x| {
                    const v = img.pixels[((top + y) * img.width + left + x) * 3 + channel];
                    out[at] = if (p.fused) blk: {
                        const bias: f32 = @floatCast(@as(f64, p.mean[channel]) / p.rescale);
                        const divisor: f32 = @floatCast(@as(f64, p.std[channel]) / p.rescale);
                        const centered: f32 = @as(f32, @floatFromInt(v)) - bias;
                        break :blk centered / divisor;
                    } else blk: {
                        const scaled: f32 = @floatCast(@as(f64, @floatFromInt(v)) * p.rescale);
                        const centered: f32 = scaled - p.mean[channel];
                        break :blk centered / p.std[channel];
                    };
                    at += 1;
                };
            };
        };
    };
    return out;
}

test "every u8, fused and unfused: the table's patches are the scalar expression's bits" {
    const a = std.testing.allocator;
    const qwen: patches.Patches = .{
        .patch = 14,
        .temporal = 2,
        .merge = 2,
        .min_pixels = 4 * 28 * 28,
        .max_pixels = 16384 * 28 * 28,
        .rescale = 0.00392156862745098,
        .mean = .{ 0.48145466, 0.4578275, 0.40821073 },
        .std = .{ 0.26862954, 0.26130258, 0.27577711 },
    };
    // 0..255 once a channel: every value the table holds, at odd widths and heights a factor divides
    const sizes = [_][2]usize{ .{ 56, 84 }, .{ 28, 28 }, .{ 84, 56 }, .{ 64, 96 }, .{ 96, 64 } };
    for ([_]patches.Patches{ qwen, blk: {
        var p = qwen;
        p.fused = true;
        break :blk p;
    }, lfm3_vl }) |p| {
        for (sizes) |wh| {
            const w, const h = wh;
            if (w % p.patch != 0 or h % p.patch != 0 or (w / p.patch) % p.merge != 0 or (h / p.patch) % p.merge != 0) continue;
            const px = try a.alloc(u8, w * h * 3);
            defer a.free(px);
            // 23 is odd, so each channel's pixels are a permutation of all 256 u8 values the table holds
            for (0..h * w) |pixel| for (0..3) |channel| {
                px[pixel * 3 + channel] = @intCast((23 * pixel + 7 * channel) & 0xff);
            };
            var seen: [3][256]bool = undefined;
            for (&seen) |*row| @memset(row, false);
            for (0..h * w) |pixel| for (0..3) |channel| {
                seen[channel][px[pixel * 3 + channel]] = true;
            };
            for (seen) |row| for (row) |hit| try std.testing.expect(hit);
            const img: picture.Rgb = .{ .width = w, .height = h, .pixels = px };
            const got = try patches.patchify(a, img, p);
            defer a.free(got);
            const want = try patchifyReference(a, img, p);
            defer a.free(want);
            try std.testing.expectEqual(want.len, got.len);
            try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
            // a planted one-ULP change must fail the comparison the test above trusts
            if (want.len > 0) {
                const at = want.len / 2;
                want[at] = @bitCast(@as(u32, @bitCast(want[at])) + 1);
                try std.testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got)));
            }
        }
    }
}
