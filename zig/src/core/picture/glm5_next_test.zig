//! glm5_next.zig against the release processor's own smart_resize and resize (transformers), and its padding.
const std = @import("std");
const picture = @import("picture.zig");
const next = @import("glm5_next.zig");
const t = std.testing;

test "GLM5-Next: the canvas and the content are the release processor's, off the 28-pixel grid, in thin strips and at a budget" {
    // width, height, most tokens: canvas width and height, content width and height
    const cells = [_][7]u32{
        .{ 640, 480, 8000, 644, 504, 640, 480 },
        .{ 800, 600, 8000, 812, 616, 800, 600 },
        .{ 1024, 768, 8000, 1036, 784, 1024, 768 },
        .{ 1010, 700, 8000, 1036, 700, 1010, 700 },
        .{ 448, 448, 8000, 448, 448, 448, 448 },
        .{ 800, 40, 8000, 812, 56, 800, 40 },
        .{ 41, 1200, 8000, 56, 1204, 41, 1200 },
        .{ 28, 28, 8000, 112, 112, 112, 112 },
        .{ 64, 64, 8000, 112, 112, 112, 112 },
        .{ 20, 15, 8000, 140, 112, 140, 105 },
        .{ 3024, 4032, 8000, 2156, 2884, 2156, 2874 },
        .{ 6000, 4000, 8000, 3052, 2044, 3052, 2034 },
        .{ 4096, 2048, 512, 896, 448, 896, 448 },
        .{ 800, 40, 16, 448, 28, 448, 22 },
    };
    for (cells) |c| try t.expectEqual(next.Geometry{ .target_w = c[3], .target_h = c[4], .content_w = c[5], .content_h = c[6] }, try next.geometry(c[1], c[0], 16, c[2]));
    try t.expectError(error.ImageTooSmall, next.geometry(40, 800, 16, 0));
}

test "GLM5-Next: a side of zero and a canvas past the integers are refused, not a panic" {
    const most = std.math.maxInt(u32);
    try t.expectError(error.Invalid, next.geometry(0, 28, 16, 8000));
    try t.expectError(error.Invalid, next.geometry(28, 0, 16, 8000));
    try t.expectError(error.Invalid, next.geometry(0, 0, 16, 8000));
    try t.expectError(error.Oversized, next.geometry(most, most, 16, 8000)); // its area past 64 bits
    try t.expectError(error.Oversized, next.geometry(1, most, 16, most)); // its width past 32 bits once rounded up
    try t.expectError(error.Oversized, next.geometry(1, 1 << 31, 1 << 31, most)); // and once grown to the least tokens
    const long = try next.geometry(1, most, 16, 8000); // the same strip under a real budget
    try t.expect(long.target_h == 28 and long.target_w <= 8000 * 28 and long.content_w <= long.target_w);
    const none: picture.Rgb = .{ .width = 0, .height = 0, .pixels = &.{} };
    try t.expectError(error.Invalid, next.prepare(t.allocator, none, 1, .{ .resize = .torch, .values = .fused, .mean = @splat(0.5), .std = @splat(0.5), .min_tokens = 16, .max_tokens = 8000 }));
}

test "GLM5-Next: a strip 800 x 40 keeps every pixel, and black fills the canvas to 812 x 56" {
    const a = t.allocator;
    const w = 800;
    const h = 40;
    const pixels = try a.alloc(u8, w * h * 3);
    defer a.free(pixels);
    for (pixels, 0..) |*v, i| v.* = @intCast(1 + i * 7 % 255); // never black
    const mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
    const sd = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };
    for ([_]picture.resample.Kind{ .torch, .pillow }, [_]picture.normalize.Mode{ .fused, .rescale_f32 }) |resize, values| {
        const p = try next.prepare(a, .{ .width = w, .height = h, .pixels = pixels }, 5, .{ .resize = resize, .values = values, .mean = mean, .std = sd, .min_tokens = 16, .max_tokens = 4096 });
        defer a.free(p.pixels);
        try t.expectEqual([3]u32{ 4, 58, 58 }, .{ p.gh, p.gw, p.tokens });
        try t.expectEqual(picture.identity.withGrid(5, .{ 4, 58 }), p.hash);
        const lut = picture.normalize.table(values, 1.0 / 255.0, mean, sd);
        for (0..56) |y| for (0..812) |x| {
            const window = (y / 28) * (812 / 28) + x / 28;
            const row = window * 4 + (y / 14 % 2) * 2 + x / 14 % 2;
            for (0..3) |ch| for (0..2) |frame| {
                const got = p.pixels[row * next.patch_width + ((ch * 2 + frame) * 14 + y % 14) * 14 + x % 14];
                const v: u8 = if (y < h and x < w) pixels[(y * w + x) * 3 + ch] else 0;
                try t.expectEqual(lut[ch][v], got);
            };
        };
    }
}

test "GLM5-Next: geometry follows smart_resize" {
    // the reference dumps' grids: 517x389 pads to 532x392 unscaled; 96x96 grows to 112; 20x15 to the 16-token floor
    try t.expectEqual(next.Geometry{ .target_h = 392, .target_w = 532, .content_h = 389, .content_w = 517 }, try next.geometry(389, 517, 16, 4096));
    try t.expectEqual(next.Geometry{ .target_h = 112, .target_w = 112, .content_h = 112, .content_w = 112 }, try next.geometry(96, 96, 16, 4096));
    const tiny = try next.geometry(15, 20, 16, 4096);
    try t.expectEqual(@as(u32, 8 * 14), tiny.target_h);
    try t.expectEqual(@as(u32, 10 * 14), tiny.target_w);
    // a large image under a small budget: the canvas fits it
    const big = try next.geometry(1500, 2000, 16, 256);
    try t.expect(@as(u64, big.target_h) * big.target_w * 2 <= 256 * 2 * 28 * 28);
    try t.expect(big.content_h <= big.target_h and big.content_w <= big.target_w);
}
