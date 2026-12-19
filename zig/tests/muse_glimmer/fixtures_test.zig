//! Host unit tests verifying Muse Glimmer 1.5 media preprocessing against committed image fixtures.
const std = @import("std");
const mg = @import("muse_glimmer");

const shapes_png = @embedFile("fixtures/shapes.png");

test "prepareImage decodes committed shapes.png fixture with exact 8x16 grid and t=2 packing" {
    const a = std.testing.allocator;
    const vcfg = mg.vision_config.VisionConfig{};
    const prep = try mg.media.prepareImage(std.testing.io, a, &vcfg, shapes_png, 4096);
    defer a.free(prep.pixels);

    try std.testing.expectEqual(@as(u32, 8), prep.gh);
    try std.testing.expectEqual(@as(u32, 16), prep.gw);
    try std.testing.expectEqual(@as(u32, 32), prep.tokens);

    const frame_pw: usize = 3 * @as(usize, vcfg.patch_size) * @as(usize, vcfg.patch_size); // 588
    const expected_len: usize = @as(usize, prep.gh) * @as(usize, prep.gw) * @as(usize, vcfg.patch_temporal) * frame_pw;
    try std.testing.expectEqual(expected_len, prep.pixels.len);

    // Every normalized pixel must be finite and within [-1.05, 1.05] for (v/255 - 0.5)/0.5.
    for (prep.pixels) |v| {
        try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(v >= -1.05 and v <= 1.05);
    }

    // Temporal duplication (t=2) for still images: both temporal halves of each patch must match exactly.
    for (0..@as(usize, prep.gh) * @as(usize, prep.gw)) |p| {
        const t0 = prep.pixels[(p * 2) * frame_pw ..][0..frame_pw];
        const t1 = prep.pixels[(p * 2 + 1) * frame_pw ..][0..frame_pw];
        try std.testing.expectEqualSlices(f32, t0, t1);
    }

    // Left-center patch (red circle) must have higher R than B; right-center patch (blue square) must have higher B than R.
    const P2: usize = @as(usize, vcfg.patch_size) * @as(usize, vcfg.patch_size);
    const left_p: usize = 4 * 16 + 4; // row 4, col 4 (inside red circle)
    const right_p: usize = 4 * 16 + 11; // row 4, col 11 (inside blue square)
    const left_r = prep.pixels[(left_p * 2) * frame_pw];
    const left_b = prep.pixels[(left_p * 2) * frame_pw + 2 * P2];
    const right_r = prep.pixels[(right_p * 2) * frame_pw];
    const right_b = prep.pixels[(right_p * 2) * frame_pw + 2 * P2];
    try std.testing.expect(left_r > left_b + 0.5);
    try std.testing.expect(right_b > right_r + 0.5);

    // Deterministic content hash on repeat decode.
    const prep2 = try mg.media.prepareImage(std.testing.io, a, &vcfg, shapes_png, 4096);
    defer a.free(prep2.pixels);
    try std.testing.expectEqual(prep.hash, prep2.hash);
}
