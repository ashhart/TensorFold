const std = @import("std");
const Caps = @import("caps.zig").Caps;
extern fn tf_cdna_bf16_pair(f32, f32, f32, f32, f32) f32;

test "gfx942 foundation: native64 BF16 storage without RDNA dot2 or WMMA" {
    const c = Caps.of("gfx942:sramecc+:xnack-") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("cdna3", @tagName(c.generation));
    try std.testing.expectEqual(@as(u8, 64), c.wave);
    try std.testing.expect(c.dot2_f16 and c.sdot4 and c.sdot8);
    try std.testing.expect(!c.dot2_bf16 and !c.dot2_signed_zero);
    try std.testing.expectEqualStrings("none", @tagName(c.matrix));
    try std.testing.expectEqualStrings("bf16", @tagName(c.act));
}

test "gfx942 foundation: malformed feature identities never admit a known base" {
    for ([_][]const u8{ "gfx1151:", "gfx1151:xnack", "gfx1151:xnack-:xnack+", "gfx1151:other+", "gfx942:sramecc+:sramecc-", "gfx941", "gfx943", "gfx9420" }) |name|
        try std.testing.expect(Caps.of(name) == null);
}

test "CDNA BF16 pair: FP64 replay at both FP32 nodes, range, cancellation and precision controls" {
    // Binary fractions fit exactly in FP64 at each multiply/add; each declared node rounds to FP32.
    var changed_order: usize = 0;
    var narrowed: usize = 0;
    for (0..4096) |i| {
        const x0: f32 = @as(f32, @floatFromInt(1 + i % 255)) / 128;
        const x1: f32 = -@as(f32, @floatFromInt(1 + (i * 17) % 255)) / 64;
        const w0: f32 = @as(f32, @floatFromInt(1 + (i * 31) % 255)) / 256;
        const w1: f32 = @as(f32, @floatFromInt(1 + (i * 7) % 255)) / 128;
        const acc: f32 = 0.00001;
        const first: f32 = @floatCast(@as(f64, x0) * w0 + acc);
        const expected: f32 = @floatCast(@as(f64, x1) * w1 + first);
        const got = tf_cdna_bf16_pair(x0, x1, w0, w1, acc);
        try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
        changed_order += @intFromBool(@as(u32, @bitCast(got)) != @as(u32, @bitCast(tf_cdna_bf16_pair(x1, x0, w1, w0, acc))));
        const short: f16 = @floatCast(first);
        const bad: f32 = @floatCast(@as(f64, x1) * w1 + @as(f64, short));
        narrowed += @intFromBool(@as(u32, @bitCast(got)) != @as(u32, @bitCast(bad)));
    }
    try std.testing.expect(changed_order > 0 and narrowed > 0);
    try std.testing.expectEqual(@as(f32, 65537), tf_cdna_bf16_pair(65536, 1, 1, 1, 0));
    try std.testing.expectEqual(@as(f32, 4098), tf_cdna_bf16_pair(1, 1, 1, 1, 4096));
    try std.testing.expectEqual(@as(f32, 0), tf_cdna_bf16_pair(65536, -65536, 1, 1, 0));
    try std.testing.expect(std.math.isNan(tf_cdna_bf16_pair(std.math.inf(f32), 1, 0, 1, 0)));
    try std.testing.expectEqual(std.math.inf(f32), tf_cdna_bf16_pair(std.math.inf(f32), 1, 1, 1, 0));
}
