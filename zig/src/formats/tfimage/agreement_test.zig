//! Holds the image's own rules to the engine's, which it cannot import without putting one file in two modules.
const std = @import("std");
const layout = @import("layout.zig");
const ChipTarget = @import("target.zig").ChipTarget;
const kernels = @import("cuda_kernels");
const checkpoint_names = @import("checkpoint_names");

test "tfimage agreement: an image serves a GPU exactly when the engine's own fatbins would" {
    for (50..130) |built| {
        const target = try ChipTarget.of(.cuda, @intCast(built));
        const sms = [_]u32{@intCast(built)};
        for (50..130) |sm| {
            const host = try ChipTarget.of(.cuda, @intCast(sm));
            try std.testing.expectEqual(kernels.covers(&sms, @intCast(sm)), target.runsOn(host));
        }
    }
}

test "tfimage agreement: the checkpoint loader takes every shard name an image can hold" {
    const letters = "conprnauxlptCOM19.-_/ \\";
    var prng = std.Random.DefaultPrng.init(47);
    const r = prng.random();
    var allowed: usize = 0;
    for (0..20_000) |_| {
        var buf: [8]u8 = undefined;
        const name = buf[0 .. 1 + r.uintLessThan(usize, buf.len)];
        for (name) |*c| c.* = letters[r.uintLessThan(usize, letters.len)];
        if (!layout.portable(name)) continue;
        allowed += 1;
        try std.testing.expect(checkpoint_names.shardName(name));
    }
    try std.testing.expect(allowed > 1000);
}
