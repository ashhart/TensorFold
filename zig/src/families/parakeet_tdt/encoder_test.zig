//! Encoder geometry and relative-position checks: 8x length, position pairs and the shift band.
const std = @import("std");
const enc = @import("encoder.zig");
const t = std.testing;

test "encoder: subsampling length is ceil(frames / 8)" {
    for ([_]usize{ 1, 2, 7, 8, 9, 15, 16, 17, 50, 100, 4000 }) |frames| {
        try t.expectEqual((frames + 7) / 8, enc.outputLength(frames));
    }
}

test "encoder: relative positions are antisymmetric in sin and symmetric in cos" {
    const a = t.allocator;
    const d = 8;
    const rows = 5;
    const pos = try enc.positions(a, d, (rows + 1) / 2);
    defer a.free(pos);
    const p = rows;
    for (0..p) |j| {
        const mirror = p - 1 - j;
        for (0..d / 2) |i| {
            try t.expectApproxEqAbs(-pos[j * d + 2 * i], pos[mirror * d + 2 * i], 1e-6);
            try t.expectApproxEqAbs(pos[j * d + 2 * i + 1], pos[mirror * d + 2 * i + 1], 1e-6);
        }
    }
}
