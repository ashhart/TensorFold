//! FITQ 2.0 weights against the way a kernel takes them: an exact value times the unit, then times s_row.
const std = @import("std");
const codes = @import("fitq2_codes.zig");
const t = std.testing;

fn bits(v: f32) u32 {
    return @bitCast(v);
}

test "FITQ 2.0: a value times the unit, then s_row, is weight() bit for bit; under one folded scale it is not" {
    var prng = std.Random.DefaultPrng.init(12465);
    const rng = prng.random();
    for (std.enums.values(codes.Code)) |code| {
        const s = code.spec();
        var differ: usize = 0;
        for (0..200) |_| {
            const s_row = 0.001 + 4 * rng.float(f32);
            for (0..241) |q| {
                const v = @as(f32, @floatFromInt(q)) - s.centre32();
                const want = codes.weight(s, @intCast(q), s.unit32(), s_row);
                try t.expectEqual(bits(want), bits((v * s.unit32()) * s_row));
                differ += @intFromBool(bits(want) != bits(v * (s.unit32() * s_row)));
            }
        }
        try t.expect(differ > 0);
    }
    // an all-zero tile at s_row 3.125, under an input that rotates to one 1: each weight, then 128 of them rotated
    const s = codes.Code.fq4.spec();
    const had: f32 = 0.08838834764831845; // 1 / sqrt(128)
    const w = codes.weight(s, 0, s.unit32(), 3.125);
    const folded = (0 - s.centre32()) * (s.unit32() * 3.125);
    try t.expectEqual([2]u32{ 0xc12b4889, 0xc2f23b31 }, .{ bits(w), bits(128 * w * had) });
    try t.expectEqual([2]u32{ 0xc12b488a, 0xc2f23b33 }, .{ bits(folded), bits(128 * folded * had) });
    // two inputs, 1 and 0.70703125, at s_row 0.25: FORMAT.md's `s_row * unit * sum`, and weights rounded one by one
    const sum = (1.0 + 0.70703125) * (0 - s.centre32());
    const each = codes.weight(s, 0, s.unit32(), 0.25);
    try t.expectEqual(@as(u32, 0xbfbb2087), bits((sum * s.unit32()) * 0.25));
    try t.expectEqual(@as(u32, 0xbfbb2086), bits(each + 0.70703125 * each));
}
