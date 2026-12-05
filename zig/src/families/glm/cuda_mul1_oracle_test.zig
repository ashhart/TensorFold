//! Independent scalar reading of the mul1 circular stream, fragment placement and 128-wide Hadamard rotations.
const std = @import("std");

/// A 128 by 128 weight block from a stored K-major trellis, with the two original scale slices.
pub fn block(bytes: []const u8, n: usize, halves: usize, kr: usize, nr: usize, su: []const u8, sv: []const u8, out: []f64) void {
    const words = 4 * halves;
    for (0..8) |a| for (0..8) |b| {
        const base = ((kr / 16 + a) * (n / 16) + nr / 16 + b) * words * 4;
        const tile = bytes[base..][0 .. words * 4];
        const ring = halves * 128;
        for (0..256) |p| {
            const end = if (halves % 2 == 0) (p + 1) * halves / 2 else ((p + 1) * halves - (p + 1) % 2) / 2;
            var state: u32 = 0;
            for (0..16) |bit| {
                const at = (end + ring - 16 + bit) % ring;
                const word = std.mem.readInt(u32, tile[at / 32 * 4 ..][0..4], .little);
                state = (state << 1) | ((word >> @as(u5, @intCast(31 - at % 32))) & 1);
            }
            const product = state *% @as(u32, 0x83DCD12D);
            var sum: f64 = 1024;
            for (0..4) |j| sum += @floatFromInt((product >> @as(u5, @intCast(j * 8))) & 255);
            const value: f16 = @floatCast(sum * @as(f64, @floatCast(@as(f16, @bitCast(@as(u16, 0x1eee))))) +
                @as(f64, @floatCast(@as(f16, @bitCast(@as(u16, 0xc931))))));
            const lane = p / 8;
            const slot = p % 8;
            const row = 2 * (lane % 4) + slot % 2 + 8 * (slot / 2 % 2);
            const col = lane / 4 + 8 * (slot / 4);
            out[(a * 16 + row) * 128 + b * 16 + col] = @floatCast(value);
        }
    };
    transform(out, true);
    for (out, 0..) |*v, p| v.* *= half(su, kr + p / 128);
    transform(out, false);
    for (out, 0..) |*v, p| v.* *= half(sv, nr + p % 128);
}

fn half(bytes: []const u8, i: usize) f64 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))));
}

fn transform(values: []f64, vertical: bool) void {
    const norm = 1.0 / @sqrt(@as(f64, 128));
    for (0..128) |line| {
        var sums: [128]f64 = @splat(0);
        for (0..128) |target| for (0..128) |source| {
            const sign: f64 = if (@popCount(target & source) % 2 == 0) 1 else -1;
            const at = if (vertical) source * 128 + line else line * 128 + source;
            sums[target] += (sign * norm) * values[at];
        };
        for (sums, 0..) |value, target| {
            const at = if (vertical) target * 128 + line else line * 128 + target;
            values[at] = value;
        }
    }
}
