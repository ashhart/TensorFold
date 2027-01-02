//! Midpoints and adjacent representable values, independent of the bias used by bf16_round.bits.
const std = @import("std");
const bf = @import("bf16_round");
const t = std.testing;

fn nearest(top: u16, tail: u16) u16 {
    const magnitude = top & 0x7fff;
    if (magnitude > 0x7f80 or (magnitude == 0x7f80 and tail != 0)) return top | 0x40;
    const down: u32 = tail;
    const up = 65536 - down;
    return top + @as(u16, @intFromBool(up < down or (up == down and top & 1 != 0)));
}

pub fn sweep(comptime oracle: ?fn (u32) callconv(.c) u32) !void {
    for (0..65536) |hi| {
        const top: u16 = @intCast(hi);
        const base = @as(u32, top) << 16;
        try t.expectEqual(base, @as(u32, @bitCast(bf.value(top))));
        for ([_]u16{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff }) |tail| {
            const word = base | tail;
            errdefer std.debug.print("fp32 input 0x{x:0>8}\n", .{word});
            const want = nearest(top, tail);
            if (oracle) |check| try t.expectEqual(@as(u32, want), check(word));
            try t.expectEqual(want, bf.bits(@bitCast(word)));
            try t.expectEqual(@as(u32, want) << 16, @as(u32, @bitCast(bf.round32(@bitCast(word)))));
        }
    }
}

test "bf16 bits and round trip across every high word, tie, carry and NaN class" {
    try sweep(null);
}

fn expand(code: u16) f64 {
    return @as(f32, @bitCast(@as(u32, code) << 16));
}

test "bf16 single rounding from both float64 neighbors of every finite midpoint, including overflow" {
    for (0..0x7f80) |i| {
        const code: u16 = @intCast(i);
        const low = expand(code);
        const high = expand(code + 1);
        const next = if (code == 0x7f7f) 0x1p128 else high;
        const mid: u64 = @bitCast((low + next) / 2);
        for ([_]u64{ mid - 1, mid, mid + 1 }) |raw| {
            const x: f64 = @bitCast(raw);
            const want = if (raw > mid or (raw == mid and code & 1 != 0)) high else low;
            errdefer std.debug.print("fp64 magnitude 0x{x:0>16}\n", .{raw});
            try t.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(bf.bf16(x))));
            try t.expectEqual(@as(u64, @bitCast(-want)), @as(u64, @bitCast(bf.bf16(-x))));
        }
    }
}
