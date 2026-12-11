//! Host bitwise checks for EXL3 units V3: half2 codebook add, constant-funnel 32-bit, reduce4, and Metal needles.
const std = @import("std");
const format = @import("core").exl3_format;
const src = @import("inkling2_exl3_metal");

fn fragHome(lane: u32) [2]u32 {
    return .{ (lane & 8) + ((lane & 1) << 2), ((lane & 16) >> 2) | ((lane >> 1) & 3) };
}

fn unitsMaps(halves: u32, lane: u32) [8]u32 {
    const h = fragHome(lane);
    const hx = h[0];
    const hy = h[1];
    const ring = 128 * halves;
    var maps: [8]u32 = undefined;
    for (0..8) |ei| {
        const e: u32 = @intCast(ei);
        const nl = hy + ((e >> 2) << 3);
        const kl = hx + (e & 3);
        const lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        const jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        const p = lp * 8 + jj;
        const end = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) / 2;
        const start = (end + ring - 16) % ring;
        const wi = start / 32;
        const off = start % 32;
        const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
        maps[ei] = wi | (off << 6) | (next << 11);
    }
    return maps;
}

fn mappedStateU32(tile: []const u32, m: u32) u16 {
    const wi = m & 63;
    const off: u5 = @intCast((m >> 6) & 31);
    const lo = tile[wi];
    const hi = tile[m >> 11];
    const rsh: u5 = @intCast((32 - @as(u32, off)) & 31);
    const carry = if (off != 0) hi >> rsh else 0;
    return @truncate(((lo << off) | carry) >> 16);
}

fn v3ConstFunnelH4(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = (2 * hy + (lane & 1) + 15) & 15;
    const s1 = (s + 1) & 15;
    const hi8 = (lane & 8) != 0;
    const a0 = tile[s];
    const a1 = tile[s1];
    const ph = if (hi8) ((a0 << 16) | (a1 >> 16)) else ((a0 << 12) | (a1 >> 20));
    const pl = if (hi8) a1 else (a1 >> 4);
    return .{
        @truncate(ph >> (10 +% fault)), @truncate(ph >> 8),
        @truncate(pl >> 10),            @truncate(pl >> 8),
        @truncate(ph >> 2),             @truncate(ph),
        @truncate(pl >> 2),             @truncate(pl),
    };
}

fn v3ConstFunnelH6(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = if ((lane & 1) != 0) (3 * hy + 1) else (if (hy == 0) 23 else 3 * hy - 1);
    const s1 = if (s == 23) 0 else s + 1;
    const s2 = if (s1 == 23) 0 else s1 + 1;
    const b16 = (lane & 1) == 0;
    const hi8 = (lane & 8) != 0;
    const a0 = tile[s];
    const a1 = tile[s1];
    var pm0 = a0;
    var pm1 = a1;
    if (b16) {
        const a2 = tile[s2];
        pm0 = (a0 << 16) | (a1 >> 16);
        pm1 = (a1 << 16) | (a2 >> 16);
    }
    const r0 = if (hi8) pm0 else (pm0 >> 6);
    const r1 = if (hi8) pm1 else ((pm0 << 26) | (pm1 >> 6));
    const fu1 = (r0 << 14) | (r1 >> 18);
    const fu2 = (r0 << 20) | (r1 >> 12);
    return .{
        @truncate(r0 >> (7 +% fault)), @truncate(r0 >> 4),
        @truncate(fu2 >> 3),           @truncate(fu2),
        @truncate(fu1 >> 9),           @truncate(fu1 >> 6),
        @truncate(r1 >> 3),            @truncate(r1),
    };
}

fn v3ConstFunnelH8(tile: []const u32, lane: u32, fault: u5) [8]u16 {
    const hy = fragHome(lane)[1];
    const s = (4 * hy + 2 * (lane & 1) + 31) & 31;
    const s1 = (s + 1) & 31;
    const s2 = (s + 2) & 31;
    const hi8 = (lane & 8) != 0;
    const a0 = tile[s];
    const a1 = tile[s1];
    const a2 = tile[s2];
    const p0h = if (hi8) ((a0 << 16) | (a1 >> 16)) else ((a0 << 8) | (a1 >> 24));
    const p0l = if (hi8) a1 else (a1 >> 8);
    const p1h = if (hi8) ((a1 << 16) | (a2 >> 16)) else ((a1 << 8) | (a2 >> 24));
    const p1l = if (hi8) a2 else (a2 >> 8);
    return .{
        @truncate(p0h >> (4 +% fault)), @truncate(p0h),
        @truncate(p1h >> 4),            @truncate(p1h),
        @truncate(p0l >> 4),            @truncate(p0l),
        @truncate(p1l >> 4),            @truncate(p1l),
    };
}

test "EXL3 V3 native FP16 half2 codebook add is bit-exact across all 65536 states for inst3 and mcg" {
    for ([_]format.Codebook{ .inst3, .mcg }) |book| {
        const mul: u32 = if (book == .mcg) 0xCBAC1FED else 89226354;
        const add: u32 = if (book == .inst3) 64248484 else 0;
        for (0..65536) |si| {
            const s: u16 = @intCast(si);
            const ref = format.codebookValue(book, s);
            const x = (((@as(u32, s) *% mul) +% add) & 0x8FFF8FFF) ^ 0x3B603B60;
            const lo: f16 = @bitCast(@as(u16, @truncate(x)));
            const hi: f16 = @bitCast(@as(u16, @truncate(x >> 16)));
            const fast: f16 = lo + hi;
            try std.testing.expectEqual(@as(u16, @bitCast(ref)), @as(u16, @bitCast(fast)));
        }
    }
}

test "EXL3 V3 constant-funnel 32-bit unpack is bit-exact across all 32 lanes for h=4, 6, 8 with negative controls" {
    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE_0060);
    const rnd = prng.random();
    var tile: [32]u32 = undefined;
    for (0..64) |_| {
        for (&tile) |*w| w.* = rnd.int(u32);
        for (0..32) |li| {
            const lane: u32 = @intCast(li);
            for ([_]u32{ 4, 6, 8 }) |halves| {
                const maps = unitsMaps(halves, lane);
                const got = switch (halves) {
                    4 => v3ConstFunnelH4(&tile, lane, 0),
                    6 => v3ConstFunnelH6(&tile, lane, 0),
                    8 => v3ConstFunnelH8(&tile, lane, 0),
                    else => unreachable,
                };
                for (0..8) |e| {
                    const want = mappedStateU32(tile[0 .. 4 * halves], maps[e]);
                    try std.testing.expectEqual(want, got[e]);
                }
            }
        }
    }
    // Planted-fault negative controls must fail on every format.
    for ([_]u32{ 4, 6, 8 }) |halves| {
        const maps = unitsMaps(halves, 0);
        const bad = switch (halves) {
            4 => v3ConstFunnelH4(&tile, 0, 1),
            6 => v3ConstFunnelH6(&tile, 0, 1),
            8 => v3ConstFunnelH8(&tile, 0, 1),
            else => unreachable,
        };
        try std.testing.expect(bad[0] != mappedStateU32(tile[0 .. 4 * halves], maps[0]));
    }
}

test "EXL3 V3 4-SG 4KB reduction covers all 32 columns x 8 rows in exact o=0..3 order" {
    var prng = std.Random.DefaultPrng.init(0xC0DE_4096_0060);
    const rnd = prng.random();
    var part: [1024]f32 = @splat(0);
    var acc: [4][32][8]f32 = undefined;
    for (0..4) |sg| for (0..32) |lane| for (0..8) |e| {
        const v = (rnd.float(f32) - 0.5) * 4.0;
        acc[sg][lane][e] = v;
        part[(sg * 8 + e) * 32 + lane] = v;
    };
    var sums: [8 * 32]f32 = @splat(0);
    var touched: [8 * 32]u32 = @splat(0);
    for (0..4) |sg| for (0..32) |lane| {
        const h = fragHome(@intCast(lane));
        const e0 = 2 * sg;
        var v0 = part[e0 * 32 + lane];
        var v1 = part[(e0 + 1) * 32 + lane];
        for (1..4) |o| {
            v0 += part[(o * 8 + e0) * 32 + lane];
            v1 += part[(o * 8 + e0 + 1) * 32 + lane];
        }
        const col = 16 * (sg >> 1) + h[0] + 2 * (sg & 1);
        sums[h[1] * 32 + col] = v0;
        sums[h[1] * 32 + col + 1] = v1;
        touched[h[1] * 32 + col] += 1;
        touched[h[1] * 32 + col + 1] += 1;
    };
    for (touched) |c| try std.testing.expectEqual(@as(u32, 1), c);
    for (0..32) |lane| {
        const h = fragHome(@intCast(lane));
        for (0..8) |e| {
            const side = e >> 2;
            const c = e & 3;
            var want = acc[0][lane][e];
            for (1..4) |o| want += acc[o][lane][e];
            try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(sums[h[1] * 32 + 16 * side + h[0] + c])));
        }
    }
}

test "EXL3 V3 Metal source embeds exact 8KB V3 kernel and GU2 meta slot" {
    inline for (.{
        "EXL3_GU2_ARG",
        "void tf_exl3_units_v3_8kb",
        "finish_band(acc0, band, p0, p1, true, true);",
        "finish_band(acc1, band + 16u, p2, p3, live2, live3);",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, needle) != null);
    }
}
