//! Host bitwise-exact parity tests for EXL3 row-indexed rotation and W3 prefill.
const std = @import("std");
const t = std.testing;
const src = @import("inkling2_exl3_metal");
const experts_plan = @import("metal_exl3/experts_plan.zig");

fn fragHome(lane: u32) struct { x: u32, y: u32 } {
    return .{ .x = (lane & 8) + ((lane & 1) << 2), .y = ((lane & 16) >> 2) | ((lane >> 1) & 3) };
}

fn xRow(pair: u32, x_div: u32) u32 {
    return if (x_div <= 1) pair else if (x_div == 8) (pair >> 3) else (pair / x_div);
}

fn mappedStateU32(tile: []const u32, map: u32) u16 {
    const wi = map & 63;
    const off: u5 = @intCast((map >> 6) & 31);
    const next = map >> 11;
    const lo = tile[wi];
    const hi = tile[next];
    const carry: u32 = if (off == 0) 0 else (hi >> @intCast(32 - @as(u32, off)));
    return @truncate(((lo << off) | carry) >> 16);
}

fn unitsMaps(halves: u32, lane: u32) [8]u32 {
    const home = fragHome(lane);
    const ring = 128 * halves;
    var maps: [8]u32 = undefined;
    for (0..8) |e_idx| {
        const e: u32 = @intCast(e_idx);
        const nl = home.y + ((e >> 2) << 3);
        const kl = home.x + (e & 3);
        const lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        const jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        const p = lp * 8 + jj;
        const end = ((p + 1) * halves - (if ((halves & 1) != 0) ((p + 1) & 1) else 0)) / 2;
        const start = (end + ring - 16) % ring;
        const wi = start / 32;
        const off = start % 32;
        const next = if (wi + 1 == 4 * halves) 0 else wi + 1;
        maps[e_idx] = wi | (off << 6) | (next << 11);
    }
    return maps;
}

fn w3DecodeStates(halves: u32, tile0: []const u32, tile1: []const u32, lane: u32) [16]u16 {
    const home = fragHome(lane);
    const hy = home.y;
    var out: [16]u16 = undefined;
    switch (halves) {
        4 => {
            const s = (2 * hy + (lane & 1) + 15) & 15;
            const s1 = (s + 1) & 15;
            const sr: u5 = if ((lane & 8) != 0) 0 else 4;
            const a0 = tile0[s];
            const a1 = tile0[s1];
            const c0 = tile1[s];
            const c1 = tile1[s1];
            const ph = ((a0 << 16) | (a1 >> 16)) >> sr;
            const pl = a1 >> sr;
            const qh = ((c0 << 16) | (c1 >> 16)) >> sr;
            const ql = c1 >> sr;
            out[0] = @truncate(ph >> 10);
            out[8] = @truncate(qh >> 10);
            out[1] = @truncate(ph >> 8);
            out[9] = @truncate(qh >> 8);
            out[2] = @truncate(pl >> 10);
            out[10] = @truncate(ql >> 10);
            out[3] = @truncate(pl >> 8);
            out[11] = @truncate(ql >> 8);
            out[4] = @truncate(ph >> 2);
            out[12] = @truncate(qh >> 2);
            out[5] = @truncate(ph);
            out[13] = @truncate(qh);
            out[6] = @truncate(pl >> 2);
            out[14] = @truncate(ql >> 2);
            out[7] = @truncate(pl);
            out[15] = @truncate(ql);
        },
        6 => {
            const s = if ((lane & 1) != 0) (3 * hy + 1) else (if (hy == 0) 23 else 3 * hy - 1);
            const s1 = if (s == 23) 0 else s + 1;
            const s2 = if (s1 == 23) 0 else s1 + 1;
            const b16 = (lane & 1) == 0;
            const sr6: u5 = if ((lane & 8) != 0) 0 else 6;
            const a0 = tile0[s];
            const a1 = tile0[s1];
            const c0 = tile1[s];
            const c1 = tile1[s1];
            var pm0 = a0;
            var pm1 = a1;
            var qm0 = c0;
            var qm1 = c1;
            if (b16) {
                const a2 = tile0[s2];
                const c2 = tile1[s2];
                pm0 = (a0 << 16) | (a1 >> 16);
                pm1 = (a1 << 16) | (a2 >> 16);
                qm0 = (c0 << 16) | (c1 >> 16);
                qm1 = (c1 << 16) | (c2 >> 16);
            }
            const pu0 = pm0 >> sr6;
            const qu0 = qm0 >> sr6;
            const pu1 = ((pm0 << 14) | (pm1 >> 18)) >> sr6;
            const qu1 = ((qm0 << 14) | (qm1 >> 18)) >> sr6;
            const pu2 = ((pm0 << 20) | (pm1 >> 12)) >> sr6;
            const qu2 = ((qm0 << 20) | (qm1 >> 12)) >> sr6;
            const pu3 = pm1 >> sr6;
            const qu3 = qm1 >> sr6;
            out[0] = @truncate(pu0 >> 7);
            out[8] = @truncate(qu0 >> 7);
            out[1] = @truncate(pu0 >> 4);
            out[9] = @truncate(qu0 >> 4);
            out[2] = @truncate(pu2 >> 3);
            out[10] = @truncate(qu2 >> 3);
            out[3] = @truncate(pu2);
            out[11] = @truncate(qu2);
            out[4] = @truncate(pu1 >> 9);
            out[12] = @truncate(qu1 >> 9);
            out[5] = @truncate(pu1 >> 6);
            out[13] = @truncate(qu1 >> 6);
            out[6] = @truncate(pu3 >> 3);
            out[14] = @truncate(qu3 >> 3);
            out[7] = @truncate(pu3);
            out[15] = @truncate(qu3);
        },
        8 => {
            const s = (4 * hy + 2 * (lane & 1) + 31) & 31;
            const s1 = (s + 1) & 31;
            const s2 = (s + 2) & 31;
            const sr: u5 = if ((lane & 8) != 0) 0 else 8;
            const a0 = tile0[s];
            const a1 = tile0[s1];
            const a2 = tile0[s2];
            const c0 = tile1[s];
            const c1 = tile1[s1];
            const c2 = tile1[s2];
            const p0h = ((a0 << 16) | (a1 >> 16)) >> sr;
            const p0l = a1 >> sr;
            const p1h = ((a1 << 16) | (a2 >> 16)) >> sr;
            const p1l = a2 >> sr;
            const q0h = ((c0 << 16) | (c1 >> 16)) >> sr;
            const q0l = c1 >> sr;
            const q1h = ((c1 << 16) | (c2 >> 16)) >> sr;
            const q1l = c2 >> sr;
            out[0] = @truncate(p0h >> 4);
            out[8] = @truncate(q0h >> 4);
            out[1] = @truncate(p0h);
            out[9] = @truncate(q0h);
            out[2] = @truncate(p1h >> 4);
            out[10] = @truncate(q1h >> 4);
            out[3] = @truncate(p1h);
            out[11] = @truncate(q1h);
            out[4] = @truncate(p0l >> 4);
            out[12] = @truncate(q0l >> 4);
            out[5] = @truncate(p0l);
            out[13] = @truncate(q0l);
            out[6] = @truncate(p1l >> 4);
            out[14] = @truncate(q1l >> 4);
            out[7] = @truncate(p1l);
            out[15] = @truncate(q1l);
        },
        else => unreachable,
    }
    return out;
}

fn bf16FromF32(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if (std.math.isNan(v)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn f32FromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

test "TF_INK_EXL3_PREFILL_W3 work-tile compact covers all skewed experts within 504-slot budget" {
    var counts: [128]u32 = @splat(0);
    const special = [_]u32{ 0, 1, 7, 12, 16, 17, 24, 32, 33, 64, 127, 128, 129, 140, 255, 256, 257, 385, 512 };
    for (special, 0..) |c, i| counts[i] = c;
    var used_pairs: u32 = 0;
    for (special) |c| used_pairs += c;
    var rem_pairs: u32 = 16384 - used_pairs;
    for (special.len..128) |e| {
        const take = @min(rem_pairs, 130);
        counts[e] = take;
        rem_pairs -= take;
    }
    var work: [504]u32 = undefined;
    var total: u32 = 0;
    for (counts, 0..) |c, e| {
        const tiles = (c + 127) >> 7;
        for (0..tiles) |ti| {
            work[total] = @as(u32, @intCast(e)) | (@as(u32, @intCast(ti)) << 8);
            total += 1;
        }
    }
    try t.expect(total <= 504);
    var covered: [128]u32 = @splat(0);
    for (work[0..total]) |entry| {
        const e = entry & 0xff;
        const g0 = (entry >> 8) * 128;
        try t.expect(e < 128);
        try t.expect(g0 < counts[e]);
        const rem = @min(128, counts[e] - g0);
        try t.expectEqual(covered[e], g0);
        covered[e] += rem;
    }
    for (0..128) |e| try t.expectEqual(counts[e], covered[e]);
}

test "TF_INK_EXL3_PREFILL_W3 closed-form decode and hybrid bulk/tail paths match units bit-for-bit" {
    var prng = std.Random.DefaultPrng.init(0x5733_CAFE_1234);
    const rng = prng.random();
    inline for (.{ 4, 6, 8 }) |halves| {
        const words = 4 * halves;
        var t0: [32]u32 = @splat(0);
        var t1: [32]u32 = @splat(0);
        for (0..words) |i| {
            t0[i] = rng.int(u32);
            t1[i] = rng.int(u32);
        }
        for (0..32) |lane| {
            const maps = unitsMaps(halves, @intCast(lane));
            const got = w3DecodeStates(halves, t0[0..words], t1[0..words], @intCast(lane));
            for (0..8) |e| {
                try t.expectEqual(mappedStateU32(t0[0..words], maps[e]), got[e]);
                try t.expectEqual(mappedStateU32(t1[0..words], maps[e]), got[8 + e]);
            }
        }
    }
    inline for (.{ 1152, 2304 }) |k_dim| {
        const steps: usize = k_dim / 128;
        const nblk: usize = 8 * steps;
        var block_val: [144]f32 = undefined;
        for (0..nblk) |b| block_val[b] = (@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -50, 50))) * 0.03125);
        var ref_slices: [8]f32 = @splat(0.0);
        for (0..8) |sg| {
            var acc: f32 = 0.0;
            for (sg * steps..(sg + 1) * steps) |b| acc += block_val[b];
            ref_slices[sg] = acc;
        }
        var ref_sum: f32 = ref_slices[0];
        for (1..8) |o| ref_sum += ref_slices[o];
        var w3_tot: f32 = 0.0;
        var w3_acc: f32 = 0.0;
        var slice_end: usize = steps;
        var c0: usize = 0;
        while (c0 < nblk) : (c0 += 8) {
            for (0..8) |i| {
                w3_acc += block_val[c0 + i];
                if (c0 + i + 1 == slice_end) {
                    if (slice_end == steps) w3_tot = w3_acc else w3_tot += w3_acc;
                    w3_acc = 0.0;
                    slice_end += steps;
                }
            }
        }
        try t.expectEqual(@as(u32, @bitCast(ref_sum)), @as(u32, @bitCast(w3_tot)));
    }
}

test "TF_INK_EXL3_ROT_ROW row-indexing and experts_word bit-packing match pair-indexed hoisted X bit-for-bit" {
    const rows: u32 = 2048;
    const topk: u32 = 8;
    for (0..rows) |r| {
        for (0..topk) |slot| {
            const pair: u32 = @intCast(r * topk + slot);
            try t.expectEqual(@as(u32, @intCast(r)), xRow(pair, topk));
            try t.expectEqual(pair, xRow(pair, 1));
            try t.expectEqual(pair, xRow(pair, 0));
        }
    }
    const experts: u32 = 128;
    const packed_default: u32 = experts;
    try t.expectEqual(experts, packed_default & 0xffff);
    try t.expectEqual(@as(u32, 0), packed_default >> 16);
    const packed_rot: u32 = experts | (topk << 16);
    try t.expectEqual(experts, packed_rot & 0xffff);
    try t.expectEqual(topk, packed_rot >> 16);
}

test "EXL3 row-indexed rotation ABI constants and embedded Metal sources" {
    try t.expectEqual(@as(u32, 512), experts_plan.w3_meta_words);
    try t.expectEqual(@as(u32, 8), experts_plan.w3_work_word);
    try t.expect(std.mem.indexOf(u8, src.experts_exl3_units, "exl3_x_row") != null);
}
