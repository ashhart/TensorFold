//! Host packing of dense weights into q4_rows.zig's whole-row Q3a/Q4/Q4a/Q5 layouts, from FP8 or bf16.
const std = @import("std");
const rows = @import("q4_rows.zig");

const Bits = rows.Bits;
const rowBytes = rows.rowBytes;

pub const Layout = struct { q_bytes: usize, s_off: usize, s_bytes: usize, h_off: usize, h_bytes: usize, total: usize };

pub fn layout(bits: Bits, k: usize, n: usize) Layout {
    const rb = rowBytes(bits, k);
    const total = std.mem.alignForward(usize, n * rb, 256);
    return .{ .q_bytes = total, .s_off = 0, .s_bytes = 0, .h_off = 0, .h_bytes = 0, .total = total };
}

const e4m3_lut: [256]f32 = blk: {
    var lut: [256]f32 = undefined;
    for (0..256) |i| {
        const mag: u16 = @intCast((i & 0x7F) << 7);
        const hv: f16 = @bitCast(mag);
        const v: f32 = @as(f32, @floatCast(hv)) * 256.0;
        lut[i] = if ((i & 0x7F) == 0x7F) 0.0 else if ((i & 0x80) != 0) -v else v;
    }
    break :blk lut;
};

inline fn e8m0Scale(code: u8) f32 {
    if (code == 255) return 0.0;
    const bits: u32 = if (code == 0) 0x00400000 else @as(u32, code) << 23;
    return @bitCast(bits);
}

fn packGroup(bits: Bits, vals: *const [32]f32, row_dst: []u8, g: usize) void {
    const sb = g >> 3;
    const gi = g & 7;
    const sb_bytes: usize = switch (bits) {
        .q5 => 176,
        .q4a => 160,
        .q4 => 144,
        .q3a => 144,
    };
    const sbp = row_dst[sb * sb_bytes ..][0..sb_bytes];
    const q_out: []u32 = @alignCast(std.mem.bytesAsSlice(u32, sbp[gi * 16 ..][0..16]));
    if (bits == .q4a) {
        var wmin: f32 = vals[0];
        var wmax: f32 = vals[0];
        for (vals[1..]) |v| {
            wmin = @min(wmin, v);
            wmax = @max(wmax, v);
        }
        const mn_h: f16 = @floatCast(wmin);
        const mn: f32 = @floatCast(mn_h);
        const sc_h: f16 = @floatCast(@max(0.0, wmax - mn) / 15.0);
        const sc: f32 = @floatCast(sc_h);
        const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
        const sm_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sbp[128 + gi * 4 ..][0..4]));
        sm_out[0] = @bitCast(sc_h);
        sm_out[1] = @bitCast(mn_h);
        for (0..4) |w| {
            var pack: u32 = 0;
            for (0..8) |b| {
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round((vals[w * 8 + b] - mn) * inv))), 0, 15);
                const nib: u32 = @intCast(qi);
                pack |= (nib << @intCast(b * 4));
            }
            q_out[w] = pack;
        }
        return;
    }
    const qmax: f32 = if (bits == .q5) 15.0 else 7.0;
    var amax: f32 = 0.0;
    for (vals) |v| amax = @max(amax, @abs(v));
    const sc_h: f16 = @floatCast(amax / qmax);
    const sc: f32 = @floatCast(sc_h);
    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
    if (bits == .q5) {
        const h_out: []u32 = @alignCast(std.mem.bytesAsSlice(u32, sbp[128 + gi * 4 ..][0..4]));
        const s_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sbp[160 + gi * 2 ..][0..2]));
        s_out[0] = @bitCast(sc_h);
        var hpack: u32 = 0;
        for (0..4) |w| {
            var pack: u32 = 0;
            for (0..8) |b| {
                const idx = w * 8 + b;
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(vals[idx] * inv))), -15, 15);
                const u: u32 = @intCast(qi + 16);
                pack |= ((u & 0xF) << @intCast(b * 4));
                if ((u & 16) != 0) hpack |= (@as(u32, 1) << @intCast(idx));
            }
            q_out[w] = pack;
        }
        h_out[0] = hpack;
    } else {
        const s_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sbp[128 + gi * 2 ..][0..2]));
        s_out[0] = @bitCast(sc_h);
        for (0..4) |w| {
            var pack: u32 = 0;
            for (0..8) |b| {
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(vals[w * 8 + b] * inv))), -7, 7);
                const nib: u32 = @intCast(qi + 8);
                pack |= (nib << @intCast(b * 4));
            }
            q_out[w] = pack;
        }
    }
}

fn packGroupPairQ3a(vals0: *const [32]f32, vals1: *const [32]f32, row_dst: []u8, g0: usize) void {
    // Q4a_g64 (144 B a 256 weights, 4.50 bpw): 128 B of nibbles and 16 B of half2(scale, min)
    const sb = g0 >> 3;
    const gi0 = g0 & 7;
    const sbp = row_dst[sb * 144 ..][0..144];
    var wmin: f32 = vals0[0];
    var wmax: f32 = vals0[0];
    for (vals0) |v| {
        wmin = @min(wmin, v);
        wmax = @max(wmax, v);
    }
    for (vals1) |v| {
        wmin = @min(wmin, v);
        wmax = @max(wmax, v);
    }
    const mn_h: f16 = @floatCast(wmin);
    const mn: f32 = @floatCast(mn_h);
    const sc_h: f16 = @floatCast(@max(0.0, wmax - mn) / 15.0);
    const sc: f32 = @floatCast(sc_h);
    const inv: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
    const sm_out: []u16 = @alignCast(std.mem.bytesAsSlice(u16, sbp[128 + (gi0 >> 1) * 4 ..][0..4]));
    sm_out[0] = @bitCast(sc_h);
    sm_out[1] = @bitCast(mn_h);
    const pairs = [2]*const [32]f32{ vals0, vals1 };
    for (pairs, 0..) |vp, pi| {
        const gi = gi0 + pi;
        const q_out: []u32 = @alignCast(std.mem.bytesAsSlice(u32, sbp[gi * 16 ..][0..16]));
        for (0..4) |w| {
            var pack: u32 = 0;
            for (0..8) |b| {
                const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round((vp[w * 8 + b] - mn) * inv))), 0, 15);
                pack |= (@as(u32, @intCast(qi)) << @intCast(b * 4));
            }
            q_out[w] = pack;
        }
    }
}

fn quantRowsPacked(bits: Bits, codes: []const u8, scales: []const u8, k: usize, dst: []u8, r_lo: usize, r_hi: usize) void {
    const kg = k / 32;
    const rb = rowBytes(bits, k);
    for (r_lo..r_hi) |r| {
        const sr = r / 32;
        const c_row = codes[r * k ..][0..k];
        const s_row = scales[sr * kg ..][0..kg];
        const row_dst = dst[r * rb ..][0..rb];
        if (bits == .q3a) {
            var g: usize = 0;
            while (g + 1 < kg) : (g += 2) {
                var vals0: [32]f32 = undefined;
                var vals1: [32]f32 = undefined;
                const sc0 = e8m0Scale(s_row[g]);
                const sc1 = e8m0Scale(s_row[g + 1]);
                for (0..32) |j| {
                    vals0[j] = e4m3_lut[c_row[g * 32 + j]] * sc0;
                    vals1[j] = e4m3_lut[c_row[(g + 1) * 32 + j]] * sc1;
                }
                packGroupPairQ3a(&vals0, &vals1, row_dst, g);
            }
            continue;
        }
        for (0..kg) |g| {
            const fp8_s = e8m0Scale(s_row[g]);
            const base = g * 32;
            var vals: [32]f32 = undefined;
            for (0..32) |j| vals[j] = e4m3_lut[c_row[base + j]] * fp8_s;
            packGroup(bits, &vals, row_dst, g);
        }
    }
}

fn quantBf16RowsPacked(bits: Bits, w_bf16: []const u16, k: usize, dst: []u8, r_lo: usize, r_hi: usize) void {
    const kg = k / 32;
    const rb = rowBytes(bits, k);
    for (r_lo..r_hi) |r| {
        const w_row = w_bf16[r * k ..][0..k];
        const row_dst = dst[r * rb ..][0..rb];
        for (0..kg) |g| {
            const base = g * 32;
            var vals: [32]f32 = undefined;
            for (0..32) |j| vals[j] = @bitCast(@as(u32, w_row[base + j]) << 16);
            packGroup(bits, &vals, row_dst, g);
        }
    }
}

const max_workers = 16;

pub fn quantizeFp8(bits: Bits, codes: []const u8, scales: []const u8, k: usize, n: usize, dst_q_bytes: []u8, dst_s_bytes: []u8, dst_h_bytes: []u8) void {
    _ = dst_s_bytes;
    _ = dst_h_bytes;
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, n / 256));
    const per = (n + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| {
        const lo = @min(n, i * per);
        const hi = @min(n, (i + 1) * per);
        if (lo < hi) threads[i] = std.Thread.spawn(.{}, quantRowsPacked, .{ bits, codes, scales, k, dst_q_bytes, lo, hi }) catch null;
    }
    quantRowsPacked(bits, codes, scales, k, dst_q_bytes, 0, @min(n, per));
    for (1..workers) |i| {
        const lo = @min(n, i * per);
        const hi = @min(n, (i + 1) * per);
        if (threads[i]) |t| t.join() else if (lo < hi) quantRowsPacked(bits, codes, scales, k, dst_q_bytes, lo, hi);
    }
}

pub fn quantizeBf16(bits: Bits, w_bf16: []const u16, k: usize, n: usize, dst_bytes: []u8) void {
    const workers = @min(max_workers, std.Thread.getCpuCount() catch 1, @max(1, n / 256));
    const per = (n + workers - 1) / workers;
    var threads: [max_workers]?std.Thread = @splat(null);
    for (1..workers) |i| {
        const lo = @min(n, i * per);
        const hi = @min(n, (i + 1) * per);
        if (lo < hi) threads[i] = std.Thread.spawn(.{}, quantBf16RowsPacked, .{ bits, w_bf16, k, dst_bytes, lo, hi }) catch null;
    }
    quantBf16RowsPacked(bits, w_bf16, k, dst_bytes, 0, @min(n, per));
    for (1..workers) |i| {
        const lo = @min(n, i * per);
        const hi = @min(n, (i + 1) * per);
        if (threads[i]) |t| t.join() else if (lo < hi) quantBf16RowsPacked(bits, w_bf16, k, dst_bytes, lo, hi);
    }
}
