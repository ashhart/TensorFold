//! GGML block dequantizers (exact arithmetic moved from gguf.zig).
const std = @import("std");
const owner = @import("gguf.zig");
const GgmlType = owner.GgmlType;

pub inline fn readF16AsF32(src: *const [2]u8) f32 {
    const bits = std.mem.readInt(u16, src, .little);
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

inline fn getScaleMinK4(j: usize, q: *const [12]u8) struct { sc: u8, m: u8 } {
    if (j < 4) {
        return .{
            .sc = q[j] & 63,
            .m = q[j + 4] & 63,
        };
    }
    return .{
        .sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
        .m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
    };
}

pub fn dequantQ4_0Block(src: *const [18]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const qs = src[2..18];
    for (0..16) |j| {
        const b = qs[j];
        const x0: i32 = @as(i32, b & 0x0F) - 8;
        const x1: i32 = @as(i32, b >> 4) - 8;
        dst[j] = @as(f32, @floatFromInt(x0)) * d;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d;
    }
}

pub fn dequantQ4_1Block(src: *const [20]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const m = readF16AsF32(src[2..4]);
    const qs = src[4..20];
    for (0..16) |j| {
        const b = qs[j];
        dst[j] = @as(f32, @floatFromInt(b & 0x0F)) * d + m;
        dst[j + 16] = @as(f32, @floatFromInt(b >> 4)) * d + m;
    }
}

pub fn dequantQ5_0Block(src: *const [22]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const qh = std.mem.readInt(u32, src[2..6], .little);
    const qs = src[6..22];
    for (0..16) |j| {
        const b = qs[j];
        const xh0: u32 = ((qh >> @intCast(j)) & 1) << 4;
        const xh1: u32 = ((qh >> @intCast(j + 16)) & 1) << 4;
        const x0: i32 = @as(i32, @intCast((@as(u32, b & 0x0F)) | xh0)) - 16;
        const x1: i32 = @as(i32, @intCast((@as(u32, b >> 4)) | xh1)) - 16;
        dst[j] = @as(f32, @floatFromInt(x0)) * d;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d;
    }
}

pub fn dequantQ5_1Block(src: *const [24]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    const m = readF16AsF32(src[2..4]);
    const qh = std.mem.readInt(u32, src[4..8], .little);
    const qs = src[8..24];
    for (0..16) |j| {
        const b = qs[j];
        const xh0: u32 = ((qh >> @intCast(j)) & 1) << 4;
        const xh1: u32 = ((qh >> @intCast(j + 16)) & 1) << 4;
        const x0: u32 = (@as(u32, b & 0x0F)) | xh0;
        const x1: u32 = (@as(u32, b >> 4)) | xh1;
        dst[j] = @as(f32, @floatFromInt(x0)) * d + m;
        dst[j + 16] = @as(f32, @floatFromInt(x1)) * d + m;
    }
}

pub fn dequantQ8_0Block(src: *const [34]u8, dst: *[32]f32) void {
    const d = readF16AsF32(src[0..2]);
    for (0..32) |j| {
        const q: i8 = @bitCast(src[2 + j]);
        dst[j] = @as(f32, @floatFromInt(q)) * d;
    }
}

pub fn dequantQ4_KBlock(src: *const [144]u8, dst: *[256]f32) void {
    const d = readF16AsF32(src[0..2]);
    const dmin = readF16AsF32(src[2..4]);
    const scales: *const [12]u8 = src[4..16];
    const qs = src[16..144];
    for (0..4) |chunk| {
        const is = chunk * 2;
        const sm1 = getScaleMinK4(is, scales);
        const sm2 = getScaleMinK4(is + 1, scales);
        const d1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
        const d2 = d * @as(f32, @floatFromInt(sm2.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
        const q_ptr = qs[chunk * 32 ..][0..32];
        const out_base = chunk * 64;
        for (0..32) |l| {
            dst[out_base + l] = d1 * @as(f32, @floatFromInt(q_ptr[l] & 0x0F)) - m1;
        }
        for (0..32) |l| {
            dst[out_base + 32 + l] = d2 * @as(f32, @floatFromInt(q_ptr[l] >> 4)) - m2;
        }
    }
}

pub fn dequantQ5_KBlock(src: *const [176]u8, dst: *[256]f32) void {
    const d = readF16AsF32(src[0..2]);
    const dmin = readF16AsF32(src[2..4]);
    const scales: *const [12]u8 = src[4..16];
    const qh = src[16..48];
    const qs = src[48..176];
    for (0..4) |chunk| {
        const is = chunk * 2;
        const sm1 = getScaleMinK4(is, scales);
        const sm2 = getScaleMinK4(is + 1, scales);
        const d1 = d * @as(f32, @floatFromInt(sm1.sc));
        const m1 = dmin * @as(f32, @floatFromInt(sm1.m));
        const d2 = d * @as(f32, @floatFromInt(sm2.sc));
        const m2 = dmin * @as(f32, @floatFromInt(sm2.m));
        const mask_lo: u8 = @as(u8, 1) << @intCast(chunk * 2);
        const mask_hi: u8 = @as(u8, 2) << @intCast(chunk * 2);
        const q_ptr = qs[chunk * 32 ..][0..32];
        const out_base = chunk * 64;
        for (0..32) |l| {
            const h1: u8 = if ((qh[l] & mask_lo) != 0) 16 else 0;
            dst[out_base + l] = d1 * @as(f32, @floatFromInt((q_ptr[l] & 0x0F) + h1)) - m1;
        }
        for (0..32) |l| {
            const h2: u8 = if ((qh[l] & mask_hi) != 0) 16 else 0;
            dst[out_base + 32 + l] = d2 * @as(f32, @floatFromInt((q_ptr[l] >> 4) + h2)) - m2;
        }
    }
}

pub fn dequantQ6_KBlock(src: *const [210]u8, dst: *[256]f32) void {
    const ql = src[0..128];
    const qh = src[128..192];
    const sc = src[192..208];
    const d = readF16AsF32(src[208..210]);
    for (0..2) |half| {
        const n = half * 128;
        const ql_p = ql[half * 64 ..][0..64];
        const qh_p = qh[half * 32 ..][0..32];
        const sc_p = sc[half * 8 ..][0..8];
        for (0..32) |l| {
            const is = l / 16;
            const q1: i32 = @as(i32, @intCast((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4))) - 32;
            const q2: i32 = @as(i32, @intCast((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4))) - 32;
            const q3: i32 = @as(i32, @intCast((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4))) - 32;
            const q4: i32 = @as(i32, @intCast((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4))) - 32;
            const s0: i8 = @bitCast(sc_p[is + 0]);
            const s2: i8 = @bitCast(sc_p[is + 2]);
            const s4: i8 = @bitCast(sc_p[is + 4]);
            const s6: i8 = @bitCast(sc_p[is + 6]);
            dst[n + l + 0] = d * @as(f32, @floatFromInt(s0)) * @as(f32, @floatFromInt(q1));
            dst[n + l + 32] = d * @as(f32, @floatFromInt(s2)) * @as(f32, @floatFromInt(q2));
            dst[n + l + 64] = d * @as(f32, @floatFromInt(s4)) * @as(f32, @floatFromInt(q3));
            dst[n + l + 96] = d * @as(f32, @floatFromInt(s6)) * @as(f32, @floatFromInt(q4));
        }
    }
}

pub fn dequantSingleBlock(gt: GgmlType, src: []const u8, dst: []f32) void {
    switch (gt) {
        .f32 => dst[0] = @bitCast(std.mem.readInt(u32, src[0..4], .little)),
        .f16 => dst[0] = readF16AsF32(src[0..2]),
        .bf16 => dst[0] = @bitCast(@as(u32, std.mem.readInt(u16, src[0..2], .little)) << 16),
        .q4_0 => dequantQ4_0Block(src[0..18], dst[0..32]),
        .q4_1 => dequantQ4_1Block(src[0..20], dst[0..32]),
        .q5_0 => dequantQ5_0Block(src[0..22], dst[0..32]),
        .q5_1 => dequantQ5_1Block(src[0..24], dst[0..32]),
        .q8_0 => dequantQ8_0Block(src[0..34], dst[0..32]),
        .q4_k => dequantQ4_KBlock(src[0..144], dst[0..256]),
        .q5_k => dequantQ5_KBlock(src[0..176], dst[0..256]),
        .q6_k => dequantQ6_KBlock(src[0..210], dst[0..256]),
        _ => unreachable,
    }
}

pub fn dequantBlocksToF32(gt: GgmlType, src: []const u8, dst: []f32) void {
    switch (gt) {
        .f32 => {
            for (0..dst.len) |i| {
                dst[i] = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            for (0..dst.len) |i| {
                dst[i] = readF16AsF32(src[i * 2 ..][0..2]);
            }
        },
        .bf16 => {
            for (0..dst.len) |i| {
                dst[i] = @bitCast(@as(u32, std.mem.readInt(u16, src[i * 2 ..][0..2], .little)) << 16);
            }
        },
        .q4_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 18;
            }) dequantQ4_0Block(src[bi..][0..18], dst[i..][0..32]);
        },
        .q4_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 20;
            }) dequantQ4_1Block(src[bi..][0..20], dst[i..][0..32]);
        },
        .q5_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 22;
            }) dequantQ5_0Block(src[bi..][0..22], dst[i..][0..32]);
        },
        .q5_1 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 24;
            }) dequantQ5_1Block(src[bi..][0..24], dst[i..][0..32]);
        },
        .q8_0 => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 32;
                bi += 34;
            }) dequantQ8_0Block(src[bi..][0..34], dst[i..][0..32]);
        },
        .q4_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 144;
            }) dequantQ4_KBlock(src[bi..][0..144], dst[i..][0..256]);
        },
        .q5_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 176;
            }) dequantQ5_KBlock(src[bi..][0..176], dst[i..][0..256]);
        },
        .q6_k => {
            var i: usize = 0;
            var bi: usize = 0;
            while (i < dst.len) : ({
                i += 256;
                bi += 210;
            }) dequantQ6_KBlock(src[bi..][0..210], dst[i..][0..256]);
        },
        _ => unreachable,
    }
}
