//! Inkling 2's NVFP4 and MXFP8 experts moved at load into the XPU kernels' tile order: every stored bit is kept.
const std = @import("std");

// A tile is 16 stored rows by one 16-weight group, lane l holding row 16 nb + l, as the DPAS B operand wants it.

// Codes: [expert][nb][group][2][16 lanes] u32. Scales: [expert][nb][group / 4][16 lanes][4] bytes, unchanged.

// The kernel's dword d (weights 2d, 2d + 1, low half first) is rotr(word[d / 4], 2 (d % 4)) & 0x81818181.

// In each half bit 0 is m, bits 7-8 are e, bit 15 the sign: the weight is W1 + m (W3 - W1) + 128 e as bf16 bits.

// W1 = bf16((0.5 |s|) |f|), W3 = bf16((1.5 |s|) |f|); the sign is the code's xor the scale's xor f's.

// (e, m) = (3, 1) codes zero.

pub const Error = error{ IdentityFails, Shape };

/// (e, m) of each e2m1 magnitude 0, 0.5, 1, 1.5, 2, 3, 4, 6: a binade above 0.5 |s| or 1.5 |s|, zero as (3, 1).
const em = [8][2]u8{ .{ 3, 1 }, .{ 0, 0 }, .{ 1, 0 }, .{ 0, 1 }, .{ 2, 0 }, .{ 1, 1 }, .{ 3, 0 }, .{ 2, 1 } };

fn bf16Bits(v: f32) u16 {
    var u: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    u +%= 0x7fff + ((u >> 16) & 1);
    return @truncate(u >> 16);
}

/// An e4m3 byte's value (0x7f and 0xff decode as 480 and -480, finite, as the kernels read them).
pub fn e4m3(b: u8) f32 {
    const e: i32 = (b >> 3) & 15;
    const m: f32 = @floatFromInt(b & 7);
    const v = if (e == 0) m / 8.0 * 0x1p-6 else (1 + m / 8.0) * std.math.ldexp(@as(f32, 1), e - 7);
    return if (b & 0x80 != 0) -v else v;
}

const e2m1 = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };

/// The reference weight: bf16((code * scale) * f), the code times the scale exact, the product with f in fp32.
pub fn weightBits(n: u4, sb: u8, f: f32) u16 {
    const cv = if (n & 8 != 0) -e2m1[n & 7] else e2m1[n & 7];
    return bf16Bits((cv * e4m3(sb)) * f);
}

/// The kernel's weight from the identity, for every byte and code; false when f puts some weight off the identity.
pub fn identityHolds(f: f32) bool {
    const fa = @abs(f);
    for (0..256) |sbi| {
        const sb: u8 = @intCast(sbi);
        const a = @abs(e4m3(sb));
        const w1: u32 = bf16Bits((a * 0.5) * fa);
        const w3: u32 = bf16Bits((a * 1.5) * fa);
        const flip: u16 = @intFromBool(sb & 0x80 != 0) ^ @intFromBool(f < 0);
        for (0..16) |ni| {
            const n: u4 = @intCast(ni);
            const p = em[n & 7];
            const mag: u32 = if (n & 7 == 0 or a * fa == 0) 0 else (if (p[1] == 1) w3 else w1) + 128 * @as(u32, p[0]);
            const sign = ((n >> 3) ^ flip) & 1;
            if ((mag | (@as(u32, sign) << 15)) != weightBits(n, sb, f)) return false;
            if (mag != 0 and mag < 0x80) return false; // a subnormal weight: the binade steps would not hold
        }
        // the kernel reads the halves as fp16 to find the zero slot: w3 + 384 must stay below fp16's infinity
        if (a * fa != 0 and w3 + 384 >= 0x7c00) return false;
    }
    return true;
}

/// Hardware threads the card holds at 128 registers a thread (32 Xe cores, 8 vector engines, 8 threads each).
pub const threads = 2048;

/// Work-groups (4 sub-groups) of a decode launch: always one full wave; the kernel spreads its row tiles.
pub const decode_groups: u32 = threads / 4;

/// Bit of a lane's 64 that holds field q (0 m, 1 and 2 e, 3 sign) of weight k (0..15) of its group.
fn bitOf(k: usize, q: usize) u6 {
    const pos = [4]usize{ 0, 7, 8, 15 };
    const d = k / 2;
    const p = (16 * (k % 2) + pos[q] + 2 * (d % 4)) % 32;
    return @intCast(32 * (d / 4) + p);
}

/// Codes [E][nout][nin / 2] (low nibble first) and scales [E][nout][nin / 16] into the tile order above.
pub fn pack(codes: []const u8, scales: []const u8, f: []const f32, nout: usize, nin: usize, out_codes: []u32, out_scales: []u8) Error!void {
    const ne = f.len;
    const groups = nin / 16;
    if (nout % 16 != 0 or nin % 128 != 0 or codes.len != ne * nout * nin / 2 or scales.len != ne * nout * groups) return error.Shape;
    if (out_codes.len != codes.len / 4 or out_scales.len != scales.len) return error.Shape;
    for (f) |fe| if (!identityHolds(fe)) return error.IdentityFails;
    for (0..ne) |e| for (0..nout) |row| {
        const nb = row / 16;
        const lane = row % 16;
        const r = e * nout + row;
        for (0..groups) |g| {
            const sb = scales[r * groups + g];
            const flip: u8 = @intFromBool(sb & 0x80 != 0) ^ @intFromBool(f[e] < 0);
            var word: u64 = 0;
            for (0..16) |k| {
                const byte = codes[r * (nin / 2) + g * 8 + k / 2];
                const n: u8 = if (k % 2 == 0) byte & 15 else byte >> 4;
                const p = em[n & 7];
                const fields = [4]u8{ p[1], p[0] & 1, p[0] >> 1, ((n >> 3) ^ flip) & 1 };
                for (fields, 0..) |v, q| word |= @as(u64, v) << bitOf(k, q);
            }
            const tile = ((e * (nout / 16) + nb) * groups + g) * 32;
            out_codes[tile + lane] = @truncate(word);
            out_codes[tile + 16 + lane] = @truncate(word >> 32);
            out_scales[((e * (nout / 16) + nb) * (groups / 4) + g / 4) * 64 + lane * 4 + g % 4] = sb;
        }
    };
}

// MXFP8 scales: [E][nout][nin / 32] into [expert][nb][nin / 128][16 lanes][4] bytes. Only the order changes.

/// MXFP8 for the prompt GEMMs: codes [E][nout][nin] into [expert][nb][group][4][16 lanes] u32, bytes as k0 k2 k1 k3.
pub fn pack8(codes: []const u8, scales: []const u8, ne: usize, nout: usize, nin: usize, out_codes: []u32, out_scales: []u8) Error!void {
    if (nout % 16 != 0 or nin % 128 != 0 or codes.len != ne * nout * nin or scales.len != ne * nout * nin / 32) return error.Shape;
    if (out_codes.len != codes.len / 4 or out_scales.len != scales.len) return error.Shape;
    for (0..ne) |e| for (0..nout) |row| {
        const nb = row / 16;
        const lane = row % 16;
        const r = e * nout + row;
        for (0..nin / 16) |g| {
            const tile = ((e * (nout / 16) + nb) * (nin / 16) + g) * 64;
            for (0..4) |i| {
                const b = codes[r * nin + 16 * g + 4 * i ..][0..4];
                out_codes[tile + i * 16 + lane] = @as(u32, b[0]) | @as(u32, b[2]) << 8 | @as(u32, b[1]) << 16 | @as(u32, b[3]) << 24;
            }
        }
        for (0..nin / 32) |g| out_scales[((e * (nout / 16) + nb) * (nin / 128) + g / 4) * 64 + lane * 4 + g % 4] = scales[r * (nin / 32) + g];
    };
}

test "the layout puts every field of every weight on its own bit" {
    var seen: u64 = 0;
    for (0..16) |k| for (0..4) |q| {
        const b = bitOf(k, q);
        try std.testing.expect(seen & (@as(u64, 1) << b) == 0);
        seen |= @as(u64, 1) << b;
    };
    try std.testing.expectEqual(~@as(u64, 0), seen);
}

test "the identity holds for ordinary factors and fails off the normal range" {
    try std.testing.expect(identityHolds(1.0));
    try std.testing.expect(identityHolds(3.7e-3));
    try std.testing.expect(identityHolds(-0.02));
    try std.testing.expect(!identityHolds(1e-38));
    try std.testing.expect(!identityHolds(3e38));
}
