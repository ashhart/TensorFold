//! FITQ CPU decode: stored integers and rotated fp32, the kernels' bit-exact reference (SPEC §5, §6.7).

const std = @import("std");
const codes = @import("fitq_codes.zig");
const codes2 = @import("fitq2_codes.zig");
const check = @import("fitq_check.zig");

const Record = check.Record;

/// Rows per decode step of a 2-D record: whole tiles and output-rotation blocks, about 4 M values.
pub fn rowStep(r: *const Record) usize {
    const m: usize = if (r.kind == .@"packed" or r.kind == .plain8) @max(16, r.rot_out) else 1;
    const per = @max(1, (@as(usize, 1) << 22) / @max(1, r.shape[1]));
    return @max(m, per / m * m);
}

/// Rows lo..hi of a 2-D record: stored q / u `[hi-lo, d]` and rotated fp32 (packed: lo, hi multiples of 16).
pub fn rows(r: *const Record, lo: usize, hi: usize, q: []u8, w: []f32) void {
    const d = r.shape[1];
    const n = hi - lo;
    std.debug.assert(q.len >= n * d and w.len >= n * d);
    switch (r.kind) {
        .@"packed" => if (r.code2) |c2| {
            const s2 = c2.spec();
            const tile_bytes = @as(usize, s2.W) * 4;
            const tn = r.shape[0] / 16;
            const tk = d / 16;
            var tile: [256]u8 = undefined;
            var row = lo;
            while (row < hi) : (row += 16) {
                const tni = row / 16;
                for (0..tk) |tki| {
                    const off = (if (r.input_major) tki * tn + tni else tni * tk + tki) * tile_bytes;
                    codes2.decodeTile(c2, r.parts.streams[off..][0..tile_bytes], &tile);
                    for (0..16) |tr| @memcpy(q[(row - lo + tr) * d + tki * 16 ..][0..16], tile[tr * 16 ..][0..16]);
                }
            }
        } else {
            const c = r.code.?;
            const tile_row = (d / 16) * @as(usize, c.spec().W) * 4;
            var i = lo;
            while (i < hi) : (i += 16) codes.decodeTileRow(c, r.parts.streams[(i / 16) * tile_row ..][0..tile_row], d, q[(i - lo) * d ..][0 .. 16 * d]);
        },
        .plain8, .int8row => @memcpy(q[0 .. n * d], r.parts.u8[lo * d ..][0 .. n * d]),
        .packedrow => {
            const rb = 4 * codes.rowWords(r.code.?, d);
            for (0..n) |i| codes.decodeTableRow(r.code.?, r.parts.streams[(lo + i) * rb ..][0..rb], q[i * d ..][0..d]);
        },
        .exact, .signs => unreachable,
    }
    const scales = if (r.kind == .@"packed" or r.kind == .plain8) r.parts.s_row else r.parts.scale;
    for (0..n) |i| {
        const s: f32 = if (r.s_row_f32)
            @bitCast(std.mem.readInt(u32, scales[4 * (lo + i) ..][0..4], .little))
        else
            codes.f16ToF32(std.mem.readInt(u16, scales[2 * (lo + i) ..][0..2], .little));
        const qr = q[i * d ..][0..d];
        const wr = w[i * d ..][0..d];
        switch (r.kind) {
            .@"packed", .packedrow => if (r.code2) |c2| {
                const s2 = c2.spec();
                const unit = r.unit32();
                for (qr, wr) |x, *o| o.* = codes2.weight(s2, x, unit, s);
            } else {
                const spec = r.code.?.spec();
                for (qr, wr) |x, *o| o.* = codes.weight(spec, x, r.unit, s);
            },
            .plain8, .int8row => for (qr, wr) |x, *o| {
                o.* = s * (@as(f32, @floatFromInt(x)) - 128.0);
            },
            .exact, .signs => unreachable,
        }
    }
}

/// fp16 bits to fp32 bit for bit (SPEC §6.6 `f16_to_f32`: a NaN keeps its payload).
fn f16Bits(h: u16) f32 {
    const s: u32 = @as(u32, h >> 15) << 31;
    const e: u32 = (h >> 10) & 31;
    var m: u32 = h & 1023;
    const f: u32 = if (e == 31) s | 0x7F800000 | (m << 13) else if (e != 0) s | ((e + 112) << 23) | (m << 13) else if (m == 0) s else blk: {
        var ex: u32 = 113;
        while (m & 1024 == 0) {
            m <<= 1;
            ex -= 1;
        }
        break :blk s | (ex << 23) | ((m & 1023) << 13);
    };
    return @bitCast(f);
}

/// OCP 8-bit floats: E4M3 (no infinities; S.1111.111 is NaN) and E5M2 (IEEE-style).
fn f8(v: u8, comptime e4m3: bool) f32 {
    const mbits = if (e4m3) 3 else 2;
    const ebits = if (e4m3) 4 else 5;
    const bias: i32 = if (e4m3) 7 else 15;
    const sign: f32 = if (v & 0x80 != 0) -1.0 else 1.0;
    const e: i32 = (v >> mbits) & ((1 << ebits) - 1);
    const m: f32 = @floatFromInt(v & ((1 << mbits) - 1));
    if (e4m3 and e == 15 and v & 7 == 7) return std.math.nan(f32);
    if (!e4m3 and e == 31) return if (v & 3 == 0) sign * std.math.inf(f32) else std.math.nan(f32);
    const frac: f32 = 1 << mbits;
    if (e == 0) return sign * m / frac * std.math.pow(f32, 2.0, @floatFromInt(1 - bias));
    return sign * (1.0 + m / frac) * std.math.pow(f32, 2.0, @floatFromInt(e - bias));
}

/// An `exact` record's values as fp32, round to nearest even (SPEC §5.4, §9).
pub fn exactF32(r: *const Record, out: []f32) void {
    const b = r.parts.data;
    const dt = r.dtype.?;
    const sz = dt.size();
    for (out[0..r.numel()], 0..) |*o, i| {
        const p = b[i * sz ..];
        o.* = switch (dt) {
            .bool, .u8 => @floatFromInt(p[0]),
            .i8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
            .u16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
            .i16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
            .u32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
            .i32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
            .u64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
            .i64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
            .f16 => f16Bits(std.mem.readInt(u16, p[0..2], .little)),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, p[0..2], .little)) << 16),
            .f32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
            .f64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
            .f8_e4m3 => f8(p[0], true),
            .f8_e5m2 => f8(p[0], false),
            .f8_e8m0 => unreachable,
        };
    }
}

/// A sign vector (`signs` bits or `out_signs`) as one byte per sign, 1 = -1.
pub fn signBytes(bits: []const u8, out: []u8) void {
    for (out, 0..) |*o, i| o.* = codes.signBit(bits, i);
}

/// had_b (SPEC §7.1) on each block of `x` (stride apart): Sylvester butterflies in fp64, then / sqrt(b).
fn hadamard(x: []f64, b: usize, stride: usize) void {
    var h: usize = 1;
    while (h < b) : (h *= 2) {
        var i: usize = 0;
        while (i < b) : (i += 2 * h) for (i..i + h) |j| {
            const a = x[j * stride];
            const c = x[(j + h) * stride];
            x[j * stride] = a + c;
            x[(j + h) * stride] = a - c;
        };
    }
    const root = @sqrt(@as(f64, @floatFromInt(b)));
    for (0..b) |j| x[j * stride] /= root;
}

/// Opt-in, off default and kernel paths: original-basis rows lo..hi (SPEC §7.4) of rotated `wt`, fp64, rounded once.
pub fn original(r: *const Record, sign_in: []const u8, lo: usize, hi: usize, wt: []const f32, out: []f32, scratch: []f64) void {
    // lo, hi: multiples of rot_out; Sylvester FWHT and dense BLAS order can differ on exact-cancellation zeros (§7.4)
    const k = r.shape[1];
    const n = hi - lo;
    const x = scratch[0 .. n * k];
    for (x, wt[0 .. n * k]) |*d, s| d.* = s;
    if (r.rot_in > 1) for (0..n) |i| {
        const row = x[i * k ..][0..k];
        var j: usize = 0;
        while (j < k) : (j += r.rot_in) hadamard(row[j..], r.rot_in, 1);
        for (row, 0..) |*v, c| if (codes.signBit(sign_in, c) == 1) {
            v.* *= -1.0;
        };
    };
    if (r.rot_out > 1) {
        var i: usize = 0;
        while (i < n) : (i += r.rot_out) for (0..k) |c| hadamard(x[i * k + c ..], r.rot_out, k);
        for (0..n) |row| if (codes.signBit(r.parts.out_signs, lo + row) == 1) for (x[row * k ..][0..k]) |*v| {
            v.* *= -1.0;
        };
    }
    for (out[0 .. n * k], x) |*o, v| o.* = @floatCast(v);
}

test "FITQ decode: a Hadamard block is orthonormal and its own inverse" {
    var x = [_]f64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    hadamard(&x, 8, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 36.0 / @sqrt(8.0)), x[0], 1e-12);
    hadamard(&x, 8, 1);
    for (x, 1..) |v, i| try std.testing.expectApproxEqAbs(@as(f64, @floatFromInt(i)), v, 1e-12);
}

test "FITQ decode: exact dtypes convert as SPEC §5.4 says" {
    try std.testing.expectEqual(@as(f32, 448.0), f8(0x7E, true));
    try std.testing.expect(std.math.isNan(f8(0xFF, true)));
    try std.testing.expectEqual(-std.math.inf(f32), f8(0xFC, false));
    try std.testing.expectEqual(@as(f32, 0.001953125), f8(0x01, true));
    try std.testing.expectEqual(@as(f32, 5.9604645e-8), f16Bits(0x0001));
    try std.testing.expectEqual(@as(f32, -2.0), f16Bits(0xC000));
}
