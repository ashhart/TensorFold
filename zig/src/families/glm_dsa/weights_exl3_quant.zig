//! On-load quantization and packing helpers for BF16/FP8/INT4 core dense weights in GLM-5.3 EXL3 checkpoints.
const std = @import("std");
const platform = @import("sys");
const ex = @import("../../core/exlr8.zig");
const sr = @import("shard_reader.zig");
const pack = ex.pack;

pub const CoreQuant = enum { bf16, fp8, int4 };
pub const dense_int4_tile: u32 = 14;
pub const dense_fp8_tile: u32 = 15;

pub fn align64(v: usize) usize {
    return std.mem.alignForward(usize, v, 64);
}

pub fn putFromReader(p: *pack.Pack, ck: *sr.ShardReader, loc: sr.TensorLoc) !u64 {
    const at = align64(p.bytes.items.len);
    try p.bytes.resize(p.gpa, at + loc.len);
    try ck.readInto(loc, p.bytes.items[at..][0..loc.len]);
    return at;
}

pub fn coreQuantMode() CoreQuant {
    const v = platform.c.getenv("GLM_CORE_QUANT") orelse return .int4;
    const s = std.mem.span(v);
    if (std.mem.eql(u8, s, "bf16")) return .bf16;
    if (std.mem.eql(u8, s, "fp8")) return .fp8;
    return .int4;
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact round-to-nearest-even OCP FP8 E4M3FN encoding matching `tf_e4m3` in exlr8_dense.metal / mla.metal.
inline fn f32ToE4m3(x: f32) u8 {
    const sign: u8 = if (x < 0.0) 0x80 else 0;
    const a: f32 = @abs(x);
    if (a >= 448.0) return sign | 0x7E;
    if (a < 0.015625) {
        // Subnormal: step is 2^-9 = 1/512; round to nearest even.
        const scaled = a * 512.0;
        const fl = @floor(scaled);
        const frac = scaled - fl;
        var q: u32 = @intFromFloat(fl);
        if (frac > 0.5 or (frac == 0.5 and (q & 1) == 1)) q += 1;
        return sign | @as(u8, @intCast(@min(q, 8)));
    }
    var b: u32 = @bitCast(a);
    b += 0x7FFFF + ((b >> 20) & 1);
    const exp = (b >> 23) - 120;
    const mant = (b >> 20) & 7;
    const mag: u8 = @intCast(@min((exp << 3) | mant, 0x7E));
    return sign | mag;
}

fn quantizeFp8Tiled(src: []const u16, dst_w: []u32, dst_s: []f32, out: usize, in: usize) void {
    const n_tiles = (out + 31) / 32;
    const k_tiles = in / 16;
    @memset(dst_w, 0);
    for (0..n_tiles) |nt| {
        const tile_base = nt * k_tiles * 128;
        for (0..32) |rr| {
            const r = nt * 32 + rr;
            if (r >= out) break;
            const row = src[r * in ..][0..in];
            var amax: f32 = 0.0;
            for (row) |bits| {
                const a = @abs(bf16ToF32(bits));
                if (a > amax) amax = a;
            }
            const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            dst_s[r] = scale;
            const g = rr >> 3;
            const hy = rr & 7;
            const r_off = g * 32 + hy * 4;
            for (0..k_tiles) |kt| {
                const base = tile_base + kt * 128 + r_off;
                const col0 = kt * 16;
                for (0..4) |q| {
                    const c = col0 + q * 4;
                    const b0: u32 = f32ToE4m3(bf16ToF32(row[c + 0]) * inv);
                    const b1: u32 = f32ToE4m3(bf16ToF32(row[c + 1]) * inv);
                    const b2: u32 = f32ToE4m3(bf16ToF32(row[c + 2]) * inv);
                    const b3: u32 = f32ToE4m3(bf16ToF32(row[c + 3]) * inv);
                    dst_w[base + q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
        }
    }
}

fn quantizeInt4Tiled(src: []const u16, dst_w: []u32, dst_s: []u16, out: usize, in: usize) void {
    const n_tiles = (out + 31) / 32;
    const k_tiles = in / 32;
    @memset(dst_w, 0x88888888);
    @memset(dst_s, 0);
    for (0..n_tiles) |nt| {
        const w_tile_base = nt * k_tiles * 128;
        const s_tile_base = nt * k_tiles * 32;
        for (0..32) |rr| {
            const r = nt * 32 + rr;
            if (r >= out) break;
            const row = src[r * in ..][0..in];
            const g = rr >> 3;
            const hy = rr & 7;
            const r_off = g * 32 + hy * 4;
            for (0..k_tiles) |kt| {
                const grp = row[kt * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (grp) |bits| {
                    const a = @abs(bf16ToF32(bits));
                    if (a > amax) amax = a;
                }
                const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
                const scale_f16: f16 = @floatCast(scale_f32);
                const real_s: f32 = @floatCast(scale_f16);
                const inv: f32 = if (real_s > 0.0) 1.0 / real_s else 0.0;
                dst_s[s_tile_base + kt * 32 + rr] = @bitCast(scale_f16);
                const base = w_tile_base + kt * 128 + r_off;
                for (0..4) |q| {
                    var word: u32 = 0;
                    inline for (0..4) |j| {
                        const v_lo = @round(bf16ToF32(grp[q * 4 + j]) * inv);
                        const q_lo: u32 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v_lo, -8.0, 7.0))) + 8);
                        word |= q_lo << @intCast(j * 4);
                        const v_hi = @round(bf16ToF32(grp[16 + q * 4 + j]) * inv);
                        const q_hi: u32 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v_hi, -8.0, 7.0))) + 8);
                        word |= q_hi << @intCast(16 + j * 4);
                    }
                    dst_w[base + q] = word;
                }
            }
        }
    }
}

fn quantizeFp8RowsRange(src: []const u16, dst_w: []u8, dst_s: []f32, in: usize, r0: usize, r1: usize) void {
    for (r0..r1) |r| {
        const row = src[r * in ..][0..in];
        var amax: f32 = 0.0;
        for (row) |bits| {
            const a = @abs(bf16ToF32(bits));
            if (a > amax) amax = a;
        }
        const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
        const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
        dst_s[r] = scale;
        const out_row = dst_w[r * in ..][0..in];
        for (row, out_row) |bits, *o| {
            o.* = f32ToE4m3(bf16ToF32(bits) * inv);
        }
    }
}

fn quantizeInt4RowsRange(src: []const u16, dst_w: []u8, dst_s: []u16, in: usize, r0: usize, r1: usize) void {
    const groups = in / 32;
    const half_in = in / 2;
    for (r0..r1) |r| {
        const row = src[r * in ..][0..in];
        const w_row = dst_w[r * half_in ..][0..half_in];
        const s_row = dst_s[r * groups ..][0..groups];
        for (0..groups) |g| {
            const grp = row[g * 32 ..][0..32];
            var amax: f32 = 0.0;
            for (grp) |bits| {
                const a = @abs(bf16ToF32(bits));
                if (a > amax) amax = a;
            }
            // tf_dense_weights decodes: float(int((q >> 4n) & 15) - 8) * s -> signed range [-8, +7]
            const scale_f32: f32 = if (amax > 0.0) amax / 7.0 else 0.0;
            const scale_f16: f16 = @floatCast(scale_f32);
            const real_s: f32 = @floatCast(scale_f16);
            const inv: f32 = if (real_s > 0.0) 1.0 / real_s else 0.0;
            s_row[g] = @bitCast(scale_f16);
            for (0..16) |p_idx| {
                const v0 = @round(bf16ToF32(grp[2 * p_idx]) * inv);
                const v1 = @round(bf16ToF32(grp[2 * p_idx + 1]) * inv);
                const q0: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v0, -8.0, 7.0))) + 8);
                const q1: u8 = @intCast(@as(i32, @intFromFloat(std.math.clamp(v1, -8.0, 7.0))) + 8);
                w_row[g * 16 + p_idx] = q0 | (q1 << 4);
            }
        }
    }
}

pub fn quantizeFp8Block(src: []const u16, dst_w: []u8, dst_s: []f32, out: usize, in: usize) void {
    const ob = (out + 127) / 128;
    const ib = (in + 127) / 128;
    for (0..ob) |bo| {
        const r0 = bo * 128;
        const r1 = @min(r0 + 128, out);
        for (0..ib) |bi| {
            const c0 = bi * 128;
            const c1 = @min(c0 + 128, in);
            var amax: f32 = 0.0;
            for (r0..r1) |r| {
                const row = src[r * in + c0 .. r * in + c1];
                for (row) |bits| {
                    const a = @abs(bf16ToF32(bits));
                    if (a > amax) amax = a;
                }
            }
            const scale: f32 = if (amax > 0.0) amax / 448.0 else 1.0;
            const inv: f32 = if (amax > 0.0) 448.0 / amax else 0.0;
            dst_s[bo * ib + bi] = scale;
            for (r0..r1) |r| {
                const row = src[r * in + c0 .. r * in + c1];
                const out_row = dst_w[r * in + c0 .. r * in + c1];
                for (row, out_row) |bits, *o| {
                    o.* = f32ToE4m3(bf16ToF32(bits) * inv);
                }
            }
        }
    }
}

pub fn putBf16Rows(p: *pack.Pack, ck: *sr.ShardReader, loc: sr.TensorLoc, out: usize, in: usize, y_col: u32) !pack.Rows {
    if (!loc.is(.bf16, &.{ out, in })) return error.UnexpectedTensor;
    const w_off = try putFromReader(p, ck, loc);
    const job_idx: u32 = @intCast(p.dense_jobs.items.len);
    try p.dense_jobs.append(p.gpa, .{
        .format = @backingInt(ex.dense.Format.bf16),
        .out0 = 0,
        .outs = @intCast(out),
        .in0 = 0,
        .ins = @intCast(in),
        .out_total = @intCast(out),
        .in_total = @intCast(in),
        .x_col = 0,
        .y_col = y_col,
        .w = w_off,
        .s = 0,
    });
    return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
}

pub fn putQuantRows(p: *pack.Pack, ck: *sr.ShardReader, loc: sr.TensorLoc, out: usize, in: usize, y_col: u32, mode: CoreQuant) !pack.Rows {
    if (mode == .bf16) return putBf16Rows(p, ck, loc, out, in, y_col);
    if (!loc.is(.bf16, &.{ out, in })) return error.UnexpectedTensor;
    const raw = try p.gpa.alignedAlloc(u8, .@"16", loc.len);
    defer p.gpa.free(raw);
    try ck.readInto(loc, raw);
    const src: []const u16 = std.mem.bytesAsSlice(u16, raw);

    if (mode == .int4 and (in % 512 == 0)) {
        const n_tiles = (out + 31) / 32;
        const k_tiles = in / 32;
        const w_bytes = n_tiles * k_tiles * 512;
        const s_bytes = n_tiles * k_tiles * 64;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, p.bytes.items[w_off..][0..w_bytes]));
        const dst_s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.bytes.items[s_off..][0..s_bytes]));
        quantizeInt4Tiled(src, dst_w, dst_s, out, in);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = dense_int4_tile,
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }
    if (mode == .int4 and (in % 128 == 0)) {
        const w_bytes = out * (in / 2);
        const s_bytes = out * (in / 32) * 2;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w = p.bytes.items[w_off..][0..w_bytes];
        const dst_s: []u16 = @alignCast(std.mem.bytesAsSlice(u16, p.bytes.items[s_off..][0..s_bytes]));
        quantizeInt4RowsRange(src, dst_w, dst_s, in, 0, out);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = @backingInt(ex.dense.Format.int4),
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }

    if (in % 128 == 0) {
        const n_tiles = (out + 31) / 32;
        const k_tiles = in / 16;
        const w_bytes = n_tiles * k_tiles * 512;
        const s_bytes = out * 4;
        const w_off = align64(p.bytes.items.len);
        const s_off = align64(w_off + w_bytes);
        try p.bytes.resize(p.gpa, s_off + s_bytes);
        const dst_w: []u32 = @alignCast(std.mem.bytesAsSlice(u32, p.bytes.items[w_off..][0..w_bytes]));
        const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
        quantizeFp8Tiled(src, dst_w, dst_s, out, in);
        const job_idx: u32 = @intCast(p.dense_jobs.items.len);
        try p.dense_jobs.append(p.gpa, .{
            .format = dense_fp8_tile,
            .out0 = 0,
            .outs = @intCast(out),
            .in0 = 0,
            .ins = @intCast(in),
            .out_total = @intCast(out),
            .in_total = @intCast(in),
            .x_col = 0,
            .y_col = y_col,
            .w = w_off,
            .s = s_off,
        });
        return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
    }

    const w_bytes = out * in;
    const s_bytes = out * 4;
    const w_off = align64(p.bytes.items.len);
    const s_off = align64(w_off + w_bytes);
    try p.bytes.resize(p.gpa, s_off + s_bytes);
    const dst_w = p.bytes.items[w_off..][0..w_bytes];
    const dst_s: []f32 = @alignCast(std.mem.bytesAsSlice(f32, p.bytes.items[s_off..][0..s_bytes]));
    quantizeFp8RowsRange(src, dst_w, dst_s, in, 0, out);
    const job_idx: u32 = @intCast(p.dense_jobs.items.len);
    try p.dense_jobs.append(p.gpa, .{
        .format = @backingInt(ex.dense.Format.fp8_row),
        .out0 = 0,
        .outs = @intCast(out),
        .in0 = 0,
        .ins = @intCast(in),
        .out_total = @intCast(out),
        .in_total = @intCast(in),
        .x_col = 0,
        .y_col = y_col,
        .w = w_off,
        .s = s_off,
    });
    return .{ .job = job_idx, .in = @intCast(in), .out = @intCast(out) };
}

test "f32ToE4m3 encodes zero, max, saturation and sign" {
    try std.testing.expectEqual(@as(u8, 0x00), f32ToE4m3(0.0));
    try std.testing.expectEqual(@as(u8, 0x38), f32ToE4m3(1.0));
    try std.testing.expectEqual(@as(u8, 0xb8), f32ToE4m3(-1.0));
    try std.testing.expectEqual(@as(u8, 0x7e), f32ToE4m3(448.0));
    try std.testing.expectEqual(@as(u8, 0x7e), f32ToE4m3(1000.0));
    try std.testing.expectEqual(@as(u8, 0xfe), f32ToE4m3(-1000.0));
}

test "quantizeInt4Tiled round-trips exact integer multiples of group scale" {
    const out: usize = 32;
    const in: usize = 32;
    var src: [out * in]u16 = @splat(0);
    for (0..out) |r| {
        const s: f32 = 0.25 * @as(f32, @floatFromInt((r % 4) + 1));
        for (0..in) |c| {
            const q: i32 = @as(i32, @intCast(c % 15)) - 7;
            const v: f32 = @as(f32, @floatFromInt(q)) * s;
            src[r * in + c] = @intCast(@as(u32, @bitCast(v)) >> 16);
        }
    }
    var dst_w: [128]u32 = undefined;
    var dst_s: [32]u16 = undefined;
    quantizeInt4Tiled(&src, &dst_w, &dst_s, out, in);
    for (0..out) |r| {
        const g = r >> 3;
        const hy = r & 7;
        const r_off = g * 32 + hy * 4;
        const scale: f32 = @floatCast(@as(f16, @bitCast(dst_s[r])));
        for (0..in) |c| {
            const q_idx = (c & 15) >> 2;
            const lane = c & 3;
            const shift: u5 = @intCast(lane * 4 + (if (c >= 16) @as(usize, 16) else 0));
            const nib: i32 = @as(i32, @intCast((dst_w[r_off + q_idx] >> shift) & 15)) - 8;
            const got: f32 = @as(f32, @floatFromInt(nib)) * scale;
            const want: f32 = bf16ToF32(src[r * in + c]);
            try std.testing.expectApproxEqAbs(want, got, 1e-3);
        }
    }
}

test "quantizeFp8Tiled preserves row scale and padded zero rows" {
    const out: usize = 3;
    const in: usize = 16;
    var src: [out * in]u16 = @splat(0);
    for (0..out) |r| {
        for (0..in) |c| {
            const v: f32 = if (c == 0) @as(f32, @floatFromInt(r + 1)) * 2.0 else 0.0;
            src[r * in + c] = @intCast(@as(u32, @bitCast(v)) >> 16);
        }
    }
    var dst_w: [128]u32 = undefined;
    var dst_s: [out]f32 = undefined;
    quantizeFp8Tiled(&src, &dst_w, &dst_s, out, in);
    for (0..out) |r| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(r + 1)) * 2.0 / 448.0, dst_s[r], 1e-6);
        const w0: u8 = @intCast(dst_w[r * 4] & 0xff);
        try std.testing.expectEqual(@as(u8, 0x7e), w0);
    }
    try std.testing.expectEqual(@as(u32, 0), dst_w[out * 4]);
}
