//! Bit-exact GGUF dequantization and host row projection for dense dtypes and the ten plain GGML quants.
const std = @import("std");
const g = @import("gguf.zig");
const blocks = @import("gguf_repack_blocks.zig");
const Kind = g.TensorKind;

/// Converts an IEEE 754 binary16 bit pattern to f32 without precision loss.
pub inline fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// Converts a bfloat16 bit pattern to f32 (exact upper-16-bit shift).
pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Converts a finite f32 to bfloat16 using round-to-nearest-even.
pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7fff +% lsb) >> 16);
}

fn readF16(b: []const u8, at: usize) f64 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[at..][0..2], .little))));
}

fn sixBit(q: []const u8, idx: usize) struct { s: u8, m: u8 } {
    if (idx < 4) return .{ .s = q[idx] & 63, .m = q[idx + 4] & 63 };
    return .{
        .s = (q[idx + 4] & 15) | ((q[idx - 4] >> 6) << 4),
        .m = (q[idx + 4] >> 4) | ((q[idx] >> 6) << 4),
    };
}

/// Decodes a single validated block of any supported dense or plain GGML quant kind into `dst`.
pub fn dequantizeBlock(kind: Kind, src: []const u8, dst: []f32) !void {
    const layout = kind.block();
    if (src.len != layout.bytes or dst.len != layout.values) return error.InvalidBlockLength;
    switch (kind) {
        .f32 => dst[0] = @bitCast(std.mem.readInt(u32, src[0..4], .little)),
        .f16 => dst[0] = f16ToF32(std.mem.readInt(u16, src[0..2], .little)),
        .bf16 => dst[0] = bf16ToF32(std.mem.readInt(u16, src[0..2], .little)),
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k, .q3_k, .q2_k => {
            try blocks.validate(kind, src);
            decodeValidatedBlock(kind, src, dst);
        },
        else => return error.UnsupportedDequantType,
    }
}

fn decodeValidatedBlock(kind: Kind, b: []const u8, dst: []f32) void {
    switch (kind) {
        .q8_0 => {
            const d = readF16(b, 0);
            for (0..32) |i| {
                const q: i8 = @bitCast(b[2 + i]);
                dst[i] = @floatCast(d * @as(f64, @floatFromInt(q)));
            }
        },
        .q4_0 => {
            const d = readF16(b, 0);
            for (0..16) |i| {
                const lo: i32 = @as(i32, b[2 + i] & 15) - 8;
                const hi: i32 = @as(i32, b[2 + i] >> 4) - 8;
                dst[i] = @floatCast(d * @as(f64, @floatFromInt(lo)));
                dst[i + 16] = @floatCast(d * @as(f64, @floatFromInt(hi)));
            }
        },
        .q4_1 => {
            const d = readF16(b, 0);
            const m = readF16(b, 2);
            for (0..16) |i| {
                dst[i] = @floatCast(d * @as(f64, @floatFromInt(b[4 + i] & 15)) + m);
                dst[i + 16] = @floatCast(d * @as(f64, @floatFromInt(b[4 + i] >> 4)) + m);
            }
        },
        .q5_0 => {
            const d = readF16(b, 0);
            const h = std.mem.readInt(u32, b[2..6], .little);
            for (0..16) |i| {
                const hlo: i32 = @intCast(((h >> @intCast(i)) & 1) << 4);
                const hhi: i32 = @intCast(((h >> @intCast(i + 16)) & 1) << 4);
                const lo: i32 = (@as(i32, b[6 + i] & 15) | hlo) - 16;
                const hi: i32 = (@as(i32, b[6 + i] >> 4) | hhi) - 16;
                dst[i] = @floatCast(d * @as(f64, @floatFromInt(lo)));
                dst[i + 16] = @floatCast(d * @as(f64, @floatFromInt(hi)));
            }
        },
        .q5_1 => {
            const d = readF16(b, 0);
            const m = readF16(b, 2);
            const h = std.mem.readInt(u32, b[4..8], .little);
            for (0..16) |i| {
                const hlo: u32 = ((h >> @intCast(i)) & 1) << 4;
                const hhi: u32 = ((h >> @intCast(i + 16)) & 1) << 4;
                dst[i] = @floatCast(d * @as(f64, @floatFromInt((b[8 + i] & 15) | hlo)) + m);
                dst[i + 16] = @floatCast(d * @as(f64, @floatFromInt((b[8 + i] >> 4) | hhi)) + m);
            }
        },
        .q4_k, .q5_k => {
            const d = readF16(b, 0);
            const min = readF16(b, 2);
            const q_at: usize = if (kind == .q5_k) 48 else 16;
            for (0..8) |gr| {
                const sm = sixBit(b[4..16], gr);
                const sc = d * @as(f64, @floatFromInt(sm.s));
                const mn = min * @as(f64, @floatFromInt(sm.m));
                const shift: u3 = @intCast(4 * (gr % 2));
                for (0..32) |j| {
                    var q: u32 = (b[q_at + 32 * (gr / 2) + j] >> shift) & 15;
                    if (kind == .q5_k) q |= @as(u32, (b[16 + j] >> @intCast(gr)) & 1) << 4;
                    dst[gr * 32 + j] = @floatCast(sc * @as(f64, @floatFromInt(q)) - mn);
                }
            }
        },
        .q6_k => {
            const d = readF16(b, 208);
            var scales: [16]f64 = undefined;
            for (0..16) |gr| {
                const s: i8 = @bitCast(b[192 + gr]);
                scales[gr] = d * @as(f64, @floatFromInt(s));
            }
            for (0..2) |n| for (0..32) |j| for (0..4) |quarter| {
                const low = b[n * 64 + j + (quarter % 2) * 32];
                const l = (low >> @intCast((quarter / 2) * 4)) & 15;
                const h = (b[128 + n * 32 + j] >> @intCast(quarter * 2)) & 3;
                const idx = n * 128 + quarter * 32 + j;
                const q: i32 = @as(i32, l | (h << 4)) - 32;
                dst[idx] = @floatCast(scales[idx / 16] * @as(f64, @floatFromInt(q)));
            };
        },
        .q3_k => {
            const d = readF16(b, 108);
            var scales: [16]f64 = undefined;
            for (0..16) |gr| {
                const byte = b[96 + gr % 8];
                const low = (byte >> @intCast((gr / 8) * 4)) & 15;
                const high = (b[104 + gr % 4] >> @intCast(2 * (gr / 4))) & 3;
                const signed = @as(i16, low | (high << 4)) - 32;
                scales[gr] = d * @as(f64, @floatFromInt(signed));
            }
            for (0..2) |n| for (0..4) |run| for (0..32) |j| {
                const low = (b[32 + n * 32 + j] >> @intCast(2 * run)) & 3;
                const high = (b[j] >> @intCast(n * 4 + run)) & 1;
                const idx = n * 128 + run * 32 + j;
                const q: i32 = @as(i32, low | (high << 2)) - 4;
                dst[idx] = @floatCast(scales[idx / 16] * @as(f64, @floatFromInt(q)));
            };
        },
        .q2_k => {
            const d = readF16(b, 80);
            const min = readF16(b, 82);
            var scales: [16]f64 = undefined;
            var mins: [16]f64 = undefined;
            for (b[0..16], 0..) |v, gr| {
                scales[gr] = d * @as(f64, @floatFromInt(v & 15));
                mins[gr] = min * @as(f64, @floatFromInt(v >> 4));
            }
            for (0..2) |n| for (0..4) |run| for (0..32) |j| {
                const q = (b[16 + n * 32 + j] >> @intCast(2 * run)) & 3;
                const idx = n * 128 + run * 32 + j;
                dst[idx] = @floatCast(scales[idx / 16] * @as(f64, @floatFromInt(q)) - mins[idx / 16]);
            };
        },
        else => unreachable,
    }
}

/// Validates every block before writing, then dequantizes all elements of `src` into `dst`.
pub fn dequantizeSlice(kind: Kind, src: []const u8, dst: []f32) !void {
    const layout = kind.block();
    if (src.len == 0 or src.len % layout.bytes != 0) return error.InvalidBlockLength;
    const count = src.len / layout.bytes;
    const total = std.math.mul(usize, count, layout.values) catch return error.InvalidBlockLength;
    if (dst.len != total) return error.InvalidBlockLength;
    switch (kind) {
        .f32 => {
            for (0..count) |i| dst[i] = @bitCast(std.mem.readInt(u32, src[i * 4 ..][0..4], .little));
        },
        .f16 => {
            for (0..count) |i| dst[i] = f16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
        },
        .bf16 => {
            for (0..count) |i| dst[i] = bf16ToF32(std.mem.readInt(u16, src[i * 2 ..][0..2], .little));
        },
        .q8_0, .q4_0, .q4_1, .q5_0, .q5_1, .q4_k, .q5_k, .q6_k, .q3_k, .q2_k => {
            try blocks.validate(kind, src);
            for (0..count) |i| {
                decodeValidatedBlock(kind, src[i * layout.bytes ..][0..layout.bytes], dst[i * layout.values ..][0..layout.values]);
            }
        },
        else => return error.UnsupportedDequantType,
    }
}

/// Reads an unsigned `bits`-wide code at logical index `idx` from repacked affine words.
pub inline fn extractAffineCode(words: []const u32, bits: u8, idx: usize) u32 {
    const at = idx * bits;
    const shift: u5 = @intCast(at % 32);
    var code = words[at / 32] >> shift;
    if (@as(usize, shift) + bits > 32) {
        code |= words[at / 32 + 1] << @intCast(32 - @as(u6, shift));
    }
    return code & ((@as(u32, 1) << @intCast(bits)) - 1);
}

/// Decodes one row of a repacked affine matrix to f32 via FP64 scale*code + bias.
pub fn dequantizeAffineRow(aff: *const g.affine.Affine, row: usize, cols: usize, dst: []f32) !void {
    if (dst.len != cols or cols == 0 or cols % aff.shape.format.group != 0) return error.InvalidProjectionShape;
    const base = std.math.mul(usize, row, cols) catch return error.InvalidProjectionShape;
    if (base + cols > aff.shape.elements) return error.InvalidProjectionShape;
    const bits = aff.shape.format.bits;
    const group = aff.shape.format.group;
    for (0..cols) |c| {
        const elem = base + c;
        const gr = elem / group;
        const code = extractAffineCode(aff.words, bits, elem);
        dst[c] = @floatCast(@as(f64, aff.scales[gr]) * @as(f64, @floatFromInt(code)) + @as(f64, aff.biases[gr]));
    }
}

/// Computes exact host row dot product y = sum_k x[k] * W[row, k] over a repacked affine matrix.
pub fn dotAffineRow(aff: *const g.affine.Affine, row: usize, cols: usize, x: []const f32) !f32 {
    if (x.len != cols or cols == 0 or cols % aff.shape.format.group != 0) return error.InvalidProjectionShape;
    const base = std.math.mul(usize, row, cols) catch return error.InvalidProjectionShape;
    if (base + cols > aff.shape.elements) return error.InvalidProjectionShape;
    const bits = aff.shape.format.bits;
    const group = aff.shape.format.group;
    const groups = cols / group;
    const g0 = base / group;
    var acc: f64 = 0.0;
    for (0..groups) |gr| {
        const s: f64 = aff.scales[g0 + gr];
        const b: f64 = aff.biases[g0 + gr];
        var sum_xq: f64 = 0.0;
        var sum_x: f64 = 0.0;
        const col0 = gr * group;
        for (0..group) |j| {
            const xval: f64 = x[col0 + j];
            const code = extractAffineCode(aff.words, bits, base + col0 + j);
            sum_xq += xval * @as(f64, @floatFromInt(code));
            sum_x += xval;
        }
        acc += s * sum_xq + b * sum_x;
    }
    return @floatCast(acc);
}

/// Rows projected together, one row a vector lane.
const batch_rows = 16;

/// Projects `batch_rows` rows; each lane keeps dotAffineRow's operations and order, so the bits are the same.
fn dotAffineRows(comptime bits: u6, comptime group: usize, aff: *const g.affine.Affine, first: usize, x: []const f32, out: *[batch_rows]f32) void {
    const Lanes = @Vector(batch_rows, f64);
    const Codes = @Vector(batch_rows, u32);
    const mask: Codes = @splat((1 << bits) - 1);
    const spans = x.len / 32;
    const stride = spans * bits;
    const groups = x.len / group;
    const words = aff.words[first * stride ..][0 .. batch_rows * stride];
    const scales = aff.scales[first * groups ..][0 .. batch_rows * groups];
    const biases = aff.biases[first * groups ..][0 .. batch_rows * groups];
    var acc: Lanes = @splat(0.0);
    for (0..spans) |span| {
        var packed_codes: [bits]Codes = undefined;
        for (&packed_codes, 0..) |*lanes, k| {
            inline for (0..batch_rows) |r| lanes[r] = words[r * stride + span * bits + k];
        }
        const xs = x[span * 32 ..][0..32];
        inline for (0..32 / group) |part| {
            var sum_xq: Lanes = @splat(0.0);
            var sum_x: f64 = 0.0;
            inline for (part * group..(part + 1) * group) |j| {
                const word = j * bits / 32;
                const shift = j * bits % 32;
                var code = packed_codes[word] >> @splat(shift);
                if (shift + bits > 32) code |= packed_codes[word + 1] << @splat(32 - shift);
                const q: @Vector(batch_rows, i32) = @bitCast(code & mask);
                const xval: f64 = xs[j];
                sum_xq += @as(Lanes, @splat(xval)) * @as(Lanes, @floatFromInt(q));
                sum_x += xval;
            }
            var s: Lanes = undefined;
            var b: Lanes = undefined;
            const gr = span * (32 / group) + part;
            inline for (0..batch_rows) |r| {
                s[r] = scales[r * groups + gr];
                b[r] = biases[r * groups + gr];
            }
            acc += s * sum_xq + b * @as(Lanes, @splat(sum_x));
        }
    }
    out.* = @as(@Vector(batch_rows, f32), @floatCast(acc));
}

/// Projects whole batches of rows and returns how many; the caller projects the rest one by one.
fn projectAffineBatches(aff: *const g.affine.Affine, rows: usize, x: []const f32, out: []f32) usize {
    if (x.len % 32 != 0) return 0;
    const whole = rows - rows % batch_rows;
    const f = aff.shape.format;
    inline for (.{ .{ 2, 16 }, .{ 3, 16 }, .{ 4, 32 }, .{ 5, 32 }, .{ 6, 16 }, .{ 8, 32 } }) |shape| {
        if (f.bits == shape[0] and f.group == shape[1]) {
            var r: usize = 0;
            while (r < whole) : (r += batch_rows) dotAffineRows(shape[0], shape[1], aff, r, x, out[r..][0..batch_rows]);
            return whole;
        }
    }
    return 0;
}

/// Computes out[r] = dot(W[r, :], x[:]) for repacked affine W[rows, cols].
pub fn projectAffine(aff: *const g.affine.Affine, rows: usize, cols: usize, x: []const f32, out: []f32) !void {
    if (out.len != rows or x.len != cols or cols == 0) return error.InvalidProjectionShape;
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidProjectionShape;
    if (total != aff.shape.elements) return error.InvalidProjectionShape;
    for (projectAffineBatches(aff, rows, x, out)..rows) |r| {
        out[r] = try dotAffineRow(aff, r, cols, x);
    }
}

/// Computes out[r] = dot(W[r, :], x[:]) for dense F32/F16/BF16 matrix W[rows, cols].
pub fn projectDense(kind: Kind, weights: []const u8, rows: usize, cols: usize, x: []const f32, out: []f32) !void {
    if (out.len != rows or x.len != cols or cols == 0) return error.InvalidProjectionShape;
    const elem_bytes: usize = switch (kind) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => return error.UnsupportedDequantType,
    };
    const need = std.math.mul(usize, std.math.mul(usize, rows, cols) catch return error.InvalidProjectionShape, elem_bytes) catch return error.InvalidProjectionShape;
    if (weights.len != need) return error.InvalidProjectionShape;
    for (0..rows) |r| {
        const row_bytes = weights[r * cols * elem_bytes ..][0 .. cols * elem_bytes];
        var acc: f64 = 0.0;
        switch (kind) {
            .f32 => for (0..cols) |c| {
                const w: f32 = @bitCast(std.mem.readInt(u32, row_bytes[c * 4 ..][0..4], .little));
                acc += @as(f64, w) * @as(f64, x[c]);
            },
            .f16 => for (0..cols) |c| {
                const w: f32 = f16ToF32(std.mem.readInt(u16, row_bytes[c * 2 ..][0..2], .little));
                acc += @as(f64, w) * @as(f64, x[c]);
            },
            .bf16 => for (0..cols) |c| {
                const w: f32 = bf16ToF32(std.mem.readInt(u16, row_bytes[c * 2 ..][0..2], .little));
                acc += @as(f64, w) * @as(f64, x[c]);
            },
            else => unreachable,
        }
        out[r] = @floatCast(acc);
    }
}
