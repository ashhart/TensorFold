//! Qwen3.8-27B NVFP4 W4A16 gate/up prefill: prompt_lean's decode, packed tiles and K16 sums as an exact contract.
const std = @import("std");

/// Inputs one E4M3 block scale covers.
pub const group = 16;
/// Inputs one mma.sync K16 step sums: a step reads one block scale.
pub const k_step = 16;
/// Inputs a packed tile group holds (four block scales, four steps); K must be a whole number of them.
pub const k_tile = 64;
/// Weight rows a packed word tile holds.
pub const row_tile = 64;
/// Weight rows are padded to whole 128-row blocks, as qmm.pack pads them.
pub const row_pad = 128;
/// Features of one gate/up pair tile: the pair launch takes whole tiles only.
pub const pair_features = 128;
/// Qwen3.8-27B's dense MLP: gate and up each map `hidden` inputs to `intermediate` features.
pub const hidden = 5120;
pub const intermediate = 17408;

pub const Error = error{
    W4a16Shape,
    W4a16NonMultipleK,
    W4a16Pair,
    W4a16Buffer,
    W4a16ScaleNan,
    W4a16Activation,
    W4a16Global,
};

const max_dim: usize = std.math.maxInt(i32);

/// Weight rows as stored on the device: n rounded up to whole 128-row blocks.
pub fn padded(n: usize) usize {
    return (n + row_pad - 1) / row_pad * row_pad;
}

/// One projection: `rows` prompt rows of `k` bf16 inputs times an [n, k] NVFP4 weight.
pub const Shape = struct {
    rows: usize,
    n: usize,
    k: usize,

    /// The launch's geometry: nonzero, i32 arguments, and K in whole 64-input tiles (no partial tile is read).
    pub fn check(s: Shape) Error!void {
        if (s.rows == 0 or s.n == 0 or s.k == 0) return error.W4a16Shape;
        if (s.rows > max_dim or s.n > max_dim or s.k > max_dim or padded(s.n) > max_dim) return error.W4a16Shape;
        if (s.k % k_tile != 0) return error.W4a16NonMultipleK;
    }

    /// Checkpoint codes: [n, k/2] bytes, input 2j in byte j's low nibble.
    pub fn codeBytes(s: Shape) usize {
        return s.n * s.k / 2;
    }

    /// Checkpoint block scales: [n, k/16] E4M3 bytes.
    pub fn scaleBytes(s: Shape) usize {
        return s.n * (s.k / group);
    }

    /// Packed code words: [npad/64][k/64][8][32][2] u32.
    pub fn words(s: Shape) usize {
        return padded(s.n) / row_tile * (s.k / k_tile) * 512;
    }

    /// Packed scale tiles: [npad/64][k/64][64][4] bytes.
    pub fn tileBytes(s: Shape) usize {
        return padded(s.n) * (s.k / group);
    }
};

/// A gate/up pair: one shape for both, in whole 128-feature tiles.
pub fn checkPair(gate: Shape, up: Shape) Error!void {
    try gate.check();
    try up.check();
    if (gate.rows != up.rows or gate.n != up.n or gate.k != up.k) return error.W4a16Pair;
    if (gate.n % pair_features != 0) return error.W4a16Pair;
}

/// The device's global scale: finite and nonzero, applied once to the fp32 sums.
pub fn checkGlobal(global: f32) Error!void {
    if (!std.math.isFinite(global) or global == 0) return error.W4a16Global;
}

fn bf16Value(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// fp32 to bf16 bits, nearest with ties to even (__float2bfloat16_rn on every non-NaN value).
pub fn bf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// fma.rn.bf16x2's lane on these operands, a * b + -0: an exact product of two bf16 values, rounded once to bf16.
fn mulBits(a: u16, b: u16) u16 {
    return bf16Bits(bf16Value(a) * bf16Value(b) + neg_zero);
}

const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));

/// fp4pair's bf16 for an E2M1 nibble: magnitude bits at bf16 bit 6, sign at bit 15, times 2^126 (0x7E80).
pub fn codeBits(nibble: u4) u16 {
    const n: u16 = nibble;
    return mulBits(((n & 7) << 6) | ((n & 8) << 12), 0x7E80);
}

/// fp8pair_unit's bf16 for an E4M3 scale: its bits at bf16 bit 4, times 2^120 (0x7B80); NaN bytes are refused.
pub fn scaleBits(byte: u8) Error!u16 {
    if (byte & 0x7f == 0x7f) return error.W4a16ScaleNan; // the shift reads 480 here, the native decode NaN
    const b: u16 = byte;
    return mulBits(((b & 0x7f) << 4) | ((b & 0x80) << 8), 0x7B80);
}

/// mul2's bf16 weight: the nibble's value times its block scale; every finite pair is exact in bf16 (no rounding).
pub fn weightBits(nibble: u4, scale: u8) Error!u16 {
    return mulBits(codeBits(nibble), try scaleBits(scale));
}

/// Exact sums: integers in units of 2^-266, the product of two smallest bf16 subnormals.
const Fixed = i576;
const unit_exp = -266;

fn fixedProduct(x: u16, w: u16) Fixed {
    const a = parts(x);
    const b = parts(w);
    const mag: Fixed = @as(Fixed, a.sig * b.sig) << @intCast(a.exp + b.exp - unit_exp);
    return if ((x ^ w) & 0x8000 != 0) -mag else mag;
}

/// A finite bf16 as sig * 2^exp, exp >= -133.
fn parts(h: u16) struct { sig: u32, exp: i32 } {
    const e: i32 = (h >> 7) & 0xff;
    const m: u32 = h & 0x7f;
    return if (e == 0) .{ .sig = m, .exp = -133 } else .{ .sig = m | 0x80, .exp = e - 134 };
}

fn fixedF32(v: f32) Fixed {
    const u: u32 = @bitCast(v);
    const e: i32 = @intCast((u >> 23) & 0xff);
    const m: u32 = u & 0x7f_ffff;
    const sig: u32 = if (e == 0) m else m | 0x80_0000;
    const exp: i32 = if (e == 0) -149 else e - 150;
    const mag: Fixed = @as(Fixed, sig) << @intCast(exp - unit_exp);
    return if (u >> 31 != 0) -mag else mag;
}

/// An exact sum rounded once to fp32, nearest with ties to even; an exact zero is +0, as an fp32 add gives.
fn roundF32(s: Fixed) f32 {
    if (s == 0) return 0;
    const a: u576 = @intCast(if (s < 0) -s else s);
    const bits: i32 = 576 - @as(i32, @clz(a));
    const sub_lsb = -149 - unit_exp; // the fp32 subnormal step's position
    const drop: u10 = @intCast(@max(bits - 24, sub_lsb));
    var q = a >> drop;
    const rem = a - (q << drop);
    const half = @as(u576, 1) << (drop - 1);
    if (rem > half or (rem == half and q & 1 == 1)) q += 1;
    const v = std.math.ldexp(@as(f64, @floatFromInt(@as(u64, @intCast(q)))), @as(i32, drop) + unit_exp);
    const r: f32 = if (v >= 0x1p128) std.math.inf(f32) else @floatCast(v);
    return if (s < 0) -r else r;
}

/// One K16 step: the accumulator plus the step's 16 exact products, rounded once to fp32; inf stays inf.
pub fn step(acc: f32, x: *const [k_step]u16, w: *const [k_step]u16) f32 {
    if (!std.math.isFinite(acc)) return acc;
    var s = fixedF32(acc);
    for (x, w) |a, b| s += fixedProduct(a, b);
    return roundF32(s);
}

/// The epilogue's fp32 product: the sum times the global scale in one fp32 multiply (the lean f32 output).
pub fn finishF32(acc: f32, global: f32) f32 {
    return acc * global;
}

/// The bf16 epilogue: __float2bfloat16_rn(sum * global), the gate or up value the pair's SwiGLU reads.
pub fn finishBf16(acc: f32, global: f32) u16 {
    return bf16Bits(finishF32(acc, global));
}

/// Where cuda.nvfp4.packWords puts input `i` of row `r`: a word index and the nibble's shift in it.
pub const Place = struct { word: usize, shift: u5 };

/// Word [r/64][i/64][r%64/8][lane][i%64/32]; lane (r%8)*4 + (i/2)%4; nibble (i%32)/8 + 4*(i%2).
pub fn wordAt(k: usize, r: usize, i: usize) Place {
    const w = i % 32;
    const lane = (r % 8) * 4 + ((w >> 1) & 3);
    const nib = (w >> 3) + 4 * (w & 1);
    const idx = ((((r / row_tile) * (k / k_tile) + i / k_tile) * 8 + (r % row_tile) / 8) * 32 + lane) * 2 + (i % k_tile) / 32;
    return .{ .word = idx, .shift = @intCast(4 * nib) };
}

/// Where cuda.nvfp4.packScales puts block `blk` of row `r`: [r/64][blk/4][r%64][blk%4].
pub fn scaleAt(k: usize, r: usize, blk: usize) usize {
    return (((r / row_tile) * (k / k_tile) + blk / 4) * row_tile + r % row_tile) * 4 + blk % 4;
}

/// Checkpoint codes and scales as the device tiles them, rows past n zero.
pub fn pack(s: Shape, codes: []const u8, scales: []const u8, words: []u32, tiles: []u8) Error!void {
    try s.check();
    if (codes.len != s.codeBytes() or scales.len != s.scaleBytes()) return error.W4a16Buffer;
    if (words.len != s.words() or tiles.len != s.tileBytes()) return error.W4a16Buffer;
    @memset(words, 0);
    @memset(tiles, 0);
    for (0..s.n) |r| {
        for (0..s.k) |i| {
            const p = wordAt(s.k, r, i);
            words[p.word] |= @as(u32, nibbleAt(codes, s.k, r, i)) << p.shift;
        }
        for (0..s.k / group) |blk| tiles[scaleAt(s.k, r, blk)] = scales[r * (s.k / group) + blk];
    }
}

fn nibbleAt(codes: []const u8, k: usize, r: usize, i: usize) u4 {
    const byte = codes[r * (k / 2) + i / 2];
    return @truncate(if (i & 1 == 0) byte else byte >> 4);
}

/// Prompt rows `ldx` bf16 apart, the first k of each finite (the kernel would carry inf or NaN into every sum).
fn checkRows(s: Shape, x: []const u16, ldx: usize) Error!void {
    if (ldx < s.k) return error.W4a16Buffer;
    const last = std.math.mul(usize, s.rows - 1, ldx) catch return error.W4a16Buffer;
    if (x.len < (std.math.add(usize, last, s.k) catch return error.W4a16Buffer)) return error.W4a16Buffer;
    for (0..s.rows) |m| for (x[m * ldx ..][0..s.k]) |h| {
        if (h & 0x7f80 == 0x7f80) return error.W4a16Activation;
    };
}

/// The scalar reference: fp32 sums [rows, n] from the checkpoint's own codes and scales, row-major.
pub fn sumsScalar(s: Shape, x: []const u16, ldx: usize, codes: []const u8, scales: []const u8, out: []f32) Error!void {
    try s.check();
    try checkRows(s, x, ldx);
    if (codes.len != s.codeBytes() or scales.len != s.scaleBytes() or out.len != s.rows * s.n) return error.W4a16Buffer;
    for (scales) |b| _ = try scaleBits(b);
    var w: [k_step]u16 = undefined;
    for (0..s.n) |r| {
        for (0..s.rows) |m| out[m * s.n + r] = 0;
        for (0..s.k / k_step) |t| {
            const sb = scales[r * (s.k / group) + t];
            for (&w, 0..) |*o, j| o.* = try weightBits(nibbleAt(codes, s.k, r, t * k_step + j), sb);
            for (0..s.rows) |m| {
                const o = &out[m * s.n + r];
                o.* = step(o.*, x[m * ldx + t * k_step ..][0..k_step], &w);
            }
        }
    }
}

/// The tiled reference: the same sums read as prompt_lean reads them, word pair by lane, scales four to a word.
pub fn sumsTiled(s: Shape, x: []const u16, ldx: usize, words: []const u32, tiles: []const u8, out: []f32) Error!void {
    try s.check();
    try checkRows(s, x, ldx);
    if (words.len != s.words() or tiles.len != s.tileBytes() or out.len != s.rows * s.n) return error.W4a16Buffer;
    for (tiles) |b| _ = try scaleBits(b);
    const kg = s.k / k_tile;
    @memset(out, 0);
    for (0..padded(s.n) / row_tile) |t| for (0..kg) |g| for (0..8) |j| {
        // one warp column of 8 rows: lane l/4 picks the row, l%4 its four input pairs in each step
        var w: [8][4][k_step]u16 = undefined;
        for (0..32) |lane| {
            const row = t * row_tile + j * 8 + lane / 4;
            const at = (((t * kg + g) * 8 + j) * 32 + lane) * 2;
            const sb = tiles[((t * kg + g) * row_tile + row % row_tile) * 4 ..][0..4];
            for (0..4) |kt| {
                const word = words[at + kt / 2];
                const q: u5 = @intCast(kt & 1);
                const sv = try scaleBits(sb[kt]);
                const l = 2 * (lane & 3);
                // e2m1_pairs: b0 holds nibbles 2q, 2q+4 (inputs l, l+1), b1 nibbles 2q+1, 2q+5 (inputs l+8, l+9)
                const nibs = [4]u5{ 2 * q, 2 * q + 4, 2 * q + 1, 2 * q + 5 };
                for (nibs, [4]usize{ l, l + 1, l + 8, l + 9 }) |p, i| {
                    const code: u4 = @truncate(word >> (4 * p));
                    w[lane / 4][kt][i] = mulBits(codeBits(code), sv);
                }
            }
        }
        for (0..8) |c| {
            const row = t * row_tile + j * 8 + c;
            if (row >= s.n) continue;
            for (0..s.rows) |m| for (0..4) |kt| {
                const o = &out[m * s.n + row];
                o.* = step(o.*, x[m * ldx + g * k_tile + kt * k_step ..][0..k_step], &w[c][kt]);
            };
        }
    };
}

/// The bf16 outputs [rows, n] of fp32 sums under one global scale.
pub fn finishRows(sums: []const f32, global: f32, out: []u16) Error!void {
    try checkGlobal(global);
    if (out.len != sums.len) return error.W4a16Buffer;
    for (sums, out) |a, *o| o.* = finishBf16(a, global);
}

/// One packed NVFP4 projection as the prefill pair reads it.
pub const Packed = struct { words: []const u32, tiles: []const u8, global: f32 };

/// The pair's bf16 gate and up products [rows, n] from packed weights: the values its SwiGLU epilogue reads.
pub fn gateUp(a: std.mem.Allocator, s: Shape, x: []const u16, ldx: usize, gate: Packed, up: Packed, gate_out: []u16, up_out: []u16) !void {
    try checkPair(s, s);
    try checkGlobal(gate.global);
    try checkGlobal(up.global);
    if (gate_out.len != s.rows * s.n or up_out.len != s.rows * s.n) return error.W4a16Buffer;
    const n = s.rows * s.n;
    const sums = try a.alloc(f32, std.math.mul(usize, n, 2) catch return error.W4a16Buffer);
    defer a.free(sums);
    // both projections are summed, so every buffer and scale is checked, before either output is written
    try sumsTiled(s, x, ldx, gate.words, gate.tiles, sums[0..n]);
    try sumsTiled(s, x, ldx, up.words, up.tiles, sums[n..]);
    try finishRows(sums[0..n], gate.global, gate_out);
    try finishRows(sums[n..], up.global, up_out);
}

test {
    _ = @import("w4a16_gate_up_test.zig");
}
