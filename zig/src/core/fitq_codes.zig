//! FITQ 1.0 code types (SPEC §6): constants, value words, ring decoding and §6.7 value arithmetic.

const std = @import("std");

pub const Code = enum {
    t2,
    t2p5,
    t3,
    t3p5,
    t4,
    t5,
    t6,

    /// Parses a FITQ 1.0 public code name (`t2` .. `t6`).
    pub fn parse(text: []const u8) ?Code {
        return std.meta.stringToEnum(Code, text);
    }

    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    pub fn spec(c: Code) Spec {
        return specs[@backingInt(c)];
    }

    /// True for FITQ 1.0 split-trellis V=4 codes (`t3p5`, `t4`, `t5`, `t6`).
    pub fn isSplitTrellis(c: Code) bool {
        return c.spec().f_bits > 0;
    }
};

/// A code type's constants (SPEC §6.1): half_bits = 2 * bpw, centre = centre256 / 256, all V=4.
pub const Spec = struct {
    half_bits: u8,
    V: u8,
    L: u8,
    kS: u8,
    W: u8,
    centre256: i32,
    kS_c: u8 = 0,
    f_bits: u8 = 0,
    n_nibbles: u8 = 0,
    sc: u8 = 0,
    delta: u8 = 0,

    pub fn centre(s: Spec) f64 {
        return @as(f64, @floatFromInt(s.centre256)) / 256.0;
    }
};

const specs = [_]Spec{
    // FITQ 1.0 unified low-bit SyAv codes (K_T2, centre 32347/256)
    .{ .half_bits = 4, .V = 4, .L = 32, .kS = 8, .W = 16, .centre256 = 32347 },
    .{ .half_bits = 5, .V = 4, .L = 32, .kS = 10, .W = 20, .centre256 = 32347 },
    .{ .half_bits = 6, .V = 4, .L = 32, .kS = 12, .W = 24, .centre256 = 32347 },
    // FITQ 1.0 split-trellis V=4 codes (SPEC §6.5a, §6.6: t3p5 Q2, t4/t5/t6 Q3)
    .{ .half_bits = 7, .V = 4, .L = 24, .kS = 14, .W = 28, .centre256 = 5376, .kS_c = 6, .f_bits = 2, .n_nibbles = 2, .sc = 1, .delta = 4 },
    .{ .half_bits = 8, .V = 4, .L = 32, .kS = 16, .W = 32, .centre256 = 7296, .kS_c = 8, .f_bits = 2, .n_nibbles = 3, .sc = 1, .delta = 4 },
    .{ .half_bits = 10, .V = 4, .L = 32, .kS = 20, .W = 40, .centre256 = 29312, .kS_c = 8, .f_bits = 3, .n_nibbles = 3, .sc = 4, .delta = 7 },
    .{ .half_bits = 12, .V = 4, .L = 32, .kS = 24, .W = 48, .centre256 = 28800, .kS_c = 8, .f_bits = 4, .n_nibbles = 3, .sc = 4, .delta = 3 },
};

/// Shared FITQ 1.0 odd multipliers (phase `t & 3`; SPEC §6.5a, §6.6).
pub const fitq10_k0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const fitq10_k1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub fn fitq10CoarseQ2(x: u32, t: usize) u32 {
    const a = x *% fitq10_k0[t & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
}

pub fn fitq10CoarseQ3(x: u32, t: usize) u32 {
    const a = x *% fitq10_k0[t & 3];
    const b = x *% fitq10_k1[t & 3];
    return (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F) +% (b & 0x0F0F0F0F);
}

pub fn fitq10FineWord(wf_bytes: []const u8, t: usize, comptime f_bits: u8) u32 {
    if (f_bits == 2) {
        const w = wordAt(wf_bytes, t >> 2);
        return (w >> @intCast(2 * (t & 3))) & 0x03030303;
    } else if (f_bits == 3) {
        const g = t >> 3;
        const s = t & 7;
        const w0 = wordAt(wf_bytes, 3 * g);
        const w1 = wordAt(wf_bytes, 3 * g + 1);
        const w2 = if (s >= 4) wordAt(wf_bytes, 3 * g + 2) else 0;
        return switch (s) {
            0 => w0 & 0x07070707,
            1 => (w0 >> 3) & 0x07070707,
            2 => w1 & 0x07070707,
            3 => (w1 >> 3) & 0x07070707,
            4 => w2 & 0x07070707,
            5 => (w2 >> 3) & 0x07070707,
            6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
            else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
        };
    } else {
        const w = wordAt(wf_bytes, t >> 1);
        return if ((t & 1) != 0) (w >> 4) & 0x0F0F0F0F else w & 0x0F0F0F0F;
    }
}

/// The value word r_t of state x at step t for monolithic SyAv codes (`t2`, `t2p5`, `t3`).
pub fn word(c: Code, x: u32, t: usize) u32 {
    return switch (c) {
        .t2, .t2p5, .t3 => {
            const k = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
            const r1 = x *% k[t & 3];
            return (r1 & 0x87878787) *% 0x11 +% r1;
        },
        .t3p5, .t4, .t5, .t6 => unreachable,
    };
}

/// Stream word i of a ring held little-endian in `bytes`.
inline fn wordAt(bytes: []const u8, i: usize) u32 {
    return std.mem.readInt(u32, bytes[4 * i ..][0..4], .little);
}

/// Bits of a ring of `nvals` values (SPEC §6.1): steps * kS (a tile: 32 * W).
pub fn ringBits(c: Code, nvals: usize) usize {
    const s = c.spec();
    return nvals / s.V * s.kS;
}

/// u32 words holding a ring of `nvals` values: ceil(B / 32).
pub fn ringWords(c: Code, nvals: usize) usize {
    return (ringBits(c, nvals) + 31) / 32;
}

/// u32 words of one table row of d values (SPEC §5.6): full 256-value pieces plus tail piece.
pub fn rowWords(c: Code, d: usize) usize {
    return d / 256 * @as(usize, c.spec().W) + ringWords(c, d % 256);
}

/// Pad bits at the end of a monolithic ring's last word (SPEC §5.6): 32 * w_t - B; 0 when none.
pub fn tailPadBits(c: Code, d: usize) usize {
    return 32 * ringWords(c, d % 256) - ringBits(c, d % 256);
}

/// Whether a row of width `d` has any pad bits (monolithic tail or split coarse; zero fine pad bits for d % 32 == 0).
pub fn hasTailPadBits(c: Code, d: usize) bool {
    const rem = d % 256;
    if (rem == 0) return false;
    const s = c.spec();
    if (s.f_bits > 0) {
        const n_steps = rem / 4;
        const b_c = n_steps * s.kS_c;
        const w_c = (b_c + 31) / 32;
        return 32 * w_c > b_c;
    }
    return tailPadBits(c, d) > 0;
}

/// SPEC §6.6 `check_pad_bits`: true iff `nvals % 32 == 0` and every required pad bit of the ring is zero.
pub fn checkRingPadBits(c: Code, ring_bytes: []const u8, nvals: usize) bool {
    if (nvals == 0) return true;
    if (nvals % 32 != 0) return false;
    const s = c.spec();
    const n_steps = nvals / s.V;
    if (s.f_bits > 0) {
        const b_c = n_steps * s.kS_c;
        const w_c = (b_c + 31) / 32;
        const cpad = 32 * w_c - b_c;
        return cpad == 0 or (wordAt(ring_bytes, w_c - 1) & ((@as(u32, 1) << @intCast(cpad)) - 1)) == 0;
    }
    const b = n_steps * s.kS;
    const nw = (b + 31) / 32;
    const pad = 32 * nw - b;
    return pad == 0 or (wordAt(ring_bytes, nw - 1) & ((@as(u32, 1) << @intCast(pad)) - 1)) == 0;
}

/// Clears all pad bits of a ring of `nvals` values in place (SPEC §5.6, §6.6; requires `nvals % 32 == 0`).
pub fn clearRingPadBits(c: Code, ring_bytes: []u8, nvals: usize) void {
    if (nvals == 0) return;
    std.debug.assert(nvals % 32 == 0);
    const s = c.spec();
    const n_steps = nvals / s.V;
    if (s.f_bits > 0) {
        const b_c = n_steps * s.kS_c;
        const w_c = (b_c + 31) / 32;
        const cpad = 32 * w_c - b_c;
        if (cpad > 0) {
            const at = ring_bytes[4 * (w_c - 1) ..][0..4];
            std.mem.writeInt(u32, at, std.mem.readInt(u32, at, .little) & ~((@as(u32, 1) << @intCast(cpad)) - 1), .little);
        }
        return;
    }
    const b = n_steps * s.kS;
    const nw = (b + 31) / 32;
    const pad = 32 * nw - b;
    if (pad > 0) {
        const at = ring_bytes[4 * (nw - 1) ..][0..4];
        std.mem.writeInt(u32, at, std.mem.readInt(u32, at, .little) & ~((@as(u32, 1) << @intCast(pad)) - 1), .little);
    }
}

/// SPEC §6.6 pad-bit check on a table row of width `d` (checks the tail ring).
pub fn checkRowPadBits(c: Code, row_bytes: []const u8, d: usize) bool {
    const rem = d % 256;
    if (rem == 0) return true;
    const full = d / 256;
    const wb = @as(usize, c.spec().W) * 4;
    return checkRingPadBits(c, row_bytes[full * wb ..][0 .. 4 * ringWords(c, rem)], rem);
}

/// Clears the tail ring's pad bits of a table row of width `d`.
pub fn clearRowPadBits(c: Code, row_bytes: []u8, d: usize) void {
    const rem = d % 256;
    if (rem == 0) return;
    const full = d / 256;
    const wb = @as(usize, c.spec().W) * 4;
    clearRingPadBits(c, row_bytes[full * wb ..][0 .. 4 * ringWords(c, rem)], rem);
}

/// `n` (1..32) stream bits from bit x on, no wrap (x + n <= 32 * nw), first bit most significant.
inline fn bitsAt(bytes: []const u8, nw: usize, x: usize, n: usize) u32 {
    const j = x / 32;
    const comb = (@as(u64, wordAt(bytes, j)) << 32) | (if (j + 1 < nw) wordAt(bytes, j + 1) else 0);
    return @intCast((comb >> @intCast(64 - x % 32 - n)) & ((@as(u64, 1) << @intCast(n)) - 1));
}

/// Decodes one circular stream of `q.len` values (256 for a tile, or a packedrow piece).
pub fn decodeRing(c: Code, bytes: []const u8, q: []u8) void {
    switch (c) {
        inline else => |k| ringOf(k, bytes, q),
    }
}

fn ringOf(comptime c: Code, bytes: []const u8, q: []u8) void {
    const s = comptime c.spec();
    const steps = q.len / s.V;
    const mask: u64 = (@as(u64, 1) << s.L) - 1;
    if (comptime s.f_bits > 0) {
        const nbits_c = steps * s.kS_c;
        const w_c = (nbits_c + 31) / 32;
        const wf = bytes[4 * w_c ..];
        for (0..steps) |t| {
            const first = ((t + 1) * s.kS_c + nbits_c - s.L) % nbits_c;
            const state: u32 = if (nbits_c == 32 * w_c) blk: {
                const j = first / 32;
                const off: u6 = @intCast(first % 32);
                const comb = (@as(u64, wordAt(bytes, j)) << 32) | wordAt(bytes, (j + 1) % w_c);
                break :blk @intCast((comb >> @intCast(64 - @as(u7, off) - s.L)) & mask);
            } else if (first + s.L <= nbits_c) bitsAt(bytes, w_c, first, s.L) else blk: {
                const h = nbits_c - first;
                break :blk @intCast((@as(u64, bitsAt(bytes, w_c, first, h)) << @intCast(s.L - h)) | bitsAt(bytes, w_c, 0, s.L - h));
            };
            const cv = if (comptime s.n_nibbles == 2) fitq10CoarseQ2(state, t) else fitq10CoarseQ3(state, t);
            const fv = fitq10FineWord(wf, t, s.f_bits);
            const r = @as(u32, s.sc) *% cv +% @as(u32, s.delta) *% fv;
            inline for (0..4) |v| q[4 * t + v] = @truncate(r >> (8 * v));
        }
        return;
    }
    const nbits = steps * s.kS;
    const nw = (nbits + 31) / 32;
    for (0..steps) |t| {
        const first = ((t + 1) * s.kS + nbits - s.L) % nbits;
        const state: u32 = if (nbits == 32 * nw) blk: {
            const j = first / 32;
            const off: u6 = @intCast(first % 32);
            const comb = (@as(u64, wordAt(bytes, j)) << 32) | wordAt(bytes, (j + 1) % nw);
            break :blk @intCast((comb >> @intCast(64 - @as(u7, off) - s.L)) & mask);
        } else if (first + s.L <= nbits) bitsAt(bytes, nw, first, s.L) else blk: {
            const h = nbits - first;
            break :blk @intCast((@as(u64, bitsAt(bytes, nw, first, h)) << @intCast(s.L - h)) | bitsAt(bytes, nw, 0, s.L - h));
        };
        const r = word(c, state, t);
        inline for (0..s.V) |v| q[t * s.V + v] = @truncate(r >> (8 * v));
    }
}

/// Decodes one 16-row tile row group (row-major tile order) to q in matrix order [16, K].
pub fn decodeTileRow(c: Code, streams: []const u8, k: usize, q: []u8) void {
    const wb = @as(usize, c.spec().W) * 4;
    var tile: [256]u8 = undefined;
    for (0..k / 16) |j| {
        decodeRing(c, streams[j * wb ..][0..wb], &tile);
        for (0..16) |r| @memcpy(q[r * k + 16 * j ..][0..16], tile[16 * r ..][0..16]);
    }
}

/// Decodes one packedrow row (full 256-value pieces then tail piece).
pub fn decodeTableRow(c: Code, row: []const u8, q: []u8) void {
    const d = q.len;
    const full = d / 256;
    const wb = @as(usize, c.spec().W) * 4;
    for (0..full) |p| decodeRing(c, row[p * wb ..][0..wb], q[p * 256 ..][0..256]);
    const r = d % 256;
    if (r > 0) decodeRing(c, row[full * wb ..][0 .. 4 * ringWords(c, r)], q[full * 256 ..][0..r]);
}

/// Centered integer times unit (SPEC §6.7), before the row scale.
pub fn unitValue(s: Spec, q: u8, unit: f64) f32 {
    const c32: f32 = @floatCast(s.centre());
    const u32_: f32 = @floatCast(unit);
    return (@as(f32, @floatFromInt(q)) - c32) * u32_;
}

/// Rotated-basis weight of q in a row of scale `s_row` (SPEC §6.7).
pub fn weight(s: Spec, q: u8, unit: f64, s_row: f32) f32 {
    return unitValue(s, q, unit) * s_row;
}

pub fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

/// Sign i of a sign vector (SPEC §5.5): 1 = multiply by -1.
pub fn signBit(bits: []const u8, i: usize) u1 {
    return @truncate(wordAt(bits, i / 32) >> @intCast(i % 32));
}

fn xorshiftWords(comptime n: usize) [n * 4]u8 {
    var out: [n * 4]u8 = undefined;
    var x: u32 = 0x12345678;
    for (0..n) |i| {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        std.mem.writeInt(u32, out[4 * i ..][0..4], x, .little);
    }
    return out;
}

const Vector = struct {
    code: Code,
    nvals: usize,
    q16: [16]u8,
    sum: u32,
    check: u32,
    unit: u64 = 0,
    w8: ?[8]u32 = null,
};

const vectors = [_]Vector{
    .{ .code = .t2, .nvals = 256, .q16 = .{ 18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66 }, .sum = 32953, .check = 0x0043D88E, .unit = 0x3C99E99B, .w8 = .{ 0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6 } },
    .{ .code = .t2p5, .nvals = 256, .q16 = .{ 148, 86, 115, 106, 90, 81, 219, 165, 106, 71, 83, 228, 130, 106, 159, 126 }, .sum = 31815, .check = 0x003F11F1, .unit = 0x3CA84241, .w8 = .{ 0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60 } },
    .{ .code = .t3, .nvals = 256, .q16 = .{ 246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90 }, .sum = 33981, .check = 0x0040FF36, .unit = 0x3CAB35F1, .w8 = .{ 0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7 } },
    .{ .code = .t3p5, .nvals = 256, .q16 = .{ 6, 14, 24, 21, 13, 13, 39, 31, 21, 26, 26, 18, 26, 27, 29, 20 }, .sum = 5395, .check = 0x000A6906, .unit = 0x3E14F4B8, .w8 = .{ 0xBF3A2642, 0xBEADBD4F, 0x3E14EB69, 0x00000000, 0xBEC68F36, 0xBEC68F36, 0x3F5F611D, 0x3EF83304 } },
    .{ .code = .t3p5, .nvals = 160, .q16 = .{ 18, 27, 15, 23, 17, 9, 14, 2, 21, 26, 34, 17, 26, 27, 25, 20 }, .sum = 3394, .check = 0x00042672 },
    .{ .code = .t3p5, .nvals = 32, .q16 = .{ 10, 14, 5, 20, 17, 14, 4, 33, 13, 30, 12, 10, 30, 35, 21, 12 }, .sum = 633, .check = 0x00002C29 },
    .{ .code = .t4, .nvals = 256, .q16 = .{ 32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39 }, .sum = 7444, .check = 0x000E8E63, .unit = 0x3DF62ACF, .w8 = .{ 0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092 } },
    .{ .code = .t4, .nvals = 160, .q16 = .{ 24, 19, 34, 17, 24, 39, 41, 35, 29, 40, 34, 30, 38, 22, 31, 31 }, .sum = 4656, .check = 0x0005B47D },
    .{ .code = .t4, .nvals = 32, .q16 = .{ 24, 12, 13, 37, 20, 31, 35, 26, 17, 40, 30, 21, 38, 34, 23, 31 }, .sum = 879, .check = 0x000039F6 },
    .{ .code = .t5, .nvals = 256, .q16 = .{ 110, 134, 108, 163, 78, 108, 139, 131, 103, 133, 102, 98, 125, 116, 113, 143 }, .sum = 29464, .check = 0x00395CEA, .unit = 0x3D073D59, .w8 = .{ 0xBD4ACF58, 0x3E5BB5F4, 0xBD92794E, 0x3F089D72, 0xBECDA073, 0xBD92794E, 0x3E8A05FF, 0x3E39E8BB } },
    .{ .code = .t5, .nvals = 160, .q16 = .{ 96, 95, 137, 59, 113, 157, 165, 143, 68, 147, 137, 130, 153, 116, 99, 115 }, .sum = 18894, .check = 0x00173B1B },
    .{ .code = .t5, .nvals = 32, .q16 = .{ 124, 76, 52, 148, 64, 150, 168, 79, 68, 140, 109, 91, 125, 123, 134, 108 }, .sum = 3459, .check = 0x0000DCD3 },
    .{ .code = .t6, .nvals = 256, .q16 = .{ 102, 110, 116, 167, 91, 120, 156, 160, 107, 121, 118, 98, 131, 118, 119, 150 }, .sum = 29236, .check = 0x0038D490, .unit = 0x3D16A4F8, .w8 = .{ 0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF } },
    .{ .code = .t6, .nvals = 160, .q16 = .{ 120, 99, 133, 79, 109, 117, 149, 126, 92, 127, 133, 130, 149, 94, 92, 120 }, .sum = 18658, .check = 0x0016F249 },
    .{ .code = .t6, .nvals = 32, .q16 = .{ 108, 60, 52, 172, 100, 153, 146, 84, 92, 148, 97, 87, 131, 118, 125, 132 }, .sum = 3540, .check = 0x0000E2CD },
};

test "FITQ 1.0 codes: SPEC §6.8 vectors (q, sum, check and rotated weights' fp32 bits)" {
    const words = xorshiftWords(48);
    for (vectors) |v| {
        const s = v.code.spec();
        const nw = ringWords(v.code, v.nvals);
        var ring = words;
        clearRingPadBits(v.code, ring[0 .. 4 * nw], v.nvals);
        try std.testing.expect(checkRingPadBits(v.code, ring[0 .. 4 * nw], v.nvals));
        var q: [256]u8 = undefined;
        decodeRing(v.code, ring[0 .. 4 * nw], q[0..v.nvals]);
        try std.testing.expectEqualSlices(u8, &v.q16, q[0..16]);
        var sum: u32 = 0;
        var check: u32 = 0;
        for (q[0..v.nvals], 1..) |x, p| {
            sum += x;
            check +%= @as(u32, @intCast(p)) *% x;
        }
        try std.testing.expectEqual(v.sum, sum);
        try std.testing.expectEqual(v.check, check);
        const w8 = v.w8 orelse continue;
        const unit: f32 = @bitCast(@as(u32, @intCast(v.unit)));
        for (w8, q[0..8]) |want, x| try std.testing.expectEqual(want, @as(u32, @bitCast(weight(s, x, unit, f16ToF32(0x3555)))));
    }
}

test "FITQ 1.0 codes: 256x256 golden SHA-256, all-zero invariant, SyAv rings, and pad-bit refusals" {
    const cases = [_]struct { code: Code, sha: []const u8 }{
        .{ .code = .t2p5, .sha = "90ac03e3870e314d26de758b5b8938fbc2a1a7e6ef47ea7587e53cdf1a6ebaab" },
        .{ .code = .t3, .sha = "ef5eadc5a24cc1160669bd8850dd2c65f4af9a8a3cca189458823dfa58c03b63" },
        .{ .code = .t3p5, .sha = "34fbdf441716b3c82c141cd6d9e84a7d311984729bdf569d5b9cb09007153374" },
        .{ .code = .t4, .sha = "4eea9e7590868ffb827f4916e0fc214755cc938d8fc71e42ea2afde267236d99" },
        .{ .code = .t5, .sha = "7c6e451f62e23c4c25d4af4d51cebb0322a25122b18f75ce440932d8bfd4bfba" },
        .{ .code = .t6, .sha = "c8eae3f799e3c650c4bd6cc985bc5832dfaa03739b00ce884ddf5f81ab647a90" },
    };
    const Sha256 = std.crypto.hash.sha2.Sha256;
    for (cases) |c| {
        const w = c.code.spec().W;
        var x: u32 = 0x12345678;
        var h = Sha256.init(.{});
        var tile_bytes: [48 * 4]u8 = undefined;
        var q: [256]u8 = undefined;
        for (0..256) |_| {
            for (0..w) |i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                std.mem.writeInt(u32, tile_bytes[4 * i ..][0..4], x, .little);
            }
            decodeRing(c.code, tile_bytes[0 .. 4 * w], &q);
            h.update(&q);
        }
        var digest: [32]u8 = undefined;
        h.final(&digest);
        var hex: [64]u8 = undefined;
        _ = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch unreachable;
        try std.testing.expectEqualStrings(c.sha, &hex);
        const zero: [48 * 4]u8 = @splat(0);
        decodeRing(c.code, zero[0 .. 4 * w], &q);
        try std.testing.expect(std.mem.allEqual(u8, &q, 0));
    }
    var t3p5_32 = xorshiftWords(4);
    clearRingPadBits(.t3p5, &t3p5_32, 32);
    try std.testing.expect(checkRingPadBits(.t3p5, &t3p5_32, 32));
    t3p5_32[4] |= 1;
    try std.testing.expect(!checkRingPadBits(.t3p5, &t3p5_32, 32));
    // nvals % 32 != 0 is rejected (SPEC §5.6, §6.6); t5 has zero fine pad bits on every 32*m ring.
    try std.testing.expect(!checkRingPadBits(.t3p5, &t3p5_32, 16));
    try std.testing.expect(!checkRingPadBits(.t5, &t3p5_32, 16));
    try std.testing.expect(!hasTailPadBits(.t5, 32));
    const RingVec = struct { code: Code, nvals: usize, words: []const u32, q16: [16]u8, sum: u32, check: u32 };
    const syav_rings = [_]RingVec{
        .{ .code = .t2p5, .nvals = 160, .words = &.{ 0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC, 0xA095D974, 0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000 }, .q16 = .{ 48, 91, 215, 128, 182, 173, 77, 129, 26, 220, 116, 159, 98, 81, 159, 51 }, .sum = 20388, .check = 0x00199276 },
        .{ .code = .t2p5, .nvals = 32, .words = &.{ 0x87985AA5, 0x155B24A3, 0x48200000 }, .q16 = .{ 148, 166, 115, 121, 90, 81, 155, 79, 106, 71, 83, 228, 130, 106, 159, 126 }, .sum = 3584, .check = 0x0000DE96 },
        .{ .code = .t3, .nvals = 160, .words = &.{ 0xECDB3505, 0xC501D738, 0x0333B1AB, 0xD5DB8E28, 0x27C558C7, 0x17622B89, 0x10777280, 0x3AC6BFF3, 0x4A2D848F, 0xAD3F23F1, 0x6165CD71, 0xC1BBA394, 0x0CE65770, 0x070EBAF4, 0xDA5A095C }, .q16 = .{ 62, 137, 138, 56, 138, 92, 110, 153, 96, 71, 164, 148, 194, 205, 96, 97 }, .sum = 20040, .check = 0x0018BCCD },
        .{ .code = .t3, .nvals = 32, .words = &.{ 0x87985AA5, 0x155B24A3, 0x4820F4C4 }, .q16 = .{ 246, 124, 135, 107, 124, 140, 148, 190, 18, 62, 26, 238, 182, 120, 57, 90 }, .sum = 4353, .check = 0x00011CC9 },
    };
    try std.testing.expectEqual(@as(usize, 19), vectors.len + syav_rings.len);
    for (syav_rings) |rv| {
        var buf: [16 * 4]u8 = undefined;
        for (rv.words, 0..) |wd, i| std.mem.writeInt(u32, buf[4 * i ..][0..4], wd, .little);
        try std.testing.expect(checkRingPadBits(rv.code, buf[0 .. 4 * rv.words.len], rv.nvals));
        var rq: [160]u8 = undefined;
        decodeRing(rv.code, buf[0 .. 4 * rv.words.len], rq[0..rv.nvals]);
        try std.testing.expectEqualSlices(u8, &rv.q16, rq[0..16]);
        var s: u32 = 0;
        var chk: u32 = 0;
        for (rq[0..rv.nvals], 1..) |xv, p| {
            s += xv;
            chk +%= @as(u32, @intCast(p)) *% xv;
        }
        try std.testing.expectEqual(rv.sum, s);
        try std.testing.expectEqual(rv.check, chk);
        buf[0] ^= 1;
        decodeRing(rv.code, buf[0 .. 4 * rv.words.len], rq[0..rv.nvals]);
        var bad_chk: u32 = 0;
        for (rq[0..rv.nvals], 1..) |xv, p| bad_chk +%= @as(u32, @intCast(p)) *% xv;
        try std.testing.expect(bad_chk != rv.check);
    }
    var t2p5_160 = xorshiftWords(13);
    clearRingPadBits(.t2p5, &t2p5_160, 160);
    try std.testing.expect(checkRingPadBits(.t2p5, &t2p5_160, 160));
    t2p5_160[12 * 4] |= 1;
    try std.testing.expect(!checkRingPadBits(.t2p5, &t2p5_160, 160));
}

test "FITQ 1.0 codes: only t2..t6 parse; retired 0.1/0.2 names and typos return null" {
    for (std.enums.values(Code)) |c| {
        try std.testing.expectEqual(c, Code.parse(c.name()).?);
        try std.testing.expectEqual(@as(u8, 4), c.spec().V);
    }
    const retired = [_][]const u8{
        "",         "t1",     "t7",               "T3",      "t3 ",       " t3",
        "sy_av4f4", "cu_x32", "cu_htfx25",        "sd_es3m", "v2_pd0102", "sd_pair_famA24",
        "pdf5",     "pdf6",   "sd_pair_famA24k8", "plain6",  "plain8",    "int8row",
        "int6row",  "v2r4",
    };
    for (retired) |n| try std.testing.expect(Code.parse(n) == null);
}
