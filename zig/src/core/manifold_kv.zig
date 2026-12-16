//! ManifoldKV layer 1: FWHT-256 rotation, Lloyd-Max N(0,1) codes at 2-5 bits and exact FP16 sink tokens.
const std = @import("std");

/// Rotation block: a head splits into groups of this many channels, each rotated and scaled on its own.
pub const group = 256;
/// Leading positions of a sequence whose keys and values are kept as raw FP16 bits instead of codes.
pub const sink_tokens = 4;
/// Bytes of the little-endian f32 scale that follows each group's packed codes.
pub const scale_bytes = 4;
/// Widest accepted head, so that one slot's byte count can never overflow.
pub const max_head_dim = 1 << 16;
/// Accepted code widths; every one packs a 256-channel group into a whole number of bytes.
pub const min_bits = 2;
pub const max_bits = 5;

pub const Error = error{ BadDim, BadBits, BadLength, NonFinite, BadScale, TooLarge };

/// Keys are scaled to keep their norm (logit sharpness); values take the least-squares scale (lowest error).
pub const Role = enum { key, value };

const half2 = [_]f32{ 0.4527800381183624, 1.5104175806045532 };
const half3 = [_]f32{ 0.2450941801071167, 0.7560052871704102, 1.3439092636108398, 2.1519455909729004 };
const half4 = [_]f32{
    0.12839503586292267, 0.38804829120635986, 0.6567591428756714, 0.9423404335975647,
    1.2562311887741089,  1.6180464029312134,  2.069017171859741,  2.7325894832611084,
};
const half5 = [_]f32{
    0.06588965654373169, 0.1980518251657486, 0.331378310918808,  0.4666995108127594,
    0.6049336194992065,  0.7471356987953186, 0.8945651054382324, 1.048783302307129,
    1.2118043899536133,  1.3863403797149658, 1.5762280225753784, 1.7872332334518433,
    2.028728485107422,   2.317739486694336,  2.69111967086792,   3.260732412338257,
};

fn midpoints(comptime half: []const f32) [half.len - 1]f32 {
    var out: [half.len - 1]f32 = undefined;
    for (&out, 0..) |*m, i| m.* = (half[i] + half[i + 1]) * 0.5;
    return out;
}

const halves = [_][]const f32{ &half2, &half3, &half4, &half5 };
const cuts2 = midpoints(&half2);
const cuts3 = midpoints(&half3);
const cuts4 = midpoints(&half4);
const cuts5 = midpoints(&half5);
const cut_tables = [_][]const f32{ &cuts2, &cuts3, &cuts4, &cuts5 };

/// Refuses a code width outside 2..5 bits.
pub fn checkBits(bits: u8) Error!void {
    if (bits < min_bits or bits > max_bits) return error.BadBits;
}

/// Positive half of the symmetric Lloyd-Max levels for N(0,1), ascending; the negative half mirrors it.
pub fn positiveLevels(bits: u8) []const f32 {
    std.debug.assert(bits >= min_bits and bits <= max_bits);
    return halves[bits - min_bits];
}

/// Decision cuts between consecutive positive levels (f32 midpoints); a magnitude on a cut takes the lower level.
pub fn positiveCuts(bits: u8) []const f32 {
    std.debug.assert(bits >= min_bits and bits <= max_bits);
    return cut_tables[bits - min_bits];
}

/// Level of `code`: codes ascend from the most negative level; code 2^(bits-1) is the smallest positive one.
pub fn level(bits: u8, code: u8) f32 {
    const half: u8 = @as(u8, 1) << @intCast(bits - 1);
    const pos = positiveLevels(bits);
    std.debug.assert(code < 2 * half);
    return if (code >= half) pos[code - half] else -pos[half - 1 - code];
}

/// Code of `v` measured against a group whose RMS is `sigma`: sign plus the count of scaled cuts below |v|.
pub fn quantize(bits: u8, v: f32, sigma: f32) u8 {
    const half: u8 = @as(u8, 1) << @intCast(bits - 1);
    var mag: u8 = 0;
    for (positiveCuts(bits)) |c| mag += @intFromBool(@abs(v) > c * sigma);
    return if (v < 0) half - 1 - mag else half + mag;
}

/// Orthonormal Walsh-Hadamard transform of 256 values in place (butterflies, then 1/16); it is its own inverse.
pub fn fwht(x: *[group]f32) void {
    var h: usize = 1;
    while (h < group) : (h *= 2) {
        var i: usize = 0;
        while (i < group) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = x[j];
                const b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (x) |*v| v.* *= 1.0 / 16.0;
}

/// Writes `code` (low `bits` bits) at code index `index` of a packed group, least significant bit first.
pub fn packCode(dst: []u8, bits: u8, index: usize, code: u8) void {
    for (0..bits) |k| {
        const p = index * bits + k;
        const mask = @as(u8, 1) << @intCast(p % 8);
        if ((code >> @intCast(k)) & 1 != 0) dst[p / 8] |= mask else dst[p / 8] &= ~mask;
    }
}

/// Reads the code at index `index` of a packed group written by packCode.
pub fn unpackCode(src: []const u8, bits: u8, index: usize) u8 {
    var code: u8 = 0;
    for (0..bits) |k| {
        const p = index * bits + k;
        code |= ((src[p / 8] >> @intCast(p % 8)) & 1) << @intCast(k);
    }
    return code;
}

/// Bytes of one group's packed codes.
pub fn codeBytes(bits: u8) usize {
    return group * @as(usize, bits) / 8;
}

/// Bytes of one group: packed codes followed by the f32 scale.
pub fn groupBytes(bits: u8) usize {
    return codeBytes(bits) + scale_bytes;
}

/// Quantizes one rotated group into `dst` (groupBytes): RMS codes, then the f32 scale; a refusal writes nothing.
pub fn encodeRotated(bits: u8, role: Role, y: *const [group]f32, dst: []u8) Error!void {
    try checkBits(bits);
    if (dst.len != groupBytes(bits)) return error.BadLength;
    var yy: f64 = 0;
    for (y) |v| {
        if (!std.math.isFinite(v)) return error.NonFinite;
        yy += @as(f64, v) * v;
    }
    var staged: [codeBytes(max_bits)]u8 = @splat(0);
    const codes = staged[0..codeBytes(bits)];
    if (yy == 0) {
        @memset(dst, 0);
        return;
    }
    const sigma: f32 = @floatCast(@sqrt(yy / group));
    var qq: f64 = 0;
    var yq: f64 = 0;
    for (y, 0..) |v, i| {
        const code = quantize(bits, v, sigma);
        packCode(codes, bits, i, code);
        const q: f64 = level(bits, code);
        qq += q * q;
        yq += @as(f64, v) * q;
    }
    const s: f64 = switch (role) {
        .key => @sqrt(yy / qq),
        .value => yq / qq,
    };
    const s32: f32 = @floatCast(s);
    if (!std.math.isFinite(s32)) return error.TooLarge;
    @memcpy(dst[0..codes.len], codes);
    std.mem.writeInt(u32, dst[codes.len..][0..scale_bytes], @bitCast(s32), .little);
}

/// Scale stored after a group's codes; a negative, -0 or non-finite scale is refused.
pub fn groupScale(bits: u8, src: []const u8) Error!f32 {
    const raw = std.mem.readInt(u32, src[codeBytes(bits)..][0..scale_bytes], .little);
    const s: f32 = @bitCast(raw);
    if (!std.math.isFinite(s) or raw >> 31 != 0) return error.BadScale;
    return s;
}

/// Dequantizes one group into rotated space; a zero scale gives +0 everywhere.
pub fn decodeRotated(bits: u8, src: []const u8, y: *[group]f32) Error!void {
    try checkBits(bits);
    if (src.len != groupBytes(bits)) return error.BadLength;
    const s = try groupScale(bits, src);
    if (s == 0) {
        @memset(y, 0);
        return;
    }
    for (y, 0..) |*v, i| v.* = s * level(bits, unpackCode(src, bits, i));
}

/// Validated shape of one head's ManifoldKV cache: width, per-role code widths and the rotation's sign flips.
pub const Options = struct {
    head_dim: usize,
    key_bits: u8 = 4,
    value_bits: u8 = 4,
    seed: u64 = 0x4d61_6e69_666f_6c64,
};

pub const Layout = struct {
    head_dim: usize,
    key_bits: u8,
    value_bits: u8,
    flips: [group / 64]u64,

    /// Checks the shape: head_dim a positive multiple of 256 up to max_head_dim, both widths 2..5 bits.
    pub fn init(o: Options) Error!Layout {
        if (o.head_dim == 0 or o.head_dim % group != 0 or o.head_dim > max_head_dim) return error.BadDim;
        try checkBits(o.key_bits);
        try checkBits(o.value_bits);
        const flips = signFlips(o.seed);
        return .{ .head_dim = o.head_dim, .key_bits = o.key_bits, .value_bits = o.value_bits, .flips = flips };
    }

    pub fn bits(l: *const Layout, role: Role) u8 {
        return switch (role) {
            .key => l.key_bits,
            .value => l.value_bits,
        };
    }

    pub fn groups(l: *const Layout) usize {
        return l.head_dim / group;
    }

    /// Bytes of one sink slot: head_dim raw FP16 values.
    pub fn sinkBytes(l: *const Layout) usize {
        return l.head_dim * 2;
    }

    /// Bytes of one coded slot for `role`: every group's codes and scale.
    pub fn codedBytes(l: *const Layout, role: Role) usize {
        return l.groups() * groupBytes(l.bits(role));
    }

    /// Bytes of the slot at sequence position `pos`.
    pub fn slotBytes(l: *const Layout, role: Role, pos: usize) usize {
        return if (pos < sink_tokens) l.sinkBytes() else l.codedBytes(role);
    }

    /// Byte offset of position `pos` in one head's packed stream: sinks first, then coded slots.
    pub fn slotOffset(l: *const Layout, role: Role, pos: usize) Error!usize {
        const sinks = @min(pos, sink_tokens);
        const coded = std.math.mul(usize, pos - sinks, l.codedBytes(role)) catch return error.TooLarge;
        return std.math.add(usize, sinks * l.sinkBytes(), coded) catch return error.TooLarge;
    }

    /// Bytes of one head's stream holding `tokens` positions.
    pub fn headBytes(l: *const Layout, role: Role, tokens: usize) Error!usize {
        return l.slotOffset(role, tokens);
    }

    fn flipped(l: *const Layout, i: usize) bool {
        return (l.flips[i / 64] >> @intCast(i % 64)) & 1 != 0;
    }

    /// Forward rotation of one group: sign flips, then the orthonormal FWHT.
    pub fn rotate(l: *const Layout, x: *[group]f32) void {
        for (x, 0..) |*v, i| {
            if (l.flipped(i)) v.* = -v.*;
        }
        fwht(x);
    }

    /// Inverse rotation of one group: the FWHT, then the same sign flips.
    pub fn unrotate(l: *const Layout, x: *[group]f32) void {
        fwht(x);
        for (x, 0..) |*v, i| {
            if (l.flipped(i)) v.* = -v.*;
        }
    }

    /// Encodes one token's key or value at position `pos` into `dst` (slotBytes); dst is untouched on error.
    pub fn encode(l: *const Layout, role: Role, pos: usize, src: []const f16, dst: []u8) Error!void {
        if (src.len != l.head_dim or dst.len != l.slotBytes(role, pos)) return error.BadLength;
        for (src) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        if (pos < sink_tokens) {
            for (src, 0..) |v, i| std.mem.writeInt(u16, dst[2 * i ..][0..2], @bitCast(v), .little);
            return;
        }
        const b = l.bits(role);
        const gb = groupBytes(b);
        for (0..l.groups()) |g| {
            var y: [group]f32 = undefined;
            for (&y, src[g * group ..][0..group]) |*o, v| o.* = v;
            l.rotate(&y);
            try encodeRotated(b, role, &y, dst[g * gb ..][0..gb]);
        }
    }

    /// Decodes one slot back to f32 (sinks exactly); `dst` is untouched when the slot is refused.
    pub fn decode(l: *const Layout, role: Role, pos: usize, src: []const u8, dst: []f32) Error!void {
        if (dst.len != l.head_dim or src.len != l.slotBytes(role, pos)) return error.BadLength;
        if (pos < sink_tokens) {
            for (0..l.head_dim) |i| {
                const v: f16 = @bitCast(std.mem.readInt(u16, src[2 * i ..][0..2], .little));
                if (!std.math.isFinite(v)) return error.NonFinite;
            }
            for (dst, 0..) |*o, i| o.* = @as(f16, @bitCast(std.mem.readInt(u16, src[2 * i ..][0..2], .little)));
            return;
        }
        const b = l.bits(role);
        const gb = groupBytes(b);
        for (0..l.groups()) |g| _ = try groupScale(b, src[g * gb ..][0..gb]);
        for (0..l.groups()) |g| {
            const out = dst[g * group ..][0..group];
            if (try groupScale(b, src[g * gb ..][0..gb]) == 0) {
                @memset(out, 0);
                continue;
            }
            var y: [group]f32 = undefined;
            try decodeRotated(b, src[g * gb ..][0..gb], &y);
            l.unrotate(&y);
            out.* = y;
        }
    }
};

/// SplitMix64 expansion of `seed` into the 256 sign flips applied before the FWHT.
pub fn signFlips(seed: u64) [group / 64]u64 {
    var out: [group / 64]u64 = undefined;
    var s = seed;
    for (&out) |*w| {
        s +%= 0x9e37_79b9_7f4a_7c15;
        var z = s;
        z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
        z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
        w.* = z ^ (z >> 31);
    }
    return out;
}

test {
    _ = @import("manifold_kv_test.zig");
}
