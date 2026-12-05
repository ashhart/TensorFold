//! Pure M3 layout, decode and activation math shared by the host and its scalar tests.
const std = @import("std");

pub const hidden: u32 = 2304;
pub const intermediate: u32 = 1152;
pub const expert_count: u32 = 128;
pub const top_k: u32 = 8;

pub const Format = enum {
    nvfp4,
    mxfp8,

    pub fn block(f: Format) u32 {
        return if (f == .nvfp4) 16 else 32;
    }
    pub fn codeBytes(f: Format, k: u32) u32 {
        return if (f == .nvfp4) k / 2 else k;
    }
};

pub const Call = struct {
    rows: u32,
    k: u32,
    n: u32,
    experts: u32 = expert_count,
    topk: u32 = top_k,
    format: Format,
};

pub const Geometry = struct {
    outputs: u32,
    pairs: u32,
    threads: u32 = 256,
};

/// A product's grid: eight outputs a threadgroup (one simdgroup each) by one route pair.
pub fn geometry(c: Call) Geometry {
    return .{ .outputs = (c.n + 7) / 8, .pairs = c.rows * c.topk };
}

/// The combine's grid: 256 outputs a threadgroup (one thread each) by one token.
pub fn combineGeometry(c: Call) Geometry {
    return .{ .outputs = (c.n + 255) / 256, .pairs = c.rows };
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or c.k == 0 or c.n == 0 or c.experts == 0 or c.topk == 0 or c.topk > c.experts)
        return error.BadExpertShape;
    if (c.k % c.format.block() != 0 or (c.format == .nvfp4 and c.k % 2 != 0))
        return error.BadExpertBlock;
}

pub fn formatForLayer(layer: u32) !Format {
    if (layer < 20) return .nvfp4;
    if (layer < 24) return .mxfp8;
    return error.BadExpertLayer;
}

pub fn roundBf16(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    const rounded: u16 = if (std.math.isNan(v))
        @truncate((bits >> 16) | 0x40)
    else
        @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
    return @bitCast(@as(u32, rounded) << 16);
}

pub fn e2m1(code: u8) f32 {
    const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = values[code & 7];
    return if (code & 8 != 0) -v else v;
}

pub fn e4m3(code: u8) f32 {
    const exponent = (code >> 3) & 15;
    const mantissa = code & 7;
    if (exponent == 15 and mantissa == 7) return std.math.nan(f32);
    const value = if (exponent == 0)
        @as(f32, @floatFromInt(mantissa)) / 512.0
    else
        std.math.ldexp(@as(f32, 1) + @as(f32, @floatFromInt(mantissa)) / 8.0, @as(i32, exponent) - 7);
    return if (code & 0x80 != 0) -value else value;
}

pub fn phi(amax: f32, denominator: f32) f32 {
    return roundBf16(amax) / roundBf16(denominator);
}

pub fn nvWeight(codes: u8, column: u32, scale: u8, factor: f32) f32 {
    const code = if (column & 1 != 0) codes >> 4 else codes & 15;
    return roundBf16(e2m1(code) * e4m3(scale) * factor);
}

pub fn mxWeight(value: u8, scale: u8) f32 {
    const v = e4m3(value);
    if (v == 0) return roundBf16(v);
    return roundBf16(std.math.ldexp(v, @as(i32, scale) - 127));
}

pub fn softcap(x: f32, cap: f32) f32 {
    return @floatCast(@as(f64, cap) * std.math.tanh(@as(f64, x) / @as(f64, cap)));
}

/// Inputs are the two already-BF16-rounded GU results; the result rounds once at the end.
pub fn swiglu(gate: f32, up: f32) f32 {
    const left = softcap(gate, 4) * (1 / (1 + std.math.exp(-gate)));
    return roundBf16(left * softcap(up, 25));
}

pub const MatrixArgs = extern struct { k: u32, n: u32, topk: u32, experts: u32 };
pub const DecodeArgs = extern struct { rows: u32, k: u32 };
pub const GroupArgs = extern struct { pairs: u32, experts: u32, cap: u32 };
pub const GroupedArgs = extern struct { k: u32, n: u32, topk: u32, cap: u32 };

pub const max_group_experts: u32 = 256;
pub const max_group_pairs: u32 = 32768;
pub const group_cap: u32 = 4096;

pub fn groupCheck(c: Call) !void {
    try check(c);
    if (c.experts > max_group_experts) return error.BadExpertShape;
    const pairs = std.math.mul(u32, c.rows, c.topk) catch return error.BadExpertShape;
    if (pairs > max_group_pairs) return error.BadExpertShape;
}

/// Deterministic host grouping: counts[e] = min(n, cap), members[e * cap ..] in ascending pair order.
pub fn groupReference(ids: []const i32, experts: u32, cap: u32, counts: []u32, members: []u32) void {
    const e_len: usize = @intCast(experts);
    @memset(counts[0..e_len], 0);
    for (ids, 0..) |raw, p| {
        if (raw < 0 or raw >= @as(i32, @intCast(experts))) continue;
        const e: usize = @intCast(raw);
        const n = counts[e];
        if (n < cap) members[e * @as(usize, cap) + n] = @intCast(p);
        counts[e] = n + 1;
    }
    for (counts[0..e_len]) |*c| c.* = @min(c.*, cap);
}

pub fn e4m3Bits(code: u8) u32 {
    const exp: u32 = (code >> 3) & 15;
    const mant: u32 = code & 7;
    if (exp == 15 and mant == 7) return 0x7fc0_0000;
    const v: f32 = if (exp != 0)
        @bitCast(((exp + 120) << 23) | (mant << 20))
    else
        @as(f32, @floatFromInt(mant)) / 512.0;
    return @bitCast(if ((code & 0x80) != 0) -v else v);
}

pub const w3_gu_arg_word: u32 = 0;
pub const w3_down_arg_word: u32 = 4;
pub const w3_work_word: u32 = 8;
pub const w3_meta_words: u32 = 512;

/// Build the Metal source header for TF_INK_EXL3_PREFILL_W6 (8KB-TG trellis-prefetched unrolled 0-ULP kernel).
pub fn prefillW6Source(gpa: std.mem.Allocator, halves: u8, const_cb: bool, source: []const u8) ![]u8 {
    var hbuf: [48]u8 = undefined;
    const hdef = if (halves != 0) try std.fmt.bufPrint(&hbuf, "#define TF_INK_UNITS_HALVES {d}u\n", .{halves}) else "";
    return std.fmt.allocPrint(gpa, "#define TF_INK_EXL3_PREFILL_W6 1\n{s}{s}{s}", .{
        if (const_cb) "#define TF_INK_UNITS_CONST_CB 1\n" else "",
        hdef,
        source,
    });
}
