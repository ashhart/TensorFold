//! Exact values of stored weights: a whole number times a power of two, rounded once and only when asked.
const std = @import("std");

/// A binary float format: precision with the hidden bit, its least subnormal's exponent, its exponent bits.
pub const Format = struct {
    precision: i32,
    least: i32,
    exp_bits: u6,

    /// Mantissa bits as stored, without the hidden one.
    fn stored(f: Format) u6 {
        return @intCast(f.precision - 1);
    }

    /// The exponent field of infinities and NaNs.
    fn top(f: Format) u64 {
        return (@as(u64, 1) << f.exp_bits) - 1;
    }

    pub fn inf(f: Format) u64 {
        return f.top() << f.stored();
    }

    /// The quiet NaN the contract writes; `same` accepts any other.
    pub fn nan(f: Format) u64 {
        return f.inf() | (@as(u64, 1) << (f.stored() - 1));
    }

    pub fn signBit(f: Format) u64 {
        return @as(u64, 1) << (f.stored() + f.exp_bits);
    }

    pub fn isNan(f: Format, word: u64) bool {
        return word & (f.signBit() - 1) > f.inf();
    }

    /// Whether two words hold one value: equal bits, or both NaN, whose payloads differ between devices.
    pub fn same(f: Format, a: u64, b: u64) bool {
        return a == b or (f.isNan(a) and f.isNan(b));
    }
};

pub const fp64: Format = .{ .precision = 53, .least = -1074, .exp_bits = 11 };
pub const fp32: Format = .{ .precision = 24, .least = -149, .exp_bits = 8 };
pub const bf16: Format = .{ .precision = 8, .least = -133, .exp_bits = 8 };
pub const fp16: Format = .{ .precision = 11, .least = -24, .exp_bits = 5 };

pub const Class = enum { finite, inf, nan };

/// A finite value (-1)^negative * mant * 2^exp, an infinity or a NaN.
pub const Exact = struct {
    class: Class = .finite,
    negative: bool = false,
    mant: u128 = 0,
    exp: i32 = 0,

    pub const not_a_number: Exact = .{ .class = .nan };

    /// 2^exp.
    pub fn power(exp: i32) Exact {
        return .{ .mant = 1, .exp = exp };
    }

    /// The value a word of `f` holds.
    pub fn from(f: Format, word: u64) Exact {
        const negative = word & f.signBit() != 0;
        const field = (word & f.inf()) >> f.stored();
        const hidden = @as(u64, 1) << f.stored();
        const frac = word & (hidden - 1);
        if (field == f.top()) return if (frac != 0) not_a_number else .{ .class = .inf, .negative = negative };
        if (field == 0) return .{ .negative = negative, .mant = frac, .exp = f.least };
        const above: i32 = @intCast(field - 1);
        return .{ .negative = negative, .mant = hidden | frac, .exp = f.least + above };
    }

    pub fn fromF32(v: f32) Exact {
        return from(fp32, @as(u32, @bitCast(v)));
    }

    pub fn isZero(v: Exact) bool {
        return v.class == .finite and v.mant == 0;
    }

    /// a * b without loss; an infinity times zero is NaN, and a zero keeps the product's sign.
    pub fn mul(a: Exact, b: Exact) Exact {
        if (a.class == .nan or b.class == .nan) return not_a_number;
        const negative = a.negative != b.negative;
        if (a.class == .inf or b.class == .inf) {
            if (a.isZero() or b.isZero()) return not_a_number;
            return .{ .class = .inf, .negative = negative };
        }
        return .{ .negative = negative, .mant = a.mant * b.mant, .exp = a.exp + b.exp };
    }

    /// a + b without loss; opposite infinities are NaN, and a zero sum is +0 unless both terms are negative.
    pub fn add(a: Exact, b: Exact) Exact {
        if (a.class == .nan or b.class == .nan) return not_a_number;
        if (a.class == .inf and b.class == .inf) return if (a.negative == b.negative) a else not_a_number;
        if (a.class == .inf) return a;
        if (b.class == .inf) return b;
        const exp: i32 = if (a.mant == 0) b.exp else if (b.mant == 0) a.exp else @min(a.exp, b.exp);
        const x = raised(a.mant, a.exp - exp);
        const y = raised(b.mant, b.exp - exp);
        if (a.negative == b.negative) return .{ .negative = a.negative, .mant = x + y, .exp = exp };
        if (x > y) return .{ .negative = a.negative, .mant = x - y, .exp = exp };
        return .{ .negative = b.negative and y > x, .mant = y - x, .exp = exp };
    }

    /// The nearest value of `f`, ties to even, as its word: gradual underflow, and overflow to infinity.
    pub fn round(v: Exact, f: Format) u64 {
        const sign: u64 = if (v.negative) f.signBit() else 0;
        if (v.class == .nan) return f.nan();
        if (v.class == .inf) return sign | f.inf();
        if (v.mant == 0) return sign;
        const last: i32 = @max(v.exp + bitWidth(v.mant) - f.precision, f.least); // the last place kept
        const place: u64 = @intCast(last - f.least);
        if (place >= f.top()) return sign | f.inf();
        // the hidden bit, or a carry out of the rounding, adds itself to the exponent field
        const word = (place << f.stored()) + nearest(v.mant, last - v.exp);
        return sign | @min(word, f.inf());
    }

    pub fn toF64(v: Exact) f64 {
        return @bitCast(v.round(fp64));
    }

    pub fn toF32(v: Exact) f32 {
        return @bitCast(@as(u32, @intCast(v.round(fp32))));
    }
};

/// Significant bits of a mantissa.
fn bitWidth(mant: u128) i32 {
    return 128 - @as(i32, @clz(mant));
}

/// mant * 2^by. TFQ3's fused step is the widest sum: 22 bits, raised by 53 places at most.
fn raised(mant: u128, by: i32) u128 {
    if (mant == 0) return 0;
    std.debug.assert(bitWidth(mant) + by <= 128);
    return mant << @intCast(by);
}

/// mant / 2^drop to the nearest whole number, ties to even; a negative drop multiplies.
fn nearest(mant: u128, drop: i32) u64 {
    if (drop <= 0) return @intCast(mant << @intCast(-drop));
    if (drop > bitWidth(mant)) return 0; // under half a step
    const half = @as(u128, 1) << @intCast(drop - 1);
    const rest = mant & (half + (half - 1));
    const whole = (mant >> @intCast(drop - 1)) >> 1;
    const up = rest > half or (rest == half and whole & 1 == 1);
    return @intCast(whole + @intFromBool(up));
}
