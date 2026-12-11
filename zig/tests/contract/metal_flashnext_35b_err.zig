//! Float64 values with rounding bounds: the 35B probes' reference and error allowance.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
const rows = contract.rows;

/// Half an ulp at 1 in bf16 and in fp32.
pub const ub: f64 = 0x1p-8;
pub const uf: f64 = 0x1p-24;

/// How a sum's terms are added: exactly (float64) or in an accumulator and order (gate 4's simulation).
pub const Mode = struct {
    acc: c.Accum = .none,
    order: rows.Order = .sequential,

    pub fn sum(m: Mode, terms: []const f64) f64 {
        if (m.acc == .none) {
            var s: f64 = 0;
            for (terms) |t| s += t;
            return s;
        }
        return rows.sumIn(m.acc, m.order, terms);
    }
};

pub fn bf16(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

/// A value and a bound on |kernel - value|; `of` is exact (bf16 and fp32 inputs the kernel reads as they are).
pub const E = struct {
    v: f64,
    e: f64 = 0,

    pub fn of(v: f64) E {
        return .{ .v = v };
    }
    pub fn bits(h: u16) E {
        return of(c.fromBf16(h));
    }
    pub fn add(a: E, b: E) E {
        return .{ .v = a.v + b.v, .e = a.e + b.e };
    }
    pub fn sub(a: E, b: E) E {
        return .{ .v = a.v - b.v, .e = a.e + b.e };
    }
    /// A product with an exact constant (a power of two, a count).
    pub fn scale(a: E, k: f64) E {
        return .{ .v = a.v * k, .e = @abs(k) * a.e };
    }
    pub fn neg(a: E) E {
        return .{ .v = -a.v, .e = a.e };
    }
    pub fn mul(a: E, b: E) E {
        return .{ .v = a.v * b.v, .e = @abs(a.v) * b.e + @abs(b.v) * a.e + a.e * b.e };
    }
    pub fn div(a: E, b: E) E {
        const v = a.v / b.v;
        const low = @abs(b.v) - b.e;
        return .{ .v = v, .e = if (low > 0) (a.e + @abs(v) * b.e) / low else std.math.inf(f64) };
    }
    /// The kernel rounds this to bf16: half an ulp of its own value on top.
    pub fn bf(a: E) E {
        return .{ .v = a.v, .e = a.e + ub * (@abs(a.v) + a.e) + 0x1p-133 };
    }
    /// `n` fp32 roundings (an op each; a fast division or a transcendental counts several).
    pub fn r32(a: E, n: f64) E {
        return .{ .v = a.v, .e = a.e + n * uf * (@abs(a.v) + a.e) };
    }
    /// metal::exp under fast math: (40 + 2 |x|) ulps of 2^-23 on top of the argument's own spread.
    pub fn exp(a: E) E {
        const v = @exp(a.v);
        const eta = (40 + 2 * (@abs(a.v) + a.e)) * 0x1p-23;
        const spread = std.math.expm1(a.e);
        return .{ .v = v, .e = v * (spread + (1 + spread) * eta) };
    }
    /// fp32 sigmoid 1/(1+exp(-x)): monotone interval endpoints plus fast exp/add/div ulps.
    pub fn sig(a: E) E {
        const v = 1 / (1 + @exp(-a.v));
        const hi = 1 / (1 + @exp(-(a.v + a.e)));
        const lo = 1 / (1 + @exp(-(a.v - a.e)));
        const eta = (43 + 2 * (@abs(a.v) + a.e)) * 0x1p-23;
        return .{ .v = v, .e = @max(hi - v, v - lo) + eta * hi };
    }
    pub fn silu(a: E) E {
        return a.mul(a.sig()).r32(1);
    }
    /// metal::rsqrt for an argument >= floor (sum of squares + eps): interval plus rsqrt ulps.
    pub fn rsqrtFrom(a: E, floor: f64) E {
        const v = 1 / @sqrt(a.v);
        const lo = 1 / @sqrt(a.v + a.e);
        const hi = 1 / @sqrt(@max(a.v - a.e, floor));
        return .{ .v = v, .e = @max(hi - v, v - lo) + 4 * 0x1p-23 * v };
    }
    pub fn sqrt(a: E) E {
        const v = @sqrt(a.v);
        const hi = @sqrt(a.v + a.e);
        const lo = if (a.v > a.e) @sqrt(a.v - a.e) else 0;
        return .{ .v = v, .e = @max(hi - v, v - lo) + 2 * 0x1p-23 * v };
    }
    pub fn abs(a: E) E {
        return .{ .v = @abs(a.v), .e = a.e };
    }
    /// log(1 + exp(x)) as the kernels' softplus computes it (threshold 20): slope sigmoid(x), fast exp and log.
    pub fn softplus(a: E) E {
        if (a.v > 20) return a;
        const t = a.exp();
        const v = std.math.log1p(t.v);
        const slope = t.v / (1 + t.v);
        return .{ .v = v, .e = slope * a.e + (t.e / (1 + t.v)) + 60 * 0x1p-23 * (@abs(v) + 1) };
    }
};

/// A sum of `terms` in fp32 chains of `depth` roundings: each term's own bound plus gamma(depth) of their magnitudes.
pub fn sum(m: Mode, terms: []const E, depth: usize, scratch: []f64) E {
    var abs_sum: f64 = 0;
    var err: f64 = 0;
    for (terms, scratch[0..terms.len]) |t, *s| {
        s.* = t.v;
        abs_sum += @abs(t.v);
        err += t.e;
    }
    return .{ .v = m.sum(scratch[0..terms.len]), .e = err + c.gamma(@floatFromInt(depth), uf) * abs_sum };
}

/// An element of bf16 bytes `bytes` as an exact value.
pub fn at(bytes: []const u16, i: usize) E {
    return E.bits(bytes[i]);
}
