//! GEMM epilogues fused into the store that keep the unfused graph's bf16 bits: tanh softcap and clamped SwiGLU.
const std = @import("std");
const bf16_round = @import("bf16_round.zig");

pub const Error = error{ BadCap, BadLimit, PartsMismatch, RowsLengthMismatch };

/// A backend's transcendental functions; the contract fixes where values round to bf16, not how these compute.
pub const Math = struct {
    tanh: *const fn (f32) f32,
    exp: *const fn (f32) f32,
};

fn hostTanh(x: f32) f32 {
    return std.math.tanh(x);
}

fn hostExp(x: f32) f32 {
    return @exp(x);
}

/// Zig's own fp32 tanh and exp, for host references.
pub const host: Math = .{ .tanh = hostTanh, .exp = hostExp };

/// The bf16 NaN every store here writes: IEEE 754 leaves which NaN an fp32 operation returns to target and compiler.
pub const canonical_nan: u16 = 0x7fc0;

/// fp32 to bf16 bits, ties to even; any NaN, whatever its sign and payload, stores as `canonical_nan`.
pub fn bits(v: f32) u16 {
    return if (std.math.isNan(v)) canonical_nan else bf16_round.bits(v);
}

/// One bfloat operation: its fp32 result rounded to bf16 once, ties to even, a NaN canonical.
fn bf(v: f32) f32 {
    return bf16_round.value(bits(v));
}

/// Metal's fmin: a NaN operand yields the other one; otherwise y when y < x, else x.
fn fmin(x: f32, y: f32) f32 {
    if (std.math.isNan(x)) return y;
    if (std.math.isNan(y)) return x;
    return if (y < x) y else x;
}

/// Metal's fmax: a NaN operand yields the other one; otherwise y when y > x, else x.
fn fmax(x: f32, y: f32) f32 {
    if (std.math.isNan(x)) return y;
    if (std.math.isNan(y)) return x;
    return if (y > x) y else x;
}

/// One output element's accumulator: a whole-K fp32 register, or the fp32 partials of a split-K launch.
pub const Acc = union(enum) {
    direct: f32,
    split: []const f32,

    /// The fp32 sum the store rounds: a register as it is; partitions added to +0 one by one in partition order.
    pub fn sum(a: Acc) f32 {
        switch (a) {
            .direct => |v| return v,
            .split => |parts| {
                var s: f32 = 0;
                for (parts) |p| s += p;
                return s;
            },
        }
    }

    /// The bf16 bits the unfused GEMM writes: the single rounding of the reduced sum.
    pub fn stored(a: Acc) u16 {
        return bits(a.sum());
    }
};

/// tanh softcap `y = cap * tanh(x / cap)` with a bf16 rounding after the divide, the tanh and the multiply.
pub const Softcap = struct {
    cap: f32,

    /// The cap must be a positive finite fp32; it is used as given, not rounded to bf16.
    pub fn init(cap: f32) Error!Softcap {
        if (!std.math.isFinite(cap) or !(cap > 0)) return error.BadCap;
        return .{ .cap = cap };
    }

    /// The post-op on stored bits: q = bf16(x / cap), t = bf16(tanh(q)), y = bf16(t * cap).
    pub fn apply(s: Softcap, m: Math, x: u16) u16 {
        const q = bf(bf16_round.value(x) / s.cap);
        const t = bf(m.tanh(q));
        return bits(t * s.cap);
    }
};

/// SwiGLU with gate clipped above and up clipped both ways at the bf16 limit, in bfloat operations.
pub const Swiglu = struct {
    lim: f32,

    /// The limit rounds to bf16 first, as the kernels round it; it must stay positive and finite.
    pub fn init(limit: f32) Error!Swiglu {
        const lim = bf(limit);
        if (!std.math.isFinite(lim) or !(lim > 0)) return error.BadLimit;
        return .{ .lim = lim };
    }

    /// The bf16 sigmoid: e = bf16(exp(|x|)), y = bf16(1 / bf16(1 + e)); y below zero, else bf16(1 - y).
    fn sigmoid(m: Math, x: f32) f32 {
        const e = bf(m.exp(@abs(x)));
        const y = bf(1 / bf(1 + e));
        return if (x < 0) y else bf(1 - y);
    }

    /// The post-op on stored gate and up bits; a NaN gate takes the limit and a NaN up takes minus the limit.
    pub fn apply(s: Swiglu, m: Math, gate: u16, up: u16) u16 {
        const g = bf(fmin(bf16_round.value(gate), s.lim));
        const u = bf(fmin(fmax(bf16_round.value(up), -s.lim), s.lim));
        const silu = bf(g * sigmoid(m, g));
        return bits(silu * u);
    }
};

/// A post-op after a single-output GEMM.
pub const Post = union(enum) {
    none,
    softcap: Softcap,
};

/// The fused store of one element: the reduced accumulator rounds to bf16 once, then the post-op runs once.
pub fn store(m: Math, acc: Acc, post: Post) u16 {
    const x = acc.stored();
    return switch (post) {
        .none => x,
        .softcap => |s| s.apply(m, x),
    };
}

/// The fused SwiGLU store: gate and up each reduce and round once, then the post-op runs once on the pair.
pub fn storeGlu(m: Math, gate: Acc, up: Acc, s: Swiglu) u16 {
    return s.apply(m, gate.stored(), up.stored());
}

/// The unfused GEMM's store: every fp32 register rounded to bf16.
pub fn graphStore(accs: []const f32, out: []u16) Error!void {
    if (accs.len != out.len) return error.RowsLengthMismatch;
    for (out, accs) |*o, a| o.* = bits(a);
}

/// The unfused split-K sum kernel: accs holds `parts` blocks of out.len partials; each sums from +0 in order.
pub fn graphSplitSum(accs: []const f32, parts: usize, out: []u16) Error!void {
    if (parts == 0) return error.PartsMismatch;
    if (accs.len != std.math.mul(usize, parts, out.len) catch return error.PartsMismatch) return error.PartsMismatch;
    for (out, 0..) |*o, i| {
        var s: f32 = 0;
        for (0..parts) |p| s += accs[i + p * out.len];
        o.* = bits(s);
    }
}

/// The unfused softcap kernel, in place over a stored bf16 buffer.
pub fn graphSoftcap(m: Math, x: []u16, s: Softcap) void {
    for (x) |*h| {
        const q = bits(bf16_round.value(h.*) / s.cap);
        const t = bits(m.tanh(bf16_round.value(q)));
        h.* = bits(bf16_round.value(t) * s.cap);
    }
}

/// The unfused SwiGLU kernel over stored rows of [gate | up], `width` wide each, into rows of `width`.
pub fn graphSwiglu(m: Math, gu: []const u16, width: usize, act: []u16, s: Swiglu) Error!void {
    if (width == 0 or act.len % width != 0) return error.RowsLengthMismatch;
    const pairs = std.math.mul(usize, 2, act.len) catch return error.RowsLengthMismatch;
    if (gu.len != pairs) return error.RowsLengthMismatch;
    for (act, 0..) |*o, i| {
        const row = gu[i / width * 2 * width ..][0 .. 2 * width];
        const g = bits(fmin(bf16_round.value(row[i % width]), s.lim));
        const u = bits(fmin(fmax(bf16_round.value(row[width + i % width]), -s.lim), s.lim));
        const e = bits(m.exp(@abs(bf16_round.value(g))));
        const den = bits(1 + bf16_round.value(e));
        const y = bits(1 / bf16_round.value(den));
        const sig = if (bf16_round.value(g) < 0) y else bits(1 - bf16_round.value(y));
        const silu = bits(bf16_round.value(g) * bf16_round.value(sig));
        o.* = bits(bf16_round.value(silu) * bf16_round.value(u));
    }
}

/// The first index where `got` differs from `want` bit for bit (any two NaNs match), or null.
pub fn firstMismatch(want: []const u16, got: []const u16) ?usize {
    if (want.len != got.len) return @min(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        const both_nan = std.math.isNan(bf16_round.value(w)) and std.math.isNan(bf16_round.value(g));
        if (w != g and !both_nan) return i;
    }
    return null;
}
