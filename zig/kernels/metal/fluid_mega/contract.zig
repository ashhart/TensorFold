//! The megakernel's 0-ULP contract: the unfused graph it must equal bit for bit, and the inputs it is held to.
const std = @import("std");
const bf = @import("bf16_round");
const plan = @import("variant.zig");
const Variant = plan.Variant;
const Shape = plan.Shape;

/// Every NaN output's bits; which NaN the arithmetic makes is up to the device.
pub const canonical_nan: u16 = 0x7fc0;
const least_normal = std.math.floatMin(f32);

/// Weights of [experts, n, k], in words of codes with a scale and bias a group, or two bf16 a word.
pub const Matrix = struct {
    words: []const u32,
    scales: []const u16 = &.{},
    biases: []const u16 = &.{},
};

/// The kernel's input buffers. `x` may hold more rows than the output has, for routes and `previous` to name.
pub const Inputs = struct {
    x: []const u16,
    gate: Matrix,
    up: Matrix,
    gain: []const u16,
    residual: []const u16,
    routes: []const plan.Route,
    taps: []const u16,
    previous: []const u32,
};

/// An output's rounding: bf16_round's, ties to even with subnormals kept, and any NaN canonical.
pub fn stored(v: f32) u16 {
    if (std.math.isNan(v)) return canonical_nan;
    return bf.bits(v);
}

/// silu(g) = g / (1 + e^-g) in float64 and one rounding, for any bf16 gate that is not NaN.
pub fn silu(gate: u16) u16 {
    const g: f64 = bf.value(gate);
    if (g < -700) return 0x8000;
    const s = g / (1 + @exp(-g));
    return bf.bits(@floatCast(bf.bf16(s)));
}

/// bf16(silu(gate) * up). NaN comes out exactly when it goes in: zero against an infinity is a signed zero.
pub fn swiglu(gate: u16, up: u16) u16 {
    if (gate & 0x7fff > 0x7f80 or up & 0x7fff > 0x7f80) return canonical_nan;
    const s = silu(gate);
    if (s & 0x7fff == 0 or up & 0x7fff == 0) return (s ^ up) & 0x8000;
    return stored(bf.value(s) * bf.value(up));
}

/// The kernel's sum order: element i belongs to lane i / 16 % 32, a lane adds in turn, then neighbours pair up.
const Lanes = struct {
    sums: [32]f32 = @splat(0),

    fn of(l: *Lanes, i: usize) *f32 {
        return &l.sums[i / 16 % 32];
    }

    fn total(l: Lanes) f32 {
        var v = l.sums;
        var n: usize = 16;
        while (n > 0) : (n /= 2) for (0..n) |i| {
            v[i] = v[2 * i] + v[2 * i + 1];
        };
        return v[0];
    }
};

/// The graph's fp32 steps. It counts subnormal results, which a GPU may flush, so a fixture can show it has none.
const Steps = struct {
    subnormals: usize = 0,

    fn seen(st: *Steps, v: f32) f32 {
        if (v != 0 and @abs(v) < least_normal) st.subnormals += 1;
        return v;
    }

    fn fma(st: *Steps, a: f32, b: f32, c: f32) f32 {
        return st.seen(@mulAdd(f32, a, b, c));
    }

    /// One row over its RMS, then its gain, each product stored in bf16.
    fn rms(st: *Steps, row: []f32, gain: []const u16, eps: f32) void {
        var lanes: Lanes = .{};
        for (row, 0..) |v, i| lanes.of(i).* = st.fma(v, v, lanes.of(i).*);
        const width: f32 = @floatFromInt(row.len);
        const inverse = st.seen(1 / @sqrt(st.seen(lanes.total() / width) + eps));
        for (row, gain) |*v, g| v.* = bf.round32(st.seen(bf.value(g) * bf.round32(st.seen(v.* * inverse))));
    }

    /// Weight `at` of a matrix: its bf16 half, or its code times the group's scale plus the bias, rounded once.
    fn weight(st: *Steps, v: Variant, m: Matrix, at: usize) f32 {
        const bits: usize = @backingInt(v.quant);
        const per = 32 / bits;
        const word = m.words[at / per] >> @intCast(at % per * bits);
        if (v.quant == .bf16) return bf.value(@truncate(word));
        const code: f32 = @floatFromInt(word & ((@as(u32, 1) << @intCast(bits)) - 1));
        return st.fma(code, bf.value(m.scales[at / v.group]), bf.value(m.biases[at / v.group]));
    }

    /// Weight row `line` times one input row, stored in bf16.
    fn project(st: *Steps, v: Variant, m: Matrix, line: usize, row: []const f32) u16 {
        var lanes: Lanes = .{};
        for (row, 0..) |value, i| {
            const w = st.weight(v, m, line * row.len + i);
            lanes.of(i).* = st.fma(w, value, lanes.of(i).*);
        }
        return stored(lanes.total());
    }
};

/// The contract's output, and how many fp32 steps on the way were subnormal; the caller frees `y`.
pub const Graph = struct { y: []u16, subnormals: usize };

/// Runs `v` one op at a time over whole rows, each op storing bf16 before the next one reads it.
pub fn unfused(gpa: std.mem.Allocator, v: Variant, s: Shape, in: Inputs) !Graph {
    const k: usize = s.k;
    var st: Steps = .{};
    const normed = try gpa.alloc(f32, in.x.len);
    defer gpa.free(normed);
    for (normed, in.x) |*value, h| value.* = bf.value(h);
    if (v.norm == .rms) for (0..normed.len / k) |r| st.rms(normed[r * k ..][0..k], in.gain, s.eps);

    const mixed = try gpa.dupe(f32, normed);
    defer gpa.free(mixed);
    if (v.mixer == .token_shift) for (in.previous, 0..) |p, r| for (0..k) |i| {
        const past = st.seen(bf.value(in.taps[k + i]) * normed[p * k + i]);
        mixed[r * k + i] = bf.round32(st.fma(bf.value(in.taps[i]), normed[r * k + i], past));
    };

    const y = try gpa.alloc(u16, @as(usize, s.rows) * s.n);
    for (y, 0..) |*out, at| {
        const row = at / s.n;
        var sum: f32 = 0;
        for (0..s.slots) |slot| {
            const dense: plan.Route = .{ .expert = 0, .source = @intCast(row), .weight = 1 };
            const route = if (v.moe == .dense) dense else in.routes[row * s.slots + slot];
            const line = @as(usize, route.expert) * s.n + at % s.n;
            const input = mixed[route.source * k ..][0..k];
            out.* = st.project(v, in.gate, line, input);
            if (v.act == .swiglu) out.* = swiglu(out.*, st.project(v, in.up, line, input));
            sum = st.fma(route.weight, bf.value(out.*), sum);
        }
        if (v.moe == .mixture) out.* = stored(sum);
        if (v.residual) out.* = stored(st.seen(bf.value(in.residual[at]) + bf.value(out.*)));
    }
    return .{ .y = y, .subnormals = st.subnormals };
}

/// The first output whose bits differ from the contract's.
pub const Mismatch = struct { row: usize, col: usize, want: u16, got: u16 };

pub fn firstMismatch(want: []const u16, got: []const u16, n: usize) ?Mismatch {
    std.debug.assert(want.len == got.len);
    for (want, got, 0..) |w, g, at| if (w != g) return .{ .row = at / n, .col = at % n, .want = w, .got = g };
    return null;
}

/// Random inputs for a variant and shape: three experts, and two input rows more than the output has.
pub const Fixture = struct {
    pub const experts = 3;
    pub const spare_rows = 2;

    arena: std.heap.ArenaAllocator,
    in: Inputs,

    pub fn init(gpa: std.mem.Allocator, seed: u64, v: Variant, s: Shape) !Fixture {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        const rows = s.rows + spare_rows;
        const x = try normal(a, r, @as(usize, rows) * s.k, 1.5);
        const gate = try matrix(a, r, v, s);
        const up = try matrix(a, r, v, s);
        const gain = try uniform(a, r, s.k, 0.5, 1.5);
        const residual = try normal(a, r, @as(usize, s.rows) * s.n, 1);
        const taps = try uniform(a, r, 2 * @as(usize, s.k), 0.1, 0.9);
        const routes = try a.alloc(plan.Route, @as(usize, s.rows) * s.slots);
        for (routes) |*route| route.* = .{
            .expert = r.uintLessThan(u32, experts),
            .source = r.uintLessThan(u32, rows),
            .weight = 0.1 + 0.8 * r.float(f32),
        };
        const previous = try a.alloc(u32, rows);
        for (previous) |*p| p.* = r.uintLessThan(u32, rows);
        return .{ .arena = arena, .in = .{
            .x = x,
            .gate = gate,
            .up = up,
            .gain = gain,
            .residual = residual,
            .routes = routes,
            .taps = taps,
            .previous = previous,
        } };
    }

    pub fn deinit(f: *Fixture) void {
        f.arena.deinit();
    }

    fn normal(a: std.mem.Allocator, r: std.Random, len: usize, scale: f32) ![]u16 {
        const out = try a.alloc(u16, len);
        for (out) |*h| h.* = bf.bits(scale * r.floatNorm(f32));
        return out;
    }

    fn uniform(a: std.mem.Allocator, r: std.Random, len: usize, low: f32, high: f32) ![]u16 {
        const out = try a.alloc(u16, len);
        for (out) |*h| h.* = bf.bits(low + (high - low) * r.float(f32));
        return out;
    }

    /// Codes over their whole range, with biases near minus half of it, so the weights straddle zero.
    fn matrix(a: std.mem.Allocator, r: std.Random, v: Variant, s: Shape) !Matrix {
        const weights = @as(usize, experts) * s.n * s.k;
        if (v.quant == .bf16) {
            const halves = try normal(a, r, weights, 0.1);
            const words = try a.alloc(u32, weights / 2);
            for (words, 0..) |*w, i| w.* = @as(u32, halves[2 * i + 1]) << 16 | halves[2 * i];
            return .{ .words = words };
        }
        const bits: usize = @backingInt(v.quant);
        const words = try a.alloc(u32, weights * bits / 32);
        for (words) |*w| w.* = r.int(u32);
        const span: f32 = if (v.quant == .affine4) 16 else 256;
        const scales = try uniform(a, r, weights / v.group, 0.2 / span, 0.5 / span);
        const biases = try a.alloc(u16, scales.len);
        for (biases, scales) |*b, q| b.* = bf.bits(-bf.value(q) * span * (0.4 + 0.2 * r.float(f32)));
        return .{ .words = words, .scales = scales, .biases = biases };
    }
};
