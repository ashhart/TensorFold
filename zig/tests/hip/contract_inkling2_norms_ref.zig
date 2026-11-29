//! Host models of the norms' and residuals' baselines: HIP-RMS-W32, HIP-NORM-W, HIP-RETRIEVE-W32, HIP-AR-SHARES.
const std = @import("std");
const bf = @import("bf16_round");
const core = @import("core");
const K = @import("inkling2_norms_hip");
const w32 = @import("contract_inkling2_norms_w32.zig");

const Accum = core.contract.spec.Accum;
const Rows = core.contract.rows.Order;
const threads = core.contract.reference_threads;

/// float64 1e-6 narrowed to f32, as both checkpoints' rms_norm_eps parse.
pub const eps: f32 = @floatCast(@as(f64, 1e-6));

/// The contract's geometries: Inkling 2 Mini's and tiny-inkling2-mini's, as hip_norms_test.zig reads each config.
pub const geometries = [2]K.Geometry{
    .{ .hidden = 2304, .eps = eps, .sources = 5 },
    .{ .hidden = 256, .eps = eps, .sources = 4 },
};

/// A config's own rms_norm_eps at hidden 256, far from both checkpoints' 1e-6: kernels must use the eps given.
pub const eps_geometry: K.Geometry = .{ .hidden = 256, .eps = 0.25, .sources = 4 };

/// The widest row the host model takes: Mini's.
pub const max_hidden = 2304;

/// Two fp32 outputs agree: both NaN, or the same bits.
pub fn same32(x: f32, y: f32) bool {
    return (std.math.isNan(x) and std.math.isNan(y)) or @as(u32, @bitCast(x)) == @as(u32, @bitCast(y));
}

/// v's bf16 bits, round to nearest even and every NaN 0x7fc0, as zmath.hpp's tobf.
pub fn tobf(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7fc0;
    return bf.bits(v);
}

/// How the shares join: HIP-AR-SHARES' ascending source order, or a control's (descending, each share fused).
pub const Shares = enum { ascending, descending, fused };
/// HIP-NORM-W, or a control's: x * inv rounded to bf16 before the weight, or no norm at all.
pub const Norm = enum { weight_last, mid_round, none };

/// Where a host model runs a step another way: the orders the cells tell apart from the baselines'.
pub const Orders = struct { rho: w32.Order = .w32, dot: w32.Order = .w32, shares: Shares = .ascending, norm: Norm = .weight_last };

/// HIP-RMS-W32's inverse of one row at eps: the W32 sum of its squares, the mean, plus eps, then 1 / sqrt.
pub fn rho(order: w32.Order, x: []const f32, e: f32) f32 {
    return w32.inverseAt(w32.sumIn(order, x, x), x.len, e);
}

/// HIP-NORM-W: bf16(w * (x * inv)), two f32 multiplies in that order and one bf16 round.
pub fn normW(n: Norm, x: f32, w: u16, inv: f32) u16 {
    const wv = bf.value(w);
    return switch (n) {
        .weight_last => tobf(wv * (x * inv)),
        .mid_round => tobf(wv * bf.value(tobf(x * inv))),
        .none => tobf(x),
    };
}

/// HIP-RMS-W32 then HIP-NORM-W of one row: the embedding norm, and a mix's query 0.
pub fn normRow(o: Orders, x: []const f32, w: []const u16, e: f32, out: []u16) void {
    const inv = rho(o.rho, x, e);
    for (out, x, w) |*y, v, wv| y.* = normW(o.norm, v, wv, inv);
}

/// Source i of n in the order the shares take them.
fn at(s: Shares, n: usize, i: usize) usize {
    return if (s == .descending) n - 1 - i else i;
}

/// HIP-AR-SHARES' weights: the max from -inf, Zig's f32 @exp of each difference, their sum from +0, then each quotient.
pub fn softmax(s: Shares, l: []const f32, w: []f32) void {
    var top: f32 = -std.math.inf(f32);
    for (l) |v| top = @max(top, v);
    var den: f32 = 0;
    for (0..l.len) |i| den = den + @exp(l[at(s, l.len, i)] - top);
    for (w, l) |*x, v| x.* = @exp(v - top) / den;
}

/// One row's residual against one query: z_j = x_j * inv_j; logits under HIP-RETRIEVE-W32; h = sum of w_j z_j from +0.
pub fn residual(o: Orders, xs: []const []const f32, invs: []const f32, q: []const f32, scale: f32, h: []f32) void {
    const n = xs.len;
    std.debug.assert(n > 0 and n <= K.max_sources and invs.len == n and h.len <= max_hidden);
    var z: [max_hidden]f32 = undefined;
    var l: [K.max_sources]f32 = undefined;
    for (xs, invs, l[0..n]) |x, inv, *logit| {
        for (z[0..h.len], x) |*v, s| v.* = s * inv;
        logit.* = w32.sumIn(o.dot, q, z[0..h.len]) * scale;
    }
    var w: [K.max_sources]f32 = undefined;
    softmax(o.shares, l[0..n], w[0..n]);
    for (h, 0..) |*y, e| {
        var acc: f32 = 0;
        for (0..n) |i| {
            const j = at(o.shares, n, i);
            const zv = xs[j][e] * invs[j];
            acc = if (o.shares == .fused) @mulAdd(f32, w[j], zv, acc) else acc + w[j] * zv;
        }
        y.* = acc;
    }
}

/// A residual call as the host model takes it: every source's rows widened to f32, the blocks then the partial.
pub const Call = struct {
    /// [rows][hidden] each.
    sources: []const []const f32,
    /// f32 [nq][hidden]; null: a mix's query 0, the partial alone.
    query: ?[]const f32,
    nq: usize,
    rows: usize,
    hidden: usize,
    eps: f32,
    /// A mix's norm weights, bf16 [hidden] a query; null: the raw residual.
    norms: ?[]const []const u16 = null,
};

/// Every row's raw residual, f32 [nq][rows][hidden].
pub fn ar(o: Orders, c: Call, out: []f32) !void {
    if (c.query == null or c.norms != null) return error.BadShape;
    try runRows(o, c, .{ .f32 = out });
}

/// Every row's residual normed by its query's weight, bf16 [nq][rows][hidden]; query 0 norms the partial alone.
pub fn mix(o: Orders, c: Call, out: []u16) !void {
    if (c.norms == null) return error.BadShape;
    try runRows(o, c, .{ .bf16 = out });
}

const Out = union(enum) { f32: []f32, bf16: []u16 };

const Job = struct {
    o: Orders,
    c: *const Call,
    out: Out,
    lo: usize,
    hi: usize,

    pub fn run(j: *Job) void {
        const c = j.c;
        const H = c.hidden;
        var x: [K.max_sources][max_hidden]f32 = undefined;
        var xs: [K.max_sources][]const f32 = undefined;
        var invs: [K.max_sources]f32 = undefined;
        var h: [max_hidden]f32 = undefined;
        const n = c.sources.len;
        for (j.lo..j.hi) |t| {
            for (c.sources, 0..) |src, i| {
                @memcpy(x[i][0..H], src[t * H ..][0..H]);
                xs[i] = x[i][0..H];
                invs[i] = rho(j.o.rho, xs[i], c.eps);
            }
            for (0..c.nq) |q| {
                const at_out = (q * c.rows + t) * H;
                if (c.query) |queries| {
                    residual(j.o, xs[0..n], invs[0..n], queries[q * H ..][0..H], K.queryScale(H), h[0..H]);
                } else @memcpy(h[0..H], xs[n - 1]);
                switch (j.out) {
                    .f32 => |out| @memcpy(out[at_out..][0..H], h[0..H]),
                    .bf16 => |out| normRow(j.o, h[0..H], c.norms.?[q], c.eps, out[at_out..][0..H]),
                }
            }
        }
    }
};

fn runRows(o: Orders, c: Call, out: Out) !void {
    const H = c.hidden;
    const len = switch (out) {
        inline else => |s| s.len,
    };
    if (H == 0 or H > max_hidden or H % K.width_step != 0 or c.sources.len == 0 or c.sources.len > K.max_sources) return error.BadShape;
    if (c.nq == 0 or c.nq > K.max_queries or len != c.nq * c.rows * H) return error.BadShape;
    if (c.query) |q| {
        if (q.len != c.nq * H) return error.BadShape;
    } else if (c.nq != 1) return error.BadShape;
    for (c.sources) |s| if (s.len != c.rows * H) return error.BadShape;
    if (c.norms) |norms| {
        if (norms.len < c.nq) return error.BadShape;
        for (norms[0..c.nq]) |w| if (w.len != H) return error.BadShape;
    }
    var jobs: [threads.maximum]Job = undefined;
    const n = threads.count(threads.maximum, c.rows);
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .o = o, .c = &c, .out = out, .lo = c.rows * i / n, .hi = c.rows * (i + 1) / n };
    threads.run(Job, jobs[0..n], .normal);
}

/// Every row's embedding: its id's table row through HIP-RMS-W32 and HIP-NORM-W, bf16 [rows][hidden].
pub fn embed(o: Orders, ids: []const i32, table: []const u16, w: []const u16, e: f32, out: []u16) void {
    const H = w.len;
    var x: [max_hidden]f32 = undefined;
    for (ids, 0..) |id, t| {
        const row = table[@as(usize, @intCast(id)) * H ..][0..H];
        for (x[0..H], row) |*v, b| v.* = bf.value(b);
        normRow(o, x[0..H], w, e, out[t * H ..][0..H]);
    }
}

/// One sum of terms as an accumulator gives it (gate 4).
pub fn sum(acc: Accum, order: Rows, terms: []const f64) f32 {
    return @floatCast(core.contract.rows.sumIn(acc, order, terms));
}

/// rho's inverse with the sum of squares in `acc` and `order` (gate 4).
pub fn simInverse(acc: Accum, order: Rows, x: []const f64, terms: []f64, e: f32) f32 {
    for (terms[0..x.len], x) |*t, v| {
        const a: f32 = @floatCast(v);
        t.* = a * a;
    }
    const mean = sum(acc, order, terms[0..x.len]) / @as(f32, @floatFromInt(x.len));
    return 1 / @sqrt(mean + e);
}

/// One row's norm with its sum of squares in `acc` and `order`, its other steps in f32 (gate 4).
pub fn simNorm(acc: Accum, order: Rows, x: []const f64, w: []const u16, e: f32, out: []f64, terms: []f64) void {
    const inv = simInverse(acc, order, x, terms, e);
    for (out, x, w) |*y, v, wv| y.* = bf.value(normW(.weight_last, @floatCast(v), wv, inv));
}

/// One row's residual for one query, each sum in `acc` and `order` and the rest in f32 (gate 4); z: n x hidden scratch.
pub fn simResidual(acc: Accum, order: Rows, xs: []const []const f64, q: []const f32, e: f32, z: []f32, h: []f64, terms: []f64) void {
    const n = xs.len;
    const H = h.len;
    var l: [K.max_sources]f64 = undefined;
    for (xs, 0..) |x, j| {
        const inv = simInverse(acc, order, x, terms, e);
        const zj = z[j * H ..][0..H];
        for (zj, x) |*v, s| v.* = @as(f32, @floatCast(s)) * inv;
        for (terms[0..H], q, zj) |*t, qv, v| t.* = qv * v;
        l[j] = sum(acc, order, terms[0..H]) * K.queryScale(H);
    }
    var top: f32 = -std.math.inf(f32);
    for (l[0..n]) |v| top = @max(top, @as(f32, @floatCast(v)));
    var ex: [K.max_sources]f64 = undefined;
    for (ex[0..n], l[0..n]) |*x, v| x.* = @exp(@as(f32, @floatCast(v)) - top);
    const den = sum(acc, order, ex[0..n]);
    var share: [K.max_sources]f64 = undefined;
    for (h, 0..) |*y, c| {
        for (share[0..n], ex[0..n], 0..) |*s, x, j| s.* = (@as(f32, @floatCast(x)) / den) * z[j * H + c];
        y.* = sum(acc, order, share[0..n]);
    }
}

/// The dot cell's banks: every element +-1,024, so x * inv is exactly +-1 at the checkpoints' eps.
pub fn dotBank(bank: []u16, negative: bool) void {
    @memset(bank, bf.bits(if (negative) -1024 else 1024));
}

/// Gate 4's row: +-1 with three +-256 at 7, H / 2 and H - 5, whose squares sum exactly in fp32 and overflow fp16.
pub fn stressRow(r: std.Random, x: []f64) void {
    const H = x.len;
    for (x) |*v| v.* = if (r.boolean()) 1 else -1;
    for ([3]usize{ 7, H / 2, H - 5 }) |e| x[e] = if (r.boolean()) 256 else -256;
}

/// Gate 4's query columns for a salt: one at 0 mod 4, one at 1 mod 4, so they never meet.
pub fn stressColumns(H: usize, salt: usize) [2]usize {
    return .{ (131 * salt + 17) % H & ~@as(usize, 3), (977 * salt + 300) % H & ~@as(usize, 3) | 1 };
}

/// Gate 4's query: 1 and -2 at its two columns, so every dot sums two exact products, in any order the same.
pub fn stressQuery(q: []f32, salt: usize) void {
    @memset(q, 0);
    const cols = stressColumns(q.len, salt);
    q[cols[0]] = 1;
    q[cols[1]] = -2;
}

/// Gate 4's row at a nondefault eps of 0.25: 0 at every fourth element and +-1 elsewhere, so mean + eps = 1 exactly.
pub fn stressQuarter(r: std.Random, x: []f64) void {
    for (x, 0..) |*v, e| v.* = if (e % 4 == 3) 0 else if (r.boolean()) 1 else -1;
}

/// Gate 4's mix source: +-1,024, so x * inv is +-1 at the checkpoints' eps and, with `stressLevel`, h is 0 or +-1.
pub fn stressBank(r: std.Random, x: []f64) void {
    for (x) |*v| v.* = if (r.boolean()) 1024 else -1024;
}

/// Gate 4's mix sources set positive at every query's stress columns, so each query's logits are equal.
pub fn stressLevel(x: []f64, nq: usize) void {
    for (0..nq) |q| for (stressColumns(x.len, q)) |col| {
        x[col] = @abs(x[col]);
    };
}

/// One row's mix against one query with every sum in `acc` and `order` (gate 4): the residual, then its norm.
pub fn simMix(acc: Accum, order: Rows, xs: []const []const f64, q: []const f32, w: []const u16, e: f32, z: []f32, h: []f64, out: []f64, terms: []f64) void {
    simResidual(acc, order, xs, q, e, z, h, terms);
    simNorm(acc, order, h, w, e, out, terms);
}

/// A weight between 2^-8 and 2^8 at which HIP-NORM-W's outputs of x under the inverses a and b differ in bf16.
pub fn probe(x: f32, a: f32, b: f32) ?u16 {
    var w: u16 = 0x3b80; // 2^-8
    while (w < 0x4380) : (w += 1) if (normW(.weight_last, x, w, a) != normW(.weight_last, x, w, b)) return w; // to 2^8
    return null;
}

/// A probe weight set at the first element from `from` whose x one finds: the element whose output tells a from b.
pub fn plantProbe(x: []const f32, a: f32, b: f32, w: []u16, from: usize) ?usize {
    if (a == b) return null;
    for (from..x.len) |e| if (x[e] != 0) if (probe(x[e], a, b)) |v| {
        w[e] = v;
        return e;
    };
    return null;
}

/// The probe's rho cell: 2^12, then bf16 in [1/2, 1], whose squares a serial chain loses and W32's other lanes keep.
pub fn rhoProbeBank(r: std.Random, bank: []u16) void {
    for (bank) |*v| v.* = bf.bits(0.5 + r.float(f32) * 0.5);
    bank[0] = bf.bits(4096);
}

test {
    _ = @import("contract_inkling2_norms_ref_test.zig");
}
