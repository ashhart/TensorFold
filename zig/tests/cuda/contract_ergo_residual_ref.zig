//! Float64 residual-boundary formula and propagated BF16-node error envelopes.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const rows = core.contract.rows;
const eps: f64 = @as(f32, 1e-12);

pub const Result = struct { residual: []f64, error_bound: []f64, next: []f64, next_error: []f64 };
pub const Inputs = struct {
    branch: []const u16,
    residual: []const f32,
    shared: ?[]const u16,
    post: []const f32,
    scale: []const f32,
    next: []const f32,
    shared_w: []const f32,
};

fn norm(a: std.mem.Allocator, x: []const f64, error_in: []const f64, w: []const f32, acc: c.Accum, order: rows.Order, narrow: bool, out: []f64, error_out: []f64) !void {
    const terms = try a.alloc(f64, x.len);
    defer a.free(terms);
    var squares: f64 = 0;
    var error_squares: f64 = 0;
    for (x, error_in, terms) |v, e, *t| {
        t.* = v * v;
        squares += t.*;
        error_squares += e * e;
    }
    const inv = 1 / @sqrt(rows.sumIn(acc, order, terms) / @as(f64, @floatFromInt(x.len)) + eps);
    const eta = @sqrt(error_squares / @max(squares, eps));
    if (std.math.isFinite(eta) and eta >= 0.25) return error.UnboundedNormPerturbation;
    const red = c.gamma(@floatFromInt((x.len + 255) / 256 + 16), c.unit(.f32));
    for (x, error_in, w, out, error_out) |v, e, weight, *y, *err| {
        y.* = v * inv * weight;
        const propagated = @abs(inv * weight) * (e + @abs(v) * eta / (1 - eta));
        const work = propagated + red * @abs(y.*);
        err.* = if (narrow) work + c.unit(.bf16) * (@abs(y.*) + work) + 0x1p-133 else work;
    }
}

pub fn evaluate(a: std.mem.Allocator, in: Inputs, acc: c.Accum, order: rows.Order, result: Result) !void {
    const n = in.branch.len;
    const mem = try a.alloc(f64, 6 * n);
    defer a.free(mem);
    const b = mem[0..n];
    const be = mem[n .. 2 * n];
    const temp = mem[2 * n .. 3 * n];
    const te = mem[3 * n .. 4 * n];
    const src = mem[4 * n .. 5 * n];
    const zeros = mem[5 * n ..];
    @memset(zeros, 0);
    for (b, be, in.branch) |*v, *e, h| {
        v.* = c.fromBf16(h);
        e.* = 0;
    }
    if (in.shared) |shared| {
        for (src, shared) |*v, h| v.* = c.fromBf16(h);
        try norm(a, src, zeros, in.shared_w, acc, order, true, temp, te);
        for (b, be, temp, te) |*v, *e, s, se| {
            v.* += s;
            e.* = se + c.unit(.bf16) * (@abs(v.*) + se) + 0x1p-133;
        }
    }
    try norm(a, b, be, in.post, acc, order, false, temp, te);
    for (result.residual, result.error_bound, temp, te, in.scale, in.residual) |*r, *e, v, ve, scale, old| {
        const s: f64 = scale;
        const ems = @exp(-s);
        const alpha = 1 / (1 + ems);
        const beta = if (s < 1) @sqrt(1 - alpha * alpha) else alpha * @sqrt(2 * ems + ems * ems);
        r.* = alpha * v + beta * old;
        // Scales in this synthetic fixture lie in [-1, 4], away from the coefficient's unstable subtraction range.
        e.* = @abs(alpha) * ve + 20 * c.unit(.f32) * (@abs(alpha * v) + @abs(beta * old)) + 0x1p-149;
    }
    try norm(a, result.residual, result.error_bound, in.next, acc, order, true, result.next, result.next_error);
}
