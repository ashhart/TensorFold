//! Inkling 2's ink2_prep under the contract: every output as the card makes it, from the card's own rsqrt and log.
const std = @import("std");
const X = @import("inkling2_xpu");
const core = @import("core");
const probe = @import("contract_probe.zig");
const fill_ = @import("contract_inkling2_fill.zig");

const ref = core.inkling2_attn_ref;
const D = ref.D;
const heads = fill_.heads;
const kv = fill_.kv;
const R = ref.d_rel;

/// `sq8` of the kernel: eight squares added in pairs, then pairs of pairs.
fn sq8(x: []const f32) f32 {
    return ((x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3])) + ((x[4] * x[4] + x[5] * x[5]) + (x[6] * x[6] + x[7] * x[7]));
}

/// Gate 4's replay of the sums: another accumulator width or another order, everything else the card's.
pub const Sim = struct { acc: core.spec.Accum, order: core.gates.Order };

/// A head's sum of squares: each of 16 lanes holds eight values (a rel head, one each), then the card's reduce.
fn headSum(x: []const f32, sim: ?Sim) f32 {
    if (sim) |m| {
        var sq: [D]f64 = undefined;
        for (x, sq[0..x.len]) |v, *o| o.* = @as(f64, v) * @as(f64, v);
        return @floatCast(core.rows.sumIn(m.acc, m.order, sq[0..x.len]));
    }
    var lane: [16]f32 = undefined;
    for (&lane, 0..) |*l, i| l.* = if (x.len == D) sq8(x[i * 8 ..][0..8]) else x[i] * x[i];
    return probe.reduce16(lane);
}

/// The L2 clip's factor, `fmin(thr / (sqrt(ss) + 1e-6f), 1)`: sqrt and divide correctly rounded, fmin dropping a NaN.
fn clipFactor(ss: f32, thr: f32) f32 {
    return @min(thr / (@sqrt(ss) + 1e-6), 1.0);
}

/// Every output as the card makes it: fp32 in the kernel's order, `rsqrt` and `log` the card's own.
pub fn outputs(self: anytype, cfg: X.Prep, ex: []f64, sim: ?Sim) !void {
    const a = self.rig.a;
    const rows = self.shape.rows;
    @memset(ex, 0);
    const tau = try a.alloc(f32, rows);
    defer a.free(tau);
    if (self.global) {
        const arg = try a.alloc(f32, rows);
        defer a.free(arg);
        for (arg, self.pos) |*v, p| v.* = @max(@as(f32, @floatFromInt(p + 1)) / cfg.floor, 1.0);
        try probe.run(&self.rig, .log, arg, tau);
        for (tau) |*t| t.* = 1.0 + cfg.alpha * t.*;
    } else @memset(tau, 1);
    const sz = self.sizes();
    const ring: usize = self.lay.layer.ring;
    var x: [D]f32 = undefined;
    for (0..rows) |r| {
        for (0..heads) |h| {
            for (&x, 0..) |*v, i| v.* = probe.bf32(self.raw[0][(r * heads + h) * D + i]) * probe.bf32(self.scales[0][h * D + i]);
            const f = clipFactor(headSum(&x, sim), cfg.qk_clip);
            for (x, 0..) |v, i| ex[(r * heads + h) * D + i] = stored(self.global, v * f, tau[r]);
            for (x[0..R], 0..) |*v, i| v.* = probe.bf32(self.raw[3][(r * heads + h) * R + i]) * probe.bf32(self.scales[1][h * R + i]);
            const g_ = clipFactor(headSum(x[0..R], sim), cfg.rel_clip);
            for (x[0..R], 0..) |v, i| ex[sz[0] + (r * heads + h) * R + i] = stored(self.global, v * g_, tau[r]);
        }
    }
    // the value rows' norms: one rsqrt of the card's each, then every row
    const arg = try a.alloc(f32, rows * kv);
    defer a.free(arg);
    const inv = try a.alloc(f32, rows * kv);
    defer a.free(inv);
    for (0..rows * kv) |i| {
        for (&x, 0..) |*v, j| v.* = probe.bf32(self.raw[2][i * D + j]);
        arg[i] = headSum(&x, sim) / @as(f32, D) + cfg.eps;
    }
    try probe.run(&self.rig, .rsqrt, arg, inv);
    for (0..rows) |r| for (0..kv) |h| {
        const slot = ((self.stream[r] * kv + h) * ring + self.pos[r] % ring) * D;
        var bad = false;
        for (&x, 0..) |*v, i| {
            v.* = probe.bf32(self.raw[2][(r * kv + h) * D + i]);
            bad = bad or !std.math.isFinite(v.*);
        }
        for (&x, 0..) |*v, i| v.* = probe.bf32(self.raw[1][(r * kv + h) * D + i]);
        const f = clipFactor(headSum(&x, sim), cfg.qk_clip);
        for (x, 0..) |v, i| ex[sz[0] + sz[1] + slot + i] = if (bad) std.math.nan(f64) else stored(self.global, v * f, 1);
        for (0..D) |i| {
            const y = probe.bf32(self.raw[2][(r * kv + h) * D + i]) * inv[r * kv + h];
            ex[sz[0] + sz[1] + sz[2] + slot + i] = if (std.math.isFinite(y)) @as(f64, probe.bf32(probe.toBf(y))) else 0;
        }
    };
}

/// A clipped value as the kernel stores it: bf16 of it, or on a global layer of bf16(x) * tau.
fn stored(global: bool, v: f32, t: f32) f64 {
    return probe.bf32(probe.toBf(if (global) probe.bfr(v) * t else v));
}
