//! Host references and Gate 4 FP32-accumulation witnesses for qmmf_skinny_sm120 GEMV and fused shared SwiGLU.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const rows = core.contract.rows;

pub fn rbf(x: f32) f32 {
    return c.fromBf16(c.toBf16(x));
}

pub fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

pub fn swigluFromSums(gate_sum: f64, up_sum: f64) f64 {
    const g_bf = rbf(@floatCast(gate_sum));
    const u_bf = rbf(@floatCast(up_sum));
    const act = rbf(siluF32(g_bf)) * u_bf;
    return @as(f64, c.fromBf16(c.toBf16(act)));
}

pub fn gemvRef(x: []const u16, w: []const u16, m: usize, n: usize, k: usize, ldx: usize, scale: f64, want: []f64, mag: []f64) void {
    for (0..m) |r| {
        for (0..n) |j| {
            var sum: f64 = 0;
            var m_acc: f64 = 0;
            for (0..k) |kk| {
                const prod = @as(f64, c.fromBf16(x[r * ldx + kk])) * @as(f64, c.fromBf16(w[j * k + kk]));
                sum += prod;
                m_acc += @abs(prod);
            }
            want[r * n + j] = sum * scale;
            mag[r * n + j] = m_acc * @abs(scale);
        }
    }
}

pub fn sharedSwigluRef(
    x: []const u16,
    w_gate: []const u16,
    w_up: []const u16,
    m: usize,
    n: usize,
    k: usize,
    ldx: usize,
    scale_gate: f64,
    scale_up: f64,
    want: []f64,
    mag: []f64,
) void {
    for (0..m) |r| {
        for (0..n) |j| {
            var sg: f64 = 0;
            var su: f64 = 0;
            var mg: f64 = 0;
            var mu: f64 = 0;
            for (0..k) |kk| {
                const xv: f64 = c.fromBf16(x[r * ldx + kk]);
                const pg = xv * @as(f64, c.fromBf16(w_gate[j * k + kk]));
                const pu = xv * @as(f64, c.fromBf16(w_up[j * k + kk]));
                sg += pg;
                su += pu;
                mg += @abs(pg);
                mu += @abs(pu);
            }
            const g_s = sg * scale_gate;
            const u_s = su * scale_up;
            want[r * n + j] = swigluFromSums(g_s, u_s);
            mag[r * n + j] = @max(mg * @abs(scale_gate), mu * @abs(scale_up));
        }
    }
}

/// Exact BF16-lossless Gate 4 witness for sharedSwiGLU: gate sums to +16 in FP32, NaN in FP16, +1024/+2048 in BF16.
pub fn fillSwigluStress(x: []u16, w_gate: []u16, w_up: []u16, m: usize, n: usize, k: usize) void {
    const zero = c.toBf16(0.0);
    @memset(x, zero);
    @memset(w_gate, zero);
    @memset(w_up, zero);
    for (0..m) |r| {
        x[r * k + 0] = c.toBf16(2048.0);
        x[r * k + 1] = c.toBf16(16.0);
        x[r * k + 2] = c.toBf16(1.0);
        x[r * k + 16] = c.toBf16(2048.0);
        x[r * k + 17] = c.toBf16(8.0);
    }
    for (0..n) |j| {
        w_gate[j * k + 0] = c.toBf16(128.0);
        w_gate[j * k + 1] = c.toBf16(65.0);
        w_gate[j * k + 16] = c.toBf16(-128.0);
        w_gate[j * k + 17] = c.toBf16(-128.0);
        w_up[j * k + 2] = c.toBf16(1.0);
    }
}

pub fn simulateSwiglu(
    x: []const u16,
    w_gate: []const u16,
    w_up: []const u16,
    m: usize,
    n: usize,
    k: usize,
    ldx: usize,
    acc: c.Accum,
    order: rows.Order,
    terms_g: []f64,
    terms_u: []f64,
    out: []f64,
) void {
    for (0..m) |r| {
        for (0..n) |j| {
            for (0..k) |kk| {
                const xv: f64 = c.fromBf16(x[r * ldx + kk]);
                terms_g[kk] = xv * @as(f64, c.fromBf16(w_gate[j * k + kk]));
                terms_u[kk] = xv * @as(f64, c.fromBf16(w_up[j * k + kk]));
            }
            const sg = rows.sumIn(acc, order, terms_g);
            const su = rows.sumIn(acc, order, terms_u);
            if (!std.math.isFinite(sg) or !std.math.isFinite(su)) {
                out[r * n + j] = std.math.nan(f64);
            } else {
                out[r * n + j] = swigluFromSums(sg, su);
            }
        }
    }
}
