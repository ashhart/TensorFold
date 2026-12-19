const std = @import("std");
const plan = @import("plan.zig");

pub const Error = plan.Error;

pub const Inputs = struct {
    seq_len: usize,
    dk: usize,
    dv: usize,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g: []const f32,
    beta: []const f32,
    init_state: []const f32,
};

pub fn validateInputs(inp: Inputs) Error!void {
    if (inp.seq_len == 0 or inp.dk == 0 or inp.dv == 0) return error.InvalidShape;
    const qk_len = std.math.mul(usize, inp.seq_len, inp.dk) catch return error.InvalidShape;
    const v_len = std.math.mul(usize, inp.seq_len, inp.dv) catch return error.InvalidShape;
    const s_len = std.math.mul(usize, inp.dk, inp.dv) catch return error.InvalidShape;
    if (inp.q.len != qk_len or inp.k.len != qk_len or inp.v.len != v_len) return error.LengthMismatch;
    if (inp.g.len != inp.seq_len or inp.beta.len != inp.seq_len or inp.init_state.len != s_len) {
        return error.LengthMismatch;
    }
    for (inp.q) |x| if (!std.math.isFinite(x)) return error.NonFiniteValue;
    for (inp.k) |x| if (!std.math.isFinite(x)) return error.NonFiniteValue;
    for (inp.v) |x| if (!std.math.isFinite(x)) return error.NonFiniteValue;
    for (inp.init_state) |x| if (!std.math.isFinite(x)) return error.NonFiniteValue;
    for (inp.g) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteValue;
        if (x > 0.0) return error.DecayPositive;
    }
    for (inp.beta) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteValue;
        if (x < 0.0 or x > 2.0) return error.BetaOutOfRange;
    }
}

// IEEE-754 round-to-nearest-even truncation of f32 to 10-bit TF32 significand.
pub fn roundToTf32(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const exp: u32 = (bits >> 23) & 0xff;
    if (exp == 0xff or (bits & 0x7fffffff) == 0) return x;
    const lsb: u32 = (bits >> 13) & 1;
    const rounded: u32 = (bits +% 0x0fff +% lsb) & 0xffffe000;
    return @bitCast(rounded);
}

inline fn qOp(x: f32, prec: plan.GemmPrecision) f32 {
    return switch (prec) {
        .fp32 => x,
        .tf32 => roundToTf32(x),
    };
}

// Exact non-positive decay exp(sum_{r=lo+1..hi} g[r]) in f64 without prefix-sum cancellation.
fn decayRangeExp(g: []const f32, lo: usize, hi: usize) f32 {
    var acc: f64 = 0.0;
    for (lo + 1..hi + 1) |r| acc += @as(f64, g[r]);
    return @floatCast(@exp(acc));
}

// Ground-truth f64 sequential GatedDeltaNet recurrence matching TensorFold's decayed-state read.
pub fn runSequentialF64(inp: Inputs, out_f64: []f64, final_state_f64: []f64) Error!void {
    try validateInputs(inp);
    if (out_f64.len != inp.seq_len * inp.dv or final_state_f64.len != inp.dk * inp.dv) {
        return error.LengthMismatch;
    }
    for (inp.init_state, 0..) |sv, idx| final_state_f64[idx] = @floatCast(sv);

    for (0..inp.seq_len) |t| {
        const alpha: f64 = @exp(@as(f64, inp.g[t]));
        const beta: f64 = @floatCast(inp.beta[t]);
        const k_row = inp.k[t * inp.dk .. (t + 1) * inp.dk];
        const q_row = inp.q[t * inp.dk .. (t + 1) * inp.dk];
        const v_row = inp.v[t * inp.dv .. (t + 1) * inp.dv];
        const o_row = out_f64[t * inp.dv .. (t + 1) * inp.dv];

        for (0..inp.dv) |j| {
            var kv: f64 = 0.0;
            for (0..inp.dk) |i| {
                const idx = i * inp.dv + j;
                const dec = final_state_f64[idx] * alpha;
                final_state_f64[idx] = dec;
                kv += dec * @as(f64, k_row[i]);
            }
            const delta = (@as(f64, v_row[j]) - kv) * beta;
            var out_acc: f64 = 0.0;
            for (0..inp.dk) |i| {
                const idx = i * inp.dv + j;
                const next_s = final_state_f64[idx] + @as(f64, k_row[i]) * delta;
                final_state_f64[idx] = next_s;
                out_acc += next_s * @as(f64, q_row[i]);
            }
            if (!std.math.isFinite(out_acc)) return error.NonFiniteValue;
            o_row[j] = out_acc;
        }
    }
    for (final_state_f64) |sv| if (!std.math.isFinite(sv)) return error.NonFiniteValue;
}

// Exact f32 sequential GatedDeltaNet recurrence matching TensorFold's decayed-state read.
pub fn runSequentialF32(inp: Inputs, out_f32: []f32, final_state_f32: []f32) Error!void {
    try validateInputs(inp);
    if (out_f32.len != inp.seq_len * inp.dv or final_state_f32.len != inp.dk * inp.dv) {
        return error.LengthMismatch;
    }
    @memcpy(final_state_f32, inp.init_state);

    for (0..inp.seq_len) |t| {
        const alpha: f32 = @exp(inp.g[t]);
        const beta: f32 = inp.beta[t];
        const k_row = inp.k[t * inp.dk .. (t + 1) * inp.dk];
        const q_row = inp.q[t * inp.dk .. (t + 1) * inp.dk];
        const v_row = inp.v[t * inp.dv .. (t + 1) * inp.dv];
        const o_row = out_f32[t * inp.dv .. (t + 1) * inp.dv];

        for (0..inp.dv) |j| {
            var kv: f32 = 0.0;
            for (0..inp.dk) |i| {
                const idx = i * inp.dv + j;
                const dec = final_state_f32[idx] * alpha;
                final_state_f32[idx] = dec;
                kv += dec * k_row[i];
            }
            const delta = (v_row[j] - kv) * beta;
            var out_acc: f32 = 0.0;
            for (0..inp.dk) |i| {
                const idx = i * inp.dv + j;
                const next_s = final_state_f32[idx] + k_row[i] * delta;
                final_state_f32[idx] = next_s;
                out_acc += next_s * q_row[i];
            }
            if (!std.math.isFinite(out_acc)) return error.NonFiniteValue;
            o_row[j] = out_acc;
        }
    }
    for (final_state_f32) |sv| if (!std.math.isFinite(sv)) return error.NonFiniteValue;
}

// Chunkwise Householder WY GDN using non-positive decay exponents exp(gamma[t] - gamma[j]) <= 1.
pub fn runChunkwiseWy(
    gpa: std.mem.Allocator,
    inp: Inputs,
    chunk_size: usize,
    precision: plan.GemmPrecision,
    out_f32: []f32,
    final_state_f32: []f32,
) !void {
    try validateInputs(inp);
    if (chunk_size > std.math.maxInt(u32) or !plan.isValidChunkSize(@intCast(chunk_size))) {
        return error.InvalidChunkSize;
    }
    if (out_f32.len != inp.seq_len * inp.dv or final_state_f32.len != inp.dk * inp.dv) {
        return error.LengthMismatch;
    }

    const c = chunk_size;
    const dk = inp.dk;
    const dv = inp.dv;
    const gamma = try gpa.alloc(f64, c);
    defer gpa.free(gamma);
    const m_mat = try gpa.alloc(f32, c * c);
    defer gpa.free(m_mat);
    const a_mat = try gpa.alloc(f32, c * c);
    defer gpa.free(a_mat);
    const t_mat = try gpa.alloc(f32, c * c);
    defer gpa.free(t_mat);
    const qk_mat = try gpa.alloc(f32, c * c);
    defer gpa.free(qk_mat);
    const w_mat = try gpa.alloc(f32, c * dk);
    defer gpa.free(w_mat);
    const u_mat = try gpa.alloc(f32, c * dv);
    defer gpa.free(u_mat);
    const delta_mat = try gpa.alloc(f32, c * dv);
    defer gpa.free(delta_mat);
    const k_scaled = try gpa.alloc(f32, c * dk);
    defer gpa.free(k_scaled);
    const q_scaled = try gpa.alloc(f32, c * dk);
    defer gpa.free(q_scaled);

    @memcpy(final_state_f32, inp.init_state);

    var start: usize = 0;
    while (start < inp.seq_len) : (start += c) {
        const len = @min(c, inp.seq_len - start);
        const g_chunk = inp.g[start .. start + len];
        var g_acc: f64 = 0.0;
        for (0..len) |t| {
            g_acc += @as(f64, g_chunk[t]);
            gamma[t] = g_acc;
        }

        // Build strictly lower-triangular M[t, j] = beta[t] * exp(gamma[t] - gamma[j]) * (k_t . k_j).
        @memset(m_mat[0 .. len * len], 0.0);
        for (1..len) |t| {
            const k_t = inp.k[(start + t) * dk .. (start + t + 1) * dk];
            const bt = inp.beta[start + t];
            for (0..t) |j| {
                const k_j = inp.k[(start + j) * dk .. (start + j + 1) * dk];
                var dot: f32 = 0.0;
                for (0..dk) |d| dot += qOp(k_t[d], precision) * qOp(k_j[d], precision);
                const decay = decayRangeExp(g_chunk, j, t);
                m_mat[t * len + j] = bt * decay * dot;
            }
        }

        // Invert (I + M) via unit lower-triangular forward substitution, then T = (I + M)^{-1} diag(beta).
        @memset(a_mat[0 .. len * len], 0.0);
        @memset(t_mat[0 .. len * len], 0.0);
        for (0..len) |t| {
            a_mat[t * len + t] = 1.0;
            for (0..t) |j| {
                var sum: f32 = 0.0;
                for (j..t) |m| sum += m_mat[t * len + m] * a_mat[m * len + j];
                a_mat[t * len + j] = -sum;
            }
            for (0..t + 1) |j| {
                t_mat[t * len + j] = a_mat[t * len + j] * inp.beta[start + j];
            }
        }

        // Compute W = T * diag(exp(gamma)) * K and U = T * V.
        for (0..len) |t| {
            for (0..dk) |d| {
                var acc: f32 = 0.0;
                for (0..t + 1) |j| {
                    const k_jd = inp.k[(start + j) * dk + d] * @as(f32, @floatCast(@exp(gamma[j])));
                    acc += qOp(t_mat[t * len + j], precision) * qOp(k_jd, precision);
                }
                w_mat[t * dk + d] = acc;
            }
            for (0..dv) |d| {
                var acc: f32 = 0.0;
                for (0..t + 1) |j| {
                    const v_jd = inp.v[(start + j) * dv + d];
                    acc += qOp(t_mat[t * len + j], precision) * qOp(v_jd, precision);
                }
                u_mat[t * dv + d] = acc;
            }
        }

        // Compute chunk deltas Delta = U - W * S_c.
        for (0..len) |t| {
            for (0..dv) |j| {
                var ws: f32 = 0.0;
                for (0..dk) |i| {
                    ws += qOp(w_mat[t * dk + i], precision) * qOp(final_state_f32[i * dv + j], precision);
                }
                delta_mat[t * dv + j] = u_mat[t * dv + j] - ws;
            }
        }

        // Compute causal attention matrix causal((Q K^T) * exp(gamma[t] - gamma[j])) and Q_scaled.
        @memset(qk_mat[0 .. len * len], 0.0);
        for (0..len) |t| {
            const q_t = inp.q[(start + t) * dk .. (start + t + 1) * dk];
            const eg_t: f32 = @floatCast(@exp(gamma[t]));
            for (0..dk) |d| q_scaled[t * dk + d] = q_t[d] * eg_t;
            for (0..t + 1) |j| {
                const k_j = inp.k[(start + j) * dk .. (start + j + 1) * dk];
                var dot: f32 = 0.0;
                for (0..dk) |d| dot += qOp(q_t[d], precision) * qOp(k_j[d], precision);
                qk_mat[t * len + j] = dot * decayRangeExp(g_chunk, j, t);
            }
        }

        // Intra-chunk outputs: O = Q_scaled * S_c + causal(Q K^T * D) * Delta.
        for (0..len) |t| {
            const o_row = out_f32[(start + t) * dv .. (start + t + 1) * dv];
            for (0..dv) |j| {
                var qs: f32 = 0.0;
                for (0..dk) |i| {
                    qs += qOp(q_scaled[t * dk + i], precision) * qOp(final_state_f32[i * dv + j], precision);
                }
                var intra: f32 = 0.0;
                for (0..t + 1) |m| {
                    intra += qOp(qk_mat[t * len + m], precision) * qOp(delta_mat[m * dv + j], precision);
                }
                const val = qs + intra;
                if (!std.math.isFinite(val)) return error.NonFiniteValue;
                o_row[j] = val;
            }
        }

        // Inter-chunk state update: S_{c+1} = exp(gamma_last) * S_c + K_scaled^T * Delta.
        const gamma_last = gamma[len - 1];
        const decay_last: f32 = @floatCast(@exp(gamma_last));
        for (0..len) |t| {
            const scale = decayRangeExp(g_chunk, t, len - 1);
            const k_t = inp.k[(start + t) * dk .. (start + t + 1) * dk];
            for (0..dk) |d| k_scaled[t * dk + d] = k_t[d] * scale;
        }
        for (0..dk) |i| {
            for (0..dv) |j| {
                var upd: f32 = 0.0;
                for (0..len) |t| {
                    upd += qOp(k_scaled[t * dk + i], precision) * qOp(delta_mat[t * dv + j], precision);
                }
                const next_s = final_state_f32[i * dv + j] * decay_last + upd;
                if (!std.math.isFinite(next_s)) return error.NonFiniteValue;
                final_state_f32[i * dv + j] = next_s;
            }
        }
    }
}
