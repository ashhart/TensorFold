//! The Gated DeltaNet recurrence's per-row arithmetic, emitted in one order for the single-row and chunked scans.
const kernels_ops = @import("kernels_ops.zig");
const Builder = kernels_ops.Builder;
const emitSigmoid = kernels_ops.emitSigmoid;
const emitWgSum32 = kernels_ops.emitWgSum32;

/// Scales the lane's four q and four k slots to unit RMS (q also by 1/dk, k by 1/sqrt(dk)) when do_l2 holds.
pub fn emitQkNormalize(b: *Builder, q_vars: [4]u32, k_vars: [4]u32, do_l2: u32, dk_f: u32, inv_dk: u32, rsqrt_dk: u32, shared_red: u32) void {
    const tf32 = b.typeF32();
    const if_l2 = b.ifBegin(do_l2);
    const q0 = b.loadVar(q_vars[0], tf32);
    const q1 = b.loadVar(q_vars[1], tf32);
    const q2 = b.loadVar(q_vars[2], tf32);
    const q3 = b.loadVar(q_vars[3], tf32);
    const sq_q = emitWgSum32(b, b.fma(q0, q0, b.fma(q1, q1, b.fma(q2, q2, b.fmul(q3, q3)))), shared_red);
    const scale_q = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_q, dk_f), b.constF32(1e-6))), inv_dk);
    b.storeVar(q_vars[0], b.fmul(q0, scale_q));
    b.storeVar(q_vars[1], b.fmul(q1, scale_q));
    b.storeVar(q_vars[2], b.fmul(q2, scale_q));
    b.storeVar(q_vars[3], b.fmul(q3, scale_q));

    const k0 = b.loadVar(k_vars[0], tf32);
    const k1 = b.loadVar(k_vars[1], tf32);
    const k2 = b.loadVar(k_vars[2], tf32);
    const k3 = b.loadVar(k_vars[3], tf32);
    const sq_k = emitWgSum32(b, b.fma(k0, k0, b.fma(k1, k1, b.fma(k2, k2, b.fmul(k3, k3)))), shared_red);
    const scale_k = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_k, dk_f), b.constF32(1e-6))), rsqrt_dk);
    b.storeVar(k_vars[0], b.fmul(k0, scale_k));
    b.storeVar(k_vars[1], b.fmul(k1, scale_k));
    b.storeVar(k_vars[2], b.fmul(k2, scale_k));
    b.storeVar(k_vars[3], b.fmul(k3, scale_k));
    b.ifEnd(if_l2);
}

pub const Gates = struct { forget: u32, mix: u32 };

/// The row's decay exp(-exp(a_log) * softplus(a + dt_bias)) and its write strength sigmoid(b).
pub fn emitGates(b: *Builder, av: u32, bv: u32, dt_bias_val: u32, exp_a_log: u32) Gates {
    const shifted = b.fadd(av, dt_bias_val);
    const sp = b.fadd(b.fMax(shifted, b.constF32(0.0)), b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(shifted))))));
    const forget = b.exp(b.fneg(b.fmul(exp_a_log, sp)));
    return .{ .forget = forget, .mix = emitSigmoid(b, bv) };
}

/// One value column's delta-rule update of the lane's four state slots; returns the column's 32-lane output sum.
pub fn emitColumnUpdate(b: *Builder, s_col: [4]u32, kv: [4]u32, qv: [4]u32, gates: Gates, v_val: u32, shared_red: u32) u32 {
    const tf32 = b.typeF32();
    const t0 = b.fmul(b.loadVar(s_col[0], tf32), gates.forget);
    const t1 = b.fmul(b.loadVar(s_col[1], tf32), gates.forget);
    const t2 = b.fmul(b.loadVar(s_col[2], tf32), gates.forget);
    const t3 = b.fmul(b.loadVar(s_col[3], tf32), gates.forget);

    const dot_tk = b.fma(t0, kv[0], b.fma(t1, kv[1], b.fma(t2, kv[2], b.fmul(t3, kv[3]))));
    const remembered = emitWgSum32(b, dot_tk, shared_red);
    const corr = b.fmul(b.fsub(v_val, remembered), gates.mix);

    const nt0 = b.fma(kv[0], corr, t0);
    const nt1 = b.fma(kv[1], corr, t1);
    const nt2 = b.fma(kv[2], corr, t2);
    const nt3 = b.fma(kv[3], corr, t3);

    b.storeVar(s_col[0], nt0);
    b.storeVar(s_col[1], nt1);
    b.storeVar(s_col[2], nt2);
    b.storeVar(s_col[3], nt3);

    const dot_tq = b.fma(nt0, qv[0], b.fma(nt1, qv[1], b.fma(nt2, qv[2], b.fmul(nt3, qv[3]))));
    return emitWgSum32(b, dot_tq, shared_red);
}
