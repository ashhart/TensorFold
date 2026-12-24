//! Chunked-WY (C = 32) TF32 GDN prefill constants, scratch sizing, launch geometry, and CPU reference.

const std = @import("std");

pub const chunk: usize = 32; // C tokens per chunk (low A^-1 condition number and 2+ CTAs/SM)
pub const nk: usize = 16; // key heads
pub const nv: usize = 32; // value heads
pub const dk: usize = 128; // key dim
pub const dv: usize = 128; // value dim
pub const dv_tile: usize = 16; // Kernel 2 value-dim slice; grid y = dv / dv_tile = 8 -> 256 CTAs on 170 SMs

/// Fatbin symbols resolved by cuda.Module.load.
pub const prep_symbol: [:0]const u8 = "fn_gdn_wy_prep";
pub const recur_symbol: [:0]const u8 = "fn_gdn_wy_recur";
pub const fatbin_symbol: [:0]const u8 = "flashnext_gdn_wy";
pub const env_flag: [:0]const u8 = "TF_FLASHNEXT_GDN_WY";

/// True only for exact "1"; unset is false and blank or malformed strings are refused at startup.
pub fn enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    return std.mem.eql(u8, s, "1");
}

pub fn nChunks(rows: usize) u32 {
    return if (rows == 0) 0 else @intCast((rows - 1) / chunk + 1);
}

/// Launch config exactly as in the .cu: prep (n_chunks, nv, 1) x 256, recur (nv, dv/dv_tile, 1) x 64.
pub fn gridPrep(n_chunks: u32) [3]c_int {
    return [_]c_int{ @intCast(n_chunks), @intCast(nv), 1 };
}

pub fn gridRecur() [3]c_int {
    return [_]c_int{ @intCast(nv), @intCast(dv / dv_tile), 1 };
}

pub fn blockDimPrep() c_int {
    return 256;
}

pub fn blockDimRecur() c_int {
    return 64;
}

/// Kernel 2 SMEM per block: sSt dv_tile x (dk + 4) (8448 B) + sUc chunk x (dv_tile + 4) (2560 B).
pub const recur_smem_bytes: usize = (dv_tile * (dk + 4) + chunk * (dv_tile + 4)) * 4; // 8448 + 2560 = 11008

/// fp32 scratch per (chunk, hv) header: 2 x [chunk][dk] + [chunk][chunk] + [chunk] + G_end entry.
pub const scratch_per_header: usize = (2 * chunk * dk + chunk * chunk + chunk + 1) * 4;
pub fn scratchBytes(max_rows: usize) usize {
    return @as(usize, nChunks(max_rows)) * nv * scratch_per_header;
}

/// Exact bf(o) rounding of fn_gdn_rows on the fp32 bit pattern (round to nearest even).
pub fn bfT(v: f32) f32 {
    const u: u32 = @bitCast(v);
    const r: u32 = (u + 0x7FFF + ((u >> 16) & 1)) & ~@as(u32, 0xFFFF);
    return @bitCast(r);
}

/// tf32 operand rounding (10 explicit mantissa bits): what mma.sync tf32 sees of each operand.
pub fn tf32(x: f32) f32 {
    const u: u32 = @bitCast(x);
    const r: u32 = u + 0x0FFF + ((u >> 13) & 1);
    return @bitCast(r & ~@as(u32, 0x1FFF));
}

/// The kernel's bf() per element, only in the fp32 lane (both references share it exactly).
fn bfOut(comptime T: type, x: T) T {
    if (T == f32) {
        const o = bfT(x);
        return o;
    }
    return x;
}

fn mulT(comptime T: type, comptime tf32round: bool, x: T, y: T) T {
    if (tf32round and T == f32) return tf32(x) * tf32(y);
    return x * y;
}

fn loggT(x: f32) f32 {
    return @log(@max(x, 1e-30));
}

fn loggT64(x: f64) f64 {
    return @log(@max(x, 1e-30));
}

fn logg(comptime T: type, x: T) T {
    if (T == f32) return loggT(x);
    if (T == f64) return loggT64(x);
    return @log(x);
}

fn expT(x: f32) f32 {
    return @exp(x);
}

fn expT64(x: f64) f64 {
    return @exp(x);
}

fn expc(comptime T: type, x: T) T {
    if (T == f32) return expT(x);
    if (T == f64) return expT64(x);
    return @exp(x);
}

// ---- exact serial fn_gdn_rows reference ----

/// Serial recurrence over every row and every head. Comptime T (f32/f64) lets the tests check both.
pub fn serialChain(comptime T: type, qn: []const T, kn: []const T, v: []const T, gb: []const T, state_in: []const T, rows: usize, state_out: []T, ys: []T) void {
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        var St: [dv][dk]T = undefined;
        for (0..dv * dk) |i| St[i / dk][i % dk] = state_in[hv * dv * dk + i];
        for (0..rows) |r| {
            const gval = gb[(r * nv + hv) * 2];
            const bval = gb[(r * nv + hv) * 2 + 1];
            const krow = kn[(r * nk + hk) * dk ..][0..dk];
            const qrow = qn[(r * nk + hk) * dk ..][0..dk];
            const vrow = v[(r * nv + hv) * dv ..][0..dv];
            for (0..dv) |rr| {
                for (0..dk) |cc| St[rr][cc] = St[rr][cc] * gval;
            }
            for (0..dv) |rr| {
                var sum: T = 0;
                for (0..dk) |cc| sum = sum + St[rr][cc] * krow[cc];
                const delta = (vrow[rr] - sum) * bval;
                for (0..dk) |cc| St[rr][cc] = St[rr][cc] + krow[cc] * delta;
            }
            for (0..dv) |rr| {
                var sum: T = 0;
                for (0..dk) |cc| sum = sum + St[rr][cc] * qrow[cc];
                ys[r * nv * dv + hv * dv + rr] = bfOut(T, sum);
            }
        }
        for (0..dv * dk) |i| state_out[hv * dv * dk + i] = St[i / dk][i % dk];
    }
}

// ---- exact chunked-WY reference ----

/// Chunked-WY reference; tf32round emulates mma.sync operand rounding while A/M/W/U/G stay fp32/fp64.
pub fn wyChain(comptime T: type, comptime tf32round: bool, qn: []const T, kn: []const T, v: []const T, gb: []const T, state_in: []const T, rows: usize, state_out: []T, ys: []T) void {
    const C = chunk;
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        var St: [dv][dk]T = undefined;
        for (0..dv * dk) |i| St[i / dk][i % dk] = state_in[hv * dv * dk + i];
        for (0..nChunks(rows)) |ci| {
            const r0 = ci * C;
            const L = if (rows - r0 < C) rows - r0 else C;
            var Glog: [C]T = undefined; // raw log e^{-softplus} per row (0 on padded rows)
            var beta: [C]T = undefined;
            var G: [C]T = undefined; // prefix G_t = sum_{i<=t} log g_i (<= 0)
            for (0..C) |t| {
                Glog[t] = if (t < L) logg(T, gb[(r0 + t) * nv * 2 + hv * 2]) else 0;
                beta[t] = if (t < L) gb[(r0 + t) * nv * 2 + hv * 2 + 1] else 0;
            }
            {
                var acc: T = 0;
                for (0..C) |t| {
                    acc = acc + Glog[t];
                    G[t] = acc;
                }
            }
            // A[s][j] = beta_s * e^{G_s - G_j} * (k_s . k_j), j < s; unit diagonal, 0 above.
            var A: [C][C]T = undefined;
            for (0..C) |s| {
                for (0..C) |j| {
                    if (s == j) {
                        A[s][j] = 1;
                    } else if (j < s and s < L) {
                        var dot: T = 0;
                        for (0..dk) |cc| {
                            const kr = kn[(r0 + s) * nk * dk + hk * dk + cc ..][0];
                            const kj = kn[(r0 + j) * nk * dk + hk * dk + cc ..][0];
                            dot = dot + kr * kj;
                        }
                        A[s][j] = beta[s] * expc(T, G[s] - G[j]) * dot;
                    } else A[s][j] = 0;
                }
            }
            // T = A^-1 by the per-row forward substitution T[s][j] = -sum_{m=j}^{s-1} A[s][m] T[m][j].
            var Tm: [C][C]T = undefined;
            for (0..C) |s| {
                for (0..C) |j| {
                    if (j == s) Tm[s][j] = 1 else if (j < s) {
                        var sum: T = 0;
                        for (j..s) |m| sum = sum + A[s][m] * Tm[m][j];
                        Tm[s][j] = -sum;
                    } else Tm[s][j] = 0;
                }
            }
            // U[s][cc] = sum_{{j<=s}} T[s][j] beta_j v_j[cc]; W[s][cc] = sum_{{j<=s}} T[s][j] beta_j e^{{G_j}} k_j[cc].
            var U: [C][dk]T = undefined;
            var Wm: [C][dk]T = undefined;
            for (0..C) |s| {
                for (0..dk) |cc| {
                    U[s][cc] = 0;
                    Wm[s][cc] = 0;
                }
            }
            for (0..L) |s| {
                for (0..dk) |ccd| {
                    var usum: T = 0;
                    var wsum: T = 0;
                    for (0..s + 1) |j| {
                        usum = usum + Tm[s][j] * beta[j] * v[(r0 + j) * nv * dv + hv * dv + ccd];
                        wsum = wsum + Tm[s][j] * beta[j] * expc(T, G[j]) * kn[(r0 + j) * nk * dk + hk * dk + ccd];
                    }
                    U[s][ccd] = usum;
                    Wm[s][ccd] = wsum;
                }
            }
            // M[t][s] = e^{G_t - G_s} * (q_t . k_s) for s <= t < L, else 0.
            var M: [C][C]T = undefined;
            for (0..C) |t| {
                for (0..C) |s| {
                    if (s <= t and t < L) {
                        var dot: T = 0;
                        for (0..dk) |cc| {
                            const qt = qn[(r0 + t) * nk * dk + hk * dk + cc ..][0];
                            const ks = kn[(r0 + s) * nk * dk + hk * dk + cc ..][0];
                            dot = dot + qt * ks;
                        }
                        M[t][s] = expc(T, G[t] - G[s]) * dot;
                    } else M[t][s] = 0;
                }
            }
            // u_chunk = U - W @ S^T (mma dots use mulT; padded rows keep exact zeros).
            var Uc: [C][dv]T = undefined;
            for (0..C) |s| {
                for (0..dv) |rr| {
                    var dot: T = 0;
                    for (0..dk) |cc| dot = dot + mulT(T, tf32round, Wm[s][cc], St[rr][cc]);
                    Uc[s][rr] = U[s][rr] - dot;
                }
            }
            // O = e^G Q @ S^T + M @ u_chunk, bf() rounded into ys (guarded rows).
            for (0..L) |t| {
                const row = r0 + t;
                for (0..dv) |rr| {
                    var o: T = 0;
                    for (0..dk) |cc| {
                        const qt = qn[(r0 + t) * nk * dk + hk * dk + cc ..][0];
                        o = o + mulT(T, tf32round, expc(T, G[t]) * qt, St[rr][cc]);
                    }
                    for (0..t + 1) |s| {
                        o = o + mulT(T, tf32round, M[t][s], Uc[s][rr]);
                    }
                    ys[row * nv * dv + hv * dv + rr] = bfOut(T, o);
                }
            }
            // S_next = e^{G_{L-1}} S + u^T @ (e^{G_{L-1}-G} K): element (rr, cc) dot over s < L.
            const Gend: T = if (L == 0) 0 else G[L - 1];
            for (0..dv) |rr| {
                for (0..dk) |cc| {
                    var sum: T = expc(T, Gend) * St[rr][cc];
                    for (0..L) |s| {
                        const fac = expc(T, Gend - G[s]); // <= 1: direct difference, no division
                        const kk = kn[(r0 + s) * nk * dk + hk * dk + cc ..][0];
                        sum = sum + mulT(T, tf32round, Uc[s][rr], fac * kk);
                    }
                    St[rr][cc] = sum;
                }
            }
        }
        for (0..dv * dk) |i| state_out[hv * dv * dk + i] = St[i / dk][i % dk];
    }
}

/// One chunk A entry: beta_s * exp(G_s - G_j) * dot(k_s, k_j).
pub fn wyAEntry(T: type, beta_s: T, G_s_minus_G_j: T, dot: T) T {
    return beta_s * expc(T, G_s_minus_G_j) * dot;
}

/// Reference of `fn_gdn_wy_prep`: writes W, U, M, G, and G_end in exact kernel scratch layout.
pub fn prepRef(
    comptime T: type,
    qn: []const T,
    kn: []const T,
    v: []const T,
    gb: []const T,
    rows: usize,
    w_out: []T,
    u_out: []T,
    m_out: []T,
    g_out: []T,
    gend_out: []T,
) void {
    const C = chunk;
    const nc = nChunks(rows);
    for (0..nc) |ci| {
        const r0 = ci * C;
        const L = @min(C, rows - r0);
        for (0..nv) |hv| {
            const hk = hv / (nv / nk);
            const chv = ci * nv + hv;
            var beta: [C]T = @splat(0);
            var G: [C]T = @splat(0);
            var acc: T = 0;
            for (0..C) |t| {
                if (t < L) {
                    beta[t] = gb[((r0 + t) * nv + hv) * 2 + 1];
                    acc += logg(T, gb[((r0 + t) * nv + hv) * 2]);
                }
                G[t] = acc;
            }
            gend_out[chv] = acc;
            for (0..C) |t| g_out[chv * C + t] = G[t];
            var Tm: [C][C]T = undefined;
            for (0..C) |s| {
                for (0..C) |j| {
                    if (s == j) {
                        Tm[s][j] = 1;
                    } else if (j < s and s < L) {
                        var dot: T = 0;
                        for (0..dk) |cc| dot += kn[((r0 + s) * nk + hk) * dk + cc] * kn[((r0 + j) * nk + hk) * dk + cc];
                        Tm[s][j] = beta[s] * expc(T, G[s] - G[j]) * dot;
                    } else {
                        Tm[s][j] = 0;
                    }
                }
            }
            for (1..C) |s| {
                var row_acc: [C]T = @splat(0);
                for (0..s) |j| {
                    var sum: T = 0;
                    for (j..s) |m| sum += Tm[s][m] * Tm[m][j];
                    row_acc[j] = -sum;
                }
                for (0..s) |j| Tm[s][j] = row_acc[j];
            }
            const m_sl = m_out[chv * C * C ..][0 .. C * C];
            for (0..C) |t| {
                for (0..C) |s| {
                    var mm: T = 0;
                    if (s <= t and t < L) {
                        var dot: T = 0;
                        for (0..dk) |cc| dot += qn[((r0 + t) * nk + hk) * dk + cc] * kn[((r0 + s) * nk + hk) * dk + cc];
                        mm = expc(T, G[t] - G[s]) * dot;
                    }
                    m_sl[t * C + s] = mm;
                }
            }
            const w_sl = w_out[chv * C * dk ..][0 .. C * dk];
            const u_sl = u_out[chv * C * dv ..][0 .. C * dv];
            for (0..C) |s| {
                for (0..dk) |cc| {
                    var wsum: T = 0;
                    var usum: T = 0;
                    if (s < L) {
                        for (0..s + 1) |j| {
                            const tj = Tm[s][j];
                            wsum += tj * expc(T, G[j]) * beta[j] * kn[((r0 + j) * nk + hk) * dk + cc];
                            usum += tj * beta[j] * v[((r0 + j) * nv + hv) * dv + cc];
                        }
                    }
                    w_sl[s * dk + cc] = wsum;
                    u_sl[s * dv + cc] = usum;
                }
            }
        }
    }
}

/// Reference of `fn_gdn_wy_recur`: consumes prepped W, U, M, G, and G_end into ys and state_out.
pub fn recurRef(
    comptime T: type,
    comptime tf32round: bool,
    qn: []const T,
    kn: []const T,
    w_in: []const T,
    u_in: []const T,
    m_in: []const T,
    g_in: []const T,
    gend_in: []const T,
    state_in: []const T,
    rows: usize,
    state_out: []T,
    ys: []T,
) void {
    const C = chunk;
    const nc = nChunks(rows);
    for (0..nv) |hv| {
        const hk = hv / (nv / nk);
        var St: [dv][dk]T = undefined;
        for (0..dv * dk) |i| St[i / dk][i % dk] = state_in[hv * dv * dk + i];
        for (0..nc) |ci| {
            const r0 = ci * C;
            const L = @min(C, rows - r0);
            const chv = ci * nv + hv;
            const Wm = w_in[chv * C * dk ..][0 .. C * dk];
            const U = u_in[chv * C * dv ..][0 .. C * dv];
            const M = m_in[chv * C * C ..][0 .. C * C];
            const G = g_in[chv * C ..][0..C];
            const Gend = gend_in[chv];
            var Uc: [C][dv]T = undefined;
            for (0..C) |s| {
                for (0..dv) |rr| {
                    var dot: T = 0;
                    for (0..dk) |cc| dot += mulT(T, tf32round, Wm[s * dk + cc], St[rr][cc]);
                    Uc[s][rr] = U[s * dv + rr] - dot;
                }
            }
            for (0..L) |t| {
                const row = r0 + t;
                const scale_q = expc(T, G[t]);
                for (0..dv) |rr| {
                    var o: T = 0;
                    for (0..dk) |cc| o += mulT(T, tf32round, scale_q * qn[(row * nk + hk) * dk + cc], St[rr][cc]);
                    for (0..C) |s| o += mulT(T, tf32round, M[t * C + s], Uc[s][rr]);
                    ys[(row * nv + hv) * dv + rr] = bfOut(T, o);
                }
            }
            const g_end_exp = expc(T, Gend);
            for (0..dv) |rr| {
                for (0..dk) |cc| {
                    var sum: T = g_end_exp * St[rr][cc];
                    for (0..L) |s| {
                        const fac = expc(T, Gend - G[s]);
                        sum += mulT(T, tf32round, Uc[s][rr], fac * kn[((r0 + s) * nk + hk) * dk + cc]);
                    }
                    St[rr][cc] = sum;
                }
            }
        }
        for (0..dv * dk) |i| state_out[hv * dv * dk + i] = St[i / dk][i % dk];
    }
}
