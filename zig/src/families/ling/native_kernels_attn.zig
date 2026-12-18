//! KDA, MLA, and GPU sampling dispatch helpers for Ling native kernels.
const std = @import("std");
const mtl = @import("metal");
const nk = @import("native_kernels.zig");

const Kernels = nk.Kernels;
const Ref = nk.Ref;
const KdaArgs = nk.KdaArgs;
const KdaState = nk.KdaState;
const KdaWeights = nk.KdaWeights;
const KdaChunkArgs = nk.KdaChunkArgs;
const MlaArgs = nk.MlaArgs;
const mla_splits = nk.mla_splits;
const mla_splits_v2 = nk.mla_splits_v2;
const bind = nk.bind;

pub fn kdaRound(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, nseg: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
    e.setPipeline(k.kda);
    bind(e, .{ proj, f, braw, g2, y, segs });
    e.setValue(s, 6);
    e.setValue(w, 7);
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(a.heads, nseg, 1), mtl.Size.of(256, 1, 1));
}

pub fn kdaDecodeVsplit(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, nseg: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
    const vec_b = std.mem.alignForward(usize, @as(usize, rows_n) * a.heads * 128 * 4, 16);
    const lx_b = std.mem.alignForward(usize, @as(usize, rows_n) * 3 * a.heads * 128 * 2, 16);
    const to = Ref{ .buf = tmp_buf, .off = 0 };
    const la_tmp = Ref{ .buf = tmp_buf, .off = vec_b };
    const lk_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 2 };
    const lx_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 3 };
    const c_tmp = Ref{ .buf = tmp_buf, .off = vec_b * 3 + lx_b };

    e.setPipeline(k.kda_vsplit2_scan);
    bind(e, .{ proj, f, braw, to, la_tmp, lk_tmp, lx_tmp, c_tmp, segs });
    e.setValue(s, 9);
    e.setValue(w, 10);
    e.setValue(a, 11);
    e.dispatchGroups(mtl.Size.of(a.heads, 8, nseg), mtl.Size.of(128, 1, 1));
    e.barrier();

    e.setPipeline(k.kda_dec_onorm);
    bind(e, .{ to, g2, y, la_tmp, lk_tmp, lx_tmp, c_tmp, segs });
    e.setValue(s, 8);
    e.setValue(w, 9);
    e.setValue(a, 10);
    e.setValue([2]u32{ rows_n, nseg }, 11);
    e.dispatchGroups(mtl.Size.of(a.heads, @max(rows_n, nseg), 1), mtl.Size.of(32, 1, 1));
}

pub fn kdaPrefill(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
    const vec_b = std.mem.alignForward(usize, @as(usize, rows_n) * a.heads * 128 * 4, 16);
    const tq = Ref{ .buf = tmp_buf, .off = 0 };
    const tk = Ref{ .buf = tmp_buf, .off = vec_b };
    const tv = Ref{ .buf = tmp_buf, .off = vec_b * 2 };
    const ta = Ref{ .buf = tmp_buf, .off = vec_b * 3 };
    const to = Ref{ .buf = tmp_buf, .off = vec_b * 4 };
    const tb = Ref{ .buf = tmp_buf, .off = vec_b * 5 };

    e.setPipeline(k.kda_prefill_prep);
    bind(e, .{ proj, f, braw, segs, tq, tk, tv, ta, tb });
    e.setValue(s, 9);
    e.setValue(w, 10);
    e.setValue(a, 11);
    e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
    e.barrier();

    e.setPipeline(k.kda_prefill_scan);
    bind(e, .{ tq, tk, tv, ta, tb, to, segs });
    e.setValue(s, 7);
    e.setValue(a, 8);
    e.dispatchGroups(mtl.Size.of(4, a.heads, 1), mtl.Size.of(256, 1, 1));
    e.barrier();

    e.setPipeline(k.kda_prefill_onorm);
    bind(e, .{ to, g2, proj, y, segs });
    e.setValue(s, 5);
    e.setValue(w, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
}

pub fn mlaCache(k: *const Kernels, e: mtl.ComputeEncoder, kv: Ref, w: Ref, rows_ref: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_cache);
    bind(e, .{ kv, w, rows_ref });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlaRopeCache(k: *const Kernels, e: mtl.ComputeEncoder, rows_ref: Ref, angles: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_rope_cache);
    e.setBuffer(rows_ref.buf, rows_ref.off, 0);
    e.setValue(a, 1);
    e.setBuffer(angles.buf, angles.off, 2);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn mlaQlat(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_qlat);
    bind(e, .{ q, kvb, qlat });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(2, a.heads, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlaRopeQ(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, angles: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_rope_q);
    e.setBuffer(q.buf, q.off, 0);
    e.setValue(a, 1);
    e.setBuffer(angles.buf, angles.off, 2);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(32, 1, 1));
}

pub fn mlaAttend(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, partial: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_attend);
    bind(e, .{ q, qlat, rows_ref, partial });
    e.setValue(a, 4);
    const fit: u32 = @intCast(@min(32, k.mla_attend.maxThreads() / 32));
    const groups = (a.heads + fit - 1) / fit;
    const per = (a.heads + groups - 1) / groups;
    e.dispatchGroups(mtl.Size.of(groups, mla_splits, a.rows), mtl.Size.of(32 * per, 1, 1));
}

pub fn mlaAttendNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_nax.?);
    bind(e, .{ q, qlat, rows_ref, olat });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
}

pub fn kdaChunkLayout(rows_n: u32, heads: u32) struct { args_base: KdaChunkArgs, total_bytes: usize } {
    const nc: u32 = (rows_n + 15) / 16;
    const r_pad: usize = @as(usize, nc) * 16;
    const f32_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 128 * 4, 16);
    const beta_b = std.mem.alignForward(usize, @as(usize, heads) * r_pad * 4, 16);
    const m_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 16 * 16 * 4, 16);
    const emid_b = std.mem.alignForward(usize, @as(usize, heads) * nc * 128 * 4, 16);
    // Buffers live across recur: Qhi, Klo, W, U, M, Emid (all FP32 for exact parity with k3_kda_prefill)
    const off_qhi: usize = 0;
    const off_klo: usize = off_qhi + f32_b;
    const off_w: usize = off_klo + f32_b;
    const off_u: usize = off_w + f32_b;
    const off_m: usize = off_u + f32_b;
    const off_emid: usize = off_m + m_b;
    // Buffers dead after WY: Khi, Vb, Beta -> O_all (f32: 1 * f32_b) safely aliases [off_khi, off_khi + f32_b)!
    const off_khi: usize = off_emid + emid_b;
    const off_vb: usize = off_khi + f32_b;
    const off_beta: usize = off_vb + f32_b;
    const off_o: usize = off_khi;
    const total = off_beta + beta_b;
    return .{
        .args_base = .{
            .heads = heads,
            .head0 = 0,
            .rows = rows_n,
            .nc = nc,
            .proj_stride = 0,
            .gate_stride = 0,
            .out_stride = 0,
            .lower_bound = 0,
            .eps = 0,
            .off_qhi = off_qhi,
            .off_khi = off_khi,
            .off_klo = off_klo,
            .off_vb = off_vb,
            .off_beta = off_beta,
            .off_w = off_w,
            .off_u = off_u,
            .off_m = off_m,
            .off_emid = off_emid,
            .off_o = off_o,
        },
        .total_bytes = total,
    };
}

pub fn kdaPrefillChunkNax(k: *const Kernels, e: mtl.ComputeEncoder, proj: Ref, f: Ref, braw: Ref, g2: Ref, y: Ref, segs: Ref, tmp_buf: mtl.Buffer, rows_n: u32, s: KdaState, w: KdaWeights, a: KdaArgs) void {
    const lay = kdaChunkLayout(rows_n, a.heads);
    var ca = lay.args_base;
    ca.head0 = a.head0;
    ca.proj_stride = a.proj_stride;
    ca.gate_stride = a.gate_stride;
    ca.out_stride = a.out_stride;
    ca.lower_bound = a.lower_bound;
    ca.eps = a.eps;
    const scr = Ref{ .buf = tmp_buf, .off = 0 };

    e.setPipeline(k.kda_chunk_prep.?);
    bind(e, .{ proj, f, braw, segs, scr });
    e.setValue(s, 5);
    e.setValue(w, 6);
    e.setValue(ca, 7);
    e.dispatchGroups(mtl.Size.of(a.heads, ca.nc, 1), mtl.Size.of(128, 1, 1));
    e.barrier();

    e.setPipeline(k.kda_chunk_wy.?);
    bind(e, .{scr});
    e.setValue(ca, 1);
    e.dispatchGroups(mtl.Size.of(a.heads, (ca.nc + 3) / 4, 1), mtl.Size.of(128, 1, 1));
    e.barrier();

    e.setPipeline(k.kda_chunk_recur.?);
    bind(e, .{ scr, segs });
    e.setValue(s, 2);
    e.setValue(ca, 3);
    e.dispatchGroups(mtl.Size.of(8, a.heads, 1), mtl.Size.of(64, 1, 1));
    e.barrier();

    const to = Ref{ .buf = tmp_buf, .off = @intCast(ca.off_o) };
    e.setPipeline(k.kda_prefill_onorm);
    bind(e, .{ to, g2, proj, y, segs });
    e.setValue(s, 5);
    e.setValue(w, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(a.heads, rows_n, 1), mtl.Size.of(32, 1, 1));
}

pub fn mlaAttendNaxV2(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, qpack: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_qpack_nax.?);
    bind(e, .{ q, qlat, qpack });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    e.setPipeline(k.mla_nax_v2.?);
    bind(e, .{ qpack, rows_ref, olat });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlaDecodeNaxV2(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, qpack: Ref, rows_ref: Ref, partial: Ref, olat: Ref, a: MlaArgs, n_splits: u32) void {
    e.setPipeline(k.mla_qpack_dec.?);
    bind(e, .{ q, qlat, qpack });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(128, 1, 1));
    e.barrier();
    e.setPipeline(k.mla_decode_nax_v2.?);
    bind(e, .{ qpack, rows_ref, partial });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows * ((a.heads + 31) / 32), n_splits, 1), mtl.Size.of(256, 1, 1));
    e.barrier();
    e.setPipeline(k.mla_merge_v2.?);
    bind(e, .{ partial, olat });
    e.setValue(a, 2);
    e.setValue(n_splits, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn sampleFull(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, seeds: Ref, positions: Ref, cfg: Ref, kcap: Ref, out: Ref, rows_n: u32, V: u32) void {
    e.setPipeline(k.sample_full.?);
    bind(e, .{ logits, seeds, positions, cfg, kcap, out, out });
    e.setValue(V, 7);
    e.dispatchGroups(mtl.Size.of(rows_n, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn mlaQlatNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, kvb: Ref, qlat: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_qlat_nax.?);
    bind(e, .{ q, kvb, qlat });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 4), mtl.Size.of(128, 1, 1));
}

pub fn mlaUvNax(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_uv_nax.?);
    bind(e, .{ olat, kvb, gate, y });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 31) / 32, 1), mtl.Size.of(128, 1, 1));
}

pub fn mlaUvNaxKs4(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_uv_nax_ks4.?);
    bind(e, .{ olat, kvb, gate, y });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(a.heads, (a.rows + 15) / 16, 4), mtl.Size.of(128, 1, 1));
}

pub fn mlaDecodeNax(k: *const Kernels, e: mtl.ComputeEncoder, q: Ref, qlat: Ref, rows_ref: Ref, partial: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_decode_nax.?);
    bind(e, .{ q, qlat, rows_ref, partial });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of((a.heads + 15) / 16, mla_splits, a.rows), mtl.Size.of(128, 1, 1));
}

pub fn mlaMerge(k: *const Kernels, e: mtl.ComputeEncoder, partial: Ref, rows_ref: Ref, olat: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_merge);
    bind(e, .{ partial, rows_ref, olat });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.heads, a.rows, 1), mtl.Size.of(256, 1, 1));
}

pub fn mlaGateExpand(k: *const Kernels, e: mtl.ComputeEncoder, gate: Ref, expanded: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_gate_expand);
    e.setBuffer(gate.buf, gate.off, 0);
    e.setBuffer(expanded.buf, expanded.off, 1);
    e.setValue(a, 2);
    e.dispatchThreads(mtl.Size.of(a.heads * 128, a.rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn mlaUv(k: *const Kernels, e: mtl.ComputeEncoder, olat: Ref, kvb: Ref, gate: Ref, y: Ref, a: MlaArgs) void {
    e.setPipeline(k.mla_uv);
    bind(e, .{ olat, kvb, gate, y });
    e.setValue(a, 4);
    e.dispatchGroups(mtl.Size.of(128 / 4, a.heads, 1), mtl.Size.of(128, 1, 1));
}
