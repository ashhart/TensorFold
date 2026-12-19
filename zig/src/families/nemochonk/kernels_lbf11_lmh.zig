//! LBF11 LMHead, shortlist, and GPU tree-beam dispatch helpers.
const mtl = @import("metal");
const lbf = @import("kernels_lbf11.zig");
const Pipelines = lbf.Pipelines;
const Ref = lbf.Ref;
const Lbf11Weight = lbf.Lbf11Weight;
const Lbf11Args = lbf.Lbf11Args;
const Lbf11SampleArgs = lbf.Lbf11SampleArgs;
const TreeBeamArgs = lbf.TreeBeamArgs;
const XMode = lbf.XMode;

pub fn lmheadSampleEx(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    x_aux: ?Ref,
    x_mode: XMode,
    lw: Lbf11Weight,
    parts: Ref,
    out: Ref,
    join_n: mtl.Pipeline,
    rows: u32,
    K: u32,
    V: u32,
    xp_wv: ?Ref,
    sa: Lbf11SampleArgs,
) void {
    const a = Lbf11Args{
        .K = K,
        .N = V,
        .rows = rows,
        .x_stride = K,
        .y_stride = V,
        .e_base = lw.e_base,
        .base_pair = lw.base_pair,
    };
    const nparts: u32 = if (V >= 131072) 4096 else 1024;
    const is_greedy = (sa.inv_t <= 0.0);

    // Greedy r=1..2: Xf32 with 8192 TGs (1.15 ms GPU = 983 GB/s phys / 1,400 GB/s eff BF16!)
    if (is_greedy and rows <= 2) {
        const np: u32 = nparts;
        if (x_mode == .xf32 and x_aux != null) {
            e.setPipeline(p.lmh_g_xf[rows - 1]);
            Pipelines.bind5(e, x_aux.?, lw.data, lw.esc, lw.row_esc, parts);
        } else {
            e.setPipeline(p.lmh_g_bf[rows - 1]);
            Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
        }
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(np, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(join_n);
        e.setBuffer(parts.buf, parts.off, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(np, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    // Greedy r=3..5: bfloat X (fits 32KB L1 -> 1.20 ms GPU at r=4!)
    if (is_greedy and rows <= 5) {
        e.setPipeline(p.lmh_g_bf[rows - 1]);
        Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
        e.setValue(a, 5);
        e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(join_n);
        e.setBuffer(parts.buf, parts.off, 0);
        e.setBuffer(out.buf, out.off, 1);
        e.setValue(nparts, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
        return;
    }
    // Greedy r=6..12: 2-row/SG wave-packed WV (1.33 ms GPU at r=8, 1.56 ms GPU at r=12!)
    if (is_greedy and rows >= 6 and rows <= 8) {
        const wi: usize = if (rows <= 8) 0 else 1;
        if (x_mode == .wv and x_aux != null) {
            e.setPipeline(p.lmh_g_wv[wi]);
            Pipelines.bind5(e, x_aux.?, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (xp_wv) |xp| {
            p.xpackWave(e, x, xp, a);
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(p.lmh_g_wv[wi]);
            Pipelines.bind5(e, xp, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    // Greedy r=13..16: Double-Buffered 16x32x64 NAX (8192 TGs, 8KB aliased TGSM -> 1.53 ms GPU at r=16!)
    if (is_greedy and rows >= 9 and rows <= 16) {
        if (p.lmh_nax16_db32) |pl| {
            const ntg: u32 = (V + 31) / 32;
            e.setPipeline(pl);
            Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(ntg, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    // Non-greedy (sampling) paths:
    if (rows >= 9 and rows <= 12) {
        if (x_mode == .wv and x_aux != null) {
            e.setPipeline(p.lmhead_wv[0]);
            Pipelines.bind5(e, x_aux.?, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.setValue(sa, 6);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
        if (xp_wv) |xp| {
            p.xpackWave(e, x, xp, a);
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(p.lmhead_wv[0]);
            Pipelines.bind5(e, xp, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.setValue(sa, 6);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    if (rows >= 13 and rows <= 16) {
        if (p.lmh_nax16) |pl| {
            e.setPipeline(pl);
            Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
            e.setValue(a, 5);
            e.setValue(sa, 6);
            e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(join_n);
            e.setBuffer(parts.buf, parts.off, 0);
            e.setBuffer(out.buf, out.off, 1);
            e.setValue(nparts, 2);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            return;
        }
    }
    e.setPipeline(p.lmhead[Pipelines.rbIndex(rows)]);
    Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, parts);
    e.setValue(a, 5);
    e.setValue(sa, 6);
    e.dispatchGroups(mtl.Size.of(nparts, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(join_n);
    e.setBuffer(parts.buf, parts.off, 0);
    e.setBuffer(out.buf, out.off, 1);
    e.setValue(nparts, 2);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn lmheadArgmax(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    join_n: mtl.Pipeline,
    x: Ref,
    lw: Lbf11Weight,
    parts: Ref,
    out: Ref,
    rows: u32,
    K: u32,
    V: u32,
    xp_wv: ?Ref,
    sa: Lbf11SampleArgs,
) void {
    p.lmheadSampleEx(e, x, null, .bf16, lw, parts, out, join_n, rows, K, V, xp_wv, sa);
}

pub fn shortlistTop6(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    x: Ref,
    lw: Lbf11Weight,
    p_vals: Ref,
    p_ids: Ref,
    p_lse: Ref,
    out_ids: Ref,
    out_probs: Ref,
    rows: u32,
    K: u32,
    V_short: u32,
) void {
    const a = Lbf11Args{
        .K = K,
        .N = V_short,
        .rows = rows,
        .x_stride = K,
        .y_stride = V_short,
        .e_base = lw.e_base,
        .base_pair = lw.base_pair,
    };
    const ntg: u32 = if (rows == 1 or rows == 3 or rows == 6) 1024 else 512;
    const rb: usize = if (rows <= 1) 0 else @min(rows, 6) - 1;
    e.setPipeline(p.shortlist_top6[rb]);
    Pipelines.bind5(e, x, lw.data, lw.esc, lw.row_esc, p_vals);
    e.setBuffer(p_ids.buf, p_ids.off, 5);
    e.setBuffer(p_lse.buf, p_lse.off, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(ntg, 1, 1), mtl.Size.of(128, 1, 1));
    if (e.dispatchType() == .concurrent) e.barrier();
    e.setPipeline(p.shortlist_top6_reduce);
    Pipelines.bind5(e, p_vals, p_ids, p_lse, out_ids, out_probs);
    e.setValue(ntg, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn treeBeamInit(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
    e.setPipeline(p.tree_beam_init);
    Pipelines.bind5(e, s_ids, s_probs, lut, st, d_ids);
    e.setBuffer(h_idx.buf, h_idx.off, 5);
    e.setBuffer(anc.buf, anc.off, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn treeBeamStep(p: *const Pipelines, e: mtl.ComputeEncoder, s_ids: Ref, s_probs: Ref, lut: Ref, st: Ref, d_ids: Ref, h_idx: Ref, anc: Ref, a: TreeBeamArgs) void {
    e.setPipeline(p.tree_beam_step);
    Pipelines.bind5(e, s_ids, s_probs, lut, st, d_ids);
    e.setBuffer(h_idx.buf, h_idx.off, 5);
    e.setBuffer(anc.buf, anc.off, 6);
    e.setValue(a, 7);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn treeFinalize(p: *const Pipelines, e: mtl.ComputeEncoder, st: Ref, a: TreeBeamArgs) void {
    e.setPipeline(p.tree_finalize);
    e.setBuffer(st.buf, st.off, 0);
    e.setValue(a, 1);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}
