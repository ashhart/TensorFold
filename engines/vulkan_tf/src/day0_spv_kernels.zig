//! Pure-Zig SPIR-V 1.5 emitters for dense Day-0 kernels: GEMV, GEMM, AddNorm, Embed, ActMul, LogitPost, Argmax.
const std = @import("std");
const admit = @import("day0_admit.zig");
const dsb = @import("day0_spv_builder.zig");
const Builder = dsb.Builder;
const FloatDType = dsb.FloatDType;
const Day0Genome = dsb.Day0Genome;

/// Emits parameterized BF16/FP16 GEMV (Wave32/64, multi-row/sg, K-unroll, vec4 loads, LDS X-cache).
pub fn buildGemv(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);
    const rows_per_sg: u32 = @max(@as(u32, 1), @min(@as(u32, 4), g.rowsPerSubgroup()));
    const k_unroll: u32 = @max(@as(u32, 1), @min(@as(u32, 4), g.k_unroll));

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const bias_addr = b.loadSlot(2);
    const y_addr = b.loadSlot(3);
    const n_dim = b.loadSlotU32Lo(4);
    const k_dim = b.loadSlotU32Hi(4);
    const has_bias = b.loadSlotU32Lo(5);

    const lid = b.localIdX();
    const sg_id = b.udiv32(lid, b.constU32(sg_sz));
    const lane = b.umod32(lid, b.constU32(sg_sz));
    const wg_id = b.workgroupIdX();

    const lds_x: u32 = if (g.lds_tile > 0) b.declareWorkgroupArray(tf32, g.lds_tile) else 0;
    if (g.lds_tile > 0) {
        const k_sh = b.uMin(tu32, k_dim, b.constU32(g.lds_tile));
        const iv = b.declVarInit(tu32, lid);
        const lp_sh = b.loopBegin();
        const i_cur = b.loadVar(iv, tu32);
        b.loopCond(lp_sh, b.uLt(i_cur, k_sh));
        b.storeWorkgroup(lds_x, i_cur, dsb.loadFloatElem(&b, dtype, x_addr, i_cur));
        b.loopContinue(lp_sh);
        b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(wg_x)));
        b.loopEnd(lp_sh);
        b.workgroupBarrier();
    }

    const base_row = b.umul(b.uadd(b.umul(wg_id, b.constU32(sgs_per_wg)), sg_id), b.constU32(rows_per_sg));
    const oob = b.ifBegin(b.uGe(base_row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const last_row = b.usub(n_dim, b.constU32(1));
    var w_rows: [4]u32 = @splat(0);
    var accs: [4]u32 = @splat(0);
    for (0..rows_per_sg) |ri| {
        const r_clamped = b.uMin(tu32, b.uadd(base_row, b.constU32(@intCast(ri))), last_row);
        w_rows[ri] = b.addr2D(w_addr, r_clamped, k_dim, b.constU32(0), dtype.byteShift());
        accs[ri] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const jv = b.declVar(tu32);
    const k_vec = if (g.vec4_loads) b.and32(k_dim, b.constU32(~@as(u32, 3))) else b.constU32(0);
    if (g.vec4_loads) {
        const stride4 = sg_sz * 4;
        b.storeVar(jv, b.shl32(lane, b.constU32(2)));
        if (k_unroll > 1) {
            const lp_u = b.loopBegin();
            const ju = b.loadVar(jv, tu32);
            const limit_u = b.uadd(ju, b.constU32(stride4 * (k_unroll - 1)));
            b.loopCond(lp_u, b.uLt(limit_u, k_vec));
            for (0..k_unroll) |u| {
                const j_off = if (u == 0) ju else b.uadd(ju, b.constU32(@as(u32, @intCast(u)) * stride4));
                emitGemvStep4(&b, dtype, x_addr, lds_x, g.lds_tile, w_rows[0..rows_per_sg], accs[0..rows_per_sg], j_off);
            }
            b.loopContinue(lp_u);
            b.storeVar(jv, b.uadd(b.loadVar(jv, tu32), b.constU32(stride4 * k_unroll)));
            b.loopEnd(lp_u);
        }
        const lp_v4 = b.loopBegin();
        const j4 = b.loadVar(jv, tu32);
        b.loopCond(lp_v4, b.uLt(j4, k_vec));
        emitGemvStep4(&b, dtype, x_addr, lds_x, g.lds_tile, w_rows[0..rows_per_sg], accs[0..rows_per_sg], j4);
        b.loopContinue(lp_v4);
        b.storeVar(jv, b.uadd(b.loadVar(jv, tu32), b.constU32(stride4)));
        b.loopEnd(lp_v4);
    }

    b.storeVar(jv, b.uadd(k_vec, lane));
    const lp_tail = b.loopBegin();
    const jt = b.loadVar(jv, tu32);
    b.loopCond(lp_tail, b.uLt(jt, k_dim));
    const xv = loadXElem(&b, dtype, x_addr, lds_x, g.lds_tile, jt);
    for (0..rows_per_sg) |ri| {
        const wv = dsb.loadFloatElem(&b, dtype, w_rows[ri], jt);
        b.storeVar(accs[ri], b.fma(xv, wv, b.loadVar(accs[ri], tf32)));
    }
    b.loopContinue(lp_tail);
    b.storeVar(jv, b.uadd(b.loadVar(jv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_tail);

    for (0..rows_per_sg) |ri| {
        const sum = dsb.emitSubgroupSum(&b, b.loadVar(accs[ri], tf32), @intCast(sg_sz));
        const r = b.uadd(base_row, b.constU32(@intCast(ri)));
        const do_store = b.logicalAnd(b.iEqual(lane, b.constU32(0)), b.uLt(r, n_dim));
        const if_st = b.ifBegin(do_store);
        const out_v = b.declVarInit(tf32, sum);
        const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
        b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, r)));
        b.ifEnd(if_b);
        dsb.storeFloatElem(&b, dtype, y_addr, r, b.loadVar(out_v, tf32));
        b.ifEnd(if_st);
    }

    return try b.finish();
}

fn loadXElem(b: *Builder, dtype: FloatDType, x_addr: u32, lds_x: u32, lds_tile: u16, idx: u32) u32 {
    if (lds_tile == 0) return dsb.loadFloatElem(b, dtype, x_addr, idx);
    const tf32 = b.typeF32();
    const out_v = b.declVarInit(tf32, b.constF32(0.0));
    var if_sh = b.ifBegin(b.uLt(idx, b.constU32(lds_tile)));
    b.storeVar(out_v, b.loadWorkgroup(lds_x, idx));
    b.elseBegin(&if_sh);
    b.storeVar(out_v, dsb.loadFloatElem(b, dtype, x_addr, idx));
    b.ifEnd(if_sh);
    return b.loadVar(out_v, tf32);
}

fn emitGemvStep4(
    b: *Builder,
    dtype: FloatDType,
    x_addr: u32,
    lds_x: u32,
    lds_tile: u16,
    w_rows: []const u32,
    accs: []const u32,
    j: u32,
) void {
    const tf32 = b.typeF32();
    var xv: [4]u32 = undefined;
    if (lds_tile == 0) {
        xv = dsb.loadFloat4(b, dtype, x_addr, j);
    } else {
        inline for (0..4) |ci| {
            const idx = if (ci == 0) j else b.uadd(j, b.constU32(ci));
            xv[ci] = loadXElem(b, dtype, x_addr, lds_x, lds_tile, idx);
        }
    }
    for (w_rows, accs) |wr, acc_v| {
        const wv = dsb.loadFloat4(b, dtype, wr, j);
        var a_cur = b.loadVar(acc_v, tf32);
        inline for (0..4) |ci| {
            a_cur = b.fma(xv[ci], wv[ci], a_cur);
        }
        b.storeVar(acc_v, a_cur);
    }
}

/// Emits tiled BF16/FP16 prefill GEMM with strict M/N tail bounds clamping and optional LDS K-tiling.
pub fn buildGemm(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const tile_m: u32 = @max(@as(u32, 4), @min(@as(u32, 32), g.tile_m));
    const tile_n: u32 = @max(@as(u32, 16), @min(@as(u32, 64), g.tile_n));
    const wg_x: u32 = @max(@as(u32, 64), @min(@as(u32, 256), g.local_size_x));
    const k_unroll: u32 = @max(@as(u32, 1), @min(@as(u32, 4), g.k_unroll));

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const bias_addr = b.loadSlot(2);
    const y_addr = b.loadSlot(3);
    const m_dim = b.loadSlotU32Lo(4);
    const n_dim = b.loadSlotU32Hi(4);
    const k_dim = b.loadSlotU32Lo(5);
    const has_bias = b.loadSlotU32Hi(5);

    const lid = b.localIdX();
    const base_n = b.umul(b.workgroupIdX(), b.constU32(tile_n));
    const base_m = b.umul(b.workgroupIdY(), b.constU32(tile_m));
    const total_cells = tile_m * tile_n;

    const cell_v = b.declVarInit(tu32, lid);
    const lp_cell = b.loopBegin();
    const cell = b.loadVar(cell_v, tu32);
    b.loopCond(lp_cell, b.uLt(cell, b.constU32(total_cells)));

    const lm = b.udiv32(cell, b.constU32(tile_n));
    const ln = b.umod32(cell, b.constU32(tile_n));
    const row_m = b.uadd(base_m, lm);
    const col_n = b.uadd(base_n, ln);

    const in_bounds = b.logicalAnd(b.uLt(row_m, m_dim), b.uLt(col_n, n_dim));
    const if_in = b.ifBegin(in_bounds);
    const x_row = b.addr2D(x_addr, row_m, k_dim, b.constU32(0), dtype.byteShift());
    const w_row = b.addr2D(w_addr, col_n, k_dim, b.constU32(0), dtype.byteShift());
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const kv = b.declVarInit(tu32, b.constU32(0));

    if (g.vec4_loads) {
        const k4 = b.and32(k_dim, b.constU32(~@as(u32, 3)));
        const step = 4 * k_unroll;
        const lp_k4 = b.loopBegin();
        const kc = b.loadVar(kv, tu32);
        b.loopCond(lp_k4, b.uLe(b.uadd(kc, b.constU32(step)), k4));
        var a_reg = b.loadVar(acc_v, tf32);
        for (0..k_unroll) |u| {
            const ko = if (u == 0) kc else b.uadd(kc, b.constU32(@as(u32, @intCast(u)) * 4));
            const xv = dsb.loadFloat4(&b, dtype, x_row, ko);
            const wv = dsb.loadFloat4(&b, dtype, w_row, ko);
            inline for (0..4) |ci| a_reg = b.fma(xv[ci], wv[ci], a_reg);
        }
        b.storeVar(acc_v, a_reg);
        b.loopContinue(lp_k4);
        b.storeVar(kv, b.uadd(b.loadVar(kv, tu32), b.constU32(step)));
        b.loopEnd(lp_k4);
    }

    const lp_kt = b.loopBegin();
    const kt = b.loadVar(kv, tu32);
    b.loopCond(lp_kt, b.uLt(kt, k_dim));
    const xv = dsb.loadFloatElem(&b, dtype, x_row, kt);
    const wv = dsb.loadFloatElem(&b, dtype, w_row, kt);
    b.storeVar(acc_v, b.fma(xv, wv, b.loadVar(acc_v, tf32)));
    b.loopContinue(lp_kt);
    b.storeVar(kv, b.uadd(b.loadVar(kv, tu32), b.constU32(1)));
    b.loopEnd(lp_kt);

    const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, col_n)));
    b.ifEnd(if_b);

    const y_row = b.addr2D(y_addr, row_m, n_dim, col_n, dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, y_row, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_in);

    b.loopContinue(lp_cell);
    b.storeVar(cell_v, b.uadd(b.loadVar(cell_v, tu32), b.constU32(wg_x)));
    b.loopEnd(lp_cell);

    return try b.finish();
}

/// Emits fused Residual-Add + RMSNorm or LayerNorm (supports Gemma (1+w), Granite res_scale, pre/sandwich/post).
pub fn buildAddNorm(a: std.mem.Allocator, dtype: FloatDType, norm_add_one: bool, is_layernorm: bool, g: Day0Genome) ![]u32 {
    const wg_x: u32 = @max(@as(u32, 64), @min(@as(u32, 512), g.local_size_x));
    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const h_addr = b.loadSlot(0);
    const r_addr = b.loadSlot(1);
    const w_addr = b.loadSlot(2);
    const bias_addr = b.loadSlot(3);
    const ho_addr = b.loadSlot(4);
    const xo_addr = b.loadSlot(5);
    const hidden = b.loadSlotU32Lo(6);
    const rows = b.loadSlotU32Hi(6);
    const eps = b.loadSlotF32Lo(7);
    const res_scale = b.loadSlotF32Hi(7);
    const has_r = b.loadSlotU32Lo(8);
    const has_bias = b.loadSlotU32Hi(8);

    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const lid = b.localIdX();
    const red_lds = b.declareWorkgroupArray(tf32, 32);
    const h_row = b.addr2D(h_addr, row, hidden, b.constU32(0), dtype.byteShift());
    const r_row = b.addr2D(r_addr, row, hidden, b.constU32(0), dtype.byteShift());
    const ho_row = b.addr2D(ho_addr, row, hidden, b.constU32(0), dtype.byteShift());
    const xo_row = b.addr2D(xo_addr, row, hidden, b.constU32(0), dtype.byteShift());

    const mean_v = b.declVarInit(tf32, b.constF32(0.0));
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const hidden_f = b.uToF(tf32, hidden);

    if (is_layernorm) {
        const sm_v = b.declVarInit(tf32, b.constF32(0.0));
        const iv = b.declVarInit(tu32, lid);
        const lp1 = b.loopBegin();
        const idx1 = b.loadVar(iv, tu32);
        b.loopCond(lp1, b.uLt(idx1, hidden));
        const hv = loadCombinedHidden(&b, dtype, h_row, r_row, ho_row, idx1, has_r, res_scale);
        b.storeVar(sm_v, b.fadd(b.loadVar(sm_v, tf32), hv));
        b.loopContinue(lp1);
        b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(wg_x)));
        b.loopEnd(lp1);
        const tot_m = dsb.emitWorkgroupSum(&b, b.loadVar(sm_v, tf32), wg_x, lid, red_lds);
        b.storeVar(mean_v, b.fdiv(tot_m, hidden_f));

        b.storeVar(iv, lid);
        const lp2 = b.loopBegin();
        const idx2 = b.loadVar(iv, tu32);
        b.loopCond(lp2, b.uLt(idx2, hidden));
        const hv2 = loadPostAddHidden(&b, dtype, h_row, ho_row, idx2, has_r);
        const diff = b.fsub(hv2, b.loadVar(mean_v, tf32));
        b.storeVar(ss_v, b.fma(diff, diff, b.loadVar(ss_v, tf32)));
        b.loopContinue(lp2);
        b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(wg_x)));
        b.loopEnd(lp2);
    } else {
        const iv = b.declVarInit(tu32, lid);
        const lp = b.loopBegin();
        const idx1 = b.loadVar(iv, tu32);
        b.loopCond(lp, b.uLt(idx1, hidden));
        const hv = loadCombinedHidden(&b, dtype, h_row, r_row, ho_row, idx1, has_r, res_scale);
        b.storeVar(ss_v, b.fma(hv, hv, b.loadVar(ss_v, tf32)));
        b.loopContinue(lp);
        b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(wg_x)));
        b.loopEnd(lp);
    }

    const total_ss = dsb.emitWorkgroupSum(&b, b.loadVar(ss_v, tf32), wg_x, lid, red_lds);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_ss, hidden_f), eps));
    const mean = b.loadVar(mean_v, tf32);

    const iv3 = b.declVarInit(tu32, lid);
    const lp3 = b.loopBegin();
    const idx3 = b.loadVar(iv3, tu32);
    b.loopCond(lp3, b.uLt(idx3, hidden));
    const hv3 = loadPostAddHidden(&b, dtype, h_row, ho_row, idx3, has_r);
    const centered = if (is_layernorm) b.fsub(hv3, mean) else hv3;
    const raw_w = dsb.loadFloatElem(&b, dtype, w_addr, idx3);
    const eff_w = if (norm_add_one) b.fadd(b.constF32(1.0), raw_w) else raw_w;
    const normed = b.fmul(eff_w, b.fmul(centered, inv));
    const out_v = b.declVarInit(tf32, normed);
    const if_lb = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, idx3)));
    b.ifEnd(if_lb);
    dsb.storeFloatElem(&b, dtype, xo_row, idx3, b.loadVar(out_v, tf32));
    b.loopContinue(lp3);
    b.storeVar(iv3, b.uadd(b.loadVar(iv3, tu32), b.constU32(wg_x)));
    b.loopEnd(lp3);

    return try b.finish();
}

fn loadCombinedHidden(
    b: *Builder,
    dtype: FloatDType,
    h_row: u32,
    r_row: u32,
    ho_row: u32,
    idx: u32,
    has_r: u32,
    res_scale: u32,
) u32 {
    const tf32 = b.typeF32();
    const hv = dsb.loadFloatElem(b, dtype, h_row, idx);
    const res_v = b.declVarInit(tf32, hv);
    const if_r = b.ifBegin(b.iNotEqual(has_r, b.constU32(0)));
    const rv = dsb.loadFloatElem(b, dtype, r_row, idx);
    const sum = b.fma(res_scale, rv, hv);
    dsb.storeFloatElem(b, dtype, ho_row, idx, sum);
    b.storeVar(res_v, dsb.loadFloatElem(b, dtype, ho_row, idx));
    b.ifEnd(if_r);
    return b.loadVar(res_v, tf32);
}

fn loadPostAddHidden(b: *Builder, dtype: FloatDType, h_row: u32, ho_row: u32, idx: u32, has_r: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVarInit(tf32, b.constF32(0.0));
    var if_r = b.ifBegin(b.iNotEqual(has_r, b.constU32(0)));
    b.storeVar(out_v, dsb.loadFloatElem(b, dtype, ho_row, idx));
    b.elseBegin(&if_r);
    b.storeVar(out_v, dsb.loadFloatElem(b, dtype, h_row, idx));
    b.ifEnd(if_r);
    return b.loadVar(out_v, tf32);
}

/// Emits token embedding gather with optional scale multiplier or weightless RMSNorm (Muse-Glimmer).
pub fn buildEmbed(a: std.mem.Allocator, dtype: FloatDType, embed_rms_norm: bool) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const table_addr = b.loadSlot(0);
    const out_addr = b.loadSlot(1);
    const token_id = b.loadSlotU32Lo(2);
    const hidden = b.loadSlotU32Hi(2);
    const scale = b.loadSlotF32Lo(3);
    if (!embed_rms_norm) {
        const gid = b.globalIdX();
        const oob = b.ifBegin(b.uGe(gid, hidden));
        b.ret();
        b.ifEnd(oob);
        const row_addr = b.addr2D(table_addr, token_id, hidden, gid, dtype.byteShift());
        const v = b.fmul(dsb.loadFloatElem(&b, dtype, row_addr, b.constU32(0)), scale);
        dsb.storeFloatElem(&b, dtype, out_addr, gid, v);
        return try b.finish();
    }
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const eps = b.loadSlotF32Hi(3);
    const lid = b.localIdX();
    const red_lds = b.declareWorkgroupArray(tf32, 32);
    const row_base = b.addr2D(table_addr, token_id, hidden, b.constU32(0), dtype.byteShift());
    const ss_v = b.declVarInit(tf32, b.constF32(0.0));
    const iv = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(iv, tu32);
    b.loopCond(lp1, b.uLt(d1, hidden));
    const v1 = dsb.loadFloatElem(&b, dtype, row_base, d1);
    b.storeVar(ss_v, b.fma(v1, v1, b.loadVar(ss_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(256)));
    b.loopEnd(lp1);
    const tot = dsb.emitWorkgroupSum(&b, b.loadVar(ss_v, tf32), 256, lid, red_lds);
    const rstd = b.inverseSqrt(b.fadd(b.fdiv(tot, b.uToF(tf32, hidden)), eps));
    const eff = b.fmul(scale, rstd);
    b.storeVar(iv, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(iv, tu32);
    b.loopCond(lp2, b.uLt(d2, hidden));
    const v2 = dsb.loadFloatElem(&b, dtype, row_base, d2);
    dsb.storeFloatElem(&b, dtype, out_addr, d2, b.fmul(v2, eff));
    b.loopContinue(lp2);
    b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(256)));
    b.loopEnd(lp2);
    return try b.finish();
}

/// Emits gated MLP activation multiply: out[i] = act(gate[i]) * up[i] (clamped tanh for GeLU-tanh).
pub fn buildActMul(a: std.mem.Allocator, dtype: FloatDType, act: admit.Act) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const g_addr = b.loadSlot(0);
    const u_addr = b.loadSlot(1);
    const out_addr = b.loadSlot(2);
    const n_elems = b.loadSlotU32Lo(3);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, n_elems));
    b.ret();
    b.ifEnd(oob);
    const gv = dsb.loadFloatElem(&b, dtype, g_addr, gid);
    const uv = dsb.loadFloatElem(&b, dtype, u_addr, gid);
    const out_val = b.fmul(dsb.emitActivation(&b, gv, act), uv);
    dsb.storeFloatElem(&b, dtype, out_addr, gid, out_val);
    return try b.finish();
}

/// Emits final logit post-processing: logit_scale (output_multiplier / logits_scaling) + clamped softcap.
pub fn buildLogitPost(a: std.mem.Allocator, dtype: FloatDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const logits_addr = b.loadSlot(0);
    const vocab = b.loadSlotU32Lo(1);
    const logit_scale = b.loadSlotF32Lo(2);
    const softcap = b.loadSlotF32Hi(2);
    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, vocab));
    b.ret();
    b.ifEnd(oob);
    const scaled = b.fmul(dsb.loadFloatElem(&b, dtype, logits_addr, gid), logit_scale);
    const capped = dsb.emitSoftcap(&b, scaled, softcap);
    dsb.storeFloatElem(&b, dtype, logits_addr, gid, capped);
    return try b.finish();
}

/// Emits deterministic NaN-safe lowest-index tie-breaking GPU argmax over BF16/FP16 logits.
pub fn buildArgmax(a: std.mem.Allocator, dtype: FloatDType) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const logits_addr = b.loadSlot(0);
    const out_id_addr = b.loadSlot(1);
    const vocab = b.loadSlotU32Lo(2);
    const lid = b.localIdX();
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const sv_lds = b.declareWorkgroupArray(tf32, 32);
    const si_lds = b.declareWorkgroupArray(tu32, 32);

    const neg_inf = b.constF32(-std.math.inf(f32));
    const sentinel = b.constU32(0xFFFF_FFFF);
    const bv = b.declVarInit(tf32, neg_inf);
    const bi = b.declVarInit(tu32, sentinel);
    const iv = b.declVarInit(tu32, lid);

    const lp = b.loopBegin();
    const idx = b.loadVar(iv, tu32);
    b.loopCond(lp, b.uLt(idx, vocab));
    const val = dsb.loadFloatElem(&b, dtype, logits_addr, idx);
    const cur_v = b.loadVar(bv, tf32);
    const cur_i = b.loadVar(bi, tu32);
    const not_nan = b.logicalNot(b.isNan(val));
    const better = b.logicalAnd(
        not_nan,
        b.logicalOr(b.iEqual(cur_i, sentinel), b.logicalOr(b.fGt(val, cur_v), b.logicalAnd(b.fEq(val, cur_v), b.uLt(idx, cur_i)))),
    );
    const if_b = b.ifBegin(better);
    b.storeVar(bv, val);
    b.storeVar(bi, idx);
    b.ifEnd(if_b);
    b.loopContinue(lp);
    b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(256)));
    b.loopEnd(lp);

    const lv = b.loadVar(bv, tf32);
    const li = b.loadVar(bi, tu32);
    const sm = b.subgroupFMax(lv);
    const win_cand = b.select(tu32, b.logicalAnd(b.fEq(lv, sm), b.iNotEqual(li, sentinel)), li, sentinel);
    const sw = b.subgroupUMin(win_cand);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sv_lds, sg_id, sm);
    b.storeWorkgroup(si_lds, sg_id, sw);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
    const fv = b.declVarInit(tf32, neg_inf);
    const fi = b.declVarInit(tu32, sentinel);
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp_f = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp_f, b.uLt(s, num_sg));
    const cv = b.loadWorkgroup(sv_lds, s);
    const ci = b.loadWorkgroup(si_lds, s);
    const cur_fv = b.loadVar(fv, tf32);
    const cur_fi = b.loadVar(fi, tu32);
    const fbetter = b.logicalAnd(
        b.iNotEqual(ci, sentinel),
        b.logicalOr(b.iEqual(cur_fi, sentinel), b.logicalOr(b.fGt(cv, cur_fv), b.logicalAnd(b.fEq(cv, cur_fv), b.uLt(ci, cur_fi)))),
    );
    const if_fb = b.ifBegin(fbetter);
    b.storeVar(fv, cv);
    b.storeVar(fi, ci);
    b.ifEnd(if_fb);
    b.loopContinue(lp_f);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_f);
    const final_id = b.select(tu32, b.iEqual(b.loadVar(fi, tu32), sentinel), b.constU32(0), b.loadVar(fi, tu32));
    b.storeU32(out_id_addr, final_id);
    b.ifEnd(if_t0);

    return try b.finish();
}
