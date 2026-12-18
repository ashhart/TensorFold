const std = @import("std");
const common = @import("kernels_dspark_common.zig");
const Builder = common.Builder;
const HIDDEN_SIZE = common.HIDDEN_SIZE;
const KV_DIM = common.KV_DIM;
const NUM_HEADS = common.NUM_HEADS;
const NUM_KV_HEADS = common.NUM_KV_HEADS;
const HEAD_DIM = common.HEAD_DIM;
const BLOCK_ROWS = common.BLOCK_ROWS;
const NUM_VISITS = common.NUM_VISITS;
const CONV_VISIT_SITE_COLS = common.CONV_VISIT_SITE_COLS;
const CONV_VISIT_STRIDE_ELEMS = common.CONV_VISIT_STRIDE_ELEMS;
const VEC_WG_SIZE = common.VEC_WG_SIZE;
const RESID_NORM_FLAG_INIT = common.RESID_NORM_FLAG_INIT;
const RESID_NORM_FLAG_OUT_F16 = common.RESID_NORM_FLAG_OUT_F16;
const BLOCK_QKV_FLAG_INTERLEAVED = common.BLOCK_QKV_FLAG_INTERLEAVED;
const ATTN_FLAG_OUT_F16 = common.ATTN_FLAG_OUT_F16;
const FUSE_TAPS_OUT_F16_BIT = common.FUSE_TAPS_OUT_F16_BIT;
const EPS_F32 = common.EPS_F32;
const ROPE_THETA_F32 = common.ROPE_THETA_F32;
const DFLASH2_NUM_HEADS = common.DFLASH2_NUM_HEADS;
const DFLASH2_ROPE_THETA_F32 = common.DFLASH2_ROPE_THETA_F32;
const emitWgSum256 = common.emitWgSum256;
const emitWgSum128 = common.emitWgSum128;
const emitRotateHalfRopeTheta = common.emitRotateHalfRopeTheta;

pub fn buildDsparkCaptureTap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const taps_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const h_dim = b.loadSlotU32Hi(2);
    const ch = b.loadSlotU32Lo(3);

    const d = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const src_addr = b.addr2D(src_base, row, h_dim, d, 2);
    const dst_row = b.uadd(b.shl32(row, b.constU32(2)), ch);
    const dst_addr = b.addr2D(taps_base, dst_row, h_dim, d, 2);
    b.storeF32(dst_addr, b.loadF32(src_addr));

    return try b.finish();
}

// 2. Exact ShortConv rollback across all 48 visits x 4 sites in one dispatch. Slots: 0=backup_hist_f32
pub fn buildDsparkConvRollback(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const backup_base = b.loadSlot(0);
    const trace_base = b.loadSlot(1);
    const dst_base = b.loadSlot(2);
    const accepted_rows = b.loadSlotU32Lo(3);
    const max_rows = b.loadSlotU32Hi(3);

    const gid = b.globalIdX();
    const total_cols = b.constU32(NUM_VISITS * CONV_VISIT_SITE_COLS);
    const oob = b.ifBegin(b.uGe(gid, total_cols));
    b.ret();
    b.ifEnd(oob);

    const site_cols_c = b.constU32(CONV_VISIT_SITE_COLS);
    const slot = b.udiv32(gid, site_cols_c);
    const col = b.umod32(gid, site_cols_c);

    const is_s0 = b.uLt(col, b.constU32(1024));
    const is_s1 = b.uLt(col, b.constU32(2048));
    const is_s2 = b.uLt(col, b.constU32(4352));
    const site_off_23 = b.select(tu32, is_s2, b.constU32(2048), b.constU32(4352));
    const site_off_123 = b.select(tu32, is_s1, b.constU32(1024), site_off_23);
    const site_elem_off = b.select(tu32, is_s0, b.constU32(0), site_off_123);
    const site_c = b.select(tu32, is_s1, b.constU32(KV_DIM), b.constU32(HIDDEN_SIZE));
    const c = b.usub(col, site_elem_off);

    const slot64 = b.u32ToU64(slot);
    const site_off64 = b.u32ToU64(site_elem_off);
    const site_c64 = b.u32ToU64(site_c);
    const c64 = b.u32ToU64(c);
    const max_rows64 = b.u32ToU64(max_rows);

    const hist_site_base = b.addU64(
        b.addU64(b.mulU64(slot64, b.constU64(CONV_VISIT_STRIDE_ELEMS)), b.mulU64(site_off64, b.constU64(3))),
        c64,
    );
    const trace_visit_stride = b.mulU64(max_rows64, b.constU64(CONV_VISIT_SITE_COLS));
    const trace_site_base = b.addU64(
        b.addU64(b.mulU64(slot64, trace_visit_stride), b.mulU64(site_off64, max_rows64)),
        c64,
    );

    // Stage all 3 taps before writing so in-place rollback (backup_hist == dst_hist) is aliasing-safe.
    var tap_vars: [3]u32 = undefined;
    inline for (0..3) |t| {
        tap_vars[t] = b.declVar(tf32);
        const idx = if (t == 0) accepted_rows else b.uadd(accepted_rows, b.constU32(@intCast(t)));
        var if_bk = b.ifBegin(b.uLt(idx, b.constU32(3)));
        const bk_elem = b.addU64(hist_site_base, b.mulU64(b.u32ToU64(idx), site_c64));
        b.storeVar(tap_vars[t], b.loadF32(b.addrOff(backup_base, b.shlU64(bk_elem, 2))));
        b.elseBegin(&if_bk);
        const tr_row = b.usub(idx, b.constU32(3));
        const tr_elem = b.addU64(trace_site_base, b.mulU64(b.u32ToU64(tr_row), site_c64));
        b.storeVar(tap_vars[t], b.loadF32(b.addrOff(trace_base, b.shlU64(tr_elem, 2))));
        b.ifEnd(if_bk);
    }

    inline for (0..3) |t| {
        const dst_elem = if (t == 0) hist_site_base else b.addU64(hist_site_base, b.mulU64(b.constU64(@intCast(t)), site_c64));
        b.storeF32(b.addrOff(dst_base, b.shlU64(dst_elem, 2)), b.loadVar(tap_vars[t], tf32));
    }

    return try b.finish();
}

// 3. Exact tf_ink2_dspark_fuse_taps (F32 or F16 out_c via FUSE_TAPS_OUT_F16_BIT, F32 newest_f): softmax over
pub fn buildDsparkFuseTaps(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 64);

    const taps_base = b.loadSlot(0);
    const fuse_w_base = b.loadSlot(1);
    const dflare_norm_base = b.loadSlot(2);
    const out_c_base = b.loadSlot(3);
    const newest_f_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const raw_sr = b.loadSlotU32Hi(5);
    const stride_rows = b.and32(raw_sr, b.constU32(0x7FFFFFFF));
    const out_f16 = b.iNotEqual(b.and32(raw_sr, b.constU32(FUSE_TAPS_OUT_F16_BIT)), b.constU32(0));

    const wg_x = b.workgroupIdX();
    const lid = b.localIdX();
    const total_groups = b.shl32(rows, b.constU32(2));
    const oob = b.ifBegin(b.logicalOr(b.iEqual(rows, b.constU32(0)), b.uGe(wg_x, total_groups)));
    b.ret();
    b.ifEnd(oob);

    const fusion = b.udiv32(wg_x, rows);
    const row = b.umod32(wg_x, rows);

    const fw_off = b.shl32(fusion, b.constU32(2));
    const s0 = b.loadF32(b.addrF32(fuse_w_base, fw_off));
    const s1 = b.loadF32(b.addrF32(fuse_w_base, b.uadd(fw_off, b.constU32(1))));
    const s2 = b.loadF32(b.addrF32(fuse_w_base, b.uadd(fw_off, b.constU32(2))));
    const s3 = b.loadF32(b.addrF32(fuse_w_base, b.uadd(fw_off, b.constU32(3))));
    const peak = b.fMax(b.fMax(s0, s1), b.fMax(s2, s3));
    const e0 = b.exp(b.fsub(s0, peak));
    const e1 = b.exp(b.fsub(s1, peak));
    const e2 = b.exp(b.fsub(s2, peak));
    const e3 = b.exp(b.fsub(s3, peak));
    const sum_e = b.fadd(b.fadd(e0, e1), b.fadd(e2, e3));
    const alphas = [4]u32{
        b.fdiv(e0, sum_e),
        b.fdiv(e1, sum_e),
        b.fdiv(e2, sum_e),
        b.fdiv(e3, sum_e),
    };

    const h_c = b.constU32(HIDDEN_SIZE);
    const tap_row0 = b.shl32(row, b.constU32(2));
    var tap_rows: [4]u32 = undefined;
    inline for (0..4) |j| {
        const rj = if (j == 0) tap_row0 else b.uadd(tap_row0, b.constU32(@intCast(j)));
        tap_rows[j] = b.addr2D(taps_base, rj, h_c, b.constU32(0), 2);
    }

    // HIDDEN_SIZE = 2304 = 9 * 256 so each thread holds all 9 mixed values in registers across RMSNorm.
    var mixed_vals: [9]u32 = undefined;
    var sq_sum = b.constF32(0.0);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        var mixed = b.fmul(alphas[0], b.loadF32(b.addrF32(tap_rows[0], d)));
        inline for (1..4) |j| {
            mixed = b.fma(alphas[j], b.loadF32(b.addrF32(tap_rows[j], d)), mixed);
        }
        mixed_vals[n] = mixed;
        sq_sum = b.fma(mixed, mixed, sq_sum);
    }

    const total_sq = emitWgSum256(&b, sq_sum, lid, shared_red);
    const scale = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    const norm_row = b.addr2D(dflare_norm_base, fusion, h_c, b.constU32(0), 2);
    const out_row_idx = b.uadd(b.umul(fusion, stride_rows), row);
    const is_newest = b.logicalAnd(
        b.logicalAnd(b.iEqual(fusion, b.constU32(3)), b.iEqual(b.uadd(row, b.constU32(1)), rows)),
        b.iNotEqual(newest_f_base, b.constU64(0)),
    );

    var if_f16 = b.ifBegin(out_f16);
    const out_row_f16 = b.addr2D(out_c_base, out_row_idx, h_c, b.constU32(0), 1);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const nw = b.loadF32(b.addrF32(norm_row, d));
        const out_v = b.fmul(b.fmul(mixed_vals[n], scale), nw);
        b.storeF32AsF16(b.addrF16(out_row_f16, d), out_v);
        const if_new = b.ifBegin(is_newest);
        b.storeF32(b.addrF32(newest_f_base, d), out_v);
        b.ifEnd(if_new);
    }
    b.elseBegin(&if_f16);
    const out_row_f32 = b.addr2D(out_c_base, out_row_idx, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const nw = b.loadF32(b.addrF32(norm_row, d));
        const out_v = b.fmul(b.fmul(mixed_vals[n], scale), nw);
        b.storeF32(b.addrF32(out_row_f32, d), out_v);
        const if_new = b.ifBegin(is_newest);
        b.storeF32(b.addrF32(newest_f_base, d), out_v);
        b.ifEnd(if_new);
    }
    b.ifEnd(if_f16);

    return try b.finish();
}

// 4. Exact tf_ink2_dspark_context_kv: per-head K RMSNorm + rotate-half RoPE -> FP16 ring KV cache (v_raw_base==0
pub fn buildDsparkContextKv(a: std.mem.Allocator) ![]u32 {
    return buildContextKvFor(a, ROPE_THETA_F32, false);
}

pub fn buildDflash2ContextKv(a: std.mem.Allocator) ![]u32 {
    return buildContextKvFor(a, DFLASH2_ROPE_THETA_F32, true);
}

fn buildContextKvFor(a: std.mem.Allocator, comptime rope_theta: f32, comptime support_interleaved: bool) ![]u32 {
    var b = Builder.init(a, HEAD_DIM, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 32);
    const shared_k = b.declareWorkgroupArray(tf32, HEAD_DIM);

    const k_raw_base = b.loadSlot(0);
    const v_raw_base = b.loadSlot(1);
    const k_norm_base = b.loadSlot(2);
    const k_ring_base = b.loadSlot(3);
    const v_ring_base = b.loadSlot(4);
    const base_pos = b.loadSlotU32Lo(5);
    const rows = b.loadSlotU32Hi(5);
    const ring = b.loadSlotU32Lo(6);

    const wg_x = b.workgroupIdX();
    const d = b.localIdX();
    const row = b.shr32(wg_x, b.constU32(3));
    const h = b.and32(wg_x, b.constU32(7));
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const kv_c = b.constU32(KV_DIM);
    const col = b.uadd(b.shl32(h, b.constU32(7)), d);
    const is_int = if (support_interleaved) b.iEqual(v_raw_base, b.constU64(0)) else 0;
    const in_stride = if (support_interleaved) b.select(tu32, is_int, b.constU32(2 * KV_DIM), kv_c) else kv_c;
    const k_val = b.loadF32(b.addr2D(k_raw_base, row, in_stride, col, 2));

    const total_sq = emitWgSum128(&b, b.fmul(k_val, k_val), d, shared_red);
    const scale = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HEAD_DIM)))), b.constF32(EPS_F32)));
    const norm_k = b.fmul(b.fmul(k_val, scale), b.loadF32(b.addrF32(k_norm_base, d)));
    b.storeWorkgroup(shared_k, d, norm_k);
    b.workgroupBarrier();

    const partner = b.xor32(d, b.constU32(64));
    const other = b.loadWorkgroup(shared_k, partner);
    const pos = b.uadd(base_pos, row);
    const rotated = emitRotateHalfRopeTheta(&b, norm_k, other, d, pos, rope_theta);

    const ring_slot = b.umod32(pos, ring);
    const v_src_base = if (support_interleaved) b.select(tu64, is_int, k_raw_base, v_raw_base) else v_raw_base;
    const v_src_col = if (support_interleaved) b.select(tu32, is_int, b.uadd(col, kv_c), col) else col;
    const v_val = b.loadF32(b.addr2D(v_src_base, row, in_stride, v_src_col, 2));
    b.storeF32AsF16(b.addr2D(k_ring_base, ring_slot, kv_c, col, 1), rotated);
    b.storeF32AsF16(b.addr2D(v_ring_base, ring_slot, kv_c, col, 1), v_val);

    return try b.finish();
}

// 5. Copy anchor_f32 [H] into row 0 and mask_embed_f32 [H] into rows 1..7 of out_f32 [8, H]. Slots
pub fn buildDsparkInitRows(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();

    const anchor_base = b.loadSlot(0);
    const mask_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const h_dim = b.loadSlotU32Lo(3);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, b.constU32(BLOCK_ROWS)));
    b.ret();
    b.ifEnd(oob);

    const src_base = b.select(tu64, b.iEqual(row, b.constU32(0)), anchor_base, mask_base);
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);

    const d_v = b.declVarInit(tu32, lid);
    const lp = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp, b.uLt(d, h_dim));
    b.storeF32(b.addrF32(out_row, d), b.loadF32(b.addrF32(src_base, d)));
    b.loopContinue(lp);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp);

    return try b.finish();
}

// 6. Exact tf_ink2_dspark_residual_norm (F32 new_resid, optional F16 out_norm via RESID_NORM_FLAG_OUT_F16)
pub fn buildDsparkResidualNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 64);

    const x_base = b.loadSlot(0);
    const resid_base = b.loadSlot(1);
    const norm_w_base = b.loadSlot(2);
    const new_resid_base = b.loadSlot(3);
    const out_norm_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const raw_flags = b.loadSlotU32Hi(5);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const x_row = b.addr2D(x_base, row, h_c, b.constU32(0), 2);
    const resid_row = b.addr2D(resid_base, row, h_c, b.constU32(0), 2);
    const new_resid_row = b.addr2D(new_resid_base, row, h_c, b.constU32(0), 2);
    const do_add = b.iEqual(b.and32(raw_flags, b.constU32(RESID_NORM_FLAG_INIT)), b.constU32(0));
    const out_f16 = b.iNotEqual(b.and32(raw_flags, b.constU32(RESID_NORM_FLAG_OUT_F16)), b.constU32(0));

    var reg_vars: [9]u32 = undefined;
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        reg_vars[n] = b.declVarInit(tf32, b.loadF32(b.addrF32(x_row, d)));
    }

    const if_add = b.ifBegin(do_add);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeVar(reg_vars[n], b.fadd(b.loadVar(reg_vars[n], tf32), b.loadF32(b.addrF32(resid_row, d))));
    }
    b.ifEnd(if_add);

    var sq_sum = b.constF32(0.0);
    inline for (0..9) |n| {
        const v = b.loadVar(reg_vars[n], tf32);
        sq_sum = b.fma(v, v, sq_sum);
    }

    const total_sq = emitWgSum256(&b, sq_sum, lid, shared_red);
    const scale = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    var if_f16 = b.ifBegin(out_f16);
    const out_norm_row_f16 = b.addr2D(out_norm_base, row, h_c, b.constU32(0), 1);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const sigma = b.loadVar(reg_vars[n], tf32);
        const nw = b.loadF32(b.addrF32(norm_w_base, d));
        b.storeF32(b.addrF32(new_resid_row, d), sigma);
        b.storeF32AsF16(b.addrF16(out_norm_row_f16, d), b.fmul(b.fmul(sigma, scale), nw));
    }
    b.elseBegin(&if_f16);
    const out_norm_row_f32 = b.addr2D(out_norm_base, row, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const d = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const sigma = b.loadVar(reg_vars[n], tf32);
        const nw = b.loadF32(b.addrF32(norm_w_base, d));
        b.storeF32(b.addrF32(new_resid_row, d), sigma);
        b.storeF32(b.addrF32(out_norm_row_f32, d), b.fmul(b.fmul(sigma, scale), nw));
    }
    b.ifEnd(if_f16);

    return try b.finish();
}

// 7. Exact tf_ink2_dspark_block_qkv (optional fused row-interleaved QKV input via BLOCK_QKV_FLAG_INTERLEAVED)
pub fn buildDsparkBlockQkv(a: std.mem.Allocator) ![]u32 {
    return buildBlockQkvFor(a, NUM_HEADS, ROPE_THETA_F32);
}

pub fn buildDflash2BlockQkv(a: std.mem.Allocator) ![]u32 {
    return buildBlockQkvFor(a, DFLASH2_NUM_HEADS, DFLASH2_ROPE_THETA_F32);
}

fn buildBlockQkvFor(a: std.mem.Allocator, comptime num_heads: u32, comptime rope_theta: f32) ![]u32 {
    const q_dim: u32 = num_heads * HEAD_DIM;
    var b = Builder.init(a, HEAD_DIM, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 32);
    const shared_x = b.declareWorkgroupArray(tf32, HEAD_DIM);

    const q_raw_base = b.loadSlot(0);
    const k_raw_base = b.loadSlot(1);
    const v_raw_base = b.loadSlot(2);
    const q_norm_base = b.loadSlot(3);
    const k_norm_base = b.loadSlot(4);
    const q_out_base = b.loadSlot(5);
    const k_out_base = b.loadSlot(6);
    const v_out_base = b.loadSlot(7);
    const anchor_pos = b.loadSlotU32Lo(8);
    const flags = b.loadSlotU32Hi(8);
    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(BLOCK_QKV_FLAG_INTERLEAVED)), b.constU32(0));

    const wg_x = b.workgroupIdX();
    const d = b.localIdX();
    const units_c = b.constU32(num_heads + NUM_KV_HEADS * 2);
    const row = b.udiv32(wg_x, units_c);
    const work = b.umod32(wg_x, units_c);
    const oob = b.ifBegin(b.uGe(row, b.constU32(BLOCK_ROWS)));
    b.ret();
    b.ifEnd(oob);

    const kv_c = b.constU32(KV_DIM);
    const qkv_stride_c = b.constU32(q_dim + 2 * KV_DIM);
    const fused_col = b.uadd(b.shl32(work, b.constU32(7)), d);

    const if_v = b.ifBegin(b.uGe(work, b.constU32(num_heads + NUM_KV_HEADS)));
    const vh = b.usub(work, b.constU32(num_heads + NUM_KV_HEADS));
    const v_col = b.uadd(b.shl32(vh, b.constU32(7)), d);
    const v_src_base = b.select(tu64, is_interleaved, q_raw_base, v_raw_base);
    const v_src_stride = b.select(tu32, is_interleaved, qkv_stride_c, kv_c);
    const v_src_col = b.select(tu32, is_interleaved, fused_col, v_col);
    const v_val = b.loadF32(b.addr2D(v_src_base, row, v_src_stride, v_src_col, 2));
    b.storeF32AsF16(b.addr2D(v_out_base, row, kv_c, v_col, 1), v_val);
    b.ret();
    b.ifEnd(if_v);

    const is_q = b.uLt(work, b.constU32(num_heads));
    const h = b.select(tu32, is_q, work, b.usub(work, b.constU32(num_heads)));
    const out_stride = b.select(tu32, is_q, b.constU32(q_dim), kv_c);
    const sep_raw_base = b.select(tu64, is_q, q_raw_base, k_raw_base);
    const raw_base = b.select(tu64, is_interleaved, q_raw_base, sep_raw_base);
    const in_stride = b.select(tu32, is_interleaved, qkv_stride_c, out_stride);
    const norm_base = b.select(tu64, is_q, q_norm_base, k_norm_base);
    const out_base = b.select(tu64, is_q, q_out_base, k_out_base);

    const col = b.uadd(b.shl32(h, b.constU32(7)), d);
    const in_col = b.select(tu32, is_interleaved, fused_col, col);
    const x_raw = b.loadF32(b.addr2D(raw_base, row, in_stride, in_col, 2));
    const total_sq = emitWgSum128(&b, b.fmul(x_raw, x_raw), d, shared_red);
    const scale = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HEAD_DIM)))), b.constF32(EPS_F32)));
    const norm_x = b.fmul(b.fmul(x_raw, scale), b.loadF32(b.addrF32(norm_base, d)));
    b.storeWorkgroup(shared_x, d, norm_x);
    b.workgroupBarrier();

    const partner = b.xor32(d, b.constU32(64));
    const other = b.loadWorkgroup(shared_x, partner);
    const pos = b.uadd(anchor_pos, row);
    const rotated = emitRotateHalfRopeTheta(&b, norm_x, other, d, pos, rope_theta);
    b.storeF32AsF16(b.addr2D(out_base, row, out_stride, col, 1), rotated);

    return try b.finish();
}

// 8. Exact single-stream 8-row non-causal block attention over ctx[first..committed) + block[0..7] (optional F16
