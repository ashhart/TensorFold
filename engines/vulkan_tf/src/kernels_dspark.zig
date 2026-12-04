// Inkling 2 Mini DSpark speculative drafter SPIR-V 1.5 compute kernels for Vulkan BDA.
const std = @import("std");
const spv = @import("spv.zig");

const Builder = spv.Builder;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const HIDDEN_SIZE: u32 = 2304;
pub const Q_DIM: u32 = 3072;
pub const KV_DIM: u32 = 1024;
pub const NUM_HEADS: u32 = 24;
pub const NUM_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const INTER_SIZE: u32 = 9216;
pub const BLOCK_ROWS: u32 = 8;
pub const RANK: u32 = 256;
pub const RNN_WIDTH: u32 = 768;
pub const SWA_WINDOW: u32 = 1024;
pub const UNPADDED_VOCAB: u32 = 200058;
pub const VOCAB_PADDED: u32 = 201024;
pub const MAX_DRAFT_DEPTH: u32 = 7;

pub const NUM_VISITS: u32 = 48;
pub const CONV_VISIT_SITE_COLS: u32 = 6656;
pub const CONV_VISIT_STRIDE_ELEMS: u32 = 19968;
pub const VEC_WG_SIZE: u32 = 256;
pub const LOGITS_ROWS_PER_WG: u32 = 8;
pub const LOGITS_STAGE0_GROUPS: u32 = 320;
pub const RECURRENT_GROUPS: u32 = 16;
pub const GROUP_STAT_FLOATS: u32 = 4;
pub const GROUP_STAT_BYTES: u32 = 16;

pub const RESID_NORM_FLAG_INIT: u32 = 1;
pub const RESID_NORM_FLAG_OUT_F16: u32 = 2;
pub const BLOCK_QKV_FLAG_INTERLEAVED: u32 = 0x1;
pub const ATTN_FLAG_LOCAL: u32 = 1;
pub const ATTN_FLAG_OUT_F16: u32 = 2;
pub const SWIGLU_FLAG_OUT_F16: u32 = 1;
pub const SWIGLU_FLAG_INTERLEAVED: u32 = 0x2;
pub const FUSE_TAPS_OUT_F16_BIT: u32 = 0x8000_0000;

pub const EPS_F32: f32 = 1e-6;
pub const ROPE_THETA_F32: f32 = 1_000_000.0;
pub const ATTN_SCALE_F32: f32 = 0.08838834764831845;
pub const LOGIT_CAP_F32: f32 = 30.0;
pub const LOG2E_F32: f32 = 1.4426950408889634;
pub const REACH_EARLY_EXIT_THRESH_F32: f32 = 0.05;

pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_NUM_HEADS: u32 = 32;
pub const DFLASH2_Q_DIM: u32 = DFLASH2_NUM_HEADS * HEAD_DIM;
pub const DFLASH2_INTER_SIZE: u32 = 6912;
pub const DFLASH2_SWA_WINDOW: u32 = 2048;
pub const DFLASH2_ROPE_THETA_F32: f32 = 10_000.0;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 200056;
pub const DFLASH2_TOP_K: u32 = 16;
pub const DFLASH2_CONV_GROUP_SIZE: u32 = 16;
pub const DFLASH2_CONV_GROUPS: u32 = HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE;
pub const DFLASH2_CONV_PROJ_DIM: u32 = 2 * 2 * DFLASH2_CONV_GROUPS;
pub const DFLASH2_TOP16_GROUPS: u32 = 64;
pub const DFLASH2_CONV_FLAG_SIDE1: u32 = 1;
pub const DFLASH2_CONV_FLAG_OUT_F16: u32 = 2;
pub const DFLASH2_CONVNORM_FLAG_SHIFT_ROW1: u32 = 1;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

fn loopCondDontUnroll(b: *Builder, lp: spv.LoopBlock, cond_bool: u32) void {
    const idx = b.body.items.len;
    b.loopCond(lp, cond_bool);
    if (idx + 3 < b.body.items.len and (b.body.items[idx] & 0xFFFF) == spv.Op.loop_merge) {
        b.body.items[idx + 3] = 0x2;
    }
}

fn reduceWave32(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var s = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        s = b.fadd(s, b.subgroupShuffleXor(tf32, s, b.constU32(mask)));
    }
    return s;
}

fn emitWgSum(b: *Builder, comptime wg_size: u32, val_f32: u32, lid: u32, shared_red: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_red, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_red, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_red, b.constU32(0));
}

fn emitWgSum256(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
    return emitWgSum(b, 256, val_f32, lid, shared_red);
}

fn emitWgSum128(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
    return emitWgSum(b, 128, val_f32, lid, shared_red);
}

fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitRotateHalfRopeTheta(b: *Builder, norm_x: u32, other: u32, d: u32, pos: u32, comptime theta: f32) u32 {
    const tf32 = b.typeF32();
    const d_mod = b.and32(d, b.constU32(63));
    const exp_arg = b.fmul(b.uToF(tf32, d_mod), b.constF32(-1.0 / 64.0));
    const inv_freq = b.pow(b.constF32(theta), exp_arg);
    const angle = b.fmul(b.uToF(tf32, pos), inv_freq);
    const cs = b.cos(angle);
    const sn = b.sin(angle);
    const rot_lo = b.fsub(b.fmul(norm_x, cs), b.fmul(other, sn));
    const rot_hi = b.fadd(b.fmul(other, sn), b.fmul(norm_x, cs));
    return b.select(tf32, b.uLt(d, b.constU32(64)), rot_lo, rot_hi);
}

fn emitRotateHalfRope(b: *Builder, norm_x: u32, other: u32, d: u32, pos: u32) u32 {
    return emitRotateHalfRopeTheta(b, norm_x, other, d, pos, ROPE_THETA_F32);
}

fn extractNibbleF32(b: *Builder, word: u32, nibble_idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (nibble_idx == 0)
        b.and32(word, b.constU32(0xF))
    else if (nibble_idx == 7)
        b.shr32(word, b.constU32(28))
    else
        b.bitFieldUExtract(tu32, word, b.constU32(nibble_idx * 4), b.constU32(4));
    return b.uToF(b.typeF32(), q);
}

fn sumV4(b: *Builder, v: u32) u32 {
    const tf32 = b.typeF32();
    const s01 = b.fadd(b.compositeExtract(tf32, v, 0), b.compositeExtract(tf32, v, 1));
    const s23 = b.fadd(b.compositeExtract(tf32, v, 2), b.compositeExtract(tf32, v, 3));
    return b.fadd(s01, s23);
}

fn dotQ4WordOnly(b: *Builder, word: u32, x0_v4: u32, x1_v4: u32, dot_q_in: u32) u32 {
    const tf32 = b.typeF32();
    var dq = dot_q_in;
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x0_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i)), dq);
    }
    inline for (0..4) |i| {
        const xv = b.compositeExtract(tf32, x1_v4, @intCast(i));
        dq = b.fma(xv, extractNibbleF32(b, word, @intCast(i + 4)), dq);
    }
    return dq;
}

// 1. Copy [rows, H] F32 into taps_f32[(row * 4 + ch) * H + d]. Slots: 0=src_f32, 1=taps_f32, 2=pack(rows, H), 3=pack(ch, 0). Grid=(ceil(H/256), rows, 1), local=(256, 1, 1).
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

// 2. Exact ShortConv rollback across all 48 visits x 4 sites in one dispatch. Slots: 0=backup_hist_f32, 1=trace_f32, 2=dst_hist_f32, 3=pack(accepted_rows, max_rows). Grid=(ceil(48*6656/256), 1, 1), local=(256, 1, 1).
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

// 3. Exact tf_ink2_dspark_fuse_taps (F32 or F16 out_c via FUSE_TAPS_OUT_F16_BIT, F32 newest_f): softmax over fuse_w[fusion, 0..3], weighted tap mix, RMSNorm, optional newest_f store. Slots: 0=taps_f32, 1=fuse_w_f32, 2=dflare_norm_f32, 3=out_c, 4=newest_f_f32, 5=pack(rows, stride_rows | FUSE_TAPS_OUT_F16_BIT). Grid=(4*rows, 1, 1), local=(256, 1, 1).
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

// 4. Exact tf_ink2_dspark_context_kv: per-head K RMSNorm + rotate-half RoPE -> FP16 ring KV cache (v_raw_base==0 selects interleaved [rows, 2*KV_DIM] in slot 0). Slots: 0=k_raw_f32, 1=v_raw_f32, 2=k_norm_ctx_f32, 3=k_ring_f16, 4=v_ring_f16, 5=pack(base_pos, rows), 6=pack(ring, 0). Grid=(rows*8, 1, 1), local=(128, 1, 1).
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

// 5. Copy anchor_f32 [H] into row 0 and mask_embed_f32 [H] into rows 1..7 of out_f32 [8, H]. Slots: 0=anchor_f32, 1=mask_embed_f32, 2=out_f32, 3=pack(H, 0). Grid=(8, 1, 1), local=(256, 1, 1).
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

// 6. Exact tf_ink2_dspark_residual_norm (F32 new_resid, optional F16 out_norm via RESID_NORM_FLAG_OUT_F16): optional residual add + RMSNorm (eps=1e-6), aliasing-safe. Slots: 0=x_f32, 1=resid_f32, 2=norm_w_f32, 3=new_resid_f32, 4=out_norm, 5=pack(rows, flags). Grid=(rows, 1, 1), local=(256, 1, 1).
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

// 7. Exact tf_ink2_dspark_block_qkv (optional fused row-interleaved QKV input via BLOCK_QKV_FLAG_INTERLEAVED): 8-row Q/K per-head RMSNorm + rotate-half RoPE and V FP16 cast. Slots: 0=q_raw_f32 (or fused qkv_raw_f32), 1=k_raw_f32, 2=v_raw_f32, 3=q_norm_f32, 4=k_norm_f32, 5=q_out_f16, 6=k_out_f16, 7=v_out_f16, 8=pack(anchor_pos, flags). Grid=(8*(num_heads+16), 1, 1), local=(128, 1, 1).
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

// 8. Exact single-stream 8-row non-causal block attention over ctx[first..committed) + block[0..7] (optional F16 out via ATTN_FLAG_OUT_F16). Slots: 0=q_f16, 1=block_k_f16, 2=block_v_f16, 3=ctx_k_f16, 4=ctx_v_f16, 5=out, 6=pack(committed, ring), 7=pack(flags, 0). Grid=(num_heads, 8, 1), local=(32, 4, 1).
pub fn buildDsparkAttention(a: std.mem.Allocator) ![]u32 {
    return buildAttentionFor(a, NUM_HEADS, SWA_WINDOW);
}

pub fn buildDflash2Attention(a: std.mem.Allocator) ![]u32 {
    return buildAttentionFor(a, DFLASH2_NUM_HEADS, DFLASH2_SWA_WINDOW);
}

fn buildAttentionFor(a: std.mem.Allocator, comptime num_heads: u32, comptime swa_window: u32) ![]u32 {
    const q_dim: u32 = num_heads * HEAD_DIM;
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();

    const shared_acc = b.declareWorkgroupArray(tf32, 4 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);

    const q_base = b.loadSlot(0);
    const block_k_base = b.loadSlot(1);
    const block_v_base = b.loadSlot(2);
    const ctx_k_base = b.loadSlot(3);
    const ctx_v_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const committed = b.loadSlotU32Lo(6);
    const ring = b.loadSlotU32Hi(6);
    const raw_flags = b.loadSlotU32Lo(7);
    const is_local = b.iNotEqual(b.and32(raw_flags, b.constU32(ATTN_FLAG_LOCAL)), b.constU32(0));
    const out_f16 = b.iNotEqual(b.and32(raw_flags, b.constU32(ATTN_FLAG_OUT_F16)), b.constU32(0));

    const h = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(num_heads)), b.uGe(row, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const kvh = b.udiv32(h, b.constU32(num_heads / NUM_KV_HEADS));
    const use_sw = b.logicalAnd(is_local, b.uGt(committed, b.constU32(swa_window)));
    const first = b.select(tu32, use_sw, b.usub(committed, b.constU32(swa_window)), b.constU32(0));
    const retained = b.usub(committed, first);
    const count = b.uadd(retained, b.constU32(BLOCK_ROWS));

    const dim0 = b.shl32(lane, b.constU32(2));
    const q_col = b.uadd(b.shl32(h, b.constU32(7)), dim0);
    const kv_col = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
    const kv_c = b.constU32(KV_DIM);

    const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(q_dim), q_col, 1));
    const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
    const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
    const scale_c = b.constF32(ATTN_SCALE_F32);
    const q0 = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
    const q1 = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
    const q2 = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
    const q3 = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);

    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |i| {
        acc_vars[i] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const k_addr_v = b.declVar(tu64);
    const v_addr_v = b.declVar(tu64);
    const j_v = b.declVarInit(tu32, wy);
    const log2e = b.constF32(LOG2E_F32);

    const lp = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp, b.uLt(j, count));

    var if_ctx = b.ifBegin(b.uLt(j, retained));
    const slot = b.umod32(b.uadd(first, j), ring);
    b.storeVar(k_addr_v, b.addr2D(ctx_k_base, slot, kv_c, kv_col, 1));
    b.storeVar(v_addr_v, b.addr2D(ctx_v_base, slot, kv_c, kv_col, 1));
    b.elseBegin(&if_ctx);
    const b_row = b.usub(j, retained);
    b.storeVar(k_addr_v, b.addr2D(block_k_base, b_row, kv_c, kv_col, 1));
    b.storeVar(v_addr_v, b.addr2D(block_v_base, b_row, kv_c, kv_col, 1));
    b.ifEnd(if_ctx);

    const k_v2 = b.loadV2U32(b.loadVar(k_addr_v, tu64));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    var dot_p = b.fmul(q0, b.compositeExtract(tf32, k_p0, 0));
    dot_p = b.fma(q1, b.compositeExtract(tf32, k_p0, 1), dot_p);
    dot_p = b.fma(q2, b.compositeExtract(tf32, k_p1, 0), dot_p);
    dot_p = b.fma(q3, b.compositeExtract(tf32, k_p1, 1), dot_p);

    const score = reduceWave32(&b, dot_p);
    const s2 = b.fmul(score, log2e);

    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, s2);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, s2);
    const a_val = b.exp2(b.fsub(cur_m, new_m));
    const p_val = b.exp2(b.fsub(s2, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    const v_v2 = b.loadV2U32(b.loadVar(v_addr_v, tu64));
    const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
    const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
    const v_s = [4]u32{
        b.compositeExtract(tf32, v_p0, 0),
        b.compositeExtract(tf32, v_p0, 1),
        b.compositeExtract(tf32, v_p1, 0),
        b.compositeExtract(tf32, v_p1, 1),
    };
    inline for (0..4) |i| {
        b.storeVar(acc_vars[i], b.fma(b.loadVar(acc_vars[i], tf32), alpha, b.fmul(prob, v_s[i])));
    }

    b.loopContinue(lp);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(4)));
    b.loopEnd(lp);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);

    const wy_base = b.shl32(wy, b.constU32(7));
    inline for (0..4) |i| {
        const slot_acc = b.uadd(b.uadd(wy_base, b.constU32(@intCast(i * 32))), lane);
        b.storeWorkgroup(shared_acc, slot_acc, b.loadVar(acc_vars[i], tf32));
    }
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        gm = b.select(tf32, b.fGt(ls[s], b.constF32(0.0)), b.fMax(gm, ms[s]), gm);
    }

    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    var out_s: [4]u32 = undefined;
    inline for (0..4) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..4) |s| {
            const idx_s = b.uadd(b.constU32(@intCast(s * HEAD_DIM + i * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[i] = o;
    }
    var if_f16 = b.ifBegin(out_f16);
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
    b.storeV2U32(b.addr2D(out_base, row, b.constU32(q_dim), q_col, 1), b.compositeConstruct(tv2u32, &.{ p0, p1 }));
    b.elseBegin(&if_f16);
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(q_dim), q_col, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_f16);
    b.ifEnd(if_w0);

    return try b.finish();
}

// 9. Exact tf_ink2_dspark_swiglu (F32/F16 out via SWIGLU_FLAG_OUT_F16, optional fused row-interleaved gate+up via SWIGLU_FLAG_INTERLEAVED): out[i] = (g / (1 + exp(-g))) * u. Slots: 0=gate_f32 (or fused gate_up_f32), 1=up_f32, 2=out, 3=pack(count, flags). Grid=(ceil(count/256), 1, 1), local=(256, 1, 1).
pub fn buildDsparkSwiglu(a: std.mem.Allocator) ![]u32 {
    return buildSwigluFor(a, INTER_SIZE);
}

pub fn buildDflash2Swiglu(a: std.mem.Allocator) ![]u32 {
    return buildSwigluFor(a, DFLASH2_INTER_SIZE);
}

fn buildSwigluFor(a: std.mem.Allocator, comptime inter_size: u32) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();

    const gate_base = b.loadSlot(0);
    const up_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const count = b.loadSlotU32Lo(3);
    const flags = b.loadSlotU32Hi(3);
    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(SWIGLU_FLAG_OUT_F16)), b.constU32(0));
    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(SWIGLU_FLAG_INTERLEAVED)), b.constU32(0));

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const inter_c = b.constU32(inter_size);
    const row = b.udiv32(gid, inter_c);
    const gate_idx_int = b.uadd(gid, b.umul(row, inter_c));
    const up_idx_int = b.uadd(gate_idx_int, inter_c);
    const g_idx = b.select(tu32, is_interleaved, gate_idx_int, gid);
    const u_idx = b.select(tu32, is_interleaved, up_idx_int, gid);
    const u_base = b.select(tu64, is_interleaved, gate_base, up_base);

    const g = b.loadF32(b.addrF32(gate_base, g_idx));
    const u = b.loadF32(b.addrF32(u_base, u_idx));
    const silu = b.fdiv(g, b.fadd(b.constF32(1.0), b.exp(b.fneg(g))));
    const val = b.fmul(silu, u);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addrF16(out_base, gid), val);
    b.elseBegin(&if_f16);
    b.storeF32(b.addrF32(out_base, gid), val);
    b.ifEnd(if_f16);

    return try b.finish();
}

// 10. Cooperative 4-wave tf_ink2_dspark_kappa (F32 inputs, F16 rnn_kappa [4608, 768], F32 rnn_bias [768], F32 out [max_depth, 768]). Slots: 0=y_f32, 1=newest_f_f32, 2=w_kappa_f16, 3=bias_f32, 4=out_f32, 5=pack(max_depth, 0). Grid=(24, 1, 1), local=(32, 4, 1).
pub fn buildDsparkKappa(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sy = b.declareWorkgroupArray(tf32, 4 * 32);
    const shared_sf = b.declareWorkgroupArray(tf32, 4 * 32);

    const y_base = b.loadSlot(0);
    const newest_f_base = b.loadSlot(1);
    const w_kappa_base = b.loadSlot(2);
    const bias_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const max_depth = b.loadSlotU32Lo(5);

    const wg_x = b.workgroupIdX();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.uGe(wg_x, b.constU32(RNN_WIDTH / 32)));
    b.ret();
    b.ifEnd(oob);

    const ch = b.uadd(b.shl32(wg_x, b.constU32(5)), lx);
    const sh_idx = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const depth = b.uMin(tu32, max_depth, b.constU32(MAX_DRAFT_DEPTH));
    const h_c = b.constU32(HIDDEN_SIZE);
    const rnn_c = b.constU32(RNN_WIDTH);

    var sy_vars: [MAX_DRAFT_DEPTH]u32 = undefined;
    inline for (0..MAX_DRAFT_DEPTH) |r| {
        sy_vars[r] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const d_v = b.declVarInit(tu32, ly);
    const lp_y = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_y, b.uLt(d1, h_c));

    const wy = b.loadF16AsF32(b.addr2D(w_kappa_base, d1, rnn_c, ch, 1));
    inline for (0..MAX_DRAFT_DEPTH) |r| {
        const if_r = b.ifBegin(b.uLt(b.constU32(@intCast(r)), depth));
        const yv = b.loadF32(b.addr2D(y_base, b.constU32(@intCast(1 + r)), h_c, d1, 2));
        b.storeVar(sy_vars[r], b.fma(yv, wy, b.loadVar(sy_vars[r], tf32)));
        b.ifEnd(if_r);
    }

    b.loopContinue(lp_y);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4)));
    b.loopEnd(lp_y);

    const sf_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(d_v, ly);
    const lp_f = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_f, b.uLt(d2, h_c));

    const fv = b.loadF32(b.addrF32(newest_f_base, d2));
    const wf = b.loadF16AsF32(b.addr2D(w_kappa_base, b.uadd(h_c, d2), rnn_c, ch, 1));
    b.storeVar(sf_v, b.fma(fv, wf, b.loadVar(sf_v, tf32)));

    b.loopContinue(lp_f);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4)));
    b.loopEnd(lp_f);

    b.storeWorkgroup(shared_sf, sh_idx, b.loadVar(sf_v, tf32));
    b.workgroupBarrier();

    const sf_tot_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_sf0 = b.ifBegin(b.iEqual(ly, b.constU32(0)));
    var sf_sum = b.loadF32(b.addrF32(bias_base, ch));
    inline for (0..4) |w| {
        const s_idx = if (w == 0) lx else b.uadd(b.constU32(@intCast(w * 32)), lx);
        sf_sum = b.fadd(sf_sum, b.loadWorkgroup(shared_sf, s_idx));
    }
    b.storeVar(sf_tot_v, sf_sum);
    b.ifEnd(if_sf0);

    inline for (0..MAX_DRAFT_DEPTH) |r| {
        const if_w = b.ifBegin(b.uLt(b.constU32(@intCast(r)), depth));
        b.storeWorkgroup(shared_sy, sh_idx, b.loadVar(sy_vars[r], tf32));
        b.workgroupBarrier();
        const if_w0 = b.ifBegin(b.iEqual(ly, b.constU32(0)));
        var sum_r = b.loadVar(sf_tot_v, tf32);
        inline for (0..4) |w| {
            const s_idx = if (w == 0) lx else b.uadd(b.constU32(@intCast(w * 32)), lx);
            sum_r = b.fadd(sum_r, b.loadWorkgroup(shared_sy, s_idx));
        }
        b.storeF32(b.addr2D(out_base, b.constU32(@intCast(r)), rnn_c, ch, 2), sum_r);
        b.ifEnd(if_w0);
        if (r + 1 < MAX_DRAFT_DEPTH) b.workgroupBarrier();
        b.ifEnd(if_w);
    }

    return try b.finish();
}

// 11. Exact 16-WG wave32 tf_ink2_dspark_recurrent: GRU recurrence step + Markov lambda with cumulative-reach early exit. Slots: 0=state_f32, 1=kappa_step_f32, 2=rnn_rec_f16, 3=markov_w1_f16, 4=next_state_f32, 5=lambda_f32, 6=held_u32, 7=reach_f32, 8=pack(step, 0). Grid=(16, 1, 1), local=(32, 8, 1).
pub fn buildDsparkRecurrentStep(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const sh_sm = b.declareWorkgroupArray(tf32, RANK * 2);
    const sh_red = b.declareWorkgroupArray(tf32, 8 * 3 * 16);

    const reach_base = b.loadSlot(7);
    const step = b.loadSlotU32Lo(8);

    const if_step = b.ifBegin(b.uGt(step, b.constU32(0)));
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const if_skip = b.ifBegin(b.fLt(cur_reach, reach_thresh));
    b.ret();
    b.ifEnd(if_skip);
    b.ifEnd(if_step);

    const wg_x = b.workgroupIdX();
    const oob_wg = b.ifBegin(b.uGe(wg_x, b.constU32(RECURRENT_GROUPS)));
    b.ret();
    b.ifEnd(oob_wg);

    const state_base = b.loadSlot(0);
    const kappa_base = b.loadSlot(1);
    const rnn_rec_base = b.loadSlot(2);
    const markov_w1_base = b.loadSlot(3);
    const next_state_base = b.loadSlot(4);
    const lambda_base = b.loadSlot(5);
    const held_base = b.loadSlot(6);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const rank_c = b.constU32(RANK);
    const rnn_c = b.constU32(RNN_WIDTH);

    // Cooperatively load state[0..255] and markov_w1[tok, 0..255] into sh_sm[0..511].
    const tok = b.loadU32(b.addrU32(held_base, step));
    const s_tid = b.loadF32(b.addrF32(state_base, tid));
    const m_tid = b.loadF16AsF32(b.addr2D(markov_w1_base, tok, rank_c, tid, 1));
    b.storeWorkgroup(sh_sm, tid, s_tid);
    b.storeWorkgroup(sh_sm, b.uadd(rank_c, tid), m_tid);
    b.workgroupBarrier();

    const lane_c = b.and32(lx, b.constU32(15));
    const half_d = b.shr32(lx, b.constU32(4));
    const i = b.uadd(b.shl32(wg_x, b.constU32(4)), lane_c);
    const chs = [3]u32{
        i,
        b.uadd(rank_c, i),
        b.uadd(b.constU32(RANK * 2), i),
    };
    const w16 = b.uadd(b.shl32(ly, b.constU32(1)), half_d);
    const d_start = b.shl32(w16, b.constU32(5));
    const d_end = b.uadd(d_start, b.constU32(32));

    var v_vars: [3]u32 = undefined;
    inline for (0..3) |p| {
        v_vars[p] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const w_off_1 = b.constU64(@as(u64, RANK) * 2);
    const w_off_2 = b.constU64(@as(u64, RANK * 2) * 2);
    const w_off_r = b.constU64(@as(u64, RNN_WIDTH) * 2);
    const w_off_r1 = b.constU64(@as(u64, RNN_WIDTH + RANK) * 2);
    const w_off_r2 = b.constU64(@as(u64, RNN_WIDTH + RANK * 2) * 2);
    const w_row2_stride = b.constU64(@as(u64, RNN_WIDTH) * 4);
    const d_v = b.declVarInit(tu32, d_start);
    const w_ptr_v = b.declVarInit(tu64, b.addr2D(rnn_rec_base, d_start, rnn_c, i, 1));

    const lp = b.loopBegin();
    const d = b.loadVar(d_v, tu32);
    b.loopCond(lp, b.uLt(d, d_end));
    const sv0 = b.loadWorkgroup(sh_sm, d);
    const sv1 = b.loadWorkgroup(sh_sm, b.uadd(d, b.constU32(1)));
    const wp = b.loadVar(w_ptr_v, tu64);
    const w00 = b.loadF16AsF32(wp);
    const w01 = b.loadF16AsF32(b.addrOff(wp, w_off_1));
    const w02 = b.loadF16AsF32(b.addrOff(wp, w_off_2));
    const w10 = b.loadF16AsF32(b.addrOff(wp, w_off_r));
    const w11 = b.loadF16AsF32(b.addrOff(wp, w_off_r1));
    const w12 = b.loadF16AsF32(b.addrOff(wp, w_off_r2));
    b.storeVar(v_vars[0], b.fma(sv1, w10, b.fma(sv0, w00, b.loadVar(v_vars[0], tf32))));
    b.storeVar(v_vars[1], b.fma(sv1, w11, b.fma(sv0, w01, b.loadVar(v_vars[1], tf32))));
    b.storeVar(v_vars[2], b.fma(sv1, w12, b.fma(sv0, w02, b.loadVar(v_vars[2], tf32))));
    b.loopContinue(lp);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(2)));
    b.storeVar(w_ptr_v, b.addU64(b.loadVar(w_ptr_v, tu64), w_row2_stride));
    b.loopEnd(lp);

    // Fold half_d=0 and half_d=1 across wave32 lanes with all 32 lanes active.
    var v_fold: [3]u32 = undefined;
    inline for (0..3) |p| {
        const vp = b.loadVar(v_vars[p], tf32);
        v_fold[p] = b.fadd(vp, b.subgroupShuffleXor(tf32, vp, b.constU32(16)));
    }

    const if_lo = b.ifBegin(b.uLt(lx, b.constU32(16)));
    const red_w_base = b.umul(ly, b.constU32(48));
    inline for (0..3) |p| {
        const red_idx = if (p == 0)
            b.uadd(red_w_base, lane_c)
        else
            b.uadd(b.uadd(red_w_base, b.constU32(@intCast(p * 16))), lane_c);
        b.storeWorkgroup(sh_red, red_idx, v_fold[p]);
    }
    b.ifEnd(if_lo);
    b.workgroupBarrier();

    const if_out = b.ifBegin(b.logicalAnd(b.iEqual(ly, b.constU32(0)), b.uLt(lx, b.constU32(16))));
    var sums: [3]u32 = undefined;
    inline for (0..3) |p| {
        var acc = b.loadWorkgroup(sh_red, if (p == 0) lane_c else b.uadd(b.constU32(@intCast(p * 16)), lane_c));
        inline for (1..8) |w| {
            const r_idx = b.uadd(b.constU32(@intCast(w * 48 + p * 16)), lane_c);
            acc = b.fadd(acc, b.loadWorkgroup(sh_red, r_idx));
        }
        sums[p] = b.fadd(acc, b.loadF32(b.addrF32(kappa_base, chs[p])));
    }

    const gamma = emitSigmoid(&b, sums[0]);
    const cand = emitSafeTanh(&b, sums[1]);
    const keep = b.fsub(b.constF32(1.0), gamma);
    const s_i = b.loadWorkgroup(sh_sm, i);
    const next_s = b.fma(gamma, s_i, b.fmul(keep, cand));
    const lam = emitSafeTanh(&b, sums[2]);

    b.storeF32(b.addrF32(next_state_base, i), next_s);
    b.storeF32(b.addrF32(lambda_base, i), lam);
    b.ifEnd(if_out);

    return try b.finish();
}

const GroupMergeResult = struct {
    m: u32,
    l: u32,
    bv: u32,
    bi: u32,
};

fn emitMergeGroupStat(
    b: *Builder,
    am: u32,
    al: u32,
    abv: u32,
    abi: u32,
    bm: u32,
    bl: u32,
    bbv: u32,
    bbi: u32,
    sentinel: u32,
) GroupMergeResult {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const a_has = b.fGt(al, b.constF32(0.0));
    const b_has = b.fGt(bl, b.constF32(0.0));
    const both = b.logicalAnd(a_has, b_has);
    const max_ab = b.fMax(am, bm);
    const nm = b.select(tf32, both, max_ab, b.select(tf32, b_has, bm, am));
    const l_both = b.fadd(
        b.fmul(al, b.exp(b.fsub(am, max_ab))),
        b.fmul(bl, b.exp(b.fsub(bm, max_ab))),
    );
    const nl = b.select(tf32, both, l_both, b.select(tf32, b_has, bl, al));

    const b_valid = b.iNotEqual(bbi, sentinel);
    const a_empty = b.iEqual(abi, sentinel);
    const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bbv, abv), b.logicalAnd(b.fEq(bbv, abv), b.uLt(bbi, abi))));
    const b_wins = b.logicalAnd(b_valid, b_better);
    const nbv = b.select(tf32, b_wins, bbv, abv);
    const nbi = b.select(tu32, b_wins, bbi, abi);

    return .{ .m = nm, .l = nl, .bv = nbv, .bi = nbi };
}

// 12a. Persistent 320-WG register-pinned QK4_256 phi [V, 256] dot lambda [256] + beta + base_step + softcap(30) + strided online softmax/argmax stat [m, l, best_v, best_id] with cumulative-reach early exit. Slots: 0=base_step_f32, 1=phi_qk4_256, 2=beta_f32, 3=lambda_f32, 4=stats_buf_f32, 5=reach_f32, 6=pack(vocab_count, step). Grid=(320, 1, 1), local=(32, 8, 1).
pub fn buildDsparkLogitsArgmaxStage0(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, LOGITS_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const shared_lam = b.declareWorkgroupArray(tf32, RANK);
    const shared_m = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_l = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_v = b.declareWorkgroupArray(tf32, LOGITS_ROWS_PER_WG);
    const shared_id = b.declareWorkgroupArray(tu32, LOGITS_ROWS_PER_WG);

    const reach_base = b.loadSlot(5);
    const step = b.loadSlotU32Hi(6);

    const if_step = b.ifBegin(b.uGt(step, b.constU32(0)));
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const if_skip = b.ifBegin(b.fLt(cur_reach, reach_thresh));
    b.ret();
    b.ifEnd(if_skip);
    b.ifEnd(if_step);

    const wg_x = b.workgroupIdX();
    const oob_wg = b.ifBegin(b.uGe(wg_x, b.constU32(LOGITS_STAGE0_GROUPS)));
    b.ret();
    b.ifEnd(oob_wg);

    const base_step_base = b.loadSlot(0);
    const phi_base = b.loadSlot(1);
    const beta_base = b.loadSlot(2);
    const lambda_base = b.loadSlot(3);
    const stats_buf_base = b.loadSlot(4);
    const vocab_count = b.loadSlotU32Lo(6);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const tid = b.uadd(b.shl32(wy, b.constU32(5)), lane);

    // Cooperatively load lambda[0..255] once into LDS, then pin each lane's 8 floats and sum sx in VGPRs.
    b.storeWorkgroup(shared_lam, tid, b.loadF32(b.addrF32(lambda_base, tid)));
    b.workgroupBarrier();

    const k0 = b.shl32(lane, b.constU32(3));
    var x0_arr: [4]u32 = undefined;
    var x1_arr: [4]u32 = undefined;
    inline for (0..4) |ci| {
        const idx0 = if (ci == 0) k0 else b.uadd(k0, b.constU32(@intCast(ci)));
        const idx1 = b.uadd(k0, b.constU32(@intCast(ci + 4)));
        x0_arr[ci] = b.loadWorkgroup(shared_lam, idx0);
        x1_arr[ci] = b.loadWorkgroup(shared_lam, idx1);
    }
    const x0_v4 = b.compositeConstruct(tv4f32, &x0_arr);
    const x1_v4 = b.compositeConstruct(tv4f32, &x1_arr);
    const sx = b.fadd(sumV4(&b, x0_v4), sumV4(&b, x1_v4));

    const hdr_off = b.shl32(b.shr32(lane, b.constU32(3)), b.constU32(2));
    const pay_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2)));
    const v_stride_u32: u32 = LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG;
    const v_stride = b.constU32(v_stride_u32);
    const tile_stride = b.constU64(@as(u64, v_stride_u32) * @as(u64, QK4_256_TILE_BYTES));
    const sentinel = b.constU32(0xFFFFFFFF);
    const neg_max = b.constF32(-3.4028234e38);
    const cap_c = b.constF32(LOGIT_CAP_F32);

    const v0 = b.uadd(b.shl32(wg_x, b.constU32(3)), wy);
    const v_var = b.declVarInit(tu32, v0);
    const tile_var = b.declVarInit(tu64, b.addrOff(phi_base, b.mulU64(b.u32ToU64(v0), b.constU64(QK4_256_TILE_BYTES))));
    const m_v = b.declVarInit(tf32, neg_max);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const bv_v = b.declVarInit(tf32, neg_max);
    const bi_v = b.declVarInit(tu32, sentinel);

    const lp = b.loopBegin();
    const v = b.loadVar(v_var, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(v, vocab_count));

    const cur_tile = b.loadVar(tile_var, tu64);
    const sb = b.unpackF16Pair(b.loadU32(b.addrOffU32(cur_tile, hdr_off)));
    const word = b.loadU32(b.addrOffU32(cur_tile, pay_off));
    const dq = dotQ4WordOnly(&b, word, x0_v4, x1_v4, b.constF32(0.0));
    const lane_dot = b.fma(b.compositeExtract(tf32, sb, 0), dq, b.fmul(b.compositeExtract(tf32, sb, 1), sx));
    const dot_val = reduceWave32(&b, lane_dot);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const beta_val = b.loadF32(b.addrF32(beta_base, v));
    const base_val = b.loadF32(b.addrF32(base_step_base, v));
    const raw_logit = b.fadd(base_val, b.fadd(beta_val, dot_val));
    const capped = b.fmul(cap_c, emitSafeTanh(&b, b.fdiv(raw_logit, cap_c)));
    const raw_abs = b.and32(b.bitcast(tu32, raw_logit), b.constU32(0x7FFFFFFF));
    const not_nan = b.uLe(raw_abs, b.constU32(0x7F800000));
    const cap_fin = b.iNotEqual(b.and32(b.bitcast(tu32, capped), b.constU32(0x7F800000)), b.constU32(0x7F800000));
    const valid = b.logicalAnd(not_nan, cap_fin);

    const if_valid = b.ifBegin(valid);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    const cur_bv = b.loadVar(bv_v, tf32);
    const cur_bi = b.loadVar(bi_v, tu32);

    const has_prev = b.fGt(cur_l, b.constF32(0.0));
    const new_m = b.select(tf32, has_prev, b.fMax(cur_m, capped), capped);
    const merged_l = b.fma(cur_l, b.exp(b.fsub(cur_m, new_m)), b.exp(b.fsub(capped, new_m)));
    const new_l = b.select(tf32, has_prev, merged_l, b.constF32(1.0));
    const b_empty = b.iEqual(cur_bi, sentinel);
    const c_wins = b.logicalOr(b_empty, b.logicalOr(b.fGt(capped, cur_bv), b.logicalAnd(b.fEq(capped, cur_bv), b.uLt(v, cur_bi))));

    b.storeVar(m_v, new_m);
    b.storeVar(l_v, new_l);
    b.storeVar(bv_v, b.select(tf32, c_wins, capped, cur_bv));
    b.storeVar(bi_v, b.select(tu32, c_wins, v, cur_bi));
    b.ifEnd(if_valid);
    b.ifEnd(if_l0);

    b.loopContinue(lp);
    b.storeVar(v_var, b.uadd(b.loadVar(v_var, tu32), v_stride));
    b.storeVar(tile_var, b.addU64(b.loadVar(tile_var, tu64), tile_stride));
    b.loopEnd(lp);

    const if_st = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.storeWorkgroup(shared_v, wy, b.loadVar(bv_v, tf32));
    b.storeWorkgroup(shared_id, wy, b.loadVar(bi_v, tu32));
    b.ifEnd(if_st);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(tid, b.constU32(0)));
    var gm = b.loadWorkgroup(shared_m, b.constU32(0));
    var gl = b.loadWorkgroup(shared_l, b.constU32(0));
    var gbv = b.loadWorkgroup(shared_v, b.constU32(0));
    var gbi = b.loadWorkgroup(shared_id, b.constU32(0));
    inline for (1..LOGITS_ROWS_PER_WG) |k| {
        const idx = b.constU32(@intCast(k));
        const merged = emitMergeGroupStat(
            &b,
            gm,
            gl,
            gbv,
            gbi,
            b.loadWorkgroup(shared_m, idx),
            b.loadWorkgroup(shared_l, idx),
            b.loadWorkgroup(shared_v, idx),
            b.loadWorkgroup(shared_id, idx),
            sentinel,
        );
        gm = merged.m;
        gl = merged.l;
        gbv = merged.bv;
        gbi = merged.bi;
    }

    const stat_v4 = b.compositeConstruct(tv4u32, &.{
        b.bitcast(tu32, gm),
        b.bitcast(tu32, gl),
        b.bitcast(tu32, gbv),
        gbi,
    });
    b.storeV4U32(b.addrV4(stats_buf_base, wg_x), stat_v4);
    b.ifEnd(if_t0);

    return try b.finish();
}

// 12b. Final single-WG online softmax + argmax reduction over Stage 0 16B stats -> writes held_u32[step + 1] (optionally remapped via hot_ids_u32), probs_f32[step], and updates reach_f32[0] with cumulative-reach early exit. Slots: 0=stats_buf_f32, 1=held_u32, 2=probs_f32, 3=reach_f32, 4=pack(num_groups, step), 5=hot_ids_u32. Grid=(1, 1, 1), local=(256, 1, 1).
pub fn buildDsparkLogitsArgmaxStage1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_m = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_l = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_v = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_id = b.declareWorkgroupArray(tu32, VEC_WG_SIZE);

    const stats_buf_base = b.loadSlot(0);
    const held_base = b.loadSlot(1);
    const probs_base = b.loadSlot(2);
    const reach_base = b.loadSlot(3);
    const num_groups = b.loadSlotU32Lo(4);
    const step = b.loadSlotU32Hi(4);
    const hot_ids_base = b.loadSlot(5);

    const lid = b.localIdX();
    const cur_reach = b.loadF32(reach_base);
    const reach_thresh = b.loadF32(b.addrF32(reach_base, b.constU32(1)));
    const skip_cond = b.logicalAnd(
        b.uGt(step, b.constU32(0)),
        b.fLt(cur_reach, reach_thresh),
    );
    const if_skip = b.ifBegin(skip_cond);
    const if_skip_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeU32(b.addrU32(held_base, b.uadd(step, b.constU32(1))), b.constU32(0));
    b.storeF32(b.addrF32(probs_base, step), b.constF32(0.0));
    b.ifEnd(if_skip_t0);
    b.ret();
    b.ifEnd(if_skip);
    const neg_max = b.constF32(-3.4028234e38);
    const sentinel = b.constU32(0xFFFFFFFF);
    const m_v = b.declVarInit(tf32, neg_max);
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const g_v = b.declVarInit(tu32, lid);

    const lp = b.loopBegin();
    const g = b.loadVar(g_v, tu32);
    b.loopCond(lp, b.uLt(g, num_groups));
    const st = b.loadV4U32(b.addrV4(stats_buf_base, g));
    const gm = b.bitcast(tf32, b.compositeExtract(tu32, st, 0));
    const gl = b.bitcast(tf32, b.compositeExtract(tu32, st, 1));
    const gbv = b.bitcast(tf32, b.compositeExtract(tu32, st, 2));
    const gbi = b.compositeExtract(tu32, st, 3);
    const merged = emitMergeGroupStat(
        &b,
        b.loadVar(m_v, tf32),
        b.loadVar(l_v, tf32),
        b.loadVar(best_v, tf32),
        b.loadVar(best_i, tu32),
        gm,
        gl,
        gbv,
        gbi,
        sentinel,
    );
    b.storeVar(m_v, merged.m);
    b.storeVar(l_v, merged.l);
    b.storeVar(best_v, merged.bv);
    b.storeVar(best_i, merged.bi);
    b.loopContinue(lp);
    b.storeVar(g_v, b.uadd(b.loadVar(g_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp);

    b.storeWorkgroup(shared_m, lid, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, lid, b.loadVar(l_v, tf32));
    b.storeWorkgroup(shared_v, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(shared_id, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const res = emitMergeGroupStat(
            &b,
            b.loadWorkgroup(shared_m, lid),
            b.loadWorkgroup(shared_l, lid),
            b.loadWorkgroup(shared_v, lid),
            b.loadWorkgroup(shared_id, lid),
            b.loadWorkgroup(shared_m, other),
            b.loadWorkgroup(shared_l, other),
            b.loadWorkgroup(shared_v, other),
            b.loadWorkgroup(shared_id, other),
            sentinel,
        );
        b.storeWorkgroup(shared_m, lid, res.m);
        b.storeWorkgroup(shared_l, lid, res.l);
        b.storeWorkgroup(shared_v, lid, res.bv);
        b.storeWorkgroup(shared_id, lid, res.bi);
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const fm = b.loadWorkgroup(shared_m, b.constU32(0));
    const fl = b.loadWorkgroup(shared_l, b.constU32(0));
    const fbv = b.loadWorkgroup(shared_v, b.constU32(0));
    const winner = b.loadWorkgroup(shared_id, b.constU32(0));
    const has_winner = b.iNotEqual(winner, sentinel);
    const final_id = b.select(tu32, has_winner, winner, b.constU32(0));
    const mapped_var = b.declVarInit(tu32, final_id);
    const if_map = b.ifBegin(b.logicalAnd(has_winner, b.iNotEqual(hot_ids_base, b.constU64(0))));
    b.storeVar(mapped_var, b.loadU32(b.addrU32(hot_ids_base, final_id)));
    b.ifEnd(if_map);
    b.storeU32(b.addrU32(held_base, b.uadd(step, b.constU32(1))), b.loadVar(mapped_var, tu32));

    const prob_ok = b.logicalAnd(has_winner, b.fGt(fl, b.constF32(0.0)));
    const safe_l = b.select(tf32, prob_ok, fl, b.constF32(1.0));
    const raw_prob = b.fdiv(b.exp(b.fsub(fbv, fm)), safe_l);
    const clamped_prob = b.fClamp(raw_prob, b.constF32(0.0), b.constF32(1.0));
    const prob_out = b.select(tf32, prob_ok, clamped_prob, b.constF32(0.0));
    b.storeF32(b.addrF32(probs_base, step), prob_out);
    const prev_reach = b.select(tf32, b.iEqual(step, b.constU32(0)), b.constF32(1.0), cur_reach);
    b.storeF32(reach_base, b.fmul(prev_reach, prob_out));
    b.ifEnd(if_t0);

    return try b.finish();
}

// 13. Zero-upload draft prep: zeroes state_f32[0..255], writes anchor_tok into tok_id_u32[0] and held_u32[0], initializes reach_f32[0] = 1.0 and reach_f32[1] = dynamic threshold (or 0.05 if hi == 0). Slots: 0=tok_id_u32, 1=held_u32, 2=state_f32, 3=reach_f32, 4=pack(anchor_tok, reach_thresh_bits). Grid=(1, 1, 1), local=(256, 1, 1).
pub fn buildDsparkPrepDraft(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, RANK, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const tok_id_base = b.loadSlot(0);
    const held_base = b.loadSlot(1);
    const state_base = b.loadSlot(2);
    const reach_base = b.loadSlot(3);
    const anchor_tok = b.loadSlotU32Lo(4);
    const thresh_bits = b.loadSlotU32Hi(4);

    const lid = b.localIdX();
    b.storeF32(b.addrF32(state_base, lid), b.constF32(0.0));

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeU32(tok_id_base, anchor_tok);
    b.storeU32(held_base, anchor_tok);
    b.storeF32(reach_base, b.constF32(1.0));
    const dyn_thresh = b.select(
        tf32,
        b.iNotEqual(thresh_bits, b.constU32(0)),
        b.bitcast(tf32, thresh_bits),
        b.constF32(REACH_EARLY_EXIT_THRESH_F32),
    );
    b.storeF32(b.addrF32(reach_base, b.constU32(1)), dyn_thresh);
    b.ifEnd(if_t0);

    return try b.finish();
}

// Offline SPIR-V structural, LocalSize, push-constant slot count, and LDS budget validator.
fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_local: [3]u32, expect_slots: u32) !void {
    try spv.validateModule(words);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    var lds_bytes: u64 = 0;
    var found_local: ?[3]u32 = null;
    var push_var_id: u32 = 0;
    var used_slots: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.execution_mode => {
                if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                    found_local = .{ inst[3], inst[4], inst[5] };
                }
            },
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
            },
            spv.Op.constant => {
                if (wc == 4) const_u32[inst[2]] = inst[3];
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    const pt = ptr_pointee[inst[1]];
                    lds_bytes += type_size[pt];
                } else if (inst[3] == spv.StorageClass.push_constant) {
                    push_var_id = inst[2];
                }
            },
            spv.Op.access_chain => {
                if (wc == 6 and push_var_id != 0 and inst[3] == push_var_id) {
                    const slot_idx = const_u32[inst[5]];
                    if (slot_idx >= 16) return error.SlotOutOfRange;
                    used_slots |= @as(u32, 1) << @intCast(slot_idx);
                }
            },
            else => {},
        }
        pos += wc;
    }

    if (lds_bytes > 32768) return error.LdsExceeds32KiB;
    const got_local = found_local orelse return error.MissingLocalSize;
    try std.testing.expectEqual(expect_local, got_local);
    const expected_mask: u32 = (@as(u32, 1) << @intCast(expect_slots)) - 1;
    try std.testing.expectEqual(expected_mask, used_slots);
}

const c_io = struct {
    const FILE = anyopaque;
    extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
    extern "c" fn fclose(stream: *FILE) c_int;
    extern "c" fn remove(path: [*:0]const u8) c_int;
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
    extern "c" fn system(command: [*:0]const u8) c_int;
};

fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_dspark_{s}.spv", .{name}, 0);
    defer {
        _ = c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }

    const fp = c_io.fopen(spv_path.ptr, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;

    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}

test "validate all 14 dspark spirv modules structurally and with khronos spirv-val" {
    const a = std.testing.allocator;
    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);

    const specs = .{
        .{ "capture_tap", buildDsparkCaptureTap, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "conv_rollback", buildDsparkConvRollback, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "fuse_taps", buildDsparkFuseTaps, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "context_kv", buildDsparkContextKv, [3]u32{ 128, 1, 1 }, @as(u32, 7) },
        .{ "init_rows", buildDsparkInitRows, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "residual_norm", buildDsparkResidualNorm, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "block_qkv", buildDsparkBlockQkv, [3]u32{ 128, 1, 1 }, @as(u32, 9) },
        .{ "attention", buildDsparkAttention, [3]u32{ 32, 4, 1 }, @as(u32, 8) },
        .{ "swiglu", buildDsparkSwiglu, [3]u32{ 256, 1, 1 }, @as(u32, 4) },
        .{ "kappa", buildDsparkKappa, [3]u32{ 32, 4, 1 }, @as(u32, 6) },
        .{ "recurrent_step", buildDsparkRecurrentStep, [3]u32{ 32, 8, 1 }, @as(u32, 9) },
        .{ "logits_argmax_stage0", buildDsparkLogitsArgmaxStage0, [3]u32{ 32, 8, 1 }, @as(u32, 7) },
        .{ "logits_argmax_stage1", buildDsparkLogitsArgmaxStage1, [3]u32{ 256, 1, 1 }, @as(u32, 6) },
        .{ "prep_draft", buildDsparkPrepDraft, [3]u32{ 256, 1, 1 }, @as(u32, 5) },
    };

    var validated_count: usize = 0;
    inline for (specs) |spec| {
        const words = try spec[1](a);
        defer a.free(words);
        try validateDeepModule(a, words, spec[2], spec[3]);
        if (tool) |t| {
            try validateWithKhronosSpirvVal(a, t, spec[0], words);
            validated_count += 1;
        }
    }
    if (tool != null) try std.testing.expectEqual(@as(usize, 14), validated_count);
}

test "dspark constants and layout math match reference" {
    try std.testing.expectEqual(@as(u32, 6656), KV_DIM + KV_DIM + HIDDEN_SIZE + HIDDEN_SIZE);
    try std.testing.expectEqual(@as(u32, 19968), 3 * CONV_VISIT_SITE_COLS);
    try std.testing.expectEqual(@as(u32, 1248), ceilDiv(NUM_VISITS * CONV_VISIT_SITE_COLS, VEC_WG_SIZE));
    try std.testing.expectEqual(@as(u32, 9), HIDDEN_SIZE / VEC_WG_SIZE);
    try std.testing.expectEqual(@as(u32, 24), RNN_WIDTH / 32);
    try std.testing.expectEqual(@as(u32, 0), HIDDEN_SIZE % 4);
    try std.testing.expectEqual(@as(u32, 25008), ceilDiv(UNPADDED_VOCAB, LOGITS_ROWS_PER_WG));
    try std.testing.expectEqual(@as(u32, 320), LOGITS_STAGE0_GROUPS);
    try std.testing.expectEqual(@as(u32, 2560), LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 16), RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 16), RANK / RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 0), RANK % RECURRENT_GROUPS);
    try std.testing.expectEqual(@as(u32, 0x3db504f3), @as(u32, @bitCast(ATTN_SCALE_F32)));
    try std.testing.expectEqual(@as(u32, 1), RESID_NORM_FLAG_INIT);
    try std.testing.expectEqual(@as(u32, 2), RESID_NORM_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), BLOCK_QKV_FLAG_INTERLEAVED);
    try std.testing.expectEqual(@as(u32, 1), ATTN_FLAG_LOCAL);
    try std.testing.expectEqual(@as(u32, 2), ATTN_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 1), SWIGLU_FLAG_OUT_F16);
    try std.testing.expectEqual(@as(u32, 2), SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), FUSE_TAPS_OUT_F16_BIT);
    try std.testing.expectEqual(@as(u32, 5120), Q_DIM + 2 * KV_DIM);
    try std.testing.expectEqual(@as(u32, 18432), 2 * INTER_SIZE);

    // Verify rotate-half RoPE partner mapping and conv rollback site boundaries.
    for (0..HEAD_DIM) |d| {
        const expected: u32 = if (d < 64) @intCast(d + 64) else @intCast(d - 64);
        try std.testing.expectEqual(expected, @as(u32, @intCast(d)) ^ 64);
    }
    const site_offs = [_]u32{ 0, 1024, 2048, 4352 };
    const site_cs = [_]u32{ 1024, 1024, 2304, 2304 };
    for (0..CONV_VISIT_SITE_COLS) |col_u| {
        const col: u32 = @intCast(col_u);
        const site: usize = if (col < 1024) 0 else if (col < 2048) 1 else if (col < 4352) 2 else 3;
        const off = if (col < 1024) @as(u32, 0) else if (col < 2048) @as(u32, 1024) else if (col < 4352) @as(u32, 2048) else @as(u32, 4352);
        const sc = if (col < 2048) KV_DIM else HIDDEN_SIZE;
        try std.testing.expectEqual(site_offs[site], off);
        try std.testing.expectEqual(site_cs[site], sc);
        try std.testing.expect(col - off < sc);
    }
}

test "online group softmax stat merge matches reference top-1 probability and tie-break" {
    const logits = [_]f32{ 1.0, 2.5, -1.0, 2.5, 0.0, -3.0, 0.5, 1.25, 2.5, -0.5, 1.5 };
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;

    const GroupStat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    var groups: [3]GroupStat = undefined;
    for (0..2) |g| {
        var bv: f32 = neg_max;
        var bi: u32 = sentinel;
        for (0..LOGITS_ROWS_PER_WG) |k| {
            const v = g * LOGITS_ROWS_PER_WG + k;
            if (v >= logits.len) continue;
            const lv = logits[v];
            if (bi == sentinel or lv > bv or (lv == bv and @as(u32, @intCast(v)) < bi)) {
                bv = lv;
                bi = @intCast(v);
            }
        }
        var gl: f32 = 0.0;
        for (0..LOGITS_ROWS_PER_WG) |k| {
            const v = g * LOGITS_ROWS_PER_WG + k;
            if (v >= logits.len) continue;
            gl += @exp(logits[v] - bv);
        }
        groups[g] = .{ .m = bv, .l = gl, .bv = bv, .bi = bi };
    }
    groups[2] = .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };

    var acc = GroupStat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
    for (groups) |st| {
        const a_has = acc.l > 0.0;
        const b_has = st.l > 0.0;
        const both = a_has and b_has;
        const max_ab = @max(acc.m, st.m);
        const nm = if (both) max_ab else if (b_has) st.m else acc.m;
        const nl = if (both) acc.l * @exp(acc.m - max_ab) + st.l * @exp(st.m - max_ab) else if (b_has) st.l else acc.l;
        const b_wins = (st.bi != sentinel) and (acc.bi == sentinel or st.bv > acc.bv or (st.bv == acc.bv and st.bi < acc.bi));
        acc = .{
            .m = nm,
            .l = nl,
            .bv = if (b_wins) st.bv else acc.bv,
            .bi = if (b_wins) st.bi else acc.bi,
        };
    }

    var ref_max: f64 = -std.math.inf(f64);
    for (logits) |x| ref_max = @max(ref_max, @as(f64, x));
    var ref_sum: f64 = 0.0;
    for (logits) |x| ref_sum += @exp(@as(f64, x) - ref_max);
    const ref_prob: f32 = @floatCast(1.0 / ref_sum);
    const got_prob = std.math.clamp(@exp(acc.bv - acc.m) / acc.l, @as(f32, 0.0), @as(f32, 1.0));

    try std.testing.expectEqual(@as(u32, 1), acc.bi);
    try std.testing.expectApproxEqAbs(ref_prob, got_prob, 1e-6);
}

test "dspark cumulative-reach early exit spirv contract and markov simulation" {
    const a = std.testing.allocator;
    const thresh_bits: u32 = @bitCast(REACH_EARLY_EXIT_THRESH_F32);
    const one_bits: u32 = @bitCast(@as(f32, 1.0));
    try std.testing.expectEqual(@as(f32, 0.05), REACH_EARLY_EXIT_THRESH_F32);

    const inspect = struct {
        fn hasConst(words: []const u32, bits: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == bits) return true;
                pos += wc;
            }
            return false;
        }
        fn hasOp(words: []const u32, target: u16) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == target) return true;
                pos += wc;
            }
            return false;
        }
    };

    const prep_words = try buildDsparkPrepDraft(a);
    defer a.free(prep_words);
    try std.testing.expect(inspect.hasConst(prep_words, one_bits));
    try std.testing.expect(inspect.hasConst(prep_words, thresh_bits));
    try std.testing.expect(inspect.hasOp(prep_words, spv.Op.bitcast));
    try std.testing.expect(inspect.hasOp(prep_words, spv.Op.select));

    const early_builders = .{
        buildDsparkRecurrentStep,
        buildDsparkLogitsArgmaxStage0,
        buildDsparkLogitsArgmaxStage1,
    };
    inline for (early_builders) |buildFn| {
        const words = try buildFn(a);
        defer a.free(words);
        try std.testing.expect(!inspect.hasConst(words, thresh_bits));
        try std.testing.expect(inspect.hasOp(words, spv.Op.u_greater_than));
        try std.testing.expect(inspect.hasOp(words, spv.Op.f_ord_less_than));
    }

    const sim = struct {
        const Out = struct {
            held: [MAX_DRAFT_DEPTH + 1]u32,
            probs: [MAX_DRAFT_DEPTH]f32,
            reach: f32,
            executed_steps: u32,
        };
        fn run(anchor: u32, step_toks: [MAX_DRAFT_DEPTH]u32, step_probs: [MAX_DRAFT_DEPTH]f32, init_reach: f32) Out {
            var out = Out{
                .held = @splat(0xDEAD),
                .probs = @splat(-1.0),
                .reach = init_reach,
                .executed_steps = 0,
            };
            out.held[0] = anchor;
            for (0..MAX_DRAFT_DEPTH) |s| {
                const cur_reach = out.reach;
                if (s > 0 and cur_reach < REACH_EARLY_EXIT_THRESH_F32) {
                    out.held[s + 1] = 0;
                    out.probs[s] = 0.0;
                    continue;
                }
                out.executed_steps += 1;
                out.held[s + 1] = step_toks[s];
                out.probs[s] = step_probs[s];
                const prev_reach = if (s == 0) @as(f32, 1.0) else cur_reach;
                out.reach = prev_reach * step_probs[s];
            }
            return out;
        }
    };

    const toks = [MAX_DRAFT_DEPTH]u32{ 11, 22, 33, 44, 55, 66, 77 };

    const hi = sim.run(9, toks, .{ 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8 }, 1.0);
    try std.testing.expectEqual(@as(u32, 7), hi.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 33, 44, 55, 66, 77 }, &hi.held);

    const low0 = sim.run(9, toks, .{ 0.04, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 }, 0.0);
    try std.testing.expectEqual(@as(u32, 1), low0.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 0, 0, 0, 0, 0, 0 }, &low0.held);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), low0.probs[0], 1e-6);
    for (1..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), low0.probs[s]);

    const mid = sim.run(9, toks, .{ 0.4, 0.3, 0.3, 0.9, 0.9, 0.9, 0.9 }, 1.0);
    try std.testing.expectEqual(@as(u32, 3), mid.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 33, 0, 0, 0, 0 }, &mid.held);
    try std.testing.expectApproxEqAbs(@as(f32, 0.036), mid.reach, 1e-6);
    for (3..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), mid.probs[s]);

    const edge = sim.run(9, toks, .{ 0.05, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9 }, 1.0);
    try std.testing.expectEqual(@as(u32, 2), edge.executed_steps);
    try std.testing.expectEqualSlices(u32, &.{ 9, 11, 22, 0, 0, 0, 0, 0 }, &edge.held);
}

test "persistent 320-wg stage0 spirv lds barriers dont-unroll and zero loop lds" {
    const a = std.testing.allocator;
    const words = try buildDsparkLogitsArgmaxStage0(a);
    defer a.free(words);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const is_wg_ptr = try a.alloc(bool, bound);
    defer a.free(is_wg_ptr);
    @memset(is_wg_ptr, false);

    var lds_bytes: u64 = 0;
    var total_barriers: u32 = 0;
    var dont_unroll_loops: u32 = 0;
    var loop_merge_lbl: u32 = 0;
    var in_vocab_loop = false;
    var loop_barriers: u32 = 0;
    var loop_lds_loads: u32 = 0;
    var has_320 = false;
    var has_2560 = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
                if (inst[2] == spv.StorageClass.workgroup) is_wg_ptr[inst[1]] = true;
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                    if (inst[3] == LOGITS_STAGE0_GROUPS) has_320 = true;
                    if (inst[3] == LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG) has_2560 = true;
                }
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    lds_bytes += type_size[ptr_pointee[inst[1]]];
                    is_wg_ptr[inst[2]] = true;
                }
            },
            spv.Op.access_chain => {
                if (wc >= 4 and is_wg_ptr[inst[1]]) is_wg_ptr[inst[2]] = true;
            },
            spv.Op.loop_merge => {
                if (wc >= 4 and (inst[3] & 0x2) != 0) {
                    dont_unroll_loops += 1;
                    loop_merge_lbl = inst[1];
                    in_vocab_loop = true;
                }
            },
            spv.Op.label => {
                if (in_vocab_loop and inst[1] == loop_merge_lbl) in_vocab_loop = false;
            },
            spv.Op.control_barrier => {
                total_barriers += 1;
                if (in_vocab_loop) loop_barriers += 1;
            },
            spv.Op.load => {
                if (in_vocab_loop and wc >= 4 and is_wg_ptr[inst[3]]) loop_lds_loads += 1;
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expectEqual(@as(u64, 1152), lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), total_barriers);
    try std.testing.expectEqual(@as(u32, 1), dont_unroll_loops);
    try std.testing.expectEqual(@as(u32, 0), loop_barriers);
    try std.testing.expectEqual(@as(u32, 0), loop_lds_loads);
    try std.testing.expect(has_320);
    try std.testing.expect(has_2560);
}

test "persistent 320-wg strided stage0 and stage1 online softmax argmax tie-break parity" {
    const a = std.testing.allocator;
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;
    const Stat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    const Out = struct { id: u32, prob: f32 };

    const sim = struct {
        fn mergeStat(x: Stat, y: Stat) Stat {
            const a_has = x.l > 0.0;
            const b_has = y.l > 0.0;
            const both = a_has and b_has;
            const max_ab = @max(x.m, y.m);
            const nm = if (both) max_ab else if (b_has) y.m else x.m;
            const nl = if (both)
                x.l * @exp(x.m - max_ab) + y.l * @exp(y.m - max_ab)
            else if (b_has)
                y.l
            else
                x.l;
            const b_wins = (y.bi != sentinel) and (x.bi == sentinel or y.bv > x.bv or (y.bv == x.bv and y.bi < x.bi));
            return .{
                .m = nm,
                .l = nl,
                .bv = if (b_wins) y.bv else x.bv,
                .bi = if (b_wins) y.bi else x.bi,
            };
        }

        fn runStage0And1(raw_logits: []const f32, visit_counts: ?[]u32) Out {
            const vocab_count: u32 = @intCast(raw_logits.len);
            const v_stride: u32 = LOGITS_STAGE0_GROUPS * LOGITS_ROWS_PER_WG;
            var stats_buf: [LOGITS_STAGE0_GROUPS]Stat = undefined;

            for (0..LOGITS_STAGE0_GROUPS) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                var wave_stats: [LOGITS_ROWS_PER_WG]Stat = undefined;
                for (0..LOGITS_ROWS_PER_WG) |wy_u| {
                    const wy: u32 = @intCast(wy_u);
                    var st = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                    var v: u32 = wg_x * LOGITS_ROWS_PER_WG + wy;
                    while (v < vocab_count) : (v += v_stride) {
                        if (visit_counts) |vc| vc[v] += 1;
                        const raw = raw_logits[v];
                        const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                        const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                        const raw_bits: u32 = @bitCast(raw);
                        const cap_bits: u32 = @bitCast(capped);
                        const not_nan = (raw_bits & 0x7FFFFFFF) <= 0x7F800000;
                        const cap_fin = (cap_bits & 0x7F800000) != 0x7F800000;
                        if (not_nan and cap_fin) {
                            const has_prev = st.l > 0.0;
                            const new_m = if (has_prev) @max(st.m, capped) else capped;
                            const new_l = if (has_prev)
                                @mulAdd(f32, st.l, @exp(st.m - new_m), @exp(capped - new_m))
                            else
                                1.0;
                            const c_wins = (st.bi == sentinel) or (capped > st.bv) or (capped == st.bv and v < st.bi);
                            st.m = new_m;
                            st.l = new_l;
                            if (c_wins) {
                                st.bv = capped;
                                st.bi = v;
                            }
                        }
                    }
                    wave_stats[wy_u] = st;
                }
                var acc = wave_stats[0];
                for (1..LOGITS_ROWS_PER_WG) |k| acc = mergeStat(acc, wave_stats[k]);
                stats_buf[wg_u] = acc;
            }

            // Mirror Stage 1 256-thread strided accumulation + tree reduction over 320 stats.
            var sh: [VEC_WG_SIZE]Stat = undefined;
            for (0..VEC_WG_SIZE) |lid| {
                var acc = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                var g: usize = lid;
                while (g < LOGITS_STAGE0_GROUPS) : (g += VEC_WG_SIZE) {
                    acc = mergeStat(acc, stats_buf[g]);
                }
                sh[lid] = acc;
            }
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                for (0..stride) |lid| {
                    sh[lid] = mergeStat(sh[lid], sh[lid + stride]);
                }
            }
            const fin = sh[0];
            const has_winner = fin.bi != sentinel;
            const final_id: u32 = if (has_winner) fin.bi else 0;
            const prob_ok = has_winner and fin.l > 0.0;
            const prob_out: f32 = if (prob_ok)
                std.math.clamp(@exp(fin.bv - fin.m) / fin.l, @as(f32, 0.0), @as(f32, 1.0))
            else
                0.0;
            return .{ .id = final_id, .prob = prob_out };
        }

        fn runRefF64(raw_logits: []const f32) Out {
            var best_v: f32 = neg_max;
            var best_i: u32 = sentinel;
            var max_d: f64 = -std.math.inf(f64);
            var valid_n: usize = 0;
            for (raw_logits, 0..) |raw, idx| {
                const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                const raw_bits: u32 = @bitCast(raw);
                const cap_bits: u32 = @bitCast(capped);
                if ((raw_bits & 0x7FFFFFFF) <= 0x7F800000 and (cap_bits & 0x7F800000) != 0x7F800000) {
                    valid_n += 1;
                    max_d = @max(max_d, @as(f64, capped));
                    const id: u32 = @intCast(idx);
                    if (best_i == sentinel or capped > best_v or (capped == best_v and id < best_i)) {
                        best_v = capped;
                        best_i = id;
                    }
                }
            }
            if (valid_n == 0) return .{ .id = 0, .prob = 0.0 };
            var sum_d: f64 = 0.0;
            for (raw_logits) |raw| {
                const clamped = std.math.clamp(raw / LOGIT_CAP_F32, @as(f32, -15.0), @as(f32, 15.0));
                const capped = LOGIT_CAP_F32 * std.math.tanh(clamped);
                const raw_bits: u32 = @bitCast(raw);
                const cap_bits: u32 = @bitCast(capped);
                if ((raw_bits & 0x7FFFFFFF) <= 0x7F800000 and (cap_bits & 0x7F800000) != 0x7F800000) {
                    sum_d += @exp(@as(f64, capped) - max_d);
                }
            }
            return .{ .id = best_i, .prob = @floatCast(@exp(@as(f64, best_v) - max_d) / sum_d) };
        }
    };

    // Edge cases: empty vocab, tiny vocab (< 2560), exact 2560, 2561, and all-NaN vocab.
    const empty_out = sim.runStage0And1(&.{}, null);
    try std.testing.expectEqual(@as(u32, 0), empty_out.id);
    try std.testing.expectEqual(@as(f32, 0.0), empty_out.prob);

    const tiny = [_]f32{ 1.0, 2.5, -1.0, 2.5, 0.0, -3.0, 0.5, 1.25, 2.5, -0.5, 1.5 };
    const tiny_got = sim.runStage0And1(&tiny, null);
    const tiny_ref = sim.runRefF64(&tiny);
    try std.testing.expectEqual(@as(u32, 1), tiny_got.id);
    try std.testing.expectEqual(tiny_ref.id, tiny_got.id);
    try std.testing.expectApproxEqAbs(tiny_ref.prob, tiny_got.prob, 1e-6);

    const nan_val = std.math.nan(f32);
    const all_nan = [_]f32{ nan_val, nan_val, nan_val, nan_val };
    const all_nan_out = sim.runStage0And1(&all_nan, null);
    try std.testing.expectEqual(@as(u32, 0), all_nan_out.id);
    try std.testing.expectEqual(@as(f32, 0.0), all_nan_out.prob);

    const sizes = [_]usize{ 2560, 2561, 8197 };
    for (sizes) |sz| {
        const buf = try a.alloc(f32, sz);
        defer a.free(buf);
        const visits = try a.alloc(u32, sz);
        defer a.free(visits);
        @memset(visits, 0);

        for (0..sz) |i| {
            const x: i32 = @intCast((i *% 2654435761) & 0xFFFF);
            buf[i] = (@as(f32, @floatFromInt(x)) / 65535.0) * 16.0 - 8.0;
        }
        if (sz == 8197) {
            buf[12] = 18.5;
            buf[2565] = 18.5;
            buf[3000] = 18.5;
            buf[7777] = 18.5;
            buf[0] = nan_val;
            buf[2560] = nan_val;
            buf[5120] = nan_val;
            buf[7680] = nan_val;
        }
        const got = sim.runStage0And1(buf, visits);
        const ref = sim.runRefF64(buf);
        for (visits) |c| try std.testing.expectEqual(@as(u32, 1), c);
        try std.testing.expectEqual(ref.id, got.id);
        if (sz == 8197) try std.testing.expectEqual(@as(u32, 12), got.id);
        try std.testing.expectApproxEqAbs(ref.prob, got.prob, 1e-5);
    }

    // Verify +Inf softcaps to +30 and remains valid while NaN is ignored.
    const inf_buf = [_]f32{ nan_val, 5.0, std.math.inf(f32), -std.math.inf(f32), 12.0 };
    const inf_got = sim.runStage0And1(&inf_buf, null);
    const inf_ref = sim.runRefF64(&inf_buf);
    try std.testing.expectEqual(@as(u32, 2), inf_got.id);
    try std.testing.expectEqual(inf_ref.id, inf_got.id);
    try std.testing.expectApproxEqAbs(inf_ref.prob, inf_got.prob, 1e-6);

    // Full UNPADDED_VOCAB (200,058) bijection, argmax, tie-break, and probability check.
    const full = try a.alloc(f32, UNPADDED_VOCAB);
    defer a.free(full);
    const full_visits = try a.alloc(u32, UNPADDED_VOCAB);
    defer a.free(full_visits);
    @memset(full_visits, 0);
    for (0..UNPADDED_VOCAB) |i| {
        const h: u32 = (@as(u32, @intCast(i)) *% 747796405 +% 2891336453) >> 16;
        full[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0) * 14.0 - 7.0;
    }
    full[199999] = 19.25;
    full[42001] = 19.25;
    const full_got = sim.runStage0And1(full, full_visits);
    const full_ref = sim.runRefF64(full);
    for (full_visits) |c| try std.testing.expectEqual(@as(u32, 1), c);
    try std.testing.expectEqual(@as(u32, 42001), full_got.id);
    try std.testing.expectEqual(full_ref.id, full_got.id);
    try std.testing.expectApproxEqAbs(full_ref.prob, full_got.prob, 1e-5);

    // Verify register-pinned (x0_v4, x1_v4, sx) QK4_256 lane dot math matches direct dequantized dot.
    var lam: [RANK]f32 = undefined;
    for (0..RANK) |i| lam[i] = (@as(f32, @floatFromInt(i)) - 127.5) * 0.01;
    const scales = [4]f32{ 0.125, 0.25, 0.0625, 0.5 };
    const biases = [4]f32{ -0.75, -1.25, 0.5, -2.0 };
    var words_q4: [32]u32 = undefined;
    for (0..32) |lane| {
        var w: u32 = 0;
        for (0..8) |ni| {
            const q: u32 = @intCast((lane * 5 + ni * 3 + 1) & 0xF);
            w |= q << @intCast(ni * 4);
        }
        words_q4[lane] = w;
    }
    var pinned_dot: f32 = 0.0;
    var direct_dot: f64 = 0.0;
    for (0..32) |lane| {
        const sub = lane >> 3;
        var sx: f32 = 0.0;
        var dq: f32 = 0.0;
        for (0..8) |ni| {
            const x = lam[lane * 8 + ni];
            const q: f32 = @floatFromInt((words_q4[lane] >> @intCast(ni * 4)) & 0xF);
            sx += x;
            dq = @mulAdd(f32, x, q, dq);
            direct_dot += @as(f64, scales[sub] * q + biases[sub]) * @as(f64, x);
        }
        pinned_dot += @mulAdd(f32, scales[sub], dq, biases[sub] * sx);
    }
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(direct_dot)), pinned_dot, 1e-4);
}

test "dspark optional fp16 output flags spirv contract and backwards compatibility" {
    const a = std.testing.allocator;

    const inspect = struct {
        fn hasCap(words: []const u32, cap: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.capability and wc == 2 and words[pos + 1] == cap) return true;
                pos += wc;
            }
            return false;
        }
        fn hasOp(words: []const u32, target: u16) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == target) return true;
                pos += wc;
            }
            return false;
        }
        fn hasGlslOp(words: []const u32, glsl_op: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == glsl_op) return true;
                pos += wc;
            }
            return false;
        }
        fn hasConst(words: []const u32, bits: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == bits) return true;
                pos += wc;
            }
            return false;
        }
    };

    // 1. ResidualNorm flag decode compatibility and SPIR-V FP16 contract.
    for (0..4) |f_u| {
        const f: u32 = @intCast(f_u);
        const do_add = (f & RESID_NORM_FLAG_INIT) == 0;
        const out_f16 = (f & RESID_NORM_FLAG_OUT_F16) != 0;
        try std.testing.expectEqual(f_u == 0 or f_u == 2, do_add);
        try std.testing.expectEqual(f_u >= 2, out_f16);
    }
    const rn_words = try buildDsparkResidualNorm(a);
    defer a.free(rn_words);
    try std.testing.expect(inspect.hasCap(rn_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(rn_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(rn_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(rn_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(rn_words, RESID_NORM_FLAG_INIT));
    try std.testing.expect(inspect.hasConst(rn_words, RESID_NORM_FLAG_OUT_F16));

    // 2. Attention flag decode compatibility and SPIR-V FP16 contract.
    for (0..4) |f_u| {
        const f: u32 = @intCast(f_u);
        const is_local = (f & ATTN_FLAG_LOCAL) != 0;
        const out_f16 = (f & ATTN_FLAG_OUT_F16) != 0;
        try std.testing.expectEqual(f_u == 1 or f_u == 3, is_local);
        try std.testing.expectEqual(f_u >= 2, out_f16);
    }
    const attn_words = try buildDsparkAttention(a);
    defer a.free(attn_words);
    try std.testing.expect(inspect.hasGlslOp(attn_words, spv.Glsl.pack_half_2x16));
    try std.testing.expect(inspect.hasOp(attn_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(attn_words, ATTN_FLAG_LOCAL));
    try std.testing.expect(inspect.hasConst(attn_words, ATTN_FLAG_OUT_F16));

    // 3. SwiGLU flag decode compatibility and SPIR-V FP16 contract.
    try std.testing.expectEqual(false, (0 & SWIGLU_FLAG_OUT_F16) != 0);
    try std.testing.expectEqual(true, (SWIGLU_FLAG_OUT_F16 & SWIGLU_FLAG_OUT_F16) != 0);
    const swiglu_words = try buildDsparkSwiglu(a);
    defer a.free(swiglu_words);
    try std.testing.expect(inspect.hasCap(swiglu_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(swiglu_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(swiglu_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(swiglu_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(swiglu_words, SWIGLU_FLAG_OUT_F16));

    // 4. FuseTaps stride_rows + FUSE_TAPS_OUT_F16_BIT decode compatibility and SPIR-V FP16 contract.
    for ([_]u32{ 1, 2, 16, 128 }) |chunk| {
        const raw_f32: u32 = chunk;
        const raw_f16: u32 = chunk | FUSE_TAPS_OUT_F16_BIT;
        try std.testing.expectEqual(chunk, raw_f32 & 0x7FFFFFFF);
        try std.testing.expectEqual(false, (raw_f32 & FUSE_TAPS_OUT_F16_BIT) != 0);
        try std.testing.expectEqual(chunk, raw_f16 & 0x7FFFFFFF);
        try std.testing.expectEqual(true, (raw_f16 & FUSE_TAPS_OUT_F16_BIT) != 0);
    }
    const ft_words = try buildDsparkFuseTaps(a);
    defer a.free(ft_words);
    try std.testing.expect(inspect.hasCap(ft_words, spv.Cap.float16));
    try std.testing.expect(inspect.hasCap(ft_words, spv.Cap.storage_buffer_16bit_access));
    try std.testing.expect(inspect.hasOp(ft_words, spv.Op.f_convert));
    try std.testing.expect(inspect.hasOp(ft_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasConst(ft_words, 0x7FFFFFFF));
    try std.testing.expect(inspect.hasConst(ft_words, FUSE_TAPS_OUT_F16_BIT));
}

test "dspark stage1 slot5 hot-id remap spirv contract and simulation" {
    const a = std.testing.allocator;
    const words = try buildDsparkLogitsArgmaxStage1(a);
    defer a.free(words);

    try validateDeepModule(a, words, .{ 256, 1, 1 }, 6);

    const bound = words[3];
    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    var u64_ty_id: u32 = 0;
    var u64_zero_id: u32 = 0;
    var push_var_id: u32 = 0;
    var slot5_ptr_id: u32 = 0;
    var slot5_val_id: u32 = 0;
    var has_slot5_nonzero_cmp = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.type_int => {
                if (wc == 4 and inst[2] == 64 and inst[3] == 0) u64_ty_id = inst[1];
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                } else if (wc == 5 and inst[1] == u64_ty_id and inst[3] == 0 and inst[4] == 0) {
                    u64_zero_id = inst[2];
                }
            },
            spv.Op.variable => {
                if (wc >= 4 and inst[3] == spv.StorageClass.push_constant) push_var_id = inst[2];
            },
            spv.Op.access_chain => {
                if (wc == 6 and push_var_id != 0 and inst[3] == push_var_id and const_u32[inst[5]] == 5) {
                    slot5_ptr_id = inst[2];
                }
            },
            spv.Op.load => {
                if (wc >= 4 and slot5_ptr_id != 0 and inst[3] == slot5_ptr_id) slot5_val_id = inst[2];
            },
            spv.Op.i_not_equal => {
                if (wc == 5 and slot5_val_id != 0 and u64_zero_id != 0) {
                    const cmp_ab = inst[3] == slot5_val_id and inst[4] == u64_zero_id;
                    const cmp_ba = inst[3] == u64_zero_id and inst[4] == slot5_val_id;
                    if (cmp_ab or cmp_ba) has_slot5_nonzero_cmp = true;
                }
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expect(slot5_ptr_id != 0);
    try std.testing.expect(slot5_val_id != 0);
    try std.testing.expect(has_slot5_nonzero_cmp);

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "logits_argmax_stage1_remap", words);
    }

    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;
    const Stat = struct { m: f32, l: f32, bv: f32, bi: u32 };
    const State = struct {
        held: [MAX_DRAFT_DEPTH + 1]u32,
        probs: [MAX_DRAFT_DEPTH]f32,
        reach: f32,
    };

    const sim = struct {
        fn mergeStat(x: Stat, y: Stat) Stat {
            const a_has = x.l > 0.0;
            const b_has = y.l > 0.0;
            const both = a_has and b_has;
            const max_ab = @max(x.m, y.m);
            const nm = if (both) max_ab else if (b_has) y.m else x.m;
            const nl = if (both)
                x.l * @exp(x.m - max_ab) + y.l * @exp(y.m - max_ab)
            else if (b_has)
                y.l
            else
                x.l;
            const b_wins = (y.bi != sentinel) and (x.bi == sentinel or y.bv > x.bv or (y.bv == x.bv and y.bi < x.bi));
            return .{
                .m = nm,
                .l = nl,
                .bv = if (b_wins) y.bv else x.bv,
                .bi = if (b_wins) y.bi else x.bi,
            };
        }

        fn runStage1(stats: []const Stat, state: *State, step: u32, hot_ids: ?[]const u32) void {
            const cur_reach = state.reach;
            if (step > 0 and cur_reach < REACH_EARLY_EXIT_THRESH_F32) {
                state.held[step + 1] = 0;
                state.probs[step] = 0.0;
                return;
            }
            var sh: [VEC_WG_SIZE]Stat = undefined;
            for (0..VEC_WG_SIZE) |lid| {
                var acc = Stat{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel };
                var g: usize = lid;
                while (g < stats.len) : (g += VEC_WG_SIZE) {
                    acc = mergeStat(acc, stats[g]);
                }
                sh[lid] = acc;
            }
            inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
                for (0..stride) |lid| {
                    sh[lid] = mergeStat(sh[lid], sh[lid + stride]);
                }
            }
            const fin = sh[0];
            const has_winner = fin.bi != sentinel;
            const final_id: u32 = if (has_winner) fin.bi else 0;
            var mapped_id: u32 = final_id;
            if (has_winner) {
                if (hot_ids) |lut| mapped_id = lut[final_id];
            }
            state.held[step + 1] = mapped_id;

            const prob_ok = has_winner and fin.l > 0.0;
            const prob_out: f32 = if (prob_ok)
                std.math.clamp(@exp(fin.bv - fin.m) / fin.l, @as(f32, 0.0), @as(f32, 1.0))
            else
                0.0;
            state.probs[step] = prob_out;
            const prev_reach: f32 = if (step == 0) 1.0 else cur_reach;
            state.reach = prev_reach * prob_out;
        }
    };

    const hot_ids = [_]u32{ 17, 502, 8888, 77777, 149876, 200057 };
    const win4_stats = [_]Stat{
        .{ .m = 1.0, .l = 1.5, .bv = 1.0, .bi = 1 },
        .{ .m = 3.0, .l = 1.25, .bv = 3.0, .bi = 4 },
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
    };

    // Identity mode (hot_ids == null): compact winner 4 passes through unchanged.
    var st_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    st_ident.held[0] = 42;
    sim.runStage1(&win4_stats, &st_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 4), st_ident.held[1]);
    const expect_prob: f32 = @floatCast(1.0 / (1.25 + 1.5 * @exp(@as(f64, -2.0))));
    try std.testing.expectApproxEqAbs(expect_prob, st_ident.probs[0], 1e-6);
    try std.testing.expectApproxEqAbs(expect_prob, st_ident.reach, 1e-6);

    // Remapped mode (hot_ids != null): compact winner 4 maps to original 149876 with identical prob/reach.
    var st_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    st_remap.held[0] = 42;
    sim.runStage1(&win4_stats, &st_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 149876), st_remap.held[1]);
    try std.testing.expectEqual(st_ident.probs[0], st_remap.probs[0]);
    try std.testing.expectEqual(st_ident.reach, st_remap.reach);

    // Compact winner 0 still remaps via hot_ids[0] when has_winner is true.
    const win0_stats = [_]Stat{
        .{ .m = 2.0, .l = 2.0, .bv = 2.0, .bi = 0 },
    };
    sim.runStage1(&win0_stats, &st_remap, 1, &hot_ids);
    try std.testing.expectEqual(@as(u32, 17), st_remap.held[2]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), st_remap.probs[1], 1e-6);

    // No-winner (sentinel) writes 0 even when hot_ids != null and hot_ids[0] != 0.
    const empty_stats = [_]Stat{
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
        .{ .m = neg_max, .l = 0.0, .bv = neg_max, .bi = sentinel },
    };
    var st_nowin_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&empty_stats, &st_nowin_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 0), st_nowin_ident.held[1]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_ident.probs[0]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_ident.reach);

    var st_nowin_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&empty_stats, &st_nowin_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 0), st_nowin_remap.held[1]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_remap.probs[0]);
    try std.testing.expectEqual(@as(f32, 0.0), st_nowin_remap.reach);

    // Early-exit (step > 0 and reach < 0.05) writes 0 and skips remapping in both modes.
    const low_prob_stats = [_]Stat{
        .{ .m = 0.0, .l = 25.0, .bv = 0.0, .bi = 5 },
    };
    var st_early_ident = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&low_prob_stats, &st_early_ident, 0, null);
    try std.testing.expectEqual(@as(u32, 5), st_early_ident.held[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_ident.reach, 1e-6);
    sim.runStage1(&win4_stats, &st_early_ident, 1, null);
    try std.testing.expectEqual(@as(u32, 0), st_early_ident.held[2]);
    try std.testing.expectEqual(@as(f32, 0.0), st_early_ident.probs[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_ident.reach, 1e-6);

    var st_early_remap = State{ .held = @splat(0xDEAD), .probs = @splat(-1.0), .reach = 1.0 };
    sim.runStage1(&low_prob_stats, &st_early_remap, 0, &hot_ids);
    try std.testing.expectEqual(@as(u32, 200057), st_early_remap.held[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_remap.reach, 1e-6);
    sim.runStage1(&win4_stats, &st_early_remap, 1, &hot_ids);
    try std.testing.expectEqual(@as(u32, 0), st_early_remap.held[2]);
    try std.testing.expectEqual(@as(f32, 0.0), st_early_remap.probs[1]);
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), st_early_remap.reach, 1e-6);
}

test "wave20b dynamic reach_buf[1] early-exit spirv contract and threshold simulation" {
    const a = std.testing.allocator;
    const default_bits: u32 = @bitCast(REACH_EARLY_EXIT_THRESH_F32);

    const prep_words = try buildDsparkPrepDraft(a);
    defer a.free(prep_words);
    try validateDeepModule(a, prep_words, .{ RANK, 1, 1 }, 5);

    const rec_words = try buildDsparkRecurrentStep(a);
    defer a.free(rec_words);
    try validateDeepModule(a, rec_words, .{ 32, 8, 1 }, 9);

    const s0_words = try buildDsparkLogitsArgmaxStage0(a);
    defer a.free(s0_words);
    try validateDeepModule(a, s0_words, .{ 32, LOGITS_ROWS_PER_WG, 1 }, 7);

    const s1_words = try buildDsparkLogitsArgmaxStage1(a);
    defer a.free(s1_words);
    try validateDeepModule(a, s1_words, .{ VEC_WG_SIZE, 1, 1 }, 6);

    // Verify prep_draft writes both reach_buf[0] and reach_buf[1] (offset +4 via addrF32(..., 1)) and Markov kernels read reach_buf[1].
    const hasU64Const4 = struct {
        fn check(words: []const u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == 1) return true;
                pos += wc;
            }
            return false;
        }
    }.check;
    try std.testing.expect(hasU64Const4(prep_words));
    try std.testing.expect(hasU64Const4(rec_words));
    try std.testing.expect(hasU64Const4(s0_words));
    try std.testing.expect(hasU64Const4(s1_words));

    const sim = struct {
        fn prepReachBuf(slot4_hi: u32) [2]f32 {
            const thresh: f32 = if (slot4_hi != 0) @bitCast(slot4_hi) else REACH_EARLY_EXIT_THRESH_F32;
            return .{ 1.0, thresh };
        }
        fn runMarkov(slot4_hi: u32, step_probs: [MAX_DRAFT_DEPTH]f32) struct { executed: u32, out_probs: [MAX_DRAFT_DEPTH]f32, reach_buf: [2]f32 } {
            var reach_buf = prepReachBuf(slot4_hi);
            var out_probs: [MAX_DRAFT_DEPTH]f32 = @splat(-1.0);
            var executed: u32 = 0;
            for (0..MAX_DRAFT_DEPTH) |s| {
                const cur_reach = reach_buf[0];
                const thresh = reach_buf[1];
                if (s > 0 and cur_reach < thresh) {
                    out_probs[s] = 0.0;
                    continue;
                }
                executed += 1;
                out_probs[s] = step_probs[s];
                const prev_reach: f32 = if (s == 0) 1.0 else cur_reach;
                reach_buf[0] = prev_reach * step_probs[s];
            }
            return .{ .executed = executed, .out_probs = out_probs, .reach_buf = reach_buf };
        }
    };

    // Slot 4 hi == 0 keeps exact 0.05 default fallback in reach_buf[1].
    const p_seq = [MAX_DRAFT_DEPTH]f32{ 0.6, 0.5, 0.5, 0.9, 0.9, 0.9, 0.9 };
    const r_def = sim.runMarkov(0, p_seq);
    try std.testing.expectEqual(default_bits, @as(u32, @bitCast(r_def.reach_buf[1])));
    try std.testing.expectEqual(@as(u32, 7), r_def.executed);

    // Dynamic threshold 0.38 exits after step 1 (reach = 0.6 * 0.5 = 0.30 < 0.38) while keeping reach_buf[1] intact.
    const t38_bits: u32 = @bitCast(@as(f32, 0.38));
    const r_38 = sim.runMarkov(t38_bits, p_seq);
    try std.testing.expectEqual(@as(u32, 2), r_38.executed);
    try std.testing.expectEqual(t38_bits, @as(u32, @bitCast(r_38.reach_buf[1])));
    try std.testing.expectApproxEqAbs(@as(f32, 0.30), r_38.reach_buf[0], 1e-6);
    for (2..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), r_38.out_probs[s]);

    // Dynamic threshold 0.19 exits after step 2 (reach = 0.6 * 0.5 * 0.5 = 0.15 < 0.19).
    const t19_bits: u32 = @bitCast(@as(f32, 0.19));
    const r_19 = sim.runMarkov(t19_bits, p_seq);
    try std.testing.expectEqual(@as(u32, 3), r_19.executed);
    try std.testing.expectEqual(t19_bits, @as(u32, @bitCast(r_19.reach_buf[1])));
    for (3..MAX_DRAFT_DEPTH) |s| try std.testing.expectEqual(@as(f32, 0.0), r_19.out_probs[s]);

    // Exact boundary equality (reach == thresh) does NOT early-exit because comparison is strict fLt.
    const r_eq = sim.runMarkov(t38_bits, .{ 0.38, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 });
    try std.testing.expectEqual(@as(u32, 2), r_eq.executed);
    try std.testing.expectApproxEqAbs(@as(f32, 0.99), r_eq.out_probs[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), r_eq.out_probs[2]);
}

test "wave22 16-wg wave32 recurrent step spirv contract and cpu parity" {
    const a = std.testing.allocator;
    const words = try buildDsparkRecurrentStep(a);
    defer a.free(words);

    try validateDeepModule(a, words, .{ 32, 8, 1 }, 9);

    const bound = words[3];
    const type_size = try a.alloc(u32, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    var lds_bytes: u64 = 0;
    var total_barriers: u32 = 0;
    var loop_barriers: u32 = 0;
    var loop_merge_lbl: u32 = 0;
    var in_loop = false;
    var shuffle_xor_count: u32 = 0;
    var shuffle_xor_mask16: u32 = 0;
    var has_cap_gnu = false;
    var has_cap_shuffle = false;
    var has_const_16 = false;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        switch (op) {
            spv.Op.capability => {
                if (wc == 2) {
                    if (inst[1] == spv.Cap.group_non_uniform) has_cap_gnu = true;
                    if (inst[1] == spv.Cap.group_non_uniform_shuffle) has_cap_shuffle = true;
                }
            },
            spv.Op.type_int, spv.Op.type_float => {
                type_size[inst[1]] = inst[2] / 8;
            },
            spv.Op.type_vector => {
                type_size[inst[1]] = type_size[inst[2]] * inst[3];
            },
            spv.Op.type_array => {
                type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
            },
            spv.Op.type_pointer => {
                ptr_pointee[inst[1]] = inst[3];
            },
            spv.Op.constant => {
                if (wc == 4) {
                    const_u32[inst[2]] = inst[3];
                    if (inst[3] == RECURRENT_GROUPS) has_const_16 = true;
                }
            },
            spv.Op.variable => {
                if (inst[3] == spv.StorageClass.workgroup) {
                    lds_bytes += type_size[ptr_pointee[inst[1]]];
                }
            },
            spv.Op.loop_merge => {
                if (wc >= 3) {
                    loop_merge_lbl = inst[1];
                    in_loop = true;
                }
            },
            spv.Op.label => {
                if (in_loop and inst[1] == loop_merge_lbl) in_loop = false;
            },
            spv.Op.control_barrier => {
                total_barriers += 1;
                if (in_loop) loop_barriers += 1;
            },
            spv.Op.group_non_uniform_shuffle_xor => {
                shuffle_xor_count += 1;
                if (wc >= 6 and const_u32[inst[5]] == 16) shuffle_xor_mask16 += 1;
            },
            else => {},
        }
        pos += wc;
    }

    try std.testing.expectEqual(@as(u64, 3584), lds_bytes);
    try std.testing.expectEqual(@as(u32, 2), total_barriers);
    try std.testing.expectEqual(@as(u32, 0), loop_barriers);
    try std.testing.expectEqual(@as(u32, 3), shuffle_xor_count);
    try std.testing.expectEqual(@as(u32, 3), shuffle_xor_mask16);
    try std.testing.expect(has_cap_gnu);
    try std.testing.expect(has_cap_shuffle);
    try std.testing.expect(has_const_16);

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "recurrent_step_w22", words);
    }

    // Full 16-WG CPU simulation vs exact F32 reference across normal, extreme clamp, and early-exit cases.
    const sim = struct {
        fn safeTanh(x: f32) f32 {
            return std.math.tanh(std.math.clamp(x, @as(f32, -15.0), @as(f32, 15.0)));
        }
        fn sigmoid(x: f32) f32 {
            return 1.0 / (1.0 + @exp(-x));
        }
        fn f16ToF32(bits: u16) f32 {
            return @floatCast(@as(f16, @bitCast(bits)));
        }
        fn f32ToF16(v: f32) u16 {
            return @bitCast(@as(f16, @floatCast(v)));
        }

        fn runKernel16Wg(
            state: *const [RANK]f32,
            kappa: *const [RNN_WIDTH]f32,
            rnn_rec_f16: []const u16,
            markov_w1_f16: []const u16,
            held: []const u32,
            reach: [2]f32,
            step: u32,
            next_state: *[RANK]f32,
            lambda_out: *[RANK]f32,
            ch_writes: *[RANK]u32,
            kd_visits: []u32,
        ) void {
            if (step > 0 and reach[0] < reach[1]) return;
            const tok = held[step];
            for (0..RECURRENT_GROUPS) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                var sh_sm: [RANK * 2]f32 = undefined;
                var sh_red: [8 * 3 * 16]f32 = @splat(0.0);

                for (0..8) |ly_u| {
                    for (0..32) |lx_u| {
                        const tid = ly_u * 32 + lx_u;
                        sh_sm[tid] = state[tid];
                        sh_sm[RANK + tid] = f16ToF32(markov_w1_f16[@as(usize, tok) * RANK + tid]);
                    }
                }

                var partial: [8][32][3]f32 = undefined;
                for (0..8) |ly_u| {
                    for (0..32) |lx_u| {
                        const lane_c = lx_u & 15;
                        const half_d = lx_u >> 4;
                        const i = @as(usize, wg_x) * 16 + lane_c;
                        const w16 = ly_u * 2 + half_d;
                        const d_start = w16 * 32;
                        const d_end = d_start + 32;
                        var vv = [3]f32{ 0.0, 0.0, 0.0 };
                        var d = d_start;
                        while (d < d_end) : (d += 2) {
                            kd_visits[i * (RANK * 2) + d] += 1;
                            kd_visits[i * (RANK * 2) + d + 1] += 1;
                            const sv0 = sh_sm[d];
                            const sv1 = sh_sm[d + 1];
                            const row0 = d * RNN_WIDTH + i;
                            const row1 = (d + 1) * RNN_WIDTH + i;
                            inline for (0..3) |p| {
                                const w0 = f16ToF32(rnn_rec_f16[row0 + p * RANK]);
                                const w1 = f16ToF32(rnn_rec_f16[row1 + p * RANK]);
                                vv[p] = @mulAdd(f32, sv1, w1, @mulAdd(f32, sv0, w0, vv[p]));
                            }
                        }
                        partial[ly_u][lx_u] = vv;
                    }
                }

                for (0..8) |ly_u| {
                    for (0..16) |lx_u| {
                        inline for (0..3) |p| {
                            const v_fold = partial[ly_u][lx_u][p] + partial[ly_u][lx_u ^ 16][p];
                            sh_red[ly_u * 48 + p * 16 + lx_u] = v_fold;
                        }
                    }
                }

                for (0..16) |lx_u| {
                    const i = @as(usize, wg_x) * 16 + lx_u;
                    var sums: [3]f32 = undefined;
                    inline for (0..3) |p| {
                        var acc = sh_red[p * 16 + lx_u];
                        inline for (1..8) |w| {
                            acc += sh_red[w * 48 + p * 16 + lx_u];
                        }
                        sums[p] = acc + kappa[p * RANK + i];
                    }
                    const gamma = sigmoid(sums[0]);
                    const cand = safeTanh(sums[1]);
                    const keep = 1.0 - gamma;
                    next_state[i] = @mulAdd(f32, gamma, sh_sm[i], keep * cand);
                    lambda_out[i] = safeTanh(sums[2]);
                    ch_writes[i] += 1;
                }
            }
        }

        fn runRefF32(
            state: *const [RANK]f32,
            kappa: *const [RNN_WIDTH]f32,
            rnn_rec_f16: []const u16,
            markov_w1_f16: []const u16,
            tok: u32,
            next_state: *[RANK]f32,
            lambda_out: *[RANK]f32,
        ) void {
            var sm: [RANK * 2]f32 = undefined;
            for (0..RANK) |d| {
                sm[d] = state[d];
                sm[RANK + d] = f16ToF32(markov_w1_f16[@as(usize, tok) * RANK + d]);
            }
            for (0..RANK) |i| {
                var v = [3]f64{ 0.0, 0.0, 0.0 };
                for (0..RANK * 2) |d| {
                    const sv: f64 = @floatCast(sm[d]);
                    inline for (0..3) |p| {
                        const w: f64 = @floatCast(f16ToF32(rnn_rec_f16[d * RNN_WIDTH + p * RANK + i]));
                        v[p] += sv * w;
                    }
                }
                const v0: f32 = @floatCast(v[0] + @as(f64, kappa[i]));
                const v1: f32 = @floatCast(v[1] + @as(f64, kappa[RANK + i]));
                const v2: f32 = @floatCast(v[2] + @as(f64, kappa[RANK * 2 + i]));
                const gamma = sigmoid(v0);
                const cand = safeTanh(v1);
                next_state[i] = @mulAdd(f32, gamma, state[i], (1.0 - gamma) * cand);
                lambda_out[i] = safeTanh(v2);
            }
        }
    };

    const rnn_rec_f16 = try a.alloc(u16, (RANK * 2) * RNN_WIDTH);
    defer a.free(rnn_rec_f16);
    const num_toks: usize = 4;
    const markov_w1_f16 = try a.alloc(u16, num_toks * RANK);
    defer a.free(markov_w1_f16);
    const kd_visits = try a.alloc(u32, RANK * (RANK * 2));
    defer a.free(kd_visits);

    for (0..rnn_rec_f16.len) |idx| {
        const h: u32 = (@as(u32, @intCast(idx)) *% 2654435761 +% 1013904223) >> 16;
        const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 0.25;
        rnn_rec_f16[idx] = sim.f32ToF16(val);
    }
    for (0..markov_w1_f16.len) |idx| {
        const h: u32 = (@as(u32, @intCast(idx)) *% 747796405 +% 2891336453) >> 16;
        const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 1.2;
        markov_w1_f16[idx] = sim.f32ToF16(val);
    }

    const held = [_]u32{ 2, 0, 3, 1 };
    const cases = [_]struct { step: u32, kappa_scale: f32, state_scale: f32 }{
        .{ .step = 0, .kappa_scale = 0.8, .state_scale = 0.9 },
        .{ .step = 2, .kappa_scale = 18.0, .state_scale = 1.5 },
    };

    for (cases) |tc| {
        var state: [RANK]f32 = undefined;
        for (0..RANK) |i| {
            const h: u32 = ((@as(u32, @intCast(i)) + tc.step * 97) *% 1664525 +% 1013904223) >> 16;
            state[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * tc.state_scale;
        }
        var kappa: [RNN_WIDTH]f32 = undefined;
        for (0..RNN_WIDTH) |i| {
            const h: u32 = ((@as(u32, @intCast(i)) + tc.step * 53) *% 2246822519 +% 3266489917) >> 16;
            kappa[i] = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * tc.kappa_scale;
        }

        var got_next: [RANK]f32 = @splat(0.0);
        var got_lam: [RANK]f32 = @splat(0.0);
        var ref_next: [RANK]f32 = @splat(0.0);
        var ref_lam: [RANK]f32 = @splat(0.0);
        var ch_writes: [RANK]u32 = @splat(0);
        @memset(kd_visits, 0);

        sim.runKernel16Wg(&state, &kappa, rnn_rec_f16, markov_w1_f16, &held, .{ 0.85, 0.05 }, tc.step, &got_next, &got_lam, &ch_writes, kd_visits);
        sim.runRefF32(&state, &kappa, rnn_rec_f16, markov_w1_f16, held[tc.step], &ref_next, &ref_lam);

        for (ch_writes) |cw| try std.testing.expectEqual(@as(u32, 1), cw);
        for (kd_visits) |kv| try std.testing.expectEqual(@as(u32, 1), kv);

        var max_err: f32 = 0.0;
        for (0..RANK) |i| {
            max_err = @max(max_err, @abs(got_next[i] - ref_next[i]));
            max_err = @max(max_err, @abs(got_lam[i] - ref_lam[i]));
        }
        try std.testing.expect(max_err < 1e-5);
    }

    // Verify dynamic early exit (step > 0 and reach[0] < reach[1]) skips all 16 WGs cleanly.
    var skip_next: [RANK]f32 = @splat(-7.5);
    var skip_lam: [RANK]f32 = @splat(9.25);
    var skip_writes: [RANK]u32 = @splat(0);
    const zero_state: [RANK]f32 = @splat(0.0);
    const zero_kappa: [RNN_WIDTH]f32 = @splat(0.0);
    @memset(kd_visits, 0);
    sim.runKernel16Wg(&zero_state, &zero_kappa, rnn_rec_f16, markov_w1_f16, &held, .{ 0.04, 0.05 }, 1, &skip_next, &skip_lam, &skip_writes, kd_visits);
    for (skip_writes) |cw| try std.testing.expectEqual(@as(u32, 0), cw);
    for (kd_visits) |kv| try std.testing.expectEqual(@as(u32, 0), kv);
    for (0..RANK) |i| {
        try std.testing.expectEqual(@as(f32, -7.5), skip_next[i]);
        try std.testing.expectEqual(@as(f32, 9.25), skip_lam[i]);
    }
}

test "wave23 interleaved block_qkv and swiglu spirv contract and cpu parity" {
    const a = std.testing.allocator;

    const inspect = struct {
        fn hasOp(words: []const u32, target: u16) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == target) return true;
                pos += wc;
            }
            return false;
        }
        fn hasConst(words: []const u32, bits: u32) bool {
            var pos: usize = 5;
            while (pos < words.len) {
                const hdr = words[pos];
                const wc: usize = hdr >> 16;
                const op: u16 = @truncate(hdr);
                if (op == spv.Op.constant and wc == 4 and words[pos + 3] == bits) return true;
                pos += wc;
            }
            return false;
        }
    };

    const qkv_words = try buildDsparkBlockQkv(a);
    defer a.free(qkv_words);
    try validateDeepModule(a, qkv_words, .{ HEAD_DIM, 1, 1 }, 9);
    try std.testing.expect(inspect.hasConst(qkv_words, BLOCK_QKV_FLAG_INTERLEAVED));
    try std.testing.expect(inspect.hasConst(qkv_words, Q_DIM + 2 * KV_DIM));
    try std.testing.expect(inspect.hasOp(qkv_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasOp(qkv_words, spv.Op.select));

    const sw_words = try buildDsparkSwiglu(a);
    defer a.free(sw_words);
    try validateDeepModule(a, sw_words, .{ VEC_WG_SIZE, 1, 1 }, 4);
    try std.testing.expect(inspect.hasConst(sw_words, SWIGLU_FLAG_OUT_F16));
    try std.testing.expect(inspect.hasConst(sw_words, SWIGLU_FLAG_INTERLEAVED));
    try std.testing.expect(inspect.hasConst(sw_words, INTER_SIZE));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.u_div));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.bitwise_and));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.select));
    try std.testing.expect(inspect.hasOp(sw_words, spv.Op.f_convert));

    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    if (tool) |t| {
        try validateWithKhronosSpirvVal(a, t, "block_qkv_w23", qkv_words);
        try validateWithKhronosSpirvVal(a, t, "swiglu_w23", sw_words);
    }

    const sim = struct {
        fn f32ToF16Bits(v: f32) u16 {
            return @bitCast(@as(f16, @floatCast(v)));
        }
        fn runBlockQkv(
            q_or_fused: []const f32,
            k_sep: ?[]const f32,
            v_sep: ?[]const f32,
            q_norm: *const [HEAD_DIM]f32,
            k_norm: *const [HEAD_DIM]f32,
            q_out: []u16,
            k_out: []u16,
            v_out: []u16,
            anchor_pos: u32,
            flags: u32,
        ) void {
            const interleaved = (flags & BLOCK_QKV_FLAG_INTERLEAVED) != 0;
            const units: u32 = NUM_HEADS + NUM_KV_HEADS * 2;
            const qkv_stride: usize = Q_DIM + 2 * KV_DIM;
            for (0..BLOCK_ROWS * units) |wg_u| {
                const wg_x: u32 = @intCast(wg_u);
                const row: usize = wg_x / units;
                const work: u32 = wg_x % units;
                if (work >= NUM_HEADS + NUM_KV_HEADS) {
                    const vh: usize = work - (NUM_HEADS + NUM_KV_HEADS);
                    for (0..HEAD_DIM) |d| {
                        const v_col = vh * HEAD_DIM + d;
                        const fused_col = @as(usize, work) * HEAD_DIM + d;
                        const val = if (interleaved)
                            q_or_fused[row * qkv_stride + fused_col]
                        else
                            v_sep.?[row * KV_DIM + v_col];
                        v_out[row * KV_DIM + v_col] = f32ToF16Bits(val);
                    }
                    continue;
                }
                const is_q = work < NUM_HEADS;
                const h: usize = if (is_q) work else work - NUM_HEADS;
                const out_stride: usize = if (is_q) Q_DIM else KV_DIM;
                const norm_w = if (is_q) q_norm else k_norm;
                var raw_head: [HEAD_DIM]f32 = undefined;
                var sq_sum: f32 = 0.0;
                for (0..HEAD_DIM) |d| {
                    const col = h * HEAD_DIM + d;
                    const fused_col = @as(usize, work) * HEAD_DIM + d;
                    const x_raw = if (interleaved)
                        q_or_fused[row * qkv_stride + fused_col]
                    else if (is_q)
                        q_or_fused[row * Q_DIM + col]
                    else
                        k_sep.?[row * KV_DIM + col];
                    raw_head[d] = x_raw;
                    sq_sum += x_raw * x_raw;
                }
                const scale = 1.0 / @sqrt(sq_sum / @as(f32, @floatFromInt(HEAD_DIM)) + EPS_F32);
                var norm_head: [HEAD_DIM]f32 = undefined;
                for (0..HEAD_DIM) |d| {
                    norm_head[d] = (raw_head[d] * scale) * norm_w[d];
                }
                const pos_f: f32 = @floatFromInt(anchor_pos + @as(u32, @intCast(row)));
                for (0..HEAD_DIM) |d| {
                    const col = h * HEAD_DIM + d;
                    const other = norm_head[d ^ 64];
                    const d_mod: f32 = @floatFromInt(d & 63);
                    const inv_freq = std.math.pow(f32, ROPE_THETA_F32, d_mod * (-1.0 / 64.0));
                    const angle = pos_f * inv_freq;
                    const cs = @cos(angle);
                    const sn = @sin(angle);
                    const rotated = if (d < 64)
                        norm_head[d] * cs - other * sn
                    else
                        other * sn + norm_head[d] * cs;
                    if (is_q) {
                        q_out[row * out_stride + col] = f32ToF16Bits(rotated);
                    } else {
                        k_out[row * out_stride + col] = f32ToF16Bits(rotated);
                    }
                }
            }
        }

        fn runSwigluF32(gate_or_fused: []const f32, up_sep: ?[]const f32, out_f32: []f32, count: u32, flags: u32) void {
            const interleaved = (flags & SWIGLU_FLAG_INTERLEAVED) != 0;
            for (0..count) |gid| {
                const row = gid / INTER_SIZE;
                const g_idx = if (interleaved) gid + row * INTER_SIZE else gid;
                const u_idx = if (interleaved) g_idx + INTER_SIZE else gid;
                const g = gate_or_fused[g_idx];
                const u = if (interleaved) gate_or_fused[u_idx] else up_sep.?[u_idx];
                const silu = g / (1.0 + @exp(-g));
                out_f32[gid] = silu * u;
            }
        }

        fn runSwigluF16(gate_or_fused: []const f32, up_sep: ?[]const f32, out_f16: []u16, count: u32, flags: u32) void {
            const interleaved = (flags & SWIGLU_FLAG_INTERLEAVED) != 0;
            for (0..count) |gid| {
                const row = gid / INTER_SIZE;
                const g_idx = if (interleaved) gid + row * INTER_SIZE else gid;
                const u_idx = if (interleaved) g_idx + INTER_SIZE else gid;
                const g = gate_or_fused[g_idx];
                const u = if (interleaved) gate_or_fused[u_idx] else up_sep.?[u_idx];
                const silu = g / (1.0 + @exp(-g));
                out_f16[gid] = f32ToF16Bits(silu * u);
            }
        }
    };

    // 1. CPU parity for block_qkv: interleaved (slots 1 & 2 null) matches separate 0-ULP across all 8 rows x 40 heads.
    const q_sep = try a.alloc(f32, BLOCK_ROWS * Q_DIM);
    defer a.free(q_sep);
    const k_sep = try a.alloc(f32, BLOCK_ROWS * KV_DIM);
    defer a.free(k_sep);
    const v_sep = try a.alloc(f32, BLOCK_ROWS * KV_DIM);
    defer a.free(v_sep);
    const qkv_fused = try a.alloc(f32, BLOCK_ROWS * (Q_DIM + 2 * KV_DIM));
    defer a.free(qkv_fused);

    for (0..BLOCK_ROWS) |r| {
        const row_base = r * (Q_DIM + 2 * KV_DIM);
        for (0..Q_DIM) |c| {
            const h: u32 = (@as(u32, @intCast(r * 4099 + c * 31 + 7)) *% 2654435761) >> 16;
            const val = (@as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0 - 0.5) * 4.0;
            q_sep[r * Q_DIM + c] = val;
            qkv_fused[row_base + c] = val;
        }
        for (0..KV_DIM) |c| {
            const hk: u32 = (@as(u32, @intCast(r * 8191 + c * 47 + 13)) *% 747796405) >> 16;
            const kv = (@as(f32, @floatFromInt(hk & 0xFFFF)) / 65535.0 - 0.5) * 3.0;
            k_sep[r * KV_DIM + c] = kv;
            qkv_fused[row_base + Q_DIM + c] = kv;

            const hv: u32 = (@as(u32, @intCast(r * 6151 + c * 59 + 19)) *% 2246822519) >> 16;
            const vv = (@as(f32, @floatFromInt(hv & 0xFFFF)) / 65535.0 - 0.5) * 5.0;
            v_sep[r * KV_DIM + c] = vv;
            qkv_fused[row_base + Q_DIM + KV_DIM + c] = vv;
        }
    }

    var q_norm: [HEAD_DIM]f32 = undefined;
    var k_norm: [HEAD_DIM]f32 = undefined;
    for (0..HEAD_DIM) |d| {
        q_norm[d] = 0.75 + @as(f32, @floatFromInt(d % 17)) * 0.03;
        k_norm[d] = 0.85 + @as(f32, @floatFromInt(d % 13)) * 0.04;
    }

    const q_out_sep = try a.alloc(u16, BLOCK_ROWS * Q_DIM);
    defer a.free(q_out_sep);
    const k_out_sep = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(k_out_sep);
    const v_out_sep = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(v_out_sep);

    const q_out_int = try a.alloc(u16, BLOCK_ROWS * Q_DIM);
    defer a.free(q_out_int);
    const k_out_int = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(k_out_int);
    const v_out_int = try a.alloc(u16, BLOCK_ROWS * KV_DIM);
    defer a.free(v_out_int);

    sim.runBlockQkv(q_sep, k_sep, v_sep, &q_norm, &k_norm, q_out_sep, k_out_sep, v_out_sep, 137, 0);
    sim.runBlockQkv(qkv_fused, null, null, &q_norm, &k_norm, q_out_int, k_out_int, v_out_int, 137, BLOCK_QKV_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(u16, q_out_sep, q_out_int);
    try std.testing.expectEqualSlices(u16, k_out_sep, k_out_int);
    try std.testing.expectEqualSlices(u16, v_out_sep, v_out_int);

    // 2. CPU parity for swiglu: all 4 flag combinations match 0-ULP across FP32 and FP16 outputs with slot 1 null when interleaved.
    const sw_count: u32 = BLOCK_ROWS * INTER_SIZE;
    const g_sep = try a.alloc(f32, sw_count);
    defer a.free(g_sep);
    const u_sep = try a.alloc(f32, sw_count);
    defer a.free(u_sep);
    const gu_fused = try a.alloc(f32, BLOCK_ROWS * (2 * INTER_SIZE));
    defer a.free(gu_fused);

    for (0..BLOCK_ROWS) |r| {
        const f_row = r * (2 * INTER_SIZE);
        for (0..INTER_SIZE) |c| {
            const hg: u32 = (@as(u32, @intCast(r * 131071 + c * 29 + 5)) *% 2654435761) >> 16;
            const gv = (@as(f32, @floatFromInt(hg & 0xFFFF)) / 65535.0 - 0.5) * 6.0;
            g_sep[r * INTER_SIZE + c] = gv;
            gu_fused[f_row + c] = gv;

            const hu: u32 = (@as(u32, @intCast(r * 65537 + c * 43 + 11)) *% 1664525) >> 16;
            const uv = (@as(f32, @floatFromInt(hu & 0xFFFF)) / 65535.0 - 0.5) * 4.0;
            u_sep[r * INTER_SIZE + c] = uv;
            gu_fused[f_row + INTER_SIZE + c] = uv;
        }
    }

    const sw_f32_sep = try a.alloc(f32, sw_count);
    defer a.free(sw_f32_sep);
    const sw_f32_int = try a.alloc(f32, sw_count);
    defer a.free(sw_f32_int);
    const sw_f16_sep = try a.alloc(u16, sw_count);
    defer a.free(sw_f16_sep);
    const sw_f16_int = try a.alloc(u16, sw_count);
    defer a.free(sw_f16_int);

    sim.runSwigluF32(g_sep, u_sep, sw_f32_sep, sw_count, 0);
    sim.runSwigluF32(gu_fused, null, sw_f32_int, sw_count, SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(f32, sw_f32_sep, sw_f32_int);

    sim.runSwigluF16(g_sep, u_sep, sw_f16_sep, sw_count, SWIGLU_FLAG_OUT_F16);
    sim.runSwigluF16(gu_fused, null, sw_f16_int, sw_count, SWIGLU_FLAG_OUT_F16 | SWIGLU_FLAG_INTERLEAVED);
    try std.testing.expectEqualSlices(u16, sw_f16_sep, sw_f16_int);

    // Verify interleaved index identity at row boundaries (row * 2 * INTER_SIZE + col == gid + row * INTER_SIZE).
    const check_gids = [_]usize{ 0, 1, INTER_SIZE - 1, INTER_SIZE, INTER_SIZE + 1, 3 * INTER_SIZE + 511, sw_count - 1 };
    for (check_gids) |gid| {
        const row = gid / INTER_SIZE;
        const col = gid % INTER_SIZE;
        try std.testing.expectEqual(row * 2 * INTER_SIZE + col, gid + row * INTER_SIZE);
        try std.testing.expectEqual(row * 2 * INTER_SIZE + INTER_SIZE + col, gid + row * INTER_SIZE + INTER_SIZE);
        try std.testing.expectEqual(sim.f32ToF16Bits(sw_f32_int[gid]), sw_f16_int[gid]);
    }
}

// 14. DFlash2 standalone RMSNorm over [rows, HIDDEN_SIZE] (eps=1e-6, optional F16 out via flag bit 0, optional dual F32+F16 when slot 4 != 0). Slots: 0=x_f32, 1=w_f32, 2=out, 3=pack(rows, out_f16_flag), 4=dual_out_f16_or_0. Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildDflash2RmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 32);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const out_f16 = b.iNotEqual(b.and32(b.loadSlotU32Hi(3), b.constU32(1)), b.constU32(0));
    const dual_f16_base = b.loadSlot(4);
    const has_dual_f16 = b.iNotEqual(dual_f16_base, b.constU64(0));

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    const idx_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(idx_v, tu32);
    loopCondDontUnroll(&b, lp1, b.uLt(d1, h_c));
    const xv1 = b.loadF32(b.addr2D(x_base, row, h_c, d1, 2));
    b.storeVar(sum_v, b.fma(xv1, xv1, b.loadVar(sum_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(idx_v, b.uadd(d1, b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum256(&b, b.loadVar(sum_v, tf32), lid, shared_red);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    b.storeVar(idx_v, lid);
    const lp2 = b.loopBegin();
    const d2 = b.loadVar(idx_v, tu32);
    loopCondDontUnroll(&b, lp2, b.uLt(d2, h_c));
    const xv2 = b.loadF32(b.addr2D(x_base, row, h_c, d2, 2));
    const wv = b.loadF32(b.addrF32(w_base, d2));
    const val = b.fmul(b.fmul(xv2, inv), wv);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addr2D(out_base, row, h_c, d2, 1), val);
    b.elseBegin(&if_f16);
    b.storeF32(b.addr2D(out_base, row, h_c, d2, 2), val);
    const if_dual = b.ifBegin(has_dual_f16);
    b.storeF32AsF16(b.addr2D(dual_f16_base, row, h_c, d2, 1), val);
    b.ifEnd(if_dual);
    b.ifEnd(if_f16);
    b.loopContinue(lp2);
    b.storeVar(idx_v, b.uadd(d2, b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp2);

    return try b.finish();
}

// 15. DFlash2 2-tap dynamic grouped depthwise conv over [8, 2304] (group_size=16, num_groups=144, optional residual add when slot 3 != 0, optional F16 out via DFLASH2_CONV_FLAG_OUT_F16). Slots: 0=x_f32, 1=coef_f32 [8, 576], 2=base_f32 [2, 2, 2304], 3=resid_f32_or_0, 4=out, 5=pack(flags, 0). Grid=(9, 8, 1), local=(256, 1, 1).
pub fn buildDflash2GroupedConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_base = b.loadSlot(0);
    const coef_base = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const resid_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const flags = b.loadSlotU32Lo(5);
    const side = b.and32(flags, b.constU32(DFLASH2_CONV_FLAG_SIDE1));
    const out_f16 = b.iNotEqual(b.and32(flags, b.constU32(DFLASH2_CONV_FLAG_OUT_F16)), b.constU32(0));
    const add_resid = b.iNotEqual(resid_base, b.constU64(0));

    const ch = b.globalIdX();
    const pos = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(ch, b.constU32(HIDDEN_SIZE)), b.uGe(pos, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const grp = b.shr32(ch, b.constU32(4));
    const side_base_off = b.umul(side, b.constU32(2 * HIDDEN_SIZE));
    const side_coef_off = b.umul(side, b.constU32(2 * DFLASH2_CONV_GROUPS));
    const coef_row_off = b.uadd(b.umul(pos, b.constU32(DFLASH2_CONV_PROJ_DIM)), side_coef_off);

    const w0 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side_base_off, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row_off, grp))));
    const x0 = b.loadF32(b.addr2D(x_base, pos, h_c, ch, 2));
    const acc_v = b.declVarInit(tf32, b.fmul(w0, x0));

    const if_t1 = b.ifBegin(b.uGe(pos, b.constU32(1)));
    const w1 = b.fadd(
        b.loadF32(b.addrF32(base_k, b.uadd(b.uadd(side_base_off, h_c), ch))),
        b.loadF32(b.addrF32(coef_base, b.uadd(b.uadd(coef_row_off, b.constU32(DFLASH2_CONV_GROUPS)), grp))),
    );
    const x1 = b.loadF32(b.addr2D(x_base, b.usub(pos, b.constU32(1)), h_c, ch, 2));
    b.storeVar(acc_v, b.fma(w1, x1, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_t1);

    const if_res = b.ifBegin(add_resid);
    const rv = b.loadF32(b.addr2D(resid_base, pos, h_c, ch, 2));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), rv));
    b.ifEnd(if_res);

    const final_v = b.loadVar(acc_v, tf32);
    var if_f16 = b.ifBegin(out_f16);
    b.storeF32AsF16(b.addr2D(out_base, pos, h_c, ch, 1), final_v);
    b.elseBegin(&if_f16);
    b.storeF32(b.addr2D(out_base, pos, h_c, ch, 2), final_v);
    b.ifEnd(if_f16);

    return try b.finish();
}

// 15b. Fused DFlash2 side-1 grouped conv + residual add + RMSNorm (dual F32/F16 out, optional row+1 shift for final norm). Slots: 0=x_f32, 1=coef_f32 [8, 576], 2=base_f32 [2, 2, 2304], 3=resid_f32, 4=norm_w_f32, 5=new_resid_f32_or_0, 6=out_f32_or_0, 7=out_f16_or_0, 8=pack(rows, flags). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildDflash2GroupedConvNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 64);

    const x_base = b.loadSlot(0);
    const coef_base = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const resid_base = b.loadSlot(3);
    const norm_w_base = b.loadSlot(4);
    const new_resid_base = b.loadSlot(5);
    const out_f32_base = b.loadSlot(6);
    const out_f16_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const flags = b.loadSlotU32Hi(8);

    const out_row = b.workgroupIdX();
    const lid = b.localIdX();
    const shift = b.and32(flags, b.constU32(DFLASH2_CONVNORM_FLAG_SHIFT_ROW1));
    const pos = b.uadd(out_row, shift);
    const oob = b.ifBegin(b.logicalOr(b.uGe(out_row, rows), b.uGe(pos, b.constU32(BLOCK_ROWS))));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const side1_base0_c = b.constU32(2 * HIDDEN_SIZE);
    const side1_base1_c = b.constU32(3 * HIDDEN_SIZE);
    const coef_row0 = b.uadd(b.umul(pos, b.constU32(DFLASH2_CONV_PROJ_DIM)), b.constU32(2 * DFLASH2_CONV_GROUPS));
    const coef_row1 = b.uadd(coef_row0, b.constU32(DFLASH2_CONV_GROUPS));
    const has_prev = b.uGe(pos, b.constU32(1));
    const prev_pos = b.select(tu32, has_prev, b.usub(pos, b.constU32(1)), b.constU32(0));

    const x_row = b.addr2D(x_base, pos, h_c, b.constU32(0), 2);
    const x_prev_row = b.addr2D(x_base, prev_pos, h_c, b.constU32(0), 2);
    const resid_row = b.addr2D(resid_base, pos, h_c, b.constU32(0), 2);

    var reg_vars: [9]u32 = undefined;
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const grp = b.shr32(ch, b.constU32(4));
        const w0 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side1_base0_c, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row0, grp))));
        const x0 = b.loadF32(b.addrF32(x_row, ch));
        reg_vars[n] = b.declVarInit(tf32, b.fmul(w0, x0));
    }

    const if_prev = b.ifBegin(has_prev);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const grp = b.shr32(ch, b.constU32(4));
        const w1 = b.fadd(b.loadF32(b.addrF32(base_k, b.uadd(side1_base1_c, ch))), b.loadF32(b.addrF32(coef_base, b.uadd(coef_row1, grp))));
        const x1 = b.loadF32(b.addrF32(x_prev_row, ch));
        b.storeVar(reg_vars[n], b.fma(w1, x1, b.loadVar(reg_vars[n], tf32)));
    }
    b.ifEnd(if_prev);

    var sq_sum = b.constF32(0.0);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const v = b.fadd(b.loadVar(reg_vars[n], tf32), b.loadF32(b.addrF32(resid_row, ch)));
        b.storeVar(reg_vars[n], v);
        sq_sum = b.fma(v, v, sq_sum);
    }

    const total_sq = emitWgSum256(&b, sq_sum, lid, shared_red);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.constF32(@as(f32, @floatFromInt(HIDDEN_SIZE)))), b.constF32(EPS_F32)));

    const if_wr_res = b.ifBegin(b.iNotEqual(new_resid_base, b.constU64(0)));
    const new_res_row = b.addr2D(new_resid_base, pos, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32(b.addrF32(new_res_row, ch), b.loadVar(reg_vars[n], tf32));
    }
    b.ifEnd(if_wr_res);

    var norm_vals: [9]u32 = undefined;
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        const nw = b.loadF32(b.addrF32(norm_w_base, ch));
        norm_vals[n] = b.fmul(b.fmul(b.loadVar(reg_vars[n], tf32), inv), nw);
    }

    const if_wr_f32 = b.ifBegin(b.iNotEqual(out_f32_base, b.constU64(0)));
    const out_f32_row = b.addr2D(out_f32_base, out_row, h_c, b.constU32(0), 2);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32(b.addrF32(out_f32_row, ch), norm_vals[n]);
    }
    b.ifEnd(if_wr_f32);

    const if_wr_f16 = b.ifBegin(b.iNotEqual(out_f16_base, b.constU64(0)));
    const out_f16_row = b.addr2D(out_f16_base, out_row, h_c, b.constU32(0), 1);
    inline for (0..9) |n| {
        const ch = if (n == 0) lid else b.uadd(lid, b.constU32(@intCast(n * 256)));
        b.storeF32AsF16(b.addrF16(out_f16_row, ch), norm_vals[n]);
    }
    b.ifEnd(if_wr_f16);

    return try b.finish();
}

fn emitWgArgmax256(
    b: *Builder,
    val_in: u32,
    idx_in: u32,
    slot_in: u32,
    lid: u32,
    sh_v: u32,
    sh_i: u32,
    sh_s: u32,
) [3]u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const lane = b.and32(lid, b.constU32(31));
    const wid = b.shr32(lid, b.constU32(5));

    var bv = val_in;
    var bi = idx_in;
    var bs = slot_in;
    inline for ([_]u32{ 16, 8, 4, 2, 1 }) |off| {
        const pv = b.subgroupShuffleXor(tf32, bv, b.constU32(off));
        const pi = b.subgroupShuffleXor(tu32, bi, b.constU32(off));
        const ps = b.subgroupShuffleXor(tu32, bs, b.constU32(off));
        const take = b.logicalOr(b.fGt(pv, bv), b.logicalAnd(b.fEq(pv, bv), b.uLt(pi, bi)));
        bv = b.select(tf32, take, pv, bv);
        bi = b.select(tu32, take, pi, bi);
        bs = b.select(tu32, take, ps, bs);
    }
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(sh_v, wid, bv);
    b.storeWorkgroup(sh_i, wid, bi);
    b.storeWorkgroup(sh_s, wid, bs);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const w_ok = b.uLt(lane, b.constU32(8));
    var gv = b.select(tf32, w_ok, b.loadWorkgroup(sh_v, b.and32(lane, b.constU32(7))), b.constF32(-3.4028234e38));
    var gi = b.select(tu32, w_ok, b.loadWorkgroup(sh_i, b.and32(lane, b.constU32(7))), b.constU32(0xFFFFFFFF));
    var gs = b.select(tu32, w_ok, b.loadWorkgroup(sh_s, b.and32(lane, b.constU32(7))), b.constU32(0));
    inline for ([_]u32{ 4, 2, 1 }) |off| {
        const pv = b.subgroupShuffleXor(tf32, gv, b.constU32(off));
        const pi = b.subgroupShuffleXor(tu32, gi, b.constU32(off));
        const ps = b.subgroupShuffleXor(tu32, gs, b.constU32(off));
        const take = b.logicalOr(b.fGt(pv, gv), b.logicalAnd(b.fEq(pv, gv), b.uLt(pi, gi)));
        gv = b.select(tf32, take, pv, gv);
        gi = b.select(tu32, take, pi, gi);
        gs = b.select(tu32, take, ps, gs);
    }
    return .{ gv, gi, gs };
}

// 16a. DFlash2 exact Top-16 Stage 0 (64 WGs/row, 256 threads/WG, thread top-2 + 16-pass WG selection). Slots: 0=logits_f32 [d, vocab], 1=stage_vals_f32 [d, 64, 16], 2=stage_idxs_u32 [d, 64, 16], 3=pack(vocab, d). Grid=(64, d, 1), local=(256, 1, 1).
pub fn buildDflash2Top16Stage0(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_val = b.declareWorkgroupArray(tf32, 512);
    const sh_idx = b.declareWorkgroupArray(tu32, 512);
    const sh_rv = b.declareWorkgroupArray(tf32, 8);
    const sh_ri = b.declareWorkgroupArray(tu32, 8);
    const sh_rs = b.declareWorkgroupArray(tu32, 8);

    const logits_base = b.loadSlot(0);
    const out_vals = b.loadSlot(1);
    const out_idxs = b.loadSlot(2);
    const vocab = b.loadSlotU32Lo(3);
    const d_rows = b.loadSlotU32Hi(3);

    const gx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(gx, b.constU32(DFLASH2_TOP16_GROUPS)), b.uGe(row, d_rows)));
    b.ret();
    b.ifEnd(oob);

    const neg_inf = b.constF32(-3.4028234e38);
    const v0_v = b.declVarInit(tf32, neg_inf);
    const i0_v = b.declVarInit(tu32, b.constU32(0));
    const v1_v = b.declVarInit(tf32, neg_inf);
    const i1_v = b.declVarInit(tu32, b.constU32(0));
    const pos_v = b.declVarInit(tu32, b.uadd(b.shl32(gx, b.constU32(8)), lid));
    const stride = b.constU32(DFLASH2_TOP16_GROUPS * VEC_WG_SIZE);

    const lp = b.loopBegin();
    const idx = b.loadVar(pos_v, tu32);
    loopCondDontUnroll(&b, lp, b.uLt(idx, vocab));
    const raw = b.loadF32(b.addr2D(logits_base, row, vocab, idx, 2));
    const finite = b.fEq(raw, raw);
    const val = b.select(tf32, finite, raw, neg_inf);
    const cur0 = b.loadVar(v0_v, tf32);
    const cur1 = b.loadVar(v1_v, tf32);
    var if_gt0 = b.ifBegin(b.fGt(val, cur0));
    b.storeVar(v1_v, cur0);
    b.storeVar(i1_v, b.loadVar(i0_v, tu32));
    b.storeVar(v0_v, val);
    b.storeVar(i0_v, idx);
    b.elseBegin(&if_gt0);
    const if_gt1 = b.ifBegin(b.fGt(val, cur1));
    b.storeVar(v1_v, val);
    b.storeVar(i1_v, idx);
    b.ifEnd(if_gt1);
    b.ifEnd(if_gt0);
    b.loopContinue(lp);
    b.storeVar(pos_v, b.uadd(idx, stride));
    b.loopEnd(lp);

    b.storeWorkgroup(sh_val, lid, b.loadVar(v0_v, tf32));
    b.storeWorkgroup(sh_idx, lid, b.loadVar(i0_v, tu32));
    const lid2 = b.uadd(lid, b.constU32(256));
    b.storeWorkgroup(sh_val, lid2, b.loadVar(v1_v, tf32));
    b.storeWorkgroup(sh_idx, lid2, b.loadVar(i1_v, tu32));
    b.workgroupBarrier();

    const out_base_off = b.shl32(b.uadd(b.umul(row, b.constU32(DFLASH2_TOP16_GROUPS)), gx), b.constU32(4));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(k, b.constU32(DFLASH2_TOP_K)));
    const a_v = b.loadWorkgroup(sh_val, lid);
    const a_i = b.loadWorkgroup(sh_idx, lid);
    const b_v = b.loadWorkgroup(sh_val, lid2);
    const b_i = b.loadWorkgroup(sh_idx, lid2);
    const pick_b = b.logicalOr(b.fGt(b_v, a_v), b.logicalAnd(b.fEq(b_v, a_v), b.uLt(b_i, a_i)));
    const res = emitWgArgmax256(&b, b.select(tf32, pick_b, b_v, a_v), b.select(tu32, pick_b, b_i, a_i), b.select(tu32, pick_b, lid2, lid), lid, sh_rv, sh_ri, sh_rs);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const dst = b.uadd(out_base_off, k);
    b.storeF32(b.addrF32(out_vals, dst), res[0]);
    b.storeU32(b.addrU32(out_idxs, dst), res[1]);
    b.storeWorkgroup(sh_val, res[2], neg_inf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(k, b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

// 16b. DFlash2 exact Top-16 Stage 1 (1 WG/row, 256 threads merging 1024 stage-0 candidates into sorted top-16, optional hot_ids remap when slot 5 != 0). Slots: 0=stage_vals_f32 [d, 1024], 1=stage_idxs_u32 [d, 1024], 2=out_vals_f32 [d, 16], 3=out_idxs_u32 [d, 16], 4=pack(d, 0), 5=hot_ids_u32_or_0. Grid=(1, d, 1), local=(256, 1, 1).
pub fn buildDflash2Top16Stage1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sh_val = b.declareWorkgroupArray(tf32, 1024);
    const sh_idx = b.declareWorkgroupArray(tu32, 1024);
    const sh_rv = b.declareWorkgroupArray(tf32, 8);
    const sh_ri = b.declareWorkgroupArray(tu32, 8);
    const sh_rs = b.declareWorkgroupArray(tu32, 8);

    const st_vals = b.loadSlot(0);
    const st_idxs = b.loadSlot(1);
    const out_vals = b.loadSlot(2);
    const out_idxs = b.loadSlot(3);
    const d_rows = b.loadSlotU32Lo(4);
    const hot_ids = b.loadSlot(5);
    const has_hot = b.iNotEqual(hot_ids, b.constU64(0));

    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, d_rows));
    b.ret();
    b.ifEnd(oob);

    const row_off = b.shl32(row, b.constU32(10));
    inline for (0..4) |ci| {
        const s = if (ci == 0) lid else b.uadd(lid, b.constU32(@intCast(ci * 256)));
        const g = b.uadd(row_off, s);
        b.storeWorkgroup(sh_val, s, b.loadF32(b.addrF32(st_vals, g)));
        b.storeWorkgroup(sh_idx, s, b.loadU32(b.addrU32(st_idxs, g)));
    }
    b.workgroupBarrier();

    const neg_inf = b.constF32(-3.4028234e38);
    const out_off = b.shl32(row, b.constU32(4));
    const tok_v = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    loopCondDontUnroll(&b, lp_k, b.uLt(k, b.constU32(DFLASH2_TOP_K)));
    var bv = b.loadWorkgroup(sh_val, lid);
    var bi = b.loadWorkgroup(sh_idx, lid);
    var bs = lid;
    inline for (1..4) |ci| {
        const s = b.uadd(lid, b.constU32(@intCast(ci * 256)));
        const cv = b.loadWorkgroup(sh_val, s);
        const ci_id = b.loadWorkgroup(sh_idx, s);
        const pick = b.logicalOr(b.fGt(cv, bv), b.logicalAnd(b.fEq(cv, bv), b.uLt(ci_id, bi)));
        bv = b.select(tf32, pick, cv, bv);
        bi = b.select(tu32, pick, ci_id, bi);
        bs = b.select(tu32, pick, s, bs);
    }
    const res = emitWgArgmax256(&b, bv, bi, bs, lid, sh_rv, sh_ri, sh_rs);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const dst = b.uadd(out_off, k);
    b.storeVar(tok_v, res[1]);
    const if_hot = b.ifBegin(has_hot);
    b.storeVar(tok_v, b.loadU32(b.addrU32(hot_ids, res[1])));
    b.ifEnd(if_hot);
    b.storeF32(b.addrF32(out_vals, dst), res[0]);
    b.storeU32(b.addrU32(out_idxs, dst), b.loadVar(tok_v, tu32));
    b.storeWorkgroup(sh_val, res[2], neg_inf);
    b.ifEnd(if_t0);
    b.workgroupBarrier();
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(k, b.constU32(1)));
    b.loopEnd(lp_k);

    return try b.finish();
}

// 17. DFlash2 CandidateSelector edge scorer with post-correction softcap=30.0 (zero LDS, coalesced 128-bit F16 codebook loads). Slots: 0=pred_cb_f16 [V, 256], 1=succ_cb_f16 [V, 256], 2=cand_ids_u32 [d, 16], 3=cand_vals_f32 [d, 16], 4=h_proj_f32 [d, 256], 5=out_scores_f32 [d, 16, 16], 6=pack(anchor_tok, d). Grid=(16, d, 1), local=(32, 8, 1).
pub fn buildDflash2ScoreEdges(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const pred_cb = b.loadSlot(0);
    const succ_cb = b.loadSlot(1);
    const cand_ids = b.loadSlot(2);
    const cand_vals = b.loadSlot(3);
    const h_proj = b.loadSlot(4);
    const out_scores = b.loadSlot(5);
    const anchor_tok = b.loadSlotU32Lo(6);
    const d_rows = b.loadSlotU32Hi(6);

    const p = b.workgroupIdX();
    const l = b.workgroupIdY();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(p, b.constU32(DFLASH2_TOP_K)), b.logicalOr(b.uGe(l, d_rows), b.logicalAnd(b.iEqual(l, b.constU32(0)), b.uGt(p, b.constU32(0))))));
    b.ret();
    b.ifEnd(oob);

    const prev_v = b.declVarInit(tu32, anchor_tok);
    const if_prev = b.ifBegin(b.uGt(l, b.constU32(0)));
    const prev_idx = b.uadd(b.shl32(b.usub(l, b.constU32(1)), b.constU32(4)), p);
    b.storeVar(prev_v, b.loadU32(b.addrU32(cand_ids, prev_idx)));
    b.ifEnd(if_prev);
    const prev_id = b.uMin(tu32, b.loadVar(prev_v, tu32), b.constU32(VOCAB_PADDED - 1));

    const r0 = b.shl32(lx, b.constU32(3));
    const rank_c = b.constU32(RANK);
    const pv_v4 = b.loadV4U32(b.addr2D(pred_cb, prev_id, rank_c, r0, 1));
    const h_addr = b.addr2D(h_proj, l, rank_c, r0, 2);
    const h0 = b.loadV4F32(h_addr);
    const h1 = b.loadV4F32(b.addrOff(h_addr, b.constU64(16)));

    var ph: [8]u32 = undefined;
    inline for (0..4) |wi| {
        const pp = b.unpackF16Pair(b.compositeExtract(tu32, pv_v4, @intCast(wi)));
        const h_vec = if (wi < 2) h0 else h1;
        const h_base: u32 = @intCast((wi & 1) * 2);
        ph[wi * 2 + 0] = b.fmul(b.compositeExtract(tf32, pp, 0), b.compositeExtract(tf32, h_vec, h_base));
        ph[wi * 2 + 1] = b.fmul(b.compositeExtract(tf32, pp, 1), b.compositeExtract(tf32, h_vec, h_base + 1));
    }

    const row_c_off = b.shl32(l, b.constU32(4));
    const out_lp = b.shl32(b.uadd(row_c_off, p), b.constU32(4));
    inline for (0..2) |ci| {
        const c = b.uadd(b.shl32(ly, b.constU32(1)), b.constU32(@intCast(ci)));
        const c_pos = b.uadd(row_c_off, c);
        const cid = b.uMin(tu32, b.loadU32(b.addrU32(cand_ids, c_pos)), b.constU32(VOCAB_PADDED - 1));
        const sv_v4 = b.loadV4U32(b.addr2D(succ_cb, cid, rank_c, r0, 1));
        var dot = b.constF32(0.0);
        inline for (0..4) |wi| {
            const sp = b.unpackF16Pair(b.compositeExtract(tu32, sv_v4, @intCast(wi)));
            dot = b.fma(ph[wi * 2 + 0], b.compositeExtract(tf32, sp, 0), dot);
            dot = b.fma(ph[wi * 2 + 1], b.compositeExtract(tf32, sp, 1), dot);
        }
        const total = reduceWave32(&b, dot);
        const if_l0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        const unary = b.loadF32(b.addrF32(cand_vals, c_pos));
        const raw = b.fadd(unary, total);
        const capped = b.fmul(b.constF32(LOGIT_CAP_F32), emitSafeTanh(&b, b.fmul(raw, b.constF32(1.0 / LOGIT_CAP_F32))));
        b.storeF32(b.addrF32(out_scores, b.uadd(out_lp, c)), capped);
        b.ifEnd(if_l0);
    }

    return try b.finish();
}

// 18. Gather hot-vocab QK4_256 rows [n_hot, row_u32s] from target lm_head on GPU in one pass. Slots: 0=src_u32, 1=hot_ids_u32, 2=dst_u32, 3=pack(n_hot, row_u32s). Grid=(ceil(row_u32s/256), n_hot, 1), local=(256, 1, 1).
pub fn buildDflash2GatherRowsU32(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const src_base = b.loadSlot(0);
    const ids_base = b.loadSlot(1);
    const dst_base = b.loadSlot(2);
    const n_hot = b.loadSlotU32Lo(3);
    const row_u32s = b.loadSlotU32Hi(3);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, row_u32s), b.uGe(row, n_hot)));
    b.ret();
    b.ifEnd(oob);

    const src_row = b.loadU32(b.addrU32(ids_base, row));
    const val = b.loadU32(b.addr2D(src_base, src_row, row_u32s, col, 2));
    b.storeU32(b.addr2D(dst_base, row, row_u32s, col, 2), val);

    return try b.finish();
}

test "wave 25 dflash2 spirv modules validate" {
    const a = std.testing.allocator;
    const builders = .{
        buildDflash2ContextKv,
        buildDflash2BlockQkv,
        buildDflash2Attention,
        buildDflash2Swiglu,
        buildDflash2RmsNorm,
        buildDflash2GroupedConv,
        buildDflash2GroupedConvNorm,
        buildDflash2Top16Stage0,
        buildDflash2Top16Stage1,
        buildDflash2ScoreEdges,
        buildDflash2GatherRowsU32,
    };
    const tool = try findSpirvValPath(a);
    defer if (tool) |p| a.free(p);
    inline for (builders) |f| {
        const w = try f(a);
        defer a.free(w);
        try spv.validateModule(w);
        if (tool) |t| {
            try validateWithKhronosSpirvVal(a, t, "dflash2_w26", w);
        }
    }

    // Verify fused grouped_conv_norm CPU math matches separate side-1 grouped_conv + rms_norm across all rows and shifted final-layer rows.
    const x_in = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(x_in);
    const resid_in = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(resid_in);
    const coef_in = try a.alloc(f32, BLOCK_ROWS * DFLASH2_CONV_PROJ_DIM);
    defer a.free(coef_in);
    const base_in = try a.alloc(f32, 4 * HIDDEN_SIZE);
    defer a.free(base_in);
    const nw_in = try a.alloc(f32, HIDDEN_SIZE);
    defer a.free(nw_in);

    for (x_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 37 +% 11) % 1021)) / 510.5) - 1.0;
    for (resid_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 53 +% 7) % 997)) / 498.5) - 1.0;
    for (coef_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 29 +% 3) % 509)) / 254.5 - 1.0) * 0.25;
    for (base_in, 0..) |*v, i| v.* = (@as(f32, @floatFromInt((i *% 41 +% 13) % 701)) / 350.5 - 1.0) * 0.5;
    for (nw_in, 0..) |*v, i| v.* = 0.75 + (@as(f32, @floatFromInt(i % 23)) * 0.02);

    const ref_res = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(ref_res);
    const ref_norm = try a.alloc(f32, BLOCK_ROWS * HIDDEN_SIZE);
    defer a.free(ref_norm);
    for (0..BLOCK_ROWS) |pos| {
        const coef_row0 = pos * DFLASH2_CONV_PROJ_DIM + 2 * DFLASH2_CONV_GROUPS;
        var sq: f32 = 0.0;
        for (0..HIDDEN_SIZE) |ch| {
            const grp = ch >> 4;
            const w0 = base_in[2 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + grp];
            var acc = w0 * x_in[pos * HIDDEN_SIZE + ch];
            if (pos >= 1) {
                const w1 = base_in[3 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + DFLASH2_CONV_GROUPS + grp];
                acc = @mulAdd(f32, w1, x_in[(pos - 1) * HIDDEN_SIZE + ch], acc);
            }
            const nr = acc + resid_in[pos * HIDDEN_SIZE + ch];
            ref_res[pos * HIDDEN_SIZE + ch] = nr;
            sq = @mulAdd(f32, nr, nr, sq);
        }
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(HIDDEN_SIZE)) + EPS_F32);
        for (0..HIDDEN_SIZE) |ch| {
            ref_norm[pos * HIDDEN_SIZE + ch] = (ref_res[pos * HIDDEN_SIZE + ch] * inv) * nw_in[ch];
        }
    }

    for ([_]struct { rows: usize, shift: usize }{ .{ .rows = BLOCK_ROWS, .shift = 0 }, .{ .rows = MAX_DRAFT_DEPTH, .shift = 1 } }) |tc| {
        for (0..tc.rows) |out_row| {
            const pos = out_row + tc.shift;
            const coef_row0 = pos * DFLASH2_CONV_PROJ_DIM + 2 * DFLASH2_CONV_GROUPS;
            var lane_vals: [HIDDEN_SIZE]f32 = undefined;
            var sq_total: f32 = 0.0;
            for (0..256) |lid| {
                var sq_lane: f32 = 0.0;
                for (0..9) |n| {
                    const ch = lid + n * 256;
                    const grp = ch >> 4;
                    const w0 = base_in[2 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + grp];
                    var acc = w0 * x_in[pos * HIDDEN_SIZE + ch];
                    if (pos >= 1) {
                        const w1 = base_in[3 * HIDDEN_SIZE + ch] + coef_in[coef_row0 + DFLASH2_CONV_GROUPS + grp];
                        acc = @mulAdd(f32, w1, x_in[(pos - 1) * HIDDEN_SIZE + ch], acc);
                    }
                    const nr = acc + resid_in[pos * HIDDEN_SIZE + ch];
                    lane_vals[ch] = nr;
                    sq_lane = @mulAdd(f32, nr, nr, sq_lane);
                }
                sq_total += sq_lane;
            }
            const inv = 1.0 / @sqrt(sq_total / @as(f32, @floatFromInt(HIDDEN_SIZE)) + EPS_F32);
            for (0..HIDDEN_SIZE) |ch| {
                try std.testing.expectEqual(ref_res[pos * HIDDEN_SIZE + ch], lane_vals[ch]);
                const got = (lane_vals[ch] * inv) * nw_in[ch];
                try std.testing.expect(@abs(got - ref_norm[pos * HIDDEN_SIZE + ch]) < 1e-5);
            }
        }
    }
}
