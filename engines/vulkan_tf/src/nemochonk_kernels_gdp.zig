//! NemoChonk Gated Delta Product (num_householder = 3, 24 heads, DK=128, DV=64, conv=4)
const std = @import("std");
const spv = @import("spv.zig");
const nc = @import("nemochonk_kernels_common.zig");

const Builder = spv.Builder;

pub const H_NUM: u32 = 24;
pub const DK: u32 = 128;
pub const DV: u32 = 64;
pub const NH: u32 = 3;
pub const TAPS: u32 = 4;
pub const HEAD_CH: u32 = DK + NH * DK + NH * DV; // 704
pub const Q_OFF: u32 = 0;
pub const K_OFF: u32 = H_NUM * DK; // 3072
pub const V_OFF: u32 = K_OFF + H_NUM * NH * DK; // 12288
pub const G_OFF: u32 = V_OFF + H_NUM * NH * DV; // 16896
pub const D_OFF: u32 = G_OFF + H_NUM * DV; // 18432
pub const B_OFF: u32 = D_OFF + H_NUM; // 18456
pub const QKVG_STRIDE: u32 = B_OFF + H_NUM * NH; // 18528
pub const Q_SCALE: f32 = 0.08838834764831845; // 128^-0.5

/// Passed via Encoder.setValue(params, 2) -> 16 x u64 (128 bytes)
pub const GdpParams = extern struct {
    S: u64, // [24, 64, 128] f32
    conv: u64, // [24, 3, 704] bf16
    log_g: u64, // [log_rows, 24] f32
    log_k: u64, // [log_rows, 24, 3, 128] f32
    log_u: u64, // [log_rows, 24, 3, 64] f32
    log_x: u64, // [log_rows, 24, 704] bf16
    conv_q: u64, // [3072, 4] bf16
    conv_k: u64, // [9216, 4] bf16
    conv_v: u64, // [4608, 4] bf16
    A_log: u64, // [24] bf16
    dt_bias: u64, // [24] bf16
    o_norm: u64, // [1536] bf16
    tree_S: u64, // [3, 24, 64, 128] f32 (shared DFS stack!)
    tree_conv: u64, // [3, 24, 3, 704] bf16
    kept_path: u64, // 4-bit packed accepted DFS indices [p0..p15]
    tree_ops_lo: u64, // 8-bit packed per step r=0..7: load_slot(0..7) | (save_slot(0..7)<<4)
    tree_ops_hi: u64, // 8-bit packed per step r=8..15: load_slot(0..7) | (save_slot(0..7)<<4)
};

fn loadU64Param(b: *Builder, params_addr: u32, idx: u32) u32 {
    return b.loadU64(b.addrOff(params_addr, b.constU64(@as(u64, idx) * 8)));
}

/// Fused single-dispatch GDP kernel
pub fn buildGdpDec(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 512, 1, 1);
    defer b.deinit();
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const t_qkv = b.declareWorkgroupArray(tf32, HEAD_CH); // 2816 B (BF16-rounded f32)
    const t_u = b.declareWorkgroupArray(tf32, DV); // 256 B
    const t_gb = b.declareWorkgroupArray(tf32, 4); // 16 B

    const qkvg_ptr = b.loadSlot(0);
    const y_ptr = b.loadSlot(1);
    const params = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const kept = b.loadSlotU32Hi(3);
    const commit = b.iNotEqual(b.loadSlotU32Lo(4), b.constU32(0));
    const eps = b.loadSlotF32Hi(4);
    const h_num = b.loadSlotU32Lo(5);
    const decay_lb = b.loadSlotF32Hi(5);

    const h = b.workgroupIdX();
    const t = b.localIdX(); // 0..511
    const sg = b.shr32(t, b.constU32(5)); // 0..15 (each sg handles 4 V-rows: sg*4 + 0..3)
    const lane = b.and32(t, b.constU32(31)); // 0..31 (each lane handles 4 K-cols: lane*4 + 0..3)

    const oob_h = b.ifBegin(b.uGe(h, h_num));
    b.ret();
    b.ifEnd(oob_h);

    const k_off = b.umul(h_num, b.constU32(DK));
    const v_off = b.umul(h_num, b.constU32(DK + NH * DK));
    const g_off = b.umul(h_num, b.constU32(DK + NH * DK + NH * DV));
    const d_off = b.umul(h_num, b.constU32(DK + NH * DK + NH * DV + DV));
    const b_off = b.uadd(d_off, h_num);
    const qkvg_stride = b.uadd(b_off, b.umul(h_num, b.constU32(NH)));
    const y_stride = b.umul(h_num, b.constU32(DV));

    const s_base = loadU64Param(&b, params, 0);
    const conv_base = loadU64Param(&b, params, 1);
    const lg_base = loadU64Param(&b, params, 2);
    const lk_base = loadU64Param(&b, params, 3);
    const lu_base = loadU64Param(&b, params, 4);
    const lx_base = loadU64Param(&b, params, 5);
    const conv_q_ptr = loadU64Param(&b, params, 6);
    const conv_k_ptr = loadU64Param(&b, params, 7);
    const conv_v_ptr = loadU64Param(&b, params, 8);
    const a_log_ptr = loadU64Param(&b, params, 9);
    const dt_bias_ptr = loadU64Param(&b, params, 10);
    const o_norm_ptr = loadU64Param(&b, params, 11);
    const tree_s_base = loadU64Param(&b, params, 12);
    const tree_c_base = loadU64Param(&b, params, 13);
    const kept_path = loadU64Param(&b, params, 14);
    const tree_ops_lo = loadU64Param(&b, params, 15);
    const tree_ops_hi = loadU64Param(&b, params, 16);
    const has_tree_ops = b.iNotEqual(b.bitOr(b.typeU64(), tree_ops_lo, tree_ops_hi), b.constU64(0));

    const s_head = b.addrOff(s_base, b.mulU64(b.u32ToU64(h), b.constU64(DV * DK * 4)));
    const conv_head = b.addrOff(conv_base, b.mulU64(b.u32ToU64(h), b.constU64(3 * HEAD_CH * 2)));

    // Each thread handles 1 or 2 conv channels (t < 192 handles lc=t and lc=t+512; t >= 192 handles lc=t).
    var ch_qkv: [2]u32 = undefined;
    var ch_lc: [2]u32 = undefined;
    var cw: [2][4]u32 = undefined;
    var win: [2][3]u32 = undefined;
    inline for (0..2) |c| {
        ch_qkv[c] = b.declVarInit(tu32, b.constU32(0));
        ch_lc[c] = b.declVarInit(tu32, b.constU32(0));
        inline for (0..4) |ti| cw[c][ti] = b.declVarInit(tf32, b.constF32(0.0));
        inline for (0..3) |wi| win[c][wi] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const has_c1 = b.uLt(t, b.constU32(HEAD_CH - 512));

    inline for (0..2) |c| {
        const cond_c = if (c == 0) b.constBool(true) else has_c1;
        const if_c = b.ifBegin(cond_c);
        const lc = if (c == 0) t else b.uadd(t, b.constU32(512));
        b.storeVar(ch_lc[c], lc);

        const cwp_v = b.declVar(b.typeU64());
        var if_q = b.ifBegin(b.uLt(lc, b.constU32(DK)));
        const q_idx = b.uadd(b.umul(h, b.constU32(DK)), lc);
        b.storeVar(ch_qkv[c], b.uadd(b.constU32(Q_OFF), q_idx));
        b.storeVar(cwp_v, b.addrU16(conv_q_ptr, b.shl32(q_idx, b.constU32(2))));
        b.elseBegin(&if_q);
        var if_k = b.ifBegin(b.uLt(lc, b.constU32(DK + NH * DK)));
        const ko = b.usub(lc, b.constU32(DK));
        const k_idx = b.uadd(b.umul(h, b.constU32(NH * DK)), ko);
        b.storeVar(ch_qkv[c], b.uadd(k_off, k_idx));
        b.storeVar(cwp_v, b.addrU16(conv_k_ptr, b.shl32(k_idx, b.constU32(2))));
        b.elseBegin(&if_k);
        const vo = b.usub(lc, b.constU32(DK + NH * DK));
        const v_idx = b.uadd(b.umul(h, b.constU32(NH * DV)), vo);
        b.storeVar(ch_qkv[c], b.uadd(v_off, v_idx));
        b.storeVar(cwp_v, b.addrU16(conv_v_ptr, b.shl32(v_idx, b.constU32(2))));
        b.ifEnd(if_k);
        b.ifEnd(if_q);

        const cwp = b.loadVar(cwp_v, b.typeU64());
        inline for (0..4) |ti| {
            b.storeVar(cw[c][ti], b.loadBf16AsF32(b.addrU16(cwp, b.constU32(ti))));
        }
        inline for (0..3) |wi| {
            b.storeVar(win[c][wi], b.loadBf16AsF32(b.addrU16(conv_head, b.uadd(b.constU32(wi * HEAD_CH), lc))));
        }
        b.ifEnd(if_c);
    }

    // Load 4 V-rows x 4 K-cols = 16 floats of S into VGPRs!
    var st: [4][4]u32 = undefined;
    const v_row0 = b.shl32(sg, b.constU32(2));
    const k_col0 = b.shl32(lane, b.constU32(2));
    inline for (0..4) |j| {
        const s_addr = b.addr2D(s_head, b.uadd(v_row0, b.constU32(j)), b.constU32(DK), k_col0, 2);
        const sv = b.loadV4F32(s_addr);
        inline for (0..4) |ki| {
            st[j][ki] = b.declVarInit(tf32, b.compositeExtract(tf32, sv, ki));
        }
    }

    // Replay kept speculative rows if kept > 0
    const if_kept = b.ifBegin(b.uGt(kept, b.constU32(0)));
    const kr_v = b.declVarInit(tu32, b.constU32(0));
    const lp_kept = b.loopBegin();
    const kr = b.loadVar(kr_v, tu32);
    nc.loopCondDontUnroll(&b, lp_kept, b.uLt(kr, kept));

    const log_r = b.and32(b.uConvert(tu32, b.shrU(b.typeU64(), kept_path, b.u32ToU64(b.shl32(kr, b.constU32(2))))), b.constU32(0xF));
    const kh_idx = b.uadd(b.umul(log_r, h_num), h);
    const lxr_k = b.addrOff(lx_base, b.mulU64(b.u32ToU64(kh_idx), b.constU64(HEAD_CH * 2)));
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        b.storeVar(win[c][0], b.loadVar(win[c][1], tf32));
        b.storeVar(win[c][1], b.loadVar(win[c][2], tf32));
        b.storeVar(win[c][2], b.loadBf16AsF32(b.addrU16(lxr_k, b.loadVar(ch_lc[c], tu32))));
        b.ifEnd(if_c);
    }

    const ge_k = b.loadF32(b.addrF32(lg_base, kh_idx));
    inline for (0..4) |j| {
        inline for (0..4) |ki| {
            b.storeVar(st[j][ki], b.fmul(b.loadVar(st[j][ki], tf32), ge_k));
        }
    }
    inline for (0..NH) |m| {
        const hm = b.uadd(b.umul(kh_idx, b.constU32(NH)), b.constU32(m));
        const km_v4 = b.loadV4F32(b.addr2D(lk_base, hm, b.constU32(DK), k_col0, 2));
        const up_base = b.addr2D(lu_base, hm, b.constU32(DV), v_row0, 2);
        inline for (0..4) |j| {
            const uj = b.loadF32(b.addrF32(up_base, b.constU32(j)));
            inline for (0..4) |ki| {
                b.storeVar(st[j][ki], b.fma(uj, b.compositeExtract(tf32, km_v4, ki), b.loadVar(st[j][ki], tf32)));
            }
        }
    }

    b.loopContinue(lp_kept);
    b.storeVar(kr_v, b.uadd(b.loadVar(kr_v, tu32), b.constU32(1)));
    b.loopEnd(lp_kept);

    // If !commit, persist replayed kept state as new base state before stepping speculative window
    const if_nc_k = b.ifBegin(b.logicalNot(commit));
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        const lc = b.loadVar(ch_lc[c], tu32);
        inline for (0..3) |wi| {
            b.storeF32AsBf16(b.addrU16(conv_head, b.uadd(b.constU32(wi * HEAD_CH), lc)), b.loadVar(win[c][wi], tf32));
        }
        b.ifEnd(if_c);
    }
    inline for (0..4) |j| {
        const sv = b.compositeConstruct(b.typeV4F32(), &.{
            b.loadVar(st[j][0], tf32),
            b.loadVar(st[j][1], tf32),
            b.loadVar(st[j][2], tf32),
            b.loadVar(st[j][3], tf32),
        });
        b.storeV4F32(b.addr2D(s_head, b.uadd(v_row0, b.constU32(j)), b.constU32(DK), k_col0, 2), sv);
    }
    b.ifEnd(if_nc_k);
    b.ifEnd(if_kept);

    const neg_a = b.fneg(b.exp(b.loadBf16AsF32(b.addrU16(a_log_ptr, h))));
    const dt_b = b.loadBf16AsF32(b.addrU16(dt_bias_ptr, h));

    // Main loop over `rows`
    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp_r = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    nc.loopCondDontUnroll(&b, lp_r, b.uLt(r, rows));

    // Optional Tree MTP DFS stack restore BEFORE step r (supports up to 16 nodes & 7 DFS stack slots!)
    const is_hi_op = b.uGe(r, b.constU32(8));
    const ops_word = b.select(b.typeU64(), is_hi_op, tree_ops_hi, tree_ops_lo);
    const op_shift = b.shl32(b.and32(r, b.constU32(7)), b.constU32(3));
    const op_r = b.select(
        tu32,
        has_tree_ops,
        b.and32(b.uConvert(tu32, b.shrU(b.typeU64(), ops_word, b.u32ToU64(op_shift))), b.constU32(0xFF)),
        b.constU32(0),
    );
    const load_slot = b.and32(op_r, b.constU32(0xF));
    const if_tload = b.ifBegin(b.uGt(load_slot, b.constU32(0)));
    const sl_h = b.uadd(b.umul(b.usub(load_slot, b.constU32(1)), h_num), h);
    const ts_h = b.addrOff(tree_s_base, b.mulU64(b.u32ToU64(sl_h), b.constU64(DV * DK * 4)));
    const tc_h = b.addrOff(tree_c_base, b.mulU64(b.u32ToU64(sl_h), b.constU64(3 * HEAD_CH * 2)));
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        const lc = b.loadVar(ch_lc[c], tu32);
        inline for (0..3) |wi| b.storeVar(win[c][wi], b.loadBf16AsF32(b.addrU16(tc_h, b.uadd(b.constU32(wi * HEAD_CH), lc))));
        b.ifEnd(if_c);
    }
    inline for (0..4) |j| {
        const sv = b.loadV4F32(b.addr2D(ts_h, b.uadd(v_row0, b.constU32(j)), b.constU32(DK), k_col0, 2));
        inline for (0..4) |ki| b.storeVar(st[j][ki], b.compositeExtract(tf32, sv, ki));
    }
    b.ifEnd(if_tload);

    const if_rgt0 = b.ifBegin(b.uGt(r, b.constU32(0)));
    b.workgroupBarrier();
    b.ifEnd(if_rgt0);

    const qkvg_row = b.addr2D(qkvg_ptr, r, qkvg_stride, b.constU32(0), 1);
    const rh_idx = b.uadd(b.umul(r, h_num), h);
    const lxr = b.addrOff(lx_base, b.mulU64(b.u32ToU64(rh_idx), b.constU64(HEAD_CH * 2)));

    // 1. Causal conv4 + SiLU + BF16 round into t_qkv
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        const x = b.loadBf16AsF32(b.addrU16(qkvg_row, b.loadVar(ch_qkv[c], tu32)));
        var acc = b.fmul(b.loadVar(win[c][0], tf32), b.loadVar(cw[c][0], tf32));
        acc = b.fma(b.loadVar(win[c][1], tf32), b.loadVar(cw[c][1], tf32), acc);
        acc = b.fma(b.loadVar(win[c][2], tf32), b.loadVar(cw[c][2], tf32), acc);
        acc = b.fma(x, b.loadVar(cw[c][3], tf32), acc);
        const lc = b.loadVar(ch_lc[c], tu32);
        b.storeWorkgroup(t_qkv, lc, nc.emitRoundBf16(&b, nc.emitSilu(&b, acc)));
        b.storeVar(win[c][0], b.loadVar(win[c][1], tf32));
        b.storeVar(win[c][1], b.loadVar(win[c][2], tf32));
        b.storeVar(win[c][2], x);
        const if_logx = b.ifBegin(b.logicalNot(commit));
        b.storeF32AsBf16(b.addrU16(lxr, lc), x);
        b.ifEnd(if_logx);
        b.ifEnd(if_c);
    }

    // 2. Decay (with configurable log-decay lower bound) & 3 betas (thread 0)
    const if_t0 = b.ifBegin(b.iEqual(t, b.constU32(0)));
    const d_in = b.loadBf16AsF32(b.addrU16(qkvg_row, b.uadd(d_off, h)));
    const log_g = b.fMax(b.fmul(neg_a, nc.emitSoftplus(&b, b.fadd(d_in, dt_b))), decay_lb);
    const ge = b.exp(log_g);
    b.storeWorkgroup(t_gb, b.constU32(0), ge);
    const b_base_off = b.uadd(b_off, b.umul(h, b.constU32(NH)));
    inline for (0..NH) |m| {
        const bm = nc.emitSigmoid(&b, b.loadBf16AsF32(b.addrU16(qkvg_row, b.uadd(b_base_off, b.constU32(m)))));
        b.storeWorkgroup(t_gb, b.constU32(1 + m), bm);
    }
    const if_logg = b.ifBegin(b.logicalNot(commit));
    b.storeF32(b.addrF32(lg_base, rh_idx), ge);
    b.ifEnd(if_logg);
    b.ifEnd(if_t0);

    b.workgroupBarrier();

    // 3. Apply decay
    const ge_r = b.loadWorkgroup(t_gb, b.constU32(0));
    inline for (0..4) |j| {
        inline for (0..4) |ki| {
            b.storeVar(st[j][ki], b.fmul(b.loadVar(st[j][ki], tf32), ge_r));
        }
    }

    // 4. 3-Householder rank-1 updates
    inline for (0..NH) |m| {
        const bm = b.loadWorkgroup(t_gb, b.constU32(1 + m));
        const k_lds_base = b.uadd(b.constU32(DK + m * DK), k_col0);
        var km: [4]u32 = undefined;
        var k_ss = b.constF32(0.0);
        inline for (0..4) |ki| {
            km[ki] = b.loadWorkgroup(t_qkv, b.uadd(k_lds_base, b.constU32(ki)));
            k_ss = b.fma(km[ki], km[ki], k_ss);
        }
        const k_inv = b.inverseSqrt(b.fadd(nc.reduceWave32Sum(&b, k_ss), b.constF32(1e-6)));
        inline for (0..4) |ki| km[ki] = b.fmul(km[ki], k_inv);

        const hm = b.uadd(b.umul(rh_idx, b.constU32(NH)), b.constU32(m));
        const if_logk = b.ifBegin(b.logicalAnd(b.logicalNot(commit), b.iEqual(sg, b.constU32(0))));
        const km_v4 = b.compositeConstruct(b.typeV4F32(), &.{ km[0], km[1], km[2], km[3] });
        b.storeV4F32(b.addr2D(lk_base, hm, b.constU32(DK), k_col0, 2), km_v4);
        b.ifEnd(if_logk);

        const v_lds_base = b.uadd(b.constU32(DK + NH * DK + m * DV), v_row0);
        const up_base = b.addr2D(lu_base, hm, b.constU32(DV), v_row0, 2);

        inline for (0..4) |j| {
            var dot_j = b.fmul(b.loadVar(st[j][0], tf32), km[0]);
            dot_j = b.fma(b.loadVar(st[j][1], tf32), km[1], dot_j);
            dot_j = b.fma(b.loadVar(st[j][2], tf32), km[2], dot_j);
            dot_j = b.fma(b.loadVar(st[j][3], tf32), km[3], dot_j);
            const kv_mem = nc.reduceWave32Sum(&b, dot_j);
            const vj = b.loadWorkgroup(t_qkv, b.uadd(v_lds_base, b.constU32(j)));
            const delta = b.fmul(b.fsub(vj, kv_mem), bm);
            inline for (0..4) |ki| {
                b.storeVar(st[j][ki], b.fma(delta, km[ki], b.loadVar(st[j][ki], tf32)));
            }
            const if_logu = b.ifBegin(b.logicalAnd(b.logicalNot(commit), b.iEqual(lane, b.constU32(0))));
            b.storeF32(b.addrF32(up_base, b.constU32(j)), delta);
            b.ifEnd(if_logu);
        }
    }

    // 5. L2-normalized Q readout + SiLU gate -> t_u
    var qn: [4]u32 = undefined;
    var q_ss = b.constF32(0.0);
    inline for (0..4) |ki| {
        qn[ki] = b.loadWorkgroup(t_qkv, b.uadd(k_col0, b.constU32(ki)));
        q_ss = b.fma(qn[ki], qn[ki], q_ss);
    }
    const q_inv = b.fmul(b.inverseSqrt(b.fadd(nc.reduceWave32Sum(&b, q_ss), b.constF32(1e-6))), b.constF32(Q_SCALE));
    inline for (0..4) |ki| qn[ki] = b.fmul(qn[ki], q_inv);

    const g_base = b.uadd(b.uadd(g_off, b.umul(h, b.constU32(DV))), v_row0);
    inline for (0..4) |j| {
        var dot_q = b.fmul(b.loadVar(st[j][0], tf32), qn[0]);
        dot_q = b.fma(b.loadVar(st[j][1], tf32), qn[1], dot_q);
        dot_q = b.fma(b.loadVar(st[j][2], tf32), qn[2], dot_q);
        dot_q = b.fma(b.loadVar(st[j][3], tf32), qn[3], dot_q);
        const oj = nc.emitRoundBf16(&b, nc.reduceWave32Sum(&b, dot_q));
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        const gj = b.loadBf16AsF32(b.addrU16(qkvg_row, b.uadd(g_base, b.constU32(j))));
        b.storeWorkgroup(t_u, b.uadd(v_row0, b.constU32(j)), b.fmul(oj, nc.emitSilu(&b, gj)));
        b.ifEnd(if_l0);
    }
    b.workgroupBarrier();

    // 6. 64-dim per-head RMSNorm in wave 0 -> write y[r, h*64 + 0..63]
    const if_sg0 = b.ifBegin(b.iEqual(sg, b.constU32(0)));
    const uv0 = b.loadWorkgroup(t_u, lane);
    const uv1 = b.loadWorkgroup(t_u, b.uadd(lane, b.constU32(32)));
    const tot_u = nc.reduceWave32Sum(&b, b.fma(uv0, uv0, b.fmul(uv1, uv1)));
    const rstd = b.inverseSqrt(b.fadd(b.fmul(tot_u, b.constF32(1.0 / @as(f32, @floatFromInt(DV)))), eps));
    const h_off = b.umul(h, b.constU32(DV));
    const yr = b.addr2D(y_ptr, r, y_stride, h_off, 1);
    const on0 = b.loadBf16AsF32(b.addrU16(o_norm_ptr, b.uadd(h_off, lane)));
    const on1 = b.loadBf16AsF32(b.addrU16(o_norm_ptr, b.uadd(h_off, b.uadd(lane, b.constU32(32)))));
    b.storeF32AsBf16(b.addrU16(yr, lane), b.fmul(b.fmul(uv0, rstd), on0));
    b.storeF32AsBf16(b.addrU16(yr, b.uadd(lane, b.constU32(32))), b.fmul(b.fmul(uv1, rstd), on1));
    b.ifEnd(if_sg0);

    // Optional Tree MTP DFS stack save AFTER step r
    const save_slot = b.shr32(op_r, b.constU32(4));
    const if_tsave = b.ifBegin(b.uGt(save_slot, b.constU32(0)));
    const sv_h = b.uadd(b.umul(b.usub(save_slot, b.constU32(1)), h_num), h);
    const ts_sh = b.addrOff(tree_s_base, b.mulU64(b.u32ToU64(sv_h), b.constU64(DV * DK * 4)));
    const tc_sh = b.addrOff(tree_c_base, b.mulU64(b.u32ToU64(sv_h), b.constU64(3 * HEAD_CH * 2)));
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        const lc = b.loadVar(ch_lc[c], tu32);
        inline for (0..3) |wi| b.storeF32AsBf16(b.addrU16(tc_sh, b.uadd(b.constU32(wi * HEAD_CH), lc)), b.loadVar(win[c][wi], tf32));
        b.ifEnd(if_c);
    }
    inline for (0..4) |j| {
        const sv = b.compositeConstruct(b.typeV4F32(), &.{
            b.loadVar(st[j][0], tf32),
            b.loadVar(st[j][1], tf32),
            b.loadVar(st[j][2], tf32),
            b.loadVar(st[j][3], tf32),
        });
        b.storeV4F32(b.addr2D(ts_sh, b.uadd(v_row0, b.constU32(j)), b.constU32(DK), k_col0, 2), sv);
    }
    b.ifEnd(if_tsave);

    b.loopContinue(lp_r);
    b.storeVar(r_v, b.uadd(r, b.constU32(1)));
    b.loopEnd(lp_r);

    // 7. Commit updated conv window and S matrix if commit == true
    const if_com = b.ifBegin(commit);
    inline for (0..2) |c| {
        const if_c = b.ifBegin(if (c == 0) b.constBool(true) else has_c1);
        const lc = b.loadVar(ch_lc[c], tu32);
        inline for (0..3) |wi| {
            b.storeF32AsBf16(b.addrU16(conv_head, b.uadd(b.constU32(wi * HEAD_CH), lc)), b.loadVar(win[c][wi], tf32));
        }
        b.ifEnd(if_c);
    }
    inline for (0..4) |j| {
        const sv = b.compositeConstruct(b.typeV4F32(), &.{
            b.loadVar(st[j][0], tf32),
            b.loadVar(st[j][1], tf32),
            b.loadVar(st[j][2], tf32),
            b.loadVar(st[j][3], tf32),
        });
        b.storeV4F32(b.addr2D(s_head, b.uadd(v_row0, b.constU32(j)), b.constU32(DK), k_col0, 2), sv);
    }
    b.ifEnd(if_com);

    return try b.finish();
}
