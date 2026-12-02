//! Embedding lookup and the per-head norm, RoPE and KV-cache write as SPIR-V.
const kernels_ops = @import("kernels_ops.zig");
const std = @import("std");
const Builder = kernels_ops.Builder;
const EmbedMode = kernels_ops.EmbedMode;
const ROPE_FLAG_INTERLEAVED = kernels_ops.ROPE_FLAG_INTERLEAVED;
const ROPE_FLAG_NORM_PLUS_ONE = kernels_ops.ROPE_FLAG_NORM_PLUS_ONE;
const ROPE_FLAG_NO_ROPE = kernels_ops.ROPE_FLAG_NO_ROPE;
const ROPE_FLAG_Q_STRIDED_GATE = kernels_ops.ROPE_FLAG_Q_STRIDED_GATE;
const ROPE_FLAG_V_NORM = kernels_ops.ROPE_FLAG_V_NORM;
const emitLoadWeightDynamic = kernels_ops.emitLoadWeightDynamic;
const emitWgSum = kernels_ops.emitWgSum;
const loadParamF32 = kernels_ops.loadParamF32;
const loadParamU32 = kernels_ops.loadParamU32;

pub fn buildEmbedLookup(a: std.mem.Allocator, mode: EmbedMode) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const tok_ids = b.loadSlot(0);
    const table_w = b.loadSlot(1);
    const scales = b.loadSlot(2);
    const biases = b.loadSlot(3);
    const out_f32 = b.loadSlot(4);
    const hidden = b.loadSlotU32Lo(5);
    const seq_len = b.loadSlotU32Hi(5);
    const raw_scale = b.loadSlotF32Lo(6);
    const scale_mult = b.select(tf32, b.fEq(raw_scale, b.constF32(0.0)), b.constF32(1.0), raw_scale);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, hidden), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(tok_ids, row));
    const tok64 = b.u32ToU64(tok);
    const h64 = b.u32ToU64(hidden);
    const col64 = b.u32ToU64(col);

    const val: u32 = switch (mode) {
        .bf16 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadBf16AsF32(b.addU64(table_w, b.shlU64(idx64, 1)));
        },
        .f16 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadF16AsF32(b.addU64(table_w, b.shlU64(idx64, 1)));
        },
        .f32 => blk: {
            const idx64 = b.addU64(b.mulU64(tok64, h64), col64);
            break :blk b.loadF32(b.addU64(table_w, b.shlU64(idx64, 2)));
        },
        .q4_g64_bf16, .q4_g64_f16 => blk: {
            const wpr64 = b.shrU(tu64, h64, b.constU64(3));
            const w_idx64 = b.addU64(b.mulU64(tok64, wpr64), b.u32ToU64(b.shr32(col, b.constU32(3))));
            const packed_w = b.loadU32(b.addU64(table_w, b.shlU64(w_idx64, 2)));
            const shift = b.shl32(b.and32(col, b.constU32(7)), b.constU32(2));
            const q = b.and32(b.shr32(packed_w, shift), b.constU32(0xF));
            const groups64 = b.shrU(tu64, h64, b.constU64(6));
            const sb_idx64 = b.addU64(b.mulU64(tok64, groups64), b.u32ToU64(b.shr32(col, b.constU32(6))));
            const sb_off = b.shlU64(sb_idx64, 1);
            const sc = if (mode == .q4_g64_bf16) b.loadBf16AsF32(b.addU64(scales, sb_off)) else b.loadF16AsF32(b.addU64(scales, sb_off));
            const bi = if (mode == .q4_g64_bf16) b.loadBf16AsF32(b.addU64(biases, sb_off)) else b.loadF16AsF32(b.addU64(biases, sb_off));
            break :blk b.fma(b.uToF(tf32, q), sc, bi);
        },
        .q8_g64_bf16, .q8_g64_f16 => blk: {
            const wpr64 = b.shrU(tu64, h64, b.constU64(2));
            const w_idx64 = b.addU64(b.mulU64(tok64, wpr64), b.u32ToU64(b.shr32(col, b.constU32(2))));
            const packed_w = b.loadU32(b.addU64(table_w, b.shlU64(w_idx64, 2)));
            const shift = b.shl32(b.and32(col, b.constU32(3)), b.constU32(3));
            const q = b.and32(b.shr32(packed_w, shift), b.constU32(0xFF));
            const groups64 = b.shrU(tu64, h64, b.constU64(6));
            const sb_idx64 = b.addU64(b.mulU64(tok64, groups64), b.u32ToU64(b.shr32(col, b.constU32(6))));
            const sb_off = b.shlU64(sb_idx64, 1);
            const sc = if (mode == .q8_g64_bf16) b.loadBf16AsF32(b.addU64(scales, sb_off)) else b.loadF16AsF32(b.addU64(scales, sb_off));
            const bi = if (mode == .q8_g64_bf16) b.loadBf16AsF32(b.addU64(biases, sb_off)) else b.loadF16AsF32(b.addU64(biases, sb_off));
            break :blk b.fma(b.uToF(tf32, q), sc, bi);
        },
    };

    const out_idx64 = b.addU64(b.mulU64(b.u32ToU64(row), h64), col64);
    b.storeF32(b.addU64(out_f32, b.shlU64(out_idx64, 2)), b.fmul(val, scale_mult));
    return try b.finish();
}

pub fn emitHeadRmsNormAndRope(
    b: *Builder,
    shared_vec: u32,
    shared_sq: u32,
    lid: u32,
    src_base: u32,
    norm_w_addr: u32,
    inv_freq_addr: u32,
    head_dim: u32,
    rope_dims: u32,
    half_r: u32,
    token_pos: u32,
    rope_theta: u32,
    eps: u32,
    norm_dtype: u32,
    mscale: u32,
    is_interleaved: u32,
    norm_plus_one: u32,
    do_rope: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp_ld = b.loopBegin();
    const d0 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ld, b.uLt(d0, head_dim));
    const v0 = b.loadF32(b.addrF32(src_base, d0));
    b.storeWorkgroup(shared_vec, d0, v0);
    b.storeVar(sq_v, b.fma(v0, v0, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ld);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_ld);

    const if_norm = b.ifBegin(b.iNotEqual(norm_w_addr, b.constU64(0)));
    const total_sq = emitWgSum(b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, head_dim));
    const wv = emitLoadWeightDynamic(b, norm_w_addr, dn, norm_dtype);
    const w_eff = b.select(tf32, norm_plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeWorkgroup(shared_vec, dn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dn), inv), w_eff));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_n);
    b.ifEnd(if_norm);

    b.workgroupBarrier();

    const if_rope = b.ifBegin(do_rope);
    const has_inv_freq = b.iNotEqual(inv_freq_addr, b.constU64(0));
    const inv_rope_dims = b.fdiv(b.constF32(1.0), b.uToF(tf32, rope_dims));
    const freq_v = b.declVar(tf32);

    b.storeVar(d_v, lid);
    const lp_r = b.loopBegin();
    const ri = b.loadVar(d_v, tu32);
    b.loopCond(lp_r, b.uLt(ri, half_r));
    var if_ifreq = b.ifBegin(has_inv_freq);
    b.storeVar(freq_v, b.loadF32(b.addrF32(inv_freq_addr, ri)));
    b.elseBegin(&if_ifreq);
    const neg_log_theta = b.fneg(b.log(rope_theta));
    const two_i = b.uToF(tf32, b.shl32(ri, b.constU32(1)));
    b.storeVar(freq_v, b.exp(b.fmul(b.fmul(neg_log_theta, two_i), inv_rope_dims)));
    b.ifEnd(if_ifreq);

    const angle = b.fmul(token_pos, b.loadVar(freq_v, tf32));
    const c = b.fmul(b.cos(angle), mscale);
    const s = b.fmul(b.sin(angle), mscale);
    const idx0 = b.select(tu32, is_interleaved, b.shl32(ri, b.constU32(1)), ri);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(b.shl32(ri, b.constU32(1)), b.constU32(1)), b.uadd(ri, half_r));
    const a_val = b.loadWorkgroup(shared_vec, idx0);
    const b_val = b.loadWorkgroup(shared_vec, idx1);
    b.storeWorkgroup(shared_vec, idx0, b.fsub(b.fmul(a_val, c), b.fmul(b_val, s)));
    b.storeWorkgroup(shared_vec, idx1, b.fadd(b.fmul(b_val, c), b.fmul(a_val, s)));
    b.loopContinue(lp_r);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_r);
    b.workgroupBarrier();
    b.ifEnd(if_rope);
}

pub fn buildRopeKvWrite(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_vec = b.declareWorkgroupArray(tf32, 512);
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const q_addr = b.loadSlot(0);
    const k_addr = b.loadSlot(1);
    const v_addr = b.loadSlot(2);
    const k_cache = b.loadSlot(3);
    const v_cache = b.loadSlot(4);
    const q_norm_w = b.loadSlot(5);
    const k_norm_w = b.loadSlot(6);
    const params = b.loadSlot(7);
    const inv_freq_addr = b.loadSlot(8);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const rope_dims = loadParamU32(&b, params, 12);
    const pos = loadParamU32(&b, params, 16);
    const seq_len = loadParamU32(&b, params, 20);
    const max_seq = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const rope_theta = loadParamF32(&b, params, 32);
    const eps = loadParamF32(&b, params, 36);
    const norm_dtype = loadParamU32(&b, params, 40);
    const raw_mscale = loadParamF32(&b, params, 44);

    const idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const total_heads = b.uadd(n_heads, n_kv_heads);
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, seq_len), b.uGe(idx, total_heads)));
    b.ret();
    b.ifEnd(oob);

    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_INTERLEAVED)), b.constU32(0));
    const norm_plus_one = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_NORM_PLUS_ONE)), b.constU32(0));
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const has_v_norm = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_V_NORM)), b.constU32(0));
    const no_rope = b.iNotEqual(b.and32(flags, b.constU32(ROPE_FLAG_NO_ROPE)), b.constU32(0));
    const mscale = b.select(tf32, b.fEq(raw_mscale, b.constF32(0.0)), b.constF32(1.0), raw_mscale);
    const token_pos = b.uToF(tf32, b.uadd(pos, row));
    const half_r = b.shr32(rope_dims, b.constU32(1));
    const do_rope = b.logicalAnd(b.logicalNot(no_rope), b.uGt(half_r, b.constU32(0)));

    var if_q = b.ifBegin(b.uLt(idx, n_heads));
    const q_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const q_head_idx = b.uadd(b.umul(row, n_heads), idx);
    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(q_head_idx), b.u32ToU64(q_stride)), 2));

    emitHeadRmsNormAndRope(
        &b,
        shared_vec,
        shared_sq,
        lid,
        q_base,
        q_norm_w,
        inv_freq_addr,
        head_dim,
        rope_dims,
        half_r,
        token_pos,
        rope_theta,
        eps,
        norm_dtype,
        mscale,
        is_interleaved,
        norm_plus_one,
        do_rope,
    );

    const dq_v = b.declVarInit(tu32, lid);
    const lp_wq = b.loopBegin();
    const dq = b.loadVar(dq_v, tu32);
    b.loopCond(lp_wq, b.uLt(dq, head_dim));
    b.storeF32(b.addrF32(q_base, dq), b.loadWorkgroup(shared_vec, dq));
    b.loopContinue(lp_wq);
    b.storeVar(dq_v, b.uadd(b.loadVar(dq_v, tu32), b.constU32(64)));
    b.loopEnd(lp_wq);

    b.elseBegin(&if_q);

    const kh = b.usub(idx, n_heads);
    const kv_in_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(row, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_base = b.addU64(k_addr, b.shlU64(kv_in_idx, 2));
    const v_base = b.addU64(v_addr, b.shlU64(kv_in_idx, 2));

    emitHeadRmsNormAndRope(
        &b,
        shared_vec,
        shared_sq,
        lid,
        k_base,
        k_norm_w,
        inv_freq_addr,
        head_dim,
        rope_dims,
        half_r,
        token_pos,
        rope_theta,
        eps,
        norm_dtype,
        mscale,
        is_interleaved,
        norm_plus_one,
        do_rope,
    );

    const dst_pos = b.uadd(pos, row);
    const in_cache = b.logicalOr(b.iEqual(max_seq, b.constU32(0)), b.uLt(dst_pos, max_seq));
    const if_in_cache = b.ifBegin(in_cache);
    const cache_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(dst_pos, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_dst = b.addU64(k_cache, b.shlU64(cache_idx, 1));
    const v_dst = b.addU64(v_cache, b.shlU64(cache_idx, 1));

    const dk_v = b.declVarInit(tu32, lid);
    const lp_wk = b.loopBegin();
    const dkw = b.loadVar(dk_v, tu32);
    b.loopCond(lp_wk, b.uLt(dkw, head_dim));
    b.storeF32AsF16(b.addrF16(k_dst, dkw), b.loadWorkgroup(shared_vec, dkw));
    b.loopContinue(lp_wk);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_wk);

    var if_vn = b.ifBegin(has_v_norm);
    b.workgroupBarrier();
    const vsq_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(dk_v, lid);
    const lp_vl = b.loopBegin();
    const dvl = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vl, b.uLt(dvl, head_dim));
    const vv = b.loadF32(b.addrF32(v_base, dvl));
    b.storeWorkgroup(shared_vec, dvl, vv);
    b.storeVar(vsq_v, b.fma(vv, vv, b.loadVar(vsq_v, tf32)));
    b.loopContinue(lp_vl);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vl);
    const total_vsq = emitWgSum(&b, b.loadVar(vsq_v, tf32), 64, lid, shared_sq);
    const vinv = b.inverseSqrt(b.fadd(b.fdiv(total_vsq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(dk_v, lid);
    const lp_vs = b.loopBegin();
    const dvs = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vs, b.uLt(dvs, head_dim));
    b.storeF32AsF16(b.addrF16(v_dst, dvs), b.fmul(b.loadWorkgroup(shared_vec, dvs), vinv));
    b.loopContinue(lp_vs);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vs);
    b.elseBegin(&if_vn);
    b.storeVar(dk_v, lid);
    const lp_vc = b.loopBegin();
    const dvc = b.loadVar(dk_v, tu32);
    b.loopCond(lp_vc, b.uLt(dvc, head_dim));
    b.storeF32AsF16(b.addrF16(v_dst, dvc), b.loadF32(b.addrF32(v_base, dvc)));
    b.loopContinue(lp_vc);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vc);
    b.ifEnd(if_vn);
    b.ifEnd(if_in_cache);

    b.ifEnd(if_q);
    return try b.finish();
}
