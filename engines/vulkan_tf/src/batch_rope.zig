const common = @import("batch_shader_common.zig");
const std = common.std;
const gpu = common.gpu;
const os = common.os;
const spv = common.spv;
const cfg_mod = common.cfg_mod;
const w_mod = common.w_mod;
const model_mod = common.model_mod;
const kops = common.kops;
const samp_mod = common.samp_mod;
const Builder = common.Builder;
const Buffer = common.Buffer;
const BufferRef = common.BufferRef;
const Pipeline = common.Pipeline;
const Model = common.Model;
const ModelConfig = common.ModelConfig;
const ModelWeights = common.ModelWeights;
const LinearWeight = common.LinearWeight;
const NormWeight = common.NormWeight;
const ceilDiv = common.ceilDiv;
const ForkRopeParams = common.ForkRopeParams;
const ForkAttnParams = common.ForkAttnParams;
const BatchGdnConvParams = common.BatchGdnConvParams;
const BatchGdnRecParams = common.BatchGdnRecParams;
const loadParamU32 = common.loadParamU32;
const loadParamF32 = common.loadParamF32;
const emitLoadWeightDynamic = common.emitLoadWeightDynamic;
const emitSilu = common.emitSilu;
const emitSigmoid = common.emitSigmoid;
const emitWave32Sum = common.emitWave32Sum;
const emitWgSum = common.emitWgSum;
const emitHeadNormRope = common.emitHeadNormRope;

pub fn buildRopeKvWriteForked(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_vec = b.declareWorkgroupArray(tf32, 512);
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const q_addr = b.loadSlot(0);
    const k_addr = b.loadSlot(1);
    const v_addr = b.loadSlot(2);
    const k_suffix = b.loadSlot(3);
    const v_suffix = b.loadSlot(4);
    const q_norm_w = b.loadSlot(5);
    const k_norm_w = b.loadSlot(6);
    const inv_freq = b.loadSlot(7);
    const positions_u32 = b.loadSlot(8);
    const kv_slots_u32 = b.loadSlot(9);
    const row_streams_u32 = b.loadSlot(10);
    const params = b.loadSlot(11);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const rope_dims = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 16);
    const max_suffix = loadParamU32(&b, params, 20);
    const suffix_stream_elems = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const eps = loadParamF32(&b, params, 32);
    const norm_dtype = loadParamU32(&b, params, 36);
    const raw_mscale = loadParamF32(&b, params, 40);

    const idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.uGe(idx, b.uadd(n_heads, n_kv_heads))));
    b.ret();
    b.ifEnd(oob);

    const is_interleaved = b.iNotEqual(b.and32(flags, b.constU32(kops.ROPE_FLAG_INTERLEAVED)), b.constU32(0));
    const norm_plus_one = b.iNotEqual(b.and32(flags, b.constU32(kops.ROPE_FLAG_NORM_PLUS_ONE)), b.constU32(0));
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(kops.ROPE_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const has_v_norm = b.iNotEqual(b.and32(flags, b.constU32(kops.ROPE_FLAG_V_NORM)), b.constU32(0));
    const no_rope = b.iNotEqual(b.and32(flags, b.constU32(kops.ROPE_FLAG_NO_ROPE)), b.constU32(0));
    const mscale = b.select(tf32, b.fEq(raw_mscale, b.constF32(0.0)), b.constF32(1.0), raw_mscale);

    const token_pos = b.uToF(tf32, b.loadU32(b.addrU32(positions_u32, row)));
    const half_r = b.shr32(rope_dims, b.constU32(1));
    const do_rope = b.logicalAnd(b.logicalNot(no_rope), b.uGt(half_r, b.constU32(0)));

    var if_q = b.ifBegin(b.uLt(idx, n_heads));
    const q_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, n_heads), idx)), b.u32ToU64(q_stride)), 2));
    emitHeadNormRope(&b, shared_vec, shared_sq, lid, q_base, q_norm_w, inv_freq, head_dim, half_r, token_pos, eps, norm_dtype, mscale, is_interleaved, norm_plus_one, do_rope);

    const dq_v = b.declVarInit(tu32, lid);
    const lp_q = b.loopBegin();
    const dq = b.loadVar(dq_v, tu32);
    b.loopCond(lp_q, b.uLt(dq, head_dim));
    b.storeF32(b.addrF32(q_base, dq), b.loadWorkgroup(shared_vec, dq));
    b.loopContinue(lp_q);
    b.storeVar(dq_v, b.uadd(b.loadVar(dq_v, tu32), b.constU32(64)));
    b.loopEnd(lp_q);

    b.elseBegin(&if_q);

    const kh = b.usub(idx, n_heads);
    const kv_in_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(row, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_base = b.addU64(k_addr, b.shlU64(kv_in_idx, 2));
    const v_base = b.addU64(v_addr, b.shlU64(kv_in_idx, 2));
    emitHeadNormRope(&b, shared_vec, shared_sq, lid, k_base, k_norm_w, inv_freq, head_dim, half_r, token_pos, eps, norm_dtype, mscale, is_interleaved, norm_plus_one, do_rope);

    const dst_slot = b.loadU32(b.addrU32(kv_slots_u32, row));
    const sid = b.loadU32(b.addrU32(row_streams_u32, row));
    const if_in = b.ifBegin(b.uLt(dst_slot, max_suffix));
    const stream_elem = b.mulU64(b.u32ToU64(sid), b.u32ToU64(suffix_stream_elems));
    const slot_elem = b.mulU64(b.u32ToU64(b.uadd(b.umul(dst_slot, n_kv_heads), kh)), b.u32ToU64(head_dim));
    const total_off = b.shlU64(b.addU64(stream_elem, slot_elem), 1);
    const k_dst = b.addU64(k_suffix, total_off);
    const v_dst = b.addU64(v_suffix, total_off);

    const dk_v = b.declVarInit(tu32, lid);
    const lp_k = b.loopBegin();
    const dkw = b.loadVar(dk_v, tu32);
    b.loopCond(lp_k, b.uLt(dkw, head_dim));
    b.storeF32AsF16(b.addrF16(k_dst, dkw), b.loadWorkgroup(shared_vec, dkw));
    b.loopContinue(lp_k);
    b.storeVar(dk_v, b.uadd(b.loadVar(dk_v, tu32), b.constU32(64)));
    b.loopEnd(lp_k);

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
    b.ifEnd(if_in);

    b.ifEnd(if_q);
    return try b.finish();
}

// Forked-prefix GQA FlashAttention over [shared_prefix | per-stream suffix]. Grid: (n_heads, rows, 1).
