// Prefix-forked lockstep multi-stream batching engine (up to 16 concurrent streams) on Vulkan SPIR-V.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const spv = @import("spv.zig");
const cfg_mod = @import("config.zig");
const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const kops = @import("kernels_ops.zig");
const samp_mod = @import("sampler.zig");

const Builder = spv.Builder;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const Model = model_mod.Model;
const ModelConfig = cfg_mod.ModelConfig;
const ModelWeights = w_mod.ModelWeights;
const LinearWeight = w_mod.LinearWeight;
const NormWeight = w_mod.NormWeight;
const ceilDiv = kops.ceilDiv;

pub const max_streams: usize = 16;

pub const StreamSpec = struct {
    delta_tokens: []const u32,
    max_tokens: u32 = 256,
    sampling: samp_mod.SamplingParams = .{},
};

pub const WaveStats = struct {
    num_streams: usize = 0,
    prefix_tokens: usize = 0,
    cached_tokens: usize = 0,
    total_generated: usize = 0,
    prefill_ms: f64 = 0.0,
    fork_ms: f64 = 0.0,
    delta_prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    decode_steps: usize = 0,
    per_stream_tokens: [max_streams]usize = @splat(0),

    pub fn decodeTokPerSec(self: WaveStats) f64 {
        return if (self.decode_ms > 0.0)
            @as(f64, @floatFromInt(self.total_generated)) / (self.decode_ms / 1e3)
        else
            0.0;
    }

    pub fn e2eTokPerSec(self: WaveStats) f64 {
        const total = self.prefill_ms + self.fork_ms + self.delta_prefill_ms + self.decode_ms;
        return if (total > 0.0)
            @as(f64, @floatFromInt(self.total_generated)) / (total / 1e3)
        else
            0.0;
    }
};

pub const StreamTokenCallback = *const fn (ctx: ?*anyopaque, stream_idx: usize, tok_id: u32) bool;

// Compute longest common token prefix across multiple prompts for automatic prefix sharing.
pub fn longestCommonPrefix(prompts: []const []const u32) usize {
    if (prompts.len == 0) return 0;
    var min_len = prompts[0].len;
    for (prompts[1..]) |p| {
        if (p.len < min_len) min_len = p.len;
    }
    var lcp: usize = 0;
    while (lcp < min_len) : (lcp += 1) {
        const tok = prompts[0][lcp];
        for (prompts[1..]) |p| {
            if (p[lcp] != tok) return lcp;
        }
    }
    return lcp;
}

const ForkRopeParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    rows: u32,
    max_suffix: u32,
    suffix_stream_elems: u32,
    flags: u32,
    eps: f32,
    norm_dtype: u32,
    rope_mscale: f32,
    _pad: u32 = 0,
};

const ForkAttnParams = extern struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rows: u32,
    prefix_len: u32,
    suffix_stream_elems: u32,
    sliding_window: u32,
    flags: u32,
    scale: f32,
    softcap: f32,
};

const BatchGdnConvParams = extern struct {
    qkv_dim: u32,
    rows: u32,
    conv_stream_elems: u32,
    w_dtype: u32,
};

const BatchGdnRecParams = extern struct {
    nk: u32,
    nv: u32,
    dk: u32,
    dv: u32,
    rows: u32,
    state_stream_elems: u32,
    dt_bias_dtype: u32,
    flags: u32,
};

fn loadParamU32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadU32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn loadParamF32(b: *Builder, params_addr: u32, byte_off: u32) u32 {
    return b.loadF32(if (byte_off == 0) params_addr else b.addrOff(params_addr, b.constU64(byte_off)));
}

fn emitLoadWeightDynamic(b: *Builder, base_addr: u32, idx_u32: u32, dtype_u32: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVar(tf32);
    var if0 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(0)));
    b.storeVar(out_v, b.loadF32(b.addrF32(base_addr, idx_u32)));
    b.elseBegin(&if0);
    var if1 = b.ifBegin(b.iEqual(dtype_u32, b.constU32(1)));
    b.storeVar(out_v, b.loadF16AsF32(b.addrF16(base_addr, idx_u32)));
    b.elseBegin(&if1);
    b.storeVar(out_v, b.loadBf16AsF32(b.addrU16(base_addr, idx_u32)));
    b.ifEnd(if1);
    b.ifEnd(if0);
    return b.loadVar(out_v, tf32);
}

fn emitSilu(b: *Builder, x: u32) u32 {
    return b.fdiv(x, b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitWave32Sum(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var acc = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
    }
    return acc;
}

fn emitWgSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_sq: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_sq, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_sq, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    return b.loadWorkgroup(shared_sq, b.constU32(0));
}

fn emitHeadNormRope(
    b: *Builder,
    shared_vec: u32,
    shared_sq: u32,
    lid: u32,
    vec_base: u32,
    norm_w: u32,
    inv_freq: u32,
    head_dim: u32,
    half_r: u32,
    token_pos: u32,
    eps: u32,
    norm_dtype: u32,
    mscale: u32,
    is_interleaved: u32,
    norm_plus_one: u32,
    do_rope: u32,
) void {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const d_v = b.declVarInit(tu32, lid);
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));

    const lp_l = b.loopBegin();
    const dl = b.loadVar(d_v, tu32);
    b.loopCond(lp_l, b.uLt(dl, head_dim));
    const v = b.loadF32(b.addrF32(vec_base, dl));
    b.storeWorkgroup(shared_vec, dl, v);
    b.storeVar(sq_v, b.fma(v, v, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_l);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_l);

    const if_nm = b.ifBegin(b.iNotEqual(norm_w, b.constU64(0)));
    const tot_sq = emitWgSum(b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(tot_sq, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, head_dim));
    const wv = emitLoadWeightDynamic(b, norm_w, dn, norm_dtype);
    const we = b.select(tf32, norm_plus_one, b.fadd(wv, b.constF32(1.0)), wv);
    b.storeWorkgroup(shared_vec, dn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dn), inv), we));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_n);
    b.ifEnd(if_nm);
    b.workgroupBarrier();

    const if_rp = b.ifBegin(do_rope);
    b.storeVar(d_v, lid);
    const lp_r = b.loopBegin();
    const dr = b.loadVar(d_v, tu32);
    b.loopCond(lp_r, b.uLt(dr, half_r));
    const ang = b.fmul(token_pos, b.loadF32(b.addrF32(inv_freq, dr)));
    const cs = b.fmul(b.cos(ang), mscale);
    const sn = b.fmul(b.sin(ang), mscale);
    const idx0 = b.select(tu32, is_interleaved, b.shl32(dr, b.constU32(1)), dr);
    const idx1 = b.select(tu32, is_interleaved, b.uadd(idx0, b.constU32(1)), b.uadd(dr, half_r));
    const x0 = b.loadWorkgroup(shared_vec, idx0);
    const x1 = b.loadWorkgroup(shared_vec, idx1);
    b.storeWorkgroup(shared_vec, idx0, b.fsub(b.fmul(x0, cs), b.fmul(x1, sn)));
    b.storeWorkgroup(shared_vec, idx1, b.fadd(b.fmul(x1, cs), b.fmul(x0, sn)));
    b.loopContinue(lp_r);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_r);
    b.ifEnd(if_rp);
    b.workgroupBarrier();
}

// Per-row forked RoPE + Q/K RMSNorm + per-stream suffix KV write. Grid: (n_heads + n_kv_heads, rows, 1).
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
pub fn buildGqaAttnForked(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tbool = b.typeBool();

    const shared_m = b.declareWorkgroupArray(tf32, 4);
    const shared_l = b.declareWorkgroupArray(tf32, 4);
    const shared_acc = b.declareWorkgroupArray(tf32, 2048);

    const q_addr = b.loadSlot(0);
    const k_prefix = b.loadSlot(1);
    const v_prefix = b.loadSlot(2);
    const k_suffix = b.loadSlot(3);
    const v_suffix = b.loadSlot(4);
    const seq_lens_u32 = b.loadSlot(5);
    const row_streams_u32 = b.loadSlot(6);
    const out_addr = b.loadSlot(7);
    const gate_addr = b.loadSlot(8);
    const params = b.loadSlot(9);

    const n_heads = loadParamU32(&b, params, 0);
    const n_kv_heads = loadParamU32(&b, params, 4);
    const head_dim = loadParamU32(&b, params, 8);
    const rows = loadParamU32(&b, params, 12);
    const prefix_len = loadParamU32(&b, params, 16);
    const suffix_stream_elems = loadParamU32(&b, params, 20);
    const sliding_window = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const scale = loadParamF32(&b, params, 32);
    const softcap = loadParamF32(&b, params, 36);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, n_heads), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const ratio = b.uMax(tu32, b.udiv32(n_heads, n_kv_heads), b.constU32(1));
    const kv_head = b.udiv32(head, ratio);
    const q_strided_gate = b.iNotEqual(b.and32(flags, b.constU32(kops.ATTN_FLAG_Q_STRIDED_GATE)), b.constU32(0));
    const q_head_stride = b.select(tu32, q_strided_gate, b.shl32(head_dim, b.constU32(1)), head_dim);
    const head_linear = b.uadd(b.umul(row, n_heads), head);

    const q_base = b.addU64(q_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));
    const out_base = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(head_dim)), 2));
    const gate_base = b.addU64(gate_addr, b.shlU64(b.mulU64(b.u32ToU64(head_linear), b.u32ToU64(q_head_stride)), 2));

    const sid = b.loadU32(b.addrU32(row_streams_u32, row));
    const suffix_len = b.loadU32(b.addrU32(seq_lens_u32, row));
    const total_kv = b.uadd(prefix_len, suffix_len);
    const use_sw = b.logicalAnd(b.uGt(sliding_window, b.constU32(0)), b.uGt(total_kv, sliding_window));
    const sw_start = b.select(tu32, use_sw, b.usub(total_kv, sliding_window), b.constU32(0));

    const kv_row_stride64 = b.u32ToU64(b.umul(n_kv_heads, head_dim));
    const kh_off64 = b.u32ToU64(b.umul(kv_head, head_dim));
    const stream_byte_off = b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(suffix_stream_elems)), 1);
    const ks_stream = b.addU64(k_suffix, stream_byte_off);
    const vs_stream = b.addU64(v_suffix, stream_byte_off);
    const has_softcap = b.fGt(softcap, b.constF32(0.0));

    const wy_base = b.umul(wy, head_dim);
    const d_v = b.declVarInit(tu32, lane);
    const lp_z = b.loopBegin();
    const dz = b.loadVar(d_v, tu32);
    b.loopCond(lp_z, b.uLt(dz, head_dim));
    b.storeWorkgroup(shared_acc, b.uadd(wy_base, dz), b.constF32(0.0));
    b.loopContinue(lp_z);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const dot_v = b.declVar(tf32);
    const score_v = b.declVar(tf32);
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const kp_v = b.declVar(b.typeU64());
    const vp_v = b.declVar(b.typeU64());

    const t_v = b.declVarInit(tu32, b.uadd(sw_start, wy));
    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, total_kv));

    var if_p = b.ifBegin(b.uLt(t, prefix_len));
    const pe = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(t), kv_row_stride64), kh_off64), 1);
    b.storeVar(kp_v, b.addU64(k_prefix, pe));
    b.storeVar(vp_v, b.addU64(v_prefix, pe));
    b.elseBegin(&if_p);
    const st_idx = b.usub(t, prefix_len);
    const se = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(st_idx), kv_row_stride64), kh_off64), 1);
    b.storeVar(kp_v, b.addU64(ks_stream, se));
    b.storeVar(vp_v, b.addU64(vs_stream, se));
    b.ifEnd(if_p);

    const kp = b.loadVar(kp_v, b.typeU64());
    const vp = b.loadVar(vp_v, b.typeU64());

    b.storeVar(dot_v, b.constF32(0.0));
    b.storeVar(d_v, lane);
    const lp_d = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    b.loopCond(lp_d, b.uLt(dd, head_dim));
    const qd = b.fmul(b.loadF32(b.addrF32(q_base, dd)), scale);
    const kd = b.loadF16AsF32(b.addrF16(kp, dd));
    b.storeVar(dot_v, b.fma(qd, kd, b.loadVar(dot_v, tf32)));
    b.loopContinue(lp_d);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_d);

    b.storeVar(score_v, emitWave32Sum(&b, b.loadVar(dot_v, tf32)));
    const if_sc = b.ifBegin(has_softcap);
    const raw_sc = b.loadVar(score_v, tf32);
    const clamped = b.fClamp(b.fdiv(raw_sc, softcap), b.constF32(-15.0), b.constF32(15.0));
    b.storeVar(score_v, b.fmul(softcap, b.tanh(clamped)));
    b.ifEnd(if_sc);

    const sc = b.loadVar(score_v, tf32);
    const cur_m = b.loadVar(m_v, tf32);
    const cur_l = b.loadVar(l_v, tf32);
    var if_first = b.ifBegin(b.fEq(cur_l, b.constF32(0.0)));
    b.storeVar(m_v, sc);
    b.storeVar(l_v, b.constF32(1.0));
    b.storeVar(alpha_v, b.constF32(0.0));
    b.storeVar(prob_v, b.constF32(1.0));
    b.elseBegin(&if_first);
    const new_m = b.fMax(cur_m, sc);
    const a_val = b.exp(b.fsub(cur_m, new_m));
    const p_val = b.exp(b.fsub(sc, new_m));
    b.storeVar(m_v, new_m);
    b.storeVar(l_v, b.fma(cur_l, a_val, p_val));
    b.storeVar(alpha_v, a_val);
    b.storeVar(prob_v, p_val);
    b.ifEnd(if_first);

    const alpha = b.loadVar(alpha_v, tf32);
    const prob = b.loadVar(prob_v, tf32);
    b.storeVar(d_v, lane);
    const lp_v = b.loopBegin();
    const dv = b.loadVar(d_v, tu32);
    b.loopCond(lp_v, b.uLt(dv, head_dim));
    const a_idx = b.uadd(wy_base, dv);
    const prev_a = b.loadWorkgroup(shared_acc, a_idx);
    const vv = b.loadF16AsF32(b.addrF16(vp, dv));
    b.storeWorkgroup(shared_acc, a_idx, b.fma(prev_a, alpha, b.fmul(prob, vv)));
    b.loopContinue(lp_v);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_v);

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_t);

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_m, wy, b.loadVar(m_v, tf32));
    b.storeWorkgroup(shared_l, wy, b.loadVar(l_v, tf32));
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-3.4028234e38);
    var found = b.constBool(false);
    inline for (0..4) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        const next_gm = b.select(tf32, found, b.fMax(gm, ms[s]), ms[s]);
        gm = b.select(tf32, pos_l, next_gm, gm);
        found = b.select(tbool, pos_l, b.constBool(true), found);
    }
    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..4) |s| ws[s] = b.fmul(ws[s], inv_l);

    const out_v = b.declVar(tf32);
    const has_gate = b.iNotEqual(gate_addr, b.constU64(0));
    b.storeVar(d_v, lane);
    const lp_o = b.loopBegin();
    const dout = b.loadVar(d_v, tu32);
    b.loopCond(lp_o, b.uLt(dout, head_dim));
    var o = b.fmul(b.loadWorkgroup(shared_acc, dout), ws[0]);
    inline for (1..4) |s| {
        const s_off = b.uadd(b.umul(b.constU32(@intCast(s)), head_dim), dout);
        o = b.fma(b.loadWorkgroup(shared_acc, s_off), ws[s], o);
    }
    b.storeVar(out_v, o);
    const if_g = b.ifBegin(has_gate);
    const gv = b.loadF32(b.addrF32(gate_base, dout));
    b.storeVar(out_v, b.fmul(b.loadVar(out_v, tf32), emitSigmoid(&b, gv)));
    b.ifEnd(if_g);
    b.storeF32(b.addrF32(out_base, dout), b.loadVar(out_v, tf32));
    b.loopContinue(lp_o);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(32)));
    b.loopEnd(lp_o);
    b.ifEnd(if_w0);

    return try b.finish();
}

// Batched 1-step GDN Conv1d + SiLU across active streams. Grid: (ceil(qkv_dim/256), rows, 1).
pub fn buildGdnConv1dBatched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const qkv_in = b.loadSlot(0);
    const conv_states = b.loadSlot(1);
    const conv_w = b.loadSlot(2);
    const qkv_out = b.loadSlot(3);
    const row_streams = b.loadSlot(4);
    const params = b.loadSlot(5);

    const qkv_dim = loadParamU32(&b, params, 0);
    const rows = loadParamU32(&b, params, 4);
    const conv_stream_elems = loadParamU32(&b, params, 8);
    const w_dtype = loadParamU32(&b, params, 12);

    const c = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(c, qkv_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const sid = b.loadU32(b.addrU32(row_streams, row));
    const st_base = b.addU64(conv_states, b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(conv_stream_elems)), 2));

    const w_base = b.shl32(c, b.constU32(2));
    const w0 = emitLoadWeightDynamic(&b, conv_w, w_base, w_dtype);
    const w1 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(1)), w_dtype);
    const w2 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(2)), w_dtype);
    const w3 = emitLoadWeightDynamic(&b, conv_w, b.uadd(w_base, b.constU32(3)), w_dtype);

    const st0 = b.addrF32(st_base, c);
    const st1 = b.addrF32(st_base, b.uadd(qkv_dim, c));
    const st2 = b.addrF32(st_base, b.uadd(b.shl32(qkv_dim, b.constU32(1)), c));
    const h0 = b.loadF32(st0);
    const h1 = b.loadF32(st1);
    const h2 = b.loadF32(st2);
    const x = b.loadF32(b.addr2D(qkv_in, row, qkv_dim, c, 2));

    const acc = b.fma(h0, w0, b.fma(h1, w1, b.fma(h2, w2, b.fmul(x, w3))));
    b.storeF32(b.addr2D(qkv_out, row, qkv_dim, c, 2), emitSilu(&b, acc));
    b.storeF32(st0, h1);
    b.storeF32(st1, h2);
    b.storeF32(st2, x);

    return try b.finish();
}

// Batched 1-step GDN recurrence across active streams. Grid: (ceil(dv/4), nv, rows).
pub fn buildGdnRecurrenceBatched(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const qkv_conv = b.loadSlot(0);
    const a_in = b.loadSlot(1);
    const b_in = b.loadSlot(2);
    const a_log = b.loadSlot(3);
    const dt_bias = b.loadSlot(4);
    const states_addr = b.loadSlot(5);
    const out_addr = b.loadSlot(6);
    const row_streams = b.loadSlot(7);
    const params = b.loadSlot(8);

    const nk = loadParamU32(&b, params, 0);
    const nv = loadParamU32(&b, params, 4);
    const dk = loadParamU32(&b, params, 8);
    const dv = loadParamU32(&b, params, 12);
    const rows = loadParamU32(&b, params, 16);
    const state_stream_elems = loadParamU32(&b, params, 20);
    const dt_bias_dtype = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);

    const first_v = b.shl32(b.workgroupIdX(), b.constU32(2));
    const vhead = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(vhead, nv), b.uGe(first_v, dv)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const sid = b.loadU32(b.addrU32(row_streams, row));
    const state_addr = b.addU64(states_addr, b.shlU64(b.mulU64(b.u32ToU64(sid), b.u32ToU64(state_stream_elems)), 2));

    const nk_dk = b.umul(nk, dk);
    const two_nk_dk = b.shl32(nk_dk, b.constU32(1));
    const qkv_stride = b.uadd(two_nk_dk, b.umul(nv, dv));
    const ratio = b.uMax(tu32, b.udiv32(nv, nk), b.constU32(1));
    const khead = b.udiv32(vhead, ratio);
    const do_l2 = b.iEqual(b.and32(flags, b.constU32(kops.GDN_FLAG_SKIP_L2_NORM)), b.constU32(0));
    const dk_f = b.uToF(tf32, dk);
    const inv_dk = b.fdiv(b.constF32(1.0), dk_f);
    const rsqrt_dk = b.inverseSqrt(dk_f);

    const exp_a_log = b.exp(b.loadF32(b.addrF32(a_log, vhead)));
    const dt_bias_val = emitLoadWeightDynamic(&b, dt_bias, vhead, dt_bias_dtype);

    const d_idx = [4]u32{
        lane,
        b.uadd(lane, b.constU32(32)),
        b.uadd(lane, b.constU32(64)),
        b.uadd(lane, b.constU32(96)),
    };
    const d_in = [4]u32{
        b.uLt(d_idx[0], dk),
        b.uLt(d_idx[1], dk),
        b.uLt(d_idx[2], dk),
        b.uLt(d_idx[3], dk),
    };

    const row_qkv_base = b.addU64(qkv_conv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(qkv_stride)), 2));
    const q_row_ptr = b.addrF32(row_qkv_base, b.umul(khead, dk));
    const k_row_ptr = b.addrF32(row_qkv_base, b.uadd(nk_dk, b.umul(khead, dk)));
    const v_row_ptr = b.addrF32(row_qkv_base, b.uadd(two_nk_dk, b.umul(vhead, dv)));

    var q_vars: [4]u32 = undefined;
    var k_vars: [4]u32 = undefined;
    inline for (0..4) |pi| {
        q_vars[pi] = b.declVarInit(tf32, b.constF32(0.0));
        k_vars[pi] = b.declVarInit(tf32, b.constF32(0.0));
        const if_d = b.ifBegin(d_in[pi]);
        b.storeVar(q_vars[pi], b.loadF32(b.addrF32(q_row_ptr, d_idx[pi])));
        b.storeVar(k_vars[pi], b.loadF32(b.addrF32(k_row_ptr, d_idx[pi])));
        b.ifEnd(if_d);
    }

    const if_l2 = b.ifBegin(do_l2);
    const q0 = b.loadVar(q_vars[0], tf32);
    const q1 = b.loadVar(q_vars[1], tf32);
    const q2 = b.loadVar(q_vars[2], tf32);
    const q3 = b.loadVar(q_vars[3], tf32);
    const sq_q = emitWave32Sum(&b, b.fma(q0, q0, b.fma(q1, q1, b.fma(q2, q2, b.fmul(q3, q3)))));
    const scale_q = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_q, dk_f), b.constF32(1e-6))), inv_dk);
    b.storeVar(q_vars[0], b.fmul(q0, scale_q));
    b.storeVar(q_vars[1], b.fmul(q1, scale_q));
    b.storeVar(q_vars[2], b.fmul(q2, scale_q));
    b.storeVar(q_vars[3], b.fmul(q3, scale_q));

    const k0 = b.loadVar(k_vars[0], tf32);
    const k1 = b.loadVar(k_vars[1], tf32);
    const k2 = b.loadVar(k_vars[2], tf32);
    const k3 = b.loadVar(k_vars[3], tf32);
    const sq_k = emitWave32Sum(&b, b.fma(k0, k0, b.fma(k1, k1, b.fma(k2, k2, b.fmul(k3, k3)))));
    const scale_k = b.fmul(b.inverseSqrt(b.fadd(b.fdiv(sq_k, dk_f), b.constF32(1e-6))), rsqrt_dk);
    b.storeVar(k_vars[0], b.fmul(k0, scale_k));
    b.storeVar(k_vars[1], b.fmul(k1, scale_k));
    b.storeVar(k_vars[2], b.fmul(k2, scale_k));
    b.storeVar(k_vars[3], b.fmul(k3, scale_k));
    b.ifEnd(if_l2);

    const qv = [4]u32{
        b.loadVar(q_vars[0], tf32),
        b.loadVar(q_vars[1], tf32),
        b.loadVar(q_vars[2], tf32),
        b.loadVar(q_vars[3], tf32),
    };
    const kv = [4]u32{
        b.loadVar(k_vars[0], tf32),
        b.loadVar(k_vars[1], tf32),
        b.loadVar(k_vars[2], tf32),
        b.loadVar(k_vars[3], tf32),
    };

    const av = b.loadF32(b.addr2D(a_in, row, nv, vhead, 2));
    const bv = b.loadF32(b.addr2D(b_in, row, nv, vhead, 2));
    const shifted = b.fadd(av, dt_bias_val);
    const sp = b.fadd(b.fMax(shifted, b.constF32(0.0)), b.log(b.fadd(b.constF32(1.0), b.exp(b.fneg(b.fAbs(shifted))))));
    const forget = b.exp(b.fneg(b.fmul(exp_a_log, sp)));
    const mix = emitSigmoid(&b, bv);

    const out_row_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, nv), vhead)), b.u32ToU64(dv)), 2));
    const vh_dv = b.umul(vhead, dv);
    const is_lane0 = b.iEqual(lane, b.constU32(0));

    inline for (0..4) |ci| {
        const col = b.uadd(first_v, b.constU32(@intCast(ci)));
        const if_col = b.ifBegin(b.uLt(col, dv));
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, col)), b.u32ToU64(dk)), 2));
        var sv: [4]u32 = undefined;
        inline for (0..4) |pi| {
            sv[pi] = b.declVarInit(tf32, b.constF32(0.0));
            const if_d = b.ifBegin(d_in[pi]);
            b.storeVar(sv[pi], b.loadF32(b.addrF32(s_row_addr, d_idx[pi])));
            b.ifEnd(if_d);
        }

        const t0 = b.fmul(b.loadVar(sv[0], tf32), forget);
        const t1 = b.fmul(b.loadVar(sv[1], tf32), forget);
        const t2 = b.fmul(b.loadVar(sv[2], tf32), forget);
        const t3 = b.fmul(b.loadVar(sv[3], tf32), forget);

        const dot_tk = b.fma(t0, kv[0], b.fma(t1, kv[1], b.fma(t2, kv[2], b.fmul(t3, kv[3]))));
        const remembered = emitWave32Sum(&b, dot_tk);
        const v_val = b.loadF32(b.addrF32(v_row_ptr, col));
        const corr = b.fmul(b.fsub(v_val, remembered), mix);

        const nt0 = b.fma(kv[0], corr, t0);
        const nt1 = b.fma(kv[1], corr, t1);
        const nt2 = b.fma(kv[2], corr, t2);
        const nt3 = b.fma(kv[3], corr, t3);

        const nts = [4]u32{ nt0, nt1, nt2, nt3 };
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeF32(b.addrF32(s_row_addr, d_idx[pi]), nts[pi]);
            b.ifEnd(if_d);
        }

        const dot_tq = b.fma(nt0, qv[0], b.fma(nt1, qv[1], b.fma(nt2, qv[2], b.fmul(nt3, qv[3]))));
        const res = emitWave32Sum(&b, dot_tq);
        const if_w = b.ifBegin(is_lane0);
        b.storeF32(b.addrF32(out_row_ptr, col), res);
        b.ifEnd(if_w);
        b.ifEnd(if_col);
    }

    return try b.finish();
}

const BatchPipelines = struct {
    ctx: *gpu.Context,
    embed: Pipeline,
    mlp_act: Pipeline,
    argmax_f32: Pipeline,
    rms_norm: [3]?Pipeline = .{ null, null, null },
    add_rms_norm: [3]?Pipeline = .{ null, null, null },
    bias_add: ?Pipeline = null,
    logit_softcap: ?Pipeline = null,
    rope_kv_forked: ?Pipeline = null,
    gqa_attn_forked: ?Pipeline = null,
    gdn_conv_single: ?Pipeline = null,
    gdn_rec_single: ?Pipeline = null,
    gdn_conv_batched: ?Pipeline = null,
    gdn_rec_batched: ?Pipeline = null,
    gdn_norm_gate: ?Pipeline = null,

    fn compile(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, w: *const ModelWeights) !BatchPipelines {
        var need_norm: [3]bool = .{ false, false, false };
        var need_bias = false;

        need_norm[@backingInt(w.final_norm.dtype)] = true;
        var has_full = false;
        var has_linear = false;
        for (w.layers) |lw| {
            need_norm[@backingInt(lw.input_norm.dtype)] = true;
            need_norm[@backingInt(lw.post_attn_norm.dtype)] = true;
            if (lw.pre_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
            if (lw.post_ff_norm) |n| need_norm[@backingInt(n.dtype)] = true;
            if (lw.kind == .full) {
                has_full = true;
                if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) need_bias = true;
            } else if (lw.kind == .linear) {
                has_linear = true;
            }
        }

        const embed_spv = try kops.buildEmbedLookup(a, w.embed.mode);
        defer a.free(embed_spv);
        const mlp_spv = if (c.use_geglu) try kops.buildGeGlu(a) else try kops.buildSwiGlu(a);
        defer a.free(mlp_spv);
        const argmax_spv = try kops.buildArgmaxF32(a);
        defer a.free(argmax_spv);

        var p = BatchPipelines{
            .ctx = ctx,
            .embed = try ctx.createPipeline(embed_spv, "b_embed", false),
            .mlp_act = try ctx.createPipeline(mlp_spv, "b_mlp_act", false),
            .argmax_f32 = try ctx.createPipeline(argmax_spv, "b_argmax", false),
        };
        errdefer p.deinit();

        inline for (0..3) |di| {
            if (need_norm[di]) {
                const dt: kops.WeightDType = @fromBackingInt(@intCast(di));
                const r_spv = try kops.buildRmsNorm(a, dt);
                defer a.free(r_spv);
                p.rms_norm[di] = try ctx.createPipeline(r_spv, "b_rms", false);
                const ar_spv = try kops.buildAddRmsNorm(a, dt);
                defer a.free(ar_spv);
                p.add_rms_norm[di] = try ctx.createPipeline(ar_spv, "b_add_rms", false);
            }
        }
        if (need_bias) {
            const bs_spv = try kops.buildBiasAdd(a);
            defer a.free(bs_spv);
            p.bias_add = try ctx.createPipeline(bs_spv, "b_bias", false);
        }
        if (c.final_logit_softcap > 0.0) {
            const sc_spv = try kops.buildLogitSoftcap(a);
            defer a.free(sc_spv);
            p.logit_softcap = try ctx.createPipeline(sc_spv, "b_softcap", false);
        }
        if (has_full) {
            const rk_spv = try buildRopeKvWriteForked(a);
            defer a.free(rk_spv);
            p.rope_kv_forked = try ctx.createPipeline(rk_spv, "b_rope_forked", false);
            const ga_spv = try buildGqaAttnForked(a);
            defer a.free(ga_spv);
            p.gqa_attn_forked = try ctx.createPipeline(ga_spv, "b_gqa_forked", true);
        }
        if (has_linear) {
            const cs_spv = try kops.buildGdnConv1dSilu(a);
            defer a.free(cs_spv);
            p.gdn_conv_single = try ctx.createPipeline(cs_spv, "b_gdn_conv_s", false);
            const rs_spv = try kops.buildGdnRecurrence(a);
            defer a.free(rs_spv);
            p.gdn_rec_single = try ctx.createPipeline(rs_spv, "b_gdn_rec_s", true);
            const cb_spv = try buildGdnConv1dBatched(a);
            defer a.free(cb_spv);
            p.gdn_conv_batched = try ctx.createPipeline(cb_spv, "b_gdn_conv_b", false);
            const rb_spv = try buildGdnRecurrenceBatched(a);
            defer a.free(rb_spv);
            p.gdn_rec_batched = try ctx.createPipeline(rb_spv, "b_gdn_rec_b", true);
            const ng_spv = try kops.buildGdnNormGate(a);
            defer a.free(ng_spv);
            p.gdn_norm_gate = try ctx.createPipeline(ng_spv, "b_gdn_ng", true);
        }
        return p;
    }

    fn deinit(self: *BatchPipelines) void {
        self.ctx.destroyPipeline(self.embed);
        self.ctx.destroyPipeline(self.mlp_act);
        self.ctx.destroyPipeline(self.argmax_f32);
        for (self.rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        for (self.add_rms_norm) |opt| if (opt) |x| self.ctx.destroyPipeline(x);
        if (self.bias_add) |x| self.ctx.destroyPipeline(x);
        if (self.logit_softcap) |x| self.ctx.destroyPipeline(x);
        if (self.rope_kv_forked) |x| self.ctx.destroyPipeline(x);
        if (self.gqa_attn_forked) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_conv_single) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_rec_single) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_conv_batched) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_rec_batched) |x| self.ctx.destroyPipeline(x);
        if (self.gdn_norm_gate) |x| self.ctx.destroyPipeline(x);
    }
};

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub const WaveRunner = struct {
    a: std.mem.Allocator,
    m: *Model,
    p: BatchPipelines,
    capacity_streams: usize,
    max_suffix: u32,
    max_batch_rows: u32,

    bufs: std.ArrayList(Buffer) = .empty,
    gdn_convs_buf: Buffer = .{},
    gdn_states_buf: Buffer = .{},
    k_suffix_buf: Buffer = .{},
    v_suffix_buf: Buffer = .{},

    tokens_buf: Buffer = .{},
    positions_buf: Buffer = .{},
    kv_slots_buf: Buffer = .{},
    seq_lens_buf: Buffer = .{},
    row_streams_buf: Buffer = .{},
    out_toks_buf: Buffer = .{},
    batch_logits_buf: Buffer = .{},
    host_row_logits: []f32 = &.{},

    conv_layer_stride: usize = 0,
    state_layer_stride: usize = 0,
    suffix_stream_bytes: usize = 0,
    suffix_layer_stride: usize = 0,

    pub fn init(a: std.mem.Allocator, m: *Model, num_streams: usize, max_suffix: u32) !WaveRunner {
        if (m.c.n_routed_experts > 0 or m.c.use_mla or m.c.numMambaLayers() > 0 or m.c.numShortConvLayers() > 0) {
            return error.Unsupported;
        }
        const cap = @max(@as(usize, 1), @min(num_streams, max_streams));
        const ms = @max(@as(u32, 16), max_suffix);
        var p = try BatchPipelines.compile(a, m.ctx, m.c, &m.w);
        errdefer p.deinit();

        var wr = WaveRunner{
            .a = a,
            .m = m,
            .p = p,
            .capacity_streams = cap,
            .max_suffix = ms,
            .max_batch_rows = @max(m.max_rows, @as(u32, @intCast(cap))),
        };
        errdefer wr.deinit();

        const n_lin = m.c.numLinearLayers();
        const n_full = m.c.numFullLayers();

        if (n_lin > 0) {
            wr.conv_layer_stride = cap * m.gdn_conv_stride;
            wr.state_layer_stride = cap * m.gdn_state_stride;
            wr.gdn_convs_buf = try wr.allocDevBuf(n_lin * wr.conv_layer_stride);
            wr.gdn_states_buf = try wr.allocDevBuf(n_lin * wr.state_layer_stride);
        }
        if (n_full > 0) {
            wr.suffix_stream_bytes = align256(@as(usize, ms) * m.c.maxKvWidth() * 2);
            wr.suffix_layer_stride = cap * wr.suffix_stream_bytes;
            wr.k_suffix_buf = try wr.allocDevBuf(n_full * wr.suffix_layer_stride);
            wr.v_suffix_buf = try wr.allocDevBuf(n_full * wr.suffix_layer_stride);
        }

        const mr: usize = wr.max_batch_rows;
        wr.tokens_buf = try wr.allocHostBuf(mr * 4);
        wr.positions_buf = try wr.allocHostBuf(mr * 4);
        wr.kv_slots_buf = try wr.allocHostBuf(mr * 4);
        wr.seq_lens_buf = try wr.allocHostBuf(mr * 4);
        wr.row_streams_buf = try wr.allocHostBuf(mr * 4);
        wr.out_toks_buf = try wr.allocHostBuf(cap * 4);
        wr.batch_logits_buf = try wr.allocDevBuf(cap * m.c.vocab_size * 4);
        wr.host_row_logits = try a.alloc(f32, m.c.vocab_size);

        return wr;
    }

    pub fn deinit(self: *WaveRunner) void {
        self.m.ctx.waitIdle() catch {};
        if (self.host_row_logits.len > 0) {
            self.a.free(self.host_row_logits);
            self.host_row_logits = &.{};
        }
        for (self.bufs.items) |b| self.m.ctx.freeBuffer(b);
        self.bufs.deinit(self.a);
        self.p.deinit();
    }

    fn allocDevBuf(self: *WaveRunner, len: usize) !Buffer {
        const b = try self.m.ctx.allocDeviceBuffer(@max(len, 64));
        errdefer self.m.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    fn allocHostBuf(self: *WaveRunner, len: usize) !Buffer {
        const b = try self.m.ctx.allocHostBuffer(@max(len, 64));
        errdefer self.m.ctx.freeBuffer(b);
        try self.bufs.append(self.a, b);
        return b;
    }

    fn forkGdnState(self: *WaveRunner, n_streams: usize) !void {
        const m = self.m;
        const n_lin = m.c.numLinearLayers();
        if (n_lin == 0) return;

        const cb = m.ctx.beginCommandBuffer();
        for (0..n_lin) |li| {
            const src_c = li * m.gdn_conv_stride;
            const src_s = li * m.gdn_state_stride;
            for (0..n_streams) |sid| {
                const dst_c = li * self.conv_layer_stride + sid * m.gdn_conv_stride;
                const dst_s = li * self.state_layer_stride + sid * m.gdn_state_stride;
                cb.copyBuffer(self.gdn_convs_buf, dst_c, m.gdn_conv_buf, src_c, m.gdn_conv_stride);
                cb.copyBuffer(self.gdn_states_buf, dst_s, m.gdn_state_buf, src_s, m.gdn_state_stride);
            }
        }
        try cb.commit();
        try m.ctx.waitIdle();
    }

    fn dispatchLinear(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, lw: LinearWeight, y_ref: BufferRef, rows: u32, x_is_f16: bool) bool {
        return self.m.dispatchLinear(enc, x_ref, lw, y_ref, rows, x_is_f16);
    }

    fn dispatchRmsNorm(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, w: NormWeight, out_ref: BufferRef, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(x_ref, 0);
        enc.setRef(w.ref, 1);
        enc.setRef(out_ref, 2);
        enc.setU32Pair(dim, rows, 3);
        enc.setF32U32(self.m.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 4);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchAddRmsNorm(self: *const WaveRunner, enc: *gpu.Encoder, a_ref: BufferRef, b_ref: BufferRef, w: NormWeight, out_norm: BufferRef, out_sum_addr: u64, dim: u32, rows: u32, plus_one: bool) void {
        enc.setPipeline(self.p.add_rms_norm[@backingInt(w.dtype)].?);
        enc.setRef(a_ref, 0);
        enc.setRef(b_ref, 1);
        enc.setRef(w.ref, 2);
        enc.setRef(out_norm, 3);
        enc.setAddr(out_sum_addr, 4);
        enc.setU32Pair(dim, rows, 5);
        enc.setF32U32(self.m.c.rms_eps, if (plus_one) kops.RMS_FLAG_PLUS_ONE else 0, 6);
        enc.dispatchGroups(rows, 1, 1);
    }

    fn dispatchBiasAdd(self: *const WaveRunner, enc: *gpu.Encoder, x_ref: BufferRef, bias: NormWeight, cols: u32, rows: u32) void {
        enc.setPipeline(self.p.bias_add.?);
        enc.setRef(x_ref, 0);
        enc.setRef(bias.ref, 1);
        enc.setU32Pair(cols, rows, 2);
        enc.setU32Pair(@backingInt(bias.dtype), 0, 3);
        enc.dispatchGroups(ceilDiv(cols, kops.vec_wg_size), rows, 1);
    }

    fn executeForked(self: *WaveRunner, prefix_len: u32, rows: u32, single_stream_sid: ?usize, want_all_logits: bool, want_last_logit: bool) !void {
        const m = self.m;
        const c = m.c;
        const h: u32 = @intCast(c.hidden_size);
        const inter: u32 = @intCast(c.intermediate_size);
        const plus_one = m.w.norm_plus_one;
        const suffix_stream_elems: u32 = @intCast(self.suffix_stream_bytes / 2);

        const cb = m.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        enc.setPipeline(self.p.embed);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(m.w.embed.codes, 1);
        enc.setRef(m.w.embed.scales, 2);
        enc.setRef(m.w.embed.biases, 3);
        enc.setBuffer(m.h_buf, 0, 4);
        enc.setU32Pair(h, rows, 5);
        enc.setF32U32(c.embed_scale, 0, 6);
        enc.dispatchGroups(ceilDiv(h, kops.vec_wg_size), rows, 1);
        enc.barrier();

        self.dispatchRmsNorm(&enc, m.h_buf.view(0), m.w.layers[0].input_norm, m.normed_buf.view(0), h, rows, plus_one);
        enc.barrier();

        var full_idx: usize = 0;
        var lin_idx: usize = 0;

        for (0..c.num_layers) |li| {
            const lw = m.w.layers[li];

            if (lw.kind == .full) {
                const k_pref = m.k_cache_buf.view(full_idx * m.kv_layer_stride);
                const v_pref = m.v_cache_buf.view(full_idx * m.kv_layer_stride);
                const k_suff = self.k_suffix_buf.view(full_idx * self.suffix_layer_stride);
                const v_suff = self.v_suffix_buf.view(full_idx * self.suffix_layer_stride);
                full_idx += 1;

                const l_hd: u32 = @intCast(c.layerHeadDim(li));
                const l_kv: u32 = @intCast(c.layerKvHeads(li));
                const l_q_out: u32 = @intCast(c.layerQProjOut(li));
                const l_kv_out: u32 = @intCast(c.layerKvProjOut(li));
                const l_k_eq_v = c.layer_k_eq_v[li];
                const l_sw: u32 = if (c.layer_is_sliding[li]) @intCast(c.sliding_window) else 0;
                const l_rope_dims: u32 = if (c.is_gemma4) l_hd else @intCast(c.rope_dims);
                const l_inv_freq = if (c.has_dual_rope and c.layer_is_sliding[li]) m.w.inv_freq_local else m.w.inv_freq;

                const qf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.full.q_proj, m.q_buf.view(0), rows, false);
                const kf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.full.k_proj, m.k_buf.view(0), rows, qf);
                if (lw.full.v_proj) |vp| {
                    _ = self.dispatchLinear(&enc, m.normed_buf.view(0), vp, m.v_buf.view(0), rows, qf or kf);
                }
                enc.barrier();

                if (lw.full.q_bias != null or lw.full.k_bias != null or lw.full.v_bias != null) {
                    if (lw.full.q_bias) |qb| self.dispatchBiasAdd(&enc, m.q_buf.view(0), qb, l_q_out, rows);
                    if (lw.full.k_bias) |kb| self.dispatchBiasAdd(&enc, m.k_buf.view(0), kb, l_kv_out, rows);
                    if (!l_k_eq_v) {
                        if (lw.full.v_bias) |vb| self.dispatchBiasAdd(&enc, m.v_buf.view(0), vb, l_kv_out, rows);
                    }
                    enc.barrier();
                }

                var rope_flags: u32 = 0;
                if (c.rope_interleaved) rope_flags |= kops.ROPE_FLAG_INTERLEAVED;
                if (plus_one) rope_flags |= kops.ROPE_FLAG_NORM_PLUS_ONE;
                if (c.attn_output_gate) rope_flags |= kops.ROPE_FLAG_Q_STRIDED_GATE;
                if (c.has_v_norm) rope_flags |= kops.ROPE_FLAG_V_NORM;
                if (!c.use_rope) rope_flags |= kops.ROPE_FLAG_NO_ROPE;

                const norm_dt: u32 = if (lw.full.q_norm) |qn| @backingInt(qn.dtype) else 0;
                enc.setPipeline(self.p.rope_kv_forked.?);
                enc.setBuffer(m.q_buf, 0, 0);
                enc.setBuffer(m.k_buf, 0, 1);
                enc.setBuffer(if (l_k_eq_v) m.k_buf else m.v_buf, 0, 2);
                enc.setRef(k_suff, 3);
                enc.setRef(v_suff, 4);
                enc.setAddr(if (lw.full.q_norm) |qn| qn.ref.gpu_addr else 0, 5);
                enc.setAddr(if (lw.full.k_norm) |kn| kn.ref.gpu_addr else 0, 6);
                enc.setRef(l_inv_freq, 7);
                enc.setBuffer(self.positions_buf, 0, 8);
                enc.setBuffer(self.kv_slots_buf, 0, 9);
                enc.setBuffer(self.row_streams_buf, 0, 10);
                enc.setValue(ForkRopeParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .rope_dims = l_rope_dims,
                    .rows = rows,
                    .max_suffix = self.max_suffix,
                    .suffix_stream_elems = suffix_stream_elems,
                    .flags = rope_flags,
                    .eps = c.rms_eps,
                    .norm_dtype = norm_dt,
                    .rope_mscale = c.rope_mscale,
                }, 11);
                enc.dispatchGroups(@as(u32, @intCast(c.num_heads)) + l_kv, rows, 1);
                enc.barrier();

                const scale: f32 = if (c.is_gemma4)
                    1.0
                else if (c.query_pre_attn_scalar > 0.0)
                    1.0 / @sqrt(c.query_pre_attn_scalar)
                else
                    1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));
                const gate_addr: u64 = if (c.attn_output_gate) m.q_buf.gpu_addr + @as(u64, l_hd) * 4 else 0;
                const attn_flags: u32 = if (c.attn_output_gate) kops.ATTN_FLAG_Q_STRIDED_GATE else 0;

                enc.setPipeline(self.p.gqa_attn_forked.?);
                enc.setBuffer(m.q_buf, 0, 0);
                enc.setRef(k_pref, 1);
                enc.setRef(v_pref, 2);
                enc.setRef(k_suff, 3);
                enc.setRef(v_suff, 4);
                enc.setBuffer(self.seq_lens_buf, 0, 5);
                enc.setBuffer(self.row_streams_buf, 0, 6);
                enc.setBuffer(m.act_buf, 0, 7);
                enc.setAddr(gate_addr, 8);
                enc.setValue(ForkAttnParams{
                    .n_heads = @intCast(c.num_heads),
                    .n_kv_heads = l_kv,
                    .head_dim = l_hd,
                    .rows = rows,
                    .prefix_len = prefix_len,
                    .suffix_stream_elems = suffix_stream_elems,
                    .sliding_window = l_sw,
                    .flags = attn_flags,
                    .scale = scale,
                    .softcap = c.attn_softcap,
                }, 9);
                enc.dispatchGroups(@intCast(c.num_heads), rows, 1);
                enc.barrier();

                _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.full.o_proj, m.delta_buf.view(0), rows, false);
                enc.barrier();
            } else if (lw.kind == .linear) {
                const qkv_dim: u32 = @intCast(c.gdnQkvDim());
                const nk: u32 = @intCast(c.gdn_k_heads);
                const nv: u32 = @intCast(c.gdn_v_heads);
                const dk: u32 = @intCast(c.gdn_k_dim);
                const dv: u32 = @intCast(c.gdn_v_dim);

                const f0 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_qkv, m.gdn_qkv_buf.view(0), rows, false);
                const f1 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_z, m.gdn_z_buf.view(0), rows, f0);
                const f2 = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_a, m.gdn_a_buf.view(0), rows, f0 or f1);
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.linear.in_proj_b, m.gdn_b_buf.view(0), rows, f0 or f1 or f2);
                enc.barrier();

                if (single_stream_sid) |sid| {
                    const conv_ref = self.gdn_convs_buf.view(lin_idx * self.conv_layer_stride + sid * m.gdn_conv_stride);
                    const state_ref = self.gdn_states_buf.view(lin_idx * self.state_layer_stride + sid * m.gdn_state_stride);

                    enc.setPipeline(self.p.gdn_conv_single.?);
                    enc.setBuffer(m.gdn_qkv_buf, 0, 0);
                    enc.setRef(conv_ref, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 3);
                    enc.setU32Pair(qkv_dim, rows, 4);
                    enc.setU32Pair(0, @backingInt(lw.linear.conv_weight.dtype), 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, kops.vec_wg_size), 1, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_rec_single.?);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 0);
                    enc.setBuffer(m.gdn_a_buf, 0, 1);
                    enc.setBuffer(m.gdn_b_buf, 0, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(state_ref, 5);
                    enc.setBuffer(m.gdn_scan_out_buf, 0, 6);
                    enc.setValue(kops.GdnRecurrenceParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .seq_len = rows,
                        .qkv_stride = 0,
                        .a_stride = 0,
                        .b_stride = 0,
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    }, 7);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, 1);
                    enc.barrier();
                } else {
                    const convs_layer = self.gdn_convs_buf.view(lin_idx * self.conv_layer_stride);
                    const states_layer = self.gdn_states_buf.view(lin_idx * self.state_layer_stride);

                    enc.setPipeline(self.p.gdn_conv_batched.?);
                    enc.setBuffer(m.gdn_qkv_buf, 0, 0);
                    enc.setRef(convs_layer, 1);
                    enc.setRef(lw.linear.conv_weight.ref, 2);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 3);
                    enc.setBuffer(self.row_streams_buf, 0, 4);
                    enc.setValue(BatchGdnConvParams{
                        .qkv_dim = qkv_dim,
                        .rows = rows,
                        .conv_stream_elems = @intCast(m.gdn_conv_stride / 4),
                        .w_dtype = @backingInt(lw.linear.conv_weight.dtype),
                    }, 5);
                    enc.dispatchGroups(ceilDiv(qkv_dim, 256), rows, 1);
                    enc.barrier();

                    enc.setPipeline(self.p.gdn_rec_batched.?);
                    enc.setBuffer(m.gdn_qkv_conv_buf, 0, 0);
                    enc.setBuffer(m.gdn_a_buf, 0, 1);
                    enc.setBuffer(m.gdn_b_buf, 0, 2);
                    enc.setRef(lw.linear.a_log, 3);
                    enc.setRef(lw.linear.dt_bias.ref, 4);
                    enc.setRef(states_layer, 5);
                    enc.setBuffer(m.gdn_scan_out_buf, 0, 6);
                    enc.setBuffer(self.row_streams_buf, 0, 7);
                    enc.setValue(BatchGdnRecParams{
                        .nk = nk,
                        .nv = nv,
                        .dk = dk,
                        .dv = dv,
                        .rows = rows,
                        .state_stream_elems = @intCast(m.gdn_state_stride / 4),
                        .dt_bias_dtype = @backingInt(lw.linear.dt_bias.dtype),
                        .flags = 0,
                    }, 8);
                    enc.dispatchGroups(ceilDiv(dv, 4), nv, rows);
                    enc.barrier();
                }
                lin_idx += 1;

                enc.setPipeline(self.p.gdn_norm_gate.?);
                enc.setBuffer(m.gdn_scan_out_buf, 0, 0);
                enc.setBuffer(m.gdn_z_buf, 0, 1);
                enc.setRef(lw.linear.gdn_norm.ref, 2);
                enc.setBuffer(m.act_buf, 0, 3);
                enc.setValue(kops.GdnNormGateParams{
                    .nv = nv,
                    .dv = dv,
                    .seq_len = rows,
                    .z_stride = 0,
                    .w_dtype = @backingInt(lw.linear.gdn_norm.dtype),
                    .flags = 0,
                    .eps = c.rms_eps,
                }, 4);
                enc.dispatchGroups(nv, rows, 1);
                enc.barrier();

                _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.linear.out_proj, m.delta_buf.view(0), rows, false);
                enc.barrier();
            }

            if (c.has_post_norms) {
                self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_attn_norm, m.delta_buf.view(0), h, rows, plus_one);
                enc.barrier();
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), lw.pre_ff_norm.?, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
            } else {
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), lw.post_attn_norm, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
            }
            enc.barrier();

            if (lw.gate_up_proj) |gup| {
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), gup, m.mlp_gate_buf.view(0), rows, false);
                enc.barrier();
                const n_elems = rows * inter;
                enc.setPipeline(self.p.mlp_act);
                enc.setBuffer(m.mlp_gate_buf, 0, 0);
                enc.setBuffer(m.mlp_gate_buf, @as(usize, inter) * 4, 1);
                enc.setBuffer(m.act_buf, 0, 2);
                enc.setU32Pair(n_elems, inter, 3);
                enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                enc.barrier();
            } else {
                const gf = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.gate_proj.?, m.mlp_gate_buf.view(0), rows, false);
                _ = self.dispatchLinear(&enc, m.normed_buf.view(0), lw.up_proj.?, m.mlp_up_buf.view(0), rows, gf);
                enc.barrier();
                const n_elems = rows * inter;
                enc.setPipeline(self.p.mlp_act);
                enc.setBuffer(m.mlp_gate_buf, 0, 0);
                enc.setBuffer(m.mlp_up_buf, 0, 1);
                enc.setBuffer(m.act_buf, 0, 2);
                enc.setU32Pair(n_elems, 0, 3);
                enc.dispatchGroups(ceilDiv(n_elems, kops.vec_wg_size), 1, 1);
                enc.barrier();
            }

            _ = self.dispatchLinear(&enc, m.act_buf.view(0), lw.down_proj, m.delta_buf.view(0), rows, false);
            enc.barrier();

            if (li + 1 < c.num_layers) {
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_ff_norm.?, m.delta_buf.view(0), h, rows, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), m.w.layers[li + 1].input_norm, m.normed_buf.view(0), m.h_buf.gpu_addr, h, rows, plus_one);
                enc.barrier();
            } else if (want_all_logits) {
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, m.delta_buf.view(0), lw.post_ff_norm.?, m.delta_buf.view(0), h, rows, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, m.h_buf.view(0), m.delta_buf.view(0), m.w.final_norm, m.normed_buf.view(0), 0, h, rows, plus_one);
                enc.barrier();
            } else if (want_last_logit) {
                const last_off: usize = @as(usize, rows - 1) * @as(usize, h) * 4;
                const h_last = m.h_buf.view(last_off);
                const d_last = m.delta_buf.view(last_off);
                if (c.has_post_norms) {
                    self.dispatchRmsNorm(&enc, d_last, lw.post_ff_norm.?, d_last, h, 1, plus_one);
                    enc.barrier();
                }
                self.dispatchAddRmsNorm(&enc, h_last, d_last, m.w.final_norm, m.normed_buf.view(0), 0, h, 1, plus_one);
                enc.barrier();
            }
        }

        const logit_rows: u32 = if (want_all_logits) rows else if (want_last_logit) 1 else 0;
        if (logit_rows > 0) {
            _ = self.dispatchLinear(&enc, m.normed_buf.view(0), m.w.lm_head, self.batch_logits_buf.view(0), logit_rows, false);
            enc.barrier();

            const vocab: u32 = @intCast(c.vocab_size);
            if (c.final_logit_softcap > 0.0) {
                const total_l = logit_rows * vocab;
                enc.setPipeline(self.p.logit_softcap.?);
                enc.setBuffer(self.batch_logits_buf, 0, 0);
                enc.setU32Pair(total_l, 0, 1);
                enc.setF32U32(c.final_logit_softcap, 0, 2);
                enc.dispatchGroups(ceilDiv(total_l, kops.vec_wg_size), 1, 1);
                enc.barrier();
            }

            enc.setPipeline(self.p.argmax_f32);
            enc.setBuffer(self.batch_logits_buf, 0, 0);
            enc.setBuffer(self.out_toks_buf, 0, 1);
            enc.setU32Pair(vocab, logit_rows, 2);
            enc.dispatchGroups(1, logit_rows, 1);
        }

        enc.end();
        try cb.commit();
        try m.ctx.waitIdle();
    }

    // Sample token for row from the most recent forwardBatch/delta prefill pass.
    pub fn sampleRow(self: *WaveRunner, row: usize, params: samp_mod.SamplingParams, rng: *samp_mod.Rng) !u32 {
        if (params.temperature <= 1e-6) {
            var tok: u32 = 0;
            try self.m.ctx.download(self.out_toks_buf, row * 4, std.mem.asBytes(&tok));
            return tok;
        }
        const vocab = self.m.c.vocab_size;
        try self.m.ctx.download(self.batch_logits_buf, row * vocab * 4, std.mem.sliceAsBytes(self.host_row_logits));
        return samp_mod.sampleF32(self.a, self.host_row_logits, params, rng, null);
    }

    // Execute ONE lockstep batched decode step for all active streams simultaneously.
    pub fn forwardBatch(
        self: *WaveRunner,
        prefix_len: u32,
        active_sids: []const u32,
        tokens: []const u32,
        suffix_positions: []const u32,
    ) !void {
        const rows: u32 = @intCast(active_sids.len);
        std.debug.assert(rows > 0 and rows <= self.capacity_streams);

        var pos_arr: [max_streams]u32 = undefined;
        var seq_arr: [max_streams]u32 = undefined;
        for (0..rows) |r| {
            pos_arr[r] = prefix_len + suffix_positions[r];
            seq_arr[r] = suffix_positions[r] + 1;
        }

        try self.m.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens[0..rows]));
        try self.m.ctx.upload(self.positions_buf, 0, std.mem.sliceAsBytes(pos_arr[0..rows]));
        try self.m.ctx.upload(self.kv_slots_buf, 0, std.mem.sliceAsBytes(suffix_positions[0..rows]));
        try self.m.ctx.upload(self.seq_lens_buf, 0, std.mem.sliceAsBytes(seq_arr[0..rows]));
        try self.m.ctx.upload(self.row_streams_buf, 0, std.mem.sliceAsBytes(active_sids[0..rows]));

        try self.executeForked(prefix_len, rows, null, true, false);
    }

    fn prefillStreamDelta(
        self: *WaveRunner,
        sid: usize,
        prefix_len: u32,
        delta: []const u32,
        sampling: samp_mod.SamplingParams,
        rng: *samp_mod.Rng,
    ) !u32 {
        const cap = self.m.max_rows;
        var offset: usize = 0;
        var suffix_pos: u32 = 0;
        var first_tok: u32 = 0;

        const pos_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(pos_tmp);
        const slot_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(slot_tmp);
        const seq_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(seq_tmp);
        const sid_tmp = try self.a.alloc(u32, cap);
        defer self.a.free(sid_tmp);

        while (offset < delta.len) {
            const rows: u32 = @intCast(@min(delta.len - offset, cap));
            const is_last = (offset + rows == delta.len);

            for (0..rows) |r| {
                const ur: u32 = @intCast(r);
                pos_tmp[r] = prefix_len + suffix_pos + ur;
                slot_tmp[r] = suffix_pos + ur;
                seq_tmp[r] = suffix_pos + ur + 1;
                sid_tmp[r] = @intCast(sid);
            }

            try self.m.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(delta[offset..][0..rows]));
            try self.m.ctx.upload(self.positions_buf, 0, std.mem.sliceAsBytes(pos_tmp[0..rows]));
            try self.m.ctx.upload(self.kv_slots_buf, 0, std.mem.sliceAsBytes(slot_tmp[0..rows]));
            try self.m.ctx.upload(self.seq_lens_buf, 0, std.mem.sliceAsBytes(seq_tmp[0..rows]));
            try self.m.ctx.upload(self.row_streams_buf, 0, std.mem.sliceAsBytes(sid_tmp[0..rows]));

            try self.executeForked(prefix_len, rows, sid, false, is_last);
            suffix_pos += rows;
            offset += rows;
            if (is_last) {
                first_tok = try self.sampleRow(0, sampling, rng);
            }
        }
        return first_tok;
    }

    // Execute a full prefix-forked wave: shared prefill once -> state fork -> delta prefills -> lockstep decode.
    pub fn runWave(
        self: *WaveRunner,
        shared_prefix: []const u32,
        specs: []const StreamSpec,
        out_lists: ?[]std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?StreamTokenCallback,
        cb_ctx: ?*anyopaque,
    ) !WaveStats {
        const n = specs.len;
        if (n == 0 or n > self.capacity_streams) return error.InvalidBatchSize;
        const m = self.m;

        var stats = WaveStats{
            .num_streams = n,
            .prefix_tokens = shared_prefix.len,
            .cached_tokens = if (n > 1) shared_prefix.len * (n - 1) else 0,
        };

        try m.reset();
        const t0 = os.nowMs();
        var prefix_next_tok: u32 = 0;
        if (shared_prefix.len > 0) {
            prefix_next_tok = try m.prefill(shared_prefix);
        }
        stats.prefill_ms = os.nowMs() - t0;
        const prefix_len: u32 = m.pos;

        const t1 = os.nowMs();
        try self.forkGdnState(n);
        stats.fork_ms = os.nowMs() - t1;

        var pending: [max_streams]u32 = @splat(0);
        var suffix_pos: [max_streams]u32 = @splat(0);
        var done: [max_streams]bool = @splat(false);
        var rngs: [max_streams]samp_mod.Rng = undefined;

        const t2 = os.nowMs();
        for (0..n) |sid| {
            rngs[sid] = samp_mod.Rng.init(specs[sid].sampling.seed +% sid);
            if (specs[sid].max_tokens == 0) {
                done[sid] = true;
                continue;
            }
            const first_tok = if (specs[sid].delta_tokens.len > 0) blk: {
                const ft = try self.prefillStreamDelta(sid, prefix_len, specs[sid].delta_tokens, specs[sid].sampling, &rngs[sid]);
                suffix_pos[sid] = @intCast(specs[sid].delta_tokens.len);
                break :blk ft;
            } else blk: {
                if (specs[sid].sampling.temperature > 1e-6 and shared_prefix.len > 0) {
                    break :blk try m.sampleLogits(specs[sid].sampling, &rngs[sid], null);
                }
                break :blk prefix_next_tok;
            };

            if (m.c.isEos(first_tok)) {
                done[sid] = true;
                continue;
            }
            if (out_lists) |lists| try lists[sid].append(out_alloc, first_tok);
            if (on_token) |cb| {
                if (!cb(cb_ctx, sid, first_tok)) {
                    done[sid] = true;
                    continue;
                }
            }
            stats.per_stream_tokens[sid] += 1;
            stats.total_generated += 1;
            pending[sid] = first_tok;
            if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
                done[sid] = true;
            }
        }
        stats.delta_prefill_ms = os.nowMs() - t2;

        const t3 = os.nowMs();
        var active_sids: [max_streams]u32 = undefined;
        var active_toks: [max_streams]u32 = undefined;
        var active_spos: [max_streams]u32 = undefined;

        while (true) {
            var b: usize = 0;
            for (0..n) |sid| {
                if (!done[sid]) {
                    active_sids[b] = @intCast(sid);
                    active_toks[b] = pending[sid];
                    active_spos[b] = suffix_pos[sid];
                    b += 1;
                }
            }
            if (b == 0) break;

            try self.forwardBatch(prefix_len, active_sids[0..b], active_toks[0..b], active_spos[0..b]);
            stats.decode_steps += 1;

            for (0..b) |row| {
                const sid = active_sids[row];
                suffix_pos[sid] += 1;
                const next_tok = try self.sampleRow(row, specs[sid].sampling, &rngs[sid]);
                if (m.c.isEos(next_tok)) {
                    done[sid] = true;
                    continue;
                }
                if (out_lists) |lists| try lists[sid].append(out_alloc, next_tok);
                if (on_token) |cb| {
                    if (!cb(cb_ctx, sid, next_tok)) {
                        done[sid] = true;
                        continue;
                    }
                }
                stats.per_stream_tokens[sid] += 1;
                stats.total_generated += 1;
                pending[sid] = next_tok;
                if (stats.per_stream_tokens[sid] >= specs[sid].max_tokens or suffix_pos[sid] + 1 >= self.max_suffix) {
                    done[sid] = true;
                }
            }
        }
        stats.decode_ms = os.nowMs() - t3;
        return stats;
    }

    // Convenience endpoint wrapper for /v1/stream-parallel and vktf_stream_parallel.
    pub fn streamParallel(
        self: *WaveRunner,
        shared_prefix: []const u32,
        specs: []const StreamSpec,
        on_token: ?StreamTokenCallback,
        cb_ctx: ?*anyopaque,
    ) !WaveStats {
        return self.runWave(shared_prefix, specs, null, self.a, on_token, cb_ctx);
    }
};

pub const ForkBatchEngine = WaveRunner;

test "batch spirv kernels validate and lcp prefix split" {
    const a = std.testing.allocator;

    const k1 = try buildRopeKvWriteForked(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildGqaAttnForked(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildGdnConv1dBatched(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildGdnRecurrenceBatched(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const p0 = [_]u32{ 1, 2, 3, 10, 11 };
    const p1 = [_]u32{ 1, 2, 3, 20, 21, 22 };
    const p2 = [_]u32{ 1, 2, 3, 30 };
    const prompts = [_][]const u32{ &p0, &p1, &p2 };
    try std.testing.expectEqual(@as(usize, 3), longestCommonPrefix(&prompts));
}
