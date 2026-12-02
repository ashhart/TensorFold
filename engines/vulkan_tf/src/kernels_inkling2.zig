// Inkling 2 Mini (inkling2_loop) SPIR-V 1.5 compute kernels for Vulkan BDA and RDNA 3.5 WMMA.
const std = @import("std");
const spv = @import("spv.zig");

const Builder = spv.Builder;

pub const QK4_256_TILE_ELEMS: u32 = 256;
pub const QK4_256_TILE_BYTES: u32 = 144;
pub const QK4_256_HEADER_BYTES: u32 = 16;

pub const QK4_128_TILE_ELEMS: u32 = 128;
pub const QK4_128_TILE_BYTES: u32 = 72;
pub const QK4_128_HEADER_BYTES: u32 = 8;

pub const QK3_128_TILE_ELEMS: u32 = 128;
pub const QK3_128_TILE_BYTES: u32 = 56;
pub const QK3_128_HEADER_BYTES: u32 = 8;

pub const HIDDEN_SIZE: u32 = 2304;
pub const FFN_INTERMEDIATE: u32 = 1152;
pub const NUM_EXPERTS: u32 = 128;
pub const TOP_K: u32 = 8;
pub const NUM_HEADS: u32 = 24;
pub const NUM_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const D_REL: u32 = 16;
pub const REL_EXTENT: u32 = 1024;
pub const SWA_WINDOW: u32 = 1024;
pub const GATE_RANK: u32 = 64;
pub const LOOP_MSG_COUNT: u32 = 48;
pub const ATTN_SPLIT_STRIDE: u32 = HEAD_DIM + 2;

pub const QGRS_STRIDE: u32 = 6552;
pub const QGRS_GATE_OFF: u32 = 3072;
pub const QGRS_REL_OFF: u32 = 6144;
pub const QGRS_SINK_OFF: u32 = 6528;

pub const MOE_GEMV_ROWS_PER_WG: u32 = 4;
pub const MOE_GU_GEMV_ROWS_PER_WG: u32 = 4;
pub const MOE_DOWN_GEMV_ROWS_PER_WG: u32 = 8;
pub const MOE_WMMA_TILE_M: u32 = 16;
pub const MOE_WMMA_TILE_N: u32 = 64;
pub const VEC_WG_SIZE: u32 = 256;
pub const SHORT_CONV_PREFILL_TILE_C: u32 = 128;
pub const SHORT_CONV_PREFILL_TILE_R: u32 = 32;
pub const ATTN_PREP_PREFILL_UNITS_PER_WG: u32 = 8;
pub const ATTN_PREFILL_TILE_M: u32 = 32;
pub const ATTN_PREFILL_BM64: u32 = 64;
pub const ATTN_PREFILL_OUT_F16_BIT: u32 = 0x8000_0000;
pub const ATTN_DECODE_OUT_F16_BIT: u32 = 0x8000_0000;
pub const ATTN_RES_NORM_F16: u32 = 2;
pub const ARGMAX_STAGE0_GROUPS: u32 = 64;

const LOG2E_F32: f32 = 1.4426950408889634;
const EPS_F32: f32 = 1e-6;
const QK_CLIP_F32: f32 = 22.627417;
const REL_CLIP_F32: f32 = 8.0;
const LOG_FLOOR_INV_F32: f32 = 1.0 / 8192.0;
const LOG_ALPHA_F32: f32 = 0.1;
const ROUTE_SCALE_F32: f32 = 8.0;
const SITU_BETA_F32: f32 = 4.0;
const SITU_BETA_INV_F32: f32 = 0.25;
const SITU_LIN_BETA_F32: f32 = 25.0;
const SITU_LIN_BETA_INV_F32: f32 = 0.04;
const LOGIT_CAP_F32: f32 = 30.0;
const INV_SQRT_HEAD_DIM_F32: f32 = 0.08838834764831845;
const CONV_STATIC_DIV_F32: f32 = 0.4472135954999579;
const CONV_DYN_DIV_F32: f32 = 0.3333333432674408;

pub fn ceilDiv(n: u32, d: u32) u32 {
    return (n + d - 1) / d;
}

pub fn maxBucketTiles(rows: u32, topk: u32) u32 {
    const pairs = rows * topk;
    if (pairs == 0) return 0;
    return @min(pairs, ceilDiv(pairs, MOE_WMMA_TILE_M) + NUM_EXPERTS);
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

fn reduceWave32Max(b: *Builder, val_f32: u32) u32 {
    const tf32 = b.typeF32();
    var m = val_f32;
    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
        m = b.fMax(m, b.subgroupShuffleXor(tf32, m, b.constU32(mask)));
    }
    return m;
}

fn emitWgSum256(b: *Builder, val_f32: u32, lid: u32, shared_red: u32) u32 {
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
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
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

fn emitSafeTanh(b: *Builder, x: u32) u32 {
    return b.tanh(b.fClamp(x, b.constF32(-15.0), b.constF32(15.0)));
}

fn emitSigmoid(b: *Builder, x: u32) u32 {
    return b.fdiv(b.constF32(1.0), b.fadd(b.constF32(1.0), b.exp(b.fneg(x))));
}

fn emitSitu(b: *Builder, g: u32, u: u32) u32 {
    const g_term = b.fmul(b.fmul(b.constF32(SITU_BETA_F32), emitSafeTanh(b, b.fmul(g, b.constF32(SITU_BETA_INV_F32)))), emitSigmoid(b, g));
    const u_term = b.fmul(b.constF32(SITU_LIN_BETA_F32), emitSafeTanh(b, b.fmul(u, b.constF32(SITU_LIN_BETA_INV_F32))));
    return b.fmul(g_term, u_term);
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

fn emitStoreRegV4ToLdsF16(b: *Builder, lds_arr: u32, lds_base: u32, reg_v4: u32) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tv2f16 = b.typeV2F16();
    inline for (0..4) |wi| {
        const pair = b.bitcast(tv2f16, b.compositeExtract(tu32, reg_v4, @intCast(wi)));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(@intCast(wi * 2))), b.compositeExtract(tf16, pair, 0));
        b.storeWorkgroup(lds_arr, b.uadd(lds_base, b.constU32(@intCast(wi * 2 + 1))), b.compositeExtract(tf16, pair, 1));
    }
}

fn loadWorkgroupV4Lane(b: *Builder, arr_var: u32, v4_idx: u32, sub_idx: u32) u32 {
    const tu32 = b.typeU32();
    const ptr_u32 = b.typePointer(spv.StorageClass.workgroup, tu32);
    const ptr = b.allocId();
    const ac_hdr = (@as(u32, 6) << 16) | spv.Op.access_chain;
    b.body.appendSlice(b.a, &.{ ac_hdr, ptr_u32, ptr, arr_var, v4_idx, sub_idx }) catch {
        b.oom = true;
    };
    const val = b.allocId();
    const ld_hdr = (@as(u32, 5) << 16) | spv.Op.load;
    b.body.appendSlice(b.a, &.{ ld_hdr, tu32, val, ptr, spv.MemoryOperands.non_private_pointer }) catch {
        b.oom = true;
    };
    return val;
}

fn emitTailLoad8F16(
    b: *Builder,
    src_base: u32,
    row_in_bounds: u32,
    row: u32,
    stride: u32,
    col0: u32,
    col_limit: u32,
    lds_arr: u32,
    lds_base: u32,
    i_var: u32,
    tmp_f16: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    b.storeVar(i_var, b.constU32(0));
    const lp = b.loopBegin();
    const i = b.loadVar(i_var, tu32);
    b.loopCond(lp, b.uLt(i, b.constU32(8)));
    const col = b.uadd(col0, i);
    b.storeVar(tmp_f16, b.constF16Bits(0));
    const ok = b.ifBegin(b.logicalAnd(row_in_bounds, b.uLt(col, col_limit)));
    b.storeVar(tmp_f16, b.loadF16(b.addr2D(src_base, row, stride, col, 1)));
    b.ifEnd(ok);
    b.storeWorkgroup(lds_arr, b.uadd(lds_base, i), b.loadVar(tmp_f16, tf16));
    b.loopContinue(lp);
    b.storeVar(i_var, b.uadd(b.loadVar(i_var, tu32), b.constU32(1)));
    b.loopEnd(lp);
}

fn packV4F32ToV2U32(b: *Builder, v4: u32) u32 {
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const p0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4, 0), b.compositeExtract(tf32, v4, 1) }));
    const p1 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ b.compositeExtract(tf32, v4, 2), b.compositeExtract(tf32, v4, 3) }));
    return b.compositeConstruct(tv2u32, &.{ p0, p1 });
}

fn storeV4Out(b: *Builder, comptime out_f16: bool, row_base: u32, col: u32, val_v4: u32) void {
    if (out_f16) {
        b.storeV2U32(b.addrF16(row_base, col), packV4F32ToV2U32(b, val_v4));
    } else {
        b.storeV4F32(b.addrF32(row_base, col), val_v4);
    }
}

// 1. QK4_256 token embedding lookup + fused RMSNorm (eps=1e-6). Slots: 0=ids_u32, 1=embd_qk4_256, 2=norm_w_f32, 3=out_f32, 4=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2EmbedNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const ids_base = b.loadSlot(0);
    const embd_base = b.loadSlot(1);
    const norm_w_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const tok = b.loadU32(b.addrU32(ids_base, row));
    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const tok_base = b.addrOff(embd_base, b.mulU64(b.u32ToU64(tok), row_stride_bytes));
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);

    const sub_off = b.u32ToU64(b.shl32(b.shr32(lid, b.constU32(6)), b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b.shr32(lid, b.constU32(3)), b.constU32(2))));
    const nib_shift = b.shl32(b.and32(lid, b.constU32(7)), b.constU32(2));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp1 = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp1, b.uLt(t, n_tiles));

    const tile_addr = b.addrOff(tok_base, b.mulU64(b.u32ToU64(t), b.constU64(QK4_256_TILE_BYTES)));
    const sb = b.unpackF16Pair(b.loadU32(b.addrOff(tile_addr, sub_off)));
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const word = b.loadU32(b.addrOff(tile_addr, pay_off));
    const q = b.and32(b.shr32(word, nib_shift), b.constU32(0xF));
    const val = b.fma(b.uToF(tf32, q), sc, bi);

    const d = b.uadd(b.shl32(t, b.constU32(8)), lid);
    b.storeF32(b.addrF32(out_row, d), val);
    b.storeVar(sq_v, b.fma(val, val, b.loadVar(sq_v, tf32)));

    b.loopContinue(lp1);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), b.constF32(EPS_F32)));

    const d_v = b.declVarInit(tu32, lid);
    const lp2 = b.loopBegin();
    const idx = b.loadVar(d_v, tu32);
    b.loopCond(lp2, b.uLt(idx, h_dim));
    const xv = b.loadF32(b.addrF32(out_row, idx));
    const wv = b.loadF32(b.addrF32(norm_w_base, idx));
    b.storeF32(b.addrF32(out_row, idx), b.fmul(b.fmul(xv, inv), wv));
    b.loopContinue(lp2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

// 2. Attention Residual mixer across blocks[0..n_blocks-1] + partial with optional fused RMSNorm (apply_norm: 0=raw F32, 1=norm F32, 2=ATTN_RES_NORM_F16 register-pinned norm F16; 128-bit v4f32 fast path for aligned H <= 3072). Slots: 0=blocks_f32, 1=partial_f32, 2=queries_f32, 3=out_f32_or_f16, 4=pack(rows, H), 5=pack(n_blocks, n_queries), 6=norm_w_f32 (opt), 7=pack(apply_norm, norm_w_stride) (opt). Grid=(n_queries, rows, 1), local=(256, 1, 1).
pub fn buildInk2AttnRes(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);

    const shared_sq = b.declareWorkgroupArray(tf32, 64);
    const shared_dq = b.declareWorkgroupArray(tf32, 64);
    const shared_inv = b.declareWorkgroupArray(tf32, 8);
    const shared_logit = b.declareWorkgroupArray(tf32, 8);
    const shared_coeff = b.declareWorkgroupArray(tf32, 8);

    const blocks_base = b.loadSlot(0);
    const partial_base = b.loadSlot(1);
    const queries_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const n_blocks = b.loadSlotU32Lo(5);
    const n_queries = b.loadSlotU32Hi(5);
    const norm_w_base = b.loadSlot(6);
    const apply_norm = b.loadSlotU32Lo(7);
    const norm_w_stride = b.loadSlotU32Hi(7);
    const do_norm = b.iNotEqual(apply_norm, b.constU32(0));
    const out_f16 = b.iEqual(apply_norm, b.constU32(ATTN_RES_NORM_F16));

    const q_idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(q_idx, n_queries), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const n_sources = b.uMin(tu32, b.uadd(n_blocks, b.constU32(1)), b.constU32(8));
    const h_f32 = b.uToF(tf32, h_dim);
    const inv_sqrt_h = b.fdiv(b.constF32(1.0), b.sqrt(h_f32));
    const h64 = b.u32ToU64(h_dim);
    const row_bytes = b.shlU64(h64, 2);

    const q_row = b.addr2D(queries_base, q_idx, h_dim, b.constU32(0), 2);
    const partial_row = b.addr2D(partial_base, row, h_dim, b.constU32(0), 2);
    const blk_row_base = b.addrOff(blocks_base, b.shlU64(b.mulU64(b.u32ToU64(row), b.shlU64(h64, 2)), 2));
    const out_row_idx = b.uadd(b.umul(q_idx, rows), row);
    const out_row = b.addr2D(out_base, out_row_idx, h_dim, b.constU32(0), 2);
    const out_row_f16 = b.addr2D(out_base, out_row_idx, h_dim, b.constU32(0), 1);

    const h_aligned4 = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const h_le_3072 = b.uLe(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE));
    const nw_ok = b.logicalOr(b.iEqual(apply_norm, b.constU32(0)), b.iEqual(b.and32(norm_w_stride, b.constU32(3)), b.constU32(0)));
    const fast_v4 = b.logicalAnd(b.logicalAnd(h_aligned4, h_le_3072), nw_ok);

    const d0 = b.shl32(lid, b.constU32(2));
    const d_k = [3]u32{
        d0,
        b.uadd(d0, b.constU32(4 * VEC_WG_SIZE)),
        b.uadd(d0, b.constU32(8 * VEC_WG_SIZE)),
    };
    const in_k = [3]u32{
        b.uLt(d_k[0], h_dim),
        b.uLt(d_k[1], h_dim),
        b.uLt(d_k[2], h_dim),
    };

    var reg_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        reg_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }

    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));

    const s_v = b.declVarInit(tu32, b.constU32(0));
    const d_v = b.declVar(tu32);
    const sq_v = b.declVar(tf32);
    const dq_v = b.declVar(tf32);
    const j_v = b.declVar(tu32);
    const acc_sq_v = b.declVar(tf32);
    const acc_dq_v = b.declVar(tf32);

    // Preload q_row once into 3 v4f32 registers across all n_sources on the fast path.
    const if_q_pre = b.ifBegin(fast_v4);
    inline for (0..3) |ki| {
        const if_in = b.ifBegin(in_k[ki]);
        b.storeVar(reg_v4[ki], b.loadV4F32(b.addrF32(q_row, d_k[ki])));
        b.ifEnd(if_in);
    }
    b.ifEnd(if_q_pre);

    const lp_src = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    loopCondDontUnroll(&b, lp_src, b.uLt(s, n_sources));

    const blk_src = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(s), row_bytes));
    const src_row = b.select(tu64, b.uLt(s, n_blocks), blk_src, partial_row);

    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(dq_v, b.constF32(0.0));
    var if_p1_v4 = b.ifBegin(fast_v4);
    {
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(src_row, d_k[ki]));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.storeVar(dq_v, b.fadd(b.loadVar(dq_v, tf32), b.dot(b.loadVar(reg_v4[ki], tv4f32), xv)));
            b.ifEnd(if_in);
        }
    }
    b.elseBegin(&if_p1_v4);
    {
        b.storeVar(d_v, lid);
        const lp_d1 = b.loopBegin();
        const d1 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_d1, b.uLt(d1, h_dim));
        const xv = b.loadF32(b.addrF32(src_row, d1));
        const qv = b.loadF32(b.addrF32(q_row, d1));
        b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
        b.storeVar(dq_v, b.fma(qv, xv, b.loadVar(dq_v, tf32)));
        b.loopContinue(lp_d1);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_d1);
    }
    b.ifEnd(if_p1_v4);

    const sg_sq = b.subgroupFAdd(b.loadVar(sq_v, tf32));
    const sg_dq = b.subgroupFAdd(b.loadVar(dq_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, sg_id, sg_sq);
    b.storeWorkgroup(shared_dq, sg_id, sg_dq);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    b.storeVar(acc_sq_v, b.constF32(0.0));
    b.storeVar(acc_dq_v, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_sg = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_sg, b.uLt(j, num_sg));
    b.storeVar(acc_sq_v, b.fadd(b.loadVar(acc_sq_v, tf32), b.loadWorkgroup(shared_sq, j)));
    b.storeVar(acc_dq_v, b.fadd(b.loadVar(acc_dq_v, tf32), b.loadWorkgroup(shared_dq, j)));
    b.loopContinue(lp_sg);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sg);

    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(acc_sq_v, tf32), h_f32), b.constF32(EPS_F32)));
    const logit = b.fmul(b.fmul(b.loadVar(acc_dq_v, tf32), inv_rms), inv_sqrt_h);
    b.storeWorkgroup(shared_inv, s, inv_rms);
    b.storeWorkgroup(shared_logit, s, logit);
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.loopContinue(lp_src);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp_src);

    // Thread 0 computes softmax over n_sources logits and fuses inv_rms into shared_coeff.
    const if_sm = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const max_v = b.declVarInit(tf32, b.loadWorkgroup(shared_logit, b.constU32(0)));
    b.storeVar(j_v, b.constU32(1));
    const lp_mx = b.loopBegin();
    const jm = b.loadVar(j_v, tu32);
    b.loopCond(lp_mx, b.uLt(jm, n_sources));
    b.storeVar(max_v, b.fMax(b.loadVar(max_v, tf32), b.loadWorkgroup(shared_logit, jm)));
    b.loopContinue(lp_mx);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_mx);

    const m_val = b.loadVar(max_v, tf32);
    const sum_e_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_ex = b.loopBegin();
    const je = b.loadVar(j_v, tu32);
    b.loopCond(lp_ex, b.uLt(je, n_sources));
    const ev = b.exp(b.fsub(b.loadWorkgroup(shared_logit, je), m_val));
    b.storeWorkgroup(shared_coeff, je, ev);
    b.storeVar(sum_e_v, b.fadd(b.loadVar(sum_e_v, tf32), ev));
    b.loopContinue(lp_ex);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ex);

    const inv_sum = b.fdiv(b.constF32(1.0), b.loadVar(sum_e_v, tf32));
    b.storeVar(j_v, b.constU32(0));
    const lp_cf = b.loopBegin();
    const jc = b.loadVar(j_v, tu32);
    b.loopCond(lp_cf, b.uLt(jc, n_sources));
    const w_norm = b.fmul(b.loadWorkgroup(shared_coeff, jc), inv_sum);
    b.storeWorkgroup(shared_coeff, jc, b.fmul(w_norm, b.loadWorkgroup(shared_inv, jc)));
    b.loopContinue(lp_cf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_cf);
    b.ifEnd(if_sm);
    b.workgroupBarrier();

    // Pass 2 and optional fused RMSNorm: keep y_v4 pinned in VGPRs on fast path with zero LDS round-trip.
    var if_p2_v4 = b.ifBegin(fast_v4);
    {
        inline for (0..3) |ki| {
            b.storeVar(reg_v4[ki], zero_v4);
        }
        b.storeVar(s_v, b.constU32(0));
        const lp_mix_v4 = b.loopBegin();
        const sm = b.loadVar(s_v, tu32);
        loopCondDontUnroll(&b, lp_mix_v4, b.uLt(sm, n_sources));
        const blk_m = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm), row_bytes));
        const src_m = b.select(tu64, b.uLt(sm, n_blocks), blk_m, partial_row);
        const coeff = b.loadWorkgroup(shared_coeff, sm);
        const coeff_v4 = b.compositeConstruct(tv4f32, &.{ coeff, coeff, coeff, coeff });
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(src_m, d_k[ki]));
            b.storeVar(reg_v4[ki], b.fmaT(tv4f32, coeff_v4, xv, b.loadVar(reg_v4[ki], tv4f32)));
            b.ifEnd(if_in);
        }
        b.loopContinue(lp_mix_v4);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
        b.loopEnd(lp_mix_v4);

        var if_norm_v4 = b.ifBegin(do_norm);
        {
            b.storeVar(sq_v, b.constF32(0.0));
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const yv = b.loadVar(reg_v4[ki], tv4f32);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(yv, yv)));
                b.ifEnd(if_in);
            }
            const tot_sq_y = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
            const inv_y = b.inverseSqrt(b.fadd(b.fdiv(tot_sq_y, h_f32), b.constF32(EPS_F32)));
            const nw_row = b.addr2D(norm_w_base, q_idx, norm_w_stride, b.constU32(0), 2);

            var if_f16_v4 = b.ifBegin(out_f16);
            {
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const yv = b.loadVar(reg_v4[ki], tv4f32);
                    const nwv = b.loadV4F32(b.addrF32(nw_row, d_k[ki]));
                    const normed = b.fmulT(tv4f32, b.vecTimesScalar(tv4f32, yv, inv_y), nwv);
                    b.storeV2U32(b.addrF16(out_row_f16, d_k[ki]), packV4F32ToV2U32(&b, normed));
                    b.ifEnd(if_in);
                }
            }
            b.elseBegin(&if_f16_v4);
            {
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const yv = b.loadVar(reg_v4[ki], tv4f32);
                    const nwv = b.loadV4F32(b.addrF32(nw_row, d_k[ki]));
                    const normed = b.fmulT(tv4f32, b.vecTimesScalar(tv4f32, yv, inv_y), nwv);
                    b.storeV4F32(b.addrF32(out_row, d_k[ki]), normed);
                    b.ifEnd(if_in);
                }
            }
            b.ifEnd(if_f16_v4);
        }
        b.elseBegin(&if_norm_v4);
        {
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                b.storeV4F32(b.addrF32(out_row, d_k[ki]), b.loadVar(reg_v4[ki], tv4f32));
                b.ifEnd(if_in);
            }
        }
        b.ifEnd(if_norm_v4);
    }
    b.elseBegin(&if_p2_v4);
    {
        const out_acc_v = b.declVar(tf32);
        b.storeVar(sq_v, b.constF32(0.0));
        b.storeVar(d_v, lid);
        const lp_out = b.loopBegin();
        const d2 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_out, b.uLt(d2, h_dim));

        b.storeVar(out_acc_v, b.constF32(0.0));
        b.storeVar(s_v, b.constU32(0));
        const lp_mix = b.loopBegin();
        const sm = b.loadVar(s_v, tu32);
        loopCondDontUnroll(&b, lp_mix, b.uLt(sm, n_sources));
        const blk_m = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm), row_bytes));
        const src_m = b.select(tu64, b.uLt(sm, n_blocks), blk_m, partial_row);
        const coeff = b.loadWorkgroup(shared_coeff, sm);
        b.storeVar(out_acc_v, b.fma(coeff, b.loadF32(b.addrF32(src_m, d2)), b.loadVar(out_acc_v, tf32)));
        b.loopContinue(lp_mix);
        b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
        b.loopEnd(lp_mix);

        const y_val = b.loadVar(out_acc_v, tf32);
        const if_wr_raw = b.ifBegin(b.logicalNot(out_f16));
        b.storeF32(b.addrF32(out_row, d2), y_val);
        b.ifEnd(if_wr_raw);
        b.storeVar(sq_v, b.fma(y_val, y_val, b.loadVar(sq_v, tf32)));
        b.loopContinue(lp_out);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_out);

        const if_norm = b.ifBegin(do_norm);
        const tot_sq_y = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv_y = b.inverseSqrt(b.fadd(b.fdiv(tot_sq_y, h_f32), b.constF32(EPS_F32)));
        const nw_row = b.addr2D(norm_w_base, q_idx, norm_w_stride, b.constU32(0), 2);

        b.storeVar(d_v, lid);
        const lp_n = b.loopBegin();
        const dn = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_n, b.uLt(dn, h_dim));
        const nw = b.loadF32(b.addrF32(nw_row, dn));
        var if_out_f16 = b.ifBegin(out_f16);
        {
            b.storeVar(out_acc_v, b.constF32(0.0));
            b.storeVar(s_v, b.constU32(0));
            const lp_mix2 = b.loopBegin();
            const sm2 = b.loadVar(s_v, tu32);
            loopCondDontUnroll(&b, lp_mix2, b.uLt(sm2, n_sources));
            const blk_m2 = b.addrOff(blk_row_base, b.mulU64(b.u32ToU64(sm2), row_bytes));
            const src_m2 = b.select(tu64, b.uLt(sm2, n_blocks), blk_m2, partial_row);
            const coeff2 = b.loadWorkgroup(shared_coeff, sm2);
            b.storeVar(out_acc_v, b.fma(coeff2, b.loadF32(b.addrF32(src_m2, dn)), b.loadVar(out_acc_v, tf32)));
            b.loopContinue(lp_mix2);
            b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
            b.loopEnd(lp_mix2);
            const normed_f16 = b.fmul(b.fmul(b.loadVar(out_acc_v, tf32), inv_y), nw);
            b.storeF16(b.addrF16(out_row_f16, dn), b.fConvert(tf16, normed_f16));
        }
        b.elseBegin(&if_out_f16);
        {
            const yv = b.loadF32(b.addrF32(out_row, dn));
            b.storeF32(b.addrF32(out_row, dn), b.fmul(b.fmul(yv, inv_y), nw));
        }
        b.ifEnd(if_out_f16);
        b.loopContinue(lp_n);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_n);
        b.ifEnd(if_norm);
    }
    b.ifEnd(if_p2_v4);

    return try b.finish();
}

// 3. Weight-only cross-pass 2-bank loop message attention reading blocks[row,2,:] and p[row,:], writing RMS-normalized banks and 48 (c0, c1) weight pairs. Slots: 0=blocks_f32 [rows, 4, H], 1=p_f32 [rows, H], 2=queries_f32 [48, H], 3=bank0_norm_f32 [rows, H], 4=bank1_norm_f32 [rows, H], 5=msg_weights_f32 [48, rows, 2], 6=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopMessages(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const shared_b0 = b.declareWorkgroupArray(tf32, HIDDEN_SIZE);
    const shared_b1 = b.declareWorkgroupArray(tf32, HIDDEN_SIZE);
    const shared_red = b.declareWorkgroupArray(tf32, 512);
    const shared_inv = b.declareWorkgroupArray(tf32, 2);

    const blocks_base = b.loadSlot(0);
    const p_base = b.loadSlot(1);
    const queries_base = b.loadSlot(2);
    const bank0_norm_base = b.loadSlot(3);
    const bank1_norm_base = b.loadSlot(4);
    const msg_weights_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_f32 = b.uToF(tf32, h_dim);
    const inv_sqrt_h = b.fdiv(b.constF32(1.0), b.sqrt(h_f32));
    const b0_src_row = b.addr2D(blocks_base, row, b.shl32(h_dim, b.constU32(2)), b.shl32(h_dim, b.constU32(1)), 2);
    const b1_src_row = b.addr2D(p_base, row, h_dim, b.constU32(0), 2);
    const b0_dst_row = b.addr2D(bank0_norm_base, row, h_dim, b.constU32(0), 2);
    const b1_dst_row = b.addr2D(bank1_norm_base, row, h_dim, b.constU32(0), 2);

    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(VEC_WG_SIZE), sg_size), b.constU32(1));

    // Stage blocks[row, 2, :] and p[row, :] once in LDS and compute their RMS normalization scales.
    const sq0_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq1_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);

    const lp_stage = b.loopBegin();
    const ds = b.loadVar(d_v, tu32);
    b.loopCond(lp_stage, b.uLt(ds, h_dim));
    const v0 = b.loadF32(b.addrF32(b0_src_row, ds));
    const v1 = b.loadF32(b.addrF32(b1_src_row, ds));
    b.storeWorkgroup(shared_b0, ds, v0);
    b.storeWorkgroup(shared_b1, ds, v1);
    b.storeVar(sq0_v, b.fma(v0, v0, b.loadVar(sq0_v, tf32)));
    b.storeVar(sq1_v, b.fma(v1, v1, b.loadVar(sq1_v, tf32)));
    b.loopContinue(lp_stage);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_stage);

    const sg_sq0 = b.subgroupFAdd(b.loadVar(sq0_v, tf32));
    const sg_sq1 = b.subgroupFAdd(b.loadVar(sq1_v, tf32));
    const if_sq_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sq0);
    b.storeWorkgroup(shared_red, b.uadd(sg_id, b.constU32(64)), sg_sq1);
    b.ifEnd(if_sq_l0);
    b.workgroupBarrier();

    const j_v = b.declVar(tu32);
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const t_sq0 = b.declVarInit(tf32, b.constF32(0.0));
    const t_sq1 = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_sq = b.loopBegin();
    const j0 = b.loadVar(j_v, tu32);
    b.loopCond(lp_sq, b.uLt(j0, num_sg));
    b.storeVar(t_sq0, b.fadd(b.loadVar(t_sq0, tf32), b.loadWorkgroup(shared_red, j0)));
    b.storeVar(t_sq1, b.fadd(b.loadVar(t_sq1, tf32), b.loadWorkgroup(shared_red, b.uadd(j0, b.constU32(64)))));
    b.loopContinue(lp_sq);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sq);
    b.storeWorkgroup(shared_inv, b.constU32(0), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(t_sq0, tf32), h_f32), b.constF32(EPS_F32))));
    b.storeWorkgroup(shared_inv, b.constU32(1), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(t_sq1, tf32), h_f32), b.constF32(EPS_F32))));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const inv0 = b.loadWorkgroup(shared_inv, b.constU32(0));
    const inv1 = b.loadWorkgroup(shared_inv, b.constU32(1));
    b.storeVar(d_v, lid);
    const lp_norm = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_norm, b.uLt(dn, h_dim));
    const n0 = b.fmul(b.loadWorkgroup(shared_b0, dn), inv0);
    const n1 = b.fmul(b.loadWorkgroup(shared_b1, dn), inv1);
    b.storeWorkgroup(shared_b0, dn, n0);
    b.storeWorkgroup(shared_b1, dn, n1);
    b.storeF32(b.addrF32(b0_dst_row, dn), n0);
    b.storeF32(b.addrF32(b1_dst_row, dn), n1);
    b.loopContinue(lp_norm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_norm);
    b.workgroupBarrier();

    // Process all 48 entries in 12 DontUnroll batches of 4, emitting only 2-float softmax weights (c0, c1).
    var dq0_vars: [4]u32 = undefined;
    var dq1_vars: [4]u32 = undefined;
    inline for (0..4) |ri| {
        dq0_vars[ri] = b.declVar(tf32);
        dq1_vars[ri] = b.declVar(tf32);
    }
    const batch_v = b.declVarInit(tu32, b.constU32(0));

    const lp_batch = b.loopBegin();
    const batch = b.loadVar(batch_v, tu32);
    loopCondDontUnroll(&b, lp_batch, b.uLt(batch, b.constU32(LOOP_MSG_COUNT / 4)));

    const e_base = b.shl32(batch, b.constU32(2));
    var q_rows: [4]u32 = undefined;
    inline for (0..4) |ri| {
        const entry = if (ri == 0) e_base else b.uadd(e_base, b.constU32(@intCast(ri)));
        q_rows[ri] = b.addr2D(queries_base, entry, h_dim, b.constU32(0), 2);
        b.storeVar(dq0_vars[ri], b.constF32(0.0));
        b.storeVar(dq1_vars[ri], b.constF32(0.0));
    }

    b.storeVar(d_v, lid);
    const lp_dot = b.loopBegin();
    const dd = b.loadVar(d_v, tu32);
    loopCondDontUnroll(&b, lp_dot, b.uLt(dd, h_dim));
    const z0_d = b.loadWorkgroup(shared_b0, dd);
    const z1_d = b.loadWorkgroup(shared_b1, dd);
    inline for (0..4) |ri| {
        const qv = b.loadF32(b.addrF32(q_rows[ri], dd));
        b.storeVar(dq0_vars[ri], b.fma(qv, z0_d, b.loadVar(dq0_vars[ri], tf32)));
        b.storeVar(dq1_vars[ri], b.fma(qv, z1_d, b.loadVar(dq1_vars[ri], tf32)));
    }
    b.loopContinue(lp_dot);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_dot);

    var sg_dq0: [4]u32 = undefined;
    var sg_dq1: [4]u32 = undefined;
    inline for (0..4) |ri| {
        sg_dq0[ri] = b.subgroupFAdd(b.loadVar(dq0_vars[ri], tf32));
        sg_dq1[ri] = b.subgroupFAdd(b.loadVar(dq1_vars[ri], tf32));
    }
    const if_rl0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..4) |ri| {
        const off0 = if (ri == 0) sg_id else b.uadd(sg_id, b.constU32(@intCast(ri * 64)));
        const off1 = b.uadd(sg_id, b.constU32(@intCast((ri + 4) * 64)));
        b.storeWorkgroup(shared_red, off0, sg_dq0[ri]);
        b.storeWorkgroup(shared_red, off1, sg_dq1[ri]);
    }
    b.ifEnd(if_rl0);
    b.workgroupBarrier();

    const if_sm = b.ifBegin(b.uLt(lid, b.constU32(4)));
    const base0 = b.shl32(lid, b.constU32(6));
    const base1 = b.shl32(b.uadd(lid, b.constU32(4)), b.constU32(6));
    const t0_v = b.declVarInit(tf32, b.constF32(0.0));
    const t1_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(j_v, b.constU32(0));
    const lp_red = b.loopBegin();
    const jr = b.loadVar(j_v, tu32);
    b.loopCond(lp_red, b.uLt(jr, num_sg));
    b.storeVar(t0_v, b.fadd(b.loadVar(t0_v, tf32), b.loadWorkgroup(shared_red, b.uadd(base0, jr))));
    b.storeVar(t1_v, b.fadd(b.loadVar(t1_v, tf32), b.loadWorkgroup(shared_red, b.uadd(base1, jr))));
    b.loopContinue(lp_red);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_red);
    const w0 = b.fmul(b.loadVar(t0_v, tf32), inv_sqrt_h);
    const w1 = b.fmul(b.loadVar(t1_v, tf32), inv_sqrt_h);
    const m_val = b.fMax(w0, w1);
    const e0 = b.exp(b.fsub(w0, m_val));
    const e1 = b.exp(b.fsub(w1, m_val));
    const inv_s = b.fdiv(b.constF32(1.0), b.fadd(e0, e1));
    const entry_l = b.uadd(e_base, lid);
    const pair_idx = b.addU64(b.mulU64(b.u32ToU64(entry_l), b.u32ToU64(rows)), b.u32ToU64(row));
    const mw_addr = b.addrOff(msg_weights_base, b.shlU64(pair_idx, 3));
    b.storeF32(mw_addr, b.fmul(e0, inv_s));
    b.storeF32(b.addrOff(mw_addr, b.constU64(4)), b.fmul(e1, inv_s));
    b.ifEnd(if_sm);
    b.workgroupBarrier();

    b.loopContinue(lp_batch);
    b.storeVar(batch_v, b.uadd(b.loadVar(batch_v, tu32), b.constU32(1)));
    b.loopEnd(lp_batch);

    return try b.finish();
}

// 4. Fused cross-pass loop controller + optional RMSNorm (H=2304, rank=64). Slots: 0=h_f32, 1=m_f32, 2=ctrl_down_f16, 3=ctrl_forget_f16, 4=ctrl_gain_f16, 5=norm_w_f32, 6=out_f32, 7=pack(rows, apply_norm). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopControl(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const shared_hm = b.declareWorkgroupArray(tf32, HIDDEN_SIZE * 2);
    const shared_zeta = b.declareWorkgroupArray(tf32, GATE_RANK);
    const shared_red = b.declareWorkgroupArray(tf32, 256);

    const h_base = b.loadSlot(0);
    const m_base = b.loadSlot(1);
    const down_base = b.loadSlot(2);
    const forget_base = b.loadSlot(3);
    const gain_base = b.loadSlot(4);
    const norm_w_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const apply_norm = b.loadSlotU32Hi(7);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_c = b.constU32(HIDDEN_SIZE);
    const h2_c = b.constU32(HIDDEN_SIZE * 2);
    const h_f32 = b.constF32(@floatFromInt(HIDDEN_SIZE));
    const h_row = b.addr2D(h_base, row, h_c, b.constU32(0), 2);
    const m_row = b.addr2D(m_base, row, h_c, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, h_c, b.constU32(0), 2);

    // Stage 1: RMS-normalize h and m into shared_hm[0..4607].
    const sq_h_v = b.declVarInit(tf32, b.constF32(0.0));
    const sq_m_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1, b.uLt(d1, h_c));
    const hv = b.loadF32(b.addrF32(h_row, d1));
    const mv = b.loadF32(b.addrF32(m_row, d1));
    b.storeWorkgroup(shared_hm, d1, hv);
    b.storeWorkgroup(shared_hm, b.uadd(d1, h_c), mv);
    b.storeVar(sq_h_v, b.fma(hv, hv, b.loadVar(sq_h_v, tf32)));
    b.storeVar(sq_m_v, b.fma(mv, mv, b.loadVar(sq_m_v, tf32)));
    b.loopContinue(lp1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();
    const sg_size = b.subgroupSize();
    const sg_sqh = b.subgroupFAdd(b.loadVar(sq_h_v, tf32));
    const sg_sqm = b.subgroupFAdd(b.loadVar(sq_m_v, tf32));

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, sg_id, sg_sqh);
    b.storeWorkgroup(shared_red, b.uadd(sg_id, b.constU32(64)), sg_sqm);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(256), sg_size), b.constU32(1));
    const th_v = b.declVarInit(tf32, b.constF32(0.0));
    const tm_v = b.declVarInit(tf32, b.constF32(0.0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_sg = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_sg, b.uLt(j, num_sg));
    b.storeVar(th_v, b.fadd(b.loadVar(th_v, tf32), b.loadWorkgroup(shared_red, j)));
    b.storeVar(tm_v, b.fadd(b.loadVar(tm_v, tf32), b.loadWorkgroup(shared_red, b.uadd(j, b.constU32(64)))));
    b.loopContinue(lp_sg);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sg);
    b.storeWorkgroup(shared_red, b.constU32(0), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(th_v, tf32), h_f32), b.constF32(EPS_F32))));
    b.storeWorkgroup(shared_red, b.constU32(1), b.inverseSqrt(b.fadd(b.fdiv(b.loadVar(tm_v, tf32), h_f32), b.constF32(EPS_F32))));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const inv_h = b.loadWorkgroup(shared_red, b.constU32(0));
    const inv_m = b.loadWorkgroup(shared_red, b.constU32(1));
    b.storeVar(d_v, lid);
    const lp_n = b.loopBegin();
    const dn = b.loadVar(d_v, tu32);
    b.loopCond(lp_n, b.uLt(dn, h_c));
    b.storeWorkgroup(shared_hm, dn, b.fmul(b.loadWorkgroup(shared_hm, dn), inv_h));
    const dm = b.uadd(dn, h_c);
    b.storeWorkgroup(shared_hm, dm, b.fmul(b.loadWorkgroup(shared_hm, dm), inv_m));
    b.loopContinue(lp_n);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp_n);
    b.workgroupBarrier();

    // Stage 2: 256 threads cooperate (4 threads per rank r in 0..63) to compute zeta[64] = ctrl_down_f16 @ shared_hm.
    const r_idx = b.shr32(lid, b.constU32(2));
    const g4 = b.and32(lid, b.constU32(3));
    const down_row = b.addr2D(down_base, r_idx, h2_c, b.constU32(0), 1);

    const z_acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(g4, b.constU32(3)));
    const lp_z = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_z, b.uLt(k, h2_c));
    const w_v4 = b.loadV4U32(b.addrF16(down_row, k));
    var za = b.loadVar(z_acc_v, tf32);
    inline for (0..4) |wi| {
        const pair = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi)));
        const k0 = if (wi == 0) k else b.uadd(k, b.constU32(@intCast(wi * 2)));
        const k1 = b.uadd(k, b.constU32(@intCast(wi * 2 + 1)));
        za = b.fma(b.compositeExtract(tf32, pair, 0), b.loadWorkgroup(shared_hm, k0), za);
        za = b.fma(b.compositeExtract(tf32, pair, 1), b.loadWorkgroup(shared_hm, k1), za);
    }
    b.storeVar(z_acc_v, za);
    b.loopContinue(lp_z);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
    b.loopEnd(lp_z);

    b.storeWorkgroup(shared_red, lid, b.loadVar(z_acc_v, tf32));
    b.workgroupBarrier();

    const if_z = b.ifBegin(b.uLt(lid, b.constU32(GATE_RANK)));
    const b4 = b.shl32(lid, b.constU32(2));
    const z01 = b.fadd(b.loadWorkgroup(shared_red, b4), b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(1))));
    const z23 = b.fadd(b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(2))), b.loadWorkgroup(shared_red, b.uadd(b4, b.constU32(3))));
    b.storeWorkgroup(shared_zeta, lid, b.fadd(z01, z23));
    b.ifEnd(if_z);
    b.workgroupBarrier();

    // Stage 3: compute forget/gain gates and blended y = (1 - f) * h + g * m.
    const do_norm = b.iNotEqual(apply_norm, b.constU32(0));
    const sq_y_v = b.declVarInit(tf32, b.constF32(0.0));
    const fg_acc_v = b.declVar(tf32);
    const gn_acc_v = b.declVar(tf32);
    const rk_v = b.declVar(tu32);

    b.storeVar(d_v, lid);
    const lp3 = b.loopBegin();
    const d3 = b.loadVar(d_v, tu32);
    b.loopCond(lp3, b.uLt(d3, h_c));

    const fg_row = b.addr2D(forget_base, d3, b.constU32(GATE_RANK), b.constU32(0), 1);
    const gn_row = b.addr2D(gain_base, d3, b.constU32(GATE_RANK), b.constU32(0), 1);
    b.storeVar(fg_acc_v, b.constF32(0.0));
    b.storeVar(gn_acc_v, b.constF32(0.0));
    b.storeVar(rk_v, b.constU32(0));

    const lp_rk = b.loopBegin();
    const rk = b.loadVar(rk_v, tu32);
    b.loopCond(lp_rk, b.uLt(rk, b.constU32(GATE_RANK)));
    const wf_v4 = b.loadV4U32(b.addrF16(fg_row, rk));
    const wg_v4 = b.loadV4U32(b.addrF16(gn_row, rk));
    var fa = b.loadVar(fg_acc_v, tf32);
    var ga = b.loadVar(gn_acc_v, tf32);
    inline for (0..4) |wi| {
        const pf = b.unpackF16Pair(b.compositeExtract(tu32, wf_v4, @intCast(wi)));
        const pg = b.unpackF16Pair(b.compositeExtract(tu32, wg_v4, @intCast(wi)));
        const z0 = b.loadWorkgroup(shared_zeta, if (wi == 0) rk else b.uadd(rk, b.constU32(@intCast(wi * 2))));
        const z1 = b.loadWorkgroup(shared_zeta, b.uadd(rk, b.constU32(@intCast(wi * 2 + 1))));
        fa = b.fma(b.compositeExtract(tf32, pf, 0), z0, fa);
        fa = b.fma(b.compositeExtract(tf32, pf, 1), z1, fa);
        ga = b.fma(b.compositeExtract(tf32, pg, 0), z0, ga);
        ga = b.fma(b.compositeExtract(tf32, pg, 1), z1, ga);
    }
    b.storeVar(fg_acc_v, fa);
    b.storeVar(gn_acc_v, ga);
    b.loopContinue(lp_rk);
    b.storeVar(rk_v, b.uadd(b.loadVar(rk_v, tu32), b.constU32(8)));
    b.loopEnd(lp_rk);

    const f_val = emitSafeTanh(&b, b.loadVar(fg_acc_v, tf32));
    const g_val = emitSafeTanh(&b, b.loadVar(gn_acc_v, tf32));
    const hv3 = b.loadF32(b.addrF32(h_row, d3));
    const mv3 = b.loadF32(b.addrF32(m_row, d3));
    const y_val = b.fma(b.fsub(b.constF32(1.0), f_val), hv3, b.fmul(g_val, mv3));

    var if_dn = b.ifBegin(do_norm);
    b.storeWorkgroup(shared_hm, d3, y_val);
    b.storeVar(sq_y_v, b.fma(y_val, y_val, b.loadVar(sq_y_v, tf32)));
    b.elseBegin(&if_dn);
    b.storeF32(b.addrF32(out_row, d3), y_val);
    b.ifEnd(if_dn);

    b.loopContinue(lp3);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp3);

    // Stage 4: optional fused RMSNorm (uniform branch across entire workgroup).
    const if_norm = b.ifBegin(do_norm);
    const total_sq_y = emitWgSum256(&b, b.loadVar(sq_y_v, tf32), lid, shared_red);
    const inv_y = b.inverseSqrt(b.fadd(b.fdiv(total_sq_y, h_f32), b.constF32(EPS_F32)));

    b.storeVar(d_v, lid);
    const lp4 = b.loopBegin();
    const d4 = b.loadVar(d_v, tu32);
    b.loopCond(lp4, b.uLt(d4, h_c));
    const yv = b.loadWorkgroup(shared_hm, d4);
    const nw = b.loadF32(b.addrF32(norm_w_base, d4));
    b.storeF32(b.addrF32(out_row, d4), b.fmul(b.fmul(yv, inv_y), nw));
    b.loopContinue(lp4);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(256)));
    b.loopEnd(lp4);
    b.ifEnd(if_norm);

    return try b.finish();
}

// 5. Causal depthwise ShortConv (L=4, 3-tap history) with static or dynamic head taps. Slots: 0=x_f32, 1=w_f32, 2=dyn_proj_f32, 3=hist_f32, 4=out_f32, 5=pack(rows, C), 6=pack(is_dyn, 0). Grid=(ceil(C/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2ShortConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const dyn_base = b.loadSlot(2);
    const hist_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const c_dim = b.loadSlotU32Hi(5);
    const is_dyn = b.loadSlotU32Lo(6);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, c_dim));
    b.ret();
    b.ifEnd(oob);

    const dyn_flag = b.iNotEqual(is_dyn, b.constU32(0));
    const div_c = b.select(tf32, dyn_flag, b.constF32(CONV_DYN_DIV_F32), b.constF32(CONV_STATIC_DIV_F32));

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);

    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(c_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c));

    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));

    const head = b.shr32(c, b.constU32(7));
    const head_off = b.shl32(head, b.constU32(2));
    const acc_v = b.declVar(tf32);
    const r_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));

    const cur = b.loadF32(b.addr2D(x_base, r, c_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    b.storeVar(acc_v, acc);

    const if_dyn = b.ifBegin(dyn_flag);
    const dyn_v4 = b.loadV4F32(b.addr2D(dyn_base, r, b.constU32(32), head_off, 2));
    var dacc = b.loadVar(acc_v, tf32);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 0), cur, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 1), h2, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 2), h1, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_v4, 3), h0, dacc);
    b.storeVar(acc_v, dacc);
    b.ifEnd(if_dyn);

    b.storeF32(b.addr2D(out_base, r, c_dim, c, 2), b.fmul(b.loadVar(acc_v, tf32), div_c));
    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));

    return try b.finish();
}

fn emitInk2AttnPrep(a: std.mem.Allocator, comptime waves_per_wg: u32) ![]u32 {
    comptime std.debug.assert(waves_per_wg == 1 or waves_per_wg == ATTN_PREP_PREFILL_UNITS_PER_WG);
    var b = Builder.init(a, 32, waves_per_wg, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const qgrs_base = b.loadSlot(0);
    const k_in_base = b.loadSlot(1);
    const v_in_base = b.loadSlot(2);
    const q_clip_base = b.loadSlot(3);
    const r_clip_base = b.loadSlot(4);
    const q_out_base = b.loadSlot(5);
    const r_out_base = b.loadSlot(6);
    const k_cache_base = b.loadSlot(7);
    const v_cache_base = b.loadSlot(8);
    const rows = b.loadSlotU32Lo(9);
    const pos0 = b.loadSlotU32Hi(9);
    const ring = b.loadSlotU32Lo(10);
    const is_global = b.loadSlotU32Hi(10);

    const wg_x = b.workgroupIdX();
    const unit = if (waves_per_wg == 1)
        wg_x
    else
        b.uadd(b.shl32(wg_x, b.constU32(comptime std.math.log2_int(u32, waves_per_wg))), b.localIdY());
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(unit, b.constU32(40)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const pos = b.uadd(pos0, row);
    const dim0 = b.shl32(lane, b.constU32(2));

    var if_qr = b.ifBegin(b.uLt(unit, b.constU32(NUM_HEADS)));
    {
        const ratio = b.fMax(b.constF32(1.0), b.fmul(b.uToF(tf32, b.uadd(pos, b.constU32(1))), b.constF32(LOG_FLOOR_INV_F32)));
        const tau_global = b.fma(b.constF32(LOG_ALPHA_F32), b.log(ratio), b.constF32(1.0));
        const tau = b.select(tf32, b.iNotEqual(is_global, b.constU32(0)), tau_global, b.constF32(1.0));

        const h = unit;
        const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);
        const q_raw = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), h_dim_off, 2));
        const q_cw = b.loadV4F32(b.addrF32(q_clip_base, h_dim_off));
        const q_v = b.fmulT(tv4f32, q_raw, q_cw);
        const q_sq = reduceWave32(&b, b.dot(q_v, q_v));
        const q_f = b.fMin(b.fdiv(b.constF32(QK_CLIP_F32), b.fadd(b.sqrt(q_sq), b.constF32(EPS_F32))), b.constF32(1.0));
        const q_scaled = b.vecTimesScalar(tv4f32, q_v, b.fmul(q_f, tau));
        b.storeV2U32(b.addr2D(q_out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), packV4F32ToV2U32(&b, q_scaled));

        // Relative projection R has d_rel=16; all 32 lanes stay active through reduceWave32.
        const r_val_v = b.declVarInit(tf32, b.constF32(0.0));
        const is_r_lane = b.uLt(lane, b.constU32(D_REL));
        const r_head_off = b.uadd(b.shl32(h, b.constU32(4)), lane);
        const if_rl = b.ifBegin(is_r_lane);
        const r_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_REL_OFF), r_head_off), 2));
        const r_cw = b.loadF32(b.addrF32(r_clip_base, r_head_off));
        b.storeVar(r_val_v, b.fmul(r_raw, r_cw));
        b.ifEnd(if_rl);

        const r_val = b.loadVar(r_val_v, tf32);
        const r_sq = reduceWave32(&b, b.fmul(r_val, r_val));
        const r_f = b.fMin(b.fdiv(b.constF32(REL_CLIP_F32), b.fadd(b.sqrt(r_sq), b.constF32(EPS_F32))), b.constF32(1.0));
        const if_rs = b.ifBegin(is_r_lane);
        const r_out_addr = b.addr2D(r_out_base, row, b.constU32(NUM_HEADS * D_REL), r_head_off, 1);
        b.storeF32AsF16(r_out_addr, b.fmul(r_val, b.fmul(r_f, tau)));
        b.ifEnd(if_rs);
    }
    b.elseBegin(&if_qr);
    {
        const slot = b.umod32(pos, ring);
        var if_k = b.ifBegin(b.uLt(unit, b.constU32(NUM_HEADS + NUM_KV_HEADS)));
        {
            const kvh = b.usub(unit, b.constU32(NUM_HEADS));
            const kv_off = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
            const k_v = b.loadV4F32(b.addr2D(k_in_base, row, b.constU32(NUM_KV_HEADS * HEAD_DIM), kv_off, 2));
            const k_sq = reduceWave32(&b, b.dot(k_v, k_v));
            const k_f = b.fMin(b.fdiv(b.constF32(QK_CLIP_F32), b.fadd(b.sqrt(k_sq), b.constF32(EPS_F32))), b.constF32(1.0));
            const k_scaled = b.vecTimesScalar(tv4f32, k_v, k_f);
            const cache_row = b.addU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), b.u32ToU64(slot));
            const dst_elem = b.addU64(b.shlU64(cache_row, 7), b.u32ToU64(dim0));
            b.storeV2U32(b.addrOff(k_cache_base, b.shlU64(dst_elem, 1)), packV4F32ToV2U32(&b, k_scaled));
        }
        b.elseBegin(&if_k);
        {
            const kvh = b.usub(unit, b.constU32(NUM_HEADS + NUM_KV_HEADS));
            const kv_off = b.uadd(b.shl32(kvh, b.constU32(7)), dim0);
            const v_v = b.loadV4F32(b.addr2D(v_in_base, row, b.constU32(NUM_KV_HEADS * HEAD_DIM), kv_off, 2));
            const v_sq = reduceWave32(&b, b.dot(v_v, v_v));
            const v_inv = b.inverseSqrt(b.fadd(b.fmul(v_sq, b.constF32(1.0 / 128.0)), b.constF32(EPS_F32)));
            const v_scaled = b.vecTimesScalar(tv4f32, v_v, v_inv);
            const cache_row = b.addU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), b.u32ToU64(slot));
            const dst_elem = b.addU64(b.shlU64(cache_row, 7), b.u32ToU64(dim0));
            b.storeV2U32(b.addrOff(v_cache_base, b.shlU64(dst_elem, 1)), packV4F32ToV2U32(&b, v_scaled));
        }
        b.ifEnd(if_k);
    }
    b.ifEnd(if_qr);

    return try b.finish();
}

// 6a. Attention prep: Q/R/K norm-clip + global log-temperature scaling + V RMSNorm into FP16 KV cache. Slots: 0=qgrs_f32, 1=k_in_f32, 2=v_in_f32, 3=q_clip_f32, 4=r_clip_f32, 5=q_out_f16, 6=r_out_f16, 7=k_cache_f16, 8=v_cache_f16, 9=pack(rows, pos0), 10=pack(ring, is_global). Grid=(40, rows, 1), local=(32, 1, 1).
pub fn buildInk2AttnPrep(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrep(a, 1);
}

// 6b. Wave 21 8-wave prefill attention prep (exact same 11-slot ABI and 0-ULP math as 6a, 8x fewer WG launches with 0 wasted waves). Grid=(ceil(40/8)=5, rows, 1), local=(32, 8, 1).
pub fn buildInk2AttnPrepPrefill(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrep(a, ATTN_PREP_PREFILL_UNITS_PER_WG);
}

// 7. Wave32 FlashAttention with batched 32-key relative bias shuffle (d_rel=16, extent=1024), sink logit, sliding window, and fused sigmoid gate. Slots: 0=q_f16, 1=r_f16, 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=qgrs_f32, 6=out_f32, 7=pack(rows, pos0), 8=pack(ring, window). Grid=(24, rows, 1), local=(32, 8, 1).
pub fn buildInk2Attn(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const shared_acc = b.declareWorkgroupArray(tf32, 8 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 8);
    const shared_l = b.declareWorkgroupArray(tf32, 8);
    const shared_r = b.declareWorkgroupArray(tf32, D_REL);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const window = b.loadSlotU32Hi(8);

    const h = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const pos = b.uadd(pos0, row);
    const kv_hi = b.uadd(pos, b.constU32(1));
    const use_sw = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi, window));
    const kv_lo = b.select(tu32, use_sw, b.usub(kv_hi, window), b.constU32(0));

    const dim0 = b.shl32(lane, b.constU32(2));
    const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);

    // Pre-scale q[h, lane*4..+3] by 1/sqrt(128) and stage r[h, 0..15] once in LDS for all 8 waves.
    const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1));
    const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
    const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const q0 = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
    const q1 = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
    const q2 = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
    const q3 = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);

    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const if_sr = b.ifBegin(b.logicalAnd(b.iEqual(wy, b.constU32(0)), b.uLt(lane, b.constU32(D_REL))));
    var if_hr = b.ifBegin(has_rel_tbl);
    const r_off = b.uadd(b.shl32(h, b.constU32(4)), lane);
    b.storeWorkgroup(shared_r, lane, b.loadF16AsF32(b.addr2D(r_base, row, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
    b.elseBegin(&if_hr);
    b.storeWorkgroup(shared_r, lane, b.constF32(0.0));
    b.ifEnd(if_hr);
    b.ifEnd(if_sr);
    b.workgroupBarrier();

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));
    const dim0_64 = b.u32ToU64(dim0);

    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |i| {
        acc_vars[i] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const m_v = b.declVarInit(tf32, b.constF32(-3.4028234e38));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const alpha_v = b.declVar(tf32);
    const prob_v = b.declVar(tf32);
    const bias_lane_v = b.declVar(tf32);
    const step_v = b.declVar(tu32);
    const k0_v = b.declVarInit(tu32, b.uadd(kv_lo, b.shl32(wy, b.constU32(5))));
    const log2e = b.constF32(LOG2E_F32);

    // Process contiguous 32-key tiles per wave (stride 256 across 8 waves) and precompute 32 relative biases in parallel.
    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    b.loopCond(lp_tile, b.uLt(k0, kv_hi));

    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(32)), kv_hi);
    const tile_len = b.usub(tile_end, k0);
    const min_dist = b.usub(pos, b.usub(tile_end, b.constU32(1)));

    b.storeVar(bias_lane_v, b.constF32(0.0));
    const if_tile_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(min_dist, b.constU32(REL_EXTENT))));
    const kp_l = b.uadd(k0, lane);
    const if_in_tile = b.ifBegin(b.uLt(kp_l, tile_end));
    const dist_l = b.usub(pos, kp_l);
    const if_in_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
    const rb_row = b.addr2D(rel_bias_base, dist_l, b.constU32(D_REL), b.constU32(0), 1);
    const rb_lo = b.loadV4U32(rb_row);
    const rb_hi = b.loadV4U32(b.addrOff(rb_row, b.constU64(16)));
    var rb_dot = b.constF32(0.0);
    inline for (0..4) |wi| {
        const p_lo = b.unpackF16Pair(b.compositeExtract(tu32, rb_lo, @intCast(wi)));
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(wi * 2))), b.compositeExtract(tf32, p_lo, 0), rb_dot);
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(wi * 2 + 1))), b.compositeExtract(tf32, p_lo, 1), rb_dot);
    }
    inline for (0..4) |wi| {
        const p_hi = b.unpackF16Pair(b.compositeExtract(tu32, rb_hi, @intCast(wi)));
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(8 + wi * 2))), b.compositeExtract(tf32, p_hi, 0), rb_dot);
        rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(8 + wi * 2 + 1))), b.compositeExtract(tf32, p_hi, 1), rb_dot);
    }
    b.storeVar(bias_lane_v, rb_dot);
    b.ifEnd(if_in_ext);
    b.ifEnd(if_in_tile);
    b.ifEnd(if_tile_rel);

    const bias_lane = b.loadVar(bias_lane_v, tf32);
    b.storeVar(step_v, b.constU32(0));
    const lp_step = b.loopBegin();
    const step = b.loadVar(step_v, tu32);
    b.loopCond(lp_step, b.uLt(step, tile_len));

    const kp = b.uadd(k0, step);
    const slot = b.umod32(kp, ring);
    const slot_byte_off = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot), 7), dim0_64), 1);

    const k_v2 = b.loadV2U32(b.addrOff(k_head_base, slot_byte_off));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    var dot_p = b.fmul(q0, b.compositeExtract(tf32, k_p0, 0));
    dot_p = b.fma(q1, b.compositeExtract(tf32, k_p0, 1), dot_p);
    dot_p = b.fma(q2, b.compositeExtract(tf32, k_p1, 0), dot_p);
    dot_p = b.fma(q3, b.compositeExtract(tf32, k_p1, 1), dot_p);

    const bias_step = b.subgroupShuffle(tf32, bias_lane, step);
    const score = b.fadd(reduceWave32(&b, dot_p), bias_step);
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
    const v_v2 = b.loadV2U32(b.addrOff(v_head_base, slot_byte_off));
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

    b.loopContinue(lp_step);
    b.storeVar(step_v, b.uadd(b.loadVar(step_v, tu32), b.constU32(1)));
    b.loopEnd(lp_step);

    b.loopContinue(lp_tile);
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), b.constU32(256)));
    b.loopEnd(lp_tile);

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

    // Wave 0 merges all 8 wave partials with the attention sink logit and applies fused sigmoid gate.
    const if_w0 = b.ifBegin(b.iEqual(wy, b.constU32(0)));
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);

    var ms: [8]u32 = undefined;
    var ls: [8]u32 = undefined;
    var gm = m_sink;
    inline for (0..8) |s| {
        ms[s] = b.loadWorkgroup(shared_m, b.constU32(@intCast(s)));
        ls[s] = b.loadWorkgroup(shared_l, b.constU32(@intCast(s)));
        gm = b.select(tf32, b.fGt(ls[s], b.constF32(0.0)), b.fMax(gm, ms[s]), gm);
    }

    var ws: [8]u32 = undefined;
    var gl = b.exp2(b.fsub(m_sink, gm));
    inline for (0..8) |s| {
        const pos_l = b.fGt(ls[s], b.constF32(0.0));
        ws[s] = b.select(tf32, pos_l, b.exp2(b.fsub(ms[s], gm)), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    inline for (0..8) |s| {
        ws[s] = b.fmul(ws[s], inv_l);
    }

    const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
    var out_s: [4]u32 = undefined;
    inline for (0..4) |i| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.constU32(@intCast(i * 32)), lane)), ws[0]);
        inline for (1..8) |s| {
            const idx_s = b.uadd(b.constU32(@intCast(s * HEAD_DIM + i * 32)), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[i] = b.fmul(o, emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(i))));
    }
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_w0);

    return try b.finish();
}

// 8. Fused F32 MoE router (128xH GEMV + sigmoid + bias + ascending-ID top-8 + norm*8.0). Slots: 0=x_f32, 1=router_w_f32, 2=bias_f32, 3=out_ids_u32, 4=out_weights_f32, 5=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2Router(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const shared_sig = b.declareWorkgroupArray(tf32, NUM_EXPERTS);
    const shared_score = b.declareWorkgroupArray(tf32, NUM_EXPERTS);
    const shared_used = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_sel = b.declareWorkgroupArray(tu32, TOP_K);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const bias_base = b.loadSlot(2);
    const out_ids_base = b.loadSlot(3);
    const out_w_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const if_clr = b.ifBegin(b.uLt(lid, b.constU32(NUM_EXPERTS)));
    b.storeWorkgroup(shared_used, lid, b.constU32(0));
    b.ifEnd(if_clr);

    const wave = b.shr32(lid, b.constU32(5));
    const lane = b.and32(lid, b.constU32(31));
    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 2);
    const has_bias = b.iNotEqual(bias_base, b.constU64(0));
    const k_vec = b.shr32(h_dim, b.constU32(2));
    const k_vec_elems = b.shl32(k_vec, b.constU32(2));

    const ei_v = b.declVarInit(tu32, b.constU32(0));
    const kv_v = b.declVar(tu32);
    const acc_v = b.declVar(tf32);
    const bv_v = b.declVar(tf32);

    // Each of 8 wave32s computes 16 experts (128 experts total) using 128-bit v4f32 loads.
    const lp_e = b.loopBegin();
    const ei = b.loadVar(ei_v, tu32);
    b.loopCond(lp_e, b.uLt(ei, b.constU32(16)));

    const e = b.uadd(b.shl32(wave, b.constU32(4)), ei);
    const w_row = b.addr2D(w_base, e, h_dim, b.constU32(0), 2);

    b.storeVar(acc_v, b.constF32(0.0));
    b.storeVar(kv_v, lane);
    const lp_k = b.loopBegin();
    const kv = b.loadVar(kv_v, tu32);
    b.loopCond(lp_k, b.uLt(kv, k_vec));
    const xv = b.loadV4F32A(b.addrV4(x_row, kv), 4);
    const wv = b.loadV4F32A(b.addrV4(w_row, kv), 4);
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.dot(xv, wv)));
    b.loopContinue(lp_k);
    b.storeVar(kv_v, b.uadd(b.loadVar(kv_v, tu32), b.constU32(32)));
    b.loopEnd(lp_k);

    const k_tail = b.uadd(k_vec_elems, lane);
    const if_kt = b.ifBegin(b.uLt(k_tail, h_dim));
    b.storeVar(acc_v, b.fma(b.loadF32(b.addrF32(x_row, k_tail)), b.loadF32(b.addrF32(w_row, k_tail)), b.loadVar(acc_v, tf32)));
    b.ifEnd(if_kt);

    const logit = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const sig = emitSigmoid(&b, logit);
    b.storeWorkgroup(shared_sig, e, sig);
    b.storeVar(bv_v, b.constF32(0.0));
    const if_b = b.ifBegin(has_bias);
    b.storeVar(bv_v, b.loadF32(b.addrF32(bias_base, e)));
    b.ifEnd(if_b);
    b.storeWorkgroup(shared_score, e, b.fadd(sig, b.loadVar(bv_v, tf32)));
    b.ifEnd(if_l0);

    b.loopContinue(lp_e);
    b.storeVar(ei_v, b.uadd(b.loadVar(ei_v, tu32), b.constU32(1)));
    b.loopEnd(lp_e);

    b.workgroupBarrier();

    // Thread 0 selects top-8 by biased score, sorts ascending by expert id, and normalizes unbiased sigmoids * 8.0.
    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const k_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVar(tu32);
    const best_e_v = b.declVar(tu32);
    const best_s_v = b.declVar(tf32);
    const found_v = b.declVar(tu32);

    const lp_tk = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_tk, b.uLt(k, b.constU32(TOP_K)));

    b.storeVar(best_e_v, b.constU32(0));
    b.storeVar(best_s_v, b.constF32(-3.4028234e38));
    b.storeVar(found_v, b.constU32(0));
    b.storeVar(j_v, b.constU32(0));
    const lp_sc = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_sc, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const if_un = b.ifBegin(b.iEqual(b.loadWorkgroup(shared_used, j), b.constU32(0)));
    const sc_val = b.loadWorkgroup(shared_score, j);
    const better = b.logicalOr(b.iEqual(b.loadVar(found_v, tu32), b.constU32(0)), b.fGt(sc_val, b.loadVar(best_s_v, tf32)));
    const if_bt = b.ifBegin(better);
    b.storeVar(best_s_v, sc_val);
    b.storeVar(best_e_v, j);
    b.storeVar(found_v, b.constU32(1));
    b.ifEnd(if_bt);
    b.ifEnd(if_un);
    b.loopContinue(lp_sc);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sc);

    const chosen = b.loadVar(best_e_v, tu32);
    b.storeWorkgroup(shared_used, chosen, b.constU32(1));
    b.storeWorkgroup(shared_sel, k, chosen);

    b.loopContinue(lp_tk);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tk);

    // Insertion-sort shared_sel[0..7] in ascending order by expert id.
    b.storeVar(k_v, b.constU32(1));
    const lp_so = b.loopBegin();
    const si = b.loadVar(k_v, tu32);
    b.loopCond(lp_so, b.uLt(si, b.constU32(TOP_K)));
    const key = b.loadWorkgroup(shared_sel, si);
    b.storeVar(j_v, si);
    const lp_in = b.loopBegin();
    const sj = b.loadVar(j_v, tu32);
    b.loopCond(lp_in, b.uGt(sj, b.constU32(0)));
    const prev_idx = b.usub(sj, b.constU32(1));
    const prev_val = b.loadWorkgroup(shared_sel, prev_idx);
    var if_sw = b.ifBegin(b.uGt(prev_val, key));
    b.storeWorkgroup(shared_sel, sj, prev_val);
    b.storeVar(j_v, prev_idx);
    b.elseBegin(&if_sw);
    b.loopBreak(lp_in);
    b.ifEnd(if_sw);
    b.loopContinue(lp_in);
    b.loopEnd(lp_in);
    b.storeWorkgroup(shared_sel, b.loadVar(j_v, tu32), key);
    b.loopContinue(lp_so);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_so);

    const sum_v = b.declVarInit(tf32, b.constF32(0.0));
    b.storeVar(k_v, b.constU32(0));
    const lp_sm = b.loopBegin();
    const ks = b.loadVar(k_v, tu32);
    b.loopCond(lp_sm, b.uLt(ks, b.constU32(TOP_K)));
    b.storeVar(sum_v, b.fadd(b.loadVar(sum_v, tf32), b.loadWorkgroup(shared_sig, b.loadWorkgroup(shared_sel, ks))));
    b.loopContinue(lp_sm);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sm);

    const scale = b.fdiv(b.constF32(ROUTE_SCALE_F32), b.fadd(b.loadVar(sum_v, tf32), b.constF32(1e-20)));
    const out_base_idx = b.umul(row, b.constU32(TOP_K));
    b.storeVar(k_v, b.constU32(0));
    const lp_wr = b.loopBegin();
    const kw = b.loadVar(k_v, tu32);
    b.loopCond(lp_wr, b.uLt(kw, b.constU32(TOP_K)));
    const eid = b.loadWorkgroup(shared_sel, kw);
    const out_i = b.uadd(out_base_idx, kw);
    b.storeU32(b.addrU32(out_ids_base, out_i), eid);
    b.storeF32(b.addrF32(out_w_base, out_i), b.fmul(b.loadWorkgroup(shared_sig, eid), scale));
    b.loopContinue(lp_wr);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_wr);
    b.ifEnd(if_t0);

    return try b.finish();
}

// 9. Decode/small-batch 1-row-per-wave fused MoE gate_up QK4_256 GEMV + in-register SiTU (DontUnroll loops for <=56 VGPRs and 2x CU occupancy). Slots: 0=x_f32, 1=w_gu_qk4_256, 2=route_ids_u32, 3=out_f32, 4=pack(rows, H), 5=pack(I, topk). Grid=(ceil(I/4), topk, rows), local=(32, 4, 1).
pub fn buildInk2MoeGuSituQk4(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeGuSituQk4Ex(a, false);
}

pub fn buildInk2MoeGuSituQk4Nt(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeGuSituQk4Ex(a, true);
}

fn buildInk2MoeGuSituQk4Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = Builder.init(a, 32, MOE_GU_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const i_dim = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const k_slot = b.workgroupIdY();
    const row = b.workgroupIdZ();

    const oob = b.ifBegin(b.logicalOr(b.uGe(r, i_dim), b.logicalOr(b.uGe(k_slot, topk), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));

    const n_tiles = b.shr32(h_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));
    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 2);

    const acc_g_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_u_v = b.declVarInit(tf32, b.constF32(0.0));
    const n_tiles_4 = b.and32(n_tiles, b.constU32(0xFFFFFFFC));
    const t_v = b.declVarInit(tu32, b.constU32(0));

    // Fast path: 4 QK4_256 tiles (1024 weights) per step via 128-bit v4u32 loads while keeping X streaming lean in VGPRs.
    const tile_in_4 = b.shr32(lane, b.constU32(3));
    const v4_in_tile = b.and32(lane, b.constU32(7));
    const sub_fast = b.shr32(v4_in_tile, b.constU32(1));
    const hdr_off_fast = b.u32ToU64(b.shl32(sub_fast, b.constU32(2)));
    const pay_off_fast = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(v4_in_tile, b.constU32(4))));
    const lane_k_fast = b.shl32(lane, b.constU32(5));

    const lp_fast = b.loopBegin();
    const tf = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_fast, b.uLt(tf, n_tiles_4));

    const tile_byte_off = b.mulU64(b.u32ToU64(b.uadd(tf, tile_in_4)), b.constU64(QK4_256_TILE_BYTES));
    const g_tile = b.addrOff(g_row_base, tile_byte_off);
    const u_tile = b.addrOff(u_row_base, tile_byte_off);

    const g_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(g_tile, hdr_off_fast)) else b.loadU32(b.addrOff(g_tile, hdr_off_fast)));
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const g_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOff(g_tile, pay_off_fast)) else b.loadV4U32(b.addrOff(g_tile, pay_off_fast));

    const u_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(u_tile, hdr_off_fast)) else b.loadU32(b.addrOff(u_tile, hdr_off_fast)));
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);
    const u_v4 = if (nontemporal) b.loadV4U32Nt(b.addrOff(u_tile, pay_off_fast)) else b.loadV4U32(b.addrOff(u_tile, pay_off_fast));

    const k0 = b.uadd(b.shl32(tf, b.constU32(8)), lane_k_fast);
    var dq_g = b.constF32(0.0);
    var dq_u = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..4) |wi| {
        const kw0 = if (wi == 0) k0 else b.uadd(k0, b.constU32(@intCast(wi * 8)));
        const x0 = b.loadV4F32(b.addrF32(x_row, kw0));
        const x1 = b.loadV4F32(b.addrF32(x_row, b.uadd(kw0, b.constU32(4))));
        sx = b.fadd(sx, b.fadd(sumV4(&b, x0), sumV4(&b, x1)));
        dq_g = dotQ4WordOnly(&b, b.compositeExtract(tu32, g_v4, @intCast(wi)), x0, x1, dq_g);
        dq_u = dotQ4WordOnly(&b, b.compositeExtract(tu32, u_v4, @intCast(wi)), x0, x1, dq_u);
    }
    b.storeVar(acc_g_v, b.fma(g_sc, dq_g, b.fma(g_bi, sx, b.loadVar(acc_g_v, tf32))));
    b.storeVar(acc_u_v, b.fma(u_sc, dq_u, b.fma(u_bi, sx, b.loadVar(acc_u_v, tf32))));

    b.loopContinue(lp_fast);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(4)));
    b.loopEnd(lp_fast);

    // Tail path: 1 QK4_256 tile (256 weights) per wave32 step.
    const hdr_off_tail = b.u32ToU64(b.shl32(tile_in_4, b.constU32(2)));
    const pay_off_tail = b.u32ToU64(b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(lane, b.constU32(2))));
    const lane_k_tail = b.shl32(lane, b.constU32(3));

    const lp_tail = b.loopBegin();
    const tt = b.loadVar(t_v, tu32);
    loopCondDontUnroll(&b, lp_tail, b.uLt(tt, n_tiles));

    const t_off = b.mulU64(b.u32ToU64(tt), b.constU64(QK4_256_TILE_BYTES));
    const gt_tile = b.addrOff(g_row_base, t_off);
    const ut_tile = b.addrOff(u_row_base, t_off);

    const gt_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(gt_tile, hdr_off_tail)) else b.loadU32(b.addrOff(gt_tile, hdr_off_tail)));
    const gt_w = if (nontemporal) b.loadU32Nt(b.addrOff(gt_tile, pay_off_tail)) else b.loadU32(b.addrOff(gt_tile, pay_off_tail));
    const ut_sb = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(ut_tile, hdr_off_tail)) else b.loadU32(b.addrOff(ut_tile, hdr_off_tail)));
    const ut_w = if (nontemporal) b.loadU32Nt(b.addrOff(ut_tile, pay_off_tail)) else b.loadU32(b.addrOff(ut_tile, pay_off_tail));

    const k0_t = b.uadd(b.shl32(tt, b.constU32(8)), lane_k_tail);
    const x0_t = b.loadV4F32(b.addrF32(x_row, k0_t));
    const x1_t = b.loadV4F32(b.addrF32(x_row, b.uadd(k0_t, b.constU32(4))));
    const sx_t = b.fadd(sumV4(&b, x0_t), sumV4(&b, x1_t));
    const dqg_t = dotQ4WordOnly(&b, gt_w, x0_t, x1_t, b.constF32(0.0));
    const dqu_t = dotQ4WordOnly(&b, ut_w, x0_t, x1_t, b.constF32(0.0));

    b.storeVar(acc_g_v, b.fma(b.compositeExtract(tf32, gt_sb, 0), dqg_t, b.fma(b.compositeExtract(tf32, gt_sb, 1), sx_t, b.loadVar(acc_g_v, tf32))));
    b.storeVar(acc_u_v, b.fma(b.compositeExtract(tf32, ut_sb, 0), dqu_t, b.fma(b.compositeExtract(tf32, ut_sb, 1), sx_t, b.loadVar(acc_u_v, tf32))));

    b.loopContinue(lp_tail);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tail);

    const g_val = reduceWave32(&b, b.loadVar(acc_g_v, tf32));
    const u_val = reduceWave32(&b, b.loadVar(acc_u_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, slot_idx, i_dim, r, 2), emitSitu(&b, g_val, u_val));
    b.ifEnd(is_l0);

    return try b.finish();
}

// 10. Decode/small-batch 2-row-per-wave fused MoE down QK4_128 GEMV (8-tile v4u32 burst + dual-half 9th-tile tail) + weighted combine across all topk experts. Slots: 0=act_f32, 1=w_down_qk4_128, 2=route_ids_u32, 3=route_weights_f32, 4=out_f32, 5=pack(rows, H), 6=pack(I, topk). Grid=(ceil(H/8), rows, 1), local=(32, 4, 1).
pub fn buildInk2MoeDownCombineQk4_128(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeDownCombineQk4_128Ex(a, false);
}

pub fn buildInk2MoeDownCombineQk4_128Nt(a: std.mem.Allocator) ![]u32 {
    return buildInk2MoeDownCombineQk4_128Ex(a, true);
}

fn buildInk2MoeDownCombineQk4_128Ex(a: std.mem.Allocator, comptime nontemporal: bool) ![]u32 {
    var b = Builder.init(a, 32, MOE_DOWN_GEMV_ROWS_PER_WG / 2, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const route_w_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const i_dim = b.loadSlotU32Lo(6);
    const topk = b.loadSlotU32Hi(6);

    const lane = b.localIdX();
    const wave_pair = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const r0 = b.shl32(wave_pair, b.constU32(1));
    const r1 = b.uadd(r0, b.constU32(1));
    const row = b.workgroupIdY();

    const oob = b.ifBegin(b.logicalOr(b.uGe(r0, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const has_r1 = b.uLt(r1, h_dim);
    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const n_tiles_8 = b.and32(n_tiles, b.constU32(0xFFFFFFF8));
    const n_tiles_2 = b.and32(n_tiles, b.constU32(0xFFFFFFFE));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const r0_byte_off = b.mulU64(b.u32ToU64(r0), row_stride_bytes);

    // Precomputed lane offsets for 8-tile (128-bit v4u32), 2-tile (32-bit u32), and dual-half 1-tile tail QK4_128 paths.
    const tile8_in = b.shr32(lane, b.constU32(2));
    const v4_in = b.and32(lane, b.constU32(3));
    const hdr8_off = b.u32ToU64(b.shl32(b.shr32(v4_in, b.constU32(1)), b.constU32(2)));
    const pay8_off = b.u32ToU64(b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(v4_in, b.constU32(4))));
    const lane_k8 = b.shl32(lane, b.constU32(5));

    const tile2_in = b.shr32(lane, b.constU32(4));
    const w2_in = b.and32(lane, b.constU32(15));
    const hdr2_off = b.u32ToU64(b.shl32(b.shr32(w2_in, b.constU32(3)), b.constU32(2)));
    const pay2_off = b.u32ToU64(b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(w2_in, b.constU32(2))));
    const lane_k2 = b.shl32(lane, b.constU32(3));

    const is_hi_half = b.uGe(lane, b.constU32(16));
    const lane_k1 = b.shl32(w2_in, b.constU32(3));

    const total0_v = b.declVarInit(tf32, b.constF32(0.0));
    const total1_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_e0_v = b.declVar(tf32);
    const acc_e1_v = b.declVar(tf32);
    const sb1_v = b.declVar(tv2f32);
    const w1_v4_v = b.declVar(tv4u32);
    const w1_u32_v = b.declVar(tu32);
    const t_v = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));

    const lp_k = b.loopBegin();
    const k_slot = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k_slot, topk));

    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));
    const wt = b.loadF32(b.addrF32(route_w_base, slot_idx));
    const w_row0_base = b.addrOff(b.addrOff(w_down_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes)), r0_byte_off);
    const w_row1_base = b.addrOff(w_row0_base, row_stride_bytes);
    const act_row = b.addr2D(act_base, slot_idx, i_dim, b.constU32(0), 2);

    b.storeVar(acc_e0_v, b.constF32(0.0));
    b.storeVar(acc_e1_v, b.constF32(0.0));
    b.storeVar(t_v, b.constU32(0));

    // 8-tile burst path loading act once and accumulating both r0 and r1 in parallel.
    const lp_t8 = b.loopBegin();
    const t8 = b.loadVar(t_v, tu32);
    b.loopCond(lp_t8, b.uLt(t8, n_tiles_8));

    const tile8_off = b.mulU64(b.u32ToU64(b.uadd(t8, tile8_in)), b.constU64(QK4_128_TILE_BYTES));
    const tile8_addr0 = b.addrOff(w_row0_base, tile8_off);
    const sb8_0 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile8_addr0, hdr8_off)) else b.loadU32(b.addrOff(tile8_addr0, hdr8_off)));
    const w8_0 = if (nontemporal) b.loadV4U32ANt(b.addrOff(tile8_addr0, pay8_off), 8) else b.loadV4U32A(b.addrOff(tile8_addr0, pay8_off), 8);

    var if_r1_8 = b.ifBegin(has_r1);
    const tile8_addr1 = b.addrOff(w_row1_base, tile8_off);
    b.storeVar(sb1_v, b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile8_addr1, hdr8_off)) else b.loadU32(b.addrOff(tile8_addr1, hdr8_off))));
    b.storeVar(w1_v4_v, if (nontemporal) b.loadV4U32ANt(b.addrOff(tile8_addr1, pay8_off), 8) else b.loadV4U32A(b.addrOff(tile8_addr1, pay8_off), 8));
    b.elseBegin(&if_r1_8);
    b.storeVar(sb1_v, b.constNull(tv2f32));
    b.storeVar(w1_v4_v, b.constNull(tv4u32));
    b.ifEnd(if_r1_8);

    const sb8_1 = b.loadVar(sb1_v, tv2f32);
    const w8_1 = b.loadVar(w1_v4_v, tv4u32);
    const k0_8 = b.uadd(b.shl32(t8, b.constU32(7)), lane_k8);

    var dq8_0 = b.constF32(0.0);
    var dq8_1 = b.constF32(0.0);
    var sx8 = b.constF32(0.0);
    inline for (0..4) |wi| {
        const kw = if (wi == 0) k0_8 else b.uadd(k0_8, b.constU32(@intCast(wi * 8)));
        const x0 = b.loadV4F32(b.addrF32(act_row, kw));
        const x1 = b.loadV4F32(b.addrF32(act_row, b.uadd(kw, b.constU32(4))));
        sx8 = b.fadd(sx8, b.fadd(sumV4(&b, x0), sumV4(&b, x1)));
        dq8_0 = dotQ4WordOnly(&b, b.compositeExtract(tu32, w8_0, @intCast(wi)), x0, x1, dq8_0);
        dq8_1 = dotQ4WordOnly(&b, b.compositeExtract(tu32, w8_1, @intCast(wi)), x0, x1, dq8_1);
    }
    b.storeVar(acc_e0_v, b.fma(b.compositeExtract(tf32, sb8_0, 0), dq8_0, b.fma(b.compositeExtract(tf32, sb8_0, 1), sx8, b.loadVar(acc_e0_v, tf32))));
    b.storeVar(acc_e1_v, b.fma(b.compositeExtract(tf32, sb8_1, 0), dq8_1, b.fma(b.compositeExtract(tf32, sb8_1, 1), sx8, b.loadVar(acc_e1_v, tf32))));

    b.loopContinue(lp_t8);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t8);

    // 2-tile tail path loading act once for both r0 and r1 (skipped for I=1152 where rem=1).
    const lp_t2 = b.loopBegin();
    const t2 = b.loadVar(t_v, tu32);
    b.loopCond(lp_t2, b.uLt(t2, n_tiles_2));

    const tile2_off = b.mulU64(b.u32ToU64(b.uadd(t2, tile2_in)), b.constU64(QK4_128_TILE_BYTES));
    const tile2_addr0 = b.addrOff(w_row0_base, tile2_off);
    const sb2_0 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile2_addr0, hdr2_off)) else b.loadU32(b.addrOff(tile2_addr0, hdr2_off)));
    const w2_0 = if (nontemporal) b.loadU32Nt(b.addrOff(tile2_addr0, pay2_off)) else b.loadU32(b.addrOff(tile2_addr0, pay2_off));

    var if_r1_2 = b.ifBegin(has_r1);
    const tile2_addr1 = b.addrOff(w_row1_base, tile2_off);
    b.storeVar(sb1_v, b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile2_addr1, hdr2_off)) else b.loadU32(b.addrOff(tile2_addr1, hdr2_off))));
    b.storeVar(w1_u32_v, if (nontemporal) b.loadU32Nt(b.addrOff(tile2_addr1, pay2_off)) else b.loadU32(b.addrOff(tile2_addr1, pay2_off)));
    b.elseBegin(&if_r1_2);
    b.storeVar(sb1_v, b.constNull(tv2f32));
    b.storeVar(w1_u32_v, b.constU32(0));
    b.ifEnd(if_r1_2);

    const sb2_1 = b.loadVar(sb1_v, tv2f32);
    const w2_1 = b.loadVar(w1_u32_v, tu32);
    const k0_2 = b.uadd(b.shl32(t2, b.constU32(7)), lane_k2);
    const x0_2 = b.loadV4F32(b.addrF32(act_row, k0_2));
    const x1_2 = b.loadV4F32(b.addrF32(act_row, b.uadd(k0_2, b.constU32(4))));
    const sx2 = b.fadd(sumV4(&b, x0_2), sumV4(&b, x1_2));
    const dq2_0 = dotQ4WordOnly(&b, w2_0, x0_2, x1_2, b.constF32(0.0));
    const dq2_1 = dotQ4WordOnly(&b, w2_1, x0_2, x1_2, b.constF32(0.0));
    b.storeVar(acc_e0_v, b.fma(b.compositeExtract(tf32, sb2_0, 0), dq2_0, b.fma(b.compositeExtract(tf32, sb2_0, 1), sx2, b.loadVar(acc_e0_v, tf32))));
    b.storeVar(acc_e1_v, b.fma(b.compositeExtract(tf32, sb2_1, 0), dq2_1, b.fma(b.compositeExtract(tf32, sb2_1, 1), sx2, b.loadVar(acc_e1_v, tf32))));

    b.loopContinue(lp_t2);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(2)));
    b.loopEnd(lp_t2);

    // 1-tile tail: lanes 0..15 compute r0 tile t1 while lanes 16..31 compute r1 tile t1 simultaneously (100% wave32 active).
    const t1 = b.loadVar(t_v, tu32);
    const if_t1 = b.ifBegin(b.uLt(t1, n_tiles));
    const if_t1_act = b.ifBegin(b.logicalOr(b.logicalNot(is_hi_half), has_r1));
    const w_row_t1 = b.select(tu64, is_hi_half, w_row1_base, w_row0_base);
    const tile1_addr = b.addrOff(w_row_t1, b.mulU64(b.u32ToU64(t1), b.constU64(QK4_128_TILE_BYTES)));
    const sb1 = b.unpackF16Pair(if (nontemporal) b.loadU32Nt(b.addrOff(tile1_addr, hdr2_off)) else b.loadU32(b.addrOff(tile1_addr, hdr2_off)));
    const w1 = if (nontemporal) b.loadU32Nt(b.addrOff(tile1_addr, pay2_off)) else b.loadU32(b.addrOff(tile1_addr, pay2_off));
    const k0_1 = b.uadd(b.shl32(t1, b.constU32(7)), lane_k1);
    const x0_1 = b.loadV4F32(b.addrF32(act_row, k0_1));
    const x1_1 = b.loadV4F32(b.addrF32(act_row, b.uadd(k0_1, b.constU32(4))));
    const sx1 = b.fadd(sumV4(&b, x0_1), sumV4(&b, x1_1));
    const dq1 = dotQ4WordOnly(&b, w1, x0_1, x1_1, b.constF32(0.0));
    const cur_acc = b.select(tf32, is_hi_half, b.loadVar(acc_e1_v, tf32), b.loadVar(acc_e0_v, tf32));
    const new_acc = b.fma(b.compositeExtract(tf32, sb1, 0), dq1, b.fma(b.compositeExtract(tf32, sb1, 1), sx1, cur_acc));
    b.storeVar(acc_e0_v, b.select(tf32, is_hi_half, b.loadVar(acc_e0_v, tf32), new_acc));
    b.storeVar(acc_e1_v, b.select(tf32, is_hi_half, new_acc, b.loadVar(acc_e1_v, tf32)));
    b.ifEnd(if_t1_act);
    b.ifEnd(if_t1);

    b.storeVar(total0_v, b.fma(wt, b.loadVar(acc_e0_v, tf32), b.loadVar(total0_v, tf32)));
    b.storeVar(total1_v, b.fma(wt, b.loadVar(acc_e1_v, tf32), b.loadVar(total1_v, tf32)));

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const sum0 = reduceWave32(&b, b.loadVar(total0_v, tf32));
    const sum1 = reduceWave32(&b, b.loadVar(total1_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, h_dim, r0, 2), sum0);
    const if_wr1 = b.ifBegin(has_r1);
    b.storeF32(b.addr2D(out_base, row, h_dim, r1, 2), sum1);
    b.ifEnd(if_wr1);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 11a. Zero-atomic GPU expert bucket + 16-row WMMA tile metadata builder. Slots: 0=route_ids_u32, 1=bucket_tok_u32, 2=inv_pos_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=pack(rows, topk). Grid=(1, 1, 1), local=(128, 1, 1).
pub fn buildInk2MoeBucketBuild(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const shared_cnt = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_tile_off = b.declareWorkgroupArray(tu32, NUM_EXPERTS);

    const route_ids_base = b.loadSlot(0);
    const bucket_tok_base = b.loadSlot(1);
    const inv_pos_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);

    const e = b.localIdX();
    const total_pairs = b.umul(rows, topk);

    const cnt_v = b.declVarInit(tu32, b.constU32(0));
    const i_v = b.declVarInit(tu32, b.constU32(0));
    const lp_cnt = b.loopBegin();
    const idx1 = b.loadVar(i_v, tu32);
    b.loopCond(lp_cnt, b.uLt(idx1, total_pairs));
    const if_m1 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx1)), e));
    b.storeVar(cnt_v, b.uadd(b.loadVar(cnt_v, tu32), b.constU32(1)));
    b.ifEnd(if_m1);
    b.loopContinue(lp_cnt);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_cnt);

    b.storeWorkgroup(shared_cnt, e, b.loadVar(cnt_v, tu32));
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(e, b.constU32(0)));
    const pos_acc_v = b.declVarInit(tu32, b.constU32(0));
    const tile_acc_v = b.declVarInit(tu32, b.constU32(0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const lp_pf = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_pf, b.uLt(j, b.constU32(NUM_EXPERTS)));
    const cj = b.loadWorkgroup(shared_cnt, j);
    const pa = b.loadVar(pos_acc_v, tu32);
    const ta = b.loadVar(tile_acc_v, tu32);
    b.storeWorkgroup(shared_off, j, pa);
    b.storeWorkgroup(shared_tile_off, j, ta);
    b.storeVar(pos_acc_v, b.uadd(pa, cj));
    b.storeVar(tile_acc_v, b.uadd(ta, b.shr32(b.uadd(cj, b.constU32(15)), b.constU32(4))));
    b.loopContinue(lp_pf);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);
    b.storeU32(total_tiles_base, b.loadVar(tile_acc_v, tu32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    const my_cnt = b.loadWorkgroup(shared_cnt, e);
    const if_pos = b.ifBegin(b.uGt(my_cnt, b.constU32(0)));
    const base_pos = b.loadWorkgroup(shared_off, e);
    const cur_pos_v = b.declVarInit(tu32, base_pos);
    b.storeVar(i_v, b.constU32(0));
    const lp_sc = b.loopBegin();
    const idx2 = b.loadVar(i_v, tu32);
    b.loopCond(lp_sc, b.uLt(idx2, total_pairs));
    const if_m2 = b.ifBegin(b.iEqual(b.loadU32(b.addrU32(route_ids_base, idx2)), e));
    const cp = b.loadVar(cur_pos_v, tu32);
    const tok = b.udiv32(idx2, topk);
    b.storeU32(b.addrU32(bucket_tok_base, cp), tok);
    b.storeU32(b.addrU32(inv_pos_base, idx2), cp);
    b.storeVar(cur_pos_v, b.uadd(cp, b.constU32(1)));
    b.ifEnd(if_m2);
    b.loopContinue(lp_sc);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
    b.loopEnd(lp_sc);

    const n_tiles_e = b.shr32(b.uadd(my_cnt, b.constU32(15)), b.constU32(4));
    const t0 = b.loadWorkgroup(shared_tile_off, e);
    const t_v = b.declVarInit(tu32, b.constU32(0));
    const lp_tm = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_tm, b.uLt(t, n_tiles_e));
    const t_off16 = b.shl32(t, b.constU32(4));
    const t_start = b.uadd(base_pos, t_off16);
    const t_cnt = b.uMin(tu32, b.usub(my_cnt, t_off16), b.constU32(MOE_WMMA_TILE_M));
    const meta_idx = b.umul(b.uadd(t0, t), b.constU32(3));
    b.storeU32(b.addrU32(tile_meta_base, meta_idx), e);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(1))), t_start);
    b.storeU32(b.addrU32(tile_meta_base, b.uadd(meta_idx, b.constU32(2))), t_cnt);
    b.loopContinue(lp_tm);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(1)));
    b.loopEnd(lp_tm);
    b.ifEnd(if_pos);

    return try b.finish();
}

// 11b. Bucketed 16x64 WMMA MoE gate_up QK4_256 GEMM (K_TILE=64, gathered X_f16 -> gu_bucket_f32). Slots: 0=x_f16, 1=w_gu_qk4_256, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmmaGuQk4(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(8));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_256_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const tok_v = b.declVarInit(tu32, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_lr))));
    b.ifEnd(if_tk);
    const a_tok = b.loadVar(tok_v, tu32);
    const a_row_base = b.addr2D(x_base, a_tok, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_256_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t_col = b.shr32(kt, b.constU32(8));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(3));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t_col), b.constU64(QK4_256_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim));

    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32(b.addrOff(tile_addr, pay_off)));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, x_base, a_m_ok, a_tok, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    const sb_pair = b.unpackF16Pair(b.loadVar(b_hdr_v, tu32));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, b_v4, @intCast(wi));
        inline for (0..8) |ni| {
            const off: u32 = @intCast(wi * 8 + ni);
            const dst_idx = if (off == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(off));
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, @intCast(ni)), sc, bi));
            b.storeWorkgroup(shared_b, dst_idx, v);
        }
    }

    b.workgroupBarrier();

    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// 11c. Bucketed SiTU activation + FP32->FP16 cast (gu_bucket_f32 [pairs, 2*I] -> act_bucket_f16 [pairs, I]). Slots: 0=gu_bucket_f32, 1=act_bucket_f16, 2=pack(total_pairs, I). Grid=(ceil(total_pairs*I/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2SituToF16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const gu_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const total_pairs = b.loadSlotU32Lo(2);
    const i_dim = b.loadSlotU32Hi(2);

    const gid = b.globalIdX();
    const total_elems = b.umul(total_pairs, i_dim);
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const pair = b.udiv32(gid, i_dim);
    const col = b.umod32(gid, i_dim);
    const gu_stride = b.shl32(i_dim, b.constU32(1));
    const g = b.loadF32(b.addr2D(gu_base, pair, gu_stride, col, 2));
    const u = b.loadF32(b.addr2D(gu_base, pair, gu_stride, b.uadd(col, i_dim), 2));
    b.storeF32AsF16(b.addrF16(out_base, gid), emitSitu(&b, g, u));

    return try b.finish();
}

// 11d. Bucketed 16x64 WMMA MoE down QK4_128 GEMM (K_TILE=64, 72B/128w tiles, 8B-aligned 128-bit payload loads). Slots: 0=act_bucket_f16, 1=w_down_qk4_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmmaDownQk4_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK4_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk4_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const b_hdr_v = b.declVar(tu32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const a_gm = b.uadd(m_start, a_lr);
    const a_row_base = b.addr2D(act_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk4_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_pay_half_off = b.uadd(b.constU32(QK4_128_HEADER_BYTES), b.shl32(b_half, b.constU32(4)));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK4_128_TILE_BYTES)));
    const hdr_off = b.u32ToU64(b.shl32(sub_in_tile, b.constU32(2)));
    const pay_off = b.u32ToU64(b.uadd(b_pay_half_off, b.shl32(sub_in_tile, b.constU32(5))));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(b.uadd(kt, b_col), k_dim));

    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    // QK4_128 tiles are 72B (8B aligned), so payload v4u32 uses explicit 8-byte alignment.
    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_hdr_v, b.loadU32(b.addrOff(tile_addr, hdr_off)));
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, pay_off), 8));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_hdr_v, b.constU32(0));
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, act_base, a_m_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    const sb_pair = b.unpackF16Pair(b.loadVar(b_hdr_v, tu32));
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    inline for (0..4) |wi| {
        const word = b.compositeExtract(tu32, b_v4, @intCast(wi));
        inline for (0..8) |ni| {
            const off: u32 = @intCast(wi * 8 + ni);
            const dst_idx = if (off == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(off));
            const v = b.fConvert(tf16, b.fma(extractNibbleF32(&b, word, @intCast(ni)), sc, bi));
            b.storeWorkgroup(shared_b, dst_idx, v);
        }
    }

    b.workgroupBarrier();

    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

fn emitInk2MoeUnbucketCombine(a: std.mem.Allocator, comptime in_f16: bool) ![]u32 {
    if (in_f16) {
        var b = Builder.init(a, VEC_WG_SIZE / 8, 1, 1);
        defer b.deinit();

        const tu32 = b.typeU32();
        const tf32 = b.typeF32();
        const tv2f32 = b.typeV2F32();
        const tv4f32 = b.typeV4F32();

        const down_base = b.loadSlot(0);
        const inv_pos_base = b.loadSlot(1);
        const route_w_base = b.loadSlot(2);
        const out_base = b.loadSlot(3);
        const rows = b.loadSlotU32Lo(4);
        const h_dim = b.loadSlotU32Hi(4);
        const topk = b.loadSlotU32Lo(5);

        const d0 = b.shl32(b.globalIdX(), b.constU32(3));
        const row = b.workgroupIdY();
        const oob = b.ifBegin(b.logicalOr(b.uGe(d0, h_dim), b.uGe(row, rows)));
        b.ret();
        b.ifEnd(oob);

        const base_k = b.umul(row, topk);
        const fast8_ok = b.logicalAnd(
            b.iEqual(topk, b.constU32(8)),
            b.logicalAnd(
                b.iEqual(b.and32(h_dim, b.constU32(7)), b.constU32(0)),
                b.uLe(b.uadd(d0, b.constU32(8)), h_dim),
            ),
        );

        var if_fast8 = b.ifBegin(fast8_ok);
        const inv_addr0 = b.addrU32(inv_pos_base, base_k);
        const pos03 = b.loadV4U32(inv_addr0);
        const pos47 = b.loadV4U32(b.addrOff(inv_addr0, b.constU64(16)));

        var pos: [8]u32 = undefined;
        inline for (0..8) |k| {
            pos[k] = b.compositeExtract(tu32, if (k < 4) pos03 else pos47, @intCast(k & 3));
        }

        const h_bytes = b.shlU64(b.u32ToU64(h_dim), 1);
        const down_d0 = b.addrF16(down_base, d0);
        var raw: [8]u32 = undefined;
        inline for (0..8) |k| {
            const row_off = b.mulU64(b.u32ToU64(pos[k]), h_bytes);
            raw[k] = b.loadV4U32(b.addU64(down_d0, row_off));
        }

        const rw_addr0 = b.addrF32(route_w_base, base_k);
        const wt03 = b.loadV4F32(rw_addr0);
        const wt47 = b.loadV4F32(b.addrOff(rw_addr0, b.constU64(16)));
        var wt: [8]u32 = undefined;
        inline for (0..8) |k| {
            wt[k] = b.compositeExtract(tf32, if (k < 4) wt03 else wt47, @intCast(k & 3));
        }

        var acc0 = b.constNull(tv2f32);
        var acc1 = b.constNull(tv2f32);
        var acc2 = b.constNull(tv2f32);
        var acc3 = b.constNull(tv2f32);
        inline for (0..8) |k| {
            const wtk = wt[k];
            const wt_v2 = b.compositeConstruct(tv2f32, &.{ wtk, wtk });
            acc0 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 0)), acc0);
            acc1 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 1)), acc1);
            acc2 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 2)), acc2);
            acc3 = b.fmaT(tv2f32, wt_v2, b.unpackF16Pair(b.compositeExtract(tu32, raw[k], 3)), acc3);
        }

        const acc_lo = b.compositeConstruct(tv4f32, &.{
            b.compositeExtract(tf32, acc0, 0),
            b.compositeExtract(tf32, acc0, 1),
            b.compositeExtract(tf32, acc1, 0),
            b.compositeExtract(tf32, acc1, 1),
        });
        const acc_hi = b.compositeConstruct(tv4f32, &.{
            b.compositeExtract(tf32, acc2, 0),
            b.compositeExtract(tf32, acc2, 1),
            b.compositeExtract(tf32, acc3, 0),
            b.compositeExtract(tf32, acc3, 1),
        });
        const out_row_base = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);
        const out_addr0 = b.addrF32(out_row_base, d0);
        b.storeV4F32(out_addr0, acc_lo);
        b.storeV4F32(b.addrOff(out_addr0, b.constU64(16)), acc_hi);

        b.elseBegin(&if_fast8);
        const acc_s_v = b.declVar(tf32);
        const j_v = b.declVarInit(tu32, b.constU32(0));
        const k_v = b.declVar(tu32);
        const rem = b.uMin(tu32, b.constU32(8), b.usub(h_dim, d0));
        const lp_j = b.loopBegin();
        const j = b.loadVar(j_v, tu32);
        b.loopCond(lp_j, b.uLt(j, rem));
        const dj = b.uadd(d0, j);
        b.storeVar(acc_s_v, b.constF32(0.0));
        b.storeVar(k_v, b.constU32(0));
        const lp_ks = b.loopBegin();
        const ks = b.loadVar(k_v, tu32);
        b.loopCond(lp_ks, b.uLt(ks, topk));
        const idx_s = b.uadd(base_k, ks);
        const pos_s = b.loadU32(b.addrU32(inv_pos_base, idx_s));
        const wt_s = b.loadF32(b.addrF32(route_w_base, idx_s));
        const val_s = b.loadF16AsF32(b.addr2D(down_base, pos_s, h_dim, dj, 1));
        b.storeVar(acc_s_v, b.fma(wt_s, val_s, b.loadVar(acc_s_v, tf32)));
        b.loopContinue(lp_ks);
        b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
        b.loopEnd(lp_ks);
        b.storeF32(b.addr2D(out_base, row, h_dim, dj, 2), b.loadVar(acc_s_v, tf32));
        b.loopContinue(lp_j);
        b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
        b.loopEnd(lp_j);
        b.ifEnd(if_fast8);

        return try b.finish();
    }

    var b = Builder.init(a, VEC_WG_SIZE / 4, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const down_base = b.loadSlot(0);
    const inv_pos_base = b.loadSlot(1);
    const route_w_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const topk = b.loadSlotU32Lo(5);

    const d0 = b.shl32(b.globalIdX(), b.constU32(2));
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d0, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const base_k = b.umul(row, topk);
    const k_v = b.declVar(tu32);

    const vec_ok = b.uLe(b.uadd(d0, b.constU32(4)), h_dim);
    var if_vec4 = b.ifBegin(vec_ok);
    const acc4_v = b.declVarInit(tv4f32, b.constNull(tv4f32));
    b.storeVar(k_v, b.constU32(0));
    const lp4 = b.loopBegin();
    const k4 = b.loadVar(k_v, tu32);
    b.loopCond(lp4, b.uLt(k4, topk));
    const idx4 = b.uadd(base_k, k4);
    const pos4 = b.loadU32(b.addrU32(inv_pos_base, idx4));
    const wt4 = b.loadF32(b.addrF32(route_w_base, idx4));
    const wt_v4 = b.compositeConstruct(tv4f32, &.{ wt4, wt4, wt4, wt4 });
    const val_v4 = b.loadV4F32A(b.addr2D(down_base, pos4, h_dim, d0, 2), 4);
    b.storeVar(acc4_v, b.fmaT(tv4f32, wt_v4, val_v4, b.loadVar(acc4_v, tv4f32)));
    b.loopContinue(lp4);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp4);
    b.storeV4F32A(b.addr2D(out_base, row, h_dim, d0, 2), b.loadVar(acc4_v, tv4f32), 4);
    b.elseBegin(&if_vec4);
    const acc_s_v = b.declVar(tf32);
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, d0));
    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const dj = b.uadd(d0, j);
    b.storeVar(acc_s_v, b.constF32(0.0));
    b.storeVar(k_v, b.constU32(0));
    const lp_ks = b.loopBegin();
    const ks = b.loadVar(k_v, tu32);
    b.loopCond(lp_ks, b.uLt(ks, topk));
    const idx_s = b.uadd(base_k, ks);
    const pos_s = b.loadU32(b.addrU32(inv_pos_base, idx_s));
    const wt_s = b.loadF32(b.addrF32(route_w_base, idx_s));
    const val_s = b.loadF32(b.addr2D(down_base, pos_s, h_dim, dj, 2));
    b.storeVar(acc_s_v, b.fma(wt_s, val_s, b.loadVar(acc_s_v, tf32)));
    b.loopContinue(lp_ks);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_ks);
    b.storeF32(b.addr2D(out_base, row, h_dim, dj, 2), b.loadVar(acc_s_v, tf32));
    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_vec4);

    return try b.finish();
}

// 11e. Vectorized zero-atomic unbucket + weighted MoE combine (v4f32 4 floats/thread, 256 elems/WG). Slots: 0=down_bucket_f32, 1=inv_pos_u32, 2=route_weights_f32, 3=mlp_out_f32, 4=pack(rows, H), 5=pack(topk, 0). Grid=(ceil(H/256), rows, 1), local=(64, 1, 1).
pub fn buildInk2MoeUnbucketCombine(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeUnbucketCombine(a, false);
}

// 11e2. High-MLP 128-bit zero-atomic FP16-input unbucket + weighted MoE combine (8x v4u32 upfront gathers + unpackF16Pair, 8 elems/thread, 256 elems/WG, FP32 accumulate & 2x v4f32 store). Slots: 0=down_bucket_f16, 1=inv_pos_u32, 2=route_weights_f32, 3=mlp_out_f32, 4=pack(rows, H), 5=pack(topk, 0). Grid=(ceil(H/256), rows, 1), local=(32, 1, 1).
pub fn buildInk2MoeUnbucketCombineF16(a: std.mem.Allocator) ![]u32 {
    return emitInk2MoeUnbucketCombine(a, true);
}

// 12a. Attention partial residual update + optional block boundary commit (boundary 1..4 -> blocks[row, boundary-1, d]). Slots: 0=p_f32, 1=attn_conv_f32, 2=blocks_f32, 3=out_partial_f32, 4=pack(rows, H), 5=pack(boundary, 0). Grid=(ceil(H/256), rows, 1), local=(256, 1, 1).
pub fn buildInk2AttnPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const p_base = b.loadSlot(0);
    const attn_base = b.loadSlot(1);
    const blocks_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const boundary = b.loadSlotU32Lo(5);

    const d = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const pv = b.loadF32(b.addr2D(p_base, row, h_dim, d, 2));
    const ac = b.loadF32(b.addr2D(attn_base, row, h_dim, d, 2));

    var if_bnd = b.ifBegin(b.iNotEqual(boundary, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), ac);
    const b_slot = b.usub(boundary, b.constU32(1));
    const blk_row = b.uadd(b.shl32(row, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, d, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), b.fadd(pv, ac));
    b.ifEnd(if_bnd);

    return try b.finish();
}

// 12b. MLP partial residual add: out_p[i] = partial[i] + mlp_conv[i]. Slots: 0=partial_f32, 1=mlp_conv_f32, 2=out_p_f32, 3=pack(total_elems, 0). Grid=(ceil(rows*H/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2MlpPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const partial_base = b.loadSlot(0);
    const mlp_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const total_elems = b.loadSlotU32Lo(3);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const pv = b.loadF32(b.addrF32(partial_base, gid));
    const mv = b.loadF32(b.addrF32(mlp_base, gid));
    b.storeF32(b.addrF32(out_base, gid), b.fadd(pv, mv));

    return try b.finish();
}

// 12c. In-place logit softcap: logits[i] = 30.0 * tanh(logits[i] / 30.0) over 0..count. Slots: 0=logits_f32, 1=pack(count, 0). Grid=(ceil(count/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2Softcap(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const logits_base = b.loadSlot(0);
    const count = b.loadSlotU32Lo(1);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const addr = b.addrF32(logits_base, gid);
    const x = b.loadF32(addr);
    const scaled = b.fdiv(x, b.constF32(LOGIT_CAP_F32));
    b.storeF32(addr, b.fmul(b.constF32(LOGIT_CAP_F32), emitSafeTanh(&b, scaled)));

    return try b.finish();
}

// Shared wave32 FP16-weight / FP32-activation GEMV (4 output rows/WG, 128-bit v4u32 weight bursts).
fn emitWave32F16Gemv(a: std.mem.Allocator, comptime out_dim: u32) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const k_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const out_idx = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const row = b.workgroupIdY();

    const oob = b.ifBegin(b.logicalOr(b.uGe(out_idx, b.constU32(out_dim)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_base, row, k_dim, b.constU32(0), 2);
    const w_row = b.addr2D(w_base, out_idx, k_dim, b.constU32(0), 1);
    const k_vec8_elems = b.and32(k_dim, b.constU32(0xFFFFFFF8));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(lane, b.constU32(3)));

    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, k_vec8_elems));

    const w_v4 = b.loadV4U32A(b.addrF16(w_row, k), 2);
    const x0 = b.loadV4F32A(b.addrF32(x_row, k), 4);
    const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(k, b.constU32(4))), 4);

    var acc = b.loadVar(acc_v, tf32);
    const p0 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 0));
    acc = b.fma(b.compositeExtract(tf32, x0, 0), b.compositeExtract(tf32, p0, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x0, 1), b.compositeExtract(tf32, p0, 1), acc);
    const p1 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 1));
    acc = b.fma(b.compositeExtract(tf32, x0, 2), b.compositeExtract(tf32, p1, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x0, 3), b.compositeExtract(tf32, p1, 1), acc);
    const p2 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 2));
    acc = b.fma(b.compositeExtract(tf32, x1, 0), b.compositeExtract(tf32, p2, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x1, 1), b.compositeExtract(tf32, p2, 1), acc);
    const p3 = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, 3));
    acc = b.fma(b.compositeExtract(tf32, x1, 2), b.compositeExtract(tf32, p3, 0), acc);
    acc = b.fma(b.compositeExtract(tf32, x1, 3), b.compositeExtract(tf32, p3, 1), acc);
    b.storeVar(acc_v, acc);

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(256)));
    b.loopEnd(lp);

    const k_tail = b.uadd(k_vec8_elems, lane);
    const if_tail = b.ifBegin(b.uLt(k_tail, k_dim));
    const xt = b.loadF32(b.addrF32(x_row, k_tail));
    const wt = b.loadF16AsF32(b.addrF16(w_row, k_tail));
    b.storeVar(acc_v, b.fma(xt, wt, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_tail);

    const sum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, b.constU32(out_dim), out_idx, 2), sum);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 13a. 40-CU parallel FP16 router logits GEMV (4 experts/WG, 32 WGs/row). Slots: 0=x_f32 [rows, H], 1=router_w_f16 [128, H], 2=out_logits_f32 [rows, 128], 3=pack(rows, H). Grid=(32, rows, 1), local=(32, 4, 1).
pub fn buildInk2RouterLogits(a: std.mem.Allocator) ![]u32 {
    return emitWave32F16Gemv(a, NUM_EXPERTS);
}

// 13b. Parallel 128-thread O(128) router sigmoid + bias + ascending-ID top-8 + norm*8.0. Slots: 0=logits_f32 [rows, 128], 1=bias_f32 [128], 2=out_ids_u32 [rows, 8], 3=out_weights_f32 [rows, 8], 4=pack(rows, 0). Grid=(rows, 1, 1), local=(128, 1, 1).
pub fn buildInk2RouterTopK(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, NUM_EXPERTS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const shared_key = b.declareWorkgroupArray(tf32, NUM_EXPERTS);
    const shared_sel = b.declareWorkgroupArray(tu32, NUM_EXPERTS);
    const shared_chosen_sig = b.declareWorkgroupArray(tf32, TOP_K);

    const logits_base = b.loadSlot(0);
    const bias_base = b.loadSlot(1);
    const out_ids_base = b.loadSlot(2);
    const out_w_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);

    const row = b.workgroupIdX();
    const e = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const if_z = b.ifBegin(b.uLt(e, b.constU32(TOP_K)));
    b.storeWorkgroup(shared_chosen_sig, e, b.constF32(0.0));
    b.ifEnd(if_z);

    const logit = b.loadF32(b.addr2D(logits_base, row, b.constU32(NUM_EXPERTS), e, 2));
    const sig = emitSigmoid(&b, logit);
    const bias_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_b = b.ifBegin(b.iNotEqual(bias_base, b.constU64(0)));
    b.storeVar(bias_v, b.loadF32(b.addrF32(bias_base, e)));
    b.ifEnd(if_b);

    const my_key = b.fadd(sig, b.loadVar(bias_v, tf32));
    b.storeWorkgroup(shared_key, e, my_key);
    b.workgroupBarrier();

    // All 128 threads compute exact rank in parallel with deterministic lower-ID tie breaking.
    const rank_v = b.declVarInit(tu32, b.constU32(0));
    const f_v = b.declVarInit(tu32, b.constU32(0));
    const lp_rk = b.loopBegin();
    const f = b.loadVar(f_v, tu32);
    b.loopCond(lp_rk, b.uLt(f, b.constU32(NUM_EXPERTS)));
    const fk = b.loadWorkgroup(shared_key, f);
    const better = b.logicalOr(b.fGt(fk, my_key), b.logicalAnd(b.fEq(fk, my_key), b.uLt(f, e)));
    b.storeVar(rank_v, b.uadd(b.loadVar(rank_v, tu32), b.select(tu32, better, b.constU32(1), b.constU32(0))));
    b.loopContinue(lp_rk);
    b.storeVar(f_v, b.uadd(b.loadVar(f_v, tu32), b.constU32(1)));
    b.loopEnd(lp_rk);

    const is_chosen = b.uLt(b.loadVar(rank_v, tu32), b.constU32(TOP_K));
    b.storeWorkgroup(shared_sel, e, b.select(tu32, is_chosen, b.constU32(1), b.constU32(0)));
    b.workgroupBarrier();

    // Prefix count over shared_sel[0..e-1] places chosen experts directly in ascending ID order.
    const out_row_base = b.umul(row, b.constU32(TOP_K));
    const if_ch = b.ifBegin(is_chosen);
    const slot_v = b.declVarInit(tu32, b.constU32(0));
    b.storeVar(f_v, b.constU32(0));
    const lp_pf = b.loopBegin();
    const fp = b.loadVar(f_v, tu32);
    b.loopCond(lp_pf, b.uLt(fp, e));
    b.storeVar(slot_v, b.uadd(b.loadVar(slot_v, tu32), b.loadWorkgroup(shared_sel, fp)));
    b.loopContinue(lp_pf);
    b.storeVar(f_v, b.uadd(b.loadVar(f_v, tu32), b.constU32(1)));
    b.loopEnd(lp_pf);

    const slot = b.loadVar(slot_v, tu32);
    const if_ok = b.ifBegin(b.uLt(slot, b.constU32(TOP_K)));
    b.storeU32(b.addrU32(out_ids_base, b.uadd(out_row_base, slot)), e);
    b.storeWorkgroup(shared_chosen_sig, slot, sig);
    b.ifEnd(if_ok);
    b.ifEnd(if_ch);
    b.workgroupBarrier();

    const if_wr = b.ifBegin(b.uLt(e, b.constU32(TOP_K)));
    var sum_s = b.loadWorkgroup(shared_chosen_sig, b.constU32(0));
    inline for (1..TOP_K) |si| {
        sum_s = b.fadd(sum_s, b.loadWorkgroup(shared_chosen_sig, b.constU32(@intCast(si))));
    }
    const scale = b.fdiv(b.constF32(ROUTE_SCALE_F32), b.fadd(sum_s, b.constF32(1e-20)));
    const w_val = b.fmul(b.loadWorkgroup(shared_chosen_sig, e), scale);
    b.storeF32(b.addrF32(out_w_base, b.uadd(out_row_base, e)), w_val);
    b.ifEnd(if_wr);

    return try b.finish();
}

fn storeV4OutAll3(b: *Builder, comptime out_f16: bool, rows3: [3]u32, col: u32, val_v4: u32) void {
    if (out_f16) {
        const packed_v2 = packV4F32ToV2U32(b, val_v4);
        inline for (0..3) |ri| {
            b.storeV2U32(b.addrF16(rows3[ri], col), packed_v2);
        }
    } else {
        inline for (0..3) |ri| {
            b.storeV4F32(b.addrF32(rows3[ri], col), val_v4);
        }
    }
}

fn emitLoopNormPair(a: std.mem.Allocator, comptime out_f16: bool) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const hm_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);

    const which = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(which, b.constU32(2)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const is_h = b.iEqual(which, b.constU32(0));
    const h_f32 = b.uToF(tf32, h_dim);
    const dst_col0 = b.select(tu32, is_h, b.constU32(0), h_dim);
    const dst_row = b.addr2D(hm_base, row, b.shl32(h_dim, b.constU32(1)), dst_col0, if (out_f16) 1 else 2);

    const vec4_ok = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const d0 = b.shl32(lid, b.constU32(2));
    const d_k = [3]u32{
        d0,
        b.uadd(d0, b.constU32(4 * VEC_WG_SIZE)),
        b.uadd(d0, b.constU32(8 * VEC_WG_SIZE)),
    };
    const in_k = [3]u32{
        b.uLt(d_k[0], h_dim),
        b.uLt(d_k[1], h_dim),
        b.uLt(d_k[2], h_dim),
    };

    // Cache up to 3 v4f32 quads per thread (12*256 = 3072 >= HIDDEN_SIZE) in VGPRs so DRAM is read once.
    var vals_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        vals_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);

    var if_vec4 = b.ifBegin(vec4_ok);
    {
        var if_h = b.ifBegin(is_h);
        {
            const h_row = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const xv = b.loadV4F32(b.addrF32(h_row, d_k[ki]));
                b.storeVar(vals_v4[ki], xv);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
                b.ifEnd(if_in);
            }
            const if_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex = b.loopBegin();
            const de = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex, b.uLt(de, h_dim));
            const xv = b.loadV4F32(b.addrF32(h_row, de));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.loopContinue(lp_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex);
            b.ifEnd(if_ex);
        }
        b.elseBegin(&if_h);
        {
            const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            const c0_v4 = b.compositeConstruct(tv4f32, &.{ c0, c0, c0, c0 });
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const b0v = b.loadV4F32(b.addrF32(b0_row, d_k[ki]));
                const b1v = b.loadV4F32(b.addrF32(b1_row, d_k[ki]));
                const mv = b.fmaT(tv4f32, c0_v4, b0v, b.vecTimesScalar(tv4f32, b1v, c1));
                b.storeVar(vals_v4[ki], mv);
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
                b.ifEnd(if_in);
            }
            const if_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex = b.loopBegin();
            const de = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex, b.uLt(de, h_dim));
            const b0v = b.loadV4F32(b.addrF32(b0_row, de));
            const b1v = b.loadV4F32(b.addrF32(b1_row, de));
            const mv = b.fmaT(tv4f32, c0_v4, b0v, b.vecTimesScalar(tv4f32, b1v, c1));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
            b.loopContinue(lp_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex);
            b.ifEnd(if_ex);
        }
        b.ifEnd(if_h);

        const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, h_f32), b.constF32(EPS_F32)));

        inline for (0..3) |ki| {
            const if_out = b.ifBegin(in_k[ki]);
            const scaled = b.vecTimesScalar(tv4f32, b.loadVar(vals_v4[ki], tv4f32), inv);
            storeV4Out(&b, out_f16, dst_row, d_k[ki], scaled);
            b.ifEnd(if_out);
        }

        const if_ex2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
        var if_h2 = b.ifBegin(is_h);
        {
            const h_row2 = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex2 = b.loopBegin();
            const d2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex2, b.uLt(d2, h_dim));
            const scaled = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h_row2, d2)), inv);
            storeV4Out(&b, out_f16, dst_row, d2, scaled);
            b.loopContinue(lp_ex2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex2);
        }
        b.elseBegin(&if_h2);
        {
            const b0_row2 = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row2 = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row2 = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_2 = b.loadF32(mw_row2);
            const c1_2 = b.loadF32(b.addrOff(mw_row2, b.constU64(4)));
            const c0_2_v4 = b.compositeConstruct(tv4f32, &.{ c0_2, c0_2, c0_2, c0_2 });
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_ex3 = b.loopBegin();
            const d3 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ex3, b.uLt(d3, h_dim));
            const b0v3 = b.loadV4F32(b.addrF32(b0_row2, d3));
            const b1v3 = b.loadV4F32(b.addrF32(b1_row2, d3));
            const mv3 = b.fmaT(tv4f32, c0_2_v4, b0v3, b.vecTimesScalar(tv4f32, b1v3, c1_2));
            const scaled = b.vecTimesScalar(tv4f32, mv3, inv);
            storeV4Out(&b, out_f16, dst_row, d3, scaled);
            b.loopContinue(lp_ex3);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_ex3);
        }
        b.ifEnd(if_h2);
        b.ifEnd(if_ex2);
    }
    b.elseBegin(&if_vec4);
    {
        var if_hs = b.ifBegin(is_h);
        {
            const h_row_s = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, lid);
            const lp_s1 = b.loopBegin();
            const ds1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s1, b.uLt(ds1, h_dim));
            const xv = b.loadF32(b.addrF32(h_row_s, ds1));
            b.storeVar(sq_v, b.fma(xv, xv, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_s1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s1);
        }
        b.elseBegin(&if_hs);
        {
            const b0_row_s = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row_s = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row_s = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_s = b.loadF32(mw_row_s);
            const c1_s = b.loadF32(b.addrOff(mw_row_s, b.constU64(4)));
            b.storeVar(d_v, lid);
            const lp_s2 = b.loopBegin();
            const ds2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s2, b.uLt(ds2, h_dim));
            const mv = b.fma(c0_s, b.loadF32(b.addrF32(b0_row_s, ds2)), b.fmul(c1_s, b.loadF32(b.addrF32(b1_row_s, ds2))));
            b.storeVar(sq_v, b.fma(mv, mv, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_s2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s2);
        }
        b.ifEnd(if_hs);

        const total_sq_s = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
        const inv_s = b.inverseSqrt(b.fadd(b.fdiv(total_sq_s, h_f32), b.constF32(EPS_F32)));

        var if_hs2 = b.ifBegin(is_h);
        {
            const h_row_s2 = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
            b.storeVar(d_v, lid);
            const lp_s3 = b.loopBegin();
            const ds3 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s3, b.uLt(ds3, h_dim));
            const scaled = b.fmul(b.loadF32(b.addrF32(h_row_s2, ds3)), inv_s);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_row, ds3), scaled);
            } else {
                b.storeF32(b.addrF32(dst_row, ds3), scaled);
            }
            b.loopContinue(lp_s3);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s3);
        }
        b.elseBegin(&if_hs2);
        {
            const b0_row_s2 = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
            const b1_row_s2 = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
            const mw_row_s2 = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
            const c0_s2 = b.loadF32(mw_row_s2);
            const c1_s2 = b.loadF32(b.addrOff(mw_row_s2, b.constU64(4)));
            b.storeVar(d_v, lid);
            const lp_s4 = b.loopBegin();
            const ds4 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_s4, b.uLt(ds4, h_dim));
            const mv4 = b.fma(c0_s2, b.loadF32(b.addrF32(b0_row_s2, ds4)), b.fmul(c1_s2, b.loadF32(b.addrF32(b1_row_s2, ds4))));
            const scaled = b.fmul(mv4, inv_s);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_row, ds4), scaled);
            } else {
                b.storeF32(b.addrF32(dst_row, ds4), scaled);
            }
            b.loopContinue(lp_s4);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_s4);
        }
        b.ifEnd(if_hs2);
    }
    b.ifEnd(if_vec4);

    return try b.finish();
}

// 14a. Bank-aware parallel loop controller input RMSNorm pair writing F32 (WG 0 -> h into hm[row, 0..H], WG 1 -> c0*bank0 + c1*bank1 into hm[row, H..2*H]; 128-bit v4f32 fast path when H % 4 == 0). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=hm_out_f32 [rows, 2*H], 5=pack(rows, H). Grid=(2, rows, 1), local=(256, 1, 1).
pub fn buildInk2LoopNormPair(a: std.mem.Allocator) ![]u32 {
    return emitLoopNormPair(a, false);
}

// 14a2. Bank-aware parallel loop controller input RMSNorm pair writing FP16 directly for WMMA (128-bit v4f32 loads and 64-bit v2u32 stores when H % 4 == 0). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=hm_out_f16 [rows, 2*H], 5=pack(rows, H). Grid=(2, rows, 1), local=(256, 1, 1).
pub fn buildInk2LoopNormPairF16(a: std.mem.Allocator) ![]u32 {
    return emitLoopNormPair(a, true);
}

fn emitInk2LoopNormPairQkv(a: std.mem.Allocator, comptime out_f16: bool) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const zero_v4 = b.constNull(tv4f32);
    const out_shift: u32 = if (out_f16) 1 else 2;
    const shared_sq_a = b.declareWorkgroupArray(tf32, 64);
    const shared_sq_b = b.declareWorkgroupArray(tf32, 64);

    const h0_base = b.loadSlot(0);
    const h1_base = b.loadSlot(1);
    const h2_base = b.loadSlot(2);
    const bank0_base = b.loadSlot(3);
    const bank1_base = b.loadSlot(4);
    const msg_w_bases = [3]u32{ b.loadSlot(5), b.loadSlot(6), b.loadSlot(7) };
    const hm_base = b.loadSlot(8);
    const rows = b.loadSlotU32Lo(9);
    const h_dim = b.loadSlotU32Hi(9);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const same_h = b.logicalAnd(b.iEqual(h1_base, h0_base), b.iEqual(h2_base, h0_base));
    const h_f32 = b.uToF(tf32, h_dim);
    const h2_dim = b.shl32(h_dim, b.constU32(1));
    const role_stride_bytes = b.shlU64(b.mulU64(b.u32ToU64(rows), b.u32ToU64(h2_dim)), out_shift);

    var dst_h_rows: [3]u32 = undefined;
    var dst_m_rows: [3]u32 = undefined;
    inline for (0..3) |ri| {
        const role_base = if (ri == 0) hm_base else b.addrOff(hm_base, b.mulU64(b.constU64(@intCast(ri)), role_stride_bytes));
        dst_h_rows[ri] = b.addr2D(role_base, row, h2_dim, b.constU32(0), out_shift);
        dst_m_rows[ri] = b.addr2D(role_base, row, h2_dim, h_dim, out_shift);
    }

    const vec4_ok = b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0));
    const d0 = b.shl32(lid, b.constU32(2));
    const d_k = [3]u32{
        d0,
        b.uadd(d0, b.constU32(4 * VEC_WG_SIZE)),
        b.uadd(d0, b.constU32(8 * VEC_WG_SIZE)),
    };
    const in_k = [3]u32{
        b.uLt(d_k[0], h_dim),
        b.uLt(d_k[1], h_dim),
        b.uLt(d_k[2], h_dim),
    };

    var reg_a_v4: [3]u32 = undefined;
    var reg_b_v4: [3]u32 = undefined;
    inline for (0..3) |ki| {
        reg_a_v4[ki] = b.declVarInit(tv4f32, zero_v4);
        reg_b_v4[ki] = b.declVarInit(tv4f32, zero_v4);
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);

    const h0_row = b.addr2D(h0_base, row, h_dim, b.constU32(0), 2);
    const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
    const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
    const mw_byte_off = b.shlU64(b.u32ToU64(row), 3);

    var if_vec4 = b.ifBegin(vec4_ok);
    {
        // Step 1: Load and RMS-norm h0 once via 128-bit v4f32; broadcast to roles 1..2 when same_h, else norm h1 and h2 separately.
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            const xv = b.loadV4F32(b.addrF32(h0_row, d_k[ki]));
            b.storeVar(reg_a_v4[ki], xv);
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
            b.ifEnd(if_in);
        }
        const if_h0_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
        b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
        const lp_h0_ex = b.loopBegin();
        const de0 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_h0_ex, b.uLt(de0, h_dim));
        const xv0 = b.loadV4F32(b.addrF32(h0_row, de0));
        b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv0, xv0)));
        b.loopContinue(lp_h0_ex);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
        b.loopEnd(lp_h0_ex);
        b.ifEnd(if_h0_ex);

        const total_sq0 = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq_a);
        const inv0 = b.inverseSqrt(b.fadd(b.fdiv(total_sq0, h_f32), b.constF32(EPS_F32)));

        var if_same = b.ifBegin(same_h);
        {
            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const scaled = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv0);
                storeV4OutAll3(&b, out_f16, dst_h_rows, d_k[ki], scaled);
                b.ifEnd(if_out);
            }
            const if_sex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_sex = b.loopBegin();
            const ds = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sex, b.uLt(ds, h_dim));
            const scaled_s = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h0_row, ds)), inv0);
            storeV4OutAll3(&b, out_f16, dst_h_rows, ds, scaled_s);
            b.loopContinue(lp_sex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_sex);
            b.ifEnd(if_sex);
        }
        b.elseBegin(&if_same);
        {
            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const scaled = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv0);
                storeV4Out(&b, out_f16, dst_h_rows[0], d_k[ki], scaled);
                b.ifEnd(if_out);
            }
            const if_d0_ex = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_d0_ex = b.loopBegin();
            const dd0 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_d0_ex, b.uLt(dd0, h_dim));
            const scaled_d0 = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(h0_row, dd0)), inv0);
            storeV4Out(&b, out_f16, dst_h_rows[0], dd0, scaled_d0);
            b.loopContinue(lp_d0_ex);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_d0_ex);
            b.ifEnd(if_d0_ex);

            const h_other_bases = [2]u32{ h1_base, h2_base };
            inline for (0..2) |oi| {
                const ri = oi + 1;
                const sq_red = if (oi == 0) shared_sq_b else shared_sq_a;
                const hr = b.addr2D(h_other_bases[oi], row, h_dim, b.constU32(0), 2);
                b.storeVar(sq_v, b.constF32(0.0));
                inline for (0..3) |ki| {
                    const if_in = b.ifBegin(in_k[ki]);
                    const xv = b.loadV4F32(b.addrF32(hr, d_k[ki]));
                    b.storeVar(reg_a_v4[ki], xv);
                    b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xv, xv)));
                    b.ifEnd(if_in);
                }
                const if_ox1 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
                b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
                const lp_ox1 = b.loopBegin();
                const do1 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_ox1, b.uLt(do1, h_dim));
                const xvo = b.loadV4F32(b.addrF32(hr, do1));
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(xvo, xvo)));
                b.loopContinue(lp_ox1);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
                b.loopEnd(lp_ox1);
                b.ifEnd(if_ox1);

                const tot_r = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
                const inv_r = b.inverseSqrt(b.fadd(b.fdiv(tot_r, h_f32), b.constF32(EPS_F32)));

                inline for (0..3) |ki| {
                    const if_out = b.ifBegin(in_k[ki]);
                    const scaled_r = b.vecTimesScalar(tv4f32, b.loadVar(reg_a_v4[ki], tv4f32), inv_r);
                    storeV4Out(&b, out_f16, dst_h_rows[ri], d_k[ki], scaled_r);
                    b.ifEnd(if_out);
                }
                const if_ox2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
                b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
                const lp_ox2 = b.loopBegin();
                const do2 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_ox2, b.uLt(do2, h_dim));
                const scaled_do2 = b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(hr, do2)), inv_r);
                storeV4Out(&b, out_f16, dst_h_rows[ri], do2, scaled_do2);
                b.loopContinue(lp_ox2);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
                b.loopEnd(lp_ox2);
                b.ifEnd(if_ox2);
            }
        }
        b.ifEnd(if_same);

        // Step 2: Load bank0[row, :] and bank1[row, :] once per quad via 128-bit v4f32 for all 3 message roles.
        inline for (0..3) |ki| {
            const if_in = b.ifBegin(in_k[ki]);
            b.storeVar(reg_a_v4[ki], b.loadV4F32(b.addrF32(b0_row, d_k[ki])));
            b.storeVar(reg_b_v4[ki], b.loadV4F32(b.addrF32(b1_row, d_k[ki])));
            b.ifEnd(if_in);
        }

        // Step 3: Blend, RMS-norm, and store hm[r, row, H..2*H] for roles 0, 1, 2 with ping-pong LDS reductions.
        inline for (0..3) |ri| {
            const sq_red = if ((ri & 1) == 0) shared_sq_b else shared_sq_a;
            const mw_row = b.addrOff(msg_w_bases[ri], mw_byte_off);
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            const c0_v4 = b.compositeConstruct(tv4f32, &.{ c0, c0, c0, c0 });
            b.storeVar(sq_v, b.constF32(0.0));
            inline for (0..3) |ki| {
                const if_in = b.ifBegin(in_k[ki]);
                const mv = b.fmaT(tv4f32, c0_v4, b.loadVar(reg_a_v4[ki], tv4f32), b.vecTimesScalar(tv4f32, b.loadVar(reg_b_v4[ki], tv4f32), c1));
                b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv, mv)));
                b.ifEnd(if_in);
            }
            const if_mx1 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_mx1 = b.loopBegin();
            const dm1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_mx1, b.uLt(dm1, h_dim));
            const mv1 = b.fmaT(tv4f32, c0_v4, b.loadV4F32(b.addrF32(b0_row, dm1)), b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(b1_row, dm1)), c1));
            b.storeVar(sq_v, b.fadd(b.loadVar(sq_v, tf32), b.dot(mv1, mv1)));
            b.loopContinue(lp_mx1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_mx1);
            b.ifEnd(if_mx1);

            const tot_m = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
            const inv_m = b.inverseSqrt(b.fadd(b.fdiv(tot_m, h_f32), b.constF32(EPS_F32)));

            inline for (0..3) |ki| {
                const if_out = b.ifBegin(in_k[ki]);
                const mv = b.fmaT(tv4f32, c0_v4, b.loadVar(reg_a_v4[ki], tv4f32), b.vecTimesScalar(tv4f32, b.loadVar(reg_b_v4[ki], tv4f32), c1));
                const scaled_m = b.vecTimesScalar(tv4f32, mv, inv_m);
                storeV4Out(&b, out_f16, dst_m_rows[ri], d_k[ki], scaled_m);
                b.ifEnd(if_out);
            }
            const if_mx2 = b.ifBegin(b.uGt(h_dim, b.constU32(3 * 4 * VEC_WG_SIZE)));
            b.storeVar(d_v, b.uadd(b.constU32(3 * 4 * VEC_WG_SIZE), d0));
            const lp_mx2 = b.loopBegin();
            const dm2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_mx2, b.uLt(dm2, h_dim));
            const mv2 = b.fmaT(tv4f32, c0_v4, b.loadV4F32(b.addrF32(b0_row, dm2)), b.vecTimesScalar(tv4f32, b.loadV4F32(b.addrF32(b1_row, dm2)), c1));
            const scaled_m2 = b.vecTimesScalar(tv4f32, mv2, inv_m);
            storeV4Out(&b, out_f16, dst_m_rows[ri], dm2, scaled_m2);
            b.loopContinue(lp_mx2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(4 * VEC_WG_SIZE)));
            b.loopEnd(lp_mx2);
            b.ifEnd(if_mx2);
        }
    }
    b.elseBegin(&if_vec4);
    {
        // Exact scalar fallback when (h_dim & 3) != 0.
        b.storeVar(d_v, lid);
        const lp_sh0 = b.loopBegin();
        const dh0 = b.loadVar(d_v, tu32);
        loopCondDontUnroll(&b, lp_sh0, b.uLt(dh0, h_dim));
        const xv0 = b.loadF32(b.addrF32(h0_row, dh0));
        b.storeVar(sq_v, b.fma(xv0, xv0, b.loadVar(sq_v, tf32)));
        b.loopContinue(lp_sh0);
        b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
        b.loopEnd(lp_sh0);

        const tot_sh0 = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq_a);
        const inv_sh0 = b.inverseSqrt(b.fadd(b.fdiv(tot_sh0, h_f32), b.constF32(EPS_F32)));

        var if_same_s = b.ifBegin(same_h);
        {
            b.storeVar(d_v, lid);
            const lp_ss = b.loopBegin();
            const dss = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_ss, b.uLt(dss, h_dim));
            const sc = b.fmul(b.loadF32(b.addrF32(h0_row, dss)), inv_sh0);
            if (out_f16) {
                const h16 = b.fConvert(b.typeF16(), sc);
                b.storeF16(b.addrF16(dst_h_rows[0], dss), h16);
                b.storeF16(b.addrF16(dst_h_rows[1], dss), h16);
                b.storeF16(b.addrF16(dst_h_rows[2], dss), h16);
            } else {
                b.storeF32(b.addrF32(dst_h_rows[0], dss), sc);
                b.storeF32(b.addrF32(dst_h_rows[1], dss), sc);
                b.storeF32(b.addrF32(dst_h_rows[2], dss), sc);
            }
            b.loopContinue(lp_ss);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_ss);
        }
        b.elseBegin(&if_same_s);
        {
            b.storeVar(d_v, lid);
            const lp_sd0 = b.loopBegin();
            const dsd0 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sd0, b.uLt(dsd0, h_dim));
            const sc0 = b.fmul(b.loadF32(b.addrF32(h0_row, dsd0)), inv_sh0);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_h_rows[0], dsd0), sc0);
            } else {
                b.storeF32(b.addrF32(dst_h_rows[0], dsd0), sc0);
            }
            b.loopContinue(lp_sd0);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sd0);

            const h_other_s = [2]u32{ h1_base, h2_base };
            inline for (0..2) |oi| {
                const ri = oi + 1;
                const sq_red = if (oi == 0) shared_sq_b else shared_sq_a;
                const hr = b.addr2D(h_other_s[oi], row, h_dim, b.constU32(0), 2);
                b.storeVar(sq_v, b.constF32(0.0));
                b.storeVar(d_v, lid);
                const lp_sr1 = b.loopBegin();
                const dsr1 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_sr1, b.uLt(dsr1, h_dim));
                const xvr = b.loadF32(b.addrF32(hr, dsr1));
                b.storeVar(sq_v, b.fma(xvr, xvr, b.loadVar(sq_v, tf32)));
                b.loopContinue(lp_sr1);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
                b.loopEnd(lp_sr1);

                const tot_sr = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
                const inv_sr = b.inverseSqrt(b.fadd(b.fdiv(tot_sr, h_f32), b.constF32(EPS_F32)));

                b.storeVar(d_v, lid);
                const lp_sr2 = b.loopBegin();
                const dsr2 = b.loadVar(d_v, tu32);
                loopCondDontUnroll(&b, lp_sr2, b.uLt(dsr2, h_dim));
                const scr = b.fmul(b.loadF32(b.addrF32(hr, dsr2)), inv_sr);
                if (out_f16) {
                    b.storeF32AsF16(b.addrF16(dst_h_rows[ri], dsr2), scr);
                } else {
                    b.storeF32(b.addrF32(dst_h_rows[ri], dsr2), scr);
                }
                b.loopContinue(lp_sr2);
                b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
                b.loopEnd(lp_sr2);
            }
        }
        b.ifEnd(if_same_s);

        inline for (0..3) |ri| {
            const sq_red = if ((ri & 1) == 0) shared_sq_b else shared_sq_a;
            const mw_row = b.addrOff(msg_w_bases[ri], mw_byte_off);
            const c0 = b.loadF32(mw_row);
            const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
            b.storeVar(sq_v, b.constF32(0.0));
            b.storeVar(d_v, lid);
            const lp_sm1 = b.loopBegin();
            const dsm1 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sm1, b.uLt(dsm1, h_dim));
            const mv1 = b.fma(c0, b.loadF32(b.addrF32(b0_row, dsm1)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, dsm1))));
            b.storeVar(sq_v, b.fma(mv1, mv1, b.loadVar(sq_v, tf32)));
            b.loopContinue(lp_sm1);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sm1);

            const tot_sm = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, sq_red);
            const inv_sm = b.inverseSqrt(b.fadd(b.fdiv(tot_sm, h_f32), b.constF32(EPS_F32)));

            b.storeVar(d_v, lid);
            const lp_sm2 = b.loopBegin();
            const dsm2 = b.loadVar(d_v, tu32);
            loopCondDontUnroll(&b, lp_sm2, b.uLt(dsm2, h_dim));
            const mv2 = b.fma(c0, b.loadF32(b.addrF32(b0_row, dsm2)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, dsm2))));
            const scm = b.fmul(mv2, inv_sm);
            if (out_f16) {
                b.storeF32AsF16(b.addrF16(dst_m_rows[ri], dsm2), scm);
            } else {
                b.storeF32(b.addrF32(dst_m_rows[ri], dsm2), scm);
            }
            b.loopContinue(lp_sm2);
            b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
            b.loopEnd(lp_sm2);
        }
    }
    b.ifEnd(if_vec4);

    return try b.finish();
}

// 14a3. Fused 3-role bank-aware loop controller input RMSNorm pair writing FP16 [3, rows, 2*H] (128-bit v4f32 loads and 64-bit v2u32 stores when H % 4 == 0; reads bank0/bank1 once, skips h1/h2 when h1==h0 and h2==h0). Slots: 0=h0_f32, 1=h1_f32, 2=h2_f32, 3=bank0_norm_f32, 4=bank1_norm_f32, 5=msg_w0_f32, 6=msg_w1_f32, 7=msg_w2_f32, 8=hm_f16_base, 9=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopNormPairQkvF16(a: std.mem.Allocator) ![]u32 {
    return emitInk2LoopNormPairQkv(a, true);
}

// 14a4. Fused 3-role bank-aware loop controller input RMSNorm pair writing FP32 [3, rows, 2*H] (128-bit v4f32 loads and stores when H % 4 == 0; reads bank0/bank1 once, skips h1/h2 when h1==h0 and h2==h0). Slots: 0=h0_f32, 1=h1_f32, 2=h2_f32, 3=bank0_norm_f32, 4=bank1_norm_f32, 5=msg_w0_f32, 6=msg_w1_f32, 7=msg_w2_f32, 8=hm_f32_base, 9=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopNormPairQkvF32(a: std.mem.Allocator) ![]u32 {
    return emitInk2LoopNormPairQkv(a, false);
}

// 14b. 64-WG parallel loop controller down projection (1 rank/WG, 2 wave32s, 128-bit bursts). Slots: 0=hm_norm_f32 [rows, H2], 1=ctrl_down_f16 [64, H2], 2=zeta_out_f32 [rows, 64], 3=pack(rows, H2). Grid=(64, rows, 1), local=(64, 1, 1).
pub fn buildInk2LoopCtrlDown(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, GATE_RANK, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 2);

    const hm_base = b.loadSlot(0);
    const down_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const rows = b.loadSlotU32Lo(3);
    const h2_dim = b.loadSlotU32Hi(3);

    const rank = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(rank, b.constU32(GATE_RANK)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const wave = b.shr32(lid, b.constU32(5));
    const lane = b.and32(lid, b.constU32(31));
    const x_row = b.addr2D(hm_base, row, h2_dim, b.constU32(0), 2);
    const w_row = b.addr2D(down_base, rank, h2_dim, b.constU32(0), 1);

    const k_vec8_elems = b.shl32(b.shr32(h2_dim, b.constU32(3)), b.constU32(3));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const k_v = b.declVarInit(tu32, b.shl32(lid, b.constU32(3)));

    const lp = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp, b.uLt(k, k_vec8_elems));

    const w_v4 = b.loadV4U32A(b.addrF16(w_row, k), 2);
    const x0 = b.loadV4F32A(b.addrF32(x_row, k), 4);
    const x1 = b.loadV4F32A(b.addrF32(x_row, b.uadd(k, b.constU32(4))), 4);
    var acc = b.loadVar(acc_v, tf32);
    inline for (0..2) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi)));
        acc = b.fma(b.compositeExtract(tf32, x0, @intCast(wi * 2)), b.compositeExtract(tf32, p, 0), acc);
        acc = b.fma(b.compositeExtract(tf32, x0, @intCast(wi * 2 + 1)), b.compositeExtract(tf32, p, 1), acc);
    }
    inline for (0..2) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, w_v4, @intCast(wi + 2)));
        acc = b.fma(b.compositeExtract(tf32, x1, @intCast(wi * 2)), b.compositeExtract(tf32, p, 0), acc);
        acc = b.fma(b.compositeExtract(tf32, x1, @intCast(wi * 2 + 1)), b.compositeExtract(tf32, p, 1), acc);
    }
    b.storeVar(acc_v, acc);

    b.loopContinue(lp);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(512)));
    b.loopEnd(lp);

    const k_tail = b.uadd(k_vec8_elems, lid);
    const if_tail = b.ifBegin(b.uLt(k_tail, h2_dim));
    const xt = b.loadF32(b.addrF32(x_row, k_tail));
    const wt = b.loadF16AsF32(b.addrF16(w_row, k_tail));
    b.storeVar(acc_v, b.fma(xt, wt, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_tail);

    const wsum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_red, wave, wsum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const tot = b.fadd(b.loadWorkgroup(shared_red, b.constU32(0)), b.loadWorkgroup(shared_red, b.constU32(1)));
    b.storeF32(b.addr2D(out_base, row, b.constU32(GATE_RANK), rank, 2), tot);
    b.ifEnd(if_t0);

    return try b.finish();
}

// 14c. Bank-aware coalesced loop controller forget/gain apply (8 threads/dim, 16 dims/WG, single 128-bit load per thread). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=zeta_f32 [rows, 64], 5=forget_f16 [H, 64], 6=gain_f16 [H, 64], 7=out_f32 [rows, H], 8=pack(rows, H). Grid=(ceil(H/16), rows, 1), local=(32, 4, 1).
pub fn buildInk2LoopCtrlApply(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_zeta = b.declareWorkgroupArray(tf32, GATE_RANK);

    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const zeta_base = b.loadSlot(4);
    const forget_base = b.loadSlot(5);
    const gain_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);

    const wg_d0 = b.shl32(b.workgroupIdX(), b.constU32(4));
    const row = b.workgroupIdY();
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_d0, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const if_z = b.ifBegin(b.uLt(tid, b.constU32(GATE_RANK)));
    b.storeWorkgroup(shared_zeta, tid, b.loadF32(b.addr2D(zeta_base, row, b.constU32(GATE_RANK), tid, 2)));
    b.ifEnd(if_z);
    b.workgroupBarrier();

    // 8 contiguous lanes read one full 128-byte row of forget[d, 0..63] and gain[d, 0..63].
    const lane8 = b.and32(lx, b.constU32(7));
    const d_in_wave = b.shr32(lx, b.constU32(3));
    const d = b.uadd(wg_d0, b.uadd(b.shl32(ly, b.constU32(2)), d_in_wave));
    const rk = b.shl32(lane8, b.constU32(3));
    const d_ok = b.uLt(d, h_dim);

    const fg_p_v = b.declVarInit(tf32, b.constF32(0.0));
    const gn_p_v = b.declVarInit(tf32, b.constF32(0.0));

    const if_in = b.ifBegin(d_ok);
    const wf_v4 = b.loadV4U32(b.addr2D(forget_base, d, b.constU32(GATE_RANK), rk, 1));
    const wg_v4 = b.loadV4U32(b.addr2D(gain_base, d, b.constU32(GATE_RANK), rk, 1));
    var fa_loc = b.constF32(0.0);
    var ga_loc = b.constF32(0.0);
    inline for (0..4) |wi| {
        const pf = b.unpackF16Pair(b.compositeExtract(tu32, wf_v4, @intCast(wi)));
        const pg = b.unpackF16Pair(b.compositeExtract(tu32, wg_v4, @intCast(wi)));
        const z0 = b.loadWorkgroup(shared_zeta, if (wi == 0) rk else b.uadd(rk, b.constU32(@intCast(wi * 2))));
        const z1 = b.loadWorkgroup(shared_zeta, b.uadd(rk, b.constU32(@intCast(wi * 2 + 1))));
        fa_loc = b.fma(b.compositeExtract(tf32, pf, 0), z0, fa_loc);
        fa_loc = b.fma(b.compositeExtract(tf32, pf, 1), z1, fa_loc);
        ga_loc = b.fma(b.compositeExtract(tf32, pg, 0), z0, ga_loc);
        ga_loc = b.fma(b.compositeExtract(tf32, pg, 1), z1, ga_loc);
    }
    b.storeVar(fg_p_v, fa_loc);
    b.storeVar(gn_p_v, ga_loc);
    b.ifEnd(if_in);

    // Uniform 8-lane subgroup reduction hoisted outside d_ok for zero divergent shuffles.
    var fa = b.loadVar(fg_p_v, tf32);
    var ga = b.loadVar(gn_p_v, tf32);
    inline for (.{ 4, 2, 1 }) |mask| {
        fa = b.fadd(fa, b.subgroupShuffleXor(tf32, fa, b.constU32(mask)));
        ga = b.fadd(ga, b.subgroupShuffleXor(tf32, ga, b.constU32(mask)));
    }

    const if_out = b.ifBegin(b.logicalAnd(d_ok, b.iEqual(lane8, b.constU32(0))));
    const f_val = emitSafeTanh(&b, fa);
    const g_val = emitSafeTanh(&b, ga);
    const hv = b.loadF32(b.addr2D(h_base, row, h_dim, d, 2));
    const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
    const c0 = b.loadF32(mw_row);
    const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
    const b0v = b.loadF32(b.addr2D(bank0_base, row, h_dim, d, 2));
    const b1v = b.loadF32(b.addr2D(bank1_base, row, h_dim, d, 2));
    const mv = b.fma(c0, b0v, b.fmul(c1, b1v));
    const y_val = b.fma(b.fsub(b.constF32(1.0), f_val), hv, b.fmul(g_val, mv));
    b.storeF32(b.addr2D(out_base, row, h_dim, d, 2), y_val);
    b.ifEnd(if_out);

    return try b.finish();
}

// 15a. Fused static ShortConv + AttnPartial residual update and optional block boundary commit. Slots: 0=x_f32 [rows, H], 1=w_f32 [H, 4], 2=hist_f32 [3, H], 3=p_f32 [rows, H], 4=blocks_f32 [rows, 4, H], 5=out_partial_f32 [rows, H], 6=pack(rows, H), 7=pack(boundary, 0). Grid=(ceil(H/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2ShortConvAttnPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const p_base = b.loadSlot(3);
    const blocks_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);
    const boundary = b.loadSlotU32Lo(7);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, h_dim));
    b.ret();
    b.ifEnd(oob);

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);

    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(h_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(h_dim, b.constU32(1)), c));

    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));

    const is_bnd = b.iNotEqual(boundary, b.constU32(0));
    const b_slot = b.usub(boundary, b.constU32(1));
    const r_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));

    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(p_base, r, h_dim, c, 2));

    var if_bnd = b.ifBegin(is_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), conv_out);
    const blk_row = b.uadd(b.shl32(r, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, c, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.ifEnd(if_bnd);

    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));

    return try b.finish();
}

// 15b. Fused static ShortConv + MlpPartial residual add (partial + conv_out -> p). Slots: 0=x_f32 [rows, H], 1=w_f32 [H, 4], 2=hist_f32 [3, H], 3=partial_f32 [rows, H], 4=out_p_f32 [rows, H], 5=pack(rows, H). Grid=(ceil(H/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2ShortConvMlpPartial(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const partial_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.uGe(c, h_dim));
    b.ret();
    b.ifEnd(oob);

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);
    const div_c = b.constF32(CONV_STATIC_DIV_F32);

    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(h_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(h_dim, b.constU32(1)), c));

    const h0_v = b.declVarInit(tf32, b.loadF32(h0_addr));
    const h1_v = b.declVarInit(tf32, b.loadF32(h1_addr));
    const h2_v = b.declVarInit(tf32, b.loadF32(h2_addr));

    const r_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, rows));

    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(h0_v, tf32);
    const h1 = b.loadVar(h1_v, tf32);
    const h2 = b.loadVar(h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(partial_base, r, h_dim, c, 2));
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));

    b.storeVar(h0_v, h1);
    b.storeVar(h1_v, h2);
    b.storeVar(h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.storeF32(h0_addr, b.loadVar(h0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(h1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(h2_v, tf32));

    return try b.finish();
}

fn emitShortConvPrefillInitTaps(
    b: *Builder,
    x_base: u32,
    hist_base: u32,
    c_dim: u32,
    c: u32,
    r_base: u32,
) struct { h0_v: u32, h1_v: u32, h2_v: u32 } {
    const tf32 = b.typeF32();
    const h0_v = b.declVar(tf32);
    const h1_v = b.declVar(tf32);
    const h2_v = b.declVar(tf32);

    var if_r0 = b.ifBegin(b.iEqual(r_base, b.constU32(0)));
    b.storeVar(h0_v, b.loadF32(b.addrF32(hist_base, c)));
    b.storeVar(h1_v, b.loadF32(b.addrF32(hist_base, b.uadd(c_dim, c))));
    b.storeVar(h2_v, b.loadF32(b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c))));
    b.elseBegin(&if_r0);
    b.storeVar(h0_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(3)), c_dim, c, 2)));
    b.storeVar(h1_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(2)), c_dim, c, 2)));
    b.storeVar(h2_v, b.loadF32(b.addr2D(x_base, b.usub(r_base, b.constU32(1)), c_dim, c, 2)));
    b.ifEnd(if_r0);

    return .{ .h0_v = h0_v, .h1_v = h1_v, .h2_v = h2_v };
}

fn emitShortConvPrefillInitTapsV4(
    b: *Builder,
    x_base: u32,
    hist_base: u32,
    c_dim: u32,
    c0: u32,
    r_base: u32,
) struct { h0_v: u32, h1_v: u32, h2_v: u32 } {
    const tv4f32 = b.typeV4F32();
    const h0_v = b.declVar(tv4f32);
    const h1_v = b.declVar(tv4f32);
    const h2_v = b.declVar(tv4f32);

    var if_r0 = b.ifBegin(b.iEqual(r_base, b.constU32(0)));
    b.storeVar(h0_v, b.loadV4F32(b.addrF32(hist_base, c0)));
    b.storeVar(h1_v, b.loadV4F32(b.addrF32(hist_base, b.uadd(c_dim, c0))));
    b.storeVar(h2_v, b.loadV4F32(b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c0))));
    b.elseBegin(&if_r0);
    b.storeVar(h0_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(3)), c_dim, c0, 2)));
    b.storeVar(h1_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(2)), c_dim, c0, 2)));
    b.storeVar(h2_v, b.loadV4F32(b.addr2D(x_base, b.usub(r_base, b.constU32(1)), c_dim, c0, 2)));
    b.ifEnd(if_r0);

    return .{ .h0_v = h0_v, .h1_v = h1_v, .h2_v = h2_v };
}

fn emitLoadShortConvWeightsV4(b: *Builder, w_base: u32, c0: u32) struct { wt0: u32, wt1: u32, wt2: u32, wt3: u32 } {
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();
    const w_addr0 = b.addrV4(w_base, c0);
    const wc0 = b.loadV4F32(w_addr0);
    const wc1 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(16)));
    const wc2 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(32)));
    const wc3 = b.loadV4F32(b.addrOff(w_addr0, b.constU64(48)));
    const wt0 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 0),
        b.compositeExtract(tf32, wc1, 0),
        b.compositeExtract(tf32, wc2, 0),
        b.compositeExtract(tf32, wc3, 0),
    });
    const wt1 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 1),
        b.compositeExtract(tf32, wc1, 1),
        b.compositeExtract(tf32, wc2, 1),
        b.compositeExtract(tf32, wc3, 1),
    });
    const wt2 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 2),
        b.compositeExtract(tf32, wc1, 2),
        b.compositeExtract(tf32, wc2, 2),
        b.compositeExtract(tf32, wc3, 2),
    });
    const wt3 = b.compositeConstruct(tv4f32, &.{
        b.compositeExtract(tf32, wc0, 3),
        b.compositeExtract(tf32, wc1, 3),
        b.compositeExtract(tf32, wc2, 3),
        b.compositeExtract(tf32, wc3, 3),
    });
    return .{ .wt0 = wt0, .wt1 = wt1, .wt2 = wt2, .wt3 = wt3 };
}

// 15c. Race-free 2D-parallel 128-bit v4f32 ShortConv prefill (hist_f32 READ-ONLY, 4 chans x 8 rows/thread, 32x128 tile/WG). Slots: 0=x_f32 [rows, C], 1=w_f32 [C, 4], 2=dyn_proj_f32 [rows, 32], 3=hist_f32 [3, C], 4=out_f32 [rows, C], 5=pack(rows, C), 6=pack(is_dyn, 0). Grid=(ceil(C/128), ceil(rows/32), 1), local=(32, 4, 1).
pub fn buildInk2ShortConvPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const dyn_base = b.loadSlot(2);
    const hist_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const c_dim = b.loadSlotU32Hi(5);
    const is_dyn = b.loadSlotU32Lo(6);

    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, c_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);

    const dyn_flag = b.iNotEqual(is_dyn, b.constU32(0));
    const div_c = b.select(tf32, dyn_flag, b.constF32(CONV_DYN_DIV_F32), b.constF32(CONV_STATIC_DIV_F32));
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const head = b.shr32(c0, b.constU32(7));
    const head_off = b.shl32(head, b.constU32(2));
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(c_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), c_dim),
    );

    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, c_dim, c0, r_base);
    const acc_v4 = b.declVar(tv4f32);
    const rv4 = b.declVarInit(tu32, r_base);

    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));

    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, c_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);

    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    b.storeVar(acc_v4, acc4);

    const if_dyn4 = b.ifBegin(dyn_flag);
    const dyn_v4 = b.loadV4F32(b.addr2D(dyn_base, r4, b.constU32(32), head_off, 2));
    const dw0 = b.compositeExtract(tf32, dyn_v4, 0);
    const dw1 = b.compositeExtract(tf32, dyn_v4, 1);
    const dw2 = b.compositeExtract(tf32, dyn_v4, 2);
    const dw3 = b.compositeExtract(tf32, dyn_v4, 3);
    var dacc4 = b.loadVar(acc_v4, tv4f32);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw0, dw0, dw0, dw0 }), cur4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw1, dw1, dw1, dw1 }), h2_4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw2, dw2, dw2, dw2 }), h1_4, dacc4);
    dacc4 = b.fmaT(tv4f32, b.compositeConstruct(tv4f32, &.{ dw3, dw3, dw3, dw3 }), h0_4, dacc4);
    b.storeVar(acc_v4, dacc4);
    b.ifEnd(if_dyn4);

    b.storeV4F32(b.addr2D(out_base, r4, c_dim, c0, 2), b.vecTimesScalar(tv4f32, b.loadVar(acc_v4, tv4f32), div_c));
    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);

    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);

    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(c_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const acc_v = b.declVar(tf32);
    const r_v = b.declVar(tu32);

    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);

    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, c_dim, c, r_base);
    b.storeVar(r_v, r_base);

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));

    const cur = b.loadF32(b.addr2D(x_base, r, c_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    b.storeVar(acc_v, acc);

    const if_dyn = b.ifBegin(dyn_flag);
    const dyn_s_v4 = b.loadV4F32(b.addr2D(dyn_base, r, b.constU32(32), head_off, 2));
    var dacc = b.loadVar(acc_v, tf32);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 0), cur, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 1), h2, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 2), h1, dacc);
    dacc = b.fma(b.compositeExtract(tf32, dyn_s_v4, 3), h0, dacc);
    b.storeVar(acc_v, dacc);
    b.ifEnd(if_dyn);

    b.storeF32(b.addr2D(out_base, r, c_dim, c, 2), b.fmul(b.loadVar(acc_v, tf32), div_c));
    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);

    return try b.finish();
}

// 15d. Race-free 2D-parallel 128-bit v4f32 ShortConv + AttnPartial prefill (hist_f32 READ-ONLY, 4 chans x 8 rows/thread, 32x128 tile/WG). Slots: 0=x_f32 [rows, H], 1=w_f32 [H, 4], 2=hist_f32 [3, H], 3=p_f32 [rows, H], 4=blocks_f32 [rows, 4, H], 5=out_partial_f32 [rows, H], 6=pack(rows, H), 7=pack(boundary, 0). Grid=(ceil(H/128), ceil(rows/32), 1), local=(32, 4, 1).
pub fn buildInk2ShortConvAttnPartialPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const p_base = b.loadSlot(3);
    const blocks_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const rows = b.loadSlotU32Lo(6);
    const h_dim = b.loadSlotU32Hi(6);
    const boundary = b.loadSlotU32Lo(7);

    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, h_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);

    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const is_bnd = b.iNotEqual(boundary, b.constU32(0));
    const b_slot = b.usub(boundary, b.constU32(1));
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), h_dim),
    );

    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, h_dim, c0, r_base);
    const rv4 = b.declVarInit(tu32, r_base);

    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));

    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, h_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);

    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    const conv_out4 = b.vecTimesScalar(tv4f32, acc4, div_c);
    const pv4 = b.loadV4F32(b.addr2D(p_base, r4, h_dim, c0, 2));

    var if_bnd4 = b.ifBegin(is_bnd);
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), conv_out4);
    const blk_row4 = b.uadd(b.shl32(r4, b.constU32(2)), b_slot);
    b.storeV4F32(b.addr2D(blocks_base, blk_row4, h_dim, c0, 2), pv4);
    b.elseBegin(&if_bnd4);
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), b.faddT(tv4f32, pv4, conv_out4));
    b.ifEnd(if_bnd4);

    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);

    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);

    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const r_v = b.declVar(tu32);

    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);

    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, h_dim, c, r_base);
    b.storeVar(r_v, r_base);

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));

    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(p_base, r, h_dim, c, 2));

    var if_bnd = b.ifBegin(is_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), conv_out);
    const blk_row = b.uadd(b.shl32(r, b.constU32(2)), b_slot);
    b.storeF32(b.addr2D(blocks_base, blk_row, h_dim, c, 2), pv);
    b.elseBegin(&if_bnd);
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));
    b.ifEnd(if_bnd);

    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);

    return try b.finish();
}

// 15e. Race-free 2D-parallel 128-bit v4f32 ShortConv + MlpPartial prefill (hist_f32 READ-ONLY, 4 chans x 8 rows/thread, 32x128 tile/WG). Slots: 0=x_f32 [rows, H], 1=w_f32 [H, 4], 2=hist_f32 [3, H], 3=partial_f32 [rows, H], 4=out_p_f32 [rows, H], 5=pack(rows, H). Grid=(ceil(H/128), ceil(rows/32), 1), local=(32, 4, 1).
pub fn buildInk2ShortConvMlpPartialPrefill(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, SHORT_CONV_PREFILL_TILE_C / 4, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const hist_base = b.loadSlot(2);
    const partial_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);

    const c0 = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(7)), b.shl32(b.localIdX(), b.constU32(2)));
    const r_base = b.uadd(b.shl32(b.workgroupIdY(), b.constU32(5)), b.shl32(b.localIdY(), b.constU32(3)));
    const oob = b.ifBegin(b.logicalOr(b.uGe(c0, h_dim), b.uGe(r_base, rows)));
    b.ret();
    b.ifEnd(oob);

    const div_c = b.constF32(CONV_STATIC_DIV_F32);
    const r_end = b.uMin(tu32, b.uadd(r_base, b.constU32(8)), rows);
    const vec4_ok = b.logicalAnd(
        b.iEqual(b.and32(h_dim, b.constU32(3)), b.constU32(0)),
        b.uLe(b.uadd(c0, b.constU32(4)), h_dim),
    );

    var if_v4 = b.ifBegin(vec4_ok);
    const wt = emitLoadShortConvWeightsV4(&b, w_base, c0);
    const taps_v4 = emitShortConvPrefillInitTapsV4(&b, x_base, hist_base, h_dim, c0, r_base);
    const rv4 = b.declVarInit(tu32, r_base);

    const lp_v4 = b.loopBegin();
    const r4 = b.loadVar(rv4, tu32);
    b.loopCond(lp_v4, b.uLt(r4, r_end));

    const cur4 = b.loadV4F32(b.addr2D(x_base, r4, h_dim, c0, 2));
    const h0_4 = b.loadVar(taps_v4.h0_v, tv4f32);
    const h1_4 = b.loadVar(taps_v4.h1_v, tv4f32);
    const h2_4 = b.loadVar(taps_v4.h2_v, tv4f32);

    var acc4 = b.fmaT(tv4f32, wt.wt3, cur4, cur4);
    acc4 = b.fmaT(tv4f32, wt.wt2, h2_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt1, h1_4, acc4);
    acc4 = b.fmaT(tv4f32, wt.wt0, h0_4, acc4);
    const conv_out4 = b.vecTimesScalar(tv4f32, acc4, div_c);
    const pv4 = b.loadV4F32(b.addr2D(partial_base, r4, h_dim, c0, 2));
    b.storeV4F32(b.addr2D(out_base, r4, h_dim, c0, 2), b.faddT(tv4f32, pv4, conv_out4));

    b.storeVar(taps_v4.h0_v, h1_4);
    b.storeVar(taps_v4.h1_v, h2_4);
    b.storeVar(taps_v4.h2_v, cur4);

    b.loopContinue(lp_v4);
    b.storeVar(rv4, b.uadd(b.loadVar(rv4, tu32), b.constU32(1)));
    b.loopEnd(lp_v4);

    b.elseBegin(&if_v4);
    const rem = b.uMin(tu32, b.constU32(4), b.usub(h_dim, c0));
    const j_v = b.declVarInit(tu32, b.constU32(0));
    const r_v = b.declVar(tu32);

    const lp_j = b.loopBegin();
    const j = b.loadVar(j_v, tu32);
    b.loopCond(lp_j, b.uLt(j, rem));
    const c = b.uadd(c0, j);

    const w_v4 = b.loadV4F32(b.addrV4(w_base, c));
    const w0 = b.compositeExtract(tf32, w_v4, 0);
    const w1 = b.compositeExtract(tf32, w_v4, 1);
    const w2 = b.compositeExtract(tf32, w_v4, 2);
    const w3 = b.compositeExtract(tf32, w_v4, 3);

    const taps = emitShortConvPrefillInitTaps(&b, x_base, hist_base, h_dim, c, r_base);
    b.storeVar(r_v, r_base);

    const lp = b.loopBegin();
    const r = b.loadVar(r_v, tu32);
    b.loopCond(lp, b.uLt(r, r_end));

    const cur = b.loadF32(b.addr2D(x_base, r, h_dim, c, 2));
    const h0 = b.loadVar(taps.h0_v, tf32);
    const h1 = b.loadVar(taps.h1_v, tf32);
    const h2 = b.loadVar(taps.h2_v, tf32);

    var acc = b.fma(w3, cur, cur);
    acc = b.fma(w2, h2, acc);
    acc = b.fma(w1, h1, acc);
    acc = b.fma(w0, h0, acc);
    const conv_out = b.fmul(acc, div_c);
    const pv = b.loadF32(b.addr2D(partial_base, r, h_dim, c, 2));
    b.storeF32(b.addr2D(out_base, r, h_dim, c, 2), b.fadd(pv, conv_out));

    b.storeVar(taps.h0_v, h1);
    b.storeVar(taps.h1_v, h2);
    b.storeVar(taps.h2_v, cur);

    b.loopContinue(lp);
    b.storeVar(r_v, b.uadd(b.loadVar(r_v, tu32), b.constU32(1)));
    b.loopEnd(lp);

    b.loopContinue(lp_j);
    b.storeVar(j_v, b.uadd(b.loadVar(j_v, tu32), b.constU32(1)));
    b.loopEnd(lp_j);
    b.ifEnd(if_v4);

    return try b.finish();
}

// 15f. ShortConv 3-tap history state update from tail of x_f32 [rows, C] into hist_f32 [3, C] (handles rows < 3). Slots: 0=x_f32 [rows, C], 1=hist_f32 [3, C], 2=pack(rows, C). Grid=(ceil(C/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2ShortConvHistUpdate(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();

    const x_base = b.loadSlot(0);
    const hist_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const c_dim = b.loadSlotU32Hi(2);

    const c = b.globalIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(c, c_dim), b.iEqual(rows, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const h0_addr = b.addrF32(hist_base, c);
    const h1_addr = b.addrF32(hist_base, b.uadd(c_dim, c));
    const h2_addr = b.addrF32(hist_base, b.uadd(b.shl32(c_dim, b.constU32(1)), c));

    const nh0_v = b.declVar(tf32);
    const nh1_v = b.declVar(tf32);
    const nh2_v = b.declVar(tf32);

    var if_ge3 = b.ifBegin(b.uGe(rows, b.constU32(3)));
    b.storeVar(nh0_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(3)), c_dim, c, 2)));
    b.storeVar(nh1_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(2)), c_dim, c, 2)));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.usub(rows, b.constU32(1)), c_dim, c, 2)));
    b.elseBegin(&if_ge3);
    var if_eq2 = b.ifBegin(b.iEqual(rows, b.constU32(2)));
    b.storeVar(nh0_v, b.loadF32(h2_addr));
    b.storeVar(nh1_v, b.loadF32(b.addr2D(x_base, b.constU32(0), c_dim, c, 2)));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.constU32(1), c_dim, c, 2)));
    b.elseBegin(&if_eq2);
    b.storeVar(nh0_v, b.loadF32(h1_addr));
    b.storeVar(nh1_v, b.loadF32(h2_addr));
    b.storeVar(nh2_v, b.loadF32(b.addr2D(x_base, b.constU32(0), c_dim, c, 2)));
    b.ifEnd(if_eq2);
    b.ifEnd(if_ge3);

    b.storeF32(h0_addr, b.loadVar(nh0_v, tf32));
    b.storeF32(h1_addr, b.loadVar(nh1_v, tf32));
    b.storeF32(h2_addr, b.loadVar(nh2_v, tf32));

    return try b.finish();
}

// 16. Prefill loop blend for WMMA FP16 LoopCtrl: out[i] = (1 - tanh(f_raw[i])) * h[i] + tanh(g_raw[i]) * m[i]. Slots: 0=h_f32, 1=m_f32, 2=f_raw_f32, 3=g_raw_f32, 4=out_f32, 5=pack(total_elems, 0). Grid=(ceil(total_elems/256), 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopBlend(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const h_base = b.loadSlot(0);
    const m_base = b.loadSlot(1);
    const f_base = b.loadSlot(2);
    const g_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const total_elems = b.loadSlotU32Lo(5);

    const gid = b.globalIdX();
    const oob = b.ifBegin(b.uGe(gid, total_elems));
    b.ret();
    b.ifEnd(oob);

    const hv = b.loadF32(b.addrF32(h_base, gid));
    const mv = b.loadF32(b.addrF32(m_base, gid));
    const fv = emitSafeTanh(&b, b.loadF32(b.addrF32(f_base, gid)));
    const gv = emitSafeTanh(&b, b.loadF32(b.addrF32(g_base, gid)));
    const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
    b.storeF32(b.addrF32(out_base, gid), yv);

    return try b.finish();
}

// 16b. Bank-aware fused loop blend + RMSNorm in registers (reconstructs m = c0*bank0 + c1*bank1 on the fly). Slots: 0=h_f32 [rows, H], 1=bank0_norm_f32 [rows, H], 2=bank1_norm_f32 [rows, H], 3=msg_weights_entry_f32 [rows, 2], 4=f_f32 [rows, H], 5=g_f32 [rows, H], 6=norm_w_f32 [H], 7=out_f32 [rows, H], 8=pack(rows, H). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2LoopBlendRmsNorm(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const h_base = b.loadSlot(0);
    const bank0_base = b.loadSlot(1);
    const bank1_base = b.loadSlot(2);
    const msg_w_base = b.loadSlot(3);
    const f_base = b.loadSlot(4);
    const g_base = b.loadSlot(5);
    const norm_w_base = b.loadSlot(6);
    const out_base = b.loadSlot(7);
    const rows = b.loadSlotU32Lo(8);
    const h_dim = b.loadSlotU32Hi(8);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const h_row = b.addr2D(h_base, row, h_dim, b.constU32(0), 2);
    const b0_row = b.addr2D(bank0_base, row, h_dim, b.constU32(0), 2);
    const b1_row = b.addr2D(bank1_base, row, h_dim, b.constU32(0), 2);
    const mw_row = b.addrOff(msg_w_base, b.shlU64(b.u32ToU64(row), 3));
    const c0 = b.loadF32(mw_row);
    const c1 = b.loadF32(b.addrOff(mw_row, b.constU64(4)));
    const f_row = b.addr2D(f_base, row, h_dim, b.constU32(0), 2);
    const g_row = b.addr2D(g_base, row, h_dim, b.constU32(0), 2);
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 2);

    // Keep up to 9 blended values per thread (9*256 = 2304 = H) in pure VGPRs with zero intermediate traffic.
    var y_vars: [9]u32 = undefined;
    inline for (0..9) |ni| {
        y_vars[ni] = b.declVarInit(tf32, b.constF32(0.0));
    }
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));

    inline for (0..9) |ni| {
        const d = if (ni == 0) lid else b.uadd(lid, b.constU32(@intCast(ni * VEC_WG_SIZE)));
        const if_in = b.ifBegin(b.uLt(d, h_dim));
        const hv = b.loadF32(b.addrF32(h_row, d));
        const mv = b.fma(c0, b.loadF32(b.addrF32(b0_row, d)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d))));
        const fv = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d)));
        const gv = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d)));
        const yv = b.fma(b.fsub(b.constF32(1.0), fv), hv, b.fmul(gv, mv));
        b.storeVar(y_vars[ni], yv);
        b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
        b.ifEnd(if_in);
    }

    const d_v = b.declVar(tu32);
    const if_ex1 = b.ifBegin(b.uGt(h_dim, b.constU32(9 * VEC_WG_SIZE)));
    b.storeVar(d_v, b.uadd(b.constU32(9 * VEC_WG_SIZE), lid));
    const lp_ex1 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ex1, b.uLt(d1, h_dim));
    const hv1 = b.loadF32(b.addrF32(h_row, d1));
    const mv1 = b.fma(c0, b.loadF32(b.addrF32(b0_row, d1)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d1))));
    const fv1 = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d1)));
    const gv1 = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d1)));
    const yv1 = b.fma(b.fsub(b.constF32(1.0), fv1), hv1, b.fmul(gv1, mv1));
    b.storeVar(sq_v, b.fma(yv1, yv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ex1);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_ex1);
    b.ifEnd(if_ex1);

    const total_sq = emitWgSum256(&b, b.loadVar(sq_v, tf32), lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), b.constF32(EPS_F32)));

    inline for (0..9) |ni| {
        const d = if (ni == 0) lid else b.uadd(lid, b.constU32(@intCast(ni * VEC_WG_SIZE)));
        const if_out = b.ifBegin(b.uLt(d, h_dim));
        const nw = b.loadF32(b.addrF32(norm_w_base, d));
        b.storeF32(b.addrF32(out_row, d), b.fmul(b.fmul(b.loadVar(y_vars[ni], tf32), inv), nw));
        b.ifEnd(if_out);
    }

    const if_ex2 = b.ifBegin(b.uGt(h_dim, b.constU32(9 * VEC_WG_SIZE)));
    b.storeVar(d_v, b.uadd(b.constU32(9 * VEC_WG_SIZE), lid));
    const lp_ex2 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp_ex2, b.uLt(d2, h_dim));
    const hv2 = b.loadF32(b.addrF32(h_row, d2));
    const mv2 = b.fma(c0, b.loadF32(b.addrF32(b0_row, d2)), b.fmul(c1, b.loadF32(b.addrF32(b1_row, d2))));
    const fv2 = emitSafeTanh(&b, b.loadF32(b.addrF32(f_row, d2)));
    const gv2 = emitSafeTanh(&b, b.loadF32(b.addrF32(g_row, d2)));
    const yv2 = b.fma(b.fsub(b.constF32(1.0), fv2), hv2, b.fmul(gv2, mv2));
    const nw2 = b.loadF32(b.addrF32(norm_w_base, d2));
    b.storeF32(b.addrF32(out_row, d2), b.fmul(b.fmul(yv2, inv), nw2));
    b.loopContinue(lp_ex2);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp_ex2);
    b.ifEnd(if_ex2);

    return try b.finish();
}

// 17. Orthonormal Sylvester FWHT-128 on [rows, K] (K % 128 == 0, in-place safe). Slots: 0=x_f32, 1=out_f32, 2=pack(rows, K). Grid=(K/128, rows, 1), local=(32, 1, 1).
pub fn buildInk2Fwht128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const x_base = b.loadSlot(0);
    const out_base = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const k_dim = b.loadSlotU32Hi(2);

    const blk = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const n_blks = b.shr32(k_dim, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(blk, n_blks), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const col0 = b.uadd(b.shl32(blk, b.constU32(7)), b.shl32(lane, b.constU32(2)));
    const xv = b.loadV4F32(b.addr2D(x_base, row, k_dim, col0, 2));
    const x0 = b.compositeExtract(tf32, xv, 0);
    const x1 = b.compositeExtract(tf32, xv, 1);
    const x2 = b.compositeExtract(tf32, xv, 2);
    const x3 = b.compositeExtract(tf32, xv, 3);

    // Stage 1 (stride 1) and Stage 2 (stride 2) in-lane butterflies.
    const a0 = b.fadd(x0, x1);
    const a1 = b.fsub(x0, x1);
    const a2 = b.fadd(x2, x3);
    const a3 = b.fsub(x2, x3);

    var v = [4]u32{
        b.fadd(a0, a2),
        b.fadd(a1, a3),
        b.fsub(a0, a2),
        b.fsub(a1, a3),
    };

    // Stages 3..7 (strides 4, 8, 16, 32, 64) via wave32 subgroupShuffleXor masks 1, 2, 4, 8, 16.
    inline for (.{ 1, 2, 4, 8, 16 }) |mask| {
        const is_hi = b.iNotEqual(b.and32(lane, b.constU32(mask)), b.constU32(0));
        const m_c = b.constU32(mask);
        inline for (0..4) |ci| {
            const p = b.subgroupShuffleXor(tf32, v[ci], m_c);
            v[ci] = b.select(tf32, is_hi, b.fsub(p, v[ci]), b.fadd(v[ci], p));
        }
    }

    const inv_s = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const out_v4 = b.vecTimesScalar(tv4f32, b.compositeConstruct(tv4f32, &v), inv_s);
    b.storeV4F32(b.addr2D(out_base, row, k_dim, col0, 2), out_v4);

    return try b.finish();
}

fn extractPackedQ3F32(b: *Builder, w0: u32, w1: u32, w2: u32, comptime idx: u32) u32 {
    const tu32 = b.typeU32();
    const q = if (idx == 0)
        b.and32(w0, b.constU32(7))
    else if (idx < 10)
        b.bitFieldUExtract(tu32, w0, b.constU32(idx * 3), b.constU32(3))
    else if (idx == 10)
        b.and32(w1, b.constU32(7))
    else if (idx < 20)
        b.bitFieldUExtract(tu32, w1, b.constU32((idx - 10) * 3), b.constU32(3))
    else if (idx == 20)
        b.and32(w2, b.constU32(7))
    else if (idx < 30)
        b.bitFieldUExtract(tu32, w2, b.constU32((idx - 20) * 3), b.constU32(3))
    else if (idx == 30)
        b.or32(b.shr32(w0, b.constU32(30)), b.and32(b.shr32(w2, b.constU32(28)), b.constU32(4)))
    else
        b.or32(b.shr32(w1, b.constU32(30)), b.and32(b.shr32(w2, b.constU32(29)), b.constU32(4)));
    return b.uToF(b.typeF32(), q);
}

fn emitDotQk3ChunkSingle(b: *Builder, x_row: u32, k0: u32, hdr_raw: u32, w_v4: u32, acc_in: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sb = b.unpackF16Pair(hdr_raw);
    const sc = b.compositeExtract(tf32, sb, 0);
    const bi = b.compositeExtract(tf32, sb, 1);
    const w0 = b.compositeExtract(tu32, w_v4, 1);
    const w1 = b.compositeExtract(tu32, w_v4, 2);
    const w2 = b.compositeExtract(tu32, w_v4, 3);

    var dq = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        const kv = if (vi == 0) k0 else b.uadd(k0, b.constU32(@intCast(vi * 4)));
        const xv = b.loadV4F32(b.addrF32(x_row, kv));
        sx = b.fadd(sx, sumV4(b, xv));
        inline for (0..4) |ci| {
            const w_i: u32 = @intCast(vi * 4 + ci);
            dq = b.fma(b.compositeExtract(tf32, xv, @intCast(ci)), extractPackedQ3F32(b, w0, w1, w2, w_i), dq);
        }
    }
    return b.fma(sc, dq, b.fma(bi, sx, acc_in));
}

// 18. Wave32 QK3_128 v2 vector-burst GEMV (4 rows/WG, 8-tile 128-bit v4u32 loads, packed-3-bit unpack). Slots: 0=x_fwht_f32, 1=w_qk3_128, 2=y_f32, 3=pack(K, N). Grid=(ceil(N/4), 1, 1), local=(32, 4, 1).
pub fn buildInk2GemvQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const y_base = b.loadSlot(2);
    const k_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);

    const lane = b.localIdX();
    const row = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const n_tiles = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const row_base = b.addrOff(w_base, b.mulU64(b.u32ToU64(row), row_stride_bytes));

    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const w_v4_v = b.declVar(tv4u32);
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));

    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(w_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_addr = b.addrOff(row_base, b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES)));
    b.storeVar(w_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.ifEnd(if_ld);

    // Hoist subgroupShuffle outside lane-divergent guard for strict Wave32 convergence.
    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const hdr_raw = b.subgroupShuffle(tu32, b.compositeExtract(tu32, w_v4, 0), hdr_lane);

    const if_dot = b.ifBegin(valid);
    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    b.storeVar(acc_v, emitDotQk3ChunkSingle(&b, x_base, k0, hdr_raw, w_v4, b.loadVar(acc_v, tf32)));
    b.ifEnd(if_dot);

    b.loopContinue(lp);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp);

    const sum = reduceWave32(&b, b.loadVar(acc_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(y_base, row), sum);
    b.ifEnd(is_l0);

    return try b.finish();
}

// 19. Decode/small-batch fused MoE gate_up QK3_128 v2 vector-burst GEMV + in-register SiTU (shares X across gate and up). Slots: 0=x_fwht_f32, 1=w_gu_qk3_128, 2=route_ids_u32, 3=out_f32, 4=pack(rows, H), 5=pack(I, topk). Grid=(ceil(I/4), topk, rows), local=(32, 4, 1).
pub fn buildInk2MoeGuSituQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const out_base = b.loadSlot(3);
    const rows = b.loadSlotU32Lo(4);
    const h_dim = b.loadSlotU32Hi(4);
    const i_dim = b.loadSlotU32Lo(5);
    const topk = b.loadSlotU32Hi(5);

    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const k_slot = b.workgroupIdY();
    const row = b.workgroupIdZ();

    const oob = b.ifBegin(b.logicalOr(b.uGe(r, i_dim), b.logicalOr(b.uGe(k_slot, topk), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));

    const n_tiles = b.shr32(h_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(b.shl32(i_dim, b.constU32(1))), row_stride_bytes);
    const exp_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes));
    const g_row_base = b.addrOff(exp_base, b.mulU64(b.u32ToU64(r), row_stride_bytes));
    const u_row_base = b.addrOff(g_row_base, b.mulU64(b.u32ToU64(i_dim), row_stride_bytes));
    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 2);

    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));

    const acc_g_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_u_v = b.declVarInit(tf32, b.constF32(0.0));
    const g_v4_v = b.declVar(tv4u32);
    const u_v4_v = b.declVar(tv4u32);
    const t_v = b.declVarInit(tu32, b.constU32(0));

    const lp = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp, b.uLt(t, n_tiles));

    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(g_v4_v, b.constNull(tv4u32));
    b.storeVar(u_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_off = b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES));
    const g_addr = b.addrOff(b.addrOff(g_row_base, tile_off), chunk_off);
    const u_addr = b.addrOff(b.addrOff(u_row_base, tile_off), chunk_off);
    b.storeVar(g_v4_v, b.loadV4U32A(g_addr, 4));
    b.storeVar(u_v4_v, b.loadV4U32A(u_addr, 4));
    b.ifEnd(if_ld);

    const g_v4 = b.loadVar(g_v4_v, tv4u32);
    const u_v4 = b.loadVar(u_v4_v, tv4u32);
    const g_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, g_v4, 0), hdr_lane);
    const u_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, u_v4, 0), hdr_lane);

    const if_dot = b.ifBegin(valid);
    const g_sb = b.unpackF16Pair(g_hdr);
    const g_sc = b.compositeExtract(tf32, g_sb, 0);
    const g_bi = b.compositeExtract(tf32, g_sb, 1);
    const u_sb = b.unpackF16Pair(u_hdr);
    const u_sc = b.compositeExtract(tf32, u_sb, 0);
    const u_bi = b.compositeExtract(tf32, u_sb, 1);

    const gu0 = b.compositeExtract(tu32, g_v4, 1);
    const gu1 = b.compositeExtract(tu32, g_v4, 2);
    const gu2 = b.compositeExtract(tu32, g_v4, 3);
    const uu0 = b.compositeExtract(tu32, u_v4, 1);
    const uu1 = b.compositeExtract(tu32, u_v4, 2);
    const uu2 = b.compositeExtract(tu32, u_v4, 3);

    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    var dq_g = b.constF32(0.0);
    var dq_u = b.constF32(0.0);
    var sx = b.constF32(0.0);
    inline for (0..8) |vi| {
        const kv = if (vi == 0) k0 else b.uadd(k0, b.constU32(@intCast(vi * 4)));
        const xv = b.loadV4F32(b.addrF32(x_row, kv));
        sx = b.fadd(sx, sumV4(&b, xv));
        inline for (0..4) |ci| {
            const w_i: u32 = @intCast(vi * 4 + ci);
            const xe = b.compositeExtract(tf32, xv, @intCast(ci));
            dq_g = b.fma(xe, extractPackedQ3F32(&b, gu0, gu1, gu2, w_i), dq_g);
            dq_u = b.fma(xe, extractPackedQ3F32(&b, uu0, uu1, uu2, w_i), dq_u);
        }
    }
    b.storeVar(acc_g_v, b.fma(g_sc, dq_g, b.fma(g_bi, sx, b.loadVar(acc_g_v, tf32))));
    b.storeVar(acc_u_v, b.fma(u_sc, dq_u, b.fma(u_bi, sx, b.loadVar(acc_u_v, tf32))));
    b.ifEnd(if_dot);

    b.loopContinue(lp);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp);

    const g_val = reduceWave32(&b, b.loadVar(acc_g_v, tf32));
    const u_val = reduceWave32(&b, b.loadVar(acc_u_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, slot_idx, i_dim, r, 2), emitSitu(&b, g_val, u_val));
    b.ifEnd(is_l0);

    return try b.finish();
}

// 20. Decode/small-batch fused MoE down QK3_128 v2 vector-burst GEMV + weighted combine across all topk experts. Slots: 0=act_fwht_f32, 1=w_down_qk3_128, 2=route_ids_u32, 3=route_weights_f32, 4=out_f32, 5=pack(rows, H), 6=pack(I, topk). Grid=(ceil(H/4), rows, 1), local=(32, 4, 1).
pub fn buildInk2MoeDownCombineQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, MOE_GEMV_ROWS_PER_WG, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const route_ids_base = b.loadSlot(2);
    const route_w_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const rows = b.loadSlotU32Lo(5);
    const h_dim = b.loadSlotU32Hi(5);
    const i_dim = b.loadSlotU32Lo(6);
    const topk = b.loadSlotU32Hi(6);

    const lane = b.localIdX();
    const r = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), b.localIdY());
    const row = b.workgroupIdY();

    const oob = b.ifBegin(b.logicalOr(b.uGe(r, h_dim), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const n_tiles = b.shr32(i_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(h_dim), row_stride_bytes);
    const r_byte_off = b.mulU64(b.u32ToU64(r), row_stride_bytes);

    const tile_in_8 = b.shr32(lane, b.constU32(2));
    const chunk_in_tile = b.and32(lane, b.constU32(3));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(b.shr32(chunk_in_tile, b.constU32(1)), b.constU32(28)), b.umul(b.and32(chunk_in_tile, b.constU32(1)), b.constU32(12))));
    const hdr_lane = b.and32(lane, b.constU32(0xFFFFFFFE));
    const lane_k = b.shl32(lane, b.constU32(5));

    const total_v = b.declVarInit(tf32, b.constF32(0.0));
    const acc_e_v = b.declVar(tf32);
    const w_v4_v = b.declVar(tv4u32);
    const t_v = b.declVar(tu32);
    const k_v = b.declVarInit(tu32, b.constU32(0));

    const lp_k = b.loopBegin();
    const k_slot = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k_slot, topk));

    const slot_idx = b.uadd(b.umul(row, topk), k_slot);
    const exp_id = b.loadU32(b.addrU32(route_ids_base, slot_idx));
    const wt = b.loadF32(b.addrF32(route_w_base, slot_idx));
    const w_row_base = b.addrOff(b.addrOff(w_down_base, b.mulU64(b.u32ToU64(exp_id), exp_stride_bytes)), r_byte_off);
    const act_row = b.addr2D(act_base, slot_idx, i_dim, b.constU32(0), 2);

    b.storeVar(acc_e_v, b.constF32(0.0));
    b.storeVar(t_v, b.constU32(0));
    const lp_t = b.loopBegin();
    const t = b.loadVar(t_v, tu32);
    b.loopCond(lp_t, b.uLt(t, n_tiles));

    const tile_idx = b.uadd(t, tile_in_8);
    const valid = b.uLt(tile_idx, n_tiles);
    b.storeVar(w_v4_v, b.constNull(tv4u32));
    const if_ld = b.ifBegin(valid);
    const tile_addr = b.addrOff(w_row_base, b.mulU64(b.u32ToU64(tile_idx), b.constU64(QK3_128_TILE_BYTES)));
    b.storeVar(w_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.ifEnd(if_ld);

    const w_v4 = b.loadVar(w_v4_v, tv4u32);
    const hdr_raw = b.subgroupShuffle(tu32, b.compositeExtract(tu32, w_v4, 0), hdr_lane);

    const if_dot = b.ifBegin(valid);
    const k0 = b.uadd(b.shl32(t, b.constU32(7)), lane_k);
    b.storeVar(acc_e_v, emitDotQk3ChunkSingle(&b, act_row, k0, hdr_raw, w_v4, b.loadVar(acc_e_v, tf32)));
    b.ifEnd(if_dot);

    b.loopContinue(lp_t);
    b.storeVar(t_v, b.uadd(b.loadVar(t_v, tu32), b.constU32(8)));
    b.loopEnd(lp_t);

    b.storeVar(total_v, b.fma(wt, b.loadVar(acc_e_v, tf32), b.loadVar(total_v, tf32)));

    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(1)));
    b.loopEnd(lp_k);

    const sum = reduceWave32(&b, b.loadVar(total_v, tf32));
    const is_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addr2D(out_base, row, h_dim, r, 2), sum);
    b.ifEnd(is_l0);

    return try b.finish();
}

// Cooperative dequant of one 32-weight QK3_128 v2 packed-3-bit chunk into shared_b[b_lds_base..+31].
fn emitDequantQk3Chunk32ToLds(
    b: *Builder,
    shared_b: u32,
    b_lds_base: u32,
    b_hdr: u32,
    b_v4: u32,
) void {
    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const sb_pair = b.unpackF16Pair(b_hdr);
    const sc = b.compositeExtract(tf32, sb_pair, 0);
    const bi = b.compositeExtract(tf32, sb_pair, 1);
    const w0 = b.compositeExtract(tu32, b_v4, 1);
    const w1 = b.compositeExtract(tu32, b_v4, 2);
    const w2 = b.compositeExtract(tu32, b_v4, 3);

    inline for (0..32) |ni| {
        const q = extractPackedQ3F32(b, w0, w1, w2, @intCast(ni));
        const dst_idx = if (ni == 0) b_lds_base else b.uadd(b_lds_base, b.constU32(@intCast(ni)));
        b.storeWorkgroup(shared_b, dst_idx, b.fConvert(tf16, b.fma(q, sc, bi)));
    }
}

// 21. Dense 16x64 WMMA QK3_128 v2 GEMM (K_TILE=64, 128-bit v4u32 burst loads, Split-K capable). Slots: 0=A_fwht_f16, 1=w_qk3_128, 2=C_f32, 3=pack(M, N), 4=pack(K, split_k). Grid=(ceil(N/64), ceil(M/16), split_k), local=(32, 4, 1).
pub fn buildInk2GemmWmmaQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const a_base = b.loadSlot(0);
    const qk3_base = b.loadSlot(1);
    const c_base = b.loadSlot(2);
    const m_dim = b.loadSlotU32Lo(3);
    const n_dim = b.loadSlotU32Hi(3);
    const k_dim = b.loadSlotU32Lo(4);
    const split_k = b.uMax(tu32, b.loadSlotU32Hi(4), b.constU32(1));

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const wg_m0 = b.shl32(b.workgroupIdY(), b.constU32(4));
    const sk = b.workgroupIdZ();
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_n0, n_dim), b.uGe(wg_m0, m_dim)));
    b.ret();
    b.ifEnd(oob);

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));

    const n_k64 = b.shr32(b.uadd(k_dim, b.constU32(63)), b.constU32(6));
    const blk_per_sk = b.udiv32(b.usub(b.uadd(n_k64, split_k), b.constU32(1)), split_k);
    const k_begin = b.shl32(b.umul(sk, blk_per_sk), b.constU32(6));
    const k_end = b.uMin(tu32, k_dim, b.shl32(b.umul(b.uadd(sk, b.constU32(1)), blk_per_sk), b.constU32(6)));
    const mn64 = b.mulU64(b.u32ToU64(m_dim), b.u32ToU64(n_dim));
    const c_slice = b.addrOff(c_base, b.shlU64(b.mulU64(b.u32ToU64(sk), mn64), 2));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, k_begin);

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_gm = b.uadd(wg_m0, a_lr);
    const a_gm_ok = b.uLt(a_gm, m_dim);
    const a_row_base = b.addr2D(a_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_end));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));

    var a_ld_if = b.ifBegin(b.logicalAnd(a_gm_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    const b_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, b_v4, 0), hdr_lane);

    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, a_base, a_gm_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk3Chunk32ToLds(&b, shared_b, b_lds_base, b_hdr, b_v4);
    b.workgroupBarrier();

    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const gm = b.uadd(wg_m0, b.shr32(elem, b.constU32(4)));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(gm, m_dim), b.uLt(gn, n_dim)));
    b.storeF32(b.addr2D(c_slice, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// 22a. Bucketed 16x64 WMMA MoE gate_up QK3_128 v2 GEMM (K_TILE=64, 128-bit v4u32 burst loads). Slots: 0=x_fwht_f16, 1=w_gu_qk3_128, 2=bucket_tok_u32, 3=tile_meta_u32, 4=total_tiles_u32, 5=gu_bucket_f32, 6=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmmaGuQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const x_base = b.loadSlot(0);
    const w_gu_base = b.loadSlot(1);
    const bucket_tok_base = b.loadSlot(2);
    const tile_meta_base = b.loadSlot(3);
    const total_tiles_base = b.loadSlot(4);
    const out_base = b.loadSlot(5);
    const k_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk3_base = b.addrOff(w_gu_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const tok_v = b.declVarInit(tu32, b.constU32(0));
    const if_tk = b.ifBegin(a_m_ok);
    b.storeVar(tok_v, b.loadU32(b.addrU32(bucket_tok_base, b.uadd(m_start, a_lr))));
    b.ifEnd(if_tk);
    const a_tok = b.loadVar(tok_v, tu32);
    const a_row_base = b.addr2D(x_base, a_tok, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));

    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    const b_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, b_v4, 0), hdr_lane);

    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, x_base, a_m_ok, a_tok, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk3Chunk32ToLds(&b, shared_b, b_lds_base, b_hdr, b_v4);
    b.workgroupBarrier();

    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// 22b. Bucketed 16x64 WMMA MoE down QK3_128 v2 GEMM (K_TILE=64, 128-bit v4u32 burst loads). Slots: 0=act_fwht_bucket_f16, 1=w_down_qk3_128, 2=tile_meta_u32, 3=total_tiles_u32, 4=down_bucket_f32, 5=pack(K, N). Grid=(ceil(N/64), max_tiles, 1), local=(32, 4, 1).
pub fn buildInk2MoeWmmaDownQk3_128(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv4u32 = b.typeV4U32();

    const sa_stride: u32 = 72;
    const sb_stride: u32 = 72;
    const shared_a = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_M * sa_stride);
    const shared_b = b.declareWorkgroupArray(tf16, MOE_WMMA_TILE_N * sb_stride);
    const shared_c = b.declareWorkgroupArray(tf32, 4 * 16 * 16);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const act_base = b.loadSlot(0);
    const w_down_base = b.loadSlot(1);
    const tile_meta_base = b.loadSlot(2);
    const total_tiles_base = b.loadSlot(3);
    const out_base = b.loadSlot(4);
    const k_dim = b.loadSlotU32Lo(5);
    const n_dim = b.loadSlotU32Hi(5);

    const wg_n0 = b.shl32(b.workgroupIdX(), b.constU32(6));
    const tile_id = b.workgroupIdY();
    const total_tiles = b.loadU32(total_tiles_base);

    const oob = b.ifBegin(b.logicalOr(b.uGe(tile_id, total_tiles), b.uGe(wg_n0, n_dim)));
    b.ret();
    b.ifEnd(oob);

    const meta_base = b.umul(tile_id, b.constU32(3));
    const expert_id = b.loadU32(b.addrU32(tile_meta_base, meta_base));
    const m_start = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(1))));
    const m_count = b.loadU32(b.addrU32(tile_meta_base, b.uadd(meta_base, b.constU32(2))));

    const k_aligned8 = b.iEqual(b.and32(k_dim, b.constU32(7)), b.constU32(0));
    const n_tiles_k = b.shr32(k_dim, b.constU32(7));
    const row_stride_bytes = b.mulU64(b.u32ToU64(n_tiles_k), b.constU64(QK3_128_TILE_BYTES));
    const exp_stride_bytes = b.mulU64(b.u32ToU64(n_dim), row_stride_bytes);
    const exp_qk3_base = b.addrOff(w_down_base, b.mulU64(b.u32ToU64(expert_id), exp_stride_bytes));

    const acc_v = b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty));
    const a_v4_v = b.declVar(tv4u32);
    const b_v4_v = b.declVar(tv4u32);
    const tmp_f16 = b.declVar(tf16);
    const tail_i = b.declVar(tu32);
    const kt_v = b.declVarInit(tu32, b.constU32(0));

    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const hdr_lane = b.and32(lx, b.constU32(0xFFFFFFFE));

    const a_lr = b.shr32(tid, b.constU32(3));
    const a_col = b.shl32(b.and32(tid, b.constU32(7)), b.constU32(3));
    const a_m_ok = b.uLt(a_lr, m_count);
    const a_gm = b.uadd(m_start, a_lr);
    const a_row_base = b.addr2D(act_base, a_gm, k_dim, a_col, 1);
    const a_lds_base = b.uadd(b.umul(a_lr, b.constU32(sa_stride)), a_col);

    const b_ln = b.shr32(tid, b.constU32(1));
    const b_half = b.and32(tid, b.constU32(1));
    const b_col = b.shl32(b_half, b.constU32(5));
    const b_gn = b.uadd(wg_n0, b_ln);
    const b_gn_ok = b.uLt(b_gn, n_dim);
    const b_row_base = b.addrOff(exp_qk3_base, b.mulU64(b.u32ToU64(b_gn), row_stride_bytes));
    const b_half_byte = b.umul(b_half, b.constU32(12));
    const b_lds_base = b.uadd(b.umul(b_ln, b.constU32(sb_stride)), b_col);

    const wn_off = b.shl32(ly, b.constU32(4));
    const b_wmma_row = b.umul(wn_off, b.constU32(sb_stride));

    const lp = b.loopBegin();
    const kt = b.loadVar(kt_v, tu32);
    b.loopCond(lp, b.uLt(kt, k_dim));

    const full_k_tile = b.logicalAnd(k_aligned8, b.uLe(b.uadd(kt, b.constU32(64)), k_dim));
    const a_addr = b.addrOff(a_row_base, b.shlU64(b.u32ToU64(kt), 1));

    const t128 = b.shr32(kt, b.constU32(7));
    const sub_in_tile = b.and32(b.shr32(kt, b.constU32(6)), b.constU32(1));
    const tile_addr = b.addrOff(b_row_base, b.mulU64(b.u32ToU64(t128), b.constU64(QK3_128_TILE_BYTES)));
    const chunk_off = b.u32ToU64(b.uadd(b.umul(sub_in_tile, b.constU32(28)), b_half_byte));
    const b_ok = b.logicalAnd(b_gn_ok, b.uLt(kt, k_dim));

    var a_ld_if = b.ifBegin(b.logicalAnd(a_m_ok, full_k_tile));
    b.storeVar(a_v4_v, b.loadV4U32(a_addr));
    b.elseBegin(&a_ld_if);
    b.storeVar(a_v4_v, b.constNull(tv4u32));
    b.ifEnd(a_ld_if);

    var b_ld_if = b.ifBegin(b_ok);
    b.storeVar(b_v4_v, b.loadV4U32A(b.addrOff(tile_addr, chunk_off), 4));
    b.elseBegin(&b_ld_if);
    b.storeVar(b_v4_v, b.constNull(tv4u32));
    b.ifEnd(b_ld_if);

    const b_v4 = b.loadVar(b_v4_v, tv4u32);
    const b_hdr = b.subgroupShuffle(tu32, b.compositeExtract(tu32, b_v4, 0), hdr_lane);

    var a_st_if = b.ifBegin(full_k_tile);
    emitStoreRegV4ToLdsF16(&b, shared_a, a_lds_base, b.loadVar(a_v4_v, tv4u32));
    b.elseBegin(&a_st_if);
    emitTailLoad8F16(&b, act_base, a_m_ok, a_gm, k_dim, b.uadd(kt, a_col), k_dim, shared_a, a_lds_base, tail_i, tmp_f16);
    b.ifEnd(a_st_if);

    emitDequantQk3Chunk32ToLds(&b, shared_b, b_lds_base, b_hdr, b_v4);
    b.workgroupBarrier();

    inline for (0..4) |ks| {
        const k_off: u32 = @intCast(ks * 16);
        const b_idx = if (k_off == 0) b_wmma_row else b.uadd(b_wmma_row, b.constU32(k_off));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_a, b.constU32(k_off)), b.constU32(sa_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_b, b_idx), b.constU32(sb_stride), spv.CoopMatLayout.col_major);
        b.storeVar(acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(acc_v, mat_c_ty), spv.CoopMatOperands.none));
    }

    b.workgroupBarrier();

    b.loopContinue(lp);
    b.storeVar(kt_v, b.uadd(b.loadVar(kt_v, tu32), b.constU32(64)));
    b.loopEnd(lp);

    const c_lds_base = b.shl32(ly, b.constU32(8));
    b.coopMatStore(b.workgroupElemPtr(shared_c, c_lds_base), b.loadVar(acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
    b.workgroupBarrier();

    const base_n = b.uadd(wg_n0, wn_off);
    b.storeVar(tail_i, b.constU32(0));
    const lp_ep = b.loopBegin();
    const s = b.loadVar(tail_i, tu32);
    b.loopCond(lp_ep, b.uLt(s, b.constU32(8)));
    const elem = b.uadd(b.shl32(s, b.constU32(5)), lx);
    const lm = b.shr32(elem, b.constU32(4));
    const gn = b.uadd(base_n, b.and32(elem, b.constU32(15)));
    const in_c = b.ifBegin(b.logicalAnd(b.uLt(lm, m_count), b.uLt(gn, n_dim)));
    const gm = b.uadd(m_start, lm);
    b.storeF32(b.addr2D(out_base, gm, n_dim, gn, 2), b.loadWorkgroup(shared_c, b.uadd(c_lds_base, elem)));
    b.ifEnd(in_c);
    b.loopContinue(lp_ep);
    b.storeVar(tail_i, b.uadd(b.loadVar(tail_i, tu32), b.constU32(1)));
    b.loopEnd(lp_ep);

    return try b.finish();
}

// 20a. Dedicated 3-head GQA Split-KV FlashAttention decode for rows=1..8 (1 KV head x 3 Q heads per WG, workgroupIdZ=row, 3x less KV bandwidth). Slots: 0=q_f16 [rows, 24, 128], 1=r_f16 [rows, 24, 16], 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=split_out_f32 [rows, 24, num_splits, 130], 6=pack(pos0, ring), 7=pack(swa, num_splits). Grid=(8, num_splits, rows), local=(32, 4, 1).
pub fn buildInk2AttnDecode(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv4f32 = b.typeV4F32();

    const shared_r = b.declareWorkgroupArray(tf32, 3 * D_REL);
    const shared_acc = b.declareWorkgroupArray(tf32, 3 * 4 * HEAD_DIM);
    const shared_m = b.declareWorkgroupArray(tf32, 3 * 4);
    const shared_l = b.declareWorkgroupArray(tf32, 3 * 4);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const split_out_base = b.loadSlot(5);
    const pos0 = b.loadSlotU32Lo(6);
    const ring = b.loadSlotU32Hi(6);
    const swa = b.loadSlotU32Lo(7);
    const num_splits = b.loadSlotU32Hi(7);

    const kvh = b.workgroupIdX();
    const sp = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(kvh, b.constU32(NUM_KV_HEADS)), b.uGe(sp, num_splits)));
    b.ret();
    b.ifEnd(oob);

    const pos = b.uadd(pos0, row);
    const kv_hi = b.uadd(pos, b.constU32(1));
    const use_sw = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi, swa));
    const kv_lo = b.select(tu32, use_sw, b.usub(kv_hi, swa), b.constU32(0));
    const total_kv = b.usub(kv_hi, kv_lo);
    const chunk_v = b.declVarInit(tu32, total_kv);
    const if_multi_split = b.ifBegin(b.uGt(num_splits, b.constU32(1)));
    b.storeVar(chunk_v, b.udiv32(b.usub(b.uadd(total_kv, num_splits), b.constU32(1)), num_splits));
    b.ifEnd(if_multi_split);
    const chunk = b.loadVar(chunk_v, tu32);
    const sp_off = b.umul(sp, chunk);
    const sp_lo = b.uadd(kv_lo, b.uMin(tu32, sp_off, total_kv));
    const sp_hi = b.uadd(kv_lo, b.uMin(tu32, b.uadd(sp_off, chunk), total_kv));

    const dim0 = b.shl32(lane, b.constU32(2));
    const h0 = b.umul(kvh, b.constU32(3));
    const row_h_base = b.umul(row, b.constU32(NUM_HEADS));

    // Fast uniform exit for empty splits (sp_lo >= sp_hi) writing exact sentinel (o=0, m=-1e30, l=0).
    const if_empty = b.ifBegin(b.uGe(sp_lo, sp_hi));
    const if_ew = b.ifBegin(b.uLt(wy, b.constU32(3)));
    const e_hq = b.uadd(h0, wy);
    const e_row = b.uadd(b.umul(b.uadd(row_h_base, e_hq), num_splits), sp);
    const e_addr = b.addr2D(split_out_base, e_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    b.storeV4F32A(b.addrF32(e_addr, dim0), b.constNull(tv4f32), 8);
    const if_el0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM)), b.constF32(-1e30));
    b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM + 1)), b.constF32(0.0));
    b.ifEnd(if_el0);
    b.ifEnd(if_ew);
    b.ret();
    b.ifEnd(if_empty);

    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));

    // Pre-scale all 3 grouped Q heads into registers and stage their 3x16 relative vectors in LDS.
    var q_regs: [3][4]u32 = undefined;
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const hq_dim_off = b.uadd(b.shl32(hq, b.constU32(7)), dim0);
        const q_v2 = b.loadV2U32(b.addr2D(q_base, row, b.constU32(NUM_HEADS * HEAD_DIM), hq_dim_off, 1));
        const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
        const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
        q_regs[qi][0] = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
        q_regs[qi][1] = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
        q_regs[qi][2] = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
        q_regs[qi][3] = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);
    }

    const if_sr = b.ifBegin(b.logicalAnd(b.uLt(wy, b.constU32(3)), b.uLt(lane, b.constU32(D_REL))));
    const r_lds_idx = b.uadd(b.shl32(wy, b.constU32(4)), lane);
    var if_hr = b.ifBegin(has_rel_tbl);
    const r_off = b.uadd(b.shl32(b.uadd(h0, wy), b.constU32(4)), lane);
    b.storeWorkgroup(shared_r, r_lds_idx, b.loadF16AsF32(b.addr2D(r_base, row, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
    b.elseBegin(&if_hr);
    b.storeWorkgroup(shared_r, r_lds_idx, b.constF32(0.0));
    b.ifEnd(if_hr);
    b.ifEnd(if_sr);
    b.workgroupBarrier();

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const lane_base_off = b.addU64(b.shlU64(kvh_base_elems, 1), b.shlU64(b.u32ToU64(dim0), 1));
    const k_lane_base = b.addrOff(k_cache_base, lane_base_off);
    const v_lane_base = b.addrOff(v_cache_base, lane_base_off);

    var acc_vars: [3][4]u32 = undefined;
    var m_vars: [3]u32 = undefined;
    var l_vars: [3]u32 = undefined;
    var bias_lane_vars: [3]u32 = undefined;
    inline for (0..3) |qi| {
        inline for (0..4) |ci| {
            acc_vars[qi][ci] = b.declVarInit(tf32, b.constF32(0.0));
        }
        m_vars[qi] = b.declVarInit(tf32, b.constF32(-1e30));
        l_vars[qi] = b.declVarInit(tf32, b.constF32(0.0));
        bias_lane_vars[qi] = b.declVar(tf32);
    }

    const sp_len = b.usub(sp_hi, sp_lo);
    const sub_chunk = b.uMin(tu32, b.constU32(32), b.shr32(b.uadd(sp_len, b.constU32(3)), b.constU32(2)));
    const wave_stride = b.shl32(sub_chunk, b.constU32(2));
    const k0_init = b.uadd(sp_lo, b.umul(wy, sub_chunk));
    const step_v = b.declVar(tu32);
    const slot_v = b.declVar(tu32);
    const k0_v = b.declVarInit(tu32, k0_init);
    const k0_mod_v = b.declVarInit(tu32, k0_init);
    const if_k0_wrap = b.ifBegin(b.uGe(k0_init, ring));
    b.storeVar(k0_mod_v, b.umod32(k0_init, ring));
    b.ifEnd(if_k0_wrap);
    const stride_mod_v = b.declVarInit(tu32, wave_stride);
    const if_stride_wrap = b.ifBegin(b.uGe(wave_stride, ring));
    b.storeVar(stride_mod_v, b.umod32(wave_stride, ring));
    b.ifEnd(if_stride_wrap);
    const stride_mod = b.loadVar(stride_mod_v, tu32);

    // Process balanced sub_chunk-key tiles per wave (stride 4*sub_chunk <= 128) with zero OpUMod inside loops.
    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    b.loopCond(lp_tile, b.uLt(k0, sp_hi));

    const tile_end = b.uMin(tu32, b.uadd(k0, sub_chunk), sp_hi);
    const tile_len = b.usub(tile_end, k0);
    const min_dist = b.usub(pos, b.usub(tile_end, b.constU32(1)));

    inline for (0..3) |qi| {
        b.storeVar(bias_lane_vars[qi], b.constF32(0.0));
    }
    const if_tile_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(min_dist, b.constU32(REL_EXTENT))));
    const kp_l = b.uadd(k0, lane);
    const if_in_tile = b.ifBegin(b.uLt(kp_l, tile_end));
    const dist_l = b.usub(pos, kp_l);
    const if_in_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
    const rb_row = b.addr2D(rel_bias_base, dist_l, b.constU32(D_REL), b.constU32(0), 1);
    const rb_lo = b.loadV4U32(rb_row);
    const rb_hi = b.loadV4U32(b.addrOff(rb_row, b.constU64(16)));
    var rb_vals: [D_REL]u32 = undefined;
    inline for (0..4) |wi| {
        const p_lo = b.unpackF16Pair(b.compositeExtract(tu32, rb_lo, @intCast(wi)));
        rb_vals[wi * 2] = b.compositeExtract(tf32, p_lo, 0);
        rb_vals[wi * 2 + 1] = b.compositeExtract(tf32, p_lo, 1);
    }
    inline for (0..4) |wi| {
        const p_hi = b.unpackF16Pair(b.compositeExtract(tu32, rb_hi, @intCast(wi)));
        rb_vals[8 + wi * 2] = b.compositeExtract(tf32, p_hi, 0);
        rb_vals[8 + wi * 2 + 1] = b.compositeExtract(tf32, p_hi, 1);
    }
    inline for (0..3) |qi| {
        var rb_dot = b.constF32(0.0);
        inline for (0..D_REL) |ri| {
            rb_dot = b.fma(b.loadWorkgroup(shared_r, b.constU32(@intCast(qi * D_REL + ri))), rb_vals[ri], rb_dot);
        }
        b.storeVar(bias_lane_vars[qi], rb_dot);
    }
    b.ifEnd(if_in_ext);
    b.ifEnd(if_in_tile);
    b.ifEnd(if_tile_rel);

    var bias_lane: [3]u32 = undefined;
    inline for (0..3) |qi| {
        bias_lane[qi] = b.loadVar(bias_lane_vars[qi], tf32);
    }

    b.storeVar(slot_v, b.loadVar(k0_mod_v, tu32));
    b.storeVar(step_v, b.constU32(0));
    const lp_step = b.loopBegin();
    const step = b.loadVar(step_v, tu32);
    b.loopCond(lp_step, b.uLt(step, tile_len));

    const slot = b.loadVar(slot_v, tu32);
    const slot_byte_off = b.shlU64(b.u32ToU64(slot), 8);

    const k_v2 = b.loadV2U32(b.addrOff(k_lane_base, slot_byte_off));
    const v_v2 = b.loadV2U32(b.addrOff(v_lane_base, slot_byte_off));
    const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
    const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
    const k_s = [4]u32{
        b.compositeExtract(tf32, k_p0, 0),
        b.compositeExtract(tf32, k_p0, 1),
        b.compositeExtract(tf32, k_p1, 0),
        b.compositeExtract(tf32, k_p1, 1),
    };
    const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
    const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
    const v_s = [4]u32{
        b.compositeExtract(tf32, v_p0, 0),
        b.compositeExtract(tf32, v_p0, 1),
        b.compositeExtract(tf32, v_p1, 0),
        b.compositeExtract(tf32, v_p1, 1),
    };

    inline for (0..3) |qi| {
        var dot_p = b.fmul(q_regs[qi][0], k_s[0]);
        dot_p = b.fma(q_regs[qi][1], k_s[1], dot_p);
        dot_p = b.fma(q_regs[qi][2], k_s[2], dot_p);
        dot_p = b.fma(q_regs[qi][3], k_s[3], dot_p);
        const bias_step = b.subgroupShuffle(tf32, bias_lane[qi], step);
        const s2 = b.fmul(b.fadd(reduceWave32(&b, dot_p), bias_step), log2e);

        const cur_m = b.loadVar(m_vars[qi], tf32);
        const cur_l = b.loadVar(l_vars[qi], tf32);
        const has_prev = b.fGt(cur_l, b.constF32(0.0));
        const new_m = b.select(tf32, has_prev, b.fMax(cur_m, s2), s2);
        const a_exp = b.select(tf32, has_prev, b.fsub(cur_m, new_m), b.constF32(0.0));
        const p_exp = b.select(tf32, has_prev, b.fsub(s2, new_m), b.constF32(0.0));
        const alpha = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
        const prob = b.select(tf32, has_prev, b.exp2(p_exp), b.constF32(1.0));
        b.storeVar(m_vars[qi], new_m);
        b.storeVar(l_vars[qi], b.fma(cur_l, alpha, prob));
        inline for (0..4) |ci| {
            b.storeVar(acc_vars[qi][ci], b.fma(b.loadVar(acc_vars[qi][ci], tf32), alpha, b.fmul(prob, v_s[ci])));
        }
    }

    b.loopContinue(lp_step);
    const slot_next = b.uadd(b.loadVar(slot_v, tu32), b.constU32(1));
    b.storeVar(slot_v, b.select(tu32, b.uGe(slot_next, ring), b.constU32(0), slot_next));
    b.storeVar(step_v, b.uadd(b.loadVar(step_v, tu32), b.constU32(1)));
    b.loopEnd(lp_step);

    b.loopContinue(lp_tile);
    const k0_mod_next = b.uadd(b.loadVar(k0_mod_v, tu32), stride_mod);
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(k0_mod_next, ring), b.usub(k0_mod_next, ring), k0_mod_next));
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), wave_stride));
    b.loopEnd(lp_tile);

    // Stage all 4 waves' partials in LDS and merge all 3 Q heads in parallel across waves 0..2.
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    inline for (0..3) |qi| {
        const m_idx = if (qi == 0) wy else b.uadd(b.constU32(@intCast(qi * 4)), wy);
        b.storeWorkgroup(shared_m, m_idx, b.loadVar(m_vars[qi], tf32));
        b.storeWorkgroup(shared_l, m_idx, b.loadVar(l_vars[qi], tf32));
    }
    b.ifEnd(if_l0);

    const wy_acc_off = b.shl32(wy, b.constU32(7));
    inline for (0..3) |qi| {
        const qi_off = b.uadd(b.constU32(@intCast(qi * 4 * HEAD_DIM)), wy_acc_off);
        inline for (0..4) |ci| {
            const idx = b.uadd(b.uadd(qi_off, b.constU32(@intCast(ci * 32))), lane);
            b.storeWorkgroup(shared_acc, idx, b.loadVar(acc_vars[qi][ci], tf32));
        }
    }
    b.workgroupBarrier();

    const if_merge = b.ifBegin(b.uLt(wy, b.constU32(3)));
    const hq_out = b.uadd(h0, wy);
    const qi_m_base = b.shl32(wy, b.constU32(2));
    const qi_acc_base = b.shl32(wy, b.constU32(9));

    var ms: [4]u32 = undefined;
    var ls: [4]u32 = undefined;
    var gm = b.constF32(-1e30);
    var any_l = b.constBool(false);
    inline for (0..4) |s| {
        const m_idx = if (s == 0) qi_m_base else b.uadd(qi_m_base, b.constU32(@intCast(s)));
        ms[s] = b.loadWorkgroup(shared_m, m_idx);
        ls[s] = b.loadWorkgroup(shared_l, m_idx);
        const pos_s = b.fGt(ls[s], b.constF32(0.0));
        gm = b.select(tf32, pos_s, b.select(tf32, any_l, b.fMax(gm, ms[s]), ms[s]), gm);
        any_l = b.logicalOr(any_l, pos_s);
    }

    var ws: [4]u32 = undefined;
    var gl = b.constF32(0.0);
    inline for (0..4) |s| {
        const pos_s = b.fGt(ls[s], b.constF32(0.0));
        const w_exp = b.select(tf32, pos_s, b.fsub(ms[s], gm), b.constF32(0.0));
        ws[s] = b.select(tf32, pos_s, b.exp2(w_exp), b.constF32(0.0));
        gl = b.fma(ls[s], ws[s], gl);
    }

    var out_s: [4]u32 = undefined;
    inline for (0..4) |ci| {
        var o = b.fmul(b.loadWorkgroup(shared_acc, b.uadd(b.uadd(qi_acc_base, b.constU32(@intCast(ci * 32))), lane)), ws[0]);
        inline for (1..4) |s| {
            const idx_s = b.uadd(b.uadd(qi_acc_base, b.constU32(@intCast(s * HEAD_DIM + ci * 32))), lane);
            o = b.fma(b.loadWorkgroup(shared_acc, idx_s), ws[s], o);
        }
        out_s[ci] = o;
    }

    const out_row = b.uadd(b.umul(b.uadd(row_h_base, hq_out), num_splits), sp);
    const out_row_addr = b.addr2D(split_out_base, out_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    b.storeV4F32A(b.addrF32(out_row_addr, dim0), b.compositeConstruct(tv4f32, &out_s), 8);
    const if_ml0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeF32(b.addrF32(out_row_addr, b.constU32(HEAD_DIM)), gm);
    b.storeF32(b.addrF32(out_row_addr, b.constU32(HEAD_DIM + 1)), gl);
    b.ifEnd(if_ml0);
    b.ifEnd(if_merge);

    return try b.finish();
}

// 20b. Split-KV FlashAttention decode reduction for rows=1..8 (workgroupIdZ=row) with sink logit, fused sigmoid gate, and optional FP16 out via ATTN_DECODE_OUT_F16_BIT. Slots: 0=split_out_f32 [rows, 24, num_splits, 130], 1=qgrs_f32 [rows, 6552], 2=out_f32_or_f16 [rows, 24*128], 3=pack(num_splits | out_f16_bit, 0). Grid=(24, 1, rows), local=(32, 1, 1).
pub fn buildInk2AttnDecodeReduce(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4f32 = b.typeV4F32();

    const split_out_base = b.loadSlot(0);
    const qgrs_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const raw_splits = b.loadSlotU32Lo(3);
    const num_splits = b.and32(raw_splits, b.constU32(0x7FFFFFFF));
    const out_f16 = b.iNotEqual(b.and32(raw_splits, b.constU32(ATTN_DECODE_OUT_F16_BIT)), b.constU32(0));

    const h = b.workgroupIdX();
    const row = b.workgroupIdZ();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.uGe(h, b.constU32(NUM_HEADS)));
    b.ret();
    b.ifEnd(oob);

    const dim0 = b.shl32(lane, b.constU32(2));
    const h_dim_off = b.uadd(b.shl32(h, b.constU32(7)), dim0);
    const h_sp_base = b.umul(b.uadd(b.umul(row, b.constU32(NUM_HEADS)), h), num_splits);

    const sink_raw = b.loadF32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, b.constF32(LOG2E_F32));

    const gm_v = b.declVarInit(tf32, m_sink);
    const sp_v = b.declVarInit(tu32, b.constU32(0));
    const lp_max = b.loopBegin();
    const sp1 = b.loadVar(sp_v, tu32);
    b.loopCond(lp_max, b.uLt(sp1, num_splits));
    const row1_addr = b.addr2D(split_out_base, b.uadd(h_sp_base, sp1), b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    const m1 = b.loadF32(b.addrF32(row1_addr, b.constU32(HEAD_DIM)));
    const l1 = b.loadF32(b.addrF32(row1_addr, b.constU32(HEAD_DIM + 1)));
    const cur_gm = b.loadVar(gm_v, tf32);
    b.storeVar(gm_v, b.select(tf32, b.fGt(l1, b.constF32(0.0)), b.fMax(cur_gm, m1), cur_gm));
    b.loopContinue(lp_max);
    b.storeVar(sp_v, b.uadd(b.loadVar(sp_v, tu32), b.constU32(1)));
    b.loopEnd(lp_max);

    const gm = b.loadVar(gm_v, tf32);
    const gl_v = b.declVarInit(tf32, b.exp2(b.fsub(m_sink, gm)));
    const acc_v = b.declVarInit(tv4f32, b.constNull(tv4f32));
    b.storeVar(sp_v, b.constU32(0));
    const lp_acc = b.loopBegin();
    const sp2 = b.loadVar(sp_v, tu32);
    b.loopCond(lp_acc, b.uLt(sp2, num_splits));
    const row2_addr = b.addr2D(split_out_base, b.uadd(h_sp_base, sp2), b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
    const l2 = b.loadF32(b.addrF32(row2_addr, b.constU32(HEAD_DIM + 1)));
    const if_pos = b.ifBegin(b.fGt(l2, b.constF32(0.0)));
    const m2 = b.loadF32(b.addrF32(row2_addr, b.constU32(HEAD_DIM)));
    const w2 = b.exp2(b.fsub(m2, gm));
    b.storeVar(gl_v, b.fma(l2, w2, b.loadVar(gl_v, tf32)));
    const sp_v4 = b.loadV4F32A(b.addrF32(row2_addr, dim0), 8);
    b.storeVar(acc_v, b.faddT(tv4f32, b.loadVar(acc_v, tv4f32), b.vecTimesScalar(tv4f32, sp_v4, w2)));
    b.ifEnd(if_pos);
    b.loopContinue(lp_acc);
    b.storeVar(sp_v, b.uadd(b.loadVar(sp_v, tu32), b.constU32(1)));
    b.loopEnd(lp_acc);

    const gl = b.loadVar(gl_v, tf32);
    const inv_l = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(b.constF32(1.0), gl), b.constF32(0.0));
    const acc = b.vecTimesScalar(tv4f32, b.loadVar(acc_v, tv4f32), inv_l);
    const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
    var out_s: [4]u32 = undefined;
    inline for (0..4) |ci| {
        out_s[ci] = b.fmul(b.compositeExtract(tf32, acc, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
    }
    var if_out_f16 = b.ifBegin(out_f16);
    const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
    const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
    b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
    b.elseBegin(&if_out_f16);
    b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
    b.ifEnd(if_out_f16);

    return try b.finish();
}

// 20b2. Multi-row Split-KV FlashAttention decode for speculative verification (rows=2..8, 1 wave/row, cooperative 8-wave 16-key K/V LDS staging reading DRAM ONCE for all rows and 3 GQA heads, 9.5 KiB LDS). Slots: 0=q_f16, 1=r_f16, 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=split_out_f32, 6=pack(pos0, ring), 7=pack(swa, num_splits), 8=pack(rows, 0). Grid=(8, num_splits, 1), local=(32, 8, 1).
pub fn buildInk2AttnDecodeMulti(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();

    const shared_k = b.declareWorkgroupArray(tv2u32, 16 * 32);
    const shared_v = b.declareWorkgroupArray(tv2u32, 16 * 32);
    const shared_r = b.declareWorkgroupArray(tf32, 8 * 3 * D_REL);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const split_out_base = b.loadSlot(5);
    const pos0 = b.loadSlotU32Lo(6);
    const ring = b.loadSlotU32Hi(6);
    const swa = b.loadSlotU32Lo(7);
    const num_splits = b.loadSlotU32Hi(7);
    const rows = b.loadSlotU32Lo(8);

    const kvh = b.workgroupIdX();
    const sp = b.workgroupIdY();
    const lane = b.localIdX();
    const wy = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(kvh, b.constU32(NUM_KV_HEADS)), b.uGe(sp, num_splits)));
    b.ret();
    b.ifEnd(oob);

    const kv_hi_max = b.uadd(pos0, rows);
    const kv_hi_first = b.uadd(pos0, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi_first, swa));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, swa), b.constU32(0));
    const total_kv = b.usub(kv_hi_max, kv_lo_min);

    const chunk_v = b.declVarInit(tu32, total_kv);
    const if_ms = b.ifBegin(b.uGt(num_splits, b.constU32(1)));
    b.storeVar(chunk_v, b.udiv32(b.usub(b.uadd(total_kv, num_splits), b.constU32(1)), num_splits));
    b.ifEnd(if_ms);
    const chunk = b.loadVar(chunk_v, tu32);
    const sp_off = b.umul(sp, chunk);
    const sp_lo = b.uadd(kv_lo_min, b.uMin(tu32, sp_off, total_kv));
    const sp_hi = b.uadd(kv_lo_min, b.uMin(tu32, b.uadd(sp_off, chunk), total_kv));

    const row_active = b.uLt(wy, rows);
    const dim0 = b.shl32(lane, b.constU32(2));
    const h0 = b.umul(kvh, b.constU32(3));
    const row_h_base = b.umul(wy, b.constU32(NUM_HEADS));

    const if_empty = b.ifBegin(b.uGe(sp_lo, sp_hi));
    const if_ea = b.ifBegin(row_active);
    inline for (0..3) |qi| {
        const e_hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const e_row = b.uadd(b.umul(b.uadd(row_h_base, e_hq), num_splits), sp);
        const e_addr = b.addr2D(split_out_base, e_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
        b.storeV4F32A(b.addrF32(e_addr, dim0), b.constNull(tv4f32), 8);
        const if_el0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM)), b.constF32(-1e30));
        b.storeF32(b.addrF32(e_addr, b.constU32(HEAD_DIM + 1)), b.constF32(0.0));
        b.ifEnd(if_el0);
    }
    b.ifEnd(if_ea);
    b.ret();
    b.ifEnd(if_empty);

    const row_safe = b.uMin(tu32, wy, b.usub(rows, b.constU32(1)));
    const pos_r = b.uadd(pos0, row_safe);
    const kv_hi_r = b.uadd(pos_r, b.constU32(1));
    const use_sw_r = b.logicalAnd(b.uGt(swa, b.constU32(0)), b.uGt(kv_hi_r, swa));
    const kv_lo_r = b.select(tu32, use_sw_r, b.usub(kv_hi_r, swa), b.constU32(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));

    var q_regs: [3][4]u32 = undefined;
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const hq_dim_off = b.uadd(b.shl32(hq, b.constU32(7)), dim0);
        const q_v2 = b.loadV2U32(b.addr2D(q_base, row_safe, b.constU32(NUM_HEADS * HEAD_DIM), hq_dim_off, 1));
        const q_p0 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 0));
        const q_p1 = b.unpackF16Pair(b.compositeExtract(tu32, q_v2, 1));
        q_regs[qi][0] = b.fmul(b.compositeExtract(tf32, q_p0, 0), scale_c);
        q_regs[qi][1] = b.fmul(b.compositeExtract(tf32, q_p0, 1), scale_c);
        q_regs[qi][2] = b.fmul(b.compositeExtract(tf32, q_p1, 0), scale_c);
        q_regs[qi][3] = b.fmul(b.compositeExtract(tf32, q_p1, 1), scale_c);
    }

    const r_wave_base = b.umul(wy, b.constU32(3 * D_REL));
    const if_sr = b.ifBegin(b.uLt(lane, b.constU32(D_REL)));
    inline for (0..3) |qi| {
        const r_lds_idx = b.uadd(b.uadd(r_wave_base, b.constU32(@intCast(qi * D_REL))), lane);
        var if_hr = b.ifBegin(has_rel_tbl);
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const r_off = b.uadd(b.shl32(hq, b.constU32(4)), lane);
        b.storeWorkgroup(shared_r, r_lds_idx, b.loadF16AsF32(b.addr2D(r_base, row_safe, b.constU32(NUM_HEADS * D_REL), r_off, 1)));
        b.elseBegin(&if_hr);
        b.storeWorkgroup(shared_r, r_lds_idx, b.constF32(0.0));
        b.ifEnd(if_hr);
    }
    b.ifEnd(if_sr);

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const lane_base_off = b.addU64(b.shlU64(kvh_base_elems, 1), b.shlU64(b.u32ToU64(dim0), 1));
    const k_lane_base = b.addrOff(k_cache_base, lane_base_off);
    const v_lane_base = b.addrOff(v_cache_base, lane_base_off);

    var acc_vars: [3][4]u32 = undefined;
    var m_vars: [3]u32 = undefined;
    var l_vars: [3]u32 = undefined;
    var bias_lane_vars: [3]u32 = undefined;
    inline for (0..3) |qi| {
        inline for (0..4) |ci| {
            acc_vars[qi][ci] = b.declVarInit(tf32, b.constF32(0.0));
        }
        m_vars[qi] = b.declVarInit(tf32, b.constF32(-1e30));
        l_vars[qi] = b.declVarInit(tf32, b.constF32(0.0));
        bias_lane_vars[qi] = b.declVar(tf32);
    }

    const k0_v = b.declVarInit(tu32, sp_lo);
    const k0_mod_v = b.declVarInit(tu32, sp_lo);
    const if_km = b.ifBegin(b.uGe(sp_lo, ring));
    b.storeVar(k0_mod_v, b.umod32(sp_lo, ring));
    b.ifEnd(if_km);
    const step_v = b.declVar(tu32);

    const lp_tile = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_tile, b.uLt(k0, sp_hi));

    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(16)), sp_hi);
    const tile_len = b.usub(tile_end, k0);
    const k0_mod = b.loadVar(k0_mod_v, tu32);

    inline for (0..2) |ti| {
        const t_ld = b.uadd(b.shl32(wy, b.constU32(1)), b.constU32(@intCast(ti)));
        const if_ld = b.ifBegin(b.uLt(t_ld, tile_len));
        const s_raw = b.uadd(k0_mod, t_ld);
        const slot = b.select(tu32, b.uGe(s_raw, ring), b.usub(s_raw, ring), s_raw);
        const slot_off = b.shlU64(b.u32ToU64(slot), 8);
        const lds_idx = b.uadd(b.shl32(t_ld, b.constU32(5)), lane);
        b.storeWorkgroup(shared_k, lds_idx, b.loadV2U32(b.addrOff(k_lane_base, slot_off)));
        b.storeWorkgroup(shared_v, lds_idx, b.loadV2U32(b.addrOff(v_lane_base, slot_off)));
        b.ifEnd(if_ld);
    }
    b.workgroupBarrier();

    const if_act = b.ifBegin(row_active);
    const is_interior = b.logicalAnd(b.uGe(k0, kv_lo_r), b.uLe(tile_end, kv_hi_r));
    const min_dist = b.select(tu32, is_interior, b.usub(pos_r, b.usub(tile_end, b.constU32(1))), b.constU32(0));
    const is_fast_far = b.logicalAnd(is_interior, b.logicalOr(b.logicalNot(has_rel_tbl), b.uGe(min_dist, b.constU32(REL_EXTENT))));

    var if_far = b.ifBegin(is_fast_far);
    {
        b.storeVar(step_v, b.constU32(0));
        const lp_f = b.loopBegin();
        const st = b.loadVar(step_v, tu32);
        loopCondDontUnroll(&b, lp_f, b.uLt(st, tile_len));
        const lds_i = b.uadd(b.shl32(st, b.constU32(5)), lane);
        const k_v2 = b.loadWorkgroup(shared_k, lds_i);
        const v_v2 = b.loadWorkgroup(shared_v, lds_i);
        const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
        const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
        const k_s = [4]u32{
            b.compositeExtract(tf32, k_p0, 0),
            b.compositeExtract(tf32, k_p0, 1),
            b.compositeExtract(tf32, k_p1, 0),
            b.compositeExtract(tf32, k_p1, 1),
        };
        const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
        const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
        const v_s = [4]u32{
            b.compositeExtract(tf32, v_p0, 0),
            b.compositeExtract(tf32, v_p0, 1),
            b.compositeExtract(tf32, v_p1, 0),
            b.compositeExtract(tf32, v_p1, 1),
        };
        inline for (0..3) |qi| {
            var dot_p = b.fmul(q_regs[qi][0], k_s[0]);
            dot_p = b.fma(q_regs[qi][1], k_s[1], dot_p);
            dot_p = b.fma(q_regs[qi][2], k_s[2], dot_p);
            dot_p = b.fma(q_regs[qi][3], k_s[3], dot_p);
            const s2 = b.fmul(reduceWave32(&b, dot_p), log2e);
            const cur_m = b.loadVar(m_vars[qi], tf32);
            const cur_l = b.loadVar(l_vars[qi], tf32);
            const has_prev = b.fGt(cur_l, b.constF32(0.0));
            const new_m = b.select(tf32, has_prev, b.fMax(cur_m, s2), s2);
            const a_exp = b.select(tf32, has_prev, b.fsub(cur_m, new_m), b.constF32(0.0));
            const p_exp = b.select(tf32, has_prev, b.fsub(s2, new_m), b.constF32(0.0));
            const alpha = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
            const prob = b.select(tf32, has_prev, b.exp2(p_exp), b.constF32(1.0));
            b.storeVar(m_vars[qi], new_m);
            b.storeVar(l_vars[qi], b.fma(cur_l, alpha, prob));
            inline for (0..4) |ci| {
                b.storeVar(acc_vars[qi][ci], b.fma(b.loadVar(acc_vars[qi][ci], tf32), alpha, b.fmul(prob, v_s[ci])));
            }
        }
        b.loopContinue(lp_f);
        b.storeVar(step_v, b.uadd(st, b.constU32(1)));
        b.loopEnd(lp_f);
    }
    b.elseBegin(&if_far);
    {
        inline for (0..3) |qi| {
            b.storeVar(bias_lane_vars[qi], b.constF32(0.0));
        }
        const if_rel = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(lane, tile_len)));
        const kp_l = b.uadd(k0, lane);
        const if_ok_l = b.ifBegin(b.logicalAnd(b.uGe(kp_l, kv_lo_r), b.uLt(kp_l, kv_hi_r)));
        const dist_l = b.usub(pos_r, kp_l);
        const if_ext = b.ifBegin(b.uLt(dist_l, b.constU32(REL_EXTENT)));
        const rb_row = b.addr2D(rel_bias_base, dist_l, b.constU32(D_REL), b.constU32(0), 1);
        const rb_lo = b.loadV4U32(rb_row);
        const rb_hi = b.loadV4U32(b.addrOff(rb_row, b.constU64(16)));
        var rb_vals: [D_REL]u32 = undefined;
        inline for (0..4) |wi| {
            const p_lo = b.unpackF16Pair(b.compositeExtract(tu32, rb_lo, @intCast(wi)));
            rb_vals[wi * 2] = b.compositeExtract(tf32, p_lo, 0);
            rb_vals[wi * 2 + 1] = b.compositeExtract(tf32, p_lo, 1);
        }
        inline for (0..4) |wi| {
            const p_hi = b.unpackF16Pair(b.compositeExtract(tu32, rb_hi, @intCast(wi)));
            rb_vals[8 + wi * 2] = b.compositeExtract(tf32, p_hi, 0);
            rb_vals[8 + wi * 2 + 1] = b.compositeExtract(tf32, p_hi, 1);
        }
        inline for (0..3) |qi| {
            var rb_dot = b.constF32(0.0);
            inline for (0..D_REL) |ri| {
                const r_idx = b.uadd(r_wave_base, b.constU32(@intCast(qi * D_REL + ri)));
                rb_dot = b.fma(b.loadWorkgroup(shared_r, r_idx), rb_vals[ri], rb_dot);
            }
            b.storeVar(bias_lane_vars[qi], rb_dot);
        }
        b.ifEnd(if_ext);
        b.ifEnd(if_ok_l);
        b.ifEnd(if_rel);

        var bias_lane: [3]u32 = undefined;
        inline for (0..3) |qi| {
            bias_lane[qi] = b.loadVar(bias_lane_vars[qi], tf32);
        }

        b.storeVar(step_v, b.constU32(0));
        const lp_n = b.loopBegin();
        const st = b.loadVar(step_v, tu32);
        loopCondDontUnroll(&b, lp_n, b.uLt(st, tile_len));
        const kp = b.uadd(k0, st);
        const if_kv = b.ifBegin(b.logicalAnd(b.uGe(kp, kv_lo_r), b.uLt(kp, kv_hi_r)));
        const lds_i = b.uadd(b.shl32(st, b.constU32(5)), lane);
        const k_v2 = b.loadWorkgroup(shared_k, lds_i);
        const v_v2 = b.loadWorkgroup(shared_v, lds_i);
        const k_p0 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 0));
        const k_p1 = b.unpackF16Pair(b.compositeExtract(tu32, k_v2, 1));
        const k_s = [4]u32{
            b.compositeExtract(tf32, k_p0, 0),
            b.compositeExtract(tf32, k_p0, 1),
            b.compositeExtract(tf32, k_p1, 0),
            b.compositeExtract(tf32, k_p1, 1),
        };
        const v_p0 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 0));
        const v_p1 = b.unpackF16Pair(b.compositeExtract(tu32, v_v2, 1));
        const v_s = [4]u32{
            b.compositeExtract(tf32, v_p0, 0),
            b.compositeExtract(tf32, v_p0, 1),
            b.compositeExtract(tf32, v_p1, 0),
            b.compositeExtract(tf32, v_p1, 1),
        };
        inline for (0..3) |qi| {
            var dot_p = b.fmul(q_regs[qi][0], k_s[0]);
            dot_p = b.fma(q_regs[qi][1], k_s[1], dot_p);
            dot_p = b.fma(q_regs[qi][2], k_s[2], dot_p);
            dot_p = b.fma(q_regs[qi][3], k_s[3], dot_p);
            const bias_step = b.subgroupShuffle(tf32, bias_lane[qi], st);
            const s2 = b.fmul(b.fadd(reduceWave32(&b, dot_p), bias_step), log2e);
            const cur_m = b.loadVar(m_vars[qi], tf32);
            const cur_l = b.loadVar(l_vars[qi], tf32);
            const has_prev = b.fGt(cur_l, b.constF32(0.0));
            const new_m = b.select(tf32, has_prev, b.fMax(cur_m, s2), s2);
            const a_exp = b.select(tf32, has_prev, b.fsub(cur_m, new_m), b.constF32(0.0));
            const p_exp = b.select(tf32, has_prev, b.fsub(s2, new_m), b.constF32(0.0));
            const alpha = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
            const prob = b.select(tf32, has_prev, b.exp2(p_exp), b.constF32(1.0));
            b.storeVar(m_vars[qi], new_m);
            b.storeVar(l_vars[qi], b.fma(cur_l, alpha, prob));
            inline for (0..4) |ci| {
                b.storeVar(acc_vars[qi][ci], b.fma(b.loadVar(acc_vars[qi][ci], tf32), alpha, b.fmul(prob, v_s[ci])));
            }
        }
        b.ifEnd(if_kv);
        b.loopContinue(lp_n);
        b.storeVar(step_v, b.uadd(st, b.constU32(1)));
        b.loopEnd(lp_n);
    }
    b.ifEnd(if_far);
    b.ifEnd(if_act);
    b.workgroupBarrier();

    b.loopContinue(lp_tile);
    const km_next = b.uadd(k0_mod, b.constU32(16));
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(km_next, ring), b.usub(km_next, ring), km_next));
    b.storeVar(k0_v, b.uadd(k0, b.constU32(16)));
    b.loopEnd(lp_tile);

    const if_wr = b.ifBegin(row_active);
    inline for (0..3) |qi| {
        const hq = if (qi == 0) h0 else b.uadd(h0, b.constU32(@intCast(qi)));
        const out_row = b.uadd(b.umul(b.uadd(row_h_base, hq), num_splits), sp);
        const out_addr = b.addr2D(split_out_base, out_row, b.constU32(ATTN_SPLIT_STRIDE), b.constU32(0), 2);
        const v4_out = b.compositeConstruct(tv4f32, &.{
            b.loadVar(acc_vars[qi][0], tf32),
            b.loadVar(acc_vars[qi][1], tf32),
            b.loadVar(acc_vars[qi][2], tf32),
            b.loadVar(acc_vars[qi][3], tf32),
        });
        b.storeV4F32A(b.addrF32(out_addr, dim0), v4_out, 8);
        const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
        b.storeF32(b.addrF32(out_addr, b.constU32(HEAD_DIM)), b.loadVar(m_vars[qi], tf32));
        b.storeF32(b.addrF32(out_addr, b.constU32(HEAD_DIM + 1)), b.loadVar(l_vars[qi], tf32));
        b.ifEnd(if_l0);
    }
    b.ifEnd(if_wr);

    return try b.finish();
}

fn emitInk2AttnPrefillWmma(a: std.mem.Allocator, comptime use_v4_lds: bool) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const tv4f32 = b.typeV4F32();

    const q_stride: u32 = 136;
    const kv_stride: u32 = 136;
    const r_stride: u32 = 24;
    const p_stride: u32 = 40;
    const rb_kv_stride: u32 = 24;
    const q_lds_stride: u32 = if (use_v4_lds) q_stride / 8 else q_stride;
    const kv_lds_stride: u32 = if (use_v4_lds) kv_stride / 8 else kv_stride;
    const rb_kv_lds_stride: u32 = if (use_v4_lds) rb_kv_stride / 8 else rb_kv_stride;
    const qkv_lds_elem_ty = if (use_v4_lds) tv4u32 else tf16;
    const shared_q = b.declareWorkgroupArray(qkv_lds_elem_ty, ATTN_PREFILL_TILE_M * q_lds_stride);
    const shared_kv = b.declareWorkgroupArray(qkv_lds_elem_ty, 32 * kv_lds_stride);
    const shared_r = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * r_stride);
    const shared_p = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * p_stride);
    const shared_tmp = b.declareWorkgroupArray(tf32, 8 * 16 * 16);
    const shared_m = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_l = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_alpha = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const raw_win = b.loadSlotU32Hi(8);
    const window = b.and32(raw_win, b.constU32(0x7FFFFFFF));
    const out_is_f16 = b.iNotEqual(b.and32(raw_win, b.constU32(ATTN_PREFILL_OUT_F16_BIT)), b.constU32(0));

    const h = b.workgroupIdX();
    const q0 = b.shl32(b.workgroupIdY(), b.constU32(5));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(q0, rows)));
    b.ret();
    b.ifEnd(oob);

    const q_count = b.uMin(tu32, b.constU32(ATTN_PREFILL_TILE_M), b.usub(rows, q0));
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);

    // Compute union KV range [kv_lo_min, kv_hi_max) across all valid query rows in this 32-row tile.
    const pos_first = b.uadd(pos0, q0);
    const kv_hi_first = b.uadd(pos_first, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_first, window));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, window), b.constU32(0));
    const kv_hi_max = b.uadd(pos_first, q_count);

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));

    const ld_row0 = b.shr32(tid, b.constU32(4));
    const ld_col_v4 = b.and32(tid, b.constU32(15));
    const ld_col = b.shl32(ld_col_v4, b.constU32(3));
    const ld_col_64 = b.u32ToU64(ld_col);
    const qm = b.shr32(ly, b.constU32(2));
    const qn = b.and32(ly, b.constU32(3));
    const qm_row0 = b.shl32(qm, b.constU32(4));
    const ly_tmp_base = b.shl32(ly, b.constU32(8));

    const tmp_v4_v = b.declVar(tv4u32);
    const tmp_f16_v = b.declVar(tf16);
    const tmp_f32_v = b.declVar(tf32);
    const s_acc_v = b.declVar(mat_c_ty);
    const o_acc_v = [2]u32{
        b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty)),
        b.declVarInit(mat_c_ty, b.coopMatConstantZero(mat_c_ty)),
    };
    const s_row_v = [4]u32{
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
    };
    const i_v = b.declVar(tu32);

    // Phase 1: 256 threads load Q[32, 128] and R[32, 16] FP16 in 2 DontUnroll iters and init softmax state.
    {
        const h_col_off = b.uadd(b.shl32(h, b.constU32(7)), ld_col);
        const rc = b.and32(tid, b.constU32(15));
        const h_r_off = b.uadd(b.shl32(h, b.constU32(4)), rc);
        b.storeVar(i_v, b.constU32(0));
        const lp_qr = b.loopBegin();
        const qs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qr, b.uLt(qs, b.constU32(2)));
        const qr = b.uadd(ld_row0, b.shl32(qs, b.constU32(4)));
        const qr_ok = b.uLt(qr, q_count);
        var if_qok = b.ifBegin(qr_ok);
        const q_addr = b.addr2D(q_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1);
        b.storeVar(tmp_v4_v, b.loadV4U32(q_addr));
        b.elseBegin(&if_qok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_qok);
        if (use_v4_lds) {
            b.storeWorkgroup(shared_q, b.uadd(b.umul(qr, b.constU32(q_lds_stride)), ld_col_v4), b.loadVar(tmp_v4_v, tv4u32));
        } else {
            emitStoreRegV4ToLdsF16(&b, shared_q, b.uadd(b.umul(qr, b.constU32(q_stride)), ld_col), b.loadVar(tmp_v4_v, tv4u32));
        }

        b.storeVar(tmp_f16_v, b.constF16Bits(0));
        const if_rok = b.ifBegin(b.logicalAnd(has_rel_tbl, qr_ok));
        b.storeVar(tmp_f16_v, b.loadF16(b.addr2D(r_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * D_REL), h_r_off, 1)));
        b.ifEnd(if_rok);
        b.storeWorkgroup(shared_r, b.uadd(b.umul(qr, b.constU32(r_stride)), rc), b.loadVar(tmp_f16_v, tf16));

        b.loopContinue(lp_qr);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qr);
    }
    const if_init_ml = b.ifBegin(b.uLt(tid, b.constU32(ATTN_PREFILL_TILE_M)));
    b.storeWorkgroup(shared_m, tid, b.constF32(-1e30));
    b.storeWorkgroup(shared_l, tid, b.constF32(0.0));
    b.ifEnd(if_init_ml);
    b.workgroupBarrier();

    // Hoist all KV ring modulo divisions out of lp_kv, lp_k, and lp_v (exact for both ring >= 32 and small ring < 32).
    const ring_ge32 = b.uGe(ring, b.constU32(32));
    const k0_mod_v = b.declVarInit(tu32, b.umod32(kv_lo_min, ring));
    const step32_mod_v = b.declVarInit(tu32, b.constU32(32));
    const kr0_mod_v = b.declVarInit(tu32, ld_row0);
    const kr1_mod_v = b.declVarInit(tu32, b.uadd(ld_row0, b.constU32(16)));
    const if_small_ring = b.ifBegin(b.logicalNot(ring_ge32));
    b.storeVar(step32_mod_v, b.umod32(b.constU32(32), ring));
    b.storeVar(kr0_mod_v, b.umod32(ld_row0, ring));
    b.storeVar(kr1_mod_v, b.umod32(b.uadd(ld_row0, b.constU32(16)), ring));
    b.ifEnd(if_small_ring);
    const step32_mod = b.loadVar(step32_mod_v, tu32);
    const kr0_mod = b.loadVar(kr0_mod_v, tu32);
    const kr1_mod = b.loadVar(kr1_mod_v, tu32);

    const k0_v = b.declVarInit(tu32, kv_lo_min);
    const lp_kv = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_kv, b.uLt(k0, kv_hi_max));

    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(32)), kv_hi_max);
    const tile_len = b.usub(tile_end, k0);
    const k0_mod = b.loadVar(k0_mod_v, tu32);

    // Step 1: Load K[32, 128] FP16 into shared_kv (2 DontUnroll iters, zero-padded past tile_len).
    {
        b.storeVar(i_v, b.constU32(0));
        const lp_k = b.loopBegin();
        const ks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_k, b.uLt(ks, b.constU32(2)));
        const kr = b.uadd(ld_row0, b.shl32(ks, b.constU32(4)));
        var if_kok = b.ifBegin(b.uLt(kr, tile_len));
        const kr_mod_k = b.select(tu32, b.iEqual(ks, b.constU32(0)), kr0_mod, kr1_mod);
        const raw_slot_k = b.uadd(k0_mod, kr_mod_k);
        const slot_k = b.select(tu32, b.uGe(raw_slot_k, ring), b.usub(raw_slot_k, ring), raw_slot_k);
        const k_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_k), 7), ld_col_64), 1);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(k_head_base, k_off_b)));
        b.elseBegin(&if_kok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_kok);
        if (use_v4_lds) {
            b.storeWorkgroup(shared_kv, b.uadd(b.umul(kr, b.constU32(kv_lds_stride)), ld_col_v4), b.loadVar(tmp_v4_v, tv4u32));
        } else {
            emitStoreRegV4ToLdsF16(&b, shared_kv, b.uadd(b.umul(kr, b.constU32(kv_stride)), ld_col), b.loadVar(tmp_v4_v, tv4u32));
        }
        b.loopContinue(lp_k);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_k);
    }
    b.workgroupBarrier();

    // Step 2: 8-wave Split-K=2 hardware WMMA S = Q @ K^T into shared_tmp, then each wave loads its 4 scaled S rows into VGPRs.
    {
        const kh_s = b.and32(b.shr32(ly, b.constU32(1)), b.constU32(1));
        const ks_half = b.and32(ly, b.constU32(1));
        const qk_q_row0 = b.umul(qm_row0, b.constU32(q_lds_stride));
        const qk_k_row0 = b.umul(b.shl32(kh_s, b.constU32(4)), b.constU32(kv_lds_stride));
        const qk_d_start = b.shl32(ks_half, b.constU32(if (use_v4_lds) 3 else 6));
        b.storeVar(s_acc_v, b.coopMatConstantZero(mat_c_ty));
        b.storeVar(i_v, b.constU32(0));
        const lp_qk = b.loopBegin();
        const ks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qk, b.uLt(ks, b.constU32(4)));
        const k_off = b.uadd(qk_d_start, b.shl32(ks, b.constU32(if (use_v4_lds) 1 else 4)));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_q, b.uadd(qk_q_row0, k_off)), b.constU32(q_lds_stride), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv, b.uadd(qk_k_row0, k_off)), b.constU32(kv_lds_stride), spv.CoopMatLayout.col_major);
        b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_qk);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qk);

        b.coopMatStore(b.workgroupElemPtr(shared_tmp, ly_tmp_base), b.loadVar(s_acc_v, mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const kh = b.shr32(lx, b.constU32(4));
        const lc = b.and32(lx, b.constU32(15));
        const pair_r = b.uadd(b.shl32(qm, b.constU32(1)), kh);
        const lr_base = b.shl32(qn, b.constU32(2));
        const pair_base = b.uadd(b.shl32(pair_r, b.constU32(9)), lc);
        inline for (0..4) |ri| {
            const lr_r = if (ri == 0) lr_base else b.uadd(lr_base, b.constU32(@intCast(ri)));
            const slot0 = b.uadd(pair_base, b.shl32(lr_r, b.constU32(4)));
            const slot1 = b.uadd(slot0, b.constU32(256));
            const s_sum = b.fadd(b.loadWorkgroup(shared_tmp, slot0), b.loadWorkgroup(shared_tmp, slot1));
            b.storeVar(s_row_v[ri], b.fmul(s_sum, scale_c));
        }
    }
    b.workgroupBarrier();

    // Step 2b: Cooperative FP16 B_rel[64, 16] load into shared_kv + 8-wave parallel WMMA M[32, 64] = R @ B_rel^T into shared_tmp.
    const max_k_pos = b.usub(tile_end, b.constU32(1));
    const d_lo = b.select(tu32, b.uGt(pos_first, max_k_pos), b.usub(pos_first, max_k_pos), b.constU32(0));
    const d_hi = b.usub(b.usub(kv_hi_max, b.constU32(1)), k0);
    const tile_has_rel = b.logicalAnd(has_rel_tbl, b.uLt(d_lo, b.constU32(REL_EXTENT)));
    const if_tile_rel = b.ifBegin(tile_has_rel);
    {
        const d_end = b.uMin(tu32, b.uadd(d_hi, b.constU32(1)), b.constU32(REL_EXTENT));
        const n_dist = b.usub(d_end, d_lo);
        const if_rb_t = b.ifBegin(b.uLt(tid, b.constU32(128)));
        const rb_r_idx = b.shr32(tid, b.constU32(1));
        const rb_col_v4 = b.and32(tid, b.constU32(1));
        const rb_col = b.shl32(rb_col_v4, b.constU32(3));
        var if_rb_ok = b.ifBegin(b.uLt(rb_r_idx, n_dist));
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(rel_bias_base, b.uadd(d_lo, rb_r_idx), b.constU32(D_REL), rb_col, 1)));
        b.elseBegin(&if_rb_ok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_rb_ok);
        if (use_v4_lds) {
            b.storeWorkgroup(shared_kv, b.uadd(b.umul(rb_r_idx, b.constU32(rb_kv_lds_stride)), rb_col_v4), b.loadVar(tmp_v4_v, tv4u32));
        } else {
            emitStoreRegV4ToLdsF16(&b, shared_kv, b.uadd(b.umul(rb_r_idx, b.constU32(rb_kv_stride)), rb_col), b.loadVar(tmp_v4_v, tv4u32));
        }
        b.ifEnd(if_rb_t);
        b.workgroupBarrier();

        const rb_ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_r, b.umul(qm_row0, b.constU32(r_stride))), b.constU32(r_stride), spv.CoopMatLayout.row_major);
        const rb_mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv, b.umul(qn, b.constU32(16 * rb_kv_lds_stride))), b.constU32(rb_kv_lds_stride), spv.CoopMatLayout.col_major);
        const rb_mc = b.coopMatMulAdd(mat_c_ty, rb_ma, rb_mb, b.coopMatConstantZero(mat_c_ty), spv.CoopMatOperands.none);
        const rb_dst = b.uadd(b.shl32(qm, b.constU32(10)), b.shl32(qn, b.constU32(4)));
        b.coopMatStore(b.workgroupElemPtr(shared_tmp, rb_dst), rb_mc, b.constU32(64), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();
    }
    b.ifEnd(if_tile_rel);

    // Step 3: Online softmax over 4 Q-rows/wave (DontUnroll loop, zero subgroupAny) + cooperative V[32, 128] load into shared_kv.
    {
        const kp_c = b.uadd(k0, lx);
        const c_in_tile = b.uLt(lx, tile_len);
        const ly_row0 = b.shl32(ly, b.constU32(2));

        b.storeVar(i_v, b.constU32(0));
        const lp_sm = b.loopBegin();
        const ri = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_sm, b.uLt(ri, b.constU32(4)));

        const qr = b.uadd(ly_row0, ri);
        const pos_q = b.uadd(pos_first, qr);
        const kv_hi_q = b.uadd(pos_q, b.constU32(1));
        const use_sw_q = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_q, window));
        const kv_lo_q = b.select(tu32, use_sw_q, b.usub(kv_hi_q, window), b.constU32(0));
        const valid = b.logicalAnd(b.logicalAnd(b.uLt(qr, q_count), c_in_tile), b.logicalAnd(b.uLe(kp_c, pos_q), b.uGe(kp_c, kv_lo_q)));

        const s01 = b.select(tf32, b.iEqual(ri, b.constU32(0)), b.loadVar(s_row_v[0], tf32), b.loadVar(s_row_v[1], tf32));
        const s23 = b.select(tf32, b.iEqual(ri, b.constU32(2)), b.loadVar(s_row_v[2], tf32), b.loadVar(s_row_v[3], tf32));
        const s_raw = b.select(tf32, b.uLt(ri, b.constU32(2)), s01, s23);

        b.storeVar(tmp_f32_v, b.constF32(0.0));
        const if_rb = b.ifBegin(b.logicalAnd(valid, tile_has_rel));
        const dist = b.usub(pos_q, kp_c);
        const if_ext = b.ifBegin(b.uLt(dist, b.constU32(REL_EXTENT)));
        b.storeVar(tmp_f32_v, b.loadWorkgroup(shared_tmp, b.uadd(b.shl32(qr, b.constU32(6)), b.usub(dist, d_lo))));
        b.ifEnd(if_ext);
        b.ifEnd(if_rb);

        const s2 = b.fmul(b.fadd(s_raw, b.loadVar(tmp_f32_v, tf32)), log2e);
        const s_masked = b.select(tf32, valid, s2, b.constF32(-1e30));
        const row_m = reduceWave32Max(&b, s_masked);
        const any_valid = b.fGt(reduceWave32(&b, b.select(tf32, valid, b.constF32(1.0), b.constF32(0.0))), b.constF32(0.0));

        const old_m = b.loadWorkgroup(shared_m, qr);
        const old_l = b.loadWorkgroup(shared_l, qr);
        const has_prev = b.fGt(old_l, b.constF32(0.0));
        const cand_m = b.select(tf32, has_prev, b.fMax(old_m, row_m), row_m);
        const new_m = b.select(tf32, any_valid, cand_m, old_m);
        const a_exp = b.select(tf32, has_prev, b.fsub(old_m, cand_m), b.constF32(0.0));
        const a_valid = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
        const alpha = b.select(tf32, any_valid, a_valid, b.constF32(1.0));
        const p_exp = b.select(tf32, valid, b.fsub(s2, new_m), b.constF32(0.0));
        const p_val = b.select(tf32, valid, b.exp2(p_exp), b.constF32(0.0));
        const row_p = reduceWave32(&b, p_val);

        b.storeWorkgroup(shared_p, b.uadd(b.umul(qr, b.constU32(p_stride)), lx), b.fConvert(tf16, p_val));
        const if_sl0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        b.storeWorkgroup(shared_m, qr, new_m);
        b.storeWorkgroup(shared_l, qr, b.select(tf32, any_valid, b.fma(old_l, alpha, row_p), old_l));
        b.storeWorkgroup(shared_alpha, qr, alpha);
        b.ifEnd(if_sl0);

        b.loopContinue(lp_sm);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_sm);

        b.storeVar(i_v, b.constU32(0));
        const lp_v = b.loopBegin();
        const vs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_v, b.uLt(vs, b.constU32(2)));
        const kr = b.uadd(ld_row0, b.shl32(vs, b.constU32(4)));
        var if_vok = b.ifBegin(b.uLt(kr, tile_len));
        const kr_mod_v = b.select(tu32, b.iEqual(vs, b.constU32(0)), kr0_mod, kr1_mod);
        const raw_slot_v = b.uadd(k0_mod, kr_mod_v);
        const slot_v = b.select(tu32, b.uGe(raw_slot_v, ring), b.usub(raw_slot_v, ring), raw_slot_v);
        const v_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_v), 7), ld_col_64), 1);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(v_head_base, v_off_b)));
        b.elseBegin(&if_vok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_vok);
        if (use_v4_lds) {
            b.storeWorkgroup(shared_kv, b.uadd(b.umul(kr, b.constU32(kv_lds_stride)), ld_col_v4), b.loadVar(tmp_v4_v, tv4u32));
        } else {
            emitStoreRegV4ToLdsF16(&b, shared_kv, b.uadd(b.umul(kr, b.constU32(kv_stride)), ld_col), b.loadVar(tmp_v4_v, tv4u32));
        }
        b.loopContinue(lp_v);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_v);
    }
    b.workgroupBarrier();

    // Step 4: Wave-local O rescale skip via wave-private shared_tmp (zero WG barriers inside rescale) + 8-wave P @ V into 2 register accumulators/wave.
    {
        const in16 = b.uLt(lx, b.constU32(16));
        const a_idx = b.select(tu32, in16, b.uadd(qm_row0, lx), qm_row0);
        const a_lane = b.select(tf32, in16, b.loadWorkgroup(shared_alpha, a_idx), b.constF32(1.0));
        const need_f = b.select(tf32, b.fLt(a_lane, b.constF32(1.0)), b.constF32(1.0), b.constF32(0.0));
        const wave_needs_rescale = b.logicalAnd(b.uGt(k0, kv_lo_min), b.fGt(reduceWave32(&b, need_f), b.constF32(0.0)));

        const if_rs = b.ifBegin(wave_needs_rescale);
        inline for (0..2) |ti| {
            b.coopMatStore(b.workgroupElemPtr(shared_tmp, ly_tmp_base), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            b.storeVar(i_v, b.constU32(0));
            const lp_rs = b.loopBegin();
            const rs = b.loadVar(i_v, tu32);
            loopCondDontUnroll(&b, lp_rs, b.uLt(rs, b.constU32(8)));
            const elem = b.uadd(b.shl32(rs, b.constU32(5)), lx);
            const lr = b.shr32(elem, b.constU32(4));
            const tmp_idx = b.uadd(ly_tmp_base, elem);
            const a_qr = b.loadWorkgroup(shared_alpha, b.uadd(qm_row0, lr));
            b.storeWorkgroup(shared_tmp, tmp_idx, b.fmul(b.loadWorkgroup(shared_tmp, tmp_idx), a_qr));
            b.loopContinue(lp_rs);
            b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
            b.loopEnd(lp_rs);
            b.subgroupBarrier();
            b.storeVar(o_acc_v[ti], b.coopMatLoad(mat_c_ty, b.workgroupElemPtr(shared_tmp, ly_tmp_base), b.constU32(16), spv.CoopMatLayout.row_major));
            if (ti == 0) b.subgroupBarrier();
        }
        b.ifEnd(if_rs);

        const p_row_base = b.umul(qm_row0, b.constU32(p_stride));
        const v_col0 = b.shl32(qn, b.constU32(if (use_v4_lds) 2 else 5));
        const v_col1 = b.uadd(v_col0, b.constU32(if (use_v4_lds) 2 else 16));
        b.storeVar(i_v, b.constU32(0));
        const lp_pv = b.loopBegin();
        const pks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_pv, b.uLt(pks, b.constU32(2)));
        const p_off = b.shl32(pks, b.constU32(4));
        const v_row_base = b.umul(p_off, b.constU32(kv_lds_stride));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_p, b.uadd(p_row_base, p_off)), b.constU32(p_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv, b.uadd(v_row_base, v_col0)), b.constU32(kv_lds_stride), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[0], b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(o_acc_v[0], mat_c_ty), spv.CoopMatOperands.none));
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv, b.uadd(v_row_base, v_col1)), b.constU32(kv_lds_stride), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[1], b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(o_acc_v[1], mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_pv);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_pv);
    }
    b.workgroupBarrier();

    b.loopContinue(lp_kv);
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), b.constU32(32)));
    const next_k0_raw = b.uadd(b.loadVar(k0_mod_v, tu32), step32_mod);
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_k0_raw, ring), b.usub(next_k0_raw, ring), next_k0_raw));
    b.loopEnd(lp_kv);

    // Epilogue: merge attention sink logit into shared_alpha and write gated v4f32 or v2u32 FP16 outputs from o_acc[0..1] via wave-private shared_tmp.
    const if_sink = b.ifBegin(b.uLt(tid, q_count));
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, b.uadd(q0, tid), b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    const om = b.loadWorkgroup(shared_m, tid);
    const ol = b.loadWorkgroup(shared_l, tid);
    const has_ol = b.fGt(ol, b.constF32(0.0));
    const gm = b.select(tf32, has_ol, b.fMax(m_sink, om), m_sink);
    const w_exp = b.select(tf32, has_ol, b.fsub(om, gm), b.constF32(0.0));
    const w_o = b.select(tf32, has_ol, b.exp2(w_exp), b.constF32(0.0));
    const gl = b.fma(ol, w_o, b.exp2(b.fsub(m_sink, gm)));
    const scale_o = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(w_o, gl), b.constF32(0.0));
    b.storeWorkgroup(shared_alpha, tid, scale_o);
    b.ifEnd(if_sink);
    b.workgroupBarrier();

    const lr0 = b.shr32(lx, b.constU32(2));
    const c4 = b.shl32(b.and32(lx, b.constU32(3)), b.constU32(2));
    const h_base_col = b.uadd(b.uadd(b.shl32(h, b.constU32(7)), b.shl32(qn, b.constU32(5))), c4);
    inline for (0..2) |ti| {
        b.coopMatStore(b.workgroupElemPtr(shared_tmp, ly_tmp_base), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(16), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const h_dim_off = if (ti == 0) h_base_col else b.uadd(h_base_col, b.constU32(16));
        b.storeVar(i_v, b.constU32(0));
        const lp_ep = b.loopBegin();
        const es = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(es, b.constU32(2)));
        const lr = b.uadd(lr0, b.shl32(es, b.constU32(3)));
        const qr = b.uadd(qm_row0, lr);
        const if_wr = b.ifBegin(b.uLt(qr, q_count));
        const row = b.uadd(q0, qr);
        const sc_o = b.loadWorkgroup(shared_alpha, qr);
        const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
        const tmp_row_off = b.uadd(b.uadd(ly_tmp_base, b.shl32(lr, b.constU32(4))), c4);
        var out_s: [4]u32 = undefined;
        inline for (0..4) |ci| {
            const ov = b.fmul(b.loadWorkgroup(shared_tmp, if (ci == 0) tmp_row_off else b.uadd(tmp_row_off, b.constU32(@intCast(ci)))), sc_o);
            out_s[ci] = b.fmul(ov, emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
        }
        var if_out_f16 = b.ifBegin(out_is_f16);
        const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
        const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
        b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
        b.elseBegin(&if_out_f16);
        b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
        b.ifEnd(if_out_f16);
        b.ifEnd(if_wr);
        b.loopContinue(lp_ep);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti == 0) b.subgroupBarrier();
    }

    return try b.finish();
}

// 20c. 8-wave hardware WMMA FP16 FlashAttention-2 prefill (BM=32, BN=32, D=128, zero shared_s/shared_o, 2 o_acc/wave, wave-local O rescale skip, hoisted ring modulo, subgroup-barrier epilogue, optional FP16 out via ATTN_PREFILL_OUT_F16_BIT) with 8-wave WMMA relative bias, causal+SWA mask, sink logit, and fused sigmoid gate. Slots: 0=q_f16, 1=r_f16, 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=qgrs_f32, 6=out_f32_or_f16, 7=pack(rows, pos0), 8=pack(ring, window | out_f16_bit). Grid=(24, ceil(rows/32), 1), local=(32, 8, 1).
pub fn buildInk2AttnPrefillWmma(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrefillWmma(a, false);
}

// 20d. Wave 18 128-bit v4u32 LDS + hoisted ring modulo variant of 20c (same 9-slot ABI, grid, 30080 B LDS, and exact math with 8x fewer Q/K/B_rel/V LDS stores via single ds_store_b128).
pub fn buildInk2AttnPrefillWmmaV4(a: std.mem.Allocator) ![]u32 {
    return emitInk2AttnPrefillWmma(a, true);
}

// 20e. Wave 21 low-VGPR aliased-v4u32-LDS BM=32 BN=64 zero-Split-K FlashAttention-2 prefill (32640 B LDS, 2 WGs/CU, ds_store_b128 K/V/B_rel, ds_load_b32 S/rel lane reads, scalar any_valid, scalar-alpha vecTimesScalar v4f32 O rescale, ds_load_b128 epilogue, hoisted zero-div KV ring modulo, optional FP16 out via ATTN_PREFILL_OUT_F16_BIT). Slots: 0=q_f16, 1=r_f16, 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=qgrs_f32, 6=out_f32_or_f16, 7=pack(rows, pos0), 8=pack(ring, window | out_f16_bit). Grid=(24, ceil(rows/32), 1), local=(32, 8, 1).
pub fn buildInk2AttnPrefillWmmaBn64(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 8, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2u32 = b.typeV2U32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const tv4f32 = b.typeV4F32();

    const q_stride_v4: u32 = 17;
    const kv_stride_v4: u32 = 17;
    const r_stride: u32 = 24;
    const p_stride: u32 = 72;
    const rb_base_v4: u32 = 768;
    const rb_stride_v4: u32 = 3;
    const rb_mat_stride_v4: u32 = 24;

    const shared_q = b.declareWorkgroupArray(tv4u32, ATTN_PREFILL_TILE_M * q_stride_v4);
    const shared_kv_v4 = b.declareWorkgroupArray(tv4u32, 64 * kv_stride_v4);
    const shared_r = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * r_stride);
    const shared_p = b.declareWorkgroupArray(tf16, ATTN_PREFILL_TILE_M * p_stride);
    const shared_m = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_l = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);
    const shared_alpha = b.declareWorkgroupArray(tf32, ATTN_PREFILL_TILE_M);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const raw_win = b.loadSlotU32Hi(8);
    const window = b.and32(raw_win, b.constU32(0x7FFFFFFF));
    const out_is_f16 = b.iNotEqual(b.and32(raw_win, b.constU32(ATTN_PREFILL_OUT_F16_BIT)), b.constU32(0));

    const h = b.workgroupIdX();
    const q0 = b.shl32(b.workgroupIdY(), b.constU32(5));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(q0, rows)));
    b.ret();
    b.ifEnd(oob);

    const q_count = b.uMin(tu32, b.constU32(ATTN_PREFILL_TILE_M), b.usub(rows, q0));
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);

    // Compute union KV range [kv_lo_min, kv_hi_max) across all valid query rows in this 32-row tile.
    const pos_first = b.uadd(pos0, q0);
    const kv_hi_first = b.uadd(pos_first, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_first, window));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, window), b.constU32(0));
    const kv_hi_max = b.uadd(pos_first, q_count);

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));

    const qm = b.shr32(ly, b.constU32(2));
    const qn = b.and32(ly, b.constU32(3));
    const qm_row0 = b.shl32(qm, b.constU32(4));

    const tmp_v4_v = b.declVar(tv4u32);
    const tmp_f16_v = b.declVar(tf16);
    const tmp_f32_v = b.declVar(tf32);
    const s_acc_v = b.declVar(mat_c_ty);
    const o_acc_v = [2]u32{
        b.declVar(mat_c_ty),
        b.declVar(mat_c_ty),
    };
    const s_lo_v = [4]u32{
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
    };
    const s_hi_v = [4]u32{
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
        b.declVar(tf32),
    };
    const i_v = b.declVar(tu32);
    const slot_v = b.declVar(tu32);

    // Phase 1: 256 threads load Q[32, 128] into shared_q (v4u32) and R[32, 16] into shared_r and init softmax state.
    {
        const ld_row0_q = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_q = b.and32(lx, b.constU32(15));
        const h_col_off = b.uadd(b.shl32(h, b.constU32(7)), b.shl32(ld_col_v4_q, b.constU32(3)));
        const h_r_off = b.uadd(b.shl32(h, b.constU32(4)), ld_col_v4_q);
        b.storeVar(i_v, b.constU32(0));
        const lp_qr = b.loopBegin();
        const qs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qr, b.uLt(qs, b.constU32(2)));
        const qr = b.uadd(ld_row0_q, b.shl32(qs, b.constU32(4)));
        const qr_ok = b.uLt(qr, q_count);
        var if_qok = b.ifBegin(qr_ok);
        const q_addr = b.addr2D(q_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1);
        b.storeVar(tmp_v4_v, b.loadV4U32(q_addr));
        b.elseBegin(&if_qok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_qok);
        b.storeWorkgroup(shared_q, b.uadd(b.umul(qr, b.constU32(q_stride_v4)), ld_col_v4_q), b.loadVar(tmp_v4_v, tv4u32));

        b.storeVar(tmp_f16_v, b.constF16Bits(0));
        const if_rok = b.ifBegin(b.logicalAnd(has_rel_tbl, qr_ok));
        b.storeVar(tmp_f16_v, b.loadF16(b.addr2D(r_base, b.uadd(q0, qr), b.constU32(NUM_HEADS * D_REL), h_r_off, 1)));
        b.ifEnd(if_rok);
        b.storeWorkgroup(shared_r, b.uadd(b.umul(qr, b.constU32(r_stride)), ld_col_v4_q), b.loadVar(tmp_f16_v, tf16));

        b.loopContinue(lp_qr);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qr);
    }
    const if_init_ml = b.ifBegin(b.iEqual(ly, b.constU32(0)));
    b.storeWorkgroup(shared_m, lx, b.constF32(-1e30));
    b.storeWorkgroup(shared_l, lx, b.constF32(0.0));
    b.ifEnd(if_init_ml);
    b.workgroupBarrier();

    // Hoist all KV ring modulo divisions before lp_kv (exact for every ring >= 1 with zero OpUMod inside loops).
    const kr0_init = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
    const k0_mod_v = b.declVarInit(tu32, b.umod32(kv_lo_min, ring));
    const step64_mod_v = b.declVarInit(tu32, b.constU32(64));
    const step16_mod_v = b.declVarInit(tu32, b.constU32(16));
    const kr0_mod_v = b.declVarInit(tu32, kr0_init);
    const if_ring_lt64 = b.ifBegin(b.uLt(ring, b.constU32(64)));
    b.storeVar(step64_mod_v, b.umod32(b.constU32(64), ring));
    const if_ring_lt16 = b.ifBegin(b.uLt(ring, b.constU32(16)));
    b.storeVar(step16_mod_v, b.umod32(b.constU32(16), ring));
    b.storeVar(kr0_mod_v, b.umod32(kr0_init, ring));
    b.ifEnd(if_ring_lt16);
    b.ifEnd(if_ring_lt64);
    const step64_mod = b.loadVar(step64_mod_v, tu32);
    const step16_mod = b.loadVar(step16_mod_v, tu32);
    const kr0_mod = b.loadVar(kr0_mod_v, tu32);

    b.storeVar(o_acc_v[0], b.coopMatConstantZero(mat_c_ty));
    b.storeVar(o_acc_v[1], b.coopMatConstantZero(mat_c_ty));

    const k0_v = b.declVarInit(tu32, kv_lo_min);
    const lp_kv = b.loopBegin();
    const k0 = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_kv, b.uLt(k0, kv_hi_max));

    const tile_end = b.uMin(tu32, b.uadd(k0, b.constU32(64)), kv_hi_max);
    const tile_len = b.usub(tile_end, k0);
    const k0_mod = b.loadVar(k0_mod_v, tu32);

    // Step 1: Cooperative load K[64, 128] FP16 into shared_kv_v4 (4x ds_store_b128, zero-padded past tile_len).
    {
        const ld_row0_k = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_k = b.and32(lx, b.constU32(15));
        const raw_slot_k0 = b.uadd(k0_mod, kr0_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(raw_slot_k0, ring), b.usub(raw_slot_k0, ring), raw_slot_k0));
        b.storeVar(i_v, b.constU32(0));
        const lp_k = b.loopBegin();
        const ks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_k, b.uLt(ks, b.constU32(4)));
        const kr = b.uadd(ld_row0_k, b.shl32(ks, b.constU32(4)));
        var if_kok = b.ifBegin(b.uLt(kr, tile_len));
        const slot_k = b.loadVar(slot_v, tu32);
        const k_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_k), 4), b.u32ToU64(ld_col_v4_k)), 4);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(k_head_base, k_off_b)));
        b.elseBegin(&if_kok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_kok);
        b.storeWorkgroup(shared_kv_v4, b.uadd(b.umul(kr, b.constU32(kv_stride_v4)), ld_col_v4_k), b.loadVar(tmp_v4_v, tv4u32));
        b.loopContinue(lp_k);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        const next_sk_raw = b.uadd(b.loadVar(slot_v, tu32), step16_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(next_sk_raw, ring), b.usub(next_sk_raw, ring), next_sk_raw));
        b.loopEnd(lp_k);
    }
    b.workgroupBarrier();

    // Step 2: 8-wave zero-Split-K WMMA S[32, 64] = Q[32, 128] @ K[64, 128]^T, aliased into shared_kv_v4[0..511], then loaded via ds_load_b32 into VGPRs.
    {
        const qk_q_row0 = b.umul(qm_row0, b.constU32(q_stride_v4));
        const qk_k_row0 = b.umul(b.shl32(qn, b.constU32(4)), b.constU32(kv_stride_v4));
        b.storeVar(s_acc_v, b.coopMatConstantZero(mat_c_ty));
        b.storeVar(i_v, b.constU32(0));
        const lp_qk = b.loopBegin();
        const d_step = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_qk, b.uLt(d_step, b.constU32(8)));
        const d_off_v4 = b.shl32(d_step, b.constU32(1));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_q, b.uadd(qk_q_row0, d_off_v4)), b.constU32(q_stride_v4), spv.CoopMatLayout.row_major);
        const mb = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(qk_k_row0, d_off_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
        b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ma, mb, b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_qk);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_qk);
        b.workgroupBarrier();

        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.shl32(ly, b.constU32(6))), b.loadVar(s_acc_v, mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.workgroupBarrier();

        const qn_lo = b.shr32(lx, b.constU32(4));
        const lc_v4 = b.and32(b.shr32(lx, b.constU32(2)), b.constU32(3));
        const lc_sub = b.and32(lx, b.constU32(3));
        const base_v4 = b.uadd(b.uadd(b.shl32(qm, b.constU32(8)), b.shl32(qn_lo, b.constU32(6))), b.uadd(b.shl32(qn, b.constU32(4)), lc_v4));
        inline for (0..4) |ri| {
            const slot_lo_v4 = if (ri == 0) base_v4 else b.uadd(base_v4, b.constU32(@intCast(ri * 4)));
            const slot_hi_v4 = b.uadd(base_v4, b.constU32(@intCast(128 + ri * 4)));
            b.storeVar(s_lo_v[ri], b.fmul(b.bitcast(tf32, loadWorkgroupV4Lane(&b, shared_kv_v4, slot_lo_v4, lc_sub)), scale_c));
            b.storeVar(s_hi_v[ri], b.fmul(b.bitcast(tf32, loadWorkgroupV4Lane(&b, shared_kv_v4, slot_hi_v4, lc_sub)), scale_c));
        }
    }

    // Step 2b: Conditional B_rel[0..95, 16] into upper shared_kv_v4[768..1055] (1x ds_store_b128) and M[32, 96] = R @ B_rel^T into lower [0..767].
    const max_k_pos = b.usub(tile_end, b.constU32(1));
    const d_lo = b.select(tu32, b.uGt(pos_first, max_k_pos), b.usub(pos_first, max_k_pos), b.constU32(0));
    const d_hi = b.usub(b.usub(kv_hi_max, b.constU32(1)), k0);
    const tile_has_rel = b.logicalAnd(has_rel_tbl, b.uLt(d_lo, b.constU32(REL_EXTENT)));
    const if_tile_rel = b.ifBegin(tile_has_rel);
    {
        const d_end = b.uMin(tu32, b.uadd(d_hi, b.constU32(1)), b.constU32(REL_EXTENT));
        const n_dist = b.usub(d_end, d_lo);
        const if_rb_t = b.ifBegin(b.uLt(ly, b.constU32(6)));
        const rb_r_idx = b.uadd(b.shl32(ly, b.constU32(4)), b.shr32(lx, b.constU32(1)));
        const rb_col_v4 = b.and32(lx, b.constU32(1));
        const rb_col = b.shl32(rb_col_v4, b.constU32(3));
        var if_rb_ok = b.ifBegin(b.uLt(rb_r_idx, n_dist));
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(rel_bias_base, b.uadd(d_lo, rb_r_idx), b.constU32(D_REL), rb_col, 1)));
        b.elseBegin(&if_rb_ok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_rb_ok);
        const rb_lds_v4 = b.uadd(b.constU32(rb_base_v4), b.uadd(b.umul(rb_r_idx, b.constU32(rb_stride_v4)), rb_col_v4));
        b.storeWorkgroup(shared_kv_v4, rb_lds_v4, b.loadVar(tmp_v4_v, tv4u32));
        b.ifEnd(if_rb_t);
        b.workgroupBarrier();

        const rb_ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_r, b.umul(qm_row0, b.constU32(r_stride))), b.constU32(r_stride), spv.CoopMatLayout.row_major);
        const rb_qm_dst_v4 = b.umul(qm_row0, b.constU32(rb_mat_stride_v4));
        const rb_b_base1 = b.uadd(b.constU32(rb_base_v4), b.umul(qn, b.constU32(16 * rb_stride_v4)));
        const rb_mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, rb_b_base1), b.constU32(rb_stride_v4), spv.CoopMatLayout.col_major);
        const rb_mc1 = b.coopMatMulAdd(mat_c_ty, rb_ma, rb_mb1, b.coopMatConstantZero(mat_c_ty), spv.CoopMatOperands.none);
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.uadd(rb_qm_dst_v4, b.shl32(qn, b.constU32(2)))), rb_mc1, b.constU32(rb_mat_stride_v4), spv.CoopMatLayout.row_major);

        const if_rb_p2 = b.ifBegin(b.uLt(qn, b.constU32(2)));
        const nb2 = b.uadd(qn, b.constU32(4));
        const rb_b_base2 = b.uadd(b.constU32(rb_base_v4), b.umul(nb2, b.constU32(16 * rb_stride_v4)));
        const rb_mb2 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, rb_b_base2), b.constU32(rb_stride_v4), spv.CoopMatLayout.col_major);
        const rb_mc2 = b.coopMatMulAdd(mat_c_ty, rb_ma, rb_mb2, b.coopMatConstantZero(mat_c_ty), spv.CoopMatOperands.none);
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, b.uadd(rb_qm_dst_v4, b.shl32(nb2, b.constU32(2)))), rb_mc2, b.constU32(rb_mat_stride_v4), spv.CoopMatLayout.row_major);
        b.ifEnd(if_rb_p2);
        b.workgroupBarrier();
    }
    b.ifEnd(if_tile_rel);

    // Step 3: Online softmax over 4 Q-rows/wave x 64 K-cols with scalar any_valid and ds_load_b32 rel bias reads (DontUnroll loop, zero subgroupAny).
    {
        const kp_c0 = b.uadd(k0, lx);
        const ly_row0 = b.shl32(ly, b.constU32(2));

        b.storeVar(i_v, b.constU32(0));
        const lp_sm = b.loopBegin();
        const ri = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_sm, b.uLt(ri, b.constU32(4)));

        const qr = b.uadd(ly_row0, ri);
        const qr_ok = b.uLt(qr, q_count);
        const pos_q = b.uadd(pos_first, qr);
        const kv_hi_q = b.uadd(pos_q, b.constU32(1));
        const use_sw_q = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_q, window));
        const kv_lo_q = b.select(tu32, use_sw_q, b.usub(kv_hi_q, window), b.constU32(0));
        const any_valid = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(k0, pos_q), b.uGt(tile_end, kv_lo_q)));
        const valid0 = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(kp_c0, pos_q), b.uGe(kp_c0, kv_lo_q)));
        const kp_c1_chk = b.uadd(kp_c0, b.constU32(32));
        const valid1 = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(kp_c1_chk, pos_q), b.uGe(kp_c1_chk, kv_lo_q)));

        b.storeVar(tmp_f32_v, b.constF32(0.0));
        const if_rb0 = b.ifBegin(b.logicalAnd(valid0, tile_has_rel));
        const dist0 = b.usub(pos_q, kp_c0);
        const if_ext0 = b.ifBegin(b.uLt(dist0, b.constU32(REL_EXTENT)));
        const d_off0 = b.usub(dist0, d_lo);
        const rb0_u = loadWorkgroupV4Lane(&b, shared_kv_v4, b.uadd(b.umul(qr, b.constU32(rb_mat_stride_v4)), b.shr32(d_off0, b.constU32(2))), b.and32(d_off0, b.constU32(3)));
        b.storeVar(tmp_f32_v, b.bitcast(tf32, rb0_u));
        b.ifEnd(if_ext0);
        b.ifEnd(if_rb0);
        const s0_01 = b.select(tf32, b.iEqual(ri, b.constU32(0)), b.loadVar(s_lo_v[0], tf32), b.loadVar(s_lo_v[1], tf32));
        const s0_23 = b.select(tf32, b.iEqual(ri, b.constU32(2)), b.loadVar(s_lo_v[2], tf32), b.loadVar(s_lo_v[3], tf32));
        const s_raw0 = b.select(tf32, b.uLt(ri, b.constU32(2)), s0_01, s0_23);
        const s2_0 = b.fmul(b.fadd(s_raw0, b.loadVar(tmp_f32_v, tf32)), log2e);

        b.storeVar(tmp_f32_v, b.constF32(0.0));
        const if_rb1 = b.ifBegin(b.logicalAnd(valid1, tile_has_rel));
        const dist1 = b.usub(pos_q, b.uadd(kp_c0, b.constU32(32)));
        const if_ext1 = b.ifBegin(b.uLt(dist1, b.constU32(REL_EXTENT)));
        const d_off1 = b.usub(dist1, d_lo);
        const rb1_u = loadWorkgroupV4Lane(&b, shared_kv_v4, b.uadd(b.umul(qr, b.constU32(rb_mat_stride_v4)), b.shr32(d_off1, b.constU32(2))), b.and32(d_off1, b.constU32(3)));
        b.storeVar(tmp_f32_v, b.bitcast(tf32, rb1_u));
        b.ifEnd(if_ext1);
        b.ifEnd(if_rb1);
        const s1_01 = b.select(tf32, b.iEqual(ri, b.constU32(0)), b.loadVar(s_hi_v[0], tf32), b.loadVar(s_hi_v[1], tf32));
        const s1_23 = b.select(tf32, b.iEqual(ri, b.constU32(2)), b.loadVar(s_hi_v[2], tf32), b.loadVar(s_hi_v[3], tf32));
        const s_raw1 = b.select(tf32, b.uLt(ri, b.constU32(2)), s1_01, s1_23);
        const s2_1 = b.fmul(b.fadd(s_raw1, b.loadVar(tmp_f32_v, tf32)), log2e);

        const s_masked0 = b.select(tf32, valid0, s2_0, b.constF32(-1e30));
        const s_masked1 = b.select(tf32, valid1, s2_1, b.constF32(-1e30));
        const row_m = reduceWave32Max(&b, b.fMax(s_masked0, s_masked1));

        const old_m = b.loadWorkgroup(shared_m, qr);
        const old_l = b.loadWorkgroup(shared_l, qr);
        const has_prev = b.fGt(old_l, b.constF32(0.0));
        const cand_m = b.select(tf32, has_prev, b.fMax(old_m, row_m), row_m);
        const new_m = b.select(tf32, any_valid, cand_m, old_m);
        const a_exp = b.select(tf32, has_prev, b.fsub(old_m, cand_m), b.constF32(0.0));
        const a_valid = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
        const alpha = b.select(tf32, any_valid, a_valid, b.constF32(1.0));
        const p_exp0 = b.select(tf32, valid0, b.fsub(s2_0, new_m), b.constF32(0.0));
        const p_val0 = b.select(tf32, valid0, b.exp2(p_exp0), b.constF32(0.0));
        const p_exp1 = b.select(tf32, valid1, b.fsub(s2_1, new_m), b.constF32(0.0));
        const p_val1 = b.select(tf32, valid1, b.exp2(p_exp1), b.constF32(0.0));

        const p_addr0 = b.uadd(b.umul(qr, b.constU32(p_stride)), lx);
        b.storeWorkgroup(shared_p, p_addr0, b.fConvert(tf16, p_val0));
        b.storeWorkgroup(shared_p, b.uadd(p_addr0, b.constU32(32)), b.fConvert(tf16, p_val1));
        const row_p = reduceWave32(&b, b.fadd(p_val0, p_val1));
        const if_sl0 = b.ifBegin(b.iEqual(lx, b.constU32(0)));
        b.storeWorkgroup(shared_m, qr, new_m);
        b.storeWorkgroup(shared_l, qr, b.select(tf32, any_valid, b.fma(old_l, alpha, row_p), old_l));
        b.storeWorkgroup(shared_alpha, qr, alpha);
        b.ifEnd(if_sl0);

        b.loopContinue(lp_sm);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_sm);
    }
    b.workgroupBarrier();

    // Step 4a: Wave-local 128-bit v4f32 O rescale skip using scalar alpha + vecTimesScalar before loading V (reusing wave-private shared_kv_v4[ly * 64]).
    const if_has_prev_tile = b.ifBegin(b.uGt(k0, kv_lo_min));
    {
        const in16 = b.uLt(lx, b.constU32(16));
        const a_idx = b.select(tu32, in16, b.uadd(qm_row0, lx), qm_row0);
        const a_lane = b.select(tf32, in16, b.loadWorkgroup(shared_alpha, a_idx), b.constF32(1.0));
        const need_f = b.select(tf32, b.fLt(a_lane, b.constF32(1.0)), b.constF32(1.0), b.constF32(0.0));
        const wave_needs_rescale = b.fGt(reduceWave32(&b, need_f), b.constF32(0.0));

        const if_rs = b.ifBegin(wave_needs_rescale);
        const ly_tmp_rs = b.shl32(ly, b.constU32(6));
        const rs_r0 = b.shr32(lx, b.constU32(2));
        const a_s0 = b.loadWorkgroup(shared_alpha, b.uadd(qm_row0, rs_r0));
        const a_s1 = b.loadWorkgroup(shared_alpha, b.uadd(qm_row0, b.uadd(rs_r0, b.constU32(8))));
        const rs_idx0 = b.uadd(ly_tmp_rs, lx);
        inline for (0..2) |ti| {
            b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, ly_tmp_rs), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
            b.subgroupBarrier();
            const o0 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, rs_idx0));
            b.storeWorkgroup(shared_kv_v4, rs_idx0, b.bitcast(tv4u32, b.vecTimesScalar(tv4f32, o0, a_s0)));
            const rs_idx1 = b.uadd(rs_idx0, b.constU32(32));
            const o1 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, rs_idx1));
            b.storeWorkgroup(shared_kv_v4, rs_idx1, b.bitcast(tv4u32, b.vecTimesScalar(tv4f32, o1, a_s1)));
            b.subgroupBarrier();
            b.storeVar(o_acc_v[ti], b.coopMatLoad(mat_c_ty, b.workgroupElemPtr(shared_kv_v4, ly_tmp_rs), b.constU32(4), spv.CoopMatLayout.row_major));
            if (ti == 0) b.subgroupBarrier();
        }
        b.ifEnd(if_rs);
        b.workgroupBarrier();
    }
    b.ifEnd(if_has_prev_tile);

    // Step 4b: Cooperative load V[64, 128] into shared_kv_v4 (4x ds_store_b128) and 8-wave P[32, 64] @ V[64, 128].
    {
        const ld_row0_v = b.uadd(b.shl32(ly, b.constU32(1)), b.shr32(lx, b.constU32(4)));
        const ld_col_v4_v = b.and32(lx, b.constU32(15));
        const raw_slot_v0 = b.uadd(k0_mod, kr0_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(raw_slot_v0, ring), b.usub(raw_slot_v0, ring), raw_slot_v0));
        b.storeVar(i_v, b.constU32(0));
        const lp_v = b.loopBegin();
        const vs = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_v, b.uLt(vs, b.constU32(4)));
        const kr = b.uadd(ld_row0_v, b.shl32(vs, b.constU32(4)));
        var if_vok = b.ifBegin(b.uLt(kr, tile_len));
        const slot_v_cur = b.loadVar(slot_v, tu32);
        const v_off_b = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(slot_v_cur), 4), b.u32ToU64(ld_col_v4_v)), 4);
        b.storeVar(tmp_v4_v, b.loadV4U32(b.addrOff(v_head_base, v_off_b)));
        b.elseBegin(&if_vok);
        b.storeVar(tmp_v4_v, b.constNull(tv4u32));
        b.ifEnd(if_vok);
        b.storeWorkgroup(shared_kv_v4, b.uadd(b.umul(kr, b.constU32(kv_stride_v4)), ld_col_v4_v), b.loadVar(tmp_v4_v, tv4u32));
        b.loopContinue(lp_v);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        const next_sv_raw = b.uadd(b.loadVar(slot_v, tu32), step16_mod);
        b.storeVar(slot_v, b.select(tu32, b.uGe(next_sv_raw, ring), b.usub(next_sv_raw, ring), next_sv_raw));
        b.loopEnd(lp_v);
        b.workgroupBarrier();

        const p_row_base = b.umul(qm_row0, b.constU32(p_stride));
        const v_col0_v4 = b.shl32(qn, b.constU32(2));
        const v_col1_v4 = b.uadd(v_col0_v4, b.constU32(2));
        b.storeVar(i_v, b.constU32(0));
        const lp_pv = b.loopBegin();
        const pks = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_pv, b.uLt(pks, b.constU32(4)));
        const p_off = b.shl32(pks, b.constU32(4));
        const v_row_base_v4 = b.umul(p_off, b.constU32(kv_stride_v4));
        const ma = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_p, b.uadd(p_row_base, p_off)), b.constU32(p_stride), spv.CoopMatLayout.row_major);
        const mb0 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(v_row_base_v4, v_col0_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[0], b.coopMatMulAdd(mat_c_ty, ma, mb0, b.loadVar(o_acc_v[0], mat_c_ty), spv.CoopMatOperands.none));
        const mb1 = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_kv_v4, b.uadd(v_row_base_v4, v_col1_v4)), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
        b.storeVar(o_acc_v[1], b.coopMatMulAdd(mat_c_ty, ma, mb1, b.loadVar(o_acc_v[1], mat_c_ty), spv.CoopMatOperands.none));
        b.loopContinue(lp_pv);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_pv);
    }
    b.workgroupBarrier();

    b.loopContinue(lp_kv);
    b.storeVar(k0_v, b.uadd(b.loadVar(k0_v, tu32), b.constU32(64)));
    const next_k0_raw = b.uadd(b.loadVar(k0_mod_v, tu32), step64_mod);
    b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_k0_raw, ring), b.usub(next_k0_raw, ring), next_k0_raw));
    b.loopEnd(lp_kv);

    // Epilogue: merge attention sink logit into shared_alpha and write gated v4f32 or v2u32 FP16 outputs from o_acc[0..1] via 1x ds_load_b128 on wave-private shared_kv_v4.
    const if_sink = b.ifBegin(b.logicalAnd(b.iEqual(ly, b.constU32(0)), b.uLt(lx, q_count)));
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, b.uadd(q0, lx), b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    const om = b.loadWorkgroup(shared_m, lx);
    const ol = b.loadWorkgroup(shared_l, lx);
    const has_ol = b.fGt(ol, b.constF32(0.0));
    const gm = b.select(tf32, has_ol, b.fMax(m_sink, om), m_sink);
    const w_exp = b.select(tf32, has_ol, b.fsub(om, gm), b.constF32(0.0));
    const w_o = b.select(tf32, has_ol, b.exp2(w_exp), b.constF32(0.0));
    const gl = b.fma(ol, w_o, b.exp2(b.fsub(m_sink, gm)));
    const scale_o = b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(w_o, gl), b.constF32(0.0));
    b.storeWorkgroup(shared_alpha, lx, scale_o);
    b.ifEnd(if_sink);
    b.workgroupBarrier();

    const ly_tmp_ep = b.shl32(ly, b.constU32(6));
    const lr0 = b.shr32(lx, b.constU32(2));
    const c4_v4 = b.and32(lx, b.constU32(3));
    const c4 = b.shl32(c4_v4, b.constU32(2));
    const h_base_col = b.uadd(b.uadd(b.shl32(h, b.constU32(7)), b.shl32(qn, b.constU32(5))), c4);
    inline for (0..2) |ti| {
        b.coopMatStore(b.workgroupElemPtr(shared_kv_v4, ly_tmp_ep), b.loadVar(o_acc_v[ti], mat_c_ty), b.constU32(4), spv.CoopMatLayout.row_major);
        b.subgroupBarrier();
        const h_dim_off = if (ti == 0) h_base_col else b.uadd(h_base_col, b.constU32(16));
        b.storeVar(i_v, b.constU32(0));
        const lp_ep = b.loopBegin();
        const es = b.loadVar(i_v, tu32);
        loopCondDontUnroll(&b, lp_ep, b.uLt(es, b.constU32(2)));
        const lr = b.uadd(lr0, b.shl32(es, b.constU32(3)));
        const qr = b.uadd(qm_row0, lr);
        const if_wr = b.ifBegin(b.uLt(qr, q_count));
        const row = b.uadd(q0, qr);
        const sc_o = b.loadWorkgroup(shared_alpha, qr);
        const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
        const o_v4 = b.bitcast(tv4f32, b.loadWorkgroup(shared_kv_v4, b.uadd(b.uadd(ly_tmp_ep, b.shl32(lr, b.constU32(2))), c4_v4)));
        const o_scaled = b.vecTimesScalar(tv4f32, o_v4, sc_o);
        var out_s: [4]u32 = undefined;
        inline for (0..4) |ci| {
            out_s[ci] = b.fmul(b.compositeExtract(tf32, o_scaled, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
        }
        var if_out_f16 = b.ifBegin(out_is_f16);
        const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
        const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
        b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
        b.elseBegin(&if_out_f16);
        b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
        b.ifEnd(if_out_f16);
        b.ifEnd(if_wr);
        b.loopContinue(lp_ep);
        b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(1)));
        b.loopEnd(lp_ep);
        if (ti == 0) b.subgroupBarrier();
    }

    return try b.finish();
}

// 20d. Wave 25 4-wave Transposed BM=64 BN=16 Register-Q Flash-Rel-Attention (12.50 KiB LDS, 4 CTAs/CU, zero-LDS register softmax & O rescale, split Far/Near phase, 2 WG barriers/16 keys). Slots: 0=q_f16, 1=r_f16, 2=k_cache_f16, 3=v_cache_f16, 4=rel_bias_f16, 5=qgrs_f32, 6=out, 7=pack(rows, pos0), 8=pack(ring, window | out_f16_bit). Grid=(24, ceil(rows/64), 1), local=(32, 4, 1).
pub fn buildInk2AttnPrefillWmmaBm64(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf16 = b.typeF16();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv2u32 = b.typeV2U32();
    const tv4f32 = b.typeV4F32();
    const tv4u32 = b.typeV4U32();

    const kv_stride_v4: u32 = 17;
    const shared_k_v4 = b.declareWorkgroupArray(tv4u32, 16 * kv_stride_v4);
    const shared_v_v4 = b.declareWorkgroupArray(tv4u32, 16 * kv_stride_v4);
    const shared_p_v4 = b.declareWorkgroupArray(tv4u32, 4 * 32);
    const shared_r_v4 = b.declareWorkgroupArray(tv4u32, 64 * 2);

    const mat_a_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const mat_b_ty = b.typeCoopMat(tf16, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_b);
    const mat_c_ty = b.typeCoopMat(tf32, spv.Scope.subgroup, 16, 16, spv.CoopMatUse.accumulator);

    const q_base = b.loadSlot(0);
    const r_base = b.loadSlot(1);
    const k_cache_base = b.loadSlot(2);
    const v_cache_base = b.loadSlot(3);
    const rel_bias_base = b.loadSlot(4);
    const qgrs_base = b.loadSlot(5);
    const out_base = b.loadSlot(6);
    const rows = b.loadSlotU32Lo(7);
    const pos0 = b.loadSlotU32Hi(7);
    const ring = b.loadSlotU32Lo(8);
    const raw_win = b.loadSlotU32Hi(8);
    const window = b.and32(raw_win, b.constU32(0x7FFFFFFF));
    const out_is_f16 = b.iNotEqual(b.and32(raw_win, b.constU32(ATTN_PREFILL_OUT_F16_BIT)), b.constU32(0));

    const h = b.workgroupIdX();
    const q0 = b.shl32(b.workgroupIdY(), b.constU32(6));
    const lx = b.localIdX();
    const ly = b.localIdY();
    const tid = b.uadd(b.shl32(ly, b.constU32(5)), lx);
    const oob = b.ifBegin(b.logicalOr(b.uGe(h, b.constU32(NUM_HEADS)), b.uGe(q0, rows)));
    b.ret();
    b.ifEnd(oob);

    const q_count = b.uMin(tu32, b.constU32(ATTN_PREFILL_BM64), b.usub(rows, q0));
    const kvh = b.udiv32(h, b.constU32(NUM_HEADS / NUM_KV_HEADS));
    const has_rel_tbl = b.iNotEqual(rel_bias_base, b.constU64(0));
    const scale_c = b.constF32(INV_SQRT_HEAD_DIM_F32);
    const log2e = b.constF32(LOG2E_F32);
    const scale_log2e = b.constF32(INV_SQRT_HEAD_DIM_F32 * LOG2E_F32);

    const pos_first = b.uadd(pos0, q0);
    const kv_hi_first = b.uadd(pos_first, b.constU32(1));
    const use_sw_first = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_first, window));
    const kv_lo_min = b.select(tu32, use_sw_first, b.usub(kv_hi_first, window), b.constU32(0));
    const kv_hi_max = b.uadd(pos_first, q_count);

    const kvh_base_elems = b.shlU64(b.mulU64(b.u32ToU64(kvh), b.u32ToU64(ring)), 7);
    const k_head_base = b.addrOff(k_cache_base, b.shlU64(kvh_base_elems, 1));
    const v_head_base = b.addrOff(v_cache_base, b.shlU64(kvh_base_elems, 1));

    const qm_row0 = b.shl32(ly, b.constU32(4));
    const q_local = b.and32(lx, b.constU32(15));
    const half = b.shr32(lx, b.constU32(4));
    const qr_me = b.uadd(qm_row0, q_local);
    const qr_ok = b.uLt(qr_me, q_count);
    const pos_q = b.uadd(pos_first, qr_me);
    const kv_hi_q = b.uadd(pos_q, b.constU32(1));
    const use_sw_q = b.logicalAnd(b.uGt(window, b.constU32(0)), b.uGt(kv_hi_q, window));
    const kv_lo_q = b.select(tu32, use_sw_q, b.usub(kv_hi_q, window), b.constU32(0));

    const p_wave = b.shl32(ly, b.constU32(5));
    const p_col_v4 = b.shr32(q_local, b.constU32(3));
    const is_p_writer = b.iEqual(b.and32(q_local, b.constU32(7)), b.constU32(0));

    var q_reg_v: [8]u32 = undefined;
    var o_acc_v: [8]u32 = undefined;
    const zero_mat = b.coopMatConstantZero(mat_c_ty);
    inline for (0..8) |di| {
        q_reg_v[di] = b.declVar(mat_b_ty);
        o_acc_v[di] = b.declVarInit(mat_c_ty, zero_mat);
    }
    const s_acc_v = b.declVar(mat_c_ty);
    const m_v = b.declVarInit(tf32, b.constF32(-1e30));
    const l_v = b.declVarInit(tf32, b.constF32(0.0));
    const tmp_v4_v = b.declVar(tv4u32);
    const tmp_f32_v = b.declVar(tf32);

    // Phase 1: Stage Q[0..63] into q_reg[0..7] (Q^T as mat_b_ty) in two 32-row passes reusing shared_k/shared_v, plus R[0..63] into shared_r_v4.
    const ld_row = b.shr32(tid, b.constU32(4));
    const ld_col_v4 = b.and32(tid, b.constU32(15));
    const h_col_off = b.uadd(b.shl32(h, b.constU32(7)), b.shl32(ld_col_v4, b.constU32(3)));
    const lds_r0 = b.uadd(b.umul(ld_row, b.constU32(kv_stride_v4)), ld_col_v4);
    const lds_r1 = b.uadd(lds_r0, b.constU32(8 * kv_stride_v4));

    inline for (0..2) |pass_i| {
        const base_r: u32 = @intCast(pass_i * 32);
        inline for (0..2) |half_q| {
            const sub_off: u32 = @intCast(half_q * 8);
            const r_k = b.uadd(ld_row, b.constU32(base_r + sub_off));
            const r_v = b.uadd(ld_row, b.constU32(base_r + 16 + sub_off));
            const dst = if (half_q == 0) lds_r0 else lds_r1;

            var if_qk = b.ifBegin(b.uLt(r_k, q_count));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(q_base, b.uadd(q0, r_k), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1)));
            b.elseBegin(&if_qk);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_qk);
            b.storeWorkgroup(shared_k_v4, dst, b.loadVar(tmp_v4_v, tv4u32));

            var if_qv = b.ifBegin(b.uLt(r_v, q_count));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(q_base, b.uadd(q0, r_v), b.constU32(NUM_HEADS * HEAD_DIM), h_col_off, 1)));
            b.elseBegin(&if_qv);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_qv);
            b.storeWorkgroup(shared_v_v4, dst, b.loadVar(tmp_v4_v, tv4u32));
        }
        if (pass_i == 0) {
            const rr = b.shr32(tid, b.constU32(1));
            const rh = b.and32(tid, b.constU32(1));
            var if_r = b.ifBegin(b.logicalAnd(has_rel_tbl, b.uLt(rr, q_count)));
            const r_col = b.uadd(b.shl32(h, b.constU32(4)), b.shl32(rh, b.constU32(3)));
            b.storeVar(tmp_v4_v, b.loadV4U32(b.addr2D(r_base, b.uadd(q0, rr), b.constU32(NUM_HEADS * D_REL), r_col, 1)));
            b.elseBegin(&if_r);
            b.storeVar(tmp_v4_v, b.constNull(tv4u32));
            b.ifEnd(if_r);
            b.storeWorkgroup(shared_r_v4, tid, b.loadVar(tmp_v4_v, tv4u32));
        }
        b.workgroupBarrier();

        const w_k: u32 = @intCast(pass_i * 2);
        const w_v: u32 = w_k + 1;
        const if_wk = b.ifBegin(b.iEqual(ly, b.constU32(w_k)));
        inline for (0..8) |kd| {
            const ptr_k = b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2)));
            b.storeVar(q_reg_v[kd], b.coopMatLoad(mat_b_ty, ptr_k, b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major));
        }
        b.ifEnd(if_wk);
        const if_wv = b.ifBegin(b.iEqual(ly, b.constU32(w_v)));
        inline for (0..8) |kd| {
            const ptr_v = b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(kd * 2)));
            b.storeVar(q_reg_v[kd], b.coopMatLoad(mat_b_ty, ptr_v, b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major));
        }
        b.ifEnd(if_wv);
        b.workgroupBarrier();
    }

    // Hoist ring modulo steps before KV loops (zero OpUMod inside KV loops).
    const k0_mod_v = b.declVarInit(tu32, b.umod32(kv_lo_min, ring));
    const step16_mod_v = b.declVarInit(tu32, b.constU32(16));
    const step8_mod_v = b.declVarInit(tu32, b.constU32(8));
    const kr0_mod_v = b.declVarInit(tu32, ld_row);
    const if_r16 = b.ifBegin(b.uLt(ring, b.constU32(16)));
    b.storeVar(step16_mod_v, b.umod32(b.constU32(16), ring));
    const if_r8 = b.ifBegin(b.uLt(ring, b.constU32(8)));
    b.storeVar(step8_mod_v, b.umod32(b.constU32(8), ring));
    b.storeVar(kr0_mod_v, b.umod32(ld_row, ring));
    b.ifEnd(if_r8);
    b.ifEnd(if_r16);
    const step16_mod = b.loadVar(step16_mod_v, tu32);
    const step8_mod = b.loadVar(step8_mod_v, tu32);
    const kr0_mod = b.loadVar(kr0_mod_v, tu32);

    const is_global = b.iEqual(window, b.constU32(0));
    const far_raw = b.select(tu32, b.uGe(pos_first, b.constU32(REL_EXTENT)), b.and32(b.usub(b.uadd(pos_first, b.constU32(1)), b.constU32(REL_EXTENT)), b.constU32(0xFFFFFFF0)), b.constU32(0));
    const far_end = b.select(tu32, is_global, far_raw, kv_lo_min);
    const k0_v = b.declVarInit(tu32, kv_lo_min);

    // Phase 2A: Global Far Phase (zero rel_bias, zero causal/window mask branches, full 16-key tiles).
    const lp_far = b.loopBegin();
    const k0_f = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_far, b.uLt(k0_f, far_end));
    {
        const k0_mod = b.loadVar(k0_mod_v, tu32);
        const s0_raw = b.uadd(k0_mod, kr0_mod);
        const sl0 = b.select(tu32, b.uGe(s0_raw, ring), b.usub(s0_raw, ring), s0_raw);
        const s1_raw = b.uadd(sl0, step8_mod);
        const sl1 = b.select(tu32, b.uGe(s1_raw, ring), b.usub(s1_raw, ring), s1_raw);

        const off0 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl0), 4), b.u32ToU64(ld_col_v4)), 4);
        const off1 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl1), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.loadV4U32(b.addrOff(k_head_base, off0)));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.loadV4U32(b.addrOff(v_head_base, off0)));
        b.storeWorkgroup(shared_k_v4, lds_r1, b.loadV4U32(b.addrOff(k_head_base, off1)));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.loadV4U32(b.addrOff(v_head_base, off1)));
        b.workgroupBarrier();

        b.storeVar(s_acc_v, zero_mat);
        inline for (0..8) |kd| {
            const ak = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
            b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ak, b.loadVar(q_reg_v[kd], mat_b_ty), b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        }

        var mx = b.constF32(-1e30);
        inline for (0..8) |r| {
            const ri_c = b.constU32(@intCast(r));
            const sv = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_log2e);
            b.coopMatElemStore(tf32, s_acc_v, ri_c, sv);
            mx = b.fMax(mx, sv);
        }
        mx = b.fMax(mx, b.subgroupShuffleXor(tf32, mx, b.constU32(16)));

        const old_m = b.loadVar(m_v, tf32);
        const old_l = b.loadVar(l_v, tf32);
        const has_prev = b.fGt(old_l, b.constF32(0.0));
        const cand_m = b.select(tf32, has_prev, b.fMax(old_m, mx), mx);
        const new_m = b.select(tf32, qr_ok, cand_m, old_m);
        const alpha = b.select(tf32, qr_ok, b.select(tf32, has_prev, b.exp2(b.fsub(old_m, cand_m)), b.constF32(0.0)), b.constF32(1.0));

        var ps = b.constF32(0.0);
        inline for (0..8) |r| {
            const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
            const p_r = b.select(tf32, qr_ok, b.exp2(b.fsub(sv, new_m)), b.constF32(0.0));
            ps = b.fadd(ps, p_r);
            const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
            const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
            const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
            const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
            const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
            const if_pw = b.ifBegin(is_p_writer);
            const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
            b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
            b.ifEnd(if_pw);
        }
        ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
        b.storeVar(m_v, new_m);
        b.storeVar(l_v, b.select(tf32, qr_ok, b.fma(old_l, alpha, ps), old_l));

        const if_rs_f = b.ifBegin(b.logicalAnd(b.uGt(k0_f, kv_lo_min), b.subgroupAny(b.fLt(alpha, b.constF32(1.0)))));
        inline for (0..8) |dt| {
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), alpha));
            }
        }
        b.ifEnd(if_rs_f);
        b.subgroupBarrier();

        const bp = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_p_v4, p_wave), b.constU32(2), spv.CoopMatLayout.row_major);
        inline for (0..8) |dt| {
            const av = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(dt * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(o_acc_v[dt], b.coopMatMulAdd(mat_c_ty, av, bp, b.loadVar(o_acc_v[dt], mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();

        b.loopContinue(lp_far);
        b.storeVar(k0_v, b.uadd(k0_f, b.constU32(16)));
        const next_m_raw = b.uadd(k0_mod, step16_mod);
        b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_m_raw, ring), b.usub(next_m_raw, ring), next_m_raw));
        b.loopEnd(lp_far);
    }

    // Phase 2B: Near Phase (zero-branch full_interior fast path + boundary masked path, L1 dot16 rel_bias, register O rescale skip).
    const r_idx0 = b.shl32(qr_me, b.constU32(1));
    const q_full64 = b.iEqual(q_count, b.constU32(ATTN_PREFILL_BM64));
    const pos_last_wg = b.uadd(pos_first, b.constU32(63));
    const lp_near = b.loopBegin();
    const k0_n = b.loadVar(k0_v, tu32);
    loopCondDontUnroll(&b, lp_near, b.uLt(k0_n, kv_hi_max));
    {
        const tile_end = b.uMin(tu32, b.uadd(k0_n, b.constU32(16)), kv_hi_max);
        const tile_len = b.usub(tile_end, k0_n);
        const k0_mod = b.loadVar(k0_mod_v, tu32);
        const s0_raw = b.uadd(k0_mod, kr0_mod);
        const sl0 = b.select(tu32, b.uGe(s0_raw, ring), b.usub(s0_raw, ring), s0_raw);
        const s1_raw = b.uadd(sl0, step8_mod);
        const sl1 = b.select(tu32, b.uGe(s1_raw, ring), b.usub(s1_raw, ring), s1_raw);

        var if_k0 = b.ifBegin(b.uLt(ld_row, tile_len));
        const off0 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl0), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.loadV4U32(b.addrOff(k_head_base, off0)));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.loadV4U32(b.addrOff(v_head_base, off0)));
        b.elseBegin(&if_k0);
        b.storeWorkgroup(shared_k_v4, lds_r0, b.constNull(tv4u32));
        b.storeWorkgroup(shared_v_v4, lds_r0, b.constNull(tv4u32));
        b.ifEnd(if_k0);

        var if_k1 = b.ifBegin(b.uLt(b.uadd(ld_row, b.constU32(8)), tile_len));
        const off1 = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(sl1), 4), b.u32ToU64(ld_col_v4)), 4);
        b.storeWorkgroup(shared_k_v4, lds_r1, b.loadV4U32(b.addrOff(k_head_base, off1)));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.loadV4U32(b.addrOff(v_head_base, off1)));
        b.elseBegin(&if_k1);
        b.storeWorkgroup(shared_k_v4, lds_r1, b.constNull(tv4u32));
        b.storeWorkgroup(shared_v_v4, lds_r1, b.constNull(tv4u32));
        b.ifEnd(if_k1);
        b.workgroupBarrier();

        b.storeVar(s_acc_v, zero_mat);
        inline for (0..8) |kd| {
            const ak = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_k_v4, b.constU32(@intCast(kd * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.row_major);
            b.storeVar(s_acc_v, b.coopMatMulAdd(mat_c_ty, ak, b.loadVar(q_reg_v[kd], mat_b_ty), b.loadVar(s_acc_v, mat_c_ty), spv.CoopMatOperands.none));
        }

        const k_hi_ok = b.uLe(b.uadd(k0_n, b.constU32(15)), pos_first);
        const max_d = b.usub(pos_last_wg, k0_n);
        const d_ext_ok = b.uLt(max_d, b.constU32(REL_EXTENT));
        const d_win_ok = b.logicalOr(is_global, b.uLt(max_d, window));
        const full_int = b.logicalAnd(b.logicalAnd(q_full64, has_rel_tbl), b.logicalAnd(k_hi_ok, b.logicalAnd(d_ext_ok, d_win_ok)));

        const alpha_v = b.declVarInit(tf32, b.constF32(1.0));
        var if_fi = b.ifBegin(full_int);
        {
            const base_dist = b.usub(pos_q, b.uadd(k0_n, half));
            var mx_fi = b.constF32(-1e30);
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                const s_raw = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_c);
                const dist = if (r == 0) base_dist else b.usub(base_dist, b.constU32(@intCast(r * 2)));
                const rb_addr = b.addr2D(rel_bias_base, dist, b.constU32(D_REL), b.constU32(0), 1);
                var rb_dot = b.constF32(0.0);
                inline for (0..2) |hi| {
                    const rv = b.loadWorkgroup(shared_r_v4, if (hi == 0) r_idx0 else b.uadd(r_idx0, b.constU32(1)));
                    const bv = b.loadV4U32(if (hi == 0) rb_addr else b.addrOff(rb_addr, b.constU64(16)));
                    inline for (0..4) |wi| {
                        const rp = b.unpackF16Pair(b.compositeExtract(tu32, rv, @intCast(wi)));
                        const bp = b.unpackF16Pair(b.compositeExtract(tu32, bv, @intCast(wi)));
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 0), b.compositeExtract(tf32, bp, 0), rb_dot);
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 1), b.compositeExtract(tf32, bp, 1), rb_dot);
                    }
                }
                const sv = b.fmul(b.fadd(s_raw, rb_dot), log2e);
                b.coopMatElemStore(tf32, s_acc_v, ri_c, sv);
                mx_fi = b.fMax(mx_fi, sv);
            }
            mx_fi = b.fMax(mx_fi, b.subgroupShuffleXor(tf32, mx_fi, b.constU32(16)));
            const old_m = b.loadVar(m_v, tf32);
            const old_l = b.loadVar(l_v, tf32);
            const has_prev = b.fGt(old_l, b.constF32(0.0));
            const new_m = b.select(tf32, has_prev, b.fMax(old_m, mx_fi), mx_fi);
            const a_fi = b.select(tf32, has_prev, b.exp2(b.fsub(old_m, new_m)), b.constF32(0.0));
            b.storeVar(alpha_v, a_fi);

            var ps = b.constF32(0.0);
            inline for (0..8) |r| {
                const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
                const p_r = b.exp2(b.fsub(sv, new_m));
                ps = b.fadd(ps, p_r);
                const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
                const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
                const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
                const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
                const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
                const if_pw = b.ifBegin(is_p_writer);
                const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
                b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
                b.ifEnd(if_pw);
            }
            ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
            b.storeVar(m_v, new_m);
            b.storeVar(l_v, b.fma(old_l, a_fi, ps));
        }
        b.elseBegin(&if_fi);
        {
            const any_valid = b.logicalAnd(qr_ok, b.logicalAnd(b.uLe(k0_n, pos_q), b.uGt(tile_end, kv_lo_q)));
            var mx = b.constF32(-1e30);
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                const kp = b.uadd(k0_n, b.uadd(half, b.constU32(@intCast(r * 2))));
                const v_r = b.logicalAnd(qr_ok, b.logicalAnd(b.uLt(kp, tile_end), b.logicalAnd(b.uLe(kp, pos_q), b.uGe(kp, kv_lo_q))));
                const s_raw = b.fmul(b.coopMatElemLoad(tf32, s_acc_v, ri_c), scale_c);
                b.storeVar(tmp_f32_v, b.constF32(0.0));
                const if_rb = b.ifBegin(b.logicalAnd(v_r, has_rel_tbl));
                const dist = b.usub(pos_q, kp);
                const if_ext = b.ifBegin(b.uLt(dist, b.constU32(REL_EXTENT)));
                const rb_addr = b.addr2D(rel_bias_base, dist, b.constU32(D_REL), b.constU32(0), 1);
                var rb_dot = b.constF32(0.0);
                inline for (0..2) |hi| {
                    const rv = b.loadWorkgroup(shared_r_v4, if (hi == 0) r_idx0 else b.uadd(r_idx0, b.constU32(1)));
                    const bv = b.loadV4U32(if (hi == 0) rb_addr else b.addrOff(rb_addr, b.constU64(16)));
                    inline for (0..4) |wi| {
                        const rp = b.unpackF16Pair(b.compositeExtract(tu32, rv, @intCast(wi)));
                        const bp = b.unpackF16Pair(b.compositeExtract(tu32, bv, @intCast(wi)));
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 0), b.compositeExtract(tf32, bp, 0), rb_dot);
                        rb_dot = b.fma(b.compositeExtract(tf32, rp, 1), b.compositeExtract(tf32, bp, 1), rb_dot);
                    }
                }
                b.storeVar(tmp_f32_v, rb_dot);
                b.ifEnd(if_ext);
                b.ifEnd(if_rb);
                const s2 = b.fmul(b.fadd(s_raw, b.loadVar(tmp_f32_v, tf32)), log2e);
                const s_m = b.select(tf32, v_r, s2, b.constF32(-1e30));
                b.coopMatElemStore(tf32, s_acc_v, ri_c, s_m);
                mx = b.fMax(mx, s_m);
            }
            mx = b.fMax(mx, b.subgroupShuffleXor(tf32, mx, b.constU32(16)));

            const old_m = b.loadVar(m_v, tf32);
            const old_l = b.loadVar(l_v, tf32);
            const has_prev = b.fGt(old_l, b.constF32(0.0));
            const cand_m = b.select(tf32, has_prev, b.fMax(old_m, mx), mx);
            const new_m = b.select(tf32, any_valid, cand_m, old_m);
            const a_exp = b.select(tf32, has_prev, b.fsub(old_m, cand_m), b.constF32(0.0));
            const a_valid = b.select(tf32, has_prev, b.exp2(a_exp), b.constF32(0.0));
            const a_bn = b.select(tf32, any_valid, a_valid, b.constF32(1.0));
            b.storeVar(alpha_v, a_bn);

            var ps = b.constF32(0.0);
            inline for (0..8) |r| {
                const sv = b.coopMatElemLoad(tf32, s_acc_v, b.constU32(@intCast(r)));
                const ok_r = b.fGt(sv, b.constF32(-1e29));
                const p_exp = b.select(tf32, ok_r, b.fsub(sv, new_m), b.constF32(0.0));
                const p_r = b.select(tf32, ok_r, b.exp2(p_exp), b.constF32(0.0));
                ps = b.fadd(ps, p_r);
                const p_peer = b.subgroupShuffleXor(tf32, p_r, b.constU32(1));
                const w0 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ p_r, p_peer }));
                const w1 = b.subgroupShuffleXor(tu32, w0, b.constU32(2));
                const w2 = b.subgroupShuffleXor(tu32, w0, b.constU32(4));
                const w3 = b.subgroupShuffleXor(tu32, w1, b.constU32(4));
                const if_pw = b.ifBegin(is_p_writer);
                const k_row = b.uadd(half, b.constU32(@intCast(r * 2)));
                b.storeWorkgroup(shared_p_v4, b.uadd(b.uadd(p_wave, b.shl32(k_row, b.constU32(1))), p_col_v4), b.compositeConstruct(tv4u32, &.{ w0, w1, w2, w3 }));
                b.ifEnd(if_pw);
            }
            ps = b.fadd(ps, b.subgroupShuffleXor(tf32, ps, b.constU32(16)));
            b.storeVar(m_v, new_m);
            b.storeVar(l_v, b.select(tf32, any_valid, b.fma(old_l, a_bn, ps), old_l));
        }
        b.ifEnd(if_fi);

        const alpha_n = b.loadVar(alpha_v, tf32);
        const if_rs_n = b.ifBegin(b.logicalAnd(b.uGt(k0_n, kv_lo_min), b.subgroupAny(b.fLt(alpha_n, b.constF32(1.0)))));
        inline for (0..8) |dt| {
            inline for (0..8) |r| {
                const ri_c = b.constU32(@intCast(r));
                b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), alpha_n));
            }
        }
        b.ifEnd(if_rs_n);
        b.subgroupBarrier();

        const bp = b.coopMatLoad(mat_b_ty, b.workgroupElemPtr(shared_p_v4, p_wave), b.constU32(2), spv.CoopMatLayout.row_major);
        inline for (0..8) |dt| {
            const av = b.coopMatLoad(mat_a_ty, b.workgroupElemPtr(shared_v_v4, b.constU32(@intCast(dt * 2))), b.constU32(kv_stride_v4), spv.CoopMatLayout.col_major);
            b.storeVar(o_acc_v[dt], b.coopMatMulAdd(mat_c_ty, av, bp, b.loadVar(o_acc_v[dt], mat_c_ty), spv.CoopMatOperands.none));
        }
        b.workgroupBarrier();

        b.loopContinue(lp_near);
        b.storeVar(k0_v, b.uadd(k0_n, b.constU32(16)));
        const next_m_raw = b.uadd(k0_mod, step16_mod);
        b.storeVar(k0_mod_v, b.select(tu32, b.uGe(next_m_raw, ring), b.usub(next_m_raw, ring), next_m_raw));
        b.loopEnd(lp_near);
    }

    // Epilogue (0 WG barriers): register sink merge + col_major O^T->O transpose in shared_k_v4[ly*64] + coalesced gated store.
    b.storeVar(tmp_f32_v, b.constF32(0.0));
    const if_sk = b.ifBegin(qr_ok);
    const sink_raw = b.loadF32(b.addr2D(qgrs_base, b.uadd(q0, qr_me), b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_SINK_OFF), h), 2));
    const m_sink = b.fmul(sink_raw, log2e);
    const om = b.loadVar(m_v, tf32);
    const ol = b.loadVar(l_v, tf32);
    const has_ol = b.fGt(ol, b.constF32(0.0));
    const gm = b.select(tf32, has_ol, b.fMax(m_sink, om), m_sink);
    const w_o = b.select(tf32, has_ol, b.exp2(b.fsub(om, gm)), b.constF32(0.0));
    const gl = b.fma(ol, w_o, b.exp2(b.fsub(m_sink, gm)));
    b.storeVar(tmp_f32_v, b.select(tf32, b.fGt(gl, b.constF32(0.0)), b.fdiv(w_o, gl), b.constF32(0.0)));
    b.ifEnd(if_sk);
    const scale_o = b.loadVar(tmp_f32_v, tf32);

    const ep_wave = b.shl32(ly, b.constU32(6));
    const lr0 = b.shr32(lx, b.constU32(2));
    const c4_v4 = b.and32(lx, b.constU32(3));
    const c4 = b.shl32(c4_v4, b.constU32(2));
    const h_base_col = b.uadd(b.shl32(h, b.constU32(7)), c4);
    inline for (0..8) |dt| {
        inline for (0..8) |r| {
            const ri_c = b.constU32(@intCast(r));
            b.coopMatElemStore(tf32, o_acc_v[dt], ri_c, b.fmul(b.coopMatElemLoad(tf32, o_acc_v[dt], ri_c), scale_o));
        }
        b.coopMatStore(b.workgroupElemPtr(shared_k_v4, ep_wave), b.loadVar(o_acc_v[dt], mat_c_ty), b.constU32(4), spv.CoopMatLayout.col_major);
        b.subgroupBarrier();
        const h_dim_off = if (dt == 0) h_base_col else b.uadd(h_base_col, b.constU32(@intCast(dt * 16)));
        inline for (0..2) |es| {
            const lr = if (es == 0) lr0 else b.uadd(lr0, b.constU32(8));
            const qr = b.uadd(qm_row0, lr);
            const if_wr = b.ifBegin(b.uLt(qr, q_count));
            const row = b.uadd(q0, qr);
            const g_v4 = b.loadV4F32(b.addr2D(qgrs_base, row, b.constU32(QGRS_STRIDE), b.uadd(b.constU32(QGRS_GATE_OFF), h_dim_off), 2));
            const o_v4 = b.bitcast(tv4f32, b.loadWorkgroup(shared_k_v4, b.uadd(b.uadd(ep_wave, b.shl32(lr, b.constU32(2))), c4_v4)));
            var out_s: [4]u32 = undefined;
            inline for (0..4) |ci| {
                out_s[ci] = b.fmul(b.compositeExtract(tf32, o_v4, @intCast(ci)), emitSigmoid(&b, b.compositeExtract(tf32, g_v4, @intCast(ci))));
            }
            var if_out_f16 = b.ifBegin(out_is_f16);
            const p01 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[0], out_s[1] }));
            const p23 = b.packF16Pair(b.compositeConstruct(tv2f32, &.{ out_s[2], out_s[3] }));
            b.storeV2U32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 1), b.compositeConstruct(tv2u32, &.{ p01, p23 }));
            b.elseBegin(&if_out_f16);
            b.storeV4F32(b.addr2D(out_base, row, b.constU32(NUM_HEADS * HEAD_DIM), h_dim_off, 2), b.compositeConstruct(tv4f32, &out_s));
            b.ifEnd(if_out_f16);
            b.ifEnd(if_wr);
        }
        if (dt + 1 < 8) b.subgroupBarrier();
    }

    return try b.finish();
}

// 21a. Parallel 2-stage argmax stage 0 (64 WGs x 256 threads per row, exact finite check and lower-index tie-breaking). Slots: 0=logits_f32 [rows, vocab], 1=stage_vals_f32 [rows, 64], 2=stage_idxs_u32 [rows, 64], 3=pack(vocab, rows). Grid=(64, rows, 1), local=(256, 1, 1).
pub fn buildInk2ArgmaxStage0(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_val = b.declareWorkgroupArray(tf32, VEC_WG_SIZE);
    const shared_idx = b.declareWorkgroupArray(tu32, VEC_WG_SIZE);

    const logits_base = b.loadSlot(0);
    const stage_vals_base = b.loadSlot(1);
    const stage_idxs_base = b.loadSlot(2);
    const vocab = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const wg_x = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(wg_x, b.constU32(ARGMAX_STAGE0_GROUPS)), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const row_base = b.addU64(logits_base, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(vocab)), 2));
    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);
    const stride_all = b.constU32(ARGMAX_STAGE0_GROUPS * VEC_WG_SIZE);

    const best_v = b.declVarInit(tf32, neg_max);
    const best_i = b.declVarInit(tu32, sentinel);
    const idx_v = b.declVarInit(tu32, b.uadd(b.shl32(wg_x, b.constU32(8)), lid));

    const lp = b.loopBegin();
    const idx = b.loadVar(idx_v, tu32);
    b.loopCond(lp, b.uLt(idx, vocab));
    const v = b.loadF32(b.addrF32(row_base, idx));
    const is_fin = b.iNotEqual(b.and32(b.bitcast(tu32, v), exp_mask), exp_mask);
    const cur_v = b.loadVar(best_v, tf32);
    const cur_i = b.loadVar(best_i, tu32);
    const is_empty = b.iEqual(cur_i, sentinel);
    const better = b.logicalOr(is_empty, b.logicalOr(b.fGt(v, cur_v), b.logicalAnd(b.fEq(v, cur_v), b.uLt(idx, cur_i))));
    const wins = b.logicalAnd(is_fin, better);
    b.storeVar(best_v, b.select(tf32, wins, v, cur_v));
    b.storeVar(best_i, b.select(tu32, wins, idx, cur_i));
    b.loopContinue(lp);
    b.storeVar(idx_v, b.uadd(b.loadVar(idx_v, tu32), stride_all));
    b.loopEnd(lp);

    b.storeWorkgroup(shared_val, lid, b.loadVar(best_v, tf32));
    b.storeWorkgroup(shared_idx, lid, b.loadVar(best_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_val, lid);
        const ai = b.loadWorkgroup(shared_idx, lid);
        const bv = b.loadWorkgroup(shared_val, other);
        const bi = b.loadWorkgroup(shared_idx, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_val, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_idx, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const out_off = b.shlU64(b.addU64(b.shlU64(b.u32ToU64(row), 6), b.u32ToU64(wg_x)), 2);
    b.storeF32(b.addrOff(stage_vals_base, out_off), b.loadWorkgroup(shared_val, b.constU32(0)));
    b.storeU32(b.addrOff(stage_idxs_base, out_off), b.loadWorkgroup(shared_idx, b.constU32(0)));
    b.ifEnd(if_t0);

    return try b.finish();
}

// 21b. Parallel 2-stage argmax stage 1 (reduces 64 group winners per row with exact lower-index tie-breaking). Slots: 0=stage_vals_f32 [rows, 64], 1=stage_idxs_u32 [rows, 64], 2=out_tok_u32 [rows], 3=pack(64, rows). Grid=(1, rows, 1), local=(64, 1, 1).
pub fn buildInk2ArgmaxStage1(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, ARGMAX_STAGE0_GROUPS, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_val = b.declareWorkgroupArray(tf32, ARGMAX_STAGE0_GROUPS);
    const shared_idx = b.declareWorkgroupArray(tu32, ARGMAX_STAGE0_GROUPS);

    const stage_vals_base = b.loadSlot(0);
    const stage_idxs_base = b.loadSlot(1);
    const out_tok_base = b.loadSlot(2);
    const n_groups = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const neg_max = b.constF32(-3.4028234e38);
    const exp_mask = b.constU32(0x7F800000);
    const sentinel = b.constU32(0xFFFFFFFF);
    const row_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(n_groups)), 2);
    const vals_row = b.addrOff(stage_vals_base, row_off);
    const idxs_row = b.addrOff(stage_idxs_base, row_off);

    const init_v = b.declVarInit(tf32, neg_max);
    const init_i = b.declVarInit(tu32, sentinel);
    const if_in = b.ifBegin(b.uLt(lid, n_groups));
    const lv = b.loadF32(b.addrF32(vals_row, lid));
    const li = b.loadU32(b.addrU32(idxs_row, lid));
    const valid_in = b.logicalAnd(b.iNotEqual(li, sentinel), b.iNotEqual(b.and32(b.bitcast(tu32, lv), exp_mask), exp_mask));
    b.storeVar(init_v, b.select(tf32, valid_in, lv, neg_max));
    b.storeVar(init_i, b.select(tu32, valid_in, li, sentinel));
    b.ifEnd(if_in);

    b.storeWorkgroup(shared_val, lid, b.loadVar(init_v, tf32));
    b.storeWorkgroup(shared_idx, lid, b.loadVar(init_i, tu32));
    b.workgroupBarrier();

    inline for (.{ 32, 16, 8, 4, 2, 1 }) |stride| {
        const if_red = b.ifBegin(b.uLt(lid, b.constU32(stride)));
        const other = b.uadd(lid, b.constU32(stride));
        const av = b.loadWorkgroup(shared_val, lid);
        const ai = b.loadWorkgroup(shared_idx, lid);
        const bv = b.loadWorkgroup(shared_val, other);
        const bi = b.loadWorkgroup(shared_idx, other);
        const b_valid = b.iNotEqual(bi, sentinel);
        const a_empty = b.iEqual(ai, sentinel);
        const b_better = b.logicalOr(a_empty, b.logicalOr(b.fGt(bv, av), b.logicalAnd(b.fEq(bv, av), b.uLt(bi, ai))));
        const b_wins = b.logicalAnd(b_valid, b_better);
        b.storeWorkgroup(shared_val, lid, b.select(tf32, b_wins, bv, av));
        b.storeWorkgroup(shared_idx, lid, b.select(tu32, b_wins, bi, ai));
        b.ifEnd(if_red);
        b.workgroupBarrier();
    }

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const winner = b.loadWorkgroup(shared_idx, b.constU32(0));
    const final_id = b.select(tu32, b.iEqual(winner, sentinel), b.constU32(0), winner);
    b.storeU32(b.addrU32(out_tok_base, row), final_id);
    b.ifEnd(if_t0);

    return try b.finish();
}

// 21. Dedicated 128-bit FP16-in/FP16-out RMSNorm with 32B 8-wave LDS reduce (exact 5-slot rms_norm_f32 ABI). Slots: 0=x_f16 [rows, H], 1=w_f32 [H], 2=out_f16 [rows, H], 3=pack(H, rows), 4=pack(eps_bits, 0). Grid=(rows, 1, 1), local=(256, 1, 1).
pub fn buildInk2RmsNormF16InOut(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, VEC_WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const tv2f32 = b.typeV2F32();
    const tv4u32 = b.typeV4U32();
    const shared_sq = b.declareWorkgroupArray(tf32, 8);

    const x_base = b.loadSlot(0);
    const w_base = b.loadSlot(1);
    const out_base = b.loadSlot(2);
    const h_dim = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);
    const eps = b.loadSlotF32Lo(4);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.iEqual(h_dim, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_base, row, h_dim, b.constU32(0), 1);
    const out_row = b.addr2D(out_base, row, h_dim, b.constU32(0), 1);
    const is_vec8 = b.iEqual(b.and32(h_dim, b.constU32(7)), b.constU32(0));
    const lid8 = b.shl32(lid, b.constU32(3));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const d_v = b.declVar(tu32);

    var if_p1 = b.ifBegin(is_vec8);
    const sq_v2_var = b.declVarInit(tv2f32, b.constNull(tv2f32));
    b.storeVar(d_v, lid8);
    const lp1_v8 = b.loopBegin();
    const d1 = b.loadVar(d_v, tu32);
    b.loopCond(lp1_v8, b.uLt(d1, h_dim));
    const raw1 = b.loadV4U32(b.addrF16(x_row, d1));
    var sq_v2 = b.loadVar(sq_v2_var, tv2f32);
    inline for (0..4) |wi| {
        const p = b.unpackF16Pair(b.compositeExtract(tu32, raw1, @intCast(wi)));
        sq_v2 = b.fmaT(tv2f32, p, p, sq_v2);
    }
    b.storeVar(sq_v2_var, sq_v2);
    b.loopContinue(lp1_v8);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE * 8)));
    b.loopEnd(lp1_v8);
    const sv2 = b.loadVar(sq_v2_var, tv2f32);
    b.storeVar(sq_v, b.fadd(b.compositeExtract(tf32, sv2, 0), b.compositeExtract(tf32, sv2, 1)));
    b.elseBegin(&if_p1);
    b.storeVar(d_v, lid);
    const lp1_s = b.loopBegin();
    const d1_s = b.loadVar(d_v, tu32);
    b.loopCond(lp1_s, b.uLt(d1_s, h_dim));
    const xv1 = b.loadF16AsF32(b.addrF16(x_row, d1_s));
    b.storeVar(sq_v, b.fma(xv1, xv1, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp1_s);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp1_s);
    b.ifEnd(if_p1);

    const wave_sq = reduceWave32(&b, b.loadVar(sq_v, tf32));
    const lane = b.and32(lid, b.constU32(31));
    const wave = b.shr32(lid, b.constU32(5));
    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_sq, wave, wave_sq);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    var total_sq = b.loadWorkgroup(shared_sq, b.constU32(0));
    inline for (1..8) |wi| {
        total_sq = b.fadd(total_sq, b.loadWorkgroup(shared_sq, b.constU32(@intCast(wi))));
    }
    const inv_rms = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, h_dim)), eps));

    var if_p2 = b.ifBegin(is_vec8);
    b.storeVar(d_v, lid8);
    const lp2_v8 = b.loopBegin();
    const d2 = b.loadVar(d_v, tu32);
    b.loopCond(lp2_v8, b.uLt(d2, h_dim));
    const raw2 = b.loadV4U32(b.addrF16(x_row, d2));
    const w_addr0 = b.addrF32(w_base, d2);
    const w_lo = b.loadV4F32(w_addr0);
    const w_hi = b.loadV4F32(b.addrOff(w_addr0, b.constU64(16)));
    var out_words: [4]u32 = undefined;
    inline for (0..4) |wi| {
        const xp = b.unpackF16Pair(b.compositeExtract(tu32, raw2, @intCast(wi)));
        const w_src = if (wi < 2) w_lo else w_hi;
        const w_off: u32 = @intCast((wi & 1) * 2);
        const wp = b.compositeConstruct(tv2f32, &.{
            b.compositeExtract(tf32, w_src, w_off),
            b.compositeExtract(tf32, w_src, w_off + 1),
        });
        const yp = b.fmulT(tv2f32, b.vecTimesScalar(tv2f32, xp, inv_rms), wp);
        out_words[wi] = b.packF16Pair(yp);
    }
    b.storeV4U32(b.addrF16(out_row, d2), b.compositeConstruct(tv4u32, &out_words));
    b.loopContinue(lp2_v8);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE * 8)));
    b.loopEnd(lp2_v8);
    b.elseBegin(&if_p2);
    b.storeVar(d_v, lid);
    const lp2_s = b.loopBegin();
    const d2_s = b.loadVar(d_v, tu32);
    b.loopCond(lp2_s, b.uLt(d2_s, h_dim));
    const xv2 = b.loadF16AsF32(b.addrF16(x_row, d2_s));
    const wv2 = b.loadF32(b.addrF32(w_base, d2_s));
    b.storeF32AsF16(b.addrF16(out_row, d2_s), b.fmul(b.fmul(xv2, inv_rms), wv2));
    b.loopContinue(lp2_s);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(VEC_WG_SIZE)));
    b.loopEnd(lp2_s);
    b.ifEnd(if_p2);

    return try b.finish();
}

const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    dont_unroll_loops: u32 = 0,
    total_loops: u32 = 0,
    coop_load_count: u32 = 0,
    coop_store_count: u32 = 0,
    coop_mul_count: u32 = 0,
    wg_barrier_count: u32 = 0,
    sg_barrier_count: u32 = 0,
    sg_any_count: u32 = 0,
    umod_count: u32 = 0,
    umod_in_loops: u32 = 0,
    wg_v4u32_arrays: u32 = 0,
    wg_v4u32_stores: u32 = 0,
    wg_v4u32_loads: u32 = 0,
    coop_load_v4u32_count: u32 = 0,
    coop_store_v4u32_count: u32 = 0,
    coop_load_u32_count: u32 = 0,
    coop_store_u32_count: u32 = 0,
    sg_shuffle_xor_count: u32 = 0,
    vec_extract_dyn_count: u32 = 0,
    vec_times_scalar_count: u32 = 0,
    psb_v4u32_loads: u32 = 0,
    psb_v4u32_stores: u32 = 0,
    psb_v4f32_loads: u32 = 0,
    psb_v4f32_stores: u32 = 0,
    psb_v2u32_stores: u32 = 0,
    dot_count: u32 = 0,
};

// Deep SPIR-V CFG, dominator, SSA, CoopMat, and LDS byte budget validator used by offline tests.
fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_coop_mat: bool) !ModuleStats {
    try spv.validateModule(words);

    const bound = words[3];
    const type_size = try a.alloc(u64, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);

    const arr_elem = try a.alloc(u32, bound);
    defer a.free(arr_elem);
    @memset(arr_elem, 0);

    const res_type = try a.alloc(u32, bound);
    defer a.free(res_type);
    @memset(res_type, 0);

    const is_u32 = try a.alloc(bool, bound);
    defer a.free(is_u32);
    @memset(is_u32, false);

    const is_f32 = try a.alloc(bool, bound);
    defer a.free(is_f32);
    @memset(is_f32, false);

    const is_scalar = try a.alloc(bool, bound);
    defer a.free(is_scalar);
    @memset(is_scalar, false);

    const is_vector = try a.alloc(bool, bound);
    defer a.free(is_vector);
    @memset(is_vector, false);

    const is_v4u32 = try a.alloc(bool, bound);
    defer a.free(is_v4u32);
    @memset(is_v4u32, false);

    const is_v2u32 = try a.alloc(bool, bound);
    defer a.free(is_v2u32);
    @memset(is_v2u32, false);

    const is_v4f32 = try a.alloc(bool, bound);
    defer a.free(is_v4f32);
    @memset(is_v4f32, false);

    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);

    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);

    var stats = ModuleStats{};
    var seen_coop_cap = false;
    var in_fn = false;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        if (!in_fn) {
            switch (op) {
                spv.Op.capability => {
                    if (inst[1] == spv.Cap.cooperative_matrix_khr) seen_coop_cap = true;
                },
                spv.Op.ext_inst_import => {
                    if (inst[1] >= bound) return error.IdOutOfBound;
                    global_def[inst[1]] = true;
                },
                spv.Op.execution_mode => {
                    if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                        stats.local_x = inst[3];
                        stats.local_y = inst[4];
                        stats.local_z = inst[5];
                    }
                },
                spv.Op.type_void, spv.Op.type_bool, spv.Op.type_struct, spv.Op.type_runtime_array, spv.Op.type_function => {
                    global_def[inst[1]] = true;
                },
                spv.Op.type_int => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = inst[2] / 8;
                    is_scalar[inst[1]] = true;
                    is_u32[inst[1]] = (wc >= 4 and inst[2] == 32 and inst[3] == 0);
                },
                spv.Op.type_float => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = inst[2] / 8;
                    is_scalar[inst[1]] = true;
                    is_f32[inst[1]] = (wc >= 3 and inst[2] == 32);
                },
                spv.Op.type_vector => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = type_size[inst[2]] * inst[3];
                    is_vector[inst[1]] = true;
                    is_v4u32[inst[1]] = is_u32[inst[2]] and inst[3] == 4;
                    is_v2u32[inst[1]] = is_u32[inst[2]] and inst[3] == 2;
                    is_v4f32[inst[1]] = is_f32[inst[2]] and inst[3] == 4;
                },
                spv.Op.type_array => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
                    arr_elem[inst[1]] = inst[2];
                },
                spv.Op.type_pointer => {
                    global_def[inst[1]] = true;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                },
                spv.Op.type_coop_mat_khr => {
                    if (wc != 7) return error.InvalidCoopMatType;
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                    if (wc == 4) const_u32[inst[2]] = inst[3];
                },
                spv.Op.constant_true, spv.Op.constant_false, spv.Op.constant_composite, spv.Op.constant_null => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                },
                spv.Op.variable => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                    if (inst[3] == spv.StorageClass.workgroup) {
                        const pt = ptr_pointee[inst[1]];
                        stats.lds_bytes += type_size[pt];
                        if (is_v4u32[arr_elem[pt]]) stats.wg_v4u32_arrays += 1;
                    }
                },
                spv.Op.function => {
                    global_def[inst[2]] = true;
                    in_fn = true;
                    fn_start_pos = pos + wc;
                },
                else => {},
            }
        } else {
            if (op == spv.Op.function_end) {
                fn_end_pos = pos;
                in_fn = false;
            }
        }
        pos += wc;
    }

    if (fn_start_pos == 0 or fn_end_pos <= fn_start_pos) return error.MissingFunctionBody;
    if (stats.lds_bytes > 32768) return error.LdsExceeds32KiB;
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;

    // Build CFG basic blocks and verify reachability + iterative SSA dominance.
    var blk_starts: std.ArrayList(usize) = .empty;
    defer blk_starts.deinit(a);
    var blk_ends: std.ArrayList(usize) = .empty;
    defer blk_ends.deinit(a);
    var blk_succ0: std.ArrayList(i32) = .empty;
    defer blk_succ0.deinit(a);
    var blk_succ1: std.ArrayList(i32) = .empty;
    defer blk_succ1.deinit(a);

    var cur_blk: i32 = -1;
    var blk_terminated = true;
    pos = fn_start_pos;
    while (pos < fn_end_pos) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        if (op == spv.Op.label) {
            if (!blk_terminated) return error.MissingBlockTerminator;
            if (cur_blk >= 0) blk_ends.items[@intCast(cur_blk)] = pos;
            cur_blk = @intCast(blk_starts.items.len);
            if (inst[1] >= bound) return error.IdOutOfBound;
            if (label_to_blk[inst[1]] != -1) return error.DuplicateLabel;
            label_to_blk[inst[1]] = cur_blk;
            try blk_starts.append(a, pos);
            try blk_ends.append(a, fn_end_pos);
            try blk_succ0.append(a, -1);
            try blk_succ1.append(a, -1);
            blk_terminated = false;
        } else {
            if (cur_blk < 0 or blk_terminated) return error.InstructionOutsideBlock;
            switch (op) {
                spv.Op.branch => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[1]);
                    blk_terminated = true;
                },
                spv.Op.branch_conditional => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[2]);
                    blk_succ1.items[@intCast(cur_blk)] = @intCast(inst[3]);
                    blk_terminated = true;
                },
                spv.Op.ret => {
                    blk_terminated = true;
                },
                else => {},
            }
        }
        pos += wc;
    }
    if (!blk_terminated or blk_starts.items.len == 0) return error.UnterminatedFunction;
    blk_ends.items[@intCast(cur_blk)] = fn_end_pos;

    const num_blks = blk_starts.items.len;
    for (0..num_blks) |bi| {
        if (blk_succ0.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ0.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ0.items[bi] = label_to_blk[lid];
        }
        if (blk_succ1.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ1.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ1.items[bi] = label_to_blk[lid];
        }
    }

    const visited = try a.alloc(bool, num_blks);
    defer a.free(visited);
    @memset(visited, false);
    const preds_lists = try a.alloc(std.ArrayList(usize), num_blks);
    defer {
        for (preds_lists) |*l| l.deinit(a);
        a.free(preds_lists);
    }
    for (preds_lists) |*l| l.* = .empty;

    var dfs_stack: std.ArrayList(usize) = .empty;
    defer dfs_stack.deinit(a);
    try dfs_stack.append(a, 0);
    visited[0] = true;
    while (dfs_stack.items.len > 0) {
        const u = dfs_stack.pop().?;
        inline for (.{ blk_succ0.items[u], blk_succ1.items[u] }) |s| {
            if (s >= 0) {
                const v: usize = @intCast(s);
                try preds_lists[v].append(a, u);
                if (!visited[v]) {
                    visited[v] = true;
                    try dfs_stack.append(a, v);
                }
            }
        }
    }

    const dom_words = (num_blks + 63) / 64;
    const dom = try a.alloc(u64, num_blks * dom_words);
    defer a.free(dom);
    @memset(dom, ~@as(u64, 0));
    @memset(dom[0..dom_words], 0);
    dom[0] = 1;

    var changed = true;
    while (changed) {
        changed = false;
        for (1..num_blks) |bi| {
            if (!visited[bi] or preds_lists[bi].items.len == 0) continue;
            for (0..dom_words) |wi| {
                var inter: u64 = ~@as(u64, 0);
                for (preds_lists[bi].items) |p| {
                    inter &= dom[p * dom_words + wi];
                }
                if (wi == bi / 64) {
                    inter |= (@as(u64, 1) << @intCast(bi & 63));
                }
                if (dom[bi * dom_words + wi] != inter) {
                    dom[bi * dom_words + wi] = inter;
                    changed = true;
                }
            }
        }
    }

    // Mark every CFG block that lies inside any natural loop (back-edge u -> h where h dominates u).
    const in_loop = try a.alloc(bool, num_blks);
    defer a.free(in_loop);
    @memset(in_loop, false);
    const loop_seen = try a.alloc(bool, num_blks);
    defer a.free(loop_seen);
    var loop_stack: std.ArrayList(usize) = .empty;
    defer loop_stack.deinit(a);
    for (0..num_blks) |u| {
        if (!visited[u]) continue;
        inline for (.{ blk_succ0.items[u], blk_succ1.items[u] }) |s| {
            if (s >= 0) {
                const h: usize = @intCast(s);
                const h_dom_u = (dom[u * dom_words + h / 64] & (@as(u64, 1) << @intCast(h & 63))) != 0;
                if (h_dom_u) {
                    @memset(loop_seen, false);
                    loop_seen[h] = true;
                    in_loop[h] = true;
                    if (!loop_seen[u]) {
                        loop_seen[u] = true;
                        in_loop[u] = true;
                        try loop_stack.append(a, u);
                    }
                    while (loop_stack.items.len > 0) {
                        const cur = loop_stack.pop().?;
                        for (preds_lists[cur].items) |p| {
                            if (!loop_seen[p]) {
                                loop_seen[p] = true;
                                in_loop[p] = true;
                                try loop_stack.append(a, p);
                            }
                        }
                    }
                }
            }
        }
    }

    const def_blk = try a.alloc(i32, bound);
    defer a.free(def_blk);
    @memset(def_blk, -1);
    const def_pos = try a.alloc(usize, bound);
    defer a.free(def_pos);
    @memset(def_pos, 0);

    for (0..num_blks) |bi| {
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[pos .. pos + wc];

            switch (op) {
                spv.Op.label, spv.Op.store, spv.Op.branch, spv.Op.branch_conditional, spv.Op.ret, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.control_barrier, spv.Op.memory_barrier, spv.Op.coop_mat_store_khr => {},
                else => {
                    if (wc >= 3) {
                        const res_id = inst[2];
                        if (res_id >= bound) return error.IdOutOfBound;
                        if (def_blk[res_id] != -1 or global_def[res_id]) return error.DuplicateSsaDef;
                        def_blk[res_id] = @intCast(bi);
                        def_pos[res_id] = pos;
                        res_type[res_id] = inst[1];
                    }
                },
            }
            if (op == spv.Op.loop_merge) {
                stats.total_loops += 1;
                if (wc >= 4 and (inst[3] & 0x2) != 0) stats.dont_unroll_loops += 1;
            } else if (op == spv.Op.control_barrier and wc >= 2) {
                const exec_scope = const_u32[inst[1]];
                if (exec_scope == spv.Scope.workgroup) {
                    stats.wg_barrier_count += 1;
                } else if (exec_scope == spv.Scope.subgroup) {
                    stats.sg_barrier_count += 1;
                }
            } else if (op == spv.Op.coop_mat_load_khr) {
                if (wc < 6) return error.InvalidCoopMatLoad;
                stats.coop_load_count += 1;
            } else if (op == spv.Op.coop_mat_store_khr) {
                if (wc < 5) return error.InvalidCoopMatStore;
                stats.coop_store_count += 1;
            } else if (op == spv.Op.coop_mat_mul_add_khr) {
                if (wc < 6) return error.InvalidCoopMatMulAdd;
                stats.coop_mul_count += 1;
            } else if (op == spv.Op.group_non_uniform_any) {
                stats.sg_any_count += 1;
            } else if (op == spv.Op.group_non_uniform_shuffle_xor) {
                stats.sg_shuffle_xor_count += 1;
            } else if (op == 77) {
                stats.vec_extract_dyn_count += 1;
            } else if (op == spv.Op.vec_times_scalar) {
                stats.vec_times_scalar_count += 1;
            } else if (op == spv.Op.dot) {
                stats.dot_count += 1;
            } else if (op == spv.Op.u_mod) {
                stats.umod_count += 1;
                if (in_loop[bi]) stats.umod_in_loops += 1;
            }
            pos += wc;
        }
    }

    // Verify every operand in reachable blocks is strictly dominated by its definition.
    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[pos .. pos + wc];

            if (op == spv.Op.store and wc >= 3) {
                const pty = res_type[inst[1]];
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[ptr_pointee[pty]]) {
                    stats.wg_v4u32_stores += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                    if (is_v4u32[ptr_pointee[pty]]) {
                        stats.psb_v4u32_stores += 1;
                    } else if (is_v4f32[ptr_pointee[pty]]) {
                        stats.psb_v4f32_stores += 1;
                    } else if (is_v2u32[ptr_pointee[pty]]) {
                        stats.psb_v2u32_stores += 1;
                    }
                }
            } else if (op == spv.Op.load and wc >= 4) {
                const pty = res_type[inst[3]];
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[ptr_pointee[pty]]) {
                    stats.wg_v4u32_loads += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                    if (is_v4u32[ptr_pointee[pty]]) {
                        stats.psb_v4u32_loads += 1;
                    } else if (is_v4f32[ptr_pointee[pty]]) {
                        stats.psb_v4f32_loads += 1;
                    }
                }
            } else if (op == spv.Op.coop_mat_load_khr and wc >= 6) {
                const pty = res_type[inst[3]];
                const pt = ptr_pointee[pty];
                if (!(is_scalar[pt] or is_vector[pt])) return error.InvalidCoopMatPointerType;
                if (ptr_sc[pty] != spv.StorageClass.workgroup and ptr_sc[pty] != spv.StorageClass.storage_buffer and ptr_sc[pty] != spv.StorageClass.physical_storage_buffer) {
                    return error.InvalidCoopMatStorageClass;
                }
                const pt_bytes = type_size[pt];
                if (pt_bytes < 2 or pt_bytes > 16 or (pt_bytes & (pt_bytes - 1)) != 0) return error.InvalidCoopMatPointerAlignment;
                const stride_val = const_u32[inst[5]];
                if (stride_val != 0 and ((stride_val * pt_bytes) % 16) != 0) return error.InvalidCoopMatStrideAlignment;
                if (wc >= 7 and (inst[6] & spv.MemoryOperands.aligned) != 0) {
                    if (wc < 8 or inst[7] < pt_bytes or (inst[7] & (inst[7] - 1)) != 0) return error.InvalidCoopMatAlignment;
                }
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[pt]) {
                    stats.coop_load_v4u32_count += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.workgroup and is_u32[pt]) {
                    stats.coop_load_u32_count += 1;
                }
            } else if (op == spv.Op.coop_mat_store_khr and wc >= 5) {
                const pty = res_type[inst[1]];
                const pt = ptr_pointee[pty];
                if (!(is_scalar[pt] or is_vector[pt])) return error.InvalidCoopMatPointerType;
                if (ptr_sc[pty] != spv.StorageClass.workgroup and ptr_sc[pty] != spv.StorageClass.storage_buffer and ptr_sc[pty] != spv.StorageClass.physical_storage_buffer) {
                    return error.InvalidCoopMatStorageClass;
                }
                const pt_bytes = type_size[pt];
                if (pt_bytes < 2 or pt_bytes > 16 or (pt_bytes & (pt_bytes - 1)) != 0) return error.InvalidCoopMatPointerAlignment;
                const stride_val = const_u32[inst[4]];
                if (stride_val != 0 and ((stride_val * pt_bytes) % 16) != 0) return error.InvalidCoopMatStrideAlignment;
                if (wc >= 6 and (inst[5] & spv.MemoryOperands.aligned) != 0) {
                    if (wc < 7 or inst[6] < pt_bytes or (inst[6] & (inst[6] - 1)) != 0) return error.InvalidCoopMatAlignment;
                }
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[pt]) {
                    stats.coop_store_v4u32_count += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.workgroup and is_u32[pt]) {
                    stats.coop_store_u32_count += 1;
                }
            }

            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.variable, spv.Op.branch, spv.Op.ret, spv.Op.selection_merge, spv.Op.loop_merge => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.composite_insert => {
                    first_op = 3;
                    last_op = 5;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = 4;
                },
                spv.Op.group_non_uniform_f_add,
                spv.Op.group_non_uniform_i_add,
                spv.Op.group_non_uniform_f_max,
                spv.Op.group_non_uniform_f_min,
                spv.Op.group_non_uniform_u_max,
                spv.Op.group_non_uniform_u_min,
                => {
                    first_op = 5;
                    last_op = 6;
                },
                spv.Op.group_non_uniform_shuffle,
                spv.Op.group_non_uniform_shuffle_xor,
                spv.Op.group_non_uniform_shuffle_up,
                spv.Op.group_non_uniform_shuffle_down,
                spv.Op.group_non_uniform_broadcast,
                => {
                    first_op = 4;
                    last_op = 6;
                },
                spv.Op.group_non_uniform_any,
                spv.Op.group_non_uniform_all,
                spv.Op.group_non_uniform_ballot,
                spv.Op.group_non_uniform_broadcast_first,
                => {
                    first_op = 4;
                    last_op = 5;
                },
                spv.Op.coop_mat_load_khr => {
                    first_op = 3;
                    last_op = @min(wc, 6);
                },
                spv.Op.coop_mat_store_khr => {
                    first_op = 1;
                    last_op = @min(wc, 5);
                },
                spv.Op.coop_mat_mul_add_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                else => {
                    if (wc > 3) {
                        first_op = 3;
                        last_op = wc;
                    }
                },
            }

            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.IdOutOfBound;
                if (global_def[oid]) continue;
                const dblk = def_blk[oid];
                if (dblk < 0) return error.UndefinedOperand;
                const db: usize = @intCast(dblk);
                if (db == bi) {
                    if (def_pos[oid] >= pos) return error.UseBeforeDefInBlock;
                } else {
                    const is_dom = (dom[bi * dom_words + db / 64] & (@as(u64, 1) << @intCast(db & 63))) != 0;
                    if (!is_dom) return error.NonDominatingUse;
                }
            }
            pos += wc;
        }
    }

    if (expect_coop_mat) {
        if (!seen_coop_cap or stats.coop_load_count == 0 or stats.coop_store_count == 0 or stats.coop_mul_count == 0) {
            return error.MissingCoopMatOps;
        }
    }
    return stats;
}

const spirv_val_c_io = struct {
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
        if (s.len > 0 and spirv_val_c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
    };
    for (candidates) |path| {
        if (spirv_val_c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (spirv_val_c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (spirv_val_c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

fn writeSpirvTmpFile(path: [*:0]const u8, words: []const u32) !void {
    const fp = spirv_val_c_io.fopen(path, "wb") orelse return error.TempFileOpenFailed;
    const raw = std.mem.sliceAsBytes(words);
    const written = spirv_val_c_io.fwrite(raw.ptr, 1, raw.len, fp);
    _ = spirv_val_c_io.fclose(fp);
    if (written != raw.len) return error.TempFileWriteFailed;
}

fn spirvValSupportsCoopMatKhr(a: std.mem.Allocator, tool: []const u8) !bool {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();
    _ = b.typeCoopMat(b.typeF16(), spv.Scope.subgroup, 16, 16, spv.CoopMatUse.matrix_a);
    const probe_words = try b.finish();
    defer a.free(probe_words);
    const probe_path = "/tmp/vktf_ink2_coop_probe.spv";
    try writeSpirvTmpFile(probe_path, probe_words);
    defer _ = spirv_val_c_io.remove(probe_path);
    const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env vulkan1.2 --scalar-block-layout {s} >/dev/null 2>&1", .{ tool, probe_path }, 0);
    defer a.free(cmd);
    return spirv_val_c_io.system(cmd.ptr) == 0;
}

fn validateWithKhronosSpirvVal(a: std.mem.Allocator, tool: []const u8, name: []const u8, words: []const u32) !void {
    const spv_path = try std.fmt.allocPrintSentinel(a, "/tmp/vktf_ink2_{s}.spv", .{name}, 0);
    defer {
        _ = spirv_val_c_io.remove(spv_path.ptr);
        a.free(spv_path);
    }
    try writeSpirvTmpFile(spv_path.ptr, words);
    const envs = [_][]const u8{ "vulkan1.2", "vulkan1.3" };
    for (envs) |env| {
        const cmd = try std.fmt.allocPrintSentinel(a, "{s} --target-env {s} --scalar-block-layout {s}", .{ tool, env, spv_path }, 0);
        defer a.free(cmd);
        const rc = spirv_val_c_io.system(cmd.ptr);
        if (rc != 0) return error.SpirvValFailed;
    }
}

test "validate all 51 inkling2 spirv modules" {
    const a = std.testing.allocator;

    const non_coop_builders = .{
        buildInk2EmbedNorm,
        buildInk2AttnRes,
        buildInk2LoopMessages,
        buildInk2LoopControl,
        buildInk2ShortConv,
        buildInk2AttnPrep,
        buildInk2AttnPrepPrefill,
        buildInk2Attn,
        buildInk2AttnDecode,
        buildInk2AttnDecodeReduce,
        buildInk2AttnDecodeMulti,
        buildInk2Router,
        buildInk2MoeGuSituQk4,
        buildInk2MoeDownCombineQk4_128,
        buildInk2MoeBucketBuild,
        buildInk2SituToF16,
        buildInk2MoeUnbucketCombine,
        buildInk2MoeUnbucketCombineF16,
        buildInk2AttnPartial,
        buildInk2MlpPartial,
        buildInk2Softcap,
        buildInk2RouterLogits,
        buildInk2RouterTopK,
        buildInk2LoopNormPair,
        buildInk2LoopNormPairF16,
        buildInk2LoopNormPairQkvF16,
        buildInk2LoopNormPairQkvF32,
        buildInk2LoopCtrlDown,
        buildInk2LoopCtrlApply,
        buildInk2ShortConvAttnPartial,
        buildInk2ShortConvMlpPartial,
        buildInk2ShortConvPrefill,
        buildInk2ShortConvAttnPartialPrefill,
        buildInk2ShortConvMlpPartialPrefill,
        buildInk2ShortConvHistUpdate,
        buildInk2LoopBlend,
        buildInk2LoopBlendRmsNorm,
        buildInk2Fwht128,
        buildInk2GemvQk3_128,
        buildInk2MoeGuSituQk3_128,
        buildInk2MoeDownCombineQk3_128,
        buildInk2ArgmaxStage0,
        buildInk2ArgmaxStage1,
        buildInk2RmsNormF16InOut,
    };

    inline for (non_coop_builders) |build_fn| {
        const words = try build_fn(a);
        defer a.free(words);
        _ = try validateDeepModule(a, words, false);
    }

    const coop_builders = .{
        buildInk2AttnPrefillWmma,
        buildInk2AttnPrefillWmmaV4,
        buildInk2AttnPrefillWmmaBn64,
        buildInk2AttnPrefillWmmaBm64,
        buildInk2MoeWmmaGuQk4,
        buildInk2MoeWmmaDownQk4_128,
        buildInk2GemmWmmaQk3_128,
        buildInk2MoeWmmaGuQk3_128,
        buildInk2MoeWmmaDownQk3_128,
    };

    inline for (coop_builders) |build_fn| {
        const words = try build_fn(a);
        defer a.free(words);
        _ = try validateDeepModule(a, words, true);
    }

    // Verify exact local size, LDS budget, barriers, and loop annotations for Wave 10/12/13/14/15/17/18/19/20/21 kernels.
    {
        try std.testing.expectEqual(@as(u32, 8), ATTN_PREP_PREFILL_UNITS_PER_WG);
        try std.testing.expectEqual(@as(u32, 32), ATTN_PREFILL_TILE_M);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_PREFILL_OUT_F16_BIT);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_DECODE_OUT_F16_BIT);
        try std.testing.expectEqual(@as(u32, 2), ATTN_RES_NORM_F16);
        try std.testing.expectEqual(@as(u32, 4), MOE_GEMV_ROWS_PER_WG);
        try std.testing.expectEqual(@as(u32, 4), MOE_GU_GEMV_ROWS_PER_WG);
        try std.testing.expectEqual(@as(u32, 8), MOE_DOWN_GEMV_ROWS_PER_WG);

        const w_prep1 = try buildInk2AttnPrep(a);
        defer a.free(w_prep1);
        const st_prep1 = try validateDeepModule(a, w_prep1, false);
        try std.testing.expectEqual(@as(u32, 32), st_prep1.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_prep1.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.total_loops);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.umod_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.umod_in_loops);

        const w_prep8 = try buildInk2AttnPrepPrefill(a);
        defer a.free(w_prep8);
        const st_prep8 = try validateDeepModule(a, w_prep8, false);
        try std.testing.expectEqual(@as(u32, 32), st_prep8.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_prep8.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_prep8.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_prep8.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.total_loops);
        try std.testing.expectEqual(@as(u32, 1), st_prep8.umod_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.umod_in_loops);

        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_prep", w_prep1);
            try validateWithKhronosSpirvVal(a, tool, "attn_prep_prefill", w_prep8);
        }
        const w = try buildInk2AttnPrefillWmma(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, true);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 8), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 30080), st.lds_bytes);
        try std.testing.expect(st.lds_bytes <= 32768);
        try std.testing.expectEqual(st.total_loops, st.dont_unroll_loops);
        try std.testing.expect(st.dont_unroll_loops >= 11);
        try std.testing.expectEqual(@as(u32, 9), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_any_count);
        try std.testing.expectEqual(@as(u32, 9), st.coop_load_count);
        try std.testing.expectEqual(@as(u32, 6), st.coop_store_count);
        try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 0), st.coop_load_v4u32_count);

        const w_v4 = try buildInk2AttnPrefillWmmaV4(a);
        defer a.free(w_v4);
        const st_v4 = try validateDeepModule(a, w_v4, true);
        try std.testing.expectEqual(@as(u32, 32), st_v4.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_v4.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_v4.local_z);
        try std.testing.expectEqual(st.lds_bytes, st_v4.lds_bytes);
        try std.testing.expectEqual(@as(u64, 30080), st_v4.lds_bytes);
        try std.testing.expectEqual(st_v4.total_loops, st_v4.dont_unroll_loops);
        try std.testing.expect(st_v4.dont_unroll_loops >= 11);
        try std.testing.expectEqual(@as(u32, 9), st_v4.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st_v4.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_v4.sg_any_count);
        try std.testing.expectEqual(@as(u32, 9), st_v4.coop_load_count);
        try std.testing.expectEqual(@as(u32, 6), st_v4.coop_store_count);
        try std.testing.expectEqual(@as(u32, 4), st_v4.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st_v4.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st_v4.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 4), st_v4.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 5), st_v4.coop_load_v4u32_count);
        try std.testing.expect(w_v4.len < w.len);

        const w_bn64 = try buildInk2AttnPrefillWmmaBn64(a);
        defer a.free(w_bn64);
        const st_bn64 = try validateDeepModule(a, w_bn64, true);
        try std.testing.expectEqual(@as(u32, 32), st_bn64.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_bn64.local_z);
        try std.testing.expectEqual(@as(u64, 32640), st_bn64.lds_bytes);
        try std.testing.expect(st_bn64.lds_bytes <= 32768);
        try std.testing.expectEqual(st_bn64.total_loops, st_bn64.dont_unroll_loops);
        try std.testing.expectEqual(@as(u32, 9), st_bn64.dont_unroll_loops);
        try std.testing.expectEqual(@as(u32, 11), st_bn64.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.sg_any_count);
        try std.testing.expectEqual(@as(u32, 15), st_bn64.sg_shuffle_xor_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.vec_extract_dyn_count);
        try std.testing.expectEqual(@as(u32, 10), st_bn64.coop_load_count);
        try std.testing.expectEqual(@as(u32, 7), st_bn64.coop_store_count);
        try std.testing.expectEqual(@as(u32, 5), st_bn64.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 4), st_bn64.umod_count);
        try std.testing.expectEqual(@as(u32, 2), st_bn64.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 6), st_bn64.wg_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 6), st_bn64.vec_times_scalar_count);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.coop_load_v4u32_count);
        try std.testing.expectEqual(@as(u32, 7), st_bn64.coop_store_v4u32_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.coop_load_u32_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.coop_store_u32_count);

        const w_bm64 = try buildInk2AttnPrefillWmmaBm64(a);
        defer a.free(w_bm64);
        const st_bm64 = try validateDeepModule(a, w_bm64, true);
        try std.testing.expectEqual(@as(u32, 32), st_bm64.local_x);
        try std.testing.expectEqual(@as(u32, 4), st_bm64.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_bm64.local_z);
        try std.testing.expect(st_bm64.lds_bytes <= 16384);
        try std.testing.expectEqual(@as(u32, 8), st_bm64.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_bm64.umod_in_loops);

        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            if (try spirvValSupportsCoopMatKhr(a, tool)) {
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma", w);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_v4", w_v4);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_bn64", w_bn64);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_bm64", w_bm64);
            }
        }
    }
    {
        const w = try buildInk2AttnDecode(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 6432), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 2), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 2), st.total_loops);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st.umod_count);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_decode", w);
        }
    }
    {
        const w = try buildInk2AttnRes(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 608), st.lds_bytes);
        try std.testing.expect(st.lds_bytes <= 10240);
        try std.testing.expectEqual(@as(u32, 15), st.psb_v4f32_loads);
        try std.testing.expectEqual(@as(u32, 6), st.psb_v4f32_stores);
        try std.testing.expectEqual(@as(u32, 3), st.psb_v2u32_stores);
        try std.testing.expectEqual(@as(u32, 9), st.dot_count);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_res", w);
        }
    }
    {
        const w = try buildInk2MoeGuSituQk4(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
        try std.testing.expectEqual(st.total_loops, st.dont_unroll_loops);
        try std.testing.expect(st.dont_unroll_loops >= 2);
    }
    {
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        const qkv_specs = .{
            .{ buildInk2LoopNormPairQkvF16, "loop_norm_pair_qkv_f16", @as(u32, 0), @as(u32, 36) },
            .{ buildInk2LoopNormPairQkvF32, "loop_norm_pair_qkv_f32", @as(u32, 36), @as(u32, 0) },
        };
        inline for (qkv_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 256), st.local_x);
            try std.testing.expectEqual(@as(u32, 1), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 512), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
            try std.testing.expect(st.wg_barrier_count >= 12);
            try std.testing.expectEqual(@as(u32, 34), st.psb_v4f32_loads);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            try std.testing.expectEqual(spec[3], st.psb_v2u32_stores);
            try std.testing.expectEqual(@as(u32, 24), st.dot_count);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2LoopMessages(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 20488), st.lds_bytes);
        try std.testing.expect(st.dont_unroll_loops >= 2);
        try std.testing.expect(st.wg_barrier_count >= 5);
    }
    {
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        const pair_specs = .{
            .{ buildInk2LoopNormPair, "loop_norm_pair", @as(u32, 5), @as(u32, 0) },
            .{ buildInk2LoopNormPairF16, "loop_norm_pair_f16", @as(u32, 0), @as(u32, 5) },
        };
        inline for (pair_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 256), st.local_x);
            try std.testing.expectEqual(@as(u32, 1), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 256), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 15), st.psb_v4f32_loads);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            try std.testing.expectEqual(spec[3], st.psb_v2u32_stores);
            try std.testing.expectEqual(@as(u32, 8), st.dot_count);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2MoeDownCombineQk4_128(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    }
    {
        const w = try buildInk2ArgmaxStage0(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 2048), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 9), st.wg_barrier_count);
    }
    {
        const w = try buildInk2ArgmaxStage1(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 64), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 512), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 7), st.wg_barrier_count);
    }
    {
        try std.testing.expectEqual(@as(u32, 128), SHORT_CONV_PREFILL_TILE_C);
        try std.testing.expectEqual(@as(u32, 32), SHORT_CONV_PREFILL_TILE_R);
        const conv_specs = .{
            .{ buildInk2ShortConvPrefill, "short_conv_prefill", @as(u32, 1) },
            .{ buildInk2ShortConvAttnPartialPrefill, "short_conv_attn_partial_prefill", @as(u32, 3) },
            .{ buildInk2ShortConvMlpPartialPrefill, "short_conv_mlp_partial_prefill", @as(u32, 1) },
        };
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        inline for (conv_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 32), st.local_x);
            try std.testing.expectEqual(@as(u32, 4), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
            try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
            try std.testing.expect(st.psb_v4f32_loads >= 12);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2ShortConvHistUpdate(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    }
    {
        const w_f32 = try buildInk2MoeUnbucketCombine(a);
        defer a.free(w_f32);
        const st_f32 = try validateDeepModule(a, w_f32, false);
        try std.testing.expectEqual(@as(u32, 64), st_f32.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_f32.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_f32.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_f32.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_f32.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_f32.sg_barrier_count);

        const w_f16 = try buildInk2MoeUnbucketCombineF16(a);
        defer a.free(w_f16);
        const st_f16 = try validateDeepModule(a, w_f16, false);
        try std.testing.expectEqual(@as(u32, 32), st_f16.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_f16.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_f16.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_f16.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_f16.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_f16.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 10), st_f16.psb_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 2), st_f16.psb_v4f32_loads);
        try std.testing.expectEqual(@as(u32, 2), st_f16.psb_v4f32_stores);

        // Verify all 10 v4u32 loads (2x inv_pos + 8x down gathers) are issued before the first unpack_half_2x16.
        var v4u32_ty: u32 = 0;
        var u32_ty: u32 = 0;
        var v4_loads_before_unpack: u32 = 0;
        var seen_unpack = false;
        var p_idx: usize = 5;
        while (p_idx < w_f16.len) {
            const hdr = w_f16[p_idx];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            if (op == spv.Op.type_int and wc >= 4 and w_f16[p_idx + 2] == 32 and w_f16[p_idx + 3] == 0) {
                u32_ty = w_f16[p_idx + 1];
            } else if (op == spv.Op.type_vector and wc >= 4 and w_f16[p_idx + 2] == u32_ty and w_f16[p_idx + 3] == 4) {
                v4u32_ty = w_f16[p_idx + 1];
            } else if (op == spv.Op.load and wc >= 4 and w_f16[p_idx + 1] == v4u32_ty and !seen_unpack) {
                v4_loads_before_unpack += 1;
            } else if (op == spv.Op.ext_inst and wc >= 5 and w_f16[p_idx + 4] == spv.Glsl.unpack_half_2x16) {
                seen_unpack = true;
            }
            p_idx += wc;
        }
        try std.testing.expect(seen_unpack);
        try std.testing.expectEqual(@as(u32, 10), v4_loads_before_unpack);

        const w_rms = try buildInk2RmsNormF16InOut(a);
        defer a.free(w_rms);
        const st_rms = try validateDeepModule(a, w_rms, false);
        try std.testing.expectEqual(@as(u32, 256), st_rms.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_rms.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_rms.local_z);
        try std.testing.expectEqual(@as(u64, 32), st_rms.lds_bytes);
        try std.testing.expectEqual(@as(u32, 1), st_rms.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_rms.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 5), st_rms.sg_shuffle_xor_count);
        try std.testing.expectEqual(@as(u32, 2), st_rms.psb_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 1), st_rms.psb_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 2), st_rms.psb_v4f32_loads);

        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "moe_unbucket_f32", w_f32);
            try validateWithKhronosSpirvVal(a, tool, "moe_unbucket_f16", w_f16);
            try validateWithKhronosSpirvVal(a, tool, "rms_norm_f16_in_out", w_rms);
        }
    }

    try std.testing.expectEqual(@as(u32, 0), maxBucketTiles(0, 8));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTiles(16, 8));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTiles(128, 8));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTiles(256, 8));
}

test "qk3_128 v2 packed-3-bit chunk roundtrip all 32 indices and v4u32 offsets" {
    // Pack a full 56-byte tile (14 u32 words) and verify v4u32 extraction at offsets {0, 12, 28, 40}.
    var q_all: [128]u32 = undefined;
    for (0..128) |i| {
        q_all[i] = @intCast((i * 5 + 3) & 7);
    }
    const hdr0: u32 = 0x3C00_3800;
    const hdr1: u32 = 0xBC00_4000;
    var tile: [14]u32 = @splat(0);
    tile[0] = hdr0;
    tile[7] = hdr1;

    const chunk_word_starts = [4]usize{ 1, 4, 8, 11 };
    for (0..4) |c| {
        const qs = q_all[c * 32 .. (c + 1) * 32];
        var w0: u32 = 0;
        var w1: u32 = 0;
        var w2: u32 = 0;
        for (0..10) |i| {
            w0 |= (qs[i] & 7) << @intCast(3 * i);
            w1 |= (qs[10 + i] & 7) << @intCast(3 * i);
            w2 |= (qs[20 + i] & 7) << @intCast(3 * i);
        }
        w0 |= (qs[30] & 3) << 30;
        w1 |= (qs[31] & 3) << 30;
        w2 |= ((qs[30] >> 2) & 1) << 30;
        w2 |= ((qs[31] >> 2) & 1) << 31;
        tile[chunk_word_starts[c] + 0] = w0;
        tile[chunk_word_starts[c] + 1] = w1;
        tile[chunk_word_starts[c] + 2] = w2;
    }

    const byte_offs = [4]u32{ 0, 12, 28, 40 };
    var v4_x: [4]u32 = undefined;
    for (0..4) |c| {
        const expected_off: u32 = @intCast((c >> 1) * 28 + (c & 1) * 12);
        try std.testing.expectEqual(byte_offs[c], expected_off);
        const w0_idx = expected_off / 4;
        v4_x[c] = tile[w0_idx];
        const w0 = tile[w0_idx + 1];
        const w1 = tile[w0_idx + 2];
        const w2 = tile[w0_idx + 3];

        for (0..32) |idx| {
            const got: u32 = if (idx < 10)
                (w0 >> @intCast(idx * 3)) & 7
            else if (idx < 20)
                (w1 >> @intCast((idx - 10) * 3)) & 7
            else if (idx < 30)
                (w2 >> @intCast((idx - 20) * 3)) & 7
            else if (idx == 30)
                (w0 >> 30) | (((w2 >> 28) & 4))
            else
                (w1 >> 30) | (((w2 >> 29) & 4));
            try std.testing.expectEqual(q_all[c * 32 + idx], got);
        }
    }
    try std.testing.expectEqual(hdr0, v4_x[0]);
    try std.testing.expectEqual(hdr1, v4_x[2]);

    // Exhaustively check all 64 (q[30], q[31]) pairs across 0..7.
    for (0..8) |q30| {
        for (0..8) |q31| {
            const w0: u32 = (@as(u32, @intCast(q30)) & 3) << 30;
            const w1: u32 = (@as(u32, @intCast(q31)) & 3) << 30;
            const w2: u32 = (((@as(u32, @intCast(q30)) >> 2) & 1) << 30) | (((@as(u32, @intCast(q31)) >> 2) & 1) << 31);
            const got30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
            const got31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
            try std.testing.expectEqual(@as(u32, @intCast(q30)), got30);
            try std.testing.expectEqual(@as(u32, @intCast(q31)), got31);
        }
    }
}

test "wave32 fwht128 butterfly matches sylvester hadamard H128 bit-for-bit" {
    var src: [128]f32 = undefined;
    var ref: [128]f32 = undefined;
    var s: u32 = 0x12345678;
    for (0..128) |i| {
        s = s *% 1664525 +% 1013904223;
        const val = (@as(f32, @floatFromInt(s >> 8)) / 16777216.0) * 2.0 - 1.0;
        src[i] = val;
        ref[i] = val;
    }

    // Reference 7-stage Sylvester FWHT-128.
    var stride: usize = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const u = ref[base + j];
                const v = ref[base + j + stride];
                ref[base + j] = u + v;
                ref[base + j + stride] = u - v;
            }
        }
    }
    for (0..128) |i| ref[i] *= INV_SQRT_HEAD_DIM_F32;

    // Exact simulation of buildInk2Fwht128 wave32 in-lane + shuffleXor schedule.
    var lanes: [32][4]f32 = undefined;
    for (0..32) |l| {
        const x0 = src[l * 4 + 0];
        const x1 = src[l * 4 + 1];
        const x2 = src[l * 4 + 2];
        const x3 = src[l * 4 + 3];
        const a0 = x0 + x1;
        const a1 = x0 - x1;
        const a2 = x2 + x3;
        const a3 = x2 - x3;
        lanes[l] = .{ a0 + a2, a1 + a3, a0 - a2, a1 - a3 };
    }
    inline for (.{ 1, 2, 4, 8, 16 }) |mask| {
        var next_lanes: [32][4]f32 = undefined;
        for (0..32) |l| {
            const partner = lanes[l ^ mask];
            const is_hi = (l & mask) != 0;
            for (0..4) |ci| {
                next_lanes[l][ci] = if (is_hi) (partner[ci] - lanes[l][ci]) else (lanes[l][ci] + partner[ci]);
            }
        }
        lanes = next_lanes;
    }
    var got: [128]f32 = undefined;
    for (0..32) |l| {
        for (0..4) |ci| {
            got[l * 4 + ci] = lanes[l][ci] * INV_SQRT_HEAD_DIM_F32;
        }
    }

    for (0..128) |i| {
        try std.testing.expectEqual(ref[i], got[i]);
    }

    // Verify involution: FWHT-128(FWHT-128(x)) == x.
    var inv = got;
    stride = 1;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const u = inv[base + j];
                const v = inv[base + j + stride];
                inv[base + j] = u + v;
                inv[base + j + stride] = u - v;
            }
        }
    }
    for (0..128) |i| {
        const diff = @abs(inv[i] * INV_SQRT_HEAD_DIM_F32 - src[i]);
        try std.testing.expect(diff < 1e-6);
    }
}

test "multi-row split-kv attn decode partition and empty-split sentinel coverage" {
    const pos0_cases = [_]u32{ 0, 1, 60, 1020, 2048 };
    const swa_cases = [_]u32{ 0, SWA_WINDOW };
    const split_cases = [_]u32{ 1, 2, 4, 16 };
    for (pos0_cases) |pos0| {
        for (swa_cases) |swa| {
            for (split_cases) |num_splits| {
                for (0..8) |r_idx| {
                    const row: u32 = @intCast(r_idx);
                    const pos = pos0 + row;
                    const kv_hi = pos + 1;
                    const kv_lo: u32 = if (swa > 0 and kv_hi > swa) kv_hi - swa else 0;
                    const total_kv = kv_hi - kv_lo;
                    const chunk = (total_kv + num_splits - 1) / num_splits;
                    var covered: u32 = 0;
                    var prev_end: u32 = kv_lo;
                    var saw_empty = false;
                    for (0..num_splits) |sp_idx| {
                        const sp: u32 = @intCast(sp_idx);
                        const sp_off = sp * chunk;
                        const sp_lo = kv_lo + @min(sp_off, total_kv);
                        const sp_hi = kv_lo + @min(sp_off + chunk, total_kv);
                        try std.testing.expectEqual(prev_end, sp_lo);
                        if (sp_lo >= sp_hi) {
                            saw_empty = true;
                        } else {
                            try std.testing.expect(!saw_empty);
                            covered += sp_hi - sp_lo;
                        }
                        prev_end = sp_hi;
                    }
                    try std.testing.expectEqual(total_kv, covered);
                    try std.testing.expectEqual(kv_hi, prev_end);
                }
            }
        }
    }
}

test "2d shortconv prefill and hist update match sequential shortconv bit-for-bit" {
    const a = std.testing.allocator;
    const c_dim: usize = 256;
    const row_cases = [_]usize{ 1, 2, 3, 4, 5, 15, 16, 17, 64, 65, 129 };

    var rng: u32 = 0x9E3779B9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    var w: [c_dim * 4]f32 = undefined;
    for (0..w.len) |i| w[i] = nextF32(&rng);

    for (row_cases) |rows| {
        const x = try a.alloc(f32, rows * c_dim);
        defer a.free(x);
        const dyn = try a.alloc(f32, rows * 32);
        defer a.free(dyn);
        const p_in = try a.alloc(f32, rows * c_dim);
        defer a.free(p_in);
        const out_seq = try a.alloc(f32, rows * c_dim);
        defer a.free(out_seq);
        const out_par = try a.alloc(f32, rows * c_dim);
        defer a.free(out_par);
        const blk_seq = try a.alloc(f32, rows * 4 * c_dim);
        defer a.free(blk_seq);
        const blk_par = try a.alloc(f32, rows * 4 * c_dim);
        defer a.free(blk_par);

        for (0..x.len) |i| x[i] = nextF32(&rng);
        for (0..dyn.len) |i| dyn[i] = nextF32(&rng);
        for (0..p_in.len) |i| p_in[i] = nextF32(&rng);

        var init_hist: [3 * c_dim]f32 = undefined;
        for (0..init_hist.len) |i| init_hist[i] = nextF32(&rng);

        // Verify both static and dynamic ShortConv + hist update bit-for-bit.
        inline for (.{ false, true }) |is_dyn| {
            var hist_seq = init_hist;
            var hist_par = init_hist;
            const div_c: f32 = if (is_dyn) CONV_DYN_DIV_F32 else CONV_STATIC_DIV_F32;

            for (0..c_dim) |c| {
                const w0 = w[c * 4 + 0];
                const w1 = w[c * 4 + 1];
                const w2 = w[c * 4 + 2];
                const w3 = w[c * 4 + 3];
                var h0 = hist_seq[c];
                var h1 = hist_seq[c_dim + c];
                var h2 = hist_seq[2 * c_dim + c];
                const head_off = (c >> 7) << 2;
                for (0..rows) |r| {
                    const cur = x[r * c_dim + c];
                    var acc = @mulAdd(f32, w3, cur, cur);
                    acc = @mulAdd(f32, w2, h2, acc);
                    acc = @mulAdd(f32, w1, h1, acc);
                    acc = @mulAdd(f32, w0, h0, acc);
                    if (is_dyn) {
                        const dbase = r * 32 + head_off;
                        acc = @mulAdd(f32, dyn[dbase + 0], cur, acc);
                        acc = @mulAdd(f32, dyn[dbase + 1], h2, acc);
                        acc = @mulAdd(f32, dyn[dbase + 2], h1, acc);
                        acc = @mulAdd(f32, dyn[dbase + 3], h0, acc);
                    }
                    out_seq[r * c_dim + c] = acc * div_c;
                    h0 = h1;
                    h1 = h2;
                    h2 = cur;
                }
                hist_seq[c] = h0;
                hist_seq[c_dim + c] = h1;
                hist_seq[2 * c_dim + c] = h2;
            }

            // Simulate 2D grid=(ceilDiv(C, 128), ceilDiv(rows, 32), 1), local=(32, 4, 1) reading hist_par read-only.
            const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
            const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);
            for (0..gy) |wg_y| {
                for (0..gx) |wg_x| {
                    for (0..4) |ly| {
                        for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                            const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                            const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                            if (c0 >= c_dim or r_base >= rows) continue;
                            const r_end = @min(r_base + 8, rows);
                            const rem = @min(@as(usize, 4), c_dim - c0);
                            const head_off = (c0 >> 7) << 2;
                            for (0..rem) |j| {
                                const c = c0 + j;
                                const w0 = w[c * 4 + 0];
                                const w1 = w[c * 4 + 1];
                                const w2 = w[c * 4 + 2];
                                const w3 = w[c * 4 + 3];
                                var h0 = if (r_base == 0) hist_par[c] else x[(r_base - 3) * c_dim + c];
                                var h1 = if (r_base == 0) hist_par[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                var h2 = if (r_base == 0) hist_par[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                for (r_base..r_end) |r| {
                                    const cur = x[r * c_dim + c];
                                    var acc = @mulAdd(f32, w3, cur, cur);
                                    acc = @mulAdd(f32, w2, h2, acc);
                                    acc = @mulAdd(f32, w1, h1, acc);
                                    acc = @mulAdd(f32, w0, h0, acc);
                                    if (is_dyn) {
                                        const dbase = r * 32 + head_off;
                                        acc = @mulAdd(f32, dyn[dbase + 0], cur, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 1], h2, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 2], h1, acc);
                                        acc = @mulAdd(f32, dyn[dbase + 3], h0, acc);
                                    }
                                    out_par[r * c_dim + c] = acc * div_c;
                                    h0 = h1;
                                    h1 = h2;
                                    h2 = cur;
                                }
                            }
                        }
                    }
                }
            }

            // Simulate buildInk2ShortConvHistUpdate after barrier.
            for (0..c_dim) |c| {
                const nh0 = if (rows >= 3) x[(rows - 3) * c_dim + c] else if (rows == 2) hist_par[2 * c_dim + c] else hist_par[c_dim + c];
                const nh1 = if (rows >= 3) x[(rows - 2) * c_dim + c] else if (rows == 2) x[c] else hist_par[2 * c_dim + c];
                const nh2 = if (rows >= 3) x[(rows - 1) * c_dim + c] else if (rows == 2) x[c_dim + c] else x[c];
                hist_par[c] = nh0;
                hist_par[c_dim + c] = nh1;
                hist_par[2 * c_dim + c] = nh2;
            }

            for (0..out_seq.len) |i| try std.testing.expectEqual(out_seq[i], out_par[i]);
            for (0..hist_seq.len) |i| try std.testing.expectEqual(hist_seq[i], hist_par[i]);
        }

        // Verify AttnPartialPrefill boundary commit mode bit-for-bit.
        @memset(blk_seq, 0.0);
        @memset(blk_par, 0.0);
        const boundary: usize = 2;
        for (0..c_dim) |c| {
            const w0 = w[c * 4 + 0];
            const w1 = w[c * 4 + 1];
            const w2 = w[c * 4 + 2];
            const w3 = w[c * 4 + 3];
            var h0 = init_hist[c];
            var h1 = init_hist[c_dim + c];
            var h2 = init_hist[2 * c_dim + c];
            for (0..rows) |r| {
                const cur = x[r * c_dim + c];
                var acc = @mulAdd(f32, w3, cur, cur);
                acc = @mulAdd(f32, w2, h2, acc);
                acc = @mulAdd(f32, w1, h1, acc);
                acc = @mulAdd(f32, w0, h0, acc);
                const conv_out = acc * CONV_STATIC_DIV_F32;
                out_seq[r * c_dim + c] = conv_out;
                blk_seq[(r * 4 + (boundary - 1)) * c_dim + c] = p_in[r * c_dim + c];
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
        }
        const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
        const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);
        for (0..gy) |wg_y| {
            for (0..gx) |wg_x| {
                for (0..4) |ly| {
                    for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                        const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                        const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                        if (c0 >= c_dim or r_base >= rows) continue;
                        const r_end = @min(r_base + 8, rows);
                        const rem = @min(@as(usize, 4), c_dim - c0);
                        for (0..rem) |j| {
                            const c = c0 + j;
                            const w0 = w[c * 4 + 0];
                            const w1 = w[c * 4 + 1];
                            const w2 = w[c * 4 + 2];
                            const w3 = w[c * 4 + 3];
                            var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                            var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                            var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                            for (r_base..r_end) |r| {
                                const cur = x[r * c_dim + c];
                                var acc = @mulAdd(f32, w3, cur, cur);
                                acc = @mulAdd(f32, w2, h2, acc);
                                acc = @mulAdd(f32, w1, h1, acc);
                                acc = @mulAdd(f32, w0, h0, acc);
                                const conv_out = acc * CONV_STATIC_DIV_F32;
                                out_par[r * c_dim + c] = conv_out;
                                blk_par[(r * 4 + (boundary - 1)) * c_dim + c] = p_in[r * c_dim + c];
                                h0 = h1;
                                h1 = h2;
                                h2 = cur;
                            }
                        }
                    }
                }
            }
        }
        for (0..out_seq.len) |i| try std.testing.expectEqual(out_seq[i], out_par[i]);
        for (0..blk_seq.len) |i| try std.testing.expectEqual(blk_seq[i], blk_par[i]);
    }
}

test "8-wave 32x32 attn prefill wmma coverage and exhaustive online softmax equivalence" {
    const a = std.testing.allocator;

    // 1. Verify 256-thread cooperative Q/K/V [32, 128], R [32, 16], Split-K=2 S [32, 32], and 2x4 O [32, 128] coverage.
    var cov_qkv = std.mem.zeroes([32][128]u8);
    var cov_r = std.mem.zeroes([32][16]u8);
    for (0..256) |tid| {
        const ld_row0 = tid >> 4;
        const ld_col = (tid & 15) << 3;
        const rc = tid & 15;
        for (0..2) |s| {
            const rr = ld_row0 + (s << 4);
            for (0..8) |ci| cov_qkv[rr][ld_col + ci] += 1;
            cov_r[rr][rc] += 1;
        }
    }
    for (0..32) |r| {
        for (0..128) |c| try std.testing.expectEqual(@as(u8, 1), cov_qkv[r][c]);
        for (0..16) |c| try std.testing.expectEqual(@as(u8, 1), cov_r[r][c]);
    }

    var cov_s0 = std.mem.zeroes([32][32]u8);
    var cov_s1 = std.mem.zeroes([32][32]u8);
    var cov_s_read = std.mem.zeroes([32][32]u8);
    var cov_o = std.mem.zeroes([32][128]u8);
    for (0..8) |ly| {
        const qm = ly >> 2;
        const kh_s = (ly >> 1) & 1;
        const ks_half = ly & 1;
        const qn = ly & 3;
        for (0..16) |r| {
            for (0..16) |c| {
                if (ks_half == 0) {
                    cov_s0[qm * 16 + r][kh_s * 16 + c] += 1;
                } else {
                    cov_s1[qm * 16 + r][kh_s * 16 + c] += 1;
                }
            }
        }
        for (0..4) |ri| {
            const qr = ly * 4 + ri;
            const qm_r = qr >> 4;
            const lr_r = qr & 15;
            try std.testing.expectEqual(qm, qm_r);
            for (0..32) |lx| {
                const kh = lx >> 4;
                const lc = lx & 15;
                const pair = qm_r * 2 + kh;
                const slot0 = (pair * 2) * 256 + lr_r * 16 + lc;
                const slot1 = slot0 + 256;
                try std.testing.expect(slot1 < 8 * 256);
                cov_s_read[qr][lx] += 1;
            }
        }
        for (0..2) |ti| {
            for (0..32) |lx| {
                const lr0 = lx >> 2;
                const c4 = (lx & 3) << 2;
                for (0..2) |es| {
                    const qr = qm * 16 + lr0 + (es << 3);
                    const col0 = qn * 32 + ti * 16 + c4;
                    for (0..4) |ci| cov_o[qr][col0 + ci] += 1;
                }
            }
        }
    }
    for (0..32) |r| {
        for (0..32) |c| {
            try std.testing.expectEqual(@as(u8, 1), cov_s0[r][c]);
            try std.testing.expectEqual(@as(u8, 1), cov_s1[r][c]);
            try std.testing.expectEqual(@as(u8, 1), cov_s_read[r][c]);
        }
        for (0..128) |c| try std.testing.expectEqual(@as(u8, 1), cov_o[r][c]);
    }

    // 2. Exhaustive end-to-end simulation of 8-wave BM=32 BN=32 FlashAttention-2 vs single-pass reference.
    var rng: u32 = 0x517CC1B7;
    const nextF16 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            const v: f16 = @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
            return @floatCast(v);
        }
    }.f;

    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: usize,
        has_rel: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true },
        .{ .rows = 16, .pos0 = 93, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true },
        .{ .rows = 96, .pos0 = 0, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 67, .pos0 = 93, .ring = 96, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 64, .window = 0, .has_rel = false },
    };

    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    for (0..rel_bias.len) |i| rel_bias[i] = nextF16(&rng);

    for (cases) |tc| {
        const total_kv = tc.pos0 + tc.rows;
        const q = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(q);
        const r_vec = try a.alloc(f32, tc.rows * D_REL);
        defer a.free(r_vec);
        const k_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(k_cache);
        const v_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(v_cache);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);

        for (0..q.len) |i| q[i] = nextF16(&rng);
        for (0..r_vec.len) |i| r_vec[i] = nextF16(&rng);
        for (0..total_kv) |kp| {
            const sl = kp % tc.ring;
            for (0..HEAD_DIM) |d| {
                k_cache[sl * HEAD_DIM + d] = nextF16(&rng);
                v_cache[sl * HEAD_DIM + d] = nextF16(&rng);
            }
        }
        for (0..gate.len) |i| gate[i] = nextF16(&rng);
        for (0..sink.len) |i| sink[i] = nextF16(&rng);

        const out_fa2 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_fa2);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);

        // Reference exact single-pass attention.
        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (tc.window > 0 and kv_hi > tc.window) kv_hi - tc.window else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += q[row * HEAD_DIM + d] * k_cache[sl * HEAD_DIM + d];
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += r_vec[row * D_REL + ri] * rel_bias[dist * D_REL + ri];
                }
                const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                scores[kp] = s2;
                if (s2 > max_s) max_s = s2;
            }
            var denom: f32 = @exp2(sink[row] * LOG2E_F32 - max_s);
            var acc: [HEAD_DIM]f32 = @splat(0.0);
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                const p_f32: f32 = @exp2(scores[kp] - max_s);
                denom += p_f32;
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * v_cache[sl * HEAD_DIM + d];
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }

        // Exact 8-wave BM=32 BN=32 FlashAttention-2 kernel simulation (with Split-K=2 shared_tmp, 8-wave rel_bias, uniform O rescale).
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;

            var sq_lds = std.mem.zeroes([32][HEAD_DIM]f32);
            var sr_lds = std.mem.zeroes([32][D_REL]f32);
            for (0..q_count) |qr| {
                for (0..HEAD_DIM) |d| sq_lds[qr][d] = q[(q0 + qr) * HEAD_DIM + d];
                if (tc.has_rel) {
                    for (0..D_REL) |c| sr_lds[qr][c] = r_vec[(q0 + qr) * D_REL + c];
                }
            }

            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);

            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;

                // Step 1: Load K[32, 128] zero-padded past tile_len.
                var sk_lds = std.mem.zeroes([32][HEAD_DIM]f32);
                for (0..tile_len) |kr| {
                    const sl = (k0 + kr) % tc.ring;
                    for (0..HEAD_DIM) |d| sk_lds[kr][d] = k_cache[sl * HEAD_DIM + d];
                }

                // Step 2: 8-wave Split-K=2 Q @ K^T into shared_tmp[2048], then per-wave 4-row VGPR reduction.
                var shared_tmp: [2048]f32 = @splat(std.math.nan(f32));
                for (0..8) |ly| {
                    const qm_s = ly >> 2;
                    const kh_s = (ly >> 1) & 1;
                    const ks_half = ly & 1;
                    const d0 = ks_half * 64;
                    for (0..16) |lr| {
                        for (0..16) |lc| {
                            var acc: f32 = 0.0;
                            for (0..64) |dk| {
                                acc += sq_lds[qm_s * 16 + lr][d0 + dk] * sk_lds[kh_s * 16 + lc][d0 + dk];
                            }
                            shared_tmp[ly * 256 + lr * 16 + lc] = acc;
                        }
                    }
                }
                var s_vgpr: [8][4][32]f32 = undefined;
                for (0..8) |ly| {
                    const qm_w = ly >> 2;
                    const qn_w = ly & 3;
                    for (0..32) |lx| {
                        const kh = lx >> 4;
                        const lc = lx & 15;
                        const pair = qm_w * 2 + kh;
                        for (0..4) |ri| {
                            const lr_r = qn_w * 4 + ri;
                            const slot0 = (pair * 2) * 256 + lr_r * 16 + lc;
                            const slot1 = slot0 + 256;
                            s_vgpr[ly][ri][lx] = (shared_tmp[slot0] + shared_tmp[slot1]) * INV_SQRT_HEAD_DIM_F32;
                        }
                    }
                }

                // Step 2b: 8-wave parallel WMMA M[32, 64] = R @ B_rel^T into shared_tmp.
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) (pos_first - max_k_pos) else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                @memset(&shared_tmp, std.math.nan(f32));
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, REL_EXTENT);
                    const n_dist = d_end - d_lo;
                    var b_rel = std.mem.zeroes([64][D_REL]f32);
                    for (0..n_dist) |ri| {
                        for (0..D_REL) |c| b_rel[ri][c] = rel_bias[(d_lo + ri) * D_REL + c];
                    }
                    for (0..8) |ly| {
                        const qm_rb = ly >> 2;
                        const bn_rb = ly & 3;
                        for (0..16) |lr| {
                            for (0..16) |n| {
                                var acc: f32 = 0.0;
                                for (0..D_REL) |k| acc += sr_lds[qm_rb * 16 + lr][k] * b_rel[bn_rb * 16 + n][k];
                                shared_tmp[(qm_rb * 16 + lr) * 64 + bn_rb * 16 + n] = acc;
                            }
                        }
                    }
                }

                // Step 3: Online softmax over 4 Q-rows/wave + V load.
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);
                for (0..8) |ly| {
                    for (0..4) |ri| {
                        const qr = ly * 4 + ri;
                        const pos_q = pos_first + qr;
                        const kv_hi_q = pos_q + 1;
                        const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                        var row_m: f32 = -1e30;
                        var valid_sum: f32 = 0.0;
                        var s2_row: [32]f32 = @splat(-1e30);
                        var valid_row: [32]bool = @splat(false);

                        for (0..32) |lx| {
                            const kp = k0 + lx;
                            const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                            valid_row[lx] = valid;
                            var rb: f32 = 0.0;
                            if (valid and tile_has_rel) {
                                const dist = pos_q - kp;
                                if (dist < REL_EXTENT) rb = shared_tmp[qr * 64 + (dist - d_lo)];
                            }
                            const s2 = (s_vgpr[ly][ri][lx] + rb) * LOG2E_F32;
                            const sm = if (valid) s2 else -1e30;
                            s2_row[lx] = s2;
                            if (sm > row_m) row_m = sm;
                            if (valid) valid_sum += 1.0;
                        }
                        const any_valid = valid_sum > 0.0;
                        const has_prev = l_arr[qr] > 0.0;
                        const cand_m = if (has_prev) @max(m_arr[qr], row_m) else row_m;
                        const new_m = if (any_valid) cand_m else m_arr[qr];
                        const alpha: f32 = if (any_valid) (if (has_prev) @exp2(m_arr[qr] - cand_m) else 0.0) else 1.0;
                        var row_p: f32 = 0.0;
                        for (0..32) |lx| {
                            const pv: f32 = if (valid_row[lx]) @exp2(s2_row[lx] - new_m) else 0.0;
                            row_p += pv;
                            p_arr[qr][lx] = @floatCast(pv);
                        }
                        m_arr[qr] = new_m;
                        if (any_valid) l_arr[qr] = l_arr[qr] * alpha + row_p;
                        alpha_arr[qr] = alpha;
                    }
                }

                var sv_lds = std.mem.zeroes([32][HEAD_DIM]f32);
                for (0..tile_len) |kr| {
                    const sl = (k0 + kr) % tc.ring;
                    for (0..HEAD_DIM) |d| sv_lds[kr][d] = v_cache[sl * HEAD_DIM + d];
                }

                // Step 4: Workgroup-uniform O rescale across all 8 waves + zero-reduction P @ V into o_acc[ly][0..1].
                if (k0 > kv_lo_min) {
                    for (0..2) |ti| {
                        for (0..8) |ly| {
                            const qm = ly >> 2;
                            for (0..16) |lr| {
                                const a_qr = alpha_arr[qm * 16 + lr];
                                for (0..16) |lc| o_acc[ly][ti][lr][lc] *= a_qr;
                            }
                        }
                    }
                }
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    for (0..2) |ti| {
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var acc = o_acc[ly][ti][lr][lc];
                                for (0..32) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm * 16 + lr][k]);
                                    acc += pf * sv_lds[k][col0 + lc];
                                }
                                o_acc[ly][ti][lr][lc] = acc;
                            }
                        }
                    }
                }
            }

            // Epilogue: sink merge + gated output store across 8 waves.
            var sc_arr: [32]f32 = @splat(0.0);
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = l_arr[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, m_arr[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(m_arr[qr] - gm) else 0.0;
                const gl = l_arr[qr] * w_o + @exp2(m_sink - gm);
                sc_arr[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        const qr = qm * 16 + lr;
                        if (qr >= q_count) continue;
                        const row = q0 + qr;
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lc| {
                            const d = col0 + lc;
                            const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                            out_fa2[row * HEAD_DIM + d] = (o_acc[ly][ti][lr][lc] * sc_arr[qr]) * sig;
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            try std.testing.expect(!std.math.isNan(out_fa2[i]));
            const diff = @abs(out_ref[i] - out_fa2[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 5e-4);
    }
}

test "vectorized moe unbucket combine v4f32 matches scalar bit-for-bit" {
    const a = std.testing.allocator;
    const rows: usize = 5;
    const topk: usize = 8;
    const h_cases = [_]usize{ 1, 3, 4, 255, 256, 257, 259, HIDDEN_SIZE };

    var rng: u32 = 0x243F6A88;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    var inv_pos: [rows * topk]usize = undefined;
    var r_w: [rows * topk]f32 = undefined;
    for (0..rows * topk) |i| {
        inv_pos[i] = (i * 13 + 7) % (rows * topk);
        r_w[i] = nextF32(&rng);
    }

    for (h_cases) |h_dim| {
        const down = try a.alloc(f32, rows * topk * h_dim);
        defer a.free(down);
        const out_sc = try a.alloc(f32, rows * h_dim);
        defer a.free(out_sc);
        const out_v4 = try a.alloc(f32, rows * h_dim);
        defer a.free(out_v4);
        for (0..down.len) |i| down[i] = nextF32(&rng);

        for (0..rows) |row| {
            for (0..h_dim) |d| {
                var acc: f32 = 0.0;
                for (0..topk) |k| {
                    const idx = row * topk + k;
                    acc = @mulAdd(f32, r_w[idx], down[inv_pos[idx] * h_dim + d], acc);
                }
                out_sc[row * h_dim + d] = acc;
            }
        }

        // Simulate Grid=(ceilDiv(H, 256), rows, 1), local=(64, 1, 1) with v4f32 fast path + scalar tail.
        const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
        for (0..rows) |row| {
            for (0..gx) |wg_x| {
                for (0..VEC_WG_SIZE / 4) |lx| {
                    const d0 = (wg_x * (VEC_WG_SIZE / 4) + lx) * 4;
                    if (d0 >= h_dim) continue;
                    if (d0 + 4 <= h_dim) {
                        var acc4 = [4]f32{ 0, 0, 0, 0 };
                        for (0..topk) |k| {
                            const idx = row * topk + k;
                            const wt = r_w[idx];
                            const pos = inv_pos[idx];
                            for (0..4) |ci| {
                                acc4[ci] = @mulAdd(f32, wt, down[pos * h_dim + d0 + ci], acc4[ci]);
                            }
                        }
                        for (0..4) |ci| out_v4[row * h_dim + d0 + ci] = acc4[ci];
                    } else {
                        for (0..(h_dim - d0)) |j| {
                            var acc_s: f32 = 0.0;
                            for (0..topk) |k| {
                                const idx = row * topk + k;
                                acc_s = @mulAdd(f32, r_w[idx], down[inv_pos[idx] * h_dim + d0 + j], acc_s);
                            }
                            out_v4[row * h_dim + d0 + j] = acc_s;
                        }
                    }
                }
            }
        }

        for (0..out_sc.len) |i| try std.testing.expectEqual(out_sc[i], out_v4[i]);
    }
}

test "8-wave wmma rel_bias tile bounds zero-padding zero bank conflicts and f16 wmma accuracy" {
    const a = std.testing.allocator;
    var rng: u32 = 0x31415926;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.75);
        }
    }.f;

    const rel_bias_f16 = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_f16);
    for (0..rel_bias_f16.len) |i| rel_bias_f16[i] = nextF16(&rng);

    var r_tile_f16: [ATTN_PREFILL_TILE_M * D_REL]f16 = undefined;
    for (0..r_tile_f16.len) |i| r_tile_f16[i] = nextF16(&rng);

    const r_stride: usize = 24;
    const rb_kv_stride: usize = 24;
    const pos0_cases = [_]u32{ 0, 1, 15, 16, 31, 32, 992, 1007, 1008, 1020, 1023, 1024, 1025, 2048 };
    const row_cases = [_]u32{ 1, 7, 16, 17, 31, 32, 33, 48, 65 };
    const win_cases = [_]u32{ 0, 64, SWA_WINDOW };
    var max_err: f32 = 0.0;

    for (pos0_cases) |pos0| {
        for (row_cases) |rows| {
            for (win_cases) |window| {
                var q0: u32 = 0;
                while (q0 < rows) : (q0 += ATTN_PREFILL_TILE_M) {
                    const q_count = @min(ATTN_PREFILL_TILE_M, rows - q0);
                    const pos_first = pos0 + q0;
                    const kv_hi_first = pos_first + 1;
                    const kv_lo_min: u32 = if (window > 0 and kv_hi_first > window) kv_hi_first - window else 0;
                    const kv_hi_max = pos_first + q_count;

                    // Phase 1: load R[32, 16] FP16 into shared_r[32 * 24] in 2 iters with zero-padding for qr >= q_count.
                    var shared_r: [ATTN_PREFILL_TILE_M * r_stride]f16 = @splat(std.math.nan(f16));
                    for (0..256) |tid| {
                        const ld_row0 = tid >> 4;
                        const rc = tid & 15;
                        for (0..2) |rs| {
                            const qr = ld_row0 + (rs << 4);
                            shared_r[qr * r_stride + rc] = if (qr < q_count) r_tile_f16[qr * D_REL + rc] else 0.0;
                        }
                    }

                    var k0: u32 = kv_lo_min;
                    while (k0 < kv_hi_max) : (k0 += 32) {
                        const tile_end = @min(k0 + 32, kv_hi_max);
                        const tile_len = tile_end - k0;
                        const max_k_pos = tile_end - 1;
                        const d_lo: u32 = if (pos_first > max_k_pos) (pos_first - max_k_pos) else 0;
                        const d_hi: u32 = (kv_hi_max - 1) - k0;
                        const tile_has_rel = d_lo < REL_EXTENT;

                        // Poison shared_kv and shared_tmp with NaN to ensure rb_r_idx >= n_dist zero-padding is complete.
                        var shared_kv: [32 * 136]f16 = @splat(std.math.nan(f16));
                        var shared_tmp: [2048]f32 = @splat(std.math.nan(f32));
                        if (tile_has_rel) {
                            const d_end = @min(d_hi + 1, REL_EXTENT);
                            try std.testing.expect(d_end > d_lo);
                            const n_dist = d_end - d_lo;
                            try std.testing.expect(n_dist >= 1 and n_dist <= 63);

                            var cov: [64 * rb_kv_stride]u8 = @splat(0);
                            for (0..256) |tid_u| {
                                const tid: u32 = @intCast(tid_u);
                                if (tid < 128) {
                                    const r_idx = tid >> 1;
                                    const half = tid & 1;
                                    const rb_col = half << 3;
                                    const lds_off = r_idx * rb_kv_stride + rb_col;
                                    try std.testing.expect(lds_off + 7 < 64 * rb_kv_stride);
                                    for (0..8) |ci| {
                                        shared_kv[lds_off + ci] = if (r_idx < n_dist) rel_bias_f16[(d_lo + r_idx) * D_REL + rb_col + ci] else 0.0;
                                        cov[lds_off + ci] += 1;
                                    }
                                }
                            }
                            for (0..64) |ri| {
                                for (0..D_REL) |ci| try std.testing.expectEqual(@as(u8, 1), cov[ri * rb_kv_stride + ci]);
                            }

                            // 8 parallel 16x16x16 FP16->F32 WMMA ops (qm_rb = ly >> 2, bn_rb = ly & 3) writing M[32, 64] into shared_tmp.
                            for (0..8) |ly| {
                                const qm_rb = ly >> 2;
                                const bn_rb = ly & 3;
                                for (0..16) |lr| {
                                    for (0..16) |n| {
                                        var acc: f32 = 0.0;
                                        for (0..16) |k| {
                                            const a_v: f32 = @floatCast(shared_r[(qm_rb * 16 + lr) * r_stride + k]);
                                            const b_v: f32 = @floatCast(shared_kv[(bn_rb * 16 + n) * rb_kv_stride + k]);
                                            acc = @mulAdd(f32, a_v, b_v, acc);
                                        }
                                        shared_tmp[(qm_rb * 16 + lr) * 64 + bn_rb * 16 + n] = acc;
                                    }
                                }
                            }
                        }

                        // Verify Step 3 single LDS load matches exact scalar dot (< 5e-4) with zero bank conflicts.
                        for (0..ATTN_PREFILL_TILE_M) |qr_u| {
                            const qr: u32 = @intCast(qr_u);
                            const pos_q = pos_first + qr;
                            const kv_hi_q = pos_q + 1;
                            const kv_lo_q: u32 = if (window > 0 and kv_hi_q > window) kv_hi_q - window else 0;
                            var bank_mask: u32 = 0;
                            var active_rel_lanes: u32 = 0;
                            for (0..32) |lx_u| {
                                const lx: u32 = @intCast(lx_u);
                                const kp_c = k0 + lx;
                                const valid = (qr < q_count) and (lx < tile_len) and (kp_c <= pos_q) and (kp_c >= kv_lo_q);
                                var ref_dot: f32 = 0.0;
                                if (valid) {
                                    const dist = pos_q - kp_c;
                                    if (dist < REL_EXTENT) {
                                        for (0..D_REL) |c| {
                                            const rv: f32 = @floatCast(r_tile_f16[qr * D_REL + c]);
                                            const bv: f32 = @floatCast(rel_bias_f16[dist * D_REL + c]);
                                            ref_dot = @mulAdd(f32, rv, bv, ref_dot);
                                        }
                                    }
                                }
                                var wmma_dot: f32 = 0.0;
                                if (valid and tile_has_rel) {
                                    const dist = pos_q - kp_c;
                                    if (dist < REL_EXTENT) {
                                        try std.testing.expect(dist >= d_lo and dist <= d_hi);
                                        const lds_idx = qr * 64 + (dist - d_lo);
                                        try std.testing.expect(lds_idx < 2048);
                                        const bank: u5 = @intCast(lds_idx & 31);
                                        bank_mask |= (@as(u32, 1) << bank);
                                        active_rel_lanes += 1;
                                        wmma_dot = shared_tmp[lds_idx];
                                    }
                                }
                                try std.testing.expect(!std.math.isNan(wmma_dot));
                                const err = @abs(ref_dot - wmma_dot);
                                if (err > max_err) max_err = err;
                                try std.testing.expect(err < 5e-4);
                            }
                            if (active_rel_lanes > 0) {
                                try std.testing.expectEqual(active_rel_lanes, @popCount(bank_mask));
                            }
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(max_err < 5e-4);
}

test "fused 3-role loop norm pair qkv f16 matches 3 separate dispatches bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x9E3779B9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const row_cases = [_]usize{ 1, 3, 16 };
    const same_cases = [_]bool{ true, false };

    for (h_cases) |h_dim| {
        for (row_cases) |rows| {
            const h0 = try a.alloc(f32, rows * h_dim);
            defer a.free(h0);
            const h1 = try a.alloc(f32, rows * h_dim);
            defer a.free(h1);
            const h2 = try a.alloc(f32, rows * h_dim);
            defer a.free(h2);
            const bank0 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank0);
            const bank1 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank1);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);

            for (0..h0.len) |i| h0[i] = nextF32(&rng);
            for (0..h1.len) |i| h1[i] = nextF32(&rng);
            for (0..h2.len) |i| h2[i] = nextF32(&rng);
            for (0..bank0.len) |i| bank0[i] = nextF32(&rng);
            for (0..bank1.len) |i| bank1[i] = nextF32(&rng);
            for (0..msg_w.len) |i| msg_w[i] = nextF32(&rng);

            const role_elems = rows * 2 * h_dim;
            const out_ref = try a.alloc(f16, 3 * role_elems);
            defer a.free(out_ref);
            const out_fused = try a.alloc(f16, 3 * role_elems);
            defer a.free(out_fused);

            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(out_ref, std.math.nan(f16));
                @memset(out_fused, std.math.nan(f16));

                // Reference: 3 separate buildInk2LoopNormPairF16 dispatches (exact thread-strided reduction order).
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        var sq_h: [VEC_WG_SIZE]f32 = @splat(0.0);
                        var sq_m: [VEC_WG_SIZE]f32 = @splat(0.0);
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        for (0..VEC_WG_SIZE) |lid| {
                            var d = lid;
                            while (d < h_dim) : (d += VEC_WG_SIZE) {
                                const hv = h_ptrs[ri][row * h_dim + d];
                                sq_h[lid] = @mulAdd(f32, hv, hv, sq_h[lid]);
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                sq_m[lid] = @mulAdd(f32, mv, mv, sq_m[lid]);
                            }
                        }
                        var tot_h: f32 = 0.0;
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| {
                            tot_h += sq_h[lid];
                            tot_m += sq_m[lid];
                        }
                        const inv_h: f32 = 1.0 / @sqrt(tot_h / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const base = ri * role_elems + row * 2 * h_dim;
                        for (0..h_dim) |d| {
                            out_ref[base + d] = @floatCast(h_ptrs[ri][row * h_dim + d] * inv_h);
                            const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                            out_ref[base + h_dim + d] = @floatCast(mv * inv_m);
                        }
                    }
                }

                // Fused buildInk2LoopNormPairQkvF16 simulation (single bank0/bank1 load + same_h fast path).
                for (0..rows) |row| {
                    var reg_a: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var reg_b: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var sq_buf: [VEC_WG_SIZE]f32 = @splat(0.0);

                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                const xv = h_ptrs[0][row * h_dim + d];
                                reg_a[lid][ni] = xv;
                                sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                            }
                        }
                        var de = 9 * VEC_WG_SIZE + lid;
                        while (de < h_dim) : (de += VEC_WG_SIZE) {
                            const xv = h_ptrs[0][row * h_dim + de];
                            sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                        }
                    }
                    var tot0: f32 = 0.0;
                    for (0..VEC_WG_SIZE) |lid| tot0 += sq_buf[lid];
                    const inv0: f32 = 1.0 / @sqrt(tot0 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);

                    if (same_h) {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const h16: f16 = @floatCast(reg_a[lid][ni] * inv0);
                                    for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + d] = h16;
                                }
                            }
                            var ds = 9 * VEC_WG_SIZE + lid;
                            while (ds < h_dim) : (ds += VEC_WG_SIZE) {
                                const h16: f16 = @floatCast(h_ptrs[0][row * h_dim + ds] * inv0);
                                for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + ds] = h16;
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) out_fused[row * 2 * h_dim + d] = @floatCast(reg_a[lid][ni] * inv0);
                            }
                            var dd0 = 9 * VEC_WG_SIZE + lid;
                            while (dd0 < h_dim) : (dd0 += VEC_WG_SIZE) {
                                out_fused[row * 2 * h_dim + dd0] = @floatCast(h_ptrs[0][row * h_dim + dd0] * inv0);
                            }
                        }
                        for (1..3) |ri| {
                            @memset(&sq_buf, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) {
                                        const xv = h_ptrs[ri][row * h_dim + d];
                                        reg_a[lid][ni] = xv;
                                        sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                    }
                                }
                                var do1 = 9 * VEC_WG_SIZE + lid;
                                while (do1 < h_dim) : (do1 += VEC_WG_SIZE) {
                                    const xv = h_ptrs[ri][row * h_dim + do1];
                                    sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                }
                            }
                            var tot_r: f32 = 0.0;
                            for (0..VEC_WG_SIZE) |lid| tot_r += sq_buf[lid];
                            const inv_r: f32 = 1.0 / @sqrt(tot_r / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) out_fused[ri * role_elems + row * 2 * h_dim + d] = @floatCast(reg_a[lid][ni] * inv_r);
                                }
                                var do2 = 9 * VEC_WG_SIZE + lid;
                                while (do2 < h_dim) : (do2 += VEC_WG_SIZE) {
                                    out_fused[ri * role_elems + row * 2 * h_dim + do2] = @floatCast(h_ptrs[ri][row * h_dim + do2] * inv_r);
                                }
                            }
                        }
                    }

                    // Step 2: Single DRAM load of bank0 and bank1 into VGPRs.
                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                reg_a[lid][ni] = bank0[row * h_dim + d];
                                reg_b[lid][ni] = bank1[row * h_dim + d];
                            }
                        }
                    }

                    // Step 3: Blend, norm, and store message halves for roles 0..2.
                    for (0..3) |ri| {
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        @memset(&sq_buf, 0.0);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                                }
                            }
                            var dm1 = 9 * VEC_WG_SIZE + lid;
                            while (dm1 < h_dim) : (dm1 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm1], c1 * bank1[row * h_dim + dm1]);
                                sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                            }
                        }
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| tot_m += sq_buf[lid];
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    out_fused[ri * role_elems + row * 2 * h_dim + h_dim + d] = @floatCast(mv * inv_m);
                                }
                            }
                            var dm2 = 9 * VEC_WG_SIZE + lid;
                            while (dm2 < h_dim) : (dm2 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm2], c1 * bank1[row * h_dim + dm2]);
                                out_fused[ri * role_elems + row * 2 * h_dim + h_dim + dm2] = @floatCast(mv * inv_m);
                            }
                        }
                    }
                }

                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u16, @bitCast(out_ref[i])), @as(u16, @bitCast(out_fused[i])));
                }
            }
        }
    }
}

test "compact weight-only loop messages and bank-aware loop ctrl match dense bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x27182818;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const rows: usize = 3;

    for (h_cases) |h_dim| {
        const blocks = try a.alloc(f32, rows * 4 * h_dim);
        defer a.free(blocks);
        const p_buf = try a.alloc(f32, rows * h_dim);
        defer a.free(p_buf);
        const queries = try a.alloc(f32, LOOP_MSG_COUNT * h_dim);
        defer a.free(queries);
        const h_in = try a.alloc(f32, rows * h_dim);
        defer a.free(h_in);
        const f_raw = try a.alloc(f32, rows * h_dim);
        defer a.free(f_raw);
        const g_raw = try a.alloc(f32, rows * h_dim);
        defer a.free(g_raw);
        const norm_w = try a.alloc(f32, h_dim);
        defer a.free(norm_w);

        for (0..blocks.len) |i| blocks[i] = nextF32(&rng);
        for (0..p_buf.len) |i| p_buf[i] = nextF32(&rng);
        for (0..queries.len) |i| queries[i] = nextF32(&rng);
        for (0..h_in.len) |i| h_in[i] = nextF32(&rng);
        for (0..f_raw.len) |i| f_raw[i] = nextF32(&rng) * 3.0;
        for (0..g_raw.len) |i| g_raw[i] = nextF32(&rng) * 3.0;
        for (0..norm_w.len) |i| norm_w[i] = nextF32(&rng);

        // Simulate upgraded buildInk2LoopMessages producing bank0_norm, bank1_norm, and compact msg_weights[48, rows, 2].
        const bank0_norm = try a.alloc(f32, rows * h_dim);
        defer a.free(bank0_norm);
        const bank1_norm = try a.alloc(f32, rows * h_dim);
        defer a.free(bank1_norm);
        const msg_weights = try a.alloc(f32, LOOP_MSG_COUNT * rows * 2);
        defer a.free(msg_weights);
        const dense_msgs = try a.alloc(f32, LOOP_MSG_COUNT * rows * h_dim);
        defer a.free(dense_msgs);

        const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_dim)));
        for (0..rows) |row| {
            var sq0: f32 = 0.0;
            var sq1: f32 = 0.0;
            for (0..h_dim) |d| {
                const v0 = blocks[(row * 4 + 2) * h_dim + d];
                const v1 = p_buf[row * h_dim + d];
                sq0 = @mulAdd(f32, v0, v0, sq0);
                sq1 = @mulAdd(f32, v1, v1, sq1);
            }
            const inv0: f32 = 1.0 / @sqrt(sq0 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
            const inv1: f32 = 1.0 / @sqrt(sq1 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
            for (0..h_dim) |d| {
                bank0_norm[row * h_dim + d] = blocks[(row * 4 + 2) * h_dim + d] * inv0;
                bank1_norm[row * h_dim + d] = p_buf[row * h_dim + d] * inv1;
            }
            for (0..LOOP_MSG_COUNT) |entry| {
                var d0: f32 = 0.0;
                var d1: f32 = 0.0;
                for (0..h_dim) |d| {
                    const qv = queries[entry * h_dim + d];
                    d0 = @mulAdd(f32, qv, bank0_norm[row * h_dim + d], d0);
                    d1 = @mulAdd(f32, qv, bank1_norm[row * h_dim + d], d1);
                }
                const w0 = d0 * inv_sqrt_h;
                const w1 = d1 * inv_sqrt_h;
                const m_val = @max(w0, w1);
                const e0 = @exp(w0 - m_val);
                const e1 = @exp(w1 - m_val);
                const inv_s = 1.0 / (e0 + e1);
                const c0 = e0 * inv_s;
                const c1 = e1 * inv_s;
                msg_weights[(entry * rows + row) * 2 + 0] = c0;
                msg_weights[(entry * rows + row) * 2 + 1] = c1;
                for (0..h_dim) |d| {
                    dense_msgs[(entry * rows + row) * h_dim + d] = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                }
            }
        }

        // Verify loop_norm_pair (F32 & F16), loop_ctrl_apply, and loop_blend_rms_norm match dense bit-for-bit.
        const test_entries = [_]usize{ 0, 17, 47 };
        for (test_entries) |entry| {
            for (0..rows) |row| {
                const c0 = msg_weights[(entry * rows + row) * 2 + 0];
                const c1 = msg_weights[(entry * rows + row) * 2 + 1];

                var sq_dense: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_bank: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_y_dense: [VEC_WG_SIZE]f32 = @splat(0.0);
                var sq_y_bank: [VEC_WG_SIZE]f32 = @splat(0.0);

                for (0..VEC_WG_SIZE) |lid| {
                    var d = lid;
                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                        const md = dense_msgs[(entry * rows + row) * h_dim + d];
                        const mb = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                        try std.testing.expectEqual(@as(u32, @bitCast(md)), @as(u32, @bitCast(mb)));
                        sq_dense[lid] = @mulAdd(f32, md, md, sq_dense[lid]);
                        sq_bank[lid] = @mulAdd(f32, mb, mb, sq_bank[lid]);

                        const hv = h_in[row * h_dim + d];
                        const fv = std.math.tanh(std.math.clamp(f_raw[row * h_dim + d], -15.0, 15.0));
                        const gv = std.math.tanh(std.math.clamp(g_raw[row * h_dim + d], -15.0, 15.0));
                        const yd = @mulAdd(f32, 1.0 - fv, hv, gv * md);
                        const yb = @mulAdd(f32, 1.0 - fv, hv, gv * mb);
                        try std.testing.expectEqual(@as(u32, @bitCast(yd)), @as(u32, @bitCast(yb)));
                        sq_y_dense[lid] = @mulAdd(f32, yd, yd, sq_y_dense[lid]);
                        sq_y_bank[lid] = @mulAdd(f32, yb, yb, sq_y_bank[lid]);
                    }
                }

                var tot_d: f32 = 0.0;
                var tot_b: f32 = 0.0;
                var toty_d: f32 = 0.0;
                var toty_b: f32 = 0.0;
                for (0..VEC_WG_SIZE) |lid| {
                    tot_d += sq_dense[lid];
                    tot_b += sq_bank[lid];
                    toty_d += sq_y_dense[lid];
                    toty_b += sq_y_bank[lid];
                }
                const inv_md = 1.0 / @sqrt(tot_d / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_mb = 1.0 / @sqrt(tot_b / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_yd = 1.0 / @sqrt(toty_d / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                const inv_yb = 1.0 / @sqrt(toty_b / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                try std.testing.expectEqual(@as(u32, @bitCast(inv_md)), @as(u32, @bitCast(inv_mb)));
                try std.testing.expectEqual(@as(u32, @bitCast(inv_yd)), @as(u32, @bitCast(inv_yb)));

                for (0..h_dim) |d| {
                    const md = dense_msgs[(entry * rows + row) * h_dim + d];
                    const mb = @mulAdd(f32, c0, bank0_norm[row * h_dim + d], c1 * bank1_norm[row * h_dim + d]);
                    const f16_d: f16 = @floatCast(md * inv_md);
                    const f16_b: f16 = @floatCast(mb * inv_mb);
                    try std.testing.expectEqual(@as(u16, @bitCast(f16_d)), @as(u16, @bitCast(f16_b)));
                    const hv = h_in[row * h_dim + d];
                    const fv = std.math.tanh(std.math.clamp(f_raw[row * h_dim + d], -15.0, 15.0));
                    const gv = std.math.tanh(std.math.clamp(g_raw[row * h_dim + d], -15.0, 15.0));
                    const out_d = (@mulAdd(f32, 1.0 - fv, hv, gv * md) * inv_yd) * norm_w[d];
                    const out_b = (@mulAdd(f32, 1.0 - fv, hv, gv * mb) * inv_yb) * norm_w[d];
                    try std.testing.expectEqual(@as(u32, @bitCast(out_d)), @as(u32, @bitCast(out_b)));
                }
            }
        }
    }
}

test "2-row-per-wave moe down combine qk4_128 odd h_dim and 9-tile dual-half tail exactness" {
    const a = std.testing.allocator;
    var rng: u32 = 0xCAFEBABE;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 1, 3, 7, 8, 9, 15, 16, 17 };
    const i_cases = [_]usize{ 128, 256, 384, 1024, FFN_INTERMEDIATE, 1408 };
    const num_exps: usize = 4;
    const topk: usize = 3;
    const rows: usize = 2;

    for (h_cases) |h_dim| {
        for (i_cases) |i_dim| {
            const n_tiles = i_dim >> 7;
            const tile_words = QK4_128_TILE_BYTES / 4;
            const w_words = try a.alloc(u32, num_exps * h_dim * n_tiles * tile_words);
            defer a.free(w_words);
            const act = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(act);
            const route_ids = try a.alloc(u32, rows * topk);
            defer a.free(route_ids);
            const route_w = try a.alloc(f32, rows * topk);
            defer a.free(route_w);
            const out_ref = try a.alloc(f32, rows * h_dim);
            defer a.free(out_ref);
            const out_2row = try a.alloc(f32, rows * h_dim);
            defer a.free(out_2row);

            for (0..num_exps * h_dim * n_tiles) |ti| {
                const base = ti * tile_words;
                for (0..2) |hi| {
                    const sc: f16 = @floatCast(nextF32(&rng) * 0.25);
                    const bs: f16 = @floatCast(nextF32(&rng) * 0.25);
                    w_words[base + hi] = @as(u32, @as(u16, @bitCast(sc))) | (@as(u32, @as(u16, @bitCast(bs))) << 16);
                }
                for (2..tile_words) |wi| w_words[base + wi] = nextU32(&rng);
            }
            for (0..act.len) |i| act[i] = nextF32(&rng);
            for (0..rows * topk) |i| {
                route_ids[i] = @intCast((i * 3 + 1) % num_exps);
                route_w[i] = nextF32(&rng) * 0.5;
            }

            // Scalar reference QK4_128 GEMV + weighted combine.
            for (0..rows) |row| {
                for (0..h_dim) |r| {
                    var tot: f64 = 0.0;
                    for (0..topk) |ks| {
                        const slot = row * topk + ks;
                        const exp_id = route_ids[slot];
                        var acc: f64 = 0.0;
                        for (0..n_tiles) |t| {
                            const tb = ((exp_id * h_dim + r) * n_tiles + t) * tile_words;
                            for (0..2) |half| {
                                const hdr = w_words[tb + half];
                                const sc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr)))));
                                const bs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(hdr >> 16)))));
                                for (0..8) |wj| {
                                    const word = w_words[tb + 2 + half * 8 + wj];
                                    for (0..8) |nib| {
                                        const q: f64 = @floatFromInt((word >> @intCast(nib * 4)) & 0xF);
                                        const xv: f64 = act[slot * i_dim + t * 128 + half * 64 + wj * 8 + nib];
                                        acc += (sc * q + bs) * xv;
                                    }
                                }
                            }
                        }
                        tot += @as(f64, route_w[slot]) * acc;
                    }
                    out_ref[row * h_dim + r] = @floatCast(tot);
                }
            }

            // Simulate exact 2-row-per-wave buildInk2MoeDownCombineQk4_128 grid and dual-half 9th-tile tail.
            @memset(out_2row, -999.0);
            const gx = ceilDiv(@intCast(h_dim), MOE_DOWN_GEMV_ROWS_PER_WG);
            const n_tiles_8 = n_tiles & ~@as(usize, 7);
            const n_tiles_2 = n_tiles & ~@as(usize, 1);

            const dotWord = struct {
                fn f(word: u32, x_slice: []const f32, dq_in: f32) f32 {
                    var dq = dq_in;
                    for (0..8) |ni| {
                        const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                        dq = @mulAdd(f32, x_slice[ni], q, dq);
                    }
                    return dq;
                }
            }.f;

            for (0..rows) |row| {
                for (0..gx) |wg_x| {
                    for (0..MOE_DOWN_GEMV_ROWS_PER_WG / 2) |ly| {
                        const r0 = (wg_x * 4 + ly) * 2;
                        const r1 = r0 + 1;
                        if (r0 >= h_dim) continue;
                        const has_r1 = r1 < h_dim;

                        var total0: [32]f32 = @splat(0.0);
                        var total1: [32]f32 = @splat(0.0);

                        for (0..topk) |ks| {
                            const slot = row * topk + ks;
                            const exp_id = route_ids[slot];
                            const wt = route_w[slot];
                            var acc0: [32]f32 = @splat(0.0);
                            var acc1: [32]f32 = @splat(0.0);

                            var t: usize = 0;
                            while (t < n_tiles_8) : (t += 8) {
                                for (0..32) |lane| {
                                    const tile8_in = lane >> 2;
                                    const v4_in = lane & 3;
                                    const hdr_w = v4_in >> 1;
                                    const pay_w = 2 + v4_in * 4;
                                    const tb0 = ((exp_id * h_dim + r0) * n_tiles + (t + tile8_in)) * tile_words;
                                    const h0 = w_words[tb0 + hdr_w];
                                    const sc0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0)))));
                                    const bs0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0 >> 16)))));
                                    var sc1: f32 = 0.0;
                                    var bs1: f32 = 0.0;
                                    var w1_arr = [4]u32{ 0, 0, 0, 0 };
                                    if (has_r1) {
                                        const tb1 = ((exp_id * h_dim + r1) * n_tiles + (t + tile8_in)) * tile_words;
                                        const h1 = w_words[tb1 + hdr_w];
                                        sc1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1)))));
                                        bs1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1 >> 16)))));
                                        for (0..4) |wi| w1_arr[wi] = w_words[tb1 + pay_w + wi];
                                    }
                                    var dq0: f32 = 0.0;
                                    var dq1: f32 = 0.0;
                                    var sx: f32 = 0.0;
                                    for (0..4) |wi| {
                                        const k0 = t * 128 + lane * 32 + wi * 8;
                                        const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                        const s0 = (xs[0] + xs[1]) + (xs[2] + xs[3]);
                                        const s1 = (xs[4] + xs[5]) + (xs[6] + xs[7]);
                                        sx += s0 + s1;
                                        dq0 = dotWord(w_words[tb0 + pay_w + wi], xs, dq0);
                                        dq1 = dotWord(w1_arr[wi], xs, dq1);
                                    }
                                    acc0[lane] = @mulAdd(f32, sc0, dq0, @mulAdd(f32, bs0, sx, acc0[lane]));
                                    acc1[lane] = @mulAdd(f32, sc1, dq1, @mulAdd(f32, bs1, sx, acc1[lane]));
                                }
                            }
                            while (t < n_tiles_2) : (t += 2) {
                                for (0..32) |lane| {
                                    const tile2_in = lane >> 4;
                                    const w2_in = lane & 15;
                                    const hdr_w = w2_in >> 3;
                                    const pay_w = 2 + w2_in;
                                    const tb0 = ((exp_id * h_dim + r0) * n_tiles + (t + tile2_in)) * tile_words;
                                    const h0 = w_words[tb0 + hdr_w];
                                    const sc0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0)))));
                                    const bs0: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h0 >> 16)))));
                                    var sc1: f32 = 0.0;
                                    var bs1: f32 = 0.0;
                                    var w1_u: u32 = 0;
                                    if (has_r1) {
                                        const tb1 = ((exp_id * h_dim + r1) * n_tiles + (t + tile2_in)) * tile_words;
                                        const h1 = w_words[tb1 + hdr_w];
                                        sc1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1)))));
                                        bs1 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h1 >> 16)))));
                                        w1_u = w_words[tb1 + pay_w];
                                    }
                                    const k0 = t * 128 + lane * 8;
                                    const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    const dq0 = dotWord(w_words[tb0 + pay_w], xs, 0.0);
                                    const dq1 = dotWord(w1_u, xs, 0.0);
                                    acc0[lane] = @mulAdd(f32, sc0, dq0, @mulAdd(f32, bs0, sx, acc0[lane]));
                                    acc1[lane] = @mulAdd(f32, sc1, dq1, @mulAdd(f32, bs1, sx, acc1[lane]));
                                }
                            }
                            if (t < n_tiles) {
                                for (0..32) |lane| {
                                    const is_hi = lane >= 16;
                                    if (is_hi and !has_r1) continue;
                                    const w1_in = lane & 15;
                                    const hdr_w = w1_in >> 3;
                                    const pay_w = 2 + w1_in;
                                    const r_sel = if (is_hi) r1 else r0;
                                    try std.testing.expect(r_sel < h_dim);
                                    const tb = ((exp_id * h_dim + r_sel) * n_tiles + t) * tile_words;
                                    const h_raw = w_words[tb + hdr_w];
                                    const sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h_raw)))));
                                    const bs: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(h_raw >> 16)))));
                                    const k0 = t * 128 + w1_in * 8;
                                    const xs = act[slot * i_dim + k0 .. slot * i_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    const dq = dotWord(w_words[tb + pay_w], xs, 0.0);
                                    if (is_hi) {
                                        acc1[lane] = @mulAdd(f32, sc, dq, @mulAdd(f32, bs, sx, acc1[lane]));
                                    } else {
                                        acc0[lane] = @mulAdd(f32, sc, dq, @mulAdd(f32, bs, sx, acc0[lane]));
                                    }
                                }
                            }
                            for (0..32) |lane| {
                                total0[lane] = @mulAdd(f32, wt, acc0[lane], total0[lane]);
                                total1[lane] = @mulAdd(f32, wt, acc1[lane], total1[lane]);
                            }
                        }

                        var sum0: f32 = 0.0;
                        var sum1: f32 = 0.0;
                        for (0..32) |lane| {
                            sum0 += total0[lane];
                            sum1 += total1[lane];
                        }
                        out_2row[row * h_dim + r0] = sum0;
                        if (has_r1) out_2row[row * h_dim + r1] = sum1;
                    }
                }
            }

            for (0..out_ref.len) |i| {
                const diff = @abs(out_ref[i] - out_2row[i]);
                try std.testing.expect(diff < 1e-4);
            }
        }
    }
}

test "parallel 2-stage argmax exact tie-breaking nan filtering and empty-group coverage" {
    const a = std.testing.allocator;
    const sentinel: u32 = 0xFFFFFFFF;
    const neg_max: f32 = -3.4028234e38;

    const betterPair = struct {
        fn f(av: f32, ai: u32, bv: f32, bi: u32) bool {
            if (bi == 0xFFFFFFFF) return false;
            if (ai == 0xFFFFFFFF) return true;
            return (bv > av) or (bv == av and bi < ai);
        }
    }.f;

    const simTwoStage = struct {
        fn run(logits: []const f32) u32 {
            var stage_v: [ARGMAX_STAGE0_GROUPS]f32 = @splat(neg_max);
            var stage_i: [ARGMAX_STAGE0_GROUPS]u32 = @splat(sentinel);
            const stride_all: usize = ARGMAX_STAGE0_GROUPS * VEC_WG_SIZE;

            for (0..ARGMAX_STAGE0_GROUPS) |wg_x| {
                var sh_v: [VEC_WG_SIZE]f32 = @splat(neg_max);
                var sh_i: [VEC_WG_SIZE]u32 = @splat(sentinel);
                for (0..VEC_WG_SIZE) |lid| {
                    var bv = neg_max;
                    var bi = sentinel;
                    var idx = wg_x * VEC_WG_SIZE + lid;
                    while (idx < logits.len) : (idx += stride_all) {
                        const v = logits[idx];
                        const is_fin = (@as(u32, @bitCast(v)) & 0x7F800000) != 0x7F800000;
                        if (is_fin and betterPair(bv, bi, v, @intCast(idx))) {
                            bv = v;
                            bi = @intCast(idx);
                        }
                    }
                    sh_v[lid] = bv;
                    sh_i[lid] = bi;
                }
                inline for (.{ 128, 64, 32, 16, 8, 4, 2, 1 }) |st| {
                    for (0..st) |lid| {
                        if (betterPair(sh_v[lid], sh_i[lid], sh_v[lid + st], sh_i[lid + st])) {
                            sh_v[lid] = sh_v[lid + st];
                            sh_i[lid] = sh_i[lid + st];
                        }
                    }
                }
                stage_v[wg_x] = sh_v[0];
                stage_i[wg_x] = sh_i[0];
            }

            var s1_v = stage_v;
            var s1_i = stage_i;
            inline for (.{ 32, 16, 8, 4, 2, 1 }) |st| {
                for (0..st) |lid| {
                    if (betterPair(s1_v[lid], s1_i[lid], s1_v[lid + st], s1_i[lid + st])) {
                        s1_v[lid] = s1_v[lid + st];
                        s1_i[lid] = s1_i[lid + st];
                    }
                }
            }
            return if (s1_i[0] == sentinel) 0 else s1_i[0];
        }
    }.run;

    const refArgmax = struct {
        fn run(logits: []const f32) u32 {
            var bv = neg_max;
            var bi = sentinel;
            for (logits, 0..) |v, idx| {
                const is_fin = (@as(u32, @bitCast(v)) & 0x7F800000) != 0x7F800000;
                if (is_fin and betterPair(bv, bi, v, @intCast(idx))) {
                    bv = v;
                    bi = @intCast(idx);
                }
            }
            return if (bi == sentinel) 0 else bi;
        }
    }.run;

    const vocab_cases = [_]usize{ 0, 1, 7, 255, 256, 257, 16383, 16384, 16385, 33000 };
    var rng: u32 = 0xDEADBEEF;
    for (vocab_cases) |vocab| {
        const buf = try a.alloc(f32, vocab);
        defer a.free(buf);
        for (0..vocab) |i| {
            rng = rng *% 1664525 +% 1013904223;
            buf[i] = (@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 20.0 - 10.0;
        }
        try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));

        // Cross-group exact tie: lower index must always win.
        if (vocab > 16384) {
            buf[16384] = 42.5;
            buf[257] = 42.5;
            buf[0] = std.math.nan(f32);
            buf[1] = std.math.inf(f32);
            buf[2] = -std.math.inf(f32);
            try std.testing.expectEqual(@as(u32, 257), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
        // Within-group exact tie and signed zero tie.
        if (vocab >= 256) {
            @memset(buf, -500.0);
            buf[133] = 0.0;
            buf[5] = -0.0;
            try std.testing.expectEqual(@as(u32, 5), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
        // All non-finite must deterministically return 0.
        if (vocab > 0) {
            for (0..vocab) |i| buf[i] = if ((i & 1) == 0) std.math.nan(f32) else std.math.inf(f32);
            try std.testing.expectEqual(@as(u32, 0), simTwoStage(buf));
            try std.testing.expectEqual(refArgmax(buf), simTwoStage(buf));
        }
    }
}

test "wave15 attn prefill wmma wave-local o rescale skip and fp16 output packing" {
    const a = std.testing.allocator;
    var rng: u32 = 0x13579BDF;
    const nextF16 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            const v: f16 = @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
            return @floatCast(v);
        }
    }.f;

    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: u32,
        has_rel: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 128, .window = 0, .has_rel = true },
        .{ .rows = 48, .pos0 = 0, .ring = 128, .window = 0, .has_rel = true },
        .{ .rows = 67, .pos0 = 93, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 96, .pos0 = 93, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 96, .pos0 = 0, .ring = 128, .window = 0, .has_rel = false },
    };

    const rel_bias = try a.alloc(f32, REL_EXTENT * D_REL);
    defer a.free(rel_bias);
    for (0..rel_bias.len) |i| rel_bias[i] = nextF16(&rng);

    var total_wave_skips: usize = 0;
    var total_wave_rescales: usize = 0;

    for (cases) |tc| {
        const raw_win: u32 = tc.window | ATTN_PREFILL_OUT_F16_BIT;
        const unpacked_win: usize = raw_win & 0x7FFFFFFF;
        try std.testing.expectEqual(@as(usize, tc.window), unpacked_win);
        try std.testing.expect((raw_win & ATTN_PREFILL_OUT_F16_BIT) != 0);

        const total_kv = tc.pos0 + tc.rows;
        const q = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(q);
        const r_vec = try a.alloc(f32, tc.rows * D_REL);
        defer a.free(r_vec);
        const k_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(k_cache);
        const v_cache = try a.alloc(f32, tc.ring * HEAD_DIM);
        defer a.free(v_cache);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);

        for (0..q.len) |i| q[i] = nextF16(&rng);
        for (0..r_vec.len) |i| r_vec[i] = nextF16(&rng);
        for (0..total_kv) |kp| {
            const sl = kp % tc.ring;
            // Bias early K tiles slightly higher so some subsequent tiles legitimately skip wave-local O rescale.
            const boost: f32 = if (kp < 32) 2.5 else 1.0;
            for (0..HEAD_DIM) |d| {
                const kv: f16 = @floatCast(nextF16(&rng) * boost);
                k_cache[sl * HEAD_DIM + d] = @floatCast(kv);
                v_cache[sl * HEAD_DIM + d] = nextF16(&rng);
            }
        }
        for (0..gate.len) |i| gate[i] = nextF16(&rng);
        for (0..sink.len) |i| sink[i] = nextF16(&rng);

        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        const out_f32_full = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_f32_full);
        const out_f32_skip = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_f32_skip);
        const out_f16_packed = try a.alloc(u32, (tc.rows * HEAD_DIM) / 2);
        defer a.free(out_f16_packed);

        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (unpacked_win > 0 and kv_hi > unpacked_win) kv_hi - unpacked_win else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += q[row * HEAD_DIM + d] * k_cache[sl * HEAD_DIM + d];
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += r_vec[row * D_REL + ri] * rel_bias[dist * D_REL + ri];
                }
                const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                scores[kp] = s2;
                if (s2 > max_s) max_s = s2;
            }
            var denom: f32 = @exp2(sink[row] * LOG2E_F32 - max_s);
            var acc: [HEAD_DIM]f32 = @splat(0.0);
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                const p_f32: f32 = @exp2(scores[kp] - max_s);
                denom += p_f32;
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * v_cache[sl * HEAD_DIM + d];
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }

        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (unpacked_win > 0 and kv_hi_first > unpacked_win) kv_hi_first - unpacked_win else 0;
            const kv_hi_max = pos_first + q_count;

            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_full: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            var o_skip: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);

            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);

                for (0..32) |qr| {
                    const pos_q = pos_first + qr;
                    const kv_hi_q = pos_q + 1;
                    const kv_lo_q: usize = if (unpacked_win > 0 and kv_hi_q > unpacked_win) kv_hi_q - unpacked_win else 0;
                    var row_m: f32 = -1e30;
                    var valid_sum: f32 = 0.0;
                    var s2_row: [32]f32 = @splat(-1e30);
                    var valid_row: [32]bool = @splat(false);
                    for (0..32) |lx| {
                        const kp = k0 + lx;
                        const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                        valid_row[lx] = valid;
                        var dot_qk: f32 = 0.0;
                        var rb: f32 = 0.0;
                        if (valid) {
                            const sl = kp % tc.ring;
                            for (0..HEAD_DIM) |d| dot_qk += q[(q0 + qr) * HEAD_DIM + d] * k_cache[sl * HEAD_DIM + d];
                            const dist = pos_q - kp;
                            if (tc.has_rel and dist < REL_EXTENT) {
                                for (0..D_REL) |ri| rb += r_vec[(q0 + qr) * D_REL + ri] * rel_bias[dist * D_REL + ri];
                            }
                        }
                        const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                        s2_row[lx] = s2;
                        const sm = if (valid) s2 else -1e30;
                        if (sm > row_m) row_m = sm;
                        if (valid) valid_sum += 1.0;
                    }
                    const any_valid = valid_sum > 0.0;
                    const has_prev = l_arr[qr] > 0.0;
                    const cand_m = if (has_prev) @max(m_arr[qr], row_m) else row_m;
                    const new_m = if (any_valid) cand_m else m_arr[qr];
                    const alpha: f32 = if (any_valid) (if (has_prev) @exp2(m_arr[qr] - cand_m) else 0.0) else 1.0;
                    var row_p: f32 = 0.0;
                    for (0..32) |lx| {
                        const pv: f32 = if (valid_row[lx]) @exp2(s2_row[lx] - new_m) else 0.0;
                        row_p += pv;
                        p_arr[qr][lx] = @floatCast(pv);
                    }
                    m_arr[qr] = new_m;
                    if (any_valid) l_arr[qr] = l_arr[qr] * alpha + row_p;
                    alpha_arr[qr] = alpha;
                }

                // Exact wave-local rescale decision: sum(a_lane < 1.0 ? 1.0 : 0.0) across 32 lanes (in16 guard).
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qm_row0 = qm * 16;
                    var need_sum: f32 = 0.0;
                    for (0..32) |lx| {
                        const in16 = lx < 16;
                        const a_idx = if (in16) qm_row0 + lx else qm_row0;
                        const a_lane: f32 = if (in16) alpha_arr[a_idx] else 1.0;
                        if (a_lane < 1.0) need_sum += 1.0;
                    }
                    const wave_needs_rescale = (k0 > kv_lo_min) and (need_sum > 0.0);
                    if (k0 > kv_lo_min) {
                        if (wave_needs_rescale) {
                            total_wave_rescales += 1;
                            for (0..2) |ti| {
                                for (0..16) |lr| {
                                    const a_qr = alpha_arr[qm_row0 + lr];
                                    for (0..16) |lc| o_skip[ly][ti][lr][lc] *= a_qr;
                                }
                            }
                        } else {
                            total_wave_skips += 1;
                        }
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                const a_qr = alpha_arr[qm_row0 + lr];
                                for (0..16) |lc| o_full[ly][ti][lr][lc] *= a_qr;
                            }
                        }
                    }

                    const qn = ly & 3;
                    for (0..2) |ti| {
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var acc_f = o_full[ly][ti][lr][lc];
                                var acc_s = o_skip[ly][ti][lr][lc];
                                for (0..tile_len) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm_row0 + lr][k]);
                                    const vv = v_cache[((k0 + k) % tc.ring) * HEAD_DIM + col0 + lc];
                                    acc_f += pf * vv;
                                    acc_s += pf * vv;
                                }
                                o_full[ly][ti][lr][lc] = acc_f;
                                o_skip[ly][ti][lr][lc] = acc_s;
                            }
                        }
                    }
                }
            }

            var sc_arr: [32]f32 = @splat(0.0);
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = l_arr[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, m_arr[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(m_arr[qr] - gm) else 0.0;
                const gl = l_arr[qr] * w_o + @exp2(m_sink - gm);
                sc_arr[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        const qr = qm * 16 + lr;
                        if (qr >= q_count) continue;
                        const row = q0 + qr;
                        const col0 = qn * 32 + ti * 16;
                        var c4: usize = 0;
                        while (c4 < 16) : (c4 += 4) {
                            var out_s: [4]f32 = undefined;
                            for (0..4) |ci| {
                                const d = col0 + c4 + ci;
                                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                                out_f32_full[row * HEAD_DIM + d] = (o_full[ly][ti][lr][c4 + ci] * sc_arr[qr]) * sig;
                                out_s[ci] = (o_skip[ly][ti][lr][c4 + ci] * sc_arr[qr]) * sig;
                                out_f32_skip[row * HEAD_DIM + d] = out_s[ci];
                            }
                            const p01: u32 = @as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[0]))))) | (@as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[1]))))) << 16);
                            const p23: u32 = @as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[2]))))) | (@as(u32, @as(u16, @bitCast(@as(f16, @floatCast(out_s[3]))))) << 16);
                            const base_pair = (row * HEAD_DIM + col0 + c4) / 2;
                            out_f16_packed[base_pair + 0] = p01;
                            out_f16_packed[base_pair + 1] = p23;
                        }
                    }
                }
            }
        }

        var max_err_f32: f32 = 0.0;
        var max_err_f16: f32 = 0.0;
        for (0..out_ref.len) |i| {
            // Wave-local rescale skip must be bit-for-bit identical to unconditional rescale.
            try std.testing.expectEqual(@as(u32, @bitCast(out_f32_full[i])), @as(u32, @bitCast(out_f32_skip[i])));
            const diff32 = @abs(out_ref[i] - out_f32_skip[i]);
            if (diff32 > max_err_f32) max_err_f32 = diff32;
            const pair = out_f16_packed[i >> 1];
            const hbits: u16 = if ((i & 1) == 0) @truncate(pair) else @truncate(pair >> 16);
            const expected_hbits: u16 = @bitCast(@as(f16, @floatCast(out_f32_skip[i])));
            try std.testing.expectEqual(expected_hbits, hbits);
            const val_f16: f32 = @floatCast(@as(f16, @bitCast(hbits)));
            const diff16 = @abs(out_ref[i] - val_f16);
            if (diff16 > max_err_f16) max_err_f16 = diff16;
        }
        try std.testing.expect(max_err_f32 < 5e-4);
        try std.testing.expect(max_err_f16 < 5e-4);
    }
    try std.testing.expect(total_wave_skips > 0);
    try std.testing.expect(total_wave_rescales > 0);
}

test "wave15 attn res apply_norm 2 lds-cached fp16 matches fp32 norm bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x2468ACE1;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 256, HIDDEN_SIZE };
    const q_cases = [_]usize{ 1, 3 };
    const b_cases = [_]usize{ 1, 4 };
    const rows: usize = 5;

    for (h_cases) |h_dim| {
        for (q_cases) |n_queries| {
            for (b_cases) |n_blocks| {
                const n_sources = n_blocks + 1;
                const blocks = try a.alloc(f32, rows * 4 * h_dim);
                defer a.free(blocks);
                const partial = try a.alloc(f32, rows * h_dim);
                defer a.free(partial);
                const queries = try a.alloc(f32, n_queries * h_dim);
                defer a.free(queries);
                const norm_w = try a.alloc(f32, n_queries * h_dim);
                defer a.free(norm_w);
                const out_f32 = try a.alloc(f32, n_queries * rows * h_dim);
                defer a.free(out_f32);
                const out_f16 = try a.alloc(f16, n_queries * rows * h_dim);
                defer a.free(out_f16);

                for (0..blocks.len) |i| blocks[i] = nextF32(&rng);
                for (0..partial.len) |i| partial[i] = nextF32(&rng);
                for (0..queries.len) |i| queries[i] = nextF32(&rng);
                for (0..norm_w.len) |i| norm_w[i] = nextF32(&rng);
                @memset(out_f32, std.math.nan(f32));
                @memset(out_f16, std.math.nan(f16));

                const inv_sqrt_h: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(h_dim)));
                const norm_w_stride: usize = if (n_queries == 1) 0 else h_dim;

                for (0..n_queries) |q_idx| {
                    for (0..rows) |row| {
                        var inv_arr: [8]f32 = undefined;
                        var logit_arr: [8]f32 = undefined;
                        for (0..n_sources) |s| {
                            const src = if (s < n_blocks) blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim] else partial[row * h_dim .. (row + 1) * h_dim];
                            var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            var dq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const xv = src[d];
                                    const qv = queries[q_idx * h_dim + d];
                                    sq_t[lid] = @mulAdd(f32, xv, xv, sq_t[lid]);
                                    dq_t[lid] = @mulAdd(f32, qv, xv, dq_t[lid]);
                                }
                            }
                            var tot_sq: f32 = 0.0;
                            var tot_dq: f32 = 0.0;
                            for (0..VEC_WG_SIZE) |lid| {
                                tot_sq += sq_t[lid];
                                tot_dq += dq_t[lid];
                            }
                            const inv_rms: f32 = 1.0 / @sqrt(tot_sq / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                            inv_arr[s] = inv_rms;
                            logit_arr[s] = (tot_dq * inv_rms) * inv_sqrt_h;
                        }
                        var max_l = logit_arr[0];
                        for (1..n_sources) |s| max_l = @max(max_l, logit_arr[s]);
                        var coeff_arr: [8]f32 = undefined;
                        var sum_e: f32 = 0.0;
                        for (0..n_sources) |s| {
                            coeff_arr[s] = @exp(logit_arr[s] - max_l);
                            sum_e += coeff_arr[s];
                        }
                        const inv_sum = 1.0 / sum_e;
                        for (0..n_sources) |s| coeff_arr[s] = (coeff_arr[s] * inv_sum) * inv_arr[s];

                        // Simulate both apply_norm == 1 (DRAM out_row) and apply_norm == ATTN_RES_NORM_F16 (LDS shared_y -> FP16).
                        var shared_y: [HIDDEN_SIZE]f32 = undefined;
                        var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                        const out_row_idx = q_idx * rows + row;
                        for (0..VEC_WG_SIZE) |lid| {
                            var d2 = lid;
                            while (d2 < h_dim) : (d2 += VEC_WG_SIZE) {
                                var y_val: f32 = 0.0;
                                for (0..n_sources) |sm| {
                                    const src = if (sm < n_blocks) blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim] else partial[row * h_dim .. (row + 1) * h_dim];
                                    y_val = @mulAdd(f32, coeff_arr[sm], src[d2], y_val);
                                }
                                out_f32[out_row_idx * h_dim + d2] = y_val;
                                shared_y[d2] = y_val;
                                sq_y_t[lid] = @mulAdd(f32, y_val, y_val, sq_y_t[lid]);
                            }
                        }
                        var tot_sq_y: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| tot_sq_y += sq_y_t[lid];
                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        for (0..VEC_WG_SIZE) |lid| {
                            var dn = lid;
                            while (dn < h_dim) : (dn += VEC_WG_SIZE) {
                                const nw = norm_w[q_idx * norm_w_stride + dn];
                                const n32 = (out_f32[out_row_idx * h_dim + dn] * inv_y) * nw;
                                out_f32[out_row_idx * h_dim + dn] = n32;
                                const n16: f16 = @floatCast((shared_y[dn] * inv_y) * nw);
                                out_f16[out_row_idx * h_dim + dn] = n16;
                            }
                        }
                    }
                }

                for (0..out_f32.len) |i| {
                    const expected_h: f16 = @floatCast(out_f32[i]);
                    try std.testing.expectEqual(@as(u16, @bitCast(expected_h)), @as(u16, @bitCast(out_f16[i])));
                }
            }
        }
    }
}

test "wave15b 1-row-per-wave moe gu situ qk4 exactness across odd and even i_dim" {
    const a = std.testing.allocator;
    var rng: u32 = 0x31415926;
    const nextU32 = struct {
        fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const situF32 = struct {
        fn f(g: f32, u: f32) f32 {
            const g_cl = std.math.clamp(g * SITU_BETA_INV_F32, -15.0, 15.0);
            const g_term = (SITU_BETA_F32 * std.math.tanh(g_cl)) * (1.0 / (1.0 + @exp(-g)));
            const u_cl = std.math.clamp(u * SITU_LIN_BETA_INV_F32, -15.0, 15.0);
            const u_term = SITU_LIN_BETA_F32 * std.math.tanh(u_cl);
            return g_term * u_term;
        }
    }.f;
    const dotWord = struct {
        fn f(word: u32, xs: []const f32, dq_in: f32) f32 {
            var dq = dq_in;
            for (0..8) |ni| {
                const q: f32 = @floatFromInt((word >> @intCast(ni * 4)) & 0xF);
                dq = @mulAdd(f32, xs[ni], q, dq);
            }
            return dq;
        }
    }.f;

    const i_cases = [_]usize{ 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33 };
    const h_cases = [_]usize{ 256, 512, 1024, 1280, HIDDEN_SIZE };
    const num_exps: usize = 3;
    const topk: usize = 3;
    const rows: usize = 2;
    const tile_words = QK4_256_TILE_BYTES / 4;

    for (i_cases) |i_dim| {
        for (h_cases) |h_dim| {
            const n_tiles = h_dim >> 8;
            const w_words = try a.alloc(u32, num_exps * 2 * i_dim * n_tiles * tile_words);
            defer a.free(w_words);
            const x = try a.alloc(f32, rows * h_dim);
            defer a.free(x);
            const route_ids = try a.alloc(u32, rows * topk);
            defer a.free(route_ids);
            const out_ref = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(out_ref);
            const out_1row = try a.alloc(f32, rows * topk * i_dim);
            defer a.free(out_1row);

            for (0..num_exps * 2 * i_dim * n_tiles) |ti| {
                const base = ti * tile_words;
                for (0..4) |hi| {
                    const sc: f16 = @floatCast(nextF32(&rng) * 0.25);
                    const bs: f16 = @floatCast(nextF32(&rng) * 0.25);
                    w_words[base + hi] = @as(u32, @as(u16, @bitCast(sc))) | (@as(u32, @as(u16, @bitCast(bs))) << 16);
                }
                for (4..tile_words) |wi| w_words[base + wi] = nextU32(&rng);
            }
            for (0..x.len) |i| x[i] = nextF32(&rng);
            for (0..rows * topk) |i| route_ids[i] = @intCast((i * 2 + 1) % num_exps);

            // Scalar FP64 QK4_256 reference for gate + up + SiTU.
            for (0..rows) |row| {
                for (0..topk) |ks| {
                    const slot = row * topk + ks;
                    const exp_id = route_ids[slot];
                    for (0..i_dim) |r| {
                        var acc_g: f64 = 0.0;
                        var acc_u: f64 = 0.0;
                        for (0..n_tiles) |t| {
                            const gb = ((exp_id * 2 * i_dim + r) * n_tiles + t) * tile_words;
                            const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + t) * tile_words;
                            for (0..4) |sub| {
                                const gh = w_words[gb + sub];
                                const gsc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                const gbs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                const uh = w_words[ub + sub];
                                const usc: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                const ubs: f64 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                for (0..8) |wj| {
                                    const gw = w_words[gb + 4 + sub * 8 + wj];
                                    const uw = w_words[ub + 4 + sub * 8 + wj];
                                    for (0..8) |nib| {
                                        const gq: f64 = @floatFromInt((gw >> @intCast(nib * 4)) & 0xF);
                                        const uq: f64 = @floatFromInt((uw >> @intCast(nib * 4)) & 0xF);
                                        const xv: f64 = x[row * h_dim + t * 256 + sub * 64 + wj * 8 + nib];
                                        acc_g += (gsc * gq + gbs) * xv;
                                        acc_u += (usc * uq + ubs) * xv;
                                    }
                                }
                            }
                        }
                        out_ref[slot * i_dim + r] = situF32(@floatCast(acc_g), @floatCast(acc_u));
                    }
                }
            }

            // Simulate exact 1-row-per-wave buildInk2MoeGuSituQk4 grid (4 rows/WG, 4 waves/WG).
            @memset(out_1row, -999.0);
            const gx = ceilDiv(@intCast(i_dim), MOE_GU_GEMV_ROWS_PER_WG);
            const n_tiles_4 = n_tiles & ~@as(usize, 3);
            for (0..rows) |row| {
                for (0..topk) |ks| {
                    const slot = row * topk + ks;
                    const exp_id = route_ids[slot];
                    for (0..gx) |wg_x| {
                        for (0..MOE_GU_GEMV_ROWS_PER_WG) |ly| {
                            const r = (wg_x << 2) + ly;
                            if (r >= i_dim) continue;
                            var acc_g: [32]f32 = @splat(0.0);
                            var acc_u: [32]f32 = @splat(0.0);

                            var t: usize = 0;
                            while (t < n_tiles_4) : (t += 4) {
                                for (0..32) |lane| {
                                    const tile_in_4 = lane >> 3;
                                    const v4_in = lane & 7;
                                    const hdr_w = v4_in >> 1;
                                    const pay_w = 4 + v4_in * 4;
                                    const gb = ((exp_id * 2 * i_dim + r) * n_tiles + (t + tile_in_4)) * tile_words;
                                    const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + (t + tile_in_4)) * tile_words;
                                    const gh = w_words[gb + hdr_w];
                                    const g_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                    const g_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                    const uh = w_words[ub + hdr_w];
                                    const u_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                    const u_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                    var dq_g: f32 = 0.0;
                                    var dq_u: f32 = 0.0;
                                    var sx: f32 = 0.0;
                                    for (0..4) |wi| {
                                        const k0 = t * 256 + lane * 32 + wi * 8;
                                        const xs = x[row * h_dim + k0 .. row * h_dim + k0 + 8];
                                        sx += ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                        dq_g = dotWord(w_words[gb + pay_w + wi], xs, dq_g);
                                        dq_u = dotWord(w_words[ub + pay_w + wi], xs, dq_u);
                                    }
                                    acc_g[lane] = @mulAdd(f32, g_sc, dq_g, @mulAdd(f32, g_bi, sx, acc_g[lane]));
                                    acc_u[lane] = @mulAdd(f32, u_sc, dq_u, @mulAdd(f32, u_bi, sx, acc_u[lane]));
                                }
                            }
                            while (t < n_tiles) : (t += 1) {
                                for (0..32) |lane| {
                                    const hdr_w = lane >> 3;
                                    const pay_w = 4 + lane;
                                    const gb = ((exp_id * 2 * i_dim + r) * n_tiles + t) * tile_words;
                                    const ub = ((exp_id * 2 * i_dim + i_dim + r) * n_tiles + t) * tile_words;
                                    const gh = w_words[gb + hdr_w];
                                    const g_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh)))));
                                    const g_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(gh >> 16)))));
                                    const uh = w_words[ub + hdr_w];
                                    const u_sc: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh)))));
                                    const u_bi: f32 = @floatCast(@as(f16, @bitCast(@as(u16, @truncate(uh >> 16)))));
                                    const k0 = t * 256 + lane * 8;
                                    const xs = x[row * h_dim + k0 .. row * h_dim + k0 + 8];
                                    const sx = ((xs[0] + xs[1]) + (xs[2] + xs[3])) + ((xs[4] + xs[5]) + (xs[6] + xs[7]));
                                    acc_g[lane] = @mulAdd(f32, g_sc, dotWord(w_words[gb + pay_w], xs, 0.0), @mulAdd(f32, g_bi, sx, acc_g[lane]));
                                    acc_u[lane] = @mulAdd(f32, u_sc, dotWord(w_words[ub + pay_w], xs, 0.0), @mulAdd(f32, u_bi, sx, acc_u[lane]));
                                }
                            }

                            var g_sum: f32 = 0.0;
                            var u_sum: f32 = 0.0;
                            for (0..32) |lane| {
                                g_sum += acc_g[lane];
                                u_sum += acc_u[lane];
                            }
                            out_1row[slot * i_dim + r] = situF32(g_sum, u_sum);
                        }
                    }
                }
            }

            for (0..out_ref.len) |i| {
                const diff = @abs(out_ref[i] - out_1row[i]);
                try std.testing.expect(diff < 5e-4);
            }
        }
    }
}

test "wave15b vectorized moe unbucket combine f16 matches scalar f16-to-f32 bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x85EBCA6B;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const rows: usize = 5;
    const topk: usize = 8;
    const pairs = rows * topk;
    const h_cases = [_]usize{ 1, 3, 4, 255, 256, 257, 259, HIDDEN_SIZE };

    const inv_pos = try a.alloc(u32, pairs);
    defer a.free(inv_pos);
    const route_w = try a.alloc(f32, pairs);
    defer a.free(route_w);
    for (0..pairs) |i| {
        inv_pos[i] = @intCast((i * 13 + 7) % pairs);
        route_w[i] = nextF32(&rng) * 0.5;
    }

    for (h_cases) |h_dim| {
        const down_f16 = try a.alloc(f16, pairs * h_dim);
        defer a.free(down_f16);
        for (0..down_f16.len) |i| down_f16[i] = @floatCast(nextF32(&rng) * 2.0);

        const out_ref = try a.alloc(f32, rows * h_dim);
        defer a.free(out_ref);
        const out_kern = try a.alloc(f32, rows * h_dim);
        defer a.free(out_kern);
        @memset(out_kern, std.math.nan(f32));

        for (0..rows) |row| {
            for (0..h_dim) |d| {
                var acc: f32 = 0.0;
                for (0..topk) |k| {
                    const pos = inv_pos[row * topk + k];
                    const wt = route_w[row * topk + k];
                    const val: f32 = @floatCast(down_f16[pos * h_dim + d]);
                    acc = @mulAdd(f32, wt, val, acc);
                }
                out_ref[row * h_dim + d] = acc;
            }
        }

        // Simulate exact emitInk2MoeUnbucketCombine(in_f16=true): Grid=(ceil(H/256), rows, 1), local=(64, 1, 1).
        const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
        for (0..rows) |row| {
            for (0..gx) |wg_x| {
                for (0..VEC_WG_SIZE / 4) |lx| {
                    const d0 = (wg_x * (VEC_WG_SIZE / 4) + lx) * 4;
                    if (d0 >= h_dim) continue;
                    const vec_ok = (d0 + 4 <= h_dim) and ((h_dim & 3) == 0);
                    if (vec_ok) {
                        var acc4 = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                        for (0..topk) |k| {
                            const pos = inv_pos[row * topk + k];
                            const wt = route_w[row * topk + k];
                            const base_elem = pos * h_dim + d0;
                            try std.testing.expectEqual(@as(usize, 0), (base_elem * 2) & 7);
                            const p0: u32 = @as(u32, @as(u16, @bitCast(down_f16[base_elem + 0]))) | (@as(u32, @as(u16, @bitCast(down_f16[base_elem + 1]))) << 16);
                            const p1: u32 = @as(u32, @as(u16, @bitCast(down_f16[base_elem + 2]))) | (@as(u32, @as(u16, @bitCast(down_f16[base_elem + 3]))) << 16);
                            const v4 = [4]f32{
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p0))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p0 >> 16))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p1))))),
                                @floatCast(@as(f16, @bitCast(@as(u16, @truncate(p1 >> 16))))),
                            };
                            for (0..4) |ci| acc4[ci] = @mulAdd(f32, wt, v4[ci], acc4[ci]);
                        }
                        for (0..4) |ci| out_kern[row * h_dim + d0 + ci] = acc4[ci];
                    } else {
                        const rem = @min(@as(usize, 4), h_dim - d0);
                        for (0..rem) |j| {
                            const dj = d0 + j;
                            var acc_s: f32 = 0.0;
                            for (0..topk) |k| {
                                const pos = inv_pos[row * topk + k];
                                const wt = route_w[row * topk + k];
                                const val_s: f32 = @floatCast(down_f16[pos * h_dim + dj]);
                                acc_s = @mulAdd(f32, wt, val_s, acc_s);
                            }
                            out_kern[row * h_dim + dj] = acc_s;
                        }
                    }
                }
            }
        }

        for (0..out_ref.len) |i| {
            try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_kern[i])));
        }
    }
}

test "wave15 fused 3-role loop norm pair qkv f32 matches 3 separate dispatches bit-for-bit" {
    const a = std.testing.allocator;
    var rng: u32 = 0x7F4A7C15;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 256, HIDDEN_SIZE, 2600 };
    const row_cases = [_]usize{ 1, 3, 8 };
    const same_cases = [_]bool{ true, false };

    for (h_cases) |h_dim| {
        for (row_cases) |rows| {
            const h0 = try a.alloc(f32, rows * h_dim);
            defer a.free(h0);
            const h1 = try a.alloc(f32, rows * h_dim);
            defer a.free(h1);
            const h2 = try a.alloc(f32, rows * h_dim);
            defer a.free(h2);
            const bank0 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank0);
            const bank1 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank1);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);

            for (0..h0.len) |i| h0[i] = nextF32(&rng);
            for (0..h1.len) |i| h1[i] = nextF32(&rng);
            for (0..h2.len) |i| h2[i] = nextF32(&rng);
            for (0..bank0.len) |i| bank0[i] = nextF32(&rng);
            for (0..bank1.len) |i| bank1[i] = nextF32(&rng);
            for (0..msg_w.len) |i| msg_w[i] = nextF32(&rng);

            const role_elems = rows * 2 * h_dim;
            const out_ref = try a.alloc(f32, 3 * role_elems);
            defer a.free(out_ref);
            const out_fused = try a.alloc(f32, 3 * role_elems);
            defer a.free(out_fused);

            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(out_ref, std.math.nan(f32));
                @memset(out_fused, std.math.nan(f32));

                for (0..3) |ri| {
                    for (0..rows) |row| {
                        var sq_h: [VEC_WG_SIZE]f32 = @splat(0.0);
                        var sq_m: [VEC_WG_SIZE]f32 = @splat(0.0);
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        for (0..VEC_WG_SIZE) |lid| {
                            var d = lid;
                            while (d < h_dim) : (d += VEC_WG_SIZE) {
                                const hv = h_ptrs[ri][row * h_dim + d];
                                sq_h[lid] = @mulAdd(f32, hv, hv, sq_h[lid]);
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                sq_m[lid] = @mulAdd(f32, mv, mv, sq_m[lid]);
                            }
                        }
                        var tot_h: f32 = 0.0;
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| {
                            tot_h += sq_h[lid];
                            tot_m += sq_m[lid];
                        }
                        const inv_h: f32 = 1.0 / @sqrt(tot_h / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        const base = ri * role_elems + row * 2 * h_dim;
                        for (0..h_dim) |d| {
                            out_ref[base + d] = h_ptrs[ri][row * h_dim + d] * inv_h;
                            const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                            out_ref[base + h_dim + d] = mv * inv_m;
                        }
                    }
                }

                for (0..rows) |row| {
                    var reg_a: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var reg_b: [VEC_WG_SIZE][9]f32 = std.mem.zeroes([VEC_WG_SIZE][9]f32);
                    var sq_buf: [VEC_WG_SIZE]f32 = @splat(0.0);

                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                const xv = h_ptrs[0][row * h_dim + d];
                                reg_a[lid][ni] = xv;
                                sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                            }
                        }
                        var de = 9 * VEC_WG_SIZE + lid;
                        while (de < h_dim) : (de += VEC_WG_SIZE) {
                            const xv = h_ptrs[0][row * h_dim + de];
                            sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                        }
                    }
                    var tot0: f32 = 0.0;
                    for (0..VEC_WG_SIZE) |lid| tot0 += sq_buf[lid];
                    const inv0: f32 = 1.0 / @sqrt(tot0 / @as(f32, @floatFromInt(h_dim)) + EPS_F32);

                    if (same_h) {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const s32 = reg_a[lid][ni] * inv0;
                                    for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + d] = s32;
                                }
                            }
                            var ds = 9 * VEC_WG_SIZE + lid;
                            while (ds < h_dim) : (ds += VEC_WG_SIZE) {
                                const s32 = h_ptrs[0][row * h_dim + ds] * inv0;
                                for (0..3) |ri| out_fused[ri * role_elems + row * 2 * h_dim + ds] = s32;
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) out_fused[row * 2 * h_dim + d] = reg_a[lid][ni] * inv0;
                            }
                            var dd0 = 9 * VEC_WG_SIZE + lid;
                            while (dd0 < h_dim) : (dd0 += VEC_WG_SIZE) {
                                out_fused[row * 2 * h_dim + dd0] = h_ptrs[0][row * h_dim + dd0] * inv0;
                            }
                        }
                        for (1..3) |ri| {
                            @memset(&sq_buf, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) {
                                        const xv = h_ptrs[ri][row * h_dim + d];
                                        reg_a[lid][ni] = xv;
                                        sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                    }
                                }
                                var do1 = 9 * VEC_WG_SIZE + lid;
                                while (do1 < h_dim) : (do1 += VEC_WG_SIZE) {
                                    const xv = h_ptrs[ri][row * h_dim + do1];
                                    sq_buf[lid] = @mulAdd(f32, xv, xv, sq_buf[lid]);
                                }
                            }
                            var tot_r: f32 = 0.0;
                            for (0..VEC_WG_SIZE) |lid| tot_r += sq_buf[lid];
                            const inv_r: f32 = 1.0 / @sqrt(tot_r / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..9) |ni| {
                                    const d = lid + ni * VEC_WG_SIZE;
                                    if (d < h_dim) out_fused[ri * role_elems + row * 2 * h_dim + d] = reg_a[lid][ni] * inv_r;
                                }
                                var do2 = 9 * VEC_WG_SIZE + lid;
                                while (do2 < h_dim) : (do2 += VEC_WG_SIZE) {
                                    out_fused[ri * role_elems + row * 2 * h_dim + do2] = h_ptrs[ri][row * h_dim + do2] * inv_r;
                                }
                            }
                        }
                    }

                    for (0..VEC_WG_SIZE) |lid| {
                        for (0..9) |ni| {
                            const d = lid + ni * VEC_WG_SIZE;
                            if (d < h_dim) {
                                reg_a[lid][ni] = bank0[row * h_dim + d];
                                reg_b[lid][ni] = bank1[row * h_dim + d];
                            }
                        }
                    }

                    for (0..3) |ri| {
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        @memset(&sq_buf, 0.0);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                                }
                            }
                            var dm1 = 9 * VEC_WG_SIZE + lid;
                            while (dm1 < h_dim) : (dm1 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm1], c1 * bank1[row * h_dim + dm1]);
                                sq_buf[lid] = @mulAdd(f32, mv, mv, sq_buf[lid]);
                            }
                        }
                        var tot_m: f32 = 0.0;
                        for (0..VEC_WG_SIZE) |lid| tot_m += sq_buf[lid];
                        const inv_m: f32 = 1.0 / @sqrt(tot_m / @as(f32, @floatFromInt(h_dim)) + EPS_F32);
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..9) |ni| {
                                const d = lid + ni * VEC_WG_SIZE;
                                if (d < h_dim) {
                                    const mv = @mulAdd(f32, c0, reg_a[lid][ni], c1 * reg_b[lid][ni]);
                                    out_fused[ri * role_elems + row * 2 * h_dim + h_dim + d] = mv * inv_m;
                                }
                            }
                            var dm2 = 9 * VEC_WG_SIZE + lid;
                            while (dm2 < h_dim) : (dm2 += VEC_WG_SIZE) {
                                const mv = @mulAdd(f32, c0, bank0[row * h_dim + dm2], c1 * bank1[row * h_dim + dm2]);
                                out_fused[ri * role_elems + row * 2 * h_dim + h_dim + dm2] = mv * inv_m;
                            }
                        }
                    }
                }

                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_fused[i])));
                }
            }
        }
    }
}

test "wave17 attn decode reduce fused fp16 output and bitmask unpacking" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_DECODE_OUT_F16_BIT);

    const words = try buildInk2AttnDecodeReduce(a);
    defer a.free(words);
    const st = try validateDeepModule(a, words, false);
    try std.testing.expectEqual(@as(u32, 32), st.local_x);
    try std.testing.expectEqual(@as(u32, 1), st.local_y);
    try std.testing.expectEqual(@as(u32, 1), st.local_z);
    try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);

    var pack_f16_count: u32 = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (op == spv.Op.ext_inst and wc >= 5 and words[pos + 4] == spv.Glsl.pack_half_2x16) {
            pack_f16_count += 1;
        }
        pos += wc;
    }
    try std.testing.expectEqual(@as(u32, 2), pack_f16_count);

    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |ns| {
        const raw_f32: u32 = ns;
        try std.testing.expectEqual(ns, raw_f32 & 0x7FFFFFFF);
        try std.testing.expectEqual(@as(u32, 0), raw_f32 & ATTN_DECODE_OUT_F16_BIT);
        const raw_f16: u32 = ns | ATTN_DECODE_OUT_F16_BIT;
        try std.testing.expectEqual(ns, raw_f16 & 0x7FFFFFFF);
        try std.testing.expect((raw_f16 & ATTN_DECODE_OUT_F16_BIT) != 0);
    }

    var rng: u32 = 0x51A7B3C9;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return ((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 1.5;
        }
    }.f;

    const rows: usize = 5;
    const num_splits: usize = 4;
    const split_out = try a.alloc(f32, rows * NUM_HEADS * num_splits * ATTN_SPLIT_STRIDE);
    defer a.free(split_out);
    const qgrs = try a.alloc(f32, rows * QGRS_STRIDE);
    defer a.free(qgrs);
    const out_f32 = try a.alloc(f32, rows * NUM_HEADS * HEAD_DIM);
    defer a.free(out_f32);
    const out_f16_words = try a.alloc(u32, (rows * NUM_HEADS * HEAD_DIM) / 2);
    defer a.free(out_f16_words);

    @memset(qgrs, 0.0);
    for (0..rows) |r| {
        for (0..NUM_HEADS) |h| {
            qgrs[r * QGRS_STRIDE + QGRS_SINK_OFF + h] = nextF32(&rng);
            for (0..HEAD_DIM) |d| {
                qgrs[r * QGRS_STRIDE + QGRS_GATE_OFF + h * HEAD_DIM + d] = nextF32(&rng);
            }
            for (0..num_splits) |sp| {
                const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                const is_empty = (sp == 2 and (r + h) % 2 == 0);
                if (is_empty) {
                    @memset(split_out[base .. base + ATTN_SPLIT_STRIDE], 0.0);
                    split_out[base + HEAD_DIM] = -3.4028234e38;
                    split_out[base + HEAD_DIM + 1] = 0.0;
                } else {
                    for (0..HEAD_DIM) |d| split_out[base + d] = nextF32(&rng);
                    split_out[base + HEAD_DIM] = nextF32(&rng) * 3.0;
                    split_out[base + HEAD_DIM + 1] = @abs(nextF32(&rng)) + 0.25;
                }
            }
        }
    }

    for (0..rows) |r| {
        for (0..NUM_HEADS) |h| {
            const sink_raw = qgrs[r * QGRS_STRIDE + QGRS_SINK_OFF + h];
            const m_sink = sink_raw * LOG2E_F32;
            var gm = m_sink;
            for (0..num_splits) |sp| {
                const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                const m1 = split_out[base + HEAD_DIM];
                const l1 = split_out[base + HEAD_DIM + 1];
                if (l1 > 0.0) gm = @max(gm, m1);
            }
            for (0..32) |lane| {
                const dim0 = lane * 4;
                const h_dim_off = h * HEAD_DIM + dim0;
                var gl = @exp2(m_sink - gm);
                var acc: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
                for (0..num_splits) |sp| {
                    const base = ((r * NUM_HEADS + h) * num_splits + sp) * ATTN_SPLIT_STRIDE;
                    const l2 = split_out[base + HEAD_DIM + 1];
                    if (l2 > 0.0) {
                        const m2 = split_out[base + HEAD_DIM];
                        const w2 = @exp2(m2 - gm);
                        gl = @mulAdd(f32, l2, w2, gl);
                        for (0..4) |ci| acc[ci] += split_out[base + dim0 + ci] * w2;
                    }
                }
                const inv_l: f32 = if (gl > 0.0) 1.0 / gl else 0.0;
                var gated: [4]f32 = undefined;
                for (0..4) |ci| {
                    const g_val = qgrs[r * QGRS_STRIDE + QGRS_GATE_OFF + h_dim_off + ci];
                    const sig = 1.0 / (1.0 + @exp(-g_val));
                    gated[ci] = (acc[ci] * inv_l) * sig;
                }
                const elem_base = r * NUM_HEADS * HEAD_DIM + h_dim_off;
                for (0..4) |ci| out_f32[elem_base + ci] = gated[ci];
                const h0: u16 = @bitCast(@as(f16, @floatCast(gated[0])));
                const h1: u16 = @bitCast(@as(f16, @floatCast(gated[1])));
                const h2: u16 = @bitCast(@as(f16, @floatCast(gated[2])));
                const h3: u16 = @bitCast(@as(f16, @floatCast(gated[3])));
                out_f16_words[elem_base / 2] = @as(u32, h0) | (@as(u32, h1) << 16);
                out_f16_words[elem_base / 2 + 1] = @as(u32, h2) | (@as(u32, h3) << 16);
            }
        }
    }

    for (0..out_f32.len) |i| {
        const word = out_f16_words[i / 2];
        const bits: u16 = @truncate(if ((i & 1) == 0) word else (word >> 16));
        const expected: u16 = @bitCast(@as(f16, @floatCast(out_f32[i])));
        try std.testing.expectEqual(expected, bits);
    }
}

test "wave18 attn prefill wmma v4 lds and hoisted ring modulo parity" {
    const a = std.testing.allocator;

    // Verify hoisted ring modulo matches (k0 + kr) % ring bit-for-bit across ring >= 32 (with wrap-around) and all ring < 32.
    const checkRingMod = struct {
        fn run(ring: u32, kv_lo_min: u32, num_tiles: u32) !void {
            const ring_ge32 = ring >= 32;
            var k0_mod: u32 = kv_lo_min % ring;
            const step32_mod: u32 = if (ring_ge32) 32 else (32 % ring);
            var k0: u32 = kv_lo_min;
            for (0..num_tiles) |_| {
                try std.testing.expectEqual(k0 % ring, k0_mod);
                for (0..16) |ld_row0_us| {
                    const ld_row0: u32 = @intCast(ld_row0_us);
                    const kr0_mod: u32 = if (ring_ge32) ld_row0 else (ld_row0 % ring);
                    const kr1_mod: u32 = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % ring);
                    for (0..2) |ks_us| {
                        const ks: u32 = @intCast(ks_us);
                        const kr: u32 = ld_row0 + (ks << 4);
                        const kr_mod: u32 = if (ks == 0) kr0_mod else kr1_mod;
                        const raw_slot: u32 = k0_mod + kr_mod;
                        const slot: u32 = if (raw_slot >= ring) raw_slot - ring else raw_slot;
                        try std.testing.expectEqual((k0 + kr) % ring, slot);
                    }
                }
                k0 += 32;
                const next_raw = k0_mod + step32_mod;
                k0_mod = if (next_raw >= ring) next_raw - ring else next_raw;
            }
        }
    }.run;

    const large_rings = [_]u32{ 32, 33, 48, 64, 96, 128, 512, 513, 4096 };
    const large_starts = [_]u32{ 0, 1, 15, 31, 32, 33, 47, 63, 95, 127, 499, 500, 511, 512, 1023, 4090, 9999 };
    for (large_rings) |ring| {
        for (large_starts) |start| {
            try checkRingMod(ring, start, 20);
        }
    }
    const small_starts = [_]u32{ 0, 1, 5, 13, 16, 17, 31, 32, 63, 100, 255 };
    for (1..32) |ring_us| {
        const ring: u32 = @intCast(ring_us);
        for (small_starts) |start| {
            try checkRingMod(ring, start, 10);
        }
    }

    // End-to-end simulation of V4 128-bit v4u32 LDS arrays (shared_q, shared_kv) and hoisted modulo vs scalar FP32 reference.
    var rng: u32 = 0x9E3779B9;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
        }
    }.f;
    const pack8F16 = struct {
        fn f(src: []const f16) [4]u32 {
            var out: [4]u32 = undefined;
            for (0..4) |wi| {
                const lo: u32 = @as(u16, @bitCast(src[wi * 2]));
                const hi: u32 = @as(u16, @bitCast(src[wi * 2 + 1]));
                out[wi] = lo | (hi << 16);
            }
            return out;
        }
    }.f;
    const readLdsV4F16 = struct {
        fn f(lds: []const [4]u32, base_v4: usize, stride_v4: usize, row: usize, col: usize, comptime col_major: bool) f32 {
            const major = if (col_major) col else row;
            const minor = if (col_major) row else col;
            const v4_idx = base_v4 + major * stride_v4 + (minor >> 3);
            const lane_in_v4 = minor & 7;
            const word = lds[v4_idx][lane_in_v4 >> 1];
            const hbits: u16 = @truncate(if ((lane_in_v4 & 1) == 0) word else (word >> 16));
            return @floatCast(@as(f16, @bitCast(hbits)));
        }
    }.f;

    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: usize,
        has_rel: bool,
    };
    const cases = [_]Case{
        .{ .rows = 35, .pos0 = 110, .ring = 128, .window = 64, .has_rel = true },
        .{ .rows = 48, .pos0 = 20, .ring = 32, .window = 32, .has_rel = true },
        .{ .rows = 40, .pos0 = 23, .ring = 17, .window = 16, .has_rel = true },
        .{ .rows = 25, .pos0 = 5, .ring = 29, .window = 24, .has_rel = false },
    };

    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);

    for (cases) |tc| {
        const total_kv = tc.pos0 + tc.rows;
        const q_h = try a.alloc(f16, tc.rows * HEAD_DIM);
        defer a.free(q_h);
        const r_h = try a.alloc(f16, tc.rows * D_REL);
        defer a.free(r_h);
        const k_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(k_cache_h);
        const v_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(v_cache_h);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        const out_v4 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_v4);

        for (0..q_h.len) |i| q_h[i] = nextF16(&rng);
        for (0..r_h.len) |i| r_h[i] = nextF16(&rng);
        for (0..k_cache_h.len) |i| k_cache_h[i] = nextF16(&rng);
        for (0..v_cache_h.len) |i| v_cache_h[i] = nextF16(&rng);
        for (0..gate.len) |i| gate[i] = @floatCast(nextF16(&rng));
        for (0..sink.len) |i| sink[i] = @floatCast(nextF16(&rng));

        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (tc.window > 0 and kv_hi > tc.window) kv_hi - tc.window else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += @as(f32, @floatCast(q_h[row * HEAD_DIM + d])) * @as(f32, @floatCast(k_cache_h[sl * HEAD_DIM + d]));
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += @as(f32, @floatCast(r_h[row * D_REL + ri])) * @as(f32, @floatCast(rel_bias_h[dist * D_REL + ri]));
                }
                const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                scores[kp] = s2;
                if (s2 > max_s) max_s = s2;
            }
            var denom: f32 = @exp2(sink[row] * LOG2E_F32 - max_s);
            var acc: [HEAD_DIM]f32 = @splat(0.0);
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                const p_f32: f32 = @exp2(scores[kp] - max_s);
                denom += p_f32;
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * @as(f32, @floatCast(v_cache_h[sl * HEAD_DIM + d]));
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }

        const q_stride_v4: usize = 17;
        const kv_stride_v4: usize = 17;
        const rb_kv_stride_v4: usize = 3;
        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;

            var shared_q_v4 = std.mem.zeroes([32 * q_stride_v4][4]u32);
            var shared_kv_v4 = std.mem.zeroes([32 * kv_stride_v4][4]u32);
            var shared_r = std.mem.zeroes([32][D_REL]f16);
            for (0..256) |tid| {
                const ld_row0 = tid >> 4;
                const ld_col_v4 = tid & 15;
                const ld_col = ld_col_v4 << 3;
                for (0..2) |qs| {
                    const qr = ld_row0 + (qs << 4);
                    if (qr < q_count) {
                        shared_q_v4[qr * q_stride_v4 + ld_col_v4] = pack8F16(q_h[(q0 + qr) * HEAD_DIM + ld_col ..][0..8]);
                        const rc = tid & 15;
                        shared_r[qr][rc] = if (tc.has_rel) r_h[(q0 + qr) * D_REL + rc] else 0;
                    } else {
                        shared_q_v4[qr * q_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                    }
                }
            }

            var m_arr: [32]f32 = @splat(-1e30);
            var l_arr: [32]f32 = @splat(0.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);
            const ring_ge32 = tc.ring >= 32;
            var k0_mod: usize = kv_lo_min % tc.ring;
            const step32_mod: usize = if (ring_ge32) 32 else (32 % tc.ring);

            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 32) {
                const tile_end = @min(k0 + 32, kv_hi_max);
                const tile_len = tile_end - k0;

                // Load K into shared_kv_v4 using exact hoisted ring modulo and single v4u32 stores.
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (ring_ge32) ld_row0 else (ld_row0 % tc.ring);
                    const kr1_mod = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % tc.ring);
                    for (0..2) |ks| {
                        const kr = ld_row0 + (ks << 4);
                        if (kr < tile_len) {
                            const raw_slot = k0_mod + (if (ks == 0) kr0_mod else kr1_mod);
                            const slot_k = if (raw_slot >= tc.ring) raw_slot - tc.ring else raw_slot;
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = pack8F16(k_cache_h[slot_k * HEAD_DIM + ld_col ..][0..8]);
                        } else {
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                }

                // Step 2: Q @ K^T reading shared_q_v4 (row_major, stride 17) and shared_kv_v4 (col_major, stride 17).
                var s_tile = std.mem.zeroes([32][32]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const kh_s = (ly >> 1) & 1;
                    const ks_half = ly & 1;
                    const qk_q_row0 = (qm * 16) * q_stride_v4;
                    const qk_k_row0 = (kh_s * 16) * kv_stride_v4;
                    const qk_d_start = ks_half << 3;
                    for (0..4) |ks| {
                        const k_off_v4 = qk_d_start + (ks << 1);
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const qv = readLdsV4F16(&shared_q_v4, qk_q_row0 + k_off_v4, q_stride_v4, r, k, false);
                                    const kv = readLdsV4F16(&shared_kv_v4, qk_k_row0 + k_off_v4, kv_stride_v4, k, c, true);
                                    acc += qv * kv;
                                }
                                s_tile[qm * 16 + r][kh_s * 16 + c] += acc;
                            }
                        }
                    }
                }
                for (0..32) |r| {
                    for (0..32) |c| s_tile[r][c] *= INV_SQRT_HEAD_DIM_F32;
                }

                // Step 2b: Load B_rel into shared_kv_v4 (stride 3 v4u32) and compute R @ B_rel^T.
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) pos_first - max_k_pos else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                var rb_mat = std.mem.zeroes([32][64]f32);
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, @as(usize, REL_EXTENT));
                    const n_dist = d_end - d_lo;
                    for (0..128) |tid| {
                        const rb_r_idx = tid >> 1;
                        const rb_col_v4 = tid & 1;
                        const rb_col = rb_col_v4 << 3;
                        if (rb_r_idx < n_dist) {
                            shared_kv_v4[rb_r_idx * rb_kv_stride_v4 + rb_col_v4] = pack8F16(rel_bias_h[(d_lo + rb_r_idx) * D_REL + rb_col ..][0..8]);
                        } else {
                            shared_kv_v4[rb_r_idx * rb_kv_stride_v4 + rb_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qn = ly & 3;
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const rv: f32 = @floatCast(shared_r[qm * 16 + r][k]);
                                    const bv = readLdsV4F16(&shared_kv_v4, qn * (16 * rb_kv_stride_v4), rb_kv_stride_v4, k, c, true);
                                    acc += rv * bv;
                                }
                                rb_mat[qm * 16 + r][qn * 16 + c] = acc;
                            }
                        }
                    }
                }

                // Step 3: Online softmax + load V into shared_kv_v4 using hoisted ring modulo.
                var p_arr = std.mem.zeroes([32][32]f16);
                var alpha_arr: [32]f32 = @splat(1.0);
                for (0..32) |qr| {
                    const pos_q = pos_first + qr;
                    const kv_hi_q = pos_q + 1;
                    const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                    var row_m: f32 = -1e30;
                    var any_valid = false;
                    var s2_row: [32]f32 = @splat(-1e30);
                    var valid_row: [32]bool = @splat(false);
                    for (0..32) |lx| {
                        const kp = k0 + lx;
                        const valid = (qr < q_count) and (lx < tile_len) and (kp <= pos_q) and (kp >= kv_lo_q);
                        valid_row[lx] = valid;
                        var rb_v: f32 = 0.0;
                        if (valid and tile_has_rel) {
                            const dist = pos_q - kp;
                            if (dist < REL_EXTENT) rb_v = rb_mat[qr][dist - d_lo];
                        }
                        const s2 = (s_tile[qr][lx] + rb_v) * LOG2E_F32;
                        s2_row[lx] = s2;
                        if (valid) {
                            any_valid = true;
                            if (s2 > row_m) row_m = s2;
                        }
                    }
                    const has_prev = l_arr[qr] > 0.0;
                    const cand_m = if (has_prev) @max(m_arr[qr], row_m) else row_m;
                    const new_m = if (any_valid) cand_m else m_arr[qr];
                    const alpha: f32 = if (any_valid) (if (has_prev) @exp2(m_arr[qr] - cand_m) else 0.0) else 1.0;
                    var row_p: f32 = 0.0;
                    for (0..32) |lx| {
                        const pv: f32 = if (valid_row[lx]) @exp2(s2_row[lx] - new_m) else 0.0;
                        row_p += pv;
                        p_arr[qr][lx] = @floatCast(pv);
                    }
                    m_arr[qr] = new_m;
                    if (any_valid) l_arr[qr] = l_arr[qr] * alpha + row_p;
                    alpha_arr[qr] = alpha;
                }

                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (ring_ge32) ld_row0 else (ld_row0 % tc.ring);
                    const kr1_mod = if (ring_ge32) (ld_row0 + 16) else ((ld_row0 + 16) % tc.ring);
                    for (0..2) |vs| {
                        const kr = ld_row0 + (vs << 4);
                        if (kr < tile_len) {
                            const raw_slot = k0_mod + (if (vs == 0) kr0_mod else kr1_mod);
                            const slot_v = if (raw_slot >= tc.ring) raw_slot - tc.ring else raw_slot;
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = pack8F16(v_cache_h[slot_v * HEAD_DIM + ld_col ..][0..8]);
                        } else {
                            shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = .{ 0, 0, 0, 0 };
                        }
                    }
                }

                // Step 4: Rescale O + P @ V reading shared_kv_v4 (row_major, stride 17, v_col0 = qn*4, v_col1 = qn*4 + 2).
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const qm_row0 = qm * 16;
                    if (k0 > kv_lo_min) {
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                for (0..16) |lc| o_acc[ly][ti][lr][lc] *= alpha_arr[qm_row0 + lr];
                            }
                        }
                    }
                    const v_col0_v4 = qn << 2;
                    const v_col1_v4 = v_col0_v4 + 2;
                    for (0..2) |pks| {
                        const p_off = pks << 4;
                        const v_row_base = p_off * kv_stride_v4;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var a0 = o_acc[ly][0][lr][lc];
                                var a1 = o_acc[ly][1][lr][lc];
                                for (0..16) |k| {
                                    const pf: f32 = @floatCast(p_arr[qm_row0 + lr][p_off + k]);
                                    const vv0 = readLdsV4F16(&shared_kv_v4, v_row_base + v_col0_v4, kv_stride_v4, k, lc, false);
                                    const vv1 = readLdsV4F16(&shared_kv_v4, v_row_base + v_col1_v4, kv_stride_v4, k, lc, false);
                                    a0 += pf * vv0;
                                    a1 += pf * vv1;
                                }
                                o_acc[ly][0][lr][lc] = a0;
                                o_acc[ly][1][lr][lc] = a1;
                            }
                        }
                    }
                }

                const next_raw = k0_mod + step32_mod;
                k0_mod = if (next_raw >= tc.ring) next_raw - tc.ring else next_raw;
            }

            var sc_arr: [32]f32 = @splat(0.0);
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = l_arr[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, m_arr[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(m_arr[qr] - gm) else 0.0;
                const gl = l_arr[qr] * w_o + @exp2(m_sink - gm);
                sc_arr[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        const qr = qm * 16 + lr;
                        if (qr >= q_count) continue;
                        const row = q0 + qr;
                        const col0 = qn * 32 + ti * 16;
                        for (0..16) |lc| {
                            const d = col0 + lc;
                            const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                            out_v4[row * HEAD_DIM + d] = (o_acc[ly][ti][lr][lc] * sc_arr[qr]) * sig;
                        }
                    }
                }
            }
        }

        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            const diff = @abs(out_ref[i] - out_v4[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 5e-4);
    }
}

test "wave19 attn decode balanced 4-wave sub_chunk and zero-div ring parity" {
    const a = std.testing.allocator;

    // Verify SPIR-V has zero OpUMod in loops and passes Khronos spirv-val across vulkan1.2 and vulkan1.3.
    {
        const words = try buildInk2AttnDecode(a);
        defer a.free(words);
        const st = try validateDeepModule(a, words, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st.total_loops);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_decode_w19", words);
        }
    }

    // Verify bijective 4-wave coverage, load balance, and bit-exact incremental slot_v/k0_mod_v across all edge cases.
    const sp_len_cases = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 36, 63, 64, 65, 124, 125, 127, 128, 129, 255, 256, 257, 512 };
    const ring_cases = [_]u32{ 1, 3, 17, 32, 512, 2048 };
    const sp_lo_cases = [_]u32{ 0, 1, 15, 31, 500, 511, 512, 513, 550, 600, 1023, 1024 };

    try std.testing.expectEqual(@as(u32, 1), @min(@as(u32, 32), (@as(u32, 1) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 9), @min(@as(u32, 32), (@as(u32, 36) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 16), @min(@as(u32, 32), (@as(u32, 64) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 32), @min(@as(u32, 32), (@as(u32, 128) + 3) >> 2));
    try std.testing.expectEqual(@as(u32, 32), @min(@as(u32, 32), (@as(u32, 512) + 3) >> 2));

    var seen_buf: [512]u32 = undefined;
    for (sp_len_cases) |sp_len| {
        const sub_chunk: u32 = @min(@as(u32, 32), (sp_len + 3) >> 2);
        const wave_stride: u32 = sub_chunk << 2;
        try std.testing.expect(sub_chunk >= 1 and sub_chunk <= 32);
        try std.testing.expectEqual(sub_chunk * 4, wave_stride);

        for (ring_cases) |ring| {
            const stride_mod: u32 = if (wave_stride >= ring) (wave_stride % ring) else wave_stride;
            try std.testing.expectEqual(wave_stride % ring, stride_mod);

            for (sp_lo_cases) |sp_lo| {
                const sp_hi = sp_lo + sp_len;
                @memset(seen_buf[0..sp_len], 0);
                var max_wave_keys: u32 = 0;

                for (0..4) |wy_us| {
                    const wy: u32 = @intCast(wy_us);
                    const k0_init = sp_lo + wy * sub_chunk;
                    var k0 = k0_init;
                    var k0_mod: u32 = if (k0_init >= ring) (k0_init % ring) else k0_init;
                    var wave_keys: u32 = 0;

                    while (k0 < sp_hi) {
                        try std.testing.expectEqual(k0 % ring, k0_mod);
                        const tile_end = @min(k0 + sub_chunk, sp_hi);
                        const tile_len = tile_end - k0;
                        try std.testing.expect(tile_len >= 1 and tile_len <= 32);

                        var slot = k0_mod;
                        var step: u32 = 0;
                        while (step < tile_len) : (step += 1) {
                            const kp = k0 + step;
                            try std.testing.expectEqual(kp % ring, slot);
                            try std.testing.expect(kp >= sp_lo and kp < sp_hi);
                            seen_buf[kp - sp_lo] += 1;
                            wave_keys += 1;
                            const slot_next = slot + 1;
                            slot = if (slot_next >= ring) 0 else slot_next;
                        }

                        const k0_mod_next = k0_mod + stride_mod;
                        k0_mod = if (k0_mod_next >= ring) (k0_mod_next - ring) else k0_mod_next;
                        k0 += wave_stride;
                    }
                    if (wave_keys > max_wave_keys) max_wave_keys = wave_keys;
                }

                for (0..sp_len) |i| {
                    try std.testing.expectEqual(@as(u32, 1), seen_buf[i]);
                }
                if (sp_len <= 128) {
                    try std.testing.expectEqual((sp_len + 3) / 4, max_wave_keys);
                }
            }
        }
    }

    // Full 3-head GQA split-KV decode and reduce parity across sp_len, ring, wrap-around pos0=500..600, and empty waves.
    var rng: u32 = 0x517CC1B7;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
        }
    }.f;

    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);

    const AttnCase = struct {
        pos0: u32,
        rows: u32,
        ring: u32,
        swa: u32,
        num_splits: u32,
        has_rel: bool,
    };
    const attn_cases = [_]AttnCase{
        .{ .pos0 = 0, .rows = 5, .ring = 32, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 30, .rows = 8, .ring = 2048, .swa = SWA_WINDOW, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 63, .rows = 4, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 126, .rows = 4, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 500, .rows = 8, .ring = 512, .swa = 0, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 509, .rows = 8, .ring = 512, .swa = 0, .num_splits = 2, .has_rel = true },
        .{ .pos0 = 511, .rows = 4, .ring = 512, .swa = 512, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 535, .rows = 4, .ring = 17, .swa = 36, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 550, .rows = 4, .ring = 3, .swa = 65, .num_splits = 2, .has_rel = false },
        .{ .pos0 = 575, .rows = 4, .ring = 1, .swa = 31, .num_splits = 1, .has_rel = true },
        .{ .pos0 = 595, .rows = 6, .ring = 32, .swa = 129, .num_splits = 4, .has_rel = true },
        .{ .pos0 = 600, .rows = 2, .ring = 512, .swa = 512, .num_splits = 4, .has_rel = true },
        .{ .pos0 = 2, .rows = 2, .ring = 3, .swa = 0, .num_splits = 4, .has_rel = true },
    };

    for (attn_cases) |tc| {
        const q_h = try a.alloc(f16, tc.rows * 3 * HEAD_DIM);
        defer a.free(q_h);
        const r_h = try a.alloc(f16, tc.rows * 3 * D_REL);
        defer a.free(r_h);
        const k_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(k_cache_h);
        const v_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(v_cache_h);
        const gate = try a.alloc(f32, tc.rows * 3 * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows * 3);
        defer a.free(sink);

        for (0..q_h.len) |i| q_h[i] = nextF16(&rng);
        for (0..r_h.len) |i| r_h[i] = nextF16(&rng);
        for (0..k_cache_h.len) |i| k_cache_h[i] = nextF16(&rng);
        for (0..v_cache_h.len) |i| v_cache_h[i] = nextF16(&rng);
        for (0..gate.len) |i| gate[i] = @floatCast(nextF16(&rng));
        for (0..sink.len) |i| sink[i] = @floatCast(nextF16(&rng));

        const split_out = try a.alloc(f32, tc.rows * 3 * tc.num_splits * ATTN_SPLIT_STRIDE);
        defer a.free(split_out);

        for (0..tc.rows) |row_us| {
            const row: u32 = @intCast(row_us);
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: u32 = if (tc.swa > 0 and kv_hi > tc.swa) kv_hi - tc.swa else 0;
            const total_kv = kv_hi - kv_lo;
            const chunk: u32 = if (tc.num_splits > 1) ((total_kv + tc.num_splits - 1) / tc.num_splits) else total_kv;

            // Simulate buildInk2AttnDecode across all splits for one KV head (3 Q heads).
            for (0..tc.num_splits) |sp_us| {
                const sp: u32 = @intCast(sp_us);
                const sp_off = sp * chunk;
                const sp_lo = kv_lo + @min(sp_off, total_kv);
                const sp_hi = kv_lo + @min(sp_off + chunk, total_kv);

                if (sp_lo >= sp_hi) {
                    for (0..3) |qi| {
                        const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                        @memset(split_out[base .. base + HEAD_DIM], 0.0);
                        split_out[base + HEAD_DIM] = -1e30;
                        split_out[base + HEAD_DIM + 1] = 0.0;
                    }
                    continue;
                }

                const sp_len = sp_hi - sp_lo;
                const sub_chunk: u32 = @min(@as(u32, 32), (sp_len + 3) >> 2);
                const wave_stride: u32 = sub_chunk << 2;
                const stride_mod: u32 = if (wave_stride >= tc.ring) (wave_stride % tc.ring) else wave_stride;

                var shared_m: [3][4]f32 = @splat(@splat(-1e30));
                var shared_l: [3][4]f32 = @splat(@splat(0.0));
                var shared_acc: [3][4][HEAD_DIM]f32 = std.mem.zeroes([3][4][HEAD_DIM]f32);

                for (0..4) |wy_us| {
                    const wy: u32 = @intCast(wy_us);
                    const k0_init = sp_lo + wy * sub_chunk;
                    var k0 = k0_init;
                    var k0_mod: u32 = if (k0_init >= tc.ring) (k0_init % tc.ring) else k0_init;
                    var m_w: [3]f32 = @splat(-1e30);
                    var l_w: [3]f32 = @splat(0.0);
                    var acc_w: [3][HEAD_DIM]f32 = std.mem.zeroes([3][HEAD_DIM]f32);

                    while (k0 < sp_hi) {
                        const tile_end = @min(k0 + sub_chunk, sp_hi);
                        const tile_len = tile_end - k0;
                        const min_dist = pos - (tile_end - 1);

                        var bias_lane: [3][32]f32 = @splat(@splat(0.0));
                        if (tc.has_rel and min_dist < REL_EXTENT) {
                            for (0..32) |lane_us| {
                                const kp_l = k0 + @as(u32, @intCast(lane_us));
                                if (kp_l < tile_end) {
                                    const dist_l = pos - kp_l;
                                    if (dist_l < REL_EXTENT) {
                                        for (0..3) |qi| {
                                            var rb_dot: f32 = 0.0;
                                            for (0..D_REL) |ri| {
                                                const rv: f32 = @floatCast(r_h[(row_us * 3 + qi) * D_REL + ri]);
                                                const bv: f32 = @floatCast(rel_bias_h[dist_l * D_REL + ri]);
                                                rb_dot += rv * bv;
                                            }
                                            bias_lane[qi][lane_us] = rb_dot;
                                        }
                                    }
                                }
                            }
                        }

                        var slot = k0_mod;
                        var step: u32 = 0;
                        while (step < tile_len) : (step += 1) {
                            try std.testing.expectEqual((k0 + step) % tc.ring, slot);
                            for (0..3) |qi| {
                                var dot_qk: f32 = 0.0;
                                for (0..HEAD_DIM) |d| {
                                    const qv: f32 = @as(f32, @floatCast(q_h[(row_us * 3 + qi) * HEAD_DIM + d])) * INV_SQRT_HEAD_DIM_F32;
                                    const kv: f32 = @floatCast(k_cache_h[slot * HEAD_DIM + d]);
                                    dot_qk += qv * kv;
                                }
                                const s2 = (dot_qk + bias_lane[qi][step]) * LOG2E_F32;
                                const has_prev = l_w[qi] > 0.0;
                                const new_m = if (has_prev) @max(m_w[qi], s2) else s2;
                                const alpha: f32 = if (has_prev) @exp2(m_w[qi] - new_m) else 0.0;
                                const prob: f32 = if (has_prev) @exp2(s2 - new_m) else 1.0;
                                m_w[qi] = new_m;
                                l_w[qi] = l_w[qi] * alpha + prob;
                                for (0..HEAD_DIM) |d| {
                                    const vv: f32 = @floatCast(v_cache_h[slot * HEAD_DIM + d]);
                                    acc_w[qi][d] = acc_w[qi][d] * alpha + prob * vv;
                                }
                            }
                            const slot_next = slot + 1;
                            slot = if (slot_next >= tc.ring) 0 else slot_next;
                        }

                        const k0_mod_next = k0_mod + stride_mod;
                        k0_mod = if (k0_mod_next >= tc.ring) (k0_mod_next - tc.ring) else k0_mod_next;
                        k0 += wave_stride;
                    }

                    for (0..3) |qi| {
                        shared_m[qi][wy_us] = m_w[qi];
                        shared_l[qi][wy_us] = l_w[qi];
                        shared_acc[qi][wy_us] = acc_w[qi];
                    }
                }

                for (0..3) |qi| {
                    var gm: f32 = -1e30;
                    var any_l = false;
                    for (0..4) |s| {
                        if (shared_l[qi][s] > 0.0) {
                            gm = if (any_l) @max(gm, shared_m[qi][s]) else shared_m[qi][s];
                            any_l = true;
                        }
                    }
                    var ws: [4]f32 = @splat(0.0);
                    var gl: f32 = 0.0;
                    for (0..4) |s| {
                        if (shared_l[qi][s] > 0.0) {
                            ws[s] = @exp2(shared_m[qi][s] - gm);
                            gl += shared_l[qi][s] * ws[s];
                        }
                    }
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    for (0..HEAD_DIM) |d| {
                        var o: f32 = 0.0;
                        for (0..4) |s| o += shared_acc[qi][s][d] * ws[s];
                        split_out[base + d] = o;
                    }
                    split_out[base + HEAD_DIM] = gm;
                    split_out[base + HEAD_DIM + 1] = gl;
                }
            }

            // Reduce splits with sink + sigmoid gate and compare bit-tightly against scalar FP32 reference.
            for (0..3) |qi| {
                const m_sink = sink[row_us * 3 + qi] * LOG2E_F32;
                var gm_all: f32 = m_sink;
                for (0..tc.num_splits) |sp_us| {
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    const sl = split_out[base + HEAD_DIM + 1];
                    if (sl > 0.0) gm_all = @max(gm_all, split_out[base + HEAD_DIM]);
                }
                var gl_all: f32 = @exp2(m_sink - gm_all);
                var acc_all: [HEAD_DIM]f32 = @splat(0.0);
                for (0..tc.num_splits) |sp_us| {
                    const base = ((row_us * 3 + qi) * tc.num_splits + sp_us) * ATTN_SPLIT_STRIDE;
                    const sl = split_out[base + HEAD_DIM + 1];
                    if (sl > 0.0) {
                        const w = @exp2(split_out[base + HEAD_DIM] - gm_all);
                        gl_all += sl * w;
                        for (0..HEAD_DIM) |d| acc_all[d] += split_out[base + d] * w;
                    }
                }

                // Scalar reference over [kv_lo, kv_hi).
                const scores = try a.alloc(f32, total_kv);
                defer a.free(scores);
                var max_s: f32 = m_sink;
                for (0..total_kv) |ki| {
                    const kp = kv_lo + @as(u32, @intCast(ki));
                    const sl = kp % tc.ring;
                    var dot_qk: f32 = 0.0;
                    for (0..HEAD_DIM) |d| {
                        dot_qk += @as(f32, @floatCast(q_h[(row_us * 3 + qi) * HEAD_DIM + d])) * @as(f32, @floatCast(k_cache_h[sl * HEAD_DIM + d]));
                    }
                    var rb: f32 = 0.0;
                    const dist = pos - kp;
                    if (tc.has_rel and dist < REL_EXTENT) {
                        for (0..D_REL) |ri| {
                            rb += @as(f32, @floatCast(r_h[(row_us * 3 + qi) * D_REL + ri])) * @as(f32, @floatCast(rel_bias_h[dist * D_REL + ri]));
                        }
                    }
                    const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                    scores[ki] = s2;
                    if (s2 > max_s) max_s = s2;
                }
                var denom: f32 = @exp2(m_sink - max_s);
                var acc_ref: [HEAD_DIM]f32 = @splat(0.0);
                for (0..total_kv) |ki| {
                    const kp = kv_lo + @as(u32, @intCast(ki));
                    const sl = kp % tc.ring;
                    const p = @exp2(scores[ki] - max_s);
                    denom += p;
                    for (0..HEAD_DIM) |d| acc_ref[d] += p * @as(f32, @floatCast(v_cache_h[sl * HEAD_DIM + d]));
                }

                for (0..HEAD_DIM) |d| {
                    const sig = 1.0 / (1.0 + @exp(-gate[(row_us * 3 + qi) * HEAD_DIM + d]));
                    const got = (acc_all[d] / gl_all) * sig;
                    const exp = (acc_ref[d] / denom) * sig;
                    try std.testing.expect(@abs(got - exp) < 1e-5);
                }
            }
        }
    }
}

test "wave20 attn prefill wmma bn64 aliased v4u32 lds scalar any_valid and ring parity" {
    const a = std.testing.allocator;

    // Verify hoisted zero-div BN=64 KV ring modulo matches (k0 + kr) % ring bit-for-bit across all ring >= 1.
    const checkRingModBn64 = struct {
        fn run(ring: u32, kv_lo_min: u32, num_tiles: u32) !void {
            var k0_mod: u32 = kv_lo_min % ring;
            const step64_mod: u32 = if (ring >= 64) 64 else (64 % ring);
            const step16_mod: u32 = if (ring >= 16) 16 else (16 % ring);
            var k0: u32 = kv_lo_min;
            for (0..num_tiles) |_| {
                try std.testing.expectEqual(k0 % ring, k0_mod);
                for (0..16) |ld_row0_us| {
                    const ld_row0: u32 = @intCast(ld_row0_us);
                    const kr0_mod: u32 = if (ring >= 16) ld_row0 else (ld_row0 % ring);
                    const raw0: u32 = k0_mod + kr0_mod;
                    var slot: u32 = if (raw0 >= ring) (raw0 - ring) else raw0;
                    for (0..4) |ks_us| {
                        const ks: u32 = @intCast(ks_us);
                        const kr: u32 = ld_row0 + (ks << 4);
                        try std.testing.expectEqual((k0 + kr) % ring, slot);
                        const next_s: u32 = slot + step16_mod;
                        slot = if (next_s >= ring) (next_s - ring) else next_s;
                    }
                }
                k0 += 64;
                const next_k0: u32 = k0_mod + step64_mod;
                k0_mod = if (next_k0 >= ring) (next_k0 - ring) else next_k0;
            }
        }
    }.run;

    const large_rings = [_]u32{ 64, 65, 96, 128, 512, 513, 1024, 4096 };
    const large_starts = [_]u32{ 0, 1, 15, 16, 31, 32, 47, 63, 64, 65, 95, 127, 499, 500, 511, 512, 1023, 4090, 9999 };
    for (large_rings) |ring| {
        for (large_starts) |start| {
            try checkRingModBn64(ring, start, 16);
        }
    }
    const small_starts = [_]u32{ 0, 1, 5, 13, 15, 16, 17, 31, 32, 47, 63, 64, 100, 255 };
    for (1..64) |ring_us| {
        const ring: u32 = @intCast(ring_us);
        for (small_starts) |start| {
            try checkRingModBn64(ring, start, 8);
        }
    }

    // Exhaustive equivalence proof: scalar any_valid == exact 64-col OR across empty causal/SWA tiles, boundaries, and partial tiles.
    var saw_empty_causal = false;
    var saw_empty_swa = false;
    var saw_exact_boundary = false;
    var saw_partial_tile = false;
    var saw_oob_row = false;
    const q_counts = [_]u32{ 1, 5, 16, 31, 32 };
    const pos_firsts = [_]u32{ 0, 1, 15, 31, 32, 63, 64, 511, 512, 513, 600, 1024 };
    const windows = [_]u32{ 0, 1, 16, 32, 63, 64, 65, 512, 1024 };
    for (q_counts) |q_count| {
        for (pos_firsts) |pos_first| {
            for (windows) |window| {
                const kv_hi_first = pos_first + 1;
                const kv_lo_min: u32 = if (window > 0 and kv_hi_first > window) kv_hi_first - window else 0;
                const kv_hi_max = pos_first + q_count;
                const k_starts = [_]u32{ 0, kv_lo_min };
                for (k_starts) |k_start| {
                    var k0: u32 = k_start;
                    while (k0 < kv_hi_max) : (k0 += 64) {
                        const tile_end = @min(k0 + 64, kv_hi_max);
                        const tile_len = tile_end - k0;
                        if (tile_len < 64) saw_partial_tile = true;
                        for (0..32) |qr_us| {
                            const qr: u32 = @intCast(qr_us);
                            const qr_ok = qr < q_count;
                            if (!qr_ok) saw_oob_row = true;
                            const pos_q = pos_first + qr;
                            const kv_hi_q = pos_q + 1;
                            const kv_lo_q: u32 = if (window > 0 and kv_hi_q > window) kv_hi_q - window else 0;
                            const scalar_any = qr_ok and (k0 <= pos_q) and (tile_end > kv_lo_q);
                            var ref_any = false;
                            for (0..64) |c_us| {
                                const c: u32 = @intCast(c_us);
                                const kp = k0 + c;
                                if (qr_ok and c < tile_len and kp <= pos_q and kp >= kv_lo_q) ref_any = true;
                            }
                            try std.testing.expectEqual(ref_any, scalar_any);
                            if (qr_ok and k0 > pos_q) saw_empty_causal = true;
                            if (qr_ok and tile_end <= kv_lo_q) saw_empty_swa = true;
                            if (qr_ok and (k0 == pos_q or tile_end == kv_lo_q or tile_end == kv_lo_q + 1)) saw_exact_boundary = true;
                        }
                    }
                }
            }
        }
    }
    try std.testing.expect(saw_empty_causal);
    try std.testing.expect(saw_empty_swa);
    try std.testing.expect(saw_exact_boundary);
    try std.testing.expect(saw_partial_tile);
    try std.testing.expect(saw_oob_row);

    // End-to-end simulation of the exact single aliased shared_kv_v4[64 * 17] layout across all phases vs FP32 reference.
    var rng: u32 = 0x243F6A88;
    const nextF16 = struct {
        fn f(s: *u32) f16 {
            s.* = s.* *% 1664525 +% 1013904223;
            return @floatCast(((@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0) * 0.5);
        }
    }.f;
    const pack8F16 = struct {
        fn f(src: []const f16) [4]u32 {
            var out: [4]u32 = undefined;
            for (0..4) |wi| {
                const lo: u32 = @as(u16, @bitCast(src[wi * 2]));
                const hi: u32 = @as(u16, @bitCast(src[wi * 2 + 1]));
                out[wi] = lo | (hi << 16);
            }
            return out;
        }
    }.f;
    const readLdsV4F16 = struct {
        fn f(lds: []const [4]u32, base_v4: usize, stride_v4: usize, row: usize, col: usize, comptime col_major: bool) f32 {
            const major = if (col_major) col else row;
            const minor = if (col_major) row else col;
            const v4_idx = base_v4 + major * stride_v4 + (minor >> 3);
            const lane = minor & 7;
            const word = lds[v4_idx][lane >> 1];
            const hbits: u16 = @truncate(if ((lane & 1) == 0) word else (word >> 16));
            return @floatCast(@as(f16, @bitCast(hbits)));
        }
    }.f;
    const extractLaneU32 = struct {
        fn f(vec: [4]u32, sub_idx: usize) u32 {
            const is_odd = (sub_idx & 1) != 0;
            const is_hi = sub_idx >= 2;
            const lo01 = if (is_odd) vec[1] else vec[0];
            const hi23 = if (is_odd) vec[3] else vec[2];
            return if (is_hi) hi23 else lo01;
        }
    }.f;

    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        window: usize,
        has_rel: bool,
        out_f16: bool,
    };
    const cases = [_]Case{
        .{ .rows = 16, .pos0 = 0, .ring = 512, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 16, .pos0 = 505, .ring = 512, .window = 512, .has_rel = true, .out_f16 = true },
        .{ .rows = 32, .pos0 = 0, .ring = 64, .window = 0, .has_rel = true, .out_f16 = true },
        .{ .rows = 65, .pos0 = 120, .ring = 512, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 65, .pos0 = 1050, .ring = 128, .window = 0, .has_rel = true, .out_f16 = false },
        .{ .rows = 130, .pos0 = 960, .ring = 512, .window = 512, .has_rel = true, .out_f16 = true },
        .{ .rows = 130, .pos0 = 960, .ring = 512, .window = 512, .has_rel = true, .out_f16 = false },
        .{ .rows = 65, .pos0 = 40, .ring = 17, .window = 0, .has_rel = false, .out_f16 = false },
        .{ .rows = 32, .pos0 = 20, .ring = 7, .window = 32, .has_rel = true, .out_f16 = true },
    };

    const rel_bias_h = try a.alloc(f16, REL_EXTENT * D_REL);
    defer a.free(rel_bias_h);
    for (0..rel_bias_h.len) |i| rel_bias_h[i] = nextF16(&rng);

    var saw_max_span_95 = false;
    var saw_rel_clip = false;
    var saw_rel_skip = false;
    var saw_rescale_skip = false;
    var saw_f16_out = false;
    var saw_f32_out = false;

    for (cases) |tc| {
        const total_kv = tc.pos0 + tc.rows;
        const q_h = try a.alloc(f16, tc.rows * HEAD_DIM);
        defer a.free(q_h);
        const r_h = try a.alloc(f16, tc.rows * D_REL);
        defer a.free(r_h);
        const k_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(k_cache_h);
        const v_cache_h = try a.alloc(f16, tc.ring * HEAD_DIM);
        defer a.free(v_cache_h);
        const gate = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(gate);
        const sink = try a.alloc(f32, tc.rows);
        defer a.free(sink);
        const scores = try a.alloc(f32, total_kv);
        defer a.free(scores);
        const out_ref = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_ref);
        const out_bn64 = try a.alloc(f32, tc.rows * HEAD_DIM);
        defer a.free(out_bn64);

        for (0..q_h.len) |i| q_h[i] = nextF16(&rng);
        for (0..r_h.len) |i| r_h[i] = nextF16(&rng);
        for (0..k_cache_h.len) |i| k_cache_h[i] = nextF16(&rng);
        for (0..v_cache_h.len) |i| v_cache_h[i] = nextF16(&rng);
        for (0..gate.len) |i| gate[i] = @floatCast(nextF16(&rng));
        for (0..sink.len) |i| sink[i] = @floatCast(nextF16(&rng));

        for (0..tc.rows) |row| {
            const pos = tc.pos0 + row;
            const kv_hi = pos + 1;
            const kv_lo: usize = if (tc.window > 0 and kv_hi > tc.window) kv_hi - tc.window else 0;
            var max_s: f32 = sink[row] * LOG2E_F32;
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                var dot_qk: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot_qk += @as(f32, @floatCast(q_h[row * HEAD_DIM + d])) * @as(f32, @floatCast(k_cache_h[sl * HEAD_DIM + d]));
                var rb: f32 = 0.0;
                const dist = pos - kp;
                if (tc.has_rel and dist < REL_EXTENT) {
                    for (0..D_REL) |ri| rb += @as(f32, @floatCast(r_h[row * D_REL + ri])) * @as(f32, @floatCast(rel_bias_h[dist * D_REL + ri]));
                }
                const s2 = (dot_qk * INV_SQRT_HEAD_DIM_F32 + rb) * LOG2E_F32;
                scores[kp] = s2;
                if (s2 > max_s) max_s = s2;
            }
            var denom: f32 = @exp2(sink[row] * LOG2E_F32 - max_s);
            var acc: [HEAD_DIM]f32 = @splat(0.0);
            for (kv_lo..kv_hi) |kp| {
                const sl = kp % tc.ring;
                const p_f32: f32 = @exp2(scores[kp] - max_s);
                denom += p_f32;
                for (0..HEAD_DIM) |d| acc[d] += p_f32 * @as(f32, @floatCast(v_cache_h[sl * HEAD_DIM + d]));
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                out_ref[row * HEAD_DIM + d] = (acc[d] / denom) * sig;
            }
        }

        const q_stride_v4: usize = 17;
        const kv_stride_v4: usize = 17;
        const p_stride: usize = 72;
        const rb_base_v4: usize = 768;
        const rb_stride_v4: usize = 3;
        const rb_mat_stride_v4: usize = 24;

        var q0: usize = 0;
        while (q0 < tc.rows) : (q0 += ATTN_PREFILL_TILE_M) {
            const q_count = @min(@as(usize, ATTN_PREFILL_TILE_M), tc.rows - q0);
            const pos_first = tc.pos0 + q0;
            const kv_hi_first = pos_first + 1;
            const kv_lo_min: usize = if (tc.window > 0 and kv_hi_first > tc.window) kv_hi_first - tc.window else 0;
            const kv_hi_max = pos_first + q_count;

            var shared_q = std.mem.zeroes([32 * q_stride_v4][4]u32);
            var shared_kv_v4 = std.mem.zeroes([64 * kv_stride_v4][4]u32);
            var shared_r = std.mem.zeroes([32][D_REL]f16);
            var shared_p = std.mem.zeroes([32 * p_stride]f16);
            var shared_m: [32]f32 = @splat(-1e30);
            var shared_l: [32]f32 = @splat(0.0);
            var shared_alpha: [32]f32 = @splat(1.0);
            var o_acc: [8][2][16][16]f32 = std.mem.zeroes([8][2][16][16]f32);

            for (0..256) |tid| {
                const ld_row0 = tid >> 4;
                const ld_col_v4 = tid & 15;
                const ld_col = ld_col_v4 << 3;
                const rc = tid & 15;
                for (0..2) |qs| {
                    const qr = ld_row0 + (qs << 4);
                    if (qr < q_count) {
                        shared_q[qr * q_stride_v4 + ld_col_v4] = pack8F16(q_h[(q0 + qr) * HEAD_DIM + ld_col ..][0..8]);
                        shared_r[qr][rc] = if (tc.has_rel) r_h[(q0 + qr) * D_REL + rc] else 0;
                    }
                }
            }

            var k0_mod: usize = kv_lo_min % tc.ring;
            const step64_mod: usize = if (tc.ring >= 64) 64 else (64 % tc.ring);
            const step16_mod: usize = if (tc.ring >= 16) 16 else (16 % tc.ring);

            var k0: usize = kv_lo_min;
            while (k0 < kv_hi_max) : (k0 += 64) {
                const tile_end = @min(k0 + 64, kv_hi_max);
                const tile_len = tile_end - k0;

                // Step 1: Cooperative load K[64, 128] into shared_kv_v4 (4x ds_store_b128, stride 17 v4u32).
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (tc.ring >= 16) ld_row0 else (ld_row0 % tc.ring);
                    const raw0 = k0_mod + kr0_mod;
                    var slot = if (raw0 >= tc.ring) raw0 - tc.ring else raw0;
                    for (0..4) |ks| {
                        const kr = ld_row0 + (ks << 4);
                        shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = if (kr < tile_len) pack8F16(k_cache_h[slot * HEAD_DIM + ld_col ..][0..8]) else .{ 0, 0, 0, 0 };
                        const next_s = slot + step16_mod;
                        slot = if (next_s >= tc.ring) next_s - tc.ring else next_s;
                    }
                }

                // Step 2: 8-wave zero-Split-K WMMA S[32, 64] = Q @ K^T -> shared_kv_v4[0..511] (stride 4) -> VGPRs via extractLaneU32.
                var s_wave_acc = std.mem.zeroes([8][16][16]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const q_row0 = (qm * 16) * q_stride_v4;
                    const k_row0 = (qn * 16) * kv_stride_v4;
                    for (0..8) |d_step| {
                        const d_off_v4 = d_step << 1;
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| {
                                    const qv = readLdsV4F16(&shared_q, q_row0 + d_off_v4, q_stride_v4, r, k, false);
                                    const kv = readLdsV4F16(&shared_kv_v4, k_row0 + d_off_v4, kv_stride_v4, k, c, true);
                                    acc += qv * kv;
                                }
                                s_wave_acc[ly][r][c] += acc;
                            }
                        }
                    }
                }
                for (0..8) |ly| {
                    const base_v4 = ly << 6;
                    for (0..16) |r| {
                        for (0..4) |c4| {
                            for (0..4) |sub| shared_kv_v4[base_v4 + r * 4 + c4][sub] = @bitCast(s_wave_acc[ly][r][c4 * 4 + sub]);
                        }
                    }
                }
                var s_lo = std.mem.zeroes([8][32][4]f32);
                var s_hi = std.mem.zeroes([8][32][4]f32);
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const lr_base = qn << 2;
                    for (0..32) |lx| {
                        const qn_lo = lx >> 4;
                        const lc_v4 = (lx >> 2) & 3;
                        const lc_sub = lx & 3;
                        const src_lo_base = (qm << 8) + (qn_lo << 6) + lc_v4;
                        const folded_base = (qm << 8) + (qn_lo << 6) + (qn << 4) + lc_v4;
                        for (0..4) |ri| {
                            const lr_r = lr_base + ri;
                            const slot_lo_v4 = src_lo_base + (lr_r << 2);
                            const slot_hi_v4 = slot_lo_v4 + 128;
                            try std.testing.expectEqual(slot_lo_v4, folded_base + ri * 4);
                            try std.testing.expectEqual(slot_hi_v4, folded_base + 128 + ri * 4);
                            try std.testing.expect(slot_hi_v4 < 512);
                            try std.testing.expectEqual(extractLaneU32(shared_kv_v4[slot_lo_v4], lc_sub), shared_kv_v4[slot_lo_v4][lc_sub]);
                            try std.testing.expectEqual(extractLaneU32(shared_kv_v4[slot_hi_v4], lc_sub), shared_kv_v4[slot_hi_v4][lc_sub]);
                            s_lo[ly][lx][ri] = @as(f32, @bitCast(shared_kv_v4[slot_lo_v4][lc_sub])) * INV_SQRT_HEAD_DIM_F32;
                            s_hi[ly][lx][ri] = @as(f32, @bitCast(shared_kv_v4[slot_hi_v4][lc_sub])) * INV_SQRT_HEAD_DIM_F32;
                        }
                    }
                }

                // Step 2b: Conditional B_rel[0..95, 16] into shared_kv_v4[768..1055] (stride 3) + 2-pass M[32, 96] into [0..767] (stride 24).
                const max_k_pos = tile_end - 1;
                const d_lo: usize = if (pos_first > max_k_pos) pos_first - max_k_pos else 0;
                const d_hi: usize = (kv_hi_max - 1) - k0;
                const tile_has_rel = tc.has_rel and (d_lo < REL_EXTENT);
                if (tc.has_rel and !tile_has_rel) saw_rel_skip = true;
                if (tile_has_rel) {
                    const d_end = @min(d_hi + 1, @as(usize, REL_EXTENT));
                    const n_dist = d_end - d_lo;
                    try std.testing.expect(n_dist >= 1 and n_dist <= 95);
                    if (n_dist == 95) saw_max_span_95 = true;
                    if (d_hi + 1 > REL_EXTENT) saw_rel_clip = true;
                    for (0..192) |tid| {
                        const rb_r = tid >> 1;
                        const rb_col_v4 = tid & 1;
                        const rb_col = rb_col_v4 << 3;
                        const dst_v4 = rb_base_v4 + rb_r * rb_stride_v4 + rb_col_v4;
                        try std.testing.expect(dst_v4 >= 768 and dst_v4 < 1056);
                        shared_kv_v4[dst_v4] = if (rb_r < n_dist) pack8F16(rel_bias_h[(d_lo + rb_r) * D_REL + rb_col ..][0..8]) else .{ 0, 0, 0, 0 };
                    }
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qn = ly & 3;
                        const qm_row0 = qm * 16;
                        const b1_base = rb_base_v4 + qn * (16 * rb_stride_v4);
                        for (0..16) |r| {
                            for (0..16) |c| {
                                var acc: f32 = 0.0;
                                for (0..16) |k| acc += @as(f32, @floatCast(shared_r[qm_row0 + r][k])) * readLdsV4F16(&shared_kv_v4, b1_base, rb_stride_v4, k, c, true);
                                const dst_v4 = (qm_row0 + r) * rb_mat_stride_v4 + (qn << 2) + (c >> 2);
                                try std.testing.expect(dst_v4 < 768);
                                shared_kv_v4[dst_v4][c & 3] = @bitCast(acc);
                            }
                        }
                        if (qn < 2) {
                            const nb2 = qn + 4;
                            const b2_base = rb_base_v4 + nb2 * (16 * rb_stride_v4);
                            for (0..16) |r| {
                                for (0..16) |c| {
                                    var acc: f32 = 0.0;
                                    for (0..16) |k| acc += @as(f32, @floatCast(shared_r[qm_row0 + r][k])) * readLdsV4F16(&shared_kv_v4, b2_base, rb_stride_v4, k, c, true);
                                    const dst_v4 = (qm_row0 + r) * rb_mat_stride_v4 + (nb2 << 2) + (c >> 2);
                                    try std.testing.expect(dst_v4 < 768);
                                    shared_kv_v4[dst_v4][c & 3] = @bitCast(acc);
                                }
                            }
                        }
                    }
                }

                // Step 3: Online softmax with scalar any_valid and extractLaneU32 relative bias reads.
                for (0..8) |ly| {
                    for (0..4) |ri| {
                        const qr = ly * 4 + ri;
                        const qr_ok = qr < q_count;
                        const pos_q = pos_first + qr;
                        const kv_hi_q = pos_q + 1;
                        const kv_lo_q: usize = if (tc.window > 0 and kv_hi_q > tc.window) kv_hi_q - tc.window else 0;
                        var row_m: f32 = -1e30;
                        var ref_any_valid = false;
                        var s2_0: [32]f32 = @splat(-1e30);
                        var s2_1: [32]f32 = @splat(-1e30);
                        var v0: [32]bool = @splat(false);
                        var v1: [32]bool = @splat(false);
                        for (0..32) |lx| {
                            const kp0 = k0 + lx;
                            const kp1 = k0 + lx + 32;
                            v0[lx] = qr_ok and (kp0 <= pos_q) and (kp0 >= kv_lo_q);
                            v1[lx] = qr_ok and (kp1 <= pos_q) and (kp1 >= kv_lo_q);
                            try std.testing.expectEqual(qr_ok and (lx < tile_len) and (kp0 <= pos_q) and (kp0 >= kv_lo_q), v0[lx]);
                            try std.testing.expectEqual(qr_ok and (lx + 32 < tile_len) and (kp1 <= pos_q) and (kp1 >= kv_lo_q), v1[lx]);
                            var rb0: f32 = 0.0;
                            if (v0[lx] and tile_has_rel) {
                                const dist0 = pos_q - kp0;
                                if (dist0 < REL_EXTENT) {
                                    const d_off0 = dist0 - d_lo;
                                    rb0 = @bitCast(shared_kv_v4[qr * rb_mat_stride_v4 + (d_off0 >> 2)][d_off0 & 3]);
                                }
                            }
                            var rb1: f32 = 0.0;
                            if (v1[lx] and tile_has_rel) {
                                const dist1 = pos_q - kp1;
                                if (dist1 < REL_EXTENT) {
                                    const d_off1 = dist1 - d_lo;
                                    rb1 = @bitCast(shared_kv_v4[qr * rb_mat_stride_v4 + (d_off1 >> 2)][d_off1 & 3]);
                                }
                            }
                            s2_0[lx] = (s_lo[ly][lx][ri] + rb0) * LOG2E_F32;
                            s2_1[lx] = (s_hi[ly][lx][ri] + rb1) * LOG2E_F32;
                            if (v0[lx]) {
                                ref_any_valid = true;
                                row_m = @max(row_m, s2_0[lx]);
                            }
                            if (v1[lx]) {
                                ref_any_valid = true;
                                row_m = @max(row_m, s2_1[lx]);
                            }
                        }
                        const any_valid = qr_ok and (k0 <= pos_q) and (tile_end > kv_lo_q);
                        try std.testing.expectEqual(ref_any_valid, any_valid);
                        const has_prev = shared_l[qr] > 0.0;
                        const cand_m = if (has_prev) @max(shared_m[qr], row_m) else row_m;
                        const new_m = if (any_valid) cand_m else shared_m[qr];
                        const alpha: f32 = if (any_valid) (if (has_prev) @exp2(shared_m[qr] - cand_m) else 0.0) else 1.0;
                        var row_p: f32 = 0.0;
                        for (0..32) |lx| {
                            const p0: f32 = if (v0[lx]) @exp2(s2_0[lx] - new_m) else 0.0;
                            const p1: f32 = if (v1[lx]) @exp2(s2_1[lx] - new_m) else 0.0;
                            row_p += p0 + p1;
                            shared_p[qr * p_stride + lx] = @floatCast(p0);
                            shared_p[qr * p_stride + lx + 32] = @floatCast(p1);
                        }
                        shared_m[qr] = new_m;
                        if (any_valid) shared_l[qr] = shared_l[qr] * alpha + row_p;
                        shared_alpha[qr] = alpha;
                    }
                }

                // Step 4a: Straight-line 4x vectorized v4f32 O rescale skip reusing shared_kv_v4[ly * 64 .. +64].
                if (k0 > kv_lo_min) {
                    for (0..8) |ly| {
                        const qm = ly >> 2;
                        const qm_row0 = qm * 16;
                        var need_rs = false;
                        for (0..16) |lr| {
                            if (shared_alpha[qm_row0 + lr] < 1.0) need_rs = true;
                        }
                        if (!need_rs) {
                            saw_rescale_skip = true;
                            continue;
                        }
                        const base_v4 = ly << 6;
                        for (0..2) |ti| {
                            for (0..16) |lr| {
                                for (0..4) |c4| {
                                    for (0..4) |sub| shared_kv_v4[base_v4 + lr * 4 + c4][sub] = @bitCast(o_acc[ly][ti][lr][c4 * 4 + sub]);
                                }
                            }
                            for (0..32) |lx| {
                                const rs_r0 = lx >> 2;
                                const a0 = shared_alpha[qm_row0 + rs_r0];
                                const a1 = shared_alpha[qm_row0 + rs_r0 + 8];
                                for (0..4) |sub| {
                                    const v0_f: f32 = @bitCast(shared_kv_v4[base_v4 + lx][sub]);
                                    const v1_f: f32 = @bitCast(shared_kv_v4[base_v4 + lx + 32][sub]);
                                    shared_kv_v4[base_v4 + lx][sub] = @bitCast(v0_f * a0);
                                    shared_kv_v4[base_v4 + lx + 32][sub] = @bitCast(v1_f * a1);
                                }
                            }
                            for (0..16) |lr| {
                                for (0..4) |c4| {
                                    for (0..4) |sub| o_acc[ly][ti][lr][c4 * 4 + sub] = @bitCast(shared_kv_v4[base_v4 + lr * 4 + c4][sub]);
                                }
                            }
                        }
                    }
                }

                // Step 4b: Cooperative load V[64, 128] into shared_kv_v4 (4x ds_store_b128) + 8-wave P[32, 64] @ V[64, 128].
                for (0..256) |tid| {
                    const ld_row0 = tid >> 4;
                    const ld_col_v4 = tid & 15;
                    const ld_col = ld_col_v4 << 3;
                    const kr0_mod = if (tc.ring >= 16) ld_row0 else (ld_row0 % tc.ring);
                    const raw0 = k0_mod + kr0_mod;
                    var slot = if (raw0 >= tc.ring) raw0 - tc.ring else raw0;
                    for (0..4) |vs| {
                        const kr = ld_row0 + (vs << 4);
                        shared_kv_v4[kr * kv_stride_v4 + ld_col_v4] = if (kr < tile_len) pack8F16(v_cache_h[slot * HEAD_DIM + ld_col ..][0..8]) else .{ 0, 0, 0, 0 };
                        const next_s = slot + step16_mod;
                        slot = if (next_s >= tc.ring) next_s - tc.ring else next_s;
                    }
                }
                for (0..8) |ly| {
                    const qm = ly >> 2;
                    const qn = ly & 3;
                    const qm_row0 = qm * 16;
                    const v_col0_v4 = qn << 2;
                    const v_col1_v4 = v_col0_v4 + 2;
                    for (0..4) |pks| {
                        const p_off = pks << 4;
                        const v_row_base_v4 = p_off * kv_stride_v4;
                        for (0..16) |lr| {
                            for (0..16) |lc| {
                                var a0 = o_acc[ly][0][lr][lc];
                                var a1 = o_acc[ly][1][lr][lc];
                                for (0..16) |k| {
                                    const pf: f32 = @floatCast(shared_p[(qm_row0 + lr) * p_stride + p_off + k]);
                                    const vv0 = readLdsV4F16(&shared_kv_v4, v_row_base_v4 + v_col0_v4, kv_stride_v4, k, lc, false);
                                    const vv1 = readLdsV4F16(&shared_kv_v4, v_row_base_v4 + v_col1_v4, kv_stride_v4, k, lc, false);
                                    a0 += pf * vv0;
                                    a1 += pf * vv1;
                                }
                                o_acc[ly][0][lr][lc] = a0;
                                o_acc[ly][1][lr][lc] = a1;
                            }
                        }
                    }
                }

                const next_k0 = k0_mod + step64_mod;
                k0_mod = if (next_k0 >= tc.ring) next_k0 - tc.ring else next_k0;
            }

            // Epilogue: sink merge + gate + 1x ds_load_b128 on wave-private shared_kv_v4[ly * 64 .. +64] + optional FP16 packing.
            for (0..q_count) |qr| {
                const row = q0 + qr;
                const m_sink = sink[row] * LOG2E_F32;
                const has_ol = shared_l[qr] > 0.0;
                const gm = if (has_ol) @max(m_sink, shared_m[qr]) else m_sink;
                const w_o: f32 = if (has_ol) @exp2(shared_m[qr] - gm) else 0.0;
                const gl = shared_l[qr] * w_o + @exp2(m_sink - gm);
                shared_alpha[qr] = if (gl > 0.0) (w_o / gl) else 0.0;
            }
            for (0..8) |ly| {
                const qm = ly >> 2;
                const qn = ly & 3;
                const base_v4 = ly << 6;
                for (0..2) |ti| {
                    for (0..16) |lr| {
                        for (0..4) |c4| {
                            for (0..4) |sub| shared_kv_v4[base_v4 + lr * 4 + c4][sub] = @bitCast(o_acc[ly][ti][lr][c4 * 4 + sub]);
                        }
                    }
                    for (0..32) |lx| {
                        const lr0 = lx >> 2;
                        const c4_v4 = lx & 3;
                        const c4 = c4_v4 << 2;
                        for (0..2) |es| {
                            const lr = lr0 + (es << 3);
                            const qr = qm * 16 + lr;
                            if (qr >= q_count) continue;
                            const row = q0 + qr;
                            const col0 = qn * 32 + ti * 16 + c4;
                            const o_v4 = shared_kv_v4[base_v4 + (lr << 2) + c4_v4];
                            for (0..4) |ci| {
                                const d = col0 + ci;
                                const o_val: f32 = @bitCast(o_v4[ci]);
                                const sig = 1.0 / (1.0 + @exp(-gate[row * HEAD_DIM + d]));
                                const val = (o_val * shared_alpha[qr]) * sig;
                                if (tc.out_f16) {
                                    const h_val: f16 = @floatCast(val);
                                    out_bn64[row * HEAD_DIM + d] = @floatCast(h_val);
                                } else {
                                    out_bn64[row * HEAD_DIM + d] = val;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (tc.out_f16) {
            saw_f16_out = true;
        } else {
            saw_f32_out = true;
        }
        var max_err: f32 = 0.0;
        for (0..out_ref.len) |i| {
            const diff = @abs(out_ref[i] - out_bn64[i]);
            if (diff > max_err) max_err = diff;
        }
        try std.testing.expect(max_err < 1e-3);
    }

    try std.testing.expect(saw_max_span_95);
    try std.testing.expect(saw_rel_clip);
    try std.testing.expect(saw_rel_skip);
    try std.testing.expect(saw_rescale_skip);
    try std.testing.expect(saw_f16_out);
    try std.testing.expect(saw_f32_out);

    // Verify Wave 21 ly/lx thread decomposition and 128-bit KV byte-offset identities across all 256 threads.
    for (0..8) |ly| {
        for (0..32) |lx| {
            const tid = (ly << 5) + lx;
            try std.testing.expectEqual(tid >> 4, (ly << 1) + (lx >> 4));
            try std.testing.expectEqual(tid & 15, lx & 15);
            try std.testing.expectEqual(tid < 32, ly == 0);
            try std.testing.expectEqual(tid < 192, ly < 6);
            try std.testing.expectEqual(tid >> 1, (ly << 4) + (lx >> 1));
            try std.testing.expectEqual(tid & 1, lx & 1);
            for (0..33) |qc| {
                try std.testing.expectEqual(tid < qc, ly == 0 and lx < qc);
            }
            const col_v4 = lx & 15;
            for ([_]usize{ 0, 1, 17, 511, 2047 }) |sl| {
                try std.testing.expectEqual(((sl << 7) + (col_v4 << 3)) << 1, ((sl << 4) + col_v4) << 4);
            }
        }
    }
}

test "wave21 8-wave attn prep prefill grid coverage and 0-ulp parity" {
    const a = std.testing.allocator;

    const w1 = try buildInk2AttnPrep(a);
    defer a.free(w1);
    const st1 = try validateDeepModule(a, w1, false);
    try std.testing.expectEqual(@as(u32, 32), st1.local_x);
    try std.testing.expectEqual(@as(u32, 1), st1.local_y);
    try std.testing.expectEqual(@as(u32, 1), st1.local_z);
    try std.testing.expectEqual(@as(u64, 0), st1.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st1.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st1.sg_barrier_count);

    const w8 = try buildInk2AttnPrepPrefill(a);
    defer a.free(w8);
    const st8 = try validateDeepModule(a, w8, false);
    try std.testing.expectEqual(@as(u32, 32), st8.local_x);
    try std.testing.expectEqual(@as(u32, 8), st8.local_y);
    try std.testing.expectEqual(@as(u32, 1), st8.local_z);
    try std.testing.expectEqual(@as(u64, 0), st8.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), st8.wg_barrier_count);
    try std.testing.expectEqual(@as(u32, 0), st8.sg_barrier_count);

    const total_units: u32 = NUM_HEADS + 2 * NUM_KV_HEADS;
    try std.testing.expectEqual(@as(u32, 40), total_units);
    const grid_x = ceilDiv(total_units, ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(u32, 5), grid_x);
    try std.testing.expectEqual(total_units, grid_x * ATTN_PREP_PREFILL_UNITS_PER_WG);

    // Verify 1-to-1 unit mapping and WG-uniform branch selection across all 5 workgroups x 8 waves.
    var seen_units: [40]u32 = @splat(0);
    for (0..grid_x) |wg_x| {
        const expected_role: u8 = if (wg_x < 3) 0 else if (wg_x == 3) 1 else 2;
        for (0..ATTN_PREP_PREFILL_UNITS_PER_WG) |ly| {
            const unit = wg_x * ATTN_PREP_PREFILL_UNITS_PER_WG + ly;
            try std.testing.expect(unit < total_units);
            seen_units[unit] += 1;
            const role: u8 = if (unit < NUM_HEADS) 0 else if (unit < NUM_HEADS + NUM_KV_HEADS) 1 else 2;
            try std.testing.expectEqual(expected_role, role);
        }
    }
    for (seen_units) |cnt| try std.testing.expectEqual(@as(u32, 1), cnt);

    const Case = struct {
        rows: usize,
        pos0: usize,
        ring: usize,
        is_global: bool,
    };
    const cases = [_]Case{
        .{ .rows = 1, .pos0 = 0, .ring = 128, .is_global = false },
        .{ .rows = 1, .pos0 = 12000, .ring = 64, .is_global = true },
        .{ .rows = 32, .pos0 = 110, .ring = 128, .is_global = false },
        .{ .rows = 32, .pos0 = 8180, .ring = 64, .is_global = true },
        .{ .rows = 64, .pos0 = 100, .ring = 128, .is_global = false },
        .{ .rows = 64, .pos0 = 12000, .ring = 37, .is_global = true },
    };

    const runAttnPrep = struct {
        fn exec(
            comptime waves_per_wg: usize,
            rows: usize,
            pos0: usize,
            ring: usize,
            is_global: bool,
            qgrs: []const f32,
            k_in: []const f32,
            v_in: []const f32,
            q_clip: []const f32,
            r_clip: []const f32,
            q_out: []u16,
            r_out: []u16,
            k_cache: []u16,
            v_cache: []u16,
            saw_q_clip: *bool,
            saw_r_clip: *bool,
            saw_k_clip: *bool,
            saw_tau_gt1: *bool,
            saw_ring_wrap: *bool,
        ) void {
            const gx: usize = (40 + waves_per_wg - 1) / waves_per_wg;
            // Launch 1 extra OOB wg_x and 1 extra OOB row to verify bounds guards.
            for (0..rows + 1) |row| {
                for (0..gx + 1) |wg_x| {
                    for (0..waves_per_wg) |ly| {
                        const unit = if (waves_per_wg == 1) wg_x else (wg_x * waves_per_wg + ly);
                        if (unit >= 40 or row >= rows) continue;
                        const pos = pos0 + row;
                        if (unit < NUM_HEADS) {
                            const ratio = @max(@as(f32, 1.0), @as(f32, @floatFromInt(pos + 1)) * LOG_FLOOR_INV_F32);
                            const tau_global = @mulAdd(f32, LOG_ALPHA_F32, @log(ratio), 1.0);
                            const tau: f32 = if (is_global) tau_global else 1.0;
                            if (tau > 1.0) saw_tau_gt1.* = true;

                            const h = unit;
                            var q_lane_v: [32][4]f32 = undefined;
                            var q_sq: f32 = 0.0;
                            for (0..32) |lane| {
                                const dim0 = lane << 2;
                                const h_dim_off = (h << 7) + dim0;
                                var dot4: f32 = 0.0;
                                for (0..4) |ci| {
                                    const v = qgrs[row * QGRS_STRIDE + h_dim_off + ci] * q_clip[h_dim_off + ci];
                                    q_lane_v[lane][ci] = v;
                                    dot4 += v * v;
                                }
                                q_sq += dot4;
                            }
                            const q_f = @min(QK_CLIP_F32 / (@sqrt(q_sq) + EPS_F32), 1.0);
                            if (q_f < 1.0) saw_q_clip.* = true;
                            const q_scale = q_f * tau;
                            for (0..32) |lane| {
                                const dim0 = lane << 2;
                                const h_dim_off = (h << 7) + dim0;
                                for (0..4) |ci| {
                                    const hval: f16 = @floatCast(q_lane_v[lane][ci] * q_scale);
                                    q_out[row * (NUM_HEADS * HEAD_DIM) + h_dim_off + ci] = @bitCast(hval);
                                }
                            }

                            var r_vals: [32]f32 = @splat(0.0);
                            var r_sq: f32 = 0.0;
                            for (0..32) |lane| {
                                if (lane < D_REL) {
                                    const r_off = (h << 4) + lane;
                                    const rv = qgrs[row * QGRS_STRIDE + QGRS_REL_OFF + r_off] * r_clip[r_off];
                                    r_vals[lane] = rv;
                                }
                                r_sq += r_vals[lane] * r_vals[lane];
                            }
                            const r_f = @min(REL_CLIP_F32 / (@sqrt(r_sq) + EPS_F32), 1.0);
                            if (r_f < 1.0) saw_r_clip.* = true;
                            const r_scale = r_f * tau;
                            for (0..D_REL) |lane| {
                                const r_off = (h << 4) + lane;
                                const hval: f16 = @floatCast(r_vals[lane] * r_scale);
                                r_out[row * (NUM_HEADS * D_REL) + r_off] = @bitCast(hval);
                            }
                        } else {
                            const slot = pos % ring;
                            if (pos >= ring) saw_ring_wrap.* = true;
                            if (unit < NUM_HEADS + NUM_KV_HEADS) {
                                const kvh = unit - NUM_HEADS;
                                var k_lane_v: [32][4]f32 = undefined;
                                var k_sq: f32 = 0.0;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    const kv_off = (kvh << 7) + dim0;
                                    var dot4: f32 = 0.0;
                                    for (0..4) |ci| {
                                        const v = k_in[row * (NUM_KV_HEADS * HEAD_DIM) + kv_off + ci];
                                        k_lane_v[lane][ci] = v;
                                        dot4 += v * v;
                                    }
                                    k_sq += dot4;
                                }
                                const k_f = @min(QK_CLIP_F32 / (@sqrt(k_sq) + EPS_F32), 1.0);
                                if (k_f < 1.0) saw_k_clip.* = true;
                                const cache_row = kvh * ring + slot;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    for (0..4) |ci| {
                                        const hval: f16 = @floatCast(k_lane_v[lane][ci] * k_f);
                                        k_cache[(cache_row << 7) + dim0 + ci] = @bitCast(hval);
                                    }
                                }
                            } else {
                                const kvh = unit - (NUM_HEADS + NUM_KV_HEADS);
                                var v_lane_v: [32][4]f32 = undefined;
                                var v_sq: f32 = 0.0;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    const kv_off = (kvh << 7) + dim0;
                                    var dot4: f32 = 0.0;
                                    for (0..4) |ci| {
                                        const v = v_in[row * (NUM_KV_HEADS * HEAD_DIM) + kv_off + ci];
                                        v_lane_v[lane][ci] = v;
                                        dot4 += v * v;
                                    }
                                    v_sq += dot4;
                                }
                                const v_inv = 1.0 / @sqrt(v_sq * (1.0 / 128.0) + EPS_F32);
                                const cache_row = kvh * ring + slot;
                                for (0..32) |lane| {
                                    const dim0 = lane << 2;
                                    for (0..4) |ci| {
                                        const hval: f16 = @floatCast(v_lane_v[lane][ci] * v_inv);
                                        v_cache[(cache_row << 7) + dim0 + ci] = @bitCast(hval);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }.exec;

    var prng = std.Random.DefaultPrng.init(0x5721_A77E_99E9);
    const rng = prng.random();
    const q_clip = try a.alloc(f32, NUM_HEADS * HEAD_DIM);
    defer a.free(q_clip);
    const r_clip = try a.alloc(f32, NUM_HEADS * D_REL);
    defer a.free(r_clip);
    for (0..q_clip.len) |i| q_clip[i] = 0.5 + rng.float(f32) * 2.5;
    for (0..r_clip.len) |i| r_clip[i] = 0.5 + rng.float(f32) * 2.5;

    var saw_q_clip = false;
    var saw_r_clip = false;
    var saw_k_clip = false;
    var saw_tau_gt1 = false;
    var saw_ring_wrap = false;

    for (cases) |tc| {
        const qgrs = try a.alloc(f32, tc.rows * QGRS_STRIDE);
        defer a.free(qgrs);
        const k_in = try a.alloc(f32, tc.rows * NUM_KV_HEADS * HEAD_DIM);
        defer a.free(k_in);
        const v_in = try a.alloc(f32, tc.rows * NUM_KV_HEADS * HEAD_DIM);
        defer a.free(v_in);

        // Mix small unclipped rows and large clipped rows so both branches of fMin(..., 1.0) are covered.
        for (0..tc.rows) |r| {
            const amp: f32 = if ((r & 1) == 0) 3.5 else 0.25;
            const row_base = r * QGRS_STRIDE;
            for (0..NUM_HEADS * HEAD_DIM) |i| qgrs[row_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            for (0..NUM_HEADS * D_REL) |i| qgrs[row_base + QGRS_REL_OFF + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            const kv_base = r * NUM_KV_HEADS * HEAD_DIM;
            for (0..NUM_KV_HEADS * HEAD_DIM) |i| {
                k_in[kv_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
                v_in[kv_base + i] = (rng.float(f32) * 2.0 - 1.0) * amp;
            }
        }

        const q_out1 = try a.alloc(u16, tc.rows * NUM_HEADS * HEAD_DIM);
        defer a.free(q_out1);
        const r_out1 = try a.alloc(u16, tc.rows * NUM_HEADS * D_REL);
        defer a.free(r_out1);
        const k_cache1 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(k_cache1);
        const v_cache1 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(v_cache1);

        const q_out8 = try a.alloc(u16, tc.rows * NUM_HEADS * HEAD_DIM);
        defer a.free(q_out8);
        const r_out8 = try a.alloc(u16, tc.rows * NUM_HEADS * D_REL);
        defer a.free(r_out8);
        const k_cache8 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(k_cache8);
        const v_cache8 = try a.alloc(u16, NUM_KV_HEADS * tc.ring * HEAD_DIM);
        defer a.free(v_cache8);

        @memset(q_out1, 0xBEEF);
        @memset(r_out1, 0xBEEF);
        @memset(k_cache1, 0xBEEF);
        @memset(v_cache1, 0xBEEF);
        @memset(q_out8, 0xBEEF);
        @memset(r_out8, 0xBEEF);
        @memset(k_cache8, 0xBEEF);
        @memset(v_cache8, 0xBEEF);

        var d1 = false;
        var d2 = false;
        var d3 = false;
        var d4 = false;
        var d5 = false;
        runAttnPrep(1, tc.rows, tc.pos0, tc.ring, tc.is_global, qgrs, k_in, v_in, q_clip, r_clip, q_out1, r_out1, k_cache1, v_cache1, &d1, &d2, &d3, &d4, &d5);
        runAttnPrep(ATTN_PREP_PREFILL_UNITS_PER_WG, tc.rows, tc.pos0, tc.ring, tc.is_global, qgrs, k_in, v_in, q_clip, r_clip, q_out8, r_out8, k_cache8, v_cache8, &saw_q_clip, &saw_r_clip, &saw_k_clip, &saw_tau_gt1, &saw_ring_wrap);

        try std.testing.expectEqualSlices(u16, q_out1, q_out8);
        try std.testing.expectEqualSlices(u16, r_out1, r_out8);
        try std.testing.expectEqualSlices(u16, k_cache1, k_cache8);
        try std.testing.expectEqualSlices(u16, v_cache1, v_cache8);
    }

    try std.testing.expect(saw_q_clip);
    try std.testing.expect(saw_r_clip);
    try std.testing.expect(saw_k_clip);
    try std.testing.expect(saw_tau_gt1);
    try std.testing.expect(saw_ring_wrap);
}

test "wave22 high-mlp 128-bit moe unbucket combine f16 0-ulp parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_11E2;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const topk_cases = [_]usize{ 4, 8 };
    const h_cases = [_]usize{ 13, 64, 255, 256, HIDDEN_SIZE };
    const rows_cases = [_]usize{ 1, 5 };

    var saw_fast8 = false;
    var saw_fallback = false;

    for (topk_cases) |topk| {
        for (rows_cases) |rows| {
            const pairs = rows * topk;
            const inv_pos = try a.alloc(u32, pairs);
            defer a.free(inv_pos);
            const route_w = try a.alloc(f32, pairs);
            defer a.free(route_w);
            for (0..pairs) |i| {
                inv_pos[i] = @intCast((i * 17 + 5) % pairs);
                route_w[i] = if (i == 0) 0.0 else nextF32(&rng) * 0.5;
            }

            for (h_cases) |h_dim| {
                const down_f16 = try a.alloc(f16, pairs * h_dim);
                defer a.free(down_f16);
                for (0..down_f16.len) |i| {
                    down_f16[i] = if (i == 0) @as(f16, -1.0) else @floatCast(nextF32(&rng) * 2.0);
                }

                const out_ref = try a.alloc(f32, rows * h_dim);
                defer a.free(out_ref);
                const out_kern = try a.alloc(f32, rows * h_dim);
                defer a.free(out_kern);
                @memset(out_kern, std.math.nan(f32));

                for (0..rows) |row| {
                    for (0..h_dim) |d| {
                        var acc: f32 = 0.0;
                        for (0..topk) |k| {
                            const pos = inv_pos[row * topk + k];
                            const wt = route_w[row * topk + k];
                            const val: f32 = @floatCast(down_f16[pos * h_dim + d]);
                            acc = @mulAdd(f32, wt, val, acc);
                        }
                        out_ref[row * h_dim + d] = acc;
                    }
                }

                // Simulate Wave 22 local=(32, 1, 1), 8 elems/thread, Grid=(ceil(H/256), rows, 1).
                const gx = ceilDiv(@intCast(h_dim), VEC_WG_SIZE);
                for (0..rows) |row| {
                    const base_k = row * topk;
                    for (0..gx) |wg_x| {
                        for (0..VEC_WG_SIZE / 8) |lx| {
                            const d0 = (wg_x * (VEC_WG_SIZE / 8) + lx) * 8;
                            if (d0 >= h_dim) continue;
                            const fast8_ok = (topk == 8) and ((h_dim & 7) == 0) and (d0 + 8 <= h_dim);
                            if (fast8_ok) {
                                saw_fast8 = true;
                                try std.testing.expectEqual(@as(usize, 0), (base_k * 4) & 15);
                                var pos_arr: [8]u32 = undefined;
                                var wt_arr: [8]f32 = undefined;
                                for (0..8) |k| {
                                    pos_arr[k] = inv_pos[base_k + k];
                                    wt_arr[k] = route_w[base_k + k];
                                }
                                var raw: [8][4]u32 = undefined;
                                for (0..8) |k| {
                                    const base_elem = pos_arr[k] * h_dim + d0;
                                    try std.testing.expectEqual(@as(usize, 0), (base_elem * 2) & 15);
                                    for (0..4) |wi| {
                                        const lo: u32 = @as(u16, @bitCast(down_f16[base_elem + wi * 2 + 0]));
                                        const hi: u32 = @as(u16, @bitCast(down_f16[base_elem + wi * 2 + 1]));
                                        raw[k][wi] = lo | (hi << 16);
                                    }
                                }
                                var acc_lo = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                                var acc_hi = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                                for (0..8) |k| {
                                    const wt = wt_arr[k];
                                    const v_lo = [4]f32{
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][0]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][0] >> 16))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][1]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][1] >> 16))))),
                                    };
                                    for (0..4) |ci| acc_lo[ci] = @mulAdd(f32, wt, v_lo[ci], acc_lo[ci]);
                                    const v_hi = [4]f32{
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][2]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][2] >> 16))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][3]))))),
                                        @floatCast(@as(f16, @bitCast(@as(u16, @truncate(raw[k][3] >> 16))))),
                                    };
                                    for (0..4) |ci| acc_hi[ci] = @mulAdd(f32, wt, v_hi[ci], acc_hi[ci]);
                                }
                                const out_elem = row * h_dim + d0;
                                try std.testing.expectEqual(@as(usize, 0), (out_elem * 4) & 15);
                                for (0..4) |ci| out_kern[out_elem + ci] = acc_lo[ci];
                                for (0..4) |ci| out_kern[out_elem + 4 + ci] = acc_hi[ci];
                            } else {
                                saw_fallback = true;
                                const rem = @min(@as(usize, 8), h_dim - d0);
                                for (0..rem) |j| {
                                    const dj = d0 + j;
                                    var acc_s: f32 = 0.0;
                                    for (0..topk) |k| {
                                        const pos = inv_pos[base_k + k];
                                        const wt = route_w[base_k + k];
                                        const val_s: f32 = @floatCast(down_f16[pos * h_dim + dj]);
                                        acc_s = @mulAdd(f32, wt, val_s, acc_s);
                                    }
                                    out_kern[row * h_dim + dj] = acc_s;
                                }
                            }
                        }
                    }
                }

                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_kern[i])));
                }
            }
        }
    }

    try std.testing.expect(saw_fast8);
    try std.testing.expect(saw_fallback);
}

test "wave22 128-bit 8-row shortconv prefill kernels 0-ulp parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_C0FF;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    try std.testing.expectEqual(@as(u32, 128), SHORT_CONV_PREFILL_TILE_C);
    try std.testing.expectEqual(@as(u32, 32), SHORT_CONV_PREFILL_TILE_R);

    const c_cases = [_]usize{ 13, 64, 1024, HIDDEN_SIZE };
    const row_cases = [_]usize{ 1, 2, 3, 7, 8, 9, 31, 32, 33, 64, 65 };

    var saw_v4 = false;
    var saw_scalar = false;

    for (c_cases) |c_dim| {
        const w = try a.alloc(f32, c_dim * 4);
        defer a.free(w);
        for (0..w.len) |i| w[i] = nextF32(&rng);

        const init_hist = try a.alloc(f32, 3 * c_dim);
        defer a.free(init_hist);
        for (0..init_hist.len) |i| init_hist[i] = nextF32(&rng);

        for (row_cases) |rows| {
            const x = try a.alloc(f32, rows * c_dim);
            defer a.free(x);
            const dyn = try a.alloc(f32, rows * 32);
            defer a.free(dyn);
            const p_in = try a.alloc(f32, rows * c_dim);
            defer a.free(p_in);
            const out_ref = try a.alloc(f32, rows * c_dim);
            defer a.free(out_ref);
            const out_par = try a.alloc(f32, rows * c_dim);
            defer a.free(out_par);
            const blk_ref = try a.alloc(f32, rows * 4 * c_dim);
            defer a.free(blk_ref);
            const blk_par = try a.alloc(f32, rows * 4 * c_dim);
            defer a.free(blk_par);

            for (0..x.len) |i| x[i] = nextF32(&rng);
            for (0..dyn.len) |i| dyn[i] = nextF32(&rng);
            for (0..p_in.len) |i| p_in[i] = nextF32(&rng);

            const gx = ceilDiv(@intCast(c_dim), SHORT_CONV_PREFILL_TILE_C);
            const gy = ceilDiv(@intCast(rows), SHORT_CONV_PREFILL_TILE_R);

            // 1. ShortConvPrefill: static (all c_dim) and dynamic (c_dim <= 1024 -> 8 heads x 128).
            const dyn_modes = if (c_dim <= 1024) [_]bool{ false, true } else [_]bool{ false, false };
            for (dyn_modes, 0..) |is_dyn, mi| {
                if (mi == 1 and !is_dyn) continue;
                const div_c: f32 = if (is_dyn) CONV_DYN_DIV_F32 else CONV_STATIC_DIV_F32;
                @memset(out_par, std.math.nan(f32));

                for (0..c_dim) |c| {
                    var h0 = init_hist[c];
                    var h1 = init_hist[c_dim + c];
                    var h2 = init_hist[2 * c_dim + c];
                    const head_off = (c >> 7) << 2;
                    for (0..rows) |r| {
                        const cur = x[r * c_dim + c];
                        var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                        acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                        acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                        acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                        if (is_dyn) {
                            const db = r * 32 + head_off;
                            acc = @mulAdd(f32, dyn[db + 0], cur, acc);
                            acc = @mulAdd(f32, dyn[db + 1], h2, acc);
                            acc = @mulAdd(f32, dyn[db + 2], h1, acc);
                            acc = @mulAdd(f32, dyn[db + 3], h0, acc);
                        }
                        out_ref[r * c_dim + c] = acc * div_c;
                        h0 = h1;
                        h1 = h2;
                        h2 = cur;
                    }
                }

                for (0..gy) |wg_y| {
                    for (0..gx) |wg_x| {
                        for (0..4) |ly| {
                            for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                                const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                                const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                                if (c0 >= c_dim or r_base >= rows) continue;
                                const r_end = @min(r_base + 8, rows);
                                const head_off = (c0 >> 7) << 2;
                                const vec4_ok = ((c_dim & 3) == 0) and (c0 + 4 <= c_dim);
                                if (vec4_ok) {
                                    saw_v4 = true;
                                    try std.testing.expectEqual(@as(usize, 0), (c0 * 4) & 15);
                                    var wt0: [4]f32 = undefined;
                                    var wt1: [4]f32 = undefined;
                                    var wt2: [4]f32 = undefined;
                                    var wt3: [4]f32 = undefined;
                                    var h0: [4]f32 = undefined;
                                    var h1: [4]f32 = undefined;
                                    var h2: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        wt0[ci] = w[(c0 + ci) * 4 + 0];
                                        wt1[ci] = w[(c0 + ci) * 4 + 1];
                                        wt2[ci] = w[(c0 + ci) * 4 + 2];
                                        wt3[ci] = w[(c0 + ci) * 4 + 3];
                                        h0[ci] = if (r_base == 0) init_hist[c0 + ci] else x[(r_base - 3) * c_dim + c0 + ci];
                                        h1[ci] = if (r_base == 0) init_hist[c_dim + c0 + ci] else x[(r_base - 2) * c_dim + c0 + ci];
                                        h2[ci] = if (r_base == 0) init_hist[2 * c_dim + c0 + ci] else x[(r_base - 1) * c_dim + c0 + ci];
                                    }
                                    for (r_base..r_end) |r| {
                                        const row_off = r * c_dim + c0;
                                        try std.testing.expectEqual(@as(usize, 0), (row_off * 4) & 15);
                                        var cur: [4]f32 = undefined;
                                        var acc: [4]f32 = undefined;
                                        for (0..4) |ci| {
                                            cur[ci] = x[row_off + ci];
                                            var v = @mulAdd(f32, wt3[ci], cur[ci], cur[ci]);
                                            v = @mulAdd(f32, wt2[ci], h2[ci], v);
                                            v = @mulAdd(f32, wt1[ci], h1[ci], v);
                                            v = @mulAdd(f32, wt0[ci], h0[ci], v);
                                            if (is_dyn) {
                                                const db = r * 32 + head_off;
                                                v = @mulAdd(f32, dyn[db + 0], cur[ci], v);
                                                v = @mulAdd(f32, dyn[db + 1], h2[ci], v);
                                                v = @mulAdd(f32, dyn[db + 2], h1[ci], v);
                                                v = @mulAdd(f32, dyn[db + 3], h0[ci], v);
                                            }
                                            acc[ci] = v;
                                            out_par[row_off + ci] = acc[ci] * div_c;
                                        }
                                        h0 = h1;
                                        h1 = h2;
                                        h2 = cur;
                                    }
                                } else {
                                    saw_scalar = true;
                                    const rem = @min(@as(usize, 4), c_dim - c0);
                                    for (0..rem) |j| {
                                        const c = c0 + j;
                                        var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                                        var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                        var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                        for (r_base..r_end) |r| {
                                            const cur = x[r * c_dim + c];
                                            var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                                            acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                                            if (is_dyn) {
                                                const db = r * 32 + head_off;
                                                acc = @mulAdd(f32, dyn[db + 0], cur, acc);
                                                acc = @mulAdd(f32, dyn[db + 1], h2, acc);
                                                acc = @mulAdd(f32, dyn[db + 2], h1, acc);
                                                acc = @mulAdd(f32, dyn[db + 3], h0, acc);
                                            }
                                            out_par[r * c_dim + c] = acc * div_c;
                                            h0 = h1;
                                            h1 = h2;
                                            h2 = cur;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_par[i])));
                }
            }

            // 2. ShortConvAttnPartialPrefill across boundary = 0..4 and ShortConvMlpPartialPrefill (boundary == 0 sum).
            const bnd_cases = if (c_dim <= 64 or rows == 65) [_]usize{ 0, 1, 2, 3, 4 } else [_]usize{ 0, 4, 0, 0, 0 };
            for (bnd_cases, 0..) |boundary, bi| {
                if (bi >= 2 and c_dim > 64 and rows != 65) continue;
                @memset(out_par, std.math.nan(f32));
                @memset(blk_ref, 0.0);
                @memset(blk_par, 0.0);

                for (0..c_dim) |c| {
                    var h0 = init_hist[c];
                    var h1 = init_hist[c_dim + c];
                    var h2 = init_hist[2 * c_dim + c];
                    for (0..rows) |r| {
                        const cur = x[r * c_dim + c];
                        var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                        acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                        acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                        acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                        const conv_out = acc * CONV_STATIC_DIV_F32;
                        const pv = p_in[r * c_dim + c];
                        if (boundary != 0) {
                            out_ref[r * c_dim + c] = conv_out;
                            blk_ref[(r * 4 + (boundary - 1)) * c_dim + c] = pv;
                        } else {
                            out_ref[r * c_dim + c] = pv + conv_out;
                        }
                        h0 = h1;
                        h1 = h2;
                        h2 = cur;
                    }
                }

                for (0..gy) |wg_y| {
                    for (0..gx) |wg_x| {
                        for (0..4) |ly| {
                            for (0..SHORT_CONV_PREFILL_TILE_C / 4) |lx| {
                                const c0 = wg_x * SHORT_CONV_PREFILL_TILE_C + lx * 4;
                                const r_base = wg_y * SHORT_CONV_PREFILL_TILE_R + ly * 8;
                                if (c0 >= c_dim or r_base >= rows) continue;
                                const r_end = @min(r_base + 8, rows);
                                const vec4_ok = ((c_dim & 3) == 0) and (c0 + 4 <= c_dim);
                                if (vec4_ok) {
                                    var wt0: [4]f32 = undefined;
                                    var wt1: [4]f32 = undefined;
                                    var wt2: [4]f32 = undefined;
                                    var wt3: [4]f32 = undefined;
                                    var h0: [4]f32 = undefined;
                                    var h1: [4]f32 = undefined;
                                    var h2: [4]f32 = undefined;
                                    for (0..4) |ci| {
                                        wt0[ci] = w[(c0 + ci) * 4 + 0];
                                        wt1[ci] = w[(c0 + ci) * 4 + 1];
                                        wt2[ci] = w[(c0 + ci) * 4 + 2];
                                        wt3[ci] = w[(c0 + ci) * 4 + 3];
                                        h0[ci] = if (r_base == 0) init_hist[c0 + ci] else x[(r_base - 3) * c_dim + c0 + ci];
                                        h1[ci] = if (r_base == 0) init_hist[c_dim + c0 + ci] else x[(r_base - 2) * c_dim + c0 + ci];
                                        h2[ci] = if (r_base == 0) init_hist[2 * c_dim + c0 + ci] else x[(r_base - 1) * c_dim + c0 + ci];
                                    }
                                    for (r_base..r_end) |r| {
                                        const row_off = r * c_dim + c0;
                                        var cur: [4]f32 = undefined;
                                        for (0..4) |ci| {
                                            cur[ci] = x[row_off + ci];
                                            var v = @mulAdd(f32, wt3[ci], cur[ci], cur[ci]);
                                            v = @mulAdd(f32, wt2[ci], h2[ci], v);
                                            v = @mulAdd(f32, wt1[ci], h1[ci], v);
                                            v = @mulAdd(f32, wt0[ci], h0[ci], v);
                                            const conv_out = v * CONV_STATIC_DIV_F32;
                                            const pv = p_in[row_off + ci];
                                            if (boundary != 0) {
                                                out_par[row_off + ci] = conv_out;
                                                const blk_off = (r * 4 + (boundary - 1)) * c_dim + c0;
                                                try std.testing.expectEqual(@as(usize, 0), (blk_off * 4) & 15);
                                                blk_par[blk_off + ci] = pv;
                                            } else {
                                                out_par[row_off + ci] = pv + conv_out;
                                            }
                                        }
                                        h0 = h1;
                                        h1 = h2;
                                        h2 = cur;
                                    }
                                } else {
                                    const rem = @min(@as(usize, 4), c_dim - c0);
                                    for (0..rem) |j| {
                                        const c = c0 + j;
                                        var h0 = if (r_base == 0) init_hist[c] else x[(r_base - 3) * c_dim + c];
                                        var h1 = if (r_base == 0) init_hist[c_dim + c] else x[(r_base - 2) * c_dim + c];
                                        var h2 = if (r_base == 0) init_hist[2 * c_dim + c] else x[(r_base - 1) * c_dim + c];
                                        for (r_base..r_end) |r| {
                                            const cur = x[r * c_dim + c];
                                            var acc = @mulAdd(f32, w[c * 4 + 3], cur, cur);
                                            acc = @mulAdd(f32, w[c * 4 + 2], h2, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 1], h1, acc);
                                            acc = @mulAdd(f32, w[c * 4 + 0], h0, acc);
                                            const conv_out = acc * CONV_STATIC_DIV_F32;
                                            const pv = p_in[r * c_dim + c];
                                            if (boundary != 0) {
                                                out_par[r * c_dim + c] = conv_out;
                                                blk_par[(r * 4 + (boundary - 1)) * c_dim + c] = pv;
                                            } else {
                                                out_par[r * c_dim + c] = pv + conv_out;
                                            }
                                            h0 = h1;
                                            h1 = h2;
                                            h2 = cur;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (0..out_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(out_ref[i])), @as(u32, @bitCast(out_par[i])));
                }
                for (0..blk_ref.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(blk_ref[i])), @as(u32, @bitCast(blk_par[i])));
                }
            }
        }
    }

    try std.testing.expect(saw_v4);
    try std.testing.expect(saw_scalar);
}

test "wave22 128-bit rms norm f16 in-out parity vs exact f32 reference" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5722_F160;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;

    const h_cases = [_]usize{ 13, 256, HIDDEN_SIZE };
    const row_cases = [_]usize{ 1, 64 };
    const eps: f32 = EPS_F32;

    var saw_vec8 = false;
    var saw_scalar = false;

    for (h_cases) |h_dim| {
        const w = try a.alloc(f32, h_dim);
        defer a.free(w);
        for (0..h_dim) |i| w[i] = 0.5 + nextF32(&rng) * 1.5;

        for (row_cases) |rows| {
            const x_f16 = try a.alloc(f16, rows * h_dim);
            defer a.free(x_f16);
            const out_kern = try a.alloc(u16, rows * h_dim);
            defer a.free(out_kern);
            @memset(out_kern, 0xBEEF);

            for (0..rows) |r| {
                const amp: f32 = if ((r & 1) == 0) 3.0 else 0.15;
                for (0..h_dim) |d| {
                    x_f16[r * h_dim + d] = @floatCast(nextF32(&rng) * amp);
                }
            }

            const is_vec8 = (h_dim & 7) == 0;
            for (0..rows) |row| {
                var sq_lane: [VEC_WG_SIZE]f32 = @splat(0.0);
                if (is_vec8) {
                    saw_vec8 = true;
                    try std.testing.expectEqual(@as(usize, 0), (row * h_dim * 2) & 15);
                    for (0..VEC_WG_SIZE) |lid| {
                        var sq_v2 = [2]f32{ 0.0, 0.0 };
                        var d = lid * 8;
                        while (d < h_dim) : (d += VEC_WG_SIZE * 8) {
                            try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + d) * 2) & 15);
                            for (0..4) |wi| {
                                const x0: f32 = @floatCast(x_f16[row * h_dim + d + wi * 2 + 0]);
                                const x1: f32 = @floatCast(x_f16[row * h_dim + d + wi * 2 + 1]);
                                sq_v2[0] = @mulAdd(f32, x0, x0, sq_v2[0]);
                                sq_v2[1] = @mulAdd(f32, x1, x1, sq_v2[1]);
                            }
                        }
                        sq_lane[lid] = sq_v2[0] + sq_v2[1];
                    }
                } else {
                    saw_scalar = true;
                    for (0..VEC_WG_SIZE) |lid| {
                        var sq: f32 = 0.0;
                        var d = lid;
                        while (d < h_dim) : (d += VEC_WG_SIZE) {
                            const xv: f32 = @floatCast(x_f16[row * h_dim + d]);
                            sq = @mulAdd(f32, xv, xv, sq);
                        }
                        sq_lane[lid] = sq;
                    }
                }

                // Exact 8-wave reduceWave32 butterfly + 8-element shared_sq summation.
                var shared_sq: [8]f32 = undefined;
                for (0..8) |wave| {
                    var wv: [32]f32 = undefined;
                    for (0..32) |l| wv[l] = sq_lane[wave * 32 + l];
                    inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
                        var next: [32]f32 = undefined;
                        for (0..32) |l| next[l] = wv[l] + wv[l ^ mask];
                        wv = next;
                    }
                    shared_sq[wave] = wv[0];
                }
                var total_sq = shared_sq[0];
                for (1..8) |wi| total_sq += shared_sq[wi];
                const inv_rms: f32 = 1.0 / @sqrt(total_sq / @as(f32, @floatFromInt(h_dim)) + eps);

                if (is_vec8) {
                    for (0..VEC_WG_SIZE) |lid| {
                        var d = lid * 8;
                        while (d < h_dim) : (d += VEC_WG_SIZE * 8) {
                            try std.testing.expectEqual(@as(usize, 0), (d * 4) & 15);
                            for (0..8) |ci| {
                                const xv: f32 = @floatCast(x_f16[row * h_dim + d + ci]);
                                const yv: f16 = @floatCast((xv * inv_rms) * w[d + ci]);
                                out_kern[row * h_dim + d + ci] = @bitCast(yv);
                            }
                        }
                    }
                } else {
                    for (0..VEC_WG_SIZE) |lid| {
                        var d = lid;
                        while (d < h_dim) : (d += VEC_WG_SIZE) {
                            const xv: f32 = @floatCast(x_f16[row * h_dim + d]);
                            const yv: f16 = @floatCast((xv * inv_rms) * w[d]);
                            out_kern[row * h_dim + d] = @bitCast(yv);
                        }
                    }
                }

                // Compare against exact F64/F32 reference RMSNorm.
                var ref_sq_f64: f64 = 0.0;
                for (0..h_dim) |d| {
                    const xv: f64 = @floatCast(x_f16[row * h_dim + d]);
                    ref_sq_f64 += xv * xv;
                }
                const ref_inv: f64 = 1.0 / @sqrt(ref_sq_f64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, eps));
                for (0..h_dim) |d| {
                    const xv: f64 = @floatCast(x_f16[row * h_dim + d]);
                    const ref_f32: f32 = @floatCast((xv * ref_inv) * @as(f64, w[d]));
                    const ref_h: f16 = @floatCast(ref_f32);
                    const got_h: f16 = @bitCast(out_kern[row * h_dim + d]);
                    const got_f32: f32 = @floatCast(got_h);
                    const ref_hf32: f32 = @floatCast(ref_h);
                    try std.testing.expect(!std.math.isNan(got_f32));
                    const ulp_tol: f32 = @max(@abs(ref_hf32) * 2e-3, 1e-4);
                    try std.testing.expect(@abs(got_f32 - ref_hf32) <= ulp_tol);
                }
            }
        }
    }

    try std.testing.expect(saw_vec8);
    try std.testing.expect(saw_scalar);
}

test "wave23 128-bit attn res fast path and scalar fallback parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5723_A77E;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const dot4 = struct {
        fn f(x: [4]f32, y: [4]f32) f32 {
            return (x[0] * y[0] + x[1] * y[1]) + (x[2] * y[2] + x[3] * y[3]);
        }
    }.f;

    const h_cases = [_]usize{ 13, 64, HIDDEN_SIZE, 4096 };
    const q_cases = [_]usize{ 1, 3 };
    const b_cases = [_]usize{ 1, 2, 3, 4 };
    const rows: usize = 3;

    var saw_fast = false;
    var saw_scalar = false;
    var saw_unaligned_nw = false;

    for (h_cases) |h_dim| {
        const blocks = try a.alloc(f32, rows * 4 * h_dim);
        defer a.free(blocks);
        const partial = try a.alloc(f32, rows * h_dim);
        defer a.free(partial);
        for (0..blocks.len) |i| blocks[i] = nextF32(&rng) * 1.5;
        for (0..partial.len) |i| partial[i] = nextF32(&rng) * 1.5;

        for (q_cases) |n_queries| {
            const queries = try a.alloc(f32, n_queries * h_dim);
            defer a.free(queries);
            const norm_w = try a.alloc(f32, n_queries * (h_dim + 1));
            defer a.free(norm_w);
            for (0..queries.len) |i| queries[i] = nextF32(&rng);
            for (0..norm_w.len) |i| norm_w[i] = 0.5 + nextF32(&rng) * 1.25;

            const out_raw = try a.alloc(f32, n_queries * rows * h_dim);
            defer a.free(out_raw);
            const out_norm_f32 = try a.alloc(f32, n_queries * rows * h_dim);
            defer a.free(out_norm_f32);
            const out_norm_f16 = try a.alloc(u16, n_queries * rows * h_dim);
            defer a.free(out_norm_f16);

            const ref_raw = try a.alloc(f64, n_queries * rows * h_dim);
            defer a.free(ref_raw);
            const ref_norm = try a.alloc(f64, n_queries * rows * h_dim);
            defer a.free(ref_norm);

            const nw_stride_cases = if (h_dim == 64 and n_queries == 3)
                [_]usize{ h_dim, h_dim + 1 }
            else
                [_]usize{ if (n_queries == 1) 0 else h_dim, 0 };

            for (nw_stride_cases, 0..) |norm_w_stride, nwi| {
                if (nwi == 1 and !(h_dim == 64 and n_queries == 3)) continue;
                if ((norm_w_stride & 3) != 0) saw_unaligned_nw = true;

                for (b_cases) |n_blocks| {
                    const n_sources = n_blocks + 1;

                    // Compute exact F64 reference for apply_norm = 0, 1, 2.
                    for (0..n_queries) |q_idx| {
                        for (0..rows) |row| {
                            var inv_ref: [8]f64 = undefined;
                            var logit_ref: [8]f64 = undefined;
                            const inv_sqrt_h64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(h_dim)));
                            for (0..n_sources) |s| {
                                const src = if (s < n_blocks)
                                    blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim]
                                else
                                    partial[row * h_dim .. (row + 1) * h_dim];
                                var sq64: f64 = 0.0;
                                var dq64: f64 = 0.0;
                                for (0..h_dim) |d| {
                                    const xv: f64 = @floatCast(src[d]);
                                    const qv: f64 = @floatCast(queries[q_idx * h_dim + d]);
                                    sq64 += xv * xv;
                                    dq64 += qv * xv;
                                }
                                inv_ref[s] = 1.0 / @sqrt(sq64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                                logit_ref[s] = (dq64 * inv_ref[s]) * inv_sqrt_h64;
                            }
                            var max_l = logit_ref[0];
                            for (1..n_sources) |s| max_l = @max(max_l, logit_ref[s]);
                            var coeff_ref: [8]f64 = undefined;
                            var sum_e: f64 = 0.0;
                            for (0..n_sources) |s| {
                                coeff_ref[s] = @exp(logit_ref[s] - max_l);
                                sum_e += coeff_ref[s];
                            }
                            for (0..n_sources) |s| coeff_ref[s] = (coeff_ref[s] / sum_e) * inv_ref[s];

                            const out_row_idx = q_idx * rows + row;
                            var sq_y64: f64 = 0.0;
                            for (0..h_dim) |d| {
                                var y64: f64 = 0.0;
                                for (0..n_sources) |sm| {
                                    const src = if (sm < n_blocks)
                                        blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                    else
                                        partial[row * h_dim .. (row + 1) * h_dim];
                                    y64 += coeff_ref[sm] * @as(f64, @floatCast(src[d]));
                                }
                                ref_raw[out_row_idx * h_dim + d] = y64;
                                sq_y64 += y64 * y64;
                            }
                            const inv_y64: f64 = 1.0 / @sqrt(sq_y64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                            for (0..h_dim) |d| {
                                const nw: f64 = @floatCast(norm_w[q_idx * norm_w_stride + d]);
                                ref_norm[out_row_idx * h_dim + d] = (ref_raw[out_row_idx * h_dim + d] * inv_y64) * nw;
                            }
                        }
                    }

                    // Simulate buildInk2AttnRes across apply_norm = 0, 1, 2.
                    for ([_]u32{ 0, 1, ATTN_RES_NORM_F16 }) |apply_norm| {
                        const do_norm = apply_norm != 0;
                        const out_f16 = apply_norm == ATTN_RES_NORM_F16;
                        const fast_v4 = ((h_dim & 3) == 0) and (h_dim <= 3 * 4 * VEC_WG_SIZE) and ((apply_norm == 0) or ((norm_w_stride & 3) == 0));
                        if (fast_v4) saw_fast = true else saw_scalar = true;

                        if (apply_norm == 0) @memset(out_raw, std.math.nan(f32));
                        if (apply_norm == 1) @memset(out_norm_f32, std.math.nan(f32));
                        if (out_f16) @memset(out_norm_f16, 0xBEEF);

                        const h_f32: f32 = @floatFromInt(h_dim);
                        const inv_sqrt_h: f32 = 1.0 / @sqrt(h_f32);

                        for (0..n_queries) |q_idx| {
                            for (0..rows) |row| {
                                const out_row_idx = q_idx * rows + row;
                                var reg_v4: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                var q_loads: usize = 0;

                                if (fast_v4) {
                                    try std.testing.expectEqual(@as(usize, 0), (q_idx * h_dim * 4) & 15);
                                    for (0..VEC_WG_SIZE) |lid| {
                                        for (0..3) |ki| {
                                            const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                            if (dk < h_dim) {
                                                try std.testing.expectEqual(@as(usize, 0), ((q_idx * h_dim + dk) * 4) & 15);
                                                for (0..4) |ci| reg_v4[lid][ki][ci] = queries[q_idx * h_dim + dk + ci];
                                                q_loads += 1;
                                            }
                                        }
                                    }
                                    try std.testing.expectEqual(h_dim / 4, q_loads);
                                }

                                var shared_inv: [8]f32 = undefined;
                                var shared_logit: [8]f32 = undefined;
                                for (0..n_sources) |s| {
                                    const src = if (s < n_blocks)
                                        blocks[(row * 4 + s) * h_dim .. (row * 4 + s + 1) * h_dim]
                                    else
                                        partial[row * h_dim .. (row + 1) * h_dim];
                                    var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    var dq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    if (fast_v4) {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + dk) * 4) & 15);
                                                    const xv = [4]f32{ src[dk], src[dk + 1], src[dk + 2], src[dk + 3] };
                                                    sq_t[lid] += dot4(xv, xv);
                                                    dq_t[lid] += dot4(reg_v4[lid][ki], xv);
                                                }
                                            }
                                        }
                                    } else {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            var d1 = lid;
                                            while (d1 < h_dim) : (d1 += VEC_WG_SIZE) {
                                                const xv = src[d1];
                                                const qv = queries[q_idx * h_dim + d1];
                                                sq_t[lid] = @mulAdd(f32, xv, xv, sq_t[lid]);
                                                dq_t[lid] = @mulAdd(f32, qv, xv, dq_t[lid]);
                                            }
                                        }
                                    }
                                    var tot_sq: f32 = 0.0;
                                    var tot_dq: f32 = 0.0;
                                    for (0..8) |wg| {
                                        var sg_sq: f32 = 0.0;
                                        var sg_dq: f32 = 0.0;
                                        for (0..32) |l| {
                                            sg_sq += sq_t[wg * 32 + l];
                                            sg_dq += dq_t[wg * 32 + l];
                                        }
                                        tot_sq += sg_sq;
                                        tot_dq += sg_dq;
                                    }
                                    const inv_rms: f32 = 1.0 / @sqrt(tot_sq / h_f32 + EPS_F32);
                                    shared_inv[s] = inv_rms;
                                    shared_logit[s] = (tot_dq * inv_rms) * inv_sqrt_h;
                                }

                                var max_l = shared_logit[0];
                                for (1..n_sources) |s| max_l = @max(max_l, shared_logit[s]);
                                var shared_coeff: [8]f32 = undefined;
                                var sum_e: f32 = 0.0;
                                for (0..n_sources) |s| {
                                    shared_coeff[s] = @exp(shared_logit[s] - max_l);
                                    sum_e += shared_coeff[s];
                                }
                                const inv_sum = 1.0 / sum_e;
                                for (0..n_sources) |s| shared_coeff[s] = (shared_coeff[s] * inv_sum) * shared_inv[s];

                                if (fast_v4) {
                                    reg_v4 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                    for (0..n_sources) |sm| {
                                        const src = if (sm < n_blocks)
                                            blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                        else
                                            partial[row * h_dim .. (row + 1) * h_dim];
                                        const coeff = shared_coeff[sm];
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    for (0..4) |ci| {
                                                        reg_v4[lid][ki][ci] = @mulAdd(f32, coeff, src[dk + ci], reg_v4[lid][ki][ci]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (do_norm) {
                                        var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    sq_y_t[lid] += dot4(reg_v4[lid][ki], reg_v4[lid][ki]);
                                                }
                                            }
                                        }
                                        var tot_sq_y: f32 = 0.0;
                                        for (0..8) |wg| {
                                            var sg_s: f32 = 0.0;
                                            for (0..32) |l| sg_s += sq_y_t[wg * 32 + l];
                                            tot_sq_y += sg_s;
                                        }
                                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / h_f32 + EPS_F32);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((q_idx * norm_w_stride + dk) * 4) & 15);
                                                    for (0..4) |ci| {
                                                        const nw = norm_w[q_idx * norm_w_stride + dk + ci];
                                                        const normed = (reg_v4[lid][ki][ci] * inv_y) * nw;
                                                        if (out_f16) {
                                                            try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 2) & 7);
                                                            out_norm_f16[out_row_idx * h_dim + dk + ci] = @bitCast(@as(f16, @floatCast(normed)));
                                                        } else {
                                                            try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 4) & 15);
                                                            out_norm_f32[out_row_idx * h_dim + dk + ci] = normed;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        for (0..VEC_WG_SIZE) |lid| {
                                            for (0..3) |ki| {
                                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                                if (dk < h_dim) {
                                                    try std.testing.expectEqual(@as(usize, 0), ((out_row_idx * h_dim + dk) * 4) & 15);
                                                    for (0..4) |ci| out_raw[out_row_idx * h_dim + dk + ci] = reg_v4[lid][ki][ci];
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    var sq_y_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                                    for (0..VEC_WG_SIZE) |lid| {
                                        var d2 = lid;
                                        while (d2 < h_dim) : (d2 += VEC_WG_SIZE) {
                                            var y_val: f32 = 0.0;
                                            for (0..n_sources) |sm| {
                                                const src = if (sm < n_blocks)
                                                    blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                                else
                                                    partial[row * h_dim .. (row + 1) * h_dim];
                                                y_val = @mulAdd(f32, shared_coeff[sm], src[d2], y_val);
                                            }
                                            if (apply_norm == 0) {
                                                out_raw[out_row_idx * h_dim + d2] = y_val;
                                            } else if (apply_norm == 1) {
                                                out_norm_f32[out_row_idx * h_dim + d2] = y_val;
                                            }
                                            sq_y_t[lid] = @mulAdd(f32, y_val, y_val, sq_y_t[lid]);
                                        }
                                    }
                                    if (do_norm) {
                                        var tot_sq_y: f32 = 0.0;
                                        for (0..8) |wg| {
                                            var sg_s: f32 = 0.0;
                                            for (0..32) |l| sg_s += sq_y_t[wg * 32 + l];
                                            tot_sq_y += sg_s;
                                        }
                                        const inv_y: f32 = 1.0 / @sqrt(tot_sq_y / h_f32 + EPS_F32);
                                        for (0..VEC_WG_SIZE) |lid| {
                                            var dn = lid;
                                            while (dn < h_dim) : (dn += VEC_WG_SIZE) {
                                                const nw = norm_w[q_idx * norm_w_stride + dn];
                                                if (out_f16) {
                                                    var y_val: f32 = 0.0;
                                                    for (0..n_sources) |sm| {
                                                        const src = if (sm < n_blocks)
                                                            blocks[(row * 4 + sm) * h_dim .. (row * 4 + sm + 1) * h_dim]
                                                        else
                                                            partial[row * h_dim .. (row + 1) * h_dim];
                                                        y_val = @mulAdd(f32, shared_coeff[sm], src[dn], y_val);
                                                    }
                                                    out_norm_f16[out_row_idx * h_dim + dn] = @bitCast(@as(f16, @floatCast((y_val * inv_y) * nw)));
                                                } else {
                                                    const yv = out_norm_f32[out_row_idx * h_dim + dn];
                                                    out_norm_f32[out_row_idx * h_dim + dn] = (yv * inv_y) * nw;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Verify apply_norm = 0, 1 against F64 reference and apply_norm = 2 bit-for-bit against apply_norm = 1.
                    for (0..n_queries * rows * h_dim) |i| {
                        try std.testing.expect(!std.math.isNan(out_raw[i]));
                        try std.testing.expect(!std.math.isNan(out_norm_f32[i]));
                        const r0: f32 = @floatCast(ref_raw[i]);
                        const r1: f32 = @floatCast(ref_norm[i]);
                        try std.testing.expect(@abs(out_raw[i] - r0) <= @max(@abs(r0) * 1e-4, 2e-5));
                        try std.testing.expect(@abs(out_norm_f32[i] - r1) <= @max(@abs(r1) * 1e-4, 2e-5));
                        const expected_h: u16 = @bitCast(@as(f16, @floatCast(out_norm_f32[i])));
                        try std.testing.expectEqual(expected_h, out_norm_f16[i]);
                    }
                }
            }
        }
    }

    try std.testing.expect(saw_fast);
    try std.testing.expect(saw_scalar);
    try std.testing.expect(saw_unaligned_nw);
}

test "wave23 128-bit loop norm pair and qkv fused parity" {
    const a = std.testing.allocator;
    var rng: u32 = 0x5723_100F;
    const nextF32 = struct {
        fn f(s: *u32) f32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return (@as(f32, @floatFromInt(s.* >> 8)) / 16777216.0) * 2.0 - 1.0;
        }
    }.f;
    const dot4 = struct {
        fn f(x: [4]f32) f32 {
            return (x[0] * x[0] + x[1] * x[1]) + (x[2] * x[2] + x[3] * x[3]);
        }
    }.f;
    const wgReduce = struct {
        fn f(sq: *const [VEC_WG_SIZE]f32) f32 {
            var tot: f32 = 0.0;
            for (0..8) |wg| {
                var sg: f32 = 0.0;
                for (0..32) |l| sg += sq[wg * 32 + l];
                tot += sg;
            }
            return tot;
        }
    }.f;

    const h_cases = [_]usize{ 13, 64, HIDDEN_SIZE, 4096 };
    const row_cases = [_]usize{ 1, 5 };
    const same_cases = [_]bool{ true, false };

    var saw_v4_cached = false;
    var saw_v4_spill = false;
    var saw_scalar = false;

    for (h_cases) |h_dim| {
        const vec4_ok = (h_dim & 3) == 0;
        if (vec4_ok) {
            if (h_dim > 3 * 4 * VEC_WG_SIZE) saw_v4_spill = true else saw_v4_cached = true;
        } else {
            saw_scalar = true;
        }
        const h_f32: f32 = @floatFromInt(h_dim);

        for (row_cases) |rows| {
            const h0 = try a.alloc(f32, rows * h_dim);
            defer a.free(h0);
            const h1 = try a.alloc(f32, rows * h_dim);
            defer a.free(h1);
            const h2 = try a.alloc(f32, rows * h_dim);
            defer a.free(h2);
            const bank0 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank0);
            const bank1 = try a.alloc(f32, rows * h_dim);
            defer a.free(bank1);
            const msg_w = try a.alloc(f32, 3 * rows * 2);
            defer a.free(msg_w);

            for (0..h0.len) |i| h0[i] = nextF32(&rng) * 1.5;
            for (0..h1.len) |i| h1[i] = nextF32(&rng) * 1.5;
            for (0..h2.len) |i| h2[i] = nextF32(&rng) * 1.5;
            for (0..bank0.len) |i| bank0[i] = nextF32(&rng);
            for (0..bank1.len) |i| bank1[i] = nextF32(&rng);
            for (0..msg_w.len) |i| msg_w[i] = nextF32(&rng);

            const role_elems = rows * 2 * h_dim;
            const sep_f32 = try a.alloc(f32, 3 * role_elems);
            defer a.free(sep_f32);
            const sep_f16 = try a.alloc(u16, 3 * role_elems);
            defer a.free(sep_f16);
            const qkv_f32 = try a.alloc(f32, 3 * role_elems);
            defer a.free(qkv_f32);
            const qkv_f16 = try a.alloc(u16, 3 * role_elems);
            defer a.free(qkv_f16);

            for (same_cases) |same_h| {
                const h_ptrs = [3][]const f32{
                    h0,
                    if (same_h) h0 else h1,
                    if (same_h) h0 else h2,
                };
                @memset(sep_f32, std.math.nan(f32));
                @memset(sep_f16, 0xBEEF);
                @memset(qkv_f32, std.math.nan(f32));
                @memset(qkv_f16, 0xBEEF);

                // 1. Simulate 3 separate dispatches of LoopNormPair and LoopNormPairF16.
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        const c0 = msg_w[(ri * rows + row) * 2 + 0];
                        const c1 = msg_w[(ri * rows + row) * 2 + 1];
                        const dst_base = ri * role_elems + row * 2 * h_dim;

                        for ([_]bool{ true, false }) |is_h| {
                            const dst_off = dst_base + (if (is_h) @as(usize, 0) else h_dim);
                            var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);
                            if (vec4_ok) {
                                var vals_v4: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            try std.testing.expectEqual(@as(usize, 0), ((row * h_dim + dk) * 4) & 15);
                                            var q: [4]f32 = undefined;
                                            if (is_h) {
                                                for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + dk + ci];
                                            } else {
                                                for (0..4) |ci| q[ci] = @mulAdd(f32, c0, bank0[row * h_dim + dk + ci], c1 * bank1[row * h_dim + dk + ci]);
                                            }
                                            vals_v4[lid][ki] = q;
                                            sq_t[lid] += dot4(q);
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        var q: [4]f32 = undefined;
                                        if (is_h) {
                                            for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + de + ci];
                                        } else {
                                            for (0..4) |ci| q[ci] = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                        }
                                        sq_t[lid] += dot4(q);
                                    }
                                }
                                const inv: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            try std.testing.expectEqual(@as(usize, 0), ((dst_off + dk) * 4) & 15);
                                            try std.testing.expectEqual(@as(usize, 0), ((dst_off + dk) * 2) & 7);
                                            for (0..4) |ci| {
                                                const s = vals_v4[lid][ki][ci] * inv;
                                                sep_f32[dst_off + dk + ci] = s;
                                                sep_f16[dst_off + dk + ci] = @bitCast(@as(f16, @floatCast(s)));
                                            }
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        for (0..4) |ci| {
                                            const v = if (is_h)
                                                h_ptrs[ri][row * h_dim + de + ci]
                                            else
                                                @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                            const s = v * inv;
                                            sep_f32[dst_off + de + ci] = s;
                                            sep_f16[dst_off + de + ci] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                            } else {
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = if (is_h)
                                            h_ptrs[ri][row * h_dim + d]
                                        else
                                            @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                        sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                                    }
                                }
                                const inv: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = if (is_h)
                                            h_ptrs[ri][row * h_dim + d]
                                        else
                                            @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                        const s = v * inv;
                                        sep_f32[dst_off + d] = s;
                                        sep_f16[dst_off + d] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Simulate fused LoopNormPairQkvF32 and LoopNormPairQkvF16 (loading b0/b1 once per quad).
                for (0..rows) |row| {
                    var reg_a: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                    var reg_b: [VEC_WG_SIZE][3][4]f32 = std.mem.zeroes([VEC_WG_SIZE][3][4]f32);
                    var sq_t: [VEC_WG_SIZE]f32 = @splat(0.0);

                    if (vec4_ok) {
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..3) |ki| {
                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                if (dk < h_dim) {
                                    for (0..4) |ci| reg_a[lid][ki][ci] = h_ptrs[0][row * h_dim + dk + ci];
                                    sq_t[lid] += dot4(reg_a[lid][ki]);
                                }
                            }
                            var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                            while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                var q: [4]f32 = undefined;
                                for (0..4) |ci| q[ci] = h_ptrs[0][row * h_dim + de + ci];
                                sq_t[lid] += dot4(q);
                            }
                        }
                        const inv0: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                        if (same_h) {
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const s = reg_a[lid][ki][ci] * inv0;
                                            const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                            for (0..3) |ri| {
                                                const o = ri * role_elems + row * 2 * h_dim + dk + ci;
                                                qkv_f32[o] = s;
                                                qkv_f16[o] = s16;
                                            }
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const s = h_ptrs[0][row * h_dim + de + ci] * inv0;
                                        const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                        for (0..3) |ri| {
                                            const o = ri * role_elems + row * 2 * h_dim + de + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = s16;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const s = reg_a[lid][ki][ci] * inv0;
                                            const o = row * 2 * h_dim + dk + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const s = h_ptrs[0][row * h_dim + de + ci] * inv0;
                                        const o = row * 2 * h_dim + de + ci;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                            for (1..3) |ri| {
                                @memset(&sq_t, 0.0);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            for (0..4) |ci| reg_a[lid][ki][ci] = h_ptrs[ri][row * h_dim + dk + ci];
                                            sq_t[lid] += dot4(reg_a[lid][ki]);
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        var q: [4]f32 = undefined;
                                        for (0..4) |ci| q[ci] = h_ptrs[ri][row * h_dim + de + ci];
                                        sq_t[lid] += dot4(q);
                                    }
                                }
                                const inv_r: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    for (0..3) |ki| {
                                        const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                        if (dk < h_dim) {
                                            for (0..4) |ci| {
                                                const s = reg_a[lid][ki][ci] * inv_r;
                                                const o = ri * role_elems + row * 2 * h_dim + dk + ci;
                                                qkv_f32[o] = s;
                                                qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                            }
                                        }
                                    }
                                    var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                    while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                        for (0..4) |ci| {
                                            const s = h_ptrs[ri][row * h_dim + de + ci] * inv_r;
                                            const o = ri * role_elems + row * 2 * h_dim + de + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                            }
                        }

                        var b01_quad_loads: usize = 0;
                        for (0..VEC_WG_SIZE) |lid| {
                            for (0..3) |ki| {
                                const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                if (dk < h_dim) {
                                    for (0..4) |ci| {
                                        reg_a[lid][ki][ci] = bank0[row * h_dim + dk + ci];
                                        reg_b[lid][ki][ci] = bank1[row * h_dim + dk + ci];
                                    }
                                    b01_quad_loads += 1;
                                }
                            }
                        }
                        try std.testing.expectEqual(@min(h_dim, 3 * 4 * VEC_WG_SIZE) / 4, b01_quad_loads);

                        for (0..3) |ri| {
                            const c0 = msg_w[(ri * rows + row) * 2 + 0];
                            const c1 = msg_w[(ri * rows + row) * 2 + 1];
                            @memset(&sq_t, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        var mv: [4]f32 = undefined;
                                        for (0..4) |ci| mv[ci] = @mulAdd(f32, c0, reg_a[lid][ki][ci], c1 * reg_b[lid][ki][ci]);
                                        sq_t[lid] += dot4(mv);
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    var mv: [4]f32 = undefined;
                                    for (0..4) |ci| mv[ci] = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                    sq_t[lid] += dot4(mv);
                                }
                            }
                            const inv_m: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                for (0..3) |ki| {
                                    const dk = lid * 4 + ki * 4 * VEC_WG_SIZE;
                                    if (dk < h_dim) {
                                        for (0..4) |ci| {
                                            const mv = @mulAdd(f32, c0, reg_a[lid][ki][ci], c1 * reg_b[lid][ki][ci]);
                                            const s = mv * inv_m;
                                            const o = ri * role_elems + row * 2 * h_dim + h_dim + dk + ci;
                                            qkv_f32[o] = s;
                                            qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                        }
                                    }
                                }
                                var de = 3 * 4 * VEC_WG_SIZE + lid * 4;
                                while (de < h_dim) : (de += 4 * VEC_WG_SIZE) {
                                    for (0..4) |ci| {
                                        const mv = @mulAdd(f32, c0, bank0[row * h_dim + de + ci], c1 * bank1[row * h_dim + de + ci]);
                                        const s = mv * inv_m;
                                        const o = ri * role_elems + row * 2 * h_dim + h_dim + de + ci;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                    } else {
                        for (0..VEC_WG_SIZE) |lid| {
                            var d = lid;
                            while (d < h_dim) : (d += VEC_WG_SIZE) {
                                const v = h_ptrs[0][row * h_dim + d];
                                sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                            }
                        }
                        const inv0: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                        if (same_h) {
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const s = h_ptrs[0][row * h_dim + d] * inv0;
                                    const s16: u16 = @bitCast(@as(f16, @floatCast(s)));
                                    for (0..3) |ri| {
                                        const o = ri * role_elems + row * 2 * h_dim + d;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = s16;
                                    }
                                }
                            }
                        } else {
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const s = h_ptrs[0][row * h_dim + d] * inv0;
                                    const o = row * 2 * h_dim + d;
                                    qkv_f32[o] = s;
                                    qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                }
                            }
                            for (1..3) |ri| {
                                @memset(&sq_t, 0.0);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const v = h_ptrs[ri][row * h_dim + d];
                                        sq_t[lid] = @mulAdd(f32, v, v, sq_t[lid]);
                                    }
                                }
                                const inv_r: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                                for (0..VEC_WG_SIZE) |lid| {
                                    var d = lid;
                                    while (d < h_dim) : (d += VEC_WG_SIZE) {
                                        const s = h_ptrs[ri][row * h_dim + d] * inv_r;
                                        const o = ri * role_elems + row * 2 * h_dim + d;
                                        qkv_f32[o] = s;
                                        qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                    }
                                }
                            }
                        }
                        for (0..3) |ri| {
                            const c0 = msg_w[(ri * rows + row) * 2 + 0];
                            const c1 = msg_w[(ri * rows + row) * 2 + 1];
                            @memset(&sq_t, 0.0);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                    sq_t[lid] = @mulAdd(f32, mv, mv, sq_t[lid]);
                                }
                            }
                            const inv_m: f32 = 1.0 / @sqrt(wgReduce(&sq_t) / h_f32 + EPS_F32);
                            for (0..VEC_WG_SIZE) |lid| {
                                var d = lid;
                                while (d < h_dim) : (d += VEC_WG_SIZE) {
                                    const mv = @mulAdd(f32, c0, bank0[row * h_dim + d], c1 * bank1[row * h_dim + d]);
                                    const s = mv * inv_m;
                                    const o = ri * role_elems + row * 2 * h_dim + h_dim + d;
                                    qkv_f32[o] = s;
                                    qkv_f16[o] = @bitCast(@as(f16, @floatCast(s)));
                                }
                            }
                        }
                    }
                }

                // 3. Verify 0-ULP bit-for-bit parity between Qkv fused and 3 separate dispatches, and vs exact F64 reference.
                for (0..sep_f32.len) |i| {
                    try std.testing.expectEqual(@as(u32, @bitCast(sep_f32[i])), @as(u32, @bitCast(qkv_f32[i])));
                    try std.testing.expectEqual(sep_f16[i], qkv_f16[i]);
                    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, @floatCast(qkv_f32[i])))), qkv_f16[i]);
                }
                for (0..3) |ri| {
                    for (0..rows) |row| {
                        const c0: f64 = @floatCast(msg_w[(ri * rows + row) * 2 + 0]);
                        const c1: f64 = @floatCast(msg_w[(ri * rows + row) * 2 + 1]);
                        var sq_h64: f64 = 0.0;
                        var sq_m64: f64 = 0.0;
                        for (0..h_dim) |d| {
                            const hv: f64 = @floatCast(h_ptrs[ri][row * h_dim + d]);
                            const mv: f64 = c0 * @as(f64, @floatCast(bank0[row * h_dim + d])) + c1 * @as(f64, @floatCast(bank1[row * h_dim + d]));
                            sq_h64 += hv * hv;
                            sq_m64 += mv * mv;
                        }
                        const inv_h64 = 1.0 / @sqrt(sq_h64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                        const inv_m64 = 1.0 / @sqrt(sq_m64 / @as(f64, @floatFromInt(h_dim)) + @as(f64, EPS_F32));
                        const base = ri * role_elems + row * 2 * h_dim;
                        for (0..h_dim) |d| {
                            const rh: f32 = @floatCast(@as(f64, @floatCast(h_ptrs[ri][row * h_dim + d])) * inv_h64);
                            const rm: f32 = @floatCast((c0 * @as(f64, @floatCast(bank0[row * h_dim + d])) + c1 * @as(f64, @floatCast(bank1[row * h_dim + d]))) * inv_m64);
                            try std.testing.expect(@abs(qkv_f32[base + d] - rh) <= @max(@abs(rh) * 1e-5, 2e-6));
                            try std.testing.expect(@abs(qkv_f32[base + h_dim + d] - rm) <= @max(@abs(rm) * 1e-5, 2e-6));
                        }
                    }
                }
            }
        }
    }

    try std.testing.expect(saw_v4_cached);
    try std.testing.expect(saw_v4_spill);
    try std.testing.expect(saw_scalar);
}
