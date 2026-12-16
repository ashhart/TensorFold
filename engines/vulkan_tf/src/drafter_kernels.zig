//! DFlash2 drafter kernels as SPIR-V: BF16 rows, tap gathers, dynamic conv, and the QK norm, RoPE and store.
const drafter = @import("drafter.zig");
const std = @import("std");
const Builder = drafter.Builder;
const emitWgMax = drafter.emitWgMax;
const emitWgSum = drafter.emitWgSum;
const loadParamF32 = drafter.loadParamF32;
const loadParamU32 = drafter.loadParamU32;

/// buildDflashQkRopeStore stages a head in 256 floats; the block attention gives each of 4 waves a 256-float row.
pub const max_head_dim = 256;

pub fn checkGeometry(c: drafter.DFlashConfig, has_dyn_conv: bool) error{UnsupportedDrafterGeometry}!void {
    if (c.head_dim == 0 or c.head_dim > max_head_dim) return error.UnsupportedDrafterGeometry;
    if (c.num_kv_heads == 0 or c.num_heads % c.num_kv_heads != 0) return error.UnsupportedDrafterGeometry;
    if (has_dyn_conv and (c.conv_group == 0 or c.hidden_size % c.conv_group != 0)) return error.UnsupportedDrafterGeometry;
}

pub fn buildDflashBf16RowToF16Safe(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_max = b.declareWorkgroupArray(tf32, 64);

    const src_bf16 = b.loadSlot(0);
    const dst_f16 = b.loadSlot(1);
    const rows = b.loadSlotU32Lo(2);
    const width = b.loadSlotU32Hi(2);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const max_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(i, width));
    const xv = b.loadBf16AsF32(b.addr2D(src_bf16, row, width, i, 1));
    b.storeVar(max_v, b.fMax(b.loadVar(max_v, tf32), b.fAbs(xv)));
    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const row_max = emitWgMax(&b, b.loadVar(max_v, tf32), 256, lid, shared_max);
    const cap = b.constF32(16384.0);
    const scale = b.select(tf32, b.fGt(row_max, cap), b.fdiv(cap, row_max), b.constF32(1.0));

    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const j = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(j, width));
    const x2 = b.loadBf16AsF32(b.addr2D(src_bf16, row, width, j, 1));
    const safe_v = b.fClamp(b.fmul(x2, scale), b.constF32(-65504.0), b.constF32(65504.0));
    b.storeF32AsF16(b.addr2D(dst_f16, row, width, j, 1), safe_v);
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

pub fn buildDflashGatherTaps(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const src_tap = b.loadSlot(0);
    const rows_u32 = b.loadSlot(1);
    const ring_bf16 = b.loadSlot(2);
    const params = b.loadSlot(3);

    const count = loadParamU32(&b, params, 0);
    const hidden = loadParamU32(&b, params, 4);
    const num_taps = loadParamU32(&b, params, 8);
    const tap_idx = loadParamU32(&b, params, 12);
    const ring_start = loadParamU32(&b, params, 16);
    const window = loadParamU32(&b, params, 20);

    const d = b.globalIdX();
    const k = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, hidden), b.uGe(k, count)));
    b.ret();
    b.ifEnd(oob);

    const src_row = b.loadU32(b.addrU32(rows_u32, k));
    const val = b.loadF32(b.addr2D(src_tap, src_row, hidden, d, 2));
    const slot = b.umod32(b.uadd(ring_start, k), window);
    const tap_stride = b.umul(num_taps, hidden);
    const dst_col = b.uadd(b.umul(tap_idx, hidden), d);
    b.storeF32AsBf16(b.addr2D(ring_bf16, slot, tap_stride, dst_col, 1), val);

    return try b.finish();
}

pub fn buildDflashDynConv(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const dyn_addr = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const out_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const rows = loadParamU32(&b, params, 0);
    const width = loadParamU32(&b, params, 4);
    const conv_group = loadParamU32(&b, params, 8);
    const block = loadParamU32(&b, params, 12);
    const branch = loadParamU32(&b, params, 16);

    const col = b.globalIdX();
    const row = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col, width), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    const n_cg = b.udiv32(width, conv_group);
    const dyn_stride = b.shl32(n_cg, b.constU32(2));
    const cg = b.udiv32(col, conv_group);
    const b2 = b.shl32(branch, b.constU32(1));
    const b2p1 = b.uadd(b2, b.constU32(1));

    const bk0 = b.loadBf16AsF32(b.addr2D(base_k, b2, width, col, 1));
    const bk1 = b.loadBf16AsF32(b.addr2D(base_k, b2p1, width, col, 1));
    const d0 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2, n_cg), cg), 2));
    const d1 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2p1, n_cg), cg), 2));

    const x_cur = b.loadF32(b.addr2D(x_addr, row, width, col, 2));
    const has_prev = b.iNotEqual(b.umod32(row, block), b.constU32(0));
    const prev_v = b.declVarInit(tf32, b.constF32(0.0));
    const if_p = b.ifBegin(has_prev);
    b.storeVar(prev_v, b.loadF32(b.addr2D(x_addr, b.usub(row, b.constU32(1)), width, col, 2)));
    b.ifEnd(if_p);

    const w0 = b.fadd(bk0, d0);
    const w1 = b.fadd(bk1, d1);
    const y = b.fma(w0, x_cur, b.fmul(w1, b.loadVar(prev_v, tf32)));
    b.storeF32(b.addr2D(out_addr, row, width, col, 2), y);

    return try b.finish();
}

pub fn buildDflashDynConvAddRms(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_sq = b.declareWorkgroupArray(tf32, 64);

    const x_addr = b.loadSlot(0);
    const dyn_addr = b.loadSlot(1);
    const base_k = b.loadSlot(2);
    const h_addr = b.loadSlot(3);
    const norm_w = b.loadSlot(4);
    const normed_addr = b.loadSlot(5);
    const params = b.loadSlot(6);

    const rows = loadParamU32(&b, params, 0);
    const width = loadParamU32(&b, params, 4);
    const conv_group = loadParamU32(&b, params, 8);
    const block = loadParamU32(&b, params, 12);
    const branch = loadParamU32(&b, params, 16);
    const eps = loadParamF32(&b, params, 20);

    const row = b.workgroupIdX();
    const lid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const n_cg = b.udiv32(width, conv_group);
    const dyn_stride = b.shl32(n_cg, b.constU32(2));
    const b2 = b.shl32(branch, b.constU32(1));
    const b2p1 = b.uadd(b2, b.constU32(1));
    const has_prev = b.iNotEqual(b.umod32(row, block), b.constU32(0));
    const prev_row = b.select(tu32, has_prev, b.usub(row, b.constU32(1)), b.constU32(0));

    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const i_v = b.declVarInit(tu32, lid);
    const lp1 = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp1, b.uLt(i, width));

    const cg = b.udiv32(i, conv_group);
    const bk0 = b.loadBf16AsF32(b.addr2D(base_k, b2, width, i, 1));
    const bk1 = b.loadBf16AsF32(b.addr2D(base_k, b2p1, width, i, 1));
    const d0 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2, n_cg), cg), 2));
    const d1 = b.loadF32(b.addr2D(dyn_addr, row, dyn_stride, b.uadd(b.umul(b2p1, n_cg), cg), 2));
    const x_cur = b.loadF32(b.addr2D(x_addr, row, width, i, 2));
    const x_prv = b.select(tf32, has_prev, b.loadF32(b.addr2D(x_addr, prev_row, width, i, 2)), b.constF32(0.0));
    const c_val = b.fma(b.fadd(bk0, d0), x_cur, b.fmul(b.fadd(bk1, d1), x_prv));

    const h_ptr = b.addr2D(h_addr, row, width, i, 2);
    const hv = b.fadd(b.loadF32(h_ptr), c_val);
    b.storeF32(h_ptr, hv);
    b.storeVar(sq_v, b.fma(hv, hv, b.loadVar(sq_v, tf32)));

    b.loopContinue(lp1);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp1);

    const total_sq = emitWgSum(&b, b.loadVar(sq_v, tf32), 256, lid, shared_sq);
    const inv = b.inverseSqrt(b.fadd(b.fdiv(total_sq, b.uToF(tf32, width)), eps));

    b.storeVar(i_v, lid);
    const lp2 = b.loopBegin();
    const j = b.loadVar(i_v, tu32);
    b.loopCond(lp2, b.uLt(j, width));
    const hv2 = b.loadF32(b.addr2D(h_addr, row, width, j, 2));
    const nw = b.loadBf16AsF32(b.addrU16(norm_w, j));
    b.storeF32(b.addr2D(normed_addr, row, width, j, 2), b.fmul(b.fmul(hv2, inv), nw));
    b.loopContinue(lp2);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(256)));
    b.loopEnd(lp2);

    return try b.finish();
}

pub fn buildDflashQkRopeStore(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 64, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_vec = b.declareWorkgroupArray(tf32, 256);
    const shared_sq = b.declareWorkgroupArray(tf32, 16);

    const q_in = b.loadSlot(0);
    const k_in = b.loadSlot(1);
    const v_in = b.loadSlot(2);
    const q_norm = b.loadSlot(3);
    const k_norm = b.loadSlot(4);
    const inv_freq = b.loadSlot(5);
    const q_out = b.loadSlot(6);
    const k_out = b.loadSlot(7);
    const v_out = b.loadSlot(8);
    const params = b.loadSlot(9);

    const rows = loadParamU32(&b, params, 0);
    const num_heads = loadParamU32(&b, params, 4);
    const num_kv_heads = loadParamU32(&b, params, 8);
    const head_dim = loadParamU32(&b, params, 12);
    const is_ctx = loadParamU32(&b, params, 16);
    const base_pos = loadParamU32(&b, params, 20);
    const window = loadParamU32(&b, params, 24);
    const has_q_norm = loadParamU32(&b, params, 28);
    const has_k_norm = loadParamU32(&b, params, 32);
    const eps = loadParamF32(&b, params, 36);

    const idx = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lid = b.localIdX();
    const ctx_mode = b.iNotEqual(is_ctx, b.constU32(0));
    const max_x = b.select(tu32, ctx_mode, num_kv_heads, b.uadd(num_heads, num_kv_heads));
    const oob = b.ifBegin(b.logicalOr(b.uGe(row, rows), b.uGe(idx, max_x)));
    b.ret();
    b.ifEnd(oob);

    const half_d = b.shr32(head_dim, b.constU32(1));
    const pos_f = b.uToF(tf32, b.uadd(base_pos, row));
    const is_q = b.logicalAnd(b.logicalNot(ctx_mode), b.uLt(idx, num_heads));

    const d_v = b.declVar(tu32);
    const sq_v = b.declVar(tf32);

    var if_q = b.ifBegin(is_q);
    const q_src = b.addU64(q_in, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), idx)), b.u32ToU64(head_dim)), 2));
    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp_ql = b.loopBegin();
    const dq = b.loadVar(d_v, tu32);
    b.loopCond(lp_ql, b.uLt(dq, head_dim));
    const qv = b.loadF32(b.addrF32(q_src, dq));
    b.storeWorkgroup(shared_vec, dq, qv);
    b.storeVar(sq_v, b.fma(qv, qv, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_ql);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_ql);

    const if_qn = b.ifBegin(b.iNotEqual(has_q_norm, b.constU32(0)));
    const q_tot = emitWgSum(&b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const q_inv = b.inverseSqrt(b.fadd(b.fdiv(q_tot, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_qnm = b.loopBegin();
    const dqn = b.loadVar(d_v, tu32);
    b.loopCond(lp_qnm, b.uLt(dqn, head_dim));
    const qnw = b.loadBf16AsF32(b.addrU16(q_norm, dqn));
    b.storeWorkgroup(shared_vec, dqn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dqn), q_inv), qnw));
    b.loopContinue(lp_qnm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_qnm);
    b.ifEnd(if_qn);
    b.workgroupBarrier();

    const q_dst = b.addU64(q_out, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_heads), idx)), b.u32ToU64(head_dim)), 2));
    b.storeVar(d_v, lid);
    const lp_qr = b.loopBegin();
    const dqr = b.loadVar(d_v, tu32);
    b.loopCond(lp_qr, b.uLt(dqr, half_d));
    const ang = b.fmul(pos_f, b.loadF32(b.addrF32(inv_freq, dqr)));
    const cs = b.cos(ang);
    const sn = b.sin(ang);
    const v0 = b.loadWorkgroup(shared_vec, dqr);
    const v1 = b.loadWorkgroup(shared_vec, b.uadd(dqr, half_d));
    b.storeF32(b.addrF32(q_dst, dqr), b.fsub(b.fmul(v0, cs), b.fmul(v1, sn)));
    b.storeF32(b.addrF32(q_dst, b.uadd(dqr, half_d)), b.fadd(b.fmul(v1, cs), b.fmul(v0, sn)));
    b.loopContinue(lp_qr);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_qr);

    b.elseBegin(&if_q);

    const kh = b.select(tu32, ctx_mode, idx, b.usub(idx, num_heads));
    const kv_in_idx = b.mulU64(b.u32ToU64(b.uadd(b.umul(row, num_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_src = b.addU64(k_in, b.shlU64(kv_in_idx, 2));
    const v_src = b.addU64(v_in, b.shlU64(kv_in_idx, 2));

    b.storeVar(sq_v, b.constF32(0.0));
    b.storeVar(d_v, lid);
    const lp_kl = b.loopBegin();
    const dk = b.loadVar(d_v, tu32);
    b.loopCond(lp_kl, b.uLt(dk, head_dim));
    const kv = b.loadF32(b.addrF32(k_src, dk));
    b.storeWorkgroup(shared_vec, dk, kv);
    b.storeVar(sq_v, b.fma(kv, kv, b.loadVar(sq_v, tf32)));
    b.loopContinue(lp_kl);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_kl);

    const if_kn = b.ifBegin(b.iNotEqual(has_k_norm, b.constU32(0)));
    const k_tot = emitWgSum(&b, b.loadVar(sq_v, tf32), 64, lid, shared_sq);
    const k_inv = b.inverseSqrt(b.fadd(b.fdiv(k_tot, b.uToF(tf32, head_dim)), eps));
    b.storeVar(d_v, lid);
    const lp_knm = b.loopBegin();
    const dkn = b.loadVar(d_v, tu32);
    b.loopCond(lp_knm, b.uLt(dkn, head_dim));
    const knw = b.loadBf16AsF32(b.addrU16(k_norm, dkn));
    b.storeWorkgroup(shared_vec, dkn, b.fmul(b.fmul(b.loadWorkgroup(shared_vec, dkn), k_inv), knw));
    b.loopContinue(lp_knm);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_knm);
    b.ifEnd(if_kn);
    b.workgroupBarrier();

    const dst_slot = b.select(tu32, ctx_mode, b.umod32(b.uadd(base_pos, row), window), row);
    const dst_elem = b.mulU64(b.u32ToU64(b.uadd(b.umul(dst_slot, num_kv_heads), kh)), b.u32ToU64(head_dim));
    const k_dst = b.addU64(k_out, b.shlU64(dst_elem, 1));
    const v_dst = b.addU64(v_out, b.shlU64(dst_elem, 1));

    b.storeVar(d_v, lid);
    const lp_kr = b.loopBegin();
    const dkr = b.loadVar(d_v, tu32);
    b.loopCond(lp_kr, b.uLt(dkr, half_d));
    const kang = b.fmul(pos_f, b.loadF32(b.addrF32(inv_freq, dkr)));
    const kcs = b.cos(kang);
    const ksn = b.sin(kang);
    const k0 = b.loadWorkgroup(shared_vec, dkr);
    const k1 = b.loadWorkgroup(shared_vec, b.uadd(dkr, half_d));
    b.storeF32AsBf16(b.addrU16(k_dst, dkr), b.fsub(b.fmul(k0, kcs), b.fmul(k1, ksn)));
    b.storeF32AsBf16(b.addrU16(k_dst, b.uadd(dkr, half_d)), b.fadd(b.fmul(k1, kcs), b.fmul(k0, ksn)));
    b.loopContinue(lp_kr);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_kr);

    b.storeVar(d_v, lid);
    const lp_vc = b.loopBegin();
    const dvc = b.loadVar(d_v, tu32);
    b.loopCond(lp_vc, b.uLt(dvc, head_dim));
    b.storeF32AsBf16(b.addrU16(v_dst, dvc), b.loadF32(b.addrF32(v_src, dvc)));
    b.loopContinue(lp_vc);
    b.storeVar(d_v, b.uadd(b.loadVar(d_v, tu32), b.constU32(64)));
    b.loopEnd(lp_vc);

    b.ifEnd(if_q);
    return try b.finish();
}

test "DFlash drafter heads past the 256-float stages, uneven KV groups or untiled conv groups refuse before drafting" {
    const t = std.testing;
    const bad = error.UnsupportedDrafterGeometry;
    try checkGeometry(.{}, true);
    try checkGeometry(.{ .head_dim = 256 }, true);
    try checkGeometry(.{ .conv_group = 24 }, false);
    try t.expectError(bad, checkGeometry(.{ .num_heads = 16, .num_kv_heads = 4, .head_dim = 5120 / 16 }, false));
    try t.expectError(bad, checkGeometry(.{ .head_dim = 0 }, false));
    try t.expectError(bad, checkGeometry(.{ .num_kv_heads = 6 }, false));
    try t.expectError(bad, checkGeometry(.{ .num_kv_heads = 0 }, false));
    try t.expectError(bad, checkGeometry(.{ .conv_group = 0 }, true));
    try t.expectError(bad, checkGeometry(.{ .conv_group = 24 }, true));
}
