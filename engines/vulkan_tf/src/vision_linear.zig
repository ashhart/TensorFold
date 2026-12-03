//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const Builder = owner.Builder;
const loadParamU32 = owner.loadParamU32;
const emitWave32Sum = owner.emitWave32Sum;
const emitGeluTanh = owner.emitGeluTanh;
const emitGeluExact = owner.emitGeluExact;

pub fn buildVitLinearAct(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 4, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();

    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const bias_addr = b.loadSlot(2);
    const y_addr = b.loadSlot(3);
    const params = b.loadSlot(4);

    const rows = loadParamU32(&b, params, 0);
    const n_dim = loadParamU32(&b, params, 4);
    const k_dim = loadParamU32(&b, params, 8);
    const has_bias = loadParamU32(&b, params, 12);
    const act = loadParamU32(&b, params, 16);
    const add_res = loadParamU32(&b, params, 20);

    const lane = b.localIdX();
    const wy = b.localIdY();
    const col = b.uadd(b.shl32(b.workgroupIdX(), b.constU32(2)), wy);
    const m0 = b.shl32(b.workgroupIdY(), b.constU32(2));

    const oob = b.ifBegin(b.logicalOr(b.uGe(col, n_dim), b.uGe(m0, rows)));
    b.ret();
    b.ifEnd(oob);

    const nc = b.uMin(tu32, b.constU32(4), b.usub(rows, m0));
    const k64 = b.u32ToU64(k_dim);
    const w_row = b.addU64(w_addr, b.shlU64(b.mulU64(b.u32ToU64(col), k64), 1));

    var x_rows: [4]u32 = undefined;
    var acc_vars: [4]u32 = undefined;
    inline for (0..4) |ri| {
        const r_clamped = b.uadd(m0, b.uMin(tu32, b.constU32(@intCast(ri)), b.usub(nc, b.constU32(1))));
        x_rows[ri] = b.addU64(x_addr, b.shlU64(b.mulU64(b.u32ToU64(r_clamped), k64), 2));
        acc_vars[ri] = b.declVarInit(tf32, b.constF32(0.0));
    }

    const k_v = b.declVarInit(tu32, lane);
    const lp_k = b.loopBegin();
    const k = b.loadVar(k_v, tu32);
    b.loopCond(lp_k, b.uLt(k, k_dim));
    const wv = b.loadBf16AsF32(b.addrU16(w_row, k));
    inline for (0..4) |ri| {
        const xv = b.loadF32(b.addrF32(x_rows[ri], k));
        b.storeVar(acc_vars[ri], b.fma(wv, xv, b.loadVar(acc_vars[ri], tf32)));
    }
    b.loopContinue(lp_k);
    b.storeVar(k_v, b.uadd(b.loadVar(k_v, tu32), b.constU32(32)));
    b.loopEnd(lp_k);

    var sums: [4]u32 = undefined;
    inline for (0..4) |ri| {
        sums[ri] = emitWave32Sum(&b, b.loadVar(acc_vars[ri], tf32));
    }

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const bval = b.select(tf32, b.iNotEqual(has_bias, b.constU32(0)), b.loadBf16AsF32(b.addrU16(bias_addr, col)), b.constF32(0.0));
    const is_act1 = b.iEqual(act, b.constU32(1));
    const is_act2 = b.iEqual(act, b.constU32(2));
    const do_res = b.iNotEqual(add_res, b.constU32(0));
    const n64 = b.u32ToU64(n_dim);
    const col64 = b.u32ToU64(col);

    inline for (0..4) |ri| {
        const if_r = b.ifBegin(b.uLt(b.constU32(@intCast(ri)), nc));
        const base_v = b.fadd(sums[ri], bval);
        const val_v = b.declVarInit(tf32, base_v);
        var if_a1 = b.ifBegin(is_act1);
        b.storeVar(val_v, emitGeluTanh(&b, base_v));
        b.elseBegin(&if_a1);
        const if_a2 = b.ifBegin(is_act2);
        b.storeVar(val_v, emitGeluExact(&b, base_v));
        b.ifEnd(if_a2);
        b.ifEnd(if_a1);

        const row_idx = b.uadd(m0, b.constU32(@intCast(ri)));
        const y_off = b.shlU64(b.addU64(b.mulU64(b.u32ToU64(row_idx), n64), col64), 2);
        const y_ptr = b.addU64(y_addr, y_off);
        const out_v = b.declVarInit(tf32, b.loadVar(val_v, tf32));
        const if_res = b.ifBegin(do_res);
        b.storeVar(out_v, b.fadd(b.loadF32(y_ptr), b.loadVar(out_v, tf32)));
        b.ifEnd(if_res);
        b.storeF32(y_ptr, b.loadVar(out_v, tf32));
        b.ifEnd(if_r);
    }
    b.ifEnd(if_l0);

    return try b.finish();
}

// Slots: 0=dst_f32, 1=src_bf16, 2=pack(count, 0). Grid: (ceil(count/256), 1, 1).
pub fn buildVitAddBf16(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const dst = b.loadSlot(0);
    const src = b.loadSlot(1);
    const count = b.loadSlotU32Lo(2);
    const gid = b.globalIdX();

    const oob = b.ifBegin(b.uGe(gid, count));
    b.ret();
    b.ifEnd(oob);

    const dptr = b.addrF32(dst, gid);
    const v = b.fadd(b.loadF32(dptr), b.loadBf16AsF32(b.addrU16(src, gid)));
    b.storeF32(dptr, v);

    return try b.finish();
}

// Slots: 0=qkv_f32, 1=cos_f32, 2=sin_f32, 3=pack(seq_len, num_heads), 4=pack(head_dim, 0). Grid: (num_heads, seq_len, 1).
pub fn buildVitApplyRopeQk(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const qkv = b.loadSlot(0);
    const cos_tbl = b.loadSlot(1);
    const sin_tbl = b.loadSlot(2);
    const seq_len = b.loadSlotU32Lo(3);
    const num_heads = b.loadSlotU32Hi(3);
    const head_dim = b.loadSlotU32Lo(4);

    const head = b.workgroupIdX();
    const row = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.uGe(head, num_heads), b.uGe(row, seq_len)));
    b.ret();
    b.ifEnd(oob);

    const dim = b.umul(num_heads, head_dim);
    const half_d = b.shr32(head_dim, b.constU32(1));
    const stride3 = b.umul(b.constU32(3), dim);
    const row_base = b.addU64(qkv, b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(stride3)), 2));
    const q_ptr = b.addrF32(row_base, b.umul(head, head_dim));
    const k_ptr = b.addrF32(q_ptr, dim);
    const cs_off = b.shlU64(b.mulU64(b.u32ToU64(row), b.u32ToU64(half_d)), 2);
    const c_ptr = b.addU64(cos_tbl, cs_off);
    const s_ptr = b.addU64(sin_tbl, cs_off);

    const i_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const i = b.loadVar(i_v, tu32);
    b.loopCond(lp, b.uLt(i, half_d));

    const c = b.loadF32(b.addrF32(c_ptr, i));
    const s = b.loadF32(b.addrF32(s_ptr, i));
    const ih = b.uadd(i, half_d);

    const q0 = b.loadF32(b.addrF32(q_ptr, i));
    const q1 = b.loadF32(b.addrF32(q_ptr, ih));
    b.storeF32(b.addrF32(q_ptr, i), b.fsub(b.fmul(q0, c), b.fmul(q1, s)));
    b.storeF32(b.addrF32(q_ptr, ih), b.fadd(b.fmul(q1, c), b.fmul(q0, s)));

    const k0 = b.loadF32(b.addrF32(k_ptr, i));
    const k1 = b.loadF32(b.addrF32(k_ptr, ih));
    b.storeF32(b.addrF32(k_ptr, i), b.fsub(b.fmul(k0, c), b.fmul(k1, s)));
    b.storeF32(b.addrF32(k_ptr, ih), b.fadd(b.fmul(k1, c), b.fmul(k0, s)));

    b.loopContinue(lp);
    b.storeVar(i_v, b.uadd(b.loadVar(i_v, tu32), b.constU32(32)));
    b.loopEnd(lp);

    return try b.finish();
}

// Slots: 0=qkv_f32, 1=out_f32, 2=VitAttnParams*. Grid: (num_heads, seq_len, 1).
