//! Pure-Zig SPIR-V 1.5 quantized Day-0 kernels: MLX-affine (2/3/4/6/8b), GGUF Q4_K, and GGUF Q8_0.
const std = @import("std");
const admit = @import("day0_admit.zig");
const dsb = @import("day0_spv_builder.zig");
const Builder = dsb.Builder;
const FloatDType = dsb.FloatDType;
const Day0Genome = dsb.Day0Genome;

/// Extracts one unsigned quantized code from a 32-bit word for MLX affine 2/4/8-bit packing.
fn extractMlxCodeF32(b: *Builder, word: u32, idx_in_word: u32, bits: u8) u32 {
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    const bit_off = b.umul(idx_in_word, b.constU32(bits));
    const q = b.and32(b.shr32(word, bit_off), b.constU32(mask));
    return b.uToF(b.typeF32(), q);
}

/// Extracts one 3-bit or 6-bit code from a 3-word (96-bit) MLX affine packed block.
fn extractMlx3WordCodeF32(b: *Builder, w0: u32, w1: u32, w2: u32, elem_in_blk: u32, bits: u8) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    const bit_pos = b.umul(elem_in_blk, b.constU32(bits));
    const wi = b.shr32(bit_pos, b.constU32(5));
    const bi = b.and32(bit_pos, b.constU32(31));
    const lo_w = b.select(tu32, b.iEqual(wi, b.constU32(0)), w0, b.select(tu32, b.iEqual(wi, b.constU32(1)), w1, w2));
    const hi_w = b.select(tu32, b.iEqual(wi, b.constU32(0)), w1, w2);
    const shifted_lo = b.shr32(lo_w, bi);
    const rem_bits = b.usub(b.constU32(32), bi);
    const need_hi = b.uLt(rem_bits, b.constU32(bits));
    const safe_sh = b.select(tu32, need_hi, rem_bits, b.constU32(0));
    const combined = b.select(tu32, need_hi, b.or32(shifted_lo, b.shl32(hi_w, safe_sh)), shifted_lo);
    return b.uToF(tf32, b.and32(combined, b.constU32(mask)));
}

/// Emits MLX-affine quantized GEMV (`day0_qmv`) for bits in {2,3,4,6,8} and group in {32,64,128}.
pub fn buildQmvMlx(a: std.mem.Allocator, bits: u8, group: u16, dtype: FloatDType, g: Day0Genome) ![]u32 {
    if (bits != 2 and bits != 3 and bits != 4 and bits != 6 and bits != 8) return error.InvalidQuantBits;
    if (group != 32 and group != 64 and group != 128) return error.InvalidQuantGroup;

    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);
    const rows_per_sg: u32 = @max(@as(u32, 1), @min(@as(u32, 4), g.rowsPerSubgroup()));
    const group_shift: u32 = @ctz(@as(u32, group));

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const scales_addr = b.loadSlot(2);
    const biases_addr = b.loadSlot(3);
    const bias_addr = b.loadSlot(4);
    const y_addr = b.loadSlot(5);
    const n_dim = b.loadSlotU32Lo(6);
    const k_dim = b.loadSlotU32Hi(6);
    const has_bias = b.loadSlotU32Lo(7);

    const lid = b.localIdX();
    const sg_id = b.udiv32(lid, b.constU32(sg_sz));
    const lane = b.umod32(lid, b.constU32(sg_sz));

    const lds_x: u32 = if (g.lds_tile > 0) b.declareWorkgroupArray(tf32, g.lds_tile) else 0;
    if (g.lds_tile > 0) {
        const k_sh = b.uMin(tu32, k_dim, b.constU32(g.lds_tile));
        const iv = b.declVarInit(tu32, lid);
        const lp_sh = b.loopBegin();
        const ic = b.loadVar(iv, tu32);
        b.loopCond(lp_sh, b.uLt(ic, k_sh));
        b.storeWorkgroup(lds_x, ic, dsb.loadFloatElem(&b, dtype, x_addr, ic));
        b.loopContinue(lp_sh);
        b.storeVar(iv, b.uadd(b.loadVar(iv, tu32), b.constU32(wg_x)));
        b.loopEnd(lp_sh);
        b.workgroupBarrier();
    }

    const base_row = b.umul(b.uadd(b.umul(b.workgroupIdX(), b.constU32(sgs_per_wg)), sg_id), b.constU32(rows_per_sg));
    const oob = b.ifBegin(b.uGe(base_row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const words_per_row = b.shr32(b.umul(k_dim, b.constU32(bits)), b.constU32(5));
    const groups_per_row = b.shr32(k_dim, b.constU32(group_shift));
    const last_row = b.usub(n_dim, b.constU32(1));
    const is_3word = (bits == 3 or bits == 6);
    const epb: u32 = switch (bits) {
        2 => 16,
        3 => 32,
        4 => 8,
        6 => 16,
        8 => 4,
        else => 8,
    };

    for (0..rows_per_sg) |ri| {
        const row = b.uMin(tu32, b.uadd(base_row, b.constU32(@intCast(ri))), last_row);
        const w_row = b.addr2D(w_addr, row, words_per_row, b.constU32(0), 2);
        const s_row = b.addr2D(scales_addr, row, groups_per_row, b.constU32(0), dtype.byteShift());
        const b_row = b.addr2D(biases_addr, row, groups_per_row, b.constU32(0), dtype.byteShift());

        const acc_v = b.declVarInit(tf32, b.constF32(0.0));
        const bv = b.declVarInit(tu32, lane);
        const n_blocks = b.udiv32(k_dim, b.constU32(epb));
        const lp = b.loopBegin();
        const blk = b.loadVar(bv, tu32);
        b.loopCond(lp, b.uLt(blk, n_blocks));

        const k_base = b.umul(blk, b.constU32(epb));
        const grp = b.shr32(k_base, b.constU32(group_shift));
        const sc = dsb.loadFloatElem(&b, dtype, s_row, grp);
        const zb = dsb.loadFloatElem(&b, dtype, b_row, grp);
        const dot_q_v = b.declVarInit(tf32, b.constF32(0.0));
        const sum_x_v = b.declVarInit(tf32, b.constF32(0.0));

        if (is_3word) {
            const w_off = b.umul(blk, b.constU32(3));
            const w0 = b.loadU32(b.addrU32(w_row, w_off));
            const w1 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(1))));
            const w2 = b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(2))));
            const ev = b.declVarInit(tu32, b.constU32(0));
            const lp_e = b.loopBegin();
            const ei = b.loadVar(ev, tu32);
            b.loopCond(lp_e, b.uLt(ei, b.constU32(epb)));
            const xv = loadQuantX(&b, dtype, x_addr, lds_x, g.lds_tile, b.uadd(k_base, ei));
            const qf = extractMlx3WordCodeF32(&b, w0, w1, w2, ei, bits);
            b.storeVar(dot_q_v, b.fma(xv, qf, b.loadVar(dot_q_v, tf32)));
            b.storeVar(sum_x_v, b.fadd(b.loadVar(sum_x_v, tf32), xv));
            b.loopContinue(lp_e);
            b.storeVar(ev, b.uadd(b.loadVar(ev, tu32), b.constU32(1)));
            b.loopEnd(lp_e);
        } else {
            const w0 = b.loadU32(b.addrU32(w_row, blk));
            const ev = b.declVarInit(tu32, b.constU32(0));
            const lp_e = b.loopBegin();
            const ei = b.loadVar(ev, tu32);
            b.loopCond(lp_e, b.uLt(ei, b.constU32(epb)));
            const xv = loadQuantX(&b, dtype, x_addr, lds_x, g.lds_tile, b.uadd(k_base, ei));
            const qf = extractMlxCodeF32(&b, w0, ei, bits);
            b.storeVar(dot_q_v, b.fma(xv, qf, b.loadVar(dot_q_v, tf32)));
            b.storeVar(sum_x_v, b.fadd(b.loadVar(sum_x_v, tf32), xv));
            b.loopContinue(lp_e);
            b.storeVar(ev, b.uadd(b.loadVar(ev, tu32), b.constU32(1)));
            b.loopEnd(lp_e);
        }

        const blk_val = b.fma(sc, b.loadVar(dot_q_v, tf32), b.fmul(zb, b.loadVar(sum_x_v, tf32)));
        b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), blk_val));
        b.loopContinue(lp);
        b.storeVar(bv, b.uadd(b.loadVar(bv, tu32), b.constU32(sg_sz)));
        b.loopEnd(lp);

        const sum = dsb.emitSubgroupSum(&b, b.loadVar(acc_v, tf32), @intCast(sg_sz));
        const r_real = b.uadd(base_row, b.constU32(@intCast(ri)));
        const if_st = b.ifBegin(b.logicalAnd(b.iEqual(lane, b.constU32(0)), b.uLt(r_real, n_dim)));
        const out_v = b.declVarInit(tf32, sum);
        const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
        b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, r_real)));
        b.ifEnd(if_b);
        dsb.storeFloatElem(&b, dtype, y_addr, r_real, b.loadVar(out_v, tf32));
        b.ifEnd(if_st);
    }

    return try b.finish();
}

fn loadQuantX(b: *Builder, dtype: FloatDType, x_addr: u32, lds_x: u32, lds_tile: u16, idx: u32) u32 {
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

/// Emits MLX-affine batched prefill QMM (`day0_qmm`) with exact M/N bounds guards.
pub fn buildQmmMlx(a: std.mem.Allocator, bits: u8, group: u16, dtype: FloatDType, g: Day0Genome) ![]u32 {
    if (bits != 2 and bits != 3 and bits != 4 and bits != 6 and bits != 8) return error.InvalidQuantBits;
    if (group != 32 and group != 64 and group != 128) return error.InvalidQuantGroup;

    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);
    const tile_m: u32 = @max(@as(u32, 1), @min(@as(u32, 8), g.tile_m));
    const group_shift: u32 = @ctz(@as(u32, group));

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const x_addr = b.loadSlot(0);
    const w_addr = b.loadSlot(1);
    const scales_addr = b.loadSlot(2);
    const biases_addr = b.loadSlot(3);
    const bias_addr = b.loadSlot(4);
    const y_addr = b.loadSlot(5);
    const m_dim = b.loadSlotU32Lo(6);
    const n_dim = b.loadSlotU32Hi(6);
    const k_dim = b.loadSlotU32Lo(7);
    const has_bias = b.loadSlotU32Hi(7);

    const lid = b.localIdX();
    const sg_id = b.udiv32(lid, b.constU32(sg_sz));
    const lane = b.umod32(lid, b.constU32(sg_sz));
    const col_n = b.uadd(b.umul(b.workgroupIdX(), b.constU32(sgs_per_wg)), sg_id);
    const base_m = b.umul(b.workgroupIdY(), b.constU32(tile_m));

    const oob = b.ifBegin(b.logicalOr(b.uGe(col_n, n_dim), b.uGe(base_m, m_dim)));
    b.ret();
    b.ifEnd(oob);

    const words_per_row = b.shr32(b.umul(k_dim, b.constU32(bits)), b.constU32(5));
    const groups_per_row = b.shr32(k_dim, b.constU32(group_shift));
    const w_row = b.addr2D(w_addr, col_n, words_per_row, b.constU32(0), 2);
    const s_row = b.addr2D(scales_addr, col_n, groups_per_row, b.constU32(0), dtype.byteShift());
    const b_row = b.addr2D(biases_addr, col_n, groups_per_row, b.constU32(0), dtype.byteShift());

    const is_3word = (bits == 3 or bits == 6);
    const epb: u32 = switch (bits) {
        2 => 16,
        3 => 32,
        4 => 8,
        6 => 16,
        8 => 4,
        else => 8,
    };
    const n_blocks = b.udiv32(k_dim, b.constU32(epb));

    var accs: [8]u32 = @splat(0);
    for (0..tile_m) |mi| accs[mi] = b.declVarInit(tf32, b.constF32(0.0));

    const bv = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const blk = b.loadVar(bv, tu32);
    b.loopCond(lp, b.uLt(blk, n_blocks));
    const k_base = b.umul(blk, b.constU32(epb));
    const grp = b.shr32(k_base, b.constU32(group_shift));
    const sc = dsb.loadFloatElem(&b, dtype, s_row, grp);
    const zb = dsb.loadFloatElem(&b, dtype, b_row, grp);

    const w_off = if (is_3word) b.umul(blk, b.constU32(3)) else blk;
    const w0 = b.loadU32(b.addrU32(w_row, w_off));
    const w1 = if (is_3word) b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(1)))) else w0;
    const w2 = if (is_3word) b.loadU32(b.addrU32(w_row, b.uadd(w_off, b.constU32(2)))) else w0;

    const ev = b.declVarInit(tu32, b.constU32(0));
    const lp_e = b.loopBegin();
    const ei = b.loadVar(ev, tu32);
    b.loopCond(lp_e, b.uLt(ei, b.constU32(epb)));
    const qf = if (is_3word)
        extractMlx3WordCodeF32(&b, w0, w1, w2, ei, bits)
    else
        extractMlxCodeF32(&b, w0, ei, bits);
    const w_val = b.fma(sc, qf, zb);
    const k_idx = b.uadd(k_base, ei);
    for (0..tile_m) |mi| {
        const row_m = b.uadd(base_m, b.constU32(@intCast(mi)));
        const if_m = b.ifBegin(b.uLt(row_m, m_dim));
        const x_row = b.addr2D(x_addr, row_m, k_dim, k_idx, dtype.byteShift());
        const xv = dsb.loadFloatElem(&b, dtype, x_row, b.constU32(0));
        b.storeVar(accs[mi], b.fma(xv, w_val, b.loadVar(accs[mi], tf32)));
        b.ifEnd(if_m);
    }
    b.loopContinue(lp_e);
    b.storeVar(ev, b.uadd(b.loadVar(ev, tu32), b.constU32(1)));
    b.loopEnd(lp_e);

    b.loopContinue(lp);
    b.storeVar(bv, b.uadd(b.loadVar(bv, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp);

    for (0..tile_m) |mi| {
        const sum = dsb.emitSubgroupSum(&b, b.loadVar(accs[mi], tf32), @intCast(sg_sz));
        const row_m = b.uadd(base_m, b.constU32(@intCast(mi)));
        const if_st = b.ifBegin(b.logicalAnd(b.iEqual(lane, b.constU32(0)), b.uLt(row_m, m_dim)));
        const out_v = b.declVarInit(tf32, sum);
        const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
        b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, col_n)));
        b.ifEnd(if_b);
        const y_ptr = b.addr2D(y_addr, row_m, n_dim, col_n, dtype.byteShift());
        dsb.storeFloatElem(&b, dtype, y_ptr, b.constU32(0), b.loadVar(out_v, tf32));
        b.ifEnd(if_st);
    }

    return try b.finish();
}

/// Emits exact GGUF Q4_K (144-byte super-blocks, 256 elems/block) GEMV using aligned 32-bit reads.
pub fn buildQmvGgufQ4K(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);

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
    const row = b.uadd(b.umul(b.workgroupIdX(), b.constU32(sgs_per_wg)), sg_id);
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const blocks_per_row = b.shr32(k_dim, b.constU32(8));
    const row_bytes = b.mulU64(b.u32ToU64(row), b.mulU64(b.u32ToU64(blocks_per_row), b.constU64(144)));
    const w_row = b.addU64(w_addr, row_bytes);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const blk_v = b.declVarInit(tu32, b.constU32(0));
    const lp_blk = b.loopBegin();
    const blk = b.loadVar(blk_v, tu32);
    b.loopCond(lp_blk, b.uLt(blk, blocks_per_row));

    const blk_ptr = b.addU64(w_row, b.mulU64(b.u32ToU64(blk), b.constU64(144)));
    const d_pair = b.unpackF16Pair(b.loadU32(blk_ptr));
    const d_val = b.compositeExtract(tf32, d_pair, 0);
    const dmin_val = b.compositeExtract(tf32, d_pair, 1);

    const sc_w0 = b.loadU32(b.addrOff(blk_ptr, b.constU64(4)));
    const sc_w1 = b.loadU32(b.addrOff(blk_ptr, b.constU64(8)));
    const sc_w2 = b.loadU32(b.addrOff(blk_ptr, b.constU64(12)));

    const sub_v = b.declVarInit(tu32, lane);
    const lp_sub = b.loopBegin();
    const el = b.loadVar(sub_v, tu32);
    b.loopCond(lp_sub, b.uLt(el, b.constU32(256)));

    const sb = b.shr32(el, b.constU32(5));
    const sc_min = decodeQ4KScaleMin(&b, sc_w0, sc_w1, sc_w2, sb);
    const sc_f = b.fmul(d_val, b.uToF(tf32, sc_min[0]));
    const mn_f = b.fmul(dmin_val, b.uToF(tf32, sc_min[1]));

    const chunk64 = b.shr32(el, b.constU32(6));
    const in64 = b.and32(el, b.constU32(63));
    const is_hi = b.uGe(in64, b.constU32(32));
    const q_byte_idx = b.uadd(b.shl32(chunk64, b.constU32(5)), b.and32(in64, b.constU32(31)));
    const q_word = b.loadU32(b.addrOffU32(blk_ptr, b.uadd(b.constU32(16), b.and32(q_byte_idx, b.constU32(~@as(u32, 3))))));
    const byte_shift = b.shl32(b.and32(q_byte_idx, b.constU32(3)), b.constU32(3));
    const q_byte = b.and32(b.shr32(q_word, byte_shift), b.constU32(0xFF));
    const nib = b.select(tu32, is_hi, b.shr32(q_byte, b.constU32(4)), b.and32(q_byte, b.constU32(0xF)));
    const w_deq = b.fsub(b.fmul(sc_f, b.uToF(tf32, nib)), mn_f);
    const xv = dsb.loadFloatElem(&b, dtype, x_addr, b.uadd(b.shl32(blk, b.constU32(8)), el));
    b.storeVar(acc_v, b.fma(xv, w_deq, b.loadVar(acc_v, tf32)));

    b.loopContinue(lp_sub);
    b.storeVar(sub_v, b.uadd(b.loadVar(sub_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp_sub);

    b.loopContinue(lp_blk);
    b.storeVar(blk_v, b.uadd(b.loadVar(blk_v, tu32), b.constU32(1)));
    b.loopEnd(lp_blk);

    const sum = dsb.emitSubgroupSum(&b, b.loadVar(acc_v, tf32), @intCast(sg_sz));
    const if_st = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const out_v = b.declVarInit(tf32, sum);
    const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, row)));
    b.ifEnd(if_b);
    dsb.storeFloatElem(&b, dtype, y_addr, row, b.loadVar(out_v, tf32));
    b.ifEnd(if_st);

    return try b.finish();
}

fn extractByte3(b: *Builder, w0: u32, w1: u32, w2: u32, byte_idx: u32) u32 {
    const tu32 = b.typeU32();
    const wi = b.shr32(byte_idx, b.constU32(2));
    const sh = b.shl32(b.and32(byte_idx, b.constU32(3)), b.constU32(3));
    const word = b.select(tu32, b.iEqual(wi, b.constU32(0)), w0, b.select(tu32, b.iEqual(wi, b.constU32(1)), w1, w2));
    return b.and32(b.shr32(word, sh), b.constU32(0xFF));
}

fn decodeQ4KScaleMin(b: *Builder, w0: u32, w1: u32, w2: u32, sb: u32) [2]u32 {
    const tu32 = b.typeU32();
    const lt4 = b.uLt(sb, b.constU32(4));
    const sb_lo = b.and32(sb, b.constU32(3));
    const b_j = extractByte3(b, w0, w1, w2, sb_lo);
    const b_j4 = extractByte3(b, w0, w1, w2, b.uadd(sb_lo, b.constU32(4)));
    const b_j8 = extractByte3(b, w0, w1, w2, b.uadd(sb_lo, b.constU32(8)));

    const sc_lo4 = b.and32(b_j, b.constU32(63));
    const mn_lo4 = b.and32(b_j4, b.constU32(63));
    const sc_hi4 = b.or32(b.and32(b_j8, b.constU32(15)), b.shr32(b.and32(b_j, b.constU32(192)), b.constU32(2)));
    const mn_hi4 = b.or32(b.shr32(b_j8, b.constU32(4)), b.shr32(b.and32(b_j4, b.constU32(192)), b.constU32(2)));
    return .{ b.select(tu32, lt4, sc_lo4, sc_hi4), b.select(tu32, lt4, mn_lo4, mn_hi4) };
}

/// Emits exact GGUF Q8_0 (34-byte blocks: f16 d + 32 x i8) GEMV using aligned 16-bit reads.
pub fn buildQmvGgufQ8_0(a: std.mem.Allocator, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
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
    const row = b.uadd(b.umul(b.workgroupIdX(), b.constU32(sgs_per_wg)), sg_id);
    const oob = b.ifBegin(b.uGe(row, n_dim));
    b.ret();
    b.ifEnd(oob);

    const blocks_per_row = b.shr32(k_dim, b.constU32(5));
    const row_bytes = b.mulU64(b.u32ToU64(row), b.mulU64(b.u32ToU64(blocks_per_row), b.constU64(34)));
    const w_row = b.addU64(w_addr, row_bytes);

    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const blk_v = b.declVarInit(tu32, lane);
    const lp = b.loopBegin();
    const blk = b.loadVar(blk_v, tu32);
    b.loopCond(lp, b.uLt(blk, blocks_per_row));

    const blk_ptr = b.addU64(w_row, b.mulU64(b.u32ToU64(blk), b.constU64(34)));
    const d_val = b.loadF16AsF32(blk_ptr);
    const k_base = b.shl32(blk, b.constU32(5));
    const bsum_v = b.declVarInit(tf32, b.constF32(0.0));

    const pv = b.declVarInit(tu32, b.constU32(0));
    const lp_p = b.loopBegin();
    const pi = b.loadVar(pv, tu32);
    b.loopCond(lp_p, b.uLt(pi, b.constU32(16)));
    const u16_pair = b.uConvert(tu32, b.loadU16(b.addrOffU32(blk_ptr, b.uadd(b.constU32(2), b.shl32(pi, b.constU32(1))))));
    const b0 = b.bitcast(ti32, b.shl32(b.and32(u16_pair, b.constU32(0xFF)), b.constU32(24)));
    const s0 = b.sToF(tf32, b.shrS(ti32, b0, b.constI32(24)));
    const b1 = b.bitcast(ti32, b.shl32(b.shr32(u16_pair, b.constU32(8)), b.constU32(24)));
    const s1 = b.sToF(tf32, b.shrS(ti32, b1, b.constI32(24)));
    const k0 = b.uadd(k_base, b.shl32(pi, b.constU32(1)));
    const x0 = dsb.loadFloatElem(&b, dtype, x_addr, k0);
    const x1 = dsb.loadFloatElem(&b, dtype, x_addr, b.uadd(k0, b.constU32(1)));
    const cur = b.fma(x0, s0, b.loadVar(bsum_v, tf32));
    b.storeVar(bsum_v, b.fma(x1, s1, cur));
    b.loopContinue(lp_p);
    b.storeVar(pv, b.uadd(b.loadVar(pv, tu32), b.constU32(1)));
    b.loopEnd(lp_p);

    b.storeVar(acc_v, b.fma(d_val, b.loadVar(bsum_v, tf32), b.loadVar(acc_v, tf32)));
    b.loopContinue(lp);
    b.storeVar(blk_v, b.uadd(b.loadVar(blk_v, tu32), b.constU32(sg_sz)));
    b.loopEnd(lp);

    const sum = dsb.emitSubgroupSum(&b, b.loadVar(acc_v, tf32), @intCast(sg_sz));
    const if_st = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const out_v = b.declVarInit(tf32, sum);
    const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, row)));
    b.ifEnd(if_b);
    dsb.storeFloatElem(&b, dtype, y_addr, row, b.loadVar(out_v, tf32));
    b.ifEnd(if_st);

    return try b.finish();
}

/// Emits batched prefill QMM for GGUF Q4_K or Q8_0 (dispatches M rows across workgroup Y).
pub fn buildQmmGguf(a: std.mem.Allocator, fmt: admit.QuantFormat, dtype: FloatDType, g: Day0Genome) ![]u32 {
    const sg_sz: u32 = @max(@as(u32, 32), g.subgroup_size);
    const wg_x: u32 = @max(sg_sz, g.local_size_x);
    const sgs_per_wg: u32 = @max(@as(u32, 1), wg_x / sg_sz);

    var b = Builder.init(a, wg_x, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const ti32 = b.typeI32();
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
    const sg_id = b.udiv32(lid, b.constU32(sg_sz));
    const lane = b.umod32(lid, b.constU32(sg_sz));
    const col_n = b.uadd(b.umul(b.workgroupIdX(), b.constU32(sgs_per_wg)), sg_id);
    const row_m = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(col_n, n_dim), b.uGe(row_m, m_dim)));
    b.ret();
    b.ifEnd(oob);

    const x_row = b.addr2D(x_addr, row_m, k_dim, b.constU32(0), dtype.byteShift());
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));

    if (fmt == .gguf_q4_k) {
        const blocks_per_row = b.shr32(k_dim, b.constU32(8));
        const w_row = b.addU64(w_addr, b.mulU64(b.u32ToU64(col_n), b.mulU64(b.u32ToU64(blocks_per_row), b.constU64(144))));
        const blk_v = b.declVarInit(tu32, b.constU32(0));
        const lp_blk = b.loopBegin();
        const blk = b.loadVar(blk_v, tu32);
        b.loopCond(lp_blk, b.uLt(blk, blocks_per_row));
        const blk_ptr = b.addU64(w_row, b.mulU64(b.u32ToU64(blk), b.constU64(144)));
        const d_pair = b.unpackF16Pair(b.loadU32(blk_ptr));
        const d_val = b.compositeExtract(tf32, d_pair, 0);
        const dmin_val = b.compositeExtract(tf32, d_pair, 1);
        const sc_w0 = b.loadU32(b.addrOff(blk_ptr, b.constU64(4)));
        const sc_w1 = b.loadU32(b.addrOff(blk_ptr, b.constU64(8)));
        const sc_w2 = b.loadU32(b.addrOff(blk_ptr, b.constU64(12)));
        const sub_v = b.declVarInit(tu32, lane);
        const lp_sub = b.loopBegin();
        const el = b.loadVar(sub_v, tu32);
        b.loopCond(lp_sub, b.uLt(el, b.constU32(256)));
        const sc_min = decodeQ4KScaleMin(&b, sc_w0, sc_w1, sc_w2, b.shr32(el, b.constU32(5)));
        const chunk64 = b.shr32(el, b.constU32(6));
        const in64 = b.and32(el, b.constU32(63));
        const q_byte_idx = b.uadd(b.shl32(chunk64, b.constU32(5)), b.and32(in64, b.constU32(31)));
        const q_word = b.loadU32(b.addrOffU32(blk_ptr, b.uadd(b.constU32(16), b.and32(q_byte_idx, b.constU32(~@as(u32, 3))))));
        const q_byte = b.and32(b.shr32(q_word, b.shl32(b.and32(q_byte_idx, b.constU32(3)), b.constU32(3))), b.constU32(0xFF));
        const nib = b.select(tu32, b.uGe(in64, b.constU32(32)), b.shr32(q_byte, b.constU32(4)), b.and32(q_byte, b.constU32(0xF)));
        const w_deq = b.fsub(b.fmul(b.fmul(d_val, b.uToF(tf32, sc_min[0])), b.uToF(tf32, nib)), b.fmul(dmin_val, b.uToF(tf32, sc_min[1])));
        b.storeVar(acc_v, b.fma(dsb.loadFloatElem(&b, dtype, x_row, b.uadd(b.shl32(blk, b.constU32(8)), el)), w_deq, b.loadVar(acc_v, tf32)));
        b.loopContinue(lp_sub);
        b.storeVar(sub_v, b.uadd(b.loadVar(sub_v, tu32), b.constU32(sg_sz)));
        b.loopEnd(lp_sub);
        b.loopContinue(lp_blk);
        b.storeVar(blk_v, b.uadd(b.loadVar(blk_v, tu32), b.constU32(1)));
        b.loopEnd(lp_blk);
    } else if (fmt == .gguf_q8_0) {
        const blocks_per_row = b.shr32(k_dim, b.constU32(5));
        const w_row = b.addU64(w_addr, b.mulU64(b.u32ToU64(col_n), b.mulU64(b.u32ToU64(blocks_per_row), b.constU64(34))));
        const blk_v = b.declVarInit(tu32, lane);
        const lp = b.loopBegin();
        const blk = b.loadVar(blk_v, tu32);
        b.loopCond(lp, b.uLt(blk, blocks_per_row));
        const blk_ptr = b.addU64(w_row, b.mulU64(b.u32ToU64(blk), b.constU64(34)));
        const d_val = b.loadF16AsF32(blk_ptr);
        const k_base = b.shl32(blk, b.constU32(5));
        const bsum_v = b.declVarInit(tf32, b.constF32(0.0));
        const pv = b.declVarInit(tu32, b.constU32(0));
        const lp_p = b.loopBegin();
        const pi = b.loadVar(pv, tu32);
        b.loopCond(lp_p, b.uLt(pi, b.constU32(16)));
        const u16_p = b.uConvert(tu32, b.loadU16(b.addrOffU32(blk_ptr, b.uadd(b.constU32(2), b.shl32(pi, b.constU32(1))))));
        const s0 = b.sToF(tf32, b.shrS(ti32, b.bitcast(ti32, b.shl32(b.and32(u16_p, b.constU32(0xFF)), b.constU32(24))), b.constI32(24)));
        const s1 = b.sToF(tf32, b.shrS(ti32, b.bitcast(ti32, b.shl32(b.shr32(u16_p, b.constU32(8)), b.constU32(24))), b.constI32(24)));
        const k0 = b.uadd(k_base, b.shl32(pi, b.constU32(1)));
        const c0 = b.fma(dsb.loadFloatElem(&b, dtype, x_row, k0), s0, b.loadVar(bsum_v, tf32));
        b.storeVar(bsum_v, b.fma(dsb.loadFloatElem(&b, dtype, x_row, b.uadd(k0, b.constU32(1))), s1, c0));
        b.loopContinue(lp_p);
        b.storeVar(pv, b.uadd(b.loadVar(pv, tu32), b.constU32(1)));
        b.loopEnd(lp_p);
        b.storeVar(acc_v, b.fma(d_val, b.loadVar(bsum_v, tf32), b.loadVar(acc_v, tf32)));
        b.loopContinue(lp);
        b.storeVar(blk_v, b.uadd(b.loadVar(blk_v, tu32), b.constU32(sg_sz)));
        b.loopEnd(lp);
    } else return error.InvalidQuantFormat;

    const sum = dsb.emitSubgroupSum(&b, b.loadVar(acc_v, tf32), @intCast(sg_sz));
    const if_st = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    const out_v = b.declVarInit(tf32, sum);
    const if_b = b.ifBegin(b.iNotEqual(has_bias, b.constU32(0)));
    b.storeVar(out_v, b.fadd(b.loadVar(out_v, tf32), dsb.loadFloatElem(&b, dtype, bias_addr, col_n)));
    b.ifEnd(if_b);
    const y_ptr = b.addr2D(y_addr, row_m, n_dim, col_n, dtype.byteShift());
    dsb.storeFloatElem(&b, dtype, y_ptr, b.constU32(0), b.loadVar(out_v, tf32));
    b.ifEnd(if_st);

    return try b.finish();
}
