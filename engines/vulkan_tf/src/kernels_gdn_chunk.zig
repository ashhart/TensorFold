//! Opt-in chunked Gated DeltaNet prefill scan: prefetch 16 rows, then the single-row recurrence on VGPR-resident state.
const kernels_ops = @import("kernels_ops.zig");
const gdn_row = @import("kernels_gdn_row.zig");
const std = @import("std");
const Builder = kernels_ops.Builder;
const GDN_FLAG_SKIP_L2_NORM = kernels_ops.GDN_FLAG_SKIP_L2_NORM;
const emitLoadWeightDynamic = kernels_ops.emitLoadWeightDynamic;
const loadParamU32 = kernels_ops.loadParamU32;

/// Rows prefetched per chunk; the prefetch is unrolled so all of a chunk's loads issue before the dependent scan.
pub const chunk_rows: u32 = 16;
/// Per-row values lane 0 stashes for the whole workgroup: a, b and the four value columns.
pub const row_values: u32 = 6;
/// Lane-private stash slots per row: four q and four k elements.
pub const lane_slots: u32 = 8;
pub const env_name = "VULKAN_TF_GDN_CHUNK_SCAN";

/// Only `1` selects the chunked scan; it reads the same slots, parameters and grid as buildGdnRecurrence.
pub fn requested(raw: ?[]const u8) bool {
    const text = raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, text, " \t\r\n"), "1");
}

/// Same slots, GdnRecurrenceParams and grid (ceil(dv / 4), nv, 1) as buildGdnRecurrence, and its row arithmetic.
pub fn buildGdnRecurrenceChunked(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, 32, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const shared_red = b.declareWorkgroupArray(tf32, 8);
    const stash_lane = b.declareWorkgroupArray(tf32, chunk_rows * lane_slots * 32);
    const stash_row = b.declareWorkgroupArray(tf32, chunk_rows * row_values);

    const qkv_conv = b.loadSlot(0);
    const a_in = b.loadSlot(1);
    const b_in = b.loadSlot(2);
    const a_log = b.loadSlot(3);
    const dt_bias = b.loadSlot(4);
    const state_addr = b.loadSlot(5);
    const out_addr = b.loadSlot(6);
    const params = b.loadSlot(7);

    const nk = loadParamU32(&b, params, 0);
    const nv = loadParamU32(&b, params, 4);
    const dk = loadParamU32(&b, params, 8);
    const dv = loadParamU32(&b, params, 12);
    const seq_len = loadParamU32(&b, params, 16);
    const raw_qkv_stride = loadParamU32(&b, params, 20);
    const raw_a_stride = loadParamU32(&b, params, 24);
    const raw_b_stride = loadParamU32(&b, params, 28);
    const dt_bias_dtype = loadParamU32(&b, params, 32);
    const flags = loadParamU32(&b, params, 36);

    const first_v = b.shl32(b.workgroupIdX(), b.constU32(2));
    const vhead = b.workgroupIdY();
    const lane = b.localIdX();
    const oob = b.ifBegin(b.logicalOr(b.logicalOr(b.uGe(vhead, nv), b.uGe(first_v, dv)), b.iEqual(seq_len, b.constU32(0))));
    b.ret();
    b.ifEnd(oob);

    const nk_dk = b.umul(nk, dk);
    const two_nk_dk = b.shl32(nk_dk, b.constU32(1));
    const default_qkv_stride = b.uadd(two_nk_dk, b.umul(nv, dv));
    const qkv_stride = b.select(tu32, b.iEqual(raw_qkv_stride, b.constU32(0)), default_qkv_stride, raw_qkv_stride);
    const a_stride = b.select(tu32, b.iEqual(raw_a_stride, b.constU32(0)), nv, raw_a_stride);
    const b_stride = b.select(tu32, b.iEqual(raw_b_stride, b.constU32(0)), nv, raw_b_stride);

    const ratio = b.uMax(tu32, b.udiv32(nv, nk), b.constU32(1));
    const khead = b.udiv32(vhead, ratio);
    const do_l2 = b.iEqual(b.and32(flags, b.constU32(GDN_FLAG_SKIP_L2_NORM)), b.constU32(0));
    const dk_f = b.uToF(tf32, dk);
    const inv_dk = b.fdiv(b.constF32(1.0), dk_f);
    const rsqrt_dk = b.inverseSqrt(dk_f);

    const exp_a_log = b.exp(b.loadF32(b.addrF32(a_log, vhead)));
    const dt_bias_val = emitLoadWeightDynamic(&b, dt_bias, vhead, dt_bias_dtype);

    var d_idx: [4]u32 = undefined;
    var d_in: [4]u32 = undefined;
    var d_safe: [4]u32 = undefined;
    inline for (0..4) |pi| {
        d_idx[pi] = if (pi == 0) lane else b.uadd(lane, b.constU32(32 * pi));
        d_in[pi] = b.uLt(d_idx[pi], dk);
        d_safe[pi] = b.select(tu32, d_in[pi], d_idx[pi], b.constU32(0));
    }
    var cols: [4]u32 = undefined;
    var col_ok: [4]u32 = undefined;
    inline for (0..4) |ci| {
        cols[ci] = b.uadd(first_v, b.constU32(ci));
        col_ok[ci] = b.uLt(cols[ci], dv);
    }

    var s_vars: [4][4]u32 = undefined;
    const vh_dv = b.umul(vhead, dv);
    inline for (0..4) |ci| {
        inline for (0..4) |pi| s_vars[ci][pi] = b.declVarInit(tf32, b.constF32(0.0));
        const if_ld_c = b.ifBegin(col_ok[ci]);
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, cols[ci])), b.u32ToU64(dk)), 2));
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeVar(s_vars[ci][pi], b.loadF32(b.addrF32(s_row_addr, d_idx[pi])));
            b.ifEnd(if_d);
        }
        b.ifEnd(if_ld_c);
    }

    var q_vars: [4]u32 = undefined;
    var k_vars: [4]u32 = undefined;
    inline for (0..4) |pi| {
        q_vars[pi] = b.declVar(tf32);
        k_vars[pi] = b.declVar(tf32);
    }

    const q_head_off = b.umul(khead, dk);
    const k_head_off = b.uadd(nk_dk, q_head_off);
    const v_head_off = b.uadd(two_nk_dk, b.umul(vhead, dv));
    const is_lane0 = b.iEqual(lane, b.constU32(0));
    const last_row = b.isub(tu32, seq_len, b.constU32(1));

    const c0_v = b.declVarInit(tu32, b.constU32(0));
    const lp_c = b.loopBegin();
    const c0 = b.loadVar(c0_v, tu32);
    b.loopCond(lp_c, b.uLt(c0, seq_len));

    inline for (0..chunk_rows) |rr| {
        const r = b.uMin(tu32, b.uadd(c0, b.constU32(rr)), last_row);
        const row_qkv_base = b.addU64(qkv_conv, b.shlU64(b.mulU64(b.u32ToU64(r), b.u32ToU64(qkv_stride)), 2));
        const q_row_ptr = b.addrF32(row_qkv_base, q_head_off);
        const k_row_ptr = b.addrF32(row_qkv_base, k_head_off);
        const v_row_ptr = b.addrF32(row_qkv_base, v_head_off);
        inline for (0..4) |pi| {
            const qx = b.select(tf32, d_in[pi], b.loadF32(b.addrF32(q_row_ptr, d_safe[pi])), b.constF32(0.0));
            const kx = b.select(tf32, d_in[pi], b.loadF32(b.addrF32(k_row_ptr, d_safe[pi])), b.constF32(0.0));
            b.storeWorkgroup(stash_lane, laneSlot(&b, b.constU32(rr), pi, lane), qx);
            b.storeWorkgroup(stash_lane, laneSlot(&b, b.constU32(rr), 4 + pi, lane), kx);
        }
        const av = b.loadF32(b.addr2D(a_in, r, a_stride, vhead, 2));
        const bv = b.loadF32(b.addr2D(b_in, r, b_stride, vhead, 2));
        var vv: [4]u32 = undefined;
        inline for (0..4) |ci| {
            const col_safe = b.select(tu32, col_ok[ci], cols[ci], first_v);
            vv[ci] = b.select(tf32, col_ok[ci], b.loadF32(b.addrF32(v_row_ptr, col_safe)), b.constF32(0.0));
        }
        const if_l0 = b.ifBegin(is_lane0);
        b.storeWorkgroup(stash_row, b.constU32(rr * row_values), av);
        b.storeWorkgroup(stash_row, b.constU32(rr * row_values + 1), bv);
        inline for (0..4) |ci| b.storeWorkgroup(stash_row, b.constU32(rr * row_values + 2 + ci), vv[ci]);
        b.ifEnd(if_l0);
    }
    b.workgroupBarrier();

    const rows_here = b.uMin(tu32, b.isub(tu32, seq_len, c0), b.constU32(chunk_rows));
    const rr_v = b.declVarInit(tu32, b.constU32(0));
    const lp_r = b.loopBegin();
    const rr = b.loadVar(rr_v, tu32);
    b.loopCond(lp_r, b.uLt(rr, rows_here));
    const r = b.uadd(c0, rr);

    inline for (0..4) |pi| {
        b.storeVar(q_vars[pi], b.loadWorkgroup(stash_lane, laneSlot(&b, rr, pi, lane)));
        b.storeVar(k_vars[pi], b.loadWorkgroup(stash_lane, laneSlot(&b, rr, 4 + pi, lane)));
    }
    gdn_row.emitQkNormalize(&b, q_vars, k_vars, do_l2, dk_f, inv_dk, rsqrt_dk, shared_red);
    var qv: [4]u32 = undefined;
    var kv: [4]u32 = undefined;
    inline for (0..4) |pi| qv[pi] = b.loadVar(q_vars[pi], tf32);
    inline for (0..4) |pi| kv[pi] = b.loadVar(k_vars[pi], tf32);

    const row_base = b.umul(rr, b.constU32(row_values));
    const av = b.loadWorkgroup(stash_row, row_base);
    const bv = b.loadWorkgroup(stash_row, b.uadd(row_base, b.constU32(1)));
    const gates = gdn_row.emitGates(&b, av, bv, dt_bias_val, exp_a_log);

    const out_cell = b.uadd(b.umul(r, nv), vhead);
    const out_row_ptr = b.addU64(out_addr, b.shlU64(b.mulU64(b.u32ToU64(out_cell), b.u32ToU64(dv)), 2));
    inline for (0..4) |ci| {
        const if_col = b.ifBegin(col_ok[ci]);
        const v_val = b.loadWorkgroup(stash_row, b.uadd(row_base, b.constU32(2 + ci)));
        const res = gdn_row.emitColumnUpdate(&b, s_vars[ci], kv, qv, gates, v_val, shared_red);
        const if_w = b.ifBegin(is_lane0);
        b.storeF32(b.addrF32(out_row_ptr, cols[ci]), res);
        b.ifEnd(if_w);
        b.ifEnd(if_col);
    }

    b.loopContinue(lp_r);
    b.storeVar(rr_v, b.uadd(b.loadVar(rr_v, tu32), b.constU32(1)));
    b.loopEnd(lp_r);
    b.workgroupBarrier();

    b.loopContinue(lp_c);
    b.storeVar(c0_v, b.uadd(b.loadVar(c0_v, tu32), b.constU32(chunk_rows)));
    b.loopEnd(lp_c);

    inline for (0..4) |ci| {
        const if_st_c = b.ifBegin(col_ok[ci]);
        const s_row_addr = b.addU64(state_addr, b.shlU64(b.mulU64(b.u32ToU64(b.uadd(vh_dv, cols[ci])), b.u32ToU64(dk)), 2));
        inline for (0..4) |pi| {
            const if_d = b.ifBegin(d_in[pi]);
            b.storeF32(b.addrF32(s_row_addr, d_idx[pi]), b.loadVar(s_vars[ci][pi], tf32));
            b.ifEnd(if_d);
        }
        b.ifEnd(if_st_c);
    }

    return try b.finish();
}

/// Lane-private stash index ((row * 8 + slot) * 32 + lane): no lane reads another's slot, so no barrier guards it.
fn laneSlot(b: *Builder, row: u32, comptime slot: u32, lane: u32) u32 {
    return b.uadd(b.shl32(b.uadd(b.umul(row, b.constU32(lane_slots)), b.constU32(slot)), b.constU32(5)), lane);
}
