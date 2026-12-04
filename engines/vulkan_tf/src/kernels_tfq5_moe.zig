//! TFQ5 MoE SPIR-V shaders: the up projection with ReLU^2, the down projection, and down with RMS norm and sum.

const std = @import("std");
const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");
const Builder = spv.Builder;
const WG_SIZE = @import("kernels_tfq5_emit.zig").WG_SIZE;
const TFQ5_MOE_FLAG_X_BF16 = @import("kernels_tfq5_emit.zig").TFQ5_MOE_FLAG_X_BF16;
const TFQ5_MOE_FLAG_ROUND_BF16 = @import("kernels_tfq5_emit.zig").TFQ5_MOE_FLAG_ROUND_BF16;
const loadParamU32 = @import("kernels_tfq5_emit.zig").loadParamU32;
const loadParamF32 = @import("kernels_tfq5_emit.zig").loadParamF32;
const emitBf16RoundF32 = @import("kernels_tfq5_emit.zig").emitBf16RoundF32;
const emitLoadWeightDynamic = @import("kernels_tfq5_emit.zig").emitLoadWeightDynamic;
const emitLoadLutToLds = @import("kernels_tfq5_emit.zig").emitLoadLutToLds;
const emitLdsSum256 = @import("kernels_tfq5_emit.zig").emitLdsSum256;
const emitTfq5RowBlockGemvToSmY = @import("kernels_tfq5_emit.zig").emitTfq5RowBlockGemvToSmY;

// ============================================================================
// 2. spvTfq5MoeUpRelu2: Ergo Non-Gated up_proj TFQ5 GEMV + Fused ReLU(x)^2
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas(Tfq5ExpertMeta[E]),
//      4=lut_fp16, 5=x_in, 6=top_ids_u32, 7=act_out_f32, 8=Tfq5MoeParams*
//    Grid: (inter / 128, top_k, rows), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeUpRelu2(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const x_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const act_out_base = b.loadSlot(7);
    const params = b.loadSlot(8);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);

    const rb = b.workgroupIdX();
    const slot = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const tid = b.localIdX();

    const nbr = b.shr32(inter, b.constU32(7));
    const nbc = b.shr32(hidden, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.logicalOr(b.uGe(slot, top_k), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const bad_e = b.ifBegin(b.uGe(eid, num_experts));
    b.ret();
    b.ifEnd(bad_e);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    // Load Tfq5ExpertMeta[eid] (80 bytes stride)
    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const up_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_rate_x2"))));
    const up_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_word_off"))));
    const up_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_sc_off"))));
    const up_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_su_off"))));
    const up_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "up_sv_off"))));

    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));
    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(up_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(up_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, up_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, up_sv_off), b.constU64(0));

    const x_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_X_BF16)), b.constU32(0));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_ROUND_BF16)), b.constU32(0));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(up_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(up_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(up_sc_off, b.umul(rb, nbc)));

    const x_row_addr = b.select(
        tu64,
        x_is_bf16,
        b.addr2D(x_base, row, orig_hidden, b.constU32(0), 1),
        b.addr2D(x_base, row, orig_hidden, b.constU32(0), 2),
    );

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        x_row_addr,
        x_is_bf16,
        b.constBool(false),
        orig_hidden,
        nbc,
        up_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    // Apply optional sv, then ReLU(x)^2 + optional BF16 round -> act_out[slot_flat * orig_inter + rg]
    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_inter));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);

    const relu_v = b.fMax(b.loadVar(y_v, tf32), b.constF32(0.0));
    const sq_v = b.fmul(relu_v, relu_v);
    const act_fin = b.select(tf32, round_bf16, emitBf16RoundF32(&b, sq_v), sq_v);
    b.storeF32(b.addr2D(act_out_base, slot_flat, orig_inter, rg, 2), act_fin);
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// 3. spvTfq5MoeDown: High-Occupancy Parallel down_proj TFQ5 GEMV
//    Writes raw expert down_proj outputs ey[rows, top_k, orig_hidden] for
//    downstream spvErgoExpertRmsNormSum (full 512-WG CU saturation on H=8192, k=8).
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas, 4=lut_fp16,
//      5=act_in_f32, 6=top_ids_u32, 7=ey_out_f32, 8=Tfq5MoeParams*
//    Grid: (hidden / 128, top_k, rows), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeDown(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const act_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const ey_out_base = b.loadSlot(7);
    const params = b.loadSlot(8);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);

    const rb = b.workgroupIdX();
    const slot = b.workgroupIdY();
    const row = b.workgroupIdZ();
    const tid = b.localIdX();

    const nbr = b.shr32(hidden, b.constU32(7));
    const nbc = b.shr32(inter, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.logicalOr(b.uGe(slot, top_k), b.uGe(row, rows))));
    b.ret();
    b.ifEnd(oob);

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const bad_e = b.ifBegin(b.uGe(eid, num_experts));
    b.ret();
    b.ifEnd(bad_e);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const down_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_rate_x2"))));
    const down_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_word_off"))));
    const down_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sc_off"))));
    const down_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_su_off"))));
    const down_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sv_off"))));

    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));
    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(down_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(down_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, down_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, down_sv_off), b.constU64(0));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(down_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(down_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(down_sc_off, b.umul(rb, nbc)));
    const act_row_addr = b.addr2D(act_base, slot_flat, orig_inter, b.constU32(0), 2);

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        act_row_addr,
        b.constBool(false),
        b.constBool(false),
        orig_inter,
        nbc,
        down_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_hidden));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);
    b.storeF32(b.addr2D(ey_out_base, slot_flat, orig_hidden, rg, 2), b.loadVar(y_v, tf32));
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// 4. spvTfq5MoeDownRmsNormSum: Fused Ergo down_proj TFQ5 GEMV + Per-Expert Output
//    RMSNorm (`expert_output_norm.scale[e]`, eps=1e-12, BF16-rounded) BEFORE
//    weighted top-k FP32 accumulation (zero atomics, deterministic slot order!).
//    Slots:
//      0=w_u32, 1=scales_f16, 2=su_sv_f16, 3=metas, 4=lut_fp16,
//      5=act_in_f32, 6=top_ids_u32, 7=top_weights_f32, 8=expert_norm_scales,
//      9=scratch_y_f32([rows, orig_hidden]), 10=out_routed_f32([rows, orig_hidden]),
//      11=Tfq5MoeParams*
//    Grid: (rows, 1, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5MoeDownRmsNormSum(a: std.mem.Allocator) ![]u32 {
    var b = Builder.init(a, WG_SIZE, 1, 1);
    defer b.deinit();

    const tu32 = b.typeU32();
    const tu64 = b.typeU64();
    const tf32 = b.typeF32();

    const sm_lut = b.declareWorkgroupArray(tf32, tfq5.lut_size);
    const sm_x = b.declareWorkgroupArray(tf32, 128);
    const sm_red = b.declareWorkgroupArray(tf32, WG_SIZE);
    const sm_y = b.declareWorkgroupArray(tf32, 128);

    const w_base = b.loadSlot(0);
    const scales_base = b.loadSlot(1);
    const su_sv_base = b.loadSlot(2);
    const metas_base = b.loadSlot(3);
    const lut_fp16_base = b.loadSlot(4);
    const act_base = b.loadSlot(5);
    const top_ids_base = b.loadSlot(6);
    const top_w_base = b.loadSlot(7);
    const exp_norm_base = b.loadSlot(8);
    const scratch_y_base = b.loadSlot(9);
    const out_base = b.loadSlot(10);
    const params = b.loadSlot(11);

    const hidden = loadParamU32(&b, params, 0);
    const inter = loadParamU32(&b, params, 4);
    const orig_hidden = loadParamU32(&b, params, 8);
    const orig_inter = loadParamU32(&b, params, 12);
    const num_experts = loadParamU32(&b, params, 16);
    const top_k = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const flags = loadParamU32(&b, params, 28);
    const eps = loadParamF32(&b, params, 32);
    const scale_dtype = loadParamU32(&b, params, 36);

    const row = b.workgroupIdX();
    const tid = b.localIdX();
    const oob = b.ifBegin(b.uGe(row, rows));
    b.ret();
    b.ifEnd(oob);

    const nbr = b.shr32(hidden, b.constU32(7));
    const nbc = b.shr32(inter, b.constU32(7));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_MOE_FLAG_ROUND_BF16)), b.constU32(0));
    const has_susv_buf = b.iNotEqual(su_sv_base, b.constU64(0));

    const out_row_addr = b.addr2D(out_base, row, orig_hidden, b.constU32(0), 2);
    const scratch_row_addr = b.addr2D(scratch_y_base, row, orig_hidden, b.constU32(0), 2);

    // Zero out_row[0..orig_hidden-1] by thread-owned rb*128 + tid (tid < 128)
    const zero_rb_v = b.declVarInit(tu32, b.constU32(0));
    const lp_zero = b.loopBegin();
    const zrb = b.loadVar(zero_rb_v, tu32);
    b.loopCond(lp_zero, b.uLt(zrb, nbr));
    const if_z128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const zrg = b.uadd(b.shl32(zrb, b.constU32(7)), tid);
    const if_zin = b.ifBegin(b.uLt(zrg, orig_hidden));
    b.storeF32(b.addrF32(out_row_addr, zrg), b.constF32(0.0));
    b.ifEnd(if_zin);
    b.ifEnd(if_z128);
    b.loopContinue(lp_zero);
    b.storeVar(zero_rb_v, b.uadd(b.loadVar(zero_rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_zero);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const inv_h = b.fdiv(b.constF32(1.0), b.uToF(tf32, orig_hidden));

    // Loop over active top-k expert slots sequentially for exact FP32 accumulation without atomics
    const slot_v = b.declVarInit(tu32, b.constU32(0));
    const lp_slot = b.loopBegin();
    const slot = b.loadVar(slot_v, tu32);
    b.loopCond(lp_slot, b.uLt(slot, top_k));

    const slot_flat = b.uadd(b.umul(row, top_k), slot);
    const eid = b.loadU32(b.addrU32(top_ids_base, slot_flat));
    const wk = b.loadF32(b.addrF32(top_w_base, slot_flat));

    const if_valid_e = b.ifBegin(b.uLt(eid, num_experts));
    const em_addr = b.addU64(metas_base, b.mulU64(b.u32ToU64(eid), b.constU64(@sizeOf(tfq5.Tfq5ExpertMeta))));
    const down_rate_x2 = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_rate_x2"))));
    const down_word_off = b.loadU64(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_word_off"))));
    const down_sc_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sc_off"))));
    const down_su_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_su_off"))));
    const down_sv_off = b.loadU32(b.addrOff(em_addr, b.constU64(@offsetOf(tfq5.Tfq5ExpertMeta, "down_sv_off"))));

    const has_su = b.logicalAnd(has_susv_buf, b.iNotEqual(down_su_off, b.constU32(tfq5.no_vec)));
    const has_sv = b.logicalAnd(has_susv_buf, b.iNotEqual(down_sv_off, b.constU32(tfq5.no_vec)));
    const su_addr = b.select(tu64, has_su, b.addrF16(su_sv_base, down_su_off), b.constU64(0));
    const sv_addr = b.select(tu64, has_sv, b.addrF16(su_sv_base, down_sv_off), b.constU64(0));
    const act_row_addr = b.addr2D(act_base, slot_flat, orig_inter, b.constU32(0), 2);

    // Pass 1: compute down_proj across all rb = 0..nbr-1, write thread-owned scratch_y, accumulate sq_sum
    const sq_v = b.declVarInit(tf32, b.constF32(0.0));
    const rb_v = b.declVarInit(tu32, b.constU32(0));
    const lp_rb = b.loopBegin();
    const rb = b.loadVar(rb_v, tu32);
    b.loopCond(lp_rb, b.uLt(rb, nbr));

    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(down_rate_x2), 8));
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.addU64(down_word_off, rb_words), 2));
    const sc_row_addr = b.addrF16(scales_base, b.uadd(down_sc_off, b.umul(rb, nbc)));

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_addr,
        has_su,
        act_row_addr,
        b.constBool(false),
        b.constBool(false),
        orig_inter,
        nbc,
        down_rate_x2,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    const if_s128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_hidden));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_addr, rg))));
    b.ifEnd(if_sv);
    const yv = b.loadVar(y_v, tf32);
    b.storeF32(b.addrF32(scratch_row_addr, rg), yv);
    b.storeVar(sq_v, b.fma(yv, yv, b.loadVar(sq_v, tf32)));
    b.ifEnd(if_in_r);
    b.ifEnd(if_s128);
    b.workgroupBarrier();

    b.loopContinue(lp_rb);
    b.storeVar(rb_v, b.uadd(b.loadVar(rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_rb);

    // Per-expert output RMSNorm inverse-RMS over ALL orig_hidden dims (eps = 1e-12)
    const total_sq = emitLdsSum256(&b, b.loadVar(sq_v, tf32), sm_red, tid);
    const inv_rms = b.inverseSqrt(b.fma(total_sq, inv_h, eps));

    // Pass 2: each invocation tid < 128 reads its OWN scratch_y elements (zero cross-thread global sync needed!),
    // applies per-expert output RMSNorm + BF16 rounding BEFORE weighted top-k FP32 accumulation!
    const norm_base_shift = b.select(tu32, b.iEqual(scale_dtype, b.constU32(0)), b.constU32(2), b.constU32(1));
    const exp_scale_row = b.addU64(
        exp_norm_base,
        b.shl(tu64, b.mulU64(b.u32ToU64(eid), b.u32ToU64(orig_hidden)), b.u32ToU64(norm_base_shift)),
    );

    b.storeVar(rb_v, b.constU32(0));
    const lp_acc = b.loopBegin();
    const arb = b.loadVar(rb_v, tu32);
    b.loopCond(lp_acc, b.uLt(arb, nbr));

    const if_a128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const arg = b.uadd(b.shl32(arb, b.constU32(7)), tid);
    const if_ain = b.ifBegin(b.uLt(arg, orig_hidden));
    const y_raw = b.loadF32(b.addrF32(scratch_row_addr, arg));
    const sc_w = emitLoadWeightDynamic(&b, exp_scale_row, arg, scale_dtype);
    const y_norm = emitBf16RoundF32(&b, b.fmul(b.fmul(y_raw, inv_rms), sc_w));
    const prev = b.loadF32(b.addrF32(out_row_addr, arg));
    b.storeF32(b.addrF32(out_row_addr, arg), b.fma(wk, y_norm, prev));
    b.ifEnd(if_ain);
    b.ifEnd(if_a128);

    b.loopContinue(lp_acc);
    b.storeVar(rb_v, b.uadd(b.loadVar(rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_acc);
    b.workgroupBarrier();

    b.ifEnd(if_valid_e);

    b.loopContinue(lp_slot);
    b.storeVar(slot_v, b.uadd(b.loadVar(slot_v, tu32), b.constU32(1)));
    b.loopEnd(lp_slot);

    // Optional final BF16 rounding of routed sum
    const if_fin_bf16 = b.ifBegin(round_bf16);
    b.storeVar(zero_rb_v, b.constU32(0));
    const lp_fin = b.loopBegin();
    const frb = b.loadVar(zero_rb_v, tu32);
    b.loopCond(lp_fin, b.uLt(frb, nbr));
    const if_f128 = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const frg = b.uadd(b.shl32(frb, b.constU32(7)), tid);
    const if_fin = b.ifBegin(b.uLt(frg, orig_hidden));
    const v_raw = b.loadF32(b.addrF32(out_row_addr, frg));
    b.storeF32(b.addrF32(out_row_addr, frg), emitBf16RoundF32(&b, v_raw));
    b.ifEnd(if_fin);
    b.ifEnd(if_f128);
    b.loopContinue(lp_fin);
    b.storeVar(zero_rb_v, b.uadd(b.loadVar(zero_rb_v, tu32), b.constU32(1)));
    b.loopEnd(lp_fin);
    b.ifEnd(if_fin_bf16);

    return try b.finish();
}
