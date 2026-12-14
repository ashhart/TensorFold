// Native Vulkan SPIR-V compute shaders for TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle Trellis).
// Zero external shader compiler: emitted directly via spv.Builder.
// AMD Vulkan 1.2-1.4 wave32/wave64 safe via 32-lane logical sub-groups (warp=lid>>5, lane=lid&31)
// and shared-memory (LDS) FWHT-128 + quad/workgroup reductions.
const std = @import("std");
const spv = @import("spv.zig");
const tfq5 = @import("tfq5.zig");
const Builder = spv.Builder;
const loadParamU32 = @import("kernels_tfq5_emit.zig").loadParamU32;
const emitBf16RoundF32 = @import("kernels_tfq5_emit.zig").emitBf16RoundF32;
const emitLoadLutToLds = @import("kernels_tfq5_emit.zig").emitLoadLutToLds;
const emitTfq5RowBlockGemvToSmY = @import("kernels_tfq5_emit.zig").emitTfq5RowBlockGemvToSmY;
pub const WG_SIZE = @import("kernels_tfq5_emit.zig").WG_SIZE;
pub const INV_SQRT_128 = @import("kernels_tfq5_emit.zig").INV_SQRT_128;
pub const TFQ5_MOE_FLAG_X_BF16 = @import("kernels_tfq5_emit.zig").TFQ5_MOE_FLAG_X_BF16;
pub const TFQ5_MOE_FLAG_ROUND_BF16 = @import("kernels_tfq5_emit.zig").TFQ5_MOE_FLAG_ROUND_BF16;
pub const spvTfq5MoeUpRelu2 = @import("kernels_tfq5_moe.zig").spvTfq5MoeUpRelu2;
pub const spvTfq5MoeDown = @import("kernels_tfq5_moe.zig").spvTfq5MoeDown;
pub const spvTfq5MoeDownRmsNormSum = @import("kernels_tfq5_moe.zig").spvTfq5MoeDownRmsNormSum;
pub const spvTfq5DequantBlock = @import("kernels_tfq5_dequant.zig").spvTfq5DequantBlock;

// Flags for Tfq5GemvParams.flags
pub const TFQ5_GEMV_FLAG_HAS_SU: u32 = tfq5.flag_has_su;
pub const TFQ5_GEMV_FLAG_HAS_SV: u32 = tfq5.flag_has_sv;
pub const TFQ5_GEMV_FLAG_PER_ROWBLK: u32 = tfq5.flag_per_rowblk_rate;
pub const TFQ5_GEMV_FLAG_X_BF16: u32 = 1 << 3;
pub const TFQ5_GEMV_FLAG_OUT_BF16: u32 = 1 << 4;
pub const TFQ5_GEMV_FLAG_ROUND_BF16: u32 = 1 << 5;
pub const TFQ5_GEMV_FLAG_X_PRE_ROTATED: u32 = 1 << 6;

pub const Tfq5GemvParams = extern struct {
    R: u32, // padded multiple of 128
    C: u32, // padded multiple of 128
    orig_R: u32, // logical output rows
    orig_C: u32, // logical input cols
    rate_x2: u32, // 3..10 if uniform, 0 if FLAG_PER_ROWBLK_RATE
    flags: u32, // TFQ5_GEMV_FLAG_*
    rows: u32, // batch M (number of tokens)
    ldx: u32, // input row stride in elements
    ldo: u32, // output row stride in elements
    _pad0: u32 = 0,
};

pub const Tfq5MoeParams = extern struct {
    hidden: u32, // padded multiple of 128
    inter: u32, // padded multiple of 128
    orig_hidden: u32,
    orig_inter: u32,
    num_experts: u32,
    top_k: u32,
    rows: u32,
    flags: u32, // TFQ5_MOE_FLAG_*
    eps: f32 = 1e-12, // per-expert output RMSNorm eps (1e-12 for Ergo)
    scale_dtype: u32 = 2, // 0=f32, 1=f16, 2=bf16
};

pub const Tfq5DequantParams = extern struct {
    R: u32, // padded multiple of 128
    C: u32, // padded multiple of 128
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32, // 3..10 if uniform, 0 if FLAG_PER_ROWBLK_RATE
    flags: u32, // bit0=has_su, bit1=has_sv, bit2=per_rowblk_rate
    ldo: u32, // destination row stride in 16-bit elements (>= orig_C)
    _pad0: u32 = 0,
};

comptime {
    if (@sizeOf(Tfq5GemvParams) != 40 or @offsetOf(Tfq5GemvParams, "ldo") != 32) @compileError("Tfq5GemvParams layout mismatch");
    if (@sizeOf(Tfq5MoeParams) != 40 or @offsetOf(Tfq5MoeParams, "scale_dtype") != 36) @compileError("Tfq5MoeParams layout mismatch");
    if (@sizeOf(Tfq5DequantParams) != 32 or @offsetOf(Tfq5DequantParams, "ldo") != 24) @compileError("Tfq5DequantParams layout mismatch");
}

// ============================================================================
// 1. spvTfq5Gemv: Dense & Per-Expert TFQ5 Decode GEMV (uniform & mixed-rowblk)
//    Slots:
//      0=w_u32, 1=scales_f16, 2=lut_fp16, 3=su_f16, 4=sv_f16,
//      5=x_in, 6=y_out, 7=rowblk_rates_u8, 8=rowblk_word_offs_u64, 9=Tfq5GemvParams*
//    Grid: (R / 128, rows, 1), Local: (256, 1, 1)
// ============================================================================
pub fn spvTfq5Gemv(a: std.mem.Allocator) ![]u32 {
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
    const lut_fp16_base = b.loadSlot(2);
    const su_base = b.loadSlot(3);
    const sv_base = b.loadSlot(4);
    const x_base = b.loadSlot(5);
    const y_base = b.loadSlot(6);
    const rb_rates_base = b.loadSlot(7);
    const rb_woffs_base = b.loadSlot(8);
    const params = b.loadSlot(9);

    const R = loadParamU32(&b, params, 0);
    const C = loadParamU32(&b, params, 4);
    const orig_R = loadParamU32(&b, params, 8);
    const orig_C = loadParamU32(&b, params, 12);
    const param_rate_x2 = loadParamU32(&b, params, 16);
    const flags = loadParamU32(&b, params, 20);
    const rows = loadParamU32(&b, params, 24);
    const ldx = loadParamU32(&b, params, 28);
    const ldo = loadParamU32(&b, params, 32);

    const rb = b.workgroupIdX();
    const row = b.workgroupIdY();
    const tid = b.localIdX();

    const nbr = b.shr32(R, b.constU32(7));
    const nbc = b.shr32(C, b.constU32(7));
    const oob = b.ifBegin(b.logicalOr(b.uGe(rb, nbr), b.uGe(row, rows)));
    b.ret();
    b.ifEnd(oob);

    emitLoadLutToLds(&b, lut_fp16_base, sm_lut, tid);

    const has_su = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_HAS_SU)), b.constU32(0)),
        b.iNotEqual(su_base, b.constU64(0)),
    );
    const has_sv = b.logicalAnd(
        b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_HAS_SV)), b.constU32(0)),
        b.iNotEqual(sv_base, b.constU64(0)),
    );
    const is_mixed = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_PER_ROWBLK)), b.constU32(0));
    const x_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_X_BF16)), b.constU32(0));
    const out_is_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_OUT_BF16)), b.constU32(0));
    const round_bf16 = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_ROUND_BF16)), b.constU32(0));
    const x_pre_rot = b.iNotEqual(b.and32(flags, b.constU32(TFQ5_GEMV_FLAG_X_PRE_ROTATED)), b.constU32(0));

    // Resolve row-block rate_x2 and weight word offset (uniform vs FLAG_PER_ROWBLK_RATE)
    const rate_v = b.declVarInit(tu32, param_rate_x2);
    const woff_v = b.declVarInit(tu64, b.constU64(0));
    var if_mix = b.ifBegin(is_mixed);
    b.storeVar(rate_v, b.uConvert(tu32, b.loadU8(b.addrU8(rb_rates_base, rb))));
    b.storeVar(woff_v, b.loadU64(b.addrElem(rb_woffs_base, rb, 3)));
    b.elseBegin(&if_mix);
    const rb_words = b.mulU64(b.mulU64(b.u32ToU64(rb), b.u32ToU64(nbc)), b.shlU64(b.u32ToU64(param_rate_x2), 8));
    b.storeVar(woff_v, rb_words);
    b.ifEnd(if_mix);

    const eff_rate = b.loadVar(rate_v, tu32);
    const w_rb_addr = b.addU64(w_base, b.shlU64(b.loadVar(woff_v, tu64), 2));
    const sc_row_addr = b.addr2D(scales_base, rb, nbc, b.constU32(0), 1);

    const x_row_addr = b.select(
        tu64,
        x_is_bf16,
        b.addr2D(x_base, row, ldx, b.constU32(0), 1),
        b.addr2D(x_base, row, ldx, b.constU32(0), 2),
    );

    emitTfq5RowBlockGemvToSmY(
        &b,
        w_rb_addr,
        sc_row_addr,
        su_base,
        has_su,
        x_row_addr,
        x_is_bf16,
        x_pre_rot,
        orig_C,
        nbc,
        eff_rate,
        sm_lut,
        sm_x,
        sm_red,
        sm_y,
        tid,
    );

    // Apply optional sv post-scale and write outputs [row, rb*128 + 0..127]
    const if_out = b.ifBegin(b.uLt(tid, b.constU32(128)));
    const rg = b.uadd(b.shl32(rb, b.constU32(7)), tid);
    const if_in_r = b.ifBegin(b.uLt(rg, orig_R));
    const y_v = b.declVarInit(tf32, b.loadWorkgroup(sm_y, tid));
    const if_sv = b.ifBegin(has_sv);
    b.storeVar(y_v, b.fmul(b.loadVar(y_v, tf32), b.loadF16AsF32(b.addrF16(sv_base, rg))));
    b.ifEnd(if_sv);

    const y_val = b.loadVar(y_v, tf32);
    var if_obf = b.ifBegin(out_is_bf16);
    b.storeF32AsBf16(b.addr2D(y_base, row, ldo, rg, 1), y_val);
    b.elseBegin(&if_obf);
    const y_fin = b.select(tf32, round_bf16, emitBf16RoundF32(&b, y_val), y_val);
    b.storeF32(b.addr2D(y_base, row, ldo, rg, 2), y_fin);
    b.ifEnd(if_obf);
    b.ifEnd(if_in_r);
    b.ifEnd(if_out);

    return try b.finish();
}

// ============================================================================
// Unit Tests: Validate Every Generated TFQ5 SPIR-V Binary
// ============================================================================
fn verifyTfq5Spirv(words: []const u32) !void {
    try std.testing.expect(words.len >= 5);
    try std.testing.expectEqual(spv.MAGIC, words[0]);
    try std.testing.expectEqual(spv.VERSION_1_5, words[1]);
    try std.testing.expect(words[3] > 1);
    try spv.validateModule(words);

    var saw_weyl_mul = false;
    var saw_seed = false;
    var saw_local_256 = false;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        try std.testing.expect(wc >= 1 and pos + wc <= words.len);
        // Must never depend on atomic float add extension
        try std.testing.expect(op != spv.Op.atomic_f_add_ext);
        if (op == spv.Op.constant and wc == 4) {
            if (words[pos + 3] == tfq5.mul_const) saw_weyl_mul = true;
            if (words[pos + 3] == tfq5.seed_init) saw_seed = true;
        } else if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] == WG_SIZE and words[pos + 4] == 1 and words[pos + 5] == 1) saw_local_256 = true;
        }
        pos += wc;
    }
    try std.testing.expect(saw_weyl_mul);
    try std.testing.expect(saw_seed);
    try std.testing.expect(saw_local_256);
}

test "kernels_tfq5 validate all SPIR-V shaders structurally and check TFQ5 constants" {
    const a = std.testing.allocator;

    const k_gemv = try spvTfq5Gemv(a);
    defer a.free(k_gemv);
    try verifyTfq5Spirv(k_gemv);

    const k_up = try spvTfq5MoeUpRelu2(a);
    defer a.free(k_up);
    try verifyTfq5Spirv(k_up);

    const k_down = try spvTfq5MoeDown(a);
    defer a.free(k_down);
    try verifyTfq5Spirv(k_down);

    const k_down_norm = try spvTfq5MoeDownRmsNormSum(a);
    defer a.free(k_down_norm);
    try verifyTfq5Spirv(k_down_norm);

    const k_dq_f16 = try spvTfq5DequantBlock(a, false);
    defer a.free(k_dq_f16);
    try verifyTfq5Spirv(k_dq_f16);

    const k_dq_bf16 = try spvTfq5DequantBlock(a, true);
    defer a.free(k_dq_bf16);
    try verifyTfq5Spirv(k_dq_bf16);
}
