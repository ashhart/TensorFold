//! Gate 5 on Metal: each registered pipeline on this GPU (Metal's reflection), and its M1/M2 limits compiled offline.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const limit_sources = @import("metal_limits_sources.zig");
const limits = contract.limits;
const registry = contract.registry;

const launch_helpers = @import("metal_launch_helpers.zig");

/// A registered pipeline's declaration, function, source here and pre-M5 source (empty: the loader has none).
pub const Launch = launch_helpers.Launch;
const preM5 = launch_helpers.preM5;
pub const onThisGpu = launch_helpers.onThisGpu;

/// Each registration's function is its label's last word; the label's words say which source it compiles.
pub fn launchOf(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch) !Launch {
    return resolve(a, device, d, true);
}

/// Walk the production branches without allocating source text or using a device.
pub fn requireMapped(d: limits.MetalLaunch) !void {
    _ = try resolve(undefined, undefined, d, false);
}
/// Only launches the loader can build on this device enter the limits compiler; declarations are checked first.
pub fn supported(device: mtl.Device, d: limits.MetalLaunch) bool {
    if (std.mem.startsWith(u8, d.name, "metal inkling2 units ")) return device.tensorUnits();
    if (std.mem.startsWith(u8, d.name, "metal inkling2 dspark_units ")) return device.tensorUnits();
    if (std.mem.eql(u8, d.name, "metal inkling2 vision ik2_gemm_bf16_nt_rows")) return !device.tensorUnits();
    // Experts.load builds the block plan only without tensor units; its M5 NAX fallback keeps the batched kernels.
    if (std.mem.startsWith(u8, d.name, "qwen4-native blocks ")) return !device.tensorUnits();
    if (std.mem.startsWith(u8, d.name, "qwen4-native nax ")) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "qwen4-native dflash2 nax ")) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "q27 cache ")) return device.tensorUnits();
    if (std.mem.startsWith(u8, d.name, "qwen27 prompt ")) {
        const units = std.mem.indexOf(u8, d.name, " m5 ") != null or std.mem.indexOf(u8, d.name, " tensor ") != null;
        if (std.mem.indexOf(u8, d.name, " tensor ") != null and units) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
        return device.tensorUnits() == units;
    }
    if (std.mem.startsWith(u8, d.name, "q27 stack qk ")) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "q27 out sums ")) return device.tensorUnits();
    if (std.mem.startsWith(u8, d.name, "lfm2 masked prompt "))
        return @import("metal_support.zig").tensor(tf.lfm2_moe.source.optionalAvailable(device), d.name);
    if (std.mem.startsWith(u8, d.name, "metal dory ")) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "hy4 units "))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (@import("metal_dsv41_limits.zig").tensorOnly(d.name))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (@import("metal_muse_glimmer_limits.zig").tensorOnly(d.name))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (@import("metal_limits_inkling2_exl3.zig").tensorOnly(d.name))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "dory nax "))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "core exl3 nax int8 tf_exl3_nax_i8_mm64_"))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "core exl3 nax tf_exl3_nax_"))
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "lane projection ") and std.mem.indexOf(u8, d.name, " reg ") != null)
        return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    if (std.mem.startsWith(u8, d.name, "qwen27 bytes ") or std.mem.startsWith(u8, d.name, "qwen27 q8 ") or std.mem.startsWith(u8, d.name, "nemochonk exl3 nax ")) return @import("metal_support.zig").tensor(device.tensorUnits(), d.name);
    return !std.mem.eql(u8, d.name, "Metal SiOQ k_sioq_hi6_lut64_prefill") or device.tensorUnits();
}
fn resolve(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, comptime assemble: bool) !Launch {
    const fun = d.name[std.mem.lastIndexOfScalar(u8, d.name, ' ').? + 1 ..];
    if (std.mem.startsWith(u8, d.name, "metal clef2 ")) {
        if (!assemble) return undefined;
        const text = @import("metal_clef.zig").source(fun);
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text, .math_functions = .precise };
    }
    if (std.mem.startsWith(u8, d.name, "Metal SiOQ ")) return if (assemble) .{ .decl = d, .function = fun, .here = sources.core_sioq_hi6_lut64, .pre_m5 = sources.core_sioq_hi6_lut64, .math_functions = .precise } else undefined;
    if (std.mem.startsWith(u8, d.name, "Metal FITQ ") or std.mem.startsWith(u8, d.name, "Metal FITQ2 ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = if (d.name[10] == '2') sources.core_fitq2_kernels else sources.core_fitq_rot_gemv, .pre_m5 = if (d.name[10] == '2') sources.core_fitq2_kernels else sources.core_fitq_rot_gemv, .language = .{ 3, 2 }, .math_functions = .precise };
    }
    if (std.mem.startsWith(u8, d.name, "core exl3 nax int8 ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_nax_int8, .pre_m5 = if (d.offline) sources.core_exl3_nax_int8 else "" };
    }
    if (std.mem.startsWith(u8, d.name, "core exl3 nax ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_nax, .pre_m5 = if (d.offline) sources.core_exl3_nax else "" };
    }
    if (std.mem.startsWith(u8, d.name, "core exl3 dequant ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_dequant, .pre_m5 = sources.core_exl3_dequant };
    }
    if (std.mem.startsWith(u8, d.name, "muse_glimmer ")) return @import("metal_muse_glimmer_limits.zig").resolve(d, fun, assemble);
    if (std.mem.startsWith(u8, d.name, "w4a8 prefill ")) {
        if (!assemble) return undefined;
        const raw = sources.core_w4a8_nax;
        return .{ .decl = d, .function = fun, .here = try @import("w4a8_nax").source(device, a), .pre_m5 = try preM5(a, "", raw) };
    }
    if (std.mem.startsWith(u8, d.name, "q27 cache ") or std.mem.startsWith(u8, d.name, "q27 stack ") or std.mem.startsWith(u8, d.name, "q27 qk ") or std.mem.startsWith(u8, d.name, "q27 mixed ")) {
        if (!assemble) return undefined;
        const resolved = try @import("metal_q27_limits.zig").resolve(a, device, d.name, d.offline);
        return .{ .decl = d, .function = fun, .here = resolved.here, .pre_m5 = resolved.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "Gemma EXLR8 ")) {
        if (!assemble) return undefined;
        const text = if (std.mem.eql(u8, fun, "gemma_embed")) try tf.gemma4.kernels.glueSource(a, tf.gemma4.config.e4b, false, false, 16) else sources.gemma4_exlr8;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    if (std.mem.startsWith(u8, d.name, "EXLR8 ")) {
        if (!assemble) return undefined;
        const prompt = std.mem.eql(u8, fun, "tf_exlr8_prompt") or std.mem.eql(u8, fun, "tf_exlr8_dense_prompt");
        const dense = std.mem.startsWith(u8, fun, "tf_exlr8_dense");
        const text = if (prompt) try std.mem.concat(a, u8, if (dense)
            &.{ sources.core_exlr8_dense, sources.core_exlr8_dense_prompt }
        else
            &.{ sources.core_exlr8_projection, sources.core_exlr8_prompt }) else if (dense) sources.core_exlr8_dense else sources.core_exlr8_projection;
        return .{ .decl = d, .function = fun, .here = if (prompt) try tf.frags.source(device, a, text) else text, .pre_m5 = if (prompt) try preM5(a, "", text) else text };
    }
    var text: []const u8 = undefined;
    var head: []const u8 = "";
    var frags = false;
    if (std.mem.startsWith(u8, d.name, "dory ")) {
        if (std.mem.startsWith(u8, d.name, "dory exl3_m3_4sg ")) {
            if (!assemble) return undefined;
            const body = try tf.dory_metal.model.exl3M3Source(a, false);
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
        }
        if (std.mem.startsWith(u8, d.name, "dory exl3_m3_8sg ")) {
            if (!assemble) return undefined;
            const body = try tf.dory_metal.model.exl3M3Source(a, true);
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
        }
        if (std.mem.startsWith(u8, d.name, "dory fp8_m3 ")) {
            if (!assemble) return undefined;
            return .{ .decl = d, .function = fun, .here = sources.dory_fp8_pre_m5, .pre_m5 = sources.dory_fp8_pre_m5 };
        }
        if (std.mem.startsWith(u8, d.name, "dory prompt_m3 ")) {
            if (!assemble) return undefined;
            return .{ .decl = d, .function = fun, .here = sources.dory_prompt_attention_pre_m5, .pre_m5 = sources.dory_prompt_attention_pre_m5 };
        }
        if (std.mem.startsWith(u8, d.name, "dory glue ")) {
            if (!assemble) return undefined;
            const body = try tf.dory_metal.model.glueSource(a, 256);
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
        }
        if (std.mem.startsWith(u8, d.name, "dory nax exl3 ")) {
            if (!assemble) return undefined;
            const body = try tf.dory_metal.model.exl3NaxSource(a);
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
        }
        return error.UnknownLaunch;
    }
    if (std.mem.startsWith(u8, d.name, "qwen3 heads ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.qwen3_heads, .pre_m5 = sources.qwen3_heads };
    }
    if (std.mem.startsWith(u8, d.name, "qwen35 ane ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.qwen35.ane_share, .pre_m5 = sources.qwen35.ane_share };
    }
    if (std.mem.startsWith(u8, d.name, "qwen27 prompt ")) {
        if (!assemble) return undefined;
        const causal = std.mem.indexOf(u8, d.name, " tensor ") != null;
        const units = std.mem.indexOf(u8, d.name, " m5 ") != null or causal;
        const paged = std.mem.indexOf(u8, d.name, " paged ") != null;
        const form = for (@import("contract").q27_prompt.forms) |f| {
            if (std.mem.indexOf(u8, d.name, f.tag) != null) break f;
        } else if (causal) @import("contract").q27_prompt.forms[0] else return error.UnknownLaunch;
        const text_here = try tf.qwen27.simd_attention.grouped(a, units, true, form.group, form.kv_heads, paged);
        return .{ .decl = d, .function = fun, .here = text_here, .pre_m5 = if (units) "" else text_here };
    }
    if (std.mem.startsWith(u8, d.name, "qwen27 q8 ")) {
        for (@import("contract").lane_q8.sources) |v| {
            if (!std.mem.eql(u8, v.name, d.name)) continue;
            if (!assemble) return undefined;
            const l = tf.lane_projection.Layout{ .n = v.n, .k = v.k, .sk = v.sk, .pf = v.pf, .format = .{ .bits = 8, .group = v.group }, .precompute_sums = v.sums, .output = if (v.f32_out) .f32 else .bf16 };
            const body = try @import("metal_lane_q8.zig").text(a, device, l, false, @fromBackingInt(@backingInt(v.bad)));
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
        }
        return error.UnknownLaunch;
    }

    const has = struct {
        fn f(s: []const u8, p: []const u8) bool {
            return std.mem.indexOf(u8, s, p) != null;
        }
    }.f;
    if (std.mem.startsWith(u8, d.name, "metal glm ep ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.glm_ep, .pre_m5 = sources.glm_ep };
    }
    if (std.mem.eql(u8, d.name, "contract masked values tf_masked_control")) {
        if (!assemble) return undefined;
        const control_text = @import("masked_value_probe.zig").control_source;
        return .{ .decl = d, .function = fun, .here = control_text, .pre_m5 = control_text };
    }
    if (std.mem.startsWith(u8, d.name, "nemotron masked prompt ")) {
        if (!assemble) return undefined;
        const raw = if (std.mem.indexOf(u8, fun, "paged") != null) sources.nemotron_prompt_masked.paged_source else sources.nemotron_prompt_masked.contiguous;
        const body = try tf.frags.sourceMode(device, a, raw, std.mem.indexOf(u8, d.name, " fp32 ") != null);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = try preM5(a, "", raw) };
    }
    if (std.mem.startsWith(u8, d.name, "attention pv ")) {
        if (!assemble) return undefined;
        const full = std.mem.indexOf(u8, d.name, " fp32 ") != null;
        const probe = @import("metal_attention_pv.zig");
        if (std.mem.eql(u8, fun, probe.function)) {
            const body = try probe.text(a, device, full);
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
        }
        const raw = for (sources.prefill) |f| {
            if (std.mem.eql(u8, f.name, "attention_nax")) break f.text;
        } else return error.UnknownLaunch;
        const body = try tf.frags.sourceMode(device, a, raw, full);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = try preM5(a, "", raw) };
    }
    if (std.mem.startsWith(u8, d.name, "binned ")) {
        if (!assemble) return undefined;
        const prefix = if (has(d.name, " bad-rows ")) "#define TF_BP_BAD_ROWS 1\n" else if (has(d.name, " bad-acc ")) "#define TF_BP_BAD_ACC 1\n" else if (has(d.name, " bad-nonfinite ")) "#define TF_BP_BAD_NONFINITE 1\n" else "";
        const source = try tf.lfm3.binned_projection.source(device, a);
        const body = try std.mem.concat(a, u8, &.{ prefix, source });
        const pre = try preM5(a, prefix, sources.core_binned_projection);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = pre };
    }
    if (std.mem.startsWith(u8, d.name, "lfm3-dual ")) {
        if (!assemble) return undefined;
        const source = try tf.lfm3.dual_projection.source(a);
        const prefix = if (has(d.name, " bad-tail ")) "#define L3_DUAL_BAD_TAIL 1\n" else if (has(d.name, " bad-second ")) "#define L3_DUAL_BAD_SECOND 1\n" else "";
        const body = try std.mem.concat(a, u8, &.{ prefix, source });
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "lfm3-projection ")) {
        if (!assemble) return undefined;
        const source = try tf.lfm3.row_projection.source(a);
        const prefix = if (has(d.name, " bad-tail ")) "#define L3_PROJECTION_BAD_TAIL 1\n" else if (has(d.name, " bad-rows ")) "#define L3_PROJECTION_BAD_ROWS 1\n" else "";
        const body = try std.mem.concat(a, u8, &.{ prefix, source });
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "lfm3-vision ")) {
        if (!assemble) return undefined;
        const lfm3_head = if (has(d.name, " segment-bad ")) "#define L3_SEGMENT_BAD_TAIL 1\n" else if (has(d.name, " square-bad ")) "#define L3_SQUARE_ACC half\n" else if (has(d.name, " attention-bad ")) "#define L3_ATTN_ACC half\n" else "";
        const body = try std.mem.concat(a, u8, &.{ lfm3_head, sources.lfm3_vision });
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "lfm3-image ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.lfm3_image_rows, .pre_m5 = sources.lfm3_image_rows };
    }
    if (std.mem.startsWith(u8, d.name, "lfm3 ")) {
        if (!assemble) return undefined;
        const lfm3_head = if (has(d.name, " range-skip ")) "#define L3_RANGE_SKIP_REPAIR 1\n" else if (has(d.name, " range-clear ")) "#define L3_RANGE_CLEAR_RISK 1\n" else if (has(d.name, " repair-bad-order ")) "#define L3_REPAIR_BAD_ORDER 1\n" else if (has(d.name, " postnorm-bad ")) "#define L3_POSTNORM_SKIP_ROUND 1\n" else if (has(d.name, " conv-state-bad ")) "#define L3_CONV_BAD_STATE 1\n" else if (has(d.name, " segment-bad ")) "#define L3_SEGMENT_BAD_TAIL 1\n" else if (has(d.name, " qk-stream-bad ")) "#define L3_QK_BAD_STREAM 1\n" else if (has(d.name, " square-bad ")) "#define L3_SQUARE_ACC half\n" else if (has(d.name, " attention-bad ")) "#define L3_ATTN_ACC half\n" else "";
        const body = try std.mem.concat(a, u8, &.{ lfm3_head, sources.lfm3, "\n", sources.lfm3_attention });
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "qwen4-dflash2 ")) {
        if (!assemble) return undefined;
        const body = @import("qwen4").family.metal_dflash2_kernels.source.text;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "qwen4-native ")) {
        if (!assemble) return undefined;
        const qwen4 = @import("qwen4").family.limits_sources;
        const body = try qwen4.source(a, d.name);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = if (d.offline) body else "", .language = qwen4.language(d.name) };
    }
    if (std.mem.startsWith(u8, d.name, "hc-pointwise ")) {
        if (!assemble) return undefined;
        const body = try @import("metal_hc_pointwise.zig").text(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "hc-activation ")) {
        if (!assemble) return undefined;
        const body = try @import("metal_hc_activation.zig").text(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "weight-only-wide ")) {
        if (!assemble) return undefined;
        const body = try @import("metal_weight_only_wide.zig").text(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "weight-only ")) {
        if (!assemble) return undefined;
        const body = try @import("metal_weight_only.zig").text(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext grouped ")) {
        if (!assemble) return undefined;
        const body = try tf.flashnext_grouped_fixture.groupedText(a, std.mem.startsWith(u8, d.name, "flashnext grouped index "));
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext prompt index ")) {
        if (!assemble) return undefined;
        const body = try tf.flashnext_prompt_index_fixture.text(a, true);
        const pre = try preM5(a, "", body);
        const here = if (device.tensorUnits()) try std.mem.replaceOwned(u8, a, body, "#include \"../nax.h\"", sources.nax) else pre;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = pre };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext penalties ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = tf.metal_penalties.source, .pre_m5 = tf.metal_penalties.source };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext FSR ")) {
        if (!assemble) return undefined;
        const fsr = try tf.flashnext_fsr_contract.source(a, fun);
        const pre = if (fsr.fragments) try preM5(a, "", fsr.text) else fsr.text;
        const here = if (fsr.fragments and device.tensorUnits()) try std.mem.replaceOwned(u8, a, fsr.text, "#include \"../nax.h\"", sources.nax) else pre;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = pre };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext index ")) {
        if (!assemble) return undefined;
        const body = try tf.flashnext_scale_index_fixture.text(a, std.mem.eql(u8, fun, tf.flashnext_fsr_contract.gate), true, false);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext vision ") or std.mem.startsWith(u8, d.name, "flashnext rotary ")) {
        if (!assemble) return undefined;
        const w: tf.flashnext_vision_contract.Which = if (std.mem.eql(u8, fun, "fz_mask_rows")) .mask else if (std.mem.eql(u8, fun, "fn_attn_prep_mrope")) .mrope else if (std.mem.indexOf(u8, d.name, " target ") != null) .target else if (std.mem.indexOf(u8, d.name, " mtp ") != null) .mtp else if (std.mem.indexOf(u8, d.name, " absolute ") != null) .absolute else if (std.mem.indexOf(u8, d.name, " positioned ") != null) .positioned else .pooled;
        text = tf.flashnext_vision_contract.source(w);
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    if (std.mem.startsWith(u8, d.name, "metal nemochonk dsa ")) {
        if (!assemble) return undefined;
        const src = @import("nemochonk_metal").limitsSource(d.name);
        return .{ .decl = d, .function = fun, .here = src.here, .pre_m5 = src.pre_m5, .language = src.language };
    }
    if (try @import("metal_dsv41_limits.zig").launchOf(a, device, d, fun, assemble)) |l| return l;
    if (try @import("metal_glm_launch.zig").launchOf(a, device, d, fun, assemble)) |l| return l;
    if (std.mem.startsWith(u8, d.name, "hy4 ")) {
        if (!assemble) return undefined;
        const t = try @import("metal_hy4.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "flint ") or std.mem.startsWith(u8, d.name, "moe_route ")) {
        if (!assemble) return undefined;
        const t = try @import("metal_flint.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (@import("metal_limits_inkling2_exl3.zig").tryResolve(Launch, d, fun, assemble)) |r| return r;
    if (std.mem.startsWith(u8, d.name, "metal dory ")) {
        if (std.mem.startsWith(u8, d.name, "metal dory exl3_nax ")) {
            if (!assemble) return undefined;
            const body = try std.fmt.allocPrint(a, "{s}\n{s}", .{ sources.nax, sources.dory_exl3_nax });
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
        }
        if (std.mem.startsWith(u8, d.name, "metal dory fp8_head_nax ")) {
            if (!assemble) return undefined;
            const body = try std.fmt.allocPrint(a, "{s}\n{s}", .{ sources.nax, sources.dory_fp8_head_nax });
            return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
        }
        if (std.mem.startsWith(u8, d.name, "metal dory prompt_nax ")) {
            if (!assemble) return undefined;
            const body = try tf.frags.source(device, a, sources.dory_attention_gqa_nax);
            defer a.free(body);
            const is_full = std.mem.indexOf(u8, fun, "_split") != null or std.mem.indexOf(u8, fun, "_merge") != null;
            const full = try std.fmt.allocPrint(a, "#define DH 256\n#define NQ 16\n#define G 4\n#define KVH 4\n#define WINDOW {d}\n#define RING {d}\n#define SCALE 0.0625f\n{s}", .{
                if (is_full) @as(usize, 0) else @as(usize, 4096),
                if (is_full) @as(usize, 0) else @as(usize, 6144),
                body,
            });
            return .{ .decl = d, .function = fun, .here = full, .pre_m5 = "" };
        }
        return error.UnknownLaunch;
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 small_dspark ")) {
        if (!assemble) return undefined;
        const m = @import("inkling2_metal");
        const here = if (device.tensorUnits()) m.inkling2_small_dspark else m.inkling2_small_dspark_pre_m5;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = m.inkling2_small_dspark_pre_m5 };
    }
    if (try @import("metal_family_limits.zig").launchOf(a, device, d, fun, assemble)) |l| return l;
    if (try @import("metal_flashnext_35b_limits.zig").launchOf(a, device, d, fun, assemble)) |l| return l;
    if (try @import("metal_flashnext_ane_limits.zig").launchOf(d, fun, assemble)) |l| return l;
    if (std.mem.startsWith(u8, d.name, "qwen3-asr ")) {
        if (!assemble) return undefined;
        const t = @import("metal_qwen3_asr.zig").limitsText(d.name) orelse return error.UnknownLaunch;
        return .{ .decl = d, .function = fun, .here = t, .pre_m5 = t };
    }
    if (std.mem.startsWith(u8, d.name, "zonos3 ")) {
        if (!assemble) return undefined;
        const t = try @import("metal_zonos3.zig").limitsText(a, d.name);
        return .{ .decl = d, .function = fun, .here = t, .pre_m5 = t };
    }
    if (std.mem.startsWith(u8, d.name, "metal qwen27 dspine ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.qwen27_dspine, .pre_m5 = sources.qwen27_dspine };
    }
    if (std.mem.startsWith(u8, fun, "tf_ctl_")) {
        if (!assemble) return undefined;
        text = sources.core_contract_controls;
        if (has(fun, "big_tg")) head = "#define TF_CTL_BIG_TG 1\n";
    } else if (std.mem.startsWith(u8, d.name, "h3 gemm ") or std.mem.startsWith(u8, d.name, "h3 product ") or std.mem.startsWith(u8, d.name, "nemotron ssd gemm ")) {
        if (!assemble) return undefined;
        const gemm = for (sources.prefill) |f| {
            if (std.mem.eql(u8, f.name, "gemm_nax")) break f.text;
        } else return error.UnknownLaunch;
        text = if (std.mem.startsWith(u8, d.name, "h3 product ")) try std.mem.concat(a, u8, &.{ gemm, @import("h3_kernels").gemm_source }) else gemm;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "flashnext prompt attention ")) {
        if (!assemble) return undefined;
        text = if (std.mem.eql(u8, fun, "tf_sattn_nax")) sources.flashnext_attn else sources.flashnext_qmm6;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "minimax image ")) {
        if (!assemble) return undefined;
        text = if (has(d.name, " encoder ")) @import("h3_image_encoder_kernels").source else if (has(d.name, " prompt ")) @import("h3_prompt_kernels").source else @import("h3_image_decoder_kernels").source;
    } else if (std.mem.startsWith(u8, d.name, "h3 ")) {
        if (!assemble) return undefined;
        text = @import("h3_kernels").source;
    } else if (std.mem.startsWith(u8, d.name, "glm kvb8 ") or std.mem.startsWith(u8, d.name, "glm mtp ")) {
        if (!assemble) return undefined;
        text = if (std.mem.startsWith(u8, d.name, "glm kvb8 ")) sources.glm_kvb_q8 else sources.glm_mtp_opt;
    } else if (std.mem.startsWith(u8, d.name, "glm gather ") or std.mem.startsWith(u8, d.name, "glm rows ") or std.mem.startsWith(u8, d.name, "glm moe rows ")) {
        if (!assemble) return undefined;
        text = tf.glm.wide.gather_source;
    } else if (std.mem.startsWith(u8, d.name, "nemotron experts ")) {
        if (!assemble) return undefined;
        text = sources.nemotron_experts;
    } else if (std.mem.startsWith(u8, d.name, "nemotron geometry ")) {
        if (!assemble) return undefined;
        text = if (has(d.name, " up ")) tf.nemotron.kernels.geo_up else tf.nemotron.kernels.geo_down;
    } else if (std.mem.startsWith(u8, d.name, "glm dflash2 accept ")) {
        if (!assemble) return undefined;
        text = sources.glm_draft_accept;
    } else if (std.mem.startsWith(u8, d.name, "glm dflash2 follow ")) {
        if (!assemble) return undefined;
        text = sources.glm_draft_follow;
    } else if (std.mem.startsWith(u8, d.name, "glm dflash2 topk ")) {
        if (!assemble) return undefined;
        text = sources.glm_draft_topk;
    } else if (std.mem.startsWith(u8, d.name, "glm dflash2 attention ")) {
        if (!assemble) return undefined;
        text = try tf.glm.metal_dflash_attention.source(a, .{ .heads = 32, .kv_heads = 8, .dim = 128 });
    } else if (std.mem.startsWith(u8, d.name, "glm dflash2 opt ")) {
        if (!assemble) return undefined;
        text = sources.glm_dflash_opt;
    } else if (std.mem.startsWith(u8, d.name, "glm tap ")) {
        if (!assemble) return undefined;
        text = sources.glm_glue;
    } else if (try limit_sources.core(a, d, assemble)) |t| {
        text = if (assemble) t else return undefined;
    } else if (try limit_sources.glm(d, assemble)) |t| {
        text = if (assemble) t else return undefined;
    } else if (std.mem.startsWith(u8, d.name, "metal vision heads ")) {
        if (!assemble) return undefined;
        const vision = @import("metal_vision_heads.zig");
        text = if (std.mem.eql(u8, fun, "g4v_heads")) vision.gemma_text else if (std.mem.eql(u8, fun, "s5v_heads")) vision.step_text else if (std.mem.eql(u8, fun, "glmv_heads")) sources.glm_vision else return error.UnknownLaunch;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "qwen vision ")) {
        if (!assemble) return undefined;
        text = sources.core_qwen_vision;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "qwen image ")) {
        if (!assemble) return undefined;
        text = sources.qwen_image;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "moss image gemm ")) {
        if (!assemble) return undefined;
        text = sources.core_qwen_vision;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "moss image decoder ")) {
        if (!assemble) return undefined;
        text = sources.moss_image_decoder;
    } else if (std.mem.startsWith(u8, d.name, "moss image ")) {
        if (!assemble) return undefined;
        text = sources.moss_image;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "idol decoder ")) {
        if (!assemble) return undefined;
        text = sources.idol_decoder;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "idol birefnet ")) {
        if (!assemble) return undefined;
        text = sources.idol_birefnet;
    } else if (std.mem.startsWith(u8, d.name, "idol vae ")) {
        if (!assemble) return undefined;
        text = sources.idol_vae;
    } else if (std.mem.startsWith(u8, d.name, "idol dino ")) {
        if (!assemble) return undefined;
        text = sources.idol_dino;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "idol ")) {
        if (!assemble) return undefined;
        text = sources.idol;
        frags = true;
    } else if (std.mem.startsWith(u8, d.name, "core deltanet ")) {
        if (!assemble) return undefined;
        text = sources.core_deltanet;
    } else if (std.mem.startsWith(u8, d.name, "bolt ")) {
        if (!assemble) return undefined;
        // the tree source as kernels.zig compiles it below the M5, where Bolt is refused before load
        if (has(d.name, " mamba ")) head = "#define TF_SIMD_LAYOUT 1\n";
        text = if (has(d.name, " mamba ")) sources.nemotron_tree else try launch_helpers.boltSource(d.name);
    } else if (std.mem.startsWith(u8, d.name, "q27 out sums ")) {
        if (!assemble) return undefined;
        text = if (has(d.name, "tf_delta_gdn_post_sums")) sources.core_deltanet else try tf.qwen27.simd_attention.library(a, true, true);
    } else if (std.mem.startsWith(u8, d.name, "qwen27 bytes ")) {
        if (!assemble) return undefined;
        const body = try tf.qwen27.quant_bytes.source(a, 5120, 17408, 8);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
    } else if (std.mem.startsWith(u8, d.name, "qwen27 ")) {
        if (!assemble) return undefined;
        text = if (std.mem.eql(u8, d.name, "qwen27 copy q27_stack")) tf.qwen27.quant_stack.stack_source else if (has(d.name, " copy ")) tf.qwen27.runtime_sources.copy else if (has(d.name, " norm steer ")) try @import("metal_q27_limits.zig").specialize(a, tf.qwen27.runtime_sources.norm_steer, "constexpr int K=5120;") else if (has(d.name, " moe rows ")) tf.qwen27.moe_gpu.rows_source else if (has(d.name, " moe ")) tf.qwen27.runtime_sources.moe else tf.qwen27.runtime_sources.glue;
    } else if (std.mem.startsWith(u8, d.name, "metal mlx_tf tfq5 ")) {
        if (!assemble) return undefined;
        const text_tfq5 = @import("mlx_tf_kernels").tfq5;
        return .{ .decl = d, .function = fun, .here = text_tfq5, .pre_m5 = text_tfq5, .language = .{ 3, 1 } };
    } else if (std.mem.startsWith(u8, d.name, "metal pair ")) {
        if (!assemble) return undefined;
        text = sources.core_pair_rows;
    } else if (has(d.name, "tile_qmm")) {
        if (!assemble) return undefined;
        text = sources.core_tile_qmm;
    } else if (has(d.name, "softmax")) {
        if (!assemble) return undefined;
        text = sources.ops_softmax;
    } else if (has(d.name, "rms")) {
        if (!assemble) return undefined;
        text = sources.ops_embed_norm;
    } else if (has(d.name, "top-k")) {
        if (!assemble) return undefined;
        text = tf.bf16_topk_gpu.source;
    } else if (std.mem.startsWith(u8, d.name, "gguf row projection ")) {
        if (!assemble) return undefined;
        text = sources.core_gguf_row_projection;
    } else if (has(d.name, "row projection")) {
        if (!assemble) return undefined;
        text = sources.core_row_projection;
    } else if (has(d.name, "simd_qmm_bits")) {
        if (!assemble) return undefined;
        text = sources.core_simd_qmm_bits;
    } else if (has(d.name, "simd_qmm")) {
        if (!assemble) return undefined;
        text = sources.core_simd_qmm;
    } else if (has(d.name, "affine_mm")) {
        if (!assemble) return undefined;
        const bits: u8 = if (has(d.name, "q8")) 8 else if (has(d.name, "q6")) 6 else if (has(d.name, "q5")) 5 else if (has(d.name, "q2")) 2 else 4;
        const group: u16 = if (has(d.name, "g128")) 128 else if (has(d.name, "g32")) 32 else 64;
        const out_t: []const u8 = if (has(d.name, "fp32")) "float" else "bfloat";
        const m3_head: []const u8 = if (has(d.name, "glm m3")) "#define TF_GLM_M3_FAST 1\n" else "";
        const nonfinite: []const u8 = if (bits == 4 and has(d.name, "glm m3")) "#define TF_AM_EXACT_NONFINITE 1\n" else "";
        head = try std.fmt.allocPrint(a, "#define TF_BITS {d}\n#define TF_GROUP {d}\n#define TF_OUT_T {s}\n", .{ bits, group, out_t });
        const full_head = try std.mem.concat(a, u8, &.{ head, nonfinite });
        const pre_head = if (m3_head.len == 0) full_head else try std.mem.concat(a, u8, &.{ full_head, m3_head });
        const core = try std.mem.replaceOwned(u8, a, sources.core_affine_mm, "#include \"affine_mm_nonfinite.h\"", sources.core_affine_nonfinite);
        const pre = try preM5(a, pre_head, core);
        const here = if (device.tensorUnits()) blk: {
            const body = try tf.frags.source(device, a, core);
            break :blk try std.mem.concat(a, u8, &.{ full_head, body });
        } else pre;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = pre };
    } else if (std.mem.startsWith(u8, d.name, "lane order ")) {
        if (!assemble) return undefined;
        return .{ .decl = d, .function = fun, .here = sources.core_lane_order, .pre_m5 = sources.core_lane_order };
    } else if (has(d.name, "lane projection")) {
        if (!assemble) return undefined;
        const reg = has(d.name, " reg ");
        const bits: u8 = if (has(d.name, "q5")) 5 else if (has(d.name, "q8")) 8 else 6;
        const group: usize = if (reg) 64 else 32;
        const sk: usize = if (has(d.name, "sk8")) 8 else if (has(d.name, "sk4")) 4 else 1;
        const full = try tf.lane_projection.source(a, .{ .n = 2048, .k = 2048, .format = .{ .bits = bits, .group = group }, .sk = sk, .precompute_sums = reg, .reg = reg });
        head = full[0..std.mem.indexOf(u8, full, sources.core_lane_projection[0..64]).?];
        text = sources.core_lane_projection;
        frags = true;
    } else return error.UnknownLaunch;
    const pre = if (frags) try preM5(a, head, text) else try std.mem.concat(a, u8, &.{ head, text });
    const here = if (frags and device.tensorUnits()) blk: {
        const body = try tf.frags.source(device, a, text);
        break :blk try std.mem.concat(a, u8, &.{ head, body });
    } else pre;
    return .{ .decl = d, .function = fun, .here = here, .pre_m5 = pre };
}

/// Gate 5: declarations against every family, each pipeline on this GPU, and offline M1/M2 compiles when asked.
pub fn gate(a: std.mem.Allocator, io: std.Io, device: mtl.Device, offline: ?[]const u8, only: ?[]const u8) !usize {
    var list: std.ArrayList(limits.MetalLaunch) = .empty;
    defer list.deinit(a);
    for (registry.all_metal) |d| {
        if (only) |needle| if (std.mem.indexOf(u8, d.name, needle) == null) continue;
        try requireMapped(d);
        if (!supported(device, d)) continue;
        try list.append(a, d);
    }
    var n = try registry.checkMetal(a, list.items, false);
    std.debug.print("{s} limits: {d} selected registered Metal launches against M1-M5, {d} problems\n", .{ if (n == 0) "PASS" else "FAIL", list.items.len, n });
    for (list.items) |d| n += try onThisGpu(a, device, try launchOf(a, device, d), false);
    for (registry.metal_controls) |d| {
        const red = try registry.checkMetal(a, &.{d}, true) + try onThisGpu(a, device, try launchOf(a, device, d), true);
        if (red == 0) n += 1;
        std.debug.print("CONTROL {s} {s}: {d} limit problems\n", .{ if (red > 0) "red as planted," else "MISSED", d.name, red });
    }
    if (offline) |dir| {
        try list.appendSlice(a, &registry.metal_controls);
        n += try @import("metal_offline.zig").run(a, io, dir, list.items, launchOf, device);
    }
    return n;
}
