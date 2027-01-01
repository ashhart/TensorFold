//! DeepSeek-V4.1's gate-5 launchOf branches, tried in the order metal_limits held them.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const limits = @import("contract").limits;
const Launch = @import("metal_limits.zig").Launch;

/// The tensor-unit prompt expert kernels, opt-in EXL3 TensorOps prefill and Metal 4 NAX paths: units only.
pub fn tensorOnly(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "dsv41 xmma units ") or
        std.mem.startsWith(u8, name, "dsv41 exl3 tensorops ") or
        std.mem.startsWith(u8, name, "dsv41 exl3 exact units ") or
        std.mem.startsWith(u8, name, "dsv41 exl3 ozaki dense ") or
        (std.mem.startsWith(u8, name, "dsv41 exl3 ozaki moe ") and !std.mem.startsWith(u8, name, "dsv41 exl3 ozaki moe small ")) or
        std.mem.startsWith(u8, name, "dsv41 exl3 round units ") or
        std.mem.startsWith(u8, name, "dsv41 attn nax ");
}

/// The dsv41 launch's sources, or null when the name belongs to another family.
pub fn launchOf(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !?Launch {
    _ = device;
    if (std.mem.startsWith(u8, d.name, "dsv41 xmma units ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = try tf.dsv41_metal.xmma.source(a, "", &.{}, true), .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 xmma ")) {
        if (!assemble) return @as(Launch, undefined);
        const b = try tf.dsv41_metal.xmma.source(a, "", &.{}, false);
        return .{ .decl = d, .function = fun, .here = b, .pre_m5 = b };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 fp8 mma ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.fp8_mma, .pre_m5 = sources.dsv41.fp8_mma };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 fp8 tile ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.fp8_tile, .pre_m5 = sources.dsv41.fp8_tile };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 dspark attn ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.dspark_attn, .pre_m5 = sources.dsv41.dspark_attn };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 dspark markov ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = sources.dsv41.keyed ++ sources.dsv41.markov;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 dspark early ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = sources.dsv41.keyed ++ sources.dsv41.early_filtered;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 attn sgmm ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.csa2_sgmm, .pre_m5 = sources.dsv41.csa2_sgmm };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 attn nax ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.csa2_nax, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 attn ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.csa2_attn_dec, .pre_m5 = sources.dsv41.csa2_attn_dec };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 topk512 ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.topk512, .pre_m5 = sources.dsv41.topk512 };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 topk bounded ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.topk512_bounded, .pre_m5 = sources.dsv41.topk512_bounded };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 ix ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.index, .pre_m5 = sources.dsv41.index };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 experts ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = try tf.dsv41_metal.experts.source(a, "", &.{});
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 x3 ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = tf.dsv41_metal.experts_exl3.text, .pre_m5 = tf.dsv41_metal.experts_exl3.text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 route ")) {
        if (!assemble) return @as(Launch, undefined);
        const e: usize = if (std.mem.indexOf(u8, d.name, "backbone") != null) 384 else 128;
        const k: usize = if (e == 384) 6 else 3;
        const body = try std.fmt.allocPrint(a, "#define TF_DSV41_E {d}\n#define TF_DSV41_TOPK {d}\n{s}", .{ e, k, sources.dsv41.route });
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 oqh ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.oqh, .pre_m5 = sources.dsv41.oqh };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 engram ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.engram, .pre_m5 = sources.dsv41.engram };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 glue_tmp ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.glue_tmp, .pre_m5 = sources.dsv41.glue_tmp };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 fused ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.fused, .pre_m5 = sources.dsv41.fused };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 glue ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.glue, .pre_m5 = sources.dsv41.glue };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 cand ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.cand, .pre_m5 = sources.dsv41.cand };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 compress ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.compress, .pre_m5 = sources.dsv41.compress };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 mv mma ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.mv_mma, .pre_m5 = sources.dsv41.mv_mma };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 mv ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.mv, .pre_m5 = sources.dsv41.mv };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 vision ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.vision, .pre_m5 = sources.dsv41.vision };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 fold ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.fold, .pre_m5 = sources.dsv41.fold };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 hc ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.hc, .pre_m5 = sources.dsv41.hc };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 fp8 rows ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.fp8_rows, .pre_m5 = sources.dsv41.fp8_rows };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 exact ")) {
        if (!assemble) return @as(Launch, undefined);
        const xd = tf.dsv41_metal.exl3_lane.exact_dense;
        if (std.mem.startsWith(u8, d.name, "dsv41 exl3 exact units ")) return .{ .decl = d, .function = fun, .here = xd.units_text, .pre_m5 = "" };
        return .{ .decl = d, .function = fun, .here = xd.walk_text, .pre_m5 = xd.walk_text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki dense ")) {
        if (!assemble) return @as(Launch, undefined);
        const text = sources.core_exl3_rows ++ sources.core_exl3_tensorops_dense ++
            sources.ozaki_int8 ++ sources.ozaki_int8_s8 ++ sources.ozaki_dense;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki small ")) {
        if (!assemble) return @as(Launch, undefined);
        const text = sources.ozaki_int8 ++ sources.ozaki_small;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki moe small ")) {
        if (!assemble) return @as(Launch, undefined);
        const text = sources.ozaki_int8 ++ sources.ozaki_moe_small;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ozaki moe ")) {
        if (!assemble) return @as(Launch, undefined);
        const text = sources.core_exl3_rows ++ sources.core_exl3_tensorops_dense ++
            sources.ozaki_int8 ++ sources.ozaki_moe ++ sources.ozaki_moe_b2;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 round ")) {
        if (!assemble) return @as(Launch, undefined);
        const xr = tf.dsv41_metal.exl3_lane.round_dense;
        if (std.mem.startsWith(u8, d.name, "dsv41 exl3 round units ")) return .{ .decl = d, .function = fun, .here = xr.units_text, .pre_m5 = "" };
        return .{ .decl = d, .function = fun, .here = xr.wide_text, .pre_m5 = xr.wide_text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 fast decode ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_fast_decode, .pre_m5 = sources.core_exl3_fast_decode };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 fast ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_fast, .pre_m5 = sources.core_exl3_fast };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 gate fast ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.dsv41.gate_fast, .pre_m5 = sources.dsv41.gate_fast };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 rows ")) {
        if (!assemble) return @as(Launch, undefined);
        const text = if (std.mem.eql(u8, fun, "tf_exl3_matmul_rows4x8")) sources.core_exl3_small_m else sources.core_exl3_rows;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 tensorops moe ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_tensorops_moe, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 tensorops ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.core_exl3_tensorops_dense, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "dsv41 exl3 ")) {
        if (!assemble) return @as(Launch, undefined);
        const walk = std.mem.startsWith(u8, fun, "tf_exl3_matmul_row_walk") or std.mem.startsWith(u8, fun, "tf_exl3_matmul_rows_walk");
        const text = if (walk) sources.core_exl3_walk else sources.core_exl3_rows;
        return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
    }
    return null;
}
