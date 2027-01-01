//! The family resolver arms metal_limits held between the inkling2 and drama3 groups, in their order.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const limits = @import("contract").limits;
const Launch = @import("metal_launch_helpers.zig").Launch;
const preM5 = @import("metal_launch_helpers.zig").preM5;
const attentionLaunch = @import("metal_launch_helpers.zig").attentionLaunch;
const pagedLaunch = @import("metal_launch_helpers.zig").pagedLaunch;

/// Only these optional FP8 symbols are omitted by the Metal 4.1 shader guard.
pub fn needsFp8Nax41(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "_nax41") != null and
        (std.mem.startsWith(u8, name, "metal dory fp8_head_nax ") or
            std.mem.startsWith(u8, name, "metal inkling2_exl3 fp8_nax ") or
            std.mem.startsWith(u8, name, "metal ling moe_fp8_nax "));
}

pub fn fp8Nax41Available(device: mtl.Device) bool {
    if (!device.tensorUnits()) return false;
    const options = mtl.CompileOptions.mlx();
    if (options.language < mtl.types.languageVersion(4, 1)) return false;
    const lib = mtl.Library.fromSourceNoLog(device,
        \\#if __METAL_VERSION__ < 410 || !defined(__HAVE_METAL_FP8_E4M3_FORMAT_TYPE__)
        \\#error Metal 4.1 FP8 unavailable
        \\#endif
        \\kernel void tf_fp8_nax41_probe() {}
    , options) catch return false;
    lib.deinit();
    return true;
}

pub fn fitq2Source(a: std.mem.Allocator, name: []const u8) !struct { unit: @import("nemochonk_fitq2_sources").Unit, body: []u8 } {
    const src = @import("nemochonk_fitq2_sources");
    const rest = name["nemochonk fitq2 ".len..];
    const tag = rest[0 .. std.mem.indexOfScalar(u8, rest, ' ') orelse rest.len];
    const unit: src.Unit = if (std.mem.eql(u8, tag, "bridge"))
        .bridge
    else if (std.mem.eql(u8, tag, "exact_dense"))
        .exact_dense
    else if (std.mem.eql(u8, tag, "exact_dec_enc"))
        .exact_dec_enc
    else if (std.mem.eql(u8, tag, "exact_dec_fast"))
        .exact_dec_fast
    else if (std.mem.eql(u8, tag, "exact_moe"))
        .exact_moe
    else if (std.mem.eql(u8, tag, "exact_moe_rot"))
        .exact_moe_rot
    else if (std.mem.eql(u8, tag, "exact_nax"))
        .exact_nax
    else if (std.mem.eql(u8, tag, "exact_nax_fast"))
        .exact_nax_fast
    else
        return error.UnknownFITQ2Unit;
    return .{ .unit = unit, .body = try src.standalone(a, unit) };
}

/// These families' launch sources, or null for another resolver.
pub fn launchOf(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !?Launch {
    if (std.mem.startsWith(u8, d.name, "nemochonk wide ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = try @import("nemochonk_wide_sources").standalone(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "nemochonk gdp ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = try @import("nemochonk_gdp_sources").standalone(a);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "nemochonk exl3 ")) {
        if (!assemble) return @as(Launch, undefined);
        const ex = @import("nemochonk_exl3_sources");
        const is_nax = std.mem.startsWith(u8, d.name, "nemochonk exl3 nax ");
        const unit: ex.Unit = if (std.mem.indexOf(u8, d.name, " dense_prefill ") != null)
            .dense_prefill
        else if (std.mem.indexOf(u8, d.name, " moe_prefill ") != null)
            .moe_prefill
        else if (std.mem.indexOf(u8, d.name, " moe_dec ") != null)
            .moe_dec
        else if (std.mem.indexOf(u8, d.name, " moe_plan ") != null)
            .moe_plan
        else
            .dense;
        const body = try ex.standalone(a, unit, sources.nax);
        return .{
            .decl = d,
            .function = fun,
            .here = body,
            .pre_m5 = if (is_nax) "" else body,
            .language = if (is_nax) .{ 4, 0 } else null,
        };
    }
    if (std.mem.startsWith(u8, d.name, "nemochonk fitq2 ")) {
        if (!assemble) return @as(Launch, undefined);
        const s = fitq2Source(a, d.name) catch return null;
        return .{
            .decl = d,
            .function = fun,
            .here = s.body,
            .pre_m5 = if (s.unit == .bridge) s.body else "",
            .language = if (s.unit == .bridge) .{ 3, 2 } else .{ 4, 0 },
        };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 vision ")) {
        if (!assemble) return @as(Launch, undefined);
        const raw = @import("inkling2_metal").vision;
        return .{ .decl = d, .function = fun, .here = try tf.frags.source(device, a, raw), .pre_m5 = try preM5(a, "", raw) };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 dspark_units ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = @import("inkling2_metal").inkling2_dspark_units, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 units ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = @import("inkling2_metal").experts_units, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 dspark ")) {
        if (!assemble) return @as(Launch, undefined);
        const m = @import("inkling2_metal");
        const here = if (device.tensorUnits()) m.inkling2_dspark else m.inkling2_dspark_pre_m5;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = m.inkling2_dspark_pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 semiar ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("inkling2_metal").inkling2_semiar;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body, .math_functions = .precise };
    }
    if (std.mem.startsWith(u8, d.name, "metal inkling2 ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = if (std.mem.startsWith(u8, d.name, "metal inkling2 dspark "))
            @import("inkling2_metal").inkling2_dspark
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 dflash2 "))
            @import("inkling2_metal").inkling2_dflash2
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 runtime "))
            @import("inkling2_metal").runtime
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 tree "))
            @import("inkling2_metal").tree
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 small "))
            @import("inkling2_metal").small_ops
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 loop "))
            @import("inkling2_metal").loop
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 units "))
            @import("inkling2_metal").experts_units
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 experts "))
            @import("inkling2_metal").experts
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 mma tf_ink2_dense"))
            @import("inkling2_metal").dense_mma
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 dense "))
            @import("inkling2_metal").dense_tiled
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 mma tf_inkling2_loop"))
            @import("inkling2_metal").loop_mma
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 mma "))
            @import("inkling2_metal").experts_mma
        else if (std.mem.eql(u8, fun, "tf_inkling2_route_select_simd"))
            @import("inkling2_metal").route_select
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 glue "))
            @import("inkling2_metal").glue
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 sample tf_ink2_"))
            @import("inkling2_metal").sample
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 sample "))
            sources.nemotron_sample
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 affine4 "))
            @import("inkling2_metal").affine4
        else if (std.mem.startsWith(u8, d.name, "metal inkling2 prompt "))
            @import("inkling2_metal").prompt_attention
        else
            @import("inkling2_metal").attention;
        const pre_m5 = if (std.mem.startsWith(u8, d.name, "metal inkling2 prompt ")) @import("inkling2_metal").prompt_attention_pre_m5 else body;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "lfm2 masked prompt ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = try tf.lfm2_moe.source.prompt(device, a, true);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "flashnext tfq3 ")) {
        if (!assemble) return @as(Launch, undefined);
        const tfq3 = tf.flashnext_replay.tfq3;
        return .{ .decl = d, .function = fun, .here = try tfq3.buildSource(a, device.tensorUnits()), .pre_m5 = try tfq3.buildSource(a, false) };
    }
    if (std.mem.startsWith(u8, d.name, "tree round picks ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.core_tree_round, .pre_m5 = sources.core_tree_round };
    }
    if (std.mem.startsWith(u8, d.name, "metal lfm2 ")) {
        if (!assemble) return @as(Launch, undefined);
        return .{ .decl = d, .function = fun, .here = sources.lfm2, .pre_m5 = sources.lfm2 };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling route ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("ling_metal").route;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling mla ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("ling_metal").mla;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling csa ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("ling_metal").csa_indexer;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling dspark ")) {
        if (!assemble) return @as(Launch, undefined);
        const drawn = std.mem.startsWith(u8, d.name, "metal ling dspark draw ");
        const body = if (drawn) sources.nemotron_sample else @import("ling_metal").dspark;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling moe_fp8_nax ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("ling_metal").moe_fp8_nax;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = "" };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling tfq6 ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = try @import("metal_ling_tfq6_controls.zig").source(fun);
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "metal ling window ")) {
        if (!assemble) return @as(Launch, undefined);
        const body = @import("metal_ling_window.zig").sourceOf(fun) orelse return error.UnknownLaunch;
        return .{ .decl = d, .function = fun, .here = body, .pre_m5 = body };
    }
    if (std.mem.startsWith(u8, d.name, "nemotron paged ")) {
        if (!assemble) return @as(Launch, undefined);
        return try pagedLaunch(a, device, d, fun);
    }
    if (std.mem.startsWith(u8, d.name, "nemotron attention ")) {
        if (!assemble) return @as(Launch, undefined);
        return try attentionLaunch(a, device, d, fun);
    }
    if (std.mem.startsWith(u8, d.name, "minimax_m3 ")) {
        if (!assemble) return @as(Launch, undefined);
        const t = try @import("metal_minimax.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "uocr ")) {
        if (!assemble) return @as(Launch, undefined);
        const t = try @import("metal_uocr.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "ricursive ")) {
        if (!assemble) return @as(Launch, undefined);
        const t = try @import("metal_ricursive_all.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "spark25 attention ")) {
        if (!assemble) return @as(Launch, undefined);
        const t = try @import("metal_spark25_attention.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "gemma4 ") and std.mem.indexOf(u8, d.name, " attention ") != null) {
        if (!assemble) return @as(Launch, undefined);
        const t = try @import("metal_gemma4_attention.zig").limitsText(a, device, d.name);
        return .{ .decl = d, .function = fun, .here = t.here, .pre_m5 = t.pre_m5 };
    }
    if (std.mem.startsWith(u8, d.name, "drama3 ")) {
        if (!assemble) return @as(Launch, undefined);
        const text_d3 = try @import("metal_drama3.zig").source(a, d.name);
        return .{ .decl = d, .function = fun, .here = text_d3, .pre_m5 = text_d3 };
    }
    return null;
}
