const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const limits = contract.limits;
pub const MathFunctions = enum { fast, precise };

/// A registered pipeline's declaration, function, source here, pre-M5 source (empty: none) and non-MLX language.
pub const Launch = struct { decl: limits.MetalLaunch, function: []const u8, here: []const u8, pre_m5: []const u8, language: ?[2]u32 = null, math_functions: MathFunctions = .fast };

/// The pipeline under the language its loader compiles with.
fn pipeline(device: mtl.Device, l: Launch) !mtl.Pipeline {
    var options = mtl.CompileOptions.mlx();
    if (l.language) |v| options.language = mtl.types.languageVersion(v[0], v[1]);
    options.math_functions = switch (l.math_functions) {
        .fast => .fast,
        .precise => .precise,
    };
    return rig_.pipelineWith(device, l.here, l.function, options);
}

/// The pre-M5 text of a source that includes nax.h (frags.source's branch for GPUs without tensor units).
pub fn preM5(a: std.mem.Allocator, head: []const u8, text: []const u8) ![]u8 {
    const body = try std.mem.replaceOwned(u8, a, text, "#include \"../nax.h\"", sources.nax);
    defer a.free(body);
    return std.mem.concat(a, u8, &.{ head, "#define TF_SIMD_FRAGS 1\n", body });
}

/// A Bolt op's source: a norm by its key beside Lightning's, else the engine's prefill op file its label names.
pub fn boltSource(name: []const u8) ![]const u8 {
    const in = std.mem.indexOf;
    if (in(u8, name, " norm ") != null) {
        const key = if (in(u8, name, " group norm ") != null) "group_norm_xs_bolt_16" else if (in(u8, name, "add_norm_moe") != null) "add_norm_moe_xs_bolt" else "add_norm_xs_bolt";
        for (sources.nemotron.all) |k| if (std.mem.eql(u8, k.key, key)) return k.source;
        return error.UnknownLaunch;
    }
    const file = if (in(u8, name, " gemv ") != null) "gemv_ops" else if (in(u8, name, " combine ") != null) "elementwise" else if (in(u8, name, " route ") != null) "route" else return error.UnknownLaunch;
    for (sources.prefill) |f| if (std.mem.eql(u8, f.name, file)) return f.text;
    return error.UnknownLaunch;
}

/// Main's Nemotron attention library as kernels.zig and prefill_kernels.zig build it here, and before the M5.
pub fn attentionLaunch(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8) !Launch {
    const tensor = device.tensorUnits();
    std.debug.print("FORM limits {s}: {s}\n", .{ d.name, if (tensor) "tensor-op source as written" else "SIMD rewrite" });
    if (std.mem.indexOf(u8, d.name, " partial ") != null or std.mem.indexOf(u8, d.name, " merge ") != null) {
        const text = for (sources.nemotron.all) |k| {
            if (std.mem.eql(u8, k.function, fun)) break k.source;
        } else return error.UnknownLaunch;
        const pre = if (std.mem.indexOf(u8, d.name, " partial ") != null) try tf.nemotron.simd_attention.layout(a, text) else text;
        const here = if (tensor) text else if (std.mem.indexOf(u8, d.name, " partial ") != null) try tf.nemotron.simd_attention.forGeneration(a, device.generation(), text) else pre;
        return .{ .decl = d, .function = fun, .here = here, .pre_m5 = pre };
    }
    if (std.mem.indexOf(u8, d.name, " tree ") != null) {
        const pre = try std.mem.concat(a, u8, &.{ "#define TF_SIMD_LAYOUT 1\n", sources.nemotron_tree });
        return .{ .decl = d, .function = fun, .here = if (tensor) sources.nemotron_tree else pre, .pre_m5 = pre };
    }
    if (std.mem.indexOf(u8, d.name, " prompt ") != null) {
        const file = if (std.mem.indexOf(u8, fun, "kv_put") != null) "glue" else "attention_nax";
        const text = for (sources.prefill) |f| {
            if (std.mem.eql(u8, f.name, file)) break f.text;
        } else return error.UnknownLaunch;
        const pre = try preM5(a, "", text);
        return .{ .decl = d, .function = fun, .here = if (tensor) try tf.frags.source(device, a, text) else pre, .pre_m5 = pre };
    }
    return .{ .decl = d, .function = fun, .here = sources.nemotron_glue, .pre_m5 = sources.nemotron_glue };
}

/// A Nemotron paged twin's library as its loader would build it here, and before the M5.
pub fn pagedLaunch(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8) !Launch {
    const paged = sources.nemotron_paged;
    const tensor = device.tensorUnits();
    std.debug.print("FORM limits {s}: {s}\n", .{ d.name, if (tensor) "tensor-op source as written" else "SIMD rewrite" });
    if (std.mem.indexOf(u8, d.name, " partial ") != null) {
        const pre = try tf.nemotron.simd_attention.rewrite(a, paged.partial);
        return .{ .decl = d, .function = fun, .here = if (tensor) paged.partial else pre, .pre_m5 = pre };
    }
    if (std.mem.indexOf(u8, d.name, " tail ") != null) {
        const pre = try std.mem.concat(a, u8, &.{ "#define TF_SIMD_LAYOUT 1\n", paged.tree });
        return .{ .decl = d, .function = fun, .here = if (tensor) paged.tree else pre, .pre_m5 = pre };
    }
    if (std.mem.indexOf(u8, d.name, " prompt ") != null) {
        const pre = try preM5(a, "", paged.prefill);
        return .{ .decl = d, .function = fun, .here = if (tensor) try tf.frags.source(device, a, paged.prefill) else pre, .pre_m5 = pre };
    }
    return .{ .decl = d, .function = fun, .here = paged.glue, .pre_m5 = paged.glue };
}

/// One launch on this GPU: the pipeline's own thread limit and threadgroup bytes against its declaration.
pub fn onThisGpu(a: std.mem.Allocator, device: mtl.Device, l: Launch, control: bool) !usize {
    if (std.mem.indexOf(u8, l.here, "TF_ATTN_PV_FP32") != null) {
        const full = std.mem.indexOf(u8, l.here, tf.frags.precision.define) != null;
        std.debug.print("PRECISION limits {s}: shared P x V library {s}\n", .{ l.decl.name, if (full) "fp32" else "legacy" });
    }
    const p = pipeline(device, l) catch |err| {
        std.debug.print("{s} {s}: no pipeline on this GPU ({t})\n", .{ if (control) "RED " else "FAIL", l.decl.name, err });
        return 1;
    };
    defer p.deinit();
    _ = a;
    const most = p.maxThreads();
    const tg = rig_.tgMemory(p);
    const cap = mtl.objc.msg(usize, device.id, "maxThreadgroupMemoryLength", .{});
    var n: usize = 0;
    if (most < l.decl.threads and !l.decl.adapts) n += 1;
    if (tg > l.decl.tg_memory or tg + l.decl.dynamic > cap) n += 1;
    const word = if (n == 0) "PASS" else if (control) "RED " else "FAIL";
    std.debug.print("{s} limits here {s}: {d} threads launched, the pipeline takes {d}; {d} threadgroup bytes and {d} set (declared at most {d}, the GPU's most {d})\n", .{ word, l.decl.name, l.decl.threads, most, tg, l.decl.dynamic, l.decl.tg_memory, cap });
    return n;
}

/// Resolves a registered exact-rounded FITQ 2.0 Metal launch to its dense or grouped-MoE library source.
pub fn fitq2ExactNaxLaunch(d: limits.MetalLaunch, fun: []const u8) Launch {
    const is_moe = std.mem.indexOf(u8, d.name, " MOE ") != null;
    const is_nax = std.mem.startsWith(u8, d.name, "Metal FITQ2 NAX ");
    const src = if (is_moe) sources.core_fitq2_exact_nax_moe else sources.core_fitq2_exact_nax;
    return .{
        .decl = d,
        .function = fun,
        .here = src,
        .pre_m5 = if (is_nax) "" else src,
        .language = if (is_nax) .{ 4, 0 } else .{ 3, 2 },
        .math_functions = .precise,
    };
}

/// Resolves a registered FITQ 2.0 Metal launch to its MSL 3.2 lossless decode GEMV library source.
pub fn fitq2Launch(d: limits.MetalLaunch, fun: []const u8) Launch {
    const src = if (std.mem.startsWith(u8, fun, "tf_fitq2_moe_")) sources.core_fitq2_moe_gemv else sources.core_fitq2_gemv;
    return .{ .decl = d, .function = fun, .here = src, .pre_m5 = src, .language = .{ 3, 2 }, .math_functions = .precise };
}

/// Resolves a Gemma EXLR8 launch to its glue or gemma4_exlr8 Metal source.
pub fn gemmaExlr8Launch(a: std.mem.Allocator, d: limits.MetalLaunch, fun: []const u8) !Launch {
    const text = if (std.mem.eql(u8, fun, "gemma_embed")) try tf.gemma4.kernels.glueSource(a, tf.gemma4.config.e4b, false, false, 16) else sources.gemma4_exlr8;
    return .{ .decl = d, .function = fun, .here = text, .pre_m5 = text };
}

/// Resolves a core EXLR8 launch (decode or prompt, sparse or dense) to its Metal source.
pub fn exlr8Launch(a: std.mem.Allocator, device: mtl.Device, d: limits.MetalLaunch, fun: []const u8) !Launch {
    const prompt = std.mem.eql(u8, fun, "tf_exlr8_prompt") or std.mem.eql(u8, fun, "tf_exlr8_dense_prompt");
    const dense = std.mem.startsWith(u8, fun, "tf_exlr8_dense");
    const text = if (prompt) try std.mem.concat(a, u8, if (dense)
        &.{ sources.core_exlr8_dense, sources.core_exlr8_dense_prompt }
    else
        &.{ sources.core_exlr8_projection, sources.core_exlr8_prompt }) else if (dense) sources.core_exlr8_dense else sources.core_exlr8_projection;
    return .{ .decl = d, .function = fun, .here = if (prompt) try tf.frags.source(device, a, text) else text, .pre_m5 = if (prompt) try preM5(a, "", text) else text };
}

/// Resolves a registered dory Metal launch, validating its prefix even when assemble is false.
pub fn doryLaunch(a: std.mem.Allocator, d: limits.MetalLaunch, fun: []const u8, comptime assemble: bool) !Launch {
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

/// Resolves a registered qwen27 prompt launch to its grouped Metal attention source.
pub fn qwen27PromptLaunch(a: std.mem.Allocator, d: limits.MetalLaunch, fun: []const u8) !Launch {
    const causal = std.mem.indexOf(u8, d.name, " tensor ") != null;
    const units = std.mem.indexOf(u8, d.name, " m5 ") != null or causal;
    const paged = std.mem.indexOf(u8, d.name, " paged ") != null;
    const form = for (contract.q27_prompt.forms) |f| {
        if (std.mem.indexOf(u8, d.name, f.tag) != null) break f;
    } else if (causal) contract.q27_prompt.forms[0] else return error.UnknownLaunch;
    const text_here = try tf.qwen27.simd_attention.grouped(a, units, true, form.group, form.kv_heads, paged);
    return .{ .decl = d, .function = fun, .here = text_here, .pre_m5 = if (units) "" else text_here };
}
