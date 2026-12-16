const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const limits = contract.limits;
pub const MathFunctions = enum { fast, precise };

/// A registered pipeline's declaration, function, source here, pre-M5 source (empty: none) and non-MLX language.
pub const Launch = struct { decl: limits.MetalLaunch, function: []const u8, here: []const u8, pre_m5: []const u8, language: ?[2]u32 = null, precise: bool = false };

/// The pipeline under the language its loader compiles with.
fn pipeline(device: mtl.Device, l: Launch) !mtl.Pipeline {
    if (l.precise) {
        var opts = mtl.CompileOptions.mlx();
        opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, l.here, opts);
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, l.function, false);
    }
    const v = l.language orelse return rig_.pipeline(device, l.here, l.function);
    const lib = try mtl.Library.fromSource(device, l.here, .{ .language = mtl.types.languageVersion(v[0], v[1]) });
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, l.function, false);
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
