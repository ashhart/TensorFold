//! Nanbeige4.3-3B on XPU: its module, host tests, and the contract program with its controls (cl_edit.zig edits).
const std = @import("std");
const xpu = @import("xpu.zig");

/// Nanbeige4.3-3B's forward and engine on the runtime module `xpu` (its config and inventory read core).
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, x: *std.Build.Module) *std.Build.Module {
    const m = b.createModule(.{ .root_source_file = b.path("zig/src/families/nanbeige43/xpu.zig"), .target = target, .optimize = optimize, .link_libc = true });
    m.addImport("xpu", x);
    m.addImport("core", x.import_table.get("core") orelse @panic("nanbeige43 module: the xpu module imports core"));
    return m;
}

/// The refusal tests in the XPU sources module and the model's own host tests, without devices.
pub fn hostTests(b: *std.Build, step: *std.Build.Step, sources: *std.Build.Module, x: *std.Build.Module) void {
    const refusal = b.addRunArtifact(b.addTest(.{ .root_module = sources, .filters = &.{"nanbeige refusal:"} }));
    b.step("test-nanbeige43-xpu-refusal-host", "The XPU open refuses Nanbeige4.3-3B's BF16 and FP8 releases and a context past 2048 by name, without devices").dependOn(&refusal.step);
    step.dependOn(&refusal.step);
    const model = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, .debug, x) }));
    b.step("test-nanbeige43-xpu-host", "Nanbeige4.3-3B's XPU load refuses formats and contexts before the runtime; its timing stream's KV").dependOn(&model.step);
    step.dependOn(&model.step);
}

/// A control's image: `image`'s source and options with each edit applied once.
const Control = struct { name: []const u8, image: []const u8, edits: []const [2][]const u8 };

/// The names here are the test's `Mutation` tags: a missing image is a compile error there.
pub const controls = [_]Control{
    .{ .name = "w4_zero_nibble", .image = "nanbeige43", .edits = &.{.{ ">> (4 * (o % 8))) & 15u);", ">> (4 * (7 - o % 8))) & 15u);" }} },
    .{ .name = "w4_code_offset", .image = "nanbeige43", .edits = &.{.{ "bfr((float)((int)(word & 15u) - zp) * sc)", "bfr((float)((int)(word & 15u) - 8 - zp) * sc)" }} },
    .{ .name = "w8_unsigned", .image = "nanbeige43", .edits = &.{.{ "bfr((float)((int)(word & 255u) - 128) * sc)", "bfr((float)((int)(word & 255u)) * sc)" }} },
    .{ .name = "mv_blocks_reversed", .image = "nanbeige43", .edits = &.{.{ "acc[q] += sub_group_broadcast(part[q], j);", "acc[q] += sub_group_broadcast(part[q], live - 1 - j);" }} },
    .{ .name = "head_pairs_swapped", .image = "nanbeige43", .edits = &.{.{ "    return (float4)(bf(v.s0), bf(v.s1), bf(v.s2), bf(v.s3));", "    return (float4)(bf(v.s1), bf(v.s0), bf(v.s3), bf(v.s2));" }} },
    .{ .name = "rope_turns_back", .image = "nanbeige43", .edits = &.{.{ "dst[i] = to_bf(bfr(a * c) + bfr(-b * s));", "dst[i] = to_bf(bfr(a * c) + bfr(b * s));" }} },
    .{ .name = "rope_k_angle_row", .image = "nanbeige43", .edits = &.{.{ "kc + ((ulong)p * nkv + h) * HD, inv, p);", "kc + ((ulong)p * nkv + h) * HD, inv, r);" }} },
    .{ .name = "attn_reads_ahead", .image = "lfm3_gq6", .edits = &.{.{ "const uint hi = min(p + 1, lo + chunk);", "const uint hi = lo + chunk;" }} },
    .{ .name = "attn_wrong_group", .image = "lfm3_gq6", .edits = &.{.{ "const uint base = ((k % ring) * nkv + kvh) * HD + lane * 8;", "const uint base = ((k % ring) * nkv + (kvh + 1) % nkv) * HD + lane * 8;" }} },
    .{ .name = "rms_no_weight", .image = "lfm3_gq6", .edits = &.{.{ "to_bf(bf(w[lid + 256 * k]) * bfr(v[k] * rs));", "to_bf(bfr(v[k] * rs));" }} },
    .{ .name = "swiglu_swapped", .image = "lfm3_gq6", .edits = &.{
        .{ "const float x = bf(a[i]);", "const float x = bf(b[i]);" },
        .{ "out[i] = to_bf(bfr(x / (1.0f + exp(-x))) * bf(b[i]));", "out[i] = to_bf(bfr(x / (1.0f + exp(-x))) * bf(a[i]));" },
    } },
};

/// tf-xpu-nanbeige43_fwd-test and the contract program, in `xpu-tests`: the controls' images in their own module.
pub fn deviceTests(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, x: *std.Build.Module, core: *std.Build.Module, step: *std.Build.Step, cl: xpu.Ocloc) void {
    const fwd = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/nanbeige43_fwd.zig"), .target = target, .optimize = optimize, .link_libc = true });
    fwd.addImport("xpu", x);
    fwd.addImport("core", core);
    fwd.addImport("nanbeige43_xpu", module(b, target, optimize, x));
    step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-nanbeige43_fwd-test", .root_module = fwd }), .{}).step);
    const editor = b.addExecutable(.{ .name = "cl_edit", .root_module = b.createModule(.{ .root_source_file = b.path("zig/build/cl_edit.zig"), .target = b.graph.host, .optimize = .ReleaseSafe }) });
    const files = b.addWriteFiles();
    var decls: std.ArrayList(u8) = .empty;
    for (controls) |ctl| {
        const k = xpu.kernelNamed(ctl.image);
        const edit = b.addRunArtifact(editor);
        edit.addFileArg(b.path(b.fmt("zig/kernels/xpu/{s}.cl", .{k.src orelse k.name})));
        const src = edit.addOutputFileArg(b.fmt("{s}.cl", .{ctl.name}));
        for (ctl.edits) |e| edit.addArgs(&e);
        var named = k;
        named.name = b.fmt("nb_{s}", .{ctl.name});
        _ = files.addCopyFile(xpu.spirvOf(b, cl.ocloc, cl.device, cl.dpas, named, src), b.fmt("{s}.spv", .{ctl.name}));
        decls.print(b.allocator, "pub const {s} align(16) = @embedFile(\"{s}.spv\").*;\n", .{ ctl.name, ctl.name }) catch @panic("OOM");
    }
    const images = b.createModule(.{ .root_source_file = files.add("nanbeige43_contract_images.zig", decls.items), .target = target, .optimize = optimize });
    const mod = b.createModule(.{ .root_source_file = b.path("zig/tests/xpu/nanbeige43_contract.zig"), .target = target, .optimize = optimize, .link_libc = true });
    mod.addImport("xpu", x);
    mod.addImport("core", core);
    mod.addImport("nanbeige43_contract_images", images);
    step.dependOn(&b.addInstallArtifact(b.addExecutable(.{ .name = "tf-xpu-nanbeige43_contract-test", .root_module = mod }), .{}).step);
}
