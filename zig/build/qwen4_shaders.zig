//! The Qwen4 Vulkan program's SPIR-V images: the one list of names, sources and defines, and the module embedding them.
const std = @import("std");

const Image = struct { name: []const u8, src: []const u8, defines: []const []const u8 = &.{}, optional: bool = false };

pub const images = [_]Image{
    .{ .name = "dense", .src = "qwen4_bf16_projection.comp" },
    .{ .name = "hc_sum", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_SUM"} },
    .{ .name = "hc_norm", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_NORM"} },
    .{ .name = "hc_mix", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_MIX"} },
    .{ .name = "hc_activation", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_ACTIVATION"} },
    .{ .name = "hc_writeback", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_WRITEBACK"} },
    .{ .name = "hc_swiglu", .src = "qwen4_hc.comp", .defines = &.{"-DQ4_HC_SWIGLU"} },
    .{ .name = "ple_gate", .src = "qwen4_ple.comp", .defines = &.{"-DQ4_PLE_GATE"} },
    .{ .name = "ple_conv", .src = "qwen4_ple.comp", .defines = &.{"-DQ4_PLE_CONV"} },
    .{ .name = "gdn_prepare", .src = "qwen4_gdn.comp", .defines = &.{"-DQ4_GDN_PREPARE"} },
    .{ .name = "gdn_recurrence", .src = "qwen4_gdn.comp", .defines = &.{"-DQ4_GDN_RECURRENCE"} },
    .{ .name = "gdn_output", .src = "qwen4_gdn.comp", .defines = &.{"-DQ4_GDN_OUTPUT"} },
    .{ .name = "qsa_prepare", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_PREPARE"} },
    .{ .name = "qsa_pool", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_POOL"} },
    .{ .name = "qsa_score", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_SCORE"} },
    .{ .name = "qsa_select", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_SELECT"} },
    .{ .name = "qsa_parts", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_PARTS"} },
    .{ .name = "qsa_merge", .src = "qwen4_qsa.comp", .defines = &.{"-DQ4_QSA_MERGE"} },
    .{ .name = "tfq6_prepare_bf16", .src = "tfq6_a8_prepare.comp" },
    .{ .name = "tfq6_prepare_f32", .src = "tfq6_a8_prepare.comp", .defines = &.{"-DACT_F32"} },
    .{ .name = "tfq6_project_bf16", .src = "tfq6_a8_project.comp", .defines = &.{"-DOUT_BF16"} },
    .{ .name = "tfq6_project_f32", .src = "tfq6_a8_project.comp" },
    .{ .name = "route", .src = "qwen4_moe.comp", .defines = &.{"-DQWEN4_ROUTE"} },
    .{ .name = "mix", .src = "qwen4_moe.comp", .defines = &.{"-DQWEN4_MIX"} },
    .{ .name = "expert_act", .src = "qwen4_moe.comp", .defines = &.{"-DQWEN4_TFQ6_SWIGLU"} },
    .{ .name = "finite_logits", .src = "finite_logits.comp" },
    .{ .name = "argreduce_chunk", .src = "argreduce_chunk.comp", .defines = &.{"-DUSE_BF16"} },
    .{ .name = "argreduce_combine", .src = "argreduce_combine.comp" },
    .{ .name = "ple_gate_shuffle", .src = "qwen4_ple.comp", .defines = &.{ "-DQ4_PLE_GATE", "-DQ4_PLE_SHUFFLE" } },
    .{ .name = "nvfp4_experts", .src = "qwen4_nvfp4_experts.comp", .optional = true },
};

pub const DirAction = enum { copy, absent_optional };

fn hasFile(io: std.Io, path: []const u8) bool {
    return if (std.Io.Dir.cwd().access(io, path, .{})) |_| true else |_| false;
}

/// Decides whether a precompiled shader folder provides `image` or omits an optional image cleanly.
pub fn resolveImage(io: std.Io, image: Image, full_path: []const u8, optional_absent: *bool) DirAction {
    if (image.optional and !hasFile(io, full_path)) {
        optional_absent.* = true;
        return .absent_optional;
    }
    return .copy;
}

var warned_missing_optional: bool = false;

/// Returns true only on the first absent optional image so multi-target builds warn once.
pub fn shouldWarnMissingOptional(warned: *bool) bool {
    if (warned.*) return false;
    warned.* = true;
    return true;
}

/// Formats the warning logged when a precompiled 29-image shader folder omits an optional SPIR-V file.
pub fn missingOptionalWarning(buf: []u8, file: []const u8, path: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "qwen4-ultra-shaders: optional {s} is absent in {s}; ModelOpt NVFP4 checkpoints will be refused at runtime (TFP6 unaffected)", .{ file, path });
}

/// `dir`'s images (29-image folders omit optional `nvfp4_experts.spv` with a warning), `glslang`, or empty stubs.
pub fn module(b: *std.Build, dir: ?[]const u8, glslang: ?[]const u8) *std.Build.Module {
    const kernels = b.path("zig/kernels/vulkan");
    const files = b.addWriteFiles();
    var declarations: []const u8 = "";
    var optional_absent: bool = false;
    for (images) |image| {
        const file = b.fmt("{s}.spv", .{image.name});
        if (dir) |path| {
            const full = b.pathJoin(&.{ path, file });
            switch (resolveImage(b.graph.io, image, full, &optional_absent)) {
                .absent_optional => {
                    _ = files.add(file, "");
                    if (shouldWarnMissingOptional(&warned_missing_optional)) {
                        var msg_buf: [512]u8 = undefined;
                        if (missingOptionalWarning(&msg_buf, file, path)) |msg| {
                            std.log.warn("{s}", .{msg});
                        } else |_| {
                            std.log.warn("qwen4-ultra-shaders: optional {s} is absent; ModelOpt NVFP4 checkpoints will be refused at runtime (TFP6 unaffected)", .{file});
                        }
                    }
                },
                .copy => _ = files.addCopyFile(.{ .cwd_relative = full }, file),
            }
        } else if (glslang) |compiler| {
            const run = b.addSystemCommand(&.{ compiler, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-I." });
            run.setCwd(kernels);
            run.addFileInput(kernels.path(b, "tfq6_a8_common.glsl"));
            run.addArgs(image.defines);
            run.addArg("-o");
            _ = files.addCopyFile(run.addOutputFileArg(file), file);
            run.addFileArg(kernels.path(b, image.src));
        } else _ = files.add(file, "");
        declarations = b.fmt("{s}pub const {s} align(4) = @embedFile(\"{s}\").*;\n", .{ declarations, image.name, file });
    }
    const opts = b.addOptions();
    opts.addOption(bool, "nvfp4_experts_absent", optional_absent);
    return b.createModule(.{
        .root_source_file = files.add("qwen4_spirv.zig", declarations),
        .imports = &.{.{ .name = "qwen4_spirv_meta", .module = opts.createModule() }},
    });
}

/// Every present image has an entry point and workgroup size, and no two alike: a misspelled define repeats one.
pub fn tests(b: *std.Build, vulkan: *std.Build.Module, spirv: *std.Build.Module) void {
    const meta = spirv.import_table.get("qwen4_spirv_meta").?;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/vulkan/qwen4_images_host.zig"),
        .target = b.graph.host,
        .imports = &.{
            .{ .name = "vulkan", .module = vulkan },
            .{ .name = "qwen4_spirv", .module = spirv },
            .{ .name = "qwen4_spirv_meta", .module = meta },
        },
    });
    const shader_mod = b.createModule(.{
        .root_source_file = b.path("zig/build/qwen4_shaders.zig"),
        .target = b.graph.host,
    });
    const step = b.step("test-qwen4-vulkan-images-host", "Qwen4's Vulkan images: distinct compute modules with an entry point and workgroup size, without a GPU");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shader_mod })).step);
}

test "Vulkan NVFP4 pool qwen4_shaders distinguishes absent optional image from present or required images" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);

    const required = images[0];
    const optional = images[images.len - 1];
    try t.expect(!required.optional);
    try t.expect(optional.optional);
    try t.expectEqualStrings("nvfp4_experts", optional.name);

    const req_path = try std.fs.path.join(t.allocator, &.{ dir, "dense.spv" });
    defer t.allocator.free(req_path);
    const opt_path = try std.fs.path.join(t.allocator, &.{ dir, "nvfp4_experts.spv" });
    defer t.allocator.free(opt_path);

    // Missing required image is never treated as optional.
    var absent = false;
    try t.expectEqual(DirAction.copy, resolveImage(t.io, required, req_path, &absent));
    try t.expect(!absent);

    // 29-image directory (nvfp4_experts.spv absent): optional image resolves as absent_optional and sets flag.
    try t.expectEqual(DirAction.absent_optional, resolveImage(t.io, optional, opt_path, &absent));
    try t.expect(absent);

    // Present 0-byte (corrupt) nvfp4_experts.spv is copied (never skipped as absent) so validation rejects it.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "nvfp4_experts.spv", .data = "" });
    absent = false;
    try t.expectEqual(DirAction.copy, resolveImage(t.io, optional, opt_path, &absent));
    try t.expect(!absent);

    // Warning gate fires once per build invocation and formats an actionable runtime message.
    var warned = false;
    try t.expect(shouldWarnMissingOptional(&warned));
    try t.expect(!shouldWarnMissingOptional(&warned));
    var buf: [512]u8 = undefined;
    const msg = try missingOptionalWarning(&buf, "nvfp4_experts.spv", "/shaders");
    try t.expectEqualStrings(
        "qwen4-ultra-shaders: optional nvfp4_experts.spv is absent in /shaders; ModelOpt NVFP4 checkpoints will be refused at runtime (TFP6 unaffected)",
        msg,
    );
}
