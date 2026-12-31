//! The Qwen4 Vulkan program's SPIR-V images: the one list of names, sources and defines, and the module embedding them.
const std = @import("std");

const Image = struct { name: []const u8, src: []const u8, defines: []const []const u8 = &.{} };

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
};

/// `dir`'s images, else this tree's compiled with `glslang`, else empty ones, which the runtime refuses.
pub fn module(b: *std.Build, dir: ?[]const u8, glslang: ?[]const u8) *std.Build.Module {
    const kernels = b.path("zig/kernels/vulkan");
    const files = b.addWriteFiles();
    var declarations: []const u8 = "";
    for (images) |image| {
        const file = b.fmt("{s}.spv", .{image.name});
        if (dir) |path| {
            _ = files.addCopyFile(.{ .cwd_relative = b.pathJoin(&.{ path, file }) }, file);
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
    return b.createModule(.{ .root_source_file = files.add("qwen4_spirv.zig", declarations) });
}

/// Every image has a readable entry point and workgroup size, and no two alike: a misspelled define repeats one.
pub fn tests(b: *std.Build, vulkan: *std.Build.Module, spirv: *std.Build.Module) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/vulkan/qwen4_images_host.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "vulkan", .module = vulkan }, .{ .name = "qwen4_spirv", .module = spirv } } });
    b.step("test-qwen4-vulkan-images-host", "Qwen4's Vulkan images: distinct compute modules with an entry point and workgroup size, without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
}
