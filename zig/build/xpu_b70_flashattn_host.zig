//! Host tests for the Intel Arc Pro B70 / Xe2 lossless F16/BF16 FlashAttention decode path.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const host = b.graph.host;
    const ze = b.createModule(.{
        .root_source_file = b.path("zig/src/xpu/ze.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    const core = b.createModule(.{
        .root_source_file = b.path("zig/src/core/root.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
    });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, host));
    const kopts = b.addOptions();
    kopts.addOption(bool, "with_kernels", false);
    kopts.addOption(bool, "dpas", true);
    const xpu = b.createModule(.{
        .root_source_file = b.path("zig/src/xpu/root.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "ze", .module = ze },
            .{ .name = "core", .module = core },
        },
    });
    xpu.addOptions("kernel_options", kopts);
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/xpu/b70_flash_attn_decode.cl"), "b70_flash_attn_decode.cl");
    const cl_src = b.createModule(.{
        .root_source_file = files.add("xpu_b70_flashattn_cl.zig", "pub const source = @embedFile(\"b70_flash_attn_decode.cl\");\n"),
    });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/xpu/b70_flash_attn_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "ze", .module = ze },
            .{ .name = "xpu_b70_flashattn_cl", .module = cl_src },
        },
    });
    const family_root = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron/xpu_b70_attn_test.zig"),
        .target = host,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "xpu", .module = xpu },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    const run_family = b.addRunArtifact(b.addTest(.{ .root_module = family_root }));
    const step = b.step("test-xpu-b70-flashattn-host", "Arc Pro B70 / Xe2 F16/BF16 split-KV FlashAttention planner, oracle, shader, and Nemotron wiring tests");
    step.dependOn(&run.step);
    step.dependOn(&run_family.step);
    all.dependOn(step);
}
