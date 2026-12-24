//! BF16 prompt scratch envelopes and contract registrations without a GPU.
const std = @import("std");
const runtime = @import("cuda.zig").runtime;

pub fn steps(b: *std.Build, cuda: *std.Build.Module, core: *std.Build.Module, step: *std.Build.Step) void {
    const host = b.graph.host;
    const sk1 = b.step("test-qmmf-sk1-host", "Exact Qwen NVFP4 physical SK1 launch, flag and reduction controls without a GPU");
    for ([_][]const u8{ "qmmf_sk1_env_test.zig", "qmmf_sk1_host.zig" }) |file| {
        const m = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/cuda/{s}", .{file})), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
        sk1.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"QMMF SK1:"} })).step);
    }
    step.dependOn(sk1);

    const prefill = b.step("test-nvfp4-prefill-host", "Qwen opt-in prompt loader, launch ABI, flags and pending records");
    for ([_][]const u8{ "nvfp4_prefill_env_test.zig", "nvfp4_prefill_host.zig", "nvfp4_prefill_schedule_test.zig", "contract_nvfp4_prefill.zig" }) |file| {
        const m = b.createModule(.{ .root_source_file = b.path(b.fmt("zig/tests/cuda/{s}", .{file})), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
        prefill.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"NVFP4 prefill:"} })).step);
    }
    step.dependOn(prefill);
    @import("w4a16_gate_up_host.zig").cross(b, cuda, core);
    const compiled = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/nvfp4_prefill_compile.zig"), .target = host, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } } });
    const object = b.addObject(.{ .name = "nvfp4-prefill-contract", .root_module = compiled });
    _ = object.getEmittedBin();
    b.step("check-nvfp4-prefill-contract-host", "Emit actual V2 CUDA contract hooks and registrations without device execution").dependOn(&object.step);

    const isolation = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/qmmf_fused_split_host.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    }) }));
    b.top_level_steps.get("test-flashnext-fused-split-host").?.step.dependOn(&isolation.step);
    const prompt_scratch = b.step("test-qmmf-prompt-scratch-host", "BF16 prompt scratch bounds in Debug and ReleaseFast without a GPU");
    for ([_]std.builtin.OptimizeMode{ .debug, .fast }) |optimize| {
        const tests = b.createModule(.{
            .root_source_file = b.path("zig/tests/cuda/qmmf_prompt_tests.zig"),
            .target = host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "cuda", .module = runtime(b, host, optimize, &.{}) }},
        });
        prompt_scratch.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = tests, .filters = &.{"qmmf prompt scratch"} })).step);
    }
    step.dependOn(prompt_scratch);
    const qmmf_prompt_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_qmmf_prompt.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    }), .filters = &.{"qmmf prompt contract"} }));
    b.step("test-qmmf-prompt-contract-host", "BF16 K64 and K32 prompt instances, controls and limits without a GPU").dependOn(&qmmf_prompt_contract.step);
    step.dependOn(&qmmf_prompt_contract.step);
    const qmmf_skinny_contract = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_qmmf_skinny_host.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } },
    }) }));
    b.step("test-qmmf-skinny-contract-host", "Skinny BF16 GEMV and fused shared SwiGLU contract compile, stress witness and pending records without a GPU").dependOn(&qmmf_skinny_contract.step);
    step.dependOn(&qmmf_skinny_contract.step);
    const dots_shapes = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/qmmf_dots_prompt_test.zig"),
        .target = host,
        .link_libc = true,
        .imports = &.{.{ .name = "cuda", .module = cuda }},
    }) }));
    b.step("test-qmmf-dots-prompt-host", "The dots.mocr prompt shapes the dense engine serves stay prompt-eligible without a GPU").dependOn(&dots_shapes.step);
    step.dependOn(&dots_shapes.step);
}
