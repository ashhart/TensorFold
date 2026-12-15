//! test-cuda-gemma4-fused-ple-gather-host: the opt-in fused per-layer gather's contract, launcher and kernel source.
const std = @import("std");

pub fn steps(b: *std.Build, host: std.Build.ResolvedTarget, gemma: *std.Build.Module, all: *std.Build.Step) void {
    const step = b.step("test-cuda-gemma4-fused-ple-gather-host", "Fused Gemma 4 per-layer gather: bit-exact contract, faults, setting, launcher and kernels as host C++");
    // the core contract: fused equals unfused on E2B and E4B, and every fault by name
    const draws = b.createModule(.{ .root_source_file = b.path("zig/src/core/gemma4_ple_gather_test.zig"), .target = host, .optimize = .debug });
    const setting = b.createModule(.{ .root_source_file = b.path("zig/src/platform/gemma4_ple_gather_setting.zig"), .target = host, .optimize = .debug });
    // the shipped kernel source and the production rows kernel as host C++ (64 threads a block on host threads)
    const emu = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/gemma4_ple_gather_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .link_libcpp = true, .imports = &.{.{ .name = "ple_gather_draws", .module = draws }} });
    emu.addAnonymousImport("gemma4_ple_gather_cu", .{ .root_source_file = b.path("zig/kernels/cuda/gemma4_ple_gather.cu") });
    emu.addCSourceFile(.{ .file = b.path("zig/tests/cuda/ple_gather_emu/emu.cpp"), .flags = &.{ "-std=c++20", "-O2", "-ffp-contract=off" } });
    for ([_][]const u8{ "zig/tests/cuda/ple_gather_emu", "tools/glm_index_emulate", "zig/kernels/cuda" }) |dir| emu.addIncludePath(b.path(dir));
    // the launcher and the family's own host steps (layer_input.zig) run in the family's tests, filtered here
    const family = b.addTest(.{ .root_module = gemma, .filters = &.{"fused PLE gather:"} });
    const contract_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_ple_gather.zig"),
        .target = host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = gemma.import_table.get("cuda").? },
            .{ .name = "core", .module = gemma.import_table.get("core").? },
            .{ .name = "gemma4_cuda", .module = gemma },
        },
    });
    const contract_test = b.addTest(.{ .root_module = contract_mod, .filters = &.{"fused PLE gather:"} });
    const cpu_engines = @import("cpu.zig").modules(b, host, .debug).engines;
    const cpu_test = b.addTest(.{ .root_module = cpu_engines, .filters = &.{"fused PLE gather:"} });
    const fsr_mod = b.createModule(.{ .root_source_file = b.path("zig/src/native/fsr_options.zig"), .target = host, .optimize = .debug, .link_libc = true });
    const fsr_test = b.addTest(.{ .root_module = fsr_mod, .filters = &.{"fused PLE gather:"} });
    for ([_]*std.Build.Step.Compile{ b.addTest(.{ .root_module = draws }), b.addTest(.{ .root_module = setting }), b.addTest(.{ .root_module = emu }), family, contract_test, cpu_test, fsr_test }) |t| {
        const run = b.addRunArtifact(t);
        if (t == cpu_test or t == fsr_test) run.has_side_effects = true;
        step.dependOn(&run.step);
        if (t != family) all.dependOn(&run.step);
    }
    // no unlisted copy of a cuda_common primitive (tools/zig/cuda_common_check.py)
    step.dependOn(&b.addSystemCommand(&.{ "python3", "tools/zig/cuda_common_check.py" }).step);
}
