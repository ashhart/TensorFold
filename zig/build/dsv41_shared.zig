const std = @import("std");
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, file: []const u8) *std.Build.Module {
    return moduleAt(b, target, .Debug, file);
}
pub fn moduleAt(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, file: []const u8) *std.Build.Module {
    const tok = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = optimize, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", tok);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const canon = b.createModule(.{ .root_source_file = b.path("zig/src/cluster/canon.zig"), .target = target, .optimize = optimize });
    return b.createModule(.{ .root_source_file = b.path(b.fmt("zig/src/families/deepseek_v41/{s}", .{file})), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "canon", .module = canon }, .{ .name = "mesh", .module = @import("mesh.zig").module(b, target, optimize, canon) } } });
}
pub fn steps(b: *std.Build, prepared_optimize: std.builtin.OptimizeMode) void {
    b.step("test-dsv41-non-bos-guard-host", "Position-based 1214 routing guard without devices").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "non_bos_guard.zig") })).step);
    const env_tests = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "env_validate.zig") }));
    b.step("test-dsv41-env-host", "Named DeepSeek environment refusals and unchanged valid forms").dependOn(&env_tests.step);
    const prepared_tests = b.addRunArtifact(b.addTest(.{ .root_module = moduleAt(b, b.graph.host, prepared_optimize, "prepared_only_test.zig") }));
    prepared_tests.setCwd(b.path("."));
    prepared_tests.setEnvironmentVariable("TF_DSV41_PREPARED_ONLY", "0");
    b.step("test-dsv41-prepared-host", "Prepared-only selection, integrity and checkpoint-free identity").dependOn(&prepared_tests.step);
    const reads = b.addTest(.{ .root_module = module(b, b.graph.host, "pack.zig"), .filters = &.{"DeepSeek pack reads:"} });
    const read_step = b.step("test-dsv41-direct-host", "Pack direct and buffered bytes against mappings without devices");
    inline for (.{ "0", "1" }) |mode| {
        const reader = b.addRunArtifact(reads);
        reader.setEnvironmentVariable("TF_LOAD_DIRECT", mode);
        reader.has_side_effects = true;
        read_step.dependOn(&reader.step);
    }
    const host = b.addTest(.{ .root_module = module(b, b.graph.host, "shared_test.zig") });
    b.step("test-dsv41-engram-alloc", "Actual Engram startup failure sweeps with varying remap behavior").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host.root_module, .filters = &.{ "production batch", "engram alloc:" } })).step);
    const arm_target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .gnu });
    const arm = b.addTest(.{ .root_module = module(b, arm_target, "shared_test.zig"), .filters = &.{ "production batch", "engram alloc:", "engram in place:" } });
    _ = arm.getEmittedBin();
    b.step("compile-dsv41-engram-alloc-aarch64", "Emit Linux ARM64 Engram failure controls; never execute").dependOn(&arm.step);
    const run = b.addRunArtifact(host);
    run.setCwd(b.path("."));
    if (b.graph.environ_map.get("TF_DSV41_HEADERS")) |dir| {
        run.setEnvironmentVariable("TF_DSV41_HEADERS", dir);
        if (b.graph.environ_map.get("TF_DSV41_HEADERS_FULL")) |full|
            run.setEnvironmentVariable("TF_DSV41_HEADERS_FULL", full);
        run.has_side_effects = true;
    }
    b.step("test-dsv41-shared", "Shared DeepSeek checkpoint host tests, no GPU dependencies").dependOn(&run.step);
    const linux_target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu });
    const cross = b.addTest(.{ .root_module = module(b, linux_target, "shared_test.zig") });
    _ = cross.getEmittedBin();
    b.step("compile-dsv41-shared", "Compile shared tests for Linux without executing").dependOn(&cross.step);
    const builder = b.createModule(.{ .root_source_file = b.path("zig/dsv41_token_map.zig"), .target = b.graph.host, .optimize = .Debug, .link_libc = true });
    const token_tests = b.addRunArtifact(b.addTest(.{ .root_module = builder }));
    b.step("test-dsv41-token-map", "PCG64 and Unicode normalization without Metal").dependOn(&token_tests.step);
    const tool = b.addExecutable(.{ .name = "tf-dsv41-token-map", .root_module = builder });
    b.step("compile-dsv41-token-map", "Compile actual token-map CLI without running or Metal").dependOn(&tool.step);
    const pack_host = moduleAt(b, b.graph.host, .ReleaseSafe, "neutral.zig");
    @import("dsv41_draft.zig").addImportsAt(b, pack_host, b.graph.host, .ReleaseSafe);
    const pack_tool = b.addExecutable(.{ .name = "tf-dsv41-engram-pack", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tools/dsv41_engram_pack.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "dsv41", .module = pack_host }},
    }) });
    b.step("dsv41-engram-pack", "Build and install tf-dsv41-engram-pack (release Engram tables to packed row shards)").dependOn(&b.addInstallArtifact(pack_tool, .{}).step);
    const ssd_pack_tool_mod = b.createModule(.{
        .root_source_file = b.path("zig/tools/dsv41_ssd_pack.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
        .imports = &.{.{ .name = "dsv41", .module = pack_host }},
    });
    const ssd_pack_tests = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "ssd_expert_pack_test.zig") }));
    const ssd_cli_tests = b.addRunArtifact(b.addTest(.{ .root_module = ssd_pack_tool_mod }));
    const ssd_pack_step = b.step("test-dsv41-ssd-pack-host", "DeepSeek-V4.1 4 KiB-aligned SSD expert pack layout, verifier, and opt-in env config tests");
    ssd_pack_step.dependOn(&ssd_pack_tests.step);
    ssd_pack_step.dependOn(&ssd_cli_tests.step);
    const ssd_pack_tool = b.addExecutable(.{ .name = "tf-dsv41-ssd-pack", .root_module = ssd_pack_tool_mod });
    b.step("dsv41-ssd-pack", "Build and install tf-dsv41-ssd-pack (DeepSeek-V4.1 4 KiB-aligned routed expert SSD pack tool)").dependOn(&b.addInstallArtifact(ssd_pack_tool, .{}).step);
    const ssd_reader_tests = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "ssd_expert_reader_test.zig") }));
    b.step("test-dsv41-ssd-reader-host", "DeepSeek-V4.1 direct io_uring/O_DIRECT SSD expert row reader and slot slab tests").dependOn(&ssd_reader_tests.step);
    const ssd_runtime_tests = b.addRunArtifact(b.addTest(.{ .root_module = module(b, b.graph.host, "ssd_expert_runtime_test.zig") }));
    b.step("test-dsv41-ssd-runtime-host", "DeepSeek-V4.1 unified-memory SSD routed-expert runtime, eviction, and loader tests").dependOn(&ssd_runtime_tests.step);
}
