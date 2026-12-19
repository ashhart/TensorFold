const std = @import("std");

pub fn addSteps(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    shaders_mod: *std.Build.Module,
    test_step: *std.Build.Step,
) void {
    const test_turbo_mod = b.createModule(.{
        .root_source_file = b.path("src/turbo_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    test_turbo_mod.linkSystemLibrary("objc", .{});
    test_turbo_mod.linkFramework("Metal", .{});
    test_turbo_mod.linkFramework("Foundation", .{});
    const run_turbo = b.addRunArtifact(b.addTest(.{ .root_module = test_turbo_mod }));
    test_step.dependOn(&run_turbo.step);

    const test_turbo_recur_mod = b.createModule(.{
        .root_source_file = b.path("src/turbo_recur_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
    });
    test_turbo_recur_mod.linkSystemLibrary("objc", .{});
    test_turbo_recur_mod.linkFramework("Metal", .{});
    test_turbo_recur_mod.linkFramework("Foundation", .{});
    const run_turbo_recur = b.addRunArtifact(b.addTest(.{ .root_module = test_turbo_recur_mod }));
    test_step.dependOn(&run_turbo_recur.step);

    const turbo_step = b.step("test-turbo", "Run Metal 4 Q4G64/Q6G64/MXFP4 + GDN ChunkWY + Mamba-2 1-disp GPU parity tests");
    turbo_step.dependOn(&run_turbo.step);
    turbo_step.dependOn(&run_turbo_recur.step);

    const test_loop_guard = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/loop_guard.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const run_loop_guard = b.addRunArtifact(test_loop_guard);
    test_step.dependOn(&run_loop_guard.step);
    b.step("test-loop-guard-host", "Check TF_LOOP_GUARD_STRICT short and long cycle detection").dependOn(&run_loop_guard.step);

    const test_tool_mistral = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("src/tool_mistral.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    const run_tool_mistral = b.addRunArtifact(test_tool_mistral);
    test_step.dependOn(&run_tool_mistral.step);
    b.step("test-tool-mistral-host", "Check Mistral 5 [TOOL_CALLS] rewriter").dependOn(&run_tool_mistral.step);
    @import("build_mistral5_parity.zig").add(b, test_step, shaders_mod);

    const test_pack_cache = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/pack_cache.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
        }),
        .filters = &.{"pack cache:"},
    });
    const run_pack_cache = b.addRunArtifact(test_pack_cache);
    test_step.dependOn(&run_pack_cache.step);
    b.step("test-pack-cache-host", "Check .mlxtf pack cache private-buffer readback and save invariants without Metal").dependOn(&run_pack_cache.step);

    const test_audit_safety = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/audit_safety_host_test.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
        }),
        .filters = &.{"audit safety:"},
    });
    const run_audit_safety = b.addRunArtifact(test_audit_safety);
    test_step.dependOn(&run_audit_safety.step);
    b.step("test-audit-safety-host", "Check memory-safety, lifetime, and bounds fixes without Metal").dependOn(&run_audit_safety.step);

    const audit_macos = b.addObject(.{
        .name = "audit-macos-check",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/audit_macos_check.zig"),
            .target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }),
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{.{ .name = "shaders", .module = shaders_mod }},
        }),
    });
    b.step("check-audit-macos", "Compile audited Metal/C-API modules for macOS arm64 without linking").dependOn(&audit_macos.step);
    @import("build_muse_glimmer.zig").addSteps(b, test_step);
    const sl_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("src/shortlist.zig"), .target = target, .optimize = optimize }) });
    const tp_tests = b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("src/tree_prune.zig"), .target = target, .optimize = optimize }) });
    const sl_step = b.step("test-shortlist-host", "Check UTF-8 shortlist and cost-model tree pruning");
    sl_step.dependOn(&b.addRunArtifact(sl_tests).step);
    sl_step.dependOn(&b.addRunArtifact(tp_tests).step);
    test_step.dependOn(sl_step);
}
