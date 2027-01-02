//! Only the named device step executes Metal; its compile-only peer emits the same complete executable.
const std = @import("std");
pub fn metal(b: *std.Build) void {
    if (b.graph.host.result.os.tag != .macos) return;
    const target = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const device = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .link_libc = true });
    device.linkFramework("Metal", .{});
    device.linkFramework("Foundation", .{});
    device.linkFramework("IOSurface", .{}); // the qwen4 ANE prompt share passes IOSurfaces
    device.linkSystemLibrary("objc", .{});
    const core = deviceCore(b, target, lanes, api, device);
    const root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_metal_device.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "qwen4", .module = @import("qwen4.zig").module(b, target, .Debug, core) }, .{ .name = "lanes", .module = lanes }, .{ .name = "metal", .module = device } } });
    const replay_root = b.createModule(.{ .root_source_file = b.path("zig/tests/qwen4/ple_replay.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    for (root.import_table.keys(), root.import_table.values()) |name, m| replay_root.addImport(name, m);
    const replay = b.addExecutable(.{ .name = "tf-qwen4-ple-replay", .root_module = replay_root });
    const replay_run = b.addRunArtifact(replay);
    replay_run.addPassthruArgs();
    replay_run.has_side_effects = true;
    b.step("test-qwen4-ple-replay", "Replay the #7371 Qwen4 PLE gate fixture on this Mac GPU").dependOn(&replay_run.step);
    const exe = b.addExecutable(.{ .name = "qwen4-metal-device", .root_module = root });
    b.step("compile-qwen4-metal-device", "Compile the real Qwen4 Metal device gate without executing it").dependOn(&exe.step);
    const bench = b.addExecutable(.{ .name = "tf-qwen4-projection-bench", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen4_projection_bench.zig"), .target = target, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "metal", .module = device } } }) });
    b.step("tf-qwen4-projection-bench", "Build the scalar against wide Qwen4 BF16 projection timer (runs on a GPU only)").dependOn(&b.addInstallArtifact(bench, .{}).step);
    const check_core = deviceCore(b, target, lanes, api, device);
    const check = b.addExecutable(.{ .name = "tf-qwen4-nvfp4-pool-check", .root_module = b.createModule(.{ .root_source_file = b.path("zig/qwen4_nvfp4_pool_check.zig"), .target = target, .optimize = .ReleaseFast, .link_libc = true, .imports = &.{ .{ .name = "core", .module = check_core }, .{ .name = "qwen4", .module = @import("qwen4.zig").module(b, target, .ReleaseFast, check_core) }, .{ .name = "metal", .module = device } } }) });
    b.step("tf-qwen4-nvfp4-pool-check", "Build the Qwen4 NVFP4 expert pool's checkpoint check: one result at every limit (runs on a GPU only)").dependOn(&b.addInstallArtifact(check, .{}).step);
    const sources = @import("qwen4_metal_sources.zig").steps(b);
    const run = b.addRunArtifact(exe);
    run.step.dependOn(sources);
    run.has_side_effects = true;
    b.step("test-qwen4-metal", "Run nonzero Qwen4 native Metal logits, picks and state exactness on a GPU").dependOn(&run.step);
    const wide_root = b.createModule(.{ .root_source_file = b.path("zig/qwen4_metal_wide_prompt.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true });
    for (root.import_table.keys(), root.import_table.values()) |name, m| wide_root.addImport(name, m);
    const wide_run = b.addRunArtifact(b.addExecutable(.{ .name = "qwen4-metal-wide-prompt", .root_module = wide_root }));
    wide_run.has_side_effects = true;
    b.step("test-qwen4-metal-wide-prompt", "128-row against 16-row TFP6 prompt passes on a synthetic pack: logits, GDN state and KV bytes on a GPU").dependOn(&wide_run.step);
    const nvfp4 = b.createModule(.{ .root_source_file = b.path("zig/qwen4_metal_nvfp4_test.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = &.{.{ .name = "metal", .module = device }} });
    const nvfp4_run = b.addRunArtifact(b.addTest(.{ .root_module = nvfp4 }));
    nvfp4_run.has_side_effects = true;
    b.step("test-qwen4-metal-nvfp4", "Indexed NVFP4 expert kernels against the weight-only projection, bit for bit, on a GPU").dependOn(&nvfp4_run.step);
    const pool = b.createModule(.{ .root_source_file = b.path("zig/qwen4_metal_nvfp4_pool_test.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    for (root.import_table.keys(), root.import_table.values()) |name, m| pool.addImport(name, m);
    const pool_run = b.addRunArtifact(b.addTest(.{ .root_module = pool }));
    pool_run.has_side_effects = true;
    b.step("test-qwen4-metal-nvfp4-pool", "Bounded NVFP4 expert pool against each expert's own projections, bit for bit, on a GPU").dependOn(&pool_run.step);
}

/// The device gate's core carries exl3_projection so `Gpu(M)` loads EXL3 packs as the served Metal build does.
pub fn deviceCore(b: *std.Build, target: std.Build.ResolvedTarget, lanes: *std.Build.Module, api: *std.Build.Module, metal_module: *std.Build.Module) *std.Build.Module {
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_device.zig"), .target = target, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "engine_api", .module = api }, .{ .name = "metal", .module = metal_module }, .{ .name = "kernel_sources", .module = sources } } });
    core.addImport("core", core); // exl3_projection reads exl3_load and exl3_format through `@import("core")`
    return core;
}

/// Focused device gate links only Qwen4's runner while importing the actual native CUDA engine.
pub fn cuda(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, runtime: *std.Build.Module, core: *std.Build.Module, family: *std.Build.Module, lanes: *std.Build.Module) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/qwen4_device_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{
        .{ .name = "cuda", .module = runtime },
        .{ .name = "core", .module = core },
        .{ .name = "qwen4", .module = family },
        .{ .name = "lanes", .module = lanes },
    } });
    const exe = b.addExecutable(.{ .name = "tf-qwen4-cuda-device", .root_module = root });
    b.step("compile-qwen4-cuda-device", "Install the focused Qwen4 CUDA device gate").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
