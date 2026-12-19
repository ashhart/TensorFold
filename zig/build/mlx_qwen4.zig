//! mlx_tf with Qwen4 on the native Metal engine: the macOS executable, its compile check from any host, host tests.
const std = @import("std");

fn source(b: *std.Build, path: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{ .root_source_file = b.path(path), .target = target, .optimize = optimize, .link_libc = true });
}

/// Linked only where the Apple SDK is: the compile check from Linux emits an object without these inputs.
fn apple(m: *std.Build.Module, frameworks: []const []const u8) void {
    if (m.resolved_target.?.result.os.tag != m.owner.graph.host.result.os.tag) return;
    m.linkSystemLibrary("objc", .{});
    for (frameworks) |name| m.linkFramework(name, .{});
}

/// The core files the native Qwen4 family names, without Metal: the host fixtures' core.
fn hostCore(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, root: []const u8) *std.Build.Module {
    const lanes = source(b, "zig/src/core/lanes/lanes.zig", target, optimize);
    const api = source(b, "zig/src/core/engine_api.zig", target, optimize);
    api.addImport("lanes", lanes);
    const core = source(b, root, target, optimize);
    core.addImport("lanes", lanes);
    core.addImport("engine_api", api);
    return core;
}

/// The standalone Qwen4 root over the native Metal engine and its tokenizer, as `qwen4_ultra`.
fn ultra(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const metal = source(b, "zig/src/metal/metal.zig", target, optimize);
    apple(metal, &.{ "Metal", "Foundation" });
    const core = hostCore(b, target, optimize, "zig/qwen4_core_mlx.zig");
    core.addImport("metal", metal);
    core.addImport("kernel_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig"), .target = target }));
    const root = source(b, "zig/mlx_qwen4_standalone.zig", target, optimize);
    root.addImport("flashnext_sources", b.createModule(.{ .root_source_file = b.path("zig/qwen4_flashnext_sources.zig"), .target = target, .optimize = optimize, .link_libc = true }));
    root.addImport("metal", metal);
    root.addImport("core", core);
    root.addImport("engine_api", core.import_table.get("engine_api").?);
    root.addImport("lanes", core.import_table.get("lanes").?);
    root.addImport("tokenizer", source(b, "zig/src/core/tokenizer/tokenizer.zig", target, optimize));
    root.addImport("hybrid_graph", b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/forward_graph.zig"), .target = target }));
    root.addImport("hybrid_ngram", b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/ngram_geometry.zig"), .target = target }));
    return root;
}

/// mlx_tf's entry, shaders and frameworks (engines/mlx_tf/build.zig); Qwen4 checkpoints route to `qwen4_ultra`.
fn executable(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const main = source(b, "engines/mlx_tf/src/qwen4_main.zig", target, optimize);
    main.addImport("shaders", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }));
    main.addImport("qwen4_ultra", ultra(b, target, optimize));
    apple(main, &.{ "Metal", "Foundation", "ImageIO", "CoreGraphics", "CoreFoundation" });
    return main;
}

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const tests = b.step("test-mlx-qwen4-host", "mlx_tf's Qwen4 routing, HTTP admission and flags, without Metal");
    const match = source(b, "zig/mlx_qwen4_match.zig", host, .Debug);
    match.addImport("core", hostCore(b, host, .Debug, "zig/qwen4_core_host.zig"));
    const frontend = source(b, "engines/mlx_tf/src/qwen4_serve.zig", host, .Debug);
    frontend.addImport("shaders", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }));
    for ([_]*std.Build.Module{ match, frontend }) |m| tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    parent.dependOn(tests);

    const object = b.addObject(.{ .name = "mlx_tf-qwen4", .root_module = executable(b, b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }), optimize) });
    _ = object.getEmittedBin();
    b.step("compile-mlx-qwen4-macos", "Compile mlx_tf with Qwen4 on the native Metal engine for Apple silicon, without linking").dependOn(&object.step);

    if (host.result.os.tag != .macos) return;
    // mlx_tf's own build root keeps its unit tests: `zig build test` there, so a nightly leg can name it
    const own = std.Build.Step.Run.create(b, "zig build test in engines/mlx_tf");
    own.addFileArg(.zig_exe);
    own.addArgs(&.{ "build", "test" });
    own.setCwd(b.path("engines/mlx_tf"));
    own.has_side_effects = true;
    b.step("test-mlx-tf-unit", "mlx_tf's own `zig build test` (engines/mlx_tf/build.zig) from the root build").dependOn(&own.step);
    const exe = b.addExecutable(.{ .name = "mlx_tf", .root_module = executable(b, host, optimize) });
    b.step("mlx-qwen4-build", "Build mlx_tf with Qwen4 on the native Metal engine into zig-out/bin").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
