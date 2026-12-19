//! mlx_tf with Qwen4 on the native Metal engine: the macOS executable and library, a compile check, host tests.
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
    apple(metal, &.{ "Metal", "Foundation", "IOSurface" }); // the Neural Engine's prompt share passes IOSurfaces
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

/// An entry of mlx_tf, its shaders and frameworks (engines/mlx_tf/build.zig); Qwen4 checkpoints route to `qwen4_ultra`.
fn entry(b: *std.Build, path: []const u8, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const main = source(b, path, target, optimize);
    main.addImport("shaders", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }));
    main.addImport("qwen4_ultra", ultra(b, target, optimize));
    apple(main, &.{ "Metal", "Foundation", "ImageIO", "CoreGraphics", "CoreFoundation" });
    return main;
}

const main_path = "engines/mlx_tf/src/qwen4_main.zig";
const lib_path = "engines/mlx_tf/src/qwen4_lib.zig";

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, parent: *std.Build.Step) void {
    const host = b.graph.host;
    const tests = b.step("test-mlx-qwen4-host", "mlx_tf's Qwen4 routing, HTTP admission and flags, without Metal");
    const core = hostCore(b, host, .Debug, "zig/qwen4_core_host.zig");
    const match = source(b, "zig/mlx_qwen4_match.zig", host, .Debug);
    match.addImport("core", core);
    const cache = source(b, "zig/qwen4_standalone_cache.zig", host, .Debug);
    cache.addImport("core", core);
    const frontend = source(b, "engines/mlx_tf/src/qwen4_serve.zig", host, .Debug);
    frontend.addImport("shaders", b.createModule(.{ .root_source_file = b.path("engines/mlx_tf/kernels/embed.zig") }));
    const text = source(b, "zig/vulkan_qwen4_text.zig", host, .Debug);
    text.addImport("tokenizer", source(b, "zig/src/core/tokenizer/tokenizer.zig", host, .Debug));
    frontend.addImport("qwen4_text", text);
    for ([_]*std.Build.Module{ match, cache, frontend }) |m| tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    // the prompt passes run the real engine over its CPU numeric fixture
    const prompt = @import("qwen4.zig").module(b, host, .ReleaseSafe, hostCore(b, host, .ReleaseSafe, "zig/qwen4_core_host.zig"));
    prompt.root_source_file = b.path("zig/qwen4_standalone_prompt.zig");
    @import("qwen4_projection_order.zig").wire(b, prompt);
    @import("qwen4_node_attention_host.zig").wire(b, prompt);
    @import("qwen4_cuda_attention_host.zig").wire(b, prompt);
    tests.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = prompt, .filters = &.{"qwen4 standalone prompt:"} })).step);
    parent.dependOn(tests);

    const compile = b.step("compile-mlx-qwen4-macos", "Compile mlx_tf and libmlxtf with Qwen4 on the native Metal engine for Apple silicon, without linking");
    for ([_][]const u8{ "mlx_tf-qwen4", "mlxtf-qwen4" }, [_][]const u8{ main_path, lib_path }) |name, path| {
        const object = b.addObject(.{ .name = name, .root_module = entry(b, path, b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .macos }), optimize) });
        _ = object.getEmittedBin();
        compile.dependOn(&object.step);
    }

    if (host.result.os.tag != .macos) return;
    // mlx_tf's own build root keeps its unit tests: `zig build test` there, so a nightly leg can name it
    const own = std.Build.Step.Run.create(b, "zig build test in engines/mlx_tf");
    own.addFileArg(.zig_exe);
    own.addArgs(&.{ "build", "test" });
    own.setCwd(b.path("engines/mlx_tf"));
    own.has_side_effects = true;
    b.step("test-mlx-tf-unit", "mlx_tf's own `zig build test` (engines/mlx_tf/build.zig) from the root build").dependOn(&own.step);
    const exe = b.addExecutable(.{ .name = "mlx_tf", .root_module = entry(b, main_path, host, optimize) });
    const lib = b.addLibrary(.{ .name = "mlxtf", .linkage = .dynamic, .root_module = entry(b, lib_path, host, optimize) });
    const install = b.step("mlx-qwen4-build", "Build mlx_tf and libmlxtf with Qwen4 on the native Metal engine into zig-out");
    install.dependOn(&b.addInstallArtifact(exe, .{}).step);
    install.dependOn(&b.addInstallArtifact(lib, .{}).step);
}
