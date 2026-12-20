//! Muse Glimmer GGUF Q4_K host tests: oracle, admission, upload and dispatch without Metal (Debug + ReleaseSafe).
const std = @import("std");

pub fn add(b: *std.Build) void {
    const target = b.graph.host;
    const step = b.step("test-muse-glimmer-q4k-host", "Muse Glimmer GGUF Q4_K oracle, admission, upload windows and dispatch without Metal");
    for ([_]std.builtin.OptimizeMode{ .debug, .ReleaseSafe }) |mode| {
        const gguf = b.createModule(.{ .root_source_file = b.path("zig/src/core/gguf.zig"), .target = target, .optimize = mode });
        const bridge = b.createModule(.{
            .root_source_file = b.addWriteFiles().add("q4k-core-bridge.zig", "pub const gguf = @import(\"gguf\");\n"),
            .target = target,
            .optimize = mode,
            .imports = &.{.{ .name = "gguf", .module = gguf }},
        });
        const metal = b.createModule(.{ .root_source_file = b.path("zig/tests/muse_glimmer/q4k_metal_stub.zig"), .target = target, .optimize = mode });
        const root = b.createModule(.{
            .root_source_file = b.path("zig/src/families/muse_glimmer/q4k_test.zig"),
            .link_libc = true,
            .target = target,
            .optimize = mode,
            .imports = &.{ .{ .name = "core_bridge", .module = bridge }, .{ .name = "metal", .module = metal } },
        });
        root.addAnonymousImport("mg_q4k_metal", .{ .root_source_file = b.path("zig/kernels/metal/muse_glimmer/mg_q4k.metal") });
        root.addAnonymousImport("metal_source_lists_text", .{ .root_source_file = b.path("zig/build/metal_source_lists.zig") });
        root.addAnonymousImport("mg_common_h", .{ .root_source_file = b.path("zig/kernels/metal/muse_glimmer/mg_common.h") });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    }
}

/// Type-checks every Q4_K Metal route (load, dispatch, forward hooks, live parity) for a Mac from any host.
pub fn compileMetal(b: *std.Build, target: std.Build.ResolvedTarget, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) void {
    const mg = @import("metal_muse_glimmer.zig").module(b, target, .debug, metal, engine, lanes);
    const root = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("q4k-metal-compile.zig",
            \\const mg = @import("muse_glimmer");
            \\export fn museGlimmerQ4kRoutes() usize {
            \\    return @intFromPtr(&mg.q4k_weights.open) ^ @intFromPtr(&mg.q4k_weights.find) ^ @intFromPtr(&mg.q4k_parity.run) ^
            \\        @intFromPtr(&mg.q4k_parity.decodeVerify) ^ @intFromPtr(&mg.forward.encode) ^ @intFromPtr(&mg.q4k_weights.Store.deinit);
            \\}
            \\
        ),
        .target = target,
        .link_libc = true,
        .imports = &.{.{ .name = "muse_glimmer", .module = mg }},
    });
    const object = b.addObject(.{ .name = "muse-glimmer-q4k-metal", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-muse-glimmer-q4k-metal", "Type-check the Muse Glimmer Q4_K Metal load, dispatch, forward and parity routes without a device").dependOn(&object.step);
}
