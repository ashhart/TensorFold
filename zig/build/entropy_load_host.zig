//! test-entropy-weight-load-host: coded MXFP4 and FP8 groups through the shared Checkpoint and Metal loaders.
const std = @import("std");

/// Debug and ReleaseSafe run the core's `entropy load:` tests, and off Windows the Metal loader's on host memory.
pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const step = b.step("test-entropy-weight-load-host", "Entropy-coded MXFP4/FP8 weights through the shared loaders: exact bytes, refusals");
    const target = b.graph.host;
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = mode, .link_libc = true });
        core.addImport("core", core);
        core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
        core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = mode, .link_libc = true }));
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"entropy load:"} })).step);
        // The Metal loader is Mac-only: its views use POSIX mmap/munmap, which a Windows test cannot link.
        if (target.result.os.tag == .windows) continue;
        const metal = b.createModule(.{ .root_source_file = b.path("zig/entropy_load_host_metal.zig"), .target = target, .optimize = mode });
        const root = b.createModule(.{ .root_source_file = b.path("zig/entropy_load_host_test.zig"), .target = target, .optimize = mode, .link_libc = true, .imports = &.{.{ .name = "metal", .module = metal }} });
        // checkpoint_metal.zig reaches safetensors and the shard file cache through `core`
        root.addImport("core", root);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
        run.has_side_effects = true;
        step.dependOn(&run.step);
        if (mode == .debug) test_step.dependOn(&run.step);
    }
}

/// compile-entropy-weight-load-metal: the Mac engine's loaders, groups wired, type-checked from any host.
pub fn compileMetal(b: *std.Build, target: std.Build.ResolvedTarget, engine: *std.Build.Module) void {
    const root = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("entropy-load-metal-compile.zig",
            \\const tf = @import("tensorfold");
            \\export fn entropyWeightLoadRoutes() usize {
            \\    const m = tf.checkpoint.Checkpoint;
            \\    const h = tf.checkpoint_host.Checkpoint;
            \\    return @intFromPtr(&m.addFile) ^ @intFromPtr(&m.addFileSplit) ^ @intFromPtr(&m.addBoundSplitPrefixes) ^
            \\        @intFromPtr(&h.openModel) ^ @intFromPtr(&h.openModelLazy) ^ @intFromPtr(&h.openModelBound) ^ @intFromPtr(&h.get);
            \\}
            \\
        ),
        .target = target,
        .link_libc = true,
        .imports = &.{.{ .name = "tensorfold", .module = engine }},
    });
    const object = b.addObject(.{ .name = "entropy-load-metal", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-entropy-weight-load-metal", "Type-check the Mac engine's checkpoint loaders with entropy-coded groups wired").dependOn(&object.step);
}
