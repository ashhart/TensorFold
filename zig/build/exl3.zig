const std = @import("std");

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, host_tests: *std.Build.Step) void {
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_projection.metal"), "exl3_projection.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_rows.metal"), "exl3_rows.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/deepseek_v41/segs.h"), "segs.h");
    _ = files.addCopyFile(b.path("zig/kernels/metal/deepseek_v41/fused.metal"), "fused.metal");
    const sources = b.createModule(.{
        .root_source_file = files.add("sources.zig", "pub const core_exl3_projection = @embedFile(\"exl3_projection.metal\");\n" ++
            "pub const core_exl3_rows = core_exl3_projection ++ @embedFile(\"exl3_rows.metal\");\n" ++
            "pub const dsv41 = struct {\n    pub const fused = @embedFile(\"segs.h\") ++ @embedFile(\"fused.metal\");\n};\n"),
    });
    const exl3_core = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_core_exports.zig"), .target = target, .optimize = optimize, .link_libc = true });
    const imports: []const std.Build.Module.Import =
        &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "core", .module = exl3_core } };
    const projection = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_projection.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = imports,
    });
    const bench = b.addExecutable(.{ .name = "tf-exl3-bench", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/exl3_projection_bench.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "exl3_projection", .module = projection } },
    }) });
    b.step("tf-exl3-bench", "Standalone deterministic EXL3 FP64 oracle and relative operator benchmark")
        .dependOn(&b.addInstallArtifact(bench, .{}).step);
    const core_host = b.addRunArtifact(b.addTest(.{ .root_module = exl3_core }));
    core_host.setCwd(b.path("."));
    const host_artifact = b.addTest(.{ .root_module = projection });
    const host = b.addRunArtifact(host_artifact);
    host.setCwd(b.path("."));
    const oracle_tests = b.addRunArtifact(b.addTest(.{ .root_module = bench.root_module }));
    oracle_tests.setCwd(b.path("."));
    const host_step = b.step("test-exl3", "EXL3 extraction, codebook, shape, storage and oracle host contracts");
    const load_check = b.addObject(.{ .name = "exl3_metal_loader", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/exl3_metal_compile.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "exl3_projection", .module = projection }, .{ .name = "metal", .module = metal } },
    }) });
    host_step.dependOn(&load_check.step);
    host_step.dependOn(&core_host.step);
    host_step.dependOn(&host.step);
    host_step.dependOn(&oracle_tests.step);
    host_tests.dependOn(host_step);
    const gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_projection_gpu_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = imports,
    }) });
    const compile = b.step("compile-exl3-host", "Compile the actual EXL3 host, oracle and GPU test objects with the target SDK");
    for ([_]*std.Build.Module{ projection, bench.root_module, gpu.root_module }, 0..) |root, i| {
        const object = b.addTest(.{ .name = b.fmt("exl3-object-{d}", .{i}), .root_module = root, .emit_object = true });
        _ = object.getEmittedBin();
        compile.dependOn(&object.step);
    }
    const gpu_run = b.addRunArtifact(gpu);
    gpu_run.setCwd(b.path("."));
    b.step("test-exl3-gpu", "EXL3 Metal arithmetic, row windows, routes and validation regressions")
        .dependOn(&gpu_run.step);
    @import("exl3_quant.zig").metalTargets(b, target, optimize, metal, exl3_core, projection);
}
