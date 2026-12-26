const std = @import("std");

pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, host_tests: *std.Build.Step) void {
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_projection.metal"), "exl3_projection.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_rows.metal"), "exl3_rows.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_small_m.metal"), "exl3_small_m.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_row_walk.metal"), "exl3_row_walk.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_rows_walk.metal"), "exl3_rows_walk.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_common.metal"), "exl3_fast_common.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_dense.metal"), "exl3_fast_dense.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_moe.metal"), "exl3_fast_moe.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_moe_multi.metal"), "exl3_fast_moe_multi.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_moe_rows.metal"), "exl3_fast_moe_rows.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_moe128.metal"), "exl3_fast_moe128.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_sgmm.metal"), "exl3_fast_sgmm.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/bf16_round.metal"), "bf16_round.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/core/exl3_fast_epilogue.metal"), "exl3_fast_epilogue.metal");
    _ = files.addCopyFile(b.path("zig/kernels/metal/deepseek_v41/segs.h"), "segs.h");
    _ = files.addCopyFile(b.path("zig/kernels/metal/deepseek_v41/fused.metal"), "fused.metal");
    const sources = b.createModule(.{
        .root_source_file = files.add("sources.zig", "fn inlined(comptime text: []const u8, comptime name: []const u8, comptime part: []const u8) []const u8 {\n" ++
            "    @setEvalBranchQuota(1_000_000);\n" ++
            "    const include = \"#include \\\"\" ++ name ++ \"\\\"\\n\";\n" ++
            "    const at = @import(\"std\").mem.indexOf(u8, text, include).?;\n" ++
            "    return text[0..at] ++ part ++ text[at + include.len ..];\n" ++
            "}\n" ++
            "pub const core_exl3_projection = @embedFile(\"exl3_projection.metal\");\n" ++
            "pub const core_exl3_rows = core_exl3_projection ++ @embedFile(\"exl3_rows.metal\");\n" ++
            "pub const core_exl3_small_m = core_exl3_rows ++ @embedFile(\"exl3_small_m.metal\");\n" ++
            "pub const core_exl3_walk = core_exl3_projection ++ @embedFile(\"exl3_row_walk.metal\") ++ @embedFile(\"exl3_rows_walk.metal\");\n" ++
            "pub const core_exl3_fast = @embedFile(\"exl3_fast_common.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_dense.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_moe.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_moe_multi.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_moe_rows.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_moe128.metal\") ++ \"\\n\" ++ @embedFile(\"exl3_fast_sgmm.metal\") ++ \"\\n\" ++ inlined(@embedFile(\"exl3_fast_epilogue.metal\"), \"bf16_round.metal\", @embedFile(\"bf16_round.metal\"));\n" ++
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
    const split_checks = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/exl3_split_checks.zig"),
        .target = target,
        .optimize = optimize,
    }) }));
    host_step.dependOn(&split_checks.step);
    const facade = b.createModule(.{
        .root_source_file = files.add("exl3_contract_tf.zig", "pub const exl3_projection = @import(\"exl3_projection\");\n"),
        .target = target,
        .imports = &.{.{ .name = "exl3_projection", .module = projection }},
    });
    const row_contract = b.addTest(.{ .emit_object = true, .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_row.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "tensorfold", .module = facade },
            .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, optimize) },
        },
    }) });
    _ = row_contract.getEmittedBin();
    const prefill_contract = b.addTest(.{ .emit_object = true, .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/contract/metal_dsv41_exl3_prefill.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "kernel_sources", .module = sources },
            .{ .name = "tensorfold", .module = facade },
            .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, target, optimize) },
        },
    }) });
    _ = prefill_contract.getEmittedBin();
    const contract_host = b.step(
        "compile-dsv41-exl3-contract-host",
        "Compile EXL3 row contract tests without shaders or device execution",
    );
    contract_host.dependOn(&row_contract.step);
    contract_host.dependOn(&prefill_contract.step);
    host_step.dependOn(&row_contract.step);
    host_step.dependOn(&prefill_contract.step);
    const load_check = b.addObject(.{ .name = "exl3_metal_loader", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/exl3_metal_compile.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "exl3_projection", .module = projection }, .{ .name = "metal", .module = metal } },
    }) });
    host_step.dependOn(&load_check.step);
    host_step.dependOn(&core_host.step);
    host_step.dependOn(&host.step);
    const fast_dispatch_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_fast_dispatch.zig"),
        .target = target,
        .optimize = optimize,
    }) }));
    fast_dispatch_host.setCwd(b.path("."));
    const fast_host = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_fast.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = imports,
    }) }));
    fast_host.setCwd(b.path("."));
    host_step.dependOn(&oracle_tests.step);
    host_step.dependOn(&fast_dispatch_host.step);
    host_step.dependOn(&fast_host.step);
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
    const fast_gpu = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/exl3_fast_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = imports,
    }) });
    const fast_gpu_run = b.addRunArtifact(fast_gpu);
    fast_gpu_run.setCwd(b.path("."));
    fast_gpu_run.has_side_effects = true;
    b.step("test-exl3-fast", "Pure Metal 3.2 EXL3 fast dense, indirect-bucketed MoE, SGMM, fused epilogue parity and benchmark")
        .dependOn(&fast_gpu_run.step);
    @import("hy4_flash.zig").metalTests(b, target, optimize, metal);
    @import("exl3_quant.zig").metalTargets(b, target, optimize, metal, exl3_core, projection);
}
