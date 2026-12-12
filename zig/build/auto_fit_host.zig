//! `test-auto-fit-host`: the one non-loading fit contract, its CLI route and backend pool adapters, without a GPU.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget) void {
    const step = b.step("test-auto-fit-host", "Fit request, domains, receipt, the 14 oracle cells and the fit CLI and adapters, without a GPU");
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    core.addImport("core", core);
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .optimize = .Debug, .link_libc = true }));
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = core, .filters = &.{"auto fit:"} })).step);
    const cli = b.createModule(.{ .root_source_file = b.path("zig/src/cli/fit.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "core", .module = core }} });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = cli })).step);
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = target, .link_libc = true });
    const cuda = @import("cuda_runtime.zig").runtime(b, target, .Debug, &.{});
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "sys", .module = sys }, .{ .name = "lanes", .module = lanes } } });
    const qwen = @import("qwen4.zig").module(b, target, .Debug, core);
    const cuda_memory = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_memory.zig"), .target = target, .optimize = .Debug, .link_libc = true });
    const hip = b.createModule(.{ .root_source_file = b.path("zig/src/hip/root.zig"), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "cuda_memory", .module = cuda_memory } } });
    for ([_][]const u8{ "fit_cuda.zig", "fit_hip.zig", "fit_metal.zig" }) |name| {
        const m = b.createModule(.{ .root_source_file = b.path(b.pathJoin(&.{ "zig/src/native", name })), .target = target, .optimize = .Debug, .link_libc = true, .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "tensorfold", .module = core }, .{ .name = "hip", .module = hip }, .{ .name = "cuda", .module = cuda }, .{ .name = "sys", .module = sys }, .{ .name = "engine_api", .module = api }, .{ .name = "qwen4", .module = qwen } } });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"auto fit:"} })).step);
    }
    const runtime = @import("server.zig").plain(b, "zig/src/server/auto_fit_cli.zig", target, .Debug, lanes);
    const runtime_core = runtime.import_table.get("core").?;
    const runtime_api = runtime.import_table.get("engine_api").?;
    const none = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = target, .optimize = .Debug, .imports = &.{.{ .name = "engine_api", .module = runtime_api }} });
    runtime.addImport("native_engines", none);
    runtime.addImport("checkpoint_cli", @import("cuda.zig").checkpointCli(b, target, .Debug, null, none, runtime_core));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = runtime, .filters = &.{"auto fit:"} }));
    b.step("test-auto-fit-runtime-host", "Actual serve parser, measured tuple and named refusals without devices").dependOn(&run.step);
}
