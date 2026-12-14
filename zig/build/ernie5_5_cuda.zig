//! ERNIE CUDA family tests run on the host without loading a GPU driver.
const std = @import("std");
pub fn compile(b: *std.Build, runner: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/ernie5_5_compile.zig"), .target = target, .optimize = optimize, .link_libc = true });
    var imports = runner.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    const object = b.addObject(.{ .name = "ernie5_5-compile", .root_module = root });
    b.step("compile-ernie5_5-cuda-host", "Type-check actual ERNIE device checks without device execution or images").dependOn(&object.step);
}
pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, tp: *std.Build.Module) *std.Build.Module {
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/st.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/cuda.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes }, .{ .name = "safetensors", .module = st }, .{ .name = "tp", .module = tp }, .{ .name = "tp_kernel", .module = @import("tp.zig").mailboxModule(b) } } });
}
pub fn host(b: *std.Build, cuda: *std.Build.Module, core: *std.Build.Module, lanes: *std.Build.Module, all: *std.Build.Step) void {
    if (b.top_level_steps.contains("test-ernie5_5-cuda-host")) return;
    const family = module(b, b.graph.host, .debug, cuda, core, lanes, @import("tp.zig").module(b, b.graph.host, .debug, cuda));
    const run = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    b.step("test-ernie5_5-cuda-host", "ERNIE model folder and host pack without a GPU").dependOn(&run.step);
    const contracts = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/contract_ernie5_5_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core }, .{ .name = "ernie5_5", .module = family } } });
    const checked = b.addRunArtifact(b.addTest(.{ .root_module = contracts }));
    b.step("test-ernie5_5-contract-host", "ERNIE CUDA contract fixture host tests").dependOn(&checked.step);
    all.dependOn(&run.step);
    all.dependOn(&checked.step);
}

pub fn served(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    cuda: *std.Build.Module,
    core: *std.Build.Module,
    lanes: *std.Build.Module,
    api: *std.Build.Module,
    tp: *std.Build.Module,
) *std.Build.Module {
    const st = b.createModule(.{ .root_source_file = b.path("zig/src/families/ernie5_5/st.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "core", .module = core }} });
    return b.createModule(.{
        .root_source_file = b.path("zig/src/families/ernie5_5/serve.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "lanes", .module = lanes },
            .{ .name = "engine_api", .module = api },
            .{ .name = "safetensors", .module = st },
            .{ .name = "tp", .module = tp },
            .{ .name = "tp_kernel", .module = @import("tp.zig").mailboxModule(b) },
        },
    });
}

pub fn serveHost(b: *std.Build, m: *std.Build.Module, all: *std.Build.Step) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    run.has_side_effects = true;
    b.step("test-ernie5_5-serve-host", "ERNIE 5.5's served CUDA family entry without a GPU").dependOn(&run.step);
    all.dependOn(&run.step);
}
