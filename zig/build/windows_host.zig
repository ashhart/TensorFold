//! Windows platform checks on the host, including DLL fixtures on Windows.
const std = @import("std");
pub fn steps(b: *std.Build, cuda: *std.Build.Module, api: *std.Build.Module, all: *std.Build.Step, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    const step = b.step("test-windows-port-host", "Windows pool and unified mapped-memory cap decisions, and shared library loading without a GPU");
    const dll = dllTests(b, optimize);
    step.dependOn(dll);
    all.dependOn(dll);
    const dylib = b.createModule(.{ .root_source_file = b.path("zig/src/platform/mac_library.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = dylib })).step);
    const shim = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys_env_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = shim })).step);
    const set = b.createModule(.{ .root_source_file = b.path("zig/src/platform/working_set_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    const long = b.createModule(.{ .root_source_file = b.path("zig/src/platform/win_path.zig"), .target = b.graph.host, .optimize = .debug });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = long })).step);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = set })).step);
    const pool = b.createModule(.{ .root_source_file = b.path("zig/src/native/cuda_family_memory.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "engine_api", .module = api } } });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pool, .filters = &.{ "Windows pool:", "unified mapped bytes stay charged to the CUDA cap after loading" } })).step);
    const limits = b.createModule(.{
        .root_source_file = b.path("zig/http_limits_windows_compile.zig"),
        .target = b.resolveTargetQuery(.{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu }),
        .optimize = .debug,
        .link_libc = true,
    });
    b.step("compile-http-limits-windows-host", "Compile production Winsock connection admission without linking or running").dependOn(&b.addObject(.{ .name = "http-limits-windows", .root_module = limits }).step);
    const chat = b.createModule(.{
        .root_source_file = b.path("zig/chat_windows_compile.zig"),
        .target = limits.resolved_target.?,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "json", .module = @import("server.zig").json(b, limits.resolved_target.?, .debug) }},
    });
    _ = @import("product.zig").windowsCompile(b);
    b.step("check-chat-windows-host", "Compile tensorfold chat's --url path for Windows without linking or running").dependOn(&b.addObject(.{ .name = "chat-windows", .root_module = chat }).step);
    return step;
}

fn dllTests(b: *std.Build, optimize: std.builtin.OptimizeMode) *std.Build.Step {
    const step = b.step("test-windows-library-host", "Portable Windows DLL resolver tests and CPU-only DLL fixtures on Windows");
    const mock = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/windows_library_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mock })).step);
    if (b.graph.host.result.os.tag != .windows) return step;

    const child = b.addLibrary(.{
        .name = "tf_windows_library_child",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/platform/windows_library_child.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    const parent = b.addLibrary(.{
        .name = "tf_windows_library_parent",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/tests/platform/windows_library_parent.zig"),
            .target = b.graph.host,
            .optimize = optimize,
        }),
    });
    parent.root_module.linkLibrary(child);
    const files = b.addWriteFiles();
    _ = files.addCopyFile(parent.getEmittedBin(), "sibling/tf_windows_library_parent.dll");
    _ = files.addCopyFile(child.getEmittedBin(), "sibling/tf_windows_library_child.dll");
    _ = files.addCopyFile(parent.getEmittedBin(), "missing/tf_windows_library_parent.dll");
    _ = files.addCopyFile(child.getEmittedBin(), "tf_windows_library_child.dll");
    const integration = b.createModule(.{
        .root_source_file = b.path("zig/src/platform/windows_library_integration_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .link_libc = true,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = integration, .filters = &.{"Windows DLL fixture:"} }));
    run.setCwd(files.getDirectory());
    run.setEnvironmentVariable("PATH", "");
    step.dependOn(&run.step);
    return step;
}
