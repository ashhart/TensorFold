//! Focused Ergo checks compile independently of the complete CUDA family runner.
const std = @import("std");
pub fn targets(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const imports: []const std.Build.Module.Import = &.{ .{ .name = "cuda", .module = cuda }, .{ .name = "core", .module = core } };
    const host = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/ergo_host_test.zig"), .target = target, .optimize = .ReleaseSafe, .link_libc = true, .imports = imports });
    // the file nvcc compiles into the ergo image, for the embedded glue copy's check (no CUDA compiler on the host)
    const files = b.addWriteFiles();
    _ = files.addCopyFile(b.path("zig/kernels/cuda/ergo.cu"), "ergo.cu");
    const compiled = files.add("sources.zig", "pub const ergo_cu = @embedFile(\"ergo.cu\");\n");
    host.addImport("ergo_compiled_sources", b.createModule(.{ .root_source_file = compiled, .target = target }));
    b.step("test-ergo-contract-host", "Ergo references, numerical stress witnesses and recorded launch contracts without a GPU").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = host })).step);
    const module = b.createModule(.{ .root_source_file = b.path("zig/tests/cuda/ergo_main.zig"), .target = target, .optimize = optimize, .link_libc = true, .imports = imports });
    const exe = b.addExecutable(.{ .name = "tf-ergo-contract", .root_module = module });
    b.step("compile-cuda-ergo-contract", "Compile focused Ergo CUDA contracts without executing a GPU").dependOn(&exe.step);
    b.step("install-cuda-ergo-contract", "Install the focused Ergo contract runner").dependOn(&b.addInstallArtifact(exe, .{}).step);
}
