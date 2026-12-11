//! The exact FP8 primitive test image belongs to the CUDA test runner, never the serving image catalog.
const std = @import("std");

pub fn host(b: *std.Build, all: *std.Build.Step) void {
    const test_ = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/fp8_mma_cases.zig"),
        .target = b.graph.host,
        .optimize = .debug,
    }) });
    const run = b.addRunArtifact(test_);
    b.step("test-cuda-fp8-mma-exact-host", "Raw-bit controls, fragment ABI, all-byte coverage and qualified-chip selection").dependOn(&run.step);
    all.dependOn(&run.step);
}

pub fn target(b: *std.Build, runner: *std.Build.Step.Compile, nvcc: ?[]const u8, version: ?std.Build.LazyPath, sms: []const u8) void {
    const image = if (nvcc) |tool| @import("cuda_fatbin.zig").fatbin(b, tool, version.?, .{
        .name = "fp8_mma_exact",
        .flags = &.{ "-O3", "--fmad=false", "--ftz=false" },
        .arch_specific = true,
    }, sms) else null;
    const empty = b.addWriteFiles().add("fp8_mma_exact.fatbin", "");
    runner.root_module.addAnonymousImport("fatbin_fp8_mma_exact", .{ .root_source_file = image orelse empty });
    const run = b.addRunArtifact(runner);
    run.addArg("fp8-mma-exact");
    b.step("fp8-mma-exact", "Old/new FP8 instruction bits and a planted output-bit control on sm_120a/sm_121a").dependOn(&run.step);
    const planted = b.addRunArtifact(runner);
    planted.addArgs(&.{ "fp8-mma-exact", "--plant-bit" });
    b.step("fp8-mma-exact-planted", "The exact MMA comparison with one changed output bit; must exit nonzero").dependOn(&planted.step);
    const images = b.step("fp8-mma-exact-images", "Install the test-only instruction image for compiler/disassembly receipts");
    if (image) |file| images.dependOn(&b.addInstallFile(file, "fatbin/fp8_mma_exact.fatbin").step) else images.dependOn(&b.addFail("fp8-mma-exact-images needs -Dnvcc=PATH").step);
}

/// A nonempty compile-only image keeps the device body analyzed when the real NVCC image is unavailable.
pub fn hostCompile(b: *std.Build, runner: *std.Build.Step.Compile) void {
    const root = b.createModule(.{
        .root_source_file = runner.root_module.root_source_file,
        .target = runner.root_module.resolved_target,
        .optimize = .debug,
        .link_libc = true,
    });
    var imports = runner.root_module.import_table.iterator();
    while (imports.next()) |entry| {
        if (std.mem.eql(u8, entry.key_ptr.*, "fatbin_fp8_mma_exact")) continue;
        root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    }
    root.addAnonymousImport("fatbin_fp8_mma_exact", .{
        .root_source_file = b.addWriteFiles().add("fp8-mma-exact-compile-only", "SYNTHETIC-COMPILE-ONLY"),
    });
    const compile_ = b.addExecutable(.{ .name = "fp8-mma-exact-compile-only", .root_module = root });
    const check = b.step("check-cuda-fp8-mma-exact-host", "Compile the normal runner and the complete exact-test body without a device");
    check.dependOn(&runner.step);
    check.dependOn(&compile_.step);
}
