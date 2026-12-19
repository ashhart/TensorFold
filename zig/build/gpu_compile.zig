//! CUDA kernel compilation through the production catalog and fatbin builder, without a GPU.
const std = @import("std");
const catalog = @import("cuda_kernels.zig");
const targets = @import("gpu_targets.zig");

pub fn steps(b: *std.Build, nvcc_option: ?[]const u8, all: *std.Build.Step) void {
    const nvcc = b.findProgram(.{ .names = &.{nvcc_option orelse "nvcc"} }) orelse {
        all.dependOn(&b.addSystemCommand(&.{ "python3", "tools/zig/gpu_compile.py", "skip", "CUDA: nvcc not found" }).step);
        return;
    };
    // Match fatbins: one compiler-version input and one multi-SASS image per registered kernel.
    const version_run = b.addSystemCommand(&.{ nvcc, "--version" });
    version_run.has_side_effects = true;
    const version = version_run.captureStdOut(.{});
    for (catalog.kernels ++ catalog.standalone ++ @import("dsv41_units.zig").units ++ @import("dsv41_units.zig").optional ++ @import("muse_glimmer_units.zig").units) |kernel| {
        const image = @import("cuda_fatbin.zig").fatbin(b, nvcc, version, kernel, targets.cuda_sms);
        all.dependOn(&b.addInstallFile(image, b.fmt("compile-kernels/{s}.fatbin", .{kernel.name})).step);
    }
    var sms = std.mem.tokenizeScalar(u8, targets.cuda_sms, ',');
    while (sms.next()) |sm| {
        const target = b.fmt("sm_{s}", .{sm});
        const control = b.addSystemCommand(&.{
            "python3",                                                   "tools/zig/gpu_compile.py", "expect-failure",
            "zig/tests/gpu_compile_control.cu",                          target,                     "--",
            nvcc,                                                        "-fatbin",                  "-O3",
            b.fmt("-gencode=arch=compute_{s},code=sm_{s}", .{ sm, sm }),
        });
        control.addArgs(&catalog.torch_flags);
        control.addFileArg(b.path("zig/tests/gpu_compile_control.cu"));
        control.addArg("-o");
        _ = control.addOutputFileArg(b.fmt("planted-sm_{s}.fatbin", .{sm})); // its directory made by the build
        control.has_side_effects = true;
        all.dependOn(&control.step);
    }
}
