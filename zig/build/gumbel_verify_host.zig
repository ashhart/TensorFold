const std = @import("std");

pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode) void {
    const module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/gumbel_verify/root.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module }));
    b.step("test-gumbel-verify-host", "Philox draws, certified lazy bitplanes and shared-Gumbel draft verification")
        .dependOn(&run.step);
    for ([_]std.Target.Query{
        .{ .cpu_arch = .aarch64, .os_tag = .linux, .abi = .musl },
        .{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu },
    }, [_][]const u8{ "aarch64", "windows" }) |query, suffix| {
        const cross = b.createModule(.{
            .root_source_file = b.path("zig/src/core/gumbel_verify/root.zig"),
            .target = b.resolveTargetQuery(query),
            .optimize = .ReleaseSafe,
        });
        const tests = b.addTest(.{ .name = b.fmt("gumbel-verify-{s}", .{suffix}), .root_module = cross });
        _ = tests.getEmittedBin();
        b.step(b.fmt("compile-gumbel-verify-{s}", .{suffix}), "Compile the complete Gumbel verifier test suite for another architecture")
            .dependOn(&tests.step);
    }
}
