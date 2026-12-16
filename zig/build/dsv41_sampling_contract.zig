//! The split sampler's contract registration and launch bodies on the host without device calls.
const std = @import("std");

pub fn host(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, runner: *std.Build.Module) void {
    const root = b.createModule(.{
        .root_source_file = b.path("zig/tests/cuda/contract_dsv41_gumbel.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    root.addAnonymousImport("contract_fatbin_dsv41_sampling", .{
        .root_source_file = b.addWriteFiles().add("compile-only-sampling.fatbin", &.{0}),
    });
    var imports = runner.import_table.iterator();
    while (imports.next()) |e| root.addImport(e.key_ptr.*, e.value_ptr.*);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"dsv41 sampling contract:"} }));
    b.step("test-dsv41-sampling-contract-host", "Split sampling contract bodies, launches and controls without a GPU").dependOn(&run.step);
}

pub fn catalog(b: *std.Build, root: *std.Build.Module) void {
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "every resolved CUDA symbol", "real resolver agrees" } }));
    b.step("test-dsv41-sampling-launch-host", "Resolved sampler symbols match registered launch resources").dependOn(&run.step);
}
