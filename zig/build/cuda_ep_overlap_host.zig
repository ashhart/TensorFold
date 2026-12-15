//! The opt-in CUDA expert-parallel shared-expert overlap: plans, faults, owner and both entry points' refusals.
const std = @import("std");

pub fn steps(b: *std.Build, cuda: *std.Build.Module, native: *std.Build.Module, cli: *std.Build.Module) void {
    const step = b.step("test-cuda-ep-shared-overlap-host", "Shared-expert overlap order, faults, owner and entry refusals without a GPU");
    const overlap = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/ep_overlap_test.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true });
    var imports = cuda.import_table.iterator();
    while (imports.next()) |entry| overlap.addImport(entry.key_ptr.*, entry.value_ptr.*);
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = overlap })).step);
    const filters: []const []const u8 = &.{"EP shared overlap entry:"};
    for ([_]*std.Build.Module{ native, cli }) |m| step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = filters })).step);
}
