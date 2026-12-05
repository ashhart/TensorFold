//! Focused file, worker, hydration and CUDA codec checks for the page-tier review layers.
const std = @import("std");
fn check(b: *std.Build, mods: anytype, step: *std.Build.Step, name: []const u8, source: []const u8) void {
    const module = b.createModule(.{ .root_source_file = b.path(source), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = mods.lanes }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = module, .filters = &.{"page disk:"} }));
    b.step(name, "Focused exact page-tier host checks without a GPU").dependOn(&run.step);
    step.dependOn(&run.step);
}
pub fn files(b: *std.Build, mods: anytype, step: *std.Build.Step) void {
    check(b, mods, step, "test-page-disk-files-host", "zig/src/core/page_disk_startup_test.zig");
}
