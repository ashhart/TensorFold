const std = @import("std");
pub fn step(b: *std.Build, ids: *std.Build.Module) void {
    const mods = @import("metal_targets.zig").metalEngineModules(b, b.graph.host, .debug, ids);
    const root = b.createModule(.{ .root_source_file = b.path("zig/draft_phase_compile.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "engine", .module = mods.engine }} });
    const object = b.addObject(.{ .name = "draft-phase-constructors", .root_module = root });
    b.step("compile-draft-phase-metal-host", "Analyze drafter constructors and ownership as an object, without linking or running Metal").dependOn(&object.step);
    const tests = b.createModule(.{ .root_source_file = b.path("zig/draft_phase_source_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "engine", .module = mods.engine }} });
    if (b.graph.host.result.os.tag != .macos) tests.addCSourceFile(.{ .file = b.path("zig/tests/fake_objc_runtime.c"), .flags = &.{} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = tests }));
    b.step("test-draft-phase-metal-source-host", "Exact replay source and host table layout without a GPU").dependOn(&run.step);
}
