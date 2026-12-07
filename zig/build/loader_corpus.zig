//! Every model-file loader on the malformed-file corpus (zig/tests/fixtures/malformed), each file in its own child.
const std = @import("std");

pub fn tests(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    // sys, checkpoint_config and tfq3_format come from their build walkers, each file's single module owner
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = host, .link_libc = true });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/loader_corpus_host.zig"), .target = host, .optimize = .debug, .link_libc = true, .imports = &.{
        .{ .name = "core", .module = core },
        .{ .name = "cuda_tfq3", .module = b.createModule(.{ .root_source_file = b.path("zig/src/cuda/tfq3_format.zig"), .target = host }) },
        .{ .name = "glm_tfq3", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/glm/tfq3_check.zig"), .target = host }) },
        .{ .name = "flashnext_tfq3", .module = b.createModule(.{ .root_source_file = b.path("zig/src/families/flashnext/tfq3_check.zig"), .target = host }) },
    } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root }));
    run.has_side_effects = true; // the corpus is read at run time: a changed file must rerun it
    b.step("test-loader-corpus-host", "Every model-file loader refuses each malformed file, under an allocation limit").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
