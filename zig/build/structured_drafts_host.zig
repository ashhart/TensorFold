//! Structured-output lifecycle fuzzing without a model, GPU or optional grammar library.
const std = @import("std");
pub fn steps(b: *std.Build, lanes: *std.Build.Module) void {
    const root = @import("server.zig").plain(b, "zig/src/server/structured_drafts_fuzz_test.zig", b.graph.host, .debug, lanes);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"structured fuzz"} }));
    b.step("test-structured-drafts-host", "Fixed-seed grammar/schema/strict-tool drafts and queued lifecycle changes on the actual lane host").dependOn(&run.step);
}
