//! test-stream-tool-host: the byte-split-proof streaming parser for thinking, prose and tool calls.

const std = @import("std");
var test_mode: std.builtin.OptimizeMode = .debug;

/// Debug unless `-Doptimize` is given, so `-Doptimize=ReleaseSafe test-stream-tool-host` runs the safe build.
pub fn steps(b: *std.Build, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const mode: std.builtin.OptimizeMode = if (b.user_input_options.contains("optimize")) optimize else .debug;
    test_mode = mode;
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/stream_tool/root.zig"),
        .target = b.graph.host,
        .optimize = mode,
    });
    const step = b.step("test-stream-tool-host", "Streaming tool-call parser: split invariance, stops, bounds");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}

pub fn serving(b: *std.Build, original: *std.Build.Module) void {
    const mode = test_mode;
    original.optimize = mode;
    const root = b.createModule(.{
        .root_source_file = original.root_source_file,
        .target = original.resolved_target,
        .optimize = mode,
        .link_libc = true,
    });
    for (original.import_table.keys(), original.import_table.values()) |name, mod| root.addImport(name, mod);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"stream tool serving:"} }));
    const step = b.step("test-stream-tool-serving-host", "Incremental tool SSE through both HTTP endpoints");
    step.dependOn(&run.step);
    b.top_level_steps.get("test-stream-tool-host").?.step.dependOn(step);
}
