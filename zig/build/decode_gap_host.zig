//! --decode-gap's lane host pacing and the stream capacity estimate on any host (no device).
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "sys", .module = sys }} });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "lanes", .module = lanes }, .{ .name = "sys", .module = sys } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "decode gap:", "stream capacity:", "prefill between:" } }));
    const step = b.step("test-decode-gap-host", "Long prompts' whole chunks paced to a decode gap, replies unchanged; capacity estimates");
    step.dependOn(&run.step);
    const files = [_][]const u8{ "zig/build/decode_gap_host.zig", "zig/src/core/lane_host_between.zig", "zig/src/core/lane_host_gap_test.zig", "zig/src/core/lane_host_fill.zig", "zig/src/core/stream_capacity.zig", "zig/src/core/engine_api.zig", "zig/src/core/engine_open.zig" };
    var paths: [files.len]std.Build.LazyPath = undefined;
    for (&paths, files) |*p, f| p.* = b.path(f);
    step.dependOn(&b.addFmt(.{ .paths = &paths, .check = true }).step);
}
