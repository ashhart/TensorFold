//! The opt-in Flash Next carveout's injected settings, plane ownership and room accounting without devices.
const std = @import("std");

pub fn steps(b: *std.Build, family: *std.Build.Module, native: *std.Build.Module, all: *std.Build.Step) void {
    const step = b.step("test-flashnext-carveout-host", "Flash Next carveout settings, planes and room without CUDA devices");
    all.dependOn(step);
    const cases: []const []const u8 = &.{
        "the planes are newSeq's:",
        "a full window's plan:",
        "every cache up to the window",
        "a cache's carved planes, by part",
        "a lane stream's cache from a reused parts block",
        "newSeqIn with no carve plan:",
        "Parts.takeKv",
        "openPooled",
        "Parts.kept",
        "Flash Next KV parts:",
        "carveout.open refuses tp 2",
        "the open path opens the carveout",
        "carved planes:",
        "a failed fill frees the buffer",
        "linear layers skip every fourth index",
    };
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = cases })).step);
    if (b.graph.host.result.os.tag != .windows)
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = native, .filters = &.{ "a first window's carved planes:", "the host prompt cache's room is the device's left" } })).step);
}
