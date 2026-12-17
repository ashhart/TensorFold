//! Production Metal backend protocol checks through a recording device, without an Apple SDK.
const std = @import("std");
pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    @import("server_metal_safety_host.zig").steps(b);
    const root = @import("inkling2_host.zig").module(b, b.graph.host, .debug, "zig/inkling2_gpu_tokens_host.zig");
    const metal = b.createModule(.{ .root_source_file = b.path("zig/inkling2_recording_metal.zig"), .target = b.graph.host });
    metal.addImport("lanes", root.import_table.get("lanes").?);
    metal.addImport("real_metal", root.import_table.get("metal").?);
    root.addImport("metal", metal);
    root.import_table.get("inkling2_metal_ref").?.addImport("metal", metal);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{ "Inkling GPU default:", "drawMode splits", "flight metadata", "scratch reserves", "failed flight", "successful flight", "release and deinit", "synchronous first-token failure", "allocation backpressure" } }));
    const step = b.step("test-inkling2-gpu-tokens-host", "Production Metal token flights and lane invariants on a recording device");
    step.dependOn(&run.step);
    all.dependOn(&run.step);
}
