const std = @import("std");

pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |optimize| {
        const core = b.createModule(.{ .root_source_file = b.path("zig/qwen4_core_host.zig"), .target = b.graph.host, .optimize = optimize });
        core.addImport("lanes", b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = optimize }));
        core.addImport("engine_api", b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .optimize = optimize, .imports = &.{.{ .name = "lanes", .module = core.import_table.get("lanes").? }} }));
        const family = @import("qwen4.zig").module(b, b.graph.host, optimize, core, core.import_table.get("engine_api").?);
        @import("qwen4_projection_order.zig").wire(b, family);
        @import("qwen4_node_attention_host.zig").wire(b, family);
        @import("qwen4_cuda_attention_host.zig").wire(b, family);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = family, .filters = &.{ "Qwen4 CUDA prefill plan:", "Qwen4 CUDA wide prefill:", "Qwen4 scratch lifetime: real Ops", "Qwen4 requested head rows:" } }));
        const name = if (optimize == .debug) "test-qwen4-cuda-prefill-plan-host" else "test-qwen4-cuda-prefill-plan-safe-host";
        b.step(name, "CUDA prefill admission, selected-head bounds and unchanged decode reservations without devices").dependOn(&run.step);
        parent.dependOn(&run.step);
    }
}
