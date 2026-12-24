//! Host registration/fixture proofs and recording encoders for the GLM Metal window contract.
const std = @import("std");
pub fn host(b: *std.Build, sources: *std.Build.Module) *std.Build.Step {
    const filter = b.option([]const u8, "glm-rows-contract-filter", "One GLM window host regression") orelse "GLM window contract:";
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .link_libc = true });
    const api = b.createModule(.{ .root_source_file = b.path("zig/src/core/engine_api.zig"), .target = b.graph.host, .link_libc = true, .imports = &.{.{ .name = "lanes", .module = lanes }} });
    const fake = b.createModule(.{ .root_source_file = b.path("zig/glm_rows_recording_metal.zig"), .target = b.graph.host });
    const family = b.createModule(.{ .root_source_file = b.path("zig/glm_rows_contract_family.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "kernel_sources", .module = sources } } });
    family.addImport("engine_api", api);
    const root = b.createModule(.{
        .root_source_file = b.path("zig/glm_rows_contract_host.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .imports = &.{ .{ .name = "metal", .module = fake }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "tensorfold", .module = family }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) } },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{filter} }));
    run.has_side_effects = true;
    const step = b.step("test-glm-window-contract-host", "Register and validate actual GLM replacement operators without a GPU");
    step.dependOn(&run.step);
    const ownership_metal = b.createModule(.{ .root_source_file = b.path("zig/glm_kernel_ownership_metal.zig"), .target = b.graph.host });
    const loader = b.createModule(.{ .root_source_file = b.path("zig/glm_rows_contract_family.zig"), .target = b.graph.host, .imports = &.{ .{ .name = "metal", .module = ownership_metal }, .{ .name = "kernel_sources", .module = sources } } });
    loader.addImport("engine_api", api);
    const ownership_root = b.createModule(.{ .root_source_file = b.path("zig/glm_kernel_ownership_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = ownership_metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "tensorfold", .module = loader }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) } } });
    const ownership_run = b.addRunArtifact(b.addTest(.{ .root_module = ownership_root, .filters = &.{"GLM kernel ownership:"} }));
    ownership_run.has_side_effects = true;
    const ownership_step = b.step("test-glm-kernel-ownership-host", "Actual GLM loader pipelines are all released once on both capability paths");
    ownership_step.dependOn(&ownership_run.step);
    step.dependOn(ownership_step);
    const draft_metal = b.createModule(.{ .root_source_file = b.path("zig/residency_recording_metal.zig"), .target = b.graph.host });
    const fabric = b.createModule(.{ .root_source_file = b.path("zig/src/fabric/fabric.zig"), .target = b.graph.host, .link_libc = true });
    fabric.addImport("verbs", @import("tp.zig").verbsModule(b, b.graph.host, .debug));
    const draft_root = b.createModule(.{ .root_source_file = b.path("zig/glm_early_draft_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = draft_metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "lanes", .module = lanes }, .{ .name = "fabric", .module = fabric } } });
    // the recording fake still references objc symbols
    if (b.graph.host.result.os.tag == .macos) draft_root.linkSystemLibrary("objc", .{});
    const draft_run = b.addRunArtifact(b.addTest(.{ .root_module = draft_root, .filters = &.{"GLM Metal early draft:"} }));
    const draft_step = b.step("test-glm-early-draft-host", "Real GLM MTP direct bindings and launch lifecycle without shaders or a GPU");
    draft_step.dependOn(&draft_run.step);
    step.dependOn(draft_step);
    const fence_root = b.createModule(.{ .root_source_file = b.path("zig/glm_round_fence_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = draft_metal }, .{ .name = "kernel_sources", .module = sources }, .{ .name = "lanes", .module = lanes }, .{ .name = "fabric", .module = fabric } } });
    if (b.graph.host.result.os.tag == .macos) fence_root.linkSystemLibrary("objc", .{});
    const fence_run = b.addRunArtifact(b.addTest(.{ .root_module = fence_root, .filters = &.{"GLM round fence:"} }));
    fence_run.has_side_effects = true;
    fence_run.setCwd(b.path("."));
    const fence_step = b.step("test-glm-round-fence-host", "A failed GLM queued round releases only its own event counter, on a recording event");
    fence_step.dependOn(&fence_run.step);
    step.dependOn(fence_step);
    return step;
}
