//! Disk spill lifecycle runs without shaders, checkpoints or devices.
const std = @import("std");
pub fn tests(b: *std.Build, api: *std.Build.Module, all: *std.Build.Step) void {
    b.step("test-spill-age-idle-host", "Rows retention runs on an actual idle turn without writer work").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"spill age idle:"} })).step);
    b.step("test-fork-prefill-host", "Scheduled and discovered prefix checkpoint sharing").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "prefix fork:", "prefix wait:", "prefix tree:", "whole fill:" } })).step);
    const agent_loop_wiring = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"agent loop wiring:"} }));
    const agent_loop_unit = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{ "inflight:", "partial resume:", "agent loop:", "adaptive draft:", "spf scheduler:", "scheduling:" } }));
    const agent_loop_step = b.step("test-agent-loop-wiring-host", "Live agent_loop prefix sharing, partial resume, adaptive draft, and SPF wiring without a GPU");
    agent_loop_step.dependOn(&agent_loop_wiring.step);
    agent_loop_step.dependOn(&agent_loop_unit.step);
    b.step("test-agent-loop-unit-host", "Unit tests for agent_loop inflight prefix, partial resume, adaptive draft, and SPF scheduling").dependOn(&agent_loop_unit.step);
    all.dependOn(&agent_loop_wiring.step);
    all.dependOn(&agent_loop_unit.step);
    const elastic_filter = b.option([]const u8, "elastic-filter", "One elastic capacity host regression");
    const elastic_filters: []const []const u8 = if (elastic_filter) |one| &.{one} else &.{ "cache credits:", "cache pool:" };
    b.step("test-elastic-cache-host", "Interprocess snapshot reservations and idle release").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = elastic_filters })).step);
    const filter = b.option([]const u8, "rows-filter", "One spill lifecycle host regression") orelse "rows_";
    const run = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{filter} }));
    b.step("test-active-kv-spill-host", "Active state priority and bounded eviction SSD spill without engine-loop I/O").dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"active KV spill:"} })).step);
    b.step("test-rows-host", "Spill lifecycle and file exactness without a GPU").dependOn(&run.step);
    const probe = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/native/probe_hash.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
        .imports = &.{.{ .name = "engine_api", .module = api }},
    }), .filters = &.{"kept probe:"} }));
    b.step("test-rows-probe-host", "Bounded native kept-image hashes equal the complete image without a GPU").dependOn(&probe.step);
    all.dependOn(&probe.step);
    const cadence = b.addRunArtifact(b.addTest(.{ .root_module = api, .filters = &.{"rows cadence"} }));
    b.step("test-rows-cadence-host", "Opt-in imprint write cadence floor, coalescing, tips and leaks without a GPU").dependOn(&cadence.step);
    all.dependOn(&run.step);
    // the row projection's cutover table and chip key, without Metal (#3396)
    const cutover = b.addRunArtifact(b.addTest(.{ .root_module = b.createModule(.{ .root_source_file = b.path("zig/src/core/row_cutover.zig"), .target = b.graph.host, .optimize = .debug }) }));
    b.step("test-row-cutover-host", "The row kernels' cutover by chip: each key, unlisted chips, tf-row-cutover's key line").dependOn(&cutover.step);
    all.dependOn(&cutover.step);
    const scale = b.createModule(.{
        .root_source_file = b.path("zig/src/core/rows_startup_scale_test.zig"),
        .target = b.graph.host,
        .optimize = .debug,
        .link_libc = true,
    });
    var imports = api.import_table.iterator();
    while (imports.next()) |entry| scale.addImport(entry.key_ptr.*, entry.value_ptr.*);
    const measure = b.addRunArtifact(b.addTest(.{ .root_module = scale, .filters = &.{"restore scale: startup 1000"} }));
    measure.has_side_effects = true;
    b.step("test-rows-startup-scale", "Measure startup with 1K, 10K and 100K valid stored states without a GPU")
        .dependOn(&measure.step);
}
