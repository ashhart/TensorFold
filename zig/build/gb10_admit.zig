//! `test-gb10-strict-mem-admit-host`: the unified-memory admission model, its switch, and each opener's refusal.
const std = @import("std");

pub const name = "test-gb10-strict-mem-admit-host";

/// The step, made on first use, so each backend's build file can add its opener's refusal run to it.
pub fn step(b: *std.Build) *std.Build.Step {
    if (b.top_level_steps.get(name)) |s| return &s.step;
    return b.step(name, "Unified-memory startup admission: family ledgers, boundaries, faults and startup refusals");
}

/// The model's and the switch's own tests, and the server start's refusal over the engine-less backends, on the host.
pub fn host(b: *std.Build, build_options: *std.Build.Step.Options) void {
    const target = b.graph.host;
    const model = b.createModule(.{ .root_source_file = b.path("zig/src/core/gb10_admit.zig"), .target = target, .optimize = .debug });
    const switch_ = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment_gb10_admit.zig"), .target = target, .optimize = .debug, .link_libc = true });
    for ([_]*std.Build.Module{ model, switch_ }) |m| step(b).dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m })).step);
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = .debug, .link_libc = true });
    const server = @import("server.zig").plain(b, "zig/src/server/engines.zig", target, .debug, lanes);
    const none = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = target, .optimize = .debug, .imports = &.{.{ .name = "engine_api", .module = server.import_table.get("engine_api").? }} });
    server.addImport("native_engines", none);
    server.addImport("checkpoint_cli", @import("cuda.zig").checkpointCli(b, target, .debug, null, none, server.import_table.get("core").?));
    server.addOptions("build_options", build_options);
    step(b).dependOn(&b.addRunArtifact(b.addTest(.{ .name = "gb10-admit-server", .root_module = server, .filters = &.{"gb10 strict startup:"} })).step);
}
