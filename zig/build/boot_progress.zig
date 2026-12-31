//! Portable startup telemetry and HTTP lifecycle checks in both checked optimization modes.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const step = b.step("test-boot-progress-host", "Atomic boot progress and raw HTTP readiness in Debug and ReleaseSafe");
    const sockets = b.step("test-boot-progress-socket-host", "Early listener handoff over Unix sockets in Debug and ReleaseSafe");
    const listeners = b.step("test-serve-listener-host", "Listener reservation, HTTP handoff and cleanup in Debug and ReleaseSafe");
    all.dependOn(listeners);
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |optimize| {
        const state = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/core/boot_progress/root.zig"),
            .target = b.graph.host,
            .optimize = optimize,
            .link_libc = true,
        }) });
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = b.graph.host, .optimize = optimize, .link_libc = true });
        const reservation = @import("server.zig").plain(b, "zig/src/server/serve_listener_test.zig", b.graph.host, optimize, lanes);
        const reservation_run = b.addRunArtifact(b.addTest(.{ .root_module = reservation, .filters = &.{"serve reservation:"} }));
        reservation_run.has_side_effects = true;
        listeners.dependOn(&reservation_run.step);
        const server = @import("server.zig").plain(b, "zig/src/server/boot_progress_host_test.zig", b.graph.host, optimize, lanes);
        const pull = @import("server.zig").plain(b, "zig/src/cli/pull_cancel_test.zig", b.graph.host, optimize, lanes);
        const checkpoint = pull.import_table.get("checkpoint_cli").?;
        pull.addImport("native_engines", checkpoint.import_table.get("native_engines").?);
        pull.addImport("exlr8", checkpoint.import_table.get("exlr8").?);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = pull, .filters = &.{"boot pull cancellation:"} })).step);
        const http = b.addTest(.{ .root_module = server, .filters = &.{ "boot progress protocol:", "boot progress integration:" } });
        const socket_run = b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"boot progress socket:"} }));
        socket_run.has_side_effects = true;
        sockets.dependOn(&socket_run.step);
        const run = b.addRunArtifact(http);
        run.has_side_effects = true;
        step.dependOn(&b.addRunArtifact(state).step);
        step.dependOn(&run.step);
    }
}
