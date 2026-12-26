//! `test-fit-forget-host`: zero-flag serve sizing, inherited sampling and the ready line, Debug and ReleaseSafe.
const std = @import("std");

pub fn steps(b: *std.Build, target: std.Build.ResolvedTarget) void {
    const step = b.step("test-fit-forget-host", "Zero-flag serve: measured context plan, flag overrides, OOM refusal and inherited sampling");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |optimize| {
        const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .optimize = optimize, .link_libc = true });
        const m = @import("server.zig").plain(b, "zig/src/server/fit_forget.zig", target, optimize, lanes);
        const api = m.import_table.get("engine_api").?;
        const none = b.createModule(.{ .root_source_file = b.path("zig/src/native/none.zig"), .target = target, .optimize = optimize, .imports = &.{.{ .name = "engine_api", .module = api }} });
        m.addImport("native_engines", none);
        m.addImport("checkpoint_cli", @import("cuda.zig").checkpointCli(b, target, optimize, null, none, m.import_table.get("core").?));
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = m, .filters = &.{"fit forget:"} })).step);
    }
}
