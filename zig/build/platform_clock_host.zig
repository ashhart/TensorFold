//! Real clock elapsed-time checks and non-macOS Darwin native API references.
const std = @import("std");
pub fn steps(b: *std.Build, parent: *std.Build.Step) void {
    const sys = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = b.graph.host, .link_libc = true });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = sys, .filters = &.{"platform clock:"} }));
    const clock = b.step("test-platform-clock-host", "Actual monotonic counter advances across elapsed time");
    clock.dependOn(&run.step);
    parent.dependOn(clock);
    const target = b.resolveTargetQuery(.{ .cpu_arch = .aarch64, .os_tag = .ios });
    const native = b.createModule(.{ .root_source_file = b.path("zig/src/platform/sys.zig"), .target = target, .link_libc = true });
    const object = b.addObject(.{ .name = "darwin-sys", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/platform_darwin_sys.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "sys", .module = native }},
    }) });
    const symbols = b.addSystemCommand(&.{ "python3", "tools/zig/check_darwin_sys_symbols.py" });
    symbols.addFileArg(object.getEmittedBin());
    const darwin = b.step("test-platform-darwin-sys-host", "iOS object must reference all three native Darwin APIs");
    darwin.dependOn(&symbols.step);
    parent.dependOn(darwin);
}
