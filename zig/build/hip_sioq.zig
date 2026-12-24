//! SiOQ v0.9.8 HIP kernel group and host test wiring extracted from `zig/build/hip.zig`.
const std = @import("std");
const Source = @import("hip.zig").Source;

pub const groups = [_]Source{
    .{ .path = "quant/sioq_v098.hip", .strict = true },
};

pub fn addHostTests(b: *std.Build, test_step: *std.Build.Step, native_mod: *std.Build.Module, hip_mod: *std.Build.Module) void {
    const native_host_tests = b.addRunArtifact(b.addTest(.{ .root_module = native_mod }));
    test_step.dependOn(&native_host_tests.step);
    b.step("test-native-hip-host", "Native HIP family offers and flags without a device").dependOn(&native_host_tests.step);
    const mg_hip_mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/muse_glimmer/hip_sioq.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{
            .{ .name = "core", .module = native_mod.import_table.get("core").? },
            .{ .name = "hip", .module = hip_mod },
        },
    });
    const mg_hip_host = b.addRunArtifact(b.addTest(.{ .root_module = mg_hip_mod }));
    b.step("test-muse-glimmer-hip-host", "Muse-Glimmer HIP SiOQ v0.9.8 host tests without devices").dependOn(&mg_hip_host.step);
    test_step.dependOn(&mg_hip_host.step);
}
