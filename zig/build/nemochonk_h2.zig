//! Host-only NemoChonk overlay preparation and format tests.
const std = @import("std");

fn module(b: *std.Build, path: []const u8) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path(path),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
        .link_libc = true,
    });
}

pub fn add(b: *std.Build) void {
    const core = module(b, "zig/src/core/root.zig");
    const decoder = module(b, "zig/src/core/exl3_projection_decode.zig");
    decoder.addImport("core", core);
    const path = "zig/src/families/nemochonk/h2.zig";
    const tool = module(b, path);
    const check = module(b, path);
    for ([_]*std.Build.Module{ tool, check }) |m| {
        m.addImport("core", core);
        m.addImport("exl3_projection_decode", decoder);
    }
    const exe = b.addExecutable(.{ .name = "tf-nemochonk-h2", .root_module = tool });
    b.step("tf-nemochonk-h2", "Prepare a Nano H2 overlay for native NemoChonk loaders").dependOn(&b.addInstallArtifact(exe, .{}).step);

    check.addImport("vulkan_nc", module(b, "engines/vulkan_tf/src/nemochonk_weights_io.zig"));
    if (b.graph.host.result.os.tag == .macos) {
        check.addImport("core_bridge", core);
        check.addImport("metal", module(b, "zig/src/metal/metal.zig"));
        check.linkFramework("Metal", .{});
        check.linkFramework("Foundation", .{});
    }
    const tests = b.addTest(.{ .root_module = check, .filters = &.{"NemoChonk H2"} });
    b.step("test-nemochonk-h2", "Check H2 projection decoding and checkpoint selection").dependOn(&b.addRunArtifact(tests).step);
}
