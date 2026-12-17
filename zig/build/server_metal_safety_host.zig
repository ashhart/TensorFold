//! Host verification of image ownership, whole reply completion, float metadata and request deadlines.
const std = @import("std");

pub fn steps(b: *std.Build) void {
    const step = b.step("test-server-metal-safety-host", "Image cleanup and HTTP safety paths in Debug and ReleaseSafe");
    for ([_]std.builtin.OptimizeMode{ .debug, .safe }) |mode| {
        const replies = @import("inkling2_host.zig").module(b, b.graph.host, mode, "zig/src/server/reply_safety_test.zig");
        _ = @import("server.zig").addTo(b, replies, b.graph.host, mode);
        const filters: []const []const u8 = &.{ "reply safety:", "http deadline:", "HTTP limits:", "speech metadata:" };
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = replies, .filters = filters })).step);
        const images = @import("inkling2_host.zig").module(b, b.graph.host, mode, "zig/inkling2_image_rows_host.zig");
        const metal = b.createModule(.{
            .root_source_file = b.path("zig/inkling2_recording_metal.zig"),
            .target = b.graph.host,
            .optimize = mode,
        });
        metal.addImport("lanes", images.import_table.get("lanes").?);
        metal.addImport("real_metal", images.import_table.get("metal").?);
        images.addImport("metal", metal);
        images.import_table.get("inkling2_metal_ref").?.addImport("metal", metal);
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = images, .filters = &.{"image rows safety:"} })).step);
    }
}
