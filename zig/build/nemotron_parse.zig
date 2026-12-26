//! Parse's device-free config, tensor index, and image processor tests.
const std = @import("std");
pub fn hostTests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const lanes = b.createModule(.{ .root_source_file = b.path("zig/src/core/lanes/lanes.zig"), .target = target, .link_libc = true });
    const core = b.createModule(.{ .root_source_file = b.path("zig/src/core/root.zig"), .target = target, .link_libc = true });
    core.addImport("gpu_memory", @import("gpu_memory.zig").module(b, target));
    core.addImport("tokenizer", b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/tokenizer.zig"), .target = target, .link_libc = true }));
    const options = b.addOptions();
    options.addOption(?[]const u8, "model_dir", b.option([]const u8, "parse-model-dir", "Existing Nemotron Parse checkpoint for host validation"));
    options.addOption(?[]const u8, "reference_dir", b.option([]const u8, "parse-reference-dir", "Existing upstream Parse processor fixture directory"));
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron_parse/host_test.zig"),
        .target = target,
        .link_libc = true,
        .imports = &.{ .{ .name = "core", .module = core }, .{ .name = "lanes", .module = lanes } },
    });
    mod.addOptions("parse_options", options);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true; // optional checkpoint data is outside the source tree
    all.dependOn(&run.step);
    b.step("test-nemotron-parse-host", "Parse config, tensor schema and image preparation without GPU work").dependOn(&run.step);
    encDecTests(b, all);
}

/// v1.2/2.0 (transformers #51220): config and processor admission, tensor map and float64 forward.
fn encDecTests(b: *std.Build, all: *std.Build.Step) void {
    const target = b.graph.host;
    const mod = b.createModule(.{
        .root_source_file = b.path("zig/src/families/nemotron_parse/encdec_test.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "config_fields", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = target }) },
            .{ .name = "safetensors", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = target, .link_libc = true }) },
            .{ .name = "act_ref", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/act_ref.zig"), .target = target }) },
        },
    });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    all.dependOn(&run.step);
    b.step("test-nemotron-parse-encdec-host", "Parse v1.2/2.0 config, tensor map and float64 forward, no GPU").dependOn(&run.step);
}
