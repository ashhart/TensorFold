//! Packs the images a binary embeds with one host tool (zig/src/core/boot_diet), and wires their host tests.
const std = @import("std");

var packer: ?*std.Build.Step.Compile = null;

/// `plain` as `boot_diet` unpacks it; the tool checks every byte comes back before it writes.
pub fn pack(b: *std.Build, plain: std.Build.LazyPath) std.Build.LazyPath {
    const tool = packer orelse b.addExecutable(.{ .name = "pack-image", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/core/boot_diet/pack_tool.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    }) });
    packer = tool;
    const run = b.addRunArtifact(tool);
    run.addFileArg(plain);
    return run.addOutputFileArg("packed.image");
}

/// The codec's own cases, and one kernel longer than the decoder's window, packed by the build's tool.
pub fn tests(b: *std.Build, test_step: *std.Build.Step, optimize: std.builtin.OptimizeMode) void {
    const kernel = b.path("zig/kernels/metal/core/deltanet.metal");
    const files = b.addWriteFiles();
    _ = files.addCopyFile(kernel, "plain");
    _ = files.addCopyFile(pack(b, kernel), "image");
    const names = "pub const plain = @embedFile(\"plain\");\npub const image = @embedFile(\"image\");\n";
    const built = b.createModule(.{ .root_source_file = files.add("built.zig", names) });
    const root = b.createModule(.{
        .root_source_file = b.path("zig/src/core/boot_diet/boot_diet_test.zig"),
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{.{ .name = "built", .module = built }},
    });
    const step = b.step("test-boot-diet-host", "Packed images come back exact, and damaged ones are refused");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = root })).step);
    test_step.dependOn(step);
}
