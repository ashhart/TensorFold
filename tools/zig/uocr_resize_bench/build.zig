const std = @import("std");

pub fn build(b: *std.Build) void {
    const tree = b.option([]const u8, "tree", "TensorFold source tree") orelse @panic("pass -Dtree=/path/to/TensorFold");
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const bf16 = b.createModule(.{
        .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ tree, "zig/src/core/bf16_round.zig" }) },
        .target = target,
        .optimize = optimize,
    });
    const resize = b.createModule(.{
        .root_source_file = .{ .cwd_relative = b.pathJoin(&.{ tree, "zig/src/families/uocr/resize.zig" }) },
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "bf16_round", .module = bf16 }},
    });
    const root = b.createModule(.{
        .root_source_file = b.path("main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "resize", .module = resize }},
    });
    b.installArtifact(b.addExecutable(.{ .name = "uocr-resize", .root_module = root }));
    const unit = b.addTest(.{ .root_module = resize });
    b.step("test", "Run the UOCR resize tests").dependOn(&b.addRunArtifact(unit).step);
}
