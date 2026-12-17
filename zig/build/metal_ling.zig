//! Ling Metal module construction shared by native, test, and release targets.
const std = @import("std");

pub fn module(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engine: *std.Build.Module, lanes: *std.Build.Module) *std.Build.Module {
    const ling_sources = b.createModule(.{
        .root_source_file = b.path("zig/kernels/metal/ling_sources.zig"),
        .target = target,
        .optimize = optimize,
    });
    const ling = b.createModule(.{
        .root_source_file = b.path("zig/src/families/ling/ling.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "metal", .module = metal },
            .{ .name = "ling_sources", .module = ling_sources },
            .{ .name = "safetensors", .module = b.createModule(.{
                .root_source_file = b.path("zig/src/families/ling/core_safetensors.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "core", .module = engine }},
            }) },
            .{ .name = "lanes", .module = lanes },
        },
    });
    return ling;
}
