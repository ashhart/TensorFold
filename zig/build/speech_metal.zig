//! macOS: the speech and music families in the Metal engines (Drama 3, ZONOS3, ACE-Music), plus their own targets.
const std = @import("std");
const drama3_build = @import("drama3_metal.zig");
const zonos3_build = @import("zonos3_metal.zig");
const ace_music_build = @import("ace_music_metal.zig");

pub fn add(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, metal: *std.Build.Module, engines: *std.Build.Module, lanes: *std.Build.Module, metal_std: []const u8, shaders: bool, no_shaders: std.Build.LazyPath, test_step: ?*std.Build.Step, no_compiler: ?*std.Build.Step) void {
    const drama3_lib = drama3_build.metallib(b, metal_std);
    const zonos3_lib = zonos3_build.metallib(b, metal_std);
    if (test_step != null) {
        b.getInstallStep().dependOn(&b.addInstallFile(drama3_lib, "lib/drama3.metallib").step);
        b.getInstallStep().dependOn(&b.addInstallFile(zonos3_lib, "lib/zonos3.metallib").step);
    }
    const drama3_embed = if (shaders) drama3_lib else no_shaders;
    const zonos3_embed = if (shaders) zonos3_lib else no_shaders;
    drama3_build.addNative(b, target, optimize, metal, engines, drama3_embed);
    zonos3_build.addNative(b, target, optimize, metal, engines, lanes, zonos3_embed);
    ace_music_build.addNative(b, target, optimize, metal, engines);
    const step = test_step orelse return;
    drama3_build.targets(b, target, optimize, metal, drama3_embed, step, no_compiler);
    zonos3_build.targets(b, target, optimize, metal, lanes, zonos3_embed, step, no_compiler);
    ace_music_build.targets(b, target, optimize, engines, step);
}
