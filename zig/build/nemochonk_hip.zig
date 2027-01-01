//! NemoChonk Nano host checks for the HIP backend.
const std = @import("std");
const Module = std.Build.Module;
const Target = std.Build.ResolvedTarget;
const Mode = std.builtin.OptimizeMode;
const family_dir = "zig/src/families/nemochonk/";

fn base(b: *std.Build, target: Target, mode: Mode, hip: *Module, comptime root: []const u8) *Module {
    const shared = b.createModule(.{ .root_source_file = b.path(family_dir ++ "config.zig"), .target = target, .optimize = mode });
    // qwen35_layers.wire binds the shared config_fields module once per target.
    const m = b.createModule(.{ .root_source_file = b.path(family_dir ++ root), .target = target, .optimize = mode, .link_libc = true });
    m.addImport("hip", hip);
    m.addImport("nemochonk_config", shared);
    m.addImport("nemochonk_gdp_chunk", b.createModule(.{ .root_source_file = b.path(family_dir ++ "gdp_chunk.zig"), .target = target, .optimize = mode }));
    return m;
}

pub fn tests(b: *std.Build, hip: *Module, api: *Module, test_step: *std.Build.Step) void {
    const family = base(b, b.graph.host, .Debug, hip, "hip/host.zig");
    family.addImport("core", hip.import_table.get("core").?);
    family.addImport("engine_api", api);
    const step = b.step("test-nemochonk-hip-host", "NemoChonk HIP plans, ABI and checkpoint layout");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    test_step.dependOn(step);
}
