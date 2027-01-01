//! Native NemoChonk Nano, with a CPU-only host suite and four family-owned code objects.
const std = @import("std");
const Module = std.Build.Module;
const Target = std.Build.ResolvedTarget;
const Mode = std.builtin.OptimizeMode;
const family_dir = "zig/src/families/nemochonk/";

const paths = [_][]const u8{
    "nemochonk/mxfp4.hip",
    "nemochonk/dense_wide.hip",
    "nemochonk/gdp.hip",
    "nemochonk/dsa.hip",
};

pub fn groups(comptime Source: type) [paths.len]Source {
    var out: [paths.len]Source = undefined;
    for (&out, paths) |*group, path| group.* = .{ .path = path, .strict = true };
    return out;
}

fn base(b: *std.Build, target: Target, mode: Mode, hip: *Module, comptime root: []const u8) *Module {
    const shared = b.createModule(.{ .root_source_file = b.path(family_dir ++ "config.zig"), .target = target, .optimize = mode });
    // qwen35_layers.wire binds the shared config_fields module once per target, including contract builds.
    const m = b.createModule(.{ .root_source_file = b.path(family_dir ++ root), .target = target, .optimize = mode, .link_libc = true });
    m.addImport("hip", hip);
    m.addImport("nemochonk_config", shared);
    m.addImport("nemochonk_gdp_chunk", b.createModule(.{ .root_source_file = b.path(family_dir ++ "gdp_chunk.zig"), .target = target, .optimize = mode }));
    return m;
}

pub fn ops(b: *std.Build, target: Target, mode: Mode, hip: *Module) *Module {
    return base(b, target, mode, hip, "hip/ops.zig");
}

pub fn module(b: *std.Build, target: Target, mode: Mode, hip: *Module, core: *Module, lanes: *Module, api: *Module, serve: *Module) *Module {
    const m = base(b, target, mode, hip, "hip_root.zig");
    m.addImport("core", core);
    m.addImport("lanes", lanes);
    m.addImport("engine_api", api);
    m.addImport("hip_serve", serve);
    return m;
}

pub fn tests(b: *std.Build, family: *Module, test_step: *std.Build.Step) void {
    const step = b.step("test-nemochonk-hip-host", "NemoChonk HIP plans, ABI, lanes and CPU numerical references");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = family })).step);
    inline for (.{ "mxfp4", "gdp_dsa" }) |name| {
        const path = "zig/tests/hip/nemochonk/" ++ name ++ "_ref_";
        const ref = b.createModule(.{
            .root_source_file = b.path(path ++ "test.zig"),
            .target = b.graph.host,
            .optimize = .Debug,
            .link_libc = true,
            .link_libcpp = true,
        });
        ref.addCSourceFile(.{ .file = b.path(path ++ "host.cpp"), .flags = &.{ "-std=c++17", "-ffp-contract=off", "-fno-fast-math" } });
        step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = ref })).step);
    }
    test_step.dependOn(step);
}

/// Use the actual host registry imports: the rig and contract entry must not cross a Zig module boundary.
pub fn contractTests(b: *std.Build, runner: *Module) void {
    const fixtures = b.createModule(.{
        .root_source_file = b.path("zig/tests/hip/contract_families.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
        .link_libc = true,
    });
    const deps = runner.import_table;
    for (deps.keys(), deps.values()) |k, v| fixtures.addImport(k, v);
    const test_exe = b.addTest(.{ .root_module = fixtures, .filters = &.{"NemoChonk gate:"} });
    const step = b.top_level_steps.get("test-nemochonk-hip-host").?;
    step.step.dependOn(&b.addRunArtifact(test_exe).step);
}
