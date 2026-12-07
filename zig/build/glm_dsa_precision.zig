//! GLM DSA prompt precision admission and actual encoder regression without a device.
const std = @import("std");
pub fn tests(b: *std.Build, all: *std.Build.Step) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_prefill_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{.{ .name = "metal", .module = b.createModule(.{ .root_source_file = b.path("zig/gemma4_recording_metal.zig") }) }} });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"GLM DSA precision:"} }));
    b.step("test-glm-dsa-precision-host", "Default F32 dispatch and strict opt-in at both GLM prompt precision seams").dependOn(&run.step);
    all.dependOn(&run.step);
    const counting = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_counting_metal.zig") });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    const drafter = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_dflash2_host.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = counting }, .{ .name = "kernel_sources", .module = sources } } });
    const drafter_run = b.addRunArtifact(b.addTest(.{ .root_module = drafter, .filters = &.{"GLM DSA DFlash2:"} }));
    b.step("test-glm-dsa-dflash2-host", "DFlash2 drafter loading frees all it took at every failed step and refuses malformed geometry, without a device").dependOn(&drafter_run.step);
    all.dependOn(&drafter_run.step);
}

pub fn compileSteps(b: *std.Build, metal: *std.Build.Module, engine: *std.Build.Module) void {
    const root = b.createModule(.{ .root_source_file = b.path("zig/glm_dsa_contract_compile.zig"), .target = b.graph.host, .optimize = .debug, .link_libc = true, .imports = &.{ .{ .name = "metal", .module = metal }, .{ .name = "kernel_sources", .module = engine.import_table.get("kernel_sources").? }, .{ .name = "tensorfold", .module = engine }, .{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) } } });
    const object = b.addObject(.{ .name = "glm-dsa-contract", .root_module = root });
    _ = object.getEmittedBin();
    b.step("compile-glm-dsa-contract-host", "Compile loading, prompt execution and each numeric hook without shaders or linking").dependOn(&object.step);
    const formula = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_glm_dsa_moe_ref.zig"), .target = b.graph.host, .optimize = .debug });
    const draft_formula = b.createModule(.{ .root_source_file = b.path("zig/tests/contract/metal_glm_dsa_draft_ref.zig"), .target = b.graph.host, .optimize = .debug, .imports = &.{.{ .name = "contract", .module = @import("kernel_contract.zig").module(b, b.graph.host, .debug) }} });
    const formulas = b.step("test-glm-dsa-formula-host", "Independent stored-format and drafter rounding controls without devices");
    formulas.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = draft_formula })).step);
    formulas.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = formula })).step);
}
