//! Device-free default-selection checks and compilation of the real fast-MoE device fixtures.
const std = @import("std");
pub fn add(b: *std.Build) void {
    const target = b.graph.host;
    const metal = b.createModule(.{ .root_source_file = b.path("zig/src/metal/metal.zig"), .target = target, .link_libc = true });
    const sources = b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/sources.zig") });
    sources.addAnonymousImport("nemotron_packed_metallib", .{ .root_source_file = b.addWriteFiles().add("exl3-prompt-empty.zig", "pub const bytes = \"\";\n") });
    const p = @import("dsv41_metal.zig").package(b, metal, sources, .ReleaseSafe);
    const projection = p.pkg.import_table.get("exl3_proj").?;
    const baseline = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_fast_baseline.zig"), .target = target, .imports = &.{.{ .name = "kernel_sources", .module = sources }} });
    const root = b.createModule(.{ .root_source_file = b.path("zig/tests/exl3_prompt_fast_host.zig"), .target = target, .optimize = .ReleaseSafe, .imports = &.{ .{ .name = "family", .module = p.pkg }, .{ .name = "exl3_proj", .module = projection }, .{ .name = "baseline", .module = baseline } } });
    const run = b.addRunArtifact(b.addTest(.{ .root_module = root, .filters = &.{"EXL3 fast default:"} }));
    run.has_side_effects = true;
    run.setCwd(b.path("."));
    b.step("test-exl3-fast-default-host", "Frozen-main chunking, arithmetic identity and byte-comparator controls").dependOn(&run.step);
    const fixture = b.createModule(.{ .root_source_file = b.path("zig/src/core/exl3_fast_test.zig"), .target = target, .link_libc = true });
    for (projection.import_table.keys(), projection.import_table.values()) |name, module| fixture.addImport(name, module);
    const object = b.addTest(.{ .root_module = fixture, .emit_object = true });
    _ = object.getEmittedBin();
    b.step("compile-exl3-fast-default-host", "Compile fast routed, planner and fused-chain device fixtures without execution").dependOn(&object.step);
    @import("exl3_combpost_host.zig").add(b, p.pkg, projection);
}
