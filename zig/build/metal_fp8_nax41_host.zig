//! TF_METAL_FP8_NAX41's default-off gate at the Ling, Dory and Inkling 2 Metal load sites, under a counting fake.
const std = @import("std");

pub fn tests(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, test_step: *std.Build.Step) void {
    const m = @import("inkling2_host.zig").module(b, target, optimize, "zig/src/metal_fp8_nax41_host_test.zig");
    const fake = b.createModule(.{ .root_source_file = b.path("zig/src/families/ling/native_metal_fake.zig"), .target = target, .optimize = optimize });
    m.addImport("metal", fake);
    const ref = b.createModule(.{ .root_source_file = b.path("zig/src/families/inkling2/metal/ref.zig"), .target = target, .optimize = optimize });
    ref.addImport("metal", fake);
    m.addImport("inkling2_metal_ref", ref);
    m.addImport("ling_sources", b.createModule(.{ .root_source_file = b.path("zig/kernels/metal/ling_sources.zig"), .target = target, .optimize = optimize }));
    // Ling's native modules read safetensors.fitq; the one fitq.zig file stays in the real core module.
    const st = b.createModule(.{
        .root_source_file = b.addWriteFiles().add("nax41_fake_st.zig", "pub const fitq = @import(\"core\").fitq;\n"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "core", .module = m.import_table.get("core").? }},
    });
    m.addImport("safetensors", st);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = m }));
    b.step("test-metal-fp8-nax41-host", "TF_METAL_FP8_NAX41: default 0 loads no Ling, Dory or Inkling 2 *_nax41 pipeline, 1 opts in, bad text is refused").dependOn(&run.step);
    test_step.dependOn(&run.step);
}
