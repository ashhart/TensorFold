//! GEGLU erf host checks in Debug and ReleaseSafe: fp32 erf rounded once, the tanh control, BF16 contract ranges.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const host = b.step("test-geglu-erf-host", "GEGLU through the exact erf GELU: 0-ulp fp32 erf, tanh control, no GPU");
    const spark = b.step("test-spark25-config-host", "Spark2.5 config admission, its hidden_act through the GEGLU erf map, no GPU");
    for ([_]std.builtin.OptimizeMode{ .Debug, .ReleaseSafe }) |mode| {
        const t = b.graph.host;
        const op = b.createModule(.{ .root_source_file = b.path("zig/src/core/geglu_erf.zig"), .target = t, .optimize = mode });
        const bf = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig"), .target = t, .optimize = mode });
        const act_ref = b.createModule(.{ .root_source_file = b.path("zig/src/core/act_ref.zig"), .target = t, .optimize = mode });
        act_ref.addImport("bf16_round", bf);
        const checks = b.createModule(.{
            .root_source_file = b.path("zig/src/core/geglu_erf_test.zig"),
            .target = t,
            .optimize = mode,
            .link_libc = true,
            .imports = &.{.{ .name = "act_ref", .module = act_ref }},
        });
        host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = op })).step);
        host.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = checks })).step);
        const rope = b.createModule(.{ .root_source_file = b.path("zig/src/core/rope_freq.zig"), .target = t, .optimize = mode });
        const shim = b.addWriteFiles().add("spark25-config-core.zig", "pub const rope_freq = @import(\"rope_freq\");\npub const geglu_erf = @import(\"geglu_erf\");\n");
        const core = b.createModule(.{ .root_source_file = shim, .target = t, .optimize = mode, .imports = &.{ .{ .name = "rope_freq", .module = rope }, .{ .name = "geglu_erf", .module = op } } });
        const config = b.createModule(.{
            .root_source_file = b.path("zig/src/families/spark25/config.zig"),
            .target = t,
            .optimize = mode,
            .imports = &.{
                .{ .name = "config_fields", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = t, .optimize = mode }) },
                .{ .name = "checkpoint_eos", .module = b.createModule(.{ .root_source_file = b.path("zig/src/core/tokenizer/eos.zig"), .target = t, .optimize = mode }) },
                .{ .name = "core", .module = core },
            },
        });
        spark.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = config })).step);
    }
    all.dependOn(host);
    all.dependOn(spark);
}
