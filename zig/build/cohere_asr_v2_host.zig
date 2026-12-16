//! Cohere ASR v2's host checks: config and tensor admission, and the BF16 forward against its oracle, no GPU.
const std = @import("std");

pub fn steps(b: *std.Build, test_step: *std.Build.Step) void {
    const host = b.graph.host;
    const bf16_round = b.createModule(.{ .root_source_file = b.path("zig/src/core/bf16_round.zig"), .target = host });
    const act_ref = b.createModule(.{ .root_source_file = b.path("zig/src/core/act_ref.zig"), .target = host });
    act_ref.addImport("bf16_round", bf16_round);
    const family = b.createModule(.{
        .root_source_file = b.path("zig/src/families/cohere_asr_v2/cohere_asr_v2.zig"),
        .target = host,
        .link_libc = true,
    });
    family.addImport("config_fields", b.createModule(.{ .root_source_file = b.path("zig/src/core/config_fields.zig"), .target = host }));
    family.addImport("safetensors", b.createModule(.{ .root_source_file = b.path("zig/src/core/safetensors.zig"), .target = host, .link_libc = true }));
    family.addImport("bf16_round", bf16_round);
    family.addImport("mel", b.createModule(.{ .root_source_file = b.path("zig/src/core/mel.zig"), .target = host }));
    family.addImport("act_ref", act_ref);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = family }));
    const checks = b.step("test-cohere-asr-v2-host", "Cohere ASR v2 host: config and tensor admission, the BF16 forward against its oracle");
    checks.dependOn(&run.step);
    test_step.dependOn(checks);
}
