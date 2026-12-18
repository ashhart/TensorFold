//! The refusal for a model_type no native backend serves, pinned without a device: 0.6.6's hint only for its types.
const std = @import("std");

pub fn steps(b: *std.Build, all: *std.Build.Step) void {
    const host = b.graph.host;
    const hf_mod = b.createModule(.{ .root_source_file = b.path("zig/src/cli/hf_fallback_test.zig"), .target = host, .optimize = .Debug });
    const hf_step = b.step("test-hf-fallback-host", "Opt-in Hugging Face bridge handoff and HTTP contracts without GPU dependencies");
    hf_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = hf_mod })).step);
    const hf_python = b.addSystemCommand(&.{ "python3", "-B", "-m", "unittest", "tools/hf_fallback/test_hf_fallback_server.py" });
    hf_step.dependOn(&hf_python.step);
    if (b.top_level_steps.get("test-hf-fallback-cli-host")) |cli_step| hf_step.dependOn(&cli_step.step);
    const hf_env = b.createModule(.{ .root_source_file = b.path("zig/src/platform/environment.zig"), .target = host, .link_libc = true });
    hf_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = hf_env, .filters = &.{"environment: valid forms"} })).step);
    all.dependOn(hf_step);
    if (b.top_level_steps.get("test-cli-host")) |cli_step| cli_step.step.dependOn(hf_step);
    const mod = b.createModule(.{ .root_source_file = b.path("zig/src/native/no_backend.zig"), .target = host, .optimize = .Debug });
    const step = b.step("test-no-backend-host", "The no-backend refusal: 0.6.6's install hint only for the types 0.6.6 serves");
    step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = mod })).step);
    all.dependOn(step);

    const handoff_mod = b.createModule(.{ .root_source_file = b.path("zig/src/cli/dsv41_handoff.zig"), .target = host, .optimize = .Debug });
    const handoff_step = b.step("test-dsv41-handoff-host", "DeepSeek-V4.1 serve sibling handoff, refusal hints, and missing-binary fallbacks");
    handoff_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = handoff_mod })).step);
    const recipe_test = b.addSystemCommand(&.{ "python3", "-B" });
    recipe_test.addFileArg(b.path("tools/tests/test_dsv41_metal_recipe.py"));
    handoff_step.dependOn(&recipe_test.step);
    all.dependOn(handoff_step);
    if (b.top_level_steps.get("test-cli-host")) |cli_step| cli_step.step.dependOn(handoff_step);
}
