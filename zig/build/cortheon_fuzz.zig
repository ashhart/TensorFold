//! `zig build fuzz-cortheon`: Cortheon's readers of untrusted bytes under zig/src/server/cortheon/fuzz.zig.
const std = @import("std");
const Module = std.Build.Module;

/// The harness's tests (seeds, 100,000 structure-aware edits, linear time); `--fuzz=N` adds N coverage-guided inputs.
pub fn add(b: *std.Build, target: std.Build.ResolvedTarget, api: *Module, tokenizer: *Module, template: *Module, core: *Module, build_options: *std.Build.Step.Options) void {
    const about = "fuzz-cortheon's build: safe (default) or fast, as shipped";
    const optimize = b.option(std.builtin.OptimizeMode, "fuzz-optimize", about) orelse .safe;
    const harness = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("zig/src/server/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "engine_api", .module = api },
                .{ .name = "tokenizer", .module = tokenizer },
                .{ .name = "template", .module = template },
                .{ .name = "core", .module = core },
            },
        }),
        .filters = &.{"cortheon.fuzz."},
    });
    _ = @import("server.zig").addTo(b, harness.root_module, target, optimize);
    // the server reads this build's release, so both test roots carry build_options as the server tests do
    harness.root_module.addOptions("build_options", build_options);
    const step = b.step("fuzz-cortheon", "Cortheon's page, link, search and filter readers under the fuzz harness");
    step.dependOn(&b.addRunArtifact(harness).step);
    const host = b.createModule(.{
        .root_source_file = b.path("zig/src/server/cortheon_host_test.zig"),
        .target = target,
        .optimize = .debug,
        .link_libc = true,
    });
    for (harness.root_module.import_table.keys(), harness.root_module.import_table.values()) |name, module|
        host.addImport(name, module);
    const tests = b.addTest(.{ .root_module = host, .filters = &.{"cortheon."} });
    b.step("test-cortheon-host", "Cortheon routing, research and scripted server checks with a fake web")
        .dependOn(&b.addRunArtifact(tests).step);
}
