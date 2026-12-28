//! The frozen server parity goldens: a Zig check drives fake_serve over recorded answers, on macOS and Linux hosts.

const std = @import("std");

/// `zig build test-golden` over the server tests' module; `engines` is the platform registry `cli/hub.zig` reads.
pub fn step(b: *std.Build, target: std.Build.ResolvedTarget, server: *std.Build.Module, api: *std.Build.Module, tokenizer: *std.Build.Module, template: *std.Build.Module, engines: *std.Build.Module) void {
    const fake_serve = b.addExecutable(.{ .name = "fake_serve", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/server/fake_serve.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{ .{ .name = "server", .module = server }, .{ .name = "engine_api", .module = api }, .{ .name = "tokenizer", .module = tokenizer }, .{ .name = "template", .module = template } },
    }) });
    // golden_check calls getpid for its scratch folder, so it links libc (macOS links it anyway)
    const golden_check = b.addExecutable(.{ .name = "golden_check", .root_module = b.createModule(.{
        .root_source_file = b.path("zig/tests/server/golden_check.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
    }) });
    // the key files it writes for the server are made owner-only on Windows by the server's own ACL helper
    golden_check.root_module.addImport("file_acl", b.createModule(.{ .root_source_file = b.path("zig/src/server/file_acl.zig"), .target = target }));
    const all = b.step("test-golden", "Frozen parity answers and native HTTP security goldens");
    for ([_][]const u8{ "cases.json", "security-cases.json" }) |file| {
        const run = b.addRunArtifact(golden_check);
        run.addArtifactArg(fake_serve);
        run.addFileArg(b.path(b.fmt("zig/tests/server/golden/{s}", .{file})));
        run.addDirectoryArg(b.path("zig/tests/server/golden"));
        run.addDirectoryArg(b.path("zig/tests/server/fixtures"));
        run.setCwd(b.path("."));
        // it opens every file under these folders, and a directory input hashes only their names
        run.has_side_effects = true;
        all.dependOn(&run.step);
        if (std.mem.eql(u8, file, "security-cases.json")) b.step("test-security-golden-host", "Native HTTP key, host and origin security with the local fake server").dependOn(&run.step);
    }
    // serve --router over real serve children: fake_serve under the router's keys, loads, stops and restarts
    if (target.result.os.tag != .windows) {
        const children = b.addOptions();
        children.addOptionPath("path", fake_serve.getEmittedBin());
        const router = b.createModule(.{ .root_source_file = b.path("zig/src/server/router_serve_test.zig"), .target = target, .optimize = .Debug, .link_libc = true });
        for (server.import_table.keys(), server.import_table.values()) |name, module| router.addImport(name, module);
        router.addOptions("fake_serve_exe", children);
        const run = b.addRunArtifact(b.addTest(.{ .root_module = router, .filters = &.{"serve --router: real serve children"} }));
        run.setCwd(b.path("."));
        run.has_side_effects = true; // it starts processes and reads zig/tests/server/fixtures
        b.step("test-router-serve-host", "serve --router over fake_serve children: their own keys, replies, --max-loaded and restarts").dependOn(&run.step);
    }
    const security = b.step("test-server-security", "API authentication and hostile HTTP framing on the CPU");
    security.dependOn(@import("nccl_auth_host.zig").step(b)); // NCCL opens only behind the rank key proof
    const wire = b.addSystemCommand(&.{"python3"});
    wire.addFileArg(b.path("zig/tests/server/security_check.py"));
    wire.addArtifactArg(fake_serve);
    wire.addArg("--fixtures");
    wire.addDirectoryArg(b.path("zig/tests/server/fixtures"));
    wire.setCwd(b.path("."));
    security.dependOn(&wire.step);
    const inherited = b.addSystemCommand(&.{"python3"}); // --listen-fd through a real parent, sibling and orphaned server
    inherited.addFileArg(b.path("zig/tests/server/listen_fd_check.py"));
    inherited.addArtifactArg(fake_serve);
    inherited.addArg("--fixtures");
    inherited.addDirectoryArg(b.path("zig/tests/server/fixtures"));
    inherited.setCwd(b.path("."));
    security.dependOn(&inherited.step);
    security.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = server, .filters = &.{"security:"} })).step);
    // pull's model_index.json admission reads the same core module the platform registry was built with
    const core = engines.import_table.get("core") orelse b.createModule(.{
        .root_source_file = b.path("zig/src/core/root.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "tokenizer", .module = tokenizer }},
    });
    const pull = b.step("test-pull-security", "Checkpoint download paths, byte limits and metadata refusal on the CPU");
    for ([_][]const u8{ "zig/src/cli/hub.zig", "zig/src/cli/pull.zig", "zig/src/cli/pull_test.zig", "zig/src/cli/pull_security_test.zig" }) |path| {
        const checks = b.addTest(.{ .root_module = b.createModule(.{
            .root_source_file = b.path(path),
            .target = target,
            .optimize = .Debug,
            .link_libc = true,
            .imports = &.{ .{ .name = "native_engines", .module = engines }, .{ .name = "core", .module = core } },
        }), .filters = &.{"security:"} });
        const run = b.addRunArtifact(checks);
        run.setCwd(b.path("."));
        pull.dependOn(&run.step);
    }
    const oracle = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("zig/src/cli/cuda_checks.zig"),
        .target = target,
        .optimize = .Debug,
        .link_libc = true,
        .imports = &.{.{ .name = "core", .module = core }},
    }), .filters = &.{"security:"} });
    const oracle_run = b.addRunArtifact(oracle);
    oracle_run.setCwd(b.path("."));
    pull.dependOn(&oracle_run.step);
}
