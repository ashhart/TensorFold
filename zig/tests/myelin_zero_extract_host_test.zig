//! Source and configuration audit proving default `-Dmyelin=false` core builds embed zero Myelin/Hive/NVRTC/HTML.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const update = @import("cli_update");
const t = std.testing;

test "zero-myelin extraction: extracted Myelin/Hive directories and HTML assets are absent from core" {
    const removed = [_][]const u8{
        "zig/src/core/myelin",
        "zig/src/core/lane_projection_myelin.zig",
        "zig/src/core/graph/myelin_contract.zig",
        "zig/src/core/myelin_host_root.zig",
        "zig/src/cuda/myelin",
        "zig/src/server/myelin.html",
        "zig/src/server/myelin_guide.html",
        "zig/src/server/myelin_help.html",
        "zig/src/server/myelin_script.html",
        "zig/src/server/myelin_actions.html",
        "zig/src/server/myelin_hive_routes.zig",
        "zig/src/server/myelin_hive_registry_url.zig",
        "zig/build/myelin_host.zig",
        "zig/build/myelin_compile.zig",
        "zig/build/myelin_hive_cli_host.zig",
        "zig/build/myelin_hive_client_host.zig",
        "zig/build/myelin_hive_daemon.zig",
        "zig/build/myelin_hive_engine_host.zig",
        "zig/build/myelin_hive_routes_host.zig",
        "hive-server",
    };
    const cwd = std.Io.Dir.cwd();
    for (removed) |path| {
        const res = cwd.statFile(t.io, path, .{});
        try t.expectError(error.FileNotFound, res);
    }
}

test "zero-myelin extraction: passive adapters contain zero embedded HTML, NVRTC, or Hive code" {
    const adapters = [_][]const u8{
        "zig/src/server/myelin.zig",
        "zig/src/native/day0_cuda.zig",
        "zig/src/native/day0_metal.zig",
        "zig/src/native/qwen27_myelin.zig",
        "zig/src/native/muse_glimmer_myelin.zig",
        "zig/src/core/lane_host_myelin.zig",
        "zig/src/core/myelin_api.zig",
        "zig/src/cli/settings_hive.zig",
    };
    const forbidden = [_][]const u8{
        "<!DOCTYPE",
        "<html",
        "@embedFile(\"myelin",
        "libnvrtc",
        "nvrtcCompileProgram",
        "nvrtcCreateProgram",
        "Ed25519",
    };
    const cwd = std.Io.Dir.cwd();
    for (adapters) |path| {
        const bytes = try cwd.readFileAlloc(t.io, path, t.allocator, .limited(64 * 1024));
        defer t.allocator.free(bytes);
        for (forbidden) |needle| {
            try t.expect(std.mem.indexOf(u8, bytes, needle) == null);
        }
    }
}

test "zero-myelin extraction: build.zig.zon marks tf_myelin dependency lazy" {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, "build.zig.zon", t.allocator, .limited(32 * 1024));
    defer t.allocator.free(bytes);
    try t.expect(std.mem.indexOf(u8, bytes, ".tf_myelin") != null);
    try t.expect(std.mem.indexOf(u8, bytes, ".lazy = true") != null);
}

test "zero-myelin extraction: update asset selection preserves standard vs myelin sticky editions" {
    const ver: update.SemVer = .{ .major = 1, .minor = 4, .patch = 8 };
    const mac_std = try update.selectAsset(t.allocator, .{ .os = .macos, .arch = .arm64, .backend = .metal, .edition = .standard }, ver);
    defer mac_std.deinit(t.allocator);
    try t.expectEqualStrings("tensorfold-1.4.8-macos-arm64.tar.gz", mac_std.asset.asset_name);

    const mac_my = try update.selectAsset(t.allocator, .{ .os = .macos, .arch = .arm64, .backend = .metal, .edition = .myelin }, ver);
    defer mac_my.deinit(t.allocator);
    try t.expectEqualStrings("tensorfold-1.4.8-macos-arm64-myelin.tar.gz", mac_my.asset.asset_name);

    const lin_std = try update.selectAsset(t.allocator, .{ .os = .linux, .arch = .x86_64, .backend = .cuda, .edition = .standard }, ver);
    defer lin_std.deinit(t.allocator);
    try t.expectEqualStrings("tensorfold-1.4.8-linux-x86_64.tar.gz", lin_std.asset.asset_name);

    const lin_my = try update.selectAsset(t.allocator, .{ .os = .linux, .arch = .x86_64, .backend = .cuda, .edition = .myelin }, ver);
    defer lin_my.deinit(t.allocator);
    try t.expectEqualStrings("tensorfold-1.4.8-linux-x86_64-myelin.tar.gz", lin_my.asset.asset_name);

    _ = myelin_opts.enabled;
}
