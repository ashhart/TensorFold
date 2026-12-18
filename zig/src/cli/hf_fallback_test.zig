//! Host-only checks for the opt-in decision, direct argv and contained script resolution.
const std = @import("std");
const bridge = @import("hf_fallback.zig");
const a = std.testing.allocator;
const io = std.testing.io;

test "bridge is strictly opt-in and every native model type always passes through" {
    try std.testing.expect(!bridge.enabled(false, null));
    for ([_][]const u8{ "0", "true", "yes", " 1", "1 ", "" }) |value| {
        try std.testing.expect(!bridge.enabled(false, value));
    }
    try std.testing.expect(bridge.enabled(true, null));
    try std.testing.expect(bridge.enabled(false, "1"));
    for (@import("hf_native_types.zig").model_types) |name| {
        try std.testing.expectEqual(.passthrough, bridge.decide(name, false, true));
        try std.testing.expectEqual(.passthrough, bridge.decide(name, true, false));
    }
    try std.testing.expectEqual(.passthrough, bridge.decide("future_native", true, true));
    try std.testing.expectEqual(.passthrough, bridge.decide("unknown", false, true));
    try std.testing.expectEqual(.passthrough, bridge.decide("", false, true));
    try std.testing.expectEqual(.disabled, bridge.decide("day_zero", false, false));
    try std.testing.expectEqual(.handoff, bridge.decide("day_zero", false, true));
    const hint = try bridge.disabledMessage(a, "day_zero");
    defer a.free(hint);
    try std.testing.expect(std.mem.indexOf(u8, hint, "Unknown architecture 'day_zero'") != null);
    try std.testing.expect(std.mem.indexOf(u8, hint, "--hf-fallback (or TF_HF_FALLBACK=1)") != null);
}

test "bridge argv preserves metacharacters as data and includes only configured secret file" {
    const argv = try bridge.buildArgv(a, "/bin/python3", "/repo/tools/hf_fallback/server.py", .{
        .model = "model;$(touch ignored)",
        .device = "rocm",
        .cache_dir = "cache with spaces",
        .api_key_file = "key-file",
    });
    defer a.free(argv);
    defer a.free(argv[7]);
    try std.testing.expectEqual(@as(usize, 14), argv.len);
    try std.testing.expectEqualStrings("model;$(touch ignored)", argv[3]);
    try std.testing.expectEqualStrings("127.0.0.1", argv[5]);
    try std.testing.expectEqualStrings("8080", argv[7]);
    try std.testing.expectEqualStrings("rocm", argv[9]);
    try std.testing.expectEqualStrings("--api-key-file", argv[12]);
    try std.testing.expectEqualStrings("key-file", argv[13]);
    try std.testing.expectError(error.InvalidDevice, bridge.buildArgv(a, "p", "s", .{ .model = "m", .device = "shell" }));
    try std.testing.expectError(error.InvalidArgument, bridge.buildArgv(a, "p", "s", .{ .model = "m\n" }));
}

test "bridge refuses tensor parallel rank zero and positive follower ranks" {
    var env = std.process.Environ.Map.init(a);
    defer env.deinit();
    try std.testing.expect(!bridge.distributed(1, 0, &env));
    try std.testing.expect(bridge.distributed(2, 0, &env));
    try std.testing.expect(bridge.distributed(1, 1, &env));
}

test "bridge refuses stage followers and every distributed rank or world environment setting" {
    var env = std.process.Environ.Map.init(a);
    defer env.deinit();
    try env.put("TF_STAGE_RANK", "1");
    try env.put("TF_STAGE_WORLD", "2");
    try std.testing.expect(bridge.distributed(1, 0, &env));
    try std.testing.expectEqual(.passthrough, bridge.decide("llama", true, true));
    try std.testing.expect(env.swapRemove("TF_STAGE_RANK"));
    try std.testing.expect(env.swapRemove("TF_STAGE_WORLD"));
    for ([_][]const u8{
        "TF_STAGE_RANK",    "TF_STAGE_WORLD",    "TF_TP_RANK",      "TF_TP_WORLD",
        "TF_GLM_RANK",      "TF_GLM_WORLD",      "TF_MINIMAX_RANK", "TF_MINIMAX_WORLD",
        "TF_NEMOTRON_RANK", "TF_NEMOTRON_WORLD",
    }) |name| {
        for ([_][]const u8{ "", "0", "1", "2", "invalid" }) |value| {
            try env.put(name, value);
            try std.testing.expect(bridge.distributed(1, 0, &env));
            try std.testing.expect(env.swapRemove(name));
        }
    }
    try std.testing.expect(!bridge.distributed(1, 0, &env));
}

test "bridge resolves executable files from nonempty PATH entries without evaluating commands" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "python3", .data = "", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(io, .{ .sub_path = "not-executable", .data = "" });
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const found = (try bridge.resolvePython(a, io, null, root)).?;
    defer a.free(found);
    const expected = try std.fs.path.join(a, &.{ root, "python3" });
    defer a.free(expected);
    try std.testing.expectEqualStrings(expected, found);
    try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.resolvePython(a, io, "python3 -c evil", root));
    try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.resolvePython(a, io, "not-executable", root));
    try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.resolvePython(a, io, null, ":"));
    const explicit = (try bridge.resolvePython(a, io, expected, null)).?;
    defer a.free(explicit);
    try std.testing.expectEqualStrings(expected, explicit);
}

test "bridge resolves a regular script inside its root and refuses escaped symlinks or directories" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "repo/tools/hf_fallback");
    const root = try tmp.dir.realPathFileAlloc(io, "repo", a);
    defer a.free(root);
    try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.scriptInRoot(a, io, root));
    try tmp.dir.writeFile(io, .{ .sub_path = "repo/tools/hf_fallback/server.py", .data = "pass" });
    const script = (try bridge.resolveScript(a, io, root, "missing-root")).?;
    defer a.free(script);
    const expected_suffix = try std.fs.path.join(a, &.{ "tools", "hf_fallback", "server.py" });
    defer a.free(expected_suffix);
    try std.testing.expect(std.mem.endsWith(u8, script, expected_suffix));
    try tmp.dir.deleteFile(io, "repo/tools/hf_fallback/server.py");
    try tmp.dir.createDir(io, "repo/tools/hf_fallback/server.py", .default_dir);
    try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.scriptInRoot(a, io, root));
    try tmp.dir.deleteDir(io, "repo/tools/hf_fallback/server.py");
    if (@import("builtin").os.tag != .windows) {
        try tmp.dir.writeFile(io, .{ .sub_path = "outside.py", .data = "pass" });
        try tmp.dir.symLink(io, "../../../outside.py", "repo/tools/hf_fallback/server.py", .{});
        try std.testing.expectEqual(@as(?[:0]u8, null), try bridge.scriptInRoot(a, io, root));
    }
}
