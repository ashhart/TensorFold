//! End-to-end, preservation, atomicity, and symlink-escape tests for `tensorfold setup`.
const std = @import("std");
const builtin = @import("builtin");
const sa = @import("setup_agents.zig");
const sio = @import("setup_agents_io.zig");

const RunResult = struct {
    code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: RunResult, a: std.mem.Allocator) void {
        a.free(self.stdout);
        a.free(self.stderr);
    }
};

fn invoke(io: std.Io, home: ?[]const u8, api_key: ?[]const u8, args: []const []const u8) !RunResult {
    const a = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    errdefer err.deinit();
    const code = try sa.runWithHooks(args, home, api_key, .{}, io, a, &out.writer, &err.writer);
    return .{ .code = code, .stdout = try out.toOwnedSlice(), .stderr = try err.toOwnedSlice() };
}

fn readFile(io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1 << 20));
}

fn expectNoTempFiles(io: std.Io, dir_path: []const u8) !void {
    var d = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, entry.name, ".tensorfold.") == null);
    }
}

test "setup --list reports all five top coding agents in text and JSON" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const txt = try invoke(io, null, null, &.{"--list"});
    defer txt.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), txt.code);
    for ([_][]const u8{ "claude-code", "codex", "cursor", "opencode", "continue", "aider", "cline" }) |name| {
        try std.testing.expect(std.mem.indexOf(u8, txt.stdout, name) != null);
    }

    const js = try invoke(io, null, null, &.{ "--list", "--json" });
    defer js.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), js.code);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, js.stdout, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 7), parsed.value.object.get("agents").?.array.items.len);
}

test "claude-code apply preserves user settings and MCP servers, checks, and uninstalls cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const claude_dir = try std.fs.path.join(a, &.{ home, ".claude" });
    defer a.free(claude_dir);
    try std.Io.Dir.cwd().createDirPath(io, claude_dir);
    const settings_path = try std.fs.path.join(a, &.{ claude_dir, "settings.json" });
    defer a.free(settings_path);
    const claude_json = try std.fs.path.join(a, &.{ home, ".claude.json" });
    defer a.free(claude_json);

    const orig_settings = "{\"theme\":\"dark\",\"env\":{\"CUSTOM_FLAG\":\"keep\",\"ANTHROPIC_API_KEY\":\"user-key\"}}\n";
    const orig_claude = "{\"hasCompletedOnboarding\":true,\"mcpServers\":{\"other\":{\"command\":\"other-bin\",\"args\":[]}}}\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = settings_path, .data = orig_settings });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = claude_json, .data = orig_claude });

    const pre = try invoke(io, home, null, &.{ "claude-code", "--check" });
    defer pre.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), pre.code);

    const dry = try invoke(io, home, null, &.{ "claude-code", "--dry-run", "--url", "http://127.0.0.1:9000/", "--model", "qwen3-coder" });
    defer dry.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry.code);
    const after_dry = try readFile(io, settings_path);
    defer a.free(after_dry);
    try std.testing.expectEqualStrings(orig_settings, after_dry);

    const applied = try invoke(io, home, null, &.{ "claude-code", "--apply", "--url", "http://127.0.0.1:9000/", "--model", "qwen3-coder" });
    defer applied.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), applied.code);
    try std.testing.expect(std.mem.indexOf(u8, applied.stdout, "Next step: run `claude`") != null);
    try expectNoTempFiles(io, claude_dir);
    try expectNoTempFiles(io, home);

    const s_bytes = try readFile(io, settings_path);
    defer a.free(s_bytes);
    var s_json = try std.json.parseFromSlice(std.json.Value, a, s_bytes, .{});
    defer s_json.deinit();
    try std.testing.expectEqualStrings("dark", s_json.value.object.get("theme").?.string);
    const env_obj = s_json.value.object.get("env").?.object;
    try std.testing.expectEqualStrings("keep", env_obj.get("CUSTOM_FLAG").?.string);
    try std.testing.expectEqualStrings("user-key", env_obj.get("ANTHROPIC_API_KEY").?.string);
    try std.testing.expectEqualStrings("http://127.0.0.1:9000", env_obj.get("ANTHROPIC_BASE_URL").?.string);

    const c_bytes = try readFile(io, claude_json);
    defer a.free(c_bytes);
    var c_json = try std.json.parseFromSlice(std.json.Value, a, c_bytes, .{});
    defer c_json.deinit();
    try std.testing.expect(c_json.value.object.get("hasCompletedOnboarding").?.bool);
    const servers = c_json.value.object.get("mcpServers").?.object;
    try std.testing.expect(servers.get("other") != null);
    try std.testing.expectEqualStrings("tensorfold", servers.get("tensorfold").?.object.get("command").?.string);

    const ok_chk = try invoke(io, home, null, &.{ "claude-code", "--check" });
    defer ok_chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ok_chk.code);
    try std.testing.expect(std.mem.indexOf(u8, ok_chk.stdout, "Next step: run `claude`") != null);

    const bad_chk = try invoke(io, home, null, &.{ "claude-code", "--check", "--url", "http://127.0.0.1:8080" });
    defer bad_chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), bad_chk.code);

    const uninst = try invoke(io, home, null, &.{ "claude-code", "--uninstall" });
    defer uninst.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), uninst.code);
    const s_after = try readFile(io, settings_path);
    defer a.free(s_after);
    var s_after_json = try std.json.parseFromSlice(std.json.Value, a, s_after, .{});
    defer s_after_json.deinit();
    try std.testing.expectEqualStrings("dark", s_after_json.value.object.get("theme").?.string);
    try std.testing.expectEqualStrings("user-key", s_after_json.value.object.get("env").?.object.get("ANTHROPIC_API_KEY").?.string);
    try std.testing.expect(s_after_json.value.object.get("env").?.object.get("ANTHROPIC_BASE_URL") == null);

    const c_after = try readFile(io, claude_json);
    defer a.free(c_after);
    var c_after_json = try std.json.parseFromSlice(std.json.Value, a, c_after, .{});
    defer c_after_json.deinit();
    try std.testing.expect(c_after_json.value.object.get("mcpServers").?.object.get("other") != null);
    try std.testing.expect(c_after_json.value.object.get("mcpServers").?.object.get("tensorfold") == null);

    const post = try invoke(io, home, null, &.{ "claude-code", "--check" });
    defer post.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), post.code);
}

test "codex apply preserves user TOML keys and sections, is idempotent, checks, and uninstalls" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const codex_dir = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(codex_dir);
    try std.Io.Dir.cwd().createDirPath(io, codex_dir);
    const cfg_path = try std.fs.path.join(a, &.{ codex_dir, "config.toml" });
    defer a.free(cfg_path);

    const orig =
        \\# User comment stays intact
        \\approval_policy = "on-request"
        \\
        \\[model_providers.custom]
        \\name = "Custom"
        \\base_url = "https://example.invalid/v1"
        \\
        \\[mcp_servers.github]
        \\command = "gh-mcp"
        \\args = []
        \\
        \\[profiles.fast]
        \\model = "fast-local"
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg_path, .data = orig });

    const r1 = try invoke(io, home, null, &.{ "codex", "--apply", "--url", "http://127.0.0.1:8080", "--model", "qwen3-coder" });
    defer r1.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), r1.code);
    try std.testing.expect(std.mem.indexOf(u8, r1.stdout, "Next step: run `codex`") != null);
    try expectNoTempFiles(io, codex_dir);

    const first_bytes = try readFile(io, cfg_path);
    defer a.free(first_bytes);
    for ([_][]const u8{
        "# User comment stays intact",
        "approval_policy = \"on-request\"",
        "[model_providers.custom]",
        "[mcp_servers.github]",
        "[profiles.fast]",
        "model = \"fast-local\"",
        "model = \"qwen3-coder\"",
        "model_provider = \"tensorfold\"",
        "[model_providers.tensorfold]",
        "wire_api = \"responses\"",
        "[mcp_servers.tensorfold]",
        "command = \"tensorfold\"",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, first_bytes, needle) != null);
    }

    const r2 = try invoke(io, home, null, &.{ "codex", "--apply", "--url", "http://127.0.0.1:8080", "--model", "qwen3-coder" });
    defer r2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), r2.code);
    const second_bytes = try readFile(io, cfg_path);
    defer a.free(second_bytes);
    try std.testing.expectEqualStrings(first_bytes, second_bytes);

    const chk_ok = try invoke(io, home, null, &.{ "codex", "--check", "--model", "qwen3-coder" });
    defer chk_ok.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), chk_ok.code);
    const chk_bad = try invoke(io, home, null, &.{ "codex", "--check", "--model", "other-model" });
    defer chk_bad.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), chk_bad.code);

    const un = try invoke(io, home, null, &.{ "codex", "--uninstall" });
    defer un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), un.code);
    const un_bytes = try readFile(io, cfg_path);
    defer a.free(un_bytes);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "approval_policy = \"on-request\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "[model_providers.custom]") != null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "[mcp_servers.github]") != null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "[profiles.fast]") != null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "[model_providers.tensorfold]") == null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "[mcp_servers.tensorfold]") == null);
    try std.testing.expect(std.mem.indexOf(u8, un_bytes, "model_provider = \"tensorfold\"") == null);
}

test "cursor, opencode, and continue apply preserve existing entries, support --no-mcp, and uninstall" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const cur_dir = try std.fs.path.join(a, &.{ home, ".cursor" });
    defer a.free(cur_dir);
    try std.Io.Dir.cwd().createDirPath(io, cur_dir);
    const cur_path = try std.fs.path.join(a, &.{ cur_dir, "mcp.json" });
    defer a.free(cur_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cur_path, .data = "{\"mcpServers\":{\"keep\":{\"command\":\"k\",\"args\":[]}}}\n" });

    const cur_res = try invoke(io, home, null, &.{ "cursor", "--apply", "--url", "http://127.0.0.1:8080", "--model", "local" });
    defer cur_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_res.code);
    try std.testing.expect(std.mem.indexOf(u8, cur_res.stdout, "Override OpenAI Base URL") != null);
    const cur_chk = try invoke(io, home, null, &.{ "cursor", "--check" });
    defer cur_chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_chk.code);
    const cur_un = try invoke(io, home, null, &.{ "cursor", "--uninstall" });
    defer cur_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_un.code);
    const cur_bytes = try readFile(io, cur_path);
    defer a.free(cur_bytes);
    try std.testing.expect(std.mem.indexOf(u8, cur_bytes, "\"keep\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cur_bytes, "\"tensorfold\"") == null);

    const oc_dir = try std.fs.path.join(a, &.{ home, ".config", "opencode" });
    defer a.free(oc_dir);
    try std.Io.Dir.cwd().createDirPath(io, oc_dir);
    const oc_path = try std.fs.path.join(a, &.{ oc_dir, "opencode.json" });
    defer a.free(oc_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = oc_path, .data = "{\"theme\":\"solarized\",\"provider\":{\"other\":{\"npm\":\"x\"}}}\n" });

    const oc_apply = try invoke(io, home, null, &.{ "opencode", "--apply", "--no-mcp", "--model", "qwen3" });
    defer oc_apply.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_apply.code);
    const oc_chk = try invoke(io, home, null, &.{ "opencode", "--check", "--no-mcp", "--model", "qwen3" });
    defer oc_chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_chk.code);
    const oc_bytes = try readFile(io, oc_path);
    defer a.free(oc_bytes);
    var oc_parsed = try std.json.parseFromSlice(std.json.Value, a, oc_bytes, .{});
    defer oc_parsed.deinit();
    try std.testing.expectEqualStrings("solarized", oc_parsed.value.object.get("theme").?.string);
    try std.testing.expect(oc_parsed.value.object.get("provider").?.object.get("other") != null);
    try std.testing.expect(oc_parsed.value.object.get("mcp") == null);

    const ct_dir = try std.fs.path.join(a, &.{ home, ".continue" });
    defer a.free(ct_dir);
    try std.Io.Dir.cwd().createDirPath(io, ct_dir);
    const ct_path = try std.fs.path.join(a, &.{ ct_dir, "config.json" });
    defer a.free(ct_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ct_path, .data = "{\"models\":[{\"title\":\"KeepModel\",\"provider\":\"openai\"}]}\n" });

    const ct1 = try invoke(io, home, null, &.{ "continue", "--apply", "--model", "m1" });
    defer ct1.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct1.code);
    const ct2 = try invoke(io, home, null, &.{ "continue", "--apply", "--model", "m2" });
    defer ct2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct2.code);
    const ct_bytes = try readFile(io, ct_path);
    defer a.free(ct_bytes);
    var ct_parsed = try std.json.parseFromSlice(std.json.Value, a, ct_bytes, .{});
    defer ct_parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), ct_parsed.value.object.get("models").?.array.items.len);
    const ct_chk = try invoke(io, home, null, &.{ "continue", "--check", "--model", "m2" });
    defer ct_chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_chk.code);
    const ct_un = try invoke(io, home, null, &.{ "continue", "--uninstall" });
    defer ct_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_un.code);
    const ct_after = try readFile(io, ct_path);
    defer a.free(ct_after);
    var ct_after_parsed = try std.json.parseFromSlice(std.json.Value, a, ct_after, .{});
    defer ct_after_parsed.deinit();
    try std.testing.expectEqual(@as(usize, 1), ct_after_parsed.value.object.get("models").?.array.items.len);

    const ct_snip = try invoke(io, null, null, &.{ "continue", "--model", "demo" });
    defer ct_snip.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_snip.code);
    try std.testing.expect(std.mem.indexOf(u8, ct_snip.stdout, "\"title\": \"TensorFold\"") != null);
}

test "setup refuses path traversal, symlink escapes, malformed JSON, and conflicting flags" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);

    const home = try std.fs.path.join(a, &.{ base, "home" });
    defer a.free(home);
    const outside = try std.fs.path.join(a, &.{ base, "outside" });
    defer a.free(outside);
    try std.Io.Dir.cwd().createDirPath(io, home);
    try std.Io.Dir.cwd().createDirPath(io, outside);

    const trav = try invoke(io, home, null, &.{ "codex", "--apply", "--target", "../escape.toml" });
    defer trav.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), trav.code);
    try std.testing.expect(std.mem.indexOf(u8, trav.stderr, "path traversal") != null);

    const bad_json_path = try std.fs.path.join(a, &.{ home, "broken.json" });
    defer a.free(bad_json_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = bad_json_path, .data = "{not valid json" });
    const bad_json = try invoke(io, home, null, &.{ "opencode", "--apply", "--target", bad_json_path });
    defer bad_json.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), bad_json.code);
    const intact = try readFile(io, bad_json_path);
    defer a.free(intact);
    try std.testing.expectEqualStrings("{not valid json", intact);

    const aider_apply = try invoke(io, home, null, &.{ "aider", "--apply" });
    defer aider_apply.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), aider_apply.code);
    try std.testing.expect(sa.parseArgs(&.{ "codex", "--apply", "--check" }) == null);
    try std.testing.expect(sa.parseArgs(&.{ "codex", "--apply", "--uninstall" }) == null);
    try std.testing.expect(sa.parseArgs(&.{ "codex", "--check", "--dry-run" }) == null);

    const victim = try std.fs.path.join(a, &.{ outside, "victim.toml" });
    defer a.free(victim);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = victim, .data = "sentinel = true\n" });

    const leaf_link = try std.fs.path.join(a, &.{ home, "linked.toml" });
    defer a.free(leaf_link);
    std.Io.Dir.cwd().symLink(io, victim, leaf_link, .{}) catch |e| {
        if (builtin.os.tag == .windows and (e == error.AccessDenied or e == error.PermissionDenied)) return error.SkipZigTest;
        return e;
    };
    const leaf_res = try invoke(io, home, null, &.{ "codex", "--apply", "--target", leaf_link });
    defer leaf_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), leaf_res.code);
    const victim_after = try readFile(io, victim);
    defer a.free(victim_after);
    try std.testing.expectEqualStrings("sentinel = true\n", victim_after);

    const dir_link = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(dir_link);
    try std.Io.Dir.cwd().symLink(io, outside, dir_link, .{ .is_directory = true });
    const dir_res = try invoke(io, home, null, &.{ "codex", "--apply" });
    defer dir_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), dir_res.code);
    const escaped_cfg = try std.fs.path.join(a, &.{ outside, "config.toml" });
    defer a.free(escaped_cfg);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, escaped_cfg, .{}));
}

test "mandatory state-parent sync refuses search-only containing parent while preserving higher traversal fallback" {
    if (comptime builtin.os.tag == .windows) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);

    // 1. Direct guard: openNoFollowStep never skips mandatory sync when cur_can_sync is false (O_PATH fd).
    try tmp.dir.createDirPath(io, "P/S");
    const p_opath = try tmp.dir.openDir(io, "P", .{ .iterate = false });
    defer p_opath.close(io);
    try std.testing.expectError(
        error.SyncFailed,
        sio.openNoFollowStep(io, p_opath, false, "S", false, true, true, true, .{}),
    );

    // 2. End-to-end: search-only parent P (EACCES on iterate) blocks apply before replacing S/config.toml.
    const cfg_p = try std.fs.path.join(a, &.{ base, "P", "S", "config.toml" });
    defer a.free(cfg_p);
    const sidecar_p = try std.fs.path.join(a, &.{ base, "P", "S", ".tensorfold-setup-state.json" });
    defer a.free(sidecar_p);
    const orig = "model = \"keep-orig\"\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "P/S/config.toml", .data = orig });

    const DenyIterOnP = struct {
        fn openDir(io_v: std.Io, dir: std.Io.Dir, sub: []const u8, opts: std.Io.Dir.OpenOptions) anyerror!std.Io.Dir {
            if (std.mem.eql(u8, sub, "P") and opts.iterate) return error.AccessDenied;
            return dir.openDir(io_v, sub, opts);
        }
    };
    var out1: std.Io.Writer.Allocating = .init(a);
    defer out1.deinit();
    var err1: std.Io.Writer.Allocating = .init(a);
    defer err1.deinit();
    const rc1 = try sa.runWithHooks(
        &.{ "codex", "--apply", "--target", cfg_p },
        null,
        null,
        .{ .open_dir = DenyIterOnP.openDir },
        io,
        a,
        &out1.writer,
        &err1.writer,
    );
    try std.testing.expectEqual(@as(u8, 2), rc1);
    const intact = try std.Io.Dir.cwd().readFileAlloc(io, cfg_p, a, .limited(1 << 20));
    defer a.free(intact);
    try std.testing.expectEqualStrings(orig, intact);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, sidecar_p, .{}));

    // 3. End-to-end: search-only higher ancestor G above readable P/S still succeeds via traversal fallback.
    try tmp.dir.createDirPath(io, "G/P2/S2");
    const cfg_g = try std.fs.path.join(a, &.{ base, "G", "P2", "S2", "config.toml" });
    defer a.free(cfg_g);
    try tmp.dir.writeFile(io, .{ .sub_path = "G/P2/S2/config.toml", .data = orig });

    const DenyIterOnG = struct {
        var syncs: usize = 0;
        fn openDir(io_v: std.Io, dir: std.Io.Dir, sub: []const u8, opts: std.Io.Dir.OpenOptions) anyerror!std.Io.Dir {
            if (std.mem.eql(u8, sub, "G") and opts.iterate) return error.AccessDenied;
            return dir.openDir(io_v, sub, opts);
        }
        fn syncDir(dir: std.Io.Dir) anyerror!void {
            syncs += 1;
            try sio.defaultSyncDir(dir);
        }
    };
    DenyIterOnG.syncs = 0;
    var out2: std.Io.Writer.Allocating = .init(a);
    defer out2.deinit();
    var err2: std.Io.Writer.Allocating = .init(a);
    defer err2.deinit();
    const rc2 = try sa.runWithHooks(
        &.{ "codex", "--apply", "--target", cfg_g },
        null,
        null,
        .{ .open_dir = DenyIterOnG.openDir, .sync_dir = DenyIterOnG.syncDir },
        io,
        a,
        &out2.writer,
        &err2.writer,
    );
    try std.testing.expectEqual(@as(u8, 0), rc2);
    try std.testing.expectEqual(@as(usize, 3), DenyIterOnG.syncs);
}
