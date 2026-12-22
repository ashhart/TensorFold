//! Hardening tests for TOML parsing, ownership, sync durability, permissions, symlinks, and credentials.
const std = @import("std");
const builtin = @import("builtin");
const sa = @import("setup_agents.zig");
const sio = @import("setup_agents_io.zig");
const toml = @import("setup_agents_toml.zig");

const RunResult = struct {
    code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: RunResult, a: std.mem.Allocator) void {
        a.free(self.stdout);
        a.free(self.stderr);
    }
};

fn invoke(io: std.Io, home: ?[]const u8, api_key: ?[]const u8, hooks: sa.Hooks, args: []const []const u8) !RunResult {
    const a = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    errdefer err.deinit();
    const code = try sa.runWithHooks(args, home, api_key, hooks, io, a, &out.writer, &err.writer);
    return .{ .code = code, .stdout = try out.toOwnedSlice(), .stderr = try err.toOwnedSlice() };
}

fn readFile(io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1 << 20));
}

fn failingFileSync(_: std.Io, _: std.Io.File) anyerror!void {
    return error.InputOutput;
}

fn failingDirSync(_: std.Io.Dir) anyerror!void {
    return error.SyncFailed;
}

test "setup TOML parser handles quoted tables, multiline strings, inline comments, and rejects malformed TOML" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const codex_dir = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(codex_dir);
    try std.Io.Dir.cwd().createDirPath(io, codex_dir);
    const cfg = try std.fs.path.join(a, &.{ codex_dir, "config.toml" });
    defer a.free(cfg);

    const bad = "[model_providers.tensorfold\nbase_url = \"unclosed";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg, .data = bad });
    const bad_res = try invoke(io, home, null, .{}, &.{ "codex", "--apply" });
    defer bad_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), bad_res.code);
    try std.testing.expect(std.mem.indexOf(u8, bad_res.stderr, "malformed TOML") != null);
    const bad_intact = try readFile(io, cfg);
    defer a.free(bad_intact);
    try std.testing.expectEqualStrings(bad, bad_intact);

    const colliding = "model_providers.tensorfold.base_url = \"http://127.0.0.1:9999/v1\"\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg, .data = colliding });
    const col_res = try invoke(io, home, null, .{}, &.{ "codex", "--apply" });
    defer col_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), col_res.code);
    try std.testing.expect(std.mem.indexOf(u8, col_res.stderr, "unsupported") != null);

    const rich =
        \\note = """
        \\model = "fake-inside-multiline"
        \\[model_providers.tensorfold]
        \\"""
        \\tags = [
        \\  "alpha", # array inline comment
        \\  "beta",
        \\]
        \\
        \\[model_providers."tensorfold"]
        \\# keep my custom provider comment
        \\http_headers = { "X-Custom" = "1" }
        \\base_url = "http://127.0.0.1:7777/v1" # keep inline
        \\
        \\['mcp_servers'.'tensorfold']
        \\# keep my MCP comment
        \\tool_timeout_sec = 999
        \\
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg, .data = rich });
    const ok_res = try invoke(io, home, null, .{}, &.{ "codex", "--apply", "--url", "http://127.0.0.1:8080", "--model", "qwen3" });
    defer ok_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ok_res.code);

    const updated = try readFile(io, cfg);
    defer a.free(updated);
    var parse_arena = std.heap.ArenaAllocator.init(a);
    defer parse_arena.deinit();
    const parsed_doc = try toml.parseDocument(parse_arena.allocator(), updated);
    try std.testing.expectEqual(@as(usize, 2), parsed_doc.tables.len);
    try std.testing.expect(std.mem.indexOf(u8, updated, "model = \"fake-inside-multiline\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, updated, "# keep my custom provider comment") != null);
    try std.testing.expect(std.mem.indexOf(u8, updated, "http_headers = { \"X-Custom\" = \"1\" }") != null);
    try std.testing.expect(std.mem.indexOf(u8, updated, "# keep inline") != null);
    try std.testing.expect(std.mem.indexOf(u8, updated, "tool_timeout_sec = 999") != null);

    const chk = try invoke(io, home, null, .{}, &.{ "codex", "--check", "--url", "http://127.0.0.1:8080", "--model", "qwen3" });
    defer chk.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), chk.code);
}

test "setup ownership tracking prevents unowned uninstall and preserves custom fields across apply and uninstall" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const claude_dir = try std.fs.path.join(a, &.{ home, ".claude" });
    defer a.free(claude_dir);
    try std.Io.Dir.cwd().createDirPath(io, claude_dir);
    const s_path = try std.fs.path.join(a, &.{ claude_dir, "settings.json" });
    defer a.free(s_path);
    const corp = "{\"env\":{\"ANTHROPIC_BASE_URL\":\"https://corp.invalid\",\"ANTHROPIC_MODEL\":\"corp-sonnet\",\"ANTHROPIC_API_KEY\":\"corp-secret\"}}\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = s_path, .data = corp });

    const pre_un = try invoke(io, home, null, .{}, &.{ "claude-code", "--uninstall" });
    defer pre_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), pre_un.code);
    const after_pre_un = try readFile(io, s_path);
    defer a.free(after_pre_un);
    try std.testing.expectEqualStrings(corp, after_pre_un);

    const ap = try invoke(io, home, null, .{}, &.{ "claude-code", "--apply", "--url", "http://127.0.0.1:8080", "--model", "local-qwen" });
    defer ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ap.code);
    const un = try invoke(io, home, null, .{}, &.{ "claude-code", "--uninstall" });
    defer un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), un.code);
    const restored = try readFile(io, s_path);
    defer a.free(restored);
    var rj = try std.json.parseFromSlice(std.json.Value, a, restored, .{});
    defer rj.deinit();
    const env = rj.value.object.get("env").?.object;
    try std.testing.expectEqualStrings("https://corp.invalid", env.get("ANTHROPIC_BASE_URL").?.string);
    try std.testing.expectEqualStrings("corp-sonnet", env.get("ANTHROPIC_MODEL").?.string);
    try std.testing.expectEqualStrings("corp-secret", env.get("ANTHROPIC_API_KEY").?.string);

    const oc_dir = try std.fs.path.join(a, &.{ home, ".config", "opencode" });
    defer a.free(oc_dir);
    try std.Io.Dir.cwd().createDirPath(io, oc_dir);
    const oc_path = try std.fs.path.join(a, &.{ oc_dir, "opencode.json" });
    defer a.free(oc_path);
    const custom_oc = "{\"provider\":{\"tensorfold\":{\"npm\":\"@ai-sdk/openai-compatible\",\"headers\":{\"X-Team\":\"1\"},\"options\":{\"baseURL\":\"http://127.0.0.1:7000/v1\",\"timeout\":9000},\"models\":{\"keep-model\":{\"name\":\"keep-model\"}}}}}\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = oc_path, .data = custom_oc });

    const oc_un0 = try invoke(io, home, null, .{}, &.{ "opencode", "--uninstall" });
    defer oc_un0.deinit(a);
    const oc_after0 = try readFile(io, oc_path);
    defer a.free(oc_after0);
    try std.testing.expectEqualStrings(custom_oc, oc_after0);

    const oc_ap = try invoke(io, home, null, .{}, &.{ "opencode", "--apply", "--url", "http://127.0.0.1:8080", "--model", "tf-new" });
    defer oc_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_ap.code);
    const oc_mid = try readFile(io, oc_path);
    defer a.free(oc_mid);
    var mid_j = try std.json.parseFromSlice(std.json.Value, a, oc_mid, .{});
    defer mid_j.deinit();
    const tf = mid_j.value.object.get("provider").?.object.get("tensorfold").?.object;
    try std.testing.expectEqualStrings("1", tf.get("headers").?.object.get("X-Team").?.string);
    try std.testing.expectEqual(@as(i64, 9000), tf.get("options").?.object.get("timeout").?.integer);
    try std.testing.expect(tf.get("models").?.object.get("keep-model") != null);
    try std.testing.expect(tf.get("models").?.object.get("tf-new") != null);

    const oc_un1 = try invoke(io, home, null, .{}, &.{ "opencode", "--uninstall" });
    defer oc_un1.deinit(a);
    const oc_fin = try readFile(io, oc_path);
    defer a.free(oc_fin);
    var fin_j = try std.json.parseFromSlice(std.json.Value, a, oc_fin, .{});
    defer fin_j.deinit();
    const tf_fin = fin_j.value.object.get("provider").?.object.get("tensorfold").?.object;
    try std.testing.expectEqualStrings("http://127.0.0.1:7000/v1", tf_fin.get("options").?.object.get("baseURL").?.string);
    try std.testing.expect(tf_fin.get("models").?.object.get("keep-model") != null);
    try std.testing.expect(tf_fin.get("models").?.object.get("tf-new") == null);
}

test "setup propagates sync failures without clobbering config and preserves 0600 permissions" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const codex_dir = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(codex_dir);
    try std.Io.Dir.cwd().createDirPath(io, codex_dir);
    const cfg = try std.fs.path.join(a, &.{ codex_dir, "config.toml" });
    defer a.free(cfg);
    const orig = "approval_policy = \"on-request\"\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cfg, .data = orig });

    const fail_sync = try invoke(io, home, null, .{ .sync_file = failingFileSync }, &.{ "codex", "--apply" });
    defer fail_sync.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), fail_sync.code);
    try std.testing.expect(std.mem.indexOf(u8, fail_sync.stderr, "failed to sync") != null);
    const intact = try readFile(io, cfg);
    defer a.free(intact);
    try std.testing.expectEqualStrings(orig, intact);

    var d = try std.Io.Dir.cwd().openDir(io, codex_dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |ent| try std.testing.expect(std.mem.indexOf(u8, ent.name, ".tensorfold.") == null);

    const fail_dir = try invoke(io, home, null, .{ .sync_dir = failingDirSync }, &.{ "codex", "--apply" });
    defer fail_dir.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), fail_dir.code);

    if (comptime builtin.os.tag != .windows) {
        const f = try std.Io.Dir.cwd().openFile(io, cfg, .{});
        try f.setPermissions(io, .fromMode(0o600));
        f.close(io);

        const ok_rep = try invoke(io, home, null, .{}, &.{ "codex", "--apply", "--model", "qwen3" });
        defer ok_rep.deinit(a);
        try std.testing.expectEqual(@as(u8, 0), ok_rep.code);
        const st_existing = try std.Io.Dir.cwd().statFile(io, cfg, .{});
        try std.testing.expectEqual(@as(std.posix.mode_t, 0o600), st_existing.permissions.toMode() & 0o777);

        const new_res = try invoke(io, home, null, .{}, &.{ "opencode", "--apply", "--model", "qwen3" });
        defer new_res.deinit(a);
        try std.testing.expectEqual(@as(u8, 0), new_res.code);
        const oc_path = try std.fs.path.join(a, &.{ home, ".config", "opencode", "opencode.json" });
        defer a.free(oc_path);
        const st_new = try std.Io.Dir.cwd().statFile(io, oc_path, .{});
        try std.testing.expectEqual(@as(std.posix.mode_t, 0o600), st_new.permissions.toMode() & 0o777);
    }
}

test "setup refuses deep ancestor symlink outside home on custom absolute target" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", a);
    const home = try std.fs.path.join(a, &.{ base, "home" });
    const outside = try std.fs.path.join(a, &.{ base, "outside" });
    const nested = try std.fs.path.join(a, &.{ outside, "nested" });
    try std.Io.Dir.cwd().createDirPath(io, home);
    try std.Io.Dir.cwd().createDirPath(io, nested);

    const anc_link = try std.fs.path.join(a, &.{ base, "anc_link" });
    std.Io.Dir.cwd().symLink(io, outside, anc_link, .{ .is_directory = true }) catch |e| {
        if (builtin.os.tag == .windows and (e == error.AccessDenied or e == error.PermissionDenied)) return error.SkipZigTest;
        return e;
    };
    const deep_target = try std.fs.path.join(a, &.{ anc_link, "nested", "sub", "config.toml" });
    const res = try invoke(io, home, null, .{}, &.{ "codex", "--apply", "--target", deep_target });
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u8, 2), res.code);
    try std.testing.expect(std.mem.indexOf(u8, res.stderr, "symlink") != null);
    const escaped = try std.fs.path.join(a, &.{ nested, "sub", "config.toml" });
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, escaped, .{}));
}

test "setup honors --no-mcp across cursor apply, check, uninstall, and all agent uninstall paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", aa);
    const cur_nomcp = try invoke(io, home, null, .{}, &.{ "cursor", "--apply", "--no-mcp" });
    defer cur_nomcp.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_nomcp.code);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, try std.fs.path.join(aa, &.{ home, ".cursor", "mcp.json" }), .{}));
    const cur_chk_nomcp = try invoke(io, home, null, .{}, &.{ "cursor", "--check", "--no-mcp" });
    defer cur_chk_nomcp.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), cur_chk_nomcp.code);
    const cur_full = try invoke(io, home, null, .{}, &.{ "cursor", "--apply" });
    defer cur_full.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_full.code);
    const cur_un_nomcp = try invoke(io, home, null, .{}, &.{ "cursor", "--uninstall", "--no-mcp" });
    defer cur_un_nomcp.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_un_nomcp.code);
    const cur_still = try invoke(io, home, null, .{}, &.{ "cursor", "--check" });
    defer cur_still.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_still.code);
    const cl_ap = try invoke(io, home, "dev-secret", .{}, &.{ "claude-code", "--apply" });
    defer cl_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cl_ap.code);
    const cl_un = try invoke(io, home, "dev-secret", .{}, &.{ "claude-code", "--uninstall", "--no-mcp" });
    defer cl_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cl_un.code);
    const cl_json = try readFile(io, try std.fs.path.join(aa, &.{ home, ".claude.json" }));
    defer a.free(cl_json);
    try std.testing.expect(std.mem.indexOf(u8, cl_json, "\"tensorfold\"") != null);
    const cx_ap = try invoke(io, home, null, .{}, &.{ "codex", "--apply", "--model", "qwen3" });
    defer cx_ap.deinit(a);
    const cx_un = try invoke(io, home, null, .{}, &.{ "codex", "--uninstall", "--no-mcp" });
    defer cx_un.deinit(a);
    const cx_bytes = try readFile(io, try std.fs.path.join(aa, &.{ home, ".codex", "config.toml" }));
    defer a.free(cx_bytes);
    try std.testing.expect(std.mem.indexOf(u8, cx_bytes, "[mcp_servers.tensorfold]") != null);
    try std.testing.expect(std.mem.indexOf(u8, cx_bytes, "[model_providers.tensorfold]") == null);
    const oc_ap = try invoke(io, home, null, .{}, &.{ "opencode", "--apply", "--model", "qwen3" });
    defer oc_ap.deinit(a);
    const oc_un = try invoke(io, home, null, .{}, &.{ "opencode", "--uninstall", "--no-mcp" });
    defer oc_un.deinit(a);
    const oc_bytes = try readFile(io, try std.fs.path.join(aa, &.{ home, ".config", "opencode", "opencode.json" }));
    defer a.free(oc_bytes);
    var oc_j = try std.json.parseFromSlice(std.json.Value, a, oc_bytes, .{});
    defer oc_j.deinit();
    try std.testing.expect(oc_j.value.object.get("provider").?.object.get("tensorfold") == null);
    try std.testing.expect(oc_j.value.object.get("mcp").?.object.get("tensorfold") != null);
}

test "setup --check rejects unusable wiring and Claude honors persistent-server API key contract" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    const oc_dir = try std.fs.path.join(a, &.{ home, ".config", "opencode" });
    defer a.free(oc_dir);
    try std.Io.Dir.cwd().createDirPath(io, oc_dir);
    const oc_path = try std.fs.path.join(a, &.{ oc_dir, "opencode.json" });
    defer a.free(oc_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = oc_path, .data = "{\"provider\":{\"tensorfold\":{\"npm\":\"@ai-sdk/openai-compatible\",\"options\":{\"baseURL\":\"http://127.0.0.1:8080/v1\"},\"models\":{\"m\":{\"name\":\"m\"}}}},\"mcp\":{\"tensorfold\":123}}\n" });
    const bad_oc = try invoke(io, home, null, .{}, &.{ "opencode", "--check" });
    defer bad_oc.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), bad_oc.code);
    const ct_dir = try std.fs.path.join(a, &.{ home, ".continue" });
    defer a.free(ct_dir);
    try std.Io.Dir.cwd().createDirPath(io, ct_dir);
    const ct_path = try std.fs.path.join(a, &.{ ct_dir, "config.json" });
    defer a.free(ct_path);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = ct_path, .data = "{\"models\":[{\"title\":\"TensorFold\",\"provider\":\"openai\",\"model\":\"m\",\"apiBase\":\"http://127.0.0.1:8080/v1\"}],\"experimental\":{\"modelContextProtocolServers\":[{\"name\":\"tensorfold\"}]}}\n" });
    const bad_ct = try invoke(io, home, null, .{}, &.{ "continue", "--check" });
    defer bad_ct.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), bad_ct.code);
    const cx_dir = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(cx_dir);
    try std.Io.Dir.cwd().createDirPath(io, cx_dir);
    const cx_path = try std.fs.path.join(a, &.{ cx_dir, "config.toml" });
    defer a.free(cx_path);
    const bad_cx_toml = "model_provider = \"tensorfold\"\n[model_providers.tensorfold]\nbase_url = \"http://127.0.0.1:8080/v1\"\nenv_key = \"TENSORFOLD_API_KEY\"\nwire_api = \"responses\"\n[mcp_servers.tensorfold]\ncommand = \"tensorfold\"\n";
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = cx_path, .data = bad_cx_toml });
    const bad_cx = try invoke(io, home, null, .{}, &.{ "codex", "--check" });
    defer bad_cx.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), bad_cx.code);

    const fresh_no_key = try invoke(io, home, null, .{}, &.{ "claude-code", "--apply" });
    defer fresh_no_key.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), fresh_no_key.code);
    try std.testing.expect(std.mem.indexOf(u8, fresh_no_key.stdout, "Action required:") != null);
    const settings_path = try std.fs.path.join(a, &.{ home, ".claude", "settings.json" });
    defer a.free(settings_path);
    const s_nokey = try readFile(io, settings_path);
    defer a.free(s_nokey);
    try std.testing.expect(std.mem.indexOf(u8, s_nokey, "\"local\"") == null);
    const chk_nokey = try invoke(io, home, null, .{}, &.{ "claude-code", "--check" });
    defer chk_nokey.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), chk_nokey.code);

    const dry_secret = try invoke(io, home, "  top-secret-key , second-key ", .{}, &.{ "claude-code", "--dry-run" });
    defer dry_secret.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry_secret.code);
    try std.testing.expect(std.mem.indexOf(u8, dry_secret.stdout, "top-secret-key") == null);
    try std.testing.expect(std.mem.indexOf(u8, dry_secret.stdout, "redacted") != null);

    const ap_key = try invoke(io, home, "  top-secret-key , second-key ", .{}, &.{ "claude-code", "--apply" });
    defer ap_key.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ap_key.code);
    try std.testing.expect(std.mem.indexOf(u8, ap_key.stdout, "top-secret-key") == null);
    try std.testing.expect(std.mem.indexOf(u8, ap_key.stdout, "Next step: run `claude`") != null);

    const s_with_key = try readFile(io, settings_path);
    defer a.free(s_with_key);
    var sk_json = try std.json.parseFromSlice(std.json.Value, a, s_with_key, .{});
    defer sk_json.deinit();
    try std.testing.expectEqualStrings("top-secret-key", sk_json.value.object.get("env").?.object.get("ANTHROPIC_API_KEY").?.string);

    const state_path = try std.fs.path.join(a, &.{ home, ".tensorfold", "setup-state.json" });
    defer a.free(state_path);
    const state_bytes = try readFile(io, state_path);
    defer a.free(state_bytes);
    try std.testing.expect(std.mem.indexOf(u8, state_bytes, "top-secret-key") == null);

    const chk_match = try invoke(io, home, "top-secret-key", .{}, &.{ "claude-code", "--check" });
    defer chk_match.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), chk_match.code);
    try std.testing.expect(std.mem.indexOf(u8, chk_match.stdout, "top-secret-key") == null);

    const chk_mismatch = try invoke(io, home, "different-key", .{}, &.{ "claude-code", "--check" });
    defer chk_mismatch.deinit(a);
    try std.testing.expectEqual(@as(u8, 1), chk_mismatch.code);
    try std.testing.expect(std.mem.indexOf(u8, chk_mismatch.stdout, "top-secret-key") == null);
    try std.testing.expect(std.mem.indexOf(u8, chk_mismatch.stdout, "different-key") == null);

    const un_key = try invoke(io, home, "top-secret-key", .{}, &.{ "claude-code", "--uninstall" });
    defer un_key.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), un_key.code);
    const s_after_un = try readFile(io, settings_path);
    defer a.free(s_after_un);
    var su_json = try std.json.parseFromSlice(std.json.Value, a, s_after_un, .{});
    defer su_json.deinit();
    try std.testing.expect(su_json.value.object.get("env").?.object.get("ANTHROPIC_API_KEY") == null);
}

test "ancestor directory creation syncs before state and config across same-location retries" {
    if (comptime builtin.os.tag == .windows) return;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    try tmp.dir.createDirPath(io, ".codex");
    const cx_path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    defer a.free(cx_path);
    const tf_dir = try std.fs.path.join(a, &.{ home, ".tensorfold" });
    defer a.free(tf_dir);
    const cx_dir = try std.fs.path.join(a, &.{ home, ".codex" });
    defer a.free(cx_dir);
    const orig_cx = "model = \"orig-keep\"\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = orig_cx });

    const Recorder = struct {
        var paths: [8][:0]u8 = undefined;
        var len: usize = 0;
        var fail_at: usize = 0;
        var alloc: std.mem.Allocator = undefined;
        var io_inst: std.Io = undefined;

        fn reset(al: std.mem.Allocator, io_val: std.Io, fail_call: usize) void {
            for (paths[0..len]) |item| alloc.free(item);
            len = 0;
            fail_at = fail_call;
            alloc = al;
            io_inst = io_val;
        }

        fn deinit() void {
            for (paths[0..len]) |item| alloc.free(item);
            len = 0;
        }

        fn hook(dir: std.Io.Dir) anyerror!void {
            const idx = len + 1;
            if (len < paths.len) {
                paths[len] = try dir.realPathFileAlloc(io_inst, ".", alloc);
                len += 1;
            }
            if (fail_at != 0 and idx == fail_at) return error.SyncFailed;
            try sio.defaultSyncDir(dir);
        }
    };
    Recorder.alloc = a;
    Recorder.io_inst = io;
    defer Recorder.deinit();
    // 1. Fail on home sync #1 after mkdir .tensorfold: config stays intact and empty .tensorfold is undone.
    Recorder.reset(a, io, 1);
    const fail_anc = try invoke(io, home, null, .{ .sync_dir = Recorder.hook }, &.{ "codex", "--apply", "--model", "tf-m" });
    defer fail_anc.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), fail_anc.code);
    try std.testing.expectEqual(@as(usize, 1), Recorder.len);
    try std.testing.expectEqualStrings(home, Recorder.paths[0]);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, tf_dir, .{}));
    const intact = try readFile(io, cx_path);
    defer a.free(intact);
    try std.testing.expectEqualStrings(orig_cx, intact);
    // 2. Retry on the EXACT SAME home: home MUST still be synced before .tensorfold and .codex.
    Recorder.reset(a, io, 0);
    const ok_retry = try invoke(io, home, null, .{ .sync_dir = Recorder.hook }, &.{ "codex", "--apply", "--model", "tf-m" });
    defer ok_retry.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ok_retry.code);
    try std.testing.expectEqual(@as(usize, 3), Recorder.len);
    try std.testing.expectEqualStrings(home, Recorder.paths[0]);
    try std.testing.expectEqualStrings(tf_dir, Recorder.paths[1]);
    try std.testing.expectEqualStrings(cx_dir, Recorder.paths[2]);
    // 3. Pre-existing empty .tensorfold (e.g. crash before cleanup) still syncs home before state.
    var tmp_pre = std.testing.tmpDir(.{});
    defer tmp_pre.cleanup();
    const h_pre = try tmp_pre.dir.realPathFileAlloc(io, ".", a);
    defer a.free(h_pre);
    try tmp_pre.dir.createDirPath(io, ".tensorfold");
    try tmp_pre.dir.createDirPath(io, ".codex");
    try tmp_pre.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = orig_cx });
    Recorder.reset(a, io, 0);
    const ok_pre = try invoke(io, h_pre, null, .{ .sync_dir = Recorder.hook }, &.{ "codex", "--apply", "--model", "tf-m" });
    defer ok_pre.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ok_pre.code);
    try std.testing.expectEqual(@as(usize, 3), Recorder.len);
    try std.testing.expectEqualStrings(h_pre, Recorder.paths[0]);
    // 4. Missing-HOME nested sidecar fails lvl1 sync, undoes lvl2, then same-target retry syncs lvl1.
    var tmp_sc = std.testing.tmpDir(.{});
    defer tmp_sc.cleanup();
    const base = try tmp_sc.dir.realPathFileAlloc(io, ".", a);
    defer a.free(base);
    const lvl1 = try std.fs.path.join(a, &.{ base, "lvl1" });
    defer a.free(lvl1);
    const lvl2 = try std.fs.path.join(a, &.{ base, "lvl1", "lvl2" });
    defer a.free(lvl2);
    const nested_cfg = try std.fs.path.join(a, &.{ lvl2, "config.toml" });
    defer a.free(nested_cfg);
    Recorder.reset(a, io, 2);
    const fail_sc = try invoke(io, null, null, .{ .sync_dir = Recorder.hook }, &.{ "codex", "--apply", "--target", nested_cfg });
    defer fail_sc.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), fail_sc.code);
    try std.testing.expectEqual(@as(usize, 2), Recorder.len);
    try std.testing.expectEqualStrings(base, Recorder.paths[0]);
    try std.testing.expectEqualStrings(lvl1, Recorder.paths[1]);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, lvl2, .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().statFile(io, nested_cfg, .{}));
    Recorder.reset(a, io, 0);
    const ok_sc = try invoke(io, null, null, .{ .sync_dir = Recorder.hook }, &.{ "codex", "--apply", "--target", nested_cfg });
    defer ok_sc.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ok_sc.code);
    try std.testing.expect(Recorder.len >= 3);
    try std.testing.expectEqualStrings(lvl1, Recorder.paths[0]);
    try std.testing.expectEqualStrings(lvl2, Recorder.paths[Recorder.len - 2]);
    try std.testing.expectEqualStrings(lvl2, Recorder.paths[Recorder.len - 1]);
}

test "setup classifies Unexpected open_dir on symlink as symlink refusal without masking regular dirs" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const base = try tmp.dir.realPathFileAlloc(io, ".", aa);
    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.createDirPath(io, "real_dir");
    const home = try std.fs.path.join(aa, &.{ base, "home" });
    const real_dir = try std.fs.path.join(aa, &.{ base, "real_dir" });
    const sym_dir = try std.fs.path.join(aa, &.{ base, "sym_dir" });
    std.Io.Dir.cwd().symLink(io, real_dir, sym_dir, .{ .is_directory = true }) catch |e| {
        if (builtin.os.tag == .windows and (e == error.AccessDenied or e == error.PermissionDenied)) return error.SkipZigTest;
        return e;
    };
    const InjectUnexpected = struct {
        fn openDir(io_v: std.Io, dir: std.Io.Dir, sub: []const u8, opts: std.Io.Dir.OpenOptions) anyerror!std.Io.Dir {
            if (std.mem.eql(u8, sub, "sym_dir") or std.mem.eql(u8, sub, "real_dir")) return error.Unexpected;
            return dir.openDir(io_v, sub, opts);
        }
    };
    const hooks: sa.Hooks = .{ .open_dir = InjectUnexpected.openDir };
    try std.testing.expectError(error.SymLinkLoop, sio.openNoFollowStep(io, tmp.dir, true, "sym_dir", false, false, false, false, hooks));
    try std.testing.expectError(error.Unexpected, sio.openNoFollowStep(io, tmp.dir, true, "real_dir", false, false, false, false, hooks));
    const sym_res = try invoke(io, home, null, hooks, &.{ "codex", "--apply", "--target", try std.fs.path.join(aa, &.{ sym_dir, "config.toml" }) });
    defer sym_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), sym_res.code);
    try std.testing.expect(std.mem.indexOf(u8, sym_res.stderr, "symlink") != null);
    const reg_res = try invoke(io, home, null, hooks, &.{ "codex", "--apply", "--target", try std.fs.path.join(aa, &.{ real_dir, "config.toml" }) });
    defer reg_res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), reg_res.code);
    try std.testing.expect(std.mem.indexOf(u8, reg_res.stderr, "Unexpected") != null);
    try std.testing.expect(std.mem.indexOf(u8, reg_res.stderr, "symlink") == null);
}

test "security: setup --apply tightens pre-existing 0644 Claude config to 0600 when embedding an API key" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    try tmp.dir.createDirPath(io, ".claude");
    const cfg = try std.fs.path.join(a, &.{ home, ".claude", "settings.json" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".claude/settings.json", .data = "{\"theme\":\"dark\"}\n" });
    const f = try std.Io.Dir.cwd().openFile(io, cfg, .{});
    try f.setPermissions(io, .fromMode(0o644));
    f.close(io);
    const res = try invoke(io, home, "tf-secret-perm-test", .{}, &.{ "claude-code", "--apply", "--no-mcp", "--model", "qwen3" });
    defer res.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u8, 0), res.code);
    const st = try std.Io.Dir.cwd().statFile(io, cfg, .{});
    try std.testing.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
}
