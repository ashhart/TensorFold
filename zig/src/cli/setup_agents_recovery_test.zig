//! Regression tests for TOML 1.0 validation, full-value backup, write-ahead state, MCP typing, and redaction.
const std = @import("std");
const sa = @import("setup_agents.zig");
const toml = @import("setup_agents_toml.zig");
const fmt = @import("setup_agents_formats.zig");
const st = @import("setup_agents_state.zig");
const sio = @import("setup_agents_io.zig");
const builtin = @import("builtin");

const RunOut = struct {
    code: u8,
    stdout: []u8,
    stderr: []u8,

    fn deinit(self: RunOut, a: std.mem.Allocator) void {
        a.free(self.stdout);
        a.free(self.stderr);
    }
};

fn invoke(
    io: std.Io,
    home: ?[]const u8,
    api_key_env: ?[]const u8,
    hooks: sa.Hooks,
    args: []const []const u8,
) !RunOut {
    const a = std.testing.allocator;
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    var err: std.Io.Writer.Allocating = .init(a);
    errdefer err.deinit();
    const code = try sa.runWithHooks(args, home, api_key_env, hooks, io, a, &out.writer, &err.writer);
    return .{
        .code = code,
        .stdout = try out.toOwnedSlice(),
        .stderr = try err.toOwnedSlice(),
    };
}

fn readFile(io: std.Io, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, std.testing.allocator, .limited(1 << 20));
}

test "TOML validator rejects invalid bare scalars, namespace conflicts, and duplicate inline-table keys" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();

    const valid =
        \\flag = true
        \\off = false
        \\dec = -1_024
        \\zero = 0
        \\hex = 0xdead_beef
        \\oct = 0o755
        \\bin = 0b1010_0101
        \\flt = 3.14_15e-02
        \\inf_v = -inf
        \\nan_v = nan
        \\dt1 = 2026-12-16T15:30:00Z
        \\dt2 = 2026-12-16 15:30:00.250+02:00
        \\d_only = 2024-02-29
        \\t_only = 07:32:00
        \\inl = { a.b = 1, a.c = "ok" }
        \\uni = "\u0041\U00000042"
        \\[sub.leaf]
        \\k = 1
        \\[sub]
        \\parent_k = 2
        \\[[items]]
        \\id = 1
        \\[[items]]
        \\id = 2
        \\
    ;
    _ = try toml.parseDocument(aa, valid);
    _ = try toml.parseDocument(aa, "# crlf comment\tvalid\r\ns = \"\"\"\r\nhi\r\n\"\"\"\r\narr = [\r\n  \"a\",\r\n]\r\n");

    const invalid_cases = [_][]const u8{
        "bad = not_a_toml_value\n",
        "bad_zero = 01\n",
        "bad_neg_zero = -00\n",
        "bad_us = 1__2\n",
        "bad_trail = 1_\n",
        "bad_float = 1.\n",
        "bad_float2 = .5\n",
        "bad_hex = 0x_ff\n",
        "bad_bool = True\n",
        "bad_date = 2026-02-29\n",
        "bad_arr = [\"ok\", not_a_value]\n",
        "x = 1\n[x]\ny = 2\n",
        "x = 1\n[x.y]\nz = 2\n",
        "x.y = 1\n[x]\nz = 2\n",
        "[x.y]\na = 1\n[x]\ny.b = 2\n",
        "x = { a = 1, a = 2 }\n",
        "x = { a = 1, a.b = 2 }\n",
        "x = { a = { b = 1 }, a.c = 2 }\n",
        "x = { a = 1 }\n[x.b]\nc = 2\n",
        "arr = [{ a = 1, a = 2 }]\n",
        "[[items]]\na = 1\na = 2\n",
        "items = []\n[[items]]\na = 1\n",
        "\rmodel = \"ok\"\n",
        "arr = [\r\"a\"]\n",
        "s = \"\"\"\rbad\"\"\"\n",
        "s = '''\rbad'''\n",
        "s = \"\"\"a\\\r \nb\"\"\"\n",
        "# bad comment\x07\nmodel = \"ok\"\n",
        "# bad comment\rmodel = \"ok\"\n",
        "model = \"\xff\"\n",
    };
    for (invalid_cases) |src| {
        try std.testing.expectError(error.MalformedToml, toml.parseDocument(aa, src));
    }

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);
    try tmp.dir.createDirPath(io, ".codex");
    const cfg_path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    defer a.free(cfg_path);
    const bad_cfg = "approval_policy = not_a_toml_value\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = bad_cfg });
    const res = try invoke(io, home, null, .{}, &.{ "codex", "--apply" });
    defer res.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), res.code);
    const after = try readFile(io, cfg_path);
    defer a.free(after);
    try std.testing.expectEqualStrings(bad_cfg, after);
}

test "apply and uninstall preserve colliding OpenCode models, full MCP fields, and later user value edits" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    // 1. OpenCode colliding model and pre-existing MCP entry round-trip cleanly.
    try tmp.dir.createDirPath(io, ".config/opencode");
    const oc_path = try std.fs.path.join(a, &.{ home, ".config", "opencode", "opencode.json" });
    defer a.free(oc_path);
    const oc_orig =
        \\{
        \\  "provider": {
        \\    "tensorfold": {
        \\      "npm": "@custom/sdk",
        \\      "options": { "baseURL": "http://127.0.0.1:7000/v1", "timeout": 120 },
        \\      "models": {
        \\        "qwen3": { "name": "My Local Qwen", "limit": { "context": 65536 } }
        \\      }
        \\    }
        \\  },
        \\  "mcp": {
        \\    "tensorfold": {
        \\      "type": "remote",
        \\      "command": ["custom-bin", "serve", "--port", "9000"],
        \\      "enabled": false,
        \\      "note": "keep"
        \\    }
        \\  }
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/opencode/opencode.json", .data = oc_orig });
    const oc_ap = try invoke(io, home, null, .{}, &.{ "opencode", "--apply", "--model", "qwen3" });
    defer oc_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_ap.code);
    const oc_un = try invoke(io, home, null, .{}, &.{ "opencode", "--uninstall" });
    defer oc_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_un.code);
    const oc_restored = try readFile(io, oc_path);
    defer a.free(oc_restored);
    var oc_j = try std.json.parseFromSlice(std.json.Value, a, oc_restored, .{});
    defer oc_j.deinit();
    const qwen = oc_j.value.object.get("provider").?.object.get("tensorfold").?.object.get("models").?.object.get("qwen3").?.object;
    try std.testing.expectEqualStrings("My Local Qwen", qwen.get("name").?.string);
    try std.testing.expectEqual(@as(i64, 65536), qwen.get("limit").?.object.get("context").?.integer);
    const oc_mcp = oc_j.value.object.get("mcp").?.object.get("tensorfold").?.object;
    try std.testing.expectEqualStrings("remote", oc_mcp.get("type").?.string);
    try std.testing.expectEqual(false, oc_mcp.get("enabled").?.bool);
    try std.testing.expectEqual(@as(usize, 4), oc_mcp.get("command").?.array.items.len);
    try std.testing.expectEqualStrings("custom-bin", oc_mcp.get("command").?.array.items[0].string);

    // 2. OpenCode created provider retains model if user later adds nested fields inside sole model object.
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/opencode/opencode.json", .data = "{}\n" });
    const oc_ap2 = try invoke(io, home, null, .{}, &.{ "opencode", "--apply", "--model", "m1" });
    defer oc_ap2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_ap2.code);
    const oc_edited =
        \\{
        \\  "provider": {
        \\    "tensorfold": {
        \\      "npm": "@ai-sdk/openai-compatible",
        \\      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
        \\      "models": { "m1": { "name": "m1", "limit": { "context": 32768 } } }
        \\    }
        \\  }
        \\}
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/opencode/opencode.json", .data = oc_edited });
    const oc_un2 = try invoke(io, home, null, .{}, &.{ "opencode", "--uninstall" });
    defer oc_un2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), oc_un2.code);
    const oc_after2 = try readFile(io, oc_path);
    defer a.free(oc_after2);
    try std.testing.expect(std.mem.indexOf(u8, oc_after2, "32768") != null);

    // 3. Cursor MCP preserves pre-existing args on round-trip and retains edited args on created entries.
    try tmp.dir.createDirPath(io, ".cursor");
    const cur_path = try std.fs.path.join(a, &.{ home, ".cursor", "mcp.json" });
    defer a.free(cur_path);
    const cur_orig = "{\"mcpServers\":{\"tensorfold\":{\"command\":\"/opt/custom/tf\",\"args\":[\"mcp\",\"--trace\"],\"env\":{\"A\":\"1\"}}}}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".cursor/mcp.json", .data = cur_orig });
    const cur_ap = try invoke(io, home, null, .{}, &.{ "cursor", "--apply" });
    defer cur_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_ap.code);
    const cur_un = try invoke(io, home, null, .{}, &.{ "cursor", "--uninstall" });
    defer cur_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_un.code);
    const cur_restored = try readFile(io, cur_path);
    defer a.free(cur_restored);
    try std.testing.expect(std.mem.indexOf(u8, cur_restored, "/opt/custom/tf") != null);
    try std.testing.expect(std.mem.indexOf(u8, cur_restored, "--trace") != null);
    try tmp.dir.writeFile(io, .{ .sub_path = ".cursor/mcp.json", .data = "{}\n" });
    const cur_ap2 = try invoke(io, home, null, .{}, &.{ "cursor", "--apply" });
    defer cur_ap2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_ap2.code);
    try tmp.dir.writeFile(io, .{
        .sub_path = ".cursor/mcp.json",
        .data = "{\"mcpServers\":{\"tensorfold\":{\"command\":\"tensorfold\",\"args\":[\"mcp\",\"--verbose\"]}}}\n",
    });
    const cur_un2 = try invoke(io, home, null, .{}, &.{ "cursor", "--uninstall" });
    defer cur_un2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cur_un2.code);
    const cur_after2 = try readFile(io, cur_path);
    defer a.free(cur_after2);
    try std.testing.expect(std.mem.indexOf(u8, cur_after2, "--verbose") != null);

    // 4. Continue MCP restores transport type/command/args and Codex retains edited values inside created tables.
    try tmp.dir.createDirPath(io, ".continue");
    const ct_path = try std.fs.path.join(a, &.{ home, ".continue", "config.json" });
    defer a.free(ct_path);
    const ct_orig = "{\"models\":[],\"experimental\":{\"modelContextProtocolServers\":[{\"name\":\"tensorfold\",\"transport\":{\"type\":\"sse\",\"command\":\"/alt/bin\",\"args\":[\"serve\",\"--x\"]}}]}}\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".continue/config.json", .data = ct_orig });
    const ct_ap = try invoke(io, home, null, .{}, &.{ "continue", "--apply", "--model", "m1" });
    defer ct_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_ap.code);
    const ct_un = try invoke(io, home, null, .{}, &.{ "continue", "--uninstall" });
    defer ct_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_un.code);
    const ct_restored = try readFile(io, ct_path);
    defer a.free(ct_restored);
    try std.testing.expect(std.mem.indexOf(u8, ct_restored, "\"sse\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, ct_restored, "/alt/bin") != null);
    try std.testing.expect(std.mem.indexOf(u8, ct_restored, "\"--x\"") != null);

    const cx_ap = try invoke(io, home, null, .{}, &.{ "codex", "--apply", "--model", "m1" });
    defer cx_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cx_ap.code);
    const cx_path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    defer a.free(cx_path);
    const cx_cur = try readFile(io, cx_path);
    defer a.free(cx_cur);
    const cx_mod = try std.mem.replaceOwned(u8, a, cx_cur, "tool_timeout_sec = 3600", "tool_timeout_sec = 900");
    defer a.free(cx_mod);
    try tmp.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = cx_mod });
    const cx_un = try invoke(io, home, null, .{}, &.{ "codex", "--uninstall" });
    defer cx_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cx_un.code);
    const cx_after = try readFile(io, cx_path);
    defer a.free(cx_after);
    try std.testing.expect(std.mem.indexOf(u8, cx_after, "tool_timeout_sec = 900") != null);
}

test "write-ahead ownership survives post-rename dir sync failure, partial multi-target failure, and missing HOME" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    // 1. State saves durably before target replace; post-rename dir sync failure reports replacement and recovers.
    try tmp.dir.createDirPath(io, ".codex");
    const cx_path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    defer a.free(cx_path);
    const orig_cx = "model = \"orig-model\"\nmodel_provider = \"openai\"\n";
    try tmp.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = orig_cx });

    const DirFailSecond = struct {
        var count: usize = 0;
        fn hook(_: std.Io.Dir) anyerror!void {
            count += 1;
            if (count == 3) return error.SyncFailed;
        }
    };
    DirFailSecond.count = 0;
    const post_fail = try invoke(io, home, null, .{ .sync_dir = DirFailSecond.hook }, &.{ "codex", "--apply", "--model", "tf-m" });
    defer post_fail.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), post_fail.code);
    try std.testing.expect(std.mem.indexOf(u8, post_fail.stderr, "original preserved") == null);
    try std.testing.expect(std.mem.indexOf(u8, post_fail.stderr, "already replaced") != null);

    const recover = try invoke(io, home, null, .{}, &.{ "codex", "--uninstall" });
    defer recover.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), recover.code);
    const recovered_cx = try readFile(io, cx_path);
    defer a.free(recovered_cx);
    try std.testing.expect(std.mem.indexOf(u8, recovered_cx, "model = \"orig-model\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, recovered_cx, "model_provider = \"openai\"") != null);

    // 2. Partial multi-target failure (Claude target 1 updated, target 2 sync_file fails) preserves recovery.
    try tmp.dir.createDirPath(io, ".claude");
    const cl_settings = try std.fs.path.join(a, &.{ home, ".claude", "settings.json" });
    defer a.free(cl_settings);
    const cl_mcp = try std.fs.path.join(a, &.{ home, ".claude.json" });
    defer a.free(cl_mcp);
    try tmp.dir.writeFile(io, .{ .sub_path = ".claude/settings.json", .data = "{\"env\":{\"ANTHROPIC_BASE_URL\":\"https://old.example\"}}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".claude.json", .data = "{\"mcpServers\":{\"keep\":{\"command\":\"echo\",\"args\":[\"hi\"]}}}\n" });

    const FileFailThird = struct {
        var count: usize = 0;
        fn hook(_: std.Io, _: std.Io.File) anyerror!void {
            count += 1;
            if (count == 3) return error.SyncFailed;
        }
    };
    FileFailThird.count = 0;
    const partial = try invoke(io, home, "tf-key-1", .{ .sync_file = FileFailThird.hook }, &.{ "claude-code", "--apply" });
    defer partial.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), partial.code);
    try std.testing.expect(std.mem.indexOf(u8, partial.stderr, "earlier target(s)") != null);
    const cl_un = try invoke(io, home, "tf-key-1", .{}, &.{ "claude-code", "--uninstall" });
    defer cl_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cl_un.code);
    const cl_restored = try readFile(io, cl_settings);
    defer a.free(cl_restored);
    try std.testing.expect(std.mem.indexOf(u8, cl_restored, "https://old.example") != null);
    const mcp_intact = try readFile(io, cl_mcp);
    defer a.free(mcp_intact);
    try std.testing.expect(std.mem.indexOf(u8, mcp_intact, "\"tensorfold\"") == null);

    // 3. Missing HOME with custom --target persists durable sidecar state and restores originals on uninstall.
    try tmp.dir.createDirPath(io, "custom");
    const custom_cfg = try std.fs.path.join(a, &.{ home, "custom", "my-codex.toml" });
    defer a.free(custom_cfg);
    try tmp.dir.writeFile(io, .{ .sub_path = "custom/my-codex.toml", .data = "model = \"user-custom\"\n" });
    const no_home_ap = try invoke(io, null, null, .{}, &.{ "codex", "--apply", "--target", custom_cfg, "--model", "tf-local" });
    defer no_home_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), no_home_ap.code);
    const no_home_un = try invoke(io, null, null, .{}, &.{ "codex", "--uninstall", "--target", custom_cfg });
    defer no_home_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), no_home_un.code);
    const custom_restored = try readFile(io, custom_cfg);
    defer a.free(custom_restored);
    try std.testing.expect(std.mem.indexOf(u8, custom_restored, "model = \"user-custom\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, custom_restored, "[model_providers.tensorfold]") == null);
}

test "MCP --check rejects non-string trailing arguments across every agent format" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    const spec: st.CheckSpec = .{
        .url = "http://127.0.0.1:8080",
        .model = "default",
        .url_explicit = false,
        .model_explicit = false,
        .include_mcp = true,
    };

    const bad_mcp = "{\"mcpServers\":{\"tensorfold\":{\"command\":\"tensorfold\",\"args\":[\"mcp\",123]}}}";
    try std.testing.expect(!(try fmt.checkMcpServersJson(aa, bad_mcp)).configured);
    const bad_mcp_null = "{\"mcpServers\":{\"tensorfold\":{\"command\":\"tensorfold\",\"args\":[\"mcp\",null]}}}";
    try std.testing.expect(!(try fmt.checkMcpServersJson(aa, bad_mcp_null)).configured);

    const bad_oc =
        \\{"provider":{"tensorfold":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8080/v1"},"models":{"m":{"name":"m"}}}},"mcp":{"tensorfold":{"type":"local","enabled":true,"command":["tensorfold","mcp",42]}}}
    ;
    try std.testing.expect(!(try fmt.checkOpencodeJson(aa, bad_oc, spec)).configured);

    const bad_ct =
        \\{"models":[{"title":"TensorFold","provider":"openai","model":"m","apiBase":"http://127.0.0.1:8080/v1"}],"experimental":{"modelContextProtocolServers":[{"name":"tensorfold","transport":{"type":"stdio","command":"tensorfold","args":["mcp",false]}}]}}
    ;
    try std.testing.expect(!(try fmt.checkContinueJson(aa, bad_ct, spec)).configured);

    const bad_cx =
        \\model = "m"
        \\model_provider = "tensorfold"
        \\[model_providers.tensorfold]
        \\base_url = "http://127.0.0.1:8080/v1"
        \\env_key = "TENSORFOLD_API_KEY"
        \\wire_api = "responses"
        \\[mcp_servers.tensorfold]
        \\command = "tensorfold"
        \\args = ["mcp", 99]
        \\
    ;
    try std.testing.expect(!(try toml.checkCodexToml(aa, bad_cx, spec)).configured);
}

test "dry-run previews redact pre-existing user credentials across apply, matching-key, and uninstall paths" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    try tmp.dir.createDirPath(io, ".claude");
    const s_path = try std.fs.path.join(a, &.{ home, ".claude", "settings.json" });
    defer a.free(s_path);
    const user_secret = "sk-ant-existing-user-key-98765";
    const user_auth = "tok-existing-auth-43210";
    const claude_orig = try std.fmt.allocPrint(
        a,
        "{{\"env\":{{\"ANTHROPIC_API_KEY\":\"{s}\",\"ANTHROPIC_AUTH_TOKEN\":\"{s}\"}}}}\n",
        .{ user_secret, user_auth },
    );
    defer a.free(claude_orig);
    try tmp.dir.writeFile(io, .{ .sub_path = ".claude/settings.json", .data = claude_orig });

    // Apply dry-run without env key must redact both user-owned credentials.
    const dry1 = try invoke(io, home, null, .{}, &.{ "claude-code", "--dry-run" });
    defer dry1.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry1.code);
    try std.testing.expect(std.mem.indexOf(u8, dry1.stdout, user_secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, dry1.stdout, user_auth) == null);
    try std.testing.expect(std.mem.indexOf(u8, dry1.stdout, "<redacted>") != null);

    // Apply dry-run when TENSORFOLD_API_KEY equals the existing user key must still redact.
    const dry2 = try invoke(io, home, user_secret, .{}, &.{ "claude-code", "--dry-run" });
    defer dry2.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry2.code);
    try std.testing.expect(std.mem.indexOf(u8, dry2.stdout, user_secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, dry2.stdout, user_auth) == null);

    // Real apply must preserve exact plaintext user credentials on disk.
    const ap = try invoke(io, home, user_secret, .{}, &.{ "claude-code", "--apply" });
    defer ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ap.code);
    const on_disk = try readFile(io, s_path);
    defer a.free(on_disk);
    try std.testing.expect(std.mem.indexOf(u8, on_disk, user_secret) != null);
    try std.testing.expect(std.mem.indexOf(u8, on_disk, user_auth) != null);

    // Uninstall dry-run must also redact restored user credentials.
    const un_dry = try invoke(io, home, user_secret, .{}, &.{ "claude-code", "--uninstall", "--dry-run" });
    defer un_dry.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), un_dry.code);
    try std.testing.expect(std.mem.indexOf(u8, un_dry.stdout, user_secret) == null);
    try std.testing.expect(std.mem.indexOf(u8, un_dry.stdout, user_auth) == null);
    try std.testing.expect(std.mem.indexOf(u8, un_dry.stdout, "<redacted>") != null);

    // Continue dry-run redacts literal apiKey while keeping env placeholder intact.
    try tmp.dir.createDirPath(io, ".continue");
    try tmp.dir.writeFile(io, .{
        .sub_path = ".continue/config.json",
        .data = "{\"models\":[{\"title\":\"TensorFold\",\"provider\":\"openai\",\"model\":\"old\",\"apiBase\":\"http://old/v1\",\"apiKey\":\"sk-literal-continue-secret\"}]}\n",
    });
    const ct_dry = try invoke(io, home, null, .{}, &.{ "continue", "--dry-run" });
    defer ct_dry.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ct_dry.code);
    try std.testing.expect(std.mem.indexOf(u8, ct_dry.stdout, "sk-literal-continue-secret") == null);
    try std.testing.expect(std.mem.indexOf(u8, ct_dry.stdout, "<redacted>") != null);

    // Codex dry-run redacts literal bearer tokens while keeping env_key name intact.
    try tmp.dir.createDirPath(io, ".codex");
    try tmp.dir.writeFile(io, .{
        .sub_path = ".codex/config.toml",
        .data = "experimental_bearer_token = \"tok-codex-secret-777\"\n",
    });
    const cx_dry = try invoke(io, home, null, .{}, &.{ "codex", "--dry-run" });
    defer cx_dry.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), cx_dry.code);
    try std.testing.expect(std.mem.indexOf(u8, cx_dry.stdout, "tok-codex-secret-777") == null);
    try std.testing.expect(std.mem.indexOf(u8, cx_dry.stdout, "env_key = \"TENSORFOLD_API_KEY\"") != null);
}

test "pinned directory handle supports real POSIX fsync and defaultSyncDir rejects invalid descriptors" {
    if (comptime builtin.os.tag == .windows) return;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);

    const nested = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    var p_nested = try sio.openPinned(a, io, home, nested, true, true, false, .{});
    defer p_nested.deinit(io);
    try std.testing.expectEqual(@as(c_int, 0), std.c.fsync(p_nested.parent.?.handle));
    try sio.defaultSyncDir(p_nested.parent.?);

    const root_child = try std.fs.path.join(a, &.{ home, ".claude.json" });
    var p_root = try sio.openPinned(a, io, home, root_child, true, true, false, .{});
    defer p_root.deinit(io);
    try std.testing.expectEqual(@as(c_int, 0), std.c.fsync(p_root.parent.?.handle));
    try sio.defaultSyncDir(p_root.parent.?);

    var p_abs = try sio.openPinned(a, io, null, nested, false, true, false, .{});
    defer p_abs.deinit(io);
    try std.testing.expectEqual(@as(c_int, 0), std.c.fsync(p_abs.parent.?.handle));
    try sio.defaultSyncDir(p_abs.parent.?);

    try std.testing.expectError(error.SyncFailed, sio.defaultSyncDir(.{ .handle = -1 }));
}

test "Codex previews redact inline-table credentials on apply and uninstall while refusing aliased state targets" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);

    try tmp.dir.createDirPath(io, ".codex");
    const cx_path = try std.fs.path.join(a, &.{ home, ".codex", "config.toml" });
    defer a.free(cx_path);
    const inline_cfg =
        \\[model_providers.custom]
        \\http_headers = { Authorization = "Bearer INLINE_SECRET_999", "X-API-Key" = "sk-inline-42", "X-Public" = "keep-visible" }
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = ".codex/config.toml", .data = inline_cfg });

    const dry_ap = try invoke(io, home, null, .{}, &.{ "codex", "--dry-run" });
    defer dry_ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry_ap.code);
    try std.testing.expect(std.mem.indexOf(u8, dry_ap.stdout, "INLINE_SECRET_999") == null);
    try std.testing.expect(std.mem.indexOf(u8, dry_ap.stdout, "sk-inline-42") == null);
    try std.testing.expect(std.mem.indexOf(u8, dry_ap.stdout, "keep-visible") != null);

    const ap = try invoke(io, home, null, .{}, &.{ "codex", "--apply" });
    defer ap.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), ap.code);
    const on_disk = try readFile(io, cx_path);
    defer a.free(on_disk);
    try std.testing.expect(std.mem.indexOf(u8, on_disk, "INLINE_SECRET_999") != null);
    try std.testing.expect(std.mem.indexOf(u8, on_disk, "sk-inline-42") != null);

    const dry_un = try invoke(io, home, null, .{}, &.{ "codex", "--uninstall", "--dry-run" });
    defer dry_un.deinit(a);
    try std.testing.expectEqual(@as(u8, 0), dry_un.code);
    try std.testing.expect(std.mem.indexOf(u8, dry_un.stdout, "INLINE_SECRET_999") == null);
    try std.testing.expect(std.mem.indexOf(u8, dry_un.stdout, "sk-inline-42") == null);

    // Custom --target aliasing normal-home setup-state.json is refused before and after state creation.
    var fresh = std.testing.tmpDir(.{});
    defer fresh.cleanup();
    const fresh_home = try fresh.dir.realPathFileAlloc(io, ".", a);
    defer a.free(fresh_home);
    const fresh_state = try std.fs.path.join(a, &.{ fresh_home, ".tensorfold", "setup-state.json" });
    defer a.free(fresh_state);
    const dot_alias = try std.fs.path.join(a, &.{ fresh_home, ".tensorfold", ".", "setup-state.json" });
    defer a.free(dot_alias);

    const r_fresh = try invoke(io, fresh_home, null, .{}, &.{ "cursor", "--apply", "--target", fresh_state });
    defer r_fresh.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), r_fresh.code);
    try std.testing.expect(std.mem.indexOf(u8, r_fresh.stderr, "aliases ownership state file") != null);

    const r_dot = try invoke(io, fresh_home, null, .{}, &.{ "cursor", "--apply", "--target", dot_alias });
    defer r_dot.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), r_dot.code);

    const existing_state = try std.fs.path.join(a, &.{ home, ".tensorfold", "setup-state.json" });
    defer a.free(existing_state);
    const before_state = try readFile(io, existing_state);
    defer a.free(before_state);
    const r_exist = try invoke(io, home, null, .{}, &.{ "cursor", "--apply", "--target", existing_state });
    defer r_exist.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), r_exist.code);
    const after_state = try readFile(io, existing_state);
    defer a.free(after_state);
    try std.testing.expectEqualStrings(before_state, after_state);
}
