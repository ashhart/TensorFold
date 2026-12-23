//! One-command coding-agent setup generator and safe config manager (`tensorfold setup <agent>`).
const std = @import("std");
const st = @import("setup_agents_state.zig");
const bench_args = @import("bench_args.zig");
const fs = @import("setup_agents_fs.zig");
const Allocator = std.mem.Allocator;

pub const Hooks = fs.Hooks;

pub const Agent = enum {
    claude_code,
    cursor,
    codex,
    opencode,
    continue_dev,
    aider,
    cline,

    pub const all = [_]Agent{ .claude_code, .codex, .cursor, .opencode, .continue_dev, .aider, .cline };

    pub fn parse(name: []const u8) ?Agent {
        if (std.ascii.eqlIgnoreCase(name, "claude-code") or std.ascii.eqlIgnoreCase(name, "claude")) return .claude_code;
        if (std.ascii.eqlIgnoreCase(name, "cursor")) return .cursor;
        if (std.ascii.eqlIgnoreCase(name, "codex")) return .codex;
        if (std.ascii.eqlIgnoreCase(name, "opencode")) return .opencode;
        if (std.ascii.eqlIgnoreCase(name, "continue") or std.ascii.eqlIgnoreCase(name, "continue-dev")) return .continue_dev;
        if (std.ascii.eqlIgnoreCase(name, "aider")) return .aider;
        if (std.ascii.eqlIgnoreCase(name, "cline")) return .cline;
        return null;
    }

    pub fn canonical(self: Agent) []const u8 {
        return switch (self) {
            .claude_code => "claude-code",
            .cursor => "cursor",
            .codex => "codex",
            .opencode => "opencode",
            .continue_dev => "continue",
            .aider => "aider",
            .cline => "cline",
        };
    }

    pub fn wireApi(self: Agent) []const u8 {
        return switch (self) {
            .claude_code => "anthropic_messages",
            .codex => "openai_responses",
            else => "openai_chat",
        };
    }

    pub fn configHint(self: Agent) []const u8 {
        return switch (self) {
            .claude_code => "~/.claude/settings.json, ~/.claude.json",
            .codex => "~/.codex/config.toml",
            .cursor => "~/.cursor/mcp.json",
            .opencode => "~/.config/opencode/opencode.json",
            .continue_dev => "~/.continue/config.json",
            .aider => "(shell environment)",
            .cline => "(CLI / VS Code settings)",
        };
    }

    pub fn managed(self: Agent) ?fs.ManagedAgent {
        return switch (self) {
            .claude_code => .claude_code,
            .codex => .codex,
            .cursor => .cursor,
            .opencode => .opencode,
            .continue_dev => .continue_dev,
            .aider, .cline => null,
        };
    }

    pub fn nextStep(self: Agent) []const u8 {
        return switch (self) {
            .claude_code => "run `claude`",
            .codex => "run `codex`",
            .cursor => "open Cursor and enable Override OpenAI Base URL",
            .opencode => "run `opencode`",
            .continue_dev => "reload Continue and select \"TensorFold\"",
            .aider => "run `aider`",
            .cline => "run `cline`",
        };
    }
};

pub const Mode = enum { snippet, apply, dry_run, check, uninstall };

pub const Options = struct {
    agent: Agent = .claude_code,
    list: bool = false,
    mode: Mode = .snippet,
    url: []const u8 = "http://127.0.0.1:8080",
    model: []const u8 = "default",
    url_explicit: bool = false,
    model_explicit: bool = false,
    target: ?[]const u8 = null,
    include_mcp: bool = true,
    dry_run: bool = false,
    json: bool = false,
};

pub const usage =
    \\usage: tensorfold setup --list [--json]
    \\       tensorfold setup <claude-code|codex|cursor|opencode|continue|aider|cline>
    \\                        [--url URL] [--model MODEL] [--json]
    \\                        [--apply|--write] [--dry-run] [--check] [--uninstall]
    \\                        [--target PATH] [--no-mcp]
    \\
;

fn hasControlChar(s: []const u8) bool {
    for (s) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    return false;
}

pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    if (std.mem.eql(u8, args[0], "--list") or std.mem.eql(u8, args[0], "list")) {
        var json = false;
        for (args[1..]) |flag| {
            if (std.mem.eql(u8, flag, "--json")) json = true else return null;
        }
        return .{ .list = true, .json = json };
    }
    const agent = Agent.parse(args[0]) orelse return null;
    var out: Options = .{ .agent = agent };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, flag, "--no-mcp")) {
            out.include_mcp = false;
        } else if (std.mem.eql(u8, flag, "--apply") or std.mem.eql(u8, flag, "--write")) {
            if (out.mode == .check or out.mode == .uninstall) return null;
            out.mode = .apply;
        } else if (std.mem.eql(u8, flag, "--check")) {
            if (out.mode == .apply or out.mode == .uninstall or out.dry_run) return null;
            out.mode = .check;
        } else if (std.mem.eql(u8, flag, "--uninstall")) {
            if (out.mode == .apply or out.mode == .check) return null;
            out.mode = .uninstall;
        } else if (std.mem.eql(u8, flag, "--dry-run")) {
            if (out.mode == .check) return null;
            out.dry_run = true;
            if (out.mode == .snippet) out.mode = .dry_run;
        } else if (std.mem.eql(u8, flag, "--url")) {
            i += 1;
            if (i >= args.len or args[i].len == 0 or hasControlChar(args[i])) return null;
            out.url = std.mem.trimEnd(u8, args[i], "/");
            if (!bench_args.isValidHttpUrl(out.url)) return null;
            out.url_explicit = true;
        } else if (std.mem.eql(u8, flag, "--model")) {
            i += 1;
            if (i >= args.len or args[i].len == 0 or hasControlChar(args[i])) return null;
            out.model = args[i];
            out.model_explicit = true;
        } else if (std.mem.eql(u8, flag, "--target")) {
            i += 1;
            if (i >= args.len or args[i].len == 0 or hasControlChar(args[i])) return null;
            out.target = args[i];
        } else return null;
    }
    return out;
}

/// Writes `s` as a POSIX single-quoted literal so quotes and `$()` never expand in a shell.
fn writeShellSingleQuoted(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('\'');
    for (s) |ch| {
        if (ch == '\'') try w.writeAll("'\\''") else try w.writeByte(ch);
    }
    try w.writeByte('\'');
}

fn writeShellSingleQuotedConcat(w: *std.Io.Writer, a: []const u8, b: []const u8) !void {
    try w.writeByte('\'');
    for ([_][]const u8{ a, b }) |part| {
        for (part) |ch| {
            if (ch == '\'') try w.writeAll("'\\''") else try w.writeByte(ch);
        }
    }
    try w.writeByte('\'');
}

/// Renders the supported agents list in human-readable table or JSON form.
pub fn renderList(json: bool, w: *std.Io.Writer) !void {
    if (json) {
        try w.writeAll("{\"agents\":[");
        for (Agent.all, 0..) |ag, idx| {
            if (idx > 0) try w.writeByte(',');
            const managed = ag.managed() != null;
            try w.writeAll("{\"agent\":");
            try st.writeJsonString(w, ag.canonical());
            try w.writeAll(",\"api_wire\":");
            try st.writeJsonString(w, ag.wireApi());
            try w.writeAll(",\"config_path\":");
            try st.writeJsonString(w, ag.configHint());
            try w.print(",\"supports_apply\":{},\"supports_mcp\":{},\"next_step\":", .{ managed, managed });
            try st.writeJsonString(w, ag.nextStep());
            try w.writeByte('}');
        }
        try w.writeAll("]}\n");
        return;
    }
    try w.writeAll("Supported coding agents:\n");
    for (Agent.all) |ag| {
        const mcp_tag = if (ag.managed() != null) "mcp" else "snippet";
        try w.print("  {s:<12} {s:<19} {s:<8} {s}\n", .{ ag.canonical(), ag.wireApi(), mcp_tag, ag.configHint() });
    }
    try w.writeAll("\nNext step: run `tensorfold setup <agent> --apply` (or `--dry-run` to preview)\n");
}

/// Renders client setup instructions or config snippets with properly escaped URL and model values.
pub fn render(opts: Options, w: *std.Io.Writer) !void {
    if (opts.json) return renderJson(opts, w);
    switch (opts.agent) {
        .claude_code => {
            try w.writeAll("# TensorFold setup for Claude Code (Anthropic Messages API)\nexport ANTHROPIC_BASE_URL=");
            try writeShellSingleQuoted(w, opts.url);
            try w.writeAll("\nexport ANTHROPIC_AUTH_TOKEN=\"${TENSORFOLD_API_KEY}\"\nexport ANTHROPIC_MODEL=");
            try writeShellSingleQuoted(w, opts.model);
            try w.writeAll("\nexport CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n");
            if (opts.include_mcp) try w.writeAll("# MCP tools: claude mcp add tensorfold -- tensorfold mcp\n");
            try w.writeAll("# Next step: run `claude`\n");
        },
        .cursor => {
            try w.writeAll("# TensorFold setup for Cursor (Settings -> Models -> API Keys)\n");
            try w.writeAll("# Cursor stores custom OpenAI endpoints in the Settings UI, not settings.json.\n");
            try w.print("# 1. Enable \"Override OpenAI Base URL\" and set it to:\nBase URL: {s}/v1\n", .{opts.url});
            try w.writeAll("# 2. Paste your TENSORFOLD_API_KEY into \"OpenAI API Key\" and enable it.\n");
            try w.print("# 3. Click \"+ Add Custom Model\" (avoid names starting with \"claude-\"):\nModel ID: {s}\n", .{opts.model});
            if (opts.include_mcp) try w.writeAll("# 4. MCP (~/.cursor/mcp.json): run `tensorfold setup cursor --apply`\n");
            try w.writeAll("# Next step: open Cursor and enable Override OpenAI Base URL\n");
        },
        .codex => {
            try w.writeAll("# TensorFold setup for Codex (~/.codex/config.toml)\nmodel = ");
            try st.writeTomlString(w, opts.model);
            try w.writeAll("\nmodel_provider = \"tensorfold\"\n\n[model_providers.tensorfold]\nname = \"TensorFold\"\nbase_url = \"");
            try st.writeJsonInner(w, opts.url);
            try w.writeAll("/v1\"\nenv_key = \"TENSORFOLD_API_KEY\"\nwire_api = \"responses\"\n");
            if (opts.include_mcp) {
                try w.writeAll("\n[mcp_servers.tensorfold]\ncommand = \"tensorfold\"\nargs = [\"mcp\"]\ntool_timeout_sec = 3600\n");
            }
            try w.writeAll("# Next step: run `codex`\n");
        },
        .opencode => {
            try w.writeAll("{\n  \"provider\": {\n    \"tensorfold\": {\n      \"npm\": \"@ai-sdk/openai-compatible\",\n");
            try w.writeAll("      \"options\": { \"baseURL\": \"");
            try st.writeJsonInner(w, opts.url);
            try w.writeAll("/v1\" },\n      \"models\": { ");
            try st.writeJsonString(w, opts.model);
            try w.writeAll(": { \"name\": ");
            try st.writeJsonString(w, opts.model);
            try w.writeAll(" } }\n    }\n  }");
            if (opts.include_mcp) {
                try w.writeAll(",\n  \"mcp\": {\n    \"tensorfold\": { \"type\": \"local\", \"command\": [\"tensorfold\", \"mcp\"], \"enabled\": true }\n  }");
            }
            try w.writeAll("\n}\n");
        },
        .continue_dev => {
            try w.writeAll("# TensorFold setup for Continue (~/.continue/config.json)\n{\n  \"models\": [\n    {\n");
            try w.writeAll("      \"title\": \"TensorFold\",\n      \"provider\": \"openai\",\n      \"model\": ");
            try st.writeJsonString(w, opts.model);
            try w.writeAll(",\n      \"apiBase\": \"");
            try st.writeJsonInner(w, opts.url);
            try w.writeAll("/v1\",\n      \"apiKey\": \"${TENSORFOLD_API_KEY}\"\n    }\n  ]");
            if (opts.include_mcp) {
                try w.writeAll(",\n  \"experimental\": {\n    \"modelContextProtocolServers\": [");
                try w.writeAll("{ \"name\": \"tensorfold\", \"transport\": { \"type\": \"stdio\", \"command\": \"tensorfold\", \"args\": [\"mcp\"] } }]\n  }");
            }
            try w.writeAll("\n}\n# Next step: reload Continue and select \"TensorFold\"\n");
        },
        .aider => {
            try w.writeAll("# TensorFold setup for Aider\nexport OPENAI_API_BASE=");
            try writeShellSingleQuotedConcat(w, opts.url, "/v1");
            try w.writeAll("\nexport OPENAI_API_KEY=\"${TENSORFOLD_API_KEY}\"\naider --model ");
            try writeShellSingleQuotedConcat(w, "openai/", opts.model);
            try w.writeAll(" --no-auto-commits\n");
        },
        .cline => {
            try w.writeAll("# TensorFold setup for Cline (VS Code extension UI or Cline CLI)\n");
            try w.print("# VS Code: Cline -> Settings -> API Provider: OpenAI Compatible\n#   Base URL: {s}/v1\n", .{opts.url});
            try w.print("#   API Key:  $TENSORFOLD_API_KEY\n#   Model ID: {s}\n# Or via Cline CLI:\ncline auth -p openai -b ", .{opts.model});
            try writeShellSingleQuotedConcat(w, opts.url, "/v1");
            try w.writeAll(" -k \"${TENSORFOLD_API_KEY}\" -m ");
            try writeShellSingleQuoted(w, opts.model);
            try w.writeAll("\n");
        },
    }
}

fn renderJson(opts: Options, w: *std.Io.Writer) !void {
    try w.writeAll("{\"agent\":");
    try st.writeJsonString(w, opts.agent.canonical());
    try w.writeAll(",\"base_url\":");
    try st.writeJsonString(w, opts.url);
    try w.writeAll(",\"api_wire\":");
    try st.writeJsonString(w, opts.agent.wireApi());
    try w.writeAll(",\"model\":");
    try st.writeJsonString(w, opts.model);
    try w.writeAll(",\"config_path\":");
    try st.writeJsonString(w, opts.agent.configHint());
    try w.print(",\"mcp_enabled\":{},\"next_step\":", .{opts.include_mcp and opts.agent.managed() != null});
    try st.writeJsonString(w, opts.agent.nextStep());
    try w.writeAll("}\n");
}

fn dispatchFs(
    opts: Options,
    home_dir: ?[]const u8,
    api_key_env: ?[]const u8,
    hooks: Hooks,
    io: std.Io,
    gpa: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !u8 {
    const managed = opts.agent.managed() orelse {
        try err.print(
            "tensorfold setup: {s} has no managed config file; run `tensorfold setup {s}` for shell/CLI setup\n",
            .{ opts.agent.canonical(), opts.agent.canonical() },
        );
        return 2;
    };
    const mode: fs.ActionMode = switch (opts.mode) {
        .apply => .apply,
        .dry_run => .dry_run,
        .check => .check,
        .uninstall => .uninstall,
        .snippet => unreachable,
    };
    return fs.execute(.{
        .agent = managed,
        .agent_name = opts.agent.canonical(),
        .next_step = opts.agent.nextStep(),
        .mode = mode,
        .url = opts.url,
        .model = opts.model,
        .url_explicit = opts.url_explicit,
        .model_explicit = opts.model_explicit,
        .target = opts.target,
        .include_mcp = opts.include_mcp,
        .dry_run = opts.dry_run,
        .json = opts.json,
        .api_key_env = api_key_env,
        .hooks = hooks,
    }, home_dir, io, gpa, out, err);
}

/// Runs `tensorfold setup` with explicit home, API key env, IO hooks, and allocator for testing.
pub fn runWithHooks(
    args: []const []const u8,
    home_dir: ?[]const u8,
    api_key_env: ?[]const u8,
    hooks: Hooks,
    io: std.Io,
    gpa: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !u8 {
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) {
        try out.writeAll(usage);
        return 0;
    }
    const opts = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    if (opts.list) {
        try renderList(opts.json, out);
        return 0;
    }
    if (opts.mode == .snippet) {
        try render(opts, out);
        return 0;
    }
    return dispatchFs(opts, home_dir, api_key_env, hooks, io, gpa, out, err);
}

/// Runs `tensorfold setup` with explicit home, IO, and allocator using default sync hooks.
pub fn runWith(args: []const []const u8, home_dir: ?[]const u8, io: std.Io, gpa: Allocator, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    return runWithHooks(args, home_dir, null, .{}, io, gpa, out, err);
}

pub fn run(args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    if (args.len == 0 or std.mem.eql(u8, args[0], "--help") or std.mem.eql(u8, args[0], "-h")) {
        try out.writeAll(usage);
        return 0;
    }
    const opts = parseArgs(args) orelse {
        try err.writeAll(usage);
        return 2;
    };
    if (opts.list) {
        try renderList(opts.json, out);
        return 0;
    }
    if (opts.mode == .snippet) {
        try render(opts, out);
        return 0;
    }
    const api_key = fs.defaultApiKeyEnv() catch {
        try err.writeAll("tensorfold setup: invalid TENSORFOLD_API_KEY (contains control characters)\n");
        return 2;
    };
    var threaded = std.Io.Threaded.init(std.heap.page_allocator, .{});
    defer threaded.deinit();
    return dispatchFs(opts, fs.defaultHomeDir(), api_key, .{}, threaded.io(), std.heap.page_allocator, out, err);
}

test "setup_agents emits authentic presets and refuses removed flags or control characters" {
    const cases = [_]struct { name: []const u8, needle: []const u8 }{
        .{ .name = "claude-code", .needle = "ANTHROPIC_BASE_URL='http://127.0.0.1:8080'" },
        .{ .name = "cursor", .needle = "Override OpenAI Base URL" },
        .{ .name = "codex", .needle = "wire_api = \"responses\"" },
        .{ .name = "opencode", .needle = "@ai-sdk/openai-compatible" },
        .{ .name = "aider", .needle = "OPENAI_API_BASE='http://127.0.0.1:8080/v1'" },
        .{ .name = "cline", .needle = "cline auth -p openai -b 'http://127.0.0.1:8080/v1'" },
    };
    for (cases) |c| {
        var buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer buf.deinit();
        var err_buf: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer err_buf.deinit();
        const code = try run(&.{ c.name, "--url", "http://127.0.0.1:8080/", "--model", "qwen3-coder" }, &buf.writer, &err_buf.writer);
        try std.testing.expectEqual(@as(u8, 0), code);
        try std.testing.expect(std.mem.indexOf(u8, buf.written(), c.needle) != null);
        try std.testing.expect(std.mem.indexOf(u8, buf.written(), "TENSORFOLD_CARTRIDGE") == null);
    }

    try std.testing.expect(parseArgs(&.{ "claude-code", "--cartridge", "repo.tfcart" }) == null);
    try std.testing.expect(parseArgs(&.{ "claude-code", "--model", "bad\nline" }) == null);
    try std.testing.expect(parseArgs(&.{ "codex", "--url", "http://127.0.0.1:8080\r\n" }) == null);
    try std.testing.expect(parseArgs(&.{ "codex", "--url", "javascript:alert(1)" }) == null);
    try std.testing.expect(parseArgs(&.{ "codex", "--url", "http://127.0.0.1:8080 with space" }) == null);
    try std.testing.expect(parseArgs(&.{ "codex", "--url", "http://" }) == null);
}

test "setup_agents safely escapes quotes, backslashes, and shell metacharacters in model and url" {
    const weird_model = "evil\"model'$(id)\\x";
    const weird_url = "http://127.0.0.1:8080/p\"a'b";

    var jbuf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer jbuf.deinit();
    var jerr: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer jerr.deinit();
    const jcode = try run(&.{ "opencode", "--url", weird_url, "--model", weird_model }, &jbuf.writer, &jerr.writer);
    try std.testing.expectEqual(@as(u8, 0), jcode);
    const parsed_oc = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, jbuf.written(), .{});
    defer parsed_oc.deinit();
    const tf_obj = parsed_oc.value.object.get("provider").?.object.get("tensorfold").?.object;
    const base_url = tf_obj.get("options").?.object.get("baseURL").?.string;
    try std.testing.expectEqualStrings(weird_url ++ "/v1", base_url);
    const model_obj = tf_obj.get("models").?.object.get(weird_model).?.object;
    try std.testing.expectEqualStrings(weird_model, model_obj.get("name").?.string);

    var json_flag: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer json_flag.deinit();
    const jfcode = try run(&.{ "claude-code", "--url", weird_url, "--model", weird_model, "--json" }, &json_flag.writer, &jerr.writer);
    try std.testing.expectEqual(@as(u8, 0), jfcode);
    const parsed_jf = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json_flag.written(), .{});
    defer parsed_jf.deinit();
    try std.testing.expectEqualStrings(weird_model, parsed_jf.value.object.get("model").?.string);
    try std.testing.expectEqualStrings(weird_url, parsed_jf.value.object.get("base_url").?.string);

    var shbuf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer shbuf.deinit();
    const scode = try run(&.{ "claude-code", "--url", weird_url, "--model", weird_model }, &shbuf.writer, &jerr.writer);
    try std.testing.expectEqual(@as(u8, 0), scode);
    try std.testing.expect(std.mem.indexOf(u8, shbuf.written(), "ANTHROPIC_MODEL='evil\"model'\\''$(id)\\x'") != null);

    var tomlbuf: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer tomlbuf.deinit();
    const tcode = try run(&.{ "codex", "--url", weird_url, "--model", weird_model }, &tomlbuf.writer, &jerr.writer);
    try std.testing.expectEqual(@as(u8, 0), tcode);
    try std.testing.expect(std.mem.indexOf(u8, tomlbuf.written(), "model = \"evil\\\"model'$(id)\\\\x\"") != null);
}

test {
    _ = @import("setup_agents_polish_test.zig");
    _ = @import("setup_agents_hardening_test.zig");
    _ = @import("setup_agents_recovery_test.zig");
}
