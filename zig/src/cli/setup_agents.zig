//! One-command coding-agent setup generator (`tensorfold setup <agent>`).
const std = @import("std");

pub const Agent = enum {
    claude_code,
    cursor,
    codex,
    opencode,
    aider,
    cline,

    pub fn parse(name: []const u8) ?Agent {
        if (std.ascii.eqlIgnoreCase(name, "claude-code") or std.ascii.eqlIgnoreCase(name, "claude")) return .claude_code;
        if (std.ascii.eqlIgnoreCase(name, "cursor")) return .cursor;
        if (std.ascii.eqlIgnoreCase(name, "codex")) return .codex;
        if (std.ascii.eqlIgnoreCase(name, "opencode")) return .opencode;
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
            .aider => "aider",
            .cline => "cline",
        };
    }
};

pub const Options = struct {
    agent: Agent,
    url: []const u8 = "http://127.0.0.1:8080",
    model: []const u8 = "default",
    json: bool = false,
};

pub const usage =
    \\usage: tensorfold setup <claude-code|cursor|codex|opencode|aider|cline>
    \\                        [--url URL] [--model MODEL] [--json]
    \\
;

fn hasControlChar(s: []const u8) bool {
    for (s) |ch| if (ch < 0x20 or ch == 0x7f) return true;
    return false;
}

fn isValidHttpUrl(s: []const u8) bool {
    const rest = if (std.mem.startsWith(u8, s, "http://"))
        s["http://".len..]
    else if (std.mem.startsWith(u8, s, "https://"))
        s["https://".len..]
    else
        return false;
    if (rest.len == 0 or rest[0] == '/') return false;
    for (s) |ch| if (ch <= 0x20 or ch == 0x7f) return false;
    return true;
}

pub fn parseArgs(args: []const []const u8) ?Options {
    if (args.len == 0) return null;
    const agent = Agent.parse(args[0]) orelse return null;
    var out: Options = .{ .agent = agent };
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--json")) {
            out.json = true;
        } else if (std.mem.eql(u8, flag, "--url")) {
            i += 1;
            if (i >= args.len or args[i].len == 0 or hasControlChar(args[i])) return null;
            out.url = std.mem.trimEnd(u8, args[i], "/");
            if (!isValidHttpUrl(out.url)) return null;
        } else if (std.mem.eql(u8, flag, "--model")) {
            i += 1;
            if (i >= args.len or args[i].len == 0 or hasControlChar(args[i])) return null;
            out.model = args[i];
        } else return null;
    }
    return out;
}

/// Writes `s` as a POSIX single-quoted literal so quotes and `$()` never expand in a shell.
fn writeShellSingleQuoted(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('\'');
    for (s) |ch| {
        if (ch == '\'') {
            try w.writeAll("'\\''");
        } else {
            try w.writeByte(ch);
        }
    }
    try w.writeByte('\'');
}

/// Writes `s` as a valid JSON string literal including surrounding quotes.
fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    try writeJsonInner(w, s);
    try w.writeByte('"');
}

/// Writes `s` as a valid TOML basic string literal including surrounding quotes.
fn writeTomlString(w: *std.Io.Writer, s: []const u8) !void {
    try writeJsonString(w, s);
}

/// Renders client setup instructions or config snippets with properly escaped URL and model values.
pub fn render(opts: Options, w: *std.Io.Writer) !void {
    if (opts.json) return renderJson(opts, w);
    switch (opts.agent) {
        .claude_code => {
            try w.writeAll("# TensorFold setup for Claude Code (Anthropic Messages API)\n");
            try w.writeAll("export ANTHROPIC_BASE_URL=");
            try writeShellSingleQuoted(w, opts.url);
            try w.writeAll("\nexport ANTHROPIC_AUTH_TOKEN=\"${TENSORFOLD_API_KEY}\"\n");
            try w.writeAll("export ANTHROPIC_MODEL=");
            try writeShellSingleQuoted(w, opts.model);
            try w.writeAll("\nexport CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1\n");
        },
        .cursor => {
            try w.writeAll("# TensorFold setup for Cursor (Settings -> Models -> API Keys)\n");
            try w.writeAll("# Cursor stores custom OpenAI endpoints in the Settings UI, not settings.json.\n");
            try w.writeAll("# 1. Enable \"Override OpenAI Base URL\" and set it to:\n");
            try w.print("Base URL: {s}/v1\n", .{opts.url});
            try w.writeAll("# 2. Paste your TENSORFOLD_API_KEY into \"OpenAI API Key\" and enable it.\n");
            try w.writeAll("# 3. Click \"+ Add Custom Model\" (avoid names starting with \"claude-\"):\n");
            try w.print("Model ID: {s}\n", .{opts.model});
        },
        .codex => {
            try w.writeAll("# TensorFold setup for Codex (~/.codex/config.toml)\n");
            try w.writeAll("model = ");
            try writeTomlString(w, opts.model);
            try w.writeAll("\nmodel_provider = \"tensorfold\"\n\n[model_providers.tensorfold]\n");
            try w.writeAll("name = \"TensorFold\"\nbase_url = ");
            try w.writeByte('"');
            try writeJsonInner(w, opts.url);
            try w.writeAll("/v1\"\nenv_key = \"TENSORFOLD_API_KEY\"\nwire_api = \"responses\"\n");
        },
        .opencode => {
            try w.writeAll("{\n  \"provider\": {\n    \"tensorfold\": {\n");
            try w.writeAll("      \"npm\": \"@ai-sdk/openai-compatible\",\n");
            try w.writeAll("      \"options\": { \"baseURL\": \"");
            try writeJsonInner(w, opts.url);
            try w.writeAll("/v1\" },\n      \"models\": { ");
            try writeJsonString(w, opts.model);
            try w.writeAll(": { \"name\": ");
            try writeJsonString(w, opts.model);
            try w.writeAll(" } }\n    }\n  }\n}\n");
        },
        .aider => {
            try w.writeAll("# TensorFold setup for Aider\n");
            try w.writeAll("export OPENAI_API_BASE=");
            try writeShellSingleQuotedConcat(w, opts.url, "/v1");
            try w.writeAll("\nexport OPENAI_API_KEY=\"${TENSORFOLD_API_KEY}\"\n");
            try w.writeAll("aider --model ");
            try writeShellSingleQuotedConcat(w, "openai/", opts.model);
            try w.writeAll(" --no-auto-commits\n");
        },
        .cline => {
            try w.writeAll("# TensorFold setup for Cline (VS Code extension UI or Cline CLI)\n");
            try w.writeAll("# VS Code: Cline -> Settings -> API Provider: OpenAI Compatible\n");
            try w.print("#   Base URL: {s}/v1\n", .{opts.url});
            try w.writeAll("#   API Key:  $TENSORFOLD_API_KEY\n");
            try w.print("#   Model ID: {s}\n", .{opts.model});
            try w.writeAll("# Or via Cline CLI:\n");
            try w.writeAll("cline auth -p openai -b ");
            try writeShellSingleQuotedConcat(w, opts.url, "/v1");
            try w.writeAll(" -k \"${TENSORFOLD_API_KEY}\" -m ");
            try writeShellSingleQuoted(w, opts.model);
            try w.writeAll("\n");
        },
    }
}

fn writeJsonInner(w: *std.Io.Writer, s: []const u8) !void {
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => {
            if (ch < 0x20) {
                try w.print("\\u00{x:0>2}", .{ch});
            } else {
                try w.writeByte(ch);
            }
        },
    };
}

fn writeShellSingleQuotedConcat(w: *std.Io.Writer, a: []const u8, b: []const u8) !void {
    try w.writeByte('\'');
    for ([_][]const u8{ a, b }) |part| {
        for (part) |ch| {
            if (ch == '\'') {
                try w.writeAll("'\\''");
            } else {
                try w.writeByte(ch);
            }
        }
    }
    try w.writeByte('\'');
}

fn renderJson(opts: Options, w: *std.Io.Writer) !void {
    const wire = if (opts.agent == .claude_code) "anthropic_messages" else if (opts.agent == .codex) "openai_responses" else "openai_chat";
    try w.writeAll("{\"agent\":");
    try writeJsonString(w, opts.agent.canonical());
    try w.writeAll(",\"base_url\":");
    try writeJsonString(w, opts.url);
    try w.writeAll(",\"api_wire\":");
    try writeJsonString(w, wire);
    try w.writeAll(",\"model\":");
    try writeJsonString(w, opts.model);
    try w.writeAll("}\n");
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
    try render(opts, out);
    return 0;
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
