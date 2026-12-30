//! `mlx_tf serve` for Qwen4: the native Metal engine behind mlx_tf's HTTP server, greedy and one request at a time.
const std = @import("std");
const server = @import("server.zig");
const qwen4 = @import("server_qwen4.zig");
const SpecStats = @import("speculate.zig").SpecStats;
const Tokenizer = @import("tokenizer.zig").Tokenizer;

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    name: []const u8 = qwen4.model_id,
    context: u32 = 8192,
    tokenizer: ?[]const u8 = null,
    budget: ?u64 = null,
    /// The native server's default: the chat template thinks unless a request or --no-thinking turns it off.
    thinking: bool = true,
    /// Prefix cache sessions are enabled by default; --no-prefix-cache opts out.
    enable_prefix_cache: bool = true,

    pub fn parse(comptime S: type, args: []const S, bad: *[]const u8) !Options {
        var o: Options = .{};
        var i: usize = 0;
        while (i < args.len) : (i += 1) {
            const flag = args[i];
            bad.* = flag;
            if (same(flag, "--no-thinking") or same(flag, "--thinking")) {
                o.thinking = same(flag, "--thinking");
                continue;
            }
            if (same(flag, "--no-prefix-cache")) {
                o.enable_prefix_cache = false;
                continue;
            }
            if (i + 1 == args.len) return error.Qwen4FlagValue;
            i += 1;
            const value = args[i];
            if (same(flag, "--host")) {
                o.host = value;
            } else if (same(flag, "--port") or same(flag, "-p")) {
                o.port = try std.fmt.parseInt(u16, value, 10);
            } else if (same(flag, "--name")) {
                o.name = value;
            } else if (same(flag, "--max-context")) {
                o.context = try std.fmt.parseInt(u32, value, 10);
                if (o.context < 2) return error.Qwen4MaxContext;
            } else if (same(flag, "--qwen4-tokenizer")) {
                o.tokenizer = value;
            } else if (same(flag, "--budget-gib")) {
                o.budget = try std.math.mul(u64, 1 << 30, try std.fmt.parseInt(u64, value, 10));
            } else return error.Qwen4UnsupportedFlag;
        }
        return o;
    }
};

fn same(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// The native session and tokenizer behind `qwen4.Backend`'s function pointers.
pub fn Context(comptime Ultra: type) type {
    return struct {
        const Self = @This();
        session: *Ultra.Session,
        text: *const Ultra.Text,
        chat_end: ?u32,

        fn of(raw: *anyopaque) *Self {
            return @ptrCast(@alignCast(raw));
        }
        fn available(raw: *anyopaque) bool {
            return of(raw).session.healthy();
        }
        fn encode(raw: *anyopaque, a: std.mem.Allocator, prompt: qwen4.Prompt) ![]u32 {
            const c = of(raw);
            return switch (prompt) {
                .completion => |s| c.text.completion(a, s),
                .chat => |chat| c.text.chatPrompt(a, chat.messages, chat.thinking),
            };
        }
        fn generate(raw: *anyopaque, tokens: []const u32, max_tokens: usize, sink: *qwen4.Sink) !SpecStats {
            const c = of(raw);
            const Emit = struct {
                sink: *qwen4.Sink,
                chat_end: ?u32,
                pub fn token(e: @This(), id: u32) !bool {
                    return id != e.chat_end and try e.sink.token(id);
                }
            };
            var p: Ultra.Problem = .{};
            const st = c.session.generate(tokens, max_tokens, &p, Emit{ .sink = sink, .chat_end = c.chat_end }) catch |err| {
                if (p.len != 0) std.log.err("Qwen4 generation refused {s}: {s}", .{ p.name(), @errorName(err) });
                return err;
            };
            return .{ .tokens_generated = st.generated, .cached_tokens = st.cached_tokens, .rounds = st.generated, .decode_ms = st.decode_ms };
        }
        pub fn backend(c: *Self, context: u32) qwen4.Backend {
            return .{ .ctx = c, .device = c.session.name(), .context = context, .available = available, .encode = encode, .generate = generate };
        }
    };
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    const Ultra = @import("root").qwen4_ultra;
    var bad: []const u8 = "";
    const o = Options.parse([:0]const u8, flags, &bad) catch |err| {
        std.debug.print("mlx_tf serve (Qwen4): {s} at {s}; flags: --host --port --name --max-context --qwen4-tokenizer --budget-gib --no-thinking\n", .{ @errorName(err), bad });
        return 2;
    };
    const tok_dir = try Ultra.Text.tokenizerPath(a, io, dir, o.tokenizer);
    defer a.free(tok_dir);
    var decoder = try Tokenizer.load(a, tok_dir);
    defer decoder.deinit();
    var text = try Ultra.Text.open(a, io, dir, tok_dir);
    defer text.deinit();
    var p: Ultra.Problem = .{};
    const session = Ultra.Session.open(a, io, dir, .{ .context = o.context, .budget = o.budget, .enable_prefix_cache = o.enable_prefix_cache }, &p) catch |err| {
        if (p.len != 0) std.log.err("Qwen4 Metal refused {s}", .{p.name()});
        return err;
    };
    defer session.close();
    var ctx: Context(Ultra) = .{ .session = session, .text = &text, .chat_end = decoder.turnEndId() };
    var srv = try server.ServerEngine.initQwen4(a, ctx.backend(o.context), &decoder, o.name, o.thinking);
    defer srv.deinit();
    try srv.serveHost(o.host, o.port);
    return 0;
}

const t = std.testing;

test {
    _ = qwen4;
    _ = @import("qwen4_generate.zig");
    _ = @import("c_api_qwen4_test.zig");
}

test "mlx_tf Qwen4 serve flags: defaults follow the native server and mlx_tf's listener" {
    var bad: []const u8 = "";
    const d = try Options.parse([]const u8, &.{}, &bad);
    try t.expectEqualStrings(qwen4.model_id, d.name);
    try t.expect(d.thinking and d.enable_prefix_cache and d.port == 8080 and d.context == 8192 and d.budget == null);
    const o = try Options.parse([]const u8, &.{ "--host", "localhost", "-p", "9000", "--max-context", "4096", "--no-thinking", "--no-prefix-cache", "--budget-gib", "100", "--qwen4-tokenizer", "/tok" }, &bad);
    try t.expect(!o.thinking and !o.enable_prefix_cache and o.port == 9000 and o.context == 4096 and o.budget.? == 100 << 30);
    try t.expectEqualStrings("localhost", o.host);
    try t.expectEqualStrings("/tok", o.tokenizer.?);
}

test "mlx_tf Qwen4 serve flags: drafts, streams and missing values are refused by name" {
    var bad: []const u8 = "";
    for ([_][]const []const u8{ &.{ "--draft", "x" }, &.{ "--cross-draft", "x" }, &.{ "--max-streams", "4" }, &.{"--bf16"} }, [_]anyerror{ error.Qwen4UnsupportedFlag, error.Qwen4UnsupportedFlag, error.Qwen4UnsupportedFlag, error.Qwen4FlagValue }) |args, want| {
        try t.expectError(want, Options.parse([]const u8, args, &bad));
        try t.expectEqualStrings(args[0], bad);
    }
    try t.expectError(error.Qwen4MaxContext, Options.parse([]const u8, &.{ "--max-context", "1" }, &bad));
}
