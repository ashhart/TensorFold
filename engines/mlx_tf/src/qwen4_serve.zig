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
            return .{ .tokens_generated = st.generated, .rounds = st.generated, .decode_ms = st.decode_ms };
        }
        pub fn backend(c: *Self, context: u32) qwen4.Backend {
            return .{ .ctx = c, .device = c.session.name(), .context = context, .available = available, .encode = encode, .generate = generate };
        }
    };
}

pub fn run(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    return serve(@import("root").qwen4_ultra, a, io, dir, flags);
}

/// `run` over a standalone backend: `Opened.open` refuses the batched verify switch before any other work.
pub fn serve(comptime Ultra: type, a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !u8 {
    var s = (try Opened(Ultra).open(a, io, dir, flags)) orelse return 2;
    defer s.close();
    var ctx: Context(Ultra) = .{ .session = s.session, .text = &s.text, .chat_end = s.decoder.turnEndId() };
    var srv = try server.ServerEngine.initQwen4(a, ctx.backend(s.o.context), &s.decoder, s.o.name, s.o.thinking);
    defer srv.deinit();
    try srv.serveHost(s.o.host, s.o.port);
    return 0;
}

/// The flags, tokenizer, text and backend session `serve` runs on.
pub fn Opened(comptime Ultra: type) type {
    return struct {
        o: Options,
        decoder: Tokenizer,
        text: Ultra.Text,
        session: *Ultra.Session,

        /// Null after a printed refusal or flag error; the batched verify refusal precedes any tokenizer work.
        pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, flags: []const [:0]const u8) !?@This() {
            if (Ultra.refusal()) |why| {
                std.debug.print("mlx_tf serve (Qwen4): {s}\n", .{why});
                return null;
            }
            var bad: []const u8 = "";
            const o = Options.parse([:0]const u8, flags, &bad) catch |err| {
                std.debug.print("mlx_tf serve (Qwen4): {s} at {s}; flags: --host --port --name --max-context --qwen4-tokenizer --budget-gib --no-thinking\n", .{ @errorName(err), bad });
                return null;
            };
            const tok_dir = try Ultra.Text.tokenizerPath(a, io, dir, o.tokenizer);
            defer a.free(tok_dir);
            var decoder = try Tokenizer.load(a, tok_dir);
            errdefer decoder.deinit();
            var text = try Ultra.Text.open(a, io, dir, tok_dir);
            errdefer text.deinit();
            var p: Ultra.Problem = .{};
            const session = Ultra.Session.open(a, io, dir, .{ .context = o.context, .budget = o.budget }, &p) catch |err| {
                if (p.len != 0) std.log.err("Qwen4 Metal refused {s}", .{p.name()});
                return err;
            };
            return .{ .o = o, .decoder = decoder, .text = text, .session = session };
        }

        pub fn close(s: *@This()) void {
            s.session.close();
            s.text.deinit();
            s.decoder.deinit();
        }
    };
}

const t = std.testing;

test {
    _ = qwen4;
    _ = @import("qwen4_generate.zig");
}

test "mlx_tf Qwen4 serve flags: defaults follow the native server and mlx_tf's listener" {
    var bad: []const u8 = "";
    const d = try Options.parse([]const u8, &.{}, &bad);
    try t.expectEqualStrings(qwen4.model_id, d.name);
    try t.expect(d.thinking and d.port == 8080 and d.context == 8192 and d.budget == null);
    const o = try Options.parse([]const u8, &.{ "--host", "localhost", "-p", "9000", "--max-context", "4096", "--no-thinking", "--budget-gib", "100", "--qwen4-tokenizer", "/tok" }, &bad);
    try t.expect(!o.thinking and o.port == 9000 and o.context == 4096 and o.budget.? == 100 << 30);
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

/// The standalone backend's surface with no device: it counts tokenizer and session work and stops there.
const Probe = struct {
    var tokenizer_reads: usize = 0;
    var opens: usize = 0;
    var switch_text: ?[]const u8 = null;
    /// The switch through the batched verify parser, as `processRefusal` reads it, from text the test sets.
    pub fn refusal() ?[]const u8 {
        return @import("batched_dflash2").env.refusalForRaw(switch_text);
    }
    pub const Problem = struct {
        len: usize = 0,
        pub fn name(_: *const Problem) []const u8 {
            return "";
        }
    };
    pub const Text = struct {
        pub fn tokenizerPath(_: std.mem.Allocator, _: std.Io, _: []const u8, _: ?[]const u8) ![]u8 {
            tokenizer_reads += 1;
            return error.ProbeStop;
        }
        pub fn open(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u8) !Text {
            return error.ProbeStop;
        }
        pub fn deinit(_: *Text) void {}
        pub fn completion(_: *const Text, _: std.mem.Allocator, _: []const u8) ![]u32 {
            return error.ProbeStop;
        }
        pub fn chatPrompt(_: *const Text, _: std.mem.Allocator, _: anytype, _: bool) ![]u32 {
            return error.ProbeStop;
        }
    };
    pub const Session = struct {
        pub fn open(_: std.mem.Allocator, _: std.Io, _: []const u8, _: anytype, _: *Problem) !*Session {
            opens += 1;
            return error.ProbeStop;
        }
        pub fn close(_: *Session) void {}
        pub fn healthy(_: *const Session) bool {
            return false;
        }
        pub fn name(_: *const Session) []const u8 {
            return "probe";
        }
        pub fn generate(_: *Session, _: []const u32, _: usize, _: *Problem, _: anytype) !struct { generated: u32, decode_ms: f64 } {
            return error.ProbeStop;
        }
    };
    pub fn generate(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u32, _: anytype, _: usize, _: *Problem, _: anytype) !void {
        opens += 1;
        return error.ProbeStop;
    }
};

test "the batched verify switch refuses mlx_tf Qwen4 serve and generate before tokenizer or session work" {
    const generate = @import("qwen4_generate.zig").runWith;
    defer Probe.switch_text = null;
    for ([_]?[]const u8{ "1", "", "on", null, "0" }) |raw| {
        Probe.switch_text = raw;
        const refused = raw != null and !std.mem.eql(u8, raw.?, "0");
        Probe.tokenizer_reads = 0;
        Probe.opens = 0;
        if (refused) {
            try t.expect(try Opened(Probe).open(t.allocator, t.io, "/missing-qwen4", &.{}) == null);
            try t.expectEqual(@as(u8, 2), try generate(Probe, t.allocator, t.io, "/missing-qwen4", &.{}));
        } else {
            try t.expectError(error.ProbeStop, Opened(Probe).open(t.allocator, t.io, "/missing-qwen4", &.{}));
            try t.expectError(error.ProbeStop, generate(Probe, t.allocator, t.io, "/missing-qwen4", &.{}));
        }
        try t.expectEqual(@as(usize, if (refused) 0 else 2), Probe.tokenizer_reads);
        try t.expectEqual(@as(usize, 0), Probe.opens);
    }
}

test "the batched verify switch is read from the process environment, with values every platform can hold" {
    const env = @import("sys").env;
    const switch_env = @import("batched_dflash2").env;
    defer _ = env.unsetenv(switch_env.env_name);
    // Windows' _putenv_s deletes a variable set to "", so a blank value is covered through `Probe` above
    for ([_]?[:0]const u8{ "1", "on", null, "0" }) |raw| {
        if (raw) |v| _ = env.setenv(switch_env.env_name, v, 1) else _ = env.unsetenv(switch_env.env_name);
        const want = switch_env.refusalForRaw(raw);
        try t.expectEqual(want == null, switch_env.processRefusal() == null);
        if (want) |why| try t.expectEqualStrings(why, switch_env.processRefusal().?);
    }
}
