//! tool_grammar's auto grammars through a real libtfgrammar (zig build test-grammar-tools), a character a token.
const std = @import("std");
const sys = @import("sys");
const lanes = @import("lanes");
const json = @import("json");
const tokenizer = @import("tokenizer");
const built = @import("grammar_library");
const tool_grammar = @import("tool_grammar.zig");
const hy4 = @import("tool_grammar_hy4.zig");
const hy4_fx = @import("hy4_xgrammar_fixture.zig");
const offered = @import("tool_grammar_auto_test.zig").offered;

const ascii = blk: {
    var s: [95]u8 = undefined;
    for (&s, 0..) |*c, i| c.* = @intCast(0x20 + i);
    break :blk s;
};

/// Tokens across a structural tag's edges: text into a begin, the begin into JSON, JSON into the end, the end out.
const straddles = [_][]const u8{ "ng <wea", "ther>{\"ci", "ty\":\"Oslo\"}</wea", "ther> ok" };

/// The stop token, printable ASCII, blanks and DSML's fullwidth bar (a reply a character a token), then `straddles`.
const vocab = blk: {
    var v: [ascii.len + 4 + straddles.len][]const u8 = undefined;
    v[0] = "<eos>";
    for (v[1 .. ascii.len + 1], 0..) |*t, i| t.* = ascii[i..][0..1];
    v[ascii.len + 1] = "\n";
    v[ascii.len + 2] = "\t";
    v[ascii.len + 3] = "｜";
    for (v[ascii.len + 4 ..], straddles) |*t, s| t.* = s;
    break :blk v;
};
const words = (vocab.len + 31) / 32;

pub const Lib = struct {
    f: lanes.grammar.Library,
    h: *anyopaque,

    pub fn loadLibrary() !lanes.grammar.Library {
        var dl = try sys.DynLib.open(built.library);
        var f: lanes.grammar.Library = undefined;
        const info = @typeInfo(lanes.grammar.Library).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(f, name) = if (@typeInfo(T) == .optional) dl.lookup(@typeInfo(T).optional.child, "tfg_" ++ name) else dl.lookup(T, "tfg_" ++ name) orelse return error.MissingSymbol;
        }
        return f;
    }

    pub fn open(a: std.mem.Allocator) !Lib {
        const f = try loadLibrary();
        var text: std.ArrayList(u8) = .empty;
        try text.appendSlice(a, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
        for (vocab, 0..) |v, i| {
            if (i > 0) try text.append(a, ',');
            try text.print(a, "{f}:{d}", .{ std.json.fmt(v, .{}), i });
        }
        try text.appendSlice(a, "}},\"decoder\":{\"type\":\"Fuse\"}}");
        var err: [512]u8 = undefined;
        const stops = [_]i32{0};
        const h = f.open(text.items.ptr, text.items.len, vocab.len, &stops, 1, &err, err.len) orelse return error.GrammarSetup;
        return .{ .f = f, .h = h };
    }

    /// Whether the grammar takes `reply` a character a token and may then stop.
    pub fn admits(l: Lib, g: *anyopaque, reply: []const u8) !bool {
        const m = l.f.matcher(g) orelse return error.Matcher;
        defer l.f.matcher_free(m);
        var i: usize = 0;
        while (i < reply.len) {
            const n = try std.unicode.utf8ByteSequenceLength(reply[i]);
            if (!try l.step(m, reply[i..][0..n])) return false;
            i += n;
        }
        return l.mayStop(m);
    }

    /// Whether the grammar takes `tokens`, each a whole vocabulary entry, and may then stop.
    pub fn takes(l: Lib, g: *anyopaque, tokens: []const []const u8) !bool {
        const m = l.f.matcher(g) orelse return error.Matcher;
        defer l.f.matcher_free(m);
        for (tokens) |t| if (!try l.step(m, t)) return false;
        return l.mayStop(m);
    }

    pub fn step(l: Lib, m: *anyopaque, token: []const u8) !bool {
        const id = for (vocab[1..], 1..) |v, t| {
            if (std.mem.eql(u8, v, token)) break t;
        } else return error.NotInVocab;
        return switch (l.f.accept(m, @intCast(id))) {
            1 => true,
            0 => false,
            else => error.Accept,
        };
    }

    fn mayStop(l: Lib, m: *anyopaque) !bool {
        return (try l.mask(m))[0] & 1 != 0;
    }

    /// The tokens the grammar allows next, a bit each.
    pub fn mask(l: Lib, m: *anyopaque) ![words]u32 {
        var bits: [words]u32 = @splat(0);
        if (l.f.fill(m, @ptrCast(&bits), words) != 0) return error.Fill;
        return bits;
    }
};

const Case = struct { style: tool_grammar.Style, reply: []const u8, ok: bool, what: []const u8 };

fn dsml(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"" ++ name ++ "\">\n" ++ params ++ "</｜DSML｜invoke>\n</｜DSML｜function_calls>";
}

fn param(comptime key: []const u8, comptime string: bool, comptime v: []const u8) []const u8 {
    return "<｜DSML｜ parameter name=\"" ++ key ++ "\" string=\"" ++ (if (string) "true" else "false") ++ "\">" ++ v ++ "</｜DSML｜ parameter>\n";
}

fn hermes(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return "<tool_call>\n{\"name\": \"" ++ name ++ "\", \"arguments\": " ++ args ++ "}\n</tool_call>";
}

fn qwen(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "<tool_call>\n<function=" ++ name ++ ">\n" ++ params ++ "</function>\n</tool_call>";
}

fn qp(comptime key: []const u8, comptime v: []const u8) []const u8 {
    return "<parameter=" ++ key ++ ">\n" ++ v ++ "\n</parameter>\n";
}

const nested = "{\"a\":[1,{\"b\":null}]}";

const cases = [_]Case{
    .{ .style = .mistral, .ok = true, .what = "native lookup", .reply = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"hi\",\"n\":2}" },
    .{ .style = .mistral, .ok = false, .what = "native missing comma", .reply = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"hi\" \"n\":2}" },
    .{ .style = .mistral, .ok = true, .what = "canonical lookup", .reply = hermes("lookup", "{\"q\":\"hi\",\"n\":2}") },
    .{ .style = .mistral, .ok = false, .what = "canonical missing comma", .reply = hermes("lookup", "{\"q\":\"hi\" \"n\":2}") },
    .{ .style = .deepseek, .ok = true, .what = "now tz", .reply = dsml("now", param("tz", true, "UTC")) },
    .{ .style = .deepseek, .ok = true, .what = "now after text", .reply = "Let me check.\n\n" ++ dsml("now", param("tz", true, "UTC")) },
    .{ .style = .deepseek, .ok = true, .what = "now nested", .reply = dsml("now", param("tz", true, "UTC") ++ param("opts", false, nested)) },
    .{ .style = .deepseek, .ok = true, .what = "lookup valid", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", false, "2")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup n as text", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", true, "two")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup extra", .reply = dsml("lookup", param("q", true, "hi") ++ param("n", false, "2") ++ param("x", true, "1")) },
    .{ .style = .deepseek, .ok = false, .what = "lookup no n", .reply = dsml("lookup", param("q", true, "hi")) },
    .{ .style = .json, .ok = true, .what = "now tz", .reply = hermes("now", "{\"tz\": \"UTC\"}") },
    .{ .style = .json, .ok = true, .what = "now nested", .reply = hermes("now", "{\"tz\": \"UTC\", \"opts\": " ++ nested ++ "}") },
    .{ .style = .json, .ok = true, .what = "lookup valid", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": 2}") },
    .{ .style = .json, .ok = false, .what = "lookup n as text", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": \"two\"}") },
    .{ .style = .json, .ok = false, .what = "lookup extra", .reply = hermes("lookup", "{\"q\": \"hi\", \"n\": 2, \"x\": 1}") },
    .{ .style = .json, .ok = false, .what = "lookup no n", .reply = hermes("lookup", "{\"q\": \"hi\"}") },
    .{ .style = .xml, .ok = true, .what = "now tz", .reply = qwen("now", qp("tz", "UTC")) },
    .{ .style = .xml, .ok = true, .what = "now nested", .reply = qwen("now", qp("tz", "UTC") ++ qp("opts", nested)) },
    .{ .style = .xml, .ok = true, .what = "lookup valid", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "2")) },
    .{ .style = .xml, .ok = false, .what = "lookup n as text", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "two")) },
    .{ .style = .xml, .ok = false, .what = "lookup extra", .reply = qwen("lookup", qp("q", "hi") ++ qp("n", "2") ++ qp("x", "1")) },
    .{ .style = .xml, .ok = false, .what = "lookup no n", .reply = qwen("lookup", qp("q", "hi")) },
    .{ .style = .minimax, .ok = true, .what = "minimax valid", .reply = mm("lookup", mp("q", "hi") ++ mp("n", "2")) },
    .{ .style = .minimax, .ok = true, .what = "minimax after text", .reply = "Let me check.\n" ++ mm("lookup", mp("q", "hi") ++ mp("n", "2")) },
    .{ .style = .minimax, .ok = true, .what = "minimax free names", .reply = mm("now", mp("tz", "UTC") ++ mp("extra", "1")) },
    .{ .style = .minimax, .ok = false, .what = "minimax missing n", .reply = mm("lookup", mp("q", "hi")) },
    .{ .style = .mistral, .ok = true, .what = "mistral now tz", .reply = mistral("now", "{\"tz\": \"UTC\"}") },
    .{ .style = .mistral, .ok = true, .what = "mistral after text", .reply = "Let me check.\n" ++ mistral("lookup", "{\"q\": \"hi\", \"n\": 2}") },
    .{ .style = .mistral, .ok = true, .what = "mistral nested", .reply = mistral("now", "{\"tz\": \"UTC\", \"opts\": " ++ nested ++ "}") },
    .{ .style = .mistral, .ok = false, .what = "mistral n as text", .reply = mistral("lookup", "{\"q\": \"hi\", \"n\": \"two\"}") },
    .{ .style = .mistral, .ok = false, .what = "mistral extra", .reply = mistral("lookup", "{\"q\": \"hi\", \"n\": 2, \"x\": 1}") },
    .{ .style = .mistral, .ok = false, .what = "mistral no n", .reply = mistral("lookup", "{\"q\": \"hi\"}") },
};
fn mistral(comptime name: []const u8, comptime args: []const u8) []const u8 {
    return "[TOOL_CALLS]" ++ name ++ "[ARGS]" ++ args;
}
fn mm(comptime name: []const u8, comptime params: []const u8) []const u8 {
    return "]<]minimax[>[<tool_call>\n" ++ "]<]minimax[>[<invoke name=\"" ++ name ++ "\">" ++ params ++ "]<]minimax[>[</invoke>\n" ++ "]<]minimax[>[</tool_call>";
}

fn mp(comptime key: []const u8, comptime v: []const u8) []const u8 {
    return "]<]minimax[>[<" ++ key ++ ">" ++ v ++ "]<]minimax[>[</" ++ key ++ ">";
}

test "auto tools through xgrammar: non-strict now takes any object, strict lookup only its schema" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const tools = (try json.parse(a, offered)).ok.array;
    var wrong: usize = 0;
    for ([_]bool{ false, true }) |parallel| for (cases) |c| {
        const text = try tool_grammar.optional(a, c.style, tools, false, parallel);
        var err: [512]u8 = undefined;
        err[0] = 0;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse {
            std.debug.print("compile {s}: {s}\n", .{ @tagName(c.style), std.mem.sliceTo(&err, 0) });
            return error.Grammar;
        };
        defer l.f.free(g);
        const got = try l.admits(g, c.reply);
        if (got == c.ok) continue;
        std.debug.print("{s} {s} (parallel {}): want {}, got {}\n", .{ @tagName(c.style), c.what, parallel, c.ok, got });
        wrong += 1;
    };
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

/// One object of `count` optional string properties: xgrammar's compile time grows faster than the square of `count`.
fn optionalObject(a: std.mem.Allocator, count: usize) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    try text.appendSlice(a, "{\"type\":\"object\",\"properties\":{");
    for (0..count) |i| try text.print(a, "{s}\"p{d}\":{{\"type\":\"string\"}}", .{ if (i > 0) "," else "", i });
    try text.appendSlice(a, "}}");
    return text.items;
}

fn now() i64 {
    return std.Io.Clock.awake.now(std.testing.io).toMilliseconds();
}

const Schema = struct {
    l: Lib,
    text: []const u8,
    started: std.atomic.Value(bool) = .init(false),
    done: std.atomic.Value(bool) = .init(false),
    g: ?*anyopaque = null,
    err: [512]u8 = @splat(0),
    ms: i64 = 0,

    fn compile(s: *Schema) void {
        s.started.store(true, .release);
        const began = now();
        s.g = s.l.f.compile(s.l.h, @backingInt(lanes.grammar.Kind.json_schema), s.text.ptr, s.text.len, &s.err, s.err.len);
        s.ms = now() - began;
        s.done.store(true, .release);
    }
};

test "grammar compile through xgrammar: 8,000 optional properties are refused at the time limit, others compile meanwhile" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const json_schema = @backingInt(lanes.grammar.Kind.json_schema);
    var large: Schema = .{ .l = l, .text = try optionalObject(a, 8000) };
    try std.testing.expectEqual(@as(usize, 206_922), large.text.len);
    const thread = try std.Thread.spawn(.{}, Schema.compile, .{&large});
    const small_ok, const small_ms = blk: {
        while (!large.started.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
        const small = "{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}},\"required\":[\"x\"]}";
        var err: [512]u8 = @splat(0);
        const began = now();
        const g = l.f.compile(l.h, json_schema, small.ptr, small.len, &err, err.len);
        defer if (g) |done| l.f.free(done);
        break :blk .{ g != null, now() - began };
    };
    const meanwhile = !large.done.load(.acquire);
    thread.join();
    if (large.g) |g| l.f.free(g);
    try std.testing.expect(small_ok and meanwhile and small_ms < 1000);
    try std.testing.expect(large.g == null and large.ms < 3000);
    try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&large.err, 0), "2000 ms time limit") != null);
    // xgrammar cannot stop it: it runs on in its slot, and asking again joins it instead of compiling it twice
    const compiling = l.f.compiling orelse return error.MissingSymbol;
    try std.testing.expectEqual(@as(c_int, 1), compiling(l.h));
    var err: [512]u8 = @splat(0);
    const again = now();
    try std.testing.expect(l.f.compile(l.h, json_schema, large.text.ptr, large.text.len, &err, err.len) == null);
    try std.testing.expect(now() - again < 500 and std.mem.indexOf(u8, std.mem.sliceTo(&err, 0), "time limit") != null);
    try std.testing.expectEqual(@as(c_int, 1), compiling(l.h));
    const waited = now();
    while (compiling(l.h) != 0) {
        if (now() - waited > 600_000) return error.CompileNeverReturned;
        try std.Io.sleep(io, .fromMilliseconds(50), .awake);
    }
    // once it returns its slot is free, and xgrammar's cache serves the grammar it finished
    const cached = now();
    const g = l.f.compile(l.h, json_schema, large.text.ptr, large.text.len, &err, err.len) orelse return error.Grammar;
    defer l.f.free(g);
    try std.testing.expect(now() - cached < 1000);
    try std.testing.expect(try l.admits(g, "{}"));
}

test "Hy4-flash compiled libtfgrammar: real marker token IDs agree across whole and SSE responses" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tok_json = try hy4_fx.tokenizerJson(a);
    var tok = try tokenizer.parse(a, tok_json);
    defer tok.deinit();
    const f = try Lib.loadLibrary();
    var err: [512]u8 = @splat(0);
    const stops = [_]i32{0};
    const h = f.open(tok_json.ptr, tok_json.len, hy4_fx.vocab_len, &stops, 1, &err, err.len) orelse return error.GrammarSetup;
    defer f.close(h);
    var compiler: lanes.grammar.Compiler = .{ .f = f, .h = h, .words = hy4_fx.words };

    const tools_spec =
        \\[{"type":"function","function":{"name":"book_flight","strict":true,"parameters":{"type":"object","additionalProperties":false,"properties":{"from":{"type":"string"},"cabin":{"type":"string","enum":["economy","business","first"]},"count":{"type":"integer"},"tags":{"type":"array","items":{"type":"string"}}},"required":["from","cabin","count","tags"]}}},
        \\{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]
    ;
    const book_call = hy4.call_open ++ "book_flight" ++
        hy4.key_open ++ "from" ++ hy4.key_close ++ hy4.val_open ++ "SFO" ++ hy4.val_close ++
        hy4.key_open ++ "cabin" ++ hy4.key_close ++ hy4.val_open ++ "business" ++ hy4.val_close ++
        hy4.key_open ++ "count" ++ hy4.key_close ++ hy4.val_open ++ "2" ++ hy4.val_close ++
        hy4.key_open ++ "tags" ++ hy4.key_close ++ hy4.val_open ++ "[\"vip\"]" ++ hy4.val_close ++
        hy4.call_close;
    const weather_call = hy4.call_open ++ "get_weather" ++
        hy4.key_open ++ "city" ++ hy4.key_close ++ hy4.val_open ++ "Oslo" ++ hy4.val_close ++
        hy4.key_open ++ "days" ++ hy4.key_close ++ hy4.val_open ++ "3" ++ hy4.val_close ++
        hy4.call_close;
    const book_args = "{\"from\":\"SFO\",\"cabin\":\"business\",\"count\":2,\"tags\":[\"vip\"]}";
    const weather_args = "{\"city\":\"Oslo\",\"days\":3}";
    const bad_enum = hy4.calls_open ++ hy4.call_open ++ "book_flight" ++
        hy4.key_open ++ "from" ++ hy4.key_close ++ hy4.val_open ++ "SFO" ++ hy4.val_close ++
        hy4.key_open ++ "cabin" ++ hy4.key_close ++ hy4.val_open ++ "coach" ++ hy4.val_close ++
        hy4.key_open ++ "count" ++ hy4.key_close ++ hy4.val_open ++ "2" ++ hy4.val_close ++
        hy4.key_open ++ "tags" ++ hy4.key_close ++ hy4.val_open ++ "[\"vip\"]" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;
    const bad_int = hy4.calls_open ++ hy4.call_open ++ "book_flight" ++
        hy4.key_open ++ "from" ++ hy4.key_close ++ hy4.val_open ++ "SFO" ++ hy4.val_close ++
        hy4.key_open ++ "cabin" ++ hy4.key_close ++ hy4.val_open ++ "business" ++ hy4.val_close ++
        hy4.key_open ++ "count" ++ hy4.key_close ++ hy4.val_open ++ "two" ++ hy4.val_close ++
        hy4.key_open ++ "tags" ++ hy4.key_close ++ hy4.val_open ++ "[\"vip\"]" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;
    const missing_req = hy4.calls_open ++ hy4.call_open ++ "book_flight" ++
        hy4.key_open ++ "from" ++ hy4.key_close ++ hy4.val_open ++ "SFO" ++ hy4.val_close ++
        hy4.key_open ++ "cabin" ++ hy4.key_close ++ hy4.val_open ++ "business" ++ hy4.val_close ++
        hy4.key_open ++ "tags" ++ hy4.key_close ++ hy4.val_open ++ "[\"vip\"]" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;
    const extra_prop = hy4.calls_open ++ hy4.call_open ++ "book_flight" ++
        hy4.key_open ++ "from" ++ hy4.key_close ++ hy4.val_open ++ "SFO" ++ hy4.val_close ++
        hy4.key_open ++ "cabin" ++ hy4.key_close ++ hy4.val_open ++ "business" ++ hy4.val_close ++
        hy4.key_open ++ "count" ++ hy4.key_close ++ hy4.val_open ++ "2" ++ hy4.val_close ++
        hy4.key_open ++ "tags" ++ hy4.key_close ++ hy4.val_open ++ "[\"vip\"]" ++ hy4.val_close ++
        hy4.key_open ++ "extra" ++ hy4.key_close ++ hy4.val_open ++ "1" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;
    const two_calls = hy4.calls_open ++ book_call ++ weather_call ++ hy4.calls_close;

    // 1. Named tool_choice: single call to book_flight; rejects other tools and parallel second calls.
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ tools_spec ++ ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"book_flight\"}}}",
        hy4.calls_open ++ book_call ++ hy4.calls_close,
        &.{ hy4.calls_open ++ weather_call ++ hy4.calls_close, two_calls, bad_enum, bad_int, missing_req, extra_prop },
        true,
        "tool_calls",
        "",
        &.{.{ .name = "book_flight", .args = book_args }},
    );

    // 2. Required tool_choice (parallel_tool_calls: false): rejects prose and second calls.
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ tools_spec ++ ",\"tool_choice\":\"required\",\"parallel_tool_calls\":false}",
        hy4.calls_open ++ weather_call ++ hy4.calls_close,
        &.{ "No tool needed.", two_calls, bad_int },
        true,
        "tool_calls",
        "",
        &.{.{ .name = "get_weather", .args = weather_args }},
    );

    // 3. Strict auto (parallel_tool_calls: false): plain prose, strict call, and non-strict call.
    const auto_single = "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ tools_spec ++ ",\"tool_choice\":\"auto\",\"parallel_tool_calls\":false}";
    try hy4_fx.expectParity(a, &compiler, &tok, auto_single, "No tool needed.", &.{ bad_enum, bad_int, missing_req, extra_prop, two_calls }, true, "stop", "No tool needed.", &.{});
    try hy4_fx.expectParity(a, &compiler, &tok, auto_single, "Checking.\n" ++ hy4.calls_open ++ book_call ++ hy4.calls_close, &.{ bad_enum, bad_int, missing_req, extra_prop, two_calls }, true, "tool_calls", "Checking.", &.{.{ .name = "book_flight", .args = book_args }});
    try hy4_fx.expectParity(a, &compiler, &tok, auto_single, hy4.calls_open ++ weather_call ++ hy4.calls_close, &.{two_calls}, true, "tool_calls", "", &.{.{ .name = "get_weather", .args = weather_args }});

    // 4. Parallel calls under both required and strict auto.
    const want_both = [_]hy4_fx.WantCall{ .{ .name = "book_flight", .args = book_args }, .{ .name = "get_weather", .args = weather_args } };
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ tools_spec ++ ",\"tool_choice\":\"required\",\"parallel_tool_calls\":true}",
        two_calls,
        &.{ "Plain prose", bad_enum },
        true,
        "tool_calls",
        "",
        &want_both,
    );
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ tools_spec ++ ",\"tool_choice\":\"auto\",\"parallel_tool_calls\":true}",
        "Running both.\n" ++ two_calls,
        &.{ bad_int, missing_req },
        true,
        "tool_calls",
        "Running both.",
        &want_both,
    );

    // 5. Fallback parity: property "count " falls back to canonical JSON and keeps exact key + integer type.
    const padded_req = "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"tally\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"count \":{\"type\":\"integer\"}},\"required\":[\"count \"]}}}],\"tool_choice\":\"required\"}";
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        padded_req,
        "<tool_call>{\"name\":\"tally\",\"arguments\":{\"count \":42}}</tool_call>",
        &.{"<tool_call>{\"name\":\"tally\",\"arguments\":{\"count\":42}}</tool_call>"},
        false,
        "tool_calls",
        "",
        &.{.{ .name = "tally", .args = "{\"count \":42}" }},
    );

    // 6. Case-colliding offered tools fall back to canonical JSON; named Count alone stays native.
    const colliding_tools = "[{\"type\":\"function\",\"function\":{\"name\":\"Count\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}}},{\"type\":\"function\",\"function\":{\"name\":\"count\",\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{\"n\":{\"type\":\"string\"}},\"required\":[\"n\"]}}}]";
    const native_count_call = hy4.calls_open ++ hy4.call_open ++ "Count" ++ hy4.key_open ++ "n" ++ hy4.key_close ++ hy4.val_open ++ "7" ++ hy4.val_close ++ hy4.call_close ++ hy4.calls_close;
    const colliding_req = "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ colliding_tools ++ ",\"tool_choice\":\"required\"}";
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        colliding_req,
        "<tool_call>{\"name\":\"Count\",\"arguments\":{\"n\":7}}</tool_call>",
        &.{ native_count_call, "<tool_call>{\"name\":\"Count\",\"arguments\":{\"n\":\"7\"}}</tool_call>" },
        false,
        "tool_calls",
        "",
        &.{.{ .name = "count", .args = "{\"n\":7}" }},
    );
    const named_count_req = "{\"model\":\"hy4-flash\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":256,\"tools\":" ++ colliding_tools ++ ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"Count\"}}}";
    try hy4_fx.expectParity(
        a,
        &compiler,
        &tok,
        named_count_req,
        native_count_call,
        &.{hy4.calls_open ++ hy4.call_open ++ "Count" ++ hy4.key_open ++ "n" ++ hy4.key_close ++ hy4.val_open ++ "seven" ++ hy4.val_close ++ hy4.call_close ++ hy4.calls_close},
        true,
        "tool_calls",
        "",
        &.{.{ .name = "Count", .args = "{\"n\":7}" }},
    );
}

test "xgrammar: XML string parameters with minLength, maxLength, or unknown format stay bounded by their closing tag" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const prop_schemas = [_][]const u8{
        "{\"type\":\"string\"}",
        "{\"type\":\"string\",\"minLength\":1}",
        "{\"type\":\"string\",\"maxLength\":200}",
        "{\"type\":\"string\",\"format\":\"custom-id\"}",
        "{\"anyOf\":[{\"type\":\"string\",\"minLength\":1},{\"type\":\"null\"}]}",
    };
    const xml_cases = [_]struct { style: tool_grammar.Style, ok: []const u8, past: []const u8 }{
        .{ .style = .deepseek, .ok = dsml("f", param("x", true, "a<b")), .past = comptime dsml("f", param("x", true, "a")) ++ " extra" },
        .{ .style = .xml, .ok = "<tool_call>\n<function=f>\n<parameter=x>\na<b\n</parameter>\n</function>\n</tool_call>", .past = "<tool_call>\n<function=f>\n<parameter=x>\na\n</parameter>\n</function>\n</tool_call> extra" },
        .{ .style = .glm, .ok = "<tool_call>f<arg_key>x</arg_key><arg_value>a<b</arg_value></tool_call>", .past = "<tool_call>f<arg_key>x</arg_key><arg_value>a</arg_value></tool_call> extra" },
    };
    for (xml_cases) |c| for (prop_schemas) |ps| {
        const raw = try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":\"f\",\"strict\":true,\"parameters\":{{\"type\":\"object\",\"properties\":{{\"x\":{s}}},\"required\":[\"x\"]}}}}}}]", .{ps});
        const tools = (try json.parse(a, raw)).ok.array;
        const text = try tool_grammar.build(a, c.style, tools, false);
        var err: [512]u8 = undefined;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse return error.Compile;
        defer l.f.free(g);
        try std.testing.expect(try l.admits(g, c.ok));
        try std.testing.expect(!try l.admits(g, c.past));
    };
}

test "xgrammar: auto tools alongside response_format admit both tool calls and formatted JSON while rejecting prose" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const tools = (try json.parse(a, offered)).ok.array;
    const specs = [_]@import("grammar.zig").Spec{
        .{ .kind = .json },
        .{ .kind = .json_schema, .text = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"],\"additionalProperties\":false}" },
    };
    const call_xml = "<tool_call>\n<function=lookup>\n<parameter=q>hi</parameter>\n<parameter=n>2</parameter>\n</function>\n</tool_call>";
    const two_calls_xml = call_xml ++ "\n" ++ call_xml;
    const good_json = "{\"ok\":true}";
    for (specs) |sp| {
        const text = try tool_grammar.buildWithFormat(a, .xml, tools, false, true, sp);
        var err: [512]u8 = undefined;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse return error.Compile;
        defer l.f.free(g);
        try std.testing.expect(try l.admits(g, call_xml));
        try std.testing.expect(try l.admits(g, two_calls_xml));
        try std.testing.expect(try l.admits(g, good_json));
        try std.testing.expect(!try l.admits(g, "plain prose answer"));
        if (sp.kind == .json_schema) try std.testing.expect(!try l.admits(g, "{\"bad\":1}"));
    }
    const single = try tool_grammar.buildWithFormat(a, .xml, tools, false, false, specs[0]);
    var err: [512]u8 = undefined;
    const gs = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), single.ptr, single.len, &err, err.len) orelse return error.Compile;
    defer l.f.free(gs);
    try std.testing.expect(try l.admits(gs, call_xml));
    try std.testing.expect(!try l.admits(gs, two_calls_xml));
    try std.testing.expect(try l.admits(gs, good_json));
}

test "xgrammar: loose MiniMax and ATEM calls stay one call in single-call mode, and loose ATEM calls skip schema parameters" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = try Lib.open(a);
    defer l.f.close(l.h);
    const json_spec: @import("grammar.zig").Spec = .{ .kind = .json };
    const inv = "]<]minimax[>[<invoke name=\"now\">" ++ comptime mp("tz", "UTC") ++ "]<]minimax[>[</invoke>\n";
    const block = "]<]minimax[>[<tool_call>\n";
    const shut = "]<]minimax[>[</tool_call>";
    const tools = (try json.parse(a, offered)).ok.array;
    for ([_]bool{ false, true }) |parallel| {
        const text = try tool_grammar.buildWithFormat(a, .minimax, tools, false, parallel, json_spec);
        var err: [512]u8 = undefined;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse return error.Compile;
        defer l.f.free(g);
        try std.testing.expect(try l.admits(g, block ++ inv ++ shut));
        try std.testing.expectEqual(parallel, try l.admits(g, block ++ inv ++ inv ++ shut));
        try std.testing.expect(try l.admits(g, "{\"ok\":true}"));
    }
    const atem = @import("tool_grammar_atem.zig");
    const mixed = (try json.parse(a, "[{\"name\":\"clock\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}},{\"name\":\"now\",\"parameters\":{\"type\":\"object\",\"properties\":{\"tz\":{\"type\":\"string\"}},\"required\":[\"tz\"],\"additionalProperties\":true}}]")).ok.array;
    const loose = " to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n<atem:parameter name=\"extra\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    const doubled = " to=now<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n<atem:invoke name=\"now\">\n</atem:invoke>\n</atem:function_calls>";
    const clock = " to=clock<|message|><atem:function_calls>\n<atem:invoke name=\"clock\">\n</atem:invoke>\n</atem:function_calls>";
    const specs = [_]@import("grammar.zig").Spec{ json_spec, .{ .kind = .structural_tag, .text = "{\"type\":\"structural_tag\",\"format\":{\"type\":\"const_string\",\"value\":\"done\"}}" } };
    const answers = [_][]const u8{ " to=user<|message|>{}", " to=user<|message|>done" };
    for (specs, answers) |sp, answer| for ([_]bool{ false, true }) |parallel| {
        const calls = try json.stringify(a, (try atem.callsFormat(a, mixed, false, parallel)).?, .{ .ascii = false, .compact = true });
        const text = (try @import("recipient_grammar.zig").wrappedWithCalls(a, sp, calls, .header, false)).?;
        var err: [512]u8 = undefined;
        const g = l.f.compile(l.h, @backingInt(lanes.grammar.Kind.structural_tag), text.ptr, text.len, &err, err.len) orelse return error.Compile;
        defer l.f.free(g);
        try std.testing.expect(try l.admits(g, loose));
        try std.testing.expect(try l.admits(g, clock));
        try std.testing.expect(!try l.admits(g, doubled));
        try std.testing.expectEqual(parallel, try l.admits(g, clock ++ "<|eom|><|start|>assistant" ++ loose));
        try std.testing.expect(try l.admits(g, answer));
        try std.testing.expect(!try l.admits(g, "plain prose"));
    };
}

test {
    _ = @import("recipient_grammar_xgrammar_test.zig");
    _ = @import("structural_tag_xgrammar_test.zig");
}
