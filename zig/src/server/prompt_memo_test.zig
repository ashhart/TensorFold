//! The prompt memo through the actual chat preparation: a memo request equals the full path's, every input keyed.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fixture = @import("control_tokens_fixture.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const chat = @import("chat.zig");
const openai = @import("openai.zig");
const Memo = @import("prompt_memo.zig").Memo;
const a = std.testing.allocator;
const t = std.testing;

const Fake = struct {
    fn engine() api.Engine {
        return .{ .ctx = undefined, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 1 << 20, .prefill_step = 4096, .prompt_cache = true, .cache_salt = true };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};
const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

/// The engine request's prompt fields a preparation gives, copied out of the request.
const Seen = struct {
    prompt: []const u32,
    history_len: u32,
    rewind_len: u32,
    user_end: u32,
    shared: []const u32,
    chunks: []const u32,
    starts: []const u32,
    spans: []const [2]u32,
    cache_key: []const u32,
    salted: bool,
};

fn prepare(srv: *Server, alloc: std.mem.Allocator, request: json.Value) !Seen {
    var cx: errors.Cx = .{ .a = alloc };
    const input = try openai.chatInput(srv, &cx, request);
    const p = try chat.prepare(srv, &cx, input, Never{});
    defer srv.release(p.preparing, p.request);
    const r = p.request;
    return .{
        .prompt = try alloc.dupe(u32, r.prompt),
        .history_len = r.history_len,
        .rewind_len = r.rewind_len,
        .user_end = r.user_end,
        .shared = try alloc.dupe(u32, r.shared_prefixes),
        .chunks = try alloc.dupe(u32, r.chunks),
        .starts = try alloc.dupe(u32, r.message_starts),
        .spans = try alloc.dupe([2]u32, r.decode_spans),
        .cache_key = try alloc.dupe(u32, r.cache_key),
        .salted = r.salted,
    };
}

/// A preparation, or null where the server refuses it (a template's own refusal, on either path alike).
fn attempt(srv: *Server, alloc: std.mem.Allocator, spec: Spec) !?Seen {
    return prepare(srv, alloc, try body(alloc, spec)) catch |e| switch (e) {
        error.Refused => null,
        else => e,
    };
}

/// The memo's answer equals the same server's full path (one salt secret); true where both prepared.
fn same(p: *const Pair, alloc: std.mem.Allocator, spec: Spec) !bool {
    p.memo.prompt_memo.enabled = false;
    const want = try attempt(p.memo, alloc, spec);
    p.memo.prompt_memo.enabled = true;
    const got = try attempt(p.memo, alloc, spec);
    try t.expectEqual(want == null, got == null);
    if (want) |w| try expectSame(w, got.?);
    return want != null;
}

fn expectSame(want: Seen, got: Seen) !void {
    try t.expectEqualSlices(u32, want.prompt, got.prompt);
    try t.expectEqual(want.history_len, got.history_len);
    try t.expectEqual(want.rewind_len, got.rewind_len);
    try t.expectEqual(want.user_end, got.user_end);
    try t.expectEqualSlices(u32, want.shared, got.shared);
    try t.expectEqualSlices(u32, want.chunks, got.chunks);
    try t.expectEqualSlices(u32, want.starts, got.starts);
    try t.expectEqualSlices([2]u32, want.spans, got.spans);
    try t.expectEqualSlices(u32, want.cache_key, got.cache_key);
    try t.expectEqual(want.salted, got.salted);
}

fn message(alloc: std.mem.Allocator, role: []const u8, content: []const u8) !json.Value {
    const out = try json.newObject(alloc);
    try out.put(alloc, "role", .{ .string = role });
    try out.put(alloc, "content", .{ .string = content });
    return .{ .object = out };
}

/// One chat body: a long document and a question, with each render-affecting input switchable.
const Spec = struct {
    system: ?[]const u8 = null,
    turns: usize = 0,
    reply: []const u8 = "Fixed reply.",
    question: []const u8 = "What does it say?",
    tools: bool = false,
    thinking: ?bool = null,
    effort: ?[]const u8 = null,
    salt: ?[]const u8 = null,
    document: usize = 6000,
};

fn body(alloc: std.mem.Allocator, s: Spec) !json.Value {
    var list: std.ArrayList(json.Value) = .empty;
    if (s.system) |text| try list.append(alloc, try message(alloc, "system", text));
    const document = try alloc.alloc(u8, s.document);
    for (document, 0..) |*c, i| c.* = "abcdefgh ."[i % 10];
    try list.append(alloc, try message(alloc, "user", document));
    for (0..s.turns) |_| {
        try list.append(alloc, try message(alloc, "assistant", s.reply));
        try list.append(alloc, try message(alloc, "user", "And then?"));
    }
    try list.append(alloc, try message(alloc, "user", s.question));
    const out = try json.newObject(alloc);
    try out.put(alloc, "messages", .{ .array = list.items });
    try out.put(alloc, "max_tokens", try json.intValue(alloc, 1));
    if (s.tools) {
        const tool = (try json.parse(alloc, "{\"type\":\"function\",\"function\":{\"name\":\"look\",\"description\":\"Looks.\",\"parameters\":{\"type\":\"object\",\"properties\":{}}}}")).ok;
        const tools = try alloc.alloc(json.Value, 1);
        tools[0] = tool;
        try out.put(alloc, "tools", .{ .array = tools });
    }
    if (s.thinking) |on| {
        const kwargs = try json.newObject(alloc);
        try kwargs.put(alloc, "enable_thinking", .{ .bool = on });
        try out.put(alloc, "chat_template_kwargs", .{ .object = kwargs });
    }
    if (s.effort) |e| try out.put(alloc, "reasoning_effort", .{ .string = e });
    if (s.salt) |salt| try out.put(alloc, "cache_salt", .{ .string = salt });
    return .{ .object = out };
}

const variants = [_]Spec{
    .{},
    .{ .document = 6001 },
    .{ .question = "What does it mean?" },
    .{ .system = "You are terse." },
    .{ .system = "You are kind." },
    .{ .turns = 1 },
    .{ .turns = 2 },
    .{ .turns = 2, .reply = "Edited reply." },
    .{ .tools = true },
    .{ .thinking = true },
    .{ .thinking = false },
    .{ .effort = "low" },
    .{ .effort = "high" },
    .{ .salt = "tenant-a" },
    .{ .salt = "tenant-b" },
};

const Pair = struct {
    files: fixture.Fixture,
    hf: *HfText,
    memo: *Server,
    fresh: *Server,

    fn init(alloc: std.mem.Allocator, index: usize, template: ?[]const u8) !Pair {
        var files = try fixture.Fixture.init(alloc, index);
        errdefer files.deinit();
        if (template) |text| try files.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = text });
        var problem: []const u8 = "";
        const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
        const memo = try Server.init(a, t.io, Fake.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
        const fresh = try Server.init(a, t.io, Fake.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false }, null);
        fresh.prompt_memo.enabled = false; // the full path, the reference every memo answer must equal
        return .{ .files = files, .hf = hf, .memo = memo, .fresh = fresh };
    }
    fn deinit(p: *Pair) void {
        p.memo.deinit();
        p.fresh.deinit();
        p.hf.deinit();
        p.files.deinit();
    }
};

test "prompt memo: a repeated long document is the full preparation's request; every changed input misses" {
    for ([_]usize{ 0, 1 }) |index| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const alloc = arena.allocator();
        var p = try Pair.init(alloc, index, null);
        defer p.deinit();
        var kept: usize = 0;
        for (variants) |spec| {
            const hits = p.memo.prompt_memo.hits;
            const prepared = try same(&p, alloc, spec);
            try t.expectEqual(hits, p.memo.prompt_memo.hits); // no earlier variant's result serves this one
            kept += @intFromBool(prepared); // a refusal is never kept
            try t.expectEqual(kept, p.memo.prompt_memo.stores);
            _ = try same(&p, alloc, spec);
            try t.expectEqual(hits + @intFromBool(prepared), p.memo.prompt_memo.hits);
        }
        try t.expect(kept >= variants.len - 1); // only an explicit thinking off a template cannot honor is refused
        try t.expectEqual(@as(usize, 0), p.fresh.prompt_memo.stores);
        try t.expect(p.memo.prompt_memo.held <= p.memo.prompt_memo.budget);
    }
}

test "prompt memo: equal hashes still compare every key byte" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var p = try Pair.init(alloc, 0, null);
    defer p.deinit();
    p.memo.prompt_memo.hash = struct {
        fn same(_: []const u8) u64 {
            return 7;
        }
    }.same;
    var kept: usize = 0;
    for (variants) |spec| kept += @intFromBool(try same(&p, alloc, spec));
    try t.expectEqual(@as(usize, 0), p.memo.prompt_memo.hits);
    for (variants) |spec| _ = try same(&p, alloc, spec);
    try t.expectEqual(kept, p.memo.prompt_memo.hits);
}

test "prompt memo: a replaced template or tokenizer never takes the old model's result" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var p = try Pair.init(alloc, 0, null);
    defer p.deinit();
    var other = try Pair.init(alloc, 1, null);
    defer other.deinit();
    const spec: Spec = .{ .system = "You are terse." };
    _ = try prepare(p.memo, alloc, try body(alloc, spec));
    const own = p.memo.text;
    defer p.memo.text = own;
    p.memo.text = other.hf.text();
    const hits = p.memo.prompt_memo.hits;
    try expectSame(try prepare(other.fresh, alloc, try body(alloc, spec)), try prepare(p.memo, alloc, try body(alloc, spec)));
    try t.expectEqual(hits, p.memo.prompt_memo.hits);
}

test "prompt memo: a template that reads the clock always prepares in full" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const chatml = @embedFile("fixtures/control_tokens/chatml.jinja");
    const timed = try std.mem.concat(alloc, u8, &.{ "{%- if false %}{{ strftime_now('%Y') }}{% endif -%}\n", chatml });
    var p = try Pair.init(alloc, 0, timed);
    defer p.deinit();
    for (0..2) |_| try expectSame(try prepare(p.fresh, alloc, try body(alloc, .{})), try prepare(p.memo, alloc, try body(alloc, .{})));
    try t.expectEqual(@as(usize, 0), p.memo.prompt_memo.stores);
    try t.expectEqual(@as(usize, 0), p.memo.prompt_memo.hits);
}

test "prompt memo: eviction and an over-large result leave the full path's answers" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var p = try Pair.init(alloc, 0, null);
    defer p.deinit();
    p.memo.prompt_memo.most = 1;
    const first: Spec = .{};
    const second: Spec = .{ .system = "You are terse." };
    for ([_]Spec{ first, second, first }) |spec| try expectSame(try prepare(p.fresh, alloc, try body(alloc, spec)), try prepare(p.memo, alloc, try body(alloc, spec)));
    try t.expectEqual(@as(usize, 0), p.memo.prompt_memo.hits); // the second evicted the first
    try t.expectEqual(@as(usize, 1), p.memo.prompt_memo.entries.items.len);
    p.memo.prompt_memo.most = 8;
    p.memo.prompt_memo.budget = 1024; // a quarter of it holds no 6,000-character prompt
    const stores = p.memo.prompt_memo.stores;
    const why: Spec = .{ .question = "Why?" };
    for (0..2) |_| try expectSame(try prepare(p.fresh, alloc, try body(alloc, why)), try prepare(p.memo, alloc, try body(alloc, why)));
    try t.expectEqual(stores, p.memo.prompt_memo.stores);
}

test "prompt memo: a failed allocation keeps nothing and leaks nothing" {
    for (0..6) |fail_index| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const alloc = arena.allocator();
        var p = try Pair.init(alloc, 0, null);
        defer p.deinit();
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        p.memo.prompt_memo.gpa = failing.allocator();
        for ([_]Spec{ .{}, .{ .turns = 1 }, .{}, .{ .turns = 1 } }) |spec| try expectSame(try prepare(p.fresh, alloc, try body(alloc, spec)), try prepare(p.memo, alloc, try body(alloc, spec)));
        if (fail_index == 0) try t.expect(failing.has_induced_failure);
        p.memo.prompt_memo.deinit(); // its entries are the failing allocator's
        p.memo.prompt_memo = .{ .gpa = a };
    }
}

fn hammer(m: *Memo, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    for (0..400) |_| {
        var key: [8]u8 = undefined;
        std.mem.writeInt(u64, &key, r.uintLessThan(u64, 40), .little);
        if (m.get(t.io, arena.allocator(), &key) catch null) |hit| {
            std.debug.assert(std.mem.eql(u32, hit.ids, ids[0 .. key[0] + 1]));
        } else m.put(t.io, &key, .{ .ids = ids[0 .. key[0] + 1], .history_len = key[0] });
    }
}

test "prompt memo: concurrent requests keep it within its bounds" {
    var m: Memo = .{ .gpa = a, .budget = 8 << 10, .most = 16 };
    defer m.deinit();
    var threads: [4]std.Thread = undefined;
    for (&threads, 0..) |*th, i| th.* = try std.Thread.spawn(.{}, hammer, .{ &m, i + 1 });
    for (threads) |th| th.join();
    try t.expect(m.held <= m.budget and m.entries.items.len <= m.most);
    var sum: usize = 0;
    for (m.entries.items) |e| sum += e.key.len + (e.ids.len + e.starts.len) * 4;
    try t.expectEqual(m.held, sum);
}
