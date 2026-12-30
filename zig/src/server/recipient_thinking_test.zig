//! Thinking budget, loop guard and reserve on recipient replies, their tokens through a real lane stream.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const errors = @import("errors.zig");
const harness = @import("recipient_reply_test.zig");
const openai = @import("openai.zig");
const Config = @import("server_config.zig").Config;
const Conn = @import("http_conn.zig").Conn;
const Server = @import("server.zig").Server;
const Allocator = std.mem.Allocator;
const Text = harness.Text;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

const self = " to=self<|message|>";
const user = " to=user<|message|>";
const tool = " to=get_weather<|message|>";
const close = "<|eom|><|start|>assistant";
const sky = user ++ "Blue sky.<|eot|>";
const atem = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris" ++
    "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
const to_self: Text = .{ .prompt = "prompt<|start|>assistant" ++ self };
const to_user: Text = .{ .prompt = "prompt<|start|>assistant" ++ user };

const messages = "\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]";
const chat = "{" ++ messages ++ ",\"max_tokens\":4096";
const budget = ",\"thinking_budget\":5";
const city = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}";
const weather = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," ++
    "\"parameters\":" ++ city ++ "}}]";

/// Unlike letters, no run of them a loop; then the shortest runs of one letter each phase's guard fires on.
const varied = blk: {
    var out: [300]u8 = undefined;
    for (&out, 0..) |*b, i| b.* = 'a' + (i * i * 7 + i * 3) % 23;
    break :blk out;
};
const thought_loop: []const u8 = varied[0..80] ++ @as([lanes.stream.loop_min_run + 1]u8, @splat('x'));
const answer_loop: []const u8 = varied[0..80] ++ @as([lanes.stream.answer_short_min_run + 1]u8, @splat('x'));
const passage = 20; // the period of a longer loop, which fires once this many tokens repeat a first copy
const passage_loop: []const u8 = varied[0..80] ++ blk: {
    var out: [passage + lanes.stream.answer_long_min_repeat]u8 = undefined;
    @setEvalBranchQuota(4 * out.len);
    for (&out, 0..) |*b, i| b.* = 'A' + i % passage;
    break :blk out;
};

/// A lane engine whose model writes `reply`: it keeps the request's thinking limits and the tokens the lane sent.
const Lane = struct {
    a: Allocator,
    reply: []const u32,
    stride: usize,
    client: api.Sink = undefined,
    asked: api.Request = undefined,
    sent: std.ArrayList(u32) = .empty,
    reason: api.Reason = .failed,
    period: ?u32 = null,

    const vtable: api.Engine.VTable = .{
        .info = info,
        .submit = submit,
        .cancel = cancel,
        .status = status,
        .memory = memory,
    };

    fn engine(l: *Lane) api.Engine {
        return .{ .ctx = l, .vtable = &vtable };
    }
    fn info(_: *anyopaque) api.Info {
        return api.Info.ofLanes(.{ .context_window = 1 << 16, .structures = true });
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const l: *Lane = @ptrCast(@alignCast(ctx));
        l.client = sink;
        l.asked = request.*;
        l.asked.think_close = l.a.dupe(u32, request.think_close) catch return error.Busy;
        l.asked.think_prefix = l.a.dupe(u32, request.think_prefix) catch return error.Busy;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        const script = @import("inkling2_lane_script.zig");
        script.submit(l.a, id, request, .{ .ctx = l, .event = event }, l.reply, l.stride) catch return error.Busy;
    }
    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const l: *Lane = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .tokens => |t| l.sent.appendSlice(l.a, t) catch @panic("out of memory"),
            .finished => |f| {
                l.reason = f.reason;
                l.period = f.stats.loop_period;
            },
            else => {},
        }
        l.client.event(l.client.ctx, id, e);
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Limits = struct {
    budget: i64 = 0,
    guard: bool = false,
    stop: bool = false,
    reserve: i64 = 0,
    tools: bool = false,
};

const Got = struct {
    shown: harness.Shown,
    asked: api.Request,
    sent: []const u8,
    reason: api.Reason,
    period: ?u32,

    /// The request reached the engine with no thinking limit but `guard`.
    fn expectBare(g: *const Got, guard: bool) !void {
        try expectEqual(@as(u32, 0), g.asked.think_budget);
        try expectEqual(@as(usize, 0), g.asked.think_close.len + g.asked.think_prefix.len);
        try expectEqual(@as(?u32, null), g.asked.think_end);
        try expectEqual(@as(u32, 0), g.asked.answer_max);
        try expectEqual(guard, g.asked.loop_guard);
    }
};

/// `body` sent to a thinking server under `limits` whose model writes `reply`, `stride` tokens a round.
fn send(a: Allocator, settings: Text, limits: Limits, reply: []const u8, stride: usize, body: json.Value) !Got {
    const fake = lanes.grammar_fake;
    const old = fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = fake.compiler();
    var text = settings;
    var lane: Lane = .{ .a = a, .reply = try text.tokens(a, reply), .stride = stride };
    const config: Config = .{
        .served_name = "test-model",
        .model_ids = &.{"test-model"},
        .enable_thinking = true,
        .use_drafts = false,
        .thinking_budget = limits.budget,
        .thinking_reserve = limits.reserve,
        .loop_guard = limits.guard,
        .loop_stop = limits.stop,
        .tool_think_close = limits.tools,
    };
    const srv = try Server.init(std.testing.allocator, std.testing.io, lane.engine(), text.text(), config, null);
    defer srv.deinit();
    srv.grammars = &compiler;
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var shown: harness.Shown = .{};
    errdefer shown.deinit();
    openai.run(srv, a, shown.out(), .{ .conn = &conn }, true, body);
    const sent = try text.text().decode(a, lane.sent.items);
    return .{ .shown = shown, .asked = lane.asked, .sent = sent, .reason = lane.reason, .period = lane.period };
}

const Case = struct {
    text: Text = .{},
    limits: Limits = .{},
    extra: []const u8 = "",
    body: ?json.Value = null, // the whole body instead of `chat` and `extra`
    reply: []const u8, // what the model writes; a budget's cut drops one of its tokens
    sent: ?[]const u8 = null, // null: the lane sends `reply` as it is
    reasoning: []const u8 = "",
    reasoning_tokens: ?i64 = null, // defaults to one token per byte in this fixture
    content: []const u8 = "",
    call: bool = false,
    reason: api.Reason = .stop,
    period: ?u32 = null,
};

/// `c` whole and streamed, at several round widths: the same tokens and the same reply; the last run's request.
fn check(a: Allocator, c: Case) !Got {
    var last: Got = undefined;
    for ([_]bool{ false, true }) |stream| for ([_]usize{ 1, 2, 7, 13, 4096 }) |stride| {
        const body = c.body orelse (try json.parse(a, try std.mem.concat(a, u8, &.{ chat, c.extra, "}" }))).ok;
        try body.object.put(a, "stream", .{ .bool = stream });
        last = try send(a, c.text, c.limits, c.reply, stride, body);
        defer last.shown.deinit();
        try expectEqualStrings(c.sent orelse c.reply, last.sent);
        try expectEqualStrings(c.reasoning, last.shown.reasoning.items);
        try expectEqual(c.reasoning_tokens orelse @as(i64, @intCast(c.reasoning.len)), last.shown.reasoning_tokens);
        try expectEqualStrings(c.content, last.shown.content.items);
        try expectEqual(@as(usize, @intFromBool(c.call)), last.shown.calls);
        if (c.call) {
            const args = (try json.parse(a, last.shown.arguments.items)).ok;
            try expectEqualStrings("Paris", args.strField("city").?);
        }
        try expectEqual(c.reason, last.reason);
        try expectEqual(c.period, last.period);
    };
    return last;
}

test "recipient replies: a thinking budget ends the thought, and the model answers or calls after it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bounded = self ++ "abcd" ++ close;
    const answered: Case = .{
        .reply = self ++ "abcde" ++ sky,
        .sent = bounded ++ sky,
        .reasoning = "abcd",
        .content = "Blue sky.",
    };
    var called = answered;
    called.reply = self ++ "abcde" ++ tool ++ atem ++ "<|eot|>";
    called.sent = bounded ++ tool ++ atem ++ "<|eot|>";
    called.content = "";
    called.call = true;
    const anthropic = chat ++ ",\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":5}";
    for ([_]Case{ answered, called }) |want| {
        const tools = if (want.call) weather else "";
        var c = want;
        c.extra = try std.mem.concat(a, u8, &.{ budget, tools });
        const got = try check(a, c);
        try expectEqual(@as(u32, 5), got.asked.think_budget);
        try expectEqualStrings(self, try (@constCast(&Text{})).text().decode(a, got.asked.think_prefix));
        c.extra = tools;
        c.limits.budget = 5;
        _ = try check(a, c);
        c.limits = .{};
        const offer = ",\"tools\":[{\"name\":\"get_weather\",\"input_schema\":" ++ city ++ "}]";
        const offered = if (want.call) offer else "";
        var cx: errors.Cx = .{ .a = a };
        const raw = (try json.parse(a, try std.mem.concat(a, u8, &.{ anthropic, offered, "}" }))).ok;
        c.body = try @import("anthropic_translate.zig").translate(&cx, raw, false);
        try expectEqual(@as(u32, 5), (try check(a, c)).asked.think_budget);
    }
}

test "recipient replies: count only generated self bodies before trimming and joining them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const named = harness.muse_markers ++ [_][]const u8{"plan"};
    _ = try check(arena.allocator(), .{
        .text = .{ .named = &named },
        .extra = ",\"stream_options\":{\"include_usage\":true}",
        .reply = self ++ "plan " ++ close ++ self ++ "abc" ++ close ++ sky,
        .reasoning = "plan\n\nabc",
        .reasoning_tokens = 5,
        .content = "Blue sky.",
    });
}

test "recipient replies: ordinary thinking still counts through the close token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    _ = try check(arena.allocator(), .{
        .text = .{ .named = &.{ "<think>", "</think>", "<unused>", "<|eot|>" } },
        .reply = "ab</think>ok<|eot|>",
        .reasoning = "ab",
        .reasoning_tokens = 3,
        .content = "ok",
    });
}

test "recipient replies: a thought that ends within its budget leaves a long answer alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const reply = self ++ "ab" ++ close ++ user ++ varied ++ "<|eot|>";
    _ = try check(arena.allocator(), .{ .extra = budget, .reply = reply, .reasoning = "ab", .content = &varied });
}

test "recipient replies: a reply that skips its thought is never cut by the thinking budget" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ budget, ",\"thinking_budget\":1" }) |field| {
        for ([_][]const u8{ user, "<|message|>", " to=commentary<|message|>" }) |header| {
            const reply = try std.mem.concat(a, u8, &.{ header, &varied, "<|eot|>" });
            _ = try check(a, .{ .extra = field, .reply = reply, .content = &varied });
        }
        const extra = try std.mem.concat(a, u8, &.{ field, weather });
        _ = try check(a, .{ .extra = extra, .reply = tool ++ atem ++ "<|eot|>", .call = true });
    }
}

test "recipient replies: a thought the prompt opened is bounded from its first token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try check(a, .{
        .text = to_self,
        .extra = budget,
        .reply = "abcde" ++ sky,
        .sent = "abcd" ++ close ++ sky,
        .reasoning = "abcd",
        .content = "Blue sky.",
    });
    try expectEqual(@as(usize, 0), got.asked.think_prefix.len);
    _ = try check(a, .{
        .text = to_self,
        .limits = .{ .guard = true },
        .reply = thought_loop ++ sky,
        .sent = thought_loop ++ close ++ sky,
        .reasoning = thought_loop,
        .content = "Blue sky.",
        .period = 1,
    });
}

test "recipient replies: an answer the prompt opened keeps the loop guard alone, thinking on or off" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ budget, budget ++ ",\"reasoning_effort\":\"none\"" }) |extra| {
        const limits: Limits = .{ .guard = true, .reserve = 50 };
        const whole = varied ++ "<|eot|>";
        const long = try check(a, .{
            .text = to_user,
            .limits = limits,
            .extra = extra,
            .reply = whole,
            .content = &varied,
        });
        try long.expectBare(true);
        const off = try check(a, .{ .text = to_user, .extra = extra, .reply = whole, .content = &varied });
        try off.expectBare(false);
        for ([_][]const u8{ answer_loop, passage_loop }, [_]u32{ 1, passage }) |loop, period| {
            const reply = try std.mem.concat(a, u8, &.{ loop, "Never.<|eot|>" });
            _ = try check(a, .{
                .text = to_user,
                .limits = limits,
                .extra = extra,
                .reply = reply,
                .sent = loop,
                .content = loop,
                .period = period,
            });
        }
    }
    // with thinking off, a header prompt has no limit, as on every other model
    const none = try check(a, .{
        .limits = .{ .guard = true, .budget = 5 },
        .extra = ",\"reasoning_effort\":\"none\"",
        .reply = sky,
        .content = "Blue sky.",
    });
    try none.expectBare(false);
}

test "recipient replies: a loop in the thought is closed and answered, or ends the reply under --loop-guard-stop" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const looped: Case = .{
        .limits = .{ .guard = true },
        .reply = self ++ thought_loop ++ sky,
        .sent = self ++ thought_loop ++ close ++ sky,
        .reasoning = thought_loop,
        .content = "Blue sky.",
        .period = 1,
    };
    _ = try check(a, looped);
    var stopped = looped;
    stopped.limits.stop = true;
    stopped.sent = self ++ thought_loop;
    stopped.content = "";
    try expect((try check(a, stopped)).asked.loop_stop);
}

test "recipient replies: a loop in the answer ends the reply, after a thought or with none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ self ++ "Hm." ++ close ++ user, user }, [_][]const u8{ "Hm.", "" }) |lead, reasoning| {
        for ([_][]const u8{ answer_loop, passage_loop }, [_]u32{ 1, passage }) |loop, period| {
            const sent = try std.mem.concat(a, u8, &.{ lead, loop });
            _ = try check(a, .{
                .limits = .{ .guard = true, .budget = 40 },
                .reply = try std.mem.concat(a, u8, &.{ sent, "Never.<|eot|>" }),
                .sent = sent,
                .reasoning = reasoning,
                .content = loop,
                .period = period,
            });
        }
    }
}

test "recipient replies: the thinking reserve leaves max_tokens to the answer, after a thought or with none" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const start = "{" ++ messages ++ ",\"max_tokens\":60}";
    for ([_][]const u8{ self ++ "Hm.<|eom|>", "" }, [_][]const u8{ "Hm.", "" }) |thought, reasoning| {
        const header = if (thought.len > 0) "<|start|>assistant" ++ user else user;
        const answer = varied[0 .. 60 - (try (Text{}).tokens(a, header)).len];
        const got = try check(a, .{
            .limits = .{ .reserve = 100 },
            .body = (try json.parse(a, start)).ok,
            .reply = try std.mem.concat(a, u8, &.{ thought, header, &varied }),
            .sent = try std.mem.concat(a, u8, &.{ thought, header, answer }),
            .reasoning = reasoning,
            .content = answer,
            .reason = .length,
        });
        try expectEqual(@as(u32, 160), got.asked.max_tokens);
        try expectEqual(@as(u32, 60), got.asked.answer_max);
    }
}

test "recipient replies: no limit forces a close where `<|eom|>` ends the reply" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const all: Limits = .{ .guard = true, .budget = 5, .reserve = 50 };
    const ends: Text = .{ .eom_ends = true };
    const only = "abcdefgh"; // a reply that ends inside its thought is also its answer
    const thought = try check(a, .{
        .text = ends,
        .limits = all,
        .reply = self ++ only ++ "<|eom|>",
        .reasoning = only,
        .content = only,
    });
    try thought.expectBare(false);
    const answered = user ++ varied ++ "<|eot|>";
    const answer = try check(a, .{ .text = ends, .limits = all, .reply = answered, .content = &varied });
    try answer.expectBare(false);
}

test "recipient replies: a request under a grammar takes no thinking limit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\"," ++
        "\"schema\":{\"type\":\"object\"}}}";
    const required = weather ++ ",\"tool_choice\":\"required\"";
    const all: Limits = .{ .guard = true, .budget = 5, .reserve = 50, .tools = true };
    const value = "{\"city\":\"Paris\",\"days\":3}";
    for ([_]Text{ .{}, to_self, to_user }) |text| for ([_][]const u8{ schema, required }) |extra| {
        const body = (try json.parse(a, try std.mem.concat(a, u8, &.{ chat, extra, "}" }))).ok;
        const header = std.mem.endsWith(u8, text.prompt, "assistant");
        const reply = if (header) user ++ value ++ "<|eot|>" else value ++ "<|eot|>";
        var got = try send(a, text, all, reply, 7, body);
        defer got.shown.deinit();
        try expectEqual(@as(u16, 200), got.shown.status);
        try expect(got.asked.structure != null);
        try got.expectBare(false);
        try expectEqualStrings(reply, got.sent);
    };
}
