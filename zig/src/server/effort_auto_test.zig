//! --reasoning-effort-auto: off or static, a request prepares as before; "auto" arms the landing or is refused.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const errors = @import("errors.zig");
const Server = @import("server.zig").Server;
const openai = @import("openai.zig");
const effort_auto = @import("effort_auto.zig");
const fx = @import("tool_required_test.zig");
const ae = lanes.adaptive_effort;
const a = std.testing.allocator;
const t = std.testing;
const close = [_]u32{ 97, 98 };
const cue_text = "\nWrap up.\n";

const Opts = struct {
    auto: bool = false,
    cue: ?[]const u8 = cue_text,
    logprobs: bool = true,
    thinking: bool = true,
    effort: ?[]const u8 = null,
};

/// A thinking server on the stub engine with the close markers and the opt-in as given; the caller deinits it.
fn serve(text: *fx.Text, stub: *fx.Stub, o: Opts) !*Server {
    const srv = try Server.init(a, t.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .default_max_tokens = 300, .enable_thinking = o.thinking, .reasoning_effort = o.effort, .use_drafts = false, .reasoning_effort_auto = o.auto, .thinking_landing_cue = o.cue }, null);
    srv.info.thinking_budget = true;
    srv.info.logprobs = o.logprobs;
    srv.think_close = &close;
    srv.think_close_end = 98;
    return srv;
}

const Got = struct { request: api.Request, effort: ?[]const u8, thinking: bool };

/// The request a chat with `extra` fields prepares on `srv`, or the refusal's message in `why`.
fn prepare(srv: *Server, g: std.mem.Allocator, extra: []const u8, why: *[]const u8) !Got {
    var cx: errors.Cx = .{ .a = g };
    const body = try fx.value(g, try std.fmt.allocPrint(g, "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]{s}}}", .{extra}));
    const input = openai.chatInput(srv, &cx, body) catch |err| {
        why.* = cx.message;
        return err;
    };
    const prepared = @import("chat.zig").prepare(srv, &cx, input, @import("rerank_test.zig").Present{}) catch |err| {
        why.* = cx.message;
        return err;
    };
    srv.release(prepared.preparing, prepared.request);
    return .{ .request = prepared.request, .effort = prepared.effort, .thinking = prepared.thinking };
}

fn eqlOpt(x: ?[]const u8, y: ?[]const u8) bool {
    if (x == null or y == null) return x == null and y == null;
    return std.mem.eql(u8, x.?, y.?);
}

fn expectSame(was: Got, now: Got) !void {
    try t.expect(eqlOpt(was.effort, now.effort));
    try t.expectEqual(was.thinking, now.thinking);
    try t.expectEqualSlices(u32, was.request.prompt, now.request.prompt);
    try t.expectEqual(was.request.think_budget, now.request.think_budget);
    try t.expectEqual(was.request.think_end, now.request.think_end);
    try t.expectEqualSlices(u32, was.request.think_close, now.request.think_close);
    try t.expectEqual(was.request.max_tokens, now.request.max_tokens);
    try t.expect(was.request.landing == null and now.request.landing == null);
    try t.expect(was.request.logprobs == null and now.request.logprobs == null);
}

const today = "reasoning_effort must be none, minimal, low, medium, high, xhigh or max";

test "effort auto: off by default, and on, every other reasoning_effort prepares or is refused as it is off" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const g = arena.allocator();
    try t.expect(!(@import("server.zig").Config{ .served_name = "m", .model_ids = &.{"m"} }).reasoning_effort_auto);
    const values = [_][]const u8{ "", ",\"reasoning_effort\":null", ",\"reasoning_effort\":\"low\"", ",\"reasoning_effort\":\"medium\"", ",\"reasoning_effort\":\"high\"", ",\"reasoning_effort\":\"xhigh\"", ",\"reasoning_effort\":\"max\"", ",\"reasoning_effort\":\"none\"", ",\"reasoning_effort\":\"minimal\"", ",\"reasoning_effort\":\"turbo\"", ",\"reasoning_effort\":\"AUTO\"", ",\"reasoning_effort\":\" auto\"", ",\"reasoning_effort\":3", ",\"chat_template_kwargs\":{\"reasoning_effort\":\"high\"}", ",\"chat_template_kwargs\":{\"enable_thinking\":false}" };
    var refused: usize = 0;
    for (values) |value| for ([_][]const u8{ "", ",\"thinking_budget\":200" }) |budget| {
        const extra = try std.mem.concat(g, u8, &.{ value, budget });
        var stub: fx.Stub = .{};
        var text_off: fx.Text = .{};
        const off = try serve(&text_off, &stub, .{});
        defer off.deinit();
        var text_on: fx.Text = .{};
        const on = try serve(&text_on, &stub, .{ .auto = true });
        defer on.deinit();
        var why_off: []const u8 = "";
        var why_on: []const u8 = "";
        const was = prepare(off, g, extra, &why_off) catch |err| {
            try t.expectError(err, prepare(on, g, extra, &why_on));
            try t.expectEqualStrings(today, why_off);
            try t.expectEqualStrings(why_off, why_on);
            refused += 1;
            continue;
        };
        const now = try prepare(on, g, extra, &why_on);
        try expectSame(was, now);
    };
    try t.expectEqual(@as(usize, 8), refused); // turbo, AUTO, " auto" and 3, with and without a budget
}

test "effort auto: without a top-level opt-in, auto keeps the omitted effort's thinking, defaults and budget" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const g = arena.allocator();
    const Case = struct { extra: []const u8, unset: []const u8 = "", top: bool = false };
    const cases = [_]Case{
        .{ .extra = ",\"reasoning_effort\":\"auto\"", .top = true },
        .{ .extra = ",\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}", .unset = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}", .top = true },
        .{ .extra = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\"}" },
        .{ .extra = ",\"reasoning_effort\":\"auto\",\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\"}", .top = true },
        .{ .extra = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"auto\",\"enable_thinking\":false}", .unset = ",\"chat_template_kwargs\":{\"enable_thinking\":false}" },
    };
    for ([_]bool{ false, true }) |auto| for ([_]bool{ false, true }) |thinking| {
        for ([_]?[]const u8{ null, "high" }) |effort| for ([_][]const u8{ "", ",\"thinking_budget\":200" }) |budget| {
            var stub: fx.Stub = .{};
            var text: fx.Text = .{};
            const srv = try serve(&text, &stub, .{ .auto = auto, .thinking = thinking, .effort = effort });
            defer srv.deinit();
            for (cases) |c| {
                if (auto and c.top) continue;
                var why: []const u8 = "";
                const unset = try prepare(srv, g, try std.mem.concat(g, u8, &.{ c.unset, budget }), &why);
                const got = try prepare(srv, g, try std.mem.concat(g, u8, &.{ c.extra, budget }), &why);
                try expectSame(unset, got);
            }
        };
    };
}

fn landRun(r: api.Request) ![]u32 {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .mtp = true, .speculate = true, .drafts = 0, .hidden_rows = true, .streams_exact = true, .batch_rows = 8, .max_streams = 2, .draft_streams = true }, 8, 7);
    defer cfg.deinit(a);
    var fake: lanes.fake.Fake = .{ .gpa = a };
    defer fake.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer engine.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "auto", .prompt = r.prompt, .max_new = r.max_tokens, .drafts = false, .think_budget = r.think_budget, .think_close = r.think_close, .think_end = if (r.think_end) |e| e else -1, .think_open = true, .landing = r.landing });
    defer s.deinit(a);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return a.dupe(u32, s.emitted());
}

test "effort auto: \"auto\" arms the cue and close under the thinking budget, and the stream lands by them" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const g = arena.allocator();
    for ([_]bool{ false, true }) |thinking| for ([_]?[]const u8{ null, "high" }) |effort| {
        var stub: fx.Stub = .{};
        var text: fx.Text = .{};
        const on = try serve(&text, &stub, .{ .auto = true, .thinking = thinking, .effort = effort });
        defer on.deinit();
        var why: []const u8 = "";
        const got = try prepare(on, g, ",\"reasoning_effort\":\"auto\",\"thinking_budget\":200", &why);
        try t.expect(got.thinking and eqlOpt(got.effort, on.effortFor(null)));
        try t.expect(got.request.logprobs == null);
        const r = got.request;
        const landing = r.landing.?;
        const cue = try fx.Text.encode(undefined, g, cue_text, false);
        try t.expectEqualSlices(u32, cue, landing.cue);
        try t.expectEqual(ae.Plan{ .warn_at = 199 - 10 - effort_auto.wrap, .cue_len = 10, .close_at = 199 }, landing.plan);
        try t.expect(landing.auto != null);
        var unarmed = r;
        unarmed.landing = null;
        const plain = try landRun(unarmed);
        defer a.free(plain);
        const landed = try landRun(r);
        defer a.free(landed);
        const p = landing.plan;
        const at = std.mem.indexOf(u32, landed, cue).?; // the plan's cue, or earlier if the fake's rows settle it
        try t.expect(at <= p.warn_at);
        try t.expectEqualSlices(u32, plain[0..at], landed[0..at]);
        try t.expectEqualSlices(u32, &close, landed[at + p.lead() ..][0..close.len]);
        try t.expect(std.mem.indexOfScalar(u32, landed[0 .. at + p.lead()], close[0]) == null);
        try t.expectEqualSlices(u32, &close, plain[199..][0..close.len]);
        try t.expectEqual(plain.len, landed.len);
    };
}

test "effort auto: opted in, malformed values keep today's refusal and an unmet landing names its reason" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const g = arena.allocator();
    const Case = struct { o: Opts, extra: []const u8, why: []const u8 };
    const cases = [_]Case{
        .{ .o = .{ .auto = true }, .extra = ",\"reasoning_effort\":[\"auto\"]", .why = today },
        .{ .o = .{ .auto = true }, .extra = ",\"reasoning_effort\":\"Auto\",\"thinking_budget\":200", .why = today },
        .{ .o = .{ .auto = true }, .extra = ",\"chat_template_kwargs\":{\"reasoning_effort\":\"Auto\"}", .why = today },
        .{ .o = .{ .auto = true }, .extra = ",\"chat_template_kwargs\":{\"reasoning_effort\":[\"auto\"]}", .why = today },
        .{ .o = .{ .auto = true }, .extra = ",\"reasoning_effort\":\"auto\"", .why = ae.problem(error.EffortAutoNoBudget) },
        .{ .o = .{ .auto = true }, .extra = ",\"reasoning_effort\":\"auto\",\"thinking_budget\":200,\"chat_template_kwargs\":{\"enable_thinking\":false}", .why = ae.problem(error.EffortAutoNoBudget) },
        .{ .o = .{ .auto = true }, .extra = ",\"reasoning_effort\":\"auto\",\"thinking_budget\":59", .why = ae.problem(error.LandingBudget) },
        .{ .o = .{ .auto = true, .cue = "" }, .extra = ",\"reasoning_effort\":\"auto\",\"thinking_budget\":200", .why = ae.problem(error.LandingCue) },
        .{ .o = .{ .auto = true, .logprobs = false }, .extra = ",\"reasoning_effort\":\"auto\",\"thinking_budget\":200", .why = "reasoning_effort auto needs an engine that gives token log probabilities" },
    };
    for (cases) |c| {
        var stub: fx.Stub = .{};
        var text: fx.Text = .{};
        const srv = try serve(&text, &stub, c.o);
        defer srv.deinit();
        var why: []const u8 = "";
        try t.expectError(error.Refused, prepare(srv, g, c.extra, &why));
        try t.expectEqualStrings(c.why, why);
    }
    var stub: fx.Stub = .{};
    var text: fx.Text = .{};
    const srv = try serve(&text, &stub, .{ .auto = true });
    defer srv.deinit();
    var why: []const u8 = "";
    const fits = try prepare(srv, g, ",\"reasoning_effort\":\"auto\",\"thinking_budget\":60", &why);
    try t.expectEqual(@as(u32, 1), fits.request.landing.?.plan.warn_at);
}

test "effort auto: the serve flags parse as native flags, off by default" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const cli = @import("cli.zig");
    var usage: cli.Usage = .{};
    const on = try cli.parse(arena.allocator(), &.{ "model", "--reasoning-effort-auto", "--thinking-landing-cue", "Wrap up." }, &usage);
    try t.expect(on.reasoning_effort_auto);
    try t.expectEqualStrings("Wrap up.", on.thinking_landing_cue.?);
    const off = try cli.parse(arena.allocator(), &.{"model"}, &usage);
    try t.expect(!off.reasoning_effort_auto and off.thinking_landing_cue == null);
    for ([_][]const u8{ "--reasoning-effort-auto", "--thinking-landing-cue" }) |name| try t.expect(cli.find(name).?.native);
}
