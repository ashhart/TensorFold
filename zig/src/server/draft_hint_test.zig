//! Non-binding tool proposals through production request preparation and native LaneHost ownership.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const Server = @import("server.zig").Server;
const errors = @import("errors.zig");
const support = @import("tool_required_test.zig");
const fixture = @import("draft_hint_fixture.zig");
const a = std.testing.allocator;
const io = std.testing.io;
const offered = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
const prompt = [_]u32{ 3, 1, 4, 1, 5, 9 };

const Box = struct {
    ends: usize = 0,
    reason: api.Reason = .failed,
    fn event(p: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(p));
        if (e.* == .finished) {
            b.ends += 1;
            b.reason = e.finished.reason;
        }
    }
};
const Result = struct {
    tokens: []u32,
    proposed: u64 = 0,
    accepted: u64 = 0,
    bypassed: bool = false,
    diverged: bool = false,
    attached: bool = false,
    first_masks: usize,
    window_masks: usize,
    rounds: u64,
    reason: api.Reason,
    fn deinit(r: Result) void {
        a.free(r.tokens);
    }
};
const End = enum { normal, cancel, fail };

const config = fixture.config;

test {
    _ = @import("draft_hint_bounds_test.zig");
    _ = @import("draft_hint_fallback_test.zig");
}

fn run(request: *const api.Request, head: bool, end: End) !Result {
    var cfg = try config(head);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .head_accepts = if (head) 4 else null };
    defer target.deinit();
    var spy: fixture.Spy = .{ .inner = target.backend(), .fail_verify = end == .fail };
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, spy.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 1 });
    defer host.stop();
    var box: Box = .{};
    try host.engine().submit(1, request, .{ .ctx = &box, .event = Box.event });
    const job = switch (host.takeJob()) {
        .job => |j| j,
        else => return error.JobNotAdmitted,
    };
    _ = host.setup(job) orelse return error.StreamNotOpened;
    var result: Result = .{
        .tokens = &.{},
        .first_masks = 0,
        .window_masks = 0,
        .rounds = 0,
        .reason = .failed,
        .attached = job.stream.draft_hint != null,
    };
    core.addStream(&job.stream) catch |err| {
        _ = host.drop(job, @errorName(err));
        return err;
    };
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        if (steps > 128) {
            _ = host.drop(job, "test step limit");
            return error.StepLimit;
        }
        if (end == .cancel) {
            core.discard(&job.stream);
            break;
        }
        core.step() catch |err| {
            try std.testing.expectEqual(error.InjectedVerify, err);
            break;
        };
    }
    if (job.stream.draft_hint) |hint| {
        result.proposed = hint.proposed_rounds;
        result.accepted = hint.accepted_tokens;
        result.bypassed = hint.bypassed;
        result.diverged = hint.diverged;
    }
    result.tokens = try a.dupe(u32, job.stream.emitted());
    result.rounds = job.stream.rounds;
    result.first_masks = spy.first_masks;
    result.window_masks = spy.window_masks;
    if (end == .normal) {
        _ = host.deliver(job);
    } else if (end == .cancel) {
        _ = host.cancel(job);
    } else {
        _ = host.drop(job, "injected verify failure");
    }
    try std.testing.expectEqual(@as(usize, 1), box.ends);
    result.reason = box.reason;
    return result;
}

fn compiled(g: *fixture.Grammar, c: *api.grammar.Compiler, after: u32) !api.DraftHint {
    _ = g;
    var err: [512]u8 = undefined;
    return .{ .compiled = try c.compile(io, .structural_tag, "{}", &err), .after = after };
}

test "serving draft hint: greedy and seeded replies are bit-identical with drafts and native heads on or off" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    for ([_]?api.Sampling{ null, .{ .seed = 1729, .temperature = 0.8, .top_k = 12 } }) |sampling| {
        var request: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .sampling = sampling, .drafts = false };
        const base = try run(&request, false, .normal);
        defer base.deinit();
        try std.testing.expectEqual(api.Reason.length, base.reason);
        for ([_]bool{ false, true }) |head| for ([_]bool{ false, true }) |drafts| {
            var g: fixture.Grammar = .{ .want = base.tokens[1..12] };
            var c = g.compiler();
            const hint = try compiled(&g, &c, base.tokens[0]);
            defer hint.free();
            request.drafts = drafts;
            request.draft_hint = null;
            const off = try run(&request, head, .normal);
            defer off.deinit();
            request.draft_hint = hint;
            const on = try run(&request, head, .normal);
            defer on.deinit();
            try std.testing.expectEqualSlices(u32, base.tokens, off.tokens);
            try std.testing.expectEqualSlices(u32, off.tokens, on.tokens);
            try std.testing.expectEqual(drafts, on.attached);
            try std.testing.expectEqual(@as(usize, 0), on.first_masks + on.window_masks + g.fills);
            try std.testing.expectEqual(@as(usize, 0), g.live);
            try std.testing.expectEqual(g.created, g.freed);
            if (drafts) {
                try std.testing.expect(on.proposed > 0 and on.accepted > 0);
                if (!head) try std.testing.expect(on.rounds < off.rounds);
            }
            if (!drafts) try std.testing.expectEqual(@as(usize, 0), g.created);
        };
    }
}

test "serving draft hint: prose waits for its opener, divergence detaches and repeated misses bypass" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var request: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .drafts = false };
    const base = try run(&request, false, .normal);
    defer base.deinit();
    for ([_]enum { waiting, diverging, missing }{ .waiting, .diverging, .missing }) |mode| {
        var g: fixture.Grammar = .{ .want = &.{95}, .wrong = mode == .missing };
        var c = g.compiler();
        const hint = try compiled(&g, &c, if (mode == .waiting) 1000 else base.tokens[0]);
        defer hint.free();
        request.draft_hint = hint;
        request.drafts = true;
        const on = try run(&request, false, .normal);
        defer on.deinit();
        try std.testing.expectEqualSlices(u32, base.tokens, on.tokens);
        try std.testing.expectEqual(@as(usize, 0), on.first_masks + on.window_masks + g.fills + g.live);
        switch (mode) {
            .waiting => try std.testing.expectEqual(@as(usize, 0), g.draft_calls),
            .diverging => try std.testing.expect(on.diverged),
            .missing => {
                try std.testing.expect(on.bypassed);
                try std.testing.expectEqual(@as(u64, 3), on.proposed);
                try std.testing.expectEqual(@as(usize, 3), g.draft_calls);
            },
        }
    }
}

test "serving draft hint: server attaches only optional tools and releases compiled handles on refusal" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var g: fixture.Grammar = .{};
    var c = g.compiler();
    var text: support.Text = .{ .form = .xml };
    var stub: support.Stub = .{};
    const srv = try Server.init(a, io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.grammars = &c;
    var cx: errors.Cx = .{ .a = mem };
    const fields = (try json.parse(mem, "{}")).ok;
    const tools = (try json.parse(mem, offered)).ok.array;
    for ([_]bool{ false, true }) |thinking| {
        var r: api.Request = .{ .prompt = &prompt, .max_tokens = 24 };
        try srv.checkFeatures(&cx, fields, true, thinking, &prompt, tools, &r);
        try std.testing.expect(r.structure == null and r.draft_hint != null);
        try std.testing.expectEqual(@as(u32, 28), r.draft_hint.?.after);
        const body = (try json.parse(mem, g.source)).ok.get("format").?;
        try std.testing.expectEqualStrings("sequence", body.strField("type").?);
        try std.testing.expect(std.mem.indexOf(u8, g.source, "<function=lookup>") != null);
        try std.testing.expect(std.mem.indexOf(u8, g.source, "</tool_call>") != null);
        try std.testing.expect(std.mem.indexOf(u8, g.source, "\"value\":\"<tool_call>\"") == null);
        srv.release(false, r);
    }
    for ([_]enum { no_tools, drafts_off, unknown, unavailable, compile_failure, structured, response_format, strict }{
        .no_tools, .drafts_off, .unknown, .unavailable, .compile_failure, .structured, .response_format, .strict,
    }) |mode| {
        var r: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .drafts = mode != .drafts_off };
        text.form = if (mode == .unknown) .unknown else .xml;
        srv.grammars = if (mode == .unavailable) null else &c;
        srv.grammar_problem = if (mode == .unavailable) "unavailable" else null;
        g.reject_compile = mode == .compile_failure;
        const binding = mode == .structured or mode == .response_format or mode == .strict;
        srv.info.structures = binding;
        const f = if (mode == .structured) (try json.parse(mem, "{\"tool_call_required\":true}")).ok else if (mode == .response_format) (try json.parse(mem, "{\"response_format\":{\"type\":\"json_object\"}}")).ok else fields;
        const selected = if (mode == .strict) (try json.parse(mem, "[{\"function\":{\"name\":\"lookup\",\"strict\":true}}]")).ok.array else tools;
        try srv.checkFeatures(&cx, f, mode != .no_tools, false, &prompt, selected, &r);
        try std.testing.expect(r.draft_hint == null);
        if (binding) try std.testing.expect(r.structure != null);
        srv.release(false, r);
    }
    try std.testing.expectEqual(g.compiles, g.frees);
    var refused: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .draft_hint = try compiled(&g, &c, 28) };
    const invalid = (try json.parse(mem, "{\"grammar_budget\":\"invalid\"}")).ok;
    try std.testing.expectError(error.Refused, srv.checkFeatures(&cx, invalid, false, false, &prompt, &.{}, &refused));
    try std.testing.expectEqual(g.compiles, g.frees);
}

test "serving draft hint: failed matcher, cancellation and backend errors release every matcher" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var g: fixture.Grammar = .{ .wrong = true };
    var c = g.compiler();
    const hint = try compiled(&g, &c, 28);
    defer hint.free();
    const r: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .draft_hint = hint };
    for ([_]End{ .cancel, .fail, .normal }) |end| {
        g.reject_matcher = end == .normal;
        const result = try run(&r, false, end);
        defer result.deinit();
        try std.testing.expectEqual(end != .normal, result.attached);
        const expected: api.Reason = if (end == .cancel) .cancelled else if (end == .fail) .failed else .length;
        try std.testing.expectEqual(expected, result.reason);
        try std.testing.expectEqual(@as(usize, 0), g.live);
        try std.testing.expectEqual(g.created, g.freed);
    }
    try std.testing.expectEqual(@as(usize, 2), g.created);
}

test "serving draft hint: allocation failures before and after matcher creation leak nothing" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var g: fixture.Grammar = .{ .wrong = true };
    var c = g.compiler();
    const hint = try compiled(&g, &c, 28);
    defer hint.free();
    const r: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .draft_hint = hint };
    var cfg = try config(false);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var failures_after_matcher: usize = 0;
    var opened = false;
    for (0..64) |index| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = index });
        const mem = failing.allocator();
        var host = api.LaneHost.init(mem, io, &core, .{ .lanes = 1 });
        var box: Box = .{};
        const job = mem.create(api.LaneHost.Job) catch continue;
        job.* = .{ .host = &host, .id = 1, .request = &r, .sink = .{ .ctx = &box, .event = Box.event } };
        const made = g.created;
        if (host.setup(job) != null) {
            opened = true;
            try std.testing.expect(job.stream.draft_hint != null);
            _ = host.cancel(job);
        } else if (g.created > made) failures_after_matcher += 1;
        host.stop();
        try std.testing.expectEqual(@as(usize, 1), box.ends);
        try std.testing.expectEqual(@as(usize, 0), g.live);
        try std.testing.expectEqual(g.created, g.freed);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (opened) break;
    }
    try std.testing.expect(opened and failures_after_matcher > 1);
}

test "serving draft hint: retry replaces its matcher and the lone driver waits only while hinting is usable" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var g: fixture.Grammar = .{ .wrong = true };
    var c = g.compiler();
    const hint = try compiled(&g, &c, 28);
    defer hint.free();
    const r: api.Request = .{ .prompt = &prompt, .max_tokens = 24, .draft_hint = hint };
    var cfg = try config(false);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .lanes = 2 });
    defer host.stop();
    const Driver = struct {
        fn run(_: *anyopaque, _: *lanes.Stream, _: api.LoneHooks) !bool {
            return error.DriverMustNotRun;
        }
    };
    host.lone = .{ .ctx = &host, .run = Driver.run };
    var box: Box = .{};
    try host.engine().submit(1, &r, .{ .ctx = &box, .event = Box.event });
    const job = host.takeJob().job;
    _ = host.setup(job) orelse return error.StreamNotOpened;
    try std.testing.expect(!host.startsAlone(job));
    job.stream.draft_hint.?.bypassed = true;
    try std.testing.expect(host.startsAlone(job));
    job.stream.draft_hint.?.bypassed = false;
    job.stream.draft_hint.?.diverged = true;
    try std.testing.expect(host.startsAlone(job));
    var peer_box: Box = .{};
    try host.engine().submit(2, &r, .{ .ctx = &peer_box, .event = Box.event });
    const peer = host.takeJob().job;
    try std.testing.expect(!host.failedPass(job, error.LaneMemory));
    try std.testing.expectEqual(@as(usize, 0), g.live);
    try std.testing.expectEqual(@as(usize, 0), box.ends);
    _ = host.cancel(peer);
    const retried = host.takeJob().job;
    _ = host.setup(retried) orelse return error.StreamNotOpened;
    try std.testing.expectEqual(@as(usize, 2), g.created);
    try std.testing.expect(!retried.stream.draft_hint.?.diverged);
    _ = host.cancel(retried);
    try std.testing.expectEqual(@as(usize, 1), box.ends);
    try std.testing.expectEqual(g.created, g.freed);
    try std.testing.expectEqual(@as(usize, 0), g.live);
}
