//! Non-finite logprobs never serialize as NaN or Infinity JSON on any chat, completion, or SSE path.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const logprobs = @import("logprobs.zig");
const kept_probs = @import("kept_probs.zig");
const openai = @import("openai.zig");
const lt = @import("logprobs_test.zig");
const Conn = @import("http_conn.zig").Conn;

const BadKind = enum {
    finite_control,
    token_neg_inf,
    token_pos_inf,
    alt_nan,
    alt_neg_inf,
    prompt_nan,
    prompt_alt_inf,
};

const BadScript = struct {
    kind: BadKind,

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }

    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 64, .logprobs = true, .prompt_logprobs = true };
    }

    fn submit(ctx: *anyopaque, id: api.Id, r: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *BadScript = @ptrCast(@alignCast(ctx));
        const tok: u32 = 'a';
        var row: api.LogprobRow = .{ .token = tok, .logprob = -0.25, .count = @min(@as(u8, 2), r.logprobs orelse 0) };
        row.ids[0] = tok;
        row.ids[1] = 'b';
        row.logprobs[0] = -0.25;
        row.logprobs[1] = -1.5;
        switch (e.kind) {
            .token_neg_inf => row.logprob = -std.math.inf(f32),
            .token_pos_inf => row.logprob = std.math.inf(f32),
            .alt_nan => row.logprobs[1] = std.math.nan(f32),
            .alt_neg_inf => row.logprobs[1] = -std.math.inf(f32),
            else => {},
        }
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        if (r.prompt_logprobs) |k| {
            var prows: [16]api.LogprobRow = undefined;
            const n = r.prompt.len -| 1;
            for (r.prompt[1..][0..n], prows[0..n], 0..) |t, *pr, i| {
                pr.* = .{ .token = t, .logprob = -0.5, .count = @min(@as(u8, 2), k), .rank = 1 };
                pr.ids[0] = t;
                pr.ids[1] = 'z';
                pr.logprobs[0] = -0.5;
                pr.logprobs[1] = -2.0;
                if (i == 0 and e.kind == .prompt_nan) pr.logprob = std.math.nan(f32);
                if (i == 0 and e.kind == .prompt_alt_inf) pr.logprobs[1] = -std.math.inf(f32);
            }
            sink.event(sink.ctx, id, &.{ .prompt_logprobs = prows[0..n] });
        }
        if (r.logprobs != null) sink.event(sink.ctx, id, &.{ .logprobs = &.{row} });
        sink.event(sink.ctx, id, &.{ .tokens = &.{tok} });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}

    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }

    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

fn hasNonFiniteToken(text: []const u8) bool {
    return std.mem.indexOf(u8, text, "NaN") != null or std.mem.indexOf(u8, text, "Infinity") != null;
}

fn runRoute(kind: BadKind, is_chat: bool, body_json: []const u8) !lt.Got {
    var script: BadScript = .{ .kind = kind };
    var text: lt.Text = .{};
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = (try json.parse(a, body_json)).ok;
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    conn.gone_hook = .{ .ctx = &script, .call = struct {
        fn never(_: *anyopaque) bool {
            return false;
        }
    }.never };
    var got: lt.Got = .{};
    openai.run(srv, a, got.out(), .{ .conn = &conn }, is_chat, raw);
    return got;
}

test "logprobs_test: rowValue refuses +/-Inf token logprobs and non-finite top_logprobs while keeping forced NaN at 0" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var script: BadScript = .{ .kind = .finite_control };
    var text: lt.Text = .{};
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, script.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    const opts: kept_probs.Opts = .{ .shown = 2 };
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        const bad_tok: api.LogprobRow = .{ .token = 'a', .logprob = bad, .count = 0 };
        try std.testing.expectError(error.Failed, logprobs.rowValue(srv, a, 'a', bad_tok, "a", false, opts));
        var bad_alt: api.LogprobRow = .{ .token = 'a', .logprob = -0.25, .count = 2 };
        bad_alt.ids[0] = 'a';
        bad_alt.ids[1] = 'b';
        bad_alt.logprobs[0] = -0.25;
        bad_alt.logprobs[1] = bad;
        try std.testing.expectError(error.Failed, logprobs.rowValue(srv, a, 'a', bad_alt, "a", false, opts));
    }
    for ([_]f32{ std.math.inf(f32), -std.math.inf(f32) }) |inf| {
        const forced_inf: api.LogprobRow = .{ .token = 'a', .logprob = inf, .forced = true, .count = 0 };
        try std.testing.expectError(error.Failed, logprobs.rowValue(srv, a, 'a', forced_inf, "a", false, opts));
    }
    const forced_nan: api.LogprobRow = .{ .token = 'a', .logprob = std.math.nan(f32), .forced = true, .count = 0 };
    const forced_val = try logprobs.rowValue(srv, a, 'a', forced_nan, "a", false, opts);
    try std.testing.expectEqual(@as(f64, 0.0), forced_val.get("logprob").?.float);
}

test "kept_probs: non-finite logprobs and non-finite scaled probabilities fail cleanly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sampled: api.Sampling = .{ .seed = 1, .temperature = 1.0, .top_k = 2, .top_p = 1.0 };
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        var row: api.LogprobRow = .{ .token = 'a', .logprob = -0.5, .count = 2 };
        row.ids[0] = 'a';
        row.ids[1] = 'b';
        row.logprobs[0] = -0.5;
        row.logprobs[1] = bad;
        try std.testing.expectError(error.Failed, kept_probs.of(a, row, sampled));
        row.logprobs[0] = bad;
        row.logprobs[1] = -0.5;
        try std.testing.expectError(error.Failed, kept_probs.of(a, row, null));
    }
}

test "logprobs_test: chat, SSE stream, and completions prompt_logprobs reject non-finite values without invalid JSON" {
    const chat_body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"logprobs\":true,\"top_logprobs\":2}";
    const stream_body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"logprobs\":true,\"top_logprobs\":2}";
    const comp_body = "{\"model\":\"m\",\"prompt\":\"hi\",\"prompt_logprobs\":2,\"logprobs\":2}";
    var ok_chat = try runRoute(.finite_control, true, chat_body);
    defer ok_chat.deinit();
    try std.testing.expectEqual(@as(u16, 200), ok_chat.status);
    try std.testing.expect(!hasNonFiniteToken(ok_chat.body));
    var ok_comp = try runRoute(.finite_control, false, comp_body);
    defer ok_comp.deinit();
    try std.testing.expectEqual(@as(u16, 200), ok_comp.status);
    try std.testing.expect(!hasNonFiniteToken(ok_comp.body));
    for ([_]BadKind{ .token_neg_inf, .token_pos_inf, .alt_nan, .alt_neg_inf }) |kind| {
        var res = try runRoute(kind, true, chat_body);
        defer res.deinit();
        try std.testing.expectEqual(@as(u16, 500), res.status);
        try std.testing.expect(!hasNonFiniteToken(res.body));
        var sse = try runRoute(kind, true, stream_body);
        defer sse.deinit();
        try std.testing.expect(sse.events.items.len > 0);
        for (sse.events.items) |ev| try std.testing.expect(!hasNonFiniteToken(ev));
        const last = sse.events.items[sse.events.items.len - 1];
        try std.testing.expect(std.mem.indexOf(u8, last, "\"error\"") != null);
    }
    for ([_]BadKind{ .prompt_nan, .prompt_alt_inf }) |kind| {
        var res = try runRoute(kind, false, comp_body);
        defer res.deinit();
        try std.testing.expectEqual(@as(u16, 500), res.status);
        try std.testing.expect(!hasNonFiniteToken(res.body));
    }
}
