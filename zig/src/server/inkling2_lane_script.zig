//! Scripted tokens through the actual lane commit/EOS logic, with the route's actual request ends.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");

fn grammarAccept(_: *anyopaque, _: u32) !bool {
    return true;
}

fn grammarRollback(_: *anyopaque, _: usize) !void {}

fn grammarTerminated(_: *anyopaque) bool {
    return false;
}

fn grammarFill(_: *anyopaque, words: []u32) !void {
    @memset(words, std.math.maxInt(u32));
}

fn grammarDrafts(_: *anyopaque, _: []u32) !usize {
    return 0;
}

fn grammarFree(_: *anyopaque) void {}

pub fn submit(a: std.mem.Allocator, id: api.Id, request: *const api.Request, sink: api.Sink, reply: []const u32, stride: usize) !void {
    var grammar_state: u8 = 0;
    var grammar: lanes.grammar.Constraint = undefined;
    if (request.structure) |st| grammar = .init(.{ .ptr = &grammar_state, .vtable = &.{
        .accept = grammarAccept,
        .rollback = grammarRollback,
        .terminated = grammarTerminated,
        .fill = grammarFill,
        .drafts = grammarDrafts,
        .free = grammarFree,
    } }, 4, st.after);
    var stream = try lanes.Stream.init(a, .{
        .id = "inkling-required-stop",
        .prompt = request.prompt,
        .max_new = request.max_tokens,
        .eos = request.eos,
        .drafts = false,
        .think_budget = request.think_budget,
        .think_close = request.think_close,
        .think_end = if (request.think_end) |end| end else -1,
        .think_prefix = request.think_prefix,
        .answer_max = request.answer_max,
        .loop_guard = request.loop_guard,
        .loop_stop = request.loop_stop,
        .grammar = if (request.structure != null) &grammar else null,
    });
    defer stream.deinit(a);
    var start: usize = 0;
    while (!stream.finished) {
        var forced: [1]u32 = undefined;
        var tokens: []const u32 = &.{};
        var scripted = false;
        if (stream.popForce()) |token| {
            forced[0] = token;
            tokens = &forced;
        } else if (stream.cutsNext()) {
            forced[0] = try stream.startClose(a);
            tokens = &forced;
            if (start < reply.len) start += 1;
        } else {
            if (start >= reply.len) break;
            const end = @min(start + stride, reply.len);
            tokens = reply[start..end];
            if (stream.thinkCut(tokens)) |cut| tokens = tokens[0..cut];
            scripted = true;
        }
        const before = stream.emitted().len;
        const landed = try stream.commit(a, tokens, &.{});
        if (landed > 0) sink.event(sink.ctx, id, &.{ .tokens = stream.emitted()[before..] });
        if (scripted) start += landed;
    }
    const reason: api.Reason = if (stream.reason == .stop) .stop else .length;
    const stats: api.Stats = .{ .loop_period = stream.loop_period };
    sink.event(sink.ctx, id, &.{ .finished = .{ .reason = reason, .stats = stats } });
}
