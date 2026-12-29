//! What ends a chat's thinking early: the loaded model's forced close, and the limits each request takes from it.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const recipient_reply = @import("recipient_reply.zig");
const reply_text = @import("reply_text.zig");
const thinking_reserve = @import("thinking_reserve.zig");
const Allocator = std.mem.Allocator;

/// The tokens that close the loaded model's thinking. `inkling2`: chat_inkling2.enabled, which imports chat.zig.
pub fn setClose(srv: anytype, a: Allocator, inkling2: bool) !void {
    const text = srv.text;
    if (inkling2) { // its close ends the thought message and opens the model's text channel
        const end = text.tokenId("<|end_message|>");
        const message = text.tokenId("<|message_model|>");
        const content = text.tokenId("<|content_text|>");
        if (end != null and message != null and content != null) {
            srv.think_close = try a.dupe(u32, &.{ end.?, message.?, content.? });
            srv.think_close_end = end;
        } else srv.info.thinking_budget = false;
        return;
    }
    if (srv.recipients) {
        const close = try recipient_reply.thoughtClose(a, text, srv.eos);
        srv.think_close = close.tokens;
        srv.think_close_end = close.end;
        srv.think_prefix = close.header;
        return;
    }
    for ([_][]const u8{ reply_text.mm_markers.close, reply_text.mistral_markers.close, "</think>" }) |marker| {
        const end = text.tokenId(marker) orelse continue;
        const lead = try text.encode(a, "\n", false);
        const trail = try text.encode(a, "\n\n", false);
        srv.think_close = try std.mem.concat(a, u32, &.{ lead, &.{end}, trail });
        srv.think_close_end = end;
        return;
    }
}

/// Set a request's thinking budget, loop guard and reserve. `chat`: a template rendered its prompt.
pub fn limit(
    srv: anytype,
    cx: *errors.Cx,
    f: json.Value,
    request: *api.Request,
    chat: bool,
    reasoning: bool,
    room: i64,
    requested_effort: ?[]const u8,
) errors.Refused!void {
    const asked: ?json.Value = if (f.get("thinking_budget")) |b| (if (b.truthy()) b else null) else null;
    const wanted: i64 = if (asked) |b| b.int64() orelse 0 else effortBudget(srv.config, requested_effort orelse srv.config.reasoning_effort);
    const budget: i64 = if (reasoning) wanted else 0;
    if (budget > 0 and !srv.info.capability(.thinking_budget))
        return cx.refuse("thinking_budget is not supported by this native engine");
    const addressed = srv.recipients and chat;
    if (addressed and request.structure != null) return; // its grammar writes the messages, a thought's end too
    const place = if (addressed) try recipient_reply.placeOf(cx.a, srv.text, request.prompt) else null;
    if (place == .text or (reasoning and srv.think_close.len > 0)) request.loop_guard = srv.config.loop_guard;
    request.loop_stop = request.loop_guard and srv.config.loop_stop;
    if (place == .text or !reasoning) return; // no thought to close
    if ((budget > 0 or request.loop_guard) and srv.think_close.len > 0) {
        if (budget > 0) request.think_budget = @intCast(@min(budget, std.math.maxInt(u32)));
        request.think_close = srv.think_close;
        request.think_end = srv.think_close_end;
    }
    const required = fields.flag(f, "tool_call_required") orelse false;
    if (required and srv.config.tool_think_close and srv.info.capability(.thinking_budget))
        leaveRoom(request, srv.think_close, srv.think_close_end);
    // The answer quota is separate only on engines that enforce it.
    if (srv.info.capability(.answer_limit))
        thinking_reserve.apply(request, srv.config.thinking_reserve, room, srv.think_close_end);
    if (place == .header and request.think_end != null) request.think_prefix = srv.think_prefix;
}

/// A required or named call closes the think block early enough to leave room for the call.
fn leaveRoom(request: *api.Request, think_close: []const u32, think_end: ?u32) void {
    if (think_close.len == 0) return;
    const room = @max(256, request.max_tokens / 4);
    const cap = request.max_tokens -| room;
    request.think_budget = @max(1, if (request.think_budget > 0) @min(request.think_budget, cap) else cap);
    request.think_close = think_close;
    request.think_end = think_end;
}

fn effortBudget(config: anytype, effort: ?[]const u8) i64 {
    const e = effort orelse return config.thinking_budget;
    if ((std.mem.eql(u8, e, "minimal") or std.mem.eql(u8, e, "low")) and config.thinking_budget_low > 0) return config.thinking_budget_low;
    if (std.mem.eql(u8, e, "medium") and config.thinking_budget_medium > 0) return config.thinking_budget_medium;
    return config.thinking_budget;
}
