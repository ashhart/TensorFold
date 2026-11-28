//! After a chat reply, the next turn's shared prompt prefilled in the background, so that turn resumes past the reply.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const prompt_mod = @import("prompt.zig");
const images = @import("images.zig");
const chat = @import("chat.zig");
const log = @import("log.zig");
const Server = @import("server.zig").Server;
const Value = json.Value;

/// One background prompt pass and the arena holding its request until the engine finishes it.
const Pass = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    request: api.Request,

    fn event(ptr: *anyopaque, id: api.Id, e: *const api.Event) void {
        if (e.* != .finished) return;
        const p: *Pass = @ptrCast(@alignCast(ptr));
        live.untrack(p.io, id);
        var arena = p.arena;
        p.gpa.destroy(p);
        arena.deinit();
    }
};

/// Forgets begun (POST /v1/imprint/forget, the prompt cache flush), process-wide: a request reads it as it begins.
pub var forgets: std.atomic.Value(u64) = .init(0);

/// The warm passes the engine holds, by id, so that a forget can cancel them.
pub var live: Live = .{};

// Track through post-submit cancellation is atomic against forget: no tracked-unsubmitted gap remains.
var submissions: std.Io.Mutex = .init;

pub const Live = struct {
    mutex: std.Io.Mutex = .init,
    ids: std.ArrayList(api.Id) = .empty,
    gpa: std.mem.Allocator = std.heap.smp_allocator,

    pub fn track(l: *Live, io: std.Io, id: api.Id) !void {
        l.mutex.lockUncancelable(io);
        defer l.mutex.unlock(io);
        try l.ids.append(l.gpa, id);
    }

    pub fn untrack(l: *Live, io: std.Io, id: api.Id) void {
        l.mutex.lockUncancelable(io);
        defer l.mutex.unlock(io);
        if (std.mem.indexOfScalar(api.Id, l.ids.items, id)) |i| _ = l.ids.swapRemove(i);
    }
};

/// Queue a flush/drop while excluding warm submission until its caller says whether it proceeded or was withdrawn.
pub fn beginForget(srv: *Server, ask: *api.ImprintAsk) bool {
    submissions.lockUncancelable(srv.io);
    if (!srv.engine.imprintAsk(ask)) {
        submissions.unlock(srv.io);
        return false;
    }
    return true;
}

/// A taken operation forgets; a withdrawn one never did, so its waiting replies remain warm-eligible.
pub fn endForget(srv: *Server, proceeded: bool) void {
    if (proceeded) {
        _ = forgets.fetchAdd(1, .seq_cst);
        live.mutex.lockUncancelable(srv.io);
        var cancelled = live.ids;
        live.ids = .empty;
        live.mutex.unlock(srv.io);
        defer cancelled.deinit(live.gpa); // the engine's cancel runs outside the live-list lock
        for (cancelled.items) |id| srv.engine.cancel(id);
    }
    submissions.unlock(srv.io);
}

/// Whether the client sends reasoning back: its latest assistant message has `reasoning_content`.
pub fn echoesReasoning(messages: Value) bool {
    if (messages != .array) return false;
    var i = messages.array.len;
    while (i > 0) {
        i -= 1;
        const m = messages.array[i];
        if (m != .object) continue;
        const role = m.get("role") orelse continue;
        if (role != .string or !std.mem.eql(u8, role.string, "assistant")) continue;
        return m.get("reasoning_content") != null;
    }
    return false;
}

/// Prefill the conversation, the reply as its client will send it back and the next turn's opening (warm_turns).
pub fn reply(srv: *Server, input: chat.Input, message: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, structured: bool, began: u64) void {
    if (!srv.info.warm_turns or input.prompt != null or input.messages != .array) return;
    if (structured and srv.info.structured_states == .own) return; // its next turn reads states this pass cannot keep
    if (forgets.load(.seq_cst) != began) return; // a forget began while it ran: its next turn starts cold
    start(srv, input, message, reasoning, thinking, effort, prompt_len, began) catch |e| log.line("next turn: no background prefill ({s})", .{@errorName(e)});
}

fn start(srv: *Server, input: chat.Input, sent: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, began: u64) !void {
    const p = try srv.gpa.create(Pass);
    p.* = .{ .gpa = srv.gpa, .io = srv.io, .arena = .init(srv.gpa), .request = undefined };
    var handed = false;
    defer if (!handed) {
        p.arena.deinit();
        srv.gpa.destroy(p);
    };
    const a = p.arena.allocator();
    var message = sent;
    const r = reasoning orelse "";
    if (r.len > 0 and sent == .object and echoesReasoning(input.messages)) {
        const copy = try json.newObject(a);
        for (sent.object.keys(), sent.object.values()) |k, v| try copy.put(a, k, v);
        try copy.put(a, "reasoning_content", .{ .string = r });
        message = .{ .object = copy };
    }
    const clear = input.fields.get("clear_thinking");
    var cx: errors.Cx = .{ .a = a, .clear_thinking = if (clear != null and clear.? == .bool) clear.?.bool else null, .template_fields = input.fields };
    const asked = input.fields.get("reasoning_effort");
    cx.named_effort = @import("fields.zig").namedEffort(if (asked != null and asked.? == .string) asked.?.string else null, srv.effort_levels);
    const warm_prompt = try shared(srv, &cx, input, message, thinking, effort);
    var prompt = warm_prompt.ids;
    // an image conversation's pass holds its images as its turns did (data URLs only: no URL is fetched twice)
    const pictures = try images.expand(srv.info.vision, null, srv.text, &cx, .{ .array = warm_prompt.messages }, prompt, prompt.len);
    if (pictures) |x| prompt = x.ids;
    const clips = if (pictures == null) try @import("audio.zig").expand(srv.info.audio, &cx, .{ .array = warm_prompt.messages }, prompt, prompt.len) else null;
    if (clips) |x| prompt = x.ids;
    if (prompt.len == 0 or (srv.info.context_window > 0 and prompt.len >= srv.info.context_window)) return;
    const system_len = prompt_mod.systemPrefixLen(srv, &cx, .{ .array = warm_prompt.messages }, input.tools, prompt, thinking, effort);
    // its states count as the reply's request's: they supersede none of that turn's own until a later turn does
    p.request = .{ .prompt = prompt, .max_tokens = 0, .background = true, .born = @intCast(prompt_len), .history_len = @intCast(prompt.len), .rewind_len = if (pictures != null or clips != null) 0 else @intCast(prompt_mod.rewindLen(srv, &cx, .{ .array = warm_prompt.messages }, input.messages.array.len, input.tools, prompt, thinking, effort)), .chunks = try srv.chunks.request(a, prompt, system_len), .decode_spans = try prompt_mod.replySpans(srv, &cx, prompt) };
    p.request.scope = input.scope; // #2349: a scoped reply is kept in its own scope's store, never the shared one
    if (pictures) |x| {
        p.request.images = x.images;
        p.request.cache_key = x.cache_key;
    }
    if (clips) |x| {
        p.request.audios = x.audios;
        p.request.cache_key = x.cache_key;
    }
    // a salted conversation's pass keeps its states under the same salt (an engine keyed by tokens alone: no pass)
    if (input.cache_salt != 0) p.request.cache_key = if (srv.info.cache_salt) try @import("cache_salt.zig").salted(a, p.request.cacheKey(), input.cache_salt) else return;
    p.request.salted = input.cache_salt != 0;
    p.request.cache_salt = input.cache_salt;
    submissions.lockUncancelable(srv.io);
    defer submissions.unlock(srv.io);
    if (forgets.load(.seq_cst) != began) return;
    const id = srv.next_id.fetchAdd(1, .monotonic);
    try live.track(srv.io, id);
    srv.engine.submit(id, &p.request, .{ .ctx = p, .event = Pass.event }) catch |e| {
        live.untrack(srv.io, id);
        return e;
    };
    handed = true;
    if (forgets.load(.seq_cst) != began) srv.engine.cancel(id); // a forget began as it was made, past its cancels
}

/// The tokens every next user or tool turn shares: two renderings agree up to that turn's text.
fn shared(srv: *Server, cx: *errors.Cx, input: chat.Input, message: Value, thinking: bool, effort: ?[]const u8) !struct { ids: []const u32, messages: []Value } {
    var before = input.messages.array;
    var turn = message;
    if (input.prefill) { // the next turn holds the continued message and the reply as one
        before = before[0 .. before.len - 1];
        turn = try @import("prefill.zig").joined(cx.a, input.messages.array[before.len], message);
    }
    var ids: [2][]const u32 = undefined;
    var first: []Value = undefined;
    for ([_][]const u8{ "A", "B" }, &ids, 0..) |text, *out, i| {
        const list = try cx.a.alloc(Value, before.len + 2);
        @memcpy(list[0..before.len], before);
        list[before.len] = turn;
        const user = try json.newObject(cx.a);
        try user.put(cx.a, "role", .{ .string = "user" });
        try user.put(cx.a, "content", .{ .string = text });
        list[before.len + 1] = .{ .object = user };
        if (i == 0) first = list;
        out.* = try prompt_mod.renderIds(srv, cx, .{ .array = list }, input.tools, thinking, effort, true);
    }
    const n = std.mem.indexOfDiff(u32, ids[0], ids[1]) orelse return .{ .ids = &.{}, .messages = first };
    return .{ .ids = ids[0][0..n], .messages = first };
}
