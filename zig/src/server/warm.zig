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
pub const shadow_prefill = @import("shadow_prefill.zig");

/// Prepared Turn-1 prefix, rendered captures and exact input identity for barrier-verified EOS reuse.
pub const Prefix = struct {
    prompt_ids: []const u32 = &.{},
    capture: prompt_mod.WarmCapture = .{},
    system_len: usize = 0,
    system_shared: usize = 0,
    system_known: bool = false,
    rewind_len: usize = 0,
    has_media: bool = false,
    prompt_cache: bool = false,
    messages_ptr: usize = 0,
    messages_len: usize = 0,
    tools_ptr: usize = 0,
    tools_len: usize = 0,
    fields_ptr: usize = 0,
    thinking: bool = false,
    effort: ?[]const u8 = null,
    clear_thinking: ?bool = null,
    named_effort: ?[]const u8 = null,
    prefill: bool = false,
    bound: bool = false,

    /// Binds a prepared prefix to the exact `chat.Input` and template switches that produced it.
    pub fn bind(input: chat.Input, thinking: bool, effort: ?[]const u8, cx: *const errors.Cx, prompt_ids: []const u32, capture: prompt_mod.WarmCapture, sys: prompt_mod.SystemPrefix, rewind_len: usize, has_media: bool, prompt_cache: bool) Prefix {
        if (input.mongrel_kv != null or input.prompt != null or input.prefill or input.messages != .array) return .{};
        return .{
            .prompt_ids = prompt_ids,
            .capture = capture,
            .system_len = sys.len,
            .system_shared = sys.shared,
            .system_known = sys.known,
            .rewind_len = rewind_len,
            .has_media = has_media,
            .prompt_cache = prompt_cache,
            .messages_ptr = @intFromPtr(input.messages.array.ptr),
            .messages_len = input.messages.array.len,
            .tools_ptr = @intFromPtr(input.tools.ptr),
            .tools_len = input.tools.len,
            .fields_ptr = fieldsPtr(input.fields),
            .thinking = thinking,
            .effort = effort,
            .clear_thinking = cx.clear_thinking,
            .named_effort = cx.named_effort,
            .prefill = input.prefill,
            .bound = true,
        };
    }

    /// True iff `p` was produced from the exact same input messages, tools, fields and template switches.
    pub fn matches(p: Prefix, input: chat.Input, thinking: bool, effort: ?[]const u8, cx: *const errors.Cx) bool {
        if (!p.bound or p.prefill or input.prefill or input.prompt != null or input.messages != .array) return false;
        if (@intFromPtr(input.messages.array.ptr) != p.messages_ptr or input.messages.array.len != p.messages_len) return false;
        if (@intFromPtr(input.tools.ptr) != p.tools_ptr or input.tools.len != p.tools_len) return false;
        if (fieldsPtr(input.fields) != p.fields_ptr) return false;
        if (p.thinking != thinking or p.clear_thinking != cx.clear_thinking) return false;
        return optStrEq(p.effort, effort) and optStrEq(p.named_effort, cx.named_effort);
    }
};

/// Diagnostic reuse counters for differential verification tests.
pub const Stats = struct {
    suffix_reused: usize = 0,
    system_reused: bool = false,
    rewind_reused: bool = false,
};

fn fieldsPtr(v: Value) usize {
    return if (v == .object) @intFromPtr(v.object) else 0;
}

fn optStrEq(a: ?[]const u8, b: ?[]const u8) bool {
    if (a == null and b == null) return true;
    if (a == null or b == null) return false;
    return std.mem.eql(u8, a.?, b.?);
}

/// One background prompt pass and the arena holding its request until the engine finishes it.
const Pass = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    request: api.Request,

    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        if (e.* != .finished) return;
        const p: *Pass = @ptrCast(@alignCast(ptr));
        var arena = p.arena;
        p.gpa.destroy(p);
        arena.deinit();
    }
};

/// Whether the client sends reasoning back: its latest assistant message, past reasoning-free tool calls, has it.
pub fn echoesReasoning(messages: Value) bool {
    return shouldEchoReasoning(messages, null);
}

/// Like `echoesReasoning`, also honoring explicit `clear_thinking: false` when no prior assistant exists (Turn 1).
pub fn shouldEchoReasoning(messages: Value, clear_thinking: ?bool) bool {
    if (messages != .array) return false;
    var seen = false;
    var i = messages.array.len;
    while (i > 0) {
        i -= 1;
        const m = messages.array[i];
        if (m != .object) continue;
        const role = m.get("role") orelse continue;
        if (role != .string or !std.mem.eql(u8, role.string, "assistant")) continue;
        if (m.get("reasoning_content") != null) return true;
        // #12580: a tool call made without reasoning has none to echo, so an earlier assistant message decides
        if (!callsTools(m)) return false;
        seen = true;
    }
    return !seen and clear_thinking == false;
}

fn callsTools(m: Value) bool {
    const calls = m.get("tool_calls") orelse return false;
    return calls == .array and calls.array.len > 0;
}

/// Opt-in shadow-prefill branch matching whether Turn 2 echoes or strips reasoning.
pub fn shadowBranchFor(messages: Value, clear_thinking: ?bool) shadow_prefill.BranchMode {
    return if (shouldEchoReasoning(messages, clear_thinking)) .keep_reply else .stripped_think;
}

/// Prefill the conversation, the reply as its client will send it back and the next turn's opening (warm_turns).
pub fn reply(srv: *Server, input: chat.Input, message: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, structured: bool) void {
    replyWithStats(srv, input, message, reasoning, thinking, effort, prompt_len, structured, .{}, null);
}

/// Like `reply`, reusing Turn 1's barrier-verified rendered prefix and exact metadata when bound to `input`.
pub fn replyWith(srv: *Server, input: chat.Input, message: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, structured: bool, cached: Prefix) void {
    replyWithStats(srv, input, message, reasoning, thinking, effort, prompt_len, structured, cached, null);
}

/// Like `replyWith`, optionally reporting exact reuse statistics for differential tests.
pub fn replyWithStats(srv: *Server, input: chat.Input, message: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, structured: bool, cached: Prefix, stats: ?*Stats) void {
    if (!srv.info.warm_turns or input.mongrel_kv != null or input.prompt != null or input.messages != .array) return;
    if (structured and srv.info.structured_states == .own) return; // its next turn reads states this pass cannot keep
    start(srv, input, message, reasoning, thinking, effort, prompt_len, cached, stats) catch |e| log.line("next turn: no background prefill ({s})", .{@errorName(e)});
}

fn start(srv: *Server, input: chat.Input, sent: Value, reasoning: ?[]const u8, thinking: bool, effort: ?[]const u8, prompt_len: usize, cached: Prefix, stats: ?*Stats) !void {
    const p = try srv.gpa.create(Pass);
    p.* = .{ .gpa = srv.gpa, .arena = .init(srv.gpa), .request = undefined };
    var handed = false;
    defer if (!handed) {
        p.arena.deinit();
        srv.gpa.destroy(p);
    };
    const a = p.arena.allocator();
    const clear = input.fields.get("clear_thinking");
    const clear_thinking: ?bool = if (clear != null and clear.? == .bool) clear.?.bool else null;
    var message = sent;
    const r = reasoning orelse "";
    if (r.len > 0 and sent == .object and shouldEchoReasoning(input.messages, clear_thinking)) {
        const copy = try json.newObject(a);
        for (sent.object.keys(), sent.object.values()) |k, v| try copy.put(a, k, v);
        try copy.put(a, "reasoning_content", .{ .string = r });
        message = .{ .object = copy };
    }
    var cx: errors.Cx = .{ .a = a, .clear_thinking = clear_thinking, .template_fields = input.fields };
    const asked = input.fields.get("reasoning_effort");
    cx.named_effort = @import("fields.zig").namedEffort(if (asked != null and asked.? == .string) asked.?.string else null, srv.effort_levels);
    const can_reuse = cached.matches(input, thinking, effort, &cx) and !cached.has_media and srv.info.vision == null and srv.info.audio == null;
    const warm_prompt = try shared(srv, &cx, input, message, thinking, effort, if (can_reuse) cached else .{}, stats);
    var prompt = warm_prompt.ids;
    // an image conversation's pass holds its images as its turns did (data URLs only: no URL is fetched twice)
    const pictures = try images.expandWithLimits(srv.info.vision, null, srv.text, &cx, .{ .array = warm_prompt.messages }, prompt, prompt.len, srv.imageLimitsFor(input.image_bytes, input.image_picture), srv.imageCache());
    if (pictures) |x| prompt = x.ids;
    const clips = if (pictures == null) try @import("audio.zig").expand(srv.info.audio, &cx, .{ .array = warm_prompt.messages }, prompt, prompt.len) else null;
    if (clips) |x| prompt = x.ids;
    if (prompt.len == 0 or (srv.info.context_window > 0 and prompt.len >= srv.info.context_window)) return;
    const no_media = can_reuse and pictures == null and clips == null;
    const system_len = resolveSystemLen(srv, &cx, .{ .array = warm_prompt.messages }, input.tools, prompt, thinking, effort, if (no_media) cached else .{}, stats);
    const rewind_len: u32 = if (pictures != null or clips != null) 0 else @intCast(resolveRewindLen(srv, &cx, .{ .array = warm_prompt.messages }, input.messages.array.len, input.tools, prompt, thinking, effort, if (no_media) cached else .{}, stats));
    // its states count as the reply's request's: they supersede none of that turn's own until a later turn does
    p.request = .{ .prompt = prompt, .max_tokens = 0, .background = true, .born = @intCast(prompt_len), .history_len = @intCast(prompt.len), .rewind_len = rewind_len, .chunks = try srv.chunks.request(a, prompt, system_len), .decode_spans = try prompt_mod.replySpans(srv, &cx, prompt) };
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
    const id = srv.next_id.fetchAdd(1, .monotonic);
    try srv.engine.submit(id, &p.request, .{ .ctx = p, .event = Pass.event });
    handed = true;
}

/// Proven exact reuse of `systemPrefixLen` when `prompt` agrees with Turn 1 through the first mismatch index.
fn resolveSystemLen(srv: *Server, cx: *errors.Cx, messages: Value, tools: []const Value, prompt: []const u32, thinking: bool, effort: ?[]const u8, cached: Prefix, stats: ?*Stats) usize {
    if (cached.bound and cached.system_known and cached.system_shared < cached.prompt_ids.len and
        prompt.len > cached.system_shared and std.mem.eql(u32, prompt[0 .. cached.system_shared + 1], cached.prompt_ids[0 .. cached.system_shared + 1]))
    {
        if (stats) |s| s.system_reused = true;
        return cached.system_len;
    }
    return prompt_mod.systemPrefixLen(srv, cx, messages, tools, prompt, thinking, effort);
}

/// Computes exact `rewindLen`, reusing Turn 1's probed barrier when real probed Jinja text proves match.
fn resolveRewindLen(srv: *Server, cx: *errors.Cx, messages: Value, real_count: usize, tools: []const Value, prompt: []const u32, thinking: bool, effort: ?[]const u8, cached: Prefix, stats: ?*Stats) usize {
    // an engine that keeps no rewind cut is sent none: the render is the one every request pays for it
    if (!srv.info.effectiveRewindCuts()) return 0;
    if (cached.bound and cached.prompt_cache) {
        var reused = false;
        const len = prompt_mod.rewindLenWithPrefix(srv, cx, messages, real_count, tools, prompt, thinking, effort, cached.prompt_ids, cached.rewind_len, cached.capture.rewind_hist_rend, cached.capture.rewind_hist_ids, &reused);
        if (stats) |s| s.rewind_reused = reused;
        return len;
    }
    return prompt_mod.rewindLen(srv, cx, messages, real_count, tools, prompt, thinking, effort);
}

/// Tokens shared by the next user or tool turn: two real-history renders agree up to its text or role.
fn shared(srv: *Server, cx: *errors.Cx, input: chat.Input, message: Value, thinking: bool, effort: ?[]const u8, cached: Prefix, stats: ?*Stats) !struct { ids: []const u32, messages: []Value } {
    var before = input.messages.array;
    var turn = message;
    if (input.prefill) { // the next turn holds the continued message and the reply as one
        before = before[0 .. before.len - 1];
        turn = try @import("prefill.zig").joined(cx.a, input.messages.array[before.len], message);
    }
    const calls = turn.get("tool_calls") orelse .null;
    const call: ?Value = if (calls == .array and calls.array.len > 0) calls.array[0] else null;
    var ids: [2][]const u32 = undefined;
    var first: []Value = undefined;
    const hist_rend = if (cached.bound) cached.capture.hist_rend else @import("model_text.zig").Rendered{ .text = "" };
    const hist_ids = if (cached.bound) cached.capture.hist_ids else &[_]u32{};
    for ([_][]const u8{ "A", "B" }, &ids, 0..) |text, *out, i| {
        const list = try cx.a.alloc(Value, before.len + 2);
        @memcpy(list[0..before.len], before);
        list[before.len] = turn;
        // after calls the next turn may open as a tool result, whose role a template can render apart from a user's
        list[before.len + 1] = try probe(cx.a, text, if (i == 1) call else null);
        if (i == 0) first = list;
        var reused = false;
        out.* = try prompt_mod.renderIdsWithPrefix(srv, cx, .{ .array = list }, input.tools, thinking, effort, true, hist_rend, hist_ids, &reused);
        if (reused) if (stats) |s| {
            s.suffix_reused += 1;
        };
    }
    const n = std.mem.indexOfDiff(u32, ids[0], ids[1]) orelse return .{ .ids = &.{}, .messages = first };
    return .{ .ids = ids[0][0..n], .messages = first };
}

/// The next turn's opening message: a user's text, or the result of `call` when one is given.
fn probe(a: std.mem.Allocator, text: []const u8, call: ?Value) !Value {
    const m = try json.newObject(a);
    try m.put(a, "role", .{ .string = if (call == null) "user" else "tool" });
    if (call) |c| if (c.get("id")) |id| try m.put(a, "tool_call_id", id);
    try m.put(a, "content", .{ .string = text });
    return .{ .object = m };
}
