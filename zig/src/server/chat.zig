//! One reply, as ``ChatApp.chat`` makes it: render, submit to the engine, stream text, reasoning and calls.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const fields_mod = @import("fields.zig");
const reply_text = @import("reply_text.zig");
const recipient_reply = @import("recipient_reply.zig");
const tool_stream = @import("tool_stream.zig");
const prompt_mod = @import("prompt.zig");
const images = @import("images.zig");
const log = @import("log.zig");
const cached_tokens = @import("cached_tokens.zig");
const ids = @import("ids.zig");
const clock = @import("clock.zig");
const wait = @import("wait_reason.zig");
const refusals = @import("refusals.zig");
const server_mod = @import("server.zig");
const Server = server_mod.Server;
const Mailbox = @import("mailbox.zig").Mailbox;
const copy_codec = @import("copy_codec.zig");
const StopHook = @import("stop_hook.zig").StopHook;
const engine_refusal = @import("engine_refusal.zig");
const witness_reply = @import("witness_reply.zig");
const workspace = @import("workspace.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;
pub const Prompt = union(enum) { text: []const u8, ids: []const u32 };
/// What a route hands the reply: Python's chat() arguments.
pub const Input = struct {
    usage: ?*@import("slide_usage_stream.zig").Scope = null,
    /// The client itself asked for thinking off (no server, template or route default counts): it must be honored.
    explicit_off: bool = false,
    learns: bool = false, // automatic learning may take this turn (auth_scope.learnsFrom): set by the route
    trace: ?*@import("request_trace.zig").Trace = null, // the request's journal records; null when the journal is off
    /// The server's request (a compaction summary, a lesson's wording) never takes --instruct-sampling's set.
    own: bool = false,
    messages: Value = .{ .array = &.{} },
    /// Original request history for the loop guard, before template-only turns; null uses messages.
    logical_messages: ?Value = null,
    tools: []const Value = &.{},
    prompt: ?Prompt = null,
    workspace: ?workspace.Request = null,
    max_tokens: ?i64 = null,
    temperature: f64 = 0,
    /// The sampling fields: the request's own (``k in body``), its thinking switches and ``tool_call_required``.
    fields: Value,
    /// This reply's index among the request's ``n`` choices (``choices``); choice 0 keeps the request's seed.
    choice: u32 = 0,
    choices: u32 = 1,
    choice_seed: ?*server_mod.ChoiceSeed = null,
    /// #2349: the handover scope this request runs in, checked by its token (0: the shared cache).
    scope: u64 = 0,
    /// The reply's id as its client gets it, so the server's lines for the request carry the same id.
    id: []const u8 = "",
    /// POST /v1/requests/{id}/cancel's flag (cancel_ids.zig); a server-made request has none.
    cancel: ?*const std.atomic.Value(bool) = null,
    /// ``logprobs: true`` with this many ``top_logprobs``; null: not asked.
    logprobs: ?u8 = null,
    /// ``/v1/completions``' ``prompt_logprobs``: rows for the prompt with this many alternatives; null: not asked.
    prompt_logprobs: ?u8 = null,
    /// Prompt cache salt (cache_salt.zig): hash, 0 for none; kept states serve only their own salt.
    cache_salt: u64 = 0,
    /// ``keep_seconds`` under --confidential-keep-seconds: seconds this request's kept states live; 0: no keep.
    keep_seconds: u32 = 0,
    /// ``echo: true`` on ``/v1/completions``: the reply's text and legacy logprobs start with the prompt's own.
    echo: bool = false,
    /// ``echo`` with ``max_tokens: 0``: draw one token and drop it, returning the prompt alone.
    prompt_only: bool = false,
    /// ``kept_probs`` adds the sampler's kept set and probabilities to each logprob entry (kept_probs.zig).
    kept_probs: bool = false,
    /// The reply's end tokens when they are not only the model's: a FIM reply also ends at its FIM end tokens.
    eos: ?[]const u32 = null,
    /// Client's grammar field name (text.format, output_config.format); null on chat and completions.
    format: ?[]const u8 = null,
    /// Route-specific encoded image byte override (OCR); null uses the server's configured vision limits.
    image_bytes: ?images.ByteLimits = null,
    /// Route-specific decoded image limit override (OCR); null uses the server's configured vision limits.
    image_picture: ?@import("core").picture.Limits = null,
    /// With a known window, the reply may fill all the room the prompt leaves; max_tokens otherwise.
    fill_room: bool = false,
    /// ``"execution_witness": true``: the reply binds the witness, its prompt, resolved request and tokens.
    execution_witness: bool = false,
    /// Continue the final assistant message (continue_final_message or a Messages prefill): prefill.zig.
    prefill: bool = false,
    session_id: ?[]const u8 = null, // the body's "session_id" (session_park_live.zig)
    /// Validated Mindfall MongrelKV staged page (arena-owned; null for all standard requests).
    mongrel_kv: ?*const @import("mongrelkv").StagedPage = null,
    /// True for sparse-SWA MKKV pages so kept states are never written into the shared prefix cache.
    mongrel_kv_disable_cache_write: bool = false,

    /// The prompt rows the engine computes: ``prompt_logprobs``' alternatives, or echo's ``logprobs`` when more.
    pub fn promptRows(input: Input) ?u8 {
        const echoed: ?u8 = if (input.echo) input.logprobs else null;
        const asked = input.prompt_logprobs orelse return echoed;
        return @max(asked, echoed orelse 0);
    }
};

/// A streamed piece: content text (a string) or a delta object (reasoning or tool calls).
pub const Sink = struct {
    ctx: *anyopaque,
    stream_event: ?*const fn (*anyopaque, @import("core").stream_tool.StreamEvent) error{Closed}!void = null,
    call: *const fn (ctx: *anyopaque, delta: Value) error{Closed}!void,
    /// Called only after admission, with cancellation and mailbox draining already guarded.
    begin: ?*const fn (ctx: *anyopaque, prompt_len: usize) error{Closed}!void = null,
    tokens: ?*const fn (ctx: *anyopaque, offset: usize, ids: []const u32) error{Closed}!void = null,
    /// Prompt progress for ``return_progress`` requests; null: the stream shows none and the engine sends none.
    progress: ?*const fn (ctx: *anyopaque, p: api.Progress) error{Closed}!void = null,
};

pub const Reply = struct {
    /// Provenance stays independent of optional runtime diagnostics.
    remote_prefix: bool = false,

    content: []const u8,
    stop_sequence: ?[]const u8,
    reasoning: ?[]const u8,
    tool_calls_streamed: bool,
    incremental_tools: bool = false,
    incremental_complete: u32 = 0,
    native_tool_format: bool = false,
    native_calls: ?[]Value = null,
    native_cut_calls: bool = false, // a native parser's calls were cut by the token cap: finish_reason stays length
    native_cut_call: ?*json.Object = null, // a native bare parser's last call came from open-envelope cap recovery
    finish_reason: []const u8,
    prompt_tokens: usize,
    cached_tokens: usize,
    cache_ticket: ?api.CacheTicket = null,
    completion_tokens: usize,
    reasoning_tokens: usize,
    runtime: Value,
    speculative: Value,
    /// Prepared Turn-1 prefix bound to its input for barrier-verified EOS suffix reuse.
    warm_prefix: @import("warm.zig").Prefix = .{},
    /// The template switches the prompt was rendered with (the next turn's prefill renders with them too).
    thinking: bool = false,
    effort: ?[]const u8 = null,
    /// ``choices[0].logprobs`` (prose, reasoning and call entries) for a request that asked; null otherwise.
    logprobs: ?Value = null,
    /// The tokens and target rows ``logprobs`` are projected from, once the route's tool policy is final.
    probability_rows: ?@import("logprob_parts.zig").Capture = null,
    /// For a token stream, each ``logprobs`` entry's raw token position, in the same shape; null otherwise.
    logprob_positions: ?Value = null,
    /// The request journal's timings (never sent): admission wait, receipt to first token, decode tokens a second.
    queued_s: f64 = 0,
    ttft_s: ?f64 = null,
    decode_tps: f64 = 0,
    /// ``choices[0].prompt_logprobs`` (vLLM's form) for a request that asked; null otherwise.
    prompt_logprobs: ?Value = null,
    /// Engine rows after the first prompt token, for a request that asked (completion_echo.zig).
    prompt_rows: ?[]const api.LogprobRow = null,
    loop_stop: ?u32 = null, // the loop period when --loop-guard-stop ended the reply in its reasoning
    reasoning_recovered: bool = false, // ended at its end token in an unclosed think block: content repeats it
    execution_witness: ?Value = null, // the reply binding, when the request asked (witness_reply.zig)
    structured: bool = false, // its request carried a grammar ("strict" tools, response_format, guided_*)

    pub fn exactMode(reply: *const Reply) []const u8 {
        return if (reply.remote_prefix) "remote_prefix" else "exact";
    }
};

pub const Failure = error{ Refused, Cancelled, Failed, OutOfMemory };
const nowNs = clock.nowNs;
const seconds = clock.seconds;

fn extractMsgText(a: Allocator, msg: Value) ?[]const u8 {
    const content = msg.field("content") orelse return null;
    if (content == .string) {
        const t = std.mem.trim(u8, content.string, " \t\r\n");
        return if (t.len > 0) t else null;
    }
    if (content == .array) {
        var buf: std.ArrayList(u8) = .empty;
        for (content.array) |part| {
            if (part.strField("text")) |s| {
                if (buf.items.len > 0) buf.append(a, '\n') catch return null;
                buf.appendSlice(a, s) catch return null;
            }
        }
        const t = std.mem.trim(u8, buf.items, " \t\r\n");
        return if (t.len > 0) t else null;
    }
    return null;
}

/// Extracts the trimmed text of the latest user message for the Folded Memory Weights neural gate.
fn lastUserText(a: Allocator, messages: Value) ?[]const u8 {
    if (messages != .array or messages.array.len == 0) return null;
    var i = messages.array.len;
    while (i > 0) {
        i -= 1;
        const msg = messages.array[i];
        const role = msg.strField("role") orelse continue;
        if (!std.mem.eql(u8, role, "user")) continue;
        return extractMsgText(a, msg);
    }
    return null;
}

const Exchange = struct {
    prev_assistant: ?[]const u8 = null,
    user: []const u8,
};

/// Extracts the latest `(prev_assistant, user)` exchange for v6 implicit multi-turn correction learning.
fn lastExchange(a: Allocator, messages: Value) ?Exchange {
    if (messages != .array or messages.array.len == 0) return null;
    var i = messages.array.len;
    var user_idx: ?usize = null;
    var user_txt: []const u8 = "";
    while (i > 0) {
        i -= 1;
        const msg = messages.array[i];
        const role = msg.strField("role") orelse continue;
        if (std.mem.eql(u8, role, "user")) {
            user_txt = extractMsgText(a, msg) orelse return null;
            user_idx = i;
            break;
        }
    }
    const ui = user_idx orelse return null;
    var prev_asst: ?[]const u8 = null;
    var j = ui;
    while (j > 0) {
        j -= 1;
        const msg = messages.array[j];
        const role = msg.strField("role") orelse continue;
        if (std.mem.eql(u8, role, "assistant")) {
            prev_asst = extractMsgText(a, msg);
            break;
        }
    }
    return .{ .prev_assistant = prev_asst, .user = user_txt };
}

test "Server recovery: token staging allocation failure, a lost event or short rows end the loop without consuming tokens" {
    for (0..4) |fail_index| { // 2: an event the mailbox lost; 3: a chunk with no logprob rows
        var m: Mailbox = .{ .io = std.testing.io, .gpa = std.testing.allocator, .finished = true, .oom = fail_index == 2 };
        defer m.deinit();
        try m.tokens.append(std.testing.allocator, 42);
        try m.chunks.append(std.testing.allocator, 1);
        if (fail_index != 3) try m.rows.append(std.testing.allocator, .{ .token = 42, .logprob = -1 });
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        var g: Generation = undefined;
        g.a = failing.allocator();
        g.box = &m;
        g.chunk_index = 0;
        g.consumed = 0;
        g.lp = .{};
        const Gone = struct {
            pub fn check(_: @This()) bool {
                return false;
            }
        };
        try std.testing.expectError(if (fail_index == 3) error.Failed else error.OutOfMemory, g.loop(Gone{}));
        try std.testing.expectEqual(@as(usize, 0), g.consumed);
        try std.testing.expectEqual(@as(usize, 0), g.chunk_index);
    }
}

test "Server keepalive: chunks that are always waiting still let a silent stream beat, and a fresh write keeps it quiet" {
    const gpa = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const srv = try gpa.create(Server);
    defer gpa.destroy(srv);
    srv.io = std.testing.io;
    // a reply whose text shows nothing yet (a long hidden think): every pass finds a chunk, none writes a byte
    for ([_]i96{ 10 * std.time.ns_per_s, 0 }) |silent| {
        var m: Mailbox = .{ .io = std.testing.io, .gpa = gpa, .finished = true };
        defer m.deinit();
        for (0..8) |i| {
            try m.tokens.append(gpa, ' ');
            try m.chunks.append(gpa, i + 1);
        }
        m.unread.store(8, .monotonic);
        var g: Generation = undefined;
        g.srv = srv;
        g.a = arena.allocator();
        g.box = &m;
        g.chunk_index = 0;
        g.consumed = 0;
        g.lp = null;
        g.return_progress = false;
        g.asked = null;
        g.deadline_ns = null;
        g.engine_done = false;
        g.reason = "stop"; // the chunks are only drained: the gate is what this checks
        g.wrote_ns = clock.nowNs(std.testing.io) - silent;
        const Gone = struct {
            beats: *u32,
            pub fn check(_: @This()) bool {
                return false;
            }
            pub fn beat(s: @This(), silent_ns: i96) error{Closed}!bool {
                if (silent_ns < std.time.ns_per_s) return false;
                s.beats.* += 1;
                return true;
            }
        };
        var beats: u32 = 0;
        try g.loop(Gone{ .beats = &beats });
        try std.testing.expect(g.engine_done);
        try std.testing.expectEqual(@as(usize, 8), g.consumed);
        try std.testing.expectEqual(@as(u32, 0), m.unread.load(.monotonic));
        // one keepalive once silent for the period, then the beat's own write restarts the count
        try std.testing.expectEqual(@as(u32, if (silent > 0) 1 else 0), beats);
    }
}

/// A request rendered and checked but not submitted; it holds the preparing count until generate or release.
pub const Prepared = struct {
    input: Input,
    request: api.Request,
    prompt_len: usize,
    received: i96,
    thinking: bool,
    reasoning: bool, // thinking on a model with Info.reasoning: the reply splits off its reasoning block
    effort: ?[]const u8,
    sampled: bool, // a sampling config, which the reply labels "exact"; greedy otherwise
    drafts: bool,
    token_ids: bool,
    stops: fields_mod.Stops,
    preparing: bool,
    frames: []const ?api.Size = &.{}, // each image part's tower input size, in part order (prompt.Rendered.frames)
    deadline_ns: ?i96 = null, // "deadline_s": the server ends the reply there itself (finish_reason "deadline")
    warm_prefix: @import("warm.zig").Prefix = .{},
};

/// Render ``input`` and run every check that can refuse it, before anything reaches the client or the engine.
pub fn prepare(srv: *Server, cx: *Cx, initial: Input, gone: anytype) Failure!Prepared {
    const a = cx.a;
    var input = initial;
    if (initial.workspace != null and srv.config.compact_at != null) return cx.refuse("workspace completions cannot be used with --compact-at");
    const io = srv.io;
    const received = nowNs(io);
    const f = input.fields;
    const prewarm = try @import("tool_boilerplate_draft.zig").enabled(cx, f);
    try @import("tool_loop_guard.zig").validate(cx, f);
    const stops_opt = try fields_mod.stopOptions(cx, f);
    var limit: i64 = @max(1, if (input.max_tokens) |m| (if (m != 0) m else srv.config.default_max_tokens) else srv.config.default_max_tokens);
    const priority = f.get("priority");
    const background = prompt_mod.isTitle(input.messages, input.tools.len > 0) or
        (priority != null and priority.? == .string and std.mem.eql(u8, priority.?.string, "background")) or
        (priority == null and @import("server.zig").namedBackground(srv.config, f));
    const preparing = !background;
    if (preparing) _ = srv.preparing.fetchAdd(1, .acq_rel);
    errdefer srv.release(preparing, null);
    if (gone.check()) return error.Cancelled;
    var pending: ?workspace.Pending = null;
    defer if (pending) |*p| p.deinit();
    if (input.workspace) |*call| {
        const base = if (call.op == .warm) "" else input.prompt.?.text;
        pending = try workspace.resolve(srv, cx, call.*, base, gone);
        call.revision = pending.?.revision;
        input.prompt = .{ .ids = pending.?.revision.manifest.prompt };
    }
    // a continued final message thinks only when the request turns thinking on: the server's default is off for it
    const mk_active = input.mongrel_kv != null;
    const thinking = !mk_active and input.prompt == null and (fields_mod.flag(f, "enable_thinking") orelse (srv.config.enable_thinking and !input.prefill));
    const instruct = input.prompt == null and !thinking and !input.own; // a client's chat with thinking off may take --instruct-sampling's set
    const reasoning = !mk_active and (thinking or (srv.markers.optional and input.prompt == null)) and srv.info.capability(.reasoning) and (srv.text.vtable.format != .kimi or input.prompt == null); // the prompt renders `thinking`; the reply reads `reasoning`
    const asked = if (mk_active) null else if (f.get("reasoning_effort")) |e| (if (e == .string) e.string else null) else null;
    const effort = if (mk_active) null else srv.effortFor(asked);
    cx.named_effort = if (input.prompt == null) fields_mod.namedEffort(asked, srv.effort_levels) else null; // a raw prompt has no template
    cx.clear_thinking = fields_mod.flag(f, "clear_thinking");
    cx.template_fields = f;
    try srv.admitToolChoice(cx, f, input.tools.len > 0); // before the prompt renders: nothing to undo
    var warm_cap: prompt_mod.WarmCapture = .{};
    const rendered = try prompt_mod.prepareWithCapture(srv, cx, input, thinking, effort, if (srv.info.warm_turns and input.prompt == null and !input.prefill) &warm_cap else null);
    try @import("prompt_budget.zig").ids(cx, rendered.ids.len);
    if (gone.check()) return error.Cancelled;
    if (rendered.ids.len == 0) return cx.refuse("rendered prompt is empty");
    const window: i64 = srv.info.context_window;
    const mk_prefix: i64 = if (input.mongrel_kv) |mk_st|
        @as(i64, mk_st.pos_offset) + @as(i64, mk_st.n_tokens)
    else
        0;
    const n: i64 = @as(i64, @intCast(rendered.ids.len)) + mk_prefix;
    if (window > 0) {
        const room = window - n;
        if (room < 1) return cx.fail(.context_length, "{s} {d} tokens{s}, but the rendered prompt has {d} tokens and leaves no room for a reply, which exceeds the context window. Compact or shorten the conversation.", .{ errors.context_limit, window, if (srv.info.capability(.context_fitted)) ", the most this server's memory budget fits" else "", n });
        if (!srv.config.clamp_max_tokens and input.max_tokens != null and limit > room) return cx.fail(.context_length, "{s} {d} tokens, but the rendered prompt has {d} tokens and requests {d} reply tokens, which exceeds the context window. Reduce the prompt to at most {d} prompt tokens or request at most {d} reply tokens, including chat template and thinking tokens.", .{ errors.context_limit, window, n, limit, @max(0, window - limit), room });
        limit = if (input.fill_room) room else @min(limit, room);
    }
    const sys_prefix: prompt_mod.SystemPrefix = if (input.prompt != null) .{} else prompt_mod.systemPrefixRawLen(srv, cx, input.messages, input.tools, rendered.ids, thinking, effort);
    const system_len: usize = sys_prefix.len;
    var shared: std.ArrayList(u32) = .empty;
    if (system_len > 0) for ([_]i64{ @as(i64, @intCast(system_len)) - 2048, @as(i64, @intCast(system_len)) - 512, @intCast(system_len) }) |cut| {
        if (cut >= 512) try shared.append(a, @intCast(cut));
    };
    if (input.workspace) |call| if (call.revision) |revision| {
        if (revision.manifest.base_prefix_end > 0) try shared.append(a, revision.manifest.base_prefix_end);
        for (revision.manifest.files) |file| try shared.append(a, file.prompt_end);
    };
    var sampling = try srv.resolveChoiceSampling(cx, f, input.temperature, rendered.ids, instruct, input.choice_seed);
    if (sampling) |*s| s.seed = @import("choices.zig").seedOf(s.seed, input.choice); // choice 0: the seed as is
    const draft_field = f.get("draft");
    const drafts = !mk_active and srv.config.use_drafts and !(draft_field != null and draft_field.? == .bool and !draft_field.?.bool);
    const patterns = if (prewarm and drafts and input.tools.len > 0) blk: {
        const module = @import("tool_boilerplate_draft.zig");
        const draft = try a.create(module.Draft);
        draft.* = try module.Draft.init(a, input.tools, copy_codec.of(&srv.text), .{ .enabled = true });
        break :blk if (draft.count > 0) draft.proposer() else null;
    } else null;
    // checked whether or not this request drafts, so a malformed list is refused the same way either way
    const draft_ids = try @import("replay_tokens.zig").parse(cx, f, @intCast(srv.text.vocabSize()));
    var request: api.Request = .{
        .prompt = rendered.ids,
        .max_tokens = @intCast(@min(limit, std.math.maxInt(u32))),
        .sampling = sampling,
        .penalties = try srv.resolvePenalties(cx, f, instruct),
        .eos = if (stops_opt.ignore_eos) &.{} else input.eos orelse srv.eos,
        .drafts = drafts,
        .draft_token_ids = if (drafts) draft_ids else &.{},
        .draft_patterns = patterns,
        .background = background,
        .history_len = @intCast(rendered.history_len),
        .rewind_len = @intCast(rendered.rewind_len),
        .user_end = @intCast(rendered.user_end),
        .shared_prefixes = shared.items,
        .message_starts = rendered.message_starts,
        .reasoning_open_at = rendered.reasoning_open_at,
        .reasoning_open_token = if (reasoning) srv.think_open_id else null,
        // a cut before the conversation's own text: fresh sessions resume their whole harness
        .chunks = try srv.chunks.request(a, rendered.ids, system_len),
        // from the tokens alone, for every request: cached states are keyed by tokens
        .decode_spans = try prompt_mod.replySpans(srv, cx, rendered.ids),
        .tools_json = if (input.tools.len > 0) try json.stringify(a, .{ .array = @constCast(input.tools) }, .{ .ascii = false }) else "",
        .decide = if (input.prompt == null and !background) prompt_mod.decideOf(srv, rendered.ids) else null,
        .images = rendered.images,
        .audios = rendered.audios,
        .cache_key = rendered.cache_key,
        .scope = input.scope,
        .mongrel_kv = input.mongrel_kv,
        .mongrel_kv_disable_cache_write = input.mongrel_kv_disable_cache_write,
    };
    // the latest user turn as a memory query, only for an engine serving learning: off, no extra encode
    if (srv.info.folded_memory and input.prompt == null and !background and !input.own) {
        if (lastUserText(a, input.messages)) |q_text| {
            if (srv.text.encode(a, q_text, false)) |q_ids| {
                request.memory_query = q_ids;
            } else |_| {}
        }
        if (srv.empty_system_prefix.len > 0 and rendered.ids.len > srv.empty_system_prefix.len and
            std.mem.eql(u32, rendered.ids[0..srv.empty_system_prefix.len], srv.empty_system_prefix))
        {
            request.memory_strip = @intCast(srv.empty_system_prefix.len);
        }
    }
    const salt = if (input.cache_salt != 0) input.cache_salt else cx.cache_salt;
    if (salt != 0 and (!mk_active or srv.info.cache_salt)) request.cache_key = try @import("cache_salt.zig").key(srv, cx, request.cacheKey(), salt);
    request.salted = salt != 0;
    request.cache_salt = salt;
    request.keep_s = input.keep_seconds;
    var handoff_why: []const u8 = ""; // kv_transfer_params.mcdma_handoff: the state is exported, one token drawn
    request.handoff = @import("handoff_param.zig").parse(f, &handoff_why) catch return cx.refuse(handoff_why);
    if (request.handoff != null and input.max_tokens != null and input.max_tokens.? > 1)
        return cx.refuse("kv_transfer_params.mcdma_handoff: max_tokens/max_completion_tokens must be at most 1; this request exports a prompt state");
    if (request.handoff != null) request.max_tokens = @min(request.max_tokens, 1);
    try srv.checkFeatures(cx, f, input.tools.len > 0, reasoning, if (input.prompt == null) rendered.ids else &.{}, input.tools, &request);
    server_mod.nameStructure(input.format, &request);
    errdefer srv.release(false, request);
    const room = if (window > 0) window - n else std.math.maxInt(u32);
    try @import("tool_think.zig").limit(srv, cx, f, &request, input.prompt == null, reasoning, room);
    request.logprobs = input.logprobs;
    request.prompt_logprobs = input.promptRows();
    if (input.kept_probs) request.logprobs = try @import("kept_probs.zig").admit(cx, &request);
    request.return_progress = fields_mod.flag(f, "return_progress") orelse false;
    try @import("precog_param.zig").apply(srv.config.precog_dir, srv.info.external_splice == .supported, cx, f, &request);
    if (try engine_refusal.of(srv.engine, cx, &request)) |message| return cx.refuse(message);
    const deadline: ?i96 = if (f.get("deadline_s")) |v| blk: {
        const s = (if (v == .bool) null else v.float64()) orelse return cx.refuse("deadline_s must be a number of seconds");
        if (!(s > 0 and s <= 1e6)) return cx.refuse("deadline_s must be more than 0 and at most 1000000 seconds");
        break :blk received + @as(i96, @intFromFloat(s * std.time.ns_per_s));
    } else null;
    if (input.trace) |trace| trace.prepared(&request, thinking, effort);
    if (pending) |*p| try workspace.commit(cx, p, gone);
    const has_media = rendered.images.len > 0 or rendered.audios.len > 0;
    const wp = @import("warm.zig").Prefix.bind(input, thinking, effort, cx, rendered.ids, warm_cap, sys_prefix, rendered.rewind_len, has_media, srv.info.prompt_cache);
    return .{ .input = input, .request = request, .prompt_len = rendered.ids.len, .received = received, .thinking = thinking, .reasoning = reasoning, .effort = effort, .sampled = sampling != null, .drafts = drafts, .token_ids = fields_mod.flag(f, "return_token_ids") orelse false, .stops = stops_opt, .preparing = preparing, .frames = rendered.frames, .deadline_ns = deadline, .warm_prefix = wp };
}

/// Submit a prepared request and collect its reply; ``sink`` hears the stream (null: not streamed).
pub fn generate(srv: *Server, cx: *Cx, prepared: Prepared, sink: ?Sink, gone: anytype) Failure!Reply {
    const a = cx.a;
    const io = srv.io;
    var request = prepared.request;
    if (!request.background and request.max_tokens > 0) if (prepared.input.usage) |s| {
        request.usage = s.observer();
    };
    const input = prepared.input;
    const received = prepared.received;
    const effort = prepared.effort;
    const stops_opt = prepared.stops;
    var preparing = prepared.preparing;
    defer srv.release(preparing, request); // after the engine's finished: the errdefer below drains first
    if (request.background) {
        while (true) {
            const now = nowNs(io);
            const waiting = now < received + 150 * std.time.ns_per_ms or (srv.preparing.load(.acquire) > 0 and now < received + 2 * std.time.ns_per_s);
            if (!waiting) break;
            if (gone.check()) return error.Cancelled;
            std.Io.sleep(io, .fromMilliseconds(5), .awake) catch {};
        }
    }
    if (gone.check()) return error.Cancelled;
    if (!srv.info.capability(.text_generation)) return cx.refuse("this model does not support text generation");
    if (srv.info.capability(.decides)) return cx.refuse("this model makes decisions and does not write text: use POST /v1/systemone");
    if (request.drafts) request.copy_codec = copy_codec.of(&srv.text);
    request.return_progress = request.return_progress and sink != null and sink.?.progress != null; // a stream that shows it
    var box: Mailbox = .{ .io = io, .gpa = srv.gpa };
    defer box.deinit();
    if (sink != null) request.unread = &box.unread; // a streamed reply's reader can fall behind; a whole one cannot
    const id = srv.next_id.fetchAdd(1, .monotonic);
    if (srv.keepalive) |k| k.begin(); // the GPU is busy: the idle ticker holds its commits
    defer if (srv.keepalive) |k| k.end();
    var gate = if (srv.chunks.anchor and input.prompt != null and input.workspace == null)
        srv.suffix_gate.lease(io, &request)
    else
        @import("suffix_gate.zig").Lease.ordinary;
    defer gate.release();
    if (gate.decision == .skip) request.chunks = try srv.chunks.starts(a, request.prompt);
    const bound = if (input.execution_witness and srv.witness != null) try witness_reply.admit(srv, a, &request, stops_opt.strings) else null;
    var gen: Generation = .{ .srv = srv, .a = a, .box = &box, .id = id, .received = received, .asked = input.cancel, .reply_id = input.id, .seed = if (request.sampling) |v| v.seed else null, .report_seed = input.choices > 1, .sink = sink, .thinking = prepared.reasoning or (srv.text.vtable.format != .kimi and srv.info.capability(.reasoning) and reply_text.isChannel(srv.markers)), .chat = input.prompt == null, .stops = .{ .strings = stops_opt.strings }, .ignore_eos = stops_opt.ignore_eos, .ends = input.eos orelse srv.eos, .grammar = if (request.structure) |st| (if (st.after) |t| .{ .after = t } else .on) else .none, .max_tokens = if (input.prompt_only) 0 else request.max_tokens, .tools = input.tools, .token_ids = prepared.token_ids, .return_progress = request.return_progress, .lp = if (request.logprobs != null) .{ .positions = if (sink) |s| s.tokens != null else false, .opts = @import("kept_probs.zig").opts(input.logprobs, input.kept_probs, &request) } else null, .loop_stop = request.loop_stop, .single = fields_mod.flag(input.fields, "tool_call_single") orelse false, .loop_guard = @import("tool_loop_guard.zig").threshold(input.fields) != 0, .required = fields_mod.flag(input.fields, "tool_call_required") orelse false, .recover = input.prompt == null and request.structure == null, .deadline_ns = prepared.deadline_ns, .message_starts = request.message_starts, .keep_s = request.keep_s, .budget = @import("think_recut.zig").Budget.of(&request) };
    defer if (gen.incremental) |*s| s.deinit();
    gen.call_end = @import("chat_inkling2.zig").callEnd(srv, gen.required, request.structure);
    gen.bare_format = @import("chat_inkling2.zig").bareFormat(srv, gen.required, request.structure);
    if (srv.recipients and input.prompt == null) gen.recipient = try recipient_reply.Reading.of(a, srv.text, request.prompt, input.tools, prepared.reasoning);
    if (gen.recipient) |*r| if (request.structure) |st| {
        r.holds = st.holds;
    };
    if (gen.lp) |*l| l.recipient = gen.recipient;
    if (@import("stream_tool_bridge.zig").eligible(&gen)) gen.incremental = try @import("stream_tool_bridge.zig").Stream.init(&gen);
    gen.visible.source = srv.text.raw;
    var stop_hook: StopHook = .{ .srv = srv, .stops = .{ .strings = stops_opt.strings } };
    if (gen.incremental != null) {
        request.stop = null;
    } else if (stops_opt.strings.len > 0) request.stop = .{ .ctx = &stop_hook, .check = StopHook.check };
    if (input.mongrel_kv == null) @import("session_park_live.zig").admit(srv, input.session_id, &request); // a parked session's state first
    srv.engine.submit(id, &request, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| return switch (e) {
        error.Busy => refusals.count(srv, .engine_busy, cx.wait(wait.engine_busy, "the engine is busy; retry shortly", .{})),
        error.Closed => refusals.count(srv, .engine_unavailable, cx.wait(wait.engine_unavailable, "the engine is unavailable; retry after it restarts", .{})),
        error.InvalidSpans => refusals.count(srv, .invalid_request, cx.fail(.request, "the prompt span layout is invalid", .{})),
        error.InvalidRequest => refusals.count(srv, .invalid_request, if (request.handoff != null) cx.fail(.request, "kv_transfer_params.{s}_handoff: refused (a matching transport exporter and a text prompt of at least 2 tokens are required)", .{@tagName(request.handoff.?.transport)}) else cx.fail(.request, "the request does not match the loaded model", .{})),
        error.Stale => refusals.failure(srv, .engine_stale, cx.fail(.server, "{s}", .{api.stale_message})),
        error.MemoryPressure => blk: {
            if (srv.info.governorBudget() > 0) cx.retry_after_s = 1;
            break :blk refusals.count(srv, .memory_pressure, cx.wait(wait.memory_pressure, "{s}", .{api.pressure_message}));
        },
    };
    srv.release(preparing, null); // a background request waits only while a foreground one prepares
    preparing = false;
    defer srv.noteRequest(prepared.prompt_len, cached_tokens.within(box.cached, prepared.prompt_len), gen.collected.items.len, box.stats.drafted, box.stats.accepted, box.stats.rounds, received, gen.first_ns, gen.last_ns, box.stats.prefill_seconds, if (box.stats.prefill_seconds != null) box.stats.queued_seconds else null);
    errdefer if (!gen.engine_done) gen.cancel(); // the engine writes to the mailbox until it says finished
    const result: Failure!Reply = blk: {
        if (sink) |s| if (s.begin) |begin| begin(s.ctx, prepared.prompt_len) catch break :blk error.Cancelled;
        if (gen.incremental == null and sink != null and input.tools.len > 0 and srv.text.vtable.format != .kimi and !@import("chat_inkling2.zig").enabled(srv)) gen.calls = tool_stream.Streamer.initWithOptions(a, input.tools, srv.config.pass_unoffered_tools) catch |e| break :blk e;
        gen.loop(gone) catch |e| break :blk e;
        break :blk gen.finish(cx, prepared.prompt_len, received, prepared.thinking, prepared.reasoning, effort, prepared.sampled, prepared.drafts);
    };
    var reply = result catch |e| {
        logEnded(input.id, e, cx.message, prepared.prompt_len, gen.collected.items.len, seconds(nowNs(io) - received));
        return e;
    };
    if (input.trace) |trace| trace.timed(reply);
    if (bound) |b| reply.execution_witness = try witness_reply.value(a, srv, b, gen.collected.items, reply.finish_reason);
    // In-flight memory: queue learnable user statements and corrections for background learning.
    if (srv.inflight.enabled and input.learns and input.prompt == null and !request.background and !input.own and !request.untaught) {
        if (lastExchange(a, input.messages)) |ex| {
            srv.inflight.maybeEnqueueExchange(ex.prev_assistant, ex.user, input.fields);
        }
    }
    if (input.workspace) |call| if (call.revision) |revision| try workspace.metadata(a, &reply, revision);
    reply.warm_prefix = prepared.warm_prefix;
    if (input.mongrel_kv == null) @import("session_park_live.zig").turnEnd(srv, input.session_id, &request, reply.finish_reason);
    return reply;
}

/// The ``ended`` line of a submitted reply that ends without one: its client left, or it failed.
fn logEnded(id: []const u8, e: Failure, message: []const u8, prompt: usize, tokens: usize, after: f64) void {
    const why: ?[]const u8 = switch (e) {
        error.Cancelled => null,
        error.Refused => message, // once submitted, only the engine's own failure refuses
        else => @errorName(e),
    };
    log.endedLine(id, why, prompt, tokens, after);
}

/// The reply to ``input``; ``sink`` hears the stream (null: not streamed). ``gone`` says the client left.
pub fn run(srv: *Server, cx: *Cx, input: Input, sink: ?Sink, gone: anytype) Failure!Reply {
    if (srv.config.compact_at == null) return generate(srv, cx, try prepare(srv, cx, input, gone), sink, gone);
    return @import("compact.zig").run(srv, cx, input, sink, gone);
}

/// The token loop and the text it streams.
const Generation = @import("chat_generation.zig").Generation;
pub const deltaOf = reply_text.deltaOf;
