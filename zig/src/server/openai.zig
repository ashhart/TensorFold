//! POST /v1/chat/completions and /v1/completions, JSON or SSE, as ``server.http`` answers them.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const chat = @import("chat.zig");
const roleDelta = @import("chat_delta.zig").role;
const compact = @import("compact.zig");
const grammar = @import("grammar.zig");
const messages = @import("messages.zig");
const tool_specs = @import("tool_specs.zig");
const tool_parse = @import("tool_parse.zig");
const tool_stream = @import("tool_stream.zig");
const token_stream = @import("token_stream.zig");
const ids = @import("ids.zig");
const log = @import("log.zig");
const request_log = @import("request_log.zig");
const sse = @import("sse.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const warm = @import("warm.zig");
const cortheon = @import("cortheon/cortheon.zig");
const cancel_ids = @import("cancel_ids.zig");
const prompt_list = @import("prompt_list.zig");
const completion_prompt = @import("completion_prompt.zig");
const ClientOut = @import("openai_client.zig").ClientOut;
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;
/// Where a chat reply goes: the client's socket, or a Responses or Messages translation of it.
pub const Out = struct {
    ctx: *anyopaque,
    vt: *const VTable,

    pub const VTable = struct {
        /// 200 with text/event-stream: the stream's head, with the prepared prompt's token count (0: none).
        open: *const fn (ctx: *anyopaque, prompt_len: usize) error{Closed}!void,
        /// One ``data:`` payload; null is ``[DONE]``.
        event: *const fn (ctx: *anyopaque, payload: ?Value) error{Closed}!void,
        /// A whole JSON reply.
        reply: *const fn (ctx: *anyopaque, status: u16, payload: Value) void,
        /// Bytes that keep a silent stream alive (an SSE comment, or the API's ping); null: none.
        keepalive: ?*const fn (ctx: *anyopaque) error{Closed}!void = null,
        /// A prompt's progress as a translated route's own event (Responses); null: a chunk with no choices.
        progress: ?*const fn (ctx: *anyopaque, p: @import("engine_api").Progress) error{Closed}!void = null,
    };
};

/// POST /v1/chat/completions or /v1/completions, read from the client and answered to it.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, is_chat: bool) void {
    const startup_at = @import("core").startup_receipt.offset();
    var cx: Cx = .{ .a = a };
    const body = http_body.readJsonMax(conn, &cx, @import("audio.zig").bodyLimit(srv.info)) catch {
        const err = errorBody(a, &cx, if (is_chat) "messages" else "prompt") catch return;
        return routes.sendValue(conn, a, cx.status(), wrapError(a, err) catch return);
    };
    if (@import("auth_scope.zig").witnessDenial(conn.key_scopes, body)) |why| return @import("auth_scope_reply.zig").deny(conn, false, why);
    var client: ClientOut = .{ .conn = conn, .a = a, .startup_at = startup_at };
    run(srv, a, client.out(), .{ .conn = conn, .delta = is_chat and srv.config.sse_keepalive_delta }, is_chat, body);
}

/// Whether the client has gone, read between rounds (Python's socket_cancellation).
pub const Gone = @import("stream_live.zig").Gone;

/// ``error_body``: OpenAI's error object, with param and code where clients key on them.
pub fn errorBody(a: Allocator, cx: *const Cx, param: ?[]const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "message", .{ .string = cx.message });
    if (cx.kind == .other or cx.kind == .server) return .{ .object = o };
    try o.put(a, "type", .{ .string = "invalid_request_error" });
    if (cx.kind == .context_length) try o.put(a, "param", if (param) |p| .{ .string = p } else .null);
    const code: ?[]const u8 = cx.code orelse if (cx.kind == .context_length) "context_length_exceeded" else null;
    if (code) |c| try o.put(a, "code", .{ .string = c });
    return .{ .object = o };
}

/// The status a refused run sends (`Run.fail`, serve --check-request): the request's own, or 500 for a server kind.
pub fn failStatus(cx: *const Cx) u16 {
    return if (cx.kind != .other and cx.kind != .server) cx.status() else 500;
}

pub fn wrapError(a: Allocator, body: Value) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "error", body);
    return .{ .object = o };
}

/// The id a reply names: the one asked for when this endpoint answers to it, else the served name.
pub fn replyModel(srv: *const Server, body: Value) []const u8 {
    if (body.get("model")) |m| if (m == .string) for (srv.config.model_ids) |known| if (std.mem.eql(u8, known, m.string)) return m.string;
    return srv.config.served_name;
}

pub const Plan = struct {
    input: chat.Input,
    stream: bool,
    token_stream: bool,
    separate_usage: bool,
    policy: tool_stream.Policy,
    named: []const u8,
    prompts: []const []const u8 = &.{}, // a raw completion's list of prompts, each its own choice (prompt_list.zig)
    choices: u32 = 1, // ``n``: engine requests on the one prompt (choices.zig)
};

/// The body's sampling and grammar fields: the first fields the chat route renders and samples with.
pub fn copiedFields(cx: *Cx, body: Value) errors.Refused!*json.Object {
    const sampling = try json.newObject(cx.a);
    for ([_][]const u8{ "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "seed", "priority", "model", "draft", "kv_transfer_params", "thinking_budget", "ignore_eos", "return_token_ids", "return_progress", "stop", "grammar_budget", "deadline_s" } ++ grammar.fields) |k| if (body.get(k)) |v| try sampling.put(cx.a, k, v);
    return sampling;
}

/// A chat body checked as a chat completion's is, for routes that render it without a reply (/v1/imprint).
pub fn chatInput(srv: *Server, cx: *Cx, raw: Value) errors.Refused!chat.Input {
    if (raw == .object) try fields.singleChoice(cx, raw); // one reply: /v1/imprint's
    return (try plan(srv, cx, true, raw, null, true)).input;
}

/// Everything checked before a reply starts (a refusal here is a 400 with no stream opened).
pub fn plan(srv: *Server, cx: *Cx, is_chat: bool, raw: Value, format: ?[]const u8, client_thinking: bool) errors.Refused!Plan {
    // first, so a refusal below still pairs its 400 reply with the request line that named the id
    if (!cx.skip_request_log) if (srv.config.request_log) |path| {
        if (srv.config.request_log_replies) request_log.appendRequest(cx.a, path, cx.request_id, raw, request_log.file_limit);
    };
    const body = try fields.parseNumbers(cx, raw);
    try fields.validateModalities(cx, body);
    const asked = if (is_chat) json.truthyField(body, "logprobs") else body.field("logprobs") != null;
    const exact_bytes = asked and try @import("logprobs.zig").offered(srv, cx.a);
    const logprobs = if (is_chat) try fields.probabilityOptions(cx, body, exact_bytes) else try fields.legacyLogprobs(cx, body, exact_bytes);
    const n = try fields.choiceCount(cx, body);
    if (!cx.skip_request_log) if (srv.config.request_log) |path| {
        if (!srv.config.request_log_replies) request_log.append(cx.a, path, body, request_log.file_limit);
    };
    var input: chat.Input = .{ .fields = undefined, .format = format, .execution_witness = try @import("witness_reply.zig").asked(srv, cx, body) };
    if (is_chat) {
        const raw_msgs = if (srv.info.vision) |v| (try @import("video_sidecar.zig").expand(cx, body.get("messages"), v.max_images)) orelse body.get("messages") else body.get("messages");
        input.messages = try messages.normalizeWith(cx, raw_msgs, "system", srv.needs_user_after_tool, srv.media());
        input.prefill = try @import("prefill.zig").asked(cx, body, input.messages);
        input.tools = if (srv.text.native_deepseek) try @import("deepseek_request.zig").active(cx, body.get("tools"), body.get("tool_choice")) else try tool_specs.active(cx, body.get("tools"), body.get("tool_choice"));
        input.prediction = parsePrediction(cx.a, body.get("prediction"));
    } else if (body.get("messages")) |m| if (m == .array and m.array.len > 0) {
        input.messages = try messages.normalizeWith(cx, m, "system", srv.needs_user_after_tool, srv.media());
    };
    input.messages = try @import("deferred_tools.zig").resolve(cx, input.messages, body.get("tools"), srv.text.deferred_native);
    const prompts: []const []const u8 = if (!is_chat and input.messages.array.len == 0) try prompt_list.texts(cx, body.get("prompt")) else &.{};
    if (n > 1 and prompts.len > 0) return cx.refuse("n above 1 cannot be served with a list of prompts");
    const legacy: @TypeOf(input.prompt) = if (!is_chat and input.messages.array.len == 0) (if (prompts.len > 0) .{ .text = prompts[0] } else try completion_prompt.legacyPrompt(srv, cx, body.get("prompt"))) else null;
    if (!is_chat) input.prompt = try @import("completion_fim.zig").prompt(srv, cx, body, &input, legacy);
    input.workspace = try @import("workspace.zig").parse(cx, raw, is_chat, srv.workspace != null);
    // ``body.get("max_tokens") or body.get("max_completion_tokens")``: both are ints or None by now
    const first = body.get("max_tokens");
    const max = if (first != null and first.?.truthy()) first else body.get("max_completion_tokens");
    input.max_tokens = if (max) |m| switch (m) {
        .int => |t| m.int64() orelse (if (t[0] == '-') @as(i64, -1) else std.math.maxInt(i32)),
        .null => null,
        else => 0,
    } else null;
    if (body.get("temperature")) |t| if (t.truthy()) {
        input.temperature = if (t == .float) t.float else std.fmt.parseFloat(f64, t.int) catch 0;
    };
    const sampling = try copiedFields(cx, body);
    try grammar.refusal(cx, body);
    if (input.tools.len > 0 and try tool_specs.choiceRequiresCall(cx.a, body.get("tool_choice"))) try sampling.put(cx.a, "tool_call_required", .{ .bool = true });
    if (body.field("parallel_tool_calls")) |p| if (p == .bool and !p.bool) try sampling.put(cx.a, "tool_call_single", .{ .bool = true });
    // a choice's rows or required call would be its own: these alone do not split over n choices
    if (n > 1 and (logprobs != null or sampling.contains("tool_call_required"))) return cx.refuse("n above 1 cannot be served with logprobs or a required tool call");
    if (n > 1 and cortheon.engages(srv, cx.a, raw, is_chat, &input)) return cx.refuse("n above 1 is not served by --cortheon's turn loop: send \"cortheon\": false");
    const thinking = try fields.thinkingFields(cx, body, srv.effort_levels);
    if (thinking.effort) |e| try sampling.put(cx.a, "reasoning_effort", .{ .string = e });
    if (thinking.enable) |on| try sampling.put(cx.a, "enable_thinking", .{ .bool = on });
    if (thinking.clear) |c| try sampling.put(cx.a, "clear_thinking", .{ .bool = c });
    if (body.get("chat_template_kwargs")) |k| if (k.get("hidden_tools")) |h| if (h == .array) try sampling.put(cx.a, "hidden_tools", h);
    input.fields = .{ .object = sampling };
    input.explicit_off = client_thinking and !(thinking.enable orelse true);
    if (body.get("handover")) |hv| input.scope = try @import("handover_routes.zig").scopeOf(srv, cx, hv);
    const streamed = if (body.get("stream")) |s| s.truthy() else false;
    if (streamed and (fields.flag(body, "return_progress") orelse false) and (n > 1 or prompts.len > 0))
        return cx.refuse("return_progress cannot be served with n above 1 or a list of prompts");
    input.logprobs = logprobs;
    input.cache_salt = try @import("cache_salt.zig").field(&srv.tool_ids, cx, body);
    input.keep_seconds = try @import("keep_seconds.zig").field(srv.config.confidential_keep_seconds, cx, body);
    input.kept_probs = try @import("kept_probs.zig").asked(cx, body, logprobs);
    try @import("completion_echo.zig").plan(srv, cx, body, &input, !is_chat, streamed);
    var policy: tool_stream.Policy = .{};
    if (body.field("parallel_tool_calls")) |p| {
        if (p != .bool) return cx.refuse("parallel_tool_calls must be a boolean");
        policy.single = !p.bool;
    }
    const options = body.get("stream_options");
    return .{
        .input = input,
        .stream = streamed,
        .token_stream = try token_stream.requested(cx, body, streamed, srv.config.cortheon and is_chat),
        .separate_usage = options != null and options.? == .object and json.truthyField(options.?, "include_usage"),
        .policy = policy,
        .named = replyModel(srv, body),
        .prompts = prompts,
        .choices = n,
    };
}

/// Parse OpenAI `prediction`: `{"type": "content", "content": "..." | [{"type": "text", "text": "..."}]}` (0072).
/// Malformed or oversized (>4 MiB) predictions are silently ignored.
fn parsePrediction(a: Allocator, raw: ?Value) []const []const u8 {
    const obj = raw orelse return &.{};
    if (obj != .object) return &.{};
    const kind = obj.get("type") orelse return &.{};
    if (kind != .string or !std.mem.eql(u8, kind.string, "content")) return &.{};
    const content = obj.get("content") orelse return &.{};
    const max_bytes: usize = 4 * 1024 * 1024;
    switch (content) {
        .string => |s| {
            if (s.len == 0 or s.len > max_bytes) return &.{};
            const one = a.alloc([]const u8, 1) catch return &.{};
            one[0] = s;
            return one;
        },
        .array => |arr| {
            var parts: std.ArrayList([]const u8) = .empty;
            var total: usize = 0;
            for (arr) |item| {
                if (item != .object) continue;
                const itype = item.get("type") orelse continue;
                if (itype != .string or !std.mem.eql(u8, itype.string, "text")) continue;
                const txt = item.get("text") orelse continue;
                if (txt != .string or txt.string.len == 0) continue;
                if (total + txt.string.len > max_bytes) break;
                parts.append(a, txt.string) catch break;
                total += txt.string.len;
            }
            return parts.items;
        },
        else => return &.{},
    }
}

/// The chat or completion reply to ``raw`` (already decoded), written to ``out``.
pub fn run(srv: *Server, a: Allocator, out: Out, gone: Gone, is_chat: bool, raw: Value) void {
    runNamed(srv, a, out, gone, is_chat, raw, null, true, false);
}

/// ``run`` for a route whose client named the grammar field (Responses' text.format, Messages' output_config.format).
pub fn runNamed(srv: *Server, a: Allocator, out: Out, gone: Gone, is_chat: bool, raw: Value, format: ?[]const u8, client_thinking: bool, skip_request_log: bool) void {
    const field: []const u8 = if (is_chat) "messages" else "prompt";
    const id = ids.make(a, if (is_chat) "chatcmpl-" else "cmpl-", 32) catch return;
    gone.conn.id = id;
    gone.conn.nameRequest(cancel_ids.alias orelse id); // the X-Request-Id: an id the cancel route takes
    var cx: Cx = .{ .a = a, .skip_request_log = skip_request_log, .request_id = id };
    // TENSORFOLD_REQUEST_JOURNAL: off, `observed` is `out` and the trace does nothing
    var trace: @import("request_trace.zig").Trace = .{ .journal = srv.config.journal, .a = a, .id = id, .parent = out, .reply_log = if (srv.config.request_log_replies) srv.config.request_log else null };
    // background work is not client traffic: it gets neither a request line nor a reply line
    if (request_log.isBackground(raw)) trace.reply_log = null;
    defer trace.finish();
    const observed = trace.out();
    if (trace.begin(raw, is_chat, gone.conn.key_label orelse "")) return trace.refuse(id);
    var p = plan(srv, &cx, is_chat, raw, format, client_thinking) catch |e| {
        if (e == error.OutOfMemory) cx.message = "out of memory";
        logRefused(id, cx.message);
        const body = errorBody(a, &cx, field) catch return;
        observed.vt.reply(observed.ctx, cx.status(), wrapError(a, body) catch return);
        return;
    };
    var usage = @import("slide_usage_stream.zig").Scope.init(srv);
    defer usage.deinit();
    if (srv.config.slide_forget and srv.info.pocket_usage) p.input.usage = &usage;
    p.input.id = id;
    if (srv.info.folded_memory) p.input.learns = @import("auth_scope.zig").learnsFrom(gone.conn.key_scopes); // --slide
    // held until the reply is written: POST /v1/requests/{id}/cancel finds the request by each id its client gets
    var asked: cancel_ids.Entry = .{ .owner = gone.conn.key_digest };
    const names = [_][]const u8{ id, cancel_ids.alias orelse "" };
    cancel_ids.registry.add(srv.io, &names, &asked);
    defer cancel_ids.registry.remove(srv.io, &names, &asked);
    p.input.cancel = &asked.asked;
    p.input.cache_salt = if (p.input.keep_seconds > 0)
        @import("keep_seconds.zig").keepSalt(&srv.tool_ids, p.input.cache_salt, gone.conn.key_digest)
    else
        @import("cache_salt.zig").ofRequest(srv, p.input.cache_salt, gone.conn.key_digest);
    if (p.prompts.len > 0) return prompt_list.run(srv, a, observed, gone, p, p.prompts, raw);
    if (p.choices > 1) return @import("choices.zig").run(srv, a, observed, gone, is_chat, p, raw);
    if (srv.config.journal != null or srv.config.request_log_replies) p.input.trace = &trace;
    const turn = cortheon.begin(srv, a, raw, id, is_chat, &p.input);
    var r: Run = .{ .srv = srv, .a = a, .out = observed, .is_chat = is_chat, .plan = p, .id = id, .created = std.Io.Clock.real.now(srv.io).toSeconds(), .turn = turn, .call_ids = .{ .key = &srv.tool_ids, .body = raw } };
    if (p.stream) r.stream(gone, field) else r.whole(gone, field);
}

/// Why a request got an error reply, logged before it: its access line shows only the status.
fn logRefused(id: []const u8, message: []const u8) void {
    log.refusedLine(id, message);
}

pub const Run = struct {
    srv: *Server,
    a: Allocator,
    out: Out,
    is_chat: bool,
    plan: Plan,
    id: []const u8,
    created: i64,
    token_cursor: token_stream.Cursor = .{},
    streamed_prose: bool = false,
    prose_sent: std.ArrayList(u8) = .empty, // the content a tool stream sent
    text_offset: usize = 0, // characters a completion stream's logprob rows have covered
    turn: ?*cortheon.Turn = null, // --cortheon's work on this request
    call_ids: ids.Calls, // the reply's tool-call ids, from this request (openai_calls.zig)
    warm: bool = true, // the next turn prefills from this reply (one of n choices: choice 0's alone)

    fn chunk(r: *Run, delta: ?Value, finish: ?[]const u8) Allocator.Error!Value {
        const a = r.a;
        const o = try json.newObject(a);
        try o.put(a, "id", .{ .string = r.id });
        try o.put(a, "object", .{ .string = if (r.is_chat) "chat.completion.chunk" else "text_completion" });
        try o.put(a, "created", try json.intValue(a, r.created));
        try o.put(a, "model", .{ .string = r.plan.named });
        const choice = try json.newObject(a);
        try choice.put(a, "index", .{ .int = "0" });
        if (r.is_chat) {
            const d: Value = if (delta) |v| (if (v == .object) v else if (v.string.len > 0) try chat.deltaOf(a, "content", v.string) else .{ .object = try json.newObject(a) }) else .{ .object = try json.newObject(a) };
            try choice.put(a, "delta", d);
            // a content delta's rows (logprobs.Stream) are the choice's, as OpenAI streams them
            if (d == .object) if (d.object.fetchOrderedRemove("logprobs")) |kv| try choice.put(a, "logprobs", kv.value);
            try choice.put(a, "finish_reason", if (finish) |f| .{ .string = f } else .null);
        } else {
            const d = delta orelse Value{ .string = "" };
            const rows = if (d == .object) d.object.get("logprobs") else null;
            try choice.put(a, "text", if (d == .object) d.object.get("content") orelse .{ .string = "" } else d);
            try choice.put(a, "finish_reason", if (finish) |f| .{ .string = f } else .null);
            try choice.put(a, "logprobs", if (rows) |v| try @import("logprobs.zig").legacy(a, v, &r.text_offset, r.plan.input.kept_probs) else .null);
        }
        const list = try a.alloc(Value, 1);
        list[0] = .{ .object = choice };
        try o.put(a, "choices", .{ .array = list });
        if (r.plan.token_stream) try token_stream.anchor(a, o, r.token_cursor, delta);
        return .{ .object = o };
    }

    fn emit(r: *Run, payload: Value) error{Closed}!void {
        return r.out.vt.event(r.out.ctx, payload);
    }

    fn usage(r: *Run, reply: *const chat.Reply) Allocator.Error!Value {
        const a = r.a;
        const o = try json.newObject(a);
        try o.put(a, "prompt_tokens", try json.intValue(a, reply.prompt_tokens));
        try o.put(a, "completion_tokens", try json.intValue(a, reply.completion_tokens));
        try o.put(a, "total_tokens", try json.intValue(a, reply.prompt_tokens + reply.completion_tokens));
        const cached = try json.newObject(a);
        try cached.put(a, "cached_tokens", try json.intValue(a, reply.cached_tokens));
        try o.put(a, "prompt_tokens_details", .{ .object = cached });
        const thought = try json.newObject(a);
        try thought.put(a, "reasoning_tokens", try json.intValue(a, reply.reasoning_tokens));
        try o.put(a, "completion_tokens_details", .{ .object = thought });
        return .{ .object = o };
    }

    /// ``response_extras``: exact_mode, the matched stop, the runtime and the draft counters.
    fn extras(r: *Run, o: *json.Object, reply: *const chat.Reply) Allocator.Error!void {
        try o.put(r.a, "exact_mode", .{ .string = reply.exactMode() });
        if (reply.stop_sequence) |s| try o.put(r.a, "stop_sequence", .{ .string = s });
        if (r.srv.config.spark_stats) try @import("spark_wire.zig").add(r.a, reply);
        try o.put(r.a, "tensorfold", reply.runtime);
        try o.put(r.a, "speculative", reply.speculative);
        if (r.turn) |t| try o.put(r.a, "cortheon", try t.summary(r.a));
        if (reply.execution_witness) |w| try o.put(r.a, "execution_witness", w) else if (r.plan.input.execution_witness) try o.put(r.a, "execution_witness", try @import("witness_reply.zig").missing(r.a, r.srv));
    }

    /// ``ToolCallPolicy.finish``: the reply's calls parsed out of its content.
    fn attachCalls(r: *Run, reply: *chat.Reply) Allocator.Error!?[]Value {
        return @import("openai_calls.zig").attach(r, reply);
    }

    fn fail(r: *Run, cx: *const Cx, field: []const u8) void {
        const a = r.a;
        const body = errorBody(a, cx, field) catch return;
        r.out.vt.reply(r.out.ctx, failStatus(cx), wrapError(a, body) catch return);
    }

    /// An unsent reply: request 400, unavailable 503, failure 500, nothing when the client left.
    fn unsent(r: *Run, cx: *Cx, e: chat.Failure, field: []const u8) void {
        switch (e) {
            error.Cancelled => {},
            error.OutOfMemory => r.fail(&.{ .a = r.a, .kind = .server, .message = "out of memory" }, field),
            error.Failed => r.fail(&.{ .a = r.a, .kind = .server, .message = "the reply failed" }, field),
            error.Refused => {
                if (cx.kind == .other) cx.kind = .server;
                if (cx.kind != .server) logRefused(r.id, cx.message); // a 500 is a failure, not a refusal
                r.fail(cx, field);
            },
        }
    }

    /// A context-window refusal before headers: HTTP 400 on TF_CONTEXT_LENGTH_HTTP, else the streamed form.
    fn contextRefusal(r: *Run, cx: *Cx, tools: bool, field: []const u8) void {
        if (@import("sys").environment.read(bool, "TF_CONTEXT_LENGTH_HTTP", false) catch false) return r.unsent(cx, error.Refused, field);
        const a = r.a;
        // a context-window refusal: the head opens with no prompt behind it, so it carries no count
        r.out.vt.open(r.out.ctx, 0) catch return;
        if (!tools and r.is_chat) r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
        logRefused(r.id, cx.message);
        const body = errorBody(a, cx, field) catch return;
        r.emit(wrapError(a, body) catch return) catch return;
        r.out.vt.event(r.out.ctx, null) catch {};
    }

    pub fn whole(r: *Run, gone: Gone, field: []const u8) void {
        const a = r.a;
        var cx: Cx = .{ .a = a };
        var reply = (if (r.turn) |t| cortheon.loop.whole(t, r.srv, &cx, &r.plan.input, gone) else chat.run(r.srv, &cx, r.plan.input, null, gone)) catch |e| return r.unsent(&cx, e, field);
        const calls = r.attachCalls(&reply) catch return;
        @import("completion_echo.zig").project(r.srv, &cx, &reply, r.plan.input, calls) catch |e| return r.unsent(&cx, e, field);
        const o = json.newObject(a) catch return;
        r.wholeBody(o, &reply, calls) catch return;
        r.out.vt.reply(r.out.ctx, 200, .{ .object = o });
        r.warmNext(&reply, calls);
    }

    /// The next turn's prompt prefilled in the background, from the reply as its client got it (warm.zig).
    fn warmNext(r: *Run, reply: *const chat.Reply, calls: ?[]Value) void {
        if (!r.is_chat or !r.warm) return;
        const message = json.newObject(r.a) catch return;
        message.put(r.a, "role", .{ .string = "assistant" }) catch return;
        message.put(r.a, "content", if (calls != null and reply.content.len == 0) .null else .{ .string = reply.content }) catch return;
        if (calls) |c| message.put(r.a, "tool_calls", .{ .array = c }) catch return;
        if (r.turn) |t| t.remember(r.a, r.plan.input, .{ .object = message });
        warm.reply(r.srv, r.plan.input, .{ .object = message }, reply.reasoning, reply.thinking, reply.effort, reply.prompt_tokens, reply.structured);
    }

    fn wholeBody(r: *Run, o: *json.Object, reply: *const chat.Reply, calls: ?[]Value) Allocator.Error!void {
        const a = r.a;
        try o.put(a, "id", .{ .string = r.id });
        try o.put(a, "object", .{ .string = if (r.is_chat) "chat.completion" else "text_completion" });
        try o.put(a, "created", try json.intValue(a, r.created));
        try o.put(a, "model", .{ .string = r.plan.named });
        const choice = try json.newObject(a);
        try choice.put(a, "index", .{ .int = "0" });
        if (r.is_chat) {
            const message = try json.newObject(a);
            try message.put(a, "role", .{ .string = "assistant" });
            try message.put(a, "content", if (calls != null and reply.content.len == 0) .null else .{ .string = reply.content });
            if (reply.reasoning) |t| if (t.len > 0) try message.put(a, "reasoning_content", .{ .string = t });
            if (calls) |c| try message.put(a, "tool_calls", .{ .array = c });
            try choice.put(a, "message", .{ .object = message });
            try choice.put(a, "finish_reason", .{ .string = reply.finish_reason });
            if (reply.logprobs) |lp| try choice.put(a, "logprobs", lp);
        } else {
            try choice.put(a, "text", .{ .string = reply.content });
            try choice.put(a, "finish_reason", .{ .string = reply.finish_reason });
            var from: usize = 0;
            try choice.put(a, "logprobs", if (reply.logprobs) |lp| try @import("logprobs.zig").legacy(a, lp, &from, r.plan.input.kept_probs) else .null);
            if (reply.prompt_logprobs) |p| try choice.put(a, "prompt_logprobs", p);
        }
        const list = try a.alloc(Value, 1);
        list[0] = .{ .object = choice };
        try o.put(a, "choices", .{ .array = list });
        try o.put(a, "usage", try r.usage(reply));
        try r.extras(o, reply);
        if (reply.loop_stop) |period| try o.put(a, "error", try @import("loop_stop.zig").errorBody(a, period));
    }

    const StreamSink = struct {
        run: *Run,
        tools: bool,
        prompt_len: usize,
        opened: bool = false,
        pending: std.ArrayList(Value) = .empty, // research progress waits for actual engine admission

        fn begin(ctx: *anyopaque, _: usize) error{Closed}!void {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            if (s.opened) return;
            const r = s.run;
            try r.out.vt.open(r.out.ctx, s.prompt_len);
            s.opened = true;
            if (!s.tools and r.is_chat) try r.emit(r.chunk(roleDelta(r.a) catch return error.Closed, null) catch return error.Closed);
            for (s.pending.items) |delta| try call(ctx, delta);
            s.pending.clearRetainingCapacity();
        }

        /// A prompt's progress (``return_progress``) as a chunk with no choices, which a client reading choices skips.
        fn progress(ctx: *anyopaque, p: @import("engine_api").Progress) error{Closed}!void {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            if (!s.opened) return; // nothing goes before the stream's head
            if (s.run.out.vt.progress) |own| return own(s.run.out.ctx, p);
            const c = s.run.chunk(null, null) catch return error.Closed;
            @import("prompt_progress.zig").put(s.run.a, c.object, p) catch return error.Closed;
            return s.run.emit(c);
        }

        fn call(ctx: *anyopaque, delta: Value) error{Closed}!void {
            const s: *StreamSink = @ptrCast(@alignCast(ctx));
            const r = s.run;
            if (!s.opened) return s.pending.append(r.a, delta) catch error.Closed;
            if (!s.tools) {
                // completions stream text only, with its logprob rows when asked
                if (!r.is_chat and delta != .string and (delta != .object or delta.object.get("content") == null)) return;
                return r.emit(r.chunk(delta, null) catch return error.Closed);
            }
            @import("openai_calls.zig").streamed(r, delta) catch return error.Closed;
            const filtered = r.policyDelta(delta) catch return error.Closed;
            const d = filtered orelse return;
            try r.prose();
            r.prose_sent.appendSlice(r.a, if (d == .string) d.string else d.strField("content") orelse "") catch return error.Closed;
            return r.emit(r.chunk(d, null) catch return error.Closed);
        }
    };

    /// The one-call policy on a streamed delta: text filtered, tool_calls dropped; null when nothing is left.
    fn policyDelta(r: *Run, delta: Value) Allocator.Error!?Value {
        if (!r.plan.policy.single) return if (delta.truthy()) delta else null;
        if (delta == .string) {
            const t = try r.plan.policy.text(r.a, delta.string);
            return if (t.len > 0) Value{ .string = t } else null;
        }
        const o = try json.newObject(r.a);
        var content: ?[]const u8 = null;
        for (delta.object.keys(), delta.object.values()) |k, v| {
            if (std.mem.eql(u8, k, "tool_calls")) continue;
            if (std.mem.eql(u8, k, "content") and v == .string) {
                content = v.string;
                continue;
            }
            try o.put(r.a, k, v);
        }
        if (content) |c| {
            const t = try r.plan.policy.text(r.a, c);
            if (t.len > 0) try o.put(r.a, "content", .{ .string = t });
        }
        return if (o.count() > 0) Value{ .object = o } else null;
    }

    /// The assistant role before the first prose of a tool-using stream.
    fn prose(r: *Run) error{Closed}!void {
        if (r.streamed_prose) return;
        r.streamed_prose = true;
        const role = roleDelta(r.a) catch return error.Closed;
        return r.emit(r.chunk(role, null) catch return error.Closed);
    }

    /// A server error after the stream opened: its error event, then [DONE].
    fn streamFailed(r: *Run, message: []const u8) void {
        log.line("stream error: {s}", .{message});
        const err = json.newObject(r.a) catch return;
        err.put(r.a, "message", .{ .string = message }) catch return;
        err.put(r.a, "type", .{ .string = "server_error" }) catch return;
        r.emit(wrapError(r.a, .{ .object = err }) catch return) catch return;
        r.out.vt.event(r.out.ctx, null) catch {};
    }

    pub fn stream(r: *Run, gone: Gone, field: []const u8) void {
        const a = r.a;
        const tools = r.plan.input.tools.len > 0;
        var cx: Cx = .{ .a = a };
        // Context-window refusals stay streamed unless TF_CONTEXT_LENGTH_HTTP asks for 400; others keep their status.
        var compaction: ?compact.Stamp = null;
        const prepared = if (r.srv.config.compact_at == null) chat.prepare(r.srv, &cx, r.plan.input, gone) catch |e| {
            if (e == error.Refused and cx.kind == .context_length) return r.contextRefusal(&cx, tools, field);
            return r.unsent(&cx, e, field);
        } else blk: {
            const ready = compact.prepare(r.srv, &cx, r.plan.input, gone) catch |e| {
                if (e == error.Refused and cx.kind == .context_length) return r.contextRefusal(&cx, tools, field);
                return r.unsent(&cx, e, field);
            };
            compaction = ready.stamp;
            break :blk ready.prepared;
        };
        var handed = false; // generate gives the preparing count back from here on
        defer if (!handed) r.srv.release(prepared.preparing, prepared.request);
        var sink_state: StreamSink = .{ .run = r, .tools = tools, .prompt_len = prepared.prompt_len };
        handed = true;
        const sink: chat.Sink = .{ .ctx = &sink_state, .call = StreamSink.call, .begin = StreamSink.begin, .progress = StreamSink.progress, .tokens = if (r.plan.token_stream) token_stream.sinkTokens(StreamSink) else null };
        var live = gone;
        live.out = r.out;
        live.opened = &sink_state.opened;
        live.every_ns = @intFromFloat(r.srv.config.sse_keepalive_s * std.time.ns_per_s);
        var beat: @import("keepalive_delta.zig").Beat(Out) = .{ .to = r.out, .a = a, .id = r.id, .created = r.created, .model = r.plan.named };
        if (gone.delta) live.out = beat.out();
        var reply = (if (r.turn) |t| cortheon.loop.stream(t, r.srv, &cx, &r.plan.input, prepared, sink, live) else chat.generate(r.srv, &cx, prepared, sink, live)) catch |e| {
            if (!sink_state.opened) {
                if (e == error.Refused and cx.kind == .context_length) return r.contextRefusal(&cx, tools, field);
                return r.unsent(&cx, e, field);
            }
            switch (e) {
                error.Cancelled => return,
                error.Refused => if (cx.kind != .other and cx.kind != .server) {
                    logRefused(r.id, cx.message);
                    const body = errorBody(a, &cx, field) catch return;
                    r.emit(wrapError(a, body) catch return) catch return;
                    r.out.vt.event(r.out.ctx, null) catch {};
                    return;
                },
                else => {},
            }
            return r.streamFailed(if (e == error.Refused) cx.message else if (e == error.OutOfMemory) "out of memory" else "the reply failed");
        };
        var calls: ?[]Value = null;
        if (tools) {
            calls = r.attachCalls(&reply) catch return;
            const tail = r.plan.policy.flush();
            if (tail.len > 0) {
                r.prose() catch return;
                r.prose_sent.appendSlice(a, tail) catch return;
                r.emit(r.chunk(.{ .string = tail }, null) catch return) catch return;
            }
            if (calls != null and !reply.tool_calls_streamed) {
                r.emit(r.chunk(roleDelta(a) catch return, null) catch return) catch return;
                const deltas = tool_parse.deltas(a, calls.?) catch return;
                for (deltas) |d| r.emit(r.chunk(d, null) catch return) catch return;
            }
            // Replaying calls does not account for envelopes retained as content.
            if (reply.content.len > 0 and r.prose_sent.items.len == 0) {
                if (calls == null) r.prose() catch return;
                r.emit(r.chunk(.{ .string = reply.content }, null) catch return) catch return;
            } else if (r.plan.policy.kept(reply.content, r.prose_sent.items)) |rest| {
                r.emit(r.chunk(.{ .string = rest }, null) catch return) catch return;
            }
        }
        @import("logprobs.zig").project(r.srv, &cx, &reply, r.plan.input.tools, calls) catch |e| return r.streamFailed(if (e == error.Refused) cx.message else "out of memory");
        // the entries no chunk carried yet, once the stop and tool policies are final
        if (@import("logprob_parts.zig").restDelta(a, &reply) catch return) |delta| r.emit(r.chunk(delta, null) catch return) catch return;
        const last = r.chunk(.{ .string = "" }, if (reply.finish_reason.len > 0) reply.finish_reason else "length") catch return;
        if (compaction) |s| compact.stamp(&cx, &reply, s) catch return;
        r.extras(last.object, &reply) catch return;
        const use = r.usage(&reply) catch return;
        if (!r.plan.separate_usage) last.object.put(a, "usage", use) catch return;
        r.emit(last) catch return;
        if (r.plan.separate_usage) {
            const u = r.chunk(null, null) catch return;
            u.object.put(a, "choices", .{ .array = &.{} }) catch return;
            u.object.put(a, "usage", use) catch return;
            r.emit(u) catch return;
        }
        if (reply.loop_stop) |period| r.emit(wrapError(a, @import("loop_stop.zig").errorBody(a, period) catch return) catch return) catch return;
        r.out.vt.event(r.out.ctx, null) catch {};
        r.warmNext(&reply, calls);
    }
};
