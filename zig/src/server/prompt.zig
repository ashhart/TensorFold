//! Prompt ids from a request, as ``prepare_prompt`` and ``render_prompt_ids`` make them.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const messages_mod = @import("messages.zig");
const model_text = @import("model_text.zig");
const chat = @import("chat.zig");
const images = @import("images.zig");
const audio = @import("audio.zig");
const Server = @import("server.zig").Server;
const Value = json.Value;

test {
    _ = @import("audio_literal_test.zig");
}
const Cx = errors.Cx;

/// With image input, `ids` holds each image's tokens, `images` the images and `cache_key` the prompt the cache matches.
pub const Rendered = struct { ids: []const u32, history_len: usize = 0, rewind_len: usize = 0, user_end: usize = 0, images: []const api.Image = &.{}, audios: []const api.Audio = &.{}, cache_key: []const u32 = &.{}, frames: []const ?api.Size = &.{}, message_starts: []const u32 = &.{}, reasoning_open_at: u32 = 0 };

/// Turn-1 rendered history and rewind-probe text captured during preparation for exact EOS suffix encoding.
pub const WarmCapture = struct {
    hist_rend: model_text.Rendered = .{ .text = "" },
    hist_ids: []const u32 = &.{},
    rewind_hist_rend: model_text.Rendered = .{ .text = "" },
    rewind_hist_ids: []const u32 = &.{},
};

/// Result of `systemPrefixRawLen`: thresholded system prefix length plus exact raw shared-prefix length.
pub const SystemPrefix = struct { len: usize = 0, shared: usize = 0, known: bool = false };

/// Where lessons decide to act on a reply: the row before the generation prompt's `<think>`, else before its last.
pub fn decideOf(srv: *const Server, ids: []const u32) u32 {
    if (srv.text.tokenId("<think>")) |open| {
        var i = ids.len;
        while (i > ids.len -| 8) {
            i -= 1;
            if (ids[i] == open and i > 0) return @intCast(i - 1);
        }
    }
    return @intCast(ids.len -| 2);
}

pub const isTitle = messages_mod.isTitleRequest;

/// ``render_prompt_ids``: messages normalized for this template, rendered, and a dangling ``<think>`` closed.
pub fn renderIds(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool) errors.Refused![]const u32 {
    return renderRequest(srv, cx, messages, tools, thinking, effort, generation, false);
}

pub fn renderRequest(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool, require_off: bool) errors.Refused![]const u32 {
    return renderStarts(srv, cx, messages, tools, thinking, effort, generation, require_off, null);
}

/// `renderRequest`, and with `starts` the token where each message the template renders begins (sorted, past 0).
pub fn renderStarts(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool, require_off: bool, starts: ?*[]const u32) errors.Refused![]const u32 {
    return renderStartsOut(srv, cx, messages, tools, thinking, effort, generation, require_off, starts, null);
}

fn renderStartsOut(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool, require_off: bool, starts: ?*[]const u32, out_rend: ?*model_text.Rendered) errors.Refused![]const u32 {
    const normalized = try templateMessages(srv, cx, messages, tools);
    var problem: []const u8 = "";
    const options = renderOptions(srv, cx, tools, thinking, effort, generation);
    const rendered = render(srv, cx.a, normalized, options, &problem, starts, out_rend) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Template => return cx.fail(.request, "{s}", .{problem}),
    };
    return finishThinkingClose(srv, cx, rendered.ids, rendered.closed, thinking, generation, require_off);
}

/// Renders real `messages`, reusing `prefix_ids` across a proven tokenizer barrier when `prefix_rend` matches.
pub fn renderIdsWithPrefix(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool, prefix_rend: model_text.Rendered, prefix_ids: []const u32, reused: ?*bool) errors.Refused![]const u32 {
    const normalized = try templateMessages(srv, cx, messages, tools);
    var problem: []const u8 = "";
    const options = renderOptions(srv, cx, tools, thinking, effort, generation);
    const rend = renderText(srv, cx.a, normalized, options, &problem) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Template => return cx.fail(.request, "{s}", .{problem}),
    };
    const cut = prefix_rend.text.len;
    const fast: ?[]u32 = if (cut > 0 and prefix_ids.len > 0 and prefix_rend.segments.len == 0 and rend.segments.len == 0 and
        rend.text.len > cut and std.mem.startsWith(u8, rend.text, prefix_rend.text) and spansPrefixMatch(prefix_rend.spans, rend.spans, cut))
        rend.encodeSuffix(srv.text, cx.a, cut, prefix_ids, &problem) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => return cx.fail(.request, "{s}", .{problem}),
        }
    else
        null;
    const ids = fast orelse (rend.encode(srv.text, cx.a, &problem) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Template => return cx.fail(.request, "{s}", .{problem}),
    });
    if (reused) |r| r.* = fast != null;
    return finishThinkingClose(srv, cx, ids, templateClosed(rend, srv.markers.close), thinking, generation, false);
}

fn finishThinkingClose(srv: *Server, cx: *Cx, base_ids: []u32, base_closed: bool, thinking: bool, generation: bool, require_off: bool) errors.Refused![]const u32 {
    var ids = base_ids;
    var closed = base_closed;
    // MiniMax-M3 thinks adaptively: with thinking off, its reply begins after the `</mm:think>` the prompt ends with
    if (!thinking and generation and std.mem.eql(u8, srv.markers.close, @import("reply_text.zig").mm_markers.close)) {
        if (srv.text.tokenId(srv.markers.close)) |close| return try std.mem.concat(cx.a, u32, &.{ ids, &.{close} });
    }
    if (!thinking and generation and ids.len > 0) {
        const last = try srv.text.decode(cx.a, ids[ids.len - 1 ..]);
        if (std.mem.eql(u8, @import("reply_text.zig").pyStrip(last), "<think>")) {
            const close = srv.text.encode(cx.a, "</think>", false) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Template => &[_]u32{},
            };
            if (close.len == 1) {
                ids = try std.mem.concat(cx.a, u32, &.{ ids, close });
                closed = true;
            }
        }
    }
    if (require_off and !thinking and generation and srv.info.capability(.thinking_applicable) and !srv.thinking_switch and !closed)
        return cx.refuse("thinking off is not supported by this chat template: it has no thinking switch or closable generation prefix");
    return ids;
}

/// True iff every span in `full` starting before `cut` matches `prefix` exactly and none crosses `cut`.
pub fn spansPrefixMatch(prefix: []const model_text.Span, full: []const model_text.Span, cut: usize) bool {
    var i: usize = 0;
    for (full) |p| {
        if (p[0] >= cut) break;
        if (p[1] > cut) return false;
        if (i >= prefix.len or prefix[i][0] != p[0] or prefix[i][1] != p[1]) return false;
        i += 1;
    }
    return i == prefix.len;
}

/// The messages as this template reads them: normalized for it, with call arguments as objects (not Kimi's).
pub fn templateMessages(srv: *Server, cx: *Cx, messages: Value, tools: []const Value) errors.Refused!Value {
    const messages_in = if (srv.text.vtable.format == .kimi) messages else try messages_mod.normalizeWith(cx, messages, srv.late_system, srv.needs_user_after_tool, srv.media());
    const normalized = if (srv.text.vtable.format == .kimi or srv.text.native_deepseek) messages_in else try messages_mod.toolArguments(cx, messages_in);
    // Flash Next's positional tool_response blocks carry no call IDs, on every backend; tools pick the render mode
    if (srv.text.positionalResults(tools.len > 0) and normalized == .array)
        try messages_mod.orderParallelResults(cx.a, normalized.array);
    return normalized;
}

/// ``hidden_tools`` as a list of strings, from the request fields (a chat plan copies it) or a whole body's kwargs.
fn hiddenTools(fields: Value) ?Value {
    const list = fields.get("hidden_tools") orelse blk: {
        const kwargs = fields.get("chat_template_kwargs") orelse return null;
        break :blk kwargs.get("hidden_tools") orelse return null;
    };
    if (list != .array) return null;
    for (list.array) |item| if (item != .string) return null;
    return list;
}

test "hiddenTools: a list of strings from the request fields or the whole body, nothing else" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { body: []const u8, want: ?usize }{
        .{ .body = "{}", .want = null },
        .{ .body = "{\"hidden_tools\":[\"a\",\"b\"]}", .want = 2 },
        .{ .body = "{\"chat_template_kwargs\":{\"hidden_tools\":[\"a\"]}}", .want = 1 },
        .{ .body = "{\"hidden_tools\":\"a\"}", .want = null },
        .{ .body = "{\"hidden_tools\":[\"a\",1]}", .want = null },
    };
    for (cases) |c| {
        const got = hiddenTools((try json.parse(a, c.body)).ok);
        try std.testing.expectEqual(c.want, if (got) |g| g.array.len else null);
    }
}

/// The template switches a request renders with.
pub fn renderOptions(srv: *const Server, cx: *const Cx, tools: []const Value, thinking: bool, effort: ?[]const u8, generation: bool) model_text.RenderOptions {
    return .{
        .tools = if (tools.len > 0) Value{ .array = @constCast(tools) } else null,
        .add_generation_prompt = generation,
        .enable_thinking = thinking,
        .reasoning_effort = if (thinking) effort else cx.named_effort orelse srv.off_effort,
        .clear_thinking = cx.clear_thinking,
        .tool_choice = cx.template_fields.get("tool_choice"),
        .response_format = cx.template_fields.get("response_format"),
        .hidden_tools = hiddenTools(cx.template_fields),
        .images = srv.info.vision != null,
    };
}

/// Info.thinking_switch at start-up: a simple chat's explicit off passes the same render and refusal as a request.
pub fn thinkingSwitch(srv: *Server) std.mem.Allocator.Error!bool {
    if (!srv.info.capability(.thinking_applicable) or srv.thinking_switch) return true;
    var arena = std.heap.ArenaAllocator.init(srv.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const user = try json.newObject(a);
    try user.put(a, "role", .{ .string = "user" });
    try user.put(a, "content", .{ .string = "x" });
    const list = try a.alloc(Value, 1);
    list[0] = .{ .object = user };
    _ = renderRequest(srv, &cx, .{ .array = list }, &.{}, false, null, true, true) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Refused => return false,
    };
    return true;
}

const RenderedIds = struct { ids: []u32, closed: bool };

/// The template's ids for `messages`; with image input, a marker the text spells is ordinary text (images.zig).
fn render(srv: *Server, a: std.mem.Allocator, messages: Value, options_: model_text.RenderOptions, problem: *[]const u8, starts: ?*[]const u32, out_rend: ?*model_text.Rendered) model_text.Error!RenderedIds {
    var bytes: []usize = &.{};
    var options = options_;
    if (starts != null) options.message_starts = &bytes;
    // audio input: the messages the chat template renders (audio.zig)
    const literal = try @import("audio_literal.zig").prepare(a, messages, if (srv.info.audio) |o| o.locator else "", srv.text, options);
    const view = if (srv.info.audio) |o| try audio.forTemplate(a, literal.messages, o.locator) else messages;
    var rendered = try literal.restore(a, try srv.text.render(a, view, options, problem));
    if (literal.marker != null) bytes = &.{};
    if (srv.info.vision) |v| if (v.video) |o| if (o.video_text.len > 0) {
        const word = try srv.text.tokenString(a, o.video_token);
        rendered = try rendered.replaceTemplate(a, o.video_text, word);
        bytes = &.{}; // the replacement moves the bytes: no message starts
    };
    if (out_rend) |r| r.* = rendered;
    const ids = try rendered.encode(srv.text, a, problem);
    if (starts) |out| out.* = try @import("message_starts.zig").tokens(srv.text, a, rendered, ids, bytes);
    return .{ .ids = ids, .closed = templateClosed(rendered, srv.markers.close) };
}

/// The template's text for `messages`; with image input, a marker the text spells is ordinary text (images.zig).
pub fn renderText(srv: *Server, a: std.mem.Allocator, messages: Value, options: model_text.RenderOptions, problem: *[]const u8) model_text.Error!model_text.Rendered {
    const literal = try @import("audio_literal.zig").prepare(a, messages, if (srv.info.audio) |o| o.locator else "", srv.text, options);
    const view = if (srv.info.audio) |o| try audio.forTemplate(a, literal.messages, o.locator) else messages;
    var rendered = try literal.restore(a, try srv.text.render(a, view, options, problem));
    if (srv.info.vision) |v| if (v.video) |o| if (o.video_text.len > 0) {
        const word = try srv.text.tokenString(a, o.video_token);
        rendered = try rendered.replaceTemplate(a, o.video_text, word);
    };
    return rendered;
}

/// The template's generation prompt (thinking on or off): what a probe conversation renders past its history.
fn generationPrompt(srv: *Server, cx: *Cx, thinking: bool) errors.Refused![]const u32 {
    const user = try json.newObject(cx.a);
    try user.put(cx.a, "role", .{ .string = "user" });
    try user.put(cx.a, "content", .{ .string = "x" });
    const list = try cx.a.alloc(Value, 1);
    list[0] = .{ .object = user };
    const with = try renderIds(srv, cx, .{ .array = list }, &.{}, thinking, null, true);
    const without = try renderIds(srv, cx, .{ .array = list }, &.{}, thinking, null, false);
    if (without.len >= with.len or !std.mem.eql(u32, with[0..without.len], without)) return &.{};
    return with[without.len..];
}

/// Earlier replies' decoded rows: from each turn's generation prompt end through its closing stop token.
pub fn replySpans(srv: *Server, cx: *Cx, prompt: []const u32) errors.Refused![]const [2]u32 {
    if (srv.eos.len == 0) return &.{};
    var probe: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields }; // a template that refuses the probe leaves the request without spans, not failed
    const openers = [2][]const u32{ generationPrompt(srv, &probe, false) catch &.{}, generationPrompt(srv, &probe, true) catch &.{} };
    var spans: std.ArrayList([2]u32) = .empty;
    var i: usize = 0;
    while (i < prompt.len) {
        var start: ?usize = null;
        var at_min: usize = prompt.len;
        for (openers) |o| if (o.len > 0) if (std.mem.indexOfPos(u32, prompt, i, o)) |at| if (at < at_min) {
            at_min = at;
            start = at + o.len;
        };
        const first = start orelse break;
        const end = std.mem.indexOfAnyPos(u32, prompt, first, srv.eos) orelse break;
        try spans.append(cx.a, .{ @intCast(first), @intCast(end + 1) });
        i = end + 1;
    }
    return spans.items;
}

/// A request's prompt (raw text or ids, else the chat template's) and its marks; an exact memo hit is the same result.
pub fn prepare(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8) errors.Refused!Rendered {
    return prepareWithCapture(srv, cx, input, thinking, effort, null);
}

/// Like `prepare`, optionally populating `capture` on a full text-only render for EOS suffix encoding.
pub fn prepareWithCapture(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8, capture: ?*WarmCapture) errors.Refused!Rendered {
    comptime {
        const want = [_][]const u8{ "ids", "history_len", "rewind_len", "user_end", "images", "audios", "cache_key", "frames", "message_starts", "reasoning_open_at" };
        const names = @typeInfo(Rendered).@"struct".field_names;
        if (names.len != want.len) @compileError("prompt memo: Rendered fields changed");
        for (names, want) |n, w| if (!std.mem.eql(u8, n, w)) @compileError("prompt memo: Rendered field mismatch");
    }
    if (input.prompt == null) cx.template_fields = input.fields;
    const key = try memoKey(srv, cx, input, thinking, effort);
    if (key) |k| if (try srv.prompt_memo.get(srv.io, cx.a, k)) |hit|
        return .{ .ids = hit.ids, .history_len = hit.history_len, .rewind_len = hit.rewind_len, .user_end = hit.user_end, .message_starts = hit.message_starts, .reasoning_open_at = hit.reasoning_open_at };
    const out = try prepareFull(srv, cx, input, thinking, effort, capture);
    if (key) |k| if (out.images.len == 0 and out.audios.len == 0 and out.cache_key.len == 0 and out.frames.len == 0)
        srv.prompt_memo.put(srv.io, k, .{ .ids = out.ids, .history_len = out.history_len, .rewind_len = out.rewind_len, .user_end = out.user_end, .message_starts = out.message_starts, .reasoning_open_at = out.reasoning_open_at });
    return out;
}

/// A memo hit carries only text IDs. Requests with media must still resolve their external content.
pub fn messagesHaveMedia(messages: json.Value, image_type: []const u8) bool {
    if (messages != .array) return false;
    for (messages.array) |m| {
        const content = m.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array) |p| {
            const kind = p.get("type") orelse continue;
            if (kind != .string) continue;
            if (std.mem.eql(u8, kind.string, "image_url") or
                std.mem.eql(u8, kind.string, image_type) or
                std.mem.eql(u8, kind.string, "video_url") or
                std.mem.eql(u8, kind.string, "file") or
                std.mem.eql(u8, kind.string, "input_file"))
            {
                return true;
            }
        }
    }
    return false;
}

/// Every input a text-only preparation reads, as key bytes; null where the memo must not serve (media, prefill, time).
fn memoKey(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8) std.mem.Allocator.Error!?[]const u8 {
    if (!srv.prompt_memo.enabled or input.prefill or srv.info.audio != null) return null;
    if (srv.info.vision != null and input.prompt == null and messagesHaveMedia(input.messages, srv.media().image_type)) return null;
    const salt = if (input.cache_salt != 0) input.cache_salt else cx.cache_salt; // states under one salt serve only it
    var k: @import("prompt_memo.zig").Key = .{ .a = cx.a };
    try k.bytes('v', "tf-prompt-memo-1");
    try k.int(@intFromPtr(srv.text.ctx));
    try k.int(@intFromPtr(srv.text.vtable));
    try k.int(salt);
    if (input.prompt) |p| switch (p) {
        .text => |t| {
            try k.bytes('t', t); // a raw prompt: the tokenizer's ids alone
            return k.out.items;
        },
        .ids => return null,
    };
    // the text's whole template set, told once per model; none (unknown, uncopied or clock-reading) caches nothing
    const templates = srv.prompt_memo.template orelse return null;
    if (srv.text.vtable.format != .template or srv.prompt_memo.owner != srv.text.ctx) return null;
    try k.bytes('T', templates);
    try k.flag('1', srv.text.native_inkling2);
    try k.flag('2', srv.text.native_deepseek);
    try k.flag('3', srv.text.deferred_native);
    try k.bytes('4', srv.late_system);
    try k.flag('5', srv.needs_user_after_tool);
    try k.flag('6', srv.thinking_switch);
    try k.flag('7', srv.info.prompt_cache);
    try k.flag('8', srv.chunks.step > 0);
    try k.flag('9', srv.info.capability(.thinking_applicable));
    try k.bytes('N', srv.info.name);
    const media = srv.media(); // the message normalization reads which parts this server takes
    inline for (.{ "native_deepseek", "images", "videos", "pdfs", "audio" }, 0..) |name, i| try k.flag('m' + @as(u8, i), @field(media, name));
    try k.bytes('P', media.image_type);
    try k.int(media.max_images);
    try k.bytes('C', srv.markers.close);
    try k.optional('O', srv.off_effort);
    try k.flag('h', thinking);
    try k.optional('e', effort);
    try k.flag('x', input.explicit_off);
    try k.flag('c', cx.clear_thinking);
    try k.optional('E', cx.named_effort);
    try k.value(input.messages);
    try k.int(input.tools.len);
    for (input.tools) |tool| try k.value(tool);
    try k.value(input.fields);
    return k.out.items;
}

fn prepareFull(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8, capture: ?*WarmCapture) errors.Refused!Rendered {
    if (input.prompt) |p| switch (p) {
        .text => |t| return .{ .ids = srv.text.encode(cx.a, t, true) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Template => return cx.fail(.server, "the tokenizer cannot encode this prompt", .{}),
        } },
        .ids => |ids| return .{ .ids = ids },
    };
    cx.template_fields = input.fields;
    if (input.prefill) return @import("prefill.zig").prepare(srv, cx, input, thinking, effort);
    var message_starts: []const u32 = &.{};
    const marks = srv.info.prompt_cache or srv.chunks.step > 0; // read only by the prompt cache and prompt cuts
    const cap_on = capture != null and srv.info.vision == null and srv.info.audio == null;
    var prompt_rend: model_text.Rendered = .{ .text = "" };
    var hist_rend: model_text.Rendered = .{ .text = "" };
    const prompt = try renderStartsOut(srv, cx, input.messages, input.tools, thinking, effort, true, input.explicit_off, if (marks) &message_starts else null, if (cap_on) &prompt_rend else null);
    const history = try renderStartsOut(srv, cx, input.messages, input.tools, thinking, effort, false, false, null, if (cap_on) &hist_rend else null);
    var history_len: usize = 0;
    if (history.len > 0 and history.len < prompt.len and std.mem.eql(u32, prompt[0..history.len], history)) history_len = history.len;
    if (history_len == 0 and prompt.len > 1 and std.mem.eql(u32, history, prompt)) history_len = prompt.len - 1; // a template with no generation suffix
    if (history_len > 0) history_len = continuedLen(srv, cx, input.messages, input.tools, thinking, effort, history, history_len);
    // --vision: placeholders expanded to image tokens before the window, chunks and cache see it; no rewind kept
    if (try images.expandWithLimits(srv.info.vision, if (srv.config.vision_urls) images.Fetch.network(srv.io) else null, srv.text, cx, input.messages, prompt, history_len, srv.imageLimitsFor(input.image_bytes, input.image_picture), srv.imageCache())) |x| return .{ .ids = x.ids, .history_len = x.history_len, .images = x.images, .cache_key = x.cache_key, .frames = x.frames };
    // audio input: the rendered prompt with each clip's rows (audio.zig)
    if (try audio.expand(srv.info.audio, cx, input.messages, prompt, history_len)) |x| return .{ .ids = x.ids, .history_len = x.history_len, .audios = x.audios, .cache_key = x.cache_key };
    const count = if (input.messages == .array) input.messages.array.len else 0;
    var rw_rend: model_text.Rendered = .{ .text = "" };
    var rw_ids: []const u32 = &.{};
    const rewind_len = if (srv.info.effectiveRewindCuts()) rewindLenOut(srv, cx, input.messages, count, input.tools, prompt, thinking, effort, if (cap_on) &rw_rend else null, if (cap_on) &rw_ids else null) else 0;
    if (cap_on) if (capture) |c| {
        if (hist_rend.text.len > 0 and hist_rend.segments.len == 0 and history.len > 0) {
            c.hist_rend = hist_rend;
            c.hist_ids = history;
            captureRewindHist(srv.text, prompt_rend, prompt, hist_rend, history, rw_rend, rw_ids, c);
        }
    };
    const reasoning_open_at = if (srv.info.prompt_cache and thinking and srv.info.capability(.reasoning)) detectReasoningOpen(srv, cx.a, prompt) else 0;
    return .{ .ids = prompt, .history_len = history_len, .rewind_len = rewind_len, .user_end = userEnd(input.messages, history_len), .message_starts = message_starts, .reasoning_open_at = reasoning_open_at };
}

/// Token offset of an open reasoning header in `ids` (`<think>`, `[THINK]`, etc.), or 0 when closed/absent.
fn detectReasoningOpen(srv: *const Server, a: std.mem.Allocator, ids: []const u32) u32 {
    if (ids.len < 2) return 0;
    if (srv.think_open_id) |open_id| {
        var i = ids.len;
        while (i > 1) {
            i -= 1;
            if (srv.close_id) |close_id| if (ids[i] == close_id) return 0;
            if (ids[i] == open_id) return @intCast(i);
        }
        return 0;
    }
    const opener = @import("reply_text.zig").openMarker(srv.markers);
    if (opener.len == 0) return 0;
    const open_ids = srv.text.encode(a, opener, false) catch return 0;
    if (open_ids.len == 0 or open_ids.len >= ids.len) return 0;
    const open_pos = std.mem.lastIndexOf(u32, ids, open_ids) orelse return 0;
    if (open_pos == 0) return 0;
    if (srv.close_id) |close_id| {
        if (std.mem.indexOfScalar(u32, ids[open_pos + open_ids.len ..], close_id) != null) return 0;
    } else if (srv.markers.close.len > 0) {
        const close_ids = srv.text.encode(a, srv.markers.close, false) catch &.{};
        if (close_ids.len > 0 and std.mem.indexOf(u32, ids[open_pos + open_ids.len ..], close_ids) != null) return 0;
    }
    return @intCast(open_pos);
}

fn captureRewindHist(t: model_text.Text, prompt_rend: model_text.Rendered, prompt: []const u32, hist_rend: model_text.Rendered, history: []const u32, rw_rend: model_text.Rendered, rw_ids: []const u32, c: *WarmCapture) void {
    if (rw_rend.text.len == 0 or rw_rend.segments.len > 0 or prompt_rend.segments.len > 0) return;
    if (prompt_rend.text.len <= hist_rend.text.len or !std.mem.startsWith(u8, prompt_rend.text, hist_rend.text)) return;
    if (prompt.len <= history.len or !std.mem.startsWith(u32, prompt, history)) return;
    const gen_text = prompt_rend.text[hist_rend.text.len..];
    const gen_ids = prompt[history.len..];
    if (rw_rend.text.len <= gen_text.len or !std.mem.endsWith(u8, rw_rend.text, gen_text)) return;
    if (rw_ids.len <= gen_ids.len or !std.mem.endsWith(u32, rw_ids, gen_ids)) return;
    const cut = rw_rend.text.len - gen_text.len;
    const tok_cut = rw_ids.len - gen_ids.len;
    if (cut == 0 or tok_cut == 0 or rw_ids[tok_cut - 1] != history[history.len - 1]) return;
    for (rw_rend.spans) |p| if (p[1] > cut) return;
    if (!prompt_rend.canSplit(t, hist_rend.text.len, history[history.len - 1])) return;
    if (!rw_rend.canSplit(t, cut, rw_ids[tok_cut - 1])) return;
    c.rewind_hist_rend = .{ .text = rw_rend.text[0..cut], .spans = rw_rend.spans };
    c.rewind_hist_ids = rw_ids[0..tok_cut];
}

/// The history's prefix the next turn repeats (a template may close a tool reply's turn only when nothing follows).
fn continuedLen(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, thinking: bool, effort: ?[]const u8, history: []const u32, history_len: usize) usize {
    if (messages != .array or messages.array.len == 0) return history_len;
    const role = messages.array[messages.array.len - 1].strField("role") orelse return history_len;
    if (!std.mem.eql(u8, role, "tool")) return history_len;
    const list = cx.a.alloc(Value, messages.array.len + 1) catch return history_len;
    @memcpy(list[0..messages.array.len], messages.array);
    const reply = json.newObject(cx.a) catch return history_len;
    reply.put(cx.a, "role", .{ .string = "assistant" }) catch return history_len;
    reply.put(cx.a, "content", .{ .string = "\u{2063}probe" }) catch return history_len;
    list[messages.array.len] = .{ .object = reply };
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const probe = renderIds(srv, &scratch, .{ .array = list }, tools, thinking, effort, false) catch return history_len;
    const i = std.mem.indexOfDiff(u32, history, probe) orelse return history_len;
    return if (i > 0 and i < history_len) i else history_len;
}

/// The history ends the last user only when that user is the final input message. Other ends stay unknown.
fn userEnd(messages: Value, history_len: usize) usize {
    if (messages != .array or messages.array.len == 0) return 0;
    const role = messages.array[messages.array.len - 1].strField("role") orelse return 0;
    return if (std.mem.eql(u8, role, "user")) history_len else 0;
}

test "interior prompt: user end excludes later tool and assistant text" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "user", "tool", "assistant" }) |role| {
        const m = try json.newObject(a);
        defer a.destroy(m);
        defer m.deinit(a);
        try m.put(a, "role", .{ .string = role });
        var list = [_]Value{.{ .object = m }};
        try std.testing.expectEqual(@as(usize, if (std.mem.eql(u8, role, "user")) 131072 else 0), userEnd(.{ .array = &list }, 131072));
    }
    try std.testing.expectEqual(@as(usize, 0), userEnd(.null, 131072));
}

/// Where the latest user message's text starts (of the first `real_count`): the prompt and a probe there agree to it.
pub fn rewindLen(srv: *Server, cx: *Cx, messages: Value, real_count: usize, tools: []const Value, prompt: []const u32, thinking: bool, effort: ?[]const u8) usize {
    return rewindLenOut(srv, cx, messages, real_count, tools, prompt, thinking, effort, null, null);
}

fn rewindLenOut(srv: *Server, cx: *Cx, messages: Value, real_count: usize, tools: []const Value, prompt: []const u32, thinking: bool, effort: ?[]const u8, out_rend: ?*model_text.Rendered, out_ids: ?*[]const u32) usize {
    const list = rewindProbeList(cx.a, messages, real_count) orelse return 0;
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const probe = renderStartsOut(srv, &scratch, .{ .array = list }, tools, thinking, effort, true, false, null, out_rend) catch return 0;
    if (out_ids) |o| o.* = probe;
    const i = std.mem.indexOfDiff(u32, prompt, probe) orelse return 0;
    return if (i < prompt.len) i else 0;
}

/// Computes `rewindLen`, skipping BPE when real probed Jinja text proves exact equality with `cached_rw`.
pub fn rewindLenWithPrefix(srv: *Server, cx: *Cx, messages: Value, real_count: usize, tools: []const Value, prompt: []const u32, thinking: bool, effort: ?[]const u8, cached_prompt: []const u32, cached_rewind: usize, cached_rw: model_text.Rendered, cached_rw_ids: []const u32, reused: ?*bool) usize {
    const list = rewindProbeList(cx.a, messages, real_count) orelse return 0;
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const normalized = templateMessages(srv, &scratch, .{ .array = list }, tools) catch return 0;
    var problem: []const u8 = "";
    const options = renderOptions(srv, &scratch, tools, thinking, effort, true);
    const rend = renderText(srv, cx.a, normalized, options, &problem) catch return 0;
    const cut = cached_rw.text.len;
    if (cached_rewind > 0 and cut > 0 and cached_rw_ids.len > cached_rewind and prompt.len > cached_rewind and
        cached_prompt.len > cached_rewind and std.mem.eql(u32, prompt[0 .. cached_rewind + 1], cached_prompt[0 .. cached_rewind + 1]) and
        rend.segments.len == 0 and rend.text.len > cut and std.mem.startsWith(u8, rend.text, cached_rw.text) and
        spansPrefixMatch(cached_rw.spans, rend.spans, cut) and rend.canSplit(srv.text, cut, cached_rw_ids[cached_rw_ids.len - 1]))
    {
        if (reused) |r| r.* = true;
        return cached_rewind;
    }
    const raw = rend.encode(srv.text, cx.a, &problem) catch return 0;
    const probe = finishThinkingClose(srv, &scratch, raw, templateClosed(rend, srv.markers.close), thinking, true, false) catch return 0;
    const i = std.mem.indexOfDiff(u32, prompt, probe) orelse return 0;
    return if (i < prompt.len) i else 0;
}

fn rewindProbeList(a: std.mem.Allocator, messages: Value, real_count: usize) ?[]Value {
    if (messages != .array or real_count > messages.array.len) return null;
    const user_index = for (0..real_count) |n| {
        const i = real_count - 1 - n;
        const role = messages.array[i].strField("role") orelse continue;
        if (std.mem.eql(u8, role, "user")) break i;
    } else return null;
    if (messages.array[user_index] != .object) return null;
    const list = a.dupe(Value, messages.array) catch return null;
    const user = json.copyObject(a, messages.array[user_index].object) catch return null;
    user.put(a, "content", .{ .string = "\u{2063}probe" }) catch return null;
    list[user_index] = .{ .object = user };
    return list;
}

/// A reusable system prefix, found with a probe in place of the first user message; zero below 512 tokens.
pub fn systemPrefixLen(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, prompt_ids: []const u32, thinking: bool, effort: ?[]const u8) usize {
    return systemPrefixRawLen(srv, cx, messages, tools, prompt_ids, thinking, effort).len;
}

/// Like `systemPrefixLen`, also returning the exact unthresholded shared-prefix length for EOS verification.
pub fn systemPrefixRawLen(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, prompt_ids: []const u32, thinking: bool, effort: ?[]const u8) SystemPrefix {
    if (messages != .array) return .{};
    const first_user = for (messages.array, 0..) |m, i| {
        const role = m.get("role") orelse continue;
        if (role == .string and std.mem.eql(u8, role.string, "user")) break i;
    } else return .{};
    const probe = cx.a.alloc(Value, first_user + 1) catch return .{};
    @memcpy(probe[0..first_user], messages.array[0..first_user]);
    const user = json.newObject(cx.a) catch return .{};
    user.put(cx.a, "role", .{ .string = "user" }) catch return .{};
    user.put(cx.a, "content", .{ .string = "\u{2063}probe" }) catch return .{};
    probe[first_user] = .{ .object = user };
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const other = renderIds(srv, &scratch, .{ .array = probe }, tools, thinking, effort, true) catch return .{};
    var shared: usize = 0;
    while (shared < @min(prompt_ids.len, other.len) and prompt_ids[shared] == other[shared]) shared += 1;
    return .{ .len = if (shared >= 512) shared else 0, .shared = shared, .known = true };
}

/// A closing suffix represents the template's off mode only when no request range wrote it.
fn templateClosed(rendered: model_text.Rendered, close: []const u8) bool {
    const stripped = @import("reply_text.zig").pyStrip(rendered.text);
    if (!std.mem.endsWith(u8, stripped, close)) return false;
    const end = @intFromPtr(stripped.ptr) - @intFromPtr(rendered.text.ptr) + stripped.len;
    return rendered.isTemplate(end - close.len, end);
}

test "thinking request: a quoted close is not a template-authored closing suffix" {
    const rendered: model_text.Rendered = .{ .text = "  H</think>\n " };
    try std.testing.expect(templateClosed(rendered, "</think>"));
    var quoted = rendered;
    quoted.spans = &.{.{ 3, 11 }};
    try std.testing.expect(!templateClosed(quoted, "</think>"));
    try std.testing.expect(!templateClosed(.{ .text = "</think> H" }, "</think>"));
}
