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
pub const Rendered = struct { ids: []const u32, history_len: usize = 0, rewind_len: usize = 0, user_end: usize = 0, images: []const api.Image = &.{}, audios: []const api.Audio = &.{}, cache_key: []const u32 = &.{}, frames: []const ?api.Size = &.{}, message_starts: []const u32 = &.{} };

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
    const normalized = try templateMessages(srv, cx, messages);
    var problem: []const u8 = "";
    const options = renderOptions(srv, cx, tools, thinking, effort, generation);
    const rendered = render(srv, cx.a, normalized, options, &problem, starts) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Template => return cx.fail(.request, "{s}", .{problem}),
    };
    var ids = rendered.ids;
    var closed = rendered.closed;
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

/// The messages as this template reads them: normalized for it, with call arguments as objects (not Kimi's).
pub fn templateMessages(srv: *Server, cx: *Cx, messages: Value) errors.Refused!Value {
    const messages_in = if (srv.text.vtable.format == .kimi) messages else try messages_mod.normalizeWith(cx, messages, srv.late_system, srv.needs_user_after_tool, srv.media());
    const normalized = if (srv.text.vtable.format == .kimi or srv.text.native_deepseek) messages_in else try messages_mod.toolArguments(cx, messages_in);
    // Flash Next's positional tool_response blocks carry no call IDs.
    if (std.mem.eql(u8, srv.info.name, "flashnext-zig") and normalized == .array)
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
fn render(srv: *Server, a: std.mem.Allocator, messages: Value, options_: model_text.RenderOptions, problem: *[]const u8, starts: ?*[]const u32) model_text.Error!RenderedIds {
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
    comptime {
        const want = [_][]const u8{ "ids", "history_len", "rewind_len", "user_end", "images", "audios", "cache_key", "frames", "message_starts" };
        const names = @typeInfo(Rendered).@"struct".field_names;
        if (names.len != want.len) @compileError("prompt memo: Rendered fields changed");
        for (names, want) |n, w| if (!std.mem.eql(u8, n, w)) @compileError("prompt memo: Rendered field mismatch");
    }
    if (input.prompt == null) cx.template_fields = input.fields;
    const key = try memoKey(srv, cx, input, thinking, effort);
    if (key) |k| if (try srv.prompt_memo.get(srv.io, cx.a, k)) |hit|
        return .{ .ids = hit.ids, .history_len = hit.history_len, .rewind_len = hit.rewind_len, .user_end = hit.user_end, .message_starts = hit.message_starts };
    const out = try prepareFull(srv, cx, input, thinking, effort);
    if (key) |k| if (out.images.len == 0 and out.audios.len == 0 and out.cache_key.len == 0 and out.frames.len == 0)
        srv.prompt_memo.put(srv.io, k, .{ .ids = out.ids, .history_len = out.history_len, .rewind_len = out.rewind_len, .user_end = out.user_end, .message_starts = out.message_starts });
    return out;
}

/// Every input a text-only preparation reads, as key bytes; null where the memo must not serve (media, prefill, time).
fn memoKey(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8) std.mem.Allocator.Error!?[]const u8 {
    if (!srv.prompt_memo.enabled or input.prefill or srv.info.vision != null or srv.info.audio != null) return null;
    const raw = if (input.cache_salt != 0) input.cache_salt else cx.cache_salt; // states under one salt serve only it
    const salt = @import("cache_salt.zig").withAdapter(&srv.tool_ids, raw, input.adapter);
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

fn prepareFull(srv: *Server, cx: *Cx, input: chat.Input, thinking: bool, effort: ?[]const u8) errors.Refused!Rendered {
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
    const prompt = try renderStarts(srv, cx, input.messages, input.tools, thinking, effort, true, input.explicit_off, if (marks) &message_starts else null);
    const history = try renderIds(srv, cx, input.messages, input.tools, thinking, effort, false);
    var history_len: usize = 0;
    if (history.len > 0 and history.len < prompt.len and std.mem.eql(u32, prompt[0..history.len], history)) history_len = history.len;
    if (history_len == 0 and prompt.len > 1 and std.mem.eql(u32, history, prompt)) history_len = prompt.len - 1; // a template with no generation suffix
    if (history_len > 0) history_len = continuedLen(srv, cx, input.messages, input.tools, thinking, effort, history, history_len);
    // --vision: placeholders expanded to image tokens before the window, chunks and cache see it; no rewind kept
    if (try images.expandWithLimits(srv.info.vision, if (srv.config.vision_urls) images.Fetch.network(srv.io) else null, srv.text, cx, input.messages, prompt, history_len, srv.imageLimitsFor(input.image_bytes, input.image_picture), srv.imageCache())) |x| return .{ .ids = x.ids, .history_len = x.history_len, .images = x.images, .cache_key = x.cache_key, .frames = x.frames };
    // audio input: the rendered prompt with each clip's rows (audio.zig)
    if (try audio.expand(srv.info.audio, cx, input.messages, prompt, history_len)) |x| return .{ .ids = x.ids, .history_len = x.history_len, .audios = x.audios, .cache_key = x.cache_key };
    const count = if (input.messages == .array) input.messages.array.len else 0;
    const rewind_len = if (srv.info.prompt_cache) rewindLen(srv, cx, input.messages, count, input.tools, prompt, thinking, effort) else 0; // one more render
    return .{ .ids = prompt, .history_len = history_len, .rewind_len = rewind_len, .user_end = userEnd(input.messages, history_len), .message_starts = message_starts };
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
    if (messages != .array or real_count > messages.array.len) return 0;
    const user_index = for (0..real_count) |n| {
        const i = real_count - 1 - n;
        const role = messages.array[i].strField("role") orelse continue;
        if (std.mem.eql(u8, role, "user")) break i;
    } else return 0;
    if (messages.array[user_index] != .object) return 0;
    const list = cx.a.dupe(Value, messages.array) catch return 0;
    const user = json.copyObject(cx.a, messages.array[user_index].object) catch return 0;
    user.put(cx.a, "content", .{ .string = "\u{2063}probe" }) catch return 0;
    list[user_index] = .{ .object = user };
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const probe = renderIds(srv, &scratch, .{ .array = list }, tools, thinking, effort, true) catch return 0;
    const i = std.mem.indexOfDiff(u32, prompt, probe) orelse return 0;
    return if (i < prompt.len) i else 0;
}

/// A reusable system prefix, found with a probe in place of the first user message; zero below 512 tokens.
pub fn systemPrefixLen(srv: *Server, cx: *Cx, messages: Value, tools: []const Value, prompt_ids: []const u32, thinking: bool, effort: ?[]const u8) usize {
    if (messages != .array) return 0;
    const first_user = for (messages.array, 0..) |m, i| {
        const role = m.get("role") orelse continue;
        if (role == .string and std.mem.eql(u8, role.string, "user")) break i;
    } else return 0;
    const probe = cx.a.alloc(Value, first_user + 1) catch return 0;
    @memcpy(probe[0..first_user], messages.array[0..first_user]);
    const user = json.newObject(cx.a) catch return 0;
    user.put(cx.a, "role", .{ .string = "user" }) catch return 0;
    user.put(cx.a, "content", .{ .string = "\u{2063}probe" }) catch return 0;
    probe[first_user] = .{ .object = user };
    var scratch: Cx = .{ .a = cx.a, .clear_thinking = cx.clear_thinking, .named_effort = cx.named_effort, .template_fields = cx.template_fields };
    const other = renderIds(srv, &scratch, .{ .array = probe }, tools, thinking, effort, true) catch return 0;
    var shared: usize = 0;
    while (shared < @min(prompt_ids.len, other.len) and prompt_ids[shared] == other[shared]) shared += 1;
    return if (shared >= 512) shared else 0;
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
