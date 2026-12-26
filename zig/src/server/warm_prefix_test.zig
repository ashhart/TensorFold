//! Real-HfText differential tests for EOS warm prefix reuse, adversarial templates, BPE seams and compaction.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server_mod = @import("server.zig");
const chat = @import("chat.zig");
const warm = @import("warm.zig");
const errors = @import("errors.zig");
const hf_text = @import("hf_text.zig");
const anthropic_translate = @import("anthropic_translate.zig");
const control_fixture = @import("control_tokens_fixture.zig");
const Server = server_mod.Server;
const Value = json.Value;

const CaptureEngine = struct {
    gpa: std.mem.Allocator,
    bg_prompt: []u32 = &.{},
    bg_rewind: u32 = 0,
    bg_chunks: []u32 = &.{},
    submits: usize = 0,

    fn deinit(e: *CaptureEngine) void {
        if (e.bg_prompt.len > 0) e.gpa.free(e.bg_prompt);
        if (e.bg_chunks.len > 0) e.gpa.free(e.bg_chunks);
    }

    fn reset(e: *CaptureEngine) void {
        e.deinit();
        e.bg_prompt = &.{};
        e.bg_rewind = 0;
        e.bg_chunks = &.{};
        e.submits = 0;
    }

    fn engine(e: *CaptureEngine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = infoFn, .submit = submitFn, .cancel = cancelFn, .status = statusFn, .memory = memoryFn, .drain = drainFn } };
    }

    fn infoFn(_: *anyopaque) api.Info {
        return .{ .lanes = 2, .context_window = 4096, .prompt_cache = true, .warm_turns = true }; // the default keeps the cut
    }

    fn submitFn(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *CaptureEngine = @ptrCast(@alignCast(ctx));
        e.submits += 1;
        if (request.background and request.max_tokens == 0) {
            if (e.bg_prompt.len > 0) e.gpa.free(e.bg_prompt);
            if (e.bg_chunks.len > 0) e.gpa.free(e.bg_chunks);
            e.bg_prompt = e.gpa.dupe(u32, request.prompt) catch &.{};
            e.bg_rewind = request.rewind_len;
            e.bg_chunks = e.gpa.dupe(u32, request.chunks) catch &.{};
        }
        const done = api.Event{ .finished = .{ .reason = .stop } };
        sink.event(sink.ctx, id, &done);
    }

    fn cancelFn(_: *anyopaque, _: api.Id) void {}
    fn statusFn(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memoryFn(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn drainFn(_: *anyopaque) void {}
};

const NeverGone = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

fn writeCustomHfDir(io: std.Io, tmp: *std.testing.TmpDir, a: std.mem.Allocator, tok_json: []const u8, template: []const u8) ![]u8 {
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "generation_config.json", .data = "{\"eos_token_id\":1001}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tok_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = template });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

fn chatmlTokenizerJson(a: std.mem.Allocator, merges_json: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(a, "{\"version\":\"1.0\",\"decoder\":{\"type\":\"Fuse\"},\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (32..127) |ch| {
        const idx = ch - 32;
        if (idx > 0) try out.append(a, ',');
        const c: u8 = @intCast(ch);
        if (c == '"' or c == '\\') {
            try out.print(a, "\"\\{c}\":{d}", .{ c, idx });
        } else {
            try out.print(a, "\"{c}\":{d}", .{ c, idx });
        }
    }
    try out.appendSlice(a, ",\"\\n\":95,\"\\u2063\":96,\"ab\":97,\"<|im_start|>\":1000,\"<|im_end|>\":1001,\"<think>\":1002,\"</think>\":1003},\"merges\":");
    try out.appendSlice(a, merges_json);
    try out.appendSlice(a, "},\"added_tokens\":[{\"id\":1000,\"content\":\"<|im_start|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1001,\"content\":\"<|im_end|>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1002,\"content\":\"<think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1003,\"content\":\"</think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}]}");
    return out.toOwnedSlice(a);
}

fn openServer(a: std.mem.Allocator, gpa: std.mem.Allocator, dir: []const u8, eng: *CaptureEngine) !struct { text: *hf_text.HfText, srv: *Server } {
    var problem: []const u8 = "";
    const text = try hf_text.HfText.load(gpa, std.testing.io, dir, null, a, &problem);
    errdefer text.deinit();
    const srv = try Server.init(gpa, std.testing.io, eng.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    srv.info.prompt_cache = true;
    srv.info.warm_turns = true;
    // rewind_cuts stays at its default (on): the fake's store keeps the cut, so the warm pass reuses its probed barrier
    srv.prompt_memo.enabled = false;
    return .{ .text = text, .srv = srv };
}

fn diffCase(srv: *Server, eng: *CaptureEngine, a: std.mem.Allocator, messages: Value, fields: Value, reply_msg: Value, reasoning: ?[]const u8, thinking: bool, want_reuse: bool) !warm.Stats {
    const fobj = try json.copyObject(a, fields.object);
    try fobj.put(a, "enable_thinking", .{ .bool = thinking });
    const input: chat.Input = .{ .messages = messages, .fields = .{ .object = fobj } };
    var cx: errors.Cx = .{ .a = a };
    const prepared = try chat.prepare(srv, &cx, input, NeverGone{});
    srv.release(prepared.preparing, prepared.request);
    try std.testing.expectEqual(thinking, prepared.thinking);

    eng.reset();
    warm.reply(srv, input, reply_msg, reasoning, thinking, null, prepared.prompt_len, false);
    try std.testing.expect(eng.bg_prompt.len > 0);
    const cold_prompt = try a.dupe(u32, eng.bg_prompt);
    const cold_rewind = eng.bg_rewind;
    const cold_chunks = try a.dupe(u32, eng.bg_chunks);

    eng.reset();
    var stats: warm.Stats = .{};
    warm.replyWithStats(srv, input, reply_msg, reasoning, thinking, null, prepared.prompt_len, false, prepared.warm_prefix, &stats);
    try std.testing.expectEqualSlices(u32, cold_prompt, eng.bg_prompt);
    try std.testing.expectEqual(cold_rewind, eng.bg_rewind);
    try std.testing.expectEqualSlices(u32, cold_chunks, eng.bg_chunks);
    if (want_reuse) {
        try std.testing.expectEqual(@as(usize, 2), stats.suffix_reused);
        try std.testing.expect(stats.system_reused);
        try std.testing.expect(stats.rewind_reused);
    } else {
        try std.testing.expectEqual(@as(usize, 0), stats.suffix_reused);
    }
    return stats;
}

test "warm prefix: real HfText ChatML and GLM templates reuse suffix, system and rewind bit-for-bit" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 0, 1 }) |kind| {
        var fx = try control_fixture.Fixture.init(t.allocator, kind);
        defer fx.deinit();
        var eng: CaptureEngine = .{ .gpa = t.allocator };
        defer eng.deinit();
        var opened = try openServer(a, t.allocator, fx.path, &eng);
        defer opened.text.deinit();
        defer opened.srv.deinit();
        const empty_fields = (try json.parse(a, "{}")).ok;
        const turn1 = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"Rules.\"},{\"role\":\"user\",\"content\":\"Hello\"}]")).ok;
        const multi = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"Rules.\"},{\"role\":\"user\",\"content\":\"First\"},{\"role\":\"assistant\",\"content\":\"Done\"},{\"role\":\"user\",\"content\":\"Second\"}]")).ok;
        const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"Answer\"}")).ok;
        for ([_]Value{ turn1, multi }) |msgs| {
            _ = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, "Thought", true, true);
            _ = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, null, false, true);
        }
    }
}

test "warm prefix: loop.index0 and context-mutating templates match cold full render token-for-token" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tok_json = try chatmlTokenizerJson(a, "[]");
    const msgs = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"rules\"},{\"role\":\"user\",\"content\":\"go\"}]")).ok;
    const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"ok\"}")).ok;
    const empty_fields = (try json.parse(a, "{}")).ok;

    // Counterexample 1: loop.index0 changes every assistant/user header by actual message index.
    {
        const tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}:{{ loop.index0 }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant:{{ messages|length }}\n{% endif %}";
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try writeCustomHfDir(t.io, &tmp, a, tok_json, tmpl);
        var eng: CaptureEngine = .{ .gpa = t.allocator };
        defer eng.deinit();
        var opened = try openServer(a, t.allocator, dir, &eng);
        defer opened.text.deinit();
        defer opened.srv.deinit();
        const stats = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, null, false, true);
        try t.expectEqual(@as(usize, 2), stats.suffix_reused);
        const decoded = try opened.srv.text.decode(a, eng.bg_prompt);
        try t.expect(std.mem.indexOf(u8, decoded, "assistant:2\nok") != null);
        try t.expect(std.mem.indexOf(u8, decoded, "user:3\n") != null);
    }

    // Counterexample 2: context-dependent template mutates earlier system prefix when messages|length > 3.
    {
        const tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}{% if m.role == 'system' and messages|length > 3 %}#shift{% endif %}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try writeCustomHfDir(t.io, &tmp, a, tok_json, tmpl);
        var eng: CaptureEngine = .{ .gpa = t.allocator };
        defer eng.deinit();
        var opened = try openServer(a, t.allocator, dir, &eng);
        defer opened.text.deinit();
        defer opened.srv.deinit();
        const stats = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, null, false, false);
        try t.expect(!stats.system_reused and !stats.rewind_reused);
        const decoded = try opened.srv.text.decode(a, eng.bg_prompt);
        try t.expect(std.mem.indexOf(u8, decoded, "rules#shift") != null);
    }
}

test "warm prefix: BPE cross-boundary merge without added token declines barrier and matches cold render" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tok_json = try chatmlTokenizerJson(a, "[[\"a\",\"b\"]]");
    const tmpl = "{% for m in messages %}{{ m.content }}{% endfor %}";
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try writeCustomHfDir(t.io, &tmp, a, tok_json, tmpl);
    var eng: CaptureEngine = .{ .gpa = t.allocator };
    defer eng.deinit();
    var opened = try openServer(a, t.allocator, dir, &eng);
    defer opened.text.deinit();
    defer opened.srv.deinit();
    const msgs = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"a\"}]")).ok;
    const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"b\"}")).ok;
    const empty_fields = (try json.parse(a, "{}")).ok;
    const stats = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, null, false, false);
    try t.expectEqual(@as(usize, 0), stats.suffix_reused);
    try t.expectEqualSlices(u32, &.{97}, eng.bg_prompt); // "a" + "b" merged across boundary into token 97 ("ab")
}

test "warm prefix: compaction mismatch invalidates cached prefix and matches original history cold render" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fx = try control_fixture.Fixture.init(t.allocator, 0);
    defer fx.deinit();
    var eng: CaptureEngine = .{ .gpa = t.allocator };
    defer eng.deinit();
    var opened = try openServer(a, t.allocator, fx.path, &eng);
    defer opened.text.deinit();
    defer opened.srv.deinit();
    const empty_fields = (try json.parse(a, "{}")).ok;
    const orig = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"Rules.\"},{\"role\":\"user\",\"content\":\"Old turn 1\"},{\"role\":\"assistant\",\"content\":\"Old reply 1\"},{\"role\":\"user\",\"content\":\"Current\"}]")).ok;
    const compacted = (try json.parse(a, "[{\"role\":\"system\",\"content\":\"Rules.\"},{\"role\":\"user\",\"content\":\"Memory of the earlier conversation:\\nSummary\"},{\"role\":\"user\",\"content\":\"Current\"}]")).ok;
    const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"Fresh reply\"}")).ok;

    var cx: errors.Cx = .{ .a = a };
    const orig_input: chat.Input = .{ .messages = orig, .fields = empty_fields };
    const comp_input: chat.Input = .{ .messages = compacted, .fields = empty_fields };
    const comp_prepared = try chat.prepare(opened.srv, &cx, comp_input, NeverGone{});
    opened.srv.release(comp_prepared.preparing, comp_prepared.request);
    try t.expect(!comp_prepared.warm_prefix.matches(orig_input, comp_prepared.thinking, comp_prepared.effort, &cx));

    eng.reset();
    warm.reply(opened.srv, orig_input, reply, null, false, null, comp_prepared.prompt_len, false);
    const cold_prompt = try a.dupe(u32, eng.bg_prompt);
    const cold_rewind = eng.bg_rewind;

    eng.reset();
    var stats: warm.Stats = .{};
    warm.replyWithStats(opened.srv, orig_input, reply, null, false, null, comp_prepared.prompt_len, false, comp_prepared.warm_prefix, &stats);
    try t.expectEqual(@as(usize, 0), stats.suffix_reused);
    try t.expect(!stats.system_reused and !stats.rewind_reused);
    try t.expectEqualSlices(u32, cold_prompt, eng.bg_prompt);
    try t.expectEqual(cold_rewind, eng.bg_rewind);
}

test "warm prefix: Turn-1 explicit clear_thinking false and Anthropic keep all echo reasoning" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const turn1 = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"Why?\"}]")).ok;
    const turn2_dropped = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"First\"},{\"role\":\"assistant\",\"content\":\"Ok\"},{\"role\":\"user\",\"content\":\"Why?\"}]")).ok;
    try t.expect(!warm.shouldEchoReasoning(turn1, null));
    try t.expect(!warm.shouldEchoReasoning(turn1, true));
    try t.expect(warm.shouldEchoReasoning(turn1, false));
    try t.expect(!warm.shouldEchoReasoning(turn2_dropped, false));

    const tok_json = try chatmlTokenizerJson(a, "[]");
    const tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content is defined and m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try writeCustomHfDir(t.io, &tmp, a, tok_json, tmpl);
    var eng: CaptureEngine = .{ .gpa = t.allocator };
    defer eng.deinit();
    var opened = try openServer(a, t.allocator, dir, &eng);
    defer opened.text.deinit();
    defer opened.srv.deinit();

    const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"42\"}")).ok;
    const anth_req = (try json.parse(a, "{\"model\":\"m\",\"max_tokens\":64,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":32},\"context_management\":{\"edits\":[{\"type\":\"clear_thinking_20251015\",\"keep\":\"all\"}]},\"messages\":[{\"role\":\"user\",\"content\":\"Why?\"}]}")).ok;
    var cx: errors.Cx = .{ .a = a };
    const translated = try anthropic_translate.translate(&cx, anth_req, false);
    const kwargs = translated.get("chat_template_kwargs").?;
    try t.expectEqual(false, kwargs.get("clear_thinking").?.bool);

    const keep_fields = (try json.parse(a, "{\"clear_thinking\":false}")).ok;
    _ = try diffCase(opened.srv, &eng, a, turn1, keep_fields, reply, "Because.", true, true);
    const kept_text = try opened.srv.text.decode(a, eng.bg_prompt);
    try t.expect(std.mem.indexOf(u8, kept_text, "<think>Because.</think>42") != null);

    const empty_fields = (try json.parse(a, "{}")).ok;
    _ = try diffCase(opened.srv, &eng, a, turn1, empty_fields, reply, "Because.", true, true);
    const stripped_text = try opened.srv.text.decode(a, eng.bg_prompt);
    try t.expect(std.mem.indexOf(u8, stripped_text, "<think>") == null);
}

const MarkerSet = struct { extra_vocab: []const u8, extra_added: []const u8 };
const ernie_markers = MarkerSet{
    .extra_vocab = ",\"<ernie:think>\":1004,\"</ernie:think>\":1005,\"<ernie:tool_call>\":1006",
    .extra_added = ",{\"id\":1004,\"content\":\"<ernie:think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1005,\"content\":\"</ernie:think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1006,\"content\":\"<ernie:tool_call>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}",
};
const hy4_markers = MarkerSet{
    .extra_vocab = ",\"<think:opensource>\":1004,\"</think:opensource>\":1005,\"<tool_call:opensource>\":1006",
    .extra_added = ",{\"id\":1004,\"content\":\"<think:opensource>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1005,\"content\":\"</think:opensource>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false},{\"id\":1006,\"content\":\"<tool_call:opensource>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}",
};

fn markerTokenizer(a: std.mem.Allocator, c: MarkerSet) ![]const u8 {
    const base_tok = try chatmlTokenizerJson(a, "[]");
    const v_anchor = "\"</think>\":1003";
    const a_anchor = "{\"id\":1003,\"content\":\"</think>\",\"special\":true,\"lstrip\":false,\"rstrip\":false,\"normalized\":false}";
    const vi = std.mem.indexOf(u8, base_tok, v_anchor).? + v_anchor.len;
    const ai = std.mem.indexOf(u8, base_tok, a_anchor).? + a_anchor.len;
    return std.mem.concat(a, u8, &.{ base_tok[0..vi], c.extra_vocab, base_tok[vi..ai], c.extra_added, base_tok[ai..] });
}

test "warm prefix: ERNIE and Hy4 spanless-to-masked marker transition declines suffix reuse and matches cold render" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tmpl = "<think>{% for m in messages %}{% if m.role == 'assistant' or loop.index0 > 0 %}<|im_start|>{{ m.content }}<|im_end|>{% endif %}{% endfor %}";
    const msgs = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"go\"}]")).ok;
    const reply = (try json.parse(a, "{\"role\":\"assistant\",\"content\":\"ok\"}")).ok;
    const empty_fields = (try json.parse(a, "{}")).ok;

    for ([_]MarkerSet{ ernie_markers, hy4_markers }) |c| {
        const tok_json = try markerTokenizer(a, c);
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try writeCustomHfDir(t.io, &tmp, a, tok_json, tmpl);
        var eng: CaptureEngine = .{ .gpa = t.allocator };
        defer eng.deinit();
        var opened = try openServer(a, t.allocator, dir, &eng);
        defer opened.text.deinit();
        defer opened.srv.deinit();
        const stats = try diffCase(opened.srv, &eng, a, msgs, empty_fields, reply, null, true, false);
        try t.expectEqual(@as(usize, 0), stats.suffix_reused);
        try t.expect(!stats.rewind_reused);
        try t.expectEqual(@as(u32, 1002), eng.bg_prompt[0]);
    }
}

test "warm prefix: shadow_prefill export defaults off and maps reasoning echo to dual branches" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg = warm.shadow_prefill.Config{};
    try t.expect(!cfg.enabled);
    const turn1 = (try json.parse(a, "[{\"role\":\"user\",\"content\":\"Hi\"}]")).ok;
    try t.expectEqual(warm.shadow_prefill.BranchMode.stripped_think, warm.shadowBranchFor(turn1, null));
    try t.expectEqual(warm.shadow_prefill.BranchMode.keep_reply, warm.shadowBranchFor(turn1, false));
}

test {
    _ = @import("shadow_prefill_test.zig");
}

test "Hy4 chat: thinking off sends no_think while thinking on keeps high" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tmpl = "{% if reasoning_effort is not defined %}{% set reasoning_effort = 'high' %}{% endif %}" ++
        "{{ reasoning_effort }}<think:opensource>{% if reasoning_effort == 'no_think' %}</think:opensource>{% endif %}";
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try writeCustomHfDir(t.io, &tmp, a, try markerTokenizer(a, hy4_markers), tmpl);
    var eng: CaptureEngine = .{ .gpa = t.allocator };
    defer eng.deinit();
    const opened = try openServer(a, t.allocator, dir, &eng);
    defer opened.text.deinit();
    defer opened.srv.deinit();
    try t.expect(opened.srv.info.thinking_switch);
    const base = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],";
    const reasoning = (try @import("status_models.zig").modelReasoning(a, opened.srv)).?;
    const levels = reasoning.get("supported_efforts").?.array;
    try t.expectEqual(@as(usize, 2), levels.len);
    try t.expectEqualStrings("high", levels[0].string);
    try t.expectEqualStrings("none", levels[1].string);
    const cases = [_]struct { field: []const u8, want: []const u8, effort: []const u8 = "no_think" }{
        .{ .field = "\"reasoning_effort\":\"none\"}", .want = "no_think<think></think>" },
        .{ .field = "\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = "no_think<think></think>" },
        .{ .field = "\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = "no_think<think></think>" },
        .{ .field = "\"reasoning_effort\":\"high\"}", .want = "high<think>", .effort = "high" },
    };
    for (cases) |c| {
        var cx: errors.Cx = .{ .a = a };
        const raw = try std.mem.concat(a, u8, &.{ base, c.field });
        const body = (try json.parse(a, raw)).ok;
        const input = try @import("openai.zig").chatInput(opened.srv, &cx, body);
        {
            const prepared = try chat.prepare(opened.srv, &cx, input, NeverGone{});
            defer opened.srv.release(prepared.preparing, prepared.request);
            try t.expectEqualStrings(c.want, try opened.srv.text.decode(a, prepared.request.prompt));
        }
        const reply = try @import("late_system_test.zig").exchange(opened.srv, "/v1/chat/completions", raw);
        defer t.allocator.free(reply.body);
        try t.expectEqual(@as(u16, 200), reply.status);
        const whole = (try json.parse(a, reply.body)).ok;
        try t.expectEqualStrings(c.effort, whole.get("tensorfold").?.strField("reasoning_effort").?);
    }
}

test "Hy4 chat: no_think requires both the marker tokens and the template effort" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]MarkerSet{ ernie_markers, hy4_markers }, 0..) |markers, i| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const template = if (i == 0) "{{ reasoning_effort == 'no_think' }}" else "{{ enable_thinking }}";
        const dir = try writeCustomHfDir(t.io, &tmp, a, try markerTokenizer(a, markers), template);
        var eng: CaptureEngine = .{ .gpa = t.allocator };
        defer eng.deinit();
        const opened = try openServer(a, t.allocator, dir, &eng);
        defer opened.text.deinit();
        defer opened.srv.deinit();
        try t.expect(!opened.srv.text.hy4_no_think);
    }
}
