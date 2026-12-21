//! Serving-path regression tests: chat.prepare populates reasoning markers for pre-reasoning prefix anchoring.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const HfText = @import("hf_text.zig").HfText;
const Server = @import("server.zig").Server;
const chat = @import("chat.zig");
const openai = @import("openai.zig");
const pc = api.prompt_cache;
const a = std.testing.allocator;
const t = std.testing;

const Fake = struct {
    at: u32 = 0,
    sum: u64 = 0,
    const Saved = struct { at: u32, sum: u64 };
    fn engine(f: *@This()) api.Engine {
        return .{ .ctx = f, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 65536, .prefill_step = 2048, .prompt_cache = true, .prefill_min_chunk = 1, .reasoning = true };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return @sizeOf(Saved);
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) !pc.Saved {
        const f: *@This() = @ptrCast(@alignCast(ptr));
        try t.expectEqual(at, f.at);
        const s = try a.create(Saved);
        s.* = .{ .at = at, .sum = f.sum };
        return s;
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) !void {
        const f: *@This() = @ptrCast(@alignCast(ptr));
        const s: *Saved = @ptrCast(@alignCast(saved));
        f.at = s.at;
        f.sum = s.sum;
    }
    fn drop(_: *anyopaque, saved: pc.Saved) void {
        a.destroy(@as(*Saved, @ptrCast(@alignCast(saved))));
    }
    fn snapshots(f: *@This()) pc.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
};

const Never = struct {
    pub fn check(_: @This()) bool {
        return false;
    }
};

fn fresh(ids: []const u32) u64 {
    var sum: u64 = 0;
    for (ids) |id| sum = sum *% 31 +% id;
    return sum;
}

fn turnMessages(alloc: std.mem.Allocator, include_turn2: bool) !json.Value {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(alloc, "[{\"role\":\"system\",\"content\":\"You are a careful coding agent.\"},{\"role\":\"user\",\"content\":\"Analyze the logs:");
    for (0..220) |i| try out.print(alloc, " entry{d}", .{i});
    try out.appendSlice(alloc, "\"}");
    if (include_turn2) {
        try out.appendSlice(alloc, ",{\"role\":\"assistant\",\"content\":\"Summary ready.\"},{\"role\":\"user\",\"content\":\"Now patch line 42.\"}");
    }
    try out.appendSlice(alloc, "]");
    return (try json.parse(alloc, out.items)).ok;
}

fn runPrepared(srv: *Server, alloc: std.mem.Allocator, f: *Fake, store: *pc.Store, include_turn2: bool) !struct { from: u32, open_at: u32, open_tok: ?u32, history_len: u32, anchor_at: u32, marks: []const u32 } {
    var cx: errors.Cx = .{ .a = alloc };
    const body = try json.newObject(alloc);
    try body.put(alloc, "messages", try turnMessages(alloc, include_turn2));
    try body.put(alloc, "max_tokens", try json.intValue(alloc, 1));
    const input = try openai.chatInput(srv, &cx, .{ .object = body });
    const prepared = try chat.prepare(srv, &cx, input, Never{});
    defer srv.release(prepared.preparing, prepared.request);
    const r = prepared.request;

    const prev_msgs = store.message_starts;
    const prev_open_at = store.reasoning_open_at;
    const prev_open_tok = store.reasoning_open_token;
    store.message_starts = r.message_starts;
    store.reasoning_open_at = r.reasoning_open_at;
    store.reasoning_open_token = r.reasoning_open_token;
    defer {
        store.message_starts = prev_msgs;
        store.reasoning_open_at = prev_open_at;
        store.reasoning_open_token = prev_open_tok;
    }

    const plan = try store.beginUser(alloc, r.prompt, r.history_len, r.rewind_len, r.user_end, r.shared_prefixes, r.chunks, null, r.decode_spans);
    const anchor_at = store.active_anchor_at;
    if (plan.from == 0) {
        f.at = 0;
        f.sum = 0;
    }
    while (f.at < r.prompt.len) {
        f.sum = f.sum *% 31 +% r.prompt[f.at];
        f.at += 1;
        if (std.mem.indexOfScalar(u32, plan.marks, f.at) != null) try t.expect(store.keep(r.prompt, f.at, null, r.chunks, r.decode_spans));
    }
    try t.expectEqual(fresh(r.prompt), f.sum);
    return .{
        .from = plan.from,
        .open_at = r.reasoning_open_at,
        .open_tok = r.reasoning_open_token,
        .history_len = r.history_len,
        .anchor_at = anchor_at,
        .marks = try alloc.dupe(u32, plan.marks),
    };
}

test "reasoning anchor: real Qwen3.8 chat.prepare populates <think> marker, anchors Turn 1, and hits on Turn 2" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const family = @import("thinking_family_fixture.zig");
    var files = try family.init(a, t.io, @embedFile("fixtures/thinking/qwen38.jinja"), @embedFile("fixtures/thinking/qwen38-tokenizer_config.json"), "qwen3_5");
    defer files.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    var f: Fake = .{};
    const srv = try Server.init(alloc, t.io, f.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = true }, null);
    defer srv.deinit();
    try t.expect(srv.think_open_id != null);

    const rules: pc.Rules = .{ .warm = .on, .min_prompt = 0, .min_gap = 64, .chunk = 2048, .chunk_marks = false };
    var store = pc.Store.init(a, f.snapshots(), rules, @sizeOf(Fake.Saved) * 16);
    defer store.deinit();
    store.most = 16;

    // Turn 1 opens <think> in the generation prompt: server populates reasoning_open_at and store tags the anchor.
    const t1 = try runPrepared(srv, alloc, &f, &store, false);
    try t.expect(t1.open_at > 0);
    try t.expectEqual(srv.think_open_id, t1.open_tok);
    try t.expect(t1.anchor_at > 0 and t1.anchor_at <= t1.open_at);
    try t.expect(std.mem.indexOfScalar(u32, t1.marks, t1.anchor_at) != null);
    var anchor_tagged = false;
    for (store.entries.items) |e| if (e.at == t1.anchor_at and e.anchor) {
        anchor_tagged = true;
    };
    try t.expect(anchor_tagged);

    // Turn 2 strips Turn 1's reasoning block and appends a follow-up user turn -> hits the Turn 1 anchor cleanly.
    const t2 = try runPrepared(srv, alloc, &f, &store, true);
    try t.expectEqual(t1.anchor_at, t2.from);
    try t.expectEqual(@as(u64, 1), store.counts.hits);
}

test "reasoning anchor: Mistral [THINK] template populates marker and hits pre-reasoning anchor on Turn 2" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    const mistral_jinja =
        \\{% for m in messages %}{% if m.role == 'system' %}[SYSTEM]{{ m.content }}[/SYSTEM]{% elif m.role == 'user' %}[INST]{{ m.content }}[/INST]{% elif m.role == 'assistant' %}{{ m.content }}</s>{% endif %}{% endfor %}{% if add_generation_prompt %}{% if enable_thinking %}[THINK]{% endif %}{% endif %}
    ;
    const mistral_cfg = "{}";
    const family = @import("thinking_family_fixture.zig");
    var files = try family.init(a, t.io, mistral_jinja, mistral_cfg, "mistral");
    defer files.deinit();
    // Replace tokenizer.json with real Mistral [THINK]/[/THINK] special tokens (without <think>).
    const vocab = try json.newObject(alloc);
    for (0..128) |id| {
        const ch: u8 = @intCast(id);
        try vocab.put(alloc, try alloc.dupe(u8, &.{ch}), try json.intValue(alloc, id));
    }
    const m_markers = [_]struct { text: []const u8, id: usize }{
        .{ .text = "[THINK]", .id = 304 },
        .{ .text = "[/THINK]", .id = 305 },
        .{ .text = "</s>", .id = 127906 },
    };
    const added = try alloc.alloc(json.Value, m_markers.len);
    for (m_markers, 0..) |m, i| {
        try vocab.put(alloc, m.text, try json.intValue(alloc, m.id));
        const entry = try json.newObject(alloc);
        try entry.put(alloc, "id", try json.intValue(alloc, m.id));
        try entry.put(alloc, "content", .{ .string = m.text });
        try entry.put(alloc, "special", .{ .bool = true });
        added[i] = .{ .object = entry };
    }
    const model = try json.newObject(alloc);
    try model.put(alloc, "type", .{ .string = "BPE" });
    try model.put(alloc, "vocab", .{ .object = vocab });
    try model.put(alloc, "merges", .{ .array = &.{} });
    const decoder = try json.newObject(alloc);
    try decoder.put(alloc, "type", .{ .string = "Fuse" });
    const tok = try json.newObject(alloc);
    try tok.put(alloc, "model", .{ .object = model });
    try tok.put(alloc, "decoder", .{ .object = decoder });
    try tok.put(alloc, "added_tokens", .{ .array = added });
    const tok_bytes = try json.stringify(alloc, .{ .object = tok }, .{});
    try files.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = tok_bytes });
    var problem: []const u8 = "";
    const hf = try HfText.load(alloc, t.io, files.path, null, alloc, &problem);
    defer hf.deinit();
    var f: Fake = .{};
    const srv = try Server.init(alloc, t.io, f.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = true }, null);
    defer srv.deinit();
    try t.expectEqual(@as(?u32, 304), srv.think_open_id);

    const rules: pc.Rules = .{ .warm = .on, .min_prompt = 0, .min_gap = 64, .chunk = 2048, .chunk_marks = false };
    var store = pc.Store.init(a, f.snapshots(), rules, @sizeOf(Fake.Saved) * 16);
    defer store.deinit();
    store.most = 16;

    const t1 = try runPrepared(srv, alloc, &f, &store, false);
    try t.expect(t1.open_at > 0);
    try t.expectEqual(srv.think_open_id, t1.open_tok);
    try t.expect(t1.anchor_at > 0 and t1.anchor_at <= t1.open_at);

    const t2 = try runPrepared(srv, alloc, &f, &store, true);
    try t.expectEqual(t1.anchor_at, t2.from);
    try t.expectEqual(@as(u64, 1), store.counts.hits);
}
