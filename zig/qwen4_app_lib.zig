//! A minimal C entry for an app host (an iOS app, or qwen4-app-check on macOS) on one Qwen4 Metal stream.
const std = @import("std");
const M = @import("metal");
const F = @import("qwen4").family;
pub const env = F.app_env;
const G = F.metal_gpu.Gpu(M);
const B = G.Storage;
const E = F.engine.Engine(G);

// On iOS this library is compiled against a std with the Zig 0.17 iOS Io.Threaded fix (zig/build/qwen4_app.zig).

const greedy = @import("qwen4_app_run.zig");
pub const Stats = greedy.Stats;
const Loader = greedy.Loader;
const split = greedy.split;
const now = greedy.now;
const argmax = greedy.argmax;
const roomOn = greedy.roomOn;
const run = greedy.run;

/// Returns 0 on success; on failure `stats.error_name` holds the Zig error name.
pub export fn tf_qwen4_greedy(dir: [*:0]const u8, prompt: [*]const u32, prompt_len: usize, out: [*]u32, max_new: usize, context: usize, stats: *Stats) c_int {
    stats.* = .{};
    run(std.mem.span(dir), prompt[0..prompt_len], out[0..max_new], context, stats) catch |err| {
        const name = @errorName(err);
        const n = @min(name.len, stats.error_name.len - 1);
        @memcpy(stats.error_name[0..n], name[0..n]);
        stats.error_code = 1;
        return 1;
    };
    return 0;
}

// Chat session: the model stays loaded; each turn prefills only what the kept stream has not seen.

const tokenizer = @import("tokenizer");
const template = @import("template");

/// Returns nonzero to stop the turn. `bytes` is a complete UTF-8 piece (not NUL-terminated).
pub const Piece = *const fn (user: ?*anyopaque, bytes: [*]const u8, len: usize) callconv(.c) c_int;

const Message = struct { role: []const u8, content: []u8 };

pub const Session = struct {
    a: std.mem.Allocator,
    threaded: std.Io.Threaded,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    b: B,
    e: *E,
    slot: *E.Slot,
    tok: tokenizer.Tokenizer,
    compiled: template.Compiled,
    /// tokenizer_config.json's *_token strings (template globals, as the server passes them) and its JSON arena.
    arena: std.heap.ArenaAllocator,
    specials: std.json.Value,
    eos: []const u32,
    im_end: u32,
    context: usize,
    /// TF_QWEN4_SYSTEM at open: a system message that heads every conversation (empty: none, as the references).
    system: []const u8 = "",
    history: std.ArrayList(Message) = .empty,
    /// The rendered conversation the stream (plus `pending`) stands for; empty: nothing kept.
    said: std.ArrayList(u8) = .empty,
    /// Ids that belong to the conversation but are not in the stream yet (the reply's last token, its <|im_end|>).
    pending: std.ArrayList(u32) = .empty,
    /// `said` ends where the next user message's content starts (tf_qwen4_prime), not on <|im_end|>.
    open: ?usize = null,
    /// The last turn's prompt ids (fed this turn) and generated ids (the stop token included when sampled).
    last_prompt: std.ArrayList(u32) = .empty,
    last_ids: std.ArrayList(u32) = .empty,
    rng: u64,
};

fn setError(stats: *Stats, err: anyerror) void {
    const name = @errorName(err);
    const n = @min(name.len, stats.error_name.len - 1);
    stats.error_name = @splat(0);
    @memcpy(stats.error_name[0..n], name[0..n]);
    stats.error_code = 1;
}

fn readJsonValue(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) std.json.Value {
    const path = std.fs.path.join(a, &.{ dir, name }) catch return .null;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .null;
    return std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch .null;
}

fn openSession(dir: []const u8, context: usize, stats: *Stats) !*Session {
    const a = split.allocator;
    const s = try a.create(Session);
    errdefer a.destroy(s);
    s.* = .{ .a = a, .threaded = .init_single_threaded, .device = undefined, .queue = undefined, .commands = undefined, .b = undefined, .e = undefined, .slot = undefined, .tok = undefined, .compiled = undefined, .arena = .init(a), .specials = .null, .eos = &.{}, .im_end = 0, .context = context, .rng = @bitCast(@as(i64, @intFromFloat(now() * 1e6)) | 1) };
    // TF_QWEN4_SEED: a fixed seed for the sampler (a repeatable sampled run); unset: seeded by the clock, as above.
    if (try env.seed()) |seed| s.rng = seed | 1;
    errdefer s.arena.deinit();
    const io = s.threaded.io();
    const t0 = now();
    // The text side first: a missing template fails before the weights load.
    const ja = s.arena.allocator();
    s.tok = try tokenizer.loadTokenizer(io, a, dir);
    errdefer s.tok.deinit();
    const source = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(ja, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, ja, .limited(16 << 20))) |text| break :blk text else |_| {}
        }
        return error.NoChatTemplate;
    };
    var diag: template.Diag = .{};
    s.compiled = template.compile(a, source, &diag) catch |err| {
        if (diag.msg.len > 0) std.log.err("qwen4 chat template: {s}", .{diag.msg});
        return err;
    };
    errdefer s.compiled.deinit();
    // Template globals and stop ids as the server's hf_text.zig derives them.
    const config = readJsonValue(ja, io, dir, "tokenizer_config.json");
    var globals: std.json.ObjectMap = .empty;
    if (config == .object) {
        var it = config.object.iterator();
        while (it.next()) |e| {
            if (!std.mem.endsWith(u8, e.key_ptr.*, "_token")) continue;
            switch (e.value_ptr.*) {
                .string => try globals.put(ja, e.key_ptr.*, e.value_ptr.*),
                .object => |o| if (o.get("content")) |c| if (c == .string) try globals.put(ja, e.key_ptr.*, c),
                else => {},
            }
        }
    }
    try globals.put(ja, "thinking_mode", .{ .string = "chat" });
    s.specials = .{ .object = globals };
    if (try env.system()) |v| s.system = try ja.dupe(u8, v);
    const vocab_n = s.tok.id_to_token.tokens.items.len;
    const model_config = readJsonValue(ja, io, dir, "config.json");
    const generation = readJsonValue(ja, io, dir, "generation_config.json");
    const bound = try tokenizer.eos.vocabulary(model_config, vocab_n);
    var eos: std.ArrayList(u32) = .empty;
    try eos.appendSlice(ja, try tokenizer.eos.resolve(ja, model_config, generation, bound));
    s.im_end = s.tok.specialTokenId("<|im_end|>") orelse return error.NoImEnd;
    try tokenizer.eos.appendId(ja, &eos, s.im_end, bound);
    s.eos = eos.items;

    const pool = M.objc.Pool.push();
    defer pool.pop();
    s.device = try M.Device.init();
    errdefer s.device.deinit();
    s.queue = try s.device.queue();
    errdefer s.queue.deinit();
    s.commands = M.CommandSession.init(a, s.queue);
    errdefer s.commands.deinit() catch {};
    s.b = .{ .device = s.device, .queue = s.queue, .commands = &s.commands };
    var p: F.Problem = .{};
    const budget = roomOn(s.device);
    s.e = E.open(a, io, dir, &s.b, .{ .capacity = context, .window = 16, .streams = 1, .budget = budget }, &p, Loader{}) catch |err| {
        if (p.name().len > 0) std.log.err("qwen4 open refused {s}", .{p.name()});
        return err;
    };
    errdefer s.e.close() catch {};
    s.slot = try s.e.lease();
    stats.load_seconds = now() - t0;
    return s;
}

fn clearConversation(s: *Session) void {
    for (s.history.items) |m| s.a.free(m.content);
    s.history.clearRetainingCapacity();
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    s.open = null;
}

fn resetStream(s: *Session) !void {
    try s.e.release(s.slot);
    s.slot = try s.e.lease();
}

/// The conversation as the chat template renders it, with a generation prompt; the caller owns both slices.
pub fn render(s: *Session, a: std.mem.Allocator) !template.Str {
    return renderStarts(s, a, null);
}

/// `render`, and with `starts` the byte where each message's own output starts (sorted, on `a`).
fn renderStarts(s: *Session, a: std.mem.Allocator, starts: ?*[]usize) !template.Str {
    var list: std.json.Array = .init(a);
    if (s.system.len > 0) {
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "role", .{ .string = "system" });
        try o.put(a, "content", .{ .string = s.system });
        try list.append(.{ .object = o });
    }
    for (s.history.items) |m| {
        var o: std.json.ObjectMap = .empty;
        try o.put(a, "role", .{ .string = m.role });
        try o.put(a, "content", .{ .string = m.content });
        try list.append(.{ .object = o });
    }
    var context: std.json.ObjectMap = .empty;
    try context.put(a, "enable_thinking", .{ .bool = false });
    var diag: template.Diag = .{};
    return template.renderMarked(a, &s.compiled, .{ .array = list }, .null, .{ .object = context }, s.specials, true, &diag, starts) catch |err| {
        if (diag.msg.len > 0) std.log.err("qwen4 chat template: {s}", .{diag.msg});
        return err;
    };
}

pub fn encodeFrom(s: *Session, a: std.mem.Allocator, r: template.Str, start: usize) ![]u32 {
    const text = r.s[start..];
    var spans: std.ArrayList(template.Span) = .empty;
    for (r.spans) |sp| if (sp[1] > start) try spans.append(a, .{ @max(start, sp[0]) - start, sp[1] - start });
    if (spans.items.len == 0) return s.tok.encode(a, text);
    return s.tok.encodeMasked(a, text, spans.items);
}

/// The ids of `r.s[start..end]` on its own, request spans clipped to it.
fn encodeRange(s: *Session, a: std.mem.Allocator, r: template.Str, start: usize, end: usize) ![]u32 {
    var spans: std.ArrayList(template.Span) = .empty;
    for (r.spans) |sp| if (sp[1] > start and sp[0] < end) try spans.append(a, .{ @max(start, sp[0]) - start, @min(end, sp[1]) - start });
    if (spans.items.len == 0) return s.tok.encode(a, r.s[start..end]);
    return s.tok.encodeMasked(a, r.s[start..end], spans.items);
}

fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Temperature, top-k 20 and top-p 0.95 (generation_config.json's), or argmax when `temperature` <= 0.
fn sample(s: *Session, logits: []const u16, temperature: f32) u32 {
    if (!(temperature > 0)) return argmax(logits);
    const k = 20;
    var ids: [k]u32 = undefined;
    var vals: [k]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |h, i| {
        const v = bf16(h);
        if (!(v > vals[k - 1])) continue;
        var j: usize = k - 1;
        while (j > 0 and vals[j - 1] < v) : (j -= 1) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
        }
        vals[j] = v;
        ids[j] = @intCast(i);
    }
    var probs: [k]f32 = undefined;
    var total: f32 = 0;
    for (&probs, vals) |*pr, v| {
        pr.* = @exp((v - vals[0]) / temperature);
        total += pr.*;
    }
    var keep: usize = 0;
    var mass: f32 = 0;
    while (keep < k) {
        mass += probs[keep] / total;
        keep += 1;
        if (mass >= 0.95) break;
    }
    s.rng ^= s.rng << 13;
    s.rng ^= s.rng >> 7;
    s.rng ^= s.rng << 17;
    const u = @as(f32, @floatFromInt(s.rng >> 40)) / @as(f32, 1 << 24);
    var acc: f32 = 0;
    var kept_total: f32 = 0;
    for (probs[0..keep]) |pr| kept_total += pr;
    for (probs[0..keep], 0..) |pr, i| {
        acc += pr / kept_total;
        if (u < acc) return ids[i];
    }
    return ids[keep - 1];
}

/// The longest prefix of `bytes` that ends on a UTF-8 character boundary.
fn completeUtf8(bytes: []const u8) usize {
    var end = bytes.len;
    var back: usize = 0;
    while (end > 0 and back < 4) : (back += 1) {
        const c = bytes[end - 1];
        if (c & 0xC0 != 0x80) {
            const need: usize = if (c < 0x80) 1 else if (c >> 5 == 0b110) 2 else if (c >> 4 == 0b1110) 3 else if (c >> 3 == 0b11110) 4 else 1;
            return if (need <= back + 1) bytes.len else end - 1;
        }
        end -= 1;
    }
    return bytes.len;
}

/// The prompt in 16-token windows, as the server's prompt pass cuts it.
fn prefill(s: *Session, ids: []const u32) !void {
    var p: F.Problem = .{};
    var at: usize = 0;
    while (at < ids.len) {
        const end = @min(ids.len, at + 16);
        try s.e.forward(&.{.{ .state = &s.slot.state, .tokens = ids[at..end] }}, E.NoDraw{}, &p);
        try s.e.keep(s.slot, end - at);
        try s.b.drain();
        at = end;
    }
}

/// One turn on a message of `role` ("user", or "tool" for the result of the call the last reply asked for).
fn chatTurn(s: *Session, role: []const u8, text: []const u8, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) !void {
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    if (!s.e.healthy()) return error.Qwen4EngineFailed;
    try s.history.append(a, .{ .role = role, .content = try a.dupe(u8, text) });
    var committed = false;
    defer if (!committed) {
        const m = s.history.pop().?;
        a.free(m.content);
    };
    const rendered = try render(s, ta);
    // Only the new part when the kept conversation is an exact prefix ending on <|im_end|>; else start over.
    var ids: std.ArrayList(u32) = .empty;
    var incremental = s.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, s.said.items) and (s.open != null or std.mem.endsWith(u8, s.said.items, "<|im_end|>"));
    // A primed stream stops inside the user message, where no special token separates what was fed from the rest.
    if (incremental) if (s.open) |from| {
        const whole = try encodeFrom(s, ta, rendered, from);
        const fed = try encodeRange(s, ta, rendered, from, s.said.items.len);
        const rest = try encodeFrom(s, ta, rendered, s.said.items.len);
        incremental = whole.len == fed.len + rest.len and std.mem.eql(u32, whole[0..fed.len], fed) and std.mem.eql(u32, whole[fed.len..], rest);
    };
    s.open = null;
    if (incremental) {
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, s.said.items.len));
    } else {
        try resetStream(s);
        try ids.appendSlice(ta, try encodeFrom(s, ta, rendered, 0));
    }
    if (s.slot.state.pos + ids.items.len + max_new + 1 > s.context) return error.ContextFull;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.last_ids.clearRetainingCapacity();
    // From here the stream changes: a failure leaves it unusable, so the conversation starts over next turn.
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    stats.prompt_tokens = @intCast(ids.items.len);
    const t1 = now();
    prefill(s, ids.items) catch |err| {
        resetStream(s) catch {};
        return err;
    };
    const vocab = s.e.c.vocab;
    const logits: [*]const u16 = @ptrCast(@alignCast(s.slot.last.contents()));
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.items.len)) / stats.prefill_seconds;
    const t2 = now();
    var bytes: std.ArrayList(u8) = .empty; // the reply's bytes, of which `sent` went out
    var sent: usize = 0;
    var stopped_by_eos = false;
    var p: F.Problem = .{};
    var fed_decode: usize = 0;
    while (true) {
        const token = sample(s, logits[0..vocab], temperature);
        try s.last_ids.append(a, token);
        if (std.mem.indexOfScalar(u32, s.eos, token) != null) {
            stopped_by_eos = true;
            break;
        }
        const raw = s.tok.tokenBytes(ta, token) catch null;
        if (raw) |r| try bytes.appendSlice(ta, r) else {
            const all = try s.tok.decode(ta, s.last_ids.items, false);
            bytes.clearRetainingCapacity();
            try bytes.appendSlice(ta, all);
        }
        stats.generated = @intCast(s.last_ids.items.len);
        const ready = completeUtf8(bytes.items);
        var stop = false;
        if (ready > sent) {
            if (piece) |f| stop = f(user, bytes.items[sent..ready].ptr, ready - sent) != 0;
            sent = ready;
        }
        if (stop or s.last_ids.items.len >= max_new) break;
        s.e.forward(&.{.{ .state = &s.slot.state, .tokens = &.{token} }}, E.NoDraw{}, &p) catch |err| {
            resetStream(s) catch {};
            return err;
        };
        s.e.keep(s.slot, 1) catch |err| {
            resetStream(s) catch {};
            return err;
        };
        try s.b.drain();
        fed_decode += 1;
    }
    stats.decode_seconds = now() - t2;
    if (fed_decode > 0 and stats.decode_seconds > 0) stats.decode_tokens_per_second = @as(f64, @floatFromInt(fed_decode)) / stats.decode_seconds;
    if (sent < bytes.items.len) if (piece) |f| {
        _ = f(user, bytes.items[sent..].ptr, bytes.items.len - sent);
    };
    // The reply as the next render will show it: its decoded text, closed by <|im_end|>.
    const reply_ids = if (stopped_by_eos) s.last_ids.items[0 .. s.last_ids.items.len - 1] else s.last_ids.items;
    const content = try s.tok.decode(a, reply_ids, false);
    errdefer a.free(content);
    try s.history.append(a, .{ .role = "assistant", .content = content });
    committed = true;
    if (!stopped_by_eos and reply_ids.len > 0) try s.pending.append(a, reply_ids[reply_ids.len - 1]);
    try s.pending.append(a, s.im_end);
    try s.said.appendSlice(a, rendered.s);
    try s.said.appendSlice(a, content);
    try s.said.appendSlice(a, "<|im_end|>");
    stats.context_tokens = @intCast(s.slot.state.pos + s.pending.items.len);
}

/// Prefills what is known of the conversation before the next user message is.
fn primeStream(s: *Session, stats: *Stats) !void {
    if (s.open != null) return;
    const a = s.a;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ta = arena.allocator();
    const pool = M.objc.Pool.push();
    defer pool.pop();
    if (!s.e.healthy()) return error.Qwen4EngineFailed;
    const fresh = s.said.items.len == 0;
    if (fresh and s.history.items.len > 0) return;
    const stand_in = "x";
    try s.history.append(a, .{ .role = "user", .content = try a.dupe(u8, stand_in) });
    defer {
        const m = s.history.pop().?;
        a.free(m.content);
    }
    var starts: []usize = &.{};
    const rendered = try renderStarts(s, ta, &starts);
    if (starts.len == 0 or rendered.spans.len == 0) return;
    // The stand-in is the last request text in the render; the user message opens at the last special token before it.
    const content = rendered.spans[rendered.spans.len - 1];
    const begin = starts[starts.len - 1];
    if (content[0] < begin or !std.mem.eql(u8, rendered.s[content[0]..content[1]], stand_in)) return;
    const end = content[0];
    const mark = "<|im_start|>";
    const from = std.mem.lastIndexOf(u8, rendered.s[0..end], mark) orelse return;
    if (from < begin) return;
    var ids: std.ArrayList(u32) = .empty;
    if (fresh) {
        try ids.appendSlice(ta, try encodeRange(s, ta, rendered, 0, end));
    } else {
        if (!std.mem.startsWith(u8, rendered.s, s.said.items) or !std.mem.endsWith(u8, s.said.items, "<|im_end|>") or s.said.items.len > from) return;
        try ids.appendSlice(ta, s.pending.items);
        try ids.appendSlice(ta, try encodeRange(s, ta, rendered, s.said.items.len, end));
    }
    if (ids.items.len == 0) return;
    if (fresh) try resetStream(s);
    if (s.slot.state.pos + ids.items.len + 2 > s.context) return;
    s.last_prompt.clearRetainingCapacity();
    try s.last_prompt.appendSlice(a, ids.items);
    s.said.clearRetainingCapacity();
    s.pending.clearRetainingCapacity();
    stats.prompt_tokens = @intCast(ids.items.len);
    const t1 = now();
    prefill(s, ids.items) catch |err| {
        resetStream(s) catch {};
        return err;
    };
    stats.prefill_seconds = now() - t1;
    if (stats.prefill_seconds > 0) stats.prefill_tokens_per_second = @as(f64, @floatFromInt(ids.items.len)) / stats.prefill_seconds;
    try s.said.appendSlice(a, rendered.s[0..end]);
    s.open = from;
    stats.context_tokens = @intCast(s.slot.state.pos);
}

/// Optional, after tf_qwen4_open, tf_qwen4_reset or a turn.
pub export fn tf_qwen4_prime(s: *Session, stats: *Stats) c_int {
    stats.* = .{};
    primeStream(s, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// Loads the model once (the caller sets TF_QWEN4_* first); null on failure with `stats.error_name` set.
pub export fn tf_qwen4_open(dir: [*:0]const u8, context: usize, stats: *Stats) ?*Session {
    stats.* = .{};
    return openSession(std.mem.span(dir), context, stats) catch |err| {
        setError(stats, err);
        return null;
    };
}

/// One chat turn: `text` is the user's UTF-8 message.
pub export fn tf_qwen4_chat(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    chatTurn(s, "user", text[0..text_len], @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}
/// The turn after a reply that held a <tool_call>.
pub export fn tf_qwen4_tool_result(s: *Session, text: [*]const u8, text_len: usize, max_new: usize, temperature: f32, piece: ?Piece, user: ?*anyopaque, stats: *Stats) c_int {
    stats.* = .{};
    if (s.history.items.len == 0 or !std.mem.eql(u8, s.history.items[s.history.items.len - 1].role, "assistant")) {
        setError(stats, error.Qwen4NoToolCall);
        return 1;
    }
    chatTurn(s, "tool", text[0..text_len], @max(max_new, 1), temperature, piece, user, stats) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// Forgets the conversation; the model stays loaded.
pub export fn tf_qwen4_reset(s: *Session) c_int {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    clearConversation(s);
    resetStream(s) catch return 1;
    return 0;
}

pub export fn tf_qwen4_close(s: *Session) void {
    const pool = M.objc.Pool.push();
    defer pool.pop();
    clearConversation(s);
    s.history.deinit(s.a);
    s.said.deinit(s.a);
    s.pending.deinit(s.a);
    s.last_prompt.deinit(s.a);
    s.last_ids.deinit(s.a);
    s.e.release(s.slot) catch {};
    s.e.close() catch {};
    s.commands.deinit() catch {};
    s.queue.deinit();
    s.device.deinit();
    s.compiled.deinit();
    s.tok.deinit();
    s.arena.deinit();
    s.a.destroy(s);
}

/// The flash read speed the expert cache sees, with no GPU work and no model load (expert_flash_bench.zig).
pub export fn tf_qwen4_flash_bench(dir: [*:0]const u8, stats: *Stats) c_int {
    stats.* = .{};
    var threaded: std.Io.Threaded = .init_single_threaded;
    F.expert_flash_bench.run(split.allocator, threaded.io(), std.mem.span(dir)) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}

/// The 4-bit decode GEMV on this GPU, with no model load (gemv4_bench.zig).
pub export fn tf_qwen4_gemv_bench(stats: *Stats) c_int {
    stats.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = M.Device.init() catch |err| {
        setError(stats, err);
        return 1;
    };
    defer device.deinit();
    F.gemv4_bench.all(M, split.allocator, device, true) catch |err| {
        setError(stats, err);
        return 1;
    };
    return 0;
}