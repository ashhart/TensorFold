//! One admitted reply: token ownership, streaming, completion and native-family parsing.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const chat = @import("chat.zig");
const reply_text = @import("reply_text.zig");
const recipient_reply = @import("recipient_reply.zig");
const tool_stream = @import("tool_stream.zig");
const tool_parse = @import("tool_parse.zig");
const tool_lfm2 = @import("tool_lfm2.zig");
const tool_mistral = @import("tool_mistral.zig");
const tool_ernie = @import("tool_ernie.zig");
const log = @import("log.zig");
const cached_tokens = @import("cached_tokens.zig");
const clock = @import("clock.zig");
const Server = @import("server.zig").Server;
const Mailbox = @import("mailbox.zig").Mailbox;
const Cx = @import("errors.zig").Cx;
const Allocator = std.mem.Allocator;
const Value = json.Value;
const Failure = chat.Failure;
const Reply = chat.Reply;
const Sink = chat.Sink;
const nowNs = clock.nowNs;
const seconds = clock.seconds;
const deltaOf = reply_text.deltaOf;

const putRows = @import("chat_logprob_rows.zig").putRows;

pub const Generation = struct {
    srv: *Server,
    a: Allocator,
    box: *Mailbox,
    id: api.Id,
    reply_id: []const u8, // the id the client gets, which the done line prints
    asked: ?*const std.atomic.Value(bool) = null, // POST /v1/requests/{id}/cancel's ask (cancel_ids.zig)
    cancel_sent: bool = false, // the ask went to the engine once; the loop then reads until the engine finishes
    seed: ?u64 = null,
    report_seed: bool = false, // one of n > 1 choices: the tensorfold block names its seed
    sink: ?Sink,
    thinking: bool,
    chat: bool = true,
    stops: reply_text.Stops,
    ignore_eos: bool,
    grammar: @import("eos_phase.zig").Phase = .none, // the request's grammar at the next token to commit
    ends: []const u32, // the request's end tokens: the model's, and a FIM reply's FIM end tokens (completion_fim.zig)
    max_tokens: u32,
    single: bool, // parallel_tool_calls: false: a cut call is no call, so its prose ends as the whole reply's does
    loop_guard: bool = false,
    required: bool = false, // tool_choice "required" or a named function: the reply must call a tool
    call_end: bool = false, // Inkling 2's required call grammar: its end of message after a complete call ends the turn
    token_ids: bool, // "return_token_ids": the response's tensorfold block carries the reply's token ids
    keep_s: u32 = 0, // the request's keep_seconds under --confidential-keep-seconds (0: none asked)
    return_progress: bool = false, // the engine sends prompt progress and the sink shows it
    progress_done: u32 = 0, // the rows of the last progress shown
    tools: []const Value,
    calls: ?tool_stream.Streamer = null,
    incremental: ?@import("stream_tool_bridge.zig").Stream = null,
    recipient: ?recipient_reply.Reading = null, // a chat whose reply is messages to recipients (Muse Spark's)
    collected: std.ArrayList(u32) = .empty,
    visible: reply_text.Incremental = .{},
    stop_scan: reply_text.Stops.Scan = .{},
    split_scan: reply_text.SplitScan = .{}, // the markers' offsets in the reply's decode buffer while it is untouched
    rewrite_close: ?reply_text.Close = null, // the found close token's rewritten offset: the text before it is final
    mini_open: ?usize = null, // where a MiniMax call block first opened in the visible text, if one did
    mini_scanned: usize = 0, // the visible text searched for one, to here
    kimi: ?@import("kimi_reply.zig").Stream = null,
    inkling2: ?@import("inkling2_reply.zig").Stream = null,
    hidden: std.ArrayList(u8) = .empty, // reused for the answer without its call blocks
    streamed: reply_text.Shown = .{}, // what content streamed, kept apart from the decode buffer that grows under slices
    streamed_reasoning: reply_text.Shown = .{},
    streaming_done: bool = false,
    wrote_ns: ?i96 = null,
    first_ns: ?i96 = null,
    last_ns: ?i96 = null,
    reason: ?[]const u8 = null, // the server ended the reply (a stop string, the length) before the engine said so
    engine_done: bool = false,
    consumed: usize = 0,
    chunk_index: usize = 0,
    lp: ?@import("logprob_parts.zig").Live = null, // the request asked for logprobs: its rows, copied with each round
    loop_stop: bool = false, // --loop-guard-stop: the engine ends the reply where the loop guard fires
    recover: bool = false, // a chat request with no forced tool or structure: an unclosed think block may be the answer
    deadline_ns: ?i96 = null, // "deadline_s": when the server ends the reply itself
    deadline_hit: bool = false, // it did: the engine was cancelled there; what it gave before its end still lands
    message_starts: []const u32 = &.{}, // exact rendered offsets, independent of stepped prefill
    /// Adaptive SSE pacer state (TF_SSE_PACE=1; 0078): smooths bursty DFlash-2 multi-token delivery.
    pace_ema_ms: f64 = 16.0,
    pace_last_ns: ?i96 = null,
    pace_started: bool = false,

    const PaceCfg = struct {
        enabled: bool,
        min_ms: f64,
        max_ms: f64,
        hold_ms: f64,
    };

    fn envFlag(name: [*:0]const u8, default: bool) bool {
        const raw = std.c.getenv(name) orelse return default;
        const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (v.len == 0) return default;
        if (std.mem.eql(u8, v, "0") or std.ascii.eqlIgnoreCase(v, "false") or std.ascii.eqlIgnoreCase(v, "off")) return false;
        if (std.mem.eql(u8, v, "1") or std.ascii.eqlIgnoreCase(v, "true") or std.ascii.eqlIgnoreCase(v, "on")) return true;
        return default;
    }

    fn envFloat(name: [*:0]const u8, default: f64) f64 {
        const raw = std.c.getenv(name) orelse return default;
        const v = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
        if (v.len == 0) return default;
        return std.fmt.parseFloat(f64, v) catch default;
    }

    fn paceCfg() PaceCfg {
        const on = envFlag("TF_SSE_PACE", true);
        const min_ms = @max(1.0, envFloat("TF_SSE_PACE_MIN_MS", 6.0));
        const max_ms = @max(min_ms, envFloat("TF_SSE_PACE_MAX_MS", 24.0));
        const hold_ms = @max(0.0, envFloat("TF_SSE_PACE_HOLD_MS", 35.0));
        return .{ .enabled = on, .min_ms = min_ms, .max_ms = max_ms, .hold_ms = hold_ms };
    }

    fn eos(g: *const Generation, t: u32) bool {
        return g.grammar.ends(g.ignore_eos, g.ends, t);
    }

    /// Whether the route's parser finds a call or refused envelope in `text` taken as the answer.
    fn callIn(g: *const Generation, text: []const u8) Allocator.Error!bool {
        if (g.tools.len == 0) return false;
        const parsed = try tool_parse.parse(g.a, try tool_mistral.rewrite(g.a, try tool_lfm2.dsml(g.a, try tool_ernie.dsmlFor(g.srv, g.a, text, g.tools, true), g.tools, true), g.tools, true), g.tools, null);
        return parsed.calls != null or parsed.rejected_envelopes > 0;
    }

    /// The model ended the reply itself, on its end token: not a stop string, the length or the loop guard.
    fn endedOnEos(g: *const Generation, reason: []const u8, raw: []const u8, stopped: ?u32) bool {
        const ids = g.collected.items;
        return std.mem.eql(u8, reason, "stop") and stopped == null and g.stops.matched(raw) == null and ids.len > 0 and g.eos(ids[ids.len - 1]);
    }

    /// Close a tool call left open at the model end token, except when another stop condition ended the reply.
    fn closeCall(g: *const Generation, text: []const u8) Allocator.Error![]const u8 {
        const t = g.collected.items;
        if (g.tools.len == 0 or t.len == 0 or !g.eos(t[t.len - 1])) return "";
        return tool_parse.closeCall(g.a, text, g.tools);
    }

    /// The engine's stop check, here: the newest tokens' text holds a stop string.
    fn stopHit(g: *Generation) Allocator.Error!bool {
        if (g.stops.strings.len == 0) return false;
        const t = g.collected.items;
        // Inkling 2's byte tokens can spell one character in several: its window counts the stop's bytes
        const inkling = @import("chat_inkling2.zig");
        const window = if (inkling.enabled(g.srv)) inkling.stopWindow(g.stops.strings) else g.stops.tail();
        const tail = t[t.len -| window..];
        if (inkling.enabled(g.srv)) return inkling.stopIn(g.a, g.srv.text, t, window, g.stops.strings);
        const text = try g.srv.text.decode(g.a, tail);
        for (g.stops.strings) |s| if (std.mem.indexOf(u8, text, s) != null) return true;
        return false;
    }

    /// Commits a round's tokens as ``LaneStream.commit`` would, then streams what they add.
    fn commit(g: *Generation, chunk: []const u32) Failure!void {
        const before = g.grammar; // the stream below judges each token's end at its own phase, as this loop does
        if (g.max_tokens == 0) g.reason = "length"; // a prompt-only reply keeps none of the engine's tokens
        var landed: usize = 0;
        for (chunk) |t| {
            if (g.reason != null) break;
            try g.collected.append(g.a, t);
            landed += 1;
            if (g.eos(t)) {
                g.reason = "stop";
            } else if (try @import("chat_inkling2.zig").endsBare(g, t)) {
                g.reason = "stop";
                g.srv.engine.cancel(g.id); // an Inkling 2 grammar's call or text message ended: the turn ends there
            } else if (if (g.incremental) |*s| try s.token(g, t) else try g.stopHit()) {
                g.reason = "stop";
                g.srv.engine.cancel(g.id); // the engine ends EOS and length itself; a stop string is the server's
            } else if (g.collected.items.len >= g.max_tokens) g.reason = "length";
            g.grammar = g.grammar.next(t); // thinking on: the grammar takes the reply from the token after `</think>`
        }
        if (landed == 0) return;
        const arrived = nowNs(g.srv.io);
        if (g.first_ns == null) g.first_ns = arrived;
        g.last_ns = arrived;
        const sink = g.sink orelse return;
        if (sink.tokens) |tokens| {
            tokens(sink.ctx, g.collected.items.len - landed, chunk[0..landed]) catch {
                g.cancel();
                return error.Cancelled;
            };
            g.wrote_ns = nowNs(g.srv.io);
        }
        if (g.incremental) |*s| {
            if (try s.flush(g)) g.wrote_ns = nowNs(g.srv.io);
            return;
        }
        if (g.streaming_done) return;
        const fresh = @import("eos_phase.zig").streamed(before, g.ignore_eos, g.ends, chunk[0..landed]);
        if (fresh.ended) g.streaming_done = true;
        const live = g.liveRows();
        if (live) |l| try l.add(g.srv, g.a, fresh.tokens);
        const all = try g.visible.extend(g.a, g.srv.text, reply_text.decodeText, fresh.tokens);
        if (g.visible.pending()) return; // a character still split across tokens
        if (g.srv.text.vtable.format == .kimi) return @import("chat_kimi.zig").stream(g, sink);
        if (@import("chat_inkling2.zig").enabled(g.srv)) return @import("chat_inkling2.zig").stream(g, sink);
        const raw_visible = g.stops.visibleScan(all, true, &g.stop_scan);
        const text = if (g.tools.len == 0) raw_visible else text: {
            if (g.mini_open == null) {
                const open = @import("tool_minimax.zig").open;
                g.mini_open = std.mem.indexOfPos(u8, raw_visible, @min(g.mini_scanned -| (open.len - 1), raw_visible.len), open);
                if (g.mini_open == null) g.mini_scanned = raw_visible.len;
            }
            // a reply holding no MiniMax block gets its decode buffer back untouched
            break :text if (g.mini_open == null) raw_visible else try @import("tool_minimax.zig").dsml(g.a, raw_visible, g.tools);
        };
        var answer = text;
        var thought: []const u8 = "";
        if (g.thinking or g.recipient != null) {
            const split = if (g.recipient) |*r| try r.split(g.a, text, .streaming) else blk: {
                const original_close = try g.visible.closeOf(g.a, reply_text.decodeText, g.srv.text, g.srv.close_id);
                const close = g.rewrite_close orelse found: {
                    const c = try @import("tool_minimax.zig").closeAfterRewrite(g.a, raw_visible, g.tools, original_close);
                    if (original_close == .token) g.rewrite_close = c; // the token's byte offset cannot move now
                    break :found c;
                };
                const scan: ?*reply_text.SplitScan = if (text.ptr == raw_visible.ptr) &g.split_scan else null;
                break :blk try reply_text.splitThinkingAt(g.a, text, false, g.srv.markers, close, scan);
            };
            thought = g.streamed_reasoning.after(reply_text.pyStrip(split.reasoning), true); // the whole reply strips it
            if (thought.len > 0) try g.streamed_reasoning.set(g.a, reply_text.pyStrip(split.reasoning), thought);
            answer = split.answer;
        }
        // the answer only, so a call the reasoning mentions is not made
        answer = try tool_mistral.rewrite(g.a, try tool_lfm2.dsml(g.a, try tool_ernie.dsmlFor(g.srv, g.a, answer, g.tools, false), g.tools, false), g.tools, false);
        const shown = if (g.calls != null) try reply_text.hideInto(g.a, &g.hidden, answer, false, true, reply_text.openersOf(g.srv.markers)) else answer;
        const vis = reply_text.heldBack(if (g.srv.info.capability(.reasoning)) reply_text.streamingVisible(shown) else shown, g.calls != null);
        const copied = @intFromPtr(vis.ptr) >= @intFromPtr(g.hidden.items.ptr) and @intFromPtr(vis.ptr) <= @intFromPtr(g.hidden.items.ptr) + g.hidden.items.len;
        const delta = g.streamed.after(vis, !copied);
        if (delta.len > 0) try g.streamed.set(g.a, vis, delta);
        // each chunk carries the entries its text settles: reasoning ones before the answer's first text
        const rows = if (live) |l| try l.settle(g.srv, g.a, g.collected.items[0..l.spelled.ends.items.len], g.thinking, g.stops, g.streamed.text.items, g.streamed_reasoning.text.items) else null;
        const thought_rows = if (rows) |r| r.get("reasoning_content") else null;
        if (thought.len > 0 or thought_rows != null) {
            const d: Value = if (thought.len > 0) try deltaOf(g.a, "reasoning_content", thought) else .{ .object = try json.newObject(g.a) };
            if (thought_rows != null) try putRows(g.a, d, rows.?, "reasoning_content");
            try g.emit(sink, d);
        }
        const prose_rows: []Value = if (rows) |r| r.get("content").?.array else &.{};
        if (delta.len > 0 or prose_rows.len > 0) {
            const d: Value = if (prose_rows.len > 0) try deltaOf(g.a, "content", delta) else .{ .string = delta };
            if (prose_rows.len > 0) try putRows(g.a, d, rows.?, "content");
            try g.emit(sink, d);
        }
        if (g.calls) |*c| {
            var out: std.ArrayList(Value) = .empty;
            try c.feed(answer, &out); // never the reasoning: a call it mentions is not made
            for (out.items) |d| try g.emit(sink, d);
        }
    }

    /// Logprob state when chunks carry their own entries: without tools, no call can claim streamed text.
    fn liveRows(g: *Generation) ?*@import("logprob_parts.zig").Live {
        if (g.tools.len > 0) return null;
        return if (g.lp) |*l| l else null;
    }

    pub fn emit(g: *Generation, sink: Sink, delta: Value) Failure!void {
        sink.call(sink.ctx, delta) catch {
            g.cancel();
            return error.Cancelled;
        };
        g.wrote_ns = nowNs(g.srv.io);
    }

    /// A new prompt progress count to the sink; a client that leaves cancels the reply.
    fn showProgress(g: *Generation, p: api.Progress) Failure!void {
        g.progress_done = p.done;
        const sink = g.sink orelse return;
        const write = sink.progress orelse return;
        write(sink.ctx, p) catch {
            g.cancel();
            return error.Cancelled;
        };
        g.wrote_ns = nowNs(g.srv.io);
    }

    /// End the request and wait for the engine; unfinished requests count as disconnects.
    pub fn cancel(g: *Generation) void {
        if (!g.engine_done) g.srv.engine.cancel(g.id);
        g.drain();
        if (g.box.reason == .cancelled and g.reason == null) g.srv.metrics.disconnected(g.srv.io);
    }

    /// Waits for the engine's own end, so the request it holds may be freed.
    fn drain(g: *Generation) void {
        const m = g.box;
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        while (!m.finished) m.cond.waitUncancelable(m.io, &m.mutex);
        g.engine_done = true;
    }

    /// Takes rounds until the reply ends; a client that leaves cancels it.
    pub fn loop(g: *Generation, gone: anytype) Failure!void {
        const Gone = switch (@typeInfo(@TypeOf(gone))) {
            .pointer => |p| p.child,
            else => @TypeOf(gone),
        };
        const m = g.box;
        while (true) {
            m.mutex.lockUncancelable(m.io);
            var chunk: ?[]u32 = null;
            var ended = false;
            if (g.chunk_index < m.chunks.items.len) {
                const end = m.chunks.items[g.chunk_index];
                chunk = g.a.dupe(u32, m.tokens.items[g.consumed..end]) catch |e| {
                    m.mutex.unlock(m.io);
                    return e;
                };
                if (g.lp) |*l| l.rows.appendSlice(g.a, m.rows.items[g.consumed..end]) catch |e| {
                    g.a.free(chunk.?);
                    m.mutex.unlock(m.io);
                    return e;
                };
                g.chunk_index += 1;
                g.consumed = end;
            } else if (m.finished) {
                ended = true;
            } else {
                m.cond.waitTimeout(m.io, &m.mutex, .{ .duration = .{ .raw = .fromMilliseconds(50), .clock = .awake } }) catch {};
            }
            const progress = if (g.return_progress) m.progress else null; // read with the chunk: it precedes its tokens
            m.mutex.unlock(m.io);
            if (progress) |p| if (p.done > g.progress_done) try g.showProgress(p);
            if (ended) {
                g.engine_done = true;
                return;
            }
            if (gone.check()) {
                g.cancel();
                return error.Cancelled;
            }
            // the cancel route: the engine's cancel, as a disconnect sends it; the reply then ends "cancelled"
            if (g.asked) |x| if (!g.cancel_sent and g.reason == null and x.load(.acquire)) {
                g.srv.engine.cancel(g.id);
                g.cancel_sent = true;
            };
            // a client's cancel came first: the reply ends "cancelled", not at a deadline that passes afterwards
            if (g.deadline_ns) |d| if (!g.deadline_hit and !g.cancel_sent and g.reason == null and nowNs(g.srv.io) >= d) {
                m.mutex.lockUncancelable(m.io);
                const ended_first = m.finished; // still draining a reply the engine already ended: it keeps that end
                m.mutex.unlock(m.io);
                if (ended_first) g.deadline_ns = null else {
                    g.deadline_hit = true;
                    g.srv.engine.cancel(g.id); // the engine ends the stream: its tokens and usage stay whole
                }
            };
            if (@hasDecl(Gone, "beat")) {
                // queueing, a long prefill and a hidden think write nothing, chunks or not: the client would leave
                const now = nowNs(g.srv.io);
                const since = g.wrote_ns orelse now;
                if (g.wrote_ns == null) g.wrote_ns = now;
                if (gone.beat(now - since) catch {
                    g.cancel();
                    return error.Cancelled;
                }) g.wrote_ns = now;
            }
            const tokens = chunk orelse continue;
            if (g.reason == null) {
                const now_p = nowNs(g.srv.io);
                const pcfg = paceCfg();
                const can_pace = pcfg.enabled and tokens.len > 1 and g.sink != null and g.sink.?.tokens == null and
                    g.liveRows() == null and g.srv.text.vtable.format != .kimi and !@import("chat_inkling2.zig").enabled(g.srv);
                if (g.pace_last_ns) |prev| {
                    const step_ms = std.math.clamp(@as(f64, @floatFromInt(@max(0, now_p - prev))) / 1e6, 5.0, 200.0);
                    const per_tok = step_ms / @as(f64, @floatFromInt(tokens.len));
                    g.pace_ema_ms = std.math.clamp(0.75 * g.pace_ema_ms + 0.25 * per_tok, pcfg.min_ms, pcfg.max_ms);
                }
                g.pace_last_ns = now_p;
                if (can_pace) {
                    var delay_ms = std.math.clamp(g.pace_ema_ms, pcfg.min_ms, pcfg.max_ms);
                    if (tokens.len >= 6) delay_ms *= 0.5;
                    delay_ms = @min(delay_ms, pcfg.hold_ms / @as(f64, @floatFromInt(tokens.len - 1)));
                    const delay_ns: i64 = @intFromFloat(delay_ms * 1e6);
                    for (tokens, 0..) |tok, ti| {
                        if (g.reason != null) break;
                        const prev_c = g.streamed.text.items.len;
                        const prev_r = g.streamed_reasoning.text.items.len;
                        const prev_tool = if (g.calls) |cc| cc.streamed else false;
                        const was_started = g.pace_started;
                        try g.commit(&.{tok});
                        const now_tool = if (g.calls) |cc| cc.streamed else false;
                        const emitted = g.streamed.text.items.len > prev_c or g.streamed_reasoning.text.items.len > prev_r or (now_tool and !prev_tool);
                        if (emitted) g.pace_started = true;
                        if (ti + 1 >= tokens.len or !emitted or !was_started or (now_tool and !prev_tool) or g.streaming_done or g.reason != null or delay_ns <= 0) continue;
                        m.mutex.lockUncancelable(m.io);
                        const has_more = g.chunk_index < m.chunks.items.len or m.finished;
                        if (!has_more) {
                            m.cond.waitTimeout(m.io, &m.mutex, .{ .duration = .{ .raw = .fromNanoseconds(delay_ns), .clock = .awake } }) catch {};
                        }
                        m.mutex.unlock(m.io);
                        if (gone.check()) {
                            g.cancel();
                            return error.Cancelled;
                        }
                    }
                } else {
                    try g.commit(tokens);
                    if (g.streamed.text.items.len > 0 or g.streamed_reasoning.text.items.len > 0 or (g.calls != null and g.calls.?.streamed)) {
                        g.pace_started = true;
                    }
                }
            }
            _ = m.unread.fetchSub(@intCast(tokens.len), .monotonic); // written out: the lane host may run it again
        }
    }

    pub fn finish(g: *Generation, cx: *Cx, prompt_len: usize, received: i96, thinking: bool, reasons: bool, effort: ?[]const u8, exact: bool, drafts: bool) Failure!Reply {
        const a = g.a;
        const m = g.box;
        if (!g.engine_done) g.drain();
        const natural: []const u8 = g.reason orelse switch (m.reason) {
            .stop => "stop",
            .length => "length",
            .silence => return cx.other("the text engine returned a speech-only finish reason"),
            .cancelled => "cancelled",
            .failed => {
                const said = if (m.message.len > 0) try a.dupe(u8, m.message) else "the reply failed";
                // A known scope whose store was dropped while waiting returns status 409.
                if (m.failure_code == .handover_not_loaded) return cx.handover(409, "handover_not_loaded", said);
                return cx.other(said);
            },
        };
        if (g.incremental) |*s| try s.finish(g);
        // the server ended the reply at its deadline: a late token's EOS, stop string or cap never hides that
        const ended = if (g.deadline_hit) "deadline" else if (g.incremental) |s| s.reason(natural) else natural;
        const stopped: ?u32 = if (g.loop_stop) m.stats.loop_period else null;
        const reason = if (stopped != null) @import("loop_stop.zig").finish_reason else ended;
        const finished_ns = nowNs(g.srv.io);
        const content_tokens = if (g.grammar.keepsTrailing(g.ignore_eos)) g.collected.items else reply_text.stripTrailing(g.collected.items, g.ends);
        const raw = if (g.incremental != null) "" else try g.srv.text.decode(a, content_tokens);
        const inkling = @import("chat_inkling2.zig").enabled(g.srv);
        const native: ?@import("native_reply.zig").Result = if (g.srv.text.vtable.format == .kimi) try @import("chat_kimi.zig").read(g, content_tokens, true) else if (inkling) try @import("chat_inkling2.zig").read(g, content_tokens, true) else null;
        const raw_visible = g.stops.visible(raw, false);
        const visible = if (native) |n| n.content else try @import("tool_minimax.zig").dsml(a, raw_visible, g.tools);
        const close_at: ?reply_text.Close = if (native == null and g.thinking)
            try @import("tool_minimax.zig").closeAfterRewrite(a, raw_visible, g.tools, try reply_text.closeWhere(a, reply_text.decodeText, g.srv.text, content_tokens, g.srv.close_id, 0))
        else
            null;
        const call_tail = answerTail(visible, g.srv.markers, close_at);
        // closed before the think split, so a call ending an unclosed think block is the answer
        const close = if (native != null) "" else try g.closeCall(call_tail);
        const text = if (close.len > 0) try std.mem.concat(a, u8, &.{ visible, close }) else visible;
        var content: []const u8 = text;
        var reasoning: ?[]const u8 = null;
        const read = g.thinking or g.recipient != null; // the reply's split text is its content
        if (native) |n| {
            const r = if (inkling) n.reasoning else reply_text.pyStrip(n.reasoning);
            reasoning = if (r.len > 0) r else null;
        } else if (read) {
            const split = if (g.recipient) |*r| try r.split(a, text, if (std.mem.eql(u8, reason, "length")) .cut else if (g.stops.matched(raw) != null) .stopped else .ended) else try reply_text.splitThinkingAt(a, text, true, g.srv.markers, close_at.?, null);
            const r = reply_text.pyStrip(split.reasoning);
            reasoning = if (r.len > 0) r else null;
            content = split.answer;
        } else if (g.srv.info.capability(.reasoning)) {
            const h = reply_text.parseHarmony(text);
            content = h.content;
            reasoning = h.reasoning;
        }
        if (native == null) content = try tool_mistral.rewrite(a, try tool_lfm2.dsml(a, try tool_ernie.dsmlFor(g.srv, a, content, g.tools, true), g.tools, true), g.tools, true);
        // Recover unclosed-think EOS text as content only with requested reasoning, no tools and no grammar.
        const recovered = g.recover and g.thinking and reasons and reasoning != null and
            reply_text.pyStrip(content).len == 0 and
            g.endedOnEos(reason, raw, stopped) and
            !g.required and m.stats.grammar == null and
            (g.calls == null or !g.calls.?.streamed) and
            (if (native) |n| n.open_think and n.calls == null else neverClosed(text, g.srv.markers, close_at)) and
            !try g.callIn(reasoning.?);
        if (recovered) {
            log.line("warning: a reply ended inside an unclosed think block on its own end-of-sequence, so its text is returned as the answer too", .{});
            content = reasoning.?;
        }
        if (g.sink != null and g.incremental == null) {
            const sink = g.sink.?;
            const thought = g.streamed_reasoning.text.items;
            if (reasoning) |r| if (std.mem.startsWith(u8, r, thought) and r.len > thought.len)
                try g.emit(sink, try deltaOf(a, "reasoning_content", r[thought.len..]));
            const shown = if (g.calls != null) try tool_stream.endProse(a, content, if (read) content else text, g.tools, reason, g.single) else content;
            const sent = g.streamed.text.items;
            const rest = if (std.mem.startsWith(u8, shown, sent) and shown.len > sent.len) shown[sent.len..] else "";
            if (rest.len > 0) try g.emit(sink, .{ .string = rest });
            if (g.calls) |*c| {
                // the streamer reads the closers as markup the model wrote, so the call ends with the same deltas
                var out: std.ArrayList(Value) = .empty;
                const final_text = if (read) content else text;
                if (std.mem.eql(u8, reason, "length")) {
                    try c.finishCut(final_text, &out);
                } else if (close.len > 0 or c.streamed or g.recipient != null) {
                    try c.finish(final_text, &out);
                }
                for (out.items) |d| try g.emit(sink, d);
            }
        }
        const prefilled = m.prefilled_ns;
        const decode_s: f64 = if (prefilled) |p| @max(0, seconds(finished_ns - p)) else 0;
        const decode_tokens = g.collected.items.len -| 1;
        const runtime = try json.newObject(a);
        try runtime.put(a, "enable_thinking", .{ .bool = thinking });
        // the effort the template heard: with thinking off, only one the request named
        try runtime.put(a, "reasoning_effort", if (!thinking) .{ .string = cx.named_effort orelse "none" } else if (effort) |e| .{ .string = e } else .null);
        try runtime.put(a, "engine", .{ .string = g.srv.info.name });
        try runtime.put(a, "tokens_per_second", .{ .float = if (decode_s > 0) @as(f64, @floatFromInt(decode_tokens)) / decode_s else 0 });
        try runtime.put(a, "seconds", .{ .float = @max(0, decode_s) }); // the reply's decode seconds, as tokens_per_second divides them
        try @import("grammar_metrics.zig").put(a, runtime, m.stats.grammar);
        if (m.stats.gpu_seconds) |gpu| try runtime.put(a, "gpu_seconds", .{ .float = gpu }); // timed backends only
        if (m.stats.memory_version) |v| try runtime.put(a, "memory_version", try json.intValue(a, v)); // --slide only
        // Inkling 2's refused calls are dropped, never shown: say how many, as kept calls are counted
        if (inkling) if (native) |n| if (n.rejected_calls > 0) {
            log.line("warning: dropped {d} malformed, unoffered or unfinished Inkling 2 tool calls", .{n.rejected_calls});
            try runtime.put(a, "rejected_tool_calls", try json.intValue(a, n.rejected_calls));
        };
        // Count and report a bare Inkling 2 reply's kept envelopes as the shared route does.
        if (inkling) if (native) |n| if (n.kept) |kept| {
            log.line("warning: kept {d} malformed or unoffered tool envelopes as content", .{kept.rejected_envelopes});
            g.srv.metrics.keptToolCalls(g.srv.io, kept.kept_unoffered, kept.kept_malformed);
            try runtime.put(a, "kept_tool_calls", try @import("openai_calls.zig").keptBlock(a, kept));
        };
        try @import("remote_tokens.zig").put(a, runtime, m.stats.remote_prefix, m.stats.pulled_prefix); // #1594 step 2b
        try runtime.put(a, "prefill_seconds", if (m.stats.prefill_seconds) |p| .{ .float = p } else .null);
        const widths = try a.alloc(Value, m.widths.len);
        for (m.widths, widths) |w, *slot| slot.* = try json.intValue(a, w);
        try runtime.put(a, "prefill_widths", .{ .array = widths });
        const raised = try a.alloc(Value, m.raised.len);
        for (m.raised, raised) |r, *slot| slot.* = .{ .bool = r };
        try runtime.put(a, "prefill_raised", .{ .array = raised });
        try runtime.put(a, "time_to_first_token", if (g.first_ns) |t| .{ .float = seconds(t - received) } else .null);
        try runtime.put(a, "sampling", .{ .string = if (exact) "exact" else "greedy" });
        try runtime.put(a, "drafts", .{ .bool = drafts });
        if (g.report_seed) try runtime.put(a, "seed", if (g.seed) |v| try json.intValue(a, v) else .null);
        const sha = @import("tokens.zig").tokenSha(g.collected.items);
        try runtime.put(a, "token_sha", .{ .string = try a.dupe(u8, &sha) });
        const sha256 = @import("tokens.zig").tokenSha256(g.collected.items);
        try runtime.put(a, "token_sha256", .{ .string = try a.dupe(u8, &sha256) });
        // "return_token_ids" uses the same reply token slice as the hashes above.
        if (g.token_ids) {
            const reply_ids = try a.alloc(Value, g.collected.items.len);
            for (g.collected.items, reply_ids) |t, *slot| slot.* = try json.intValue(a, t);
            try runtime.put(a, "token_ids", .{ .array = reply_ids });
        }
        try runtime.put(a, "min_rows", try json.intValue(a, m.stats.min_rows));
        if (m.stats.prompt_cache) |w| g.srv.metrics.noteCache(g.srv.io, w);
        if (g.srv.config.cache_why) if (m.stats.prompt_cache) |w| try runtime.put(a, "prompt_cache", try @import("cache_why.zig").value(a, w, g.message_starts, g.chat));
        if (g.keep_s > 0) {
            const conf = try json.newObject(a);
            try conf.put(a, "keep_seconds", try json.intValue(a, g.keep_s));
            if (m.stats.prompt_cache) |w| try conf.put(a, "resumed", try json.intValue(a, w.resumed));
            try runtime.put(a, "confidential", .{ .object = conf });
        }
        if (m.stats.loop_period) |period| {
            const loop_field = try json.newObject(a);
            try loop_field.put(a, "period", try json.intValue(a, period));
            if (stopped != null) try loop_field.put(a, "stopped", .{ .bool = true });
            try runtime.put(a, "loop", .{ .object = loop_field });
        }
        if (recovered) try runtime.put(a, "reasoning_recovered", .{ .bool = true });
        const s = m.stats;
        const spec = try json.newObject(a);
        try spec.put(a, "rounds", try json.intValue(a, s.rounds));
        try spec.put(a, "drafted", try json.intValue(a, s.drafted));
        try spec.put(a, "accepted", try json.intValue(a, s.accepted));
        try spec.put(a, "acceptance_rate", .{ .float = if (s.drafted > 0) @as(f64, @floatFromInt(s.accepted)) / @as(f64, @floatFromInt(s.drafted)) else 0 });
        try spec.put(a, "tokens_per_round", .{ .float = if (s.rounds > 0) @as(f64, @floatFromInt(g.collected.items.len)) / @as(f64, @floatFromInt(s.rounds)) else 0 });
        try @import("replay_tokens.zig").counters(a, spec, s);
        if (s.adaptive) |counts| {
            const adaptive = try json.newObject(a);
            try adaptive.put(a, "edit_cache", .{ .bool = counts.edit_cache });
            try adaptive.put(a, "suffix_vote", .{ .bool = counts.suffix_vote });
            try adaptive.put(a, "adaptive_depth", .{ .bool = counts.adaptive_depth });
            try adaptive.put(a, "voted_tokens", try json.intValue(a, counts.voted_tokens));
            try adaptive.put(a, "voted_accepted", try json.intValue(a, counts.voted_accepted));
            try adaptive.put(a, "adjusted_estimates", try json.intValue(a, counts.adjusted_estimates));
            try spec.put(a, "adaptive", .{ .object = adaptive });
        }
        const counters = try a.dupe(u8, m.telemetry); // parsed strings point into it: it outlives the box
        if (counters.len > 0) switch (try json.parse(a, counters)) {
            .ok => |v| try spec.put(a, "proposer", v),
            .err => {},
        };
        const think_end: ?u32 = if (reasons) g.srv.text.tokenId(g.srv.markers.close) else null;
        var reply: Reply = .{
            .content = content,
            .stop_sequence = if (g.incremental) |streaming| streaming.matched(g.stops.strings, reason) else g.stops.matched(raw),
            .reasoning = reasoning,
            .tool_calls_streamed = g.incremental != null or (g.calls != null and g.calls.?.streamed),
            .incremental_tools = g.incremental != null,
            .incremental_complete = if (g.incremental) |streaming| streaming.complete else 0,
            .native_tool_format = native != null,
            .native_calls = if (native) |n| n.calls else null,
            .native_cut_calls = if (native) |n| n.cut_calls else false,
            .native_cut_call = if (native) |n| n.cut_call else null,
            .finish_reason = reason,
            .prompt_tokens = prompt_len,
            .cached_tokens = cached_tokens.within(m.cached, prompt_len),
            .completion_tokens = g.collected.items.len,
            .reasoning_tokens = if (native) |n| n.reasoning_tokens else reply_text.reasoningCount(g.collected.items, think_end),
            .remote_prefix = m.stats.remote_prefix > 0,
            .runtime = .{ .object = runtime },
            .speculative = .{ .object = spec },
            .thinking = thinking,
            .effort = effort,
            .probability_rows = if (g.lp) |l| .{ .tokens = content_tokens, .rows = l.rows.items, .thinking = g.thinking, .stops = g.stops, .closer = close, .sent = l.sent, .positions = l.positions, .opts = l.opts } else null,
            .prompt_rows = if (m.prompt_rows) |r| try a.dupe(api.LogprobRow, r) else null,
            .loop_stop = stopped,
            .reasoning_recovered = recovered,
            .structured = g.grammar != .none,
        };
        if (std.mem.eql(u8, reason, "length") and reasons and reply_text.pyStrip(content).len == 0)
            log.line("warning: a reply reached max_tokens while still thinking, so its content is empty and its text is all in reasoning_content; raise max_tokens, or send chat_template_kwargs {{\"enable_thinking\": false}} (server: --no-thinking)", .{});
        if (recovered) log.line("{f}: the reply ended at its end token inside its think block, so its reasoning is also its content", .{log.Safe{ .text = g.reply_id }});
        var cycle_text: [32]u8 = undefined;
        const cycle = if (s.loop_period) |period| std.fmt.bufPrint(&cycle_text, " loop=period:{d}", .{period}) catch "" else "";
        const done_ns = nowNs(g.srv.io);
        const ttft_s = if (g.first_ns) |at| @max(0, seconds(at - received)) else 0;
        const decode_log_s = if (g.first_ns) |at| @max(0, seconds(done_ns - at)) else 0;
        var seed_text: [32]u8 = undefined;
        const seed = if (g.seed) |v| std.fmt.bufPrint(&seed_text, " seed={d}", .{v}) catch unreachable else "";
        const rate = if (decode_log_s > 0) @as(f64, @floatFromInt(decode_tokens)) / decode_log_s else 0;
        reply.queued_s = s.queued_seconds;
        reply.ttft_s = if (g.first_ns != null) ttft_s else null;
        reply.decode_tps = rate;
        var why_text: [64]u8 = undefined;
        const why_line = @import("cache_why.zig").logged(&why_text, m.stats.prompt_cache);
        log.line("done {f} prompt={d} cached={d} thinking={s} effort={s} tokens={d} sha={s} finish={s}{s} rounds={d} accepted={d}/{d} ttft={d:.3} decode={d:.3} elapsed={d:.3} queued={d:.3} tok/s={d:.1}{s}{s}", .{ log.Safe{ .text = g.reply_id }, prompt_len, reply.cached_tokens, if (thinking) "True" else "False", if (thinking) effort orelse "none" else "none", g.collected.items.len, sha, reason, cycle, s.rounds, s.accepted, s.drafted, ttft_s, decode_log_s, @max(0, seconds(done_ns - received)), s.queued_seconds, rate, seed, why_line });
        return reply;
    }
};

/// Answer suffix after a confirmed thinking close, so unclosed fences inside thinking do not block closeCall.
fn answerTail(visible: []const u8, m: reply_text.Markers, close_at: ?reply_text.Close) []const u8 {
    const close = close_at orelse return visible;
    if (m.open.len > 0 and reply_text.findTag(visible, 0, m.open) == null) return visible;
    const at = switch (close) {
        .token => |v| v,
        .pending => return visible,
        .spelled => blk: {
            const start = if (m.open.len > 0) reply_text.findTag(visible, 0, m.open).? else 0;
            break :blk reply_text.findTag(visible, start, m.close) orelse return visible;
        },
    };
    if (at + m.close.len <= visible.len and std.mem.startsWith(u8, visible[at..], m.close)) {
        return visible[at + m.close.len ..];
    }
    return visible;
}

/// The think block never closed and the text opens no tool call, so only the reasoning can be the answer.
fn neverClosed(text: []const u8, m: reply_text.Markers, close_at: ?reply_text.Close) bool {
    const closed = switch (close_at orelse return false) {
        .token => true,
        .pending => false,
        .spelled => reply_text.findTag(text, 0, m.close) != null,
    };
    if (closed) return false;
    for (reply_text.openersOf(m).calls) |c| if (reply_text.findTag(text, 0, c[0]) != null) return false;
    return true;
}
