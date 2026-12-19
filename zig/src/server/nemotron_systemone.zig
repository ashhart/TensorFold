//! /v1/systemone on Nemotron Decision: the checkpoint's reads (one a question, or one shared), its answers.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const openai = @import("openai.zig");
const routes = @import("routes.zig");
const prompt = @import("nemotron_prompt.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// The engine `info().name` this route answers for.
pub const engine_name = "nemotron_decision";

pub fn serves(srv: *const Server) bool {
    return std.mem.eql(u8, srv.info.name, engine_name);
}

pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const payload = blk: {
        const raw = http_body.readJson(conn, &cx) catch break :blk null;
        break :blk reply(srv, &cx, raw) catch |e| {
            if (e == error.OutOfMemory) {
                cx.kind = .server;
                cx.message = "out of memory";
            }
            break :blk null;
        };
    };
    if (payload) |p| return routes.sendValue(conn, a, 200, p);
    if (cx.kind != .server and cx.kind != .context_length) cx.kind = .request;
    const err = openai.errorBody(a, &cx, null) catch return;
    routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
}

/// A validated request's parts: its state, questions and layout.
pub const Ask = struct { state: Value, questions: Value, layout: ?prompt.Layout };

fn parse(cx: *Cx, body: Value) errors.Refused!Ask {
    if (body != .object) return cx.refuse("request body must be an object");
    for (body.object.keys()) |k| if (!isAny(k, &.{ "model", "state", "questions", "assets", "read_kwargs" }))
        return cx.fail(.request, "unsupported request field {s}", .{k});
    if (body.get("model")) |m| if (m != .string) return cx.refuse("model must be a string");
    const state = body.get("state") orelse return cx.refuse("a decision request must contain state and questions");
    const questions = body.get("questions") orelse return cx.refuse("a decision request must contain state and questions");
    if (body.get("assets")) |v| if (v != .object or v.object.count() > 0) return cx.refuse("assets must be an empty object; this checkpoint accepts text decisions");
    return .{ .state = state, .questions = questions, .layout = try layoutOf(cx, body.get("read_kwargs")) };
}

pub fn layoutOf(cx: *Cx, kwargs: ?Value) errors.Refused!?prompt.Layout {
    const k = kwargs orelse return null;
    if (k == .null) return null;
    if (k != .object) return cx.refuse("read_kwargs must be an object");
    for (k.object.keys()) |key| if (!std.mem.eql(u8, key, "decision_attention_layout")) return cx.fail(.request, "unsupported read option {s}", .{key});
    const v = k.get("decision_attention_layout") orelse return null;
    const l = if (v == .string) std.meta.stringToEnum(prompt.Layout, v.string) else null;
    if (l == null) return cx.refuse("decision_attention_layout must be state_sees_own_question, state_sees_no_questions, or state_sees_all_questions");
    if (l.? == .state_sees_all_questions) return cx.refuse("decision_attention_layout state_sees_all_questions is not supported by this engine");
    return l;
}

fn isAny(k: []const u8, list: []const []const u8) bool {
    for (list) |x| if (std.mem.eql(u8, k, x)) return true;
    return false;
}

/// Every question's option logits from the engine (fp32 of the head's bf16), and the read's tokens.
pub const Scored = struct { qs: []const prompt.Question, logits: []const []const f64, input_tokens: usize, settings: prompt.Settings };

pub fn score(srv: *Server, cx: *Cx, ask: Ask) errors.Refused!Scored {
    const s = prompt.Settings.load(cx.a, srv.io, srv.config.model_dir) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return cx.fail(.server, "the checkpoint's decision settings cannot be read ({s})", .{@errorName(e)}),
    };
    const qs = try prompt.questions(cx, &s, ask.questions);
    const p = try prompt.pieces(cx, srv.text, &s, ask.state, qs);
    const layout = ask.layout orelse s.layout;
    if (layout == .state_sees_all_questions) return cx.refuse("decision_attention_layout state_sees_all_questions is not supported by this engine");
    const shared = layout == .state_sees_no_questions;
    const limit = @min(s.max_input_tokens, srv.info.context_window);
    var labels: std.ArrayList(u32) = .empty;
    const counts = try cx.a.alloc(usize, qs.len);
    var total: usize = p.state.len;
    for (p.blocks, p.codes, counts, qs) |b, c, *n, q| {
        if (!shared and p.state.len + b.len > limit)
            return cx.fail(.context_length, "{s}: {d} tokens exceed max_input_tokens={d}; input is not truncated", .{ q.name, p.state.len + b.len, limit });
        total += b.len;
        n.* = c.len;
        try labels.appendSlice(cx.a, c);
    }
    if (shared and (total > limit or labels.items.len > s.max_candidates)) return cx.fail(.context_length, "state_sees_no_questions request exceeds the read limit ({d} tokens, {d} candidates)", .{ total, labels.items.len });
    // own reads: no trunk, each read whole; shared: the state is the trunk every question block reads
    const branches = try cx.a.alloc([]const u32, qs.len);
    for (branches, p.blocks) |*br, b| br.* = if (shared) b else try std.mem.concat(cx.a, u32, &.{ p.state, b });
    const logits = try cx.a.alloc(f64, labels.items.len);
    var d: api.Decision = .{ .trunk = if (shared) p.state else &.{}, .branches = branches, .counts = counts, .labels = labels.items, .logits = logits, .arena = cx.a };
    srv.engine.decide(&d) catch |e| switch (e) {
        error.Refused => return cx.refuse(d.problem),
        else => return cx.fail(.server, "decision scoring failed", .{}),
    };
    const rows = try cx.a.alloc([]const f64, qs.len);
    var at: usize = 0;
    for (rows, counts) |*r, n| {
        r.* = logits[at..][0..n];
        at += n;
    }
    return .{ .qs = qs, .logits = rows, .input_tokens = d.read, .settings = s };
}

/// The answers to a System One body.
pub fn reply(srv: *Server, cx: *Cx, body: Value) errors.Refused!Value {
    const r = try score(srv, cx, try parse(cx, body));
    const answers = try json.newObject(cx.a);
    for (r.qs, r.logits) |q, l| try answers.put(cx.a, q.name, try answer(cx.a, q, l, r.settings.temperature[@backingInt(q.kind)]));
    const usage = try json.newObject(cx.a);
    try usage.put(cx.a, "input_tokens", try json.intValue(cx.a, r.input_tokens));
    try usage.put(cx.a, "output_tokens", .{ .int = "0" });
    const out = try json.newObject(cx.a);
    try out.put(cx.a, "model", .{ .string = srv.config.served_name });
    try out.put(cx.a, "answers", .{ .object = answers });
    try out.put(cx.a, "usage", .{ .object = usage });
    return .{ .object = out };
}

/// `score.float().softmax(-1)`: fp32 exp(x - max) over the fp32 sum, each widened to a double as `.tolist()` does.
pub fn softmax(a: Allocator, logits: []const f64, temperature: f64) Allocator.Error![]f64 {
    const e = try a.alloc(f32, logits.len);
    var m = -std.math.inf(f32);
    for (logits, e) |x, *v| {
        v.* = @floatCast(x);
        if (temperature != 1) v.* = v.* / @as(f32, @floatCast(temperature));
        m = @max(m, v.*);
    }
    var sum: f32 = 0;
    for (e) |*v| {
        v.* = @floatCast(@exp(@as(f64, v.* - m)));
        sum += v.*;
    }
    const out = try a.alloc(f64, logits.len);
    for (out, e) |*o, v| o.* = v / sum;
    return out;
}

/// `Question.answer`: noul's P(true); choice's first best and its confidence; score's mean level, legend, confidence.
pub fn answer(a: Allocator, q: prompt.Question, logits: []const f64, temperature: f64) Allocator.Error!Value {
    const p = try softmax(a, logits, temperature);
    const o = try json.newObject(a);
    try o.put(a, "type", .{ .string = @tagName(q.kind) });
    if (q.kind == .noul) {
        // transformers' answer is P(true); vLLM's also lists both probabilities
        try o.put(a, "noul", .{ .float = p[1] });
        const both = try json.newObject(a);
        for (q.options, p) |k, x| try both.put(a, k, .{ .float = x });
        try o.put(a, "probabilities", .{ .object = both });
        return .{ .object = o };
    }
    const n: f64 = @floatFromInt(p.len);
    var best: usize = 0;
    for (p, 0..) |x, i| if (x > p[best]) {
        best = i;
    };
    const probs = try json.newObject(a);
    for (q.options, p) |k, x| try probs.put(a, k, .{ .float = x });
    if (q.kind == .choice) {
        try o.put(a, "choice", .{ .string = q.options[best] });
        try o.put(a, "confidence", .{ .float = if (p.len == 1) 1.0 else @max(0.0, (p[best] - 1 / n) / (1 - 1 / n)) });
        try o.put(a, "probabilities", .{ .object = probs });
        return .{ .object = o };
    }
    var distance: f64 = 0;
    var mean: f64 = 0;
    var uniform: f64 = 0;
    for (p, 0..) |x, i| {
        const lv: f64 = @floatFromInt(i);
        distance += x * @abs(lv - @as(f64, @floatFromInt(best)));
        mean += lv * x;
        uniform += @abs(lv - (n - 1) / 2);
    }
    uniform /= n;
    const legend = try json.newObject(a);
    for (q.options, q.meanings) |k, m| try legend.put(a, k, m);
    try o.put(a, "score", .{ .float = mean });
    try o.put(a, "legend", .{ .object = legend });
    try o.put(a, "confidence", .{ .float = if (p.len == 1) 1.0 else @max(0.0, 1 - distance / uniform) });
    try o.put(a, "probabilities", .{ .object = probs });
    return .{ .object = o };
}

test "answer: choice confidence and score legend follow transformers' Question.answer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const q: prompt.Question = .{ .name = "team", .kind = .choice, .instructions = .{ .string = "?" }, .options = &.{ "billing", "operations" }, .meanings = &.{ .{ .string = "x" }, .{ .string = "y" } } };
    const v = try answer(a, q, &.{ 7.03125, 14.0 }, 1);
    try std.testing.expectEqualStrings("operations", v.get("choice").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9981201887130737), v.get("confidence").?.float, 1e-6);
    const s: prompt.Question = .{ .name = "sev", .kind = .score, .instructions = .{ .string = "?" }, .options = &.{ "0", "1", "2" }, .meanings = &.{ .{ .string = "a" }, .{ .string = "b" }, .{ .string = "c" } } };
    const w = try answer(a, s, &.{ 6.9375, 7.0625, 14.0 }, 1);
    try std.testing.expectApproxEqAbs(@as(f64, 1.9973208800074644), w.get("score").?.float, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.9959814020839985), w.get("confidence").?.float, 1e-6);
}
