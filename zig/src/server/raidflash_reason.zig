//! RAIDFLASH-R (TF 1.4.2): POST /v1/raidflash/reason — k minds (thinking ON) in parallel + synthesis.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const clock = @import("clock.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Value = json.Value;
const Cx = errors.Cx;
const rf = @import("raidflash.zig");
const lanes = @import("raidflash_lanes.zig");
const LaneOut = lanes.LaneOut;
const Cancel = lanes.Cancel;
const intOr = lanes.intOr;

pub fn isReasonRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/raidflash/reason") or std.mem.eql(u8, route, "/raidflash/reason");
}

pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        const err = openai.errorBody(a, &cx, "problem") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const out = run(srv, a, body, .{ .conn = conn }, &cx) catch |e| {
        if (e == error.Cancelled) return;
        if (e == error.OutOfMemory) cx.message = "out of memory";
        if (cx.message.len == 0) cx.message = "raidflash-r failed";
        const err = openai.errorBody(a, &cx, "problem") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    routes.sendValue(conn, a, 200, out);
}

fn utf8Tail(s: []const u8, n: usize) []const u8 {
    if (s.len <= n) return s;
    var start = s.len - n;
    while (start < s.len and (s[start] & 0xC0) == 0x80) start += 1;
    return s[start..];
}

fn floatOr(v: Value, key: []const u8, fallback: f64) f64 {
    const f = v.get(key) orelse return fallback;
    return f.float64() orelse fallback;
}

/// Texto de entrada: problem/document del bloque raidflash_r, del body, del último mensaje o prompt.
fn textOf(rr: Value, raw: Value) []const u8 {
    if (rr.strField("problem")) |s| if (s.len > 0) return s;
    if (raw.strField("problem")) |s| if (s.len > 0) return s;
    if (rr.strField("document")) |s| if (s.len > 0) return s;
    if (raw.strField("document")) |s| if (s.len > 0) return s;
    if (raw.get("messages")) |m| if (m == .array and m.array.len > 0) {
        const last = m.array[m.array.len - 1];
        if (last.strField("content")) |c| if (c.len > 0) return c;
    };
    if (raw.strField("prompt")) |s| if (s.len > 0) return s;
    return "";
}

/// Texto de trabajo de una mente: content si trajo algo; si no su reasoning (max_tokens pensando -> content vacio).
fn answerText(l: LaneOut) []const u8 {
    if (l.content.len > 0) return l.content;
    return l.reasoning;
}

/// Subpreguntas del split: lineas "SUB: ..."; si el modelo no uso el marcador, lineas numeradas.
fn parseSubquestions(a: Allocator, text: []const u8, k: u32) [][]const u8 {
    var marked: std.ArrayList([]const u8) = .empty;
    var loose: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        var l = std.mem.trim(u8, line, " \t\r-*>#");
        if (l.len < 8) continue;
        if (std.ascii.startsWithIgnoreCase(l, "SUB")) {
            l = std.mem.trim(u8, l[3..], " :.");
        } else {
            var j: usize = 0;
            while (j < l.len and std.ascii.isDigit(l[j])) j += 1;
            if (j > 0 and j < l.len and (l[j] == ')' or l[j] == '.')) {
                j += 1;
                while (j < l.len and l[j] == ' ') j += 1;
                if (j < l.len) l = l[j..];
            }
        }
        if (l.len < 8) continue;
        loose.append(a, l) catch break;
        if (std.ascii.startsWithIgnoreCase(line, "SUB") or std.ascii.startsWithIgnoreCase(std.mem.trim(u8, line, " \t\r-*>#"), "SUB"))
            marked.append(a, l) catch break;
        if (loose.items.len == k and marked.items.len == k) break;
    }
    if (marked.items.len >= 2) return marked.items[0..@min(marked.items.len, k)];
    return loose.items[0..@min(loose.items.len, k)];
}

/// Última línea que EMPIEZA con marker (case-insensitive, tras trim de markdown) y su contenido.
fn parseTailLine(text: []const u8, marker: []const u8) ?[]const u8 {
    var found: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        const l = std.mem.trim(u8, line, " \t\r>*#-");
        if (l.len >= marker.len and std.ascii.eqlIgnoreCase(l[0..marker.len], marker)) {
            var rest = l[marker.len..];
            if (rest.len > 0 and (rest[0] == ':' or rest[0] == '=')) rest = rest[1..];
            rest = std.mem.trim(u8, rest, " \t\r.*");
            if (rest.len > 0) found = rest;
        }
    }
    return found;
}

/// Confianza verbalizada (1-10, default 5): última línea CONFIANZA: X/10.
fn parseConfidence(text: []const u8) u32 {
    const line = parseTailLine(text, "CONFIANZA") orelse return 5;
    var j: usize = 0;
    while (j < line.len and !std.ascii.isDigit(line[j])) j += 1;
    var end = j;
    while (end < line.len and std.ascii.isDigit(line[end])) end += 1;
    if (end == j) return 5;
    const n = std.fmt.parseInt(u32, line[j..end], 10) catch return 5;
    return @min(@max(n, 1), 10);
}

/// Respuesta final de una mente: línea RESPUESTA: ... o el final del contenido.
fn parseFinalAnswer(text: []const u8) []const u8 {
    if (parseTailLine(text, "RESPUESTA")) |ans| {
        if (ans.len > 0) return ans;
    }
    var s = std.mem.trim(u8, text, " \t\r\n");
    if (s.len > 300) s = utf8Tail(s, 300);
    return s;
}

/// Normaliza una respuesta para agrupar: minúsculas, sin espacios múltiples ni puntuación.
fn normAnswer(a: Allocator, text: []const u8) []const u8 {
    var buf = a.alloc(u8, text.len) catch return text;
    var n: usize = 0;
    var last_space = false;
    for (text) |ch| {
        const c = if (ch == '.' or ch == ',' or ch == '\n' or ch == '\r' or ch == '\t') ' ' else std.ascii.toLower(ch);
        const is_space = c == ' ';
        if (is_space and last_space) continue;
        buf[n] = c;
        n += 1;
        last_space = is_space;
    }
    return std.mem.trim(u8, buf[0..n], " ");
}

const AnswerGroup = struct { answer: []const u8, norm: []const u8, weight: u32 };

const Think = struct {
    srv: *Server,
    sys: ?[]const u8,
    text: []const u8,
    max_tokens: u32,
    temperature: f64,
    gone: Cancel,
    out: ?LaneOut = null,
    err: bool = false,
    cancelled: bool = false,

    fn run(self: *Think) void {
        var arena = std.heap.ArenaAllocator.init(self.srv.gpa);
        defer arena.deinit();
        var cx: Cx = .{ .a = arena.allocator() };
        const got = rf.oneLane(self.srv, &cx, self.sys, self.text, self.max_tokens, true, self.temperature, self.gone, null, null) catch |e| {
            self.cancelled = e == error.Cancelled;
            self.err = true;
            return;
        };
        const c = self.srv.gpa.dupe(u8, got.content) catch {
            self.err = true;
            return;
        };
        const r = if (got.reasoning.len > 0) self.srv.gpa.dupe(u8, got.reasoning) catch "" else "";
        self.out = .{
            .content = c,
            .reasoning = r,
            .reasoning_tokens = got.reasoning_tokens,
            .prompt_tokens = got.prompt_tokens,
            .cached_tokens = got.cached_tokens,
            .completion_tokens = got.completion_tokens,
        };
    }
};

/// k mentes en paralelo: mismo sys (el problema, prefijo compartido) y temperatura por hilo.
fn parallelThink(srv: *Server, a: Allocator, sys: []const u8, prompts: []const []const u8, max_tokens: u32, temperature: f64, gone: Cancel) error{ OutOfMemory, Failed, Cancelled }![]LaneOut {
    const n = prompts.len;
    if (n == 0) return &.{};
    const workers = try a.alloc(Think, n);
    const threads = try a.alloc(std.Thread, n);
    var spawned: usize = 0;
    var joined = false;
    defer {
        if (!joined) for (threads[0..spawned]) |t| t.join();
        for (workers[0..spawned]) |w| {
            if (w.out) |o| {
                if (o.content.len > 0) srv.gpa.free(o.content);
                if (o.reasoning.len > 0) srv.gpa.free(o.reasoning);
            }
        }
    }
    for (workers, threads, prompts, 0..) |*w, *th, p, wi| {
        _ = wi;
        w.* = .{ .srv = srv, .sys = sys, .text = p, .max_tokens = max_tokens, .temperature = temperature, .gone = gone };
        th.* = std.Thread.spawn(.{ .stack_size = 8 << 20 }, Think.run, .{w}) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Failed;
        spawned += 1;
    }
    for (threads[0..spawned]) |t| t.join();
    joined = true;
    var cancelled: usize = 0;
    var bag: std.ArrayList(LaneOut) = .empty;
    try bag.ensureTotalCapacity(a, n);
    for (workers[0..spawned]) |*w| {
        if (w.cancelled) cancelled += 1;
        if (w.err) continue;
        const got = w.out orelse continue;
        const c = try a.dupe(u8, got.content);
        const r = try a.dupe(u8, got.reasoning);
        w.out = null;
        bag.appendAssumeCapacity(.{
            .content = c,
            .reasoning = r,
            .reasoning_tokens = got.reasoning_tokens,
            .prompt_tokens = got.prompt_tokens,
            .cached_tokens = got.cached_tokens,
            .completion_tokens = got.completion_tokens,
        });
    }
    if (cancelled == n) return error.Cancelled;
    if (bag.items.len == 0) return error.Failed;
    return bag.items;
}

// mode=decompose: split -> k hilos -> sintesis; mode=vote: k cadenas sobre la misma pregunta -> mayoria -> sintesis.
fn run(srv: *Server, a: Allocator, raw: Value, gone: Cancel, cx: *Cx) error{ Refused, OutOfMemory, Failed, Cancelled }!Value {
    const rr = raw.get("raidflash_r") orelse raw;
    const problem = textOf(rr, raw);
    if (problem.len == 0) return cx.refuse("raidflash-r: problem required");
    const seats: i64 = @intCast(@max(@as(u32, 2), lanes.seatsOf(srv)));
    const k: u32 = @intCast(@max(2, @min(seats, intOr(rr, "k", 4))));
    const mode_s = rr.strField("mode") orelse raw.strField("mode") orelse "decompose";
    const vote = std.ascii.eqlIgnoreCase(mode_s, "vote") or std.ascii.eqlIgnoreCase(mode_s, "self-consistency");
    const thread_tokens: u32 = @intCast(@max(64, intOr(rr, "thread_tokens", 1200)));
    const synthesis_tokens: u32 = @intCast(@max(64, intOr(rr, "synthesis_tokens", 2000)));
    const temperature = floatOr(rr, "temperature", if (vote) @as(f64, 0.8) else 0.2);
    const t0 = clock.nowNs(srv.io);
    const job_id: u64 = if (intOr(rr, "job_id", 0) > 0) @intCast(intOr(rr, "job_id", 0)) else std.hash.Wyhash.hash(0x72616964, problem);

    // 1) decompose: una llamada corta sin thinking que parte el problema en k subpreguntas
    var subquestions: [][]const u8 = &.{};
    if (!vote) {
        const split_budget: u32 = @min(500, 120 + k * 45);
        const split_prompt = try std.fmt.allocPrint(a, "Divide en {d} subproblemas independientes entre si que cubran la solucion. Una linea por subproblema, cada una empieza con 'SUB:'. Sin comentarios.\n\n{s}", .{ k, problem });
        const split = rf.oneLane(srv, cx, null, split_prompt, split_budget, false, 0.1, gone, null, null) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.refuse("raidflash-r split failed");
        subquestions = parseSubquestions(a, split.content, k);
        if (subquestions.len < 2) subquestions = &.{};
    }
    const decompose = !vote and subquestions.len >= 2;
    const n: u32 = if (decompose) @intCast(subquestions.len) else k;

    // 2) k mentes en paralelo (thinking ON); el problema va de system (prefijo compartido)
    const prompts = try a.alloc([]const u8, n);
    for (prompts, 0..) |*slot, i| {
        slot.* = if (decompose)
            try std.fmt.allocPrint(a, "Tu subproblema ({d}/{d}): {s}\nRazona SOLO este subproblema paso a paso y termina con una linea 'CONCLUSION: <respuesta parcial>' y luego una linea 'CONFIANZA: X/10' (1-10, tu certeza).", .{ i + 1, n, subquestions[i] })
        else
            "Razona paso a paso y termina con una linea 'RESPUESTA: <respuesta final concisa>' y luego una linea 'CONFIANZA: X/10' (1-10, tu certeza).";
    }
    const minds = try parallelThink(srv, a, problem, prompts, thread_tokens, temperature, gone);

    // 2b) voto por mayoría: agrupa respuestas normalizadas, peso = suma de confianza
    var groups: std.ArrayList(AnswerGroup) = .empty;
    var unanimous = true;
    for (minds) |l| {
        const txt = answerText(l);
        if (txt.len == 0) continue;
        const raw_ans = parseFinalAnswer(txt);
        if (raw_ans.len == 0) continue;
        const norm = normAnswer(a, raw_ans);
        const conf = parseConfidence(txt);
        var found = false;
        for (groups.items) |*g| {
            if (std.mem.eql(u8, g.norm, norm)) {
                g.weight += conf;
                found = true;
                break;
            }
        }
        if (!found) groups.append(a, .{ .answer = raw_ans, .norm = norm, .weight = conf }) catch break;
    }
    if (groups.items.len > 1) unanimous = false;
    var winner: usize = 0;
    for (groups.items, 0..) |g, i| {
        if (g.weight > groups.items[winner].weight) winner = i;
    }

    // 3) síntesis: una lane C1 que funde las conclusiones en la respuesta final
    var sb: std.ArrayList(u8) = .empty;
    for (minds, 0..) |l, i| {
        const trimmed = utf8Tail(answerText(l), 1600);
        try sb.appendSlice(a, try std.fmt.allocPrint(a, "\n[MENTE {d}/{d}] {s}", .{ i + 1, n, trimmed }));
    }
    const synth_prompt = if (decompose)
        try std.fmt.allocPrint(a, "Problema original:\n{s}\n\nSub-razonamientos (parciales, en orden):{s}\n\nIntegra los sub-razonamientos en UNA respuesta final completa y coherente al problema original.", .{ problem, sb.items })
    else blk: {
        const wans = if (groups.items.len > 0) groups.items[winner].answer else "";
        const note = if (unanimous)
            try std.fmt.allocPrint(a, "\n\nTodas las mentes coinciden en esencia con:\n{s}\n", .{wans})
        else
            try std.fmt.allocPrint(a, "\n\nLa respuesta mas votada es:\n{s}\n", .{wans});
        break :blk try std.fmt.allocPrint(a, "Pregunta:\n{s}\n\n{d} razonamientos independientes llegaron a:{s}{s}\n\nEscribe UNA respuesta final nueva que integre lo correcto y contraste las discrepancias explicitamente si las hay.", .{ problem, n, sb.items, note });
    };
    const t1 = clock.nowNs(srv.io);
    const synth = rf.oneLane(srv, cx, null, synth_prompt, synthesis_tokens, false, 0.2, gone, null, null) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else cx.refuse("raidflash-r synthesis failed");
    const synth_wall = clock.seconds(@max(@as(i96, 1), clock.nowNs(srv.io) - t1));

    // 4) respuesta OpenAI-compatible + bloque raidflash_r
    var prompt_tokens: usize = synth.prompt_tokens;
    var completion_tokens: usize = synth.completion_tokens;
    var reasoning_tokens: usize = synth.reasoning_tokens;
    var cached_tokens: usize = synth.cached_tokens;
    for (minds) |l| {
        prompt_tokens += l.prompt_tokens;
        completion_tokens += l.completion_tokens;
        reasoning_tokens += l.reasoning_tokens;
        cached_tokens += l.cached_tokens;
    }
    const wall_s = clock.seconds(@max(@as(i96, 1), clock.nowNs(srv.io) - t0));
    const agg: f64 = @as(f64, @floatFromInt(completion_tokens)) / wall_s;

    const threads_arr = try a.alloc(Value, minds.len);
    for (minds, 0..) |l, i| {
        const lo = try json.newObject(a);
        try lo.put(a, "mind", try json.intValue(a, @as(u64, @intCast(i + 1))));
        if (decompose) try lo.put(a, "subproblem", .{ .string = subquestions[i] });
        try lo.put(a, "prompt_tokens", try json.intValue(a, l.prompt_tokens));
        try lo.put(a, "cached_tokens", try json.intValue(a, l.cached_tokens));
        try lo.put(a, "completion_tokens", try json.intValue(a, l.completion_tokens));
        const at = answerText(l);
        try lo.put(a, "conclusion", .{ .string = utf8Tail(at, 220) });
        try lo.put(a, "confianza", try json.intValue(a, parseConfidence(at)));
        threads_arr[i] = .{ .object = lo };
    }
    const groups_arr = try a.alloc(Value, groups.items.len);
    for (groups.items, 0..) |g, i| {
        const go = try json.newObject(a);
        try go.put(a, "answer", .{ .string = utf8Tail(g.answer, 220) });
        try go.put(a, "weight", try json.intValue(a, g.weight));
        groups_arr[i] = .{ .object = go };
    }

    const block = try json.newObject(a);
    try block.put(a, "mode", .{ .string = if (decompose) "decompose" else "vote" });
    try block.put(a, "minds", try json.intValue(a, @as(u64, n)));
    try block.put(a, "engine", .{ .string = "raidflash-r-1.4.2" });
    try block.put(a, "wall_s", .{ .float = wall_s });
    try block.put(a, "synthesis_wall_s", .{ .float = synth_wall });
    try block.put(a, "agg_tok_s", .{ .float = agg });
    try block.put(a, "temperature", .{ .float = temperature });
    try block.put(a, "threads", .{ .array = threads_arr });
    try block.put(a, "candidatas", .{ .array = groups_arr });
    try block.put(a, "vote_mode", .{ .string = if (unanimous) "unanimous" else "majority" });
    try block.put(a, "job_id", try json.intValue(a, job_id));
    try block.put(a, "cached_tokens", try json.intValue(a, cached_tokens));
    try block.put(a, "reasoning_tokens", try json.intValue(a, reasoning_tokens));

    const usage = try json.newObject(a);
    try usage.put(a, "prompt_tokens", try json.intValue(a, prompt_tokens));
    try usage.put(a, "completion_tokens", try json.intValue(a, completion_tokens));
    try usage.put(a, "total_tokens", try json.intValue(a, prompt_tokens + completion_tokens));
    const details = try json.newObject(a);
    try details.put(a, "reasoning_tokens", try json.intValue(a, reasoning_tokens));
    try usage.put(a, "completion_tokens_details", .{ .object = details });
    const pdetails = try json.newObject(a);
    try pdetails.put(a, "cached_tokens", try json.intValue(a, cached_tokens));
    try usage.put(a, "prompt_tokens_details", .{ .object = pdetails });

    const msg = try json.newObject(a);
    try msg.put(a, "role", .{ .string = "assistant" });
    try msg.put(a, "content", .{ .string = synth.content });
    const choice = try json.newObject(a);
    try choice.put(a, "index", try json.intValue(a, @as(u64, 0)));
    try choice.put(a, "message", .{ .object = msg });
    try choice.put(a, "finish_reason", .{ .string = "stop" });
    const choices = try a.alloc(Value, 1);
    choices[0] = .{ .object = choice };

    const o = try json.newObject(a);
    try o.put(a, "id", .{ .string = "chatcmpl-rf-reason" });
    try o.put(a, "object", .{ .string = "chat.completion" });
    try o.put(a, "created", try json.intValue(a, std.Io.Clock.real.now(srv.io).toSeconds()));
    try o.put(a, "model", .{ .string = openai.replyModel(srv, raw) });
    try o.put(a, "choices", .{ .array = choices });
    try o.put(a, "usage", .{ .object = usage });
    try o.put(a, "raidflash_r", .{ .object = block });
    return .{ .object = o };
}

test "RAIDFLASH-R: parseConfidence y parseFinalAnswer" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    _ = a;
    try std.testing.expectEqual(@as(u32, 7), parseConfidence("bla\nCONFIANZA: 7/10\n"));
    try std.testing.expectEqual(@as(u32, 5), parseConfidence("sin linea"));
    try std.testing.expectEqualStrings("42", parseFinalAnswer("razono...\nRESPUESTA: 42"));
}

test "RAIDFLASH-R: parseSubquestions con SUB y sin marcador" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = parseSubquestions(a, "SUB: primero esto\nSUB: segundo aquello\nSUB: tercero mas", 3);
    try std.testing.expectEqual(@as(usize, 3), s.len);
    try std.testing.expectEqualStrings("primero esto", s[0]);
    const s2 = parseSubquestions(a, "1. calcule x\n2. verifique y\n", 2);
    try std.testing.expectEqual(@as(usize, 2), s2.len);
}

test "RAIDFLASH-R: isReasonRoute" {
    try std.testing.expect(isReasonRoute("/v1/raidflash/reason"));
    try std.testing.expect(isReasonRoute("/raidflash/reason"));
    try std.testing.expect(!isReasonRoute("/v1/raidflash/complete"));
}
