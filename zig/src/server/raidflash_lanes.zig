//! RAIDFLASH lanes internals: ForceHub inject, LiveJobs, text/prompt helpers, decide and propagate.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const chat = @import("chat.zig");
const messages = @import("messages.zig");
const openai = @import("openai.zig");
const inject_queue = @import("inject_queue.zig");
const occupancy = @import("engine_api").occupancy;
const clock = @import("clock.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;
// ---- STREAM-1 (P1b v2): cross-lane inject / ForceHub: forced digests into live lanes; POST /v1/raidflash/inject. ----

pub const ForceStats = struct { digests_injected: usize = 0, tokens_forced: usize = 0 };

pub fn encodeServer(ctx: *anyopaque, a: Allocator, text: []const u8) ?[]u32 {
    const srv: *Server = @ptrCast(@alignCast(ctx));
    return srv.text.encode(a, text, false) catch null;
}

pub const ForceHub = struct {
    const max_inject = 64;
    io: std.Io,
    gpa: Allocator,
    n: usize,
    queues: []inject_queue.InjectQueue,
    done: []std.atomic.Value(bool),
    encode: *const fn (*anyopaque, Allocator, []const u8) ?[]u32,
    encode_ctx: *anyopaque,
    digests: std.atomic.Value(usize) = .init(0),
    tokens_forced: std.atomic.Value(usize) = .init(0),

    pub fn init(
        io: std.Io,
        gpa: Allocator,
        n: usize,
        encode: *const fn (*anyopaque, Allocator, []const u8) ?[]u32,
        encode_ctx: *anyopaque,
    ) !ForceHub {
        const queues = try gpa.alloc(inject_queue.InjectQueue, n);
        errdefer gpa.free(queues);
        const done = try gpa.alloc(std.atomic.Value(bool), n);
        errdefer gpa.free(done);
        for (queues) |*q| q.* = inject_queue.InjectQueue.init(io, gpa);
        for (done) |*d| d.* = .init(false);
        return .{
            .io = io,
            .gpa = gpa,
            .n = n,
            .queues = queues,
            .done = done,
            .encode = encode,
            .encode_ctx = encode_ctx,
        };
    }

    pub fn deinit(self: *ForceHub) void {
        for (self.queues) |*q| q.deinit();
        self.gpa.free(self.queues);
        self.gpa.free(self.done);
    }

    pub fn stats(self: *ForceHub) ForceStats {
        return .{
            .digests_injected = self.digests.load(.monotonic),
            .tokens_forced = self.tokens_forced.load(.monotonic),
        };
    }

    pub fn publish(self: *ForceHub, lane_idx: usize, text: []const u8) void {
        if (text.len == 0 or lane_idx >= self.n) return;
        self.done[lane_idx].store(true, .release);
        var tmp = std.heap.ArenaAllocator.init(self.gpa);
        defer tmp.deinit();
        const ta = tmp.allocator();
        const body = utf8Floor(stripMarkers(ta, text), 160);
        if (body.len == 0) return;
        const note = std.fmt.allocPrint(ta, "\n<<{d}/{d} {s}>>\n", .{ lane_idx + 1, self.n, body }) catch return;
        const ids = self.encode(self.encode_ctx, ta, note) orelse return;
        const cap = @min(ids.len, max_inject);
        if (cap == 0) return;
        const slice = ids[0..cap];
        _ = self.digests.fetchAdd(1, .monotonic);
        for (self.queues, 0..) |*q, j| {
            if (j == lane_idx) continue;
            if (self.done[j].load(.acquire)) continue;
            q.push(slice, lane_idx) catch continue;
            _ = self.tokens_forced.fetchAdd(slice.len, .monotonic);
        }
    }

    /// Group Think (turn-share): publish the lane's IN-PROGRESS text to the other live lanes without closing it.
    pub fn publishTurn(self: *ForceHub, lane_idx: usize, text: []const u8) void {
        if (text.len == 0 or lane_idx >= self.n) return;
        var tmp = std.heap.ArenaAllocator.init(self.gpa);
        defer tmp.deinit();
        const ta = tmp.allocator();
        const body = utf8Floor(stripMarkers(ta, text), 160);
        if (body.len == 0) return;
        const note = std.fmt.allocPrint(ta, "\n<<{d}/{d} {s}>>\n", .{ lane_idx + 1, self.n, body }) catch return;
        const ids = self.encode(self.encode_ctx, ta, note) orelse return;
        const cap = @min(ids.len, max_inject);
        if (cap == 0) return;
        const slice = ids[0..cap];
        _ = self.digests.fetchAdd(1, .monotonic);
        for (self.queues, 0..) |*q, j| {
            if (j == lane_idx) continue;
            if (self.done[j].load(.acquire)) continue;
            q.push(slice, lane_idx) catch continue;
            _ = self.tokens_forced.fetchAdd(slice.len, .monotonic);
        }
    }
};

pub const LiveJobs = struct {
    mutex: std.Io.Mutex = .init,
    io: std.Io = undefined,
    gpa: Allocator = undefined,
    ready: bool = false,
    items: std.ArrayList(Item) = .empty,

    const Item = struct { job_id: u64, qs: []*inject_queue.InjectQueue };

    pub fn attach(self: *LiveJobs, io: std.Io, gpa: Allocator) void {
        if (self.ready) return;
        self.io = io;
        self.gpa = gpa;
        self.ready = true;
    }

    pub fn register(self: *LiveJobs, job_id: u64, queues: []inject_queue.InjectQueue) void {
        if (!self.ready) return;
        const qs = self.gpa.alloc(*inject_queue.InjectQueue, queues.len) catch return;
        for (queues, qs) |*q, *d| d.* = q;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var i: usize = 0;
        while (i < self.items.items.len) {
            if (self.items.items[i].job_id == job_id) {
                self.gpa.free(self.items.items[i].qs);
                _ = self.items.orderedRemove(i);
            } else i += 1;
        }
        self.items.append(self.gpa, .{ .job_id = job_id, .qs = qs }) catch {
            self.gpa.free(qs);
        };
    }

    pub fn unregister(self: *LiveJobs, job_id: u64) void {
        if (!self.ready) return;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        var i: usize = 0;
        while (i < self.items.items.len) {
            if (self.items.items[i].job_id == job_id) {
                self.gpa.free(self.items.items[i].qs);
                _ = self.items.orderedRemove(i);
            } else i += 1;
        }
    }

    pub fn push(self: *LiveJobs, job_id: u64, lane: usize, tokens: []const u32) error{ NotFound, Canceled }!usize {
        if (!self.ready) return error.NotFound;
        self.mutex.lock(self.io) catch return error.Canceled;
        defer self.mutex.unlock(self.io);
        for (self.items.items) |it| {
            if (it.job_id != job_id) continue;
            if (lane >= it.qs.len) return error.NotFound;
            it.qs[lane].push(tokens, lane) catch return error.Canceled;
            return tokens.len;
        }
        return error.NotFound;
    }
};

pub var live_jobs: LiveJobs = .{};

pub fn isInjectRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/raidflash/inject") or std.mem.endsWith(u8, route, "/raidflash/inject");
}

pub fn jsonInjectOk(a: Allocator, job_id: u64, lane: i64, n: usize) !Value {
    const o = try json.newObject(a);
    try o.put(a, "ok", .{ .bool = true });
    try o.put(a, "job_id", try json.intValue(a, job_id));
    try o.put(a, "lane", try json.intValue(a, @as(u64, @intCast(lane))));
    try o.put(a, "injected", try json.intValue(a, n));
    return .{ .object = o };
}

pub fn postInject(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        const err = openai.errorBody(a, &cx, "document") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const rf = body.get("raidflash") orelse body;
    const job_id: u64 = @intCast(@max(@as(i64, 0), intOr(rf, "job_id", intOr(body, "job_id", 0))));
    const lane_i = intOr(rf, "lane", intOr(body, "lane", 1));
    if (job_id == 0 or lane_i < 1) {
        cx.message = "raidflash inject: job_id and lane>=1 required";
        const err = openai.errorBody(a, &cx, "document") catch return;
        return routes.sendValue(conn, a, 400, openai.wrapError(a, err) catch return);
    }
    const lane: usize = @intCast(lane_i - 1);
    var ids: []u32 = &.{};
    if (rf.get("tokens") orelse body.get("tokens")) |tv| {
        if (tv == .array and tv.array.len > 0) {
            ids = a.alloc(u32, tv.array.len) catch return;
            for (tv.array, ids) |item, *slot| slot.* = @intCast(@max(@as(i64, 0), item.int64() orelse 0));
        }
    }
    if (ids.len == 0) {
        const text = rf.strField("tokens_text") orelse body.strField("tokens_text") orelse "";
        if (text.len == 0) {
            cx.message = "raidflash inject: tokens or tokens_text required";
            const err = openai.errorBody(a, &cx, "document") catch return;
            return routes.sendValue(conn, a, 400, openai.wrapError(a, err) catch return);
        }
        ids = srv.text.encode(a, text, false) catch {
            cx.message = "raidflash inject: tokenizer failed";
            const err = openai.errorBody(a, &cx, "document") catch return;
            return routes.sendValue(conn, a, 400, openai.wrapError(a, err) catch return);
        };
    }
    if (ids.len > ForceHub.max_inject) ids = ids[0..ForceHub.max_inject];
    const n = live_jobs.push(job_id, lane, ids) catch |e| {
        if (e == error.NotFound) {
            const body404 = std.fmt.allocPrint(a, "{{\"error\":{{\"message\":\"raidflash inject: no live job\"}}}}", .{}) catch return;
            return conn.sendJson(404, body404);
        }
        cx.message = "raidflash inject failed";
        const err = openai.errorBody(a, &cx, "document") catch return;
        return routes.sendValue(conn, a, 500, openai.wrapError(a, err) catch return);
    };
    const ok = jsonInjectOk(a, job_id, lane_i, n) catch return;
    routes.sendValue(conn, a, 200, ok);
}

pub const LaneOut = struct {
    content: []const u8,
    reasoning: []const u8 = "",
    reasoning_tokens: usize = 0,
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    completion_tokens: usize = 0,
    // Speculative counters of this lane (reply.speculative): phases to say whether sisters draft.
    drafted: u32 = 0,
    accepted: u32 = 0,
    rounds: u32 = 0,
};

/// reply.speculative is an object with rounds/drafted/accepted (counters, may be absent on fakes).
pub fn specCount(v: Value, key: []const u8) u32 {
    if (v.get(key)) |x| if (x.int64()) |n| {
        if (n > 0) return @intCast(@min(n, std.math.maxInt(u32)));
    };
    return 0;
}

/// Client-left check for occupancy lanes. Sisters never speak HTTP.
pub const Cancel = struct {
    conn: ?*Conn = null,
    pub fn check(self: Cancel) bool {
        return if (self.conn) |c| c.peerGone() else false;
    }
    pub fn beat(_: Cancel, _: i96) error{Closed}!bool {
        return false;
    }
};

pub fn seatsOf(srv: *const Server) u32 {
    return if (srv.info.lanes > 0) srv.info.lanes else occupancy.default_parallel;
}

pub fn clampU32(n: i64, lo: u32, hi: u32) u32 {
    const top = if (hi < lo) lo else hi;
    if (n <= lo) return lo;
    if (n >= top) return top;
    return @intCast(n);
}

pub fn intOr(v: Value, key: []const u8, d: i64) i64 {
    if (v.get(key)) |x| if (x.int64()) |n| return n;
    return d;
}

pub fn pickStr(rf: Value, raw: Value, key: []const u8) ?[]const u8 {
    return rf.strField(key) orelse raw.strField(key);
}

pub fn prefixBytes(n: usize) u32 {
    return @intCast(@min(n, std.math.maxInt(u32)));
}

pub fn sectionsOf(a: Allocator, rf: Value, raw: Value) ![]const []const u8 {
    const src = rf.get("sections") orelse raw.get("sections") orelse return &.{};
    if (src != .array or src.array.len == 0) return &.{};
    const out = try a.alloc([]const u8, src.array.len);
    for (src.array, out, 0..) |item, *slot, i| {
        slot.* = if (item == .string) item.string else try std.fmt.allocPrint(a, "parte-{d}", .{i + 1});
    }
    return out;
}

pub const shared_pad: []const u8 = " RAIDFLASH shared-prefix pad.";

pub fn sisterSystem(a: Allocator, document: []const u8) ![]const u8 {
    const need: usize = occupancy.min_shared_prefix_bytes;
    if (document.len >= need) return document;
    const out = try a.alloc(u8, need);
    @memcpy(out[0..document.len], document);
    var i = document.len;
    if (i < out.len) {
        out[i] = '\n';
        i += 1;
    }
    while (i < out.len) {
        const n = @min(shared_pad.len, out.len - i);
        @memcpy(out[i .. i + n], shared_pad[0..n]);
        i += n;
    }
    return out;
}

pub fn sisterPrompt(a: Allocator, i: u32, k: u32, section: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "<<{d}/{d} {s}>>\nSolo esta tira. End with FIN{d}.", .{ i + 1, k, section, i });
}

/// Close the sentence if the lane was cut (stripe/digests): trim to the last sentence end (. ! ? » or newline).
pub fn closeSentence(s: []const u8) []const u8 {
    const t = std.mem.trimEnd(u8, s, " \t\r\n");
    if (t.len == 0) return t;
    const last = t[t.len - 1];
    if (last == '.' or last == '!' or last == '?' or last == '»' or last == ')') return t;
    var i = t.len;
    while (i > 0) : (i -= 1) {
        const c = t[i - 1];
        if (c == '.' or c == '!' or c == '?' or c == '»' or c == '\n') return std.mem.trimEnd(u8, t[0..i], " \t\r\n");
    }
    return t;
}

pub fn stripFin(text: []const u8, i: u32) []const u8 {
    var body = std.mem.trim(u8, text, " \t\r\n");
    var buf: [16]u8 = undefined;
    const mark = std.fmt.bufPrint(&buf, "FIN{d}", .{i}) catch return body;
    if (std.mem.endsWith(u8, body, mark)) body = std.mem.trimEnd(u8, body[0 .. body.len - mark.len], " \t\r\n");
    return body;
}

/// Strip `<<...>>` blocks (stripe/digest markers) so a digest never re-emits markers received (anti-echo).
pub fn stripMarkers(a: Allocator, s: []const u8) []const u8 {
    if (std.mem.indexOf(u8, s, "<<") == null) return s;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < s.len) {
        if (i + 1 < s.len and s[i] == '<' and s[i + 1] == '<') {
            if (std.mem.indexOfPos(u8, s, i + 2, ">>")) |c| {
                i = c + 2;
                continue;
            }
            break; // marcador sin cierre: se corta el resto
        }
        out.append(a, s[i]) catch return s;
        i += 1;
    }
    return out.items;
}

pub fn utf8Floor(s: []const u8, cap: usize) []const u8 {
    if (s.len <= cap) return s;
    var i = cap;
    while (i > 0 and s[i] & 0xC0 == 0x80) i -= 1;
    return s[0..i];
}

/// DSV4.1 prefill grid (step 16): a seeded prefix resumes only when system_len % 16 == 0; else lanes re-prefill.
pub const shared_grid: u32 = 16;
pub const pad_unit: []const u8 = " a"; // one token in the DSV4.1 tokenizer (measured)

/// The system message padded with `extra` (all other messages untouched).
pub fn padSystemContent(a: Allocator, msgs: Value, extra: []const u8) !Value {
    if (msgs != .array) return msgs;
    const out = try a.alloc(Value, msgs.array.len);
    var done = false;
    for (msgs.array, 0..) |m, i| {
        out[i] = m;
        if (done or m != .object) continue;
        const role = m.strField("role") orelse continue;
        if (!std.mem.eql(u8, role, "system")) continue;
        const content = m.strField("content") orelse continue;
        const o = try json.copyObject(a, m.object);
        const padded = try std.mem.concat(a, u8, &.{ content, extra });
        try o.put(a, "content", .{ .string = padded });
        out[i] = .{ .object = o };
        done = true;
    }
    return .{ .array = out };
}

/// chat.prepare with the system block padded so the shared cut lands on the prefill grid (sisters reuse seed prefix).
pub fn prepareAligned(srv: *Server, cx: *Cx, input: chat.Input, gone: Cancel) chat.Failure!chat.Prepared {
    var cur = input;
    var tries: u32 = 0;
    while (true) {
        const p = try chat.prepare(srv, cx, cur, gone);
        const shared = p.request.shared_prefixes;
        if (shared.len == 0 or tries >= shared_grid) return p;
        const sys_len: u32 = shared[shared.len - 1];
        const rem = sys_len % shared_grid;
        if (rem == 0) return p;
        srv.release(p.preparing, p.request);
        const need: u32 = shared_grid - rem;
        const extra = try cx.a.alloc(u8, need * pad_unit.len);
        var k: u32 = 0;
        while (k < need) : (k += 1) @memcpy(extra[k * pad_unit.len ..][0..pad_unit.len], pad_unit);
        cur.messages = try padSystemContent(cx.a, cur.messages, extra);
        tries += 1;
    }
}

/// Group Think (turn-share): engine sink publishing the lane's recent text to live sisters every `every` tokens.
pub const TurnShare = struct {
    hub: *ForceHub,
    idx: usize,
    every: u32,
    srv: *Server,
    arena: Allocator,
    buf: std.ArrayList(u32) = .empty,

    pub fn call(_: *anyopaque, _: Value) error{Closed}!void {}

    pub fn tokens(ctx: *anyopaque, _: usize, ids: []const u32) error{Closed}!void {
        const self: *TurnShare = @ptrCast(@alignCast(ctx));
        self.buf.appendSlice(self.arena, ids) catch return error.Closed;
        if (self.buf.items.len < self.every) return;
        const txt = self.srv.text.decode(self.arena, self.buf.items) catch return;
        // si el trozo es un digest recibido (marcador <<i/n), no re-emitir (evita eco)
        if (std.mem.indexOf(u8, txt, "<<") == null) self.hub.publishTurn(self.idx, txt);
        self.buf.clearRetainingCapacity();
    }

    pub fn sink(self: *TurnShare) chat.Sink {
        return .{ .ctx = self, .call = call, .tokens = tokens };
    }
};

pub fn decideOf(
    kind: []const u8,
    sections: []const []const u8,
    document_len: u32,
    stripe: u32,
    causal: bool,
    vote: bool,
    parallel: u32,
    k_explicit: ?u32,
    n_users: u32,
    user_index: u32,
) occupancy.PackerDecision {
    if (std.ascii.eqlIgnoreCase(kind, "tools"))
        return occupancy.decideReAct(sections, causal, document_len, parallel);
    if (std.ascii.eqlIgnoreCase(kind, "debug"))
        return occupancy.decideDebug(prefixBytes(sections.len), causal, document_len, parallel);
    if (std.ascii.eqlIgnoreCase(kind, "cot")) {
        const n: u32 = if (sections.len >= 2) @intCast(sections.len) else (k_explicit orelse 4);
        return occupancy.decideCoT(n, vote, document_len, parallel);
    }
    const spine: occupancy.Spine = if (sections.len > 0) .explicit else .none;
    return occupancy.decidePacker(prefixBytes(sections.len), spine, document_len, stripe, false, parallel, n_users, user_index, k_explicit);
}

pub fn needsJudge(why: []const u8) bool {
    return std.mem.eql(u8, why, "raid_debug") or std.mem.eql(u8, why, "raid_cot_vote");
}

pub fn judgePrompt(a: Allocator, why: []const u8, sections: []const []const u8, lanes: []const LaneOut) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    const head: []const u8 = if (std.mem.eql(u8, why, "raid_cot_vote"))
        "Cita cada pensamiento por numero y elige UNO. La respuesta es tu veredicto, no el pegote.\n\n"
    else
        "Cita cada hipotesis por numero y elige UN acto. La respuesta es el act, no el concat.\n\n";
    try buf.appendSlice(a, head);
    for (lanes, 0..) |la, i| {
        const title = if (i < sections.len) sections[i] else "lane";
        const body = utf8Floor(stripFin(la.content, @intCast(i)), 220);
        try buf.appendSlice(a, try std.fmt.allocPrint(a, "## {d}. {s}: {s}\n", .{ i + 1, title, body }));
    }
    return buf.items;
}

pub fn propagate(cx: *Cx, e: anyerror, msg: []const u8) error{ Refused, OutOfMemory, Failed, Cancelled } {
    return switch (e) {
        error.Cancelled => error.Cancelled,
        error.OutOfMemory => error.OutOfMemory,
        else => cx.refuse(msg),
    };
}
