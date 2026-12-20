//! In-engine RAIDFLASH occupancy packer for TensorFold 1.4.2 (DeepSeek-V4.1 port).
//! Seed, sister lanes, judge and concat are engine.submit in this process (shared GPU/KV).
//! HTTP is only the client door: POST /v1/raidflash/complete and GET /health.raidflash.
//! Chat /v1/chat/completions stays k=1. No /reason or sister HTTP.
//! STREAM-1 (P1b v2): inject_queue + ForceHub + POST /v1/raidflash/inject (cross-lane forcing).
//! 1.4.2 has no tfkv.zig: the health block reports seats and k_codo only.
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

pub const path = "/v1/raidflash/complete";
const stripe_cap: u32 = 8192;

/// Tope de concesion: un request que pide `want` lanes no acapara mas asientos de los que necesita
/// (asi otro usuario puede entrar en paralelo cuando quedan sillas libres). want == 0 = sin tope.
fn capGrant(mine: u32, want: u32) u32 {
    return if (want == 0) mine else @min(mine, want);
}

/// Switcher seats: reparto justo de los lanes del engine entre los jobs de /v1/raidflash/complete en vuelo.
/// Seats = seatsOf(srv) (--parallel). Busy = lo que ve el ledger del engine (requests.running + requests.waiting:
/// todas las rutas, chat incluido). free = seats - max(granted por el switcher, busy del ledger).
/// Los jobs en espera (claimants: held con granted == 0) se reparten free con occupancy.splitLanes.
/// Sin seat libre -> espera en esta cola (como la del prefill) hasta que se libere uno o el cliente se vaya.
pub const Seats = struct {
    pub const capacity = 64;
    const Slot = struct { held: bool = false, granted: u32 = 0 };

    mutex: std.Io.Mutex = .init,
    slots: [capacity]Slot = @splat(.{}),

    pub const Lease = struct { slot: usize, granted: u32, n_users: u32, user_index: u32 };

    /// Con el mutex tomado: reparte los seats libres entre los claimants (los que esperan, granted == 0).
    /// null = a `me` le toca esperar (no hay seat libre o mi indice de claimant queda fuera del reparto).
    fn grantLocked(s: *Seats, me: usize, parallel: u32, busy: u32, codo: u32, want: u32) ?Lease {
        if (me >= capacity or !s.slots[me].held or s.slots[me].granted != 0) return null;
        var committed: u32 = 0;
        for (s.slots) |x| committed += x.granted;
        const occupied = @max(committed, busy);
        const free: u32 = if (parallel > occupied) parallel - occupied else 0;
        if (free == 0) return null;
        var claimants: u32 = 0;
        var my_index: u32 = 0;
        var active: u32 = 0;
        var my_active: u32 = 0;
        for (s.slots, 0..) |x, i| {
            if (!x.held) continue;
            if (i == me) my_active = active;
            active += 1;
            if (x.granted == 0) {
                if (i == me) my_index = claimants;
                claimants += 1;
            }
        }
        if (claimants == 0) return null;
        const ks = occupancy.splitLanes(claimants, free, codo);
        const raw_mine: u32 = if (my_index < ks.len) ks[my_index] else 0;
        const mine: u32 = capGrant(raw_mine, want);
        if (mine == 0) return null;
        s.slots[me].granted = mine;
        return .{ .slot = me, .granted = mine, .n_users = active, .user_index = my_active };
    }

    /// Toma lugar en la cola del switcher y espera hasta que haya seats para mi (cola como el prefill).
    /// Sin disponibilidad (free == 0) duerme y reintenta; si el cliente se fue (gone), sale con Cancelled.
    pub fn acquire(s: *Seats, srv: *Server, gone: Cancel, want: u32) error{Cancelled}!Lease {
        const io = srv.io;
        const codo: u32 = occupancy.k_codo_packer;
        while (true) {
            s.mutex.lockUncancelable(io);
            var slot: usize = 0;
            while (slot < capacity and s.slots[slot].held) slot += 1;
            if (slot < capacity) {
                s.slots[slot] = .{ .held = true, .granted = 0 };
                while (true) {
                    const parallel = seatsOf(srv);
                    const snap = srv.load.read();
                    const busy: u32 = if (snap.requests) |q| q.running + q.waiting else 0;
                    if (s.grantLocked(slot, parallel, busy, codo, want)) |lease| {
                        s.mutex.unlock(io);
                        return lease;
                    }
                    s.mutex.unlock(io);
                    if (gone.check()) {
                        s.mutex.lockUncancelable(io);
                        s.slots[slot] = .{};
                        s.mutex.unlock(io);
                        return error.Cancelled;
                    }
                    io.sleep(.fromMilliseconds(50), .awake) catch {};
                    s.mutex.lockUncancelable(io);
                }
            }
            s.mutex.unlock(io);
            if (gone.check()) return error.Cancelled;
            io.sleep(.fromMilliseconds(50), .awake) catch {};
        }
    }

    /// Re-balancea el lease de un job EN VUELO (entre olas, con el lease todavia vivo).
    /// - Si hay hermanos held (p.ej. uno esperando con granted == 0) reparte: mi granted baja a mi cuota.
    /// - Si otros terminaron y sobran seats, mi granted sube hasta `want` (0 = auto) y el codo.
    /// Nunca deja el job en 0 lanes (el que ya corre conserva al menos 1: si no, no avanza ni suelta).
    /// Devuelve el granted nuevo y actualiza tambien el lease del llamador.
    pub fn rebalance(s: *Seats, io: std.Io, lease: *Lease, parallel: u32, busy: u32, codo: u32, want: u32) u32 {
        s.mutex.lockUncancelable(io);
        defer s.mutex.unlock(io);
        const me = lease.slot;
        if (me >= capacity or !s.slots[me].held) return lease.granted;
        const mine_now = s.slots[me].granted;
        var held: u32 = 0;
        var committed: u32 = 0;
        var my_index: u32 = 0;
        for (s.slots, 0..) |x, i| {
            if (!x.held) continue;
            if (i == me) my_index = held;
            held += 1;
            committed += x.granted;
        }
        if (held == 0) return lease.granted;
        const ks = occupancy.splitLanes(held, parallel, codo);
        var fair: u32 = if (my_index < ks.len) ks[my_index] else 1;
        fair = capGrant(fair, want);
        if (fair == 0) fair = 1;
        const others: u32 = committed - mine_now;
        const occupied_others = @max(others, busy);
        const room: u32 = if (parallel > occupied_others) parallel - occupied_others else 0;
        var ng: u32 = @min(fair, @max(room, 1));
        if (ng == 0) ng = 1;
        if (ng > parallel) ng = parallel;
        s.slots[me].granted = ng;
        lease.granted = ng;
        return ng;
    }

    pub fn release(s: *Seats, io: std.Io, lease: Lease) void {
        s.mutex.lockUncancelable(io);
        s.slots[lease.slot] = .{};
        s.mutex.unlock(io);
    }
};

pub var seats: Seats = .{};

pub fn isRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, path) or std.mem.eql(u8, route, "/raidflash/complete");
}

pub fn isHealthRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, "/health.raidflash") or std.mem.eql(u8, route, "/v1/health/raidflash");
}

pub fn health(srv: *Server, conn: *Conn, a: Allocator) void {
    const o = json.newObject(a) catch return;
    o.put(a, "raidflash", .{ .bool = true }) catch return;
    o.put(a, "k_codo", json.intValue(a, occupancy.k_codo_packer) catch return) catch return;
    o.put(a, "parallel", json.intValue(a, seatsOf(srv)) catch return) catch return;
    o.put(a, "protocol", .{ .string = "lanes-occupancy-1.4.2" }) catch return;
    routes.sendValue(conn, a, 200, .{ .object = o });
}

pub fn post(srv: *Server, conn: *Conn, a: Allocator) void {
    var cx: Cx = .{ .a = a };
    const body = http_body.readJson(conn, &cx) catch {
        const err = openai.errorBody(a, &cx, "document") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    const out = run(srv, a, body, .{ .conn = conn }, &cx) catch |e| {
        if (e == error.Cancelled) return;
        if (e == error.OutOfMemory) cx.message = "out of memory";
        if (cx.message.len == 0) cx.message = "raidflash failed";
        const err = openai.errorBody(a, &cx, "document") catch return;
        return routes.sendValue(conn, a, cx.status(), openai.wrapError(a, err) catch return);
    };
    routes.sendValue(conn, a, 200, out);
}

// ======================================================================
// STREAM-1 (P1b v2): cross-lane inject / ForceHub.
// Cuando /complete corre con raid k>=3 y "sync":"force", un ForceHub reparte
// el digest de la lane que termina (su conclusion, 160 bytes) como tokens
// forzados en las colas de las demas lanes vivas (el engine las drena en
// forcedNext -> s.force). POST /v1/raidflash/inject permite a un cliente
// empujar tokens a una lane concreta de un job vivo (job_id que devuelve /complete).
// ======================================================================

pub const ForceStats = struct { digests_injected: usize = 0, tokens_forced: usize = 0 };

fn encodeServer(ctx: *anyopaque, a: Allocator, text: []const u8) ?[]u32 {
    const srv: *Server = @ptrCast(@alignCast(ctx));
    return srv.text.encode(a, text, false) catch null;
}

const ForceHub = struct {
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

    fn init(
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

    fn deinit(self: *ForceHub) void {
        for (self.queues) |*q| q.deinit();
        self.gpa.free(self.queues);
        self.gpa.free(self.done);
    }

    fn stats(self: *ForceHub) ForceStats {
        return .{
            .digests_injected = self.digests.load(.monotonic),
            .tokens_forced = self.tokens_forced.load(.monotonic),
        };
    }

    fn publish(self: *ForceHub, lane_idx: usize, text: []const u8) void {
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

    /// Group Think (turn-share): publica un trozo del texto EN CURSO de la lane a las
    /// demas vivas, sin marcarla terminada (la lane sigue decodificando y puede repetir).
    fn publishTurn(self: *ForceHub, lane_idx: usize, text: []const u8) void {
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

const LiveJobs = struct {
    mutex: std.Io.Mutex = .init,
    io: std.Io = undefined,
    gpa: Allocator = undefined,
    ready: bool = false,
    items: std.ArrayList(Item) = .empty,

    const Item = struct { job_id: u64, qs: []*inject_queue.InjectQueue };

    fn attach(self: *LiveJobs, io: std.Io, gpa: Allocator) void {
        if (self.ready) return;
        self.io = io;
        self.gpa = gpa;
        self.ready = true;
    }

    fn register(self: *LiveJobs, job_id: u64, queues: []inject_queue.InjectQueue) void {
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

    fn unregister(self: *LiveJobs, job_id: u64) void {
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

    fn push(self: *LiveJobs, job_id: u64, lane: usize, tokens: []const u32) error{ NotFound, Canceled }!usize {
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

var live_jobs: LiveJobs = .{};

pub fn isInjectRoute(route: []const u8) bool {
    return std.mem.eql(u8, route, "/v1/raidflash/inject") or std.mem.endsWith(u8, route, "/raidflash/inject");
}

fn jsonInjectOk(a: Allocator, job_id: u64, lane: i64, n: usize) !Value {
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

const LaneOut = struct {
    content: []const u8,
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    completion_tokens: usize = 0,
    // Speculative counters of this lane (reply.speculative): phases to say whether sisters draft.
    drafted: u32 = 0,
    accepted: u32 = 0,
    rounds: u32 = 0,
};

/// reply.speculative is an object with rounds/drafted/accepted (counters, may be absent on fakes).
fn specCount(v: Value, key: []const u8) u32 {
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

fn seatsOf(srv: *const Server) u32 {
    return if (srv.info.lanes > 0) srv.info.lanes else occupancy.default_parallel;
}

fn clampU32(n: i64, lo: u32, hi: u32) u32 {
    const top = if (hi < lo) lo else hi;
    if (n <= lo) return lo;
    if (n >= top) return top;
    return @intCast(n);
}

fn intOr(v: Value, key: []const u8, d: i64) i64 {
    if (v.get(key)) |x| if (x.int64()) |n| return n;
    return d;
}

fn pickStr(rf: Value, raw: Value, key: []const u8) ?[]const u8 {
    return rf.strField(key) orelse raw.strField(key);
}

fn prefixBytes(n: usize) u32 {
    return @intCast(@min(n, std.math.maxInt(u32)));
}

fn sectionsOf(a: Allocator, rf: Value, raw: Value) ![]const []const u8 {
    const src = rf.get("sections") orelse raw.get("sections") orelse return &.{};
    if (src != .array or src.array.len == 0) return &.{};
    const out = try a.alloc([]const u8, src.array.len);
    for (src.array, out, 0..) |item, *slot, i| {
        slot.* = if (item == .string) item.string else try std.fmt.allocPrint(a, "parte-{d}", .{i + 1});
    }
    return out;
}

const shared_pad: []const u8 = " RAIDFLASH shared-prefix pad.";

fn sisterSystem(a: Allocator, document: []const u8) ![]const u8 {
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

fn sisterPrompt(a: Allocator, i: u32, k: u32, section: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "<<{d}/{d} {s}>>\nSolo esta tira. End with FIN{d}.", .{ i + 1, k, section, i });
}

/// Cierra la frase si la lane quedo cortada (stripe o digests): recorta al ultimo final de frase
/// (. ! ? » o salto de linea). Asi el contenido no termina a media palabra.
fn closeSentence(s: []const u8) []const u8 {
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

fn stripFin(text: []const u8, i: u32) []const u8 {
    var body = std.mem.trim(u8, text, " \t\r\n");
    var buf: [16]u8 = undefined;
    const mark = std.fmt.bufPrint(&buf, "FIN{d}", .{i}) catch return body;
    if (std.mem.endsWith(u8, body, mark)) body = std.mem.trimEnd(u8, body[0 .. body.len - mark.len], " \t\r\n");
    return body;
}

/// Quita los bloques `<<...>>` (marcadores de tira o de digest ya consumidos) para que un
/// digest no re-emita los marcadores que trae el texto de la lane (anti-eco del turn-share).
fn stripMarkers(a: Allocator, s: []const u8) []const u8 {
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

fn utf8Floor(s: []const u8, cap: usize) []const u8 {
    if (s.len <= cap) return s;
    var i = cap;
    while (i > 0 and s[i] & 0xC0 == 0x80) i -= 1;
    return s[0..i];
}

/// The served model's prefill grid: prompt-cache states live at the request's
/// chunk starts (prefill_step). The raidflash system block (the shared document)
/// resumes in the sister lanes only when its token length is a multiple of the
/// grid: measured on DSV4.1 TP3 (prefill_step 16), the seeded state is kept and
/// the lanes resume at `system_len` when `system_len % 16 == 0`; otherwise the
/// store refuses the state at the cut and every lane re-prefills the document
/// (`cache=prompt_changed at=<cut>`).
const shared_grid: u32 = 16;
const pad_unit: []const u8 = " a"; // one token in the DSV4.1 tokenizer (measured)

/// The system message padded with `extra` (all other messages untouched).
fn padSystemContent(a: Allocator, msgs: Value, extra: []const u8) !Value {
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

/// `chat.prepare` with the system block padded until the shared cut lands on the
/// prefill grid: the seed and every lane get the same padded system text, so the
/// sisters resume the seed's shared prefix instead of re-prefilling it.
fn prepareAligned(srv: *Server, cx: *Cx, input: chat.Input, gone: Cancel) chat.Failure!chat.Prepared {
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

/// Group Think (turn-share): sink del engine que cada `every` tokens publica el
/// texto reciente de la lane a las hermanas vivas (ForceHub.publishTurn).
const TurnShare = struct {
    hub: *ForceHub,
    idx: usize,
    every: u32,
    srv: *Server,
    arena: Allocator,
    buf: std.ArrayList(u32) = .empty,

    fn call(_: *anyopaque, _: Value) error{Closed}!void {}

    fn tokens(ctx: *anyopaque, _: usize, ids: []const u32) error{Closed}!void {
        const self: *TurnShare = @ptrCast(@alignCast(ctx));
        self.buf.appendSlice(self.arena, ids) catch return error.Closed;
        if (self.buf.items.len < self.every) return;
        const txt = self.srv.text.decode(self.arena, self.buf.items) catch return;
        // si el trozo es un digest recibido (marcador <<i/n), no re-emitir (evita eco)
        if (std.mem.indexOf(u8, txt, "<<") == null) self.hub.publishTurn(self.idx, txt);
        self.buf.clearRetainingCapacity();
    }

    fn sink(self: *TurnShare) chat.Sink {
        return .{ .ctx = self, .call = call, .tokens = tokens };
    }
};

fn oneLane(srv: *Server, cx: *Cx, sys: ?[]const u8, text: []const u8, max_tokens: u32, thinking: bool, gone: Cancel, inject: ?*anyopaque, share: ?*TurnShare) error{ Refused, OutOfMemory, Failed, Cancelled }!LaneOut {
    const a = cx.a;
    const user = try json.newObject(a);
    try user.put(a, "role", .{ .string = "user" });
    try user.put(a, "content", .{ .string = text });
    var msgs: []Value = undefined;
    if (sys) |s| {
        const syso = try json.newObject(a);
        try syso.put(a, "role", .{ .string = "system" });
        try syso.put(a, "content", .{ .string = s });
        msgs = try a.alloc(Value, 2);
        msgs[0] = .{ .object = syso };
        msgs[1] = .{ .object = user };
    } else {
        msgs = try a.alloc(Value, 1);
        msgs[0] = .{ .object = user };
    }
    const fields = try json.newObject(a);
    try fields.put(a, "enable_thinking", .{ .bool = thinking });
    try fields.put(a, "draft", .{ .bool = true });
    const input: chat.Input = .{
        .messages = try messages.normalize(cx, .{ .array = msgs }, "system", srv.needs_user_after_tool),
        .max_tokens = @as(i64, max_tokens),
        .temperature = 0,
        .fields = .{ .object = fields },
        .own = true,
        .inject = inject,
    };
    const prepared = prepareAligned(srv, cx, input, gone) catch |e| {
        if (e == error.Cancelled) return error.Cancelled;
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return if (cx.message.len > 0) error.Refused else error.Failed;
    };
    var sink: ?chat.Sink = null;
    if (share) |ss| sink = ss.sink();
    const reply = chat.generate(srv, cx, prepared, sink, gone) catch |e| {
        if (e == error.Cancelled) return error.Cancelled;
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return if (cx.message.len > 0) error.Refused else error.Failed;
    };
    return .{
        .content = reply.content,
        .prompt_tokens = reply.prompt_tokens,
        .cached_tokens = reply.cached_tokens,
        .completion_tokens = reply.completion_tokens,
        .drafted = specCount(reply.speculative, "drafted"),
        .accepted = specCount(reply.speculative, "accepted"),
        .rounds = specCount(reply.speculative, "rounds"),
    };
}

const Worker = struct {
    srv: *Server,
    sys: []const u8,
    text: []const u8,
    max_tokens: u32,
    gone: Cancel,
    inject: ?*anyopaque = null,
    hub: ?*ForceHub = null,
    hub_idx: usize = 0,
    share_every: u32 = 0,
    out: ?LaneOut = null,
    err: bool = false,
    cancelled: bool = false,

    fn run(self: *Worker) void {
        var arena = std.heap.ArenaAllocator.init(self.srv.gpa);
        defer arena.deinit();
        var cx: Cx = .{ .a = arena.allocator() };
        var ts: TurnShare = undefined;
        var share_ptr: ?*TurnShare = null;
        if (self.hub) |h| {
            if (self.share_every > 0) {
                ts = .{ .hub = h, .idx = self.hub_idx, .every = self.share_every, .srv = self.srv, .arena = cx.a };
                share_ptr = &ts;
            }
        }
        const got = oneLane(self.srv, &cx, self.sys, self.text, self.max_tokens, false, self.gone, self.inject, share_ptr) catch |e| {
            self.cancelled = e == error.Cancelled;
            self.err = true;
            return;
        };
        if (self.hub) |h| h.publish(self.hub_idx, got.content);
        const c = self.srv.gpa.dupe(u8, got.content) catch {
            self.err = true;
            return;
        };
        self.out = .{
            .content = c,
            .prompt_tokens = got.prompt_tokens,
            .cached_tokens = got.cached_tokens,
            .completion_tokens = got.completion_tokens,
            .drafted = got.drafted,
            .accepted = got.accepted,
            .rounds = got.rounds,
        };
    }
};

/// sys and prompts stay on the request arena; workers join before that arena dies.
fn parallelLanes(srv: *Server, a: Allocator, sys: []const u8, prompts: []const []const u8, max_tokens: u32, gone: Cancel, job_id: u64, force: bool, force_stats: *ForceStats, share_every: u32) error{ OutOfMemory, Failed, Cancelled }![]LaneOut {
    const n = prompts.len;
    if (n == 0) return &.{};
    var hub_storage: ForceHub = undefined;
    var hub: ?*ForceHub = null;
    if ((force or share_every > 0) and n >= 2) {
        hub_storage = try ForceHub.init(srv.io, srv.gpa, n, encodeServer, @ptrCast(@alignCast(srv)));
        hub = &hub_storage;
        live_jobs.attach(srv.io, srv.gpa);
        live_jobs.register(job_id, hub_storage.queues);
    }
    defer if (hub) |h| {
        live_jobs.unregister(job_id);
        const st = h.stats();
        force_stats.digests_injected += st.digests_injected;
        force_stats.tokens_forced += st.tokens_forced;
        h.deinit();
    };
    const workers = try a.alloc(Worker, n);
    const threads = try a.alloc(std.Thread, n);
    var spawned: usize = 0;
    var joined = false;
    // Join BEFORE freeing: a worker still running writes w.out and its gpa copy.
    defer {
        if (!joined) for (threads[0..spawned]) |t| t.join();
        for (workers[0..spawned]) |w| {
            if (w.out) |o| srv.gpa.free(o.content);
        }
    }
    for (workers, threads, prompts, 0..) |*w, *th, prompt, wi| {
        w.* = .{
            .srv = srv,
            .sys = sys,
            .text = prompt,
            .max_tokens = max_tokens,
            .gone = gone,
            .inject = if (hub) |h| @ptrCast(&h.queues[wi]) else null,
            .hub = hub,
            .hub_idx = wi,
            .share_every = share_every,
        };
        th.* = std.Thread.spawn(.{ .stack_size = 8 << 20 }, Worker.run, .{w}) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.Failed;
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
        const content = try a.dupe(u8, got.content);
        srv.gpa.free(got.content);
        w.out = null;
        bag.appendAssumeCapacity(.{
            .content = content,
            .prompt_tokens = got.prompt_tokens,
            .cached_tokens = got.cached_tokens,
            .completion_tokens = got.completion_tokens,
            .drafted = got.drafted,
            .accepted = got.accepted,
            .rounds = got.rounds,
        });
    }
    if (cancelled == n) return error.Cancelled;
    if (bag.items.len != n) return error.Failed;
    return bag.items;
}

fn decideOf(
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

fn needsJudge(why: []const u8) bool {
    return std.mem.eql(u8, why, "raid_debug") or std.mem.eql(u8, why, "raid_cot_vote");
}

fn judgePrompt(a: Allocator, why: []const u8, sections: []const []const u8, lanes: []const LaneOut) ![]const u8 {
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

fn propagate(cx: *Cx, e: anyerror, msg: []const u8) error{ Refused, OutOfMemory, Failed, Cancelled } {
    return switch (e) {
        error.Cancelled => error.Cancelled,
        error.OutOfMemory => error.OutOfMemory,
        else => cx.refuse(msg),
    };
}

pub fn run(srv: *Server, a: Allocator, raw: Value, gone: Cancel, cx: *Cx) error{ Refused, OutOfMemory, Failed, Cancelled }!Value {
    const rf = raw.get("raidflash") orelse raw;
    const document = pickStr(rf, raw, "document") orelse "";
    if (document.len == 0) return cx.refuse("raidflash: document required");
    const kind = pickStr(rf, raw, "kind") orelse "files";
    const causal = json.truthyField(rf, "causal") or json.truthyField(raw, "causal");
    const vote_field = rf.get("vote") orelse raw.get("vote");
    const vote = if (vote_field) |v| v.truthy() else std.ascii.eqlIgnoreCase(kind, "cot");
    const stripe = clampU32(intOr(rf, "stripe_tokens", intOr(raw, "max_tokens", 256)), 1, stripe_cap);
    // nixl: TensorFold 1.4.2 no trae TFKV (tfkv.zig no existe). Antes se aceptaba en silencio;
    // ahora se rechaza explicito (400) para no prometer una capacidad que no existe.
    if (json.truthyField(rf, "nixl") or json.truthyField(raw, "nixl"))
        return cx.refuse("raidflash: nixl/TFKV is not available in TensorFold 1.4.2 (no tfkv.zig); remove nixl from the request");
    const k_ask = intOr(rf, "k", intOr(raw, "k", 0));
    const sections = try sectionsOf(a, rf, raw);
    // Switcher: cola + reparto justo. Espera hasta que haya seats libres (ledger: running+waiting de todos
    // los usuarios, chat incluido) y se queda con el share que le toca entre los claimants.
    // want: si el request pide k explicito, el switcher no le concede mas de k asientos (no acapara
    // todas las sillas libres y deja entrar a otro usuario en paralelo).
    const want: u32 = if (k_ask > 0) clampU32(k_ask, 1, occupancy.k_codo_packer) else 0;
    var lease = try seats.acquire(srv, gone, want);
    defer seats.release(srv.io, lease);
    const mine = lease.granted;
    const k_explicit: ?u32 = if (k_ask > 0) clampU32(k_ask, 1, mine) else null;
    var decision = decideOf(kind, sections, prefixBytes(document.len), stripe, causal, vote, mine, k_explicit, 1, 0);
    var live = sections;
    if (decision.raid and live.len < 2) {
        const n = @min(@max(decision.k, 2), occupancy.parteN.len);
        live = occupancy.parteN[0..n];
    }

    const t0 = clock.nowNs(srv.io);
    var seed: LaneOut = .{ .content = "" };
    var sisters: []LaneOut = &.{};
    var merged: []const u8 = "";
    var judged = false;
    var waves_run: u32 = 0;
    // STREAM-1: job_id estable (document ^ k ^ n_sec) para el hub de force y /v1/raidflash/inject.
    var job_id: u64 = std.hash.Wyhash.hash(0x72616964, document) ^ (@as(u64, decision.k) << 32) ^ @as(u64, live.len);
    if (intOr(rf, "job_id", 0) > 0) job_id = @intCast(intOr(rf, "job_id", 0));
    const sync_s = rf.strField("sync") orelse "";
    const want_force = decision.raid and decision.k >= 3 and std.ascii.eqlIgnoreCase(sync_s, "force");
    const want_wave = decision.raid and decision.k >= 2 and std.ascii.eqlIgnoreCase(sync_s, "wave");
    const share_every: u32 = @intCast(@max(@as(i64, 0), intOr(rf, "share_tokens", intOr(raw, "share_tokens", 0))));
    var force_stats: ForceStats = .{};
    if (!decision.raid) {
        const thinking = json.truthyField(rf, "thinking") or json.truthyField(raw, "enable_thinking");
        const lane = oneLane(srv, cx, null, document, stripe, thinking, gone, null, null) catch |e| return propagate(cx, e, "raidflash lane failed");
        sisters = try a.alloc(LaneOut, 1);
        sisters[0] = lane;
        merged = lane.content;
    } else {
        const sys = try sisterSystem(a, document);
        // DSV4.1 1.4.2: aquí NO hay NIXL/TFKV. El seed (una lane corta con el ENCARGO como
        // system) calienta el prefijo compartido — la sesión marca los cortes de
        // shared_prefixes — y las hermanas lo reanudan desde la cache de prompt.
        // skip_seed: no lanzar el seed (las hermanas pagan su propio prefill).
        // nixl: rechazado arriba (400) — 1.4.2 no trae TFKV. El campo del reporte queda en false.
        const skip_seed = json.truthyField(rf, "skip_seed") or json.truthyField(raw, "skip_seed");
        if (decision.seed_tokens > 0 and !skip_seed) {
            seed = oneLane(srv, cx, sys, "Prepara el ENCARGO. No escribas secciones.", decision.seed_tokens, false, gone, null, null) catch |e| return propagate(cx, e, "raidflash seed failed");
        }
        const n_sec: u32 = prefixBytes(live.len);
        var width = @max(decision.k, 1);
        var bag: std.ArrayList(LaneOut) = .empty;
        try bag.ensureTotalCapacity(a, n_sec);
        var digest: []const u8 = "";
        var offset: u32 = 0;
        while (offset < n_sec) {
            if (offset > 0) {                                 // entre olas: re-balance del lease vivo
                const snap2 = srv.load.read();
                const busy2: u32 = if (snap2.requests) |q| q.running + q.waiting else 0;
                width = seats.rebalance(srv.io, &lease, seatsOf(srv), busy2, occupancy.k_codo_packer, want);
                decision.k = width;                            // el reporte refleja la ola vigente
            }
            const end = @min(offset + width, n_sec);
            const chunk = live[offset..end];
            const prompts = try a.alloc([]const u8, chunk.len);
            for (prompts, chunk, 0..) |*slot, sec, i| {
                const base = try sisterPrompt(a, offset + @as(u32, @intCast(i)), n_sec, sec);
                slot.* = if (want_wave and digest.len > 0)
                    try std.fmt.allocPrint(a, "{s}\n\nSECCIONES YA ESCRITAS por otras lanes (no las repitas, no las contradigas; si citas cifras o terminos, coinciden con ellas):\n{s}", .{ base, digest })
                else
                    base;
            }
            const lane_batch = try parallelLanes(srv, a, sys, prompts, stripe, gone, job_id, want_force, &force_stats, share_every);
            try bag.appendSlice(a, lane_batch);
            if (want_wave) {
                var db: std.ArrayList(u8) = .empty;
                for (lane_batch, 0..) |la, i| {
                    const at = la.content;
                    if (at.len == 0) continue;
                    const title = live[offset + @as(u32, @intCast(i))];
                    try db.appendSlice(a, try std.fmt.allocPrint(a, "## {d}. {s}: {s}\n", .{ offset + @as(u32, @intCast(i)) + 1, title, utf8Floor(at, 220) }));
                }
                digest = db.items;
            }
            waves_run += 1;
            offset = end;
        }
        sisters = bag.items;
        var texts: std.ArrayList([]const u8) = .empty;
        try texts.ensureTotalCapacity(a, sisters.len);
        for (sisters, 0..) |s, i| texts.appendAssumeCapacity(closeSentence(stripMarkers(a, stripFin(s.content, @intCast(i)))));
        merged = try std.mem.join(a, "\n\n", texts.items);
        if (needsJudge(decision.why)) {
            const jp = try judgePrompt(a, decision.why, live, sisters);
            const judge = oneLane(srv, cx, sys, jp, stripe, false, gone, null, null) catch |e| return propagate(cx, e, "raidflash judge failed");
            seed.prompt_tokens += judge.prompt_tokens;
            seed.cached_tokens += judge.cached_tokens;
            seed.completion_tokens += judge.completion_tokens;
            merged = judge.content;
            judged = true;
        }
    }
    const skip_seed = json.truthyField(rf, "skip_seed") or json.truthyField(raw, "skip_seed");
    const nixl = json.truthyField(rf, "nixl") or json.truthyField(raw, "nixl");
    return finish(srv, a, raw, decision, kind, live, seed, sisters, merged, judged, t0, skip_seed, nixl, lease.n_users, lease.user_index, job_id, force_stats, waves_run);
}

fn finish(
    srv: *Server,
    a: Allocator,
    raw: Value,
    decision: occupancy.PackerDecision,
    kind: []const u8,
    live: []const []const u8,
    seed: LaneOut,
    sisters: []const LaneOut,
    merged: []const u8,
    judged: bool,
    t0: i96,
    skip_seed: bool,
    nixl: bool,
    n_users: u32,
    user_index: u32,
    job_id: u64,
    force_stats: ForceStats,
    waves_run: u32,
) Allocator.Error!Value {
    var prompt_tokens: usize = seed.prompt_tokens;
    var completion_tokens: usize = seed.completion_tokens;
    var cached_tokens: usize = seed.cached_tokens;
    var drafted: u32 = 0;
    var accepted: u32 = 0;
    var rounds: u32 = 0;
    for (sisters) |s| {
        prompt_tokens += s.prompt_tokens;
        completion_tokens += s.completion_tokens;
        cached_tokens += s.cached_tokens;
        drafted += s.drafted;
        accepted += s.accepted;
        rounds += s.rounds;
    }
    const wall_s = clock.seconds(@max(@as(i96, 1), clock.nowNs(srv.io) - t0));
    const agg: f64 = @as(f64, @floatFromInt(completion_tokens)) / wall_s;
    const waves = if (waves_run > 0) waves_run else occupancy.wavePlan(@max(prefixBytes(live.len), 1), @max(decision.k, 1)).waves;

    const usage = try json.newObject(a);
    try usage.put(a, "prompt_tokens", try json.intValue(a, prompt_tokens));
    try usage.put(a, "completion_tokens", try json.intValue(a, completion_tokens));
    try usage.put(a, "total_tokens", try json.intValue(a, prompt_tokens + completion_tokens));
    const details = try json.newObject(a);
    try details.put(a, "cached_tokens", try json.intValue(a, cached_tokens));
    try usage.put(a, "prompt_tokens_details", .{ .object = details });

    const msg = try json.newObject(a);
    try msg.put(a, "role", .{ .string = "assistant" });
    try msg.put(a, "content", .{ .string = merged });
    const choice = try json.newObject(a);
    try choice.put(a, "index", try json.intValue(a, 0));
    try choice.put(a, "message", .{ .object = msg });
    try choice.put(a, "finish_reason", .{ .string = "stop" });
    const choices = try a.alloc(Value, 1);
    choices[0] = .{ .object = choice };

    const block = try json.newObject(a);
    try block.put(a, "k", try json.intValue(a, decision.k));
    try block.put(a, "n_sections", try json.intValue(a, live.len));
    try block.put(a, "waves", try json.intValue(a, waves));
    try block.put(a, "job_id", try json.intValue(a, job_id));
    try block.put(a, "force_digests", try json.intValue(a, force_stats.digests_injected));
    try block.put(a, "force_tokens", try json.intValue(a, force_stats.tokens_forced));
    try block.put(a, "mode", .{ .string = if (decision.raid) "raid" else "vanilla" });
    try block.put(a, "why", .{ .string = decision.why });
    try block.put(a, "kind", .{ .string = kind });
    try block.put(a, "judged", .{ .bool = judged });
    try block.put(a, "packed", .{ .bool = decision.raid });
    try block.put(a, "skip_seed", .{ .bool = skip_seed });
    try block.put(a, "nixl", .{ .bool = nixl });
    try block.put(a, "n_users", try json.intValue(a, n_users));
    try block.put(a, "user_index", try json.intValue(a, user_index));
    try block.put(a, "agg_tok_s", .{ .float = agg });
    // Draft de las hermanas (suma de lanes): drafted/accepted/rounds del target por lane.
    try block.put(a, "drafted", try json.intValue(a, drafted));
    try block.put(a, "accepted", try json.intValue(a, accepted));
    try block.put(a, "rounds", try json.intValue(a, rounds));
    const lanes_arr = try a.alloc(Value, sisters.len);
    for (sisters, 0..) |s, i| {
        const lo = try json.newObject(a);
        try lo.put(a, "i", try json.intValue(a, i));
        try lo.put(a, "content", .{ .string = s.content });
        try lo.put(a, "prompt_tokens", try json.intValue(a, s.prompt_tokens));
        try lo.put(a, "cached_tokens", try json.intValue(a, s.cached_tokens));
        try lo.put(a, "completion_tokens", try json.intValue(a, s.completion_tokens));
        try lo.put(a, "drafted", try json.intValue(a, s.drafted));
        try lo.put(a, "accepted", try json.intValue(a, s.accepted));
        try lo.put(a, "rounds", try json.intValue(a, s.rounds));
        lanes_arr[i] = .{ .object = lo };
    }
    try block.put(a, "lanes", .{ .array = lanes_arr });

    const o = try json.newObject(a);
    try o.put(a, "id", .{ .string = "chatcmpl-rf-native" });
    try o.put(a, "object", .{ .string = "chat.completion" });
    try o.put(a, "created", try json.intValue(a, std.Io.Clock.real.now(srv.io).toSeconds()));
    try o.put(a, "model", .{ .string = openai.replyModel(srv, raw) });
    try o.put(a, "choices", .{ .array = choices });
    try o.put(a, "usage", .{ .object = usage });
    try o.put(a, "raidflash", .{ .object = block });
    return .{ .object = o };
}

fn encodeBytes(_: *anyopaque, a: Allocator, text: []const u8) ?[]u32 {
    const out = a.alloc(u32, text.len) catch return null;
    for (text, out) |c, *slot| slot.* = c;
    return out;
}

test "RAIDFLASH ForceHub: publish inyecta en vivas y salta las ya cerradas" {
    const a = std.testing.allocator;
    var dummy: u8 = 0;
    var hub = try ForceHub.init(std.testing.io, a, 3, encodeBytes, @ptrCast(&dummy));
    defer hub.deinit();

    hub.publish(0, "alpha");
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(hub.queues[1].hasPending());
    try std.testing.expect(hub.queues[2].hasPending());
    const st0 = hub.stats();
    try std.testing.expectEqual(@as(usize, 1), st0.digests_injected);
    try std.testing.expect(st0.tokens_forced > 0);

    var drained: std.ArrayList(u32) = .empty;
    defer drained.deinit(a);
    try std.testing.expect(hub.queues[1].drain(a, &drained));
    try std.testing.expect(std.mem.indexOf(u32, drained.items, &[_]u32{ 'a', 'l', 'p', 'h', 'a' }) != null);
    try std.testing.expect(hub.queues[2].drain(a, &drained));

    hub.publish(2, "beta");
    try std.testing.expect(hub.queues[1].hasPending());
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(!hub.queues[2].hasPending());

    hub.publish(1, "gamma");
    try std.testing.expect(!hub.queues[0].hasPending());
    try std.testing.expect(!hub.queues[2].hasPending());
    const st1 = hub.stats();
    try std.testing.expectEqual(@as(usize, 3), st1.digests_injected);
}

test "RAIDFLASH LiveJobs: push a lane viva, NotFound si el job ya no esta" {
    const a = std.testing.allocator;
    var live: LiveJobs = .{};
    live.attach(std.testing.io, a);
    defer live.items.deinit(a);
    const qs = try a.alloc(inject_queue.InjectQueue, 2);
    defer a.free(qs);
    for (qs) |*q| q.* = inject_queue.InjectQueue.init(std.testing.io, a);
    defer for (qs) |*q| q.deinit();

    live.register(42, qs);
    defer live.unregister(42);
    try std.testing.expectEqual(@as(usize, 2), try live.push(42, 1, &.{ 9, 8 }));
    try std.testing.expect(qs[1].hasPending());
    try std.testing.expect(!qs[0].hasPending());
    try std.testing.expectError(error.NotFound, live.push(99, 0, &.{1}));
    try std.testing.expectError(error.NotFound, live.push(42, 9, &.{1}));
    live.unregister(42);
    try std.testing.expectError(error.NotFound, live.push(42, 1, &.{1}));
}

test "RAIDFLASH isInjectRoute: complete no, inject si" {
    try std.testing.expect(isInjectRoute("/v1/raidflash/inject"));
    try std.testing.expect(isInjectRoute("/raidflash/inject"));
    try std.testing.expect(!isInjectRoute("/v1/raidflash/complete"));
    try std.testing.expect(!isInjectRoute("/v1/chat/completions"));
}

test "RAIDFLASH stripMarkers: quita bloques <<...>> y corta sin cierre (anti-eco)" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectEqualStrings("hola mundo", stripMarkers(a, "hola mundo"));
    try std.testing.expectEqualStrings("antes  despues", stripMarkers(a, "antes <<1/4 Sol>> despues"));
    try std.testing.expectEqualStrings("", stripMarkers(a, "<<2/4 todo el texto>>"));
    try std.testing.expectEqualStrings("dos ", stripMarkers(a, "dos <<3/4 sin cierre"));
}

test "RAIDFLASH capGrant: el switcher no concede mas asientos que los pedidos (multi-usuario)" {
    try std.testing.expectEqual(@as(u32, 4), capGrant(8, 4));   // pidio 4 de 8 libres -> 4 (deja 4 a otro)
    try std.testing.expectEqual(@as(u32, 8), capGrant(8, 0));   // sin tope explicito -> lo que reparte splitLanes
    try std.testing.expectEqual(@as(u32, 1), capGrant(1, 2));   // ya repartido < want -> no agranda
    try std.testing.expectEqual(@as(u32, 4), capGrant(occupancy.splitLanes(1, 8, 8)[0], 4));
}

test "RAIDFLASH closeSentence: cierra la frase cuando la lane queda cortada" {
    try std.testing.expectEqualStrings("Hola mundo.", closeSentence("Hola mundo."));
    try std.testing.expectEqualStrings("Fin", closeSentence("Fin"));
    try std.testing.expectEqualStrings("Esto es una frase.", closeSentence("Esto es una frase. Otra a medias por cor"));
    try std.testing.expectEqualStrings("linea uno", closeSentence("linea uno\nlinea dos"));
    try std.testing.expectEqualStrings("cita »", closeSentence("cita » resto cortado"));
}
