//! RAIDFLASH occupancy packer (TF 1.4.2/DSV4.1): in-engine lanes, chat k=1, inject queue, no tfkv; HTTP door only.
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
const lanes = @import("raidflash_lanes.zig");
const ForceStats = lanes.ForceStats;
const encodeServer = lanes.encodeServer;
const ForceHub = lanes.ForceHub;
const LiveJobs = lanes.LiveJobs;
const live_jobs = &lanes.live_jobs;
pub const isInjectRoute = lanes.isInjectRoute;
pub const postInject = lanes.postInject;
const LaneOut = lanes.LaneOut;
const specCount = lanes.specCount;
const Cancel = lanes.Cancel;
const seatsOf = lanes.seatsOf;
const clampU32 = lanes.clampU32;
const intOr = lanes.intOr;
const pickStr = lanes.pickStr;
const prefixBytes = lanes.prefixBytes;
const sectionsOf = lanes.sectionsOf;
const sisterSystem = lanes.sisterSystem;
const sisterPrompt = lanes.sisterPrompt;
const closeSentence = lanes.closeSentence;
const stripFin = lanes.stripFin;
const stripMarkers = lanes.stripMarkers;
const utf8Floor = lanes.utf8Floor;
const prepareAligned = lanes.prepareAligned;
const TurnShare = lanes.TurnShare;
const decideOf = lanes.decideOf;
const needsJudge = lanes.needsJudge;
const judgePrompt = lanes.judgePrompt;
const propagate = lanes.propagate;

pub const path = "/v1/raidflash/complete";
const stripe_cap: u32 = 8192;

/// Cap: a request asking for `want` lanes never takes more seats than it needs (want==0: no cap).
pub fn capGrant(mine: u32, want: u32) u32 {
    return if (want == 0) mine else @min(mine, want);
}

/// Switcher seats: fair split of engine lanes among /v1/raidflash/complete jobs; free = seats - max(granted, busy).
pub const Seats = struct {
    pub const capacity = 64;
    const Slot = struct { held: bool = false, granted: u32 = 0 };

    mutex: std.Io.Mutex = .init,
    slots: [capacity]Slot = @splat(.{}),

    pub const Lease = struct { slot: usize, granted: u32, n_users: u32, user_index: u32 };

    /// With the mutex held: split free seats among claimants (granted==0); null = `me` waits.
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

    /// Take a slot in the switcher queue and wait for seats (like prefill); gone -> Cancelled.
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

    /// Rebalance an in-flight lease between waves: shrink to my share if brothers wait, grow to `want` if free (min 1).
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

pub fn oneLane(srv: *Server, cx: *Cx, sys: ?[]const u8, text: []const u8, max_tokens: u32, thinking: bool, temperature: f64, gone: Cancel, inject: ?*anyopaque, share: ?*TurnShare) error{ Refused, OutOfMemory, Failed, Cancelled }!LaneOut {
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
    // resolveChoiceSampling lee temperature de fields (no del arg): sin esto el modo vote sale greedy.
    if (temperature > 0) try fields.put(a, "temperature", .{ .float = temperature });
    const input: chat.Input = .{
        .messages = try messages.normalize(cx, .{ .array = msgs }, "system", srv.needs_user_after_tool),
        .max_tokens = @as(i64, max_tokens),
        .temperature = temperature,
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
        .reasoning = reply.reasoning orelse "",
        .reasoning_tokens = reply.reasoning_tokens,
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
        const got = oneLane(self.srv, &cx, self.sys, self.text, self.max_tokens, false, 0, self.gone, self.inject, share_ptr) catch |e| {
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

pub fn run(srv: *Server, a: Allocator, raw: Value, gone: Cancel, cx: *Cx) error{ Refused, OutOfMemory, Failed, Cancelled }!Value {
    const rf = raw.get("raidflash") orelse raw;
    const document = pickStr(rf, raw, "document") orelse "";
    if (document.len == 0) return cx.refuse("raidflash: document required");
    const kind = pickStr(rf, raw, "kind") orelse "files";
    const causal = json.truthyField(rf, "causal") or json.truthyField(raw, "causal");
    const vote_field = rf.get("vote") orelse raw.get("vote");
    const vote = if (vote_field) |v| v.truthy() else std.ascii.eqlIgnoreCase(kind, "cot");
    const stripe = clampU32(intOr(rf, "stripe_tokens", intOr(raw, "max_tokens", 256)), 1, stripe_cap);
    // nixl: TensorFold 1.4.2 has no TFKV (tfkv.zig); reject explicit 400 instead of accepting it silently.
    if (json.truthyField(rf, "nixl") or json.truthyField(raw, "nixl"))
        return cx.refuse("raidflash: nixl/TFKV is not available in TensorFold 1.4.2 (no tfkv.zig); remove nixl from the request");
    const k_ask = intOr(rf, "k", intOr(raw, "k", 0));
    const sections = try sectionsOf(a, rf, raw);
    // Switcher: wait for free seats (ledger running+waiting) and take my share; explicit k caps seats so others fit.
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
        const lane = oneLane(srv, cx, null, document, stripe, thinking, 0, gone, null, null) catch |e| return propagate(cx, e, "raidflash lane failed");
        sisters = try a.alloc(LaneOut, 1);
        sisters[0] = lane;
        merged = lane.content;
    } else {
        const sys = try sisterSystem(a, document);
        // DSV4.1 1.4.2: no NIXL/TFKV. Seed warms the shared prefix; sisters resume it; skip_seed skips the seed.
        const skip_seed = json.truthyField(rf, "skip_seed") or json.truthyField(raw, "skip_seed");
        if (decision.seed_tokens > 0 and !skip_seed) {
            seed = oneLane(srv, cx, sys, "Prepara el ENCARGO. No escribas secciones.", decision.seed_tokens, false, 0, gone, null, null) catch |e| return propagate(cx, e, "raidflash seed failed");
        }
        const n_sec: u32 = prefixBytes(live.len);
        var width = @max(decision.k, 1);
        var bag: std.ArrayList(LaneOut) = .empty;
        try bag.ensureTotalCapacity(a, n_sec);
        var digest: []const u8 = "";
        var offset: u32 = 0;
        while (offset < n_sec) {
            if (offset > 0) { // entre olas: re-balance del lease vivo
                const snap2 = srv.load.read();
                const busy2: u32 = if (snap2.requests) |q| q.running + q.waiting else 0;
                width = seats.rebalance(srv.io, &lease, seatsOf(srv), busy2, occupancy.k_codo_packer, want);
                decision.k = width; // el reporte refleja la ola vigente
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
            const judge = oneLane(srv, cx, sys, jp, stripe, false, 0, gone, null, null) catch |e| return propagate(cx, e, "raidflash judge failed");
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

pub fn encodeBytes(_: *anyopaque, a: Allocator, text: []const u8) ?[]u32 {
    const out = a.alloc(u32, text.len) catch return null;
    for (text, out) |c, *slot| slot.* = c;
    return out;
}
