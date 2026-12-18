//! The server-side idle unload: after `--idle-unload` seconds idle, close the engine; the next request reloads it.
const std = @import("std");
const api = @import("engine_api");
const cli = @import("cli.zig");
const log = @import("log.zig");
const engines = @import("engines.zig");
const server_mod = @import("server.zig");
const wait_reason = @import("wait_reason.zig");
const admission = @import("model_switch_admission.zig");
const sleep_bridge = @import("sleep_wake_bridge.zig");

const Allocator = std.mem.Allocator;

/// How the manager opens and closes an engine; the same calls the process made at startup.
pub const Reopen = struct {
    ctx: *anyopaque,
    /// `engines.open`'s shape: the engine for `dir`/`model_type` with `args`, or null with `problem` set.
    open: *const fn (ctx: *anyopaque, a: Allocator, gpa: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli.Args, problem: *[]const u8) anyerror!?api.Opened,
    /// Closes the current process-owned engine once; retains its info scratch until replacement or teardown.
    close_held: *const fn (ctx: *anyopaque) void,
    /// Adopts `opened` and its scratch; close the engine before freeing the scratch.
    replace: *const fn (ctx: *anyopaque, opened: api.Opened, scratch: *std.heap.ArenaAllocator) void,
    /// Halts the current owner at the drain deadline; the manager calls this only while resident.
    halt_held: ?*const fn (ctx: *anyopaque, reason: []const u8) void = null,
};

/// The engine's lifetime: resident serves; unloading closes; unloaded waits; loading reopens; stopped ends the server.
pub const State = enum { resident, unloading, unloaded, loading, rolling_back, stopped };

/// Client disconnect probe polled during wake waits and before publishing a reloaded engine.
pub const WakeCancel = struct { ctx: *anyopaque, gone: *const fn (ctx: *anyopaque) bool };

/// The state `serve.run` keeps across unload/reload cycles; one mutex guards the engine's lifetime.
pub const Manager = struct {
    gpa: Allocator,
    io: std.Io,
    args: cli.Args,
    re: Reopen,
    /// The checkpoint folder and its model_type: startup's own, or the switch's buffers, which outlive the manager.
    dir: []const u8,
    model_type: []const u8,
    /// Seconds of idle past the last engine-using request before the engine closes; the timer re-arms forever.
    idle_s: i64,
    /// Guards `state`, `active`, the parked flag, the stub and every engine swap; the condition parks waiters.
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    state: State = .resident,
    /// Engine-using requests in flight (routes.post's count); the timer parks only at zero.
    active: u32 = 0,
    /// The manager's timer thread, waiting out idle windows forever until `stop`.
    thread: ?std.Thread = null,
    stopped: bool = false,
    /// One drain halt per resident cycle.
    halt_sent: bool = false,
    /// The parked stand-in the server holds while no engine is resident; destroyed at the reload's swap.
    stub: ?*Stub = null,
    /// True while the server's engine is the stub; the reload's swap clears it.
    parked: bool = false,
    /// The timer's last note of engine-using work, and the reload's re-arm, on the awake clock.
    last_activity_ns: i64 = 0,
    /// The server whose engine the manager swaps; set by `serve.run` before the timer's first window.
    srv: ?*server_mod.Server = null,
    /// The backend's per-domain ledger before the model loaded; null: no proof is required (the switch is off).
    baseline: ?api.Owned = null,
    /// The backend's process-owned ledger, read after a close; null when this backend keeps none.
    owned: ?*const fn () api.Owned = null,
    /// Whether the last park proved the backend ledger came back to `baseline`.
    park_ok: bool = false,
    /// A park left owned bytes behind: no later load or wake may proceed until an operator restarts.
    release_refused: bool = false,
    /// A switch owns the transition: no request and no timer park may move the state under it.
    switch_claim: bool = false,
    /// The documented persistent pools the model being closed may keep, per domain: a park's release rule allows them.
    persistent: api.Owned = .{},
    /// Allocates the parked stand-in; null allocates one (`--allow-switch` host tests make it fail).
    stub_make: ?StubMake = null,
    load_gen: u64 = 0,
    lifecycle: sleep_bridge.Bridge = .{},

    /// A request starts engine work: raises `active` and refreshes the idle deadline; the route's `end` must follow.
    pub fn begin(m: *Manager) void {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        if (m.state == .unloading and !m.parked and !m.switch_claim) {
            m.state = .resident;
            m.lifecycle.onUnloadCancelled();
        }
        m.active += 1;
        m.lifecycle.onRequestBegin();
        m.last_activity_ns = now(m.io);
    }

    /// The request ended, any outcome: drops `active` and restarts the idle window.
    pub fn end(m: *Manager) void {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        m.active -= 1;
        m.lifecycle.onRequestEnd();
        m.last_activity_ns = now(m.io);
        m.cond.broadcast(m.io);
    }

    /// Returns the live sleep/wake lifecycle health and invariant snapshot.
    pub fn lifecycleHealth(m: *Manager) sleep_bridge.HealthStatus {
        return m.lifecycle.lockedHealth(&m.mutex, m.io);
    }

    /// Returns cumulative sleep/wake transition counters.
    pub fn lifecycleStats(m: *Manager) sleep_bridge.LifecycleStats {
        return m.lifecycle.lockedStats(&m.mutex, m.io);
    }

    /// Whether the server's engine is the parked stub; this check alone does not lease the engine.
    pub fn isParked(m: *Manager) bool {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        return m.parked;
    }

    /// The resident engine's status read under the manager's lock, so the park cannot close it mid-read; parked: stub.
    pub fn readStatus(m: *Manager, srv: *server_mod.Server, out: *api.Status, stream_tokens: []u32) void {
        _ = m.readStatusParked(srv, out, stream_tokens);
    }

    /// `readStatus`, and whether the stub answered it: its zero counts describe no engine, even while it closes.
    pub fn readStatusParked(m: *Manager, srv: *server_mod.Server, out: *api.Status, stream_tokens: []u32) bool {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        if (m.parked) {
            out.* = .{ .healthy = false }; // the parked stub's answer, no closed-engine read
            return true;
        }
        srv.engine.status(out, stream_tokens);
        return false;
    }

    /// The resident engine's memory read under the manager's lock; parked: null (the stub holds no weights).
    pub fn readMemory(m: *Manager, srv: *server_mod.Server, reset_peak: bool) ?api.Memory {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        if (m.parked) return null;
        return srv.engine.memory(reset_peak);
    }

    /// Copies the inventory while unload is excluded; a parked engine cannot attest a loaded world.
    pub fn readBenchmark(m: *Manager, srv: *server_mod.Server, a: std.mem.Allocator) !api.Benchmark {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        if (m.parked) return .{};
        return api.Benchmark.copy(a, srv.info);
    }

    /// The resident engine's info under the manager's lock; the reload swaps `srv.info` under the same lock.
    pub fn readInfo(m: *Manager, srv: *server_mod.Server) api.Info {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        return srv.info;
    }
};

fn now(io: std.Io) i64 {
    return @intCast(std.Io.Clock.awake.now(io).toNanoseconds());
}

fn nowMs(io: std.Io) u64 {
    const ns = now(io);
    return if (ns <= 0) 0 else @intCast(@divTrunc(ns, std.time.ns_per_ms));
}

/// Starts the idle timer for `args.idle_unload` seconds; null and 0 keep the manager off.
pub fn start(gpa: Allocator, io: std.Io, args: cli.Args, re: Reopen, dir: []const u8, model_type: []const u8, srv: ?*server_mod.Server, baseline: ?api.Owned, owned: ?*const fn () api.Owned, stub_make: ?StubMake) ?*Manager {
    if (args.idle_unload <= 0 or srv == null) return null;
    const m = gpa.create(Manager) catch return null;
    m.* = .{ .gpa = gpa, .io = io, .args = args, .re = re, .dir = dir, .model_type = model_type, .idle_s = args.idle_unload, .last_activity_ns = now(io), .srv = srv, .baseline = baseline, .owned = owned, .stub_make = stub_make, .lifecycle = sleep_bridge.Bridge.init(gpa, .{}) };
    m.lifecycle.attachDefaultSpillGuard(gpa);
    m.thread = std.Thread.spawn(.{}, timer, .{m}) catch {
        m.lifecycle.deinit();
        gpa.destroy(m);
        return null;
    };
    return m;
}

pub const Startup = enum { disabled, enabled, no_reopen, out_of_memory };

/// Sets up the manager without owning the caller's serving scope; the caller must defer `stopServer`.
pub fn startServer(srv: *server_mod.Server, args: cli.Args, re: ?Reopen, dir: []const u8, model_type: []const u8, baseline: ?api.Owned, owned: ?*const fn () api.Owned, stub_make: ?StubMake) Startup {
    if (args.idle_unload <= 0) return .disabled;
    const reopen = re orelse return .no_reopen;
    srv.idle_manager = start(srv.gpa, srv.io, args, reopen, dir, model_type, srv, baseline, owned, stub_make);
    return if (srv.idle_manager != null) .enabled else .out_of_memory;
}

/// The idle timer: re-arms after every activity; parks when a whole window passed with no request.
fn timer(m: *Manager) void {
    while (true) {
        m.mutex.lockUncancelable(m.io);
        while (!m.stopped and (m.state != .resident or m.active > 0))
            m.cond.waitUncancelable(m.io, &m.mutex);
        if (m.stopped) return m.mutex.unlock(m.io);
        // `idle_s` is seconds: nanoseconds, clamped so a huge setting cannot overflow the window math
        const window_ns = std.math.mul(i64, m.idle_s, std.time.ns_per_s) catch std.math.maxInt(i64);
        while (!m.stopped and m.state == .resident and m.active == 0) {
            const elapsed = now(m.io) -% m.last_activity_ns;
            if (elapsed >= window_ns) break;
            m.mutex.unlock(m.io);
            std.Io.sleep(m.io, .fromMilliseconds(@intCast(@min(window_ns - elapsed, 100))), .awake) catch {};
            m.mutex.lockUncancelable(m.io);
        }
        if (m.stopped) return m.mutex.unlock(m.io);
        if (m.active > 0 or m.state != .resident or now(m.io) -% m.last_activity_ns < window_ns) {
            m.mutex.unlock(m.io);
            continue; // work arrived or a reload runs: `end` re-arms the deadline and wakes this loop
        }
        m.state = .unloading;
        m.lifecycle.onUnloadStart(false);
        m.mutex.unlock(m.io);
        park(m);
    }
}

/// Closes the startup engine and swaps the stand-in in; the timer and `closeForSwitch` are its callers.
fn park(m: *Manager) void {
    m.mutex.lockUncancelable(m.io);
    const srv = m.srv orelse {
        m.cond.broadcast(m.io); // no waiter is left on a transition that cannot start
        return m.mutex.unlock(m.io);
    };
    if (m.state != .unloading) {
        m.cond.broadcast(m.io);
        return m.mutex.unlock(m.io); // a request began: it wins, the window restarts
    }
    if (m.stub == null) {
        const stub = if (m.stub_make) |f| f(m, srv.info) else blk: {
            const held = m.gpa.create(Stub) catch break :blk null;
            held.* = .{ .gpa = m.gpa, .info = srv.info };
            break :blk held;
        };
        const made = stub orelse {
            m.state = .resident; // out of memory: stay resident and try the next window
            m.lifecycle.onUnloadCancelled();
            m.park_ok = false;
            m.mutex.unlock(m.io);
            m.cond.broadcast(m.io);
            log.line("idle unload: out of memory; the engine stays resident", .{});
            return;
        };
        m.stub = made;
        m.parked = true;
    }
    srv.load.detach(false); // the resident engine stops writing before it closes; unknown, not parked, until closed
    srv.engine = m.stub.?.engine();
    srv.stopKeepalive(); // each resident cycle owns a fresh ticker; it must stop before this engine closes
    const allowance = m.persistent;
    const park_dir, const park_mt = .{ m.dir, m.model_type };
    m.mutex.unlock(m.io);
    m.lifecycle.captureServerMemo(&m.mutex, m.io, srv, park_dir, park_mt);
    m.re.close_held(m.re.ctx); // the weights leave here, outside the lock: the reload opens with them gone
    const after = if (m.owned) |read| read() else api.Owned{};
    m.mutex.lockUncancelable(m.io);
    // the same rule a switch uses: the ledger returns to its baseline, keeping only the plan's documented pools
    m.park_ok = if (m.baseline) |b| (if (m.owned != null) admission.releaseProven(b, after, allowance) else false) else true;
    // a switch's close reports its failure through the switch (503 + readings), never by bricking the manager
    if (m.park_ok) m.release_refused = false else if (!m.switch_claim) m.release_refused = true;
    if (m.state == .unloading) {
        m.state = .unloaded;
        m.lifecycle.onUnloadComplete(m.park_ok, m.switch_claim);
        srv.load.markParked(); // a request can reload from here, so a shaper may send its wake from here
    }
    m.mutex.unlock(m.io);
    m.cond.broadcast(m.io);
    if (m.park_ok) log.line("idle unload: the engine is closed; the next request reloads it", .{}) else log.line("idle unload: the engine is closed, but the backend ledger did not return to its pre-load reading", .{});
}

/// Allocates the manager's parked stand-in; a test makes it fail to prove a park is never assumed.
pub const StubMake = *const fn (m: *Manager, info: api.Info) ?*Stub;

/// A caller's own check of a reopened engine before it publishes (`--allow-switch`'s VERIFYING).
pub const Verify = struct { ctx: *anyopaque, check: *const fn (ctx: *anyopaque, opened: api.Opened) bool };

/// What a switch's close found: the engine it owned is gone, nothing was resident, or the park could not proceed.
pub const CloseResult = enum { closed, nothing_resident, stay_resident };

/// Closes the resident engine for a switch; `persistent`: the pools the candidate's plan lets its close keep.
pub fn closeForSwitch(m: *Manager, persistent: api.Owned) CloseResult {
    m.mutex.lockUncancelable(m.io);
    while (m.state == .unloading or m.state == .rolling_back) m.cond.waitUncancelable(m.io, &m.mutex);
    // nothing resident (an earlier park closed it), or the manager is loading/stopped: no engine for this switch
    if (m.parked or m.state != .resident) {
        m.mutex.unlock(m.io);
        return .nothing_resident;
    }
    m.switch_claim = true;
    m.state = .unloading;
    m.lifecycle.onUnloadStart(true);
    m.persistent = persistent;
    m.mutex.unlock(m.io);
    park(m);
    m.mutex.lockUncancelable(m.io);
    m.switch_claim = false;
    m.persistent = .{}; // the timer's own parks prove the served model against its own plan (`notePersistent`)
    const closed = m.parked;
    m.mutex.unlock(m.io);
    m.cond.broadcast(m.io);
    return if (closed) .closed else .stay_resident;
}

/// The model now served documents `bytes` of persistent pools: its own later parks may keep them charged.
pub fn notePersistent(m: *Manager, bytes: api.Owned) void {
    m.mutex.lockUncancelable(m.io);
    defer m.mutex.unlock(m.io);
    m.persistent = bytes;
}

/// Whether no engine is resident, waiting out a close under way: true means `close_held` returned and bytes are back.
pub fn parkedSettled(m: *Manager) bool {
    m.mutex.lockUncancelable(m.io);
    defer m.mutex.unlock(m.io);
    while (m.state == .unloading or m.state == .rolling_back) m.cond.waitUncancelable(m.io, &m.mutex);
    return m.parked;
}

/// Whether the last park proved the release; the switch's close rule for an engine the timer closed earlier.
pub fn parkProven(m: *Manager) bool {
    m.mutex.lockUncancelable(m.io);
    defer m.mutex.unlock(m.io);
    return m.park_ok;
}

/// What a reload did: this call opened its candidate, an earlier one published, or nothing was parked.
pub const ReloadOutcome = enum { opened, already_resident, not_parked };

/// A request's reload: the parked request drives the reopen; every fallible step runs before the engine publishes.
pub fn reload(m: *Manager, srv: *server_mod.Server, reply: Allocator, problem_out: *[]const u8) error{ OutOfMemory, ReloadFailed, EngineOpenFailed }!void {
    var outcome: ReloadOutcome = .opened;
    return reloadAt(m, srv, reply, m.dir, m.model_type, problem_out, null, &outcome);
}

/// `reload` for another checkpoint too; `outcome` says whether THIS call opened its candidate or found one published.
pub fn reloadAt(m: *Manager, srv: *server_mod.Server, reply: Allocator, dir: []const u8, model_type: []const u8, problem_out: *[]const u8, verify: ?Verify, outcome: *ReloadOutcome) error{ OutOfMemory, ReloadFailed, EngineOpenFailed }!void {
    return reloadAtWithCancel(m, srv, reply, dir, model_type, problem_out, verify, outcome, null);
}
/// `reloadAt` wired to an optional client-disconnect probe so disconnected wake waiters trigger rollback.
pub fn reloadAtWithCancel(m: *Manager, srv: *server_mod.Server, reply: Allocator, dir: []const u8, model_type: []const u8, problem_out: *[]const u8, verify: ?Verify, outcome: *ReloadOutcome, cancel: ?WakeCancel) error{ OutOfMemory, ReloadFailed, EngineOpenFailed }!void {
    m.mutex.lockUncancelable(m.io);
    var joined_waiter: ?u64 = null;
    while (m.state == .loading or m.state == .rolling_back) {
        if (joined_waiter == null and m.state == .loading) joined_waiter = m.lifecycle.onWakeJoin();
        if (cancel) |c| {
            if (c.gone(c.ctx)) {
                if (joined_waiter) |wid| _ = m.lifecycle.onWakeDisconnect(wid);
                m.mutex.unlock(m.io);
                outcome.* = .not_parked;
                problem_out.* = "client disconnected while waiting for wake";
                return error.ReloadFailed;
            }
            m.cond.waitTimeout(m.io, &m.mutex, .{ .duration = .{ .raw = .fromMilliseconds(10), .clock = .awake } }) catch {};
        } else m.cond.waitUncancelable(m.io, &m.mutex);
        if (m.state == .resident) {
            m.mutex.unlock(m.io);
            outcome.* = .already_resident; // a concurrent reload won, its engine is not this caller's candidate
            return;
        }
        if (m.state == .unloaded) break; // the winner failed or rolled back cleanly: this request retries
    }
    if (m.release_refused) {
        m.mutex.unlock(m.io);
        outcome.* = .not_parked;
        problem_out.* = "the parked model's memory was not proven released: restart the server before it reloads";
        return error.ReloadFailed;
    }
    if (m.state == .resident or m.switch_claim) {
        m.mutex.unlock(m.io);
        outcome.* = .already_resident; // a switch owns the transition, or an engine already serves
        return;
    }
    if (m.state != .unloaded) {
        problem_out.* = wait_reason.unloading_problem;
        m.mutex.unlock(m.io);
        outcome.* = .not_parked;
        return error.ReloadFailed; // the route returns the retry reason with Retry-After
    }
    const my_client_id = m.lifecycle.onWakeBegin(nowMs(m.io)) catch |err| {
        m.mutex.unlock(m.io);
        return err;
    };
    m.load_gen = if (m.load_gen +% 1 == 0) 1 else m.load_gen +% 1;
    const my_gen = m.load_gen;
    m.state = .loading;
    m.mutex.unlock(m.io); // `parked` stays true: the server's engine is the stub until the swap below publishes
    errdefer {
        m.mutex.lockUncancelable(m.io);
        if (m.state == .loading and m.load_gen == my_gen) {
            m.state = .unloaded; // still parked: the next request retries the reload
            m.lifecycle.onWakeFailed();
        }
        m.mutex.unlock(m.io);
        m.cond.broadcast(m.io);
    }
    const scratch = try m.gpa.create(std.heap.ArenaAllocator);
    scratch.* = .init(m.gpa);
    errdefer @import("idle_unload_closer.zig").destroyScratch(scratch);
    var problem: []const u8 = "";
    const opened = (m.re.open(m.re.ctx, scratch.allocator(), m.gpa, m.io, dir, model_type, m.args, &problem) catch {
        problem_out.* = try reply.dupe(u8, problem);
        return error.EngineOpenFailed;
    }) orelse {
        problem_out.* = try std.fmt.allocPrint(reply, "the engine could not reload ({s}); send the request again", .{problem});
        return error.ReloadFailed;
    };
    var attached = true;
    if (srv.recall) |record| if (!opened.engine.attachRecall(record)) { // the startup engine drafts from the record; so must this one
        opened.close(opened.ctx);
        attached = false;
    };
    if (!attached) {
        problem_out.* = "the reopened engine does not draft from the recall record; send the request again";
        return error.ReloadFailed;
    }
    if (verify) |v| if (!v.check(v.ctx, opened)) { // the caller's own check, before anything publishes
        opened.close(opened.ctx);
        problem_out.* = "the reopened engine did not verify";
        return error.ReloadFailed;
    };
    var info = opened.engine.info();
    info.thinking_switch = srv.info.thinking_switch; // the chat template's facts, read once at start-up, not the engine's
    info.thinking_applicable = srv.info.thinking_applicable;
    var keepalive: ?*api.keepalive.Keepalive = null;
    if (srv.config.keep_warm_s > 0) if (opened.engine.keepaliveTarget()) |target| {
        keepalive = api.keepalive.Keepalive.start(m.gpa, m.io, target, @as(i64, srv.config.keep_warm_s) * std.time.ns_per_s) catch |e| blk: {
            log.line("idle keepalive off: {s}", .{@errorName(e)});
            break :blk null;
        };
    };
    m.mutex.lockUncancelable(m.io);
    if (m.state == .stopped) { // the server stopped while the weights loaded: close the candidate at once
        m.lifecycle.onWakeFailed();
        m.mutex.unlock(m.io);
        if (keepalive) |k| k.stop();
        opened.close(opened.ctx);
        return error.ReloadFailed;
    }
    if (cancel) |c| {
        if (c.gone(c.ctx)) _ = m.lifecycle.onWakeDisconnect(my_client_id);
    }
    if (m.lifecycle.onWakeComplete(nowMs(m.io)) == .rolled_back) {
        m.state = .rolling_back;
        m.mutex.unlock(m.io);
        if (keepalive) |k| k.stop();
        opened.close(opened.ctx);
        m.mutex.lockUncancelable(m.io);
        if (m.state == .rolling_back and m.load_gen == my_gen) m.state = .unloaded;
        m.mutex.unlock(m.io);
        m.cond.broadcast(m.io);
        problem_out.* = "wake rolled back after waiting clients disconnected";
        return error.ReloadFailed;
    }
    const old_stub = m.stub;
    m.stub = null;
    m.parked = false; // the swap publishes the resident engine: the stub reads end here
    m.state = .resident;
    m.halt_sent = false;
    m.last_activity_ns = now(m.io);
    m.dir = dir; // the parked reload and the timer reopen this checkpoint from now on
    m.model_type = model_type;
    m.park_ok = false; // a resident engine: the next close must prove its release again
    srv.engine = opened.engine;
    srv.info = info;
    if (srv.witness) |w| w.bump(info); // the new engine's facts and epoch publish under one lock; its hashing starts
    srv.load.attach(opened.engine); // only the engine that serves publishes: a failed candidate never attached
    srv.keepalive = keepalive;
    m.re.replace(m.re.ctx, opened, scratch); // shutdown closes this engine, not the long-gone startup one
    outcome.* = .opened; // this call's own candidate is the engine now serving
    m.mutex.unlock(m.io);
    m.cond.broadcast(m.io);
    m.lifecycle.restoreServerMemo(&m.mutex, m.io, srv, info, dir, model_type);
    if (old_stub) |s| m.gpa.destroy(s);
    log.line("idle reload: the model is resident again", .{});
}

/// A request's wake: reloads the parked server; the only error is OutOfMemory, a failure returns its reason.
pub fn wakeReload(m: *Manager, srv: *server_mod.Server, reply: Allocator) error{OutOfMemory}![]const u8 {
    return wakeReloadWithCancel(m, srv, reply, null);
}
/// `wakeReload` wired to a live client-disconnect check (HTTP socket or custom hook).
pub fn wakeReloadWithCancel(m: *Manager, srv: *server_mod.Server, reply: Allocator, cancel: ?WakeCancel) error{OutOfMemory}![]const u8 {
    var problem: []const u8 = "";
    var outcome: ReloadOutcome = .opened;
    reloadAtWithCancel(m, srv, reply, m.dir, m.model_type, &problem, null, &outcome, cancel) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (problem.len == 0) problem = "the engine could not reload; send the request again";
        log.line("idle reload failed: {s}", .{problem});
        return problem;
    };
    return "";
}

/// The drain waits for a transition, then halts only the resident current owner under its lifetime lock.
pub fn haltHeld(m: *Manager, reason: []const u8) void {
    m.mutex.lockUncancelable(m.io);
    defer m.mutex.unlock(m.io);
    while (m.state == .loading or m.state == .unloading or m.state == .rolling_back)
        m.cond.waitUncancelable(m.io, &m.mutex);
    if (m.state != .resident or m.parked or m.halt_sent) return;
    if (m.re.halt_held) |halt| {
        m.halt_sent = true;
        halt(m.re.ctx, reason);
    }
}

/// Stops and joins only the timer; the parked stub remains valid until all server readers end.
pub fn stopTimer(m: *Manager) void {
    m.mutex.lockUncancelable(m.io);
    m.stopped = true;
    m.cond.broadcast(m.io);
    m.mutex.unlock(m.io);
    if (m.thread) |thread| thread.join();
    m.thread = null;
}

/// Stops the timer and frees the manager after the caller has joined every request and reload user.
pub fn stop(m: *Manager) void {
    stopTimer(m);
    m.mutex.lockUncancelable(m.io);
    m.state = .stopped;
    m.cond.broadcast(m.io);
    var stub: ?*Stub = null;
    if (m.stub) |s| { // a still-parked server's stub dies here; its engine holds no weights
        m.stub = null;
        stub = s;
    }
    m.mutex.unlock(m.io);
    if (m.thread) |t| t.join();
    if (stub) |s| m.gpa.destroy(s);
    m.lifecycle.deinit();
    m.gpa.destroy(m);
}

/// Ends the manager's serving scope and removes the published pointer before freeing it.
pub fn stopServer(srv: *server_mod.Server) void {
    const m = srv.idle_manager orelse return;
    srv.idle_manager = null;
    stop(m);
}

/// The parked stand-in: refuses every submit, reports the server unavailable, holds no weights.
pub const Stub = struct {
    gpa: Allocator,
    info: api.Info,

    pub fn engine(s: *Stub) api.Engine {
        return .{ .ctx = s, .vtable = &.{
            .info = infoFn,
            .submit = submitFn,
            .cancel = cancelFn,
            .status = statusFn,
            .memory = memoryFn,
        } };
    }

    fn infoFn(ctx: *anyopaque) api.Info {
        return @as(*Stub, @ptrCast(@alignCast(ctx))).info;
    }

    fn submitFn(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed; // the chat path turns this into "the engine is unavailable; retry after it restarts"
    }

    fn cancelFn(_: *anyopaque, _: api.Id) void {}

    fn statusFn(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{ .healthy = false }; // /health 503 and the dashboard's unavailable state while parked
    }

    fn memoryFn(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// A stand-in for a server whose engine a caller closes outside the timer (a model switch), holding no weights.
pub fn standIn(gpa: Allocator, info: api.Info) ?*Stub {
    const stub = gpa.create(Stub) catch return null;
    stub.* = .{ .gpa = gpa, .info = info };
    return stub;
}

/// Frees a stand-in once the new engine has published (it holds no weights).
pub fn destroyStandIn(gpa: Allocator, stub: *Stub) void {
    gpa.destroy(stub);
}

test {
    _ = @import("idle_unload_cases.zig");
    _ = @import("idle_unload_carry_test.zig");
    _ = @import("idle_unload_deadline_test.zig");
    _ = @import("idle_unload_policy.zig");
    _ = @import("idle_unload_review_test.zig");
    _ = @import("idle_unload_switch_test.zig");
}
