//! The server-side idle unload: after `--idle-unload` seconds idle, close the engine; the next request reloads it.
const std = @import("std");
const api = @import("engine_api");
const cli = @import("cli.zig");
const log = @import("log.zig");
const engines = @import("engines.zig");
const server_mod = @import("server.zig");
const wait_reason = @import("wait_reason.zig");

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
pub const State = enum { resident, unloading, unloaded, loading, stopped };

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

    /// A request starts engine work: raises `active` and refreshes the idle deadline; the route's `end` must follow.
    pub fn begin(m: *Manager) void {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        if (m.state == .unloading and !m.parked) m.state = .resident;
        m.active += 1;
        m.last_activity_ns = now(m.io);
    }

    /// The request ended, any outcome: drops `active` and restarts the idle window.
    pub fn end(m: *Manager) void {
        m.mutex.lockUncancelable(m.io);
        defer m.mutex.unlock(m.io);
        m.active -= 1;
        m.last_activity_ns = now(m.io);
        m.cond.broadcast(m.io);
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

/// Starts the idle timer for `args.idle_unload` seconds; null and 0 keep the manager off.
pub fn start(gpa: Allocator, io: std.Io, args: cli.Args, re: Reopen, dir: []const u8, model_type: []const u8, srv: ?*server_mod.Server) ?*Manager {
    if (args.idle_unload <= 0 or srv == null) return null;
    const m = gpa.create(Manager) catch return null;
    m.* = .{ .gpa = gpa, .io = io, .args = args, .re = re, .dir = dir, .model_type = model_type, .idle_s = args.idle_unload, .last_activity_ns = now(io), .srv = srv };
    m.thread = std.Thread.spawn(.{}, timer, .{m}) catch {
        gpa.destroy(m);
        return null;
    };
    return m;
}

pub const Startup = enum { disabled, enabled, no_reopen, out_of_memory };

/// Sets up the manager without owning the caller's serving scope; the caller must defer `stopServer`.
pub fn startServer(srv: *server_mod.Server, args: cli.Args, re: ?Reopen, dir: []const u8, model_type: []const u8) Startup {
    if (args.idle_unload <= 0) return .disabled;
    const reopen = re orelse return .no_reopen;
    srv.idle_manager = start(srv.gpa, srv.io, args, reopen, dir, model_type, srv);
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
        m.mutex.unlock(m.io);
        park(m);
    }
}

/// Closes the startup engine and swaps the stand-in in; the timer thread is the only caller.
fn park(m: *Manager) void {
    m.mutex.lockUncancelable(m.io);
    const srv = m.srv orelse return m.mutex.unlock(m.io);
    if (m.state != .unloading) return m.mutex.unlock(m.io); // a request began: it wins, the window restarts
    if (m.stub == null) {
        const stub = m.gpa.create(Stub) catch {
            m.state = .resident; // out of memory: stay resident and try the next window
            m.mutex.unlock(m.io);
            log.line("idle unload: out of memory; the engine stays resident", .{});
            return;
        };
        stub.* = .{ .gpa = m.gpa, .info = srv.info };
        m.stub = stub;
        m.parked = true;
    }
    srv.load.detach(false); // the resident engine stops writing before it closes; unknown, not parked, until closed
    srv.engine = m.stub.?.engine();
    srv.stopKeepalive(); // each resident cycle owns a fresh ticker; it must stop before this engine closes
    m.mutex.unlock(m.io);
    m.re.close_held(m.re.ctx); // the weights leave here, outside the lock: the reload opens with them gone
    m.mutex.lockUncancelable(m.io);
    if (m.state == .unloading) {
        m.state = .unloaded;
        srv.load.markParked(); // a request can reload from here, so a shaper may send its wake from here
    }
    m.mutex.unlock(m.io);
    m.cond.broadcast(m.io);
    log.line("idle unload: the engine is closed; the next request reloads it", .{});
}

/// A caller's own check of a reopened engine before it publishes (`--allow-switch`'s VERIFYING).
pub const Verify = struct { ctx: *anyopaque, check: *const fn (ctx: *anyopaque, opened: api.Opened) bool };

/// Parks the engine now on the timer's path for a caller that holds the server; true: it closed a resident one.
pub fn parkNow(m: *Manager) bool {
    m.mutex.lockUncancelable(m.io);
    if (m.state != .resident or m.parked) {
        m.mutex.unlock(m.io);
        return false;
    }
    m.state = .unloading;
    m.mutex.unlock(m.io);
    park(m);
    return true;
}

/// A request's reload: the parked request drives the reopen; every fallible step runs before the engine publishes.
pub fn reload(m: *Manager, srv: *server_mod.Server, reply: Allocator, problem_out: *[]const u8) error{ OutOfMemory, ReloadFailed, EngineOpenFailed }!void {
    return reloadAt(m, srv, reply, m.dir, m.model_type, problem_out, null);
}

/// `reload` for another checkpoint too, with the caller's verify; on success `dir` and `model_type` are the manager's.
pub fn reloadAt(m: *Manager, srv: *server_mod.Server, reply: Allocator, dir: []const u8, model_type: []const u8, problem_out: *[]const u8, verify: ?Verify) error{ OutOfMemory, ReloadFailed, EngineOpenFailed }!void {
    m.mutex.lockUncancelable(m.io);
    while (m.state == .loading) {
        m.cond.waitUncancelable(m.io, &m.mutex); // one reload at a time: the others wait for publish or failure
        if (m.state == .resident) return m.mutex.unlock(m.io); // a concurrent reload won: serve with its engine
        if (m.state == .unloaded) break; // the winner failed: this request retries the reload
    }
    if (m.state == .resident) return m.mutex.unlock(m.io);
    if (m.state != .unloaded) {
        problem_out.* = wait_reason.unloading_problem;
        m.mutex.unlock(m.io);
        return error.ReloadFailed; // the route returns the retry reason with Retry-After
    }
    m.state = .loading;
    m.mutex.unlock(m.io); // `parked` stays true: the server's engine is the stub until the swap below publishes
    errdefer {
        m.mutex.lockUncancelable(m.io);
        if (m.state == .loading) m.state = .unloaded; // still parked: the next request retries the reload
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
        m.mutex.unlock(m.io);
        if (keepalive) |k| k.stop();
        opened.close(opened.ctx);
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
    srv.engine = opened.engine;
    srv.info = info;
    if (srv.witness) |w| w.bump(info); // the new engine's facts and epoch publish under one lock; its hashing starts
    srv.load.attach(opened.engine); // only the engine that serves publishes: a failed candidate never attached
    srv.keepalive = keepalive;
    m.re.replace(m.re.ctx, opened, scratch); // shutdown closes this engine, not the long-gone startup one
    m.mutex.unlock(m.io);
    m.cond.broadcast(m.io);
    if (old_stub) |s| m.gpa.destroy(s);
    log.line("idle reload: the model is resident again", .{});
}

/// A request's wake: reloads the parked server; the only error is OutOfMemory, a failure returns its reason.
pub fn wakeReload(m: *Manager, srv: *server_mod.Server, reply: Allocator) error{OutOfMemory}![]const u8 {
    var problem: []const u8 = "";
    reload(m, srv, reply, &problem) catch |e| {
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
    while (m.state == .loading or m.state == .unloading)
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
}
