//! `POST /v1/switch` (#4816): swap this server's checkpoint on demand with `--allow-switch`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const routes = @import("routes.zig");
const cli_args = @import("cli_args.zig");
const idle_unload = @import("idle_unload.zig");
const admission = @import("model_switch_admission.zig");
const switch_text = @import("model_switch_text.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const stage_mod = @import("model_switch_stage.zig");
const plan_cache = @import("model_switch_plan_cache.zig");
const auth_scope = @import("auth_scope.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
const cancel_ids = @import("cancel_ids.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = "/v1/switch";

/// The steps a switch passes through; the last one stays until the next accepted call.
pub const State = enum(u8) {
    /// the server answers with the model it serves
    ready,
    /// in-flight replies finish; new inference is refused with 503 engine_switching
    draining,
    /// the outgoing engine is closed on the idle-unload close path
    unloading,
    /// the candidate's checkpoint opens
    loading,
    /// the opened engine is checked before anything publishes
    verifying,
    /// a step failed closed; `problem` says which, and a later call may retry
    switch_failed,
};

/// The default drain window a switch waits for in-flight replies before it gives up without touching the engine.
pub const default_drain_s: u64 = 120;
/// The ceiling `TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S` enforces at startup; `settle` never waits past it.
pub const max_drain_s: u64 = 600;
pub const max_model_bytes: usize = 4096;

/// A sequence's own readings, published with its outcome and kept across a retry.
pub const Readings = struct {
    /// What /memory reported for the outgoing model before its close.
    baseline_bytes: u64 = 0,
    /// What the backend's ledger says came back on the device domain across the close.
    released_bytes: u64 = 0,
    /// The close's release is proven, or there was nothing resident to release.
    release_ok: bool = false,
    /// The sequence already closed its resident engine: a retry has nothing left to close.
    engine_closed: bool = false,
    /// The backend ledger just before the close: the released bytes are measured against it.
    pre_owned: api.Owned = .{},
    /// The baselines have been captured for this sequence.
    started: bool = false,
};

/// The switch's state and readings; null means `--allow-switch` is off and every byte stays main's.
pub const Switch = struct {
    state: std.atomic.Value(State) = .init(.ready),
    /// One accepted call at a time: a second one gets 409 while it stands.
    busy: std.atomic.Value(bool) = .init(false),
    /// Guards `srv.engine`'s lifetime and the metadata published with it: writers hold it, status reads take it.
    mutex: std.Io.Mutex = .init,
    /// The served generation; immutable once published, replaced only together with the engine it describes.
    gen: ?*Generation = null,
    /// Every generation this process published, newest first, all freed at shutdown: a link, so publishing cannot fail.
    gens: ?*Generation = null,
    /// The startup text's identity: the server's text never changes, so later candidates are compared with it.
    live: switch_text.Identity = .{},
    /// --chat-template was given: the template is that file, not the checkpoint's.
    template_fixed: bool = false,
    /// The targets `--allow-switch NAME_OR_DIR` named at startup (repeatable): a switch goes nowhere else.
    targets: []const []const u8 = &.{},
    /// The target the operator started from (`args.model`: a path or a cached repo id), trimmed: always allowed.
    startup_model: []const u8 = "",
    /// The folder that target resolved to at startup: always allowed too, so A -> B -> A needs no extra flag.
    startup_dir: []const u8 = "",
    args: cli_args.Args = .{},
    re: idle_unload.Reopen,
    /// The backend's own per-domain ledger before the model loaded: the release rule's durable baseline.
    owned_baseline: ?api.Owned = null,
    /// The backend planner (native, typed); null: this build has none and a switch refuses.
    plan_make: ?*const fn (a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = null,
    /// The backend's process-owned ledger, per domain; null: no release evidence and a switch refuses.
    owned: ?*const fn () api.Owned = null,
    released_open: ?*const fn (a: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, args: cli_args.Args) anyerror!api.Open = null,
    /// The candidate plan of the sequence under way: its documented persistent pools are the release rule's allowance.
    plan: ?api.Plan = null,
    /// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S, read once at startup.
    drain_s: u64 = default_drain_s,
    /// A failed drain's cooldown: no switch is accepted until this instant (0: none).
    cooldown_until_ns: std.atomic.Value(i64) = .init(0),
    /// The planner's last answer per candidate folder and folder stamp, bounded to a few entries.
    cache: plan_cache.Cache = .{},
    readings: Readings = .{},
    /// The last failed step's words; empty while ready.
    problem: []const u8 = "",
    /// A build's family limit: true when this binary serves `model_type` (`engines.servesFamily`).
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    /// The stand-in maker; null allocates one. A test can make it fail to prove A is never relabeled.
    stand_in_make: ?*const fn (*Server) ?*idle_unload.Stub = null,
    /// The states this switch passed through, oldest first: the host tests read the sequence.
    history: [8]State = .{ .ready, .ready, .ready, .ready, .ready, .ready, .ready, .ready },
    history_len: usize = 0,
    /// The stand-in the server holds while the engine is closed and no idle-unload manager owns one.
    stand_in: ?*idle_unload.Stub = null,
    /// The last failure's words live here: a request arena and a candidate's scratch both die before it.
    problem_buf: [1024]u8 = undefined,
};

fn setState(sw: *Switch, s: State) void {
    sw.state.store(s, .seq_cst);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
}

/// Copies `text` into the switch's own buffer: the words outlive the request arena and the candidate scratch.
pub fn setProblem(sw: *Switch, text: []const u8) void {
    const n = utf8Cut(text, sw.problem_buf.len);
    @memcpy(sw.problem_buf[0..n], text[0..n]);
    sw.problem = sw.problem_buf[0..n];
}

/// The byte length of `text` after cutting to `max`, backed up past a multi-byte sequence that would split.
pub fn utf8Cut(text: []const u8, max: usize) usize {
    var n = @min(text.len, max);
    while (n > 0 and n < text.len and (text[n] & 0xC0) == 0x80) n -= 1;
    return n;
}

/// `text` as one log line: control characters, quotes and backslashes escaped, capped so a caller cannot flood it.
pub fn escapeLog(a: Allocator, text: []const u8) []const u8 {
    const cap = 512;
    var out: std.ArrayList(u8) = .empty;
    var truncated = false;
    for (text) |ch| {
        if (out.items.len >= cap) {
            truncated = true;
            break;
        }
        switch (ch) {
            '\n' => out.appendSlice(a, "\\n") catch return "<unprintable>",
            '\r' => out.appendSlice(a, "\\r") catch return "<unprintable>",
            '\t' => out.appendSlice(a, "\\t") catch return "<unprintable>",
            '"', '\\' => {
                out.append(a, '\\') catch return "<unprintable>";
                out.append(a, ch) catch return "<unprintable>";
            },
            0...8, 11, 12, 14...0x1f, 0x7f => {
                var buf: [4]u8 = undefined;
                out.appendSlice(a, std.fmt.bufPrint(&buf, "\\x{x:0>2}", .{ch}) catch return "<unprintable>") catch return "<unprintable>";
            },
            else => out.append(a, ch) catch return "<unprintable>",
        }
    }
    if (truncated) out.appendSlice(a, "...") catch {};
    return out.items;
}

/// Ends the attempt with `text` as its standing problem, published under the switch's lock.
fn failState(srv: *Server, sw: *Switch, s: State, text: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    setProblem(sw, text);
    setState(sw, s);
}

/// Whether the server is between models: the gate refuses inference, and status reads skip the engine.
pub fn switching(sw: *const Switch) bool {
    return sw.state.load(.seq_cst) != .ready;
}

/// What an unlisted target is refused with: one refusal for every case, so it is never a filesystem oracle.
pub const not_allowed = "this server switches only to the targets its operator named with --allow-switch at startup (the startup model is always one); no model was loaded or probed";

/// Whether `target` may be switched to: the startup target's spelling, its resolved folder, or an operator target.
pub fn allows(sw: *const Switch, target: []const u8) bool {
    // the served name (`--name`, a folder's basename) is never consulted: it is not a way into hub.resolve
    if (sw.startup_model.len > 0 and std.mem.eql(u8, target, sw.startup_model)) return true;
    if (sw.startup_dir.len > 0 and std.mem.eql(u8, target, sw.startup_dir)) return true;
    return listed(sw, target);
}

/// Whether the operator named `target` itself with `--allow-switch`.
pub fn listed(sw: *const Switch, target: []const u8) bool {
    for (sw.targets) |allowed| if (std.mem.eql(u8, target, allowed)) return true;
    return false;
}

/// Whether a resolved folder is a newer snapshot of the startup spelling that the operator never named.
pub fn snapshotMoved(sw: *const Switch, model: []const u8, resolved: []const u8) bool {
    if (sw.startup_dir.len == 0 or samePath(resolved, sw.startup_dir)) return false;
    return !listed(sw, model) and !listed(sw, resolved);
}

/// Two spellings of one folder: a trailing separator is the only difference the resolve keeps.
fn samePath(x: []const u8, y: []const u8) bool {
    return std.mem.eql(u8, std.mem.trimEnd(u8, x, "/\\"), std.mem.trimEnd(u8, y, "/\\"));
}

/// Takes the engine lock for a status read; true: a switch holds it, so skip the engine and its metadata.
pub fn lockRead(srv: *Server) bool {
    const sw = srv.switch_state orelse return false;
    sw.mutex.lockUncancelable(srv.io);
    return switching(sw);
}

/// Releases `lockRead`'s lock.
pub fn unlockRead(srv: *Server) void {
    if (srv.switch_state) |sw| sw.mutex.unlock(srv.io);
}

/// The compact object every reply carries, one shape for the route, /health and /v1/load; the caller holds `sw.mutex`.
pub fn object(a: Allocator, sw: *const Switch) !json.Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "model_switch" });
    try o.put(a, "state", .{ .string = @tagName(sw.state.load(.acquire)) });
    try o.put(a, "model", .{ .string = if (sw.gen) |g| g.name else "" });
    try o.put(a, "baseline_bytes", try json.intValue(a, sw.readings.baseline_bytes));
    try o.put(a, "released_bytes", try json.intValue(a, sw.readings.released_bytes));
    // the words live in the switch's own buffer, which a later attempt overwrites: the reply keeps its own copy
    if (sw.problem.len > 0) try o.put(a, "problem", .{ .string = try a.dupe(u8, sw.problem) });
    return .{ .object = o };
}

/// The ids this server serves while READY, and none during a switch; the caller holds the lock.
pub fn modelIds(sw: *const Switch) []const []const u8 {
    if (switching(sw)) return &.{};
    const g = sw.gen orelse return &.{};
    return g.idsOf();
}

/// The one bounded gauge: the state the switch is in, as its label, always 1.
pub fn renderMetric(w: *std.Io.Writer, sw: *const Switch) !void {
    try w.writeAll("# HELP tensorfold:model_switch_state The model switch's state, as its label; always 1.\n");
    try w.writeAll("# TYPE tensorfold:model_switch_state gauge\n");
    try w.print("tensorfold:model_switch_state{{state=\"{s}\"}} 1\n", .{@tagName(sw.state.load(.acquire))});
}

fn errorBody(a: Allocator, message: []const u8, kind: []const u8, code: []const u8) !json.Value {
    return routes.errorValue(a, message, kind, code);
}

fn fail(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "server_error", name) catch return routes.sendOom(conn));
}

fn failRequest(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "invalid_request_error", name) catch return routes.sendOom(conn));
}

pub const ExecTiming = struct { stage_ms: u64 = 0, drain_ms: u64 = 0, unload_ms: u64 = 0, load_ms: u64 = 0, commit_ms: u64 = 0, total_ms: u64 = 0 };
pub const ExecError = struct { status: u16, name: []const u8, message: []const u8, unloaded: bool = false };
pub const ExecResult = union(enum) { ok: struct { timing: ExecTiming, reply: ?json.Value }, err: ExecError };

fn nsToMs(delta_ns: i128) u64 {
    return if (delta_ns <= 0) 0 else @intCast(@divTrunc(delta_ns, std.time.ns_per_ms));
}

/// Runs the shared switch sequence with cooldown, drain, release proof, open, verify, and commit.
pub fn execute(srv: *Server, sw: *Switch, a: Allocator, model: []const u8, build_reply: bool, before_load: ?*const fn (*Server) void) ExecResult {
    if (srv.draining.load(.seq_cst)) return .{ .err = .{ .status = 503, .name = "server_restarting", .message = "the server is stopping: no switch starts now" } };
    const now_ns: i64 = @intCast(std.Io.Clock.awake.now(srv.io).toNanoseconds());
    const cooling = sw.cooldown_until_ns.load(.acquire);
    if (now_ns < cooling) {
        const left_s: u64 = @intCast(@divTrunc(cooling - now_ns, std.time.ns_per_s) + 1);
        const msg = std.fmt.allocPrint(a, "a switch failed to drain this server a moment ago: no switch starts for another {d} s, and the current model keeps serving", .{left_s}) catch "a switch failed to drain this server a moment ago: no switch starts yet";
        return .{ .err = .{ .status = 429, .name = "switch_cooldown", .message = msg } };
    }
    log.line("switch: requested target {s}", .{escapeLog(a, model)});
    if (sw.busy.swap(true, .acq_rel)) return .{ .err = .{ .status = 409, .name = "concurrent_switch", .message = "a model switch is already in progress" } };
    defer sw.busy.store(false, .release);

    const t_req0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    var stage = stage_mod.Stage.init(srv.gpa);
    defer stage.deinit();
    if (stage_mod.candidate(srv, sw, &stage, a, model)) |why| return .{ .err = .{ .status = why.code, .name = why.name, .message = a.dupe(u8, why.message) catch "model switch refused" } };
    const t_stage = std.Io.Clock.awake.now(srv.io).toNanoseconds();

    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = makeStandIn(srv, sw);
        if (sw.stand_in == null) return .{ .err = .{ .status = 500, .name = "out_of_memory", .message = "out of memory: the switch did not start" } };
    }
    if (!sw.readings.started) sw.history_len = 0;
    const t_drain0 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .draining);
    if (!drainInFlight(srv, sw).clear) {
        const cooldown_ns = @as(i64, @intCast(sw.drain_s)) * std.time.ns_per_s;
        sw.cooldown_until_ns.store(@intCast(std.Io.Clock.awake.now(srv.io).toNanoseconds() + cooldown_ns), .release);
        resetAttempt(srv, sw);
        log.line("switch: refused (switch_drain_timeout): cooling down for {d} s", .{sw.drain_s});
        return .{ .err = .{ .status = 503, .name = "switch_drain_timeout", .message = "the drain deadline passed with a reply still in progress: the engine keeps serving, and no switch starts again until the cooldown ends" } };
    }
    const t_drain1 = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    if (srv.draining.load(.seq_cst)) return .{ .err = recordFailure(a, srv, sw, .switch_failed, "the server stopped during the switch: the candidate was not loaded", "server_restarting", false) };

    beginReadings(sw, srv);
    setState(sw, .unloading);
    if (!closeOutgoing(srv, sw)) {
        resetAttempt(srv, sw);
        log.line("switch: refused (model_not_closed): the outgoing engine could not be closed", .{});
        return .{ .err = .{ .status = 503, .name = "model_not_closed", .message = "the outgoing engine could not be closed: the current model keeps serving" } };
    }
    if (!proveRelease(srv, sw)) {
        return .{ .err = recordFailure(a, srv, sw, .switch_failed, "the outgoing model's memory did not return to the pre-load baseline: nothing loads until a fresh close is proven", "model_memory_not_released", true) };
    }
    const t_unload = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    setState(sw, .loading);
    if (before_load) |f| f(srv);
    var opened_why: []const u8 = "";
    _ = openCandidate(srv, sw, &stage, a, &opened_why) catch |e| {
        failState(srv, sw, .switch_failed, if (opened_why.len > 0) opened_why else "the candidate could not be opened");
        log.line("switch: SWITCH_FAILED ({s})", .{escapeLog(a, sw.problem)});
        return .{ .err = .{ .status = 503, .name = if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed", .message = sw.problem, .unloaded = true } };
    };
    const t_load = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    const reply = commit(srv, sw, &stage, a, build_reply);
    const t_commit = std.Io.Clock.awake.now(srv.io).toNanoseconds();
    return .{ .ok = .{ .reply = reply, .timing = .{ .stage_ms = nsToMs(t_stage - t_req0), .drain_ms = nsToMs(t_drain1 - t_drain0), .unload_ms = nsToMs(t_unload - t_drain1), .load_ms = nsToMs(t_load - t_unload), .commit_ms = nsToMs(t_commit - t_load), .total_ms = nsToMs(t_commit - t_req0) } } };
}

fn recordFailure(a: Allocator, srv: *Server, sw: *Switch, s: State, text: []const u8, name: []const u8, unloaded: bool) ExecError {
    failState(srv, sw, s, text);
    log.line("switch: refused ({s}): {s}", .{ name, escapeLog(a, sw.problem) });
    return .{ .status = 503, .name = name, .message = sw.problem, .unloaded = unloaded };
}

/// POST /v1/switch: `{"model": "NAME"}`, an admin/full key or a loopback caller, answered with the switch object.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sw = srv.switch_state orelse return;
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (keyed) {
        if (!auth_scope.maySwitch(conn.key_scopes)) return auth_scope_reply.deny(conn, false, .route);
    } else if (!cancel_ids.allowed(false, conn)) {
        return fail(conn, a, 403, "without API keys, only a direct loopback caller may switch the model", "loopback_only");
    }
    if (srv.draining.load(.seq_cst)) return fail(conn, a, 503, "the server is stopping: no switch starts now", "server_restarting");
    if (srv.switch_sched != null) return fail(conn, a, 409, "the SiOQ-Switch scheduler manages model switches on this server", "scheduler_active");
    const model: []const u8 = switch (requestModel(a, raw)) {
        .bad => |why| return failRequest(conn, a, 400, why, "invalid_request"),
        .ok => |m| m,
    };
    switch (execute(srv, sw, a, model, true, null)) {
        .ok => |ok| {
            log.line("switch: serving {s} from {s}", .{ escapeLog(a, sw.gen.?.name), escapeLog(a, sw.gen.?.dir) });
            routes.sendValue(conn, a, 200, ok.reply orelse return);
        },
        .err => |e| if (e.status == 400) failRequest(conn, a, e.status, e.message, e.name) else fail(conn, a, e.status, e.message, e.name),
    }
}

/// A refusal that leaves A serving keeps nothing of the attempt: the next call captures fresh readings.
fn resetAttempt(srv: *Server, sw: *Switch) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings = .{};
    sw.plan = null;
    setProblem(sw, "");
    setState(sw, .ready);
}

const Wanted = union(enum) { ok: []const u8, bad: []const u8 };

/// The request's `{"model": "NAME"}`; the words to refuse it with, else the name.
fn requestModel(a: Allocator, raw: []const u8) Wanted {
    if (raw.len == 0) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const parsed = json.parse(a, raw) catch return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const v = switch (parsed) {
        .ok => |x| x,
        .err => |message| return .{ .bad = message },
    };
    if (v != .object) return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    const m = v.get("model") orelse return .{ .bad = "the body must be {\"model\": \"NAME\"}" };
    if (m != .string) return .{ .bad = "model must be a string" };
    if (m.string.len == 0) return .{ .bad = "model must name a checkpoint folder or a cached repo id" };
    if (m.string.len > max_model_bytes) return .{ .bad = "model must be at most 4096 bytes" };
    return .{ .ok = m.string };
}

/// The drain's outcome: clear is false when a reply outlived the deadline, and the engine was left untouched.
const Drain = struct { clear: bool };

fn drainInFlight(srv: *Server, sw: *Switch) Drain {
    const io = srv.io;
    const deadline = @as(i96, @intCast(sw.drain_s)) * std.time.ns_per_s + std.Io.Clock.awake.now(io).toNanoseconds();
    while (inFlight(srv) > 0 and std.Io.Clock.awake.now(io).toNanoseconds() < deadline)
        std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
    const idle = inFlight(srv) == 0;
    if (!idle) log.line("switch: drain deadline with {d} reply(s) in progress: the engine keeps serving and no switch starts", .{inFlight(srv)});
    return .{ .clear = idle };
}

fn inFlight(srv: *Server) u32 {
    return srv.generating.load(.seq_cst);
}
fn deviceBytes(srv: *Server) u64 {
    const m = readMemory(srv) orelse return 0;
    return m.active +| m.cache;
}
fn readMemory(srv: *Server) ?api.Memory {
    return if (srv.idle_manager) |m| m.readMemory(srv, false) else srv.engine.memory(false);
}
fn residentGone(srv: *Server) bool {
    return if (srv.idle_manager) |m| idle_unload.parkedSettled(m) else false;
}
fn makeStandIn(srv: *Server, sw: *Switch) ?*idle_unload.Stub {
    return if (sw.stand_in_make) |f| f(srv) else idle_unload.standIn(srv.gpa, srv.info);
}

/// Captures the sequence's durable readings before its first close; a retry keeps them.
fn beginReadings(sw: *Switch, srv: *Server) void {
    if (sw.readings.started) return;
    // a close the timer already started finishes first: nothing below is read until `close_held` returned
    const gone = residentGone(srv);
    const baseline = deviceBytes(srv);
    const pre_owned = if (sw.owned) |read| read() else api.Owned{};
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (sw.readings.started) return;
    sw.readings.started = true;
    sw.readings.baseline_bytes = baseline;
    sw.readings.pre_owned = pre_owned;
    sw.readings.released_bytes = 0;
    sw.readings.engine_closed = gone;
    sw.readings.release_ok = false; // proven against the backend ledger after this close
    sw.problem = "";
}

/// Closes the outgoing engine; false: A still serves. The teardown runs with the switch's lock released.
fn closeOutgoing(srv: *Server, sw: *Switch) bool {
    sw.mutex.lockUncancelable(srv.io);
    const done = sw.readings.engine_closed;
    sw.mutex.unlock(srv.io);
    if (done) return true;
    srv.stopKeepalive();
    var closed = false;
    if (srv.idle_manager) |m| {
        const allowance = if (sw.plan) |p| p.persistent else api.Owned{};
        closed = switch (idle_unload.closeForSwitch(m, allowance)) {
            .closed, .nothing_resident => true,
            .stay_resident => false,
        };
    } else {
        srv.load.detach(false);
        srv.load.markParked();
        if (sw.stand_in) |stub| srv.engine = stub.engine();
        sw.re.close_held(sw.re.ctx);
        closed = true;
    }
    sw.mutex.lockUncancelable(srv.io);
    sw.readings.engine_closed = closed;
    sw.mutex.unlock(srv.io);
    return closed;
}

/// The release rule reads the backend ledger again on every attempt: a retry after a failed open needs a fresh proof.
fn proveRelease(srv: *Server, sw: *Switch) bool {
    const baseline = sw.owned_baseline orelse return false; // no pre-load ledger: the release cannot be proven
    const read = sw.owned orelse return false; // this backend keeps no ledger: no release evidence
    const persistent = if (sw.plan) |p| p.persistent else api.Owned{};
    const now = read();
    const proven = admission.releaseProven(baseline, now, persistent);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings.release_ok = proven;
    if (proven) sw.readings.released_bytes = sw.readings.pre_owned.device -| now.device;
    return proven;
}

/// Opens and verifies the candidate; its error carries only borrow-free words because the scratch dies here.
fn openCandidate(srv: *Server, sw: *Switch, stage: *stage_mod.Stage, a: Allocator, why: *[]const u8) !?api.Opened {
    const g = stage.gen.?;
    var vc: VerifyCtx = .{ .sw = sw, .gpa = srv.gpa, .io = srv.io, .text = stage.text, .dir = g.dir, .model_type = g.model_type };
    if (srv.idle_manager) |m| {
        var outcome: idle_unload.ReloadOutcome = .opened;
        idle_unload.reloadAt(m, srv, a, g.dir, g.model_type, why, .{ .ctx = @ptrCast(&vc), .check = verify }, &outcome) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EngineOpenFailed => return error.LoadFailed,
            error.ReloadFailed => {
                if (sw.state.load(.acquire) == .verifying) {
                    why.* = "the candidate opened but did not pass VERIFYING (its text identity or name no longer matches): nothing was published";
                    return error.VerifyFailed;
                }
                return error.LoadFailed;
            },
        };
        if (outcome != .opened) return error.AlreadyResident; // a concurrent reload won: this switch does not relabel it
        return null;
    }
    const re = sw.re;
    const scratch = srv.gpa.create(std.heap.ArenaAllocator) catch return error.OutOfMemory;
    scratch.* = .init(srv.gpa);
    var keep = false;
    defer if (!keep) @import("idle_unload_closer.zig").destroyScratch(scratch);
    var opened_why: []const u8 = "";
    const opened = (re.open(re.ctx, scratch.allocator(), srv.gpa, srv.io, g.dir, g.model_type, sw.args, &opened_why) catch {
        why.* = try a.dupe(u8, opened_why); // copied while the source allocator is still alive
        return error.LoadFailed;
    }) orelse {
        why.* = try a.dupe(u8, if (opened_why.len > 0) opened_why else "the candidate could not be opened");
        return error.LoadFailed;
    };
    if (srv.recall) |record| if (!opened.engine.attachRecall(record)) {
        opened.close(opened.ctx);
        why.* = "the candidate does not draft from the recall record";
        return error.VerifyFailed;
    };
    if (!verify(@ptrCast(&vc), opened)) {
        opened.close(opened.ctx);
        why.* = if (vc.mismatch) "the candidate's tokenizer, EOS or chat template changed between the admission check and the open: nothing was published" else "the candidate engine does not name itself";
        return error.VerifyFailed;
    }
    var info = opened.engine.info();
    info.thinking_switch = srv.info.thinking_switch; // the chat template's facts stay the startup's
    info.thinking_applicable = srv.info.thinking_applicable;
    var keepalive: ?*api.keepalive.Keepalive = null;
    if (srv.config.keep_warm_s > 0) if (opened.engine.keepaliveTarget()) |target| {
        keepalive = api.keepalive.Keepalive.start(srv.gpa, srv.io, target, @as(i64, srv.config.keep_warm_s) * std.time.ns_per_s) catch null;
    };
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    const old = sw.stand_in;
    srv.engine = opened.engine;
    srv.info = info;
    srv.keepalive = keepalive;
    if (srv.witness) |w| w.bump(info);
    srv.load.attach(opened.engine);
    re.replace(re.ctx, opened, scratch);
    keep = true;
    sw.stand_in = null;
    sw.readings.engine_closed = false;
    if (old) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
    return opened;
}

/// The candidate as `candidate` read it, for VERIFYING to re-resolve from the folder the engine opened.
const VerifyCtx = struct {
    sw: *Switch,
    gpa: Allocator,
    io: std.Io,
    text: switch_text.Identity,
    dir: []const u8,
    model_type: []const u8,
    /// Set by `verify` when the folder's text identity no longer matches what admission checked.
    mismatch: bool = false,
};

/// VERIFYING: the opened engine must name itself, and the folder must still serve the text admission checked.
fn verify(ctx: *anyopaque, opened: api.Opened) bool {
    const v: *VerifyCtx = @ptrCast(@alignCast(ctx));
    setState(v.sw, .verifying);
    if (opened.engine.info().name.len == 0) return false;
    var arena: std.heap.ArenaAllocator = .init(v.gpa);
    defer arena.deinit();
    const after = switch_text.resolve(arena.allocator(), v.gpa, v.io, v.dir, v.model_type, v.sw.template_fixed) catch return false;
    if (after == null) return false;
    const same = switch_text.same(arena.allocator(), v.text, after.?, v.sw.template_fixed) catch return false;
    if (!same) v.mismatch = true;
    return same;
}

fn commit(srv: *Server, sw: *Switch, stage: *stage_mod.Stage, a: Allocator, build_reply: bool) ?json.Value {
    const g = stage.gen.?;
    stage.gen = null;
    const allowance = if (sw.plan) |p| p.persistent else api.Owned{};
    if (srv.idle_manager) |m| idle_unload.notePersistent(m, allowance);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    g.next = sw.gens;
    sw.gens = g;
    sw.gen = g;
    srv.config.served_name = g.name;
    srv.config.model_ids = g.idsOf();
    srv.config.model_dir = g.dir;
    setProblem(sw, "");
    setState(sw, .ready);
    const reply = if (build_reply) object(a, sw) catch null else null;
    sw.readings = .{};
    sw.plan = null;
    return reply;
}

test {
    _ = @import("model_switch_admission.zig");
    _ = @import("model_switch_text.zig");
    _ = @import("model_switch_generation.zig");
    _ = @import("model_switch_fixture.zig");
    _ = @import("model_switch_install_test.zig");
    _ = @import("model_switch_test.zig");
    _ = @import("model_switch_allowlist_test.zig");
    _ = @import("model_switch_security_test.zig");
    _ = @import("model_switch_states_http_test.zig");
    _ = @import("model_switch_review_http_test.zig");
}
