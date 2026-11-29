//! `POST /v1/switch` (#4816): swap this server's checkpoint on demand with `--allow-switch`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const hub = @import("hub.zig");
const routes = @import("routes.zig");
const cli_args = @import("cli_args.zig");
const cli = @import("cli.zig");
const idle_unload = @import("idle_unload.zig");
const admission = @import("model_switch_admission.zig");
const switch_text = @import("model_switch_text.zig");
const Generation = @import("model_switch_generation.zig").Generation;
const model_text = @import("model_text.zig");
const cancel_ids = @import("cancel_ids.zig");
const auth_scope_reply = @import("auth_scope_reply.zig");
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

/// The words a straggler's reply ends with at the drain's deadline.
pub const cancel_reason = "cancelled by model switch";
pub const default_drain_s: u64 = 120;
/// The drain's straggler polls after the halt, as the restart drain's 100 × 20 ms.
const straggler_polls: u32 = 100;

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
    /// Every generation this process published, freed at shutdown: a retired one may still be named by config.
    gens: std.ArrayListUnmanaged(*Generation) = .empty,
    /// The startup text's identity: the server's text never changes, so later candidates are compared with it.
    live: switch_text.Identity = .{},
    /// --chat-template was given: the template is that file, not the checkpoint's.
    template_fixed: bool = false,
    args: cli_args.Args = .{},
    re: idle_unload.Reopen,
    /// The backend's own per-domain ledger before the model loaded: the release rule's durable baseline.
    owned_baseline: ?api.Owned = null,
    /// The backend planner (native, typed); null: this build has none and a switch refuses.
    plan_make: ?*const fn (a: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) anyerror!?api.Plan = null,
    /// The backend's process-owned ledger, per domain; null: no release evidence and a switch refuses.
    owned: ?*const fn () api.Owned = null,
    /// The candidate plan of the sequence under way: its documented persistent pools are the release rule's allowance.
    plan: ?api.Plan = null,
    /// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S, read once at startup.
    drain_s: u64 = default_drain_s,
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
    sw.state.store(s, .release);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
}

/// Copies `text` into the switch's own buffer: the words outlive the request arena and the candidate scratch.
fn setProblem(sw: *Switch, text: []const u8) void {
    const n = @min(text.len, sw.problem_buf.len);
    @memcpy(sw.problem_buf[0..n], text[0..n]);
    sw.problem = sw.problem_buf[0..n];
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
    return sw.state.load(.acquire) != .ready;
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
    if (sw.problem.len > 0) try o.put(a, "problem", .{ .string = sw.problem });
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
    const err = try json.newObject(a);
    try err.put(a, "message", .{ .string = message });
    try err.put(a, "type", .{ .string = kind });
    try err.put(a, "param", .null);
    try err.put(a, "code", .{ .string = code });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = err });
    return .{ .object = o };
}

fn fail(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "server_error", name) catch return);
}

fn failRequest(conn: *Conn, a: Allocator, code: u16, message: []const u8, name: []const u8) void {
    routes.sendValue(conn, a, code, errorBody(a, message, "invalid_request_error", name) catch return);
}

/// The candidate staged for this call: every byte lives in its own arena, never in the served metadata.
const Stage = struct {
    arena: std.heap.ArenaAllocator,
    dir: []const u8 = "",
    model_type: []const u8 = "",
    plan: ?api.Plan = null,
    text: switch_text.Identity = .{},
    hold: ?api.originals.Hold = null,
    gen: ?*Generation = null,

    fn init(gpa: Allocator) Stage {
        return .{ .arena = .init(gpa) };
    }

    fn deinit(s: *Stage) void {
        if (s.gen) |g| g.destroy();
        s.arena.deinit();
    }
};

/// POST /v1/switch: `{"model": "NAME"}`, an admin/full key or a loopback caller, answered with the switch object.
pub fn post(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) void {
    const sw = srv.switch_state orelse return;
    const keyed = if (srv.keys) |k| k.enabled() else false;
    if (!cancel_ids.allowed(keyed, conn)) {
        if (keyed) return auth_scope_reply.deny(conn, false, .route);
        return fail(conn, a, 403, "without API keys, only a direct loopback caller may switch the model", "loopback_only");
    }
    // a server that is stopping takes no switch: the drain owns its engine from here
    if (srv.draining.load(.seq_cst)) return fail(conn, a, 503, "the server is stopping: no switch starts now", "server_restarting");
    const model: []const u8 = switch (requestModel(a, raw)) {
        .bad => |why| return failRequest(conn, a, 400, why, "invalid_request"),
        .ok => |m| m,
    };
    // one accepted call at a time, and a failed switch may be retried: both are the busy flag's business
    if (sw.busy.swap(true, .acq_rel)) return fail(conn, a, 409, "a model switch is already in progress", "concurrent_switch");
    defer sw.busy.store(false, .release);

    var stage = Stage.init(srv.gpa);
    defer stage.deinit();
    if (stageCandidate(srv, sw, &stage, a, model)) |why| return why.send(conn, a);

    // the stand-in must exist before any teardown, or the server would hold a closed engine
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = makeStandIn(srv, sw);
        if (sw.stand_in == null) return fail(conn, a, 500, "out of memory: the switch did not start", "out_of_memory");
    }
    if (!sw.readings.started) sw.history_len = 0;
    setState(sw, .draining);
    const drain = drainInFlight(srv, sw);
    if (!drain.clear) {
        // a terminal halt leaves no live engine to report ready, and a live reply is never closed under
        return refuse(conn, a, sw, srv, .switch_failed, "the drain deadline passed with a reply still in progress: the engine was halted and the current model is not reported ready", "switch_drain_timeout");
    }
    if (srv.draining.load(.seq_cst)) return refuse(conn, a, sw, srv, .switch_failed, "the server stopped during the switch: the candidate was not loaded", "server_restarting");
    beginReadings(sw, srv);
    setState(sw, .unloading);
    if (!closeOutgoing(srv, sw)) {
        return refuse(conn, a, sw, srv, .ready, "the outgoing engine could not be closed: the current model keeps serving", "model_not_closed");
    }
    if (!proveRelease(srv, sw)) {
        return refuse(conn, a, sw, srv, .switch_failed, "the outgoing model's memory did not return to the pre-load baseline: nothing loads until a fresh close is proven", "model_memory_not_released");
    }
    setState(sw, .loading);
    var opened_why: []const u8 = "";
    const opened = openCandidate(srv, sw, &stage, a, &opened_why) catch |e| {
        setProblemLocked(srv, sw, if (opened_why.len > 0) opened_why else "the candidate could not be opened");
        setStateLocked(srv, sw, .switch_failed);
        log.line("switch: SWITCH_FAILED ({s})", .{sw.problem});
        return fail(conn, a, 503, sw.problem, if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed");
    };
    _ = opened;
    commit(srv, sw, &stage);
    log.line("switch: serving {s} from {s}", .{ sw.gen.?.name, sw.gen.?.dir });
    sw.mutex.lockUncancelable(srv.io);
    const reply = object(a, sw) catch null;
    sw.mutex.unlock(srv.io);
    routes.sendValue(conn, a, 200, reply orelse return);
}

const Why = struct {
    code: u16,
    message: []const u8,
    name: []const u8,
    fn send(w: Why, conn: *Conn, a: Allocator) void {
        if (w.code == 400) return failRequest(conn, a, w.code, w.message, w.name);
        fail(conn, a, w.code, w.message, w.name);
    }
};

/// Ends a refused or failed attempt: the problem and state publish together, then the 503.
fn refuse(conn: *Conn, a: Allocator, sw: *Switch, srv: *Server, s: State, text: []const u8, name: []const u8) void {
    failState(srv, sw, s, text);
    log.line("switch: refused ({s}): {s}", .{ name, sw.problem });
    return fail(conn, a, 503, sw.problem, name);
}

fn setProblemLocked(srv: *Server, sw: *Switch, text: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    setProblem(sw, text);
    sw.mutex.unlock(srv.io);
}

fn setStateLocked(srv: *Server, sw: *Switch, s: State) void {
    sw.mutex.lockUncancelable(srv.io);
    setState(sw, s);
    sw.mutex.unlock(srv.io);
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
    return .{ .ok = m.string };
}

/// Prepares the candidate: its folder, the backend's own non-loading plan, text identity, folder hold and generation.
fn stageCandidate(srv: *Server, sw: *Switch, stage: *Stage, a: Allocator, model: []const u8) ?Why {
    var problem: []const u8 = "";
    const resolved = hub.resolve(a, srv.io, srv.config.environ, model, &problem) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    if (resolved == null) return .{ .code = 400, .message = problem, .name = "unknown_model" };
    stage.dir = stage.arena.allocator().dupe(u8, resolved.?) catch return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    const sa = stage.arena.allocator();
    // the backend's own planner: the same one the cold path opens with, over this server's effective arguments
    const make = sw.plan_make orelse return .{ .code = 503, .message = "this build's backend has no non-loading checkpoint planner, so a switch cannot admit a candidate", .name = "model_plan_unavailable" };
    const candidate_type = candidateModelType(sa, srv.io, stage.dir, &problem) orelse
        return .{ .code = 400, .message = if (problem.len > 0) problem else "the checkpoint folder holds no readable config.json", .name = "not_a_checkpoint" };
    const open = cli.request(sa, stage.dir, candidate_type, sw.args) catch |e| switch (e) {
        error.OutOfMemory => return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" },
        else => return .{ .code = 400, .message = "the candidate's checkpoint request could not be built", .name = "not_a_checkpoint" },
    };
    const made = make(sa, srv.io, open, &problem) catch |e| switch (e) {
        error.OutOfMemory => return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" },
        else => return .{ .code = 503, .message = "the candidate's plan could not be computed", .name = "model_plan_unavailable" },
    };
    const plan = made orelse
        return .{ .code = 503, .message = if (problem.len > 0) problem else "the candidate's plan cannot be established", .name = "model_plan_unavailable" };
    stage.plan = plan;
    stage.model_type = sa.dupe(u8, plan.open.model_type) catch return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    const live_type = if (sw.gen) |g| g.model_type else "";
    // v1 keeps this server's text, sampling and family defaults: a candidate of another family has no such plan
    if (!std.mem.eql(u8, stage.model_type, live_type))
        return .{ .code = 400, .message = sa.dupe(u8, std.fmt.allocPrint(sa, "this server serves the family '{s}'; a v1 switch keeps its text, EOS and drafter, so a candidate must be of the same family", .{live_type}) catch "the candidate is of another family") catch "the candidate is of another family", .name = "unsupported_family" };
    if (sw.family_ok) |known| if (!known(stage.model_type))
        return .{ .code = 400, .message = "this build serves no family for the checkpoint's model_type", .name = "unsupported_family" };
    // a configured drafter is priced at load by the family, not by the plan: never treat its bytes as free
    if (sw.args.drafter != null and !sw.args.no_drafts)
        return .{ .code = 503, .message = "the startup drafter's own bytes are priced by the family at load, so a candidate cannot be planned against them", .name = "model_plan_unavailable" };
    // the placement and vision tower the backend actually resolved, not the raw flags
    if (plan.open.tp > 1 or plan.open.rank > 0)
        return .{ .code = 400, .message = "the candidate resolves to a multi-rank placement, which a switch does not re-plan", .name = "unsupported_placement" };
    if ((plan.open.vision != null) != (srv.info.vision != null))
        return .{ .code = 400, .message = "the candidate's resolved vision tower differs from the serving model's", .name = "unsupported_placement" };
    // the candidate's text, resolved exactly as hf_text resolves the served one, against the pinned live text
    const resolved_text = switch_text.resolve(sa, srv.gpa, srv.io, stage.dir, stage.model_type) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    stage.text = resolved_text orelse
        return .{ .code = 400, .message = "the candidate's tokenizer cannot be read, so its text cannot be compared", .name = "tokenizer_mismatch" };
    const same_text = switch_text.same(sa, sw.live, stage.text, sw.template_fixed) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    if (!same_text) return .{ .code = 400, .message = "the candidate's tokenizer, EOS or chat template differs: a switch keeps this server's text, so both checkpoints must serve it", .name = "tokenizer_mismatch" };
    // a parked model whose park never proved its release must not be loaded over: that needs an operator restart
    if (srv.idle_manager) |m| if (m.isParked() and !idle_unload.parkProven(m))
        return .{ .code = 503, .message = "the parked model's memory was not proven released: restart the server before switching", .name = "model_memory_not_released" };
    // a retry after a failed open must re-prove the backend ledger is back at its pre-load baseline
    if (sw.readings.started and sw.readings.engine_closed and sw.readings.release_ok) {
        if (sw.owned_baseline) |baseline| if (sw.owned) |read| if (!admission.releaseProven(baseline, read(), plan.persistent))
            return .{ .code = 503, .message = "a failed candidate left memory behind: the backend ledger is not back at its pre-load baseline, so nothing loads", .name = "model_memory_not_released" };
    }
    if (sw.owned_baseline == null)
        return .{ .code = 503, .message = "this server has no backend ledger from before the model loaded, so a close cannot be proven", .name = "model_capacity_unknown" };
    switch (admission.verdict(plan)) {
        .fit => {},
        .unavailable => return .{ .code = 503, .message = if (plan.unavailable.len > 0 and plan.release != .none) plan.unavailable else admission.reason(.unavailable), .name = "model_plan_unavailable" },
        .placement => return .{ .code = 400, .message = admission.reason(.placement), .name = "unsupported_placement" },
        .too_large_device => return .{ .code = 413, .message = std.fmt.allocPrint(sa, "the candidate needs {d} MiB on the device and {d} MiB of its room is free; the current model keeps serving", .{ plan.device_need >> 20, (plan.device.room() orelse 0) >> 20 }) catch "the candidate does not fit the device", .name = "model_does_not_fit" },
        .too_large_host => return .{ .code = 413, .message = std.fmt.allocPrint(sa, "the candidate needs {d} MiB on the host and {d} MiB of its room is free; the current model keeps serving", .{ plan.host_need >> 20, (plan.host.room() orelse 0) >> 20 }) catch "the candidate does not fit this host", .name = "model_does_not_fit" },
    }
    sw.plan = plan; // the release rule's documented persistent allowance comes from this candidate
    // the same model-folder hold the cold start takes, kept while the candidate is opened and serves
    stage.hold = api.originals.serving(sa, stage.dir, sw.args.slide, &problem) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    // a folder that cannot be locked is served unheld, exactly as the cold start serves it
    if (stage.hold == null and problem.len > 0) log.line("{s}", .{problem});
    stage.gen = Generation.create(srv.gpa) catch return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    const name = hub.servedName("", model, stage.dir);
    stage.gen.?.adopt(.{ .name = name, .dir = stage.dir, .model_type = stage.model_type, .text = stage.text, .hold = stage.hold }) catch
        return .{ .code = 500, .message = "out of memory", .name = "out_of_memory" };
    return null;
}

/// The candidate's own model_type from its config.json, as a cold start reads it before `cli.request`.
fn candidateModelType(a: Allocator, io: std.Io, dir: []const u8, problem: *[]const u8) ?[]const u8 {
    const bytes = (@import("checkpoint_config").read(a, io, dir, problem) catch return null) orelse return null;
    const doc = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return null;
    if (doc != .object) return null;
    const t = doc.object.get("model_type") orelse return null;
    return if (t == .string) t.string else null;
}
/// The drain's outcome: clear is false when a reply outlived the deadline and the halt left it running.
const Drain = struct { clear: bool, halted: bool };

fn drainInFlight(srv: *Server, sw: *Switch) Drain {
    const io = srv.io;
    const deadline = @as(i96, @intCast(sw.drain_s)) * std.time.ns_per_s + std.Io.Clock.awake.now(io).toNanoseconds();
    while (inFlight(srv) > 0 and std.Io.Clock.awake.now(io).toNanoseconds() < deadline)
        std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
    if (inFlight(srv) == 0) return .{ .clear = true, .halted = false };
    log.line("switch: drain deadline with {d} reply(s) in progress: they end \"{s}\"", .{ inFlight(srv), cancel_reason });
    if (srv.idle_manager) |m| idle_unload.haltHeld(m, cancel_reason) else if (sw.re.halt_held) |h| h(sw.re.ctx, cancel_reason);
    var waited: u32 = 0;
    while (inFlight(srv) > 0 and waited < straggler_polls) : (waited += 1)
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    return .{ .clear = inFlight(srv) == 0, .halted = true };
}

fn inFlight(srv: *Server) u32 {
    return srv.generating.load(.seq_cst);
}

/// Captures the sequence's durable readings before its first close; a retry keeps them.
fn beginReadings(sw: *Switch, srv: *Server) void {
    if (sw.readings.started) return;
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings.started = true;
    sw.readings.baseline_bytes = deviceBytes(srv);
    sw.readings.pre_owned = if (sw.owned) |read| read() else .{};
    sw.readings.released_bytes = 0;
    sw.readings.engine_closed = residentGone(srv);
    sw.readings.release_ok = false; // proven against the backend ledger after this close
    sw.problem = "";
}

/// Closes the outgoing engine through the idle-unload close path; false: it could not close, so A still serves.
fn closeOutgoing(srv: *Server, sw: *Switch) bool {
    if (sw.readings.engine_closed) return true;
    srv.stopKeepalive();
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (srv.idle_manager) |m| {
        sw.readings.engine_closed = switch (idle_unload.closeForSwitch(m)) {
            .closed, .nothing_resident => true,
            .stay_resident => false,
        };
        return sw.readings.engine_closed;
    }
    srv.load.detach(false);
    srv.load.markParked();
    if (sw.stand_in) |stub| srv.engine = stub.engine();
    sw.re.close_held(sw.re.ctx);
    sw.readings.engine_closed = true;
    return true;
}

/// The release rule reads the backend ledger again on every attempt: a retry after a failed open needs a fresh proof.
fn proveRelease(srv: *Server, sw: *Switch) bool {
    const baseline = sw.owned_baseline orelse return false; // no pre-load ledger: the release cannot be proven
    const read = sw.owned orelse return false; // this backend keeps no ledger: no release evidence
    const persistent = if (sw.plan) |p| p.persistent else 0;
    const now = read();
    const proven = admission.releaseProven(baseline, now, persistent);
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.readings.release_ok = proven;
    if (proven) sw.readings.released_bytes = sw.readings.pre_owned.device -| now.device;
    return proven;
}

/// Opens and verifies the candidate; its error carries only borrow-free words because the scratch dies here.
fn openCandidate(srv: *Server, sw: *Switch, stage: *Stage, a: Allocator, why: *[]const u8) !?api.Opened {
    const g = stage.gen.?;
    if (srv.idle_manager) |m| {
        var outcome: idle_unload.ReloadOutcome = .opened;
        idle_unload.reloadAt(m, srv, a, g.dir, g.model_type, why, .{ .ctx = sw, .check = verify }, &outcome) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EngineOpenFailed => return error.LoadFailed,
            error.ReloadFailed => return if (sw.state.load(.acquire) == .verifying) error.VerifyFailed else error.LoadFailed,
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
    if (!verify(sw, opened)) {
        opened.close(opened.ctx);
        why.* = "the candidate engine does not name itself";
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

/// VERIFYING: the opened engine must name itself before anything publishes, on the manager's path and the direct one.
fn verify(ctx: *anyopaque, opened: api.Opened) bool {
    const sw: *Switch = @ptrCast(@alignCast(ctx));
    setState(sw, .verifying);
    return opened.engine.info().name.len > 0;
}

/// READY: the generation and the config that names it publish together under the switch's lock.
fn commit(srv: *Server, sw: *Switch, stage: *Stage) void {
    const g = stage.gen.?;
    stage.gen = null; // owned by the switch from here
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.gens.append(srv.gpa, g) catch {};
    sw.gen = g;
    srv.config.served_name = g.name;
    srv.config.model_ids = g.idsOf();
    srv.config.model_dir = g.dir;
    setProblem(sw, "");
    sw.readings = .{};
    sw.plan = null;
    setState(sw, .ready);
}

/// The device bytes `/memory` reports for the resident model (active + cache); 0 when it keeps none.
fn deviceBytes(srv: *Server) u64 {
    const mem = readMemory(srv) orelse return 0;
    return mem.active +| mem.cache;
}

/// The resident engine's counters, under the manager's lock when one runs, else read directly.
fn readMemory(srv: *Server) ?api.Memory {
    if (srv.idle_manager) |m| return m.readMemory(srv, false);
    return srv.engine.memory(false);
}

/// Whether no resident engine is left to close: an idle-parked server's engine is already gone.
fn residentGone(srv: *Server) bool {
    if (srv.idle_manager) |m| return m.isParked();
    return false;
}

fn makeStandIn(srv: *Server, sw: *Switch) ?*idle_unload.Stub {
    if (sw.stand_in_make) |f| return f(srv);
    return idle_unload.standIn(srv.gpa, srv.info);
}

test {
    _ = @import("model_switch_admission.zig");
    _ = @import("model_switch_text.zig");
    _ = @import("model_switch_generation.zig");
    _ = @import("model_switch_fixture.zig");
    _ = @import("model_switch_test.zig");
    _ = @import("model_switch_states_http_test.zig");
}
