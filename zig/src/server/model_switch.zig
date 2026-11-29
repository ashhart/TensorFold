//! `POST /v1/switch` (#4816): swap this server's checkpoint on demand with `--allow-switch`.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const log = @import("log.zig");
const hub = @import("hub.zig");
const routes = @import("routes.zig");
const cli_args = @import("cli_args.zig");
const idle_unload = @import("idle_unload.zig");
const sizing = @import("model_switch_sizing.zig");
const switch_text = @import("model_switch_text.zig");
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

/// The release rule: the host gains at least half of what `/memory` reported; the rest may stay in page cache.
pub fn releasedEnough(baseline: u64, released: u64, measured: bool) bool {
    if (baseline == 0) return true; // the engine reported no counters: nothing to verify
    return measured and released >= baseline / 2;
}

/// The switch's state and readings; null means `--allow-switch` is off and every byte stays main's.
pub const Switch = struct {
    state: std.atomic.Value(State) = .init(.ready),
    /// One accepted call at a time: a second one gets 409 while it stands.
    busy: std.atomic.Value(bool) = .init(false),
    /// Guards `srv.engine`'s lifetime and the metadata published with it: writers hold it, status reads take it.
    mutex: std.Io.Mutex = .init,
    /// The served name, folder and family, each in the buffer below that owns its bytes.
    model: []const u8 = "",
    dir: []const u8 = "",
    model_type: []const u8 = "",
    /// The startup folder and family: what a candidate's text and drafter are compared against.
    startup_dir: []const u8 = "",
    startup_type: []const u8 = "",
    /// The running text, so a candidate is compared with what this server actually renders.
    text: ?model_text.Text = null,
    /// --chat-template was given: the template is that file, not the checkpoint's.
    template_fixed: bool = false,
    args: cli_args.Args = .{},
    re: idle_unload.Reopen,
    /// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S, read once at startup.
    drain_s: u64 = default_drain_s,
    /// The pre-load baseline: the resident model's device bytes, captured once and kept across loads and retries.
    baseline_bytes: u64 = 0,
    /// A sequence is under way: its baseline and free-memory start stay put until a switch is READY again.
    baseline_set: bool = false,
    /// The host's free bytes before the sequence's first close, and the gain measured against them since.
    free_at_start: ?u64 = null,
    released_bytes: u64 = 0,
    /// Both readings were taken: the rule had something to compare.
    measured: bool = false,
    /// This sequence's release is proven (or the engine reported nothing to release).
    release_ok: bool = false,
    /// The sequence already closed its resident engine: a retry has nothing left to close.
    engine_closed: bool = false,
    /// The last failed step's words; empty while ready.
    problem: []const u8 = "",
    /// A build's family limit: true when this binary serves `model_type` (`engines.servesFamily`).
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    /// The free-memory probe; null reads this host.
    probe: ?sizing.Probe = null,
    /// The states this switch passed through, oldest first: the host tests read the sequence.
    history: [8]State = .{ .ready, .ready, .ready, .ready, .ready, .ready, .ready, .ready },
    history_len: usize = 0,
    /// The stand-in the server holds while the engine is closed and no idle-unload manager owns one.
    stand_in: ?*idle_unload.Stub = null,
    /// The served name, folder, family and problem, copied here: a request's arena dies with its reply.
    name_buf: [512]u8 = undefined,
    dir_buf: [std.fs.max_path_bytes]u8 = undefined,
    type_buf: [128]u8 = undefined,
    problem_buf: [1024]u8 = undefined,
    ids_buf: [1][]const u8 = undefined,
};

fn setState(sw: *Switch, s: State) void {
    sw.state.store(s, .release);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
}

/// Copies `text` into the switch's own problem buffer, truncating it: the words outlive the request arena.
fn setProblem(sw: *Switch, text: []const u8) void {
    const n = @min(text.len, sw.problem_buf.len);
    @memcpy(sw.problem_buf[0..n], text[0..n]);
    sw.problem = sw.problem_buf[0..n];
}

/// Whether the server is between models: the gate refuses inference, and status reads skip the engine.
pub fn switching(sw: *const Switch) bool {
    return sw.state.load(.acquire) != .ready;
}

/// Takes the engine lock for a status read; true: a switch holds it, so skip the engine.
pub fn lockRead(srv: *Server) bool {
    const sw = srv.switch_state orelse return false;
    sw.mutex.lockUncancelable(srv.io);
    return switching(sw);
}

/// Releases `lockRead`'s lock.
pub fn unlockRead(srv: *Server) void {
    if (srv.switch_state) |sw| sw.mutex.unlock(srv.io);
}

/// The compact object every reply about a switch carries: one shape for the route, /health and /v1/load.
pub fn object(a: Allocator, sw: *const Switch) !json.Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "model_switch" });
    try o.put(a, "state", .{ .string = @tagName(sw.state.load(.acquire)) });
    try o.put(a, "model", .{ .string = sw.model });
    try o.put(a, "baseline_bytes", try json.intValue(a, sw.baseline_bytes));
    try o.put(a, "released_bytes", try json.intValue(a, sw.released_bytes));
    if (sw.problem.len > 0) try o.put(a, "problem", .{ .string = sw.problem });
    return .{ .object = o };
}

/// `/v1/models`' ids: the served name alone while READY, nothing while a switch runs.
pub fn modelIds(sw: *const Switch, serving: []const []const u8) []const []const u8 {
    return if (switching(sw)) &.{} else serving;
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

    var problem: []const u8 = "";
    const resolved = hub.resolve(a, srv.io, srv.config.environ, model, &problem) catch {
        return fail(conn, a, 500, "out of memory", "out_of_memory");
    } orelse return failRequest(conn, a, 400, problem, "unknown_model");
    if (resolved.len == 0 or resolved.len > sw.dir_buf.len)
        return failRequest(conn, a, 400, "the checkpoint folder's path is too long for this server", "invalid_request");
    @memcpy(sw.dir_buf[0..resolved.len], resolved); // the folder outlives this reply: the idle reload reads it later
    const dir = sw.dir_buf[0..resolved.len];
    const shape = sizing.readShape(a, srv.io, dir, sw.args) catch |e| switch (e) {
        error.OutOfMemory => return fail(conn, a, 500, "out of memory", "out_of_memory"),
        error.NoWeights => return failRequest(conn, a, 400, "the folder holds no .safetensors or .gguf weights", "not_a_checkpoint"),
        error.NoConfig => return failRequest(conn, a, 400, "the folder holds no readable config.json; a switch opens a checkpoint, not a bare folder", "not_a_checkpoint"),
        else => return failRequest(conn, a, 400, "the checkpoint folder could not be read", "not_a_checkpoint"),
    };
    const model_type = if (shape.model_type.len > 0 and shape.model_type.len <= sw.type_buf.len) blk: {
        @memcpy(sw.type_buf[0..shape.model_type.len], shape.model_type);
        break :blk sw.type_buf[0..shape.model_type.len];
    } else return failRequest(conn, a, 400, "this build serves no family for the checkpoint's model_type", "unsupported_family");
    if (sw.family_ok) |known| if (!known(model_type))
        return failRequest(conn, a, 400, std.fmt.allocPrint(a, "this build serves no family for model_type '{s}'", .{model_type}) catch "this build serves no such family", "unsupported_family");
    const shares_text = switch_text.same(a, srv.io, sw.startup_dir, dir, sw.template_fixed, sw.text) catch
        return fail(conn, a, 500, "out of memory", "out_of_memory");
    if (!shares_text) return failRequest(conn, a, 400, "the candidate's tokenizer.json, tokenizer_config.json or chat template differs: a switch keeps this server's text, so both checkpoints must share it", "tokenizer_mismatch");
    // pre-flight sizing before any teardown, at the configuration a cold start of the candidate would use
    if (shape.context == 0) return fail(conn, a, 503, "the candidate's config.json names no context window and --context was not given: its KV cannot be sized, and the current model keeps serving", "model_capacity_unknown");
    var sized = shape;
    sized.drafter = sizing.drafterBytes(srv.io, sw.args, sw.startup_type, model_type);
    const needed = sizing.need(sized, sw.args);
    const capacity: sizing.Capacity = .{
        .host_free = probeValue(sw, srv.io),
        .device_limit = deviceLimit(srv),
        .release = deviceBytes(srv),
    };
    switch (sizing.admit(needed, capacity)) {
        .fits => {},
        .host => |budget| {
            const message = std.fmt.allocPrint(a, "the candidate needs about {d} MiB ({s}), and this host has {d} MiB free plus {d} MiB the current model releases; the current model keeps serving", .{ needed >> 20, sized.describe(a) catch "its weights", capacity.host_free.? >> 20, capacity.release >> 20 }) catch "the candidate does not fit this host";
            log.line("switch: refused: {d} MiB needed against {d} MiB available", .{ needed >> 20, budget >> 20 });
            return fail(conn, a, 413, message, "model_does_not_fit");
        },
        .device => |limit| {
            const message = std.fmt.allocPrint(a, "the candidate would need about {d} MiB and this device holds {d} MiB: it can never fit, and the current model keeps serving", .{ needed >> 20, limit >> 20 }) catch "the candidate does not fit this device";
            return fail(conn, a, 413, message, "model_does_not_fit");
        },
        .unevaluable => return fail(conn, a, 503, "this host does not report its free memory, so the candidate's fit cannot be checked; the current model keeps serving", "model_capacity_unknown"),
    }
    // the stand-in must exist before any teardown, or the server would hold a closed engine
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = idle_unload.standIn(srv.gpa, srv.info);
        if (sw.stand_in == null) return fail(conn, a, 500, "out of memory: the switch did not start", "out_of_memory");
    }
    if (!sw.baseline_set) sw.history_len = 0; // a fresh sequence records its own steps, from DRAINING on
    setState(sw, .draining);
    drainInFlight(srv, sw);
    if (inFlight(srv) > 0) {
        // the deadline passed with a reply still running: closing now would race it, so nothing is torn down
        failState(srv, sw, .ready, "the drain deadline passed with a reply still in progress: the current model keeps serving");
        log.line("switch: refused: {d} reply(s) still in progress after {d} s", .{ inFlight(srv), sw.drain_s });
        return fail(conn, a, 503, sw.problem, "switch_drain_timeout");
    }
    // the sequence's own baseline, taken once the drain settled: a reply's own memory must not count as the model's
    begin(srv, sw, .{ .release = deviceBytes(srv), .host_free = probeValue(sw, srv.io) });
    setState(sw, .unloading);
    closeEngine(srv, sw);
    const release = measureRelease(sw, srv.io);
    if (!release.ok) {
        failState(srv, sw, .switch_failed, release.why);
        log.line("switch: SWITCH_FAILED ({s})", .{sw.problem});
        return fail(conn, a, 503, sw.problem, "model_memory_not_released");
    }
    setState(sw, .loading);
    var opened_problem: []const u8 = "";
    openCandidate(srv, sw, a, dir, model_type, &opened_problem) catch |e| {
        failState(srv, sw, .switch_failed, if (opened_problem.len > 0) opened_problem else "the candidate could not be opened");
        log.line("switch: SWITCH_FAILED ({s})", .{sw.problem});
        return fail(conn, a, 503, sw.problem, if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed");
    };
    // READY: the new name, folder, family and listing publish together, under the engine's own lock
    const name = hub.servedName("", model, dir);
    if (name.len == 0 or name.len > sw.name_buf.len)
        return fail(conn, a, 500, "the candidate's served name is too long for this server", "invalid_request");
    @memcpy(sw.name_buf[0..name.len], name);
    publish(srv, sw, sw.name_buf[0..name.len], dir, model_type);
    log.line("switch: serving {s} from {s}", .{ sw.model, sw.dir });
    sw.mutex.lockUncancelable(srv.io);
    const reply = object(a, sw) catch null;
    sw.mutex.unlock(srv.io);
    routes.sendValue(conn, a, 200, reply orelse return);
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

/// A sequence's first attempt captures the real pre-load baseline and the host's free bytes; a retry keeps them.
fn begin(srv: *Server, sw: *Switch, capacity: sizing.Capacity) void {
    if (sw.baseline_set) return;
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.baseline_set = true;
    sw.baseline_bytes = capacity.release;
    sw.free_at_start = capacity.host_free;
    sw.released_bytes = 0;
    sw.measured = false;
    sw.release_ok = capacity.release == 0; // nothing reported: nothing to verify
    sw.engine_closed = residentGone(srv);
    sw.problem = "";
}

/// Ends the attempt with `text` as its standing problem, published under the switch's lock.
fn failState(srv: *Server, sw: *Switch, s: State, text: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    setProblem(sw, text);
    setState(sw, s);
}

const Release = struct { ok: bool, why: []const u8 };

/// The close's rule on the live numbers: half the baseline must come back, and a reading that fails is no pass.
fn measureRelease(sw: *Switch, io: std.Io) Release {
    if (sw.release_ok) return .{ .ok = true, .why = "" }; // nothing resident, or nothing reported
    const after = probeValue(sw, io);
    sw.measured = sw.free_at_start != null and after != null;
    sw.released_bytes = if (sw.measured) after.? -| sw.free_at_start.? else 0;
    if (!sw.measured) return .{ .ok = false, .why = "the host's free memory could not be read across the close: its release cannot be verified, so nothing loads" };
    if (releasedEnough(sw.baseline_bytes, sw.released_bytes, true)) {
        sw.release_ok = true;
        return .{ .ok = true, .why = "" };
    }
    return .{ .ok = false, .why = "the outgoing model's memory did not return: the close left more than half of the bytes /memory reported for it, so nothing loads" };
}

/// The free-memory reading this switch uses: the test's probe, else this host's.
fn probeValue(sw: *Switch, io: std.Io) ?u64 {
    const p = sw.probe orelse return sizing.hostFree(io);
    return p(io);
}

/// The device bytes `/memory` reports for the resident model (active + cache); 0 when it keeps none.
fn deviceBytes(srv: *Server) u64 {
    const mem = readMemory(srv) orelse return 0;
    return mem.active +| mem.cache;
}

/// The device's own capacity, when the engine reports one: a discrete GPU's ceiling under the host's RAM.
fn deviceLimit(srv: *Server) ?u64 {
    const mem = readMemory(srv) orelse return null;
    return mem.limit;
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

/// The drain: replies fall to zero by the deadline; stragglers get one halt with the switch's reason, then a wait.
fn drainInFlight(srv: *Server, sw: *Switch) void {
    const io = srv.io;
    const deadline = @as(i96, @intCast(sw.drain_s)) * std.time.ns_per_s + std.Io.Clock.awake.now(io).toNanoseconds();
    while (inFlight(srv) > 0 and std.Io.Clock.awake.now(io).toNanoseconds() < deadline)
        std.Io.sleep(io, .fromMilliseconds(2), .awake) catch {};
    if (inFlight(srv) == 0) return;
    log.line("switch: drain deadline with {d} reply(s) in progress: they end \"{s}\"", .{ inFlight(srv), cancel_reason });
    if (srv.idle_manager) |m| idle_unload.haltHeld(m, cancel_reason) else if (sw.re.halt_held) |h| h(sw.re.ctx, cancel_reason);
    var waited: u32 = 0;
    while (inFlight(srv) > 0 and waited < straggler_polls) : (waited += 1)
        std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
}

fn inFlight(srv: *Server) u32 {
    return srv.generating.load(.seq_cst);
}

/// Closes the outgoing engine through the idle-unload close path, with a stand-in published for the status routes.
fn closeEngine(srv: *Server, sw: *Switch) void {
    if (sw.engine_closed) return; // an earlier attempt in this sequence already closed it
    srv.stopKeepalive();
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (srv.idle_manager) |m| {
        _ = idle_unload.parkNow(m); // the manager's own close and stand-in; a parked engine has nothing to close
        sw.engine_closed = true;
        return;
    }
    srv.load.detach(false);
    srv.load.markParked(); // the engine is gone until the candidate publishes, as after an idle park
    if (sw.stand_in) |stub| srv.engine = stub.engine();
    sw.re.close_held(sw.re.ctx);
    sw.engine_closed = true;
}

/// VERIFYING: the opened engine must name itself before anything publishes, on the manager's path and the direct one.
fn verify(ctx: *anyopaque, opened: api.Opened) bool {
    const sw: *Switch = @ptrCast(@alignCast(ctx));
    setState(sw, .verifying);
    return opened.engine.info().name.len > 0;
}

/// The candidate's open: the manager's reload when one runs, else the same steps on the switch's own stand-in.
fn openCandidate(srv: *Server, sw: *Switch, a: Allocator, dir: []const u8, model_type: []const u8, problem: *[]const u8) !void {
    if (srv.idle_manager) |m| {
        idle_unload.reloadAt(m, srv, a, dir, model_type, problem, .{ .ctx = sw, .check = verify }) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EngineOpenFailed => return error.LoadFailed,
            // the verify callback sets VERIFYING before it checks: a failure past it is the verify's
            error.ReloadFailed => return if (sw.state.load(.acquire) == .verifying) error.VerifyFailed else error.LoadFailed,
        };
        sw.engine_closed = false;
        return;
    }
    const re = sw.re;
    const scratch = srv.gpa.create(std.heap.ArenaAllocator) catch return error.OutOfMemory;
    scratch.* = .init(srv.gpa);
    errdefer @import("idle_unload_closer.zig").destroyScratch(scratch);
    var why: []const u8 = "";
    const opened = (re.open(re.ctx, scratch.allocator(), srv.gpa, srv.io, dir, model_type, sw.args, &why) catch {
        problem.* = why;
        return error.LoadFailed;
    }) orelse {
        problem.* = if (why.len > 0) why else "the candidate could not be opened";
        return error.LoadFailed;
    };
    if (srv.recall) |record| if (!opened.engine.attachRecall(record)) {
        opened.close(opened.ctx);
        problem.* = "the candidate does not draft from the recall record";
        return error.VerifyFailed;
    };
    if (!verify(sw, opened)) {
        opened.close(opened.ctx);
        problem.* = "the candidate engine does not name itself";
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
    sw.stand_in = null;
    sw.engine_closed = false;
    if (old) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
}

/// READY: the served name, folder, family and listing publish together under the switch's lock.
fn publish(srv: *Server, sw: *Switch, model: []const u8, dir: []const u8, model_type: []const u8) void {
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    sw.model = model;
    sw.dir = dir;
    sw.model_type = model_type;
    sw.ids_buf[0] = sw.model;
    srv.config.served_name = sw.model;
    srv.config.model_ids = &sw.ids_buf;
    srv.config.model_dir = sw.dir;
    sw.problem = "";
    sw.baseline_set = false; // the next switch takes its own baseline from this resident model
    sw.baseline_bytes = 0;
    sw.free_at_start = null;
    sw.released_bytes = 0;
    sw.measured = false;
    sw.release_ok = false;
    setState(sw, .ready);
}

/// What serve.run knows at startup about the model it serves: the facts a switch publishes and compares against.
pub const Startup = struct {
    served: []const u8,
    dir: []const u8,
    model_type: []const u8,
    text: model_text.Text,
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    environ: ?*const std.process.Environ.Map = null,
};

/// Publishes the switch state `--allow-switch` adds, reusing a caller's `existing` (host tests) or allocating one.
pub fn install(srv: *Server, existing: ?*Switch, args: cli_args.Args, re: idle_unload.Reopen, startup: Startup) void {
    const sw = existing orelse blk: {
        const held = srv.gpa.create(Switch) catch {
            log.line("--allow-switch: out of memory; the switch route stays off", .{});
            return;
        };
        held.* = .{ .re = re }; // gpa.create hands back undefined bytes: every field starts at its default
        srv.switch_owned = true;
        break :blk held;
    };
    sw.args = args;
    sw.re = re;
    sw.startup_dir = startup.dir;
    sw.startup_type = startup.model_type;
    sw.dir = startup.dir;
    sw.model_type = startup.model_type;
    sw.text = startup.text;
    sw.template_fixed = args.chat_template != null;
    if (sw.model.len == 0) sw.model = startup.served;
    sw.family_ok = startup.family_ok;
    sw.drain_s = drainSeconds(startup.environ);
    srv.switch_state = sw;
}

/// Removes the switch before the process's last readers and the idle manager's own slices go; safe to call twice.
pub fn detach(srv: *Server) void {
    const sw = srv.switch_state orelse return;
    srv.switch_state = null;
    idle_unload.stopServer(srv); // the manager may name a slice in this switch's buffers: stop it first
    if (sw.stand_in) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
    if (srv.switch_owned) srv.gpa.destroy(sw);
    srv.switch_owned = false;
}

/// Waits for an accepted switch to finish before shutdown touches the engine it may be swapping; false: still busy.
pub fn settle(srv: *Server, io: std.Io) bool {
    const sw = srv.switch_state orelse return true;
    var waited: u32 = 0;
    while (sw.busy.load(.acquire) and waited < 600) : (waited += 1)
        std.Io.sleep(io, .fromMilliseconds(50), .awake) catch {};
    return !sw.busy.load(.acquire);
}

/// The status every surface reads while a switch holds the engine lock: no closed-engine read reaches a caller.
pub fn readStatus(srv: *Server, out: *api.Status, stream_tokens: []u32) void {
    const held = lockRead(srv);
    defer unlockRead(srv);
    if (held) {
        out.* = .{ .healthy = false }; // between models: the stand-in's honest answer, and no closed-engine read
        return;
    }
    if (srv.idle_manager) |m| return m.readStatus(srv, out, stream_tokens);
    srv.engine.status(out, stream_tokens);
}

/// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S through the strict table, read once at startup; unset or blank keeps 120 s.
pub fn drainSeconds(environ: ?*const std.process.Environ.Map) u64 {
    const raw = if (environ) |m| m.get("TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S") else null;
    return @import("sys").environment.value(u64, "TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S", raw, default_drain_s) catch default_drain_s;
}

/// Whether the server can still serve: ready and a transition are ok (the server answers), a failed switch is not.
pub fn healthy(sw: *const Switch) bool {
    return sw.state.load(.acquire) != .switch_failed;
}

test {
    _ = @import("model_switch_sizing.zig");
    _ = @import("model_switch_text.zig");
    _ = @import("model_switch_test.zig");
    _ = @import("model_switch_states_http_test.zig");
}
