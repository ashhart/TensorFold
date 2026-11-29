//! `POST /v1/switch` (#4816): swap this server's checkpoint on demand with `--allow-switch`.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api");
const json = @import("json");
const cli = @import("cli.zig");
const log = @import("log.zig");
const hub = @import("hub.zig");
const routes = @import("routes.zig");
const cli_args = @import("cli_args.zig");
const idle_unload = @import("idle_unload.zig");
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

/// How much of `baseline_bytes` must come back: half, the rest allowed to page cache and allocator retention.
pub fn releasedEnough(baseline: u64, released: u64, measured: bool) bool {
    if (baseline == 0) return true; // the engine reported no counters: nothing to verify
    return measured and released >= baseline / 2;
}

/// This host's free bytes, the number the sizing and the close's rule both use; null where it cannot be read.
pub const Probe = *const fn (io: std.Io) ?u64;

/// The switch's state and readings; null means `--allow-switch` is off and every byte stays main's.
pub const Switch = struct {
    state: std.atomic.Value(State) = .init(.ready),
    /// One accepted call at a time: a second one gets 409 while it stands.
    busy: std.atomic.Value(bool) = .init(false),
    /// Guards `srv.engine`'s lifetime: the close and the publish hold it, the status reads take it.
    mutex: std.Io.Mutex = .init,
    /// The served name after the last switch, and the folder it came from.
    model: []const u8 = "",
    dir: []const u8 = "",
    model_type: []const u8 = "",
    /// The startup folder, whose tokenizer and template a switch must share: v1 swaps the engine, not the text.
    startup_dir: []const u8 = "",
    args: cli_args.Args = .{},
    re: idle_unload.Reopen,
    /// TENSORFOLD_SWITCH_DRAIN_TIMEOUT_S, read once at startup.
    drain_s: u64 = default_drain_s,
    /// The device bytes `/memory` reports for the outgoing model, read before the close.
    baseline_bytes: u64 = 0,
    /// The free bytes this host gained across the close.
    released_bytes: u64 = 0,
    /// Whether both free-memory readings were taken (false: the rule had nothing to compare).
    measured: bool = false,
    /// The last failed step's words; empty while ready.
    problem: []const u8 = "",
    /// A build's family limit: true when this binary serves `model_type` (`engines.servesFamily`).
    family_ok: ?*const fn (model_type: []const u8) bool = null,
    /// The free-memory probe; null reads this host.
    probe: ?Probe = null,
    /// The states this switch passed through, oldest first: the host tests read the sequence.
    history: [8]State = .{ .ready, .ready, .ready, .ready, .ready, .ready, .ready, .ready },
    history_len: usize = 0,
    /// The stand-in the server holds while the engine is closed and no idle-unload manager owns one.
    stand_in: ?*idle_unload.Stub = null,
    /// The served name and folder, copied here: the request's arena dies with its reply.
    name_buf: [512]u8 = undefined,
    dir_buf: [4096]u8 = undefined,
    ids_buf: [1][]const u8 = undefined,
};

fn setState(sw: *Switch, s: State) void {
    sw.state.store(s, .release);
    if (sw.history_len < sw.history.len) {
        sw.history[sw.history_len] = s;
        sw.history_len += 1;
    }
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
    var model: []const u8 = "";
    if (raw.len == 0) return failRequest(conn, a, 400, "the body must be {\"model\": \"NAME\"}", "invalid_request");
    switch (json.parse(a, raw) catch {
        return failRequest(conn, a, 400, "the body must be {\"model\": \"NAME\"}", "invalid_request");
    }) {
        .ok => |v| {
            if (v != .object) return failRequest(conn, a, 400, "the body must be {\"model\": \"NAME\"}", "invalid_request");
            const m = v.get("model") orelse return failRequest(conn, a, 400, "the body must be {\"model\": \"NAME\"}", "invalid_request");
            if (m != .string) return failRequest(conn, a, 400, "model must be a string", "invalid_request");
            model = m.string;
        },
        .err => |message| return failRequest(conn, a, 400, message, "invalid_request"),
    }
    if (model.len == 0) return failRequest(conn, a, 400, "model must name a checkpoint folder or a cached repo id", "invalid_request");
    // one accepted call at a time, and a failed switch may be retried: both are the busy flag's business
    if (sw.busy.swap(true, .acq_rel)) return fail(conn, a, 409, "a model switch is already in progress", "concurrent_switch");
    defer sw.busy.store(false, .release);

    var problem: []const u8 = "";
    const dir = hub.resolve(a, srv.io, srv.config.environ, model, &problem) catch {
        return fail(conn, a, 500, "out of memory", "out_of_memory");
    } orelse return failRequest(conn, a, 400, problem, "unknown_model");
    if (dir.len == 0 or dir.len > sw.dir_buf.len)
        return failRequest(conn, a, 400, "the checkpoint folder's path is too long for this server", "invalid_request");
    const shape = readShape(a, srv.io, dir, sw.args) catch |e| switch (e) {
        error.OutOfMemory => return fail(conn, a, 500, "out of memory", "out_of_memory"),
        error.NoWeights => return failRequest(conn, a, 400, "the folder holds no .safetensors or .gguf weights", "not_a_checkpoint"),
        error.NoConfig => return failRequest(conn, a, 400, "the folder holds no readable config.json; a switch opens a checkpoint, not a bare folder", "not_a_checkpoint"),
        else => return failRequest(conn, a, 400, "the checkpoint folder could not be read", "not_a_checkpoint"),
    };
    if (sw.family_ok) |known| if (!known(shape.model_type))
        return failRequest(conn, a, 400, std.fmt.allocPrint(a, "this build serves no family for model_type '{s}'", .{shape.model_type}) catch "this build serves no such family", "unsupported_family");
    const shared_text = sameText(a, srv.io, sw.startup_dir, dir) catch return fail(conn, a, 500, "out of memory", "out_of_memory");
    if (!shared_text) return failRequest(conn, a, 400, "the candidate's tokenizer.json or chat template differs: a switch keeps this server's text, so both checkpoints must share it", "tokenizer_mismatch");

    // pre-flight sizing before any teardown: weights, KV and a reserve against free plus the close's return.
    const need = estimate(shape, sw.args);
    const baseline = deviceBytes(srv);
    const free_before = probeValue(sw, srv.io);
    if (free_before) |free| {
        const budget = free +| baseline;
        if (need > budget) {
            const message = std.fmt.allocPrint(a, "the candidate needs about {d} MiB ({s}), and this host has {d} MiB free plus {d} MiB the current model releases; the current model keeps serving", .{ need >> 20, shape.describe(a) catch "its weights", free >> 20, baseline >> 20 }) catch "the candidate does not fit this host";
            return fail(conn, a, 413, message, "model_does_not_fit");
        }
    }
    // the stand-in must exist before any teardown, or the server would hold a closed engine
    if (srv.idle_manager == null and sw.stand_in == null) {
        sw.stand_in = idle_unload.standIn(srv.gpa, srv.info);
        if (sw.stand_in == null) return fail(conn, a, 500, "out of memory: the switch did not start", "out_of_memory");
    }
    sw.baseline_bytes = baseline;
    sw.released_bytes = 0;
    sw.measured = false;
    sw.problem = "";
    sw.history_len = 0;
    // DRAINING: new inference gets 503 engine_switching; the replies in flight finish or the deadline halts them
    setState(sw, .draining);
    drainInFlight(srv, sw);
    // UNLOADING: the idle-unload close path, then the memory rule on live counters
    setState(sw, .unloading);
    closeEngine(srv, sw);
    const free_after = probeValue(sw, srv.io);
    sw.measured = free_before != null and free_after != null;
    sw.released_bytes = if (free_before) |before| (if (free_after) |after| after -| before else 0) else 0;
    if (!releasedEnough(baseline, sw.released_bytes, sw.measured)) {
        sw.problem = "the outgoing model's memory did not return: the close left more than half of the bytes /memory reported for it";
        setState(sw, .switch_failed);
        log.line("switch: SWITCH_FAILED (the close did not return {d} MiB; nothing loads)", .{baseline >> 20});
        return fail(conn, a, 503, sw.problem, "model_memory_not_released");
    }
    // LOADING, then VERIFYING: the reopen path, the same one an idle reload takes
    setState(sw, .loading);
    const model_type = if (shape.model_type.len > 0) shape.model_type else sw.model_type;
    var opened_problem: []const u8 = "";
    openCandidate(srv, sw, a, dir, model_type, &opened_problem) catch |e| {
        sw.problem = if (opened_problem.len > 0) opened_problem else "the candidate could not be opened";
        setState(sw, .switch_failed);
        log.line("switch: SWITCH_FAILED ({s})", .{sw.problem});
        return fail(conn, a, 503, sw.problem, if (e == error.VerifyFailed) "model_switch_verify_failed" else "model_switch_load_failed");
    };
    // READY: the new name, folder and listing publish together
    sw.model = hub.servedName("", model, dir);
    @memcpy(sw.name_buf[0..sw.model.len], sw.model);
    @memcpy(sw.dir_buf[0..dir.len], dir);
    sw.model = sw.name_buf[0..sw.model.len];
    sw.dir = sw.dir_buf[0..dir.len];
    sw.model_type = model_type;
    sw.problem = "";
    sw.ids_buf[0] = sw.model;
    srv.config.served_name = sw.model;
    srv.config.model_ids = &sw.ids_buf;
    srv.config.model_dir = sw.dir;
    setState(sw, .ready);
    log.line("switch: serving {s} from {s}", .{ sw.model, sw.dir });
    routes.sendValue(conn, a, 200, object(a, sw) catch return);
}

/// The free-memory reading this switch uses: the test's probe, else this host's.
fn probeValue(sw: *Switch, io: std.Io) ?u64 {
    const p = sw.probe orelse return hostFree(io);
    return p(io);
}

/// The device bytes `/memory` reports for the resident model (active + cache); 0 when it keeps none.
fn deviceBytes(srv: *Server) u64 {
    const mem = readMemory(srv);
    if (mem) |m| return m.active +| m.cache;
    return 0;
}

/// The resident engine's counters, under the manager's lock when one runs, else read directly.
fn readMemory(srv: *Server) ?api.Memory {
    if (srv.idle_manager) |m| return m.readMemory(srv, false);
    return srv.engine.memory(false);
}

/// The candidate's shape: its weight bytes, the KV its context and streams need, and its family.
const Shape = struct {
    weights: u64 = 0,
    context: u64 = 0,
    layers: u64 = 0,
    kv_heads: u64 = 0,
    head_dim: u64 = 0,
    model_type: []const u8 = "",

    fn describe(s: Shape, a: Allocator) ![]const u8 {
        if (s.context == 0) return std.fmt.allocPrint(a, "{d} MiB of weights", .{s.weights >> 20});
        return std.fmt.allocPrint(a, "{d} MiB of weights and a {d}-token KV", .{ s.weights >> 20, s.context });
    }
};

/// The checkpoint's weight bytes and its config.json's KV shape; a folder without either is refused.
fn readShape(a: Allocator, io: std.Io, dir: []const u8, args: cli_args.Args) !Shape {
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return error.NoWeights;
    defer d.close(io);
    var it = d.iterate();
    var sum: u64 = 0;
    var found: usize = 0;
    while (try it.next(io)) |e| {
        if (e.kind != .file) continue;
        if (!std.mem.endsWith(u8, e.name, ".safetensors") and !std.mem.endsWith(u8, e.name, ".gguf")) continue;
        const full = try std.fmt.allocPrint(a, "{s}{c}{s}", .{ dir, std.fs.path.sep, e.name });
        const st = try std.Io.Dir.cwd().statFile(io, full, .{});
        sum +|= st.size;
        found += 1;
    }
    if (found == 0) return error.NoWeights;
    const text = std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}{c}config.json", .{ dir, std.fs.path.sep }), a, .limited(1 << 20)) catch return error.NoConfig;
    const parsed = json.parse(a, text) catch return error.NoConfig;
    const v = switch (parsed) {
        .ok => |x| x,
        .err => return error.NoConfig,
    };
    if (v != .object) return error.NoConfig;
    const model_type = v.strField("model_type") orelse return error.NoConfig;
    if (model_type.len == 0 or std.mem.eql(u8, model_type, "unknown")) return error.NoConfig;
    const layers = intField(v, "num_hidden_layers") orelse 0;
    const heads = intField(v, "num_attention_heads") orelse 0;
    const kv_heads = intField(v, "num_key_value_heads") orelse heads;
    const head_dim = intField(v, "head_dim") orelse (if (heads > 0) (intField(v, "hidden_size") orelse 0) / heads else 0);
    const configured = intField(v, "max_position_embeddings") orelse intField(v, "model_max_length") orelse 0;
    const context = if (args.context) |c| @as(u64, @intCast(@max(c, 0))) else configured;
    return .{ .weights = sum, .context = context, .layers = layers, .kv_heads = kv_heads, .head_dim = head_dim, .model_type = model_type };
}

fn intField(v: json.Value, name: []const u8) ?u64 {
    const f = v.get(name) orelse return null;
    const n = f.int64() orelse return null;
    return if (n > 0) @intCast(n) else 0;
}

/// What the candidate must hold: weights, its KV (K and V, f16 unless --kv-cache fp8) and a reserve.
pub fn estimate(s: Shape, args: cli_args.Args) u64 {
    const streams = std.fmt.parseInt(u64, args.parallel, 10) catch 1;
    const elem: u64 = if (std.mem.eql(u8, args.kv_cache, "fp8")) 1 else 2;
    const kv = streams *| s.context *| s.layers *| s.kv_heads *| s.head_dim *| 2 *| elem;
    return s.weights +| kv +| @import("sys").memory_policy.margin;
}

/// Whether the candidate shares the serving tokenizer and template: a v1 switch replaces the engine, not the text.
fn sameText(a: Allocator, io: std.Io, startup: []const u8, dir: []const u8) !bool {
    for ([_][]const u8{ "tokenizer.json", "chat_template.jinja" }) |name| {
        const ours = try readMaybe(a, io, startup, name);
        const theirs = try readMaybe(a, io, dir, name);
        if (ours == null and theirs == null) continue; // neither names one: nothing to compare
        const x = ours orelse return false; // the served text reads one this candidate lacks
        const y = theirs orelse return false;
        if (!std.mem.eql(u8, x, y)) return false;
    }
    return true;
}

fn readMaybe(a: Allocator, io: std.Io, dir: []const u8, name: []const u8) !?[]const u8 {
    if (dir.len == 0) return null;
    const full = try std.fmt.allocPrint(a, "{s}{c}{s}", .{ dir, std.fs.path.sep, name });
    return std.Io.Dir.cwd().readFileAlloc(io, full, a, .limited(64 << 20)) catch null;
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
    srv.stopKeepalive();
    sw.mutex.lockUncancelable(srv.io);
    defer sw.mutex.unlock(srv.io);
    if (srv.idle_manager) |m| {
        idle_unload.parkNow(m);
        return;
    }
    srv.load.detach(false);
    srv.load.markParked(); // the engine is gone until the candidate publishes, as after an idle park
    if (sw.stand_in) |stub| srv.engine = stub.engine();
    sw.re.close_held(sw.re.ctx);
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
    if (old) |stub| idle_unload.destroyStandIn(srv.gpa, stub);
}

/// This host's free bytes: available physical memory on Windows, `paced_read`'s room on a Mac, MemAvailable on Linux.
fn hostFree(io: std.Io) ?u64 {
    if (comptime builtin.os.tag == .windows) return windowsFree();
    if (comptime builtin.os.tag == .macos) {
        const paced = @import("core").paced_read;
        const mem = paced.memory() orelse return null;
        return mem.room();
    }
    if (comptime builtin.os.tag == .linux) return procFree(io);
    return null;
}

const MemoryStatusEx = extern struct {
    dwLength: u32 = 0,
    dwMemoryLoad: u32 = 0,
    ullTotalPhys: u64 = 0,
    ullAvailPhys: u64 = 0,
    ullTotalPageFile: u64 = 0,
    ullAvailPageFile: u64 = 0,
    ullTotalVirtual: u64 = 0,
    ullAvailVirtual: u64 = 0,
    ullAvailExtendedVirtual: u64 = 0,
};

extern "kernel32" fn GlobalMemoryStatusEx(lpBuffer: *MemoryStatusEx) callconv(.winapi) c_int;

/// Windows' available physical memory: what a load can take without swapping.
fn windowsFree() ?u64 {
    var s: MemoryStatusEx = .{};
    s.dwLength = @sizeOf(MemoryStatusEx);
    if (GlobalMemoryStatusEx(&s) == 0) return null;
    return s.ullAvailPhys;
}

fn procFree(io: std.Io) ?u64 {
    const text = std.Io.Dir.cwd().readFileAlloc(io, "/proc/meminfo", std.heap.page_allocator, .limited(64 << 10)) catch return null;
    defer std.heap.page_allocator.free(text);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        const rest = std.mem.trim(u8, line["MemAvailable:".len..], " \t");
        const kb = std.fmt.parseInt(u64, std.mem.trimRight(u8, rest, " kK"), 10) catch return null;
        return kb *| 1024;
    }
    return null;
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

// A drain timeout is registered in the environment's strict table, so a typo is refused at startup.
test "model switch: a switch is claimed once and names its state" {
    var sw: Switch = .{ .re = .{ .ctx = undefined, .open = undefined, .close_held = undefined, .replace = undefined } };
    try std.testing.expect(!switching(&sw));
    try std.testing.expect(sw.busy.swap(true, .acq_rel) == false);
    try std.testing.expect(sw.busy.swap(true, .acq_rel) == true);
    setState(&sw, .draining);
    try std.testing.expect(switching(&sw));
    try std.testing.expectEqual(State.draining, sw.state.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), sw.history_len);
}

test "model switch: the memory rule needs half the reported bytes, and nothing when none are reported" {
    try std.testing.expect(releasedEnough(0, 0, false));
    try std.testing.expect(releasedEnough(1000, 500, true));
    try std.testing.expect(!releasedEnough(1000, 499, true));
    try std.testing.expect(!releasedEnough(1000, 1000, false)); // a reading that could not be taken never passes
}

test "model switch: the estimate adds weights, the KV for the streams and context, and a reserve" {
    const shape: Shape = .{ .weights = 1000, .context = 4096, .layers = 2, .kv_heads = 2, .head_dim = 8 };
    const bf16 = estimate(shape, .{ .parallel = "1", .kv_cache = "bf16" });
    // 1 stream × 4096 × 2 layers × 2 heads × 8 × 2 (K and V) × 2 bytes = 1 MiB of KV, plus the reserve
    try std.testing.expectEqual(@as(u64, 1000 + 4096 * 2 * 2 * 8 * 2 * 2 + @import("sys").memory_policy.margin), bf16);
    const fp8 = estimate(shape, .{ .parallel = "1", .kv_cache = "fp8" });
    try std.testing.expect(fp8 < bf16);
    const two = estimate(shape, .{ .parallel = "2", .kv_cache = "bf16" });
    try std.testing.expectEqual(bf16 + 4096 * 2 * 2 * 8 * 2 * 2, two);
    const unknown_streams = estimate(shape, .{ .parallel = "auto", .kv_cache = "bf16" });
    try std.testing.expectEqual(bf16, unknown_streams);
}

test {
    _ = @import("model_switch_test.zig");
}
