//! GET /health, /v1/models and one model's /v1/models/{id}, /metrics, and the opt-in dashboard.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const live = @import("live.zig");
const routes = @import("routes.zig");
const pyrepr = @import("pyrepr.zig");
const percentDecode = @import("tool_kinds.zig").percentDecode;
const manifest = @import("benchmark_manifest.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Metrics = @import("metrics.zig").Metrics;
const stats_snapshot = @import("stats_snapshot.zig");
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Inputs = @import("input_types.zig").Inputs;

/// With keys on, health names nothing about the model.
pub fn health(srv: *Server, conn: *Conn, a: Allocator) !void {
    // draining: the engine is not asked, it may be stopping
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, try std.fmt.allocPrint(a, "{{\"status\": \"draining\", \"requests_in_progress\": {d}}}", .{srv.generating.load(.seq_cst)}));
    // --allow-switch: a switch between models answers from its own state, never from a closed engine
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv); // a switch cannot close the engine under this read (#4816)
    defer model_switch.unlockRead(srv);
    if (held) return switchHealth(srv, conn, a, srv.switch_state.?);
    var status: api.Status = .{};
    if (srv.idle_manager) |m| {
        m.readStatus(srv, &status, &.{}); // the manager lock guards the read: no closed-engine race with a park
    } else srv.engine.status(&status, &.{});
    if (!status.healthy) return unavailable(conn, a, status);
    if (srv.keys) |k| if (k.enabled()) return conn.sendJson(200, "{\"status\": \"ok\"}");
    const body = try openHealth(srv, a, false);
    const ready = std.mem.eql(u8, body.strField("status") orelse "", "ok");
    routes.sendValue(conn, a, if (ready) 200 else 503, body);
}

fn unavailable(conn: *Conn, a: Allocator, status: api.Status) !void {
    if (status.failure) |why| {
        const o = try json.newObject(a);
        try o.put(a, "status", .{ .string = "unavailable" });
        try o.put(a, "error", .{ .string = why });
        return routes.sendValue(conn, a, 503, .{ .object = o });
    }
    return conn.sendJson(503, "{\"status\": \"unavailable\"}");
}

/// The health body while a model switch runs: keyed servers keep the bare status, the open body adds the state.
fn switchHealth(srv: *Server, conn: *Conn, a: Allocator, sw: *@import("model_switch.zig").Switch) !void {
    const model_switch = @import("model_switch.zig");
    const ok = model_switch.healthy(sw);
    // a keyed /health names nothing about the model in any state, a switch's included (#4816)
    if (srv.keys) |k| if (k.enabled()) return conn.sendJson(if (ok) 200 else 503, if (ok) "{\"status\": \"ok\"}" else "{\"status\": \"unavailable\"}");
    const o = try json.newObject(a);
    try o.put(a, "status", .{ .string = if (ok) "ok" else "unavailable" });
    try o.put(a, "model", .{ .string = srv.config.served_name });
    const live_body = try json.newObject(a);
    try live_body.put(a, "requests_in_progress", try json.intValue(a, srv.generating.load(.seq_cst)));
    try o.put(a, "live", .{ .object = live_body });
    try o.put(a, "switch", try model_switch.object(a, sw));
    routes.sendValue(conn, a, if (ok) 200 else 503, .{ .object = o });
}

/// The open health body: model, lanes, memory and live counts, then whichever of release, backend and GPU it knows.
pub fn openHealth(srv: *Server, a: Allocator, reset_peak: bool) !Value {
    const o = try json.newObject(a);
    try o.put(a, "status", .{ .string = "ok" });
    try o.put(a, "model", .{ .string = srv.config.served_name });
    const ids = try a.alloc(Value, srv.config.model_ids.len);
    for (srv.config.model_ids, ids) |id, *slot| slot.* = .{ .string = id };
    try o.put(a, "model_ids", .{ .array = ids });
    const info_early: api.Info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    try o.put(a, "max_batch_size", try json.intValue(a, info_early.lanes));
    if (info_early.policy.len > 0) try o.put(a, "policy", .{ .string = info_early.policy });
    var status: api.Status = .{};
    var device: ?api.Memory = null;
    if (srv.idle_manager) |m| {
        // one lock pass reads status and memory, so the park cannot close the engine between the checks
        m.readStatus(srv, &status, &.{});
        device = m.readMemory(srv, reset_peak);
    } else {
        srv.engine.status(&status, &.{});
        device = srv.engine.memory(reset_peak);
    }
    if (!status.healthy) try o.put(a, "status", .{ .string = "unavailable" });
    if (status.failure) |why| try o.put(a, "error", .{ .string = why });
    try o.put(a, "warming", .{ .bool = status.warming }); // a parked stub reports unhealthy: warming false, honestly
    const memory = try json.newObject(a);
    if (device) |mem| {
        try memory.put(a, "active", try json.intValue(a, mem.active));
        try memory.put(a, "cache", try json.intValue(a, mem.cache));
        try memory.put(a, "peak", try json.intValue(a, mem.peak));
        if (mem.limit) |limit| try memory.put(a, "limit", try json.intValue(a, limit));
    }
    try o.put(a, "memory", .{ .object = memory });
    try o.put(a, "live", try live.snapshot(a, status));
    // --allow-switch: the compact switch object is additive to this detailed body; keyed health stays {"status": "ok"}
    if (srv.switch_state) |sw| try o.put(a, "switch", try @import("model_switch.zig").object(a, sw));
    const ident = srv.config.identity;
    for ([_][2][]const u8{
        .{ "version", ident.version },
        .{ "backend", ident.backend },
        .{ "device", ident.device },
    }) |field|
        if (field[1].len > 0) try o.put(a, field[0], .{ .string = field[1] });
    return .{ .object = o };
}

/// Facts an attached benchmark may copy. A missing or rejected manifest leaves the run unranked.
pub fn manifestRoute(srv: *Server, conn: *Conn, a: Allocator) !void {
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    // --allow-switch: between models the folder and the engine's facts are in flux, so no manifest is published
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv);
    defer model_switch.unlockRead(srv);
    if (held) {
        const o = try json.newObject(a);
        try o.put(a, "status", .{ .string = if (model_switch.healthy(srv.switch_state.?)) "switching" else "unavailable" });
        try o.put(a, "switch", try model_switch.object(a, srv.switch_state.?));
        return routes.sendValue(conn, a, 503, .{ .object = o });
    }
    const loaded = if (srv.idle_manager) |m| try m.readBenchmark(srv, a) else try api.Benchmark.copy(a, srv.info);
    const none: std.process.Environ.Map = .init(a);
    const env = srv.config.environ orelse &none;
    const backend = srv.config.identity.backend;
    routes.sendValue(conn, a, 200, try manifest.serveDocument(a, srv.io, env, srv.config.identity.version, backend, srv.config.model_dir, loaded));
}

pub fn models(srv: *Server, conn: *Conn, a: Allocator) !void {
    // --allow-switch: the listing names the served model only while READY, from one coherent read
    const model_switch = @import("model_switch.zig");
    _ = model_switch.lockRead(srv); // held to the reply: the ids below and the served name publish together
    defer model_switch.unlockRead(srv);
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "list" });
    const ids = if (srv.switch_state) |sw| model_switch.modelIds(sw, srv.config.model_ids) else srv.config.model_ids;
    try o.put(a, "data", .{ .array = try entries(srv, a, ids) });
    routes.sendValue(conn, a, 200, .{ .object = o });
}

/// GET /v1/models/{id}: the listing's entry for a served id or alias, `raw` percent-decoded; else 404 model_not_found.
pub fn model(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) !void {
    const model_switch = @import("model_switch.zig");
    _ = model_switch.lockRead(srv); // held to the reply: the ids below publish with the engine
    defer model_switch.unlockRead(srv);
    const id = (try percentDecode(a, raw)) orelse raw; // a % that escapes no hex pair is read as written
    for (srv.config.model_ids) |known| {
        if (std.mem.eql(u8, known, id)) return routes.sendValue(conn, a, 200, (try entries(srv, a, &.{known}))[0]);
    }
    const err = try json.newObject(a);
    try err.put(a, "message", .{ .string = try std.fmt.allocPrint(a, "model {s} is not served here", .{try pyrepr.repr(a, .{ .string = id })}) });
    try err.put(a, "type", .{ .string = "invalid_request_error" });
    try err.put(a, "param", .{ .string = "model" });
    try err.put(a, "code", .{ .string = "model_not_found" });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = err });
    routes.sendValue(conn, a, 404, .{ .object = o });
}

/// The discovery entries for `ids`, as the listing and the one-model route both send them.
fn entries(srv: *Server, a: Allocator, ids: []const []const u8) ![]Value {
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    const created = std.Io.Clock.real.now(srv.io).toSeconds();
    const data = try a.alloc(Value, ids.len);
    const reasoning = try modelReasoning(a, srv);
    const limits = try @import("request_limits.zig").Limits.of(info, srv.config.default_max_tokens).value(a);
    for (ids, data) |id, *slot| {
        slot.* = try modelValue(a, id, info, created, reasoning, .of(info.vision, srv.video_decoder, info.audio != null));
        try slot.get("capabilities").?.object.put(a, "limits", limits); // the refusals' own fields (request_limits.zig)
    }
    return data;
}

fn modelReasoning(a: Allocator, srv: *const Server) Allocator.Error!?Value {
    const consumes_effort = std.mem.indexOf(u8, srv.text.templateSource(), "reasoning_effort") != null;
    const thinks = consumes_effort or srv.thinking_switch or srv.effort_levels.len > 0 or srv.think_close.len > 0;
    return if (thinks)
        try reasoningValue(a, srv.config.enable_thinking, srv.thinking_switch, if (consumes_effort) srv.effortFor(null) else null, srv.effort_levels)
    else
        null;
}

/// Discovery extensions report the loaded engine's prompt-plus-reply limit; zero leaves it unspecified.
fn modelValue(a: Allocator, id: []const u8, info: api.Info, created: i64, reasoning: ?Value, inputs: Inputs) Allocator.Error!Value {
    const m = try json.newObject(a);
    try m.put(a, "id", .{ .string = id });
    try m.put(a, "object", .{ .string = "model" });
    try m.put(a, "created", try json.intValue(a, created));
    try m.put(a, "owned_by", .{ .string = "tensorfold" });
    const capabilities = try json.newObject(a);
    inline for (@typeInfo(api.Info.Capability).@"enum".field_names) |name|
        try capabilities.put(a, name, .{ .bool = info.capability(@field(api.Info.Capability, name)) });
    try m.put(a, "capabilities", .{ .object = capabilities });
    const window = info.reported_context_window orelse info.context_window;
    if (window > 0) {
        try m.put(a, "context_length", try json.intValue(a, window));
        try m.put(a, "max_model_len", try json.intValue(a, window));
    }
    if (info.speech) |sp| {
        const speech = try json.newObject(a);
        try speech.put(a, "max_assembled_prompt_rows", try json.intValue(a, sp.max_prompt_tokens));
        try speech.put(a, "max_generated_acoustic_frames", try json.intValue(a, sp.max_frames));
        try speech.put(a, "sample_rate_hz", try json.intValue(a, sp.sample_rate));
        try speech.put(a, "samples_per_acoustic_frame", try json.intValue(a, sp.frame_length));
        try speech.put(a, "max_input_code_points", try json.intValue(a, @import("speech.zig").max_input_chars));
        try m.put(a, "speech", .{ .object = speech });
    }
    if (info.capability(.reasoning)) if (reasoning) |r| try m.put(a, "reasoning", r);
    try m.put(a, "input_types", try inputs.value(a)); // last: the keys before it keep their order and bytes (#3004)
    return .{ .object = m };
}

/// /v1/models' ``reasoning``: the thinking default and the template's levels.
fn reasoningValue(
    a: Allocator,
    enable: bool,
    switchable: bool,
    default: ?[]const u8,
    levels: []const []const u8,
) Allocator.Error!Value {
    const r = try json.newObject(a);
    try r.put(a, "default_enabled", .{ .bool = enable });
    if (default) |e| try r.put(a, "default_effort", .{ .string = e });
    if (levels.len > 0) {
        const named = try a.alloc(Value, levels.len + @intFromBool(switchable));
        for (levels, named[0..levels.len]) |l, *slot| slot.* = .{ .string = l };
        if (switchable) named[levels.len] = .{ .string = "none" };
        try r.put(a, "supported_efforts", .{ .array = named });
    }
    return .{ .object = r };
}

/// Prometheus text, version 0.0.4.
pub fn metrics(srv: *Server, conn: *Conn, a: Allocator) void {
    var out: std.Io.Writer.Allocating = .init(a);
    const snap = srv.load.read(); // read first: it alone decides whether engine values render
    const model_switch = @import("model_switch.zig");
    const between = model_switch.lockRead(srv); // a switch cannot close the engine under this read
    defer model_switch.unlockRead(srv);
    if (between) {
        // a switch holds no resident engine: the stand-in's zeros are no count, and the closed engine is never read
        srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, .{ .healthy = false }, true)) catch return;
    } else if (srv.idle_manager) |m| {
        var status: api.Status = .{};
        var streams: [512]u32 = undefined;
        const stub = m.readStatusParked(srv, &status, &streams); // the manager lock guards the read; no engine write
        const info = m.readInfo(srv);
        const memory = m.readMemory(srv, false);
        // parked: no engine holds counters; the HTTP and process families still render
        if (liveRead(snap, status)) {
            ledgerCounts(&status, snap);
            srv.metrics.render(srv.io, &out.writer, status, streams[0..@min(status.streams, streams.len)], info, memory, info.context_window) catch return;
        } else srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, status, stub)) catch return;
        @import("peer_metrics.zig").write(&out.writer, status) catch return; // a failed pair is unhealthy: either body
        @import("metrics.zig").renderStalls(&out.writer, status) catch return;
    } else {
        var status: api.Status = .{};
        var streams: [512]u32 = undefined;
        srv.engine.status(&status, &streams);
        if (liveRead(snap, status)) {
            ledgerCounts(&status, snap);
            srv.metrics.render(srv.io, &out.writer, status, streams[0..@min(status.streams, streams.len)], srv.info, srv.engine.memory(false), srv.info.context_window) catch return;
        } else srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, status, false)) catch return;
        @import("peer_metrics.zig").write(&out.writer, status) catch return;
        @import("metrics.zig").renderStalls(&out.writer, status) catch return;
    }
    @import("load_metrics.zig").render(&out.writer, snap, .{ .model = srv.config.served_name, .backend = srv.config.identity.backend, .version = srv.config.identity.version }) catch return;
    if (srv.config.admission.enabled()) @import("metrics.zig").renderAdmission(&out.writer, srv.admission.snapshot(srv.io)) catch return;
    if (srv.switch_state) |sw| model_switch.renderMetric(&out.writer, sw) catch return;
    @import("load_metrics.zig").renderConnections(&out.writer, srv.open_connections.load(.acquire)) catch return;
    const body = out.written();
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{body.len}) catch return) catch return;
    conn.finish(body) catch {};
}

/// Whether the scrape reads the engine live: a parked ledger snapshot or an unhealthy host takes the fallback body.
fn liveRead(snap: api.load_ledger.Snapshot, status: api.Status) bool {
    return status.healthy and !snap.parked;
}

test "the scrape reads an engine live only when it is healthy and the ledger snapshot is not parked" {
    var snap: api.load_ledger.Snapshot = .{ .instance = @splat('a'), .start_s = 0, .parked = false, .lanes = 1, .http = @splat(0) };
    try std.testing.expect(liveRead(snap, .{ .healthy = true }));
    try std.testing.expect(!liveRead(snap, .{ .healthy = false })); // stale or closing, resident or not
    snap.parked = true;
    try std.testing.expect(!liveRead(snap, .{ .healthy = true })); // a reload that lands between the two reads
}

/// The ledger's request counts and lane give-ups in place of the status read's, so each name shows one value.
fn ledgerCounts(status: *api.Status, snap: api.load_ledger.Snapshot) void {
    const r = snap.requests orelse return;
    status.running = r.running;
    status.waiting = r.waiting;
    status.preemptions = r.requeued + r.yields;
}

/// The fallback body's counts, never a zero: none when the ledger is parked or the parked stub (`stub`) answered.
fn parkedView(snap: api.load_ledger.Snapshot, status: api.Status, stub: bool) @import("metrics.zig").Metrics.Parked {
    const hide = snap.parked or stub;
    const r = snap.requests orelse return .{ .parked = hide, .running = status.running, .waiting = status.waiting, .generation = status.generation_tokens };
    return .{ .parked = hide, .running = r.running, .waiting = r.waiting, .generation = status.generation_tokens };
}

test "the fallback body hides engine counts the parked stub answered, also while the ledger is not yet parked" {
    const snap: api.load_ledger.Snapshot = .{ .instance = @splat('a'), .start_s = 0, .parked = false, .lanes = 1, .http = @splat(0) };
    try std.testing.expect(parkedView(snap, .{ .healthy = false }, true).parked); // the close: the stub's zeros are no count
    try std.testing.expect(!parkedView(snap, .{ .healthy = false, .running = 2 }, false).parked); // a resident host's last counts
}

pub fn dashboard(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.dashboard) return routes.unknown(conn, a);
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "text/html; charset=utf-8") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{dashboard_page.len}) catch return) catch return;
    conn.finish(dashboard_page) catch {};
}

pub fn stats(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.dashboard) return routes.unknown(conn, a);
    // --allow-switch: between models there is no engine to read; the switch object says where it stands
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv);
    defer model_switch.unlockRead(srv);
    if (held) {
        const sw = srv.switch_state.?;
        const o = json.newObject(a) catch return;
        o.put(a, "status", .{ .string = if (model_switch.healthy(sw)) "switching" else "unavailable" }) catch return;
        o.put(a, "switch", model_switch.object(a, sw) catch return) catch return;
        return routes.sendValue(conn, a, if (model_switch.healthy(sw)) 200 else 503, .{ .object = o });
    }
    var status: api.Status = .{};
    var memory: ?api.Memory = null;
    if (srv.idle_manager) |m| {
        m.readStatus(srv, &status, &.{}); // the manager lock guards both reads against a concurrent park
        memory = m.readMemory(srv, false);
    } else {
        srv.engine.status(&status, &.{});
        memory = srv.engine.memory(false);
    }
    srv.metrics.mutex.lockUncancelable(srv.io);
    const prompt = srv.metrics.prompt;
    const generation = srv.metrics.generation;
    const drafted = srv.metrics.drafted;
    const accepted = srv.metrics.accepted;
    const rounds = srv.metrics.rounds;
    const cached = srv.metrics.cached;
    const median_latency_ms = medianMs(srv.metrics.latency);
    const median_ttft_ms = medianMs(srv.metrics.ttft);
    srv.metrics.mutex.unlock(srv.io);
    var preemptions: u64 = 0;
    var requeued: u64 = 0;
    var work: ?api.load_ledger.Work = null;
    const snap = srv.load.read();
    if (snap.requests != null) {
        preemptions = snap.requests.?.requeued + snap.requests.?.yields;
        requeued = snap.requests.?.requeued;
        work = snap.work;
    }
    const body = stats_snapshot.statsSnapshot(a, status, memory, prompt, generation, drafted, accepted, rounds, cached, preemptions, requeued, work, srv.config.served_name, srv.config.identity.version, srv.config.identity.backend, srv.config.identity.device, median_latency_ms, median_ttft_ms) catch return;
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    @import("draft_kv.zig").put(a, body.object, info.draft_kv) catch return;
    conn.quiet_log = true;
    routes.sendValue(conn, a, 200, body);
}

// A histogram's median in ms: the bucket edge half the observations fall under (+Inf is not reported).
fn medianMs(h: @import("metrics.zig").Histogram) ?f64 {
    if (h.n == 0) return null;
    const half = (h.n + 1) / 2;
    var seen: u64 = 0;
    for (h.counts, 0..) |count, i| {
        seen += count;
        if (seen >= half) {
            if (i < @import("metrics.zig").buckets.len) return @import("metrics.zig").buckets[i] * 1000;
            return null;
        }
    }
    return null;
}

const dashboard_page = @embedFile("dashboard.html");

test "model discovery reports fitted engine context equally for its served name and aliases" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const info: api.Info = .{ .context_window = 8192, .context_fitted = true };
    for ([_][]const u8{ "served-model", "model-alias" }) |id| {
        const value = try modelValue(arena.allocator(), id, info, 123, null, .{});
        try std.testing.expectEqualStrings(id, value.get("id").?.string);
        try std.testing.expectEqual(@as(i64, 8192), value.get("context_length").?.int64().?);
        try std.testing.expectEqual(value.get("context_length").?.int64(), value.get("max_model_len").?.int64());
        try std.testing.expectEqual(@as(i64, 123), value.get("created").?.int64().?);
    }
}

test "model discovery omits an unspecified context and preserves the full u32 limit" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const unlimited = try modelValue(arena.allocator(), "model", .{}, 0, null, .{});
    try std.testing.expect(unlimited.get("context_length") == null);
    try std.testing.expect(unlimited.get("max_model_len") == null);
    const bounded = try modelValue(arena.allocator(), "model", .{ .context_window = std.math.maxInt(u32) }, 0, null, .{});
    try std.testing.expectEqual(@as(i64, std.math.maxInt(u32)), bounded.get("max_model_len").?.int64().?);
}

test "model discovery distinguishes speech row and frame budgets from context" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const info: api.Info = .{ .context_window = 8192, .speech = .{
        .max_prompt_tokens = 4095,
        .max_frames = 4096,
        .sample_rate = 44100,
        .frame_length = 2048,
    } };
    for ([_][]const u8{ "served", "alias" }) |id| {
        const value = try modelValue(a, id, info, 0, null, .{});
        const speech = value.get("speech").?;
        try std.testing.expectEqual(@as(i64, 4095), speech.get("max_assembled_prompt_rows").?.int64().?);
        try std.testing.expectEqual(@as(i64, 4096), speech.get("max_generated_acoustic_frames").?.int64().?);
        try std.testing.expectEqual(@as(i64, 44100), speech.get("sample_rate_hz").?.int64().?);
        try std.testing.expectEqual(@as(i64, 2048), speech.get("samples_per_acoustic_frame").?.int64().?);
        try std.testing.expectEqual(@as(i64, 4096), speech.get("max_input_code_points").?.int64().?);
        try std.testing.expectEqual(@as(i64, 8192), value.get("context_length").?.int64().?);
    }
    const text_only = try modelValue(a, "text", .{ .context_window = 8192 }, 0, null, .{});
    try std.testing.expect(text_only.get("speech") == null);
}

test "model discovery adds reasoning to an entry only when the model has it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plain = try modelValue(a, "model", .{}, 0, null, .{});
    try std.testing.expect(plain.get("reasoning") == null);
    const thinking = try modelValue(a, "model", .{}, 0, try reasoningValue(a, true, true, null, &.{"low"}), .{});
    try std.testing.expect(thinking.get("reasoning").?.get("default_enabled").?.bool);
}

test "model discovery lists the template's levels, and none only behind a thinking switch" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const qwen = try reasoningValue(a, true, true, null, &.{ "xhigh", "medium", "low" });
    const listed = qwen.get("supported_efforts").?.array;
    try std.testing.expectEqual(@as(usize, 4), listed.len);
    const want = [_][]const u8{ "xhigh", "medium", "low", "none" };
    for (want, listed) |name, v| try std.testing.expectEqualStrings(name, v.string);
    const glm = try reasoningValue(a, true, false, null, &.{ "max", "high", "low" });
    try std.testing.expectEqual(@as(usize, 3), glm.get("supported_efforts").?.array.len);
    const bare = try reasoningValue(a, true, true, null, &.{});
    try std.testing.expect(bare.get("supported_efforts") == null);
}

test "model discovery names a default effort only when the server was started with one" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const levels = [_][]const u8{ "xhigh", "medium", "low" };
    const plain = try reasoningValue(a, true, true, null, &levels);
    try std.testing.expect(plain.get("default_effort") == null);
    try std.testing.expect(plain.get("default_enabled").?.bool);
    const started = try reasoningValue(a, false, true, "low", &levels);
    try std.testing.expectEqualStrings("low", started.get("default_effort").?.string);
    try std.testing.expect(!started.get("default_enabled").?.bool);
}

test "model discovery respects the loaded engine's reasoning refusal despite template markers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const template = try reasoningValue(a, true, true, "low", &.{ "low", "high" });
    for ([_][]const u8{ "ocr", "scorer", "alias" }) |id| {
        const loaded = try modelValue(a, id, .{ .reasoning = false }, 0, template, .{});
        try std.testing.expect(loaded.get("reasoning") == null);
    }
    const text = try modelValue(a, "text", .{ .reasoning = true }, 0, template, .{});
    try std.testing.expect(text.get("reasoning").?.get("default_enabled").?.bool);
}

test "Nemotron window: model discovery reports the real fallback" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var info: api.Info = .{};
    info.reported_context_window = @import("nemotron_limits").reported(0, @import("nemotron_limits").positions(0));
    const value = try modelValue(arena.allocator(), "model", info, 0, null, .{});
    try std.testing.expect(value.get("context_length") != null);
    try std.testing.expectEqual(@as(i64, 262193), value.get("context_length").?.int64().?);
    try std.testing.expectEqual(value.get("context_length").?.int64(), value.get("max_model_len").?.int64());
    try std.testing.expectEqual(@as(u32, 0), info.context_window);
}

const EffortEngine = struct {
    fn info(_: *anyopaque) api.Info {
        return .{};
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
    fn engine(ctx: *anyopaque) api.Engine {
        return .{ .ctx = ctx, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
};

test "model discovery keeps an unquoted reasoning effort that the actual renderer consumes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "{% if enable_thinking %}Reasoning: {{ reasoning_effort }}{% else %}Reasoning off{% endif %}", "Reasoning: {{ reasoning_effort }}", "{{ 'H' if enable_thinking else 'O' }}" }) |source| {
        var f = try @import("hf_eos_fixture.zig").Fixture.init(a, std.testing.io, null);
        defer f.deinit();
        try f.tmp.dir.writeFile(std.testing.io, .{ .sub_path = "chat_template.jinja", .data = source });
        var problem: []const u8 = "";
        const hf = try @import("hf_text.zig").HfText.load(a, std.testing.io, f.path, null, a, &problem);
        defer hf.deinit();
        for ([_]?[]const u8{ "high", "max", "minimal", null }) |configured| {
            var ctx: u8 = 0;
            const srv = try Server.init(a, std.testing.io, EffortEngine.engine(&ctx), hf.text(), .{
                .served_name = "model",
                .model_ids = &.{"model"},
                .enable_thinking = true,
                .reasoning_effort = configured,
                .use_drafts = false,
            }, null);
            defer srv.deinit();
            try std.testing.expectEqual(@as(usize, 0), srv.effort_levels.len);
            const rendered = try hf.text().render(a, try @import("control_tokens_fixture.zig").messages(a, "H"), .{
                .enable_thinking = true,
                .reasoning_effort = srv.effortFor(null),
            }, &problem);
            const reason = (try modelReasoning(a, srv)) orelse return error.MissingReasoningMetadata;
            if (configured != null and std.mem.indexOf(u8, source, "reasoning_effort") != null) {
                const expected = srv.effortFor(null).?;
                try std.testing.expectEqualStrings(try std.fmt.allocPrint(a, "Reasoning: {s}", .{expected}), rendered.text);
                try std.testing.expect(reason.get("default_effort") != null);
                try std.testing.expectEqualStrings(expected, reason.get("default_effort").?.string);
            } else try std.testing.expect(reason.get("default_effort") == null);
            try std.testing.expect(reason.get("supported_efforts") == null);
        }
    }
}

test "model discovery exposes engine capability booleans for every served name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const info: api.Info = .{ .structures = true, .greedy_only = true, .logprobs = false, .penalties = false };
    for ([_][]const u8{ "primary", "alias" }) |id| {
        const entry = try modelValue(a, id, info, 0, null, .{});
        const flags = entry.get("capabilities") orelse return error.TestExpectedCapabilities;
        try std.testing.expect(flags.get("structures").?.bool);
        try std.testing.expect(flags.get("greedy_only").?.bool);
        try std.testing.expect(!flags.get("logprobs").?.bool);
        try std.testing.expect(!flags.get("penalties").?.bool);
        try std.testing.expect(!flags.get("vision").?.bool);
        inline for (@typeInfo(api.Info).@"struct".field_names) |name| if (@FieldType(api.Info, name) == bool) {
            try std.testing.expectEqual(@field(info, name), flags.get(name).?.bool);
        };
    }
}

test "model discovery capability and logprob admission use one loaded flag" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = (try json.parse(a, "{\"logprobs\":true}")).ok;
    for ([_]bool{ false, true }) |supported| {
        const info: api.Info = .{ .logprobs = supported };
        const entry = try modelValue(a, "model", info, 0, null, .{});
        const published = entry.get("capabilities").?.get("logprobs").?.bool;
        var cx: @import("errors.zig").Cx = .{ .a = a };
        const got = @import("fields.zig").probabilityOptions(&cx, body, info.capability(.logprobs));
        if (published) {
            try std.testing.expectEqual(@as(?u8, 0), try got);
        } else {
            try std.testing.expectError(error.Refused, got);
            try std.testing.expectEqual(@as(u16, 400), cx.status());
        }
    }
}

test "model discovery publishes the thinking facts last in its one capabilities object, after the engine's flags" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const entry_keys = [_][]const u8{ "id", "object", "created", "owned_by", "capabilities", "context_length", "max_model_len", "input_types" };
    for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true }, .{ true, true } }) |facts| {
        const info: api.Info = .{ .context_window = 8, .thinking_switch = facts[0], .thinking_applicable = facts[1] };
        const entry = try modelValue(a, "model", info, 0, null, .{});
        try std.testing.expectEqual(entry_keys.len, entry.object.count());
        for (entry_keys, entry.object.keys()) |want, got| try std.testing.expectEqualStrings(want, got);
        const flags = entry.get("capabilities").?.object;
        const names = @typeInfo(api.Info.Capability).@"enum".field_names;
        try std.testing.expectEqual(names.len, flags.count());
        for (names, flags.keys()) |want, got| try std.testing.expectEqualStrings(want, got);
        try std.testing.expectEqualStrings("rerank", flags.keys()[names.len - 3]);
        try std.testing.expectEqualStrings("thinking_switch", flags.keys()[names.len - 2]);
        try std.testing.expectEqualStrings("thinking_applicable", flags.keys()[names.len - 1]);
        try std.testing.expectEqual(info.capability(.thinking_switch), flags.get("thinking_switch").?.bool);
        try std.testing.expectEqual(info.capability(.thinking_applicable), flags.get("thinking_applicable").?.bool);
    }
}
