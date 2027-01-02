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
const model_switch_install = @import("model_switch_install.zig");
const model_switch = @import("model_switch.zig");

/// With keys on, health names nothing about the model.
pub fn health(srv: *Server, conn: *Conn, a: Allocator) !void {
    const keyed = if (srv.keys) |keys| keys.enabled() else false;
    if (srv.draining.load(.seq_cst) and keyed) return routes.sendDraining(conn, "{\"status\": \"draining\"}");
    // draining: the engine is not asked, it may be stopping
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, try std.fmt.allocPrint(a, "{{\"status\": \"draining\", \"requests_in_progress\": {d}}}", .{srv.generating.load(.seq_cst)}));
    var code: u16 = 200;
    var bare: ?[]const u8 = null;
    var body: ?json.Value = null;
    {
        const held = model_switch.lockRead(srv);
        defer model_switch.unlockRead(srv);
        if (held) {
            const sw = srv.switch_state.?;
            // a keyed /health names nothing about the model in any state, a switch's included (#4816)
            if (keyed) bare = if (model_switch_install.healthy(sw)) "{\"status\": \"ok\"}" else "{\"status\": \"unavailable\"}" else body = try switchHealth(a, srv, sw);
            code = if (model_switch_install.healthy(sw)) 200 else 503;
        } else {
            var status: api.Status = .{};
            if (srv.idle_manager) |m| {
                m.readStatus(srv, &status, &.{}); // the manager lock guards the read: no closed-engine race with a park
            } else srv.engine.status(&status, &.{});
            if (!status.healthy) {
                code = 503;
                bare = "{\"status\": \"unavailable\"}";
                if (!keyed) if (status.failure) |why| {
                    const o = try json.newObject(a);
                    try o.put(a, "status", .{ .string = "unavailable" });
                    try o.put(a, "error", .{ .string = why });
                    body = .{ .object = o };
                    bare = null;
                };
            } else if (keyed) bare = "{\"status\": \"ok\"}" else {
                body = try openHealth(srv, a, false);
                code = if (std.mem.eql(u8, body.?.strField("status") orelse "", "ok")) 200 else 503;
            }
        }
    }
    // the slow part is the reply itself: it never holds the switch's lock
    if (bare) |b| return conn.sendJson(code, b);
    routes.sendValue(conn, a, code, body orelse return);
}

/// Dynamic engine & MongrelKV capability discovery (`GET /props`).
pub fn propsValue(srv: *Server, a: Allocator) !Value {
    const info: api.Info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    const raw_arch: api.mongrelkv.EngineArch = if (api.mongrelkv.build_enabled) info.mongrel_kv_arch else .none;
    const arch: api.mongrelkv.EngineArch = if (raw_arch.supportsLossless()) raw_arch else .none;
    const enabled = api.mongrelkv.build_enabled and srv.config.mongrel_kv.enabled() and arch != .none;
    const o = try json.newObject(a);
    try o.put(a, "model", .{ .string = srv.config.served_name });
    try o.put(a, "context_window", try json.intValue(a, info.context_window));
    try o.put(a, "supports_mongrel_kv", .{ .bool = arch != .none });
    try o.put(a, "supports_mongrel_kv_hybrid", .{ .bool = arch.isHybrid() });
    try o.put(a, "mongrel_kv_enabled", .{ .bool = enabled });
    try o.put(a, "mongrel_kv_arch", .{ .string = arch.name() });
    try o.put(a, "mongrel_kv_format", .{ .string = arch.formatName() });
    return .{ .object = o };
}

pub fn props(srv: *Server, conn: *Conn, a: Allocator) !void {
    const body = blk: {
        const held = model_switch.lockRead(srv);
        defer model_switch.unlockRead(srv);
        if (held) return conn.sendJson(503, "{\"error\":{\"message\":\"engine is switching models\"}}");
        break :blk try propsValue(srv, a);
    };
    routes.sendValue(conn, a, 200, body);
}

/// The open health body while a model switch runs; the caller holds the switch's lock.
fn switchHealth(a: Allocator, srv: *Server, sw: *@import("model_switch.zig").Switch) !json.Value {
    const ok = model_switch_install.healthy(sw);
    const o = try json.newObject(a);
    try o.put(a, "status", .{ .string = if (ok) "ok" else "unavailable" });
    try o.put(a, "model", .{ .string = if (sw.gen) |g| g.name else "" });
    const live_body = try json.newObject(a);
    try live_body.put(a, "requests_in_progress", try json.intValue(a, srv.generating.load(.seq_cst)));
    try o.put(a, "live", .{ .object = live_body });
    try o.put(a, "switch", try model_switch.object(a, sw));
    return .{ .object = o };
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
    // the policy names the engine's own memory, which a park or reload frees: the reply keeps its own copy
    if (info_early.policy.len > 0) try o.put(a, "policy", .{ .string = try a.dupe(u8, info_early.policy) });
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
    if (try @import("serve_capacity.zig").object(a, info_early, srv.config.queue_depth)) |c| try o.put(a, "capacity", c);
    // --allow-switch: the compact switch object is additive to this detailed body; keyed health stays {"status": "ok"}
    if (srv.switch_state) |sw| try o.put(a, "switch", try @import("model_switch.zig").object(a, sw));
    if (srv.tier_residency_status) |tr| try @import("tier_residency_health.zig").attach(a, o, tr);
    const ident = srv.config.identity;
    for ([_][2][]const u8{
        .{ "version", ident.version },
        .{ "backend", ident.backend },
        .{ "device", ident.device },
    }) |field|
        if (field[1].len > 0) try o.put(a, field[0], .{ .string = field[1] });
    if (srv.config.environ) |env|
        if (env.get("TF_CUDA_ROUND_HEALTH_NONCE")) |nonce|
            try o.put(a, "nonce", .{ .string = nonce });
    return .{ .object = o };
}

/// The manifest's inputs, taken under the switch's lock: the folder and engine facts, never the document's slow reads.
const discovery = @import("status_models.zig");
const One = @import("status_models.zig").One;
const modelReasoning = discovery.modelReasoning;
const modelValue = discovery.modelValue;
const reasoningValue = discovery.reasoningValue;
pub const manifestRoute = discovery.manifestRoute;
pub const models = @import("status_models.zig").models;
pub const model = @import("status_models.zig").model;

pub fn metrics(srv: *Server, conn: *Conn, a: Allocator) void {
    var out: std.Io.Writer.Allocating = .init(a);
    const between = model_switch.lockRead(srv); // a switch cannot close the engine under this read
    const snap = srv.load.read(); // read under the same lock: the counters and the name are one generation
    const rendered = scrape(srv, &out, snap, between);
    model_switch.unlockRead(srv);
    if (!rendered) return;
    conn.startResponse(200, null) catch return;
    conn.addHeader("Content-Type", "text/plain; version=0.0.4; charset=utf-8") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{out.written().len}) catch return) catch return;
    conn.finish(out.written()) catch {};
}

/// The whole scrape body, built under the switch's lock; false: out of memory (the caller returns).
fn scrape(srv: *Server, out: *std.Io.Writer.Allocating, snap: api.load_ledger.Snapshot, between: bool) bool {
    if (between) {
        // a switch holds no resident engine: the stand-in's zeros are no count, and the closed engine is never read
        srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, .{ .healthy = false }, true)) catch return false;
    } else if (srv.idle_manager) |m| {
        var status: api.Status = .{};
        var streams: [512]u32 = undefined;
        const stub = m.readStatusParked(srv, &status, &streams); // the manager lock guards the read; no engine write
        const info = m.readInfo(srv);
        const memory = m.readMemory(srv, false);
        // parked: no engine holds counters; the HTTP and process families still render
        if (liveRead(snap, status)) {
            ledgerCounts(&status, snap);
            srv.metrics.render(srv.io, &out.writer, status, streams[0..@min(status.streams, streams.len)], info, memory, info.context_window) catch return false;
        } else srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, status, stub)) catch return false;
        @import("peer_metrics.zig").write(&out.writer, status) catch return false;
        @import("metrics.zig").renderStalls(&out.writer, status) catch return false;
    } else {
        var status: api.Status = .{};
        var streams: [512]u32 = undefined;
        srv.engine.status(&status, &streams);
        if (liveRead(snap, status)) {
            ledgerCounts(&status, snap);
            srv.metrics.render(srv.io, &out.writer, status, streams[0..@min(status.streams, streams.len)], srv.info, srv.engine.memory(false), srv.info.context_window) catch return false;
        } else srv.metrics.renderParked(srv.io, &out.writer, parkedView(snap, status, false)) catch return false;
        @import("peer_metrics.zig").write(&out.writer, status) catch return false;
        @import("metrics.zig").renderStalls(&out.writer, status) catch return false;
    }
    const name = if (srv.switch_state) |sw| if (sw.gen) |g| g.name else srv.config.served_name else srv.config.served_name;
    @import("load_metrics.zig").render(&out.writer, snap, .{ .model = name, .backend = srv.config.identity.backend, .version = srv.config.identity.version }) catch return false;
    if (srv.config.admission.enabled()) @import("metrics.zig").renderAdmission(&out.writer, srv.admission.snapshot(srv.io)) catch return false;
    if (srv.switch_state) |sw| model_switch.renderMetric(&out.writer, sw) catch return false;
    @import("load_metrics.zig").renderConnections(&out.writer, srv.open_connections.load(.acquire)) catch return false;
    @import("session_park_live.zig").render(srv, &out.writer, !between) catch return false;
    return true;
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
    status.prefilling = r.prefilling;
    status.decoding = r.decoding;
    status.waiting = r.waiting;
    status.preemptions = r.requeued + r.yields;
}

/// The fallback body's counts, never a zero: none when the ledger is parked or the parked stub (`stub`) answered.
fn parkedView(snap: api.load_ledger.Snapshot, status: api.Status, stub: bool) @import("metrics.zig").Metrics.Parked {
    const hide = snap.parked or stub;
    const r = snap.requests orelse return .{ .parked = hide, .running = status.running, .prefilling = status.prefilling, .decoding = status.decoding, .waiting = status.waiting, .generation = status.generation_tokens };
    return .{ .parked = hide, .running = r.running, .prefilling = r.prefilling, .decoding = r.decoding, .waiting = r.waiting, .generation = status.generation_tokens };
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
    @import("page_headers.zig").add(conn, "frame-ancestors 'none'") catch return;
    var len: [24]u8 = undefined;
    conn.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{dashboard_page.len}) catch return) catch return;
    conn.finish(dashboard_page) catch {};
}

pub fn stats(srv: *Server, conn: *Conn, a: Allocator) void {
    if (!srv.config.dashboard) return routes.unknown(conn, a);
    // --allow-switch: between models there is no engine to read; the switch object says where it stands
    _ = model_switch.lockRead(srv);
    const built = statsBody(srv, a);
    model_switch.unlockRead(srv);
    const one = built catch return;
    conn.quiet_log = true;
    routes.sendValue(conn, a, one.code, one.value);
}

/// The dashboard snapshot, built under the switch's lock so its counters and name are one generation.
fn statsBody(srv: *Server, a: Allocator) !One {
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        const o = try json.newObject(a);
        try o.put(a, "status", .{ .string = if (model_switch_install.healthy(sw)) "switching" else "unavailable" });
        try o.put(a, "switch", try model_switch.object(a, sw));
        return .{ .code = if (model_switch_install.healthy(sw)) 200 else 503, .value = .{ .object = o } };
    };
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
    const name = if (srv.switch_state) |sw| if (sw.gen) |g| g.name else srv.config.served_name else srv.config.served_name;
    const body = try stats_snapshot.statsSnapshot(a, status, memory, prompt, generation, drafted, accepted, rounds, cached, preemptions, requeued, work, name, srv.config.identity.version, srv.config.identity.backend, srv.config.identity.device, median_latency_ms, median_ttft_ms);
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    try @import("draft_kv.zig").put(a, body.object, info.draft_kv);
    return .{ .code = 200, .value = body };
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

test "model discovery exposes flags and omits a disabled anchor for every served name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |anchor| for ([_][]const u8{ "primary", "alias" }) |id| {
        const info: api.Info = .{ .structures = true, .greedy_only = true, .logprobs = false, .penalties = false, .prefill_anchor = anchor };
        const entry = try modelValue(a, id, info, 0, null, .{});
        const flags = entry.get("capabilities") orelse return error.TestExpectedCapabilities;
        try std.testing.expect(flags.get("structures").?.bool);
        try std.testing.expect(flags.get("greedy_only").?.bool);
        try std.testing.expect(!flags.get("logprobs").?.bool);
        try std.testing.expect(!flags.get("penalties").?.bool);
        try std.testing.expect(!flags.get("vision").?.bool);
        inline for (@typeInfo(api.Info).@"struct".field_names) |name| if (@FieldType(api.Info, name) == bool) {
            if (comptime std.mem.eql(u8, name, "prefill_anchor")) {
                if (anchor) try std.testing.expect(flags.get(name).?.bool) else try std.testing.expect(flags.get(name) == null);
            } else try std.testing.expectEqual(@field(info, name), flags.get(name).?.bool);
        };
    };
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
    for ([_]bool{ false, true }) |anchor| for ([_][2]bool{ .{ false, false }, .{ true, false }, .{ false, true }, .{ true, true } }) |facts| {
        const info: api.Info = .{ .context_window = 8, .thinking_switch = facts[0], .thinking_applicable = facts[1], .prefill_anchor = anchor };
        const entry = try modelValue(a, "model", info, 0, null, .{});
        try std.testing.expectEqual(entry_keys.len, entry.object.count());
        for (entry_keys, entry.object.keys()) |want, got| try std.testing.expectEqualStrings(want, got);
        const flags = entry.get("capabilities").?.object;
        const names = @typeInfo(api.Info.Capability).@"enum".field_names;
        try std.testing.expectEqual(names.len - @intFromBool(!anchor), flags.count());
        var at: usize = 0;
        for (names) |want| {
            if (!anchor and std.mem.eql(u8, want, "prefill_anchor")) continue;
            try std.testing.expectEqualStrings(want, flags.keys()[at]);
            at += 1;
        }
        try std.testing.expectEqualStrings("rerank", flags.keys()[flags.count() - 3]);
        try std.testing.expectEqualStrings("thinking_switch", flags.keys()[flags.count() - 2]);
        try std.testing.expectEqualStrings("thinking_applicable", flags.keys()[flags.count() - 1]);
        try std.testing.expectEqual(info.capability(.thinking_switch), flags.get("thinking_switch").?.bool);
        try std.testing.expectEqual(info.capability(.thinking_applicable), flags.get("thinking_applicable").?.bool);
    };
}

test "security: keyed unavailable health suppresses status.failure while unkeyed preserves it" {
    const auth = @import("auth.zig");
    const ht = @import("health_test.zig");
    const listener = @import("listener.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(std.testing.allocator, &.{ht.key}, "", null, false, &problem);
    defer keys.deinit();
    for ([_]bool{ true, false }) |keyed| {
        var engine: ht.Idle = .{ .healthy = false, .failure = "internal backend fault" };
        var text: ht.Bytes = .{};
        const srv = try Server.init(std.testing.allocator, std.testing.io, engine.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, if (keyed) &keys else null);
        defer srv.deinit();
        const lis = try listener.Listener.open(.{ .ip4 = .loopback(0) });
        defer lis.close();
        var stop: std.atomic.Value(bool) = .init(false);
        const accept = try std.Thread.spawn(.{}, Server.serve, .{ srv, lis, &stop });
        defer ht.quiesce(srv, &stop, accept);
        for ([_][]const u8{ ht.health_open, ht.health_keyed }) |req| {
            const reply = try ht.exchange(a, lis.port(), req);
            try std.testing.expect(std.mem.startsWith(u8, reply, "HTTP/1.1 503 "));
            const body = try ht.bodyOf(reply);
            if (keyed) try std.testing.expectEqualStrings("{\"status\": \"unavailable\"}", body) else try std.testing.expect(std.mem.indexOf(u8, body, "internal backend fault") != null);
        }
    }
}
