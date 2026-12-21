//! Model discovery and the benchmark manifest (#4816): one generation's listing and the switch-aware manifest.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const routes = @import("routes.zig");
const pyrepr = @import("pyrepr.zig");
const percentDecode = @import("tool_kinds.zig").percentDecode;
const manifest = @import("benchmark_manifest.zig");
const model_switch = @import("model_switch.zig");
const model_switch_install = @import("model_switch_install.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Inputs = @import("input_types.zig").Inputs;
const ManifestParts = struct {
    dir: []const u8,
    version: []const u8,
    backend: []const u8,
    env: *const std.process.Environ.Map,
    loaded: api.Benchmark,
    switch_obj: ?Value = null,
    healthy: bool = true,
};

pub fn manifestRoute(srv: *Server, conn: *Conn, a: Allocator) !void {
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    // an empty map lives in this frame: the parts below only borrow it, and it outlives them all
    const none: std.process.Environ.Map = .init(a);
    const env: *const std.process.Environ.Map = srv.config.environ orelse &none;
    _ = model_switch.lockRead(srv);
    const built = manifestParts(srv, a, env);
    model_switch.unlockRead(srv);
    const p = try built;
    if (p.switch_obj) |switch_obj| {
        const o = try json.newObject(a);
        try o.put(a, "status", .{ .string = if (p.healthy) "switching" else "unavailable" });
        try o.put(a, "switch", switch_obj);
        return routes.sendValue(conn, a, 503, .{ .object = o });
    }
    routes.sendValue(conn, a, 200, try manifest.serveDocument(a, srv.io, p.env, p.version, p.backend, p.dir, p.loaded));
}

/// The caller holds the switch's read lock: the state is checked before a field of the served model is copied.
fn manifestParts(srv: *Server, a: Allocator, env: *const std.process.Environ.Map) !ManifestParts {
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) return .{
        .dir = "",
        .version = srv.config.identity.version,
        .backend = srv.config.identity.backend,
        .env = env,
        .loaded = .{},
        .switch_obj = try model_switch.object(a, sw),
        .healthy = model_switch_install.healthy(sw),
    };
    const loaded = if (srv.idle_manager) |m| try m.readBenchmark(srv, a) else try api.Benchmark.copy(a, srv.info);
    return .{
        .dir = try a.dupe(u8, srv.config.model_dir),
        .version = srv.config.identity.version,
        .backend = srv.config.identity.backend,
        .env = env,
        .loaded = loaded,
    };
}

pub fn models(srv: *Server, conn: *Conn, a: Allocator) !void {
    // --allow-switch: the listing names the served model only while READY, from one coherent read
    _ = model_switch.lockRead(srv);
    const built = modelsBody(srv, a);
    model_switch.unlockRead(srv);
    routes.sendValue(conn, a, 200, try built);
}

fn modelsBody(srv: *Server, a: Allocator) !json.Value {
    const o = try json.newObject(a);
    try o.put(a, "object", .{ .string = "list" });
    const ids = if (srv.switch_state) |sw| model_switch.modelIds(sw) else srv.config.model_ids;
    try o.put(a, "data", .{ .array = try entries(srv, a, ids) });
    return .{ .object = o };
}

/// GET /v1/models/{id}: the listing's entry for a served id or alias, `raw` percent-decoded; else 404 model_not_found.
pub fn model(srv: *Server, conn: *Conn, a: Allocator, raw: []const u8) !void {
    _ = model_switch.lockRead(srv);
    const built = modelBody(srv, a, raw);
    model_switch.unlockRead(srv);
    const one = try built;
    routes.sendValue(conn, a, one.code, one.value);
}

pub const One = struct { code: u16, value: Value };

fn modelBody(srv: *Server, a: Allocator, raw: []const u8) !One {
    if (srv.switch_state) |sw| if (model_switch.switching(sw)) {
        // the listing is empty while a switch runs: a lookup answers the same wait, never a stale id
        const o = try json.newObject(a);
        try o.put(a, "status", .{ .string = if (model_switch_install.healthy(sw)) "switching" else "unavailable" });
        try o.put(a, "switch", try model_switch.object(a, sw));
        return .{ .code = 503, .value = .{ .object = o } };
    };
    const id = (try percentDecode(a, raw)) orelse raw; // a % that escapes no hex pair is read as written
    for (srv.config.model_ids) |known| {
        if (std.mem.eql(u8, known, id)) return .{ .code = 200, .value = (try entries(srv, a, &.{known}))[0] };
    }
    const err = try json.newObject(a);
    try err.put(a, "message", .{ .string = try std.fmt.allocPrint(a, "model {s} is not served here", .{try pyrepr.repr(a, .{ .string = id })}) });
    try err.put(a, "type", .{ .string = "invalid_request_error" });
    try err.put(a, "param", .{ .string = "model" });
    try err.put(a, "code", .{ .string = "model_not_found" });
    const o = try json.newObject(a);
    try o.put(a, "error", .{ .object = err });
    return .{ .code = 404, .value = .{ .object = o } };
}

/// The discovery entries for `ids`, as the listing and the one-model route both send them.
pub fn entries(srv: *Server, a: Allocator, ids: []const []const u8) ![]Value {
    const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    const created = std.Io.Clock.real.now(srv.io).toSeconds();
    const data = try a.alloc(Value, ids.len);
    const reasoning = try modelReasoning(a, srv);
    const limits = try @import("request_limits.zig").Limits.of(info, srv.config.default_max_tokens).value(a);
    for (ids, data) |id, *slot| {
        slot.* = try modelValue(a, id, info, created, reasoning, .of(info.vision, srv.video_decoder, info.audio != null));
        try slot.get("capabilities").?.object.put(a, "limits", limits);
    }
    return data;
}

pub fn modelReasoning(a: Allocator, srv: *const Server) Allocator.Error!?Value {
    const consumes_effort = std.mem.indexOf(u8, srv.text.templateSource(), "reasoning_effort") != null;
    const thinks = consumes_effort or srv.thinking_switch or srv.effort_levels.len > 0 or srv.think_close.len > 0;
    return if (thinks)
        try reasoningValue(a, srv.config.enable_thinking, srv.thinking_switch, if (consumes_effort) srv.effortFor(null) else null, srv.effort_levels)
    else
        null;
}

/// Discovery extensions report the loaded engine's prompt-plus-reply limit; zero leaves it unspecified.
pub fn modelValue(a: Allocator, id: []const u8, info: api.Info, created: i64, reasoning: ?Value, inputs: Inputs) Allocator.Error!Value {
    const m = try json.newObject(a);
    try m.put(a, "id", .{ .string = id });
    try m.put(a, "object", .{ .string = "model" });
    try m.put(a, "created", try json.intValue(a, created));
    try m.put(a, "owned_by", .{ .string = "tensorfold" });
    const capabilities = try json.newObject(a);
    inline for (@typeInfo(api.Info.Capability).@"enum".field_names) |name| {
        const enabled = info.capability(@field(api.Info.Capability, name));
        const omit_when_off = std.mem.eql(u8, name, "prefill_anchor") or std.mem.eql(u8, name, "music");
        if (!omit_when_off or enabled)
            try capabilities.put(a, name, .{ .bool = enabled });
    }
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
    if (info.music) |mu| {
        const music = try json.newObject(a);
        try music.put(a, "sample_rate_hz", try json.intValue(a, mu.sample_rate));
        try music.put(a, "channels", try json.intValue(a, mu.channels));
        try music.put(a, "max_duration_seconds", try json.intValue(a, mu.max_duration_s));
        try music.put(a, "default_steps", try json.intValue(a, mu.default_steps));
        try music.put(a, "default_loop_depth", try json.intValue(a, mu.default_loop_depth));
        try music.put(a, "has_drafter", .{ .bool = mu.has_drafter });
        try m.put(a, "music", .{ .object = music });
    }
    if (info.capability(.reasoning)) if (reasoning) |r| try m.put(a, "reasoning", r);
    try m.put(a, "input_types", try inputs.value(a)); // last: the keys before it keep their order and bytes (#3004)
    return .{ .object = m };
}

/// /v1/models' ``reasoning``: the thinking default and the template's levels.
pub fn reasoningValue(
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
