//! `GET /v1/capabilities`: Antseed engine capability discovery (backend, capacity, witness, E2E v4, TF-ACT/v1).
const std = @import("std");
const api = @import("engine_api");
const routes = @import("routes.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;

pub const path = "/v1/capabilities";

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Normalizes a TensorFold backend string to its Antseed capability identifier.
pub fn normalizeBackend(raw: []const u8) []const u8 {
    if (containsIgnoreCase(raw, "metal") or containsIgnoreCase(raw, "mlx")) return "mlx_tf";
    if (containsIgnoreCase(raw, "cuda")) return "cuda";
    if (containsIgnoreCase(raw, "vulkan")) return "vulkan_tf";
    return if (raw.len > 0) raw else "cpu";
}

/// Computes available device memory in MiB from `limit - active` (clamped >= 0), or `0` if unknown.
pub fn freeMemMib(device: ?api.Memory) u64 {
    const mem = device orelse return 0;
    const limit = mem.limit orelse return 0;
    return (limit -| mem.active) / (1024 * 1024);
}

/// Matches `status_routes.zig`'s model reasoning detection AND `srv.config.enable_thinking`.
pub fn thinkingSupported(srv: *const Server, info: api.Info) bool {
    if (!srv.config.enable_thinking or !info.capability(.reasoning)) return false;
    const consumes_effort = std.mem.indexOf(u8, srv.text.templateSource(), "reasoning_effort") != null;
    return consumes_effort or srv.thinking_switch or srv.effort_levels.len > 0 or srv.think_close.len > 0;
}

/// True when prompt cache / radix prefix reuse is active, salt-isolated, and not disabled by a zero budget plan.
pub fn sessionKvCache(info: api.Info, status: api.Status) bool {
    if (info.prompt_cache_plan) |plan| {
        if (plan.explicit_budget and plan.budget_bytes == 0) return false;
    }
    return info.capability(.cache_salt) and (info.prompt_cache or status.prompt_cache != null);
}

/// True when running with zero disk logging/journaling/persistence and no outbound web/media fetches.
pub fn isConfidential(srv: *const Server) bool {
    return srv.config.request_log == null and
        srv.config.journal == null and
        !srv.config.saved_conversations and
        srv.config.compact_memory == null and
        srv.config.slide_graph == null and
        srv.recall == null and
        !srv.config.cortheon and
        !srv.config.vision_urls;
}

pub const Snapshot = struct {
    backend: []const u8,
    max_parallel: u32,
    context_tokens: u32,
    thinking_supported: bool,
    session_kv_cache: bool,
    confidential: bool,
    execution_witness: bool,
    e2e_v4: bool,
    e2e_v4_key_exchange: bool,
    tf_act_v1: bool,
    tf_act_v1_codec: bool,
    forge_execute: bool,
    swarm_stage: ?u16 = null,
    swarm_final_stage: ?bool = null,
    swarm_layer_start: ?u32 = null,
    swarm_layer_end: ?u32 = null,
    free_mem_mib: u64,
    device: []const u8,
    version: []const u8,
};

pub fn snapshot(srv: *Server) Snapshot {
    const info: api.Info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
    var status: api.Status = .{};
    var device: ?api.Memory = null;
    if (srv.idle_manager) |m| {
        m.readStatus(srv, &status, &.{});
        device = m.readMemory(srv, false);
    } else {
        srv.engine.status(&status, &.{});
        device = srv.engine.memory(false);
    }
    return .{
        .backend = normalizeBackend(srv.config.identity.backend),
        .max_parallel = @max(info.lanes, 1),
        .context_tokens = info.reported_context_window orelse info.context_window,
        .thinking_supported = thinkingSupported(srv, info),
        .session_kv_cache = sessionKvCache(info, status),
        .confidential = isConfidential(srv),
        .execution_witness = srv.witness != null,
        .e2e_v4 = false,
        .e2e_v4_key_exchange = srv.e2e_v4 != null or srv.witness != null,
        .tf_act_v1 = srv.config.swarm.enabled,
        .tf_act_v1_codec = true,
        .forge_execute = srv.config.forge.enabled and (srv.forge_hook != null or srv.config.forge.allow_cpu_reference),
        .swarm_stage = if (srv.config.swarm.enabled) srv.config.swarm.stage_index else null,
        .swarm_final_stage = if (srv.config.swarm.enabled) srv.config.swarm.final_stage else null,
        .swarm_layer_start = if (srv.config.swarm.enabled) srv.config.swarm.layer_start else null,
        .swarm_layer_end = if (srv.config.swarm.enabled) srv.config.swarm.layer_end else null,
        .free_mem_mib = freeMemMib(device),
        .device = srv.config.identity.device,
        .version = srv.config.identity.version,
    };
}

pub fn render(a: Allocator, snap: Snapshot) ![]u8 {
    return std.json.Stringify.valueAlloc(a, snap, .{ .emit_null_optional_fields = false });
}

/// `GET /v1/capabilities`: returns HTTP 200 JSON capabilities, or 503 draining during shutdown.
pub fn route(srv: *Server, conn: *Conn, a: Allocator) void {
    if (srv.draining.load(.seq_cst)) return routes.sendDraining(conn, "{\"status\":\"draining\"}");
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv);
    defer model_switch.unlockRead(srv);
    if (held) return routes.waiting(conn, false, @import("wait_reason.zig").engine_switching);
    conn.sendJson(200, render(a, snapshot(srv)) catch return);
}
