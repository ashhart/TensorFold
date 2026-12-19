//! The load ledger in the scrape: this server's identity, parked state and activity, and each group a host fills.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const ledger = api.load_ledger;
const reasons = ledger.reasons;
const Allocator = std.mem.Allocator;
const Value = json.Value;

const prefix = "tensorfold:";

/// What `server_info` names: the served model as /health shows it, the backend and the release.
pub const Identity = struct { model: []const u8, backend: []const u8 = "", version: []const u8 = "" };

/// The ledger's families. The request counts and preemptions stay with metrics.zig, which takes the ledger's values.
pub fn render(w: *std.Io.Writer, s: ledger.Snapshot, id: Identity) !void {
    try family(w, "server_info", "gauge", "This server: its served model, backend, release and process instance; always 1.");
    try w.print("{s}server_info{{model=\"", .{prefix});
    try escaped(w, id.model);
    try w.writeAll("\",backend=\"");
    try escaped(w, id.backend);
    try w.writeAll("\",version=\"");
    try escaped(w, id.version);
    try w.print("\",instance=\"{s}\"}} 1\n", .{s.instance});
    try gauge(w, "process_start_time_seconds", "gauge", "Unix time the server process started.", s.start_s);
    try gauge(w, "engine_parked", "gauge", "1 while the idle unload has closed the engine: no engine value is shown then.", @intFromBool(s.parked));
    try gauge(w, "lanes", "gauge", "Lanes the engine serves at once.", s.lanes);
    try family(w, "http_requests_active", "gauge", "Model requests from the end of their headers to the end of their reply, by route group.");
    for (std.enums.values(ledger.RouteGroup)) |g|
        try w.print("{s}http_requests_active{{route=\"{s}\"}} {d}\n", .{ prefix, @tagName(g), s.active(g) });
    try family(w, "request_refusals_total", "counter", "Requests refused with a client code: capacity, the engine's invalid_request, admission.");
    for (std.enums.values(reasons.Refusal)) |x|
        try w.print("{s}request_refusals_total{{reason=\"{s}\"}} {d}\n", .{ prefix, @tagName(x), s.refusals[@backingInt(x)] });
    try family(w, "request_failures_total", "counter", "Requests that ended failed with no refusal code, by fixed reason.");
    for (std.enums.values(reasons.Failure)) |x|
        try w.print("{s}request_failures_total{{reason=\"{s}\"}} {d}\n", .{ prefix, @tagName(x), s.failed(x) });
    if (s.requests) |r| {
        try family(w, "requests_waiting_by_reason", "gauge", "Queued requests by the one wait reason each holds; they sum to requests_waiting.");
        for (std.enums.values(reasons.Wait)) |x|
            try w.print("{s}requests_waiting_by_reason{{reason=\"{s}\"}} {d}\n", .{ prefix, @tagName(x), r.waiting_by_reason[@backingInt(x)] });
        try gauge(w, "restore_fallbacks_total", "counter", "Requests whose saved prefix could not be restored: they prefilled from zero and were served.", r.restore_fallbacks);
        try gauge(w, "waiting_prompt_tokens", "gauge", "Prompt tokens of the queued requests, before any kept prefix restores part of them.", r.waiting_prompt_tokens);
        if (r.filling_left) |left| try gauge(w, "filling_prompt_tokens_left", "gauge", "Prompt tokens still to prefill in the foreground passes filling now.", left);
        try gauge(w, "requests_started_total", "counter", "Requests the engine accepted into its queue.", r.started);
        try gauge(w, "requests_requeued_total", "counter", "Admitted requests that lost their lane for memory before a first token and queued again.", r.requeued);
        try gauge(w, "background_yields_total", "counter", "Background prompt passes that gave their lane up because foreground work arrived.", r.yields);
    }
    if (s.work) |k| {
        try family(w, "scheduler_tokens_total", "counter", "Tokens the engine computed, restored or committed, by mode, as the work happened.");
        try w.print("{s}scheduler_tokens_total{{mode=\"prefill_compute\"}} {d}\n", .{ prefix, k.prefill_compute });
        try w.print("{s}scheduler_tokens_total{{mode=\"prefill_cache\"}} {d}\n", .{ prefix, k.prefill_cache });
        try w.print("{s}scheduler_tokens_total{{mode=\"decode\"}} {d}\n", .{ prefix, k.decode });
        try family(w, "prefill_busy_seconds_total", "counter", "Engine seconds in prompt calls whose work was counted in prefill_compute.");
        try w.print("{s}prefill_busy_seconds_total {d}\n", .{ prefix, @as(f64, @floatFromInt(k.prefill_busy_ns)) / 1e9 });
    }
    if (s.capacity) |c| {
        try family(w, "kv_capacity_mode", "gauge", "How the engine holds KV state: a window a lane, one page pool, or both; always 1.");
        try w.print("{s}kv_capacity_mode{{mode=\"{s}\"}} 1\n", .{ prefix, @tagName(c.mode) });
        try gauge(w, "lanes_free", "gauge", "Lanes with no admitted request.", c.lanes_free);
        if (s.pool) |p| try pool(w, p);
    }
}

/// The admitted-client gauge: outside the ledger read, it keeps the scrape's own connection in the count.
pub fn renderConnections(w: *std.Io.Writer, open: u32) !void {
    try gauge(w, "open_connections", "gauge", "Client connections admitted and not yet closed, over TCP or the Unix socket, including the one serving this scrape; keep-alive idle connections count.", open);
}

/// GET /v1/load: the whole ledger as one object from one read; a group no host fills leaves its keys out.
pub fn get(srv: anytype, conn: anytype, a: Allocator) void {
    // --allow-switch: the ledger, the served name and the switch object come from one lock-held read
    const model_switch = @import("model_switch.zig");
    const held = model_switch.lockRead(srv);
    const snap = srv.load.read();
    const built = body(srv, a, snap, held);
    model_switch.unlockRead(srv);
    const value = built catch return conn.sendJson(500, "{\"error\":{\"message\":\"out of memory\",\"type\":\"server_error\"}}");
    conn.quiet_log = true;
    @import("routes.zig").sendValue(conn, a, 200, value);
}

/// The load object built under the switch's lock; the caller sends it after releasing the lock.
fn body(srv: anytype, a: Allocator, snap: ledger.Snapshot, held: bool) Allocator.Error!Value {
    const model_switch = @import("model_switch.zig");
    const now_s = @as(f64, @floatFromInt(std.Io.Clock.real.now(srv.io).toNanoseconds())) / 1e9;
    const name = if (srv.switch_state) |sw| (if (sw.gen) |g| g.name else srv.config.served_name) else srv.config.served_name;
    const out = try object(a, snap, now_s, name);
    if (srv.switch_state) |sw| try out.object.put(a, "switch", try model_switch.object(a, sw));
    if (!snap.parked and !held) {
        const info = if (srv.idle_manager) |m| m.readInfo(srv) else srv.info;
        try @import("draft_kv.zig").put(a, out.object, info.draft_kv);
    }
    return out;
}

/// The `/v1/load` object; `now_s` is the read's wall time.
pub fn object(a: Allocator, s: ledger.Snapshot, now_s: f64, model: []const u8) Allocator.Error!Value {
    const o = try json.newObject(a);
    try o.put(a, "instance", .{ .string = try a.dupe(u8, &s.instance) });
    try o.put(a, "timestamp", .{ .float = now_s });
    try o.put(a, "model", .{ .string = model });
    try o.put(a, "parked", .{ .bool = s.parked });
    try o.put(a, "lanes", try json.intValue(a, s.lanes));
    const http = try json.newObject(a);
    for (std.enums.values(ledger.RouteGroup)) |g| try http.put(a, @tagName(g), try json.intValue(a, s.active(g)));
    try o.put(a, "http_active", .{ .object = http });
    const refusals = try json.newObject(a);
    for (std.enums.values(reasons.Refusal)) |x| try refusals.put(a, @tagName(x), try json.intValue(a, s.refusals[@backingInt(x)]));
    try o.put(a, "refusals", .{ .object = refusals });
    if (s.requests) |r| {
        try o.put(a, "running", try json.intValue(a, r.running));
        if (r.prefilling != null and r.decoding != null) {
            try o.put(a, "prefilling", try json.intValue(a, r.prefilling.?));
            try o.put(a, "decoding", try json.intValue(a, r.decoding.?));
        }
        try o.put(a, "waiting", try json.intValue(a, r.waiting));
        const by_reason = try json.newObject(a);
        for (std.enums.values(reasons.Wait)) |x| try by_reason.put(a, @tagName(x), try json.intValue(a, r.waiting_by_reason[@backingInt(x)]));
        try o.put(a, "waiting_by_reason", .{ .object = by_reason });
        try o.put(a, "requests_started", try json.intValue(a, r.started));
        try o.put(a, "requests_requeued", try json.intValue(a, r.requeued));
        try o.put(a, "background_yields", try json.intValue(a, r.yields));
        try o.put(a, "waiting_prompt_tokens", try json.intValue(a, r.waiting_prompt_tokens));
        if (r.filling_left) |left| try o.put(a, "filling_prompt_tokens_left", try json.intValue(a, left));
        try o.put(a, "fill_unknown", .{ .bool = r.fill_unknown });
    }
    if (s.capacity) |c| {
        const cap = try json.newObject(a);
        try cap.put(a, "mode", .{ .string = @tagName(c.mode) });
        try cap.put(a, "lanes_free", try json.intValue(a, c.lanes_free));
        if (s.pool) |p| {
            const entry = try json.newObject(a);
            try entry.put(a, "name", .{ .string = "main" });
            try entry.put(a, "capacity_tokens", try json.intValue(a, p.capacity));
            if (p.logical_context_tokens) |n| try entry.put(a, "logical_context_tokens", try json.intValue(a, n));
            if (p.effective_single_request_tokens) |n| try entry.put(a, "effective_single_request_tokens", try json.intValue(a, n));
            if (p.aggregate_physical_tokens) |n| try entry.put(a, "aggregate_physical_tokens", try json.intValue(a, n));
            if (p.quarantined) |q| try entry.put(a, "quarantined", .{ .bool = q });
            try entry.put(a, "available_tokens", try json.intValue(a, p.available));
            try entry.put(a, "reclaimable_tokens", try json.intValue(a, p.reclaimable));
            try entry.put(a, "promised_tokens", try json.intValue(a, p.promised));
            if (p.physical_total_pages) |n| try entry.put(a, "physical_total_pages", try json.intValue(a, n));
            if (p.physical_free_pages) |n| try entry.put(a, "physical_free_pages", try json.intValue(a, n));
            if (p.physical_available_pages) |n| try entry.put(a, "physical_available_pages", try json.intValue(a, n));
            if (p.physical_reclaimable_pages) |n| try entry.put(a, "physical_reclaimable_pages", try json.intValue(a, n));
            if (p.physical_kept_pages) |n| try entry.put(a, "physical_kept_pages", try json.intValue(a, n));
            if (p.physical_leased_pages) |n| try entry.put(a, "physical_leased_pages", try json.intValue(a, n));
            if (p.physical_pending_pages) |n| try entry.put(a, "physical_pending_pages", try json.intValue(a, n));
            if (p.physical_promised_pages) |n| try entry.put(a, "physical_promised_pages", try json.intValue(a, n));
            if (p.standing_state_pages) |n| try entry.put(a, "standing_state_pages", try json.intValue(a, n));
            if (p.standing_state_useful_bytes_per_lane) |n| try entry.put(a, "standing_state_useful_bytes_per_lane", try json.intValue(a, n));
            if (p.standing_state_allocated_bytes_per_lane) |n| try entry.put(a, "standing_state_allocated_bytes_per_lane", try json.intValue(a, n));
            if (p.standing_state_padding_bytes_per_lane) |n| try entry.put(a, "standing_state_padding_bytes_per_lane", try json.intValue(a, n));
            if (p.standing_state_frames_per_lane) |n| try entry.put(a, "standing_state_frames_per_lane", try json.intValue(a, n));
            if (p.standing_state_lanes) |n| try entry.put(a, "standing_state_lanes", try json.intValue(a, n));
            if (p.snapshot_pages) |n| try entry.put(a, "snapshot_pages", try json.intValue(a, n));
            if (p.active_token_pages) |n| try entry.put(a, "active_token_pages", try json.intValue(a, n));
            if (p.cache_target_pages) |n| try entry.put(a, "cache_target_pages", try json.intValue(a, n));
            if (p.host_metadata_lower_bound_bytes) |n| try entry.put(a, "host_metadata_lower_bound_bytes", try json.intValue(a, n));
            if (p.dynamic_radix_metadata_bytes) |n| try entry.put(a, "dynamic_radix_metadata_bytes", try json.intValue(a, n));
            if (p.dynamic_page_list_bytes) |n| try entry.put(a, "dynamic_page_list_bytes", try json.intValue(a, n));
            if (p.retirement_capacity_bytes) |n| try entry.put(a, "retirement_capacity_bytes", try json.intValue(a, n));
            if (p.sampled_retained_upload_source_pinned_bytes) |n| try entry.put(a, "sampled_retained_upload_source_pinned_bytes", try json.intValue(a, n));
            if (p.radix_observer_invocations) |n| try entry.put(a, "radix_observer_invocations", try json.intValue(a, n));
            if (p.radix_observer_cpu_ns) |n| try entry.put(a, "radix_observer_cpu_ns", try json.intValue(a, n));
            if (p.allocator_rounding_bytes) |n| try entry.put(a, "allocator_rounding_bytes", try json.intValue(a, n));
            if (p.device_resident_bytes) |n| try entry.put(a, "device_resident_bytes", try json.intValue(a, n));
            if (p.run) |free| try entry.put(a, "run_available", .{ .bool = free });
            const pools = try a.alloc(Value, 1);
            pools[0] = .{ .object = entry };
            try cap.put(a, "pools", .{ .array = pools });
        }
        try o.put(a, "capacity", .{ .object = cap });
    }
    if (s.work) |k| {
        const tokens = try json.newObject(a);
        try tokens.put(a, "prefill_compute", try json.intValue(a, k.prefill_compute));
        try tokens.put(a, "prefill_cache", try json.intValue(a, k.prefill_cache));
        try tokens.put(a, "decode", try json.intValue(a, k.decode));
        try o.put(a, "tokens", .{ .object = tokens });
        const busy = try json.newObject(a);
        try busy.put(a, "prefill", try json.intValue(a, k.prefill_busy_ns / 1000));
        try o.put(a, "busy_us", .{ .object = busy });
    }
    return .{ .object = o };
}

fn pool(w: *std.Io.Writer, p: ledger.Pool) !void {
    const rows = [_]struct { []const u8, []const u8, u64 }{
        .{ "kv_pool_capacity_tokens", "Healthy-pool aggregate token capacity after standing recurrent-state pages and before active use; zero while quarantined.", p.capacity },
        .{ "kv_pool_available_tokens", "KV page-token equivalents of free pages not promised to a stream.", p.available },
        .{ "kv_pool_reclaimable_tokens", "KV page-token equivalents of pages held only by the prompt store and eligible for eviction; includes copied state and is not reusable prefix length.", p.reclaimable },
        .{ "kv_pool_promised_tokens", "KV page-token equivalents reserved for a stream but not yet taken.", p.promised },
    };
    for (rows) |row| {
        try family(w, row[0], "gauge", row[1]);
        try w.print("{s}{s}{{pool=\"main\"}} {d}\n", .{ prefix, row[0], row[2] });
    }
    const limits = [_]struct { []const u8, []const u8, ?u64 }{
        .{ "kv_pool_logical_context_tokens", "Configured logical context limit, independent of physical pool sizing.", p.logical_context_tokens },
        .{ "kv_pool_effective_single_request_tokens", "Maximum one-request token length under the physical plan; zero while quarantined.", p.effective_single_request_tokens },
        .{ "kv_pool_aggregate_physical_tokens", "Aggregate token-page capacity after standing-state pages, before active use.", p.aggregate_physical_tokens },
    };
    for (limits) |row| if (row[2]) |value| {
        try family(w, row[0], "gauge", row[1]);
        try w.print("{s}{s}{{pool=\"main\"}} {d}\n", .{ prefix, row[0], value });
    };
    if (p.quarantined) |q| {
        try family(w, "kv_pool_quarantined", "gauge", "1 while uncertain queued work freezes all pool scheduling.");
        try w.print("{s}kv_pool_quarantined{{pool=\"main\"}} {d}\n", .{ prefix, @intFromBool(q) });
    }
    const physical = [_]struct { []const u8, []const u8, ?u64 }{
        .{ "kv_pool_physical_total_pages", "Physical pages allocated to the family pool, including standing state and prefix storage.", p.physical_total_pages },
        .{ "kv_pool_physical_free_pages", "Free-list pages in the family pool; includes the promised pages reported separately.", p.physical_free_pages },
        .{ "kv_pool_physical_available_pages", "Free-list pages not promised to a stream; physical_free_pages minus physical_promised_pages.", p.physical_available_pages },
        .{ "kv_pool_physical_reclaimable_pages", "Physical pages held only by the prefix store and eligible for eviction.", p.physical_reclaimable_pages },
        .{ "kv_pool_physical_kept_pages", "Pages with an additional non-lease holder; this count may overlap physical_leased_pages.", p.physical_kept_pages },
        .{ "kv_pool_physical_leased_pages", "Unique pages mapped by at least one lease; this count may overlap physical_kept_pages.", p.physical_leased_pages },
        .{ "kv_pool_physical_pending_pages", "Retired pages waiting for their readers to finish; these are not on the free list.", p.physical_pending_pages },
        .{ "kv_pool_physical_promised_pages", "Physical pages promised to active lanes but not yet taken.", p.physical_promised_pages },
        .{ "kv_pool_standing_state_pages", "Physical pages permanently leased for per-lane recurrent and rollback state.", p.standing_state_pages },
        .{ "kv_pool_standing_state_useful_bytes_per_lane", "Useful recurrent and rollback state bytes held per lane, excluding page padding.", p.standing_state_useful_bytes_per_lane },
        .{ "kv_pool_standing_state_allocated_bytes_per_lane", "Allocated recurrent and rollback state page bytes per lane, including padding.", p.standing_state_allocated_bytes_per_lane },
        .{ "kv_pool_standing_state_padding_bytes_per_lane", "Page padding in standing recurrent state per lane.", p.standing_state_padding_bytes_per_lane },
        .{ "kv_pool_standing_state_frames_per_lane", "Mutable, base, and row recurrent-state frames held per lane.", p.standing_state_frames_per_lane },
        .{ "kv_pool_standing_state_lanes", "Lanes with standing recurrent-state page leases.", p.standing_state_lanes },
        .{ "kv_pool_snapshot_pages", "Physical pages holding immutable recurrent-state and logit snapshots.", p.snapshot_pages },
        .{ "kv_pool_active_token_pages", "Unique physical pages currently leased for attention KV and index rows.", p.active_token_pages },
        .{ "kv_pool_cache_target_pages", "Soft prefix-cache target in physical pages; requests may borrow these pages after reclaiming cached prefixes.", p.cache_target_pages },
        .{ "kv_pool_host_metadata_lower_bound_bytes", "Load-time payload lower bound including request and standing-state lease headers; excludes dynamic lease IDs, radix metadata, retirement capacity, staging and allocator rounding.", p.host_metadata_lower_bound_bytes },
        .{ "kv_pool_dynamic_radix_metadata_bytes", "Estimated live radix node, payload-list and hold-map entry bytes; excludes map control/header bytes, snapshot payloads and allocator rounding.", p.dynamic_radix_metadata_bytes },
        .{ "kv_pool_dynamic_page_list_bytes", "Allocated request and standing-state page-ID list capacity bytes.", p.dynamic_page_list_bytes },
        .{ "kv_pool_retirement_capacity_bytes", "Allocated retirement array capacities plus a slot-map payload estimate; excludes allocator rounding.", p.retirement_capacity_bytes },
        .{ "cuda_sampled_retained_upload_source_pinned_bytes", "Last pool-observer sample of pinned bytes in tracked retained upload-source nodes for this CUDA context; excludes active Stage.take and Buffer.allocKind allocations, has no active/in-flight/reusable/quarantined breakdown or peak, and may be stale until the next pool notification.", p.sampled_retained_upload_source_pinned_bytes },
        .{ "kv_pool_allocator_rounding_bytes", "Allocator rounding beyond requested pool allocations; unavailable when the allocator exposes no per-allocation size.", p.allocator_rounding_bytes },
        .{ "kv_pool_device_resident_bytes", "Physical device residency attributable to this pool; unavailable when the backend exposes no per-allocation residency query.", p.device_resident_bytes },
    };
    for (physical) |row| if (row[2]) |value| {
        try family(w, row[0], "gauge", row[1]);
        try w.print("{s}{s}{{pool=\"main\"}} {d}\n", .{ prefix, row[0], value });
    };
    if (p.radix_observer_invocations) |value| {
        try family(w, "kv_pool_radix_observer_invocations_total", "counter", "Radix metadata observer refresh callbacks since engine startup, including callbacks that leave the cached estimate unchanged.");
        try w.print("{s}kv_pool_radix_observer_invocations_total{{pool=\"main\"}} {d}\n", .{ prefix, value });
    }
    if (p.radix_observer_cpu_ns) |value| {
        try family(w, "kv_pool_radix_observer_cpu_nanoseconds_total", "counter", "Thread CPU nanoseconds spent refreshing the cached radix metadata estimate since engine startup; absent when the platform has no thread CPU clock.");
        try w.print("{s}kv_pool_radix_observer_cpu_nanoseconds_total{{pool=\"main\"}} {d}\n", .{ prefix, value });
    }
    if (p.run) |free| {
        try family(w, "kv_pool_run_available", "gauge", "1 when the family's required contiguous run of pages is free.");
        try w.print("{s}kv_pool_run_available{{pool=\"main\"}} {d}\n", .{ prefix, @intFromBool(free) });
    }
}

fn family(w: *std.Io.Writer, name: []const u8, kind: []const u8, help: []const u8) !void {
    try w.print("# HELP {s}{s} {s}\n# TYPE {s}{s} {s}\n", .{ prefix, name, help, prefix, name, kind });
}

fn gauge(w: *std.Io.Writer, name: []const u8, kind: []const u8, help: []const u8, value: anytype) !void {
    try family(w, name, kind, help);
    try w.print("{s}{s} {d}\n", .{ prefix, name, value });
}

/// A Prometheus label value: backslash, double quote and newline escaped.
fn escaped(w: *std.Io.Writer, text: []const u8) !void {
    for (text) |c| switch (c) {
        '\\' => try w.writeAll("\\\\"),
        '"' => try w.writeAll("\\\""),
        '\n' => try w.writeAll("\\n"),
        else => try w.writeByte(c),
    };
}

test {
    _ = @import("load_metrics_test.zig");
}
