//! Qwen4 pool census and committed prefix metadata publication.
const std = @import("std");
const admission = @import("native_admission.zig");

pub fn poolObserver(comptime H: type, comptime Api: type, comptime E: type) *const fn (*anyopaque, *const @import("core").kv_pool.Pool) void {
    return struct {
        fn call(ptr: *anyopaque, pool: *const @import("core").kv_pool.Pool) void {
            const h: *H = @ptrCast(@alignCast(ptr));
            poolChanged(h, pool, Api, E);
        }
    }.call;
}

pub fn prefixObserver(comptime H: type, comptime Api: type, comptime E: type) *const fn (*anyopaque, *const Api.prompt_radix.Store) void {
    return struct {
        fn call(ptr: *anyopaque, store: *const Api.prompt_radix.Store) void {
            const h: *H = @ptrCast(@alignCast(ptr));
            prefixChanged(h, store, Api, E);
        }
    }.call;
}

pub fn poolChanged(h: anytype, pool: *const @import("core").kv_pool.Pool, comptime Api: type, comptime E: type) void {
    const e = h.e orelse return;
    const pages = e.pages orelse return;
    if (&pages.pool != pool) return;
    const tokens: u64 = pages.layout.page_tokens;
    const census = pool.census();
    const standing: usize = e.plan.state_run_pages * e.o.streams;
    const token_capacity_pages = pool.total() -| standing;
    const active_token_pages = census.leased -| standing;
    const logical_room = token_capacity_pages -| active_token_pages -| census.promised;
    const quarantined = pool.quarantined.load(.acquire);
    const sampled_retained_upload_source_pinned_bytes = if (comptime E.Gpu.kind == .cuda and @hasField(E.Gpu, "backend"))
        e.gpu.backend.pinnedStagingBytes()
    else
        null;
    const logical_available = if (quarantined) 0 else @min(pool.available(), logical_room);
    const logical_reclaimable = if (quarantined) 0 else @min(pool.reclaimable(), logical_room -| logical_available);
    const logical_promised = if (quarantined) 0 else @min(census.promised, token_capacity_pages -| active_token_pages);
    const aggregate_physical_tokens = @as(u64, @intCast(token_capacity_pages)) * tokens;
    const effective_single_request_tokens = if (quarantined) 0 else admission.effectiveSingleRequestTokens(e.o.capacity, token_capacity_pages, pages.layout.page_tokens);
    const snapshot_pages = h.prefix_snapshot_pages;
    var page_list_bytes: usize = 0;
    for (pages.leases, pages.frame_leases) |request_lease, state_lease| {
        page_list_bytes = std.math.add(usize, page_list_bytes, request_lease.ids.capacity * @sizeOf(u32)) catch std.math.maxInt(usize);
        page_list_bytes = std.math.add(usize, page_list_bytes, state_lease.ids.capacity * @sizeOf(u32)) catch std.math.maxInt(usize);
    }
    const retired = &pool.retired;
    var retirement_bytes: usize = 0;
    retirement_bytes = std.math.add(usize, retirement_bytes, retired.tokens.capacity * @sizeOf(u64)) catch std.math.maxInt(usize);
    retirement_bytes = std.math.add(usize, retirement_bytes, retired.marked.capacity * @sizeOf(u32)) catch std.math.maxInt(usize);
    retirement_bytes = std.math.add(usize, retirement_bytes, retired.pending.capacity * @sizeOf(u32)) catch std.math.maxInt(usize);
    retirement_bytes = std.math.add(usize, retirement_bytes, retired.credits.capacity * @sizeOf(@import("core").kv_pool.retirement.Credit)) catch std.math.maxInt(usize);
    retirement_bytes = std.math.add(usize, retirement_bytes, retired.slots.capacity() * (@sizeOf(u32) + @sizeOf(usize) + 1)) catch std.math.maxInt(usize);
    Api.LaneHost.Load.poolChanged(&h.host, .{
        .capacity = if (quarantined) 0 else aggregate_physical_tokens,
        .logical_context_tokens = e.o.capacity,
        .effective_single_request_tokens = effective_single_request_tokens,
        .aggregate_physical_tokens = aggregate_physical_tokens,
        .quarantined = quarantined,
        .available = @as(u64, @intCast(logical_available)) * tokens,
        .reclaimable = @as(u64, @intCast(logical_reclaimable)) * tokens,
        .promised = @as(u64, @intCast(logical_promised)) * tokens,
        .physical_total_pages = @intCast(pool.total()),
        .physical_free_pages = @intCast(census.free),
        .physical_available_pages = @intCast(pool.available()),
        .physical_reclaimable_pages = @intCast(pool.reclaimable()),
        .physical_kept_pages = @intCast(census.kept),
        .physical_leased_pages = @intCast(census.leased),
        .physical_pending_pages = @intCast(census.pending),
        .physical_promised_pages = @intCast(census.promised),
        .standing_state_pages = @intCast(standing),
        .standing_state_useful_bytes_per_lane = e.plan.state_useful_bytes_per_lane,
        .standing_state_allocated_bytes_per_lane = @as(u64, @intCast(e.plan.state_run_pages)) * pages.pool_layout.pageBytes(),
        .standing_state_padding_bytes_per_lane = @as(u64, @intCast(e.plan.state_run_pages)) * pages.pool_layout.pageBytes() -| e.plan.state_useful_bytes_per_lane,
        .standing_state_frames_per_lane = @intCast(e.o.window + 2),
        .standing_state_lanes = @intCast(e.o.streams),
        .cache_target_pages = @intCast(e.plan.prefix_pages),
        .snapshot_pages = snapshot_pages,
        .active_token_pages = @intCast(active_token_pages),
        .host_metadata_lower_bound_bytes = e.plan.host_metadata_lower_bound_bytes,
        .dynamic_radix_metadata_bytes = h.prefix_radix_metadata_bytes,
        .dynamic_page_list_bytes = std.math.cast(u64, page_list_bytes),
        .retirement_capacity_bytes = std.math.cast(u64, retirement_bytes),
        .sampled_retained_upload_source_pinned_bytes = sampled_retained_upload_source_pinned_bytes,
        .radix_observer_invocations = h.prefix_observer_invocations.load(.acquire),
        .radix_observer_cpu_ns = if (h.prefix_observer_cpu_supported) h.prefix_observer_cpu_ns.load(.acquire) else null,
    });
}
pub fn cachePrefixMetrics(h: anytype, store: anytype, comptime Api: type) void {
    const e = h.e orelse return;
    const pages = e.pages orelse return;
    const prefix = h.adapter.prefix orelse return;
    if (&prefix.store != store) return;
    const snapshot_pages_per = std.math.divCeil(u64, e.plan.prefix_snapshot_bytes, pages.pool_layout.pageBytes()) catch 0;
    h.prefix_radix_metadata_bytes = Api.prompt_radix.support.metadataBytes(store);
    h.prefix_snapshot_pages = @as(u64, @intCast(store.tree.snaps)) * snapshot_pages_per;
}
pub fn prefixChanged(h: anytype, store: anytype, comptime Api: type, comptime E: type) void {
    const e = h.e orelse return;
    const pages = e.pages orelse return;
    const started = if (h.prefix_observer_cpu_supported) std.Io.Clock.cpu_thread.now(h.io) else std.Io.Timestamp.zero;
    cachePrefixMetrics(h, store, Api);
    _ = h.prefix_observer_invocations.fetchAdd(1, .acq_rel);
    if (h.prefix_observer_cpu_supported) {
        const elapsed = @max(0, started.durationTo(std.Io.Clock.cpu_thread.now(h.io)).nanoseconds);
        _ = h.prefix_observer_cpu_ns.fetchAdd(@intCast(elapsed), .acq_rel);
    }
    poolChanged(h, &pages.pool, Api, E);
}
