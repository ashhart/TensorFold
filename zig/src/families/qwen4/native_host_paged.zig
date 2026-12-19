//! Attach paged pool and prefix ownership to the public lane host.
const pool_metrics = @import("native_host_pool_metrics.zig");

pub fn attach(h: anytype, e: anytype, comptime Api: type, comptime E: type, prompt_cache: bool, reclaim_idle: anytype) !void {
    if (comptime E.Gpu.kind == .metal and @hasField(Api.LaneHost, "idle_reclaim"))
        h.host.idle_reclaim = .{ .ctx = h, .reclaim = reclaim_idle };
    if (prompt_cache and e.plan.paged) {
        const Prefix = @import("prefix_store.zig").Prefix(E);
        const prefix = h.adapter.prefix orelse return error.Qwen4PrefixStoreNotEnabled;
        h.host.disk.shared = &prefix.store;
        h.host.disk.shared_namespace = prefix.namespace;
        h.host.share_store = .{ .salted = true, .query_policy = .{ .ctx = prefix, .query = Prefix.sharedAskQuery } };
        prefix.store.observer = .{ .ctx = h, .call = pool_metrics.prefixObserver(@TypeOf(h.*), Api, E) };
        pool_metrics.cachePrefixMetrics(h, &prefix.store, Api);
    }
    if (e.pages) |pages| {
        h.host.capacity = .{ .mode = .paged };
        try h.host.countPoolWithStanding(&pages.pool, .{ .each = e.plan.page_fixed_bytes, .streams = @intCast(e.o.streams) });
        pages.pool.notify = .{ .ctx = h, .call = pool_metrics.poolObserver(@TypeOf(h.*), Api, E) };
        pool_metrics.poolChanged(h, &pages.pool, Api, E);
    }
}

pub fn detach(h: anytype) void {
    if (h.e) |e| {
        if (e.pages) |pages| {
            pages.pool.notify = null;
        }
    }
    if (h.adapter.prefix) |prefix| prefix.store.observer = null;
    h.host.disk.shared = null;
    h.host.disk.shared_namespace = 0;
    h.host.share_store = null;
    h.prefix_radix_metadata_bytes = 0;
    h.prefix_snapshot_pages = 0;
}
