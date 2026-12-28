//! The lanes' KV page pool (TF_QWEN_KV_PAGES): its layout with a drafter, and the pool beside the first window.
const std = @import("std");
const kv_pool = @import("core").kv_pool;
const pages_mod = @import("cuda_pages.zig");
const prefix_mod = @import("cuda_prefix.zig");
const Lanes = @import("cuda_native.zig").Lanes;

/// The pool's layout with a drafter (`extra` bytes a stream): its ring and target taps in the run, the rest fixed.
pub fn pagedLayout(p: *anyopaque, extra: u64) ?kv_pool.Layout {
    const l: *Lanes = @ptrCast(@alignCast(p));
    if (l.page_tokens == 0) return null;
    const ring = l.ringBytes();
    // DFlash2, MTP and --record count the target's taps in the lane run
    const in_run = ring + if (l.draft != null or l.mtp != null or l.record.active()) l.e.tapBytes() else 0;
    l.extra = @intCast(extra -| in_run);
    return pages_mod.layout(l.e, l.capacity, l.page_tokens, ring, l.extra, l.state_pieces);
}

/// The pool beside the first stream's window (engine_paged: for it too): `streams` more lanes and `pages` pages.
pub fn attach(p: *anyopaque, streams: u32, pages: usize) !void {
    const l: *Lanes = @ptrCast(@alignCast(p));
    const ring = l.ringBytes();
    // TF_QWEN_KV_SHARE and TF_QWEN_KV_PAGES_ALL: every stream on pages, a lane each (PAGES_ALL: no window reserved)
    l.paged_only = (l.engine_paged or l.share_snaps > 0) and (streams > 0 or l.engine_paged);
    const pool_lanes = if (l.paged_only) streams + 1 else streams;
    l.pages = try pages_mod.Pages.init(l.gpa, l.e, pages_mod.layout(l.e, l.capacity, l.page_tokens, ring, l.extra, l.state_pieces), l.capacity, ring, pool_lanes, pages);
    if (pool_lanes > 0) {
        if (l.draft) |d| d.ring_of = .{ .ctx = l, .ring = Lanes.ringOf, .all = l.engine_paged };
        if (l.mtp) |m| m.ring_of = .{ .ctx = l, .area = Lanes.ringOf, .all = l.engine_paged };
    }
    if (l.share_snaps > 0 and streams > 0) l.prefix = try prefix_mod.Prefix.init(l.gpa, l.e, l.pages.?, l.share_snaps);
    if (l.prefix != null and prefix_mod.fewSnapshots(l.share_snaps, streams + 1)) std.log.warn("TF_QWEN_KV_SHARE={d} keeps under {d} recurrent-state snapshots a stream at --parallel {d}: live streams evict each other's before a resume; set it to {d} or more", .{ l.share_snaps, prefix_mod.perStream(), streams + 1, prefix_mod.perStream() * (streams + 1) });
}
