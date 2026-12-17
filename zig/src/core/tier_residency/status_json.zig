//! JSON status and metrics serializer for /health, /v1/status, and CLI reporting.

const std = @import("std");
const cache = @import("cache.zig");
const engram_ssd = @import("engram_ssd.zig");
const hetero_gpu = @import("hetero_gpu.zig");
const hw_probe = @import("hw_probe.zig");

/// Combined tier residency snapshot emitted to status endpoints and web dashboards.
pub const StatusSnapshot = struct {
    active: bool,
    model: []const u8,
    context_tokens: u32,
    census: cache.Census,
    telemetry: cache.Telemetry,
    elapsed_ns: u64 = 0,
    engram: engram_ssd.PolicyDecision,
    engram_direct_io: ?bool = null,
    engram_lookups: u64 = 0,
    engram_bytes_read: u64 = 0,
    fit_card: hw_probe.FitCard,
    hetero_ranks: []const hetero_gpu.RankAssignment = &.{},
};

const RankJson = struct {
    rank: u32,
    device_index: u32,
    name: []const u8,
    vram_bytes: u64,
    headroom_bytes: u64,
    pcie_bw_gbps: f64,
    expert_slots: u32,
    expert_start: u32,
    expert_count: u32,
    layer_start: u32,
    layer_count: u32,
    kv_bytes: u64,
};

/// Type-erased callback adapter matching server/tier_residency_health.zig Provider.writeJson.
pub fn writeStatusJsonPtr(ctx: *anyopaque, gpa: std.mem.Allocator, w: *std.Io.Writer) anyerror!void {
    const snap: *const StatusSnapshot = @ptrCast(@alignCast(ctx));
    try writeStatusJson(gpa, snap.*, w);
}

/// Serializes a StatusSnapshot as compact JSON matching the TensorFold Web UI contract.
pub fn writeStatusJson(gpa: std.mem.Allocator, snap: StatusSnapshot, w: *std.Io.Writer) !void {
    var headline_buf: [256]u8 = undefined;
    var headline_w = std.Io.Writer.fixed(&headline_buf);
    try hw_probe.writeHeadline(snap.fit_card, &headline_w);
    const headline = headline_w.buffered();

    var ctx_buf: [24]u8 = undefined;
    const ctx_label = try hw_probe.formatContext(snap.fit_card.context_tokens, &ctx_buf);
    var summary_buf: [192]u8 = undefined;
    const summary = try std.fmt.bufPrint(
        &summary_buf,
        "{d} GB GPU + {d} GB RAM, {s} ctx, Engram {s}",
        .{
            snap.fit_card.gpu_gb,
            snap.fit_card.ram_gb,
            ctx_label,
            if (snap.engram.offloaded) "on NVMe SSD" else "host resident",
        },
    );

    const ranks = try gpa.alloc(RankJson, snap.hetero_ranks.len);
    defer gpa.free(ranks);
    for (snap.hetero_ranks, 0..) |r, i| {
        ranks[i] = .{
            .rank = r.rank,
            .device_index = r.device_index,
            .name = r.name,
            .vram_bytes = r.vram_bytes,
            .headroom_bytes = r.headroom_bytes,
            .pcie_bw_gbps = r.pcie_bw_gbps,
            .expert_slots = r.expert_slots,
            .expert_start = r.expert_start,
            .expert_count = r.expert_count,
            .layer_start = r.layer_start,
            .layer_count = r.layer_count,
            .kv_bytes = r.kv_bytes,
        };
    }

    const rates = snap.telemetry.hitRates();
    try std.json.Stringify.value(.{
        .schema = @as(u32, 1),
        .active = snap.active,
        .model = snap.model,
        .context_tokens = snap.context_tokens,
        .tiers = .{
            .vram_hot_pct = snap.census.vram_hot_pct,
            .ram_warm_pct = snap.census.ram_warm_pct,
            .ssd_cold_pct = snap.census.ssd_cold_pct,
            .vram_hot_experts = snap.census.vram_hot_experts,
            .ram_warm_experts = snap.census.ram_warm_experts,
            .ssd_cold_experts = snap.census.ssd_cold_experts,
            .total_experts = snap.census.total_experts,
            .vram_bytes = snap.census.vram_bytes,
            .ram_bytes = snap.census.ram_bytes,
            .ssd_bytes = snap.census.ssd_bytes,
        },
        .telemetry = .{
            .vram_hits = snap.telemetry.vram_hits,
            .ram_hits = snap.telemetry.ram_hits,
            .ssd_hits = snap.telemetry.ssd_hits,
            .promotions = snap.telemetry.promotions,
            .evictions = snap.telemetry.evictions,
            .bytes_moved = snap.telemetry.bytes_moved,
            .promotions_per_sec = snap.telemetry.promotionsPerSec(snap.elapsed_ns),
            .vram_hit_rate = rates.vram,
            .ram_hit_rate = rates.ram,
            .ssd_hit_rate = rates.ssd,
        },
        .engram_ssd = .{
            .offloaded = snap.engram.offloaded,
            .table_bytes = snap.engram.table_bytes,
            .headroom_bytes = snap.engram.headroom_bytes,
            .threshold_bytes = snap.engram.threshold_bytes,
            .page_bytes = snap.engram.page_bytes,
            .direct_io = snap.engram_direct_io orelse false,
            .requested_direct_io = snap.engram.direct_io,
            .lookups = snap.engram_lookups,
            .bytes_read = snap.engram_bytes_read,
            .reason = snap.engram.reason,
        },
        .hw_probe = .{
            .ram_bw_gbps = snap.fit_card.probe.ram_bw_gbps,
            .nvme_bw_gbps = snap.fit_card.probe.nvme_bw_gbps,
            .probe_bytes = snap.fit_card.probe.probe_bytes,
            .probed = snap.fit_card.probe.probed,
            .nvme_direct_io = snap.fit_card.probe.nvme_direct_io,
            .timed_out = snap.fit_card.probe.timed_out,
        },
        .fit_card = .{
            .rating = snap.fit_card.rating.label(),
            .fits = snap.fit_card.fits,
            .bw_limited = snap.fit_card.bw_limited,
            .est_cold_slab_ms = snap.fit_card.est_cold_slab_ms,
            .headline = headline,
            .summary = summary,
            .gpu_gb = snap.fit_card.gpu_gb,
            .ram_gb = snap.fit_card.ram_gb,
            .context_tokens = snap.fit_card.context_tokens,
            .vram_hot_pct = snap.fit_card.vram_hot_pct,
            .ram_warm_pct = snap.fit_card.ram_warm_pct,
            .ssd_cold_pct = snap.fit_card.ssd_cold_pct,
        },
        .hetero_gpus = ranks,
    }, .{}, w);
}
