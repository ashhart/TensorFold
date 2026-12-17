//! Bandwidth-informed VRAM/RAM/NVMe tier split planner and plain-English fit card formatter.

const std = @import("std");
const cache = @import("cache.zig");
const engram_ssd = @import("engram_ssd.zig");
const hw_probe = @import("hw_probe.zig");

/// One gibibyte in bytes.
pub const gib: u64 = 1024 * 1024 * 1024;

/// Human-readable hardware fit tier rating.
pub const FitRating = enum(u8) {
    XS,
    S,
    M,
    L,

    pub fn label(self: FitRating) []const u8 {
        return switch (self) {
            .XS => "XS",
            .S => "S",
            .M => "M",
            .L => "L",
        };
    }

    fn downgrade(self: FitRating) FitRating {
        return switch (self) {
            .L => .M,
            .M => .S,
            .S, .XS => .XS,
        };
    }
};

/// Host memory, storage, and measured bandwidth envelope.
pub const HardwareSpec = struct {
    gpu_vram_bytes: u64,
    gpu_reserve_bytes: u64,
    ram_bytes: u64,
    ram_reserve_bytes: u64,
    nvme_free_bytes: u64,
    probe: hw_probe.ProbeResult,
};

/// Model memory footprint inputs for tier split and fit card planning.
pub const ModelFootprint = struct {
    name: []const u8,
    dense_shared_bytes: u64,
    total_experts: u32,
    expert_slab_bytes: u64,
    kv_bytes_per_token: u64,
    context_tokens: u32,
    engram_table_bytes: u64 = 0,
};

/// Computed optimal VRAM/RAM/NVMe tier split and plain-English fit card.
pub const FitCard = struct {
    model_name: []const u8,
    rating: FitRating,
    fits: bool,
    bw_limited: bool,
    est_cold_slab_ms: f64,
    gpu_gb: u32,
    ram_gb: u32,
    context_tokens: u32,
    vram_hot_experts: u32,
    ram_warm_experts: u32,
    ssd_cold_experts: u32,
    total_experts: u32,
    vram_hot_pct: u8,
    ram_warm_pct: u8,
    ssd_cold_pct: u8,
    vram_bytes: u64,
    ram_bytes: u64,
    ssd_bytes: u64,
    kv_bytes: u64,
    engram: engram_ssd.PolicyDecision,
    probe: hw_probe.ProbeResult,
};

/// Computes optimal VRAM/RAM/SSD expert split, Engram offload policy, and bandwidth-informed rating.
pub fn computeFitCard(hw: HardwareSpec, model: ModelFootprint) !FitCard {
    if (model.total_experts == 0 or model.expert_slab_bytes == 0 or model.context_tokens == 0) {
        return error.InvalidModelFootprint;
    }
    if (!std.math.isFinite(hw.probe.ram_bw_gbps) or hw.probe.ram_bw_gbps <= 0.0) return error.InvalidMeasurement;
    if (!std.math.isFinite(hw.probe.nvme_bw_gbps) or hw.probe.nvme_bw_gbps <= 0.0) return error.InvalidMeasurement;

    const kv_bytes = std.math.mul(u64, model.kv_bytes_per_token, model.context_tokens) catch return error.Overflow;
    const base_required = std.math.add(u64, model.dense_shared_bytes, kv_bytes) catch return error.Overflow;
    const usable_vram = hw.gpu_vram_bytes -| hw.gpu_reserve_bytes;
    const usable_ram = hw.ram_bytes -| hw.ram_reserve_bytes;

    var rem_vram = usable_vram;
    var rem_ram = usable_ram;
    var fits = true;

    if (rem_vram >= base_required) {
        rem_vram -= base_required;
    } else {
        const spill = base_required - rem_vram;
        rem_vram = 0;
        if (rem_ram >= spill) {
            rem_ram -= spill;
        } else {
            rem_ram = 0;
            fits = false;
        }
    }

    const vram_experts: u32 = if (fits)
        @intCast(@min(rem_vram / model.expert_slab_bytes, @as(u64, model.total_experts)))
    else
        0;
    rem_vram -|= @as(u64, vram_experts) * model.expert_slab_bytes;

    const after_vram = model.total_experts - vram_experts;
    const ram_experts: u32 = if (fits)
        @intCast(@min(rem_ram / model.expert_slab_bytes, @as(u64, after_vram)))
    else
        0;
    rem_ram -|= @as(u64, ram_experts) * model.expert_slab_bytes;

    const ssd_experts = model.total_experts - vram_experts - ram_experts;
    const ssd_expert_bytes = @as(u64, ssd_experts) * model.expert_slab_bytes;

    const engram = try engram_ssd.decidePolicy(.{
        .table_bytes = model.engram_table_bytes,
        .ram_headroom_bytes = rem_ram,
        .vram_headroom_bytes = rem_vram,
    });
    const ssd_total_bytes = ssd_expert_bytes +| (if (engram.offloaded) model.engram_table_bytes else 0);
    if (ssd_total_bytes > hw.nvme_free_bytes) fits = false;

    const pcts = cache.splitPercentages(vram_experts, ram_experts, ssd_experts);
    var rating: FitRating = if (!fits)
        .XS
    else if (pcts[0] >= 90)
        .L
    else if (@as(u16, pcts[0]) + @as(u16, pcts[1]) >= 70 and pcts[0] >= 20)
        .M
    else if (@as(u16, pcts[0]) + @as(u16, pcts[1]) >= 30)
        .S
    else
        .XS;

    // Incorporate measured host RAM and NVMe bandwidth into cold-miss cost and fit grade.
    const est_cold_slab_ms = @as(f64, @floatFromInt(model.expert_slab_bytes)) / (hw.probe.nvme_bw_gbps * 1e6);
    const nvme_slow = (pcts[2] > 0 or engram.offloaded) and hw.probe.nvme_bw_gbps < 2.5;
    const ram_slow = pcts[1] > 40 and hw.probe.ram_bw_gbps < 25.0;
    const bw_limited = fits and (nvme_slow or ram_slow);
    if (bw_limited) rating = rating.downgrade();

    return .{
        .model_name = model.name,
        .rating = rating,
        .fits = fits,
        .bw_limited = bw_limited,
        .est_cold_slab_ms = est_cold_slab_ms,
        .gpu_gb = @intCast((hw.gpu_vram_bytes + gib / 2) / gib),
        .ram_gb = @intCast((hw.ram_bytes + gib / 2) / gib),
        .context_tokens = model.context_tokens,
        .vram_hot_experts = vram_experts,
        .ram_warm_experts = ram_experts,
        .ssd_cold_experts = ssd_experts,
        .total_experts = model.total_experts,
        .vram_hot_pct = pcts[0],
        .ram_warm_pct = pcts[1],
        .ssd_cold_pct = pcts[2],
        .vram_bytes = usable_vram -| rem_vram,
        .ram_bytes = usable_ram -| rem_ram,
        .ssd_bytes = ssd_total_bytes,
        .kv_bytes = kv_bytes,
        .engram = engram,
        .probe = hw.probe,
    };
}

/// Formats a context window size as a compact label such as `128K` or `1M`.
pub fn formatContext(tokens: u32, buf: []u8) ![]const u8 {
    if (tokens >= 1024 * 1024 and tokens % (1024 * 1024) == 0) {
        return std.fmt.bufPrint(buf, "{d}M", .{tokens / (1024 * 1024)});
    }
    if (tokens >= 1024 and tokens % 1024 == 0) {
        return std.fmt.bufPrint(buf, "{d}K", .{tokens / 1024});
    }
    return std.fmt.bufPrint(buf, "{d}", .{tokens});
}

/// Writes the single-line plain-English hardware fit headline to `w`.
pub fn writeHeadline(card: FitCard, w: *std.Io.Writer) !void {
    var ctx_buf: [24]u8 = undefined;
    const ctx_label = try formatContext(card.context_tokens, &ctx_buf);
    const verb = if (card.fits) "Fits" else "Exceeds";
    try w.print(
        "{s} {d} GB GPU + {d} GB RAM at {s} ctx — Hot VRAM: {d}% experts, Warm RAM: {d}%, Cold NVMe: {d}%",
        .{
            verb,
            card.gpu_gb,
            card.ram_gb,
            ctx_label,
            card.vram_hot_pct,
            card.ram_warm_pct,
            card.ssd_cold_pct,
        },
    );
}

/// Writes a concise plain-English terminal fit card with tier splits and measured bandwidths.
pub fn writeTerminalCard(card: FitCard, w: *std.Io.Writer) !void {
    try w.print("[{s}] {s}\n", .{ card.rating.label(), card.model_name });
    try writeHeadline(card, w);
    try w.print(
        "\nExperts: {d} hot / {d} warm / {d} cold ({d} total)\n",
        .{ card.vram_hot_experts, card.ram_warm_experts, card.ssd_cold_experts, card.total_experts },
    );
    try w.print(
        "Probe: RAM {d:.1} GB/s, NVMe {d:.1} GB/s ({s}) | Engram SSD offload: {s}\n",
        .{
            card.probe.ram_bw_gbps,
            card.probe.nvme_bw_gbps,
            if (card.probe.nvme_direct_io) "direct" else "buffered",
            if (card.engram.offloaded) "active" else "resident",
        },
    );
}
