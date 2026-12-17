//! Heterogeneous multi-GPU auto-split planner for mixed VRAM and PCIe bandwidth rigs.

const std = @import("std");

const Allocator = std.mem.Allocator;

/// Physical GPU descriptor participating in a heterogeneous split plan.
pub const GpuSpec = struct {
    device_index: u32,
    name: []const u8,
    vram_bytes: u64,
    min_headroom_bytes: u64,
    pcie_bw_gbps: f64,
};

/// Workload memory requirements and headroom guardrails for multi-GPU splitting.
pub const SplitRequest = struct {
    total_experts: u32,
    expert_slab_bytes: u64,
    total_kv_bytes: u64,
    shared_replicated_bytes: u64,
    total_layers: u32,
    floor_fraction_num: u64 = 1,
    floor_fraction_den: u64 = 16,
    allow_overflow_to_host: bool = false,
};

/// Deterministic per-rank expert, layer, KV, and headroom assignment.
pub const RankAssignment = struct {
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

/// Balanced heterogeneous multi-GPU plan owning its sorted rank assignments.
pub const SplitPlan = struct {
    gpa: Allocator,
    ranks: []RankAssignment,
    assigned_experts: u32,
    overflow_experts: u32,
    assigned_kv_bytes: u64,
    total_layers: u32,

    pub fn deinit(self: *SplitPlan) void {
        self.gpa.free(self.ranks);
        self.* = undefined;
    }
};

const Candidate = struct {
    spec: GpuSpec,
    floor_bytes: u64,
    usable_bytes: u64,
    kv_bytes: u64 = 0,
    expert_slots: u32 = 0,
    expert_count: u32 = 0,
    layer_count: u32 = 0,
};

/// Computes conservative ceiling fractional headroom using wide u128 arithmetic.
pub fn requiredFloor(spec: GpuSpec, req: SplitRequest) u64 {
    const num: u128 = @as(u128, spec.vram_bytes) * @as(u128, req.floor_fraction_num);
    const den: u128 = @as(u128, req.floor_fraction_den);
    const frac: u64 = @intCast((num + den - 1) / den);
    return @max(spec.min_headroom_bytes, frac);
}

fn candidateHigher(_: void, a: Candidate, b: Candidate) bool {
    if (a.usable_bytes != b.usable_bytes) return a.usable_bytes > b.usable_bytes;
    if (a.spec.pcie_bw_gbps != b.spec.pcie_bw_gbps) return a.spec.pcie_bw_gbps > b.spec.pcie_bw_gbps;
    return a.spec.device_index < b.spec.device_index;
}

/// Computes a balanced, fail-closed multi-GPU expert and KV split across mixed GPUs.
pub fn planSplit(gpa: Allocator, gpus: []const GpuSpec, req: SplitRequest) !SplitPlan {
    if (gpus.len == 0) return error.NoGpus;
    if (req.total_experts == 0 or req.expert_slab_bytes == 0 or req.total_layers == 0) return error.InvalidSplitRequest;
    if (req.floor_fraction_den == 0 or req.floor_fraction_num >= req.floor_fraction_den) return error.InvalidSplitRequest;

    for (gpus, 0..) |g, i| {
        if (g.vram_bytes == 0 or !std.math.isFinite(g.pcie_bw_gbps) or g.pcie_bw_gbps <= 0.0) {
            return error.InvalidGpuSpec;
        }
        for (gpus[i + 1 ..]) |other| {
            if (g.device_index == other.device_index) return error.DuplicateDevice;
        }
    }

    const cands = try gpa.alloc(Candidate, gpus.len);
    defer gpa.free(cands);

    var total_usable: u128 = 0;
    var max_pcie: f64 = 0.0;
    for (gpus, 0..) |g, i| {
        const floor = requiredFloor(g, req);
        const mandatory = std.math.add(u64, floor, req.shared_replicated_bytes) catch return error.InsufficientHeadroom;
        if (g.vram_bytes < mandatory) return error.InsufficientHeadroom;
        const usable = g.vram_bytes - mandatory;
        cands[i] = .{ .spec = g, .floor_bytes = floor, .usable_bytes = usable };
        total_usable += usable;
        if (g.pcie_bw_gbps > max_pcie) max_pcie = g.pcie_bw_gbps;
    }

    if (total_usable < req.total_kv_bytes) return error.InsufficientTotalVram;

    std.mem.sort(Candidate, cands, {}, candidateHigher);

    try distributeKv(cands, req.total_kv_bytes, total_usable);

    var total_slots: u64 = 0;
    for (cands) |*c| {
        const rem = c.usable_bytes - c.kv_bytes;
        const slots_u64 = rem / req.expert_slab_bytes;
        c.expert_slots = @intCast(@min(slots_u64, @as(u64, std.math.maxInt(u32))));
        total_slots += c.expert_slots;
    }

    if (total_slots < req.total_experts and !req.allow_overflow_to_host) {
        return error.InsufficientTotalVram;
    }
    const target_experts: u32 = @intCast(@min(@as(u64, req.total_experts), total_slots));
    try distributeExperts(gpa, cands, target_experts, max_pcie);
    distributeLayers(cands, req.total_layers, total_usable);

    const ranks = try gpa.alloc(RankAssignment, cands.len);
    errdefer gpa.free(ranks);

    var expert_cursor: u32 = 0;
    var layer_cursor: u32 = 0;
    var assigned_kv: u64 = 0;
    for (cands, 0..) |c, i| {
        const used_experts = @as(u64, c.expert_count) * req.expert_slab_bytes;
        const consumed = req.shared_replicated_bytes + c.kv_bytes + used_experts;
        const min_floor = requiredFloor(c.spec, req);
        if (consumed > c.spec.vram_bytes or c.spec.vram_bytes - consumed < min_floor) {
            return error.InsufficientHeadroom;
        }
        ranks[i] = .{
            .rank = @intCast(i),
            .device_index = c.spec.device_index,
            .name = c.spec.name,
            .vram_bytes = c.spec.vram_bytes,
            .headroom_bytes = c.spec.vram_bytes - consumed,
            .pcie_bw_gbps = c.spec.pcie_bw_gbps,
            .expert_slots = c.expert_slots,
            .expert_start = expert_cursor,
            .expert_count = c.expert_count,
            .layer_start = layer_cursor,
            .layer_count = c.layer_count,
            .kv_bytes = c.kv_bytes,
        };
        expert_cursor += c.expert_count;
        layer_cursor += c.layer_count;
        assigned_kv += c.kv_bytes;
    }

    return .{
        .gpa = gpa,
        .ranks = ranks,
        .assigned_experts = expert_cursor,
        .overflow_experts = req.total_experts - expert_cursor,
        .assigned_kv_bytes = assigned_kv,
        .total_layers = layer_cursor,
    };
}

fn distributeKv(cands: []Candidate, total_kv: u64, total_usable: u128) !void {
    if (total_kv == 0) return;
    var assigned: u64 = 0;
    for (cands) |*c| {
        const share_u128 = (@as(u128, total_kv) * @as(u128, c.usable_bytes)) / total_usable;
        const share: u64 = @intCast(@min(share_u128, @as(u128, c.usable_bytes)));
        c.kv_bytes = share;
        assigned += share;
    }
    var rem = total_kv - assigned;
    for (cands) |*c| {
        if (rem == 0) break;
        const room = c.usable_bytes - c.kv_bytes;
        const give = @min(rem, room);
        c.kv_bytes += give;
        rem -= give;
    }
    if (rem != 0) return error.InsufficientTotalVram;
}

fn distributeExperts(gpa: Allocator, cands: []Candidate, target: u32, max_pcie: f64) !void {
    if (target == 0) return;
    const weights = try gpa.alloc(f64, cands.len);
    defer gpa.free(weights);
    const fracs = try gpa.alloc(f64, cands.len);
    defer gpa.free(fracs);

    var weight_sum: f64 = 0.0;
    for (cands, 0..) |c, i| {
        const pcie_factor = 0.85 + 0.15 * (c.spec.pcie_bw_gbps / max_pcie);
        const w = @as(f64, @floatFromInt(c.expert_slots)) * pcie_factor;
        weights[i] = w;
        weight_sum += w;
    }

    var assigned: u32 = 0;
    for (cands, 0..) |*c, i| {
        if (weight_sum <= 0.0 or c.expert_slots == 0) {
            c.expert_count = 0;
            fracs[i] = 0.0;
            continue;
        }
        const exact = (@as(f64, @floatFromInt(target)) * weights[i]) / weight_sum;
        const floor_val: u32 = @intFromFloat(@floor(exact));
        const clamped = @min(floor_val, c.expert_slots);
        c.expert_count = clamped;
        assigned += clamped;
        fracs[i] = if (clamped < c.expert_slots) exact - @floor(exact) else -1.0;
    }

    while (assigned < target) {
        var best: ?usize = null;
        var best_frac: f64 = -2.0;
        for (cands, 0..) |c, i| {
            if (c.expert_count >= c.expert_slots) continue;
            if (fracs[i] > best_frac) {
                best_frac = fracs[i];
                best = i;
            }
        }
        const idx = best orelse return error.InsufficientTotalVram;
        cands[idx].expert_count += 1;
        assigned += 1;
        fracs[idx] = -1.0;
    }
}

fn distributeLayers(cands: []Candidate, total_layers: u32, total_usable: u128) void {
    var assigned: u32 = 0;
    for (cands) |*c| {
        const share: u32 = if (total_usable == 0)
            0
        else
            @intCast((@as(u128, total_layers) * @as(u128, c.usable_bytes)) / total_usable);
        c.layer_count = share;
        assigned += share;
    }
    var idx: usize = 0;
    while (assigned < total_layers) : (idx = (idx + 1) % cands.len) {
        cands[idx].layer_count += 1;
        assigned += 1;
    }
}
