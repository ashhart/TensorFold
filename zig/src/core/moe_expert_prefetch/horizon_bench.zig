const std = @import("std");
const mq = @import("root.zig");
const config = mq.config;
const prefetcher = mq.prefetcher;
const horizon_queue = mq.horizon_queue;

// Micro-bench for planHorizon: full-expert horizons over a deep MoE model, stepping layers forward.
fn mix(seq: u64, a: u64, b: u64) u64 {
    var h = seq ^ (a +% 0x9e3779b97f4a7c15);
    h = std.math.rotl(u64, h, 13);
    h = (h ^ b) *% 0xbf58476d1ce4e5b9;
    return h;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const alloc = init.gpa;

    const layers: u16 = if (args.len > 1) try std.fmt.parseInt(u16, args[1], 10) else 64;
    const experts: u16 = if (args.len > 2) try std.fmt.parseInt(u16, args[2], 10) else 256;
    const steps: u16 = if (args.len > 3) try std.fmt.parseInt(u16, args[3], 10) else 48;
    const iters: u16 = if (args.len > 4) try std.fmt.parseInt(u16, args[4], 10) else 16;

    const policy: config.PrefetchPolicy = .{
        .num_layers = layers,
        .num_experts = experts,
        .resident_vram_slots_per_layer = 8,
        .max_prefetch_per_step = 32,
        .step_byte_budget = std.math.maxInt(u64) / 4,
        .expert_bytes = 4 * 1024 * 1024,
        .hysteresis_pin_ticks = 1,
        .aging_interval_ticks = 32,
    };
    const hcfg: horizon_queue.HorizonConfig = .{
        .horizon_layers = 8,
        .max_queue_depth = 128,
        .max_step_prefetches = 32,
        .step_byte_budget = std.math.maxInt(u64) / 4,
        .bandwidth_bytes_per_ms = 32 * 1024 * 1024,
        .transfer_overhead_us = 25,
        .layer_compute_budget_us = 600,
        .hysteresis_score_margin = 3,
    };

    const cand_experts = try arena.alloc(u16, experts);
    for (cand_experts, 0..) |*e, i| e.* = @intCast(i);
    const cands = try arena.alloc(horizon_queue.LayerCandidates, hcfg.horizon_layers);
    const expert_ids = try arena.alloc([]const u16, hcfg.horizon_layers);
    for (expert_ids) |*s| s.* = cand_experts;
    const scheduled = try arena.alloc(horizon_queue.QueuedPrefetch, hcfg.max_step_prefetches);
    const receipts = try arena.alloc(horizon_queue.ResidencyReceipt, hcfg.max_queue_depth + hcfg.max_step_prefetches);

    var seq: u64 = 0;
    var ns_total: u64 = 0;
    var count: u64 = 0;
    for (0..iters) |_| {
        var pf = try prefetcher.ExpertPrefetcher.init(alloc, policy);
        defer pf.deinit();
        var hq = try horizon_queue.HorizonQueue.init(alloc, policy, hcfg);
        defer hq.deinit();
        var tick: u64 = 1;
        for (0..steps) |s| {
            const current: u16 = @intCast(s);
            if (current + 1 >= layers) break;
            for (cands, 0..) |*lc, h| {
                lc.layer_idx = current + 1 + @as(u16, @intCast(h));
                if (lc.layer_idx >= layers) lc.layer_idx = layers - 1;
                lc.expert_ids = expert_ids[h];
            }
            const started = std.Io.Clock.awake.now(init.io);
            const plan = try hq.planHorizon(&pf, null, current, cands, tick, scheduled, receipts);
            ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
            count += 1;
            seq = mix(seq, plan.scheduled_count, plan.dedup_inflight_count);
            seq = mix(seq, plan.evicted_count, plan.cancelled_stale_count);
            seq = mix(seq, plan.scheduled_bytes, plan.exposed_stall_us);
            for (scheduled[0..plan.scheduled_count]) |item| {
                seq = mix(seq, (@as(u64, item.layer_idx) << 16) | item.expert_id, item.score);
            }
            tick += 1;
        }
    }
    std.debug.print("layers={d} experts={d} steps={d} iters={d} ns/plan={d} plans={d} seq={x}\n", .{ layers, experts, steps, iters, @divTrunc(ns_total, @max(count, 1)), count, seq });
}
