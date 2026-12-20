const std = @import("std");
const cache = @import("cache.zig");

// Micro-bench for planPrefetch: dedup cost over a next-stage expert list across all three tiers.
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

    const total_experts: u32 = if (args.len > 1) try std.fmt.parseInt(u32, args[1], 10) else 8192;
    const list_len: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 512;
    const iters: usize = if (args.len > 3) try std.fmt.parseInt(usize, args[3], 10) else 8;

    const slab_bytes: usize = 4096;
    const cold = try arena.alignedAlloc(u8, .fromByteUnits(16), @as(usize, total_experts) * slab_bytes);
    for (cold, 0..) |*b, i| b.* = @truncate(i *% 2654435761);
    var tc = try cache.TierCache.init(alloc, .{
        .total_experts = total_experts,
        .vram_slots = 64,
        .ram_slots = 256,
        .slab_bytes = slab_bytes,
    }, .{ .memory = cold });
    defer tc.deinit();
    try tc.seedInitial();

    const req = try arena.alloc(u32, list_len);
    var prng = std.Random.DefaultPrng.init(777);
    for (req) |*e| {
        const r = prng.random();
        // ~1/3 duplicates of an earlier entry, the rest spread over hot/warm/cold tiers.
        e.* = if (r.uintLessThan(u8, 3) == 0) req[r.uintLessThan(usize, @max(1, list_len / 3))] else r.intRangeAtMost(u32, 0, total_experts - 1);
    }
    const ops = try arena.alloc(cache.PrefetchOp, list_len);
    const opts: cache.PrefetchOptions = .{
        .overlap_stage = .shared_expert,
        .stage_compute_us = 400.0,
        .pcie_bw_gbps = 32.0,
        .nvme_bw_gbps = 6.0,
        .max_inflight = list_len,
        .max_bytes_per_stage = 1 << 30,
    };

    var seq: u64 = 0;
    var ns_total: u64 = 0;
    for (0..iters) |_| {
        const started = std.Io.Clock.awake.now(init.io);
        const plan = try cache.planPrefetch(&tc, req, opts, ops);
        ns_total += @intCast(started.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds());
        seq = mix(seq, plan.queued_count, (@as(u64, plan.skipped_hot) << 32) | @as(u64, plan.skipped_duplicate));
        for (ops[0..plan.queued_count]) |op| seq = mix(seq, op.expert_id, @backingInt(op.kind));
        seq = mix(seq, plan.queued_bytes, @bitCast(plan.total_transfer_us));
    }
    std.debug.print("experts={d} list={d} iters={d} ns/plan={d} seq={x}\n", .{ total_experts, list_len, iters, @divTrunc(ns_total, iters), seq });
}
