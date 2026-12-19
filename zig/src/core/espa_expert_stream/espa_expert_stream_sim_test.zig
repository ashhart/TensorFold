//! End-to-end bit-exact simulation, cyclic anchor-protection verification, and exhaustive OOM failure tests.
const std = @import("std");
const testing = std.testing;
const mod = @import("root.zig");

const ExpertId = mod.ExpertId;
const RowLayout = mod.RowLayout;
const RowPackManifest = mod.RowPackManifest;
const InclusiveCache = mod.InclusiveCache;
const WavePrefillScheduler = mod.WavePrefillScheduler;
const WaveGroup = mod.WaveGroup;

test "simulation: bit-exact multi-layer SSD -> Host -> GPU byte streaming with SHA-256 verification" {
    const allocator = testing.allocator;
    const num_layers: u16 = 6;
    const experts_per_layer: u16 = 12;
    const gpu_slots: u32 = 10;
    const host_slots: u32 = 24;

    const specs = [_]mod.TensorSpec{
        .{ .byte_len = 1280, .align_bytes = 64 },
        .{ .byte_len = 1280, .align_bytes = 64 },
        .{ .byte_len = 1024, .align_bytes = 64 },
    };
    const layout = try RowLayout.init(.{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .format = .mxfp8,
        .tensors = &specs,
    });
    const stride: usize = @intCast(layout.stride_bytes);
    try testing.expectEqual(@as(usize, 4096), stride);

    const ssd_pack = try allocator.alloc(u8, @intCast(layout.total_bytes));
    defer allocator.free(ssd_pack);
    @memset(ssd_pack, 0);

    var manifest = try RowPackManifest.init(allocator, layout);
    defer manifest.deinit();

    var prng = std.Random.DefaultPrng.init(0xE59A_1049);
    const rng = prng.random();
    var t0: [1280]u8 = undefined;
    var t1: [1280]u8 = undefined;
    var t2: [1024]u8 = undefined;

    for (0..num_layers) |l| {
        for (0..experts_per_layer) |e| {
            rng.bytes(&t0);
            rng.bytes(&t1);
            rng.bytes(&t2);
            const id: ExpertId = .{ .layer = @intCast(l), .expert = @intCast(e) };
            const off: usize = @intCast(try layout.relativeRowOffset(id));
            const digest = try layout.packRow(ssd_pack[off .. off + stride], &.{ &t0, &t1, &t2 });
            try manifest.setDigest(id, digest);
        }
    }
    try manifest.validatePackRegion(ssd_pack);

    const host_arena = try allocator.alloc(u8, host_slots * stride);
    defer allocator.free(host_arena);
    @memset(host_arena, 0);

    const gpu_arena = try allocator.alloc(u8, gpu_slots * stride);
    defer allocator.free(gpu_arena);
    @memset(gpu_arena, 0);

    var cache = try InclusiveCache.init(allocator, .{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .row_stride_bytes = layout.stride_bytes,
        .gpu_slots = gpu_slots,
        .host_slots = host_slots,
        .anchor_per_layer = true,
    });
    defer cache.deinit();

    var sched = try WavePrefillScheduler.init(allocator, .{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .bank_capacity = 2,
        .wave_width = 2,
    });
    defer sched.deinit();

    var h1: [12]ExpertId = undefined;
    var h2: [12]ExpertId = undefined;
    var m: [12]ExpertId = undefined;
    var wave_exps: [12]ExpertId = undefined;
    var wave_groups: [12]WaveGroup = undefined;

    for (0..40) |step| {
        const layer: u16 = @intCast(step % num_layers);
        const cold_a: u16 = @intCast(1 + (step % (experts_per_layer - 1)));
        const cold_b: u16 = @intCast(1 + ((step * 3 + 2) % (experts_per_layer - 1)));
        const routed = [_]u16{ 0, cold_a, cold_b };

        const plan = try cache.planDecodeStep(layer, &routed, &h1, &h2, &m);
        for (plan.h1_gpu_hits) |id| {
            const gs = (try cache.gpuSlotOf(id)).?;
            try manifest.verifyExpertRow(id, gpu_arena[gs * stride ..][0..stride]);
            _ = try cache.touchGpu(id);
            _ = try cache.pinGpu(id);
        }
        for (plan.h2_host_hits) |id| _ = try cache.pinHostDma(id);

        for (plan.h2_host_hits) |id| {
            const tk = try cache.beginH2d(id);
            @memcpy(
                gpu_arena[tk.gpu_slot * stride ..][0..stride],
                host_arena[tk.host_slot * stride ..][0..stride],
            );
            try cache.completeH2d(tk);
            _ = try cache.pinGpu(id);
        }
        for (plan.m_ssd_misses) |id| {
            const stk = try cache.beginSsdLoad(id);
            const off: usize = @intCast(try layout.relativeRowOffset(id));
            @memcpy(
                host_arena[stk.host_slot * stride ..][0..stride],
                ssd_pack[off .. off + stride],
            );
            try manifest.verifyExpertRow(id, host_arena[stk.host_slot * stride ..][0..stride]);
            try cache.completeSsdLoad(stk);

            const htk = try cache.beginH2d(id);
            @memcpy(
                gpu_arena[htk.gpu_slot * stride ..][0..stride],
                host_arena[htk.host_slot * stride ..][0..stride],
            );
            try cache.completeH2d(htk);
            _ = try cache.pinGpu(id);
        }

        for (plan.h1_gpu_hits) |id| {
            const gs = (try cache.gpuSlotOf(id)).?;
            try manifest.verifyExpertRow(id, gpu_arena[gs * stride ..][0..stride]);
            try cache.unpinGpu(id);
        }
        for (plan.h2_host_hits) |id| {
            const gs = (try cache.gpuSlotOf(id)).?;
            try manifest.verifyExpertRow(id, gpu_arena[gs * stride ..][0..stride]);
            try cache.unpinGpu(id);
            try cache.unpinHostDma(id);
        }
        for (plan.m_ssd_misses) |id| {
            const gs = (try cache.gpuSlotOf(id)).?;
            try manifest.verifyExpertRow(id, gpu_arena[gs * stride ..][0..stride]);
            try cache.unpinGpu(id);
        }
        try cache.verifyInvariants();

        if (step % 10 == 9) {
            const chunk_routes = [_]u16{ 0, 2, 4, 6, 8, 10 };
            const wp = try sched.buildPlan(&cache, layer, &chunk_routes, &wave_exps, &wave_groups);
            var active_compute: ?mod.FenceToken = null;
            for (wp.waves) |wg| {
                if (wg.is_resident_hit_wave) continue;
                const load_fence = try sched.beginLoadWave(layer, wg);
                if (active_compute) |cf| {
                    try sched.signalComputeDone(cf);
                    active_compute = null;
                }
                try sched.signalTransferDone(load_fence);
                try sched.beginComputeWave(load_fence);
                active_compute = load_fence;
            }
            if (active_compute) |cf| try sched.signalComputeDone(cf);
            try testing.expect(sched.isIdle());
        }
    }

    try testing.expectEqual(@as(u64, 0), cache.stats.d2h_transfers);
    try testing.expect(sched.stats.overlapped_loads > 0);
}

test "simulation: 1-anchor-per-layer beats plain LRU on cyclic multi-layer MoE decode" {
    const num_layers: u16 = 12;
    const experts_per_layer: u16 = 8;

    var with_anchor = try InclusiveCache.init(testing.allocator, .{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .row_stride_bytes = 4096,
        .gpu_slots = 14,
        .host_slots = 32,
        .anchor_per_layer = true,
    });
    defer with_anchor.deinit();

    var plain_lru = try InclusiveCache.init(testing.allocator, .{
        .num_layers = num_layers,
        .experts_per_layer = experts_per_layer,
        .row_stride_bytes = 4096,
        .gpu_slots = 14,
        .host_slots = 32,
        .anchor_per_layer = false,
    });
    defer plain_lru.deinit();

    for (0..num_layers) |l| try with_anchor.setLayerAnchor(@intCast(l), 0);

    var h1: [8]ExpertId = undefined;
    var h2: [8]ExpertId = undefined;
    var m: [8]ExpertId = undefined;

    for (0..16) |pass| {
        for (0..num_layers) |l| {
            const cold: u16 = @intCast(1 + ((pass + l) % (experts_per_layer - 1)));
            const routed = [_]u16{ 0, cold };

            const p_anchor = try with_anchor.planDecodeStep(@intCast(l), &routed, &h1, &h2, &m);
            try with_anchor.executeDecodePlan(p_anchor);

            const p_lru = try plain_lru.planDecodeStep(@intCast(l), &routed, &h1, &h2, &m);
            try plain_lru.executeDecodePlan(p_lru);
        }
    }

    try with_anchor.verifyInvariants();
    try plain_lru.verifyInvariants();
    try testing.expectEqual(@as(u64, 0), with_anchor.stats.d2h_transfers);
    try testing.expect(with_anchor.stats.anchor_evictions_avoided > 0);
    try testing.expect(with_anchor.stats.h1_gpu_hits > plain_lru.stats.h1_gpu_hits);
}

fn oomInitManifest(allocator: std.mem.Allocator) !void {
    const specs = [_]mod.TensorSpec{.{ .byte_len = 256, .align_bytes = 64 }};
    const layout = try RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 4,
        .tensors = &specs,
    });
    var manifest = try RowPackManifest.init(allocator, layout);
    manifest.deinit();
}

fn oomInitCache(allocator: std.mem.Allocator) !void {
    var cache = try InclusiveCache.init(allocator, .{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 4,
    });
    cache.deinit();
}

fn oomInitWave(allocator: std.mem.Allocator) !void {
    var sched = try WavePrefillScheduler.init(allocator, .{
        .num_layers = 2,
        .experts_per_layer = 4,
        .bank_capacity = 2,
        .wave_width = 2,
    });
    sched.deinit();
}

test "oom: RowPackManifest, InclusiveCache, and WavePrefillScheduler unwind cleanly on allocation failure" {
    try testing.checkAllAllocationFailures(testing.allocator, oomInitManifest, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomInitCache, .{});
    try testing.checkAllAllocationFailures(testing.allocator, oomInitWave, .{});
}
