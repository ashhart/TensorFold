//! Deterministic unit tests for aligned rows, inclusive 3-tier cache, 1-anchor LRU, DMA pins, and wave prefill.
const std = @import("std");
const testing = std.testing;
const mod = @import("root.zig");

const ExpertId = mod.ExpertId;
const RowLayout = mod.RowLayout;
const RowPackManifest = mod.RowPackManifest;
const InclusiveCache = mod.InclusiveCache;
const CacheConfig = mod.CacheConfig;
const WavePrefillScheduler = mod.WavePrefillScheduler;
const WaveConfig = mod.WaveConfig;
const WaveGroup = mod.WaveGroup;

test "aligned_row: 4 KiB alignment, checked math, verbatim pack and SHA-256 verification" {
    const tensors = [_]mod.TensorSpec{
        .{ .byte_len = 1536, .align_bytes = 64 },
        .{ .byte_len = 1536, .align_bytes = 64 },
        .{ .byte_len = 1040, .align_bytes = 128 },
    };
    const layout = try RowLayout.init(.{
        .num_layers = 4,
        .experts_per_layer = 8,
        .format = .mxfp4,
        .base_offset = 4096,
        .tensors = &tensors,
    });
    try testing.expectEqual(@as(u64, 4112), layout.payload_bytes);
    try testing.expectEqual(@as(u64, 8192), layout.stride_bytes);
    try testing.expectEqual(@as(u64, 4080), layout.paddingBytes());
    try testing.expect(mod.isPageAligned(layout.base_offset, layout.stride_bytes));

    const id: ExpertId = .{ .layer = 2, .expert = 5 };
    const off = try layout.rowOffset(id);
    try testing.expectEqual(@as(u64, 4096 + (2 * 8 + 5) * 8192), off);
    try testing.expect(mod.isPageAligned(off, layout.stride_bytes));
    try testing.expect(ExpertId.eql(id, try layout.expertFromFlat(try layout.flatIndex(id))));

    var row_buf: [8192]u8 = @splat(0xAA);
    var gate: [1536]u8 = undefined;
    var up: [1536]u8 = undefined;
    var down: [1040]u8 = undefined;
    for (&gate, 0..) |*b, i| b.* = @truncate(i * 7 + 3);
    for (&up, 0..) |*b, i| b.* = @truncate(i * 11 + 5);
    for (&down, 0..) |*b, i| b.* = @truncate(i * 13 + 9);

    const digest = try layout.packRow(&row_buf, &.{ &gate, &up, &down });
    try layout.verifyRow(&row_buf, digest);
    try testing.expectEqualSlices(u8, &gate, try layout.tensorSlice(&row_buf, 0));
    try testing.expectEqualSlices(u8, &up, try layout.tensorSlice(&row_buf, 1));
    try testing.expectEqualSlices(u8, &down, try layout.tensorSlice(&row_buf, 2));

    row_buf[17] ^= 0x01;
    try testing.expectError(error.RowDigestMismatch, layout.verifyRow(&row_buf, digest));
    row_buf[17] ^= 0x01;

    row_buf[8191] = 0x01;
    try testing.expectError(error.NonZeroPadding, layout.verifyRow(&row_buf, digest));
}

test "aligned_row: refuses invalid layouts, misaligned offsets, overflows, and corrupt pack regions" {
    const valid = [_]mod.TensorSpec{.{ .byte_len = 512, .align_bytes = 64 }};
    try testing.expectError(error.ZeroLayers, RowLayout.init(.{
        .num_layers = 0,
        .experts_per_layer = 4,
        .tensors = &valid,
    }));
    try testing.expectError(error.ZeroExperts, RowLayout.init(.{
        .num_layers = 4,
        .experts_per_layer = 0,
        .tensors = &valid,
    }));
    try testing.expectError(error.EmptyTensorList, RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 2,
        .tensors = &.{},
    }));
    try testing.expectError(error.UnalignedBaseOffset, RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 2,
        .base_offset = 512,
        .tensors = &valid,
    }));
    const bad_align = [_]mod.TensorSpec{.{ .byte_len = 64, .align_bytes = 48 }};
    try testing.expectError(error.InvalidAlignment, RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 2,
        .tensors = &bad_align,
    }));
    const huge = [_]mod.TensorSpec{.{ .byte_len = std.math.maxInt(u64) - 10, .align_bytes = 64 }};
    try testing.expectError(error.Overflow, RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 2,
        .tensors = &huge,
    }));

    const layout = try RowLayout.init(.{
        .num_layers = 1,
        .experts_per_layer = 2,
        .format = .fp8_e4m3,
        .tensors = &valid,
    });
    var manifest = try RowPackManifest.init(testing.allocator, layout);
    defer manifest.deinit();

    var pack: [8192]u8 = @splat(0);
    const t0: [512]u8 = @splat(0x5A);
    const t1: [512]u8 = @splat(0xC3);
    try manifest.setDigest(.{ .layer = 0, .expert = 0 }, try layout.packRow(pack[0..4096], &.{&t0}));
    try testing.expectError(error.UnpopulatedDigest, manifest.validatePackRegion(&pack));
    try manifest.setDigest(.{ .layer = 0, .expert = 1 }, try layout.packRow(pack[4096..8192], &.{&t1}));
    try manifest.validatePackRegion(&pack);
    try testing.expectError(error.PackSizeMismatch, manifest.validatePackRegion(pack[0..4096]));
}

test "inclusive_cache: config validation, budget sizing, inclusivity and zero-D2H eviction" {
    try testing.expectError(error.NonInclusiveCapacity, (CacheConfig{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 5,
        .host_slots = 4,
    }).validate());
    try testing.expectError(error.UnifiedTierMismatch, (CacheConfig{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 4,
        .unified_memory = true,
    }).validate());
    try testing.expectError(error.UnalignedRowStride, (CacheConfig{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4100,
        .gpu_slots = 2,
        .host_slots = 4,
    }).validate());

    const budgeted = try CacheConfig.fromBudgets(4, 8, 8192, 24_576, 65_536, false);
    try testing.expectEqual(@as(u32, 3), budgeted.gpu_slots);
    try testing.expectEqual(@as(u32, 8), budgeted.host_slots);

    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 6,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 4,
        .anchor_per_layer = false,
    });
    defer cache.deinit();

    for (0..3) |e| {
        const id: ExpertId = .{ .layer = 0, .expert = @intCast(e) };
        const st = try cache.beginSsdLoad(id);
        try cache.completeSsdLoad(st);
        const ht = try cache.beginH2d(id);
        try cache.completeH2d(ht);
        try cache.verifyInvariants();
    }

    try testing.expectEqual(mod.Tier.host, try cache.residency(.{ .layer = 0, .expert = 0 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 1 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 2 }));
    try testing.expectEqual(@as(u64, 1), cache.stats.gpu_evictions);
    try testing.expectEqual(@as(u64, 0), cache.stats.d2h_transfers);
}

test "inclusive_cache: 1-anchor-per-layer eviction protection and explicit layer anchor" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 3,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 4,
        .host_slots = 8,
        .anchor_per_layer = true,
    });
    defer cache.deinit();

    const load_gpu = struct {
        fn run(c: *InclusiveCache, id: ExpertId) !void {
            const st = try c.beginSsdLoad(id);
            try c.completeSsdLoad(st);
            const ht = try c.beginH2d(id);
            try c.completeH2d(ht);
        }
    }.run;

    try load_gpu(&cache, .{ .layer = 0, .expert = 0 });
    try load_gpu(&cache, .{ .layer = 1, .expert = 0 });
    try load_gpu(&cache, .{ .layer = 1, .expert = 1 });
    try load_gpu(&cache, .{ .layer = 2, .expert = 0 });
    try cache.verifyInvariants();

    try load_gpu(&cache, .{ .layer = 2, .expert = 1 });
    try cache.verifyInvariants();

    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 0 }));
    try testing.expectEqual(mod.Tier.host, try cache.residency(.{ .layer = 1, .expert = 0 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 1, .expert = 1 }));
    try testing.expect(cache.stats.anchor_evictions_avoided >= 1);

    try cache.setLayerAnchor(2, 0);
    try load_gpu(&cache, .{ .layer = 0, .expert = 1 });
    try cache.verifyInvariants();
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 2, .expert = 0 }));
    try testing.expectEqual(mod.Tier.host, try cache.residency(.{ .layer = 2, .expert = 1 }));
    try testing.expectEqual(@as(u64, 0), cache.stats.d2h_transfers);
}

test "inclusive_cache: pure LRU without LFU frequency bias" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 1,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 4,
        .anchor_per_layer = false,
    });
    defer cache.deinit();

    for (0..2) |e| {
        const id: ExpertId = .{ .layer = 0, .expert = @intCast(e) };
        try cache.completeSsdLoad(try cache.beginSsdLoad(id));
        try cache.completeH2d(try cache.beginH2d(id));
    }

    for (0..25) |_| _ = try cache.touchGpu(.{ .layer = 0, .expert = 0 });
    _ = try cache.touchGpu(.{ .layer = 0, .expert = 1 });

    const id2: ExpertId = .{ .layer = 0, .expert = 2 };
    try cache.completeSsdLoad(try cache.beginSsdLoad(id2));
    try cache.completeH2d(try cache.beginH2d(id2));

    try testing.expectEqual(mod.Tier.host, try cache.residency(.{ .layer = 0, .expert = 0 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 1 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 2 }));
    try cache.verifyInvariants();
}

test "inclusive_cache: in-flight DMA refcount pin protection, exhaustion and rollback safety" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 1,
        .experts_per_layer = 5,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 2,
        .anchor_per_layer = false,
    });
    defer cache.deinit();

    const e0: ExpertId = .{ .layer = 0, .expert = 0 };
    const e1: ExpertId = .{ .layer = 0, .expert = 1 };
    const e2: ExpertId = .{ .layer = 0, .expert = 2 };

    try cache.completeSsdLoad(try cache.beginSsdLoad(e0));
    try cache.completeSsdLoad(try cache.beginSsdLoad(e1));

    const h2d_e0 = try cache.beginH2d(e0);
    try cache.verifyInvariants();
    try testing.expectEqual(mod.Tier.host, try cache.residency(e0));

    const ssd_e2 = try cache.beginSsdLoad(e2);
    try testing.expectEqual(mod.Tier.host, try cache.residency(e0));
    try testing.expectEqual(mod.Tier.ssd, try cache.residency(e1));
    try cache.verifyInvariants();

    try testing.expectError(error.HostSlotsExhausted, cache.beginSsdLoad(.{ .layer = 0, .expert = 3 }));

    try cache.abortSsdLoad(ssd_e2);
    try cache.abortH2d(h2d_e0);
    try cache.verifyInvariants();
    try testing.expectEqual(mod.Tier.host, try cache.residency(e0));
    try testing.expectEqual(mod.Tier.ssd, try cache.residency(e2));
    try testing.expectEqual(@as(u64, 2), cache.stats.rollbacks);

    _ = try cache.pinHostDma(e0);
    _ = try cache.pinHostDma(e0);
    try cache.unpinHostDma(e0);
    try cache.unpinHostDma(e0);
    try testing.expectError(error.PinUnderflow, cache.unpinHostDma(e0));
    try cache.verifyInvariants();
}

test "inclusive_cache: unified-memory collapse mode eliminates H2D copies" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 2,
        .unified_memory = true,
        .anchor_per_layer = true,
    });
    defer cache.deinit();

    var h1: [4]ExpertId = undefined;
    var h2: [4]ExpertId = undefined;
    var m: [4]ExpertId = undefined;

    const plan = try cache.planDecodeStep(0, &.{ 1, 3, 1 }, &h1, &h2, &m);
    try testing.expectEqual(@as(u16, 2), plan.routed_unique_count);
    try testing.expectEqual(@as(usize, 0), plan.h1_gpu_hits.len);
    try testing.expectEqual(@as(usize, 0), plan.h2_host_hits.len);
    try testing.expectEqual(@as(usize, 2), plan.m_ssd_misses.len);
    try testing.expectEqual(@as(u64, 0), plan.h2d_bytes);
    try testing.expectEqual(@as(u64, 8192), plan.ssd_bytes);

    try cache.executeDecodePlan(plan);
    try cache.verifyInvariants();
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 1 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 3 }));
    try testing.expectEqual(try cache.gpuSlotOf(.{ .layer = 0, .expert = 1 }), try cache.hostSlotOf(.{ .layer = 0, .expert = 1 }));
    try testing.expectEqual(@as(u64, 0), cache.stats.d2h_transfers);
}

test "inclusive_cache: malformed unified-memory tickets fail atomically without corruption" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 4,
        .row_stride_bytes = 4096,
        .gpu_slots = 2,
        .host_slots = 2,
        .unified_memory = true,
        .anchor_per_layer = true,
    });
    defer cache.deinit();

    const live_id: ExpertId = .{ .layer = 0, .expert = 0 };
    const live_tk = try cache.beginSsdLoad(live_id);
    try cache.completeSsdLoad(live_tk);
    try cache.verifyInvariants();

    const pending_id: ExpertId = .{ .layer = 1, .expert = 2 };
    const good_tk = try cache.beginSsdLoad(pending_id);
    try testing.expect(good_tk.gpu_slot != live_tk.gpu_slot);

    var bad_none = good_tk;
    bad_none.gpu_slot = mod.none;
    var bad_other = good_tk;
    bad_other.gpu_slot = live_tk.gpu_slot;
    var bad_oob = good_tk;
    bad_oob.gpu_slot = 99;

    const tick_before = cache.tick;
    for ([_]mod.TransferTicket{ bad_none, bad_other, bad_oob }) |bad| {
        try testing.expectError(error.InvalidTicket, cache.completeSsdLoad(bad));
        try testing.expectError(error.InvalidTicket, cache.abortSsdLoad(bad));
        try testing.expectEqual(mod.Tier.ssd, try cache.residency(pending_id));
        try testing.expectEqual(mod.Tier.gpu, try cache.residency(live_id));
        try testing.expectEqual(tick_before, cache.tick);
        try cache.verifyInvariants();
    }

    try cache.completeSsdLoad(good_tk);
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(pending_id));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(live_id));
    try cache.verifyInvariants();

    const abort_id: ExpertId = .{ .layer = 1, .expert = 3 };
    const abort_tk = try cache.beginSsdLoad(abort_id);
    var bad_abort = abort_tk;
    bad_abort.gpu_slot = mod.none;
    try testing.expectError(error.InvalidTicket, cache.abortSsdLoad(bad_abort));
    try testing.expectEqual(mod.Tier.ssd, try cache.residency(abort_id));
    try cache.verifyInvariants();

    try cache.abortSsdLoad(abort_tk);
    try testing.expectEqual(mod.Tier.ssd, try cache.residency(abort_id));
    try cache.verifyInvariants();
}

test "inclusive_cache: Eq. 2 decode overlap planning, capacity refusal, and atomic rollback" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 6,
        .row_stride_bytes = 4096,
        .gpu_slots = 3,
        .host_slots = 5,
        .anchor_per_layer = false,
        .h2d_ns_per_row = 100_000,
        .ssd_ns_per_row = 400_000,
    });
    defer cache.deinit();

    const e0: ExpertId = .{ .layer = 0, .expert = 0 };
    const e1: ExpertId = .{ .layer = 0, .expert = 1 };
    try cache.completeSsdLoad(try cache.beginSsdLoad(e0));
    try cache.completeH2d(try cache.beginH2d(e0));
    try cache.completeSsdLoad(try cache.beginSsdLoad(e1));

    var h1: [6]ExpertId = undefined;
    var h2: [6]ExpertId = undefined;
    var m: [6]ExpertId = undefined;

    try testing.expectError(
        error.InsufficientTierCapacity,
        cache.planDecodeStep(0, &.{ 0, 1, 2, 3 }, &h1, &h2, &m),
    );

    const plan = try cache.planDecodeStep(0, &.{ 0, 1, 2, 0 }, &h1, &h2, &m);
    try testing.expectEqual(@as(u16, 3), plan.routed_unique_count);
    try testing.expectEqual(@as(usize, 1), plan.h1_gpu_hits.len);
    try testing.expectEqual(@as(usize, 1), plan.h2_host_hits.len);
    try testing.expectEqual(@as(usize, 1), plan.m_ssd_misses.len);
    try testing.expectEqual(@as(u64, 500_000), plan.overlap_ns);
    try testing.expectEqual(@as(u64, 600_000), plan.serial_ns);
    try testing.expect(plan.overlap_ns < plan.serial_ns);

    try cache.executeDecodePlan(plan);
    try cache.verifyInvariants();
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 0 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 1 }));
    try testing.expectEqual(mod.Tier.gpu, try cache.residency(.{ .layer = 0, .expert = 2 }));

    const e3: ExpertId = .{ .layer = 0, .expert = 3 };
    const e4: ExpertId = .{ .layer = 0, .expert = 4 };
    try cache.completeSsdLoad(try cache.beginSsdLoad(e3));
    try cache.completeSsdLoad(try cache.beginSsdLoad(e4));
    _ = try cache.pinHostDma(e0);
    _ = try cache.pinHostDma(e1);
    _ = try cache.pinHostDma(.{ .layer = 0, .expert = 2 });
    _ = try cache.pinHostDma(e3);
    _ = try cache.pinHostDma(e4);

    const fail_plan = try cache.planDecodeStep(0, &.{ 0, 3, 5 }, &h1, &h2, &m);
    try testing.expectError(error.HostSlotsExhausted, cache.executeDecodePlan(fail_plan));
    try cache.verifyInvariants();
    try testing.expectEqual(@as(u64, 1), cache.stats.rollbacks);

    try cache.unpinHostDma(e4);
    try cache.unpinHostDma(e3);
    try cache.unpinHostDma(.{ .layer = 0, .expert = 2 });
    try cache.unpinHostDma(e1);
    try cache.unpinHostDma(e0);
    try cache.verifyInvariants();
}

test "wave_prefill: demand-driven alternating A/B banks, explicit fences, hazard refusal and rollback" {
    var cache = try InclusiveCache.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 12,
        .row_stride_bytes = 4096,
        .gpu_slots = 4,
        .host_slots = 8,
    });
    defer cache.deinit();

    try cache.completeSsdLoad(try cache.beginSsdLoad(.{ .layer = 1, .expert = 2 }));
    try cache.completeH2d(try cache.beginH2d(.{ .layer = 1, .expert = 2 }));
    try cache.completeSsdLoad(try cache.beginSsdLoad(.{ .layer = 1, .expert = 7 }));
    try cache.completeSsdLoad(try cache.beginSsdLoad(.{ .layer = 1, .expert = 4 }));

    var sched = try WavePrefillScheduler.init(testing.allocator, .{
        .num_layers = 2,
        .experts_per_layer = 12,
        .bank_capacity = 2,
        .wave_width = 2,
    });
    defer sched.deinit();

    var experts_buf: [12]ExpertId = undefined;
    var waves_buf: [12]WaveGroup = undefined;
    const routes = [_]u16{ 9, 2, 7, 11, 4, 2, 1, 9, 5 };
    const plan = try sched.buildPlan(&cache, 1, &routes, &experts_buf, &waves_buf);

    try testing.expectEqual(@as(u16, 7), plan.total_routed_unique);
    try testing.expectEqual(@as(u16, 1), plan.resident_hits);
    try testing.expectEqual(@as(u16, 2), plan.host_hits);
    try testing.expectEqual(@as(u16, 4), plan.ssd_misses);
    try testing.expectEqual(@as(usize, 4), plan.waves.len);

    try testing.expect(plan.waves[0].is_resident_hit_wave);
    try testing.expectError(error.ResidentWaveNeedsNoTransfer, sched.beginLoadWave(1, plan.waves[0]));

    try testing.expectEqual(mod.Bank.a, plan.waves[1].bank);
    try testing.expectEqual(mod.Bank.b, plan.waves[2].bank);
    try testing.expectEqual(mod.Bank.a, plan.waves[3].bank);

    const f1 = try sched.beginLoadWave(1, plan.waves[1]);
    try testing.expectError(error.TransferNotComplete, sched.beginComputeWave(f1));
    try sched.signalTransferDone(f1);
    try sched.beginComputeWave(f1);

    const f2 = try sched.beginLoadWave(1, plan.waves[2]);
    try testing.expectEqual(@as(u64, 1), sched.stats.overlapped_loads);
    try testing.expectError(error.BankBusy, sched.beginLoadWave(1, plan.waves[3]));

    try sched.signalComputeDone(f1);
    try testing.expectError(error.InvalidFence, sched.signalComputeDone(f1));

    const f3 = try sched.beginLoadWave(1, plan.waves[3]);
    try sched.abortWave(f3);
    try testing.expectEqual(mod.BankState.idle, sched.bankState(.a));
    try testing.expectEqual(mod.BankState.loading, sched.bankState(.b));

    try sched.signalTransferDone(f2);
    try sched.beginComputeWave(f2);
    try sched.signalComputeDone(f2);
    try testing.expect(sched.isIdle());
    try testing.expectEqual(@as(u64, 1), sched.stats.aborted_waves);
}

test "aligned_row: EXL3 format tag, ragged packRowPadded, and zero-tail tensorSliceLen checks" {
    const spans = [_]mod.TensorSpec{
        .{ .byte_len = 1024, .align_bytes = 64 },
        .{ .byte_len = 1024, .align_bytes = 64 },
        .{ .byte_len = 768, .align_bytes = 64 },
    };
    const layout = try RowLayout.init(.{
        .num_layers = 2,
        .experts_per_layer = 4,
        .format = .exl3,
        .base_offset = mod.page_align,
        .tensors = &spans,
    });
    try testing.expectEqual(mod.WeightFormat.exl3, layout.format);
    try testing.expectEqual(@as(u64, 4096), layout.stride_bytes);

    var row_uniform: [4096]u8 = @splat(0xEE);
    var row_padded: [4096]u8 = @splat(0xFF);
    var full0: [1024]u8 = undefined;
    var full1: [1024]u8 = undefined;
    var full2: [768]u8 = undefined;
    for (&full0, 0..) |*b, i| b.* = @truncate(i * 3 + 1);
    for (&full1, 0..) |*b, i| b.* = @truncate(i * 5 + 2);
    for (&full2, 0..) |*b, i| b.* = @truncate(i * 7 + 3);

    // Full-length slices match packRow bit-for-bit.
    const d_exact = try layout.packRow(&row_uniform, &.{ &full0, &full1, &full2 });
    const d_pad_full = try layout.packRowPadded(&row_padded, &.{ &full0, &full1, &full2 });
    try testing.expectEqualSlices(u8, &d_exact, &d_pad_full);
    try testing.expectEqualSlices(u8, &row_uniform, &row_padded);

    // Ragged shorter slices zero-pad the span tail and verify cleanly.
    const d_ragged = try layout.packRowPadded(&row_padded, &.{ full0[0..512], full1[0..768], full2[0..384] });
    try layout.verifyRow(&row_padded, d_ragged);
    try testing.expectEqualSlices(u8, full0[0..512], try layout.tensorSliceLen(&row_padded, 0, 512));
    try testing.expectEqualSlices(u8, full1[0..768], try layout.tensorSliceLen(&row_padded, 1, 768));
    try testing.expectEqualSlices(u8, full2[0..384], try layout.tensorSliceLen(&row_padded, 2, 384));

    // Zero length and over-length slices are refused.
    try testing.expectError(error.ZeroTensorLength, layout.packRowPadded(&row_padded, &.{ &.{}, &full1, &full2 }));
    var too_big: [1025]u8 = @splat(1);
    try testing.expectError(error.TensorLengthMismatch, layout.packRowPadded(&row_padded, &.{ &too_big, &full1, &full2 }));
    try testing.expectError(error.ZeroTensorLength, layout.tensorSliceLen(&row_padded, 0, 0));
    try testing.expectError(error.TensorLengthMismatch, layout.tensorSliceLen(&row_padded, 0, 1025));

    // Non-zero byte inside the ragged tail of span 0 is refused.
    row_padded[512] = 0x01;
    try testing.expectError(error.NonZeroPadding, layout.tensorSliceLen(&row_padded, 0, 512));
}
