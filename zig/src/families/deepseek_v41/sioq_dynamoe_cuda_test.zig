//! Host unit tests for CUDA SiOQ-DynaMoE sizing, compaction, staging, and tally gates.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const sioq = core.sioq_v098_types;
const lru = core.sioq_dynamoe_lru;
const dk = @import("dsv41_kernels");
const dm_mod = @import("sioq_dynamoe_cuda.zig");
const DynaMoE = dm_mod.DynaMoE;
const LayerCold = dm_mod.LayerCold;
const CptExpertMeta = dm_mod.CptExpertMeta;
const CPT_EXPERT_ELIDED_OFF = dm_mod.CPT_EXPERT_ELIDED_OFF;
const STAGING_SLOTS = dm_mod.STAGING_SLOTS;
const SLOT_BYTES = dm_mod.SLOT_BYTES;
const computeAutoHotGib = dm_mod.computeAutoHotGib;
const parseHotGibStr = dm_mod.parseHotGibStr;
const isSupportedRateQ4 = dm_mod.isSupportedRateQ4;
const isSupportedMixedRateQ4 = dm_mod.isSupportedMixedRateQ4;
const expectedExpertDataBytes = dm_mod.expectedExpertDataBytes;
const expectedExpertScaleBytes = dm_mod.expectedExpertScaleBytes;
const validateElidePinnedW2 = dm_mod.validateElidePinnedW2;
const parseMixedExpertAux = dm_mod.parseMixedExpertAux;
const buildCompactedProjPlan = dm_mod.buildCompactedProjPlan;
const types = dm_mod.types;
const DescEntry = types.DescEntry;
const StagingEntry = types.StagingEntry;
const Q_CAP = types.Q_CAP;
const Mode = dm_mod.Mode;

test "dsv41 cuda sioq_dynamoe: post-cold auto hot GiB reserve is monotonic and reaches 16-18 GiB on GB10" {
    const t = std.testing;
    // Post-cold MemAvailable on GB10 (~31-33 GiB w/ spark-attic carve=2 -> reserve=15 GiB -> 16-18 GiB)
    try t.expectEqual(@as(u64, 16), computeAutoHotGib(31, 2));
    try t.expectEqual(@as(u64, 18), computeAutoHotGib(33, 2));
    try t.expectEqual(@as(u64, 20), computeAutoHotGib(35, 2));
    try t.expectEqual(@as(u64, 20), computeAutoHotGib(64, 2));
    // Without spark-attic (carve=0 -> reserve=17 GiB -> 16-18 GiB at 33-35 GiB avail)
    try t.expectEqual(@as(u64, 16), computeAutoHotGib(33, 0));
    try t.expectEqual(@as(u64, 18), computeAutoHotGib(35, 0));
    // Strictly monotonic across the knee (no avail=reserve+5 -> 5 drop!)
    var prev: u64 = 0;
    for (0..80) |avail| {
        const cur = computeAutoHotGib(avail, 0);
        try t.expect(cur >= prev);
        try t.expect(cur >= 8 and cur <= 20);
        prev = cur;
    }
}

test "dsv41 cuda sioq_dynamoe: parseHotGibStr fails closed on unparseable values and accepts auto/integers" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 18), try parseHotGibStr(null, 35, 0));
    try t.expectEqual(@as(u64, 18), try parseHotGibStr("auto", 35, 0));
    try t.expectEqual(@as(u64, 18), try parseHotGibStr(" AUTO \n", 35, 0));
    try t.expectEqual(@as(u64, 16), try parseHotGibStr("16", 35, 0));
    try t.expectEqual(@as(u64, 0), try parseHotGibStr("0", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("16G", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("16GiB", 35, 0));
    try t.expectError(error.InvalidHotGib, parseHotGibStr("-4", 35, 0));
}

test "dsv41 cuda sioq_dynamoe: rate_q4 validation rejects <4, 15, and >16 and accepts 4..14, 16" {
    const t = std.testing;
    try t.expect(!isSupportedRateQ4(0));
    try t.expect(!isSupportedRateQ4(3));
    for ([_]u32{ 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16 }) |r| try t.expect(isSupportedRateQ4(r));
    try t.expect(!isSupportedRateQ4(15));
    try t.expect(!isSupportedRateQ4(17));
}

test "dsv41 cuda sioq_dynamoe: free_staging ring preserves FIFO order and front-push rollback" {
    const t = std.testing;
    var dm: DynaMoE = undefined;
    dm.free_staging_head = 0;
    dm.free_staging_tail = 0;
    dm.pushFreeStaging(.{ .slot = 10, .wait_ev = null });
    dm.pushFreeStaging(.{ .slot = 20, .wait_ev = null });
    dm.pushFreeStaging(.{ .slot = 30, .wait_ev = null });
    try t.expectEqual(@as(u32, 3), dm.freeStagingCount());
    const first = dm.popFreeStaging();
    try t.expectEqual(@as(u32, 10), first.slot);
    dm.pushFrontFreeStaging(first);
    try t.expectEqual(@as(u32, 3), dm.freeStagingCount());
    try t.expectEqual(@as(u32, 10), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 20), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 30), dm.popFreeStaging().slot);
    try t.expectEqual(@as(u32, 0), dm.freeStagingCount());
}

test "dsv41 cuda sioq_dynamoe: stepAndCommit async tally drains stream on cuEventRecord failure" {
    const t = std.testing;
    const State = struct {
        var d2h_calls: u32 = 0;
        var memset_calls: u32 = 0;
        var ev_record_calls: u32 = 0;
        var sync_calls: u32 = 0;
        var fail_memset: bool = false;
        var fail_ev_record: bool = false;

        fn d2h(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            d2h_calls += 1;
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memset_calls += 1;
            return if (fail_memset) 1 else cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            ev_record_calls += 1;
            return if (fail_ev_record) 1 else cuda.abi.success;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            sync_calls += 1;
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuEventRecord = State.evRecord;
    d.api.cuStreamSynchronize = State.sync;

    var buf0 = [_]u32{ 0, 0 };
    var buf1 = [_]u32{ 0, 0 };
    var ev0_dummy: u8 = 0;
    var ev1_dummy: u8 = 0;
    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .async_tally = true,
        .prefill_tally = true,
        .h_tally = .{ &buf0, &buf1 },
        .tally_ev = .{ @as(cuda.abi.Event, @ptrCast(&ev0_dummy)), @as(cuda.abi.Event, @ptrCast(&ev1_dummy)) },
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Case 1: cuEventRecord fails after D2H + memset -> must synchronously drain stream and keep pending=false.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    State.ev_record_calls = 0;
    State.sync_calls = 0;
    State.fail_memset = false;
    State.fail_ev_record = true;
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u32, 1), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u32, 1), State.ev_record_calls);
    try t.expectEqual(@as(u32, 1), State.sync_calls);
    try t.expect(!dm.tally_pending[0]);
    try t.expectEqual(@as(u1, 0), dm.tally_cur);

    // Case 2: cuMemsetD8Async fails after D2H -> must also synchronously drain stream and keep pending=false.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    State.ev_record_calls = 0;
    State.sync_calls = 0;
    State.fail_memset = true;
    State.fail_ev_record = false;
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u32, 1), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u32, 0), State.ev_record_calls);
    try t.expectEqual(@as(u32, 1), State.sync_calls);
    try t.expect(!dm.tally_pending[0]);
}

test "dsv41 cuda sioq_dynamoe: prefill_sync drains prev before cur and normalizes steps_accum" {
    const t = std.testing;
    const State = struct {
        var ev_sync_order: [4]usize = .{ 0, 0, 0, 0 };
        var ev_sync_n: usize = 0;
        var ev_query_ready: bool = false;
        var next_d2h_vals: [2]u32 = .{ 0, 0 };

        fn d2h(dst: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            const p: [*]u32 = @ptrCast(@alignCast(dst.?));
            p[0] = next_d2h_vals[0];
            p[1] = next_d2h_vals[1];
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
        fn evQuery(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            return if (ev_query_ready) cuda.abi.success else cuda.abi.error_not_ready;
        }
        fn evSync(ev: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            if (ev_sync_n < ev_sync_order.len) {
                ev_sync_order[ev_sync_n] = @intFromPtr(ev);
                ev_sync_n += 1;
            }
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuEventRecord = State.evRecord;
    d.api.cuEventQuery = State.evQuery;
    d.api.cuEventSynchronize = State.evSync;
    d.api.cuStreamSynchronize = State.streamSync;

    var buf0 = [_]u32{ 0, 0 };
    var buf1 = [_]u32{ 0, 0 };
    var ev0_dummy: u8 = 0;
    var ev1_dummy: u8 = 0;
    var expert_to_slot = [_]u32{ INVALID_SLOT, INVALID_SLOT };
    var sens = [_]f32{ 1.0, 1.0 };
    var ewma = [_]f32{ 0.0, 0.0 };
    var streak = [_]u16{ 0, 0 };
    var inflight = [_]bool{ false, false };

    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .commit_mode = .prefill_sync,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .async_tally = true,
        .prefill_tally = true,
        .h_tally = .{ &buf0, &buf1 },
        .tally_ev = .{ @as(cuda.abi.Event, @ptrCast(&ev0_dummy)), @as(cuda.abi.Event, @ptrCast(&ev1_dummy)) },
        .expert_to_slot = &expert_to_slot,
        .sens_score = &sens,
        .ewma = &ewma,
        .hit_streak = &streak,
        .inflight = &inflight,
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Step 1 (decode, non-blocking): queues buf0 with cnt={10, 0}; ev_query not ready so nothing processed yet.
    State.ev_sync_n = 0;
    State.ev_query_ready = false;
    State.next_d2h_vals = .{ 10, 0 };
    dm.stepAndCommit(stream, false);
    try t.expectEqual(@as(u64, 0), dm.step);
    try t.expect(dm.tally_pending[0]);
    try t.expect(!dm.tally_pending[1]);

    // Step 2 (prefill with prefill_sync): queues buf1 with cnt={0, 4}. Must sync ev_cur (ev1) FIRST, then process prev
    State.next_d2h_vals = .{ 0, 4 };
    dm.stepAndCommit(stream, true);
    try t.expect(State.ev_sync_n >= 1);
    try t.expectEqual(@intFromPtr(&ev1_dummy), State.ev_sync_order[0]);
    try t.expectEqual(@as(u64, 2), dm.step);
    try t.expect(!dm.tally_pending[0]);
    try t.expect(!dm.tally_pending[1]);
    try t.expectApproxEqAbs(@as(f32, 9.6), dm.ewma[0], 1e-5);
    try t.expectApproxEqAbs(@as(f32, 4.0), dm.ewma[1], 1e-5);
}

test "dsv41 cuda sioq_dynamoe: P14 gates prefill bursts and rejected draft steps out of decode promotion tallies" {
    const t = std.testing;
    const State = struct {
        var d2h_calls: u32 = 0;
        var memset_calls: u32 = 0;

        fn d2h(dst: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            d2h_calls += 1;
            const p: [*]u32 = @ptrCast(@alignCast(dst.?));
            p[0] = 512;
            p[1] = 256;
            return cuda.abi.success;
        }
        fn memset(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memset_calls += 1;
            return cuda.abi.success;
        }
        fn streamSync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return cuda.abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    d.api.cuMemcpyDtoHAsync_v2 = State.d2h;
    d.api.cuMemsetD8Async = State.memset;
    d.api.cuStreamSynchronize = State.streamSync;

    var buf0 = [_]u32{ 0, 0 };
    var expert_to_slot = [_]u32{ INVALID_SLOT, INVALID_SLOT };
    var sens = [_]f32{ 1.0, 1.0 };
    var ewma = [_]f32{ 5.0, 1.0 };
    var streak = [_]u16{ 1, 0 };
    var inflight = [_]bool{ false, false };

    var dm: DynaMoE = .{
        .gpa = t.allocator,
        .d = &d,
        .cuda_ctx = null,
        .num_layers = 1,
        .num_experts = 2,
        .world = 1,
        .ep_lo = 0,
        .ep_len = 2,
        .hidden = 128,
        .inter = 128,
        .topk = 1,
        .swiglu_limit = 10.0,
        .mode = .adaptive,
        .commit_mode = .async,
        .cold_weights_sha256 = @splat(0),
        .cold_total_bytes = 0,
        .layers = &.{},
        .has_hi = true,
        .hot_pool = .{ .d = &d, .ptr = 0x1000, .len = 4096 },
        .d_tally = .{ .d = &d, .ptr = 0x2000, .len = 256 },
        .h_tally = .{ &buf0, &.{} },
        .expert_to_slot = &expert_to_slot,
        .sens_score = &sens,
        .ewma = &ewma,
        .hit_streak = &streak,
        .inflight = &inflight,
    };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Prefill step under default prefill_tally=false: must clear d_tally without D2H, EWMA drift, or streak bump.
    State.d2h_calls = 0;
    State.memset_calls = 0;
    dm.stepAndCommit(stream, true);
    try t.expectEqual(@as(u32, 0), State.d2h_calls);
    try t.expectEqual(@as(u32, 1), State.memset_calls);
    try t.expectEqual(@as(u64, 0), dm.step);
    try t.expectEqual(@as(u32, 0), dm.steps_accum);
    try t.expectApproxEqAbs(@as(f32, 5.0), dm.ewma[0], 1e-6);
    try t.expectEqual(@as(u16, 1), dm.hit_streak[0]);

    // Rejected draft / rolled-back window: discardTally clears d_tally without mutating decode state.
    dm.discardTally(stream);
    try t.expectEqual(@as(u32, 0), State.d2h_calls);
    try t.expectEqual(@as(u32, 2), State.memset_calls);
    try t.expectApproxEqAbs(@as(f32, 5.0), dm.ewma[0], 1e-6);
}

test "dsv41 cuda sioq_dynamoe: MixedK aux parser validates even rates and rejects invalid entries fail-closed" {
    const t = std.testing;
    const rows: u32 = 256;
    const cols: u32 = 256;
    const num_experts: u32 = 6;
    const cb: u32 = @backingInt(sioq.Codebook.cpt_fp8);
    const sm: u32 = @backingInt(sioq.ScaleMode.trellis_row_u4_g128);
    const scale_len: u32 = @intCast(try expectedExpertScaleBytes(rows, cols, sm));
    const rates = [_]u16{ 4, 6, 8, 10, 12, 6 };

    var entries: [num_experts]sioq.ExpertTierEntry = undefined;
    var cur_d: u64 = 0;
    var cur_s: u32 = 0;
    for (0..num_experts) |i| {
        const d_len: u32 = @intCast(expectedExpertDataBytes(rows, cols, rates[i]));
        entries[i] = .{
            .expert_id = @intCast(i),
            .sub_tier = @backingInt(sioq.Tier.trellis_i8),
            .rate_q4 = rates[i],
            .codebook = @intCast(cb),
            .flags = @intCast(i & 3),
            .data_bytes = d_len,
            .data_rel_off = cur_d,
            .scale_rel_off = cur_s,
            .scale_bytes = scale_len,
        };
        cur_d += d_len;
        cur_s += scale_len;
    }

    // Valid world=1 full slice
    const parsed_all = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s);
    defer t.allocator.free(parsed_all);
    try t.expectEqual(@as(usize, num_experts), parsed_all.len);
    for (rates, 0..) |r, i| try t.expectEqual(r, parsed_all[i].rate_q4);

    // Valid world=2 rank 1 EP slice [3..6)
    const parsed_r1 = try parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 3, 3, rows, cols, cb, sm, cur_d, cur_s);
    defer t.allocator.free(parsed_r1);
    try t.expectEqual(@as(u16, 10), parsed_r1[0].rate_q4);
    try t.expectEqual(@as(u16, 12), parsed_r1[1].rate_q4);
    try t.expectEqual(@as(u16, 6), parsed_r1[2].rate_q4);

    // Reject odd / unsupported MixedK rates fail-closed
    for ([_]u16{ 0, 2, 3, 5, 7, 9, 11, 13, 14, 15, 16 }) |bad_r| {
        try t.expect(!isSupportedMixedRateQ4(bad_r));
        var bad = entries;
        bad[1].rate_q4 = bad_r;
        bad[1].data_bytes = @intCast(expectedExpertDataBytes(rows, cols, bad_r));
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d + 1_000_000, cur_s));
    }

    // Reject wrong sub_tier
    {
        var bad = entries;
        bad[2].sub_tier = @backingInt(sioq.Tier.mxfp4);
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    // Reject mixed codebook inside one bank
    {
        var bad = entries;
        bad[2].codebook = @backingInt(sioq.Codebook.cpt_i8);
        try t.expectError(error.Unsupported, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    // Reject unaligned data_rel_off (not 128B aligned)
    {
        var bad = entries;
        bad[0].data_rel_off = 64;
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d + 128, cur_s));
    }
    // Reject data_rel_off + data_bytes overflow / out-of-bounds
    {
        var bad = entries;
        bad[0].data_rel_off = std.math.maxInt(u64) - 127; // 128B-aligned near u64 max -> add overflows!
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s));
    }
    {
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d - 128, cur_s));
    }
    // Reject out-of-bounds scale slice and wrong expert_id
    {
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&entries), num_experts, 0, num_experts, rows, cols, cb, sm, cur_d, cur_s - 2));
    }
    {
        var bad = entries;
        bad[3].expert_id = 99;
        try t.expectError(error.BadSioqHeader, parseMixedExpertAux(t.allocator, std.mem.sliceAsBytes(&bad), num_experts, 3, 3, rows, cols, cb, sm, cur_d, cur_s));
    }
}

test {
    _ = @import("sioq_dynamoe_cuda_test_b.zig");
}
