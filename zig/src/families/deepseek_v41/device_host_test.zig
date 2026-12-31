const std = @import("std");
test {
    _ = @import("stage_range.zig");
    _ = @import("stage_wire.zig");
    _ = @import("front_rpc.zig");
    _ = @import("front_sync.zig");
    _ = @import("front_serve.zig");
    _ = @import("layer_hash_test.zig");
    _ = @import("staging_owner_test.zig");
    _ = @import("sampling_upload_test.zig");
    _ = @import("cuda_model.zig");
    _ = @import("serve_cli.zig");
    _ = @import("serve_lanes.zig");
    if (@import("builtin").os.tag == .linux) inline for (.{ @import("cuda_model.zig").Model, @import("serve_engine.zig").Served, @import("serve_cli.zig") }) |m| std.testing.refAllDecls(m);
    _ = @import("slot_transactions_test.zig");
    inline for (.{ @import("target.zig").GpuTarget, @import("batch.zig").Batch, @import("sampling_gpu.zig").GpuSampler, @import("grammar_gpu.zig").Masks, @import("sampling_dev.zig").Gpu, @import("dspark_gpu.zig").GpuPass, @import("dspark_slots.zig").SlotPass, @import("dspark_dev.zig").Dev, @import("sched_host.zig"), @import("phases_timed.zig"), @import("profile.zig"), @import("aot_needs.zig") }) |m| std.testing.refAllDecls(m);
    _ = @import("rows_test.zig");
    _ = @import("marks.zig");
    _ = @import("graph_marks_fallback_test.zig");
    _ = @import("batch_tree.zig");
    _ = @import("slot_drafts_test.zig");
    _ = @import("slot_drafts_chain_test.zig");
    _ = @import("multi_test.zig");
    _ = @import("branches_test.zig");
    _ = @import("aot_needs_test.zig");
    _ = @import("kx_early_test.zig");
    _ = @import("grammar_gpu_test.zig");
    _ = @import("dspark_full_markov_test.zig");
    std.testing.refAllDecls(@import("dspark_full_markov.zig"));
}

test {
    _ = @import("review_constructors_test.zig");
}

test {
    _ = @import("review_handoff_test.zig");
}

test {
    _ = @import("model_supervisor_test.zig");
}

test {
    _ = @import("round_progress_test.zig");
}

test {
    _ = @import("session_stall_test.zig");
}

test {
    _ = @import("union_stall_test.zig");
}

test {
    _ = @import("model_health_test.zig");
}

test {
    _ = @import("session_restore_test.zig");
    _ = @import("session_codec_test.zig");
    _ = @import("session_protocol.zig");
}

test "slide admission: DeepSeek refuses before assets or checkpoint access" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const result = try @import("serve_engine.zig").open(arena.allocator(), std.testing.allocator, std.testing.io, .{ .dir = "missing-slide-checkpoint", .model_type = "deepseek_v41", .slide = true }, &why);
    try std.testing.expect(result == null);
    try std.testing.expectEqualStrings("--slide: deepseek_v41 checkpoints do not learn on CUDA yet", why);
}

test "vision admission: DeepSeek CUDA refuses --vision before assets or checkpoint access" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var why: []const u8 = "";
    const result = try @import("serve_engine.zig").open(arena.allocator(), std.testing.allocator, std.testing.io, .{ .dir = "missing-vision-checkpoint", .model_type = "deepseek_v41", .vision = .{} }, &why);
    try std.testing.expect(result == null);
    try std.testing.expectEqualStrings("DeepSeek-V4.1 CUDA serves text only; --vision is not supported on CUDA yet", why);
}

test {
    _ = @import("vision_config.zig");
    _ = @import("vision_prep.zig");
}

test {
    _ = @import("env_startup_test.zig");
    _ = @import("cuda_stage.zig");
    _ = @import("kv_pool_auto.zig");
    _ = @import("carveout_kv_test.zig");
    _ = @import("slot_tree_test.zig");
}

test "EXL3 stage: CUDA stage APIs reject a wrong role before device work" {
    const Model = @import("cuda_model.zig").Model;
    const Forward = @import("forward.zig").Forward;
    try std.testing.expectError(error.UnsupportedCudaStage, Model.open(std.testing.allocator, std.testing.io, "unused", "unused", .{ .stage_rank = .spark_a }));
    try std.testing.expectError(error.UnsupportedCudaStage, Model.open(std.testing.allocator, std.testing.io, "unused", "unused", .{ .front_stage = true, .drafts = true }));
    var f: Forward = undefined;
    f.stage_rank = null;
    f.front_stage = false;
    try std.testing.expectError(error.WrongModelRange, f.windowStage(&.{}, .{ .residual_out = &.{}, .premix_out = &.{} }));
    try std.testing.expectError(error.WrongModelRange, f.windowFront(&.{}, .{ .residual = &.{}, .premix = &.{} }));
    try std.testing.expectError(error.WrongModelRange, f.stageCache(&.{}, &.{}));
    try std.testing.expectError(error.WrongModelRange, f.frontCache(0, &.{}, &.{}));
    try std.testing.expectError(error.WrongModelRange, f.frontReplayOutput(1, .{ .residual = &.{}, .premix = &.{} }));
}

test "plain_linear TP sharding: shards wide contiguous decode projections on 64-col boundaries" {
    const t = std.testing;
    const fg = @import("forward_glue.zig");
    const r0 = fg.plainShardPlan(2, 0, 16, 25600, 6144, 25600).?;
    const r1 = fg.plainShardPlan(2, 1, 16, 25600, 6144, 25600).?;
    try t.expectEqual(@as(usize, 12800), r0.n_part);
    try t.expectEqual(@as(usize, 0), r0.w_byte_off);
    try t.expectEqual(@as(usize, 12800), r1.n_part);
    try t.expectEqual(@as(usize, 12800 * 6144 * 2), r1.w_byte_off);
    try t.expect(fg.plainShardPlan(1, 0, 16, 25600, 6144, 25600) == null);
    try t.expect(fg.plainShardPlan(2, 0, 129, 25600, 6144, 25600) == null);
    try t.expect(fg.plainShardPlan(2, 0, 16, 512, 5120, 512) == null);
    try t.expect(fg.plainShardPlan(2, 0, 16, 25600, 6144, 25664) == null);
    try t.expect(fg.plainShardPlan(3, 0, 16, 25600, 6144, 25600) == null);
    try t.expect(fg.plainShardPlan(2, 2, 16, 25600, 6144, 25600) == null);
    // plainShardCols / plainShardScratchBytes work at bootSetup before f.engram is attached, and stay 0 for EXL3.
    const blk = @import("block.zig");
    const cfg: @import("config.zig").Config = .{};
    var widths: blk.Widths = .{};
    defer widths.dense.deinit(t.allocator);
    try widths.dense.put(t.allocator, "L1.engram.wkv", 10);
    const Mock = struct {
        fn rank(_: *anyopaque) u32 {
            return 0;
        }
        fn world(_: *anyopaque) u32 {
            return 2;
        }
    };
    var dummy: u8 = 0;
    var f: @import("forward.zig").Forward = undefined;
    f.cfg = &cfg;
    f.widths = &widths;
    f.engram = null;
    f.comm = .{ .ptr = &dummy, .vtable = &.{
        .kind = .nccl,
        .rank = Mock.rank,
        .world = Mock.world,
        .all_reduce = undefined,
        .all_gather = undefined,
        .exchange = undefined,
        .send = undefined,
        .recv = undefined,
        .barrier = undefined,
        .check = undefined,
        .abort = undefined,
    } };
    try t.expectEqual(@as(usize, 0), fg.plainShardCols(&f));
    try t.expectEqual(@as(u64, 0), fg.plainShardScratchBytes(&f, fg.plain_shard_max_rows));
    try widths.dense.put(t.allocator, "L1.engram.wkv", 0);
    try t.expectEqual(@as(usize, 12800), fg.plainShardCols(&f));
    // 128-row eager prefill regression: boot reservation covers the full plain_shard_max_rows dispatch bound.
    const pf128 = fg.plainShardPlan(2, 0, fg.plain_shard_max_rows, 25600, 6144, 25600).?;
    const pf128_bytes: u64 = 3 * 2 * @as(u64, fg.plain_shard_max_rows) * @as(u64, pf128.n_part);
    try t.expectEqual(pf128_bytes, fg.plainShardScratchBytes(&f, fg.plain_shard_max_rows));
    try t.expectEqual(pf128_bytes, fg.plainShardScratchBytes(&f, 256));
    try t.expect(fg.plainShardPlan(2, 0, fg.plain_shard_max_rows + 1, 25600, 6144, 25600) == null);
}

test "DeepSeek strict env: row mode caps TF_DSV41_HYBRID_MAX_ROWS at rowtab.seg_max" {
    const t = std.testing;
    const calib_env = @import("draft/calib_env.zig");
    const rowtab = @import("rowtab.zig");
    const se = @import("serve_engine.zig");
    const Env = struct {
        var rows: ?[]const u8 = null;
        fn get(name: [*:0]const u8) ?[]const u8 {
            const n = std.mem.span(name);
            if (std.mem.eql(u8, n, "TF_DSV41_HYBRID_SPARK")) return "1";
            if (std.mem.eql(u8, n, "TF_DSV41_HYBRID_MAX_ROWS")) return rows;
            return null;
        }
    };
    Env.rows = "32";
    const ok = try calib_env.bootDepthSettings(&Env.get, se.hybridSlotRows(true, 64), 64, true, 0);
    try t.expectEqual(@as(usize, rowtab.seg_max), ok.hybrid.max_rows);
    for ([_][]const u8{ "33", "64" }) |too_many| {
        Env.rows = too_many;
        try t.expectError(error.HybridForwardRowsTooSmall, calib_env.bootDepthSettings(&Env.get, se.hybridSlotRows(true, 64), 64, true, 0));
    }
    Env.rows = "64";
    const non_row = try calib_env.bootDepthSettings(&Env.get, se.hybridSlotRows(false, 64), 64, true, 0);
    try t.expectEqual(@as(usize, 64), non_row.hybrid.max_rows);
}
