const std = @import("std");
const plan = @import("sp_plan.zig");
const max_ranks = plan.max_ranks;
const min_col_group = plan.min_col_group;
const MoeMode = plan.MoeMode;
const LinkSpec = plan.LinkSpec;
const NodeSpec = plan.NodeSpec;
const ModelSpec = plan.ModelSpec;
const ClusterSpec = plan.ClusterSpec;
const PlanOptions = plan.PlanOptions;
const evaluateMode = plan.evaluateMode;
const planPrefill = plan.planPrefill;

test "all four target models across 2x and 4x Mac Studio TB5 and 2x and 4x DGX Spark 200G RoCE" {
    const models = [_]ModelSpec{ ModelSpec.glm53(), ModelSpec.deepseekV41(), ModelSpec.nemotronSuperVl(), ModelSpec.flashNext() };
    const opts: PlanOptions = .{};
    for (models) |m| {
        for ([_]usize{ 2, 4 }) |w| {
            var mac_buf: [max_ranks]NodeSpec = undefined;
            const mac_cl = try ClusterSpec.homogeneous(&mac_buf, w, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
            const mac_dec = try planPrefill(mac_cl, m, opts);
            try std.testing.expect(mac_dec.chosen.fits_memory);
            try std.testing.expectEqual(MoeMode.hybrid_sp_ep, mac_dec.chosen.mode);
            try std.testing.expect(mac_dec.chosen.tokens_per_sec > 0.0);
            try std.testing.expect(mac_dec.chosen.slc_working_set_bytes <= mac_cl.minCacheBytes());
            try std.testing.expectEqual(@as(u32, 0), mac_dec.col_group_width % min_col_group);
            try std.testing.expect(mac_dec.ep_at_chosen.wire_bytes_per_layer < mac_dec.tp_at_chosen.wire_bytes_per_layer);
            var spark_buf: [max_ranks]NodeSpec = undefined;
            const spark_cl = try ClusterSpec.homogeneous(&spark_buf, w, NodeSpec.dgxSparkGb10(), LinkSpec.roce200g());
            const spark_dec = try planPrefill(spark_cl, m, opts);
            try std.testing.expectEqual(MoeMode.hybrid_sp_ep, spark_dec.chosen.mode);
            try std.testing.expect(spark_dec.chosen.slc_working_set_bytes <= spark_cl.minCacheBytes());
            try std.testing.expect(spark_dec.chosen.tokens_per_sec > 0.0);
            if (std.mem.eql(u8, m.name, "Nemotron Super VL") or std.mem.eql(u8, m.name, "Flash Next")) {
                try std.testing.expect(spark_dec.chosen.fits_memory);
            }
            if (std.mem.eql(u8, m.name, "DeepSeek-V4.1")) {
                try std.testing.expectEqual(w == 4, spark_dec.chosen.fits_memory);
            }
        }
    }
}

test "TP vs EP crossover: tiny chunk favors 1-hop TP on TB5 while prefill chunk favors Hybrid SP+EP" {
    var buf: [max_ranks]NodeSpec = undefined;
    const cl = try ClusterSpec.homogeneous(&buf, 4, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
    const dsv41 = ModelSpec.deepseekV41();
    const opts: PlanOptions = .{};
    const tiny_tp = try evaluateMode(cl, dsv41, .tp, 32, opts);
    const tiny_ep = try evaluateMode(cl, dsv41, .hybrid_sp_ep, 32, opts);
    try std.testing.expect(tiny_tp.total_ms < tiny_ep.total_ms);
    const bulk_tp = try evaluateMode(cl, dsv41, .tp, 2048, opts);
    const bulk_ep = try evaluateMode(cl, dsv41, .hybrid_sp_ep, 2048, opts);
    try std.testing.expect(bulk_ep.total_ms < bulk_tp.total_ms);
    try std.testing.expect(bulk_ep.wire_bytes_per_layer * 15 < bulk_tp.wire_bytes_per_layer * 10);
}

test "native BF16 latent row accounting and EP planner choices" {
    var mac_buf: [max_ranks]NodeSpec = undefined;
    const mac4 = try ClusterSpec.homogeneous(&mac_buf, 4, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
    var spark_buf: [max_ranks]NodeSpec = undefined;
    const spark4 = try ClusterSpec.homogeneous(&spark_buf, 4, NodeSpec.dgxSparkGb10(), LinkSpec.roce200g());
    const nem = ModelSpec.nemotronSuperVl();
    for ([_]ClusterSpec{ mac4, spark4 }) |cl| {
        const tp = try evaluateMode(cl, nem, .tp, 2048, .{});
        const ep = try evaluateMode(cl, nem, .hybrid_sp_ep, 2048, .{});
        try std.testing.expectEqual(@as(u64, nem.latent) * 2, plan.rowBytes(nem.latent));
        try std.testing.expect(tp.wire_bytes_per_layer > ep.wire_bytes_per_layer);
        try std.testing.expect(ep.tokens_per_sec > tp.tokens_per_sec);
    }
}

test "heterogeneous Mac cluster (M5 Max + M3 Ultra TB5) balances experts and fits SLC budget" {
    const nodes = [_]NodeSpec{ NodeSpec.macStudioM5Max(), NodeSpec.macStudioM3Ultra() };
    const cl: ClusterSpec = .{ .nodes = &nodes, .link = LinkSpec.tb5() };
    const flash = ModelSpec.flashNext();
    const dec = try planPrefill(cl, flash, .{});
    try std.testing.expect(dec.heterogeneous);
    try std.testing.expect(dec.chosen.fits_memory);
    try std.testing.expect(dec.chosen.expert_counts[1] > dec.chosen.expert_counts[0]);
    try std.testing.expectEqual(flash.experts, dec.chosen.expert_counts[0] + dec.chosen.expert_counts[1]);
    try std.testing.expectEqual(dec.chosen.chunk_rows, dec.chosen.row_shards[0] + dec.chosen.row_shards[1]);
    try std.testing.expect(dec.chosen.slc_working_set_bytes <= NodeSpec.macStudioM5Max().slc_or_l2_bytes);
}

test "4x scaling improves prefill throughput over 2x on both Mac Studio TB5 and DGX Spark RoCE" {
    const flash = ModelSpec.flashNext();
    var m2b: [max_ranks]NodeSpec = undefined;
    var m4b: [max_ranks]NodeSpec = undefined;
    var s2b: [max_ranks]NodeSpec = undefined;
    var s4b: [max_ranks]NodeSpec = undefined;
    const d_m2 = try planPrefill(try ClusterSpec.homogeneous(&m2b, 2, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5()), flash, .{});
    const d_m4 = try planPrefill(try ClusterSpec.homogeneous(&m4b, 4, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5()), flash, .{});
    const d_s2 = try planPrefill(try ClusterSpec.homogeneous(&s2b, 2, NodeSpec.dgxSparkGb10(), LinkSpec.roce200g()), flash, .{});
    const d_s4 = try planPrefill(try ClusterSpec.homogeneous(&s4b, 4, NodeSpec.dgxSparkGb10(), LinkSpec.roce200g()), flash, .{});
    try std.testing.expect(d_m4.chosen.tokens_per_sec > d_m2.chosen.tokens_per_sec * 1.4);
    try std.testing.expect(d_s4.chosen.tokens_per_sec > d_s2.chosen.tokens_per_sec * 1.4);
    try std.testing.expect(d_m4.solo_chunk_rows >= 256 and d_s4.solo_chunk_rows >= 256);
}

fn expectRowConservation(shards: [max_ranks]u32, world: usize, rows: u32) !void {
    var sum: u32 = 0;
    var last_active: ?usize = null;
    for (0..world) |r| {
        sum += shards[r];
        if (shards[r] > 0) last_active = r;
    }
    try std.testing.expectEqual(rows, sum);
    for (world..max_ranks) |r| try std.testing.expectEqual(@as(u32, 0), shards[r]);
    if (last_active) |last| {
        for (0..last) |r| try std.testing.expectEqual(@as(u32, 0), shards[r] % plan.row_align);
    }
}

test "row shard conservation across sparse, zero-tail, and 16-rank boundary layouts" {
    const model = ModelSpec.deepseekV41();
    var buf3: [max_ranks]NodeSpec = undefined;
    const cl3 = try ClusterSpec.homogeneous(&buf3, 3, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
    const sh3_17 = try plan.assignRowShards(cl3, model, 17);
    try expectRowConservation(sh3_17, 3, 17);
    try std.testing.expectEqual(@as(u32, 16), sh3_17[0]);
    try std.testing.expectEqual(@as(u32, 1), sh3_17[1]);
    try std.testing.expectEqual(@as(u32, 0), sh3_17[2]);

    const eval3 = try evaluateMode(cl3, model, .hybrid_sp_ep, 17, .{});
    try expectRowConservation(eval3.row_shards, 3, 17);

    var buf16: [max_ranks]NodeSpec = undefined;
    const cl16 = try ClusterSpec.homogeneous(&buf16, 16, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
    const sh16_128 = try plan.assignRowShards(cl16, model, 128);
    try expectRowConservation(sh16_128, 16, 128);
    for (0..8) |r| try std.testing.expectEqual(@as(u32, 16), sh16_128[r]);
    for (8..16) |r| try std.testing.expectEqual(@as(u32, 0), sh16_128[r]);

    const sh16_129 = try plan.assignRowShards(cl16, model, 129);
    try expectRowConservation(sh16_129, 16, 129);
    try std.testing.expectEqual(@as(u32, 1), sh16_129[8]);
    for (9..16) |r| try std.testing.expectEqual(@as(u32, 0), sh16_129[r]);

    for ([_]usize{ 1, 2, 3, 4, 8, 16 }) |w| {
        var buf: [max_ranks]NodeSpec = undefined;
        const cl = try ClusterSpec.homogeneous(&buf, w, NodeSpec.dgxSparkGb10(), LinkSpec.roce200g());
        for ([_]u32{ 0, 1, 15, 16, 17, 31, 32, 33, 64, 127, 128, 129, 255 }) |rows| {
            try expectRowConservation(try plan.assignRowShards(cl, model, rows), w, rows);
        }
    }
}

test "row shard conservation with unequal node weights and zero-row trailing or leading ranks" {
    const model = ModelSpec.flashNext();
    const mixed = [_]NodeSpec{
        NodeSpec.macStudioM3Ultra(),
        NodeSpec.macStudioM5Max(),
        NodeSpec.dgxSparkGb10(),
    };
    const cl_mixed: ClusterSpec = .{ .nodes = &mixed, .link = LinkSpec.tb5() };
    for ([_]u32{ 1, 16, 17, 33, 48, 65, 127, 128, 129, 513 }) |rows| {
        try expectRowConservation(try plan.assignRowShards(cl_mixed, model, rows), mixed.len, rows);
    }

    var tiny = NodeSpec.dgxSparkGb10();
    tiny.tflops_bf16 = 1.0;
    tiny.tflops_fp8 = 1.0;
    tiny.tflops_fp4 = 1.0;
    tiny.dram_bw_bps = 1e9;
    const fast = NodeSpec.macStudioM3Ultra();
    const lead_heavy = [_]NodeSpec{ fast, tiny, tiny, tiny };
    const tail_heavy = [_]NodeSpec{ tiny, tiny, tiny, fast };
    for ([_]ClusterSpec{
        .{ .nodes = &lead_heavy, .link = LinkSpec.tb5() },
        .{ .nodes = &tail_heavy, .link = LinkSpec.tb5() },
    }) |cl| {
        for ([_]u32{ 1, 16, 17, 32, 33, 128 }) |rows| {
            try expectRowConservation(try plan.assignRowShards(cl, model, rows), 4, rows);
        }
    }
    const sh_lead = try plan.assignRowShards(.{ .nodes = &lead_heavy, .link = LinkSpec.tb5() }, model, 17);
    try std.testing.expectEqual(@as(u32, 17), sh_lead[0]);
    try std.testing.expectEqual(@as(u32, 0), sh_lead[3]);
    const sh_tail = try plan.assignRowShards(.{ .nodes = &tail_heavy, .link = LinkSpec.tb5() }, model, 17);
    try std.testing.expectEqual(@as(u32, 0), sh_tail[0]);
    try std.testing.expectEqual(@as(u32, 17), sh_tail[3]);
}

test "row shard conservation at the top of the u32 range, where the padded total needs a 33rd bit" {
    const model = ModelSpec.deepseekV41();
    const top = std.math.maxInt(u32);
    const mixed = [_]NodeSpec{ NodeSpec.macStudioM5Max(), NodeSpec.dgxSparkGb10() };
    const cl_mixed: ClusterSpec = .{ .nodes = &mixed, .link = LinkSpec.tb5() };
    for ([_]usize{ 1, 2, 16 }) |w| {
        var buf: [max_ranks]NodeSpec = undefined;
        const cl = try ClusterSpec.homogeneous(&buf, w, NodeSpec.macStudioM3Ultra(), LinkSpec.tb5());
        // the 15 unaligned counts whose 16-row padding reaches 2^32, and the largest aligned count below it
        for (0..16) |k| {
            const rows: u32 = top - @as(u32, @intCast(k));
            try expectRowConservation(try plan.assignRowShards(cl, model, rows), w, rows);
            if (w == 2) try expectRowConservation(try plan.assignRowShards(cl_mixed, model, rows), 2, rows);
        }
        const one = try plan.assignRowShards(cl, model, top);
        if (w == 1) try std.testing.expectEqual(top, one[0]);
    }
}
