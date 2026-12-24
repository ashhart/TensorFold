//! TF_EXPLAIN decisions and captured logs for Mini Metal; no shader compilation or device.
const std = @import("std");
const t = std.testing;
const core = @import("core").explain;
const x = @import("explain.zig");
const ap = @import("attention_plan.zig");

test "TF_EXPLAIN Inkling projection choices are unchanged and explain rejected alternatives" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    const Case = struct { rows: u32, n: u32, mma: bool, tiled: bool, want: x.Projection };
    const cases = [_]Case{
        .{ .rows = 1, .n = 64, .mma = true, .tiled = false, .want = .dense },
        .{ .rows = 16, .n = 64, .mma = true, .tiled = false, .want = .dense_mma },
        .{ .rows = 16, .n = 64, .mma = false, .tiled = true, .want = .dense_tiled },
        .{ .rows = 4, .n = 64, .mma = false, .tiled = true, .want = .dense },
        .{ .rows = 16, .n = 7, .mma = true, .tiled = true, .want = .dense },
    };
    for (cases) |c| {
        var off = std.Io.Writer.fixed(&off_buf);
        const without_log = x.project(c.rows, c.n, 256, c.n, c.mma, c.tiled, false, &off);
        const with_log = x.project(c.rows, c.n, 256, c.n, c.mma, c.tiled, true, &w);
        try t.expectEqual(without_log, with_log);
        try t.expectEqual(c.want, with_log);
        try t.expectEqual(@as(usize, 0), off.buffered().len);
    }
    const text = w.buffered();
    try t.expectEqual(@as(usize, cases.len), std.mem.count(u8, text, "TF_EXPLAIN inkling_metal_projection"));
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_dense_mma") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_dense_tiled") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_dense_1/2/4/8/16/32") != null);
    try t.expect(std.mem.indexOf(u8, text, "dense_mma: rows below 16") != null);
    try t.expect(std.mem.indexOf(u8, text, "dense_mma: pipeline not loaded") != null);
    try t.expect(std.mem.indexOf(u8, text, "dense_tiled: skipped whenever dense_mma is loaded") != null);
}

test "TF_EXPLAIN Inkling expert choices preserve stored-format fallback order" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    for ([_]bool{ false, true }) |mma| {
        for ([_]usize{ 1, 4, 16, 32 }) |rows| {
            for ([_]x.Precision{ .nvfp4, .mxfp8 }) |format| {
                var off = std.Io.Writer.fixed(&off_buf);
                const without_log = x.expert(format, rows, mma, false, &off);
                const with_log = x.expert(format, rows, mma, true, &w);
                try t.expectEqual(without_log, with_log);
                try t.expectEqual(@as(usize, 0), off.buffered().len);
                if (rows < 2) {
                    try t.expectEqual(x.Expert.scalar, with_log);
                } else if (mma and rows >= 16) {
                    try t.expectEqual(x.Expert.mma, with_log);
                } else {
                    try t.expectEqual(x.Expert.grouped, with_log);
                }
            }
        }
    }
    try t.expectEqual(x.Expert.tfq5, x.expert(.tfq5, 64, true, true, &w));
    try t.expectEqual(x.Expert.tfq3, x.expert(.tfq3, 64, true, true, &w));
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "chosen=experts.group + experts.mma") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=experts.groupBuckets + grouped GU/down") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=experts.gu + direct down") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=dispatchTfq5Moe") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tfq3_pipes.dispatch") != null);
    try t.expect(std.mem.indexOf(u8, text, "mma: rows below 16") != null);
    try t.expect(std.mem.indexOf(u8, text, "grouped: one-row decode takes the direct path") != null);
    try t.expect(std.mem.indexOf(u8, text, "NVFP4/MXFP8 alternatives: TFQ5 stored format") != null);
}

test "TF_EXPLAIN Inkling recurrent gates choose the same split, scalar and MMA paths" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    for ([_]bool{ false, true }) |mma| {
        for ([_]usize{ 1, 4, 8, 31 }) |rows| {
            var off = std.Io.Writer.fixed(&off_buf);
            const without_log = x.gate(rows, mma, false, false, &off);
            const with_log = x.gate(rows, mma, false, true, &w);
            try t.expectEqual(without_log, with_log);
            try t.expectEqual(@as(usize, 0), off.buffered().len);
            const want: x.Gate = if (mma and rows >= 8) .mma else if (rows == 1) .scalar else .split;
            try t.expectEqual(want, with_log);
        }
    }
    try t.expectEqual(x.Gate.verify, x.gate(8, true, true, true, &w));
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_inkling2_loop_gates_verify") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_inkling2_loop_gates_mma") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_inkling2_loop_norm+tf_inkling2_loop_down+tf_inkling2_loop_apply") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_inkling2_loop_gates (one launch per row)") != null);
    try t.expect(std.mem.indexOf(u8, text, "split: one-row decode has no split work") != null);
    try t.expect(std.mem.indexOf(u8, text, "scalar: batched rows take the split path") != null);
}

test "TF_EXPLAIN Inkling attention names the selected kernel and merge" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    const sl = ap.Layer.sliding(1024, 8);
    const launches = [_]ap.Launch{
        try ap.attend(.{ .rows = 1, .last_pos = 500 }, sl, 5, 0),
        try ap.attend(.{ .rows = 8, .last_pos = 4095, .streams = 2 }, sl, 5, 8 * 24 * 5),
        try ap.attend(.{ .rows = 2, .last_pos = 1024 }, sl, 5, 0),
        try ap.attend(.{ .rows = 130, .last_pos = 20000 }, ap.Layer.global(1048576), 2, 130 * 24 * 3),
    };
    for (launches, [_]u32{ 1, 8, 2, 130 }) |launch, rows| {
        var off = std.Io.Writer.fixed(&off_buf);
        try t.expect(!x.attention(launch, rows, false, &off));
        try t.expect(x.attention(launch, rows, true, &w));
        try t.expectEqual(@as(usize, 0), off.buffered().len);
    }
    const text = w.buffered();
    const kernels = [_][]const u8{
        "tf_ink2_attn_scalar",         "tf_ink2_attn_scalar_gqa",
        "tf_ink2_attn_sliding_prompt", "tf_ink2_attn_prompt",
    };
    for (kernels) |kernel| {
        try t.expect(std.mem.indexOf(u8, text, kernel) != null);
    }
    try t.expectEqual(@as(usize, 4), std.mem.count(u8, text, "+tf_ink2_merge"));
    try t.expect(std.mem.indexOf(u8, text, "prompt: decode row count or short-context policy chooses scalar") != null);
}

test "TF_EXPLAIN Inkling source, batched and tree attention retain computed launches" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    try t.expect(!x.attentionSource(false, false, &off));
    try t.expect(x.attentionSource(false, true, &w));
    try t.expect(x.attentionSource(true, true, &w));
    const specs = [_]ap.BatchedSegSpec{
        .{ .rows = 1, .last_pos = 500, .layer = ap.Layer.global(4096), .is_tree = false },
        .{ .rows = 2, .last_pos = 17450, .layer = ap.Layer.global(32768), .is_tree = false },
    };
    const batched = ap.planBatched(&specs, 24, 8, 64, 64 * 24 * 64 * ap.subs).?;
    const batched_off = ap.planBatched(&specs, 24, 8, 64, 64 * 24 * 64 * ap.subs).?;
    try t.expectEqualDeep(batched_off, batched);
    try t.expect(!x.batched(batched, false, &off));
    try t.expect(x.batched(batched, true, &w));
    const global = try ap.attendTree(.{ .rows = 4, .last_pos = 20000 }, ap.Layer.global(1048576), 3, 128);
    const sliding = try ap.attendTree(.{ .rows = 2, .last_pos = 1024 }, ap.Layer.sliding(1024, 8), 5, 0);
    const repeated = try ap.attendTree(.{ .rows = 4, .last_pos = 20000 }, ap.Layer.global(1048576), 3, 128);
    try t.expectEqualDeep(global, repeated);
    try t.expect(!x.tree(global, 4, false, &off));
    try t.expect(x.tree(global, 4, true, &w));
    try t.expect(x.tree(sliding, 2, true, &w));
    try t.expectEqual(@as(usize, 0), off.buffered().len);
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "chosen=prompt_attention_pre_m5 source") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=prompt_attention source") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_attn_scalar_gqa_batched+tf_ink2_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_attn_prompt_tree_prefix" ++
        "+tf_ink2_attn_prompt_tree_tail+tf_ink2_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_ink2_attn_scalar_tree+tf_ink2_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "ordinary batched paths do not implement parent paths") != null);
}

test "TF_EXPLAIN Inkling boundary choices survive the same row bucket" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    _ = x.gate(7, true, false, true, &w);
    _ = x.gate(8, true, false, true, &w);
    _ = x.expert(.nvfp4, 15, true, true, &w);
    _ = x.expert(.nvfp4, 16, true, true, &w);
    _ = x.gate(8, true, false, true, &w);
    _ = x.expert(.nvfp4, 16, true, true, &w);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, w.buffered(), "TF_EXPLAIN inkling_metal_gates"));
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, w.buffered(), "TF_EXPLAIN inkling_metal_experts"));
}

test "TF_EXPLAIN Inkling attention records input row classes and fused-role symbols" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const launch = try ap.attend(.{ .rows = 8, .last_pos = 4095, .streams = 2 }, ap.Layer.sliding(1024, 8), 5, 8 * 24 * 5);
    try t.expect(launch.grid[0] != 8);
    try t.expect(x.attention(launch, 8, true, &w));
    try t.expect(std.mem.indexOf(u8, w.buffered(), "shape rows=8 ") != null);
    const tree = try ap.attendTree(.{ .rows = 4, .last_pos = 20000 }, ap.Layer.global(1048576), 3, 128);
    try t.expect(x.tree(tree, 4, true, &w));
    try t.expect(std.mem.indexOf(u8, w.buffered(), "shape rows=4 ") != null);
    const before = w.buffered().len;
    try t.expect(!x.roles(8, 3, false, &w));
    try t.expectEqual(before, w.buffered().len);
    try t.expect(x.roles(8, 3, true, &w));
    try t.expect(!x.roles(8, 3, true, &w));
    try t.expect(std.mem.indexOf(u8, w.buffered(), "tf_inkling2_loop_roles_norm+tf_inkling2_loop_roles_zeta+tf_inkling2_loop_roles_blend") != null);
}

test "TF_EXPLAIN depth names all three dispatches and stays opt-in" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [4096]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const launch = @import("decode_depth.zig").geometry(16384, 2, 64).?;
    try t.expect(!x.depth(launch, false, &w));
    try t.expectEqual(@as(usize, 0), w.buffered().len);
    try t.expect(x.depth(launch, true, &w));
    try t.expect(std.mem.indexOf(u8, w.buffered(), "tf_ink2_attn_depth_raw+tf_ink2_attn_depth_fold+tf_ink2_merge") != null);
    try t.expect(std.mem.indexOf(u8, w.buffered(), "context=8192 ") != null);
    try t.expect(std.mem.indexOf(u8, w.buffered(), "live_keys=16385;") != null);
    const before = w.buffered().len;
    try t.expect(!x.depth(@import("decode_depth.zig").geometry(16385, 2, 64).?, true, &w));
    try t.expectEqual(before, w.buffered().len);
    try t.expect(x.depth(@import("decode_depth.zig").geometry(17408, 2, 64).?, true, &w));
    try t.expect(std.mem.indexOf(u8, w.buffered(), "live_keys=17409;") != null);
}
