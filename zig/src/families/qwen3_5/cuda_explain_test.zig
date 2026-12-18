//! Cross-platform CUDA TF_EXPLAIN checks; no driver, shader, checkpoint or device.
const std = @import("std");
const t = std.testing;
const core = @import("core").explain;
const x = @import("cuda_explain.zig");

fn empty(off: *std.Io.Writer) !void {
    try t.expectEqual(@as(usize, 0), off.buffered().len);
}

test "TF_EXPLAIN CUDA projection paths retain decisions, alternatives and exact n/k/rows" {
    core.resetForTest();
    defer core.resetForTest();
    const Case = struct { path: x.Projection, format: x.StoredFormat, rows: usize, n: usize, prompt: bool };
    const cases = [_]Case{
        .{ .path = .modelopt_decode, .format = .modelopt, .rows = 4, .n = 4096, .prompt = false },
        .{ .path = .exl3_prompt, .format = .exl3, .rows = 32, .n = 2048, .prompt = true },
        .{ .path = .tfq3_decode, .format = .tfq3, .rows = 8, .n = 6144, .prompt = false },
        .{ .path = .tfq5_dense, .format = .tfq5, .rows = 17, .n = 4096, .prompt = true },
        .{ .path = .fitq_dense, .format = .fitq, .rows = 8, .n = 12288, .prompt = false },
        .{ .path = .bf16_rows, .format = .bf16, .rows = 129, .n = 1024, .prompt = true },
        .{ .path = .int8_prompt, .format = .affine4, .rows = 37, .n = 4096, .prompt = true },
        .{ .path = .affine_prompt_half, .format = .affine4, .rows = 2048, .n = 48, .prompt = true },
        .{ .path = .affine_prompt_many, .format = .affine4, .rows = 128, .n = 12288, .prompt = true },
        .{ .path = .affine_pair_prompt, .format = .affine4, .rows = 4096, .n = 10240, .prompt = true },
        .{ .path = .affine_decode_many, .format = .affine4, .rows = 16, .n = 1024, .prompt = false },
        .{ .path = .wide_decode, .format = .affine_n, .rows = 3, .n = 2048, .prompt = false },
        .{ .path = .exl3_group, .format = .exl3, .rows = 2, .n = 4096, .prompt = false },
        .{ .path = .grouped_external, .format = .modelopt, .rows = 12, .n = 4096, .prompt = false },
        .{ .path = .individual, .format = .affine4, .rows = 7, .n = 4096, .prompt = false },
    };
    var buf: [32768]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    for (cases) |c| {
        var off = std.Io.Writer.fixed(&off_buf);
        const without = x.projection(c.path, c.format, c.rows, c.n, 8192, c.prompt, false, &off);
        const with = x.projection(c.path, c.format, c.rows, c.n, 8192, c.prompt, true, &w);
        try t.expectEqual(without, with);
        try t.expectEqual(c.path, with);
        try empty(&off);
    }
    const text = w.buffered();
    try t.expectEqual(cases.len, std.mem.count(u8, text, "TF_EXPLAIN qwen_cuda_projection"));
    try t.expect(std.mem.indexOf(u8, text, "shape rows=37 context=0 segments=0 format=5") != null);
    try t.expect(std.mem.indexOf(u8, text, "n=4096 k=8192; chosen=cuda_prompt_int8.projectRows") != null);
    try t.expect(std.mem.indexOf(u8, text, "BF16 affine prompt/decode: the int8 prompt admitted these rows") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=EXL3 dense.decodeGroup") != null);
    try t.expect(std.mem.indexOf(u8, text, "shared input/k/sums and affine formats") != null);
    try t.expect(std.mem.indexOf(u8, text, "rows >= 2048 and the Delta a/b shapes passed") != null);
}

test "TF_EXPLAIN CUDA experts preserve wide/decode arithmetic and small/ranked router plans" {
    core.resetForTest();
    defer core.resetForTest();
    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    for ([_]bool{ false, true }) |wide| for ([_]bool{ false, true }) |nvfp4| {
        const without = x.experts(wide, nvfp4, 17, 136, 8, 256, false, &off);
        const with = x.experts(wide, nvfp4, 17, 136, 8, 256, true, &w);
        try t.expectEqual(without, with);
        const want: x.Experts = if (nvfp4)
            (if (wide) .nvfp4_prompt else .nvfp4_decode)
        else if (wide) .grouped_prompt else .grouped_decode;
        try t.expectEqual(want, with);
    };
    const plans = [_]x.RouterPlan{ .small, .small_rows, .ranked, .ranked_rows };
    for (plans, 0..) |plan, i| {
        const without = x.router(plan, 17, 136 + i * 1024, 8, 256, false, &off);
        const with = x.router(plan, 17, 136 + i * 1024, 8, 256, true, &w);
        try t.expectEqual(without, with);
    }
    try empty(&off);
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "chosen=Nvfp4Experts.runFact up + runFact down_f32") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=Grouped.decode up + down_f32") != null);
    try t.expect(std.mem.indexOf(u8, text, "wide prompt changes tiles and down arithmetic to bf16") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=plan_rows one-block small plan") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=plan_rank_rows + plan_offsets + plan_scatter_rows") != null);
    try t.expect(std.mem.indexOf(u8, text, "pairs > 1024 require ranked blocks") != null);
}

test "TF_EXPLAIN CUDA recurrence names prompt chain, deltaScan and every record slot variant" {
    core.resetForTest();
    defer core.resetForTest();
    const paths = [_]x.Recurrence{ .prompt_chain, .delta_chain, .slots_1, .slots_2, .slots_4, .slots_8, .slots_16 };
    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    for (paths) |path| {
        const without = x.recurrence(path, 32, 1, 16, false, &off);
        const with = x.recurrence(path, 32, 1, 16, true, &w);
        try t.expectEqual(without, with);
        try t.expectEqual(path, with);
    }
    try empty(&off);
    const text = w.buffered();
    try t.expectEqual(paths.len, std.mem.count(u8, text, "TF_EXPLAIN qwen_cuda_recurrence"));
    try t.expect(std.mem.indexOf(u8, text, "chosen=tf_gdn_prefill.chain_kernel") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=gdn_slots_16 deltaScan record variant") != null);
    try t.expect(std.mem.indexOf(u8, text, "record=true requires the scheduled slot kernel") != null);
    try t.expect(std.mem.indexOf(u8, text, "deltaScan: a one-segment prompt takes the prefill chain") != null);
}

test "TF_EXPLAIN CUDA attention names actual whole, MT2, paged, join and all-rows launches" {
    core.resetForTest();
    defer core.resetForTest();
    const Case = struct { path: x.Attention, rows: usize, paged: bool = false, join: bool = false };
    const cases = [_]Case{
        .{ .path = .prompt, .rows = 128 },
        .{ .path = .fp8_mt2, .rows = 16, .paged = true },
        .{ .path = .fp8_mt2, .rows = 1 },
        .{ .path = .fp8_rows, .rows = 8 },
        .{ .path = .fp8_rows, .rows = 8, .paged = true, .join = true },
        .{ .path = .bf16_rows, .rows = 4, .paged = true },
        .{ .path = .bf16_all_rows, .rows = 32 },
        .{ .path = .bf16_all_rows, .rows = 32, .paged = true, .join = true },
    };
    var buf: [16384]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    for (cases) |c| {
        const without = x.attention(c.path, c.rows, 1, c.paged, c.join, false, &off);
        const with = x.attention(c.path, c.rows, 1, c.paged, c.join, true, &w);
        try t.expectEqual(without, with);
    }
    try empty(&off);
    const text = w.buffered();
    try t.expect(std.mem.indexOf(u8, text, "chosen=cuda_prompt.runFrom whole-prompt tensor-core attention") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=fp8.attn_partial + mt2.paged + attn_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=fp8.attn_partial8_whole + mt2.whole + attn_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=bf16 attn_partial + attn_rows + attn_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "fp8.attn_partial + attn_rows_join + attn_merge") != null);
    try t.expect(std.mem.indexOf(u8, text, "all-rows opt-in skips partial work") != null);
    try t.expect(std.mem.indexOf(u8, text, "MT2 context/row qualification passed") != null);
}

test "TF_EXPLAIN CUDA Shape.launch preserves direct, capture and replay choices" {
    core.resetForTest();
    defer core.resetForTest();
    const paths = [_]x.Launch{
        .direct_prompt, .direct_learning, .direct_pockets, .graph_capture_replay, .graph_replay, .direct_serial,
    };
    var buf: [8192]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    var off_buf: [1]u8 = undefined;
    var off = std.Io.Writer.fixed(&off_buf);
    for (paths) |path| {
        const without = x.launch(path, 8, 1, 4, 1, false, &off);
        const with = x.launch(path, 8, 1, 4, 1, true, &w);
        try t.expectEqual(without, with);
    }
    try empty(&off);
    const text = w.buffered();
    try t.expectEqual(paths.len, std.mem.count(u8, text, "TF_EXPLAIN qwen_cuda_launch"));
    try t.expect(std.mem.indexOf(u8, text, "chosen=Shape.launch direct e.body (prompt, never captured)") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=Shape.launch graph capture + instantiate + first replay") != null);
    try t.expect(std.mem.indexOf(u8, text, "chosen=Shape.launch cached graph replay") != null);
    try t.expect(std.mem.indexOf(u8, text, "existing Shape.key graph is reusable") != null);
}

test "Qwen attention path: explain follows W2, MT2, paged and joined function selectors" {
    core.resetForTest();
    defer core.resetForTest();
    const pick = @import("cuda_attention.zig");
    const Shape = struct { w2: bool = false, mt2: bool = false, paged: bool = false, join: bool = false };
    const Handles = struct { w2whole: u8 = 1, mt2_paged: u8 = 2, mt2_whole: u8 = 3, join: u8 = 4, paged: u8 = 5, whole: u8 = 6 };
    const Case = struct { shape: Shape, handle: u8, path: x.Attention };
    const cases = [_]Case{
        .{ .shape = .{}, .handle = 6, .path = .fp8_rows },
        .{ .shape = .{ .paged = true }, .handle = 5, .path = .fp8_rows },
        .{ .shape = .{ .paged = true, .join = true }, .handle = 4, .path = .fp8_rows },
        .{ .shape = .{ .join = true }, .handle = 4, .path = .fp8_rows },
        .{ .shape = .{ .mt2 = true, .paged = true }, .handle = 2, .path = .fp8_mt2 },
        .{ .shape = .{ .mt2 = true }, .handle = 3, .path = .fp8_mt2 },
        .{ .shape = .{ .w2 = true }, .handle = 1, .path = .fp8_w2 },
    };
    var bytes: [16384]u8 = undefined;
    var logged = std.Io.Writer.fixed(&bytes);
    var quiet_bytes: [1]u8 = undefined;
    var quiet = std.Io.Writer.fixed(&quiet_bytes);
    for (cases) |c| {
        const before = pick.rows8(c.shape, Handles{});
        const threads = pick.rows8Threads(c.shape);
        const partial = pick.partial8(c.shape, .{ .paged = @as(u8, 7), .whole = @as(u8, 8) });
        const path = pick.rows8(c.shape, x.fp8_paths);
        try t.expectEqual(c.path, path);
        try t.expectEqual(path, x.attention(path, 8, 1, c.shape.paged, c.shape.join, false, &quiet));
        try t.expectEqual(path, x.attention(path, 8, 1, c.shape.paged, c.shape.join, true, &logged));
        try t.expectEqual(c.handle, before);
        try t.expectEqual(before, pick.rows8(c.shape, Handles{}));
        try t.expectEqual(threads, pick.rows8Threads(c.shape));
        try t.expectEqual(@as(usize, if (c.shape.w2 or c.shape.mt2) 128 else 256), threads);
        try t.expectEqual(@as(u8, if (c.shape.paged) 7 else 8), partial);
    }
    try empty(&quiet);
    const text = logged.buffered();
    try t.expectEqual(cases.len, std.mem.count(u8, text, "TF_EXPLAIN qwen_cuda_attention"));
    try t.expect(std.mem.indexOf(u8, text, "tf_q35_attn_rows8_w2_whole") != null);
    try t.expect(std.mem.indexOf(u8, text, "format=5") != null);
    try t.expect(std.mem.indexOf(u8, text, "W2: opt-in, SM, layout, rows or context not qualified") != null);
}
