//! Normal null returns must unwind every acquired pipeline and workspace buffer.
const std = @import("std");
const t = std.testing;
const mr = @import("qwen4").family.metal_tfq6_mr;
const M = @import("mr_recording.zig");
const R = @import("nax_recording.zig");
test "Qwen4 MR: normal-null acquisition failure releases earlier resources" {
    var b: M.Backend = .{};
    var g = .{ .backend = &b };
    M.pipe_calls = 0;
    M.fail_pipe = 1;
    const result = mr.Engine(M).load(&g, 16, 2048, 512, std.math.maxInt(usize));
    try t.expect(result == null);
    try t.expectEqual(@as(usize, 0), R.pipelines);
}

fn reset() !void {
    try t.expectEqual(@as(usize, 0), R.live);
    try t.expectEqual(@as(usize, 0), R.pipelines);
    R.allocations = 0;
    R.fail_at = null;
    M.pipe_calls = 0;
    M.fail_pipe = null;
    M.fail_library = false;
    M.bad_simd = null;
    M.charged = 0;
}
test "Qwen4 MR: every mandatory and optional pipeline acquisition, limit failure and buffer failure unwinds" {
    var b: M.Backend = .{};
    var g = .{ .backend = &b };
    defer {
        M.fail_pipe = null;
        R.fail_at = null;
        M.bad_simd = null;
        M.fail_library = false;
    }
    for (0..15) |at| {
        try reset();
        M.fail_pipe = at;
        var result = mr.Engine(M).load(&g, 16, 2048, 512, std.math.maxInt(usize));
        if (at < 12) try t.expect(result == null) else {
            try t.expect(result != null);
            result.?.deinit();
        }
        try t.expectEqual(@as(usize, 0), R.live);
        try t.expectEqual(@as(usize, 0), R.pipelines);
    }
    for (0..12) |at| {
        try reset();
        M.bad_simd = at;
        try t.expect(mr.Engine(M).load(&g, 16, 2048, 512, std.math.maxInt(usize)) == null);
        try t.expectEqual(@as(usize, 0), R.pipelines);
    }
    for (0..5) |at| {
        try reset();
        R.fail_at = at;
        try t.expect(mr.Engine(M).load(&g, 16, 2048, 512, std.math.maxInt(usize)) == null);
        try t.expectEqual(@as(usize, 0), R.live);
        try t.expectEqual(@as(usize, 0), R.pipelines);
    }
    try reset();
    M.fail_library = true;
    try t.expect(mr.Engine(M).load(&g, 16, 2048, 512, std.math.maxInt(usize)) == null);
    try t.expectEqual(@as(usize, 0), R.pipelines);
}
test "Qwen4 MR: admission and actual five-buffer allocation share an exact checked plan" {
    var b: M.Backend = .{};
    var g = .{ .backend = &b };
    try t.expect((try mr.workspace(std.math.maxInt(usize), 2048, 512, false)) == null);
    try t.expect((try mr.workspace(16, 1024, 512, true)) == null);
    try t.expectError(error.Qwen4MrRows, mr.workspace(0, 2048, 512, true));
    try t.expectError(error.Qwen4MrRows, mr.workspace(129, 2048, 512, true));
    try t.expectError(error.Qwen4MrRows, mr.workSizes(17));
    const overflow: mr.WorkSizes = .{ .act_q_sxs = std.math.maxInt(usize), .xsc = 1, .dot = 0, .indirect = 0, .route_cnt = 0 };
    try t.expectError(error.Overflow, overflow.total());
    for ([_]usize{ 1, 2, 8, 16, 128 }) |rows| {
        try reset();
        const plan = (try mr.workspace(rows, 2048, 512, true)).?;
        try t.expect(mr.Engine(M).load(&g, rows, 2048, 512, plan.bytes - 1) == null);
        try t.expectEqual(@as(usize, 0), M.pipe_calls);
        try t.expectEqual(@as(usize, 0), R.allocations);
        var made = mr.Engine(M).load(&g, rows, 2048, 512, plan.bytes).?;
        try t.expectEqual(@as(usize, 5), R.allocations);
        try t.expectEqual(plan.bytes, M.charged);
        try t.expectEqual(plan.rows, made.rows);
        try t.expect(made.handles(@min(rows, 16), 2048, 512));
        try t.expect(!made.handles(17, 2048, 512));
        made.deinit();
    }
    try reset();
}

test "Qwen4 MR: workspace totals retain independently frozen buffer extents" {
    const one = (try mr.workspace(1, 2048, 512, true)).?;
    const sixteen = (try mr.workspace(16, 2048, 512, true)).?;
    try t.expectEqual(@as(usize, 636160), one.bytes);
    try t.expectEqual(@as(usize, 9617664), sixteen.bytes);
    try t.expectEqual(@as(usize, 32768), one.sizes.act_q_sxs);
    try t.expectEqual(@as(usize, 9437184), sixteen.sizes.dot);
}
