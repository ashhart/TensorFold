//! Shared host metadata describes causal rows and completed index blocks; it never reads inference tensors.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
pub const max_plan_rows: usize = 8192;
pub fn BoundedPlan(comptime max_rows: usize) type {
    return struct {
        const Self = @This();
        rows: usize,
        start: usize,
        first_pool: usize,
        pool_count: usize,
        live: usize,
        needs_scores: bool,
        positions: [max_rows]i32 = undefined,
        complete: [max_rows]i32 = undefined,
        ends: [max_rows]i32 = undefined,
        keys: [max_rows]i32 = undefined,
        sparse: [max_rows]i32 = undefined,
        pub fn init(g: qsa.Geometry, p: qsa.Call) !Self {
            if (p.rows > max_rows) return error.Qwen4AttentionRows;
            const z = try qsa.sizes(g, p);
            var out: Self = .{ .rows = p.rows, .start = p.start, .live = p.start + p.rows, .needs_scores = z.sparse, .first_pool = p.start / g.ratio, .pool_count = (p.start + p.rows) / g.ratio - p.start / g.ratio };
            for (0..p.rows) |r| {
                const end = p.start + r + 1;
                const blocks = end / g.ratio;
                out.positions[r] = @intCast(end - 1);
                out.complete[r] = @intCast(blocks);
                out.ends[r] = @intCast(end);
                out.sparse[r] = @intFromBool(blocks > g.top);
                out.keys[r] = @intCast(if (blocks > g.top) g.top * g.ratio + end % g.ratio else end);
            }
            return out;
        }
    };
}
pub const Plan = BoundedPlan(max_plan_rows);

test "QSA plan: every prompt cut retains only complete pooled blocks and its own causal tail" {
    const t = std.testing;
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };
    for (0..20) |start| for (1..17) |rows| {
        const plan = try Plan.init(g, .{ .rows = rows, .start = start, .capacity = 64, .eps = 1e-6 });
        try t.expectEqual((start + rows) / 4 - start / 4, plan.pool_count);
        for (0..rows) |r| {
            const one = try Plan.init(g, .{ .rows = 1, .start = start + r, .capacity = 64, .eps = 1e-6 });
            try t.expectEqual(one.positions[0], plan.positions[r]);
            try t.expectEqual(one.complete[0], plan.complete[r]);
            try t.expectEqual(one.keys[0], plan.keys[r]);
            try t.expectEqual(one.sparse[0], plan.sparse[r]);
        }
    };
}

test "QSA live context: dense boundary, score scratch and overflow are independent of reserved capacity" {
    const t = std.testing;
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };
    // The last dense row is top * ratio + ratio - 1; the next row completes the first unselected block.
    for ([_]usize{ 1, 11, 12, 64 }) |live| {
        const p: qsa.Call = .{ .rows = 1, .start = live - 1, .capacity = 64, .eps = 1e-6 };
        const z = try qsa.sizes(g, p);
        const plan = try Plan.init(g, p);
        try t.expectEqual(live, plan.live);
        try t.expectEqual(live > 11, plan.needs_scores);
        try t.expectEqual(live > 11, z.sparse);
        try t.expectEqual(@max(@as(usize, 1), live / 4), z.score_stride);
        try t.expectEqual(@as(usize, 1), z.chunks);
        const old = try qsa.capacitySizes(g, p);
        try t.expectEqual(@as(usize, 16), old.score_stride);
        if (live <= 11) try t.expectEqual(@as(usize, 4), z.bytes[13]);
    }
    try t.expectError(error.Qwen4AttentionShape, qsa.sizes(g, .{ .rows = 2, .start = 63, .capacity = 64, .eps = 1e-6 }));
    try t.expectError(error.Qwen4AttentionShape, qsa.sizes(g, .{ .rows = 1, .start = std.math.maxInt(usize), .capacity = 64, .eps = 1e-6 }));
}

test "QSA bounded plan: batch plan stays compact on stack and matches full Plan" {
    const t = std.testing;
    const BatchPlan = BoundedPlan(8);
    try t.expect(@sizeOf(BatchPlan) <= 512);
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 2 };
    const p: qsa.Call = .{ .rows = 8, .start = 10, .capacity = 64, .eps = 1e-6 };
    const full = try Plan.init(g, p);
    const small = try BatchPlan.init(g, p);
    try t.expectEqual(full.pool_count, small.pool_count);
    try t.expectEqualSlices(i32, full.positions[0..8], small.positions[0..8]);
    try t.expectEqualSlices(i32, full.keys[0..8], small.keys[0..8]);
    try t.expectEqualSlices(i32, full.sparse[0..8], small.sparse[0..8]);
    try t.expectError(error.Qwen4AttentionRows, BatchPlan.init(g, .{ .rows = 9, .start = 0, .capacity = 64, .eps = 1e-6 }));
}

test "QSA plan capacity: matches native_admission 8192-row bound and accepts 1024-row dense prefills" {
    const t = std.testing;
    const g: qsa.Geometry = .{ .heads = 24, .kv = 4, .index_heads = 4, .index_dim = 128, .rotary = 64, .ratio = 4, .top = 512 };
    try t.expectEqual(@as(usize, 8192), max_plan_rows);
    const p1024 = try Plan.init(g, .{ .rows = 1024, .start = 0, .capacity = 2048, .eps = 1e-6 });
    try t.expectEqual(@as(usize, 1024), p1024.rows);
    try t.expectEqual(@as(usize, 256), p1024.pool_count);
    const p8192 = try Plan.init(g, .{ .rows = 8192, .start = 0, .capacity = 8192, .eps = 1e-6 });
    try t.expectEqual(@as(usize, 8192), p8192.rows);
    try t.expectError(error.Qwen4AttentionRows, Plan.init(g, .{ .rows = 8193, .start = 0, .capacity = 8193, .eps = 1e-6 }));
}
