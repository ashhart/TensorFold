//! Shared host metadata describes causal rows and completed index blocks; it never reads inference tensors.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
pub const max_plan_rows: usize = if (@import("builtin").os.tag == .ios) 512 else 8192;
pub const Plan = struct {
    rows: usize,
    start: usize,
    first_pool: usize,
    pool_count: usize,
    live: usize,
    needs_scores: bool,
    positions: [max_plan_rows]i32 = undefined,
    complete: [max_plan_rows]i32 = undefined,
    ends: [max_plan_rows]i32 = undefined,
    keys: [max_plan_rows]i32 = undefined,
    sparse: [max_plan_rows]i32 = undefined,
    pub fn init(g: qsa.Geometry, p: qsa.Call) !Plan {
        if (p.rows > max_plan_rows) return error.Qwen4AttentionRows;
        const z = try qsa.sizes(g, p);
        var out: Plan = .{ .rows = p.rows, .start = p.start, .live = p.start + p.rows, .needs_scores = z.sparse, .first_pool = p.start / g.ratio, .pool_count = (p.start + p.rows) / g.ratio - p.start / g.ratio };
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
