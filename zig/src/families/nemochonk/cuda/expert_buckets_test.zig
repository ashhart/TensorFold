// Host planner-bound tests: every MXFP4 prefill bucket-2 tile the planner stores must be inside the launch bound.
const std = @import("std");
const layer = @import("layer.zig");

const Counts = struct {
    buf: [512]u32 = @splat(0),
    experts: u32,
    pairs: u32 = 0,

    fn add(self: *Counts, e: u32) void {
        self.buf[e] += 1;
        self.pairs += 1;
    }
};

/// Models nc_route_plan_buckets (non-verify): bucket 2 gets ceil(n / 64) tiles per expert with n >= 33 pairs.
fn plannedTiles(c: *const Counts) [3]u32 {
    var out = [3]u32{ 0, 0, 0 };
    for (c.buf[0..c.experts]) |n| {
        if (n == 0) continue;
        if (n <= 16) out[0] += 1 else if (n <= 32) out[1] += 1 else out[2] += (n + 63) >> 6;
    }
    return out;
}

fn strideFor(experts: u32, pairs_cap: u32) u32 {
    return experts + pairs_cap / 16 + 32;
}

const Stats = struct { checked: usize = 0, dropped_old: usize = 0, tight: usize = 0 };

fn check(c: *const Counts, stride: u32, st: *Stats) !void {
    const planned = plannedTiles(c);
    const bound = layer.bucketMaxTiles(c.experts, c.pairs, stride);
    st.checked += 1;
    if (planned[2] > c.pairs / 33) st.dropped_old += 1;
    if (planned[2] == bound[2]) st.tight += 1;
    for (0..3) |b| {
        if (planned[b] > @min(stride, bound[b])) {
            std.debug.print("bucket {d}: experts={d} pairs={d} planned={d} bound={d}\n", .{ b, c.experts, c.pairs, planned[b], bound[b] });
            return error.LaunchBoundBelowPlannedTiles;
        }
    }
}

/// Concentrated: every row routes to the same `hot` experts (hot <= topk).
fn concentrated(rows: u32, topk: u32, experts: u32, hot: u32) Counts {
    var c = Counts{ .experts = experts };
    if (hot > topk) {
        for (0..rows) |r| {
            for (0..topk) |k| c.add(@intCast((k + r) % hot));
        }
        return c;
    }
    // With hot <= topk the routing ignores the row, so each hot expert's count is rows times its share of topk.
    for (0..topk) |k| c.buf[k % hot] += rows;
    c.pairs = rows * topk;
    return c;
}

test "bucket-2 launch bound covers 65 pairs on each of 10 experts" {
    const c = concentrated(65, 10, 512, 10);
    try std.testing.expectEqual(@as(u32, 650), c.pairs);
    try std.testing.expectEqual([3]u32{ 0, 0, 20 }, plannedTiles(&c));
    var st = Stats{};
    try check(&c, strideFor(512, 650), &st);
}

test "bucket-2 launch bound covers boundary pair counts per expert" {
    var st = Stats{};
    for ([_]u32{ 33, 34, 63, 64, 65, 66, 127, 128, 129, 191, 192, 193, 2048 }) |n| {
        for ([_]u32{ 1, 2, 10, 64 }) |hot| {
            var c = Counts{ .experts = 512 };
            for (0..hot) |e| c.buf[e] = n;
            c.pairs = n * hot;
            try check(&c, strideFor(512, c.pairs), &st);
        }
    }
    // The planner never stores more than tiles_stride tiles per bucket, so a smaller stride caps the launch bound.
    try std.testing.expectEqual(@as(u32, 20), layer.bucketMaxTiles(512, 650, strideFor(512, 650))[2]);
    try std.testing.expectEqual(@as(u32, 7), layer.bucketMaxTiles(512, 650, 7)[2]);
    // Large pair counts must not overflow the u32 product.
    try std.testing.expectEqual(@as(u32, 132_152_839), layer.bucketMaxTiles(512, std.math.maxInt(u32), std.math.maxInt(u32))[2]);
}

test "bucket launch bounds cover adversarial and random routings" {
    var st = Stats{};
    var rows: u32 = 1;
    while (rows <= 2048) : (rows += 1) {
        var experts: u32 = 10;
        // Concentrated on 10 experts depends only on rows, so build it once per rows instead of once per experts.
        var conc = concentrated(rows, 10, 10, 10);
        while (experts <= 512) : (experts += 1) {
            // Even spread of rows * 10 pairs over `experts` experts, and concentrated on 10 experts.
            var c = Counts{ .experts = experts };
            const pairs = rows * 10;
            for (0..experts) |e| c.buf[e] = pairs / experts + @intFromBool(e < pairs % experts);
            c.pairs = pairs;
            try check(&c, strideFor(experts, pairs), &st);
            if (experts >= 10) {
                conc.experts = experts;
                try check(&conc, strideFor(experts, pairs), &st);
            }
        }
    }
    const adversarial = st.checked;
    var prng = std.Random.DefaultPrng.init(11779);
    const rnd = prng.random();
    for (0..10_000) |i| {
        const rows_r = rnd.intRangeAtMost(u32, 1, 2048);
        var c = Counts{ .experts = 512 };
        const hot = rnd.intRangeAtMost(u32, 10, 64);
        for (0..rows_r) |_| {
            var picked: [10]u32 = undefined;
            var n: usize = 0;
            while (n < 10) {
                const e = if (i % 2 == 0) rnd.uintLessThan(u32, hot) else rnd.uintLessThan(u32, 512);
                if (std.mem.indexOfScalar(u32, picked[0..n], e) == null) {
                    picked[n] = e;
                    n += 1;
                }
            }
            for (picked) |e| c.add(e);
        }
        try check(&c, strideFor(512, c.pairs), &st);
    }
    std.debug.print("expert bucket bounds: {d} routings checked, old pairs/33 bound short in {d}, new bound tight in {d}\n", .{
        st.checked,
        st.dropped_old,
        st.tight,
    });
    try std.testing.expect(adversarial > 30_720);
}
