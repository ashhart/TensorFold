//! The index search on the tensor units keeps exactly the groups the exact scores keep, ties included.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const frags = @import("../../core/frags.zig");
const recall = @import("index_recall.zig");
const bf = @import("core").quant.convert.bf16;

const rows = 21;
const stride = 32768; // more blocks of 32 than winners, so whole blocks go too
const budget = 512;
const opts = mtl.ResourceOptions.shared;

const Rig = struct {
    queue: mtl.Queue,
    in: [4]mtl.Buffer,
    scores: mtl.Buffer,
    tokens: mtl.Buffer,
    counts: mtl.Buffer,
    tops: mtl.Buffer,
    bound: f32,

    fn pass(r: *const Rig, pipes: []const mtl.Pipeline, tiles: usize) !void {
        @memset(r.tokens.slice(i32, rows * budget * 4), -7);
        @memset(r.scores.slice(f32, rows * stride), -std.math.inf(f32));
        const shape: recall.Shape = .{ .rows = rows, .score_groups = stride, .group_budget = budget };
        const cb = r.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        for (pipes, 0..) |p, i| {
            e.setPipeline(p);
            if (i + 1 < pipes.len or tiles == 32) {
                for (r.in ++ .{r.scores}, 0..) |b, at| e.setBuffer(b, 0, at);
                e.setValue(shape, 5);
                e.setValue(recall.head_scale, 6);
                if (i == 0) e.setBuffer(r.tops, 0, 7) else e.setValue(r.bound, 7);
                for ([_]mtl.Buffer{ r.tops, r.tokens, r.counts }, 8..) |b, at| e.setBuffer(b, 0, at);
            } else {
                for ([_]mtl.Buffer{ r.scores, r.in[3], r.tokens, r.counts }, 0..) |b, at| e.setBuffer(b, 0, at);
                e.setValue(shape, 4);
            }
            if (i > 0) e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1)) else if (tiles == 4)
                e.dispatchGroups(mtl.Size.of(stride / 4, rows, 1), mtl.Size.of(128, 1, 1))
            else
                e.dispatchGroups(mtl.Size.of(stride / 32, (rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            e.barrier();
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure() != null) return error.GpuFailure;
    }
};

test "Hy4 index: the tensor units' search keeps the exact scores' groups" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const d = mtl.Device.init() catch return error.SkipZigTest;
    defer d.deinit();
    if (!d.tensorUnits()) return error.SkipZigTest;
    const a = std.testing.allocator;
    const text = try frags.source(d, a, sources.hy4_flash_index_scores_nax);
    defer a.free(text);
    // the margin dropped: some near-tie must then fall the wrong way, or these keys test nothing
    const no_margin = try std.mem.replaceOwned(u8, a, sources.hy4_flash_index_recall, "(512.0f / 16777216.0f)", "0.0f");
    defer a.free(no_margin);
    var pipes: [5]mtl.Pipeline = undefined;
    for (&pipes, [_][]const u8{ sources.hy4_flash_index_recall, sources.hy4_flash_index_recall, text, sources.hy4_flash_index_recall, no_margin }, [_][:0]const u8{ "tf_hy4_group_scores", "tf_hy4_recall_groups", "tf_hy4_group_scores_nax", "tf_hy4_recall_screened", "tf_hy4_recall_screened" }) |*p, src, name| {
        const lib = try mtl.Library.fromSource(d, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        p.* = try mtl.Pipeline.init(d, lib, name, false);
    }
    defer for (pipes) |p| p.deinit();
    var r: Rig = .{
        .queue = try d.queue(),
        .in = .{ try d.buffer(rows * 16 * 128 * 2, opts), try d.buffer(stride * 128 * 2, opts), try d.buffer(rows * 16 * 2, opts), try d.buffer(rows * 8, opts) },
        .scores = try d.buffer(rows * stride * 4, opts),
        .tokens = try d.buffer(rows * budget * 4 * 4, opts),
        .counts = try d.buffer(rows * 4, opts),
        .tops = try d.buffer(rows * stride / 32 * 4, opts),
        .bound = 0,
    };
    defer {
        for (r.in ++ .{ r.scores, r.tokens, r.counts, r.tops }) |b| b.deinit();
        r.queue.deinit();
    }
    for (r.in[3].slice(recall.Row, rows), 0..) |*row, i| row.* = .{ .group_base = 0, .token = @intCast(4 * stride - rows + i) };
    const want = try a.alloc(i32, rows * budget * 4);
    defer a.free(want);
    var missed: usize = 0;
    for (0..24) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const scale: f32 = if (seed % 3 == 0) 40 else 1;
        for (r.in[0].slice(u16, rows * 16 * 128)) |*v| v.* = bf(rng.floatNorm(f32) * scale);
        for (r.in[2].slice(u16, rows * 16)) |*v| v.* = bf(rng.floatNorm(f32));
        const keys = r.in[1].slice(u16, stride * 128);
        for (keys) |*v| v.* = bf(rng.floatNorm(f32));
        // most groups crowd round a few keys: a permuted neighbour, one column nudged, or the same key again
        for (64..stride) |g| if (g % 4 != 0) {
            const from = rng.uintLessThan(usize, 64) * 128;
            @memcpy(keys[g * 128 ..][0..128], keys[from..][0..128]);
            if (g % 4 != 1) keys[g * 128 + rng.uintLessThan(usize, 128)] ^= 1;
        };
        r.bound = 0;
        for (0..stride) |g| {
            var sq: f64 = 0;
            for (keys[g * 128 ..][0..128]) |w| sq += std.math.pow(f64, @as(f32, @bitCast(@as(u32, w) << 16)), 2);
            r.bound = @max(r.bound, @as(f32, @floatCast(@sqrt(sq) * 1.0001)));
        }
        try r.pass(&.{ pipes[0], pipes[1] }, 4);
        @memcpy(want, r.tokens.slice(i32, want.len));
        try r.pass(&.{ pipes[2], pipes[3] }, 32);
        try std.testing.expectEqualSlices(i32, want, r.tokens.slice(i32, want.len));
        try r.pass(&.{ pipes[2], pipes[4] }, 32);
        missed += @intFromBool(!std.mem.eql(i32, want, r.tokens.slice(i32, want.len)));
    }
    try std.testing.expect(missed > 0);
}

test "Hy4 index: the screened recall lists as many blocks as the engine says it can" {
    const list = std.fmt.comptimePrint("ushort live[{d}]", .{@import("metal_index.zig").most_blocks});
    try std.testing.expect(std.mem.indexOf(u8, sources.hy4_flash_index_recall, list) != null);
}
