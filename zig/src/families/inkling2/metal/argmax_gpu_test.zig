//! Metal: the GPU's greedy pick over a row of logits is the host scan's, ties and NaNs included.
const std = @import("std");
const mtl = @import("metal");
const glue = @import("glue.zig");
const draws = @import("draw.zig");
const t = std.testing;

const vocab = 200_058;
const nan = std.math.nan(f32);
const inf = std.math.inf(f32);

/// Rows a reduction order could get wrong: split ties, NaN at 0, later NaNs, all -inf, signed zeros, the last index.
fn fill(row: []f32, case: usize, rng: std.Random) void {
    for (row) |*v| v.* = rng.float(f32) * 8 - 4;
    switch (case) {
        0 => {},
        1 => @memset(row, 1.5),
        2 => for ([_]usize{ 1023, 1024, 2047, vocab - 1 }) |i| {
            row[i] = 9;
        },
        3 => for ([_]usize{ 33, 1, 65, 31 }) |i| {
            row[i] = 9;
        },
        4 => {
            row[0] = nan;
            row[17] = 100;
        },
        5 => {
            for ([_]usize{ 1, 2, 1024, 5000 }) |i| row[i] = nan;
            row[5001] = 100;
            row[7000] = 100;
        },
        6 => @memset(row, -inf),
        7 => {
            @memset(row, -1);
            row[300] = -0.0;
            row[200] = 0.0;
            row[100] = -0.0;
        },
        8 => row[vocab - 1] = 100,
        else => unreachable,
    }
}

test "Inkling 2 Mini GPU greedy pick equals the host scan: ties, NaN at index 0, later NaNs, all minus infinity" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try glue.Pipelines.load(device);
    defer pipes.deinit();
    const rows = 9;
    const logits = try device.buffer(rows * vocab * 4, mtl.ResourceOptions.shared);
    defer logits.deinit();
    const picks = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer picks.deinit();
    var prng = std.Random.DefaultPrng.init(0x1361);
    const all = logits.slice(f32, rows * vocab);
    for (0..rows) |r| fill(all[r * vocab ..][0..vocab], r, prng.random());
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    glue.argmax(&pipes, e, .{ .buf = logits }, .{ .buf = picks }, rows, vocab); // the launch the decode's draw makes
    e.end();
    cb.commit();
    cb.wait();
    try t.expect(cb.failure() == null);
    const got = picks.slice(u32, rows);
    for (0..rows) |r| try t.expectEqual(draws.greedyArgmax(all[r * vocab ..][0..vocab]), got[r]);
    try t.expectEqual(@as(u32, 0), got[1]); // one value everywhere: the first index
    try t.expectEqual(@as(u32, 0), got[4]); // a NaN at index 0 wins
    try t.expectEqual(@as(u32, 5001), got[5]); // later NaNs are passed over; the first of equal maxima
    try t.expectEqual(@as(u32, 0), got[6]);
    try t.expectEqual(@as(u32, 100), got[7]); // -0.0 == 0.0: the first of them
}
