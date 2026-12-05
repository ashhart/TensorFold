//! The picks a chain behind the verify makes on the GPU against the host's: greedy, and keyed where the host races.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");

const lanes = host.lanes;
const testing = std.testing;
const none: u32 = 0xffffffff;

extern "c" fn log(x: f64) f64;

/// The host's score gap between its winner and the runner-up of a raced row (ties to the sorted order aside).
fn gap(row: []const f32, s: lanes.Sampling, draw: u64) f64 {
    const t = @max(s.temperature, 1e-6);
    var best = -std.math.inf(f64);
    var next = -std.math.inf(f64);
    for (row, 0..) |v, id| {
        const score = @as(f64, v) / t - log(-log(lanes.sampling.uniform(s.seed, draw, id)));
        if (score > best) {
            next = best;
            best = score;
        } else if (score > next) next = score;
    }
    return best - next;
}

test "dsv41 metal early picks: keyed picks equal the host's race (bar near-ties), greedy picks its argmax, bad rows none" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var picks = try pkg.early_picks.Picks.init(device);
    defer picks.deinit();
    const rows = 16;
    var prng = std.Random.DefaultPrng.init(4104);
    const rnd = prng.random();
    const ids = try a.alloc(u64, 129280);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, 129280);
    defer a.free(vals);
    const cases = [_]lanes.Sampling{
        .{ .seed = 1234, .temperature = 1.0, .top_k = 0, .top_p = 1.0 },
        .{ .seed = 77, .temperature = 0.7, .top_k = 0, .top_p = 0.0 },
        .{ .seed = 1 << 62 | 5, .temperature = 1.3, .top_k = 129280, .top_p = 1.0 },
    };
    var checked: usize = 0;
    var near: usize = 0;
    var bad: usize = 0;
    for ([_]u32{ 129280, 3001 }) |vocab| {
        const lg = try device.buffer(rows * @as(usize, vocab) * 4, mtl.ResourceOptions.shared);
        defer lg.deinit();
        const out = try device.buffer(rows * 4 + 8 * rows, mtl.ResourceOptions.shared);
        defer out.deinit();
        const logits = lg.slice(f32, rows * vocab);
        for (cases) |s| for (0..3) |round| {
            for (0..rows) |r| for (logits[r * vocab ..][0..vocab]) |*v| {
                // every third row of whole values ties often
                v.* = if (r % 3 == 0) @floatFromInt(rnd.intRangeAtMost(i32, -12, 12)) else rnd.floatNorm(f32) * 3;
            };
            // a row holding a NaN and one an infinity: the host sorts them, the GPU picks none
            logits[5 * vocab + 17] = std.math.nan(f32);
            logits[9 * vocab + 3] = std.math.inf(f32);
            var draws: [rows]u64 = undefined;
            for (&draws, 0..) |*d, i| d.* = 900 + 41 * round + i;
            pkg.early_picks.bases(s, &draws, @alignCast(std.mem.bytesAsSlice(u64, out.contents()[rows * 4 ..][0 .. 8 * rows])));
            {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                picks.encode(e, .{ .buf = lg }, .{ .buf = out }, .{ .buf = out, .off = rows * 4 }, rows, vocab, s);
                e.end();
                cb.commit();
                cb.wait();
            }
            const got = out.slice(u32, rows);
            for (0..rows) |r| {
                const row = logits[r * vocab ..][0..vocab];
                if (r == 5 or r == 9) {
                    bad += @intFromBool(got[r] != none);
                    continue;
                }
                for (vals[0..vocab], row) |*o, v| o.* = v;
                const want: u32 = @intCast(try lanes.sampling.choose(a, vals[0..vocab], ids[0..vocab], draws[r], s));
                checked += 1;
                if (got[r] == want) continue;
                if (gap(row, s, draws[r]) < 1e-4) near += 1 else bad += 1;
            }
        };
    }
    std.debug.print("{s} dsv41 metal early picks: {d} keyed rows equal the host's race, {d} near-ties apart, {d} wrong\n", .{ if (bad == 0) "PASS" else "FAIL", checked - near, near, bad });
    try testing.expectEqual(@as(usize, 0), bad);
    try testing.expect(near * 100 <= checked);
}

test "dsv41 metal early picks: greedy picks are the host's first maximum" {
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var picks = try pkg.early_picks.Picks.init(device);
    defer picks.deinit();
    const rows = 8;
    const vocab = 129280;
    var prng = std.Random.DefaultPrng.init(4105);
    const lg = try device.buffer(rows * vocab * 4, mtl.ResourceOptions.shared);
    defer lg.deinit();
    const out = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out.deinit();
    const logits = lg.slice(f32, rows * vocab);
    for (logits, 0..) |*v, i| v.* = if ((i / vocab) % 2 == 0) @floatFromInt(prng.random().intRangeAtMost(i32, -9, 9)) else prng.random().floatNorm(f32);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        picks.encode(e, .{ .buf = lg }, .{ .buf = out }, .{ .buf = out }, rows, vocab, null);
        e.end();
        cb.commit();
        cb.wait();
    }
    var bad: usize = 0;
    for (out.slice(u32, rows), 0..) |g, r| bad += @intFromBool(g != pkg.pick.argmax(logits[r * vocab ..][0..vocab]));
    try testing.expectEqual(@as(usize, 0), bad);
}

test "dsv41 metal early picks: filtered picker matches host across greedy, raced, min_p, top_k and nucleus" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var picks = try pkg.early_picks.Picks.init(device);
    defer picks.deinit();
    const vocab: u32 = 4096;
    const cases = [_]?lanes.Sampling{
        null,
        .{ .seed = 101, .temperature = 0.8, .top_k = 0, .top_p = 1.0 },
        .{ .seed = 202, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
        .{ .seed = 303, .temperature = 0.8, .top_k = 20, .top_p = 0.95 },
        .{ .seed = 404, .temperature = 0.8, .top_k = 64, .top_p = 0.90, .min_p = 0.02 },
        .{ .seed = 505, .temperature = 0.8, .top_k = 0, .top_p = 0.95 },
    };
    const rows: u32 = cases.len;
    const lg = try device.buffer(rows * @as(usize, vocab) * 4, mtl.ResourceOptions.shared);
    defer lg.deinit();
    const out = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out.deinit();
    const specs_buf = try device.buffer(rows * @sizeOf(pkg.early_picks.Row), mtl.ResourceOptions.shared);
    defer specs_buf.deinit();
    var prng = std.Random.DefaultPrng.init(4109);
    const rnd = prng.random();
    const logits = lg.slice(f32, rows * vocab);
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        for (row) |*v| v.* = rnd.floatNorm(f32) * 1.5 - 6.0;
        // peaked top logits so pure nucleus stays well inside 256 tokens
        for (0..12) |k| row[(r * 31 + k * 97) % vocab] = 4.0 - @as(f32, @floatFromInt(k)) * 0.45;
    }
    const specs: []pkg.early_picks.Row = @alignCast(std.mem.bytesAsSlice(pkg.early_picks.Row, specs_buf.contents()[0 .. rows * @sizeOf(pkg.early_picks.Row)]));
    for (cases, 0..) |c, r| specs[r] = pkg.early_picks.Row.of(c, 77 + r);
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        picks.encodeRows(e, .{ .buf = lg }, .{ .buf = out }, .{ .buf = specs_buf }, rows, vocab);
        e.end();
        cb.commit();
        cb.wait();
    }
    const ids = try a.alloc(u64, vocab);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, vocab);
    defer a.free(vals);
    const got = out.slice(u32, rows);
    for (cases, 0..) |c, r| {
        const row = logits[r * vocab ..][0..vocab];
        const want: u32 = if (c) |s| blk: {
            for (vals, row) |*o, v| o.* = v;
            break :blk @intCast(try lanes.sampling.choose(a, vals, ids, 77 + r, s));
        } else pkg.pick.argmax(row);
        try testing.expectEqual(want, got[r]);
    }
}

test "dsv41 metal early picks: boundaries (min_p around 0, top_k 256/257, nucleus ties, temperature 1e-6 clamp)" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var picks = try pkg.early_picks.Picks.init(device);
    defer picks.deinit();
    const vocab: u32 = 4096;

    try testing.expect(pkg.early_picks.supported(.{ .seed = 1, .temperature = 0.8, .top_k = 256, .top_p = 0.95 }, vocab));
    try testing.expect(!pkg.early_picks.supported(.{ .seed = 1, .temperature = 0.8, .top_k = 257, .top_p = 0.95 }, vocab));
    try testing.expect(pkg.early_picks.supported(.{ .seed = 1, .temperature = 0.8, .top_k = 257, .top_p = 0.95 }, 257));

    // min_p around 0 (including sub-f32 and >1), top_k 256/257, nucleus ties, and T=1e-6/1e-9 clamp
    const cases = [_]lanes.Sampling{
        .{ .seed = 11, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = -1e-7 },
        .{ .seed = 12, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.0 },
        .{ .seed = 13, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 1e-7 },
        .{ .seed = 14, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 1e-50 },
        .{ .seed = 15, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 1.5 },
        .{ .seed = 16, .temperature = 0.8, .top_k = 256, .top_p = 0.95 },
        .{ .seed = 17, .temperature = 0.8, .top_k = 257, .top_p = 0.95 },
        .{ .seed = 18, .temperature = 1.0, .top_k = 0, .top_p = 0.75 },
        .{ .seed = 19, .temperature = 1.0, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 20, .temperature = 1e-6, .top_k = 0, .top_p = 0.95 },
        .{ .seed = 21, .temperature = 1e-9, .top_k = 0, .top_p = 0.95 },
    };
    const rows: u32 = cases.len;
    const lg = try device.buffer(rows * @as(usize, vocab) * 4, mtl.ResourceOptions.shared);
    defer lg.deinit();
    const out = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out.deinit();
    const specs_buf = try device.buffer(rows * @sizeOf(pkg.early_picks.Row), mtl.ResourceOptions.shared);
    defer specs_buf.deinit();
    var prng = std.Random.DefaultPrng.init(4194);
    const rnd = prng.random();
    const logits = lg.slice(f32, rows * vocab);
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        for (row) |*v| v.* = rnd.floatNorm(f32) * 1.5 - 6.0;
        for (0..12) |k| row[(r * 31 + k * 97) % vocab] = 4.0 - @as(f32, @floatFromInt(k)) * 0.45;
    }
    // row 3: one peak at 100 and one runner-up at -20 (below 100 + ln(1e-50) = -15.13), rest -200
    @memset(logits[3 * vocab .. 4 * vocab], -200.0);
    logits[3 * vocab + 50] = 100.0;
    logits[3 * vocab + 51] = -20.0;
    // row 5: dense integer ties for top_k = 256
    for (logits[5 * vocab .. 6 * vocab]) |*v| v.* = @floatFromInt(rnd.intRangeAtMost(i32, -8, 8));
    // row 7: exact 4-way tie at 10.0, all others -100.0 -> top_p=0.75 keeps lowest 3 ids (100, 200, 300)
    @memset(logits[7 * vocab .. 8 * vocab], -100.0);
    for ([_]usize{ 100, 200, 300, 400 }) |id| logits[7 * vocab + id] = 10.0;
    // row 8: 300 equal tokens -> nucleus tail exceeds 256 -> must return TF_NONE for host fallback
    @memset(logits[8 * vocab .. 9 * vocab], -100.0);
    for (0..300) |j| logits[8 * vocab + j * 7] = 5.0;
    // rows 9 & 10: vmax=100.0 with close rivals differing by 1e-6 at T=1e-6 / 1e-9
    for ([_]usize{ 9, 10 }) |r| {
        const row = logits[r * vocab ..][0..vocab];
        @memset(row, -100.0);
        row[10] = 100.0;
        row[20] = 100.0;
        row[30] = 99.99999; // ~1e-5 below 100.0 -> (v - vmax)/1e-6 = -7.6 in f32
    }

    const ids = try a.alloc(u64, vocab);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, vocab);
    defer a.free(vals);
    const specs: []pkg.early_picks.Row = @alignCast(std.mem.bytesAsSlice(pkg.early_picks.Row, specs_buf.contents()[0 .. rows * @sizeOf(pkg.early_picks.Row)]));

    // run 32 draw positions so tied/clamped rows exercise different Gumbel winners
    for (0..32) |d| {
        for (cases, 0..) |c, r| specs[r] = pkg.early_picks.Row.of(c, 500 + d * 17 + r);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            picks.encodeRows(e, .{ .buf = lg }, .{ .buf = out }, .{ .buf = specs_buf }, rows, vocab);
            e.end();
            cb.commit();
            cb.wait();
        }
        const got = out.slice(u32, rows);
        for (cases, 0..) |c, r| {
            if (r == 6 or r == 8) {
                try testing.expectEqual(none, got[r]);
                continue;
            }
            const row = logits[r * vocab ..][0..vocab];
            for (vals, row) |*o, v| o.* = v;
            const want: u32 = @intCast(try lanes.sampling.choose(a, vals, ids, 500 + d * 17 + r, c));
            try testing.expectEqual(want, got[r]);
        }
    }
}

test "dsv41 metal early picks: a top_k of the whole vocabulary or more launches and matches the host, with and without nucleus" {
    const a = testing.allocator;
    const device = try mtl.Device.init();
    const queue = try device.queue();
    var picks = try pkg.early_picks.Picks.init(device);
    defer picks.deinit();
    const vocab: u32 = 257;
    const cases = [_]lanes.Sampling{
        .{ .seed = 31, .temperature = 0.8, .top_k = 257, .top_p = 1.0 },
        .{ .seed = 32, .temperature = 0.8, .top_k = 258, .top_p = 1.0 },
        .{ .seed = 33, .temperature = 0.8, .top_k = 257, .top_p = 0.95 },
        .{ .seed = 34, .temperature = 0.8, .top_k = 258, .top_p = 0.95 },
    };
    for (cases) |c| try testing.expect(pkg.early_picks.supported(c, vocab));
    const rows: u32 = cases.len;
    const lg = try device.buffer(rows * @as(usize, vocab) * 4, mtl.ResourceOptions.shared);
    defer lg.deinit();
    const out = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer out.deinit();
    const specs_buf = try device.buffer(rows * @sizeOf(pkg.early_picks.Row), mtl.ResourceOptions.shared);
    defer specs_buf.deinit();
    var prng = std.Random.DefaultPrng.init(4257);
    const rnd = prng.random();
    const logits = lg.slice(f32, rows * vocab);
    for (0..rows) |r| {
        const row = logits[r * vocab ..][0..vocab];
        for (row) |*v| v.* = rnd.floatNorm(f32) * 1.5 - 6.0;
        // peaked top logits so the nucleus rows stay well inside 256 tokens
        for (0..12) |k| row[(r * 31 + k * 97) % vocab] = 4.0 - @as(f32, @floatFromInt(k)) * 0.45;
    }
    const ids = try a.alloc(u64, vocab);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = i;
    const vals = try a.alloc(f64, vocab);
    defer a.free(vals);
    const specs: []pkg.early_picks.Row = @alignCast(std.mem.bytesAsSlice(pkg.early_picks.Row, specs_buf.contents()[0 .. rows * @sizeOf(pkg.early_picks.Row)]));
    for (0..32) |d| {
        for (cases, 0..) |c, r| specs[r] = pkg.early_picks.Row.of(c, 900 + d * 13 + r);
        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            picks.encodeRows(e, .{ .buf = lg }, .{ .buf = out }, .{ .buf = specs_buf }, rows, vocab);
            e.end();
            cb.commit();
            cb.wait();
        }
        const got = out.slice(u32, rows);
        for (cases, 0..) |c, r| {
            for (vals, logits[r * vocab ..][0..vocab]) |*o, v| o.* = v;
            const want: u32 = @intCast(try lanes.sampling.choose(a, vals, ids, 900 + d * 13 + r, c));
            try testing.expectEqual(want, got[r]);
        }
    }
}
