//! One query head's softmax attention over cached f32 rows, in float64 with every sum in its serial order.
const std = @import("std");

/// Cached rows scored together, one a vector lane.
const score_rows = 8;
/// Output columns summed together, one a vector lane.
const sum_columns = 16;

/// Writes softmax(scale * q . keys) . values to `out`; there is one row a score, `stride` floats apart.
pub fn attend(q: []const f32, keys: []const f32, values: []const f32, stride: usize, scale: f64, scores: []f64, out: []f32) void {
    scoreRows(q, keys, stride, scale, scores);
    var max_score: f64 = -std.math.inf(f64);
    for (scores) |sc| {
        if (sc > max_score) max_score = sc;
    }
    var sum_exp: f64 = 0.0;
    for (scores) |*sc| {
        sc.* = @exp(sc.* - max_score);
        sum_exp += sc.*;
    }
    for (scores) |*sc| sc.* /= sum_exp;
    sumRows(values, stride, scores, out);
}

/// scores[t] = scale * q . keys[t]; each lane adds its row's products first column to last.
fn scoreRows(q: []const f32, keys: []const f32, stride: usize, scale: f64, scores: []f64) void {
    const Lanes = @Vector(score_rows, f64);
    var t: usize = 0;
    while (t + score_rows <= scores.len) : (t += score_rows) {
        const rows = keys[t * stride ..][0 .. (score_rows - 1) * stride + q.len];
        var dot: Lanes = @splat(0.0);
        for (q, 0..) |qv, d| {
            var column: @Vector(score_rows, f32) = undefined;
            inline for (0..score_rows) |r| column[r] = rows[r * stride + d];
            dot += @as(Lanes, @splat(qv)) * @as(Lanes, @floatCast(column));
        }
        scores[t..][0..score_rows].* = dot * @as(Lanes, @splat(scale));
    }
    for (scores[t..], t..) |*sc, row| {
        var dot: f64 = 0.0;
        for (q, keys[row * stride ..][0..q.len]) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
        sc.* = dot * scale;
    }
}

/// out[d] = weights . values[..][d]; each lane adds its column's products first row to last.
fn sumRows(values: []const f32, stride: usize, weights: []const f64, out: []f32) void {
    const Lanes = @Vector(sum_columns, f64);
    var d: usize = 0;
    while (d + sum_columns <= out.len) : (d += sum_columns) {
        var acc: Lanes = @splat(0.0);
        for (weights, 0..) |w, t| {
            const row: @Vector(sum_columns, f32) = values[t * stride + d ..][0..sum_columns].*;
            acc += @as(Lanes, @splat(w)) * @as(Lanes, @floatCast(row));
        }
        out[d..][0..sum_columns].* = @as(@Vector(sum_columns, f32), @floatCast(acc));
    }
    for (out[d..], d..) |*o, column| {
        var acc: f64 = 0.0;
        for (weights, 0..) |w, t| acc += w * @as(f64, values[t * stride + column]);
        o.* = @floatCast(acc);
    }
}

test "GGUF attention: every weight and output bit is the serial loop's, across row and column counts" {
    const t = std.testing;
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xa77e);
    const rng = prng.random();
    for ([_]usize{ 1, 5, 16, 24, 64, 128 }) |columns| for ([_]usize{ 1, 7, 8, 9, 38, 64 }) |rows| {
        const stride = columns + 3;
        const q = try gpa.alloc(f32, columns);
        defer gpa.free(q);
        const keys = try gpa.alloc(f32, rows * stride);
        defer gpa.free(keys);
        const values = try gpa.alloc(f32, rows * stride);
        defer gpa.free(values);
        for (q) |*v| v.* = rng.floatNorm(f32) * 0.25;
        for (keys) |*v| v.* = rng.floatNorm(f32);
        for (values) |*v| v.* = rng.floatNorm(f32);
        // Equal keys give equal weights and negated values cancel, so `out` is the rounding residue of its order.
        const half = rows / 2 * stride;
        @memcpy(keys[half..][0..half], keys[0..half]);
        for (values[0..half], values[half..][0..half]) |v, *negated| negated.* = -v;

        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(columns)));
        const got = try gpa.alloc(f64, rows);
        defer gpa.free(got);
        const out = try gpa.alloc(f32, columns);
        defer gpa.free(out);
        attend(q, keys, values, stride, scale, got, out);

        const want = try gpa.alloc(f64, rows);
        defer gpa.free(want);
        var max_score: f64 = -std.math.inf(f64);
        for (want, 0..) |*w, row| {
            var dot: f64 = 0.0;
            for (q, 0..) |qv, d| dot += @as(f64, qv) * @as(f64, keys[row * stride + d]);
            w.* = dot * scale;
            max_score = @max(max_score, w.*);
        }
        var sum_exp: f64 = 0.0;
        for (want) |*w| {
            w.* = @exp(w.* - max_score);
            sum_exp += w.*;
        }
        for (want, got) |w, g| try t.expectEqual(@as(u64, @bitCast(w / sum_exp)), @as(u64, @bitCast(g)));
        for (out, 0..) |g, d| {
            var acc: f64 = 0.0;
            for (want, 0..) |w, row| acc += (w / sum_exp) * @as(f64, values[row * stride + d]);
            try t.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(acc)))), @as(u32, @bitCast(g)));
        }
    };
}

test "GGUF attention: strided grouped heads and vector lane boundaries match the serial loop" {
    const t = std.testing;
    const gpa = t.allocator;
    const modes = [_]enum { equal_cancel, dominant, random }{ .equal_cancel, .dominant, .random };
    const H = struct {
        fn run(alloc: std.mem.Allocator, columns: usize, rows: usize, stride: usize, offset: usize, mode: @TypeOf(modes[0]), seed: u64) !void {
            const span = (rows - 1) * stride + columns;
            const edge = 4;
            const keys_buf = try alloc.alloc(f32, offset + span + edge);
            defer alloc.free(keys_buf);
            const values_buf = try alloc.alloc(f32, offset + span + edge);
            defer alloc.free(values_buf);
            @memset(keys_buf, std.math.nan(f32));
            @memset(values_buf, std.math.nan(f32));
            const keys = keys_buf[offset..][0..span];
            const values = values_buf[offset..][0..span];
            const q = try alloc.alloc(f32, columns);
            defer alloc.free(q);
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (q, 0..) |*v, d| v.* = switch (mode) {
                .equal_cancel => 1.0,
                .dominant => 1.0 + @as(f32, @floatFromInt((d * 7) % 5)) * 0.125,
                .random => rng.floatNorm(f32) * 0.25,
            };
            for (0..rows) |r| for (0..columns) |d| {
                const at = r * stride + d;
                keys[at] = switch (mode) {
                    .equal_cancel => 0.5 + @as(f32, @floatFromInt((d * 13) % 7)) * 0.125,
                    .dominant => if (r + 1 == rows) 1.0 + @as(f32, @floatFromInt(d % 5)) * 0.25 else 0.0,
                    .random => rng.floatNorm(f32) * 0.5,
                };
                values[at] = switch (mode) {
                    .equal_cancel => (if ((r + d) % 2 == 0) @as(f32, 1048576.0) else -@as(f32, 1048576.0)) +
                        (rng.float(f32) - 0.5) * 0.5 + @as(f32, @floatFromInt(d)) * 1e-3,
                    .dominant => if (r + 1 == rows) @as(f32, @floatFromInt(d + 1)) * 0.25 else @as(f32, @floatFromInt(d % 3)) * 1.0e6 * (if (r % 2 == 0) @as(f32, 1) else -@as(f32, 1)),
                    .random => rng.floatNorm(f32) * (if ((r + d) % 3 == 0) @as(f32, 1.0e6) else 1.0e-2),
                };
            };
            const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(columns)));
            const score_sentinel: u64 = @bitCast(@as(f64, -7.25));
            const out_sentinel: u32 = @bitCast(@as(f32, -3.5));
            const sbuf = try alloc.alloc(f64, rows + 2 * edge);
            defer alloc.free(sbuf);
            const obuf = try alloc.alloc(f32, columns + 2 * edge);
            defer alloc.free(obuf);
            for (sbuf) |*v| v.* = @bitCast(score_sentinel);
            for (obuf) |*v| v.* = @bitCast(out_sentinel);
            const scores = sbuf[edge..][0..rows];
            const out = obuf[edge..][0..columns];
            attend(q, keys, values, stride, scale, scores, out);
            for (sbuf[0..edge], sbuf[edge + rows ..]) |g1, g2| {
                try t.expectEqual(score_sentinel, @as(u64, @bitCast(g1)));
                try t.expectEqual(score_sentinel, @as(u64, @bitCast(g2)));
            }
            for (obuf[0..edge], obuf[edge + columns ..]) |g1, g2| {
                try t.expectEqual(out_sentinel, @as(u32, @bitCast(g1)));
                try t.expectEqual(out_sentinel, @as(u32, @bitCast(g2)));
            }
            const want_scores = try alloc.alloc(f64, rows);
            defer alloc.free(want_scores);
            const want_out = try alloc.alloc(f32, columns);
            defer alloc.free(want_out);
            var max_score: f64 = -std.math.inf(f64);
            for (want_scores, 0..) |*w, r| {
                var dot: f64 = 0.0;
                for (q, 0..) |qv, d| dot += @as(f64, qv) * @as(f64, keys[r * stride + d]);
                w.* = dot * scale;
                if (w.* > max_score) max_score = w.*;
            }
            var sum_exp: f64 = 0.0;
            for (want_scores) |*w| {
                w.* = @exp(w.* - max_score);
                sum_exp += w.*;
            }
            for (want_scores) |*w| w.* /= sum_exp;
            for (scores, want_scores, 0..) |g, w, r| {
                if (@as(u64, @bitCast(g)) != @as(u64, @bitCast(w))) {
                    std.debug.print("GGUF attention score mismatch columns={d} rows={d} stride={d} offset={d} mode={s} seed=0x{x} row={d} got=0x{x} want=0x{x}\n", .{ columns, rows, stride, offset, @tagName(mode), seed, r, @as(u64, @bitCast(g)), @as(u64, @bitCast(w)) });
                    return error.TestUnexpectedResult;
                }
            }
            for (0..columns) |d| {
                var acc: f64 = 0.0;
                for (want_scores, 0..) |w, r| acc += w * @as(f64, values[r * stride + d]);
                want_out[d] = @floatCast(acc);
            }
            for (out, want_out, 0..) |g, w, d| {
                if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(w))) {
                    std.debug.print("GGUF attention output mismatch columns={d} rows={d} stride={d} offset={d} mode={s} seed=0x{x} column={d} got=0x{x} want=0x{x}\n", .{ columns, rows, stride, offset, @tagName(mode), seed, d, @as(u32, @bitCast(g)), @as(u32, @bitCast(w)) });
                    return error.TestUnexpectedResult;
                }
            }
        }
    };
    var seed: u64 = 0x5eed_a77e;
    for ([_]usize{ 15, 16, 17, 31, 32, 33, 128 }) |columns| for ([_]usize{ 7, 8, 9, 15, 16, 17 }) |rows| for (modes) |mode| {
        seed +%= 0x9e3779b97f4a7c15;
        try H.run(gpa, columns, rows, columns + 3, 0, mode, seed);
    };
    for ([_]usize{ 7, 8, 9, 15, 16, 17 }) |rows| for ([_]usize{ 0, 2 }) |head| for (modes) |mode| {
        seed +%= 0x9e3779b97f4a7c15;
        try H.run(gpa, 128, rows, 3 * 128, head * 128, mode, seed);
    };
}
