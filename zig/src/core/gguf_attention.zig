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
