const std = @import("std");
const kv = @import("shared_kv.zig");
const reads = @import("kv_reads.zig");

fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub const Result = struct { output: []f32, traffic: reads.Traffic };

// One KV head per call. Per-query accumulation order is the caller's ascending physical slot order.
pub fn attend(a: std.mem.Allocator, cache: *const kv.Cache, view: kv.View, head: usize, queries: []const f32, selected: []const reads.Selection, scale: f32) !Result {
    @setFloatMode(.strict);
    try cache.checkView(view);
    const dim = cache.shape.head_dim;
    if (head >= cache.shape.kv_heads or !std.math.isFinite(scale) or queries.len != try std.math.mul(usize, dim, selected.len)) return error.InvalidQuery;
    var cursor = try reads.Cursor.init(selected, cache.shape.lanes, cache.prompt_len, view.keys, cache.valid);
    const output = try a.alloc(f32, queries.len);
    errdefer a.free(output);
    @memset(output, 0);
    var peak: [reads.cap]f32 = @splat(-std.math.inf(f32));
    var mass: [reads.cap]f32 = @splat(0);
    var traffic = reads.Traffic{};
    while (cursor.next()) |r| {
        const start = r.slot * cache.shape.rowElements() + head * dim;
        traffic.visited += 1;
        traffic.requested += @popCount(r.queries);
        var dot: [reads.cap]f32 = @splat(0);
        for (cache.k[start..][0..dim], 0..) |k, j| {
            const key = bf16(k);
            var mask = r.queries;
            while (mask != 0) : (mask &= mask - 1) {
                const i: usize = @ctz(mask);
                dot[i] += queries[i * dim + j] * key;
            }
        }
        var old: [reads.cap]f32 = undefined;
        var weight: [reads.cap]f32 = undefined;
        var pending = r.queries;
        while (pending != 0) : (pending &= pending - 1) {
            const i = @ctz(pending);
            const score = dot[i] * scale;
            if (!std.math.isFinite(score)) return error.InvalidScore;
            // A query's first slot takes its -inf peak as zero decay, so that sentinel never reaches `@exp`.
            const first = !std.math.isFinite(peak[i]);
            const next = @max(score, peak[i]);
            old[i] = if (first) 0 else @exp(peak[i] - next);
            weight[i] = @exp(score - next);
            mass[i] = mass[i] * old[i] + weight[i];
            peak[i] = next;
        }
        for (cache.v[start..][0..dim], 0..) |v, j| {
            const value = bf16(v);
            var mask = r.queries;
            while (mask != 0) : (mask &= mask - 1) {
                const i: usize = @ctz(mask);
                const at = i * dim + j;
                output[at] = output[at] * old[i] + value * weight[i];
            }
        }
    }
    for (output, 0..) |*y, i| y.* /= mass[i / dim];
    traffic.avoided_bytes = try std.math.mul(u64, traffic.requested - traffic.visited, try std.math.mul(u64, dim, 4));
    return .{ .output = output, .traffic = traffic };
}
