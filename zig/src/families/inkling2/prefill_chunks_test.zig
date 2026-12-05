//! #5917: a prompt's rows take the same attention arithmetic whatever the Mac's prompt chunk (128, 512 or 4096 rows).
const std = @import("std");
const t = std.testing;
const steps = @import("metal_exl3/prefill_steps.zig");
const ap = @import("metal_exl3/attention_plan.zig");
const batch_rows = @import("metal_exl3/state.zig").batch_rows;

const chunk_sizes = [_]usize{ 128, 512, 4096 };
const stride: u32 = 64; // a Scratch's attention stride at any capacity of 4096 keys or more
const capacity: u32 = 16384;

/// How one row's attention is computed: the path its chunk takes, how its keys are split, and its query tile.
const Shape = struct { decode: bool, split: u32, tile: usize };

/// Every row's shape when a prompt of `len` rows after `base` cached rows is fed in this Mac's `rows` chunks.
fn shapes(a: std.mem.Allocator, base: usize, len: usize, rows: usize, marks: []const []const u32) ![]Shape {
    const out = try a.alloc(Shape, len);
    var at: usize = 0;
    while (at < len) {
        const end = steps.stepEnd(base, at, len, rows, batch_rows, marks);
        try t.expect(end > at and end - at <= rows);
        const n: u32 = @intCast(end - at);
        const last: u32 = @intCast(base + end - 1);
        const plan = try ap.attend(.{ .rows = n, .last_pos = last }, ap.Layer.global(capacity), stride, @as(usize, n) * 24 * stride * ap.subs);
        const decode = plan.path == .decode;
        for (at..end) |i| out[i] = .{
            .decode = decode,
            .split = if (decode) ap.decodeChunkCapped(last, stride, 0) else ap.global_sub,
            .tile = if (decode) 0 else base + at + (i - at) / ap.prompt_pairs * ap.prompt_pairs,
        };
        at = end;
    }
    return out;
}

fn score(p: usize, k: usize) f32 {
    var h: u64 = (@as(u64, p) << 32) ^ k ^ 0x9e37_79b9_7f4a_7c15;
    h = (h ^ (h >> 31)) *% 0xbf58_476d_1ce4_e5b9;
    return @as(f32, @floatFromInt(@as(i32, @intCast((h >> 40) & 0x3ff)) - 512)) * 0.013;
}

fn value(k: usize) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast((k *% 2654435761) >> 22 & 0x3ff)) - 512)) * 0.01;
}

/// Row `p`'s attention over keys 0..p, split into `split`-key chunks from 0 and merged in ascending order.
fn attend(p: usize, split: u32) u32 {
    var m: f32 = -std.math.inf(f32);
    var l: f32 = 0;
    var o: f32 = 0;
    var lo: usize = 0;
    while (lo <= p) : (lo += split) {
        const hi = @min(p + 1, lo + split);
        var cm: f32 = -std.math.inf(f32);
        for (lo..hi) |k| cm = @max(cm, score(p, k));
        var cl: f32 = 0;
        var co: f32 = 0;
        for (lo..hi) |k| {
            const w = @exp(score(p, k) - cm);
            cl += w;
            co += w * value(k);
        }
        const nm = @max(m, cm);
        const a = @exp(m - nm);
        const b = @exp(cm - nm);
        l = l * a + cl * b;
        o = o * a + co * b;
        m = nm;
    }
    return @bitCast(o / l);
}

test "#5917: every prompt row takes the same attention path, key split and query tile at 128, 512 and 4096-row chunks" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // lengths crossing 128, 512 and 4096 rows, with tails at or under 64 rows past a 128-row block and above it
    const lengths = [_]usize{ 300, 540, 600, 700, 1000, 2048, 2571, 4100, 4160, 4161, 5000, 8192 };
    const mark_sets = [_][]const u32{ &.{}, &.{1000}, &.{ 130, 2600 } };
    for ([_]usize{ 0, 300 }) |base| for (mark_sets) |cuts| for (lengths) |len| {
        var shifted: [2]u32 = undefined;
        for (cuts, 0..) |x, i| shifted[i] = @intCast(base + x);
        const marks = [_][]const u32{shifted[0..cuts.len]};
        const want = try shapes(a, base, len, chunk_sizes[0], &marks);
        for (chunk_sizes[1..]) |rows| {
            const got = try shapes(a, base, len, rows, &marks);
            for (want, got, 0..) |w, g, i| if (!std.meta.eql(w, g)) {
                std.debug.print("base {d} len {d} row {d}: {d}-row chunks {any}, 128-row chunks {any}\n", .{ base, len, i, rows, g, w });
                return error.ChunkShapeDiffers;
            };
        }
    };
}

test "#5917: the prompt's attention state and last-row output are byte-identical at 128, 512 and 4096-row chunks" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 540, 700, 2571 }) |len| {
        const want = try shapes(a, 0, len, chunk_sizes[0], &.{});
        for (chunk_sizes[1..]) |rows| {
            const got = try shapes(a, 0, len, rows, &.{});
            for (len - 160..len) |p| try t.expectEqual(attend(p, want[p].split), attend(p, got[p].split));
        }
    }
}

test {
    _ = steps;
}
