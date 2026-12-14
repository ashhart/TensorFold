//! Parallel lazy PLE rows against one lookup at a time: the same staged words, the same typed errors.
const std = @import("std");
const st = @import("core").safetensors;
const lazy = @import("ple_lazy_rows.zig");
const t = std.testing;

const rows_a_shard = 97;
const width = 48;

/// Shards held in memory; `fail_at` fails that one read (counted across threads) with a transient error.
const Mem = struct {
    shards: []const []const u8,
    fail_at: ?usize = null,
    reads: *std.atomic.Value(usize),
    pub fn read(m: Mem, shard: usize, from: usize, dest: []u8) !void {
        const k = m.reads.fetchAdd(1, .monotonic);
        if (m.fail_at != null and k == m.fail_at.?) return error.InputOutput;
        const bytes = m.shards[shard];
        if (from > bytes.len or dest.len > bytes.len - from) return error.ShortRead;
        @memcpy(dest, bytes[from..][0..dest.len]);
    }
};

fn table(dtype: st.DType, parts: []st.Tensor, scale: ?f32) lazy.Table {
    for (parts) |*p| p.* = .{ .dtype = dtype, .rank = 2, .shape = shape(), .bytes = &.{} };
    return .{ .first = parts[0], .parts = parts, .width = width, .fp8_scale = scale };
}

fn shape() [st.max_rank]usize {
    var s: [st.max_rank]usize = @splat(0);
    s[0] = rows_a_shard;
    s[1] = width;
    return s;
}

fn serial(src: Mem, tb: lazy.Table, ids: []const usize, out: []u16) !void {
    var scratch: [width * 2]u8 = undefined;
    for (ids, 0..) |id, i| try lazy.one(src, tb, id, out[i * width ..][0..width], &scratch);
}

test "Qwen4 PLE lazy rows: threads stage the words one lookup at a time stages, BF16 and FP8" {
    const a = t.allocator;
    var rng = std.Random.DefaultPrng.init(0x91e);
    const r = rng.random();
    var shard_bytes: [4][rows_a_shard * width * 2]u8 = undefined;
    for (&shard_bytes) |*s| r.bytes(s);
    const shards = [_][]const u8{ &shard_bytes[0], &shard_bytes[1], &shard_bytes[2], &shard_bytes[3] };
    var reads: std.atomic.Value(usize) = .init(0);
    const src: Mem = .{ .shards = &shards, .reads = &reads };
    var parts: [4]st.Tensor = undefined;
    for ([_]?f32{ null, 0.37 }) |scale| for ([_]usize{ 1, 511, 512, 513, 700, 4096 }) |count| {
        const tb = table(if (scale == null) .bf16 else .f8_e4m3, &parts, scale);
        const ids = try a.alloc(usize, count);
        defer a.free(ids);
        for (ids) |*id| id.* = r.uintLessThan(usize, rows_a_shard * 4);
        const want = try a.alloc(u16, count * width);
        defer a.free(want);
        const got = try a.alloc(u16, count * width);
        defer a.free(got);
        @memset(got, 0xdead);
        try serial(src, tb, ids, want);
        try lazy.read(a, src, tb, ids, got);
        try t.expectEqualSlices(u16, want, got);
    };
}

test "Qwen4 PLE lazy rows: a bad id or a short shard fails as one lookup does" {
    const a = t.allocator;
    var shard_bytes: [2][rows_a_shard * width * 2]u8 = @splat(@splat(1));
    const shards = [_][]const u8{ &shard_bytes[0], shard_bytes[1][0..100] };
    var reads: std.atomic.Value(usize) = .init(0);
    const src: Mem = .{ .shards = &shards, .reads = &reads };
    var parts: [2]st.Tensor = undefined;
    const tb = table(.bf16, &parts, null);
    var ids: [600]usize = @splat(3);
    var out: [600 * width]u16 = undefined;
    ids[517] = rows_a_shard * 2; // past the last shard
    try t.expectError(error.Qwen4LookupShape, lazy.read(a, src, tb, &ids, &out));
    ids[517] = rows_a_shard + 5; // shard 1 holds no such row
    try t.expectError(error.Qwen4MoeTableShardShape, lazy.read(a, src, tb, &ids, &out));
    var wrong: [2]st.Tensor = undefined;
    const fp8_on_bf16 = table(.bf16, &wrong, 0.5);
    ids[517] = 3;
    try t.expectError(error.Qwen4MoeTableShardShape, lazy.read(a, src, fp8_on_bf16, &ids, &out));
}

test "Qwen4 PLE lazy rows: a read that fails once is read again and every row lands" {
    const a = t.allocator;
    var rng = std.Random.DefaultPrng.init(7);
    var shard_bytes: [rows_a_shard * width * 2]u8 = undefined;
    rng.random().bytes(&shard_bytes);
    const shards = [_][]const u8{&shard_bytes};
    var parts: [1]st.Tensor = undefined;
    const tb = table(.bf16, &parts, null);
    var ids: [600]usize = undefined;
    for (&ids, 0..) |*id, i| id.* = (i * 31) % rows_a_shard;
    var want: [600 * width]u16 = undefined;
    var reads: std.atomic.Value(usize) = .init(0);
    try serial(.{ .shards = &shards, .reads = &reads }, tb, &ids, &want);
    for ([_]usize{ 0, 40, 599 }) |fail_at| {
        var got: [600 * width]u16 = @splat(0);
        var n: std.atomic.Value(usize) = .init(0);
        try lazy.read(a, Mem{ .shards = &shards, .fail_at = fail_at, .reads = &n }, tb, &ids, &got);
        try t.expectEqualSlices(u16, &want, &got);
        try t.expect(n.load(.monotonic) > ids.len); // the failed worker's rows were read again
    }
}
