//! Host models for tile ownership and the two-stage queue; device barriers and MMA remain device gates.
const std = @import("std");
const cuda = @import("cuda");
const t = std.testing;

fn origin(tile: usize, m: usize, n: usize, bm: usize, bn: usize, group: usize) [2]usize {
    const rt = (m + bm - 1) / bm;
    const ct = (n + bn - 1) / bn;
    const first = tile / (group * ct) * group;
    const within = tile % (group * ct);
    const height = @min(group, rt - first);
    return .{ (first + within % height) * bm, within / height * bn };
}

fn cover(m: usize, n: usize, pair: bool, missing: bool) !bool {
    const data = try t.allocator.alloc(u8, m * n);
    defer t.allocator.free(data);
    @memset(data, 0);
    const tiles = (m + 63) / 64 * ((n + 127) / 128);
    const blocks = @min(tiles, if (pair) @as(usize, 96) else 144);
    for (0..blocks) |block| {
        var tile = block;
        while (tile < tiles) : (tile += blocks) {
            const at = origin(tile, m, n, 64, 128, @min((m + 63) / 64, 7));
            const warps: usize = if (pair) 8 else 4;
            for (0..warps) |wn| for (0..32) |lane| for (0..4) |i| {
                for (0..if (pair) @as(usize, 2) else 4) |j| for (0..2) |h| for (0..2) |e| {
                    const row = at[0] + i * 16 + lane / 4 + h * 8;
                    const col = at[1] + wn * @as(usize, if (pair) 16 else 32) + j * 8 + lane % 4 * 2 + e;
                    if (row >= m or col >= n or (missing and row + 1 == m)) continue;
                    data[row * n + col] += 1;
                };
            };
        }
    }
    for (data) |count| if (count != 1) return false;
    return true;
}

test "NVFP4 prefill: asymmetric 2K and odd-M fragment stores own each output exactly once" {
    for ([_]usize{ 1, 63, 64, 65, 127, 128, 129, 257, 2048, 2049 }) |m| {
        for ([_]usize{ 1, 127, 128, 129, 256, 257 }) |n| try t.expect(try cover(m, n, false, false));
        for ([_]usize{ 128, 256, 384 }) |n| try t.expect(try cover(m, n, true, false));
    }
    try t.expect(!try cover(2049, 129, false, true));
    try t.expect(!try cover(129, 384, true, true));
}

fn queue(tiles: usize, kg: usize, blocks: usize, stale: bool) bool {
    for (0..@min(tiles, blocks)) |block| {
        var stage = [2]usize{ std.math.maxInt(usize), std.math.maxInt(usize) };
        const total = ((tiles - 1 - block) / blocks + 1) * kg;
        stage[0] = block * kg;
        var issued: usize = 1;
        for (0..total) |used| {
            const expected = (block + used / kg * blocks) * kg + used % kg;
            if (stage[used % 2] != expected) return false;
            // The next stage is disjoint; its previous consumer has arrived on empty before reuse.
            if (issued < total) {
                stage[issued % 2] = (block + issued / kg * blocks) * kg + issued % kg + @intFromBool(stale);
                issued += 1;
            }
        }
    }
    return true;
}

test "NVFP4 prefill: two-stage prefetch crosses persistent tiles and odd group counts without a stale read" {
    for ([_]usize{ 1, 2, 3, 7, 80, 512, 1025 }) |tiles| for ([_]usize{ 1, 2, 3, 9, 17, 80, 272 }) |kg| {
        try t.expect(queue(tiles, kg, 144, false));
        try t.expect(queue(tiles, kg, 96, false));
    };
    try t.expect(!queue(1025, 9, 144, true));
    try t.expect(!queue(512, 3, 96, true));
}

test "NVFP4 prefill: candidate symbol geometry and pending records agree" {
    const v2 = cuda.nvfp4_prefill;
    const reg = @import("core").contract.registry;
    var found: usize = 0;
    for (reg.all_cuda) |record| for (v2.symbols, 0..) |symbol, i| {
        if (!std.mem.eql(u8, record.launch.symbol, symbol)) continue;
        try t.expectEqual(v2.shared(i == 2), record.launch.dynamic);
        try t.expectEqual(@as(u32, if (i == 2) 256 else 128), record.launch.threads);
        found += 1;
    };
    try t.expectEqual(@as(usize, 3), found);
}
