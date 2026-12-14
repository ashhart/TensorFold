//! Contiguous vocabulary shards gathered before the XPU drafter's original top-k selection.
const std = @import("std");
pub const topk = 16;
pub const missing = std.math.maxInt(i32);
pub const Shard = struct { first: u32, count: u32, padded: u32 };

pub fn shard(vocab: u32, ranks: u32, rank: u32) !Shard {
    if ((ranks != 1 and ranks != 2 and ranks != 4) or rank >= ranks or vocab == 0) return error.BadDraftHeadShard;
    const tiles = (vocab + 255) / 256;
    const start = tiles * rank / ranks * 256;
    const end = @min(vocab, tiles * (rank + 1) / ranks * 256);
    if (start >= end) return error.BadDraftHeadShard;
    // Keep the existing wide-64 decode specialization even when each rank owns fewer columns.
    const padded = @max(30208, (end - start + 255) / 256 * 256);
    return .{ .first = start, .count = end - start, .padded = padded };
}

pub const Copy = struct { src: usize, dst: usize, bytes: usize };

pub fn gather(s: Shard, row: usize, stride: u32, bytes: usize) Copy {
    return .{ .src = row * s.padded * bytes, .dst = (row * stride + s.first) * bytes, .bytes = s.count * bytes };
}

pub const Best = struct {
    values: [topk]f32 = @splat(-std.math.inf(f32)),
    ids: [topk]i32 = @splat(missing),

    pub fn offer(b: *Best, value: f32, id: i32) void {
        if (id == missing) return;
        if (value < b.values[topk - 1] or (value == b.values[topk - 1] and id > b.ids[topk - 1])) return;
        var at: usize = topk - 1;
        while (at > 0 and (value > b.values[at - 1] or (value == b.values[at - 1] and id < b.ids[at - 1]))) : (at -= 1) {
            b.values[at] = b.values[at - 1];
            b.ids[at] = b.ids[at - 1];
        }
        b.values[at] = value;
        b.ids[at] = id;
    }
};

test "draft head shards cover every vocabulary row once, with the original decode specialization" {
    for ([_]u32{ 98592, 248320 }) |vocab| {
        for ([_]u32{ 1, 2, 4 }) |ranks| {
            var next: u32 = 0;
            for (0..ranks) |rank| {
                const s = try shard(vocab, ranks, @intCast(rank));
                try std.testing.expectEqual(next, s.first);
                try std.testing.expect(s.first % 256 == 0 and s.padded % 256 == 0);
                try std.testing.expect(s.padded >= 30000 and s.padded >= s.count);
                next += s.count;
            }
            try std.testing.expectEqual(vocab, next);
        }
    }
    try std.testing.expectError(error.BadDraftHeadShard, shard(98592, 3, 0));
    try std.testing.expectError(error.BadDraftHeadShard, shard(98592, 4, 4));
}

test "draft head top-k is identical across rank order and ties at shard boundaries" {
    var plain: Best = .{};
    for (0..98592) |id| plain.offer(@floatFromInt(id % 11), @intCast(id));
    for ([_]u32{ 1, 2, 4 }) |ranks| {
        var merged: Best = .{};
        var rank = ranks;
        while (rank > 0) {
            rank -= 1;
            const s = try shard(98592, ranks, rank);
            var local: Best = .{};
            for (s.first..s.first + s.count) |id| local.offer(@floatFromInt(id % 11), @intCast(id - s.first));
            for (local.values, local.ids) |v, id| if (id != missing) merged.offer(v, id + @as(i32, @intCast(s.first)));
        }
        try std.testing.expectEqualSlices(i32, &plain.ids, &merged.ids);
        try std.testing.expectEqualSlices(f32, &plain.values, &merged.values);
    }
    var ignored: Best = .{};
    ignored.offer(10, missing);
    try std.testing.expectEqual(@as(i32, missing), ignored.ids[0]);
}

fn originalTopk(logits: []const f32) Best {
    var out: Best = .{};
    const per = (logits.len + 255) / 256;
    for (0..256) |part| {
        var local: Best = .{};
        const first = @min(logits.len, part * per);
        const end = @min(logits.len, first + per);
        for (first..end) |id| {
            const value = logits[id];
            if (value <= local.values[topk - 1]) continue;
            var at: usize = topk - 1;
            while (at > 0 and value > local.values[at - 1]) : (at -= 1) {
                local.values[at] = local.values[at - 1];
                local.ids[at] = local.ids[at - 1];
            }
            local.values[at] = value;
            local.ids[at] = @intCast(id);
        }
        for (local.values, local.ids) |value, id| out.offer(value, id);
    }
    return out;
}

test "draft head gather retains original 256-part selection for NaN infinities and signed zero" {
    const a = std.testing.allocator;
    const count = 98592;
    const stride = 98816;
    const rows = 3;
    const source = try a.alloc(f32, rows * stride);
    defer a.free(source);
    const gathered = try a.alloc(f32, rows * stride);
    defer a.free(gathered);
    for (source, 0..) |*value, i| value.* = @as(f32, @floatFromInt(i % 11)) - 5;
    const classes = [_]f32{ @bitCast(@as(u32, 0x7fc12345)), std.math.inf(f32), -std.math.inf(f32), 0.0, -0.0 };
    for (0..rows) |row| {
        for (classes, 0..) |value, i| {
            source[row * stride + i] = value;
            source[row * stride + count - 1 - i] = value;
            source[row * stride + count / 2 + i] = value;
        }
    }
    for ([_]u32{ 1, 2, 4 }) |ranks| {
        @memset(gathered, 42);
        for (0..ranks) |rank| {
            const s = try shard(count, ranks, @intCast(rank));
            const local = try a.alloc(f32, rows * s.padded);
            defer a.free(local);
            @memset(local, -999);
            for (0..rows) |row| {
                @memcpy(local[row * s.padded ..][0..s.count], source[row * stride + s.first ..][0..s.count]);
                const c = gather(s, row, stride, @sizeOf(f32));
                @memcpy(std.mem.sliceAsBytes(gathered)[c.dst..][0..c.bytes], std.mem.sliceAsBytes(local)[c.src..][0..c.bytes]);
            }
        }
        for (0..rows) |row| {
            const old = source[row * stride ..][0..count];
            const next = gathered[row * stride ..][0..count];
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(old), std.mem.sliceAsBytes(next));
            const expected = originalTopk(old);
            const got = originalTopk(next);
            try std.testing.expectEqualSlices(i32, &expected.ids, &got.ids);
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected.values), std.mem.asBytes(&got.values));
            for (gathered[row * stride + count ..][0 .. stride - count]) |padding| try std.testing.expectEqual(@as(f32, 42), padding);
        }
    }
}

test "draft head control: rank-local top-k violates main's NaN partition semantics" {
    const a = std.testing.allocator;
    const values = try a.alloc(f32, 98592);
    defer a.free(values);
    @memset(values, 0);
    values[385] = @bitCast(@as(u32, 0x7fc12345));
    const expected = originalTopk(values);
    var distributed: Best = .{};
    for (0..4) |rank| {
        const s = try shard(98592, 4, @intCast(rank));
        const local = originalTopk(values[s.first..][0..s.count]);
        for (local.values, local.ids) |value, id| if (id != missing) distributed.offer(value, id + @as(i32, @intCast(s.first)));
    }
    try std.testing.expect(!std.mem.eql(i32, &expected.ids, &distributed.ids));
}
