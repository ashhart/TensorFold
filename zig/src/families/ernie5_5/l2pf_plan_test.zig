//! Independent host layouts for the L2 tables, including uneven owners.
const std = @import("std");
const t = std.testing;
const cuda = @import("cuda");
const plan = @import("l2pf_plan.zig");
const Weight = cuda.qmmf.Weight;

fn coverage(total: usize, unit: usize, counts: []const usize) !void {
    var next: usize = 0;
    for (counts, 0..) |len, i| {
        const rank: plan.Rank = .{ .world = counts.len, .index = i };
        const part = try rank.range(total, unit);
        try t.expectEqual(next, part.start);
        try t.expectEqual(next + len, part.end);
        next = part.end;
    }
    try t.expectEqual(total, next);
}

test "an unset switch prefetches on a GB10 alone" {
    try t.expect(plan.byDefault(121));
    for ([_]usize{ 80, 89, 90, 100, 120 }) |cap| try t.expect(!plan.byDefault(cap));
}

test "owners cover HCA groups, DSA heads and aligned dense and shared columns exactly once" {
    try coverage(8, 1, &.{ 4, 4 });
    try coverage(8, 1, &.{ 3, 3, 2 });
    try coverage(8, 1, &.{ 2, 2, 2, 2 });
    try coverage(64, 1, &.{ 32, 32 });
    try coverage(64, 1, &.{ 22, 21, 21 });
    try coverage(64, 1, &.{ 16, 16, 16, 16 });
    try coverage(14336, 64, &.{ 7168, 7168 });
    try coverage(14336, 64, &.{ 4800, 4800, 4736 });
    try coverage(14336, 64, &.{ 3584, 3584, 3584, 3584 });
    try coverage(2048, 64, &.{ 1024, 1024 });
    try coverage(2048, 64, &.{ 704, 704, 640 });
    try coverage(2048, 64, &.{ 512, 512, 512, 512 });
    try coverage(512, 1, &.{ 171, 171, 170 });
    try coverage(2, 1, &.{ 1, 1, 0 });
    const invalid: plan.Rank = .{ .world = 0, .index = 0 };
    const outside: plan.Rank = .{ .world = 3, .index = 3 };
    const valid: plan.Rank = .{ .world = 3, .index = 1 };
    try t.expectError(error.BadRank, invalid.range(8, 1));
    try t.expectError(error.BadRank, outside.range(8, 1));
    try t.expectError(error.InvalidPartition, valid.range(8, 0));
    try t.expectError(error.InvalidPartition, valid.range(65, 64));
    try t.expectError(error.InvalidPartition, valid.pick(&.{}));
}

const Uploads = struct {
    buffers: [96]cuda.DeviceBuffer = undefined,
    n: usize = 0,

    fn add(u: *Uploads, bytes: usize) u64 {
        const ptr = (@as(u64, u.n) + 1) << 28;
        u.buffers[u.n] = .{ .d = undefined, .ptr = ptr, .len = bytes };
        u.n += 1;
        return ptr;
    }

    fn fp8(u: *Uploads, n: usize, k: usize) Weight {
        const pad = (n + 127) / 128 * 128;
        return .{ .mode = .fp8g, .scales = u.add(pad * k / 16), .codes = u.add(pad * k), .n = @intCast(n), .k = @intCast(k), .npad = @intCast(pad) };
    }
};

fn release(world: usize, index: usize, expected_rows: usize) !void {
    const me: plan.Rank = .{ .world = world, .index = index };
    var rows: std.ArrayList([2]i64) = .empty;
    defer rows.deinit(t.allocator);
    var total: u64 = 0;
    var sites: [3]plan.Span = undefined;
    for (0..43) |j| {
        const hca = j == 0 or j % 7 != 0;
        var u: Uploads = .{};
        var groups: [8]Weight = undefined;
        for (&groups) |*w| w.* = u.fp8(1024, 4096);
        var gate: [4]Weight = undefined;
        var out: [4]Weight = undefined;
        var ff: [4]Weight = undefined;
        var up: [4]Weight = undefined;
        for (0..world) |r| {
            const owner: plan.Rank = .{ .world = world, .index = r };
            const attn = if (hca) try owner.range(8192, 1024) else try owner.range(16384, 256);
            const cols = try owner.range(if (j == 0) 14336 else 2048, 64);
            gate[r] = u.fp8(attn.end - attn.start, 1024);
            out[r] = u.fp8(4096, attn.end - attn.start);
            ff[r] = u.fp8(cols.end - cols.start, 4096);
            up[r] = u.fp8(cols.end - cols.start, 4096);
        }
        const map_bytes = 24 * 16384 * 4;
        const v: plan.View = .{
            .groups = if (hca) try me.groups(&groups) else &.{},
            .gate = try me.pick(gate[0..world]),
            .out = try me.pick(out[0..world]),
            .fnw = u.add(map_bytes),
            .ff_gate = try me.pick(ff[0..world]),
            .up = try me.pick(up[0..world]),
            .moe = if (j == 0) null else .{
                .router = .{ .mode = .bf16, .codes = u.add(1024 * 4096 * 2), .scales = 0, .n = 1024, .k = 4096, .npad = 1024 },
                .fc1 = u.fp8(2048, 4096),
                .fc2 = u.fp8(4096, 2048),
            },
            .next = if (j == 42) null else .{
                .fnw = u.add(map_bytes),
                .q = u.fp8(1024, 4096),
                .kv = u.fp8(if ((j + 1) % 7 == 0) 576 else 512, 4096),
            },
        };
        const buffers = u.buffers[0..u.n];
        const at = rows.items.len;
        try t.expect(try plan.append(t.allocator, buffers, v, plan.budget, &rows, &sites));
        const first = if (world == 3) index * 3 else index * (8 / world);
        try t.expectEqual(if (hca) groups[first].scales else gate[index].scales, @as(u64, @intCast(rows.items[at][0])));
        var cursor = at;
        for (sites) |s| {
            try t.expectEqual(cursor, s.at);
            const end = cursor + s.rows;
            var size: u64 = 0;
            for (rows.items[cursor..end]) |row| {
                try t.expect(row[1] > 0 and @mod(row[1], 16) == 0);
                size += @intCast(row[1]);
            }
            try t.expectEqual(size, s.bytes);
            try t.expect(size <= plan.budget);
            total += size;
            cursor = end;
        }
        try t.expectEqual(rows.items.len, cursor);
        if (j == 1 or j == 7) {
            var full: std.ArrayList([2]i64) = .empty;
            defer full.deinit(t.allocator);
            try t.expect(try plan.append(t.allocator, buffers, v, 1 << 30, &full, &sites));
            const a = full.items[0..sites[0].rows];
            const b = full.items[sites[1].at..sites[2].at];
            const c = full.items[sites[2].at..];
            const count = if (!hca) 0 else if (world == 3) @min(3, 8 - first) else 8 / world;
            try t.expectEqual(2 * count + 4, a.len);
            for (0..count) |i| try t.expectEqual(groups[first + i].codes, @as(u64, @intCast(a[2 * i + 1][0])));
            try t.expectEqual(gate[index].codes, @as(u64, @intCast(a[a.len - 3][0])));
            try t.expectEqual(out[index].codes, @as(u64, @intCast(a[a.len - 1][0])));
            try t.expectEqual(v.moe.?.router.codes, @as(u64, @intCast(b[1][0])));
            try t.expectEqual(v.moe.?.fc1.codes, @as(u64, @intCast(b[3][0])));
            try t.expectEqual(ff[index].codes, @as(u64, @intCast(b[5][0])));
            try t.expectEqual(up[index].codes, @as(u64, @intCast(b[7][0])));
            try t.expectEqual(v.moe.?.fc2.codes, @as(u64, @intCast(c[1][0])));
        }
    }
    try t.expectEqual(expected_rows, rows.items.len);
    try t.expectEqual(@as(u64, 1615200256), total);
}

test "all sites on every owner at two, three and four ranks" {
    for (2..5) |n| for (0..n) |i| {
        try release(n, i, if (n == 4 or (n == 3 and i == 2)) 703 else 629);
    };
}

test "a different owner's valid upload must not match the local gate" {
    const r: plan.Rank = .{ .world = 3, .index = 1 };
    var storage: Uploads = .{};
    const all = [_]Weight{ storage.fp8(3072, 1024), storage.fp8(3072, 1024), storage.fp8(2048, 1024) };
    const other = all[0];
    try t.expect((try r.pick(&all)).codes != other.codes);
    try t.expect((try r.pick(&all)).codes == all[1].codes);
}
