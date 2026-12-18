//! Integer oracle for the coalesced EXL3 planner; untouched bytes retain the output poison.
const std = @import("std");

pub const Job = extern struct { expert: u32, count: u32, rows: [4]u32 };
pub const Plan = extern struct { ind: [5][4]u32, off: [5]u32, pad: [3]u32, jobs: [128]Job };

pub fn bucket(d: anytype, count: u32, n: usize) usize {
    const fast = d.codebook == 2 and d.trellis % 2 == 0 and d.tile_k_stride % 2 == 0 and d.tile_n_stride % 2 == 0;
    if (!fast) return 4;
    const narrow = d.halves == 4 or d.halves == 5 or d.halves == 6 or d.halves == 8;
    if (count == 1 and narrow and n % 32 == 0 and d.reserved % 32 == 0) return 0;
    if (count >= 2) return switch (d.halves) {
        6 => 1,
        5 => 2,
        8 => 3,
        else => 4,
    };
    return 4;
}

pub fn plan(routes: []const u32, descs: anytype, n: usize) Plan {
    var out: Plan = undefined;
    @memset(std.mem.asBytes(&out), 0xff);
    var jobs: [128]Job = undefined;
    var used: usize = 0;
    for (routes[0..@min(routes.len, 128)], 0..) |expert, row| {
        if (expert >= descs.len) continue;
        var at: usize = 0;
        while (at < used) : (at += 1) if (jobs[at].expert == expert and jobs[at].count < 4) break;
        if (at == used) {
            jobs[used] = .{ .expert = expert, .count = 0, .rows = @splat(0) };
            used += 1;
        }
        jobs[at].rows[jobs[at].count] = @intCast(row);
        jobs[at].count += 1;
    }
    var dst: u32 = 0;
    for (0..5) |b| {
        out.off[b] = dst;
        for (jobs[0..used]) |job| if (bucket(descs[job.expert], job.count, n) == b) {
            out.jobs[dst] = job;
            dst += 1;
        };
        const count = dst - out.off[b];
        out.ind[b] = .{ if (count == 0) 0 else @intCast(n / (if (b == 0) @as(usize, 32) else 16)), count, @intFromBool(count > 0), 0 };
    }
    return out;
}

const Descriptor = struct {
    trellis: u64 = 0x1000,
    tile_k_stride: u64 = 96,
    tile_n_stride: u64 = 96,
    halves: u32 = 6,
    codebook: u32 = 2,
    reserved: u32 = 0,
};

test "EXL3 multi oracle: all buckets, interleaved rows, invalid routes and untouched bytes" {
    const d = [_]Descriptor{ .{}, .{}, .{ .halves = 5 }, .{ .halves = 8 }, .{ .halves = 4 } };
    const p = plan(&.{ 0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 3, 3, 99, 0xffffffff }, &d, 1536);
    try std.testing.expectEqual(@as(usize, 3184), @sizeOf(Plan));
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 1, 1, 1 }, &.{ p.ind[0][1], p.ind[1][1], p.ind[2][1], p.ind[3][1], p.ind[4][1] });
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, &p.off);
    try std.testing.expectEqualDeep(Job{ .expert = 1, .count = 3, .rows = .{ 1, 5, 9, 0 } }, p.jobs[1]);
    for (p.pad) |v| try std.testing.expectEqual(@as(u32, 0xffffffff), v);
    for (p.jobs[5..]) |job| for (std.mem.asBytes(&job)) |v| try std.testing.expectEqual(@as(u8, 0xff), v);
}

test "EXL3 multi oracle: singleton width tails, alignment, codebooks and full row groups" {
    var d = [_]Descriptor{.{}};
    for ([_]u32{ 4, 5, 6, 8 }) |h| {
        d[0].halves = h;
        d[0].trellis = 0x1002;
        try std.testing.expectEqual(@as(usize, 0), bucket(d[0], 1, 128));
        d[0].reserved = 112;
        try std.testing.expectEqual(@as(usize, 4), bucket(d[0], 1, 128));
        d[0].reserved = 0;
    }
    for ([_]u32{ 0, 1 }) |book| {
        d[0].codebook = book;
        try std.testing.expectEqual(@as(usize, 4), bucket(d[0], 4, 128));
    }
    d[0] = .{};
    const routes: [128]u32 = @splat(0);
    const p = plan(&routes, &d, 128);
    try std.testing.expectEqual(@as(u32, 32), p.ind[1][1]);
    try std.testing.expectEqualSlices(u32, &.{ 124, 125, 126, 127 }, &p.jobs[31].rows);
    const empty = plan(&.{ 7, 8 }, &d, 128);
    for (empty.ind) |ind| try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &ind);
}
