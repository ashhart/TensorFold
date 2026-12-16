// Real SP helpers exercised over the local fake transport, without network or device work.
const std = @import("std");
const sp = @import("mcdma_sp.zig");
const SpPrefillPlan = sp.SpPrefillPlan;
const SpChannel = sp.SpChannel;
const RowShard = sp.RowShard;
const max_ranks = sp.max_ranks;
const row_align = sp.row_align;
const layout_align = sp.layout_align;
const default_slc_bytes = sp.default_slc_bytes;
const toBf16 = sp.toBf16;
const fromBf16 = sp.fromBf16;
const rankFoldBf16 = sp.rankFoldBf16;
const rankFoldColGroups = sp.rankFoldColGroups;
test "SpPrefillPlan shard bounds across world = 2, 3, 4, 8 with 16-row alignment" {
    for ([_]u32{ 2, 3, 4, 8 }) |world| {
        for ([_]u32{ 17, 64, 128, 512, 2048, 8192 }) |rows| {
            const p = try SpPrefillPlan.init(world, rows, 5120, 1024, 6, default_slc_bytes);
            var covered: u32 = 0;
            for (0..world) |r| {
                const sh = (try p.shardOf(@intCast(r)));
                try std.testing.expectEqual(covered, sh.begin);
                try std.testing.expect(sh.begin <= sh.end and sh.end <= rows);
                try std.testing.expectEqual(@as(u32, 0), sh.padded_rows % row_align);
                try std.testing.expect(sh.padded_rows >= sh.len());
                if (sh.end < rows) try std.testing.expectEqual(@as(u32, 0), sh.len() % row_align);
                for (sh.begin..sh.end) |row| try std.testing.expectEqual(@as(u32, @intCast(r)), (try p.ownerOfRow(@intCast(row))));
                covered = sh.end;
            }
            try std.testing.expectEqual(rows, covered);
            try std.testing.expect(p.slcWorkingSetBytes() <= p.slc_bytes);
            try std.testing.expectEqual(@as(usize, 0), p.windowBytes() % layout_align);
        }
    }
}

test "native BF16 transport byte accounting across world = 2, 3, 4, 8" {
    for ([_]u32{ 2, 3, 4, 8 }) |world| {
        const p = try SpPrefillPlan.init(world, 2048, 5120, 1024, 6, default_slc_bytes);
        const ag_bf = p.wireBytesAllGatherBf16();
        const woa = p.wireBytesWoACompressed();
        const rs = p.wireBytesReduceScatter();
        const tp_ar = p.wireBytesBaselineTpAllReduce();
        try std.testing.expectEqual(@as(u64, world - 1) * p.max_shard_rows * 5120 * 2, ag_bf);
        try std.testing.expect(rs < tp_ar);
        try std.testing.expect(@as(f64, @floatFromInt(ag_bf)) / @as(f64, @floatFromInt(woa)) >= 5.0);
    }
}

test "exact rank_fold bit-identity across world = 2, 3, 4, 8 under interleaved queued RDMA delivery" {
    const fake = @import("fake.zig");
    const rows: u32 = 96;
    const hidden: u32 = 384;
    for ([_]u32{ 2, 3, 4, 8 }) |world| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const plan = try SpPrefillPlan.init(world, rows, hidden, 128, 6, 256 * 1024);
        try std.testing.expect(plan.col_groups >= 2);
        const cluster = try fake.Cluster.init(std.testing.allocator, world, plan.windowBytes(), .queued, null);
        defer cluster.deinit();
        var prng = std.Random.DefaultPrng.init(0x51a0 + @as(u64, world));
        const rng = prng.random();
        const partials = try a.alloc([]f32, world);
        const const_parts = try a.alloc([]const f32, world);
        for (0..world) |r| {
            partials[r] = try a.alloc(f32, rows * hidden);
            for (partials[r]) |*v| v.* = (rng.float(f32) - 0.5) * std.math.pow(f32, 10.0, @floatFromInt(rng.intRangeAtMost(i32, -3, 5)));
            const_parts[r] = partials[r];
        }
        partials[0][0] = std.math.nan(f32);
        partials[0][1] = std.math.inf(f32);
        partials[world - 1][1] = -std.math.inf(f32);
        for (0..world) |r| partials[r][2] = -0.0;
        const ref_out = try a.alloc(u16, rows * hidden);
        const grp_out = try a.alloc(u16, rows * hidden);
        try rankFoldBf16(const_parts, ref_out);
        try rankFoldColGroups(const_parts, rows, hidden, plan.col_group_width, grp_out);
        try std.testing.expectEqualSlices(u16, ref_out, grp_out);
        var stop: std.atomic.Value(bool) = .init(false);
        const pumper = try std.Thread.spawn(.{}, fake.Cluster.pump, .{ cluster, &stop });
        defer {
            stop.store(true, .release);
            pumper.join();
        }
        const W = struct {
            fn run(cl: *fake.Cluster, pl: SpPrefillPlan, rank: u32, part: []const f32, out: []u16, pack: []f32, err_out: *?anyerror) void {
                var ch = SpChannel.init(cl.endpoint(rank), pl, 0) catch |e| {
                    err_out.* = e;
                    return;
                };
                _ = ch.reduceScatterColGrouped(part, out, pack) catch |e| {
                    err_out.* = e;
                };
            }
        };
        var threads: [max_ranks]std.Thread = undefined;
        var outs: [max_ranks][]u16 = undefined;
        var errs: [max_ranks]?anyerror = @splat(null);
        for (0..world) |r| {
            outs[r] = try a.alloc(u16, (try plan.shardOf(@intCast(r))).len() * hidden);
            const pack = try a.alloc(f32, rows * plan.col_group_width);
            threads[r] = try std.Thread.spawn(.{}, W.run, .{ cluster, plan, @as(u32, @intCast(r)), partials[r], outs[r], pack, &errs[r] });
        }
        for (0..world) |r| threads[r].join();
        for (0..world) |r| {
            if (errs[r]) |e| return e;
            const sh = (try plan.shardOf(@intCast(r)));
            try std.testing.expectEqualSlices(u16, ref_out[sh.begin * hidden .. sh.end * hidden], outs[r]);
        }
    }
}

test "BF16 payload identity, compressed wo_a, and EP All-to-All over fake MCDMA" {
    const fake = @import("fake.zig");
    const world: u32 = 4;
    const rows: u32 = 64;
    const hidden: u32 = 256;
    const cdim: u32 = 64;
    {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const plan = try SpPrefillPlan.init(world, rows, hidden, cdim, 4, default_slc_bytes);
        const cluster = try fake.Cluster.init(std.testing.allocator, world, plan.windowBytes(), .immediate, null);
        defer cluster.deinit();
        var prng = std.Random.DefaultPrng.init(0x9a01);
        const full_src = try a.alloc(u16, rows * hidden);
        for (full_src) |*h| h.* = toBf16((prng.random().float(f32) - 0.5) * 4.0);
        const bit_cases = [_]u16{ 0, 0x8000, 1, 0x807f, 0x7fc1, 0xff82, 0x7f80, 0xff80 };
        @memcpy(full_src[0..bit_cases.len], &bit_cases);
        const woa_src = try a.alloc(u16, rows * cdim);
        for (woa_src) |*h| h.* = toBf16((prng.random().float(f32) - 0.5) * 2.0);
        @memcpy(woa_src[0..bit_cases.len], &bit_cases);
        var chans: [world]SpChannel = undefined;
        for (0..world) |r| chans[r] = try SpChannel.init(cluster.endpoint(@intCast(r)), plan, 0);
        const W = struct {
            fn ag(ch: *SpChannel, local: []const u16, full: []u16, sbuf: []u8, sent: *u64, err_out: *?anyerror) void {
                sent.* = ch.allGatherBf16(local, full, sbuf) catch |e| {
                    err_out.* = e;
                    return;
                };
            }
            fn woa(ch: *SpChannel, local: []const u16, full: []u16, sbuf: []u8, sent: *u64, err_out: *?anyerror) void {
                sent.* = ch.allGatherWoACompressed(local, full, sbuf) catch |e| {
                    err_out.* = e;
                    return;
                };
            }
            fn a2a(ch: *SpChannel, rank: u32, ok: *bool) void {
                var send_s: [world][]const u8 = undefined;
                var payloads: [world][16]u8 = undefined;
                for (0..world) |dst| {
                    const len: usize = if (dst == rank) 0 else ((rank + dst) % 3) * 4;
                    for (0..len) |k| payloads[dst][k] = @intCast((rank * 17 + dst * 7 + k) & 0xff);
                    send_s[dst] = payloads[dst][0..len];
                }
                var recv_s: [world][]const u8 = undefined;
                _ = ch.allToAllTokens(&send_s, &recv_s) catch return;
                for (0..world) |src| {
                    const want: usize = if (src == rank) 0 else ((src + rank) % 3) * 4;
                    if (recv_s[src].len != want) return;
                    for (0..want) |k| if (recv_s[src][k] != @as(u8, @intCast((src * 17 + rank * 7 + k) & 0xff))) return;
                }
                ok.* = true;
            }
        };
        var threads: [world]std.Thread = undefined;
        var gathered: [world][]u16 = undefined;
        var woa_out: [world][]u16 = undefined;
        var sent: [world]u64 = @splat(0);
        var errs: [world]?anyerror = @splat(null);
        for (0..world) |r| {
            const sh = (try plan.shardOf(@intCast(r)));
            gathered[r] = try a.alloc(u16, rows * hidden);
            const sbuf = try a.alloc(u8, sh.len() * SpPrefillPlan.rowBytes(hidden));
            threads[r] = try std.Thread.spawn(.{}, W.ag, .{ &chans[r], full_src[sh.begin * hidden .. sh.end * hidden], gathered[r], sbuf, &sent[r], &errs[r] });
        }
        for (0..world) |r| threads[r].join();
        for (0..world) |r| {
            if (errs[r]) |e| return e;
            try std.testing.expectEqual(plan.wireBytesAllGatherBf16(), sent[r]);
            try std.testing.expectEqualSlices(u16, gathered[0], gathered[r]);
            try std.testing.expectEqualSlices(u16, full_src, gathered[r]);
        }
        for (0..world) |r| {
            const sh = (try plan.shardOf(@intCast(r)));
            woa_out[r] = try a.alloc(u16, rows * cdim);
            const sbuf = try a.alloc(u8, sh.len() * SpPrefillPlan.rowBytes(cdim));
            threads[r] = try std.Thread.spawn(.{}, W.woa, .{ &chans[r], woa_src[sh.begin * cdim .. sh.end * cdim], woa_out[r], sbuf, &sent[r], &errs[r] });
        }
        for (0..world) |r| threads[r].join();
        for (0..world) |r| {
            if (errs[r]) |e| return e;
            try std.testing.expectEqual(plan.wireBytesWoACompressed(), sent[r]);
            try std.testing.expectEqualSlices(u16, woa_src, woa_out[r]);
        }
        var ok: [world]bool = @splat(false);
        for (0..world) |r| threads[r] = try std.Thread.spawn(.{}, W.a2a, .{ &chans[r], @as(u32, @intCast(r)), &ok[r] });
        for (0..world) |r| threads[r].join();
        for (ok) |passed| try std.testing.expect(passed);
    }
}

test "SP transport refuses padded u32 extents and partitions the largest aligned extent" {
    const top = std.math.maxInt(u32);
    for ([_]u32{ 1, 2, 16 }) |world| for (0..16) |k| {
        const rows = top - @as(u32, @intCast(k));
        if (k < row_align - 1) {
            try std.testing.expectError(error.InvalidPlan, SpPrefillPlan.init(world, rows, 2048, 512, 8, default_slc_bytes));
            continue;
        }
        const p = try SpPrefillPlan.init(world, rows, 2048, 512, 8, default_slc_bytes);
        var at: u64 = 0;
        const tiles = (@as(u64, rows) + row_align - 1) / row_align;
        for (0..world) |rank| {
            const mine = tiles / world + @intFromBool(rank < tiles % world);
            const end = @min(at + mine * row_align, rows);
            const shard = (try p.shardOf(@intCast(rank)));
            try std.testing.expectEqual(at, shard.begin);
            try std.testing.expectEqual(end, shard.end);
            try std.testing.expectEqual(@as(u64, shard.len()), shard.padded_rows);
            at = end;
        }
        try std.testing.expectEqual(@as(u64, rows), at);
    };
}
