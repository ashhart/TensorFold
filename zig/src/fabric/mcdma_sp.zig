//! Sequence-parallel prefill collectives over MCDMA/RDMA: BF16 All-Gather, EP/wo_a All-to-All, rank-fold RS.
const std = @import("std");
const rdma = @import("rdma.zig");
const Rdma = rdma.Rdma;

pub const max_ranks: u32 = 64;
pub const row_align: u32 = 16;
pub const layout_align: usize = rdma.layout_align;
pub const default_slc_bytes: usize = 32 * 1024 * 1024;
pub const max_col_group: u32 = 4096;
pub const min_col_group: u32 = 64;

pub const Error = error{ InvalidPlan, OutOfBounds, TooLarge, Outstanding, PeerTimeout, Stale } || rdma.Error;

/// Contiguous prompt row slice owned by one rank; padded_rows rounds len() up to row_align (16) for NAX tiles.
pub const RowShard = struct {
    begin: u32 = 0,
    end: u32 = 0,
    padded_rows: u32 = 0,
    pub fn len(s: RowShard) u32 {
        return s.end - s.begin;
    }
};

/// Contiguous column strip [begin, end) sized so rank-fold Reduce-Scatter partials stay SLC-resident.
pub const ColGroup = struct {
    begin: u32 = 0,
    end: u32 = 0,
    pub fn len(g: ColGroup) u32 {
        return g.end - g.begin;
    }
};

/// IEEE-754 fp32 to bf16 bits, round-to-nearest-even; NaN stays quiet NaN (matches core/bf16_round.zig).
pub fn toBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    return if (std.math.isNan(v)) @truncate((u >> 16) | 0x40) else @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// BF16 bits widened to exact fp32.
pub fn fromBf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Deterministic rank-ordered fp32 reduction (0..W-1) rounded once to bf16; arrival order never alters bits.
pub fn rankFoldBf16(parts: []const []const f32, out_bf16: []u16) void {
    @setFloatMode(.strict);
    std.debug.assert(parts.len >= 1);
    for (parts) |p| std.debug.assert(p.len >= out_bf16.len);
    for (0..out_bf16.len) |i| {
        var acc: f32 = parts[0][i];
        for (parts[1..]) |p| acc += p[i];
        out_bf16[i] = toBf16(acc);
    }
}

/// Column-grouped rank-fold over [rows, hidden] keeping each strip [g0..g1) SLC-resident; bit-equal to rankFoldBf16.
pub fn rankFoldColGroups(parts: []const []const f32, rows: u32, hidden: u32, group_width: u32, out_bf16: []u16) void {
    @setFloatMode(.strict);
    std.debug.assert(parts.len >= 1 and group_width > 0);
    const w: usize = hidden;
    var c0: usize = 0;
    while (c0 < w) : (c0 += group_width) {
        const c1 = @min(c0 + group_width, w);
        for (0..rows) |r| {
            const base = r * w;
            for (c0..c1) |c| {
                const idx = base + c;
                var acc: f32 = parts[0][idx];
                for (parts[1..]) |p| acc += p[idx];
                out_bf16[idx] = toBf16(acc);
            }
        }
    }
}

/// Sequence-parallel prefill partition plan over `world` ranks with 16-row aligned shards and SLC column groups.
pub const SpPrefillPlan = struct {
    world: u32,
    rows: u32,
    hidden: u32,
    compressed_dim: u32,
    top_k: u32,
    slc_bytes: usize,
    col_group_width: u32,
    col_groups: u32,
    max_shard_rows: u32,
    shards: [max_ranks]RowShard,

    /// The globally padded row extent must fit u32; shards align to 16 rows and column groups stay SLC-resident.
    pub fn init(world: u32, rows: u32, hidden: u32, compressed_dim: u32, top_k: u32, slc_bytes: usize) Error!SpPrefillPlan {
        if (world == 0 or world > max_ranks or rows == 0 or hidden == 0 or compressed_dim == 0 or slc_bytes < 65536) return error.InvalidPlan;
        var p: SpPrefillPlan = .{
            .world = world,
            .rows = rows,
            .hidden = hidden,
            .compressed_dim = compressed_dim,
            .top_k = top_k,
            .slc_bytes = slc_bytes,
            .col_group_width = min_col_group,
            .col_groups = 1,
            .max_shard_rows = 0,
            .shards = @splat(.{}),
        };
        if (rows > std.math.maxInt(u32) - (row_align - 1)) return error.InvalidPlan;
        const tiles = std.math.divCeil(u32, rows, row_align) catch return error.InvalidPlan;
        var at: u32 = 0;
        for (0..world) |r| {
            const my_tiles = tiles / world + @as(u32, @intFromBool(r < tiles % world));
            const end = @min(at + my_tiles * row_align, rows);
            const actual = end - at;
            p.shards[r] = .{ .begin = at, .end = end, .padded_rows = std.mem.alignForward(u32, actual, row_align) };
            p.max_shard_rows = @max(p.max_shard_rows, actual);
            at = end;
        }
        p.col_group_width = chooseColGroupWidth(p.max_shard_rows, hidden, world, slc_bytes);
        p.col_groups = std.math.divCeil(u32, hidden, p.col_group_width) catch return error.InvalidPlan;
        return p;
    }

    pub fn shardOf(p: *const SpPrefillPlan, rank: u32) RowShard {
        std.debug.assert(rank < p.world);
        return p.shards[rank];
    }

    pub fn colGroup(p: *const SpPrefillPlan, idx: u32) ColGroup {
        std.debug.assert(idx < p.col_groups);
        const begin = idx * p.col_group_width;
        return .{ .begin = begin, .end = @min(begin + p.col_group_width, p.hidden) };
    }

    pub fn ownerOfRow(p: *const SpPrefillPlan, row: u32) u32 {
        std.debug.assert(row < p.rows);
        for (0..p.world) |r| if (row >= p.shards[r].begin and row < p.shards[r].end) return @intCast(r);
        unreachable;
    }

    /// BF16 row payload, padded to 16 bytes without converting any activation bits.
    pub fn rowBytes(cols: u32) usize {
        return std.mem.alignForward(usize, @as(usize, cols) * 2, 16);
    }

    /// Maximum per-rank BF16 All-Gather bytes sent to the other ranks.
    pub fn wireBytesAllGatherBf16(p: *const SpPrefillPlan) u64 {
        return @as(u64, p.world - 1) * p.max_shard_rows * rowBytes(p.hidden);
    }

    /// Compressed attention wo_a exchange bytes one rank sends (native BF16 compressed_dim vs full hidden).
    pub fn wireBytesWoACompressed(p: *const SpPrefillPlan) u64 {
        return if (p.world < 2) 0 else @as(u64, p.world - 1) * p.max_shard_rows * rowBytes(p.compressed_dim);
    }

    /// EP token dispatch + combine wire bytes one rank sends (native BF16 tokens for remote top_k routes).
    pub fn wireBytesEpAllToAll(p: *const SpPrefillPlan) u64 {
        if (p.world < 2 or p.top_k == 0) return 0;
        return (@as(u64, p.max_shard_rows) * p.top_k * (p.world - 1) / p.world) * (rowBytes(p.hidden) + p.hidden * 2);
    }

    /// Column-grouped Reduce-Scatter worst-rank wire bytes: FP32 partials for peers' row shards only.
    pub fn wireBytesReduceScatter(p: *const SpPrefillPlan) u64 {
        return if (p.world < 2) 0 else @as(u64, p.rows - p.shards[p.world - 1].len()) * p.hidden * 4;
    }

    /// Baseline replicated-row FP32 All-Reduce wire bytes one rank sends on TB5: (W - 1) * M * H * 4.
    pub fn wireBytesBaselineTpAllReduce(p: *const SpPrefillPlan) u64 {
        return if (p.world < 2) 0 else @as(u64, p.world - 1) * p.rows * p.hidden * 4;
    }

    /// Working-set bytes of one SLC column group on the receiving rank: W fp32 partials + bf16 output strip.
    pub fn slcWorkingSetBytes(p: *const SpPrefillPlan) usize {
        return @as(usize, p.max_shard_rows) * p.col_group_width * (@as(usize, p.world) * 4 + 2);
    }

    /// Slot byte capacity required per sender in the registered MCDMA exchange window.
    pub fn slotBytes(p: *const SpPrefillPlan) usize {
        const ag = @as(usize, p.max_shard_rows) * rowBytes(@max(p.hidden, p.compressed_dim));
        const rs = @as(usize, p.max_shard_rows) * p.col_group_width * 4;
        const a2a = @as(usize, p.max_shard_rows) * @max(p.top_k, 1) * rowBytes(p.hidden);
        return std.mem.alignForward(usize, @max(@max(ag, rs), a2a), 64);
    }

    /// Total 16384-byte aligned MCDMA registered window bytes for double-buffered SP collectives.
    pub fn windowBytes(p: *const SpPrefillPlan) usize {
        return std.mem.alignForward(usize, 2 * @as(usize, p.world) * (8 + p.slotBytes()), layout_align);
    }
};

/// Pick the largest 64-aligned column group width G <= hidden whose dout partials stay inside half of slc_bytes.
pub fn chooseColGroupWidth(shard_rows: u32, hidden: u32, world: u32, slc_bytes: usize) u32 {
    const budget = @max(slc_bytes / 2, 65536);
    const bytes_per_col = @as(usize, @max(shard_rows, 1)) * (@as(usize, @max(world, 1)) * 4 + 2);
    const clamped = @min(@min(budget / @max(bytes_per_col, 1), hidden), max_col_group);
    const aligned: u32 = @intCast((clamped / min_col_group) * min_col_group);
    return @min(hidden, @max(aligned, @min(hidden, min_col_group)));
}

fn flagWord(step: u64, len: usize) u64 {
    return ((step & 0xffff_ffff) << 32) | @as(u64, @intCast(len));
}

/// Lockstep sequence-parallel collective channel over Rdma (MCDMA Endpoint or fake Cluster).
pub const SpChannel = struct {
    ep: Rdma,
    plan: SpPrefillPlan,
    base: usize,
    slot_bytes: usize,
    step: u64 = 0,
    completed: u64 = 0,
    own: []const u8 = &.{},
    max_spins: u64 = 500_000_000,

    pub fn init(ep: Rdma, plan: SpPrefillPlan, base: usize) Error!SpChannel {
        if (ep.size() != plan.world or base % 64 != 0) return error.InvalidPlan;
        if (base + plan.windowBytes() > ep.window().len) return error.OutOfBounds;
        return .{ .ep = ep, .plan = plan, .base = base, .slot_bytes = plan.slotBytes() };
    }

    fn flagAt(ch: *const SpChannel, parity: u64, sender: u32) usize {
        return ch.base + (parity * ch.plan.world + sender) * 8;
    }

    fn slotAt(ch: *const SpChannel, parity: u64, sender: u32) usize {
        return ch.base + 2 * ch.plan.world * 8 + (parity * ch.plan.world + sender) * ch.slot_bytes;
    }

    fn postChunks(ch: *SpChannel, chunks: []const []const u8) Error!u64 {
        if (ch.completed != ch.step) return error.Outstanding;
        const me = ch.ep.rank();
        for (chunks) |c| if (c.len > ch.slot_bytes) return error.TooLarge;
        ch.step += 1;
        const parity = ch.step & 1;
        ch.own = chunks[me];
        for (0..ch.plan.world) |i| {
            const p: u32 = @intCast(i);
            if (p == me) continue;
            const flag = ch.flagAt(parity, me);
            const word = flagWord(ch.step, chunks[p].len);
            if (chunks[p].len > 0) try ch.ep.write2Signal(p, ch.slotAt(parity, me), chunks[p], &.{}, flag, word) else try ch.ep.signal(p, flag, word);
        }
        return ch.step;
    }

    fn completeStep(ch: *SpChannel, step: u64, out: [][]const u8) Error!void {
        const me = ch.ep.rank();
        const parity = step & 1;
        const win = ch.ep.window();
        for (out, 0..) |*o, i| {
            const p: u32 = @intCast(i);
            if (p == me) {
                o.* = ch.own;
                continue;
            }
            var spins: u64 = 0;
            var w = ch.ep.local(ch.flagAt(parity, p));
            while (w >> 32 != (step & 0xffff_ffff)) : (w = ch.ep.local(ch.flagAt(parity, p))) {
                spins += 1;
                if (spins > ch.max_spins) return error.PeerTimeout;
                std.atomic.spinLoopHint();
            }
            const len: usize = @intCast(w & 0xffff_ffff);
            if (len > ch.slot_bytes) return error.Stale;
            o.* = win[ch.slotAt(parity, p)..][0..len];
        }
        try ch.ep.flush();
        ch.completed = step;
    }

    /// Lossless BF16 activation All-Gather over arbitrary column width `cols` (hidden or compressed_dim).
    pub fn allGatherBf16Cols(ch: *SpChannel, cols: u32, local_bf16: []const u16, full_bf16: []u16, send_buf: []u8) Error!u64 {
        const me = ch.ep.rank();
        const h: usize = cols;
        const my_rows: usize = ch.plan.shardOf(me).len();
        const row_b = SpPrefillPlan.rowBytes(cols);
        const payload_len = my_rows * row_b;
        if (payload_len > send_buf.len or local_bf16.len < my_rows * h or full_bf16.len < @as(usize, ch.plan.rows) * h) return error.OutOfBounds;
        for (0..my_rows) |r| {
            const dst = send_buf[r * row_b ..][0..row_b];
            @memset(dst, 0);
            @memcpy(dst[0 .. h * 2], std.mem.sliceAsBytes(local_bf16[r * h ..][0..h]));
        }
        var chunks: [max_ranks][]const u8 = @splat(&.{});
        var recv: [max_ranks][]const u8 = @splat(&.{});
        for (0..ch.plan.world) |i| chunks[i] = send_buf[0..payload_len];
        try ch.completeStep(try ch.postChunks(chunks[0..ch.plan.world]), recv[0..ch.plan.world]);
        for (0..ch.plan.world) |i| {
            const sh = ch.plan.shardOf(@intCast(i));
            if (recv[i].len != sh.len() * row_b) return error.Stale;
            for (0..sh.len()) |r| {
                const src = recv[i][r * row_b ..][0..row_b];
                @memcpy(std.mem.sliceAsBytes(full_bf16[(sh.begin + r) * h ..][0..h]), src[0 .. h * 2]);
            }
        }
        return @as(u64, ch.plan.world - 1) * payload_len;
    }

    /// Lossless BF16 full-hidden activation All-Gather across all W ranks.
    pub fn allGatherBf16(ch: *SpChannel, local_bf16: []const u16, full_bf16: []u16, send_buf: []u8) Error!u64 {
        return ch.allGatherBf16Cols(ch.plan.hidden, local_bf16, full_bf16, send_buf);
    }

    /// Compressed attention wo_a All-Gather over compressed_dim (native BF16).
    pub fn allGatherWoACompressed(ch: *SpChannel, local_bf16: []const u16, full_bf16: []u16, send_buf: []u8) Error!u64 {
        return ch.allGatherBf16Cols(ch.plan.compressed_dim, local_bf16, full_bf16, send_buf);
    }

    /// Compressed attention wo_a or EP token All-to-All over the registered MCDMA window.
    pub fn allToAllTokens(ch: *SpChannel, send_to_peer: []const []const u8, recv_from_peer: [][]const u8) Error!u64 {
        const me = ch.ep.rank();
        var sent: u64 = 0;
        for (send_to_peer, 0..) |c, i| if (i != me) {
            sent += c.len;
        };
        try ch.completeStep(try ch.postChunks(send_to_peer), recv_from_peer);
        return sent;
    }

    /// Column-grouped Reduce-Scatter: scatters FP32 column strips per peer shard and folds 0..W-1 -> BF16 in SLC.
    pub fn reduceScatterColGrouped(ch: *SpChannel, partial_f32: []const f32, out_shard_bf16: []u16, pack_buf: []f32) Error!u64 {
        @setFloatMode(.strict);
        const me = ch.ep.rank();
        const w: usize = ch.plan.hidden;
        const my_rows: usize = ch.plan.shardOf(me).len();
        if (partial_f32.len < @as(usize, ch.plan.rows) * w or out_shard_bf16.len < my_rows * w) return error.OutOfBounds;
        if (pack_buf.len < @as(usize, ch.plan.rows) * ch.plan.col_group_width) return error.OutOfBounds;
        var sent_bytes: u64 = 0;
        for (0..ch.plan.col_groups) |gi| {
            const cg = ch.plan.colGroup(@intCast(gi));
            const gw: usize = cg.len();
            var chunks: [max_ranks][]const u8 = @splat(&.{});
            var recv: [max_ranks][]const u8 = @splat(&.{});
            var off: usize = 0;
            for (0..ch.plan.world) |pi| {
                const sh = ch.plan.shardOf(@intCast(pi));
                const nr: usize = sh.len();
                const slice_f32 = pack_buf[off .. off + nr * gw];
                for (0..nr) |r| @memcpy(slice_f32[r * gw ..][0..gw], partial_f32[(sh.begin + r) * w + cg.begin ..][0..gw]);
                chunks[pi] = std.mem.sliceAsBytes(slice_f32);
                if (pi != me) sent_bytes += chunks[pi].len;
                off += nr * gw;
            }
            try ch.completeStep(try ch.postChunks(chunks[0..ch.plan.world]), recv[0..ch.plan.world]);
            var fparts: [max_ranks][]const f32 = undefined;
            for (0..ch.plan.world) |pi| {
                if (recv[pi].len != my_rows * gw * 4) return error.Stale;
                fparts[pi] = @alignCast(std.mem.bytesAsSlice(f32, recv[pi]));
            }
            for (0..my_rows) |r| {
                const dst_row = out_shard_bf16[r * w + cg.begin ..][0..gw];
                for (0..gw) |c| {
                    const idx = r * gw + c;
                    var acc: f32 = fparts[0][idx];
                    for (1..ch.plan.world) |pi| acc += fparts[pi][idx];
                    dst_row[c] = toBf16(acc);
                }
            }
        }
        return sent_bytes;
    }
};

test "SpPrefillPlan shard bounds across world = 2, 3, 4, 8 with 16-row alignment" {
    for ([_]u32{ 2, 3, 4, 8 }) |world| {
        for ([_]u32{ 17, 64, 128, 512, 2048, 8192 }) |rows| {
            const p = try SpPrefillPlan.init(world, rows, 5120, 1024, 6, default_slc_bytes);
            var covered: u32 = 0;
            for (0..world) |r| {
                const sh = p.shardOf(@intCast(r));
                try std.testing.expectEqual(covered, sh.begin);
                try std.testing.expect(sh.begin <= sh.end and sh.end <= rows);
                try std.testing.expectEqual(@as(u32, 0), sh.padded_rows % row_align);
                try std.testing.expect(sh.padded_rows >= sh.len());
                if (sh.end < rows) try std.testing.expectEqual(@as(u32, 0), sh.len() % row_align);
                for (sh.begin..sh.end) |row| try std.testing.expectEqual(@as(u32, @intCast(r)), p.ownerOfRow(@intCast(row)));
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
        rankFoldBf16(const_parts, ref_out);
        rankFoldColGroups(const_parts, rows, hidden, plan.col_group_width, grp_out);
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
            outs[r] = try a.alloc(u16, plan.shardOf(@intCast(r)).len() * hidden);
            const pack = try a.alloc(f32, rows * plan.col_group_width);
            threads[r] = try std.Thread.spawn(.{}, W.run, .{ cluster, plan, @as(u32, @intCast(r)), partials[r], outs[r], pack, &errs[r] });
        }
        for (0..world) |r| threads[r].join();
        for (0..world) |r| {
            if (errs[r]) |e| return e;
            const sh = plan.shardOf(@intCast(r));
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
            const sh = plan.shardOf(@intCast(r));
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
            const sh = plan.shardOf(@intCast(r));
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
            const shard = p.shardOf(@intCast(rank));
            try std.testing.expectEqual(at, shard.begin);
            try std.testing.expectEqual(end, shard.end);
            try std.testing.expectEqual(@as(u64, shard.len()), shard.padded_rows);
            at = end;
        }
        try std.testing.expectEqual(@as(u64, rows), at);
    };
}
