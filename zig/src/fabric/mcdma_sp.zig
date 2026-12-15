//! Sequence-parallel prefill collectives over MCDMA/RDMA: BF16 All-Gather, EP/wo_a All-to-All, rank-fold RS.
const std = @import("std");
const rdma = @import("rdma.zig");
const Rdma = rdma.Rdma;
const bounds = @import("sp_bounds.zig");

pub const max_ranks: u32 = 64;
pub const row_align: u32 = 16;
pub const layout_align: usize = rdma.layout_align;
pub const default_slc_bytes: usize = 32 * 1024 * 1024;
pub const max_col_group: u32 = 4096;
pub const min_col_group: u32 = 64;

pub const Error = error{ InvalidPlan, OutOfBounds, TooLarge, Outstanding, PeerTimeout, Stale, Poisoned } || rdma.Error;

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
pub fn rankFoldBf16(parts: []const []const f32, out_bf16: []u16) Error!void {
    @setFloatMode(.strict);
    try checkParts(parts, out_bf16, out_bf16.len);
    for (0..out_bf16.len) |i| {
        var acc: f32 = parts[0][i];
        for (parts[1..]) |p| acc += p[i];
        out_bf16[i] = toBf16(acc);
    }
}

/// Column-grouped rank-fold over [rows, hidden] keeping each strip [g0..g1) SLC-resident; bit-equal to rankFoldBf16.
pub fn rankFoldColGroups(parts: []const []const f32, rows: u32, hidden: u32, group_width: u32, out_bf16: []u16) Error!void {
    @setFloatMode(.strict);
    if (rows == 0 or hidden == 0 or group_width == 0) return error.InvalidPlan;
    const total = std.math.cast(usize, @as(u64, rows) * hidden) orelse return error.TooLarge;
    try checkParts(parts, out_bf16, total);
    const w: usize = hidden;
    var c0: usize = 0;
    while (c0 < w) {
        const c1 = c0 + @min(group_width, w - c0);
        for (0..rows) |r| {
            const base = r * w;
            for (c0..c1) |c| {
                const idx = base + c;
                var acc: f32 = parts[0][idx];
                for (parts[1..]) |p| acc += p[idx];
                out_bf16[idx] = toBf16(acc);
            }
        }
        c0 = c1;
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
        try bounds.capacity(p);
        return p;
    }

    pub fn shardOf(p: *const SpPrefillPlan, rank: u32) Error!RowShard {
        if (p.world == 0 or p.world > max_ranks or rank >= p.world) return error.InvalidPlan;
        return p.shards[rank];
    }

    pub fn colGroup(p: *const SpPrefillPlan, idx: u32) Error!ColGroup {
        if (idx >= p.col_groups or p.col_group_width == 0) return error.InvalidPlan;
        const wide = @as(u64, idx) * p.col_group_width;
        if (wide >= p.hidden) return error.InvalidPlan;
        const begin: u32 = @intCast(wide);
        return .{ .begin = begin, .end = begin + @min(p.col_group_width, p.hidden - begin) };
    }

    pub fn ownerOfRow(p: *const SpPrefillPlan, row: u32) Error!u32 {
        if (p.world == 0 or p.world > max_ranks) return error.InvalidPlan;
        if (row >= p.rows) return error.OutOfBounds;
        for (0..p.world) |r| if (row >= p.shards[r].begin and row < p.shards[r].end) return @intCast(r);
        return error.InvalidPlan;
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
        return (@as(u64, p.max_shard_rows) * p.top_k * (p.world - 1) / p.world) * (rowBytes(p.hidden) + @as(usize, p.hidden) * 2);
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
    const bytes_per_col = @as(u128, @max(shard_rows, 1)) * (@as(u128, @max(world, 1)) * 4 + 2);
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
    poisoned: bool = false,

    pub fn init(ep: Rdma, plan: SpPrefillPlan, base: usize) Error!SpChannel {
        if (ep.size() != plan.world or ep.rank() >= plan.world or base % 64 != 0) return error.InvalidPlan;
        const canonical = try SpPrefillPlan.init(plan.world, plan.rows, plan.hidden, plan.compressed_dim, plan.top_k, plan.slc_bytes);
        if (!std.meta.eql(canonical, plan)) return error.InvalidPlan;
        if (plan.slotBytes() > std.math.maxInt(u32)) return error.TooLarge;
        const len = ep.window().len;
        if (base > len or plan.windowBytes() > len - base) return error.OutOfBounds;
        return .{ .ep = ep, .plan = plan, .base = base, .slot_bytes = plan.slotBytes() };
    }

    fn ready(ch: *const SpChannel) Error!void {
        if (ch.poisoned) return error.Poisoned;
        if (ch.step >= std.math.maxInt(u32)) return error.TooLarge;
        if (ch.completed != ch.step) return error.Outstanding;
    }
    fn stale(ch: *SpChannel) Error {
        ch.poisoned = true;
        return error.Stale;
    }
    fn exchange(ch: *SpChannel, chunks: []const []const u8, out: [][]const u8) Error!void {
        const before = ch.step;
        errdefer if (ch.step != before) {
            ch.poisoned = true;
            ch.ep.flush() catch {};
        };
        try ch.completeStep(try ch.postChunks(chunks), out);
    }
    // After an error, callers retain send buffers until drain succeeds; restart requires a fresh quiescent window.
    pub fn drain(ch: *SpChannel) Error!void {
        ch.poisoned = true;
        try ch.ep.flush();
        ch.own = &.{};
        ch.completed = ch.step;
    }
    fn flagAt(ch: *const SpChannel, parity: u64, sender: u32) usize {
        return ch.base + (parity * ch.plan.world + sender) * 8;
    }

    fn slotAt(ch: *const SpChannel, parity: u64, sender: u32) usize {
        return ch.base + 2 * ch.plan.world * 8 + (parity * ch.plan.world + sender) * ch.slot_bytes;
    }

    fn postChunks(ch: *SpChannel, chunks: []const []const u8) Error!u64 {
        try ch.ready();
        if (chunks.len != ch.plan.world) return error.InvalidPlan;
        if (ch.step >= std.math.maxInt(u32)) return error.TooLarge;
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
        if (out.len != ch.plan.world or step == 0 or step != ch.step or ch.completed >= step) return error.InvalidPlan;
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
                if (spins >= ch.max_spins) return error.PeerTimeout;
                spins += 1;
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
        try ch.ready();
        const me = ch.ep.rank();
        if (cols == 0 or cols > @max(ch.plan.hidden, ch.plan.compressed_dim)) return error.InvalidPlan;
        const h: usize = cols;
        const my_rows: usize = (try ch.plan.shardOf(me)).len();
        const row_b = SpPrefillPlan.rowBytes(cols);
        const payload_len = my_rows * row_b;
        if (payload_len > send_buf.len or local_bf16.len < my_rows * h or full_bf16.len < @as(usize, ch.plan.rows) * h) return error.OutOfBounds;
        if (payload_len > ch.slot_bytes) return error.TooLarge;
        try bounds.separate(send_buf[0..payload_len], std.mem.sliceAsBytes(local_bf16));
        try bounds.separate(send_buf[0..payload_len], std.mem.sliceAsBytes(full_bf16));
        try bounds.separate(send_buf[0..payload_len], ch.ep.window());
        try bounds.separate(std.mem.sliceAsBytes(full_bf16), ch.ep.window());
        try bounds.separate(std.mem.sliceAsBytes(local_bf16), ch.ep.window());
        for (0..my_rows) |r| {
            const dst = send_buf[r * row_b ..][0..row_b];
            @memset(dst, 0);
            @memcpy(dst[0 .. h * 2], std.mem.sliceAsBytes(local_bf16[r * h ..][0..h]));
        }
        var chunks: [max_ranks][]const u8 = @splat(&.{});
        var recv: [max_ranks][]const u8 = @splat(&.{});
        for (0..ch.plan.world) |i| chunks[i] = send_buf[0..payload_len];
        try ch.exchange(chunks[0..ch.plan.world], recv[0..ch.plan.world]);
        for (0..ch.plan.world) |i| if (recv[i].len != (try ch.plan.shardOf(@intCast(i))).len() * row_b) return ch.stale();
        for (0..ch.plan.world) |i| {
            const sh = (try ch.plan.shardOf(@intCast(i)));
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
        try ch.ready();
        if (send_to_peer.len != ch.plan.world or recv_from_peer.len != ch.plan.world) return error.InvalidPlan;
        for (send_to_peer) |bytes| {
            if (bytes.len > ch.slot_bytes) return error.TooLarge;
            try bounds.separate(bytes, ch.ep.window());
        }
        const me = ch.ep.rank();
        var sent: u64 = 0;
        for (send_to_peer, 0..) |c, i| if (i != me) {
            sent += c.len;
        };
        try ch.exchange(send_to_peer, recv_from_peer);
        return sent;
    }

    /// Column-grouped Reduce-Scatter: scatters FP32 column strips per peer shard and folds 0..W-1 -> BF16 in SLC.
    pub fn reduceScatterColGrouped(ch: *SpChannel, partial_f32: []const f32, out_shard_bf16: []u16, pack_buf: []f32) Error!u64 {
        try ch.ready();
        @setFloatMode(.strict);
        const me = ch.ep.rank();
        const w: usize = ch.plan.hidden;
        const my_rows: usize = (try ch.plan.shardOf(me)).len();
        if (partial_f32.len < @as(usize, ch.plan.rows) * w or out_shard_bf16.len < my_rows * w) return error.OutOfBounds;
        if (pack_buf.len < @as(usize, ch.plan.rows) * ch.plan.col_group_width) return error.OutOfBounds;
        try bounds.separate(std.mem.sliceAsBytes(pack_buf), std.mem.sliceAsBytes(partial_f32));
        try bounds.separate(std.mem.sliceAsBytes(pack_buf), std.mem.sliceAsBytes(out_shard_bf16));
        try bounds.separate(std.mem.sliceAsBytes(partial_f32), std.mem.sliceAsBytes(out_shard_bf16));
        try bounds.separate(std.mem.sliceAsBytes(pack_buf), ch.ep.window());
        try bounds.separate(std.mem.sliceAsBytes(partial_f32), ch.ep.window());
        try bounds.separate(std.mem.sliceAsBytes(out_shard_bf16), ch.ep.window());
        var sent_bytes: u64 = 0;
        for (0..ch.plan.col_groups) |gi| {
            const cg = (try ch.plan.colGroup(@intCast(gi)));
            const gw: usize = cg.len();
            var chunks: [max_ranks][]const u8 = @splat(&.{});
            var recv: [max_ranks][]const u8 = @splat(&.{});
            var off: usize = 0;
            for (0..ch.plan.world) |pi| {
                const sh = (try ch.plan.shardOf(@intCast(pi)));
                const nr: usize = sh.len();
                const slice_f32 = pack_buf[off .. off + nr * gw];
                for (0..nr) |r| @memcpy(slice_f32[r * gw ..][0..gw], partial_f32[(sh.begin + r) * w + cg.begin ..][0..gw]);
                chunks[pi] = std.mem.sliceAsBytes(slice_f32);
                if (pi != me) sent_bytes += chunks[pi].len;
                off += nr * gw;
            }
            try ch.exchange(chunks[0..ch.plan.world], recv[0..ch.plan.world]);
            var fparts: [max_ranks][]const f32 = undefined;
            for (0..ch.plan.world) |pi| {
                if (recv[pi].len != my_rows * gw * 4) return ch.stale();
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

test {
    _ = @import("mcdma_sp_test.zig");
    _ = @import("mcdma_sp_safety_test.zig");
}

fn checkParts(parts: []const []const f32, out: []u16, count: usize) Error!void {
    if (parts.len == 0 or parts.len > max_ranks or out.len < count) return error.InvalidPlan;
    for (parts) |part| {
        if (part.len < count) return error.OutOfBounds;
        try bounds.separate(std.mem.sliceAsBytes(out), std.mem.sliceAsBytes(part));
    }
}
