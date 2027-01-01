//! Nano layer order, segment metadata and prefill workspace. No allocation, kernel launches or lane policy here.
const std = @import("std");
const c = @import("config.zig");
const abi = @import("abi.zig");
const state = @import("state.zig");
const gdp_chunk = @import("nemochonk_gdp_chunk");

pub const prompt_rows = 2048;
pub const repeat_min = 16;
pub const index_budget = 32 << 20;
pub const Step = struct {
    op: enum { gdp, dsa, dense, moe },
    block: u32,
    sub: u32,
    weight_sub: u32,
    index: u32, // ordinal within op, not the sublayer number
};

/// Read the shortcut before its mixer. The FFN consumes the post-mixer read for the shared expert.
pub const Execution = struct {
    steps: [c.pattern.len]Step,
    mtp: ?struct { dsa: u32 = c.dsa_count, moe: u32 = c.moe_count } = null,

    pub fn init(cfg: *const c.Config, use_mtp: bool) !Execution {
        try c.validate(cfg);
        if (use_mtp and cfg.mtp == null) return error.MissingNemochonkMtp;
        var p: Execution = .{ .steps = undefined, .mtp = if (use_mtp) .{} else null };
        var dense: u32 = 0;
        for (cfg.blocks()) |b| {
            const m = b.mixer_sub;
            p.steps[m] = .{
                .op = if (b.mixer == .gdp) .gdp else .dsa,
                .block = b.block_idx,
                .sub = m,
                .weight_sub = m,
                .index = if (b.mixer == .gdp) b.gdp_idx else b.dsa_idx,
            };
            if (b.ffn == .none) continue;
            p.steps[m + 1] = .{
                .op = if (b.ffn == .dense) .dense else .moe,
                .block = b.block_idx,
                .sub = m + 1,
                .weight_sub = b.ffn_sub,
                .index = if (b.ffn == .dense) dense else b.moe_idx,
            };
            if (b.ffn == .dense) dense += 1;
        }
        return p;
    }
};

pub fn promptChunk(context: u32, limit: u32) !u32 {
    try c.capacity(context, 1);
    return @min(context, if (limit == 0) prompt_rows else @min(prompt_rows, limit));
}

fn prefixEnd(end: u32) u32 {
    return if (end >= repeat_min) end - 1 else end;
}

/// Snapshots do not encode prior batch widths. Reuse only full chunks or the same final partial chunk.
pub fn snapshotBoundary(at: u32, end: u32, chunk: u32) bool {
    const last = prefixEnd(end);
    return at != 0 and chunk != 0 and at <= last and (at == last or at % chunk == 0);
}

/// Request cuts are mandatory. Optional cache marks observe completed batches without changing their widths.
pub const Prefill = struct {
    at: u32,
    end: u32,
    limit: u32,
    cuts: []const u32,
    marks: []const u32,
    kept: u32,

    pub const Inputs = struct {
        target_ids: []const u32,
        mtp_ids: []const u32,
        bridge: ?abi.DsaRow, // first pair h_last with target_ids[0] here if a restored prefix lacks this MTP row
    };

    pub const Part = struct {
        start: u32,
        rows: u32,
        chunked: bool,
        is_final: bool,

        /// A null MTP cursor disables the head. Otherwise each target hidden row pairs with the next token.
        pub fn inputs(
            p: Part,
            prompt: []const u32,
            slot: u32,
            mtp_pos: ?u32,
            mrows: []abi.DsaRow,
        ) !Inputs {
            if (slot >= c.max_streams or p.rows == 0 or p.rows > prompt_rows or p.start > c.max_context - p.rows)
                return error.NemochonkPrefillBounds;
            var bridge: ?abi.DsaRow = null;
            var n: u32 = 0;
            if (mtp_pos) |pos| {
                if (pos > p.start or p.start - pos > 1) return error.NemochonkPrefillBounds;
                if (pos < p.start) bridge = .{ .slot = slot, .pos = pos };
                n = p.rows - @as(u32, @intFromBool(p.is_final));
            }
            const end = p.start + p.rows;
            const need = end + @as(u32, @intFromBool(n == p.rows));
            if (need > prompt.len or n > mrows.len) return error.NemochonkPrefillBounds;
            for (prompt[p.start..need]) |id| if (id >= c.vocab) return error.NemochonkTokenOutOfRange;
            for (mrows[0..n], 0..) |*row, i| row.* = .{ .slot = slot, .pos = p.start + @as(u32, @intCast(i)) };
            return .{
                .target_ids = prompt[p.start..end],
                .mtp_ids = prompt[p.start + 1 ..][0..n],
                .bridge = bridge,
            };
        }
    };

    pub fn init(start: u32, end: u32, context: u32, limit: u32, cuts: []const u32, kept: u32) !Prefill {
        return withMarks(start, end, context, limit, cuts, &.{}, kept);
    }

    pub fn withMarks(
        start: u32,
        end: u32,
        context: u32,
        limit: u32,
        cuts: []const u32,
        marks: []const u32,
        kept: u32,
    ) !Prefill {
        if (start > end or end > context) return error.ContextFull;
        if (kept > abi.log_rows or kept > start) return error.InvalidRound;
        for ([_][]const u32{ cuts, marks }) |set| {
            if (!std.sort.isSorted(u32, set, {}, std.sort.asc(u32))) return error.InvalidRound;
        }
        return .{
            .at = start,
            .end = end,
            .limit = try promptChunk(context, limit),
            .cuts = cuts,
            .marks = marks,
            .kept = kept,
        };
    }

    pub fn atMark(p: *const Prefill) bool {
        return p.marks.len != 0 and p.marks[0] == p.at;
    }

    pub fn next(p: *Prefill) ?Part {
        if (p.at == p.end) return null;
        const last = prefixEnd(p.end);
        var stop = if (p.at < last) last else p.end;
        while (p.cuts.len != 0 and p.cuts[0] <= p.at) p.cuts = p.cuts[1..];
        if (p.cuts.len != 0) stop = @min(stop, p.cuts[0]);
        const n = @min(p.limit, stop - p.at);
        const part: Part = .{
            .start = p.at,
            .rows = n,
            .chunked = gdp_chunk.eligible(p.kept == 0, n),
            .is_final = p.at + n == p.end,
        };
        p.at += n;
        while (p.marks.len != 0 and p.marks[0] < p.at) p.marks = p.marks[1..];
        p.kept = 0;
        return part;
    }
};

pub const GdpChunk = struct { args: abi.GdpChunkArgs, total_bytes: u64 };

pub fn gdpChunkArgs(rows: u32, slot: u32) !GdpChunk {
    if (!gdp_chunk.eligible(true, rows) or rows > prompt_rows or slot >= c.max_streams) return error.InvalidRound;
    const nc = (rows + 20) / 21;
    const tiles = @as(u64, nc) * 24;
    var cur: state.Cursor = .{};
    const args: abi.GdpChunkArgs = .{
        .rows = rows,
        .nc = nc,
        .slot = slot,
        .off_q = cur.take(tiles * 32 * 128 * 2).off,
        .off_k = cur.take(tiles * 64 * 128 * 2).off,
        .off_v = cur.take(tiles * 64 * 64 * 2).off,
        .off_w = cur.take(tiles * 64 * 128 * 2).off,
        .off_u = cur.take(tiles * 64 * 64 * 2).off,
        .off_kdt = cur.take(tiles * 128 * 64 * 2).off,
        .off_m = cur.take(tiles * 32 * 64 * 2).off,
        .off_lg = cur.take(tiles * 64 * 4).off,
        .off_bt = cur.take(tiles * 64 * 4).off,
        .off_gend = cur.take(tiles * 4).off,
    };
    return .{ .args = args, .total_bytes = cur.bytes };
}

/// Keep score matrices bounded even at the full native context. Full batches use multiples of 64 when possible.
pub fn scoreRows(slot_keys: u32, rows: u32) !u32 {
    try c.capacity(slot_keys, 1);
    if (rows == 0 or rows > prompt_rows) return error.InvalidRound;
    const fit: u32 = @intCast(index_budget / (@as(u64, slot_keys) * 4));
    return @min(rows, if (fit >= 64) std.mem.alignBackward(u32, fit, 64) else fit);
}

pub const Dsa = struct {
    args: abi.DsaArgs,
    active_keys: u32,
    kernel: enum { direct, prefill, split },
    score_rows: u32,

    pub fn batches(d: Dsa) ScoreBatches {
        return .{ .args = d.args, .limit = d.score_rows, .active_keys = d.active_keys };
    }
};

pub const ScoreBatches = struct {
    args: abi.DsaArgs,
    limit: u32,
    active_keys: u32,
    first: u32 = 0,

    pub fn nextIndex(b: *ScoreBatches) !?abi.Index {
        return try abi.Index.init(b.next() orelse return null, b.active_keys);
    }

    pub fn next(b: *ScoreBatches) ?abi.DsaArgs {
        if (b.args.use_sparse == 0 or b.first >= b.args.rows) return null;
        var part = b.args;
        part.row_base = b.first;
        part.rows = @min(b.limit, b.args.rows - b.first);
        b.first += part.rows;
        return part;
    }
};

/// Compact accepted tree rows in the slot's KV and index planes before any subsequent writes to that slot.
pub fn compact(layout: *const state.Layout, slot: u32, s: state.StreamState) !abi.Compact {
    if (slot >= layout.streams) return error.BadCacheRange;
    if (s.kept == 0) return error.InvalidPath;
    try s.checkReplay(layout.max_context);
    return .{
        .slot = slot,
        .slot_keys = layout.slot_keys,
        .base = s.pos - s.kept,
        .kept = s.kept,
        .keep_path = s.keep_path,
    };
}

pub const Segment = struct { slot: u32, rows: u32, commit: bool = true };
pub const Round = struct {
    rows: u32,
    nseg: u32,
    active_keys: u32,
    chunk: ?GdpChunk,

    pub fn dsa(r: Round, slot_keys: u32, allow_prefill: bool) !Dsa {
        if (r.active_keys > slot_keys) return error.ContextFull;
        const prefill = allow_prefill and r.rows >= 17;
        const split = !prefill and r.rows <= 32;
        return .{
            .active_keys = r.active_keys,
            .args = .{
                .rows = r.rows,
                .slot_keys = slot_keys,
                .use_sparse = @intFromBool(r.active_keys > c.index_topk),
                .splits = if (split) abi.max_splits else 1,
            },
            .kernel = if (prefill) .prefill else if (split) .split else .direct,
            .score_rows = try scoreRows(slot_keys, r.rows),
        };
    }
};

/// Validate the entire round before writing to the caller's staging buffers. One segment owns each active slot.
pub fn round(
    streams: []const state.StreamState,
    context: u32,
    segs: []const Segment,
    gs: []abi.GdpSeg,
    mr: []abi.DsaRow,
) !Round {
    if (streams.len > c.max_streams or segs.len == 0 or segs.len > gs.len) return error.InvalidRound;
    try c.capacity(context, @intCast(streams.len));
    var total: u32 = 0;
    var active: u32 = 0;
    var seen: [c.max_streams]bool = @splat(false);
    for (segs) |seg| {
        if (seg.slot >= streams.len or seen[seg.slot] or seg.rows == 0 or seg.rows > prompt_rows - total)
            return error.InvalidRound;
        seen[seg.slot] = true;
        const st = streams[seg.slot];
        if (!seg.commit and seg.rows > abi.log_rows) return error.WindowTooLarge;
        if (st.pos > context or seg.rows > context - st.pos) return error.ContextFull;
        try st.checkReplay(context);
        total += seg.rows;
        active = @max(active, st.pos + seg.rows);
    }
    if (total > mr.len) return error.InvalidRound;
    var first: u32 = 0;
    for (segs, 0..) |seg, i| {
        const st = streams[seg.slot];
        gs[i] = .{
            .first = first,
            .rows = seg.rows,
            .kept = st.kept,
            .flags = if (seg.commit) abi.seg_commit else 0,
            .slot = seg.slot,
            .keep_path = st.keep_path,
        };
        for (0..seg.rows) |j| mr[first + j] = .{ .slot = seg.slot, .pos = st.pos + @as(u32, @intCast(j)) };
        first += seg.rows;
    }
    const one = segs.len == 1 and segs[0].commit and gs[0].kept == 0;
    return .{
        .rows = total,
        .nseg = @intCast(segs.len),
        .active_keys = active,
        .chunk = if (gdp_chunk.eligible(one, total)) try gdpChunkArgs(total, segs[0].slot) else null,
    };
}

/// An off-chain child reloads its parent. Only parents with such children need a saved recurrent state.
pub fn treeRound(
    streams: []const state.StreamState,
    context: u32,
    slot: u32,
    parents: []const i32,
    gs: *abi.GdpSeg,
    mr: []abi.DsaRow,
) !Round {
    if (parents.len == 0 or parents.len > abi.log_rows or parents[0] != -1) return error.InvalidTree;
    var ancestors: [abi.log_rows]u32 = @splat(1);
    var save: [abi.log_rows]bool = @splat(false);
    var links: u64 = 0;
    for (parents[1..], 1..) |parent, i| {
        if (parent < 0 or parent >= i) return error.InvalidTree;
        const p: u32 = @intCast(parent);
        links |= @as(u64, p) << @intCast(i * 4);
        ancestors[i] = ancestors[p] | (@as(u32, 1) << @intCast(i));
        if (p + 1 != i) save[p] = true;
    }
    const seg: Segment = .{ .slot = slot, .rows = @intCast(parents.len), .commit = false };
    const r = try round(streams, context, &.{seg}, gs[0..1], mr);
    gs.flags = abi.seg_tree;
    gs.parent_nibbles = links;
    var next: u64 = 0;
    for (0..parents.len) |i| {
        if (save[i]) {
            const shift: u6 = @intCast(i * 4);
            gs.save_nibbles &= ~(@as(u64, 15) << shift);
            gs.save_nibbles |= next << shift;
            next += 1;
        }
        mr[i].anc_mask = ancestors[i];
        mr[i].base_pos = streams[slot].pos;
    }
    return r;
}

test "accepted tree compaction keeps the absolute cache origin, page stride and 64-bit path" {
    const l = try state.Layout.paged(47, true, 2, 16);
    var s: state.StreamState = .{ .pos = 30 };
    try std.testing.expectError(error.InvalidPath, compact(&l, 1, s));
    try s.accept(&.{ 0, 2, 4, 5, 6, 9, 10, 11, 12, 14, 15 }, 16, 47);
    const args = try compact(&l, 1, s);
    try std.testing.expectEqual(30, args.base);
    try std.testing.expectEqual(1, args.slot);
    try std.testing.expectEqual(48, args.slot_keys);
    try std.testing.expectEqual(11, args.kept);
    try std.testing.expectEqual(0xfecba965420, args.keep_path);
    const packed_args = try args.pack(1 << 42, 1 << 43);
    try std.testing.expectEqualSlices(u16, &.{ 0, 8, 16, 20, 24, 28, 32, 40 }, packed_args.offsets[0..packed_args.count]);
    try std.testing.expectEqual(args.keep_path, std.mem.readInt(u64, packed_args.storage[32..40], .little));
    try std.testing.expectError(error.BadCacheRange, compact(&l, 2, s));
    s.keep_path = 0;
    try std.testing.expectError(error.InvalidPath, compact(&l, 0, s));
    s = .{ .pos = 45, .kept = 2, .keep_path = 0x40 };
    try std.testing.expectError(error.InvalidPath, compact(&l, 0, s));
}

test "execution maps 72 slots to 40 blocks, with shortcut experts under the preceding mixer" {
    var cfg = try c.testConfig();
    const p = try Execution.init(&cfg, true);
    var n: [4]u32 = @splat(0);
    for (p.steps, c.pattern, 0..) |step, kind, i| {
        try std.testing.expectEqual(i, step.sub);
        try std.testing.expectEqual(i - @as(usize, @intFromBool(kind == 'E')), step.weight_sub);
        try std.testing.expectEqual(kind, "M*-E"[@backingInt(step.op)]);
        try std.testing.expectEqual(n[@backingInt(step.op)], step.index);
        n[@backingInt(step.op)] += 1;
    }
    try std.testing.expectEqualSlices(u32, &.{ 32, 8, 4, 28 }, &n);
    try std.testing.expectEqual(8, p.mtp.?.dsa);
    try std.testing.expectEqual(28, p.mtp.?.moe);
    try std.testing.expect((try Execution.init(&cfg, false)).mtp == null);
    cfg.blocks_buf[3].ffn_sub += 1;
    try std.testing.expectError(error.UnsupportedNemochonkSchedule, Execution.init(&cfg, false));
}

test "one speculative tree packs only branch saves and exposes exact DSA ancestry" {
    const streams = [_]state.StreamState{.{ .pos = 8 }};
    var gs: abi.GdpSeg = undefined;
    var mr: [6]abi.DsaRow = undefined;
    const r = try treeRound(&streams, 16, 0, &.{ -1, 0, 0, 2, 1, 4 }, &gs, &mr);
    try std.testing.expect(r.chunk == null);
    try std.testing.expectEqual(abi.seg_tree, gs.flags);
    try std.testing.expectEqual(0x412000, gs.parent_nibbles);
    try std.testing.expectEqual(0xffffffffffffff10, gs.save_nibbles);
    try std.testing.expectEqual(0b110011, mr[5].anc_mask);
    try std.testing.expectEqual(8, mr[5].base_pos);
    try std.testing.expectEqual(13, mr[5].pos);
    for ([_][]const i32{ &.{}, &.{0}, &.{ -1, -1 }, &.{ -1, 1 } }) |bad| {
        try std.testing.expectError(error.InvalidTree, treeRound(&streams, 16, 0, bad, &gs, &mr));
    }
}

test "MTP prefill bridges a restored prefix, reads one token ahead and observes marks at cuts" {
    const tokens = [_]u32{ 7, 8, 9, 10, 11, 12, 13, 14 };
    var p = try Prefill.withMarks(1, tokens.len, 32, 0, &.{ 0, 3, 5, 7 }, &.{ 2, 3, 5, 8 }, 0);
    var mr: [3]abi.DsaRow = undefined;
    const a = p.next().?;
    try std.testing.expect(p.atMark());
    const x = try a.inputs(&tokens, 2, 0, &mr);
    try std.testing.expectEqual(0, x.bridge.?.pos);
    try std.testing.expectEqual(2, x.bridge.?.slot);
    try std.testing.expectEqualSlices(u32, &.{ 8, 9 }, x.target_ids);
    try std.testing.expectEqualSlices(u32, &.{ 9, 10 }, x.mtp_ids);
    try std.testing.expectEqual(1, mr[0].pos);
    try std.testing.expectEqual(2, mr[1].pos);
    try std.testing.expectError(error.NemochonkPrefillBounds, a.inputs(tokens[0..3], 2, 0, &mr));
    try std.testing.expectError(error.NemochonkPrefillBounds, a.inputs(&tokens, 2, 0, mr[0..1]));
    try std.testing.expectError(error.NemochonkPrefillBounds, a.inputs(&tokens, 2, 2, &mr));
    const b = p.next().?;
    try std.testing.expect(p.atMark());
    try std.testing.expectEqual(3, b.start);
    const y = try b.inputs(&tokens, 1, 3, &mr);
    try std.testing.expect(y.bridge == null);
    try std.testing.expectEqualSlices(u32, &.{ 11, 12 }, y.mtp_ids);
    try std.testing.expectEqual(5, p.next().?.start);
    try std.testing.expect(!p.atMark());
    const last = p.next().?;
    try std.testing.expect(last.is_final and p.next() == null);
    const z = try last.inputs(&tokens, 1, 7, &mr);
    try std.testing.expectEqualSlices(u32, &.{14}, z.target_ids);
    try std.testing.expectEqual(0, z.mtp_ids.len);
    var full = try Prefill.init(0, 8, 8, 0, &.{}, 0);
    const only = full.next().?;
    var rows: [8]abi.DsaRow = undefined;
    try std.testing.expectEqualSlices(u32, tokens[1..], (try only.inputs(&tokens, 0, 0, &rows)).mtp_ids);
    const bare = try only.inputs(&tokens, 0, null, &.{});
    try std.testing.expect(bare.bridge == null and bare.mtp_ids.len == 0);
    var invalid = tokens;
    invalid[3] = c.vocab;
    try std.testing.expectError(error.NemochonkTokenOutOfRange, a.inputs(&invalid, 2, 0, &mr));
    try std.testing.expectEqual(2, (try a.inputs(&invalid, 2, null, &.{})).target_ids.len);
    try std.testing.expectError(error.InvalidRound, Prefill.withMarks(0, 8, 8, 0, &.{}, &.{ 7, 4 }, 0));
}

test "a repeated raw prompt and a cold pass score the same final row after the same batches" {
    for ([_]u32{ 16, 64, 2048, 2049, 4096 }) |end| {
        var cold = try Prefill.init(0, end, end, 0, &.{}, 0);
        var repeat = try Prefill.withMarks(0, end, end, 0, &.{}, &.{end - 1}, 0);
        var restored = try Prefill.init(end - 1, end, end, 0, &.{}, 0);
        while (cold.next()) |part| {
            try std.testing.expectEqualDeep(part, repeat.next().?);
            try std.testing.expectEqual(repeat.at == end - 1, repeat.atMark());
            if (part.is_final) try std.testing.expectEqualDeep(part, restored.next().?);
        }
        try std.testing.expect(repeat.next() == null and restored.next() == null);
    }
    var short = try Prefill.init(0, 15, 15, 0, &.{}, 0);
    try std.testing.expectEqual(15, short.next().?.rows);
}

test "prompt cuts, tails and kept rows follow single-commit GDP eligibility" {
    var it = try Prefill.init(10, 4200, 8192, 0, &.{ 5, 10, 42, 4170 }, 2);
    const sizes = [_]u32{ 32, 2048, 2048, 32, 29, 1 };
    var at: u32 = 10;
    for (sizes, 0..) |r, i| {
        const part = it.next().?;
        try std.testing.expectEqual(at, part.start);
        try std.testing.expectEqual(r, part.rows);
        try std.testing.expectEqual(i != 0 and r >= 32, part.chunked);
        at += r;
    }
    try std.testing.expect(it.next() == null);
    try std.testing.expectError(error.ContextFull, Prefill.init(0, 9, 8, 0, &.{}, 0));
    try std.testing.expectError(error.InvalidRound, Prefill.init(0, 20, 32, 0, &.{ 15, 3 }, 0));
    var narrow = try Prefill.init(0, 63, 128, 31, &.{}, 0);
    try std.testing.expect(!narrow.next().?.chunked);
    try std.testing.expectEqual(31, narrow.next().?.rows);
    try std.testing.expectEqual(1, narrow.next().?.rows);
}

test "GDP WY planes follow CUDA geometry with 21 live tokens and 64 Householder steps" {
    for ([_]u32{ 32, 42, 43, 2048 }, [_]u32{ 2, 2, 3, 98 }, [_]u64{ 3760384, 3760384, 5640704, 184255744 }) |r, nc, n| {
        const ch = try gdpChunkArgs(r, 7);
        try std.testing.expectEqual(nc, ch.args.nc);
        try std.testing.expectEqual(7, ch.args.slot);
        try std.testing.expectEqual(n, ch.total_bytes);
    }
    const a = (try gdpChunkArgs(32, 0)).args;
    try std.testing.expectEqualSlices(u64, &.{
        0, 393216, 1179648, 1572864, 2359296, 2752512, 3538944, 3735552, 3747840, 3760128,
    }, &.{ a.off_q, a.off_k, a.off_v, a.off_w, a.off_u, a.off_kdt, a.off_m, a.off_lg, a.off_bt, a.off_gend });
    try std.testing.expectError(error.InvalidRound, gdpChunkArgs(31, 0));
}

test "round geometry isolates stream segments, replay and sparse index batches" {
    const states = [_]state.StreamState{ .{ .pos = 2047 }, .{ .pos = 10, .kept = 2, .keep_path = 0x20 } };
    var gs: [2]abi.GdpSeg = undefined;
    var mr: [64]abi.DsaRow = undefined;
    const batch = try round(&states, 4096, &.{
        .{ .slot = 0, .rows = 32 }, .{ .slot = 1, .rows = 4, .commit = false },
    }, &gs, &mr);
    try std.testing.expect(batch.chunk == null);
    try std.testing.expectEqual(32, gs[1].first);
    try std.testing.expectEqual(0x20, gs[1].keep_path);
    try std.testing.expectEqual(2078, mr[31].pos);
    try std.testing.expectEqual(1, mr[32].slot);
    try std.testing.expectEqual(10, mr[32].pos);
    const d = try batch.dsa(c.max_context, true);
    try std.testing.expectEqual(1, d.args.use_sparse);
    try std.testing.expectEqual(.prefill, d.kernel);
    var scores = d.batches();
    for ([_]u32{ 8, 8, 8, 8, 4 }, 0..) |rows, i| {
        const a = scores.next().?;
        try std.testing.expectEqual(rows, a.rows);
        try std.testing.expectEqual(i * 8, a.row_base);
    }
    try std.testing.expect(scores.next() == null);
    var select = d.batches();
    var batches: usize = 0;
    while (try select.nextIndex()) |it| {
        try std.testing.expectEqual(2079, it.active);
        try std.testing.expectEqual(batches * 8, it.args.row_base);
        batches += 1;
    }
    try std.testing.expectEqual(5, batches);
    const solo = try round(&states, 4096, &.{.{ .slot = 0, .rows = 32 }}, &gs, &mr);
    try std.testing.expect(solo.chunk != null);
    const short = try round(&states, 4096, &.{.{ .slot = 0, .rows = 1 }}, &gs, &mr);
    try std.testing.expectEqual(0, (try short.dsa(4096, true)).args.use_sparse);
    var empty = (try short.dsa(4096, true)).batches();
    try std.testing.expect(try empty.nextIndex() == null);
    try std.testing.expectEqual(16, (try short.dsa(4096, true)).args.splits);
    try std.testing.expectError(error.ContextFull, round(&states, 2048, &.{.{ .slot = 0, .rows = 2 }}, &gs, &mr));
    try std.testing.expectError(error.InvalidRound, round(&states, 4096, &.{
        .{ .slot = 0, .rows = 1 }, .{ .slot = 0, .rows = 1 },
    }, &gs, &mr));
    try std.testing.expectError(error.WindowTooLarge, round(&states, 4096, &.{
        .{ .slot = 0, .rows = 17, .commit = false },
    }, &gs, &mr));
}
