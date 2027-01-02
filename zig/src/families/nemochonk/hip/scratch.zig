//! Stable per-round scratch addresses, shared by all lanes in one launch and reused after its stream completes.
const std = @import("std");
const hip = @import("hip");
const c = @import("config.zig");
const abi = @import("abi.zig");
const plan = @import("plan.zig");
const state = @import("state.zig");
const Span = state.Span;

/// R token rows, P = R * 10 routed pairs. Spans are offsets in a single 256-byte-aligned slab.
pub const Planes = struct {
    ids: Span,
    gseg: Span,
    mrows: Span,
    streams: Span,
    x_mixer: Span,
    x_shortcut: Span,
    x_ffn: Span,
    m_out: Span,
    f_out: Span,
    s_out: Span,
    h_final: Span,
    qkvg: Span,
    gdp_u: Span,
    gdp_y: Span,
    gdp_work: Span,
    dsa_qkv: Span,
    dsa_y: Span,
    ix_qn: Span,
    ix_q: Span,
    ix_w: Span,
    ix_scores: Span,
    ix_topk_scr: Span,
    topk_idx: Span,
    dsa_partial: Span,
    dense_act: Span,
    rlogits: Span,
    tids: Span,
    tw: Span,
    offsets: Span,
    tiles: Span,
    n_tiles: Span,
    where: Span,
    x_sorted: Span,
    lat_in: Span,
    xp_act: Span,
    xp_out: Span,
    lat_norm: Span,
    sh_act: Span,
    logits: Span,
    argmax_part: Span,
    tokens: Span,
};

/// The optional head shares the main DSA and MoE workspaces, but not its hidden rows or verification metadata.
pub const Mtp = struct {
    sync_ids: Span,
    cat: Span,
    residual: Span,
    h_out: Span,
    h_b: Span,
    h_pool: Span,
    h_in: Span,
    mrows: Span,
    top4: Span,
    draft_ids: Span,
};

pub const Layout = struct {
    rows: u32,
    slot_keys: u32,
    score_rows: u32,
    logits_rows: u32,
    tile_capacity: u32,
    planes: Planes,
    mtp: ?Mtp,
    total_bytes: u64,

    pub fn init(slot_keys: u32, rows: u32, use_mtp: bool) !Layout {
        const batch = try plan.scoreRows(slot_keys, rows);
        const r: u64 = rows;
        const p = r * c.topk;
        const tiles = abi.tileCapacity(rows);
        const logits: u64 = @min(r, abi.log_rows);
        const width = c.hidden * 2;
        const hidden = r * width;
        const wy = if (rows >= 32) (try plan.gdpChunkArgs(rows, 0)).total_bytes else 0;
        var cur: state.Cursor = .{};
        const planes: Planes = .{
            .ids = cur.take(r * 4),
            .gseg = cur.take(c.max_streams * @sizeOf(abi.GdpSeg)),
            .mrows = cur.take(r * @sizeOf(abi.DsaRow)),
            .streams = cur.take(3 * hidden),
            .x_mixer = cur.take(hidden),
            .x_shortcut = cur.take(hidden),
            .x_ffn = cur.take(hidden),
            .m_out = cur.take(hidden),
            .f_out = cur.take(hidden),
            .s_out = cur.take(hidden),
            .h_final = cur.take(hidden),
            .qkvg = cur.take(r * abi.gdp_stride * 2),
            .gdp_u = cur.take(r * 1536 * 4),
            .gdp_y = cur.take(r * 1536 * 2),
            .gdp_work = cur.take(@max(state.tree_bytes, wy)),
            .dsa_qkv = cur.take(r * abi.dsa_stride * 2),
            .dsa_y = cur.take(r * 4096 * 2),
            .ix_qn = cur.take(hidden),
            .ix_q = cur.take(r * 4 * 128 * 2),
            .ix_w = cur.take(r * 4 * 2),
            .ix_scores = cur.take(@as(u64, batch) * slot_keys * 4),
            .ix_topk_scr = cur.take(@as(u64, batch) * abi.topk_scratch),
            .topk_idx = cur.take(r * c.index_topk * 4),
            .dsa_partial = cur.take(@as(u64, @min(r, 32)) * 16 * abi.max_splits * 258 * 4),
            .dense_act = cur.take(r * 12288 * 2),
            .rlogits = cur.take(r * c.experts * 4),
            .tids = cur.take(p * 4),
            .tw = cur.take(p * 4),
            .offsets = cur.take((c.experts + 1) * 4),
            .tiles = cur.take(tiles * @sizeOf(abi.XpTile)),
            .n_tiles = cur.take(4),
            .where = cur.take(p * 4),
            .x_sorted = cur.take(p * c.latent * 2),
            .lat_in = cur.take(r * c.latent * 2),
            .xp_act = cur.take(p * c.intermediate * 2),
            .xp_out = cur.take(p * c.latent * 2),
            .lat_norm = cur.take(r * c.latent * 2),
            .sh_act = cur.take(r * c.intermediate * 2),
            .logits = cur.take(logits * c.vocab * 4),
            .argmax_part = cur.take(logits * 2048 * 8),
            .tokens = cur.take(r * 4),
        };
        const mtp: ?Mtp = if (use_mtp) .{
            .sync_ids = cur.take(r * 4),
            .cat = cur.take(2 * hidden),
            .residual = cur.take(hidden),
            .h_out = cur.take(hidden),
            .h_b = cur.take(width),
            .h_pool = cur.take(abi.log_rows * width),
            .h_in = cur.take(abi.log_rows * width),
            .mrows = cur.take((r + 8) * @sizeOf(abi.DsaRow)),
            .top4 = cur.take(abi.log_rows * 4 * (4 + 4)),
            .draft_ids = cur.take(c.draft_vocab * @sizeOf(u32)),
        } else null;
        return .{
            .rows = rows,
            .slot_keys = slot_keys,
            .score_rows = batch,
            .logits_rows = @intCast(logits),
            .tile_capacity = tiles,
            .planes = planes,
            .mtp = mtp,
            .total_bytes = cur.bytes,
        };
    }

    /// Validate the admitted workspace before writing any round metadata or launching a projection.
    pub fn checkRound(l: *const Layout, r: plan.Round, logits: u32) !void {
        if (r.rows == 0 or r.rows > l.rows or r.nseg == 0 or r.nseg > c.max_streams or r.active_keys == 0 or
            r.active_keys > l.slot_keys or logits > @min(r.rows, l.logits_rows)) return error.InvalidRound;
        if (r.chunk) |ch| {
            if (r.nseg != 1 or ch.args.rows != r.rows or ch.total_bytes > l.planes.gdp_work.len)
                return error.InvalidRound;
        }
    }
};

pub const Scratch = struct {
    layout: Layout,
    storage: state.Storage,
    base: u64,

    pub fn init(r: *const hip.Runtime, layout: Layout, kind: state.Storage.Kind) !Scratch {
        var storage = try state.Storage.alloc(r, layout.total_bytes, kind);
        errdefer storage.deinit();
        return .{ .layout = layout, .storage = storage, .base = try storage.base() };
    }

    pub fn deinit(s: *Scratch) void {
        s.storage.deinit();
        s.* = undefined;
    }

    pub fn ref(s: *const Scratch, comptime name: std.meta.FieldEnum(Planes)) !u64 {
        return @field(s.layout.planes, @tagName(name)).address(s.base);
    }

    pub fn mtpRef(s: *const Scratch, comptime name: std.meta.FieldEnum(Mtp)) !u64 {
        const m = s.layout.mtp orelse return error.MissingNemochonkMtp;
        return @field(m, @tagName(name)).address(s.base);
    }

    /// Query and output refs keep their full row origin. Only the score and striped work planes restart at zero.
    pub fn indexRefs(s: *const Scratch, cache: abi.DsaState, a: abi.DsaArgs, mrows: u64) !abi.Index.Refs {
        const l = &s.layout;
        if (mrows == 0 or a.rows == 0 or a.rows > l.score_rows or a.row_base > l.rows - a.rows or a.topk != c.index_topk or
            a.slot_keys != cache.slot_keys or a.slot_keys != l.slot_keys or a.has_ix != abi.ix_bf16) return error.InvalidSelection;
        return .{
            .q_ix = try s.ref(.ix_q),
            .w_ix = try s.ref(.ix_w),
            .ix = cache.ix,
            .mrows = mrows,
            .scores = try s.ref(.ix_scores),
            .idx = try s.ref(.topk_idx),
            .scratch = try s.ref(.ix_topk_scr),
        };
    }
};

pub const Budget = struct { state_bytes: u64, scratch_bytes: u64, total_bytes: u64 };

/// The allocation budget for one linear cache and one shared round. It excludes weights and optional snapshots.
pub fn budget(context: u32, use_mtp: bool, streams: u32, rows: u32) !Budget {
    const caches = try state.bytesForContext(context, use_mtp, streams);
    const scratch = try Layout.init(context, rows, use_mtp);
    return .{ .state_bytes = caches, .scratch_bytes = scratch.total_bytes, .total_bytes = caches + scratch.total_bytes };
}

test "scratch binds selected device aliases and rejects oversized rounds and out-of-plane sub-batches" {
    const r = @import("mock.zig").runtime();
    const cache = try state.Layout.paged(32765, true, 2, 128);
    const slot = try cache.dsaState(8, 1 << 40);
    try std.testing.expectEqual((1 << 40) + cache.mtp_dsa.?.ix.off, slot.ix);
    try std.testing.expectEqual(32768, slot.slot_keys);
    const work = try Layout.init(cache.slot_keys, 32, true);
    for ([_]state.Storage.Kind{ .device, .mapped }) |kind| {
        var s = try Scratch.init(&r, work, kind);
        defer s.deinit();
        const rd: plan.Round = .{ .rows = 32, .active_keys = 10000, .nseg = 1, .chunk = try plan.gdpChunkArgs(32, 0) };
        try s.layout.checkRound(rd, 1);
        try std.testing.expectError(error.InvalidRound, s.layout.checkRound(rd, 17));
        var too_many = rd;
        too_many.rows = 33;
        try std.testing.expectError(error.InvalidRound, s.layout.checkRound(too_many, 1));
        try std.testing.expectEqual(s.base + work.planes.gdp_work.off, try s.ref(.gdp_work));
        try std.testing.expectEqual(s.base + work.mtp.?.h_pool.off, try s.mtpRef(.h_pool));
        var da = (try rd.dsa(slot.slot_keys, true)).args;
        const mrows = try s.mtpRef(.mrows);
        const refs = try s.indexRefs(slot, da, mrows);
        try std.testing.expectEqual(mrows, refs.mrows);
        try std.testing.expectEqual(slot.ix, refs.ix);
        try std.testing.expectEqual(s.base + work.planes.topk_idx.off, refs.idx);
        da.has_ix = 1;
        try std.testing.expectError(error.InvalidSelection, s.indexRefs(slot, da, mrows));
        da.has_ix = abi.ix_bf16;
        da.row_base = 1;
        try std.testing.expectError(error.InvalidSelection, s.indexRefs(slot, da, mrows));
        da.rows = 31;
        da.slot_keys = 32765;
        try std.testing.expectError(error.InvalidSelection, s.indexRefs(slot, da, mrows));
    }
    var no_mtp = try Scratch.init(&r, try Layout.init(1024, 1, false), .device);
    defer no_mtp.deinit();
    try std.testing.expectError(error.MissingNemochonkMtp, no_mtp.mtpRef(.cat));
}

test "scratch fits full prompt tiles and bounds index scores at every supported context" {
    const contexts = [_]u32{ 8192, 32768, 131072, 262144, 1048576 };
    const ix = [_]u32{ 1024, 256, 64, 32, 8 };
    const expected = [_]u64{ 849592576, 842514688, 840745216, 840450304, 840229120 };
    for (contexts, ix, expected) |ctx, batch, bytes| {
        const s = try Layout.init(ctx, 2048, false);
        try std.testing.expectEqual(bytes, s.total_bytes);
        try std.testing.expectEqual(batch, s.score_rows);
        try std.testing.expectEqual(plan.index_budget, s.planes.ix_scores.len);
        try std.testing.expectEqual(184255744, s.planes.gdp_work.len);
        try std.testing.expectEqual(1792 * 16, s.planes.tiles.len);
        try std.testing.expect(s.mtp == null);
        const m = try Layout.init(ctx, 2048, true);
        try std.testing.expectEqual(bytes + 50707200, m.total_bytes);
        try std.testing.expectEqual(32768 * 4, m.mtp.?.draft_ids.len);
        try std.testing.expectEqual(2048 * 2 * 3072 * 2, m.mtp.?.cat.len);
        try std.testing.expectEqual(m.total_bytes + try state.bytesForContext(ctx, true, 8), (try budget(ctx, true, 8, 2048)).total_bytes);
    }
}

test "scratch planes do not overlap at the tree, tail, score batch or chunk boundaries" {
    for ([_]u32{ 1, 16, 17, 31, 32, 33, 263, 2048 }) |r| {
        const s = try Layout.init(131073, r, true);
        var cur: u64 = 0;
        inline for (.{ s.planes, s.mtp.? }) |bank| {
            inline for (@typeInfo(@TypeOf(bank)).@"struct".field_names) |name| {
                const b = @field(bank, name);
                try std.testing.expectEqual(cur, b.off);
                try std.testing.expect(b.len != 0);
                cur += std.mem.alignForward(u64, b.len, 256);
            }
        }
        try std.testing.expectEqual(s.total_bytes, cur);
        try std.testing.expect(s.planes.gdp_work.len >= state.tree_bytes);
        try std.testing.expect(s.planes.ix_scores.len <= plan.index_budget);
        try std.testing.expectEqual(@as(u64, @min(r, 16)) * 1048576, s.planes.logits.len);
    }
    try std.testing.expectError(error.InvalidRound, Layout.init(8192, 0, false));
    try std.testing.expectError(error.InvalidRound, Layout.init(8192, 2049, false));
}
