//! A TP rank's share of GLM-5.3 on CUDA (the Python family's ShardPlan): heads one by one, widths in 64s.

const std = @import("std");
const canon = @import("canon");
const mesh = @import("mesh");
const shard = mesh.shard;
const Config = @import("config.zig").Config;

/// Elements of an MLP width or the vocabulary a rank takes whole (split.UNIT).
pub const unit = 64;

pub const Span = struct {
    lo: usize,
    hi: usize,

    pub fn len(s: Span) usize {
        return s.hi - s.lo;
    }
};

pub const Share = struct {
    rank: usize,
    world: usize,
    dsa_columns: bool = false, // TF_GLM_DSA_COLUMNS: backbone DSA output shards, not a K split
    kda: Span, // KDA heads
    mla: Span, // DSA heads
    dense: Span, // the dense MLP's intermediate rows
    moe: Span, // each routed expert's intermediate rows (layer 0's; moeAt has every layer's)
    shared: Span, // the shared expert's intermediate rows
    vocab: Span, // the head's rows

    /// Full-K output columns `rank` owns under the DSA opt-in: whole tiles of 64, the wider shares first.
    pub fn outputColumns(width: usize, rank: usize, world: usize) !Span {
        if (world < 2 or rank >= world) return error.BadDsaColumnShard;
        return span(.{ .kind = .column, .unit = unit }, width, rank, world) catch error.BadDsaColumnShard;
    }

    /// Rank `rank` of `world`; refused where a rank would be left empty (the Python family's split_units refuses it).
    pub fn of(c: *const Config, rank: usize, world: usize) !Share {
        if (world == 0 or rank >= world) return error.BadRank;
        const d = decls(c);
        return .{
            .rank = rank,
            .world = world,
            // full GLM-5.3 has no KDA heads
            .kda = if (c.kda_heads == 0) .{ .lo = 0, .hi = 0 } else try span(d.kda, c.kda_heads, rank, world),
            .mla = try span(d.mla, c.mla_heads, rank, world),
            .dense = try span(d.dense, c.dense_inter, rank, world),
            .moe = try span(d.moe, c.moe_inter, rank, world),
            .shared = try span(d.shared, c.shared_inter, rank, world),
            .vocab = try span(d.vocab, c.vocab, rank, world),
        };
    }

    /// Layer `i`'s routed expert rows: full GLM-5.3's ranks take the cut's larger parts in turn, a layer each.
    pub fn moeAt(s: Share, c: *const Config, i: usize) !Span {
        if (!c.dsa) return s.moe; // GLM-5.3-Flash: one cut for every layer
        return span(decls(c).moe, c.moe_inter, (s.rank + i) % s.world, s.world);
    }

    /// Expert `e` of layer `i`'s rows where each has its own cut (FITQ): the larger parts go round by expert.
    pub fn moeExpert(s: Share, c: *const Config, i: usize, e: usize) !Span {
        return span(decls(c).moe, c.moe_inter, (s.rank + i + e) % s.world, s.world);
    }

    /// The most routed expert rows a layer gives this rank (its buffers' width).
    pub fn moeMost(s: Share, c: *const Config) usize {
        var most = s.moe.len();
        if (c.dsa) for (0..s.world) |p| {
            most = @max(most, (span(decls(c).moe, c.moe_inter, p, s.world) catch s.moe).len());
        };
        return most;
    }

    /// This rank's routed expert rows over the MoE layers as (part, whole).
    fn moeRows(s: Share, c: *const Config) [2]u64 {
        if (!c.dsa or c.layers + c.mtp <= c.dense_layers) return .{ s.moe.len(), c.moe_inter };
        var sum: u64 = 0;
        for (c.dense_layers..c.layers + c.mtp) |i| sum += (s.moeAt(c, i) catch s.moe).len();
        return .{ sum, @as(u64, c.layers + c.mtp - c.dense_layers) * c.moe_inter };
    }

    /// This rank's largest fraction of an axis as (part, whole): its weights are at most that much of the checkpoint.
    pub fn part(s: Share, c: *const Config) [2]u64 {
        const axes = [_][2]u64{
            .{ s.kda.len(), c.kda_heads },
            .{ s.mla.len(), c.mla_heads },
            .{ s.dense.len(), c.dense_inter },
            s.moeRows(c),
            .{ s.shared.len(), c.shared_inter },
            .{ s.vocab.len(), c.vocab },
        };
        var best: [2]u64 = .{ 0, 1 };
        for (axes) |x| if (x[0] * best[1] > best[0] * x[1]) {
            best = .{ x[0], x[1] };
        };
        return best;
    }
};

/// The shapes DSA output columns split: GLM-5.3-Flash's over two ranks, full GLM's over three.
fn splitsColumns(c: *const Config, world: usize) bool {
    if (c.kv_lora != 512 or c.mla_heads != 64 or c.i_heads != 32 or c.i_dim != 128) return false;
    if (c.dsa) return world == 3 and c.hidden == 6144 and c.q_lora == 2048 and c.rope == 64;
    return world == 2 and c.hidden == 4096 and c.q_lora == 1536 and c.rope == 0 and c.nope == 256;
}

/// Build an ordinary shard, refusing the DSA output-column opt-in outside its exact models and topologies.
pub fn withDsaColumns(c: *const Config, first: usize, total: usize, world: usize, enabled: bool, tiled: bool, tfq3: bool) !Share {
    if (enabled and (!tiled or tfq3 or total != world or !splitsColumns(c, world))) return error.UnsupportedDsaColumns;
    var result = try Share.of(c, first, total);
    result.dsa_columns = enabled;
    return result;
}

/// GLM's shares, declared: heads one by one, widths in 64s (EXL3 experts in 128s), the vocabulary in head_unit.
pub const Decls = struct { kda: shard.Decl, mla: shard.Decl, dense: shard.Decl, moe: shard.Decl, shared: shard.Decl, vocab: shard.Decl };

pub fn decls(c: *const Config) Decls {
    const u: usize = if (c.tfq_align or c.fitq) 128 else unit;
    return .{
        .kda = .{ .kind = .column, .unit = 1 },
        .mla = .{ .kind = .column, .unit = 1 },
        .dense = .{ .kind = .column, .unit = u },
        .moe = .{ .kind = .column, .unit = if (c.exl3 or c.tfq_align) 128 else unit },
        .shared = .{ .kind = .column, .unit = u },
        .vocab = .{ .kind = .vocab, .unit = c.head_unit },
    };
}

/// Rank `rank`'s [lo, hi) of `total` elements under `d`, refused as GLM always has: BadSplit, else EmptyShare.
fn span(d: shard.Decl, total: usize, rank: usize, world: usize) !Span {
    if (world > shard.max_world) return error.BadSplit;
    const r = shard.range(d, total, mesh.tensorGroup(@intCast(rank), @intCast(world))) catch |e| return switch (e) {
        error.EmptyShare => error.EmptyShare,
        error.BadGroup, error.NotOnUnits, error.Uneven, error.ReplicaMismatch => error.BadSplit,
    };
    return .{ .lo = @intCast(r.lo), .hi = @intCast(r.hi) };
}

test "a rank's part is its largest axis: TP=3 rank 0's 22 of 64 KDA heads, rank 2's 4,096 of 12,288 dense rows" {
    const c = Config{};
    const p0 = (try Share.of(&c, 0, 3)).part(&c);
    try std.testing.expectEqual(@as(u64, 11) * p0[1], 32 * p0[0]);
    const p2 = (try Share.of(&c, 2, 3)).part(&c);
    try std.testing.expectEqual(p2[1], 3 * p2[0]);
    const h = (try Share.of(&c, 1, 2)).part(&c);
    try std.testing.expectEqual(h[1], 2 * h[0]);
}

test "TP=2 halves every axis; TP=3 takes the Python family's uneven shares (22/21/21 heads, 704/704/640 expert rows)" {
    const c = Config{};
    const r1 = try Share.of(&c, 1, 2);
    try std.testing.expectEqual(Span{ .lo = 32, .hi = 64 }, r1.kda);
    try std.testing.expectEqual(Span{ .lo = 6144, .hi = 12288 }, r1.dense);
    try std.testing.expectEqual(Span{ .lo = 1024, .hi = 2048 }, r1.moe);
    try std.testing.expectEqual(Span{ .lo = 1024, .hi = 2048 }, r1.shared);
    try std.testing.expectEqual(Span{ .lo = 77440, .hi = 154880 }, r1.vocab);
    const t0 = try Share.of(&c, 0, 3);
    const t2 = try Share.of(&c, 2, 3);
    try std.testing.expectEqual(@as(usize, 22), t0.mla.len());
    try std.testing.expectEqual(Span{ .lo = 43, .hi = 64 }, t2.kda);
    try std.testing.expectEqual(@as(usize, 704), t0.moe.len());
    try std.testing.expectEqual(@as(usize, 640), t2.moe.len());
    try std.testing.expectEqual(Span{ .lo = 103296, .hi = 154880 }, t2.vocab);
    try std.testing.expectError(error.BadRank, Share.of(&c, 2, 2));
}

test "GLM DSA columns: whole outputs split over two ranks, with no partial or extra-rank plan" {
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 1024 }, try Share.outputColumns(2048, 0, 2));
    try std.testing.expectEqual(Span{ .lo = 1024, .hi = 2048 }, try Share.outputColumns(2048, 1, 2));
    try std.testing.expectEqual(Span{ .lo = 2048, .hi = 4096 }, try Share.outputColumns(4096, 1, 2));
    try std.testing.expectError(error.BadDsaColumnShard, Share.outputColumns(2048, 0, 1));
    try std.testing.expectError(error.BadDsaColumnShard, Share.outputColumns(2048, 2, 2));
    try std.testing.expectError(error.BadDsaColumnShard, Share.outputColumns(2047, 0, 2));
}

test "GLM DSA columns: 2,624 outputs over three ranks are 14, 14 and 13 tiles of 64" {
    for ([_]Span{ .{ .lo = 0, .hi = 896 }, .{ .lo = 896, .hi = 1792 }, .{ .lo = 1792, .hi = 2624 } }, 0..) |want, rank| {
        try std.testing.expectEqual(want, try Share.outputColumns(2624, rank, 3));
    }
    try std.testing.expectError(error.BadDsaColumnShard, Share.outputColumns(64, 1, 2)); // one tile: rank 1 would hold none
}

test "GLM DSA columns: full GLM's shape opts in on three tiled ranks only" {
    const full: Config = .{ .dsa = true, .hidden = 6144, .q_lora = 2048, .kv_lora = 512, .rope = 64 };
    for (0..3) |rank| try std.testing.expect((try withDsaColumns(&full, rank, 3, 3, true, true, false)).dsa_columns);
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&full, 0, 2, 2, true, true, false));
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&full, 0, 4, 4, true, true, false));
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&full, 0, 3, 3, true, false, false));
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&full, 0, 3, 3, true, true, true));
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&.{}, 0, 3, 3, true, true, false)); // Flash stays TP=2
    var narrow = full;
    narrow.q_lora = 1536;
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&narrow, 0, 3, 3, true, true, false));
}

test "GLM DSA columns: global Flash configs admit both tiled TP2 ranks" {
    const synthetic = Config{};
    for (0..2) |rank| {
        const s = try withDsaColumns(&synthetic, rank, 2, 2, true, true, false);
        try std.testing.expect(s.dsa_columns);
        try std.testing.expectEqual(@as(usize, 32), s.mla.len());
    }
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/src/core/fixtures/glm53_flash_nvfp4/config.json", std.testing.allocator, .limited(1 << 20));
    defer std.testing.allocator.free(text);
    const fixture = try @import("config.zig").parse(std.testing.allocator, text);
    try std.testing.expectEqual(@as(usize, 64), fixture.mla_heads);
    for (0..2) |rank| {
        const s = try withDsaColumns(&fixture, rank, 2, 2, true, true, false);
        try std.testing.expect(s.dsa_columns);
        try std.testing.expectEqual(@as(usize, 32), s.mla.len());
    }
    var wrong_heads = fixture;
    wrong_heads.mla_heads = 32;
    try std.testing.expectError(error.UnsupportedDsaColumns, withDsaColumns(&wrong_heads, 0, 2, 2, true, true, false));
}

test "an EXL3 checkpoint cuts the vocabulary at 128s: TP=4 takes 303, 303, 302 and 302 blocks" {
    var c = Config{};
    c.head_unit = 128;
    try std.testing.expectEqual(Span{ .lo = 0, .hi = 38784 }, (try Share.of(&c, 0, 4)).vocab);
    try std.testing.expectEqual(Span{ .lo = 116224, .hi = 154880 }, (try Share.of(&c, 3, 4)).vocab);
    try std.testing.expectEqual(Span{ .lo = 77440, .hi = 154880 }, (try Share.of(&c, 1, 2)).vocab);
}

/// The cut `Share.of` made before its shares were declared, kept as the oracle the declarations must equal.
fn legacySpan(total: usize, per: usize, rank: usize, world: usize) !Span {
    if (total % per != 0 or world > 256) return error.BadSplit;
    const ones: [256]u64 = @splat(1);
    var out: [256]canon.Range = undefined;
    canon.partition(@intCast(total / per), ones[0..world], out[0..world]);
    const r = out[rank];
    if (r.len() == 0) return error.EmptyShare;
    return .{ .lo = r.begin * per, .hi = r.end * per };
}

fn legacyOf(c: *const Config, rank: usize, world: usize) !Share {
    if (world == 0 or rank >= world) return error.BadRank;
    return .{
        .rank = rank,
        .world = world,
        .kda = try legacySpan(c.kda_heads, 1, rank, world),
        .mla = try legacySpan(c.mla_heads, 1, rank, world),
        .dense = try legacySpan(c.dense_inter, unit, rank, world),
        .moe = try legacySpan(c.moe_inter, if (c.exl3) 128 else unit, rank, world),
        .shared = try legacySpan(c.shared_inter, unit, rank, world),
        .vocab = try legacySpan(c.vocab, c.head_unit, rank, world),
    };
}

fn expectSame(c: *const Config, rank: usize, world: usize) !void {
    const want = legacyOf(c, rank, world);
    const got = Share.of(c, rank, world);
    if (want) |w| try std.testing.expectEqual(w, try got) else |e| try std.testing.expectError(e, got);
}

test "the declared shares equal the cut before them at every world to 16, refusals and their order included" {
    var configs: [5]Config = .{ .{}, .{}, .{}, .{}, .{} };
    configs[1].head_unit = 128; // EXL3: the vocabulary and the routed experts in 128s
    configs[1].exl3 = true;
    configs[2].kda_heads = 5; // too few heads for wide worlds: EmptyShare on the last ranks only
    configs[3].dense_inter = 100; // not on 64s: BadSplit, after the head axes
    configs[3].kda_heads = 2; // and an EmptyShare on the KDA axis first, past world 2
    configs[4].mla_heads = 3;
    configs[4].vocab = 200; // two axes wrong at once: the first in Share.of's order decides
    for (&configs) |*c| {
        for (1..17) |world| for (0..world) |rank| try expectSame(c, rank, world);
        try expectSame(c, 0, 0);
        try expectSame(c, 2, 2);
        try expectSame(c, 0, 257);
    }
}
