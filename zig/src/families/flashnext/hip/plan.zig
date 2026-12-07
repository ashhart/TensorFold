//! Flash Next's bytes on one HIP rank: the weights as tensor parallelism splits them, a token's keys, a stream's state.
const std = @import("std");
const config = @import("../config.zig");
const index = @import("../index.zig");
const Spec = @import("../spec.zig").Spec;
const Config = config.Config;

/// Checkpoint layout flags resolved from the index when planning weights and cache bytes.
pub const Layout = struct {
    has_mtp: bool = true,
    ngram: index.NgramLayout = .sharded,
    fp8_ple: bool = false,
    bf16_replicated_elems: u64 = 0,
    bf16_split_elems: u64 = 0,
    bf16_kv_elems: u64 = 0,
    bf16_shared_elems: u64 = 0,
    /// Exact device bytes of split `.tffp6` MoE sidecars across all layers (0 for MLX-packed experts).
    tfq6_moe_bytes: u64 = 0,
    bf16_ple: bool = false,

    pub fn fromInventory(inv: index.Inventory, tfq6_moe_bytes: u64) Layout {
        return .{
            .has_mtp = inv.has_mtp,
            .ngram = inv.ngram_layout,
            .fp8_ple = inv.fp8_ple,
            .bf16_replicated_elems = inv.bf16_replicated_elems,
            .bf16_split_elems = inv.bf16_split_elems,
            .bf16_kv_elems = inv.bf16_kv_elems,
            .bf16_shared_elems = inv.bf16_shared_elems,
            .tfq6_moe_bytes = tfq6_moe_bytes,
            .bf16_ple = inv.bf16_ple,
        };
    }
};

/// Where a checkpoint's text weights live on a rank of `world`.
pub const Weights = struct {
    /// On every rank: hyper-connections, routers, the embedding, indexers, the PLE projections, norms.
    replicated: u64 = 0,
    /// This rank's share: routed experts by rank, heads and value heads, the vocabulary rows of the head.
    split: u64 = 0,
    /// Rank 0 alone: the shared experts.
    shared: u64 = 0,
    /// The n-gram tables, read from host memory a few rows a token.
    host: u64 = 0,

    pub fn device(w: Weights, rank: u32) u64 {
        return w.replicated + w.split + if (rank == 0) w.shared else 0;
    }

    pub fn total(w: Weights, world: u32) u64 {
        return w.replicated + w.split * world + w.shared + w.host;
    }
};

/// Bytes of an MLX affine matrix: packed codes, then a bf16 scale and bias a group.
fn affine(s: Spec, n: u64, k: u64) u64 {
    return n * k * s.bits / 8 + 4 * n * (k / s.group);
}

const bf16 = 2;

/// Extra bytes for `elems` stored as BF16 dense (2 B/elem) instead of MLX affine `s`.
fn bf16Delta(s: Spec, elems: u64) u64 {
    const dense_b = elems * bf16;
    const aff_b = elems * s.bits / 8 + 4 * (elems / s.group);
    return dense_b -| aff_b;
}

/// Conservative bytes of one FP8 n-gram shard (1 B/elem codes plus 128-row f32 block scales).
fn fp8Table(rows: u64, cols: u64) u64 {
    return rows * cols + ((rows + 127) / 128) * 4;
}

fn even(n: u64, world: u32) !u64 {
    if (n % world != 0) return error.UnevenSplit;
    return n / world;
}

/// One decoder layer's bytes; `kind` names its mixer, as the config's layer types do.
fn layer(c: *const Config, s: Spec, kind: config.Kind, world: u32, tfq6_moe: bool, w: *Weights) !void {
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    for (0..2) |_| w.replicated += 2 * affine(s, c.hc_lowrank, wide) + affine(s, c.hc_count, wide) + wide * bf16;
    if (tfq6_moe) {
        // TFQ6 routers keep both bf16 rows16 and widened fp32 rows32 for E + 1 rows.
        w.replicated += (c.experts + 1) * d * (bf16 + 4);
    } else {
        w.replicated += c.experts * d * bf16; // the router is stored in bf16
        w.shared += 3 * affine(s, c.shared_width, d) + affine(s, 1, d);
        w.split += try even(c.experts, world) * 3 * affine(s, c.expert_width, d);
    }
    if (kind == .linear_attention) {
        const keys: u64 = try c.keyWidth();
        const values: u64 = try c.valueWidth();
        const heads = try even(c.value_heads, world);
        _ = try even(c.key_heads, world);
        const conv = (2 * keys + values) / world;
        w.split += affine(s, conv, d) + affine(s, values / world, d) + 2 * affine(s, heads, d) + affine(s, d, values / world);
        w.split += conv * c.conv * bf16 + 2 * heads * bf16;
        w.replicated += c.value_dim * bf16;
    } else {
        const hd: u64 = c.head_dim;
        const heads = try even(c.heads, world);
        const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
        w.split += affine(s, 2 * heads * hd, d) + affine(s, d, heads * hd) + 2 * affine(s, kv * hd, d);
        w.replicated += affine(s, (c.index_heads + c.index_kv_heads) * c.index_dim, d) + 2 * hd * bf16 + 2 * c.index_dim * bf16;
    }
}

/// The weights of `c` with every matrix at `s` on one rank of `world` (none of the vision tower).
pub fn weights(c: *const Config, s: Spec, world: u32) !Weights {
    return weightsWith(c, s, world, .{ .has_mtp = c.mtp.layers > 0, .ngram = .sharded });
}

/// The weights of `c` under explicit MTP presence and n-gram table layout (`sharded` or `per_head`).
pub fn weightsWith(c: *const Config, s: Spec, world: u32, layout: Layout) !Weights {
    var w: Weights = .{};
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    w.replicated += affine(s, c.vocab, d) + 2 * affine(s, c.hc_lowrank, wide) + wide * bf16;
    w.split += affine(s, try even(c.vocab, world), d);
    const tfq6_moe = layout.tfq6_moe_bytes > 0;
    if (tfq6_moe) w.split += layout.tfq6_moe_bytes;
    for (0..c.layers) |i| {
        try layer(c, s, try c.kind(i), world, tfq6_moe, &w);
        if (!c.ple[i]) continue;
        const heads: u64 = try c.ngramHeadCount();
        const cols: u64 = c.ple_dim / heads;
        w.replicated += affine(s, wide, c.ple_dim) + affine(s, d, c.ple_dim) + 3 * wide * bf16 + wide * c.ple_conv * bf16 + (3 + 2 * heads) * 8;
        switch (layout.ngram) {
            .sharded => {
                const rows = try tableRows(c);
                const base = rows / c.ngram_shards;
                const extra = rows % c.ngram_shards;
                if (layout.bf16_ple) {
                    w.host += rows * cols * bf16;
                } else {
                    const lo = if (layout.fp8_ple) fp8Table(base, cols) else affine(s, base, cols);
                    const hi = if (layout.fp8_ple) fp8Table(base + 1, cols) else affine(s, base + 1, cols);
                    w.host += (c.ngram_shards - extra) * lo + extra * hi;
                }
            },
            .per_head => {
                const ref = try config.pleRef(c);
                for (ref.sizes) |n| {
                    const rn: u64 = @intCast(n);
                    w.host += if (layout.bf16_ple) rn * cols * bf16 else if (layout.fp8_ple) fp8Table(rn, cols) else affine(s, rn, cols);
                }
            },
        }
    }
    if (layout.has_mtp and c.mtp.layers > 0) {
        w.replicated += 2 * affine(s, d, d) + (d + wide) * bf16 + 2 * affine(s, c.hc_lowrank, wide) + wide * bf16;
        for (c.mtp.kinds[0..c.mtp.layers]) |kind| try layer(c, s, kind, world, false, &w);
    }
    w.replicated += bf16Delta(s, layout.bf16_replicated_elems);
    w.shared += bf16Delta(s, layout.bf16_shared_elems);
    w.split += bf16Delta(s, layout.bf16_split_elems / world) +
        bf16Delta(s, layout.bf16_kv_elems / @min(world, c.kv_heads));
    return w;
}

/// Rows of the n-gram tables: the heads' prime table sizes together, rounded up to the vocabulary divisor.
pub fn tableRows(c: *const Config) !u64 {
    const ref = try config.pleRef(c);
    var rows: u64 = 0;
    for (ref.sizes) |n| rows += @intCast(n);
    return try std.math.divCeil(u64, rows, c.ngram_divisor) * c.ngram_divisor;
}

/// A position's cache bytes on one rank: keys and values (kv_dtype bytes), the indexer's raw and pooled keys (bf16).
pub fn tokenBytes(c: *const Config, world: u32, kv_dtype: u64) !u64 {
    return tokenBytesWith(c, world, kv_dtype, c.mtp.layers > 0);
}

/// A position's cache bytes on one rank with explicit MTP presence.
pub fn tokenBytesWith(c: *const Config, world: u32, kv_dtype: u64, has_mtp: bool) !u64 {
    var layers: u64 = if (has_mtp) c.mtp.layers else 0;
    for (0..c.layers) |i| layers += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const index_bytes: u64 = c.index_kv_heads * c.index_dim * bf16;
    return layers * (2 * kv * c.head_dim * kv_dtype + index_bytes + index_bytes / c.index_ratio);
}

/// A stream's state on one rank: the DeltaNet recurrences (fp32) and conv tails, the PLE conv tail and history.
pub fn streamBytes(c: *const Config, world: u32) !u64 {
    var linear: u64 = 0;
    for (0..c.layers) |i| linear += @intFromBool(try c.kind(i) == .linear_attention);
    const heads = try even(c.value_heads, world);
    const conv: u64 = (try c.convWidth()) / world;
    const ple: u64 = c.ple_count * c.ngram * (c.ple_conv - 1) * (try c.wide()) * bf16;
    return linear * (heads * c.key_dim * c.value_dim * 4 + (c.conv - 1) * conv * bf16) + ple;
}

/// What a rank needs at `window` positions for `streams` streams, past its weights and `scratch`, against `room`.
pub const Fit = struct {
    weights: u64,
    lanes: u64,
    room: u64,

    pub fn fits(f: Fit) bool {
        return f.weights + f.lanes <= f.room;
    }

    /// Positions one stream may hold in what the weights and `scratch` leave of `room`, or 0.
    pub fn window(room: u64, weights_bytes: u64, scratch: u64, token: u64, stream: u64) u64 {
        const fixed = weights_bytes + scratch + stream;
        return if (fixed >= room or token == 0) 0 else (room - fixed) / token;
    }
};

pub fn fit(c: *const Config, s: Spec, world: u32, rank: u32, window: u64, streams: u64, scratch: u64, room: u64) !Fit {
    const w = try weights(c, s, world);
    const lanes = streams * (window * try tokenBytes(c, world, bf16) + try streamBytes(c, world)) + scratch;
    return .{ .weights = w.device(rank), .lanes = lanes, .room = room };
}

test "the plan counts every text byte of the 3-, 4- and 6-bit checkpoints, and splits them without loss" {
    const fixture = @embedFile("../fixtures/config.json");
    // the published checkpoints' safetensors headers, less the vision tower
    const totals = [_]struct { bits: []const u8, bytes: u64 }{ .{ .bits = "6", .bytes = 157182349016 }, .{ .bits = "4", .bytes = 112311293016 }, .{ .bits = "3", .bytes = 89875765016 } };
    for (totals) |t| {
        var buf: [16]u8 = undefined;
        const text = try std.mem.replaceOwned(u8, std.testing.allocator, fixture, "\"bits\": 6", try std.fmt.bufPrint(&buf, "\"bits\": {s}", .{t.bits}));
        defer std.testing.allocator.free(text);
        var c = try config.parse(std.testing.allocator, text);
        defer c.deinit();
        const one = try weights(&c, c.global_affine, 1);
        try std.testing.expectEqual(t.bytes, one.total(1));
        for ([_]u32{ 2, 4 }) |world| {
            const w = try weights(&c, c.global_affine, world);
            try std.testing.expectEqual(one.host, w.host);
            try std.testing.expectEqual(one.shared, w.shared);
            try std.testing.expect(w.total(world) >= one.total(1)); // replicated parts add, nothing is lost
        }
    }
}

test "a 4-bit checkpoint fits four 30 GiB cards at the model's window; 4-bit on two 45 GiB cards leaves a shorter one" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const q3 = try Spec.init(3, 32);
    const gib: u64 = 1 << 30;
    const v620: u64 = 28 * gib; // a V620's free memory less its reserve, near enough
    const w7800: u64 = 43 * gib;
    try std.testing.expect((try fit(&c, q4, 4, 0, 262144, 1, 2 * gib, v620)).fits());
    try std.testing.expect(!(try fit(&c, q4, 1, 0, 4096, 1, 2 * gib, v620)).fits());
    try std.testing.expect(!(try fit(&c, q4, 2, 0, 262144, 1, 2 * gib, w7800)).fits());
    try std.testing.expect((try fit(&c, q4, 2, 0, 65536, 1, 2 * gib, w7800)).fits());
    try std.testing.expect((try fit(&c, q3, 2, 0, 262144, 1, 2 * gib, w7800)).fits());
    try std.testing.expectError(error.UnevenSplit, weights(&c, q4, 3));
    // the KV and indexer bytes of a position: 13 attention layers (12 and the MTP head's), one kv head a rank past one
    try std.testing.expectEqual(@as(u64, 13 * (2 * 2 * 256 * 2 + 256 + 64)), try tokenBytes(&c, 1, 2));
    try std.testing.expectEqual(@as(u64, 13 * (2 * 1 * 256 * 2 + 256 + 64)), try tokenBytes(&c, 4, 2));
}

test "weightsWith and tokenBytesWith omit absent MTP and charge unpadded per-head n-gram tables" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const with_mtp = try weightsWith(&c, q4, 1, .{ .has_mtp = true, .ngram = .sharded });
    const no_mtp = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .ngram = .per_head });
    try std.testing.expect(no_mtp.device(0) < with_mtp.device(0));
    // per-head tables omit the divisor padding charged by the sharded layout
    const ref = try config.pleRef(&c);
    var unpadded: u64 = 0;
    for (ref.sizes) |n| unpadded += @intCast(n);
    try std.testing.expectEqual(unpadded * (160 * 4 / 8 + 4 * (160 / 32)), no_mtp.host);
    try std.testing.expect(no_mtp.host <= with_mtp.host);
    // without MTP, tokenBytesWith counts only the 12 target sparse attention layers
    try std.testing.expectEqual(@as(u64, 12 * (2 * 2 * 256 * 2 + 256 + 64)), try tokenBytesWith(&c, 1, 2, false));
}

test "weightsWith prices exact BF16 matrix deltas and FP8 PLE host tables above Q4 affine" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const base = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .ngram = .sharded });
    const wide: u64 = try c.wide();
    // Only PLE key_proj is BF16 while value_proj stays Q4: charge key_proj's exact delta alone.
    const key_elems = wide * @as(u64, c.ple_dim);
    const mixed = try weightsWith(&c, q4, 1, .{
        .has_mtp = false,
        .ngram = .sharded,
        .fp8_ple = true,
        .bf16_replicated_elems = key_elems,
    });
    const want_delta = key_elems * 2 - affine(q4, wide, c.ple_dim);
    try std.testing.expectEqual(base.device(0) + want_delta, mixed.device(0));
    try std.testing.expect(mixed.host > base.host);
}

test "weightsWith accounts for TFQ6 routers (bf16 + fp32), raw BF16 PLE, and unquantized embed/head" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const tfq6_bytes: u64 = 123_456_789;
    const base = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .ngram = .sharded });
    const tfq6 = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .ngram = .sharded, .tfq6_moe_bytes = tfq6_bytes, .bf16_ple = true });
    // TFQ6 replaces MLX shared + routed experts with tfq6_moe_bytes and charges (E+1)*D*6 (bf16+fp32) per layer
    const d: u64 = c.hidden;
    const old_moe = c.layers * (3 * affine(q4, c.shared_width, d) + affine(q4, 1, d) + c.experts * 3 * affine(q4, c.expert_width, d));
    const router_delta = c.layers * ((c.experts + 1) * d * 6 - c.experts * d * bf16);
    try std.testing.expectEqual(base.device(0) - old_moe + tfq6_bytes + router_delta, tfq6.device(0));
    try std.testing.expectEqual((try tableRows(&c)) * (c.ple_dim / (try c.ngramHeadCount())) * bf16, tfq6.host);
    // Unquantized embed_tokens and lm_head charge bf16 instead of global MLX affine
    const vocab_elems = @as(u64, c.vocab) * d;
    const bf_io = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .ngram = .sharded, .tfq6_moe_bytes = tfq6_bytes, .bf16_ple = true, .bf16_replicated_elems = vocab_elems, .bf16_split_elems = vocab_elems });
    const io_delta = 2 * (c.vocab * d * bf16 - affine(q4, c.vocab, d));
    try std.testing.expectEqual(tfq6.device(0) + io_delta, bf_io.device(0));
}
