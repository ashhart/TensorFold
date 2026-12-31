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
    bf16_head: bool = false,
    full_draft_head: bool = false,
    quant_format: config.QuantFormat = .mlx,

    pub fn fromInventory(inv: index.Inventory, tfq6_moe_bytes: u64, quant_format: config.QuantFormat) Layout {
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
            .bf16_head = inv.bf16_head,
            .quant_format = quant_format,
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

/// Bytes of a dense BF16 projection (`n * k * 2`), or MLX affine when `q == .mlx`.
fn projBytes(q: config.QuantFormat, s: Spec, n: u64, k: u64) u64 {
    return if (q == .modelopt_nvfp4) n * k * bf16 else affine(s, n, k);
}

/// Bytes of one NVFP4 expert projection on device: U8 nibbles, widened BF16 group-16 scales, and one F32 global.
fn nvfp4Bytes(n: u64, k: u64) u64 {
    return n * k / 2 + n * (k / 16) * bf16 + 4;
}

/// Checks geometry divisibility for HIP BF16 dense (`K % 128`) and routed NVFP4 (`K % 64`) on `world` ranks.
pub fn nvfp4Fits(c: *const Config, world: u32) bool {
    if (world == 0 or c.experts % world != 0 or c.heads % world != 0 or c.value_heads % world != 0) return false;
    if (c.hidden % 128 != 0 or c.hc_lowrank % 128 != 0 or c.expert_width % 64 != 0 or c.shared_width % 128 != 0) return false;
    if (((c.heads / world) * c.head_dim) % 128 != 0 or ((c.value_heads / world) * c.value_dim) % 128 != 0) return false;
    return true;
}

/// Draft vocabulary rows loaded on rank 0 for MTP (`load.zig:draftIds`).
const draft_vocab_rows: u64 = 79591;

/// One decoder layer's bytes; `kind` names its mixer, as the config's layer types do.
fn layer(c: *const Config, s: Spec, q: config.QuantFormat, kind: config.Kind, world: u32, tfq6_moe: bool, w: *Weights) !void {
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    const vec: u64 = if (q == .modelopt_nvfp4) 4 else bf16;
    for (0..2) |_| w.replicated += 2 * projBytes(q, s, c.hc_lowrank, wide) + projBytes(q, s, c.hc_count, wide) + wide * vec;
    if (tfq6_moe) {
        // TFQ6 routers keep both bf16 rows16 and widened fp32 rows32 for E + 1 rows.
        w.replicated += (c.experts + 1) * d * (bf16 + 4);
    } else if (q == .modelopt_nvfp4) {
        // load_nvfp4 uploads both BF16 and FP32 router rows (E + 1 including shared gate) plus TP remap on every rank.
        w.replicated += (c.experts + 1) * d * (bf16 + 4);
        if (world > 1) w.replicated += (c.experts + 1) * 4;
        w.shared += 3 * projBytes(q, s, c.shared_width, d);
        w.split += try even(c.experts, world) * (2 * nvfp4Bytes(c.expert_width, d) + nvfp4Bytes(d, c.expert_width));
    } else {
        w.replicated += c.experts * d * bf16; // the router is stored in bf16
        w.shared += 3 * projBytes(q, s, c.shared_width, d) + projBytes(q, s, 1, d);
        w.split += try even(c.experts, world) * 3 * affine(s, c.expert_width, d);
    }
    if (kind == .linear_attention) {
        const keys: u64 = try c.keyWidth();
        const values: u64 = try c.valueWidth();
        const heads = try even(c.value_heads, world);
        _ = try even(c.key_heads, world);
        const conv = (2 * keys + values) / world;
        w.split += projBytes(q, s, conv, d) + projBytes(q, s, values / world, d) + 2 * projBytes(q, s, heads, d) + projBytes(q, s, d, values / world);
        w.split += conv * c.conv * vec + 2 * heads * vec;
        w.replicated += c.value_dim * vec;
    } else {
        const hd: u64 = c.head_dim;
        const heads = try even(c.heads, world);
        const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
        w.split += projBytes(q, s, 2 * heads * hd, d) + projBytes(q, s, d, heads * hd) + 2 * projBytes(q, s, kv * hd, d);
        w.replicated += projBytes(q, s, (c.index_heads + c.index_kv_heads) * c.index_dim, d) + 2 * hd * vec + 2 * c.index_dim * vec;
    }
}

/// The weights of `c` with every matrix at `s` on one rank of `world` (none of the vision tower).
pub fn weights(c: *const Config, s: Spec, world: u32) !Weights {
    return weightsWith(c, s, world, .{ .has_mtp = c.mtp.layers > 0, .ngram = .sharded, .quant_format = c.quant_format });
}

/// The weights of `c` under explicit MTP presence and n-gram table layout (`sharded` or `per_head`).
pub fn weightsWith(c: *const Config, s: Spec, world: u32, layout: Layout) !Weights {
    var w: Weights = .{};
    const q = layout.quant_format;
    const d: u64 = c.hidden;
    const wide: u64 = try c.wide();
    const vec: u64 = if (q == .modelopt_nvfp4) 4 else bf16;
    w.replicated += projBytes(q, s, c.vocab, d) + 2 * projBytes(q, s, c.hc_lowrank, wide) + wide * vec;
    w.split += projBytes(q, s, try even(c.vocab, world), d);
    if (layout.full_draft_head and world > 1) {
        w.shared += if (layout.bf16_head or q == .modelopt_nvfp4) c.vocab * d * bf16 else affine(s, c.vocab, d);
    }
    const tfq6_moe = layout.tfq6_moe_bytes > 0;
    if (tfq6_moe) w.split += layout.tfq6_moe_bytes;
    for (0..c.layers) |i| {
        try layer(c, s, q, try c.kind(i), world, tfq6_moe, &w);
        if (!c.ple[i]) continue;
        const heads: u64 = try c.ngramHeadCount();
        const cols: u64 = c.ple_dim / heads;
        const ple_meta: u64 = if (q == .modelopt_nvfp4) 0 else (3 + 2 * heads) * 8;
        w.replicated += projBytes(q, s, wide, c.ple_dim) + projBytes(q, s, d, c.ple_dim) + 3 * wide * vec + wide * c.ple_conv * vec + ple_meta;
        switch (layout.ngram) {
            .sharded => {
                const rows = try tableRows(c);
                const base = rows / c.ngram_shards;
                const extra = rows % c.ngram_shards;
                const is_fp8 = layout.fp8_ple or q == .modelopt_nvfp4;
                if (layout.bf16_ple) {
                    w.host += rows * cols * bf16;
                } else {
                    const lo = if (is_fp8) fp8Table(base, cols) else affine(s, base, cols);
                    const hi = if (is_fp8) fp8Table(base + 1, cols) else affine(s, base + 1, cols);
                    w.host += (c.ngram_shards - extra) * lo + extra * hi;
                }
            },
            .per_head => {
                const is_fp8 = layout.fp8_ple or q == .modelopt_nvfp4;
                const ref = try config.pleRef(c);
                for (ref.sizes) |n| {
                    const rn: u64 = @intCast(n);
                    w.host += if (layout.bf16_ple) rn * cols * bf16 else if (is_fp8) fp8Table(rn, cols) else affine(s, rn, cols);
                }
            },
        }
    }
    if (layout.has_mtp and c.mtp.layers > 0) {
        if (q == .modelopt_nvfp4) {
            // load.zig loads MTP whole on rank 0 only, along with the rank-0 draft vocabulary head.
            var mtp_w: Weights = .{};
            mtp_w.replicated += 2 * projBytes(q, s, d, d) + (d + wide) * vec + 2 * projBytes(q, s, c.hc_lowrank, wide) + wide * vec;
            mtp_w.replicated += draft_vocab_rows * d * bf16;
            for (c.mtp.kinds[0..c.mtp.layers]) |kind| try layer(c, s, q, kind, 1, false, &mtp_w);
            w.shared += mtp_w.device(0);
        } else {
            w.replicated += 2 * projBytes(q, s, d, d) + (d + wide) * bf16 + 2 * projBytes(q, s, c.hc_lowrank, wide) + wide * bf16;
            for (c.mtp.kinds[0..c.mtp.layers]) |kind| try layer(c, s, q, kind, world, false, &w);
        }
    }
    if (q != .modelopt_nvfp4) {
        w.replicated += bf16Delta(s, layout.bf16_replicated_elems);
        w.shared += bf16Delta(s, layout.bf16_shared_elems);
        w.split += bf16Delta(s, layout.bf16_split_elems / world) +
            bf16Delta(s, layout.bf16_kv_elems / @min(world, c.kv_heads));
    }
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

/// Rank-aware cache bytes per position: target layers shard KV over `world`, while rank 0 holds whole MTP KV.
pub fn tokenBytesForRank(c: *const Config, world: u32, rank: u32, kv_dtype: u64, has_mtp: bool) !u64 {
    var target: u64 = 0;
    for (0..c.layers) |i| target += @intFromBool(try c.kind(i) == .sparse_attention);
    const kv: u64 = c.kv_heads / @min(world, c.kv_heads);
    const index_bytes: u64 = c.index_kv_heads * c.index_dim * bf16;
    const per_target = 2 * kv * c.head_dim * kv_dtype + index_bytes + index_bytes / c.index_ratio;
    const mtp_layers: u64 = if (has_mtp and rank == 0) c.mtp.layers else 0;
    const per_mtp = 2 * @as(u64, c.kv_heads) * c.head_dim * kv_dtype + index_bytes + index_bytes / c.index_ratio;
    return target * per_target + mtp_layers * per_mtp;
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

test "modelopt_nvfp4 weight accounting charges BF16 dense, NVFP4 experts, FP32 routers, rank-0 MTP, and FP8 host PLE" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const nv = try weightsWith(&c, .{ .bits = 4, .group = 16 }, 1, .{ .has_mtp = false, .ngram = .sharded, .quant_format = .modelopt_nvfp4 });
    const rows = try tableRows(&c);
    const heads: u64 = try c.ngramHeadCount();
    const base_r = rows / c.ngram_shards;
    const extra_r = rows % c.ngram_shards;
    const want_host = (c.ngram_shards - extra_r) * fp8Table(base_r, c.ple_dim / heads) + extra_r * fp8Table(base_r + 1, c.ple_dim / heads);
    try std.testing.expectEqual(want_host, nv.host);
    try std.testing.expect(nv.device(0) > 0);
    // TP=2 with MTP charges whole MTP + draft head on rank 0; followers hold remap + both router planes
    const tp2_no_mtp = try weightsWith(&c, .{ .bits = 4, .group = 16 }, 2, .{ .has_mtp = false, .ngram = .sharded, .quant_format = .modelopt_nvfp4 });
    const tp2_mtp = try weightsWith(&c, .{ .bits = 4, .group = 16 }, 2, .{ .has_mtp = true, .ngram = .sharded, .quant_format = .modelopt_nvfp4 });
    try std.testing.expectEqual(tp2_no_mtp.device(1), tp2_mtp.device(1));
    try std.testing.expect(tp2_mtp.device(0) > tp2_no_mtp.device(0) + draft_vocab_rows * @as(u64, c.hidden) * bf16);
    // Near-fit refusal: room just below device(0) + scratch + stream returns window 0
    const tok = try tokenBytesWith(&c, 1, bf16, false);
    const strm = try streamBytes(&c, 1);
    const need = nv.device(0) + (2 << 30) + strm;
    try std.testing.expectEqual(@as(u64, 0), Fit.window(need - 1, nv.device(0), 2 << 30, tok, strm));
    try std.testing.expectEqual(@as(u64, 1), Fit.window(need + tok, nv.device(0), 2 << 30, tok, strm));
    var small = c;
    small.hidden = 2048;
    small.hc_lowrank = 256;
    small.expert_width = 512;
    small.shared_width = 512;
    small.experts = 256;
    small.heads = 16;
    small.value_heads = 32;
    small.head_dim = 256;
    small.value_dim = 128;
    try std.testing.expect(nvfp4Fits(&small, 1) and nvfp4Fits(&small, 2) and !nvfp4Fits(&small, 3));
    // TP=2 rank-aware KV budgeting: rank 0 holds full unsharded MTP KV while rank 1 allocates 0 MTP KV layers
    const r0_tok = try tokenBytesForRank(&c, 2, 0, bf16, true);
    const r1_tok = try tokenBytesForRank(&c, 2, 1, bf16, true);
    const full_mtp = @as(u64, c.mtp.layers) * (2 * @as(u64, c.kv_heads) * c.head_dim * bf16 + c.index_kv_heads * c.index_dim * bf16 + (c.index_kv_heads * c.index_dim * bf16) / c.index_ratio);
    try std.testing.expectEqual(r1_tok + full_mtp, r0_tok);
}

test "weightsWith charges rank-0 full_draft_head on TP>1 for MLX, BF16 head, and NVFP4" {
    var c = try config.parse(std.testing.allocator, @embedFile("../fixtures/config.json"));
    defer c.deinit();
    const q4 = try Spec.init(4, 32);
    const d: u64 = c.hidden;

    // Single-rank never duplicates lm_head even if full_draft_head is set.
    const tp1_off = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .full_draft_head = false });
    const tp1_on = try weightsWith(&c, q4, 1, .{ .has_mtp = false, .full_draft_head = true });
    try std.testing.expectEqual(tp1_off.device(0), tp1_on.device(0));

    // TP=2 quantized MLX head charges affine(q4, vocab, d) on rank 0 only.
    const mlx_off = try weightsWith(&c, q4, 2, .{ .has_mtp = false, .full_draft_head = false });
    const mlx_on = try weightsWith(&c, q4, 2, .{ .has_mtp = false, .full_draft_head = true });
    try std.testing.expectEqual(mlx_off.device(0) + affine(q4, c.vocab, d), mlx_on.device(0));
    try std.testing.expectEqual(mlx_off.device(1), mlx_on.device(1));

    // TP=2 unquantized BF16 head charges full BF16 vocab * d * 2 on rank 0 only.
    const bf_off = try weightsWith(&c, q4, 2, .{ .has_mtp = false, .bf16_head = true, .full_draft_head = false });
    const bf_on = try weightsWith(&c, q4, 2, .{ .has_mtp = false, .bf16_head = true, .full_draft_head = true });
    try std.testing.expectEqual(bf_off.device(0) + @as(u64, c.vocab) * d * bf16, bf_on.device(0));
    try std.testing.expectEqual(bf_off.device(1), bf_on.device(1));

    // TP=2 ModelOpt NVFP4 head charges full BF16 vocab * d * 2 on rank 0 only.
    const nv_off = try weightsWith(&c, .{ .bits = 4, .group = 16 }, 2, .{ .has_mtp = false, .quant_format = .modelopt_nvfp4, .full_draft_head = false });
    const nv_on = try weightsWith(&c, .{ .bits = 4, .group = 16 }, 2, .{ .has_mtp = false, .quant_format = .modelopt_nvfp4, .full_draft_head = true });
    try std.testing.expectEqual(nv_off.device(0) + @as(u64, c.vocab) * d * bf16, nv_on.device(0));
    try std.testing.expectEqual(nv_off.device(1), nv_on.device(1));
}
