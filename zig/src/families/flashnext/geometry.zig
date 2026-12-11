//! Flash Next's shape as a checkpoint config gives it. Today's compiled kernel shapes are `today`, the default.
const std = @import("std");
const config = @import("config.zig");

pub const Geometry = struct {
    layers: usize,
    linear: usize, // gated DeltaNet layers
    attn: usize, // sparse (QSA) attention layers
    dims: usize,
    streams: usize,
    low: usize, // hyper-connection low rank
    experts: usize,
    slots: usize, // routed picks plus the shared expert
    moe_w: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    index_heads: usize,
    index_dim: usize,
    key_heads: usize, // DeltaNet
    value_heads: usize,
    vocab: usize,

    pub fn wide(g: Geometry) usize {
        return g.streams * g.dims;
    }
    /// The fused attention projection: gated queries, keys, values, index queries and the index key.
    pub fn projN(g: Geometry) usize {
        return 2 * g.q_heads * g.head_dim + 2 * g.kv_heads * g.head_dim + (g.index_heads + 1) * g.index_dim;
    }
    pub fn outK(g: Geometry) usize {
        return g.q_heads * g.head_dim;
    }
    pub fn eql(a: Geometry, b: Geometry) bool {
        return std.meta.eql(a, b);
    }
};

/// The shapes every Flash Next kernel and host path is compiled for today.
pub const today: Geometry = .{
    .layers = 48,
    .linear = 36,
    .attn = 12,
    .dims = 2560,
    .streams = 4,
    .low = 320,
    .experts = 512,
    .slots = 11,
    .moe_w = 640,
    .q_heads = 24,
    .kv_heads = 2,
    .head_dim = 256,
    .index_heads = 4,
    .index_dim = 128,
    .key_heads = 16,
    .value_heads = 48,
    .vocab = 248320,
};

/// The geometry a parsed config describes. Nothing here refuses a config; callers compare against `today`.
pub fn of(c: *const config.Config) Geometry {
    var linear: usize = 0;
    for (c.kinds[0..c.layers]) |k| linear += @intFromBool(k == .linear_attention);
    return .{
        .layers = c.layers,
        .linear = linear,
        .attn = c.layers - linear,
        .dims = c.hidden,
        .streams = c.hc_count,
        .low = c.hc_lowrank,
        .experts = c.experts,
        .slots = c.topk + 1,
        .moe_w = c.expert_width,
        .q_heads = c.heads,
        .kv_heads = c.kv_heads,
        .head_dim = c.head_dim,
        .index_heads = c.index_heads,
        .index_dim = c.index_dim,
        .key_heads = c.key_heads,
        .value_heads = c.value_heads,
        .vocab = c.vocab,
    };
}

const fixture = @embedFile("fixtures/config.json");

/// The fixture with `edits` applied to its text config (and `quant` in place of its quantization block, if given).
fn edited(a: std.mem.Allocator, edits: []const struct { []const u8, std.json.Value }, quant: ?[]const u8) ![]u8 {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const m = arena.allocator();
    var doc = try std.json.parseFromSliceLeaky(std.json.Value, m, fixture, .{});
    var text = if (doc.object.get("text_config")) |t| t.object else doc.object;
    for (edits) |e| try text.put(m, e[0], e[1]);
    if (doc.object.contains("text_config")) try doc.object.put(m, "text_config", .{ .object = text }) else doc = .{ .object = text };
    if (quant) |q| try doc.object.put(m, "quantization", try std.json.parseFromSliceLeaky(std.json.Value, m, q, .{}));
    return std.json.Stringify.valueAlloc(a, doc, .{});
}

test "Flash Next geometry: today's config resolves to the shapes every kernel is compiled for" {
    var c = try config.parse(std.testing.allocator, fixture);
    defer c.deinit();
    try std.testing.expect(of(&c).eql(today));
    try std.testing.expectEqual(@as(usize, 13952), today.projN());
    try std.testing.expectEqual(@as(usize, 6144), today.outK());
    try std.testing.expectEqual(@as(usize, 10240), today.wide());
    // Other packs of the same model differ in their quantization block only; the geometry reads none of it.
    for ([_][]const u8{ "{\"group_size\": 64, \"bits\": 4}", "{\"group_size\": 32, \"bits\": 4}", "{\"group_size\": 64, \"bits\": 8}" }) |q| {
        const bytes = try edited(std.testing.allocator, &.{}, q);
        defer std.testing.allocator.free(bytes);
        var other = try config.parse(std.testing.allocator, bytes);
        defer other.deinit();
        try std.testing.expect(of(&other).eql(today));
    }
}

test "Flash Next geometry: the 35B-A3B config resolves to its own shapes, not today's" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var kinds: std.json.Array = .init(arena.allocator());
    for (0..40) |i| try kinds.append(.{ .string = if (i % 4 == 3) "full_attention" else "linear_attention" });
    const bytes = try edited(a, &.{
        .{ "hidden_size", .{ .integer = 2048 } },
        .{ "num_hidden_layers", .{ .integer = 40 } },
        .{ "layer_types", .{ .array = kinds } },
        .{ "hc_lowrank", .{ .integer = 256 } },
        .{ "num_experts", .{ .integer = 256 } },
        .{ "num_experts_per_tok", .{ .integer = 8 } },
        .{ "moe_intermediate_size", .{ .integer = 512 } },
        .{ "shared_expert_intermediate_size", .{ .integer = 512 } },
        .{ "num_attention_heads", .{ .integer = 16 } },
        .{ "linear_num_value_heads", .{ .integer = 32 } },
    }, null);
    defer a.free(bytes);
    var c = try config.parse(a, bytes);
    defer c.deinit();
    const g = of(&c);
    try std.testing.expect(!g.eql(today));
    try std.testing.expect(g.eql(.{ .layers = 40, .linear = 30, .attn = 10, .dims = 2048, .streams = 4, .low = 256, .experts = 256, .slots = 9, .moe_w = 512, .q_heads = 16, .kv_heads = 2, .head_dim = 256, .index_heads = 4, .index_dim = 128, .key_heads = 16, .value_heads = 32, .vocab = 248320 }));
    try std.testing.expectEqual(@as(usize, 9856), g.projN());
    try std.testing.expectEqual(@as(usize, 4096), g.outK());
}
