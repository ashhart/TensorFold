//! Header-only tests cover the exact tensor map before a backend opens or allocates.
const std = @import("std");
const weights = @import("weights.zig");
const cfg = @import("config.zig");
const st = @import("core").safetensors;
const a = std.testing.allocator;
fn entry(dtype: st.DType, dims: []const usize) st.Entry {
    var e: st.Entry = .{ .dtype = dtype, .rank = @intCast(dims.len), .shape = @splat(1), .begin = 0, .end = dtype.size() };
    for (dims, 0..) |d, i| {
        e.shape[i] = d;
        e.end *= d;
    }
    return e;
}
const Sink = struct {
    a: std.mem.Allocator,
    map: st.Header = .empty,
    pub fn take(s: *@This(), name: []const u8, w: weights.Want) !void {
        const matrix = w.role == .matrix or w.role == .embedding;
        const key = try std.fmt.allocPrint(s.a, "{s}{s}", .{ name, if (matrix) ".weight" else "" });
        const dtype: st.DType = switch (w.role) {
            .integer_vector => .i64,
            .fp8_table => .f8_e4m3,
            else => .bf16,
        };
        try s.map.put(s.a, key, entry(dtype, w.shape.dims[0..w.shape.rank]));
    }
};
test "Qwen4 weights: exact dense HC GDN QSA PLE names and dimensions, leftovers refused" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var sink = Sink{ .a = arena.allocator() };
    try weights.walk(&c, .causal, &sink, &p);
    const stats = try weights.admit(a, &c, .causal, sink.map, &p);
    try std.testing.expectEqual(sink.map.count(), stats.tensors);
    try std.testing.expectEqualSlices(usize, &.{ 32, 16 }, sink.map.get("model.layers.0.mlp.gate_proj.weight").?.shape[0..2]);
    try std.testing.expectEqualSlices(usize, &.{ 32, 16 }, sink.map.get("model.layers.1.self_attn.q_proj.weight").?.shape[0..2]);
    try std.testing.expectEqualSlices(usize, &.{ 88, 4 }, sink.map.get("model.layers.0.ple.ple_embedding.ngram_embedding.weight").?.shape[0..2]);
    try sink.map.put(arena.allocator(), "model.layers.0.mlp.experts.weight", entry(.bf16, &.{ 2, 32, 16 }));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .causal, sink.map, &p));
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.weight", p.name());
}
test "Qwen4 weights: stored MLX and ModelOpt layouts cannot be reinterpreted" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const g = arena.allocator();
    var map: st.Header = .empty;
    var p: cfg.Problem = .{};
    var w: weights.Want = .{ .role = .matrix, .shape = .{ .rank = 2, .dims = .{ 8, 64, 1 } }, .recipe = .{ .format = .mlx4, .group = 32 } };
    try map.put(g, "p.weight", entry(.u32, &.{ 8, 8 }));
    try map.put(g, "p.scales", entry(.bf16, &.{ 8, 2 }));
    try map.put(g, "p.biases", entry(.bf16, &.{ 8, 2 }));
    try weights.headers("p", w, map, &p);
    w.recipe.format = .mlx8;
    try std.testing.expectError(error.UnsupportedQwen4, weights.headers("p", w, map, &p));
    try map.put(g, "p.weight", entry(.u32, &.{ 8, 16 }));
    try weights.headers("p", w, map, &p);
    w.recipe = .{ .format = .fp8 };
    try map.put(g, "p.weight", entry(.f8_e4m3, &.{ 8, 64 }));
    try map.put(g, "p.weight_scale", entry(.f32, &.{}));
    try weights.headers("p", w, map, &p);
    w.recipe = .{ .format = .nvfp4, .group = 16 };
    try map.put(g, "p.weight", entry(.u8, &.{ 8, 32 }));
    try map.put(g, "p.weight_scale", entry(.f8_e4m3, &.{ 8, 4 }));
    try map.put(g, "p.weight_scale_2", entry(.f32, &.{1}));
    try weights.headers("p", w, map, &p);
    try map.put(g, "p.weight_scale", entry(.f8_e8m0, &.{ 8, 4 }));
    try std.testing.expectError(error.UnsupportedQwen4, weights.headers("p", w, map, &p));
    try std.testing.expectEqualStrings("p.weight_scale", p.name());
}
test "Qwen4 weights: the released checkpoint's vision tower and MTP layers stay unread, nothing else" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/released-dense.json"), &p);
    defer c.deinit();
    var sink = Sink{ .a = mem };
    try weights.walk(&c, .conditional, &sink, &p);
    const lexical = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight";
    try std.testing.expect(sink.map.get(lexical) == null);
    try sink.map.put(mem, "model.visual.blocks.0.attn.qkv.weight", entry(.bf16, &.{ 24, 8 }));
    try sink.map.put(mem, "mtp.layers.0.mlp.gate_proj.weight", entry(.bf16, &.{ 32, 16 }));
    _ = try weights.admit(a, &c, .conditional, sink.map, &p);
    c.mtp_layers = 0;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .conditional, sink.map, &p));
    try std.testing.expectEqualStrings("mtp.layers.0.mlp.gate_proj.weight", p.name());
    c.mtp_layers = 1;
    c.vision = false;
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .conditional, sink.map, &p));
    try std.testing.expectEqualStrings("model.visual.blocks.0.attn.qkv.weight", p.name());
}

test "packed PLE admission checks each numbered shard against the declared uniform rows" {
    var map: st.Header = .empty;
    defer map.deinit(a);
    const name = "model.layers.0.ple.ple_embedding.ngram_embedding.shard_3.weight";
    var w: weights.Want = .{ .role = .fp8_table, .shape = .{ .dims = @splat(1), .rank = 2 }, .recipe = .{} };
    w.shape.dims[0] = 32;
    w.shape.dims[1] = 4;
    var problem: cfg.Problem = .{};
    try map.put(a, name, entry(.f8_e4m3, &.{ 32, 4 }));
    try weights.headers(name, w, map, &problem);
    try map.put(a, name, entry(.f8_e4m3, &.{ 31, 4 }));
    try std.testing.expectError(error.Qwen4MoeTableShardShape, weights.headers(name, w, map, &problem));
    try std.testing.expect(std.mem.startsWith(u8, problem.name(), name));
}

test "packed BF16 PLE requires every shard in BF16 and no invented scale" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.experts = 256;
    c.ngram_parts = 2;
    var sink = Sink{ .a = arena.allocator() };
    try weights.walkPacked(&c, .causal, .bf16, &sink, &p);
    const table = "model.layers.0.ple.ple_embedding.ngram_embedding";
    const name = table ++ ".shard_1.weight";
    try std.testing.expectEqual(weights.PackedPle.bf16, (try weights.admit(a, &c, .causal, sink.map, &p)).packed_ple);
    try std.testing.expect(!sink.map.contains(table ++ ".weight_scale"));
    const actual = sink.map.get(name).?;
    const dims = actual.shape[0..actual.rank];
    try sink.map.put(arena.allocator(), name, entry(.f8_e4m3, dims));
    try std.testing.expectError(error.Qwen4MoeTableShardShape, weights.admit(a, &c, .causal, sink.map, &p));
    try std.testing.expect(std.mem.startsWith(u8, p.name(), name));
}

test "Qwen4 weights admit split shared projections and retain the separate router gate" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    c.experts = 256;
    c.ngram_parts = 2;
    var sink = Sink{ .a = arena.allocator() };
    try weights.walkLayout(&c, .causal, .bf16, .tfp6, &sink, &p);
    const gate = "model.layers.0.mlp.shared_expert_gate.weight";
    const shared = "model.layers.0.mlp.shared_expert.gate_proj.weight";
    const stats = try weights.admitLayout(a, &c, .causal, sink.map, .tfp6, &p);
    try std.testing.expectEqual(weights.SharedExpert.tfp6, stats.shared_expert);
    try std.testing.expectError(error.UnsupportedQwen4, weights.admit(a, &c, .causal, sink.map, &p));
    try std.testing.expectEqualStrings(shared, p.name());
    try std.testing.expect(sink.map.swapRemove(gate));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .causal, sink.map, .tfp6, &p));
    try std.testing.expectEqualStrings(gate, p.name());
}

test "Qwen4 weights: the published checkpoint's conditional namespace admits packed TFP6 experts" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const mem = arena.allocator();
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/released-dense.json"), &p);
    defer c.deinit();
    c.experts = 256;
    var sink = Sink{ .a = mem };
    try weights.walkLayout(&c, .conditional, .bf16, .tfp6, &sink, &p);
    const layer0 = "model.language_model.layers.0.mlp.";
    // Routed experts and the shared expert's own projections live in moe_L*.tffp6, not in safetensors.
    try std.testing.expect(sink.map.get(layer0 ++ "shared_expert.gate_proj.weight") == null);
    try std.testing.expect(sink.map.get(layer0 ++ "shared_expert_gate.weight") != null);
    // The published index's vision tower and MTP draft layers stay unread.
    try sink.map.put(mem, "model.visual.blocks.0.attn.qkv.weight", entry(.bf16, &.{ 24, 8 }));
    try sink.map.put(mem, "mtp.layers.0.mlp.gate_proj.weight", entry(.bf16, &.{ 32, 16 }));
    const stats = try weights.admitLayout(a, &c, .conditional, sink.map, .tfp6, &p);
    try std.testing.expectEqual(weights.SharedExpert.tfp6, stats.shared_expert);
    // A routed-expert tensor in safetensors is refused: routed weights must be packed.
    // safetensors_moe.detect requires one uniform expert layout across layers, so the
    // stray layer-0 tensor fails the layout check at the next layer's experts prefix.
    const routed = layer0 ++ "experts.0.gate_proj.weight";
    try sink.map.put(mem, routed, entry(.bf16, &.{ 16, 32 }));
    try std.testing.expectError(error.UnsupportedQwen4, weights.admitLayout(a, &c, .conditional, sink.map, .tfp6, &p));
    try std.testing.expectEqualStrings("model.language_model.layers.1.mlp.experts", p.name());
}
