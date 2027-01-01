const std = @import("std");
const cfg = @import("config.zig");
const parse = cfg.parse;
const Config = cfg.Config;
const Kind = cfg.Kind;
const Span = cfg.Span;
const Mode = cfg.Mode;
const split = cfg.split;
const object = cfg.object;
const eos_ids = @import("checkpoint_eos");

const fixture =
    \\{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,
    \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":97,
    \\"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":16,
    \\"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"eos_token_id":[2,11]}
;

fn edit(a: std.mem.Allocator, key: []const u8, value: std.json.Value) ![]u8 {
    var p = try std.json.parseFromSlice(std.json.Value, a, fixture, .{});
    defer p.deinit();
    try p.value.object.put(p.arena.allocator(), key, value);
    return std.json.Stringify.valueAlloc(a, p.value, .{});
}

test "flat config preserves dimensions and interval schedule" {
    const c = try parse(std.testing.allocator, fixture, null);
    try std.testing.expectEqual(@as(usize, 128), c.qDim());
    try std.testing.expectEqual(@as(usize, 32), c.kvDim());
    try std.testing.expectEqual(@as(usize, 128), c.gdnQkvDim());
    try std.testing.expectEqual(Kind.linear, c.kind(0));
    try std.testing.expectEqual(Kind.attention, c.kind(3));
}

test "nested config merges generation EOS in stable order" {
    const a = std.testing.allocator;
    const text = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3_5\",\"eos_token_id\":[11,2],\"text_config\":{s}}}", .{fixture});
    defer a.free(text);
    const c = try parse(a, text, "{\"eos_token_id\":[2,3,11]}");
    try std.testing.expectEqualSlices(u32, &.{ 11, 2, 3 }, c.eos[0..c.eos_count]);
    try std.testing.expect(c.isEos(3) and !c.isEos(4));
}

test "explicit layer types preserve their order" {
    const a = std.testing.allocator;
    var p = try std.json.parseFromSlice(std.json.Value, a, "[\"full_attention\",\"linear_attention\",\"full_attention\",\"linear_attention\"]", .{});
    defer p.deinit();
    const json = try edit(a, "layer_types", p.value);
    defer a.free(json);
    const c = try parse(a, json, null);
    try std.testing.expectEqualSlices(Kind, &.{ .attention, .linear, .attention, .linear }, c.kinds[0..4]);
}

test "null layer types read as absent, and an interval they contradict is refused by both names" {
    const a = std.testing.allocator;
    const absent = try edit(a, "layer_types", .null);
    defer a.free(absent);
    try std.testing.expectEqualSlices(Kind, &.{ .linear, .linear, .linear, .attention }, (try parse(a, absent, null)).kinds[0..4]);
    var p = try std.json.parseFromSlice(std.json.Value, a, fixture, .{});
    defer p.deinit();
    const types = try std.json.parseFromSlice(std.json.Value, a, "[\"linear_attention\",\"full_attention\",\"linear_attention\",\"full_attention\"]", .{});
    defer types.deinit();
    try p.value.object.put(p.arena.allocator(), "layer_types", types.value);
    try p.value.object.put(p.arena.allocator(), "full_attention_interval", .{ .integer = 4 });
    const both = try std.json.Stringify.valueAlloc(a, p.value, .{});
    defer a.free(both);
    try std.testing.expectError(error.LayerTypesContradictFullAttentionInterval, parse(a, both, null));
}

test "rope parameters preserve precision and section metadata" {
    const a = std.testing.allocator;
    const p = try std.json.parseFromSlice(std.json.Value, a, "{\"rope_theta\":1234567.25,\"partial_rotary_factor\":0.5,\"mrope_section\":[2,1,1]}", .{});
    defer p.deinit();
    const json = try edit(a, "rope_parameters", p.value);
    defer a.free(json);
    const c = try parse(a, json, null);
    try std.testing.expectEqual(@as(f64, 1234567.25), c.rope_theta);
    try std.testing.expectEqual(@as(usize, 8), c.rope_dims);
    try std.testing.expectEqualSlices(usize, &.{ 2, 1, 1 }, &c.mrope_section);
}

test "a scaled rope (rope_type or type yarn, a rope_scaling block) is refused; an explicit default is read" {
    const a = std.testing.allocator;
    for ([_][]const u8{ "{\"rope_type\":\"yarn\",\"factor\":4.0,\"rope_theta\":10000000}", "{\"type\":\"yarn\",\"rope_theta\":10000000}" }) |text| {
        const p = try std.json.parseFromSlice(std.json.Value, a, text, .{});
        defer p.deinit();
        const json = try edit(a, "rope_parameters", p.value);
        defer a.free(json);
        try std.testing.expectError(error.UnsupportedRopeScaling, parse(a, json, null));
    }
    const scaling = try std.json.parseFromSlice(std.json.Value, a, "{\"type\":\"yarn\",\"factor\":4.0}", .{});
    defer scaling.deinit();
    const scaled = try edit(a, "rope_scaling", scaling.value);
    defer a.free(scaled);
    try std.testing.expectError(error.UnsupportedRopeScaling, parse(a, scaled, null));
    const plain = try std.json.parseFromSlice(std.json.Value, a, "{\"rope_type\":\"default\",\"rope_theta\":10000000}", .{});
    defer plain.deinit();
    const json = try edit(a, "rope_parameters", plain.value);
    defer a.free(json);
    _ = try parse(a, json, null);
}

test "Qwen3.5-MoE accepts --rope-yarn 4 over 262,144 and reaches 1,048,576 with exact YaRN frequencies" {
    const a = std.testing.allocator;
    const moe_256k = try std.mem.replaceOwned(
        u8,
        a,
        hf_fixture,
        "\"eos_token_id\":248044",
        "\"max_position_embeddings\":262144,\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25,\"type\":\"default\"},\"eos_token_id\":248044",
    );
    defer a.free(moe_256k);
    const c = try cfg.parseWithOptions(a, moe_256k, null, .{ .rope_yarn = 4.0 });
    try std.testing.expectEqual(@as(usize, 1048576), c.max_position);
    const y = @import("core").rope_yarn.yarn(10000000, 4.0, 262144);
    try std.testing.expectEqual(y.scale, c.rope.yarn.scale);
    try std.testing.expectEqualSlices(f32, &y.freq, &c.rope.yarn.freq);
    // rope_parameters without an explicit type/rope_type still applies --rope-yarn
    const no_type = try std.mem.replaceOwned(u8, a, moe_256k, ",\"type\":\"default\"", "");
    defer a.free(no_type);
    const c2 = try cfg.parseWithOptions(a, no_type, null, .{ .rope_yarn = 4.0 });
    try std.testing.expectEqual(@as(usize, 1048576), c2.max_position);
    try std.testing.expectEqual(y.scale, c2.rope.yarn.scale);
    // Config-embedded static YaRN works and conflicts with a mismatched --rope-yarn factor.
    const emb_yarn = try std.mem.replaceOwned(
        u8,
        a,
        hf_fixture,
        "\"eos_token_id\":248044",
        "\"max_position_embeddings\":524288,\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":0.25,\"rope_type\":\"yarn\",\"factor\":2.0,\"original_max_position_embeddings\":262144},\"eos_token_id\":248044",
    );
    defer a.free(emb_yarn);
    const c3 = try cfg.parseWithOptions(a, emb_yarn, null, .{});
    try std.testing.expectEqual(@as(usize, 524288), c3.max_position);
    try std.testing.expectError(error.RopeYarnConflict, cfg.parseWithOptions(a, emb_yarn, null, .{ .rope_yarn = 4.0 }));
    try std.testing.expectError(error.RopeYarnFactor, cfg.parseWithOptions(a, moe_256k, null, .{ .rope_yarn = 0.5 }));
    // Non-64 rotary dimensions are refused under YaRN so glue.metal yarn_freq[32] cannot read out of bounds.
    const r128 = try std.mem.replaceOwned(u8, a, moe_256k, "\"partial_rotary_factor\":0.25", "\"partial_rotary_factor\":0.5");
    defer a.free(r128);
    try std.testing.expectError(error.UnsupportedRopeScaling, cfg.parseWithOptions(a, r128, null, .{ .rope_yarn = 4.0 }));
    const r32 = try std.mem.replaceOwned(u8, a, moe_256k, "\"partial_rotary_factor\":0.25", "\"partial_rotary_factor\":0.125");
    defer a.free(r32);
    try std.testing.expectError(error.UnsupportedRopeScaling, cfg.parseWithOptions(a, r32, null, .{ .rope_yarn = 4.0 }));
}

test "a routed config reads its experts, the shared expert's width as the layer's and the routing flag" {
    const a = std.testing.allocator;
    const json = hf_fixture;
    const c = try parse(a, json, null);
    try std.testing.expect(c.moe());
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 8), c.top_k);
    try std.testing.expectEqual(@as(usize, 1024), c.moe_intermediate);
    try std.testing.expectEqual(@as(usize, 1024), c.intermediate);
    try std.testing.expect(c.renorm); // absent: renormalized
    try std.testing.expectEqual(Kind.attention, c.kind(3));
    try std.testing.expectEqual(Kind.linear, c.kind(2));
    // a routed model type without experts, and a dense one with them, are refused
    const dense_typed = try std.mem.replaceOwned(u8, a, json, "\"num_experts\":256", "\"num_experts\":0");
    defer a.free(dense_typed);
    try std.testing.expectError(error.NotQwenDense, parse(a, dense_typed, null));
}

/// An HF-layout checkpoint: its ids sit in text_config and its vocabulary is the real 27B's.
const hf_fixture =
    \\{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":3072,"intermediate_size":1024,
    \\"moe_intermediate_size":1024,"shared_expert_intermediate_size":1024,"num_experts":256,"num_experts_per_tok":8,
    \\"num_hidden_layers":48,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
    \\"linear_num_key_heads":16,"linear_num_value_heads":64,"linear_key_head_dim":128,"linear_value_head_dim":128,
    \\"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"eos_token_id":248044}}
;

test "qwen27: generation_config.json adds <|im_end|> to an HF-layout config's end ids" {
    const a = std.testing.allocator;
    const generation = "{\"eos_token_id\":[248046,248044]}";
    const merged = try parse(a, hf_fixture, generation);
    // the tower's own id first, then generation_config.json's new one, each kept once
    try std.testing.expectEqualSlices(u32, &.{ 248044, 248046 }, merged.eos[0..merged.eos_count]);
    // main's behaviour: without the file text_config's id stands alone, which is why the loader passes it
    const alone = try parse(a, hf_fixture, null);
    try std.testing.expectEqualSlices(u32, &.{248044}, alone.eos[0..alone.eos_count]);
    // core's shared reader gives the same ids for the same two documents
    const model = try std.json.parseFromSlice(std.json.Value, a, hf_fixture, .{});
    defer model.deinit();
    const gen = try std.json.parseFromSlice(std.json.Value, a, generation, .{});
    defer gen.deinit();
    const shared = try eos_ids.resolve(a, model.value, gen.value, 248320);
    defer a.free(shared);
    try std.testing.expectEqualSlices(u32, &.{ 248044, 248046 }, shared);
}

/// mlx-community/Qwen3.6-35B-A3B-4bit's text_config (its MTP and vision fields left out): no intermediate_size.
pub const a3b_json =
    \\{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text","hidden_size":2048,
    \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"num_experts":256,"num_experts_per_tok":8,
    \\"num_hidden_layers":40,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"vocab_size":248320,
    \\"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,
    \\"linear_conv_kernel_dim":4,"partial_rotary_factor":0.25,"attn_output_gate":true,"eos_token_id":248044}}
;

test "Qwen3.6-35B-A3B's config reads as routed experts of 512 over 2,048, the shared expert's width as the layer's" {
    const c = try parse(std.testing.allocator, a3b_json, null);
    try std.testing.expect(c.moe());
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 512), c.intermediate);
    try std.testing.expectEqual(@as(usize, 512), c.moe_intermediate);
    try std.testing.expectEqual(@as(usize, 8), c.top_k);
    try std.testing.expectEqual(@as(usize, 32), c.v_heads);
    try std.testing.expect(c.renorm); // absent: renormalized
    try std.testing.expectEqual(Kind.attention, c.kind(39));
    try std.testing.expectEqual(Kind.linear, c.kind(38));
}

test "a routed config refuses a rank split" {
    var c = model27();
    c.experts = 256;
    c.top_k = 8;
    c.moe_intermediate = c.intermediate;
    try std.testing.expectError(error.BadShard, split(&c, 0, 2, .full));
    try std.testing.expectError(error.BadShard, split(&c, 1, 2, .mlp));
}

test "dense config refuses MoE and tied embedding heads" {
    const a = std.testing.allocator;
    const moe = try edit(a, "num_experts", .{ .integer = 8 });
    defer a.free(moe);
    try std.testing.expectError(error.NotQwenDense, parse(a, moe, null));
    const tied = try edit(a, "tie_word_embeddings", .{ .bool = true });
    defer a.free(tied);
    try std.testing.expectError(error.TiedEmbeddingHead, parse(a, tied, null));
}

test "a tied head parses only with its switch, dense, and marks the config" {
    const a = std.testing.allocator;
    const tied = try edit(a, "tie_word_embeddings", .{ .bool = true });
    defer a.free(tied);
    var p: cfg.Problem = .{};
    try std.testing.expectError(error.TiedEmbeddingHead, cfg.parseTied(a, tied, null, &p, false));
    try std.testing.expect((try cfg.parseTied(a, tied, null, &p, true)).tied_head);
    const untied = try edit(a, "tie_word_embeddings", .{ .bool = false });
    defer a.free(untied);
    try std.testing.expect(!(try cfg.parseTied(a, untied, null, &p, true)).tied_head);
}

test "invalid scalar shapes and types fail without a cast trap" {
    const a = std.testing.allocator;
    for ([_]std.json.Value{ .{ .integer = -1 }, .{ .integer = 0 }, .{ .bool = true }, .{ .integer = 4294967296 } }) |v| {
        const json = try edit(a, "hidden_size", v);
        defer a.free(json);
        try std.testing.expectError(error.BadConfig, parse(a, json, null));
    }
    const json = try edit(a, "num_hidden_layers", .{ .integer = 129 });
    defer a.free(json);
    try std.testing.expectError(error.BadConfig, parse(a, json, null));
}

test "missing and out of vocabulary EOS fail" {
    const a = std.testing.allocator;
    const missing = try edit(a, "eos_token_id", .null);
    defer a.free(missing);
    try std.testing.expectError(error.MissingEos, parse(a, missing, null));
    const c = try parse(a, missing, "{\"eos_token_id\":7}");
    try std.testing.expect(c.isEos(7));
    const wrong = try edit(a, "eos_token_id", .{ .integer = 97 });
    defer a.free(wrong);
    try std.testing.expectError(error.BadEos, parse(a, wrong, null));
}

test "malformed layer and rope metadata fail" {
    const a = std.testing.allocator;
    const layers = try edit(a, "layer_types", .{ .bool = true });
    defer a.free(layers);
    try std.testing.expectError(error.BadLayerTypes, parse(a, layers, null));
    const rope = try edit(a, "partial_rotary_factor", .{ .float = 2 });
    defer a.free(rope);
    try std.testing.expectError(error.BadConfig, parse(a, rope, null));
    try std.testing.expectError(error.BadConfig, parse(a, "[]", null));
}

test "head grouping requires complete key and value groups" {
    const a = std.testing.allocator;
    const attention = try edit(a, "num_key_value_heads", .{ .integer = 3 });
    defer a.free(attention);
    try std.testing.expectError(error.BadConfig, parse(a, attention, null));
    const gdn = try edit(a, "linear_num_value_heads", .{ .integer = 3 });
    defer a.free(gdn);
    try std.testing.expectError(error.BadConfig, parse(a, gdn, null));
}

test "text execution refuses unsupported gates and activation contracts" {
    const a = std.testing.allocator;
    const gate = try edit(a, "attn_output_gate", .{ .bool = false });
    defer a.free(gate);
    try std.testing.expectError(error.UnsupportedAttentionGate, parse(a, gate, null));
    const act = try edit(a, "output_gate_type", .{ .string = "sigmoid" });
    defer a.free(act);
    try std.testing.expectError(error.UnsupportedAttentionGate, parse(a, act, null));
    const state = try edit(a, "linear_attn_state_dtype", .{ .string = "bfloat16" });
    defer a.free(state);
    try std.testing.expectError(error.UnsupportedStateType, parse(a, state, null));
}

/// The real 27B's shapes, so the shard arithmetic is pinned against the checkpoint rather than a toy config.
fn model27() Config {
    return .{
        .hidden = 5120,
        .intermediate = 17408,
        .layers = 64,
        .vocab = 248320,
        .heads = 24,
        .kv_heads = 4,
        .head_dim = 256,
        .k_heads = 16,
        .v_heads = 48,
        .dk = 128,
        .dv = 128,
        .conv_kernel = 4,
        .eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 1e7,
    };
}

fn expectSpan(span: Span, from: usize, len: usize) !void {
    try std.testing.expectEqual(from, span.from);
    try std.testing.expectEqual(len, span.len);
}

test "a full shard takes whole heads and boundary-aligned row blocks" {
    var d = model27();
    const s = try split(&d, 1, 2, .full);
    try std.testing.expectEqual(@as(usize, 64), s.local.layers);
    try std.testing.expectEqual(@as(usize, 12), s.local.heads);
    try std.testing.expectEqual(@as(usize, 2), s.local.kv_heads);
    try std.testing.expectEqual(@as(usize, 8), s.local.k_heads);
    try std.testing.expectEqual(@as(usize, 24), s.local.v_heads);
    try std.testing.expectEqual(@as(usize, 8704), s.local.intermediate);
    try std.testing.expectEqual(@as(usize, 124160), s.local.vocab);
    try std.testing.expect(s.splitsAttention());
    // q and its gate interleave every head: rank 1 starts at head 12, a 2*head_dim (512) boundary
    try expectSpan(s.qRows(), 6144, 6144);
    try std.testing.expectEqual(@as(usize, 0), s.qRows().from % (2 * s.global.head_dim));
    try expectSpan(s.kvRows(), 512, 512);
    // GDN q | k | v is one tensor of three blocks: q and k split 8 of 16 heads, v splits 24 of 48
    const blocks = s.qkvSpans();
    try expectSpan(blocks[0], 1024, 1024);
    try expectSpan(blocks[1], 3072, 1024);
    try expectSpan(blocks[2], 7168, 3072);
    try std.testing.expectEqual(@as(usize, 5120), blocks[0].len + blocks[1].len + blocks[2].len);
    const conv = s.convSpans();
    for (blocks, conv) |want, got| {
        try expectSpan(got, want.from, want.len);
    }
    try expectSpan(s.zRows(), 3072, 3072);
    try expectSpan(s.valueRows(), 24, 24);
    try expectSpan(s.abRows(), 0, 48);
    try expectSpan(s.intermediateRows(), 8704, 8704);
    try expectSpan(s.vocabRows(), 124160, 124160);
    // o_proj, out_proj and down_proj own rows of the hidden width, each over the whole input K
    try expectSpan(s.outputRows(), 2560, 2560);
}

test "the embedding bound is the whole table on a pair rank, not the shard's width" {
    var d = model27();
    const s = try split(&d, 1, 2, .full);
    // the table keeps 248320 rows on both ranks while the head's shard is 124160 wide
    try std.testing.expectEqual(@as(usize, 124160), s.local.vocab);
    try std.testing.expectEqual(@as(u32, 248320), try cfg.embedBound(&s.local, 248320));
    try std.testing.expectEqual(@as(u32, 248320), try cfg.embedBound(&s.global, 248320));
    // a bound below the shard's own width is a table that lost rows, so it stays an error
    try std.testing.expectError(error.BadEmbedding, cfg.embedBound(&s.local, 124159));
}

test "rank 0's blocks start at the tensor's front" {
    var d = model27();
    const s = try split(&d, 0, 2, .full);
    try expectSpan(s.qRows(), 0, 6144);
    try expectSpan(s.kvRows(), 0, 512);
    const blocks = s.qkvSpans();
    try expectSpan(blocks[0], 0, 1024);
    try expectSpan(blocks[1], 2048, 1024);
    try expectSpan(blocks[2], 4096, 3072);
    try expectSpan(s.zRows(), 0, 3072);
    try expectSpan(s.valueRows(), 0, 24);
    try expectSpan(s.outputRows(), 0, 2560);
}

test "the GDN qkv blocks tile the global tensor exactly across ranks" {
    var seen: [10240]bool = @splat(false);
    for (0..2) |r| {
        var d = model27();
        const s = try split(&d, @intCast(r), 2, .full);
        for (s.qkvSpans()) |span| {
            try std.testing.expect(span.end() <= seen.len);
            for (span.from..span.end()) |i| {
                try std.testing.expect(!seen[i]);
                seen[i] = true;
            }
        }
    }
    for (seen) |hit| try std.testing.expect(hit);
}

test "an mlp shard replicates attention and splits only the mlp and the head" {
    var d = model27();
    const s = try split(&d, 1, 2, .mlp);
    try std.testing.expect(!s.splitsAttention());
    try std.testing.expectEqual(@as(usize, 24), s.local.heads);
    try std.testing.expectEqual(@as(usize, 4), s.local.kv_heads);
    try std.testing.expectEqual(@as(usize, 16), s.local.k_heads);
    try std.testing.expectEqual(@as(usize, 48), s.local.v_heads);
    try std.testing.expectEqual(@as(usize, 8704), s.local.intermediate);
    try std.testing.expectEqual(@as(usize, 124160), s.local.vocab);
    try expectSpan(s.qRows(), 0, 12288);
    try expectSpan(s.kvRows(), 0, 1024);
    const blocks = s.qkvSpans();
    try expectSpan(blocks[0], 0, 2048);
    try expectSpan(blocks[1], 2048, 2048);
    try expectSpan(blocks[2], 4096, 6144);
    try expectSpan(s.zRows(), 0, 6144);
    try expectSpan(s.abRows(), 0, 48);
    // attention is replicated, so every value head is this rank's: A_log and dt_bias stay whole too
    try expectSpan(s.valueRows(), 0, 48);
    try expectSpan(s.intermediateRows(), 8704, 8704);
    // an mlp shard keeps the mixers and down_proj replicated, so their output rows are the whole width
    try expectSpan(s.outputRows(), 0, 5120);
}

test "the fused zba row keeps the tiled projection and each rank's a and b" {
    for ([_]Mode{ .full, .mlp }) |mode| {
        var d = model27();
        const s = try split(&d, 1, 2, mode);
        const c = s.local;
        try std.testing.expectEqual(@as(usize, 0), c.zbaDim() % 32);
        const whole_attention = mode == .mlp;
        const ranks: usize = c.ranks;
        const b_width = c.v_heads * (if (whole_attention) 1 else ranks);
        const head0 = if (whole_attention) 0 else c.v_heads;
        try std.testing.expectEqual(c.gdnValueDim() + 2 * b_width, c.zbaDim());
        try std.testing.expectEqual(c.gdnValueDim() + head0, c.zbaB());
        try std.testing.expectEqual(c.gdnValueDim() + b_width + head0, c.zbaA());
        try std.testing.expectEqual(c.zbaDim(), c.zbaA() + c.v_heads);
        var e = model27();
        const z = try split(&e, 0, 2, mode);
        try std.testing.expectEqual(z.local.gdnValueDim(), z.local.zbaB());
        try std.testing.expectEqual(z.local.gdnValueDim() + 48, z.local.zbaA());
    }
    // one Mac is today's layout: z | b | a, each value head once
    const u = model27();
    try std.testing.expectEqual(@as(usize, 6144), u.zbaB());
    try std.testing.expectEqual(@as(usize, 6192), u.zbaA());
    try std.testing.expectEqual(@as(usize, 6240), u.zbaDim());
}

test "minicpmo 5.5: qwen27 parses flat and nested llm_config checkpoints and rejects bad minicpmo configs" {
    const gpa = std.testing.allocator;
    const flat =
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","text_model_type":"qwen3_5_moe_text","version":"5.5",
        \\"mrope_mode":"canvas","init_vision":true,"init_audio":true,"init_tts":true,"eos_token_id":1,
        \\"tie_word_embeddings":false,"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,
        \\"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"intermediate_size":512,
        \\"linear_conv_kernel_dim":4,"linear_key_head_dim":128,"linear_num_key_heads":16,
        \\"linear_num_value_heads":32,"linear_value_head_dim":128,"vocab_size":248168,
        \\"max_position_embeddings":262144,"rms_norm_eps":1e-6,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}}
    ;
    const c = try parse(gpa, flat, null);
    try std.testing.expect(c.moe());
    try std.testing.expectEqual(@as(usize, 2048), c.hidden);
    try std.testing.expectEqual(@as(usize, 4), c.layers);
    try std.testing.expectEqual(@as(usize, 256), c.experts);
    try std.testing.expectEqual(@as(usize, 8), c.top_k);
    try std.testing.expectEqual(@as(usize, 248168), c.vocab);
    try std.testing.expectEqual(@as(usize, 512), c.moe_intermediate);
    try std.testing.expectEqual(@as(usize, 512), c.intermediate);
    try std.testing.expectEqual(@as(usize, 262144), c.max_position);

    const nested =
        \\{"architectures":["MiniCPMO"],"model_type":"minicpmo","version":"5.5","eos_token_id":1,"llm_config":{
        \\"model_type":"qwen3_5_moe_text","tie_word_embeddings":false,"hidden_size":2048,"num_hidden_layers":4,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"num_experts":256,"num_experts_per_tok":8,
        \\"moe_intermediate_size":512,"shared_expert_intermediate_size":512,"linear_conv_kernel_dim":4,
        \\"linear_key_head_dim":128,"linear_num_key_heads":16,"linear_num_value_heads":32,
        \\"linear_value_head_dim":128,"vocab_size":248168,"max_position_embeddings":262144,"rms_norm_eps":1e-6,
        \\"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}}}
    ;
    const cn = try parse(gpa, nested, null);
    try std.testing.expect(cn.moe());
    try std.testing.expectEqual(@as(usize, 248168), cn.vocab);

    const bad_backbone = try std.mem.replaceOwned(u8, gpa, flat, "\"qwen3_5_moe_text\"", "\"qwen2\"");
    defer gpa.free(bad_backbone);
    try std.testing.expectError(error.NotQwenDense, parse(gpa, bad_backbone, null));

    const bad_ver = try std.mem.replaceOwned(u8, gpa, flat, "\"5.5\"", "\"4.0\"");
    defer gpa.free(bad_ver);
    try std.testing.expectError(error.NotQwenDense, parse(gpa, bad_ver, null));
}
