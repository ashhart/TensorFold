//! River-1 host admission: pinned `riverai-org/River-1-Base` config, 2,949-tensor layout, and Engram checks.
const std = @import("std");
const config = @import("config.zig");
const layout = @import("layout.zig");

// Public HF metadata: riverai-org/River-1-Base @ 89ec1a28776df17cd27a4289a83b4ff00e93e298.
const official_config = @embedFile("fixtures/config.json");

fn edited(a: std.mem.Allocator, from: []const u8, to: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, official_config, from) orelse return error.TestEditNotFound;
    try std.testing.expect(std.mem.indexOfPos(u8, official_config, at + 1, from) == null);
    return std.mem.replaceOwned(u8, a, official_config, from, to);
}

test "River-1 config: pinned River-1-Base parses to exact hybrid SWA + projected-MLA + MoE + Engram geometry" {
    const cfg = try config.parse(std.testing.allocator, official_config);
    try std.testing.expect(std.meta.eql(cfg, config.river1_base));
    try std.testing.expectEqual(@as(usize, 62), cfg.layers);
    try std.testing.expectEqual(@as(usize, 16), cfg.globalLayerCount());
    try std.testing.expectEqual(@as(usize, 46), cfg.localLayerCount());
    try std.testing.expect(!cfg.isGlobalLayer(0));
    try std.testing.expect(cfg.isGlobalLayer(3));
    try std.testing.expect(cfg.isGlobalLayer(59));
    try std.testing.expect(!cfg.isGlobalLayer(60));
    try std.testing.expect(cfg.isGlobalLayer(61));
    try std.testing.expectEqual(@as(?usize, 0), cfg.engramSlot(1));
    try std.testing.expectEqual(@as(?usize, 1), cfg.engramSlot(30));
    try std.testing.expectEqual(@as(?usize, null), cfg.engramSlot(0));
}

test "River-1 config: fail-closed refusals on mutated identity, contract, geometry, and malformed fields" {
    const a = std.testing.allocator;
    const Case = struct { []const u8, []const u8, anyerror };
    const cases = [_]Case{
        .{ "\"model_type\": \"river_1\"", "\"model_type\": \"river_2\"", error.UnsupportedRiver1Config },
        .{ "\"River1ForCausalLM\"", "\"River1ForSequenceClassification\"", error.UnsupportedRiver1Config },
        .{ "\"dtype\": \"bfloat16\"", "\"dtype\": \"float16\"", error.UnsupportedRiver1Config },
        .{ "\"torch_dtype\": \"bfloat16\"", "\"torch_dtype\": \"float32\"", error.UnsupportedRiver1Config },
        .{ "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true", error.UnsupportedRiver1Config },
        .{ "\"rotary_pairs\": \"adjacent\"", "\"rotary_pairs\": \"interleaved\"", error.UnsupportedRiver1Config },
        .{ "\"rope_on_global_layers\": false", "\"rope_on_global_layers\": true", error.UnsupportedRiver1Config },
        .{ "\"global_mla_projected\": true", "\"global_mla_projected\": false", error.UnsupportedRiver1Config },
        .{ "\"global_ssmax\": true", "\"global_ssmax\": false", error.UnsupportedRiver1Config },
        .{ "\"mhc_pre_simplex\": true", "\"mhc_pre_simplex\": false", error.UnsupportedRiver1Config },
        .{ "\"mhc_pre_softcap\": null", "\"mhc_pre_softcap\": 2.0", error.UnsupportedRiver1Config },
        .{ "\"fp8_gemms\": \"dense_experts\"", "\"fp8_gemms\": \"all\"", error.UnsupportedRiver1Config },
        .{ "\"use_cache\": true", "\"use_cache\": true, \"unknown_knob\": 1", error.UnsupportedRiver1Config },
        .{ "\"num_hidden_layers\": 62", "\"num_hidden_layers\": 64", error.UnsupportedRiver1Geometry },
        .{ "\"sliding_window\": 2048", "\"sliding_window\": 4096", error.UnsupportedRiver1Geometry },
        .{ "\"num_experts\": 1536", "\"num_experts\": 1024", error.UnsupportedRiver1Geometry },
        .{ "\"num_key_value_heads\": 16", "\"num_key_value_heads\": 8", error.BadRiver1Attention },
        .{ "\"rotary_dim\": 64", "\"rotary_dim\": 63", error.BadRiver1Attention },
        .{ "\"num_experts_per_token\": 16", "\"num_experts_per_token\": 2048", error.BadRiver1Moe },
        .{ "\"router_fp32_first_layers\": 1", "\"router_fp32_first_layers\": 63", error.BadRiver1Moe },
        .{ "\"bos_token_id\": 128000", "\"bos_token_id\": 128256", error.BadRiver1Tokens },
        .{ "\"hidden_size\": 8192", "\"hidden_size\": \"8192\"", error.BadRiver1Config },
    };
    for (cases) |case| {
        const text = try edited(a, case[0], case[1]);
        defer a.free(text);
        _ = config.parse(a, text) catch |err| {
            try std.testing.expectEqual(case[2], err);
            continue;
        };
        return error.TestUnexpectedResult;
    }
}

const Map = std.StringHashMapUnmanaged(layout.Found);

const Index = struct {
    table: *const Map,

    pub fn find(self: Index, name: []const u8) !?layout.Found {
        return self.table.get(name);
    }

    pub const Keys = struct {
        it: Map.KeyIterator,

        pub fn next(self: *Keys) ?[]const u8 {
            return if (self.it.next()) |k| k.* else null;
        }
    };

    pub fn keys(self: Index) Keys {
        return .{ .it = self.table.keyIterator() };
    }
};

test "River-1 layout: exact 2,949 tensors and 5,323,221,972,324 bytes match pinned HF metadata and refuse mismatches" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const list = try layout.expected(arena.allocator(), config.river1_base);
    try std.testing.expectEqual(layout.base_tensor_count, list.len);
    try std.testing.expectEqual(layout.base_total_bytes, try layout.totalBytes(a, config.river1_base));

    var table: Map = .empty;
    defer table.deinit(a);
    try table.ensureTotalCapacity(a, @intCast(list.len + 1));
    for (list) |t| {
        table.putAssumeCapacity(t.name, .{ .dtype = t.dtype, .rank = t.rank, .shape = t.shape });
    }
    var diag: layout.Diag = .{};
    try layout.check(a, config.river1_base, Index{ .table = &table }, &diag);

    // Layer 0 router MUST be F32, layer 1 router MUST be BF16 (`router_fp32_first_layers == 1`).
    try std.testing.expectEqual(layout.DType.f32, table.get("layers.0.mlp.router").?.dtype);
    try std.testing.expectEqual(layout.DType.bf16, table.get("layers.1.mlp.router").?.dtype);
    table.getPtr("layers.0.mlp.router").?.dtype = .bf16;
    try std.testing.expectError(error.River1TensorDtype, layout.check(a, config.river1_base, Index{ .table = &table }, &diag));
    try std.testing.expectEqualStrings("layers.0.mlp.router", diag.name());
    table.getPtr("layers.0.mlp.router").?.dtype = .f32;

    table.getPtr("layers.1.mlp.router").?.dtype = .f32;
    try std.testing.expectError(error.River1TensorDtype, layout.check(a, config.river1_base, Index{ .table = &table }, &diag));
    try std.testing.expectEqualStrings("layers.1.mlp.router", diag.name());
    table.getPtr("layers.1.mlp.router").?.dtype = .bf16;

    // Shape mismatch on global projected-MLA tensor refused with exact diagnostic name.
    table.getPtr("layers.3.attn.w_c").?.shape[1] = 256;
    try std.testing.expectError(error.River1TensorShape, layout.check(a, config.river1_base, Index{ .table = &table }, &diag));
    try std.testing.expectEqualStrings("layers.3.attn.w_c", diag.name());
    table.getPtr("layers.3.attn.w_c").?.shape[1] = 512;

    // Missing tensor refused.
    const removed = table.fetchRemove("layers.30.engram.table").?;
    try std.testing.expectError(error.MissingRiver1Tensor, layout.check(a, config.river1_base, Index{ .table = &table }, &diag));
    try std.testing.expectEqualStrings("layers.30.engram.table", diag.name());
    table.putAssumeCapacity(removed.key, removed.value);

    // Unexpected extra tensor refused.
    table.putAssumeCapacity("layers.0.attn.w_c", .{ .dtype = .bf16, .rank = 2, .shape = .{ 8192, 512, 0 } });
    try std.testing.expectError(error.UnexpectedRiver1Tensor, layout.check(a, config.river1_base, Index{ .table = &table }, &diag));
    try std.testing.expectEqualStrings("layers.0.attn.w_c", diag.name());
}

test "River-1 Engram metadata: exact public HF offsets and primes sum to table_rows and refuse drift" {
    const l1_mult = [_]u64{ 12944562661429, 83694578352269, 937845861741, 87943676100345 };
    const l1_off = [_]u64{ 0, 30555509, 61111026, 91666555, 122222118, 152777705, 183333306, 213888917, 244444534, 275000183, 305555892, 336111605, 366667332, 397223063, 427778800, 458334551, 488890312, 519446121, 550001948, 580557787, 611113658, 641669545, 672225438, 702781339 };
    const l1_pri = [_]u64{ 30555509, 30555517, 30555529, 30555563, 30555587, 30555601, 30555611, 30555617, 30555649, 30555709, 30555713, 30555727, 30555731, 30555737, 30555751, 30555761, 30555809, 30555827, 30555839, 30555871, 30555887, 30555893, 30555901, 30555961 };
    const l30_mult = [_]u64{ 34510464038215, 50998785824843, 3035945935349, 83332039543783 };
    const l30_off = [_]u64{ 0, 30555977, 61112058, 91668191, 122224330, 152780481, 183336634, 213892805, 244448982, 275005253, 305561536, 336117869, 366674238, 397230611, 427786992, 458343403, 488899820, 519456261, 550012708, 580569159, 611125640, 641682139, 672238640, 702795163 };
    const l30_pri = [_]u64{ 30555977, 30556081, 30556133, 30556139, 30556151, 30556153, 30556171, 30556177, 30556271, 30556283, 30556333, 30556369, 30556373, 30556381, 30556411, 30556417, 30556441, 30556447, 30556451, 30556481, 30556499, 30556501, 30556523, 30556549 };
    const layers = [_]layout.EngramLayerMeta{
        .{ .layer = 1, .multipliers = &l1_mult, .offsets = &l1_off, .primes = &l1_pri, .rows = 733337300 },
        .{ .layer = 30, .multipliers = &l30_mult, .offsets = &l30_off, .primes = &l30_pri, .rows = 733351712 },
    };
    const meta: layout.EngramMeta = .{
        .schema_version = 1,
        .hash_algorithm = "splitmix64-multiplicative-xor-v1",
        .heads = 8,
        .max_ngram = 4,
        .pad_token_id = 128001,
        .layers = &layers,
    };
    try layout.checkEngramMeta(config.river1_base, meta);

    var bad_schema = meta;
    bad_schema.schema_version = 2;
    try std.testing.expectError(error.UnsupportedRiver1Engram, layout.checkEngramMeta(config.river1_base, bad_schema));

    var bad_off = l1_off;
    bad_off[1] += 1;
    var bad_layers = layers;
    bad_layers[0].offsets = &bad_off;
    var bad_meta = meta;
    bad_meta.layers = &bad_layers;
    try std.testing.expectError(error.BadRiver1EngramMeta, layout.checkEngramMeta(config.river1_base, bad_meta));
}

test "direct Config with zero global_every or zero KV-head divisors is rejected without panicking" {
    var bad_global_every = config.river1_base;
    bad_global_every.attn.global_every = 0;
    try std.testing.expectError(error.BadRiver1Attention, config.consistent(bad_global_every));
    try std.testing.expectError(error.BadRiver1Attention, layout.expected(std.testing.allocator, bad_global_every));
    try std.testing.expect(!bad_global_every.isGlobalLayer(0));
    try std.testing.expect(bad_global_every.isGlobalLayer(config.river1_base.layers - 1));

    var bad_global_kv = config.river1_base;
    bad_global_kv.attn.global_mla_kv_heads = 0;
    try std.testing.expectError(error.BadRiver1Attention, config.consistent(bad_global_kv));
    try std.testing.expectError(error.BadRiver1Attention, layout.expected(std.testing.allocator, bad_global_kv));

    var bad_local_kv = config.river1_base;
    bad_local_kv.attn.local_kv_heads = 0;
    bad_local_kv.attn.kv_heads = 0;
    try std.testing.expectError(error.BadRiver1Attention, config.consistent(bad_local_kv));
    try std.testing.expectError(error.BadRiver1Attention, layout.expected(std.testing.allocator, bad_local_kv));
}

test {
    _ = config;
    _ = layout;
}
