//! GLM-5.3's shape (model_type glm_moe_dsa) from config.json, and one Mac's share of it under tensor parallelism.
const std = @import("std");
const fields = @import("config_fields");
const cf = fields.Family(error.BadConfig);
pub const mlx_q4g64 = @import("mlx_q4g64.zig");

pub const max_layers = 96;
const exlr8_manifest = "manifests/exlr8-manifest-home.json";

const SplitTfq = enum { v5, v6 };

fn splitShardKind(name: []const u8) ?SplitTfq {
    const prefix = "moe_L";
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const kind: SplitTfq, const suffix: []const u8 = if (std.mem.endsWith(u8, name, ".tffp6"))
        .{ .v6, ".tffp6" }
    else if (std.mem.endsWith(u8, name, ".tffp5"))
        .{ .v5, ".tffp5" }
    else
        return null;
    if (name.len <= prefix.len + suffix.len) return null;
    const layer = name[prefix.len .. name.len - suffix.len];
    if (std.mem.indexOfNone(u8, layer, "0123456789") != null) return null;
    return kind;
}

/// Classify a glm_moe_dsa checkpoint directory without reading weight shards; EXLR8 always outranks other formats.
pub fn checkpointFormat(io: std.Io, path: []const u8) mlx_q4g64.CheckpointFormat {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return .unknown;
    defer dir.close(io);
    const manifest: ?std.Io.File.Stat = dir.statFile(io, exlr8_manifest, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return .unknown,
    };
    if (manifest != null) return .exlr8;

    var has_v5 = false;
    var has_v6 = false;
    var entries = dir.iterate();
    while (entries.next(io) catch return .unknown) |entry| {
        const kind = splitShardKind(entry.name) orelse continue;
        const stat = dir.statFile(io, entry.name, .{}) catch continue;
        if (stat.kind != .file) continue;
        switch (kind) {
            .v5 => has_v5 = true,
            .v6 => has_v6 = true,
        }
    }
    if (has_v6) return .split_tfq_v6;
    if (has_v5) return .split_tfq_v5;
    return switch (mlx_q4g64.detectInDir(io, dir)) {
        .mlx_q4g64 => .mlx_q4g64,
        .mlx_other => .mlx_other,
        .none => .unknown,
    };
}

/// Recognize unsupported GLM-5.3 checkpoint packs without reading weights or changing EXLR8 admission.
pub fn checkpointRefusal(io: std.Io, path: []const u8) ?[]const u8 {
    return switch (checkpointFormat(io, path)) {
        .exlr8, .unknown => null,
        .split_tfq_v6 => "GLM-5.3 TFQ v6 (.tffp6) checkpoints are not supported on Metal. " ++
            "Use the GLM-5.3 EXLR8 pack (kindlingai/glm-5.3-exlr8-k2-k3-k4).",
        .split_tfq_v5 => "GLM-5.3 TFQ (.tffp5) checkpoints are not supported on Metal. " ++
            "Use the GLM-5.3 EXLR8 pack (kindlingai/glm-5.3-exlr8-k2-k3-k4).",
        .mlx_q4g64 => "GLM-5.3 MLX affine 4-bit/64 (mlx-q4g64) checkpoints are not yet supported on Metal. " ++
            "Use the GLM-5.3 EXLR8 pack (kindlingai/glm-5.3-exlr8-k2-k3-k4).",
        .mlx_other => "GLM-5.3 MLX quantized checkpoints are not supported on Metal. " ++
            "Use the GLM-5.3 EXLR8 pack (kindlingai/glm-5.3-exlr8-k2-k3-k4).",
    };
}

/// The Metal owner's early refusal for an unsupported GLM-5.3 pack: other families and EXLR8 packs pass.
pub fn unsupportedCheckpoint(io: std.Io, model_type: []const u8, path: []const u8) ?[]const u8 {
    if (!std.mem.eql(u8, model_type, "glm_moe_dsa")) return null;
    return checkpointRefusal(io, path);
}

pub const Config = struct {
    hidden: u32 = 6144,
    layers: u32 = 78,
    vocab: u32 = 154880,
    eps: f32 = 1e-5,
    dense_layers: u32 = 3,
    dense_inter: u32 = 12288,
    experts: u32 = 256,
    topk: u32 = 8,
    moe_inter: u32 = 2048,
    routed_scale: f32 = 2.5,
    heads: u32 = 64,
    nope: u32 = 192,
    rope: u32 = 64,
    v_dim: u32 = 256,
    q_lora: u32 = 2048,
    kv_lora: u32 = 512,
    rope_theta: f64 = 8e6,
    i_heads: u32 = 32,
    i_dim: u32 = 128,
    i_topk: u32 = 2048,
    mtp: u32 = 1,
    eos: [3]u32 = .{ 154820, 154827, 154829 },
    eos_n: u32 = 3,
    /// Layer i runs its own indexer when set; otherwise it reuses the last full layer's top-k.
    full: std.StaticBitSet(max_layers) = .empty,
    /// This Mac's rank of `ranks`: its attention heads, dense rows, expert halves and vocabulary rows.
    rank: u32 = 0,
    ranks: u32 = 1,

    pub fn isMoe(c: *const Config, i: u32) bool {
        return i >= c.dense_layers;
    }
    pub fn qHead(c: *const Config) u32 {
        return c.nope + c.rope;
    }
    /// The attention heads this Mac runs: [head0, head0 + localHeads).
    pub fn localHeads(c: *const Config) u32 {
        return c.heads / c.ranks;
    }
    pub fn head0(c: *const Config) u32 {
        return c.rank * c.localHeads();
    }
    /// Each routed or shared expert's 128-channel halves this Mac holds: [half0, half0 + localHalves).
    pub fn localHalves(c: *const Config) u32 {
        return c.moe_inter / 128 / c.ranks;
    }
    pub fn half0(c: *const Config) u32 {
        return c.rank * c.localHalves();
    }
    pub fn localDense(c: *const Config) u32 {
        return c.dense_inter / c.ranks;
    }
    /// The head's vocabulary rows [lo, hi) this Mac computes.
    pub fn vocabPart(c: *const Config) [2]u32 {
        const n = c.vocab / c.ranks;
        return .{ c.rank * n, if (c.rank + 1 == c.ranks) c.vocab else (c.rank + 1) * n };
    }
    /// The full layer whose top-k layer i uses: itself when it has an indexer.
    pub fn indexFrom(c: *const Config, i: u32) u32 {
        var l = i;
        while (l > 0 and !c.full.isSet(l)) l -= 1;
        return l;
    }
};

fn int(o: std.json.ObjectMap, key: []const u8) !i64 {
    return cf.int(i64, o, key, fields.any_int);
}

fn u32Field(o: std.json.ObjectMap, key: []const u8) !u32 {
    return cf.int(u32, o, key, .{});
}

fn optInt(o: std.json.ObjectMap, key: []const u8, default: i64) !i64 {
    return cf.optInt(i64, o, key, .refused, fields.any_int, default);
}

const float = cf.floatField;
const str = cf.optString;

/// config.json of a glm_moe_dsa checkpoint; a shape the kernels do not take is refused.
pub fn parse(gpa: std.mem.Allocator, json: []const u8) !Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfig;
    const t = parsed.value.object;
    if (!std.mem.eql(u8, str(t, "model_type") orelse "", "glm_moe_dsa")) return error.NotGlmMoeDsa;
    return fromText(t);
}

/// The layer fields of `t`, whichever model_type holds them (GLM-5.4 nests them in text_config).
pub fn fromText(t: std.json.ObjectMap) !Config {
    var c: Config = .{};
    c.hidden = try u32Field(t, "hidden_size");
    c.layers = try u32Field(t, "num_hidden_layers");
    c.vocab = try u32Field(t, "vocab_size");
    c.eps = @floatCast(try float(t, "rms_norm_eps"));
    c.dense_layers = try u32Field(t, "first_k_dense_replace");
    c.dense_inter = try u32Field(t, "intermediate_size");
    c.experts = try u32Field(t, "n_routed_experts");
    c.topk = try u32Field(t, "num_experts_per_tok");
    if (c.experts == 0 or c.experts > 256 or c.topk == 0 or c.topk > c.experts or c.topk > 8)
        return error.UnsupportedGlmShape;
    c.moe_inter = try u32Field(t, "moe_intermediate_size");
    c.routed_scale = @floatCast(try float(t, "routed_scaling_factor"));
    c.heads = try u32Field(t, "num_attention_heads");
    c.nope = try u32Field(t, "qk_nope_head_dim");
    c.rope = try u32Field(t, "qk_rope_head_dim");
    c.v_dim = try u32Field(t, "v_head_dim");
    c.q_lora = try u32Field(t, "q_lora_rank");
    c.kv_lora = try u32Field(t, "kv_lora_rank");
    c.i_heads = try u32Field(t, "index_n_heads");
    c.i_dim = try u32Field(t, "index_head_dim");
    c.i_topk = try u32Field(t, "index_topk");
    c.mtp = try u32Field(t, "num_nextn_predict_layers");
    const rp = t.get("rope_parameters") orelse return error.BadConfig;
    if (rp != .object or !std.mem.eql(u8, str(rp.object, "rope_type") orelse "", "default")) return error.UnsupportedRope;
    c.rope_theta = try float(rp.object, "rope_theta");
    const types = t.get("indexer_types") orelse return error.BadConfig;
    if (types != .array or types.array.items.len != c.layers or c.layers > max_layers or c.mtp > max_layers - c.layers) return error.BadConfig;
    for (types.array.items, 0..) |v, i| {
        if (v != .string) return error.BadConfig;
        if (std.mem.eql(u8, v.string, "full")) c.full.set(i) else if (!std.mem.eql(u8, v.string, "shared")) return error.BadConfig;
    }
    if (!c.full.isSet(0)) return error.BadConfig;
    // the MTP layer runs its own indexer (its weights carry one)
    if (c.mtp > 0) c.full.set(c.layers);
    if (t.get("eos_token_id")) |v| if (v == .array and v.array.items.len <= 3) {
        c.eos_n = @intCast(v.array.items.len);
        for (v.array.items, 0..) |e, i| {
            if (e != .integer) return error.BadConfig;
            c.eos[i] = std.math.cast(u32, e.integer) orelse return error.BadConfig;
        }
    };
    const plain = (try optInt(t, "n_group", 1)) == 1 and (try optInt(t, "topk_group", 1)) == 1;
    const sigmoid = std.mem.eql(u8, str(t, "scoring_func") orelse "sigmoid", "sigmoid");
    const shaped = c.hidden == 6144 and c.kv_lora == 512 and c.rope == 64 and c.nope == 192 and c.v_dim == 256 and
        c.q_lora == 2048 and c.i_heads == 32 and c.i_dim == 128 and c.i_topk == 2048 and c.moe_inter == 2048;
    if (!plain or !sigmoid or !shaped) return error.UnsupportedGlmShape;
    return c;
}

/// Tensor parallel over `ranks` Macs: heads, dense rows, expert halves and vocabulary rows split evenly.
pub fn split(c: *Config, rank: u32, ranks: u32) !void {
    if (ranks == 0 or rank >= ranks or c.heads % ranks != 0 or (c.moe_inter / 128) % ranks != 0 or c.dense_inter % (128 * ranks) != 0)
        return error.BadSplit;
    c.rank = rank;
    c.ranks = ranks;
}

test "GLM-5.3's indexer pattern: layers 0-2 full, then every fourth from 6; shared layers reuse the last full one" {
    var c: Config = .{};
    for ([_]u32{ 0, 1, 2, 6, 10, 74 }) |i| c.full.set(i);
    try std.testing.expectEqual(@as(u32, 2), c.indexFrom(5));
    try std.testing.expectEqual(@as(u32, 6), c.indexFrom(9));
    try std.testing.expectEqual(@as(u32, 74), c.indexFrom(77));
    try split(&c, 1, 2);
    try std.testing.expectEqual(@as(u32, 32), c.head0());
    try std.testing.expectEqual(@as(u32, 8), c.half0());
    try std.testing.expectEqual([2]u32{ 77440, 154880 }, c.vocabPart());
    try std.testing.expectError(error.BadSplit, split(&c, 0, 3));
}

test "a one-Mac world splits nothing: rank 0 of 1 keeps every head, expert half, dense row and vocabulary id" {
    var c: Config = .{};
    try split(&c, 0, 1);
    try std.testing.expectEqual(@as(u32, 0), c.head0());
    try std.testing.expectEqual(c.heads, c.localHeads());
    try std.testing.expectEqual(@as(u32, 0), c.half0());
    try std.testing.expectEqual(c.moe_inter / 128, c.localHalves());
    try std.testing.expectEqual(c.dense_inter, c.localDense());
    try std.testing.expectEqual([2]u32{ 0, c.vocab }, c.vocabPart());
}

test "GLM-5.3 Metal checkpoint: TFQ v6 shards get a named refusal, while EXLR8 keeps its loader" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L03.tffp6", .data = "" });
    const why = checkpointRefusal(t.io, path) orelse return error.ExpectedTfq6Refusal;
    try t.expectStringStartsWith(why, "GLM-5.3 TFQ v6 (.tffp6) checkpoints are not supported on Metal");
    try t.expect(std.mem.indexOf(u8, why, "kindlingai/glm-5.3-exlr8-k2-k3-k4") != null);

    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
    try t.expect(checkpointRefusal(t.io, path) == null);
}

test "GLM-5.3 Metal checkpoint: unrelated files and shard-shaped directories keep the original loader" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    for ([_][]const u8{ "nonmoe-00001-of-00006.safetensors", "moe_L.tffp6", "moe_Lnotes.tffp6", "moe_L03.tffp6.partial" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
    }
    try tmp.dir.createDirPath(t.io, "moe_L77.tffp6");
    try t.expect(checkpointRefusal(t.io, path) == null);
}

test "GLM-5.3 Metal checkpoint: the shard name rule refuses only pure digits between moe_L and .tffp6" {
    const t = std.testing;
    // every malformed middle (letters, a dot, a sign, a space, lowercase l) is an unrelated file
    for ([_][]const u8{ "moe_L1a.tffp6", "moe_L1.5.tffp6", "moe_L-1.tffp6", "moe_L1 .tffp6", "moe_l1.tffp6", "moe_L+.tffp6" }) |name| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(path);
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
        try t.expect(checkpointRefusal(t.io, path) == null);
    }
    // pure digits refuse: one digit, zero-padded, and a layer number past the configured layers alike
    for ([_][]const u8{ "moe_L1.tffp6", "moe_L03.tffp6", "moe_L0000001.tffp6" }) |name| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(path);
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
        try t.expect(checkpointRefusal(t.io, path) != null);
    }
}

test "GLM-5.3 Metal checkpoint: mixed formats still name the TFQ v6 shard, and the boundary is names, not bytes" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    // one TFQ v6 shard among safetensors shards: the directory is still the unsupported pack
    for ([_][]const u8{ "nonmoe-00001-of-00006.safetensors", "dense-00001-of-00002.safetensors", "moe_L07.tffp6" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
    }
    try t.expect(checkpointRefusal(t.io, path) != null);
}

test "GLM-5.3 Metal checkpoint: a real or empty EXLR8 manifest outranks the shards; an empty shard still refuses" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    // a zero-byte manifest is still the metadata boundary: the EXLR8 loader stays in charge
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L07.tffp6", .data = "bytes" });
    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "" });
    try t.expect(checkpointRefusal(t.io, path) == null);
    try tmp.dir.deleteFile(t.io, exlr8_manifest);
    // with no manifest the same bytes refuse: the rule reads names, never shard or manifest contents
    try t.expect(checkpointRefusal(t.io, path) != null);
}

test "GLM-5.3 Metal checkpoint: the owner's gate refuses only the glm_moe_dsa family" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L07.tffp6", .data = "" });
    try t.expect(unsupportedCheckpoint(t.io, "glm_moe_dsa", path) != null);
    for ([_][]const u8{ "qwen4", "kimi_k3", "" }) |model_type| {
        try t.expect(unsupportedCheckpoint(t.io, model_type, path) == null);
    }
}

test "GLM-5.3 Metal checkpoint: split TFQ (.tffp5) shards get a named refusal while EXLR8 keeps its loader" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v5_tables.bin", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "" });
    const why = checkpointRefusal(t.io, path) orelse return error.ExpectedTfqRefusal;
    try t.expectStringStartsWith(why, "GLM-5.3 TFQ (.tffp5) checkpoints are not supported on Metal");
    try t.expect(unsupportedCheckpoint(t.io, "glm_moe_dsa", path) != null);
    try t.expect(unsupportedCheckpoint(t.io, "glm5_next", path) == null);

    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
    try t.expect(checkpointRefusal(t.io, path) == null);
}

test "GLM-5.3 Metal checkpoint: malformed .tffp5 names and shard-shaped directories are not refused" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    for ([_][]const u8{ "moe_L.tffp5", "moe_L1a.tffp5", "moe_L-1.tffp5", "moe_L03.tffp5.partial", "pw_v5_tables.bin" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "" });
    }
    try tmp.dir.createDirPath(t.io, "moe_L00.tffp5");
    try t.expect(checkpointRefusal(t.io, path) == null);
}

test "GLM-5.3 Metal checkpoint: refusal precedence between .tffp5 and .tffp6 is deterministic" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp6", .data = "" });
    const why = checkpointRefusal(t.io, path) orelse return error.ExpectedTfqRefusal;
    try t.expectStringStartsWith(why, "GLM-5.3 TFQ v6 (.tffp6) checkpoints are not supported on Metal");
}

test "glm_moe_dsa config refuses non-object roots, wrong JSON types and wrapped layer counts" {
    const gpa = std.testing.allocator;
    const base =
        \\{"model_type": "glm_moe_dsa", "hidden_size": 6144, "num_hidden_layers": 2, "vocab_size": 8192,
        \\"rms_norm_eps": 1e-05, "first_k_dense_replace": 1, "intermediate_size": 12288, "n_routed_experts": 16,
        \\"num_experts_per_tok": 8, "moe_intermediate_size": 2048, "routed_scaling_factor": 2.5,
        \\"num_attention_heads": 64, "qk_nope_head_dim": 192, "qk_rope_head_dim": 64, "v_head_dim": 256,
        \\"q_lora_rank": 2048, "kv_lora_rank": 512, "index_n_heads": 32, "index_head_dim": 128,
        \\"index_topk": 2048, "num_nextn_predict_layers": 1, "n_group": 1, "topk_group": 1,
        \\"rope_parameters": {"rope_theta": 8000000, "rope_type": "default"}, "eos_token_id": [1],
        \\"indexer_types": ["full", "shared"]}
    ;
    _ = try parse(gpa, base);
    try std.testing.expectError(error.BadConfig, parse(gpa, "[1]"));
    const cases = [_][2][]const u8{
        .{ "\"eos_token_id\": [1]", "\"eos_token_id\": [\"a\"]" },
        .{ "\"eos_token_id\": [1]", "\"eos_token_id\": [-1]" },
        .{ "\"n_group\": 1", "\"n_group\": []" },
        .{ "\"hidden_size\": 6144", "\"hidden_size\": -1" },
    };
    for (cases) |c| {
        const bad = try std.mem.replaceOwned(u8, gpa, base, c[0], c[1]);
        defer gpa.free(bad);
        try std.testing.expectError(error.BadConfig, parse(gpa, bad));
    }
    var types: std.ArrayList(u8) = .empty;
    defer types.deinit(gpa);
    for (0..1000) |i| try types.print(gpa, "{s}\"full\"", .{if (i > 0) ", " else ""});
    const w1 = try std.mem.replaceOwned(u8, gpa, base, "\"num_hidden_layers\": 2", "\"num_hidden_layers\": 1000");
    defer gpa.free(w1);
    const w2 = try std.mem.replaceOwned(u8, gpa, w1, "\"num_nextn_predict_layers\": 1", "\"num_nextn_predict_layers\": 4294966296");
    defer gpa.free(w2);
    const w3 = try std.mem.replaceOwned(u8, gpa, w2, "\"full\", \"shared\"", types.items);
    defer gpa.free(w3);
    try std.testing.expectError(error.BadConfig, parse(gpa, w3));
}

test "GLM-5.3 Metal checkpoint: MLX affine 4-bit/64 gets a named refusal while EXLR8 and non-MLX configs pass" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);

    // MLX 4-bit/64 config gets a named refusal for glm_moe_dsa only.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization\":{\"bits\":4,\"group_size\":64,\"mode\":\"affine\"}}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.mlx_q4g64, checkpointFormat(t.io, path));
    const why4 = checkpointRefusal(t.io, path) orelse return error.ExpectedMlxRefusal;
    try t.expectStringStartsWith(why4, "GLM-5.3 MLX affine 4-bit/64 (mlx-q4g64) checkpoints are not yet supported on Metal");
    try t.expect(unsupportedCheckpoint(t.io, "glm_moe_dsa", path) != null);
    try t.expect(unsupportedCheckpoint(t.io, "qwen4", path) == null);

    // Other MLX bit widths get the generic MLX refusal.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization\":{\"bits\":8,\"group_size\":64}}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.mlx_other, checkpointFormat(t.io, path));
    const why8 = checkpointRefusal(t.io, path) orelse return error.ExpectedMlxRefusal;
    try t.expectStringStartsWith(why8, "GLM-5.3 MLX quantized checkpoints are not supported on Metal");

    // A mixed-width pack (8-bit head under 4-bit/64 defaults) gets the generic refusal, never the mlx-q4g64 one.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization\":{\"group_size\":64,\"bits\":4,\"lm_head\":{\"group_size\":64,\"bits\":8}}}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.mlx_other, checkpointFormat(t.io, path));
    const mixed = checkpointRefusal(t.io, path) orelse return error.ExpectedMlxRefusal;
    try t.expectStringStartsWith(mixed, "GLM-5.3 MLX quantized checkpoints are not supported on Metal");
    try t.expect(std.mem.indexOf(u8, mixed, "mlx-q4g64") == null);

    // A uniform 4-bit/64 head override and a `false` exclusion keep the mlx-q4g64 refusal.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization\":{\"group_size\":64,\"bits\":4,\"lm_head\":{\"group_size\":64,\"bits\":4},\"model.embed_tokens\":false}}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.mlx_q4g64, checkpointFormat(t.io, path));
    try t.expectStringStartsWith(checkpointRefusal(t.io, path).?, "GLM-5.3 MLX affine 4-bit/64 (mlx-q4g64)");

    // Non-MLX quantization_config (e.g. EXL3) is not refused as MLX.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization_config\":{\"quant_method\":\"exl3\",\"bits\":4,\"group_size\":64}}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.unknown, checkpointFormat(t.io, path));
    try t.expect(checkpointRefusal(t.io, path) == null);

    // EXLR8 manifest always outranks config.json MLX metadata.
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"quantization\":{\"bits\":4,\"group_size\":64}}" });
    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
    try t.expectEqual(mlx_q4g64.CheckpointFormat.exlr8, checkpointFormat(t.io, path));
    try t.expect(checkpointRefusal(t.io, path) == null);
}

test {
    _ = mlx_q4g64;
}
