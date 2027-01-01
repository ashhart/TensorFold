//! GLM-5.3-Flash's shape from config.json's text_config, full GLM-5.3's from config_dsa.zig: what the kernels take.
const std = @import("std");
const fields = @import("config_fields");
const cf = fields.Family(error.BadConfig);

pub const max_layers = 96; // full GLM-5.3's 78 backbone layers and its MTP layer fit
pub const flash_layers = 46; // GLM-5.3-Flash's configs (parse) and the Metal family's weights

pub const Kind = enum { kda, mla };

/// Activation element dtype for GLM-5.3-Flash: default bf16, or Metal-only opt-in float32.
pub const Activation = enum(u8) {
    bf16 = 0,
    f32 = 1,
    pub fn bytes(a: Activation) usize {
        return if (a == .f32) 4 else 2;
    }
    pub fn words(a: Activation, n: usize) u32 {
        return @intCast(n * a.bytes() / 4);
    }
};

/// List entries a decode attention block takes: the same at every window width, so every row's sums keep one order.
pub const attn_span = 128;

/// A latent cache row and an index key as TF_GLM_KV4 stores them (kernels/cuda/kv_tfq6.cuh's ROW and KEY_ROW).
pub const kvt_row_bytes = 360;
pub const kvt_key_bytes = 132;

pub const Config = struct {
    hidden: u32 = 4096,
    layers: u32 = 45,
    run: u32 = 45, // backbone layers loaded and run: all, or the first few for a check that must fit (GLM_LAYERS)
    vocab: u32 = 154880,
    head_unit: u32 = 64, // the vocabulary's TP cut in whole units: 128 for EXL3/TFQ, whose matrices split at 128 columns
    exl3_mul1: bool = false, // all-mul1 projections, kept separate from the routed-only mcg checkpoints
    fitq: bool = false, // FITQ 2.0 on the EXL3 kernels: exl3 and exl3_mul1 are set too
    exl3: bool = false, // EXL3 routed experts; mul1 additionally stores non-expert projections packed
    oproj: bool = false, // o_proj from cuda_oproj.zig's shards beside the checkpoint
    kvt: bool = false, // TF_GLM_KV4=tfq4.5: that part is cuda_kvt_ranks.zig's rows, not bf16 ones
    kv_ranks: bool = false, // TF_GLM_KV_RANKS: a rank's cache holds cuda_kv_ranks.zig's part of a sequence's latent rows
    tfq_align: bool = false, // 128-aligned TP splits on dense/moe/shared/vocab for TFQ3/TFQ4/TFQ5 checkpoints
    eps: f32 = 1e-5,
    dense_layers: u32 = 3,
    dense_inter: u32 = 12288, // this Mac's dense MLP rows: all, or its half in TP2
    experts: u32 = 288,
    own: [2]u32 = .{ 0, 288 }, // routed experts [lo, hi) this Mac holds: all, or its half in expert-parallel mode
    inter: [2]u32 = .{ 0, 2048 }, // each routed expert's intermediate rows [lo, hi) this Mac holds (half by rows)
    topk: u32 = 8,
    moe_inter: u32 = 2048,
    shared_inter: u32 = 2048, // the shared expert's width: moe_intermediate_size x n_shared_experts
    routed_scale: f32 = 2.5,
    norm_topk: bool = true, // norm_topk_prob: the routed weights renormalized over the top-k
    swiglu_limit: f32 = 10.0,
    kda_heads: u32 = 64, // this Mac's KDA heads: all, or its share in TP2 (heads [tp_rank kda_heads, ...))
    kda_dim: u32 = 128,
    conv: u32 = 4,
    lower_bound: f32 = -5.0,
    mla_heads: u32 = 64, // this Mac's MLA heads: all, or its share in TP2
    nope: u32 = 256,
    v_dim: u32 = 256,
    q_lora: u32 = 1536,
    kv_lora: u32 = 512,
    rope: u32 = 0, // qk_rope_head_dim: the roped key dims a latent row carries past kv_lora (none on GLM-5.3-Flash)
    rope_theta: f64 = 0, // rope_parameters.rope_theta of those roped dims and the indexer's (unused on GLM-5.3-Flash)
    i_heads: u32 = 32,
    i_dim: u32 = 128,
    i_topk: u32 = 2048,
    kpool: u32 = 4,
    hc: u32 = 4,
    hc_eps: f32 = 1e-6,
    sinkhorn: u32 = 20,
    mtp: u32 = 1,
    shares: u32 = 0, // the shares every rank count sums in (full GLM-5.3: 3; 0: one a rank, as GLM-5.3-Flash)
    dsa: bool = false, // full GLM-5.3 (glm_moe_dsa): every layer MLA, a plain residual (hc 1), no KDA, SwiGLU unclamped
    loop: @import("config_loop.zig").Loop = .{}, // GLM-5.4: its middle layers run twice (no body: every layer once)
    tp: u32 = 1, // tensor parallel: the Macs splitting the attention heads
    tp_rank: u32 = 0,
    eos: [3]u32 = .{ 154820, 154827, 154829 },
    eos_n: u32 = 3,
    /// Layer i is MLA (sparse attention) when set; KDA otherwise.
    mla: std.StaticBitSet(max_layers) = defaultMla(),
    /// Layer i reuses the top-k of the last indexed layer before it (indexer_types "shared"); none on GLM-5.3-Flash.
    shared: std.StaticBitSet(max_layers) = .empty,
    activation: Activation = .bf16,

    pub fn isF32(c: *const Config) bool {
        return c.activation == .f32;
    }

    pub fn actBytes(c: *const Config) usize {
        return c.activation.bytes();
    }

    pub fn actWords(c: *const Config, n: usize) u32 {
        return c.activation.words(n);
    }

    pub fn kind(c: *const Config, i: u32) Kind {
        return if (c.mla.isSet(i)) .mla else .kda;
    }

    /// The layer whose indexer chooses layer i's top-k: itself unless it is `shared`.
    pub fn indexFrom(c: *const Config, i: u32) u32 {
        var l = i;
        while (l > 0 and c.shared.isSet(l)) l -= 1;
        return l;
    }

    /// Expert parallel by rows: this Mac holds part of every routed expert's intermediate rows.
    pub fn byRows(c: *const Config) bool {
        return c.inter[1] - c.inter[0] != c.moe_inter;
    }

    pub fn isMoe(c: *const Config, i: u32) bool {
        return i >= c.dense_layers;
    }

    pub fn kdaWidth(c: *const Config) u32 {
        return c.kda_heads * c.kda_dim;
    }

    /// The stacked KDA input projection's rows: q, k, v, f_a, g_a, b.
    pub fn kdaProj(c: *const Config) u32 {
        return 3 * c.kdaWidth() + 2 * c.kda_dim + c.kda_heads;
    }

    /// The stacked MLA projection of the layer input: q_a, kv_a, the indexer's keys and head weights.
    pub fn xProj(c: *const Config) u32 {
        return c.q_lora + c.kv_lora + c.i_dim + c.i_heads;
    }

    /// The stacked projection of the normed q_a: q_b and the indexer's queries.
    pub fn qrProj(c: *const Config) u32 {
        return c.mla_heads * c.nope + c.i_heads * c.i_dim;
    }

    /// A latent cache row's values: the kv_lora latent, then its roped key dims.
    pub fn latentRow(c: *const Config) u32 {
        return c.kv_lora + c.rope;
    }

    /// Keys a sparse row attends: index_topk from whole blocks plus the tail of its partial block.
    pub fn keyWidth(c: *const Config) u32 {
        return c.i_topk + c.kpool - 1;
    }

    /// A decode row's key list in blocks of `attn_span`, each block's softmax its own, combined in block order.
    pub fn attnBlocks(c: *const Config) u32 {
        return (c.keyWidth() + attn_span - 1) / attn_span;
    }

    /// The head's rows [lo, hi) this Mac computes: the whole vocabulary, or its half in TP2.
    pub fn vocabPart(c: *const Config) [2]u32 {
        const n = c.vocab / c.tp;
        return .{ c.tp_rank * n, if (c.tp_rank + 1 == c.tp) c.vocab else (c.tp_rank + 1) * n };
    }

    pub fn countKind(c: *const Config, k: Kind) u32 {
        var n: u32 = 0;
        for (0..c.layers) |i| n += @intFromBool(c.kind(@intCast(i)) == k);
        return n;
    }

    /// Enables 128-block TP alignment across dense/MoE/shared/vocab axes for TFQ3/TFQ4/TFQ5 checkpoints.
    pub fn enableTfqAlign(c: *Config) void {
        c.tfq_align = true;
        c.head_unit = 128;
    }

    /// Dense index of layer i among the layers of its kind (state arenas are per kind).
    pub fn kindIndex(c: *const Config, i: u32) u32 {
        var n: u32 = 0;
        for (0..i) |j| n += @intFromBool(c.kind(@intCast(j)) == c.kind(i));
        return n;
    }
};

fn defaultMla() std.StaticBitSet(max_layers) {
    var s = std.StaticBitSet(max_layers).empty;
    var l: usize = 3;
    while (l < 45) : (l += 4) s.set(l);
    s.set(45); // the MTP layer
    return s;
}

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

/// The activation dtypes recognized in `tensorfold_activation_dtype` (exact strings only).
const served_activation = "bfloat16";
const optin_activation = "float32";

/// A refused dtype's value for the log line: its string, or its JSON type.
fn dtypeName(v: std.json.Value) []const u8 {
    return if (v == .string) v.string else @tagName(v);
}

/// Validates `tensorfold_activation_dtype` in text_config and root: matching duplicates pass, conflicts refuse.
fn readActivation(root: std.json.ObjectMap, t: std.json.ObjectMap, allow_f32: bool) !Activation {
    var resolved: ?Activation = null;
    for ([_]?std.json.Value{ t.get("tensorfold_activation_dtype"), root.get("tensorfold_activation_dtype") }) |maybe| {
        const v = maybe orelse continue;
        const parsed: Activation = if (v == .string and std.mem.eql(u8, v.string, served_activation))
            .bf16
        else if (allow_f32 and v == .string and std.mem.eql(u8, v.string, optin_activation))
            .f32
        else {
            if (!@import("builtin").is_test) {
                const allowed = if (allow_f32) "bfloat16 or float32" else "bfloat16";
                std.debug.print("config.json: tensorfold_activation_dtype = {s}: this engine serves {s} activations only\n", .{ dtypeName(v), allowed });
            }
            return error.UnsupportedActivationDtype;
        };
        if (resolved) |prev| if (prev != parsed) {
            if (!@import("builtin").is_test)
                std.debug.print("config.json: conflicting tensorfold_activation_dtype between text_config and root\n", .{});
            return error.ConflictingActivationDtype;
        };
        resolved = parsed;
    }
    return resolved orelse .bf16;
}

/// `tensorfold_activation_dtype` in text_config or at the top level: absent or bfloat16, else refused by name.
pub fn activation(root: std.json.ObjectMap, t: std.json.ObjectMap) !void {
    _ = try readActivation(root, t, false);
}

/// Whether a quantization_config is FITQ's.
pub fn isFitq(q: ?std.json.ObjectMap) bool {
    const m = (q orelse return false).get("quant_method") orelse return false;
    return m == .string and std.mem.eql(u8, m.string, "fitq");
}

/// quantization_config at the top level, else text_config's: where and in what order cuda_exl3.zig's `block` reads it.
pub fn quantBlock(root: std.json.ObjectMap) ?std.json.ObjectMap {
    if (root.get("quantization_config")) |q| if (q == .object) return q.object;
    if (root.get("text_config")) |t| if (t == .object) if (t.object.get("quantization_config")) |q| if (q == .object) return q.object;
    return null;
}

/// EXL3's block cuts at 128 columns; FITQ 2.0 runs on the EXL3 kernels' packed (mul1) layout and its own loader.
pub fn quantFlags(c: *Config, q: ?std.json.ObjectMap) void {
    const b = q orelse return;
    if (b.get("quant_method")) |m| if (m == .string and std.mem.eql(u8, m.string, "exl3")) {
        c.head_unit = 128;
        c.exl3 = true;
        if (b.get("codebook")) |book| c.exl3_mul1 = book == .string and std.mem.eql(u8, book.string, "mul1");
    };
    if (isFitq(b)) {
        c.head_unit = 128;
        c.exl3 = true;
        c.exl3_mul1 = true;
        c.fitq = true;
    }
}

/// text_config with GLM-5.3-Flash's widths (strict bfloat16 activations for CUDA/DSA and generic callers).
pub fn parse(gpa: std.mem.Allocator, json: []const u8) !Config {
    return parseWithPolicy(gpa, json, false);
}

/// text_config with GLM-5.3-Flash's widths for Metal Flash, opting into float32 activations when configured.
pub fn parseMetal(gpa: std.mem.Allocator, json: []const u8) !Config {
    return parseWithPolicy(gpa, json, true);
}

fn parseWithPolicy(gpa: std.mem.Allocator, json: []const u8, allow_f32: bool) !Config {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfig;
    const root = parsed.value.object;
    const tv = root.get("text_config") orelse parsed.value;
    if (tv != .object) return error.BadConfig;
    const t = tv.object;
    const act = try readActivation(root, t, allow_f32);
    var c = Config{ .activation = act };
    const want = c;
    c.hidden = try u32Field(t, "hidden_size");
    c.layers = try u32Field(t, "num_hidden_layers");
    c.run = c.layers;
    c.vocab = try u32Field(t, "vocab_size");
    quantFlags(&c, quantBlock(root));
    c.eps = @floatCast(try float(t, "rms_norm_eps"));
    c.dense_layers = try u32Field(t, "first_k_dense_replace");
    c.dense_inter = try u32Field(t, "intermediate_size");
    c.experts = try u32Field(t, "n_routed_experts");
    c.own = .{ 0, c.experts };
    c.inter = .{ 0, c.moe_inter };
    c.topk = try u32Field(t, "num_experts_per_tok");
    c.moe_inter = try u32Field(t, "moe_intermediate_size");
    const shared_n = std.math.cast(u32, try optInt(t, "n_shared_experts", 1)) orelse return error.BadConfig;
    c.shared_inter = std.math.mul(u32, c.moe_inter, shared_n) catch return error.BadConfig;
    if (t.get("norm_topk_prob")) |v| c.norm_topk = v != .bool or v.bool;
    c.routed_scale = @floatCast(try float(t, "routed_scaling_factor"));
    c.swiglu_limit = @floatCast(try float(t, "swiglu_limit"));
    c.mla_heads = try u32Field(t, "num_attention_heads");
    c.nope = try u32Field(t, "qk_nope_head_dim");
    c.v_dim = try u32Field(t, "v_head_dim");
    c.q_lora = try u32Field(t, "q_lora_rank");
    c.kv_lora = try u32Field(t, "kv_lora_rank");
    c.i_heads = try u32Field(t, "index_n_heads");
    c.i_dim = try u32Field(t, "index_head_dim");
    c.i_topk = try u32Field(t, "index_topk");
    c.kpool = try u32Field(t, "index_kpool");
    c.hc = try u32Field(t, "hc_mult");
    c.hc_eps = @floatCast(try float(t, "hc_eps"));
    c.sinkhorn = try u32Field(t, "hc_sinkhorn_iters");
    c.mtp = try u32Field(t, "num_nextn_predict_layers");
    const lav = t.get("linear_attn_config") orelse return error.BadConfig;
    if (lav != .object) return error.BadConfig;
    const la = lav.object;
    c.kda_heads = try u32Field(la, "num_heads");
    c.kda_dim = try u32Field(la, "head_dim");
    c.conv = try u32Field(la, "short_conv_kernel_size");
    c.lower_bound = @floatCast(try float(la, "gate_lower_bound"));
    c.mla = std.StaticBitSet(max_layers).empty;
    const fav = la.get("full_attn_layers") orelse return error.BadConfig;
    if (fav != .array) return error.BadConfig;
    for (fav.array.items) |v| {
        if (v != .integer or v.integer < 0 or v.integer >= flash_layers) return error.BadConfig;
        c.mla.set(@intCast(v.integer));
    }
    if (c.layers > flash_layers or c.mtp > flash_layers - c.layers) return error.BadConfig;
    if (c.mtp > 0) c.mla.set(c.layers);
    if (t.get("eos_token_id")) |v| if (v == .array and v.array.items.len <= 3) {
        c.eos_n = @intCast(v.array.items.len);
        for (v.array.items, 0..) |e, i| {
            if (e != .integer) return error.BadConfig;
            c.eos[i] = std.math.cast(u32, e.integer) orelse return error.BadConfig;
        }
    };
    if (t.get("qk_rope_head_dim")) |v| c.rope = if (v == .integer) (std.math.cast(u32, v.integer) orelse return error.NotGlm53Flash) else return error.NotGlm53Flash;
    const plain = (try optInt(t, "n_group", 1)) == 1 and (try optInt(t, "topk_group", 1)) == 1;
    const widths = c.hidden == want.hidden and c.dense_inter == want.dense_inter and c.topk == want.topk and
        c.moe_inter == want.moe_inter and c.shared_inter == want.shared_inter and c.mla_heads == want.mla_heads and
        c.nope == want.nope and c.v_dim == want.v_dim and c.q_lora == want.q_lora and c.kv_lora == want.kv_lora and
        c.i_heads == want.i_heads and c.i_dim == want.i_dim and c.i_topk == want.i_topk and c.kpool == want.kpool and
        c.hc == want.hc and c.sinkhorn == want.sinkhorn and c.kda_heads == want.kda_heads and
        c.kda_dim == want.kda_dim and c.conv == want.conv and plain and c.rope == want.rope;
    var eos_in = true;
    for (c.eos[0..c.eos_n]) |id| eos_in = eos_in and id < c.vocab;
    const counts = c.layers >= 1 and c.layers <= want.layers and c.dense_layers <= c.layers and
        c.experts >= c.topk and c.experts <= want.experts and c.vocab <= want.vocab and c.vocab % 128 == 0 and eos_in;
    if (!widths or !counts) return error.NotGlm53Flash;
    return c;
}

/// GLM-5.3-Flash's own counts, the shapes the Metal kernels are built for (parse also passes smaller synthetic ones).
pub fn whole(c: Config) bool {
    const want = Config{};
    return c.layers == want.layers and c.vocab == want.vocab and c.dense_layers == want.dense_layers and
        c.experts == want.experts and c.mla.eql(want.mla);
}

/// Only the first `n` backbone layers (the MTP layer stays): for a check that must fit where the whole model does not.
pub fn subset(c: *Config, n: u32) !void {
    if (n == 0 or n > c.layers) return error.BadLayerCount;
    c.run = n;
}

/// Expert parallel by rows over `ranks` Macs: rank r holds every routed expert's intermediate rows [r n, (r + 1) n).
pub fn splitRows(c: *Config, rank: u32, ranks: u32) !void {
    if (ranks == 0 or rank >= ranks or c.moe_inter % (64 * ranks) != 0) return error.BadExpertSplit;
    const n = c.moe_inter / ranks;
    c.own = .{ 0, c.experts };
    c.inter = .{ rank * n, (rank + 1) * n };
}

/// Tensor parallel over `ranks` Macs: rank r runs its share of every layer's KDA and MLA heads and dense MLP rows.
pub fn splitHeads(c: *Config, rank: u32, ranks: u32) !void {
    if (ranks == 0 or rank >= ranks or c.tp != 1) return error.BadHeadSplit;
    if (c.kda_heads % ranks != 0 or c.mla_heads % ranks != 0 or c.dense_inter % (64 * ranks) != 0) return error.BadHeadSplit;
    c.kda_heads /= ranks;
    c.mla_heads /= ranks;
    c.dense_inter /= ranks;
    c.tp = ranks;
    c.tp_rank = rank;
}

/// Expert parallel over `ranks` Macs: rank r holds routed experts [r * experts / ranks, (r + 1) * experts / ranks).
pub fn split(c: *Config, rank: u32, ranks: u32) !void {
    if (ranks == 0 or rank >= ranks or c.experts % ranks != 0) return error.BadExpertSplit;
    const per = c.experts / ranks;
    c.own = .{ rank * per, (rank + 1) * per };
}

test "GLM-5.3-Flash's layer kinds: 34 KDA and 11 MLA in the backbone, the MTP layer MLA" {
    const c = Config{};
    try std.testing.expectEqual(@as(u32, 34), c.countKind(.kda));
    try std.testing.expectEqual(@as(u32, 11), c.countKind(.mla));
    try std.testing.expectEqual(Kind.mla, c.kind(3));
    try std.testing.expectEqual(Kind.mla, c.kind(43));
    try std.testing.expectEqual(Kind.kda, c.kind(44));
    try std.testing.expectEqual(Kind.mla, c.kind(45));
    try std.testing.expectEqual(@as(u32, 24896), c.kdaProj());
    try std.testing.expectEqual(@as(u32, 2208), c.xProj());
    try std.testing.expectEqual(@as(u32, 20480), c.qrProj());
    try std.testing.expectEqual(@as(u32, 10), c.kindIndex(43));
}

/// The same JSON with `tensorfold_activation_dtype` set to `value` in its text_config.
fn withDtype(gpa: std.mem.Allocator, base: []const u8, value: []const u8) ![]u8 {
    const to = try std.fmt.allocPrint(gpa, "\"text_config\": {{\"tensorfold_activation_dtype\": \"{s}\", ", .{value});
    defer gpa.free(to);
    return std.mem.replaceOwned(u8, gpa, base, "\"text_config\": {", to);
}

/// GLM-5.3-Flash's text_config with the counts given (the widths as the checkpoint has them), for the tests.
pub fn textConfig(gpa: std.mem.Allocator, layers: u32, dense: u32, mla: []const u32, experts: u32, vocab: u32, hidden: u32) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(gpa);
    for (mla, 0..) |l, i| try list.print(gpa, "{s}{d}", .{ if (i > 0) ", " else "", l });
    return std.fmt.allocPrint(gpa,
        \\{{"model_type": "glm5_next", "text_config": {{"hidden_size": {d}, "num_hidden_layers": {d}, "vocab_size": {d},
        \\"rms_norm_eps": 1e-05, "first_k_dense_replace": {d}, "intermediate_size": 12288, "n_routed_experts": {d},
        \\"num_experts_per_tok": 8, "moe_intermediate_size": 2048, "n_shared_experts": 1, "norm_topk_prob": true,
        \\"routed_scaling_factor": 2.5, "swiglu_limit": 10.0, "num_attention_heads": 64, "qk_nope_head_dim": 256,
        \\"v_head_dim": 256, "q_lora_rank": 1536, "kv_lora_rank": 512, "index_n_heads": 32, "index_head_dim": 128,
        \\"index_topk": 2048, "index_kpool": 4, "hc_mult": 4, "hc_eps": 1e-06, "hc_sinkhorn_iters": 20,
        \\"num_nextn_predict_layers": 1, "eos_token_id": [{d}], "linear_attn_config": {{"num_heads": 64, "head_dim": 128,
        \\"short_conv_kernel_size": 4, "gate_lower_bound": -5.0, "full_attn_layers": [{s}]}}}}}}
    , .{ hidden, layers, vocab, dense, experts, vocab - 2, list.items });
}

test "the real counts parse to the defaults; smaller counts parse, other widths do not" {
    const gpa = std.testing.allocator;
    const real = try textConfig(gpa, 45, 3, &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 }, 288, 154880, 4096);
    defer gpa.free(real);
    const c = try parse(gpa, real);
    try std.testing.expect(c.mla.eql((Config{}).mla));
    try std.testing.expectEqual(@as(u32, 45), c.layers);
    const small = try textConfig(gpa, 2, 1, &.{1}, 16, 8192, 4096);
    defer gpa.free(small);
    const s = try parse(gpa, small);
    try std.testing.expect(whole(c) and !whole(s)); // the Metal engine refuses the synthetic one
    try std.testing.expectEqual(Kind.kda, s.kind(0));
    try std.testing.expectEqual(Kind.mla, s.kind(1));
    try std.testing.expectEqual(Kind.mla, s.kind(2)); // the MTP layer
    try std.testing.expectEqual(@as(u32, 16), s.experts);
    const wide = try textConfig(gpa, 2, 1, &.{1}, 16, 8192, 2048);
    defer gpa.free(wide);
    try std.testing.expectError(error.NotGlm53Flash, parse(gpa, wide));
    const few = try textConfig(gpa, 2, 1, &.{1}, 4, 8192, 4096);
    defer gpa.free(few);
    try std.testing.expectError(error.NotGlm53Flash, parse(gpa, few));
}

test "qk_rope_head_dim: absent or 0 parses to a 512-wide latent row; GLM-5.3-Flash refuses roped latent dims" {
    const gpa = std.testing.allocator;
    const real = try textConfig(gpa, 45, 3, &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 }, 288, 154880, 4096);
    defer gpa.free(real);
    try std.testing.expectEqual(@as(u32, 512), (try parse(gpa, real)).latentRow());
    const zero = try std.mem.replaceOwned(u8, gpa, real, "\"kv_lora_rank\": 512", "\"kv_lora_rank\": 512, \"qk_rope_head_dim\": 0");
    defer gpa.free(zero);
    try std.testing.expectEqual(@as(u32, 512), (try parse(gpa, zero)).latentRow());
    const roped = try std.mem.replaceOwned(u8, gpa, real, "\"kv_lora_rank\": 512", "\"kv_lora_rank\": 512, \"qk_rope_head_dim\": 64");
    defer gpa.free(roped);
    try std.testing.expectError(error.NotGlm53Flash, parse(gpa, roped));
    try std.testing.expectEqual(@as(u32, 576), (Config{ .rope = 64 }).latentRow());
}

test "quantization_config: EXL3 at the top level or inside text_config parses as EXL3, the top level first" {
    const gpa = std.testing.allocator;
    const real = try textConfig(gpa, 45, 3, &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 }, 288, 154880, 4096);
    defer gpa.free(real);
    try std.testing.expect(!(try parse(gpa, real)).exl3);
    const exl3 = "\"quantization_config\": {\"quant_method\": \"exl3\", \"bits\": 4}, ";
    const top = try std.mem.replaceOwned(u8, gpa, real, "{\"model_type\"", "{" ++ exl3 ++ "\"model_type\"");
    defer gpa.free(top);
    const nested = try std.mem.replaceOwned(u8, gpa, real, "\"text_config\": {", "\"text_config\": {" ++ exl3);
    defer gpa.free(nested);
    for ([_][]const u8{ top, nested }) |json| {
        const c = try parse(gpa, json);
        try std.testing.expect(c.exl3 and c.head_unit == 128);
    }
    const fp8 = try std.mem.replaceOwned(u8, gpa, nested, "{\"model_type\"", "{\"quantization_config\": {\"quant_method\": \"fp8\"}, \"model_type\"");
    defer gpa.free(fp8);
    try std.testing.expect(!(try parse(gpa, fp8)).exl3); // another method at the top level: text_config's is not read
}

test "tensorfold_activation_dtype: parse stays strict, parseMetal opts in float32 and rejects conflicts/bad values" {
    const gpa = std.testing.allocator;
    const real = try textConfig(gpa, 45, 3, &.{ 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 }, 288, 154880, 4096);
    defer gpa.free(real);
    try std.testing.expectEqual(Activation.bf16, (try parse(gpa, real)).activation);
    try std.testing.expectEqual(Activation.bf16, (try parseMetal(gpa, real)).activation);
    const bf16 = try withDtype(gpa, real, "bfloat16");
    defer gpa.free(bf16);
    try std.testing.expectEqual(Activation.bf16, (try parse(gpa, bf16)).activation);
    try std.testing.expectEqual(Activation.bf16, (try parseMetal(gpa, bf16)).activation);
    const act32 = try withDtype(gpa, real, "float32");
    defer gpa.free(act32);
    try std.testing.expectError(error.UnsupportedActivationDtype, parse(gpa, act32));
    const m32 = try parseMetal(gpa, act32);
    try std.testing.expect(m32.isF32() and m32.actBytes() == 4 and m32.actWords(4096) == 4096);
    const top32 = try std.mem.replaceOwned(u8, gpa, real, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"float32\", \"model_type\"");
    defer gpa.free(top32);
    try std.testing.expectError(error.UnsupportedActivationDtype, parse(gpa, top32));
    try std.testing.expectEqual(Activation.f32, (try parseMetal(gpa, top32)).activation);
    const dup32 = try std.mem.replaceOwned(u8, gpa, act32, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"float32\", \"model_type\"");
    defer gpa.free(dup32);
    try std.testing.expectEqual(Activation.f32, (try parseMetal(gpa, dup32)).activation);
    const conflict = try std.mem.replaceOwned(u8, gpa, act32, "{\"model_type\"", "{\"tensorfold_activation_dtype\": \"bfloat16\", \"model_type\"");
    defer gpa.free(conflict);
    try std.testing.expectError(error.ConflictingActivationDtype, parseMetal(gpa, conflict));
    for ([_][]const u8{ "\"float16\"", "\"fp32\"", "\"f32\"", "\"Float32\"", "\"BF16\"", "\"\"", "null", "32", "true", "false" }) |raw| {
        const to = try std.fmt.allocPrint(gpa, "\"text_config\": {{\"tensorfold_activation_dtype\": {s}, ", .{raw});
        defer gpa.free(to);
        const bad = try std.mem.replaceOwned(u8, gpa, real, "\"text_config\": {", to);
        defer gpa.free(bad);
        try std.testing.expectError(error.UnsupportedActivationDtype, parse(gpa, bad));
        try std.testing.expectError(error.UnsupportedActivationDtype, parseMetal(gpa, bad));
    }
}

test "a layer subset keeps the MTP layer's place and refuses an empty or oversized count" {
    var c = Config{};
    try subset(&c, 8);
    try std.testing.expectEqual(@as(u32, 8), c.run);
    try std.testing.expectEqual(@as(u32, 45), c.layers);
    try std.testing.expectError(error.BadLayerCount, subset(&c, 0));
    try std.testing.expectError(error.BadLayerCount, subset(&c, 46));
}

test "by rows, two ranks hold every expert's halves" {
    var c = Config{};
    try splitRows(&c, 1, 2);
    try std.testing.expectEqual([2]u32{ 0, 288 }, c.own);
    try std.testing.expectEqual([2]u32{ 1024, 2048 }, c.inter);
    try std.testing.expect(c.byRows());
    try std.testing.expect(!(Config{}).byRows());
}

test "TP2: each rank runs half the KDA heads; its projection keeps f_a and g_a whole" {
    var c = Config{};
    try splitHeads(&c, 1, 2);
    try std.testing.expectEqual(@as(u32, 32), c.kda_heads);
    try std.testing.expectEqual(@as(u32, 4096), c.kdaWidth());
    try std.testing.expectEqual(@as(u32, 12576), c.kdaProj());
    try std.testing.expectEqual([2]u32{ 77440, 154880 }, c.vocabPart());
    try std.testing.expectEqual(@as(u32, 12288), c.qrProj());
    try std.testing.expectError(error.BadHeadSplit, splitHeads(&c, 0, 2));
    var d = Config{};
    try std.testing.expectError(error.BadHeadSplit, splitHeads(&d, 2, 2));
}

test "two ranks hold the routed experts' halves" {
    var c = Config{};
    try split(&c, 0, 2);
    try std.testing.expectEqual([2]u32{ 0, 144 }, c.own);
    try split(&c, 1, 2);
    try std.testing.expectEqual([2]u32{ 144, 288 }, c.own);
    try std.testing.expectError(error.BadExpertSplit, split(&c, 2, 2));
    try std.testing.expectError(error.BadExpertSplit, split(&c, 0, 5));
}

test "malformed JSON types, negative counts and wrapped layer totals are refused as BadConfig" {
    const gpa = std.testing.allocator;
    const base = try textConfig(gpa, 2, 1, &.{1}, 16, 8192, 4096);
    defer gpa.free(base);
    const cases = [_][2][]const u8{
        .{ "\"linear_attn_config\": {\"num_heads\": 64, \"head_dim\": 128,\n\"short_conv_kernel_size\": 4, \"gate_lower_bound\": -5.0, \"full_attn_layers\": [1]}", "\"linear_attn_config\": \"bad\"" },
        .{ "\"full_attn_layers\": [1]", "\"full_attn_layers\": \"1\"" },
        .{ "\"eos_token_id\": [8190]", "\"eos_token_id\": [\"a\"]" },
        .{ "\"eos_token_id\": [8190]", "\"eos_token_id\": [-1]" },
        .{ "\"n_shared_experts\": 1", "\"n_shared_experts\": 1, \"n_group\": []" },
        .{ "\"n_shared_experts\": 1", "\"n_shared_experts\": \"1\"" },
        .{ "\"hidden_size\": 4096", "\"hidden_size\": -1" },
    };
    for (cases) |c| {
        const bad = try std.mem.replaceOwned(u8, gpa, base, c[0], c[1]);
        defer gpa.free(bad);
        try std.testing.expect(!std.mem.eql(u8, bad, base));
        try std.testing.expectError(error.BadConfig, parse(gpa, bad));
    }
    try std.testing.expectError(error.BadConfig, parse(gpa, "[1]"));
    try std.testing.expectError(error.BadConfig, parse(gpa, "{\"text_config\": 7}"));
    const wrapped_layers = try std.mem.replaceOwned(u8, gpa, base, "\"num_hidden_layers\": 2", "\"num_hidden_layers\": 1000");
    defer gpa.free(wrapped_layers);
    const wrapped = try std.mem.replaceOwned(u8, gpa, wrapped_layers, "\"num_nextn_predict_layers\": 1", "\"num_nextn_predict_layers\": 4294966296");
    defer gpa.free(wrapped);
    try std.testing.expectError(error.BadConfig, parse(gpa, wrapped));
}
