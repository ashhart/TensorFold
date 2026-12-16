//! Amazon-FMR/Ergo-dspark block-8 speculative drafter and lossless decoder.
//! Isolated from Qwen3.8 DFlash2 (`drafter.zig`), reusing target `tok_embeddings` and `output` (`lm_head`).
pub const std = @import("std");
pub const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
pub const st = @import("safetensors.zig");
pub const w_mod = @import("weights.zig");
pub const model_mod = @import("model.zig");
pub const spec_mod = @import("speculate.zig");
pub const samp_mod = @import("sampler.zig");
pub const cfg_mod = @import("config.zig");

pub const Model = model_mod.Model;
pub const QkMatrix = w_mod.QkMatrix;
pub const Bf16Matrix = w_mod.Bf16Matrix;
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
pub const nowMs = model_mod.nowMs;

pub const DsLinear = union(enum) {
    qk4: QkMatrix,
    bf16: Bf16Matrix,
};

pub const DsRowSumsParams = extern struct {
    rows: u32,
    width: u32,
    sums_stride: u32,
};

pub const DsNormParams = extern struct {
    rows: u32,
    hidden: u32,
    sums_stride: u32,
    add_res: u32,
    eps: f32,
};

pub const DsPrepParams = extern struct {
    rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    qkv_stride: u32,
    is_ctx: u32,
    base_pos: u32,
    ring_size: u32,
    eps: f32,
};

pub const DsAttnParams = extern struct {
    block_rows: u32,
    num_heads: u32,
    num_kv_heads: u32,
    ctx_begin: u32,
    ctx_end: u32,
    ring_size: u32,
    sums_stride: u32,
    scale: f32,
};

pub const DsSwigluParams = extern struct {
    rows: u32,
    inter: u32,
    sums_stride: u32,
};

pub const DsMarkovParams = extern struct {
    vocab: u32,
    rank: u32,
    chunks: u32,
    step_idx: u32,
};

pub const DsConfParams = extern struct {
    rows: u32,
    hidden: u32,
    markov_rank: u32,
    has_markov: u32,
    bias: f32,
};

pub const ErgoDsparkConfig = struct {
    hidden_size: u32 = 8192,
    intermediate_size: u32 = 16384,
    num_layers: u32 = 5,
    num_heads: u32 = 64,
    num_kv_heads: u32 = 8,
    head_dim: u32 = 128,
    block_size: u32 = 8,
    mask_token_id: u32 = 4,
    sliding_window: u32 = 32768,
    vocab_size: u32 = 262144,
    rms_norm_eps: f32 = 1e-12,
    rope_theta: f64 = 1_000_000.0,
    target_layer_ids: [5]u32 = .{ 1, 16, 31, 46, 61 },
    num_target_taps: u32 = 5,
    enable_confidence_head: bool = false,
    confidence_head_with_markov: bool = false,
    markov_rank: u32 = 0,

    pub fn parseJson(a: std.mem.Allocator, bytes: []const u8) !ErgoDsparkConfig {
        const parsed = try std.json.parseFromSlice(std.json.Value, a, bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidDsparkConfig;
        const obj = parsed.value.object;

        var c = ErgoDsparkConfig{};
        if (try getU32(obj, "hidden_size")) |v| c.hidden_size = v else return error.MissingHiddenSize;
        if (try getU32(obj, "intermediate_size")) |v| c.intermediate_size = v else return error.MissingIntermediateSize;
        if (try getU32(obj, "num_hidden_layers")) |v| c.num_layers = v else return error.MissingNumLayers;
        if (try getU32(obj, "num_attention_heads")) |v| c.num_heads = v else return error.MissingNumHeads;
        if (try getU32(obj, "num_key_value_heads")) |v| c.num_kv_heads = v else return error.MissingNumKvHeads;
        if (try getU32(obj, "head_dim")) |v| c.head_dim = v;
        if (try getU32(obj, "block_size")) |v| c.block_size = v;
        if (try getU32(obj, "sliding_window")) |v| c.sliding_window = v;
        if (try getU32(obj, "vocab_size")) |v| c.vocab_size = v;
        if (getF64(obj, "rms_norm_eps")) |v| c.rms_norm_eps = @floatCast(v);
        if (getF64(obj, "rope_theta")) |v| c.rope_theta = v;
        if (getBool(obj, "enable_confidence_head")) |v| c.enable_confidence_head = v;
        if (getBool(obj, "confidence_head_with_markov")) |v| c.confidence_head_with_markov = v;
        if (try getU32(obj, "markov_rank")) |v| c.markov_rank = v;

        if (obj.get("rope_parameters")) |rp| {
            if (rp == .object) {
                if (getF64(rp.object, "rope_theta")) |v| c.rope_theta = v;
            }
        }
        if (obj.get("dflash_config")) |df| {
            if (df == .object) {
                if (try getU32(df.object, "mask_token_id")) |v| c.mask_token_id = v;
                if (getBool(df.object, "enable_confidence_head")) |v| c.enable_confidence_head = v;
                if (getBool(df.object, "confidence_head_with_markov")) |v| c.confidence_head_with_markov = v;
                if (try getU32(df.object, "markov_rank")) |v| c.markov_rank = v;
                if (df.object.get("target_layer_ids")) |tids| {
                    if (tids != .array or tids.array.items.len == 0 or tids.array.items.len > 5) {
                        return error.InvalidTargetLayerIds;
                    }
                    c.num_target_taps = @intCast(tids.array.items.len);
                    for (tids.array.items, 0..) |item, i| {
                        if (item != .integer) return error.InvalidTargetLayerIds;
                        c.target_layer_ids[i] = std.math.cast(u32, item.integer) orelse return error.InvalidTargetLayerIds;
                    }
                }
            }
        }

        if (c.hidden_size == 0 or (c.hidden_size % 64) != 0) return error.InvalidHiddenSize;
        if (c.intermediate_size == 0 or (c.intermediate_size % 64) != 0) return error.InvalidIntermediateSize;
        if (c.num_layers == 0 or c.num_layers > 16) return error.InvalidNumLayers;
        if (c.num_heads == 0 or c.num_kv_heads == 0 or (c.num_heads % c.num_kv_heads) != 0) return error.InvalidHeadGeometry;
        if (c.head_dim != 128) return error.UnsupportedHeadDim;
        if (c.block_size < 2 or c.block_size > 8) return error.InvalidBlockSize;
        if (c.sliding_window < c.block_size) return error.InvalidSlidingWindow;
        if (c.markov_rank > 512) return error.UnsupportedMarkovRank;
        return c;
    }

    pub fn validateForTarget(self: ErgoDsparkConfig, tc: cfg_mod.ModelConfig) !void {
        if (tc.arch != .ergo) return error.TargetNotErgo;
        if (self.hidden_size != tc.hidden_size) return error.HiddenSizeMismatch;
        if (self.vocab_size != tc.vocab_size) return error.VocabSizeMismatch;
        // Every draft row embeds the mask token through the target's table, whose lookup kernels do not clamp it.
        if (self.mask_token_id >= tc.vocab_size) return error.MaskTokenOutOfRange;
        for (self.target_layer_ids[0..self.num_target_taps]) |lid| {
            if (lid >= tc.num_layers) return error.TargetLayerOutOfRange;
        }
    }

    pub fn load(a: std.mem.Allocator, dir: []const u8) !ErgoDsparkConfig {
        const path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
        defer a.free(path);
        const bytes = try st.mapFile(a, path);
        defer st.unmapFile(bytes);
        return parseJson(a, bytes);
    }

    /// An integer past u32 is refused; a negative or non-integer value still reads as absent, as before.
    fn getU32(obj: std.json.ObjectMap, key: []const u8) error{InvalidDsparkConfig}!?u32 {
        const v = obj.get(key) orelse return null;
        if (v != .integer or v.integer < 0) return null;
        return std.math.cast(u32, v.integer) orelse error.InvalidDsparkConfig;
    }

    fn getF64(obj: std.json.ObjectMap, key: []const u8) ?f64 {
        const v = obj.get(key) orelse return null;
        return switch (v) {
            .float => v.float,
            .integer => @floatFromInt(v.integer),
            else => null,
        };
    }

    fn getBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
        const v = obj.get(key) orelse return null;
        return if (v == .bool) v.bool else null;
    }
};

pub const ErgoDsparkOptions = struct {
    bf16_weights: bool = false,
    confidence_threshold: ?f32 = null,
    max_window: ?u32 = null,
};

pub const DsparkLayer = struct {
    input_norm: BufferRef,
    post_norm: BufferRef,
    q_norm: BufferRef,
    k_norm: BufferRef,
    qkv: DsLinear,
    kv_ctx: DsLinear,
    o_proj: DsLinear,
    gate_up: DsLinear,
    down: DsLinear,
};

pub const DraftProposal = struct {
    tokens: [16]u32 = undefined,
    len: usize = 0,
};

pub const ErgoDspark = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    target: *Model,
    c: ErgoDsparkConfig,
    opts: ErgoDsparkOptions,
    ring_size: u32,
    tap_width: u32,
    q_width: u32,
    kv_width: u32,

    lib: mtl.Library,
    p_row_sums: Pipeline,
    p_rmsnorm_sums: Pipeline,
    p_qk_rope_store: Pipeline,
    p_sw_attn: Pipeline,
    p_swiglu_sums: Pipeline,
    p_add_bf16: Pipeline,
    p_markov_stage1: Pipeline,
    p_markov_stage2: Pipeline,
    p_confidence: Pipeline,

    fc: DsLinear,
    hidden_norm: BufferRef,
    final_norm: BufferRef,
    layers: []DsparkLayer,

    conf_weight: ?BufferRef = null,
    conf_bias: f32 = 0.0,
    markov_w1: ?BufferRef = null,
    markov_w2: ?BufferRef = null,

    owned_bufs: std.ArrayList(Buffer) = .empty,
    ring_buf: Buffer,
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    ctx_h_buf: Buffer,
    ctx_normed_buf: Buffer,
    ctx_kv_buf: Buffer,
    sums_buf: Buffer,
    ctx_sums_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    q_block_buf: Buffer,
    k_block_buf: Buffer,
    v_block_buf: Buffer,
    inv_freq_buf: Buffer,
    logits_buf: Buffer,
    argmax_val_buf: Buffer,
    argmax_idx_buf: Buffer,
    out_tok_buf: Buffer,
    out_val_buf: Buffer,
    conf_out_buf: Buffer,

    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    staged_count: u32 = 0,
    pub const max_ctx_batch: u32 = 64;
    pub const sums_stride: u32 = 64;

    pub const init = @import("ergo_dspark_init.zig").Methods.init;
    pub const absorbRows = @import("ergo_dspark_propose.zig").Methods.absorbRows;
    pub const absorbContiguous = @import("ergo_dspark_propose.zig").Methods.absorbContiguous;
    pub const flushBacklog = @import("ergo_dspark_propose.zig").Methods.flushBacklog;
    pub const proposeBlock = @import("ergo_dspark_propose.zig").Methods.proposeBlock;
    pub const dispatchLinear = @import("ergo_dspark_propose.zig").Methods.dispatchLinear;

    pub fn allocBuf(self: *ErgoDspark, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(@max(len, 64));
        errdefer self.ctx.freeBuffer(b);
        try self.owned_bufs.append(self.a, b);
        return b;
    }

    pub fn reset(self: *ErgoDspark) void {
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.staged_count = 0;
    }

    pub fn deinit(self: *ErgoDspark) void {
        for (self.owned_bufs.items) |b| self.ctx.freeBuffer(b);
        self.owned_bufs.deinit(self.a);
        self.a.free(self.layers);
        self.p_confidence.deinit();
        self.p_markov_stage2.deinit();
        self.p_markov_stage1.deinit();
        self.p_add_bf16.deinit();
        self.p_swiglu_sums.deinit();
        self.p_sw_attn.deinit();
        self.p_qk_rope_store.deinit();
        self.p_rmsnorm_sums.deinit();
        self.p_row_sums.deinit();
        self.lib.deinit();
    }
};

pub const ErgoDsparkDecoder = struct {
    a: std.mem.Allocator,
    drafter: *ErgoDspark,

    pub fn init(a: std.mem.Allocator, drafter: *ErgoDspark) ErgoDsparkDecoder {
        return .{ .a = a, .drafter = drafter };
    }

    pub const generate = @import("ergo_dspark_decode.zig").Methods.generate;
    pub const generateSampled = @import("ergo_dspark_decode.zig").Methods.generateSampled;
};

pub fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

/// The drafter's five required fields with `key` set to `value`, inside dflash_config when `nested`.
fn dsparkJson(a: std.mem.Allocator, key: []const u8, value: []const u8, nested: bool) ![]u8 {
    const required = [_][2][]const u8{
        .{ "hidden_size", "8192" },       .{ "intermediate_size", "16384" }, .{ "num_hidden_layers", "5" },
        .{ "num_attention_heads", "64" }, .{ "num_key_value_heads", "8" },
    };
    var out: std.Io.Writer.Allocating = .init(a);
    defer out.deinit();
    var replaced = false;
    for (required, 0..) |r, i| {
        const mine = !nested and std.mem.eql(u8, r[0], key);
        replaced = replaced or mine;
        try out.writer.print("{s}\"{s}\":{s}", .{ if (i == 0) "{" else ",", r[0], if (mine) value else r[1] });
    }
    if (nested) try out.writer.print(",\"dflash_config\":{{\"{s}\":{s}}}", .{ key, value });
    if (!nested and !replaced) try out.writer.print(",\"{s}\":{s}", .{ key, value });
    try out.writer.writeAll("}");
    return out.toOwnedSlice();
}

test "ErgoDsparkConfig refuses a u32 field past 4294967295 instead of casting it" {
    const a = std.testing.allocator;
    const top = [_][]const u8{
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim",    "block_size",        "sliding_window",    "vocab_size",          "markov_rank",
    };
    for ([_][]const u8{ "4294967296", "9223372036854775807" }) |big| {
        for (top) |key| {
            const json = try dsparkJson(a, key, big, false);
            defer a.free(json);
            try std.testing.expectError(error.InvalidDsparkConfig, ErgoDsparkConfig.parseJson(a, json));
        }
        for ([_][]const u8{ "mask_token_id", "markov_rank" }) |key| {
            const json = try dsparkJson(a, key, big, true);
            defer a.free(json);
            try std.testing.expectError(error.InvalidDsparkConfig, ErgoDsparkConfig.parseJson(a, json));
        }
        const ids = try std.fmt.allocPrint(a, "[1, {s}]", .{big});
        defer a.free(ids);
        const json = try dsparkJson(a, "target_layer_ids", ids, true);
        defer a.free(json);
        try std.testing.expectError(error.InvalidTargetLayerIds, ErgoDsparkConfig.parseJson(a, json));
    }
}

test "ErgoDsparkConfig keeps 4294967295 and every in-range value as given" {
    const a = std.testing.allocator;
    for ([_][2][]const u8{ .{ "vocab_size", "" }, .{ "mask_token_id", "dflash" } }) |k| {
        const json = try dsparkJson(a, k[0], "4294967295", k[1].len > 0);
        defer a.free(json);
        const c = try ErgoDsparkConfig.parseJson(a, json);
        const got = if (k[1].len > 0) c.mask_token_id else c.vocab_size;
        try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), got);
    }
    const rank = try dsparkJson(a, "markov_rank", "4294967295", false);
    defer a.free(rank);
    try std.testing.expectError(error.UnsupportedMarkovRank, ErgoDsparkConfig.parseJson(a, rank));
    const taps = try dsparkJson(a, "target_layer_ids", "[0, 4294967295]", true);
    defer a.free(taps);
    const c = try ErgoDsparkConfig.parseJson(a, taps);
    try std.testing.expectEqual(@as(u32, 2), c.num_target_taps);
    try std.testing.expectEqualSlices(u32, &.{ 0, std.math.maxInt(u32) }, c.target_layer_ids[0..2]);
}

test "ErgoDsparkConfig mask token must be a row of the target embedding" {
    const a = std.testing.allocator;
    const tc = cfg_mod.ModelConfig{
        .arch = .ergo,
        .hidden_size = 8192,
        .intermediate_size = 16384,
        .num_layers = 62,
        .vocab_size = 262144,
        .num_heads = 64,
        .num_kv_heads = 8,
        .head_dim = 128,
        .rms_eps = 1e-6,
        .rope_dims = 128,
        .rope_theta = 1_000_000.0,
    };
    for ([_][]const u8{ "262144", "262145", "4294967295" }) |id| {
        const json = try dsparkJson(a, "mask_token_id", id, true);
        defer a.free(json);
        const c = try ErgoDsparkConfig.parseJson(a, json);
        try std.testing.expectError(error.MaskTokenOutOfRange, c.validateForTarget(tc));
    }
    for ([_][]const u8{ "0", "262143" }) |id| {
        const json = try dsparkJson(a, "mask_token_id", id, true);
        defer a.free(json);
        try (try ErgoDsparkConfig.parseJson(a, json)).validateForTarget(tc);
    }
    const plain = try dsparkJson(a, "block_size", "8", false);
    defer a.free(plain);
    const c = try ErgoDsparkConfig.parseJson(a, plain);
    try std.testing.expectEqual(@as(u32, 4), c.mask_token_id);
    try c.validateForTarget(tc);
}
