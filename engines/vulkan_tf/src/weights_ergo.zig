//! Ergo weight loading: its linear layers, transposed stacked tensors and the model.
const weights = @import("weights.zig");
const ergo = @import("ergo.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const EmbedWeight = weights.EmbedWeight;
const ErgoLayerWeights = weights.ErgoLayerWeights;
const LayerWeights = weights.LayerWeights;
const LinearWeight = weights.LinearWeight;
const ModelConfig = weights.ModelConfig;
const MoeWeights = weights.MoeWeights;
const NormWeight = weights.NormWeight;
const PackContext = weights.PackContext;
const StackedExpertWeight = weights.StackedExpertWeight;
const WeightArena = weights.WeightArena;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getPrefixed = weights.getPrefixed;
const getPrefixedOpt = weights.getPrefixedOpt;
const loadAsBf16Bytes = weights.loadAsBf16Bytes;
const loadAsF32 = weights.loadAsF32;
const loadEmbed = weights.loadEmbed;
const loadErgoResidual = weights.loadErgoResidual;
const loadLinearFromTensors = weights.loadLinearFromTensors;
const loadNorm = weights.loadNorm;

pub fn loadErgoLinear(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    mod: []const u8,
    expected_n: usize,
    expected_k: usize,
    checkpoint_is_transposed: bool,
) !LinearWeight {
    var kb: [160]u8 = undefined;
    const canon = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return error.NameTooLong;
    if (pctx.findTfq5(canon, expected_n, expected_k)) |tl| return tl;
    if (pctx.findTfq3(canon, expected_n, expected_k)) |tl| return tl;

    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const w_t = ckpt.getOptional(std.fmt.bufPrint(&b0, "{s}layers.{d}.{s}.weight", .{ prefix, li, mod }) catch return error.NameTooLong) orelse
        try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.{s}", .{ prefix, li, mod }) catch return error.NameTooLong);
    const s_opt = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.{s}.scales", .{ prefix, li, mod }) catch return error.NameTooLong);
    const b_opt = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.{s}.biases", .{ prefix, li, mod }) catch return error.NameTooLong);

    if (checkpoint_is_transposed and s_opt == null and b_opt == null) {
        if (w_t.rank != 2) return error.ShapeMismatch;
        // Ergo checkpoint stores gate_kernel [H, E], shared_up_proj [H, S], shared_down_proj [S, H]
        // as [in_dim, out_dim]. Always transpose when square (H == S == 8192) or when shape == [k, n].
        const needs_tx = (w_t.shape[0] == expected_k and w_t.shape[1] == expected_n);
        if (needs_tx) {
            const bf = try loadAsBf16Bytes(arena.a, w_t);
            defer if (bf.owned) |ow| arena.a.free(ow);
            const src_u16 = std.mem.bytesAsSlice(u16, bf.bytes);
            const tx = try ergo.transposeBf16Matrix(arena.a, src_u16, expected_k, expected_n);
            defer arena.a.free(tx);
            return .{
                .kind = .bf16,
                .w = try arena.uploadBytes(std.mem.sliceAsBytes(tx)),
                .n = @intCast(expected_n),
                .k = @intCast(expected_k),
            };
        }
    }

    return loadLinearFromTensors(arena, pctx, canon, w_t, s_opt, b_opt, expected_n, expected_k);
}

pub fn loadErgoStacked3dTransposed(
    arena: *WeightArena,
    w_t: st.Tensor,
    n_experts: usize,
    expected_n: usize,
    expected_k: usize,
) !StackedExpertWeight {
    if (w_t.rank != 3 or w_t.shape[0] != n_experts) return error.ShapeMismatch;
    const bf = try loadAsBf16Bytes(arena.a, w_t);
    defer if (bf.owned) |ow| arena.a.free(ow);
    const src_u16 = std.mem.bytesAsSlice(u16, bf.bytes);

    if (w_t.shape[1] == expected_k and w_t.shape[2] == expected_n) {
        const tx = try ergo.transposeStacked3dBf16(arena.a, src_u16, n_experts, expected_k, expected_n);
        defer arena.a.free(tx);
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(tx)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
        };
    }
    if (w_t.shape[1] == expected_n and w_t.shape[2] == expected_k) {
        const ref = if (bf.owned != null) try arena.uploadBytes(bf.bytes) else try arena.uploadRaw(bf.bytes);
        return .{
            .storage = .bf16,
            .w = ref,
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
        };
    }
    return error.ShapeMismatch;
}

/// The raw FP32 table skips loadEmbed, so it gets loadEmbed's row and element checks before the upload.
fn f32EmbedBytes(ew: st.Tensor, vocab: usize, hidden: usize) ![]const u8 {
    if (ew.rank != 0 and ew.shape[0] != vocab) return error.ShapeMismatch;
    const want_elems = std.math.mul(usize, vocab, hidden) catch return error.ShapeMismatch;
    if (ew.elemCount() != want_elems) return error.ShapeMismatch;
    return ew.bytes;
}

pub fn loadErgo(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    c: ModelConfig,
    layers: []LayerWeights,
    ergo_layers: []ErgoLayerWeights,
) !struct { embed: EmbedWeight, final_norm: NormWeight, lm_head: LinearWeight } {
    const prefix: []const u8 = if (ckpt.getOptional("model.tok_embeddings.weight") != null or
        ckpt.getOptional("model.norm.weight") != null)
        "model."
    else
        "";

    // 1. Embeddings: preserve lossless FP32 tok_embeddings.weight for Ergo FP32 residual stream.
    const ew = getPrefixedOpt(ckpt, prefix, "tok_embeddings.weight") orelse
        try getPrefixed(ckpt, prefix, "embed_tokens.weight");
    const es_opt = getPrefixedOpt(ckpt, prefix, "tok_embeddings.scales");
    const eb_opt = getPrefixedOpt(ckpt, prefix, "tok_embeddings.biases");
    const embed: EmbedWeight = if (ew.dtype == .f32 and es_opt == null and eb_opt == null)
        .{ .codes = try arena.uploadRaw(try f32EmbedBytes(ew, c.vocab_size, c.hidden_size)), .mode = .f32 }
    else
        try loadEmbed(arena, ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);

    // TFQ5 MoE kernels run at the shard's dims over scratch sized from config.json: refuse a mismatch.
    if (pctx.tfq5_store) |ts| for (0..c.num_layers) |li| {
        const ml = ts.getMoeLayer(@intCast(li)) orelse continue;
        if (c.layer_is_moe[li] and (ml.num_experts != c.n_routed_experts or ml.orig_hidden != c.hidden_size or
            ml.orig_inter != c.moe_intermediate_size)) return error.ShapeMismatch;
    };

    // 2. LM Head (output.weight, BF16 or TFQ5).
    const lm_head = if (pctx.findTfq5("output", c.vocab_size, c.hidden_size)) |th|
        th
    else if (pctx.findTfq5("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else if (pctx.findTfq3("output", c.vocab_size, c.hidden_size)) |th|
        th
    else if (pctx.findTfq3("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else blk: {
        const hw = getPrefixedOpt(ckpt, prefix, "output.weight") orelse
            getPrefixedOpt(ckpt, "", "output.weight") orelse
            try getPrefixed(ckpt, "", "lm_head.weight");
        const hs = getPrefixedOpt(ckpt, prefix, "output.scales") orelse getPrefixedOpt(ckpt, "", "lm_head.scales");
        const hb = getPrefixedOpt(ckpt, prefix, "output.biases") orelse getPrefixedOpt(ckpt, "", "lm_head.biases");
        break :blk try loadLinearFromTensors(arena, pctx, "output", hw, hs, hb, c.vocab_size, c.hidden_size);
    };

    // 3. Final norm.
    const final_norm = try loadNorm(arena, try getPrefixed(ckpt, prefix, "norm.weight"));

    const h = c.hidden_size;
    const qkv_out = (c.num_heads + 2 * c.num_kv_heads) * c.head_dim;
    const attn_out = c.num_heads * c.head_dim;
    const sh_inter = if (c.moe_shared_intermediate_size > 0) c.moe_shared_intermediate_size else ergo.DEFAULT_SHARED_INTERMEDIATE;

    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        layers[li].kind = .full;
        layers[li].is_moe = c.layer_is_moe[li];

        layers[li].input_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "attention_norm.weight"));
        layers[li].post_attn_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "post_attention_norm.weight"));
        layers[li].pre_ff_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "ffn_norm.weight"));
        layers[li].post_ff_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "post_ffn_norm.weight"));

        var elw = ErgoLayerWeights{
            .wqkv = try loadErgoLinear(arena, pctx, ckpt, prefix, li, "attention.wqkv", qkv_out, h, false),
            .wo = try loadErgoLinear(arena, pctx, ckpt, prefix, li, "attention.wo", h, attn_out, false),
            .q_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "attention.q_norm.weight")),
            .k_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "attention.k_norm.weight")),
            .post_attn_res = try loadErgoResidual(arena, ckpt, prefix, li, "post_attention_residual.scale"),
            .post_ffn_res = try loadErgoResidual(arena, ckpt, prefix, li, "post_ffn_residual.scale"),
        };

        if (!layers[li].is_moe) {
            // Layer 0: dense non-gated ReLU^2 FFN (canonical Ergo uses feed_forward.{up,down}.weight; accept up_proj/down_proj too).
            const up_mod: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.up.weight") != null) "feed_forward.up" else "feed_forward.up_proj";
            const dn_mod: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.down.weight") != null) "feed_forward.down" else "feed_forward.down_proj";
            layers[li].up_proj = try loadErgoLinear(arena, pctx, ckpt, prefix, li, up_mod, c.intermediate_size, h, false);
            layers[li].down_proj = try loadErgoLinear(arena, pctx, ckpt, prefix, li, dn_mod, h, c.intermediate_size, false);
        } else {
            // Layers 1..63: Ergo MoE (256 routed ReLU^2 experts + BF16 shared expert).
            var mw = MoeWeights{
                .gate_proj = try loadErgoLinear(arena, pctx, ckpt, prefix, li, "feed_forward.gate_kernel", c.n_routed_experts, h, true),
                .is_relu2 = true,
                .has_shared = true,
            };
            if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.router_bias")) |rb| {
                mw.gate_bias = .{ .ref = try loadAsF32(arena, rb), .dtype = .f32 };
            }
            mw.shared_up = try loadErgoLinear(arena, pctx, ckpt, prefix, li, "feed_forward.shared_up_proj", sh_inter, h, true);
            mw.shared_down = try loadErgoLinear(arena, pctx, ckpt, prefix, li, "feed_forward.shared_down_proj", h, sh_inter, true);

            elw.shared_output_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "feed_forward.shared_expert_output_norm.scale"));
            elw.expert_output_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "feed_forward.expert_output_norm.scale"));

            // Routed experts: prefer native TFQ5 2-projection shard (moe_L{ll}.tffp5), else BF16 3D fallback.
            if (pctx.tfq5_store) |ts| {
                if (ts.getMoeLayer(@intCast(li))) |ml| {
                    elw.tfq5_moe = ml;
                    mw.fc1_or_gate = .{
                        .storage = .tfq5,
                        .n_experts = ml.num_experts,
                        .n = ml.orig_inter,
                        .k = ml.orig_hidden,
                    };
                    mw.down = .{
                        .storage = .tfq5,
                        .n_experts = ml.num_experts,
                        .n = ml.orig_hidden,
                        .k = ml.orig_inter,
                    };
                    pctx.tfq5_hits += 2;
                }
            }
            if (elw.tfq5_moe == null) {
                const up_3d = try getLayer(ckpt, &nb, prefix, li, "feed_forward.up_proj");
                const dn_3d = try getLayer(ckpt, &nb, prefix, li, "feed_forward.down_proj");
                mw.fc1_or_gate = try loadErgoStacked3dTransposed(arena, up_3d, c.n_routed_experts, c.moe_intermediate_size, h);
                mw.down = try loadErgoStacked3dTransposed(arena, dn_3d, c.n_routed_experts, h, c.moe_intermediate_size);
            }
            layers[li].moe = mw;
        }
        ergo_layers[li] = elw;
    }

    return .{ .embed = embed, .final_norm = final_norm, .lm_head = lm_head };
}

test "an FP32 Ergo embedding whose shape is not [vocab, hidden] is refused before it is uploaded" {
    const a = std.testing.allocator;
    var raw: [9 * 4 * 4]u8 = @splat(0);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    var c: ModelConfig = undefined;
    c.vocab_size = 8;
    c.hidden_size = 4;
    // vocab 8, hidden 4: too few rows (ids 6 and 7 read past the table), extra rows, and a wrong hidden width.
    const cases = [_]st.Tensor{
        .{ .bytes = raw[0 .. 6 * 4 * 4], .dtype = .f32, .shape = .{ 6, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 9 * 4 * 4], .dtype = .f32, .shape = .{ 9, 4, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 8 * 3 * 4], .dtype = .f32, .shape = .{ 8, 3, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = raw[0 .. 24 * 4], .dtype = .f32, .shape = .{ 24, 0, 0, 0, 0, 0 }, .rank = 1 },
    };
    for (cases) |t| {
        try ck.tensors.put(a, "tok_embeddings.weight", t);
        try std.testing.expectError(error.ShapeMismatch, loadErgo(undefined, undefined, &ck, c, &.{}, &.{}));
    }
    const ok: st.Tensor = .{ .bytes = raw[0 .. 8 * 4 * 4], .dtype = .f32, .shape = .{ 8, 4, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectEqual(ok.bytes.ptr, (try f32EmbedBytes(ok, 8, 4)).ptr);
}

test "an Ergo TFQ5 MoE shard whose experts or dims differ from config.json is refused before its layers load" {
    const a = std.testing.allocator;
    const tfq5 = @import("tfq5.zig");
    var c: ModelConfig = undefined;
    c.num_layers = 2;
    c.layer_is_moe = @splat(false);
    c.layer_is_moe[1] = true;
    c.vocab_size = 8;
    c.hidden_size = 256;
    c.n_routed_experts = 4;
    c.moe_intermediate_size = 128;
    // A zero-copy FP32 embedding lets the load reach the MoE check without a device.
    const raw = try a.alloc(f32, 8 * 256);
    defer a.free(raw);
    var ck: st.Checkpoint = .{ .a = a };
    defer ck.tensors.deinit(a);
    try ck.tensors.put(a, "tok_embeddings.weight", .{ .bytes = std.mem.sliceAsBytes(raw), .dtype = .f32, .shape = .{ 8, 256, 0, 0, 0, 0 }, .rank = 2 });
    var arena = WeightArena{ .a = a, .ctx = undefined, .slab_cap = 0 };
    defer arena.ext_shards.deinit(a);
    try arena.ext_shards.append(a, .{ .base = @intFromPtr(raw.ptr), .len = raw.len * 4, .buf = .{ .gpu_addr = 0x1000 } });
    // experts, orig_hidden, orig_inter: the MoE kernels read and write rows of orig_hidden floats.
    const cases = [_][3]u32{ .{ 4, 256, 128 }, .{ 4, 384, 128 }, .{ 4, 200, 128 }, .{ 3, 256, 128 }, .{ 4, 256, 96 } };
    for (cases, 0..) |dims, i| {
        var store = tfq5.Store{ .a = a, .ctx = undefined, .tables = undefined };
        defer store.moe_layers.deinit(a);
        try store.moe_layers.put(a, 1, .{ .a = a, .ctx = undefined, .weights_buf = .{}, .scales_buf = .{}, .metas_buf = .{}, .metas = &.{}, .layer_idx = 1, .num_experts = dims[0], .hidden_size = (dims[1] + 127) / 128 * 128, .moe_inter = (dims[2] + 127) / 128 * 128, .orig_hidden = dims[1], .orig_inter = dims[2], .has_gate = false });
        var pctx = PackContext{ .a = a, .ctx = undefined, .writer = undefined, .tfq5_store = &store };
        // The matching shard passes and the load stops at the absent LM head instead.
        const want: anyerror = if (i == 0) error.MissingTensor else error.ShapeMismatch;
        try std.testing.expectError(want, loadErgo(&arena, &pctx, &ck, c, &.{}, &.{}));
    }
}
