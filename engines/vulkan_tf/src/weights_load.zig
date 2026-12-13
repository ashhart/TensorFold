//! A checkpoint directory's weights onto the device: every family's layers, packs and TFQ stores.
const weights = @import("weights.zig");
const gpu = @import("gpu.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq5.zig");
const EmbedWeight = weights.EmbedWeight;
const ErgoLayerWeights = weights.ErgoLayerWeights;
const LayerWeights = weights.LayerWeights;
const LinearWeight = weights.LinearWeight;
const LoadOptions = weights.LoadOptions;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const NormWeight = weights.NormWeight;
const PackContext = weights.PackContext;
const WeightArena = weights.WeightArena;
const buildRopeInvFreqs = weights.buildRopeInvFreqs;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getPrefixed = weights.getPrefixed;
const getPrefixedOpt = weights.getPrefixedOpt;
const loadEmbed = weights.loadEmbed;
const loadErgo = weights.loadErgo;
const loadFullAttnLayer = weights.loadFullAttnLayer;
const loadLinearAttnLayer = weights.loadLinearAttnLayer;
const loadLinearFromTensors = weights.loadLinearFromTensors;
const loadLinearLayer = weights.loadLinearLayer;
const loadMlaLayer = weights.loadMlaLayer;
const loadNemotronH = weights.loadNemotronH;
const loadNorm = weights.loadNorm;
const loadShortConvLayer = weights.loadShortConvLayer;
const loadSwigluMoeLayer = weights.loadSwigluMoeLayer;
const tiedLmHeadFromEmbed = weights.tiedLmHeadFromEmbed;

pub const intel_vendor_id: u32 = 0x8086;

/// Guard zero-copy host-pointer safetensors imports on Intel UMA (Linux i915 SubmitFailed) unless opted in.
pub fn shouldImportZeroCopyShards(force_zero_copy: bool, caps: gpu.DeviceCaps) bool {
    if (!caps.is_uma or !caps.has_ext_host_mem) return false;
    if (force_zero_copy) return true;
    return caps.vendor_id != intel_vendor_id;
}

pub fn loadEx(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, model_dir: []const u8, opts: LoadOptions) !ModelWeights {
    var tfq3_opt = try tfq3.Store.open(a, ctx, model_dir, opts.force_zero_copy);
    errdefer if (tfq3_opt) |*ts| ts.deinit();

    var tfq5_opt = try tfq5.Store.open(a, ctx, model_dir, opts.force_zero_copy);
    errdefer if (tfq5_opt) |*ts| ts.deinit();

    const allow_pack = !opts.no_pack and !pcache.isDisabled();
    var cache_opt: ?pcache.PackCache = if (allow_pack)
        try pcache.PackCache.tryLoad(a, ctx, model_dir, c, opts.force_zero_copy)
    else
        null;
    errdefer if (cache_opt) |*pc| pc.deinit();

    var ckpt = try st.Checkpoint.openDir(a, model_dir);
    var ckpt_owns_maps = true;
    defer {
        if (!ckpt_owns_maps) {
            ckpt.maps.clearRetainingCapacity();
        }
        ckpt.close();
    }

    var ckpt_total_bytes: usize = 0;
    for (ckpt.maps.items) |m| ckpt_total_bytes += m.len;

    var arena = WeightArena.init(a, ctx, ckpt_total_bytes);
    errdefer arena.deinit();

    var used_ext_host = false;
    if (shouldImportZeroCopyShards(opts.force_zero_copy, ctx.caps)) {
        used_ext_host = arena.tryImportShards(ckpt.maps.items, opts.force_zero_copy);
    }
    arena.setRemainingHint(ckpt_total_bytes -| arena.zero_copy_bytes, used_ext_host);

    var pctx = PackContext{
        .a = a,
        .ctx = ctx,
        .allow_pack = allow_pack,
        .cache = if (cache_opt) |*pc| pc else null,
        .tfq3_store = if (tfq3_opt) |*ts| ts else null,
        .tfq5_store = if (tfq5_opt) |*ts| ts else null,
        .writer = pcache.Writer.init(a),
        .writer_ok = allow_pack and (cache_opt == null),
    };
    defer pctx.deinit();

    const layers = try a.alloc(LayerWeights, c.num_layers);
    errdefer a.free(layers);
    for (layers) |*lw| lw.* = .{};

    var ergo_layers: []ErgoLayerWeights = &.{};
    errdefer if (ergo_layers.len > 0) a.free(ergo_layers);

    var embed: EmbedWeight = undefined;
    var final_norm: NormWeight = undefined;
    var lm_head: LinearWeight = undefined;
    var norm_plus_one = c.rms_norm_add_one;

    if (c.arch == .ergo) {
        ergo_layers = try a.alloc(ErgoLayerWeights, c.num_layers);
        for (ergo_layers) |*elw| elw.* = .{};
        const er = try loadErgo(&arena, &pctx, &ckpt, c, layers, ergo_layers);
        embed = er.embed;
        final_norm = er.final_norm;
        lm_head = er.lm_head;
        norm_plus_one = false;
    } else if (c.arch == .nemotron_h) {
        const nem = try loadNemotronH(&arena, &pctx, &ckpt, c, layers);
        embed = nem.embed;
        final_norm = nem.final_norm;
        lm_head = nem.lm_head;
        norm_plus_one = false;
    } else {
        const prefix: []const u8 = if (ckpt.getOptional("language_model.model.norm.weight") != null or ckpt.getOptional("language_model.model.embedding_norm.weight") != null)
            "language_model.model."
        else if (ckpt.getOptional("model.language_model.norm.weight") != null or ckpt.getOptional("model.language_model.embedding_norm.weight") != null)
            "model.language_model."
        else
            "model.";
        const head_prefix: []const u8 = if (ckpt.getOptional("language_model.lm_head.weight") != null)
            "language_model."
        else
            "";

        var shift_norms = false;
        if (c.arch == .qwen35_hybrid) {
            var chk_buf: [160]u8 = undefined;
            for (0..c.num_layers) |li| {
                if (c.layer_kinds[li] == .linear) {
                    if (getLayerOpt(&ckpt, &chk_buf, prefix, li, "linear_attn.conv1d.weight")) |cw| {
                        if (cw.rank == 3 and cw.shape[2] != 1) shift_norms = true;
                    }
                    break;
                }
            }
        }
        norm_plus_one = shift_norms or c.rms_norm_add_one;

        // 1. Embeddings and LM Head.
        const ew = try getPrefixed(&ckpt, prefix, "embed_tokens.weight");
        const es_opt = getPrefixedOpt(&ckpt, prefix, "embed_tokens.scales");
        const eb_opt = getPrefixedOpt(&ckpt, prefix, "embed_tokens.biases");
        embed = try loadEmbed(&arena, ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);

        if (pctx.findTfq5("lm_head", c.vocab_size, c.hidden_size)) |th| {
            lm_head = th;
        } else if (pctx.findTfq3("lm_head", c.vocab_size, c.hidden_size)) |th| {
            lm_head = th;
        } else {
            const tied_head = c.tie_word_embeddings or (getPrefixedOpt(&ckpt, head_prefix, "lm_head.weight") == null);
            if (tied_head) {
                if (allow_pack and es_opt != null and eb_opt != null and (c.hidden_size % kpack.QK4_TILE_ELEMS) == 0) {
                    lm_head = try loadLinearFromTensors(&arena, &pctx, "lm_head", ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);
                } else {
                    lm_head = try tiedLmHeadFromEmbed(embed, c.vocab_size, c.hidden_size);
                }
            } else {
                const hw = try getPrefixed(&ckpt, head_prefix, "lm_head.weight");
                const hs = getPrefixedOpt(&ckpt, head_prefix, "lm_head.scales");
                const hb = getPrefixedOpt(&ckpt, head_prefix, "lm_head.biases");
                lm_head = try loadLinearFromTensors(&arena, &pctx, "lm_head", hw, hs, hb, c.vocab_size, c.hidden_size);
            }
        }

        // 2. Final norm.
        const fn_t = getPrefixedOpt(&ckpt, prefix, "norm.weight") orelse try getPrefixed(&ckpt, prefix, "embedding_norm.weight");
        final_norm = try loadNorm(&arena, fn_t);

        // 3. Per-layer weights.
        var name_buf: [160]u8 = undefined;
        for (0..c.num_layers) |li| {
            const kind = c.layer_kinds[li];
            layers[li].kind = kind;
            layers[li].is_moe = c.layer_is_moe[li];

            const in_n = getLayerOpt(&ckpt, &name_buf, prefix, li, "input_layernorm.weight") orelse
                try getLayer(&ckpt, &name_buf, prefix, li, "operator_norm.weight");
            layers[li].input_norm = try loadNorm(&arena, in_n);

            if (c.glm4_post_norms) {
                const psa = try getLayer(&ckpt, &name_buf, prefix, li, "post_self_attn_layernorm.weight");
                const pre_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight");
                const post_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_mlp_layernorm.weight");
                layers[li].post_attn_norm = try loadNorm(&arena, psa);
                layers[li].pre_ff_norm = try loadNorm(&arena, pre_ff);
                layers[li].post_ff_norm = try loadNorm(&arena, post_ff);
            } else if (c.has_post_norms) {
                const pa_n = try getLayer(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight");
                const pre_ff = try getLayer(&ckpt, &name_buf, prefix, li, "pre_feedforward_layernorm.weight");
                const post_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_feedforward_layernorm.weight");
                layers[li].post_attn_norm = try loadNorm(&arena, pa_n);
                layers[li].pre_ff_norm = try loadNorm(&arena, pre_ff);
                layers[li].post_ff_norm = try loadNorm(&arena, post_ff);
            } else {
                const pa_n = getLayerOpt(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight") orelse
                    try getLayer(&ckpt, &name_buf, prefix, li, "ffn_norm.weight");
                layers[li].post_attn_norm = try loadNorm(&arena, pa_n);
            }

            if (kind == .linear) {
                layers[li].linear = try loadLinearAttnLayer(&arena, &pctx, &ckpt, prefix, li, c);
            } else if (kind == .short_conv) {
                layers[li].short_conv = try loadShortConvLayer(&arena, &pctx, &ckpt, prefix, li, c);
            } else if (kind == .full and c.use_mla) {
                layers[li].mla = try loadMlaLayer(&arena, &pctx, &ckpt, prefix, li, c);
            } else if (kind == .full) {
                layers[li].full = try loadFullAttnLayer(&arena, &pctx, &ckpt, prefix, li, c);
            } else {
                return error.UnsupportedLayerKind;
            }

            if (layers[li].is_moe) {
                layers[li].moe = try loadSwigluMoeLayer(&arena, &pctx, &ckpt, prefix, li, c);
            } else {
                const has_fused_gu = (getLayerOpt(&ckpt, &name_buf, prefix, li, "mlp.gate_up_proj.weight") != null) or
                    pctx.hasTfq3Layer(li, "mlp.gate_up_proj", 2 * c.intermediate_size, c.hidden_size);
                const has_ff_w1 = (getLayerOpt(&ckpt, &name_buf, prefix, li, "feed_forward.w1.weight") != null) or
                    pctx.hasTfq3Layer(li, "feed_forward.w1", c.intermediate_size, c.hidden_size);
                const has_ff_gate = (getLayerOpt(&ckpt, &name_buf, prefix, li, "feed_forward.gate_proj.weight") != null) or
                    pctx.hasTfq3Layer(li, "feed_forward.gate_proj", c.intermediate_size, c.hidden_size);

                if (has_fused_gu) {
                    layers[li].gate_up_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "mlp.gate_up_proj", 2 * c.intermediate_size, c.hidden_size);
                    layers[li].down_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "mlp.down_proj", c.hidden_size, c.intermediate_size);
                } else if (has_ff_w1) {
                    layers[li].gate_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.w1", c.intermediate_size, c.hidden_size);
                    layers[li].up_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.w3", c.intermediate_size, c.hidden_size);
                    layers[li].down_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.w2", c.hidden_size, c.intermediate_size);
                } else if (has_ff_gate) {
                    layers[li].gate_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.gate_proj", c.intermediate_size, c.hidden_size);
                    layers[li].up_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.up_proj", c.intermediate_size, c.hidden_size);
                    layers[li].down_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "feed_forward.down_proj", c.hidden_size, c.intermediate_size);
                } else {
                    layers[li].gate_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "mlp.gate_proj", c.intermediate_size, c.hidden_size);
                    layers[li].up_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "mlp.up_proj", c.intermediate_size, c.hidden_size);
                    layers[li].down_proj = try loadLinearLayer(&arena, &pctx, &ckpt, prefix, li, "mlp.down_proj", c.hidden_size, c.intermediate_size);
                }
            }
        }
    }

    // 4. Precompute RoPE inverse frequency tables in f64 and upload once as f32.
    const rope_refs = try buildRopeInvFreqs(a, &arena, c);

    // Persist newly GPU-packed QK4 tiles into .vktf cache for instant warm reloads.
    if (pctx.writer_ok and pctx.writer.items.items.len > 0) {
        pctx.writer.save(model_dir, c) catch {};
    }

    var keep_maps: std.ArrayList([]const u8) = .empty;
    if (used_ext_host) {
        keep_maps = ckpt.maps;
        ckpt_owns_maps = false;
    }

    const bufs = arena.buffers;
    var total_bytes = arena.total_bytes;
    var zero_copy_bytes = arena.zero_copy_bytes;
    if (cache_opt) |pc| {
        total_bytes += pc.total_bytes;
        zero_copy_bytes += pc.zero_copy_bytes;
    }
    if (tfq3_opt) |ts| {
        total_bytes += ts.total_bytes;
        zero_copy_bytes += ts.zero_copy_bytes;
    }
    if (tfq5_opt) |ts| {
        total_bytes += ts.total_bytes;
        zero_copy_bytes += ts.zero_copy_bytes;
    }
    arena.ext_shards.deinit(a);

    return .{
        .a = a,
        .ctx = ctx,
        .buffers = bufs,
        .keep_maps = keep_maps,
        .pack_cache = cache_opt,
        .tfq3_store = tfq3_opt,
        .tfq5_store = tfq5_opt,
        .embed = embed,
        .final_norm = final_norm,
        .lm_head = lm_head,
        .layers = layers,
        .ergo_layers = ergo_layers,
        .inv_freq = rope_refs.global,
        .inv_freq_local = rope_refs.local,
        .norm_plus_one = norm_plus_one,
        .total_bytes = total_bytes,
        .zero_copy_bytes = zero_copy_bytes,
        .qk4_packed_tensors = pctx.packed_count,
        .qk4_cache_hits = pctx.cache_hits,
        .tfq3_tensors = pctx.tfq3_hits,
        .tfq5_tensors = pctx.tfq5_hits,
    };
}
