// Safetensors, GGUF, TFQ3 (.tffpw), TFQ5 (.tffp5), and QK4 (.vktf) weight loader for Vulkan GPU buffers.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const gguf = @import("gguf.zig");
const cfg_mod = @import("config.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq5.zig");
const ergo = @import("ergo.zig");

const ModelConfig = cfg_mod.ModelConfig;
const LayerKind = cfg_mod.LayerKind;
const Buffer = gpu.Buffer;
const BufferRef = gpu.BufferRef;

pub const LoadOptions = struct {
    force_zero_copy: bool = false,
    no_pack: bool = false,
};

pub fn isQuantizedGgmlType(t: gguf.GgmlType) bool {
    return switch (t) {
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

pub const LinearKind = enum {
    f16,
    bf16,
    q4,
    q8,
    qk4,
    tfq3,
    tfq5,
};

pub const LinearWeight = struct {
    kind: LinearKind,
    w: BufferRef,
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    n: u32,
    k: u32,
    group_size: u16 = 64,
    scale_is_bf16: bool = true,
    bits: u8 = 4,
    fwht_rotated: bool = false,
    tfq5_mat: ?tfq5.Tfq5Matrix = null,
};

pub const NormWeight = struct {
    ref: BufferRef,
    dtype: kops.WeightDType,
};

pub const EmbedWeight = struct {
    codes: BufferRef,
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    mode: kops.EmbedMode,
};

pub const FullAttnWeights = struct {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: ?LinearWeight = null,
    o_proj: LinearWeight,
    q_bias: ?NormWeight = null,
    k_bias: ?NormWeight = null,
    v_bias: ?NormWeight = null,
    q_norm: ?NormWeight = null,
    k_norm: ?NormWeight = null,
};

pub const LinearAttnWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    out_proj: LinearWeight,
    conv_weight: NormWeight,
    a_log: BufferRef,
    dt_bias: NormWeight,
    gdn_norm: NormWeight,
};

pub const MambaLayerWeights = struct {
    in_proj: LinearWeight = undefined,
    out_proj: LinearWeight = undefined,
    conv_weight: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    conv_bias: ?NormWeight = null,
    a_log: BufferRef = .{},
    dt_bias: ?NormWeight = null,
    d_skip: ?NormWeight = null,
    mamba_norm: ?NormWeight = null,
};

pub const ShortConvLayerWeights = struct {
    in_proj: LinearWeight = undefined,
    out_proj: LinearWeight = undefined,
    conv_weight: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    in_bias: ?NormWeight = null,
    conv_bias: ?NormWeight = null,
    out_bias: ?NormWeight = null,
};

pub const MlaLayerWeights = struct {
    has_q_lora: bool = false,
    q_proj: LinearWeight = undefined,
    q_a_proj: LinearWeight = undefined,
    q_a_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    q_b_proj: LinearWeight = undefined,
    kv_a_proj: LinearWeight = undefined,
    kv_a_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    kv_b_proj: LinearWeight = undefined,
    o_proj: LinearWeight = undefined,
    q_a_bias: ?NormWeight = null,
    kv_a_bias: ?NormWeight = null,
};

pub const ExpertStorage = enum {
    qk4,
    q4,
    bf16,
    tfq5,
};

pub const ErgoLayerWeights = struct {
    wqkv: LinearWeight = undefined,
    wo: LinearWeight = undefined,
    q_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    k_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    post_attn_res: ergo.ErgoResidualCoeffs = .{},
    post_ffn_res: ergo.ErgoResidualCoeffs = .{},
    expert_output_norm: ?NormWeight = null,
    shared_output_norm: ?NormWeight = null,
    tfq5_moe: ?*const tfq5.Tfq5MoeLayer = null,
};

pub const StackedExpertWeight = struct {
    storage: ExpertStorage = .bf16,
    w: BufferRef = .{},
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    n_experts: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    group_size: u16 = 64,
    scale_is_bf16: bool = true,
};

pub const MoeWeights = struct {
    gate_proj: LinearWeight = undefined,
    gate_bias: ?NormWeight = null,
    is_relu2: bool = false,
    fc1_or_gate: StackedExpertWeight = .{},
    up: ?StackedExpertWeight = null,
    down: StackedExpertWeight = .{},
    has_shared: bool = false,
    shared_gate: ?LinearWeight = null,
    shared_up: ?LinearWeight = null,
    shared_down: ?LinearWeight = null,
    shared_gate_vec: ?LinearWeight = null,
};

pub const LayerWeights = struct {
    kind: LayerKind = .full,
    is_moe: bool = false,
    input_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    post_attn_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    pre_ff_norm: ?NormWeight = null,
    post_ff_norm: ?NormWeight = null,
    full: FullAttnWeights = undefined,
    linear: LinearAttnWeights = undefined,
    mamba: MambaLayerWeights = undefined,
    short_conv: ShortConvLayerWeights = undefined,
    mla: MlaLayerWeights = undefined,
    moe: MoeWeights = undefined,
    gate_proj: ?LinearWeight = null,
    up_proj: ?LinearWeight = null,
    gate_up_proj: ?LinearWeight = null,
    down_proj: LinearWeight = undefined,
};

pub const ModelWeights = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    buffers: std.ArrayList(Buffer) = .empty,
    keep_maps: std.ArrayList([]const u8) = .empty,
    pack_cache: ?pcache.PackCache = null,
    tfq3_store: ?tfq3.Store = null,
    tfq5_store: ?tfq5.Store = null,
    embed: EmbedWeight,
    final_norm: NormWeight,
    lm_head: LinearWeight,
    layers: []LayerWeights,
    ergo_layers: []ErgoLayerWeights = &.{},
    inv_freq: BufferRef,
    inv_freq_local: BufferRef,
    norm_plus_one: bool = false,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,
    qk4_packed_tensors: usize = 0,
    qk4_cache_hits: usize = 0,
    tfq3_tensors: usize = 0,
    tfq5_tensors: usize = 0,

    pub fn deinit(self: *ModelWeights) void {
        if (self.ergo_layers.len > 0) self.a.free(self.ergo_layers);
        self.a.free(self.layers);
        for (self.buffers.items) |b| self.ctx.freeBuffer(b);
        self.buffers.deinit(self.a);
        for (self.keep_maps.items) |m| os.unmapFile(m);
        self.keep_maps.deinit(self.a);
        if (self.pack_cache) |*pc| pc.deinit();
        if (self.tfq3_store) |*ts| ts.deinit();
        if (self.tfq5_store) |*ts| ts.deinit();
    }

    pub fn load(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, model_dir: []const u8, force_zero_copy: bool) !ModelWeights {
        return loadEx(a, ctx, c, model_dir, .{ .force_zero_copy = force_zero_copy });
    }

    pub fn loadEx(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, model_dir: []const u8, opts: LoadOptions) !ModelWeights {
        var tfq3_opt = try tfq3.Store.open(a, ctx, model_dir, opts.force_zero_copy);
        errdefer if (tfq3_opt) |*ts| ts.deinit();

        var tfq5_opt = try tfq5.Store.open(a, ctx, model_dir, opts.force_zero_copy);
        errdefer if (tfq5_opt) |*ts| ts.deinit();

        const allow_pack = !opts.no_pack and !pcache.isDisabled();
        var cache_opt: ?pcache.PackCache = if (allow_pack)
            pcache.PackCache.tryLoad(a, ctx, model_dir, c, opts.force_zero_copy)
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
        if (ctx.caps.is_uma and ctx.caps.has_ext_host_mem) {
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

    pub fn loadFromGguf(
        a: std.mem.Allocator,
        ctx: *gpu.Context,
        c: ModelConfig,
        gf: *gguf.GgufFile,
        gguf_path: []const u8,
        opts: LoadOptions,
    ) !ModelWeights {
        const allow_pack = !opts.no_pack and !pcache.isDisabled();
        var cache_opt: ?pcache.PackCache = if (allow_pack)
            pcache.PackCache.tryLoadGguf(a, ctx, gguf_path, gf.fileSize(), c, opts.force_zero_copy)
        else
            null;
        errdefer if (cache_opt) |*pc| pc.deinit();

        const file_hint: usize = @intCast(@min(gf.fileSize(), @as(u64, std.math.maxInt(usize))));
        var arena = WeightArena.init(a, ctx, file_hint);
        errdefer arena.deinit();

        var pctx = PackContext{
            .a = a,
            .ctx = ctx,
            .allow_pack = allow_pack,
            .cache = if (cache_opt) |*pc| pc else null,
            .tfq3_store = null,
            .writer = pcache.Writer.init(a),
            .writer_ok = allow_pack and (cache_opt == null),
        };
        defer pctx.deinit();

        const layers = try a.alloc(LayerWeights, c.num_layers);
        errdefer a.free(layers);
        for (layers) |*lw| lw.* = .{};

        const tok_t = gf.getTensor("token_embd.weight") orelse return error.MissingTensor;
        if (tok_t.dims[0] != c.hidden_size or tok_t.rowCount() != c.vocab_size) return error.ShapeMismatch;
        const embed_f16 = try gf.readTensorAsF16(arena.a, tok_t);
        defer arena.a.free(embed_f16);
        const embed = EmbedWeight{
            .codes = try arena.uploadBytes(std.mem.sliceAsBytes(embed_f16)),
            .mode = .f16,
        };

        const lm_head = if (gf.getTensor("output.weight") != null)
            try loadGgufLinear(&arena, &pctx, gf, "lm_head", "output.weight", c.vocab_size, c.hidden_size)
        else if (allow_pack and isQuantizedGgmlType(tok_t.ggml_type) and (c.hidden_size % kpack.QK4_TILE_ELEMS) == 0)
            try loadGgufLinear(&arena, &pctx, gf, "lm_head", "token_embd.weight", c.vocab_size, c.hidden_size)
        else
            try tiedLmHeadFromEmbed(embed, c.vocab_size, c.hidden_size);

        const final_norm = try loadGgufNorm(&arena, gf, "output_norm.weight");

        var nb: [160]u8 = undefined;
        var kb: [160]u8 = undefined;
        for (0..c.num_layers) |li| {
            const kind = c.layer_kinds[li];
            layers[li].kind = kind;
            layers[li].is_moe = c.layer_is_moe[li];
            if (kind != .full) return error.UnsupportedLayerKind;

            layers[li].input_norm = try loadGgufNorm(
                &arena,
                gf,
                std.fmt.bufPrint(&nb, "blk.{d}.attn_norm.weight", .{li}) catch return error.NameTooLong,
            );

            if (c.has_post_norms) {
                layers[li].post_attn_norm = try loadGgufNorm(
                    &arena,
                    gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.post_attention_norm.weight", .{li}) catch return error.NameTooLong,
                );
                layers[li].pre_ff_norm = try loadGgufNorm(
                    &arena,
                    gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{li}) catch return error.NameTooLong,
                );
                layers[li].post_ff_norm = try loadGgufNorm(
                    &arena,
                    gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.post_ffw_norm.weight", .{li}) catch return error.NameTooLong,
                );
            } else {
                layers[li].post_attn_norm = try loadGgufNorm(
                    &arena,
                    gf,
                    std.fmt.bufPrint(&nb, "blk.{d}.ffn_norm.weight", .{li}) catch return error.NameTooLong,
                );
            }

            layers[li].full = try loadGgufFullAttnLayer(&arena, &pctx, gf, li, c);

            if (layers[li].is_moe) {
                layers[li].moe = try loadGgufMoeLayer(&arena, &pctx, gf, li, c);
            } else {
                layers[li].gate_proj = try loadGgufLinear(
                    &arena,
                    &pctx,
                    gf,
                    std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate_proj", .{li}) catch return error.NameTooLong,
                    std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate.weight", .{li}) catch return error.NameTooLong,
                    c.intermediate_size,
                    c.hidden_size,
                );
                layers[li].up_proj = try loadGgufLinear(
                    &arena,
                    &pctx,
                    gf,
                    std.fmt.bufPrint(&kb, "layers.{d}.mlp.up_proj", .{li}) catch return error.NameTooLong,
                    std.fmt.bufPrint(&nb, "blk.{d}.ffn_up.weight", .{li}) catch return error.NameTooLong,
                    c.intermediate_size,
                    c.hidden_size,
                );
                layers[li].down_proj = try loadGgufLinear(
                    &arena,
                    &pctx,
                    gf,
                    std.fmt.bufPrint(&kb, "layers.{d}.mlp.down_proj", .{li}) catch return error.NameTooLong,
                    std.fmt.bufPrint(&nb, "blk.{d}.ffn_down.weight", .{li}) catch return error.NameTooLong,
                    c.hidden_size,
                    c.intermediate_size,
                );
            }
        }

        var rope_freqs_opt: ?[]f32 = null;
        defer if (rope_freqs_opt) |rf| a.free(rf);
        if (gf.getTensor("rope_freqs.weight")) |rft| {
            rope_freqs_opt = try gf.readTensorAsF32(a, rft);
        }
        const rope_refs = try buildRopeInvFreqsWithScale(a, &arena, c, rope_freqs_opt);

        if (pctx.writer_ok and pctx.writer.items.items.len > 0) {
            pctx.writer.saveGguf(gguf_path, gf.fileSize(), c) catch {};
        }

        const bufs = arena.buffers;
        var total_bytes = arena.total_bytes;
        var zero_copy_bytes = arena.zero_copy_bytes;
        if (cache_opt) |pc| {
            total_bytes += pc.total_bytes;
            zero_copy_bytes += pc.zero_copy_bytes;
        }
        arena.ext_shards.deinit(a);

        return .{
            .a = a,
            .ctx = ctx,
            .buffers = bufs,
            .keep_maps = .empty,
            .pack_cache = cache_opt,
            .tfq3_store = null,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .inv_freq = rope_refs.global,
            .inv_freq_local = rope_refs.local,
            .norm_plus_one = false,
            .total_bytes = total_bytes,
            .zero_copy_bytes = zero_copy_bytes,
            .qk4_packed_tensors = pctx.packed_count,
            .qk4_cache_hits = pctx.cache_hits,
            .tfq3_tensors = 0,
        };
    }
};

const PackContext = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    allow_pack: bool = true,
    cache: ?*const pcache.PackCache = null,
    tfq3_store: ?*const tfq3.Store = null,
    tfq5_store: ?*const tfq5.Store = null,
    writer: pcache.Writer,
    writer_ok: bool = false,
    pipes: [3][2]?gpu.Pipeline = .{ .{ null, null }, .{ null, null }, .{ null, null } },
    packed_count: usize = 0,
    cache_hits: usize = 0,
    tfq3_hits: usize = 0,
    tfq5_hits: usize = 0,
    writer_bytes: usize = 0,

    fn deinit(self: *PackContext) void {
        for (0..3) |gi| {
            for (0..2) |bi| {
                if (self.pipes[gi][bi]) |p| self.ctx.destroyPipeline(p);
            }
        }
        self.writer.deinit();
    }

    fn findTfq5(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?LinearWeight {
        const ts = self.tfq5_store orelse return null;
        const mat = ts.findDense(canon_key, n, k) orelse return null;
        self.tfq5_hits += 1;
        return .{
            .kind = .tfq5,
            .w = mat.w_u32,
            .scales = mat.scales_f16,
            .n = mat.orig_R,
            .k = mat.orig_C,
            .group_size = 128,
            .scale_is_bf16 = false,
            .bits = @intCast(mat.rate_x2),
            .fwht_rotated = true,
            .tfq5_mat = mat,
        };
    }

    fn hasTfq5Layer(self: *const PackContext, li: usize, mod: []const u8, n: usize, k: usize) bool {
        const ts = self.tfq5_store orelse return false;
        var kb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return false;
        return ts.findDense(key, n, k) != null;
    }

    fn findTfq3(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?LinearWeight {
        const ts = self.tfq3_store orelse return null;
        const tl = ts.find(canon_key, n, k) orelse return null;
        self.tfq3_hits += 1;
        return .{
            .kind = .tfq3,
            .w = tl.w_u32,
            .scales = tl.scales_f16,
            .biases = tl.biases_f16,
            .n = tl.n,
            .k = tl.k,
            .group_size = tfq3.block_size,
            .scale_is_bf16 = false,
            .bits = tl.bits,
            .fwht_rotated = tl.fwht_rotated,
        };
    }

    fn hasTfq3Layer(self: *const PackContext, li: usize, mod: []const u8, n: usize, k: usize) bool {
        const ts = self.tfq3_store orelse return false;
        var kb: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return false;
        return ts.find(key, n, k) != null;
    }

    fn findCachedQk4(self: *PackContext, canon_key: []const u8, n: usize, k: usize) ?BufferRef {
        const pc = self.cache orelse return null;
        const ct = pc.get(canon_key) orelse return null;
        if (ct.format != pcache.FORMAT_QK4_256 or ct.n != n or ct.k != k) return null;
        if (ct.byte_len < kpack.qk4ByteSize(n, k)) return null;
        self.packed_count += 1;
        self.cache_hits += 1;
        return ct.ref;
    }

    fn recordCacheBytes(self: *PackContext, canon_key: []const u8, n: usize, k: usize, buf: []const u8) void {
        const max_cache_writer_bytes: usize = 16 * 1024 * 1024 * 1024;
        if (self.writer_ok and canon_key.len > 0 and canon_key.len < pcache.max_name_len and buf.len <= max_cache_writer_bytes and self.writer_bytes <= max_cache_writer_bytes - buf.len) {
            if (self.writer.addBytes(canon_key, @intCast(n), @intCast(k), pcache.FORMAT_QK4_256, buf)) {
                self.writer_bytes += buf.len;
            } else |_| {
                self.writer_ok = false;
            }
        }
    }

    fn getPackPipe(self: *PackContext, gs: u16, is_bf16: bool) !gpu.Pipeline {
        const gi: usize = switch (gs) {
            32 => 0,
            64 => 1,
            128 => 2,
            else => return error.UnsupportedGroupSize,
        };
        const bi: usize = if (is_bf16) 1 else 0;
        if (self.pipes[gi][bi]) |p| return p;
        const spv_words = try kpack.buildPackQk4(self.a, gs, is_bf16);
        defer self.a.free(spv_words);
        const p = try self.ctx.createPipeline(spv_words, "pack_qk4", false);
        self.pipes[gi][bi] = p;
        return p;
    }

    fn packQ4BytesToQk4(
        self: *PackContext,
        arena: *WeightArena,
        canon_key: []const u8,
        w_bytes: []const u8,
        s_bytes: []const u8,
        b_bytes: []const u8,
        n: usize,
        k: usize,
        gs: u16,
        scale_is_bf16: bool,
    ) !BufferRef {
        const pipe = try self.getPackPipe(gs, scale_is_bf16);
        const qk4_bytes = kpack.qk4ByteSize(n, k);

        var tmp_w: ?Buffer = null;
        defer if (tmp_w) |b| self.ctx.freeBuffer(b);
        var tmp_s: ?Buffer = null;
        defer if (tmp_s) |b| self.ctx.freeBuffer(b);
        var tmp_b: ?Buffer = null;
        defer if (tmp_b) |b| self.ctx.freeBuffer(b);

        const w_ref = arena.findExtView(w_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(w_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, w_bytes);
            tmp_w = b;
            break :blk b.view(0);
        };
        const s_ref = arena.findExtView(s_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(s_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, s_bytes);
            tmp_s = b;
            break :blk b.view(0);
        };
        const b_ref = arena.findExtView(b_bytes) orelse blk: {
            const b = try self.ctx.allocDeviceBuffer(@max(b_bytes.len, 16));
            errdefer self.ctx.freeBuffer(b);
            try self.ctx.upload(b, 0, b_bytes);
            tmp_b = b;
            break :blk b.view(0);
        };

        const out_buf = try self.ctx.allocDeviceBuffer(align64(@max(qk4_bytes, 64)));
        errdefer self.ctx.freeBuffer(out_buf);

        const total_tiles: u32 = @intCast(kpack.qk4TileCount(n, k));
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(pipe);
        enc.setRef(w_ref, 0);
        enc.setRef(s_ref, 1);
        enc.setRef(b_ref, 2);
        enc.setBuffer(out_buf, 0, 3);
        enc.setU32Pair(@intCast(k), @intCast(n), 4);
        enc.dispatchGroups(kpack.ceilDiv(total_tiles, kpack.PACK_WG_SIZE), 1, 1);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        try arena.buffers.append(arena.a, out_buf);
        arena.total_bytes += out_buf.len;
        self.packed_count += 1;

        // Cap in-RAM .vktf writer staging at 16 GiB so giant models never OOM during first-load cache write.
        const max_cache_writer_bytes: usize = 16 * 1024 * 1024 * 1024;
        if (self.writer_ok and canon_key.len > 0 and canon_key.len < pcache.max_name_len and self.writer_bytes + qk4_bytes <= max_cache_writer_bytes) {
            if (self.writer.addGpuBuffer(self.ctx, canon_key, @intCast(n), @intCast(k), out_buf, 0, qk4_bytes)) {
                self.writer_bytes += qk4_bytes;
            } else |_| {
                self.writer_ok = false;
            }
        }

        return out_buf.view(0);
    }
};

const ExtShard = struct {
    base: usize,
    len: usize,
    buf: Buffer,
};

const WeightArena = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    buffers: std.ArrayList(Buffer) = .empty,
    ext_shards: std.ArrayList(ExtShard) = .empty,
    cur_slab: ?Buffer = null,
    cur_off: usize = 0,
    slab_cap: usize,
    remaining_hint: usize = 0,
    used_ext_host: bool = false,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,

    fn init(a: std.mem.Allocator, ctx: *gpu.Context, total_hint: usize) WeightArena {
        const max_alloc: usize = if (ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(ctx.caps.max_alloc_bytes, @as(u64, std.math.maxInt(usize))))
        else
            64 * 1024 * 1024;
        const half_max = max_alloc / 2;
        const cap = @min(@as(usize, 64 * 1024 * 1024), @max(@as(usize, 16 * 1024 * 1024), half_max));
        return .{
            .a = a,
            .ctx = ctx,
            .slab_cap = cap,
            .remaining_hint = total_hint,
        };
    }

    fn setRemainingHint(self: *WeightArena, rem: usize, has_ext: bool) void {
        self.remaining_hint = rem;
        self.used_ext_host = has_ext;
    }

    fn deinit(self: *WeightArena) void {
        for (self.buffers.items) |b| self.ctx.freeBuffer(b);
        self.buffers.deinit(self.a);
        self.ext_shards.deinit(self.a);
    }

    fn tryImportShards(self: *WeightArena, maps: []const []const u8, allow_non_device_local: bool) bool {
        const align_req: usize = @intCast(@max(self.ctx.caps.min_host_ptr_align, 4096));
        const max_alloc: usize = if (self.ctx.caps.max_alloc_bytes > 0)
            @intCast(@min(self.ctx.caps.max_alloc_bytes, @as(u64, 1024 * 1024 * 1024)))
        else
            1024 * 1024 * 1024;
        const max_chunk = max_alloc & ~(align_req - 1);
        if (max_chunk < align_req) return false;

        var any_ext = false;
        for (maps) |m| {
            var off: usize = 0;
            while (off < m.len) {
                const rem = (m.len - off) & ~(align_req - 1);
                if (rem < align_req) break;
                const chunk = @min(rem, max_chunk);
                const ptr = m.ptr + off;
                if ((@intFromPtr(ptr) % align_req) != 0) break;
                const buf = if (allow_non_device_local)
                    self.ctx.tryAllocBufferNoCopy(ptr, chunk) orelse break
                else
                    self.ctx.tryAllocBufferNoCopyDeviceLocal(ptr, chunk) orelse break;
                self.buffers.append(self.a, buf) catch {
                    self.ctx.freeBuffer(buf);
                    return any_ext;
                };
                self.total_bytes += buf.len;
                self.zero_copy_bytes += buf.len;
                any_ext = true;
                self.ext_shards.append(self.a, .{
                    .base = @intFromPtr(ptr),
                    .len = chunk,
                    .buf = buf,
                }) catch return any_ext;
                off += chunk;
            }
        }
        return any_ext;
    }

    fn findExtView(self: *const WeightArena, bytes: []const u8) ?BufferRef {
        if (bytes.len == 0) return null;
        const p = @intFromPtr(bytes.ptr);
        const end = p + bytes.len;
        for (self.ext_shards.items) |sh| {
            if (p >= sh.base and end <= sh.base + sh.len) {
                return sh.buf.view(p - sh.base);
            }
        }
        return null;
    }

    fn uploadRaw(self: *WeightArena, bytes: []const u8) !BufferRef {
        if (self.findExtView(bytes)) |ref| return ref;
        return self.uploadBytes(bytes);
    }

    fn nextSlabSize(self: *const WeightArena, need: usize) usize {
        if (self.remaining_hint > 0) {
            const with_headroom = align64(self.remaining_hint +| (self.remaining_hint / 16) +| (512 * 1024));
            return @min(self.slab_cap, @max(need, with_headroom));
        }
        const tail_floor: usize = if (self.used_ext_host) 256 * 1024 else 4 * 1024 * 1024;
        return @min(self.slab_cap, @max(need, tail_floor));
    }

    fn uploadBytes(self: *WeightArena, bytes: []const u8) !BufferRef {
        const need = align64(@max(bytes.len, 16));
        if (need > self.slab_cap) {
            const buf = try self.ctx.allocDeviceBuffer(need);
            errdefer self.ctx.freeBuffer(buf);
            if (bytes.len > 0) try self.ctx.upload(buf, 0, bytes);
            try self.buffers.append(self.a, buf);
            self.total_bytes += buf.len;
            self.remaining_hint -|= buf.len;
            return buf.view(0);
        }
        if (self.cur_slab == null or self.cur_off + need > self.cur_slab.?.len) {
            const slab_size = self.nextSlabSize(need);
            const slab = try self.ctx.allocDeviceBuffer(slab_size);
            errdefer self.ctx.freeBuffer(slab);
            try self.buffers.append(self.a, slab);
            self.total_bytes += slab.len;
            self.remaining_hint -|= slab.len;
            self.cur_slab = slab;
            self.cur_off = 0;
        }
        const off = self.cur_off;
        const slab = self.cur_slab.?;
        if (bytes.len > 0) try self.ctx.upload(slab, off, bytes);
        self.cur_off += need;
        return slab.view(off);
    }
};

fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

inline fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn readScalarF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .f32 => t.asSlice(f32)[idx],
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16BitsToF32(t.asSlice(u16)[idx]),
        else => 0.0,
    };
}

fn stToWeightDType(dt: st.DType) ?kops.WeightDType {
    return switch (dt) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        else => null,
    };
}

fn loadNorm(arena: *WeightArena, t: st.Tensor) !NormWeight {
    if (stToWeightDType(t.dtype)) |wdt| {
        return .{ .ref = try arena.uploadRaw(t.bytes), .dtype = wdt };
    }
    return error.UnsupportedDType;
}

fn loadAsF32(arena: *WeightArena, t: st.Tensor) !BufferRef {
    if (t.dtype == .f32) {
        return arena.uploadRaw(t.bytes);
    }
    const n = t.elemCount();
    const tmp = try arena.a.alloc(f32, n);
    defer arena.a.free(tmp);
    for (0..n) |i| tmp[i] = readScalarF32(t, i);
    return arena.uploadBytes(std.mem.sliceAsBytes(tmp));
}

fn loadAsBf16Bytes(a: std.mem.Allocator, t: st.Tensor) !struct { bytes: []const u8, owned: ?[]u8 } {
    if (t.dtype == .bf16) return .{ .bytes = t.bytes, .owned = null };
    const n = t.elemCount();
    const out = try a.alloc(u16, n);
    for (0..n) |i| out[i] = f32ToBf16(readScalarF32(t, i));
    const raw = std.mem.sliceAsBytes(out);
    return .{ .bytes = raw, .owned = @constCast(raw) };
}

fn tensorAsScaleU16Bytes(a: std.mem.Allocator, t: st.Tensor) !struct { bytes: []const u8, owned: ?[]u8, is_bf16: bool } {
    if (t.dtype == .bf16) return .{ .bytes = t.bytes, .owned = null, .is_bf16 = true };
    if (t.dtype == .f16) return .{ .bytes = t.bytes, .owned = null, .is_bf16 = false };
    if (t.dtype == .f32) {
        const n = t.elemCount();
        const out = try a.alloc(u16, n);
        const src = t.asSlice(f32);
        for (0..n) |i| out[i] = f32ToBf16(src[i]);
        const raw = std.mem.sliceAsBytes(out);
        return .{ .bytes = raw, .owned = @constCast(raw), .is_bf16 = true };
    }
    return error.UnsupportedDType;
}

fn loadScaleOrBiasU16(arena: *WeightArena, t: st.Tensor) !struct { ref: BufferRef, is_bf16: bool } {
    const conv = try tensorAsScaleU16Bytes(arena.a, t);
    defer if (conv.owned) |ow| arena.a.free(ow);
    const ref = if (conv.owned != null) try arena.uploadBytes(conv.bytes) else try arena.uploadRaw(conv.bytes);
    return .{ .ref = ref, .is_bf16 = conv.is_bf16 };
}

fn loadEmbed(arena: *WeightArena, ew: st.Tensor, es_opt: ?st.Tensor, eb_opt: ?st.Tensor, vocab: usize, hidden: usize) !EmbedWeight {
    if (es_opt != null and eb_opt != null) {
        const es = es_opt.?;
        const eb = eb_opt.?;
        const groups = es.shape[es.rank - 1];
        const gs = hidden / groups;
        const w_words = ew.bytes.len / (vocab * 4);
        const bits = (w_words * 32) / hidden;

        if ((bits == 4 or bits == 8) and gs == 64 and (es.dtype == .bf16 or es.dtype == .f16)) {
            const is_bf16 = (es.dtype == .bf16);
            const mode: kops.EmbedMode = if (bits == 4)
                (if (is_bf16) .q4_g64_bf16 else .q4_g64_f16)
            else
                (if (is_bf16) .q8_g64_bf16 else .q8_g64_f16);
            return .{
                .codes = try arena.uploadRaw(ew.bytes),
                .scales = try arena.uploadRaw(es.bytes),
                .biases = try arena.uploadRaw(eb.bytes),
                .mode = mode,
            };
        }

        const out = try arena.a.alloc(u16, vocab * hidden);
        defer arena.a.free(out);
        const words = ew.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        const per_word = 32 / bits;
        for (0..vocab) |r| {
            const w_row = words[r * w_words ..][0..w_words];
            for (0..hidden) |col| {
                const wi = col / per_word;
                const sh: u5 = @intCast((col % per_word) * bits);
                const q: f32 = @floatFromInt((w_row[wi] >> sh) & mask);
                const g = col / gs;
                const sc = readScalarF32(es, r * groups + g);
                const bi = readScalarF32(eb, r * groups + g);
                out[r * hidden + col] = f32ToBf16(q * sc + bi);
            }
        }
        return .{
            .codes = try arena.uploadBytes(std.mem.sliceAsBytes(out)),
            .mode = .bf16,
        };
    }

    if (ew.dtype == .bf16) return .{ .codes = try arena.uploadRaw(ew.bytes), .mode = .bf16 };
    if (ew.dtype == .f16) return .{ .codes = try arena.uploadRaw(ew.bytes), .mode = .f16 };
    if (ew.dtype == .f32) {
        const n = ew.elemCount();
        const tmp = try arena.a.alloc(u16, n);
        defer arena.a.free(tmp);
        const src = ew.asSlice(f32);
        for (0..n) |i| tmp[i] = f32ToBf16(src[i]);
        return .{ .codes = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .mode = .bf16 };
    }
    return error.UnsupportedDType;
}

fn tiedLmHeadFromEmbed(embed: EmbedWeight, vocab: usize, hidden: usize) !LinearWeight {
    const n: u32 = @intCast(vocab);
    const k: u32 = @intCast(hidden);
    return switch (embed.mode) {
        .bf16 => .{ .kind = .bf16, .w = embed.codes, .n = n, .k = k },
        .f16 => .{ .kind = .f16, .w = embed.codes, .n = n, .k = k },
        .f32 => error.UnsupportedDType,
        .q4_g64_bf16 => .{ .kind = .q4, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = true },
        .q4_g64_f16 => .{ .kind = .q4, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = false },
        .q8_g64_bf16 => .{ .kind = .q8, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = true, .bits = 8 },
        .q8_g64_f16 => .{ .kind = .q8, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = false, .bits = 8 },
    };
}

fn loadLinearFromTensors(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    const n: u32 = @intCast(expected_n);
    const k: u32 = @intCast(expected_k);

    if (pctx.allow_pack and canon_key.len > 0) {
        if (pctx.findCachedQk4(canon_key, expected_n, expected_k)) |ref| {
            return .{
                .kind = .qk4,
                .w = ref,
                .n = n,
                .k = k,
                .group_size = 64,
                .scale_is_bf16 = false,
                .bits = 4,
            };
        }
    }

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const groups = s.shape[s.rank - 1];
        const gs: u16 = @intCast(expected_k / groups);
        const w_words = w_t.bytes.len / (expected_n * 4);
        const bits = (w_words * 32) / expected_k;

        // Auto-pack 4-bit g64/g128 weights with K % 256 == 0 into 144-byte qk4_256 tiles on GPU.
        if (pctx.allow_pack and bits == 4 and (gs == 64 or gs == 128) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
            const sc = try tensorAsScaleU16Bytes(arena.a, s);
            defer if (sc.owned) |ow| arena.a.free(ow);
            const bi = try tensorAsScaleU16Bytes(arena.a, b);
            defer if (bi.owned) |ow| arena.a.free(ow);
            if (sc.is_bf16 == bi.is_bf16) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon_key, w_t.bytes, sc.bytes, bi.bytes, expected_n, expected_k, gs, sc.is_bf16);
                return .{
                    .kind = .qk4,
                    .w = ref,
                    .n = n,
                    .k = k,
                    .group_size = 64,
                    .scale_is_bf16 = false,
                    .bits = 4,
                };
            }
        }

        if ((bits == 4 or bits == 8) and (gs == 32 or gs == 64 or gs == 128)) {
            const s_up = try loadScaleOrBiasU16(arena, s);
            const b_up = try loadScaleOrBiasU16(arena, b);
            return .{
                .kind = if (bits == 4) .q4 else .q8,
                .w = try arena.uploadRaw(w_t.bytes),
                .scales = s_up.ref,
                .biases = b_up.ref,
                .n = n,
                .k = k,
                .group_size = gs,
                .scale_is_bf16 = s_up.is_bf16,
                .bits = @intCast(bits),
            };
        }

        const out = try arena.a.alloc(u16, expected_n * expected_k);
        defer arena.a.free(out);
        const words = w_t.asSlice(u32);
        const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
        const per_word = 32 / bits;
        for (0..expected_n) |r| {
            const w_row = words[r * w_words ..][0..w_words];
            for (0..expected_k) |col| {
                const wi = col / per_word;
                const sh: u5 = @intCast((col % per_word) * bits);
                const q: f32 = @floatFromInt((w_row[wi] >> sh) & mask);
                const g = col / @as(usize, gs);
                const sc = readScalarF32(s, r * groups + g);
                const bi = readScalarF32(b, r * groups + g);
                out[r * expected_k + col] = f32ToF16Bits(q * sc + bi);
            }
        }
        return .{
            .kind = .f16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out)),
            .n = n,
            .k = k,
        };
    }

    if (w_t.dtype == .f16) return .{ .kind = .f16, .w = try arena.uploadRaw(w_t.bytes), .n = n, .k = k };
    if (w_t.dtype == .bf16) return .{ .kind = .bf16, .w = try arena.uploadRaw(w_t.bytes), .n = n, .k = k };
    if (w_t.dtype == .f32) {
        const elems = w_t.elemCount();
        const tmp = try arena.a.alloc(u16, elems);
        defer arena.a.free(tmp);
        const src = w_t.asSlice(f32);
        for (0..elems) |i| tmp[i] = f32ToF16Bits(src[i]);
        return .{ .kind = .f16, .w = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .n = n, .k = k };
    }
    return error.UnsupportedDType;
}

fn loadLinearLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    mod: []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    var kb: [160]u8 = undefined;
    const canon = std.fmt.bufPrint(&kb, "layers.{d}.{s}", .{ li, mod }) catch return error.NameTooLong;
    if (pctx.findTfq5(canon, expected_n, expected_k)) |tl| return tl;
    if (pctx.findTfq3(canon, expected_n, expected_k)) |tl| return tl;
    if (pctx.allow_pack) {
        if (pctx.findCachedQk4(canon, expected_n, expected_k)) |ref| {
            return .{
                .kind = .qk4,
                .w = ref,
                .n = @intCast(expected_n),
                .k = @intCast(expected_k),
                .group_size = 64,
                .scale_is_bf16 = false,
                .bits = 4,
            };
        }
    }

    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const w_t = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.{s}.weight", .{ prefix, li, mod }) catch return error.NameTooLong);
    const s_opt = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.{s}.scales", .{ prefix, li, mod }) catch return error.NameTooLong);
    const b_opt = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.{s}.biases", .{ prefix, li, mod }) catch return error.NameTooLong);
    return loadLinearFromTensors(arena, pctx, canon, w_t, s_opt, b_opt, expected_n, expected_k);
}

fn loadFullAttnLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !FullAttnWeights {
    var nb: [160]u8 = undefined;
    const l_q_out = c.layerQProjOut(li);
    const l_kv_out = c.layerKvProjOut(li);
    const l_o_k = c.num_heads * c.layerHeadDim(li);

    const q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_proj", l_q_out, c.hidden_size);
    const k_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.k_proj", l_kv_out, c.hidden_size);
    const v_proj: ?LinearWeight = if (c.layer_k_eq_v[li])
        null
    else
        try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.v_proj", l_kv_out, c.hidden_size);

    const o_sub: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.out_proj.weight") != null or pctx.hasTfq3Layer(li, "self_attn.out_proj", c.hidden_size, l_o_k))
        "self_attn.out_proj"
    else
        "self_attn.o_proj";
    const o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, o_sub, c.hidden_size, l_o_k);

    var q_bias: ?NormWeight = null;
    var k_bias: ?NormWeight = null;
    var v_bias: ?NormWeight = null;
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_proj.bias")) |qb| q_bias = try loadNorm(arena, qb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_proj.bias")) |kb| k_bias = try loadNorm(arena, kb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.v_proj.bias")) |vb| v_bias = try loadNorm(arena, vb);

    var q_norm: ?NormWeight = null;
    var k_norm: ?NormWeight = null;
    if (c.has_qk_norm) {
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_norm.weight") orelse getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_layernorm.weight")) |qn| {
            q_norm = try loadNorm(arena, qn);
        }
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_norm.weight") orelse getLayerOpt(ckpt, &nb, prefix, li, "self_attn.k_layernorm.weight")) |kn| {
            k_norm = try loadNorm(arena, kn);
        }
    }

    return .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_bias = q_bias,
        .k_bias = k_bias,
        .v_bias = v_bias,
        .q_norm = q_norm,
        .k_norm = k_norm,
    };
}

fn gatherRowSubset(a: std.mem.Allocator, src_bytes: []const u8, row_bytes: usize, rows: []const usize) ![]u8 {
    const out = try a.alloc(u8, rows.len * row_bytes);
    for (rows, 0..) |r, di| {
        @memcpy(out[di * row_bytes ..][0..row_bytes], src_bytes[r * row_bytes ..][0..row_bytes]);
    }
    return out;
}

fn splitLinearByRows(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    total_n: usize,
    k: usize,
    rows: []const usize,
) !LinearWeight {
    const w_row_bytes = w_t.bytes.len / total_n;
    const w_sub = try gatherRowSubset(arena.a, w_t.bytes, w_row_bytes, rows);
    defer arena.a.free(w_sub);
    var sub_w_t = w_t;
    sub_w_t.bytes = w_sub;
    sub_w_t.shape[0] = rows.len;

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const s_row_bytes = s.bytes.len / total_n;
        const b_row_bytes = b.bytes.len / total_n;
        const s_sub = try gatherRowSubset(arena.a, s.bytes, s_row_bytes, rows);
        defer arena.a.free(s_sub);
        const b_sub = try gatherRowSubset(arena.a, b.bytes, b_row_bytes, rows);
        defer arena.a.free(b_sub);
        var sub_s = s;
        sub_s.bytes = s_sub;
        sub_s.shape[0] = rows.len;
        var sub_b = b;
        sub_b.bytes = b_sub;
        sub_b.shape[0] = rows.len;
        return loadLinearFromTensors(arena, pctx, canon_key, sub_w_t, sub_s, sub_b, rows.len, k);
    }
    return loadLinearFromTensors(arena, pctx, canon_key, sub_w_t, null, null, rows.len, k);
}

fn loadLinearAttnLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !LinearAttnWeights {
    var nb: [160]u8 = undefined;
    const qkv_dim = c.gdnQkvDim();
    const val_dim = c.gdnValDim();
    const nv = c.gdn_v_heads;
    const nk = c.gdn_k_heads;
    const dk = c.gdn_k_dim;
    const dv = c.gdn_v_dim;

    var in_proj_qkv: LinearWeight = undefined;
    var in_proj_z: LinearWeight = undefined;
    var in_proj_a: LinearWeight = undefined;
    var in_proj_b: LinearWeight = undefined;

    const has_split_qkv = (getLayerOpt(ckpt, &nb, prefix, li, "linear_attn.in_proj_qkv.weight") != null) or
        pctx.hasTfq3Layer(li, "linear_attn.in_proj_qkv", qkv_dim, c.hidden_size);

    if (has_split_qkv) {
        in_proj_qkv = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_qkv", qkv_dim, c.hidden_size);
        in_proj_z = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_z", val_dim, c.hidden_size);
        in_proj_a = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_a", nv, c.hidden_size);
        in_proj_b = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.in_proj_b", nv, c.hidden_size);
    } else {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        var kb: [160]u8 = undefined;
        const qkvz_w = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.linear_attn.in_proj_qkvz.weight", .{ prefix, li }) catch return error.NameTooLong);
        const qkvz_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.linear_attn.in_proj_qkvz.scales", .{ prefix, li }) catch return error.NameTooLong);
        const qkvz_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.linear_attn.in_proj_qkvz.biases", .{ prefix, li }) catch return error.NameTooLong);

        const v_per_k = nv / nk;
        const grp_w = 2 * dk + 2 * v_per_k * dv;
        const total_qkvz = qkv_dim + val_dim;

        const qkv_rows = try arena.a.alloc(usize, qkv_dim);
        defer arena.a.free(qkv_rows);
        const z_rows = try arena.a.alloc(usize, val_dim);
        defer arena.a.free(z_rows);

        const k_base_out = nk * dk;
        const v_base_out = 2 * nk * dk;
        for (0..nk) |kh| {
            const g0 = kh * grp_w;
            for (0..dk) |d| {
                qkv_rows[kh * dk + d] = g0 + d;
                qkv_rows[k_base_out + kh * dk + d] = g0 + dk + d;
            }
            for (0..(v_per_k * dv)) |d| {
                qkv_rows[v_base_out + kh * v_per_k * dv + d] = g0 + 2 * dk + d;
                z_rows[kh * v_per_k * dv + d] = g0 + 2 * dk + v_per_k * dv + d;
            }
        }
        in_proj_qkv = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_qkv", .{li}) catch "", qkvz_w, qkvz_s, qkvz_b, total_qkvz, c.hidden_size, qkv_rows);
        in_proj_z = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_z", .{li}) catch "", qkvz_w, qkvz_s, qkvz_b, total_qkvz, c.hidden_size, z_rows);

        const ba_w = try ckpt.get(std.fmt.bufPrint(&b0, "{s}layers.{d}.linear_attn.in_proj_ba.weight", .{ prefix, li }) catch return error.NameTooLong);
        const ba_s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.linear_attn.in_proj_ba.scales", .{ prefix, li }) catch return error.NameTooLong);
        const ba_b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.linear_attn.in_proj_ba.biases", .{ prefix, li }) catch return error.NameTooLong);
        const b_rows = try arena.a.alloc(usize, nv);
        defer arena.a.free(b_rows);
        const a_rows = try arena.a.alloc(usize, nv);
        defer arena.a.free(a_rows);
        for (0..nk) |kh| {
            const g0 = kh * 2 * v_per_k;
            for (0..v_per_k) |vi| {
                b_rows[kh * v_per_k + vi] = g0 + vi;
                a_rows[kh * v_per_k + vi] = g0 + v_per_k + vi;
            }
        }
        in_proj_b = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_b", .{li}) catch "", ba_w, ba_s, ba_b, 2 * nv, c.hidden_size, b_rows);
        in_proj_a = try splitLinearByRows(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.linear_attn.in_proj_a", .{li}) catch "", ba_w, ba_s, ba_b, 2 * nv, c.hidden_size, a_rows);
    }

    const out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "linear_attn.out_proj", c.hidden_size, val_dim);
    const cw = try getLayer(ckpt, &nb, prefix, li, "linear_attn.conv1d.weight");
    const al = try getLayer(ckpt, &nb, prefix, li, "linear_attn.A_log");
    const dtb = try getLayer(ckpt, &nb, prefix, li, "linear_attn.dt_bias");
    const gn = try getLayer(ckpt, &nb, prefix, li, "linear_attn.norm.weight");

    return .{
        .in_proj_qkv = in_proj_qkv,
        .in_proj_z = in_proj_z,
        .in_proj_a = in_proj_a,
        .in_proj_b = in_proj_b,
        .out_proj = out_proj,
        .conv_weight = try loadNorm(arena, cw),
        .a_log = try loadAsF32(arena, al),
        .dt_bias = try loadNorm(arena, dtb),
        .gdn_norm = try loadNorm(arena, gn),
    };
}

fn loadShortConvLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !ShortConvLayerWeights {
    var nb: [160]u8 = undefined;
    var out = ShortConvLayerWeights{};
    out.in_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "conv.in_proj", 3 * c.hidden_size, c.hidden_size);
    out.out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "conv.out_proj", c.hidden_size, c.hidden_size);

    const cw = try getLayer(ckpt, &nb, prefix, li, "conv.conv.weight");
    if (cw.shape[0] == c.conv_l_cache and cw.shape[cw.rank - 1] == c.hidden_size and c.conv_l_cache != c.hidden_size) {
        const tmp = try arena.a.alloc(u16, c.hidden_size * c.conv_l_cache);
        defer arena.a.free(tmp);
        for (0..c.hidden_size) |ch| {
            for (0..c.conv_l_cache) |k| {
                tmp[ch * c.conv_l_cache + k] = f32ToBf16(readScalarF32(cw, k * c.hidden_size + ch));
            }
        }
        out.conv_weight = .{ .ref = try arena.uploadBytes(std.mem.sliceAsBytes(tmp)), .dtype = .bf16 };
    } else {
        out.conv_weight = try loadNorm(arena, cw);
    }

    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.in_proj.bias")) |ib| out.in_bias = try loadNorm(arena, ib);
    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.conv.bias")) |cb| out.conv_bias = try loadNorm(arena, cb);
    if (getLayerOpt(ckpt, &nb, prefix, li, "conv.out_proj.bias")) |ob| out.out_bias = try loadNorm(arena, ob);
    return out;
}

inline fn dequantAffineElem(w_u32: []align(1) const u32, s: st.Tensor, b: st.Tensor, row_idx: usize, col: usize, k: usize, bits: usize, gs: usize) f32 {
    const words_per_row = (k * bits) / 32;
    const bit_off = col * bits;
    const wi = row_idx * words_per_row + (bit_off >> 5);
    const rem: u5 = @intCast(bit_off & 31);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    var code: u32 = (w_u32[wi] >> rem) & mask;
    if (@as(usize, rem) + bits > 32) {
        const hi_shift: u5 = @intCast(32 - @as(usize, rem));
        code |= (w_u32[wi + 1] << hi_shift) & mask;
    }
    const groups = k / gs;
    const sb_idx = row_idx * groups + (col / gs);
    return @as(f32, @floatFromInt(code)) * readScalarF32(s, sb_idx) + readScalarF32(b, sb_idx);
}

fn assembleMlaKvBFromMlx(arena: *WeightArena, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !LinearWeight {
    var nb: [160]u8 = undefined;
    const eq_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.embed_q.weight");
    const eq_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.scales");
    const eq_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.embed_q.biases");
    const uo_w = try getLayer(ckpt, &nb, prefix, li, "self_attn.unembed_out.weight");
    const uo_s = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.scales");
    const uo_b = getLayerOpt(ckpt, &nb, prefix, li, "self_attn.unembed_out.biases");

    const nh = c.num_heads;
    const kv_lora = c.kv_lora_rank;
    const qk_nope = c.qk_nope_head_dim;
    const v_dim = c.v_head_dim;
    const head_rows = qk_nope + v_dim;
    const kv_b_out = nh * head_rows;

    const dst = try arena.a.alloc(u16, kv_b_out * kv_lora);
    defer arena.a.free(dst);

    if (eq_s != null and eq_b != null) {
        const eq_u32 = eq_w.asSlice(u32);
        const eq_groups = eq_s.?.shape[eq_s.?.rank - 1];
        const eq_gs = qk_nope / eq_groups;
        const eq_words = eq_w.bytes.len / (nh * kv_lora * 4);
        const eq_bits = (eq_words * 32) / qk_nope;
        for (0..nh) |h| {
            for (0..kv_lora) |r| {
                const row_idx = h * kv_lora + r;
                for (0..qk_nope) |col| {
                    const val = dequantAffineElem(eq_u32, eq_s.?, eq_b.?, row_idx, col, qk_nope, eq_bits, eq_gs);
                    dst[(h * head_rows + col) * kv_lora + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        for (0..nh) |h| {
            for (0..kv_lora) |r| {
                const base = (h * kv_lora + r) * qk_nope;
                for (0..qk_nope) |col| {
                    dst[(h * head_rows + col) * kv_lora + r] = f32ToBf16(readScalarF32(eq_w, base + col));
                }
            }
        }
    }

    if (uo_s != null and uo_b != null) {
        const uo_u32 = uo_w.asSlice(u32);
        const uo_groups = uo_s.?.shape[uo_s.?.rank - 1];
        const uo_gs = kv_lora / uo_groups;
        const uo_words = uo_w.bytes.len / (nh * v_dim * 4);
        const uo_bits = (uo_words * 32) / kv_lora;
        for (0..nh) |h| {
            for (0..v_dim) |v| {
                const row_idx = h * v_dim + v;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    const val = dequantAffineElem(uo_u32, uo_s.?, uo_b.?, row_idx, r, kv_lora, uo_bits, uo_gs);
                    dst[dst_row + r] = f32ToBf16(val);
                }
            }
        }
    } else {
        for (0..nh) |h| {
            for (0..v_dim) |v| {
                const base = (h * v_dim + v) * kv_lora;
                const dst_row = (h * head_rows + qk_nope + v) * kv_lora;
                for (0..kv_lora) |r| {
                    dst[dst_row + r] = f32ToBf16(readScalarF32(uo_w, base + r));
                }
            }
        }
    }

    return .{
        .kind = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(dst)),
        .n = @intCast(kv_b_out),
        .k = @intCast(kv_lora),
    };
}

fn loadMlaLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !MlaLayerWeights {
    var nb: [160]u8 = undefined;
    const q_out = c.num_heads * c.mlaQHeadDim();
    const kv_a_out = c.mlaKvAOut();
    const kv_b_out = c.mlaKvBOut();
    const o_k = c.num_heads * c.v_head_dim;

    var out = MlaLayerWeights{ .has_q_lora = c.q_lora_rank > 0 };
    if (c.q_lora_rank > 0) {
        out.q_a_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_a_proj", c.q_lora_rank, c.hidden_size);
        out.q_a_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "self_attn.q_a_layernorm.weight"));
        out.q_b_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_b_proj", q_out, c.q_lora_rank);
        if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.q_a_proj.bias")) |qab| out.q_a_bias = try loadNorm(arena, qab);
    } else {
        out.q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.q_proj", q_out, c.hidden_size);
    }

    out.kv_a_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.kv_a_proj_with_mqa", kv_a_out, c.hidden_size);
    out.kv_a_norm = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "self_attn.kv_a_layernorm.weight"));
    if (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.kv_a_proj_with_mqa.bias")) |kvab| out.kv_a_bias = try loadNorm(arena, kvab);

    const has_kv_b = (getLayerOpt(ckpt, &nb, prefix, li, "self_attn.kv_b_proj.weight") != null) or
        pctx.hasTfq3Layer(li, "self_attn.kv_b_proj", kv_b_out, c.kv_lora_rank);
    if (has_kv_b) {
        out.kv_b_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.kv_b_proj", kv_b_out, c.kv_lora_rank);
    } else {
        out.kv_b_proj = try assembleMlaKvBFromMlx(arena, ckpt, prefix, li, c);
    }

    out.o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "self_attn.o_proj", c.hidden_size, o_k);
    return out;
}

fn loadStacked3DExpert(
    arena: *WeightArena,
    pctx: *PackContext,
    canon_key: []const u8,
    w_t: st.Tensor,
    s_opt: ?st.Tensor,
    b_opt: ?st.Tensor,
    n_experts: usize,
    n: usize,
    k: usize,
) !StackedExpertWeight {
    const total_n = n_experts * n;
    if (pctx.allow_pack and canon_key.len > 0) {
        if (pctx.findCachedQk4(canon_key, total_n, k)) |ref| {
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }
    }

    if (s_opt != null and b_opt != null) {
        const s = s_opt.?;
        const b = b_opt.?;
        const groups = s.shape[s.rank - 1];
        const gs: u16 = @intCast(k / groups);
        const words_per_row = w_t.bytes.len / (total_n * 4);
        const bits = (words_per_row * 32) / k;

        if (pctx.allow_pack and bits == 4 and (gs == 64 or gs == 128) and (k % kpack.QK4_TILE_ELEMS) == 0) {
            const sc = try tensorAsScaleU16Bytes(arena.a, s);
            defer if (sc.owned) |ow| arena.a.free(ow);
            const bi = try tensorAsScaleU16Bytes(arena.a, b);
            defer if (bi.owned) |ow| arena.a.free(ow);
            if (sc.is_bf16 == bi.is_bf16) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon_key, w_t.bytes, sc.bytes, bi.bytes, total_n, k, gs, sc.is_bf16);
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }
        }

        if (bits == 4 and (gs == 32 or gs == 64 or gs == 128)) {
            const s_up = try loadScaleOrBiasU16(arena, s);
            const b_up = try loadScaleOrBiasU16(arena, b);
            return .{
                .storage = .q4,
                .w = try arena.uploadRaw(w_t.bytes),
                .scales = s_up.ref,
                .biases = b_up.ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = gs,
                .scale_is_bf16 = s_up.is_bf16,
            };
        }

        // Dequantize unusual bit widths into stacked BF16 for kernels_moe.buildMoeGemvBf16.
        const out_bf = try arena.a.alloc(u16, total_n * k);
        defer arena.a.free(out_bf);
        const w_u32 = w_t.asSlice(u32);
        for (0..total_n) |r| {
            for (0..k) |col| {
                out_bf[r * k + col] = f32ToBf16(dequantAffineElem(w_u32, s, b, r, col, k, bits, gs));
            }
        }
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(n),
            .k = @intCast(k),
        };
    }

    const bf = try loadAsBf16Bytes(arena.a, w_t);
    defer if (bf.owned) |ow| arena.a.free(ow);
    const ref = if (bf.owned != null) try arena.uploadBytes(bf.bytes) else try arena.uploadRaw(bf.bytes);
    return .{
        .storage = .bf16,
        .w = ref,
        .n_experts = @intCast(n_experts),
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

fn loadPerExpertStacked(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    moe_pfx: []const u8,
    proj_name: []const u8,
    n_experts: usize,
    n: usize,
    k: usize,
) !StackedExpertWeight {
    var kb: [160]u8 = undefined;
    const canon = std.fmt.bufPrint(&kb, "layers.{d}.{s}experts.{s}", .{ li, moe_pfx, proj_name }) catch return error.NameTooLong;
    const total_n = n_experts * n;
    if (pctx.allow_pack) {
        if (pctx.findCachedQk4(canon, total_n, k)) |ref| {
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }
    }

    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    const e0_w = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.weight", .{ moe_pfx, proj_name }) catch return error.NameTooLong);
    const e0_s = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.scales", .{ moe_pfx, proj_name }) catch return error.NameTooLong);
    const e0_b = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.0.{s}.biases", .{ moe_pfx, proj_name }) catch return error.NameTooLong);

    if (e0_s != null and e0_b != null) {
        const s0 = e0_s.?;
        const groups = s0.shape[s0.rank - 1];
        const gs: u16 = @intCast(k / groups);
        const words_per_row = e0_w.bytes.len / (n * 4);
        const bits = (words_per_row * 32) / k;

        if (bits == 4 and (gs == 32 or gs == 64 or gs == 128)) {
            const w_esize = e0_w.bytes.len;
            const s_ecount = n * groups;
            const is_bf16 = (s0.dtype != .f16);

            const all_w = try arena.a.alloc(u8, n_experts * w_esize);
            defer arena.a.free(all_w);
            const all_s = try arena.a.alloc(u16, n_experts * s_ecount);
            defer arena.a.free(all_s);
            const all_b = try arena.a.alloc(u16, n_experts * s_ecount);
            defer arena.a.free(all_b);

            for (0..n_experts) |e| {
                const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                const es = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                const eb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
                @memcpy(all_w[e * w_esize ..][0..w_esize], ew.bytes);
                const sc = try tensorAsScaleU16Bytes(arena.a, es);
                defer if (sc.owned) |ow| arena.a.free(ow);
                const bi = try tensorAsScaleU16Bytes(arena.a, eb);
                defer if (bi.owned) |ow| arena.a.free(ow);
                @memcpy(std.mem.sliceAsBytes(all_s[e * s_ecount ..][0..s_ecount]), sc.bytes);
                @memcpy(std.mem.sliceAsBytes(all_b[e * s_ecount ..][0..s_ecount]), bi.bytes);
            }

            if (pctx.allow_pack and (gs == 64 or gs == 128) and (k % kpack.QK4_TILE_ELEMS) == 0) {
                const ref = try pctx.packQ4BytesToQk4(arena, canon, all_w, std.mem.sliceAsBytes(all_s), std.mem.sliceAsBytes(all_b), total_n, k, gs, is_bf16);
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(n),
                    .k = @intCast(k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }

            return .{
                .storage = .q4,
                .w = try arena.uploadBytes(all_w),
                .scales = try arena.uploadBytes(std.mem.sliceAsBytes(all_s)),
                .biases = try arena.uploadBytes(std.mem.sliceAsBytes(all_b)),
                .n_experts = @intCast(n_experts),
                .n = @intCast(n),
                .k = @intCast(k),
                .group_size = gs,
                .scale_is_bf16 = is_bf16,
            };
        }

        const out_bf = try arena.a.alloc(u16, total_n * k);
        defer arena.a.free(out_bf);
        for (0..n_experts) |e| {
            const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const es = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.scales", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const eb = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.biases", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
            const w_u32 = ew.asSlice(u32);
            for (0..n) |r| {
                for (0..k) |col| {
                    out_bf[(e * n + r) * k + col] = f32ToBf16(dequantAffineElem(w_u32, es, eb, r, col, k, bits, gs));
                }
            }
        }
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(n),
            .k = @intCast(k),
        };
    }

    const out_bf = try arena.a.alloc(u16, total_n * k);
    defer arena.a.free(out_bf);
    for (0..n_experts) |e| {
        const ew = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}experts.{d}.{s}.weight", .{ moe_pfx, e, proj_name }) catch return error.NameTooLong);
        const bf = try loadAsBf16Bytes(arena.a, ew);
        defer if (bf.owned) |ow| arena.a.free(ow);
        @memcpy(std.mem.sliceAsBytes(out_bf[e * n * k ..][0 .. n * k]), bf.bytes);
    }
    return .{
        .storage = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(out_bf)),
        .n_experts = @intCast(n_experts),
        .n = @intCast(n),
        .k = @intCast(k),
    };
}

fn loadSwigluMoeLayer(arena: *WeightArena, pctx: *PackContext, ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, c: ModelConfig) !MoeWeights {
    var nb: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const n_exp = c.n_routed_experts;
    const h = c.hidden_size;
    const inter = c.moe_intermediate_size;

    const moe_pfx: []const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.gate.weight") != null)
        "block_sparse_moe."
    else if (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.gate.weight") != null)
        "feed_forward."
    else
        "mlp.";

    const gate_mod = if (getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}router.weight", .{moe_pfx}) catch return error.NameTooLong) != null)
        std.fmt.bufPrint(&kb, "{s}router", .{moe_pfx}) catch return error.NameTooLong
    else
        std.fmt.bufPrint(&kb, "{s}gate", .{moe_pfx}) catch return error.NameTooLong;

    var out = MoeWeights{
        .gate_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, gate_mod, n_exp, h),
        .is_relu2 = false,
    };

    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.gate.e_score_correction_bias") orelse
        getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.expert_bias")) |bt|
    {
        out.gate_bias = .{ .ref = try loadAsF32(arena, bt), .dtype = .f32 };
    }

    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert_gate.weight") != null) {
        out.shared_gate_vec = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mlp.shared_expert_gate", 1, h);
    }

    const sh_mod: ?[]const u8 = if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_expert.gate_proj.weight") != null)
        "mlp.shared_expert"
    else if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.shared_experts.gate_proj.weight") != null)
        "mlp.shared_experts"
    else
        null;

    if (sh_mod) |sm| {
        var sh_inter = c.moe_shared_intermediate_size;
        if (sh_inter == 0) {
            const g_peek = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}.gate_proj.weight", .{sm}) catch return error.NameTooLong);
            sh_inter = g_peek.shape[0];
        }
        out.has_shared = true;
        out.shared_gate = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.gate_proj", .{sm}) catch return error.NameTooLong, sh_inter, h);
        out.shared_up = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.up_proj", .{sm}) catch return error.NameTooLong, sh_inter, h);
        out.shared_down = try loadLinearLayer(arena, pctx, ckpt, prefix, li, std.fmt.bufPrint(&b1, "{s}.down_proj", .{sm}) catch return error.NameTooLong, h, sh_inter);
    }

    // Layout A: stacked 3D switch_mlp.{gate_proj,up_proj,down_proj}.
    const sw_g_key = std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.weight", .{moe_pfx}) catch return error.NameTooLong;
    if (getLayerOpt(ckpt, &nb, prefix, li, sw_g_key)) |sw_gw| {
        const sw_gs = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_gb = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.gate_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_uw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_us = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ub = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.up_proj.biases", .{moe_pfx}) catch return error.NameTooLong);
        const sw_dw = try getLayer(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.weight", .{moe_pfx}) catch return error.NameTooLong);
        const sw_ds = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.scales", .{moe_pfx}) catch return error.NameTooLong);
        const sw_db = getLayerOpt(ckpt, &nb, prefix, li, std.fmt.bufPrint(&b1, "{s}switch_mlp.down_proj.biases", .{moe_pfx}) catch return error.NameTooLong);

        out.fc1_or_gate = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.gate_proj", .{ li, moe_pfx }) catch "", sw_gw, sw_gs, sw_gb, n_exp, inter, h);
        out.up = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.up_proj", .{ li, moe_pfx }) catch "", sw_uw, sw_us, sw_ub, n_exp, inter, h);
        out.down = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.{s}switch_mlp.down_proj", .{ li, moe_pfx }) catch "", sw_dw, sw_ds, sw_db, n_exp, h, inter);
        return out;
    }

    // Layout B: HuggingFace fused 3D mlp.experts.gate_up_proj [E, 2*I, H] + mlp.experts.down_proj [E, H, I].
    if (getLayerOpt(ckpt, &nb, prefix, li, "mlp.experts.gate_up_proj")) |gu_3d| {
        const dn_3d = try getLayer(ckpt, &nb, prefix, li, "mlp.experts.down_proj");
        const elem_b: usize = if (gu_3d.dtype == .f32) 4 else 2;
        const single_src = inter * h * elem_b;
        const g_bf = try arena.a.alloc(u16, n_exp * inter * h);
        defer arena.a.free(g_bf);
        const u_bf = try arena.a.alloc(u16, n_exp * inter * h);
        defer arena.a.free(u_bf);
        for (0..n_exp) |e| {
            var gt = gu_3d;
            gt.bytes = gu_3d.bytes[e * 2 * single_src ..][0..single_src];
            gt.shape = .{ inter, h, 0, 0, 0, 0 };
            gt.rank = 2;
            const g_conv = try loadAsBf16Bytes(arena.a, gt);
            defer if (g_conv.owned) |ow| arena.a.free(ow);
            @memcpy(std.mem.sliceAsBytes(g_bf[e * inter * h ..][0 .. inter * h]), g_conv.bytes);

            var ut = gu_3d;
            ut.bytes = gu_3d.bytes[(e * 2 + 1) * single_src ..][0..single_src];
            ut.shape = .{ inter, h, 0, 0, 0, 0 };
            ut.rank = 2;
            const u_conv = try loadAsBf16Bytes(arena.a, ut);
            defer if (u_conv.owned) |ow| arena.a.free(ow);
            @memcpy(std.mem.sliceAsBytes(u_bf[e * inter * h ..][0 .. inter * h]), u_conv.bytes);
        }
        out.fc1_or_gate = .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(g_bf)),
            .n_experts = @intCast(n_exp),
            .n = @intCast(inter),
            .k = @intCast(h),
        };
        out.up = .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(u_bf)),
            .n_experts = @intCast(n_exp),
            .n = @intCast(inter),
            .k = @intCast(h),
        };
        out.down = try loadStacked3DExpert(arena, pctx, "", dn_3d, null, null, n_exp, h, inter);
        return out;
    }

    // Layout C: per-expert tensors (experts.{e}.{gate_proj|w1, up_proj|w3, down_proj|w2}).
    const is_mixtral = (getLayerOpt(ckpt, &nb, prefix, li, "block_sparse_moe.experts.0.w1.weight") != null) or
        (getLayerOpt(ckpt, &nb, prefix, li, "feed_forward.experts.0.w1.weight") != null);
    const g_name: []const u8 = if (is_mixtral) "w1" else "gate_proj";
    const u_name: []const u8 = if (is_mixtral) "w3" else "up_proj";
    const d_name: []const u8 = if (is_mixtral) "w2" else "down_proj";

    out.fc1_or_gate = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, g_name, n_exp, inter, h);
    out.up = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, u_name, n_exp, inter, h);
    out.down = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, moe_pfx, d_name, n_exp, h, inter);
    return out;
}

fn loadNemotronH(
    arena: *WeightArena,
    pctx: *PackContext,
    ckpt: *const st.Checkpoint,
    c: ModelConfig,
    layers: []LayerWeights,
) !struct { embed: EmbedWeight, final_norm: NormWeight, lm_head: LinearWeight } {
    const prefix = "backbone.";
    const ew = try ckpt.get("backbone.embeddings.weight");
    const es_opt = ckpt.getOptional("backbone.embeddings.scales");
    const eb_opt = ckpt.getOptional("backbone.embeddings.biases");
    const embed = try loadEmbed(arena, ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);

    const lm_head = if (pctx.findTfq5("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else if (pctx.findTfq3("lm_head", c.vocab_size, c.hidden_size)) |th|
        th
    else blk: {
        const tied = c.tie_word_embeddings or (ckpt.getOptional("lm_head.weight") == null);
        if (tied) {
            if (pctx.allow_pack and es_opt != null and eb_opt != null and (c.hidden_size % kpack.QK4_TILE_ELEMS) == 0) {
                break :blk try loadLinearFromTensors(arena, pctx, "lm_head", ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);
            }
            break :blk try tiedLmHeadFromEmbed(embed, c.vocab_size, c.hidden_size);
        }
        const hw = try ckpt.get("lm_head.weight");
        const hs = ckpt.getOptional("lm_head.scales");
        const hb = ckpt.getOptional("lm_head.biases");
        break :blk try loadLinearFromTensors(arena, pctx, "lm_head", hw, hs, hb, c.vocab_size, c.hidden_size);
    };

    const final_norm = try loadNorm(arena, try ckpt.get("backbone.norm_f.weight"));
    const mamba_in_n = c.mambaInProjOut();
    const mamba_inter = c.mambaInterDim();
    const attn_o_k = c.num_heads * c.head_dim;

    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        const kind = c.layer_kinds[li];
        layers[li].kind = kind;
        layers[li].is_moe = (kind == .moe);
        const nw = try getLayer(ckpt, &nb, prefix, li, "norm.weight");
        layers[li].input_norm = try loadNorm(arena, nw);
        layers[li].post_attn_norm = layers[li].input_norm;

        switch (kind) {
            .mamba => {
                var m = MambaLayerWeights{};
                m.in_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.in_proj", mamba_in_n, c.hidden_size);
                m.out_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.out_proj", c.hidden_size, mamba_inter);
                m.conv_weight = try loadNorm(arena, try getLayer(ckpt, &nb, prefix, li, "mixer.conv1d.weight"));
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.conv1d.bias")) |cb| m.conv_bias = try loadNorm(arena, cb);
                m.a_log = try loadAsF32(arena, try getLayer(ckpt, &nb, prefix, li, "mixer.A_log"));
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.dt_bias")) |dtb| m.dt_bias = try loadNorm(arena, dtb);
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.D")) |dsk| m.d_skip = try loadNorm(arena, dsk);
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.norm.weight")) |mn| m.mamba_norm = try loadNorm(arena, mn);
                layers[li].mamba = m;
            },
            .moe => {
                var mw = MoeWeights{
                    .gate_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.gate", c.n_routed_experts, c.hidden_size),
                    .is_relu2 = true,
                };
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.gate.e_score_correction_bias")) |gb| {
                    mw.gate_bias = .{ .ref = try loadAsF32(arena, gb), .dtype = .f32 };
                }
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.shared_experts.up_proj.weight") != null or
                    pctx.hasTfq3Layer(li, "mixer.shared_experts.up_proj", c.moe_shared_intermediate_size, c.hidden_size))
                {
                    mw.has_shared = true;
                    mw.shared_up = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.shared_experts.up_proj", c.moe_shared_intermediate_size, c.hidden_size);
                    mw.shared_down = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.shared_experts.down_proj", c.hidden_size, c.moe_shared_intermediate_size);
                }
                if (getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.weight")) |fc1_w| {
                    const fc1_s = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.scales");
                    const fc1_b = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc1.biases");
                    const fc2_w = try getLayer(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.weight");
                    const fc2_s = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.scales");
                    const fc2_b = getLayerOpt(ckpt, &nb, prefix, li, "mixer.switch_mlp.fc2.biases");
                    mw.fc1_or_gate = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.mixer.switch_mlp.fc1", .{li}) catch "", fc1_w, fc1_s, fc1_b, c.n_routed_experts, c.moe_intermediate_size, c.hidden_size);
                    mw.down = try loadStacked3DExpert(arena, pctx, std.fmt.bufPrint(&kb, "layers.{d}.mixer.switch_mlp.fc2", .{li}) catch "", fc2_w, fc2_s, fc2_b, c.n_routed_experts, c.hidden_size, c.moe_intermediate_size);
                } else {
                    mw.fc1_or_gate = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, "mixer.", "up_proj", c.n_routed_experts, c.moe_intermediate_size, c.hidden_size);
                    mw.down = try loadPerExpertStacked(arena, pctx, ckpt, prefix, li, "mixer.", "down_proj", c.n_routed_experts, c.hidden_size, c.moe_intermediate_size);
                }
                layers[li].moe = mw;
            },
            .full => {
                layers[li].full = .{
                    .q_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.q_proj", c.qProjOut(), c.hidden_size),
                    .k_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.k_proj", c.kvProjOut(), c.hidden_size),
                    .v_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.v_proj", c.kvProjOut(), c.hidden_size),
                    .o_proj = try loadLinearLayer(arena, pctx, ckpt, prefix, li, "mixer.o_proj", c.hidden_size, attn_o_k),
                };
            },
            else => return error.UnsupportedLayerKind,
        }
    }

    return .{ .embed = embed, .final_norm = final_norm, .lm_head = lm_head };
}

fn loadErgoResidual(
    arena: *WeightArena,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    suffix: []const u8,
) !ergo.ErgoResidualCoeffs {
    var nb: [160]u8 = undefined;
    const t = try getLayer(ckpt, &nb, prefix, li, suffix);
    const n = t.elemCount();
    const s_f32 = try arena.a.alloc(f32, n);
    defer arena.a.free(s_f32);
    for (0..n) |i| s_f32[i] = readScalarF32(t, i);
    const ab = try ergo.precomputeResidualAlphaBeta(arena.a, s_f32);
    defer ab.deinit(arena.a);
    return .{
        .alpha = try arena.uploadBytes(std.mem.sliceAsBytes(ab.alpha)),
        .beta = try arena.uploadBytes(std.mem.sliceAsBytes(ab.beta)),
    };
}

fn loadErgoLinear(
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

fn loadErgoStacked3dTransposed(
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

fn loadErgo(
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
        .{ .codes = try arena.uploadRaw(ew.bytes), .mode = .f32 }
    else
        try loadEmbed(arena, ew, es_opt, eb_opt, c.vocab_size, c.hidden_size);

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

fn loadGgufNorm(arena: *WeightArena, gf: *gguf.GgufFile, name: []const u8) !NormWeight {
    const t = gf.getTensor(name) orelse return error.MissingTensor;
    const vals = try gf.readTensorAsF32(arena.a, t);
    defer arena.a.free(vals);
    const ref = try arena.uploadBytes(std.mem.sliceAsBytes(vals));
    return .{ .ref = ref, .dtype = .f32 };
}

fn loadGgufLinear(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    canon_key: []const u8,
    gguf_name: []const u8,
    expected_n: usize,
    expected_k: usize,
) !LinearWeight {
    const t = gf.getTensor(gguf_name) orelse return error.MissingTensor;
    if (t.dims[0] != expected_k or t.rowCount() != expected_n) return error.ShapeMismatch;

    const n: u32 = @intCast(expected_n);
    const k: u32 = @intCast(expected_k);
    if (pctx.allow_pack and isQuantizedGgmlType(t.ggml_type) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
        if (canon_key.len > 0) {
            if (pctx.findCachedQk4(canon_key, expected_n, expected_k)) |ref| {
                return .{
                    .kind = .qk4,
                    .w = ref,
                    .n = n,
                    .k = k,
                    .group_size = 64,
                    .scale_is_bf16 = false,
                    .bits = 4,
                };
            }
        }
        const buf = try arena.a.alloc(u8, gguf.qk4_256ByteSize(expected_n, expected_k));
        defer arena.a.free(buf);
        try gf.packTensorToQk4_256(arena.a, t, buf);
        const ref = try arena.uploadBytes(buf);
        pctx.packed_count += 1;
        pctx.recordCacheBytes(canon_key, expected_n, expected_k, buf);
        return .{
            .kind = .qk4,
            .w = ref,
            .n = n,
            .k = k,
            .group_size = 64,
            .scale_is_bf16 = false,
            .bits = 4,
        };
    }

    const f16_vals = try gf.readTensorAsF16(arena.a, t);
    defer arena.a.free(f16_vals);
    const ref = try arena.uploadBytes(std.mem.sliceAsBytes(f16_vals));
    return .{
        .kind = .f16,
        .w = ref,
        .n = n,
        .k = k,
    };
}

fn loadGgufFullAttnLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    li: usize,
    c: ModelConfig,
) !FullAttnWeights {
    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const l_q_out = c.layerQProjOut(li);
    const l_kv_out = c.layerKvProjOut(li);
    const l_o_k = c.num_heads * c.layerHeadDim(li);

    const q_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.q_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_q.weight", .{li}) catch return error.NameTooLong,
        l_q_out,
        c.hidden_size,
    );
    const k_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.k_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_k.weight", .{li}) catch return error.NameTooLong,
        l_kv_out,
        c.hidden_size,
    );
    const v_proj: ?LinearWeight = if (c.layer_k_eq_v[li])
        null
    else
        try loadGgufLinear(
            arena,
            pctx,
            gf,
            std.fmt.bufPrint(&kb, "layers.{d}.self_attn.v_proj", .{li}) catch return error.NameTooLong,
            std.fmt.bufPrint(&nb, "blk.{d}.attn_v.weight", .{li}) catch return error.NameTooLong,
            l_kv_out,
            c.hidden_size,
        );
    const o_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.self_attn.o_proj", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.attn_output.weight", .{li}) catch return error.NameTooLong,
        c.hidden_size,
        l_o_k,
    );

    var q_bias: ?NormWeight = null;
    var k_bias: ?NormWeight = null;
    var v_bias: ?NormWeight = null;
    const qb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_q.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(qb_name) != null) q_bias = try loadGgufNorm(arena, gf, qb_name);
    const kb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_k.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(kb_name) != null) k_bias = try loadGgufNorm(arena, gf, kb_name);
    const vb_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_v.bias", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(vb_name) != null) v_bias = try loadGgufNorm(arena, gf, vb_name);

    var q_norm: ?NormWeight = null;
    var k_norm: ?NormWeight = null;
    const qn_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_q_norm.weight", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(qn_name) != null) q_norm = try loadGgufNorm(arena, gf, qn_name);
    const kn_name = std.fmt.bufPrint(&nb, "blk.{d}.attn_k_norm.weight", .{li}) catch return error.NameTooLong;
    if (gf.getTensor(kn_name) != null) k_norm = try loadGgufNorm(arena, gf, kn_name);

    return .{
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .o_proj = o_proj,
        .q_bias = q_bias,
        .k_bias = k_bias,
        .v_bias = v_bias,
        .q_norm = q_norm,
        .k_norm = k_norm,
    };
}

fn loadGgufStackedExpert(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    canon_key: []const u8,
    li: usize,
    exp_kind: []const u8,
    n_experts: usize,
    expected_n: usize,
    expected_k: usize,
) !StackedExpertWeight {
    if (n_experts == 0) return error.ShapeMismatch;
    const total_n = n_experts * expected_n;
    var nb: [160]u8 = undefined;
    const stacked_name = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}_exps.weight", .{ li, exp_kind }) catch return error.NameTooLong;

    if (gf.getTensor(stacked_name)) |t| {
        if (t.dims[0] != expected_k or t.rowCount() != total_n) return error.ShapeMismatch;
        if (pctx.allow_pack and isQuantizedGgmlType(t.ggml_type) and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
            if (canon_key.len > 0) {
                if (pctx.findCachedQk4(canon_key, total_n, expected_k)) |ref| {
                    return .{
                        .storage = .qk4,
                        .w = ref,
                        .n_experts = @intCast(n_experts),
                        .n = @intCast(expected_n),
                        .k = @intCast(expected_k),
                        .group_size = 64,
                        .scale_is_bf16 = false,
                    };
                }
            }
            const buf = try arena.a.alloc(u8, gguf.qk4_256ByteSize(total_n, expected_k));
            defer arena.a.free(buf);
            try gf.packTensorToQk4_256(arena.a, t, buf);
            const ref = try arena.uploadBytes(buf);
            pctx.packed_count += 1;
            pctx.recordCacheBytes(canon_key, total_n, expected_k, buf);
            return .{
                .storage = .qk4,
                .w = ref,
                .n_experts = @intCast(n_experts),
                .n = @intCast(expected_n),
                .k = @intCast(expected_k),
                .group_size = 64,
                .scale_is_bf16 = false,
            };
        }

        const f32_vals = try gf.readTensorAsF32(arena.a, t);
        defer arena.a.free(f32_vals);
        const bf16_vals = try arena.a.alloc(u16, f32_vals.len);
        defer arena.a.free(bf16_vals);
        for (f32_vals, 0..) |v, i| bf16_vals[i] = f32ToBf16(v);
        return .{
            .storage = .bf16,
            .w = try arena.uploadBytes(std.mem.sliceAsBytes(bf16_vals)),
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
        };
    }

    var all_quant = true;
    for (0..n_experts) |e| {
        const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
        const te = gf.getTensor(ename) orelse return error.MissingTensor;
        if (te.dims[0] != expected_k or te.rowCount() != expected_n) return error.ShapeMismatch;
        if (!isQuantizedGgmlType(te.ggml_type)) all_quant = false;
    }

    if (pctx.allow_pack and all_quant and (expected_k % kpack.QK4_TILE_ELEMS) == 0) {
        if (canon_key.len > 0) {
            if (pctx.findCachedQk4(canon_key, total_n, expected_k)) |ref| {
                return .{
                    .storage = .qk4,
                    .w = ref,
                    .n_experts = @intCast(n_experts),
                    .n = @intCast(expected_n),
                    .k = @intCast(expected_k),
                    .group_size = 64,
                    .scale_is_bf16 = false,
                };
            }
        }
        const exp_bytes = gguf.qk4_256ByteSize(expected_n, expected_k);
        const buf = try arena.a.alloc(u8, n_experts * exp_bytes);
        defer arena.a.free(buf);
        for (0..n_experts) |e| {
            const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
            const te = gf.getTensor(ename) orelse return error.MissingTensor;
            try gf.packTensorToQk4_256(arena.a, te, buf[e * exp_bytes ..][0..exp_bytes]);
        }
        const ref = try arena.uploadBytes(buf);
        pctx.packed_count += 1;
        pctx.recordCacheBytes(canon_key, total_n, expected_k, buf);
        return .{
            .storage = .qk4,
            .w = ref,
            .n_experts = @intCast(n_experts),
            .n = @intCast(expected_n),
            .k = @intCast(expected_k),
            .group_size = 64,
            .scale_is_bf16 = false,
        };
    }

    const exp_elems = expected_n * expected_k;
    const bf16_vals = try arena.a.alloc(u16, n_experts * exp_elems);
    defer arena.a.free(bf16_vals);
    for (0..n_experts) |e| {
        const ename = std.fmt.bufPrint(&nb, "blk.{d}.ffn_{s}.{d}.weight", .{ li, exp_kind, e }) catch return error.NameTooLong;
        const te = gf.getTensor(ename) orelse return error.MissingTensor;
        const f32_vals = try gf.readTensorAsF32(arena.a, te);
        defer arena.a.free(f32_vals);
        if (f32_vals.len != exp_elems) return error.ShapeMismatch;
        const dst = bf16_vals[e * exp_elems ..][0..exp_elems];
        for (f32_vals, 0..) |v, i| dst[i] = f32ToBf16(v);
    }
    return .{
        .storage = .bf16,
        .w = try arena.uploadBytes(std.mem.sliceAsBytes(bf16_vals)),
        .n_experts = @intCast(n_experts),
        .n = @intCast(expected_n),
        .k = @intCast(expected_k),
    };
}

fn loadGgufMoeLayer(
    arena: *WeightArena,
    pctx: *PackContext,
    gf: *gguf.GgufFile,
    li: usize,
    c: ModelConfig,
) !MoeWeights {
    var nb: [160]u8 = undefined;
    var kb: [160]u8 = undefined;
    const n_exp = c.n_routed_experts;
    const h = c.hidden_size;
    const inter = c.moe_intermediate_size;

    const gate_proj = try loadGgufLinear(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.gate", .{li}) catch return error.NameTooLong,
        std.fmt.bufPrint(&nb, "blk.{d}.ffn_gate_inp.weight", .{li}) catch return error.NameTooLong,
        n_exp,
        h,
    );
    const fc1_or_gate = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.gate_proj", .{li}) catch return error.NameTooLong,
        li,
        "gate",
        n_exp,
        inter,
        h,
    );
    const up = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.up_proj", .{li}) catch return error.NameTooLong,
        li,
        "up",
        n_exp,
        inter,
        h,
    );
    const down = try loadGgufStackedExpert(
        arena,
        pctx,
        gf,
        std.fmt.bufPrint(&kb, "layers.{d}.mlp.experts.down_proj", .{li}) catch return error.NameTooLong,
        li,
        "down",
        n_exp,
        h,
        inter,
    );

    return .{
        .gate_proj = gate_proj,
        .is_relu2 = false,
        .fc1_or_gate = fc1_or_gate,
        .up = up,
        .down = down,
    };
}

pub fn computeRopeInvFreqs(c: ModelConfig, rope_freqs_opt: ?[]const f32, inv_f: []f32) void {
    if (c.is_gemma4) {
        const gdim: f64 = @floatFromInt(c.maxHeadDim());
        const g_rot_pairs: usize = @intFromFloat(@round(gdim * c.global_partial_rotary / 2.0));
        for (0..inv_f.len) |i| {
            if (i < g_rot_pairs) {
                const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / gdim;
                var freq = 1.0 / std.math.pow(f64, c.rope_theta, exp_arg);
                if (rope_freqs_opt) |rf| {
                    if (i < rf.len and rf[i] > 0.0) freq /= @as(f64, rf[i]);
                }
                inv_f[i] = @floatCast(freq);
            } else {
                inv_f[i] = 0.0;
            }
        }
    } else {
        const rdims: f64 = @floatFromInt(@max(@as(usize, 2), c.rope_dims));
        for (0..inv_f.len) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / rdims;
            var freq = 1.0 / std.math.pow(f64, c.rope_theta, exp_arg);
            switch (c.rope_type) {
                .default => {},
                .linear => freq /= c.rope_factor,
                .llama3 => {
                    const wavelen = 2.0 * std.math.pi / freq;
                    const low_wl = c.rope_orig_max_pos / c.rope_low_freq_factor;
                    const high_wl = c.rope_orig_max_pos / c.rope_high_freq_factor;
                    if (wavelen > low_wl) {
                        freq /= c.rope_factor;
                    } else if (wavelen >= high_wl) {
                        const smooth = (c.rope_orig_max_pos / wavelen - c.rope_low_freq_factor) /
                            (c.rope_high_freq_factor - c.rope_low_freq_factor);
                        freq = (1.0 - smooth) * (freq / c.rope_factor) + smooth * freq;
                    }
                },
                .yarn => {
                    const cd_low = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_fast * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                    const cd_high = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_slow * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                    const low_d = @max(@as(f64, 0.0), @floor(cd_low));
                    var high_d = @min(rdims - 1.0, @ceil(cd_high));
                    if (low_d == high_d) high_d += 0.001;
                    const lin = std.math.clamp((@as(f64, @floatFromInt(i)) - low_d) / (high_d - low_d), 0.0, 1.0);
                    const mask = 1.0 - lin;
                    freq = freq * ((1.0 - mask) / c.rope_factor + mask);
                },
            }
            if (rope_freqs_opt) |rf| {
                if (i < rf.len and rf[i] > 0.0) {
                    freq /= @as(f64, rf[i]);
                }
            }
            inv_f[i] = @floatCast(freq);
        }
    }
}

const RopeInvFreqRefs = struct {
    global: BufferRef,
    local: BufferRef,
};

fn buildRopeInvFreqsWithScale(
    a: std.mem.Allocator,
    arena: *WeightArena,
    c: ModelConfig,
    rope_freqs_opt: ?[]const f32,
) !RopeInvFreqRefs {
    const rope_pairs = @max(@as(usize, 32), @max(c.rope_dims / 2, c.maxHeadDim() / 2));
    const local_pairs = @max(@as(usize, 32), c.head_dim / 2);

    const inv_f = try a.alloc(f32, rope_pairs);
    defer a.free(inv_f);
    computeRopeInvFreqs(c, rope_freqs_opt, inv_f);

    const inv_loc = try a.alloc(f32, local_pairs);
    defer a.free(inv_loc);
    const ldims: f64 = @floatFromInt(@max(@as(usize, 2), c.head_dim));
    for (0..local_pairs) |i| {
        const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / ldims;
        inv_loc[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_local_theta, exp_arg));
    }

    return .{
        .global = try arena.uploadBytes(std.mem.sliceAsBytes(inv_f)),
        .local = try arena.uploadBytes(std.mem.sliceAsBytes(inv_loc)),
    };
}

fn buildRopeInvFreqs(a: std.mem.Allocator, arena: *WeightArena, c: ModelConfig) !RopeInvFreqRefs {
    return buildRopeInvFreqsWithScale(a, arena, c, null);
}

fn getPrefixed(ckpt: *const st.Checkpoint, prefix: []const u8, suffix: []const u8) !st.Tensor {
    var buf: [160]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}

fn getPrefixedOpt(ckpt: *const st.Checkpoint, prefix: []const u8, suffix: []const u8) ?st.Tensor {
    var buf: [160]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix }) catch return null;
    return ckpt.getOptional(key);
}

fn getLayer(ckpt: *const st.Checkpoint, buf: *[160]u8, prefix: []const u8, layer: usize, suffix: []const u8) !st.Tensor {
    const key = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}

fn getLayerOpt(ckpt: *const st.Checkpoint, buf: *[160]u8, prefix: []const u8, layer: usize, suffix: []const u8) ?st.Tensor {
    const key = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer, suffix }) catch return null;
    return ckpt.getOptional(key);
}

test "isQuantizedGgmlType classifies ggml quant and float types" {
    try std.testing.expect(isQuantizedGgmlType(.q4_0));
    try std.testing.expect(isQuantizedGgmlType(.q4_1));
    try std.testing.expect(isQuantizedGgmlType(.q5_0));
    try std.testing.expect(isQuantizedGgmlType(.q5_1));
    try std.testing.expect(isQuantizedGgmlType(.q8_0));
    try std.testing.expect(isQuantizedGgmlType(.q4_k));
    try std.testing.expect(isQuantizedGgmlType(.q5_k));
    try std.testing.expect(isQuantizedGgmlType(.q6_k));

    try std.testing.expect(!isQuantizedGgmlType(.f32));
    try std.testing.expect(!isQuantizedGgmlType(.f16));
    try std.testing.expect(!isQuantizedGgmlType(.bf16));
    try std.testing.expect(!isQuantizedGgmlType(@fromBackingInt(999)));
}

test "computeRopeInvFreqs applies optional rope_freqs scale factors" {
    const c = ModelConfig{
        .hidden_size = 4096,
        .intermediate_size = 14336,
        .num_layers = 32,
        .vocab_size = 128256,
        .num_heads = 32,
        .num_kv_heads = 8,
        .head_dim = 128,
        .rms_eps = 1e-5,
        .rope_dims = 128,
        .rope_theta = 500_000.0,
    };

    var base: [64]f32 = undefined;
    computeRopeInvFreqs(c, null, &base);
    try std.testing.expectApproxEqRel(@as(f32, 1.0), base[0], 1e-6);

    var scales: [64]f32 = @splat(1.0);
    scales[1] = 2.0;
    scales[10] = 8.0;
    scales[20] = 32.0;
    scales[30] = 0.0;
    scales[31] = -4.0;

    var scaled: [64]f32 = undefined;
    computeRopeInvFreqs(c, &scales, &scaled);

    try std.testing.expectApproxEqRel(base[0], scaled[0], 1e-6);
    try std.testing.expectApproxEqRel(base[1] / 2.0, scaled[1], 1e-6);
    try std.testing.expectApproxEqRel(base[10] / 8.0, scaled[10], 1e-6);
    try std.testing.expectApproxEqRel(base[20] / 32.0, scaled[20], 1e-6);
    try std.testing.expectEqual(base[30], scaled[30]);
    try std.testing.expectEqual(base[31], scaled[31]);

    const partial = [_]f32{ 4.0, 8.0 };
    var partial_out: [64]f32 = undefined;
    computeRopeInvFreqs(c, &partial, &partial_out);
    try std.testing.expectApproxEqRel(base[0] / 4.0, partial_out[0], 1e-6);
    try std.testing.expectApproxEqRel(base[1] / 8.0, partial_out[1], 1e-6);
    try std.testing.expectEqual(base[2], partial_out[2]);

    _ = &ModelWeights.load;
    _ = &ModelWeights.loadEx;
    _ = &ModelWeights.loadFromGguf;
}
