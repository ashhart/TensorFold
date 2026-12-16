//! A model directory's weights onto the Metal device: every family's layers, packs and TFQ stores.
const weights = @import("weights.zig");
const mtl = @import("metal4.zig");
const pcache = @import("pack_cache.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const tfq3_mod = @import("tfq3.zig");
const tfq5_mod = @import("tfq5.zig");
const Buffer = weights.Buffer;
const LayerWeights = weights.LayerWeights;
const ModelConfig = weights.ModelConfig;
const ModelWeights = weights.ModelWeights;
const RawQuant = weights.RawQuant;
const SbDType = weights.SbDType;
const align64 = weights.align64;
const allocTracked = weights.allocTracked;
const assembleMlaKvBFromMlx = weights.assembleMlaKvBFromMlx;
const copyAsF32 = weights.copyAsF32;
const copyInto = weights.copyInto;
const copyNormBf16 = weights.copyNormBf16;
const f32ToBf16 = weights.f32ToBf16;
const getLayer = weights.getLayer;
const getLayerOpt = weights.getLayerOpt;
const getPrefixed = weights.getPrefixed;
const getPrefixedOpt = weights.getPrefixedOpt;
const getQuantLayer = weights.getQuantLayer;
const loadErgo = weights.loadErgo;
const loadNemotronH = weights.loadNemotronH;
const loadSwigluMoeLayer = weights.loadSwigluMoeLayer;
const measureLinear = weights.measureLinear;
const packLinearInto = weights.packLinearInto;
const preferBf16 = weights.preferBf16;
const qk_gs = weights.qk_gs;
const quantizeEmbedBf16 = weights.quantizeEmbedBf16;
const readScalarAsF32 = weights.readScalarAsF32;

pub const load = Methods.load;

pub const Methods = struct {
    pub fn load(a: std.mem.Allocator, ctx: *mtl.Context, c: ModelConfig, model_dir: []const u8) !ModelWeights {
        if (c.arch != .ergo and c.moe_style != .swiglu_softmax and !c.is_gemma and !c.use_mla and !c.has_post_norms and !c.is_lfm and c.quant_format == .affine and c.bits == 4 and c.group_size == 64) {
            if (pcache.tryLoad(a, ctx, c, model_dir)) |cached| {
                return cached;
            }
        }

        const tfq3_opt = try tfq3_mod.Store.open(a, ctx, model_dir);
        var tfq5_opt = try tfq5_mod.Store.open(a, ctx, model_dir);
        errdefer if (tfq5_opt) |*t5| t5.deinit();
        var ckpt = try st.Checkpoint.openDir(a, model_dir);
        defer ckpt.close();

        var w = ModelWeights{
            .a = a,
            .embed = undefined,
            .final_norm = undefined,
            .lm_head = undefined,
            .layers = try a.alloc(LayerWeights, c.num_layers),
            .tfq3_store = tfq3_opt,
            .tfq5_store = tfq5_opt,
        };
        tfq5_opt = null;
        if (w.tfq3_store) |*ts| w.total_bytes += ts.total_bytes;
        if (w.tfq5_store) |*t5| w.total_bytes += t5.total_bytes;
        errdefer w.deinit();

        const ts_ptr: ?*const tfq3_mod.Store = if (w.tfq3_store) |*ts| ts else null;
        const t5_ptr: ?*const tfq5_mod.Store = if (w.tfq5_store) |*t5| t5 else null;
        const keep_bf16 = preferBf16() or c.has_quant_config or (ts_ptr != null) or (t5_ptr != null);

        if (c.arch == .ergo) {
            try loadErgo(&w, ctx, c, &ckpt, t5_ptr);
            return w;
        }
        if (c.arch == .nemotron_h) {
            try loadNemotronH(&w, ctx, c, &ckpt, ts_ptr, keep_bf16);
            if (w.isPureQk4(c)) pcache.save(a, c, model_dir, &w) catch {};
            return w;
        }

        // Detect tensor prefix ("language_model.model." vs "model.language_model." vs "model.")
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
        const tfq3_head = if (ts_ptr) |ts| ts.find("lm_head", c.vocab_size, c.hidden_size) else null;
        const tfq5_head = if (t5_ptr) |t5| t5.find("lm_head", c.vocab_size, c.hidden_size) else null;
        const tied_head = (tfq3_head == null) and (tfq5_head == null) and (c.tie_word_embeddings or (getPrefixedOpt(&ckpt, head_prefix, "lm_head.weight") == null));

        // Detect raw HuggingFace Qwen3.5/3.8 checkpoint (unsanitized PyTorch conv1d [C, 1, 4] & zero-centered RMSNorms)
        var shift_norms = false;
        if (c.arch == .qwen35_hybrid) {
            var chk_buf: [160]u8 = undefined;
            for (0..c.num_layers) |li| {
                if (c.layer_kinds[li] == .linear) {
                    if (getLayer(&ckpt, &chk_buf, prefix, li, "linear_attn.conv1d.weight")) |cw| {
                        if (cw.rank == 3 and cw.shape[2] != 1) shift_norms = true;
                    } else |_| {}
                    break;
                }
            }
        }

        try checkSmallSources(&ckpt, c, prefix);
        // 1. Embeddings & LM Head (supports 2/3/4/5/6/8-bit g32/64/128, raw BF16/F16/F32, and mixed precision!)
        {
            const ew = try getPrefixed(&ckpt, prefix, "embed_tokens.weight");
            const es_opt = getPrefixedOpt(&ckpt, prefix, "embed_tokens.scales");
            const eb_opt = getPrefixedOpt(&ckpt, prefix, "embed_tokens.biases");

            if (es_opt != null and eb_opt != null) {
                const es = es_opt.?;
                const eb = eb_opt.?;
                const e_p = try st.checkPackedEmbed(ew, es, eb, c.vocab_size, c.hidden_size);
                const e_bits = e_p.bits;
                const e_gs = e_p.group_size;
                const e_sbd = SbDType.fromSt(es.dtype);
                const total = align64(ew.bytes.len) + align64(es.bytes.len) + align64(eb.bytes.len);
                const buf = try allocTracked(&w, ctx, total);
                var off: usize = 0;
                w.embed = .{
                    .codes = copyInto(buf, &off, ew.bytes),
                    .scales = copyInto(buf, &off, es.bytes),
                    .biases = copyInto(buf, &off, eb.bytes),
                    .bits = e_bits,
                    .gs = e_gs,
                    .sb_dtype = e_sbd,
                };
            } else if (keep_bf16) {
                const buf = try allocTracked(&w, ctx, align64(ew.bytes.len));
                var off: usize = 0;
                const ref = copyInto(buf, &off, ew.bytes);
                w.embed = .{
                    .codes = ref,
                    .scales = ref,
                    .biases = ref,
                    .bits = 0,
                    .gs = 64,
                    .sb_dtype = SbDType.fromSt(ew.dtype),
                };
            } else {
                const codes_len = c.vocab_size * (c.hidden_size / 2);
                const sb_len = c.vocab_size * (c.hidden_size / qk_gs) * 2;
                const total = align64(codes_len) + align64(sb_len) * 2;
                const buf = try allocTracked(&w, ctx, total);
                const codes_off: usize = 0;
                const scales_off: usize = align64(codes_len);
                const biases_off: usize = scales_off + align64(sb_len);
                quantizeEmbedBf16(
                    ew,
                    c.vocab_size,
                    c.hidden_size,
                    buf.ptr + codes_off,
                    @ptrCast(@alignCast(buf.ptr + scales_off)),
                    @ptrCast(@alignCast(buf.ptr + biases_off)),
                );
                w.embed = .{
                    .codes = buf.view(codes_off),
                    .scales = buf.view(scales_off),
                    .biases = buf.view(biases_off),
                    .bits = 4,
                    .gs = 64,
                    .sb_dtype = .bf16,
                };
            }

            if (tfq5_head) |f5| {
                w.lm_head = .{ .tfq5 = f5 };
            } else if (tfq3_head) |fh| {
                w.lm_head = .{ .tfq3 = fh.tfq3 };
            } else if (tied_head and w.embed.bits == 0 and w.embed.sb_dtype == .bf16) {
                w.lm_head = .{ .bf16 = .{ .ref = w.embed.codes, .n = @intCast(c.vocab_size), .k = @intCast(c.hidden_size) } };
            } else {
                const hw = if (tied_head) ew else try getPrefixed(&ckpt, head_prefix, "lm_head.weight");
                const hs_opt = if (tied_head) es_opt else getPrefixedOpt(&ckpt, head_prefix, "lm_head.scales");
                const hb_opt = if (tied_head) eb_opt else getPrefixedOpt(&ckpt, head_prefix, "lm_head.biases");
                const h_srcs = [1]RawQuant{.{ .w = hw, .s = hs_opt, .b = hb_opt, .n = c.vocab_size }};
                const head_bytes = try measureLinear(&h_srcs, c.vocab_size, c.hidden_size, keep_bf16);
                const head_buf = if (head_bytes > 0) try allocTracked(&w, ctx, head_bytes) else null;
                var h_off: usize = 0;
                w.lm_head = try packLinearInto(head_buf, &h_off, &h_srcs, c.vocab_size, c.hidden_size, keep_bf16);
            }
        }

        // 2. Small non-quantized weights (norms, conv1d, A_log, dt_bias, optional QKV bias, Gemma/GLM-4 post-norms, MLA norms, LFM2 ShortConv)
        {
            const norm_add_one = shift_norms or c.rms_norm_add_one;
            const fn_t = getPrefixedOpt(&ckpt, prefix, "norm.weight") orelse try getPrefixed(&ckpt, prefix, "embedding_norm.weight");
            var small_bytes: usize = align64(fn_t.elemCount() * 2);
            for (0..c.num_layers) |li| {
                small_bytes += align64(c.hidden_size * 2) * (if (c.has_post_norms) @as(usize, 4) else 2);
                if (c.is_gemma4) small_bytes += 64; // optional layer_scalar
                if (c.layer_kinds[li] == .linear) {
                    small_bytes += align64(c.gdnQkvDim() * c.conv_kernel * 2); // conv_weight bf16
                    small_bytes += align64(c.gdn_v_heads * 4); // a_log f32
                    small_bytes += align64(c.gdn_v_heads * 2); // dt_bias bf16
                    small_bytes += align64(c.gdn_v_dim * 2); // gdn_norm bf16
                } else if (c.layer_kinds[li] == .short_conv) {
                    small_bytes += align64(c.hidden_size * c.conv_l_cache * 2); // conv.conv.weight bf16
                    if (c.conv_bias) {
                        small_bytes += align64(3 * c.hidden_size * 2); // conv.in_proj.bias
                        small_bytes += align64(c.hidden_size * 2) * 2; // conv.conv.bias + conv.out_proj.bias
                    }
                } else if (c.use_mla) {
                    if (c.q_lora_rank > 0) {
                        small_bytes += align64(c.q_lora_rank * 2); // q_a_layernorm
                        if (c.has_qkv_bias) small_bytes += align64(c.q_lora_rank * 2);
                    }
                    small_bytes += align64(c.kv_lora_rank * 2); // kv_a_layernorm
                    if (c.has_qkv_bias) small_bytes += align64(c.mlaKvAOut() * 2);
                } else {
                    const l_hd = c.layerHeadDim(li);
                    if (c.has_qk_norm) small_bytes += align64(l_hd * 2) * 2;
                    if (c.has_qkv_bias) small_bytes += align64(c.layerQkvStride(li) * 2);
                }
            }
            const small_buf = try allocTracked(&w, ctx, small_bytes);
            var off: usize = 0;
            w.final_norm = try copyNormBf16(small_buf, &off, fn_t, norm_add_one);

            var name_buf: [160]u8 = undefined;
            for (0..c.num_layers) |li| {
                w.layers[li].kind = c.layer_kinds[li];
                const in_n = getLayerOpt(&ckpt, &name_buf, prefix, li, "input_layernorm.weight") orelse
                    try getLayer(&ckpt, &name_buf, prefix, li, "operator_norm.weight");
                w.layers[li].input_norm = try copyNormBf16(small_buf, &off, in_n, norm_add_one);
                if (c.glm4_post_norms) {
                    // GLM-4 4-norm naming: post_self_attn_layernorm (after attn), post_attention_layernorm (before MLP), post_mlp_layernorm (after MLP)
                    const psa = try getLayer(&ckpt, &name_buf, prefix, li, "post_self_attn_layernorm.weight");
                    const pre_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight");
                    const post_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_mlp_layernorm.weight");
                    w.layers[li].post_attn_norm = try copyNormBf16(small_buf, &off, psa, false);
                    w.layers[li].pre_ff_norm = try copyNormBf16(small_buf, &off, pre_ff, false);
                    w.layers[li].post_ff_norm = try copyNormBf16(small_buf, &off, post_ff, false);
                } else if (c.has_post_norms) {
                    const pa_n = try getLayer(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight");
                    const pre_ff = try getLayer(&ckpt, &name_buf, prefix, li, "pre_feedforward_layernorm.weight");
                    const post_ff = try getLayer(&ckpt, &name_buf, prefix, li, "post_feedforward_layernorm.weight");
                    w.layers[li].post_attn_norm = try copyNormBf16(small_buf, &off, pa_n, norm_add_one);
                    w.layers[li].pre_ff_norm = try copyNormBf16(small_buf, &off, pre_ff, norm_add_one);
                    w.layers[li].post_ff_norm = try copyNormBf16(small_buf, &off, post_ff, norm_add_one);
                } else {
                    const pa_n = getLayerOpt(&ckpt, &name_buf, prefix, li, "post_attention_layernorm.weight") orelse
                        try getLayer(&ckpt, &name_buf, prefix, li, "ffn_norm.weight");
                    w.layers[li].post_attn_norm = try copyNormBf16(small_buf, &off, pa_n, norm_add_one);
                    w.layers[li].pre_ff_norm = small_buf.view(0);
                    w.layers[li].post_ff_norm = small_buf.view(0);
                }
                if (getLayerOpt(&ckpt, &name_buf, prefix, li, "layer_scalar")) |ls_t| {
                    w.layers[li].layer_scalar = try copyNormBf16(small_buf, &off, ls_t, false);
                    w.layers[li].has_layer_scalar = true;
                } else {
                    w.layers[li].layer_scalar = small_buf.view(0);
                    w.layers[li].has_layer_scalar = false;
                }

                if (c.layer_kinds[li] == .linear) {
                    const cw = try getLayer(&ckpt, &name_buf, prefix, li, "linear_attn.conv1d.weight");
                    const al = try getLayer(&ckpt, &name_buf, prefix, li, "linear_attn.A_log");
                    const dtb = try getLayer(&ckpt, &name_buf, prefix, li, "linear_attn.dt_bias");
                    const gn = try getLayer(&ckpt, &name_buf, prefix, li, "linear_attn.norm.weight");
                    w.layers[li].linear.conv_weight = copyInto(small_buf, &off, cw.bytes);
                    w.layers[li].linear.a_log = try copyAsF32(small_buf, &off, al);
                    w.layers[li].linear.dt_bias = copyInto(small_buf, &off, dtb.bytes);
                    w.layers[li].linear.gdn_norm = copyInto(small_buf, &off, gn.bytes);
                } else if (c.layer_kinds[li] == .short_conv) {
                    const cw = try getLayer(&ckpt, &name_buf, prefix, li, "conv.conv.weight");
                    w.layers[li].short_conv = .{};
                    // Handle [H, 1, L] / [H, L, 1] / [H, L] directly, or transpose [L, H] -> [H, L]
                    if (cw.shape[0] == c.conv_l_cache and cw.shape[cw.rank - 1] == c.hidden_size and c.conv_l_cache != c.hidden_size) {
                        const start = off;
                        const dst: [*]u16 = @ptrCast(@alignCast(small_buf.ptr + start));
                        for (0..c.hidden_size) |ch| {
                            for (0..c.conv_l_cache) |k| {
                                dst[ch * c.conv_l_cache + k] = f32ToBf16(readScalarAsF32(cw, k * c.hidden_size + ch));
                            }
                        }
                        off += align64(c.hidden_size * c.conv_l_cache * 2);
                        w.layers[li].short_conv.conv_weight = small_buf.view(start);
                    } else {
                        w.layers[li].short_conv.conv_weight = try copyNormBf16(small_buf, &off, cw, false);
                    }
                    if (getLayerOpt(&ckpt, &name_buf, prefix, li, "conv.in_proj.bias")) |ib| {
                        w.layers[li].short_conv.in_bias = try copyNormBf16(small_buf, &off, ib, false);
                    }
                    if (getLayerOpt(&ckpt, &name_buf, prefix, li, "conv.conv.bias")) |cb| {
                        w.layers[li].short_conv.conv_bias = try copyNormBf16(small_buf, &off, cb, false);
                    }
                    if (getLayerOpt(&ckpt, &name_buf, prefix, li, "conv.out_proj.bias")) |ob| {
                        w.layers[li].short_conv.out_bias = try copyNormBf16(small_buf, &off, ob, false);
                    }
                } else if (c.use_mla) {
                    w.layers[li].mla = .{ .has_q_lora = c.q_lora_rank > 0 };
                    if (c.q_lora_rank > 0) {
                        const qan = try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.q_a_layernorm.weight");
                        w.layers[li].mla.q_a_norm = try copyNormBf16(small_buf, &off, qan, false);
                        if (getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.q_a_proj.bias")) |qab| {
                            w.layers[li].mla.q_a_bias = try copyNormBf16(small_buf, &off, qab, false);
                        }
                    } else {
                        w.layers[li].mla.q_a_norm = small_buf.view(0);
                    }
                    const kvan = try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.kv_a_layernorm.weight");
                    w.layers[li].mla.kv_a_norm = try copyNormBf16(small_buf, &off, kvan, false);
                    if (getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.kv_a_proj_with_mqa.bias")) |kvab| {
                        w.layers[li].mla.kv_a_bias = try copyNormBf16(small_buf, &off, kvab, false);
                    }
                } else {
                    if (c.has_qk_norm) {
                        const qn = getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.q_norm.weight") orelse
                            try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.q_layernorm.weight");
                        const kn = getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.k_norm.weight") orelse
                            try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.k_layernorm.weight");
                        w.layers[li].full.q_norm = try copyNormBf16(small_buf, &off, qn, norm_add_one);
                        w.layers[li].full.k_norm = try copyNormBf16(small_buf, &off, kn, norm_add_one);
                    } else {
                        w.layers[li].full.q_norm = small_buf.view(0);
                        w.layers[li].full.k_norm = small_buf.view(0);
                    }
                    if (c.has_qkv_bias) {
                        const qb = try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.q_proj.bias");
                        const kb = try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.k_proj.bias");
                        const vb = try getLayer(&ckpt, &name_buf, prefix, li, "self_attn.v_proj.bias");
                        const bstart = off;
                        @memcpy(small_buf.ptr[off..][0..qb.bytes.len], qb.bytes);
                        off += qb.bytes.len;
                        @memcpy(small_buf.ptr[off..][0..kb.bytes.len], kb.bytes);
                        off += kb.bytes.len;
                        @memcpy(small_buf.ptr[off..][0..vb.bytes.len], vb.bytes);
                        off = bstart + align64(qb.bytes.len + kb.bytes.len + vb.bytes.len);
                        w.layers[li].full.qkv_bias = small_buf.view(bstart);
                    } else {
                        w.layers[li].full.qkv_bias = null;
                    }
                }
            }
        }

        // 3. Per-layer linear weights (supports 4-bit qk4 fast path, 2/3/4/5/6/8-bit affine g32/64/128, BF16, & mixed precision!)
        const gdn_all_n = c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads;

        var name_buf: [160]u8 = undefined;
        for (0..c.num_layers) |li| {
            const is_moe_layer = c.layer_is_moe[li];
            w.layers[li].is_moe = is_moe_layer;

            var gu_srcs_buf: [2]RawQuant = undefined;
            var gu_srcs_len: usize = 0;
            var d_srcs: [1]RawQuant = undefined;
            var gu_bytes: usize = 0;
            var down_bytes: usize = 0;
            if (!is_moe_layer) {
                const has_fused_gu = (getLayerOpt(&ckpt, &name_buf, prefix, li, "mlp.gate_up_proj.weight") != null) or
                    (if (ts_ptr) |ts| blk: {
                        var tb: [160]u8 = undefined;
                        const nm = std.fmt.bufPrint(&tb, "layers.{d}.mlp.gate_up_proj", .{li}) catch "";
                        break :blk ts.find(nm, 2 * c.intermediate_size, c.hidden_size) != null;
                    } else false);
                const has_ff_w1 = (getLayerOpt(&ckpt, &name_buf, prefix, li, "feed_forward.w1.weight") != null);
                const has_ff_gate = (getLayerOpt(&ckpt, &name_buf, prefix, li, "feed_forward.gate_proj.weight") != null);
                if (has_fused_gu) {
                    gu_srcs_buf[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "mlp.gate_up_proj", 2 * c.intermediate_size, c.hidden_size);
                    gu_srcs_len = 1;
                    d_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "mlp.down_proj", c.hidden_size, c.intermediate_size);
                } else if (has_ff_w1) {
                    gu_srcs_buf[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.w1", c.intermediate_size, c.hidden_size);
                    gu_srcs_buf[1] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.w3", c.intermediate_size, c.hidden_size);
                    gu_srcs_len = 2;
                    d_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.w2", c.hidden_size, c.intermediate_size);
                } else if (has_ff_gate) {
                    gu_srcs_buf[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.gate_proj", c.intermediate_size, c.hidden_size);
                    gu_srcs_buf[1] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.up_proj", c.intermediate_size, c.hidden_size);
                    gu_srcs_len = 2;
                    d_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "feed_forward.down_proj", c.hidden_size, c.intermediate_size);
                } else {
                    gu_srcs_buf[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "mlp.gate_proj", c.intermediate_size, c.hidden_size);
                    gu_srcs_buf[1] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "mlp.up_proj", c.intermediate_size, c.hidden_size);
                    gu_srcs_len = 2;
                    d_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "mlp.down_proj", c.hidden_size, c.intermediate_size);
                }
                gu_bytes = try measureLinear(gu_srcs_buf[0..gu_srcs_len], 2 * c.intermediate_size, c.hidden_size, keep_bf16);
                down_bytes = try measureLinear(&d_srcs, c.hidden_size, c.intermediate_size, keep_bf16);
            }
            const gu_srcs = gu_srcs_buf[0..gu_srcs_len];

            if (c.layer_kinds[li] == .linear) {
                const qkv_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "linear_attn.in_proj_qkv", c.gdnQkvDim(), c.hidden_size);
                const z_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "linear_attn.in_proj_z", c.gdnValDim(), c.hidden_size);
                const b_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "linear_attn.in_proj_b", c.gdn_v_heads, c.hidden_size);
                const a_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "linear_attn.in_proj_a", c.gdn_v_heads, c.hidden_size);
                const in_srcs = [4]RawQuant{ qkv_q, z_q, b_q, a_q };
                const out_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "linear_attn.out_proj", c.hidden_size, c.gdnValDim());
                const out_srcs = [1]RawQuant{out_q};

                const in_bytes = try measureLinear(&in_srcs, gdn_all_n, c.hidden_size, keep_bf16);
                const out_bytes = try measureLinear(&out_srcs, c.hidden_size, c.gdnValDim(), keep_bf16);
                const total = in_bytes + out_bytes + gu_bytes + down_bytes;
                const lbuf: ?Buffer = if (total > 0) try allocTracked(&w, ctx, total) else null;
                var off: usize = 0;

                w.layers[li].linear.in_proj_all = try packLinearInto(lbuf, &off, &in_srcs, gdn_all_n, c.hidden_size, keep_bf16);
                w.layers[li].linear.out_proj = try packLinearInto(lbuf, &off, &out_srcs, c.hidden_size, c.gdnValDim(), keep_bf16);
                if (!is_moe_layer) {
                    w.layers[li].gate_up = try packLinearInto(lbuf, &off, gu_srcs, 2 * c.intermediate_size, c.hidden_size, keep_bf16);
                    w.layers[li].down_proj = try packLinearInto(lbuf, &off, &d_srcs, c.hidden_size, c.intermediate_size, keep_bf16);
                }
            } else if (c.layer_kinds[li] == .short_conv) {
                const in_srcs = [1]RawQuant{try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "conv.in_proj", 3 * c.hidden_size, c.hidden_size)};
                const out_srcs = [1]RawQuant{try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "conv.out_proj", c.hidden_size, c.hidden_size)};
                const in_bytes = try measureLinear(&in_srcs, 3 * c.hidden_size, c.hidden_size, keep_bf16);
                const out_bytes = try measureLinear(&out_srcs, c.hidden_size, c.hidden_size, keep_bf16);
                const total = in_bytes + out_bytes + gu_bytes + down_bytes;
                const lbuf: ?Buffer = if (total > 0) try allocTracked(&w, ctx, total) else null;
                var off: usize = 0;

                w.layers[li].short_conv.in_proj = try packLinearInto(lbuf, &off, &in_srcs, 3 * c.hidden_size, c.hidden_size, keep_bf16);
                w.layers[li].short_conv.out_proj = try packLinearInto(lbuf, &off, &out_srcs, c.hidden_size, c.hidden_size, keep_bf16);
                if (!is_moe_layer) {
                    w.layers[li].gate_up = try packLinearInto(lbuf, &off, gu_srcs, 2 * c.intermediate_size, c.hidden_size, keep_bf16);
                    w.layers[li].down_proj = try packLinearInto(lbuf, &off, &d_srcs, c.hidden_size, c.intermediate_size, keep_bf16);
                }
            } else if (c.use_mla) {
                const q_out = c.num_heads * c.mlaQHeadDim();
                const kv_a_out = c.mlaKvAOut();
                const kv_b_out = c.mlaKvBOut();
                const o_k = c.num_heads * c.v_head_dim;

                var q_srcs: [1]RawQuant = undefined;
                var qa_srcs: [1]RawQuant = undefined;
                var qb_srcs: [1]RawQuant = undefined;
                var q_bytes: usize = 0;
                var qb_bytes: usize = 0;
                if (c.q_lora_rank > 0) {
                    qa_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.q_a_proj", c.q_lora_rank, c.hidden_size);
                    qb_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.q_b_proj", q_out, c.q_lora_rank);
                    q_bytes = try measureLinear(&qa_srcs, c.q_lora_rank, c.hidden_size, keep_bf16);
                    qb_bytes = try measureLinear(&qb_srcs, q_out, c.q_lora_rank, keep_bf16);
                } else {
                    q_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.q_proj", q_out, c.hidden_size);
                    q_bytes = try measureLinear(&q_srcs, q_out, c.hidden_size, keep_bf16);
                }
                const kva_srcs = [1]RawQuant{try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.kv_a_proj_with_mqa", kv_a_out, c.hidden_size)};
                const kva_bytes = try measureLinear(&kva_srcs, kv_a_out, c.hidden_size, keep_bf16);
                const o_srcs = [1]RawQuant{try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.o_proj", c.hidden_size, o_k)};
                const o_bytes = try measureLinear(&o_srcs, c.hidden_size, o_k, keep_bf16);

                const has_kv_b = (getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.kv_b_proj.weight") != null) or
                    (if (ts_ptr) |ts| blk: {
                        var tb: [160]u8 = undefined;
                        const nm = std.fmt.bufPrint(&tb, "layers.{d}.self_attn.kv_b_proj", .{li}) catch "";
                        break :blk ts.find(nm, kv_b_out, c.kv_lora_rank) != null;
                    } else false);
                var kvb_srcs: [1]RawQuant = undefined;
                var kvb_bytes: usize = 0;
                if (has_kv_b) {
                    kvb_srcs[0] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.kv_b_proj", kv_b_out, c.kv_lora_rank);
                    kvb_bytes = try measureLinear(&kvb_srcs, kv_b_out, c.kv_lora_rank, keep_bf16);
                } else {
                    // MLX-Community split format: embed_q + unembed_out -> assemble BF16 kv_b_proj
                    kvb_bytes = align64(kv_b_out * c.kv_lora_rank * 2);
                }

                const total = q_bytes + qb_bytes + kva_bytes + kvb_bytes + o_bytes + gu_bytes + down_bytes;
                const lbuf: ?Buffer = if (total > 0) try allocTracked(&w, ctx, total) else null;
                var off: usize = 0;

                if (c.q_lora_rank > 0) {
                    w.layers[li].mla.q_a_proj = try packLinearInto(lbuf, &off, &qa_srcs, c.q_lora_rank, c.hidden_size, keep_bf16);
                    w.layers[li].mla.q_b_proj = try packLinearInto(lbuf, &off, &qb_srcs, q_out, c.q_lora_rank, keep_bf16);
                } else {
                    w.layers[li].mla.q_proj = try packLinearInto(lbuf, &off, &q_srcs, q_out, c.hidden_size, keep_bf16);
                }
                w.layers[li].mla.kv_a_proj = try packLinearInto(lbuf, &off, &kva_srcs, kv_a_out, c.hidden_size, keep_bf16);
                if (has_kv_b) {
                    w.layers[li].mla.kv_b_proj = try packLinearInto(lbuf, &off, &kvb_srcs, kv_b_out, c.kv_lora_rank, keep_bf16);
                } else {
                    const start = off;
                    const dst_bf16: [*]u16 = @ptrCast(@alignCast(lbuf.?.ptr + start));
                    try assembleMlaKvBFromMlx(&ckpt, prefix, li, c, dst_bf16);
                    off += align64(kv_b_out * c.kv_lora_rank * 2);
                    w.layers[li].mla.kv_b_proj = .{ .bf16 = .{ .ref = lbuf.?.view(start), .n = @intCast(kv_b_out), .k = @intCast(c.kv_lora_rank) } };
                }
                w.layers[li].mla.o_proj = try packLinearInto(lbuf, &off, &o_srcs, c.hidden_size, o_k, keep_bf16);
                if (!is_moe_layer) {
                    w.layers[li].gate_up = try packLinearInto(lbuf, &off, gu_srcs, 2 * c.intermediate_size, c.hidden_size, keep_bf16);
                    w.layers[li].down_proj = try packLinearInto(lbuf, &off, &d_srcs, c.hidden_size, c.intermediate_size, keep_bf16);
                }
            } else {
                const l_q_out = c.layerQProjOut(li);
                const l_kv_out = c.layerKvProjOut(li);
                const l_o_k = c.num_heads * c.layerHeadDim(li);
                const l_k_eq_v = c.layer_k_eq_v[li];
                const l_qkv_n = c.layerQkvStride(li);

                const q_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.q_proj", l_q_out, c.hidden_size);
                const k_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.k_proj", l_kv_out, c.hidden_size);
                var qkv_buf: [3]RawQuant = undefined;
                var qkv_len: usize = 2;
                qkv_buf[0] = q_q;
                qkv_buf[1] = k_q;
                if (!l_k_eq_v) {
                    qkv_buf[2] = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, "self_attn.v_proj", l_kv_out, c.hidden_size);
                    qkv_len = 3;
                }
                const qkv_srcs = qkv_buf[0..qkv_len];
                const o_sub: []const u8 = if (getLayerOpt(&ckpt, &name_buf, prefix, li, "self_attn.out_proj.weight") != null)
                    "self_attn.out_proj"
                else
                    "self_attn.o_proj";
                const o_q = try getQuantLayer(&ckpt, ts_ptr, &name_buf, prefix, li, o_sub, c.hidden_size, l_o_k);
                const o_srcs = [1]RawQuant{o_q};

                const qkv_bytes = try measureLinear(qkv_srcs, l_qkv_n, c.hidden_size, keep_bf16);
                const o_bytes = try measureLinear(&o_srcs, c.hidden_size, l_o_k, keep_bf16);
                const total = qkv_bytes + o_bytes + gu_bytes + down_bytes;
                const lbuf: ?Buffer = if (total > 0) try allocTracked(&w, ctx, total) else null;
                var off: usize = 0;

                w.layers[li].full.qkv_proj = try packLinearInto(lbuf, &off, qkv_srcs, l_qkv_n, c.hidden_size, keep_bf16);
                w.layers[li].full.o_proj = try packLinearInto(lbuf, &off, &o_srcs, c.hidden_size, l_o_k, keep_bf16);
                if (!is_moe_layer) {
                    w.layers[li].gate_up = try packLinearInto(lbuf, &off, gu_srcs, 2 * c.intermediate_size, c.hidden_size, keep_bf16);
                    w.layers[li].down_proj = try packLinearInto(lbuf, &off, &d_srcs, c.hidden_size, c.intermediate_size, keep_bf16);
                }
            }

            if (is_moe_layer) {
                w.layers[li].swiglu_moe = try loadSwigluMoeLayer(&w, ctx, c, &ckpt, ts_ptr, prefix, li, keep_bf16);
            }
        }

        if (w.isPureQk4(c)) pcache.save(a, c, model_dir, &w) catch {};
        return w;
    }
};

/// Refuses tensors copied raw or without room into the small buffer, before anything is allocated or copied.
fn checkSmallSources(ckpt: *const st.Checkpoint, c: ModelConfig, prefix: []const u8) !void {
    var nb: [160]u8 = undefined;
    for (0..c.num_layers) |li| {
        if (getLayerOpt(ckpt, &nb, prefix, li, "layer_scalar")) |ls| {
            if (!c.is_gemma4 or ls.elemCount() * 2 > 64) return error.InvalidCheckpoint;
        }
        if (c.layer_kinds[li] == .linear) {
            try requireBf16(ckpt, prefix, li, "linear_attn.conv1d.weight", c.gdnQkvDim() * c.conv_kernel);
            try requireBf16(ckpt, prefix, li, "linear_attn.dt_bias", c.gdn_v_heads);
            try requireBf16(ckpt, prefix, li, "linear_attn.norm.weight", c.gdn_v_dim);
            if ((try getLayer(ckpt, &nb, prefix, li, "linear_attn.A_log")).elemCount() != c.gdn_v_heads) return error.InvalidCheckpoint;
        } else if (c.layer_kinds[li] != .short_conv and !c.use_mla and c.has_qkv_bias) {
            try requireBf16(ckpt, prefix, li, "self_attn.q_proj.bias", c.layerQProjOut(li));
            try requireBf16(ckpt, prefix, li, "self_attn.k_proj.bias", c.layerKvProjOut(li));
            try requireBf16(ckpt, prefix, li, "self_attn.v_proj.bias", c.layerKvProjOut(li));
        }
        const conv = c.layer_kinds[li] == .short_conv and !c.conv_bias;
        const mla = c.layer_kinds[li] != .linear and c.layer_kinds[li] != .short_conv and c.use_mla and !c.has_qkv_bias;
        const unbudgeted: []const []const u8 = if (conv) &.{ "conv.in_proj.bias", "conv.conv.bias", "conv.out_proj.bias" } else if (mla) &.{ "self_attn.q_a_proj.bias", "self_attn.kv_a_proj_with_mqa.bias" } else &.{};
        for (unbudgeted) |sfx| if (getLayerOpt(ckpt, &nb, prefix, li, sfx) != null) return error.InvalidCheckpoint;
    }
}

fn requireBf16(ckpt: *const st.Checkpoint, prefix: []const u8, li: usize, suffix: []const u8, n: usize) !void {
    var nb: [160]u8 = undefined;
    const t = try getLayer(ckpt, &nb, prefix, li, suffix);
    if (t.dtype != .bf16 or t.bytes.len != std.math.mul(usize, n, 2) catch return error.InvalidCheckpoint) return error.InvalidCheckpoint;
}

test "weights_load refuses small-buffer tensors past their budget" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    var c: ModelConfig = .{ .hidden_size = 4, .intermediate_size = 8, .num_layers = 1, .vocab_size = 2, .num_heads = 2, .num_kv_heads = 1, .head_dim = 2, .rms_eps = 1e-6, .rope_dims = 2, .rope_theta = 1e4, .bits = 8, .attn_output_gate = false, .has_qk_norm = false, .has_qkv_bias = true };
    c.layer_kinds[0] = .full;
    const head = "{\"model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]},\"model.layers.0.self_attn.";
    const ok_qkv = "q_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[24,28]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[28,32]}";
    const bad = [_][]const u8{
        "q_proj.bias\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[32,36]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[36,40]}}",
        "q_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[16,24]},\"model.layers.0.self_attn.k_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[6],\"data_offsets\":[24,36]},\"model.layers.0.self_attn.v_proj.bias\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[36,40]}}",
        ok_qkv ++ ",\"model.layers.0.layer_scalar\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[32,36]}}",
    };
    var raw: [512]u8 = @splat(0);
    for (bad ++ [_][]const u8{ok_qkv ++ "}"}, 0..) |tail, i| {
        std.mem.writeInt(u64, raw[0..8], head.len + tail.len, .little);
        @memcpy(raw[8..][0..head.len], head);
        @memcpy(raw[8 + head.len ..][0..tail.len], tail);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = raw[0 .. 8 + head.len + tail.len + 40] });
        var ckpt = try st.Checkpoint.openDir(t.allocator, dir);
        defer ckpt.close();
        const got = checkSmallSources(&ckpt, c, "model.");
        if (i < bad.len) try t.expectError(error.InvalidCheckpoint, got) else try got;
    }
}
