//! model: init in their own module.
const owner_mod = @import("model.zig");
const tfq5_mod = @import("tfq5.zig");
const GdnVerifyLayout = owner_mod.GdnVerifyLayout;
const Model = owner_mod.Model;
const ModelConfig = owner_mod.ModelConfig;
const ModelWeights = owner_mod.ModelWeights;
const Options = owner_mod.Options;
const Pipelines = owner_mod.Pipelines;
const align256 = owner_mod.align256;
const mtl = owner_mod.mtl;
const std = owner_mod.std;
const tap_layers = owner_mod.tap_layers;
const allocScratch = owner_mod.Model.allocScratch;
const deinit = owner_mod.Model.deinit;
const freeScratch = owner_mod.Model.freeScratch;
const max_splits = owner_mod.Model.max_splits;
const reset = owner_mod.Model.reset;

pub const Methods = struct {
    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, opts: Options) !Model {
        const c = try ModelConfig.load(a, model_dir);
        var w = try ModelWeights.load(a, ctx, c, model_dir);
        errdefer w.deinit();
        var p = try Pipelines.compile(ctx, c.arch, w.tfq3_store != null, w.tfq5_store != null, c.moe_style == .swiglu_softmax);
        errdefer p.deinit();
        const fence = try ctx.createFence();
        errdefer fence.deinit();

        const max_rows = opts.max_rows;
        const sums_stride = ((max_rows + 15) / 16) * 16;
        const gdn_all_n = c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads;
        const attn_qkv_n = c.maxAttnQkvOut();
        const max_proj_out = if (c.arch == .ergo)
            @max(@max(c.first_dense_intermediate_size, attn_qkv_n), c.moe_shared_intermediate_size)
        else
            @max(@max(2 * c.intermediate_size, gdn_all_n), @max(attn_qkv_n, @max(c.mambaInProjOut(), 2 * c.moe_shared_intermediate_size)));
        const max_act_dim = @max(@max(c.intermediate_size, c.gdnValDim()), @max(c.maxAttnOutDim(), @max(c.mambaInterDim(), c.moe_shared_intermediate_size)));
        const max_groups = @max(@as(usize, 1), @max(@max(c.hidden_size, max_act_dim), @max(c.q_lora_rank, c.kv_lora_rank)) / 64);
        const chunks: usize = (c.vocab_size + 1023) / 1024;

        // Per-linear-layer verify cache layout
        var vl_off: usize = 0;
        const q_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnKeyDim() * 2);
        const k_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnKeyDim() * 2);
        const v_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnValDim() * 2);
        const decay_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdn_v_heads * 4);
        const mix_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdn_v_heads * 2);
        const qkv_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnQkvDim() * 2);
        const corr_off = vl_off;
        vl_off += align256(@as(usize, max_rows) * c.gdnValDim() * 4);
        const gdn_vl = GdnVerifyLayout{
            .q_off = q_off,
            .k_off = k_off,
            .v_off = v_off,
            .decay_off = decay_off,
            .mix_off = mix_off,
            .qkv_off = qkv_off,
            .corr_off = corr_off,
            .layer_stride = vl_off,
        };

        var m = Model{
            .a = a,
            .ctx = ctx,
            .c = c,
            .w = w,
            .p = p,
            .fence = fence,
            .max_rows = max_rows,
            .max_context = opts.max_context,
            .sums_stride = sums_stride,
            .gu_parts = if (opts.gu_parts != 0) opts.gu_parts else if (c.hidden_size >= 4096) 4 else 1,
            .commit_every = if (ctx.isMetal4() and c.num_layers >= 48) 8 else c.num_layers,
            .capture_taps = opts.capture_taps,
            .tokens_buf = undefined,
            .h_buf = undefined,
            .normed_buf = undefined,
            .sums_buf = undefined,
            .proj_big_buf = undefined,
            .delta_buf = undefined,
            .act_buf = undefined,
            .gdn_scan_out_buf = undefined,
            .conv_windows_buf = undefined,
            .scan_steps_buf = undefined,
            .keep_rows_buf = undefined,
            .attn_q_buf = undefined,
            .inv_freq_buf = undefined,
            .inv_freq_local_buf = undefined,
            .positions_buf = undefined,
            .kv_slots_buf = undefined,
            .seq_lens_buf = undefined,
            .tree_masks_buf = undefined,
            .partial_acc_buf = undefined,
            .partial_ml_buf = undefined,
            .kv_tmp_k_buf = undefined,
            .kv_tmp_v_buf = undefined,
            .logits_buf = undefined,
            .argmax_val_buf = undefined,
            .argmax_idx_buf = undefined,
            .out_tok_buf = undefined,
            .out_val_buf = undefined,
            .gdn_verify_buf = undefined,
            .gdn_vl = gdn_vl,
            .gdn_state_buf = undefined,
            .gdn_hist_buf = undefined,
            .gdn_hist_alt_buf = undefined,
            .k_cache_buf = undefined,
            .v_cache_buf = undefined,
            .gdn_state_stride = align256(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4),
            .gdn_hist_stride = align256(3 * c.gdnQkvDim() * 2),
            .kv_layer_stride = align256(@as(usize, opts.max_context) * c.maxKvWidth() * 2),
            .mamba_state_buf = undefined,
            .mamba_hist_buf = undefined,
            .mamba_hist_alt_buf = undefined,
            .mamba_conv_out_buf = undefined,
            .mamba_ssm_out_buf = undefined,
            .moe_logits_buf = undefined,
            .moe_inds_buf = undefined,
            .moe_weights_buf = undefined,
            .moe_act_buf = undefined,
            .moe_out_buf = undefined,
            .moe_offsets_buf = undefined,
            .moe_counts_buf = undefined,
            .moe_buckets_buf = undefined,
            .moe_x_buf = undefined,
            .moe_sums_buf = undefined,
            .moe_shared_gate_buf = undefined,
            .moe_shared_out_buf = undefined,
            .mla_q_raw_buf = undefined,
            .mla_q_norm_buf = undefined,
            .mla_kv_a_buf = undefined,
            .mla_kv_lat_buf = undefined,
            .mla_kpe_buf = undefined,
            .lfm_hist_buf = undefined,
            .lfm_hist_stride = align256(@max(@as(usize, 1), c.conv_l_cache -| 1) * c.hidden_size * 2),
            .ergo_res_buf = undefined,
            .ergo_expert_f32_buf = undefined,
            .ergo_moe_tiles_buf = undefined,
            .ergo_local_k_buf = undefined,
            .ergo_local_v_buf = undefined,
            .ergo_local_ring_size = if (c.arch == .ergo) @intCast(c.local_attention_window + max_rows) else 0,
            .ergo_local_kv_stride = if (c.arch == .ergo) align256((c.local_attention_window + max_rows) * c.kvProjOut() * 2) else 0,
            .splice_idx_buf = undefined,
            .mamba_state_stride = align256(c.mamba_num_heads * c.mamba_head_dim * c.ssm_state_size * 4),
            .mamba_hist_stride = align256(3 * c.mambaConvDim() * 2),
        };
        errdefer m.freeScratch();

        m.tokens_buf = try m.allocScratch(max_rows * 4);
        m.h_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.normed_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.sums_buf = try m.allocScratch(max_groups * sums_stride * 4);
        m.proj_big_buf = try m.allocScratch(@as(usize, max_rows) * max_proj_out * 2);
        m.delta_buf = try m.allocScratch(@as(usize, max_rows) * c.hidden_size * 2);
        m.act_buf = try m.allocScratch(@as(usize, max_rows) * max_act_dim * 2);

        m.gdn_scan_out_buf = try m.allocScratch(@max(@as(usize, 256), @as(usize, max_rows) * c.gdnValDim() * 2));
        m.conv_windows_buf = try m.allocScratch(@as(usize, max_rows) * 16);
        m.scan_steps_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.keep_rows_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const rope_pairs = @max(@as(usize, 32), @max(c.rope_dims / 2, c.maxHeadDim() / 2));
        const local_rope_pairs = @max(@as(usize, 32), c.head_dim / 2);
        m.attn_q_buf = try m.allocScratch(@as(usize, max_rows) * c.maxAttnOutDim() * 2);
        m.inv_freq_buf = try m.allocScratch(if (c.arch == .ergo) @as(usize, max_rows) * rope_pairs * 8 else rope_pairs * 4);
        m.inv_freq_local_buf = try m.allocScratch(local_rope_pairs * 4);
        m.positions_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.kv_slots_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.seq_lens_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.tree_masks_buf = try m.allocScratch(@as(usize, max_rows) * 16);
        m.partial_acc_buf = try m.allocScratch(@as(usize, max_splits) * c.maxAttnOutDim() * 4);
        m.partial_ml_buf = try m.allocScratch(@as(usize, max_splits) * c.num_heads * 8);
        m.kv_tmp_k_buf = try m.allocScratch(@as(usize, max_rows) * c.maxKvWidth() * 2);
        m.kv_tmp_v_buf = try m.allocScratch(@as(usize, max_rows) * c.maxKvWidth() * 2);

        // Batched logits & argmax buffers (large enough for fused qmv_1_argmax vocab tiles too)
        const argmax_slots = @max(@as(usize, max_rows) * chunks, w.lm_head.tiles32());
        m.logits_buf = try m.allocScratch(@as(usize, max_rows) * c.vocab_size * 2);
        m.argmax_val_buf = try m.allocScratch(argmax_slots * 4);
        m.argmax_idx_buf = try m.allocScratch(argmax_slots * 4);
        m.out_tok_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.out_val_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const n_lin = c.numLinearLayers();
        const n_full = if (c.arch == .ergo) c.numErgoGlobalLayers() else c.numFullLayers();
        m.gdn_verify_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * gdn_vl.layer_stride));
        m.gdn_state_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_state_stride));
        m.gdn_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.gdn_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.k_cache_buf = try m.allocScratch(@max(@as(usize, 256), n_full * m.kv_layer_stride));
        m.v_cache_buf = try m.allocScratch(@max(@as(usize, 256), n_full * m.kv_layer_stride));

        const n_mamba = c.numMambaLayers();
        const is_nem = (c.arch == .nemotron_h);
        const is_ergo = (c.arch == .ergo);
        const has_moe_any = is_nem or is_ergo or (c.moe_style == .swiglu_softmax);
        m.mamba_state_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_state_stride));
        m.mamba_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_conv_out_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaConvDim() * 2 else 0));
        m.mamba_ssm_out_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaInterDim() * 2 else 0));
        m.moe_logits_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.n_routed_experts * 4 else 0));
        m.moe_inds_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        m.moe_weights_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        m.moe_act_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * c.moe_intermediate_size * 2 else 0));
        m.moe_out_buf = try m.allocScratch(@max(@as(usize, 256), if (has_moe_any) @as(usize, max_rows) * c.num_experts_per_tok * c.hidden_size * 2 else 0));
        m.moe_offsets_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) c.n_routed_experts * 4 else 0));
        m.moe_counts_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem) c.n_routed_experts * 4 else 0));
        m.moe_buckets_buf = try m.allocScratch(@max(@as(usize, 256), if (is_nem or is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * 4 else 0));
        const max_moe_slots: usize = if (is_nem) @as(usize, max_rows) * c.num_experts_per_tok else 0;
        const max_moe_sums_stride: usize = ((max_moe_slots + 15) / 16) * 16;
        const max_moe_g: usize = @max(c.hidden_size, c.moe_intermediate_size) / 64;
        m.moe_x_buf = try m.allocScratch(@max(@as(usize, 256), max_moe_slots * c.hidden_size * 2));
        m.moe_sums_buf = try m.allocScratch(@max(@as(usize, 256), max_moe_g * max_moe_sums_stride * 4));
        m.moe_shared_gate_buf = try m.allocScratch(@max(@as(usize, 256), @as(usize, max_rows) * 4));
        m.moe_shared_out_buf = try m.allocScratch(@max(@as(usize, 256), if ((c.moe_style == .swiglu_softmax or is_ergo) and c.has_shared_expert) @as(usize, max_rows) * c.hidden_size * 2 else 0));
        m.mla_q_raw_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_q_norm_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_kv_a_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.mlaKvAOut() * 2 else 0));
        m.mla_kv_lat_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.kv_lora_rank * 2 else 0));
        m.mla_kpe_buf = try m.allocScratch(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.qk_rope_head_dim * 2 else 0));
        m.lfm_hist_buf = try m.allocScratch(@max(@as(usize, 256), c.numShortConvLayers() * m.lfm_hist_stride));
        m.ergo_res_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.hidden_size * 4 else 0));
        m.ergo_expert_f32_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * c.hidden_size * 4 else 0));
        m.ergo_moe_tiles_buf = try m.allocScratch(@max(@as(usize, 256), if (is_ergo) tfq5_mod.moeMaxTilesUsize(max_rows, c.num_experts_per_tok, c.n_routed_experts) * @sizeOf(tfq5_mod.MoeTile) else 0));
        const n_ergo_local = c.numErgoLocalLayers();
        m.ergo_local_k_buf = try m.allocScratch(@max(@as(usize, 256), n_ergo_local * m.ergo_local_kv_stride));
        m.ergo_local_v_buf = try m.allocScratch(@max(@as(usize, 256), n_ergo_local * m.ergo_local_kv_stride));
        m.splice_idx_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        if (opts.capture_taps) {
            m.taps_layer_stride = align256(@as(usize, max_rows) * c.hidden_size * 2);
            m.taps_buf = try m.allocScratch(tap_layers.len * m.taps_layer_stride);
        }

        if (m.w.tfq3_store != null) {
            const max_tfq3_k = @max(c.hidden_size, max_act_dim);
            m.tfq3_xrot_buf = try m.allocScratch(@as(usize, max_rows) * max_tfq3_k * 2);
            const max_yr_n: usize = @max(@as(usize, 4096), @min(max_proj_out, 16384));
            m.tfq3_yr_elems = 8 * 4 * max_yr_n;
            m.tfq3_yr_buf = try m.allocScratch(m.tfq3_yr_elems * 4);
        }

        // Precompute exact f64 RoPE inverse frequencies (default / Llama 3 piecewise / linear / YaRN / Gemma 3-4 dual & proportional RoPE)
        const inv_f = m.inv_freq_buf.slice(f32, rope_pairs);
        if (c.is_gemma4) {
            const gdim: f64 = @floatFromInt(c.maxHeadDim());
            const g_rot_pairs: usize = @intFromFloat(@round(gdim * c.global_partial_rotary / 2.0));
            for (0..rope_pairs) |i| {
                if (i < g_rot_pairs) {
                    const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / gdim;
                    inv_f[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_theta, exp_arg));
                } else {
                    inv_f[i] = 0.0; // Proportional RoPE leaves unrotated pairs unchanged!
                }
            }
        } else {
            const rdims: f64 = @floatFromInt(@max(@as(usize, 2), c.rope_dims));
            for (0..rope_pairs) |i| {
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
                        // Standard HF / DeepSeek YaRN correction range in dimension index space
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
                inv_f[i] = @floatCast(freq);
            }
        }
        // Local sliding-window RoPE inverse frequencies (Gemma 3 & Gemma 4)
        const inv_f_loc = m.inv_freq_local_buf.slice(f32, local_rope_pairs);
        const ldims: f64 = @floatFromInt(@max(@as(usize, 2), c.head_dim));
        for (0..local_rope_pairs) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / ldims;
            inv_f_loc[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_local_theta, exp_arg));
        }

        ctx.commitResidency();
        m.reset();
        return m;
    }
};
