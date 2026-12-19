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

/// Ergo attention kernels fix the head at 128 lanes and `ergo_inv_freq` holds 256 pairs: refuse any other width.
fn checkErgoHeadDim(c: ModelConfig) error{UnsupportedHeadDim}!void {
    if (c.arch == .ergo and c.head_dim != 128) return error.UnsupportedHeadDim;
}

pub const Methods = struct {
    pub fn init(a: std.mem.Allocator, ctx: *mtl.Context, model_dir: []const u8, opts: Options) !Model {
        const c = try ModelConfig.load(a, model_dir);
        try checkErgoHeadDim(c);
        var w = try ModelWeights.load(a, ctx, c, model_dir);
        errdefer w.deinit();
        var p = try Pipelines.compile(ctx, c.arch, w.tfq3_store != null, w.tfq5_store != null, c.moe_style == .swiglu_softmax);
        errdefer p.deinit();
        const fence = try ctx.createFence();
        errdefer fence.deinit();

        const max_rows: u32 = if (opts.max_rows != 0) opts.max_rows else if (c.arch == .nemotron_h or c.moe_style == .swiglu_softmax) 1024 else if (c.hidden_size >= 4096) 256 else 512;
        const verify_rows = @min(max_rows, 128);
        const sums_stride = ((max_rows + 15) / 16) * 16;
        const gdn_all_n = c.gdnQkvDim() + c.gdnValDim() + 2 * c.gdn_v_heads;
        const attn_qkv_n = c.maxAttnQkvOut();
        const layout = @import("model_prefill_layout.zig");
        const shared_moe = layout.sharedMoeExtent(c, w.layers);
        const max_proj_out = if (c.arch == .ergo)
            @max(@max(c.first_dense_intermediate_size, attn_qkv_n), shared_moe.inter)
        else
            @max(@max(2 * c.intermediate_size, gdn_all_n), @max(attn_qkv_n, @max(c.mambaInProjOut(), 2 * shared_moe.inter)));
        const max_act_dim = @max(@max(c.intermediate_size, c.gdnValDim()), @max(c.maxAttnOutDim(), @max(c.mambaInterDim(), shared_moe.inter)));
        const max_groups = @max(@as(usize, 1), layout.groupsForDim(@max(@max(c.hidden_size, max_act_dim), @max(c.q_lora_rank, c.kv_lora_rank))));
        const chunks: usize = (c.vocab_size + 1023) / 1024;

        const gdn_vl = try layout.gdnChecked(c, verify_rows);
        const gdn_pf_vl = try layout.gdnChecked(c, max_rows);
        const kv_sb = try layout.kvScratchChecked(c, opts.max_context, max_rows, verify_rows, max_splits);

        var m = Model{
            .a = a,
            .ctx = ctx,
            .c = c,
            .w = w,
            .p = p,
            .fence = fence,
            .max_rows = max_rows,
            .verify_rows = verify_rows,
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
            .gdn_prefill_buf = undefined,
            .gdn_pf_vl = gdn_pf_vl,
            .gdn_state_buf = undefined,
            .gdn_hist_buf = undefined,
            .gdn_hist_alt_buf = undefined,
            .k_cache_buf = undefined,
            .v_cache_buf = undefined,
            .gdn_state_stride = align256(c.gdn_v_heads * c.gdn_v_dim * c.gdn_k_dim * 4),
            .gdn_hist_stride = align256(3 * c.gdnQkvDim() * 2),
            .kv_layer_stride = kv_sb.kv_layer_stride,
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
            .ergo_local_ring_size = kv_sb.ergo_local_ring_size,
            .ergo_local_kv_stride = kv_sb.ergo_local_kv_stride,
            .splice_idx_buf = undefined,
            .mamba_state_stride = align256(c.mamba_num_heads * c.mamba_head_dim * c.ssm_state_size * 4),
            .mamba_hist_stride = align256(3 * c.mambaConvDim() * 2),
        };
        errdefer m.freeScratch();

        m.tokens_buf = try m.allocScratch(max_rows * 4);
        m.h_buf = try m.allocScratchPrivate(@as(usize, max_rows) * c.hidden_size * 2);
        m.normed_buf = try m.allocScratchPrivate(@as(usize, max_rows) * c.hidden_size * 2);
        m.sums_buf = try m.allocScratchPrivate(max_groups * sums_stride * 4);
        m.proj_big_buf = try m.allocScratchPrivate(@as(usize, max_rows) * max_proj_out * 2);
        m.delta_buf = try m.allocScratchPrivate(@as(usize, max_rows) * c.hidden_size * 2);
        m.act_buf = try m.allocScratchPrivate(@as(usize, max_rows) * max_act_dim * 2);

        m.gdn_scan_out_buf = try m.allocScratchPrivate(@max(@as(usize, 256), @as(usize, max_rows) * c.gdnValDim() * 2));
        if (c.arch == .qwen35_hybrid and p.gdn_chunk_wy_nax != null and p.gdn_chunk_recur_nax != null and max_rows >= 32 and c.gdn_k_dim == 128 and c.gdn_v_dim == 128) {
            const gcl = owner_mod.gdnChunkNaxLayout(@intCast(c.gdn_k_heads), @intCast(c.gdn_v_heads), max_rows);
            m.gdn_chunk_scr_buf = try m.allocScratchPrivate(gcl.bytes);
        }
        m.conv_windows_buf = try m.allocScratch(@as(usize, max_rows) * 16);
        m.scan_steps_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.keep_rows_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const rope_pairs = @max(@as(usize, 32), @max(c.rope_dims / 2, c.maxHeadDim() / 2));
        const local_rope_pairs = @max(@as(usize, 32), c.head_dim / 2);
        m.attn_q_buf = try m.allocScratchPrivate(kv_sb.attn_q_bytes);
        m.inv_freq_buf = try m.allocScratch(if (c.arch == .ergo) @as(usize, max_rows) * rope_pairs * 8 else rope_pairs * 4);
        m.inv_freq_local_buf = try m.allocScratch(local_rope_pairs * 4);
        m.positions_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.kv_slots_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.seq_lens_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.tree_masks_buf = try m.allocScratch(@as(usize, verify_rows) * 16);
        m.partial_acc_buf = try m.allocScratchPrivate(kv_sb.partial_acc_bytes);
        m.partial_ml_buf = try m.allocScratchPrivate(kv_sb.partial_ml_bytes);
        m.kv_tmp_k_buf = try m.allocScratchPrivate(kv_sb.kv_tmp_bytes);
        m.kv_tmp_v_buf = try m.allocScratchPrivate(kv_sb.kv_tmp_bytes);

        // Batched logits & argmax buffers (sized for verify_rows <= 128; prefill writes only 1 row!)
        const argmax_slots = @max(@as(usize, verify_rows) * chunks, w.lm_head.tiles32());
        m.logits_buf = try m.allocScratch(@as(usize, verify_rows) * c.vocab_size * 2);
        m.argmax_val_buf = try m.allocScratchPrivate(argmax_slots * 4);
        m.argmax_idx_buf = try m.allocScratchPrivate(argmax_slots * 4);
        m.out_tok_buf = try m.allocScratch(@as(usize, max_rows) * 4);
        m.out_val_buf = try m.allocScratch(@as(usize, max_rows) * 4);

        const n_lin = c.numLinearLayers();
        m.gdn_verify_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * gdn_vl.layer_stride));
        m.gdn_prefill_buf = try m.allocScratch(@max(@as(usize, 256), if (n_lin > 0) gdn_pf_vl.layer_stride else 0));
        m.gdn_state_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_state_stride));
        m.gdn_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.gdn_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_lin * m.gdn_hist_stride));
        m.k_cache_buf = try m.allocScratch(kv_sb.kv_cache_bytes);
        m.v_cache_buf = try m.allocScratch(kv_sb.kv_cache_bytes);

        const n_mamba = c.numMambaLayers();
        const is_nem = (c.arch == .nemotron_h);
        const is_ergo = (c.arch == .ergo);
        const moe_sb = try layout.moeScratchWithSharedChecked(c, max_rows, shared_moe.has_shared);
        m.mamba_state_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_state_stride));
        m.mamba_hist_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_hist_alt_buf = try m.allocScratch(@max(@as(usize, 256), n_mamba * m.mamba_hist_stride));
        m.mamba_conv_out_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaConvDim() * 2 else 0));
        m.mamba_ssm_out_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (is_nem) @as(usize, max_rows) * c.mambaInterDim() * 2 else 0));
        m.moe_logits_buf = try m.allocScratchPrivate(moe_sb.logits);
        m.moe_inds_buf = try m.allocScratchPrivate(moe_sb.inds);
        m.moe_weights_buf = try m.allocScratchPrivate(moe_sb.weights);
        m.moe_act_buf = try m.allocScratchPrivate(moe_sb.act);
        m.moe_out_buf = try m.allocScratchPrivate(moe_sb.out);
        m.moe_offsets_buf = try m.allocScratchPrivate(moe_sb.offsets);
        m.moe_counts_buf = try m.allocScratchPrivate(moe_sb.counts);
        m.moe_buckets_buf = try m.allocScratchPrivate(moe_sb.buckets);
        m.moe_x_buf = try m.allocScratchPrivate(moe_sb.x);
        m.moe_sums_buf = try m.allocScratchPrivate(moe_sb.sums);
        m.moe_shared_gate_buf = try m.allocScratchPrivate(moe_sb.shared_gate);
        m.moe_shared_out_buf = try m.allocScratchPrivate(moe_sb.shared_out);
        m.mla_q_raw_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_q_norm_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (c.use_mla and c.q_lora_rank > 0) @as(usize, max_rows) * c.q_lora_rank * 2 else 0));
        m.mla_kv_a_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.mlaKvAOut() * 2 else 0));
        m.mla_kv_lat_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.kv_lora_rank * 2 else 0));
        m.mla_kpe_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (c.use_mla) @as(usize, max_rows) * c.qk_rope_head_dim * 2 else 0));
        m.lfm_hist_buf = try m.allocScratch(@max(@as(usize, 256), c.numShortConvLayers() * m.lfm_hist_stride));
        m.ergo_res_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.hidden_size * 4 else 0));
        m.ergo_expert_f32_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (is_ergo) @as(usize, max_rows) * c.num_experts_per_tok * c.hidden_size * 4 else 0));
        m.ergo_moe_tiles_buf = try m.allocScratchPrivate(@max(@as(usize, 256), if (is_ergo) tfq5_mod.moeMaxTilesUsize(max_rows, c.num_experts_per_tok, c.n_routed_experts) * @sizeOf(tfq5_mod.MoeTile) else 0));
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
            m.tfq3_xrot_buf = try m.allocScratchPrivate(@as(usize, max_rows) * max_tfq3_k * 2);
            const max_yr_n: usize = @max(@as(usize, 4096), @min(max_proj_out, 16384));
            m.tfq3_yr_elems = 8 * 4 * max_yr_n;
            m.tfq3_yr_buf = try m.allocScratchPrivate(m.tfq3_yr_elems * 4);
        }

        // Precompute f64 RoPE inverse frequencies (default, Llama 3, linear, YaRN, and Gemma 3-4 dual/proportional)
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
        if (is_ergo) {
            owner_mod.ergo_mod.fillInvFreq(m.ergo_inv_freq[0 .. c.head_dim / 2], c.head_dim, c.rope_theta);
        }

        @import("lbf11.zig").packModelWeights(ctx, &m.w);
        ctx.commitResidency();
        m.reset();
        return m;
    }
};

test "model init: an ergo checkpoint whose head is not 128 wide refuses before any weight loads" {
    var c: ModelConfig = .{
        .arch = .ergo,
        .hidden_size = 2048,
        .intermediate_size = 5632,
        .num_layers = 4,
        .vocab_size = 151936,
        .num_heads = 16,
        .num_kv_heads = 4,
        .head_dim = 128,
        .rms_eps = 1e-6,
        .rope_dims = 128,
        .rope_theta = 1e6,
    };
    try checkErgoHeadDim(c);
    for ([_]usize{ 0, 64, 256, 514, 1024 }) |hd| {
        c.head_dim = hd;
        try std.testing.expectError(error.UnsupportedHeadDim, checkErgoHeadDim(c));
    }
    c.arch = .qwen35_hybrid;
    c.head_dim = 256;
    try checkErgoHeadDim(c);
    c.arch = .qwen2_dense;
    c.head_dim = 64;
    try checkErgoHeadDim(c);
}
