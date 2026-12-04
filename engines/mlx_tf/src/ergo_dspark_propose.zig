//! Context tap projection and block-8 proposal for Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const mtl = owner_mod.mtl;
const BufferRef = owner_mod.BufferRef;
const Pipeline = owner_mod.Pipeline;
const DsLinear = owner_mod.DsLinear;
const DsRowSumsParams = owner_mod.DsRowSumsParams;
const DsNormParams = owner_mod.DsNormParams;
const DsPrepParams = owner_mod.DsPrepParams;
const DsAttnParams = owner_mod.DsAttnParams;
const DsSwigluParams = owner_mod.DsSwigluParams;
const DsMarkovParams = owner_mod.DsMarkovParams;
const DsConfParams = owner_mod.DsConfParams;
const DraftProposal = owner_mod.DraftProposal;
const ErgoDspark = owner_mod.ErgoDspark;
const draft_mod = @import("drafter.zig");
const ArgmaxParams = @import("model_params.zig").ArgmaxParams;

pub const Methods = struct {
    pub fn absorbRows(self: *ErgoDspark, rows: []const u32) void {
        const row_bytes: usize = @as(usize, self.c.hidden_size) * 2;
        const tap_stride: usize = @as(usize, self.tap_width) * 2;
        const dst_ring = self.ring_buf.ptr;
        for (rows) |r| {
            const slot: usize = @intCast(self.committed_end % self.ring_size);
            const dst = dst_ring + slot * tap_stride;
            for (0..self.c.num_target_taps) |tp| {
                const src_slice = self.target.tapRowBf16(tp, r);
                const src_bytes: [*]const u8 = @ptrCast(src_slice.ptr);
                @memcpy(dst[tp * row_bytes ..][0..row_bytes], src_bytes[0..row_bytes]);
            }
            self.committed_end += 1;
        }
    }

    pub fn absorbContiguous(self: *ErgoDspark, count: usize) void {
        var rows: [128]u32 = undefined;
        var off: usize = 0;
        while (off < count) {
            const n = @min(count - off, rows.len);
            for (0..n) |i| rows[i] = @intCast(off + i);
            self.absorbRows(rows[0..n]);
            off += n;
        }
    }

    pub fn dispatchLinear(self: *const ErgoDspark, enc: *mtl.Encoder, x: BufferRef, w: DsLinear, sums: BufferRef, y: BufferRef, rows: u32) void {
        switch (w) {
            .bf16 => |bm| {
                self.target.dispatchBf16(enc, x, bm, y, bm.k, bm.n, rows, false);
            },
            .qk4 => |qm| {
                const total_tiles = qm.tiles();
                if (self.target.p.has_tensor_ops) {
                    const pso: Pipeline = if (rows <= 16)
                        self.target.p.qk_16.?
                    else if (rows <= 32)
                        self.target.p.qk_32.?
                    else if (rows <= 48)
                        self.target.p.qk_48.?
                    else
                        self.target.p.qk_32.?;
                    const m_tiles: u32 = if (rows <= 48) 1 else (rows + 31) / 32;
                    enc.setPipeline(pso);
                    enc.setRef(x, 0);
                    enc.setRef(qm.ref, 1);
                    enc.setRef(sums, 2);
                    enc.setRef(y, 3);
                    enc.setValue(draft_mod.QkParams{
                        .M = @intCast(rows),
                        .K = @intCast(qm.k),
                        .N = @intCast(qm.n),
                        .G = @intCast(qm.groups()),
                        .first_row = 0,
                        .sums_stride = @intCast(ErgoDspark.sums_stride),
                        .tile_first = 0,
                    }, 4);
                    enc.dispatchGroups(.{ .width = m_tiles, .height = total_tiles, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    return;
                }
                var first_row: u32 = 0;
                while (first_row < rows) {
                    const step_rows: u32 = @min(rows - first_row, 16);
                    const pso: Pipeline = if (step_rows <= 8) self.target.p.qmm_simd_8 else self.target.p.qmm_simd_16;
                    enc.setPipeline(pso);
                    enc.setRef(x, 0);
                    enc.setRef(qm.ref, 1);
                    enc.setRef(sums, 2);
                    enc.setRef(y, 3);
                    enc.setValue(draft_mod.QkParams{
                        .M = @intCast(step_rows),
                        .K = @intCast(qm.k),
                        .N = @intCast(qm.n),
                        .G = @intCast(qm.groups()),
                        .first_row = @intCast(first_row),
                        .sums_stride = @intCast(ErgoDspark.sums_stride),
                        .tile_first = 0,
                    }, 4);
                    enc.dispatchGroups(.{ .width = total_tiles, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
                    first_row += step_rows;
                }
            },
        }
    }

    fn encodeContextChunk(self: *ErgoDspark, enc: *mtl.Encoder, slot_start: u32, first_pos: u32, n_rows: u32) void {
        const H = self.c.hidden_size;
        const tap_stride: usize = @as(usize, self.tap_width) * 2;
        const ring_ref = self.ring_buf.view(@as(usize, slot_start) * tap_stride);

        if (!self.opts.bf16_weights) {
            enc.setPipeline(self.p_row_sums);
            enc.setRef(ring_ref, 0);
            enc.setBuffer(self.ctx_sums_buf, 0, 1);
            enc.setValue(DsRowSumsParams{ .rows = n_rows, .width = self.tap_width, .sums_stride = ErgoDspark.sums_stride }, 2);
            enc.dispatchGroups(.{ .width = self.tap_width / 64, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
        self.dispatchLinear(enc, ring_ref, self.fc, self.ctx_sums_buf.view(0), self.ctx_h_buf.view(0), n_rows);
        enc.barrier();

        enc.setPipeline(self.p_rmsnorm_sums);
        enc.setBuffer(self.ctx_h_buf, 0, 0);
        enc.setBuffer(self.ctx_h_buf, 0, 1);
        enc.setRef(self.hidden_norm, 2);
        enc.setBuffer(self.ctx_normed_buf, 0, 3);
        enc.setBuffer(self.ctx_sums_buf, 0, 4);
        enc.setValue(DsNormParams{
            .rows = n_rows,
            .hidden = H,
            .sums_stride = if (self.opts.bf16_weights) 0 else ErgoDspark.sums_stride,
            .add_res = 0,
            .eps = self.c.rms_norm_eps,
        }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = n_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const kv_layer_bytes: usize = @as(usize, self.ring_size) * self.kv_width * 2;
        for (0..self.c.num_layers) |li| {
            self.dispatchLinear(enc, self.ctx_normed_buf.view(0), self.layers[li].kv_ctx, self.ctx_sums_buf.view(0), self.proj_big_buf.view(0), n_rows);
            enc.barrier();

            const k_ref = self.ctx_kv_buf.view((2 * li) * kv_layer_bytes);
            const v_ref = self.ctx_kv_buf.view((2 * li + 1) * kv_layer_bytes);
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(self.layers[li].q_norm, 1);
            enc.setRef(self.layers[li].k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setRef(k_ref, 5);
            enc.setRef(v_ref, 6);
            enc.setValue(DsPrepParams{
                .rows = n_rows,
                .num_heads = self.c.num_heads,
                .num_kv_heads = self.c.num_kv_heads,
                .qkv_stride = 2 * self.kv_width,
                .is_ctx = 1,
                .base_pos = first_pos,
                .ring_size = self.ring_size,
                .eps = self.c.rms_norm_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = self.c.num_kv_heads, .height = n_rows, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();
        }
    }

    pub fn flushBacklog(self: *ErgoDspark) !void {
        if (self.committed_end <= self.ctx_end) return;
        const win: u64 = self.ring_size;
        if (self.committed_end > self.ctx_end + win) {
            self.ctx_end = self.committed_end - win;
            self.ctx_begin = self.ctx_end;
        }
        while (self.ctx_end < self.committed_end) {
            const slot: u32 = @intCast(self.ctx_end % self.ring_size);
            const rem: u32 = @intCast(self.committed_end - self.ctx_end);
            const til_wrap: u32 = self.ring_size - slot;
            const n: u32 = @min(@min(rem, til_wrap), ErgoDspark.max_ctx_batch);

            var cb = self.ctx.beginCommandBuffer();
            var enc = cb.beginCompute();
            encodeContextChunk(self, &enc, slot, @intCast(self.ctx_end), n);
            enc.end();
            cb.commit();
            try self.ctx.waitIdle();

            self.ctx_end += n;
            if (self.ctx_end > self.ctx_begin + win) {
                self.ctx_begin = self.ctx_end - win;
            }
        }
    }

    pub fn proposeBlock(self: *ErgoDspark, pending_token: u32, conf_threshold: ?f32) !DraftProposal {
        try self.flushBacklog();

        const B: u32 = self.c.block_size;
        const H: u32 = self.c.hidden_size;
        const I: u32 = self.c.intermediate_size;
        const V: u32 = self.c.vocab_size;
        const base_pos: u32 = @intCast(self.ctx_end);

        const toks = self.tokens_buf.slice(u32, B);
        toks[0] = pending_token;
        for (1..B) |r| toks[r] = self.c.mask_token_id;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // 1. Shared target embeddings for [pending_token, mask, ..., mask]
        self.target.dispatchEmbed(&enc, self.tokens_buf.view(0), self.h_buf.view(0), B);
        enc.barrier();

        const kv_layer_bytes: usize = @as(usize, self.ring_size) * self.kv_width * 2;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.c.head_dim)));
        const sums_str: u32 = if (self.opts.bf16_weights) 0 else ErgoDspark.sums_stride;

        // 2. Qwen3-style sliding-window draft layers
        for (0..self.c.num_layers) |li| {
            const dl = self.layers[li];

            enc.setPipeline(self.p_rmsnorm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(dl.input_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(DsNormParams{ .rows = B, .hidden = H, .sums_stride = sums_str, .add_res = 0, .eps = self.c.rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(&enc, self.normed_buf.view(0), dl.qkv, self.sums_buf.view(0), self.proj_big_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(dl.q_norm, 1);
            enc.setRef(dl.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(self.k_block_buf, 0, 5);
            enc.setBuffer(self.v_block_buf, 0, 6);
            enc.setValue(DsPrepParams{
                .rows = B,
                .num_heads = self.c.num_heads,
                .num_kv_heads = self.c.num_kv_heads,
                .qkv_stride = self.q_width + 2 * self.kv_width,
                .is_ctx = 0,
                .base_pos = base_pos,
                .ring_size = self.ring_size,
                .eps = self.c.rms_norm_eps,
            }, 7);
            enc.dispatchGroups(.{ .width = self.c.num_heads + self.c.num_kv_heads, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            const k_ctx = self.ctx_kv_buf.view((2 * li) * kv_layer_bytes);
            const v_ctx = self.ctx_kv_buf.view((2 * li + 1) * kv_layer_bytes);
            enc.setPipeline(self.p_sw_attn);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setRef(k_ctx, 1);
            enc.setRef(v_ctx, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(DsAttnParams{
                .block_rows = B,
                .num_heads = self.c.num_heads,
                .num_kv_heads = self.c.num_kv_heads,
                .ctx_begin = @intCast(self.ctx_begin),
                .ctx_end = @intCast(self.ctx_end),
                .ring_size = self.ring_size,
                .sums_stride = sums_str,
                .scale = attn_scale,
            }, 7);
            enc.dispatchGroups(.{ .width = self.c.num_heads, .height = B, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(&enc, self.act_buf.view(0), dl.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_rmsnorm_sums);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(dl.post_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(DsNormParams{ .rows = B, .hidden = H, .sums_stride = sums_str, .add_res = 1, .eps = self.c.rms_norm_eps }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = B, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(&enc, self.normed_buf.view(0), dl.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_swiglu_sums);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setBuffer(self.act_buf, 0, 1);
            enc.setBuffer(self.sums_buf, 0, 2);
            enc.setValue(DsSwigluParams{ .rows = B, .inter = I, .sums_stride = sums_str }, 3);
            enc.dispatchGroups(.{ .width = I / 64, .height = B, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchLinear(&enc, self.act_buf.view(0), dl.down, self.sums_buf.view(0), self.delta_buf.view(0), B);
            enc.barrier();

            enc.setPipeline(self.p_add_bf16);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setValue(@as(u32, B * H), 2);
            enc.dispatchThreads(.{ .width = B * H, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 3. Final RMSNorm & shared target lm_head on the gamma = B - 1 masked rows (rows 1..B-1)
        const gamma: u32 = B - 1;
        const masked_h = self.h_buf.view(@as(usize, H) * 2);
        enc.setPipeline(self.p_rmsnorm_sums);
        enc.setRef(masked_h, 0);
        enc.setBuffer(self.delta_buf, 0, 1);
        enc.setRef(self.final_norm, 2);
        enc.setBuffer(self.normed_buf, 0, 3);
        enc.setBuffer(self.sums_buf, 0, 4);
        enc.setValue(DsNormParams{ .rows = gamma, .hidden = H, .sums_stride = 0, .add_res = 0, .eps = self.c.rms_norm_eps }, 5);
        enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        self.target.dispatchQkPub(&enc, self.normed_buf.view(0), self.target.w.lm_head, self.sums_buf.view(0), self.logits_buf.view(0), gamma, 1);
        enc.barrier();

        // Seed out_tok_buf[0] = pending_token; draft picks land in out_tok_buf[1..B]
        const out_toks_init = self.out_tok_buf.slice(u32, B);
        out_toks_init[0] = pending_token;

        const chunks: u32 = (V + 1023) / 1024;
        if (self.markov_w1 != null and self.markov_w2 != null) {
            // Sequential VanillaMarkov chain: argmax_v(base_logits[s, v] + w2[v] . w1[prev])
            for (0..gamma) |step| {
                const mp = DsMarkovParams{
                    .vocab = V,
                    .rank = self.c.markov_rank,
                    .chunks = chunks,
                    .step_idx = @intCast(step),
                };
                enc.setPipeline(self.p_markov_stage1);
                enc.setBuffer(self.logits_buf, 0, 0);
                enc.setRef(self.markov_w1.?, 1);
                enc.setRef(self.markov_w2.?, 2);
                enc.setBuffer(self.out_tok_buf, 0, 3);
                enc.setBuffer(self.argmax_val_buf, 0, 4);
                enc.setBuffer(self.argmax_idx_buf, 0, 5);
                enc.setValue(mp, 6);
                enc.dispatchGroups(.{ .width = chunks, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();

                enc.setPipeline(self.p_markov_stage2);
                enc.setBuffer(self.argmax_val_buf, 0, 0);
                enc.setBuffer(self.argmax_idx_buf, 0, 1);
                enc.setBuffer(self.out_tok_buf, 0, 2);
                enc.setValue(mp, 3);
                enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
                enc.barrier();
            }
        } else {
            const ap = ArgmaxParams{ .vocab = V, .chunks = chunks, .rows = gamma };
            enc.setPipeline(self.target.p.argmax_stage1);
            enc.setBuffer(self.logits_buf, 0, 0);
            enc.setBuffer(self.argmax_val_buf, 0, 1);
            enc.setBuffer(self.argmax_idx_buf, 0, 2);
            enc.setValue(ap, 3);
            enc.dispatchGroups(.{ .width = chunks, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            enc.setPipeline(self.target.p.argmax_stage2);
            enc.setBuffer(self.argmax_val_buf, 0, 0);
            enc.setBuffer(self.argmax_idx_buf, 0, 1);
            enc.setRef(self.out_tok_buf.view(4), 2);
            enc.setBuffer(self.out_val_buf, 0, 3);
            enc.setValue(ap, 4);
            enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 4. Optional confidence head in the same command buffer (prev = out_tok_buf[0..gamma-1])
        const run_conf = (conf_threshold != null and self.conf_weight != null);
        if (run_conf) {
            const cw = self.conf_weight.?;
            const use_m: u32 = if (self.c.confidence_head_with_markov and self.markov_w1 != null) 1 else 0;
            enc.setPipeline(self.p_confidence);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setRef(cw, 1);
            enc.setRef(self.markov_w1 orelse cw, 2);
            enc.setBuffer(self.out_tok_buf, 0, 3);
            enc.setBuffer(self.conf_out_buf, 0, 4);
            enc.setValue(DsConfParams{
                .rows = gamma,
                .hidden = H,
                .markov_rank = self.c.markov_rank,
                .has_markov = use_m,
                .bias = self.conf_bias,
            }, 5);
            enc.dispatchGroups(.{ .width = 1, .height = gamma, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        }

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        const picks = self.out_tok_buf.slice(u32, B);
        var prop = DraftProposal{ .len = B };
        for (0..B) |r| prop.tokens[r] = picks[r];

        if (run_conf) {
            const tau = conf_threshold.?;
            const scores = self.conf_out_buf.slice(f32, gamma);
            var keep: usize = 1;
            while (keep < B and scores[keep - 1] >= tau) : (keep += 1) {}
            prop.len = keep;
        }
        return prop;
    }
};
