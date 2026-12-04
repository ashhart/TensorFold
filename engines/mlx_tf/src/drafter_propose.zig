//! drafter: propose, edgeScore, buildTree in their own module.
const owner_mod = @import("drafter.zig");
const Bf16LinearParams = owner_mod.Bf16LinearParams;
const DflashAttnParams = owner_mod.DflashAttnParams;
const DflashPrepParams = owner_mod.DflashPrepParams;
const DraftTree = owner_mod.DraftTree;
const Drafter = owner_mod.Drafter;
const DynConvParams = owner_mod.DynConvParams;
const EmbedParams = owner_mod.EmbedParams;
const MlpActParams = owner_mod.MlpActParams;
const NormParams = owner_mod.NormParams;
const TopkEntry = owner_mod.TopkEntry;
const TopkParams = owner_mod.TopkParams;
const block_size = owner_mod.block_size;
const conv_group = owner_mod.conv_group;
const eps = owner_mod.eps;
const head_dim = owner_mod.head_dim;
const head_width = owner_mod.head_width;
const hidden = owner_mod.hidden;
const intermediate = owner_mod.intermediate;
const kv_width = owner_mod.kv_width;
const mask_token = owner_mod.mask_token;
const nowMs = owner_mod.nowMs;
const num_heads = owner_mod.num_heads;
const num_kv_heads = owner_mod.num_kv_heads;
const num_layers = owner_mod.num_layers;
const q_width = owner_mod.q_width;
const selector_rank = owner_mod.selector_rank;
const span0_end = owner_mod.span0_end;
const span1_start = owner_mod.span1_start;
const std = owner_mod.std;
const topk_k = owner_mod.topk_k;
const trained_block = owner_mod.trained_block;
const window_size = owner_mod.window_size;
const dispatchQk = owner_mod.Drafter.dispatchQk;
const encodeContextProject = owner_mod.Drafter.encodeContextProject;
const flushBacklog = owner_mod.Drafter.flushBacklog;
const sums_stride = owner_mod.Drafter.sums_stride;

pub const Methods = struct {
    pub fn propose(self: *Drafter, pending: u32, max_nodes: u32, tree: *DraftTree) !void {
        const t0 = nowMs();
        try self.flushBacklog();

        // Check if we have fresh taps (1..16 rows) to fold directly into this frame
        const fresh_n: u32 = @intCast(self.committed_end - self.ctx_end);
        const fresh_slot: u32 = @intCast(self.ctx_end % window_size);
        const fresh_first_pos: u32 = @intCast(self.ctx_end);
        const new_ctx_end: u64 = self.ctx_end + fresh_n;
        const new_ctx_begin: u64 = @max(self.ctx_begin, new_ctx_end -| (@as(u64, window_size) - 1));

        // Fill 16-row draft block: [pending, MASK, MASK, ..., MASK]
        const toks = self.tokens_buf.slice(u32, block_size);
        toks[0] = pending;
        for (1..block_size) |i| toks[i] = mask_token;

        var cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();

        // Optional fused context append inside the same command buffer
        if (fresh_n > 0) {
            self.encodeContextProject(&enc, fresh_slot, fresh_first_pos, fresh_n);
        }

        // 1. Embed draft block using target's embed_tokens + layer 0 input_norm
        enc.setPipeline(self.target.p.embed_lookup);
        enc.setBuffer(self.tokens_buf, 0, 0);
        enc.setRef(self.target.w.embed.codes, 1);
        enc.setRef(self.target.w.embed.scales, 2);
        enc.setRef(self.target.w.embed.biases, 3);
        enc.setBuffer(self.h_buf, 0, 4);
        enc.setValue(EmbedParams{ .rows = block_size, .hidden = hidden }, 5);
        enc.dispatchThreads(.{ .width = hidden / 8, .height = block_size, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.target.p.rms_norm_sums);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(self.layers[0].input_norm, 1);
        enc.setBuffer(self.normed_buf, 0, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(NormParams{ .rows = block_size, .hidden = hidden, .sums_stride = sums_stride, .eps = eps }, 4);
        enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        // 2. Five fused DFlash2 layers
        for (0..num_layers) |li| {
            const l = self.layers[li];

            // Attention dynamic conv (branch 0)
            self.dispatchQk(&enc, self.normed_buf.view(0), l.attn_conv_proj, self.sums_buf.view(0), self.dyn_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.p_dyn_conv_sums);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.attn_conv_base, 2);
            enc.setBuffer(self.conv_out_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(DynConvParams{ .rows = block_size, .width = hidden, .conv_group = conv_group, .block = block_size, .branch = 0, .sums_stride = sums_stride, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = hidden / 64, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            // Fused QKV projection
            self.dispatchQk(&enc, self.conv_out_buf.view(0), l.qkv_proj, self.sums_buf.view(0), self.proj_big_buf.view(0), block_size);
            enc.barrier();

            // Q/K norm + 128-dim RoPE + block KV store
            enc.setPipeline(self.p_qk_rope_store);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setRef(l.q_norm, 1);
            enc.setRef(l.k_norm, 2);
            enc.setBuffer(self.inv_freq_buf, 0, 3);
            enc.setBuffer(self.q_block_buf, 0, 4);
            enc.setBuffer(self.k_block_buf, 0, 5);
            enc.setBuffer(self.v_block_buf, 0, 6);
            enc.setValue(DflashPrepParams{
                .rows = block_size,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .qkv_stride = q_width + 2 * kv_width,
                .is_ctx = 0,
                .base_pos = @intCast(new_ctx_end),
                .window = window_size,
                .eps = eps,
            }, 7);
            enc.dispatchGroups(.{ .width = num_heads + num_kv_heads, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            // Sliding-window + block GQA FlashAttention + o_proj group sums
            enc.setPipeline(self.p_attn_sums);
            enc.setBuffer(self.q_block_buf, 0, 0);
            enc.setBuffer(l.k_ctx, 0, 1);
            enc.setBuffer(l.v_ctx, 0, 2);
            enc.setBuffer(self.k_block_buf, 0, 3);
            enc.setBuffer(self.v_block_buf, 0, 4);
            enc.setBuffer(self.act_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(DflashAttnParams{
                .block_rows = block_size,
                .trained_block = trained_block,
                .num_heads = num_heads,
                .num_kv_heads = num_kv_heads,
                .ctx_begin = @intCast(new_ctx_begin),
                .ctx_end = @intCast(new_ctx_end),
                .window = window_size,
                .sums_stride = sums_stride,
                .scale = attn_scale,
            }, 7);
            enc.dispatchGroups(.{ .width = num_heads, .height = block_size, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
            enc.barrier();

            // o_proj -> fused finish dyn_conv (branch 1) + residual add + post_norm + group sums
            self.dispatchQk(&enc, self.act_buf.view(0), l.o_proj, self.sums_buf.view(0), self.delta_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.p_dyn_conv_add_rms);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.attn_conv_base, 2);
            enc.setBuffer(self.h_buf, 0, 3);
            enc.setRef(l.post_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(DynConvParams{ .rows = block_size, .width = hidden, .conv_group = conv_group, .block = block_size, .branch = 1, .sums_stride = sums_stride, .eps = eps }, 7);
            enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();

            // MLP dynamic conv (branch 0)
            self.dispatchQk(&enc, self.normed_buf.view(0), l.mlp_conv_proj, self.sums_buf.view(0), self.dyn_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.p_dyn_conv_sums);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.mlp_conv_base, 2);
            enc.setBuffer(self.conv_out_buf, 0, 3);
            enc.setBuffer(self.sums_buf, 0, 4);
            enc.setValue(DynConvParams{ .rows = block_size, .width = hidden, .conv_group = conv_group, .block = block_size, .branch = 0, .sums_stride = sums_stride, .eps = eps }, 5);
            enc.dispatchGroups(.{ .width = hidden / 64, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            // Fused gate_up -> SwiGLU+sums -> down_proj
            self.dispatchQk(&enc, self.conv_out_buf.view(0), l.gate_up, self.sums_buf.view(0), self.proj_big_buf.view(0), block_size);
            enc.barrier();

            enc.setPipeline(self.target.p.gu_activate_sums);
            enc.setBuffer(self.proj_big_buf, 0, 0);
            enc.setBuffer(self.act_buf, 0, 1);
            enc.setBuffer(self.sums_buf, 0, 2);
            enc.setValue(MlpActParams{ .rows = block_size, .inter = intermediate, .sums_stride = sums_stride }, 3);
            enc.dispatchGroups(.{ .width = intermediate / 64, .height = block_size, .depth = 1 }, .{ .width = 32, .height = 1, .depth = 1 });
            enc.barrier();

            self.dispatchQk(&enc, self.act_buf.view(0), l.down_proj, self.sums_buf.view(0), self.delta_buf.view(0), block_size);
            enc.barrier();

            // Fused finish dyn_conv (branch 1) + residual add + next layer's input_norm (or final_norm) + sums
            const next_norm = if (li + 1 < num_layers) self.layers[li + 1].input_norm else self.final_norm;
            enc.setPipeline(self.p_dyn_conv_add_rms);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.mlp_conv_base, 2);
            enc.setBuffer(self.h_buf, 0, 3);
            enc.setRef(next_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setBuffer(self.sums_buf, 0, 6);
            enc.setValue(DynConvParams{ .rows = block_size, .width = hidden, .conv_group = conv_group, .block = block_size, .branch = 1, .sums_stride = sums_stride, .eps = eps }, 7);
            enc.dispatchGroups(.{ .width = block_size, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            enc.barrier();
        }

        // 3. Trimmed LM head (16 rows on single 16-row tile) + Selector hidden projection (rows 1..15) + Top-16
        self.dispatchQk(&enc, self.normed_buf.view(0), self.head_trimmed, self.sums_buf.view(0), self.logits_buf.view(0), block_size);
        enc.barrier();

        const mask_rows: u32 = block_size - 1; // 15
        enc.setPipeline(self.p_sel_proj);
        enc.setBuffer(self.normed_buf, @as(usize, hidden) * 2, 0); // start at row 1
        enc.setRef(self.sel_hidden_proj, 1);
        enc.setBuffer(self.sel_proj_out_buf, 0, 2);
        enc.setValue(Bf16LinearParams{ .rows = mask_rows, .n = selector_rank, .k = hidden }, 3);
        enc.dispatchGroups(.{ .width = selector_rank / 8, .height = mask_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        const tp = TopkParams{ .rows = mask_rows, .vocab = head_width, .spans = 16 };
        enc.setPipeline(self.p_topk_span);
        enc.setBuffer(self.logits_buf, @as(usize, head_width) * 2, 0); // start at row 1
        enc.setBuffer(self.topk_partials_buf, 0, 1);
        enc.setValue(tp, 2);
        enc.dispatchGroups(.{ .width = 16, .height = mask_rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        enc.barrier();

        enc.setPipeline(self.p_topk_merge);
        enc.setBuffer(self.topk_partials_buf, 0, 0);
        enc.setBuffer(self.topk_out_buf, 0, 1);
        enc.setValue(tp, 2);
        enc.dispatchGroups(.{ .width = mask_rows, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        enc.end();
        cb.commit();
        try self.ctx.waitIdle();

        self.ctx_end = new_ctx_end;
        self.ctx_begin = new_ctx_begin;

        // Read back top-16 lattice & remap trimmed head column indices to full vocab IDs
        const out_entries = self.topk_out_buf.slice(TopkEntry, mask_rows * topk_k);
        for (0..mask_rows * topk_k) |i| {
            const raw_tok = out_entries[i].token;
            self.cand_tokens[i] = if (raw_tok < span0_end) raw_tok else (raw_tok - span0_end + span1_start);
            self.cand_unary[i] = out_entries[i].score;
        }
        const proj_src = self.sel_proj_out_buf.slice(f32, mask_rows * selector_rank);
        @memcpy(&self.cand_proj, proj_src);

        // Grow best-first speculative tree with tuned tau=1.2, edge=0.7
        self.buildTree(pending, max_nodes, 1.2, 0.7, tree);
        self.last_draft_ms = nowMs() - t0;
    }

    pub fn edgeScore(self: *const Drafter, parent_tok: u32, child_tok: u32, depth: usize) f64 {
        const p_row = self.pred_codebook[@as(usize, parent_tok) * selector_rank ..][0..selector_rank];
        const s_row = self.succ_codebook[@as(usize, child_tok) * selector_rank ..][0..selector_rank];
        const h_row = self.cand_proj[depth * selector_rank ..][0..selector_rank];
        var acc: f64 = 0;
        for (0..selector_rank) |r| {
            const pv: f32 = @bitCast(@as(u32, p_row[r]) << 16);
            const sv: f32 = @bitCast(@as(u32, s_row[r]) << 16);
            acc += @as(f64, pv) * @as(f64, h_row[r]) * @as(f64, sv);
        }
        return acc;
    }

    pub fn buildTree(self: *const Drafter, root_tok: u32, max_nodes: u32, tau: f64, edge_w: f64, tree: *DraftTree) void {
        const limit = @min(@as(usize, max_nodes), DraftTree.max_nodes);
        tree.count = 0;

        const Cand = struct { score: f64, parent: i32, token: u32, depth: usize };
        var frontier: [512]Cand = undefined;
        var f_len: usize = 0;

        const expandNode = struct {
            fn run(d: *const Drafter, p_tok: u32, p_idx: i32, depth: usize, cum: f64, t: f64, ew: f64, buf: *[512]Cand, len: *usize) void {
                if (depth >= 15) return;
                var sc: [16]f64 = undefined;
                var max_s: f64 = -std.math.inf(f64);
                const row_off = depth * topk_k;
                for (0..topk_k) |i| {
                    const tok = d.cand_tokens[row_off + i];
                    const s = (@as(f64, d.cand_unary[row_off + i]) + ew * d.edgeScore(p_tok, tok, depth)) / t;
                    sc[i] = s;
                    if (s > max_s) max_s = s;
                }
                var denom: f64 = 0;
                for (0..topk_k) |i| {
                    sc[i] -= max_s;
                    denom += @exp(sc[i]);
                }
                const log_z = @log(denom);
                for (0..topk_k) |i| {
                    if (len.* >= buf.len) break;
                    buf[len.*] = .{
                        .score = cum + sc[i] - log_z,
                        .parent = p_idx,
                        .token = d.cand_tokens[row_off + i],
                        .depth = depth,
                    };
                    len.* += 1;
                }
            }
        }.run;

        expandNode(self, root_tok, -1, 0, 0.0, tau, edge_w, &frontier, &f_len);

        while (tree.count < limit and f_len > 0) {
            var best_i: usize = 0;
            for (1..f_len) |i| {
                if (frontier[i].score > frontier[best_i].score) best_i = i;
            }
            const pick = frontier[best_i];
            frontier[best_i] = frontier[f_len - 1];
            f_len -= 1;

            const idx: i32 = @intCast(tree.count);
            tree.tokens[tree.count] = pick.token;
            tree.parents[tree.count] = pick.parent;
            tree.scores[tree.count] = pick.score;
            tree.count += 1;

            if (tree.count < limit and pick.depth + 1 < 15) {
                expandNode(self, pick.token, idx, pick.depth + 1, pick.score, tau, edge_w, &frontier, &f_len);
            }
        }
    }
};
