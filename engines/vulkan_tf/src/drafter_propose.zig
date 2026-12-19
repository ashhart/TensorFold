//! Proposing a block: the drafter forward, sparse draft distributions and the bilinear chain or tree.
const drafter = @import("drafter.zig");
const kops = @import("kernels_ops.zig");
const os = @import("os.zig");
const samp_mod = @import("sampler.zig");
const st = @import("safetensors.zig");
const std = @import("std");
const DFlashDrafter = drafter.DFlashDrafter;
const DflashAttnParams = drafter.DflashAttnParams;
const DflashPrepParams = drafter.DflashPrepParams;
const DraftBlock = drafter.DraftBlock;
const DraftTree = drafter.DraftTree;
const DynConvParams = drafter.DynConvParams;
const TopkEntry = drafter.TopkEntry;
const TopkParams = drafter.TopkParams;
const ceilDiv = drafter.ceilDiv;
const max_block_size = drafter.max_block_size;
const qwen38_span0_end = drafter.qwen38_span0_end;
const qwen38_span1_len = drafter.qwen38_span1_len;
const qwen38_span1_start = drafter.qwen38_span1_start;
const topk_k = drafter.topk_k;

pub fn proposeBlock(self: *DFlashDrafter, pending: u32, max_drafts: u32) !DraftBlock {
    // Mask rows index the target's embedding table: a mask id past the target vocabulary would read past it.
    if (self.c.mask_token_id >= self.target.c.vocab_size) return error.InvalidConfig;
    const t0 = os.nowMs();
    try self.flushBacklog();

    const c = self.c;
    const bs = c.block_size;
    if (bs < 2) return error.InvalidConfig;
    const mask_rows = bs - 1;
    const win: u64 = c.window_size;

    const fresh_n: u32 = @intCast(self.committed_end - self.ctx_end);
    const fresh_slot: u32 = @intCast(self.ctx_end % win);
    const fresh_first_pos: u32 = @intCast(self.ctx_end);
    const new_ctx_end: u64 = self.ctx_end + fresh_n;
    const new_ctx_begin: u64 = @max(self.ctx_begin, new_ctx_end -| (win - 1));

    var blk_toks: [max_block_size]u32 = @splat(c.mask_token_id);
    blk_toks[0] = pending;
    try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(blk_toks[0..bs]));

    const cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();

    if (fresh_n > 0) {
        self.encodeContextProject(&enc, fresh_slot, fresh_first_pos, fresh_n);
    }

    // 1. Target embed_tokens lookup -> h_buf, followed by layer 0 input RMSNorm.
    enc.setPipeline(self.p_embed);
    enc.setBuffer(self.tokens_buf, 0, 0);
    enc.setRef(self.target.w.embed.codes, 1);
    enc.setRef(self.target.w.embed.scales, 2);
    enc.setRef(self.target.w.embed.biases, 3);
    enc.setBuffer(self.h_buf, 0, 4);
    enc.setU32Pair(c.hidden_size, bs, 5);
    enc.setF32U32(self.target.c.embed_scale, 0, 6);
    enc.dispatchGroups(ceilDiv(c.hidden_size, kops.vec_wg_size), bs, 1);
    enc.barrier();

    enc.setPipeline(self.p_rms_norm);
    enc.setBuffer(self.h_buf, 0, 0);
    enc.setRef(self.layers[0].input_norm, 1);
    enc.setBuffer(self.normed_buf, 0, 2);
    enc.setU32Pair(c.hidden_size, bs, 3);
    enc.setF32U32(c.rms_eps, 0, 4);
    enc.dispatchGroups(bs, 1, 1);
    enc.barrier();

    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    // 2. Execute all lightweight DFlash2 decoder layers inside one command buffer.
    for (self.layers, 0..) |l, li| {
        var qkv_in = self.normed_buf.view(0);
        if (self.has_dyn_conv) {
            _ = self.dispatchQ4(&enc, self.normed_buf.view(0), l.attn_conv_proj.?, self.dyn_buf.view(0), bs, false);
            enc.barrier();

            enc.setPipeline(self.p_dyn_conv);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.attn_conv_base.?, 2);
            enc.setBuffer(self.conv_out_buf, 0, 3);
            enc.setValue(DynConvParams{
                .rows = bs,
                .width = c.hidden_size,
                .conv_group = c.conv_group,
                .block = bs,
                .branch = 0,
                .eps = c.rms_eps,
            }, 4);
            enc.dispatchGroups(ceilDiv(c.hidden_size, 256), bs, 1);
            enc.barrier();
            qkv_in = self.conv_out_buf.view(0);
        }

        const qr = self.dispatchQ4(&enc, qkv_in, l.q_proj, self.q_proj_buf.view(0), bs, false);
        if (qr.used_splitk) enc.barrier();
        const kr = self.dispatchQ4(&enc, qkv_in, l.k_proj, self.k_proj_buf.view(0), bs, qr.f16_ready);
        if (kr.used_splitk) enc.barrier();
        _ = self.dispatchQ4(&enc, qkv_in, l.v_proj, self.v_proj_buf.view(0), bs, qr.f16_ready or kr.f16_ready);
        enc.barrier();

        enc.setPipeline(self.p_qk_rope_store);
        enc.setBuffer(self.q_proj_buf, 0, 0);
        enc.setBuffer(self.k_proj_buf, 0, 1);
        enc.setBuffer(self.v_proj_buf, 0, 2);
        enc.setAddr(if (l.q_norm) |qn| qn.gpu_addr else 0, 3);
        enc.setAddr(if (l.k_norm) |kn| kn.gpu_addr else 0, 4);
        enc.setBuffer(self.inv_freq_buf, 0, 5);
        enc.setBuffer(self.q_block_buf, 0, 6);
        enc.setBuffer(self.k_block_buf, 0, 7);
        enc.setBuffer(self.v_block_buf, 0, 8);
        enc.setValue(DflashPrepParams{
            .rows = bs,
            .num_heads = c.num_heads,
            .num_kv_heads = c.num_kv_heads,
            .head_dim = c.head_dim,
            .is_ctx = 0,
            .base_pos = @intCast(new_ctx_end),
            .window = c.window_size,
            .has_q_norm = if (l.q_norm != null) 1 else 0,
            .has_k_norm = if (l.k_norm != null) 1 else 0,
            .eps = c.rms_eps,
        }, 9);
        enc.dispatchGroups(c.num_heads + c.num_kv_heads, bs, 1);
        enc.barrier();

        enc.setPipeline(self.p_attn);
        enc.setBuffer(self.q_block_buf, 0, 0);
        enc.setBuffer(l.k_ctx, 0, 1);
        enc.setBuffer(l.v_ctx, 0, 2);
        enc.setBuffer(self.k_block_buf, 0, 3);
        enc.setBuffer(self.v_block_buf, 0, 4);
        enc.setBuffer(self.attn_out_buf, 0, 5);
        enc.setValue(DflashAttnParams{
            .block_rows = bs,
            .trained_block = c.trained_block,
            .num_heads = c.num_heads,
            .num_kv_heads = c.num_kv_heads,
            .head_dim = c.head_dim,
            .ctx_begin = @intCast(new_ctx_begin),
            .ctx_end = @intCast(new_ctx_end),
            .window = c.window_size,
            .scale = attn_scale,
        }, 6);
        enc.dispatchGroups(c.num_heads, bs, 1);
        enc.barrier();

        _ = self.dispatchQ4(&enc, self.attn_out_buf.view(0), l.o_proj, self.delta_buf.view(0), bs, false);
        enc.barrier();

        if (self.has_dyn_conv) {
            enc.setPipeline(self.p_dyn_conv_add_rms);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.attn_conv_base.?, 2);
            enc.setBuffer(self.h_buf, 0, 3);
            enc.setRef(l.post_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setValue(DynConvParams{
                .rows = bs,
                .width = c.hidden_size,
                .conv_group = c.conv_group,
                .block = bs,
                .branch = 1,
                .eps = c.rms_eps,
            }, 6);
            enc.dispatchGroups(bs, 1, 1);
        } else {
            enc.setPipeline(self.p_add_rms_norm);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(l.post_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setAddr(self.h_buf.gpu_addr, 4);
            enc.setU32Pair(c.hidden_size, bs, 5);
            enc.setF32U32(c.rms_eps, 0, 6);
            enc.dispatchGroups(bs, 1, 1);
        }
        enc.barrier();

        var mlp_in = self.normed_buf.view(0);
        if (self.has_dyn_conv) {
            _ = self.dispatchQ4(&enc, self.normed_buf.view(0), l.mlp_conv_proj.?, self.dyn_buf.view(0), bs, false);
            enc.barrier();

            enc.setPipeline(self.p_dyn_conv);
            enc.setBuffer(self.normed_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.mlp_conv_base.?, 2);
            enc.setBuffer(self.conv_out_buf, 0, 3);
            enc.setValue(DynConvParams{
                .rows = bs,
                .width = c.hidden_size,
                .conv_group = c.conv_group,
                .block = bs,
                .branch = 0,
                .eps = c.rms_eps,
            }, 4);
            enc.dispatchGroups(ceilDiv(c.hidden_size, 256), bs, 1);
            enc.barrier();
            mlp_in = self.conv_out_buf.view(0);
        }

        const gr = self.dispatchQ4(&enc, mlp_in, l.gate_proj, self.mlp_gate_buf.view(0), bs, false);
        if (gr.used_splitk) enc.barrier();
        _ = self.dispatchQ4(&enc, mlp_in, l.up_proj, self.mlp_up_buf.view(0), bs, gr.f16_ready);
        enc.barrier();

        const inter_elems = bs * c.intermediate_size;
        enc.setPipeline(self.p_swiglu);
        enc.setBuffer(self.mlp_gate_buf, 0, 0);
        enc.setBuffer(self.mlp_up_buf, 0, 1);
        enc.setBuffer(self.act_buf, 0, 2);
        enc.setU32Pair(inter_elems, 0, 3);
        enc.dispatchGroups(ceilDiv(inter_elems, kops.vec_wg_size), 1, 1);
        enc.barrier();

        _ = self.dispatchQ4(&enc, self.act_buf.view(0), l.down_proj, self.delta_buf.view(0), bs, false);
        enc.barrier();

        const next_norm = if (li + 1 < c.num_layers) self.layers[li + 1].input_norm else self.final_norm;
        if (self.has_dyn_conv) {
            enc.setPipeline(self.p_dyn_conv_add_rms);
            enc.setBuffer(self.delta_buf, 0, 0);
            enc.setBuffer(self.dyn_buf, 0, 1);
            enc.setRef(l.mlp_conv_base.?, 2);
            enc.setBuffer(self.h_buf, 0, 3);
            enc.setRef(next_norm, 4);
            enc.setBuffer(self.normed_buf, 0, 5);
            enc.setValue(DynConvParams{
                .rows = bs,
                .width = c.hidden_size,
                .conv_group = c.conv_group,
                .block = bs,
                .branch = 1,
                .eps = c.rms_eps,
            }, 6);
            enc.dispatchGroups(bs, 1, 1);
        } else {
            enc.setPipeline(self.p_add_rms_norm);
            enc.setBuffer(self.h_buf, 0, 0);
            enc.setBuffer(self.delta_buf, 0, 1);
            enc.setRef(next_norm, 2);
            enc.setBuffer(self.normed_buf, 0, 3);
            enc.setAddr(self.h_buf.gpu_addr, 4);
            enc.setU32Pair(c.hidden_size, bs, 5);
            enc.setF32U32(c.rms_eps, 0, 6);
            enc.dispatchGroups(bs, 1, 1);
        }
        enc.barrier();
    }

    // 3. Target LM head on mask rows 1..bs-1 (zero-copy trimmed spans on 248k Qwen vocab) + selector + Top-16.
    const span0_len: u32 = if (self.use_trimmed_head) qwen38_span0_end else @intCast(self.target.c.vocab_size);
    const span1_len: u32 = if (self.use_trimmed_head) qwen38_span1_len else 0;
    const mask_normed = self.normed_buf.view(@as(usize, c.hidden_size) * 4);
    const h0 = self.dispatchTargetHeadSlice(&enc, mask_normed, self.logits0_buf.view(0), mask_rows, 0, span0_len, false);
    if (span1_len > 0) {
        if (h0.used_splitk) enc.barrier();
        _ = self.dispatchTargetHeadSlice(&enc, mask_normed, self.logits1_buf.view(0), mask_rows, qwen38_span1_start, span1_len, h0.f16_ready);
    }
    enc.barrier();

    if (self.has_selector) {
        enc.setPipeline(self.p_sel_proj);
        enc.setRef(mask_normed, 0);
        enc.setRef(self.sel_hidden_proj.?, 1);
        enc.setBuffer(self.sel_proj_out_buf, 0, 2);
        enc.setU32Pair(mask_rows, c.selector_rank, 3);
        enc.setU32Pair(c.hidden_size, 0, 4);
        enc.dispatchGroups(ceilDiv(c.selector_rank, 8), mask_rows, 1);
        enc.barrier();
    }

    const tp = TopkParams{
        .rows = mask_rows,
        .span0_len = span0_len,
        .span1_len = span1_len,
        .span1_base = qwen38_span1_start,
        .spans = 16,
    };
    enc.setPipeline(self.p_topk_span);
    enc.setBuffer(self.logits0_buf, 0, 0);
    enc.setBuffer(self.logits1_buf, 0, 1);
    enc.setBuffer(self.topk_partials_buf, 0, 2);
    enc.setValue(tp, 3);
    enc.dispatchGroups(16, mask_rows, 1);
    enc.barrier();

    enc.setPipeline(self.p_topk_merge);
    enc.setBuffer(self.topk_partials_buf, 0, 0);
    enc.setBuffer(self.topk_out_buf, 0, 1);
    enc.setU32Pair(mask_rows, 0, 2);
    enc.dispatchGroups(mask_rows, 1, 1);

    enc.end();
    try cb.commit();
    try self.ctx.waitIdle();

    self.ctx_end = new_ctx_end;
    self.ctx_begin = new_ctx_begin;

    var out_entries: [max_block_size * topk_k]TopkEntry = undefined;
    const n_entries: usize = @as(usize, mask_rows) * topk_k;
    try self.ctx.download(self.topk_out_buf, 0, std.mem.sliceAsBytes(out_entries[0..n_entries]));

    var block = DraftBlock{
        .len = @min(@as(usize, max_drafts), @as(usize, mask_rows)),
    };
    for (0..n_entries) |i| {
        self.cand_tokens[i] = out_entries[i].token;
        self.cand_unary[i] = out_entries[i].score;
        block.topk_tokens[i] = out_entries[i].token;
        block.topk_scores[i] = out_entries[i].score;
    }

    if (self.has_selector and c.selector_rank > 0 and c.selector_rank <= 256) {
        const proj_n: usize = @as(usize, mask_rows) * c.selector_rank;
        try self.ctx.download(self.sel_proj_out_buf, 0, std.mem.sliceAsBytes(self.cand_proj[0..proj_n]));
        self.selectBestChain(pending, block.len, 1.2, 0.7, block.tokens[0..block.len]);
    } else {
        for (0..block.len) |r| {
            block.tokens[r] = out_entries[r * topk_k].token;
        }
    }

    self.last_draft_ms = os.nowMs() - t0;
    return block;
}

pub fn buildDraftSparseDists(
    self: *const DFlashDrafter,
    a: std.mem.Allocator,
    count: usize,
    params: samp_mod.SamplingParams,
) ![]samp_mod.SparseDist {
    const n = @min(count, @as(usize, self.c.block_size - 1));
    const dists = try a.alloc(samp_mod.SparseDist, n);
    var built: usize = 0;
    errdefer {
        for (0..built) |i| dists[i].deinit(a);
        a.free(dists);
    }
    const temp: f32 = if (params.temperature > 1e-6) params.temperature else 1.0;
    const inv_t = 1.0 / temp;
    for (0..n) |r| {
        var d = samp_mod.SparseDist{};
        errdefer d.deinit(a);
        const base = r * topk_k;
        const max_s = self.cand_unary[base];
        var sum: f32 = 0.0;
        for (0..topk_k) |i| {
            const s = self.cand_unary[base + i];
            if (!std.math.isFinite(s)) continue;
            const p = @exp((s - max_s) * inv_t);
            try d.cands.append(a, .{ .id = self.cand_tokens[base + i], .prob = p });
            sum += p;
        }
        if (sum > 0.0) {
            const inv_s = 1.0 / sum;
            for (d.cands.items) |*item| item.prob *= inv_s;
        } else if (d.cands.items.len > 0) {
            d.cands.items[0].prob = 1.0;
        }
        dists[r] = d;
        built += 1;
    }
    return dists;
}

pub fn selectBestChain(self: *const DFlashDrafter, root_tok: u32, len: usize, tau: f64, edge_w: f64, out_tokens: []u32) void {
    if (len == 0) return;
    const k: usize = topk_k;
    var dp: [max_block_size + 1][topk_k]f64 = @splat(@splat(0.0));
    var choice: [max_block_size][topk_k]u8 = @splat(@splat(0));

    var r: usize = len;
    while (r > 0) {
        r -= 1;
        const row_off = r * k;
        const n_prev: usize = if (r == 0) 1 else k;
        for (0..n_prev) |pi| {
            const p_tok: u32 = if (r == 0) root_tok else self.cand_tokens[(r - 1) * k + pi];
            var sc: [topk_k]f64 = @splat(0.0);
            var valid: [topk_k]bool = @splat(false);
            var max_s: f64 = -std.math.inf(f64);
            for (0..k) |ci| {
                const u = self.cand_unary[row_off + ci];
                if (!std.math.isFinite(u)) continue;
                const c_tok = self.cand_tokens[row_off + ci];
                const s = (@as(f64, u) + edge_w * self.edgeScore(p_tok, c_tok, r)) / tau;
                sc[ci] = s;
                valid[ci] = true;
                if (s > max_s) max_s = s;
            }
            var denom: f64 = 0.0;
            var probs: [topk_k]f64 = @splat(0.0);
            if (std.math.isFinite(max_s)) {
                for (0..k) |ci| {
                    if (!valid[ci]) continue;
                    const e = @exp(sc[ci] - max_s);
                    probs[ci] = e;
                    denom += e;
                }
            }
            var best_ci: usize = 0;
            var best_val: f64 = -1.0;
            const inv_d: f64 = if (denom > 0.0) 1.0 / denom else 0.0;
            for (0..k) |ci| {
                if (!valid[ci]) continue;
                const p = probs[ci] * inv_d;
                const expected = p * (1.0 + dp[r + 1][ci]);
                if (expected > best_val) {
                    best_val = expected;
                    best_ci = ci;
                }
            }
            dp[r][pi] = if (best_val > 0.0) best_val else 0.0;
            choice[r][pi] = @intCast(best_ci);
        }
    }

    var cur: usize = 0;
    for (0..len) |step| {
        const pick: usize = choice[step][cur];
        out_tokens[step] = self.cand_tokens[step * k + pick];
        cur = pick;
    }
}

pub fn buildBilinearTree(self: *const DFlashDrafter, root_tok: u32, max_nodes: u32, tau: f64, edge_w: f64, tree: *DraftTree) void {
    const limit = @min(@as(usize, max_nodes), DraftTree.max_nodes);
    const max_depth: usize = self.c.block_size - 1;
    tree.count = 0;

    const Cand = struct { score: f64, parent: i32, token: u32, depth: usize };
    var frontier: [512]Cand = undefined;
    var f_len: usize = 0;

    const expand = struct {
        fn run(d: *const DFlashDrafter, p_tok: u32, p_idx: i32, depth: usize, md: usize, cum: f64, t: f64, ew: f64, buf: *[512]Cand, len: *usize) void {
            if (depth >= md) return;
            var sc: [topk_k]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            const row_off = depth * topk_k;
            for (0..topk_k) |i| {
                const tok = d.cand_tokens[row_off + i];
                const s = (@as(f64, d.cand_unary[row_off + i]) + ew * d.edgeScore(p_tok, tok, depth)) / t;
                sc[i] = s;
                if (s > max_s) max_s = s;
            }
            var denom: f64 = 0.0;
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

    expand(self, root_tok, -1, 0, max_depth, 0.0, tau, edge_w, &frontier, &f_len);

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

        if (tree.count < limit and pick.depth + 1 < max_depth) {
            expand(self, pick.token, idx, pick.depth + 1, max_depth, pick.score, tau, edge_w, &frontier, &f_len);
        }
    }
}

pub fn proposeTree(self: *DFlashDrafter, pending: u32, max_nodes: u32, tree: *DraftTree) !void {
    const blk = try self.proposeBlock(pending, self.c.block_size - 1);
    if (self.has_selector and self.c.selector_rank > 0 and self.c.selector_rank <= 256) {
        self.buildBilinearTree(pending, max_nodes, 1.2, 0.7, tree);
        return;
    }
    const take = @min(@min(@as(usize, max_nodes), blk.len), DraftTree.max_nodes);
    tree.count = take;
    for (0..take) |i| {
        tree.tokens[i] = blk.tokens[i];
        tree.parents[i] = if (i == 0) -1 else @as(i32, @intCast(i - 1));
        tree.scores[i] = blk.topk_scores[i * topk_k];
    }
}

pub fn edgeScore(self: *const DFlashDrafter, parent_tok: u32, child_tok: u32, depth: usize) f64 {
    const rank: usize = self.c.selector_rank;
    if (rank == 0) return 0.0;
    const p_off = std.math.mul(usize, parent_tok, rank) catch return 0.0;
    const p_end = std.math.add(usize, p_off, rank) catch return 0.0;
    const s_off = std.math.mul(usize, child_tok, rank) catch return 0.0;
    const s_end = std.math.add(usize, s_off, rank) catch return 0.0;
    const h_off = std.math.mul(usize, depth, rank) catch return 0.0;
    const h_end = std.math.add(usize, h_off, rank) catch return 0.0;
    if (p_end > self.pred_codebook.len or s_end > self.succ_codebook.len or h_end > self.cand_proj.len) return 0.0;
    const p_row = self.pred_codebook[p_off..p_end];
    const s_row = self.succ_codebook[s_off..s_end];
    const h_row = self.cand_proj[h_off..h_end];
    var acc: f64 = 0.0;
    for (0..rank) |r| {
        const pv: f32 = @bitCast(@as(u32, p_row[r]) << 16);
        const sv: f32 = @bitCast(@as(u32, s_row[r]) << 16);
        acc += @as(f64, pv) * @as(f64, h_row[r]) * @as(f64, sv);
    }
    return acc;
}

pub fn loadCodebookBf16(a: std.mem.Allocator, t: st.Tensor) ![]u16 {
    if (t.dtype != .bf16 and t.dtype != .f32 and t.dtype != .f16) return error.UnsupportedDType;
    const n = t.checkedElemCount() catch return error.InvalidConfig;
    const need_bytes = std.math.mul(usize, n, t.dtype.byteSize()) catch return error.InvalidConfig;
    if (t.bytes.len != need_bytes) return error.InvalidConfig;
    const out = try a.alloc(u16, n);
    switch (t.dtype) {
        .bf16 => @memcpy(std.mem.sliceAsBytes(out), t.bytes),
        .f32 => for (0..n) |i| {
            const v: f32 = @bitCast(std.mem.readInt(u32, t.bytes[i * 4 ..][0..4], .little));
            out[i] = drafter.f32ToBf16(v);
        },
        .f16 => for (0..n) |i| {
            const bits = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
            out[i] = drafter.f32ToBf16(@as(f32, @floatCast(@as(f16, @bitCast(bits)))));
        },
        else => unreachable,
    }
    return out;
}

test "drafter: a mask token id past the target vocabulary refuses before any device work" {
    var target: drafter.Model = undefined;
    target.c.vocab_size = 151936;
    var d: DFlashDrafter = undefined;
    d.target = &target;
    d.c = .{};
    try std.testing.expectError(error.InvalidConfig, proposeBlock(&d, 1, 4));
    d.c.mask_token_id = 151936;
    try std.testing.expectError(error.InvalidConfig, proposeBlock(&d, 1, 4));
}
