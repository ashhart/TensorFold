//! NemoChonk 100% Bit-Exact Adaptive Cost-Model Dynamic Speculative Tree-MTP
//! (exact BF16 UTF-8 Punct+Math 32K draft shortlist, up to 16-node tree, 7-slot DFS GDP stack,
//! masked DSA, in-place exact BF16 KV/IX compaction, and 12-token full-context copy drafter).
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const ktop3 = @import("nemochonk_kernels_head_top3.zig");
const model_mod = @import("model.zig");
const plan_mod = @import("nemochonk_tree_plan.zig");
pub const MAX_TREE_NODES = plan_mod.MAX_TREE_NODES;
pub const verify_cost_ms = plan_mod.verify_cost_ms;
const TreeNode = plan_mod.TreeNode;
const DfsPlan = plan_mod.DfsPlan;
const proposeCopyDraft = plan_mod.proposeCopyDraft;
const pruneOptimalTree = plan_mod.pruneOptimalTree;
const buildDfsPlan = plan_mod.buildDfsPlan;

const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;
const NemochonkModel = nc_model.NemochonkModel;
const GenStats = nc_fwd.GenStats;

/// Encode GPU gather-copy of `n_rows` bf16[H] rows: `dst[r] = src[copy_idx[idx_off + r]]`.
pub fn encodeCopyRowsBf16(
    self: *const NemochonkModel,
    enc: *Encoder,
    src: BufferRef,
    dst: BufferRef,
    idx_off: u32,
    n_rows: u32,
) void {
    enc.setPipeline(self.pipes.copy_rows_bf16);
    enc.setRef(src, 0);
    enc.setRef(dst, 1);
    enc.setBuffer(self.sc.copy_idx, @as(usize, idx_off) * 4, 2);
    enc.setU32Pair(self.w.c.hidden, n_rows, 3);
    enc.dispatchGroups(n_rows, 1, 1);
    enc.barrier();
}

/// Encode fused exact BF16 32K Draft LMHead Top-3 + GPU Top-3 Join & exact vocab remap!
pub fn encodeLmHeadTop3(self: *const NemochonkModel, enc: *Encoder, x: BufferRef, rows: u32) void {
    const dw = self.w.head.draft_lm_head.?;
    const dmap = self.w.head.draft_to_vocab.?;
    enc.setPipeline(self.pipes.head_top3[rows - 1]);
    enc.setRef(x, 0);
    enc.setRef(dw.ref, 1);
    enc.setBuffer(self.sc.tree_top3_part, 0, 2);
    enc.setU32Pair(dw.K, dw.N, 3);
    enc.dispatchGroups(128, 1, 1);
    enc.barrier();

    enc.setPipeline(self.pipes.top3_join);
    enc.setBuffer(self.sc.tree_top3_part, 0, 0);
    enc.setBuffer(dmap, 0, 1);
    enc.setBuffer(self.sc.tree_top3, 0, 2);
    enc.setU32Pair(rows, dw.N, 3);
    enc.dispatchGroups(rows, 1, 1);
    enc.barrier();
}

/// Compact accepted Tree MTP KV (+ exact BF16 IX) rows across ALL Target DSA layers in one tiny CB!
pub fn encodeDsaKvCompactAll(self: *const NemochonkModel, enc: *Encoder, pos_start: u32, landed: u32) void {
    enc.setPipeline(self.pipes.dsa_kv_compact);
    for (self.w.blocks) |*blk| {
        if (blk.mixer != .dsa) continue;
        const arena = self.st.dsa[blk.spec.dsa_idx];
        const has_ix: u32 = @intFromBool(blk.mixer.dsa.indexer != null);
        enc.setBuffer(arena.kv, 0, 0);
        enc.setBuffer(arena.ix, 0, 1);
        enc.setBuffer(self.sc.copy_idx, 0, 2);
        enc.setU32Pair(pos_start, landed, 3);
        enc.setU32Pair(has_ix, 0, 4);
        enc.dispatchGroups(1, 1, 1);
    }
    enc.barrier();
}

/// 100% Bit-Exact Adaptive Cost-Model Greedy Tree-MTP + 11-Token Copy Decode Loop!
pub fn decodeGreedyTreeMtp(
    self: *NemochonkModel,
    prompt_ids: []const u32,
    first_tok: u32,
    last_chunk_len: usize,
    max_tokens: usize,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
    stats: *GenStats,
) !void {
    const H: usize = self.w.c.hidden;
    const beam: usize = std.math.clamp(self.tree_beam, 1, 4);
    const max_depth: usize = std.math.clamp(self.tree_max_depth, 1, 6);
    const node_prune: f32 = @min(self.tree_stop_thresh, 0.03);

    var all_hist: std.ArrayList(u32) = .empty;
    defer all_hist.deinit(self.a);
    try all_hist.ensureTotalCapacity(self.a, @min(@as(usize, self.st.max_ctx), prompt_ids.len +| max_tokens));
    try all_hist.appendSlice(self.a, prompt_ids);
    try all_hist.append(self.a, first_tok);

    var cur_tok = first_tok;
    var prev_landed: [MAX_TREE_NODES]u32 = @splat(0);
    var prev_path: [MAX_TREE_NODES]u32 = @splat(0);
    prev_landed[0] = first_tok;
    prev_path[0] = @intCast(last_chunk_len - 1);
    var sync_rows: u32 = 1;
    var pending_sync_from_h_final = true;

    while (stats.generated_tokens < max_tokens and self.st.pos + 2 < self.st.max_ctx) {
        const rem_gen = max_tokens - stats.generated_tokens;
        const rem_ctx = self.st.max_ctx - self.st.pos - 1;
        const max_nodes: usize = @min(MAX_TREE_NODES, @min(rem_gen, rem_ctx));

        // 1. Zero-cost full-context N-gram Copy Drafter (up to 11 tokens!)
        var copy_buf: [11]u32 = undefined;
        const copy_k: u32 = if (self.use_copy_draft and max_nodes >= 3)
            proposeCopyDraft(all_hist.items, &copy_buf, @min(max_nodes - 1, 11))
        else
            0;
        if (copy_k >= 2) {
            if (sync_rows > 0) {
                const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
                @memcpy(sync_sl, prev_landed[0..sync_rows]);
                self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);

                const ci_sl = self.sc.copy_idx.slice(u32, sync_rows);
                @memcpy(ci_sl, prev_path[0..sync_rows]);
                self.ctx.flushMapped(self.sc.copy_idx, 0, sync_rows * 4);

                const cb_s = self.ctx.beginCommandBuffer();
                var enc_s = cb_s.beginCompute();
                if (pending_sync_from_h_final) {
                    encodeCopyRowsBf16(self, &enc_s, self.sc.h_final.view(0), self.sc.mtp_h_in.view(0), 0, sync_rows);
                }
                self.encodeMtpEx(&enc_s, self.sc.mtp_sync_ids.view(0), self.sc.mtp_h_in.view(0), self.sc.mtp_h_out.view(0), null, sync_rows, self.st.mtp_pos, false, .{});
                try cb_s.commit();
                try self.ctx.waitIdle();
                self.st.mtp_pos += sync_rows;
                sync_rows = 0;
            }

            const w_rows: u32 = 1 + copy_k;
            const ids_v = self.sc.ids.slice(u32, w_rows);
            ids_v[0] = cur_tok;
            @memcpy(ids_v[1..w_rows], copy_buf[0..copy_k]);
            self.ctx.flushMapped(self.sc.ids, 0, w_rows * 4);

            const cb_v = self.ctx.beginCommandBuffer();
            var enc_v = cb_v.beginCompute();
            self.encodeTarget(&enc_v, w_rows, self.st.pos, false, self.st.kept, .{
                .logits_rows = w_rows,
                .argmax_only = true,
                .tree = .{ .kept_path = self.st.kept_path },
            });
            try cb_v.commit();
            try self.ctx.waitIdle();

            self.ctx.invalidateMapped(self.sc.tokens, 0, w_rows * 4);
            const verified = self.sc.tokens.slice(u32, w_rows);
            var landed: u32 = 0;
            var stopped = false;
            for (0..w_rows) |wi| {
                const tok = verified[wi];
                prev_landed[landed] = tok;
                prev_path[landed] = @intCast(wi);
                cur_tok = tok;
                landed += 1;
                stats.generated_tokens += 1;
                try all_hist.append(self.a, tok);
                if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                    stopped = true;
                    break;
                }
                if (wi < copy_k and tok != copy_buf[wi]) break;
            }
            stats.copy_rounds += 1;
            stats.copy_accepted += landed - 1;
            self.st.pos += landed;
            self.st.kept = landed;
            self.st.kept_path = 0xFEDCBA9876543210;
            sync_rows = landed;
            pending_sync_from_h_final = true;
            if (stopped) break;
            continue;
        }

        // 2. Fallback to plain single-token step if only 1 token left
        if (max_nodes <= 1) {
            const ids_v = self.sc.ids.slice(u32, 1);
            ids_v[0] = cur_tok;
            self.ctx.flushMapped(self.sc.ids, 0, 4);
            const cb1 = self.ctx.beginCommandBuffer();
            var enc1 = cb1.beginCompute();
            self.encodeTarget(&enc1, 1, self.st.pos, true, self.st.kept, .{
                .logits_rows = 1,
                .argmax_only = true,
                .tree = .{ .kept_path = self.st.kept_path },
            });
            try cb1.commit();
            try self.ctx.waitIdle();
            self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
            const tok = self.sc.tokens.slice(u32, 1)[0];
            stats.generated_tokens += 1;
            self.st.pos += 1;
            self.st.kept = 0;
            if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true)) break;
            cur_tok = tok;
            try all_hist.append(self.a, tok);
            break;
        }

        // 3. Phase A: Sync landed tokens into MTP KV + compute Level-0 Top-3
        const t_draft0 = os.nowNs();
        const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
        @memcpy(sync_sl, prev_landed[0..sync_rows]);
        self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);

        const ci_sl = self.sc.copy_idx.slice(u32, sync_rows);
        @memcpy(ci_sl, prev_path[0..sync_rows]);
        self.ctx.flushMapped(self.sc.copy_idx, 0, sync_rows * 4);

        {
            const cb0 = self.ctx.beginCommandBuffer();
            var enc0 = cb0.beginCompute();
            encodeCopyRowsBf16(self, &enc0, self.sc.h_final.view(0), self.sc.mtp_h_in.view(0), 0, sync_rows);
            self.encodeMtpEx(&enc0, self.sc.mtp_sync_ids.view(0), self.sc.mtp_h_in.view(0), self.sc.mtp_h_out.view(0), null, sync_rows, self.st.mtp_pos, false, .{});
            const last_h = self.sc.mtp_h_out.view(@as(usize, sync_rows - 1) * H * 2);
            encodeLmHeadTop3(self, &enc0, last_h, 1);
            try cb0.commit();
            try self.ctx.waitIdle();
        }
        self.st.mtp_pos += sync_rows;
        const mtp_base = self.st.mtp_pos;
        const last_h_src = self.sc.mtp_h_out.view(@as(usize, sync_rows - 1) * H * 2);
        {
            const z = self.sc.copy_idx.slice(u32, 1);
            z[0] = 0;
            self.ctx.flushMapped(self.sc.copy_idx, 0, 4);
            const cb_cp = self.ctx.beginCommandBuffer();
            var enc_cp = cb_cp.beginCompute();
            encodeCopyRowsBf16(self, &enc_cp, last_h_src, self.sc.mtp_h_pool.view(0), 0, 1);
            try cb_cp.commit();
            try self.ctx.waitIdle();
        }

        // 4. Phase B: Dynamic Confidence-Pruned Tree Expansion (up to 28 pool candidates -> optimal prune to <= 16!)
        self.ctx.invalidateMapped(self.sc.tree_top3, 0, 32);
        const root_t3 = self.sc.tree_top3.slice(ktop3.Top3Row, 1)[0];

        var nodes: [32]TreeNode = undefined;
        nodes[0] = .{ .tok = cur_tok, .parent = -1, .depth = 0, .cum_p = 1.0, .mtp_mask = 0 };
        var n_nodes: usize = 1;

        for (0..3) |k| {
            if (n_nodes >= 28) break;
            if (k > 0 and root_t3.prob[k] < node_prune) break;
            nodes[n_nodes] = .{ .tok = root_t3.id[k], .parent = 0, .depth = 1, .cum_p = root_t3.prob[k], .mtp_mask = 0 };
            n_nodes += 1;
        }

        var front_start: usize = 1;
        var front_end: usize = n_nodes;
        var cur_d: usize = 1;

        while (cur_d < max_depth and n_nodes < 24 and front_end > front_start) : (cur_d += 1) {
            var front_mass: f32 = 0.0;
            for (front_start..front_end) |fi| front_mass += nodes[fi].cum_p;
            const min_mass: f32 = if (cur_d == 1) 0.22 else if (cur_d == 2) 0.28 else 0.35;
            if (front_mass < min_mass) break;

            const B: u32 = @intCast(@min(front_end - front_start, 4));
            const id_sl = self.sc.ids.slice(u32, B);
            const cp_sl = self.sc.copy_idx.slice(u32, B);
            const tm_sl = self.sc.tree_mask.slice(u32, 18);

            for (0..B) |bi| {
                const nid = front_start + bi;
                const par: usize = @intCast(nodes[nid].parent);
                id_sl[bi] = nodes[nid].tok;
                cp_sl[bi] = @intCast(par);
                const kv_bit: u32 = @as(u32, 1) << @intCast(@min(nid - 1, 31));
                const m = nodes[par].mtp_mask | kv_bit;
                nodes[nid].mtp_mask = m;
                tm_sl[bi] = m;
            }
            tm_sl[16] = mtp_base;
            tm_sl[17] = @intCast(@min(n_nodes - 1, 31));
            self.ctx.flushMapped(self.sc.ids, 0, B * 4);
            self.ctx.flushMapped(self.sc.copy_idx, 0, B * 4);
            self.ctx.flushMapped(self.sc.tree_mask, 0, 18 * 4);

            {
                const cb_e = self.ctx.beginCommandBuffer();
                var enc_e = cb_e.beginCompute();
                encodeCopyRowsBf16(self, &enc_e, self.sc.mtp_h_pool.view(0), self.sc.mtp_h_in.view(0), 0, B);
                const out_h = self.sc.mtp_h_pool.view(front_start * H * 2);
                self.encodeMtpEx(
                    &enc_e,
                    self.sc.ids.view(0),
                    self.sc.mtp_h_in.view(0),
                    out_h,
                    null,
                    B,
                    mtp_base + @as(u32, @intCast(front_start - 1)),
                    false,
                    .{ .tree_mode = true, .tree_end = mtp_base + @as(u32, @intCast(n_nodes - 1)) },
                );
                encodeLmHeadTop3(self, &enc_e, out_h, B);
                try cb_e.commit();
                try self.ctx.waitIdle();
            }

            self.ctx.invalidateMapped(self.sc.tree_top3, 0, @as(usize, B) * 32);
            const rows_t3 = self.sc.tree_top3.slice(ktop3.Top3Row, B);

            const Cand = struct { parent: i8, tok: u32, cum_p: f32 };
            var cands: [16]Cand = undefined;
            var nc: usize = 0;
            for (0..B) |bi| {
                const nid = front_start + bi;
                const pc = nodes[nid].cum_p;
                for (0..3) |k| {
                    const cp = pc * rows_t3[bi].prob[k];
                    if (cp >= node_prune and nc < cands.len) {
                        cands[nc] = .{ .parent = @intCast(nid), .tok = rows_t3[bi].id[k], .cum_p = cp };
                        nc += 1;
                    }
                }
            }
            for (0..nc) |i| {
                for (i + 1..nc) |j| {
                    if (cands[j].cum_p > cands[i].cum_p) {
                        const tmp = cands[i];
                        cands[i] = cands[j];
                        cands[j] = tmp;
                    }
                }
            }

            const prev_n = n_nodes;
            const take_lim = @min(beam, 24 - n_nodes);
            var added: usize = 0;
            for (0..nc) |ci| {
                if (added >= take_lim) break;
                var dup = false;
                for (prev_n..n_nodes) |e| {
                    if (nodes[e].parent == cands[ci].parent and nodes[e].tok == cands[ci].tok) dup = true;
                }
                if (dup) continue;
                nodes[n_nodes] = .{
                    .tok = cands[ci].tok,
                    .parent = cands[ci].parent,
                    .depth = @intCast(cur_d + 1),
                    .cum_p = cands[ci].cum_p,
                    .mtp_mask = 0,
                };
                n_nodes += 1;
                added += 1;
            }
            front_start = prev_n;
            front_end = n_nodes;
        }

        // 5. Phase C: Cost-Model Prune + DFS Pre-Order + 7-Slot GDP Stack -> ONE Target Verify CB!
        const t_draft_ms: f32 = @floatCast(@as(f64, @floatFromInt(os.nowNs() - t_draft0)) / 1e6);
        var pruned: [MAX_TREE_NODES]TreeNode = undefined;
        const n_pruned = pruneOptimalTree(nodes[0..n_nodes], &pruned, max_nodes, 1.10, t_draft_ms);
        const plan = buildDfsPlan(pruned[0..n_pruned]);
        const ids_v = self.sc.ids.slice(u32, plan.n);
        @memcpy(ids_v, plan.toks[0..plan.n]);
        self.ctx.flushMapped(self.sc.ids, 0, plan.n * 4);

        const tm_v = self.sc.tree_mask.slice(u32, 18);
        for (0..plan.n) |i| tm_v[i] = plan.masks[i];
        tm_v[16] = self.st.pos;
        tm_v[17] = plan.n;
        self.ctx.flushMapped(self.sc.tree_mask, 0, 18 * 4);

        {
            const cb_v = self.ctx.beginCommandBuffer();
            var enc_v = cb_v.beginCompute();
            self.encodeTarget(&enc_v, plan.n, self.st.pos, false, self.st.kept, .{
                .logits_rows = plan.n,
                .argmax_only = true,
                .tree = .{
                    .kept_path = self.st.kept_path,
                    .tree_ops_lo = plan.tree_ops_lo,
                    .tree_ops_hi = plan.tree_ops_hi,
                    .tree_mode = true,
                    .tree_end = self.st.pos + plan.n,
                },
            });
            try cb_v.commit();
            try self.ctx.waitIdle();
        }

        // 6. Phase D: Walk Exact Accepted Path + Compact DSA KV/IX if Branched!
        self.ctx.invalidateMapped(self.sc.tokens, 0, plan.n * 4);
        const verified = self.sc.tokens.slice(u32, plan.n);

        var landed: u32 = 0;
        var u: usize = 0;
        var stopped = false;
        while (true) {
            const tok = verified[u];
            prev_landed[landed] = tok;
            prev_path[landed] = @intCast(u);
            cur_tok = tok;
            landed += 1;
            stats.generated_tokens += 1;
            try all_hist.append(self.a, tok);

            if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                stopped = true;
                break;
            }
            var next_u: ?usize = null;
            for (u + 1..plan.n) |ci| {
                if (plan.parent[ci] == @as(i8, @intCast(u)) and plan.toks[ci] == tok) {
                    next_u = ci;
                    break;
                }
            }
            if (next_u) |nu| {
                u = nu;
            } else {
                break;
            }
        }

        stats.spec_rounds += 1;
        stats.spec_accepted += landed - 1;

        var need_compact = false;
        for (0..landed) |j| if (prev_path[j] != j) {
            need_compact = true;
        };
        if (need_compact and !stopped) {
            const ci_cmp = self.sc.copy_idx.slice(u32, landed);
            @memcpy(ci_cmp, prev_path[0..landed]);
            self.ctx.flushMapped(self.sc.copy_idx, 0, landed * 4);
            const cb_c = self.ctx.beginCommandBuffer();
            var enc_c = cb_c.beginCompute();
            encodeDsaKvCompactAll(self, &enc_c, self.st.pos, landed);
            try cb_c.commit();
            try self.ctx.waitIdle();
        }

        var kp: u64 = 0;
        for (0..landed) |j| kp |= @as(u64, prev_path[j]) << @intCast(j * 4);
        self.st.pos += landed;
        self.st.kept = landed;
        self.st.kept_path = kp;
        sync_rows = landed;
        pending_sync_from_h_final = true;
        if (stopped) break;
    }
}
