//! NemoChonk 100% Bit-Exact Dynamic Confidence-Pruned Multi-Branch Speculative Tree MTP
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const ktop3 = @import("nemochonk_kernels_head_top3.zig");
const model_mod = @import("model.zig");

const BufferRef = gpu.BufferRef;
const Encoder = gpu.Encoder;
const NemochonkModel = nc_model.NemochonkModel;
const GenStats = nc_fwd.GenStats;

pub const MAX_TREE_NODES: usize = 8;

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

/// Encode fused exact BF16 ASCII_32K Draft LMHead Top-3 + GPU Top-3 Join & exact vocab remap!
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

/// Compact accepted Tree MTP KV (+ IX) rows across ALL 12 Target DSA layers in one tiny CB!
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

/// Full-context (prompt + generated) N-gram copy drafter proposing up to 7 tokens!
fn proposeCopyDraft7(hist: []const u32, out_draft: *[7]u32, max_k: usize) u32 {
    const n = hist.len;
    if (n < 6 or max_k < 2) return 0;
    const scan_back: usize = @min(n, 4096);
    const lo = n - scan_back;
    for ([_]usize{ 4, 3, 2 }) |mlen| {
        if (n < mlen + 2) continue;
        const suf = hist[n - mlen .. n];
        var pos: usize = n - mlen - 1;
        while (pos >= lo) : (pos -= 1) {
            if (std.mem.eql(u32, hist[pos .. pos + mlen], suf)) {
                const avail = n - mlen - pos;
                const take = @min(avail, @min(max_k, 7));
                if (take >= 2) {
                    for (0..take) |j| out_draft[j] = hist[pos + mlen + j];
                    return @intCast(take);
                }
            }
            if (pos == 0) break;
        }
    }
    return 0;
}

const TreeNode = struct {
    tok: u32,
    parent: i8,
    depth: u8,
    cum_p: f32,
    mtp_mask: u32,
};

const DfsPlan = struct {
    n: u32,
    toks: [MAX_TREE_NODES]u32,
    parent: [MAX_TREE_NODES]i8,
    masks: [MAX_TREE_NODES]u32,
    tree_ops: u64,
};

fn buildDfsPlan(nodes: []const TreeNode) DfsPlan {
    const n = nodes.len;
    var order: [MAX_TREE_NODES]u8 = undefined;
    var ord_len: usize = 0;

    // Iterative DFS pre-order visiting highest-cum_p child FIRST (top-1 path stays [0, 1, 2, ...]!)
    var stk: [MAX_TREE_NODES]u8 = undefined;
    var sp: usize = 0;
    stk[sp] = 0;
    sp += 1;

    while (sp > 0) {
        sp -= 1;
        const u = stk[sp];
        order[ord_len] = u;
        ord_len += 1;

        var kids: [MAX_TREE_NODES]u8 = undefined;
        var nk: usize = 0;
        for (1..n) |ci| {
            if (nodes[ci].parent == @as(i8, @intCast(u))) {
                kids[nk] = @intCast(ci);
                nk += 1;
            }
        }
        // Sort kids ascending by cum_p so pushing onto LIFO stack pops highest cum_p FIRST!
        for (0..nk) |i| {
            for (i + 1..nk) |j| {
                if (nodes[kids[j]].cum_p < nodes[kids[i]].cum_p) {
                    const tmp = kids[i];
                    kids[i] = kids[j];
                    kids[j] = tmp;
                }
            }
        }
        for (0..nk) |i| {
            stk[sp] = kids[i];
            sp += 1;
        }
    }

    var old_to_dfs: [MAX_TREE_NODES]u8 = undefined;
    for (0..n) |di| old_to_dfs[order[di]] = @intCast(di);

    var plan = DfsPlan{
        .n = @intCast(n),
        .toks = @splat(0),
        .parent = @splat(-1),
        .masks = @splat(0),
        .tree_ops = 0,
    };
    var child_cnt: [MAX_TREE_NODES]u8 = @splat(0);
    for (0..n) |di| {
        const u = order[di];
        plan.toks[di] = nodes[u].tok;
        if (di == 0) {
            plan.parent[0] = -1;
            plan.masks[0] = 1;
        } else {
            const pd = old_to_dfs[@intCast(nodes[u].parent)];
            plan.parent[di] = @intCast(pd);
            child_cnt[pd] += 1;
            plan.masks[di] = plan.masks[pd] | (@as(u32, 1) << @intCast(di));
        }
    }

    // Compile exact 3-slot DFS GDP state stack (`tree_ops` = 4 bits/step: load_slot | save_slot<<2)
    const Frame = struct { dfs_idx: u8, slot: u8, rem: u8 };
    var fstk: [4]Frame = undefined;
    var fsp: usize = 0;

    for (0..n) |di| {
        var load_slot: u32 = 0;
        if (di > 0) {
            const p: u8 = @intCast(plan.parent[di]);
            if (p != di - 1) {
                std.debug.assert(fsp > 0 and fstk[fsp - 1].dfs_idx == p);
                load_slot = @as(u32, fstk[fsp - 1].slot) + 1;
                fstk[fsp - 1].rem -= 1;
                if (fstk[fsp - 1].rem == 0) fsp -= 1;
            }
        }
        var save_slot: u32 = 0;
        if (child_cnt[di] >= 2) {
            const slot: u8 = @intCast(fsp);
            std.debug.assert(slot < 3);
            fstk[fsp] = .{ .dfs_idx = @intCast(di), .slot = slot, .rem = child_cnt[di] - 1 };
            fsp += 1;
            save_slot = @as(u32, slot) + 1;
        }
        const op: u64 = @as(u64, load_slot | (save_slot << 2));
        plan.tree_ops |= op << @intCast(di * 4);
    }
    return plan;
}

/// 100% Bit-Exact Greedy Tree MTP + 7-Token Full-Context Copy Decode Loop!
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
    const beam: usize = std.math.clamp(self.tree_beam, 1, 3);
    const max_depth: usize = std.math.clamp(self.tree_max_depth, 1, 7);
    const stop_thresh: f32 = self.tree_stop_thresh;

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
    var copy_cooldown: u32 = 0;

    while (stats.generated_tokens < max_tokens) {
        if (self.st.pos + 2 >= self.st.max_ctx) break;
        const rem_gen = max_tokens - stats.generated_tokens;
        const ctx_room: usize = self.st.max_ctx - self.st.pos - 1;
        const max_nodes: usize = @min(MAX_TREE_NODES, @min(rem_gen, ctx_room));

        // 1. Zero-draft-cost 7-token full-context copy drafter!
        var copy_buf: [7]u32 = undefined;
        const copy_k: u32 = if (self.use_copy_draft and copy_cooldown == 0 and max_nodes >= 3)
            proposeCopyDraft7(all_hist.items, &copy_buf, max_nodes - 1)
        else
            0;

        if (copy_k >= 2) {
            const ids_sl = self.sc.ids.slice(u32, copy_k + 1);
            ids_sl[0] = cur_tok;
            for (0..copy_k) |j| ids_sl[1 + j] = copy_buf[j];
            self.ctx.flushMapped(self.sc.ids, 0, (copy_k + 1) * 4);

            const idx_sl = self.sc.copy_idx.slice(u32, sync_rows);
            @memcpy(idx_sl, prev_path[0..sync_rows]);
            self.ctx.flushMapped(self.sc.copy_idx, 0, sync_rows * 4);

            const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
            @memcpy(sync_sl, prev_landed[0..sync_rows]);
            self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);

            const cb_run = self.ctx.beginCommandBuffer();
            var enc = cb_run.beginCompute();
            encodeCopyRowsBf16(self, &enc, self.sc.h_final.view(0), self.sc.mtp_h_in.view(0), 0, sync_rows);
            self.encodeMtpEx(&enc, self.sc.mtp_sync_ids.view(0), self.sc.mtp_h_in.view(0), self.sc.mtp_h_out.view(0), null, sync_rows, self.st.mtp_pos, false, .{});
            self.encodeTarget(&enc, copy_k + 1, self.st.pos, false, self.st.kept, .{
                .logits_rows = copy_k + 1,
                .argmax_only = true,
                .tree = .{ .kept_path = self.st.kept_path },
            });
            try cb_run.commit();
            try self.ctx.waitIdle();
            self.st.mtp_pos += sync_rows;

            self.ctx.invalidateMapped(self.sc.tokens, 0, (copy_k + 1) * 4);
            const verified = self.sc.tokens.slice(u32, copy_k + 1);
            var accepted: u32 = 0;
            while (accepted < copy_k and verified[accepted] == copy_buf[accepted]) : (accepted += 1) {}
            const landed = accepted + 1;
            stats.copy_rounds += 1;
            stats.copy_accepted += accepted;
            if (accepted == 0) copy_cooldown = 4;

            var stopped = false;
            for (0..landed) |j| {
                const tok = verified[j];
                prev_landed[j] = tok;
                prev_path[j] = @intCast(j);
                cur_tok = tok;
                stats.generated_tokens += 1;
                try all_hist.append(self.a, tok);
                if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                    stopped = true;
                    break;
                }
            }
            self.st.pos += landed;
            self.st.kept = landed;
            self.st.kept_path = 0x76543210;
            sync_rows = landed;
            if (stopped) break;
            continue;
        }
        if (copy_cooldown > 0) copy_cooldown -= 1;

        // 2. Single remaining token -> direct 1-row exact target step
        if (max_nodes == 1) {
            self.sc.ids.slice(u32, 1)[0] = cur_tok;
            self.ctx.flushMapped(self.sc.ids, 0, 4);
            const cb_1 = self.ctx.beginCommandBuffer();
            var enc_1 = cb_1.beginCompute();
            self.encodeTarget(&enc_1, 1, self.st.pos, true, self.st.kept, .{
                .logits_rows = 1,
                .argmax_only = true,
                .tree = .{ .kept_path = self.st.kept_path },
            });
            try cb_1.commit();
            try self.ctx.waitIdle();
            self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
            const tok = self.sc.tokens.slice(u32, 1)[0];
            self.st.pos += 1;
            self.st.kept = 0;
            self.st.kept_path = 0x76543210;
            stats.generated_tokens += 1;
            _ = if (cb) |f| f(user_data, tok) else true;
            break;
        }

        // 3. Phase A: Sync MTP on previous landed path + Root Top-3 on ASCII_32K exact BF16!
        const idx_sl = self.sc.copy_idx.slice(u32, 16);
        for (0..sync_rows) |j| idx_sl[j] = prev_path[j];
        idx_sl[15] = sync_rows - 1;
        self.ctx.flushMapped(self.sc.copy_idx, 0, 64);

        const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
        @memcpy(sync_sl, prev_landed[0..sync_rows]);
        self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);

        {
            const cb_s = self.ctx.beginCommandBuffer();
            var enc_s = cb_s.beginCompute();
            encodeCopyRowsBf16(self, &enc_s, self.sc.h_final.view(0), self.sc.mtp_h_in.view(0), 0, sync_rows);
            self.encodeMtpEx(&enc_s, self.sc.mtp_sync_ids.view(0), self.sc.mtp_h_in.view(0), self.sc.mtp_h_out.view(0), null, sync_rows, self.st.mtp_pos, false, .{});
            encodeCopyRowsBf16(self, &enc_s, self.sc.mtp_h_out.view(0), self.sc.mtp_h_pool.view(0), 15, 1);
            encodeLmHeadTop3(self, &enc_s, self.sc.mtp_h_pool.view(0), 1);
            try cb_s.commit();
            try self.ctx.waitIdle();
        }
        self.st.mtp_pos += sync_rows;
        const mtp_base = self.st.mtp_pos;

        self.ctx.invalidateMapped(self.sc.tree_top3, 0, 32);
        const root_t3 = self.sc.tree_top3.slice(ktop3.Top3Row, 1)[0];

        // 4. Phase B: Dynamic Confidence-Pruned Multi-Branch Tree Expansion!
        var nodes: [MAX_TREE_NODES]TreeNode = undefined;
        nodes[0] = .{ .tok = cur_tok, .parent = -1, .depth = 0, .cum_p = 1.0, .mtp_mask = 0 };
        var n_nodes: usize = 1;

        for (0..beam) |k| {
            if (n_nodes >= max_nodes) break;
            if (k > 0 and root_t3.prob[k] < stop_thresh) break;
            const cand_tok = root_t3.id[k];
            var dup = false;
            for (1..n_nodes) |e| if (nodes[e].tok == cand_tok) {
                dup = true;
            };
            if (dup) continue;
            nodes[n_nodes] = .{ .tok = cand_tok, .parent = 0, .depth = 1, .cum_p = root_t3.prob[k], .mtp_mask = 0 };
            n_nodes += 1;
        }

        var front_start: usize = 1;
        var front_end: usize = n_nodes;
        var cur_d: usize = 1;

        while (cur_d < max_depth and n_nodes < max_nodes and front_end > front_start) : (cur_d += 1) {
            // Optimal-stopping gate: only launch another MTP expand CB when frontier probability mass
            var front_mass: f32 = 0.0;
            for (front_start..front_end) |fi| front_mass += nodes[fi].cum_p;
            const min_mass: f32 = if (cur_d == 1) 0.35 else 0.45;
            if (front_mass < min_mass) break;
            if (cur_d >= 2 and (max_nodes - n_nodes) < 2 and front_mass < 0.70) break;
            const B: u32 = @intCast(front_end - front_start);
            const id_sl = self.sc.ids.slice(u32, B);
            const cp_sl = self.sc.copy_idx.slice(u32, B);
            const tm_sl = self.sc.tree_mask.slice(u32, 18);

            for (0..B) |bi| {
                const nid = front_start + bi;
                const par: usize = @intCast(nodes[nid].parent);
                id_sl[bi] = nodes[nid].tok;
                cp_sl[bi] = @intCast(par);
                const kv_bit: u32 = @as(u32, 1) << @intCast(nid - 1);
                const m = nodes[par].mtp_mask | kv_bit;
                nodes[nid].mtp_mask = m;
                tm_sl[bi] = m;
            }
            tm_sl[16] = mtp_base;
            tm_sl[17] = @intCast(n_nodes - 1);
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
            var cands: [12]Cand = undefined;
            var nc: usize = 0;
            for (0..B) |bi| {
                const nid = front_start + bi;
                const pc = nodes[nid].cum_p;
                for (0..3) |k| {
                    const cp = pc * rows_t3[bi].prob[k];
                    if (cp >= stop_thresh) {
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
            const take_lim = @min(beam, max_nodes - n_nodes);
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

        // 5. Phase C: DFS Pre-Order + 3-Slot GDP Stack + Masked DSA -> ONE Target Verify CB!
        const plan = buildDfsPlan(nodes[0..n_nodes]);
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
                    .tree_ops = plan.tree_ops,
                    .tree_mode = true,
                    .tree_end = self.st.pos + plan.n,
                },
            });
            try cb_v.commit();
            try self.ctx.waitIdle();
        }

        // 6. Phase D: Walk Exact Accepted Path + Compact DSA KV if Branched!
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
            const ci_sl = self.sc.copy_idx.slice(u32, landed);
            @memcpy(ci_sl, prev_path[0..landed]);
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
        if (stopped) break;
    }
}
