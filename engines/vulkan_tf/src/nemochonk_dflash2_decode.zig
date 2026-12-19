//! 100% Bit-Exact Tree-DFlash2 & Linear-DFlash2 greedy decode loops + KV-ring snapshots.
const std = @import("std");
const gpu = @import("gpu.zig");
const nc_layers = @import("nemochonk_layers.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_fwd = @import("nemochonk_forward.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_tree = @import("nemochonk_tree.zig");
const nc_tree_plan = @import("nemochonk_tree_plan.zig");
const model_mod = @import("model.zig");
const df_mod = @import("nemochonk_dflash2.zig");

const NemochonkModel = nc_model.NemochonkModel;
const GenStats = nc_fwd.GenStats;
const DFlash2Drafter = df_mod.DFlash2Drafter;
const TreeNode = nc_tree_plan.TreeNode;

/// Optimal DFlash2 drafter projection: single-pass WMMA64 for large-N (>=4096, e.g. 64K head/gate_up/qkv),
/// concurrent MALL-cached 2-chunk Wave32 GEMV for smaller-N projections (o_proj/down/conv/hproj)!
pub fn encodeDf2Dense(
    _: *const DFlash2Drafter,
    model: *const NemochonkModel,
    enc: *gpu.Encoder,
    x: gpu.BufferRef,
    dw: @TypeOf(model.w.head.lm_head),
    y: gpu.BufferRef,
    rows: u32,
    x_stride: u32,
    y_stride: u32,
) void {
    if (rows >= 9 and rows <= 64 and dw.N >= 4096 and (dw.K & 63) == 0) {
        enc.setRef(x, 0);
        enc.setRef(dw.ref, 1);
        enc.setRef(y, 2);
        enc.setU32Pair(dw.K, dw.N, 3);
        enc.setU32Pair(x_stride, y_stride, 4);
        enc.setF32U32(0.0, rows, 5);
        enc.setPipeline(model.pipes.gemm_wmma64[0]);
        enc.dispatchGroups((rows + 63) / 64, (dw.N + 63) / 64, 1);
        return;
    }
    nc_layers.encodeDense(model, enc, x, dw, y, false, rows, x_stride, y_stride, 0.0);
}

/// Capture exact live modular KV-ring segments across all DFlash2 layers for prompt-cache reuse.
pub fn saveSnap(self: *const DFlash2Drafter, a: std.mem.Allocator) !nc_state.Df2RingSnap {
    const c = &self.loaded.config;
    const row_bytes: u32 = c.kvWidth() * 2;
    const avail: u32 = self.end -| self.from;
    var counts: [8]u32 = @splat(0);
    var total: usize = 0;
    for (0..c.layers) |i| {
        const cnt = @min(avail, c.ring(i));
        counts[i] = cnt;
        total += @as(usize, cnt) * row_bytes * 2;
    }
    const data = try a.alloc(u8, total);
    errdefer a.free(data);

    var off: usize = 0;
    for (0..c.layers) |i| {
        const cnt = counts[i];
        if (cnt == 0) continue;
        const ring = c.ring(i);
        const start_pos = self.end - cnt;
        const s0 = start_pos % ring;
        const n0 = @min(cnt, ring - s0);
        const n1 = cnt - n0;
        const o0: usize = @as(usize, s0) * row_bytes;
        const b0: usize = @as(usize, n0) * row_bytes;
        const b1: usize = @as(usize, n1) * row_bytes;
        try self.ctx.download(self.k_ring[i], o0, data[off .. off + b0]);
        off += b0;
        if (b1 > 0) {
            try self.ctx.download(self.k_ring[i], 0, data[off .. off + b1]);
            off += b1;
        }
        try self.ctx.download(self.v_ring[i], o0, data[off .. off + b0]);
        off += b0;
        if (b1 > 0) {
            try self.ctx.download(self.v_ring[i], 0, data[off .. off + b1]);
            off += b1;
        }
    }
    return .{
        .from = self.from,
        .end = self.end,
        .layers = c.layers,
        .row_bytes = row_bytes,
        .counts = counts,
        .data = data,
    };
}

/// Restore exact modular KV-ring segments across all DFlash2 layers from a prompt-cache snapshot.
pub fn restoreSnap(self: *DFlash2Drafter, snap: *const nc_state.Df2RingSnap) !void {
    const c = &self.loaded.config;
    const row_bytes: u32 = c.kvWidth() * 2;
    if (snap.layers != c.layers or snap.row_bytes != row_bytes) return error.InvalidSnapshot;
    var off: usize = 0;
    for (0..c.layers) |i| {
        const cnt = snap.counts[i];
        if (cnt == 0) continue;
        const ring = c.ring(i);
        const start_pos = snap.end - cnt;
        const s0 = start_pos % ring;
        const n0 = @min(cnt, ring - s0);
        const n1 = cnt - n0;
        const o0: usize = @as(usize, s0) * row_bytes;
        const b0: usize = @as(usize, n0) * row_bytes;
        const b1: usize = @as(usize, n1) * row_bytes;
        try self.ctx.upload(self.k_ring[i], o0, snap.data[off .. off + b0]);
        off += b0;
        if (b1 > 0) {
            try self.ctx.upload(self.k_ring[i], 0, snap.data[off .. off + b1]);
            off += b1;
        }
        try self.ctx.upload(self.v_ring[i], o0, snap.data[off .. off + b0]);
        off += b0;
        if (b1 > 0) {
            try self.ctx.upload(self.v_ring[i], 0, snap.data[off .. off + b1]);
            off += b1;
        }
    }
    self.from = snap.from;
    self.end = snap.end;
}

/// Lossless adaptive K_eff in [1..max_k] for linear DFlash2 chains.
fn pickAdaptiveKeff(probs: []const f32, max_k: u32, t_draft_ms: f32) u32 {
    var best_k: u32 = 1;
    var best_tps: f32 = -1.0;
    var reach: f32 = 1.0;
    var ev: f32 = 0.0;
    for (0..max_k) |i| {
        reach *= probs[i];
        ev += reach;
        const k: u32 = @intCast(i + 1);
        const tps = (1.0 + ev) / (t_draft_ms + nc_tree_plan.verify_cost_ms[k + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_k = k;
        }
    }
    return best_k;
}

/// Exact cost-optimal prefix M* in [0..avail] on a parent-closed cum_p-monotone Tree-DFlash2 order.
fn pickOptimalTreePrefix(cum_p: []const f32, avail: u32, t_draft_ms: f32) u32 {
    var best_m: u32 = 0;
    var best_tps: f32 = 1.0 / (t_draft_ms + nc_tree_plan.verify_cost_ms[1]);
    var ev: f32 = 0.0;
    for (0..avail) |i| {
        ev += cum_p[i];
        const m: u32 = @intCast(i + 1);
        const tps = (1.0 + ev) / (t_draft_ms + nc_tree_plan.verify_cost_ms[m + 1]);
        if (tps > best_tps) {
            best_tps = tps;
            best_m = m;
        }
    }
    return best_m;
}

pub fn decodeGreedy(
    self: *DFlash2Drafter,
    model: *NemochonkModel,
    first_tok: u32,
    max_tokens: usize,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
    stats: *GenStats,
) !void {
    if (self.tree_mode) {
        return decodeGreedyTree(self, model, first_tok, max_tokens, cb, user_data, stats);
    }
    return decodeGreedyLinear(self, model, first_tok, max_tokens, cb, user_data, stats);
}

/// 100% Bit-Exact Tree-DFlash2 Greedy Decode Loop (best-first tree walk + cost-optimal M* + fused gather/compact/absorb/draft CB!).
fn decodeGreedyTree(
    self: *DFlash2Drafter,
    model: *NemochonkModel,
    first_tok: u32,
    max_tokens: usize,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
    stats: *GenStats,
) !void {
    const c = &self.loaded.config;
    const max_slots: u32 = c.block - 1;
    var cur_tok = first_tok;
    var pending_absorb: u32 = 0;
    var absorb_start: u32 = 0;
    var pending_path: [16]u32 = @splat(0);
    var pending_need_gather = false;

    while (stats.generated_tokens < max_tokens and model.st.pos + 1 < model.st.max_ctx) {
        const rem_gen: u32 = @intCast(max_tokens - stats.generated_tokens);
        const rem_ctx: u32 = model.st.max_ctx - model.st.pos - 1;
        if (rem_gen == 1 or rem_ctx == 0) {
            if (pending_need_gather) {
                const ci_sl = model.sc.copy_idx.slice(u32, pending_absorb);
                @memcpy(ci_sl, pending_path[0..pending_absorb]);
                self.ctx.flushMapped(model.sc.copy_idx, 0, pending_absorb * 4);
            }
            model.sc.ids.slice(u32, 1)[0] = cur_tok;
            self.ctx.flushMapped(model.sc.ids, 0, 4);
            const cmd_f = self.ctx.beginCommandBuffer();
            var enc_f = cmd_f.beginCompute();
            if (pending_need_gather) {
                nc_tree.encodeDsaKvCompactAll(model, &enc_f, absorb_start, pending_absorb);
                pending_need_gather = false;
            }
            model.encodeTarget(&enc_f, 1, model.st.pos, false, model.st.kept, .{
                .logits_rows = 1,
                .argmax_only = true,
                .tree = .{ .kept_path = model.st.kept_path },
            });
            try cmd_f.commit();
            try self.ctx.waitIdle();
            self.ctx.invalidateMapped(model.sc.tokens, 0, 4);
            const tok = model.sc.tokens.slice(u32, 1)[0];
            stats.generated_tokens += 1;
            model.st.pos += 1;
            model.st.kept = 1;
            model.st.kept_path = 0;
            if (cb) |f| _ = f(user_data, tok);
            break;
        }

        // 1. Single fused CB: optional DSA KV compact + winning-path tap gather + absorb + 16-row Tree-DFlash2 draft!
        if (pending_absorb > 0 and pending_need_gather) {
            const ci_sl = model.sc.copy_idx.slice(u32, pending_absorb);
            @memcpy(ci_sl, pending_path[0..pending_absorb]);
            self.ctx.flushMapped(model.sc.copy_idx, 0, pending_absorb * 4);
            const gi_sl = self.gather_idx.slice(u32, pending_absorb);
            @memcpy(gi_sl, pending_path[0..pending_absorb]);
            self.ctx.flushMapped(self.gather_idx, 0, pending_absorb * 4);
        }
        {
            const cmd = self.ctx.beginCommandBuffer();
            var enc = cmd.beginCompute();
            if (pending_absorb > 0) {
                if (pending_need_gather) {
                    nc_tree.encodeDsaKvCompactAll(model, &enc, absorb_start, pending_absorb);
                    self.encodeGatherTaps(&enc, pending_absorb);
                    self.encodeAbsorbRows(model, &enc, self.tap_gather.view(0), absorb_start, pending_absorb);
                    pending_need_gather = false;
                } else {
                    self.encodeAbsorbRows(model, &enc, self.taps_buf.view(0), absorb_start, pending_absorb);
                }
                self.end = absorb_start + pending_absorb;
                pending_absorb = 0;
            }
            self.encodeBlock(model, &enc, cur_tok, model.st.pos, 1.0);
            try cmd.commit();
            try self.ctx.waitIdle();
        }
        const t_draft_ms: f32 = @floatCast(self.block_ms);

        self.ctx.invalidateMapped(self.seq, 0, @as(usize, c.block) * 4);
        self.ctx.invalidateMapped(self.probs, 0, @as(usize, max_slots) * 4);
        self.ctx.invalidateMapped(self.tree_parents, 0, @as(usize, c.block) * 4);
        const seq_sl = self.seq.slice(u32, c.block);
        const pr_sl = self.probs.slice(f32, max_slots);
        const tp_sl = self.tree_parents.slice(u32, c.block);

        const raw_em: u32 = @min(tp_sl[15], max_slots);
        const avail_m: u32 = @min(raw_em, rem_ctx);
        const m_star: u32 = pickOptimalTreePrefix(pr_sl, avail_m, t_draft_ms);

        // 2. Build DFS verification plan (parent-closed, 7-slot GDP stack, masked DSA)!
        var nodes: [nc_tree_plan.MAX_TREE_NODES]TreeNode = undefined;
        nodes[0] = .{ .tok = cur_tok, .parent = -1, .depth = 0, .cum_p = 1.0, .mtp_mask = 0 };
        for (0..m_star) |i| {
            const raw_p = tp_sl[i];
            const par: i8 = if (raw_p == 0xFFFFFFFF) 0 else @intCast(@min(raw_p + 1, i));
            nodes[1 + i] = .{
                .tok = seq_sl[1 + i],
                .parent = par,
                .depth = nodes[@intCast(par)].depth + 1,
                .cum_p = pr_sl[i],
                .mtp_mask = 0,
            };
        }
        const plan = nc_tree_plan.buildDfsPlan(nodes[0 .. 1 + m_star]);

        const ids_v = model.sc.ids.slice(u32, plan.n);
        @memcpy(ids_v, plan.toks[0..plan.n]);
        self.ctx.flushMapped(model.sc.ids, 0, plan.n * 4);
        if (plan.n > 1) {
            const tm_v = model.sc.tree_mask.slice(u32, 18);
            for (0..plan.n) |i| tm_v[i] = plan.masks[i];
            tm_v[16] = model.st.pos;
            tm_v[17] = plan.n;
            self.ctx.flushMapped(model.sc.tree_mask, 0, 18 * 4);
        }

        // 3. Exact FP32 Target Tree Verify + capture block-readout taps!
        {
            const cmd_v = self.ctx.beginCommandBuffer();
            var enc_v = cmd_v.beginCompute();
            model.encodeTarget(&enc_v, plan.n, model.st.pos, false, model.st.kept, .{
                .logits_rows = plan.n,
                .argmax_only = true,
                .tree = .{
                    .kept_path = model.st.kept_path,
                    .tree_ops_lo = plan.tree_ops_lo,
                    .tree_ops_hi = plan.tree_ops_hi,
                    .tree_mode = plan.n > 1,
                    .tree_end = model.st.pos + plan.n,
                },
                .capture_taps = true,
            });
            try cmd_v.commit();
            try self.ctx.waitIdle();
        }

        // 4. Exact lossless tree path walk (defers DSA compact + tap gather into next round fused CB!).
        self.ctx.invalidateMapped(model.sc.tokens, 0, plan.n * 4);
        const verified = model.sc.tokens.slice(u32, plan.n);
        var prev_path: [16]u32 = @splat(0);
        var landed: u32 = 0;
        var u: usize = 0;
        var stopped = false;
        while (true) {
            const tok = verified[u];
            prev_path[landed] = @intCast(u);
            cur_tok = tok;
            landed += 1;
            stats.generated_tokens += 1;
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
            } else break;
        }
        stats.spec_rounds += 1;
        stats.spec_accepted += landed - 1;

        var need_compact = false;
        var kp: u64 = 0;
        for (0..landed) |j| {
            if (prev_path[j] != j) need_compact = true;
            kp |= @as(u64, prev_path[j]) << @intCast(j * 4);
        }
        absorb_start = model.st.pos;
        pending_absorb = landed;
        pending_need_gather = need_compact;
        @memcpy(pending_path[0..landed], prev_path[0..landed]);
        model.st.pos += landed;
        model.st.kept = landed;
        model.st.kept_path = kp;
        if (stopped) break;
    }
}

/// 100% Bit-Exact Linear DFlash2 Greedy Decode Loop (fused absorb+draft CB + lossless adaptive K_eff).
fn decodeGreedyLinear(
    self: *DFlash2Drafter,
    model: *NemochonkModel,
    first_tok: u32,
    max_tokens: usize,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
    stats: *GenStats,
) !void {
    const c = &self.loaded.config;
    const max_slots: u32 = c.block - 1;
    var cur_tok = first_tok;
    var pending_absorb: u32 = 0;
    var absorb_start: u32 = 0;

    while (stats.generated_tokens < max_tokens and model.st.pos + 2 < model.st.max_ctx) {
        const rem_gen: u32 = @intCast(max_tokens - stats.generated_tokens);
        const rem_ctx: u32 = model.st.max_ctx - model.st.pos - 1;
        const max_k: u32 = @min(max_slots, @min(rem_gen, rem_ctx));
        if (max_k == 0) break;

        {
            const cmd = self.ctx.beginCommandBuffer();
            var enc = cmd.beginCompute();
            if (pending_absorb > 0) {
                self.encodeAbsorbRows(model, &enc, self.taps_buf.view(0), absorb_start, pending_absorb);
                self.end = absorb_start + pending_absorb;
                pending_absorb = 0;
            }
            self.encodeBlock(model, &enc, cur_tok, model.st.pos, 1.0);
            try cmd.commit();
            try self.ctx.waitIdle();
        }
        const t_draft_ms: f32 = @floatCast(self.block_ms);

        self.ctx.invalidateMapped(self.seq, 0, @as(usize, c.block) * 4);
        self.ctx.invalidateMapped(self.probs, 0, @as(usize, max_slots) * 4);
        const seq_sl = self.seq.slice(u32, c.block);
        const pr_sl = self.probs.slice(f32, max_slots);

        var valid_k: u32 = 0;
        while (valid_k < max_k and seq_sl[1 + valid_k] < c.vocab) : (valid_k += 1) {}
        const k_eff: u32 = if (valid_k == 0) 0 else pickAdaptiveKeff(pr_sl, valid_k, t_draft_ms);
        const w_rows: u32 = 1 + k_eff;

        const ids_v = model.sc.ids.slice(u32, w_rows);
        ids_v[0] = cur_tok;
        for (0..k_eff) |ki| ids_v[1 + ki] = seq_sl[1 + ki];
        self.ctx.flushMapped(model.sc.ids, 0, w_rows * 4);

        {
            const cmd_v = self.ctx.beginCommandBuffer();
            var enc_v = cmd_v.beginCompute();
            model.encodeTarget(&enc_v, w_rows, model.st.pos, false, model.st.kept, .{
                .logits_rows = w_rows,
                .argmax_only = true,
                .tree = .{ .kept_path = model.st.kept_path },
                .capture_taps = true,
            });
            try cmd_v.commit();
            try self.ctx.waitIdle();
        }

        self.ctx.invalidateMapped(model.sc.tokens, 0, w_rows * 4);
        const verified = model.sc.tokens.slice(u32, w_rows);
        var landed: u32 = 0;
        var stopped = false;
        for (0..w_rows) |wi| {
            const tok = verified[wi];
            cur_tok = tok;
            landed += 1;
            stats.generated_tokens += 1;
            if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                stopped = true;
                break;
            }
            if (wi < k_eff and tok != seq_sl[1 + wi]) break;
        }
        stats.spec_rounds += 1;
        stats.spec_accepted += landed - 1;

        absorb_start = model.st.pos;
        pending_absorb = landed;
        model.st.pos += landed;
        model.st.kept = landed;
        model.st.kept_path = 0xFEDCBA9876543210;
        if (stopped) break;
    }
}
