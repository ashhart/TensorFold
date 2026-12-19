//! NemoChonk prefill chunking, speculative MTP + N-gram copy decode loop, and prefix caching.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const samp = @import("sampler.zig");
const model_mod = @import("model.zig");
const nc_state = @import("nemochonk_state.zig");
const nc_model = @import("nemochonk_model.zig");
const nc_tree = @import("nemochonk_tree.zig");

const Buffer = gpu.Buffer;
const PrefixSnapshot = nc_state.PrefixSnapshot;
const MAX_CHUNK_ROWS = nc_state.MAX_CHUNK_ROWS;
const NemochonkModel = nc_model.NemochonkModel;

// Copy / N-gram Drafter (0-cost drafting for code edits, repeats & JSON!)

fn proposeCopyDraft(history: []const u32, out: []u32) u32 {
    const n = history.len;
    if (n < 8 or out.len == 0) return 0;
    const max_k: usize = @min(out.len, 4);
    // Search backwards up to 8192 tokens for a 4-gram (preferred) or 3-gram suffix match!
    const win_start: usize = if (n > 8192) n - 8192 else 0;
    inline for (.{ 4, 3 }) |gram| {
        if (n >= gram + max_k) {
            const needle = history[n - gram .. n];
            var i: usize = n - gram - 1;
            while (true) {
                if (i + gram + max_k <= n and std.mem.eql(u32, history[i .. i + gram], needle)) {
                    const avail = @min(max_k, n - (i + gram));
                    @memcpy(out[0..avail], history[i + gram ..][0..avail]);
                    return @intCast(avail);
                }
                if (i <= win_start) break;
                i -= 1;
            }
        }
    }
    return 0;
}

// High-level Prefill + Decode + Prompt Caching API

pub const GenStats = struct {
    prompt_tokens: usize = 0,
    cached_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    spec_rounds: u32 = 0,
    spec_accepted: u32 = 0,
    copy_rounds: u32 = 0,
    copy_accepted: u32 = 0,

    pub fn decodeTps(self: GenStats) f64 {
        if (self.decode_ms <= 0.0 or self.generated_tokens <= 1) return 0.0;
        return @as(f64, @floatFromInt(self.generated_tokens - 1)) / (self.decode_ms / 1000.0);
    }

    pub fn prefillTps(self: GenStats) f64 {
        const new_tok = self.prompt_tokens -| self.cached_tokens;
        if (self.prefill_ms <= 0.0 or new_tok == 0) return 0.0;
        return @as(f64, @floatFromInt(new_tok)) / (self.prefill_ms / 1000.0);
    }
};

pub fn prefillChunk(self: *NemochonkModel, toks: []const u32, compute_last_logits: bool) !void {
    return prefillChunkEx(self, toks, compute_last_logits, false);
}

pub fn prefillChunkEx(self: *NemochonkModel, toks: []const u32, compute_last_logits: bool, argmax_only: bool) !void {
    return prefillChunkTaps(self, toks, compute_last_logits, argmax_only, false);
}

pub fn prefillChunkTaps(self: *NemochonkModel, toks: []const u32, compute_last_logits: bool, argmax_only: bool, capture_taps: bool) !void {
    const rows: u32 = @intCast(toks.len);
    const ids_sl = self.sc.ids.slice(u32, rows);
    @memcpy(ids_sl, toks);
    self.ctx.flushMapped(self.sc.ids, 0, rows * 4);

    if (rows > 256 and self.w.blocks.len > 20) {
        const mid: u32 = @intCast(self.w.blocks.len / 2);
        {
            const cb1 = self.ctx.beginCommandBuffer();
            var enc1 = cb1.beginCompute();
            self.encodeTarget(&enc1, rows, self.st.pos, true, self.st.kept, .{
                .logits_rows = 0,
                .start_block = 0,
                .stop_after_block = mid - 1,
                .continue_next = true,
                .capture_taps = capture_taps,
            });
            try cb1.commit();
            try self.ctx.waitIdle();
        }
        {
            const cb2 = self.ctx.beginCommandBuffer();
            var enc2 = cb2.beginCompute();
            self.encodeTarget(&enc2, rows, self.st.pos, true, self.st.kept, .{
                .logits_rows = if (compute_last_logits) 1 else 0,
                .start_block = mid,
                .skip_embed = true,
                .argmax_only = argmax_only,
                .capture_taps = capture_taps,
            });
            try cb2.commit();
            try self.ctx.waitIdle();
        }
    } else {
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeTarget(&enc, rows, self.st.pos, true, self.st.kept, .{ .logits_rows = if (compute_last_logits) 1 else 0, .argmax_only = argmax_only, .capture_taps = capture_taps });
        try cb.commit();
        try self.ctx.waitIdle();
    }

    self.st.pos += rows;
    self.st.kept = 0;
    if (compute_last_logits) {
        self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
        self.last_argmax = self.sc.tokens.slice(u32, 1)[0];
    }
}

pub fn syncMtpPrompt(self: *NemochonkModel, toks: []const u32, first_tok: u32, h_rows_buf: Buffer, h_start_row: usize, mtp_start_pos: u32) !u32 {
    // Sync MTP on prompt tokens [1..len-1] + first_tok paired with target's h_final[0..len-1]
    const rows: u32 = @intCast(toks.len);
    const ids_sl = self.sc.ids.slice(u32, rows);
    for (0..rows - 1) |i| ids_sl[i] = toks[i + 1];
    ids_sl[rows - 1] = first_tok;
    self.ctx.flushMapped(self.sc.ids, 0, rows * 4);

    const H: usize = self.w.c.hidden;
    const cb = self.ctx.beginCommandBuffer();
    var enc = cb.beginCompute();
    self.encodeMtpEx(
        &enc,
        self.sc.ids.view(0),
        h_rows_buf.view(h_start_row * H * 2),
        self.sc.mtp_h_out.view(0),
        self.sc.tokens.view(0),
        rows,
        mtp_start_pos,
        true,
        .{},
    );
    try cb.commit();
    try self.ctx.waitIdle();

    self.st.mtp_pos = mtp_start_pos + rows;
    self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
    return self.sc.tokens.slice(u32, 1)[0];
}

/// Generate up to `max_tokens` tokens, invoking `cb(token_id, user_data)` for each emitted token.
pub fn generate(
    self: *NemochonkModel,
    prompt_ids: []const u32,
    max_tokens: usize,
    sampling: samp.SamplingParams,
    enable_prefix_cache: bool,
    cb: model_mod.TokenCallback,
    user_data: ?*anyopaque,
) !GenStats {
    var stats = GenStats{ .prompt_tokens = prompt_ids.len };
    if (prompt_ids.len == 0 or max_tokens == 0) return stats;
    if (prompt_ids.len + 1 >= self.st.max_ctx) return error.ContextFull;

    const t_pf0 = os.nowNs();
    const H: usize = self.w.c.hidden;
    var prefix_matched: usize = 0;

    const use_df2 = self.use_dflash2 and self.dflash2 != null and sampling.temperature == 0.0;
    // 1. Check saved prefix snapshots for exact prompt prefix (and exact repeat) reuse!
    if (enable_prefix_cache) {
        const allow_exact = sampling.temperature == 0.0;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (&self.snaps, 0..) |*slot, si| {
            const sn = if (slot.*) |*s| s else continue;
            if (use_df2 and sn.df2 == null) continue;
            const len_ok = if (allow_exact) sn.tokens.len <= prompt_ids.len else sn.tokens.len < prompt_ids.len;
            if (sn.tokens.len > best_len and len_ok and
                std.mem.eql(u32, prompt_ids[0..sn.tokens.len], sn.tokens))
            {
                best_idx = si;
                best_len = sn.tokens.len;
            }
        }
        if (best_idx) |si| {
            try self.snaps[si].?.restore(self.ctx, &self.st, self.sc.h_final);
            if (use_df2) try self.dflash2.?.restoreSnap(&self.snaps[si].?.df2.?);
            self.last_argmax = self.snaps[si].?.last_argmax;
            prefix_matched = best_len;
            stats.cached_tokens = best_len;
        }
    }

    if (prefix_matched == 0) {
        self.st.reset();
        if (self.dflash2) |df| df.reset();
    }

    // 2. Chunked prefill of uncached prompt tokens (keeping MTP/DFlash2 state exactly synced!)
    const need_mtp = !use_df2 and self.use_mtp and self.w.mtp != null and sampling.temperature == 0.0;
    if (prefix_matched > 0 and prefix_matched < prompt_ids.len and need_mtp) {
        // Bridge the boundary row (pos = prefix_matched - 1): sc.h_final[0] holds restored h_last!
        const bridge_tok = prompt_ids[prefix_matched];
        self.sc.ids.slice(u32, 1)[0] = bridge_tok;
        self.ctx.flushMapped(self.sc.ids, 0, 4);
        const cb_br = self.ctx.beginCommandBuffer();
        var enc_br = cb_br.beginCompute();
        self.encodeMtpEx(&enc_br, self.sc.ids.view(0), self.sc.h_final.view(0), self.sc.mtp_h_out.view(0), null, 1, @intCast(prefix_matched - 1), true, .{});
        try cb_br.commit();
        try self.ctx.waitIdle();
        self.st.mtp_pos = @intCast(prefix_matched);
    }

    var cursor: usize = prefix_matched;
    var last_chunk_len: usize = if (prefix_matched == prompt_ids.len) 1 else 0;

    while (cursor < prompt_ids.len) {
        const rem = prompt_ids.len - cursor;
        const take = @min(rem, self.sc.rows_max);
        const is_last = (cursor + take == prompt_ids.len);
        const chunk_pos: u32 = @intCast(cursor);
        try prefillChunkTaps(self, prompt_ids[cursor .. cursor + take], is_last, sampling.temperature == 0.0, use_df2);
        if (use_df2) {
            const df = self.dflash2.?;
            const keep_win: usize = df.loaded.config.maxSpan() + df.loaded.config.block;
            const keep_from: usize = prompt_ids.len -| keep_win;
            if (cursor + take > keep_from) {
                if (cursor > df.end) df.from = @max(df.from, @as(u32, @intCast(cursor)));
                try df.absorbChunk(self, chunk_pos, @intCast(take));
            }
        }
        last_chunk_len = take;

        if (need_mtp) {
            if (!is_last) {
                const next_tok = prompt_ids[cursor + take];
                _ = try syncMtpPrompt(self, prompt_ids[cursor .. cursor + take], next_tok, self.sc.h_final, 0, @intCast(cursor));
            } else if (take > 1) {
                // Sync MTP on prompt rows [cursor .. cursor + take - 2] (depends only on prompt, NOT generated.
                const n_sync: u32 = @intCast(take - 1);
                const ids_sl = self.sc.ids.slice(u32, n_sync);
                for (0..n_sync) |si| ids_sl[si] = prompt_ids[cursor + si + 1];
                self.ctx.flushMapped(self.sc.ids, 0, n_sync * 4);
                const cb_mp = self.ctx.beginCommandBuffer();
                var enc_mp = cb_mp.beginCompute();
                self.encodeMtpEx(&enc_mp, self.sc.ids.view(0), self.sc.h_final.view(0), self.sc.mtp_h_out.view(0), null, n_sync, @intCast(cursor), true, .{});
                try cb_mp.commit();
                try self.ctx.waitIdle();
                self.st.mtp_pos = @intCast(cursor + n_sync);
            }
        }
        cursor += take;
    }

    // Save snapshot for prefix caching when prompt >= 64 tokens (st.pos == plen, st.mtp_pos == plen - 1!)
    if (enable_prefix_cache and prompt_ids.len >= 64 and prompt_ids.len > prefix_matched + 32) {
        if (self.snaps[self.next_snap]) |*old| old.deinit(self.a);
        var saved = PrefixSnapshot.save(
            self.a,
            self.ctx,
            &self.st,
            prompt_ids,
            self.sc.h_final,
            (last_chunk_len - 1) * H * 2,
            self.last_argmax,
        ) catch null;
        if (saved != null and use_df2) {
            saved.?.df2 = self.dflash2.?.saveSnap(self.a) catch null;
        }
        self.snaps[self.next_snap] = saved;
        if (self.snaps[self.next_snap] != null) self.next_snap = (self.next_snap + 1) % self.snaps.len;
    }

    stats.prefill_ms = @as(f64, @floatFromInt(os.nowNs() - t_pf0)) / 1e6;

    // First token
    var rng = samp.Rng.init(sampling.seed);
    var gen_hist: std.ArrayListUnmanaged(u32) = .empty;
    defer gen_hist.deinit(self.a);
    try gen_hist.ensureTotalCapacity(self.a, @min(@as(usize, self.st.max_ctx), prompt_ids.len +| max_tokens));
    try gen_hist.appendSlice(self.a, prompt_ids);

    var cur_tok: u32 = if (sampling.temperature == 0.0) self.last_argmax else blk: {
        try self.ctx.download(self.sc.logits, 0, std.mem.sliceAsBytes(self.host_logits));
        break :blk try samp.sampleF32(self.a, self.host_logits, sampling, &rng, null);
    };

    stats.generated_tokens = 1;
    try gen_hist.append(self.a, cur_tok);
    if (cur_tok == 2 or !(if (cb) |f| f(user_data, cur_tok) else true) or max_tokens == 1) return stats;

    const t_dec0 = os.nowNs();

    // 3. Native Vulkan DFlash2 Speculative Decode (100% bit-exact lossless adaptive K_eff!)
    if (use_df2) {
        try self.dflash2.?.decodeGreedy(self, cur_tok, max_tokens, cb, user_data, &stats);
        stats.decode_ms = @as(f64, @floatFromInt(os.nowNs() - t_dec0)) / 1e6;
        return stats;
    }

    // 3A. Plain decode path (when !need_mtp)
    if (!need_mtp) {
        while (stats.generated_tokens < max_tokens and self.st.pos + 1 < self.st.max_ctx) {
            const tok_arr = [_]u32{cur_tok};
            try prefillChunkEx(self, &tok_arr, true, sampling.temperature == 0.0);
            cur_tok = if (sampling.temperature == 0.0) self.last_argmax else blk: {
                try self.ctx.download(self.sc.logits, 0, std.mem.sliceAsBytes(self.host_logits));
                break :blk try samp.sampleF32(self.a, self.host_logits, sampling, &rng, null);
            };
            stats.generated_tokens += 1;
            try gen_hist.append(self.a, cur_tok);
            if (cur_tok == 2 or !(if (cb) |f| f(user_data, cur_tok) else true)) break;
        }
        stats.decode_ms = @as(f64, @floatFromInt(os.nowNs() - t_dec0)) / 1e6;
        return stats;
    }

    // 3B. Dynamic Confidence-Pruned Multi-Branch Tree MTP + 7-Token Copy Drafter (100% bit-exact!)
    if (self.use_tree_mtp and self.w.head.draft_lm_head != null) {
        try nc_tree.decodeGreedyTreeMtp(self, prompt_ids, cur_tok, last_chunk_len, max_tokens, cb, user_data, &stats);
        stats.decode_ms = @as(f64, @floatFromInt(os.nowNs() - t_dec0)) / 1e6;
        return stats;
    }

    // 3C. Linear Fused MTP Speculative Decode + Copy Drafter (when --no-tree)
    const depth: u32 = self.draft_depth;
    const last_h_row = last_chunk_len - 1;
    const d1_init = blk_d1: {
        self.sc.ids.slice(u32, 1)[0] = cur_tok;
        self.ctx.flushMapped(self.sc.ids, 0, 4);
        const cb_d1 = self.ctx.beginCommandBuffer();
        var enc_d1 = cb_d1.beginCompute();
        self.encodeMtpEx(
            &enc_d1,
            self.sc.ids.view(0),
            self.sc.h_final.view(last_h_row * H * 2),
            self.sc.mtp_h_out.view(0),
            self.sc.tokens.view(0),
            1,
            @intCast(prompt_ids.len - 1),
            true,
            .{},
        );
        try cb_d1.commit();
        try self.ctx.waitIdle();
        self.st.mtp_pos = @intCast(prompt_ids.len);
        self.ctx.invalidateMapped(self.sc.tokens, 0, 4);
        break :blk_d1 self.sc.tokens.slice(u32, 1)[0];
    };

    var sync_rows: u32 = 0;
    var next_d1: u32 = d1_init;
    var prev_landed: [8]u32 = @splat(0);
    var copy_cooldown: u32 = 0;
    var cur_d: u32 = @min(depth, 2);

    while (stats.generated_tokens < max_tokens and self.st.pos + 6 < self.st.max_ctx) {
        const rem_gen = max_tokens - stats.generated_tokens;
        if (rem_gen <= 1) {
            const tok_arr = [_]u32{cur_tok};
            try prefillChunkEx(self, &tok_arr, true, true);
            cur_tok = self.last_argmax;
            stats.generated_tokens += 1;
            try gen_hist.append(self.a, cur_tok);
            if (cb) |f| _ = f(user_data, cur_tok);
            break;
        }

        // Optional zero-cost Copy / N-gram Drafter when suffix matches recent history!
        var copy_buf: [4]u32 = undefined;
        const copy_k: u32 = if (self.use_copy_draft and copy_cooldown == 0 and sync_rows > 0)
            proposeCopyDraft(gen_hist.items, &copy_buf)
        else
            0;

        if (copy_k >= 2) {
            const ids_sl = self.sc.ids.slice(u32, copy_k + 1);
            ids_sl[0] = cur_tok;
            for (0..copy_k) |j| ids_sl[1 + j] = copy_buf[j];
            self.ctx.flushMapped(self.sc.ids, 0, (copy_k + 1) * 4);

            // First sync MTP on previous landed rows AND run target verify of copy tokens in ONE CB!
            const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
            @memcpy(sync_sl, prev_landed[0..sync_rows]);
            self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);

            const cb_run = self.ctx.beginCommandBuffer();
            var enc = cb_run.beginCompute();
            self.encodeMtpEx(&enc, self.sc.mtp_sync_ids.view(0), self.sc.h_final.view(0), self.sc.mtp_h_out.view(0), null, sync_rows, self.st.mtp_pos, true, .{});
            self.encodeTarget(&enc, copy_k + 1, self.st.pos, false, self.st.kept, .{ .logits_rows = copy_k + 1, .argmax_only = true });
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
                cur_tok = tok;
                stats.generated_tokens += 1;
                try gen_hist.append(self.a, tok);
                if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                    stopped = true;
                    break;
                }
            }
            self.st.pos += landed;
            self.st.kept = landed;
            sync_rows = landed;
            if (stopped) break;
            continue;
        }
        if (copy_cooldown > 0) copy_cooldown -= 1;

        // Standard Fused Single-CB Adaptive MTP Draft (cur_d in 1..depth) + Target Verify (cur_d + 1)!
        const step_d: u32 = @min(cur_d, @as(u32, @intCast(@min(rem_gen - 1, 4))));
        const ids_sl = self.sc.ids.slice(u32, step_d + 1);
        ids_sl[0] = cur_tok;
        if (sync_rows == 0) ids_sl[1] = next_d1;
        self.ctx.flushMapped(self.sc.ids, 0, (step_d + 1) * 4);

        if (sync_rows > 0) {
            const sync_sl = self.sc.mtp_sync_ids.slice(u32, sync_rows);
            @memcpy(sync_sl, prev_landed[0..sync_rows]);
            self.ctx.flushMapped(self.sc.mtp_sync_ids, 0, sync_rows * 4);
        }

        const cb_run = self.ctx.beginCommandBuffer();
        var enc = cb_run.beginCompute();
        self.encodeFusedMtpVerify(&enc, sync_rows, step_d, self.st.mtp_pos, self.st.pos, self.st.kept);
        try cb_run.commit();
        try self.ctx.waitIdle();

        self.ctx.invalidateMapped(self.sc.ids, 0, (step_d + 1) * 4);
        self.ctx.invalidateMapped(self.sc.tokens, 0, (step_d + 1) * 4);
        const drafted = self.sc.ids.slice(u32, step_d + 1);
        const verified = self.sc.tokens.slice(u32, step_d + 1);

        var accepted: u32 = 0;
        while (accepted < step_d and verified[accepted] == drafted[1 + accepted]) : (accepted += 1) {}
        if (accepted == step_d and cur_d < depth) {
            cur_d += 1;
        } else if (accepted < step_d and cur_d > 1) {
            cur_d -= 1;
        }
        const landed = accepted + 1;
        stats.spec_rounds += 1;
        stats.spec_accepted += accepted;

        var stopped = false;
        for (0..landed) |j| {
            const tok = verified[j];
            prev_landed[j] = tok;
            cur_tok = tok;
            stats.generated_tokens += 1;
            try gen_hist.append(self.a, tok);
            if (tok == 2 or !(if (cb) |f| f(user_data, tok) else true) or stats.generated_tokens >= max_tokens) {
                stopped = true;
                break;
            }
        }
        self.st.mtp_pos += sync_rows;
        self.st.pos += landed;
        self.st.kept = landed;
        sync_rows = landed;
        next_d1 = 0;
        if (stopped) break;
    }

    stats.decode_ms = @as(f64, @floatFromInt(os.nowNs() - t_dec0)) / 1e6;
    return stats;
}
