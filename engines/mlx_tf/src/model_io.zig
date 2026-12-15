//! model: reset, prefill, prefillWithEmbeddings, step, stepWithLogits, forwardCommitChain in their own module.
const owner_mod = @import("model.zig");
const Model = owner_mod.Model;
const nowMs = owner_mod.nowMs;
const executeForward = owner_mod.Model.executeForward;

pub const Methods = struct {
    pub fn reset(self: *Model) void {
        @memset(self.gdn_state_buf.ptr[0..self.gdn_state_buf.len], 0);
        @memset(self.gdn_hist_buf.ptr[0..self.gdn_hist_buf.len], 0);
        @memset(self.gdn_hist_alt_buf.ptr[0..self.gdn_hist_alt_buf.len], 0);
        if (self.c.arch == .nemotron_h) {
            @memset(self.mamba_state_buf.ptr[0..self.mamba_state_buf.len], 0);
            @memset(self.mamba_hist_buf.ptr[0..self.mamba_hist_buf.len], 0);
            @memset(self.mamba_hist_alt_buf.ptr[0..self.mamba_hist_alt_buf.len], 0);
        }
        if (self.c.is_lfm) {
            @memset(self.lfm_hist_buf.ptr[0..self.lfm_hist_buf.len], 0);
        }
        self.pos = 0;
    }

    pub fn prefill(self: *Model, prompt: []const u32, chunk_size: u32) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        const req = if (chunk_size == 0) self.prefillChunkSize() else chunk_size;
        const cap = @min(req, self.max_rows);
        var offset: usize = 0;
        var next_tok: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, cap));
            const is_last = (offset + n == prompt.len);
            next_tok = try self.forwardCommitChain(prompt[offset..][0..n], is_last, is_last);
            offset += n;
        }
        return next_tok;
    }

    pub fn prefillWithEmbeddings(
        self: *Model,
        prompt: []const u32,
        vis_embs: []const u16,
        image_token_id: u32,
        chunk_size: u32,
    ) !u32 {
        if (prompt.len == 0) return error.EmptyPrompt;
        if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
        if (vis_embs.len == 0) return self.prefill(prompt, chunk_size);
        const total_vis: usize = vis_embs.len / self.c.hidden_size;

        const vis_buf = try self.ctx.allocBuffer(vis_embs.len * 2);
        defer self.ctx.freeBuffer(vis_buf);
        @memcpy(vis_buf.slice(u16, vis_embs.len), vis_embs);
        self.ctx.commitResidency();

        const req = if (chunk_size == 0) self.prefillChunkSize() else chunk_size;
        const cap = @min(req, self.max_rows);
        const safe_toks = try self.a.alloc(u32, cap);
        defer self.a.free(safe_toks);

        self.splice_embs_ref = vis_buf.view(0);
        defer self.splice_embs_ref = null;

        var offset: usize = 0;
        var vis_cursor: usize = 0;
        var next_tok: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, cap));
            const is_last = (offset + n == prompt.len);
            const sidx = self.splice_idx_buf.slice(i32, n);
            var has_any_vis = false;
            for (0..n) |r| {
                const tid = prompt[offset + r];
                if (tid == image_token_id and vis_cursor < total_vis) {
                    sidx[r] = @intCast(vis_cursor);
                    safe_toks[r] = 0; // safe in-bounds dummy for embed_lookup; overwritten by splice_vision_embs
                    vis_cursor += 1;
                    has_any_vis = true;
                } else {
                    sidx[r] = -1;
                    safe_toks[r] = tid;
                }
            }
            self.splice_embs_ref = if (has_any_vis) vis_buf.view(0) else null;
            next_tok = try self.forwardCommitChain(safe_toks[0..n], is_last, is_last);
            offset += n;
        }
        return next_tok;
    }

    pub fn step(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, false);
    }

    pub fn stepWithLogits(self: *Model, token: u32) !u32 {
        const one = [1]u32{token};
        return self.forwardCommitChain(&one, true, true);
    }

    pub fn forwardCommitChain(self: *Model, tokens: []const u32, want_logits: bool, need_full_logits: bool) !u32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        if (tokens.len > self.max_rows) return error.BatchTooLarge;
        const rows: u32 = @intCast(tokens.len);
        if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;

        const t_start = nowMs();

        const tok_dst = self.tokens_buf.slice(u32, rows);
        const pos_dst = self.positions_buf.slice(u32, rows);
        const slot_dst = self.kv_slots_buf.slice(u32, rows);
        const seq_dst = self.seq_lens_buf.slice(u32, rows);
        const win_dst = self.conv_windows_buf.slice([4]u32, rows);
        const step_dst = self.scan_steps_buf.slice(u32, rows);

        for (0..rows) |r| {
            const ur: u32 = @intCast(r);
            tok_dst[r] = tokens[r];
            pos_dst[r] = self.pos + ur;
            slot_dst[r] = self.pos + ur;
            seq_dst[r] = self.pos + ur + 1;
            win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
            step_dst[r] = ur;
        }

        try self.executeForward(rows, want_logits, true, false, need_full_logits, false, 0, t_start);
        self.pos += rows;
        return if (want_logits) self.out_tok_buf.slice(u32, 1)[0] else 0;
    }
};
