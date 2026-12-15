//! model: reset, prefill, prefillWithEmbeddings, step, stepWithLogits, forwardCommitChain in their own module.
const owner_mod = @import("model.zig");
const Model = owner_mod.Model;
const nowMs = owner_mod.nowMs;
const executeForward = owner_mod.Model.executeForward;
const owner_life = @import("owner_lifecycle.zig");
const staging = @import("model_staging.zig");

pub const Methods = struct {
    /// Resets when the context is idle; a refusal is latched, so staging fails closed until a reset succeeds.
    pub fn reset(self: *Model) void {
        _ = owner_life.resetModel(self);
    }

    pub fn resetChecked(self: *Model) error{ResetRefused}!void {
        return owner_life.resetChecked(self);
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
        try owner_life.admitStaging(self);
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
        const t_start = nowMs();
        const rows = try staging.stageChain(self, tokens);

        try self.executeForward(rows, want_logits, true, false, need_full_logits, false, 0, t_start);
        self.pos += rows;
        return if (want_logits) self.out_tok_buf.slice(u32, 1)[0] else 0;
    }
};
