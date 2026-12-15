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
        return staging.prefillWithEmbeddings(self, prompt, vis_embs, image_token_id, chunk_size);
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
