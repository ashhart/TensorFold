//! Chain staging and drain-gated embeddings splice ownership for Model forward passes.
const std = @import("std");
const owner_life = @import("owner_lifecycle.zig");

/// Writes one chain's staging rows and returns the row count; any refusal returns before the first staging write.
pub fn stageChain(m: anytype, tokens: []const u32) !u32 {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > m.max_rows) return error.BatchTooLarge;
    const rows: u32 = @intCast(tokens.len);
    if (@as(usize, m.pos) + rows > m.max_context) return error.ContextLengthExceeded;
    try owner_life.admitStaging(m);

    const tok_dst = m.tokens_buf.slice(u32, rows);
    const pos_dst = m.positions_buf.slice(u32, rows);
    const slot_dst = m.kv_slots_buf.slice(u32, rows);
    const seq_dst = m.seq_lens_buf.slice(u32, rows);
    const win_dst = m.conv_windows_buf.slice([4]u32, rows);
    const step_dst = m.scan_steps_buf.slice(u32, rows);
    for (0..rows) |r| {
        const ur: u32 = @intCast(r);
        tok_dst[r] = tokens[r];
        pos_dst[r] = m.pos + ur;
        slot_dst[r] = m.pos + ur;
        seq_dst[r] = m.pos + ur + 1;
        win_dst[r] = .{ ur, ur + 1, ur + 2, ur + 3 };
        step_dst[r] = ur;
    }
    return rows;
}

/// Runs embeddings-spliced prefill while retaining `vis_buf` across unproven GPU waits until completion is proven.
pub fn prefillWithEmbeddings(
    self: anytype,
    prompt: []const u32,
    vis_embs: []const u16,
    image_token_id: u32,
    chunk_size: u32,
) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
    if (vis_embs.len == 0) return self.prefill(prompt, chunk_size);
    try owner_life.admitStaging(self);
    if (!owner_life.releaseRetainedSplice(self)) return error.ModelBusy;
    const req = if (chunk_size == 0) self.prefillChunkSize() else chunk_size;
    const cap = @min(req, self.max_rows);
    if (cap == 0) return error.BatchTooLarge;
    const total_vis: usize = if (self.c.hidden_size > 0) vis_embs.len / self.c.hidden_size else 0;
    if (total_vis > std.math.maxInt(i32)) return error.BufferAllocFailed;
    const vis_bytes = std.math.mul(usize, vis_embs.len, 2) catch return error.BufferAllocFailed;

    const vis_buf = try self.ctx.allocBuffer(vis_bytes);
    self.retained_splice_buf = vis_buf;
    defer _ = owner_life.releaseRetainedSplice(self);
    @memcpy(vis_buf.slice(u16, vis_embs.len), vis_embs);
    self.ctx.commitResidency();

    const safe_toks = try self.a.alloc(u32, cap);
    defer self.a.free(safe_toks);

    self.splice_embs_ref = vis_buf.view(0);
    defer self.splice_embs_ref = null;

    var offset: usize = 0;
    var vis_cursor: usize = 0;
    var next_tok: u32 = 0;
    while (offset < prompt.len) {
        if (offset > 0) try owner_life.admitStaging(self);
        const n: u32 = @intCast(@min(prompt.len - offset, cap));
        const is_last = (offset + n == prompt.len);
        const sidx = self.splice_idx_buf.slice(i32, n);
        var has_any_vis = false;
        for (0..n) |r| {
            const tid = prompt[offset + r];
            if (tid == image_token_id and vis_cursor < total_vis) {
                sidx[r] = @intCast(vis_cursor);
                safe_toks[r] = 0;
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
