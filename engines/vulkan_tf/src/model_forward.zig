//! One forward: embeddings, the layer stack, the LM head and the GPU argmax in one command buffer.
const model = @import("model.zig");
const model_ergo = @import("model_ergo.zig");
const kops = @import("kernels_ops.zig");
const std = @import("std");
const Model = model.Model;
const transferToComputeBarrier = model.transferToComputeBarrier;

fn castU32(value: usize) error{IntegerOverflow}!u32 {
    return std.math.cast(u32, value) orelse error.IntegerOverflow;
}

fn ceilDivChecked(n: u32, d: u32) error{IntegerOverflow}!u32 {
    const sum = std.math.add(u32, n, d - 1) catch return error.IntegerOverflow;
    return sum / d;
}

pub fn forwardInternal(self: *Model, tokens: []const u32, want_logits: bool, all_row_logits: bool, advance_pos: bool) !u32 {
    if (tokens.len == 0) return error.EmptyPrompt;
    if (tokens.len > self.max_rows) return error.BatchTooLarge;
    const rows: u32 = std.math.cast(u32, tokens.len) orelse return error.IntegerOverflow;
    if (@as(usize, self.pos) + rows > self.max_context) return error.ContextLengthExceeded;
    // The embedding lookup does not clamp token ids, so an id past the vocabulary reads past the table.
    for (tokens) |t| if (t >= self.c.vocab_size) return error.InvalidToken;

    const c = self.c;
    const h: u32 = try castU32(c.hidden_size);
    const vocab: u32 = try castU32(c.vocab_size);
    const embed_groups = try ceilDivChecked(h, kops.vec_wg_size);
    const logit_rows: u32 = if (all_row_logits) rows else 1;
    const total_l: u32 = if (want_logits and c.final_logit_softcap > 0.0)
        std.math.mul(u32, logit_rows, vocab) catch return error.IntegerOverflow
    else
        0;
    const softcap_groups = if (total_l > 0) try ceilDivChecked(total_l, kops.vec_wg_size) else 0;
    if (c.arch == .ergo) {
        try model_ergo.validateForward(self, rows, want_logits, all_row_logits);
    } else {
        if (c.num_layers == 0 or self.w.layers.len == 0) return error.NoLayers;
        if (c.num_layers > self.w.layers.len or c.num_layers > c.layer_is_sliding.len) {
            return error.LayerCountMismatch;
        }
    }

    try self.ctx.upload(self.tokens_buf, 0, std.mem.sliceAsBytes(tokens));

    // Record entire forward pass (optional verify snapshot + all layers + LM head + argmax) into ONE CommandBuffer.
    const cb = self.ctx.beginCommandBuffer();
    if (!advance_pos) {
        var did_snap = false;
        if (self.gdn_conv_buf.len > 0 and self.verify_snap_gdn_conv != null) {
            cb.copyBuffer(self.verify_snap_gdn_conv.?, 0, self.gdn_conv_buf, 0, self.gdn_conv_buf.len);
            did_snap = true;
        }
        if (self.gdn_state_buf.len > 0 and self.verify_snap_gdn_state != null) {
            cb.copyBuffer(self.verify_snap_gdn_state.?, 0, self.gdn_state_buf, 0, self.gdn_state_buf.len);
            did_snap = true;
        }
        if (self.mamba_conv_state_buf.len > 0 and self.verify_snap_mamba_conv != null) {
            cb.copyBuffer(self.verify_snap_mamba_conv.?, 0, self.mamba_conv_state_buf, 0, self.mamba_conv_state_buf.len);
            did_snap = true;
        }
        if (self.mamba_ssm_state_buf.len > 0 and self.verify_snap_mamba_ssm != null) {
            cb.copyBuffer(self.verify_snap_mamba_ssm.?, 0, self.mamba_ssm_state_buf, 0, self.mamba_ssm_state_buf.len);
            did_snap = true;
        }
        if (self.short_conv_state_buf.len > 0 and self.verify_snap_sc != null) {
            cb.copyBuffer(self.verify_snap_sc.?, 0, self.short_conv_state_buf, 0, self.short_conv_state_buf.len);
            did_snap = true;
        }
        if (did_snap) transferToComputeBarrier(self.ctx, cb.handle);
    }
    var enc = cb.beginCompute();

    // 1. Embedding lookup -> h_buf (+ optional VLM vision embedding splice).
    enc.setPipeline(self.p.embed);
    enc.setBuffer(self.tokens_buf, 0, 0);
    enc.setRef(self.w.embed.codes, 1);
    enc.setRef(self.w.embed.scales, 2);
    enc.setRef(self.w.embed.biases, 3);
    enc.setBuffer(self.h_buf, 0, 4);
    enc.setU32Pair(h, rows, 5);
    enc.setF32U32(c.embed_scale, 0, 6);
    enc.dispatchGroups(embed_groups, rows, 1);
    enc.barrier();

    if (self.splice_embs_ref) |vref| {
        enc.setPipeline(self.p.splice_embs_f32.?);
        enc.setBuffer(self.h_buf, 0, 0);
        enc.setRef(vref, 1);
        enc.setBuffer(self.splice_idx_buf.?, 0, 2);
        enc.setU32Pair(h, rows, 3);
        enc.dispatchGroups(embed_groups, rows, 1);
        enc.barrier();
    }

    // 2. Layer 0..L-1 transformer stack (dedicated Ergo path or standard transformer stack).
    if (c.arch == .ergo) {
        try model_ergo.forwardErgoLayersValidated(self, &enc, rows, want_logits, all_row_logits);
    } else {
        self.forwardStackLayers(&enc, rows, want_logits, all_row_logits, advance_pos);
    }

    // 3. LM head + optional softcap + GPU argmax on final token (or all rows for verify).
    if (want_logits) {
        const out_logits = if (all_row_logits) self.verify_logits_buf.? else self.logits_buf;
        _ = self.dispatchLinear(&enc, self.normed_buf.view(0), self.w.lm_head, out_logits.view(0), logit_rows, false);
        enc.barrier();

        if (c.final_logit_softcap > 0.0) {
            enc.setPipeline(self.p.logit_softcap.?);
            enc.setBuffer(out_logits, 0, 0);
            enc.setU32Pair(total_l, 0, 1);
            enc.setF32U32(c.final_logit_softcap, 0, 2);
            enc.dispatchGroups(softcap_groups, 1, 1);
            enc.barrier();
        }

        enc.setPipeline(self.p.argmax_f32);
        enc.setBuffer(out_logits, 0, 0);
        enc.setBuffer(self.out_tok_buf, 0, 1);
        enc.setU32Pair(vocab, logit_rows, 2);
        enc.dispatchGroups(1, logit_rows, 1);
    }

    enc.end();
    try cb.commit();
    try self.ctx.waitIdle();

    if (advance_pos) self.pos += rows;
    if (!want_logits or all_row_logits) return 0;

    var out_tok: u32 = 0;
    try self.ctx.download(self.out_tok_buf, 0, std.mem.asBytes(&out_tok));
    return out_tok;
}

test "forward: token ids past the vocabulary refuse before upload or moving pos" {
    var m: Model = undefined;
    m.pos = 3;
    m.max_rows = 4;
    m.max_context = 16;
    m.c.vocab_size = 10;
    try std.testing.expectError(error.InvalidToken, forwardInternal(&m, &.{ 1, 10 }, true, false, true));
    try std.testing.expectError(error.InvalidToken, forwardInternal(&m, &.{std.math.maxInt(u32)}, false, true, false));
    try std.testing.expectEqual(@as(u32, 3), m.pos);
}

test "forward: zero or missing layer tables refuse before GPU work" {
    const weights = @import("weights.zig");
    var empty_layers = [_]weights.LayerWeights{};
    var one_layer = [_]weights.LayerWeights{.{}};
    var m: Model = undefined;
    m.pos = 0;
    m.max_rows = 4;
    m.max_context = 16;
    m.c.arch = .qwen2_dense;
    m.c.num_layers = 0;
    m.c.hidden_size = 8;
    m.c.vocab_size = 10;
    m.c.final_logit_softcap = 0.0;
    m.w.layers = &empty_layers;

    try std.testing.expectError(error.NoLayers, forwardInternal(&m, &.{0}, false, false, true));
    m.c.num_layers = 1;
    try std.testing.expectError(error.NoLayers, forwardInternal(&m, &.{0}, true, false, true));

    m.c.num_layers = 2;
    m.w.layers = &one_layer;
    try std.testing.expectError(error.LayerCountMismatch, forwardInternal(&m, &.{0}, false, false, true));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
}

test "forward: u32 geometry and logit product overflow refuse before GPU work" {
    const weights = @import("weights.zig");
    var layers = [_]weights.LayerWeights{.{}};
    var m: Model = undefined;
    m.pos = 0;
    m.max_rows = 4;
    m.max_context = 16;
    m.c.arch = .qwen2_dense;
    m.c.num_layers = 1;
    m.c.hidden_size = 8;
    m.c.vocab_size = 10;
    m.c.final_logit_softcap = 0.0;
    m.w.layers = &layers;

    m.c.hidden_size = @as(usize, std.math.maxInt(u32)) + 1;
    try std.testing.expectError(error.IntegerOverflow, forwardInternal(&m, &.{0}, true, false, true));

    m.c.hidden_size = 8;
    m.c.vocab_size = @as(usize, std.math.maxInt(u32)) + 1;
    try std.testing.expectError(error.IntegerOverflow, forwardInternal(&m, &.{0}, true, false, true));

    m.c.vocab_size = std.math.maxInt(u32);
    m.c.final_logit_softcap = 1.0;
    try std.testing.expectError(error.IntegerOverflow, forwardInternal(&m, &.{ 0, 0 }, true, true, false));
    try std.testing.expectEqual(@as(u32, 0), m.pos);
}
