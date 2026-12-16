//! Prompt passes, single steps, logits sampling and generation on a loaded model.
const model = @import("model.zig");
const os = @import("os.zig");
const samp_mod = @import("sampler.zig");
const std = @import("std");
const BufferRef = model.BufferRef;
const GenOptions = model.GenOptions;
const GenStats = model.GenStats;
const Model = model.Model;
const TapChunkCallback = model.TapChunkCallback;
const TokenCallback = model.TokenCallback;
const buildSpliceEmbeddingsF32 = model.buildSpliceEmbeddingsF32;
const max_tap_layers = model.max_tap_layers;

pub fn prefill(self: *Model, prompt: []const u32) !u32 {
    return self.prefillWithTaps(prompt, null, null);
}

pub fn prefillWithTaps(self: *Model, prompt: []const u32, on_chunk: TapChunkCallback, ud: ?*anyopaque) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
    var off: usize = 0;
    var next_tok: u32 = 0;
    var taps_arr: [max_tap_layers]BufferRef = undefined;
    while (off < prompt.len) {
        const n: u32 = @intCast(@min(prompt.len - off, self.max_rows));
        const is_last = (off + n == prompt.len);
        next_tok = try self.forwardInternal(prompt[off..][0..n], is_last, false, true);
        if (on_chunk) |cb| {
            const nt = self.tapRefs(&taps_arr);
            if (nt > 0) try cb(ud, taps_arr[0..nt], n);
        }
        off += n;
    }
    return next_tok;
}

pub fn prefillWithEmbeddings(self: *Model, prompt: []const u32, vis_embs_f32: []const f32, image_token_id: u32) !u32 {
    if (prompt.len == 0) return error.EmptyPrompt;
    if (@as(usize, self.pos) + prompt.len > self.max_context) return error.ContextLengthExceeded;
    if (vis_embs_f32.len == 0) return self.prefill(prompt);
    // One placeholder per image row: prompt text that spells the placeholder would shift every row after it.
    var placeholders: usize = 0;
    for (prompt) |tid| placeholders += @intFromBool(tid == image_token_id);
    if (self.c.hidden_size == 0 or vis_embs_f32.len % self.c.hidden_size != 0) return error.ImageTokenMismatch;
    if (placeholders != vis_embs_f32.len / self.c.hidden_size) return error.ImageTokenMismatch;

    if (self.p.splice_embs_f32 == null) {
        const sp_spv = try buildSpliceEmbeddingsF32(self.a);
        defer self.a.free(sp_spv);
        self.p.splice_embs_f32 = try self.ctx.createPipeline(sp_spv, "splice_embs_f32", false);
    }
    if (self.splice_idx_buf == null) {
        self.splice_idx_buf = try self.allocHostScratch(@as(usize, self.max_rows) * 4);
    }

    const total_vis: usize = vis_embs_f32.len / self.c.hidden_size;
    const vis_buf = try self.ctx.allocDeviceBuffer(vis_embs_f32.len * 4);
    defer self.ctx.freeBuffer(vis_buf);
    try self.ctx.upload(vis_buf, 0, std.mem.sliceAsBytes(vis_embs_f32));

    const safe_toks = try self.a.alloc(u32, self.max_rows);
    defer self.a.free(safe_toks);
    const sidx = try self.a.alloc(i32, self.max_rows);
    defer self.a.free(sidx);

    defer self.splice_embs_ref = null;

    var off: usize = 0;
    var vis_cursor: usize = 0;
    var next_tok: u32 = 0;
    while (off < prompt.len) {
        const n: u32 = @intCast(@min(prompt.len - off, self.max_rows));
        const is_last = (off + n == prompt.len);
        var has_any_vis = false;
        for (0..n) |r| {
            const tid = prompt[off + r];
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
        if (has_any_vis) {
            try self.ctx.upload(self.splice_idx_buf.?, 0, std.mem.sliceAsBytes(sidx[0..n]));
            self.splice_embs_ref = vis_buf.view(0);
        } else {
            self.splice_embs_ref = null;
        }
        next_tok = try self.forwardInternal(safe_toks[0..n], is_last, false, true);
        off += n;
    }
    return next_tok;
}

pub fn step(self: *Model, token: u32) !u32 {
    const one = [1]u32{token};
    return self.forwardInternal(&one, true, false, true);
}

pub fn downloadLogits(self: *Model) ![]const f32 {
    try self.ctx.download(self.logits_buf, 0, std.mem.sliceAsBytes(self.host_logits));
    return self.host_logits;
}

pub fn sampleLogits(
    self: *Model,
    params: samp_mod.SamplingParams,
    rng: *samp_mod.Rng,
    seen_counts: ?*const std.AutoHashMap(u32, u32),
) !u32 {
    const logits = try self.downloadLogits();
    return samp_mod.sampleF32(self.a, logits, params, rng, seen_counts);
}

pub fn generateFromFirstToken(
    self: *Model,
    prompt_ids: []const u32,
    initial_tok: u32,
    cached_tokens: u32,
    prefill_ms: f64,
    opts: GenOptions,
    cb: TokenCallback,
    user_data: ?*anyopaque,
    out_gen_tokens: ?*std.ArrayList(u32),
) !GenStats {
    const t_dec_all = os.nowMs();
    const max_toks: u32 = @intCast(@min(@as(usize, opts.max_tokens), @as(usize, self.max_context) -| prompt_ids.len));
    const sp = opts.sampling;
    const has_penalties = (sp.repetition_penalty != 1.0 and sp.repetition_penalty > 0.0) or
        sp.frequency_penalty != 0.0 or sp.presence_penalty != 0.0;
    const need_sample = (sp.temperature > 1e-6) or has_penalties;

    var rng = samp_mod.Rng.init(sp.seed);
    var counts = std.AutoHashMap(u32, u32).init(self.a);
    defer counts.deinit();
    if (has_penalties) {
        for (prompt_ids) |pid| {
            const gop = try counts.getOrPut(pid);
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
    }

    var next_tok = initial_tok;
    if (need_sample) {
        next_tok = try self.sampleLogits(sp, &rng, if (has_penalties) &counts else null);
    }

    var generated: u32 = 0;
    const td0 = os.nowMs();
    while (generated < max_toks) {
        if (opts.stop_on_eos and self.c.isEos(next_tok)) break;
        if (has_penalties) {
            const gop = try counts.getOrPut(next_tok);
            gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
        }
        if (out_gen_tokens) |list| try list.append(self.a, next_tok);
        if (cb) |f| {
            if (!f(user_data, next_tok)) break;
        }
        generated += 1;
        if (generated >= max_toks) break;
        next_tok = try self.step(next_tok);
        if (need_sample) {
            next_tok = try self.sampleLogits(sp, &rng, if (has_penalties) &counts else null);
        }
    }
    const decode_ms = os.nowMs() - td0;
    const total_ms = prefill_ms + (os.nowMs() - t_dec_all);
    const decode_steps: u32 = if (generated > 1) generated - 1 else 0;
    const tps: f64 = if (decode_steps > 0 and decode_ms > 0.0)
        @as(f64, @floatFromInt(decode_steps)) / (decode_ms / 1000.0)
    else
        0.0;

    return .{
        .prompt_tokens = @intCast(prompt_ids.len),
        .completion_tokens = generated,
        .rounds = generated,
        .cached_tokens = cached_tokens,
        .prefill_ms = prefill_ms,
        .decode_ms = decode_ms,
        .total_ms = total_ms,
        .tok_per_sec = tps,
    };
}

pub fn generate(
    self: *Model,
    prompt_ids: []const u32,
    opts: GenOptions,
    cb: TokenCallback,
    user_data: ?*anyopaque,
) !GenStats {
    if (prompt_ids.len == 0) return error.EmptyPrompt;
    if (prompt_ids.len >= self.max_context) return error.ContextLengthExceeded;

    try self.reset();
    const tp0 = os.nowMs();
    const next_tok = try self.prefill(prompt_ids);
    const prefill_ms = os.nowMs() - tp0;
    return self.generateFromFirstToken(prompt_ids, next_tok, 0, prefill_ms, opts, cb, user_data, null);
}

test "model: image placeholders must match the image embedding rows before any device work" {
    var m: Model = undefined;
    m.pos = 0;
    m.max_context = 64;
    m.c.hidden_size = 2;
    const one_row = [_]f32{ 1, 2 };
    const two_rows = [_]f32{ 1, 2, 3, 4 };
    try std.testing.expectError(error.ImageTokenMismatch, m.prefillWithEmbeddings(&.{ 1, 999, 999, 2 }, &one_row, 999));
    try std.testing.expectError(error.ImageTokenMismatch, m.prefillWithEmbeddings(&.{ 1, 999, 2 }, &two_rows, 999));
    try std.testing.expectError(error.ImageTokenMismatch, m.prefillWithEmbeddings(&.{ 1, 999, 2 }, two_rows[0..3], 999));
}
