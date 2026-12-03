//! Generation with the drafter: from a prefilled target, or a whole model run.
const drafter = @import("drafter.zig");
const model_mod = @import("model.zig");
const os = @import("os.zig");
const spec_mod = @import("speculate.zig");
const std = @import("std");
const BufferRef = drafter.BufferRef;
const DFlashDrafter = drafter.DFlashDrafter;
const DFlashRunner = drafter.DFlashRunner;
const Model = drafter.Model;
const TargetVerifyHooks = drafter.TargetVerifyHooks;
const max_block_size = drafter.max_block_size;
const max_target_layers = drafter.max_target_layers;
const GatherTapParams = drafter.GatherTapParams;
const ceilDiv = drafter.ceilDiv;
const max_ctx_batch = drafter.max_ctx_batch;

pub fn generateFromPrefilled(
    self: *DFlashRunner,
    prompt: []const u32,
    first_tok: u32,
    max_tokens: usize,
    stop_on_eos: bool,
    hooks: TargetVerifyHooks,
    on_token: model_mod.TokenCallback,
    cb_ctx: ?*anyopaque,
) !spec_mod.SpecStats {
    const m = self.drafter.target;
    self.verifier.reset();
    self.suffix.reset();
    try self.suffix.appendSlice(prompt);

    if (max_tokens == 0) return self.verifier.stats;
    const td0 = os.nowMs();
    var pending = first_tok;

    if (stop_on_eos and m.c.isEos(pending)) return self.verifier.stats;
    if (on_token) |f| {
        if (!f(cb_ctx, pending)) return self.verifier.stats;
    }
    var emitted_total: usize = 1;
    self.verifier.stats.tokens_generated = emitted_total;

    var row_tokens: [max_block_size + 1]u32 = undefined;
    var target_picks: [max_block_size + 1]u32 = undefined;
    var tap_refs: [max_target_layers]BufferRef = undefined;

    while (emitted_total < max_tokens) {
        const rem = max_tokens - emitted_total;
        const room: usize = if (m.pos < m.max_context) m.max_context - m.pos else 0;
        if (room == 0) break;

        const k_want = self.verifier.recommendedLookahead(rem, room);
        var n_draft: usize = 0;
        row_tokens[0] = pending;

        if (k_want > 0) {
            const copy_prop = self.suffix.propose(pending, k_want);
            if (copy_prop.match_len >= 6 and copy_prop.len >= 4) {
                n_draft = @min(copy_prop.len, max_block_size);
                @memcpy(row_tokens[1 .. 1 + n_draft], copy_prop.tokens[0..n_draft]);
            } else {
                const td_s = os.nowMs();
                const blk = try self.drafter.proposeBlock(pending, @intCast(k_want));
                self.verifier.stats.draft_ms += os.nowMs() - td_s;
                n_draft = blk.len;
                @memcpy(row_tokens[1 .. 1 + n_draft], blk.slice());
            }
        }

        const tv_s = os.nowMs();
        try hooks.verify_chain(hooks.user_data, row_tokens[0 .. 1 + n_draft], target_picks[0 .. 1 + n_draft]);
        self.verifier.stats.verify_ms += os.nowMs() - tv_s;

        const vres = self.verifier.verifyGreedyChain(row_tokens[1 .. 1 + n_draft], target_picks[0 .. 1 + n_draft]);
        try self.suffix.append(pending);

        var hit_stop = false;
        var kept_cnt: usize = 1;
        const emitted = vres.emittedSlice();
        for (emitted, 0..) |tok, idx| {
            if (stop_on_eos and m.c.isEos(tok)) {
                hit_stop = true;
                break;
            }
            if (on_token) |f| {
                if (!f(cb_ctx, tok)) {
                    hit_stop = true;
                    break;
                }
            }
            emitted_total += 1;
            if (idx < vres.accepted_drafts) {
                try self.suffix.append(tok);
                kept_cnt = idx + 2;
            }
            if (emitted_total >= max_tokens) {
                hit_stop = true;
                break;
            }
        }

        const keep_slice = vres.kept_rows[0..@min(kept_cnt, vres.kept_count)];
        const n_taps = try hooks.commit_kept(hooks.user_data, keep_slice, &tap_refs);
        if (n_taps > 0) {
            try self.drafter.absorbTapBuffers(tap_refs[0..n_taps], keep_slice);
        }

        pending = vres.next_pending;
        if (hit_stop) break;
    }

    self.verifier.stats.tokens_generated = emitted_total;
    self.verifier.stats.decode_ms = os.nowMs() - td0;
    if (os.getEnv("VULKAN_TF_DFLASH_PROFILE") != null) {
        const vs = self.verifier.stats;
        const other = vs.decode_ms - vs.draft_ms - vs.verify_ms;
        std.debug.print("DFlashProfile: rounds={d} draft={d:.1}ms ({d:.1}/r) verify={d:.1}ms ({d:.1}/r) commit+absorb={d:.1}ms ({d:.1}/r)\n", .{
            vs.rounds,
            vs.draft_ms,
            if (vs.rounds > 0) vs.draft_ms / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
            vs.verify_ms,
            if (vs.rounds > 0) vs.verify_ms / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
            other,
            if (vs.rounds > 0) other / @as(f64, @floatFromInt(vs.rounds)) else 0.0,
        });
    }
    return self.verifier.stats;
}

pub fn generateModel(
    self: *DFlashRunner,
    prompt: []const u32,
    max_tokens: usize,
    stop_on_eos: bool,
    on_token: model_mod.TokenCallback,
    cb_ctx: ?*anyopaque,
) !model_mod.GenStats {
    const m = self.drafter.target;
    self.drafter.reset();
    try m.reset();
    try m.enableTaps(self.drafter.c.target_layer_ids[0..self.drafter.c.num_target_layers]);

    const TapCtx = struct {
        drafter: *DFlashDrafter,
        rows_buf: [256]u32 = blk: {
            var arr: [256]u32 = undefined;
            for (0..256) |i| arr[i] = @intCast(i);
            break :blk arr;
        },

        fn onChunk(ud: ?*anyopaque, taps: []const BufferRef, n_rows: u32) anyerror!void {
            const tc: *@This() = @ptrCast(@alignCast(ud.?));
            var off: usize = 0;
            while (off < n_rows) {
                const take = @min(@as(usize, n_rows) - off, tc.rows_buf.len);
                var slice_rows: [256]u32 = undefined;
                for (0..take) |i| slice_rows[i] = @intCast(off + i);
                try tc.drafter.absorbTapBuffers(taps, slice_rows[0..take]);
                off += take;
            }
        }
    };
    var tap_ctx = TapCtx{ .drafter = self.drafter };

    const t_total0 = os.nowMs();
    const first_tok = try m.prefillWithTaps(prompt, TapCtx.onChunk, &tap_ctx);
    const prefill_ms = os.nowMs() - t_total0;

    const VerifyCtx = struct {
        m: *Model,
        last_tokens: [max_block_size + 1]u32 = @splat(0),
        last_len: usize = 0,

        fn verifyChain(ud: ?*anyopaque, row_toks: []const u32, out_argmax: []u32) anyerror!void {
            const vc: *@This() = @ptrCast(@alignCast(ud.?));
            vc.last_len = @min(row_toks.len, vc.last_tokens.len);
            @memcpy(vc.last_tokens[0..vc.last_len], row_toks[0..vc.last_len]);
            try vc.m.forwardVerify(row_toks, out_argmax);
        }

        fn commitKept(ud: ?*anyopaque, kept_rows: []const u32, out_taps: []BufferRef) anyerror!usize {
            const vc: *@This() = @ptrCast(@alignCast(ud.?));
            return vc.m.commitVerified(kept_rows, vc.last_tokens[0..vc.last_len], out_taps);
        }
    };
    var vctx = VerifyCtx{ .m = m };
    const hooks = TargetVerifyHooks{
        .user_data = &vctx,
        .verify_chain = VerifyCtx.verifyChain,
        .commit_kept = VerifyCtx.commitKept,
    };

    const sstats = try self.generateFromPrefilled(prompt, first_tok, max_tokens, stop_on_eos, hooks, on_token, cb_ctx);
    const total_ms = os.nowMs() - t_total0;
    return .{
        .prompt_tokens = @intCast(prompt.len),
        .completion_tokens = @intCast(sstats.tokens_generated),
        .rounds = @intCast(sstats.rounds),
        .drafts_accepted = @intCast(sstats.drafts_accepted),
        .drafts_proposed = @intCast(sstats.drafts_proposed),
        .prefill_ms = prefill_ms,
        .decode_ms = sstats.decode_ms,
        .total_ms = total_ms,
        .tok_per_sec = sstats.tokPerSec(),
    };
}

pub fn absorbTapBuffers(self: *DFlashDrafter, tap_refs: []const BufferRef, kept_rows: []const u32) !void {
    if (kept_rows.len == 0 or tap_refs.len == 0) return;
    const n_taps: u32 = @intCast(@min(tap_refs.len, self.c.num_target_layers));
    var off: usize = 0;
    while (off < kept_rows.len) {
        const cnt: u32 = @intCast(@min(kept_rows.len - off, 128));
        try self.ctx.upload(self.tap_rows_buf, 0, std.mem.sliceAsBytes(kept_rows[off..][0..cnt]));

        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        enc.setPipeline(self.p_gather_taps);
        for (0..n_taps) |ti| {
            enc.setRef(tap_refs[ti], 0);
            enc.setBuffer(self.tap_rows_buf, 0, 1);
            enc.setBuffer(self.ring_buf, 0, 2);
            enc.setValue(GatherTapParams{
                .count = cnt,
                .hidden = self.c.hidden_size,
                .num_taps = @intCast(self.c.num_target_layers),
                .tap_idx = @intCast(ti),
                .ring_start = @intCast(self.committed_end % self.c.window_size),
                .window = self.c.window_size,
            }, 3);
            enc.dispatchGroups(ceilDiv(self.c.hidden_size, 256), cnt, 1);
        }
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        self.committed_end += cnt;
        off += cnt;
    }
}

pub fn flushBacklog(self: *DFlashDrafter) !void {
    const win: u64 = self.c.window_size;
    const oldest = self.committed_end -| (win - 1);
    if (self.ctx_end < oldest) {
        self.ctx_begin = oldest;
        self.ctx_end = oldest;
    }
    while (self.committed_end > self.ctx_end) {
        const behind = self.committed_end - self.ctx_end;
        const slot: u32 = @intCast(self.ctx_end % win);
        if (behind <= self.c.block_size and slot + behind <= win) break;

        const n: u32 = @intCast(@min(@min(behind, max_ctx_batch), win - slot));
        const cb = self.ctx.beginCommandBuffer();
        var enc = cb.beginCompute();
        self.encodeContextProject(&enc, slot, @intCast(self.ctx_end), n);
        enc.end();
        try cb.commit();
        try self.ctx.waitIdle();

        self.ctx_end += n;
        self.ctx_begin = @max(self.ctx_begin, self.ctx_end -| (win - 1));
    }
}
