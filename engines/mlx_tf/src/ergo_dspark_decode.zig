//! Lossless greedy and sampled speculative decoding loops for Amazon-FMR/Ergo-dspark.
const owner_mod = @import("ergo_dspark.zig");
const std = owner_mod.std;
const spec_mod = owner_mod.spec_mod;
const samp_mod = owner_mod.samp_mod;
const ErgoDsparkDecoder = owner_mod.ErgoDsparkDecoder;
const nowMs = owner_mod.nowMs;

pub const Methods = struct {
    pub fn generate(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        out_tokens: ?*std.ArrayList(u32),
        alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();

        var stats = spec_mod.SpecStats{};
        if (prompt.len == 0 or max_new_tokens == 0) return stats;

        var off: usize = 0;
        var pending: u32 = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, 128);
            const is_last = (off + n == prompt.len);
            pending = try m.forwardCommitChain(prompt[off .. off + n], is_last, is_last);
            try self.drafter.absorbContiguous(n);
            off += n;
        }

        const td0 = nowMs();
        var emitted: usize = 0;
        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_tokens) |lst| try lst.append(alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        emitted += 1;

        var keep_rows: [16]u32 = undefined;
        while (emitted < max_new_tokens and m.pos + 1 < m.max_context) {
            const rem_toks = max_new_tokens - emitted;
            const rem_ctx: usize = @as(usize, m.max_context) - m.pos;
            if (rem_toks <= 1 or rem_ctx < 2) {
                pending = try m.step(pending);
                try self.drafter.absorbContiguous(1);
                stats.rounds += 1;
                if (stop_on_eos and m.c.isEos(pending)) break;
                if (out_tokens) |lst| try lst.append(alloc, pending);
                if (on_token) |cb| cb(cb_ctx, pending);
                emitted += 1;
                break;
            }

            const prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);
            const verify_len = @min(prop.len, @min(rem_toks, rem_ctx));
            const picks = try m.verifyChain(prop.tokens[0..verify_len]);
            stats.rounds += 1;
            stats.drafts_proposed += verify_len - 1;

            var accepted_drafts: usize = 0;
            while (accepted_drafts + 1 < verify_len and picks[accepted_drafts] == prop.tokens[accepted_drafts + 1]) {
                accepted_drafts += 1;
            }
            stats.drafts_accepted += accepted_drafts;

            const keep_len = accepted_drafts + 1;
            for (0..keep_len) |i| keep_rows[i] = @intCast(i);
            try m.commitKeep(keep_rows[0..keep_len]);
            try self.drafter.absorbContiguous(keep_len);

            var hit_eos = false;
            for (0..keep_len) |i| {
                const tok = picks[i];
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_eos = true;
                    break;
                }
                if (out_tokens) |lst| try lst.append(alloc, tok);
                if (on_token) |cb| cb(cb_ctx, tok);
                emitted += 1;
                if (emitted >= max_new_tokens) break;
            }
            if (hit_eos) break;
            pending = picks[keep_len - 1];
        }

        stats.tokens_generated = emitted;
        stats.decode_ms = nowMs() - td0;
        return stats;
    }

    pub fn generateSampled(
        self: *ErgoDsparkDecoder,
        prompt: []const u32,
        max_new_tokens: usize,
        stop_on_eos: bool,
        sp: samp_mod.SamplingParams,
        out_tokens: ?*std.ArrayList(u32),
        alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        if (sp.temperature <= 1e-6) {
            return self.generate(prompt, max_new_tokens, stop_on_eos, out_tokens, alloc, on_token, cb_ctx);
        }
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();

        var stats = spec_mod.SpecStats{};
        if (prompt.len == 0 or max_new_tokens == 0) return stats;
        var rng = samp_mod.Rng.init(sp.seed);

        var off: usize = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, 128);
            const is_last = (off + n == prompt.len);
            _ = try m.forwardCommitChain(prompt[off .. off + n], is_last, is_last);
            try self.drafter.absorbContiguous(n);
            off += n;
        }
        var pending = try m.sampleRow(0, sp, &rng);

        const td0 = nowMs();
        var emitted: usize = 0;
        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_tokens) |lst| try lst.append(alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        emitted += 1;

        var keep_rows: [16]u32 = undefined;
        const vocab = m.c.vocab_size;
        while (emitted < max_new_tokens and m.pos + 1 < m.max_context) {
            const rem_toks = max_new_tokens - emitted;
            const rem_ctx: usize = @as(usize, m.max_context) - m.pos;
            if (rem_toks <= 1 or rem_ctx < 2) {
                _ = try m.stepWithLogits(pending);
                try self.drafter.absorbContiguous(1);
                pending = try m.sampleRow(0, sp, &rng);
                stats.rounds += 1;
                if (stop_on_eos and m.c.isEos(pending)) break;
                if (out_tokens) |lst| try lst.append(alloc, pending);
                if (on_token) |cb| cb(cb_ctx, pending);
                emitted += 1;
                break;
            }

            const prop = try self.drafter.proposeBlock(pending, self.drafter.opts.confidence_threshold);
            const verify_len = @min(prop.len, @min(rem_toks, rem_ctx));
            _ = try m.verifyChain(prop.tokens[0..verify_len]);
            stats.rounds += 1;
            stats.drafts_proposed += verify_len - 1;

            // Lossless Leviathan/Chen speculative verification using SparseDist + sampleResidual:
            // Draft proposal is a deterministic point mass Q(d) = 1, accepted with probability P(d),
            // and on rejection resampled from norm(max(0, P(v) - Q(v))) so marginal == P exactly.
            const all_logits = m.logits_buf.slice(u16, verify_len * vocab);
            const greedy_picks = m.out_tok_buf.slice(u32, verify_len);
            const max_vals = m.out_val_buf.slice(f32, verify_len);
            var accepted_drafts: usize = 0;
            var emitted_tokens: [16]u32 = undefined;
            var n_emit: usize = 0;

            while (accepted_drafts + 1 < verify_len) {
                const draft_tok = prop.tokens[accepted_drafts + 1];
                const row_logits = all_logits[accepted_drafts * vocab ..][0..vocab];
                var p_dist = try samp_mod.SparseDist.build(alloc, row_logits, greedy_picks[accepted_drafts], max_vals[accepted_drafts], sp);
                defer p_dist.deinit(alloc);
                const p_t = p_dist.probOf(draft_tok);
                if (rng.nextF32() < p_t) {
                    emitted_tokens[n_emit] = draft_tok;
                    n_emit += 1;
                    accepted_drafts += 1;
                } else {
                    var q_dist = samp_mod.SparseDist{};
                    defer q_dist.deinit(alloc);
                    try q_dist.cands.append(alloc, .{ .id = draft_tok, .prob = 1.0 });
                    emitted_tokens[n_emit] = samp_mod.sampleResidual(&p_dist, &q_dist, &rng);
                    n_emit += 1;
                    break;
                }
            }
            if (n_emit == accepted_drafts) {
                const bonus = try m.sampleRow(accepted_drafts, sp, &rng);
                emitted_tokens[n_emit] = bonus;
                n_emit += 1;
            }

            stats.drafts_accepted += accepted_drafts;
            const keep_len = accepted_drafts + 1;
            for (0..keep_len) |i| keep_rows[i] = @intCast(i);
            try m.commitKeep(keep_rows[0..keep_len]);
            try self.drafter.absorbContiguous(keep_len);

            var hit_eos = false;
            for (0..n_emit) |i| {
                const tok = emitted_tokens[i];
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_eos = true;
                    break;
                }
                if (out_tokens) |lst| try lst.append(alloc, tok);
                if (on_token) |cb| cb(cb_ctx, tok);
                emitted += 1;
                if (emitted >= max_new_tokens) break;
            }
            if (hit_eos) break;
            pending = emitted_tokens[n_emit - 1];
        }

        stats.tokens_generated = emitted;
        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};
