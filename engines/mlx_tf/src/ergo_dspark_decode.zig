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

        const chunk_cap = @min(@as(usize, 128), m.max_rows);
        var off: usize = 0;
        var pending: u32 = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, chunk_cap);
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

        const chunk_cap = @min(@as(usize, 128), m.max_rows);
        var off: usize = 0;
        while (off < prompt.len) {
            const n = @min(prompt.len - off, chunk_cap);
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

            // Exact target-draw speculative verification: sample each verified row with the
            // target sampler's seeded RNG in sequence and accept a draft iff it equals the
            // target's draw. For deterministic point-mass proposals Q(d) = 1, acceptance
            // probability is P(d) while preserving the exact target-only token sequence.
            var accepted_drafts: usize = 0;
            var emitted_tokens: [16]u32 = undefined;
            var n_emit: usize = 0;
            var hit_eos = false;

            while (accepted_drafts + 1 < verify_len) {
                const tok = try m.sampleRow(accepted_drafts, sp, &rng);
                if (stop_on_eos and m.c.isEos(tok)) {
                    hit_eos = true;
                    break;
                }
                emitted_tokens[n_emit] = tok;
                n_emit += 1;
                if (emitted + n_emit >= max_new_tokens) break;
                if (tok == prop.tokens[accepted_drafts + 1]) {
                    accepted_drafts += 1;
                } else {
                    break;
                }
            }
            if (!hit_eos and emitted + n_emit < max_new_tokens and accepted_drafts + 1 == verify_len) {
                const bonus = try m.sampleRow(accepted_drafts, sp, &rng);
                if (stop_on_eos and m.c.isEos(bonus)) {
                    hit_eos = true;
                } else {
                    emitted_tokens[n_emit] = bonus;
                    n_emit += 1;
                }
            }

            stats.drafts_accepted += accepted_drafts;
            const keep_len = accepted_drafts + 1;
            for (0..keep_len) |i| keep_rows[i] = @intCast(i);
            try m.commitKeep(keep_rows[0..keep_len]);
            try self.drafter.absorbContiguous(keep_len);

            for (0..n_emit) |i| {
                const tok = emitted_tokens[i];
                if (out_tokens) |lst| try lst.append(alloc, tok);
                if (on_token) |cb| cb(cb_ctx, tok);
                emitted += 1;
            }
            if (hit_eos or emitted >= max_new_tokens) break;
            pending = emitted_tokens[n_emit - 1];
        }

        stats.tokens_generated = emitted;
        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};
