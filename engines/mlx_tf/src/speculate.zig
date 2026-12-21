//! Lossless multi-row speculative decoding engine for m4lm.
//!
//! Includes:
//!   - SuffixIndex: O(1) hash-indexed n-gram matcher over prompt + generated history (< 2 us/round)
//!   - Adaptive tile-aligned copy ramp (0 -> 15 -> 31 -> 63 -> 127 drafts matching M5 16-row tiles)
//!   - Lossless tree/chain verification & fast GDN/KV state commit (100% bit-exact greedy parity)
const std = @import("std");
const model_mod = @import("model.zig");
const suffix_mod = @import("suffix_index.zig");

const Model = model_mod.Model;
const nowMs = model_mod.nowMs;

pub const Proposal = suffix_mod.Proposal;
pub const SuffixIndex = suffix_mod.SuffixIndex;

pub const SpecStats = struct {
    tokens_generated: usize = 0,
    cached_tokens: usize = 0,
    rounds: usize = 0,
    spec_rounds: usize = 0,
    drafts_proposed: usize = 0,
    drafts_accepted: usize = 0,
    decode_ms: f64 = 0,

    pub fn avgTokensPerRound(self: SpecStats) f64 {
        return if (self.rounds > 0) @as(f64, @floatFromInt(self.tokens_generated)) / @as(f64, @floatFromInt(self.rounds)) else 0;
    }

    pub fn tokPerSec(self: SpecStats) f64 {
        return if (self.decode_ms > 0) @as(f64, @floatFromInt(self.tokens_generated)) / (self.decode_ms / 1e3) else 0;
    }
};

/// Adaptive tile-aligned speculative decoder using SuffixIndex copy lookahead.
/// Works on any model (0.8B, 2B, 27B) with zero extra weights and 100% lossless greedy parity.
pub const AdaptiveSpecDecoder = struct {
    suffix: SuffixIndex,
    copy_width: usize = 15, // ramps 15 -> 31 -> 63 -> 127 (total rows 16/32/64/128)
    max_width: usize = 63,
    min_match: usize = 4,

    pub fn init(a: std.mem.Allocator, max_width: usize) !AdaptiveSpecDecoder {
        return .{
            .suffix = try SuffixIndex.init(a),
            .copy_width = @min(15, max_width),
            .max_width = @min(max_width, 127),
        };
    }

    pub fn deinit(self: *AdaptiveSpecDecoder) void {
        self.suffix.deinit();
    }

    pub fn reset(self: *AdaptiveSpecDecoder) void {
        self.suffix.reset();
        self.copy_width = @min(15, self.max_width);
    }

    pub fn updateCopyWidth(self: *AdaptiveSpecDecoder, accepted_drafts: usize, n_draft: usize) void {
        if (n_draft == 0) return;
        const floor = @min(@as(usize, 15), self.max_width);
        if (accepted_drafts * 10 >= n_draft * 8 and n_draft == self.copy_width) {
            self.copy_width = @min(self.max_width, self.copy_width * 2 + 1);
        } else if (accepted_drafts * 2 < n_draft) {
            self.copy_width = @max(floor, (self.copy_width -| 1) / 2);
        }
    }

    /// Generate up to `max_tokens` greedy tokens after `prompt`, calling `on_token` for each emitted token.
    /// Guarantees 100% bit-exact greedy parity with plain single-token `step()`.
    pub fn generate(
        self: *AdaptiveSpecDecoder,
        m: *Model,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !SpecStats {
        const first_tok = try m.prefill(prompt, 128);
        return self.generateFromPrefilled(m, prompt, first_tok, max_tokens, stop_on_eos, out_ids, out_alloc, on_token, cb_ctx);
    }

    /// Continue greedy generation with Adaptive Copy Lookahead from an already-prefilled model state
    /// (e.g., after a HybridPrefixCache hit).
    pub fn generateFromPrefilled(
        self: *AdaptiveSpecDecoder,
        m: *Model,
        prompt: []const u32,
        first_tok: u32,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !SpecStats {
        self.reset();
        try self.suffix.appendSlice(prompt);

        var stats = SpecStats{};
        var pending = first_tok;
        if (max_tokens == 0) return stats;

        const td0 = nowMs();

        // Emit first token immediately
        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_ids) |list| try list.append(out_alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        stats.tokens_generated += 1;

        var row_tokens: [128]u32 = undefined;
        var kept_rows: [128]u32 = undefined;

        while (stats.tokens_generated < max_tokens) {
            const rem_budget = max_tokens - stats.tokens_generated;
            const ctx_room = if (m.pos < m.max_context) m.max_context - m.pos else 0;
            if (ctx_room == 0) break;

            // Clamp proposal length to remaining token budget & context room
            const want_drafts = @min(self.copy_width, @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0));
            const prop = self.suffix.propose(pending, want_drafts);

            stats.rounds += 1;

            if (prop.len < 2 or prop.match_len < self.min_match) {
                // Plain c=1 fast step (zero overhead on open text!)
                try self.suffix.append(pending);
                const next_tok = try m.step(pending);
                if (stop_on_eos and m.c.isEos(next_tok)) break;
                if (out_ids) |list| try list.append(out_alloc, next_tok);
                if (on_token) |cb| cb(cb_ctx, next_tok);
                stats.tokens_generated += 1;
                pending = next_tok;
                continue;
            }

            // Tile-aligned multi-row chain verification!
            stats.spec_rounds += 1;
            const n_draft = prop.len;
            const n_rows = 1 + n_draft;
            row_tokens[0] = pending;
            @memcpy(row_tokens[1..n_rows], prop.tokens[0..n_draft]);
            stats.drafts_proposed += n_draft;

            const picks = try m.verifyChain(row_tokens[0..n_rows]);

            // Walk accepted prefix
            var accepted_drafts: usize = 0;
            var hit_eos = false;
            var next_pending: u32 = picks[0];

            // Row 0 (`pending`) is always kept and emits `picks[0]`
            kept_rows[0] = 0;
            try self.suffix.append(pending);

            var i: usize = 0;
            while (i < n_draft) : (i += 1) {
                const emitted = picks[i];
                if (stop_on_eos and m.c.isEos(emitted)) {
                    hit_eos = true;
                    break;
                }
                if (out_ids) |list| try list.append(out_alloc, emitted);
                if (on_token) |cb| cb(cb_ctx, emitted);
                stats.tokens_generated += 1;
                if (stats.tokens_generated >= max_tokens) {
                    hit_eos = true;
                    break;
                }

                if (emitted == prop.tokens[i]) {
                    // Draft token i matched target! Keep row i + 1 too.
                    accepted_drafts += 1;
                    kept_rows[accepted_drafts] = @intCast(i + 1);
                    try self.suffix.append(emitted);
                    next_pending = picks[i + 1];
                } else {
                    next_pending = emitted;
                    break;
                }
            }

            // If ALL drafts landed and we didn't hit EOS/limit, emit the bonus token `picks[n_draft]`!
            if (!hit_eos and accepted_drafts == n_draft and stats.tokens_generated < max_tokens) {
                const bonus = picks[n_draft];
                if (stop_on_eos and m.c.isEos(bonus)) {
                    hit_eos = true;
                } else {
                    if (out_ids) |list| try list.append(out_alloc, bonus);
                    if (on_token) |cb| cb(cb_ctx, bonus);
                    stats.tokens_generated += 1;
                    next_pending = bonus;
                }
            }

            stats.drafts_accepted += accepted_drafts;

            // Commit kept rows to GDN state + conv history + pos
            try m.commitKeep(kept_rows[0 .. 1 + accepted_drafts]);

            // Adaptive tile-aligned width update (15 -> 31 -> 63 -> 127)
            self.updateCopyWidth(accepted_drafts, n_draft);

            pending = next_pending;
            if (hit_eos) break;
        }

        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};

test "updateCopyWidth respects max_width below 15 and avoids zero underflow" {
    const a = std.testing.allocator;

    var small = try AdaptiveSpecDecoder.init(a, 8);
    defer small.deinit();
    try std.testing.expectEqual(@as(usize, 8), small.copy_width);
    small.updateCopyWidth(0, 4);
    try std.testing.expect(small.copy_width <= small.max_width);
    try std.testing.expectEqual(@as(usize, 8), small.copy_width);
    small.updateCopyWidth(8, 8);
    try std.testing.expectEqual(@as(usize, 8), small.copy_width);

    var zero = try AdaptiveSpecDecoder.init(a, 0);
    defer zero.deinit();
    zero.updateCopyWidth(0, 1);
    try std.testing.expectEqual(@as(usize, 0), zero.copy_width);

    var wide = try AdaptiveSpecDecoder.init(a, 127);
    defer wide.deinit();
    try std.testing.expectEqual(@as(usize, 15), wide.copy_width);
    wide.updateCopyWidth(12, 15);
    try std.testing.expectEqual(@as(usize, 31), wide.copy_width);
    wide.updateCopyWidth(25, 31);
    try std.testing.expectEqual(@as(usize, 63), wide.copy_width);
    wide.updateCopyWidth(10, 63);
    try std.testing.expectEqual(@as(usize, 31), wide.copy_width);
    wide.updateCopyWidth(0, 31);
    try std.testing.expectEqual(@as(usize, 15), wide.copy_width);
    wide.updateCopyWidth(0, 15);
    try std.testing.expectEqual(@as(usize, 15), wide.copy_width);
}
