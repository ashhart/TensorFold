//! One-Pass and Two-Pass SoloSpec schedule, hybrid attention mask, GDN guard, carry state, and adaptive budget.
const std = @import("std");

pub const max_window: usize = 64;
pub const max_carry_k: usize = 32;

pub const Mode = enum {
    two_pass,
    one_pass,
};

/// Per-row visibility bitmask and logical RoPE depth inside a 64-row decode/draft window.
pub const RowMask = struct {
    bits: u64 = 0,
    depth: u32 = 0,
    parent: i32 = -1,
    is_draft: bool = false,
};

/// Hybrid causal/tree verify + bidirectional draft-suffix attention mask over up to 64 window rows.
pub const HybridMask = struct {
    verify_rows: usize = 0,
    draft_rows: usize = 0,
    anchor_row: usize = 0,
    rows: [max_window]RowMask = @splat(.{}),

    pub fn total(self: *const HybridMask) usize {
        return self.verify_rows + self.draft_rows;
    }

    pub fn draftBlockBits(self: *const HybridMask) u64 {
        if (self.draft_rows == 0) return 0;
        const shift_len: u7 = @intCast(self.draft_rows);
        const raw: u64 = if (shift_len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(shift_len)) - 1;
        return raw << @intCast(self.verify_rows);
    }

    /// Build a Two-Pass bidirectional draft block (verify_rows = 0, draft_rows = D).
    pub fn buildTwoPassDraft(draft_rows: usize) !HybridMask {
        if (draft_rows == 0 or draft_rows > max_window) return error.InvalidDraftWindow;
        var out: HybridMask = .{ .verify_rows = 0, .draft_rows = draft_rows, .anchor_row = 0 };
        const block_bits = out.draftBlockBits();
        for (0..draft_rows) |d| {
            out.rows[d] = .{
                .bits = block_bits,
                .depth = @intCast(d),
                .parent = if (d == 0) -1 else @intCast(d - 1),
                .is_draft = true,
            };
        }
        return out;
    }

    /// Build a One-Pass fused mask: causal/tree verify [0..V) strictly isolated from bidirectional draft [V..V+D).
    pub fn buildOnePass(verify_parents: []const i32, draft_rows: usize, anchor_row: usize) !HybridMask {
        const v = verify_parents.len;
        if (v == 0 or draft_rows == 0 or v + draft_rows > max_window) return error.InvalidDraftWindow;
        if (anchor_row >= v or verify_parents[0] != -1) return error.InvalidVerifyTree;
        var out: HybridMask = .{ .verify_rows = v, .draft_rows = draft_rows, .anchor_row = anchor_row };
        for (0..v) |r| {
            const p = verify_parents[r];
            if (p < -1 or p >= @as(i32, @intCast(r))) return error.InvalidVerifyTree;
            if (r > 0 and p < 0) return error.InvalidVerifyTree;
            const prev_bits: u64 = if (p < 0) 0 else out.rows[@intCast(p)].bits;
            const prev_depth: u32 = if (p < 0) 0 else out.rows[@intCast(p)].depth + 1;
            out.rows[r] = .{
                .bits = prev_bits | (@as(u64, 1) << @intCast(r)),
                .depth = prev_depth,
                .parent = p,
                .is_draft = false,
            };
        }
        const anchor = out.rows[anchor_row];
        const block_bits = out.draftBlockBits();
        for (0..draft_rows) |d| {
            const idx = v + d;
            out.rows[idx] = .{
                .bits = anchor.bits | block_bits,
                .depth = anchor.depth + 1 + @as(u32, @intCast(d)),
                .parent = if (d == 0) @intCast(anchor_row) else @intCast(idx - 1),
                .is_draft = true,
            };
        }
        return out;
    }

    /// Verify strict mask isolation: no verify row sees any draft row, and every draft row sees the full block.
    pub fn verifyIsolated(self: *const HybridMask) bool {
        const n = self.total();
        if (n == 0 or n > max_window) return false;
        const draft_bits = self.draftBlockBits();
        for (0..self.verify_rows) |r| {
            const row = self.rows[r];
            if (row.is_draft) return false;
            if ((row.bits & draft_bits) != 0) return false;
            if ((row.bits & (@as(u64, 1) << @intCast(r))) == 0) return false;
            if (@popCount(row.bits) != row.depth + 1) return false;
        }
        const anchor_bits: u64 = if (self.verify_rows > 0) self.rows[self.anchor_row].bits else 0;
        const anchor_depth: u32 = if (self.verify_rows > 0) self.rows[self.anchor_row].depth + 1 else 0;
        for (0..self.draft_rows) |d| {
            const row = self.rows[self.verify_rows + d];
            if (!row.is_draft) return false;
            if (row.bits != (anchor_bits | draft_bits)) return false;
            if (row.depth != anchor_depth + @as(u32, @intCast(d))) return false;
        }
        return true;
    }

    pub fn attends(self: *const HybridMask, query_row: usize, key_row: usize) bool {
        if (query_row >= self.total() or key_row >= self.total()) return false;
        return (self.rows[query_row].bits & (@as(u64, 1) << @intCast(key_row))) != 0;
    }
};

/// Hybrid GDN/Mamba recurrent-state isolation guard preventing speculative draft rows from committing state.
pub const RecurrentGuard = struct {
    committed_len: u64 = 0,
    snapshot_epoch: u64 = 0,
    active: bool = false,
    verify_rows: usize = 0,
    draft_rows: usize = 0,

    pub fn beginRound(self: *RecurrentGuard, committed_len: u64, verify_rows: usize, draft_rows: usize) !void {
        if (self.active) return error.RecurrentRoundAlreadyActive;
        if (verify_rows + draft_rows == 0 or verify_rows + draft_rows > max_window) return error.InvalidDraftWindow;
        self.committed_len = committed_len;
        self.snapshot_epoch += 1;
        self.verify_rows = verify_rows;
        self.draft_rows = draft_rows;
        self.active = true;
    }

    pub fn allowCommitRow(self: *const RecurrentGuard, row: usize) bool {
        return self.active and row < self.verify_rows;
    }

    /// Validate that an accepted path contains strictly verify rows in increasing order, then advance state.
    pub fn commitAccepted(self: *RecurrentGuard, accepted_rows: []const u32) !u64 {
        if (!self.active) return error.NoActiveRecurrentRound;
        if (self.verify_rows == 0) return error.DraftOnlyRoundCannotCommit;
        if (accepted_rows.len == 0) return error.InvalidAcceptedPath;
        for (accepted_rows) |row| {
            if (row >= self.verify_rows) return error.DraftRowCommitForbidden;
        }
        if (accepted_rows.len > self.verify_rows or accepted_rows[0] != 0) return error.InvalidAcceptedPath;
        for (accepted_rows, 0..) |row, i| {
            if (i > 0 and row <= accepted_rows[i - 1]) return error.InvalidAcceptedPath;
        }
        self.committed_len += accepted_rows.len;
        self.active = false;
        self.verify_rows = 0;
        self.draft_rows = 0;
        return self.committed_len;
    }

    /// Discard speculative draft state without advancing committed recurrent length.
    pub fn rollbackDraft(self: *RecurrentGuard) u64 {
        self.active = false;
        self.verify_rows = 0;
        self.draft_rows = 0;
        return self.committed_len;
    }
};

/// Prediction carry buffer retaining verifier top-k predictions from a rejected position to seed the next draft.
pub const CarryState = struct {
    len: usize = 0,
    token_ids: [max_carry_k]u32 = @splat(0),
    probs: [max_carry_k]f32 = @splat(0.0),

    pub fn clear(self: *CarryState) void {
        self.len = 0;
    }

    pub fn setFromLogits(self: *CarryState, ids: []const u32, logits: []const f32) !void {
        if (ids.len != logits.len or ids.len > max_carry_k) return error.InvalidCarryShape;
        if (ids.len == 0) {
            self.len = 0;
            return;
        }
        var max_v: f32 = -std.math.inf(f32);
        for (logits) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteCarryLogits;
            max_v = @max(max_v, v);
        }
        var sum: f64 = 0.0;
        var tmp: [max_carry_k]f64 = undefined;
        for (logits, 0..) |v, i| {
            const e = @exp(@as(f64, v - max_v));
            tmp[i] = e;
            sum += e;
        }
        if (!std.math.isFinite(sum) or sum <= 0.0) return error.NonFiniteCarryLogits;
        self.len = ids.len;
        for (0..ids.len) |i| {
            self.token_ids[i] = ids[i];
            self.probs[i] = @floatCast(tmp[i] / sum);
        }
    }

    pub fn probOf(self: *const CarryState, token: u32) f32 {
        for (0..self.len) |i| {
            if (self.token_ids[i] == token) return self.probs[i];
        }
        return 0.0;
    }
};

/// Adaptive block-width budget controller using dual-rate EMA shift tracking and MoE active-expert backpressure.
pub const AdaptiveBudget = struct {
    min_block: u32,
    max_block: u32,
    current: u32,
    slow: f64,
    fast: f64,
    advantage: f64 = 0.0,
    moe_fanout_limit: u32 = 8,

    pub fn init(min_block: u32, max_block: u32, initial: u32, prior_accept: f64) !AdaptiveBudget {
        if (min_block == 0 or max_block < min_block or max_block > max_window) return error.InvalidBudgetBounds;
        if (!std.math.isFinite(prior_accept) or prior_accept < 0.0 or prior_accept > 1.0) return error.InvalidBudgetBounds;
        const clamped = std.math.clamp(initial, min_block, max_block);
        return .{
            .min_block = min_block,
            .max_block = max_block,
            .current = clamped,
            .slow = prior_accept,
            .fast = prior_accept,
        };
    }

    /// Update forecast from a round acceptance ratio and active MoE expert count, returning next block width.
    pub fn observe(self: *AdaptiveBudget, accepted: u32, proposed: u32, active_experts: u32) u32 {
        if (proposed == 0) return self.current;
        const hit = std.math.clamp(@as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(proposed)), 0.0, 1.0);
        const rate: f64 = 0.15;
        const a = hit - self.slow;
        const b = hit - self.fast;
        self.advantage = 0.875 * self.advantage + a * a - b * b;
        self.slow += rate * a;
        self.fast += @max(rate, 0.55) * b;
        const weight = std.math.clamp(2.0 * (self.advantage - 0.125), 0.0, 0.875);
        var forecast = self.slow + weight * (self.fast - self.slow);
        if (active_experts > self.moe_fanout_limit and self.moe_fanout_limit > 0) {
            const ratio = @as(f64, @floatFromInt(self.moe_fanout_limit)) / @as(f64, @floatFromInt(active_experts));
            forecast *= std.math.clamp(ratio, 0.25, 1.0);
        }
        const span: f64 = @floatFromInt(self.max_block - self.min_block);
        const target_f = @as(f64, @floatFromInt(self.min_block)) + forecast * span;
        const target: u32 = std.math.clamp(@as(u32, @intFromFloat(@round(target_f))), self.min_block, self.max_block);
        if (target + 1 < self.current) {
            self.current = @max(self.min_block, (self.current + target) / 2);
        } else if (target > self.current) {
            self.current = @min(self.max_block, self.current + @max(@as(u32, 1), (target - self.current) / 2));
        } else {
            self.current = target;
        }
        return self.current;
    }
};
