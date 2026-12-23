//! Non-binding grammar draft hint: proposes a grammar's forced continuation without masking target draws.

const std = @import("std");
const grammar = @import("grammar.zig");
const Allocator = std.mem.Allocator;

/// Controls for a non-binding draft hint proposer.
pub const Params = struct {
    /// Consecutive rounds with zero accepted hint tokens before the hint bypasses itself (0 disables bypass).
    miss_limit: u32 = 3,
    /// Upper bound on draft tokens proposed per round.
    max_draft: usize = 16,
    /// Consecutive proposal attempts without extra tokens before returning to normal scheduling.
    idle_limit: u32 = 8,
};

/// A grammar walked strictly as a draft hint: never masks target draws, never fails a stream on divergence.
pub const Hint = struct {
    rules: grammar.Rules,
    /// Optional trigger token (for example a tool-call open or think-close token); null activates immediately.
    after: ?u32 = null,
    params: Params = .{},
    active: bool = true,
    bypassed: bool = false,
    diverged: bool = false,
    completed: bool = false,
    idle_rounds: u32 = 0,
    consecutive_misses: u32 = 0,
    proposed_rounds: u64 = 0,
    proposed_tokens: u64 = 0,
    accepted_tokens: u64 = 0,
    bypassed_rounds: u64 = 0,

    pub fn init(rules: grammar.Rules, after: ?u32, params: Params) Hint {
        return .{ .rules = rules, .after = after, .params = params, .active = after == null };
    }

    pub fn deinit(h: *Hint) void {
        h.rules.vtable.free(h.rules.ptr);
    }

    pub fn usable(h: *const Hint) bool {
        return !h.bypassed and !h.diverged and !h.completed;
    }

    fn offered(h: *Hint, any: bool) void {
        if (any) {
            h.idle_rounds = 0;
        } else if (h.usable()) {
            h.idle_rounds += 1;
            if (h.idle_rounds >= @max(1, h.params.idle_limit)) {
                h.bypassed = true;
                h.active = false;
            }
        }
    }

    /// Advance the hint past one committed target token; divergence detaches quietly without altering the reply.
    pub fn follow(h: *Hint, token: u32) void {
        if (!h.usable()) return;
        if (!h.active) {
            if (h.after) |trigger| if (token == trigger) {
                h.active = true;
                h.idle_rounds = 0;
            };
            return;
        }
        if (h.rules.vtable.terminated(h.rules.ptr)) {
            h.active = false;
            h.completed = true;
            return;
        }
        const ok = h.rules.vtable.accept(h.rules.ptr, token) catch {
            h.active = false;
            h.diverged = true;
            return;
        };
        if (!ok) {
            h.active = false;
            h.diverged = true;
            return;
        }
        if (h.rules.vtable.terminated(h.rules.ptr)) {
            h.active = false;
            h.completed = true;
        }
    }

    /// Walk speculative `chain` tokens and propose up to `room` forced continuation tokens, rolling back cleanly.
    pub fn proposeAfter(h: *Hint, a: Allocator, chain: []const u32, room: usize) ![]const u32 {
        if (h.bypassed) {
            h.bypassed_rounds += 1;
            return &.{};
        }
        if (!h.usable() or room == 0 or h.params.max_draft == 0) return &.{};
        if (!h.active and (h.after == null or chain.len == 0)) return &.{};

        var active = h.active;
        var taken: usize = 0;
        defer if (taken > 0) h.rules.vtable.rollback(h.rules.ptr, taken) catch {};

        for (chain) |t| {
            if (!active) {
                if (h.after) |trigger| if (t == trigger) {
                    active = true;
                };
                continue;
            }
            if (h.rules.vtable.terminated(h.rules.ptr)) return &.{};
            const ok = h.rules.vtable.accept(h.rules.ptr, t) catch return &.{};
            if (!ok) return &.{};
            taken += 1;
        }
        if (!active or h.rules.vtable.terminated(h.rules.ptr)) return &.{};

        const cap = @min(room, h.params.max_draft);
        const buf = try a.alloc(u32, cap);
        const n = h.rules.vtable.drafts(h.rules.ptr, buf) catch return &.{};
        if (n == 0) return &.{};
        return buf[0..@min(n, cap)];
    }

    /// Record how many hint-proposed draft rows landed; bypass automatically after consecutive full misses.
    pub fn observe(h: *Hint, proposed: usize, accepted: usize) void {
        if (proposed == 0) return;
        h.proposed_rounds += 1;
        h.proposed_tokens += proposed;
        h.accepted_tokens += accepted;
        if (accepted == 0) {
            h.consecutive_misses += 1;
            if (h.params.miss_limit > 0 and h.consecutive_misses >= h.params.miss_limit) {
                h.bypassed = true;
                h.active = false;
            }
        } else {
            h.consecutive_misses = 0;
        }
    }
};

/// Append non-binding hint drafts onto `p` when no binding grammar is active; never populates `p.masks`.
pub fn attach(e: anytype, p: anytype) !void {
    return attachWithin(e, p, e.cfg.batch_rows);
}

/// `attach`, `p`'s whole window in at most `rows`: what a shared round has left beside its other windows.
pub fn attachWithin(e: anytype, p: anytype, rows: usize) !void {
    const h = p.stream.draft_hint orelse return;
    if (p.stream.grammar != null or !p.stream.drafts) return;
    if (h.bypassed) {
        h.bypassed_rounds += 1;
        return;
    }
    if (!h.usable()) return;
    var offered = false;
    defer h.offered(offered);
    if (p.kind == .forced or p.parents != null) return;
    if (!h.active and (h.after == null or p.count() == 0)) return;

    const max_rows = @min(e.cfg.family_width, rows);
    const left = p.stream.draftRoom();
    if (left <= 1 or max_rows <= 1) return;
    const limit = @min(max_rows - 1, @as(usize, @intCast(left - 1)));
    const base = p.count();
    if (base >= limit) return;
    const room = limit - base;

    const a = e.arena.allocator();
    var chain: []const u32 = p.tokens;
    if (p.held > 0) {
        const read = e.backend.vtable.held orelse return;
        const held = try a.alloc(u32, p.held);
        try read(e.backend.ptr, p.stream, held);
        chain = try std.mem.concat(a, u32, &.{ held, p.tokens });
    }
    const extra = try h.proposeAfter(a, chain, room);
    if (extra.len == 0) return;

    p.tokens = try std.mem.concat(a, u32, &.{ chain, extra });
    p.held = 0;
    p.lanes = null;
    p.hint_from = @intCast(1 + chain.len);
    if (p.kind == .none) p.kind = .grammar;
    offered = true;
}
