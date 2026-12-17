const std = @import("std");
const cache = @import("index.zig");

// All state is local scheduling metadata; only caller-supplied target equality can release a draft token.
pub const Gate = struct {
    identity: cache.Identity,
    max_draft_len: u32,
    draft_limit: u32,
    rejection_streak: u8 = 0,
    cooldown: u8 = 0,
    recent_outcomes: u8 = 0,
    recent_count: u8 = 0,

    pub fn init(identity: cache.Identity, max_draft_len: usize) !Gate {
        if (max_draft_len == 0 or max_draft_len > std.math.maxInt(u32)) return error.InvalidDraftLimit;
        return .{
            .identity = identity,
            .max_draft_len = @intCast(max_draft_len),
            .draft_limit = @intCast(max_draft_len),
        };
    }

    pub fn reset(self: *Gate, identity: cache.Identity) void {
        self.* = .{ .identity = identity, .max_draft_len = self.max_draft_len, .draft_limit = self.max_draft_len };
    }

    pub fn propose(self: *Gate, index: *const cache.Index, context: []const cache.Token, out: []cache.Token) !cache.Proposal {
        try self.identity.check(index.identity);
        if (out.len < self.draft_limit) return error.OutputTooSmall;
        if (self.cooldown > 0) {
            self.cooldown -= 1;
            return .{ .tokens = out[0..0] };
        }
        return index.propose(context, self.draft_limit, out);
    }

    // Target rows must come from the caller's unchanged serial verifier at the same positions and settings.
    pub fn verify(self: *Gate, draft: []const cache.Token, target: []const cache.Token, out: []cache.Token) ![]const cache.Token {
        if (draft.len == 0 or target.len == 0 or draft.len > self.draft_limit) return error.InvalidVerification;
        const limit = @min(draft.len, target.len);
        if (out.len < limit) return error.OutputTooSmall;
        var accepted: usize = 0;
        while (accepted < limit and draft[accepted] == target[accepted]) : (accepted += 1) {}
        @memmove(out[0..accepted], target[0..accepted]);
        self.record(accepted, draft.len);
        return out[0..accepted];
    }

    fn record(self: *Gate, accepted: usize, proposed: usize) void {
        const full = accepted == proposed;
        self.recent_outcomes = (self.recent_outcomes << 1) | @intFromBool(full);
        self.recent_count = @min(8, self.recent_count + 1);
        if (full) {
            self.draft_limit = self.max_draft_len;
            self.rejection_streak = 0;
            self.cooldown = 0;
        } else {
            self.draft_limit = @intCast(@max(1, @min(self.draft_limit / 2, accepted + 1)));
            self.rejection_streak = @min(8, self.rejection_streak + 1);
            if (self.rejection_streak >= 3) {
                const shift: u3 = @intCast(@min(3, self.rejection_streak - 3));
                self.cooldown = @as(u8, 1) << shift;
            }
        }
    }

    pub fn valid(self: Gate) bool {
        if (self.max_draft_len == 0 or self.draft_limit == 0 or self.draft_limit > self.max_draft_len or
            self.rejection_streak > 8 or self.cooldown > 8 or self.recent_count > 8) return false;
        if (self.recent_count < 8 and self.recent_outcomes >> @as(u3, @intCast(self.recent_count)) != 0) return false;
        if (self.rejection_streak > self.recent_count) return false;
        if (self.rejection_streak == 0) {
            if (self.draft_limit != self.max_draft_len or self.cooldown != 0) return false;
            if (self.recent_count > 0 and self.recent_outcomes & 1 == 0) return false;
        } else {
            const mask: u8 = @intCast((@as(u16, 1) << @as(u4, @intCast(self.rejection_streak))) - 1);
            if (self.recent_outcomes & mask != 0) return false;
            if (self.recent_count > self.rejection_streak and
                self.recent_outcomes & (@as(u8, 1) << @as(u3, @intCast(self.rejection_streak))) == 0) return false;
            const ceiling = @max(1, self.max_draft_len >> @as(u5, @intCast(self.rejection_streak)));
            if (self.draft_limit > ceiling) return false;
        }
        if (self.rejection_streak < 3) {
            if (self.cooldown != 0) return false;
        } else {
            const shift: u3 = @intCast(@min(3, self.rejection_streak - 3));
            if (self.cooldown > @as(u8, 1) << shift) return false;
        }
        return true;
    }
};
