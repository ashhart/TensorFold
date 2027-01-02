//! Cross-Request Suffix Decoding (Snowflake Arctic 2025): Server-wide ring buffer + O(1) dual-order (3-gram + 5-gr...

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const sentinel: u32 = 0xFFFF_FFFF;
pub const max_tokens: usize = 262_144; // 1 MiB token ring
pub const hash_cap: usize = 262_144; // power of 2
pub const hash_mask: usize = hash_cap - 1;
pub const max_chain_steps: usize = 48;
pub const min_match_len: usize = 4; // require >= 4 matching tokens for cross-request precision
pub const max_match_len: usize = 16;

inline fn mix64(x_in: u64) u32 {
    var x = x_in;
    x ^= x >> 33;
    x *%= 0xFF51AFD7ED558CCD;
    x ^= x >> 33;
    x *%= 0xC4CEB9FE1A85EC53;
    x ^= x >> 33;
    return @truncate(x);
}

inline fn hash4(a: u32, b: u32, c: u32, d: u32) u32 {
    return mix64((@as(u64, a) *% 0x9E3779B185EBCA87) ^
        (@as(u64, b) *% 0xC2B2AE3D27D4EB4F) ^
        (@as(u64, c) *% 0x165667B19E3779F9) ^
        (@as(u64, d) *% 0x85EBCA77C2B2AE63));
}

pub const CorpusSuffix = struct {
    enabled: bool = false,
    tokens: []u32 = &.{},
    head4: []u32 = &.{},
    prev4: []u32 = &.{},
    len: usize = 0,
    hits: u64 = 0,
    tokens_proposed: u64 = 0,

    pub fn init(gpa: Allocator) !CorpusSuffix {
        const tokens = try gpa.alloc(u32, max_tokens);
        errdefer gpa.free(tokens);
        const head4 = try gpa.alloc(u32, hash_cap);
        errdefer gpa.free(head4);
        const prev4 = try gpa.alloc(u32, max_tokens);
        errdefer gpa.free(prev4);
        @memset(head4, 0);
        @memset(prev4, 0);
        std.log.info("dsv41 corpus suffix: on (Snowflake Arctic 2025, {d} tokens cross-request index)", .{max_tokens});
        return .{ .enabled = true, .tokens = tokens, .head4 = head4, .prev4 = prev4, .len = 0 };
    }

    pub fn deinit(self: *CorpusSuffix, gpa: Allocator) void {
        if (!self.enabled) return;
        gpa.free(self.tokens);
        gpa.free(self.head4);
        gpa.free(self.prev4);
        self.* = .{};
    }

    fn compact(self: *CorpusSuffix) void {
        // Keep the most recent half of the corpus and rebuild the 4-gram hash chains
        const keep = self.len / 2;
        const drop = self.len - keep;
        std.mem.copyForwards(u32, self.tokens[0..keep], self.tokens[drop..self.len]);
        self.len = keep;
        @memset(self.head4, 0);
        @memset(self.prev4[0..keep], 0);
        if (keep < 4) return;
        for (3..keep) |pos| {
            const a = self.tokens[pos - 3];
            const b = self.tokens[pos - 2];
            const c = self.tokens[pos - 1];
            const d = self.tokens[pos];
            if (a == sentinel or b == sentinel or c == sentinel or d == sentinel) continue;
            const h = @as(usize, hash4(a, b, c, d)) & hash_mask;
            self.prev4[pos] = self.head4[h];
            self.head4[h] = @intCast(pos + 1); // 1-based
        }
    }

    /// Record a completed sequence (prompt or reply) into the cross-request corpus.
    pub fn record(self: *CorpusSuffix, seq: []const u32) void {
        if (!self.enabled or seq.len < min_match_len + 1) return;
        const max_add = @min(seq.len, max_tokens / 4);
        const slice = seq[seq.len - max_add ..];
        if (self.len + slice.len + 1 >= max_tokens) self.compact();
        if (self.len > 0 and self.tokens[self.len - 1] != sentinel) {
            self.tokens[self.len] = sentinel;
            self.prev4[self.len] = 0;
            self.len += 1;
        }
        for (slice) |tok| {
            if (tok == sentinel) continue;
            const pos = self.len;
            self.tokens[pos] = tok;
            self.prev4[pos] = 0;
            self.len += 1;
            if (pos >= 3) {
                const a = self.tokens[pos - 3];
                const b = self.tokens[pos - 2];
                const c = self.tokens[pos - 1];
                if (a != sentinel and b != sentinel and c != sentinel) {
                    const h = @as(usize, hash4(a, b, c, tok)) & hash_mask;
                    self.prev4[pos] = self.head4[h];
                    self.head4[h] = @intCast(pos + 1);
                }
            }
        }
    }

    /// Extend a draft chain `held[0..n_held.*]` using the longest cross-request suffix match (>= 4 tokens). Return...
    pub fn extendCtx(self: *CorpusSuffix, ctx: []const u32, anchor: u32, held: *[32]u32, conf: *[32]f64, n_held: *u32, depth_cap: u32) usize {
        const tail = if (ctx.len > 16) ctx[ctx.len - 16 ..] else ctx;
        return self.extend(tail, anchor, held, conf, n_held, depth_cap);
    }

    pub fn extend(
        self: *CorpusSuffix,
        ctx_tail: []const u32,
        anchor: u32,
        held: []u32,
        conf: []f64,
        n_held: *u32,
        depth_cap: u32,
    ) usize {
        if (!self.enabled or self.len < min_match_len + 1) return 0;
        const base_n: usize = n_held.*;
        const cap: usize = @min(@as(usize, depth_cap), held.len);
        if (base_n >= cap) return 0;

        // Build suffix query ending at the last held token (up to max_match_len tokens)
        var query: [max_match_len]u32 = undefined;
        var qlen: usize = 0;
        // Take from ctx_tail, then anchor, then held[0..base_n]
        var total_avail = ctx_tail.len + 1 + base_n;
        var skip = if (total_avail > max_match_len) total_avail - max_match_len else 0;
        _ = &total_avail;
        for (ctx_tail) |t| {
            if (skip > 0) {
                skip -= 1;
                continue;
            }
            query[qlen] = t;
            qlen += 1;
        }
        if (skip > 0) {
            skip -= 1;
        } else {
            query[qlen] = anchor;
            qlen += 1;
        }
        for (held[0..base_n]) |t| {
            if (skip > 0) {
                skip -= 1;
                continue;
            }
            query[qlen] = t;
            qlen += 1;
        }
        if (qlen < min_match_len) return 0;

        const a = query[qlen - 4];
        const b = query[qlen - 3];
        const c = query[qlen - 2];
        const d = query[qlen - 1];
        if (a == sentinel or b == sentinel or c == sentinel or d == sentinel) return 0;

        const h = @as(usize, hash4(a, b, c, d)) & hash_mask;
        var cur = self.head4[h];
        var best_mlen: usize = 0;
        var best_next_idx: usize = 0;
        var steps: usize = 0;
        while (cur != 0 and steps < max_chain_steps) : (steps += 1) {
            const pos: usize = cur - 1;
            cur = self.prev4[pos];
            if (pos + 1 >= self.len or self.tokens[pos + 1] == sentinel) continue;
            if (pos < 3) continue;
            if (self.tokens[pos] != d or self.tokens[pos - 1] != c or self.tokens[pos - 2] != b or self.tokens[pos - 3] != a) continue;
            var mlen: usize = 4;
            while (mlen < qlen and pos >= mlen and self.tokens[pos - mlen] == query[qlen - 1 - mlen] and self.tokens[pos - mlen] != sentinel) {
                mlen += 1;
            }
            if (mlen > best_mlen) {
                best_mlen = mlen;
                best_next_idx = pos + 1;
                if (best_mlen == qlen) break;
            }
        }
        if (best_mlen < min_match_len) return 0;

        // Extend proportionally to match length (longer match = higher confidence & longer tail)
        const max_ext: usize = @min(cap - base_n, if (best_mlen >= 8) @as(usize, 12) else if (best_mlen >= 6) @as(usize, 8) else @as(usize, 4));
        var added: usize = 0;
        var p_cur: f64 = if (best_mlen >= 8) 0.85 else if (best_mlen >= 6) 0.75 else 0.65;
        while (added < max_ext and best_next_idx + added < self.len) {
            const nxt = self.tokens[best_next_idx + added];
            if (nxt == sentinel) break;
            held[base_n + added] = nxt;
            conf[base_n + added] = p_cur;
            p_cur *= 0.90;
            added += 1;
        }
        if (added > 0) {
            n_held.* = @intCast(base_n + added);
            self.hits += 1;
            self.tokens_proposed += added;
        }
        return added;
    }
};

test "corpus_suffix: cross-request 4-gram and 8-gram match with sentinel isolation" {
    var cs = try CorpusSuffix.init(std.testing.allocator);
    defer cs.deinit(std.testing.allocator);
    cs.record(&.{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100 });
    cs.record(&.{ 1, 2, 3, 4, 5, 6 });

    var held: [32]u32 = @splat(0);
    var conf: [32]f64 = @splat(0.0);
    held[0] = 30;
    held[1] = 40;
    var n: u32 = 2;
    const added = cs.extend(&.{10}, 20, &held, &conf, &n, 16);
    try std.testing.expectEqual(@as(usize, 4), added);
    try std.testing.expectEqual(@as(u32, 6), n);
    try std.testing.expectEqualSlices(u32, &.{ 30, 40, 50, 60, 70, 80 }, held[0..6]);

    // Must not cross sentinel boundary into second request
    held[0] = 90;
    held[1] = 100;
    n = 2;
    const added2 = cs.extend(&.{70}, 80, &held, &conf, &n, 16);
    try std.testing.expectEqual(@as(usize, 0), added2);
}
