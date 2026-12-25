//! Opt-in imprint write cadence: token floor, coalesced incremental writes, and clean-shutdown maximal tips.
const std = @import("std");
const sys = @import("sys");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const chain = @import("rows_chain.zig");
const start_rules = @import("rows_starts.zig");
const rows_store = @import("rows_store.zig");
const Allocator = std.mem.Allocator;
const Rows = rows_store.Rows;
const Name = chain.Name;
const Span = modes.Span;

pub const Policy = struct {
    min_tokens: u32 = 0,
    min_new_tokens: u32 = 0,
    min_turns: u32 = 0,

    pub fn enabled(p: Policy) bool {
        return p.min_tokens > 0 or p.min_new_tokens > 0 or p.min_turns > 0;
    }

    /// Strict startup parsing: malformed values fail fast with error.InvalidEnvironment.
    pub fn fromEnv() sys.environment.Error!Policy {
        return .{
            .min_tokens = try sys.environment.read(u32, "TF_IMPRINT_MIN_TOKENS", 0),
            .min_new_tokens = try sys.environment.read(u32, "TF_IMPRINT_MIN_NEW_TOKENS", 0),
            .min_turns = try sys.environment.read(u32, "TF_IMPRINT_MIN_TURNS", 0),
        };
    }
};

/// A RAM entry deferred by cadence; `starts` is gpa-owned and freed on every exit path.
pub const Deferred = struct {
    entry: *pc.Entry,
    starts: []u32,
    name: Name,
    turns: u32,
    last_gen: u64,
};

const Chain = struct {
    at: u32,
    born: u32,
    tail: u32,
    name: Name,
    turns: u32,
    last_gen: u64,
    used: u64,
    admitted: bool,
};

pub const Cadence = struct {
    const chain_cap = 4096;
    policy: Policy = .{},
    deferred: std.ArrayList(Deferred) = .empty,
    chains: std.ArrayList(Chain) = .empty,
    clock: u64 = 0,
    next_gen: u64 = 0,

    pub fn deinit(c: *Cadence, gpa: Allocator) void {
        c.clearDeferred(gpa);
        c.deferred.deinit(gpa);
        c.chains.deinit(gpa);
    }

    pub fn clearDeferred(c: *Cadence, gpa: Allocator) void {
        for (c.deferred.items) |d| gpa.free(d.starts);
        c.deferred.clearRetainingCapacity();
    }

    pub fn reset(c: *Cadence, gpa: Allocator) void {
        c.clearDeferred(gpa);
        c.chains.clearRetainingCapacity();
    }

    /// Remove a RAM entry before the cache frees it, releasing its cloned chunk starts.
    pub fn drop(c: *Cadence, gpa: Allocator, e: *pc.Entry) void {
        var i: usize = 0;
        while (i < c.deferred.items.len) {
            if (c.deferred.items[i].entry == e) {
                gpa.free(c.deferred.orderedRemove(i).starts);
            } else i += 1;
        }
    }

    /// True when `e` should be queued now (caller keeps `own`); false when consumed, deferred, or skipped.
    pub fn admit(c: *Cadence, r: *Rows, e: *pc.Entry, own: []u32, request_gen: u64) bool {
        const p = c.policy;
        std.debug.assert(p.min_tokens == 0 or e.at >= p.min_tokens);
        if (alreadyTracked(r, c, e)) {
            r.gpa.free(own);
            return false;
        }
        const continues = (request_gen & pc.Store.continuation_bit) != 0;
        const gen = c.resolveGen(request_gen & ~pc.Store.continuation_bit);
        const state_name = chain.state(r.keying, e.tokens, e.decode_spans, own, e.at);
        const base = longestBase(r, e.at, e.tokens, e.decode_spans, own);
        if (base == null) return c.admitNow(r, e, own, state_name, gen);
        if (base.? == e.at) {
            if (r.find(state_name)) |idx| {
                r.touch(idx);
                r.gpa.free(own);
                return false;
            }
            c.deferred.append(r.gpa, .{ .entry = e, .starts = own, .name = state_name, .turns = 0, .last_gen = gen }) catch |err| {
                r.gpa.free(own);
                r.counts.skipped += 1;
                pc.note("imprint: saving {d} tokens skipped ({s})", .{ e.at, @errorName(err) });
            };
            return false;
        }
        const delta = e.at - base.?;
        const turns = c.nextTurns(r.keying, base.?, e.at, e.born, e.tokens, e.decode_spans, own, gen, continues);
        const due = if (p.min_new_tokens == 0 and p.min_turns == 0)
            true
        else
            (p.min_new_tokens > 0 and delta >= p.min_new_tokens) or
                (p.min_turns > 0 and turns >= p.min_turns);
        if (due) return c.admitNow(r, e, own, state_name, gen);
        c.deferred.append(r.gpa, .{ .entry = e, .starts = own, .name = state_name, .turns = turns, .last_gen = gen }) catch |err| {
            r.gpa.free(own);
            r.counts.skipped += 1;
            pc.note("imprint: saving {d} tokens skipped ({s})", .{ e.at, @errorName(err) });
            return false;
        };
        c.recordChain(r.gpa, r.keying, e.at, e.born, e.tokens, e.decode_spans, own, state_name, turns, gen, false);
        return false;
    }

    fn admitNow(c: *Cadence, r: *Rows, e: *pc.Entry, own: []u32, state_name: Name, gen: u64) bool {
        r.queue.ensureUnusedCapacity(r.gpa, 1) catch |err| {
            r.gpa.free(own);
            r.counts.skipped += 1;
            pc.note("imprint: saving {d} tokens skipped ({s})", .{ e.at, @errorName(err) });
            return false;
        };
        c.recordChain(r.gpa, r.keying, e.at, e.born, e.tokens, e.decode_spans, own, state_name, 0, gen, true);
        return true;
    }

    /// Move a deferred entry into `r.queue` on spill eviction; disk-covered or stopped entries drop cleanly.
    pub fn promoteForSpill(c: *Cadence, r: *Rows, e: *pc.Entry) void {
        const i = for (c.deferred.items, 0..) |d, k| {
            if (d.entry == e) break k;
        } else return;
        const d = c.deferred.orderedRemove(i);
        if (r.stopped or coveredOnDisk(r, d.entry.at, d.entry.tokens, d.entry.decode_spans, d.starts)) {
            r.gpa.free(d.starts);
            return;
        }
        r.queue.append(r.gpa, .{ .entry = d.entry, .starts = d.starts, .name = d.name }) catch |err| {
            r.gpa.free(d.starts);
            r.counts.skipped += 1;
            pc.note("imprint: saving {d} tokens skipped ({s})", .{ d.entry.at, @errorName(err) });
        };
    }

    /// Select eligible maximal tips into `r.queue`; tips covered only by pending writes stay deferred for retry.
    pub fn flushTips(c: *Cadence, r: *Rows) void {
        if (c.deferred.items.len == 0) return;
        const items = c.deferred.items;
        const eligible_bit: u8 = 1;
        const keep_bit: u8 = 2;
        const retain_bit: u8 = 4;
        const flags = r.gpa.alloc(u8, items.len) catch {
            for (items) |d| {
                r.gpa.free(d.starts);
                r.counts.skipped += 1;
                pc.note("imprint: saving {d} tokens skipped (OutOfMemory)", .{d.entry.at});
            }
            c.deferred.clearRetainingCapacity();
            return;
        };
        defer r.gpa.free(flags);
        for (items, 0..) |d, i| flags[i] = if (flushEligible(r, d.entry)) eligible_bit else 0;
        for (items, 0..) |d, i| {
            if ((flags[i] & eligible_bit) == 0) continue;
            if (dominatedByEligible(r.keying, items, flags, i)) continue;
            if (coveredOnDisk(r, d.entry.at, d.entry.tokens, d.entry.decode_spans, d.starts)) continue;
            if (coveredByPending(r, d.entry.at, d.entry.tokens, d.entry.decode_spans, d.starts)) {
                flags[i] |= retain_bit;
                continue;
            }
            flags[i] |= keep_bit;
        }
        var retained: usize = 0;
        for (items, 0..) |d, i| {
            if ((flags[i] & retain_bit) != 0) {
                items[retained] = d;
                retained += 1;
                continue;
            }
            if ((flags[i] & keep_bit) == 0) {
                r.gpa.free(d.starts);
                continue;
            }
            r.queue.append(r.gpa, .{ .entry = d.entry, .starts = d.starts, .name = d.name }) catch |err| {
                r.gpa.free(d.starts);
                r.counts.skipped += 1;
                pc.note("imprint: saving {d} tokens skipped ({s})", .{ d.entry.at, @errorName(err) });
            };
        }
        c.deferred.items.len = retained;
    }

    fn resolveGen(c: *Cadence, request_gen: u64) u64 {
        if (request_gen != 0) return request_gen;
        c.next_gen +%= 1;
        if (c.next_gen == 0) c.next_gen = 1;
        return c.next_gen | (@as(u64, 1) << 63);
    }

    fn nextTurns(c: *const Cadence, keying: chain.Keying, base_at: u32, at: u32, born: u32, tokens: []const u32, spans: []const Span, starts: []const u32, gen: u64, continues: bool) u32 {
        var best_at: u32 = 0;
        var found = false;
        var best_turns: u32 = 0;
        var best_gen: u64 = 0;
        var best_born: u32 = 0;
        for (c.deferred.items) |d| {
            if (d.entry.at <= base_at or d.entry.at > at) continue;
            if (found and d.entry.at <= best_at) continue;
            if (!isPrefix(keying, d.entry.at, d.entry.tokens, d.entry.decode_spans, d.starts, at, tokens, spans, starts)) continue;
            found = true;
            best_at = d.entry.at;
            best_turns = d.turns;
            best_gen = d.last_gen;
            best_born = d.entry.born;
        }
        for (c.chains.items) |ch| {
            if (ch.at < base_at or ch.at > at) continue;
            if (ch.admitted and ch.at > base_at) continue;
            if (found and ch.at <= best_at) continue;
            if (ch.at > 0 and tokens[ch.at - 1] != ch.tail) continue;
            const prefix_name = chainNameAt(keying, ch.at, at, tokens, spans, starts) orelse continue;
            if (!std.mem.eql(u8, &prefix_name, &ch.name)) continue;
            found = true;
            best_at = ch.at;
            best_turns = if (ch.at == base_at) 0 else ch.turns;
            best_gen = ch.last_gen;
            best_born = ch.born;
        }
        if (!found) return 1;
        return if (best_gen == gen or (continues and best_born == born)) best_turns else best_turns +| 1;
    }

    fn recordChain(c: *Cadence, gpa: Allocator, keying: chain.Keying, at: u32, born: u32, tokens: []const u32, spans: []const Span, starts: []const u32, name: Name, turns: u32, gen: u64, admitted: bool) void {
        c.clock +%= 1;
        const tail: u32 = if (at > 0) tokens[at - 1] else 0;
        const rec: Chain = .{ .at = at, .born = born, .tail = tail, .name = name, .turns = turns, .last_gen = gen, .used = c.clock, .admitted = admitted };
        var replaced = false;
        var i: usize = 0;
        while (i < c.chains.items.len) {
            const ch = &c.chains.items[i];
            if (ch.at == at and std.mem.eql(u8, &ch.name, &name)) {
                if (!replaced) {
                    ch.* = rec;
                    replaced = true;
                    i += 1;
                } else _ = c.chains.swapRemove(i);
                continue;
            }
            if (ch.at < at and (!ch.admitted or ch.last_gen != gen) and (ch.at == 0 or tokens[ch.at - 1] == ch.tail)) {
                if (chainNameAt(keying, ch.at, at, tokens, spans, starts)) |prefix_name| {
                    if (std.mem.eql(u8, &prefix_name, &ch.name)) {
                        if (!replaced) {
                            ch.* = rec;
                            replaced = true;
                            i += 1;
                        } else _ = c.chains.swapRemove(i);
                        continue;
                    }
                }
            }
            i += 1;
        }
        if (replaced) return;
        if (c.chains.items.len < chain_cap) {
            c.chains.append(gpa, rec) catch c.evictOldestChain(rec);
            return;
        }
        c.evictOldestChain(rec);
    }

    fn evictOldestChain(c: *Cadence, rec: Chain) void {
        if (c.chains.items.len == 0) return;
        var oldest: usize = 0;
        var oldest_used = c.chains.items[0].used;
        for (c.chains.items[1..], 1..) |ch, i| if (ch.used < oldest_used) {
            oldest = i;
            oldest_used = ch.used;
        };
        c.chains.items[oldest] = rec;
    }
};

fn flushEligible(r: *const Rows, e: *const pc.Entry) bool {
    if (e.expired and e.removed_as != .expired) return false;
    if (r.img.whole) |whole| if (!whole(r.family.ptr, e.saved)) return false;
    return true;
}

/// Live, current-generation, non-abandoned, non-failed active sliced gather.
fn activeLive(r: *const Rows) ?*const rows_store.write.slice.Active {
    const act = r.sliced.active orelse return null;
    const w = r.worker orelse return null;
    if (!w.valid(act.job) or act.job.abandoned.load(.acquire)) return null;
    if (act.job.done.load(.acquire) and act.job.failure != null) return null;
    return act;
}

fn alreadyTracked(r: *const Rows, c: *const Cadence, e: *pc.Entry) bool {
    for (c.deferred.items) |d| if (d.entry == e) return true;
    for (r.queue.items) |q| if (q.entry == e) return true;
    if (r.job) |j| if (j.entry == e) return true;
    if (r.sliced.active) |act| if (act.entry == e) return true;
    return false;
}

/// True when `a` is a resumable prefix of `b` (including lookahead tokens, decoded spans, and planned starts).
pub fn isPrefix(keying: chain.Keying, a_at: u32, a_tokens: []const u32, a_spans: []const Span, a_starts: []const u32, b_at: u32, b_tokens: []const u32, b_spans: []const Span, b_starts: []const u32) bool {
    if (a_at > b_at or a_tokens.len > b_tokens.len) return false;
    if (!std.mem.eql(u32, a_tokens, b_tokens[0..a_tokens.len])) return false;
    if (!modes.equal(a_spans, b_spans, a_at)) return false;
    if (!keying.planned) return true;
    if (a_at == b_at) return std.mem.eql(u32, a_starts, b_starts);
    return start_rules.sameBelow(b_starts, a_starts, a_at);
}

fn chainNameAt(keying: chain.Keying, prefix_at: u32, full_at: u32, full_tokens: []const u32, full_spans: []const Span, full_starts: []const u32) ?Name {
    const len = @as(usize, prefix_at) + keying.lookahead;
    if (prefix_at > full_at or len > full_tokens.len) return null;
    if (!keying.planned) return chain.state(keying, full_tokens[0..len], full_spans, &.{}, prefix_at);
    if (prefix_at == full_at) return chain.state(keying, full_tokens[0..len], full_spans, full_starts, prefix_at);
    if (std.mem.indexOfScalar(u32, full_starts, prefix_at) == null) return null;
    var n: usize = 0;
    while (n < full_starts.len and full_starts[n] < prefix_at) n += 1;
    return chain.state(keying, full_tokens[0..len], full_spans, full_starts[0..n], prefix_at);
}

fn dominatedByEligible(keying: chain.Keying, items: []const Deferred, flags: []const u8, i: usize) bool {
    const a = items[i];
    for (items, 0..) |b, j| {
        if (i == j or (flags[j] & 1) == 0) continue;
        if (a.entry.at > b.entry.at) continue;
        if (a.entry.at == b.entry.at and j < i) continue;
        if (isPrefix(keying, a.entry.at, a.entry.tokens, a.entry.decode_spans, a.starts, b.entry.at, b.entry.tokens, b.entry.decode_spans, b.starts)) return true;
    }
    return false;
}

const MatchQuery = struct {
    keying: chain.Keying,
    at: u32,
    tokens: []const u32,
    spans: []const Span,
    starts: []const u32,
};

fn prefixOfQuery(q: MatchQuery, at: u32, tokens: []const u32, spans: []const Span, starts: []const u32) bool {
    return isPrefix(q.keying, at, tokens, spans, starts, q.at, q.tokens, q.spans, q.starts);
}

fn queryCoveredBy(q: MatchQuery, at: u32, tokens: []const u32, spans: []const Span, starts: []const u32) bool {
    return isPrefix(q.keying, q.at, q.tokens, q.spans, q.starts, at, tokens, spans, starts);
}

/// Longest matching persisted, queued, or live in-flight prefix of `(at, tokens, spans, starts)`.
fn longestBase(r: *const Rows, at: u32, tokens: []const u32, spans: []const Span, starts: []const u32) ?u32 {
    var best: ?u32 = null;
    for (r.states.items) |*s| {
        if (best != null and s.at <= best.?) continue;
        if (isPrefix(r.keying, s.at, s.tokens, s.spans, s.starts, at, tokens, spans, starts)) best = s.at;
    }
    for (r.queue.items) |q| {
        if (best != null and q.entry.at <= best.?) continue;
        if (isPrefix(r.keying, q.entry.at, q.entry.tokens, q.entry.decode_spans, q.starts, at, tokens, spans, starts)) best = q.entry.at;
    }
    if (r.job) |j| {
        if ((best == null or j.entry.at > best.?) and isPrefix(r.keying, j.entry.at, j.entry.tokens, j.entry.decode_spans, j.starts, at, tokens, spans, starts)) best = j.entry.at;
    }
    if (activeLive(r)) |act| {
        const j = act.job;
        if ((best == null or j.at > best.?) and isPrefix(r.keying, j.at, j.tokens, j.spans, j.starts, at, tokens, spans, starts)) best = j.at;
    }
    if (r.worker) |w| {
        const query: MatchQuery = .{ .keying = r.keying, .at = at, .tokens = tokens, .spans = spans, .starts = starts };
        if (w.longestMatching(query, prefixOfQuery)) |w_at| {
            if (best == null or w_at > best.?) best = w_at;
        }
    }
    return best;
}

/// True when a state already persisted in `r.states` covers `(at, tokens, spans, starts)`.
fn coveredOnDisk(r: *const Rows, at: u32, tokens: []const u32, spans: []const Span, starts: []const u32) bool {
    for (r.states.items) |*s| {
        if (isPrefix(r.keying, at, tokens, spans, starts, s.at, s.tokens, s.spans, s.starts)) return true;
    }
    return false;
}

/// True when a queued, sync-active, sliced-active, or live async-worker job covers `(at, tokens, spans, starts)`.
fn coveredByPending(r: *const Rows, at: u32, tokens: []const u32, spans: []const Span, starts: []const u32) bool {
    for (r.queue.items) |q| {
        if (isPrefix(r.keying, at, tokens, spans, starts, q.entry.at, q.entry.tokens, q.entry.decode_spans, q.starts)) return true;
    }
    if (r.job) |j| {
        if (isPrefix(r.keying, at, tokens, spans, starts, j.entry.at, j.entry.tokens, j.entry.decode_spans, j.starts)) return true;
    }
    if (activeLive(r)) |act| {
        const j = act.job;
        if (isPrefix(r.keying, at, tokens, spans, starts, j.at, j.tokens, j.spans, j.starts)) return true;
    }
    if (r.worker) |w| {
        const query: MatchQuery = .{ .keying = r.keying, .at = at, .tokens = tokens, .spans = spans, .starts = starts };
        if (w.longestMatching(query, queryCoveredBy) != null) return true;
    }
    return false;
}
