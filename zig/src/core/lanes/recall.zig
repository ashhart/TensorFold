//! Recall: drafts copied from a record of what a server read and wrote (not the prompt cache's learned states).
const std = @import("std");
const Allocator = std.mem.Allocator;
const fill = @import("fill.zig");
pub const record = @import("recall_record.zig");
pub const Record = record.Record;

/// The record and what its copies landed, shared by every stream; `lock` guards both.
pub const Shared = struct {
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    record: Record,
    vocab: u32 = 0, // a disk store sets its tokenizer cap; zero is a trusted in-memory record
    rates: Rates = .{},
    params: Params = .{},

    pub fn lock(s: *Shared) void {
        s.mutex.lockUncancelable(s.io);
    }

    pub fn unlock(s: *Shared) void {
        s.mutex.unlock(s.io);
    }
};

/// Match lengths that open each band: a band's copies land at their own learned rate.
pub const bands = [_]u32{ 16, 32, 64 };
/// Opt-in short match sub-tiers below `bands[0]` (`8..11` and `12..15`), priced and backed off apart from `bands`.
pub const short_bands = [_]u32{ 8, 12 };
pub const min_match_switch = "TF_RECALL_MIN_MATCH";
pub const short_max_switch = "TF_RECALL_SHORT_MAX";
/// The longest wait between probes of a band whose copies lose.
const probe_most: u32 = 1024;

/// Every stream's Recall copies by band: what landed, so a cold or noisy record stops proposing by itself.
pub const Rates = struct {
    /// Separate rates and probe backoff for opt-in `8..11` and `12..15` short matches.
    pub const Short = struct {
        landed: [short_bands.len]f64 = .{ 0.45, 0.55 }, // conservative priors: 0.47 and 0.52 an id
        missed: [short_bands.len]f64 = .{ 0.5, 0.5 },
        probe_every: [short_bands.len]u32 = .{ 32, 32 },
        since: [short_bands.len]u32 = .{ 0, 0 },
        proposals: u64 = 0,
        proposed: u64 = 0,
        accepted: u64 = 0,

        pub fn tier(len: u32) usize {
            return if (len >= short_bands[1]) 1 else 0;
        }

        pub fn rate(s: *const Short, t: usize) f64 {
            return s.landed[t] / (s.landed[t] + s.missed[t]);
        }

        pub fn observe(s: *Short, t: usize, proposed: u64, accepted: u64, probing: bool) void {
            s.landed[t] = 0.95 * s.landed[t] + @as(f64, @floatFromInt(accepted));
            s.missed[t] = 0.95 * s.missed[t] + @as(f64, @floatFromInt(@intFromBool(accepted < proposed)));
            s.proposals += 1;
            s.proposed += proposed;
            s.accepted += accepted;
            if (probing) s.probe_every[t] = if (2 * accepted >= proposed) 32 else @min(probe_most, 2 * s.probe_every[t]);
        }

        pub fn pays(s: *const Short, t: usize, n: usize, bar: f64) bool {
            return n >= 2 and expected(s.rate(t), n) > bar;
        }

        pub fn probe(s: *Short, t: usize) bool {
            s.since[t] += 1;
            if (s.since[t] < s.probe_every[t]) return false;
            s.since[t] = 0;
            return true;
        }
    };

    landed: [bands.len]f64 = .{ 0.75, 2, 4.5 }, // priors: 0.6, 0.8 and 0.9 a copied id, worth half a miss each
    missed: [bands.len]f64 = .{ 0.5, 0.5, 0.5 },
    probe_every: u32 = 32, // unpriced lookups between probes
    since: u32 = 0,
    proposals: u64 = 0,
    proposed: u64 = 0,
    accepted: u64 = 0,
    short: Short = .{},

    pub fn band(len: u32) usize {
        var b: usize = 0;
        while (b + 1 < bands.len and len >= bands[b + 1]) b += 1;
        return b;
    }

    /// A band's chance that a copied id lands when the ids before it did.
    pub fn rate(r: *const Rates, b: usize) f64 {
        return r.landed[b] / (r.landed[b] + r.missed[b]);
    }

    /// A copy of `proposed` ids landed `accepted`; a probe that landed half or more ends the backoff, else doubles it.
    pub fn observe(r: *Rates, b: usize, proposed: u64, accepted: u64, probing: bool) void {
        r.landed[b] = 0.95 * r.landed[b] + @as(f64, @floatFromInt(accepted));
        r.missed[b] = 0.95 * r.missed[b] + @as(f64, @floatFromInt(@intFromBool(accepted < proposed)));
        r.proposals += 1;
        r.proposed += proposed;
        r.accepted += accepted;
        if (probing) r.probe_every = if (2 * accepted >= proposed) 32 else @min(probe_most, 2 * r.probe_every);
    }

    /// A short-tier copy (`8..15`) updates its own tier rates/backoff plus total Recall counters.
    pub fn observeShort(r: *Rates, t: usize, proposed: u64, accepted: u64, probing: bool) void {
        r.short.observe(t, proposed, accepted, probing);
        r.proposals += 1;
        r.proposed += proposed;
        r.accepted += accepted;
    }

    /// Whether some band's copy of `n` ids is expected to land more than `head` tokens a round.
    pub fn pays(r: *const Rates, n: usize, head: f64) bool {
        for (0..bands.len) |b| if (expected(r.rate(b), n) > head) return true;
        return false;
    }

    /// Whether this ask, priced out, is the next probe.
    fn probe(r: *Rates) bool {
        r.since += 1;
        if (r.since < r.probe_every) return false;
        r.since = 0;
        return true;
    }
};

/// Tokens a round with a copy of `n` ids is expected to land at `q` an id, its own token included.
pub fn expected(q: f64, n: usize) f64 {
    var total: f64 = 1;
    var reach: f64 = 1;
    for (0..n) |_| {
        reach *= q;
        total += reach;
    }
    return total;
}

pub const Params = struct {
    min_match: u32 = bands[0], // matched ids a Recall copy or graft needs
    quiet: u64 = 4, // rounds a stream leaves Recall after a copy that landed nothing
    short_max: u32 = 8, // max drafts for 12-15 matches (8-11 caps at half, >= 2)
    short_min_gain: f64 = 1.25, // break-even expected tokens/round for short 8-15 matches

    /// Validated Recall parameters from environment; unset leaves exact stock defaults (`min_match=16`).
    pub fn fromEnv() !Params {
        const env = @import("sys").environment;
        return .{
            .min_match = try env.read(u32, min_match_switch, bands[0]),
            .short_max = try env.read(u32, short_max_switch, 8),
        };
    }

    pub fn shortEnabled(p: Params) bool {
        return p.min_match < bands[0];
    }

    pub fn shortTierActive(p: Params, tier: usize) bool {
        if (!p.shortEnabled()) return false;
        return if (tier == 0) p.min_match < short_bands[1] else p.min_match < bands[0];
    }

    pub fn shortCap(p: Params, tier: usize, most: usize) usize {
        const limit: usize = if (tier == 0) @max(2, p.short_max / 2) else @max(2, p.short_max);
        return @min(most, limit);
    }
};

/// A stream's reads of the record: copies priced against its own rounds, and candidates for its grafts.
pub const Reader = struct {
    gpa: Allocator,
    shared: *Shared,
    params: Params = .{},
    out: std.ArrayList(u32) = .empty,
    head: f64 = 2, // tokens the stream's own rounds landed lately: the bar a 16+ copy's expected tokens must pass
    short_head: ?f64 = null, // separate baseline for 8-15 matches (null follows `head`; 1.0 on no-MTP models)
    band: usize = 0, // the last copy's band
    last_short: ?usize = null, // the last copy's short tier (null: stock 16+ band)
    probing: bool = false, // the last copy was a probe
    quiet_until: u64 = 0,
    short_quiet_until: [short_bands.len]u64 = .{ 0, 0 },
    short_misses: [short_bands.len]u8 = .{ 0, 0 },
    memo: ?u64 = null, // the last ask's context and width, hashed: the same ask again in its round gets the same answer
    lookups: u64 = 0,
    proposals: u64 = 0,
    proposed: u64 = 0,
    accepted: u64 = 0,
    short_proposals: u64 = 0,
    short_proposed: u64 = 0,
    short_accepted: u64 = 0,

    /// Admit a disk record once; a wider tokenizer may still contain only valid embedding ids.
    pub fn checkVocabulary(x: *const Reader, rows: usize) error{TokenOutsideVocabulary}!void {
        if (x.shared.vocab <= rows) return;
        x.shared.lock();
        defer x.shared.unlock();
        const r = &x.shared.record;
        var at = r.base();
        while (at < r.end) : (at += 1) {
            const id = r.id(at);
            if (id != record.mark and id >= rows) return error.TokenOutsideVocabulary;
        }
    }

    pub fn deinit(x: *Reader) void {
        x.out.deinit(x.gpa);
    }

    /// The record's continuation of `ctx` (owned until the next call), or empty when it is not expected to pay.
    pub fn propose(x: *Reader, ctx: []const u32, most: usize, round: u64) []const u32 {
        if (ctx.len == 0 or most < 2 or round < x.quiet_until) return &.{};
        const key = memoKey(ctx, most);
        if (x.memo) |m| if (m == key) return x.out.items;
        x.out.clearRetainingCapacity();
        x.out.ensureTotalCapacity(x.gpa, most) catch return &.{};
        x.memo = key;
        x.shared.lock();
        defer x.shared.unlock();
        const rates = &x.shared.rates;
        const bar = @max(x.short_head orelse x.head, x.params.short_min_gain);
        const long_pays = rates.pays(most, x.head);
        var short_pays = false;
        if (x.params.shortEnabled()) {
            for (0..short_bands.len) |t| {
                if (x.params.shortTierActive(t) and round >= x.short_quiet_until[t] and
                    rates.short.pays(t, x.params.shortCap(t, most), bar))
                {
                    short_pays = true;
                    break;
                }
            }
        }
        // Stock long-match probes keep their schedule even when only a short tier can pay.
        const probing_long = !long_pays and rates.probe();
        var probing_short: [short_bands.len]bool = .{ false, false };
        if (!long_pays and !short_pays) {
            if (x.params.shortEnabled()) {
                for (0..short_bands.len) |t| {
                    if (x.params.shortTierActive(t) and round >= x.short_quiet_until[t])
                        probing_short[t] = rates.short.probe(t);
                }
            }
            if (!probing_long and !probing_short[0] and !probing_short[1]) return &.{};
        }
        x.lookups += 1;
        const m = x.shared.record.longest(ctx);
        if (m.len < x.params.min_match) return &.{};
        if (m.len >= bands[0]) {
            if (!long_pays and !probing_long) return &.{};
            const got = x.shared.record.copy(m.at, x.out.allocatedSlice()[0..most]);
            if (got.len < 2) return &.{};
            const b = Rates.band(m.len);
            var probing = probing_long;
            if (!probing and expected(rates.rate(b), got.len) <= x.head) {
                probing = rates.probe();
                if (!probing) return &.{};
            }
            x.out.items.len = got.len;
            x.band = b;
            x.last_short = null;
            x.probing = probing;
            x.proposals += 1;
            x.proposed += got.len;
            return x.out.items;
        }
        const tier = Rates.Short.tier(m.len);
        if (round < x.short_quiet_until[tier]) return &.{};
        const cap = x.params.shortCap(tier, most);
        if (cap < 2 or !x.shared.record.shortConsensus(ctx, m)) return &.{};
        const got = x.shared.record.copy(m.at, x.out.allocatedSlice()[0..cap]);
        if (got.len < 2) return &.{};
        var probing = probing_short[tier];
        if (!probing and expected(rates.short.rate(tier), got.len) <= bar) {
            if (!long_pays and !short_pays) return &.{};
            probing = rates.short.probe(tier);
            if (!probing) return &.{};
        }
        x.out.items.len = got.len;
        x.last_short = tier;
        x.probing = probing;
        x.proposals += 1;
        x.proposed += got.len;
        x.short_proposals += 1;
        x.short_proposed += got.len;
        return x.out.items;
    }

    /// What a lookup reads of `ctx` (its last max_match ids) and the width asked, hashed.
    fn memoKey(ctx: []const u32, most: usize) u64 {
        return std.hash.Wyhash.hash(most, std.mem.sliceAsBytes(ctx[ctx.len -| record.max_match..]));
    }

    /// The last copy landed `accepted` of its `proposed` ids; none landed keeps the stream off a few rounds.
    pub fn observe(x: *Reader, proposed: i64, accepted: i64, round: u64) void {
        x.memo = null;
        if (proposed <= 0) return;
        const p: u64 = @intCast(proposed);
        const a: u64 = @intCast(std.math.clamp(accepted, 0, proposed));
        x.accepted += a;
        if (x.last_short) |tier| {
            x.last_short = null;
            x.short_accepted += a;
            if (a == 0) {
                const shift: u6 = @intCast(@min(x.short_misses[tier], 4));
                x.short_quiet_until[tier] = round + 1 + (x.params.quiet << shift);
                x.short_misses[tier] +|= 1;
            } else {
                x.short_misses[tier] = 0;
                x.short_quiet_until[tier] = 0;
            }
            x.shared.lock();
            defer x.shared.unlock();
            x.shared.rates.observeShort(tier, p, a, x.probing);
            return;
        }
        if (a == 0) x.quiet_until = round + 1 + x.params.quiet;
        x.shared.lock();
        defer x.shared.unlock();
        x.shared.rates.observe(x.band, p, a, x.probing);
    }

    /// A round of the stream's own drafts (a head, a tree or none) landed `tokens`.
    pub fn noteHead(x: *Reader, tokens: usize) void {
        x.memo = null;
        x.last_short = null;
        const t: f64 = @floatFromInt(tokens);
        x.head += 0.25 * (t - x.head);
        if (x.short_head) |*sh| sh.* += 0.25 * (t - sh.*);
    }

    /// Up to `most` distinct continuations of `ctx` as graft proposals of `span` ids, weighed by match up to `longest`.
    pub fn candidates(
        x: *Reader,
        a: Allocator,
        ctx: []const u32,
        span: usize,
        most: usize,
        longest: u32,
    ) ![]fill.Proposal {
        if (span == 0 or most == 0) return &.{};
        var found: [8]record.Found = undefined;
        const scratch = try a.alloc(u32, span);
        x.shared.lock();
        defer x.shared.unlock();
        x.lookups += 1;
        const room = found[0..@min(most, found.len)];
        const min_graft = @max(x.params.min_match, bands[0]);
        const n = x.shared.record.continuations(ctx, min_graft, span, scratch, room);
        const out = try a.alloc(fill.Proposal, n);
        for (out, found[0..n]) |*o, f| o.* = .{
            .tokens = x.shared.record.copy(f.at, try a.alloc(u32, span)),
            .weight = @floatFromInt(@min(f.len, longest)),
            .recalled = true,
        };
        return out;
    }

    /// The stream's counters as the reply's telemetry: `{"recall": {...}}`.
    pub fn telemetry(x: *const Reader, buf: []u8) []const u8 {
        const fmt = "{{\"recall\": {{\"lookups\": {d}, \"proposals\": {d}, \"proposed\": {d}, \"accepted\": {d}}}}}";
        return std.fmt.bufPrint(buf, fmt, .{ x.lookups, x.proposals, x.proposed, x.accepted }) catch "";
    }
};

test {
    _ = @import("recall_test.zig");
    _ = @import("recall_engine_test.zig");
}
