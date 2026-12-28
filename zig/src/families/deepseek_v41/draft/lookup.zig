//! Priced per-request lookup drafting (TF_DSV41_LOOKUP_PLAN=1, TF_DSV41_COPY_DRAFTER=1): suffix matches that pay.

const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const costs_mod = @import("costs.zig");
const depth = @import("depth.zig");
const joint = @import("joint.zig");

/// (shortest match of the band, prior p)
pub const bands = [_]struct { least: i64, prior: f64 }{ .{ .least = 0, .prior = 0.45 }, .{ .least = 8, .prior = 0.7 }, .{ .least = 16, .prior = 0.8 }, .{ .least = 32, .prior = 0.9 } };
pub const prior_weight: f64 = 2.0;
pub const decay: f64 = 0.85;
pub const probe_every = 8;
pub const copy_probe_every = 2;
pub const probe_match: i64 = 16;
pub const alt_window = 8;
pub const candidates = 64;
pub const extend_to = 64;
pub const initial_offer: usize = 8;
/// Conditional per-step continuation floor and slope for active `copy_drafter` span matches (`b >= 1`).
pub const copy_span_base: f64 = 0.75;
pub const copy_span_slope: f64 = 0.25;
/// An image row's virtual id base: never a token to draft
pub const vbase: u32 = 1 << 24;
pub const max_rows = depth.slot_rows; // 16

pub fn bandOf(length: i64) usize {
    var b: usize = 0;
    for (bands, 0..) |x, i| if (length >= x.least) {
        b = i;
    };
    return b;
}

/// TF_DSV41_LOOKUP_PLAN, TF_DSV41_COPY_DRAFTER, TF_DSV41_LOOKUP, TF_DSV41_LOOKUP_MIN, TF_DSV41_MAX_ROWS.
pub const Settings = struct {
    plan: bool = false,
    copy_drafter: bool = false,
    lookup: bool = true,
    min_match: i64 = 4,
    max_rows: i64 = max_rows,

    pub const copy_drafter_lookup_refusal = "TF_DSV41_COPY_DRAFTER=1 requires TF_DSV41_LOOKUP to be enabled";

    /// Whether `TF_DSV41_LOOKUP` is enabled (`null` defaults to true; blank turns lookup drafts off).
    pub fn lookupEnabled(raw: ?[]const u8) !bool {
        const blank_off = raw != null and std.mem.trim(u8, raw.?, " \t").len == 0;
        return !blank_off and try @import("sys").environment.value(bool, "TF_DSV41_LOOKUP", raw, true);
    }

    /// Refuses `TF_DSV41_COPY_DRAFTER=1` when `TF_DSV41_LOOKUP` is off or blank, returning the parsed switches.
    pub fn checkCopyDrafter(environment: anytype) !struct { copy_drafter: bool, lookup: bool } {
        const copy_drafter = try @import("sys").environment.value(bool, "TF_DSV41_COPY_DRAFTER", environment.get("TF_DSV41_COPY_DRAFTER"), false);
        const lookup = try lookupEnabled(environment.get("TF_DSV41_LOOKUP"));
        if (copy_drafter and !lookup) {
            if (!@import("builtin").is_test) std.log.err("{s}", .{copy_drafter_lookup_refusal});
            return error.InvalidEnvironment;
        }
        return .{ .copy_drafter = copy_drafter, .lookup = lookup };
    }

    pub fn fromEnv() !Settings {
        var s: Settings = .{};
        const plan = try @import("sys").environment.read(bool, "TF_DSV41_LOOKUP_PLAN", false);
        const checked = try checkCopyDrafter(@import("sys").environment.Process{});
        s.copy_drafter = checked.copy_drafter;
        s.lookup = checked.lookup;
        s.plan = plan or s.copy_drafter;
        s.min_match = try @import("sys").environment.read(i64, "TF_DSV41_LOOKUP_MIN", s.min_match);
        s.max_rows = try @import("sys").environment.read(i64, "TF_DSV41_MAX_ROWS", s.max_rows);
        return s;
    }
};

/// Where every n-gram of a growing history ends.
pub const SuffixIndex = struct {
    gpa: Allocator,
    n: usize,
    tokens: std.ArrayList(u32) = .empty,
    ends: std.AutoHashMapUnmanaged([3]u32, std.ArrayList(u32)) = .empty,
    indexed: usize = 0,

    pub fn init(gpa: Allocator, n: usize) SuffixIndex {
        std.debug.assert(n >= 1 and n <= 3);
        return .{ .gpa = gpa, .n = n };
    }

    pub fn deinit(x: *SuffixIndex) void {
        var it = x.ends.valueIterator();
        while (it.next()) |l| l.deinit(x.gpa);
        x.ends.deinit(x.gpa);
        x.tokens.deinit(x.gpa);
    }

    pub fn extend(x: *SuffixIndex, tokens: []const u32) !void {
        try x.tokens.appendSlice(x.gpa, tokens);
    }

    fn key(x: *const SuffixIndex, end: usize) [3]u32 {
        var k: [3]u32 = @splat(0);
        @memcpy(k[0..x.n], x.tokens.items[end - x.n .. end]);
        return k;
    }

    /// The n-grams ending at indexed .. len - 1 (the one ending at the history's end joins once a token follows it).
    fn index(x: *SuffixIndex) !void {
        const last = x.tokens.items.len;
        var end = @max(x.indexed, x.n);
        while (end < last) : (end += 1) {
            const g = try x.ends.getOrPut(x.gpa, x.key(end));
            if (!g.found_existing) g.value_ptr.* = .empty;
            try g.value_ptr.append(x.gpa, @intCast(end));
        }
        x.indexed = @max(x.indexed, last);
    }

    pub const Match = struct { len: i64, end: i64 };
    pub const FeatureMatch = struct { len: i64, end: i64, runner_up_agree: bool, copy_len_m: usize };

    /// The longest match of the history's suffix ending before its end (ties to the most recent), (0, -1) for none.
    pub fn match(x: *SuffixIndex) !Match {
        const t = x.tokens.items;
        const L = t.len;
        if (L <= x.n) return .{ .len = 0, .end = -1 };
        try x.index();
        const ends = x.ends.get(x.key(L)) orelse return .{ .len = 0, .end = -1 };
        const reach = @max(extend_to, x.n);
        var best: Match = .{ .len = 0, .end = -1 };
        const from = ends.items.len -| candidates;
        var i = ends.items.len;
        while (i > from) {
            i -= 1;
            const end: usize = ends.items[i];
            var length: usize = x.n;
            const limit = @min(reach, end);
            while (length < limit and t[end - 1 - length] == t[L - 1 - length]) length += 1;
            if (length > best.len) {
                best = .{ .len = @intCast(length), .end = @intCast(end) };
                if (length >= reach) break;
            }
        }
        return best;
    }

    /// Up to `count` drafts (into `out`) from the longest match of at least `min_match` tokens, and its length.
    pub fn propose(x: *SuffixIndex, count: usize, min_match: i64, out: *std.ArrayList(u32)) !i64 {
        out.clearRetainingCapacity();
        const m = try x.match();
        if (m.end < 0 or m.len < min_match or count == 0) return m.len;
        const t = x.tokens.items;
        const end: usize = @intCast(m.end);
        for (0..count) |i| {
            const j = end + i;
            const d = if (j < t.len) t[j] else out.items[j - t.len]; // past the end the copy reads its own output
            if (d >= vbase) break;
            try out.append(x.gpa, d);
        }
        return m.len;
    }

    /// In the highest matched band (>= min_match), prefer continuation up to `want`, then length, then recency.
    pub fn matchRanked(x: *SuffixIndex, want: usize, min_match: i64) !Match {
        const t = x.tokens.items;
        const L = t.len;
        if (L <= x.n) return .{ .len = 0, .end = -1 };
        try x.index();
        const ends = x.ends.get(x.key(L)) orelse return .{ .len = 0, .end = -1 };
        const reach = @max(extend_to, x.n);
        var best: Match = .{ .len = 0, .end = -1 };
        var best_band: usize = 0;
        var best_avail: usize = 0;
        const from = ends.items.len -| candidates;
        var i = ends.items.len;
        while (i > from) {
            i -= 1;
            const end: usize = ends.items[i];
            var length: usize = x.n;
            const limit = @min(reach, end);
            while (length < limit and t[end - 1 - length] == t[L - 1 - length]) length += 1;
            const len: i64 = @intCast(length);
            if (len < min_match) {
                if (best.len < min_match and len > best.len) best = .{ .len = len, .end = @intCast(end) };
                continue;
            }
            const b = bandOf(len);
            const cap = @min(want, (L -| length) -| end);
            var avail: usize = 0;
            while (avail < cap and t[end + avail] < vbase) avail += 1;
            if (avail == 0) continue;
            const take = best.len < min_match or b > best_band or
                (b == best_band and (avail > best_avail or (avail == best_avail and len > best.len)));
            if (take) {
                best = .{ .len = len, .end = @intCast(end) };
                best_band = b;
                best_avail = avail;
            }
        }
        return best;
    }

    /// Up to `count` non-overlapping drafts from `matchRanked`, stopping before the suffix tail or any image row.
    pub fn proposeRanked(x: *SuffixIndex, count: usize, min_match: i64, out: *std.ArrayList(u32)) !i64 {
        out.clearRetainingCapacity();
        const m = try x.matchRanked(count, min_match);
        if (m.end < 0 or m.len < min_match or count == 0) return m.len;
        const t = x.tokens.items;
        const end: usize = @intCast(m.end);
        const tail = t.len -| @as(usize, @intCast(m.len));
        const limit = @min(count, tail -| end);
        for (t[end .. end + limit]) |d| {
            if (d >= vbase) break;
            try out.append(x.gpa, d);
        }
        return m.len;
    }

    /// Longest suffix match up to `extend_limit` plus runner-up next-token agreement for Hybrid Spark pricing.
    pub fn matchWithFeatures(x: *SuffixIndex, extend_limit: usize) !FeatureMatch {
        const t = x.tokens.items;
        const L = t.len;
        if (L <= x.n) return .{ .len = 0, .end = -1, .runner_up_agree = false, .copy_len_m = 0 };
        try x.index();
        const ends = x.ends.get(x.key(L)) orelse return .{ .len = 0, .end = -1, .runner_up_agree = false, .copy_len_m = 0 };
        const reach = @max(extend_limit, x.n);
        var best_len: usize = 0;
        var best_end: i64 = -1;
        var runner_len: usize = 0;
        var runner_end: i64 = -1;
        const from = ends.items.len -| candidates;
        var i = ends.items.len;
        while (i > from) {
            i -= 1;
            const end: usize = ends.items[i];
            var length: usize = x.n;
            const limit = @min(reach, end);
            while (length < limit and t[end - 1 - length] == t[L - 1 - length]) length += 1;
            if (length > best_len) {
                runner_len = best_len;
                runner_end = best_end;
                best_len = length;
                best_end = @intCast(end);
            } else if (length > runner_len) {
                runner_len = length;
                runner_end = @intCast(end);
            }
            if (best_len >= reach and runner_len >= reach) break;
        }
        if (best_end < 0) return .{ .len = 0, .end = -1, .runner_up_agree = false, .copy_len_m = 0 };
        const agree = if (runner_end < 0) true else blk: {
            const be: usize = @intCast(best_end);
            const re: usize = @intCast(runner_end);
            break :blk be < L and re < L and t[be] == t[re];
        };
        return .{ .len = @intCast(best_len), .end = best_end, .runner_up_agree = agree, .copy_len_m = @min(best_len, reach) };
    }

    /// Up to `count` drafts from `matchWithFeatures`, stopping cleanly before any `>= vbase` sentinel or image row.
    pub fn proposeWithFeatures(x: *SuffixIndex, count: usize, min_match: i64, extend_limit: usize, out: *std.ArrayList(u32)) !FeatureMatch {
        out.clearRetainingCapacity();
        const m = try x.matchWithFeatures(extend_limit);
        if (m.end < 0 or m.len < min_match or count == 0) return m;
        const t = x.tokens.items;
        const end: usize = @intCast(m.end);
        for (0..count) |i| {
            const j = end + i;
            const d = if (j < t.len) t[j] else out.items[j - t.len];
            if (d >= vbase) break;
            try out.append(x.gpa, d);
        }
        return m;
    }
};

pub const Kind = enum { serial, dspark, lookup };

/// One request's drafting state (the lookup part).
pub const Request = struct {
    index: SuffixIndex,
    json: lanes.json_copy.JsonCopy,
    codec: ?lanes.proposer.TextCodec = null,
    prompt_len: usize,
    last_json: bool = false,
    cursor: ?struct { end: usize, history_len: usize } = null,
    acc: [bands.len]f64 = @splat(0.0),
    tri: [bands.len]f64 = @splat(0.0),
    skipped: [bands.len]u32 = @splat(0),
    alt: [alt_window][2]f64 = undefined, // (tokens, ms), oldest first from `alt_head`
    alt_len: usize = 0,
    alt_head: usize = 0,
    doubled: bool = false,
    kind: Kind = .serial,
    band: usize = 0,
    out: std.ArrayList(u32) = .empty,

    pub fn deinit(r: *Request) void {
        r.json.deinit();
        r.index.deinit();
        r.out.deinit(r.index.gpa);
    }

    fn pushAlt(r: *Request, tokens: f64, ms: f64) void {
        r.alt[(r.alt_head + r.alt_len) % alt_window] = .{ tokens, ms };
        if (r.alt_len < alt_window) r.alt_len += 1 else r.alt_head = (r.alt_head + 1) % alt_window;
    }
};

/// The batcher's lookup decisions: `start`, `window`, `observe`.
pub const Planner = struct {
    set: Settings,
    costs: *const costs_mod.Costs,
    dspark: bool,
    n: usize,

    pub fn init(set: Settings, costs: *const costs_mod.Costs, dspark: bool) Planner {
        return .{ .set = set, .costs = costs, .dspark = dspark, .n = @intCast(@max(1, @min(3, set.min_match))) };
    }

    pub fn start(p: *const Planner, gpa: Allocator, prompt: []const u32) !Request {
        var r: Request = .{
            .index = SuffixIndex.init(gpa, p.n),
            .prompt_len = prompt.len,
            .json = .{ .gpa = gpa, .prompt_limit = 65536, .position_limit = 256 },
        };
        errdefer r.deinit();
        if (p.set.lookup) try r.index.extend(prompt);
        return r;
    }

    fn jsonOffer(p: *const Planner, r: *Request, count: usize, raw_length: i64) !?i64 {
        const codec = r.codec orelse return null;
        const history = r.index.tokens.items;
        if (!r.json.built) {
            if (!r.json.checkCue(codec, history, &.{}, r.prompt_len)) return null;
            r.json.build(codec, history[0..r.prompt_len], p.n);
        }
        // A saturated match keeps its maximum score while committed tokens agree within one source segment.
        var match: lanes.json_copy.Match = .{};
        if (r.cursor) |cursor| {
            const added = history[cursor.history_len..];
            if (r.json.silent_for == 0 and added.len <= extend_to and
                std.mem.eql(u32, added, r.json.continuation(cursor.end, added.len)))
                match = .{ .len = extend_to, .end = cursor.end + added.len };
        }
        if (match.len == 0 or r.json.continuation(match.end, 1).len == 0)
            match = r.json.match(history, &.{}, p.n, p.set.min_match, extend_to);
        r.cursor = if (match.len == extend_to) .{ .end = match.end, .history_len = history.len } else null;
        if (match.len == 0 or match.len < p.set.min_match or (r.out.items.len > 0 and match.len <= raw_length)) return null;
        var tokens = r.json.continuation(match.end, count);
        for (tokens, 0..) |id, i| if (id >= vbase) {
            tokens = tokens[0..i];
            break;
        };
        if (tokens.len == 0) return null;
        try r.out.replaceRange(r.index.gpa, 0, r.out.items.len, tokens);
        return match.len;
    }

    pub fn pOf(r: *const Request, b: usize) f64 {
        return (r.acc[b] + bands[b].prior * prior_weight) / (r.tri[b] + prior_weight);
    }

    /// Expected accepted drafts of a non-lookup round from the trailing alt window (1.0 for DSpark before any).
    pub fn altYield(p: *const Planner, r: *const Request) f64 {
        if (r.alt_len > 0) {
            var drafts: f64 = 0.0;
            for (0..r.alt_len) |i| drafts += @max(0.0, r.alt[(r.alt_head + i) % alt_window][0] - 1.0);
            return drafts / @as(f64, @floatFromInt(r.alt_len));
        }
        return if (p.dspark) 1.0 else 0.0;
    }

    /// Tokens a modelled ms of recent non-lookup rounds (before any: a one-draft DSpark round, or a serial step).
    pub fn altRate(p: *const Planner, r: *const Request) f64 {
        if (r.alt_len > 0) {
            var tokens: f64 = 0.0;
            var ms: joint.PySum = .{};
            for (0..r.alt_len) |i| {
                const x = r.alt[(r.alt_head + i) % alt_window];
                tokens += x[0];
                ms.add(x[1]);
            }
            return tokens / ms.total();
        }
        const c = p.costs;
        return if (p.dspark) 2.0 / (c.windowMs(2) + c.draft) else 1.0 / c.windowMs(1);
    }

    /// This round's lookup drafts (empty: none); `left`: tokens still allowed; `eos`: cut at the first end token.
    pub fn window(p: *const Planner, r: *Request, left: i64, drafts: bool, eos: []const u32) ![]const u32 {
        const room: i64 = @max(0, left - 1);
        r.kind = .serial;
        r.last_json = false;
        r.out.clearRetainingCapacity();
        if (!drafts or room <= 0) return &.{};
        if (p.set.lookup) {
            const cap: usize = @intCast(@min(p.set.max_rows - 1, room));
            const count: usize = if (p.set.copy_drafter and !r.doubled) @min(cap, initial_offer) else cap;
            var length = if (p.set.copy_drafter)
                try r.index.proposeRanked(count, p.set.min_match, &r.out)
            else
                try r.index.propose(count, p.set.min_match, &r.out);
            // Escapes split raw matches below the eight-token price band, where a longer shadow match can pay.
            if (p.set.copy_drafter and (r.out.items.len == 0 or length < bands[1].least)) {
                if (try p.jsonOffer(r, count, length)) |matched| {
                    length = matched;
                    r.last_json = true;
                }
            }
            var ds = r.out.items;
            for (ds, 0..) |d, i| if (std.mem.indexOfScalar(u32, eos, d) != null) {
                ds = ds[0..i];
                break;
            };
            if (ds.len > 0) {
                const b = bandOf(length);
                var qs: [max_rows]f64 = undefined;
                const q = @min(pOf(r, b), 0.995);
                const probe = if (p.set.copy_drafter)
                    b >= 1 and r.skipped[b] + 1 >= copy_probe_every
                else
                    bands[b].least >= probe_match and r.skipped[b] + 1 >= probe_every;
                const q_eff = if (p.set.copy_drafter and b >= 1 and (q >= bands[1].prior or probe))
                    @min(copy_span_base + copy_span_slope * @max(q, bands[b].prior), 0.995)
                else
                    q;
                for (qs[0..ds.len]) |*x| x.* = q_eff;
                const rate = p.altRate(r);
                const best = depth.bestK(qs[0..ds.len], p.costs.verify, rate, 1);
                const copy_yield = best.surplus + rate * p.costs.verify[best.k] - 1.0;
                const yield_ok = !p.set.copy_drafter or (copy_yield >= p.altYield(r));
                var go = best.k > 0 and best.surplus > 0.0 and yield_ok;
                if (!go) {
                    r.skipped[b] += 1;
                    go = best.k > 0 and probe and yield_ok;
                }
                if (go) {
                    r.skipped[b] = 0;
                    r.kind = .lookup;
                    r.band = b;
                    return ds[0..best.k];
                }
                r.doubled = false;
            }
        }
        if (p.dspark) r.kind = .dspark;
        return &.{};
    }

    /// After the round: `rows` the window's rows, `kept` its drafts kept, `emitted` the tokens it added.
    pub fn observe(p: *const Planner, r: *Request, rows: usize, kept: usize, emitted: []const u32) !void {
        const drafts = rows -| 1;
        const k: f64 = @floatFromInt(kept);
        if (r.kind == .lookup) {
            if (r.last_json) r.json.observe(@intCast(drafts), @intCast(kept), 4, 16);
            r.last_json = false;
            const b = r.band;
            r.acc[b] = r.acc[b] * decay + k;
            r.tri[b] = r.tri[b] * decay + k + @as(f64, if (kept < drafts) 1.0 else 0.0);
            r.doubled = p.set.copy_drafter and drafts > 0 and kept >= drafts;
        } else {
            r.doubled = false;
            const ms = p.costs.windowMs(@intCast(rows)) + (if (r.kind == .dspark) p.costs.draft else 0.0);
            r.pushAlt(k + 1.0, ms);
        }
        if (p.set.lookup) try r.index.extend(emitted);
    }
};

/// The planner as a stream's lanes proposer (`priced`): one decision per history length, `round` feeds outcomes back.
pub const Proposer = struct {
    planner: *const Planner,
    req: Request,
    eos: []const u32,
    /// the history length the planner's index holds (grows by committed tokens)
    synced: usize,
    /// the round's ask (history length, room) and its drafts: a second ask reads them back
    asked: ?struct { len: usize, max_draft: i64 } = null,
    kept_k: usize = 0,

    pub fn init(planner: *const Planner, gpa: Allocator, prompt: []const u32, eos: []const u32) !Proposer {
        return .{ .planner = planner, .req = try planner.start(gpa, prompt), .eos = eos, .synced = prompt.len };
    }

    pub fn deinit(x: *Proposer) void {
        x.req.deinit();
    }

    pub fn proposer(x: *Proposer) lanes.proposer.Proposer {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: lanes.proposer.Proposer.VTable = .{ .propose = propose, .last_match = lastMatch, .priced = true, .round = round };

    fn self(p: *anyopaque) *Proposer {
        return @ptrCast(@alignCast(p));
    }

    pub fn setCodec(proposal: lanes.proposer.Proposer, codec: lanes.proposer.TextCodec) void {
        self(proposal.ptr).req.codec = codec;
    }

    fn propose(p: *anyopaque, context: []const u32, max_draft: i64) anyerror![]const u32 {
        const x = self(p);
        if (x.asked) |a| if (a.len == context.len and a.max_draft == max_draft) return x.req.out.items[0..x.kept_k];
        // the history's new tokens (the reply so far) into the index
        if (context.len > x.synced and x.planner.set.lookup) try x.req.index.extend(context[x.synced..]);
        x.synced = @max(x.synced, context.len);
        const ds = try x.planner.window(&x.req, max_draft + 1, true, x.eos);
        x.kept_k = ds.len; // the drafts are a prefix of req.out
        x.asked = .{ .len = context.len, .max_draft = max_draft };
        return ds;
    }

    fn lastMatch(_: *anyopaque) i64 {
        return 0;
    }

    fn round(p: *anyopaque, rows: u32, kept: u32) void {
        const x = self(p);
        if (x.asked == null) x.req.kind = .serial; // not asked this round: a stream that does not draft
        x.asked = null;
        // no tokens: the index takes the committed ones from the context at the next propose (the same tokens)
        x.planner.observe(&x.req, rows, kept, &.{}) catch unreachable;
    }
};

test "lookup plan: a repeated span is drafted when its band pays, priced against the request's own rate" {
    const gpa = std.testing.allocator;
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    const pl = Planner.init(.{ .plan = true }, &c, true);
    const span = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29 };
    var prompt: std.ArrayList(u32) = .empty;
    defer prompt.deinit(gpa);
    try prompt.appendSlice(gpa, &span);
    try prompt.appendSlice(gpa, &.{ 1, 2 });
    try prompt.appendSlice(gpa, span[0..12]); // a 12-token match: band 1 (p 0.7)
    var r = try pl.start(gpa, prompt.items);
    defer r.deinit();
    const ds = try pl.window(&r, 100, true, &.{});
    try std.testing.expect(r.kind == .lookup and ds.len > 0 and ds[0] == 22);
    // no match: DSpark
    var r2 = try pl.start(gpa, &.{ 1, 2, 3, 4, 5 });
    defer r2.deinit();
    try std.testing.expectEqual(@as(usize, 0), (try pl.window(&r2, 100, true, &.{})).len);
    try std.testing.expect(r2.kind == .dspark);
}

test {
    _ = @import("json_lookup_test.zig");
}
