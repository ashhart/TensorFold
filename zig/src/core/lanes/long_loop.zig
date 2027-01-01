//! Long reasoning loops: a passage repeated verbatim, found from where each `gram`-token run of the reasoning ended.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Tokens a run is hashed over; the shortest period looked for (shorter ones are stream.zig's short cycles).
pub const gram = 32;
pub const min_period = 9;
/// The repeat that fires: a whole period, and at least this many tokens, each equal to the one a period before.
pub const min_repeat = 1024;
pub const loop_max_period: usize = 8;
pub const loop_min_run: usize = 256;
pub const loop_warm_in: usize = 64;
/// Answer-phase loop thresholds: avoid normal code boilerplate while terminating runaway repetition cycles cleanly.
pub const answer_short_min_run: usize = 512;
pub const answer_warm_in: usize = 64;
pub const answer_long_min_repeat: usize = 1024;

fn strictThinkLoop() bool {
    return @import("sys").environment.read(bool, "TF_LOOP_GUARD_STRICT", false) catch false;
}
/// Return the shortest exact cycle at the end of a combined token prefix with configurable run/warm-in thresholds.
fn shortCycleWith(head: []const u32, tail: []const u32, n: usize, min_run: usize, warm_in: usize) ?u32 {
    if (n < min_run + 1) return null;
    for (1..loop_max_period + 1) |period| {
        if (n < min_run + period) break;
        if (n - min_run - period < warm_in) break;
        var matches = true;
        for (1..min_run + 1) |k| {
            const right = n - k;
            const left = right - period;
            const right_token = if (right < head.len) head[right] else tail[right - head.len];
            const left_token = if (left < head.len) head[left] else tail[left - head.len];
            if (right_token != left_token) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

/// Strict thinking-phase cycle detector (TF_LOOP_GUARD_STRICT=1) for periods 1..32.
pub fn strictThinkShortCycle(head: []const u32, tail: []const u32, n: usize) ?u32 {
    const min_warm: usize = 32;
    if (n < min_warm + 25) return null;
    for (1..33) |period| {
        const need: usize = if (period <= 12) @max(@as(usize, 24), 3 * period) else @max(@as(usize, 36), 2 * period);
        if (n < need + period) continue;
        if (n - need - period < min_warm) continue;
        var matches = true;
        for (1..need + 1) |k| {
            const right = n - k;
            const left = right - period;
            const right_token = if (right < head.len) head[right] else tail[right - head.len];
            const left_token = if (left < head.len) head[left] else tail[left - head.len];
            if (right_token != left_token) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

/// Strict answer-phase short-cycle detector (TF_LOOP_GUARD_STRICT=1) for periods 1..16.
pub fn strictAnswerShortCycle(head: []const u32, tail: []const u32, n: usize) ?u32 {
    const min_warm: usize = 32;
    if (n < min_warm + 65) return null;
    for (1..17) |period| {
        const need: usize = @max(@as(usize, 64), 6 * period);
        if (n < need + period) continue;
        if (n - need - period < min_warm) continue;
        var matches = true;
        for (1..need + 1) |k| {
            const right = n - k;
            const left = right - period;
            const right_token = if (right < head.len) head[right] else tail[right - head.len];
            const left_token = if (left < head.len) head[left] else tail[left - head.len];
            if (right_token != left_token) {
                matches = false;
                break;
            }
        }
        if (matches) return @intCast(period);
    }
    return null;
}

/// Return the shortest exact cycle at the end of a combined token prefix (thinking phase).
pub fn shortCycleAt(head: []const u32, tail: []const u32, n: usize) ?u32 {
    if (strictThinkLoop()) return strictThinkShortCycle(head, tail, n);
    return shortCycleWith(head, tail, n, loop_min_run, loop_warm_in);
}

/// Return the shortest exact cycle at the end of an answer-phase token prefix.
pub fn answerShortCycleAt(head: []const u32, tail: []const u32, n: usize) ?u32 {
    if (strictThinkLoop()) return strictAnswerShortCycle(head, tail, n);
    return shortCycleWith(head, tail, n, answer_short_min_run, answer_warm_in);
}

/// Whether the token at emitted index `pos` leaves the header a thought opens with: the reply is an answer.
pub fn prefixMiss(prefix: []const u32, pos: usize, token: u32) bool {
    return pos < prefix.len and token != prefix[pos];
}

/// A constrained answer can require a repeated literal. Its grammar owns completion.
pub fn guardAnswer(s: anytype) bool {
    return s.grammar == null and s.answer_loop_period == null and s.force.items.len == 0;
}

/// Return the first token index in a candidate batch that would fire the thinking or answer loop guard.
pub fn loopCut(s: anytype, tokens: []const u32) ?usize {
    if (!s.loop_guard) return null;
    const emitted = s.emitted();
    var think_open = s.think_open;
    var answer_from = s.answer_from;
    for (tokens, 0..) |token, i| {
        const em_len = emitted.len + i + 1;
        if (@as(i64, token) == s.think_end) {
            think_open = false;
            if (answer_from == null) answer_from = em_len;
            continue;
        }
        if (prefixMiss(s.think_prefix, em_len - 1, token)) {
            think_open = false;
            if (answer_from == null) answer_from = 0;
        }
        if (think_open) {
            if (s.think_end >= 0 and s.loop_period == null) {
                if (shortCycleAt(emitted, tokens, em_len) != null or s.long_loop.cycleAt(emitted, tokens, em_len) != null) return i;
            }
        } else if (guardAnswer(s)) {
            const ans_start: usize = answer_from orelse 0;
            if (em_len > ans_start) {
                const ans_n = em_len - ans_start;
                const ans_head = if (emitted.len >= ans_start) emitted[ans_start..] else &.{};
                const tail_off = if (ans_start > emitted.len) ans_start - emitted.len else 0;
                const ans_tail = tokens[tail_off..];
                const long_hit = if (ans_start <= emitted.len) s.answer_long_loop.cycleAtMin(ans_head, ans_tail, ans_n, answer_long_min_repeat) else null;
                if (answerShortCycleAt(ans_head, ans_tail, ans_n) != null or long_hit != null) return i;
            }
        }
    }
    return null;
}

/// Reserve force and loop indices for `tokens` before publishing, preserving commit atomicity.
pub fn reserveBatch(s: anytype, gpa: Allocator, tokens: []const u32) !void {
    if (!s.loop_guard) return;
    var sim_think = s.think_open;
    var sim_ans_from = s.answer_from;
    var max_think_len: usize = 0;
    var max_ans_len: usize = 0;
    for (tokens, 0..) |t, i| {
        const em_len = s.emitted().len + i + 1;
        if (@as(i64, t) == s.think_end) {
            sim_think = false;
            if (sim_ans_from == null) sim_ans_from = em_len;
            continue;
        }
        if (prefixMiss(s.think_prefix, em_len - 1, t)) {
            sim_think = false;
            if (sim_ans_from == null) sim_ans_from = 0;
        }
        if (sim_think) {
            if (s.think_end >= 0 and s.loop_period == null) max_think_len = em_len;
        } else if (guardAnswer(s)) {
            const ans_start = sim_ans_from orelse 0;
            if (em_len > ans_start) max_ans_len = @max(max_ans_len, em_len - ans_start);
        }
    }
    if (s.think_open) try s.force.ensureTotalCapacity(gpa, s.think_close.len);
    if (max_think_len > 0) try s.long_loop.reserve(gpa, max_think_len);
    if (max_ans_len > 0) try s.answer_long_loop.reserve(gpa, max_ans_len);
}

/// Return the detected period at the end of committed thinking tokens, or null.
pub fn detectLoop(emitted: []const u32) ?u32 {
    return shortCycleAt(emitted, &.{}, emitted.len);
}

/// Return the detected period at the end of committed answer-phase tokens, or null.
pub fn detectAnswerLoop(answer_emitted: []const u32) ?u32 {
    return answerShortCycleAt(answer_emitted, &.{}, answer_emitted.len);
}

/// Each indexed run's end (an emitted() position) chained to the previous end with the same hash.
pub const Index = struct {
    last: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    prev: std.ArrayList(u32) = .empty, // prev[n]: the previous end with run n's hash (0: none)
    upto: usize = 0, // positions indexed so far: run ends in [gram, upto]

    pub fn deinit(x: *Index, gpa: Allocator) void {
        x.last.deinit(gpa);
        x.prev.deinit(gpa);
    }

    pub fn reset(x: *Index) void {
        x.last.clearRetainingCapacity();
        x.prev.clearRetainingCapacity();
        x.upto = 0;
    }

    /// Reserve every possible new run before publishing tokens or changing the index's logical state.
    pub fn reserve(x: *Index, gpa: Allocator, upto: usize) !void {
        if (upto <= x.upto) return;
        try x.prev.ensureTotalCapacity(gpa, upto);
        const first = @max(x.upto, gram - 1);
        if (upto > first) try x.last.ensureUnusedCapacity(gpa, @intCast(upto - first));
    }

    /// Index every run end up to `tokens.len` (tokens: emitted(), committed only).
    pub fn add(x: *Index, gpa: Allocator, tokens: []const u32) !void {
        try x.reserve(gpa, tokens.len);
        x.addAssumeCapacity(tokens);
    }

    /// Commit runs after reserve succeeded, without an allocation that could fail after token publication.
    pub fn addAssumeCapacity(x: *Index, tokens: []const u32) void {
        while (x.upto < tokens.len) {
            x.upto += 1;
            x.prev.appendAssumeCapacity(0);
            if (x.upto < gram) continue;
            const got = x.last.getOrPutAssumeCapacity(hash(tokens, &.{}, x.upto));
            x.prev.items[x.upto - 1] = if (got.found_existing) got.value_ptr.* else 0;
            got.value_ptr.* = @intCast(x.upto);
        }
    }

    /// The period back to the run's latest end `min_period`+ back, if max(period, min_repeat) tokens repeat it.
    pub fn cycleAt(x: *const Index, head: []const u32, tail: []const u32, n: usize) ?u32 {
        return x.cycleAtMin(head, tail, n, if (strictThinkLoop()) 36 else min_repeat);
    }

    /// Same as cycleAt with an explicit minimum repeated-token threshold `min_rep`.
    pub fn cycleAtMin(x: *const Index, head: []const u32, tail: []const u32, n: usize, min_rep: usize) ?u32 {
        if (n < gram + min_period) return null;
        const target = hash(head, tail, n);
        var q: usize = 0;
        const limit = n - min_period;
        if (limit > head.len) {
            var cand = limit;
            while (cand > head.len and cand >= gram) : (cand -= 1) {
                if (hash(head, tail, cand) == target) {
                    q = cand;
                    break;
                }
            }
        }
        if (q == 0) {
            var old: u32 = x.last.get(target) orelse return null;
            while (old > 0 and @as(usize, old) + min_period > n) old = x.prev.items[old - 1];
            q = old;
        }
        if (q == 0) return null;
        const p = n - q;
        const need = @max(p, min_rep);
        if (n < need + p) return null;
        for (1..need + 1) |k| if (at(head, tail, n - k) != at(head, tail, n - k - p)) return null;
        return @intCast(p);
    }
};

fn at(head: []const u32, tail: []const u32, i: usize) u32 {
    return if (i < head.len) head[i] else tail[i - head.len];
}

/// The run of `gram` tokens ending at position n.
fn hash(head: []const u32, tail: []const u32, n: usize) u64 {
    var h = std.hash.Wyhash.init(0x6c6f6f70);
    for (n - gram..n) |i| h.update(std.mem.asBytes(&at(head, tail, i)));
    return h.final();
}

/// Where the cycle fires in `prefix` unrelated tokens then a `period`-token passage repeated, `step` tokens a round.
fn fireAt(gpa: Allocator, prefix: usize, period: usize, total: usize, step: usize) !?usize {
    var prng = std.Random.DefaultPrng.init(period);
    const r = prng.random();
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (0..prefix) |_| try tokens.append(gpa, r.int(u32));
    var passage: std.ArrayList(u32) = .empty;
    defer passage.deinit(gpa);
    for (0..period) |_| try passage.append(gpa, r.int(u32));
    while (tokens.items.len < total) try tokens.append(gpa, passage.items[(tokens.items.len - prefix) % period]);
    var x: Index = .{};
    defer x.deinit(gpa);
    var done: usize = 0;
    while (done < total) {
        const w = @min(step, total - done);
        const head = tokens.items[0..done];
        for (0..w) |i| if (x.cycleAt(head, tokens.items[done..][0..w], done + i + 1)) |p| {
            try std.testing.expectEqual(@as(u32, @intCast(period)), p);
            return done + i + 1;
        };
        done += w;
        try x.add(gpa, tokens.items[0..done]);
    }
    return null;
}

test "a repeated passage fires once a whole period and 1,024 tokens repeat, at the same token in windows" {
    const gpa = std.testing.allocator;
    // 4,500-token passage: fires when its second copy completes
    try std.testing.expectEqual(@as(?usize, 3000 + 2 * 4500), try fireAt(gpa, 3000, 4500, 20000, 1));
    try std.testing.expectEqual(@as(?usize, 3000 + 2 * 4500), try fireAt(gpa, 3000, 4500, 20000, 6));
    // 100-token passage: 1,024 repeated tokens past its first copy
    try std.testing.expectEqual(@as(?usize, 500 + 100 + 1024), try fireAt(gpa, 500, 100, 5000, 1));
    try std.testing.expectEqual(@as(?usize, 500 + 100 + 1024), try fireAt(gpa, 500, 100, 5000, 6));
    // period smaller than the batch window: intra-batch run ends must match 1-token indexing
    try std.testing.expectEqual(@as(?usize, 500 + 10 + 1024), try fireAt(gpa, 500, 10, 3000, 1));
    try std.testing.expectEqual(@as(?usize, 500 + 10 + 1024), try fireAt(gpa, 500, 10, 3000, 16));
    try std.testing.expectEqual(@as(?usize, 500 + 33 + 1024), try fireAt(gpa, 500, 33, 3000, 1));
    try std.testing.expectEqual(@as(?usize, 500 + 33 + 1024), try fireAt(gpa, 500, 33, 3000, 64));
}

test "no long cycle in text that does not repeat, or that repeats less than the rule asks" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(?usize, null), try fireAt(gpa, 20000, 1, 20000, 1));
    // a 3,000-token passage written twice but cut 1 token short of its second copy
    try std.testing.expectEqual(@as(?usize, null), try fireAt(gpa, 100, 3000, 100 + 2 * 3000 - 1, 6));
}

test "TF_LOOP_GUARD_STRICT env parsing and strict think/answer cycle detectors" {
    const gpa = std.testing.allocator;
    const env = @import("sys").environment;
    try std.testing.expect(try env.value(bool, "TF_LOOP_GUARD_STRICT", "1", false));
    try std.testing.expect(try env.value(bool, "TF_LOOP_GUARD_STRICT", "true", false));
    try std.testing.expect(try env.value(bool, "TF_LOOP_GUARD_STRICT", "on", false));
    try std.testing.expect(!try env.value(bool, "TF_LOOP_GUARD_STRICT", "", false));
    try std.testing.expect(!try env.value(bool, "TF_LOOP_GUARD_STRICT", "0", false));
    try std.testing.expect(!try env.value(bool, "TF_LOOP_GUARD_STRICT", "false", false));
    try std.testing.expect(!try env.value(bool, "TF_LOOP_GUARD_STRICT", "off", false));

    // 1. Strict think short cycle: period=10 needs max(24, 3*10)=30 repeated tokens after 32 warm-in.
    {
        var buf: std.ArrayList(u32) = .empty;
        defer buf.deinit(gpa);
        for (0..32) |i| try buf.append(gpa, @intCast(5000 + i));
        for (0..40) |i| try buf.append(gpa, @intCast(100 + (i % 10)));
        // 32 warm + 10 base + 29 repeated = 71 -> not yet; 72 -> fires period 10.
        try std.testing.expectEqual(@as(?u32, null), strictThinkShortCycle(buf.items[0..60], buf.items[60..], 71));
        try std.testing.expectEqual(@as(?u32, 10), strictThinkShortCycle(buf.items[0..60], buf.items[60..], 72));
    }

    // 2. Strict think short cycle: period=20 (>12) needs max(36, 2*20)=40 repeated tokens after 32 warm-in.
    {
        var buf: std.ArrayList(u32) = .empty;
        defer buf.deinit(gpa);
        for (0..32) |i| try buf.append(gpa, @intCast(6000 + i));
        for (0..60) |i| try buf.append(gpa, @intCast(200 + (i % 20)));
        try std.testing.expectEqual(@as(?u32, null), strictThinkShortCycle(buf.items, &.{}, 32 + 20 + 39));
        try std.testing.expectEqual(@as(?u32, 20), strictThinkShortCycle(buf.items, &.{}, 32 + 20 + 40));
    }

    // 3. Strict answer short cycle catches runaway tag loops while sparing short HTML/code.
    {
        var buf: std.ArrayList(u32) = .empty;
        defer buf.deinit(gpa);
        for (0..32) |i| try buf.append(gpa, @intCast(7000 + i));
        for (0..80) |i| try buf.append(gpa, @intCast(300 + (i % 3)));
        // 32 warm + 3 base + 63 repeated = 98 -> spared; 99 (64 repeated) -> caught as period 3.
        try std.testing.expectEqual(@as(?u32, null), strictAnswerShortCycle(buf.items[0..70], buf.items[70..], 98));
        try std.testing.expectEqual(@as(?u32, 3), strictAnswerShortCycle(buf.items[0..70], buf.items[70..], 99));
    }

    // 4. Strict answer short cycle: period=12 needs max(64, 6*12)=72 repeated tokens.
    {
        var buf: std.ArrayList(u32) = .empty;
        defer buf.deinit(gpa);
        for (0..32) |i| try buf.append(gpa, @intCast(8000 + i));
        for (0..90) |i| try buf.append(gpa, @intCast(400 + (i % 12)));
        try std.testing.expectEqual(@as(?u32, null), strictAnswerShortCycle(buf.items, &.{}, 32 + 12 + 71));
        try std.testing.expectEqual(@as(?u32, 12), strictAnswerShortCycle(buf.items, &.{}, 32 + 12 + 72));
    }

    // 5. Strict long-cycle min_repeat=36 fires much earlier than default 1024.
    {
        var buf: std.ArrayList(u32) = .empty;
        defer buf.deinit(gpa);
        for (0..50) |i| try buf.append(gpa, @intCast(9000 + i));
        for (0..90) |i| try buf.append(gpa, @intCast(1000 + (i % 40)));
        var idx: Index = .{};
        defer idx.deinit(gpa);
        try idx.add(gpa, buf.items[0 .. 50 + 40]);
        // At 50 + 40 + 40 = 130 (max(p=40, min_rep=36) = 40 repeated tokens): fires!
        try std.testing.expectEqual(@as(?u32, 40), idx.cycleAtMin(buf.items[0..90], buf.items[90..], 130, 36));
        try std.testing.expectEqual(@as(?u32, null), idx.cycleAtMin(buf.items[0..90], buf.items[90..], 130, min_repeat));
    }
}
