//! The automaton against a plain scan, what a draft holds and costs, and replies equal to one-token decoding.
const std = @import("std");
const automaton = @import("automaton.zig");
const odds = @import("odds.zig");
const drafter = @import("drafter.zig");
const Automaton = automaton.Automaton;
const Drafter = drafter.Drafter;
const Match = automaton.Match;
const testing = std.testing;

/// The definition: the longest suffix of `query` with a copy in `text` ending by `last`, and the newest such end.
fn scan(text: []const u32, query: []const u32, last: usize, floor: u32) Match {
    var best: Match = .{};
    var end = last;
    while (end > 0) : (end -= 1) {
        var len: u32 = 0;
        while (len < @min(end, query.len) and text[end - 1 - len] == query[query.len - 1 - len]) len += 1;
        if (len >= floor and len > best.len) best = .{ .len = len, .end = @intCast(end) };
    }
    return best;
}

/// New tokens, copies and overlapping copies, so that texts repeat at every distance.
fn fill(random: std.Random, text: []u32, alphabet: u32) void {
    var i: usize = 0;
    while (i < text.len) {
        const new = i == 0 or random.uintLessThan(u32, 5) < 2;
        const distance = if (new) 0 else 1 + random.uintLessThan(usize, i);
        const run = @min(1 + random.uintLessThan(usize, 12), text.len - i);
        for (0..run) |_| {
            text[i] = if (new) random.uintLessThan(u32, alphabet) else text[i - distance];
            i += 1;
        }
    }
}

test "automaton: every prefix and every tail agree with a scan, within the proven sizes" {
    var prng = std.Random.DefaultPrng.init(4);
    const random = prng.random();
    const alphabets = [_]u32{ 1, 2, 3, 8 };
    var text: [44]u32 = undefined;
    for (0..160) |round| {
        const floor: u32 = @intCast(1 + round % 4);
        const alphabet = alphabets[round / 4 % alphabets.len];
        fill(random, &text, alphabet);
        var index = try Automaton.init(testing.allocator, text.len, floor);
        defer index.deinit();
        for (text, 1..) |token, len| {
            try index.append(token);
            try testing.expectEqual(scan(text[0..len], text[0..len], len - 1, floor), index.longest);
            var query: [text.len + 3]u32 = undefined;
            @memcpy(query[0..len], text[0..len]);
            const tail = query[len..][0 .. 1 + random.uintLessThan(usize, 3)];
            for (tail) |*t| t.* = random.uintLessThan(u32, alphabet + 1);
            const want = scan(text[0..len], query[0 .. len + tail.len], len, floor);
            try testing.expectEqual(want, index.longestAfter(tail));
        }
        var stored: usize = 0;
        for (index.edges) |edge| stored += @intFromBool(edge.state != automaton.none);
        try testing.expect(stored <= 2 * text.len - 4);
        try testing.expect(index.splits <= text.len - 2);
        try testing.expectEqualSlices(u32, &text, index.tokens());
    }
}

test "automaton: a long run, its break and the same again" {
    const size = 1500;
    var index = try Automaton.init(testing.allocator, 2 * size + 2, 1);
    defer index.deinit();
    for (0..size) |_| try index.append(7);
    try testing.expectEqual(Match{ .len = size - 1, .end = size - 1 }, index.longest);
    try testing.expectEqual(Match{ .len = size, .end = size }, index.longestAfter(&.{7}));
    try testing.expectEqual(Match{}, index.longestAfter(&.{8}));
    try index.append(8);
    try testing.expectEqual(Match{}, index.longest);
    for (0..size) |_| try index.append(7);
    try testing.expectEqual(Match{ .len = size, .end = size }, index.longest);
    try index.append(8);
    try testing.expectEqual(Match{ .len = size + 1, .end = size + 1 }, index.longest);
    try testing.expectError(error.Full, index.append(8));
}

test "automaton: bad sizes are refused, a full text stays as it was and a reset starts over" {
    const bad = [_][2]usize{
        .{ 0, 1 },
        .{ 8, 0 },
        .{ 8, automaton.max_floor + 1 },
        .{ automaton.max_tokens + 1, 1 },
    };
    for (bad) |b| {
        try testing.expectError(error.InvalidCapacity, Automaton.init(testing.allocator, b[0], @intCast(b[1])));
    }
    try testing.expectError(error.InvalidCapacity, Drafter.init(testing.allocator, .{ .tokens = 8, .drafts = 0 }));
    var index = try Automaton.init(testing.allocator, 4, 1);
    defer index.deinit();
    for (0..2) |_| {
        for ([_]u32{ 5, 6, 7, 6 }) |token| try index.append(token);
        try testing.expectError(error.Full, index.append(5));
        try testing.expectEqual(Match{ .len = 1, .end = 2 }, index.longest);
        try testing.expectEqual(@as(u32, 1), index.splits);
        try testing.expectEqualSlices(u32, &.{ 5, 6, 7, 6 }, index.tokens());
        index.reset();
        try testing.expectEqual(Match{}, index.longest);
    }
}

test "automaton: two tokens with one tag and one home slot are told apart" {
    var index = try Automaton.init(testing.allocator, 2, 1);
    defer index.deinit();
    for ([_]u32{ 99666, 247766 }) |token| {
        try index.append(token);
        try testing.expectEqual(Match{}, index.longest);
    }
    var same: usize = 0;
    for (index.grams) |gram| same += @intFromBool(gram.state != automaton.none and gram.tag == index.grams[3].tag);
    try testing.expectEqual(@as(usize, 2), same);
}

fn expectDraft(prompt: []const u32, tail: []const u32, want: []const u32) !void {
    var d = try Drafter.init(testing.allocator, .{ .tokens = 64 });
    defer d.deinit();
    try d.feed(prompt);
    try testing.expectEqualSlices(u32, want, d.propose(tail, want.len, 1));
}

test "drafter: longer beats newer, newer beats older, and a run reads on in its own draft" {
    try expectDraft(&.{ 1, 2, 3, 40, 41, 2, 3, 50, 1, 2, 3 }, &.{}, &.{ 40, 41 });
    try expectDraft(&.{ 1, 2, 3, 40, 2, 3, 50, 2, 3, 60, 7, 2, 3 }, &.{}, &.{ 60, 7 });
    try expectDraft(&.{ 5, 8, 8, 8 }, &.{}, &.{ 8, 8, 8, 8, 8, 8 });
    try expectDraft(&.{ 1, 2, 3, 4, 5, 6 }, &.{ 9, 2, 3 }, &.{ 4, 5, 6, 9, 2 });
    try expectDraft(&.{ 4, 2, 3 }, &.{ 9, 2, 3 }, &.{ 9, 2, 3, 9, 2 });
}

test "drafter: a row is drafted only while it is likelier kept than its price" {
    var d = try Drafter.init(testing.allocator, .{ .tokens = 1024, .drafts = 16 });
    defer d.deinit();
    try d.feed(&.{ 10, 11, 12, 13, 14, 15, 16, 17, 10 });
    try testing.expectEqualSlices(u32, &.{ 11, 12 }, d.propose(&.{}, 16, odds.one / 10));
    try testing.expectEqualSlices(u32, &.{ 11, 12, 13, 14 }, d.propose(&.{}, 16, odds.one / 20));
    try testing.expectEqualSlices(u32, &.{11}, d.propose(&.{}, 1, 1));
    try testing.expectEqual(@as(usize, 0), d.propose(&.{}, 16, odds.one / 2).len);
    try testing.expectEqual(@as(usize, 0), d.propose(&.{}, 0, 1).len);
    // a reply that keeps coming near old text without copying it: drafts stop by themselves
    var prng = std.Random.DefaultPrng.init(9);
    var early: usize = 0;
    var late: usize = 0;
    for (0..400) |i| {
        const rows = d.propose(&.{}, 16, drafter.default_price).len;
        if (i < 100) early += rows;
        if (i >= 300) late += rows;
        try d.commit(&.{prng.random().uintLessThan(u32, 24)});
    }
    try testing.expect(early > 0 and late * 4 < early);
    // and a real copy brings them back
    try d.commit(d.index.tokens()[100..120]);
    try testing.expectEqualSlices(u32, d.index.tokens()[120..136], d.propose(&.{}, 16, drafter.default_price));
}

const sites = 24;
const site_tokens = 10;
const name = [_]u32{900};
const new_name = [_]u32{ 901, 902 };
/// The last site uses this instead of the name.
const other_name = [_]u32{903};

/// One use of a name: five tokens of its own, a shared token, the name, a shared token, two of its own.
fn use(out: []u32, site: u32, middle: []const u32) []const u32 {
    const own = 20 * site + 11;
    @memcpy(out[0..6], &[_]u32{ own, own + 1, own + 2, own + 3, own + 4, 7 });
    @memcpy(out[6..][0..middle.len], middle);
    @memcpy(out[6 + middle.len ..][0..3], &[_]u32{ 8, own + 5, own + 6 });
    return out[0 .. 9 + middle.len];
}

fn openSites() !Drafter {
    var d = try Drafter.init(testing.allocator, .{ .tokens = 600, .drafts = 16 });
    errdefer d.deinit();
    var prompt: [sites * site_tokens]u32 = undefined;
    for (0..sites) |site| {
        _ = use(prompt[site * site_tokens ..], @intCast(site), if (site == sites - 1) &other_name else &name);
    }
    try d.feed(&prompt);
    return d;
}

test "drafter: one draft holds the source, the edit made before and the source again" {
    const middles = [_][]const u32{ &new_name, &.{}, &.{ 950, 900 } };
    for (middles) |middle| {
        var d = try openSites();
        defer d.deinit();
        var out: [16]u32 = undefined;
        try d.commit(use(&out, 0, middle));
        var want: [32]u32 = undefined;
        const first = use(&want, 1, middle);
        _ = use(want[first.len..], 2, middle);
        try testing.expectEqualSlices(u32, want[0..16], d.propose(&.{}, 16, 1));
        // an edit made once is a guess, and it is priced as one
        try testing.expectEqualSlices(u32, want[0..6], d.propose(&.{}, 16, odds.one / 10));
    }
}

test "drafter: the place being copied beats a longer match that keeps missing, and is given up when it is gone" {
    var d = try openSites();
    defer d.deinit();
    var out: [16]u32 = undefined;
    var at_first: [16]u32 = undefined;
    _ = use(&at_first, 0, &new_name);
    for (0..sites - 1) |site| {
        const reply = use(&out, @intCast(site), &new_name);
        try d.commit(reply[0..9]);
        // only the token after the name has matched since the edit
        try testing.expectEqual(@as(u32, 1), d.edits.run);
        // the new name was typed at the site before too, so the longest match goes on from there
        if (site == 1) try testing.expectEqualSlices(u32, at_first[9..10], d.propose(&.{}, 1, 1));
        if (site == sites - 2) {
            try testing.expectEqualSlices(u32, reply[9..10], d.propose(&.{}, 1, 1));
            // tokens the text does not hold yet are matched for themselves
            try testing.expectEqualSlices(u32, new_name[0..1], d.propose(&.{7}, 1, 1));
        }
        try d.commit(reply[9..]);
    }
    // the edit does not apply where another name follows the same token
    var want: [16]u32 = undefined;
    try testing.expectEqualSlices(u32, use(&want, sites - 1, &other_name), d.propose(&.{}, 10, 1));
    const run = d.edits.run;
    const rate = d.edits.rates.at(run);
    try d.commit(&.{2000});
    try testing.expect(d.edits.rates.at(run) < rate);
    for (0..40) |i| try d.commit(&.{@intCast(2001 + i)});
    try testing.expectEqual(automaton.none, d.edits.source);
}

test "drafter: a refused edit goes quiet, and returns once it is made again" {
    var d = try openSites();
    defer d.deinit();
    var out: [16]u32 = undefined;
    var want: [16]u32 = undefined;
    try d.commit(use(&out, 0, &new_name));
    try d.commit(use(&out, 1, &name));
    try testing.expectEqualSlices(u32, use(&want, 2, &name), d.propose(&.{}, 10, 1));
    try d.commit(use(&out, 2, &new_name));
    try testing.expectEqualSlices(u32, use(&want, 3, &new_name), d.propose(&.{}, 11, 1));
    // the next turn's text is fed after the reply, and the reply to it starts with no source
    try testing.expect(d.edits.source != automaton.none);
    try d.feed(&.{990});
    try testing.expectEqual(automaton.none, d.edits.source);
}

test "drafter: a quote of the prompt keeps the old name, the replacement written from the quote gets the new one" {
    var d = try openSites();
    defer d.deinit();
    var out: [16]u32 = undefined;
    var want: [16]u32 = undefined;
    try d.commit(use(&out, 0, &name));
    try d.commit(&.{990});
    try d.commit(use(&out, 0, &new_name));
    try d.commit(&.{991});
    try d.commit(use(&out, 1, &name)[0..4]);
    try testing.expectEqualSlices(u32, use(&want, 1, &name)[4..], d.propose(&.{}, 6, 1));
    try d.commit(use(&out, 1, &name)[4..]);
    try d.commit(&.{990});
    try d.commit(use(&out, 1, &new_name)[0..4]);
    try testing.expectEqualSlices(u32, use(&want, 1, &new_name)[4..], d.propose(&.{}, 7, 1));
}

/// A stand-in target that mostly repeats itself: its next token is a fixed function of the ones before it.
fn targetNext(seed: u64, context: []const u32) u32 {
    const position: u64 = context.len;
    var hash = seed *% 0xd6e8feb86659fd93 +% position;
    for (context[context.len - 5 ..]) |token| hash = (hash ^ token) *% 0x9e3779b97f4a7c15;
    hash ^= hash >> 31;
    const lag: usize = @intCast(60 + seed);
    return if (hash % 9 == 0) @intCast((hash >> 8) % 60) else context[context.len - lag];
}

test "drafter: the committed reply is the target's own, whatever was drafted" {
    var prng = std.Random.DefaultPrng.init(21);
    const random = prng.random();
    const start = 100;
    for (0..12) |seed| {
        var plain: [300]u32 = undefined;
        fill(random, plain[0..start], 60);
        for (start..plain.len) |i| plain[i] = targetNext(seed, plain[0..i]);
        var reply = plain;
        @memset(reply[start..], 0);
        const limits: drafter.Limits = .{ .tokens = plain.len, .drafts = 15, .floor = @intCast(1 + seed % 2) };
        var d = try Drafter.init(testing.allocator, limits);
        defer d.deinit();
        try d.feed(reply[0..start]);
        const nonsense = seed % 3 == 2;
        var len: usize = start;
        var rounds: usize = 0;
        while (len < plain.len) : (rounds += 1) {
            var draft: [15]u32 = undefined;
            const got = d.propose(&.{}, @min(draft.len, plain.len - len - 1), odds.one / 20);
            @memcpy(draft[0..got.len], got);
            if (nonsense) {
                for (draft[0..got.len]) |*token| token.* = random.uintLessThan(u32, 60);
            }
            const from = len;
            // each row's token is the target's; the draft only decides whether the next row counts
            for (0..got.len + 1) |row| {
                reply[len] = targetNext(seed, reply[0..len]);
                len += 1;
                if (row == got.len or draft[row] != reply[len - 1]) break;
            }
            try d.commit(reply[from..len]);
        }
        try testing.expectEqualSlices(u32, &plain, &reply);
        if (!nonsense) try testing.expect(rounds * 2 < plain.len - start);
    }
}

test "drafter: a prompt fed in pieces drafts the same, and a tail leaves nothing behind" {
    var prng = std.Random.DefaultPrng.init(33);
    const random = prng.random();
    var text: [240]u32 = undefined;
    fill(random, &text, 30);
    var whole = try Drafter.init(testing.allocator, .{ .tokens = text.len });
    defer whole.deinit();
    try whole.feed(&text);
    var pieces = try Drafter.init(testing.allocator, .{ .tokens = text.len });
    defer pieces.deinit();
    var len: usize = 0;
    while (len < text.len) {
        const size = @min(1 + random.uintLessThan(usize, 40), text.len - len);
        try pieces.feed(text[len..][0..size]);
        len += size;
    }
    for (0..40) |i| {
        const longest = whole.index.longest;
        const tail = [_]u32{ random.uintLessThan(u32, 30), text[i], text[i + 1] };
        const got = whole.propose(tail[0 .. i % 4], 12, odds.one / 50);
        try testing.expectEqualSlices(u32, got, pieces.propose(tail[0 .. i % 4], 12, odds.one / 50));
        try testing.expectEqual(longest, whole.index.longest);
        try testing.expectEqual(text.len, whole.index.tokens().len);
    }
}

test "drafter: feeding, committing and drafting never allocate" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var d = try Drafter.init(failing.allocator(), .{ .tokens = 1200 });
    defer d.deinit();
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;
    var prng = std.Random.DefaultPrng.init(5);
    var text: [1200]u32 = undefined;
    fill(prng.random(), &text, 40);
    try d.feed(text[0..600]);
    for (600..text.len) |i| {
        _ = d.propose(text[i - 2 ..][0 .. i % 3], 32, 1);
        try d.commit(text[i..][0..1]);
    }
    try testing.expect(!failing.has_induced_failure);
}

fn openAndClose(gpa: std.mem.Allocator) !void {
    var d = try Drafter.init(gpa, .{ .tokens = 16 });
    d.deinit();
}

test "drafter: a start that runs out of memory frees what it took" {
    try testing.checkAllAllocationFailures(testing.allocator, openAndClose, .{});
}
