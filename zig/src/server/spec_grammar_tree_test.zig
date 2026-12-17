//! Independent serial byte-prefix grammar versus reusable tree checkpoints and production windows.
const std = @import("std");
const lanes = @import("lanes");
const grammar = lanes.grammar;
const spec = @import("spec_grammar_tree.zig");
const a = std.testing.allocator;
const words = 3;
const vocab = 70;
const languages = [_][]const u8{
    "aaaa",                                              "abab", "abba", "baab", "baba",
    "\"€\"",
    "\"é\"",
    "α",
    "{\"name\":\"lookup\",\"arguments\":{\"ok\":true}}",
};

fn spelling(token: u32) []const u8 {
    return switch (token) {
        1 => "a",
        2 => "b",
        3 => "\xe2",
        4 => "\x82",
        5 => "\xac",
        6 => "€",
        7 => "\"",
        8 => "{",
        9 => "}",
        10 => ":",
        11 => ",",
        12 => "name",
        13 => "arguments",
        14 => "lookup",
        15 => "true",
        16 => "[",
        17 => "]",
        18 => " ",
        19 => "é",
        20 => "{\"name\":\"lookup\",\"arguments\":",
        21 => "{\"ok\":true}",
        22 => "n",
        23 => "m",
        24 => "e",
        25 => "r",
        26 => "g",
        27 => "u",
        28 => "t",
        29 => "s",
        30 => "l",
        31 => "o",
        32 => "k",
        34 => "p",
        33 => "ab",
        65 => "α",
        else => "!",
    };
}

const Snapshot = struct { len: usize, ended: bool };
const Matcher = struct {
    bytes: [256]u8 = @splat(0),
    len: usize = 0,
    ended: bool = false,
    steps: usize = 0,
    history: [128]Snapshot = undefined,
    available: usize = 0,
    limit: usize = 128,
    accepts: usize = 0,
    rollback_errors: usize = 0,
    fail_fill: ?usize = null,
    fail_accept: ?usize = null,
    reject: ?u32 = null,
    dead: ?usize = null,
    length: ?usize = null,

    fn rules(m: *Matcher) grammar.Rules {
        return .{ .ptr = m, .rollback_limit = m.limit, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = drafts, .free = free, .budget = budget } };
    }
    fn from(ptr: *anyopaque) *Matcher {
        return @ptrCast(@alignCast(ptr));
    }
    fn allowed(m: *const Matcher, token: u32) bool {
        if (m.ended or token >= vocab) return false;
        if (m.length) |n| return if (m.len == n) token == 0 else token == 1;
        if (token == 0) {
            for (languages) |text| if (std.mem.eql(u8, text, m.bytes[0..m.len])) return true;
            return false;
        }
        const piece = spelling(token);
        for (languages) |text| {
            if (m.len + piece.len <= text.len and std.mem.startsWith(u8, text, m.bytes[0..m.len]) and
                std.mem.startsWith(u8, text[m.len..], piece)) return true;
        }
        return false;
    }
    fn accept(ptr: *anyopaque, token: u32) anyerror!bool {
        const m = from(ptr);
        m.accepts += 1;
        if (m.fail_accept == m.steps) return error.InjectedAccept;
        if (m.reject == token or !m.allowed(token)) return false;
        m.history[m.steps % @max(1, m.limit)] = .{ .len = m.len, .ended = m.ended };
        m.steps += 1;
        m.available = @min(m.limit, m.available + 1);
        if (token == 0) m.ended = true else {
            const piece = spelling(token);
            @memcpy(m.bytes[m.len..][0..piece.len], piece);
            m.len += piece.len;
        }
        return true;
    }
    fn rollback(ptr: *anyopaque, n: usize) anyerror!void {
        const m = from(ptr);
        if (n > m.available) {
            m.rollback_errors += 1;
            return error.HistoryLost;
        }
        for (0..n) |_| {
            m.steps -= 1;
            const old = m.history[m.steps % @max(1, m.limit)];
            m.len = old.len;
            m.ended = old.ended;
            m.available -= 1;
        }
    }
    fn terminated(ptr: *anyopaque) bool {
        return from(ptr).ended;
    }
    fn fill(ptr: *anyopaque, bits: []u32) anyerror!void {
        const m = from(ptr);
        if (m.fail_fill == m.steps) return error.InjectedFill;
        @memset(bits, 0);
        if (m.dead == m.steps) return;
        for (0..vocab) |t| if (m.allowed(@intCast(t))) {
            bits[t / 32] |= @as(u32, 1) << @intCast(t % 32);
        };
    }
    fn budget(ptr: *anyopaque, bits: []u32, left: u32) anyerror!bool {
        if (bits.len == 0) return true;
        const m = from(ptr);
        for (0..vocab) |t| {
            if (!grammar.allows(bits, t)) continue;
            const piece = spelling(@intCast(t));
            const possible = if (t == 0) left > 0 else for (languages) |text| {
                if (m.len + piece.len <= text.len and std.mem.startsWith(u8, text, m.bytes[0..m.len]) and
                    std.mem.startsWith(u8, text[m.len..], piece) and text.len - m.len - piece.len + 2 <= left)
                    break true;
            } else false;
            if (!possible) bits[t / 32] &= ~(@as(u32, 1) << @intCast(t % 32));
        }
        return true;
    }
    fn drafts(_: *anyopaque, _: []u32) anyerror!usize {
        return 0;
    }
    fn free(_: *anyopaque) void {}
};

fn sameState(x: *const Matcher, y: *const Matcher) !void {
    try std.testing.expectEqualSlices(u8, x.bytes[0..x.len], y.bytes[0..y.len]);
    try std.testing.expectEqual(x.steps, y.steps);
    try std.testing.expectEqual(x.ended, y.ended);
    try std.testing.expectEqual(@as(usize, 0), x.rollback_errors + y.rollback_errors);
}

fn cloneConstraint(c: grammar.Constraint, m: *Matcher) grammar.Constraint {
    var out = c;
    out.rules = m.rules();
    return out;
}

fn serialRow(c: *grammar.Constraint, tokens: []const u32, parents: []const i32, row: usize) !bool {
    var path: [128]usize = undefined;
    var n: usize = 0;
    var at = row;
    while (at != 0) {
        path[n] = at;
        n += 1;
        at = @intCast(parents[at]);
    }
    var taken: usize = 0;
    while (n > 0) {
        n -= 1;
        if (c.finished()) return false;
        const token = tokens[path[n]];
        const bits = try c.next(a);
        defer if (bits) |b| a.free(b);
        if (bits) |b| if (!grammar.allows(b, token)) return false;
        if (c.active) {
            if (taken == c.rules.rollback_limit) return false;
            taken += 1;
        }
        if (!try c.follow(token) or c.finished()) return false;
    }
    return true;
}

fn checkMasks(s: *spec.Scratch, original: Matcher, c: grammar.Constraint, tokens: []const u32, parents: []const i32, view: spec.View) !void {
    var count: usize = 0;
    for (0..tokens.len) |row| {
        var ref = original;
        var serial = cloneConstraint(c, &ref);
        if (!try serialRow(&serial, tokens, parents, row)) continue;
        try std.testing.expect(count < view.rows.len);
        try std.testing.expectEqual(@as(u32, @intCast(row)), view.rows[count]);
        const next = try serial.next(a);
        defer if (next) |b| a.free(b);
        if (view.masks.len != 0) {
            const actual = view.masks[count * words ..][0..words];
            if (next) |b| try std.testing.expectEqualSlices(u32, b, actual) else {
                for (actual) |b| try std.testing.expectEqual(std.math.maxInt(u32), b);
            }
        }
        const p: i32 = if (row == 0) -1 else s.nodes[@intCast(parents[row])].index;
        try std.testing.expectEqual(p, view.parents[count]);
        count += 1;
    }
    try std.testing.expectEqual(count, view.rows.len);
}

fn draw(bits: ?[]const u32, position: usize, salt: u64) u32 {
    var best: u64 = 0;
    var picked: u32 = 0;
    var found = false;
    for (0..vocab) |t| {
        if (bits) |b| if (!grammar.allows(b, t)) continue;
        const score = (salt +% (t *% 0x9e3779b9) +% (position *% 0x85ebca6b)) ^
            ((salt +% t *% 12345) >> @intCast(position % 17));
        if (!found or score > best) {
            best = score;
            picked = @intCast(t);
            found = true;
        }
    }
    std.debug.assert(found);
    return picked;
}

test "spec grammar tree: 2400 seeded trees and ranked chains match serial masks tokens and matcher state" {
    var failing = std.testing.FailingAllocator.init(a, .{});
    const alloc = failing.allocator();
    var scratch = try spec.Scratch.init(alloc, 17, words);
    defer scratch.deinit(alloc);
    failing.fail_index = failing.alloc_index;
    var rng = std.Random.DefaultPrng.init(0x3131);
    const rnd = rng.random();
    var accepted: usize = 0;
    var recovered: usize = 0;
    for (0..2400) |iteration| {
        const n = 2 + iteration % 15;
        var tokens: [17]u32 = @splat(69);
        var parents: [17]i32 = @splat(-1);
        var m: Matcher = .{ .limit = if (iteration % 4 == 0) iteration % 5 else 128 };
        var c = grammar.Constraint.init(m.rules(), words, if (iteration % 11 == 0) 18 else null);
        if (iteration % 7 == 0) {
            try c.arm();
            c.budget.?.max_new = 128;
            c.budget.?.answer_max = 80;
            c.budget.?.think_end = 18;
        }
        for (1..n) |i| {
            parents[i] = @intCast(if (iteration % 3 == 0) i - 1 else if (iteration % 3 == 1) 0 else rnd.uintLessThan(usize, i));
            var ref = m;
            var serial = cloneConstraint(c, &ref);
            if (try serialRow(&serial, &tokens, &parents, @intCast(parents[i]))) {
                if (!serial.active) tokens[i] = if (rnd.boolean()) 18 else 69 else {
                    const bits = (try serial.next(a)).?;
                    defer a.free(bits);
                    tokens[i] = if (rnd.uintLessThan(u8, 4) < 3) draw(bits, ref.steps, rnd.int(u64)) else 69;
                }
            }
        }
        const before = m;
        try spec.bind(&scratch, &c);
        const view: spec.View = if (iteration % 2 == 0) blk: {
            const w = try c.window(alloc, tokens[0..n], parents[0..n], false, n);
            break :blk .{ .rows = w.rows, .parents = w.parents, .masks = w.masks };
        } else (try spec.prepare(&scratch, &c, tokens[0..n], parents[0..n])).?;
        try sameState(&before, &m);
        try checkMasks(&scratch, before, c, tokens[0..n], parents[0..n], view);
        var picks: [17]u32 = undefined;
        const salt = rnd.int(u64);
        for (view.rows, 0..) |r, i| {
            var ref = before;
            var serial = cloneConstraint(c, &ref);
            try std.testing.expect(try serialRow(&serial, tokens[0..n], parents[0..n], r));
            picks[i] = draw(if (view.masks.len == 0) null else view.masks[i * words ..][0..words], ref.steps, salt);
        }
        var serial_m = before;
        var serial = cloneConstraint(c, &serial_m);
        var output: [17]u32 = undefined;
        const result = try spec.verify(&scratch, &c, view, tokens[0..n], picks[0..view.rows.len], &output);
        for (output[0..result.count]) |token| {
            const bits = try serial.next(a);
            defer if (bits) |b| a.free(b);
            const expected = draw(bits, serial_m.steps, salt);
            try std.testing.expectEqual(expected, token);
            try std.testing.expect(try serial.follow(expected));
        }
        try sameState(&serial_m, &m);
        try std.testing.expectEqual(serial.active, c.active);
        try std.testing.expectEqualDeep(serial.budget, c.budget);
        accepted += result.accepted;
        recovered += @intFromBool(result.accepted == 0);
    }
    try std.testing.expect(accepted > 100 and recovered > 100);
    try std.testing.expectEqual(@as(usize, 6), failing.alloc_index);
}

fn exercise(tokens: []const u32, parents: []const i32, picks_by_original: []const u32, limit: usize, want: []const u32) !void {
    var m: Matcher = .{ .limit = limit };
    var c = grammar.Constraint.init(m.rules(), words, null);
    var scratch = try spec.Scratch.init(a, tokens.len, words);
    defer scratch.deinit(a);
    const before = m;
    const view = (try spec.prepare(&scratch, &c, tokens, parents)).?;
    try sameState(&before, &m);
    try checkMasks(&scratch, before, c, tokens, parents, view);
    var picks: [128]u32 = undefined;
    for (view.rows, 0..) |r, i| picks[i] = picks_by_original[r];
    var output: [128]u32 = undefined;
    const result = try spec.verify(&scratch, &c, view, tokens, picks[0..view.rows.len], &output);
    try std.testing.expectEqualSlices(u32, want, output[0..result.count]);
    var ref: Matcher = .{ .limit = limit };
    var serial = grammar.Constraint.init(ref.rules(), words, null);
    for (want) |t| try std.testing.expect(try serial.follow(t));
    try sameState(&ref, &m);
    try std.testing.expectEqual(serial.finished(), result.ended);
}

test "spec grammar tree: forks partial accepts total rejects and finite rollback stop at exact prefixes" {
    const tokens = &.{ 69, 1, 2, 1, 2, 1, 1, 69, 1, 0 };
    const parents = &.{ -1, 0, 0, 1, 1, 3, 5, 1, 6, 8 };
    const picks = &.{ 1, 1, 1, 1, 1, 1, 0, 69, 0, 69 };
    try exercise(tokens, parents, picks, 128, &.{ 1, 1, 1, 1, 0 });
    try exercise(tokens, parents, picks, 2, &.{ 1, 1, 1 });
    try exercise(tokens, parents, picks, 0, &.{1});
    try exercise(&.{ 69, 69, 69 }, &.{ -1, 0, 0 }, &.{ 2, 69, 69 }, 128, &.{2});
    try exercise(&.{ 69, 2, 1, 2 }, &.{ -1, 0, 0, 1 }, &.{ 2, 1, 2, 69 }, 128, &.{ 2, 1 });
}

test "spec grammar tree: UTF-8 split tokens whole codepoints EOS and JSON tool-call envelopes" {
    try exercise(&.{ 69, 7, 3, 6, 4, 5, 7, 0, 69 }, &.{ -1, 0, 1, 1, 2, 4, 5, 6, 7 }, &.{ 7, 3, 4, 7, 5, 7, 0, 69, 69 }, 128, &.{ 7, 3, 4, 5, 7, 0 });
    try exercise(&.{ 69, 65, 0, 1 }, &.{ -1, 0, 1, 2 }, &.{ 65, 0, 69, 69 }, 128, &.{ 65, 0 });
    try exercise(&.{ 69, 20, 21, 9, 0, 69 }, &.{ -1, 0, 1, 2, 3, 4 }, &.{ 20, 21, 9, 0, 69, 69 }, 128, &.{ 20, 21, 9, 0 });
}

test "spec grammar tree: fill accept and dead-end errors unwind all tentative UTF-8 state" {
    var scratch = try spec.Scratch.init(a, 8, words);
    defer scratch.deinit(a);
    const tokens = &.{ 69, 7, 3, 4, 5, 7 };
    const parents = &.{ -1, 0, 1, 2, 3, 4 };
    for (1..6) |depth| {
        var m: Matcher = .{ .fail_fill = depth };
        var c = grammar.Constraint.init(m.rules(), words, null);
        const before = m;
        try std.testing.expectError(error.InjectedFill, spec.prepare(&scratch, &c, tokens, parents));
        try sameState(&before, &m);
        m.fail_fill = null;
        m.fail_accept = depth - 1;
        try std.testing.expectError(error.InjectedAccept, spec.prepare(&scratch, &c, tokens, parents));
        try sameState(&before, &m);
        m.fail_accept = null;
        m.dead = depth;
        try std.testing.expectError(error.GrammarDeadEnd, spec.prepare(&scratch, &c, tokens, parents));
        try sameState(&before, &m);
        m.dead = null;
        _ = try spec.prepare(&scratch, &c, tokens, parents);
    }
}

fn allocationProbe(alloc: std.mem.Allocator) !void {
    var scratch = try spec.Scratch.init(alloc, 17, words);
    defer scratch.deinit(alloc);
}

fn windowAllocationProbe(alloc: std.mem.Allocator) !void {
    var m: Matcher = .{};
    var c = grammar.Constraint.init(m.rules(), words, null);
    defer std.debug.assert(m.steps == 0);
    const window = try c.window(alloc, &.{ 69, 1, 2, 1 }, &.{ -1, 0, 0, 1 }, false, 4);
    defer alloc.free(window.rows);
    defer alloc.free(window.parents);
    defer alloc.free(window.masks);
}

test "spec grammar tree: null grammar touches no scratch and invalid geometry fails before mutation" {
    var untouched: spec.Scratch = undefined;
    try std.testing.expect((try spec.prepare(&untouched, null, &.{}, &.{99})) == null);
    try std.testing.checkAllAllocationFailures(a, allocationProbe, .{});
    try std.testing.checkAllAllocationFailures(a, windowAllocationProbe, .{});
    var scratch = try spec.Scratch.init(a, 3, words);
    defer scratch.deinit(a);
    var m: Matcher = .{};
    var c = grammar.Constraint.init(m.rules(), words, null);
    try std.testing.expectError(error.GrammarTreeParent, spec.prepare(&scratch, &c, &.{ 69, 1 }, &.{ -1, 1 }));
    try std.testing.expectError(error.GrammarTreeParent, spec.prepare(&scratch, &c, &.{ 69, 1 }, &.{ -1, -1 }));
    try std.testing.expectError(error.GrammarTreeCapacity, spec.prepare(&scratch, &c, &.{69}, &.{}));
    const view = (try spec.prepare(&scratch, &c, &.{ 69, 1, 1 }, &.{ -1, 0, 1 })).?;
    var output: [3]u32 = undefined;
    try std.testing.expectError(error.GrammarTreePick, spec.verify(&scratch, &c, view, &.{ 69, 1, 1 }, &.{ 1, 1, 69 }, &output));
    try std.testing.expectEqual(@as(usize, 0), m.steps);
}

test "spec grammar tree: deep checkpoints restore the root and bounded rounds equal a complete serial reply" {
    var scratch = try spec.Scratch.init(a, 125, words);
    defer scratch.deinit(a);
    var tokens: [125]u32 = @splat(1);
    var parents: [125]i32 = undefined;
    for (&parents, 0..) |*p, i| p.* = @as(i32, @intCast(i)) - 1;
    tokens[0] = 69;
    tokens[121] = 0;
    parents[123] = 0;
    parents[124] = 123;
    var m: Matcher = .{ .length = 120 };
    var c = grammar.Constraint.init(m.rules(), words, null);
    const view = (try spec.prepare(&scratch, &c, &tokens, &parents)).?;
    try std.testing.expectEqual(@as(usize, 0), m.steps);
    try std.testing.expectEqual(@as(usize, 123), view.rows.len);
    var picks: [125]u32 = @splat(1);
    for (view.rows, 0..) |row, i| if (row == 120) {
        picks[i] = 0;
    };
    var output: [125]u32 = undefined;
    const result = try spec.verify(&scratch, &c, view, &tokens, picks[0..view.rows.len], &output);
    try std.testing.expectEqual(@as(usize, 120), result.accepted);
    try std.testing.expectEqual(@as(usize, 121), result.count);
    try std.testing.expect(result.ended and result.bonus == 0);
    const ended = (try spec.prepare(&scratch, &c, &tokens, &parents)).?;
    const no_tokens = try spec.verify(&scratch, &c, ended, &tokens, &.{69}, &output);
    try std.testing.expectEqual(@as(usize, 0), no_tokens.count);
    for ([_]usize{ 0, 1, 2, 7 }) |limit| {
        var bounded: Matcher = .{ .length = 120, .limit = limit };
        var bc = grammar.Constraint.init(bounded.rules(), words, null);
        var produced: usize = 0;
        while (!bc.finished()) {
            const before = bounded;
            const w = (try spec.prepare(&scratch, &bc, tokens[0..16], parents[0..16])).?;
            try sameState(&before, &bounded);
            for (w.rows, 0..) |r, i| picks[i] = if (bounded.len + r == 120) 0 else 1;
            const chunk = try spec.verify(&scratch, &bc, w, tokens[0..16], picks[0..w.rows.len], &output);
            try std.testing.expect(chunk.count > 0 and chunk.accepted <= limit);
            try std.testing.expectEqualSlices(u32, tokens[1 + produced ..][0..chunk.count], output[0..chunk.count]);
            produced += chunk.count;
        }
        try std.testing.expectEqual(@as(usize, 121), produced);
        try sameState(&m, &bounded);
    }
}

test "spec grammar tree: production Constraint windows preserve ranked siblings masks and finite chains" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var m: Matcher = .{};
    var c = grammar.Constraint.init(m.rules(), words, null);
    const tokens = &.{ 69, 1, 2, 69, 1, 2, 1 };
    const parents = &.{ -1, 0, 0, 1, 1, 2, 4 };
    const view = try c.window(arena.allocator(), tokens, parents, false, tokens.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 6 }, view.rows);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 0, 1, 3 }, view.parents);
    try std.testing.expect(grammar.allows(view.masks[2 * words ..][0..words], 1));
    try std.testing.expect(!grammar.allows(view.masks[2 * words ..][0..words], 2));
    try std.testing.expectEqual(@as(usize, 0), m.steps);
    const forced = try c.window(arena.allocator(), tokens, parents, true, tokens.len);
    try std.testing.expectEqual(tokens.len, forced.rows.len);
    for (forced.masks[3 * words ..][0..words]) |b| try std.testing.expectEqual(std.math.maxInt(u32), b);
    m.limit = 2;
    c.rules.rollback_limit = 2;
    const chain = try c.window(arena.allocator(), &.{ 69, 1, 1, 1, 1 }, &.{ -1, 0, 1, 2, 3 }, false, 5);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, chain.rows);
    try std.testing.expectEqual(@as(usize, 0), m.steps);
}

test "spec grammar tree: bound windows prune budget-impossible branches before they can dead-end" {
    var scratch = try spec.Scratch.init(a, 5, words);
    defer scratch.deinit(a);
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var m: Matcher = .{};
    var c = grammar.Constraint.init(m.rules(), words, null);
    try c.arm();
    c.budget.?.max_new = 5;
    try spec.bind(&scratch, &c);
    const tokens = &.{ 69, 20, 1, 2, 1 };
    const parents = &.{ -1, 0, 0, 0, 2 };
    const w = try c.window(failing.allocator(), tokens, parents, false, 5);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3, 4 }, w.rows);
    try std.testing.expect(!grammar.allows(w.masks[0..words], 20));
    try checkMasks(&scratch, m, c, tokens, parents, .{ .rows = w.rows, .parents = w.parents, .masks = w.masks });
    try std.testing.expectEqual(@as(usize, 0), m.steps);
    try std.testing.expectEqual(@as(usize, 0), failing.alloc_index);
}
