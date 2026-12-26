//! A toy hybrid run in packed rounds and held to each lane's solo pass, byte for byte; planted faults must show.
const std = @import("std");
const plan = @import("plan.zig");
const Cuts = @import("cuts.zig").Cuts;
const narrow = @import("lanes").step_cap.narrow_rows;

const grid = 8; // rows the toy's prompt kernel folds as one block
const cuts: Cuts = .{ .step = 64, .grid = grid };
const new = 20; // tokens a lane writes
const prompts = [_]u32{ 7, 64, 74, 130, 141, 200 };
const most = 200 + new;
const snaps = 10; // carried states a round can save

/// What a token rewrites: a Gated DeltaNet state, an SSM state and a short convolution's last inputs.
const Carried = struct {
    delta: [2]u32 = .{ 1, 2 },
    ssm: u32 = 3,
    tail: [3]u32 = .{ 4, 5, 6 },
};

/// A lane's state: attention rows, which a token only adds to, and the carried part.
const State = struct {
    held: u32 = 0,
    keys: [most + 1]u32 = @splat(0),
    carried: Carried = .{},
};

/// Not associative, like a kernel's sums: another order or grouping of the same rows gives other bits.
fn mix(a: u32, b: u32) u32 {
    const x = ((a << 7 | a >> 25) ^ b) *% 0x9E3779B1;
    return x ^ (x >> 15);
}

/// One row through the stack: convolution, Delta and SSM recurrences, then attention over the rows held so far.
fn row(s: *State, token: u32, block: *u32) u32 {
    const c = &s.carried;
    const x = mix(mix(mix(c.tail[0], c.tail[1]), c.tail[2]), token);
    c.tail[0] = c.tail[1];
    c.tail[1] = c.tail[2];
    c.tail[2] = token;
    c.delta[0] = mix(c.delta[0], x);
    c.delta[1] = mix(c.delta[1], c.delta[0]);
    block.* = mix(block.*, c.delta[1]);
    const y = mix(c.ssm, block.*);
    s.keys[s.held] = mix(x, y);
    s.held += 1;
    var out = y;
    var back: u32 = 1;
    while (back <= s.held) : (back *= 2) out = mix(out, s.keys[s.held - back]);
    return out;
}

/// A forward: the SSM folds blocks of `grid` rows counted from its first row, and a narrow one folds row by row.
fn forward(s: *State, tokens: []const u32) u32 {
    const rows: usize = if (tokens.len <= narrow) 1 else grid;
    var out: u32 = 0;
    var at: usize = 0;
    while (at < tokens.len) : (at += rows) {
        var block: u32 = 0;
        for (tokens[at..@min(at + rows, tokens.len)]) |token| out = row(s, token, &block);
        s.carried.ssm = mix(s.carried.ssm, block);
    }
    return out;
}

fn pick(out: u32) u32 {
    return out % 61;
}

const Fault = enum {
    none,
    kept, // rejected drafts stay in the recurrences, as if every state could be cut back like attention rows
    late, // the saved state one row past the last row kept
    padded, // a chunk filled up with one more row that attention masks
    floored, // a prompt passed over goes back to a page's first row, and runs the rows after it twice
    ungridded, // chunks cut between the kernel's blocks
    narrowed, // a chunk that leaves 8 rows of a solo forward to run alone
};

const Lane = struct {
    prompt: [prompts[prompts.len - 1]]u32 = undefined,
    len: u32,
    arrives: u32,
    state: State = .{},
    got: [new]u32 = undefined,
    n: u32 = 0,
    waited: u32 = 0,
    alone: State = .{},
    want: [new]u32 = undefined,

    /// The solo pass: the prompt at its own cuts, then a token a forward.
    fn solo(x: *Lane) void {
        var out: u32 = 0;
        while (x.alone.held < x.len) out = forward(&x.alone, x.prompt[x.alone.held..cuts.solo(x.len, x.alone.held).to]);
        x.want[0] = pick(out);
        for (1..new) |i| x.want[i] = pick(forward(&x.alone, x.want[i - 1 ..][0..1]));
    }

    /// Token `i` of the reply as a drafter guesses it: about one in four is wrong.
    fn guess(x: *const Lane, i: usize) u32 {
        return if (mix(x.len, @intCast(i)) % 4 == 0) x.want[i] + 1 else x.want[i];
    }

    fn same(x: *const Lane) bool {
        if (!std.mem.eql(u32, &x.want, &x.got) or x.state.held != x.alone.held) return false;
        if (!std.mem.eql(u32, x.alone.keys[0..x.alone.held], x.state.keys[0..x.alone.held])) return false;
        return std.meta.eql(x.alone.carried, x.state.carried);
    }

    /// Runs one segment's rows; returns how many of a window's stand.
    fn run(x: *Lane, s: plan.Segment, saved: []Carried, fault: Fault) u32 {
        if (s.kind == .prompt) {
            const out = forward(&x.state, x.prompt[s.start..][0..s.rows]);
            if (fault == .padded) {
                _ = forward(&x.state, &.{0});
                x.state.held -= 1;
            }
            if (s.logits > 0) x.got[0] = pick(out);
            x.n = s.logits;
            return 0;
        }
        var kept: u32 = 1;
        var token = x.got[x.n - 1];
        var right = true;
        for (0..s.rows) |r| {
            const answer = pick(forward(&x.state, &.{token}));
            if (r + 1 < s.rows) saved[s.snap_at + r] = x.state.carried;
            if (right) x.got[x.n + r] = answer;
            if (r + 1 == s.rows) break;
            token = x.guess(x.n + r);
            right = right and token == answer;
            if (right) kept += 1;
        }
        return kept;
    }

    fn commit(x: *Lane, s: plan.Segment, kept: u32, saved: []const Carried, fault: Fault) void {
        const c = plan.commit(s, kept);
        x.n += kept;
        x.state.held = c.at;
        const from = c.snap orelse return;
        if (fault == .kept) return;
        x.state.carried = saved[if (fault == .late and kept + 1 < s.rows) from + 1 else from];
    }
};

/// Every lane from its arrival to its last token in rounds of `budget` rows: whether all match their solo pass.
fn rounds(budget: u32, seed: u32, fault: Fault) !bool {
    var lanes: [prompts.len]Lane = undefined;
    for (&lanes, prompts, 0..) |*x, len, i| {
        x.* = .{ .len = len, .arrives = mix(seed, @intCast(i)) % 6 };
        for (&x.prompt, 0..) |*token, k| token.* = pick(mix(mix(seed, len), @intCast(k)));
        x.solo();
    }
    var planner: plan.Planner = .{ .limits = .{ .budget = budget, .floor = 8, .snaps = snaps } };
    var saved: [snaps]Carried = undefined;
    var chosen = cuts;
    if (fault == .ungridded) chosen.grid = 1;
    if (fault == .narrowed) chosen.starts = &.{56};
    for (0..400) |now| {
        var offers: [prompts.len]plan.Lane = undefined;
        var who: [prompts.len]usize = undefined;
        var n: usize = 0;
        for (&lanes, 0..) |*x, i| {
            if (now < x.arrives or x.n == new) continue;
            offers[n] = .{ .at = x.state.held, .len = x.len, .carries = true, .cuts = chosen, .waited = x.waited };
            if (x.n > 0) offers[n].drafts = @min(4, new - x.n - 1);
            who[n] = i;
            n += 1;
            x.waited += 1;
        }
        if (n == 0 and now > 6) break;
        var out: [prompts.len]plan.Segment = undefined;
        const round = planner.next(offers[0..n], &out);
        try std.testing.expect(round.snaps <= snaps);
        var kept: [prompts.len]u32 = undefined;
        for (round.segments, kept[0..round.segments.len]) |s, *k| k.* = lanes[who[s.lane]].run(s, &saved, fault);
        for (round.segments, kept[0..round.segments.len]) |s, k| {
            lanes[who[s.lane]].waited = 0;
            if (s.kind == .decode) lanes[who[s.lane]].commit(s, k, &saved, fault);
        }
        if (fault == .floored) for (&lanes) |*x| {
            if (x.waited > 0 and x.state.held < x.len) x.state.held = x.state.held / 16 * 16;
        };
    } else return error.NeverFinished;
    for (&lanes) |*x| if (!x.same()) return false;
    return true;
}

test "attention, Delta, SSM and convolution state through packed rounds end with the solo pass's bytes" {
    for ([_]u32{ 16, 40, 60, 1000 }) |budget| for (0..3) |seed| {
        try std.testing.expect(try rounds(budget, @intCast(seed), .none));
    };
}

test "each planted fault changes some lane's bytes, so the test above can fail" {
    for ([_]Fault{ .kept, .late, .padded, .floored, .ungridded, .narrowed }) |fault| {
        try std.testing.expect(!try rounds(40, 1, fault));
    }
}
