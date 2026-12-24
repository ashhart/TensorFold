//! Choose sibling drafts and their Markov continuations; the held drafts' landing chances.
const Allocator = @import("std").mem.Allocator;
const ln = @import("lanes.zig");
const dspark = @import("dspark.zig");
const iface = @import("iface.zig");
const tree = @import("tree.zig");
const spec_mod = @import("spec.zig");

/// The siblings after the pending token: the draft distribution's next first tokens and their Markov chains.
pub fn siblings(opts: ln.Options, a: Allocator, st: *ln.St, m: dspark.Markov, p: iface.Proposal, ask: iface.Ask) !void {
    const c = opts.shape.candidates;
    const z0 = try a.alloc(f32, c);
    dspark.markovZ(m, p.cand.?[0..c], p.base.?[0..c], ask.anchor, z0);
    const smp = ask.params.sampling();
    const got = try tree.ranked(a, p.cand.?[0..c], z0, ask.start + 1, smp, st.held[0..1], st.sib[0..opts.siblings]);
    const rows = @min(opts.sib_rows, st.n);
    for (st.sib[0..got], 0..) |sib, j| {
        st.sib_tokens[j][0] = sib.token;
        const more = try tree.continuation(a, m, p.cand.?, p.base.?, c, sib.token, rows, ask.params, st.sib_tokens[j][1..]);
        st.sib_len[j] = @intCast(1 + more);
    }
    st.n_sib = @intCast(got);
}

/// Issue draft-end Engram warms for each active slot's main chain and sibling branches.
pub fn warmDraftEnd(target: iface.Target, a: Allocator, whose: []const *ln.St, asks: []const iface.Ask) !void {
    if (target.vtable.warm == null) return;
    var wn: usize = whose.len;
    for (whose) |st| wn += st.n_sib;
    const ws = try a.alloc(iface.Warm, wn);
    var wi: usize = 0;
    for (whose, asks) |st, ask| {
        const ids = try a.alloc(u32, 1 + st.n);
        ids[0] = ask.anchor;
        @memcpy(ids[1..], st.held[0..st.n]);
        ws[wi] = .{ .slot = ask.slot, .start = ask.start, .ids = ids };
        wi += 1;
        for (0..st.n_sib) |j| {
            const slen = st.sib_len[j];
            const sids = try a.alloc(u32, 1 + slen);
            sids[0] = ask.anchor;
            @memcpy(sids[1..], st.sib_tokens[j][0..slen]);
            ws[wi] = .{ .slot = ask.slot, .start = ask.start, .ids = sids };
            wi += 1;
        }
    }
    target.warm(ws);
}

/// Walks a verified tree segment from row 0 and writes winning row indices.
pub fn treeWinPath(tokens: []const u32, parents: []const i32, choices: []const u32, out: *[spec_mod.max_path]u32) []const u32 {
    var plen: usize = 1;
    out[0] = 0;
    var cur: u32 = 0;
    while (plen < spec_mod.max_path) {
        const want = choices[cur];
        var found: ?u32 = null;
        for (1..tokens.len) |row| {
            if (parents[row] == @as(i32, @intCast(cur)) and tokens[row] == want) {
                found = @intCast(row);
                break;
            }
        }
        if (found) |nxt| {
            out[plen] = nxt;
            plen += 1;
            cur = nxt;
        } else break;
    }
    return out[0..plen];
}

test "treeWinPath follows accepted sibling branch" {
    const std = @import("std");
    const tokens = [_]u32{ 10, 20, 21, 30, 31 };
    const parents = [_]i32{ -1, 0, 1, 0, 3 };
    const choices = [_]u32{ 30, 99, 99, 31, 40 };
    var buf: [spec_mod.max_path]u32 = undefined;
    const wp = treeWinPath(&tokens, &parents, &choices, &buf);
    try std.testing.expectEqualSlices(u32, &.{ 0, 3, 4 }, wp);
}

/// True when `parents` branches off the linear chain `ps[r] == r - 1`.
pub fn nonChainParents(parents: ?[]const i32) bool {
    const ps = parents orelse return false;
    for (ps, 0..) |q, r| {
        if (q != @as(i32, @intCast(r)) - 1) return true;
    }
    return false;
}

test "nonChainParents detects branching vs linear chains" {
    const std = @import("std");
    try std.testing.expect(!nonChainParents(null));
    try std.testing.expect(!nonChainParents(&.{-1}));
    try std.testing.expect(!nonChainParents(&.{ -1, 0, 1 }));
    try std.testing.expect(nonChainParents(&.{ -1, 0, 0 }));
}

pub fn heldTree(st: *const ln.St, gpa: Allocator) anyerror!?@import("lanes").stream.Held {
    if (st.n == 0) return .{ .count = 0 };
    const total = st.nodes();
    const tokens = try gpa.alloc(u32, total);
    errdefer gpa.free(tokens);
    @memcpy(tokens[0..st.n], st.held[0..st.n]);
    if (st.n_sib == 0) return .{ .count = total, .tokens = tokens };
    const parents = try gpa.alloc(i32, total);
    for (parents[0..st.n], 0..) |*q, i| q.* = @as(i32, @intCast(i)) - 1;
    var at: usize = st.n;
    for (st.sib_tokens[0..st.n_sib], st.sib_len[0..st.n_sib]) |toks, len| {
        for (0..len) |i| {
            tokens[at + i] = toks[i];
            parents[at + i] = if (i == 0) -1 else @intCast(at + i - 1);
        }
        at += len;
    }
    return .{ .count = total, .tokens = tokens, .parents = parents };
}

/// Each held draft's chance of landing: the running product of the raw confidences, 0 past the held drafts.
pub fn probabilities(st: *const ln.St, out: []f64) bool {
    var run: f64 = 1.0;
    for (out, 0..) |*o, i| {
        run *= if (i < st.n) st.conf[i] else 0.0;
        o.* = run;
    }
    return st.n > 0;
}
