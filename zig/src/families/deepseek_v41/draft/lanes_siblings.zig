//! Choose sibling drafts and their Markov continuations.
const Allocator = @import("std").mem.Allocator;
const ln = @import("lanes.zig");
const dspark = @import("dspark.zig");
const iface = @import("iface.zig");
const tree = @import("tree.zig");
const spec_mod = @import("spec.zig");

/// The siblings after the pending token: the draft distribution's next first tokens and their Markov chains.
pub fn siblings(opts: ln.Options, a: Allocator, st: *ln.St, m: dspark.Markov, p: iface.Proposal, ask: iface.Ask) !void {
    const c = opts.shape.candidates;
    const c0 = p.cand.?[0..c];
    const b0 = p.base.?[0..c];
    var got: usize = 0;
    if (c >= 5 and c0[4] == -2 and !ask.params.sampled) {
        for (0..4) |idx| {
            if (c0[idx] < 0) continue;
            const tok: u32 = @intCast(c0[idx]);
            if (st.n > 0 and tok == st.held[0]) continue;
            if (got >= opts.siblings) break;
            st.sib[got] = .{ .token = tok, .p = @floatCast(b0[idx]) };
            got += 1;
        }
    } else {
        const z0 = try a.alloc(f32, c);
        dspark.markovZ(m, c0, b0, ask.anchor, z0);
        const smp = ask.params.sampling();
        got = try tree.ranked(a, c0, z0, ask.start + 1, smp, st.held[0..1], st.sib[0..opts.siblings]);
    }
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
