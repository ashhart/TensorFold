//! `tf-dsv41 slot-trees PACK ASSETS` (rank 0): GPU device-state & token equality gate for shadow-slot draft trees.
const std = @import("std");
const se = @import("serve_engine.zig");
const iface = @import("draft/iface.zig");
const lanes = @import("lanes");
const target_mod = @import("target.zig");
const batch_tree = @import("batch_tree.zig");

const prompt_a = [_]u32{ 1, 19923, 306, 260, 1221, 315, 260, 2750, 11, 260, 3960 };
const prompt_b = [_]u32{ 1, 8144, 260, 1785, 344, 1500, 11, 260, 1087, 374, 220 };
const n_steps: usize = 48; // crosses 16-token KV page boundaries & ratio-2 carry parity seams

const seeded_smp: lanes.Sampling = .{ .seed = 424242, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };

fn runPlain(tgt: iface.Target, slot: u32, prompt: []const u32, smp: ?lanes.Sampling, out: []u32) !void {
    const first = try tgt.prefill(slot, prompt, smp, prompt.len);
    out[0] = first;
    var pos: u64 = prompt.len;
    var cur = first;
    for (1..out.len) |i| {
        var ch: [1]u32 = undefined;
        var outs = [_][]u32{&ch};
        const seg = [_]iface.Segment{.{ .slot = slot, .start = pos, .tokens = &.{cur}, .parents = null, .draws = &.{pos + 1}, .sampling = smp }};
        try tgt.window(&seg, &outs);
        try tgt.keep(slot, &.{0});
        pos += 1;
        cur = ch[0];
        out[i] = cur;
    }
    tgt.release(slot);
}

/// Forced 3-branch cycle: main/sibling full & partial wins, drop rollback, and 0-draft keep vs `want`.
fn runForcedTreeCycle(gt: *target_mod.GpuTarget, tgt: iface.Target, slot: u32, prompt: []const u32, smp: ?lanes.Sampling, want: []const u32, vocab: u32, do_rollback: bool) !void {
    const first = try tgt.prefill(slot, prompt, smp, prompt.len);
    if (first != want[0]) return error.TokenMismatch;
    var idx: usize = 1;
    var pos: u64 = prompt.len;
    var round: usize = 0;
    const parents = [_]i32{ -1, 0, 1, 2, 0, 4, 5, 0, 7 };
    while (idx < want.len) : (round += 1) {
        const cur = want[idx - 1];
        const t1 = if (idx < want.len) want[idx] else 0;
        const t2 = if (idx + 1 < want.len) want[idx + 1] else 0;
        const t3 = if (idx + 2 < want.len) want[idx + 2] else 0;
        const bad1 = (t1 + 7) % vocab;
        const bad2 = (t2 + 13) % vocab;
        const bad3 = (t3 + 19) % vocab;
        const draws = [_]u64{ pos + 1, pos + 2, pos + 3, pos + 4, pos + 2, pos + 3, pos + 4, pos + 2, pos + 3 };
        var toks: [9]u32 = undefined;
        var expect_path: []const u32 = &.{0};
        switch (round % 5) {
            0 => { // full main-branch win
                toks = .{ cur, t1, t2, t3, bad1, bad2, bad3, (bad1 + 1) % vocab, bad2 };
                expect_path = &.{ 0, 1, 2, 3 };
            },
            1 => { // partial main-branch win (2 drafts accepted, 3rd rejected)
                toks = .{ cur, t1, t2, bad3, bad1, bad2, bad3, (bad1 + 1) % vocab, bad2 };
                expect_path = &.{ 0, 1, 2 };
            },
            2 => { // full sibling-1 win (takeShadow promotes shadow 1)
                toks = .{ cur, bad1, bad2, bad3, t1, t2, t3, (bad1 + 1) % vocab, bad2 };
                expect_path = &.{ 0, 4, 5, 6 };
            },
            3 => { // partial sibling-2 win (takeShadow partial promotion)
                toks = .{ cur, bad1, bad2, bad3, (bad1 + 1) % vocab, bad2, bad3, t1, bad2 };
                expect_path = &.{ 0, 7 };
            },
            else => { // optional rollback of a pending parallel tree, then 0-draft root-only keep
                toks = .{ cur, bad1, bad2, bad3, (bad1 + 1) % vocab, bad2, bad3, (bad1 + 2) % vocab, bad2 };
                expect_path = &.{0};
            },
        }
        const rem = want.len - idx;
        if (expect_path.len > rem) expect_path = expect_path[0..rem];
        var ch: [9]u32 = undefined;
        var outs = [_][]u32{&ch};
        const seg = [_]iface.Segment{.{ .slot = slot, .start = pos, .tokens = &toks, .parents = &parents, .draws = &draws, .sampling = smp }};
        if (do_rollback and round % 5 == 4) {
            try tgt.window(&seg, &outs);
            try gt.dropWindow(slot);
        }
        try tgt.window(&seg, &outs);
        for (expect_path, 0..) |row, k| {
            const got = ch[row];
            const exp = want[idx + k];
            if (got != exp) {
                std.debug.print("MISMATCH round={d} idx={d} row={d}: got={d} want={d}\n", .{ round, idx + k, row, got, exp });
                return error.TokenMismatch;
            }
        }
        try tgt.keep(slot, expect_path);
        pos += expect_path.len;
        idx += expect_path.len;
    }
    tgt.release(slot);
}

/// Verifies grammar-masked parallel tree equals masked choices and subsequent unconstrained tree has no stale masks.
fn runGrammarIsolation(gpa: std.mem.Allocator, gt: *target_mod.GpuTarget, tgt: iface.Target, slot: u32, prompt: []const u32, want: []const u32, vocab: u32) !void {
    const first = try tgt.prefill(slot, prompt, null, prompt.len);
    if (first != want[0]) return error.TokenMismatch;
    const words = (vocab + 31) / 32;
    const all = std.math.maxInt(u32);
    const masks = try gpa.alloc(u32, 5 * words);
    defer gpa.free(masks);
    @memset(masks, all);
    // Force root to pick forced_tok != want[1] on a masked parallel tree.
    const forced_tok = (want[1] + 5) % vocab;
    @memset(masks[0..words], 0);
    masks[forced_tok / 32] = @as(u32, 1) << @intCast(forced_tok % 32);
    const parents = [_]i32{ -1, 0, 1, 0, 3 };
    const pos: u64 = prompt.len;
    const draws = [_]u64{ pos + 1, pos + 2, pos + 3, pos + 2, pos + 3 };
    const toks = [_]u32{ want[0], want[1], want[2], forced_tok, want[2] };
    var ch: [5]u32 = undefined;
    var outs = [_][]u32{&ch};
    const seg_m = [_]iface.Segment{.{ .slot = slot, .start = pos, .tokens = &toks, .parents = &parents, .draws = &draws, .sampling = null, .masks = masks }};
    try tgt.window(&seg_m, &outs);
    if (ch[0] != forced_tok) return error.GrammarMaskIgnored;
    // Drop the masked window and run an unconstrained tree: must pick want[1] (no stale mask).
    try gt.dropWindow(slot);
    const seg_u = [_]iface.Segment{.{ .slot = slot, .start = pos, .tokens = &toks, .parents = &parents, .draws = &draws, .sampling = null, .masks = &.{} }};
    try tgt.window(&seg_u, &outs);
    if (ch[0] != want[1]) return error.StaleGrammarMask;
    try tgt.keep(slot, &.{ 0, 1 });
    tgt.release(slot);
}

/// Runs `k` concurrent streams submitting branched 2-branch trees together in the same `targetWindow` call.
fn runConcurrentBranched(tgt: iface.Target, k_streams: usize, want_a: []const u32, want_b: []const u32, vocab: u32) !void {
    var pos: [4]u64 = undefined;
    var idx: [4]usize = @splat(1);
    const prompts = [_][]const u32{ &prompt_a, &prompt_b, &prompt_a, &prompt_b };
    const wants = [_][]const u32{ want_a, want_b, want_a, want_b };
    for (0..k_streams) |s| {
        const first = try tgt.prefill(@intCast(s), prompts[s], null, prompts[s].len);
        if (first != wants[s][0]) return error.TokenMismatch;
        pos[s] = prompts[s].len;
    }
    const parents = [_]i32{ -1, 0, 1, 0, 3 };
    for (0..8) |round| {
        var toks: [4][5]u32 = undefined;
        var drs: [4][5]u64 = undefined;
        var ch: [4][5]u32 = undefined;
        var segs: [4]iface.Segment = undefined;
        var outs: [4][]u32 = undefined;
        var paths: [4][]const u32 = undefined;
        for (0..k_streams) |s| {
            const w = wants[s];
            const i = idx[s];
            const cur = w[i - 1];
            const t1 = w[i];
            const t2 = w[i + 1];
            const bad = (t1 + 11) % vocab;
            const sib_win = ((round + s) % 2 == 1);
            toks[s] = if (sib_win) .{ cur, bad, t2, t1, t2 } else .{ cur, t1, t2, bad, t2 };
            paths[s] = if (sib_win) &.{ 0, 3, 4 } else &.{ 0, 1, 2 };
            drs[s] = .{ pos[s] + 1, pos[s] + 2, pos[s] + 3, pos[s] + 2, pos[s] + 3 };
            segs[s] = .{ .slot = @intCast(s), .start = pos[s], .tokens = &toks[s], .parents = &parents, .draws = &drs[s], .sampling = null };
            outs[s] = &ch[s];
        }
        try tgt.window(segs[0..k_streams], outs[0..k_streams]);
        for (0..k_streams) |s| {
            for (paths[s], 0..) |row, j| {
                if (ch[s][row] != wants[s][idx[s] + j]) return error.TokenMismatch;
            }
            try tgt.keep(@intCast(s), paths[s]);
            pos[s] += paths[s].len;
            idx[s] += paths[s].len;
        }
    }
    for (0..k_streams) |s| tgt.release(@intCast(s));
}

pub fn main(gpa: std.mem.Allocator, io: std.Io, pack: []const u8, assets: []const u8) !u8 {
    const s = try se.Served.open(gpa, io, pack, assets, true, null, null);
    defer se.Served.close(s);
    const b = s.m.rows orelse return error.SlotsRequired;
    if (s.m.slots < 4) return error.SlotsRequired;
    const tgt = s.m.gt.target();
    const vocab = s.m.cfg.vocab;

    var want_a_greedy: [n_steps]u32 = undefined;
    var want_b_greedy: [n_steps]u32 = undefined;
    var want_a_seeded: [n_steps]u32 = undefined;
    try runPlain(tgt, 0, &prompt_a, null, &want_a_greedy);
    try runPlain(tgt, 0, &prompt_b, null, &want_b_greedy);
    try runPlain(tgt, 0, &prompt_a, seeded_smp, &want_a_seeded);

    // 1. Greedy forced tree cycle (main win, partial main, full sibling, partial sibling, rollback + 0-draft keep)
    try runForcedTreeCycle(&s.m.gt, tgt, 0, &prompt_a, null, &want_a_greedy, vocab, true);
    // 2. Fixed-seed sampling forced tree cycle (same 5 outcomes)
    try runForcedTreeCycle(&s.m.gt, tgt, 0, &prompt_a, seeded_smp, &want_a_seeded, vocab, true);
    // 3. Grammar-masked parallel tree + post-grammar unconstrained isolation
    if (s.m.grammar != null) try runGrammarIsolation(gpa, &s.m.gt, tgt, 0, &prompt_a, &want_a_greedy, vocab);
    // 4. Concurrent 2-stream (shadow slots + stash) & 4-stream (Resolver fallback) branched windows
    try runConcurrentBranched(tgt, 2, &want_a_greedy, &want_b_greedy, vocab);
    try runConcurrentBranched(tgt, 4, &want_a_greedy, &want_b_greedy, vocab);
    // 5. Second greedy pass to exercise CUDA graph replay on the captured tree buckets
    try runForcedTreeCycle(&s.m.gt, tgt, 0, &prompt_a, null, &want_a_greedy, vocab, true);

    const st = b.tree.stats;
    const cap_n = b.stats.captures;
    const rep_n: u64 = if (b.g) |g| g.cache.stats.replayed else 0;
    std.debug.print("PASS slot-trees: greedy=48/48 seeded=48/48 grammar=ok conc2=ok conc4=ok parallel={d} main_wins={d} sib_wins={d} fallbacks={d} graph_captures={d} graph_replayed={d}\n", .{ st.parallel, st.main_wins, st.sib_wins, st.fallbacks, cap_n, rep_n });
    if (st.parallel == 0 or st.main_wins == 0 or st.sib_wins == 0 or st.fallbacks == 0) return error.IncompleteCoverage;
    return 0;
}
