//! Structured output on Metal: capability, first_mask, window/tree masks, early skip, steps, logprobs and cache.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fs = @import("fixture_serve.zig");
const sv = @import("serve_test.zig");

const lanes = host.lanes;
const iface = host.iface;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const seed = 71;

fn makeMask(vocab: usize, phase: usize, step: usize, out: []u32) void {
    @memset(out, 0);
    for (0..vocab) |t| if ((t + phase + step * 3) % 5 == 0) {
        out[t / 32] |= @as(u32, 1) << @intCast(t % 32);
    };
}

test "dsv41 metal structured output: capability, window/tree masks, early skip, steps, logprobs and cache" {
    const m = try fs.open(gpa, io, seed, .{ .slots = 2, .drafts = true, .cache_bytes = 16 << 20, .early = true });
    defer fs.close(m);
    const vocab: usize = m.t.env.c.vocab;
    const words = (vocab + 31) / 32;
    const prompt = try sv.ids(72, 11);
    defer gpa.free(prompt);

    // 1. Served engine advertises structured output capability
    const m_srv = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = true });
    const srv = try sv.Served.open(gpa, io, m_srv.model(), ".", null);
    defer sv.Served.close(srv);
    try testing.expect(srv.engine().info().capability(.structures));
    try testing.expect(m.t.target().masks());

    // 2. Greedy + sampled: multi-row window masks & early skip match 1-row serial masked decode
    const tgt = m.t.target();
    const samps = [_]?lanes.Sampling{ null, .{ .seed = 42, .temperature = 0.8, .top_k = 20, .top_p = 0.9 } };
    const m0 = try gpa.alloc(u32, words);
    defer gpa.free(m0);
    const m_win = try gpa.alloc(u32, 4 * words);
    defer gpa.free(m_win);
    for (samps, 0..) |smp, si| {
        makeMask(vocab, si + 1, 0, m0);
        try tgt.firstMask(0, m0);
        const first = try tgt.prefill(0, prompt, smp, prompt.len);
        try testing.expect(lanes.grammar.allows(m0, first));

        // Serial reference: 4 single-row masked steps
        var serial_toks: [5]u32 = undefined;
        serial_toks[0] = first;
        for (0..4) |r| {
            const rm = m_win[r * words ..][0..words];
            makeMask(vocab, si + 1, r + 1, rm);
            var out: [1]u32 = undefined;
            var outs = [_][]u32{&out};
            const pos: u64 = prompt.len + r;
            const tok = [_]u32{serial_toks[r]};
            const dr = [_]u64{pos + 1};
            try tgt.window(&.{.{ .slot = 0, .start = pos, .tokens = &tok, .parents = null, .draws = &dr, .sampling = smp, .masks = rm }}, &outs);
            try testing.expect(lanes.grammar.allows(rm, out[0]));
            serial_toks[r + 1] = out[0];
        }
        tgt.release(0);

        // 4-row masked window on slot 0 (with early armed: must skip early GPU chain, still match serial!)
        try tgt.firstMask(0, m0);
        try testing.expectEqual(first, try tgt.prefill(0, prompt, smp, prompt.len));
        const q_before = m.early.?.stats.queued;
        m.early.?.arm(0, prompt.len, 4, smp != null);
        var win_out: [4]u32 = undefined;
        var win_outs = [_][]u32{&win_out};
        const dr4 = [_]u64{ prompt.len + 1, prompt.len + 2, prompt.len + 3, prompt.len + 4 };
        try tgt.window(&.{.{ .slot = 0, .start = prompt.len, .tokens = serial_toks[0..4], .parents = null, .draws = &dr4, .sampling = smp, .masks = m_win }}, &win_outs);
        try testing.expectEqual(q_before, m.early.?.stats.queued); // masked window skipped early GPU pick
        try testing.expectEqualSlices(u32, serial_toks[1..5], &win_out);
        tgt.release(0);

        // Tree window with per-row masks: root (row 0) + main child (row 1) + sibling (row 2)
        try tgt.firstMask(0, m0);
        try testing.expectEqual(first, try tgt.prefill(0, prompt, smp, prompt.len));
        const sib_tok: u32 = (serial_toks[1] + 1) % @as(u32, @intCast(vocab));
        const tree_toks = [_]u32{ serial_toks[0], serial_toks[1], sib_tok };
        const parents = [_]i32{ -1, 0, 0 };
        const tdraws = [_]u64{ prompt.len + 1, prompt.len + 2, prompt.len + 2 };
        const tmasks = try gpa.alloc(u32, 3 * words);
        defer gpa.free(tmasks);
        @memcpy(tmasks[0..words], m_win[0..words]);
        @memcpy(tmasks[words .. 2 * words], m_win[words .. 2 * words]);
        makeMask(vocab, si + 9, 2, tmasks[2 * words .. 3 * words]);
        var tout: [3]u32 = undefined;
        var touts = [_][]u32{&tout};
        try tgt.window(&.{.{ .slot = 0, .start = prompt.len, .tokens = &tree_toks, .parents = &parents, .draws = &tdraws, .sampling = smp, .masks = tmasks }}, &touts);
        try testing.expectEqual(serial_toks[1], tout[0]);
        try testing.expectEqual(serial_toks[2], tout[1]);
        try testing.expect(lanes.grammar.allows(tmasks[2 * words .. 3 * words], tout[2]));
        tgt.release(0);
    }

    // 3. Piecewise prompt (begin/piece/finish) + scoredPrompt + prompt cache isolation
    const m_iso = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = 16 << 20 });
    defer fs.close(m_iso);
    const iso = m_iso.t.target();
    const unmasked = try iso.prefill(0, prompt, null, prompt.len);
    iso.release(0);

    const m_iso2 = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false, .cache_bytes = 16 << 20 });
    defer fs.close(m_iso2);
    const iso2 = m_iso2.t.target();
    const forced: u32 = if (unmasked == 1) 2 else 1;
    const only = try gpa.alloc(u32, words);
    defer gpa.free(only);
    @memset(only, 0);
    only[forced / 32] |= @as(u32, 1) << @intCast(forced % 32);

    // Scored piecewise prompt under first_mask: returns forced token, caches unmasked logits
    const begun = try iso2.begin(0, prompt);
    try iso2.piece(0, prompt, begun.at, 32, false);
    try iso2.firstMask(0, only);
    var lp_row: lanes.logprob.Row = undefined;
    const got_forced = try iso2.scoredPrompt(0, prompt, null, prompt.len, 5, &lp_row, true);
    try testing.expectEqual(forced, got_forced);
    try testing.expectEqual(forced, lp_row.token);
    try testing.expectEqual(unmasked, lp_row.ids[0]); // raw unmasked top-1 preserved in logprobs
    iso2.release(0);

    // Cached hit without mask must return the unmasked token (prompt cache not polluted)
    try testing.expectEqual(unmasked, try iso2.prefill(0, prompt, null, prompt.len));
    try testing.expect(m_iso2.t.stats.hits >= 1);
    iso2.release(0);
}
