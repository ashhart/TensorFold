//! Several streams' draft trees in one NVFP4 verify pass on a host GPU: tokens, caches, drafter context and pricing.
const std = @import("std");
const lanes = @import("lanes");
const lone = @import("cuda_nvfp4_tree_test.zig");
const fake = @import("cuda_nvfp4_tree_fake_test.zig");
const fk = @import("cuda_q4_fake_kernels_test.zig");
const fwd = @import("cuda_forward.zig");
const layout = @import("cuda_layout.zig");
const tree_mod = @import("cuda_tree.zig");
const be = lanes.backend;
const t = std.testing;
const Rig = lone.Rig;
const vocab = lone.vocab;

/// The real backend, but each chosen slot of a shared round holds a tree grown on its own.
pub const Grower = struct {
    r: *Rig,
    trees: [3]bool = @splat(true),
    vtable: be.Backend.VTable = undefined,
    shared: [4]usize = @splat(0), // passes of several windows, by their trees
    widest: usize = 0,

    var active: *Grower = undefined;

    pub fn backend(g: *Grower) be.Backend {
        var b = g.r.mg.backend();
        g.vtable = b.vtable.*;
        g.vtable.draft = draft;
        g.vtable.verify = verify;
        b.vtable = &g.vtable;
        active = g;
        return b;
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const g = active;
        const graphs = &g.r.engine.graphs;
        const before = graphs.captures + graphs.replays;
        try g.r.mg.backend().vtable.verify(ptr, windows, out);
        if (windows.len < 2) return;
        try t.expectEqual(before, graphs.captures + graphs.replays); // no graph runs a pass of several windows
        var trees: usize = 0;
        for (windows) |w| if (w.parents != null) {
            trees += 1;
            g.widest = @max(g.widest, w.rows());
        };
        g.shared[trees] += 1;
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const g = active;
        const x = &g.r.mg;
        const real = x.backend().vtable;
        if (x.lanes_map.count() == 1) return real.draft(ptr, requests);
        for (requests) |req| {
            const l = x.lanes_map.getPtr(req.stream).?;
            var own = req;
            if (g.trees[l.slot] and req.depth > 0) {
                own.depth = 0;
                try real.draft(ptr, &.{own}); // the kept rows
                own = req;
                own.rows = null;
                const pending = if (req.follow.len > 0) req.follow[req.follow.len - 1] else try real.read(ptr, req.first.?.handle);
                const pos0 = req.position - 1;
                const nodes = x.engine.treeNodes(pos0, req.depth, 15);
                if (nodes > 0) {
                    const dr = &g.r.dr;
                    try dr.runDraftTree(g.r.s, &g.r.w, @intCast(l.slot), pending, pos0, tree_mod.makeParams(pos0, null, nodes), false);
                    l.held_count = try dr.readDraftTree(g.r.s, l.held[0..nodes], l.held_parents[0..nodes]);
                    l.held_is_tree = l.held_count > 0;
                    if (l.held_is_tree) continue;
                }
            }
            try real.draft(ptr, &.{own});
        }
    }
};

/// Shared rounds of 16-row turns, on the family's own prices or on ones that never trim a draft.
pub fn shareRounds(h: *lone.Host, g: *Grower, flat: bool) !void {
    h.e.backend = g.backend();
    h.cfg.base_width = 16;
    if (!flat) return;
    h.cfg.shared_costs.deinit(t.allocator);
    h.cfg.shared_costs = try lanes.allocate.extendCosts(t.allocator, &.{ .{ .width = 1, .ms = 10 }, .{ .width = 128, .ms = 10.01 } }, h.cfg.batch_rows);
}

/// A slot's caches and drafter context hold `text`'s first `len` tokens, each at its own position.
pub fn expectState(r: *const Rig, slot: usize, text: []const u32, len: usize) !void {
    for (0..r.w.config.layers) |li| {
        const slots = r.kv.slotsForLayer(li);
        const full = r.w.config.isFull(li);
        for (if (full) 0 else len -| r.w.config.sliding_window..len) |p| {
            const at = (if (full) p else p % slots) * 128;
            for ([_]u64{ r.kv.kPtr(slot, li), r.kv.vPtr(slot, li) }) |cache| try t.expectEqual(text[p], fk.ptrAs(u16, cache)[at]);
            try t.expectEqual(p, fk.ptrAs(u16, r.kv.kPtr(slot, li))[at + 1]);
        }
    }
    const ring = r.dr.ring_size;
    for (len -| ring..len) |p| try t.expectEqual(text[p], r.gpu.context[slot][p % ring]);
    try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
    try t.expectEqual(@as(usize, 0), r.gpu.overwritten);
}

fn reply(prompt: []const u32, max_new: u32) !lanes.Stream {
    return lanes.Stream.init(t.allocator, .{ .id = "reply", .prompt = prompt, .max_new = max_new });
}

test "muse_glimmer paired trees: replies equal the serial tokens past ring wraps, for every mix, slot order and price" {
    const p0 = lone.promptOf(40, 3);
    const p1 = lone.promptOf(51, 11);
    const want0 = try lone.serial(&p0, 100);
    defer t.allocator.free(want0);
    const want1 = try lone.serial(&p1, 100);
    defer t.allocator.free(want1);
    for ([_]bool{ false, true }) |swapped| for ([_][3]bool{ .{ true, true, false }, .{ true, false, false }, .{ false, true, false } }) |trees| {
        for ([_]fake.Shape{ .branches, .mixed }) |shape| for ([_]bool{ false, true }) |flat| {
            // a 32-row chunk's ring is 56 slots long, so both replies cross its end twice
            const r = try Rig.init(.{ .graphs = swapped, .shares = true });
            defer r.deinit();
            r.gpu.refs = .{ want0, want1, &.{}, &.{} };
            r.gpu.shape = shape;
            var h: lone.Host = undefined;
            try h.init(r);
            defer h.deinit();
            var g: Grower = .{ .r = r, .trees = trees };
            try shareRounds(&h, &g, flat);
            var s0 = try reply(&p0, 90);
            defer s0.deinit(t.allocator);
            var s1 = try reply(&p1, 80);
            defer s1.deinit(t.allocator);
            r.mg.free_slots[0] = !swapped;
            try h.e.addStream(&s0);
            r.mg.free_slots[0] = swapped;
            try h.e.addStream(&s1);
            r.gpu.overwritten = 0; // a prompt's chunks follow each other without a wait, as they always have
            while (!s0.finished and !s1.finished) {
                try h.e.step();
                for ([_]*lanes.Stream{ &s0, &s1 }, [_][]const u32{ want0, want1 }) |s, want| {
                    const l = r.mg.lanes_map.getPtr(s) orelse continue;
                    try expectState(r, l.slot, want, @intCast(l.len));
                }
            }
            while (!s0.finished or !s1.finished) try h.e.step();
            try t.expectEqualSlices(u32, want0[p0.len..][0..90], s0.emitted());
            try t.expectEqualSlices(u32, want1[p1.len..][0..80], s1.emitted());
            const both = trees[0] and trees[1];
            if (shape == .branches) try t.expect(g.shared[if (both) 2 else 1] > 5);
            if (flat and shape == .branches) try t.expectEqual(@as(usize, 16), g.widest);
        };
    };
}

test "muse_glimmer paired trees: a third stream fills and joins while two trees are held" {
    const p = [_][40]u32{ lone.promptOf(40, 3), lone.promptOf(40, 11), lone.promptOf(40, 19) };
    const lens = [_]usize{ 40, 33, 37 };
    var want: [3][]u32 = undefined;
    for (&want, p, lens) |*w, x, n| w.* = try lone.serial(x[0..n], 90);
    defer for (want) |w| t.allocator.free(w);
    for ([_]bool{ false, true }) |third| {
        const r = try Rig.init(.{ .streams = 3, .chunk = 64, .graphs = true, .shares = true });
        defer r.deinit();
        r.gpu.refs = .{ want[0], want[1], want[2], &.{} };
        var h: lone.Host = undefined;
        try h.init(r);
        defer h.deinit();
        var g: Grower = .{ .r = r, .trees = .{ true, true, third } };
        try shareRounds(&h, &g, true);
        var s: [3]lanes.Stream = undefined;
        for (&s, p[0..], lens) |*x, *prompt, n| x.* = try reply(prompt[0..n], 80);
        defer for (&s) |*x| x.deinit(t.allocator);
        try h.e.addStream(&s[0]);
        try h.e.addStream(&s[1]);
        for (0..3) |_| try h.e.step();
        try t.expect(s[0].next.?.parents != null and s[1].next.?.parents != null);
        try h.e.addStream(&s[2]);
        try t.expect(s[0].next.?.parents != null and s[1].next.?.parents != null);
        while (!s[0].finished or !s[1].finished or !s[2].finished) {
            try h.e.step();
            for (&s, want) |*x, w| if (r.mg.lanes_map.getPtr(x)) |l| try expectState(r, l.slot, w, @intCast(l.len));
        }
        for (&s, want, lens) |*x, w, n| try t.expectEqualSlices(u32, w[n..][0..80], x.emitted());
        try t.expect(g.shared[if (third) 3 else 2] > 3);
    }
}

/// A hand-fed window after a reply's first `at` tokens, its two right drafts at rows that need moving or do not.
pub const Hand = struct {
    pub const Kind = enum { chain, in_place, moved };
    rows: [6]u32 = undefined,
    parents: []const i32,
    path: []const u32,
    positions: [6]u64 = undefined,
    sampled: [6]u32 = undefined,
    drafts: [5]u32 = undefined,

    pub fn window(h: *Hand, s: *lanes.Stream, text: []const u32, at: usize, kind: Kind) !be.Window {
        const a = text[at + 1];
        const b = text[at + 2];
        const no = (a + b + 7) % vocab;
        h.rows = switch (kind) {
            .chain => .{ text[at], a, b, 0, 0, 0 },
            .in_place => .{ text[at], a, b, no, (a + 1) % vocab, 0 },
            .moved => .{ text[at], (a + 1) % vocab, a, no, (b + 1) % vocab, b },
        };
        h.parents = switch (kind) {
            .chain => &.{ -1, 0, 1 },
            .in_place => &.{ -1, 0, 1, 2, 0 },
            .moved => &.{ -1, 0, 0, 1, 2, 2 },
        };
        h.path = if (kind == .moved) &.{ 0, 2, 5 } else &.{ 0, 1, 2 };
        const n = h.parents.len;
        const depths = try lanes.accept.depths(t.allocator, h.parents);
        defer t.allocator.free(depths);
        for (h.positions[0..n], depths) |*x, d| x.* = at + 1 + d;
        return .{ .stream = s, .pending = h.rows[0], .held = 0, .tokens = h.rows[1..n], .parents = if (kind == .chain) null else h.parents, .positions = h.positions[0..n] };
    }
};

test "muse_glimmer paired trees: either window's kept path compacts inside its own rows, in either order" {
    const kinds = std.enums.values(Hand.Kind);
    var prompts = [_][30]u32{ lone.promptOf(30, 3), lone.promptOf(30, 11) };
    const lens = [_]usize{ 30, 23 };
    var want: [2][]u32 = undefined;
    for (&want, &prompts, lens) |*w, *x, n| w.* = try lone.serial(x[0..n], 80);
    defer for (want) |w| t.allocator.free(w);
    const r = try Rig.init(.{ .shares = true });
    defer r.deinit();
    const b = r.mg.backend();
    var s: [2]lanes.Stream = undefined;
    for (&s, &prompts, lens) |*x, *prompt, n| x.* = try lanes.Stream.init(t.allocator, .{ .id = "hand", .prompt = prompt[0..n], .max_new = 80 });
    defer for (&s) |*x| x.deinit(t.allocator);
    for (&s) |*x| try b.vtable.prefill(b.ptr, x);
    for (0..2) |turn| for (kinds) |k0| for (kinds) |k1| {
        var hands: [2]Hand = .{ .{ .parents = &.{}, .path = &.{} }, .{ .parents = &.{}, .path = &.{} } };
        var windows: [2]be.Window = undefined;
        var out: [2]be.Verified = undefined;
        for (&hands, &windows, &out, &s, want, [_]Hand.Kind{ k0, k1 }) |*h, *w, *o, *x, text, kind| {
            w.* = try h.window(x, text, @intCast(r.mg.lanes_map.getPtr(x).?.len), kind);
            o.* = .{ .sampled = h.sampled[0..w.rows()], .drafts = h.drafts[0 .. w.rows() - 1] };
        }
        try b.vtable.verify(b.ptr, &windows, &out);
        for (hands, windows, out) |h, w, o| {
            const tokens = h.rows[0..w.rows()];
            const path = try lanes.accept.acceptPath(t.allocator, tokens, h.parents, o.sampled);
            defer t.allocator.free(path);
            try t.expectEqualSlices(u32, h.path, path);
        }
        for ([_]usize{ turn, 1 - turn }) |i| try b.vtable.keep(b.ptr, windows[i..][0..1], &.{hands[i].path});
        for (&s, want) |*x, text| {
            const l = r.mg.lanes_map.getPtr(x).?;
            try expectState(r, l.slot, text, @intCast(l.len));
        }
    };
    for (&s) |*x| b.release(x);
}

test "muse_glimmer paired trees: each chain launches its own writer, masks and base; one lone tree keeps its own" {
    const r = try Rig.init(.{ .streams = 3 });
    defer r.deinit();
    const sc = &r.engine.sc;
    const parents = [_]i32{ -1, 0, 0, 2 };
    const chains = [_]fwd.Chain{
        .{ .slot = 1, .p0 = 60, .tokens = &.{ 1, 2, 3, 4 }, .parents = &parents },
        .{ .slot = 0, .p0 = 50, .tokens = &.{ 5, 6, 7 } },
        .{ .slot = 2, .p0 = 70, .tokens = &.{ 8, 9 }, .parents = parents[0..2] },
    };
    try r.engine.forwardChains(&chains, 0, 9);
    const log = r.gpu.log.items;
    try t.expectEqual(2 + 3 * (4 + 2 + 4), log.len);
    for (0..3) |li| {
        var at = log[1 + li * 10 ..][0..10];
        for (chains, [_]u64{ 0, 4, 7 }, 0..) |c, off, i| {
            const n: usize = if (c.parents != null) 4 else 2;
            const attn = at[n - 1];
            const tree: [2]u64 = if (n == 4) .{ sc.tree_masks + 2 * off, sc.tree_base_dev + 8 * i } else .{ 0, 0 };
            try t.expectEqualSlices(u64, &.{ sc.positions + 8 * off, tree[0], tree[1] }, attn.args[8..11]);
            try t.expectEqualSlices(u64, &.{ sc.gate + 512 * off, sc.attn_out + 512 * off }, attn.args[3..5]);
            try t.expectEqual(if (n == 4) fake.Op.kv_rows else .rope, at[n - 2].op);
            if (n == 4) try t.expectEqualSlices(u64, &.{ sc.k + 256 * off, sc.v + 256 * off, r.kv.kPtr(c.slot, li), r.kv.vPtr(c.slot, li), tree[1] }, at[2].args[0..5]);
            for (at[0 .. n - 1]) |x| try t.expectEqual(c.tokens.len, x.grid_x);
            at = at.ptr[n..][0..10];
        }
    }
    try t.expectEqualSlices(i64, &.{ 60, 61, 61, 62, 50, 51, 52, 70, 71 }, r.engine.host_pos[0..9]);
    // a pass uploads its own rows' ids, positions and masks, and a base for each chain
    const uploads = &r.gpu.uploads;
    for (uploads.items[uploads.items.len - 4 ..], [_]usize{ 18, 24, 36, 72 }) |u, bytes| try t.expectEqual(bytes, u.len);
    try r.engine.forwardTree(1, 60, chains[0].tokens, &parents);
    for (uploads.items[uploads.items.len - 4 ..], [_]usize{ 16, 32, 8, 8 }) |u, bytes| try t.expectEqual(bytes, u.len);
    // one tree given as a chain is the lone tree's pass, its graph included
    r.engine.use_graphs = true;
    r.engine.graphs.enabled = true;
    try r.engine.forwardChains(chains[0..1], 0, 4);
    try r.engine.forwardTree(1, 60, chains[0].tokens, &parents);
    try t.expectEqual(@as(u64, 1), r.engine.graphs.captures);
    try t.expectEqual(@as(u64, 1), r.engine.graphs.replays);
}

test "muse_glimmer paired trees: 64 streams' trees fill a 128-row pass, and the last one's path compacts" {
    const r = try Rig.init(.{ .streams = 64, .context = 64, .chunk = 128 });
    defer r.deinit();
    const tokens = [_]u32{ 11, 12, 13 };
    const parents = [_]i32{ -1, 0, 0 };
    var chains: [64]fwd.Chain = undefined;
    for (&chains, 0..) |*c, i| c.* = .{ .slot = i, .p0 = 0, .tokens = &.{ 7, 8 } };
    try r.engine.forwardChains(&chains, 0, 128);
    for (&chains, 0..) |*c, i| {
        const n: usize = if (i < 62) 2 else if (i == 62) 1 else 3;
        c.* = .{ .slot = i, .p0 = 1 + i % 2, .tokens = tokens[0..n], .parents = parents[0..n] };
    }
    try r.engine.forwardChains(&chains, 0, 128);
    try r.engine.compactTreePath(63, 2, 125, 3, &.{ 0, 2 });
    try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
    for (0..r.w.config.layers) |li| for ([_]u32{ 7, 8, 11, 13 }, 0..) |want, p| try t.expectEqual(want, fk.ptrAs(u16, r.kv.kPtr(63, li))[p * 128]);
    const tap = r.gpu.taps.?;
    try t.expectEqualSlices(u16, &.{ 13, 3 }, fk.ptrAs(u16, tap.at)[126 * tap.elems ..][0..2]);
    try t.expectEqualSlices(i64, &.{ 2, 3 }, fk.ptrAs(i64, r.engine.sc.positions)[125..127]);
}

test "muse_glimmer paired trees: a pass refuses trees it cannot hold, and Q4 and EXL3 any beside another window" {
    const wide: [17]u32 = @splat(1);
    const fan = [_]i32{-1} ++ @as([16]i32, @splat(0));
    const chain: fwd.Chain = .{ .slot = 0, .p0 = 40, .tokens = &.{ 1, 2 } };
    for (std.enums.values(lone.Format)) |format| {
        const r = try Rig.init(.{ .format = format, .shares = true });
        defer r.deinit();
        const nvfp4 = format == .nvfp4;
        const two = [_]fwd.Chain{ chain, .{ .slot = 1, .p0 = 60, .tokens = &.{ 1, 2 }, .parents = &.{ -1, 0 } } };
        try t.expectEqual(nvfp4, r.mg.facts().shared_trees);
        try t.expectEqual(nvfp4, r.mg.facts().shared_tree_chances);
        try t.expectEqual(nvfp4, r.mg.backend().vtable.probabilities != null);
        if (!nvfp4) {
            try t.expectError(error.ChainsOnly, r.engine.forwardChains(&two, 0, 4));
            try expectChainsOnly(r);
            continue;
        }
        try t.expectError(error.BadWindow, r.engine.forwardChains(&.{ chain, .{ .slot = 1, .p0 = 60, .tokens = &wide, .parents = &fan } }, 0, 19));
        try t.expectError(error.BadWindow, r.engine.forwardChains(&.{ chain, .{ .slot = 1, .p0 = 60, .tokens = &.{ 1, 2 }, .parents = &.{-1} } }, 0, 4));
        try t.expectError(error.BadWindow, r.engine.forwardChains(two[1..], 1, 1));
        try t.expectError(error.BadWindow, r.engine.forwardChainsWithOptions(&two, 0, 4, .{ .write_taps = false }));
        r.engine.prompt_pass = true;
        try t.expectError(error.BadWindow, r.engine.forwardChains(&two, 0, 4));
        r.engine.prompt_pass = false;
        r.engine.tree_ops = null;
        try t.expectError(error.BadWindow, r.engine.forwardChains(&two, 0, 4));
        try t.expect(!r.mg.facts().shared_trees);
    }
}

/// A shared verify of a chain and a tree is refused before it runs.
pub fn expectChainsOnly(r: *Rig) !void {
    var s: [2]lanes.Stream = undefined;
    for (&s, 0..) |*x, i| {
        x.sampling = null;
        try r.mg.lanes_map.put(t.allocator, x, .{ .slot = i, .len = 40, .last_logits = 0 });
    }
    var sampled: [2][2]u32 = undefined;
    var drafts: [2][1]u32 = undefined;
    const windows = [_]be.Window{
        .{ .stream = &s[0], .pending = 1, .held = 0, .tokens = &.{2}, .parents = null, .positions = &.{ 41, 42 } },
        .{ .stream = &s[1], .pending = 1, .held = 0, .tokens = &.{2}, .parents = &.{ -1, 0 }, .positions = &.{ 41, 42 } },
    };
    var out = [_]be.Verified{ .{ .sampled = &sampled[0], .drafts = &drafts[0] }, .{ .sampled = &sampled[1], .drafts = &drafts[1] } };
    const b = r.mg.backend();
    try t.expectError(error.ChainsOnly, b.vtable.verify(b.ptr, &windows, &out));
    for (&s) |*x| {
        r.mg.lanes_map.getPtr(x).?.rows.deinit(t.allocator);
        _ = r.mg.lanes_map.remove(x);
    }
}
