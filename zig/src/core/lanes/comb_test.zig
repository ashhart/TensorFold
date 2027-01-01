//! Comb pricing and end-to-end lane-engine verification tests: greedy, sampled, 1 & 8 streams, wrong leaf, KV iso.
const std = @import("std");
const Allocator = std.mem.Allocator;
const comb = @import("comb.zig");
const accept = @import("accept.zig");
const be = @import("backend.zig");
const Config = @import("config.zig").Config;
const Model = @import("config.zig").Model;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const Drafted = @import("drafted.zig").Drafted;
const dr = @import("drafter.zig");
const fake = @import("fake.zig");
const Stream = @import("stream.zig").Stream;
const Held = @import("stream.zig").Held;
const Sampling = @import("sampling.zig").Sampling;
const SuffixLookup = @import("proposer.zig").SuffixLookup;
const t = std.testing;

const gpa = std.testing.allocator;
const keyed: Sampling = .{ .seed = 23, .temperature = 1.0, .top_k = 0, .top_p = 0.9 };
const base_prompt = [_]u32{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4 };

const flat_costs = blk: {
    var c: [16]Cost = undefined;
    for (&c, 1..) |*entry, w| entry.* = .{ .width = @intCast(w), .ms = 10.0 + 0.15 * @as(f64, @floatFromInt(w - 1)) };
    break :blk c;
};

/// Wraps `fake.Fake` to expose full verify-window tap rows (including runner-up leaf rows) while keeping trimmed.
const CombTarget = struct {
    gpa: Allocator,
    inner: fake.Fake,
    windows: std.AutoHashMapUnmanaged(*Stream, Window) = .empty,
    comb_windows: usize = 0,
    chain_windows: usize = 0,

    const Window = struct { start: u64 = 0, tokens: []u32 = &.{} };

    fn init(a: Allocator, probe_prompt: usize) CombTarget {
        return .{ .gpa = a, .inner = .{ .gpa = a, .probe_prompt = probe_prompt } };
    }

    fn deinit(ct: *CombTarget) void {
        var it = ct.windows.valueIterator();
        while (it.next()) |w| if (w.tokens.len > 0) ct.gpa.free(w.tokens);
        ct.windows.deinit(ct.gpa);
        ct.inner.deinit();
    }

    fn backend(ct: *CombTarget) be.Backend {
        return .{ .ptr = ct, .chunk_invariant = true, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{
        .prefill = prefillFn,
        .first = firstFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .features = featuresFn,
        .release = releaseFn,
    };

    fn self(ptr: *anyopaque) *CombTarget {
        return @ptrCast(@alignCast(ptr));
    }

    fn prefillFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        return self(ptr).inner.backend().prefill(s);
    }
    fn firstFn(ptr: *anyopaque, s: *Stream, pos: u64) anyerror!u64 {
        return self(ptr).inner.backend().first(s, pos);
    }
    fn queueFn(ptr: *anyopaque, s: *Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        return self(ptr).inner.backend().queue(s, feed, pos);
    }
    fn readFn(ptr: *anyopaque, h: u64) anyerror!u32 {
        return self(ptr).inner.backend().read(h);
    }
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const ct = self(ptr);
        for (windows) |w| {
            if (w.parents) |ps| {
                if (accept.isChain(ps)) ct.chain_windows += 1 else ct.comb_windows += 1;
            } else ct.chain_windows += 1;
            const gop = try ct.windows.getOrPut(ct.gpa, w.stream);
            if (gop.found_existing and gop.value_ptr.tokens.len > 0) ct.gpa.free(gop.value_ptr.tokens);
            const start: u64 = if (ct.inner.cache(w.stream)) |c| c.len else 0;
            const toks = try ct.gpa.alloc(u32, 1 + w.tokens.len);
            toks[0] = w.pending;
            @memcpy(toks[1..], w.tokens);
            gop.value_ptr.* = .{ .start = start, .tokens = toks };
        }
        return ct.inner.backend().verify(windows, out);
    }
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        return self(ptr).inner.backend().keep(windows, paths);
    }
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        return self(ptr).inner.backend().draft(requests);
    }
    fn featuresFn(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const ct = self(ptr);
        if (ct.windows.get(s)) |w| {
            if (w.tokens.len >= count and start == w.start) {
                return .{ .buffer = @intFromPtr(w.tokens.ptr), .offset = 0, .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
            }
        }
        return ct.inner.backend().features(s, taps, start, count);
    }
    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const ct = self(ptr);
        if (ct.windows.fetchRemove(s)) |kv| if (kv.value.tokens.len > 0) ct.gpa.free(kv.value.tokens);
        ct.inner.backend().release(s);
    }
};

/// External comb drafter feeding `lanes.comb.plan` through `lanes.Drafted` into shared lane verification.
const CombDrafter = struct {
    const Mode = enum {
        hit_leaf,
        wrong_leaf,
        chain_only,
    };

    const Lane = struct {
        history: std.ArrayList(u32) = .empty,
        tree: ?comb.accept_tree = null,
    };

    gpa: Allocator,
    mode: Mode,
    lanes: std.AutoHashMapUnmanaged(*Stream, Lane) = .empty,
    leaves_absorbed: usize = 0,

    const tap_layers = [_]u32{ 1, 2 };

    fn deinit(d: *CombDrafter) void {
        var it = d.lanes.valueIterator();
        while (it.next()) |l| {
            l.history.deinit(d.gpa);
            if (l.tree) |tr| {
                d.gpa.free(tr.tokens);
                d.gpa.free(tr.parents);
            }
        }
        d.lanes.deinit(d.gpa);
    }

    fn clearTree(d: *CombDrafter, l: *Lane) void {
        if (l.tree) |tr| {
            d.gpa.free(tr.tokens);
            d.gpa.free(tr.parents);
            l.tree = null;
        }
    }

    fn drafter(d: *CombDrafter) dr.Drafter {
        return .{
            .kind = "DFlash2-comb",
            .ptr = d,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
                .tree = treeFn,
                .chances = chancesFn,
            },
        };
    }

    fn self(ptr: *anyopaque) *CombDrafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &tap_layers;
    }

    fn factsFn(_: *anyopaque) dr.Facts {
        return .{
            .fixed_block = true,
            .depth = 6,
            .step_ms = 0.2,
            .plain_guard = false,
            .batched = true,
            .tree_nodes = 12,
            .chances = true,
            .window_costs = &flat_costs,
            .lane_costs = &flat_costs,
            .shared_costs = &flat_costs,
        };
    }

    fn openFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        const d = self(ptr);
        try d.lanes.put(d.gpa, s, .{});
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const d = self(ptr);
        if (d.lanes.fetchRemove(s)) |kv| {
            var l = kv.value;
            l.history.deinit(d.gpa);
            d.clearTree(&l);
        }
    }

    fn absorbFn(ptr: *anyopaque, items: []const dr.Absorb) anyerror!void {
        const d = self(ptr);
        for (items) |it| {
            const l = d.lanes.getPtr(it.stream) orelse return error.UnknownStream;
            const rows: [*]const u32 = @ptrFromInt(it.features.buffer + it.features.offset);
            l.history.shrinkRetainingCapacity(@intCast(it.start));
            if (it.rows) |picked| {
                d.leaves_absorbed += 1;
                for (picked) |r| try l.history.append(d.gpa, rows[r]);
            } else {
                try l.history.appendSlice(d.gpa, rows[0..it.features.rows]);
            }
            d.clearTree(l);
        }
    }

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = self(ptr);
        for (items) |it| {
            const l = d.lanes.getPtr(it.stream) orelse return error.UnknownStream;
            d.clearTree(l);
            const budget: usize = @min(it.depth, 12);
            if (budget == 0) continue;
            const depth: usize = if (d.mode == .chain_only) @min(budget, 6) else @max(@as(usize, 1), @min(budget / 2, 6));
            var ctx: std.ArrayList(u32) = .empty;
            defer ctx.deinit(d.gpa);
            try ctx.appendSlice(d.gpa, l.history.items);
            try ctx.append(d.gpa, it.pending);
            var chain: [6]u32 = undefined;
            var seconds: [6]u32 = undefined;
            for (0..depth) |i| {
                const want = fake.next(ctx.items, it.sampling, ctx.items.len);
                const wrong_a: u32 = (want + 1) % fake.vocab;
                const wrong_b: u32 = (want + 2) % fake.vocab;
                switch (d.mode) {
                    .hit_leaf => {
                        chain[i] = if (i == 0) wrong_a else want;
                        seconds[i] = if (i == 0) want else wrong_b;
                    },
                    .wrong_leaf => {
                        chain[i] = wrong_a;
                        seconds[i] = wrong_b;
                    },
                    .chain_only => {
                        chain[i] = want;
                        seconds[i] = wrong_a;
                    },
                }
                try ctx.append(d.gpa, want);
            }
            const tree = switch (d.mode) {
                .chain_only => blk: {
                    const cr = [_]f64{ 0.96, 0.96, 0.96, 0.96, 0.96, 0.96 };
                    const lr = [_]f64{ 0.01, 0.01, 0.01, 0.01, 0.01, 0.01 };
                    break :blk try comb.planPriced(d.gpa, chain[0..depth], seconds[0..depth], cr[0..depth], lr[0..depth], depth, &flat_costs, 0.2);
                },
                else => try comb.plan(d.gpa, chain[0..depth], seconds[0..depth], budget),
            };
            l.tree = tree;
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = self(ptr);
        for (streams, out) |s, o| {
            const l = d.lanes.getPtr(s) orelse return error.UnknownStream;
            const tr = l.tree orelse return error.DraftHeldFewer;
            if (o.len > tr.tokens.len) return error.DraftHeldFewer;
            @memcpy(o, tr.tokens[0..o.len]);
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, a: Allocator) anyerror!?Held {
        const d = self(ptr);
        const l = d.lanes.getPtr(s) orelse return null;
        const tr = l.tree orelse return null;
        const toks = try a.dupe(u32, tr.tokens);
        errdefer a.free(toks);
        const pars = try a.dupe(i32, tr.parents);
        return .{ .count = @intCast(toks.len), .tokens = toks, .parents = pars };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = self(ptr);
        const l = d.lanes.getPtr(s) orelse return false;
        const tr = l.tree orelse return false;
        if (out.len < tr.tokens.len) return false;
        @memset(out[0..tr.tokens.len], 0.5);
        return true;
    }
};

fn serialDecode(prompt: []const u32, max_new: u32, sampling: ?Sampling) ![]u32 {
    var h: std.ArrayList(u32) = .empty;
    defer h.deinit(gpa);
    try h.appendSlice(gpa, prompt);
    while (h.items.len - prompt.len < max_new) {
        try h.append(gpa, fake.next(h.items, sampling, h.items.len));
    }
    return gpa.dupe(u32, h.items[prompt.len..]);
}

test "comb: serial target tokens survive every rejection and runner-up leaf" {
    const a = t.allocator;
    const chain = [_]u32{ 10, 20, 30, 40 };
    const seconds = [_]u32{ 11, 21, 31, 41 };
    const tree = try comb.plan(a, &chain, &seconds, 8);
    defer a.free(tree.tokens);
    defer a.free(tree.parents);
    const parents = try accept.rowParents(a, tree.tokens.len + 1, tree.parents);
    defer a.free(parents);
    var tokens: [9]u32 = undefined;
    tokens[0] = 1;
    @memcpy(tokens[1..], tree.tokens);
    for (0..chain.len + 1) |stop| {
        for ([_]bool{ false, true }) |runner_up| {
            var picks: [9]u32 = @splat(99);
            for (0..stop) |depth| picks[depth] = chain[depth];
            if (stop < chain.len) picks[stop] = if (runner_up) seconds[stop] else 98;
            const path = try accept.acceptPath(a, &tokens, parents, &picks);
            defer a.free(path);
            const took_leaf = runner_up and stop < chain.len;
            try t.expectEqual(1 + stop + @as(usize, @intFromBool(took_leaf)), path.len);
            for (path[1..], 0..) |row, depth| {
                const serial = if (depth < stop) chain[depth] else seconds[depth];
                try t.expectEqual(serial, accept.targetPick(&picks, parents, row));
                try t.expectEqual(serial, tokens[row]);
            }
            try t.expectEqual(if (took_leaf or stop == chain.len) @as(u32, 99) else @as(u32, 98), picks[path[path.len - 1]]);
        }
    }
}

test "comb: pricing keeps plain chain on high-rate streams and trades deep rows for leaves on lower-rate streams" {
    const chain = [_]u32{ 10, 20, 30, 40, 50, 60 };
    const seconds = [_]u32{ 11, 21, 31, 41, 51, 61 };
    const code_cr = [_]f64{ 0.95, 0.95, 0.95, 0.95, 0.95, 0.95 };
    const code_lr = [_]f64{ 0.02, 0.02, 0.02, 0.02, 0.02, 0.02 };
    const code_p = try comb.price(&chain, &seconds, &code_cr, &code_lr, 6, &flat_costs, 0.2);
    try t.expectEqual(@as(usize, 0), code_p.leaves);
    try t.expectEqual(@as(usize, 6), code_p.spine);
    const code_tree = try comb.planPriced(gpa, &chain, &seconds, &code_cr, &code_lr, 6, &flat_costs, 0.2);
    defer gpa.free(code_tree.tokens);
    defer gpa.free(code_tree.parents);
    try t.expect(accept.isChain(code_tree.parents));
    try t.expectEqualSlices(u32, &chain, code_tree.tokens);

    const chat_cr = [_]f64{ 0.45, 0.40, 0.35, 0.30, 0.25, 0.20 };
    const chat_lr = [_]f64{ 0.30, 0.25, 0.20, 0.10, 0.05, 0.05 };
    const chat_p = try comb.price(&chain, &seconds, &chat_cr, &chat_lr, 6, &flat_costs, 0.2);
    try t.expect(chat_p.leaves >= 1);
    try t.expect(chat_p.spine + chat_p.leaves <= 6);
    const zero_lr = [_]f64{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const chain_only_p = try comb.price(&chain, &seconds, &chat_cr, &zero_lr, 6, &flat_costs, 0.2);
    try t.expect(chat_p.tok_per_ms > chain_only_p.tok_per_ms);

    const chat_tree = try comb.planPriced(gpa, &chain, &seconds, &chat_cr, &chat_lr, 6, &flat_costs, 0.2);
    defer gpa.free(chat_tree.tokens);
    defer gpa.free(chat_tree.parents);
    try t.expect(!accept.isChain(chat_tree.parents));
    const clean = try accept.sanitizeTree(gpa, chat_tree.tokens, chat_tree.parents, 6);
    defer gpa.free(clean.tokens);
    defer gpa.free(clean.parents);
    try t.expectEqualSlices(u32, chat_tree.tokens, clean.tokens);
    try t.expectEqualSlices(i32, chat_tree.parents, clean.parents);
}

test "comb: lanes.Engine verifies combs identically to plain decode (greedy & sampled, 1 & 8 streams, wrong leaf & KV isolation)" {
    for ([_]CombDrafter.Mode{ .hit_leaf, .wrong_leaf, .chain_only }) |mode| {
        for ([_]?Sampling{ null, keyed }) |sampling| {
            for ([_]usize{ 1, 8 }) |n_streams| {
                var target = CombTarget.init(gpa, base_prompt.len);
                defer target.deinit();
                var cd: CombDrafter = .{ .gpa = gpa, .mode = mode };
                defer cd.deinit();
                var drafted = try Drafted.init(gpa, target.backend(), cd.drafter());
                defer drafted.deinit();
                const base_model: Model = .{
                    .exact_width = 16,
                    .gpu_tokens = false,
                    .mtp = false,
                    .speculate = false,
                    .hidden_rows = true,
                    .batch_rows = 128,
                    .max_streams = 8,
                    .window_costs = &flat_costs,
                    .lane_costs = &flat_costs,
                    .shared_costs = &flat_costs,
                };
                var cfg = try Config.init(gpa, drafted.facts(base_model), 16, 15);
                defer cfg.deinit(gpa);
                var clock: fake.FixedClock = .{};
                var engine = Engine.init(gpa, &cfg, drafted.backend(), clock.clock());
                defer engine.deinit();
                var lookup = try SuffixLookup.init(gpa, .{ .min_match = 1000 });
                defer lookup.deinit();

                var prompts: [8][20]u32 = undefined;
                var streams: [8]Stream = undefined;
                var expected: [8][]u32 = undefined;
                for (0..n_streams) |i| {
                    for (&prompts[i], 0..) |*tok, k| tok.* = @intCast((base_prompt[k] + i * 7) % fake.vocab);
                    expected[i] = try serialDecode(&prompts[i], 24, sampling);
                    streams[i] = try Stream.init(gpa, .{
                        .id = "s",
                        .prompt = &prompts[i],
                        .max_new = 24,
                        .sampling = sampling,
                        .drafts = true,
                        .proposer = lookup.proposer(),
                    });
                    try engine.addStream(&streams[i]);
                }
                defer for (0..n_streams) |i| {
                    gpa.free(expected[i]);
                    streams[i].deinit(gpa);
                };

                while (engine.activeCount() > 0) {
                    try engine.step();
                    // Every active stream's KV cache after every round must match its exact fresh prefix (zero re
                    for (0..n_streams) |i| {
                        const rows = target.inner.cache(&streams[i]) orelse continue;
                        const fresh = streams[i].context.items;
                        try t.expect(rows.len == fresh.len or rows.len + 1 == fresh.len);
                        try t.expectEqual(fake.Fake.digest(fresh[0..rows.len]), fake.Fake.digest(rows));
                    }
                }

                var total_drafted: u64 = 0;
                var total_accepted: u64 = 0;
                for (0..n_streams) |i| {
                    try t.expectEqualSlices(u32, expected[i], streams[i].emitted());
                    total_drafted += streams[i].drafted;
                    total_accepted += streams[i].accepted;
                }
                if (mode == .hit_leaf) {
                    try t.expect(target.comb_windows > 0);
                    try t.expect(total_accepted > 0);
                    try t.expect(cd.leaves_absorbed > 0);
                } else if (mode == .wrong_leaf) {
                    try t.expect(target.comb_windows > 0);
                    try t.expect(total_drafted > 0);
                    try t.expectEqual(@as(u64, 0), total_accepted);
                    try t.expectEqual(@as(usize, 0), cd.leaves_absorbed);
                } else {
                    try t.expectEqual(@as(usize, 0), target.comb_windows);
                    try t.expect(target.chain_windows > 0);
                    try t.expect(total_accepted > 0);
                }
            }
        }
    }
}
