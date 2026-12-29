//! Shared NVFP4 trees: a lone stream's rounds stay as they were, and what a held tree's nodes are priced at.
const std = @import("std");
const lanes = @import("lanes");
const lone = @import("cuda_nvfp4_tree_test.zig");
const pair = @import("cuda_nvfp4_pair_tree_test.zig");
const fake = @import("cuda_nvfp4_tree_fake_test.zig");
const fwd = @import("cuda_forward.zig");
const layout = @import("cuda_layout.zig");
const tp = @import("cuda_tp.zig");
const tree_mod = @import("cuda_tree.zig");
const Ranks = @import("cuda_shared_trees.zig").Ranks;
const t = std.testing;
const Rig = lone.Rig;
const vocab = lone.vocab;

/// Whose device memory an address is, and where in it, so two engines' launches compare.
fn place(r: *const Rig, v: u64) u64 {
    for ([_][]const @TypeOf(r.buf){ r.engine.buffers.items, r.kv.stream_bufs, (&r.buf)[0..1] }, 1..) |set, k| for (set, 0..) |b, i| {
        if (v >= b.ptr and v < b.ptr + b.len) return @as(u64, k) << 56 | @as(u64, i) << 40 | (v - b.ptr);
    };
    return v;
}

const Trace = struct { rounds: std.ArrayList(u8) = .empty, launches: std.ArrayList(u8) = .empty, emitted: std.ArrayList(u32) = .empty };

/// Everything a lone reply does: the engine's decision log, every launch with its arguments, and its tokens.
fn loneTrace(a: std.mem.Allocator, shape: fake.Shape, max_new: u32, gate: bool, chances: bool) !Trace {
    const prompt = lone.promptOf(40, 3);
    const want = try lone.serial(&prompt, 120);
    defer t.allocator.free(want);
    const r = try Rig.init(.{ .graphs = true, .shares = gate });
    defer r.deinit();
    r.gpu.refs[0] = want;
    r.gpu.shape = shape;
    var m = r.mg.facts();
    m.draft_probabilities = chances;
    var h: lone.Host = undefined;
    try h.init(r);
    defer h.deinit();
    h.cfg.deinit(t.allocator);
    h.cfg = try lanes.Config.init(t.allocator, m, @intCast(r.mg.windowCap()), 15);
    h.e.rule.node_probabilities = h.cfg.node_probabilities;
    h.e.rule.prior = h.cfg.depth_prior;
    var log = lanes.events.Log.init(t.allocator);
    defer log.deinit();
    h.e.log = &log;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "lone", .prompt = &prompt, .max_new = max_new });
    defer s.deinit(t.allocator);
    try h.e.addStream(&s);
    while (!s.finished) try h.e.step();
    var out: Trace = .{};
    for (0..log.events.items.len) |i| {
        const line = try log.line(t.allocator, i);
        defer t.allocator.free(line);
        try out.rounds.appendSlice(a, line);
        try out.rounds.append(a, '\n');
    }
    for (r.gpu.log.items) |c| {
        try out.launches.print(a, "{t} {d}", .{ c.op, c.grid_x });
        for (c.args) |v| try out.launches.print(a, " {x}", .{place(r, v)});
        try out.launches.append(a, '\n');
    }
    try out.emitted.appendSlice(a, s.emitted());
    try t.expectEqualSlices(u32, want[prompt.len..][0..max_new], s.emitted());
    return out;
}

test "muse_glimmer shared trees: they change no lone round, launch or token; model-wide chances would" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var moved: usize = 0;
    for (std.enums.values(fake.Shape)) |shape| for ([_]u32{ 1, 2, 7, 90 }) |max_new| {
        const off = try loneTrace(arena.allocator(), shape, max_new, false, false);
        const on = try loneTrace(arena.allocator(), shape, max_new, true, false);
        try t.expectEqualStrings(off.rounds.items, on.rounds.items);
        try t.expectEqualStrings(off.launches.items, on.launches.items);
        try t.expectEqualSlices(u32, off.emitted.items, on.emitted.items);
        // draft_probabilities, the fact this family leaves off, asks the deepest chain and trims lone trees
        const wide = try loneTrace(arena.allocator(), shape, max_new, true, true);
        moved += @intFromBool(!std.mem.eql(u8, off.rounds.items, wide.rounds.items));
        _ = arena.reset(.retain_capacity);
    };
    try t.expect(moved > 5);
}

test "muse_glimmer shared trees: without a shared draft pass, or for Q4 and EXL3, the facts, hooks and refusals stay" {
    for (std.enums.values(lone.Format)) |format| {
        const r = try Rig.init(.{ .format = format, .shares = true });
        defer r.deinit();
        const on = r.mg.facts();
        const hooks = r.mg.backend().vtable;
        const pass = r.dr.pair;
        r.dr.pair = null;
        defer r.dr.pair = pass;
        const m = r.mg.facts();
        const b = r.mg.backend();
        try t.expect(!m.shared_trees and !m.shared_tree_chances and !m.draft_probabilities);
        try t.expect(b.vtable.probabilities == null);
        try pair.expectChainsOnly(r);
        try t.expectEqual(format == .nvfp4, on.shared_trees);
        if (format != .nvfp4) try t.expectEqual(m, on);
        inline for (@typeInfo(lanes.Model).@"struct".field_names) |name| {
            if (comptime std.mem.startsWith(u8, name, "shared_tree")) continue;
            try t.expect(std.meta.eql(@field(m, name), @field(on, name)));
        }
        inline for (@typeInfo(lanes.backend.Backend.VTable).@"struct".field_names) |name| {
            if (comptime std.mem.eql(u8, name, "probabilities")) continue;
            try t.expect(std.meta.eql(@field(b.vtable, name), @field(hooks, name)));
        }
    }
    // the wider mask and base tables are NVFP4's alone, and its admission counts them
    var c = lone.config(.nvfp4);
    const nvfp4 = try layout.scratchBytes(&c, 128);
    c.quant = .none;
    try t.expectEqual(@as(u64, 256 + 512), nvfp4 - try layout.scratchBytes(&c, 128));
    try t.expectEqual([2]u64{ 32, 16 }, layout.treeTables(&c).bytes());
}

test "muse_glimmer shared trees: --tp 2 reports none and refuses them, as its other rank replays chains" {
    const r = try Rig.init(.{ .shares = true });
    defer r.deinit();
    try t.expect(r.engine.takesTrees() and r.mg.facts().shared_trees);
    var link: tp.Link = undefined;
    r.engine.nv.tp = &link;
    defer r.engine.nv.tp = null;
    const m = r.mg.facts();
    try t.expect(!r.engine.takesTrees() and !m.shared_trees and !m.shared_tree_chances);
    try t.expect(r.mg.backend().vtable.probabilities == null);
    try pair.expectChainsOnly(r);
    const two = [_]fwd.Chain{ .{ .slot = 0, .p0 = 40, .tokens = &.{ 1, 2 } }, .{ .slot = 1, .p0 = 60, .tokens = &.{ 1, 2 }, .parents = &.{ -1, 0 } } };
    try t.expectError(error.ChainsOnly, r.engine.forwardChains(&two, 0, 4));
}

fn sum(values: []const f64) f64 {
    var all: f64 = 0;
    for (values) |v| all += v;
    return all;
}

test "muse_glimmer shared trees: a level's nodes share its landing chance, and a chain keeps its rates' product" {
    const ranks: Ranks = .{};
    const rates = [_]f64{ 0.9, 0.8, 0.5 };
    var out: [15]f64 = undefined;
    // two roots; the first has two children, the second one; the first grandchild one
    const parents = [_]i32{ -1, 0, -1, 1, 0, 2 };
    try t.expect(ranks.chances(&parents, &rates, out[0..6]));
    try t.expectApproxEqAbs(0.9, out[0] + out[2], 1e-12);
    try t.expectApproxEqAbs(0.72, out[1] + out[4] + out[5], 1e-12);
    try t.expect(out[0] > out[2] and out[1] > out[4]);
    for (parents, out[0..6]) |q, c| try t.expect(c > 0 and c <= if (q < 0) 1 else out[@intCast(q)]);
    var first: [3]f64 = undefined; // a cut window's nodes keep the whole tree's chances
    try t.expect(ranks.chances(&parents, &rates, &first));
    try t.expectEqualSlices(f64, out[0..3], &first);

    // only the less likely root has a child: it lands no more often than that root
    try t.expect(ranks.chances(&.{ -1, -1, 1 }, &rates, out[0..3]));
    try t.expect(out[2] == out[1] and out[1] < 0.72);

    const chain = [_]i32{ -1, 0, 1, 2, 3 };
    try t.expect(ranks.chances(&chain, &rates, out[0..5]));
    const want = try lanes.allocate.chainProbabilities(t.allocator, &rates, 5);
    defer t.allocator.free(want);
    for (want, out[0..5]) |w, g| try t.expectApproxEqAbs(w, g, 1e-12);

    try t.expect(!ranks.chances(&.{ -1, 1 }, &rates, out[0..2])); // a parent after its child
    try t.expect(!ranks.chances(&.{ -1, -2 }, &rates, out[0..2])); // no such row
    try t.expect(!ranks.chances(&chain, &rates, out[0..6])); // more nodes than the tree holds
    try t.expect(!ranks.chances(&chain, &.{}, out[0..5]));

    // kept paths teach which sibling lands: here always the second
    var taught: Ranks = .{};
    for (0..60) |_| taught.note(&.{ -1, 0, 0, 2, 2 }, &.{ 0, 2, 4 });
    try t.expect(taught.chances(&.{ -1, -1 }, &rates, out[0..2]));
    try t.expect(out[1] > 0.8);
    try t.expectApproxEqAbs(0.9, sum(out[0..2]), 1e-12);
    taught.note(&.{-1}, &.{0});
}

test "muse_glimmer shared trees: a held tree is priced by its nodes in a shared round alone, never as a long chain" {
    const prompt = lone.promptOf(40, 3);
    const r = try Rig.init(.{ .shares = true });
    defer r.deinit();
    var h: lone.Host = undefined;
    try h.init(r);
    defer h.deinit();
    var s: [2]lanes.Stream = undefined;
    for (&s, 0..) |*x, i| {
        x.* = try lanes.Stream.init(t.allocator, .{ .id = "held", .prompt = &prompt, .max_new = 80 });
        try r.mg.lanes_map.put(t.allocator, x, .{ .slot = i, .len = 40, .last_logits = 0, .held_is_tree = true, .held_count = 15 });
        // a trunk of eight levels, seven of them with a second candidate
        for (r.mg.lanes_map.getPtr(x).?.held_parents[0..15], 0..) |*q, k| q.* = if (k < 2) -1 else @as(i32, @intCast((k - 2) / 2 * 2));
    }
    defer for (&s) |*x| x.deinit(t.allocator);
    const tokens: [15]u32 = @splat(7);
    const parents = r.mg.lanes_map.getPtr(&s[0]).?.held_parents[0..15];
    const Plan = lanes.windows.Plan;
    const plan: Plan = .{ .stream = &s[0], .position = 40, .kind = .head, .tokens = &tokens, .parents = parents };
    const rates = try h.e.rule.rates(lanes.windows.who(&s[0]));
    const chain = try lanes.allocate.chainProbabilities(t.allocator, rates, 15);
    defer t.allocator.free(chain);

    h.e.alone = true;
    try t.expectEqualSlices(f64, chain, try lanes.windows.planChances(&h.e, plan, 15));
    h.e.alone = false;
    const priced = try lanes.windows.planChances(&h.e, plan, 15);
    try t.expectApproxEqAbs(rates[0], priced[0] + priced[1], 1e-12);
    // a plan cut to its first node still prices it beside the sibling it lost
    try t.expectEqualSlices(f64, priced[0..1], try lanes.windows.planChances(&h.e, plan, 1));
    var by_level: f64 = 0;
    for (chain[0..8]) |c| by_level += c;
    try t.expect(sum(priced) <= by_level + 1e-9 and sum(priced) > 0.6 * by_level);
    var no_tree = plan;
    no_tree.parents = null;
    try t.expectEqualSlices(f64, chain, try lanes.windows.planChances(&h.e, no_tree, 15));

    // the round's cut follows those chances: a likelier stream keeps more of its tree, and each kept part is a tree
    const st = &s[1].depth;
    _ = try h.e.rule.rates(lanes.windows.who(&s[1]));
    for (st.*.?.p) |*p| p.* *= 0.4;
    var plans = [_]Plan{ plan, plan };
    plans[1].stream = &s[1];
    try lanes.windows.allocate(&h.e, &plans);
    try t.expect(plans[0].count() > plans[1].count() and plans[1].count() > 0);
    for (plans) |p| for (p.parents.?, 0..) |q, i| try t.expect(q < @as(i32, @intCast(i)));
    // a drafter that walked nothing has no chances to give: the depth rule prices its chain
    r.mg.lanes_map.getPtr(&s[0]).?.held_is_tree = false;
    try t.expectEqualSlices(f64, chain, try lanes.windows.planChances(&h.e, plan, 15));
}

/// A grammar with a step's own ids: after `at` tokens, any id but those `at` leaves mod 4.
pub const Steps = struct {
    at: usize = 0,

    fn of(p: *anyopaque) *Steps {
        return @ptrCast(@alignCast(p));
    }
    fn allows(at: usize, id: usize) bool {
        return id % 4 != at % 4;
    }
    fn accept(p: *anyopaque, id: u32) anyerror!bool {
        if (!allows(of(p).at, id)) return false;
        of(p).at += 1;
        return true;
    }
    fn rollback(p: *anyopaque, n: usize) anyerror!void {
        of(p).at -= n;
    }
    fn terminated(_: *anyopaque) bool {
        return false;
    }
    fn fill(p: *anyopaque, words: []u32) anyerror!void {
        @memset(words, 0);
        for (0..vocab) |id| if (allows(of(p).at, id)) {
            words[id / 32] |= @as(u32, 1) << @intCast(id % 32);
        };
    }
    fn drafts(_: *anyopaque, _: []u32) anyerror!usize {
        return 0;
    }
    fn free(_: *anyopaque) void {}

    pub fn constraint(g: *Steps) lanes.grammar.Constraint {
        return .init(.{ .ptr = g, .vtable = &.{ .accept = accept, .rollback = rollback, .terminated = terminated, .fill = fill, .drafts = drafts, .free = free } }, (vocab + 31) / 32, null);
    }
};

const Request = struct { prompt: []const u32, max_new: u32 = 70, sampling: ?lanes.Sampling = null, grammar: bool = false };

/// Replies served together with paired trees, or one at a time without drafts (`refs` empty); every token as emitted.
fn serve(a: std.mem.Allocator, requests: []const Request, refs: []const []const u32) ![][]u32 {
    const together = refs.len > 0;
    const out = try a.alloc([]u32, requests.len);
    var at: usize = 0;
    while (at < requests.len) : (at += if (together) requests.len else 1) {
        const r = try Rig.init(.{ .shares = together });
        defer r.deinit();
        if (r.mg.topk) |*k| k.deinit(); // this GPU has no top-k kernels: sampled rows draw on the host
        r.mg.topk = null;
        for (refs, 0..) |ref, i| r.gpu.refs[i] = ref;
        var h: lone.Host = undefined;
        try h.init(r);
        defer h.deinit();
        var g: pair.Grower = .{ .r = r };
        if (together) try pair.shareRounds(&h, &g, true);
        const now = requests[at..][0..if (together) requests.len else 1];
        var streams: [2]lanes.Stream = undefined;
        var rules: [2]Steps = @splat(.{});
        var limits: [2]lanes.grammar.Constraint = undefined;
        for (now, streams[0..now.len], rules[0..now.len], limits[0..now.len]) |q, *s, *g_, *c| {
            c.* = g_.constraint();
            s.* = try lanes.Stream.init(t.allocator, .{ .id = "serve", .prompt = q.prompt, .max_new = q.max_new, .sampling = q.sampling, .drafts = together, .grammar = if (q.grammar) c else null });
        }
        defer for (streams[0..now.len]) |*s| s.deinit(t.allocator);
        for (streams[0..now.len]) |*s| try h.e.addStream(s);
        var live = true;
        while (live) {
            try h.e.step();
            live = false;
            for (streams[0..now.len]) |*s| live = live or !s.finished;
        }
        for (streams[0..now.len], out[at..][0..now.len]) |*s, *o| o.* = try std.mem.concat(a, u32, &.{ s.prompt(), s.emitted() });
        try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
        if (together) try t.expect(g.shared[2] > 5);
    }
    return out;
}

test "muse_glimmer shared trees: pruned by grammars or drawn at a temperature, replies equal their own plain runs" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const p0 = lone.promptOf(40, 3);
    const p1 = lone.promptOf(33, 11);
    const hot: lanes.Sampling = .{ .seed = 9, .temperature = 0.8 };
    const cells = [_][2]Request{
        .{ .{ .prompt = &p0, .grammar = true }, .{ .prompt = &p1, .grammar = true } },
        .{ .{ .prompt = &p0 }, .{ .prompt = &p1, .grammar = true } },
        .{ .{ .prompt = &p0, .sampling = hot }, .{ .prompt = &p1 } },
        .{ .{ .prompt = &p0, .sampling = hot }, .{ .prompt = &p1, .sampling = hot, .grammar = true } },
    };
    for (cells) |requests| {
        const plain = try serve(arena.allocator(), &requests, &.{});
        const paired = try serve(arena.allocator(), &requests, plain);
        for (plain, paired) |want, got| try t.expectEqualSlices(u32, want, got);
        for (requests, plain) |q, text| if (q.grammar) for (text[q.prompt.len..], 0..) |id, k| try t.expect(Steps.allows(k, id));
    }
}
