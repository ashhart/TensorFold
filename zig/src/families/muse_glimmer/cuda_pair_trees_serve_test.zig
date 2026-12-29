//! Two or three streams served together, their shared passes giving trees or chains: each reply equals its plain run.
const std = @import("std");
const lanes = @import("lanes");
const lone = @import("cuda_nvfp4_tree_test.zig");
const fake = @import("cuda_nvfp4_tree_fake_test.zig");
const verify = @import("cuda_nvfp4_pair_tree_test.zig");
const Steps = @import("cuda_shared_trees_test.zig").Steps;
const t = std.testing;

const Request = struct {
    prompt: []const u32,
    max_new: u32 = 60,
    sampling: ?lanes.Sampling = null,
    grammar: bool = false,
    force: []const u32 = &.{}, // tokens the host forces after the reply's first
    copies: bool = false,
    after: usize = 0, // rounds the others run before it joins
};

const Setting = struct { shares: bool = true, chains: bool = false, graphs: bool = true };
const settings = [_]Setting{ .{ .shares = false }, .{ .chains = true }, .{}, .{ .graphs = false } };

/// What a run's shared rounds did: passes, their tree walks and fallbacks to chains, trees verified beside a window.
const Seen = struct {
    passes: u64 = 0,
    walked: u64 = 0,
    chained: u64 = 0,
    windows: u64 = 0,
    rows: u64 = 0,
    crowded: u64 = 0,

    var now: *Seen = undefined;
    var stock: *const lanes.backend.Backend.VTable = undefined;

    fn verify(ptr: *anyopaque, windows: []const lanes.backend.Window, out: []lanes.backend.Verified) anyerror!void {
        if (windows.len > 1) for (windows) |w| if (w.parents != null) {
            now.windows += 1;
            now.rows += w.rows();
        };
        return stock.verify(ptr, windows, out);
    }

    fn draft(ptr: *anyopaque, requests: []const lanes.backend.DraftRequest) anyerror!void {
        now.crowded += @intFromBool(requests.len > 2);
        return stock.draft(ptr, requests);
    }
};

const Shape = struct { walk: fake.Shape = .branches, barren: u32 = 0, chunk: usize = 32, flat: bool = true, tight: bool = false };

/// Proposes the reply's own next tokens now and then, the last of them wrong.
const Copier = struct {
    text: []const u32,
    window: [5]u32 = undefined,
    taken: usize = 0,

    fn propose(p: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const x: *Copier = @ptrCast(@alignCast(p));
        const at = context.len;
        if (at / 3 % 2 == 1 or most < 5 or at + 5 > x.text.len) return &.{};
        x.window = x.text[at..][0..5].*;
        x.window[4] = (x.window[4] + 1) % lone.vocab;
        return &x.window;
    }
    fn lastMatch(_: *anyopaque) i64 {
        return 32;
    }
    fn round(p: *anyopaque, rows: u32, _: u32) void {
        const x: *Copier = @ptrCast(@alignCast(p));
        x.taken += @intFromBool(rows == 6);
    }
    fn proposer(x: *Copier) lanes.proposer.Proposer {
        return .{ .ptr = x, .vtable = &.{ .propose = propose, .last_match = lastMatch, .round = round } };
    }
};

/// `requests` served under `how`, `refs` the texts their walks draw on (none: without drafts); each prompt and reply.
fn serve(a: std.mem.Allocator, requests: []const Request, how: Setting, shape: Shape, refs: []const []const u32, seen: *Seen) ![][]u32 {
    const drafts = refs.len > 0;
    const r = try lone.Rig.init(.{ .streams = 3, .chunk = shape.chunk, .graphs = how.graphs, .shares = how.shares, .chains = how.chains });
    defer r.deinit();
    if (r.mg.topk) |*k| k.deinit(); // this GPU has no top-k kernels: sampled rows draw on the host
    r.mg.topk = null;
    r.gpu.shape = shape.walk;
    r.gpu.barren = shape.barren;
    for (refs, 0..) |ref, i| r.gpu.refs[i] = ref;
    var h: lone.Host = undefined;
    try h.init(r);
    defer h.deinit();
    Seen.now = seen;
    Seen.stock = h.e.backend.vtable;
    var watched = h.e.backend.vtable.*;
    watched.verify = Seen.verify;
    watched.draft = Seen.draft;
    h.e.backend.vtable = &watched;
    if (shape.flat) {
        h.cfg.shared_costs.deinit(t.allocator);
        h.cfg.shared_costs = try lanes.allocate.extendCosts(t.allocator, &.{ .{ .width = 1, .ms = 10 }, .{ .width = 128, .ms = 10.01 } }, h.cfg.batch_rows);
    }
    var streams: [3]lanes.Stream = undefined;
    var rules: [3]Steps = @splat(.{});
    var limits: [3]lanes.grammar.Constraint = undefined;
    var copiers: [3]Copier = undefined;
    const live = streams[0..requests.len];
    var furthest: usize = 0;
    for (requests, live, rules[0..live.len], limits[0..live.len], 0..) |q, *s, *g, *limit, i| {
        limit.* = g.constraint();
        copiers[i] = .{ .text = if (drafts) refs[i] else &.{} };
        s.* = try lanes.Stream.init(t.allocator, .{ .id = "serve", .prompt = q.prompt, .max_new = q.max_new, .sampling = q.sampling, .drafts = drafts, .grammar = if (q.grammar) limit else null, .proposer = if (drafts and q.copies) copiers[i].proposer() else null });
        furthest = @max(furthest, q.prompt.len + q.max_new);
    }
    defer for (live) |*s| s.deinit(t.allocator);
    var joined: usize = 0;
    var round: usize = 0;
    while (true) : (round += 1) {
        for (requests, live) |q, *s| if (q.after == round) {
            try h.e.addStream(s);
            try s.force.appendSlice(t.allocator, q.force);
            r.gpu.overwritten = 0; // a prompt's chunks follow each other without a wait, as they always have
            joined += 1;
        };
        if (shape.tight and joined == live.len) r.kv.plan.context = @intCast(furthest + 1);
        var left = joined < live.len;
        for (live) |*s| left = left or !s.finished;
        if (!left) break;
        try h.e.step();
        if (drafts) for (live, refs) |*s, want| if (r.mg.lanes_map.getPtr(s)) |l| try verify.expectState(r, l.slot, want, @intCast(l.len));
    }
    for (requests, copiers[0..live.len]) |q, x| if (drafts and q.copies) try t.expect(x.taken > 1);
    try t.expectEqual(@as(usize, 0), r.gpu.corrupt);
    if (r.dr.pair) |p| seen.passes = p.passes;
    for (r.gpu.log.items) |c| if (c.op == .tree_walk and r.gpu.isShared(c)) {
        seen.walked += 1;
    };
    seen.chained = r.gpu.shared_walks;
    const out = try a.alloc([]u32, live.len);
    for (live, out) |*s, *o| o.* = try std.mem.concat(a, u32, &.{ s.prompt(), s.emitted() });
    return out;
}

/// `requests` under every setting against each one's own plain run; what the paired trees' run did.
fn expectSerial(requests: []const Request, shape: Shape) !Seen {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var want: [3][]u32 = undefined;
    var unused: Seen = .{};
    for (requests, want[0..requests.len]) |q, *w| {
        var own = q;
        own.after = 0;
        w.* = (try serve(a, &.{own}, settings[0], .{}, &.{}, &unused))[0];
        if (q.sampling != null and !q.grammar) { // the draws are not the likeliest tokens
            const greedy = try lone.serial(q.prompt, q.max_new);
            defer t.allocator.free(greedy);
            try t.expect(!std.mem.eql(u32, greedy, w.*));
        }
        try t.expectEqual(q.prompt.len + q.max_new, w.len);
    }
    var trees: ?Seen = null;
    for (settings) |how| {
        var n: Seen = .{};
        const got = try serve(a, requests, how, shape, want[0..requests.len], &n);
        for (want[0..requests.len], got) |w, g| try t.expectEqualSlices(u32, w, g);
        if (!how.shares) try t.expect(n.passes == 0 and n.windows == 0);
        if (!how.shares or how.chains) continue;
        // graphs change no round
        if (trees) |x| try t.expectEqual(x, n) else trees = n;
    }
    return trees.?;
}

const p0 = lone.promptOf(40, 3);
const p1 = lone.promptOf(33, 11);
const p2 = lone.promptOf(37, 19);
const hot: lanes.Sampling = .{ .seed = 9, .temperature = 0.8 };
const warm: lanes.Sampling = .{ .seed = 4, .temperature = 0.4, .top_k = 20 };

test "served pair trees: greedy and sampled replies equal their plain runs, whatever the walks give" {
    for ([_][2]?lanes.Sampling{ .{ null, null }, .{ hot, null }, .{ hot, warm } }) |draws| for ([_]Shape{ .{}, .{ .walk = .mixed }, .{ .barren = 3 } }) |shape| {
        const n = try expectSerial(&.{ .{ .prompt = &p0, .max_new = 90, .sampling = draws[0] }, .{ .prompt = &p1, .max_new = 90, .sampling = draws[1] } }, shape);
        try t.expect(n.passes > 3 and n.walked > 6);
        // a walk that comes back empty costs its stream the tree, not the other's
        if (shape.barren > 0) try t.expect(n.chained > 2 and n.chained < n.passes) else if (shape.walk == .branches) try t.expect(n.chained == 0);
    };
}

test "served pair trees: copies, forced tokens and grammars run beside the other stream's trees" {
    const forced = [_]u32{ 9, 8, 7, 6, 5, 4, 3, 2 };
    for ([_]Request{
        .{ .prompt = &p1, .copies = true },
        .{ .prompt = &p1, .force = &forced, .after = 3 },
        .{ .prompt = &p1, .grammar = true },
        .{ .prompt = &p1, .grammar = true, .sampling = hot, .after = 2 },
    }) |other| {
        const n = try expectSerial(&.{ .{ .prompt = &p0 }, other }, .{});
        try t.expect(n.walked > 3 and n.windows > 3);
    }
}

test "served pair trees: a third stream comes and goes beside two trees" {
    const n = try expectSerial(&.{ .{ .prompt = &p0, .max_new = 90 }, .{ .prompt = &p1, .max_new = 80 }, .{ .prompt = &p2, .max_new = 12, .after = 4 } }, .{});
    try t.expect(n.crowded > 0 and n.passes > 6 and n.windows > 6);
}

test "served pair trees: replies end at their token limit and at the context's last row" {
    for ([_][2]u32{ .{ 1, 30 }, .{ 2, 3 }, .{ 5, 9 }, .{ 17, 16 } }) |most| {
        _ = try expectSerial(&.{ .{ .prompt = &p0, .max_new = most[0] }, .{ .prompt = &p1, .max_new = most[1] } }, .{});
    }
    // a context one row past the longer reply's end: both ends in it, then the first's alone
    for ([_][2]u32{ .{ 50, 57 }, .{ 50, 30 } }) |most| {
        const n = try expectSerial(&.{ .{ .prompt = &p0, .max_new = most[0] }, .{ .prompt = &p1, .max_new = most[1] } }, .{ .tight = true });
        try t.expect(n.walked > 0);
    }
}

test "served pair trees: rounds of fewer rows than two whole trees take less of each" {
    for ([_]usize{ 9, 16, 24 }) |chunk| for ([_]bool{ false, true }) |flat| {
        const n = try expectSerial(&.{ .{ .prompt = &p0, .max_new = 40 }, .{ .prompt = &p1, .max_new = 40 } }, .{ .chunk = chunk, .flat = flat });
        try t.expect(n.windows > 0 and n.rows <= n.windows * @min(16, chunk - 1));
    };
}

test "served pair trees: two trees cross the target's 2048-token window and the assistant's 4096-row ring" {
    const first = lone.promptOf(2060, 3);
    const second = lone.promptOf(4070, 11);
    const prompts = [2][]const u32{ &first, &second };
    var want: [2][]u32 = undefined;
    for (prompts, &want) |p, *w| w.* = try lone.serialIn(2048, p, 90);
    defer for (want) |w| t.allocator.free(w);
    const r = try lone.Rig.init(.{ .context = 4400, .window = 2048, .shares = true, .graphs = true });
    defer r.deinit();
    try t.expectEqual(@as(usize, 2048 + 32), r.kv.slotsForLayer(0));
    try t.expectEqual(@as(u32, 4096), r.dr.ring_size);
    r.gpu.refs[0..2].* = want;
    var h: lone.Host = undefined;
    try h.init(r);
    defer h.deinit();
    var s: [2]lanes.Stream = undefined;
    for (prompts, &s) |p, *x| x.* = try lanes.Stream.init(t.allocator, .{ .id = "long", .prompt = p, .max_new = 70 });
    defer for (&s) |*x| x.deinit(t.allocator);
    for (&s) |*x| try h.e.addStream(x);
    r.gpu.overwritten = 0;
    while (!s[0].finished and !s[1].finished) {
        try h.e.step();
        for (&s, want) |*x, w| if (r.mg.lanes_map.getPtr(x)) |l| try verify.expectState(r, l.slot, w, @intCast(l.len));
    }
    while (!s[0].finished or !s[1].finished) try h.e.step();
    for (prompts, &s, want) |p, *x, w| try t.expectEqualSlices(u32, w[p.len..][0..70], x.emitted());
    try t.expect(r.gpu.shared_trees > 6);
}
