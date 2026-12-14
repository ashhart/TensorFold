//! `ernie5_5-decode`: the lane core's round loop on the ERNIE backend at one rank, greedy and sampled, alone or four.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// ernie5_5-model's folder: HCA with the dense feed-forward, then HCA and DSA with MoE, vocab 2,048, one tap, decisive.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-decode";
const drawn = 12;
const sampled: lanes.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };

const Case = struct { prompt: []const u32, sampling: ?lanes.Sampling = null };

/// Cases admitted together into one lane engine on the backend, run to the end: each stream's emitted tokens.
fn lanesRun(gpa: std.mem.Allocator, kb: *ernie.backend.Ernie, cases: []const Case) ![][]u32 {
    var cfg = try lanes.Config.init(gpa, kb.facts(), 1, 0);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, kb.backend(), clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(lanes.Stream, cases.len);
    defer gpa.free(streams);
    for (cases, streams) |c, *s| s.* = try lanes.Stream.init(gpa, .{ .id = "e", .prompt = c.prompt, .max_new = drawn, .sampling = c.sampling, .drafts = false });
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc([]u32, cases.len);
    for (out, streams) |*o, *s| o.* = try gpa.dupe(u32, s.emitted());
    return out;
}

/// The prompt cache in small: the stream's state at the pass's mark.
const Keeper = struct {
    kb: *ernie.backend.Ernie,
    saved: ?*ernie.snap.Saved = null,

    fn at(ptr: *anyopaque, s: *lanes.Stream, pos: u32) void {
        const k: *Keeper = @ptrCast(@alignCast(ptr));
        k.saved = k.kb.save(s, pos) catch null;
    }
};
const marks = [_]u32{1000};

/// One stream: its prompt in prefill steps of `max_rows` (null: addStream), from `saved` at `at`, `keeper` at the mark.
fn oneRun(gpa: std.mem.Allocator, kb: *ernie.backend.Ernie, c: Case, max_rows: ?u32, saved: ?*anyopaque, at: u32, keeper: ?*Keeper) !struct { out: []u32, failed: bool, cached: u32 } {
    var cfg = try lanes.Config.init(gpa, kb.facts(), 1, 0);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, kb.backend(), clock.clock());
    defer engine.deinit();
    const hook: ?lanes.stream.MarkHook = if (keeper) |k| .{ .ptr = k, .at = Keeper.at } else null;
    var s = try lanes.Stream.init(gpa, .{ .id = "e", .prompt = c.prompt, .max_new = drawn, .sampling = c.sampling, .drafts = false, .reuse = .{ .saved = saved, .at = at, .marks = if (keeper != null) &marks else &.{}, .hook = hook } });
    defer s.deinit(gpa);
    if (max_rows) |rows| {
        var first = true;
        while (!try engine.fillStreamCommitted(&s, first, null, rows)) first = false;
    } else try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return .{ .out = try gpa.dupe(u32, s.emitted()), .failed = s.reuse_failed, .cached = s.cached };
}

/// Copies of a plain run's own next tokens, the third of each planted wrong: rows land and windows roll back.
const Oracle = struct {
    want: []const u32,
    prompt: usize,
    vocab: u32,
    buf: [8]u32 = undefined,

    fn propose(ptr: *anyopaque, context: []const u32, most: i64) anyerror![]const u32 {
        const o: *Oracle = @ptrCast(@alignCast(ptr));
        const e = context.len - o.prompt;
        const n = @min(@as(usize, @intCast(@max(most, 0))), o.want.len -| e, o.buf.len);
        for (o.buf[0..n], 0..) |*t, i| t.* = if (i == 2) (o.want[e + i] + 1) % o.vocab else o.want[e + i];
        return o.buf[0..n];
    }

    fn match(_: *anyopaque) i64 {
        return 64;
    }

    const vtable: lanes.proposer.Proposer.VTable = .{ .propose = propose, .last_match = match, .priced = true };
};

/// Streams together, each with an Oracle over its plain run's tokens (drafts on) or none: tokens and drafts each.
fn oracleRuns(gpa: std.mem.Allocator, kb: *ernie.backend.Ernie, cases: []const Case, wants: []const []const u32, drafted: bool) ![]Result {
    const fx = kb.facts();
    var cfg = try lanes.Config.init(gpa, fx, fx.exact_width, fx.exact_width - 1);
    defer cfg.deinit(gpa);
    cfg.timed = false;
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, kb.backend(), clock.clock());
    defer engine.deinit();
    const oracles = try gpa.alloc(Oracle, cases.len);
    const streams = try gpa.alloc(lanes.Stream, cases.len);
    for (cases, wants, oracles, streams) |c, wt, *o, *s| {
        o.* = .{ .want = wt, .prompt = c.prompt.len, .vocab = kb.m.w.config.vocab };
        s.* = try lanes.Stream.init(gpa, .{ .id = "o", .prompt = c.prompt, .max_new = drawn, .sampling = c.sampling, .drafts = drafted, .proposer = .{ .ptr = o, .vtable = &Oracle.vtable } });
    }
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc(Result, cases.len);
    for (out, streams) |*r, *s| r.* = .{ .out = try gpa.dupe(u32, s.emitted()), .accepted = s.accepted, .drafted = s.drafted };
    return out;
}

const Result = struct { out: []u32, accepted: u64, drafted: u64 };

/// One stream with the lane core's copied drafts (windows as wide as the backend's) or without: its tokens and drafts.
fn copyRun(gpa: std.mem.Allocator, kb: *ernie.backend.Ernie, c: Case, drafted: bool) !struct { out: []u32, accepted: u64, drafted: u64 } {
    const fx = kb.facts();
    var cfg = try lanes.Config.init(gpa, fx, fx.exact_width, fx.exact_width - 1);
    defer cfg.deinit(gpa);
    cfg.timed = false;
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, kb.backend(), clock.clock());
    defer engine.deinit();
    var p = try lanes.SuffixLookup.init(gpa, .{ .min_match = 4 });
    defer p.deinit();
    var s = try lanes.Stream.init(gpa, .{ .id = "c", .prompt = c.prompt, .max_new = drawn, .sampling = c.sampling, .drafts = drafted, .proposer = p.proposer() });
    defer s.deinit(gpa);
    try engine.addStream(&s);
    while (engine.activeCount() > 0) try engine.step();
    return .{ .out = try gpa.dupe(u32, s.emitted()), .accepted = s.accepted, .drafted = s.drafted };
}

/// The model's own greedy draws after `ids`, outside the lane core.
fn greedy(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32) ![]u32 {
    var st = try m.open();
    defer m.close(&st);
    try m.feed(&st, ids);
    const logits = try a.alloc(f32, m.w.config.vocab);
    const out = try a.alloc(u32, drawn);
    for (out, 0..) |*t, i| {
        try m.readLogits(logits);
        var best: u32 = 0;
        for (logits, 0..) |v, j| if (v > logits[best]) {
            best = @intCast(j);
        };
        t.* = best;
        if (i + 1 < out.len) try m.feed(&st, &.{best});
    }
    return out;
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    cwd.deleteTree(gpu.io, dir) catch {};
    defer cwd.deleteTree(gpu.io, dir) catch {};
    var folder = try cwd.createDirPathOpen(gpu.io, dir, .{});
    try ernie.load.fixture.write(gpu.gpa, gpu.io, folder, try ernie.load.config_edit.edited(a, &edits), true);
    folder.close(gpu.io);
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, dir, null);
    defer w.deinit();
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, false);
    defer m.deinit();
    var kb = try ernie.backend.Ernie.init(gpu.gpa, &m, 4);
    defer kb.deinit();
    // the same backend on two virtual ranks (#3476: the ranks equal the unsplit run, greedy and sampled)
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, true);
    defer mv.deinit();
    var kv = try ernie.backend.Ernie.init(gpu.gpa, &mv, 4);
    defer kv.deinit();
    // the backend on a pool just wide enough for the four streams below, each lane opened for its prompt and reply
    const P = ernie.model.Paging;
    const cap = ernie.backend.Ernie.positions;
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, false);
    defer mp.deinit();
    try mp.page(2 * P.pages(cap(2400, drawn)) + 2 * P.pages(cap(300, drawn)));
    var kp = try ernie.backend.Ernie.init(gpu.gpa, &mp, 4);
    defer kp.deinit();

    // two prompts: one past DSA's first choosing row (2,176), one inside the first windows
    var prng = std.Random.DefaultPrng.init(0x6465_636f);
    const long = try a.alloc(u32, 2400);
    for (long) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const short = try a.alloc(u32, 300);
    for (short) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);

    const want = try greedy(a, &m, long);
    const plain = (try lanesRun(a, &kb, &.{.{ .prompt = long }}))[0];
    try check.expect(std.mem.eql(u32, want, plain), "ernie5_5-decode: the lane core's greedy draws {any} differ from the model's {any}", .{ plain, want });
    const s1 = (try lanesRun(a, &kb, &.{.{ .prompt = long, .sampling = sampled }}))[0];
    const s2 = (try lanesRun(a, &kb, &.{.{ .prompt = long, .sampling = sampled }}))[0];
    try check.expect(std.mem.eql(u32, s1, s2), "ernie5_5-decode: two sampled runs differ: {any} and {any}", .{ s1, s2 });
    // the draws carry content: greedy steps through ids, and sampling leaves the greedy path somewhere
    try check.expect(plain[0] != plain[drawn - 1], "ernie5_5-decode: the greedy draws stay at {d}", .{plain[0]});
    try check.expect(!std.mem.eql(u32, s1, plain), "ernie5_5-decode: the sampled draws are the greedy ones", .{});
    const cases = [_]Case{ .{ .prompt = long }, .{ .prompt = long, .sampling = sampled }, .{ .prompt = short }, .{ .prompt = short, .sampling = sampled } };
    const together = try lanesRun(a, &kb, &cases);
    var differ: usize = 0;
    for (cases, together) |c, t| {
        const alone = (try lanesRun(a, &kb, &.{c}))[0];
        differ += @intFromBool(!std.mem.eql(u32, alone, t));
    }
    std.debug.print("ernie5_5-decode: greedy {any}; sampled {any}; four together {any} {any} {any} {any}\n", .{ plain, s1, together[0], together[1], together[2], together[3] });
    try check.expect(differ == 0, "ernie5_5-decode: {d} of 4 streams run together differ from their runs alone", .{differ});
    // the server's prefill steps, 100 prompt rows a chunk
    const stepped = try oneRun(a, &kb, .{ .prompt = long }, 100, null, 0, null);
    try check.expect(std.mem.eql(u32, stepped.out, plain), "ernie5_5-decode: the prompt in prefill steps draws {any}, not {any}", .{ stepped.out, plain });
    // a kept prefix: the pass cut and saved at its mark (1,000), a request resumed there, and one whose `at` misses
    var kept_differ: usize = 0;
    for ([_]*ernie.backend.Ernie{ &kb, &kv, &kp }) |b| {
        var keeper: Keeper = .{ .kb = b };
        const keeping = try oneRun(a, b, .{ .prompt = long, .sampling = sampled }, null, null, 0, &keeper);
        try check.expect(keeper.saved != null, "ernie5_5-decode: no state kept at the mark", .{});
        const ks = keeper.saved.?;
        defer ernie.snap.drop(gpu.gpa, ks);
        const resumed = try oneRun(a, b, .{ .prompt = long, .sampling = sampled }, null, ks, 1000, null);
        const missed = try oneRun(a, b, .{ .prompt = long, .sampling = sampled }, null, ks, 999, null);
        const greedy_resumed = try oneRun(a, b, .{ .prompt = long }, 100, ks, 1000, null);
        kept_differ += @intFromBool(keeping.failed or !std.mem.eql(u32, keeping.out, s1));
        kept_differ += @intFromBool(resumed.failed or resumed.cached != 1000 or !std.mem.eql(u32, resumed.out, s1));
        kept_differ += @intFromBool(!missed.failed or missed.cached != 0 or !std.mem.eql(u32, missed.out, s1));
        kept_differ += @intFromBool(greedy_resumed.failed or greedy_resumed.cached != 1000 or !std.mem.eql(u32, greedy_resumed.out, plain));
    }
    try check.expect(kept_differ == 0, "ernie5_5-decode: {d} of 12 kept-prefix runs differ from the fresh ones or miscount", .{kept_differ});
    mp.shufflePages(5);
    const on_pages = try lanesRun(a, &kp, &cases);
    var paged_differ: usize = 0;
    for (together, on_pages) |t, q| paged_differ += @intFromBool(!std.mem.eql(u32, t, q));
    try check.expect(paged_differ == 0 and mp.paging.?.pool.idle(), "ernie5_5-decode: on pool pages {d} of 4 streams differ (idle after: {})", .{ paged_differ, mp.paging.?.pool.idle() });
    // the virtual ranks' greedy windows on each rank's half of the head (halves.zig), then on the whole head
    try check.expect(kv.halves, "ernie5_5-decode: the virtual ranks' greedy windows are not on the head's halves", .{});
    const vg = (try lanesRun(a, &kv, &.{.{ .prompt = long }}))[0];
    const vs = (try lanesRun(a, &kv, &.{.{ .prompt = long, .sampling = sampled }}))[0];
    // the short prompt's draws in the lower half, the long's in the upper
    const vt = (try lanesRun(a, &kv, &.{.{ .prompt = short }}))[0];
    kv.halves = false;
    const vw = (try lanesRun(a, &kv, &.{.{ .prompt = long }}))[0];
    kv.halves = true;
    try check.expect(std.mem.eql(u32, vg, plain) and std.mem.eql(u32, vw, plain) and std.mem.eql(u32, vs, s1) and std.mem.eql(u32, vt, together[2]), "ernie5_5-decode: two virtual ranks draw greedy {any} (the whole head {any}, the short prompt {any}) and sampled {any}", .{ vg, vw, vt, vs });
    // copied drafts: the prompt ends 1790 .. 1781 inside an earlier run 1800 .. 1700, which the greedy draws follow
    const copy_prompt = try a.alloc(u32, 611);
    for (copy_prompt, 0..) |*x, i| x.* = switch (i) {
        300...400 => @intCast(1800 - (i - 300)),
        601...610 => @intCast(1790 - (i - 601)),
        else => prng.random().uintLessThan(u32, w.config.vocab),
    };
    var copy_differ: usize = 0;
    var plain_drafted: u64 = 0;
    var accepted = [2]u64{ 0, 0 };
    var offered = [2]u64{ 0, 0 };
    for ([_]*ernie.backend.Ernie{ &kb, &kv, &kp }) |b| for ([_]?lanes.Sampling{ null, sampled }, 0..) |smp, i| {
        const off = try copyRun(a, b, .{ .prompt = copy_prompt, .sampling = smp }, false);
        const on = try copyRun(a, b, .{ .prompt = copy_prompt, .sampling = smp }, true);
        copy_differ += @intFromBool(!std.mem.eql(u32, off.out, on.out));
        plain_drafted += off.drafted;
        accepted[i] += on.accepted;
        offered[i] += on.drafted;
    };
    std.debug.print("ernie5_5-decode: copied drafts accepted greedy {d} of {d}, sampled {d} of {d}\n", .{ accepted[0], offered[0], accepted[1], offered[1] });
    try check.expect(copy_differ == 0 and plain_drafted == 0, "ernie5_5-decode: with copied drafts {d} of 6 runs differ from \"draft\": false (which drafted {d})", .{ copy_differ, plain_drafted });
    try check.expect(accepted[0] > 0, "ernie5_5-decode: no copied draft accepted greedy ({d} offered)", .{offered[0]});
    // copies of the plain runs' tokens, each third wrong: windows land in part and roll back, alone and in pairs
    var oracle_differ: usize = 0;
    var landed = [2]u64{ 0, 0 };
    var refused = [2]u64{ 0, 0 };
    const pair = [_]Case{ .{ .prompt = long }, .{ .prompt = long, .sampling = sampled } };
    const pair_want = [_][]const u32{ plain, s1 };
    for ([_]*ernie.backend.Ernie{ &kb, &kv, &kp }) |b| {
        for (pair, pair_want, 0..) |c, wt, i| {
            const r = (try oracleRuns(a, b, &.{c}, &.{wt}, true))[0];
            oracle_differ += @intFromBool(!std.mem.eql(u32, r.out, wt));
            landed[i] += r.accepted;
            refused[i] += r.drafted - r.accepted;
        }
        const both = try oracleRuns(a, b, &pair, &pair_want, true);
        for (both, pair_want) |r, wt| oracle_differ += @intFromBool(!std.mem.eql(u32, r.out, wt));
    }
    std.debug.print("ernie5_5-decode: planted copies landed greedy {d} (refused {d}), sampled {d} (refused {d})\n", .{ landed[0], refused[0], landed[1], refused[1] });
    try check.expect(oracle_differ == 0, "ernie5_5-decode: with planted copies {d} of 12 streams differ from their plain runs", .{oracle_differ});
    try check.expect(landed[0] > 0 and refused[0] > 0 and landed[1] > 0 and refused[1] > 0, "ernie5_5-decode: planted copies landed {any} and refused {any} (greedy, sampled): each needs both", .{ landed, refused });
    check.pass("ernie5_5-decode: the lane core on the ERNIE backend at one rank (layers [128, 128, -2], MoE in layers 1 and 2, vocab {d}): {d} greedy draws equal the model's own, two sampled runs equal, four streams (greedy and sampled, 2,400 and 300 tokens) together equal each alone; two virtual ranks draw the same, greedy and sampled; the four together on a pool just wide enough, its pages shuffled, draw the same and leave it idle; the prompt in prefill steps of 100 rows draws the same, a pass saved at its mark (1,000) and requests resumed there (cached 1,000, sampled and greedy in prefill steps) draw as fresh ones, and one whose position misses refills from 0, unsplit, on two virtual ranks and on pages; with the lane core's copied drafts in windows of up to {d} rows, greedy and sampled, unsplit, on two virtual ranks and on pages, the draws equal \"draft\": false's, {d} greedy copies accepted; copies of the plain runs' tokens planted wrong in places land in part and roll back ({d} and {d} rows landed, greedy and sampled), alone and two streams together, as the plain runs", .{ w.config.vocab, drawn, kb.facts().exact_width, accepted[0], landed[0], landed[1] });
}
