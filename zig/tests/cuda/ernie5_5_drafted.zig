//! `ernie5_5-drafted`: the bundled DSpark through the lane core (lanes.drafted): drafted equals plain, alone and four.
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
const dir = ".zig-cache/tmp/ernie5_5-drafted";
const drawn = 24;
const sampled: lanes.Sampling = .{ .seed = 7, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };

const Case = struct { prompt: []const u32, sampling: ?lanes.Sampling = null };
const Result = struct { out: []u32, accepted: u64, drafted: u64 };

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

/// Cases admitted together on `b`, drafts on or off, run to the end; with `wants`, copies of those tokens too (Oracle).
fn runs(gpa: std.mem.Allocator, b: lanes.backend.Backend, fx: lanes.Model, cases: []const Case, drafts: bool) ![]Result {
    return runsWith(gpa, b, fx, cases, drafts, null, 0);
}

fn runsWith(gpa: std.mem.Allocator, b: lanes.backend.Backend, fx: lanes.Model, cases: []const Case, drafts: bool, wants: ?[]const []const u32, vocab: u32) ![]Result {
    var cfg = try lanes.Config.init(gpa, fx, fx.exact_width, fx.exact_width - 1);
    defer cfg.deinit(gpa);
    cfg.timed = false;
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(gpa, &cfg, b, clock.clock());
    defer engine.deinit();
    const streams = try gpa.alloc(lanes.Stream, cases.len);
    const oracles = try gpa.alloc(Oracle, cases.len);
    for (cases, streams, oracles, 0..) |c, *s, *o, i| {
        o.* = .{ .want = if (wants) |wt| wt[i] else &.{}, .prompt = c.prompt.len, .vocab = vocab };
        const p: ?lanes.proposer.Proposer = if (wants != null) .{ .ptr = o, .vtable = &Oracle.vtable } else null;
        s.* = try lanes.Stream.init(gpa, .{ .id = "d", .prompt = c.prompt, .max_new = drawn, .sampling = c.sampling, .drafts = drafts, .proposer = p });
    }
    defer for (streams) |*s| s.deinit(gpa);
    for (streams) |*s| try engine.addStream(s);
    while (engine.activeCount() > 0) try engine.step();
    const out = try gpa.alloc(Result, cases.len);
    for (out, streams) |*r, *s| r.* = .{ .out = try gpa.dupe(u32, s.emitted()), .accepted = s.accepted, .drafted = s.drafted };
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
    try w.loadDraft(gpu.io, gpu.d, dir);
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, false);
    defer m.deinit();
    var kb = try ernie.backend.Ernie.init(gpu.gpa, &m, 4);
    defer kb.deinit();
    const dd = try ernie.drafter.Drafter.init(gpu.gpa, &m, false);
    defer dd.deinit();
    var wrapped = try lanes.drafted.Drafted.init(gpu.gpa, kb.backend(), dd.drafter());
    defer wrapped.deinit();
    const fx = wrapped.facts(kb.facts());

    var prng = std.Random.DefaultPrng.init(0x6472_6166);
    const long = try a.alloc(u32, 600);
    for (long) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const short = try a.alloc(u32, 100);
    for (short) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const cases = [_]Case{ .{ .prompt = long }, .{ .prompt = long, .sampling = sampled }, .{ .prompt = short }, .{ .prompt = short, .sampling = sampled } };

    var differ: usize = 0;
    var alone_differ: usize = 0;
    var drafted: u64 = 0;
    var accepted: u64 = 0;
    const together = try runs(a, wrapped.backend(), fx, &cases, true);
    const wants = try a.alloc([]const u32, cases.len);
    for (cases, together, wants) |c, t, *want| {
        const plain = (try runs(a, kb.backend(), kb.facts(), &.{c}, false))[0];
        want.* = plain.out;
        const alone = (try runs(a, wrapped.backend(), fx, &.{c}, true))[0];
        differ += @intFromBool(!std.mem.eql(u32, plain.out, alone.out));
        alone_differ += @intFromBool(!std.mem.eql(u32, alone.out, t.out));
        drafted += alone.drafted;
        accepted += alone.accepted;
        std.debug.print("ernie5_5-drafted: prompt {d} {s}: plain {any}; drafted {any}, {d} of {d} drafts accepted\n", .{ c.prompt.len, if (c.sampling != null) "sampled" else "greedy", plain.out, alone.out, alone.accepted, alone.drafted });
    }
    try check.expect(differ == 0, "ernie5_5-drafted: {d} of 4 drafted runs differ from plain", .{differ});
    try check.expect(alone_differ == 0, "ernie5_5-drafted: {d} of 4 streams drafted together differ from alone", .{alone_differ});
    try check.expect(drafted > 0, "ernie5_5-drafted: vacuous: the draft proposed nothing", .{});
    // copies of the plain tokens beside the draft (each third wrong): windows land several rows, the kept taps absorbed
    const copied = try runsWith(a, wrapped.backend(), fx, &cases, true, wants, w.config.vocab);
    var copy_differ: usize = 0;
    var copy_accepted: u64 = 0;
    var copy_drafted: u64 = 0;
    for (copied, wants) |r, want| {
        copy_differ += @intFromBool(!std.mem.eql(u32, r.out, want));
        copy_accepted += r.accepted;
        copy_drafted += r.drafted;
    }
    std.debug.print("ernie5_5-drafted: with copies beside the draft, four together: {d} of {d} drafts accepted\n", .{ copy_accepted, copy_drafted });
    try check.expect(copy_differ == 0, "ernie5_5-drafted: {d} of 4 runs with copies beside the draft differ from plain", .{copy_differ});
    try check.expect(copy_accepted > 2 * accepted, "ernie5_5-drafted: copies landed {d} drafts, the draft alone {d}: few windows land several rows", .{ copy_accepted, accepted });
    // the target on two virtual ranks, as a served rank of two runs it: the draft, unsplit on its buffers, the same
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, true);
    defer mv.deinit();
    var vb = try ernie.backend.Ernie.init(gpu.gpa, &mv, 4);
    defer vb.deinit();
    const vd = try ernie.drafter.Drafter.init(gpu.gpa, &mv, false);
    defer vd.deinit();
    var vw = try lanes.drafted.Drafted.init(gpu.gpa, vb.backend(), vd.drafter());
    defer vw.deinit();
    const split = try runs(a, vw.backend(), vw.facts(vb.facts()), &cases, true);
    var split_differ: usize = 0;
    var split_accepted: u64 = 0;
    var together_accepted: u64 = 0;
    for (split, together, wants) |r, t, want| {
        split_differ += @intFromBool(!std.mem.eql(u32, r.out, want));
        split_accepted += r.accepted;
        together_accepted += t.accepted;
    }
    std.debug.print("ernie5_5-drafted: on two virtual ranks, four together: {d} drafts accepted (unsplit {d})\n", .{ split_accepted, together_accepted });
    try check.expect(split_differ == 0 and split_accepted == together_accepted, "ernie5_5-drafted: on two virtual ranks {d} of 4 drafted runs differ from plain, {d} drafts accepted against {d} unsplit", .{ split_differ, split_accepted, together_accepted });
    check.pass("ernie5_5-drafted: the bundled DSpark draft through lanes.drafted on ernie5_5-model's folder: greedy and sampled, prompts of 600 and 100, each drafted run's {d} tokens equal its plain run's, four together equal each alone; {d} of {d} drafts accepted, and with copies beside it {d} of {d} (windows landing several rows) equal plain too; on two virtual ranks the same", .{ drawn, accepted, drafted, copy_accepted, copy_drafted });
}
