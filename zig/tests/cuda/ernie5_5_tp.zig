//! `ernie5_5-tp`: a release checkpoint cut by layers (tools/ernie5_5/ernie5_5_cut.py) through the whole model.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// A prompt past 2,176 positions, where DSA's top 2,048 starts to choose, then greedy and sampled draws.
const prompt_len = 2400;
const drawn = 16;
const rows = 256;
const positions = 4096;

/// A run's draws and each step's logits.
const Run = struct { tokens: []u32, logits: []f32 };

fn greedy(xs: []const f32, _: *std.Random.DefaultPrng) u32 {
    var best: usize = 0;
    for (xs, 0..) |v, i| if (v > xs[best]) {
        best = i;
    };
    return @intCast(best);
}

/// A draw from softmax(logits) at temperature 1, in float64 on the host: the same logits draw the same token.
fn sampled(xs: []const f32, prng: *std.Random.DefaultPrng) u32 {
    var top: f32 = xs[0];
    for (xs) |v| top = @max(top, v);
    var sum: f64 = 0;
    for (xs) |v| sum += @exp(@as(f64, v - top));
    var u = prng.random().float(f64) * sum;
    for (xs, 0..) |v, i| {
        u -= @exp(@as(f64, v - top));
        if (u <= 0) return @intCast(i);
    }
    return @intCast(xs.len - 1);
}

/// The prompt fed in chunks of `rows`, then `count` draws by `pick` from a fixed seed.
fn generate(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, count: usize, pick: anytype) !Run {
    var st = try m.open();
    defer m.close(&st);
    try m.feed(&st, ids);
    const v: usize = m.w.config.vocab;
    var prng = std.Random.DefaultPrng.init(0x7470);
    var r: Run = .{ .tokens = try a.alloc(u32, count), .logits = try a.alloc(f32, count * v) };
    for (r.tokens, 0..) |*t, i| {
        const row = r.logits[i * v ..][0..v];
        try m.readLogits(row);
        t.* = pick(row, &prng);
        if (i + 1 < count) try m.feed(&st, &.{t.*});
    }
    return r;
}

/// The first 16 hex digits of sha256 over a run's tokens and logits, the line the ranks' runs are compared by.
fn hash(r: Run) [16]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(std.mem.sliceAsBytes(r.tokens));
    h.update(std.mem.sliceAsBytes(r.logits));
    const d = h.finalResult();
    return std.fmt.bytesToHex(d[0..8].*, .lower);
}

fn same(x: Run, y: Run) bool {
    return std.mem.eql(u32, x.tokens, y.tokens) and std.mem.eql(u8, std.mem.sliceAsBytes(x.logits), std.mem.sliceAsBytes(y.logits));
}

/// World 2's communicator behind the rank key proof: tp_watch.start (TF_RANK_SECRET_FILE, NCCL_COMM_ID), then the id.
fn communicator(gpu: check.Gpu, lib: *const cuda.nccl.Library, rank: c_int) !cuda.nccl.Comm {
    try cuda.tp_watch.start(gpu.io, @intCast(rank), 2);
    var id: cuda.nccl.UniqueId = undefined;
    if (rank == 0) {
        try lib.check(lib.api.ncclGetUniqueId(&id), "ncclGetUniqueId");
        cuda.tp_watch.sendId(&id.internal);
    } else id.internal = try cuda.tp_watch.takeId(gpu.io);
    var comm: cuda.nccl.Comm = null;
    try lib.check(lib.api.ncclCommInitRank(&comm, 2, id, rank), "ncclCommInitRank");
    return comm;
}

/// World 2's end: each rank's sha256 of its runs, gathered over NCCL and equal; a line closing after it is expected.
fn meet(gpu: check.Gpu, lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, s: cuda.Stream, runs: []const Run) !void {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    for (runs) |r| {
        h.update(std.mem.sliceAsBytes(r.tokens));
        h.update(std.mem.sliceAsBytes(r.logits));
    }
    const mine = h.finalResult();
    cuda.tp_watch.ended();
    var send = try cuda.DeviceBuffer.fromHost(gpu.d, &mine);
    defer send.free();
    var recv = try cuda.DeviceBuffer.alloc(gpu.d, 2 * mine.len);
    defer recv.free();
    try lib.check(lib.api.ncclAllGather(send.ptr, recv.ptr, mine.len, .u8, comm, s.handle), "ncclAllGather");
    try s.synchronize();
    var both: [2 * mine.len]u8 = undefined;
    try recv.download(0, &both);
    try check.expect(std.mem.eql(u8, both[0..mine.len], both[mine.len..]), "ernie5_5-tp: the two ranks' runs differ", .{});
}

/// Unsplit against two virtual ranks (world 1) or the real split (world 2), off and on shuffled pool pages.
pub fn run(gpu: check.Gpu, ckpt: []const u8, rank: c_int, world: c_int) !void {
    try check.expect((world == 1 and rank == 0) or (world == 2 and (rank == 0 or rank == 1)), "ernie5_5-tp: rank {d} of world {d}: worlds 1 and 2", .{ rank, world });
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib: ?cuda.nccl.Library = if (world == 2) try cuda.nccl.Library.open() else null;
    defer if (lib) |*l| l.close();
    const comm: cuda.nccl.Comm = if (lib) |*l| try communicator(gpu, l, rank) else null;
    defer if (lib) |*l| {
        _ = l.api.ncclCommDestroy(comm);
    };
    const t0 = std.Io.Clock.awake.now(gpu.io);
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, ckpt, null);
    defer w.deinit();
    const load_ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(gpu.io)).nanoseconds, 1_000_000);
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    if (lib) |*l| mv.peer = .{ .lib = l, .comm = comm, .rank = @intCast(rank) };
    const pool = ernie.model.Paging.pages(positions) + 3;
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mp.deinit();
    try mp.page(pool);
    var mvp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mvp.deinit();
    try mvp.page(pool);
    if (lib) |*l| mvp.peer = .{ .lib = l, .comm = comm, .rank = @intCast(rank) };
    const split = if (world == 2) "the real split" else "two virtual ranks";

    var prng = std.Random.DefaultPrng.init(0x6572_6e69);
    const ids = try a.alloc(u32, prompt_len);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const g = try generate(a, &m, ids, drawn, greedy);
    const gv = try generate(a, &mv, ids, drawn, greedy);
    const p = try generate(a, &m, ids, drawn, sampled);
    const pv = try generate(a, &mv, ids, drawn, sampled);
    mp.shufflePages(1);
    const gp = try generate(a, &mp, ids, drawn, greedy);
    mvp.shufflePages(2);
    const gvp = try generate(a, &mvp, ids, drawn, greedy);
    mp.shufflePages(3);
    const pp = try generate(a, &mp, ids, drawn, sampled);
    mvp.shufflePages(4);
    const pvp = try generate(a, &mvp, ids, drawn, sampled);
    // world 2: each rank's half of the routed experts alone, as a served rank loads them; unsplit, it is refused
    var halves: [2]Run = undefined;
    if (lib) |*l| {
        var wh = try ernie.weights.loadHalf(gpu.gpa, gpu.io, gpu.d, ckpt, null, @intCast(rank));
        defer wh.deinit();
        const refused = if (ernie.model.Model.init(gpu.gpa, gpu.d, s, &wh, &k, rows, positions, false)) |v| blk: {
            var y = v;
            y.deinit();
            break :blk false;
        } else |e| e == error.HalfExperts;
        try check.expect(refused, "ernie5_5-tp: a model on half the experts ran unsplit", .{});
        var mh = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &wh, &k, rows, positions, true);
        defer mh.deinit();
        mh.peer = .{ .lib = l, .comm = comm, .rank = @intCast(rank) };
        halves = .{ try generate(a, &mh, ids, drawn, greedy), try generate(a, &mh, ids, drawn, sampled) };
        const hh, const hs = .{ hash(halves[0]), hash(halves[1]) };
        std.debug.print("ernie5_5-tp: rank {d} of world 2 on its half of the experts: weights {d} B (all of them {d} B), greedy {s}, sampled {s}\n", .{ rank, wh.uploaded(), w.uploaded(), &hh, &hs });
    }
    const idle = mp.paging.?.pool.idle() and mvp.paging.?.pool.idle();
    std.debug.print("ernie5_5-tp: rank {d} of world {d}: {d} layers, vocab {d}, loaded in {d} ms; a {d}-token prompt, then {d} draws\n", .{ rank, world, w.config.layers, w.config.vocab, load_ms, prompt_len, drawn });
    const hg, const hp, const hgv, const hpv = .{ hash(g), hash(p), hash(gv), hash(pv) };
    std.debug.print("ernie5_5-tp: rank {d} of world {d} unsplit greedy {s} {any}\n", .{ rank, world, &hg, g.tokens });
    std.debug.print("ernie5_5-tp: rank {d} of world {d} unsplit sampled {s} {any}\n", .{ rank, world, &hp, p.tokens });
    std.debug.print("ernie5_5-tp: rank {d} of world {d} {s} greedy {s}, sampled {s}\n", .{ rank, world, split, &hgv, &hpv });
    const hgp, const hpp, const hgvp, const hpvp = .{ hash(gp), hash(pp), hash(gvp), hash(pvp) };
    std.debug.print("ernie5_5-tp: rank {d} of world {d} on shuffled pages: unsplit greedy {s}, sampled {s}; {s} greedy {s}, sampled {s}\n", .{ rank, world, &hgp, &hpp, split, &hgvp, &hpvp });
    if (lib) |*l| try meet(gpu, l, comm, s, &.{ g, gv, p, pv, gp, gvp, pp, pvp, halves[0], halves[1] });
    try check.expect(same(g, gv) and same(p, pv), "ernie5_5-tp: {s} differs from the unsplit run (greedy {}, sampled {})", .{ split, !same(g, gv), !same(p, pv) });
    if (lib != null) try check.expect(same(g, halves[0]) and same(p, halves[1]), "ernie5_5-tp: on half the experts the split differs from the unsplit run (greedy {}, sampled {})", .{ !same(g, halves[0]), !same(p, halves[1]) });
    try check.expect(same(g, gp) and same(p, pp) and same(g, gvp) and same(p, pvp), "ernie5_5-tp: on pages the run differs (unsplit greedy {}, sampled {}; {s} greedy {}, sampled {})", .{ !same(g, gp), !same(p, pp), split, !same(g, gvp), !same(p, pvp) });
    try check.expect(idle, "ernie5_5-tp: a pool is not idle after its streams", .{});
    check.pass("ernie5_5-tp: rank {d} of world {d}, {d} layers of the release, vocab {d}: a {d}-token prompt and {d} greedy and {d} sampled draws, every step's logits byte-identical unsplit and on {s}, off and on shuffled pool pages{s}; the pools idle after", .{ rank, world, w.config.layers, w.config.vocab, prompt_len, drawn, drawn, split, if (lib != null) " and on each rank's half of the experts, the same on both ranks" else "" });
}
