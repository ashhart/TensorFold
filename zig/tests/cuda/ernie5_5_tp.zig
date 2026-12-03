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

pub fn run(gpu: check.Gpu, ckpt: []const u8, rank: c_int, world: c_int, id_path: []const u8) !void {
    _ = id_path;
    try check.expect(world == 1 and rank == 0, "ernie5_5-tp: rank {d} of world {d}: only world 1 so far", .{ rank, world });
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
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

    var prng = std.Random.DefaultPrng.init(0x6572_6e69);
    const ids = try a.alloc(u32, prompt_len);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const g = try generate(a, &m, ids, drawn, greedy);
    const gv = try generate(a, &mv, ids, drawn, greedy);
    const p = try generate(a, &m, ids, drawn, sampled);
    const pv = try generate(a, &mv, ids, drawn, sampled);
    std.debug.print("ernie5_5-tp: {d} layers, vocab {d}, loaded in {d} ms; a {d}-token prompt, then {d} draws\n", .{ w.config.layers, w.config.vocab, load_ms, prompt_len, drawn });
    const hg, const hp, const hgv, const hpv = .{ hash(g), hash(p), hash(gv), hash(pv) };
    std.debug.print("ernie5_5-tp: world 1 unsplit greedy {s} {any}\n", .{ &hg, g.tokens });
    std.debug.print("ernie5_5-tp: world 1 unsplit sampled {s} {any}\n", .{ &hp, p.tokens });
    std.debug.print("ernie5_5-tp: world 1 two virtual ranks greedy {s}, sampled {s}\n", .{ &hgv, &hpv });
    try check.expect(same(g, gv) and same(p, pv), "ernie5_5-tp: two virtual ranks differ from the unsplit run (greedy {}, sampled {})", .{ !same(g, gv), !same(p, pv) });
    check.pass("ernie5_5-tp: {d} layers of the release, vocab {d}: a {d}-token prompt and {d} greedy and {d} sampled draws, every step's logits byte-identical unsplit and on two virtual ranks", .{ w.config.layers, w.config.vocab, prompt_len, drawn, drawn });
}
