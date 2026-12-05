//! `ernie5_5-long`: a release cut by layers through a long prompt, its DSA rows on the pool's pages or not.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

const drawn = 16;
const rows = 256;
/// Chunks across the window's first edge, a block's end, a page's end and the next page's.
const cuts = [_]usize{ 1, 127, 1, 4095, 511 };

/// A run's greedy draws and each step's logits.
const Run = struct { tokens: []u32, logits: []f32 };

fn argmax(xs: []const f32) u32 {
    var best: usize = 0;
    for (xs, 0..) |v, i| if (v > xs[best]) {
        best = i;
    };
    return @intCast(best);
}

/// The prompt fed in `cut` (the rest whole), then `drawn` greedy draws.
fn generate(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, cut: []const usize) !Run {
    var st = try m.openFor(ids.len + drawn);
    defer m.close(&st);
    var at: usize = 0;
    for (cut) |n| {
        try m.feed(&st, ids[at..][0..n]);
        at += n;
    }
    try m.feed(&st, ids[at..]);
    const v: usize = m.w.config.vocab;
    var r: Run = .{ .tokens = try a.alloc(u32, drawn), .logits = try a.alloc(f32, drawn * v) };
    for (r.tokens, 0..) |*t, i| {
        const row = r.logits[i * v ..][0..v];
        try m.readLogits(row);
        t.* = argmax(row);
        if (i + 1 < drawn) try m.feed(&st, &.{t.*});
    }
    return r;
}

/// The first 16 hex digits of sha256 over a run's tokens and logits.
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

/// `tokens` prompt tokens on own rows, shuffled pages whole and in chunks, and virtual ranks on pages: the same logits.
pub fn run(gpu: check.Gpu, ckpt: []const u8, tokens: usize) !void {
    var most: usize = 0;
    for (cuts) |n| most += n;
    try check.expect(tokens > most, "ernie5_5-long: {d} tokens: past the chunks' {d}", .{ tokens, most });
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, ckpt, null);
    defer w.deinit();
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    if (w.tfq6Layers() > 0) try k.withTfq6(gpu.d, rows * w.config.moe.topk); // a folder with moe_L{NN}.tffp6
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const positions: u32 = @intCast(tokens + drawn);
    const P = ernie.model.Paging;
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mp.deinit();
    try mp.page(P.pages(positions) + 3);
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    try mv.page(P.pages(positions) + 3);

    var prng = std.Random.DefaultPrng.init(0x6c6f_6e67);
    const ids = try a.alloc(u32, tokens);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const own = try generate(a, &m, ids, &.{});
    mp.shufflePages(1);
    const paged = try generate(a, &mp, ids, &.{});
    mp.shufflePages(2);
    const cut = try generate(a, &mp, ids, &cuts);
    mv.shufflePages(3);
    const virt = try generate(a, &mv, ids, &.{});
    const idle = mp.paging.?.pool.idle() and mv.paging.?.pool.idle();
    const h = hash(own);
    std.debug.print("ernie5_5-long: {d} layers, a {d}-token prompt and {d} greedy draws {s} {any}\n", .{ w.config.layers, tokens, drawn, &h, own.tokens });
    try check.expect(same(own, paged) and same(own, cut) and same(own, virt), "ernie5_5-long: on pages ({}), in chunks ({}) or on two virtual ranks ({}) the run differs", .{ !same(own, paged), !same(own, cut), !same(own, virt) });
    try check.expect(idle, "ernie5_5-long: a pool is not idle after its streams", .{});
    check.pass("ernie5_5-long: {d} layers of the release, a {d}-token prompt and {d} greedy draws ({s}), every step's logits byte-identical on the stream's own rows, on shuffled pool pages whole and in chunks, and on two virtual ranks on pages; the pools idle after", .{ w.config.layers, tokens, drawn, &h });
}
