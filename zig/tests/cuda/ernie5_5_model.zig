//! `ernie5_5-model`: the first GPU gate's folder through the whole model on one GPU, greedy, however the prompt is fed.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// HCA, HCA and DSA, each with the dense feed-forward, vocab 2,048, one tap; decisive (the margins far from ties).
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "3" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-model";
/// The prompt, the draws, every step's and prompt row's logits, for the float64 reference (ernie5_5_ref_model.py).
const out_file = ".zig-cache/tmp/ernie5_5-model.out";
/// A prompt past 2,176 positions, where DSA's top 2,048 starts to choose, and the tokens drawn after it.
const prompt_len = 2400;
const drawn = 16;
const taught = 6;
const rows = 256;
const positions = 4096;

/// A run's draws, each step's logits (the prompt's last row's first), and the least top-1 margin.
const Run = struct { tokens: []u32, logits: []f32, margin: f32 };

fn argmax(xs: []const f32) struct { at: u32, margin: f32 } {
    var best: usize = 0;
    for (xs, 0..) |v, i| if (v > xs[best]) {
        best = i;
    };
    var second: f32 = -std.math.inf(f32);
    for (xs, 0..) |v, i| if (i != best and v > second) {
        second = v;
    };
    return .{ .at = @intCast(best), .margin = xs[best] - second };
}

/// The prompt fed in `cuts` (the rest whole), then `count` greedy draws.
fn generate(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, cuts: []const usize, count: usize) !Run {
    var st = try m.open();
    defer m.close(&st);
    var at: usize = 0;
    for (cuts) |n| {
        try m.feed(&st, ids[at..][0..n]);
        at += n;
    }
    if (at < ids.len) try m.feed(&st, ids[at..]);
    const v: usize = m.w.config.vocab;
    var r: Run = .{ .tokens = try a.alloc(u32, count), .logits = try a.alloc(f32, count * v), .margin = std.math.inf(f32) };
    for (r.tokens, 0..) |*t, i| {
        const row = r.logits[i * v ..][0..v];
        try m.readLogits(row);
        const best = argmax(row);
        t.* = best.at;
        r.margin = @min(r.margin, best.margin);
        if (i + 1 < count) try m.feed(&st, &.{best.at});
    }
    return r;
}

/// Every prompt row's logits, the prompt fed a row at a time.
fn promptRows(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32) ![]f32 {
    var st = try m.open();
    defer m.close(&st);
    const v: usize = m.w.config.vocab;
    const out = try a.alloc(f32, ids.len * v);
    for (ids, 0..) |id, r| {
        try m.feed(&st, &.{id});
        try m.readLogits(out[r * v ..][0..v]);
    }
    return out;
}

fn same(x: []const f32, y: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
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
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    // two virtual ranks on the same weights: attention and the feed-forward split as at world 2
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    const v: usize = w.config.vocab;

    var prng = std.Random.DefaultPrng.init(0x6d6f_6465);
    const ids = try a.alloc(u32, prompt_len);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const t0 = std.Io.Clock.awake.now(gpu.io);
    const whole = try generate(a, &m, ids, &.{}, drawn);
    const ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(gpu.io)).nanoseconds, 1_000_000);
    // cuts across the window's first edge, a block's end, and DSA's first choosing row (2,176)
    const cut = try generate(a, &m, ids, &.{ 1, 127, 1, 2047, 100 }, drawn);
    const ones = try a.alloc(usize, prompt_len);
    @memset(ones, 1);
    const by_row = try generate(a, &m, ids, ones, drawn);
    // taught: the prompt and the first draws fed as one prompt, then the rest drawn
    const taught_ids = try a.alloc(u32, prompt_len + taught);
    @memcpy(taught_ids[0..prompt_len], ids);
    @memcpy(taught_ids[prompt_len..], whole.tokens[0..taught]);
    const tail = try generate(a, &m, taught_ids, &.{}, drawn - taught);
    const virt = try generate(a, &mv, ids, &.{}, drawn);
    const virt_cut = try generate(a, &mv, ids, &.{ 1, 127, 1, 2047, 100 }, drawn);
    // across the prompt (#3476): every prompt row's logits on two virtual ranks against the unsplit run's
    const rows_unsplit = try promptRows(a, &m, ids);
    const rows_virtual = try promptRows(a, &mv, ids);

    var distinct: usize = 0;
    for (whole.tokens, 0..) |t, i| distinct += @intFromBool(std.mem.indexOfScalar(u32, whole.tokens[0..i], t) == null);
    std.debug.print("ernie5_5-model: the prompt's last id {d}; drawn {any} ({d} distinct); least top-1 margin {e:.3}; the prompt and {d} draws in {d} ms\n", .{ ids[prompt_len - 1], whole.tokens, distinct, whole.margin, drawn, ms });
    // the record for the float64 reference: counts, the prompt, the draws, every step's logits
    {
        var f = try cwd.createFile(gpu.io, out_file, .{});
        defer f.close(gpu.io);
        var buf: [4096]u8 = undefined;
        var fw = f.writer(gpu.io, &buf);
        const wr = &fw.interface;
        for ([_]usize{ prompt_len, drawn, v }) |n| try wr.writeInt(u32, @intCast(n), .little);
        for (ids) |x| try wr.writeInt(u32, x, .little);
        for (whole.tokens) |x| try wr.writeInt(u32, x, .little);
        try wr.writeAll(std.mem.sliceAsBytes(whole.logits));
        try wr.writeAll(std.mem.sliceAsBytes(rows_unsplit));
        try wr.flush();
    }
    try check.expect(distinct > 1, "ernie5_5-model: every draw is {d}: the fixture echoes its input", .{whole.tokens[0]});
    try check.expect(same(whole.logits, cut.logits) and same(whole.logits, by_row.logits), "ernie5_5-model: a step's logits differ in chunks ({}) or by row ({})", .{ !same(whole.logits, cut.logits), !same(whole.logits, by_row.logits) });
    try check.expect(same(whole.logits[taught * v ..], tail.logits), "ernie5_5-model: the taught continuation's logits differ", .{});
    try check.expect(same(rows_unsplit, rows_virtual), "ernie5_5-model: a prompt row's logits differ on two virtual ranks", .{});
    try check.expect(same(whole.logits[0..v], rows_unsplit[(prompt_len - 1) * v ..]), "ernie5_5-model: the prompt's last row differs fed whole and a row at a time", .{});
    try check.expect(same(whole.logits, virt.logits) and same(whole.logits, virt_cut.logits), "ernie5_5-model: two virtual ranks' logits differ from the unsplit run's (whole {}, in chunks {})", .{ !same(whole.logits, virt.logits), !same(whole.logits, virt_cut.logits) });
    check.pass("ernie5_5-model: layers [128, 128, -2], every one dense, vocab {d}, decisive: a {d}-token prompt and {d} greedy draws ({d} distinct); every step's logits byte-identical whole, in chunks across 128, 2,176 and a block's end, row by row, from the prompt with the first {d} taught, and on two virtual ranks whole, in chunks and at every prompt row; least top-1 margin {e:.3}", .{ v, prompt_len, drawn, distinct, taught, whole.margin });
}
