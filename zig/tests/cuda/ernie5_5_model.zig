//! `ernie5_5-model`: the first GPU gate's folder through the whole model on one GPU, greedy, however the prompt is fed.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// HCA with the dense feed-forward, then HCA and DSA with MoE, vocab 2,048, one tap; decisive (margins far from ties).
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-model";
/// The same layers on 64 experts: the router's kernel reads the release's 512, so the model refuses them.
const few = edits ++ [_]ernie.load.config_edit.Edit{.{ "n_routed_experts", "64" }};
const few_dir = ".zig-cache/tmp/ernie5_5-model-few";
/// The prompt, the draws, every step's and prompt row's logits, for the float64 reference (ernie5_5_ref_model.py).
const out_file = ".zig-cache/tmp/ernie5_5-model.out";
/// A prompt past 2,176 positions, where DSA's top 2,048 starts to choose, and the tokens drawn after it.
const prompt_len = 2400;
const drawn = 16;
const taught = 6;
const rows = 256;
/// The server's prompt chunk (native's prompt_rows): the same weights at 1,024 rows a call.
const wide = 1024;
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
    return draws(a, m, &st, count);
}

/// The prompt but its last row kept on `from`, restored on m, the last row fed, then `count` greedy draws.
fn resumed(a: std.mem.Allocator, from: *ernie.model.Model, m: *ernie.model.Model, ids: []const u32, count: usize) !Run {
    const k = try kept(a, from, ids[0 .. ids.len - 1]);
    var st = try m.open();
    defer m.close(&st);
    try ernie.snap.restore(a, m, &st, k);
    try m.feed(&st, ids[ids.len - 1 ..]);
    return draws(a, m, &st, count);
}

/// A stream fed `ids` whole, its state after them on the host.
fn kept(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32) !*ernie.snap.Saved {
    var st = try m.open();
    defer m.close(&st);
    try m.feed(&st, ids);
    return ernie.snap.save(a, m, &st, ids.len);
}

/// `count` greedy draws on a fed stream, the first from its last fed row.
fn draws(a: std.mem.Allocator, m: *ernie.model.Model, st: *ernie.model.Stream, count: usize) !Run {
    const v: usize = m.w.config.vocab;
    var r: Run = .{ .tokens = try a.alloc(u32, count), .logits = try a.alloc(f32, count * v), .margin = std.math.inf(f32) };
    for (r.tokens, 0..) |*t, i| {
        const row = r.logits[i * v ..][0..v];
        try m.readLogits(row);
        const best = argmax(row);
        t.* = best.at;
        r.margin = @min(r.margin, best.margin);
        if (i + 1 < count) try m.feed(st, &.{best.at});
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

/// Two streams fed and drawn by turns; the logits are the last fed row's, so each is read right after its own feed.
fn byTurns(a: std.mem.Allocator, m: *ernie.model.Model, ids: [2][]const u32, count: usize) ![2]Run {
    var st: [2]ernie.model.Stream = undefined;
    st[0] = try m.open();
    defer m.close(&st[0]);
    st[1] = try m.open();
    defer m.close(&st[1]);
    const v: usize = m.w.config.vocab;
    var r: [2]Run = undefined;
    for (&r) |*x| x.* = .{ .tokens = try a.alloc(u32, count), .logits = try a.alloc(f32, count * v), .margin = std.math.inf(f32) };
    var at: [2]usize = .{ 0, 0 };
    while (at[0] < ids[0].len or at[1] < ids[1].len) for (0..2) |i| if (at[i] < ids[i].len) {
        const n = @min(rows, ids[i].len - at[i]);
        try m.feed(&st[i], ids[i][at[i]..][0..n]);
        at[i] += n;
        if (at[i] == ids[i].len) try draw(m, &r[i], 0);
    };
    for (1..count) |j| for (0..2) |i| {
        try m.feed(&st[i], &.{r[i].tokens[j - 1]});
        try draw(m, &r[i], j);
    };
    return r;
}

/// Step j's logits (the last fed row's) into r, and its greedy token.
fn draw(m: *ernie.model.Model, r: *Run, j: usize) !void {
    const v: usize = m.w.config.vocab;
    const row = r.logits[j * v ..][0..v];
    try m.readLogits(row);
    r.tokens[j] = argmax(row).at;
}

/// Whether a stream's pages are a run from 0 (the pool's own order): a paged run on them would test no table.
fn inOrder(ids: []const u32) bool {
    for (ids, 0..) |id, i| if (id != i) return false;
    return true;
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
    {
        // planted: a router other than the release's, refused before a row runs
        cwd.deleteTree(gpu.io, few_dir) catch {};
        defer cwd.deleteTree(gpu.io, few_dir) catch {};
        var small = try cwd.createDirPathOpen(gpu.io, few_dir, .{});
        try ernie.load.fixture.write(gpu.gpa, gpu.io, small, try ernie.load.config_edit.edited(a, &few), false);
        small.close(gpu.io);
        var wf = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, few_dir, null);
        defer wf.deinit();
        if (ernie.model.Model.init(gpu.gpa, gpu.d, s, &wf, &k, rows, positions, false)) |bad| {
            var x = bad;
            x.deinit();
            try check.expect(false, "ernie5_5-model: a model on 64 experts opened, its router reading 512", .{});
        } else |e| try check.expect(e == error.RouteShape, "ernie5_5-model: on 64 experts: {s}", .{@errorName(e)});
        check.pass("ernie5_5-model: a folder on 64 experts refused (RouteShape: the router reads the release's 512)", .{});
    }
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    // two virtual ranks on the same weights: attention and the feed-forward split as at world 2
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    var mw = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, wide, positions, false);
    defer mw.deinit();
    const v: usize = w.config.vocab;
    // the DSA layer's latent rows on a pool's pages, taken in a shuffled order: two streams' pages and three to spare
    const P = ernie.model.Paging;
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mp.deinit();
    try mp.page(2 * P.pages(positions) + 3);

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
    // on shuffled pool pages: whole, in chunks, two streams by turns (the second reversed), a third refused, then idle
    mp.shufflePages(1);
    const scattered = blk: {
        var st = try mp.open();
        defer mp.close(&st);
        break :blk !inOrder(st.lease.ids.items);
    };
    mp.shufflePages(2);
    const paged = try generate(a, &mp, ids, &.{}, drawn);
    mp.shufflePages(3);
    const paged_cut = try generate(a, &mp, ids, &.{ 1, 127, 1, 2047, 100 }, drawn);
    const rev = try a.dupe(u32, ids);
    std.mem.reverse(u32, rev);
    const alone = try generate(a, &m, rev, &.{}, drawn);
    mp.shufflePages(4);
    const turns = try byTurns(a, &mp, .{ ids, rev }, drawn);
    const refused = blk: {
        var s0 = try mp.open();
        defer mp.close(&s0);
        var s1 = try mp.open();
        defer mp.close(&s1);
        const before = mp.paging.?.pool.census();
        const lane_memory = if (mp.open()) |x| no: {
            var y = x;
            mp.close(&y);
            break :no false;
        } else |e| e == error.LaneMemory;
        break :blk lane_memory and std.meta.eql(before, mp.paging.?.pool.census());
    };
    // a stream opened for the prompt alone: its pages, the prompt's last row's logits, a row past it refused
    const capped = blk: {
        var st = try mp.openFor(prompt_len);
        defer mp.close(&st);
        const pages = st.lease.ids.items.len == P.pages(prompt_len);
        try mp.feed(&st, ids);
        const last = try a.alloc(f32, v);
        try mp.readLogits(last);
        const past = if (mp.feed(&st, ids[0..1])) false else |e| e == error.StoreFull;
        break :blk pages and same(last, whole.logits[0..v]) and past;
    };
    const idle = mp.paging.?.pool.idle();
    const virt = try generate(a, &mv, ids, &.{}, drawn);
    const virt_cut = try generate(a, &mv, ids, &.{ 1, 127, 1, 2047, 100 }, drawn);
    // across the prompt (#3476): every prompt row's logits on two virtual ranks against the unsplit run's
    const rows_unsplit = try promptRows(a, &m, ids);
    const rows_virtual = try promptRows(a, &mv, ids);
    // a stream opened for a 300-token prompt: its HCA rings 300 rows, not the chunk's 383 and 384; the same logits
    const short = blk: {
        const n = 300;
        var st = try m.openFor(n);
        defer m.close(&st);
        try m.feed(&st, ids[0..n]);
        const last = try a.alloc(f32, v);
        try m.readLogits(last);
        break :blk same(last, rows_unsplit[(n - 1) * v ..][0..v]);
    };
    // at 1,024 rows a call: whole, in the cuts, and resumed from a state kept at 256 rows a call
    const wide_whole = try generate(a, &mw, ids, &.{}, drawn);
    const wide_cut = try generate(a, &mw, ids, &.{ 1, 127, 1, 2047, 100 }, drawn);
    const wide_resumed = try resumed(a, &m, &mw, ids, drawn);
    // a kept state's bytes at both sizes: 1,281 positions end on a 1-row call at 256 rows and a 257-row one at 1,024
    const kept_same = for ([_]usize{ 1281, prompt_len }) |n| {
        if (!std.mem.eql(u8, (try kept(a, &m, ids[0..n])).bytes, (try kept(a, &mw, ids[0..n])).bytes)) break false;
    } else true;
    // the picks layer 2 routes by in the prompt's last chunk, fed whole: how many experts, and each owner's slots
    const tail_rows = prompt_len - (prompt_len - 1) / rows * rows;
    const topk: usize = w.config.moe.topk;
    const picks = try a.alloc(i32, tail_rows * topk);
    {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, ids);
        try s.synchronize();
        const b: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = m.mb.ids, .len = picks.len * 4, .borrowed = true };
        try b.download(0, std.mem.sliceAsBytes(picks));
    }
    var per: [2]usize = .{ 0, 0 };
    var experts: usize = 0;
    for (picks, 0..) |e, i| {
        per[@intFromBool(e >= @as(i32, @intCast(w.config.moe.experts / 2)))] += 1;
        experts += @intFromBool(std.mem.indexOfScalar(i32, picks[0..i], e) == null);
    }
    std.debug.print("ernie5_5-model: layer 2's picks over the prompt's last {d} rows: {d} experts, the owners {d} and {d} slots\n", .{ tail_rows, experts, per[0], per[1] });
    try check.expect(per[0] > 0 and per[1] > 0, "ernie5_5-model: one owner holds every slot ({d} and {d})", .{ per[0], per[1] });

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
    try check.expect(scattered, "ernie5_5-model: the shuffled pool handed out its pages in order", .{});
    try check.expect(same(whole.logits, paged.logits) and same(whole.logits, paged_cut.logits), "ernie5_5-model: the logits on pages differ (whole {}, in chunks {})", .{ !same(whole.logits, paged.logits), !same(whole.logits, paged_cut.logits) });
    try check.expect(same(whole.logits, turns[0].logits) and same(alone.logits, turns[1].logits), "ernie5_5-model: a stream's logits differ by turns with another ({}, {})", .{ !same(whole.logits, turns[0].logits), !same(alone.logits, turns[1].logits) });
    try check.expect(refused and idle, "ernie5_5-model: the pool admitted a third stream ({}) or is not idle after ({})", .{ !refused, !idle });
    try check.expect(capped, "ernie5_5-model: a stream opened for the prompt took other pages, read other logits or took a row past it", .{});
    try check.expect(short, "ernie5_5-model: a stream opened for 300 positions, on rings that wide, read other logits", .{});
    try check.expect(same(whole.logits, wide_whole.logits) and same(whole.logits, wide_cut.logits) and same(whole.logits, wide_resumed.logits), "ernie5_5-model: the logits at 1,024 rows a call differ from 256's (whole {}, in chunks {}, resumed {})", .{ !same(whole.logits, wide_whole.logits), !same(whole.logits, wide_cut.logits), !same(whole.logits, wide_resumed.logits) });
    try check.expect(kept_same, "ernie5_5-model: a kept state's bytes differ at 256 and 1,024 rows a call", .{});
    check.pass("ernie5_5-model: layers [128, 128, -2], MoE in layers 1 and 2 (layer 2's last chunk on {d} experts, {d} and {d} slots by owner), vocab {d}, decisive: a {d}-token prompt and {d} greedy draws ({d} distinct); every step's logits byte-identical whole, in chunks across 128, 2,176 and a block's end, row by row, from the prompt with the first {d} taught, on two virtual ranks whole, in chunks and at every prompt row, and with the DSA layer's rows on shuffled pool pages whole, in chunks and by turns with a second stream (a third refused, the pool idle after), and a stream opened for the prompt alone on its pages, and for 300 positions on rings that wide; at 1,024 rows a call whole, in chunks and resumed from a state kept at 256, and a kept state's bytes the same at both sizes at 1,281 and {d} positions; least top-1 margin {e:.3}", .{ experts, per[0], per[1], v, prompt_len, drawn, distinct, taught, prompt_len, whole.margin });
}
