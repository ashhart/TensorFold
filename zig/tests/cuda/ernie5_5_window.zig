//! `ernie5_5-window`: a verify window's rows in one call, each row's logits as fed alone, and a stream rolled back.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// ernie5_5-model's folder: HCA with the dense feed-forward, then HCA and DSA with MoE, vocab 2,048, one tap, decisive.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-window";
const W = ernie.model.window_rows;
/// Rows kept of a full window before it rolls back; its rejected rows are the prompt's next 3 .. 7.
const kept = 3;
/// Rejected rows straddle: a block's end and the window's edge, the HCA rings' wrap, a page's end, DSA's first pick.
const edges = [_]usize{ 128, 384, 512, 2176 };

/// `next` fed a row at a time after `prompt`: each row's logits, [next.len][vocab] (the reference).
fn alone(a: std.mem.Allocator, m: *ernie.model.Model, prompt: []const u32, next: []const u32) ![]f32 {
    const v: usize = m.w.config.vocab;
    var st = try m.open();
    defer m.close(&st);
    try m.feed(&st, prompt);
    const out = try a.alloc(f32, next.len * v);
    for (next, 0..) |t, i| {
        try m.feed(&st, &.{t});
        try m.readLogits(out[i * v ..][0..v]);
    }
    return out;
}

/// A window of `ids` after the stream's rows: its rows' logits.
fn window(a: std.mem.Allocator, m: *ernie.model.Model, st: *ernie.model.Stream, ids: []const u32) ![]f32 {
    try m.feedWindow(st, ids);
    const out = try a.alloc(f32, ids.len * m.w.config.vocab);
    try m.readLogits(out);
    return out;
}

fn same(x: []const f32, y: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

/// After `prompt`, windows of 1 .. W rows of `next`, each rolled back to the prompt: those differing from `ref`.
fn widths(a: std.mem.Allocator, m: *ernie.model.Model, prompt: []const u32, next: []const u32, ref: []const f32) !usize {
    var st = try m.open();
    defer m.close(&st);
    try m.feed(&st, prompt);
    var bad: usize = 0;
    for (1..W + 1) |w| {
        bad += @intFromBool(!same(try window(a, m, &st, next[0..w]), ref[0 .. w * m.w.config.vocab]));
        try m.rewind(&st, prompt.len);
    }
    return bad;
}

/// A full window of `next`, back to `kept` rows (or not), then `other` ending at the stream's last position: logits.
fn rolled(a: std.mem.Allocator, m: *ernie.model.Model, prompt: []const u32, next: []const u32, other: []const u32, back: bool) ![]f32 {
    var st = try m.openFor(prompt.len + @as(usize, if (back) kept else W) + other.len);
    defer m.close(&st);
    try m.feed(&st, prompt);
    _ = try window(a, m, &st, next[0..W]);
    if (back) try m.rewind(&st, prompt.len + kept);
    return window(a, m, &st, other);
}

/// A stream saved after `prompt` and closed, one opened for its positions restored from it, then a window of `next`.
fn restored(a: std.mem.Allocator, m: *ernie.model.Model, prompt: []const u32, next: []const u32) ![]f32 {
    const k = blk: {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, prompt);
        break :blk try ernie.snap.save(a, m, &st, prompt.len);
    };
    var st = try m.openFor(prompt.len + next.len);
    defer m.close(&st);
    try ernie.snap.restore(a, m, &st, k);
    return window(a, m, &st, next);
}

/// Saved positions on both sides of a block's end, the HCA rings' wrap, a page's end and DSA's first pick.
const kept_at = [_]usize{ 127, 128, 383, 384, 511, 512, 2175, 2176 };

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
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, true);
    defer mv.deinit();
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, 256, 4096, false);
    defer mp.deinit();
    try mp.page(ernie.model.Paging.pages(4096));
    mp.shufflePages(11);

    var prng = std.Random.DefaultPrng.init(0x7769_6e64);
    const long = try a.alloc(u32, edges[edges.len - 1]);
    for (long) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    var next: [W]u32 = undefined;
    var other: [W]u32 = undefined;
    for (&next, &other) |*x, *y| {
        x.* = prng.random().uintLessThan(u32, w.config.vocab);
        y.* = prng.random().uintLessThan(u32, w.config.vocab);
    }
    const models = [_]*ernie.model.Model{ &m, &mv, &mp };
    var bad_width: usize = 0;
    var bad_back: usize = 0;
    var control_same: usize = 0;
    for (edges) |e| {
        const prompt = long[0 .. e - kept - 2];
        const ref = try alone(a, &m, prompt, &next);
        const back_prompt = try std.mem.concat(a, u32, &.{ prompt, next[0..kept] });
        const ref_back = try alone(a, &m, back_prompt, &other);
        for (models) |mm| {
            bad_width += try widths(a, mm, prompt, &next, ref);
            bad_back += @intFromBool(!same(try rolled(a, mm, prompt, &next, &other, true), ref_back));
        }
        // planted: the window's rejected rows left in place, the other window after them
        control_same += @intFromBool(same(try rolled(a, &m, prompt, &next, &other, false), ref_back));
    }
    var bad_snap: usize = 0;
    for (kept_at) |at| {
        const ref = try alone(a, &m, long[0..at], &next);
        for (models) |mm| bad_snap += @intFromBool(!same(try restored(a, mm, long[0..at], &next), ref));
    }
    const cases = edges.len * models.len;
    std.debug.print("ernie5_5-window: {d} of {d} window widths and {d} of {d} rollbacks differ; control equal {d} of {d}\n", .{ bad_width, cases * W, bad_back, cases, control_same, edges.len });
    try check.expect(bad_width == 0, "ernie5_5-window: {d} of {d} windows' rows differ from the rows fed alone", .{ bad_width, cases * W });
    try check.expect(bad_back == 0, "ernie5_5-window: {d} of {d} rolled-back streams differ from the stream fed without the rejected rows", .{ bad_back, cases });
    try check.expect(bad_snap == 0, "ernie5_5-window: {d} of {d} restored streams differ from the stream fed whole", .{ bad_snap, kept_at.len * models.len });
    try check.expect(control_same == 0, "ernie5_5-window: control: {d} of {d} streams that kept their rejected rows equal the rolled-back ones", .{ control_same, edges.len });
    try check.expect(mp.paging.?.pool.idle(), "ernie5_5-window: the pool is not idle after its streams closed", .{});
    check.pass("ernie5_5-window: layers [128, 128, -2], MoE in layers 1 and 2, vocab {d}, decisive: windows of 1 to {d} rows in one call give each row's logits as fed a row at a time, and a full window rolled back to {d} rows then another window gives the logits of the stream fed without its rejected rows, byte for byte; the rejected rows straddle a block's end and the window's edge, the HCA rings' wrap, a pool page's end and DSA's first choosing row, the second window ends at the stream's last position; a stream saved at 127, 128, 383, 384, 511, 512, 2,175 or 2,176 positions and restored into a new one opened for its positions (its rings as wide as those below 383) takes the same window; unsplit, on two virtual ranks and on shuffled pool pages; control: the rejected rows left in place differ", .{ w.config.vocab, W, kept });
}
