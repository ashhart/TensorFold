//! `ernie5_5-taps`: a drafter's taps on ernie5_5-model's folder: the logits untouched, each row the same however fed.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// ernie5_5-model's folder: HCA with the dense feed-forward, then HCA and DSA with MoE, vocab 2,048, decisive.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },         .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },     .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2]" },
};
const dir = ".zig-cache/tmp/ernie5_5-taps";
/// Past the window's first edge and a block's end, over several calls.
const prompt_len = 600;
const rows = 256;
const positions = 1024;
/// The drafter's order, not the layers': a row is layer 2's taps, then 0's, then 1's.
const layers = [_]u32{ 2, 0, 1 };
/// Calls across the window's first edge (128) and a block's end; the rest `rows` a call.
const cuts = [_]usize{ 1, 127, 1, 200, 100 };

/// A prompt's taps ([prompt][taps][hidden] bf16), the last layer's streams averaged on the host and stream 0 alone.
const Fed = struct { taps: []u16, mean: []u16, first: []u16, logits: []f32 };

fn bf16(f: f32) u16 {
    const b: u32 = @bitCast(f);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn float(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// The device's `bytes` at ptr after the stream's work.
fn read(m: *ernie.model.Model, ptr: u64, out: []u8) !void {
    try m.s.synchronize();
    const b: cuda.DeviceBuffer = .{ .d = m.d, .ptr = ptr, .len = out.len, .borrowed = true };
    try b.download(0, out);
}

/// The prompt in calls of `calls` (then `rows` a call), each call's taps and last-layer streams read after it.
fn feed(a: std.mem.Allocator, m: *ernie.model.Model, ids: []const u32, calls: []const usize) !Fed {
    var st = try m.open();
    defer m.close(&st);
    const c = &m.w.config;
    const hidden: usize = c.hidden;
    const streams: usize = c.hc.streams;
    const t = m.taps.?;
    const width = t.rowBytes() / 2;
    var f: Fed = .{ .taps = try a.alloc(u16, ids.len * width), .mean = try a.alloc(u16, ids.len * hidden), .first = try a.alloc(u16, ids.len * hidden), .logits = try a.alloc(f32, c.vocab) };
    const res = try a.alloc(u16, rows * streams * hidden);
    var at: usize = 0;
    var i: usize = 0;
    while (at < ids.len) : (i += 1) {
        const n = if (i < calls.len) calls[i] else @min(rows, ids.len - at);
        try m.feed(&st, ids[at..][0..n]);
        const held = m.taps.?;
        try check.expect(held.start == at and held.rows == n, "ernie5_5-taps: a call at {d} of {d} rows holds [{d}, +{d})", .{ at, n, held.start, held.rows });
        try read(m, held.buf, std.mem.sliceAsBytes(f.taps[at * width ..][0 .. n * width]));
        // the last layer's streams (an even count of flips leaves them in res[0])
        try read(m, m.res[0], std.mem.sliceAsBytes(res[0 .. n * streams * hidden]));
        for (0..n) |r| for (0..hidden) |d| {
            var sum: f32 = 0;
            for (0..streams) |k| sum += float(res[(r * streams + k) * hidden + d]);
            f.mean[(at + r) * hidden + d] = bf16(sum / @as(f32, @floatFromInt(streams)));
            f.first[(at + r) * hidden + d] = res[r * streams * hidden + d];
        };
        at += n;
    }
    try m.readLogits(f.logits);
    return f;
}

fn same(x: anytype, y: @TypeOf(x)) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

/// The taps' slot `j` of every row.
fn slot(a: std.mem.Allocator, taps: []const u16, j: usize, hidden: usize) ![]u16 {
    const n = taps.len / (layers.len * hidden);
    const out = try a.alloc(u16, n * hidden);
    for (0..n) |r| @memcpy(out[r * hidden ..][0..hidden], taps[(r * layers.len + j) * hidden ..][0..hidden]);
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
    const hidden: usize = w.config.hidden;
    const v: usize = w.config.vocab;
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    var mt = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mt.deinit();
    try mt.tap(&layers);
    try mt.tap(&layers); // the same taps again: kept
    const refused = if (mt.tap(&.{ 0, 1, 2 })) false else |e| e == error.Tapped;
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    try mv.tap(&layers);
    var mp = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer mp.deinit();
    try mp.page(ernie.model.Paging.pages(positions) + 3);
    try mp.tap(&layers);
    mp.shufflePages(5);

    var prng = std.Random.DefaultPrng.init(0x7461_7073);
    const ids = try a.alloc(u32, prompt_len + 16);
    for (ids) |*x| x.* = prng.random().uintLessThan(u32, w.config.vocab);
    const prompt = ids[0..prompt_len];
    // the plain model's last row against the tapped one's
    const plain = blk: {
        var st = try m.open();
        defer m.close(&st);
        try m.feed(&st, prompt);
        const out = try a.alloc(f32, v);
        try m.readLogits(out);
        break :blk out;
    };
    const whole = try feed(a, &mt, prompt, &.{});
    const cut = try feed(a, &mt, prompt, &cuts);
    const ones = try a.alloc(usize, prompt_len);
    @memset(ones, 1);
    const by_row = try feed(a, &mt, prompt, ones);
    const virt = try feed(a, &mv, prompt, &.{});
    const paged = try feed(a, &mp, prompt, &cuts);
    // a verify window, rolled back to its first 3 rows, the rest fed again: the refed rows' taps as the first window's
    const width = layers.len * hidden;
    const windows = blk: {
        var st = try mt.open();
        defer mt.close(&st);
        try mt.feed(&st, prompt);
        const first = try a.alloc(u16, 8 * width);
        try mt.feedWindow(&st, ids[prompt_len..][0..8]);
        try read(&mt, mt.taps.?.buf, std.mem.sliceAsBytes(first));
        try mt.rewind(&st, prompt_len + 3);
        const again = try a.alloc(u16, 5 * width);
        try mt.feedWindow(&st, ids[prompt_len + 3 ..][0..5]);
        try check.expect(mt.taps.?.start == prompt_len + 3, "ernie5_5-taps: the refed window holds from {d}", .{mt.taps.?.start});
        try read(&mt, mt.taps.?.buf, std.mem.sliceAsBytes(again));
        break :blk same(first[3 * width ..], again);
    };
    const last = try slot(a, whole.taps, 0, hidden);
    var differ: usize = 0;
    for (last, whole.first) |x, y| differ += @intFromBool(x != y);
    var moved: usize = 0;
    const t0 = try slot(a, whole.taps, 1, hidden);
    for (t0, last) |x, y| moved += @intFromBool(x != y);

    try check.expect(refused, "ernie5_5-taps: a model tapped for [2, 0, 1] took [0, 1, 2] as well", .{});
    try check.expect(same(plain, whole.logits), "ernie5_5-taps: the prompt's last row differs with taps on", .{});
    try check.expect(same(last, whole.mean), "ernie5_5-taps: layer 2's taps (slot 0) differ from its streams averaged on the host", .{});
    try check.expect(differ > 0, "ernie5_5-taps: planted: layer 2's taps equal stream 0 alone ({d} of {d} values differ)", .{ differ, last.len });
    try check.expect(moved > 0, "ernie5_5-taps: layer 0's taps (slot 1) equal layer 2's", .{});
    try check.expect(same(whole.taps, cut.taps) and same(whole.taps, by_row.taps), "ernie5_5-taps: the taps differ in calls ({}) or by row ({})", .{ !same(whole.taps, cut.taps), !same(whole.taps, by_row.taps) });
    try check.expect(same(whole.taps, virt.taps), "ernie5_5-taps: the taps differ on two virtual ranks", .{});
    try check.expect(same(whole.taps, paged.taps), "ernie5_5-taps: the taps differ on shuffled pool pages", .{});
    try check.expect(windows, "ernie5_5-taps: a verify window's rows fed again after a rollback tap differently", .{});
    check.pass("ernie5_5-taps: layers [2, 0, 1] tapped over a {d}-token prompt: the last row's logits byte-identical to the untapped model's; layer 2's taps equal its streams averaged on the host ({d} of {d} values differ from stream 0 alone); every row byte-identical whole, in calls across 128 and a block's end, row by row, on two virtual ranks and on shuffled pool pages; a window's rows fed again after a rollback to 3 tap as before; other taps refused", .{ prompt_len, differ, last.len });
}
