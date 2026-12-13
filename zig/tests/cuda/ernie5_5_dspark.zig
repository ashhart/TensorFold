//! `ernie5_5-dspark [CKPT]`: the bundled draft (a fixture's, or CKPT's): context keys from the taps, a block's drafts.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

/// ernie5_5-model's folder with every layer tapped (three draft layers): HCA, then HCA and DSA with MoE, decisive.
const edits = [_]ernie.load.config_edit.Edit{
    .{ "num_hidden_layers", "3" },               .{ "compress_ratios", "[128, 128, -2]" },
    .{ "first_k_dense_replace", "1" },           .{ "vocab_size", "2048" },
    .{ "dspark_target_layer_ids", "[2, 0, 1]" },
};
const dir = ".zig-cache/tmp/ernie5_5-dspark";
/// The context, the bonus, the drafts, the head rows and the taps, for the float64 reference (ernie5_5_ref_dspark.py).
const out_file = ".zig-cache/tmp/ernie5_5-dspark.out";
const cut_file = ".zig-cache/tmp/ernie5_5-dspark-cut.out";
/// Past the draft's window (128) and over two calls.
const context_len = 300;
const rows = 256;
const positions = 1024;
/// Calls across the window's first edge and a block's end; the rest `rows` a call.
const cuts = [_]usize{ 1, 127, 1, 100 };

const Got = struct { drafts: []u32, head: []u16, chances: []f64 = &.{}, taps: []u16 = &.{}, replayed: []u32 = &.{}, hold_us: [5]u64 = @splat(0), replay_us: [5]u64 = @splat(0) };

/// The context in calls of `calls` (then `rows`), taps from `from` on absorbed (a kept prompt's), then the block.
fn drafted(a: std.mem.Allocator, m: *ernie.model.Model, x: *ernie.dspark.Draft, ids: []const u32, bonus: u32, calls: []const usize, from: usize) !Got {
    return draftedKept(a, m, x, ids, bonus, calls, from, null);
}

/// As drafted, every row's taps read back when `keep` (for the reference's own).
fn draftedKept(a: std.mem.Allocator, m: *ernie.model.Model, x: *ernie.dspark.Draft, ids: []const u32, bonus: u32, calls: []const usize, from: usize, timed: ?std.Io) !Got {
    const keep = timed != null;
    const width = m.taps.?.rowBytes() / 2;
    const kept: []u16 = if (keep) try a.alloc(u16, ids.len * width) else &.{};
    var st = try m.open();
    defer m.close(&st);
    var ctx = try ernie.dspark.Context.init(m.d, x.w.layers.len, x.rows);
    defer ctx.deinit();
    var at: usize = 0;
    var i: usize = 0;
    while (at < ids.len) : (i += 1) {
        const n = if (i < calls.len) calls[i] else @min(rows, ids.len - at);
        try m.feed(&st, ids[at..][0..n]);
        if (keep) {
            try m.s.synchronize();
            const b: cuda.DeviceBuffer = .{ .d = m.d, .ptr = m.taps.?.buf, .len = n * width * 2, .borrowed = true };
            try b.download(0, std.mem.sliceAsBytes(kept[at * width ..][0 .. n * width]));
        }
        if (at + n > from) {
            const skip = if (from > at) from - at else 0;
            try x.absorb(&ctx, m.taps.?.buf + skip * m.taps.?.rowBytes(), at + skip, n - skip);
        }
        at += n;
    }
    const drafts = try a.alloc(u32, x.rows);
    try x.block(&ctx, bonus, drafts);
    var got: Got = .{ .drafts = drafts, .head = try a.dupe(u16, x.head), .chances = try a.dupe(f64, x.chance), .taps = kept };
    // the host's replay of the picks from the same head logits (the device's reference)
    got.replayed = try a.alloc(u32, x.rows);
    try x.replay(bonus, got.replayed);
    // a hold's time: the same block again, each after the last finished; then the host replay's alone
    if (timed) |io| for (&got.hold_us, &got.replay_us) |*t, *r| {
        const t0 = std.Io.Clock.awake.now(io);
        try x.block(&ctx, bonus, drafts);
        const t1 = std.Io.Clock.awake.now(io);
        try x.replay(bonus, got.replayed);
        t.* = @intCast(@divTrunc(t0.durationTo(t1).nanoseconds, 1000));
        r.* = @intCast(@divTrunc(t1.durationTo(std.Io.Clock.awake.now(io)).nanoseconds, 1000));
    };
    return got;
}

/// Two streams' contexts fed by turns, each absorbing its own call's taps, then each block.
fn byTurns(a: std.mem.Allocator, m: *ernie.model.Model, x: *ernie.dspark.Draft, ids: [2][]const u32, bonus: [2]u32) ![2]Got {
    var st: [2]ernie.model.Stream = .{ try m.open(), undefined };
    defer m.close(&st[0]);
    st[1] = try m.open();
    defer m.close(&st[1]);
    var ctx: [2]ernie.dspark.Context = .{ try ernie.dspark.Context.init(m.d, x.w.layers.len, x.rows), undefined };
    defer ctx[0].deinit();
    ctx[1] = try ernie.dspark.Context.init(m.d, x.w.layers.len, x.rows);
    defer ctx[1].deinit();
    var at: [2]usize = .{ 0, 0 };
    while (at[0] < ids[0].len or at[1] < ids[1].len) for (0..2) |i| if (at[i] < ids[i].len) {
        const n = @min(rows / 2, ids[i].len - at[i]);
        try m.feed(&st[i], ids[i][at[i]..][0..n]);
        try x.absorb(&ctx[i], m.taps.?.buf, at[i], n);
        at[i] += n;
    };
    var got: [2]Got = undefined;
    for (&got, 0..) |*g, i| {
        g.drafts = try a.alloc(u32, x.rows);
        try x.block(&ctx[i], bonus[i], g.drafts);
        g.head = try a.dupe(u16, x.head);
        g.chances = try a.dupe(f64, x.chance);
    }
    return got;
}

fn same(p: Got, q: Got) bool {
    return std.mem.eql(u32, p.drafts, q.drafts) and std.mem.eql(u16, p.head, q.head) and
        std.mem.eql(u8, std.mem.sliceAsBytes(p.chances), std.mem.sliceAsBytes(q.chances));
}

fn bf16(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

/// Each row's chance in float64 as ernie5_5_ref_dspark.py sums it (row 0 after the bonus, row i after draft i-1).
fn chancesRef(a: std.mem.Allocator, x: *ernie.dspark.Draft, bonus: u32, g: Got) ![]f64 {
    const hidden: usize = x.m.w.config.hidden;
    const rank: usize = x.m.w.config.dspark.rank;
    const proj = try a.alloc(u16, hidden + rank);
    try (cuda.DeviceBuffer{ .d = x.m.d, .ptr = x.w.confidence, .len = proj.len * 2, .borrowed = true }).download(0, std.mem.sliceAsBytes(proj));
    const e = try a.alloc(u16, rank);
    const out = try a.alloc(f64, g.drafts.len);
    for (out, 0..) |*p, i| {
        const prev: usize = if (i == 0) bonus else g.drafts[i - 1];
        try (cuda.DeviceBuffer{ .d = x.m.d, .ptr = x.w.w1 + prev * rank * 2, .len = rank * 2, .borrowed = true }).download(0, std.mem.sliceAsBytes(e));
        var z: f64 = 0;
        for (proj[0..hidden], g.head[i * hidden ..][0..hidden]) |w, h| z += bf16(w) * bf16(h);
        for (proj[hidden..], e) |w, h| z += bf16(w) * bf16(h);
        p.* = 1 / (1 + @exp(-z));
    }
    return out;
}

/// |x - y| / |x| of two bf16 vectors.
fn rel(x: []const u16, y: []const u16) f64 {
    var d: f64 = 0;
    var n: f64 = 0;
    for (x, y) |p, q| {
        const u: f64 = @as(f32, @bitCast(@as(u32, p) << 16));
        const v: f64 = @as(f32, @bitCast(@as(u32, q) << 16));
        d += (u - v) * (u - v);
        n += u * u;
    }
    return @sqrt(d / n);
}

pub fn run(gpu: check.Gpu, ckpt: ?[]const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const folder_path = ckpt orelse dir;
    if (ckpt == null) {
        cwd.deleteTree(gpu.io, dir) catch {};
        var folder = try cwd.createDirPathOpen(gpu.io, dir, .{});
        try ernie.load.fixture.write(gpu.gpa, gpu.io, folder, try ernie.load.config_edit.edited(a, &edits), true);
        folder.close(gpu.io);
    }
    defer if (ckpt == null) cwd.deleteTree(gpu.io, dir) catch {};
    var w = try ernie.weights.load(gpu.gpa, gpu.io, gpu.d, folder_path, null);
    defer w.deinit();
    try w.loadDraft(gpu.io, gpu.d, folder_path);
    const c = &w.config;
    var k = try ernie.model.Kernels.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    if (ckpt == null) try @import("ernie5_5_mixcap.zig").run(gpu, &w, &k, s);
    const taps = c.dspark.taps[0..c.dspark.taps_n];
    var m = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, false);
    defer m.deinit();
    try m.tap(taps);
    var x = try ernie.dspark.Draft.init(gpu.gpa, &m, true);
    defer x.deinit();
    // every block also scores its rows' chances from the confidence head (the folder's, the fixture's included)
    try check.expect(x.conf.len > 0, "ernie5_5-dspark: the draft has no confidence head", .{});
    x.score = true;
    // two virtual ranks under the target; the draft runs whole on rank 0's rows
    var mv = try ernie.model.Model.init(gpu.gpa, gpu.d, s, &w, &k, rows, positions, true);
    defer mv.deinit();
    try mv.tap(taps);
    var xv = try ernie.dspark.Draft.init(gpu.gpa, &mv, true);
    defer xv.deinit();
    // the same with the head and the Markov picks on each virtual rank's half of the vocabulary, joined
    var xh = try ernie.dspark.Draft.init(gpu.gpa, &mv, true);
    defer xh.deinit();
    xh.chain = try ernie.draft_halves.Chain.init(gpu.gpa, &mv, w.draft.?.w1, w.draft.?.w2, xh.rows);
    xv.score = true;
    xh.score = true;

    var prng = std.Random.DefaultPrng.init(0x6473_7061);
    const ids = try a.alloc(u32, context_len);
    for (ids) |*t| t.* = prng.random().uintLessThan(u32, c.vocab);
    const bonus = prng.random().uintLessThan(u32, c.vocab);
    const t0 = std.Io.Clock.awake.now(gpu.io);
    const whole = try draftedKept(a, &m, &x, ids, bonus, &.{}, 0, gpu.io);
    const ms = @divTrunc(t0.durationTo(std.Io.Clock.awake.now(gpu.io)).nanoseconds, 1_000_000);
    const cut = try drafted(a, &m, &x, ids, bonus, &cuts, 0);
    const ones = try a.alloc(usize, context_len);
    @memset(ones, 1);
    const by_row = try drafted(a, &m, &x, ids, bonus, ones, 0);
    const virt = try drafted(a, &mv, &xv, ids, bonus, &.{}, 0);
    const halved = try drafted(a, &mv, &xh, ids, bonus, &.{}, 0);
    const halved_other = try drafted(a, &mv, &xh, ids, bonus ^ 1, &.{}, 0);
    const rev = try a.dupe(u32, ids);
    std.mem.reverse(u32, rev);
    const alone = try drafted(a, &m, &x, rev, bonus ^ 1, &.{}, 0);
    const turns = try byTurns(a, &m, &x, .{ ids, rev }, .{ bonus, bonus ^ 1 });
    // a context past the window from its start equals the whole's: the draft reads only its last 128 rows
    const late = try drafted(a, &m, &x, ids, bonus, &.{}, context_len - ernie.dspark.window);
    // planted: a context of its last 50 rows (a kept state's gap) and another bonus each move the head rows
    const short = try drafted(a, &m, &x, ids, bonus, &.{}, context_len - 50);
    const other = try drafted(a, &m, &x, ids, bonus ^ 1, &.{}, 0);
    {
        var f = try cwd.createFile(gpu.io, if (ckpt == null) out_file else cut_file, .{});
        defer f.close(gpu.io);
        var buf: [4096]u8 = undefined;
        var fw = f.writer(gpu.io, &buf);
        const wr = &fw.interface;
        for ([_]usize{ context_len, x.rows, c.hidden, bonus, taps.len }) |n| try wr.writeInt(u32, @intCast(n), .little);
        for (taps) |t| try wr.writeInt(u32, t, .little);
        for (ids) |t| try wr.writeInt(u32, t, .little);
        for (whole.drafts) |t| try wr.writeInt(u32, t, .little);
        try wr.writeAll(std.mem.sliceAsBytes(whole.head));
        try wr.writeAll(std.mem.sliceAsBytes(whole.taps));
        try wr.flush();
    }
    var holds = whole.hold_us;
    std.mem.sort(u64, &holds, {}, std.sort.asc(u64));
    var replays = whole.replay_us;
    std.mem.sort(u64, &replays, {}, std.sort.asc(u64));
    std.debug.print("ernie5_5-dspark: a hold ({d} draft layers, {d} rows, vocab {d}): median {d} us of 5 (from {d} to {d}); the host's replay of its picks: median {d} us (from {d} to {d})\n", .{ x.w.layers.len, x.rows, c.vocab, holds[2], holds[0], holds[4], replays[2], replays[0], replays[4] });
    std.debug.print("ernie5_5-dspark: the head rows move |whole - short| / |whole| {e:.3} with a 50-row context, {e:.3} with another bonus\n", .{ rel(whole.head, short.head), rel(whole.head, other.head) });
    std.debug.print("ernie5_5-dspark: bonus {d}, drafts {any}; short context {any}; another bonus {any}; the context and the block in {d} ms\n", .{ bonus, whole.drafts, short.drafts, other.drafts, ms });
    try check.expect(std.mem.eql(u32, whole.drafts, whole.replayed), "ernie5_5-dspark: the device's picks {any} differ from the host's replay {any}", .{ whole.drafts, whole.replayed });
    try check.expect(same(whole, cut) and same(whole, by_row), "ernie5_5-dspark: the drafts or head rows differ in calls ({}) or by row ({})", .{ !same(whole, cut), !same(whole, by_row) });
    try check.expect(same(whole, virt), "ernie5_5-dspark: the drafts or head rows differ under two virtual ranks", .{});
    try check.expect(same(whole, halved) and same(other, halved_other), "ernie5_5-dspark: the drafts {any} on the vocabulary's halves differ from the whole's {any}", .{ halved.drafts, whole.drafts });
    try check.expect(same(whole, turns[0]) and same(alone, turns[1]), "ernie5_5-dspark: a stream's drafts differ by turns with another ({}, {})", .{ !same(whole, turns[0]), !same(alone, turns[1]) });
    try check.expect(same(whole, late), "ernie5_5-dspark: a context of the last {d} rows differs from the whole's", .{ernie.dspark.window});
    try check.expect(!std.mem.eql(u16, whole.head, short.head), "ernie5_5-dspark: planted: a context of the last 50 rows gives the whole's head rows", .{});
    try check.expect(!std.mem.eql(u16, whole.head, other.head), "ernie5_5-dspark: planted: another bonus gives the same head rows", .{});
    const ref = try chancesRef(a, &x, bonus, whole);
    var off: f64 = 0;
    for (whole.chances, ref) |p, q| off = @max(off, @abs(p - q));
    std.debug.print("ernie5_5-dspark: the confidence head's chances {any}; the float64 sum's off by {e:.3} at most\n", .{ whole.chances, off });
    try check.expect(std.mem.eql(u8, std.mem.sliceAsBytes(whole.chances), std.mem.sliceAsBytes(ref)), "ernie5_5-dspark: the chances {any} are not the float64 sum's {any} byte for byte (off by {e:.3})", .{ whole.chances, ref, off });
    for (whole.chances) |p| try check.expect(p > 0 and p < 1, "ernie5_5-dspark: a chance {d} outside (0, 1)", .{p});
    try check.expect(whole.chances[0] != other.chances[0], "ernie5_5-dspark: planted: another bonus gives row 0 the same chance", .{});
    check.pass("ernie5_5-dspark: {s}: a {d}-token context through the target's taps {any} into the draft's window, a {d}-row block through {d} draft layers: drafts {any}, the host's replay of the picks the same; drafts, head rows and the confidence head's chances byte-identical in calls across 128, row by row, under two virtual ranks (whole, and on the vocabulary's halves joined), by turns with another stream and from the window's first row, the chances the float64 sum's byte for byte; a 50-row context and another bonus move the head rows, another bonus row 0's chance", .{ if (ckpt == null) "the fixture" else "the checkpoint", context_len, taps, x.rows, x.w.layers.len, whole.drafts });
}
