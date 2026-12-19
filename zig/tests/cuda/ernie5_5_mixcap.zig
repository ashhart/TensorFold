//! Mixed prompt passes on the DSpark fixture, against the same target fed at its full row capacity.
const std = @import("std");
const cuda = @import("cuda");
const ernie = @import("ernie5_5");
const check = @import("check.zig");

const Model = ernie.model.Model;
const Draft = ernie.dspark.Draft;
const wide = 2048;
const narrow = wide / 2;
const positions = 6144;

const Result = struct {
    logits: []f32,
    state: []const u8,
    drafts: []const u32 = &.{},
    head: []const u16 = &.{},
};

/// Keep the target's last row and live state before the draft block overwrites the shared logits.
fn runCuts(a: std.mem.Allocator, m: *Model, draft: ?*Draft, ids: []const u32, cuts: []const usize) !Result {
    var st = try m.openFor(ids.len);
    defer m.close(&st);
    var ctx: ?ernie.dspark.Context = if (draft) |x| try ernie.dspark.Context.init(m.d, x.w.layers.len, x.rows) else null;
    defer if (ctx) |*c| c.deinit();

    var at: usize = 0;
    var i: usize = 0;
    while (at < ids.len) : (i += 1) {
        const n = if (i < cuts.len) cuts[i] else @min(wide, ids.len - at);
        if (n == 0 or n > m.rows or n > ids.len - at) return error.InvalidCut;
        try m.feed(&st, ids[at..][0..n]);
        if (draft) |x| {
            const tap = m.taps.?.row(at) orelse return error.MissingTap;
            try x.absorb(&ctx.?, tap, at, n);
        }
        at += n;
    }
    if (i < cuts.len or st.len != ids.len) return error.IncompletePass;
    const logits = try a.alloc(f32, m.w.config.vocab);
    try m.readLogits(logits);
    var best: usize = 0;
    for (logits, 0..) |v, j| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        if (v > logits[best]) best = j;
    }
    const saved = try ernie.snap.save(a, m, &st, at);
    var result: Result = .{ .logits = logits, .state = saved.bytes };
    if (draft) |x| {
        const picks = try a.alloc(u32, x.rows);
        try x.block(&ctx.?, @intCast(best), picks);
        result.drafts = picks;
        result.head = try a.dupe(u16, x.head);
    }
    return result;
}

fn compare(m: *Model, draft: ?*Draft, ids: []const u32, cuts: []const usize) !void {
    var arena = std.heap.ArenaAllocator.init(m.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    errdefer std.debug.print("ernie5_5-mixcap: split={} draft={} prompt={d} cuts={any}\n", .{ m.split, draft != null, ids.len, cuts });
    const full = try runCuts(a, m, draft, ids, &.{});
    const mixed = try runCuts(a, m, draft, ids, cuts);
    try check.sameBytes("mixcap target logits", std.mem.sliceAsBytes(mixed.logits), std.mem.sliceAsBytes(full.logits));
    try check.sameBytes("mixcap HCA and DSA state", mixed.state, full.state);
    if (draft != null) {
        try check.sameBytes("mixcap draft head", std.mem.sliceAsBytes(mixed.head), std.mem.sliceAsBytes(full.head));
        try check.sameBytes("mixcap draft picks", std.mem.sliceAsBytes(mixed.drafts), std.mem.sliceAsBytes(full.drafts));
    }
    try check.expect(m.paging.?.pool.idle(), "mixcap: pages still held after the pair", .{});
}

fn cases(m: *Model, draft: ?*Draft, ids: []const u32) !void {
    for ([_]usize{ 1, 7, 8, 9 }) |tail| {
        try compare(m, draft, ids[0 .. 2 * wide + narrow + tail], &.{ wide, narrow, wide, tail });
        try compare(m, draft, ids[0 .. 2 * narrow + wide + tail], &.{ narrow, wide, narrow, tail });
    }
    // End calls at 127/128/129 and 511/512/513, then cross both rings starting off the page grid.
    try compare(m, draft, ids[0 .. 513 + 2 * wide + narrow + 9], &.{ 127, 1, 1, 382, 1, 1, wide, narrow, wide, 9 });
    check.pass("ernie5_5-mixcap: split={} draft={} nine mixed prompts match full chunks byte for byte", .{ m.split, draft != null });
}

pub fn run(gpu: check.Gpu, w: *const ernie.weights.Weights, k: *const ernie.model.Kernels, s: cuda.Stream) !void {
    var prng = std.Random.DefaultPrng.init(0x6d69_7863);
    var ids: [positions]u32 = undefined;
    for (&ids) |*id| id.* = prng.random().uintLessThan(u32, w.config.vocab);
    for ([_]bool{ false, true }) |split| {
        var m = try Model.init(gpu.gpa, gpu.d, s, w, k, wide, positions, split);
        defer m.deinit();
        try m.page(ernie.model.Paging.pages(positions) + 3);
        m.shufflePages(17);
        try cases(&m, null, &ids);
        try m.tap(w.config.dspark.taps[0..w.config.dspark.taps_n]);
        var draft = try Draft.init(gpu.gpa, &m, false);
        defer draft.deinit();
        try cases(&m, &draft, &ids);
    }
}
