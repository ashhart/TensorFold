//! NemoChonk's prompt and decode rows on the same tokens: the block where the streams start to differ, route flips.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const ffn = @import("ffn.zig");
const forward = @import("forward.zig");
const state = @import("state.zig");
const rig = @import("gpu_rig_test.zig");

const nc = hip.launches.nemochonk;
const gpa = std.testing.allocator;
const io = std.testing.io;
const streams = weights.streams;

/// `tokens` through every block; after each block, the last row's streams into `snap` and its picks into `picks`.
fn pass(g: *rig.Gpu, w: *const weights.Weights, c: *const config.Config, st: *state.State, s: u64, tokens: []const u32, snap: ?[]u16, picks: ?[]i32) !void {
    return passLogits(g, w, c, st, s, tokens, snap, picks, null);
}

/// `pass`, then the last row's logits into `logits`.
fn passLogits(g: *rig.Gpu, w: *const weights.Weights, c: *const config.Config, st: *state.State, s: u64, tokens: []const u32, snap: ?[]u16, picks: ?[]i32, logits: ?[]f32) !void {
    const d = c.hidden;
    const rows = tokens.len;
    const x = try gpa.alloc(f32, rows * d);
    defer gpa.free(x);
    try forward.embedRows(w, tokens, d, x);
    var dx = try g.upload(x);
    defer dx.free();
    g.arena.reset();
    const o = g.ops();
    try forward.begin(o, s, @intFromPtr(dx.ptr), rows, d);
    for (w.layers, 0..) |l, b| {
        const mark = o.arena.mark();
        defer o.arena.release(mark);
        var route: ffn.Route = undefined;
        try forward.block(o, l, c, s, st, rows, if (l.ffn == .moe) &route else null, w.staging);
        if (snap != null) try g.stream.synchronize();
        if (snap) |sn| {
            const h = try g.download(u16, s + forward.streamBytes(rows - 1, d), streams * d);
            defer gpa.free(h);
            @memcpy(sn[b * streams * d ..][0 .. streams * d], h);
        }
        if (picks) |pk| if (l.ffn == .moe) {
            const h = try g.download(i32, route.pick + (rows - 1) * c.topk * 4, c.topk);
            defer gpa.free(h);
            @memcpy(pk[b * c.topk ..][0..c.topk], h);
        };
    }
    if (logits) |out| {
        const lg = try forward.logits(o, w, c, s + forward.streamBytes(rows - 1, d), 1);
        try g.stream.synchronize();
        const h = try g.download(f32, lg.ptr, c.vocab);
        defer gpa.free(h);
        @memcpy(out, h);
    }
    st.pos += rows;
    st.flip ^= 1;
}

fn cosine(a: []const u16, b: []const u16, bf16: bool) f64 {
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |p, q| {
        const x = rig.act(p, bf16);
        const y = rig.act(q, bf16);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    return ab / @sqrt(aa * bb);
}

/// The experts of `a` that `b` does not pick.
fn flips(a: []const i32, b: []const i32) usize {
    var n: usize = 0;
    for (a) |e| n += @intFromBool(std.mem.indexOfScalar(i32, b, e) == null);
    return n;
}

test "NemoChonk prompt rows vs decode rows: the first block that differs, expert picks that flip; a saved prefix resumes" {
    const dir = rig.checkpointDir() orelse return error.SkipZigTest;
    // "<s>The capital of France is Paris. The capital of Germany is" in Tekken ids
    const prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 1879, 9056, 1398, 26048, 1460 };
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const g = try rig.Gpu.open(1 << 30);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 0, .stage = prompt.len });
    defer w.deinit();
    var st = try state.init(gpa, &g.r, &c, 64, nc.kv_bf16);
    defer st.deinit();
    var sb = try hip.memory.DeviceBuffer.alloc(&g.r, forward.streamBytes(prompt.len, c.hidden));
    defer sb.free();
    const s = @intFromPtr(sb.ptr);
    const n = w.layers.len;
    const width = streams * c.hidden;
    const sa = try gpa.alloc(u16, n * width);
    defer gpa.free(sa);
    const sd = try gpa.alloc(u16, n * width);
    defer gpa.free(sd);
    const pa = try gpa.alloc(i32, n * c.topk);
    defer gpa.free(pa);
    const pd = try gpa.alloc(i32, n * c.topk);
    defer gpa.free(pd);
    @memset(pa, -1);
    @memset(pd, -1);
    try pass(g, &w, &c, &st, s, &prompt, sa, pa);
    try st.reset();
    for (0..prompt.len - 1) |i| try pass(g, &w, &c, &st, s, prompt[i..][0..1], null, null);
    try pass(g, &w, &c, &st, s, prompt[prompt.len - 1 ..], sd, pd);
    var first: ?usize = null;
    var flipped: usize = 0;
    for (0..n) |b| {
        const cos = cosine(sa[b * width ..][0..width], sd[b * width ..][0..width], g.ops().bf16);
        const f = flips(pa[b * c.topk ..][0..c.topk], pd[b * c.topk ..][0..c.topk]);
        flipped += f;
        if (first == null and cos < 0.99999) first = b;
        std.debug.print("  nemochonk prompt vs decode block {d} ({s}, {s}): cosine {d:.7}, {d} of {d} picks differ\n", .{ b, @tagName(c.blocks()[b].mixer), @tagName(c.blocks()[b].ffn), cos, f, c.topk });
        try std.testing.expect(std.math.isFinite(cos));
    }
    std.debug.print("  nemochonk prompt vs decode: first block under cosine 0.99999: {?d}; {d} picks differ in all\n", .{ first, flipped });
    try std.testing.expect(cosine(sa[(n - 1) * width ..], sd[(n - 1) * width ..], g.ops().bf16) > 0.999);
    // the prefix's saved recurrences, after other tokens, give the rest the same bits as a straight run
    const cut = 8;
    try st.reset();
    try pass(g, &w, &c, &st, s, prompt[0..cut], null, null);
    try pass(g, &w, &c, &st, s, prompt[cut..], sa, null);
    try st.reset();
    try pass(g, &w, &c, &st, s, prompt[0..cut], null, null);
    var snap = try hip.memory.DeviceBuffer.alloc(&g.r, st.recurrentBytes());
    defer snap.free();
    try st.save(snap, g.stream.handle);
    const flip = st.flip;
    for (prompt[cut..][0..3]) |t| try pass(g, &w, &c, &st, s, &.{t}, null, null);
    try st.load(snap, cut, flip, g.stream.handle);
    try pass(g, &w, &c, &st, s, prompt[cut..], sd, null);
    try std.testing.expectEqualSlices(u16, sa, sd);
    std.debug.print("  nemochonk saved prefix: {d} tokens resumed after 3 others, {d} blocks bit-exact\n", .{ cut, n });
}

test "NemoChonk prompt rows on the matrix cores vs the dot2 linears vs decode rows: streams and picks a block" {
    const dir = rig.checkpointDir() orelse return error.SkipZigTest;
    // "<s>The capital of France is Paris. The capital of Germany is" and its greedy continuation: 37 rows
    const prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 1879, 9056, 1398, 26048, 1460, 19639, 1046, 1879, 9056, 1398, 36096, 1460, 32709, 1046, 1879, 9056, 1398, 48179, 1460, 22484, 1046, 1879, 9056, 1398, 1327, 10836, 33061, 1460, 19585 };
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const g = try rig.Gpu.open(1 << 30);
    defer g.close();
    if (!g.l.nemochonk.wmma or prompt.len < nc.wmma_rows) return error.SkipZigTest;
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 0, .stage = prompt.len });
    defer w.deinit();
    var st = try state.init(gpa, &g.r, &c, 64, nc.kv_bf16);
    defer st.deinit();
    var sb = try hip.memory.DeviceBuffer.alloc(&g.r, forward.streamBytes(prompt.len, c.hidden));
    defer sb.free();
    const s = @intFromPtr(sb.ptr);
    const n = w.layers.len;
    const width = streams * c.hidden;
    // 0: the matrix cores, 1: the dot2 linears, 2: decode rows, 3: the matrix cores but dot2 for the routed experts
    var snaps: [4][]u16 = undefined;
    var picks: [4][]i32 = undefined;
    var probs: [4][]f32 = undefined;
    for (&snaps, &picks, &probs) |*sn, *pk, *pr| {
        sn.* = try gpa.alloc(u16, n * width);
        pk.* = try gpa.alloc(i32, n * c.topk);
        pr.* = try gpa.alloc(f32, c.vocab);
        @memset(pk.*, -1);
    }
    defer for (snaps, picks, probs) |sn, pk, pr| {
        gpa.free(sn);
        gpa.free(pk);
        gpa.free(pr);
    };
    try passLogits(g, &w, &c, &st, s, &prompt, snaps[0], picks[0], probs[0]);
    g.l.nemochonk.grouped_wide = 0;
    try st.reset();
    try passLogits(g, &w, &c, &st, s, &prompt, snaps[3], picks[3], probs[3]);
    g.l.nemochonk.wmma = false;
    try st.reset();
    try passLogits(g, &w, &c, &st, s, &prompt, snaps[1], picks[1], probs[1]);
    try st.reset();
    for (0..prompt.len - 1) |i| try pass(g, &w, &c, &st, s, prompt[i..][0..1], null, null);
    try passLogits(g, &w, &c, &st, s, prompt[prompt.len - 1 ..], snaps[2], picks[2], probs[2]);
    // the next token's distribution of each pass: softmax of the last row's logits
    var next: [4]usize = undefined;
    for (probs, &next) |pr, *nx| {
        nx.* = std.mem.indexOfMax(f32, pr);
        const top = pr[nx.*];
        var sum: f64 = 0;
        for (pr) |v| sum += @exp(@as(f64, v - top));
        for (pr) |*v| v.* = @floatCast(@exp(@as(f64, v.* - top)) / sum);
    }
    const bf16 = g.ops().bf16;
    var least: f64 = 1;
    var apart: f64 = 0;
    const names = [_][]const u8{ "matrix vs dot2", "matrix vs decode", "dot2 vs decode", "matrix vs matrix with dot2 experts" };
    for ([_][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 }, .{ 0, 3 } }, names) |ab, name| {
        var first: ?usize = null;
        var flipped: usize = 0;
        var worst: f64 = 1;
        for (0..n) |b| {
            const cos = cosine(snaps[ab[0]][b * width ..][0..width], snaps[ab[1]][b * width ..][0..width], bf16);
            flipped += flips(picks[ab[0]][b * c.topk ..][0..c.topk], picks[ab[1]][b * c.topk ..][0..c.topk]);
            if (first == null and cos < 0.99999) first = b;
            if (b + 1 < n) worst = @min(worst, cos);
        }
        const last = cosine(snaps[ab[0]][(n - 1) * width ..], snaps[ab[1]][(n - 1) * width ..], bf16);
        var tv: f64 = 0;
        for (probs[ab[0]], probs[ab[1]]) |p, q| tv += 0.5 * @abs(@as(f64, p) - q);
        std.debug.print("  nemochonk {d} rows, {s}: final cosine {d:.7}, worst block before it {d:.7}, first block under 0.99999: {?d}; {d} picks differ; next token {d} ({d:.4}) vs {d} ({d:.4}), total variation {d:.4}\n", .{ prompt.len, name, last, worst, first, flipped, next[ab[0]], probs[ab[0]][next[ab[0]]], next[ab[1]], probs[ab[1]][next[ab[1]]], tv });
        least = @min(least, worst);
        apart = @max(apart, tv);
        try std.testing.expectEqual(next[ab[0]], next[ab[1]]);
    }
    // the last block's gate of the row's largest readout is near 0, so its stream cosine moves; the token must not
    try std.testing.expect(least > 0.99 and apart < 0.01);
}
