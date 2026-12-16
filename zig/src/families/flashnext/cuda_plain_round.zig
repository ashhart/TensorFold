//! Fast single-GPU Plain (--no-drafts) decode round: two-stage Head2 + GPU argmax/top-k + CUDA graph.
//! 100% bit-exact to Engine.round + tokenAt; falls back cleanly for TP, masks, host-logits, or wide sampling.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const mtp = @import("cuda_mtp.zig");
const draw = @import("cuda_mtp_draw.zig");
const head2 = @import("cuda_head2.zig");
const window_graph = @import("cuda_window_graph.zig");
const wt = @import("cuda_prompt_wt.zig");
const be = lanes.backend;

const round_streams: usize = 64;
const vocab = wt.vocab;
const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };

/// TF_THOR_PLAIN_FAST=0 disables the single-GPU Head2 + graph plain round; default on for cc 11.0.
pub fn enabled(driver: *const cuda.Driver) bool {
    if (std.c.getenv("TF_THOR_PLAIN_FAST")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return (driver.currentCapability() catch 0) == 110;
}

/// Choose a shared Head2 k for a plain chunk (1: all greedy; k>1: all greedy or same top_k <= 64 with topkOn; 0: fallback).
pub fn chooseHeadK(wins: []const be.Window, at_window: []const usize, topk_on: bool) u8 {
    var k: u8 = 0;
    for (at_window) |wi| {
        const w = wins[wi];
        if (w.masks.len != 0) return 0;
        const sm = w.stream.sampling;
        if (!mtp.isSampled(sm)) {
            if (k == 0) k = 1;
            continue;
        }
        if (!topk_on or !draw.usable(sm.?)) return 0;
        const sk: u8 = @intCast(sm.?.top_k);
        if (k > 1 and k != sk) return 0;
        k = sk;
    }
    return k;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn PlainChunk(comptime P: type) type {
    return struct {
        p: *P,
        ids: []const u32,
        h2: *const head2.Head2,
        out: u64,
        n: usize,
        head_k: u8,
        need_best: bool,
        need_topk: bool,

        pub fn run(r: @This()) !void {
            try r.p.chunk(r.ids, 0, null);
            const st = r.p.stream;
            if (r.need_best) {
                var a: cuda.Args = .{};
                a.add(r.out);
                a.add(cint(vocab));
                a.add(@as(c_longlong, vocab));
                a.add(r.h2.cand.ptr);
                try cuda.launch.launch(r.h2.best_fn, .{ .grid = .{ .x = @intCast(r.n) }, .block = .{ .x = 1024 } }, st, &a);
            }
            if (r.need_topk) {
                if (r.h2.topk_split) |ts| {
                    try ts.run(st, r.out, vocab, vocab, r.n, r.head_k, r.h2.seeds_v.ptr, r.h2.seeds_c.ptr);
                } else {
                    var a: cuda.Args = .{};
                    a.add(r.out);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(cint(r.head_k));
                    a.add(r.h2.seeds_v.ptr);
                    a.add(r.h2.seeds_c.ptr);
                    try cuda.launch.launch(r.h2.topk_fn, .{ .grid = .{ .x = @intCast(r.n) }, .block = .{ .x = 1024 } }, st, &a);
                }
            }
        }
    };
}

/// Run plain (non-drafting) windows in chunks of up to 32 streams; uses Head2 + GPU draw + CUDA graph when eligible.
pub fn run(self: anytype, comptime Tri: type, wins: []const be.Window, out: []be.Verified, seqs: []*prompt.Seq, ids: []const u32, at_window: []const usize) !void {
    const e = self.engine;
    const can_fast = self.ranks == null and e.head2 != null and enabled(e.driver) and !@import("cuda_batch_state.zig").verifyHostLogits();
    const topk_on = can_fast and head2.topkOn();
    var at: usize = 0;
    while (at < seqs.len) : (at += round_streams) {
        const n = @min(round_streams, seqs.len - at);
        const c_seqs = seqs[at..][0..n];
        const c_ids = ids[at..][0..n];
        const c_at = at_window[at..][0..n];
        const head_k: u8 = if (can_fast and n <= head2.max_rows) chooseHeadK(wins, c_at, topk_on) else 0;
        if (head_k == 0) {
            if (self.ranks) |r|
                try r.round(Tri, self.tri(), c_seqs, c_ids, self.logits.ptr)
            else
                try e.round(Tri, self.tri(), c_seqs, c_ids, self.logits.ptr);
            for (c_seqs, c_at) |q, wi| out[wi].sampled[0] = try self.tokenAt(q, wins[wi].stream, wins[wi].positions[0], wins[wi].masks);
            continue;
        }
        try runFast(self, Tri, wins, out, c_seqs, c_ids, c_at, head_k);
    }
}

fn runFast(self: anytype, comptime Tri: type, wins: []const be.Window, out: []be.Verified, seqs: []*prompt.Seq, ids: []const u32, at_window: []const usize, head_k: u8) !void {
    const e = self.engine;
    const h2 = e.head2.?;
    const n = seqs.len;
    var cap: usize = 0;
    var need_best = false;
    var need_topk = false;
    for (seqs, at_window) |q, wi| {
        if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
        cap = @max(cap, q.cap);
        if (mtp.isSampled(wins[wi].stream.sampling)) need_topk = true else need_best = true;
    }
    var lane_buf: [round_streams]batch.Lane = undefined;
    var untaught_buf: [round_streams]bool = undefined;
    var scale_buf: [round_streams]f32 = undefined;
    const s = try e.reserve(n);
    const scores = try e.reserveScores(cap, 1);
    for (seqs, lane_buf[0..n], untaught_buf[0..n]) |q, *l, *u| {
        l.* = .{ .seq = q.view(scores), .pos = q.fed, .rows = 1 };
        u.* = q.untaught;
    }
    const reads = pocket.reads(untaught_buf[0..n], scale_buf[0..n]);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scale_buf[0..n]);
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = self.tri(),
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lane_buf[0].seq,
        .lanes = lane_buf[0..n],
        .hooks = .{ .logits = .all, .logits_out = self.logits.ptr, .head_k = head_k },
    };
    const has_media = for (seqs) |q| {
        if (q.media != null) break true;
    } else false;
    const runner: PlainChunk(batch.Pass(Tri)) = .{ .p = &p, .ids = ids, .h2 = h2, .out = self.logits.ptr, .n = n, .head_k = head_k, .need_best = need_best, .need_topk = need_topk };
    defer @import("cuda_batch_taps.zig").clearDevStaged();
    if (window_graph.enabled() and window_graph.sharedGraphAllowed(n) and p.m.pocket == null and !has_media) {
        const attn = @import("cuda_batch_lanes.zig").useAttn(&p, n);
        // encode need_best/need_topk in head_k high bits for graph slot isolation (head_k <= 64)
        const graph_hk: u8 = head_k | (@as(u8, @intFromBool(need_best)) << 7) | (@as(u8, @intFromBool(need_topk)) << 6);
        const key = window_graph.SharedKey.init(lane_buf[0..n], s, scores, @intFromPtr(p.m.layers.ptr), self.logits.ptr, attn, graph_hk);
        try window_graph.stageWindow(&p, ids, 0);
        try e.graphs.shared.run(e.gpa, e.stream.*, key, runner);
    } else {
        if (window_graph.hasGpuPle(p.m.ngram)) try window_graph.stageWindow(&p, ids, 0);
        try runner.run();
    }
    try e.complete();
    if (h2.show) h2.report(e.stream.*);
    var best_host: [round_streams * 4]f32 = undefined;
    var vals_host: [round_streams * draw.topk_max]u16 = undefined;
    var cols_host: [round_streams * draw.topk_max]i32 = undefined;
    const d = e.stream.d;
    if (need_best) try cuda.memory.download(d, h2.cand.ptr, std.mem.sliceAsBytes(best_host[0 .. n * 4]));
    if (need_topk) {
        const k: usize = head_k;
        try cuda.memory.download(d, h2.seeds_v.ptr, std.mem.sliceAsBytes(vals_host[0 .. n * k]));
        try cuda.memory.download(d, h2.seeds_c.ptr, std.mem.sliceAsBytes(cols_host[0 .. n * k]));
    }
    for (seqs, at_window, 0..) |q, wi, r| {
        q.fed += 1;
        const w = wins[wi];
        const sm = w.stream.sampling;
        if (!mtp.isSampled(sm)) {
            out[wi].sampled[0] = full.pickBest(best_host[r * 4 ..][0..4].*) catch blk: {
                try cuda.memory.download(d, self.logits.ptr + r * vocab * 2, std.mem.sliceAsBytes(q.logits)[0 .. vocab * 2]);
                break :blk try self.tokenAt(q, w.stream, w.positions[0], w.masks);
            };
        } else {
            const k: usize = head_k;
            out[wi].sampled[0] = try draw.drawTopk(self.gpa, vals_host[r * k ..][0..k], cols_host[r * k ..][0..k], null, w.positions[0], sm.?);
        }
    }
}

test "chooseHeadK: greedy, matching top_k, mixed and masked" {
    const S = lanes.Stream;
    var s_g = try S.init(std.testing.allocator, .{ .id = "g", .prompt = &.{1}, .max_new = 4 });
    defer s_g.deinit(std.testing.allocator);
    var s_k20 = try S.init(std.testing.allocator, .{ .id = "k20", .prompt = &.{1}, .max_new = 4, .sampling = .{ .temperature = 0.7, .top_k = 20, .seed = 1 } });
    defer s_k20.deinit(std.testing.allocator);
    var s_k40 = try S.init(std.testing.allocator, .{ .id = "k40", .prompt = &.{1}, .max_new = 4, .sampling = .{ .temperature = 0.7, .top_k = 40, .seed = 1 } });
    defer s_k40.deinit(std.testing.allocator);
    const mask = [_]u32{1};
    const wins = [_]be.Window{
        .{ .stream = &s_g, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_k20, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_k40, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_g, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{}, .masks = &mask },
    };
    try std.testing.expectEqual(@as(u8, 1), chooseHeadK(&wins, &.{0}, false));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{1}, false));
    try std.testing.expectEqual(@as(u8, 20), chooseHeadK(&wins, &.{1}, true));
    try std.testing.expectEqual(@as(u8, 20), chooseHeadK(&wins, &.{ 0, 1 }, true));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{ 1, 2 }, true));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{ 0, 3 }, true));
}
