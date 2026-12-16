//! Several streams' drafted windows in one batched pass (Engine.windows), each row's bits its lone pass's.
const std = @import("std");
const cuda = @import("cuda");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const vocab = @import("cuda_prompt_wt.zig").vocab;
const window_graph = @import("cuda_window_graph.zig");
const Engine = prompt.Engine;
const Seq = prompt.Seq;

/// Whether a multi-lane shared pass (`Engine.windowsBest`) is eligible for `SharedKey` CUDA graph capture/replay.
/// Honors `TF_THOR_V165_SHARED_GRAPH_MAX_M` (default `0` = unlimited / V16.4): when `max_m > 0` and `total_rows > max_m`,
/// bypasses `SharedKey` graph capture/replay (and `shared_pre`/`shared_post` overlap graphs) to run the exact eager path.
pub fn canUseSharedGraph(
    window_graph_on: bool,
    total_rows: usize,
    max_m: u32,
    has_pocket: bool,
    has_collective: bool,
    has_media: bool,
) bool {
    return window_graph_on and window_graph.sharedGraphAllowedFor(total_rows, max_m) and !has_pocket and !has_collective and !has_media;
}

/// Whether a multi-lane shared pass (`Engine.windowsBest`) can use shape-invariant pooled CUDA graphs (`dev_ok = true`).
/// Taps no longer disable pooling when either skipped (Phase 1A Batched MTP on wide batches) or device-table backed (`tf_dspark16_tap_rows_lanes`).
pub fn canPoolSharedWindows(
    taps_active: bool,
    taps_dev_ready: bool,
    streams_ok: bool,
    n_lanes: usize,
    dev_max_lanes: usize,
    attn64: bool,
    ple_ok: bool,
    gdn_ok: bool,
) bool {
    const taps_ok = !taps_active or taps_dev_ready;
    return taps_ok and streams_ok and n_lanes >= 2 and n_lanes <= dev_max_lanes and attn64 and ple_ok and gdn_ok;
}

/// Whether a solo verify window (including multi-row M = 1, 4, 8, 12, 16 up to mtp.max_rows) is eligible for CUDA graph capture.
pub fn canGraphVerifyWindow(
    rows: usize,
    scratch_cap: usize,
    logits: batch.Logits,
    host_logits: bool,
    has_moe_add: bool,
    has_collective: bool,
    has_media: bool,
    has_pocket: bool,
) bool {
    if (rows == 0 or rows > @import("cuda_mtp.zig").max_rows or rows > scratch_cap) return false;
    return logits == .all and !host_logits and !has_moe_add and !has_collective and !has_media and !has_pocket;
}

/// A drafted window on one GPU as a graph (one chunk, scores left on the device, no media or adds); true once run.
pub fn forwardGraph(e: *Engine, comptime Tri: type, p: *batch.Pass(Tri), seq: *Seq, ids: []const u32, hooks: batch.Hooks) !bool {
    if (!window_graph.enabled()) return false;
    if (!canGraphVerifyWindow(ids.len, p.s.cap, hooks.logits, hooks.host_logits, hooks.moe_add != null, e.collective != null, seq.media != null, p.m.pocket != null)) return false;
    const retain_parity = window_graph.retainSettleGraphsDefault(e.batch_k.thor != null or window_graph.zeroBubbleOn());
    const key = window_graph.Key.initParity(seq, seq.fed, ids.len, p.s, p.seq.scores, @intFromPtr(p.m.layers.ptr), hooks, retain_parity);
    if (window_graph.pleOverlapOn(p)) {
        try window_graph.runOverlap(e, key, p, ids, seq.fed, false);
    } else {
        try window_graph.stageWindow(p, ids, seq.fed);
        const drain_cap = window_graph.v18DrainSoloCapture();
        const cap_ov: ?u8 = if (drain_cap > 0 and e.graphs.wasSharedGen(seq.gen)) drain_cap else null;
        try e.graphs.window.runCaptureAfter(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = p, .ids = ids, .pos0 = seq.fed }, cap_ov);
    }
    seq.fed += ids.len;
    return true;
}

/// A stream's window in a shared pass: its rows, and where its rollback rows, hidden rows and scores go (0: none).
pub const Window = struct { seq: *Seq, ids: []const u32, keep: ?*const batch.Keep = null, streams: u64 = 0, logits: u64 = 0, head_k: u8 = 0 };

/// Several streams' windows in one batched pass, each row's bits its lone pass's; `out` holds every row's scores.
pub fn windows(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64) !void {
    return windowsBest(e, Tri, tri, wins, out, 0);
}

pub fn windowsBest(e: *Engine, comptime Tri: type, tri: Tri, wins: []const Window, out: u64, head2_best: u64) !void {
    if (wins.len == 0) return error.UnexpectedTensor;
    var total: usize = 0;
    var cap: usize = 0;
    var head_k: u8 = wins[0].head_k;
    for (wins) |w| head_k = if (head_k == 0 or w.head_k == 0) 0 else @max(head_k, w.head_k);
    for (wins) |w| {
        if (w.ids.len == 0 or w.seq.fed + w.ids.len > w.seq.cap) return error.UnexpectedTensor;
        total += w.ids.len;
        cap = @max(cap, w.seq.cap);
    }
    if (total > e.chunk) return error.UnexpectedTensor;
    var lanes_stk: [64]batch.Lane = undefined;
    var ids_stk: [512]u32 = undefined;
    var untaught_stk: [512]bool = undefined;
    var scales_stk: [512]f32 = undefined;
    const lanes = if (wins.len <= lanes_stk.len) lanes_stk[0..wins.len] else try e.gpa.alloc(batch.Lane, wins.len);
    defer if (wins.len > lanes_stk.len) e.gpa.free(lanes);
    const ids = if (total <= ids_stk.len) ids_stk[0..total] else try e.gpa.alloc(u32, total);
    defer if (total > ids_stk.len) e.gpa.free(ids);
    // an untaught stream's rows read no pocket, as in a round
    const untaught = if (total <= untaught_stk.len) untaught_stk[0..total] else try e.gpa.alloc(bool, total);
    defer if (total > untaught_stk.len) e.gpa.free(untaught);
    const scales = if (total <= scales_stk.len) scales_stk[0..total] else try e.gpa.alloc(f32, total);
    defer if (total > scales_stk.len) e.gpa.free(scales);
    const s = try e.reserve(total);
    const scores = try e.reserveScores(cap, s.cap);
    var at: usize = 0;
    for (wins, lanes) |w, *l| {
        l.* = .{ .seq = w.seq.view(scores), .pos = w.seq.fed, .rows = w.ids.len, .keep = w.keep, .streams = w.streams, .logits = w.logits };
        @memcpy(ids[at..][0..w.ids.len], w.ids);
        @memset(untaught[at..][0..w.ids.len], w.seq.untaught);
        at += w.ids.len;
    }
    const reads = pocket.reads(untaught, scales);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scales);
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = tri,
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lanes[0].seq,
        .lanes = lanes,
        .hooks = .{ .logits = .all, .logits_out = out, .head_k = head_k, .head2_best = head2_best },
    };
    const media = for (wins) |w| {
        if (w.seq.media != null) break true;
    } else false;
    const taps = @import("cuda_batch_taps.zig");
    defer taps.clearDevStaged();
    if (canUseSharedGraph(window_graph.enabled(), total, window_graph.sharedGraphMaxM(), p.m.pocket != null, e.collective != null, media)) {
        // on one GPU: staged, then the pass as a graph (shape-invariant SharedKey when device lane tables active)
        const attn = @import("cuda_batch_lanes.zig").useAttn(&p, ids.len);
        const attn64 = @import("cuda_thor_attn_lanes.zig").useAttn64(&p, ids.len);
        const ple_ok = if (comptime @hasDecl(Tri, "hasPleLanes")) tri.hasPleLanes() else false;
        const gdn_ok = @import("cuda_batch_gdn_lanes.zig").devTablesReady(&p);
        const taps_active = taps.activeForLanes(wins.len);
        const taps_dev_ready = taps.devReady();
        const streams_ok = for (lanes) |l| {
            if (l.streams != 0 and ((l.streams & 15) != 0)) break false;
        } else true;
        const dev_ok = canPoolSharedWindows(taps_active, taps_dev_ready, streams_ok, wins.len, @import("cuda_batch_state.zig").dev_max_lanes, attn64, ple_ok, gdn_ok);
        const taps_tag: u8 = if (!taps_active) 0 else if (taps_dev_ready) 1 else 2;
        const key = window_graph.SharedKey.initPooledTaps(lanes, s, scores, @intFromPtr(p.m.layers.ptr), out, attn, dev_ok, head_k, head2_best, taps_tag);
        if (wins.len >= 2 and window_graph.v18DrainSoloCapture() > 0) {
            for (wins) |w| e.graphs.noteSharedGen(w.seq.gen);
        }
        if (window_graph.pleOverlapOn(&p)) {
            try window_graph.runOverlap(e, key, &p, ids, 0, true);
        } else if (window_graph.v18SharedGraphSplitEnabled() and wins.len >= 2 and p.m.layers.len > @import("cuda_prompt_wt.zig").ple_layer) {
            try window_graph.stageWindow(&p, ids, 0);
            try e.graphs.shared_pre.run(e.gpa, e.stream.*, key, window_graph.SplitChunk(batch.Pass(Tri), true){ .p = &p, .ids = ids, .pos0 = 0 });
            try e.graphs.shared_post.run(e.gpa, e.stream.*, key, window_graph.SplitChunk(batch.Pass(Tri), false){ .p = &p, .ids = ids, .pos0 = 0 });
        } else {
            try window_graph.stageWindow(&p, ids, 0);
            try e.graphs.shared.run(e.gpa, e.stream.*, key, window_graph.Chunk(batch.Pass(Tri)){ .p = &p, .ids = ids, .pos0 = 0 });
        }
    } else {
        if (window_graph.hasGpuPle(p.m.ngram)) try window_graph.stageWindow(&p, ids, 0);
        try p.chunk(ids, 0, null);
    }
    // each stream's last row in its host scores only when asked: the drafted windows' draws read `out` on stream
    const host = @import("cuda_batch_state.zig").verifyHostLogits();
    if (host) {
        try e.complete();
        const d = e.stream.d;
        at = 0;
        for (wins) |w| {
            at += w.ids.len;
            try cuda.memory.download(d, out + (at - 1) * vocab * 2, std.mem.sliceAsBytes(w.seq.logits)[0 .. vocab * 2]);
        }
    }
    for (wins) |w| w.seq.fed += w.ids.len;
}

test "canGraphVerifyWindow captures standard multi-row verify buckets M = 1, 4, 8, 12, 16 and rejects unsafe modes" {
    const t = std.testing;
    for (window_graph.verify_window_buckets) |m| {
        try t.expect(canGraphVerifyWindow(m, 64, .all, false, false, false, false, false));
    }
    try t.expect(!canGraphVerifyWindow(0, 64, .all, false, false, false, false, false));
    try t.expect(!canGraphVerifyWindow(@import("cuda_mtp.zig").max_rows + 1, 64, .all, false, false, false, false, false));
    try t.expect(!canGraphVerifyWindow(16, 12, .all, false, false, false, false, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .last, false, false, false, false, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .all, true, false, false, false, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .all, false, true, false, false, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .all, false, false, true, false, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .all, false, false, false, true, false));
    try t.expect(!canGraphVerifyWindow(8, 64, .all, false, false, false, false, true));
}

test "V14-P1 canPoolSharedWindows enables dev_ok for Phase 1A MTP (taps skipped) and Phase 1B dev-table taps" {
    const t = std.testing;
    // Phase 1A (B=4..64 routed to MTP, taps skipped): dev_ok = true even without dev-tap kernel
    try t.expect(canPoolSharedWindows(false, false, true, 64, 64, true, true, true));
    // Phase 1B (B=2..64 batched DSpark16, taps active + tf_dspark16_tap_rows_lanes registered): dev_ok = true!
    try t.expect(canPoolSharedWindows(true, true, true, 64, 64, true, true, true));
    try t.expect(canPoolSharedWindows(true, true, true, 2, 64, true, true, true));
    // Legacy external drafter without device-table taps: safely disables pooling
    try t.expect(!canPoolSharedWindows(true, false, true, 64, 64, true, true, true));
    // Respects lane bounds and table readiness
    try t.expect(!canPoolSharedWindows(false, true, true, 1, 64, true, true, true));
    try t.expect(!canPoolSharedWindows(false, true, true, 65, 64, true, true, true));
    try t.expect(!canPoolSharedWindows(true, true, false, 8, 64, true, true, true));
    try t.expect(!canPoolSharedWindows(true, true, true, 8, 64, false, true, true));
    try t.expect(!canPoolSharedWindows(true, true, true, 8, 64, true, false, true));
    try t.expect(!canPoolSharedWindows(true, true, true, 8, 64, true, true, false));
}

test "V16.5 canUseSharedGraph enforces TF_THOR_V165_SHARED_GRAPH_MAX_M while preserving default-0 V16.4 behavior" {
    const t = std.testing;
    // Default max_m=0 (exact V16.4): graphs allowed at any M when enabled and no blockers
    try t.expect(canUseSharedGraph(true, 1, 0, false, false, false));
    try t.expect(canUseSharedGraph(true, 192, 0, false, false, false));
    try t.expect(canUseSharedGraph(true, 256, 0, false, false, false));
    // max_m=127: M <= 127 stays graphed; M >= 128 takes eager path
    try t.expect(canUseSharedGraph(true, 1, 127, false, false, false));
    try t.expect(canUseSharedGraph(true, 64, 127, false, false, false));
    try t.expect(canUseSharedGraph(true, 127, 127, false, false, false));
    try t.expect(!canUseSharedGraph(true, 128, 127, false, false, false));
    try t.expect(!canUseSharedGraph(true, 192, 127, false, false, false));
    // Existing blockers still disable graphs even when M <= max_m
    try t.expect(!canUseSharedGraph(false, 64, 127, false, false, false));
    try t.expect(!canUseSharedGraph(true, 64, 127, true, false, false));
    try t.expect(!canUseSharedGraph(true, 64, 127, false, true, false));
    try t.expect(!canUseSharedGraph(true, 64, 127, false, false, true));
}
