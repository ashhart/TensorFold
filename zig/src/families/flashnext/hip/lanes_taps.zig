//! DFlash2 tap configuration and lane feature views for Flash Next on HIP.
const std = @import("std");
const hip = @import("hip");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const cache = @import("cache.zig");
const engine_mod = @import("engine.zig");
const lanes_mod = @import("lanes.zig");

const Engine = engine_mod.Engine;
const Fx = lanes_mod.Fx;
const Lane = lanes_mod.Lane;
const be = lanes.backend;

/// Rows behind a stream's newest chunk the tap ring retains for DFlash2 absorb passes.
pub const tap_window = serve.draft_config.tap_window;

/// Configures `e`'s tapped layers and ring depth, clearing any captured round graphs and idle pooled caches.
pub fn setTaps(e: *Engine, layers: []const u32) !void {
    const m = &e.weights.model;
    if (layers.len > 0 and e.o.rank != 0) return error.TapsUnderTensorParallel;
    if (layers.len > m.taps.layers.len) return error.TooManyTaps;
    for (layers, 0..) |l, i| {
        if (l >= e.cfg.layers) return error.BadTap;
        if (std.mem.indexOfScalar(u32, layers[0..i], l) != null) return error.DuplicateTap;
    }
    if (layers.len > 0 and e.act.size() != 2) return error.TapsNeed16Bit;
    try e.stream.synchronize();
    e.graphs.deinit();
    e.graphs = engine_mod.Graphs.init(e.gpa);
    e.chosen = null;
    e.pool.clear(e.gpa);
    @memcpy(m.taps.layers[0..layers.len], layers);
    m.taps.n = layers.len;
    m.taps.rows = if (layers.len > 0) tap_window + @max(e.o.chunk, cache.max_window) else 0;
}

/// Target handles shared with the DFlash2 drafter (`serve.draft.Draft`).
pub fn draftTarget(e: *const Engine) serve.draft.Target {
    const m = &e.weights.model;
    return .{
        .driver = &e.driver,
        .lib = &e.lib,
        .stream = e.stream,
        .act = e.act,
        .spec = serve.draft_config.Target.of(m.dims),
        .embed = m.embed,
        .head = m.draft_head_full orelse m.head,
        .taps = &m.taps,
        .tp = m.tp != null and m.draft_head_full == null,
        .tree_nodes = if (m.tp == null) cache.max_window - 1 else 0,
        .graphs = serve.draft_frame.graphsEnabled(e),
    };
}

/// Prepares `f`'s tap rings for `taps` before any stream opens (idempotent if already configured).
pub fn prepareFeatures(f: *Fx, taps: []const u32) !void {
    if (f.e.o.rank != 0) return error.TapsUnderTensorParallel;
    const t = &f.e.weights.model.taps;
    if (taps.len > 0 and std.mem.eql(u32, taps, t.layers[0..t.n])) {
        f.drafts = 0;
        return;
    }
    if (f.lanes.count() != 0) return error.TapsAfterStreams;
    try setTaps(f.e, taps);
    if (taps.len > 0) f.drafts = 0;
}

/// Device feature view for rows `[start, start + count)` in `lane`'s tap ring.
pub fn features(f: *const Fx, lane: *const Lane, taps: []const u32, start: u64, count: u32) !be.Features {
    const t = &f.e.weights.model.taps;
    if (taps.len != t.n or !std.mem.eql(u32, taps, t.layers[0..t.n])) return error.TapsMismatch;
    const ring = lane.caches.tap orelse return error.NoTaps;
    const written = @max(lane.caches.len + if (lane.pending) |p| p.rows else 0, lane.tapped_end);
    const end = start + count;
    if (count == 0 or start < lane.tapped_from or end > written) return error.RowsNotHeld;
    if (@max(start, end -| tap_window) < written -| t.rows) return error.RowsNotHeld;
    const row_bytes = t.n * f.e.weights.model.dims.hidden * 2;
    return .{
        .buffer = ring.base(),
        .offset = start,
        .rows = count,
        .row_bytes = @intCast(row_bytes),
        .space = .device,
        .device = f.e.o.device,
        .dtype = if (f.e.act == .bf16) .bf16 else .f16,
    };
}

test "features enforces tapped_from on resumed lanes, pending rows, and ring retention" {
    var e: Engine = undefined;
    e.o = .{ .device = 0, .world = 1, .chunk = 512 };
    e.act = .bf16;
    e.weights.model.dims.hidden = 16;
    e.weights.model.taps = .{ .n = 2, .rows = tap_window + 512 };
    e.weights.model.taps.layers[0..2].* = .{ 19, 35 };

    var fx: Fx = undefined;
    fx.e = &e;

    var lane: Lane = undefined;
    lane.caches.tap = .{ .r = undefined, .ptr = @ptrFromInt(0x4000), .len = 1024 };
    lane.caches.len = 200;
    lane.pending = .{ .tokens = undefined, .rows = 4 };
    lane.tapped_from = 128;
    lane.tapped_end = 204;

    try std.testing.expectError(error.TapsMismatch, features(&fx, &lane, &.{19}, 128, 4));
    try std.testing.expectError(error.RowsNotHeld, features(&fx, &lane, &.{ 19, 35 }, 127, 4));
    try std.testing.expectError(error.RowsNotHeld, features(&fx, &lane, &.{ 19, 35 }, 200, 5));
    try std.testing.expectError(error.RowsNotHeld, features(&fx, &lane, &.{ 19, 35 }, 128, 0));

    const got = try features(&fx, &lane, &.{ 19, 35 }, 128, 76);
    try std.testing.expectEqual(@as(u64, 0x4000), got.buffer);
    try std.testing.expectEqual(@as(u64, 128), got.offset);
    try std.testing.expectEqual(@as(u32, 76), got.rows);
    try std.testing.expectEqual(@as(u32, 2 * 16 * 2), got.row_bytes);
    try std.testing.expectEqual(be.Features.Space.device, got.space);
    try std.testing.expectEqual(be.Features.Dtype.bf16, got.dtype);

    // Non-prefix tree keep advances caches.len along the kept path; the verified window stays in the tap ring.
    lane.pending = null;
    lane.caches.len = 202;
    lane.tapped_end = 208;
    const tree_view = try features(&fx, &lane, &.{ 19, 35 }, 200, 6);
    try std.testing.expectEqual(@as(u64, 200), tree_view.offset);
    try std.testing.expectEqual(@as(u32, 6), tree_view.rows);

    // Ring wrap: once written exceeds tap_rows, older rows outside tap_window are refused.
    lane.tapped_from = 0;
    lane.caches.len = tap_window + 1000;
    lane.tapped_end = tap_window + 1000;
    lane.pending = null;
    try std.testing.expectError(error.RowsNotHeld, features(&fx, &lane, &.{ 19, 35 }, 0, 10));
    const fresh = try features(&fx, &lane, &.{ 19, 35 }, 500, 100);
    try std.testing.expectEqual(@as(u64, 500), fresh.offset);
}

test "setTaps validates world size, layer bounds, and duplicate taps" {
    const Mock = struct {
        fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            return 0;
        }
    };
    var r: hip.Runtime = undefined;
    r.api.hipStreamSynchronize = Mock.sync;
    var e: Engine = undefined;
    e.gpa = std.testing.allocator;
    e.o = .{ .world = 1, .chunk = 1024 };
    e.cfg.layers = 40;
    e.act = .bf16;
    e.stream = .{ .r = &r, .handle = null };
    e.graphs = engine_mod.Graphs.init(std.testing.allocator);
    defer e.graphs.deinit();
    e.chosen = null;
    e.pool = .{};
    defer e.pool.deinit(std.testing.allocator);
    e.weights.model.taps = .{};

    try std.testing.expectError(error.BadTap, setTaps(&e, &.{40}));
    try std.testing.expectError(error.DuplicateTap, setTaps(&e, &.{ 19, 19 }));
    e.o.world = 2;
    e.o.rank = 1;
    try std.testing.expectError(error.TapsUnderTensorParallel, setTaps(&e, &.{19}));
    e.o.rank = 0;
    try setTaps(&e, &.{19});
    e.o.world = 1;

    try setTaps(&e, &.{ 19, 23, 27, 31, 35 });
    try std.testing.expectEqual(@as(usize, 5), e.weights.model.taps.n);
    try std.testing.expectEqual(@as(usize, tap_window + 1024), e.weights.model.taps.rows);
    try std.testing.expectEqual(@as(?usize, 4), e.weights.model.taps.of(35));
    try std.testing.expectEqual(@as(?usize, null), e.weights.model.taps.of(20));
}

test "setTaps and prepareFeatures invalidate idle pooled caches and reconcile f.drafts" {
    const Mock = struct {
        var syncs: usize = 0;
        var frees: usize = 0;
        fn sync(_: hip.abi.Stream) callconv(.c) hip.abi.Result {
            syncs += 1;
            return 0;
        }
        fn free(_: hip.abi.DevicePtr) callconv(.c) hip.abi.Result {
            frees += 1;
            return 0;
        }
    };
    Mock.syncs = 0;
    Mock.frees = 0;
    var r: hip.Runtime = undefined;
    r.api.hipStreamSynchronize = Mock.sync;
    r.api.hipFree = Mock.free;

    const gpa = std.testing.allocator;
    var e: Engine = undefined;
    e.gpa = gpa;
    e.o = .{ .world = 1, .chunk = 512 };
    e.cfg.layers = 40;
    e.act = .bf16;
    e.stream = .{ .r = &r, .handle = null };
    e.graphs = engine_mod.Graphs.init(gpa);
    defer e.graphs.deinit();
    e.chosen = try e.graphs.find(.{ .count = 1 });
    e.pool = .{};
    defer e.pool.deinit(gpa);
    e.weights.model.taps = .{};

    // Seed an idle pooled slot created without taps (tap_desc == 0).
    const Maker = struct {
        r: *const hip.Runtime,
        gpa: std.mem.Allocator,
        pub fn caches(m: @This(), _: usize) !cache.Caches {
            return .{
                .layout = undefined,
                .slot = try m.gpa.alloc(usize, 1),
                .linear = try m.gpa.alloc(bool, 1),
                .mem = .{ .r = m.r, .ptr = @ptrFromInt(0x1000), .len = 0 },
                .window = .{ .r = m.r, .ptr = @ptrFromInt(0x2000), .len = 0 },
                .cin = .{ .r = m.r, .ptr = @ptrFromInt(0x3000), .len = 0 },
                .history = .{ 0, 0 },
            };
        }
    };
    try e.pool.make(gpa, 0, 64, Maker{ .r = &r, .gpa = gpa });
    try std.testing.expectEqual(@as(usize, 1), e.pool.slots.items.len);

    var fx: Fx = undefined;
    fx.e = &e;
    fx.lanes = .empty;
    defer fx.lanes.deinit(gpa);
    fx.drafts = 3;

    // Late prepareFeatures clears stale pool slots and graphs, sets taps, and disables MTP drafts.
    try prepareFeatures(&fx, &.{ 19, 23, 27, 31, 35 });
    try std.testing.expectEqual(@as(usize, 1), Mock.syncs);
    try std.testing.expectEqual(@as(usize, 3), Mock.frees);
    try std.testing.expectEqual(@as(usize, 0), e.pool.slots.items.len);
    try std.testing.expectEqual(@as(usize, 0), e.pool.made.items.len);
    try std.testing.expectEqual(@as(usize, 0), e.graphs.entries.items.len);
    try std.testing.expect(e.chosen == null);
    try std.testing.expectEqual(@as(u32, 0), fx.drafts);

    // Idempotent prepareFeatures preserves a matching pooled slot and still reconciles f.drafts to 0.
    try e.pool.make(gpa, 0, 64, Maker{ .r = &r, .gpa = gpa });
    fx.drafts = 3;
    try prepareFeatures(&fx, &.{ 19, 23, 27, 31, 35 });
    try std.testing.expectEqual(@as(usize, 1), e.pool.slots.items.len);
    try std.testing.expectEqual(@as(u32, 0), fx.drafts);

    // Changing taps with an active stream is refused before touching the pool.
    var lane: Lane = undefined;
    var stream: lanes.Stream = undefined;
    try fx.lanes.put(gpa, &stream, &lane);
    try std.testing.expectError(error.TapsAfterStreams, prepareFeatures(&fx, &.{ 5, 15 }));
    try std.testing.expectEqual(@as(usize, 1), e.pool.slots.items.len);
}

test "draftTarget derives .graphs through draft_frame.graphsEnabled" {
    var e: Engine = undefined;
    e.o = .{};
    e.act = .bf16;
    e.weights.model.dims = std.mem.zeroes(@TypeOf(e.weights.model.dims));
    e.weights.model.dims.hidden = 2048;
    e.weights.model.dims.vocab = 248320;
    e.weights.model.tp = null;
    e.weights.model.draft_head_full = null;
    e.weights.model.head = .{ .n = 124160, .k = 2048 };
    e.o.policy.graphs = .auto;
    try std.testing.expect(draftTarget(&e).graphs);
    try std.testing.expectEqual(@as(usize, cache.max_window - 1), draftTarget(&e).tree_nodes);
    e.weights.model.tp = undefined;
    try std.testing.expect(draftTarget(&e).tp);
    try std.testing.expectEqual(@as(usize, 0), draftTarget(&e).tree_nodes);
    e.weights.model.draft_head_full = .{ .n = 248320, .k = 2048 };
    const tp_target = draftTarget(&e);
    try std.testing.expect(!tp_target.tp);
    try std.testing.expectEqual(@as(u32, 248320), tp_target.head.n);
    try std.testing.expectEqual(@as(usize, 0), tp_target.tree_nodes);
    e.o.policy.graphs = .off;
    try std.testing.expect(!draftTarget(&e).graphs);
}
