//! A skipped DFlash-2 draft pass keeps the verified rows without a CUDA device or checkpoint.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const backend = @import("cuda_backend.zig");
const fwd = @import("cuda_forward.zig");
const df2 = @import("cuda_dflash2.zig");
const Recorder = @import("cuda_kept_test.zig").Recorder;
const t = std.testing;

test "CUDA skipped DFlash-2 draft pass (depth=0) syncs accepted target taps without launching draft body" {
    try checkKeptDraftSkip();
}

fn checkKeptDraftSkip() !void {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuLaunchKernel = Recorder.launch;
    d.api.cuStreamBeginCapture_v2 = Recorder.begin;
    d.api.cuStreamEndCapture = Recorder.end;
    d.api.cuGraphInstantiateWithFlags = Recorder.instantiate;
    d.api.cuGraphDestroy = Recorder.destroyGraph;
    d.api.cuGraphExecDestroy = Recorder.destroyExec;
    d.api.cuGraphLaunch = Recorder.replay;
    d.api.cuGetErrorName = Recorder.errName;
    d.api.cuGetErrorString = Recorder.errStr;
    d.api.cuMemcpyHtoDAsync_v2 = Recorder.upload;
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };

    var ops: @import("cuda_kernels.zig").Ops = undefined;
    ops.rmsnorm = Recorder.function(&d, 3);
    var q4: @import("cuda_q4_kernels.zig").Q4Ops = undefined;
    q4.gemm_mma_bn64 = Recorder.function(&d, 1);
    q4.qkvg_mma = Recorder.function(&d, 2);
    const hidden = 256;
    const ntaps = 3;
    var tap_rows: [32 * ntaps * hidden]u16 = @splat(7);
    var positions: [32]i64 = undefined;
    for (&positions, 0..) |*v, i| v.* = @intCast(500 + i);
    var host_pos: [32]i64 = undefined;
    var kc: [2]u64 = @splat(0);
    var vc: [2]u64 = @splat(0);
    var layers: [2]std.meta.Elem(@FieldType(df2.Drafter, "layers")) = undefined;
    for (&layers) |*ly| {
        ly.k_proj = .{ .q4 = .{} };
        ly.v_proj = .{ .q4 = .{} };
        ly.q_norm = 0;
        ly.k_norm = 0;
    }
    var dr: df2.Drafter = undefined;
    dr.c = .{ .hidden = hidden, .ntaps = ntaps, .block_size = 16 };
    dr.base_ops = &ops;
    dr.q4_ops = &q4;
    dr.df_ops.qk_norm_rope_kv = Recorder.function(&d, 4);
    dr.df_ops.taps_compact = Recorder.function(&d, 6);
    dr.fc = .{ .q4 = .{} };
    dr.hidden_norm = 0;
    dr.layers = &layers;
    dr.kc = &kc;
    dr.vc = &vc;
    dr.taps_buf = @intFromPtr(&tap_rows);
    dr.ctx_raw = 0;
    dr.ctx = 0;
    dr.q = 0;
    dr.k_tmp = 0;
    dr.v_tmp = 0;
    dr.splitk_buf = 0;
    dr.ring_size = df2.default_ring_size;
    dr.draft_graphs = .{};
    dr.ctx_graphs = .{};
    dr.pair = null;
    defer dr.ctx_graphs.deinit();

    var w: @import("cuda_weights.zig").Weights = undefined;
    w.nvfp4 = null;
    w.config.layers = 1;
    w.config.kv_heads = 2;
    w.config.head_dim = 128;
    var stream_bufs: [1]cuda.DeviceBuffer = .{.{ .d = &d, .ptr = 0, .len = 0 }};
    var kv: @import("cuda_kv.zig").KvCache = undefined;
    kv.stream_bufs = &stream_bufs;
    var engine: fwd.Engine = undefined;
    engine.d = &d;
    engine.s = s;
    engine.w = &w;
    engine.kv = &kv;
    engine.drafter = &dr;
    engine.host_pos = &host_pos;
    engine.sc.positions = @intFromPtr(&positions);
    engine.tree_ops = null;
    var mg: backend.MuseGlimmer = .{
        .gpa = t.allocator,
        .d = &d,
        .engine = &engine,
        .free_slots = &.{},
        .slot_logits = &.{},
        .slot_snap_id = &.{},
        .slot_snap_at = &.{},
        .host_logits = &.{},
    };
    defer mg.lanes_map.deinit(t.allocator);
    var stream_obj: lanes.Stream = undefined;
    var verified_rows = [_]u32{ 10, 11, 12, 13, 14, 15 };
    try mg.lanes_map.put(t.allocator, &stream_obj, .{
        .slot = 0,
        .base = 500,
        .len = 506,
        .rows = .fromOwnedSlice(&verified_rows),
        .held_count = 5,
        .last_logits = 0,
        .last_wrote_taps = true,
        .kept_applied = false,
    });
    Recorder.reset();
    const b = mg.backend();
    try b.vtable.draft(b.ptr, &.{.{
        .stream = &stream_obj,
        .rows = &.{ 0, 1, 2, 3 },
        .follow = &.{ 11, 12, 13, 99 },
        .start = 500,
        .position = 505,
        .depth = 0,
    }});
    const lane = mg.lanes_map.getPtr(&stream_obj).?;
    try t.expectEqual(@as(u64, 504), lane.len);
    try t.expectEqual(@as(usize, 0), lane.held_count);
    try t.expect(lane.kept_applied);
    try t.expectEqual(@as(usize, 1), Recorder.fc_calls);
    try t.expectEqual(layers.len, Recorder.kv_calls);
    try t.expectEqual(@as(u32, 4), Recorder.rows[0]);
}
