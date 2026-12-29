//! Record real keep/context-update launches without a CUDA device or checkpoint.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const backend = @import("cuda_backend.zig");
const fwd = @import("cuda_forward.zig");
const df2 = @import("cuda_dflash2.zig");
const t = std.testing;

pub const Recorder = struct {
    var taps: u64 = 0;
    var positions: [5]u64 = @splat(0);
    var slots: [5]u32 = @splat(0);
    pub var rows: [5]u32 = @splat(0);
    pub var fc_calls: usize = 0;
    pub var kv_calls: usize = 0;
    var compact_calls: usize = 0;
    var graph_launches: usize = 0;
    var graph_destroys: usize = 0;
    var fail_launch: bool = false;

    pub fn reset() void {
        taps = 0;
        positions = @splat(0);
        slots = @splat(0);
        rows = @splat(0);
        fc_calls = 0;
        kv_calls = 0;
        compact_calls = 0;
        graph_launches = 0;
        graph_destroys = 0;
        fail_launch = false;
    }

    fn arg(comptime T: type, params: [*]?*anyopaque, i: usize) T {
        return @as(*const T, @ptrCast(@alignCast(params[i].?))).*;
    }

    pub fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const a = params.?;
        switch (@intFromPtr(f.?)) {
            1 => {
                taps = arg(u64, a, 0);
                fc_calls += 1;
            },
            2, 3 => {}, // Q4 K/V projection and RMSNorm need no arithmetic for this address contract.
            4 => {
                positions[kv_calls] = arg(u64, a, 7);
                rows[kv_calls] = arg(u32, a, 8);
                slots[kv_calls] = arg(u32, a, 11);
                kv_calls += 1;
            },
            5 => compact_calls += 1,
            6 => {
                const buf: [*]u16 = @ptrFromInt(arg(u64, a, 0));
                const path = arg(u64, a, 1);
                const kept = arg(u32, a, 2);
                const width = arg(u32, a, 3);
                for (0..kept) |i| {
                    const r: usize = @intCast((path >> @as(u6, @intCast(4 * i))) & 15);
                    for (0..width) |j| buf[i * width + j] = buf[r * width + j];
                }
                compact_calls += 1;
            },
            else => return 1,
        }
        return cuda.abi.success;
    }

    pub fn begin(_: cuda.abi.Stream, _: cuda.abi.CaptureMode) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    pub fn end(_: cuda.abi.Stream, out: *cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return cuda.abi.success;
    }
    pub fn instantiate(out: *cuda.abi.GraphExec, _: cuda.abi.Graph, _: c_ulonglong) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return cuda.abi.success;
    }
    pub fn destroyGraph(_: cuda.abi.Graph) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
    pub fn destroyExec(_: cuda.abi.GraphExec) callconv(.c) cuda.abi.Result {
        graph_destroys += 1;
        return cuda.abi.success;
    }
    pub fn replay(_: cuda.abi.GraphExec, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        graph_launches += 1;
        // 600 = CUDA_ERROR_NOT_READY: fails launchOn without triggering an error log.
        if (fail_launch) return 600;
        return cuda.abi.success;
    }
    pub fn errName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "CUDA_ERROR_INVALID_VALUE";
        return cuda.abi.success;
    }
    pub fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "injected failure";
        return cuda.abi.success;
    }
    pub fn upload(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const bytes: [*]u8 = @ptrFromInt(dst);
        @memcpy(bytes[0..n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        return cuda.abi.success;
    }
    pub fn function(d: *const cuda.Driver, id: usize) cuda.Function {
        return .{ .d = d, .handle = @ptrFromInt(id) };
    }
};

fn checkKept(row_off: u32, tree: bool) !void {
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
    const tap_width = ntaps * hidden;
    var tap_rows: [32 * tap_width]u16 = undefined;
    for (&tap_rows, 0..) |*v, i| v.* = @intCast(i);
    const original_taps = tap_rows;
    var positions: [32]i64 = undefined;
    for (&positions, 0..) |*v, i| v.* = @intCast(1000 + i);
    var host_pos: [32]i64 = undefined;
    var kc: [5]u64 = @splat(0);
    var vc: [5]u64 = @splat(0);
    var layers: [5]std.meta.Elem(@FieldType(df2.Drafter, "layers")) = undefined;
    for (&layers) |*ly| {
        ly.k_proj = .{ .q4 = .{} };
        ly.v_proj = .{ .q4 = .{} };
        ly.q_norm = 0;
        ly.k_norm = 0;
    }
    // Initialize only resources read by the real context-update and tree-compaction paths.
    var dr: df2.Drafter = undefined;
    dr.c = .{ .hidden = hidden, .ntaps = ntaps };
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
    dr.ctx_graphs = .{};
    dr.pair = null;
    defer dr.ctx_graphs.deinit();

    var w: @import("cuda_weights.zig").Weights = undefined;
    w.nvfp4 = null;
    w.config.layers = 1;
    w.config.kv_heads = 2;
    w.config.head_dim = 128;
    var stream_bufs: [2]cuda.DeviceBuffer = undefined;
    for (&stream_bufs) |*buf| buf.ptr = 0;
    var kv: @import("cuda_kv.zig").KvCache = undefined;
    kv.stream_bufs = &stream_bufs;
    var engine: fwd.Engine = undefined;
    engine.d = &d;
    engine.s = s;
    engine.w = &w;
    engine.kv = &kv;
    engine.drafter = &dr;
    engine.nv.tp = null;
    engine.host_pos = &host_pos;
    engine.sc.positions = @intFromPtr(&positions);
    engine.sc.kv_layers = 0;
    engine.sc.kv_layers = 0;
    engine.tree_ops = .{ .rope_kv_write_tree = undefined, .kv_compact_path = Recorder.function(&d, 5) };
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
    var first: lanes.Stream = undefined;
    var second: lanes.Stream = undefined;
    var verified_rows: [32]u32 = @splat(1);
    const path: []const u32 = if (tree) &.{ 0, 2, 4 } else &.{ 0, 1, 2 };
    const b = mg.backend();
    // Seed the per-lane state produced by verify, including a preceding stream's packed rows.
    if (!tree and row_off > 0) {
        try mg.lanes_map.put(t.allocator, &first, .{
            .slot = 0,
            .rows = .fromOwnedSlice(verified_rows[0..row_off]),
            .last_logits = 0,
            .last_wrote_taps = true,
            .kept_applied = false,
        });
        Recorder.reset();
        try b.vtable.keep(b.ptr, &.{.{
            .stream = &first,
            .pending = 1,
            .held = 0,
            .tokens = verified_rows[1..row_off],
            .parents = null,
            .positions = &.{},
        }}, &.{&.{0}});
    }
    try mg.lanes_map.put(t.allocator, &second, .{
        .slot = 1,
        .base = 100,
        .rows = .fromOwnedSlice(verified_rows[0..5]),
        .last_logits = 0,
        .last_was_tree = tree,
        .last_row_off = row_off,
        .last_wrote_taps = true,
        .kept_applied = false,
    });
    const windows = [_]lanes.backend.Window{.{
        .stream = &second,
        .pending = 1,
        .held = 0,
        .tokens = verified_rows[1..5],
        .parents = if (tree) &.{ -1, 0, 0, 1, 2 } else null,
        .positions = &.{},
    }};
    Recorder.reset();
    try b.vtable.keep(b.ptr, &windows, &.{path});
    const off: u64 = row_off;
    try t.expectEqual(@as(usize, 1), Recorder.fc_calls);
    try t.expectEqual(off * tap_width * @sizeOf(u16), Recorder.taps - dr.taps_buf);
    try t.expectEqual(layers.len, Recorder.kv_calls);
    for (0..layers.len) |i| {
        try t.expectEqual(off * @sizeOf(i64), Recorder.positions[i] - engine.sc.positions);
        try t.expectEqual(@as(u32, 1), Recorder.slots[i]);
        try t.expectEqual(@as(u32, 3), Recorder.rows[i]);
    }
    try t.expectEqual(@as(usize, @intFromBool(off == 0)), Recorder.graph_launches);
    try t.expectEqual(@as(usize, if (tree) 2 else 0), Recorder.compact_calls);
    if (tree) {
        try t.expectEqualSlices(i64, &.{ 100, 101, 102 }, positions[row_off..][0..path.len]);
        for (positions[0..row_off], 1000..) |p, was| try t.expectEqual(@as(i64, @intCast(was)), p);
        try t.expectEqualSlices(u16, original_taps[0 .. row_off * tap_width], tap_rows[0 .. row_off * tap_width]);
        for (path, 0..) |row, i| {
            try t.expectEqualSlices(u16, original_taps[(row_off + row) * tap_width ..][0..tap_width], tap_rows[(row_off + i) * tap_width ..][0..tap_width]);
        }
    } else try t.expectEqualSlices(u16, &original_taps, &tap_rows);
    try t.expectEqual(@as(u64, 103), mg.lanes_map.getPtr(&second).?.len);
    try b.vtable.keep(b.ptr, &windows, &.{path});
    try t.expectEqual(layers.len, Recorder.kv_calls);
}

test "CUDA kept context uses row zero" {
    try checkKept(0, false);
}
test "CUDA kept context offsets the second stream by five rows once" {
    try checkKept(5, false);
}
test "CUDA kept context offsets the second stream by seventeen rows once" {
    try checkKept(17, false);
}
test "CUDA kept tree context aligns compacted taps and positions at its window's first row" {
    for ([_]u32{ 0, 5, 17 }) |row_off| try checkKept(row_off, true);
}

test "CUDA multi-stream DFlash-2 context graph cache avoids thrashing and promotes steady offsets" {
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
    var tap_rows: [32 * ntaps * hidden]u16 = @splat(0);
    var positions: [32]i64 = undefined;
    for (&positions, 0..) |*v, i| v.* = @intCast(100 + i);
    var kc: [5]u64 = @splat(0);
    var vc: [5]u64 = @splat(0);
    var layers: [5]std.meta.Elem(@FieldType(df2.Drafter, "layers")) = undefined;
    for (&layers) |*ly| {
        ly.k_proj = .{ .q4 = .{} };
        ly.v_proj = .{ .q4 = .{} };
        ly.q_norm = 0;
        ly.k_norm = 0;
    }

    var dr: df2.Drafter = undefined;
    dr.c = .{ .hidden = hidden, .ntaps = ntaps };
    dr.base_ops = &ops;
    dr.q4_ops = &q4;
    dr.df_ops.qk_norm_rope_kv = Recorder.function(&d, 4);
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
    dr.ctx_graphs = .{};
    defer dr.ctx_graphs.deinit();

    const pos_ptr = @intFromPtr(&positions);
    // Alternating slots 0 and 1 at row_off=0 capture once each, then replay without thrashing.
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 0, 0, 3, pos_ptr);
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 1, 0, 3, pos_ptr);
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 0, 0, 3, pos_ptr);
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 1, 0, 3, pos_ptr);
    try t.expectEqual(@as(u64, 2), dr.ctx_graphs.captures);
    try t.expectEqual(@as(u64, 2), dr.ctx_graphs.replays);

    // Steady multi-stream offset (row_off=16): 1st call runs eager, 2nd promotes, 3rd replays.
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 1, 16, 4, pos_ptr);
    try t.expectEqual(@as(u64, 2), dr.ctx_graphs.captures);
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 1, 16, 4, pos_ptr);
    try t.expectEqual(@as(u64, 3), dr.ctx_graphs.captures);
    Recorder.reset();
    try dr.encodeContextUpdateAt(s, 1, 16, 4, pos_ptr);
    try t.expectEqual(@as(u64, 3), dr.ctx_graphs.captures);
    try t.expectEqual(@as(u64, 3), dr.ctx_graphs.replays);
}

test "DraftGraphCache holds distinct multi-stream slots and evicts LRU cleanly" {
    var d: cuda.Driver = undefined;
    d.func_name = null;
    d.api.cuGraphExecDestroy = Recorder.destroyExec;
    var cache: df2.DraftGraphCache = .{};
    defer cache.deinit();

    // Fill 4 concurrent stream slots; all 4 must hit without eviction.
    for (0..4) |i| {
        const key: df2.DraftGraphKey = .{ .slot = @intCast(i), .verify_ids = 0, .verify_pos = 0, .use_tree = false };
        cache.tick += 1;
        const v = cache.allocVictim();
        v.* = .{ .valid = true, .key = key, .exec = .{ .d = &d, .handle = @ptrFromInt(i + 1) }, .used = cache.tick };
        cache.captures += 1;
    }
    for (0..4) |i| {
        const key: df2.DraftGraphKey = .{ .slot = @intCast(i), .verify_ids = 0, .verify_pos = 0, .use_tree = false };
        try t.expect(cache.find(key) != null);
    }
    // Distinct use_tree mode for same slot is keyed separately.
    try t.expect(cache.find(.{ .slot = 0, .verify_ids = 0, .verify_pos = 0, .use_tree = true }) == null);

    // Fill remaining entries to capacity, then verify LRU eviction replaces slot 0 (oldest).
    for (4..df2.max_draft_graphs) |i| {
        const key: df2.DraftGraphKey = .{ .slot = @intCast(i), .verify_ids = 0, .verify_pos = 0, .use_tree = false };
        cache.tick += 1;
        const v = cache.allocVictim();
        v.* = .{ .valid = true, .key = key, .exec = .{ .d = &d, .handle = @ptrFromInt(i + 1) }, .used = cache.tick };
    }
    const extra_key: df2.DraftGraphKey = .{ .slot = 99, .verify_ids = 0, .verify_pos = 0, .use_tree = false };
    cache.tick += 1;
    const victim = cache.allocVictim();
    victim.* = .{ .valid = true, .key = extra_key, .exec = .{ .d = &d, .handle = @ptrFromInt(100) }, .used = cache.tick };
    try t.expect(cache.find(.{ .slot = 0, .verify_ids = 0, .verify_pos = 0, .use_tree = false }) == null);
    try t.expect(cache.find(extra_key) != null);
}

test "CtxGraphCache does not double-destroy when cuGraphLaunch fails after capture" {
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
    const s: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };

    var ops: @import("cuda_kernels.zig").Ops = undefined;
    ops.rmsnorm = Recorder.function(&d, 3);
    var q4: @import("cuda_q4_kernels.zig").Q4Ops = undefined;
    q4.gemm_mma_bn64 = Recorder.function(&d, 1);
    q4.qkvg_mma = Recorder.function(&d, 2);
    const hidden = 256;
    const ntaps = 3;
    var tap_rows: [16 * ntaps * hidden]u16 = @splat(0);
    var positions: [16]i64 = @splat(100);
    var kc: [5]u64 = @splat(0);
    var vc: [5]u64 = @splat(0);
    var layers: [5]std.meta.Elem(@FieldType(df2.Drafter, "layers")) = undefined;
    for (&layers) |*ly| {
        ly.k_proj = .{ .q4 = .{} };
        ly.v_proj = .{ .q4 = .{} };
        ly.q_norm = 0;
        ly.k_norm = 0;
    }

    var dr: df2.Drafter = undefined;
    dr.c = .{ .hidden = hidden, .ntaps = ntaps };
    dr.base_ops = &ops;
    dr.q4_ops = &q4;
    dr.df_ops.qk_norm_rope_kv = Recorder.function(&d, 4);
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
    dr.ctx_graphs = .{};

    Recorder.reset();
    Recorder.fail_launch = true;
    try t.expectError(error.NotReady, dr.encodeContextUpdateAt(s, 0, 0, 2, @intFromPtr(&positions)));
    // Ownership was already transferred to the cache entry, so launch failure must not destroy it yet.
    try t.expectEqual(@as(usize, 0), Recorder.graph_destroys);
    try t.expectEqual(@as(u64, 1), dr.ctx_graphs.captures);
    dr.ctx_graphs.deinit();
    // Exactly one destroy on deinit (no double-destroy).
    try t.expectEqual(@as(usize, 1), Recorder.graph_destroys);
}

const Loaded = struct { q4: bool = false, exl3: bool = false, drafter: bool = true, logit_rows: usize = 128 };

fn factsOf(x: Loaded) lanes.Model {
    var d: cuda.Driver = undefined;
    var w: @import("cuda_weights.zig").Weights = undefined;
    w.q4 = if (x.q4) @as(@import("cuda_q4.zig").Q4Weights, undefined) else null;
    w.nvfp4 = null;
    w.exl3 = if (x.exl3) @as(@import("cuda_exl3.zig").Exl3Weights, undefined) else null;
    var kv: @import("cuda_kv.zig").KvCache = undefined;
    kv.streams = 8;
    var dr: df2.Drafter = undefined;
    dr.c = .{ .block_size = 16 };
    var engine: fwd.Engine = undefined;
    engine.w = &w;
    engine.kv = &kv;
    engine.max_logit_rows = x.logit_rows;
    engine.drafter = if (x.drafter) &dr else null;
    const mg: backend.MuseGlimmer = .{
        .gpa = t.allocator,
        .d = &d,
        .engine = &engine,
        .free_slots = &.{},
        .slot_logits = &.{},
        .slot_snap_id = &.{},
        .slot_snap_at = &.{},
        .host_logits = &.{},
    };
    return mg.facts();
}

test "MuseGlimmer.facts enables multi-stream chain safety and suffix-first copy cascade" {
    const m = factsOf(.{});
    try t.expect(m.copy_drafts);
    try t.expect(m.root_copies);
    try t.expect(m.copy_first);
    try t.expect(m.shared_copy_ramp);
    try t.expect(!m.shared_trees);
    try t.expect(m.draft_streams);
    try t.expectEqual(@as(u32, 64), m.first_copy_rows);
    try t.expectEqual(@as(u32, 128), m.exact_width);
    try t.expectEqual(@as(u32, 8), m.max_streams);
}

test "MuseGlimmer.facts gives long-held patterns 64 rows on Q4 with a drafter and room for them, else none" {
    var cfg = try lanes.Config.init(t.allocator, factsOf(.{ .q4 = true }), 128, 127);
    defer cfg.deinit(t.allocator);
    try t.expectEqual(@as(u32, 64), cfg.pattern_rows);
    try t.expect(cfg.family_mtp and cfg.root_copies);
    for ([_]Loaded{ .{}, .{ .exl3 = true }, .{ .q4 = true, .drafter = false }, .{ .q4 = true, .logit_rows = 63 } }) |x| {
        try t.expectEqual(@as(u32, 0), factsOf(x).pattern_rows);
    }
}

test "MuseGlimmer.facts prices BF16, Q4 and EXL3 windows from the original table" {
    const table = &@import("cuda_tree.zig").df_window_costs;
    for ([_]Loaded{ .{}, .{ .q4 = true }, .{ .exl3 = true }, .{ .logit_rows = 16 } }) |x| {
        const got = factsOf(x).window_costs;
        try t.expectEqual(@as([*]const lanes.config.Cost, table), got.ptr);
        try t.expectEqual(if (x.exl3 or x.logit_rows == 16) 16 else table.len, got.len);
    }
}

/// Expected tokens a ms after `held` landings: k more land with chance (held + 1) / (held + 1 + k).
fn patternRate(held: usize, rows: usize) f64 {
    var expected: f64 = 0;
    const seen: f64 = @floatFromInt(held + 1);
    for (0..rows) |k| expected += seen / (seen + @as(f64, @floatFromInt(k)));
    for (@import("cuda_tree.zig").df_window_costs) |c| if (c.width == rows) return expected / c.ms;
    unreachable;
}

test "muse_glimmer window costs: 64 pattern rows beat 16 after two windows held, not after one, and 32 never do" {
    const tail = lanes.tail_pattern;
    const hold = tail.proven_windows * backend.pattern_rows;
    for (1..tail.max_period + 1) |stride| {
        // a pattern's first stride sets it, so only the tokens after it are landings
        try t.expect(patternRate(hold - stride, 64) > patternRate(hold - stride, 16));
        try t.expect(patternRate(backend.pattern_rows - stride, 64) < patternRate(backend.pattern_rows - stride, 16));
    }
    for ([_]usize{ 16, 128, 1024, 1 << 20 }) |held| try t.expect(patternRate(held, 32) < patternRate(held, 16));
}
