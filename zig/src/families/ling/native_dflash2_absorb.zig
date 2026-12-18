//! Projection helpers, tap absorption, and KV snapshot hooks for Ling's native DFlash2 drafter.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("native_dflash2_config.zig");
const snapshot = @import("native_snapshot.zig");
const kernels = @import("native_kernels.zig");
const dt = @import("native_dflash2_types.zig");
const df = @import("native_dflash2.zig");

const dr = lanes.drafter;
const Drafter = df.Drafter;
const cast = df.cast;
const laneBytes = Drafter.laneBytes;
const absorb_rows = dt.absorb_rows;
const max_batch = dt.max_batch;
const default_snap_rows = dt.default_snap_rows;
const coupled_top_p_slack = dt.coupled_top_p_slack;
const default_gumbel_alpha = dt.default_gumbel_alpha;
const q8_head_chunks = dt.q8_head_chunks;
const nax_head_chunks = dt.nax_head_chunks;
const max_head_chunks = dt.max_head_chunks;
const df_names = dt.df_names;
const DfKernel = dt.DfKernel;
const q_names = dt.q_names;
const QKernel = dt.QKernel;
const scratch_fields = dt.scratch_fields;
const QuantArgs = dt.QuantArgs;
const QArgs = dt.QArgs;
const HeadTopkArgs = dt.HeadTopkArgs;
const NormArgs = dt.NormArgs;
const ConvNormArgs = dt.ConvNormArgs;
const PrepArgs = dt.PrepArgs;
const ConvArgs = dt.ConvArgs;
const AttnArgs = dt.AttnArgs;
const TopkP2Args = dt.TopkP2Args;
const WalkArgs = dt.WalkArgs;
const default_prior = dt.default_prior;
const QMat = dt.QMat;
const Conv = dt.Conv;
const LayerW = dt.LayerW;
const NaxPipes = dt.NaxPipes;
const ShardReader = dt.ShardReader;
const Lane = dt.Lane;
const BufRef = dt.BufRef;
const configuredSnapRows = dt.configuredSnapRows;
const configuredGumbelAlpha = dt.configuredGumbelAlpha;
const bf16ToF32 = dt.bf16ToF32;
const BatchJob = dt.BatchJob;

pub fn tapsFn(ptr: *anyopaque) []const u32 {
    return cast(ptr).c.tapIds();
}
pub fn factsFn(ptr: *anyopaque) dr.Facts {
    const d = cast(ptr);
    return .{
        .depth = d.c.depth(),
        .step_ms = d.step_ms,
        .prior = default_prior[0..d.c.depth()],
        .fixed_block = true,
        .batched = d.batch_cap > 1,
        .plain_guard = false,
        .chances = true,
        .confidence_floor = d.confidence_floor,
        .slack = d.c.depth(),
        .copy_first = true,
        .prompt_reach = d.c.window + d.c.block - 1,
        .prefill_warm_last_row = true,
        .window_costs = d.window_costs[0..d.window_costs_len],
        .stream_bytes = laneBytes(&d.c),
    };
}

pub fn laneOf(d: *Drafter, s: *lanes.Stream) !struct { lane: *Lane, slot: u32 } {
    const slot = try d.m.find(s);
    return .{ .lane = &d.lanes[slot], .slot = slot };
}

pub fn openFn(ptr: *anyopaque, s: *lanes.Stream) !void {
    const x = try cast(ptr).laneOf(s);
    if (x.lane.restored_for == s and x.lane.owner == s) {
        x.lane.restored_for = null;
        x.lane.held_len = 0;
        x.lane.sampled = false;
        return;
    }
    x.lane.from = 0;
    x.lane.end = 0;
    x.lane.held_len = 0;
    x.lane.sampled = false;
    x.lane.owner = s;
    x.lane.restored_for = null;
}

pub fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
    const d = cast(ptr);
    for (d.lanes[0..d.lanes_made]) |*l| {
        if (l.owner == s) l.owner = null;
        if (l.restored_for == s) l.restored_for = null;
    }
}

pub fn heldFn(ptr: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) !void {
    const d = cast(ptr);
    for (streams, out) |s, o| {
        const x = try d.laneOf(s);
        if (o.len > x.lane.held_len) return error.LingFewerDrafts;
        @memcpy(o, x.lane.held[0..o.len]);
    }
}

pub fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) !bool {
    const d = cast(ptr);
    const x = try d.laneOf(s);
    if (x.lane.held_len == 0 or out.len > x.lane.held_len or (x.lane.sampled and !(x.lane.probs[0] > 0.0))) return false;
    var reach: f64 = 1.0;
    for (out, x.lane.probs[0..out.len]) |*o, p| {
        reach *= @as(f64, p);
        o.* = reach;
    }
    return true;
}

pub fn dispatch(enc: mtl.ComputeEncoder, p: mtl.Pipeline, bufs: []const ?mtl.Buffer, args_idx: usize, args: anytype, grid: [3]usize, tg: [3]usize, barrier: bool) void {
    enc.setPipeline(p);
    for (bufs, 0..) |mb, i| if (mb) |b| enc.setBuffer(b, 0, i);
    enc.setBytes(std.mem.asBytes(&args), args_idx);
    enc.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
    if (barrier) enc.barrier();
}

pub fn dispatchOff(enc: mtl.ComputeEncoder, p: mtl.Pipeline, bufs: []const ?BufRef, args_idx: usize, args: anytype, grid: [3]usize, tg: [3]usize, barrier: bool) void {
    enc.setPipeline(p);
    for (bufs, 0..) |mb, i| if (mb) |b| enc.setBuffer(b.buf, b.off, i);
    enc.setBytes(std.mem.asBytes(&args), args_idx);
    enc.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(tg[0], tg[1], tg[2]));
    if (barrier) enc.barrier();
}

pub fn projectQ8(
    d: *const Drafter,
    enc: mtl.ComputeEncoder,
    mat: QMat,
    n: u32,
    k: u32,
    x: mtl.Buffer,
    x_off: usize,
    y: mtl.Buffer,
    y_off: usize,
    rows: usize,
    ldy: usize,
    col_off: usize,
    barrier: bool,
) void {
    if (mat.is_q4) {
        d.m.k.q4g64Proj(enc, .{ .buf = x, .off = x_off }, .{ .buf = mat.wq }, .{ .buf = mat.sc }, .{ .buf = y, .off = y_off }, .{
            .rows = @intCast(rows),
            .n = n,
            .k = k,
            .ldx = k,
            .ldy = @intCast(ldy),
            .col_off = @intCast(col_off),
        });
        if (barrier) enc.barrier();
        return;
    }
    const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = @intCast(ldy), .col_off = @intCast(col_off), .pad0 = 0 };
    const use_ks = n <= 512;
    const p = if (use_ks)
        (if (rows == 1) d.qPipe(.q8_ks_r1) else if (rows <= 4) d.qPipe(.q8_ks_r4) else d.qPipe(.q8_ks_r8))
    else
        (if (rows == 1) d.qPipe(.q8_r1) else if (rows <= 4) d.qPipe(.q8_r4) else d.qPipe(.q8_r8));
    enc.setPipeline(p);
    enc.setBuffer(x, x_off, 0);
    enc.setBuffer(mat.wq, 0, 1);
    enc.setBuffer(mat.sc, 0, 2);
    enc.setBuffer(y, y_off, 3);
    enc.setBytes(std.mem.asBytes(&args), 4);
    if (use_ks) {
        enc.dispatchGroups(mtl.Size.of(n, 1, 1), mtl.Size.of(128, 1, 1));
    } else if (rows == 1) {
        enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
    } else {
        enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
    }
    if (barrier) enc.barrier();
}

pub fn guSiluQ8(d: *const Drafter, enc: mtl.ComputeEncoder, gate: QMat, up_mat: QMat, n: u32, k: u32, x: mtl.Buffer, act: mtl.Buffer, rows: usize, barrier: bool) void {
    if (gate.is_q4 and up_mat.is_q4) {
        d.m.k.q4g64GuSwiglu(enc, .{ .buf = x }, .{ .buf = gate.wq }, .{ .buf = gate.sc }, .{ .buf = up_mat.wq }, .{ .buf = up_mat.sc }, .{ .buf = act }, .{
            .rows = @intCast(rows),
            .n = n,
            .k = k,
            .ldx = k,
            .ldy = n,
            .col_off = 0,
            .limit = 0.0,
        });
        if (barrier) enc.barrier();
        return;
    }
    const args: QArgs = .{ .rows = @intCast(rows), .n = n, .k = k, .ldy = n, .col_off = 0, .pad0 = 0 };
    enc.setPipeline(d.qPipe(.q8_gu_silu_r8));
    enc.setBuffer(x, 0, 0);
    enc.setBuffer(gate.wq, 0, 1);
    enc.setBuffer(gate.sc, 0, 2);
    enc.setBuffer(up_mat.wq, 0, 3);
    enc.setBuffer(up_mat.sc, 0, 4);
    enc.setBuffer(act, 0, 5);
    enc.setBytes(std.mem.asBytes(&args), 6);
    enc.dispatchGroups(mtl.Size.of((@as(usize, n) + 1) / 2, 1, 1), mtl.Size.of(64, 1, 1));
    if (barrier) enc.barrier();
}

pub fn bf16ToF16(d: *const Drafter, enc: mtl.ComputeEncoder, src: mtl.Buffer, src_off: usize, dst: mtl.Buffer, dst_off: usize, count_elems: usize, barrier: bool) void {
    const count4: u32 = @intCast(count_elems >> 2);
    enc.setPipeline(d.nax.?.bf16_to_f16);
    enc.setBuffer(src, src_off, 0);
    enc.setBuffer(dst, dst_off, 1);
    enc.setBytes(std.mem.asBytes(&count4), 2);
    enc.dispatchGroups(mtl.Size.of((@as(usize, count4) + 255) / 256, 1, 1), mtl.Size.of(256, 1, 1));
    if (barrier) enc.barrier();
}

pub fn headTopkQ(d: *const Drafter, enc: mtl.ComputeEncoder, n: u32, k: u32, x: mtl.Buffer, x_off: usize, xh: mtl.Buffer, xh_off: usize, vout: mtl.Buffer, vout_off: usize, iout: mtl.Buffer, iout_off: usize, rows: u32, chunks: u32, top: u32, barrier: bool) void {
    const args: HeadTopkArgs = .{ .rows = rows, .n = n, .k = k, .chunks = chunks, .top = top, .pad0 = 0 };
    if (d.head.whi) |whi| if (d.nax) |nax| {
        enc.setPipeline(nax.head_topk);
        enc.setBuffer(xh, xh_off, 0);
        enc.setBuffer(d.head.wq, 0, 1);
        enc.setBuffer(whi, 0, 2);
        enc.setBuffer(d.head.sc, 0, 3);
        enc.setBuffer(vout, vout_off, 4);
        enc.setBuffer(iout, iout_off, 5);
        enc.setBytes(std.mem.asBytes(&args), 6);
        enc.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(128, 1, 1));
        if (barrier) enc.barrier();
        return;
    };
    enc.setPipeline(d.qPipe(.q8_head_topk));
    enc.setBuffer(x, x_off, 0);
    enc.setBuffer(d.head.wq, 0, 1);
    enc.setBuffer(d.head.sc, 0, 2);
    enc.setBuffer(vout, vout_off, 3);
    enc.setBuffer(iout, iout_off, 4);
    enc.setBytes(std.mem.asBytes(&args), 5);
    enc.dispatchGroups(mtl.Size.of(chunks, 1, 1), mtl.Size.of(256, 1, 1));
    if (barrier) enc.barrier();
}

pub fn encodeAbsorbChunk(d: *Drafter, enc: mtl.ComputeEncoder, lane: *const Lane, src: mtl.Buffer, src_off: usize, p0: u64, rows: usize) void {
    const c = &d.c;
    const kvw = c.kvWidth();
    const layer_kv_bytes: usize = absorb_rows * 2 * @as(usize, kvw) * 2;
    d.projectQ8(enc, d.fc, c.hidden, c.tapWidth(), src, src_off, d.buf("fcx"), 0, rows, c.hidden, 0, true);
    const na: NormArgs = .{ .rows = @intCast(rows), .width = c.hidden, .eps = c.eps, .add = 0 };
    dispatch(enc, d.dfPipe(.norm16), &.{ d.buf("fcx"), d.hidden_norm, null, d.buf("hctx") }, 2, na, .{ rows, 1, 1 }, .{ 256, 1, 1 }, true);
    for (0..c.layers) |i| {
        const Lyr = &d.layers[i];
        const kv_off = i * layer_kv_bytes;
        d.projectQ8(enc, Lyr.k, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, 0, false);
        d.projectQ8(enc, Lyr.v, kvw, c.hidden, d.buf("hctx"), 0, d.buf("kv"), kv_off, rows, 2 * kvw, kvw, false);
    }
    enc.barrier();
    for (0..c.layers) |i| {
        const Lyr = &d.layers[i];
        const pa: PrepArgs = .{ .rows = @intCast(rows), .heads = 0, .kv_heads = c.kv_heads, .pos0 = @intCast(p0), .stride = 2 * kvw, .q_off = 0, .k_off = 0, .v_off = kvw, .ring = c.ring(), .eps = c.eps };
        enc.setPipeline(d.dfPipe(.prep));
        enc.setBuffer(d.buf("kv"), i * layer_kv_bytes, 0);
        enc.setBuffer(Lyr.q_norm, 0, 1);
        enc.setBuffer(Lyr.k_norm, 0, 2);
        enc.setBuffer(d.inv_freq, 0, 3);
        enc.setBytes(std.mem.asBytes(&pa), 4);
        enc.setBuffer(d.buf("q"), 0, 5);
        enc.setBuffer(lane.k[i], 0, 6);
        enc.setBuffer(lane.v[i], 0, 7);
        enc.dispatchGroups(mtl.Size.of(c.kv_heads, rows, 1), mtl.Size.of(32, 1, 1));
    }
    enc.barrier();
}

pub fn encodeAbsorbItem(d: *Drafter, cb: mtl.CommandBuffer, enc_ptr: *?mtl.ComputeEncoder, it: dr.Absorb) !void {
    if (!it.stream.drafts) return;
    if (it.rows != null) return error.LingTreeUnsupported;
    const c = &d.c;
    const x = try d.laneOf(it.stream);
    const n: usize = it.features.rows;
    if (n == 0) return;
    if (it.start > x.lane.end or x.lane.end == 0) x.lane.from = it.start;
    const end = it.start + n;
    const span: u64 = @as(u64, c.window) + c.block;
    const keep_from = if (it.prompt) @max(it.start, it.stream.prompt_len -| span) else it.start;
    if (keep_from > it.start) x.lane.from = @max(x.lane.from, keep_from);
    if (keep_from >= end) return;
    // Idempotent: if snapSave already absorbed a trailing suffix in [keep_from, end), fill only the prefix.
    if (it.prompt and x.lane.end > x.lane.from and keep_from < x.lane.from and x.lane.from <= end and x.lane.end <= end) {
        try d.encodeAbsorbRange(cb, enc_ptr, x.slot, x.lane, keep_from, x.lane.from);
        x.lane.from = keep_from;
    }
    var at: u64 = keep_from;
    if (it.prompt and x.lane.end > x.lane.from and x.lane.from <= keep_from and x.lane.end > keep_from and x.lane.end <= end) {
        at = x.lane.end;
    }
    if (at < end) try d.encodeAbsorbRange(cb, enc_ptr, x.slot, x.lane, at, end);
    x.lane.end = end;
    x.lane.held_len = 0;
    x.lane.sampled = false;
}

pub fn encodeAbsorbRange(d: *Drafter, cb: mtl.CommandBuffer, enc_ptr: *?mtl.ComputeEncoder, slot: u32, lane: *const Lane, start_pos: u64, end_pos: u64) !void {
    const c = &d.c;
    const row_bytes: usize = @as(usize, c.tapWidth()) * 2;
    const ring: usize = d.m.tap_ring_rows;
    const taps_buf = d.m.slots[slot].taps orelse return error.LingFeatureRows;
    var at: u64 = start_pos;
    while (at < end_pos) {
        const r0 = try d.m.tapRow(slot, at);
        // Split across the ring wrap so we never mix an untracked blit encoder with compute on Metal 3.
        const take: usize = @intCast(@min(@min(absorb_rows, end_pos - at), ring - r0));
        _ = try d.m.tapRow(slot, at + take - 1);
        if (enc_ptr.* == null) enc_ptr.* = cb.compute(.concurrent);
        d.encodeAbsorbChunk(enc_ptr.*.?, lane, taps_buf, r0 * row_bytes, at, take);
        at += take;
    }
}

pub fn snapBoundFn(ptr: *anyopaque, at: u32) u64 {
    const d = cast(ptr);
    const keep: u64 = @min(at, d.snap_rows);
    return @as(u64, d.c.layers) * 2 * keep * d.c.kvWidth() * 2;
}

pub fn snapSaveFn(ptr: *anyopaque, slot: u32, at: u32) !?snapshot.DraftKvSnap {
    const d = cast(ptr);
    if (at == 0 or d.snap_rows == 0 or slot >= d.lanes_made) return null;
    const c = &d.c;
    const lane = &d.lanes[slot];
    const cur_stream = d.m.slots[slot].stream orelse return null;
    if (!cur_stream.drafts) return null;
    // step() triggers snapSave before Drafted.prefillStep calls openFn on a fresh stream.
    if (lane.owner != cur_stream) {
        lane.from = 0;
        lane.end = 0;
        lane.held_len = 0;
        lane.sampled = false;
        lane.owner = cur_stream;
        lane.restored_for = cur_stream;
    }
    const at_u64: u64 = at;
    const want_from: u64 = at_u64 -| d.snap_rows;
    var abs_from: u64 = want_from;
    if (lane.end > lane.from and lane.end <= at_u64 and lane.end > want_from) {
        abs_from = lane.end;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    if (abs_from < at_u64) {
        const sl = &d.m.slots[slot];
        if (sl.taps_end < at_u64 or sl.taps_start >= at_u64) return null;
        const avail_from = @max(abs_from, sl.taps_start);
        if (avail_from > lane.end or lane.end == lane.from) lane.from = avail_from;
        const cb = d.m.queue.commandBuffer();
        var enc: ?mtl.ComputeEncoder = null;
        errdefer if (enc) |e| e.end();
        try d.encodeAbsorbRange(cb, &enc, slot, lane, avail_from, at_u64);
        if (enc) |e| {
            e.end();
            enc = null;
        }
        try d.commitAndWait(cb);
        lane.end = at_u64;
    }
    const save_from = @max(want_from, lane.from);
    if (lane.end != at_u64 or lane.end <= save_from) return null;
    const keep: usize = @intCast(lane.end - save_from);
    const kvw: usize = c.kvWidth();
    const row_bytes: usize = kvw * 2;
    const ring: usize = c.ring();
    const data_len: usize = @as(usize, c.layers) * 2 * keep * row_bytes;
    const out_buf = try d.m.device.buffer(@max(data_len, 16), mtl.ResourceOptions.private);
    errdefer out_buf.deinit();
    const r0: usize = @intCast(save_from % ring);
    const first: usize = @min(keep, ring - r0);
    const cb = d.m.queue.commandBuffer();
    const bl = cb.blit();
    var dst_off: usize = 0;
    for (0..c.layers) |i| {
        for ([_]mtl.Buffer{ lane.k[i], lane.v[i] }) |src| {
            bl.copy(src, r0 * row_bytes, out_buf, dst_off, first * row_bytes);
            if (keep > first) bl.copy(src, 0, out_buf, dst_off + first * row_bytes, (keep - first) * row_bytes);
            dst_off += keep * row_bytes;
        }
    }
    bl.end();
    try d.commitAndWait(cb);
    return .{ .buf = out_buf, .data_len = data_len, .from = save_from, .end = at_u64, .layers = c.layers, .kvw = c.kvWidth() };
}

pub fn snapRestoreFn(ptr: *anyopaque, slot: u32, stream: *lanes.Stream, dk: snapshot.DraftKvSnap) !void {
    const d = cast(ptr);
    const c = &d.c;
    if (slot >= d.lanes_made or dk.layers != c.layers or dk.kvw != c.kvWidth() or dk.end < dk.from) {
        return error.LingSnapshotShape;
    }
    const lane = &d.lanes[slot];
    const keep: usize = @intCast(dk.end - dk.from);
    const row_bytes: usize = @as(usize, dk.kvw) * 2;
    if (keep == 0 or @as(usize, c.layers) * 2 * keep * row_bytes != dk.data_len) return error.LingSnapshotShape;
    const ring: usize = c.ring();
    if (keep > ring) return error.LingSnapshotShape;
    const r0: usize = @intCast(dk.from % ring);
    const first: usize = @min(keep, ring - r0);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = d.m.queue.commandBuffer();
    const bl = cb.blit();
    var src_off: usize = 0;
    for (0..c.layers) |i| {
        for ([_]mtl.Buffer{ lane.k[i], lane.v[i] }) |dst| {
            bl.copy(dk.buf, src_off, dst, r0 * row_bytes, first * row_bytes);
            if (keep > first) bl.copy(dk.buf, src_off + first * row_bytes, dst, 0, (keep - first) * row_bytes);
            src_off += keep * row_bytes;
        }
    }
    bl.end();
    try d.commitAndWait(cb);
    lane.from = dk.from;
    lane.end = dk.end;
    lane.held_len = 0;
    lane.sampled = false;
    lane.owner = stream;
    lane.restored_for = stream;
}
