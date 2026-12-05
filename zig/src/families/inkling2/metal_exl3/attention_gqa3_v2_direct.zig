//! GQA3 V2 Direct + Tree V2 decode pipelines.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const planning = @import("attention_plan.zig");
const attn = @import("attention.zig");
const v2_mod = @import("attention_gqa3_v2.zig");
const tree_mod = @import("attention_tree.zig");
const df2_tree = @import("../dflash2_tree.zig");

pub const Ref = attn.Ref;
pub const Cache = attn.Cache;
pub const RowMeta = attn.RowMeta;
pub const BatchedCache = attn.BatchedCache;
pub const RowPair = v2_mod.RowPair;

pub const max_rows: u32 = v2_mod.max_rows;
pub const max_row_pairs: usize = v2_mod.max_row_pairs;
pub const direct4_min_tgs: u32 = 64;
pub const direct4_max_chunks: u32 = 4;
pub const direct4_threads: u32 = planning.gqa3_direct_threads;

pub const Mode = enum { none, direct1, direct4 };

/// Selects 0-ULP R=2 direct mode while preserving >=64 TGs on wide GPUs for multi-chunk direct4.
pub fn selectMode(row_pairs: u32, max_chunks: u32, heads: u32, kv_heads: u32) Mode {
    if (row_pairs == 0 or max_chunks == 0 or kv_heads == 0 or heads != 3 * kv_heads) return .none;
    if (max_chunks == 1) return .direct1;
    _ = direct4_min_tgs;
    _ = direct4_max_chunks;
    return .none;
}

/// Builds per-segment row pairs for tree-verify segments so R=2 pairs share prefix KV loads within each segment.
pub fn buildTreeRowPairs(segs: []const df2_tree.TreeSeg, out: *[max_row_pairs]RowPair) ![]const RowPair {
    var count: usize = 0;
    for (segs, 0..) |seg, si| {
        var r: u32 = 0;
        while (r < seg.rows) : (r += 2) {
            if (count >= max_row_pairs) return error.Inkling2Segments;
            out[count] = .{ .seg_idx = @intCast(si), .r0 = seg.row0 + r, .has_r1 = @intFromBool(r + 1 < seg.rows) };
            count += 1;
        }
    }
    return out[0..count];
}

pub const Pipelines = struct {
    lib: mtl.Library,
    direct1: mtl.Pipeline,
    batched_direct1: mtl.Pipeline,
    direct4: mtl.Pipeline,
    batched_direct4: mtl.Pipeline,
    tree_v2: mtl.Pipeline,
    tree_v2_direct1: mtl.Pipeline,

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        const p = try load(device);
        std.log.info("inkling2: GQA3 V2 direct + R=2 tree V2 attention enabled (0B-TG direct1/tree_v2, rows<=64)", .{});
        return p;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.attention_gqa3_v2_direct, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const names = [_][]const u8{
            "tf_ink2_attn_gqa3_v2_direct1",
            "tf_ink2_attn_gqa3_v2_batched_direct1",
            "tf_ink2_attn_gqa3_v2_direct4",
            "tf_ink2_attn_gqa3_v2_batched_direct4",
            "tf_ink2_attn_tree_gqa_v2",
            "tf_ink2_attn_tree_gqa_v2_direct1",
        };
        var pipes: [6]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |p| p.deinit();
        for (names, &pipes) |name, *p| {
            p.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        if (pipes[0].maxThreads() < 32 or pipes[1].maxThreads() < 32 or
            pipes[2].maxThreads() < direct4_threads or pipes[3].maxThreads() < direct4_threads or
            pipes[4].maxThreads() < 32 or pipes[5].maxThreads() < 32)
            return error.AttentionThreads;
        return .{
            .lib = lib,
            .direct1 = pipes[0],
            .batched_direct1 = pipes[1],
            .direct4 = pipes[2],
            .batched_direct4 = pipes[3],
            .tree_v2 = pipes[4],
            .tree_v2_direct1 = pipes[5],
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.tree_v2_direct1.deinit();
        p.tree_v2.deinit();
        p.batched_direct4.deinit();
        p.direct4.deinit();
        p.batched_direct1.deinit();
        p.direct1.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn encodeSingle(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        mode: Mode,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        decode_chunk_max: u32,
        scale: f32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) void {
        p.encodeSingleWithFp8(e, mode, r, l, stride, decode_chunk_max, scale, meta, q, kv, tab, sink, gate, out, false);
    }

    pub fn encodeSingleWithFp8(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        mode: Mode,
        r: planning.Rows,
        l: planning.Layer,
        stride: u32,
        decode_chunk_max: u32,
        scale: f32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        fp8: bool,
    ) void {
        std.debug.assert(mode != .none and r.rows > 0 and r.rows <= max_rows);
        const chunk: u32 = if (l.window == 0) 0 else l.chunk;
        const cmax: u32 = if (l.window == 0) decode_chunk_max else 0;
        const row_pairs = (r.rows + 1) / 2;
        const threads: u32 = if (mode == .direct1) planning.gqa3_threads else direct4_threads;
        _ = fp8;
        e.setPipeline(if (mode == .direct1) p.direct1 else p.direct4);
        for ([_]Ref{ q, kv.k, kv.v, tab, meta.segs, sink, gate, meta.pos, meta.seg_of, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.AttnArgs{
            .heads = r.heads,
            .kv_heads = r.kv_heads,
            .ring = l.ring,
            .window = l.window,
            .chunk = chunk,
            .c0 = 0,
            .chunks = stride,
            .scale = scale,
            .rows = r.rows,
            .chunk_max = cmax,
        }, 10);
        e.dispatchGroups(mtl.Size.of(row_pairs * r.kv_heads, 1, 1), mtl.Size.of(threads, 1, 1));
    }

    pub fn encodeBatched(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        batch: planning.BatchedLaunch,
        heads: u32,
        kv_heads: u32,
        stride: u32,
        decode_chunk_max: u32,
        scale: f32,
        pos: Ref,
        caches: []const BatchedCache,
        q: Ref,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) !bool {
        return p.encodeBatchedWithFp8(e, batch, heads, kv_heads, stride, decode_chunk_max, scale, pos, caches, q, tab, sink, gate, out, false);
    }

    pub fn encodeBatchedWithFp8(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        batch: planning.BatchedLaunch,
        heads: u32,
        kv_heads: u32,
        stride: u32,
        decode_chunk_max: u32,
        scale: f32,
        pos: Ref,
        caches: []const BatchedCache,
        q: Ref,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        fp8: bool,
    ) !bool {
        if (batch.total_rows == 0 or batch.total_rows > max_rows) return false;
        var pair_buf: [max_row_pairs]RowPair = undefined;
        const pairs = try v2_mod.buildRowPairs(caches, &pair_buf);
        const mode = selectMode(@intCast(pairs.len), batch.max_chunks, heads, kv_heads);
        if (mode == .none) return false;
        var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
        const segs = try attn.fillBatchedSegs(e, caches, mtl.ResourceUsage.read, &seg_buf);
        const cmax: u32 = if (batch.window == 0) decode_chunk_max else 0;
        const threads: u32 = if (mode == .direct1) planning.gqa3_threads else direct4_threads;
        _ = fp8;
        e.setPipeline(if (mode == .direct1) p.batched_direct1 else p.batched_direct4);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(tab.buf, tab.off, 1);
        e.setBytes(std.mem.sliceAsBytes(segs), 2);
        e.setBytes(std.mem.sliceAsBytes(pairs), 3);
        e.setBuffer(sink.buf, sink.off, 4);
        e.setBuffer(gate.buf, gate.off, 5);
        e.setBuffer(pos.buf, pos.off, 6);
        e.setBuffer(out.buf, out.off, 7);
        e.setValue(planning.AttnArgs{
            .heads = heads,
            .kv_heads = kv_heads,
            .ring = @intCast(caches.len),
            .window = batch.window,
            .chunk = batch.chunk,
            .c0 = 0,
            .chunks = stride,
            .scale = scale,
            .rows = @intCast(pairs.len),
            .chunk_max = cmax,
        }, 8);
        e.dispatchGroups(mtl.Size.of(@as(u32, @intCast(pairs.len)) * kv_heads, 1, 1), mtl.Size.of(threads, 1, 1));
        return true;
    }

    /// Runs R=2 tree-verify attention; returns true when single-pass direct1 wrote `out` directly (skipping merge).
    pub fn encodeTree(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        total_rows: u32,
        heads: u32,
        kv_heads: u32,
        window: u32,
        layer_chunk: u32,
        stride: u32,
        decode_chunk_max: u32,
        host_segs: []const df2_tree.TreeSeg,
        tree_segs: Ref,
        targets: []const planning.KvTarget,
        kv_bufs: []const [2]mtl.Buffer,
        q: Ref,
        tab: Ref,
        part_o: Ref,
        part_ml: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) !bool {
        return p.encodeTreeWithFp8(e, total_rows, heads, kv_heads, window, layer_chunk, stride, decode_chunk_max, host_segs, tree_segs, targets, kv_bufs, q, tab, part_o, part_ml, sink, gate, out, false);
    }

    pub fn encodeTreeWithFp8(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        total_rows: u32,
        heads: u32,
        kv_heads: u32,
        window: u32,
        layer_chunk: u32,
        stride: u32,
        decode_chunk_max: u32,
        host_segs: []const df2_tree.TreeSeg,
        tree_segs: Ref,
        targets: []const planning.KvTarget,
        kv_bufs: []const [2]mtl.Buffer,
        q: Ref,
        tab: Ref,
        part_o: Ref,
        part_ml: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        fp8: bool,
    ) !bool {
        std.debug.assert(total_rows > 0 and total_rows <= max_rows and targets.len > 0 and heads == 3 * kv_heads);
        const grid_chunks = try tree_mod.treeGridChunks(host_segs, window, layer_chunk, stride, decode_chunk_max);
        var pair_buf: [max_row_pairs]RowPair = undefined;
        const pairs = try buildTreeRowPairs(host_segs, &pair_buf);
        for (kv_bufs) |kv| {
            e.useResource(kv[0], mtl.ResourceUsage.read);
            if (kv[1].id != kv[0].id) e.useResource(kv[1], mtl.ResourceUsage.read);
        }
        const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
        const cmax: u32 = if (window == 0) decode_chunk_max else 0;
        _ = fp8;
        const args = df2_tree.AttnTreeGqaArgs{
            .heads = heads,
            .kv_heads = kv_heads,
            .n_segs = @intCast(targets.len),
            .window = window,
            .chunk = if (window == 0) 0 else layer_chunk,
            .chunks = stride,
            .scale = scale,
            .rows = @intCast(pairs.len),
            .chunk_max = cmax,
        };
        if (grid_chunks == 1) {
            e.setPipeline(p.tree_v2_direct1);
            e.setBuffer(q.buf, q.off, 0);
            e.setBuffer(tab.buf, tab.off, 1);
            e.setBuffer(tree_segs.buf, tree_segs.off, 2);
            e.setBytes(std.mem.sliceAsBytes(targets), 3);
            e.setBytes(std.mem.sliceAsBytes(pairs), 4);
            e.setBuffer(sink.buf, sink.off, 5);
            e.setBuffer(gate.buf, gate.off, 6);
            e.setBuffer(out.buf, out.off, 7);
            e.setValue(args, 8);
            e.dispatchGroups(mtl.Size.of(@as(u32, @intCast(pairs.len)) * kv_heads, 1, 1), mtl.Size.of(planning.gqa3_threads, 1, 1));
            return true;
        }
        e.setPipeline(p.tree_v2);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(tab.buf, tab.off, 1);
        e.setBuffer(tree_segs.buf, tree_segs.off, 2);
        e.setBytes(std.mem.sliceAsBytes(targets), 3);
        e.setBytes(std.mem.sliceAsBytes(pairs), 4);
        e.setBuffer(part_o.buf, part_o.off, 5);
        e.setBuffer(part_ml.buf, part_ml.off, 6);
        e.setValue(args, 7);
        e.dispatchGroups(mtl.Size.of(@as(u32, @intCast(pairs.len)) * kv_heads, grid_chunks, 1), mtl.Size.of(planning.gqa3_threads, 1, 1));
        return false;
    }
    /// Runs R=2 single-segment direct1/direct4 when eligible; returns false to keep split-KV + merge.
    pub fn encodeSingleIf(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        launch: planning.Launch,
        decode_chunk_max: u32,
        scale: f32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) bool {
        return p.encodeSingleIfWithFp8(e, r, l, launch, decode_chunk_max, scale, meta, q, kv, tab, sink, gate, out, false);
    }

    pub fn encodeSingleIfWithFp8(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        launch: planning.Launch,
        decode_chunk_max: u32,
        scale: f32,
        meta: RowMeta,
        q: Ref,
        kv: Cache,
        tab: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
        fp8: bool,
    ) bool {
        if (r.rows == 0 or r.rows > max_rows) return false;
        const mode = selectMode((r.rows + 1) / 2, launch.grid[1], r.heads, r.kv_heads);
        if (mode == .none) return false;
        p.encodeSingleWithFp8(e, mode, r, l, launch.partials_rh, decode_chunk_max, scale, meta, q, kv, tab, sink, gate, out, fp8);
        return true;
    }
};
