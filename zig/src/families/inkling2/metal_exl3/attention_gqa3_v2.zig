//! GQA3 V2 decode attention pipelines: R=2 6-lane-SFU attention, 1-lane-SFU merge/xsum, clamped bfloat4 rel_table.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const planning = @import("attention_plan.zig");
const attn = @import("attention.zig");

pub const Ref = attn.Ref;
pub const Cache = attn.Cache;
pub const RowMeta = attn.RowMeta;
pub const BatchedCache = attn.BatchedCache;
pub const max_rows: u32 = 64;
pub const max_row_pairs: usize = 64;

pub const RowPair = extern struct {
    seg_idx: u32,
    r0: u32,
    has_r1: u32,
    pad: u32 = 0,
};

pub const RelTableV2Args = extern struct {
    heads: u32,
    global: u32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    clamp_pos: u32,
};

comptime {
    if (@sizeOf(RowPair) != 16 or max_row_pairs * @sizeOf(RowPair) > 4096) @compileError("Gqa3V2 RowPair ABI drift");
    if (@sizeOf(RelTableV2Args) != 24) @compileError("Gqa3V2 RelTableV2Args ABI drift");
}

/// Builds per-segment row pairs so a 2-row GQA3 V2 threadgroup never crosses segment boundaries.
pub fn buildRowPairs(caches: []const BatchedCache, out: *[max_row_pairs]RowPair) ![]const RowPair {
    var count: usize = 0;
    for (caches, 0..) |c, si| {
        const seg_n: u32 = @intCast(c.n);
        const seg_r0: u32 = @intCast(c.row0);
        var r: u32 = 0;
        while (r < seg_n) : (r += 2) {
            if (count >= max_row_pairs) return error.Inkling2Segments;
            const has_r1: u32 = @intFromBool(r + 1 < seg_n);
            out[count] = .{ .seg_idx = @intCast(si), .r0 = seg_r0 + r, .has_r1 = has_r1 };
            count += 1;
        }
    }
    return out[0..count];
}

pub const Pipelines = struct {
    lib: mtl.Library,
    rel_table_v2: mtl.Pipeline,
    decode_v2: mtl.Pipeline,
    decode_v2_batched: mtl.Pipeline,
    merge_v2: mtl.Pipeline,

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        const p = try load(device);
        std.log.info("inkling2: GQA3 V2 decode attention enabled (R=2 6-lane-SFU, 1-lane merge, bfloat4 rel_tab, rows<=64)", .{});
        return p;
    }

    pub fn load(device: mtl.Device) !Pipelines {
        var lib = try mtl.Library.fromSource(device, src.attention_gqa3_v2, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const rel_table_v2 = try mtl.Pipeline.init(device, lib, "tf_ink2_rel_table_from_raw_v2", false);
        errdefer rel_table_v2.deinit();
        const decode_v2 = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_gqa3_v2", false);
        errdefer decode_v2.deinit();
        const decode_v2_batched = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_gqa3_v2_batched", false);
        errdefer decode_v2_batched.deinit();
        const merge_v2 = try mtl.Pipeline.init(device, lib, "tf_ink2_merge_w7_dec", false);
        errdefer merge_v2.deinit();
        if (rel_table_v2.maxThreads() < 256 or decode_v2.maxThreads() < 32 or decode_v2_batched.maxThreads() < 32 or merge_v2.maxThreads() < 128)
            return error.AttentionThreads;
        return .{
            .lib = lib,
            .rel_table_v2 = rel_table_v2,
            .decode_v2 = decode_v2,
            .decode_v2_batched = decode_v2_batched,
            .merge_v2 = merge_v2,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.merge_v2.deinit();
        p.decode_v2_batched.deinit();
        p.decode_v2.deinit();
        p.rel_table_v2.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    pub fn encodeRelTable(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        global: bool,
        c: planning.Prep,
        rpos: Ref,
        rel_raw: Ref,
        rel_scale: Ref,
        proj: Ref,
        tab: Ref,
    ) void {
        const is_decode = r.rows <= max_rows and (r.streams > 1 or r.rows <= planning.split_rows);
        e.setPipeline(p.rel_table_v2);
        for ([_]Ref{ rel_raw, rel_scale, rpos, proj, tab }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(RelTableV2Args{
            .heads = r.heads,
            .global = @intFromBool(global),
            .rel_clip = c.rel_clip,
            .floor_pos = c.floor,
            .alpha = c.alpha,
            .clamp_pos = @intFromBool(is_decode),
        }, 5);
        e.dispatchGroups(mtl.Size.of(r.rows * r.heads, 1, 1), mtl.Size.of(planning.rel_table_threads, 1, 1));
    }

    pub fn encodeSingle(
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
        part_o: Ref,
        part_ml: Ref,
    ) void {
        p.encodeSingleWithFp8(e, r, l, launch, decode_chunk_max, scale, meta, q, kv, tab, part_o, part_ml, false);
    }

    pub fn encodeSingleWithFp8(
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
        part_o: Ref,
        part_ml: Ref,
        fp8: bool,
    ) void {
        std.debug.assert(r.rows > 0 and r.rows <= max_rows);
        const decode_chunk: u32 = if (l.window == 0) 0 else l.chunk;
        const cmax: u32 = if (l.window == 0) decode_chunk_max else 0;
        const row_pairs = (r.rows + 1) / 2;
        _ = fp8;
        e.setPipeline(p.decode_v2);
        for ([_]Ref{ q, kv.k, kv.v, tab, meta.segs, part_o, part_ml, meta.pos, meta.seg_of }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.AttnArgs{
            .heads = r.heads,
            .kv_heads = r.kv_heads,
            .ring = l.ring,
            .window = l.window,
            .chunk = decode_chunk,
            .c0 = 0,
            .chunks = launch.partials_rh,
            .scale = scale,
            .rows = r.rows,
            .chunk_max = cmax,
        }, 9);
        e.dispatchGroups(mtl.Size.of(row_pairs * r.kv_heads, launch.grid[1], 1), mtl.Size.of(planning.gqa3_threads, 1, 1));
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
        segs: []const planning.BatchedSeg,
        caches: []const BatchedCache,
        q: Ref,
        tab: Ref,
        part_o: Ref,
        part_ml: Ref,
    ) !void {
        return p.encodeBatchedWithFp8(e, batch, heads, kv_heads, stride, decode_chunk_max, scale, pos, segs, caches, q, tab, part_o, part_ml, false);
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
        segs: []const planning.BatchedSeg,
        caches: []const BatchedCache,
        q: Ref,
        tab: Ref,
        part_o: Ref,
        part_ml: Ref,
        fp8: bool,
    ) !void {
        std.debug.assert(batch.total_rows > 0 and batch.total_rows <= max_rows);
        var pair_buf: [max_row_pairs]RowPair = undefined;
        const pairs = try buildRowPairs(caches, &pair_buf);
        const cmax: u32 = if (batch.window == 0) decode_chunk_max else 0;
        _ = fp8;
        e.setPipeline(p.decode_v2_batched);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(tab.buf, tab.off, 1);
        e.setBytes(std.mem.sliceAsBytes(segs), 2);
        e.setBytes(std.mem.sliceAsBytes(pairs), 3);
        e.setBuffer(part_o.buf, part_o.off, 4);
        e.setBuffer(part_ml.buf, part_ml.off, 5);
        e.setBuffer(pos.buf, pos.off, 6);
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
        }, 7);
        e.dispatchGroups(mtl.Size.of(@as(u32, @intCast(pairs.len)) * kv_heads, batch.max_chunks, 1), mtl.Size.of(planning.gqa3_threads, 1, 1));
    }

    pub fn encodeMerge(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        r: planning.Rows,
        l: planning.Layer,
        launch: planning.Launch,
        decode_chunk_max: u32,
        meta: RowMeta,
        part_o: Ref,
        part_ml: Ref,
        sink: Ref,
        gate: Ref,
        out: Ref,
    ) void {
        const single_sliding = launch.path == .prompt and l.window > 0;
        const decode_global = (launch.path == .decode or launch.path == .decode_gqa) and l.window == 0;
        e.setPipeline(p.merge_v2);
        for ([_]Ref{ part_o, part_ml, sink, gate, meta.pos, out }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(planning.MergeArgs{
            .heads = r.heads,
            .window = if (single_sliding) 0 else l.window,
            .chunk = if (single_sliding) r.last_pos + 1 else if (decode_global) 0 else l.chunk,
            .c0 = 0,
            .chunks = launch.partials_rh,
            .subs = launch.subs,
            .chunk_max = if (decode_global) decode_chunk_max else 0,
        }, 6);
        e.dispatchGroups(mtl.Size.of(launch.merge_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
    }
};
