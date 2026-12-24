//! Real Metal pipeline loading and encoder dispatch for Inkling 2 Mini attention.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_metal");
pub const planning = @import("attention_plan.zig");
pub const depth = @import("decode_depth.zig");
pub const relbias = @import("relbias_plan.zig");
const explain = @import("explain.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Cache = struct { k: Ref, v: Ref };
pub const BatchedCache = struct { k: Ref, v: Ref, row0: i32, n: i32, p0: i32, ring: u32 };
pub const RowMeta = struct { pos: Ref, seg_of: Ref, segs: Ref, prompt_segs: ?Ref = null };

/// Separate library: neither the M5 prompt/decode library nor its pre-M5 variant contains this kernel.
pub fn loadWidePrompt(device: mtl.Device) !mtl.Pipeline {
    const lib = try mtl.Library.fromSource(device, src.prompt_m5_raw1k, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_ink2_attn_prompt_m5_raw1k", false);
    errdefer pipe.deinit();
    if (pipe.maxThreads() < planning.prompt_threads) return error.AttentionThreads;
    return pipe;
}

pub const Kernels = struct {
    scalar_lib: mtl.Library,
    prompt_lib: mtl.Library,
    prep: mtl.Pipeline,
    prep_tree: mtl.Pipeline,
    prep_batched: mtl.Pipeline,
    decode: mtl.Pipeline,
    decode_tree: mtl.Pipeline,
    decode_gqa: mtl.Pipeline,
    decode_gqa_batched: mtl.Pipeline,
    rel_table: mtl.Pipeline,
    decode_cached: mtl.Pipeline,
    decode_gqa_cached: mtl.Pipeline,
    sliding_prompt: mtl.Pipeline,
    merge: mtl.Pipeline,
    prompt: mtl.Pipeline,
    prompt_tree_prefix: mtl.Pipeline,
    prompt_tree_tail: mtl.Pipeline,
    depth_raw: mtl.Pipeline,
    depth_fold: mtl.Pipeline,
    units: bool,

    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Kernels {
        var scalar_lib = try mtl.Library.fromSource(device, src.attention, mtl.CompileOptions.mlx());
        errdefer scalar_lib.deinit();
        const units = device.tensorUnits();
        explain.reportAttentionSource(units);
        const prompt_src = try a.dupe(u8, if (units) src.prompt_attention else src.prompt_attention_pre_m5);
        defer a.free(prompt_src);
        var prompt_lib = try mtl.Library.fromSource(device, prompt_src, mtl.CompileOptions.mlx());
        errdefer prompt_lib.deinit();
        var pipes: [17]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        const libs = [_]mtl.Library{
            scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib,
            scalar_lib, prompt_lib, prompt_lib, prompt_lib, scalar_lib, scalar_lib, scalar_lib, prompt_lib,
            prompt_lib,
        };
        const names = [_][]const u8{
            "tf_ink2_prep",
            "tf_ink2_prep_tree",
            "tf_ink2_prep_batched",
            "tf_ink2_attn_decode_fast",
            "tf_ink2_attn_scalar_tree",
            "tf_ink2_attn_scalar_gqa",
            "tf_ink2_attn_scalar_gqa_batched",
            "tf_ink2_attn_sliding_prompt",
            "tf_ink2_merge",
            "tf_ink2_attn_prompt",
            "tf_ink2_attn_prompt_tree_prefix",
            "tf_ink2_attn_prompt_tree_tail",
            "tf_ink2_rel_table",
            "tf_ink2_attn_decode_fast_cached",
            "tf_ink2_attn_scalar_gqa_cached",
            "tf_ink2_attn_depth_raw",
            "tf_ink2_attn_depth_fold",
        };
        const reqs = [_]usize{ 32, 32, 32, 128, 32, 32, 32, 256, 128, 256, 256, 256, 32, 128, 32, 256, 128 };
        for (libs, names, reqs, &pipes) |lib, name, req_threads, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
            if (pipe.maxThreads() < req_threads) return error.AttentionThreads;
        }
        return .{
            .scalar_lib = scalar_lib,
            .prompt_lib = prompt_lib,
            .prep = pipes[0],
            .prep_tree = pipes[1],
            .prep_batched = pipes[2],
            .decode = pipes[3],
            .decode_tree = pipes[4],
            .decode_gqa = pipes[5],
            .decode_gqa_batched = pipes[6],
            .sliding_prompt = pipes[7],
            .merge = pipes[8],
            .prompt = pipes[9],
            .prompt_tree_prefix = pipes[10],
            .prompt_tree_tail = pipes[11],
            .rel_table = pipes[12],
            .decode_cached = pipes[13],
            .decode_gqa_cached = pipes[14],
            .depth_raw = pipes[15],
            .depth_fold = pipes[16],
            .units = units,
        };
    }
    pub fn deinit(k: *Kernels) void {
        k.depth_fold.deinit();
        k.depth_raw.deinit();
        k.rel_table.deinit();
        k.decode_cached.deinit();
        k.decode_gqa_cached.deinit();
        k.prompt_tree_tail.deinit();
        k.prompt_tree_prefix.deinit();
        k.prompt.deinit();
        k.merge.deinit();
        k.sliding_prompt.deinit();
        k.decode_gqa_batched.deinit();
        k.decode_gqa.deinit();
        k.decode_tree.deinit();
        k.decode.deinit();
        k.prep_batched.deinit();
        k.prep_tree.deinit();
        k.prep.deinit();
        k.prompt_lib.deinit();
        k.scalar_lib.deinit();
        k.* = undefined;
    }
};

fn bind(e: anytype, refs: []const Ref, first: usize) void {
    for (refs, first..) |r, slot| e.setBuffer(r.buf, r.off, slot);
}

fn prepLaunch(pipe: mtl.Pipeline, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, kv: Cache) void {
    e.setPipeline(pipe);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    bind(e, &.{ meta.pos, meta.seg_of, meta.segs, q, rel, kv.k, kv.v }, 6);
    e.setValue(planning.PrepArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .global = @intFromBool(l.tau), .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor_pos = c.floor, .alpha = c.alpha, .eps = c.eps }, 13);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}

/// raw holds independent q/k/v rows followed by q-side relative rows; gated sliding visits never infer K or V from Q.
pub fn prep(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, kv: Cache) void {
    prepLaunch(k.prep, e, r, l, c, meta, raw, scales, q, rel, kv);
}

pub fn prepTree(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, c: planning.Prep, meta: RowMeta, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref, kv: Cache) void {
    prepLaunch(k.prep_tree, e, r, l, c, meta, raw, scales, q, rel, kv);
}

fn partialsImpl(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, cached: ?Ref) !planning.Launch {
    const launch = try planning.attend(r, l, stride, slots);
    explain.reportAttention(launch, r.rows);
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    switch (launch.path) {
        .decode, .decode_gqa => {
            e.setPipeline(if (cached != null)
                (if (launch.path == .decode_gqa) k.decode_gqa_cached else k.decode_cached)
            else
                (if (launch.path == .decode_gqa) k.decode_gqa else k.decode));
            bind(e, &.{ q, kv.k, kv.v, rel, proj, meta.segs, part_o, part_ml, meta.pos, meta.seg_of }, 0);
            const args = planning.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale };
            if (cached) |tab| {
                e.setBuffer(tab.buf, tab.off, 10);
                e.setValue(args, 11);
            } else e.setValue(args, 10);
        },
        .sliding_prompt => {
            const sliding_segs = meta.prompt_segs orelse meta.segs;
            e.setPipeline(k.sliding_prompt);
            bind(e, &.{ q, kv.k, kv.v, rel, proj, sliding_segs, part_o, part_ml, meta.pos, meta.seg_of }, 0);
            e.setValue(planning.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = launch.c0, .chunks = launch.partials_rh, .scale = scale }, 10);
        },
        .prompt => {
            const prompt_segs = meta.prompt_segs orelse meta.segs;
            e.setPipeline(k.prompt);
            bind(e, &.{ q, kv.k, kv.v, rel, proj, prompt_segs, part_o, part_ml }, 0);
            e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .chunk = l.chunk, .c0 = launch.c0, .chunks = launch.partials_rh, .scale = scale, .window = l.window }, 8);
        },
    }
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
    return launch;
}
pub fn partials(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref) !planning.Launch {
    return partialsImpl(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, null);
}

fn attendImpl(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref, cached: ?Ref) !void {
    const launch = try partialsImpl(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, cached);
    e.barrier();
    mergeRaw(k, e, r, l, launch.partials_rh, launch.subs, meta, part_o, part_ml, sink, gate, out);
}

pub fn attend(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    return attendImpl(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, sink, gate, out, null);
}

pub fn projectRelTable(k: *const Kernels, e: anytype, r: planning.Rows, pos: Ref, rel: Ref, proj: Ref, tab: Ref) !void {
    e.setPipeline(k.rel_table);
    bind(e, &.{ rel, proj, pos, tab }, 0);
    e.setValue(relbias.Args{ .heads = r.heads, .kv_heads = r.kv_heads }, 4);
    const grid = try relbias.grid(r.rows);
    e.dispatchGroups(mtl.Size.of(grid[0], grid[1], grid[2]), mtl.Size.of(32, 1, 1));
}

/// Store main's raw states, replay their folds, then call the unchanged chunk/sink/gate merge.
pub fn encodeDepth(k: anytype, e: anytype, r: planning.Rows, l: planning.Layer, launch: depth.Plan, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) void {
    e.setPipeline(k.depth_raw);
    bind(e, &.{ q, kv.k, kv.v, rel, proj, meta.prompt_segs orelse meta.segs, part_o, part_ml }, 0);
    e.setValue(planning.PromptArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .chunk = depth.raw_chunk, .c0 = 0, .chunks = launch.raw_stride, .scale = 1.0 / @sqrt(@as(f32, planning.head_dim)) }, 8);
    e.dispatchGroups(mtl.Size.of(launch.raw_grid[0], launch.raw_grid[1], launch.raw_grid[2]), mtl.Size.of(planning.prompt_threads, 1, 1));
    e.barrier();
    e.setPipeline(k.depth_fold);
    bind(e, &.{ part_o, part_ml, meta.pos }, 0);
    e.setValue(planning.MergeArgs{ .heads = r.heads, .window = 0, .chunk = planning.global_chunk, .c0 = 0, .chunks = launch.raw_stride, .subs = depth.per_chunk }, 3);
    e.dispatchGroups(mtl.Size.of(launch.fold_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
    e.barrier();
    e.setPipeline(k.merge);
    bind(e, &.{ part_o, part_ml, sink, gate, meta.pos, out }, 0);
    e.setValue(planning.MergeArgs{ .heads = r.heads, .window = 0, .chunk = planning.global_chunk, .c0 = 0, .chunks = launch.raw_stride, .subs = 1 }, 6);
    e.dispatchGroups(mtl.Size.of(launch.fold_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
}

pub fn attendDepth(k: *const Kernels, e: anytype, request: depth.Request, r: planning.Rows, l: planning.Layer, stride: u32, capacity_stride: u32, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) bool {
    const launch = depth.selectServed(request, r, l, stride, capacity_stride) orelse return false;
    explain.reportDepth(launch);
    encodeDepth(k, e, r, l, launch, meta, q, kv, rel, proj, part_o, part_ml, sink, gate, out);
    return true;
}

pub fn attendCached(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref, tab: Ref) !void {
    const launch = try planning.attend(r, l, stride, slots);
    if (launch.path != .decode and launch.path != .decode_gqa) return error.Inkling2RelBiasPath;
    return attendImpl(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, sink, gate, out, tab);
}

/// The table is opt-out at sixteen active global chunks, and never serves prompt, tree or batched paths.
pub fn partialsReusable(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, min_context: u32, segments: usize, tree: bool, decode: bool, tab: Ref) !planning.Launch {
    const decode_slots = @as(usize, r.rows) * r.heads * stride * planning.subs;
    const launch = try planning.attend(r, l, stride, if (decode) decode_slots else slots);
    const kind: relbias.Kind = switch (launch.path) {
        .decode => .scalar,
        .decode_gqa => .gqa,
        else => .other,
    };
    if (!decode or !relbias.enabled(
        min_context,
        @as(usize, r.last_pos) + 1,
        r.heads,
        r.kv_heads,
        l.window,
        segments,
        tree,
        kind,
    )) {
        return partialsImpl(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, null);
    }
    try projectRelTable(k, e, r, meta.pos, rel, proj, tab);
    e.barrier();
    return partialsImpl(k, e, r, l, stride, decode_slots, meta, q, kv, rel, proj, part_o, part_ml, tab);
}

pub fn attendReusable(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, stride: u32, slots: usize, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref, min_context: u32, segments: usize, tree: bool, decode: bool, tab: Ref) !void {
    const launch = try partialsReusable(k, e, r, l, stride, slots, meta, q, kv, rel, proj, part_o, part_ml, min_context, segments, tree, decode, tab);
    e.barrier();
    mergeRaw(k, e, r, l, launch.partials_rh, launch.subs, meta, part_o, part_ml, sink, gate, out);
}

fn fillBatchedSegs(e: mtl.ComputeEncoder, caches: []const BatchedCache, usage: usize, out: *[planning.max_batched_segments]planning.BatchedSeg) ![]const planning.BatchedSeg {
    if (caches.len == 0 or caches.len > planning.max_batched_segments) return error.Inkling2Segments;
    for (caches, 0..) |cache, i| {
        e.useResource(cache.k.buf, usage);
        if (cache.v.buf.id != cache.k.buf.id) e.useResource(cache.v.buf, usage);
        out[i] = .{
            .k_cache = try std.math.add(u64, cache.k.buf.gpuAddress(), cache.k.off),
            .v_cache = try std.math.add(u64, cache.v.buf.gpuAddress(), cache.v.off),
            .row0 = cache.row0,
            .n = cache.n,
            .p0 = cache.p0,
            .ring = cache.ring,
        };
    }
    return out[0..caches.len];
}

pub fn prepBatched(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, tau: bool, c: planning.Prep, pos: Ref, seg_of: Ref, caches: []const BatchedCache, raw: [4]Ref, scales: [2]Ref, q: Ref, rel: Ref) !void {
    var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
    const segs = try fillBatchedSegs(e, caches, mtl.ResourceUsage.read | mtl.ResourceUsage.write, &seg_buf);
    e.setPipeline(k.prep_batched);
    bind(e, &raw, 0);
    bind(e, &scales, 4);
    bind(e, &.{ pos, seg_of }, 6);
    e.setBytes(std.mem.sliceAsBytes(segs), 8);
    bind(e, &.{ q, rel }, 9);
    e.setValue(planning.PrepArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = 0, .global = @intFromBool(tau), .qk_clip = c.qk_clip, .rel_clip = c.rel_clip, .floor_pos = c.floor, .alpha = c.alpha, .eps = c.eps }, 11);
    e.dispatchGroups(mtl.Size.of(r.rows, r.heads + 2 * r.kv_heads, 1), mtl.Size.of(32, 1, 1));
}

pub fn attendBatched(k: *const Kernels, e: mtl.ComputeEncoder, launch: planning.BatchedLaunch, heads: u32, kv_heads: u32, pos: Ref, seg_of: Ref, caches: []const BatchedCache, q: Ref, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    var seg_buf: [planning.max_batched_segments]planning.BatchedSeg = undefined;
    explain.reportBatched(launch);
    const segs = try fillBatchedSegs(e, caches, mtl.ResourceUsage.read, &seg_buf);
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    e.setPipeline(k.decode_gqa_batched);
    bind(e, &.{ q, rel, proj }, 0);
    e.setBytes(std.mem.sliceAsBytes(segs), 3);
    bind(e, &.{ part_o, part_ml, pos, seg_of }, 4);
    e.setValue(planning.AttnArgs{ .heads = heads, .kv_heads = kv_heads, .ring = 0, .window = launch.window, .chunk = launch.chunk, .c0 = 0, .chunks = launch.max_chunks, .scale = scale }, 8);
    e.dispatchGroups(mtl.Size.of(launch.grid[0], launch.grid[1], launch.grid[2]), mtl.Size.of(launch.threads, 1, 1));
    e.barrier();
    e.setPipeline(k.merge);
    bind(e, &.{ part_o, part_ml, sink, gate, pos, out }, 0);
    e.setValue(planning.MergeArgs{ .heads = heads, .window = launch.window, .chunk = launch.chunk, .c0 = 0, .chunks = launch.max_chunks, .subs = 1 }, 6);
    e.dispatchGroups(mtl.Size.of(launch.merge_grid[0], 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
}

pub fn treePrefix(k: *const Kernels, e: mtl.ComputeEncoder, launch: planning.TreeLaunch, r: planning.Rows, l: planning.Layer, meta: RowMeta, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, tail_o: Ref, tail_ml: Ref) bool {
    if (!launch.global or launch.p_tile == 0) return false;
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    const prompt_segs = meta.prompt_segs orelse meta.segs;
    const args = planning.PromptTreeArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale, .p_tile = launch.p_tile, .c_off = launch.c_off, .max_pos = r.last_pos };
    e.setPipeline(k.prompt_tree_prefix);
    bind(e, &.{ q, kv.k, kv.v, rel, proj, prompt_segs, part_o, part_ml, meta.pos, tail_o, tail_ml }, 0);
    e.setValue(args, 11);
    e.dispatchGroups(mtl.Size.of(launch.prefix_grid[0], launch.prefix_grid[1], launch.prefix_grid[2]), mtl.Size.of(launch.threads, 1, 1));
    return true;
}

pub fn treePartials(k: *const Kernels, e: mtl.ComputeEncoder, launch: planning.TreeLaunch, r: planning.Rows, l: planning.Layer, meta: RowMeta, tree_paths: Ref, tail_o: Ref, tail_ml: Ref, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref) void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, planning.head_dim));
    if (launch.global) {
        const prompt_segs = meta.prompt_segs orelse meta.segs;
        const args = planning.PromptTreeArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale, .p_tile = launch.p_tile, .c_off = launch.c_off, .max_pos = r.last_pos };
        e.setPipeline(k.prompt_tree_tail);
        bind(e, &.{ q, kv.k, kv.v, rel, proj, prompt_segs, part_o, part_ml, meta.pos, tree_paths, tail_o, tail_ml }, 0);
        e.setValue(args, 12);
    } else {
        e.setPipeline(k.decode_tree);
        bind(e, &.{ q, kv.k, kv.v, rel, proj, meta.segs, part_o, part_ml, meta.pos, meta.seg_of, tree_paths }, 0);
        e.setValue(planning.AttnArgs{ .heads = r.heads, .kv_heads = r.kv_heads, .ring = l.ring, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = launch.partials_rh, .scale = scale }, 11);
    }
    e.dispatchGroups(mtl.Size.of(launch.tail_grid[0], launch.tail_grid[1], launch.tail_grid[2]), mtl.Size.of(launch.threads, 1, 1));
}

pub fn mergeRaw(k: *const Kernels, e: anytype, r: planning.Rows, l: planning.Layer, partials_rh: u32, subs: u32, meta: RowMeta, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) void {
    e.setPipeline(k.merge);
    bind(e, &.{ part_o, part_ml, sink, gate, meta.pos, out }, 0);
    e.setValue(planning.MergeArgs{ .heads = r.heads, .window = l.window, .chunk = l.chunk, .c0 = 0, .chunks = partials_rh, .subs = subs }, 6);
    e.dispatchGroups(mtl.Size.of(r.rows * r.heads, 1, 1), mtl.Size.of(planning.merge_threads, 1, 1));
}

pub fn merge(k: *const Kernels, e: mtl.ComputeEncoder, launch: planning.Launch, r: planning.Rows, l: planning.Layer, meta: RowMeta, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) void {
    mergeRaw(k, e, r, l, launch.partials_rh, launch.subs, meta, part_o, part_ml, sink, gate, out);
}

pub fn attendTree(k: *const Kernels, e: mtl.ComputeEncoder, r: planning.Rows, l: planning.Layer, stride: u32, start: u32, meta: RowMeta, tree_paths: Ref, tail_o: Ref, tail_ml: Ref, q: Ref, kv: Cache, rel: Ref, proj: Ref, part_o: Ref, part_ml: Ref, sink: Ref, gate: Ref, out: Ref) !void {
    const launch = try planning.attendTree(r, l, stride, start);
    explain.reportTree(launch, r.rows);
    if (treePrefix(k, e, launch, r, l, meta, q, kv, rel, proj, part_o, part_ml, tail_o, tail_ml)) e.barrier();
    treePartials(k, e, launch, r, l, meta, tree_paths, tail_o, tail_ml, q, kv, rel, proj, part_o, part_ml);
    e.barrier();
    mergeRaw(k, e, r, l, launch.partials_rh, 1, meta, part_o, part_ml, sink, gate, out);
}

test {
    _ = @import("attention_plan.zig");
}
