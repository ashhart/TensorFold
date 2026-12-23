//! Native CUDA launch ABI for flashnext_dflash2.cu (Qwen4-35B-A3B DFlash2 geometry).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg = @import("cuda_dflash2_config.zig");

pub const EmbedArgs = extern struct { rows: u32, width: u32 };
pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };
pub const DraftMeta = extern struct { anchor: u32, from: u32, lo: u32, retained: u32, keys: u32 };
pub const CtxArgs = extern struct { rows: u32, pos0: u32, ring: u32, eps: f32, theta: f32 };
pub const BlockQkvArgs = extern struct { rows: u32, block: u32, eps: f32, theta: f32 };
pub const AttendArgs = extern struct {
    rows: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    scale: f32,
};
pub const ActArgs = extern struct { count: u32 };
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32 };
pub const SampleParam = extern struct { seed: u64 = 0, position: u64 = 0, temp: f64 = 1.0, active: u32 = 0, pad: u32 = 0 };
pub const AbsorbRow = extern struct { tap_src: u64 = 0, lane: u32 = 0, pos: u32 = 0 };
pub const AbsorbRings = extern struct { k: [cfg.layers_n]u64 = @splat(0), v: [cfg.layers_n]u64 = @splat(0) };
pub const CtxBatchArgs = extern struct { rows: u32, layer: u32, ring: u32, eps: f32, theta: f32 };
pub const max_absorb_lanes: usize = 32;

comptime {
    std.debug.assert(@sizeOf(SampleParam) == 32);
    std.debug.assert(@sizeOf(AbsorbRow) == 16);
    std.debug.assert(@sizeOf(AbsorbRings) == 80);
}

/// Build GPU sampling parameters matching `core/lanes/draft_tree.drawn` (active=0 when greedy or temp<=0).
pub fn sampleParam(sm: ?lanes.sampling.Sampling, position: u64) SampleParam {
    const s = sm orelse return .{};
    if (!(s.temperature > 0)) return .{};
    return .{ .seed = s.seed, .position = position, .temp = @max(s.temperature, 1e-6), .active = 1 };
}

pub const topk_splits: usize = 32;

pub fn chunks(keys: u32) !u32 {
    if (keys == 0 or keys > cfg.window_size + cfg.block_size) return error.DFlash2Shape;
    return (keys + 127) / 128;
}

pub const Kernels = struct {
    mod: cuda.Module,
    embed_fn: cuda.Function,
    norm16_fn: cuda.Function,
    norm_fn: cuda.Function,
    conv_fn: cuda.Function,
    ctx_kv_fn: cuda.Function,
    block_qkv_fn: cuda.Function,
    attend_fn: cuda.Function,
    merge_fn: cuda.Function,
    silu_fn: cuda.Function,
    rope_init_fn: cuda.Function,
    topk_split_fn: cuda.Function,
    topk_merge_fn: cuda.Function,
    walk_fn: cuda.Function,
    walk_sampled_fn: cuda.Function,
    gather_taps_fn: cuda.Function,
    ctx_kv_batch_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.flashnext_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .embed_fn = try mod.function("tf_fn_df2_embed"),
            .norm16_fn = try mod.function("tf_fn_df2_norm16"),
            .norm_fn = try mod.function("tf_fn_df2_norm"),
            .conv_fn = try mod.function("tf_fn_df2_conv"),
            .ctx_kv_fn = try mod.function("tf_fn_df2_ctx_kv"),
            .block_qkv_fn = try mod.function("tf_fn_df2_block_qkv"),
            .attend_fn = try mod.function("tf_fn_df2_attend"),
            .merge_fn = try mod.function("tf_fn_df2_attend_merge"),
            .silu_fn = try mod.function("tf_fn_df2_silu_mul"),
            .rope_init_fn = try mod.function("tf_fn_df2_rope_init"),
            .topk_split_fn = try mod.function("tf_fn_df2_topk16_split"),
            .topk_merge_fn = try mod.function("tf_fn_df2_topk16_merge"),
            .walk_fn = try mod.function("tf_fn_df2_walk"),
            .walk_sampled_fn = try mod.function("tf_fn_df2_walk_sampled"),
            .gather_taps_fn = try mod.function("tf_fn_df2_gather_taps"),
            .ctx_kv_batch_fn = try mod.function("tf_fn_df2_ctx_kv_batch"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
        k.* = undefined;
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, table: u64, out: u64, rows: usize) !void {
    if (rows == 0 or rows > cfg.block_size) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(table);
    a.add(EmbedArgs{ .rows = @intCast(rows), .width = cfg.hidden });
    a.add(out);
    try go(k.embed_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm16(k: *const Kernels, s: cuda.Stream, x: u64, weight: u64, out: u64, rows: usize, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(weight);
    a.add(NormArgs{ .rows = @intCast(rows), .width = cfg.hidden, .eps = c.eps, .add = 0 });
    a.add(out);
    try go(k.norm16_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn norm(k: *const Kernels, s: cuda.Stream, residual: u64, x: u64, weight: u64, out: u64, rows: usize, add: bool, c: *const cfg.Config) !void {
    if (rows == 0 or rows > cfg.block_size) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(residual);
    a.add(x);
    a.add(weight);
    a.add(NormArgs{ .rows = @intCast(rows), .width = cfg.hidden, .eps = c.eps, .add = @intFromBool(add) });
    a.add(out);
    try go(k.norm_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn conv(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, out: u64, rows: usize, side: u32) !void {
    if (rows == 0 or rows > cfg.block_size or side > 1) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(dyn);
    a.add(base);
    a.add(ConvArgs{ .rows = @intCast(rows), .width = cfg.hidden, .block = cfg.block_size, .groups = cfg.conv_groups, .side = side });
    a.add(out);
    try go(k.conv_fn, s, .{ .x = (cfg.hidden + 255) / 256, .y = @intCast(rows) }, 256, &a);
}

pub fn ropeInit(k: *const Kernels, s: cuda.Stream, theta: f32, inv_pow: u64) !void {
    var a: cuda.Args = .{};
    a.add(theta);
    a.add(inv_pow);
    try go(k.rope_init_fn, s, .{ .x = 1 }, 64, &a);
}

pub fn ctxKv(k: *const Kernels, s: cuda.Stream, kr: u64, vr: u64, kw: u64, inv_pow: u64, ring_k: u64, ring_v: u64, rows: usize, pos0: u64, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256 or pos0 > std.math.maxInt(u32) - rows) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(kr);
    a.add(vr);
    a.add(kw);
    a.add(inv_pow);
    a.add(CtxArgs{ .rows = @intCast(rows), .pos0 = @intCast(pos0), .ring = cfg.ring_size, .eps = c.eps, .theta = c.theta });
    a.add(ring_k);
    a.add(ring_v);
    try go(k.ctx_kv_fn, s, .{ .x = cfg.kv_heads, .y = @intCast(rows) }, 32, &a);
}

pub fn blockQkv(k: *const Kernels, s: cuda.Stream, qr: u64, kr: u64, vr: u64, qw: u64, kw: u64, inv_pow: u64, meta: u64, q: u64, kb: u64, vb: u64, c: *const cfg.Config) !void {
    var a: cuda.Args = .{};
    a.add(qr);
    a.add(kr);
    a.add(vr);
    a.add(qw);
    a.add(kw);
    a.add(inv_pow);
    a.add(meta);
    a.add(BlockQkvArgs{ .rows = cfg.block_size, .block = cfg.block_size, .eps = c.eps, .theta = c.theta });
    a.add(q);
    a.add(kb);
    a.add(vb);
    try go(k.block_qkv_fn, s, .{ .x = cfg.q_heads + cfg.kv_heads, .y = cfg.block_size }, 32, &a);
}

pub fn attend(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, ring_k: u64, ring_v: u64, meta: u64, part: u64, out: u64, a_in: AttendArgs) !void {
    if (a_in.rows == 0 or a_in.rows > cfg.block_size or a_in.chunks == 0) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(q);
    a.add(kb);
    a.add(vb);
    a.add(ring_k);
    a.add(ring_v);
    a.add(meta);
    a.add(a_in);
    a.add(part);
    try go(k.attend_fn, s, .{ .x = cfg.kv_heads, .y = a_in.rows, .z = a_in.chunks }, 256, &a);
    var m: cuda.Args = .{};
    m.add(part);
    m.add(a_in);
    m.add(out);
    try go(k.merge_fn, s, .{ .x = cfg.q_heads, .y = a_in.rows }, 32, &m);
}

pub fn silu(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, count: usize) !void {
    if (count == 0) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(gate);
    a.add(up);
    a.add(ActArgs{ .count = @intCast(count) });
    a.add(out);
    try go(k.silu_fn, s, .{ .x = @intCast((count + 255) / 256) }, 256, &a);
}

pub fn topk(k: *const Kernels, s: cuda.Stream, logits: u64, pvals: u64, pids: u64, pnf: u64, vals: u64, ids: u64, rows: usize) !void {
    if (rows == 0 or rows > cfg.draft_rows) return error.DFlash2Shape;
    const args: TopkArgs = .{ .rows = @intCast(rows), .vocab = cfg.vocab, .k = cfg.top_k, .stride = cfg.vocab };
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(args);
    a.add(pvals);
    a.add(pids);
    a.add(pnf);
    try go(k.topk_split_fn, s, .{ .x = @intCast(rows), .y = topk_splits }, 256, &a);
    var b: cuda.Args = .{};
    b.add(pvals);
    b.add(pids);
    b.add(pnf);
    b.add(args);
    b.add(vals);
    b.add(ids);
    try go(k.topk_merge_fn, s, .{ .x = @intCast(rows) }, 32, &b);
}

pub fn walk(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, hid: u64, pred_cb: u64, succ_cb: u64, seq: u64, c: *const cfg.Config) !void {
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(hid);
    a.add(pred_cb);
    a.add(succ_cb);
    a.add(WalkArgs{ .slots = cfg.draft_rows, .rank = cfg.rank, .top = cfg.top_k, .vocab = cfg.vocab, .softcap = c.softcap });
    a.add(seq);
    try go(k.walk_fn, s, .{ .x = 1 }, 256, &a);
}

pub fn walkSampled(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, hid: u64, pred_cb: u64, succ_cb: u64, sample_ptr: u64, seq: u64, c: *const cfg.Config) !void {
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(hid);
    a.add(pred_cb);
    a.add(succ_cb);
    a.add(sample_ptr);
    a.add(WalkArgs{ .slots = cfg.draft_rows, .rank = cfg.rank, .top = cfg.top_k, .vocab = cfg.vocab, .softcap = c.softcap });
    a.add(seq);
    try go(k.walk_sampled_fn, s, .{ .x = 1 }, 256, &a);
}

pub fn gatherTaps(k: *const Kernels, s: cuda.Stream, rows_dev: u64, rows: usize, out: u64) !void {
    if (rows == 0 or rows > 256) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(rows_dev);
    a.add(@as(u32, @intCast(rows)));
    a.add(@as(u32, cfg.taps_n * cfg.hidden));
    a.add(out);
    try go(k.gather_taps_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn ctxKvBatch(k: *const Kernels, s: cuda.Stream, kr: u64, vr: u64, kw: u64, rows_dev: u64, rings_dev: u64, rows: usize, layer: usize, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256 or layer >= cfg.layers_n) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(kr);
    a.add(vr);
    a.add(kw);
    a.add(rows_dev);
    a.add(rings_dev);
    a.add(CtxBatchArgs{ .rows = @intCast(rows), .layer = @intCast(layer), .ring = cfg.ring_size, .eps = c.eps, .theta = c.theta });
    try go(k.ctx_kv_batch_fn, s, .{ .x = cfg.kv_heads, .y = @intCast(rows) }, 32, &a);
}
