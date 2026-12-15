//! Native CUDA launch ABI for inkling2/dflash2.cu; every public entry checks its fixed Mini geometry first.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("cuda_dflash2_config.zig");

pub const EmbedArgs = extern struct { rows: u32, width: u32, use_norm: u32, eps: f32 };
pub const NormArgs = extern struct { rows: u32, width: u32, eps: f32, add: u32 };
pub const ConvArgs = extern struct { rows: u32, width: u32, block: u32, groups: u32, side: u32 };
pub const CtxArgs = extern struct { rows: u32, pos0: u32, ring: u32, eps: f32, theta: f32, phase_words: u64 = 0 };
pub const BlockQkvArgs = extern struct { rows: u32, block: u32, pos0: u32, eps: f32, theta: f32, phase_words: u64 = 0 };
pub const AttendArgs = extern struct {
    rows: u32,
    anchor: u32,
    from: u32,
    lo: u32,
    retained: u32,
    keys: u32,
    window: u32,
    ring: u32,
    chunks: u32,
    scale: f32,
};
pub const ActArgs = extern struct { count: u32 };
pub const TopkArgs = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
pub const WalkArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, softcap: f32 };

pub fn chunks(keys: u32) !u32 {
    if (keys == 0 or keys > cfg.window_size + cfg.max_block_size) return error.DFlash2Shape;
    return (keys + 127) / 128;
}

pub const Kernels = struct {
    mod: cuda.Module,
    phase: @import("rope_freq").phase.device.CudaTable(cuda) = .{},
    embed_fn: cuda.Function,
    norm16_fn: cuda.Function,
    norm_fn: cuda.Function,
    conv_fn: cuda.Function,
    ctx_kv_fn: cuda.Function,
    block_qkv_fn: cuda.Function,
    attend_fn: cuda.Function,
    merge_fn: cuda.Function,
    silu_fn: cuda.Function,
    topk_fn: cuda.Function,
    walk_fn: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.inkling2_dflash2);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .embed_fn = try mod.function("tf_ink2_df2_embed"),
            .norm16_fn = try mod.function("tf_ink2_df2_norm16"),
            .norm_fn = try mod.function("tf_ink2_df2_norm"),
            .conv_fn = try mod.function("tf_ink2_df2_conv"),
            .ctx_kv_fn = try mod.function("tf_ink2_df2_ctx_kv"),
            .block_qkv_fn = try mod.function("tf_ink2_df2_block_qkv"),
            .attend_fn = try mod.function("tf_ink2_df2_attend"),
            .merge_fn = try mod.function("tf_ink2_df2_attend_merge"),
            .silu_fn = try mod.function("tf_ink2_df2_silu_mul"),
            .topk_fn = try mod.function("tf_ink2_df2_topk16"),
            .walk_fn = try mod.function("tf_ink2_df2_walk"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.phase.deinit();
        k.mod.unload();
        k.* = undefined;
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.Dim3, threads: u32, a: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

pub fn embed(k: *const Kernels, s: cuda.Stream, ids: u64, table: u64, weight: u64, out: u64, rows: usize, use_norm: bool, c: *const cfg.Config) !void {
    if (rows == 0 or c.block < 2 or c.block > cfg.max_block_size or rows > c.block) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(ids);
    a.add(table);
    a.add(weight);
    a.add(EmbedArgs{ .rows = @intCast(rows), .width = cfg.hidden, .use_norm = @intFromBool(use_norm), .eps = c.eps });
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
    if (rows == 0 or c.block < 2 or c.block > cfg.max_block_size or rows > c.block) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(residual);
    a.add(x);
    a.add(weight);
    a.add(NormArgs{ .rows = @intCast(rows), .width = cfg.hidden, .eps = c.eps, .add = @intFromBool(add) });
    a.add(out);
    try go(k.norm_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn conv(k: *const Kernels, s: cuda.Stream, x: u64, dyn: u64, base: u64, out: u64, rows: usize, side: u32, block: u32) !void {
    if (rows == 0 or block < 2 or block > cfg.max_block_size or rows > block or side > 1) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(x);
    a.add(dyn);
    a.add(base);
    a.add(ConvArgs{ .rows = @intCast(rows), .width = cfg.hidden, .block = block, .groups = cfg.conv_groups, .side = side });
    a.add(out);
    try go(k.conv_fn, s, .{ .x = (cfg.hidden + 255) / 256, .y = @intCast(rows) }, 256, &a);
}

pub fn ctxKv(k: *const Kernels, s: cuda.Stream, kr: u64, vr: u64, kw: u64, ring_k: u64, ring_v: u64, rows: usize, pos0: u64, c: *const cfg.Config) !void {
    if (rows == 0 or rows > 256 or pos0 > std.math.maxInt(u32) - rows) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(kr);
    a.add(vr);
    a.add(kw);
    a.add(CtxArgs{ .rows = @intCast(rows), .pos0 = @intCast(pos0), .ring = cfg.ring_size, .eps = c.eps, .theta = c.theta, .phase_words = k.phase.ptr() });
    a.add(ring_k);
    a.add(ring_v);
    try go(k.ctx_kv_fn, s, .{ .x = cfg.kv_heads, .y = @intCast(rows) }, 32, &a);
}

pub fn blockQkv(k: *const Kernels, s: cuda.Stream, qr: u64, kr: u64, vr: u64, qw: u64, kw: u64, q: u64, kb: u64, vb: u64, anchor: u64, c: *const cfg.Config) !void {
    if (c.block < 2 or c.block > cfg.max_block_size or anchor > std.math.maxInt(u32) - c.block) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(qr);
    a.add(kr);
    a.add(vr);
    a.add(qw);
    a.add(kw);
    a.add(BlockQkvArgs{ .rows = c.block, .block = c.block, .pos0 = @intCast(anchor), .eps = c.eps, .theta = c.theta, .phase_words = k.phase.ptr() });
    a.add(q);
    a.add(kb);
    a.add(vb);
    try go(k.block_qkv_fn, s, .{ .x = cfg.q_heads + cfg.kv_heads, .y = c.block }, 32, &a);
}

pub fn attend(k: *const Kernels, s: cuda.Stream, q: u64, kb: u64, vb: u64, ring_k: u64, ring_v: u64, part: u64, out: u64, a: AttendArgs, block: u32) !void {
    if (block < 2 or block > cfg.max_block_size or a.rows != block or a.window != cfg.window_size or a.ring != cfg.ring_size or
        a.keys != a.retained + block or a.chunks != try chunks(a.keys) or a.chunks == 0 or a.retained > a.anchor or a.lo > a.anchor or a.from > a.anchor + 1)
        return error.DFlash2Shape;
    var args: cuda.Args = .{};
    args.add(q);
    args.add(kb);
    args.add(vb);
    args.add(ring_k);
    args.add(ring_v);
    args.add(a);
    args.add(part);
    try go(k.attend_fn, s, .{ .x = cfg.kv_heads, .y = block, .z = a.chunks }, 32, &args);
    var merge: cuda.Args = .{};
    merge.add(part);
    merge.add(a);
    merge.add(out);
    try go(k.merge_fn, s, .{ .x = cfg.q_heads, .y = block }, 32, &merge);
}

pub fn silu(k: *const Kernels, s: cuda.Stream, gate: u64, up: u64, out: u64, count: usize, block: u32) !void {
    if (block < 2 or block > cfg.max_block_size or count == 0 or count > @as(usize, block) * cfg.intermediate) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(gate);
    a.add(up);
    a.add(ActArgs{ .count = @intCast(count) });
    a.add(out);
    try go(k.silu_fn, s, .{ .x = @intCast((count + 255) / 256) }, 256, &a);
}

pub fn topk(k: *const Kernels, s: cuda.Stream, logits: u64, vals: u64, ids: u64, rows: usize, block: u32) !void {
    if (block < 2 or block > cfg.max_block_size or rows != block - 1) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(logits);
    a.add(TopkArgs{ .rows = @intCast(rows), .vocab = cfg.valid_vocab, .k = cfg.top_k, .stride = cfg.padded_vocab });
    a.add(vals);
    a.add(ids);
    try go(k.topk_fn, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn walk(k: *const Kernels, s: cuda.Stream, vals: u64, ids: u64, h: u64, pred: u64, succ: u64, seq: u64, c: *const cfg.Config) !void {
    if (c.block < 2 or c.block > cfg.max_block_size) return error.DFlash2Shape;
    var a: cuda.Args = .{};
    a.add(vals);
    a.add(ids);
    a.add(h);
    a.add(pred);
    a.add(succ);
    a.add(WalkArgs{ .slots = c.block - 1, .rank = c.rank, .top = c.top_k, .vocab = cfg.valid_vocab, .softcap = c.softcap });
    a.add(seq);
    try go(k.walk_fn, s, .{ .x = 1 }, 256, &a);
}

test "DFlash2 CUDA launch argument layouts match the by-value kernel ABI" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(EmbedArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(NormArgs));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(ConvArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(CtxArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(BlockQkvArgs));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(AttendArgs));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(ActArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(TopkArgs));
    try std.testing.expectEqual(@as(usize, 20), @sizeOf(WalkArgs));
    try std.testing.expectEqual(@as(usize, 12), @offsetOf(NormArgs, "add"));
    try std.testing.expectEqual(@as(usize, 36), @offsetOf(AttendArgs, "scale"));
    try std.testing.expectEqual(@as(u32, 17), try chunks(cfg.window_size + cfg.block_size));
    try std.testing.expectEqual(@as(u32, 17), try chunks(cfg.window_size + cfg.max_block_size));
    try std.testing.expectError(error.DFlash2Shape, chunks(0));
    try std.testing.expectError(error.DFlash2Shape, chunks(cfg.window_size + cfg.max_block_size + 1));
}

test "DFlash2 launch shape errors precede undefined driver handles" {
    var k: Kernels = undefined;
    const c: cfg.Config = .{};
    try std.testing.expectError(error.DFlash2Shape, norm16(&k, undefined, 0, 0, 0, 0, &c));
    try std.testing.expectError(error.DFlash2Shape, conv(&k, undefined, 0, 0, 0, 0, cfg.block_size, 2, cfg.block_size));
    try std.testing.expectError(error.DFlash2Shape, conv(&k, undefined, 0, 0, 0, 0, 17, 0, cfg.max_block_size));
    try std.testing.expectError(error.DFlash2Shape, topk(&k, undefined, 0, 0, 0, 1, cfg.block_size));
    try std.testing.expectError(error.DFlash2Shape, topk(&k, undefined, 0, 0, 0, 7, cfg.max_block_size));
    try std.testing.expectError(error.DFlash2Shape, silu(&k, undefined, 0, 0, 0, 17 * cfg.intermediate, cfg.max_block_size));
    try std.testing.expectError(error.DFlash2Shape, ctxKv(&k, undefined, 0, 0, 0, 0, 0, 1, @as(u64, std.math.maxInt(u32)), &c));
}
