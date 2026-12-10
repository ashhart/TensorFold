//! Tree-verify QSA pipelines and dispatch helpers for Metal.
const std = @import("std");
const qsa = @import("cuda_attention.zig");
const generation = @import("metal_attention_source.zig");
const tree_src = @import("metal_attention_tree_source.zig");
const tree_meta = @import("tree_meta.zig");

const CacheArgs = extern struct { rows: u32, start: u32, kv: u32, proj_w: u32, index_dim: u32, v_off: u32, ik_off: u32, write_k: u32 = 1 };
const MergeArgs = extern struct { rows: u32, heads: u32, parts: u32, proj_w: u32, round_mid: u32, pad0: u32 = 0 };

pub fn TreePipes(comptime metal: type) type {
    return struct {
        const Self = @This();
        select_tree: ?metal.Pipeline = null,
        parts_tree: ?metal.Pipeline = null,

        pub fn load(a: std.mem.Allocator, device: metal.Device, g: qsa.Geometry) Self {
            var out: Self = .{};
            const tsrc = tree_src.treeSource(a, g) catch return out;
            defer a.free(tsrc);
            const tlib = metal.Library.fromSource(device, tsrc, metal.CompileOptions.mlx()) catch return out;
            defer tlib.deinit();
            if (metal.Pipeline.init(device, tlib, "qwen4_idx_select_tree", false)) |p| {
                if (p.maxThreads() >= 1024 and p.simdWidth() == 32) out.select_tree = p else p.deinit();
            } else |_| {}
            if (metal.Pipeline.init(device, tlib, "qwen4_attn_parts_tree", false)) |p| {
                if (p.maxThreads() >= 256 and p.simdWidth() == 32) out.parts_tree = p else p.deinit();
            } else |_| {}
            return out;
        }

        pub fn deinit(self: *Self) void {
            if (self.parts_tree) |p| p.deinit();
            if (self.select_tree) |p| p.deinit();
            self.* = .{};
        }
    };
}

fn bind(e: anytype, views: anytype, comptime indices: []const usize) void {
    inline for (views, indices) |v, i| e.setBuffer(v.buffer, v.offset, i);
}

fn ints(e: anytype, values: []const i32, index: usize) void {
    e.setBytes(std.mem.sliceAsBytes(values), index);
}

/// Tree-verify QSA dispatch using depth-based RoPE positions and ancestor bitmasks.
pub fn encodeTree(
    comptime metal: type,
    k: anytype,
    session: anytype,
    p: qsa.Call,
    v: anytype,
    cache_pipe: ?metal.Pipeline,
    merge_pipe: ?metal.Pipeline,
    gated_out: anytype,
    round_mid: u32,
    tree: tree_meta.TreeInfo,
) !void {
    const g = k.geometry;
    if (p.rows == 0 or p.rows > 16 or p.rows != tree.rows) return error.Qwen4TreeShape;
    const base_blocks = p.start / g.ratio;
    const is_sparse = base_blocks > g.top;
    const score_stride: usize = if (base_blocks > 0) base_blocks else 1;
    const ids_stride: usize = (try g.ids()) + 16;

    var positions: [16]i32 = @splat(0);
    var complete: [16]i32 = @splat(@intCast(base_blocks));
    var ends: [16]i32 = @splat(@intCast(p.start));
    var keys: [16]i32 = @splat(0);
    var sparse: [16]i32 = @splat(@intFromBool(is_sparse));
    var tree_mask_buf: [17]u32 = @splat(0);
    tree_mask_buf[0] = @intCast(p.start);
    for (0..p.rows) |r| {
        const depth: usize = @intCast(tree.depths[r]);
        positions[r] = @intCast(p.start + depth);
        keys[r] = @intCast(if (is_sparse)
            g.top * g.ratio + (p.start - base_blocks * g.ratio) + (depth + 1)
        else
            p.start + p.rows);
        tree_mask_buf[1 + r] = tree.masks[r];
    }

    const direct_k = cache_pipe != null;
    const k_dst = if (direct_k) @TypeOf(v[7]){
        .buffer = v[8].buffer,
        .offset = v[8].offset + p.start * g.kv * 256 * 2,
        .len = p.rows * g.kv * 256 * 2,
    } else v[7];

    var e = try session.encoder();
    e.setPipeline(k.pipes[0]);
    bind(e, &.{ v[0], v[1], v[2], v[3], v[5], v[6], k_dst, v[10] }, &.{ 0, 2, 3, 4, 6, 7, 8, 9 });
    ints(e, positions[0..p.rows], 1);
    e.setBytes(std.mem.asBytes(&p.eps), 5);
    e.dispatchGroups(metal.Size.of(1, g.heads + g.kv + g.index_heads, p.rows), metal.Size.of(256, 1, 1));
    if (!direct_k) e.barrier();

    if (cache_pipe) |cp| {
        const ca: CacheArgs = .{
            .rows = @intCast(p.rows),
            .start = @intCast(p.start),
            .kv = @intCast(g.kv),
            .proj_w = @intCast(g.projectionWidth()),
            .index_dim = @intCast(g.index_dim),
            .v_off = @intCast((2 * g.heads + g.kv) * 256),
            .ik_off = @intCast(2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim),
            .write_k = 0,
        };
        e.setPipeline(cp);
        bind(e, &.{ v[0], v[7], v[8], v[9], v[11] }, &.{ 0, 1, 2, 3, 4 });
        e.setBytes(std.mem.asBytes(&ca), 5);
        e.dispatchGroups(metal.Size.of(g.kv + 1, p.rows, 1), metal.Size.of(256, 1, 1));
        e.barrier();
    } else {
        const kv_row = g.kv * 256 * 2;
        try session.copy(v[8].buffer, v[8].offset + p.start * kv_row, v[7].buffer, v[7].offset, p.rows * kv_row);
        for (0..p.rows) |r| {
            const pack_row = v[0].offset + r * g.projectionWidth() * 2;
            try session.copy(v[9].buffer, v[9].offset + (p.start + r) * kv_row, v[0].buffer, pack_row + (2 * g.heads + g.kv) * 256 * 2, kv_row);
            try session.copy(v[11].buffer, v[11].offset + (p.start + r) * g.index_dim * 2, v[0].buffer, pack_row + (2 * (g.heads + g.kv) * 256 + g.index_heads * g.index_dim) * 2, g.index_dim * 2);
        }
        e = try session.encoder();
    }

    if (is_sparse) {
        const sel = k.tree.select_tree orelse return error.Qwen4TreeUnsupported;
        const shape = [_]i32{ @intCast(p.rows), @intCast(score_stride) };
        e.setPipeline(k.pipes[2]);
        bind(e, &.{ v[10], v[12], v[13] }, &.{ 0, 2, 5 });
        ints(e, &.{@intCast(p.rows)}, 1);
        ints(e, &.{@intCast(score_stride)}, 3);
        ints(e, complete[0..p.rows], 4);
        e.dispatchGroups(metal.Size.of((base_blocks + 7) / 8, (p.rows + 7) / 8, 1), metal.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(sel);
        bind(e, &.{ v[13], v[14] }, &.{ 0, 4 });
        ints(e, &shape, 1);
        ints(e, complete[0..p.rows], 2);
        ints(e, ends[0..p.rows], 3);
        e.setBytes(std.mem.sliceAsBytes(&tree.gdn_table), 5);
        e.dispatchGroups(metal.Size.of(p.rows, 1, 1), metal.Size.of(1024, 1, 1));
        e.barrier();
    }

    e.setPipeline(k.tree.parts_tree orelse return error.Qwen4TreeUnsupported);
    bind(e, &.{ v[6], v[8], v[9], v[14], v[15], v[16] }, &.{ 0, 1, 3, 4, 9, 10 });
    ints(e, &.{ 1, @intCast(g.kv), @intCast(p.capacity), 256 }, 2);
    ints(e, &.{ @intCast(p.rows), @intCast(ids_stride) }, 5);
    ints(e, keys[0..p.rows], 6);
    ints(e, sparse[0..p.rows], 7);
    const scale: f32 = 0.0625;
    e.setBytes(std.mem.asBytes(&scale), 8);
    e.setBytes(std.mem.sliceAsBytes(&tree_mask_buf), 11);
    e.dispatchGroups(metal.Size.of(g.heads, p.rows, generation.parts), metal.Size.of(256, 1, 1));
    e.barrier();

    if (merge_pipe) |mp| if (gated_out) |go| {
        const ma: MergeArgs = .{
            .rows = @intCast(p.rows),
            .heads = @intCast(g.heads),
            .parts = @intCast(generation.parts),
            .proj_w = @intCast(g.projectionWidth()),
            .round_mid = round_mid,
        };
        e.setPipeline(mp);
        bind(e, &.{ v[15], v[16], v[0], go }, &.{ 0, 1, 2, 3 });
        e.setBytes(std.mem.asBytes(&ma), 4);
        e.dispatchGroups(metal.Size.of(g.heads, p.rows, 1), metal.Size.of(256, 1, 1));
        e.barrier();
        return;
    };
    e.setPipeline(k.pipes[5]);
    bind(e, &.{ v[15], v[16], v[0], v[17] }, &.{ 0, 1, 2, 3 });
    e.dispatchGroups(metal.Size.of(1, g.heads, p.rows), metal.Size.of(256, 1, 1));
    e.barrier();
}

/// Pool newly completed index blocks [first_pool, first_pool + pool_count) after tree KV compaction.
pub fn encodePoolRange(comptime metal: type, k: anytype, session: anytype, ik_raw: anytype, ik_norm: anytype, rope: anytype, pooled: anytype, first_pool: usize, pool_count: usize, eps: f32) !void {
    if (pool_count == 0) return;
    const g = k.geometry;
    const e = try session.encoder();
    e.setPipeline(k.pipes[1]);
    bind(e, &.{ ik_raw, ik_norm, rope }, &.{ 0, 2, 4 });
    const first: i32 = @intCast(first_pool);
    e.setBytes(std.mem.asBytes(&first), 1);
    e.setBytes(std.mem.asBytes(&eps), 3);
    e.setBuffer(pooled.buffer, pooled.offset + first_pool * g.index_dim * 2, 5);
    e.dispatchGroups(metal.Size.of(1, pool_count, 1), metal.Size.of(128, 1, 1));
    e.barrier();
}
