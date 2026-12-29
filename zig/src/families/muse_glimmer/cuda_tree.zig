//! 16-node DFlash-2 candidate draft tree metadata, GPU tree-walk/RoPE/KV-compaction launchers, and parity checks.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const kv_mod = @import("cuda_kv.zig");

pub const max_tree_rows: usize = 16;

pub const TreeParams = extern struct {
    seed: u64 = 0,
    pos0: u64 = 0,
    inv_t: f32 = 0.60,
    noise_w: f32 = 0.0,
    min_prob: f32 = 0.01,
    root_branch: i32 = 6,
    deep_branch: i32 = 4,
    max_nodes: i32 = 15,
};

pub const KvLayerDesc = extern struct {
    k_off: u64,
    v_off: u64,
    kv_slots: i64,
    ring_window: i32,
    pad: i32 = 0,
};

pub const TreeOps = struct {
    rope_kv_write_tree: cuda.Function,
    kv_compact_path: cuda.Function,

    pub fn load(ops_mod: *const cuda.Module) !TreeOps {
        return .{
            .rope_kv_write_tree = try ops_mod.function("tf_mg_rope_neox_kv_write_tree"),
            .kv_compact_path = try ops_mod.function("tf_mg_kv_compact_path"),
        };
    }

    pub fn launchRopeKvWriteTree(
        o: *const TreeOps,
        s: cuda.Stream,
        rows: u32,
        q_io: u64,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        rope_pos: u64,
        kv_base_dev: u64,
        inv_freq: u64,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        kv_slots: u64,
        ring_window: u32,
        qk_scale: f32,
        eps: f32,
        dtype: cfg_mod.Dtype,
    ) !void {
        if (rows == 0) return;
        const half: u32 = head_dim >> 1;
        var a: cuda.Args = .{};
        a.add(q_io);
        a.add(k_in);
        a.add(v_in);
        a.add(k_cache);
        a.add(v_cache);
        a.add(rope_pos);
        a.add(kv_base_dev);
        a.add(inv_freq);
        a.add(@as(i32, @intCast(q_heads)));
        a.add(@as(i32, @intCast(kv_heads)));
        a.add(@as(i32, @intCast(head_dim)));
        a.add(@as(i64, @intCast(kv_slots)));
        a.add(@as(i32, @intCast(ring_window)));
        a.add(qk_scale);
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.rope_kv_write_tree, .{ .grid = .{ .x = q_heads + kv_heads, .y = rows }, .block = .{ .x = half } }, s, &a);
    }

    pub fn launchKvCompactPath(
        o: *const TreeOps,
        s: cuda.Stream,
        stream_base: u64,
        layers_dev: u64,
        n_layers: u32,
        kv_base: u64,
        path_nibbles: u64,
        kept_len: u32,
        kv_elems: u32,
    ) !void {
        if (kept_len <= 1 or n_layers == 0) return;
        var a: cuda.Args = .{};
        a.add(stream_base);
        a.add(layers_dev);
        a.add(@as(i64, @intCast(kv_base)));
        a.add(path_nibbles);
        a.add(@as(i32, @intCast(kept_len)));
        a.add(@as(i32, @intCast(kv_elems)));
        try cuda.launch.launch(o.kv_compact_path, .{ .grid = .{ .x = n_layers }, .block = .{ .x = 256 } }, s, &a);
    }
};

pub fn buildLayerDescs(gpa: std.mem.Allocator, kv: *const kv_mod.KvCache) ![]KvLayerDesc {
    const out = try gpa.alloc(KvLayerDesc, kv.config.layers);
    for (0..kv.config.layers) |li| {
        const pl = kv.plan.per_layer[li];
        out[li] = .{
            .k_off = pl.k_offset,
            .v_off = pl.v_offset,
            .kv_slots = @intCast(pl.slots),
            .ring_window = @intCast(kv.ringWindowForLayer(li)),
        };
    }
    return out;
}

/// Build GPU TreeParams from stream sampling state without Gumbel noise (target verification runs keyed draws).
pub fn makeParams(pos0: u64, sampling: ?lanes.Sampling, max_nodes: usize) TreeParams {
    var pr: TreeParams = .{
        .pos0 = pos0,
        .max_nodes = @intCast(@min(max_nodes, max_tree_rows - 1)),
    };
    if (sampling) |smp| if (smp.temperature > 0.0) {
        pr.seed = smp.seed;
        pr.inv_t = @floatCast(1.0 / @max(smp.temperature, 1e-6));
        pr.noise_w = 0.0;
    };
    return pr;
}

/// True iff draft-level `parents` (0..n-1, -1 = child of pending root) forms a single linear chain.
pub fn isChainDraftParents(parents: []const i32) bool {
    for (parents, 0..) |p, i| {
        if (p != @as(i32, @intCast(i)) - 1) return false;
    }
    return true;
}

/// True iff `path` is already a contiguous prefix [0, 1, ..., L-1].
pub fn isContiguousPath(path: []const u32) bool {
    for (path, 0..) |r, i| if (r != i) return false;
    return true;
}

/// Validate a tree's kept path (strictly ascending, starting at 0, <= 16 rows) and pack 4-bit nibbles.
pub fn packPathNibbles(path: []const u32, max_rows: usize) !u64 {
    if (path.len == 0 or path.len > max_tree_rows or path.len > max_rows) return error.BadWindow;
    if (path[0] != 0) return error.BadWindow;
    var nibs: u64 = 0;
    var prev: u32 = 0;
    for (path, 0..) |r, i| {
        if (r >= max_rows or r >= max_tree_rows) return error.BadWindow;
        if (i > 0 and r <= prev) return error.BadWindow;
        nibs |= (@as(u64, r & 0xF) << @intCast(i * 4));
        prev = r;
    }
    return nibs;
}

/// Validate `window_parents` (rows 0..n-1, row 0 = -1) and compute per-row RoPE positions and 16-bit ancestor masks.
pub fn buildTreeMeta(
    base_pos: u64,
    window_parents: []const i32,
    out_rope_pos: []i64,
    out_masks: []u16,
) !void {
    const n = window_parents.len;
    if (n == 0 or n > max_tree_rows or out_rope_pos.len < n or out_masks.len < n) return error.BadWindow;
    if (window_parents[0] != -1) return error.BadWindow;
    var depths: [max_tree_rows]u32 = @splat(0);
    out_rope_pos[0] = @intCast(base_pos);
    out_masks[0] = 1;
    for (1..n) |r| {
        const p = window_parents[r];
        if (p < 0 or @as(usize, @intCast(p)) >= r) return error.BadWindow;
        const pu: usize = @intCast(p);
        depths[r] = depths[pu] + 1;
        out_rope_pos[r] = @intCast(base_pos + depths[r]);
        out_masks[r] = out_masks[pu] | (@as(u16, 1) << @intCast(r));
    }
}

pub fn launchTreeWalk(
    func: cuda.Function,
    s: cuda.Stream,
    uv: u64,
    ui: u64,
    sg_h: u64,
    pred_cb: u64,
    succ_cb: u64,
    anchor_dev: u64,
    params_dev: u64,
    out_drafts: u64,
    out_parents: u64,
    slots: u32,
    rank: u32,
    top: u32,
    vocab: u32,
) !void {
    var a: cuda.Args = .{};
    a.add(uv);
    a.add(ui);
    a.add(sg_h);
    a.add(pred_cb);
    a.add(succ_cb);
    a.add(anchor_dev);
    a.add(params_dev);
    a.add(out_drafts);
    a.add(out_parents);
    a.add(@as(i32, @intCast(slots)));
    a.add(@as(i32, @intCast(rank)));
    a.add(@as(i32, @intCast(top)));
    a.add(@as(i32, @intCast(vocab)));
    try cuda.launch.launch(func, .{ .grid = .{ .x = 1 }, .block = .{ .x = 256 } }, s, &a);
}

pub fn launchTapsCompact(
    func: cuda.Function,
    s: cuda.Stream,
    taps_buf: u64,
    path_nibbles: u64,
    kept_len: u32,
    row_elems: u32,
) !void {
    if (kept_len <= 1) return;
    const stride_u2: u32 = row_elems >> 2;
    const gx: u32 = (stride_u2 + 255) >> 8;
    var a: cuda.Args = .{};
    a.add(taps_buf);
    a.add(path_nibbles);
    a.add(@as(i32, @intCast(kept_len)));
    a.add(@as(i32, @intCast(row_elems)));
    try cuda.launch.launch(func, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, s, &a);
}

pub const df_window_costs = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 11.70 },  .{ .width = 2, .ms = 11.71 },  .{ .width = 3, .ms = 11.72 },   .{ .width = 4, .ms = 11.73 },
    .{ .width = 5, .ms = 11.74 },  .{ .width = 6, .ms = 11.75 },  .{ .width = 7, .ms = 11.76 },   .{ .width = 8, .ms = 11.77 },
    .{ .width = 9, .ms = 11.78 },  .{ .width = 10, .ms = 11.79 }, .{ .width = 11, .ms = 11.80 },  .{ .width = 12, .ms = 11.81 },
    .{ .width = 13, .ms = 11.82 }, .{ .width = 14, .ms = 11.83 }, .{ .width = 15, .ms = 11.84 },  .{ .width = 16, .ms = 11.85 },
    .{ .width = 32, .ms = 34.90 }, .{ .width = 64, .ms = 37.90 }, .{ .width = 128, .ms = 60.50 },
};

/// A ModelOpt NVFP4 target's forward ms by total rows (sm_121); 17 and 33 start the 32 and 64-row tiles.
const nvfp4_timed = [_]lanes.config.Cost{
    .{ .width = 1, .ms = 69.5 },  .{ .width = 16, .ms = 72.4 }, .{ .width = 17, .ms = 77.4 },
    .{ .width = 32, .ms = 79.6 }, .{ .width = 33, .ms = 87.0 }, .{ .width = 64, .ms = 92.2 },
};

/// nvfp4_timed with every width of a lone 16-row block filled in.
pub const nvfp4_window_costs = blk: {
    const one, const block = nvfp4_timed[0..2].*;
    var out: [block.width + nvfp4_timed.len - 2]lanes.config.Cost = undefined;
    for (out[0..block.width], 0..) |*c, i| {
        c.* = .{ .width = i + 1, .ms = one.ms + (block.ms - one.ms) * @as(f64, i) / @as(f64, block.width - 1) };
    }
    out[block.width..].* = nvfp4_timed[2..].*;
    break :blk out;
};

/// The target's forward ms by window width for windows of at most `cap` rows beside a drafter of `block` rows.
pub fn windowCosts(nvfp4: bool, cap: usize, block: usize) []const lanes.config.Cost {
    const table: []const lanes.config.Cost = if (nvfp4) &nvfp4_window_costs else &df_window_costs;
    return if (cap > block) table else table[0..@min(block, cap)];
}

pub const df_prior = [_]f64{
    0.92, 0.86, 0.80, 0.74, 0.68, 0.62, 0.56, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.16,
};

pub fn dupeHeldTree(gpa: std.mem.Allocator, is_tree: bool, held: []const u32, parents: []const i32) !?lanes.stream.Held {
    if (!is_tree or held.len == 0) return null;
    const toks = try gpa.dupe(u32, held);
    errdefer gpa.free(toks);
    const pars = try gpa.dupe(i32, parents);
    return .{ .count = @intCast(held.len), .tokens = toks, .parents = pars };
}
