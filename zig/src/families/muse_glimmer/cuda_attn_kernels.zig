//! Muse-Glimmer-1.5-30B CUDA Split-KV and Tensor-Core FlashAttention-2 launch wrappers.
const cuda = @import("cuda");
const cfg_mod = @import("cuda_config.zig");
const kern = @import("cuda_kernels.zig");

const Dtype = cfg_mod.Dtype;

pub fn launchGqaSplitKvGated(
    o: anytype,
    s: cuda.Stream,
    rows: u32,
    q: u64,
    k_cache: u64,
    v_cache: u64,
    gate: u64,
    out: u64,
    positions: u64,
    part_o: u64,
    part_m: u64,
    part_l: u64,
    q_heads: u32,
    kv_heads: u32,
    kv_slots: u64,
    ring_window: u32,
    splits: u32,
    sm_scale: f32,
    dtype: Dtype,
) !void {
    if (rows == 0) return;
    const group: u32 = q_heads / kv_heads;
    const sub_groups: u32 = (group + 15) >> 4;
    const gx_split: u32 = kv_heads * sub_groups;
    var a1: cuda.Args = .{};
    a1.add(q);
    a1.add(k_cache);
    a1.add(v_cache);
    a1.add(gate);
    a1.add(out);
    a1.add(positions);
    a1.add(part_o);
    a1.add(part_m);
    a1.add(part_l);
    a1.add(@as(i32, @intCast(q_heads)));
    a1.add(@as(i32, @intCast(kv_heads)));
    a1.add(@as(i64, @intCast(kv_slots)));
    a1.add(@as(i32, @intCast(ring_window)));
    a1.add(@as(i32, @intCast(splits)));
    a1.add(sm_scale);
    a1.add(dtype.isFp16());
    try cuda.launch.launch(o.gqa_decode_splitkv, .{ .grid = .{ .x = gx_split, .y = splits, .z = rows }, .block = .{ .x = 256 } }, s, &a1);
    if (splits == 1) return;

    const gx_red: u32 = (q_heads + kern.attn_warps_per_block - 1) / kern.attn_warps_per_block;
    var a2: cuda.Args = .{};
    a2.add(part_o);
    a2.add(part_m);
    a2.add(part_l);
    a2.add(gate);
    a2.add(out);
    a2.add(@as(i32, @intCast(q_heads)));
    a2.add(@as(i32, @intCast(splits)));
    a2.add(dtype.isFp16());
    try cuda.launch.launch(o.gqa_reduce_gated, .{ .grid = .{ .x = gx_red, .y = rows }, .block = .{ .x = kern.attn_threads } }, s, &a2);
}

pub fn launchGqaPrefillFlash(
    o: anytype,
    s: cuda.Stream,
    rows: u32,
    q: u64,
    k_cache: u64,
    v_cache: u64,
    gate: u64,
    out: u64,
    positions: u64,
    q_heads: u32,
    kv_heads: u32,
    kv_slots: u64,
    ring_window: u32,
    sm_scale: f32,
    dtype: Dtype,
) !void {
    if (rows == 0) return;
    const group: u32 = q_heads / kv_heads;
    const sub_groups: u32 = (group + 7) >> 3;
    const gx: u32 = kv_heads * sub_groups;
    const gy: u32 = (rows + 3) >> 2;
    var a: cuda.Args = .{};
    a.add(q);
    a.add(k_cache);
    a.add(v_cache);
    a.add(gate);
    a.add(out);
    a.add(positions);
    a.add(@as(i32, @intCast(rows)));
    a.add(@as(i32, @intCast(q_heads)));
    a.add(@as(i32, @intCast(kv_heads)));
    a.add(@as(i64, @intCast(kv_slots)));
    a.add(@as(i32, @intCast(ring_window)));
    a.add(sm_scale);
    a.add(dtype.isFp16());
    try cuda.launch.launch(o.gqa_prefill_flash, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, s, &a);
}

pub fn launchGqaFlashMma(
    o: anytype,
    s: cuda.Stream,
    rows: u32,
    q: u64,
    k_cache: u64,
    v_cache: u64,
    gate: u64,
    out: u64,
    positions: u64,
    part_o: u64,
    part_m: u64,
    part_l: u64,
    q_heads: u32,
    kv_heads: u32,
    kv_slots: u64,
    ring_window: u32,
    splits: u32,
    sm_scale: f32,
) !void {
    return launchGqaFlashMmaEx(o, s, rows, q, k_cache, v_cache, gate, out, positions, 0, 0, part_o, part_m, part_l, q_heads, kv_heads, kv_slots, ring_window, splits, sm_scale);
}

pub fn launchGqaFlashMmaEx(
    o: anytype,
    s: cuda.Stream,
    rows: u32,
    q: u64,
    k_cache: u64,
    v_cache: u64,
    gate: u64,
    out: u64,
    positions: u64,
    tree_masks: u64,
    tree_base_dev: u64,
    part_o: u64,
    part_m: u64,
    part_l: u64,
    q_heads: u32,
    kv_heads: u32,
    kv_slots: u64,
    ring_window: u32,
    splits: u32,
    sm_scale: f32,
) !void {
    if (rows == 0) return;
    const group: u32 = q_heads / kv_heads;
    const sub_groups: u32 = (group + 3) >> 2;
    const gx: u32 = kv_heads * sub_groups;
    const gy: u32 = (rows + 15) >> 4;
    var a1: cuda.Args = .{};
    a1.add(q);
    a1.add(k_cache);
    a1.add(v_cache);
    a1.add(gate);
    a1.add(out);
    a1.add(part_o);
    a1.add(part_m);
    a1.add(part_l);
    a1.add(positions);
    a1.add(tree_masks);
    a1.add(tree_base_dev);
    a1.add(@as(i32, @intCast(rows)));
    a1.add(@as(i32, @intCast(q_heads)));
    a1.add(@as(i32, @intCast(kv_heads)));
    a1.add(@as(i64, @intCast(kv_slots)));
    a1.add(@as(i32, @intCast(ring_window)));
    a1.add(@as(i32, @intCast(splits)));
    a1.add(sm_scale);
    try cuda.launch.launch(o.gqa_flash_mma, .{ .grid = .{ .x = gx, .y = gy, .z = splits }, .block = .{ .x = 128 } }, s, &a1);
    if (splits == 1) return;

    const gx_red: u32 = (q_heads + kern.attn_warps_per_block - 1) / kern.attn_warps_per_block;
    var a2: cuda.Args = .{};
    a2.add(part_o);
    a2.add(part_m);
    a2.add(part_l);
    a2.add(gate);
    a2.add(out);
    a2.add(@as(i32, @intCast(q_heads)));
    a2.add(@as(i32, @intCast(splits)));
    a2.add(@as(i32, 0));
    try cuda.launch.launch(o.gqa_reduce_gated, .{ .grid = .{ .x = gx_red, .y = rows }, .block = .{ .x = kern.attn_threads } }, s, &a2);
}
