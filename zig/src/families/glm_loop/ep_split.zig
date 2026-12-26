//! Zero-overlap shard-aware EP=2 expert cache setup and owned-job packing for 2x M5 Ultra TB5 RDMA.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const sh = @import("shards.zig");
const ec = @import("expert_cache.zig");

fn locIsRank0(shards: *const sh.Shards, loc: ec.ExpertLoc) bool {
    if (!sh.isRank0EpShard(shards.files.items[loc.gate_w.file_idx].path)) return false;
    if (!sh.isRank0EpShard(shards.files.items[loc.up_w.file_idx].path)) return false;
    if (!sh.isRank0EpShard(shards.files.items[loc.down_w.file_idx].path)) return false;
    if (loc.gate_s) |t| if (!sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    if (loc.up_s) |t| if (!sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    if (loc.down_s) |t| if (!sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    return true;
}

fn locIsRank1(shards: *const sh.Shards, loc: ec.ExpertLoc) bool {
    if (sh.isRank0EpShard(shards.files.items[loc.gate_w.file_idx].path)) return false;
    if (sh.isRank0EpShard(shards.files.items[loc.up_w.file_idx].path)) return false;
    if (sh.isRank0EpShard(shards.files.items[loc.down_w.file_idx].path)) return false;
    if (loc.gate_s) |t| if (sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    if (loc.up_s) |t| if (sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    if (loc.down_s) |t| if (sh.isRank0EpShard(shards.files.items[t.file_idx].path)) return false;
    return true;
}

fn lookupExpert(shards: *const sh.Shards, c: cfg.Config, pfx: []const u8, l: u32, e: usize) !?ec.ExpertLoc {
    var nb: [256]u8 = undefined;
    const w_dt: @import("core_bridge").safetensors.DType = if (c.quant == .mxfp8) .f8_e4m3 else .bf16;
    const gw = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.gate_proj.weight", .{ pfx, l, e })) orelse return null;
    const uw = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.up_proj.weight", .{ pfx, l, e })) orelse return null;
    const dw = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.down_proj.weight", .{ pfx, l, e })) orelse return null;
    try gw.expect(w_dt, &.{ c.moe_inter, c.hidden });
    try uw.expect(w_dt, &.{ c.moe_inter, c.hidden });
    try dw.expect(w_dt, &.{ c.hidden, c.moe_inter });
    var loc: ec.ExpertLoc = .{ .gate_w = gw, .up_w = uw, .down_w = dw };
    if (c.quant == .mxfp8) {
        const gs = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.gate_proj.weight_scale_inv", .{ pfx, l, e })) orelse return null;
        const us = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.up_proj.weight_scale_inv", .{ pfx, l, e })) orelse return null;
        const ds = shards.lookup(try std.fmt.bufPrint(&nb, "{s}.{d}.mlp.experts.{d}.down_proj.weight_scale_inv", .{ pfx, l, e })) orelse return null;
        try gs.expect(.u8, &.{ c.moe_inter, c.hidden / 32 });
        try us.expect(.u8, &.{ c.moe_inter, c.hidden / 32 });
        try ds.expect(.u8, &.{ c.hidden, c.moe_inter / 32 });
        loc.gate_s = gs;
        loc.up_s = us;
        loc.down_s = ds;
    }
    return loc;
}

/// Initialize Rank 0 EP=2 cache: zero-copy mmap Rank-0 shards + compact cross-boundary slab.
pub fn initRank0(gpa: std.mem.Allocator, device: mtl.Device, shards: *sh.Shards, c: cfg.Config) !ec.ExpertCache {
    const layout = try ec.ExpertLayout.init(&c);
    var cache: ec.ExpertCache = .{ .gpa = gpa, .c = c, .layout = layout, .shards = shards };
    errdefer cache.deinit();

    const pfx = if (c.multimodal) "model.language_model.layers" else "model.layers";
    var hi: u32 = c.layers;
    if (c.mtp > 0) {
        var pb: [256]u8 = undefined;
        if (shards.lookup(try std.fmt.bufPrint(&pb, "{s}.{d}.mlp.experts.0.gate_proj.weight", .{ pfx, c.layers })) != null) hi = c.layers + 1;
    }

    var n_cross: usize = 0;
    for (c.dense_layers..hi) |l_us| {
        const l: u32 = @intCast(l_us);
        const arr = try gpa.alloc(ec.ExpertLoc, c.experts);
        cache.locs[l] = arr;
        for (0..c.experts) |e| {
            const loc = (try lookupExpert(shards, c, pfx, l, e)) orelse return error.MissingTensor;
            arr[e] = loc;
            if (!locIsRank1(shards, loc)) {
                cache.ep_owned[l].set(e);
                if (!locIsRank0(shards, loc)) n_cross += 1;
            }
        }
    }

    const cross_bytes = @max(n_cross * @as(usize, layout.slot_bytes), 256);
    const cross_buf = try device.buffer(cross_bytes, mtl.ResourceOptions.shared);
    cache.cross_buf = cross_buf;
    cache.total_gpu_bytes = if (n_cross > 0) n_cross * @as(usize, layout.slot_bytes) else 0;

    var cross_cursor: usize = 0;
    var mmap_bytes: u64 = 0;
    for (c.dense_layers..hi) |l_us| {
        const l: u32 = @intCast(l_us);
        const arr = cache.locs[l];
        var shard_ids: [ec.max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        const jobs = try gpa.alloc(ec.MoeJob, c.experts);
        errdefer gpa.free(jobs);
        @memset(jobs, .{});

        var has_cross = false;
        for (0..c.experts) |e| {
            if (!cache.ep_owned[l].isSet(e)) continue;
            if (!locIsRank0(shards, arr[e])) has_cross = true;
        }

        for (0..c.experts) |e| {
            if (!cache.ep_owned[l].isSet(e)) continue;
            const loc = arr[e];
            if (locIsRank0(shards, loc)) {
                const sgw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.gate_w.file_idx) orelse return error.TooManyShards;
                const suw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.up_w.file_idx) orelse return error.TooManyShards;
                const sdw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.down_w.file_idx) orelse return error.TooManyShards;
                const sgs: u8 = if (loc.gate_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
                const sus: u8 = if (loc.up_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
                const sds: u8 = if (loc.down_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
                jobs[e] = .{
                    .slab_gw_uw = @as(u32, sgw) | (@as(u32, sgs) << 8) | (@as(u32, suw) << 16) | (@as(u32, sus) << 24),
                    .slab_dw = @as(u32, sdw) | (@as(u32, sds) << 8),
                    .gate_w_off = loc.gate_w.file_offset,
                    .gate_s_off = if (loc.gate_s) |t| t.file_offset else 0,
                    .up_w_off = loc.up_w.file_offset,
                    .up_s_off = if (loc.up_s) |t| t.file_offset else 0,
                    .down_w_off = loc.down_w.file_offset,
                    .down_s_off = if (loc.down_s) |t| t.file_offset else 0,
                };
                mmap_bytes += layout.slot_bytes;
            }
        }
        const cross_slot: u32 = @intCast(n_shards);
        if (has_cross and n_shards >= ec.max_slabs) return error.TooManyShards;
        for (0..c.experts) |e| {
            if (!cache.ep_owned[l].isSet(e) or locIsRank0(shards, arr[e])) continue;
            const base_off: u64 = @as(u64, cross_cursor) * @as(u64, layout.slot_bytes);
            try cache.loadExpertInto(arr[e], cross_buf.contents() + @as(usize, @intCast(base_off)));
            cross_cursor += 1;
            jobs[e] = .{
                .slab_gw_uw = cross_slot | (cross_slot << 8) | (cross_slot << 16) | (cross_slot << 24),
                .slab_dw = cross_slot | (cross_slot << 8),
                .gate_w_off = base_off + layout.gate_w_off,
                .gate_s_off = base_off + layout.gate_s_off,
                .up_w_off = base_off + layout.up_w_off,
                .up_s_off = base_off + layout.up_s_off,
                .down_w_off = base_off + layout.down_w_off,
                .down_s_off = base_off + layout.down_s_off,
            };
        }

        var pl: ec.PinnedLayer = .{ .count = @intCast(n_shards + @as(usize, if (has_cross) 1 else 0)), .jobs = jobs };
        for (0..n_shards) |i| pl.bufs[i] = try shards.ensureMapped(device, shard_ids[i]);
        if (has_cross) pl.bufs[n_shards] = cross_buf;
        cache.pinned[l] = pl;
        cache.pinned_layers_count += 1;
    }
    cache.mmap_pinned_bytes = mmap_bytes;
    shards.setNoCache(true);
    return cache;
}

/// Initialize Rank 1 EP=2 cache: zero-copy mmap exclusively Rank-1 shards (all MoE layers).
pub fn initRank1(gpa: std.mem.Allocator, device: mtl.Device, shards: *sh.Shards, c: cfg.Config) !ec.ExpertCache {
    const layout = try ec.ExpertLayout.init(&c);
    var cache: ec.ExpertCache = .{ .gpa = gpa, .c = c, .layout = layout, .shards = shards };
    errdefer cache.deinit();

    const pfx = if (c.multimodal) "model.language_model.layers" else "model.layers";
    const hi: u32 = c.layers + c.mtp;
    var mmap_bytes: u64 = 0;

    for (c.dense_layers..hi) |l_us| {
        const l: u32 = @intCast(l_us);
        var shard_ids: [ec.max_slabs]u16 = undefined;
        var n_shards: usize = 0;
        const jobs = try gpa.alloc(ec.MoeJob, c.experts);
        errdefer gpa.free(jobs);
        @memset(jobs, .{});

        var owned_cnt: u32 = 0;
        for (0..c.experts) |e| {
            const loc = (try lookupExpert(shards, c, pfx, l, e)) orelse continue;
            cache.ep_owned[l].set(e);
            owned_cnt += 1;
            const sgw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.gate_w.file_idx) orelse return error.TooManyShards;
            const suw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.up_w.file_idx) orelse return error.TooManyShards;
            const sdw = ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, loc.down_w.file_idx) orelse return error.TooManyShards;
            const sgs: u8 = if (loc.gate_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
            const sus: u8 = if (loc.up_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
            const sds: u8 = if (loc.down_s) |t| (ec.ExpertCache.findOrAddShard(&shard_ids, &n_shards, t.file_idx) orelse return error.TooManyShards) else 0;
            jobs[e] = .{
                .slab_gw_uw = @as(u32, sgw) | (@as(u32, sgs) << 8) | (@as(u32, suw) << 16) | (@as(u32, sus) << 24),
                .slab_dw = @as(u32, sdw) | (@as(u32, sds) << 8),
                .gate_w_off = loc.gate_w.file_offset,
                .gate_s_off = if (loc.gate_s) |t| t.file_offset else 0,
                .up_w_off = loc.up_w.file_offset,
                .up_s_off = if (loc.up_s) |t| t.file_offset else 0,
                .down_w_off = loc.down_w.file_offset,
                .down_s_off = if (loc.down_s) |t| t.file_offset else 0,
            };
            mmap_bytes += layout.slot_bytes;
        }
        if (owned_cnt == 0) {
            gpa.free(jobs);
            continue;
        }
        var pl: ec.PinnedLayer = .{ .count = @intCast(n_shards), .jobs = jobs };
        for (0..n_shards) |i| pl.bufs[i] = try shards.ensureMapped(device, shard_ids[i]);
        cache.pinned[l] = pl;
        cache.pinned_layers_count += 1;
    }
    cache.mmap_pinned_bytes = mmap_bytes;
    return cache;
}

/// Max rows per EP=2 per-pair RDMA chunk (64 * 8 * 6144 * 2 B = 6 MiB worst-case payload).
pub const ep_chunk_rows: u32 = 64;

/// Pack jobs/pairs for experts owned by this rank, returning count of unique owned experts.
pub fn prepareOwnedJobs(
    cache: *const ec.ExpertCache,
    layer: u32,
    pick: []const u32,
    rows: u32,
    jobs_out: []ec.MoeJob,
    pairs_out: []u32,
) u32 {
    const topk = cache.c.topk;
    const total: usize = @as(usize, rows) * topk;
    const owned = cache.ep_owned[layer];
    var counts: [cfg.max_experts]u32 = @splat(0);
    var unique_e: [cfg.max_experts]u32 = undefined;
    var nu: usize = 0;

    for (0..total) |p| {
        const e = pick[p];
        if (e < cache.c.experts and owned.isSet(e)) {
            if (counts[e] == 0) {
                unique_e[nu] = e;
                nu += 1;
            }
            counts[e] += 1;
        }
    }
    if (nu == 0) return 0;

    const tmpl = cache.pinned[layer].jobs;
    var offsets: [cfg.max_experts]u32 = @splat(0);
    var cur: u32 = 0;
    for (unique_e[0..nu], 0..) |e, ji| {
        offsets[e] = cur;
        var job = tmpl[e];
        job.pair_offset = cur;
        job.count = counts[e];
        jobs_out[ji] = job;
        cur += counts[e];
    }
    for (0..rows) |r| {
        for (0..topk) |k_i| {
            const pair_idx: u32 = @intCast(r * topk + k_i);
            const e = pick[pair_idx];
            if (e < cache.c.experts and owned.isSet(e)) {
                const dst = offsets[e];
                offsets[e] += 1;
                pairs_out[dst] = (@as(u32, @intCast(r)) << 16) | (pair_idx & 0xFFFF);
            }
        }
    }
    return @intCast(nu);
}

/// Count how many (row, k) pairs in `pick` are NOT owned by this rank (i.e. remote EP rank).
pub fn countRemotePairs(cache: *const ec.ExpertCache, layer: u32, pick: []const u32) usize {
    const owned = cache.ep_owned[layer];
    var n: usize = 0;
    for (pick) |e| {
        if (e < cache.c.experts and !owned.isSet(e)) n += 1;
    }
    return n;
}

/// Pack Rank-1 owned routed rows from `routed` [rows*topk, hidden] BF16 into compact `dst`.
pub fn packOwnedPairs(
    cache: *const ec.ExpertCache,
    layer: u32,
    pick: []const u32,
    routed: []const u8,
    dst: []u8,
) !usize {
    const row_bytes: usize = @as(usize, cache.c.hidden) * 2;
    const owned = cache.ep_owned[layer];
    var out_off: usize = 0;
    for (pick, 0..) |e, p| {
        if (e < cache.c.experts and owned.isSet(e)) {
            if (out_off + row_bytes > dst.len) return error.RdmaMsgTooLarge;
            const src_off = p * row_bytes;
            @memcpy(dst[out_off..][0..row_bytes], routed[src_off..][0..row_bytes]);
            out_off += row_bytes;
        }
    }
    return out_off;
}

/// Scatter compact Rank-1 routed rows into Rank-0's non-owned slots of `routed_dst` for exact combine.
pub fn scatterRemotePairs(
    cache: *const ec.ExpertCache,
    layer: u32,
    pick: []const u32,
    src: []const u8,
    routed_dst: []u8,
) !void {
    const row_bytes: usize = @as(usize, cache.c.hidden) * 2;
    const owned = cache.ep_owned[layer];
    var in_off: usize = 0;
    for (pick, 0..) |e, p| {
        if (e < cache.c.experts and !owned.isSet(e)) {
            if (in_off + row_bytes > src.len) return error.RdmaBadResp;
            const dst_off = p * row_bytes;
            @memcpy(routed_dst[dst_off..][0..row_bytes], src[in_off..][0..row_bytes]);
            in_off += row_bytes;
        }
    }
    if (in_off != src.len) return error.RdmaBadResp;
}
