// Streaming EXL3 and FITQ 2.0 (fq3 dense, fq2p5 MoE) weight loader for CUDA NemoChonk.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("../config.zig");
const shards_mod = @import("shards.zig");
const ktypes = @import("kernel_types.zig");
const wt = @import("weight_types.zig");
const fq2 = @import("weights_fq2.zig");

pub const StemKind = fq2.StemKind;
pub const ValidActiveI = fq2.ValidActiveI;
pub const validateActiveI = fq2.validateActiveI;
pub const checkFusedStemKinds = fq2.checkFusedStemKinds;
pub const validateFq2StreamShape = fq2.validateFq2StreamShape;
pub const pairWordsTile = fq2.pairWordsTile;
pub const pairWordsBufferInPlace = fq2.pairWordsBufferInPlace;
pub const checkedExpertSlabBytesEx = fq2.checkedExpertSlabBytesEx;
const checkedAlign256 = fq2.checkedAlign256;

const Driver = cuda.Driver;
const Stream = cuda.Stream;
const DeviceBuffer = cuda.DeviceBuffer;
const HostBuffer = cuda.HostBuffer;
const Shards = shards_mod.Shards;
const Config = config.Config;
const Owned = wt.Owned;

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn align256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

// Compute checked aligned byte size for one pruned EXL3 expert inside the device slab.
pub fn checkedExpertSlabBytes(latent: u32, padded: u32, tile_b: usize) !usize {
    return fq2.checkedExpertSlabBytesEx(latent, padded, tile_b, 2);
}

// Reject mixed EXL3 / non-EXL3 FFN pairs (W1/W2 or shared_experts W1/W2) cleanly at load time.
pub fn validateFfnPair(w1_exl3: bool, w2_exl3: bool) !void {
    if (w1_exl3 != w2_exl3) return error.MixedExl3FfnPair;
}

// Verify every stem in a fused EXL3 projection group has an identical FP16 `.suh` input transform.
pub fn loadValidatedSharedSuh(shards: *const Shards, stems: []const []const u8, K: u32, out_suh: []u8, tmp_suh: []u8) !void {
    if (stems.len == 0 or out_suh.len != @as(usize, K) * 2 or tmp_suh.len != out_suh.len) return error.TensorShape;
    var b: [192]u8 = undefined;
    const su0 = try shards.get(try fmt(&b, "{s}.suh", .{stems[0]}), .f16, &.{K});
    try shards.readRangeSingle(su0.shard, su0.offset, out_suh);
    for (stems[1..]) |stem| {
        const su = try shards.get(try fmt(&b, "{s}.suh", .{stem}), .f16, &.{K});
        try shards.readRangeSingle(su.shard, su.offset, tmp_suh);
        if (!std.mem.eql(u8, out_suh, tmp_suh)) return error.Exl3TransformMismatch;
    }
}

// Verify every local routed expert [e_lo, e_lo + e_count) shares an identical FP16 `w1.suh` input transform.
pub fn loadValidatedExpertSuh(shards: *const Shards, prefix: []const u8, e_lo: u32, e_count: u32, latent: u32, out_suh: []u8, tmp_suh: []u8) !void {
    if (e_count == 0 or out_suh.len != @as(usize, latent) * 2 or tmp_suh.len != out_suh.len) return error.TensorShape;
    var b: [192]u8 = undefined;
    const su0 = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.suh", .{ prefix, e_lo }), .f16, &.{latent});
    try shards.readRangeSingle(su0.shard, su0.offset, out_suh);
    for (1..e_count) |li| {
        const ei = e_lo + @as(u32, @intCast(li));
        const su = try shards.get(try fmt(&b, "{s}.experts.{d}.w1.suh", .{ prefix, ei }), .f16, &.{latent});
        try shards.readRangeSingle(su.shard, su.offset, tmp_suh);
        if (!std.mem.eql(u8, out_suh, tmp_suh)) return error.Exl3TransformMismatch;
    }
}

fn uploadBytes(d: *const Driver, stream: Stream, dst_ptr: u64, src: []const u8, h_stage: HostBuffer) !void {
    const cap = h_stage.bytes.len;
    var done: usize = 0;
    errdefer if (done > 0) stream.synchronize() catch {};
    while (done < src.len) {
        const ch = @min(cap, src.len - done);
        if (done > 0) try stream.synchronize();
        @memcpy(h_stage.bytes[0..ch], src[done..][0..ch]);
        try d.check(d.api.cuMemcpyHtoDAsync_v2(dst_ptr + done, h_stage.bytes.ptr, ch, stream.handle), "cuMemcpyHtoDAsync");
        done += ch;
    }
    if (src.len > 0) try stream.synchronize();
}

/// Try to load a single EXL3 or FITQ 2.0 (fq3) dense weight, optionally sliced on 128-aligned N/K.
pub fn tryLoadDenseSlice(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    shards: *const Shards,
    owned: *Owned,
    h_stage: HostBuffer,
    stem: []const u8,
    full_N: u32,
    full_K: u32,
    n_off: u32,
    n_len: u32,
    k_off: u32,
    k_len: u32,
) !?ktypes.Exl3DenseWeight {
    std.debug.assert(n_off % 128 == 0 and n_len % 128 == 0);
    std.debug.assert(k_off % 128 == 0 and k_len % 128 == 0);
    var b: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    const probed = (try fq2.probeQuantTensor(
        shards,
        try fmt(&b, "{s}.trellis", .{stem}),
        try fmt(&b2, "{s}.fq2_streams", .{stem}),
    )) orelse return null;
    const tr_loc = probed.loc;
    const is_fq2 = probed.is_fq2;
    const bits: u8 = if (is_fq2)
        try fq2.validateFq2StreamShape(tr_loc.rank, tr_loc.shape, full_N, full_K, false)
    else blk: {
        if (tr_loc.rank != 3 or tr_loc.shape[0] != full_K / 16 or tr_loc.shape[1] != full_N / 16) return error.TensorShape;
        break :blk switch (tr_loc.shape[2]) {
            64 => 4,
            48 => 3,
            else => return error.TensorShape,
        };
    };
    const tile_b: usize = @as(usize, tr_loc.shape[2]) * (if (is_fq2) @as(usize, 4) else 2);
    const su_loc = try shards.get(try fmt(&b, "{s}.suh", .{stem}), .f16, &.{full_K});
    const sv_loc = try shards.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{full_N});
    const full_nt: usize = full_N / 16;
    const kt0: usize = k_off / 16;
    const kt_len: usize = k_len / 16;
    const nt0: usize = n_off / 16;
    const nt_len: usize = n_len / 16;

    const tr_bytes = kt_len * nt_len * tile_b;
    const host_tr = try gpa.alloc(u8, tr_bytes);
    defer gpa.free(host_tr);

    if (n_off == 0 and n_len == full_N) {
        const byte_off = kt0 * full_nt * tile_b;
        try shards.readRange(tr_loc.shard, tr_loc.offset + byte_off, host_tr);
    } else {
        const row_full_b = full_nt * tile_b;
        const row_sub_b = nt_len * tile_b;
        const col_b = nt0 * tile_b;
        const full_band = try gpa.alloc(u8, kt_len * row_full_b);
        defer gpa.free(full_band);
        try shards.readRange(tr_loc.shard, tr_loc.offset + kt0 * row_full_b, full_band);
        for (0..kt_len) |kt| {
            @memcpy(host_tr[kt * row_sub_b ..][0..row_sub_b], full_band[kt * row_full_b + col_b ..][0..row_sub_b]);
        }
    }
    if (is_fq2) fq2.pairWordsBufferInPlace(host_tr, 24, 16);

    const host_su = try gpa.alloc(u8, @as(usize, k_len) * 2);
    defer gpa.free(host_su);
    try shards.readRangeSingle(su_loc.shard, su_loc.offset + @as(u64, k_off) * 2, host_su);

    const host_sv = try gpa.alloc(u8, @as(usize, n_len) * 2);
    defer gpa.free(host_sv);
    try shards.readRangeSingle(sv_loc.shard, sv_loc.offset + @as(u64, n_off) * 2, host_sv);

    var srow_ref: ktypes.Ref = .{};
    if (is_fq2) {
        const sr_loc = try shards.get(try fmt(&b, "{s}.fq2_srow", .{stem}), .f32, &.{full_N});
        const host_sr = try gpa.alloc(u8, @as(usize, n_len) * 4);
        defer gpa.free(host_sr);
        try shards.readRangeSingle(sr_loc.shard, sr_loc.offset + @as(u64, n_off) * 4, host_sr);
        const sr_sl = try owned.allocSlice(host_sr.len);
        try uploadBytes(d, stream, sr_sl.ptr, host_sr, h_stage);
        srow_ref = .{ .ptr = sr_sl.ptr };
    }

    const tr_sl = try owned.allocSlice(tr_bytes);
    const su_sl = try owned.allocSlice(host_su.len);
    const sv_sl = try owned.allocSlice(host_sv.len);
    try uploadBytes(d, stream, tr_sl.ptr, host_tr, h_stage);
    try uploadBytes(d, stream, su_sl.ptr, host_su, h_stage);
    try uploadBytes(d, stream, sv_sl.ptr, host_sv, h_stage);

    return .{
        .trellis = .{ .ptr = tr_sl.ptr },
        .suh = .{ .ptr = su_sl.ptr },
        .svh = .{ .ptr = sv_sl.ptr },
        .srow = srow_ref,
        .N = n_len,
        .K = k_len,
        .ks = @as(u64, nt_len) * tile_b,
        .ns = tile_b,
        .bits = bits,
    };
}

/// Try to load and fuse multiple EXL3 or FITQ 2.0 dense projections sharing suh[K] along N.
pub fn tryLoadFusedDenseSlices(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    shards: *const Shards,
    owned: *Owned,
    h_stage: HostBuffer,
    stems: []const []const u8,
    full_ns: []const u32,
    n_offs: []const u32,
    n_lens: []const u32,
    K: u32,
) !?ktypes.Exl3DenseWeight {
    if (stems.len == 0 or stems.len > 8) return error.TensorShape;
    var b: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    var kinds: [8]StemKind = undefined;
    var tr0: shards_mod.TensorLoc = undefined;
    for (stems, 0..) |stem, idx| {
        const p = try fq2.probeQuantTensor(
            shards,
            try fmt(&b, "{s}.trellis", .{stem}),
            try fmt(&b2, "{s}.fq2_streams", .{stem}),
        );
        if (p) |pr| {
            kinds[idx] = if (pr.is_fq2) .fq2 else .exl3;
            if (idx == 0) tr0 = pr.loc;
        } else {
            kinds[idx] = .none;
        }
    }
    const kind = try fq2.checkFusedStemKinds(kinds[0..stems.len]);
    if (kind == .none) return null;
    const is_fq2 = (kind == .fq2);
    const tile_w: u32 = tr0.shape[2];
    const bits: u8 = if (is_fq2)
        try fq2.validateFq2StreamShape(tr0.rank, tr0.shape, full_ns[0], K, false)
    else blk: {
        if (tr0.rank != 3 or tr0.shape[0] != K / 16 or tr0.shape[1] != full_ns[0] / 16) return error.TensorShape;
        break :blk switch (tile_w) {
            64 => 4,
            48 => 3,
            else => return error.TensorShape,
        };
    };
    const tile_b: usize = @as(usize, tile_w) * (if (is_fq2) @as(usize, 4) else 2);
    const host_su = try gpa.alloc(u8, @as(usize, K) * 2);
    defer gpa.free(host_su);
    const tmp_su = try gpa.alloc(u8, @as(usize, K) * 2);
    defer gpa.free(tmp_su);
    try loadValidatedSharedSuh(shards, stems, K, host_su, tmp_su);

    var sum_n: u32 = 0;
    for (n_lens) |n| {
        std.debug.assert(n % 128 == 0);
        sum_n += n;
    }
    const k_tiles: usize = K / 16;
    const total_nt: usize = sum_n / 16;
    const cat_tr = try gpa.alloc(u8, k_tiles * total_nt * tile_b);
    defer gpa.free(cat_tr);
    const cat_sv = try gpa.alloc(u8, @as(usize, sum_n) * 2);
    defer gpa.free(cat_sv);
    const cat_sr: []u8 = if (is_fq2) try gpa.alloc(u8, @as(usize, sum_n) * 4) else &.{};
    defer if (is_fq2) gpa.free(cat_sr);

    var n_cur: usize = 0;
    for (stems, full_ns, n_offs, n_lens, 0..) |stem, full_n, n_off, n_len, idx| {
        std.debug.assert(n_off % 128 == 0);
        const tr = if (idx == 0) tr0 else if (is_fq2)
            try shards.get(try fmt(&b, "{s}.fq2_streams", .{stem}), .i32, &.{ K / 16, full_n / 16, tile_w })
        else
            try shards.get(try fmt(&b, "{s}.trellis", .{stem}), .i16, &.{ K / 16, full_n / 16, tile_w });
        const sv = try shards.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{full_n});

        const full_nt: usize = full_n / 16;
        const sub_nt: usize = n_len / 16;
        const nt0: usize = n_off / 16;
        const row_full_b = full_nt * tile_b;
        const row_sub_b = sub_nt * tile_b;
        const row_dst_b = total_nt * tile_b;
        const dst_col_b = (n_cur / 16) * tile_b;

        const raw_tr = try gpa.alloc(u8, tr.bytes);
        defer gpa.free(raw_tr);
        try shards.readRange(tr.shard, tr.offset, raw_tr);
        for (0..k_tiles) |kt| {
            @memcpy(
                cat_tr[kt * row_dst_b + dst_col_b ..][0..row_sub_b],
                raw_tr[kt * row_full_b + nt0 * tile_b ..][0..row_sub_b],
            );
        }
        try shards.readRangeSingle(sv.shard, sv.offset + @as(u64, n_off) * 2, cat_sv[n_cur * 2 ..][0 .. @as(usize, n_len) * 2]);
        if (is_fq2) {
            const sr = try shards.get(try fmt(&b, "{s}.fq2_srow", .{stem}), .f32, &.{full_n});
            try shards.readRangeSingle(sr.shard, sr.offset + @as(u64, n_off) * 4, cat_sr[n_cur * 4 ..][0 .. @as(usize, n_len) * 4]);
        }
        n_cur += n_len;
    }
    if (is_fq2) fq2.pairWordsBufferInPlace(cat_tr, 24, 16);

    const tr_sl = try owned.allocSlice(cat_tr.len);
    const su_sl = try owned.allocSlice(host_su.len);
    const sv_sl = try owned.allocSlice(cat_sv.len);
    try uploadBytes(d, stream, tr_sl.ptr, cat_tr, h_stage);
    try uploadBytes(d, stream, su_sl.ptr, host_su, h_stage);
    try uploadBytes(d, stream, sv_sl.ptr, cat_sv, h_stage);

    var srow_ref: ktypes.Ref = .{};
    if (is_fq2) {
        const sr_sl = try owned.allocSlice(cat_sr.len);
        try uploadBytes(d, stream, sr_sl.ptr, cat_sr, h_stage);
        srow_ref = .{ .ptr = sr_sl.ptr };
    }

    return .{
        .trellis = .{ .ptr = tr_sl.ptr },
        .suh = .{ .ptr = su_sl.ptr },
        .svh = .{ .ptr = sv_sl.ptr },
        .srow = srow_ref,
        .N = sum_n,
        .K = K,
        .ks = @as(u64, total_nt) * tile_b,
        .ns = tile_b,
        .bits = bits,
    };
}

/// Try to load a dead-neuron-pruned EXL3 or FITQ 2.0 (fq2p5) MoE layer for [e_lo, e_lo + e_count).
pub fn tryLoadMoeEp(
    gpa: std.mem.Allocator,
    d: *const Driver,
    stream: Stream,
    c: *const Config,
    prefix: []const u8,
    shards: *const Shards,
    owned: *Owned,
    h_stage: HostBuffer,
    rank: u32,
    world: u32,
) !?ktypes.Exl3MoeWeight {
    var b: [192]u8 = undefined;
    var b2: [192]u8 = undefined;
    const E: u32 = c.experts;
    const L: usize = c.latent;
    if (world == 0 or rank >= world or E == 0) return error.TensorShape;
    const act_loc = (try shards.getOptional(try fmt(&b, "{s}.experts.active_i", .{prefix}), .i32, &.{E})) orelse return null;
    if (c.latent < 128 or c.latent % 128 != 0 or c.moe_inter < 128 or c.moe_inter % 128 != 0) {
        return error.InvalidExl3ActiveInter;
    }

    const e_per = E / world;
    const e_lo: u32 = rank * e_per;
    const e_count: u32 = if (rank + 1 == world) (E - e_lo) else e_per;
    if (e_count == 0) return error.TensorShape;

    const act_raw = try gpa.alloc(u8, @as(usize, E) * 4);
    defer gpa.free(act_raw);
    try shards.readRangeSingle(act_loc.shard, act_loc.offset, act_raw);

    const active_arr = try gpa.alloc(u32, e_count);
    defer gpa.free(active_arr);
    const padded_arr = try gpa.alloc(u32, e_count);
    defer gpa.free(padded_arr);

    const e0_v = try validateActiveI(act_raw[@as(usize, e_lo) * 4 ..][0..4], c.moe_inter);
    const probed = (try fq2.probeQuantTensor(
        shards,
        try fmt(&b, "{s}.experts.{d}.w1.trellis", .{ prefix, e_lo }),
        try fmt(&b2, "{s}.experts.{d}.w1.fq2_streams", .{ prefix, e_lo }),
    )) orelse return null;
    const probe_loc = probed.loc;
    const is_fq2 = probed.is_fq2;
    const tile_w: u32 = probe_loc.shape[2];
    const bits: u8 = if (is_fq2)
        try fq2.validateFq2StreamShape(probe_loc.rank, probe_loc.shape, e0_v.padded, c.latent, true)
    else blk: {
        if (probe_loc.rank != 3 or probe_loc.shape[0] != c.latent / 16 or probe_loc.shape[1] != e0_v.padded / 16) return error.TensorShape;
        break :blk switch (tile_w) {
            64 => 4,
            48 => 3,
            else => return error.TensorShape,
        };
    };
    const tile_b: usize = @as(usize, tile_w) * (if (is_fq2) @as(usize, 4) else 2);
    const pair_b: usize = tile_b * 2;
    const sv_elem_b: usize = if (is_fq2) 4 else 2;

    var max_padded: u32 = 128;
    var slab_bytes: usize = 0;
    for (0..e_count) |li| {
        const ei = e_lo + @as(u32, @intCast(li));
        const v = try validateActiveI(act_raw[@as(usize, ei) * 4 ..][0..4], c.moe_inter);
        active_arr[li] = v.active;
        padded_arr[li] = v.padded;
        if (v.padded > max_padded) max_padded = v.padded;
        const expert_bytes = try fq2.checkedExpertSlabBytesEx(c.latent, v.padded, tile_b, sv_elem_b);
        slab_bytes = try std.math.add(usize, slab_bytes, expert_bytes);
    }

    const host_su = try gpa.alloc(u8, L * 2);
    defer gpa.free(host_su);
    const tmp_su = try gpa.alloc(u8, L * 2);
    defer gpa.free(tmp_su);
    try loadValidatedExpertSuh(shards, prefix, e_lo, e_count, c.latent, host_su, tmp_su);
    const su_sl = try owned.allocSlice(host_su.len);
    try uploadBytes(d, stream, su_sl.ptr, host_su, h_stage);

    var slab = try DeviceBuffer.alloc(d, try checkedAlign256(slab_bytes));
    errdefer slab.free();

    const descs = try gpa.alloc(ktypes.Exl3ExpertDesc, e_count);
    defer gpa.free(descs);

    const l_tiles: usize = L / 16;
    const l_pairs: usize = l_tiles / 2;
    const max_tr_b = l_tiles * (@as(usize, max_padded) / 16) * tile_b;
    const raw_buf = try gpa.alloc(u8, max_tr_b);
    defer gpa.free(raw_buf);
    const rep_buf = try gpa.alloc(u8, max_tr_b);
    defer gpa.free(rep_buf);
    const vec_buf = try gpa.alloc(u8, @max(@as(usize, max_padded), L) * sv_elem_b);
    defer gpa.free(vec_buf);

    var off: usize = 0;
    var last_shard: ?u32 = null;
    for (0..e_count) |li| {
        const e_u32: u32 = e_lo + @as(u32, @intCast(li));
        const act = active_arr[li];
        const pad: usize = padded_arr[li];
        const p_tiles: usize = pad / 16;
        const p_pairs: usize = p_tiles / 2;

        // 1. Pair-repack w1 [L/16, pad/16, tile_b] -> [pad/32, L/16, pair_b]
        const w1_tr = if (is_fq2)
            try shards.get(try fmt(&b, "{s}.experts.{d}.w1.fq2_streams", .{ prefix, e_u32 }), .i32, &.{ c.latent / 16, @intCast(p_tiles), tile_w })
        else
            try shards.get(try fmt(&b, "{s}.experts.{d}.w1.trellis", .{ prefix, e_u32 }), .i16, &.{ c.latent / 16, @intCast(p_tiles), tile_w });
        if (last_shard) |prev| if (prev != w1_tr.shard) shards.dropShardCache(prev);
        last_shard = w1_tr.shard;
        try shards.readRange(w1_tr.shard, w1_tr.offset, raw_buf[0..w1_tr.bytes]);
        if (is_fq2) fq2.pairWordsBufferInPlace(raw_buf[0..w1_tr.bytes], 20, 20);
        const o_w1_tr = off;
        const w1_src_ks = p_tiles * tile_b;
        const w1_dst_ns = l_tiles * pair_b;
        for (0..p_pairs) |np| for (0..l_tiles) |kt| {
            @memcpy(rep_buf[np * w1_dst_ns + kt * pair_b ..][0..pair_b], raw_buf[kt * w1_src_ks + np * pair_b ..][0..pair_b]);
        };
        try uploadBytes(d, stream, slab.ptr + o_w1_tr, rep_buf[0..w1_tr.bytes], h_stage);
        off = align256(o_w1_tr + w1_tr.bytes);

        // 2. Pair-repack w2 [pad/16, L/16, tile_b] -> [L/32, pad/16, pair_b]
        const w2_tr = if (is_fq2)
            try shards.get(try fmt(&b, "{s}.experts.{d}.w2.fq2_streams", .{ prefix, e_u32 }), .i32, &.{ @intCast(p_tiles), c.latent / 16, tile_w })
        else
            try shards.get(try fmt(&b, "{s}.experts.{d}.w2.trellis", .{ prefix, e_u32 }), .i16, &.{ @intCast(p_tiles), c.latent / 16, tile_w });
        try shards.readRange(w2_tr.shard, w2_tr.offset, raw_buf[0..w2_tr.bytes]);
        if (is_fq2) fq2.pairWordsBufferInPlace(raw_buf[0..w2_tr.bytes], 20, 20);
        const o_w2_tr = off;
        const w2_src_ks = l_tiles * tile_b;
        const w2_dst_ns = p_tiles * pair_b;
        for (0..l_pairs) |np| for (0..p_tiles) |kt| {
            @memcpy(rep_buf[np * w2_dst_ns + kt * pair_b ..][0..pair_b], raw_buf[kt * w2_src_ks + np * pair_b ..][0..pair_b]);
        };
        try uploadBytes(d, stream, slab.ptr + o_w2_tr, rep_buf[0..w2_tr.bytes], h_stage);
        off = align256(o_w2_tr + w2_tr.bytes);

        // 3. w1.svh (or fq2_svh f32), w2.suh, w2.svh (or fq2_svh f32)
        const w1_sv = if (is_fq2)
            try shards.get(try fmt(&b, "{s}.experts.{d}.w1.fq2_svh", .{ prefix, e_u32 }), .f32, &.{@intCast(pad)})
        else
            try shards.get(try fmt(&b, "{s}.experts.{d}.w1.svh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w1_sv = off;
        try shards.readRangeSingle(w1_sv.shard, w1_sv.offset, vec_buf[0..w1_sv.bytes]);
        try uploadBytes(d, stream, slab.ptr + o_w1_sv, vec_buf[0..w1_sv.bytes], h_stage);
        off = align256(o_w1_sv + w1_sv.bytes);

        const w2_su = try shards.get(try fmt(&b, "{s}.experts.{d}.w2.suh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w2_su = off;
        try shards.readRangeSingle(w2_su.shard, w2_su.offset, vec_buf[0..w2_su.bytes]);
        try uploadBytes(d, stream, slab.ptr + o_w2_su, vec_buf[0..w2_su.bytes], h_stage);
        off = align256(o_w2_su + w2_su.bytes);

        const w2_sv = if (is_fq2)
            try shards.get(try fmt(&b, "{s}.experts.{d}.w2.fq2_svh", .{ prefix, e_u32 }), .f32, &.{c.latent})
        else
            try shards.get(try fmt(&b, "{s}.experts.{d}.w2.svh", .{ prefix, e_u32 }), .f16, &.{c.latent});
        const o_w2_sv = off;
        try shards.readRangeSingle(w2_sv.shard, w2_sv.offset, vec_buf[0..w2_sv.bytes]);
        try uploadBytes(d, stream, slab.ptr + o_w2_sv, vec_buf[0..w2_sv.bytes], h_stage);
        off = align256(o_w2_sv + w2_sv.bytes);

        descs[li] = .{
            .w1_trellis = slab.ptr + o_w1_tr,
            .w2_trellis = slab.ptr + o_w2_tr,
            .w1_svh = slab.ptr + o_w1_sv,
            .w2_suh = slab.ptr + o_w2_su,
            .w2_svh = slab.ptr + o_w2_sv,
            .active_i = act,
            .padded_i = @intCast(pad),
            .w1_n_stride = w1_dst_ns,
            .w2_n_stride = w2_dst_ns,
        };
    }
    if (last_shard) |prev| shards.dropShardCache(prev);

    const table_sz = @as(usize, e_count) * @sizeOf(ktypes.Exl3ExpertDesc);
    const table_sl = try owned.allocSlice(table_sz);
    var table = DeviceBuffer{ .d = d, .ptr = table_sl.ptr, .len = table_sz, .borrowed = true };
    try table.upload(0, std.mem.sliceAsBytes(descs));

    return .{
        .slab = slab,
        .table = table,
        .w1_suh = .{ .ptr = su_sl.ptr },
        .max_padded_i = max_padded,
        .e_lo = e_lo,
        .e_count = e_count,
        .bits = bits,
    };
}

pub const PairExl3 = struct {
    a: ?ktypes.Exl3DenseWeight = null,
    b: ?ktypes.Exl3DenseWeight = null,
};

pub const MoeExl3 = struct {
    sw1: ?ktypes.Exl3DenseWeight = null,
    sw2: ?ktypes.Exl3DenseWeight = null,
    moe: ?ktypes.Exl3MoeWeight = null,
};

pub fn tryLoadGdp(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, c: *const Config, ms: u32, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, has_exl3: *bool) !PairExl3 {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    var b4: [128]u8 = undefined;
    const H = c.hidden;
    const qd = c.gdpQDim();
    const kd = c.gdpKDim();
    const vd = c.gdpVDim();
    const od = c.gdpOutDim();
    const qkvg = try tryLoadFusedDenseSlices(gpa, d, stream, shards, owned, h_stage, &.{
        try fmt(&b0, "layers.{d}.attention.wq", .{ms}),
        try fmt(&b1, "layers.{d}.attention.wk", .{ms}),
        try fmt(&b2, "layers.{d}.attention.wv", .{ms}),
        try fmt(&b3, "layers.{d}.attention.wo_gate", .{ms}),
    }, &.{ qd, kd, vd, od }, &.{ 0, 0, 0, 0 }, &.{ qd, kd, vd, od }, H);
    const wo = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b4, "layers.{d}.attention.wo", .{ms}), H, od, 0, H, 0, od);
    if (qkvg != null or wo != null) has_exl3.* = true;
    return .{ .a = qkvg, .b = wo };
}

pub fn tryLoadDsa(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, c: *const Config, prefix: []const u8, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, has_exl3: *bool) !PairExl3 {
    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    var b3: [160]u8 = undefined;
    const H = c.hidden;
    const qd = c.attn_heads * c.head_dim;
    const kvd = c.kv_heads * c.head_dim;
    const qkv = try tryLoadFusedDenseSlices(gpa, d, stream, shards, owned, h_stage, &.{
        try fmt(&b0, "{s}.attention.wq", .{prefix}),
        try fmt(&b1, "{s}.attention.wk", .{prefix}),
        try fmt(&b2, "{s}.attention.wv", .{prefix}),
    }, &.{ qd, kvd, kvd }, &.{ 0, 0, 0 }, &.{ qd, kvd, kvd }, H);
    const wo = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b3, "{s}.attention.wo", .{prefix}), H, qd, 0, H, 0, qd);
    if (qkv != null or wo != null) has_exl3.* = true;
    return .{ .a = qkv, .b = wo };
}

pub fn tryLoadDenseFfn(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, c: *const Config, fs: u32, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, has_exl3: *bool) !PairExl3 {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    const H = c.hidden;
    const di = c.dense_inter;
    const w1 = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b0, "layers.{d}.ffn.ffn.w1", .{fs}), di, H, 0, di, 0, H);
    const w2 = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b1, "layers.{d}.ffn.ffn.w2", .{fs}), H, di, 0, H, 0, di);
    try validateFfnPair(w1 != null, w2 != null);
    if (w1 != null) has_exl3.* = true;
    return .{ .a = w1, .b = w2 };
}

pub fn tryLoadMoe(gpa: std.mem.Allocator, d: *const Driver, stream: Stream, c: *const Config, prefix: []const u8, shards: *const Shards, owned: *Owned, h_stage: HostBuffer, has_exl3: *bool) !MoeExl3 {
    var b0: [160]u8 = undefined;
    var b1: [160]u8 = undefined;
    const H = c.hidden;
    const I = c.moe_inter;
    const sw1 = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b0, "{s}.shared_experts.w1", .{prefix}), I, H, 0, I, 0, H);
    const sw2 = try tryLoadDenseSlice(gpa, d, stream, shards, owned, h_stage, try fmt(&b1, "{s}.shared_experts.w2", .{prefix}), H, I, 0, H, 0, I);
    try validateFfnPair(sw1 != null, sw2 != null);
    const moe = try tryLoadMoeEp(gpa, d, stream, c, prefix, shards, owned, h_stage, 0, 1);
    if (sw1 != null or moe != null) has_exl3.* = true;
    return .{ .sw1 = sw1, .sw2 = sw2, .moe = moe };
}
