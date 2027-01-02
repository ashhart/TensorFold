//! EXL3 (6/4/3 bpw mcg dense, 4/3 mcg + 3.5/2.5 mul1 MoE) weight loader for NemoChonk.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const config = @import("config.zig");
const store = @import("store.zig");
const pack = @import("weights_pack.zig");
const exl3 = @import("kernels_exl3.zig");

const Config = config.Config;
const Packer = pack.Packer;
const Ref = store.Ref;

fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

fn align16(n: usize) usize {
    return (n + 15) & ~@as(usize, 15);
}

pub fn checkedAlign16(n: usize) error{Overflow}!usize {
    const bumped = try std.math.add(usize, n, 15);
    return bumped & ~@as(usize, 15);
}

pub const ValidActiveI = struct {
    active: u32,
    padded: u32,
};

/// Reject mixed EXL3 / non-EXL3 FFN pairs (dense FFN W1/W2 or shared_experts W1/W2) at load time.
pub fn validateFfnPair(w1_exl3: bool, w2_exl3: bool) error{MixedExl3FfnPair}!void {
    if (w1_exl3 != w2_exl3) return error.MixedExl3FfnPair;
}

/// Verify fused dense group is either all EXL3 or all non-EXL3 (rejects mixed groups in any order).
pub fn checkFusedTrellisGroup(present: []const bool) error{ TensorShape, MixedExl3FusedGroup }!bool {
    if (present.len == 0) return error.TensorShape;
    const first = present[0];
    for (present[1..]) |has| {
        if (has != first) return error.MixedExl3FusedGroup;
    }
    return first;
}

/// Enforce positive 128-element FWHT tile multiples on dense EXL3 output (N) and input (K) widths.
pub fn validateDenseDims(N: u32, K: u32) error{TensorShape}!void {
    if (N < 128 or N % 128 != 0 or K < 128 or K % 128 != 0) return error.TensorShape;
}

/// Enforce positive 128-element FWHT tile multiples on every fused EXL3 member and checked sum_n.
pub fn validateFusedDenseDims(ns: []const u32, K: u32) error{ TensorShape, Overflow }!u32 {
    if (ns.len == 0 or K < 128 or K % 128 != 0) return error.TensorShape;
    var sum_n: u32 = 0;
    for (ns) |n| {
        if (n < 128 or n % 128 != 0) return error.TensorShape;
        sum_n = try std.math.add(u32, sum_n, n);
    }
    return sum_n;
}

/// Validate rank-3 dense EXL3 trellis dimensions against 128-element tile multiples and return 6, 4, or 3 bpw.
pub fn validateTrellisShape(rank: u8, shape: [4]u32, N: u32, K: u32) error{TensorShape}!u8 {
    try validateDenseDims(N, K);
    if (rank != 3 or shape[0] != K / 16 or shape[1] != N / 16) return error.TensorShape;
    return switch (shape[2]) {
        96 => 6,
        64 => 4,
        48 => 3,
        else => error.TensorShape,
    };
}

/// Validate rank-3 routed MoE EXL3 trellis dimensions and return bpw code (4, 35=3.5, 3, 25=2.5).
pub fn validateMoeTrellisShape(rank: u8, shape: [4]u32, N: u32, K: u32) error{TensorShape}!u8 {
    try validateDenseDims(N, K);
    if (rank != 3 or shape[0] != K / 16 or shape[1] != N / 16) return error.TensorShape;
    return switch (shape[2]) {
        64 => 4,
        56 => 35,
        48 => 3,
        40 => 25,
        else => error.TensorShape,
    };
}

/// Validate routed EXL3 MoE geometry against exl3_moe_plan.metal fixed scratch limits.
pub fn validateMoeDims(experts: u32, topk: u32, latent: u32, moe_inter: u32) error{InvalidExl3ActiveInter}!void {
    if (experts == 0 or experts > 512) return error.InvalidExl3ActiveInter;
    if (topk == 0 or topk > 16) return error.InvalidExl3ActiveInter;
    if (latent < 128 or latent % 128 != 0 or latent > 2048) return error.InvalidExl3ActiveInter;
    if (moe_inter < 128 or moe_inter % 128 != 0) return error.InvalidExl3ActiveInter;
}

/// Refuse EXL3 checkpoints cleanly when Metal 4 tensor units (Apple10/M5+ NAX) are unavailable.
pub fn requireTensorUnits(has_tensor_units: bool) error{Exl3RequiresMetal4Nax}!void {
    if (!has_tensor_units) return error.Exl3RequiresMetal4Nax;
}

/// Verify two FP16 `.suh` input transform buffers have identical length and bytes.
pub fn validateSuhBytes(ref_bytes: []const u8, other_bytes: []const u8) error{Exl3TransformMismatch}!void {
    if (ref_bytes.len == 0 or !std.mem.eql(u8, ref_bytes, other_bytes)) {
        return error.Exl3TransformMismatch;
    }
}

/// Validate a signed little-endian I32 `active_i` entry and its 128-wide padded width against `moe_inter`.
pub fn validateActiveI(raw_le_bytes: *const [4]u8, moe_inter: u32) !ValidActiveI {
    if (moe_inter < 128 or moe_inter % 128 != 0) return error.InvalidExl3ActiveInter;
    const signed = std.mem.readInt(i32, raw_le_bytes, .little);
    if (signed < 0) return error.InvalidExl3ActiveInter;
    const act: u32 = @intCast(signed);
    if (act > moe_inter) return error.InvalidExl3ActiveInter;
    const rounded = try std.math.add(u32, act, 127);
    const pad: u32 = @max(@as(u32, 128), (rounded / 128) * 128);
    if (pad > moe_inter) return error.InvalidExl3ActiveInter;
    return .{ .active = act, .padded = pad };
}

/// Compute checked 16B-aligned slab byte size for one pruned EXL3 expert.
pub fn checkedExpertSlabBytes(latent: u32, padded: u32, tile_b: usize) !usize {
    if (latent < 128 or latent % 128 != 0 or padded < 128 or padded % 128 != 0 or tile_b == 0) {
        return error.InvalidExl3ActiveInter;
    }
    const l_tiles: usize = latent / 16;
    const p_tiles: usize = padded / 16;
    const tr_tiles = try std.math.mul(usize, l_tiles, p_tiles);
    const tr_b = try std.math.mul(usize, tr_tiles, tile_b);
    const tr_aligned = try checkedAlign16(tr_b);
    const pad_vec = try checkedAlign16(try std.math.mul(usize, padded, 2));
    const lat_vec = try checkedAlign16(try std.math.mul(usize, latent, 2));
    var total: usize = 0;
    total = try std.math.add(usize, total, tr_aligned);
    total = try std.math.add(usize, total, tr_aligned);
    total = try std.math.add(usize, total, pad_vec);
    total = try std.math.add(usize, total, pad_vec);
    total = try std.math.add(usize, total, lat_vec);
    return total;
}

fn tensorBytes(t: store.Tensor) []const u8 {
    return t.ref.buf.contents()[t.ref.off..][0..t.bytes()];
}

const StoreSuhReader = struct {
    src: store.Source,

    fn get(r: StoreSuhReader, name: []const u8, dim: u32) !store.Tensor {
        return r.src.get(name, .f16, &.{dim});
    }

    fn bytes(_: StoreSuhReader, t: store.Tensor) []const u8 {
        return tensorBytes(t);
    }
};

/// Load and verify every stem in a fused EXL3 projection group shares an identical FP16 `.suh`.
pub fn loadSharedSuhChecked(comptime T: type, reader: anytype, stems: []const []const u8, K: u32) !T {
    if (stems.len == 0 or K < 128 or K % 128 != 0) return error.TensorShape;
    var b: [192]u8 = undefined;
    const su0 = try reader.get(try fmt(&b, "{s}.suh", .{stems[0]}), K);
    const ref_bytes = reader.bytes(su0);
    for (stems[1..]) |stem| {
        const su = try reader.get(try fmt(&b, "{s}.suh", .{stem}), K);
        try validateSuhBytes(ref_bytes, reader.bytes(su));
    }
    return su0;
}

/// Load and verify every routed expert [0, experts) shares an identical FP16 `w1.suh`.
pub fn loadExpertSuhChecked(comptime T: type, reader: anytype, prefix: []const u8, experts: u32, latent: u32) !T {
    if (experts == 0 or latent < 128 or latent % 128 != 0) return error.TensorShape;
    var b: [192]u8 = undefined;
    const su0 = try reader.get(try fmt(&b, "{s}.experts.0.w1.suh", .{prefix}), latent);
    const ref_bytes = reader.bytes(su0);
    for (1..experts) |ei| {
        const su = try reader.get(try fmt(&b, "{s}.experts.{d}.w1.suh", .{ prefix, @as(u32, @intCast(ei)) }), latent);
        try validateSuhBytes(ref_bytes, reader.bytes(su));
    }
    return su0;
}

/// Load and verify every stem in a fused EXL3 projection group shares an identical FP16 `.suh`.
pub fn loadValidatedSharedSuh(src: store.Source, stems: []const []const u8, K: u32) !store.Tensor {
    return loadSharedSuhChecked(store.Tensor, StoreSuhReader{ .src = src }, stems, K);
}

/// Load and verify every routed expert [0, experts) shares an identical FP16 `w1.suh`.
pub fn loadValidatedExpertSuh(src: store.Source, prefix: []const u8, experts: u32, latent: u32) !store.Tensor {
    return loadExpertSuhChecked(store.Tensor, StoreSuhReader{ .src = src }, prefix, experts, latent);
}

/// Commit a weight-upload command buffer, wait for completion, and propagate GPU failure.
pub fn commitWaitUpload(cb: anytype) error{GpuFailed}!void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        if (!builtin.is_test) std.log.err("nemochonk: exl3 weight upload failed: {s}", .{msg});
        return error.GpuFailed;
    }
}

fn copyHostToPrivate(device: mtl.Device, queue: mtl.Queue, owned: *pack.Owned, data: []const u8) !mtl.Buffer {
    const aligned = @max(try checkedAlign16(data.len), 16);
    const staging = try device.buffer(aligned, mtl.ResourceOptions.shared);
    defer staging.deinit();
    @memcpy(staging.contents()[0..data.len], data);
    const dst = try owned.allocBuf(device, aligned);
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const bl = cb.blit();
    bl.copy(staging, 0, dst, 0, data.len);
    bl.end();
    try commitWaitUpload(cb);
    return dst;
}

/// Try to load a single 6.0/4.0/3.0 bpw mcg EXL3 dense projection and pair-repack [N/32, K/16, pair_b].
pub fn tryLoadDense(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    src: store.Source,
    p: *Packer,
    stem: []const u8,
    N: u32,
    K: u32,
) !?exl3.DenseWeight {
    var b: [192]u8 = undefined;
    const tr = (try src.getOptional(try fmt(&b, "{s}.trellis", .{stem}), .i16, &.{})) orelse return null;
    try requireTensorUnits(device.tensorUnits());
    const bits = try validateTrellisShape(tr.rank, tr.shape, N, K);
    const su = try src.get(try fmt(&b, "{s}.suh", .{stem}), .f16, &.{K});
    const sv = try src.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{N});
    const k_tiles: usize = K / 16;
    const n_tiles: usize = N / 16;
    const n_pairs: usize = n_tiles / 2;
    const tile_b: usize = @as(usize, tr.shape[2]) * 2;
    const pair_b: usize = tile_b * 2;
    const dst_ns: usize = try std.math.mul(usize, k_tiles, pair_b);
    const total_tr_b: usize = try std.math.mul(usize, n_pairs, dst_ns);

    const repacked = try gpa.alloc(u8, total_tr_b);
    defer gpa.free(repacked);
    const src_tr = tensorBytes(tr);
    const src_ks = n_tiles * tile_b;
    for (0..n_pairs) |np| for (0..k_tiles) |kt| {
        @memcpy(repacked[np * dst_ns + kt * pair_b ..][0..pair_b], src_tr[kt * src_ks + np * pair_b ..][0..pair_b]);
    };

    const tr_buf = try copyHostToPrivate(device, queue, p.owned, repacked);
    return .{
        .trellis = .{ .buf = tr_buf, .off = 0 },
        .suh = try p.copyPrivate(su),
        .svh = try p.copyPrivate(sv),
        .N = N,
        .K = K,
        .ks = pair_b,
        .ns = @intCast(dst_ns),
        .bits = bits,
    };
}

/// Try to load and fuse multiple EXL3 dense projections sharing suh along N into [sum_N/32, K/16, pair_b].
pub fn tryLoadFusedDense(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    src: store.Source,
    p: *Packer,
    stems: []const []const u8,
    ns: []const u32,
    K: u32,
) !?exl3.DenseWeight {
    if (stems.len == 0 or stems.len != ns.len or stems.len > 8) return error.TensorShape;
    var b: [192]u8 = undefined;
    var trs_buf: [8]store.Tensor = undefined;
    var present: [8]bool = @splat(false);
    for (stems, 0..) |stem, idx| {
        if (try src.getOptional(try fmt(&b, "{s}.trellis", .{stem}), .i16, &.{})) |tr| {
            trs_buf[idx] = tr;
            present[idx] = true;
        }
    }
    if (!try checkFusedTrellisGroup(present[0..stems.len])) return null;
    try requireTensorUnits(device.tensorUnits());
    const sum_n = try validateFusedDenseDims(ns, K);
    const tr0 = trs_buf[0];
    const bits = try validateTrellisShape(tr0.rank, tr0.shape, ns[0], K);
    const tile_i16: u32 = tr0.shape[2];
    for (1..stems.len) |idx| {
        const b_i = try validateTrellisShape(trs_buf[idx].rank, trs_buf[idx].shape, ns[idx], K);
        if (b_i != bits) return error.TensorShape;
    }
    const su0 = try loadValidatedSharedSuh(src, stems, K);

    const k_tiles: usize = K / 16;
    const total_n_tiles: usize = sum_n / 16;
    const total_n_pairs: usize = total_n_tiles / 2;
    const tile_b: usize = @as(usize, tile_i16) * 2;
    const pair_b: usize = tile_b * 2;
    const dst_ns: usize = try std.math.mul(usize, k_tiles, pair_b);
    const total_tr_b: usize = try std.math.mul(usize, total_n_pairs, dst_ns);
    const total_sv_b: usize = try std.math.mul(usize, sum_n, 2);

    const cat_tr = try gpa.alloc(u8, total_tr_b);
    defer gpa.free(cat_tr);
    const cat_sv = try gpa.alloc(u8, total_sv_b);
    defer gpa.free(cat_sv);

    var n_off: usize = 0;
    for (stems, ns, 0..) |stem, n_i, idx| {
        const tr = trs_buf[idx];
        const sv = try src.get(try fmt(&b, "{s}.svh", .{stem}), .f16, &.{n_i});
        const src_tr = tensorBytes(tr);
        const nt_i: usize = n_i / 16;
        const src_ks = nt_i * tile_b;
        const base_nt = n_off / 16;
        for (0..nt_i) |lt| {
            const gt = base_nt + lt;
            const np = gt >> 1;
            const half_off = (gt & 1) * tile_b;
            for (0..k_tiles) |kt| {
                @memcpy(
                    cat_tr[np * dst_ns + kt * pair_b + half_off ..][0..tile_b],
                    src_tr[kt * src_ks + lt * tile_b ..][0..tile_b],
                );
            }
        }
        const src_sv = tensorBytes(sv);
        @memcpy(cat_sv[n_off * 2 ..][0 .. @as(usize, n_i) * 2], src_sv);
        n_off += n_i;
    }

    const tr_buf = try copyHostToPrivate(device, queue, p.owned, cat_tr);
    const sv_buf = try copyHostToPrivate(device, queue, p.owned, cat_sv);
    const su_ref = try p.copyPrivate(su0);
    return .{
        .trellis = .{ .buf = tr_buf, .off = 0 },
        .suh = su_ref,
        .svh = .{ .buf = sv_buf, .off = 0 },
        .N = sum_n,
        .K = K,
        .ks = pair_b,
        .ns = @intCast(dst_ns),
        .bits = bits,
    };
}

/// Try to load a dead-neuron-pruned variable-active_i EXL3 MoE layer (4/3 mcg, 3.5/2.5 mul1) into one slab.
pub fn tryLoadMoe(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    c: *const Config,
    prefix: []const u8,
    src: store.Source,
    p: *Packer,
) !?exl3.MoeWeight {
    var b: [192]u8 = undefined;
    const E: usize = c.experts;
    const L: usize = c.latent;
    if (E == 0) return error.TensorShape;
    const act_t = (try src.getOptional(try fmt(&b, "{s}.experts.active_i", .{prefix}), .i32, &.{c.experts})) orelse return null;
    try requireTensorUnits(device.tensorUnits());
    try validateMoeDims(c.experts, c.topk, c.latent, c.moe_inter);
    const act_bytes = act_t.ref.buf.contents()[act_t.ref.off..][0 .. E * 4];

    const active_arr = try gpa.alloc(u32, E);
    defer gpa.free(active_arr);
    const padded_arr = try gpa.alloc(u32, E);
    defer gpa.free(padded_arr);

    const e0_v = try validateActiveI(act_bytes[0..4], c.moe_inter);
    const probe = try src.get(try fmt(&b, "{s}.experts.0.w1.trellis", .{prefix}), .i16, &.{});
    const bits = try validateMoeTrellisShape(probe.rank, probe.shape, e0_v.padded, c.latent);
    const tile_i16: u32 = probe.shape[2];
    const tile_b: usize = @as(usize, tile_i16) * 2;
    const pair_b: usize = tile_b * 2;

    var max_padded: u32 = 128;
    var slab_bytes: usize = 0;
    for (0..E) |ei| {
        const v = try validateActiveI(act_bytes[ei * 4 ..][0..4], c.moe_inter);
        active_arr[ei] = v.active;
        padded_arr[ei] = v.padded;
        if (v.padded > max_padded) max_padded = v.padded;
        const expert_bytes = try checkedExpertSlabBytes(c.latent, v.padded, tile_b);
        slab_bytes = try std.math.add(usize, slab_bytes, expert_bytes);
    }

    const w1_su0 = try loadValidatedExpertSuh(src, prefix, c.experts, c.latent);
    const w1_suh_ref = try p.copyPrivate(w1_su0);

    const host_slab = try gpa.alloc(u8, try checkedAlign16(slab_bytes));
    defer gpa.free(host_slab);
    @memset(host_slab, 0);

    const descs = try gpa.alloc(exl3.ExpertDesc, E);
    defer gpa.free(descs);

    const l_tiles: usize = L / 16;
    const l_pairs: usize = l_tiles / 2;

    var off: usize = 0;
    for (0..E) |ei| {
        const e_u32: u32 = @intCast(ei);
        const act = active_arr[ei];
        const pad: usize = padded_arr[ei];
        const p_tiles: usize = pad / 16;
        const p_pairs: usize = p_tiles / 2;

        // 1. Pair-repack w1.trellis [L/16, pad/16, tile_b] -> [pad/32, L/16, pair_b]
        const w1_tr = if (ei == 0) probe else try src.get(try fmt(&b, "{s}.experts.{d}.w1.trellis", .{ prefix, e_u32 }), .i16, &.{ c.latent / 16, @intCast(p_tiles), tile_i16 });
        const w1_src = tensorBytes(w1_tr);
        const o_w1_tr = off;
        const w1_src_ks = p_tiles * tile_b;
        const w1_dst_ns = l_tiles * pair_b;
        for (0..p_pairs) |np| for (0..l_tiles) |kt| {
            @memcpy(host_slab[o_w1_tr + np * w1_dst_ns + kt * pair_b ..][0..pair_b], w1_src[kt * w1_src_ks + np * pair_b ..][0..pair_b]);
        };
        off = align16(o_w1_tr + w1_tr.bytes());

        // 2. Pair-repack w2.trellis [pad/16, L/16, tile_b] -> [L/32, pad/16, pair_b]
        const w2_tr = try src.get(try fmt(&b, "{s}.experts.{d}.w2.trellis", .{ prefix, e_u32 }), .i16, &.{ @intCast(p_tiles), c.latent / 16, tile_i16 });
        const w2_src = tensorBytes(w2_tr);
        const o_w2_tr = off;
        const w2_src_ks = l_tiles * tile_b;
        const w2_dst_ns = p_tiles * pair_b;
        for (0..l_pairs) |np| for (0..p_tiles) |kt| {
            @memcpy(host_slab[o_w2_tr + np * w2_dst_ns + kt * pair_b ..][0..pair_b], w2_src[kt * w2_src_ks + np * pair_b ..][0..pair_b]);
        };
        off = align16(o_w2_tr + w2_tr.bytes());

        // 3. w1.svh, w2.suh, w2.svh
        const w1_sv = try src.get(try fmt(&b, "{s}.experts.{d}.w1.svh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w1_sv = off;
        @memcpy(host_slab[o_w1_sv..][0..w1_sv.bytes()], tensorBytes(w1_sv));
        off = align16(o_w1_sv + w1_sv.bytes());

        const w2_su = try src.get(try fmt(&b, "{s}.experts.{d}.w2.suh", .{ prefix, e_u32 }), .f16, &.{@intCast(pad)});
        const o_w2_su = off;
        @memcpy(host_slab[o_w2_su..][0..w2_su.bytes()], tensorBytes(w2_su));
        off = align16(o_w2_su + w2_su.bytes());

        const w2_sv = try src.get(try fmt(&b, "{s}.experts.{d}.w2.svh", .{ prefix, e_u32 }), .f16, &.{c.latent});
        const o_w2_sv = off;
        @memcpy(host_slab[o_w2_sv..][0..w2_sv.bytes()], tensorBytes(w2_sv));
        off = align16(o_w2_sv + w2_sv.bytes());

        descs[ei] = .{
            .w1_trellis = o_w1_tr,
            .w2_trellis = o_w2_tr,
            .w1_svh = o_w1_sv,
            .w2_suh = o_w2_su,
            .w2_svh = o_w2_sv,
            .active_i = act,
            .padded_i = @intCast(pad),
            .w1_n_stride = w1_dst_ns,
            .w2_n_stride = w2_dst_ns,
        };
    }

    const slab_buf = try copyHostToPrivate(device, queue, p.owned, host_slab);
    const base = slab_buf.gpuAddress();
    for (descs) |*d| {
        d.w1_trellis += base;
        d.w2_trellis += base;
        d.w1_svh += base;
        d.w2_suh += base;
        d.w2_svh += base;
    }
    const table_buf = try copyHostToPrivate(device, queue, p.owned, std.mem.sliceAsBytes(descs));
    try p.flushBlits(queue);

    return .{
        .slab = slab_buf,
        .table = table_buf,
        .w1_suh = w1_suh_ref,
        .max_padded_i = max_padded,
        .bits = bits,
    };
}
